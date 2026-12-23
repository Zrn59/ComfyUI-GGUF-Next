# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Weights that didn't fit in VRAM, brought to the GPU while it computes the layer before (the classic path, NVIDIA GPUs).
Nothing here changes a value.

A plain weight.to(device) from ordinary RAM blocks: the copy joins the stream the layers compute on, so the GPU waits
for the copy and the copy waits for the GPU. WeightRing keeps two buffers of the largest weight's size in VRAM, each
with one in pinned RAM. While a layer computes from one, a helper thread copies the next offloaded layer's blocks into
the other, on a stream of its own. The order of the layers is learned as they run, so the first step gains nothing.

The two buffers are all the VRAM it ever takes: a layer waits for a free one instead of allocating a third (an earlier
attempt on ComfyUI's offload streams let copies pile up and ran out of memory on 4 GB, PLAN.md M5).
Imports neither ComfyUI nor the root modules.
"""
import concurrent.futures
import logging

import torch


class _Buffer:
    __slots__ = ("vram", "ram", "ready", "used", "source", "future")

    def __init__(self, size, device):
        self.vram = torch.empty(size, dtype=torch.uint8, device=device)
        self.ram = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        self.ready = None   # the copy into vram is done
        self.used = None    # the compute stream is done with vram
        self.source = None  # the weight it holds for a coming take()
        self.future = None  # the helper thread's work on it


def _same(a, b):
    return a is not None and a.data_ptr() == b.data_ptr() and a.numel() == b.numel()


class WeightRing:
    """take() gives a layer's raw weight on the device, valid until the next take(). One per model; not thread-safe, as
    a model isn't."""

    def __init__(self, device, size):
        self.device, self.size = torch.device(device), int(size)
        self.stream = self.thread = None
        self.buffers = []
        self.current = None  # the buffer the last take() gave out
        self.next, self.last = {}, None  # layer -> the one that ran after it
        self.hits = self.misses = 0
        self.off = False

    def __deepcopy__(self, memo):
        return WeightRing(self.device, self.size)  # a copy of the model (one per GPU) gets buffers of its own

    def _start(self):
        with torch.inference_mode(False):
            self.buffers = [_Buffer(self.size, self.device) for _ in range(2)]
        self.stream = torch.cuda.Stream(self.device)
        self.thread = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="gguf-weights")

    def _fill(self, buffer, data):
        with torch.inference_mode():
            n = data.numel()
            if buffer.ready is not None:
                buffer.ready.synchronize()  # the last copy out of the pinned buffer
            buffer.ram[:n].copy_(data)
            with torch.cuda.stream(self.stream):
                if buffer.used is not None:
                    self.stream.wait_event(buffer.used)
                buffer.vram[:n].copy_(buffer.ram[:n], non_blocking=True)
                buffer.ready = self.stream.record_event()

    def _submit(self, buffer, data):
        buffer.source = data  # also keeps its address from being reused
        buffer.future = self.thread.submit(self._fill, buffer, data)

    @staticmethod
    def _bytes(data):
        return data.reshape(-1).view(torch.uint8)

    def take(self, layer, weight_of):
        """The raw data of weight_of(layer) (a plain CPU tensor, or None for a layer that isn't offloaded) on the
        device, or None: the caller copies it itself."""
        data = weight_of(layer)
        if self.off or data is None or not data.is_contiguous() or data.numel() * data.element_size() > self.size:
            return None
        try:
            return self._take(layer, data, weight_of)
        except Exception as e:  # no memory for the buffers, a driver error: the plain copies from now on
            self.release()
            self.off = True
            logging.info(f"ComfyUI-GGUF: offloaded weights are copied without read-ahead ({type(e).__name__}: {str(e)[:200]})")
            return None

    def _take(self, layer, data, weight_of):
        if not self.buffers:
            self._start()
        compute = torch.cuda.current_stream(self.device)
        if self.current is not None:  # everything the last layer launched is on the compute stream by now
            self.current.used = compute.record_event()
        if self.last is not None:
            self.next[self.last] = layer
        self.last = layer

        raw = self._bytes(data)
        buffer = next((b for b in self.buffers if b is not self.current and _same(b.source, raw)), None)
        if buffer is None:
            self.misses += 1
            buffer = next(b for b in self.buffers if b is not self.current)
            if buffer.future is not None:
                buffer.future.result()
            self._submit(buffer, raw)
        else:
            self.hits += 1
        buffer.future.result()
        compute.wait_event(buffer.ready)
        self.current = buffer
        buffer.source = None  # used once: the layer may write to it (a LoRA on a BF16 weight)

        ahead = self.next.get(layer)
        if ahead is not None and ahead is not layer:
            following = weight_of(ahead)
            if following is not None and following.is_contiguous() and following.numel() * following.element_size() <= self.size:
                self._submit(next(b for b in self.buffers if b is not buffer), self._bytes(following))
        return buffer.vram[:raw.numel()].view(data.dtype).view(data.size())

    def release(self):
        """Give the buffers back (after sampling, before the VAE needs the VRAM). The next take() starts anew."""
        if self.thread is not None:
            self.thread.shutdown(wait=True)
        if self.buffers:
            self.stream.synchronize()
            torch.cuda.current_stream(self.device).synchronize()
        self.stream = self.thread = self.current = self.last = None
        self.buffers = []
        self.next = {}
