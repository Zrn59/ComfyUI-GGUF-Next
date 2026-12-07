# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
The RAM side of loading and unloading GGUF models on the classic path (PLAN.md §4.6, M5). Nothing here changes
a value: every function moves, keeps or frees the same bytes.

- trim_heap: glibc keeps memory freed inside its heaps for reuse and returns it to the system only from a
  heap's top. Loading and unloading models frees thousands of weight-sized tensors (once one freed chunk has
  raised glibc's mmap threshold, everything up to 32 MB comes from the heaps). In a session alternating Anima
  and Qwen-Image 2.1 the heaps held 2.5 GB of free memory, and the anonymous RAM after the Anima job grew from
  2.8 to 4.75 GiB. Trimming is cheap: 0.2 s to return 3.2 GB, well under 1 ms when there is nothing to return.
- release_to_ram: the mmap release of the copy-to-RAM policy. 0.1.3 called module.to(load_device).to(offload_device),
  a round trip through the GPU: VRAM as large as the module (out of memory on a full card, M3: Gemma 4 12B),
  twice the PCIe traffic. Copying on the host gives the same bytes in the same place.
- FileBacking (restore on unload): a model kept memory-mapped (larger than free RAM, or mmap_policy "keep mmap")
  had the weights that were on the GPU copied into new anonymous RAM when ComfyUI unloaded it, up to the VRAM
  size, on a machine that by the policy's own test has no RAM for it. Weights nothing patched are re-pointed to
  their file mapping instead: no copy, no RAM, the page cache serves them again on the next load. Which tensors
  view a file is told by address: the loader registers every GGUF file mapping (register_mapping).
Imports neither ComfyUI nor the root modules.
"""
import contextlib
import sys
import threading
import weakref

import torch

_malloc_trim = None
_mappings = {}  # id of a GGUF file's numpy memmap -> (start, end) address, while it lives
_mappings_lock = threading.Lock()


def register_mapping(array):
    """Remember the address range of a GGUF file's memory map (a numpy memmap) for as long as it lives."""
    start = array.ctypes.data
    with _mappings_lock:
        _mappings[id(array)] = (start, start + array.nbytes)
    weakref.finalize(array, _forget_mapping, id(array))


def _forget_mapping(key):
    with _mappings_lock:
        _mappings.pop(key, None)


def file_backed(t):
    """Whether the tensor's data lies inside a registered GGUF file mapping (on the CPU)."""
    if t.device.type != "cpu":
        return False
    ptr = t.data_ptr()
    with _mappings_lock:
        return any(start <= ptr < end for start, end in _mappings.values())


def trim_heap():
    """Give the heaps' free pages back to the system (glibc; elsewhere a no-op)."""
    global _malloc_trim
    if _malloc_trim is None:
        _malloc_trim = False
        if sys.platform.startswith("linux"):
            try:
                import ctypes
                _malloc_trim = ctypes.CDLL("libc.so.6").malloc_trim
            except (OSError, AttributeError):  # not glibc (musl)
                pass
    if _malloc_trim:
        _malloc_trim(0)


def _norm(device):
    d = torch.device(device)
    if d.index is None and d.type == "cuda" and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return d if d.index is not None or d.type == "cpu" else torch.device(d.type, 0)


def same_device(a, b):
    return _norm(a) == _norm(b)


def release_to_ram(module, load_device, offload_device):
    """module.to(load_device).to(offload_device) without the GPU: every parameter and buffer of the module and its
    children ends up as a fresh copy on the offload device (a no-op where the round trip was one)."""
    if same_device(load_device, offload_device):
        return
    module._apply(lambda t: t.to(offload_device, copy=True))


def _key(prefix, name):
    return f"{prefix}.{name}" if prefix else name


def _moves_to_cpu(args, kwargs):
    try:
        device = torch._C._nn._parse_to(*args, **kwargs)[0]
    except Exception:
        return False
    return device is not None and device.type == "cpu"


class FileBacking:
    """The file-mapped data of a model's parameters, recorded before the model first goes to the GPU. A parameter
    holds exactly these bytes until something patches it in place: GGUF patches on quantized weights are applied
    after dequantization on every call and never touch the stored blocks, and ComfyUI restores the weights it
    patched or hooked (from its backups) before or while it moves them off the GPU. Keys with a live backup are
    left to ComfyUI."""

    def __init__(self, model):
        self.aliases = {}
        for prefix, m in model.named_modules():
            for name, p in m._parameters.items():
                if p is not None and file_backed(p):
                    self.aliases[_key(prefix, name)] = p.as_subclass(torch.Tensor)

    def __len__(self):
        return len(self.aliases)

    def repoint(self, module, prefix, skip=()):
        """Re-point the module's own parameters that are off the CPU to their file data; returns how many."""
        n = 0
        for name, p in module._parameters.items():
            key = _key(prefix, name)
            alias = self.aliases.get(key)
            if alias is None or p is None or p.device.type == "cpu" or key in skip:
                continue
            if p.dtype != alias.dtype or p.size() != alias.size():
                continue
            p.data = alias
            n += 1
        return n

    def repoint_all(self, model, skip=()):
        return sum(self.repoint(m, prefix, skip) for prefix, m in model.named_modules())

    @contextlib.contextmanager
    def on_module_moves(self, model, skip_fn):
        """While active, a module's own .to(<cpu>) (ComfyUI's partially_unload moves modules one at a time) first
        re-points its file-backed parameters, so the move has nothing left to copy for them. skip_fn() gives the
        keys to leave alone at that moment."""
        prefixes = {k.rpartition(".")[0] for k in self.aliases}
        patched = []
        for prefix, m in model.named_modules():
            if prefix not in prefixes:
                continue
            orig = m.to

            def to(*args, _m=m, _prefix=prefix, _orig=orig, **kwargs):
                if _moves_to_cpu(args, kwargs):
                    self.repoint(_m, _prefix, skip_fn())
                return _orig(*args, **kwargs)
            m.__dict__["to"] = to
            patched.append(m)
        try:
            yield
        finally:
            for m in patched:
                m.__dict__.pop("to", None)
