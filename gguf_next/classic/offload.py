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
- Readahead: for a model kept memory-mapped, the bytes of the offloaded layers coming next are read into the page
  cache before they are used (Linux, madvise MADV_WILLNEED from a helper thread). Linux stops reading around
  faults in a mapping once its misses outnumber its hits about a hundred to one (MMAP_LOTSAMISS); a second job on
  a model larger than RAM then faulted in single 4 KiB pages (M3, LTX-2.5: 61 s/step against 17 s/step in a
  cgroup that evicted the whole file every step). Read-ahead does not depend on that counter.

Imports neither ComfyUI nor the root modules.
"""
import contextlib
import logging
import queue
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


# ------------------------------------------------------------------------------------------------- read-ahead
READAHEAD_BYTES = 512 << 20  # read this far ahead of the layer in use
_MADV_WILLNEED = 3
# The kernel reads at most one read-ahead window per MADV_WILLNEED call (force_page_cache_ra caps the request at
# max(bdi io_pages, ra_pages): 4 MiB on btrfs, 128 KiB on a plain NVMe default), so a tensor is advised in pieces.
# One call over 64 MiB brought 4 MiB into the page cache here, the same range in 2 MiB pieces all of it.
_CHUNK = 2 << 20
_PAGE = 4096
_worker = {"q": None, "thread": None, "madvise": None, "lock": threading.Lock()}


def _madvise_fn():
    if _worker["madvise"] is None:
        _worker["madvise"] = False
        if sys.platform.startswith("linux"):
            try:
                import ctypes
                import mmap
                libc = ctypes.CDLL("libc.so.6", use_errno=True)
                fn = libc.madvise
                fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                fn.restype = ctypes.c_int
                global _PAGE
                _PAGE = mmap.PAGESIZE
                _worker["madvise"] = fn
            except (OSError, AttributeError):
                pass
    return _worker["madvise"]


def _advise(madvise, addr, length):
    for off in range(0, length, _CHUNK):
        try:  # errors (a range unmapped meanwhile) are harmless: skip
            madvise(addr + off, min(_CHUNK, length - off), _MADV_WILLNEED)
        except Exception:
            pass


def _work(q, madvise):
    while True:
        _advise(madvise, *q.get())


def _submit(addr, length):
    with _worker["lock"]:
        if _worker["thread"] is None:
            _worker["q"] = queue.SimpleQueue()
            t = threading.Thread(target=_work, args=(_worker["q"], _worker["madvise"]), name="gguf-readahead",
                                 daemon=True)
            t.start()
            _worker["thread"] = t
    _worker["q"].put((addr, length))


def _cpu_ranges(module):
    """Page-aligned (address, length) of the module's own parameters that view a GGUF file."""
    out = []
    for p in module._parameters.values():
        if p is None or p.numel() == 0 or not file_backed(p):
            continue
        start = p.data_ptr()
        end = start + p.numel() * p.element_size()
        a = start - start % _PAGE
        out.append((a, end - a))
    return out


class Readahead:
    """Read-ahead along the order in which the model's layers run, learned from the calls themselves (each layer
    remembers which one ran after it last time), so it follows the real forward order whatever the module order,
    and wraps from one step into the next. Holds weak references only: a model never stays alive for it."""

    def __init__(self, budget=READAHEAD_BYTES):
        self.budget = budget
        self.mods = []
        self.next = {}
        self.prev = None
        self.pending = {}  # layer index -> bytes advised, in advise order
        self.pending_bytes = 0

    def add(self, module):
        idx = len(self.mods)
        self.mods.append(weakref.ref(module))
        return idx

    def touch(self, idx):
        prev = self.prev
        if prev is not None and prev != idx:
            self.next[prev] = idx
        self.prev = idx
        if idx in self.pending:  # advised earlier: it and everything advised before it are done
            for k in list(self.pending):
                self.pending_bytes -= self.pending.pop(k)
                if k == idx:
                    break
        n, hops = self.next.get(idx), 0
        while n is not None and n != idx and self.pending_bytes < self.budget and hops < 512:
            if n not in self.pending:
                m = self.mods[n]()
                ranges = _cpu_ranges(m) if m is not None else []
                size = sum(r[1] for r in ranges)
                self.pending[n] = size
                self.pending_bytes += size
                for addr, length in ranges:
                    _submit(addr, length)
            n = self.next.get(n)
            hops += 1


def attach_readahead(model, layer_types, enabled=True):
    """After a load: give every layer of `layer_types` whose weight stayed on the CPU a read-ahead handle
    (module._gguf_readahead = (Readahead, index)), which the layer touches on every call; layers on the GPU, and
    all layers when not enabled, lose theirs. Returns the number of layers attached (0 where madvise is
    unavailable)."""
    on = enabled and _madvise_fn() is not False
    if not on and not model.__dict__.get("_gguf_readahead_used", False):
        return 0
    ra, n = (Readahead() if on else None), 0
    for m in model.modules():
        if not isinstance(m, layer_types):
            continue
        w = m._parameters.get("weight")
        if on and w is not None and w.device.type == "cpu":
            m._gguf_readahead = (ra, ra.add(m))
            n += 1
        else:
            m.__dict__.pop("_gguf_readahead", None)
    model.__dict__["_gguf_readahead_used"] = n > 0
    if n:
        logging.info(f"ComfyUI-GGUF: reading {ra.budget >> 20} MiB ahead of the {n} memory-mapped layers in use")
    return n
