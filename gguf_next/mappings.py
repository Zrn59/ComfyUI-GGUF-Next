# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Which tensors view a GGUF file, told by address. The loader registers the memory map of every GGUF file it opens
(register_mapping); a tensor whose data lies inside one holds that file's bytes (the maps are read-only), so it
can be given back to the file instead of copied (classic restore on unload, M5) or read from the file instead of
from memory (file slices for ComfyUI's dynamic VRAM loader, M7).

Imports neither ComfyUI nor the root modules.
"""
import os
import threading
import weakref

_mappings = {}  # id of a GGUF file's numpy memmap -> (start, end, path, file offset of start), while it lives
_lock = threading.Lock()


def register_mapping(array):
    """Remember the address range of a GGUF file's memory map (a numpy memmap) for as long as it lives."""
    start = array.ctypes.data
    path = getattr(array, "filename", None)
    entry = (start, start + array.nbytes, os.fspath(path) if path is not None else None, int(getattr(array, "offset", 0)))
    with _lock:
        _mappings[id(array)] = entry
    weakref.finalize(array, _forget, id(array))


def _forget(key):
    with _lock:
        _mappings.pop(key, None)


def file_backed(t):
    """Whether the tensor's data lies inside a registered GGUF file mapping (on the CPU)."""
    if t.device.type != "cpu":
        return False
    ptr = t.data_ptr()
    with _lock:
        return any(start <= ptr < end for start, end, _, _ in _mappings.values())


def file_range(t):
    """(path, offset) of the file bytes a CPU tensor views, when all of its bytes lie inside one registered mapping
    of a named file; else None."""
    if t.device.type != "cpu":
        return None
    ptr, size = t.data_ptr(), t.numel() * t.element_size()
    with _lock:
        for start, end, path, base in _mappings.values():
            if path is not None and start <= ptr and ptr + size <= end:
                return path, base + (ptr - start)
    return None
