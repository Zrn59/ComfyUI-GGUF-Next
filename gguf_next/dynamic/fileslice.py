# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
GGUF weights as file slices for ComfyUI's dynamic VRAM loader (PLAN.md §4.6, M7).

In dynamic VRAM mode ComfyUI moves a weight to the GPU on demand, every time it was evicted. A weight whose
storage carries `_comfy_tensor_file_slice` (where its bytes lie in which file) is read from the file by
comfy-aimdo, into a pinned buffer or straight to the GPU (comfy.memory_management.read_tensor_file_slice_into).
Any other weight is copied from memory. ComfyUI's own safetensors loader marks every tensor this way; GGUF
tensors are views of the reader's memory map and carried no mark, so each copy read the map: page faults, the
page cache holding the model a second time next to ComfyUI's pinned copies, and on a model larger than RAM the
same 4 KiB-fault thrashing as the classic path (M3, S2).

annotate() marks every tensor that views a GGUF file, unchanged: whole storage, offset 0, the file range the
loader's mapping registry gives for its address (gguf_next/mappings.py). The bytes are the same either way;
tensors the loader built anew (permuted, reshaped copies) keep the copy from memory. ComfyUI has file slices
since v0.18; older versions and ComfyUI without comfy-aimdo leave them unread.

Imports ComfyUI only inside the functions; not the root modules.
"""
import threading

from .. import mappings


def supported():
    """Whether this ComfyUI reads file slices (and runs comfy-aimdo)."""
    try:
        import comfy.memory_management as mm
    except ImportError:
        return False
    return (hasattr(mm, "TensorFileSlice") and hasattr(mm, "read_tensor_file_slice_into")
            and bool(getattr(mm, "aimdo_enabled", False)))


def _plain_data(t):
    """The tensor whose storage holds the bytes: a QuantizedTensor's raw blocks, a plain tensor itself."""
    qdata = getattr(t, "_qdata", None)
    return qdata if qdata is not None else t


def annotate(tensors):
    """Mark every tensor of `tensors` that views a GGUF file as a slice of that file. Returns how many were marked.
    One file object per file, shared by its slices and closed when the last of them is freed."""
    import comfy.memory_management as mm
    files = {}
    marked = 0
    for t in tensors:
        if t is None:
            continue
        data = _plain_data(t)
        if not hasattr(data, "untyped_storage") or data.device.type != "cpu":
            continue
        storage = data.untyped_storage()
        if getattr(storage, "_comfy_tensor_file_slice", None) is not None:
            continue
        size = data.numel() * data.element_size()
        # ComfyUI reads a slice only into a tensor that is its whole storage
        if (size == 0 or data.storage_offset() != 0 or not data.is_contiguous() or storage.nbytes() != size
                or storage.data_ptr() != data.data_ptr()):
            continue
        where = mappings.file_range(data)
        if where is None:
            continue
        path, offset = where
        f = files.get(path)
        if f is None:
            f = files[path] = (open(path, "rb", buffering=0), threading.Lock())
        storage._comfy_tensor_file_slice = mm.TensorFileSlice(f[0], f[1], offset, size)
        marked += 1
    return marked
