# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""RAM and VRAM decisions for GGUF models: copy-or-mmap policy, dequantization VRAM reserve, file path for ComfyUI."""
import logging

import torch

from . import dequant
from .dequant import COMFY_QTYPES, is_quantized
from .ops import GGMLLayer

def storage_is_slow(path):
    """True only when ComfyUI positively detects the file's disk as slow (comfy.storage.fast_storage is False).
    Unknown (None, e.g. btrfs, or a ComfyUI without comfy.storage) counts as fast."""
    if not path:
        return False
    try:
        import comfy.storage
        return comfy.storage.fast_storage(path) is False
    except Exception:
        return False

MMAP_POLICIES = ("auto", "copy to RAM", "keep mmap")

# Peak extra VRAM while one quantized weight is dequantized, in bytes per element of the weight:
# the bf16/fp16 output (2) plus the kernels' temporaries. Measured on CUDA with a 12288x4096 weight.
DEQUANT_PEAK_BYTES = {
    "BF16": 8, "Q1_0": 4, "Q2_K": 5.5, "Q3_K": 5.5, "Q4_0": 4, "Q4_1": 5, "Q4_K": 5.5, "Q5_0": 10, "Q5_1": 10,
    "Q5_K": 7.5, "Q6_K": 5.5, "Q8_0": 4, "Q8_K": 6, "TQ1_0": 13, "TQ2_0": 4, "IQ1_S": 7.5, "IQ1_M": 7.5,
    "IQ2_XXS": 9.5, "IQ2_XS": 9.5, "IQ2_S": 9, "IQ3_XXS": 9.5, "IQ3_S": 9.5, "IQ4_NL": 11, "IQ4_XS": 10.5,
    "MXFP4": 13.5, "NVFP4": 13.5,
}
DEQUANT_PEAK_DEFAULT = 13.5

def _dequant_peak_bytes(w):
    if w is None or not is_quantized(w):
        return 0
    numel = 1
    for v in getattr(w, "tensor_shape", w.shape):
        numel *= int(v)
    qtype = getattr(w, "tensor_type", None)
    if qtype in COMFY_QTYPES: # decoded in row chunks: the output plus three fp32 chunks
        return numel * 2 + 3 * dequant.CONVROT_CHUNK * 4
    return int(numel * DEQUANT_PEAK_BYTES.get(getattr(qtype, "name", ""), DEQUANT_PEAK_DEFAULT))

def dequant_reserve_bytes(module_or_tensors):
    """VRAM the largest quantized weight needs while it is dequantized for a layer call.
    ComfyUI only budgets the output tensor (2 bytes per element), so on a nearly full card the
    temporaries ran out of memory (Ideogram 4 and Qwen-Image 2.1 on 4 GB). Takes a model (its GGML
    layers' weights) or an iterable of tensors (a state dict's values)."""
    if isinstance(module_or_tensors, torch.nn.Module):
        tensors = (getattr(m, p, None) for m in module_or_tensors.modules() if isinstance(m, GGMLLayer)
                   for p in ("weight", "bias"))
    else:
        tensors = module_or_tensors
    return max((_dequant_peak_bytes(w) for w in tensors), default=0)

def reserve_dequant_memory(base_model, reserve_bytes):
    """Make the sampler keep reserve_bytes of VRAM free for dequantization when it decides how much
    of the model to load (comfy.sampler_helpers asks model.model.memory_required)."""
    if reserve_bytes <= 0 or getattr(base_model, "_gguf_dequant_reserve", 0) == reserve_bytes:
        return
    orig = getattr(base_model, "_gguf_memory_required", None) or base_model.memory_required
    def memory_required(*args, **kwargs):
        return orig(*args, **kwargs) + reserve_bytes
    base_model._gguf_memory_required = orig
    base_model._gguf_dequant_reserve = reserve_bytes
    base_model.memory_required = memory_required

def annotate_file_path(sd, path):
    """Tell ComfyUI which file the weights come from: its fast-disk check (dynamic VRAM, the
    "Model storage policy" log line) otherwise sees no path for GGUF models."""
    try:
        import comfy.storage
        comfy.storage.annotate_state_dict(sd, path)
    except Exception:
        pass

def release_mmap_policy(model_bytes, available_bytes=None, path=None, swap_free_bytes=None, mode="auto"):
    """Whether to copy the offloaded weights out of the file mmap on first load, as upstream does.
    For a model bigger than free RAM that copy can only land in swap, so it is skipped and the weights
    are read from the file through the page cache instead. From a slow disk (HDD) re-reading the file
    on every step costs more than one copy into RAM and swap, so there the model is copied whenever
    RAM and free swap can hold it. The mmap_policy option of Unet Loader (GGUF/Advanced) can force
    either way: "copy to RAM" (upstream behaviour) or "keep mmap"."""
    if mode == "copy to RAM":
        return True
    if mode == "keep mmap":
        return False
    try:
        import psutil
    except Exception:
        psutil = None
    if available_bytes is None:
        if psutil is None:
            return True
        try:
            available_bytes = psutil.virtual_memory().available
        except Exception:
            return True
    if model_bytes < available_bytes * 0.8:
        return True
    if storage_is_slow(path):
        if swap_free_bytes is None:
            try:
                swap_free_bytes = psutil.swap_memory().free if psutil is not None else 0
            except Exception:
                swap_free_bytes = 0
        if model_bytes < (available_bytes + swap_free_bytes) * 0.8:
            logging.info("ComfyUI-GGUF: model file is on a slow disk, copying it to RAM instead of re-reading it on every step")
            return True
    return False
