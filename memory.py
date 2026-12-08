# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""RAM and VRAM decisions for GGUF models: copy-or-mmap policy, dequantization VRAM reserve, file path for ComfyUI."""
import logging

import torch

from . import dequant
from .dequant import COMFY_QTYPES, is_quantized
from .ops import GGMLLayer, GGMLOps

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

def _wrap_memory_required(base_model):
    """base_model.memory_required plus the reserves below, read on every call (wrapped once)."""
    if getattr(base_model, "_gguf_memory_required", None) is not None:
        return
    orig = base_model.memory_required
    def memory_required(*args, **kwargs):
        d = base_model.__dict__
        return orig(*args, **kwargs) + d.get("_gguf_dequant_reserve", 0) + d.get("_gguf_lora_reserve", 0)
    base_model._gguf_memory_required = orig
    base_model.memory_required = memory_required

def reserve_dequant_memory(base_model, reserve_bytes):
    """Make the sampler keep reserve_bytes of VRAM free for dequantization when it decides how much
    of the model to load (comfy.sampler_helpers asks model.model.memory_required)."""
    if reserve_bytes <= 0 or getattr(base_model, "_gguf_dequant_reserve", 0) == reserve_bytes:
        return
    _wrap_memory_required(base_model)
    base_model._gguf_dequant_reserve = reserve_bytes

# Peak VRAM while a patched quantized weight takes its patches (ops.GGMLLayer.get_weight), in bytes per element of
# the weight, next to its dequantized copy; patches are applied one after another, so a weight needs its largest.
# plain: a plain LoRA's float32 product of the factors, which the fused tail adds in place; lora: ComfyUI's expression
# (the product, the scaled product, its cast), also for DoRA (8 measured); loha: two float32 products and theirs; diff:
# the diff in float32; other (LoKr, OFT, GLoRA, ...): as LoHa. Measured on CUDA with a 3072x12288 Q4_K and Q8_0 weight,
# bf16 output (PLAN.md M11): plain 4.1, DoRA 8.0, LoHa 18.0, diff 4.0.
LORA_PEAK_BYTES = {"plain": 4, "lora": 10, "loha": 18, "diff": 4, "other": 18}

def _patch_peak(p, fused):
    """LORA_PEAK_BYTES for one patch tuple (strength, adapter or ("diff", ...), strength_model, offset, function)."""
    from .gguf_next.kernels import lora as lora_kernels
    v = p[1] if isinstance(p, (tuple, list)) and len(p) == 5 else None
    if fused and lora_kernels._plain(p):
        return LORA_PEAK_BYTES["plain"]
    kind = type(v).__name__
    if kind == "LoRAAdapter":
        return LORA_PEAK_BYTES["lora"]
    if kind == "LoHaAdapter":
        return LORA_PEAK_BYTES["loha"]
    if isinstance(v, (tuple, list)) and v and v[0] == "diff":
        return LORA_PEAK_BYTES["diff"]
    return LORA_PEAK_BYTES["other"]

def lora_reserve_bytes(patcher):
    """VRAM the LoRA math of a model's largest patched quantized weight needs beyond the dequantization reserve the
    loader made: its dequantized copy (2 bytes per element, 4 with precise_dequant) and the LoRA's temporaries.
    Counts the patcher's LoRAs and hook LoRAs on quantized weights, except those that take the side path (GGUF
    Backend Options, lora_mode bypass).
    In 0.1.3 and by default nothing is reserved for it: on a nearly full card ComfyUI's LoRA code then runs out of
    memory in the LoRA's matmul, logs it and leaves that layer without the LoRA (PLAN.md M5, e2e-qwen)."""
    from .gguf_next.kernels import lora as lora_kernels
    options = patcher.gguf_options
    fused = options.patch_dtype is None or options.precise
    dicts = [patcher.patches] + list(getattr(patcher, "hook_patches", {}).values())
    peak = 0
    for patches in dicts:
        for key, plist in patches.items():
            if not plist:
                continue
            path, _, name = key.rpartition(".")
            module = patcher.model
            try:
                for part in path.split(".") if path else ():
                    module = getattr(module, part)
            except AttributeError:
                continue
            w = getattr(module, name, None)
            if not is_quantized(w):
                continue
            shape = tuple(int(v) for v in getattr(w, "tensor_shape", w.shape))
            if (options.lora_bypass and name == "weight" and isinstance(module, GGMLOps.Linear)
                    and lora_kernels.side_terms([(plist, key)], shape) is not None):
                continue
            numel = 1
            for v in shape:
                numel *= v
            # the dequantized copy: float32 when precise_dequant patches it in float32 (ops.patches_in_float32)
            copy = 4 if options.precise and getattr(module, "float32_patching", True) else 2
            peak = max(peak, int(numel * (copy + max(_patch_peak(p, fused) for p in plist))))
    return max(0, peak - getattr(patcher.model, "_gguf_dequant_reserve", 0))

def reserve_lora_memory(base_model, reserve_bytes):
    """Make the sampler keep reserve_bytes more VRAM free (on top of the dequantization reserve); 0 removes it."""
    _wrap_memory_required(base_model)
    base_model._gguf_lora_reserve = max(0, int(reserve_bytes))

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
