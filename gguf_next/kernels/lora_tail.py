# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Exact fused LoRA tail (PLAN.md §4.7, spike S5). ComfyUI's LoRAAdapter ends every plain LoRA patch with

    weight += ((strength * alpha) * lora_diff).type(weight.dtype)      # lora_diff: fp32, from torch.mm

three elementwise kernels: an fp32 multiply (the Python scalar rounded to fp32, as PyTorch's opmath does), the
rounding to the weight's dtype, and an add computed in fp32 and rounded back. That is about 20 bytes of memory
traffic per element on a bf16/fp16 weight. tail_() does the same roundings in one pass (8 bytes per element), with
FMA contraction off, so that the product is rounded before the add even on fp32 weights.
"""
import math

import torch

from .dispatch import HAS_TRITON, Gate

TAIL_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
BLOCK = 1024
_kernel = None


def _build():
    global _kernel
    if _kernel is None:
        import triton
        import triton.language as tl

        @triton.jit
        def lora_tail_kernel(w_ptr, d_ptr, s, n, BLOCK: tl.constexpr):
            offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            w = tl.load(w_ptr + offs, mask=mask)
            d = tl.load(d_ptr + offs, mask=mask)
            t = (d * s).to(w.dtype)  # fp32 product, rounded to the weight's dtype
            tl.store(w_ptr + offs, (w.to(tl.float32) + t.to(tl.float32)).to(w.dtype), mask=mask)  # fp32 add, rounded

        _kernel = (lora_tail_kernel, triton.cdiv)
    return _kernel


def reference_tail_(weight, lora_diff, scale):
    """ComfyUI's expression (function = identity), scale = strength * alpha as computed by LoRAAdapter."""
    weight += (scale * lora_diff).type(weight.dtype)
    return weight


def tail_(weight, lora_diff, scale):
    """reference_tail_ in one kernel, in place. weight: a contiguous CUDA tensor in TAIL_DTYPES; lora_diff: a
    contiguous fp32 tensor of the same shape on the same device; scale: a Python number."""
    n = weight.numel()
    if n:
        kernel, cdiv = _build()
        kernel[(cdiv(n, BLOCK),)](weight, lora_diff, float(scale), n, BLOCK=BLOCK, enable_fp_fusion=False)
    return weight


_SCALES = (1.0, 0.7, -1.0, 2.5, 0.0, -0.0, 1 / 3, 1e-30, 6.02e23, 1e300, -math.inf)


def _probe(device, dtype):
    """None when tail_ matches reference_tail_ bit for bit on this device and dtype: ordinary values, and every
    special weight value against every special lora_diff value (inf, NaN, signed zero, subnormals, extremes),
    under several scales including 0, -0, a value that overflows fp32 and -inf; a ragged last block."""
    if not HAS_TRITON or device.type != "cuda" or dtype not in TAIL_DTYPES:
        return "needs Triton, a CUDA device and an fp16/bf16/fp32 weight"
    fi = torch.finfo(dtype)
    sw = torch.tensor([0.0, -0.0, math.inf, -math.inf, math.nan, fi.tiny / 4, -fi.tiny / 4, fi.tiny, fi.max, -fi.max,
                       1.0, -1.0, 3.0e-3], dtype=torch.float32).to(dtype)
    sd = torch.tensor([0.0, -0.0, math.inf, -math.inf, math.nan, 1e-45, -1e-45, 1.1754942e-38, 3.0e38, -3.0e38, 1.0,
                       -2.0e-3, 65504.0, 70000.0], dtype=torch.float32)
    gen = torch.Generator().manual_seed(1234)
    n = 3 * BLOCK + 37
    w = (torch.randn(n, generator=gen) * 0.05).to(dtype)
    d = torch.randn(n, generator=gen) * 0.01
    cross_w, cross_d = sw.repeat_interleave(len(sd)), sd.repeat(len(sw))
    w[:cross_w.numel()], d[:cross_d.numel()] = cross_w, cross_d
    w, d = w.to(device), d.to(device)
    iview = torch.int32 if dtype == torch.float32 else torch.int16
    for scale in _SCALES:
        ref = reference_tail_(w.clone(), d, scale)
        got = tail_(w.clone(), d, scale)
        if not torch.equal(ref.view(iview), got.view(iview)):
            bad = int((ref.view(iview) != got.view(iview)).sum())
            return f"{bad} of {n} values differ from the reference at scale {scale}"
    return None


GATE = Gate("LoRA tail", _probe)
