# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
comfy.lora.calculate_weight with the exact fused tail (lora_tail.py) for plain LoRA patches. GGUF layers apply
their patches after dequantization on every forward (ops.GGMLLayer.get_weight, nodes.GGUFLoraPatch), and the
tail's elementwise traffic was most of the LoRA cost (PLAN.md M3, S1: 0.29 s of an Anima step).

A patch takes the fused path only where ComfyUI would end in exactly the expression the kernel reproduces: a
LoRAAdapter (not a subclass) without DoRA scale, mid weight or reshape; no offset, no function, strength_model 1;
Python-number strength and alpha; an fp32 intermediate; a contiguous fp16/bf16/fp32 CUDA weight; the self-check
gate open; and not while torch.compile traces (dispatch.py). The factors are cast and multiplied by the same
ComfyUI and torch calls as in LoRAAdapter.calculate_weight. Every other patch goes to comfy.lora.calculate_weight
on its own, in order, which is what handing it the whole list does.

The LoRA side path (GGUF Backend Options, lora_mode bypass; not bit-identical, opt-in): a quantized Linear layer
whose patches are all plain LoRAs leaves its weight alone and adds strength · alpha/rank · up(down(x)) to its output.
Offsets (a LoRA on a slice of a fused weight, e.g. q, k and v of one qkv projection) narrow the output or the input.
"""
import logging

import torch

import comfy.lora
import comfy.model_management

from . import lora_tail
from .dispatch import is_compiling, is_oom, retry_oom

try:
    from comfy.weight_adapter.lora import LoRAAdapter
except Exception:  # a ComfyUI without weight adapters: ComfyUI's own path only
    LoRAAdapter = None


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _plain(p):
    """True if LoRAAdapter.calculate_weight would end this patch in the plain tail expression."""
    if not isinstance(p, (tuple, list)) or len(p) != 5:
        return False
    strength, v, strength_model, offset, function = p
    if type(v) is not LoRAAdapter or offset is not None or function is not None:
        return False
    if not (_number(strength) and _number(strength_model) and strength_model == 1.0):
        return False
    w = getattr(v, "weights", None)
    if not isinstance(w, (tuple, list)) or len(w) != 6 or w[3] is not None or w[4] is not None or w[5] is not None:
        return False
    return w[2] is None or _number(w[2])


def _fusable(weight, intermediate_dtype):
    return (LoRAAdapter is not None and intermediate_dtype == torch.float32 and type(weight) is torch.Tensor
            and weight.device.type == "cuda" and weight.dtype in lora_tail.TAIL_DTYPES and weight.is_contiguous()
            and lora_tail.GATE.allowed(weight.device, weight.dtype))


def _apply_plain(p, weight, key):
    """LoRAAdapter.calculate_weight for a plain patch, the tail fused."""
    strength, adapter = p[0], p[1]
    v = adapter.weights
    mat1 = comfy.model_management.cast_to_device(v[0], weight.device, torch.float32)
    mat2 = comfy.model_management.cast_to_device(v[1], weight.device, torch.float32)
    alpha = v[2] / mat2.shape[0] if v[2] is not None else 1.0
    mat1, mat2 = mat1.flatten(start_dim=1), mat2.flatten(start_dim=1)
    scale = strength * alpha
    lora_diff = None
    try:
        lora_diff = retry_oom(lambda: torch.mm(mat1, mat2).reshape(weight.shape), weight.device)
    except Exception as e:
        if not (is_oom(e) and mat1.shape[0] == weight.shape[0]):  # what LoRAAdapter logs, leaving the weight as it was
            logging.error("ERROR {} {} {}".format(adapter.name, key, e))
            return weight
    if lora_diff is None:
        # no room for the whole product: ComfyUI's code would leave this layer without the LoRA; some rows at a time
        # need a fraction of it
        for r0 in range(0, weight.shape[0], max(1, weight.shape[0] // 16)):
            w = weight[r0:r0 + max(1, weight.shape[0] // 16)]
            _tail(w, torch.mm(mat1[r0:r0 + w.shape[0]], mat2).reshape(w.shape), scale)
        return weight
    _tail(weight, lora_diff, scale)
    return weight


def _tail(weight, lora_diff, scale):
    try:
        lora_tail.tail_(weight, lora_diff, scale)
    except Exception as e:  # passed its probe but failed now: ComfyUI's expression, and the reference from now on
        lora_tail.GATE.disable(weight.device, weight.dtype, reason=e)
        lora_tail.reference_tail_(weight, lora_diff, scale)


def calculate_weight(patches, weight, key, intermediate_dtype=torch.float32, original_weights=None):
    """comfy.lora.calculate_weight(patches, weight, key, intermediate_dtype, original_weights), bit for bit."""
    if is_compiling() or not _fusable(weight, intermediate_dtype):
        return comfy.lora.calculate_weight(patches, weight, key, intermediate_dtype, original_weights)
    for p in patches:
        if _plain(p) and _fusable(weight, intermediate_dtype):
            weight = _apply_plain(p, weight, key)
        else:
            weight = comfy.lora.calculate_weight([p], weight, key, intermediate_dtype, original_weights)
    return weight


def _side_term(p, rows, cols):
    """(scale, up, down, offset) when patch p is a plain LoRA (as _plain, an offset along either dim of a 2-D weight
    allowed) whose factors fit the weight or its slice; else None."""
    if not isinstance(p, (tuple, list)) or len(p) != 5:
        return None
    strength, v, strength_model, offset, function = p
    if type(v) is not LoRAAdapter or function is not None:
        return None
    if not (_number(strength) and _number(strength_model) and strength_model == 1.0):
        return None
    w = getattr(v, "weights", None)
    if not isinstance(w, (tuple, list)) or len(w) != 6 or w[3] is not None or w[4] is not None or w[5] is not None:
        return None
    up, down, alpha = w[0], w[1], w[2]
    if not (alpha is None or _number(alpha)) or not isinstance(up, torch.Tensor) or not isinstance(down, torch.Tensor):
        return None
    if offset is not None:
        if not isinstance(offset, (tuple, list)) or len(offset) != 3 or offset[0] not in (0, 1):
            return None
        dim, start, length = (int(x) for x in offset)
        if start < 0 or length <= 0 or start + length > (rows, cols)[dim]:
            return None
        rows, cols = (length, cols) if dim == 0 else (rows, length)
        offset = (dim, start, length)
    if up.dim() < 2 or down.dim() < 2:
        return None
    rank = down.shape[0]
    if up.shape[0] != rows or up.numel() != rows * rank or down.numel() != rank * cols:
        return None
    return (strength * (alpha / rank if alpha is not None else 1.0), up, down, offset)


def side_terms(entries, shape):
    """The patches on a weight (GGMLTensor.patches: [(patches, key)]) as side-path terms, when the weight is 2-D and
    every patch is a plain LoRA that fits it; else None, and the weight takes all of them as before: other patches
    don't commute with a LoRA kept out of the weight (DoRA normalizes it, GLoRA reads it, a set patch replaces it)."""
    if len(shape) != 2:
        return None
    rows, cols = int(shape[0]), int(shape[1])
    terms = []
    for patches, _key in entries:
        for p in patches:
            t = _side_term(p, rows, cols)
            if t is None:
                return None
            terms.append(t)
    return terms


def add_side_path(out, x, terms):
    """out + Σ scale · up(down(x)) over the side-path terms, in place: down(x) in the activations' dtype, then one GEMM
    per term that adds scale · (down(x) · upᵀ) to the output (or its slice) in its float32 epilogue, rounding once.
    The factors are cast to the activations' device and dtype per call, as the exact path casts them to float32."""
    if not out.is_contiguous():
        out = out.contiguous()
    o = out.view(-1, out.shape[-1])
    xs = x.reshape(-1, x.shape[-1])
    for scale, up, down, offset in terms:
        d = comfy.model_management.cast_to_device(down, x.device, x.dtype).flatten(start_dim=1)
        u = comfy.model_management.cast_to_device(up, x.device, x.dtype).flatten(start_dim=1)
        xi, oi = xs, o
        if offset is not None:
            if offset[0] == 0:
                oi = o.narrow(1, offset[1], offset[2])
            else:
                xi = xs.narrow(1, offset[1], offset[2])
        oi.addmm_(torch.mm(xi, d.t()), u.t(), alpha=scale)
    return out
