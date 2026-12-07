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
"""
import logging

import torch

import comfy.lora
import comfy.model_management

from . import lora_tail
from .dispatch import is_compiling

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
    try:
        lora_diff = torch.mm(mat1.flatten(start_dim=1), mat2.flatten(start_dim=1)).reshape(weight.shape)
    except Exception as e:  # what LoRAAdapter logs, leaving the weight as it was
        logging.error("ERROR {} {} {}".format(adapter.name, key, e))
        return weight
    del mat1, mat2
    scale = strength * alpha
    try:
        lora_tail.tail_(weight, lora_diff, scale)
    except Exception as e:  # passed its probe but failed now: ComfyUI's expression, and the reference from now on
        lora_tail.GATE.disable(weight.device, weight.dtype, reason=e)
        lora_tail.reference_tail_(weight, lora_diff, scale)
    return weight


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
