# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
GGUF weights for ComfyUI's dynamic VRAM loader (the "dynamic_vram" option of Unet Loader (GGUF/Advanced)).

ComfyUI's dynamic VRAM mode (comfy-aimdo) manages weights that are its own QuantizedTensor objects: it pages
them between file, RAM and VRAM and overlaps the copies with compute. GGUF weights take part by being wrapped
in a QuantizedTensor with a "GGUFNextLayout" layout, whose dequantize() calls the same kernels as the regular
GGUF path. The approach follows Nif00/ComfyUI-GGUF (Apache-2.0), with two differences meant to keep the output
the same as the regular path:
  - each weight dequantizes in the kernel's own precision (fp16 for most types, fp32 for BF16 / Q8_K / FP4 /
    ConvRot), and ComfyUI then casts it to the compute dtype, exactly as GGMLLayer.get_weight() does;
  - the model's compute dtype is the one ComfyUI would pick for the regular path, not the one it would derive
    from the wrapped tensors (which would favour fp16).
"""
import dataclasses
import logging
import types

import gguf
import torch

import comfy.model_detection
import comfy.model_management
import comfy.utils

from .dequant import (COMFY_QTYPES, TORCH_COMPATIBLE_QTYPES, dequantize, dequantize_comfy_quant, dequantize_functions,
                      is_quantized)
from .ops import GGMLTensor

try:
    import comfy.memory_management as _memory_management
except ImportError: # ComfyUI before dynamic VRAM
    _memory_management = None

try:
    from comfy_kitchen.tensor import BaseLayoutParams, QuantizedLayout, QuantizedTensor, register_layout_class
except ImportError:
    QuantizedTensor = None

LAYOUT = "GGUFNextLayout"

def available():
    """Dynamic VRAM needs comfy_kitchen's QuantizedTensor and ComfyUI running with comfy-aimdo enabled."""
    return QuantizedTensor is not None and bool(getattr(_memory_management, "aimdo_enabled", False))

_QTYPES = {q.name: q for q in COMFY_QTYPES}
_QTYPES.update({q.name: q for q in dequantize_functions})

def _native_dtype(qtype):
    """dtype the kernel returns when no dtype is asked for (what the regular path casts from)."""
    if qtype in COMFY_QTYPES:
        return torch.float32
    block, size = gguf.GGML_QUANT_SIZES[qtype]
    probe = torch.zeros((1, size), dtype=torch.uint8)
    return dequantize(probe, qtype, (block,), dtype=None).dtype

_NATIVE_DTYPES = {}

def native_dtype(qtype):
    if qtype not in _NATIVE_DTYPES:
        _NATIVE_DTYPES[qtype] = _native_dtype(qtype)
    return _NATIVE_DTYPES[qtype]

if QuantizedTensor is not None:
    @dataclasses.dataclass(frozen=True)
    class GGUFLayoutParams(BaseLayoutParams):
        tensor_type: str = ""        # gguf.GGMLQuantizationType name, or INT8_CR / INT4_CR / INT1_CR
        convrot_groupsize: int = 0   # ConvRot types only
        quant_group: int = 0         # INT1_CR only

    class GGUFNextLayout(QuantizedLayout):
        Params = GGUFLayoutParams

        @classmethod
        def quantize(cls, tensor, **kwargs):
            raise NotImplementedError("GGUF weights can't be requantized")

        @classmethod
        def dequantize(cls, qdata, params):
            qtype = _QTYPES[params.tensor_type]
            if qtype in COMFY_QTYPES:
                view = types.SimpleNamespace(tensor_type=qtype, tensor_shape=params.orig_shape, data=qdata,
                                             comfy_scale=params.scale, convrot_groupsize=params.convrot_groupsize,
                                             comfy_quant_group=params.quant_group)
                out = dequantize_comfy_quant(view, dtype=None)
            else:
                out = dequantize(qdata, qtype, params.orig_shape, dtype=None)
            return out.to(params.orig_dtype)

        @classmethod
        def get_plain_tensors(cls, qtensor):
            return qtensor._qdata, qtensor._params.scale

        @classmethod
        def state_dict_tensors(cls, qdata, params):
            return {"": qdata}

    register_layout_class(LAYOUT, GGUFNextLayout)

def to_quantized(t):
    """A quantized GGMLTensor as a ComfyUI QuantizedTensor; unquantized ones as plain tensors."""
    if not isinstance(t, GGMLTensor):
        return t
    qtype = getattr(t, "tensor_type", None)
    raw = t.as_subclass(torch.Tensor)
    if qtype in TORCH_COMPATIBLE_QTYPES:
        return raw
    if qtype == gguf.GGMLQuantizationType.BF16: # a plain bf16 view casts to the same values as the BF16 kernel
        return raw.view(torch.bfloat16).reshape(t.tensor_shape)
    if not is_quantized(t) or qtype is None:
        return raw
    scale = getattr(t, "comfy_scale", None)
    params = GGUFLayoutParams(
        scale=scale if scale is not None else torch.ones((), dtype=torch.float32),
        orig_dtype=native_dtype(qtype),
        orig_shape=tuple(int(v) for v in t.tensor_shape),
        tensor_type=qtype.name,
        convrot_groupsize=int(getattr(t, "convrot_groupsize", 0) or 0),
        quant_group=int(getattr(t, "comfy_quant_group", 0) or 0),
    )
    return QuantizedTensor(raw, LAYOUT, params)

def quantized_state_dict(sd):
    return {k: to_quantized(v) for k, v in sd.items()}

def regular_path_unet_dtype(sd, metadata=None):
    """The compute dtype ComfyUI picks for the regular GGUF path (comfy.sd.load_diffusion_model_state_dict),
    where the quantized weights are uint8 GGMLTensors. Wrapped weights report their dequantized dtype instead,
    which would make ComfyUI prefer fp16."""
    try:
        config = comfy.model_detection.model_config_from_unet(sd, "", metadata=metadata)
        if config is None:
            return None
        return comfy.model_management.unet_dtype(
            model_params=comfy.utils.calculate_parameters(sd),
            supported_dtypes=list(config.supported_inference_dtypes),
            weight_dtype=comfy.utils.weight_dtype(sd))
    except Exception as e:
        logging.warning(f"ComfyUI-GGUF: couldn't work out the regular compute dtype ({e}), letting ComfyUI pick it")
        return None

def dequantize_bare_quantized(root, dtype):
    """Plain parameters (not a layer's weight/bias) that arrived as QuantizedTensors: dequantize them, as
    ops.dequantize_bare_tensors does for the regular path."""
    fixed = 0
    for module in root.modules():
        owned = ("weight", "bias") if hasattr(module, "comfy_cast_weights") else ()
        for store, is_param in ((module._parameters, True), (module._buffers, False)):
            for name, t in list(store.items()):
                if t is None or name in owned or not isinstance(t, QuantizedTensor):
                    continue
                new = t.dequantize().to(dtype)
                store[name] = torch.nn.Parameter(new, requires_grad=False) if is_param else new
                fixed += 1
    return fixed
