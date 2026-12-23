# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
# Modified by ComfyUI-GGUF-Next: extra layer types, quantized embedding row-gather, dequant-on-copy at load,
# large embedding tables not allocated before load, per-model options (gguf_next/options.py)
import torch
import logging
import threading
import contextlib

import comfy.ops
import comfy.lora
import comfy.model_management
from .dequant import dequantize_tensor, dequantize, is_quantized, dequantize_functions, regular_hadamard, COMFY_QTYPES
from .gguf_next import options as gguf_options
from .gguf_next.format import qtypes
from .gguf_next.kernels import dequant_compat, int8 as int8_kernels, lora as lora_kernels
from .gguf_next.kernels.dispatch import is_oom, retry_oom

def chained_hasattr(obj, chained_attr):
    probe = obj
    for attr in chained_attr.split('.'):
        if hasattr(probe, attr):
            probe = getattr(probe, attr)
        else:
            return False
    return True

# A bakcward and forward compatible way to get `torch.compiler.disable`.
def get_torch_compiler_disable_decorator():
    def dummy_decorator(*args, **kwargs):
        def noop(x):
            return x
        return noop

    from packaging import version

    if not chained_hasattr(torch, "compiler.disable"):
        logging.info("ComfyUI-GGUF: Torch too old for torch.compile - bypassing")
        return dummy_decorator # torch too old
    elif version.parse(torch.__version__) >= version.parse("2.8"):
        logging.info("ComfyUI-GGUF: Allowing full torch compile")
        return dummy_decorator # torch compile works
    if chained_hasattr(torch, "_dynamo.config.nontraceable_tensor_subclasses"):
        logging.info("ComfyUI-GGUF: Allowing full torch compile (nightly)")
        return dummy_decorator # torch compile works, nightly before 2.8 release
    else:
        logging.info("ComfyUI-GGUF: Partial torch compile only, consider updating pytorch")
        return torch.compiler.disable

torch_compiler_disable = get_torch_compiler_disable_decorator()

# `comfy.ops.cast_to` is scheduled for removal upstream, prefer model_management
_cast_to = getattr(comfy.model_management, "cast_to", None) or comfy.ops.cast_to

_TENSOR_COPY = torch.Tensor.copy_

def _copy_convrot_attrs(src, dst):
    # ConvRot tensors (INT8_CR / INT4_CR / INT1_CR) carry their scales and group sizes
    if hasattr(src, "comfy_scale"):
        dst.comfy_scale = src.comfy_scale
        dst.convrot_groupsize = getattr(src, "convrot_groupsize", 0)
        dst.comfy_quant_group = getattr(src, "comfy_quant_group", 0)

class GGMLTensor(torch.Tensor):
    """
    Main tensor-like class for storing quantized weights
    """
    def __init__(self, *args, tensor_type, tensor_shape, patches=None, **kwargs):
        super().__init__()
        self.tensor_type = tensor_type
        self.tensor_shape = tensor_shape
        self.patches = [] if patches is None else patches

    def __new__(cls, *args, tensor_type, tensor_shape, patches=None, **kwargs):
        return super().__new__(cls, *args, **kwargs)

    def to(self, *args, **kwargs):
        new = super().to(*args, **kwargs)
        new.tensor_type = getattr(self, "tensor_type", None)
        new.tensor_shape = getattr(self, "tensor_shape", new.data.shape)
        new.patches = getattr(self, "patches", []).copy()
        _copy_convrot_attrs(self, new)
        return new

    def clone(self, *args, **kwargs):
        return self

    def detach(self, *args, **kwargs):
        return self

    def copy_(self, *args, **kwargs):
        # fixes .weight.copy_ in comfy/clip_model/CLIPTextModel
        try:
            return super().copy_(*args, **kwargs)
        except Exception as e:
            logging.warning(f"ignoring 'copy_' on tensor: {e}")

    def new_empty(self, size, *args, **kwargs):
        # Intel Arc fix, ref#50
        new_tensor = super().new_empty(size, *args, **kwargs)
        new = GGMLTensor(
                new_tensor,
                tensor_type = getattr(self, "tensor_type", None),
                tensor_shape = size,
                patches = getattr(self, "patches", []).copy()
        )
        _copy_convrot_attrs(self, new)
        return new

    @property
    def shape(self):
        if not hasattr(self, "tensor_shape"):
            self.tensor_shape = self.size()
        return self.tensor_shape

def _dequant_on_copy_torch_function(cls, func, types, args=(), kwargs=None):
    # A quantized tensor being copied into a regular parameter/buffer
    # (i.e. a module that isn't one of our GGML layers, like a bare
    # nn.Parameter `scale_shift_table` or `modulation`). Copying raw
    # quant blocks would silently corrupt it, so dequantize first.
    if func is _TENSOR_COPY and len(args) >= 2:
        dst, src = args[0], args[1]
        if isinstance(src, GGMLTensor) and not isinstance(dst, GGMLTensor) and is_quantized(src):
            src = dequantize_tensor(src, dtype=dst.dtype)
            if isinstance(src, GGMLTensor):
                src = src.as_subclass(torch.Tensor)
            with torch._C.DisableTorchFunctionSubclass():
                return _TENSOR_COPY(dst, src, *args[2:], **(kwargs or {}))
    return _BASE_TORCH_FUNCTION(cls, func, types, args, kwargs)

_BASE_TORCH_FUNCTION = torch.Tensor.__torch_function__.__func__

def dequantize_bare_tensors(root, dtype, plain_unquantized=False):
    """Dequantize quantized tensors that ended up outside a GGML layer: bare nn.Parameters and
    buffers such as Fibo2's perceiver.latent_queries, scale_shift_table or modulation.
    dequant_on_copy() covers this when the state dict is copied into the model, but ComfyUI's
    dynamic VRAM loader assigns the tensors instead (load_state_dict(assign=True)), which would
    leave raw quant blocks (e.g. BF16 as uint8 bytes) in the model. Returns the number fixed.
    plain_unquantized: unquantized ones (F32, F16) become plain tensors too, same storage: an assigned GGMLTensor
    hands its class to everything computed from it (GPT-OSS's router and attention sinks, the text encoder's output),
    and GGMLTensor.clone() returns the tensor itself."""
    fixed = 0
    for module in root.modules():
        owned = module.ggml_params if isinstance(module, GGMLLayer) else ()
        for store, is_param in ((module._parameters, True), (module._buffers, False)):
            for name, t in list(store.items()):
                if t is None or name in owned or not isinstance(t, GGMLTensor):
                    continue
                if not is_quantized(t):
                    if plain_unquantized:
                        plain = t.as_subclass(torch.Tensor)
                        store[name] = torch.nn.Parameter(plain, requires_grad=False) if is_param else plain
                    continue
                new = dequantize_tensor(t, dtype=dtype)
                if isinstance(new, GGMLTensor):
                    new = new.as_subclass(torch.Tensor)
                store[name] = torch.nn.Parameter(new, requires_grad=False) if is_param else new
                fixed += 1
    return fixed

_load_ctx = {"depth": 0, "lock": threading.Lock()}

@contextlib.contextmanager
def dequant_on_copy():
    """
    Active only while a state dict is being loaded into a model. Kept out of
    inference on purpose: a custom __torch_function__ on GGMLTensor breaks
    torch.compile (TorchCompileModel) of the whole model.
    """
    with _load_ctx["lock"]:
        if _load_ctx["depth"] == 0:
            GGMLTensor.__torch_function__ = classmethod(_dequant_on_copy_torch_function)
        _load_ctx["depth"] += 1
    try:
        yield
    finally:
        with _load_ctx["lock"]:
            _load_ctx["depth"] -= 1
            if _load_ctx["depth"] == 0:
                del GGMLTensor.__torch_function__

def _int8_probe_blocks(kind, n):
    block_size, type_size = qtypes.GGML_QUANT_SIZES[qtypes.member(kind)]
    return dequant_compat.probe_blocks(kind, type_size, "sane", n // block_size)

def weight_rows(weight, dtype):
    """A quantized 2-D weight dequantized some rows at a time (int8_kernels.SCALE_CHUNK values): the first INT8 call of a
    layer looks at its whole weight, and in one piece that takes more VRAM than any later call."""
    rows, cols = weight.tensor_shape
    raw = torch.Tensor(weight.data)
    step = int8_kernels.chunk_rows(cols)
    if weight.tensor_type in COMFY_QTYPES or raw.dim() != 2 or raw.shape[0] != rows:
        yield from _plain(dequantize_tensor(weight, dtype=dtype, compile=False)).split(step)
        return
    for r0 in range(0, rows, step):
        part = raw[r0:r0 + step]
        yield _plain(dequantize_tensor(GGMLTensor(part, tensor_type=weight.tensor_type, tensor_shape=torch.Size((part.shape[0], cols))),
                                       dtype=dtype, compile=False))

_int8_probe_tools = (
    lambda kind, blocks, shape: dequantize(blocks, qtypes.member(kind), shape, dtype=None, out_dtype=torch.float16, compile=False),
    _int8_probe_blocks, lambda device: regular_hadamard(int8_kernels.GROUP, device))
INT8_GATE = int8_kernels.make_gate(*_int8_probe_tools)
INT8_GAIN = int8_kernels.Gain(*_int8_probe_tools)

class GGMLLayer(torch.nn.Module):
    """
    This (should) be responsible for de-quantizing on the fly
    """
    comfy_cast_weights = True
    ggml_params = ("weight", "bias") # dequantized by the layer itself (dequantize_bare_tensors leaves them)
    float32_patching = True # precise_dequant patches this layer's weights in float32 (not MoE banks: twice the VRAM)
    dequant_dtype = None
    patch_dtype = None
    largest_layer = False
    torch_compatible_tensor_types = {None, qtypes.member("F32"), qtypes.member("F16")}

    def is_ggml_quantized(self, *, weight=None, bias=None):
        if weight is None:
            weight = getattr(self, "weight", None)
        if bias is None:
            bias = getattr(self, "bias", None)
        return is_quantized(weight) or is_quantized(bias)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        weight, bias = state_dict.get(f"{prefix}weight"), state_dict.get(f"{prefix}bias")
        # NOTE: using modified load for linear due to not initializing on creation, see GGMLOps todo
        if self.is_ggml_quantized(weight=weight, bias=bias) or isinstance(self, torch.nn.Linear):
            return self.ggml_load_from_state_dict(state_dict, prefix, *args, **kwargs)
        # Not strictly required, but fixes embedding shape mismatch. Threshold set in loader.py
        if isinstance(self, torch.nn.Embedding) and self.weight.shape[0] >= (64 * 1024):
            return self.ggml_load_from_state_dict(state_dict, prefix, *args, **kwargs)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def ggml_load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        prefix_len = len(prefix)
        for k,v in state_dict.items():
            if k[prefix_len:] == "weight":
                self.weight = torch.nn.Parameter(v, requires_grad=False)
                self.__dict__.pop("_gguf_int8", None)
            elif k[prefix_len:] == "bias" and v is not None:
                self.bias = torch.nn.Parameter(v, requires_grad=False)
            else:
                unexpected_keys.append(k)

        # For Linear layer with missing weight
        if self.weight is None and isinstance(self, torch.nn.Linear):
            v = torch.zeros(self.out_features, self.in_features) # nn.Linear's layout: [out, in]
            self.weight = torch.nn.Parameter(v, requires_grad=False)
            missing_keys.append(prefix+"weight")

        # A large embedding table the file doesn't have, never allocated (GGMLOps.Embedding): allocate it now,
        # uninitialized, as 0.1.3 did when the layer was built
        if isinstance(self, torch.nn.Embedding) and is_unallocated(self.weight):
            w = self.weight
            self.weight = torch.nn.Parameter(torch.empty(tuple(w.shape), dtype=w.dtype, device=w.device))

        # for vram estimation (TODO: less fragile logic?)
        if getattr(self.weight, "is_largest_weight", False):
            self.largest_layer = True

    def _save_to_state_dict(self, *args, **kwargs):
        if self.is_ggml_quantized():
            return self.ggml_save_to_state_dict(*args, **kwargs)
        return super()._save_to_state_dict(*args, **kwargs)

    def ggml_save_to_state_dict(self, destination, prefix, keep_vars):
        # This is a fake state dict for vram estimation
        weight = torch.zeros_like(self.weight, device=torch.device("meta"))
        destination[prefix + "weight"] = weight
        if self.bias is not None:
            bias = torch.zeros_like(self.bias, device=torch.device("meta"))
            destination[prefix + "bias"] = bias

        # Take into account space required for dequantizing the largest tensor
        if self.largest_layer:
            shape = getattr(self.weight, "tensor_shape", self.weight.shape)
            dtype = self.dequant_dtype if self.dequant_dtype and self.dequant_dtype != "target" else torch.float16
            temp = torch.empty(*shape, device=torch.device("meta"), dtype=dtype)
            destination[prefix + "temp.weight"] = temp

    def options_in_effect(self):
        """(dequant_dtype, patch_dtype, compile) for this layer: its model's options (gguf_next/options.py), or 0.1.3's
        process-wide state (the class attributes the last loader set, compile None) for a layer outside the GGUF
        loaders and for a model passed through GGUF Legacy Processing (v0.1.3). The loaders' dtype options were
        GGMLOps.Linear's in 0.1.3, so they still apply to Linear layers only. GGUF Backend Options' precise
        dequantization: every layer computes in float32 and rounds once, LoRAs in float32 too."""
        slot = self.__dict__.get("_gguf_slot")
        if slot is None or slot.options.legacy:
            return self.dequant_dtype, self.patch_dtype, None
        opts = slot.options
        if opts.precise:
            return torch.float32, None, True
        if isinstance(self, GGMLOps.Linear):
            return opts.dequant_dtype, opts.patch_dtype, opts.compile_dequant
        return self.dequant_dtype, self.patch_dtype, opts.compile_dequant

    def patches_in_float32(self):
        """GGUF Backend Options' precise_dequant: a patched weight is dequantized and patched in float32 and rounded
        once, by the caller's cast. Rounded to bf16 first, a weight keeps only part of a LoRA whose change is below
        bf16's resolution (Anima's turbo LoRA: 71% in the median layer, PLAN.md M11)."""
        slot = self.__dict__.get("_gguf_slot")
        return slot is not None and slot.options.precise and not slot.options.legacy and self.float32_patching

    def lora_side_terms(self):
        """A list to collect the LoRAs this layer applies as a side path on the activations (GGUF Backend Options,
        lora_mode bypass), or None: the patches go into the weight, as always."""
        slot = self.__dict__.get("_gguf_slot")
        if slot is not None and slot.options.lora_bypass and not slot.options.legacy:
            return []
        return None

    def get_weight(self, tensor, dtype, bypass=None):
        if tensor is None:
            return

        entries = getattr(tensor, "patches", [])
        if bypass is not None and entries:
            # plain LoRAs only, all of them or none (lora_kernels.side_terms): the caller adds them to its output
            terms = lora_kernels.side_terms(entries, getattr(tensor, "tensor_shape", tensor.shape))
            if terms is not None:
                bypass.extend(terms)
                entries = []

        # consolidate and load patches to GPU in async
        patch_list = []
        device = tensor.device
        key = None
        for patches, key in entries: # noqa: B007 - the last key is used below
            patch_list += move_patch_to_device(patches, device)

        # dequantize tensor while patches load
        dequant_dtype, patch_dtype, compile = self.options_in_effect()
        if patch_list and self.patches_in_float32():
            dtype = torch.float32
        weight = dequantize_tensor(tensor, dtype, dequant_dtype, compile=compile)

        # prevent propagating custom tensor class
        if isinstance(weight, GGMLTensor):
            weight = torch.Tensor(weight) # NOTE: as_subclass() breaks torch.compile here

        # apply patches (comfy.lora.calculate_weight, a plain LoRA's tail fused into one exact kernel on CUDA)
        if len(patch_list) > 0:
            if patch_dtype is None:
                weight = lora_kernels.calculate_weight(patch_list, weight, key)
            else:
                # for testing, may degrade image quality
                patch_dtype = dtype if patch_dtype == "target" else patch_dtype
                weight = lora_kernels.calculate_weight(patch_list, weight, key, patch_dtype)
        return weight

    @torch_compiler_disable()
    def cast_bias_weight(s, input=None, dtype=None, device=None, bias_dtype=None, bypass=None, weight=None):
        if input is not None:
            if dtype is None:
                dtype = getattr(input, "dtype", torch.float32)
            if bias_dtype is None:
                bias_dtype = dtype
            if device is None:
                device = input.device

        # ComfyUI's weight/bias functions (ModelPatcher.add_weight_wrapper, LowVramPatch), applied as its own
        # cast_bias_weight does: after the cast, on a copy, since they may change the tensor in place and an
        # unquantized weight already in place comes back as the parameter's own storage
        weight_fns = getattr(s, "weight_function", None) or ()
        bias_fns = getattr(s, "bias_function", None) or ()

        bias = None
        non_blocking = comfy.model_management.device_supports_non_blocking(device)
        if s.bias is not None:
            bias = s.get_weight(s.bias.to(device), dtype)
            bias = _cast_to(bias, bias_dtype, device, non_blocking=non_blocking, copy=bool(bias_fns))
            for f in bias_fns:
                bias = f(bias)

        weight = s.get_weight(s.weight.to(device) if weight is None else weight, dtype, bypass=bypass)
        weight = _cast_to(weight, dtype, device, non_blocking=non_blocking, copy=bool(weight_fns))
        for f in weight_fns:
            weight = f(weight)
        return weight, bias

    def forward_comfy_cast_weights(self, input, *args, **kwargs):
        if self.is_ggml_quantized():
            out = self.forward_ggml_cast_weights(input, *args, **kwargs)
        else:
            out = super().forward_comfy_cast_weights(input, *args, **kwargs)

        # non-ggml forward might still propagate custom tensor class
        if isinstance(out, GGMLTensor):
            out = torch.Tensor(out)
        return out

    def forward_ggml_cast_weights(self, input):
        raise NotImplementedError

# Some model code reads a layer's weight directly through the module-level comfy.ops.cast_bias_weight
# (or CastBiasWeightContext) instead of calling the layer: Qwen3.5's linear-attention decode step,
# the logits of an untied lm_head during text generation. That function knows nothing about GGML
# blocks and would hand out raw quant data, so route our quantized layers to their own dequantizing
# cast. Everything else goes to ComfyUI's function unchanged.
_COMFY_CAST_BIAS_WEIGHT = comfy.ops.cast_bias_weight

def _plain(t):
    return t.as_subclass(torch.Tensor) if isinstance(t, GGMLTensor) else t

_CAST_PARAMS = ("input", "dtype", "device", "bias_dtype", "offloadable")

def ggml_aware_cast_bias_weight(s, *args, **kwargs):
    # comfy.ops.cast_bias_weight's parameters after `s` differ between ComfyUI versions (offloadable, compute_dtype,
    # want_requant came later), so the call is passed on exactly as made: 0.1.3 always passed offloadable, which
    # ComfyUI before v0.3.68 doesn't take
    if isinstance(s, GGMLLayer):
        a = dict(zip(_CAST_PARAMS, args))
        a.update((k, kwargs[k]) for k in _CAST_PARAMS if k in kwargs)
        weight, bias = s.cast_bias_weight(a.get("input"), dtype=a.get("dtype"), device=a.get("device"), bias_dtype=a.get("bias_dtype"))
        return (weight, bias, None) if a.get("offloadable", False) else (weight, bias)
    out = _COMFY_CAST_BIAS_WEIGHT(s, *args, **kwargs)
    return out

if getattr(comfy.ops.cast_bias_weight, "__name__", "") != "ggml_aware_cast_bias_weight":
    comfy.ops.cast_bias_weight = ggml_aware_cast_bias_weight

class GGMLOps(comfy.ops.manual_cast):
    """
    Dequantize weights on the fly before doing the compute
    """
    class Linear(GGMLLayer, comfy.ops.manual_cast.Linear):
        def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
            torch.nn.Module.__init__(self)
            # TODO: better workaround for reserved memory spike on windows
            # Issue is with `torch.empty` still reserving the full memory for the layer
            # Windows doesn't over-commit memory so without this 24GB+ of pagefile is used
            self.in_features = in_features
            self.out_features = out_features
            self.weight = None
            self.bias = None

        def forward_ggml_cast_weights(self, input):
            slot = self.__dict__.get("_gguf_slot")
            if slot is not None and not int8_kernels.is_compiling():
                if slot.options.int8_on:
                    out = self.forward_int8(input, slot)
                    if out is not None:
                        return out
                if slot.ring is not None:
                    return self.forward_offloaded(input, slot)
            return self.forward_float(input)

        def forward_float(self, input, weight=None):
            """weight: the layer's weight already on the input's device, or None."""
            terms = self.lora_side_terms()
            weight, bias = self.cast_bias_weight(input, bypass=terms, weight=weight)
            out = torch.nn.functional.linear(input, weight, bias)
            if terms:
                out = lora_kernels.add_side_path(out, input, terms)
            return out

        def offloaded_data(self):
            """The raw blocks of a quantized weight that is in RAM, or None."""
            return _plain(self.weight.data) if is_quantized(self.weight) and self.weight.device.type == "cpu" else None

        def weight_on(self, device, slot):
            """The layer's weight on the device: an offloaded one through the model's WeightRing, valid until the next
            layer asks for its own."""
            weight = self.weight
            if slot.ring is not None and slot.ring.device == device:
                data = slot.ring.take(self, GGMLOps.Linear.offloaded_data)
                if data is not None:
                    new = GGMLTensor(data, tensor_type=weight.tensor_type, tensor_shape=weight.tensor_shape,
                                     patches=list(getattr(weight, "patches", [])))
                    _copy_convrot_attrs(weight, new)
                    return new
            return weight.to(device)

        def forward_offloaded(self, input, slot):
            if self.offloaded_data() is None or input.device.type != "cuda":
                return self.forward_float(input)
            return self.forward_float(input, self.weight_on(input.device, slot))

        def forward_int8(self, input, slot):
            """The layer in INT8 (gguf_next/kernels/int8.py), or None where this call computes in float: an unsupported device, few tokens, a weight kept in high precision (BF16) or whose rows aren't
            whole rotation groups, a patch other than a plain LoRA, a weight wrapper, under torch.compile, after the
            kernels failed for this type, or a layer that was too far off at its first call."""
            weight, shape = self.weight, tuple(getattr(self.weight, "tensor_shape", ()))
            if (int8_kernels.is_compiling() or not is_quantized(weight) or weight.tensor_type is qtypes.member("BF16")
                    or len(shape) != 2 or input.numel() < int8_kernels.MIN_TOKENS * shape[1]
                    or getattr(self, "weight_function", None) or getattr(self, "bias_function", None)):
                return None
            device, name = input.device, weight.tensor_type.name
            on_cpu = device.type == "cpu"
            if input.dtype not in (torch.bfloat16, torch.float16) and not (on_cpu and input.dtype == torch.float32):
                return None
            reason = int8_kernels.unsupported(device)
            if reason:
                gguf_options.warn_once(slot, "int8", f"INT8 compute {reason}; the model computes in float",
                                       logging.INFO if slot.options.int8 == "auto" else logging.WARNING)
                return None
            terms = lora_kernels.side_terms(getattr(weight, "patches", []), shape)
            kind = int8_kernels.kind_of(name, device)
            if terms is None or (kind not in int8_kernels.CONVROT and shape[1] % int8_kernels.GROUP):
                return None
            state = self.__dict__.get("_gguf_int8")
            if state is None or state.device != device:
                state = int8_kernels.LayerState(device)
            if state.error is not None and not state.error <= slot.options.int8_max_error:
                return None
            if not INT8_GATE.allowed(device, kind):
                return None
            if slot.options.int8 == "auto" and not on_cpu and not INT8_GAIN.enough(device, kind, name):
                return None
            on_device = weight if on_cpu else self.weight_on(device, slot)
            try:
                bias = None if self.bias is None else _plain(self.get_weight(self.bias.to(device), input.dtype))
                run = self.int8_on_cpu if on_cpu else self.int8_on_gpu

                def compute():
                    out = run(input, on_device, kind, shape, bias, state, slot)
                    if out is not None and state.error is None:
                        rows = weight_rows(on_device, torch.float32 if on_cpu else torch.float16)
                        state.error = int8_kernels.layer_error(input, out, rows, bias)
                    return out
                out = retry_oom(compute, device)
                if out is None:
                    return None
            except comfy.model_management.OOM_EXCEPTION:
                raise
            except Exception as e:  # a launch error after the probe passed
                if is_oom(e):
                    raise
                INT8_GATE.disable(device, kind, reason=e)
                return None
            self.__dict__["_gguf_int8"] = state
            if not state.error <= slot.options.int8_max_error: # also for NaN
                state.packed = None
                # the weight is here already
                return None if on_cpu else self.forward_float(input, on_device)
            return lora_kernels.add_side_path(out, input, terms) if terms else out

        def int8_on_gpu(self, input, weight, kind, shape, bias, state, slot):
            """The weight becomes INT8 on every call. The row scales depend on the file's weight alone, so the first
            call keeps them (4 bytes per row, twice)."""
            data = torch.Tensor(weight.data)
            if kind in int8_kernels.CONVROT:  # rotated codes as they are in the file
                if state.scale is None:
                    self.keep_scale(state, slot, weight.comfy_scale.to(weight.device, torch.float32).reshape(-1).expand(shape[0]))
                codes = data.view(torch.int8).reshape(shape) if kind == "INT8_CR" else int8_kernels.unpack4(data, shape)
                return int8_kernels.linear(input, codes, state.scale, bias, getattr(weight, "convrot_groupsize", 0))
            if state.scale is None:
                self.keep_scale(state, slot, int8_kernels.row_scales(
                    weight_rows(weight, torch.float16), regular_hadamard(int8_kernels.GROUP, weight.device)))
            if kind == "dense":
                data = _plain(dequantize_tensor(weight, dtype=torch.float16, compile=False))
            return int8_kernels.multiply(input, data, kind, shape, state.scale, state.inv_scale, bias)

        @staticmethod
        def keep_scale(state, slot, scale):
            if slot.scales is None: # a layer without a GGUF patcher
                slot.scales = int8_kernels.ScaleStore(scale.numel())
            state.scale, state.inv_scale = slot.scales.keep(scale)

        def int8_on_cpu(self, input, weight, kind, shape, bias, state, slot):
            """The INT8 weight is kept in RAM; None when that would leave too little of it."""
            h = regular_hadamard(int8_kernels.GROUP, weight.device)
            if state.packed is None:
                auto = slot.options.int8 == "auto"
                if not int8_kernels.fits_in_ram(shape[0] * shape[1], int8_kernels.AUTO_SPARE if auto else 0.0):
                    gguf_options.warn_once(slot, ("int8", "ram"), "not enough free RAM to keep every layer in INT8; the "
                                           "remaining layers compute in float", logging.INFO if auto else logging.WARNING)
                    return None
                dense = _plain(dequantize_tensor(weight, dtype=torch.float32, compile=False))
                state.packed = int8_kernels.pack_cpu(dense, int8_kernels.row_scales(dense, h), h)
            return int8_kernels.linear_cpu(input, state.packed, h, bias)

    class Conv1d(GGMLLayer, comfy.ops.manual_cast.Conv1d):
        def forward_ggml_cast_weights(self, input):
            weight, bias = self.cast_bias_weight(input)
            return self._conv_forward(input, weight, bias)

    class Conv2d(GGMLLayer, comfy.ops.manual_cast.Conv2d):
        def forward_ggml_cast_weights(self, input):
            weight, bias = self.cast_bias_weight(input)
            return self._conv_forward(input, weight, bias)

    class Conv3d(GGMLLayer, comfy.ops.manual_cast.Conv3d):
        def forward_ggml_cast_weights(self, input, autopad=None):
            weight, bias = self.cast_bias_weight(input)
            if autopad is None:
                return self._conv_forward(input, weight, bias)
            return self._conv_forward(input, weight, bias, autopad=autopad)

    class ConvTranspose1d(GGMLLayer, comfy.ops.manual_cast.ConvTranspose1d):
        def forward_ggml_cast_weights(self, input, output_size=None):
            output_padding = self._output_padding(
                input, output_size, self.stride, self.padding, self.kernel_size, 1, self.dilation)
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.conv_transpose1d(
                input, weight, bias, self.stride, self.padding, output_padding, self.groups, self.dilation)

    class ConvTranspose2d(GGMLLayer, comfy.ops.manual_cast.ConvTranspose2d):
        def forward_ggml_cast_weights(self, input, output_size=None):
            output_padding = self._output_padding(
                input, output_size, self.stride, self.padding, self.kernel_size, 2, self.dilation)
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.conv_transpose2d(
                input, weight, bias, self.stride, self.padding, output_padding, self.groups, self.dilation)

    class Embedding(GGMLLayer, comfy.ops.manual_cast.Embedding):
        def __init__(self, num_embeddings, embedding_dim, *args, **kwargs):
            # A table of 64k rows or more always gets the file's tensor at load (GGMLLayer._load_from_state_dict), so
            # it isn't allocated first, as Linear isn't: a zero-stride placeholder of the same shape and dtype
            # (Gemma 4's 262k x 3840 table: 2 GB of commit charge on Windows, which doesn't overcommit)
            if num_embeddings >= 64 * 1024 and len(args) < 6 and kwargs.get("_weight") is None:
                dtype = kwargs.get("dtype") or torch.get_default_dtype()
                kwargs["_weight"] = torch.zeros((), dtype=dtype, device=kwargs.get("device")).expand(num_embeddings, embedding_dim)
                super().__init__(num_embeddings, embedding_dim, *args, **kwargs)
                self.bias = None # set by reset_parameters, which doesn't run with _weight
            else:
                super().__init__(num_embeddings, embedding_dim, *args, **kwargs)

        def _can_gather_rows(self):
            # row-major quantized table without LoRA patches: dequantize only the rows we need
            w = self.weight
            if w is None or not is_quantized(w) or len(getattr(w, "patches", [])) > 0:
                return False
            if getattr(w, "tensor_type", None) not in dequantize_functions:
                return False # ConvRot formats have no blocks to gather: full-table path
            if self.max_norm is not None:
                return False
            shape = getattr(w, "tensor_shape", None)
            return shape is not None and len(shape) == 2 and w.data.ndim == 2 and w.data.shape[0] == shape[0]

        def _gather_rows(self, input, dtype):
            w = self.weight
            idx = input.reshape(-1).to(w.device)
            rows = torch.Tensor(w.data[idx])
            rows = rows.to(input.device)
            # same semantics as dequantize_tensor(): None keeps the kernel's native precision
            dequant_dtype, _, compile = self.options_in_effect()
            deq_dtype = dtype if dequant_dtype == "target" else dequant_dtype
            if compile is True and deq_dtype is None: # the precise tier (E5)
                deq_dtype = torch.float32
            out = dequantize(rows, w.tensor_type, (idx.shape[0], w.tensor_shape[1]), dtype=deq_dtype, out_dtype=dtype,
                             compile=compile)
            return out.to(dtype).reshape(*input.shape, w.tensor_shape[1])

        def forward_ggml_cast_weights(self, input, out_dtype=None):
            output_dtype = out_dtype
            if self.weight.dtype == torch.float16 or self.weight.dtype == torch.bfloat16:
                out_dtype = None
            if self._can_gather_rows():
                # same default as upstream: cast_bias_weight(self, ...) falls back to float32
                return self._gather_rows(input, out_dtype or torch.float32).to(dtype=output_dtype)
            weight, _bias = self.cast_bias_weight(self, device=input.device, dtype=out_dtype)
            return torch.nn.functional.embedding(
                input, weight, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse
            ).to(dtype=output_dtype)

        def host_rows(self, input, out_dtype=None):
            if self._can_gather_rows():
                return self._gather_rows(input, out_dtype or torch.float32)
            return super().host_rows(input, out_dtype=out_dtype)

        def _host_table(self, input):
            # a large plain table that stays on the host (e.g. a 262k-row token embedding kept in fp16):
            # copy only the looked-up rows to the device instead of the whole table on every call
            w = self.weight
            if w is None or is_quantized(w) or w.ndim != 2 or w.shape[0] < 64 * 1024:
                return False
            if w.device.type != "cpu" or input.device.type == "cpu" or self.max_norm is not None:
                return False
            if len(getattr(self, "weight_function", [])) > 0 or getattr(self, "weight_lowvram_function", None) is not None:
                return False
            return len(getattr(w, "patches", [])) == 0

        def forward_comfy_cast_weights(self, input, out_dtype=None):
            if self._host_table(input):
                # the full-table path casts the weight only when it isn't fp16/bf16, then casts the output;
                # a cast commutes with row selection, so the result is the same bit for bit
                w = torch.Tensor(self.weight)
                if out_dtype is not None and w.dtype not in (torch.float16, torch.bfloat16):
                    w_dtype = out_dtype
                else:
                    w_dtype = w.dtype
                rows = w[input.reshape(-1).cpu()].to(input.device).to(w_dtype)
                return rows.view(*input.shape, rows.shape[-1]).to(dtype=out_dtype)
            return super().forward_comfy_cast_weights(input, out_dtype=out_dtype)

    class LayerNorm(GGMLLayer, comfy.ops.manual_cast.LayerNorm):
        def forward_ggml_cast_weights(self, input):
            if self.weight is None:
                return super().forward_comfy_cast_weights(input)
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.layer_norm(input, self.normalized_shape, weight, bias, self.eps)

    if hasattr(comfy.ops.manual_cast, "RMSNorm"): # newer ComfyUI only
        class RMSNorm(GGMLLayer, comfy.ops.manual_cast.RMSNorm):
            def forward_ggml_cast_weights(self, input):
                if self.weight is None:
                    return super().forward_comfy_cast_weights(input)
                weight, _bias = self.cast_bias_weight(input)
                return torch.nn.functional.rms_norm(input, self.normalized_shape, weight, self.eps)

    class GroupNorm(GGMLLayer, comfy.ops.manual_cast.GroupNorm):
        def forward_ggml_cast_weights(self, input):
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.group_norm(input, self.num_groups, weight, bias, self.eps)

    class MoEExperts(GGMLLayer):
        """
        A bank of E expert weights, as ComfyUI's ops.MoEExperts takes it (PLAN.md M10): weight [E, out, in] (a GGUF
        tensor with three dimensions, quantized along `in`), bias [E, out]. GPT-OSS (Lens) and Ming-Image text encoders
        build their experts with it, and ComfyUI defines it only in its own quantized ops, so 0.1.3 couldn't build them.
        The bank stays quantized and where ComfyUI put it: an expert's blocks go to the input's device and are
        dequantized when its tokens run (ComfyUI's moe_experts_forward), so an offloaded bank never needs its whole
        size in VRAM (a GPT-OSS 20B layer: 420 MB of MXFP4 blocks, one expert 4.4 MB). weight_odd: a second bank whose rows go
        between weight's (row 2j from weight, 2j + 1 from weight_odd), llama.cpp's split of GPT-OSS's gate_up bank,
        kept apart instead of copied into one.
        """
        ggml_params = ("weight", "weight_odd", "bias")
        float32_patching = False

        def __init__(self, num_experts, in_features, out_features, bias=True, device=None, dtype=None):
            torch.nn.Module.__init__(self)
            self.num_experts, self.in_features, self.out_features = num_experts, in_features, out_features
            self.weight = None
            self.bias = None
            self.weight_odd = None
            self._resident = None

        def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
            odd_key = prefix + "weight_odd"
            odd = state_dict.get(odd_key)
            rest = {k: v for k, v in state_dict.items() if k != odd_key}
            self.ggml_load_from_state_dict(rest, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
            if odd is not None:
                self.weight_odd = torch.nn.Parameter(odd, requires_grad=False)
            if self.weight is None:
                missing_keys.append(prefix + "weight")

        def _save_to_state_dict(self, destination, prefix, keep_vars):
            if not self.is_ggml_quantized():
                return torch.nn.Module._save_to_state_dict(self, destination, prefix, keep_vars)
            # a fake state dict for VRAM estimation (GGMLLayer.ggml_save_to_state_dict): the bank's raw size, and
            # the dequantization of one expert, not of the whole bank
            for name in ("weight", "weight_odd", "bias"):
                t = getattr(self, name)
                if t is not None:
                    destination[prefix + name] = torch.zeros_like(t, device=torch.device("meta"))
            if self.largest_layer:
                rows = self._rows_per_expert() * (2 if self.weight_odd is not None else 1)
                destination[prefix + "temp.weight"] = torch.empty(rows, self.in_features, device=torch.device("meta"), dtype=torch.float16)

        def _rows_per_expert(self):
            shape = getattr(self.weight, "tensor_shape", self.weight.shape)
            return int(shape[1])

        def is_ggml_quantized(self, *, weight=None, bias=None):
            return super().is_ggml_quantized(weight=weight, bias=bias) or is_quantized(self.weight_odd)

        @contextlib.contextmanager
        def bank_resident(self, input):
            """The bias on the input's device for the duration (expert_linear reuses it). With weight patches (a LoRA
            on the experts) the whole bank is dequantized and patched once instead."""
            device, dtype = input.device, input.dtype
            banks = [self.get_weight(bank.to(device), dtype) if bank is not None and getattr(bank, "patches", []) else bank
                     for bank in (self.weight, self.weight_odd)]
            bias = None if self.bias is None else _cast_to(self.get_weight(self.bias.to(device), dtype), dtype, device, copy=False)
            self._resident = (banks[0], banks[1], bias)
            try:
                yield self
            finally:
                self._resident = None

        def _expert(self, bank, i, dtype, device=None):
            rows = self._rows_per_expert()
            if not isinstance(bank, GGMLTensor):  # dequantized already (patched bank) or a plain tensor
                return bank[i].to(device=device, dtype=dtype)
            raw = bank.as_subclass(torch.Tensor)[i]
            if device is not None:
                raw = raw.to(device)
            if not is_quantized(bank):
                return raw.to(dtype)
            q = GGMLTensor(raw, tensor_type=bank.tensor_type, tensor_shape=torch.Size((rows, self.in_features)))
            dequant_dtype, _, compile = self.options_in_effect()
            return torch.Tensor(dequantize_tensor(q, dtype, dequant_dtype, compile=compile))

        def expert_weight(self, i, dtype=None, device=None):
            """Expert i's weight [out, in], dequantized."""
            dtype = dtype or torch.float32
            first = self._expert(self.weight, i, dtype, device)
            if self.weight_odd is None:
                return first
            odd = self._expert(self.weight_odd, i, dtype, device)
            return torch.stack((first, odd), dim=1).reshape(-1, self.in_features)

        def expert_linear(self, input, i):
            """input @ expert i's weight^T (+ its bias), as ComfyUI's MoEExperts.expert_linear."""
            if self._resident is None:
                with self.bank_resident(input):
                    return self.expert_linear(input, i)
            bank, odd, bias = self._resident
            weight = self._expert(bank, i, input.dtype, input.device)
            if odd is not None:
                weight = torch.stack((weight, self._expert(odd, i, input.dtype, input.device)), dim=1).reshape(-1, self.in_features)
            return torch.nn.functional.linear(input, weight, None if bias is None else bias[i])

def is_unallocated(t):
    """The placeholder of a large embedding table that hasn't been loaded (GGMLOps.Embedding)."""
    return t is not None and t.dim() == 2 and t.numel() > 1 and t.stride() == (0, 0)

def move_patch_to_device(item, device):
    if isinstance(item, torch.Tensor):
        return item.to(device, non_blocking=True)
    elif isinstance(item, tuple):
        return tuple(move_patch_to_device(x, device) for x in item)
    elif isinstance(item, list):
        return [move_patch_to_device(x, device) for x in item]
    else:
        return item
