# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Nodes added in 0.2 (PLAN.md §4.10). The six 0.1.3 nodes stay in nodes.py with their interface unchanged.

GGUF Legacy Processing (v0.1.3): models and text encoders passed through it compute as with 0.1.3, bit for bit, where
0.2 changes the default on purpose (PLAN.md §4.2):
- E1, E2: the Advanced loader's dequant_dtype, patch_dtype and compile_dequant are per model in 0.2; in 0.1.3 the last
  loader that ran set them for every GGUF model and text encoder in the process (the loaders still keep that record);
- E3: hook (scheduled) LoRAs reach quantized weights in 0.2; 0.1.3 skipped them.

GGUF Backend Options: opt-ins that change the bits, for one model or text encoder (gguf_next/options.py), on a clone
with a patch identity of its own (like the Legacy node's):
- precise_dequant: every layer dequantizes in float32 and rounds once to the compute dtype (the tier compile_dequant
  uses), and a patched weight takes its patches in float32 before that rounding (ops.GGMLLayer.patches_in_float32);
- lora_mode bypass: plain LoRAs on quantized Linear layers run as a side path on the activations,
  strength · alpha/rank · up(down(x)), instead of being added to the dequantized weight on every call; offsets (LoRAs
  on a slice of a fused weight) are kept. Other patch types, and layers that carry one, stay exact;
- lora_vram_reserve: while the model samples, ComfyUI keeps VRAM free for the LoRA math of its largest patched
  weight (memory.lora_reserve_bytes), so it isn't skipped for lack of memory on a nearly full card;
- compute int8 (diffusion models, on an NVIDIA GPU or a CPU with fast INT8): Linear layers unpack their weight to INT8
  instead of bf16 and multiply in INT8 (gguf_next/kernels/int8.py); plain LoRAs run as a side path there, as with
  lora_mode bypass. Each layer is compared with its usual output at its first call, and one that is further off than
  int8_max_error stays as without the option. The first generation ends with a line on what was used.
GGUF Legacy Processing wins: a model passed through both computes as 0.1.3.

GGUF Inspect: a text report on a model or text encoder: file, quant types and sizes, options in effect and how the
model's results differ from 0.1.3, LoRAs, the dequantization kernels in use, placement and VRAM reserves.
"""
import itertools
import logging
import os
import uuid

import torch

import comfy.model_management
import comfy.patcher_extension

from . import memory
from .dequant import dequantize_functions, get_compile_dequant, is_quantized
from .gguf_next import options as gguf_options
from .gguf_next.kernels import dequant_compat, int8 as int8_kernels, lora_tail
from .gguf_next.kernels import lora as lora_kernels
from .nodes import GGUFModelPatcher, GGUFModelPatcherDynamic
from .ops import INT8_GATE, GGMLOps


def legacy_clone(patcher):
    """A clone that runs with 0.1.3's processing, with a patch identity of its own, so that ComfyUI loads it anew when
    it switches between it and the original (they share the model). Anything else comes back unchanged."""
    if not isinstance(patcher, GGUFModelPatcher):
        return patcher
    n = patcher.clone()
    n.gguf_options = n.gguf_options._replace(legacy=True)
    n.patches_uuid = uuid.uuid4()
    return n


class GGUFLegacyProcessing:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {}, "optional": {"model": ("MODEL",), "clip": ("CLIP",)}}

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("model", "clip")
    FUNCTION = "apply"
    CATEGORY = "bootleg"
    TITLE = "GGUF Legacy Processing (v0.1.3)"
    DESCRIPTION = ("GGUF models and text encoders passed through this node compute exactly as with ComfyUI-GGUF-Next 0.1.3: "
                   "the last loader's dequant_dtype, patch_dtype and compile_dequant apply to every GGUF model, and hook "
                   "LoRAs skip quantized weights. Other models pass through unchanged.")

    def apply(self, model=None, clip=None):
        if model is not None:
            model = legacy_clone(model)
        if clip is not None:
            patcher = legacy_clone(clip.patcher)
            if patcher is not clip.patcher:
                clip = clip.clone()
                clip.patcher = patcher
        return (model, clip)


# ------------------------------------------------------------------------------------------------ GGUF Backend Options
LORA_MODES = ("exact", "bypass")
COMPUTE_MODES = ("default", "int8")
RESERVE_KEY = "gguf_next_lora_reserve"
INT8_KEY = "gguf_next_int8_report"


def _lora_reserve_wrapper(executor, *args, **kwargs):
    """WrappersMP.OUTER_SAMPLE of a model with lora_vram_reserve: ComfyUI decides how much of the model to load, and
    how many conds to batch, from model.memory_required, which carries the reserve while this model samples."""
    patcher = getattr(executor.class_obj, "model_patcher", None)
    o = getattr(patcher, "gguf_options", None)
    if not isinstance(patcher, GGUFModelPatcher) or o is None or not o.lora_reserve or o.legacy:
        return executor(*args, **kwargs)
    reserve = memory.lora_reserve_bytes(patcher)
    if reserve > 0:
        logging.info(f"ComfyUI-GGUF: keeping {reserve / 2**20:.0f} MiB more VRAM free for the LoRA math while sampling")
    memory.reserve_lora_memory(patcher.model, reserve)
    try:
        return executor(*args, **kwargs)
    finally:
        memory.reserve_lora_memory(patcher.model, 0)


def int8_summary(model, max_error):
    """How the model's layers fared at their INT8 check, or None before the first one."""
    checked = sorted(((m.__dict__["_gguf_int8"].error, name) for name, m in model.named_modules()
                      if m.__dict__.get("_gguf_int8") is not None), key=lambda e: (e[0] == e[0], e[0]))
    if not checked:
        return None
    used = [e for e in checked if e[0] <= max_error]
    off = [e for e in checked if not e[0] <= max_error]
    text = f"{len(used)} of {len(checked)} layers in INT8"
    if used:
        text += f", off by {used[len(used) // 2][0]:.1%} in the median and {used[-1][0]:.1%} at most"
    if off:
        text += f"; {len(off)} above int8_max_error ({max_error:.1%}) stay as they were: " + ", ".join(
            f"{name} {error:.1%}" for error, name in off[:-4:-1]) + (", ..." if len(off) > 3 else "")
    return text


def _int8_report_wrapper(executor, *args, **kwargs):
    """WrappersMP.OUTER_SAMPLE of a model with compute int8: one line after its first generation."""
    out = executor(*args, **kwargs)
    patcher = getattr(executor.class_obj, "model_patcher", None)
    o, model = getattr(patcher, "gguf_options", None), getattr(patcher, "model", None)
    slot = None if model is None else gguf_options.slot_of(model)
    if slot is not None and o is not None and o.int8 and not o.legacy and ("int8", o.int8_max_error) not in slot.warned:
        summary = int8_summary(model, o.int8_max_error)
        if summary:
            slot.warned.add(("int8", o.int8_max_error))
            logging.info(f"ComfyUI-GGUF: {summary}")
    return out


def backend_clone(patcher, **changes):
    """A clone with these GGUF Backend Options set and a patch identity of its own; anything that isn't a classic GGUF
    patcher comes back unchanged (with a warning for a GGUF model on dynamic VRAM, which has its own LoRA path)."""
    if isinstance(patcher, GGUFModelPatcherDynamic):
        logging.warning("ComfyUI-GGUF: GGUF Backend Options apply to the regular path; this model runs on dynamic VRAM "
                        "(dynamic_vram option) and passes through unchanged")
        return patcher
    if not isinstance(patcher, GGUFModelPatcher):
        return patcher
    n = patcher.clone()
    n.gguf_options = n.gguf_options._replace(**changes)
    n.patches_uuid = uuid.uuid4()
    n.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, RESERVE_KEY)
    if n.gguf_options.lora_reserve:
        n.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, RESERVE_KEY, _lora_reserve_wrapper)
    n.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, INT8_KEY)
    if n.gguf_options.int8:
        n.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, INT8_KEY, _int8_report_wrapper)
    if n.gguf_options.legacy and any(v for k, v in changes.items() if k != "int8_max_error"):
        logging.warning("ComfyUI-GGUF: GGUF Backend Options have no effect on a model passed through GGUF Legacy "
                        "Processing (v0.1.3), which computes as 0.1.3")
    return n


class GGUFBackendOptions:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "precise_dequant": ("BOOLEAN", {"default": False, "tooltip": (
                    "Dequantize every layer in float32 and round once to the compute dtype; a weight with LoRAs gets "
                    "them in float32 before that rounding, so a small LoRA (a turbo LoRA) isn't partly lost to it. "
                    "Weights closer to the file's values; a few percent slower.")}),
                "lora_mode": (list(LORA_MODES), {"default": "exact", "tooltip": (
                    "exact: LoRAs are added to the dequantized weight on every call, as 0.1.3 did. bypass: plain LoRAs "
                    "on quantized Linear layers run beside the layer, strength * alpha/rank * up(down(x)): faster with "
                    "few tokens (images), slower with many (video), and no part of a small LoRA is lost to bf16 "
                    "rounding. Results differ slightly.")}),
                "lora_vram_reserve": ("BOOLEAN", {"default": False, "tooltip": (
                    "While this model samples, keep VRAM free for the LoRA math of its largest patched weight. On a "
                    "nearly full card ComfyUI otherwise may run out of memory there and skip that layer's LoRA. Can "
                    "load less of the model on the GPU and batch fewer conds.")}),
            },
            "optional": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "compute": (list(COMPUTE_MODES), {"default": "default", "tooltip": (
                    "int8: the model's large Linear layers multiply in INT8 instead of bf16, much faster on NVIDIA RTX "
                    "cards and on CPUs with fast INT8 (AVX-512 VNNI, AMX). The weights stay packed in VRAM (on a CPU one "
                    "byte per value is kept in RAM); activations are quantized on the fly. Images change a little: "
                    "more than from bf16's own rounding, much less than between two quant types. Plain LoRAs run beside the layer; layers with other patches, and "
                    "models under TorchCompileModel, compute as without it. Not applied to text encoders.")}),
                "int8_max_error": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": (
                    "For compute int8, in percent. At its first call every layer is compared with its usual output; a "
                    "layer that is further off keeps computing as before. Lower: closer images, fewer layers in INT8. "
                    "The console says after the first generation how many layers run in INT8.")}),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("model", "clip")
    FUNCTION = "apply"
    CATEGORY = "bootleg"
    TITLE = "GGUF Backend Options"
    DESCRIPTION = ("Opt-in processing for a GGUF model or text encoder that changes its results: precise dequantization, "
                   "LoRAs as a side path, a VRAM reserve for the LoRA math, INT8 compute. With everything off the model computes as "
                   "without this node. Models from other loaders pass through unchanged.")

    def apply(self, precise_dequant=False, lora_mode="exact", lora_vram_reserve=False, model=None, clip=None,
              compute="default", int8_max_error=3.0):
        changes = {"precise": bool(precise_dequant), "lora_bypass": lora_mode == "bypass",
                   "lora_reserve": bool(lora_vram_reserve), "int8": compute == "int8",
                   "int8_max_error": float(int8_max_error) / 100}
        if model is not None:
            model = backend_clone(model, **changes)
        if clip is not None:
            patcher = backend_clone(clip.patcher, **dict(changes, lora_reserve=False, int8=False))  # encoding doesn't sample
            if patcher is not clip.patcher:
                clip = clip.clone()
                clip.patcher = patcher
        return (model, clip)


# ------------------------------------------------------------------------------------------------------- GGUF Inspect
def _size(n):
    return f"{n / 2**30:.2f} GiB" if n >= 2**30 else f"{n / 2**20:.1f} MiB"


def _type_name(t):
    """The GGUF quant type of a weight (a GGMLTensor's or a dynamic-path QuantizedTensor's), or its torch dtype."""
    qtype = getattr(t, "tensor_type", None)
    if qtype is not None:
        return getattr(qtype, "name", str(qtype))
    params = getattr(t, "_params", None)
    if getattr(params, "tensor_type", ""):
        return params.tensor_type
    return str(t.dtype).replace("torch.", "")


def _raw_bytes(t):
    data = getattr(t, "_qdata", t)
    return data.numel() * data.element_size()


def _weight_types(model):
    """{type: [count, bytes]} over the model's parameters and buffers, largest first."""
    out, seen = {}, set()
    for t in itertools.chain(model.parameters(), model.buffers()):
        if id(t) in seen:
            continue
        seen.add(id(t))
        entry = out.setdefault(_type_name(t), [0, 0])
        entry[0] += 1
        entry[1] += _raw_bytes(t)
    return dict(sorted(out.items(), key=lambda kv: -kv[1][1]))


def _resolve(model, key):
    path, _, name = key.rpartition(".")
    module = model
    try:
        for part in path.split(".") if path else ():
            module = getattr(module, part)
    except AttributeError:
        return None, None
    return module, getattr(module, name, None)


def _differences(patcher):
    """How this model's results differ from 0.1.3's (PLAN.md §4.2) and from the defaults."""
    o = patcher.gguf_options
    if o.legacy:
        return ["none: GGUF Legacy Processing (v0.1.3) runs it with 0.1.3's processing"]
    lines = []
    chosen = [n for n, on in (("precise_dequant", o.precise), ("lora_mode bypass", o.lora_bypass),
                              ("lora_vram_reserve", o.lora_reserve), ("compute int8", o.int8)) if on]
    if chosen:
        lines.append("GGUF Backend Options: " + ", ".join(chosen))
    L = GGMLOps.Linear
    if not o.precise:
        for name, mine, theirs, scope in (("dequant_dtype", o.dequant_dtype, L.dequant_dtype, "linear"),
                                          ("patch_dtype", o.patch_dtype, L.patch_dtype, "patched")):
            if mine != theirs and patcher._option_matters(scope):
                lines.append(f"E1: its own {name}={mine!r}, where 0.1.3 used the last loader's {theirs!r}")
        if bool(o.compile_dequant) != get_compile_dequant() and patcher._option_matters("any"):
            lines.append(f"E2: its own compile_dequant={bool(o.compile_dequant)}, where 0.1.3 used the last loader's "
                         f"{get_compile_dequant()}")
        if o.compile_dequant and patcher._option_matters("any"):
            lines.append("E5: compile_dequant dequantizes in float32 and rounds once; 0.1.3's compiled kernels "
                         "differed in the last bits")
    hooked = sum(1 for hp in getattr(patcher, "hook_patches", {}).values() for k in hp
                 if is_quantized(_resolve(patcher.model, k)[1]))
    if hooked:
        lines.append(f"E3: hook LoRAs reach {hooked} quantized weights (0.1.3 skipped them)")
    return lines or ["none: computes as 0.1.3"]


def _lora_lines(patcher):
    keys = [k for k, v in patcher.patches.items() if v]
    if not keys:
        return ["none"]
    quantized, side = 0, 0
    for k in keys:
        module, w = _resolve(patcher.model, k)
        if not is_quantized(w):
            continue
        quantized += 1
        if (patcher.gguf_options.lora_bypass and not patcher.gguf_options.legacy and k.endswith(".weight")
                and isinstance(module, GGMLOps.Linear)
                and lora_kernels.side_terms([(patcher.patches[k], k)], tuple(getattr(w, "tensor_shape", w.shape))) is not None):
            side += 1
    line = f"{len(keys)} patched weights; {quantized} quantized ones take their patches on every call"
    if patcher.gguf_options.lora_bypass and not patcher.gguf_options.legacy:
        line += f" ({side} as a side path, {quantized - side} in the weight)"
    return [line, f"{len(keys) - quantized} others were patched once at load"]


def _kernel_lines(type_names, device):
    if getattr(device, "type", str(device)) != "cuda":
        return [f"0.1.3's PyTorch kernels on {device}"]
    if not dequant_compat.HAS_TRITON:
        return ["0.1.3's PyTorch kernels (no Triton installed)"]
    if dequant_compat._off:
        return [f"0.1.3's PyTorch kernels ({dequant_compat._off[0]})"]
    states = dequant_compat.GATE.state()
    kernels = {getattr(q, "name", None) for q in dequantize_functions}
    lines = []
    for name in type_names:
        if name in dequant_compat.SKIP or name not in kernels:  # unquantized: no dequantization kernel
            continue
        found = [ok for k, ok in states.items() if k[0] == str(device) and getattr(k[1], "name", None) == name]
        if name in dequant_compat._failed:
            tier = "0.1.3's eager kernel (its compiled kernel failed to build)"
        elif not found:
            tier = "decided on first use"
        elif all(found):
            tier = "compiled kernel, checked bit for bit against 0.1.3's"
        elif not any(found):
            tier = "0.1.3's eager kernel (the compiled one failed its check)"
        else:
            tier = "compiled kernel for some output dtypes, 0.1.3's eager kernel for others"
        lines.append(f"{name}: {tier}")
    tails = lora_tail.GATE.state()
    if tails:
        ok = [v for k, v in tails.items() if k[0] == str(device)]
        lines.append("LoRA tail: " + ("fused exact kernel" if ok and all(ok) else "ComfyUI's ops" if ok else "not used yet"))
    return lines or ["no quantized weights"]


def _int8_lines(device, model=None, max_error=0.03):
    """compute int8: what the check of the layers gave, and whether it runs on this device, by the way a weight
    becomes INT8."""
    device = torch.device(device)
    reason = int8_kernels.unsupported(device)
    if reason:
        return [f"off: {reason}; the model computes as without the option"]
    if device.type == "cuda" and device.index is None:
        device = torch.device(device.type, torch.cuda.current_device())
    found = {k[1]: ok for k, ok in INT8_GATE.state().items() if k[0] == str(device)}
    names = {"dense": "other types (dequantized to fp16 first)", "cpu": "all types (the INT8 weights are kept in RAM)"}
    summary = None if model is None else int8_summary(model, max_error)
    return ([summary] if summary else []) + ([f"{names.get(kind, kind)}: " + ("on" if ok else "off, its check failed") for kind, ok in found.items()] or [
        "decided on first use"])


def _placement_lines(patcher):
    lines = []
    size, loaded = patcher.model_size(), patcher.loaded_size()
    current = [lm for lm in comfy.model_management.current_loaded_models if getattr(lm, "model", None) is not None]
    mine = any(lm.model is patcher for lm in current)
    shared = any(lm.model is not patcher and getattr(lm.model, "model", None) is patcher.model for lm in current)
    if loaded > 0:
        state = "partially loaded" if loaded < size else "loaded"
        who = "" if mine else " (by another patcher of the same model)" if shared else ""
        lines.append(f"{_size(loaded)} of {_size(size)} on {patcher.load_device}, {state}{who}")
    else:
        lines.append(f"{_size(size)}, not on {patcher.load_device} at the moment")
    if getattr(patcher, "mmap_kept", False):
        lines.append("RAM: weights read from the file mapping (kept memory-mapped)")
    elif getattr(patcher, "mmap_released", False):
        lines.append("RAM: weights copied out of the file mapping on first load")
    else:
        lines.append("RAM: not loaded yet")
    reserve = patcher.model.__dict__.get("_gguf_dequant_reserve", 0)
    if reserve:
        lines.append(f"VRAM kept free for dequantization: {_size(reserve)}")
    o = patcher.gguf_options
    if o.lora_reserve and not o.legacy:
        extra = memory.lora_reserve_bytes(patcher)
        lines.append("VRAM kept free for the LoRA math while sampling: " + (
            _size(extra) if extra else "nothing beyond the dequantization reserve"))
    return lines


def inspect_report(patcher, what):
    if isinstance(patcher, GGUFModelPatcherDynamic):
        kind = "GGUF, dynamic VRAM"
    elif isinstance(patcher, GGUFModelPatcher):
        kind = "GGUF"
    else:
        return f"{what}: not from the GGUF loaders ({type(patcher).__name__}), nothing to report"
    files = getattr(patcher, "gguf_files", ()) or ([patcher.gguf_path] if getattr(patcher, "gguf_path", None) else [])
    head = f"{what} ({kind})" + (": " + ", ".join(os.path.basename(f) for f in files) if files else "")
    types = _weight_types(patcher.model)
    sections = [("weights", [f"{name}: {n} tensors, {_size(b)}" for name, (n, b) in types.items()])]
    if isinstance(patcher, GGUFModelPatcher):
        o = patcher.gguf_options
        sections.append(("differences from 0.1.3", _differences(patcher)))
        if o.legacy:
            dq = "0.1.3's process-wide settings"
        elif o.precise:
            dq = "float32, rounded once (precise_dequant)"
        else:
            dq = (f"dequant_dtype={o.dequant_dtype!r} on Linear layers, " if o.dequant_dtype is not None else "") + \
                 ("compile_dequant (float32, rounded once)" if o.compile_dequant else "each kernel's native precision")
        sections.append(("dequantization", [dq] + _kernel_lines(types, patcher.load_device)))
        if o.int8 and not o.legacy:
            sections.append(("INT8 compute", _int8_lines(patcher.load_device, patcher.model, o.int8_max_error)))
        sections.append(("LoRA", _lora_lines(patcher)))
        sections.append(("placement", _placement_lines(patcher)))
    else:
        sections.append(("placement", [f"{_size(patcher.loaded_size())} of {_size(patcher.model_size())} on "
                                       f"{patcher.load_device}; LoRAs and kernels follow ComfyUI's dynamic VRAM path"]))
    return "\n".join([head] + [f"  {title}:\n" + "\n".join(f"    {line}" for line in lines) for title, lines in sections])


class GGUFInspect:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {}, "optional": {"model": ("MODEL",), "clip": ("CLIP",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "inspect"
    OUTPUT_NODE = True
    CATEGORY = "bootleg"
    TITLE = "GGUF Inspect"
    DESCRIPTION = ("A text report on a GGUF model or text encoder: quant types and sizes, options in effect and how its "
                   "results differ from 0.1.3, LoRAs, dequantization kernels, placement and VRAM reserves. Also written "
                   "to the log. A snapshot at the moment the node runs (on every prompt).")

    @classmethod
    def IS_CHANGED(s, **kwargs):
        return float("nan")  # a snapshot of the current state: run on every prompt

    def inspect(self, model=None, clip=None):
        parts = []
        if model is not None:
            parts.append(inspect_report(model, "model"))
        if clip is not None:
            parts.append(inspect_report(clip.patcher, "text encoder"))
        text = "\n\n".join(parts) if parts else "GGUF Inspect: nothing connected"
        logging.info("ComfyUI-GGUF Inspect\n" + text)
        return {"ui": {"text": (text,)}, "result": (text,)}


NODE_CLASS_MAPPINGS = {
    "GGUFLegacyProcessing": GGUFLegacyProcessing,
    "GGUFBackendOptions": GGUFBackendOptions,
    "GGUFInspect": GGUFInspect,
}
