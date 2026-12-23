# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
What a diffusion model from the GGUF loaders does when a generation ends (a WrappersMP.OUTER_SAMPLE wrapper): it gives
back the buffers its offloaded weights went through (prefetch.py) before the VAE needs the VRAM, and says once how many
layers ran in INT8. Imports neither ComfyUI nor the root modules.
"""
import logging

from .. import options as gguf_options

KEY = "gguf_next_after_sampling"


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


def wrapper(executor, *args, **kwargs):
    patcher = getattr(executor.class_obj, "model_patcher", None)
    model, o = getattr(patcher, "model", None), getattr(patcher, "gguf_options", None)
    try:
        out = executor(*args, **kwargs)
    finally:
        slot = None if model is None else gguf_options.slot_of(model)
        if slot is not None and slot.ring is not None:
            slot.ring.release()
    if slot is not None and o is not None and o.int8_on and ("int8", o.int8_max_error) not in slot.warned:
        summary = int8_summary(model, o.int8_max_error)
        if summary:
            slot.warned.add(("int8", o.int8_max_error))
            logging.info(f"ComfyUI-GGUF: {summary}" + (
                "; compute = float in GGUF Backend Options goes back to float math" if o.int8 == "auto" else ""))
    return out
