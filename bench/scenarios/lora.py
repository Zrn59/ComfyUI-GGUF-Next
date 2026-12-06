# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""LoRA and other weight patches through the pack's GGUFModelPatcher: every adapter type ComfyUI loads,
strengths 0 / negative / > 1, stacking, row-offset keys (fused weights), bias patches, patch_dtype and
patch_on_device. Quantized weights take the per-call path, the F16 weight the classic patch path."""
import bitwise
from scenarios._util import err, out, patched_outputs

CASES = [
    ("base", []), ("lora_1", [("lora", 1.0)]), ("lora_0", [("lora", 0.0)]), ("lora_neg", [("lora", -0.7)]),
    ("lora_big", [("lora", 2.5)]), ("stacked", [("lora", 1.0), ("loha", 0.8)]), ("loha", [("loha", 1.0)]),
    ("lokr", [("lokr", 1.0)]), ("dora", [("dora", 1.0)]), ("dora_half", [("dora", 0.5)]), ("oft", [("oft", 1.0)]),
    ("boft", [("boft", 1.0)]), ("glora", [("glora", 1.0)]), ("diff", [("diff", 0.6)]), ("set", [("set", 1.0)]),
    ("offsets", [("offsets", 1.0)]),
]


def lora(ctx):
    torch = ctx.torch
    L = ctx.side.ops.GGMLOps.Linear
    tensors, meta = {}, {"errors": {}}
    dtype = torch.float16 if ctx.device == "cuda" else torch.float32
    runs = [(name, loras, dtype, None, False, 0) for name, loras in CASES]
    runs += [(f"lora_1/patch_dtype={p}", [("lora", 1.0)], dtype, p, False, 0) for p in ("target", torch.float32, torch.bfloat16)]
    runs += [("lora_1/bf16_input", [("lora", 1.0)], torch.bfloat16, None, False, 0), ("lora_1/patch_on_device", [("lora", 1.0)], dtype, None, True, 0)]
    # partial loads (ComfyUI's lowvram path): a budget smaller than the model, and 1 byte (every layer offloaded)
    runs += [("base/partial_load", [], dtype, None, False, 9000), ("lora_1/partial_load", [("lora", 1.0)], dtype, None, False, 9000),
             ("stacked/partial_load", [("lora", 1.0), ("loha", 0.8)], dtype, None, False, 9000),
             ("lora_1/all_offloaded", [("lora", 1.0)], dtype, None, False, 1)]
    meta["load"] = {}
    saved = L.patch_dtype
    try:
        for name, loras, dt, patch_dtype, on_device, lowvram in runs:
            L.patch_dtype = patch_dtype
            try:
                y_lin, y_conv, info = patched_outputs(ctx, loras, dt, patch_on_device=on_device, lowvram_bytes=lowvram, with_info=True)
                tensors[f"{name}/lin"], tensors[f"{name}/conv"] = out(y_lin, torch), out(y_conv, torch)
                meta["load"][name] = info
            except Exception as e:
                meta["errors"][name] = err(e)
    finally:
        L.patch_dtype = saved
    # coverage: which runs really changed the output (an adapter that fails inside ComfyUI is skipped silently)
    meta["changes_output"] = {name: bitwise.diff(tensors[f"{name}/lin"], tensors["base/lin"]) is not None
                              or bitwise.diff(tensors[f"{name}/conv"], tensors["base/conv"]) is not None
                              for name, *_ in runs if f"{name}/lin" in tensors and name != "base"}
    meta["partial_load_equals_full"] = {name: bitwise.diff(tensors.get(f"{name}/lin", torch.empty(0)), tensors.get(f"{full}/lin", torch.empty(1))) is None
                                        for name, full in (("base/partial_load", "base"), ("lora_1/partial_load", "lora_1"),
                                                           ("stacked/partial_load", "stacked"), ("lora_1/all_offloaded", "lora_1"))}
    return tensors, meta
