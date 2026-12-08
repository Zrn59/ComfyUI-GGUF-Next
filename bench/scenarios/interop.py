# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""v0.1.3 behaviour that later versions change on purpose or must keep, recorded as data (PLAN.md §4.2):
- dtype_leak: dequant_dtype / patch_dtype are class attributes of the shared GGMLOps.Linear, so the last
  loader that ran sets them for every GGUF model (exception E1; the Legacy node must reproduce it);
- hooks: whether ComfyUI's hook (scheduled) LoRAs reach quantized GGUF weights (decides exception E3; 0.2: they do,
  and the side's GGUF Legacy Processing (v0.1.3) must give 0.1.3's result);
- save: ComfyUI's model saving path (patch_weight_to_device(return_weight=True));
- merge: ModelMergeSimple-style get_key_patches on a GGUF model, with the loader's largest-weight flag (the
  values each key hands to the merge, not only the keys), and a real ModelMergeSimple of two GGUF models."""
from scenarios._util import KEY_MAP, err, lora_dicts, make_net, net_inputs, out, sha


def _value(torch, side, entry):
    """What ModelMerge* receives for one key: get_key_patches' (weight, convert_func) after conversion."""
    weight, convert = entry[0], entry[1]
    v = convert(weight)
    q = getattr(v, "tensor_type", None)
    return {"cls": type(v).__name__, "dtype": str(v.dtype), "shape": list(getattr(v, "tensor_shape", v.shape)),
            "qtype": getattr(q, "name", None if q is None else repr(q)),
            "raw": sha(torch.Tensor(v) if isinstance(v, side.ops.GGMLTensor) else v, torch)}


def _bits_equal(a, b):
    import bitwise
    return bitwise.diff(a, b) is None


def interop(ctx):
    import comfy.hooks
    import comfy.lora
    torch, side = ctx.torch, ctx.side
    dev, cpu = torch.device(ctx.device), torch.device("cpu")
    L = side.ops.GGMLOps.Linear
    dtype = torch.float16 if ctx.device == "cuda" else torch.float32
    tensors, meta = {}, {"errors": {}, "facts": {}}
    saved = (L.dequant_dtype, L.patch_dtype)
    try:
        # dtype_leak: model A built while "loader A" set dequant_dtype=target, then "loader B" (plain loader)
        # resets it to None; with bf16 compute "target" differs from the kernels' native fp16 precision
        L.dequant_dtype = "target"
        net_a = make_net(ctx).to(dev)
        with torch.no_grad():
            first = net_a(*net_inputs(ctx, torch.bfloat16))[0]
            L.dequant_dtype = None
            second = net_a(*net_inputs(ctx, torch.bfloat16))[0]
        tensors["dtype_leak/after_loader_a"], tensors["dtype_leak/after_loader_b"] = out(first, torch), out(second, torch)
        meta["facts"]["dtype_leak_changes_model_a"] = not _bits_equal(first, second)
    except Exception as e:
        meta["errors"]["dtype_leak"] = err(e)
    finally:
        L.dequant_dtype, L.patch_dtype = saved

    def patcher_for(net):
        return side.nodes.GGUFModelPatcher(net, load_device=dev, offload_device=cpu)

    patches = comfy.lora.load_lora(lora_dicts(torch)["lora"], KEY_MAP, log_missing=False)
    # 0.1.3's result under hooks/ (on a side with GGUF Legacy Processing (v0.1.3), through it), the 0.2 default
    # (hook LoRAs reach quantized weights, E3) under hooks_0.2/ and facts_0.2
    legacy = getattr(side, "nodes_extra", None)
    for prefix, facts_key in [("hooks", "facts")] + ([("hooks_0.2", "facts_0.2")] if legacy is not None else []):
        try:
            # hooks: the same LoRA as a hook patch, compared with no LoRA and with the regular LoRA path
            results = {}
            for mode in ("none", "regular", "hook"):
                net = make_net(ctx)
                p = patcher_for(net)
                if legacy is not None and prefix == "hooks":
                    p = legacy.legacy_clone(p)
                if mode == "regular":
                    p.add_patches(patches, 1.0)
                p.patch_model(device_to=dev)
                if mode == "hook":
                    group = comfy.hooks.create_hook_lora(lora={}, strength_model=1.0, strength_clip=1.0)
                    p.add_hook_patches(group.hooks[0], patches, 1.0, 1.0)
                    p.patch_hooks(group)
                with torch.no_grad():
                    results[mode] = net(*net_inputs(ctx, dtype))
                if mode == "hook":
                    p.patch_hooks(None)
                p.unpatch_model(device_to=cpu)
            for mode, (y_lin, y_conv) in results.items():
                tensors[f"{prefix}/{mode}/lin"], tensors[f"{prefix}/{mode}/conv"] = out(y_lin, torch), out(y_conv, torch)
            facts = meta.setdefault(facts_key, {})
            facts["hook_lora_reaches_quantized_conv"] = not _bits_equal(results["hook"][1], results["none"][1])
            facts["hook_lora_equals_regular_on_quantized_conv"] = _bits_equal(results["hook"][1], results["regular"][1])
            facts["hook_lora_reaches_f16_lin3"] = not _bits_equal(results["hook"][0], results["none"][0])
        except Exception as e:
            meta["errors"][prefix] = err(e)
    try:
        # save: ComfyUI reads every weight through patch_weight_to_device(..., return_weight=True)
        net = make_net(ctx)
        p = patcher_for(net)
        p.add_patches(patches, 1.0)
        state = p.model_state_dict_for_saving(net, "")
        sd = {k: v.to("cpu") for k, v in state.items()}
        meta["facts"]["save"] = "ok"
        for k in sorted(sd):
            tensors[f"save/{k}"] = out(sd[k], torch)
    except Exception as e:
        meta["facts"]["save"] = err(e)
    for flagged in (False, True):
        tag = "largest_flag" if flagged else "plain"
        try:
            # merge: get_key_patches on a GGUF model (the loader flags its largest quantized weight)
            if flagged:
                w = make_net(ctx).lin1.weight
                w.is_largest_weight = True
            net = make_net(ctx)
            if flagged:
                net.lin1.load_state_dict({"weight": w, "bias": net.lin1.bias}, strict=False)
            kp = patcher_for(net).get_key_patches("")
            meta["facts"][f"merge_{tag}"] = f"ok: {sorted(kp)}"
            meta[f"merge_{tag}_values"] = {k: _value(torch, side, kp[k][0]) for k in sorted(kp)}
        except Exception as e:
            meta["facts"][f"merge_{tag}"] = err(e)
    try:
        # ModelMergeSimple(model1=GGUF A, model2=GGUF B, ratio=0.5): B's key patches added to a clone of A
        net_a, net_b = make_net(ctx), make_net(ctx, seed=100)
        merged = patcher_for(net_a).clone()
        kp = patcher_for(net_b).get_key_patches("")
        for k in kp:
            merged.add_patches({k: kp[k]}, 1.0 - 0.5, 0.5)
        merged.patch_model(device_to=dev)
        try:
            with torch.no_grad():
                y_lin, y_conv = net_a(*net_inputs(ctx, dtype))
        finally:
            merged.unpatch_model(device_to=cpu)
        tensors["merge/forward/lin"], tensors["merge/forward/conv"] = out(y_lin, torch), out(y_conv, torch)
        meta["facts"]["merge_forward"] = "ok"
    except Exception as e:
        meta["facts"]["merge_forward"] = err(e)
    return tensors, meta
