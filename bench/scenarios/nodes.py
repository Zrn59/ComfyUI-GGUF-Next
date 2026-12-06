# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""The six frozen nodes called as ComfyUI calls them, once per option value, on the synthetic corpus.
ComfyUI's model builders (comfy.sd.load_diffusion_model_state_dict / load_text_encoder_state_dicts) are
replaced by recorders, so this compares exactly what each node hands to ComfyUI (state dicts, CLIP type,
model options, the custom ops' settings) and what it makes of the result (patcher class and attributes,
model_size, the VRAM reserve in memory_required, the GGML layers built from the file, global switches).
It runs without real models, so CI covers the node plumbing that only e2e runs exercise otherwise
(Dual/Triple/QuadrupleCLIPLoader, every Advanced-loader option, the CLIP device option)."""
import os
import types

from scenarios._util import err, sha

UNET_FILES = ["dit/all_types.gguf", "dit/convrot_q8.gguf", "dit/shapes_5d.gguf", "dit/text_arch.gguf"]
ADVANCED_DEFAULTS = {"dequant_dtype": "default", "patch_dtype": "default", "patch_on_device": False,
                     "compile_dequant": False, "mmap_policy": "auto", "model_dtype": "default", "dynamic_vram": "off"}
ADVANCED_VALUES = {"dequant_dtype": ["target", "float32", "float16", "bfloat16"],
                   "patch_dtype": ["target", "float32", "float16", "bfloat16"], "patch_on_device": [True],
                   "compile_dequant": [True], "mmap_policy": ["copy to RAM", "keep mmap"],
                   "model_dtype": ["float16", "bfloat16", "float32"], "dynamic_vram": ["on"]}
TE_GGUF = ["te/llama/llama.gguf", "te/qwen3/qwen3.gguf", "te/t5/t5.gguf", "te/gemma3/gemma3.gguf"]
PLAIN_TE = "plain_te.safetensors"


def _tensor(torch, side, v):
    if not isinstance(v, torch.Tensor):
        return {"type": type(v).__name__}
    q = getattr(v, "tensor_type", None)
    return {"cls": type(v).__name__, "dtype": str(v.dtype), "shape": list(getattr(v, "tensor_shape", v.shape)),
            "qtype": getattr(q, "name", None if q is None else repr(q)), "raw": sha(torch.Tensor(v) if isinstance(v, side.ops.GGMLTensor) else v, torch)}


def _sd(torch, side, sd):
    return {k: _tensor(torch, side, sd[k]) for k in sorted(sd)}


def _opts(torch, options):
    out = {}
    for k, v in sorted((options or {}).items()):
        if k == "custom_operations":
            lin = getattr(v, "Linear", None)
            out[k] = {"cls": getattr(v, "__name__", type(v).__name__),
                      "dequant_dtype": repr(getattr(lin, "dequant_dtype", None)), "patch_dtype": repr(getattr(lin, "patch_dtype", None))}
        else:
            out[k] = repr(v)
    return out


def _module_from_sd(torch, ops, sd):
    """GGML layers for the 1-D..5-D weights of a state dict (as a model built with these custom ops would
    hold them), other tensors as buffers; the weights are loaded through the layers' own loading code."""
    root, layer_keys = torch.nn.Module(), {}

    def parent(path):
        m = root
        for p in path:
            if p not in m._modules:
                m.add_module(p, torch.nn.Module())
            m = m._modules[p]
        return m

    for k in sorted(sd):
        v = sd[k]
        *path, leaf = k.split(".")
        shape = list(getattr(v, "tensor_shape", getattr(v, "shape", ())))
        if leaf == "weight" and path and len(shape) in (2, 3, 4, 5):
            bias = ".".join(path + ["bias"]) in sd
            if len(shape) == 2:
                layer = ops.Linear(shape[1], shape[0], bias=bias)
            else:
                conv = {3: ops.Conv1d, 4: ops.Conv2d, 5: ops.Conv3d}[len(shape)]
                layer = conv(shape[1], shape[0], tuple(shape[2:]), bias=bias)
            holder = parent(path[:-1])
            holder.add_module(path[-1], layer)
            layer_keys[k] = v
            if bias:
                layer_keys[".".join(path + ["bias"])] = sd[".".join(path + ["bias"])]
    for k in sorted(sd):
        if k not in layer_keys:
            *path, leaf = k.split(".")
            if isinstance(sd[k], torch.Tensor):
                parent(path).register_buffer(leaf, sd[k])
    root.load_state_dict(layer_keys, strict=False)
    return root


def _model_summary(ctx, model):
    torch, side = ctx.torch, ctx.side
    base = model.model
    d = {"patcher": type(model).__name__, "base": type(base).__name__,
         "patch_on_device": repr(getattr(model, "patch_on_device", None)), "mmap_policy": repr(getattr(model, "mmap_policy", None)),
         "gguf_path": os.path.basename(getattr(model, "gguf_path", "") or ""), "model_size": int(model.model_size()),
         "reserve": int(getattr(base, "_gguf_dequant_reserve", 0)), "memory_required": int(base.memory_required([1, 4, 8, 8])),
         "dtype": repr(base.get_dtype()) if hasattr(base, "get_dtype") else None}
    layers = {}
    dm = getattr(base, "diffusion_model", None)
    for name, m in (dm.named_modules() if dm is not None else []):
        entry = {}
        if isinstance(m, side.ops.GGMLLayer):
            entry["layer"] = type(m).__name__
            entry["largest"] = bool(getattr(m, "largest_layer", False))
        for pname, p in list(m.named_parameters(recurse=False)) + list(m.named_buffers(recurse=False)):
            entry[pname] = _tensor(torch, side, p)
        if entry:
            layers[name] = entry
    d["layers"] = layers
    return d


def nodes(ctx):
    import comfy.model_patcher
    import comfy.sd
    import folder_paths
    import numpy as np
    from safetensors.torch import save_file
    torch, side = ctx.torch, ctx.side
    N, L = side.nodes, side.ops.GGMLOps.Linear
    dev, cpu = torch.device(ctx.device), torch.device("cpu")
    files = {e: os.path.join(ctx.corpus, e) for e in UNET_FILES + TE_GGUF}
    files[PLAIN_TE] = os.path.join(ctx.workdir, PLAIN_TE)
    rng = np.random.default_rng(5)
    save_file({"encoder.layer.0.weight": torch.from_numpy(rng.standard_normal((8, 8)).astype(np.float16)),
               "encoder.layer.0.bias": torch.from_numpy(rng.standard_normal(8).astype(np.float16))}, files[PLAIN_TE])
    calls = []

    class FakeBase(torch.nn.Module):
        def __init__(self, dm, dtype):
            super().__init__()
            self.diffusion_model = dm
            self._dtype = dtype

        def get_dtype(self):
            return self._dtype

        def memory_required(self, input_shape, cond_shapes={}):  # noqa: B006 - ComfyUI's signature
            return 0

    def fake_unet(sd, model_options={}, metadata=None, **kwargs):  # noqa: B006
        ops = model_options.get("custom_operations")
        calls.append({"fn": "load_diffusion_model_state_dict", "model_options": _opts(torch, model_options),
                      "metadata": sorted((metadata or {}).keys()), "state_dict": _sd(torch, side, sd)})
        dm = _module_from_sd(torch, ops if ops is not None else side.ops.GGMLOps, sd)
        return comfy.model_patcher.ModelPatcher(FakeBase(dm, model_options.get("dtype") or torch.float16), load_device=dev, offload_device=cpu)

    def fake_te(clip_type=None, state_dicts=(), model_options={}, embedding_directory=None, **kwargs):  # noqa: B006
        calls.append({"fn": "load_text_encoder_state_dicts", "clip_type": getattr(clip_type, "name", repr(clip_type)),
                      "model_options": _opts(torch, model_options), "state_dicts": [_sd(torch, side, sd) for sd in state_dicts]})
        module = torch.nn.Module()
        patcher = comfy.model_patcher.ModelPatcher(module, load_device=model_options.get("load_device", dev),
                                                   offload_device=model_options.get("offload_device", cpu))
        return types.SimpleNamespace(patcher=patcher, cond_stage_model=module)

    def run(tag, fn):
        start = len(calls)
        try:
            res = fn()[0]
            if hasattr(res, "patcher"):  # CLIP
                d = {"patcher": type(res.patcher).__name__, "patch_on_device": repr(getattr(res.patcher, "patch_on_device", None)),
                     "load_device": str(res.patcher.load_device), "offload_device": str(res.patcher.offload_device)}
            else:
                d = _model_summary(ctx, res)
        except Exception as e:
            d = {"error": err(e)}
        d["calls"] = calls[start:]
        d["globals"] = {"dequant_dtype": repr(L.dequant_dtype), "patch_dtype": repr(L.patch_dtype),
                        "compile_dequant": repr(side.dequant.get_compile_dequant()) if hasattr(side.dequant, "get_compile_dequant") else None}
        results[tag] = d

    results = {}
    saved = (folder_paths.get_full_path, comfy.sd.load_diffusion_model_state_dict, comfy.sd.load_text_encoder_state_dicts,
             L.dequant_dtype, L.patch_dtype, side.dequant.get_compile_dequant() if hasattr(side.dequant, "get_compile_dequant") else None)
    orig_full_path = folder_paths.get_full_path
    folder_paths.get_full_path = lambda folder, name: files.get(name) or orig_full_path(folder, name)
    comfy.sd.load_diffusion_model_state_dict, comfy.sd.load_text_encoder_state_dicts = fake_unet, fake_te
    try:
        for f in UNET_FILES:
            run(f"UnetLoaderGGUF/{f}", lambda f=f: N.UnetLoaderGGUF().load_unet(f))
        f = UNET_FILES[0]
        run("UnetLoaderGGUFAdvanced/defaults", lambda: N.UnetLoaderGGUFAdvanced().load_unet(f, **ADVANCED_DEFAULTS))
        run("UnetLoaderGGUFAdvanced/required_only", lambda: N.UnetLoaderGGUFAdvanced().load_unet(f, "default", "default", False))
        for opt, values in ADVANCED_VALUES.items():
            for v in values:
                kw = dict(ADVANCED_DEFAULTS, **{opt: v})
                run(f"UnetLoaderGGUFAdvanced/{opt}={v}", lambda kw=kw: N.UnetLoaderGGUFAdvanced().load_unet(f, **kw))
        run("UnetLoaderGGUFAdvanced/convrot+target", lambda: N.UnetLoaderGGUFAdvanced().load_unet(
            "dit/convrot_q8.gguf", **dict(ADVANCED_DEFAULTS, dequant_dtype="target")))
        clip_types = ["stable_diffusion", "sd3", "flux", "qwen_image", "ltxv", "hunyuan_video", "no_such_type"]
        for t in clip_types:
            run(f"CLIPLoaderGGUF/{t}", lambda t=t: N.CLIPLoaderGGUF().load_clip(TE_GGUF[0], t))
        for te in TE_GGUF[1:] + [PLAIN_TE]:
            run(f"CLIPLoaderGGUF/{te}", lambda te=te: N.CLIPLoaderGGUF().load_clip(te, "stable_diffusion", "default"))
        run("CLIPLoaderGGUF/device=cpu", lambda: N.CLIPLoaderGGUF().load_clip(TE_GGUF[0], "stable_diffusion", "cpu"))
        for t in ["sdxl", "sd3", "flux", "hunyuan_video", "ltxv"]:
            run(f"DualCLIPLoaderGGUF/{t}", lambda t=t: N.DualCLIPLoaderGGUF().load_clip(TE_GGUF[2], TE_GGUF[0], t))
        run("DualCLIPLoaderGGUF/mixed+cpu", lambda: N.DualCLIPLoaderGGUF().load_clip(PLAIN_TE, TE_GGUF[1], "flux", "cpu"))
        run("TripleCLIPLoaderGGUF/default", lambda: N.TripleCLIPLoaderGGUF().load_clip(TE_GGUF[0], TE_GGUF[1], TE_GGUF[2]))
        run("TripleCLIPLoaderGGUF/cpu", lambda: N.TripleCLIPLoaderGGUF().load_clip(TE_GGUF[2], PLAIN_TE, TE_GGUF[0], device="cpu"))
        run("QuadrupleCLIPLoaderGGUF/default", lambda: N.QuadrupleCLIPLoaderGGUF().load_clip(*TE_GGUF))
        run("QuadrupleCLIPLoaderGGUF/hidream-order", lambda: N.QuadrupleCLIPLoaderGGUF().load_clip(TE_GGUF[3], TE_GGUF[2], TE_GGUF[1], TE_GGUF[0]))
    finally:
        folder_paths.get_full_path, comfy.sd.load_diffusion_model_state_dict, comfy.sd.load_text_encoder_state_dicts = saved[:3]
        L.dequant_dtype, L.patch_dtype = saved[3:5]
        if saved[5] is not None:
            side.dequant.set_compile_dequant(saved[5])
    return {}, {"nodes": results}
