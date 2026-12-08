# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""The loaders' options and what each model computes with them (PLAN.md §4.2 E1, E2, M6). The loaders run as ComfyUI
calls them, with ComfyUI's model builders replaced by layer builders (as in the nodes scenario), in orders where
0.1.3 lets one loader's options reach another model: an Advanced loader's dequant_dtype under a later plain loader,
a text encoder under a later Advanced loader, compile_dequant under a later plain loader. Then every GGML Linear
layer of the model runs on a fixed bf16 input.
- Keys without a prefix: what 0.1.3 computes. A side with GGUF Legacy Processing (v0.1.3) passes the models through
  it first, and must give 0.1.3's bits.
- Keys under "0.2/": the side's default, per-model options. Only on sides with that node (intended differences,
  bench/compare.py)."""
import os

from scenarios._util import err, module_from_sd, out

UNET = "dit/all_types.gguf"
TE = "te/llama/llama.gguf"
ADVANCED = {"dequant_dtype": "default", "patch_dtype": "default", "patch_on_device": False, "compile_dequant": False,
            "mmap_policy": "auto", "model_dtype": "default", "dynamic_vram": "off"}


def options(ctx):
    import comfy.model_patcher
    import comfy.sd
    import folder_paths
    torch, side = ctx.torch, ctx.side
    N, L, dq = side.nodes, side.ops.GGMLOps.Linear, side.dequant
    legacy = getattr(side, "nodes_extra", None)
    dev, cpu = torch.device(ctx.device), torch.device("cpu")
    files = {f: os.path.join(ctx.corpus, f) for f in (UNET, TE)}
    tensors, meta = {}, {"errors": {}, "cases": []}

    class FakeBase(torch.nn.Module):
        def __init__(self, dm):
            super().__init__()
            self.diffusion_model = dm

        def get_dtype(self):
            return torch.float16

        def memory_required(self, input_shape, cond_shapes={}):  # noqa: B006 - ComfyUI's signature
            return 0

    class FakeClip:
        def __init__(self, patcher, module):
            self.patcher, self.cond_stage_model = patcher, module

        def clone(self):
            return FakeClip(self.patcher.clone(), self.cond_stage_model)

    def fake_unet(sd, model_options={}, metadata=None, **kwargs):  # noqa: B006
        dm = module_from_sd(torch, model_options.get("custom_operations") or side.ops.GGMLOps, sd)
        return comfy.model_patcher.ModelPatcher(FakeBase(dm), load_device=dev, offload_device=cpu)

    def fake_te(clip_type=None, state_dicts=(), model_options={}, embedding_directory=None, **kwargs):  # noqa: B006
        module = torch.nn.Module()
        module.te = module_from_sd(torch, model_options.get("custom_operations") or side.ops.GGMLOps, state_dicts[0])
        return FakeClip(comfy.model_patcher.ModelPatcher(module, load_device=dev, offload_device=cpu), module)

    def run_layers(tag, patcher, twice=False):
        """Every GGML Linear layer of the model on a fixed input (twice where the first call compiles)."""
        patcher.patch_model(device_to=dev)
        try:
            g = torch.Generator().manual_seed(7)
            for name, m in sorted(patcher.model.named_modules(), key=lambda kv: kv[0]):
                if not isinstance(m, L):
                    continue
                x = torch.randn(3, m.in_features, generator=g).to(dev, torch.bfloat16)
                with torch.no_grad():
                    y = m(x)
                    if twice:
                        y = m(x)
                tensors[f"{tag}/{name}"] = out(y, torch)
        finally:
            patcher.unpatch_model(device_to=cpu)

    def both(tag, model, twice=False):
        """0.1.3's result under `tag` (through the Legacy node where there is one), the default under 0.2/`tag`."""
        if legacy is None:
            run_layers(tag, model, twice)
            return
        run_layers(f"0.2/{tag}", model, twice)
        run_layers(tag, legacy.legacy_clone(model), twice)

    def case(tag, fn, twice=False):
        try:
            fn(twice)
            meta["cases"].append(tag)
        except Exception as e:
            meta["errors"][tag] = err(e)

    saved = (folder_paths.get_full_path, comfy.sd.load_diffusion_model_state_dict, comfy.sd.load_text_encoder_state_dicts,
             L.dequant_dtype, L.patch_dtype, dq.get_compile_dequant())
    orig_full_path = folder_paths.get_full_path
    folder_paths.get_full_path = lambda folder, name: files.get(name) or orig_full_path(folder, name)
    comfy.sd.load_diffusion_model_state_dict, comfy.sd.load_text_encoder_state_dicts = fake_unet, fake_te
    try:
        def e1_unet(twice):  # an Advanced loader's dequant_dtype, then a plain loader runs
            a = N.UnetLoaderGGUFAdvanced().load_unet(UNET, **dict(ADVANCED, dequant_dtype="target"))[0]
            N.UnetLoaderGGUF().load_unet(UNET)
            both("e1_unet", a, twice)
        case("e1_unet", e1_unet)

        def e1_clip(twice):  # a text encoder, then an Advanced loader with dequant_dtype runs
            clip = N.CLIPLoaderGGUF().load_clip(TE, "stable_diffusion")[0]
            N.UnetLoaderGGUFAdvanced().load_unet(UNET, **dict(ADVANCED, dequant_dtype="target"))
            if legacy is None:
                run_layers("e1_clip", clip.patcher)
            else:
                run_layers("0.2/e1_clip", clip.patcher)
                run_layers("e1_clip", legacy.GGUFLegacyProcessing().apply(clip=clip)[1].patcher)
        case("e1_clip", e1_clip)
        L.dequant_dtype = L.patch_dtype = None

        if ctx.device == "cpu" and os.environ.get("GGUF_TEST_COMPILE") != "1":
            meta["e2"] = "skipped: CPU inductor runs only with GGUF_TEST_COMPILE=1"
        else:
            def e2(twice):  # compile_dequant on one model, then a plain loader runs (it leaves the switch on)
                c = N.UnetLoaderGGUFAdvanced().load_unet(UNET, **dict(ADVANCED, compile_dequant=True))[0]
                plain = N.UnetLoaderGGUF().load_unet(UNET)[0]
                both("e2_plain", plain, twice)
                both("e2_compiled", c, twice)
            case("e2", e2, twice=True)
    finally:
        folder_paths.get_full_path, comfy.sd.load_diffusion_model_state_dict, comfy.sd.load_text_encoder_state_dicts = saved[:3]
        L.dequant_dtype, L.patch_dtype = saved[3:5]
        dq.set_compile_dequant(saved[5])
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
    return tensors, meta
