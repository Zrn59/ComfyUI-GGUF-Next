# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Per-model options, the exceptions E1-E3 and E5, and GGUF Legacy Processing (v0.1.3) (PLAN.md M6), with a ComfyUI
checkout (CPU is enough):

    COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/test_options.py

- E1: each model computes with its own loader's dequant_dtype / patch_dtype, whatever the last loader set; through
  the Legacy node it computes with that process-wide value, as in 0.1.3.
- E2, E5: compile_dequant is per model and means the precise tier (fp32 math, one rounding); the process-wide switch
  only reaches layers outside the GGUF loaders and models passed through the Legacy node.
- E3: hook (scheduled) LoRAs reach quantized weights like regular LoRAs; through the Legacy node they don't, as in
  0.1.3.
- The divergence warning: once per model and setting, exactly when a model's own option differs from the value 0.1.3
  would have used.
"""
import importlib
import logging

import gguf
import pytest
import torch

from test_ops import make_q, rand_q

Q4_K, Q8_0 = gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q8_0
CPU = torch.device("cpu")


@pytest.fixture
def nodes(_comfy):
    return importlib.import_module("gguf_pack.nodes")


@pytest.fixture
def extra(_comfy):
    return importlib.import_module("gguf_pack.nodes_extra")


@pytest.fixture
def gopts(_comfy):
    return importlib.import_module("gguf_pack.gguf_next.options")


@pytest.fixture
def clean_globals(ops, dq):
    """The process-wide state 0.1.3's loaders set, restored afterwards."""
    L = ops.GGMLOps.Linear
    saved = (L.dequant_dtype, L.patch_dtype, dq.get_compile_dequant())
    L.dequant_dtype = L.patch_dtype = None
    dq.set_compile_dequant(False)
    yield L
    L.dequant_dtype, L.patch_dtype = saved[:2]
    dq.set_compile_dequant(saved[2])


class _Net(torch.nn.Module):
    def __init__(self, ops):
        super().__init__()
        L = ops.GGMLOps
        self.lin1 = L.Linear(256, 64)
        self.lin2 = L.Linear(64, 32, bias=False)
        self.load_state_dict({"lin1.weight": rand_q((64, 256), Q4_K, ops),
                              "lin1.bias": torch.randn(64, generator=torch.Generator().manual_seed(1)),
                              "lin2.weight": make_q(torch.randn(32, 64, generator=torch.Generator().manual_seed(2)), Q8_0, ops)},
                             strict=False)

    def forward(self, x):
        return self.lin2(torch.nn.functional.gelu(self.lin1(x)))


def _x(dtype=torch.bfloat16):
    return torch.randn(3, 256, generator=torch.Generator().manual_seed(3)).to(dtype)


def _loaded(nodes, net, options=None):
    p = nodes.GGUFModelPatcher(net, load_device=CPU, offload_device=CPU)
    if options is not None:
        p.gguf_options = options
    p.patch_model(device_to=CPU)
    return p


def _run(net, x):
    with torch.no_grad():
        return net(x)


def _bits(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16)) if a.dtype in (torch.bfloat16, torch.float16) else torch.equal(a, b)


# ------------------------------------------------------------------------------------------------- E1
def test_each_model_computes_with_its_own_dequant_dtype(nodes, extra, gopts, ops, clean_globals):
    L, x = clean_globals, _x()
    bare = _Net(ops)  # outside the GGUF loaders: the class attributes, as in 0.1.3
    L.dequant_dtype = "target"
    ref_target = _run(bare, x)
    L.dequant_dtype = None
    ref_native = _run(bare, x)
    assert not _bits(ref_target, ref_native)  # bf16 math against the kernels' native fp16: the option matters

    net_a, net_b = _Net(ops), _Net(ops)
    pa = _loaded(nodes, net_a, gopts.Options(dequant_dtype="target"))  # an Advanced loader with "target"
    _loaded(nodes, net_b)  # a plain loader
    for last_loader in (None, "target", torch.float32):  # whatever the last loader left in the class attribute
        L.dequant_dtype = last_loader
        assert _bits(_run(net_a, x), ref_target) and _bits(_run(net_b, x), ref_native)

    legacy = extra.legacy_clone(pa)
    legacy.patch_model(device_to=CPU)
    L.dequant_dtype = None  # 0.1.3: the last loader's value applies to every model
    assert _bits(_run(net_a, x), ref_native)
    L.dequant_dtype = "target"
    assert _bits(_run(net_a, x), ref_target)


def test_dtype_options_stay_on_linear_layers(nodes, gopts, ops, clean_globals):
    # 0.1.3's options were class attributes of GGMLOps.Linear: other layer types never saw them
    conv = ops.GGMLOps.Conv2d(32, 8, 3)
    w = make_q(torch.randn(8, 32 * 3 * 3), Q8_0, ops)
    w.tensor_shape = torch.Size((8, 32, 3, 3))
    conv.load_state_dict({"weight": w}, strict=False)
    p = nodes.GGUFModelPatcher(torch.nn.Sequential(conv), load_device=CPU, offload_device=CPU)
    p.gguf_options = gopts.Options(dequant_dtype="target")
    p.patch_model(device_to=CPU)
    assert conv.options_in_effect() == (None, None, False)


# ------------------------------------------------------------------------------------------------- E2, E5
def test_precise_and_exact_dequantization(dq, ops, clean_globals):
    q = rand_q((64, 256), Q4_K, ops)
    precise = dq.dequantize_tensor(q, torch.bfloat16, None, compile=True)
    fp32_once = dq.dequantize_tensor(q, torch.float32, torch.float32).to(torch.bfloat16)  # fp32 math, one rounding
    assert _bits(precise, fp32_once)
    native = dq.dequantize_tensor(q, torch.bfloat16, None)
    assert _bits(dq.dequantize_tensor(q, torch.bfloat16, None, compile=False), native)
    assert not _bits(precise, native)  # the native kernel rounds its fp16 products before the cast


def test_compile_dequant_is_per_model(nodes, extra, gopts, ops, dq, monkeypatch, clean_globals):
    x = _x()
    calls = []
    real = dq.dequantize

    def spy(*args, **kwargs):
        calls.append(kwargs.get("compile"))
        return real(*args, **kwargs)
    monkeypatch.setattr(dq, "dequantize", spy)
    net_c, net_p = _Net(ops), _Net(ops)
    pc = _loaded(nodes, net_c, gopts.Options(compile_dequant=True))
    _loaded(nodes, net_p)
    _run(net_c, x)
    _run(net_p, x)
    assert calls[:2] == [True, True] and calls[2:] == [False, False]
    calls.clear()
    legacy = extra.legacy_clone(pc)
    legacy.patch_model(device_to=CPU)
    _run(net_c, x)
    assert calls == [None, None]  # 0.1.3's process-wide switch decides


# ------------------------------------------------------------------------------------------------- the Legacy node
def test_legacy_node_interface(extra):
    N = extra.GGUFLegacyProcessing
    assert N.INPUT_TYPES() == {"required": {}, "optional": {"model": ("MODEL",), "clip": ("CLIP",)}}
    assert N.RETURN_TYPES == ("MODEL", "CLIP") and N.TITLE == "GGUF Legacy Processing (v0.1.3)"
    assert extra.NODE_CLASS_MAPPINGS == {"GGUFLegacyProcessing": N}
    assert N().apply() == (None, None)


def test_legacy_clone(nodes, extra, gopts, ops):
    import comfy.model_patcher
    p = nodes.GGUFModelPatcher(_Net(ops), load_device=CPU, offload_device=CPU)
    p.gguf_options = gopts.Options(dequant_dtype=torch.bfloat16)
    n = extra.legacy_clone(p)
    assert n is not p and n.model is p.model and n.patches_uuid != p.patches_uuid
    assert n.gguf_options == gopts.Options(dequant_dtype=torch.bfloat16, legacy=True) and not p.gguf_options.legacy
    assert n.clone().gguf_options.legacy
    other = comfy.model_patcher.ModelPatcher(torch.nn.Linear(2, 2), load_device=CPU, offload_device=CPU)
    assert extra.legacy_clone(other) is other  # not a GGUF model: unchanged

    class Clip:
        def __init__(self, patcher):
            self.patcher = patcher

        def clone(self):
            return Clip(self.patcher.clone())
    clip = Clip(p)
    model, out = extra.GGUFLegacyProcessing().apply(model=p, clip=clip)
    assert model.gguf_options.legacy and out is not clip and out.patcher.gguf_options.legacy and not clip.patcher.gguf_options.legacy
    plain = Clip(other)
    assert extra.GGUFLegacyProcessing().apply(clip=plain)[1] is plain


# ------------------------------------------------------------------------------------------------- the warning
def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "Legacy Processing" in r.getMessage()]


def test_divergence_warning_fires_exactly_when_options_differ(nodes, extra, gopts, ops, dq, caplog, clean_globals):
    L = clean_globals
    caplog.set_level(logging.WARNING)
    _loaded(nodes, _Net(ops))  # its options are 0.1.3's global ones: nothing differs
    assert _warnings(caplog) == []
    L.dequant_dtype = "target"  # another (Advanced) loader ran last
    p = _loaded(nodes, _Net(ops))
    msgs = _warnings(caplog)
    assert len(msgs) == 1 and "dequant_dtype=None" in msgs[0] and "'target'" in msgs[0]
    p.patch_model(device_to=CPU)  # once per model and setting
    assert len(_warnings(caplog)) == 1
    extra.legacy_clone(p).patch_model(device_to=CPU)  # through the Legacy node it computes as 0.1.3: no warning
    assert len(_warnings(caplog)) == 1
    _loaded(nodes, _Net(ops), gopts.Options(dequant_dtype="target"))  # the same value as the global one
    assert len(_warnings(caplog)) == 1
    dq.set_compile_dequant(True)
    _loaded(nodes, _Net(ops), gopts.Options(dequant_dtype="target"))
    assert len(_warnings(caplog)) == 2 and "compile_dequant=False" in _warnings(caplog)[1]
    norm = torch.nn.Sequential(ops.GGMLOps.LayerNorm(8))  # no quantized weight: no option changes it
    _loaded(nodes, norm)
    assert len(_warnings(caplog)) == 2
    # E5: the switch agrees with the model, the rounding does not
    _loaded(nodes, _Net(ops), gopts.Options(dequant_dtype="target", compile_dequant=True))
    assert len(_warnings(caplog)) == 3 and "float32" in _warnings(caplog)[2]
    dq.set_compile_dequant(False)
    _loaded(nodes, norm, gopts.Options(dequant_dtype="target", compile_dequant=True))  # nothing to dequantize
    assert len(_warnings(caplog)) == 3


def test_divergence_warning_for_a_model_that_stays_loaded(nodes, ops, caplog, clean_globals):
    """0.1.3 read the process-wide options on every call, so a loader that ran after a model loaded changed that
    model as well. ComfyUI hands a loaded model out again through LoadedModel.model_load, which calls
    model_patches_to with the device and then model_dtype() (None for this model, as for a text encoder); detach()
    (unloading) calls it with a device only."""
    import comfy.model_management
    L = clean_globals
    caplog.set_level(logging.WARNING)
    p = _loaded(nodes, _Net(ops))
    p.model_patches_to(torch.bfloat16)
    assert _warnings(caplog) == []
    L.dequant_dtype = "target"  # an Advanced loader ran while the model stayed loaded
    p.detach(unpatch_all=False)  # unloading: the model computes nothing more
    assert _warnings(caplog) == []
    comfy.model_management.LoadedModel(p).model_load()  # handed out again
    msgs = _warnings(caplog)
    assert len(msgs) == 1 and "dequant_dtype=None" in msgs[0]
    nodes.GGUFModelPatcher(_Net(ops), load_device=CPU, offload_device=CPU).model_patches_to(torch.bfloat16)  # never loaded
    assert len(_warnings(caplog)) == 1


# ------------------------------------------------------------------------------------------------- E3
def _hook_lora(nodes, net, legacy, extra):
    import comfy.hooks
    from comfy.weight_adapter.lora import LoRAAdapter
    g = torch.Generator().manual_seed(9)
    up, down = torch.randn(64, 4, generator=g) * 0.05, torch.randn(4, 256, generator=g) * 0.05
    patches = {"lin1.weight": LoRAAdapter(set(), (up, down, None, None, None, None))}
    p = nodes.GGUFModelPatcher(net, load_device=CPU, offload_device=CPU)
    if legacy:
        p = extra.legacy_clone(p)
    return p, patches, comfy.hooks.create_hook_lora(lora={}, strength_model=1.0, strength_clip=1.0)


@pytest.mark.parametrize("legacy", [False, True])
def test_hook_lora_reaches_quantized_weights(nodes, extra, ops, caplog, legacy, clean_globals):
    x = _x(torch.float32)
    caplog.set_level(logging.WARNING)
    net = _Net(ops)
    none = _run(net, x)
    p, patches, group = _hook_lora(nodes, net, legacy, extra)
    regular = p.clone()
    regular.add_patches(patches, 1.0)
    regular.patch_model(device_to=CPU)
    with_lora = _run(net, x)
    regular.unpatch_model(device_to=CPU)
    assert not _bits(with_lora, none)
    p.patch_model(device_to=CPU)
    p.add_hook_patches(group.hooks[0], patches, 1.0, 1.0)
    p.patch_hooks(group)
    hooked = _run(net, x)
    if legacy:  # 0.1.3: the hook patch fails on the raw blocks and the layer runs without it
        assert _bits(hooked, none)
    else:
        assert _bits(hooked, with_lora) and any("hook (scheduled) LoRAs now reach" in m for m in _warnings(caplog))
    p.patch_hooks(None)
    assert _bits(_run(net, x), none)  # unpatched
    p.patch_hooks(group)  # MaxSpeed hook mode: the second time from ComfyUI's cache
    assert _bits(_run(net, x), none if legacy else with_lora)
    p.unpatch_model(device_to=CPU)
    assert getattr(net.lin1.weight, "patches", []) == []
