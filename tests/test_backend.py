# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
GGUF Backend Options and GGUF Inspect (PLAN.md M11), with a ComfyUI checkout (CPU is enough):

    COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/test_backend.py

- With every option off, a model passed through GGUF Backend Options computes bit for bit as without it; GGUF Legacy
  Processing wins over it.
- precise_dequant: every layer type dequantizes as compile_dequant's precise tier (float32, one rounding), and the
  loader's dequant_dtype and patch_dtype give way.
- lora_mode bypass: plain LoRAs, offsets included, give what the exact path gives up to rounding (within float32
  rounding in float32, a few bf16 ulps in bf16), without patching the weight; a weight that carries any other patch
  takes all of them exactly, bit for bit as without the option.
- lora_vram_reserve: the largest patched quantized weight's LoRA peak less the dequantization reserve, without the
  weights that take the side path; part of memory_required only while that model samples.
- GGUF Inspect: the report for plain, patched, Backend Options and Legacy models, and for other models.
"""
import importlib
import logging
import math
import os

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
def memory(_comfy):
    return importlib.import_module("gguf_pack.memory")


@pytest.fixture
def lk(_comfy):
    return importlib.import_module("gguf_pack.gguf_next.kernels.lora")


@pytest.fixture
def gopts(_comfy):
    return importlib.import_module("gguf_pack.gguf_next.options")


class _Net(torch.nn.Module):
    """A fused projection (Q4_K, as q, k and v of one qkv layer) and an output projection (Q8_0)."""

    def __init__(self, ops):
        super().__init__()
        L = ops.GGMLOps
        self.qkv = L.Linear(256, 96)
        self.out = L.Linear(96, 32, bias=False)
        self.load_state_dict({"qkv.weight": rand_q((96, 256), Q4_K, ops),
                              "qkv.bias": torch.randn(96, generator=torch.Generator().manual_seed(1)),
                              "out.weight": make_q(torch.randn(32, 96, generator=torch.Generator().manual_seed(2)), Q8_0, ops)},
                             strict=False)

    def forward(self, x):
        return self.out(torch.nn.functional.gelu(self.qkv(x)))


def _x(dtype=torch.bfloat16):
    return torch.randn(2, 5, 256, generator=torch.Generator().manual_seed(3)).to(dtype)


def _lora(rows, cols, rank, seed, alpha=None, dora=None):
    from comfy.weight_adapter.lora import LoRAAdapter
    g = torch.Generator().manual_seed(seed)
    up, down = torch.randn(rows, rank, generator=g) * 0.2, torch.randn(rank, cols, generator=g) * 0.2
    return LoRAAdapter(set(), (up, down, alpha, None, dora, None))


def _patcher(nodes, net):
    return nodes.GGUFModelPatcher(net, load_device=CPU, offload_device=CPU)


def _with(p, x, layer=None):
    """The model's output (or one layer's) with patcher p loaded."""
    p.patch_model(device_to=CPU)
    try:
        with torch.no_grad():
            return (layer or p.model)(x)
    finally:
        p.unpatch_model(device_to=CPU)


def _bits(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16)) if a.dtype in (torch.bfloat16, torch.float16) else torch.equal(a, b)


def _rel(a, b, ref):
    """|a - b| relative to the LoRA's effect |b - ref|."""
    return ((a.float() - b.float()).norm() / (b.float() - ref.float()).norm()).item()


# ------------------------------------------------------------------------------------------------- the node
def test_backend_node_interface(extra):
    N = extra.GGUFBackendOptions
    t = N.INPUT_TYPES()
    assert list(t["required"]) == ["precise_dequant", "lora_mode", "lora_vram_reserve"]
    assert t["required"]["lora_mode"][0] == ["exact", "bypass"] and t["required"]["lora_mode"][1]["default"] == "exact"
    assert t["required"]["precise_dequant"][1]["default"] is False and t["required"]["lora_vram_reserve"][1]["default"] is False
    # compute and int8_max_error came after 0.2.1: optional and last, so the widget values saved by 0.2.0 / 0.2.1 keep their places
    assert list(t["optional"]) == ["model", "clip", "compute", "int8_max_error"]
    assert t["optional"]["model"] == ("MODEL",) and t["optional"]["clip"] == ("CLIP",)
    assert t["optional"]["compute"][0] == ["auto", "int8", "float"] and t["optional"]["compute"][1]["default"] == "auto"
    assert N.RETURN_TYPES == ("MODEL", "CLIP") and N.TITLE == "GGUF Backend Options"
    assert N().apply() == (None, None)
    assert set(extra.NODE_CLASS_MAPPINGS) == {"GGUFLegacyProcessing", "GGUFBackendOptions", "GGUFInspect"}


def test_defaults_change_nothing(nodes, extra, ops):
    import comfy.model_patcher
    net = _Net(ops)
    p = _patcher(nodes, net)
    p.gguf_options = p.gguf_options._replace(int8="auto")
    p.add_patches({"qkv.weight": _lora(96, 256, 8, 4, alpha=4.0)}, 0.8)
    x = _x()
    ref = _with(p, x)
    model, _ = extra.GGUFBackendOptions().apply(model=p)
    assert model is not p and model.model is net and model.patches_uuid != p.patches_uuid
    assert model.gguf_options == p.gguf_options._replace(int8="auto")  # what the loaders set
    assert _bits(_with(model, x), ref)
    other = comfy.model_patcher.ModelPatcher(torch.nn.Linear(2, 2), load_device=CPU, offload_device=CPU)
    assert extra.backend_clone(other, precise=True) is other  # not a GGUF model: unchanged

    class Clip:
        def __init__(self, patcher):
            self.patcher = patcher

        def clone(self):
            return Clip(self.patcher.clone())
    clip = Clip(p)
    _, out = extra.GGUFBackendOptions().apply(lora_mode="bypass", lora_vram_reserve=True, clip=clip)
    assert out is not clip and out.patcher.gguf_options.lora_bypass and not clip.patcher.gguf_options.lora_bypass
    assert not out.patcher.gguf_options.lora_reserve  # encoding doesn't sample


# ------------------------------------------------------------------------------------------------- precise_dequant
def test_precise_dequant(nodes, extra, ops, dq, gopts):
    net = _Net(ops)
    conv = ops.GGMLOps.Conv2d(32, 8, 3)
    w = make_q(torch.randn(8, 32 * 3 * 3), Q8_0, ops)
    w.tensor_shape = torch.Size((8, 32, 3, 3))
    conv.load_state_dict({"weight": w}, strict=False)
    net.conv = conv
    p = _patcher(nodes, net)
    p.gguf_options = gopts.Options(dequant_dtype="target", patch_dtype="target")
    x = _x()
    default = _with(p, x, net.qkv)
    b = extra.backend_clone(p, precise=True)
    b.patch_model(device_to=CPU)
    try:
        assert net.qkv.options_in_effect() == (torch.float32, None, True)
        assert conv.options_in_effect() == (torch.float32, None, True)  # every layer type
        with torch.no_grad():
            out = net.qkv(x)
    finally:
        b.unpatch_model(device_to=CPU)
    weight = dq.dequantize_tensor(net.qkv.weight, torch.bfloat16, None, compile=True)  # compile_dequant's tier
    assert _bits(out, torch.nn.functional.linear(x, weight, net.qkv.bias.to(torch.bfloat16)))
    assert not _bits(out, default)


def test_precise_dequant_patches_in_float32(nodes, extra, ops, dq):
    """A patched weight is dequantized and patched in float32 and rounded once: a LoRA whose change is below bf16's
    resolution survives the rounding, which the regular path (round, then add the LoRA) loses in part."""
    import comfy.lora
    net = _Net(ops)
    p = _patcher(nodes, net)
    lora = _lora(96, 256, 8, 23, alpha=0.05)  # a small change, as a turbo LoRA's
    p.add_patches({"qkv.weight": lora}, 1.0)
    x = _x()
    b = extra.backend_clone(p, precise=True)
    out = _with(b, x, net.qkv)
    w32 = dq.dequantize_tensor(net.qkv.weight, torch.float32, torch.float32, compile=True)
    patched = comfy.lora.calculate_weight(b.patches["qkv.weight"], w32.clone(), "qkv.weight")
    assert _bits(out, torch.nn.functional.linear(x, patched.to(torch.bfloat16), net.qkv.bias.to(torch.bfloat16)))
    rounded_first = comfy.lora.calculate_weight(b.patches["qkv.weight"], w32.to(torch.bfloat16), "qkv.weight")
    change = (patched - w32).float()
    kept = lambda w: ((w.float() - w32.to(torch.bfloat16).float()) * change).sum() / (change * change).sum()  # noqa: E731
    assert abs(kept(patched.to(torch.bfloat16)) - 1) < 0.1 < abs(kept(rounded_first) - 1)


# ------------------------------------------------------------------------------------------------- lora_mode bypass
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bypass_matches_exact(nodes, extra, ops, lk, monkeypatch, dtype):
    net = _Net(ops)
    p = _patcher(nodes, net)
    x = _x(dtype)
    with torch.no_grad():
        none = net(x)
    p.add_patches({"qkv.weight": _lora(96, 256, 8, 5, alpha=4.0)}, 0.8)
    p.add_patches({"qkv.weight": _lora(96, 256, 4, 6)}, -0.5)  # stacked
    p.add_patches({"out.weight": _lora(32, 96, 8, 7, alpha=16.0)}, 1.0)
    exact = _with(p, x)
    b = extra.backend_clone(p, lora_bypass=True)
    calls = []
    real = lk.calculate_weight
    monkeypatch.setattr(lk, "calculate_weight", lambda *a, **k: calls.append(a[2]) or real(*a, **k))
    side = _with(b, x)
    assert calls == []  # no weight was patched
    assert _rel(side, exact, none) < (1e-5 if dtype == torch.float32 else 0.05)
    if dtype == torch.bfloat16:
        assert not _bits(side, exact)  # rounded elsewhere: an opt-in
    assert _bits(_with(p, x), exact)  # the original, loaded again, is exact again


def test_bypass_with_offsets(nodes, extra, ops):
    """LoRAs on q, k and v of a fused projection (rows of the weight) and on a slice of the input columns."""
    net = _Net(ops)
    p = _patcher(nodes, net)
    x = _x(torch.float32)
    with torch.no_grad():
        none = net(x)
    p.add_patches({("qkv.weight", (0, 0, 32)): _lora(32, 256, 4, 8),
                   ("qkv.weight", (0, 32, 32)): _lora(32, 256, 4, 9, alpha=2.0),
                   ("qkv.weight", (0, 64, 32)): _lora(32, 256, 4, 10)}, 0.7)
    p.add_patches({("out.weight", (1, 32, 64)): _lora(32, 64, 4, 11)}, 1.0)
    exact = _with(p, x)
    side = _with(extra.backend_clone(p, lora_bypass=True), x)
    assert _rel(side, exact, none) < 1e-5


def test_other_patches_stay_exact(nodes, extra, ops):
    """A weight that also carries a diff (or a DoRA LoRA) takes all its patches into the weight, bit for bit as
    without bypass; a weight with only plain LoRAs still takes the side path."""
    for extra_patch in (("diff", (torch.randn(96, 256, generator=torch.Generator().manual_seed(12)) * 0.01,)),
                        _lora(96, 256, 4, 13, dora=torch.ones(96, 1))):
        net = _Net(ops)
        p = _patcher(nodes, net)
        p.add_patches({"qkv.weight": _lora(96, 256, 8, 14)}, 1.0)
        p.add_patches({"qkv.weight": extra_patch}, 1.0)
        p.add_patches({"out.weight": _lora(32, 96, 8, 15)}, 1.0)
        x = _x()
        b = extra.backend_clone(p, lora_bypass=True)
        assert _bits(_with(b, x, net.qkv), _with(p, x, net.qkv))
        h = torch.nn.functional.gelu(_with(p, x, net.qkv))
        assert not _bits(_with(b, h, net.out), _with(p, h, net.out))


def test_bypass_under_torch_compile(nodes, extra, ops):
    """TorchCompileModel on a model with lora_mode bypass: the side path traces, offsets included, and gives the
    compiled exact path's result within float32 rounding. (Compiled and eager differ from each other: inductor rounds
    the traced dequantization its own way, as in 0.1.3.)"""
    if os.environ.get("GGUF_TEST_COMPILE", "0") != "1":
        pytest.skip("set GGUF_TEST_COMPILE=1")
    net = _Net(ops)
    p = _patcher(nodes, net)
    p.add_patches({("qkv.weight", (0, 32, 32)): _lora(32, 256, 4, 21, alpha=2.0)}, 0.7)
    p.add_patches({"out.weight": _lora(32, 96, 8, 22)}, 1.0)
    x = _x(torch.float32)

    def compiled(patcher):
        patcher.patch_model(device_to=CPU)
        try:
            torch._dynamo.reset()
            with torch.no_grad():
                return torch.compile(net)(x)
        finally:
            patcher.unpatch_model(device_to=CPU)
            torch._dynamo.reset()
    with torch.no_grad():
        none = net(x)
    exact, side = compiled(p), compiled(extra.backend_clone(p, lora_bypass=True))
    assert _rel(side, exact, none) < 1e-5


def test_side_terms(lk):
    lora = _lora(32, 64, 4, 16, alpha=2.0)
    up, down = lora.weights[0], lora.weights[1]
    (scale, u, d, off), = lk.side_terms([([(0.5, lora, 1.0, None, None)], "k")], (32, 64))
    assert scale == 0.5 * 2.0 / 4 and u is up and d is down and off is None
    assert lk.side_terms([([(1.0, lora, 1.0, (0, 8, 32), None)], "k")], (64, 64))[0][3] == (0, 8, 32)
    assert lk.side_terms([([(1.0, lora, 1.0, (1, 0, 64), None)], "k")], (32, 128))[0][3] == (1, 0, 64)
    refused = [
        (1.0, lora, 1.0, None, lambda a: a),  # a function
        (1.0, lora, 0.5, None, None),  # strength_model scales the weight
        (torch.tensor(1.0), lora, 1.0, None, None),  # a tensor strength
        (1.0, lora, 1.0, (2, 0, 32), None),  # no third dim
        (1.0, lora, 1.0, (0, 16, 32), None),  # past the end
        (1.0, _lora(32, 64, 4, 17, dora=torch.ones(32, 1)), 1.0, None, None),  # DoRA
        (1.0, ("diff", (torch.zeros(32, 64),)), 1.0, None, None),
    ]
    for p in refused:
        assert lk.side_terms([([p], "k")], (32, 64)) is None
    assert lk.side_terms([([(1.0, lora, 1.0, None, None)], "k")], (32, 65)) is None  # factors don't fit
    assert lk.side_terms([([(1.0, lora, 1.0, None, None)], "k")], (32, 64, 1)) is None  # not 2-D
    assert lk.side_terms([([(1.0, lora, 1.0, None, None), refused[0]], "k")], (32, 64)) is None  # all or none


# ------------------------------------------------------------------------------------------------- lora_vram_reserve
def test_lora_reserve(nodes, extra, ops, memory):
    import comfy.patcher_extension
    net = _Net(ops)
    p = _patcher(nodes, net)
    p.add_patches({"qkv.weight": _lora(96, 256, 8, 18)}, 1.0)  # plain: the fused tail
    p.add_patches({"out.weight": ("diff", (torch.zeros(32, 96),))}, 1.0)  # ComfyUI's expression
    b = extra.backend_clone(p, lora_reserve=True)
    plain, other = 96 * 256 * (2 + memory.LORA_PEAK_BYTES["plain"]), 32 * 96 * (2 + memory.LORA_PEAK_BYTES["diff"])
    assert memory.lora_reserve_bytes(b) == max(plain, other)
    net._gguf_dequant_reserve = 1000  # what the loader reserved for dequantization covers part of it
    assert memory.lora_reserve_bytes(b) == max(plain, other) - 1000
    assert memory.lora_reserve_bytes(extra.backend_clone(b, lora_bypass=True, lora_reserve=True)) == other - 1000
    precise = 96 * 256 * (4 + memory.LORA_PEAK_BYTES["plain"])  # patched in float32
    assert memory.lora_reserve_bytes(extra.backend_clone(b, precise=True, lora_reserve=True)) == precise - 1000
    from comfy.weight_adapter.loha import LoHaAdapter
    g = torch.Generator().manual_seed(25)
    w1a, w1b, w2a, w2b = (torch.randn(*s, generator=g) for s in ((96, 4), (4, 256), (96, 4), (4, 256)))
    p.add_patches({"qkv.weight": LoHaAdapter(set(), (w1a, w1b, 4.0, w2a, w2b, None, None, None))}, 1.0)  # the largest counts
    heavy = 96 * 256 * (2 + memory.LORA_PEAK_BYTES["loha"])
    assert memory.lora_reserve_bytes(extra.backend_clone(p, lora_reserve=True)) == heavy - 1000

    OUTER = comfy.patcher_extension.WrappersMP.OUTER_SAMPLE
    assert len(b.get_wrappers(OUTER, extra.RESERVE_KEY)) == 1
    assert len(extra.backend_clone(b, lora_reserve=True).get_wrappers(OUTER, extra.RESERVE_KEY)) == 1  # not twice
    assert extra.backend_clone(b, lora_reserve=False).get_wrappers(OUTER, extra.RESERVE_KEY) == []
    assert p.get_wrappers(OUTER, extra.RESERVE_KEY) == []

    net.memory_required = lambda *args, **kwargs: 100
    seen = []

    class Executor:
        class_obj = type("Guider", (), {"model_patcher": b})()

        def __call__(self, *args, **kwargs):
            seen.append(net.memory_required([1, 4, 8, 8]))
            return "sampled"
    assert extra._lora_reserve_wrapper(Executor()) == "sampled"
    # the wrapper adds the dequantization reserve (1000) and, only while this model samples, the LoRA reserve
    assert seen == [100 + 1000 + max(plain, other) - 1000] and net.memory_required([1, 4, 8, 8]) == 1100
    Executor.class_obj = type("Guider", (), {"model_patcher": extra.legacy_clone(b)})()
    extra._lora_reserve_wrapper(Executor())
    assert seen[-1] == 1100  # GGUF Legacy Processing: nothing more reserved, as in 0.1.3


def test_memory_required_keeps_its_value(memory):
    """The dequantization reserve's wrapper reads both reserves; with no LoRA reserve the value is as before."""
    class Base:
        def memory_required(self, input_shape, cond_shapes=None):
            return 1000
    b = Base()
    memory.reserve_dequant_memory(b, 24)
    assert b.memory_required([1]) == 1024
    memory.reserve_lora_memory(b, 7)
    assert b.memory_required([1]) == 1031
    memory.reserve_dequant_memory(b, 100)
    memory.reserve_lora_memory(b, 0)
    assert b.memory_required([1]) == 1100


# ------------------------------------------------------------------------------------------------- Legacy wins
def test_legacy_processing_wins(nodes, extra, ops, caplog):
    net = _Net(ops)
    p = _patcher(nodes, net)
    p.add_patches({"qkv.weight": _lora(96, 256, 8, 19)}, 1.0)
    x = _x()
    legacy = extra.legacy_clone(p)
    ref = _with(legacy, x)
    caplog.set_level(logging.WARNING)
    both = extra.backend_clone(legacy, precise=True, lora_bypass=True)
    assert any("no effect on a model passed through GGUF Legacy Processing" in r.getMessage() for r in caplog.records)
    assert _bits(_with(both, x), ref)
    both.patch_model(device_to=CPU)
    try:
        assert net.qkv.lora_side_terms() is None and net.qkv.options_in_effect()[2] is None
    finally:
        both.unpatch_model(device_to=CPU)


# ------------------------------------------------------------------------------------------------- GGUF Inspect
def test_inspect(nodes, extra, ops):
    import comfy.model_patcher
    N = extra.GGUFInspect
    assert N.INPUT_TYPES() == {"required": {}, "optional": {"model": ("MODEL",), "clip": ("CLIP",)}}
    assert N.RETURN_TYPES == ("STRING",) and N.OUTPUT_NODE and math.isnan(N.IS_CHANGED())
    net = _Net(ops)
    p = _patcher(nodes, net)
    p.gguf_path = "/models/unet/anima-Q4_K.gguf"
    p.add_patches({"qkv.weight": _lora(96, 256, 8, 20)}, 1.0)
    out = N().inspect(model=p)
    text = out["result"][0]
    assert out["ui"]["text"] == (text,)
    assert text.startswith("model (GGUF): anima-Q4_K.gguf")
    assert "Q4_K: 1 tensors" in text and "Q8_0: 1 tensors" in text and "float32: 1 tensors" in text
    assert "none: computes as 0.1.3" in text and "each kernel's native precision" in text
    assert "1 patched weights; 1 quantized ones take their patches on every call" in text
    assert "0.1.3's PyTorch kernels on cpu" in text and "RAM: not loaded yet" in text

    b = extra.backend_clone(p, precise=True, lora_bypass=True, lora_reserve=True)
    text = N().inspect(model=b)["result"][0]
    assert "GGUF Backend Options: precise_dequant, lora_mode bypass, lora_vram_reserve" in text
    assert "(1 as a side path, 0 in the weight)" in text and "float32, rounded once (precise_dequant)" in text
    assert "VRAM kept free for the LoRA math while sampling: nothing beyond the dequantization reserve" in text  # side path

    text = N().inspect(model=extra.legacy_clone(p))["result"][0]
    assert "none: GGUF Legacy Processing (v0.1.3)" in text and "0.1.3's process-wide settings" in text

    other = comfy.model_patcher.ModelPatcher(torch.nn.Linear(2, 2), load_device=CPU, offload_device=CPU)
    clip = type("Clip", (), {"patcher": other})()
    text = N().inspect(model=p, clip=clip)["result"][0]
    assert "text encoder: not from the GGUF loaders (ModelPatcher)" in text
    assert N().inspect()["result"][0] == "GGUF Inspect: nothing connected"


def test_inspect_kernel_lines_on_cuda(extra, ops, dq):
    """On CUDA the report names each type's kernel from the self-check gates: decided on first use, then the compiled
    kernel once it passed its check against 0.1.3's."""
    if os.environ.get("GGUF_TEST_DEVICE") != "cuda" or not torch.cuda.is_available():
        pytest.skip("set GGUF_TEST_DEVICE=cuda")
    compat = importlib.import_module("gguf_pack.gguf_next.kernels.dequant_compat")
    if not compat.HAS_TRITON:
        pytest.skip("no Triton")
    dev = torch.device("cuda", torch.cuda.current_device())
    w = make_q(torch.randn(64, 256, generator=torch.Generator().manual_seed(24)), Q8_0, ops).to(dev)
    states = compat.GATE.state()
    before = [k for k in states if k[0] == str(dev) and getattr(k[1], "name", None) == "Q8_0"]
    if not before:
        assert extra._kernel_lines(["Q8_0", "F32"], dev) == ["Q8_0: decided on first use"]
    dq.dequantize_tensor(w, torch.bfloat16)
    lines = extra._kernel_lines(["Q8_0", "F32"], dev)
    assert lines[0] in ("Q8_0: compiled kernel, checked bit for bit against 0.1.3's",
                        "Q8_0: 0.1.3's eager kernel (the compiled one failed its check)")
    assert extra._kernel_lines(["Q8_0"], torch.device("cpu")) == ["0.1.3's PyTorch kernels on cpu"]
