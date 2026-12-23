# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
GGUF Backend Options' compute int8 (gguf_next/kernels/int8.py). The kernel and layer tests need a CUDA GPU with INT8
tensor cores, Triton and comfy_kitchen; the rules for when a layer computes as without the option run anywhere.

    COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/test_int8.py
"""
import importlib

import gguf
import pytest
import torch

from test_ops import make_q

Q = gguf.GGMLQuantizationType
ROWS, COLS, TOKENS = 128, 1024, 96


@pytest.fixture
def int8(_comfy):
    return importlib.import_module("gguf_pack.gguf_next.kernels.int8")


@pytest.fixture
def options(_comfy):
    return importlib.import_module("gguf_pack.gguf_next.options")


@pytest.fixture
def gpu(int8):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    reason = int8.unsupported(device)
    if reason:
        pytest.skip(reason)
    return device


def blocks_weight(ops, name, rows=ROWS, cols=COLS):
    """A quantized weight of random blocks with sane scales."""
    qtype = ops.qtypes.member(name)
    block_size, type_size = ops.qtypes.GGML_QUANT_SIZES[qtype]
    raw = ops.dequant_compat.probe_blocks(name, type_size, "sane", rows * cols // block_size)
    return ops.GGMLTensor(raw.reshape(rows, -1), tensor_type=qtype, tensor_shape=torch.Size((rows, cols)))


def layer(ops, options, weight, device, bias=True, **opts):
    """A GGML Linear under the given options, as a GGUF patcher's load() leaves it."""
    rows, cols = weight.tensor_shape
    lin = ops.GGMLOps.Linear(cols, rows, bias=bias)
    sd = {"weight": weight.to(device)}
    if bias:
        sd["bias"] = (torch.arange(rows) * 0.01).to(device)
    lin.load_state_dict(sd, strict=False)
    options.attach(lin, ops.GGMLLayer, options.Options(**opts))
    return lin


def tokens(device, cols=COLS, n=TOKENS, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(5)
    x = torch.randn(1, n, cols, generator=g)
    x[..., 3] *= 30  # an outlier channel
    return x.to(device, dtype)


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


@pytest.mark.parametrize("kind", ["dense", "Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"])
def test_kernel_matches_plain_torch(int8, ops, dq, gpu, kind):
    """Dequantize, rotate, scale, round: one kernel against the same steps in torch, on a ragged number of groups."""
    assert kind == "dense" or kind in int8.FUSED
    rows = 37
    if kind == "dense":
        source = weight = (torch.randn(rows, COLS) * 0.02).to(gpu, torch.float16)
    else:
        t = blocks_weight(ops, kind, rows)
        source = torch.Tensor(t.data).to(gpu)
        weight = torch.Tensor(dq.dequantize_tensor(t.to(gpu), dtype=torch.float16))
    h = dq.regular_hadamard(256, gpu)
    scale = int8.row_scales(weight, h)
    codes = int8.rotate_quantize(source, kind, (rows, COLS), 1 / scale)
    want = (int8.rotated(weight, h) / scale[:, None]).round().clamp(-127, 127)
    diff = (codes.float() - want).abs()
    assert codes.shape == (rows, COLS) and codes.dtype == torch.int8
    assert diff.max() <= 1 and (diff > 0).float().mean() < 0.02  # fp32 inside the kernel, fp16 in the reference
    assert codes.abs().amax(1).min() >= 126  # each row uses the whole INT8 range


def test_row_of_zeros(int8, dq, gpu):
    w = torch.zeros(4, 512, device=gpu, dtype=torch.float16)
    w[1] = 0.5
    scale = int8.row_scales(w, dq.regular_hadamard(256, gpu))
    codes = int8.rotate_quantize(w, "dense", (4, 512), 1 / scale)
    assert torch.isfinite(scale).all() and not codes[0].any() and codes[1].any()


@pytest.mark.parametrize("name", ["Q8_0", "Q4_1", "Q4_K", "Q6_K", "Q2_K", "IQ4_NL"])  # the last one: no decoder in the kernel
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_layer_is_close_and_scales_are_cached(ops, options, gpu, name, dtype):
    w = blocks_weight(ops, name)
    x = tokens(gpu, dtype=dtype)
    ref = layer(ops, options, w, gpu)(x)
    lin = layer(ops, options, w, gpu, int8=True)
    out = lin(x)
    assert out.dtype == dtype and out.shape == ref.shape and type(out) is torch.Tensor
    assert not torch.equal(out, ref) and rel(out, ref) < 0.03
    scales = lin.__dict__["_gguf_int8_scales"]
    assert torch.equal(lin(x), out) and lin.__dict__["_gguf_int8_scales"] is scales
    lin.load_state_dict({"weight": blocks_weight(ops, "Q8_0").to(gpu)}, strict=False)
    assert "_gguf_int8_scales" not in lin.__dict__  # another weight, other scales


def test_weight_on_the_cpu(ops, options, gpu):
    """An offloaded layer (partial load): the blocks go to the GPU for the call, the scales stay there."""
    w = blocks_weight(ops, "Q4_K")
    on_gpu, offloaded = (layer(ops, options, w, d, bias=False, int8=True) for d in (gpu, "cpu"))
    x = tokens(gpu)
    assert torch.equal(on_gpu(x), offloaded(x)) and torch.equal(on_gpu(x), offloaded(x))


def lora_patch(rows, cols, rank=4, seed=1, dora=None):
    from comfy.weight_adapter.lora import LoRAAdapter
    g = torch.Generator().manual_seed(seed)
    up, down = torch.randn(rows, rank, generator=g), torch.randn(rank, cols, generator=g)
    return (0.8, LoRAAdapter(set(), (up, down, 4.0, None, dora, None)), 1.0, None, None)


def test_lora_runs_beside_the_layer(ops, options, gpu):
    w = blocks_weight(ops, "Q4_K")
    x = tokens(gpu)
    plain, exact = layer(ops, options, w, gpu), layer(ops, options, w, gpu, int8=False)
    fast = layer(ops, options, w, gpu, int8=True)
    for lin in (exact, fast):
        lin.weight.patches = [([lora_patch(ROWS, COLS)], "k")]
    ref = exact(x)
    assert rel(plain(x), ref) > 0.1  # the LoRA matters
    assert rel(fast(x), ref) < 0.03
    assert "_gguf_int8_scales" in fast.__dict__


def test_other_patches_go_into_the_weight(ops, options, gpu):
    """A DoRA can't run beside the layer: that layer computes exactly as without the option."""
    w = blocks_weight(ops, "Q4_K")
    x = tokens(gpu)
    out = []
    for on in (False, True):
        lin = layer(ops, options, w, gpu, int8=on)
        lin.weight.patches = [([lora_patch(ROWS, COLS, dora=torch.ones(ROWS, 1))], "k")]
        out.append(lin(x))
    assert torch.equal(*out)


def test_calls_that_compute_as_without_the_option(ops, options, _comfy, monkeypatch):
    """Few tokens, rows that aren't whole rotation groups, BF16 weights, weight wrappers, float32 activations, Legacy
    Processing, tracing: bit for bit the default path. Runs on the CPU too."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def same(weight, x, prepare=lambda lin: None, **opts):
        out = []
        for on in (False, True):
            lin = layer(ops, options, weight, device, int8=on, **opts)
            prepare(lin)
            out.append(lin(x))
            assert "_gguf_int8_scales" not in lin.__dict__
        assert torch.equal(*out)

    w = blocks_weight(ops, "Q8_0")
    same(w, tokens(device, n=8))
    same(blocks_weight(ops, "Q8_0", cols=1024 + 32), tokens(device, cols=1024 + 32))
    same(make_q(torch.randn(ROWS, COLS), Q.BF16, ops), tokens(device))
    same(w, tokens(device, dtype=torch.float32))
    same(w, tokens(device), legacy=True)
    same(w, tokens(device), prepare=lambda lin: setattr(lin, "weight_function", [lambda t: t * 2]))
    monkeypatch.setattr(ops.int8_kernels, "is_compiling", lambda: True)
    same(w, tokens(device))


def test_unsupported_device_warns_once(ops, options, int8, _comfy, caplog):
    """On the CPU (or without Triton, comfy_kitchen or an RTX card) the layer computes as usual, with one warning."""
    w = blocks_weight(ops, "Q8_0")
    x = tokens("cpu")
    lin = layer(ops, options, w, "cpu", int8=True)
    with caplog.at_level("WARNING"):
        out = lin(x), lin(x)
    assert torch.equal(out[0], layer(ops, options, w, "cpu")(x)) and torch.equal(*out)
    assert len([r for r in caplog.records if "INT8 compute needs an NVIDIA GPU" in r.getMessage()]) == 1


@pytest.mark.parametrize("name, group", [("INT8_CR", 256), ("INT8_CR", 0), ("INT4_CR", 256)])
def test_convrot_codes_are_used_as_they_are(ops, dq, options, gpu, name, group):
    """molbal's Q8_CR and Q4_CR weights are rotated INT8 / INT4 codes already: no new rounding of the weight."""
    g = torch.Generator().manual_seed(2)
    top = 128 if name == "INT8_CR" else 8
    q = torch.randint(1 - top, top, (ROWS, COLS), dtype=torch.int8, generator=g)
    raw = q if name == "INT8_CR" else (q[:, ::2].view(torch.uint8) & 15) | ((q[:, 1::2].view(torch.uint8) & 15) << 4)
    qtype = dq.INT8_CONVROT if name == "INT8_CR" else dq.INT4_CONVROT
    w = ops.GGMLTensor(raw, tensor_type=qtype, tensor_shape=torch.Size((ROWS, COLS)))
    w.comfy_scale, w.convrot_groupsize, w.comfy_quant_group = torch.rand(ROWS, generator=g) * 0.01 + 0.001, group, 0
    lin = layer(ops, options, w, gpu, int8=True)
    codes, scale, used = lin.int8_codes(lin.weight, name, (ROWS, COLS))
    assert torch.equal(codes.cpu(), q) and used == group and torch.equal(scale.cpu(), w.comfy_scale)
    x = tokens(gpu)
    # without the rotation the outlier channel takes most of the activations' INT8 range, as in ComfyUI
    assert rel(lin(x), layer(ops, options, w, gpu)(x)) < (0.03 if group else 0.06)


def test_a_launch_failure_falls_back(ops, options, int8, gpu, monkeypatch, caplog):
    """The kernels failing in the middle of a generation: the layer goes on as without the option; running out of
    memory is ComfyUI's to handle."""
    import comfy.model_management
    oom = comfy.model_management.OOM_EXCEPTION
    oom = oom[0] if isinstance(oom, tuple) else oom
    gate = int8.Gate("INT8 compute", lambda device, kind: None)
    monkeypatch.setattr(ops, "INT8_GATE", gate)
    w = blocks_weight(ops, "Q4_K")
    x = tokens(gpu)
    ref = layer(ops, options, w, gpu)(x)
    lin = layer(ops, options, w, gpu, int8=True)

    def fails(error):
        def linear(*args):
            raise error
        return linear
    monkeypatch.setattr(int8, "linear", fails(oom("full")))
    with pytest.raises(oom):
        lin(x)
    monkeypatch.setattr(int8, "linear", fails(RuntimeError("launch")))
    with caplog.at_level("WARNING"):
        assert torch.equal(lin(x), ref) and torch.equal(lin(x), ref)
    assert list(gate.state().values()) == [False] and len([r for r in caplog.records if "launch" in r.getMessage()]) == 1


def test_warns_with_torch_compile(ops, options, _comfy, caplog):
    """TorchCompileModel traces the default path, so int8 does nothing there: say it once."""
    nodes = importlib.import_module("gguf_pack.nodes")
    net = torch.nn.Module()
    slot = options.attach(net, ops.GGMLLayer, options.Options(int8=True))

    class Patcher:
        gguf_options = options.Options(int8=True, precise=True)
        wrappers = {"apply_model": {"torch.compile": [None]}}
    with caplog.at_level("WARNING"):
        for _ in range(2):
            nodes.GGUFModelPatcher._warn_divergence(Patcher(), slot)
    assert len([r for r in caplog.records if "no effect together with TorchCompileModel" in r.getMessage()]) == 1


def test_a_failed_check_turns_the_type_off(ops, options, int8, gpu, monkeypatch):
    monkeypatch.setattr(ops, "INT8_GATE", int8.Gate("INT8 compute", lambda device, kind: "differs"))
    w = blocks_weight(ops, "Q4_K")
    x = tokens(gpu)
    assert torch.equal(layer(ops, options, w, gpu, int8=True)(x), layer(ops, options, w, gpu)(x))


def test_node_sets_the_option_on_the_model_only(_comfy, monkeypatch):
    extra = importlib.import_module("gguf_pack.nodes_extra")
    seen = []
    monkeypatch.setattr(extra, "backend_clone", lambda patcher, **changes: seen.append(changes) or patcher)

    class Clip:
        patcher = object()

    node = extra.GGUFBackendOptions()
    node.apply(model=object(), clip=Clip(), compute="int8")
    node.apply(model=object())
    assert [c["int8"] for c in seen] == [True, False, False]
    assert node.INPUT_TYPES()["optional"]["compute"][0] == ["default", "int8"]


def test_inspect_lines(ops, options, _comfy):
    extra = importlib.import_module("gguf_pack.nodes_extra")
    assert extra._int8_lines("cpu") == ["off: needs an NVIDIA GPU, not cpu; the model computes as without the option"]
    if torch.cuda.is_available() and ops.int8_kernels.unsupported(torch.device("cuda")) is None:
        layer(ops, options, blocks_weight(ops, "Q8_0"), "cuda", int8=True)(tokens("cuda"))
        assert "Q8_0: on" in extra._int8_lines("cuda")
