# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Offloaded weights brought to the GPU ahead of their layer (gguf_next/classic/prefetch.py), what the sampler wrapper
does afterwards, and running out of memory in a kernel (dispatch.retry_oom).

    COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/test_prefetch.py
"""
import copy
import importlib
import types

import pytest
import torch

from test_int8 import COLS, blocks_weight, layer, lora_patch, options, tokens  # noqa: F401 - options is a fixture

OOM = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


@pytest.fixture
def prefetch(_comfy):
    return importlib.import_module("gguf_pack.gguf_next.classic.prefetch")


@pytest.fixture
def dispatch(_comfy):
    return importlib.import_module("gguf_pack.gguf_next.kernels.dispatch")


@pytest.fixture
def cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    return torch.device("cuda", torch.cuda.current_device())


def test_every_layer_gets_its_own_bytes(prefetch, cuda):
    """Weights of different sizes in a fixed order, then in another one: right data every time, two buffers."""
    data = [torch.randint(0, 256, (64 + 8 * i, 5000), dtype=torch.uint8) for i in range(9)]

    class Layer:
        def __init__(self, data):
            self.data = data
    layers = [Layer(d) for d in data]
    ring = prefetch.WeightRing(cuda, max(d.numel() for d in data))
    for order in (range(9), range(9), range(9), reversed(range(9)), (3, 3, 0, 3, 8, 8, 1)):
        for i in order:
            got = ring.take(layers[i], lambda m: m.data)
            assert got.device == cuda and got.shape == data[i].shape
            assert torch.equal(got.cpu(), data[i])
            got.zero_()  # a layer may write to its copy
        assert len(ring.buffers) == 2 and not ring.off
    # the second round knows the order, except for the step from the last layer to the first, seen once by then
    assert ring.misses >= 9 and ring.hits >= 17
    ring.release()
    assert not ring.buffers and ring.thread is None
    assert torch.equal(ring.take(layers[4], lambda m: m.data).cpu(), data[4])  # starts anew
    ring.release()


def test_what_the_ring_leaves_to_the_caller(prefetch, cuda, monkeypatch, caplog):
    ring = prefetch.WeightRing(cuda, 100)
    assert ring.take(object(), lambda m: None) is None  # not offloaded
    assert ring.take(object(), lambda m: torch.zeros(101, dtype=torch.uint8)) is None  # larger than the buffers
    assert not ring.buffers

    twin = copy.deepcopy(ring)
    assert twin is not ring and twin.size == 100 and twin.device == cuda

    def fails(*args):
        raise OOM("out of memory")
    monkeypatch.setattr(prefetch, "_Buffer", fails)
    with caplog.at_level("INFO"):
        for _ in range(2):
            assert ring.take(object(), lambda m: torch.zeros(10, dtype=torch.uint8)) is None
    assert ring.off and len([r for r in caplog.records if "without read-ahead" in r.getMessage()]) == 1


@pytest.mark.parametrize("compute", [False, "auto"])
def test_offloaded_layers_compute_the_same(ops, options, prefetch, cuda, compute):  # noqa: F811
    names = ("Q4_K", "Q8_0", "BF16", "Q6_K", "IQ4_NL")
    weights = [blocks_weight(ops, n) if n != "BF16" else ops.GGMLTensor(
        torch.randn(128, COLS).to(torch.bfloat16).view(torch.uint8), tensor_type=ops.qtypes.member("BF16"),
        tensor_shape=torch.Size((128, COLS))) for n in names]
    x = tokens(cuda)
    want = [layer(ops, options, w, cuda, int8=compute)(x) for w in weights]
    nets = [layer(ops, options, w, "cpu", int8=compute) for w in weights]
    ring = prefetch.WeightRing(cuda, max(torch.Tensor(w.data).numel() for w in weights))
    for lin in nets:
        lin.__dict__["_gguf_slot"].ring = ring
    for _ in range(3):
        for lin, ref in zip(nets, want):
            assert torch.equal(lin(x), ref) and lin.weight.device.type == "cpu"
    assert ring.hits >= 9 and not ring.off
    nets[0].weight.patches = [([lora_patch(128, COLS)], "k")]  # a LoRA stays with its weight
    assert not torch.equal(nets[0](x), want[0]) and torch.equal(nets[1](x), want[1])
    ring.release()


def test_which_models_read_ahead(_comfy, ops, options, monkeypatch):  # noqa: F811
    import comfy.model_management
    nodes = importlib.import_module("gguf_pack.nodes")
    monkeypatch.setattr(comfy.model_management, "NUM_STREAMS", 2, raising=False)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    net = torch.nn.Sequential(layer(ops, options, blocks_weight(ops, "Q8_0"), "cpu"))

    def ring(device="cuda:0", patches=(), read_ahead=True, **opts):
        p = types.SimpleNamespace(gguf_options=options.Options(**opts), load_device=torch.device(device), model=net,
                                  patches=patches, read_ahead=read_ahead)
        return nodes.GGUFModelPatcher._weight_ring(p)
    assert ring().size == torch.Tensor(net[0].weight.data).numel()
    assert ring(patches={"a": 1}, int8="auto") is not None and ring(patches={"a": 1}) is None
    assert ring(device="cpu") is None and ring(read_ahead=False) is None and ring(legacy=True) is None
    monkeypatch.setattr(comfy.model_management, "NUM_STREAMS", 0, raising=False)  # --disable-async-offload
    assert ring() is None


def test_after_sampling(_comfy, options, caplog):  # noqa: F811
    after = importlib.import_module("gguf_pack.gguf_next.classic.after_sampling")
    released = []
    model = torch.nn.Module()
    slot = options.attach(model, (), options.Options(int8="auto"))
    slot.ring = types.SimpleNamespace(release=lambda: released.append(1))
    model.__dict__["_gguf_int8"] = types.SimpleNamespace(error=0.01)

    class Executor:
        class_obj = types.SimpleNamespace(model_patcher=types.SimpleNamespace(model=model, gguf_options=slot.options))

        def __init__(self, f):
            self.f = f

        def __call__(self, *args):
            return self.f(*args)
    with pytest.raises(KeyError):  # an interrupted generation gives the VRAM back too
        after.wrapper(Executor(lambda: {}["x"]))
    assert len(released) == 1
    with caplog.at_level("INFO"):
        assert after.wrapper(Executor(lambda a: a + 1), 1) == 2 and after.wrapper(Executor(lambda a: a), 5) == 5
    assert len(released) == 3 and len([r for r in caplog.records if "1 of 1 layers in INT8" in r.getMessage()]) == 1
    Executor.class_obj = types.SimpleNamespace()  # some other guider
    assert after.wrapper(Executor(lambda: 3)) == 3


# ------------------------------------------------------------------------------------------------- out of memory
def test_running_out_of_memory_is_no_verdict_on_a_kernel(dispatch, caplog):
    answers = [OOM("CUDA out of memory"), None]

    def probe(device):
        a = answers.pop(0)
        if a is not None:
            raise a
    gate = dispatch.Gate("test", probe)
    with caplog.at_level("WARNING"):
        assert not gate.allowed("cpu") and gate.state() == {} and gate.allowed("cpu")
    assert not caplog.records
    assert dispatch.is_oom(RuntimeError("CUDA error: out of memory")) and not dispatch.is_oom(RuntimeError("launch"))


def test_retry_after_out_of_memory(dispatch, monkeypatch):
    emptied = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))

    def failing(n, error):
        calls = []

        def f():
            calls.append(1)
            if len(calls) <= n:
                raise error
            return len(calls)
        return f
    cuda = torch.device("cuda")
    assert dispatch.retry_oom(failing(1, OOM("x")), cuda) == 2 and len(emptied) == 1
    for n, error, device in ((2, OOM("x"), cuda), (1, ValueError("x"), cuda), (1, OOM("x"), torch.device("cpu"))):
        with pytest.raises(type(error)):
            dispatch.retry_oom(failing(n, error), device)


def test_dequantization_keeps_its_kernel(ops, dq, cuda, monkeypatch):
    """0.2 turned a type's compiled kernel off for the session when one call ran out of memory, and then ran the eager
    one, which needs more."""
    w = blocks_weight(ops, "Q4_K").to(cuda)
    ref = torch.Tensor(dq.dequantize_tensor(w, dtype=torch.bfloat16, compile=False))

    def fails(*args, **kwargs):
        raise OOM("CUDA out of memory")
    before = dq.exact_tier.GATE.state()
    with monkeypatch.context() as m:
        m.setattr(dq.exact_tier, "block_fn", lambda *args: fails)
        with pytest.raises(OOM):
            dq.dequantize_tensor(w, dtype=torch.bfloat16, compile=False)
    assert dq.exact_tier.GATE.state() == before
    assert torch.equal(torch.Tensor(dq.dequantize_tensor(w, dtype=torch.bfloat16, compile=False)), ref)


def test_a_lora_without_room_goes_in_pieces(_comfy, ops, cuda, monkeypatch):
    """ComfyUI's code, and 0.2's, left a layer without its LoRA when the product of the factors didn't fit in VRAM."""
    lora = importlib.import_module("gguf_pack.gguf_next.kernels.lora")
    if not lora._fusable(torch.zeros(4, 4, device=cuda, dtype=torch.bfloat16), torch.float32):
        pytest.skip("needs the fused LoRA tail")
    base = torch.randn(100, 256).to(cuda, torch.bfloat16)
    patch = [lora_patch(100, 256)]
    want = lora.calculate_weight(patch, base.clone(), "k")
    real = torch.mm

    def small_only(a, b):
        if a.shape[0] == 100:
            raise OOM("CUDA out of memory")
        return real(a, b)
    monkeypatch.setattr(torch, "mm", small_only)
    got = lora.calculate_weight(patch, base.clone(), "k")
    assert not torch.equal(got, base) and float((got - want).abs().max()) <= 0.01 * float(want.abs().max())
