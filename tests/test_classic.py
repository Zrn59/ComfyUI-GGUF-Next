# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
The classic backend's M5 changes (PLAN.md M5), with a ComfyUI checkout (CPU is enough; the GPU moves run with CUDA):
RAM mechanics (gguf_next/classic/offload.py), model saving and merging, the unallocated embedding table, the
cast_bias_weight wrapper, the duplicate-install check and the no-pin rule.

    COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/test_classic.py
"""
import importlib
import inspect
import warnings

import gguf
import numpy as np
import pytest
import torch

from test_ops import make_q, rand_q

Q4_K, Q8_0 = gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q8_0
CUDA = torch.cuda.is_available()


@pytest.fixture
def nodes(_comfy):
    return importlib.import_module("gguf_pack.nodes")


@pytest.fixture
def offload(_comfy):
    return importlib.import_module("gguf_pack.gguf_next.classic.offload")


def _mapped(ops, offload, tmp_path, q, name="w.bin"):
    """q's bytes as a GGMLTensor viewing a read-only file mapping, registered as the loader registers it."""
    path = tmp_path / name
    path.write_bytes(torch.Tensor(q).contiguous().numpy().tobytes())
    mm = np.memmap(path, dtype=np.uint8, mode="r", shape=tuple(torch.Tensor(q).shape))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = torch.from_numpy(mm)
    offload.register_mapping(mm)
    return ops.GGMLTensor(t, tensor_type=q.tensor_type, tensor_shape=q.tensor_shape)


class _Net(torch.nn.Module):
    def __init__(self, ops, seed=0):
        super().__init__()
        L = ops.GGMLOps
        self.lin1 = L.Linear(256, 64)
        self.lin2 = L.Linear(64, 32, bias=False)
        self.load_state_dict({"lin1.weight": rand_q((64, 256), Q4_K, ops, seed=seed),
                              "lin1.bias": torch.randn(64, generator=torch.Generator().manual_seed(seed)),
                              "lin2.weight": make_q(torch.randn(32, 64, generator=torch.Generator().manual_seed(seed + 1)), Q8_0, ops)},
                             strict=False)

    def forward(self, x):
        return self.lin2(torch.nn.functional.gelu(self.lin1(x)))


def _plain(t):
    return t.as_subclass(torch.Tensor) if isinstance(t, torch.Tensor) else t


# ------------------------------------------------------------------------------------------------- RAM mechanics
def test_trim_heap_is_harmless(offload):
    offload.trim_heap()
    offload.trim_heap()


def test_release_to_ram_copies_on_the_host(ops, offload):
    lin = ops.GGMLOps.Linear(256, 64)
    q = rand_q((64, 256), Q4_K, ops)
    lin.load_state_dict({"weight": q}, strict=False)
    p, before = lin.weight, lin.weight.data_ptr()
    offload.release_to_ram(lin, "cpu", "cpu")  # 0.1.3's round trip was a no-op here
    assert lin.weight.data_ptr() == before
    offload.release_to_ram(lin, torch.device("cuda", 0), torch.device("cpu"))  # no GPU involved
    assert lin.weight is p and lin.weight.data_ptr() != before
    assert lin.weight.tensor_type == Q4_K and lin.weight.shape == (64, 256)
    assert torch.equal(_plain(lin.weight), _plain(q))


def test_file_backing_records_only_file_views(ops, offload, tmp_path):
    lin = ops.GGMLOps.Linear(256, 64)
    w = _mapped(ops, offload, tmp_path, rand_q((64, 256), Q4_K, ops))
    lin.load_state_dict({"weight": w, "bias": ops.GGMLTensor(torch.zeros(64), tensor_type=gguf.GGMLQuantizationType.F32,
                                                              tensor_shape=torch.Size((64,)))}, strict=False)
    fb = offload.FileBacking(lin)
    assert list(fb.aliases) == ["weight"]
    assert fb.aliases["weight"].data_ptr() == w.data_ptr()
    assert fb.repoint_all(lin) == 0  # on the CPU: nothing to re-point


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_restore_on_unload_repoints_to_the_file(ops, offload, tmp_path):
    lin = ops.GGMLOps.Linear(256, 64)
    w = _mapped(ops, offload, tmp_path, rand_q((64, 256), Q4_K, ops))
    lin.load_state_dict({"weight": w}, strict=False)
    fb = offload.FileBacking(lin)
    ptr = w.data_ptr()
    lin.to("cuda")
    assert lin.weight.device.type == "cuda"
    assert fb.repoint_all(lin, skip={"weight"}) == 0  # ComfyUI restores backed-up keys itself
    assert fb.repoint_all(lin) == 1
    assert lin.weight.device.type == "cpu" and lin.weight.data_ptr() == ptr and lin.weight.tensor_type == Q4_K
    # partially_unload moves modules one at a time: their own .to(cpu) re-points first
    lin.to("cuda")
    with fb.on_module_moves(lin, set):
        assert "to" in lin.__dict__
        lin.to("cuda")  # not to the CPU: a plain move
        assert lin.weight.device.type == "cuda"
        lin.to(torch.device("cpu"))
    assert "to" not in lin.__dict__
    assert lin.weight.data_ptr() == ptr


def test_readahead_follows_the_call_order(ops, offload, monkeypatch, tmp_path):
    submitted = []
    monkeypatch.setattr(offload, "_submit", lambda addr, length: submitted.append((addr, length)))
    layers = [ops.GGMLOps.Linear(256, 64) for _ in range(4)]
    for i, lin in enumerate(layers):
        lin.load_state_dict({"weight": _mapped(ops, offload, tmp_path, rand_q((64, 256), Q4_K, ops, seed=i), f"w{i}.bin")},
                            strict=False)
    anon = ops.GGMLOps.Linear(256, 64)  # in RAM, not in a file: nothing to read ahead
    anon.load_state_dict({"weight": rand_q((64, 256), Q4_K, ops, seed=9)}, strict=False)
    assert offload._cpu_ranges(anon) == [] and len(offload._cpu_ranges(layers[0])) == 1
    ra = offload.Readahead(budget=10 << 20)
    idx = [ra.add(m) for m in layers]
    order = [idx[2], idx[0], idx[3], idx[1]]  # not the module order
    for i in order:  # first pass: nothing known yet
        ra.touch(i)
    assert submitted == []
    ra.touch(order[0])  # second pass: everything after it, in the learned order
    starts = [a for a, _ in submitted]
    expect = [layers[i].weight.data_ptr() - layers[i].weight.data_ptr() % offload._PAGE for i in order[1:]]
    assert starts == expect
    submitted.clear()
    ra.touch(order[1])  # the rest is advised already; the window has room for the next step's first layer
    first = layers[order[0]].weight.data_ptr()
    assert [a for a, _ in submitted] == [first - first % offload._PAGE]


def test_attach_readahead_only_when_enabled(ops, offload, monkeypatch):
    monkeypatch.setattr(offload, "_madvise_fn", lambda: (lambda *a: 0))
    net = _Net(ops)
    assert offload.attach_readahead(net, ops.GGMLLayer, enabled=True) == 2
    assert all("_gguf_readahead" in m.__dict__ for m in (net.lin1, net.lin2))
    assert offload.attach_readahead(net, ops.GGMLLayer, enabled=False) == 0
    assert not any("_gguf_readahead" in m.__dict__ for m in (net.lin1, net.lin2))


def test_layer_call_touches_readahead(ops):
    lin = ops.GGMLOps.Linear(256, 64)
    lin.load_state_dict({"weight": rand_q((64, 256), Q4_K, ops)}, strict=False)
    seen = []

    class Probe:
        def touch(self, i):
            seen.append(i)
    lin._gguf_readahead = (Probe(), 7)
    lin.cast_bias_weight(torch.randn(2, 256))
    assert seen == [7]


# ------------------------------------------------------------------------------------------------- patcher API
def test_patch_weight_to_device_takes_comfyuis_parameters(nodes):
    import comfy.model_patcher
    ours = inspect.signature(nodes.GGUFModelPatcher.patch_weight_to_device).parameters
    theirs = inspect.signature(comfy.model_patcher.ModelPatcher.patch_weight_to_device).parameters
    assert list(theirs) == list(ours)[:len(theirs)]


def _patcher(nodes, net):
    return nodes.GGUFModelPatcher(net, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))


def test_model_save(nodes, ops, dq, tmp_path):
    from safetensors.torch import load_file, save_file
    net = _Net(ops)
    p = _patcher(nodes, net)
    diff = torch.randn(64, 256, generator=torch.Generator().manual_seed(5)) * 0.01
    p.add_patches({"lin1.weight": (diff,)}, 0.5)
    sd = p.model_state_dict_for_saving(net, "")
    assert sorted(sd) == ["lin1.bias", "lin1.weight", "lin2.weight"]
    path = str(tmp_path / "saved.safetensors")
    save_file(sd, path)
    got = load_file(path)
    w1 = dq.dequantize_tensor(net.lin1.weight, torch.float32)
    w1 = torch.Tensor(w1) + 0.5 * diff  # the patch applied after dequantization, in float32 (a plain net's dtype)
    assert got["lin1.weight"].dtype == torch.float32 and torch.equal(got["lin1.weight"], w1)
    assert torch.equal(got["lin2.weight"], torch.Tensor(dq.dequantize_tensor(net.lin2.weight, torch.float32)))
    assert torch.equal(got["lin1.bias"], _plain(net.lin1.bias))


def test_reserve_key_stays_out_of_the_patcher_state_dict(nodes, ops):
    net = _Net(ops)
    net.lin1.largest_layer = True
    assert "lin1.temp.weight" in net.state_dict()  # the VRAM estimate's entry
    p = _patcher(nodes, net)
    assert "lin1.temp.weight" not in p.model_state_dict()
    assert sorted(p.get_key_patches()) == ["lin1.bias", "lin1.weight", "lin2.weight"]  # 0.1.3: AttributeError
    assert "lin1.temp.weight" not in p.model_state_dict_for_saving(net, "")


def test_model_merge_of_two_gguf_models(nodes, ops, dq):
    net_a, net_b = _Net(ops, seed=0), _Net(ops, seed=10)
    ratio = 0.3
    merged = _patcher(nodes, net_a).clone()
    kp = _patcher(nodes, net_b).get_key_patches("")  # what ModelMergeSimple does
    for k in kp:
        merged.add_patches({k: kp[k]}, 1.0 - ratio, ratio)
    x = torch.randn(3, 256, generator=torch.Generator().manual_seed(1))
    merged.patch_model(device_to=torch.device("cpu"))
    try:
        with torch.no_grad():
            y = net_a(x)  # 0.1.3: RuntimeError (raw blocks merged as values)
    finally:
        merged.unpatch_model(device_to=torch.device("cpu"))

    def mix(a, b):  # comfy.lora.calculate_weight's order: weight *= strength_model, weight += strength * diff
        w = torch.Tensor(dq.dequantize_tensor(a, torch.float32)).clone()
        w *= ratio
        w += (1.0 - ratio) * torch.Tensor(dq.dequantize_tensor(b, torch.float32))
        return w
    with torch.no_grad():
        h = torch.nn.functional.linear(x, mix(net_a.lin1.weight, net_b.lin1.weight), mix(net_a.lin1.bias, net_b.lin1.bias))
        ref = torch.nn.functional.linear(torch.nn.functional.gelu(h), mix(net_a.lin2.weight, net_b.lin2.weight))
    assert torch.equal(y, ref)


def test_merge_convert_dequantizes_after_comfyuis_cast(nodes, ops, dq):
    q = rand_q((64, 256), Q4_K, ops)
    conv = nodes.DequantizeOnConvert(q, lambda a, **kwargs: a)
    want = torch.Tensor(dq.dequantize_tensor(q, torch.float32))
    assert torch.equal(conv(q), want)  # the raw tensor itself
    for dtype in (torch.float32, torch.float16, torch.bfloat16):  # after the cast to the intermediate dtype
        cast = q.to(dtype=dtype, copy=True)
        got = conv(cast, inplace=True)
        assert got.dtype == dtype
        assert torch.equal(got, torch.Tensor(dq.dequantize_tensor(q, dtype)))


def test_gguf_weights_are_never_pinned(nodes, ops, monkeypatch):
    import comfy.model_management
    calls = []
    monkeypatch.setattr(comfy.model_management, "pin_memory", lambda t: calls.append(t) or False)
    net = _Net(ops)
    p = _patcher(nodes, net)
    p.mmap_released = True
    p.pin_weight_to_device("lin1.weight")
    assert calls == []
    p.pin_weight_to_device("lin1.bias")  # a plain tensor: ComfyUI decides, as before
    assert len(calls) == 1


# ------------------------------------------------------------------------------------------------- ops
def test_large_embedding_table_is_not_allocated_before_load(ops):
    E = ops.GGMLOps.Embedding
    emb = E(70000, 64, dtype=torch.float16)
    assert ops.is_unallocated(emb.weight) and emb.weight.shape == (70000, 64) and emb.weight.dtype == torch.float16
    assert emb.weight.untyped_storage().nbytes() <= 8 and emb.bias is None
    q = make_q(torch.randn(70000, 64), Q8_0, ops)
    emb.load_state_dict({"weight": q})
    assert emb.weight is q
    missing = E(70000, 64)  # not in the file: allocated at load, uninitialized, as 0.1.3 did when building it
    missing.load_state_dict({}, strict=False)
    assert not ops.is_unallocated(missing.weight) and missing.weight.untyped_storage().nbytes() == 70000 * 64 * 4
    small = E(1000, 64)  # below the threshold: loaded into the allocated table, as before
    assert not ops.is_unallocated(small.weight)


def test_cast_wrapper_passes_the_call_on_as_made(ops, monkeypatch):
    seen = []
    monkeypatch.setattr(ops, "_COMFY_CAST_BIAS_WEIGHT", lambda *a, **k: seen.append((a, k)) or (None, None))
    m, x = torch.nn.Linear(4, 4), torch.randn(2, 4)
    ops.ggml_aware_cast_bias_weight(m, x, None, None)  # what ComfyUI before v0.3.68 accepts
    ops.ggml_aware_cast_bias_weight(m, x, offloadable=True, compute_dtype=torch.float16, want_requant=False)
    assert seen[0] == ((m, x, None, None), {})
    assert seen[1] == ((m, x), {"offloadable": True, "compute_dtype": torch.float16, "want_requant": False})
    lin = ops.GGMLOps.Linear(256, 64)
    lin.load_state_dict({"weight": rand_q((64, 256), Q4_K, ops)}, strict=False)
    assert len(ops.ggml_aware_cast_bias_weight(lin, torch.randn(2, 256), None, None, None, True)) == 3
    assert len(ops.ggml_aware_cast_bias_weight(lin, torch.randn(2, 256))) == 2


def test_duplicate_install_check_needs_a_registration(nodes):
    hit = nodes._REGISTERS_GGUF_NODES.search
    assert hit('NODE_CLASS_MAPPINGS = {\n    "UnetLoaderGGUF": UnetLoaderGGUF,')  # city96 and forks
    assert hit("{'UnetLoaderGGUF' : X}")
    assert not hit('original_loader = NODE_CLASS_MAPPINGS["UnetLoaderGGUF"]()')  # comfyui-multigpu
    assert not hit('"UnetLoaderGGUFMultiGPU": UnetLoaderGGUFMultiGPU,')
    assert not hit("class UnetLoaderGGUF:\n")



def test_readahead_advises_in_pieces(offload):
    """The kernel reads at most one read-ahead window per MADV_WILLNEED call (4 MiB on btrfs): one call over a whole
    tensor brought only its first 4 MiB into the page cache, so every range goes in 2 MiB pieces."""
    calls = []
    offload._advise(lambda addr, length, advice: calls.append((addr, length, advice)), 4096, (5 << 20) + 100)
    assert [(a - 4096, n) for a, n, _ in calls] == [(0, 2 << 20), (2 << 20, 2 << 20), (4 << 20, (1 << 20) + 100)]
    assert {adv for _, _, adv in calls} == {offload._MADV_WILLNEED}
