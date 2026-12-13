# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Integration tests that need a ComfyUI checkout (CPU is fine):

    COMFYUI_PATH=/path/to/ComfyUI python tests/test_ops.py
"""
import os
import shutil
import sys
import importlib

import pytest
import torch
import gguf

COMFYUI_PATH = os.environ.get("COMFYUI_PATH")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def setup():
    if not COMFYUI_PATH:
        return None, None
    if "gguf_pack" in sys.modules:
        return importlib.import_module("gguf_pack.ops"), importlib.import_module("gguf_pack.dequant")
    sys.argv = [sys.argv[0], "--cpu"]
    sys.path.insert(0, COMFYUI_PATH)
    import comfy.options
    comfy.options.enable_args_parsing()
    # import this repo as a package regardless of folder name
    spec = importlib.util.spec_from_file_location("gguf_pack", os.path.join(REPO, "__init__.py"), submodule_search_locations=[REPO])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["gguf_pack"] = pkg
    spec.loader.exec_module(pkg)
    return importlib.import_module("gguf_pack.ops"), importlib.import_module("gguf_pack.dequant")

def make_q(x, qtype, ops):
    raw = gguf.quants.quantize(x.numpy(), qtype)
    return ops.GGMLTensor(torch.from_numpy(raw), tensor_type=qtype, tensor_shape=torch.Size(x.shape))

def rand_q(shape, qtype, ops, seed=0):
    # random blocks with sane fp16 scales (gguf-py can't quantize K-quants)
    block, nbytes = gguf.GGML_QUANT_SIZES[qtype]
    rows, cols = shape
    g = torch.Generator().manual_seed(seed)
    raw = torch.randint(0, 256, (rows * cols // block, nbytes), dtype=torch.uint8, generator=g)
    scale_offsets = {gguf.GGMLQuantizationType.Q4_K: (0, 2), gguf.GGMLQuantizationType.Q6_K: (nbytes - 2,)}[qtype]
    for off in scale_offsets:
        d = (torch.rand(raw.shape[0], generator=g) * 0.01 + 0.001).to(torch.float16)
        raw[:, off:off + 2] = d.view(torch.uint8).reshape(-1, 2)
    return ops.GGMLTensor(raw.reshape(rows, -1), tensor_type=qtype, tensor_shape=torch.Size(shape))

def test_copy_into_plain_parameter(ops, dq):
    # bare nn.Parameter (e.g. scale_shift_table) receiving a quantized tensor
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(torch.zeros(4, 256))
    x = torch.randn(4, 256)
    q = make_q(x, gguf.GGMLQuantizationType.Q8_0, ops)
    m = M()
    with ops.dequant_on_copy():
        m.load_state_dict({"table": q})
    assert "__torch_function__" not in ops.GGMLTensor.__dict__, "load hook leaked into inference"
    ref = dq.dequantize_tensor(q, dtype=torch.float32)
    assert torch.allclose(m.table.data, ref), "quantized copy_ not dequantized"
    assert (m.table.data - x).abs().max() < 0.05

def test_embedding_row_gather(ops, dq):
    # the row-gather fast path must match the full-table path bit for bit, dtype included
    class FullTable(ops.GGMLOps.Embedding):
        def _can_gather_rows(self):
            return False
    ids = torch.tensor([[0, 5, 999], [17, 17, 3]])
    x = torch.randn(1000, 256)
    for qtype in (gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q6_K):
        q = make_q(x, qtype, ops) if qtype == gguf.GGMLQuantizationType.Q8_0 else rand_q(x.shape, qtype, ops)
        for dequant_dtype in (None, "target", torch.float32):
            fast, full = ops.GGMLOps.Embedding(1000, 256), FullTable(1000, 256)
            for emb in (fast, full):
                emb.load_state_dict({"weight": q})
                emb.dequant_dtype = dequant_dtype
            assert fast._can_gather_rows() and not full._can_gather_rows()
            for out_dtype in (None, torch.float32, torch.bfloat16, torch.float16):
                a, b = fast(ids, out_dtype=out_dtype), full(ids, out_dtype=out_dtype)
                assert a.shape == (2, 3, 256)
                assert a.dtype == b.dtype and torch.equal(a, b), (qtype.name, dequant_dtype, out_dtype)
            a = fast.host_rows(ids, out_dtype=torch.float16)
            assert a.dtype == torch.float16 and torch.equal(a, full(ids, out_dtype=torch.float16))

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU: the path is for a host table with device input")
def test_embedding_host_table(ops, dq):
    # a big plain table left on the host: only the looked-up rows move, same result as the full-table path
    class FullTable(ops.GGMLOps.Embedding):
        def _host_table(self, input):
            return False
    ids = torch.tensor([[0, 5, 70000], [17, 17, 65535]], device="cuda")
    for wdtype in (torch.float16, torch.bfloat16, torch.float32):
        w = torch.randn(70001, 64).to(wdtype)
        fast, full = ops.GGMLOps.Embedding(70001, 64, dtype=wdtype), FullTable(70001, 64, dtype=wdtype)
        for emb in (fast, full):
            emb.load_state_dict({"weight": w})
        assert fast._host_table(ids) and not fast._host_table(ids.cpu())
        for out_dtype in (None, torch.float32, torch.bfloat16, torch.float16):
            a, b = fast(ids, out_dtype=out_dtype), full(ids, out_dtype=out_dtype)
            assert a.device == b.device and a.shape == (2, 3, 64)
            assert a.dtype == b.dtype and torch.equal(a, b), (wdtype, out_dtype)

def test_linear_and_conv_layers(ops, dq):
    for qtype in (gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.Q4_0):
        lin = ops.GGMLOps.Linear(256, 64)
        w = torch.randn(64, 256) * 0.05
        lin.load_state_dict({"weight": make_q(w, qtype, ops), "bias": torch.zeros(64)}, strict=False)
        inp = torch.randn(3, 256)
        out = lin(inp)
        ref = inp @ dq.dequantize_tensor(lin.weight, dtype=torch.float32).T
        assert torch.allclose(out, ref, atol=1e-4)

    conv = ops.GGMLOps.Conv3d(8, 32, kernel_size=(1, 2, 2))
    w = torch.randn(32, 8, 1, 2, 2) * 0.1
    qw = gguf.quants.quantize(w.reshape(-1, 32).numpy(), gguf.GGMLQuantizationType.Q8_0)
    qw = ops.GGMLTensor(torch.from_numpy(qw), tensor_type=gguf.GGMLQuantizationType.Q8_0, tensor_shape=w.shape)
    conv.load_state_dict({"weight": qw, "bias": torch.zeros(32)})
    out = conv(torch.randn(1, 8, 2, 4, 4))
    assert out.shape == (1, 32, 2, 3, 3) and torch.isfinite(out).all()

def test_torch_compile_model(ops, dq):
    # regression: GGMLTensor must stay traceable for TorchCompileModel
    # torch.compile on Windows CPU needs MSVC (cl.exe) which isn't on GitHub runners
    if sys.platform == "win32":
        pytest.skip("torch.compile on Windows CPU requires MSVC (cl.exe); skipped on CI")
    torch._dynamo.reset()
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = ops.GGMLOps.Linear(256, 512)
            self.b = ops.GGMLOps.Linear(512, 256)
        def forward(self, x):
            return self.b(torch.nn.functional.gelu(self.a(x)))
    net = Net()
    for name, (o, i) in (("a", (512, 256)), ("b", (256, 512))):
        getattr(net, name).load_state_dict({"weight": make_q(torch.randn(o, i) * 0.05, gguf.GGMLQuantizationType.Q8_0, ops)}, strict=False)
    x = torch.randn(4, 256)
    ref = net(x)
    out = torch.compile(net)(x)
    assert torch.allclose(out, ref, atol=1e-3)

def test_assigned_bare_parameter(ops, dq):
    # ComfyUI's dynamic VRAM loader uses load_state_dict(assign=True): no copy_, so a quantized bare
    # parameter (Fibo2 perceiver.latent_queries in BF16) arrives as raw blocks and must be fixed after load
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.latent_queries = torch.nn.Parameter(torch.zeros(8, 64, dtype=torch.bfloat16))
            self.proj = ops.GGMLOps.Linear(64, 64, bias=False)
    x = torch.randn(8, 64)
    raw = torch.from_numpy(gguf.quants.quantize(x.numpy(), gguf.GGMLQuantizationType.BF16))
    q = ops.GGMLTensor(raw, tensor_type=gguf.GGMLQuantizationType.BF16, tensor_shape=torch.Size(x.shape))
    w = make_q(torch.randn(64, 64), gguf.GGMLQuantizationType.Q8_0, ops)
    m = M().requires_grad_(False) # as ComfyUI's models are
    m.load_state_dict({"latent_queries": q, "proj.weight": w}, strict=False, assign=True)
    assert m.latent_queries.dtype == torch.uint8 or dq.is_quantized(m.latent_queries)  # the bug: raw bytes
    assert ops.dequantize_bare_tensors(m, torch.bfloat16) == 1
    assert m.latent_queries.shape == (8, 64) and m.latent_queries.dtype == torch.bfloat16
    assert torch.equal(m.latent_queries.data, x.to(torch.bfloat16))
    assert dq.is_quantized(m.proj.weight), "GGML layer weights must stay quantized"

def test_int8_convrot_dequant(ops, dq):
    # Q8_CR (ComfyUI int8_tensorwise + ConvRot): W_rot = W @ H per 256-wide input group, int8 per-row scales
    g = torch.Generator().manual_seed(0)
    out_f, in_f, group = 32, 512, 256
    w = torch.randn(out_f, in_f, generator=g) * 0.05
    h = dq.regular_hadamard(group, "cpu")
    assert torch.allclose(h, h.T) and torch.allclose(h @ h, torch.eye(group), atol=1e-6)
    w_rot = (w.reshape(out_f, -1, group) @ h.T).reshape(out_f, in_f)
    scale = w_rot.abs().amax(dim=1, keepdim=True) / 127.0
    q8 = torch.round(w_rot / scale).clamp(-128, 127).to(torch.int8)
    t = ops.GGMLTensor(q8, tensor_type=dq.INT8_CONVROT, tensor_shape=torch.Size((out_f, in_f)))
    t.comfy_scale, t.convrot_groupsize = scale.reshape(-1), group
    out = dq.dequantize_tensor(t, dtype=torch.float32)
    exact = ((q8.float() * scale).reshape(out_f, -1, group) @ h).reshape(out_f, in_f)
    assert torch.equal(out, exact)
    assert (out - w).abs().max() < scale.max()  # back in the original basis, within one int8 step
    moved = t.to("cpu")
    assert moved.convrot_groupsize == group and torch.equal(moved.comfy_scale, t.comfy_scale)
    assert dq.is_quantized(t)

def test_lowbit_convrot_dequant(ops, dq):
    # Q4_CR: signed int4 [-7, 7], even columns in the low nibble; Q1_CR_XL: little-endian sign bits
    g = torch.Generator().manual_seed(1)
    n, k, group = 8, 256, 256
    h = dq.regular_hadamard(group, "cpu")
    q4 = torch.randint(-7, 8, (n, k), generator=g)
    packed = ((q4[:, 0::2] & 0x0F) | ((q4[:, 1::2] & 0x0F) << 4)).to(torch.uint8).view(torch.int8)
    scale = 2.0 ** torch.randint(-10, -4, (n,), generator=g).float() # powers of two: exact in fp32
    t = ops.GGMLTensor(packed, tensor_type=dq.INT4_CONVROT, tensor_shape=torch.Size((n, k)))
    t.comfy_scale, t.convrot_groupsize, t.comfy_quant_group = scale, group, 0
    assert torch.equal(dq.dequantize_tensor(t, dtype=torch.float32), (q4.float() * scale[:, None]) @ h)
    sign = torch.randint(0, 2, (n, k), generator=g)
    bits = (sign.reshape(n, k // 8, 8).to(torch.uint8) << torch.arange(8, dtype=torch.uint8)).sum(-1).to(torch.uint8).view(torch.int8)
    gscale = 2.0 ** torch.randint(-10, -4, (n, k // 64), generator=g).float()
    t1 = ops.GGMLTensor(bits, tensor_type=dq.INT1_CONVROT, tensor_shape=torch.Size((n, k)))
    t1.comfy_scale, t1.convrot_groupsize, t1.comfy_quant_group = gscale.reshape(-1), group, 64
    ref = ((sign.float() * 2 - 1) * gscale.repeat_interleave(64, dim=1)) @ h
    assert torch.equal(dq.dequantize_tensor(t1, dtype=torch.float32), ref)
    assert t1.to("cpu").comfy_quant_group == 64

def test_convrot_dequant_chunks(ops, dq, monkeypatch):
    # decoding in row chunks (to bound VRAM) must give the one-shot result. The scales are powers of two
    # and H is +-1/16, so every product and sum is exact in fp32 whatever kernel the BLAS library picks
    # for a given row count: this checks the chunking, not the summation order.
    g = torch.Generator().manual_seed(2)
    n, k = 37, 512
    q8 = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=g)
    t = ops.GGMLTensor(q8, tensor_type=dq.INT8_CONVROT, tensor_shape=torch.Size((n, k)))
    scale = 2.0 ** torch.randint(-8, 1, (n,), generator=g).float()
    t.comfy_scale, t.convrot_groupsize, t.comfy_quant_group = scale, 256, 0
    whole = dq.dequantize_tensor(t, dtype=torch.float32)
    h = dq.regular_hadamard(256, "cpu")
    assert torch.equal(whole, ((q8.float() * scale[:, None]).reshape(n, -1, 256) @ h).reshape(n, k))
    monkeypatch.setattr(dq, "CONVROT_CHUNK", 3 * k) # 3 rows per chunk, last chunk partial
    assert torch.equal(dq.dequantize_tensor(t, dtype=torch.float32), whole)
    assert dq.dequantize_tensor(t, dtype=torch.float16).dtype == torch.float16

def test_compile_ggml_tensor_input(ops, dq):
    # compile_dequant on the weights a layer holds (GGMLTensor, not a plain tensor): every type compiles,
    # and the result is the eager one (BF16 failed to compile on the subclass and fell back to eager)
    if os.environ.get("GGUF_TEST_COMPILE", "0") != "1":
        pytest.skip("set GGUF_TEST_COMPILE=1")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Q = gguf.GGMLQuantizationType
    weights = [make_q(torch.randn(16, 256), q, ops).to(device) for q in (Q.BF16, Q.Q8_0)]
    weights += [rand_q((16, 256), q, ops).to(device) for q in (Q.Q4_K, Q.Q6_K)]
    torch._dynamo.reset()
    dq._compile_failed.clear()
    try:
        for t in weights:
            for dt in (torch.float32, torch.float16): # fp32 kernels match bit for bit, fp16 ones within rounding
                dq.set_compile_dequant(False)
                ref = dq.dequantize_tensor(t, dtype=dt, dequant_dtype=dt)
                dq.set_compile_dequant(True)
                dq.dequantize_tensor(t, dtype=dt, dequant_dtype=dt) # first call per device runs eager
                out = dq.dequantize_tensor(t, dtype=dt, dequant_dtype=dt)
                assert out.dtype == ref.dtype and out.shape == (16, 256)
                if dt == torch.float32:
                    assert torch.equal(out, ref), t.tensor_type.name
                else:
                    assert torch.allclose(out.float(), ref.float(), rtol=1e-2, atol=1e-3), t.tensor_type.name
    finally:
        dq.set_compile_dequant(False)
    assert not dq._compile_failed, dq._compile_failed

def test_module_level_cast_dequantizes(ops, dq):
    # Qwen3.5's decode step and untied lm_head logits read weights through comfy.ops.cast_bias_weight /
    # CastBiasWeightContext instead of calling the layer; GGML layers must hand out dequantized weights there
    import comfy.ops
    lin = ops.GGMLOps.Linear(256, 4, bias=False)
    w = torch.randn(4, 256)
    lin.load_state_dict({"weight": make_q(w, gguf.GGMLQuantizationType.Q8_0, ops)}, strict=False)
    x = torch.randn(1, 256)
    weight, bias = comfy.ops.cast_bias_weight(lin, x)
    assert not isinstance(weight, ops.GGMLTensor) and weight.shape == (4, 256) and bias is None
    assert torch.allclose(weight, dq.dequantize_tensor(lin.weight, dtype=torch.float32))
    if hasattr(comfy.ops, "CastBiasWeightContext"):  # newer ComfyUI only
        with comfy.ops.CastBiasWeightContext(lin, x, offloadable=True) as (w2, _):
            assert torch.equal(w2, weight)
    plain = comfy.ops.manual_cast.Linear(256, 4, bias=False)
    plain.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    assert torch.equal(comfy.ops.cast_bias_weight(plain, x)[0], w)  # non-GGML layers go to ComfyUI unchanged

def test_dynamic_layout_matches_regular_path(ops, dq):
    # dynamic_vram: a GGUF weight wrapped in ComfyUI's QuantizedTensor must dequantize to exactly what the
    # regular path gives (kernel's own precision, then the cast to the compute dtype)
    dynamic = importlib.import_module("gguf_pack.dynamic")
    if dynamic.QuantizedTensor is None:
        pytest.skip("comfy_kitchen not installed")
    Q = gguf.GGMLQuantizationType
    for t in (rand_q((64, 256), Q.Q4_K, ops), rand_q((64, 256), Q.Q6_K, ops), make_q(torch.randn(64, 256), Q.Q8_0, ops)):
        q = dynamic.to_quantized(t)
        assert isinstance(q, dynamic.QuantizedTensor) and tuple(q.shape) == (64, 256)
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            assert torch.equal(q.dequantize().to(dt), dq.dequantize_tensor(t, dtype=dt))
    g = torch.Generator().manual_seed(3)
    q8 = torch.randint(-127, 128, (16, 256), dtype=torch.int8, generator=g)
    cr = ops.GGMLTensor(q8, tensor_type=dq.INT8_CONVROT, tensor_shape=torch.Size((16, 256)))
    cr.comfy_scale, cr.convrot_groupsize, cr.comfy_quant_group = 2.0 ** torch.randint(-8, 1, (16,), generator=g).float(), 256, 0
    assert torch.equal(dynamic.to_quantized(cr).dequantize(), dq.dequantize_tensor(cr, dtype=torch.float32))
    f16 = ops.GGMLTensor(torch.randn(4, 4).half(), tensor_type=gguf.GGMLQuantizationType.F16, tensor_shape=torch.Size((4, 4)))
    assert type(dynamic.to_quantized(f16)) is torch.Tensor
    raw = torch.from_numpy(gguf.quants.quantize(torch.randn(4, 8).numpy(), gguf.GGMLQuantizationType.BF16))
    bf = ops.GGMLTensor(raw, tensor_type=gguf.GGMLQuantizationType.BF16, tensor_shape=torch.Size((4, 8)))
    assert torch.equal(dynamic.to_quantized(bf).float(), dq.dequantize_tensor(bf, dtype=torch.float32))

def test_cast_applies_weight_functions(ops, dq):
    # ComfyUI's weight/bias functions (ModelPatcher.add_weight_wrapper, LowVramPatch) on a GGML layer, quantized or
    # not: applied after the cast as ComfyUI's own cast_bias_weight does, without touching the stored weight
    import comfy.ops
    F32 = gguf.GGMLQuantizationType.F32
    x = torch.randn(2, 256)
    w, b = torch.randn(4, 256), torch.randn(4)
    plain = ops.GGMLOps.Linear(256, 4, bias=True)
    plain.load_state_dict({"weight": ops.GGMLTensor(w.clone(), tensor_type=F32, tensor_shape=w.shape),
                           "bias": ops.GGMLTensor(b.clone(), tensor_type=F32, tensor_shape=b.shape)}, strict=False)
    quant = ops.GGMLOps.Linear(256, 4, bias=True)
    quant.load_state_dict({"weight": make_q(w, gguf.GGMLQuantizationType.Q8_0, ops),
                           "bias": ops.GGMLTensor(b.clone(), tensor_type=F32, tensor_shape=b.shape)}, strict=False)
    for lin in (plain, quant):
        base_w, base_b = comfy.ops.cast_bias_weight(lin, x)
        lin.weight_function = [lambda t: t.mul_(0)]  # in place, as a LoRA patch may be
        lin.bias_function = [lambda t: t + 1]
        try:
            weight, bias = comfy.ops.cast_bias_weight(lin, x)
            assert torch.equal(weight, torch.zeros_like(base_w)) and torch.equal(bias, base_b + 1)
            assert torch.allclose(lin(x), (base_b + 1).expand(2, 4))
        finally:
            lin.weight_function, lin.bias_function = [], []
        assert torch.equal(comfy.ops.cast_bias_weight(lin, x)[0], base_w)  # the stored weight is unchanged

def test_missing_linear_weight_placeholder(ops, dq):
    lin = ops.GGMLOps.Linear(8, 4, bias=False)
    missing = []
    lin._load_from_state_dict({}, "", {}, False, missing, [], [])
    assert tuple(lin.weight.shape) == (4, 8) and missing == ["weight"]  # nn.Linear's [out, in]

if __name__ == "__main__":
    ops, dq = setup()
    if ops is None:
        print("COMFYUI_PATH not set, skipping")
        sys.exit(0)
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(ops, dq)
            print(f"ok  {name}")
