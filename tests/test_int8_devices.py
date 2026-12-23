# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
INT8 compute away from an NVIDIA GPU with Triton: the Metal kernels of gguf_next/kernels/metal_int8.py (their source
compiled as C++ here, on the GPU of a Mac), machines without Triton, AMD GPUs (which path they take, and the Triton
kernels compiled for their chips), and the speed check the default goes by.

    COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/test_int8_devices.py
"""
import importlib
import sys
import types

import pytest
import torch
from torch.overrides import TorchFunctionMode

import msl_on_cpu
from test_int8 import COLS, ROWS, blocks_weight, gpu, int8, layer, options, rel, tokens  # noqa: F401 - fixtures


@pytest.fixture
def metal(_comfy, tmp_path, monkeypatch):
    """The Metal kernels as C++ on CPU tensors, and an exact product: torch's CPU _int_mm saturates without VNNI."""
    if msl_on_cpu.compiler() is None or sys.platform == "win32":
        pytest.skip("needs a C++ compiler")
    m = importlib.import_module("gguf_pack.gguf_next.kernels.metal_int8")
    monkeypatch.setattr(m, "_lib", [msl_on_cpu.Library(m.SOURCE, tmp_path)])
    monkeypatch.setattr(torch, "_int_mm", lambda a, b: a.int() @ b.int())
    return m


# ----------------------------------------------------------------------------------------------------------- Metal
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_metal_codes_and_scales(metal, int8, dq, dtype):  # noqa: F811
    """Both kernels against the same steps in plain torch; the transposed layout of a weight."""
    x = (torch.randn(7, 768, generator=torch.Generator().manual_seed(3)) * 0.3).to(dtype)
    x[2] = 0
    h = dq.regular_hadamard(256, torch.device("cpu"))
    scale = metal.token_scales(x)
    want = int8.row_scales(x)
    assert torch.allclose(scale, want, rtol=1e-5) and scale[2] == 1
    codes = metal.codes(x, 1 / scale)
    off = (codes.float() - (torch.matmul(x.float().reshape(-1, 256), h).reshape(x.shape) / want[:, None]).round().clamp(-127, 127)).abs()
    assert off.max() <= 1 and (off > 0).float().mean() < 0.01 and codes.abs().amax(1).tolist().count(127) == 6
    turned = metal.codes(x, 1 / scale, transposed=True)
    assert turned.is_contiguous() and torch.equal(turned, codes.t())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_metal_linear(metal, int8, dq, dtype, monkeypatch):  # noqa: F811
    monkeypatch.setattr(metal, "CHUNK", 64 * 96)  # several pieces, a ragged last one
    g = torch.Generator().manual_seed(4)
    w, x, bias = torch.randn(96, 512, generator=g).half() * 0.02, torch.randn(2, 75, 512, generator=g).to(dtype), torch.randn(96)
    scale = int8.row_scales(w)
    weight = metal.codes(w, 1 / scale, transposed=True)
    for b in (None, bias.to(dtype)):
        out = metal.linear(x, weight, scale, b)
        assert out.dtype == dtype and out.shape == (2, 75, 96)
        assert rel(out, torch.nn.functional.linear(x.float(), w.float(), None if b is None else b.float())) < 0.02
    everything = metal.linear(x, weight, scale, None)
    assert torch.equal(everything[1, 20:30], metal.linear(x[1, 20:30], weight, scale, None))  # tokens don't mix


def test_metal_rounds_to_bf16_as_torch_does(metal):
    acc = torch.randint(-10**8, 10**8, (1, 4096), dtype=torch.int32, generator=torch.Generator().manual_seed(5))
    sw = torch.rand(4096, generator=torch.Generator().manual_seed(6)) * 1e-6
    for dtype in (torch.bfloat16, torch.float16):
        out = torch.empty(1, 4096, dtype=dtype)
        metal._library().gguf_scaled(out.view(torch.int16), acc, torch.ones(1), sw, torch.zeros(4096),
                                     metal._ints("cpu", int(dtype == torch.bfloat16), 4096), threads=[4096])
        assert torch.equal(out, (acc.float() * sw).to(dtype))


def test_metal_dequantization_source(ops, dq, tmp_path):
    """metal.py's own source, as C++: every type is the eager kernel bit for bit, special values included."""
    if msl_on_cpu.compiler() is None or sys.platform == "win32":
        pytest.skip("needs a C++ compiler")
    m = importlib.import_module("gguf_pack.gguf_next.kernels.metal")
    try:
        lib = msl_on_cpu.Library(m.SOURCE, tmp_path)
    except Exception as e:
        pytest.skip(f"this compiler has no half precision type: {e}")
    for name in m.TYPES:
        qtype = ops.qtypes.member(name)
        block_size, type_size = ops.qtypes.GGML_QUANT_SIZES[qtype]
        for kind in ("sane", "random", "special"):
            blocks = m.probe_blocks(name, type_size, kind, 40)
            want = dq.dequantize_functions[qtype](blocks, block_size, type_size, None)
            for out, dtype in m.OUTPUTS.items():
                got = torch.empty(want.shape, dtype=dtype)
                getattr(lib, f"gguf_{name.lower()}_{out}")(got.view(torch.int16), blocks, threads=[got.numel()])
                same = (got.view(torch.int16) == want.to(dtype).view(torch.int16)) | (got.isnan() & want.isnan())
                assert same.all(), (name, kind, out)


def test_when_a_mac_can(_comfy, monkeypatch, int8):  # noqa: F811
    m = int8.metal_int8
    monkeypatch.setattr(torch.mps, "compile_shader", lambda source: None, raising=False)
    monkeypatch.setattr(torch._C, "_dispatch_has_kernel_for_dispatch_key", lambda op, key: False)
    assert "torch 2.16" in int8.unsupported(torch.device("mps"))
    monkeypatch.setattr(torch._C, "_dispatch_has_kernel_for_dispatch_key", lambda op, key: (op, key) == ("aten::_int_mm", "MPS"))
    assert int8.unsupported(torch.device("mps")) is None
    monkeypatch.delattr(torch.mps, "compile_shader")
    assert "compile_shader" in m.unsupported()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a Mac")
@pytest.mark.parametrize("name", ["Q4_K", "Q8_0", "IQ4_NL"])
def test_layer_on_a_mac(ops, options, int8, dq, name):  # noqa: F811
    device = torch.device("mps")
    if int8.unsupported(device):
        pytest.skip(int8.unsupported(device))
    w = blocks_weight(ops, name)
    dense = torch.Tensor(dq.dequantize_tensor(w, dtype=torch.float32))
    bias = torch.arange(ROWS) * 0.01
    found = []
    for dtype in (torch.float16, torch.bfloat16):
        x = tokens(device, dtype=dtype)
        exact = torch.nn.functional.linear(x.cpu().float(), dense, bias)  # not the Mac's own float math
        in_float = rel(layer(ops, options, w, device)(x).cpu(), exact)
        lin = layer(ops, options, w, device, int8=True)
        found.append((str(dtype), rel(lin(x).cpu(), exact), in_float, lin.__dict__["_gguf_int8"].error))
    assert all(f[1] < 0.02 for f in found), found  # dtype, INT8, the Mac's float math, the layer's own check


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a Mac")
def test_gain_on_a_mac(ops, int8):  # noqa: F811
    device = torch.device("mps")
    if int8.unsupported(device):
        pytest.skip(int8.unsupported(device))
    check = int8.Gain(*ops._int8_probe_tools)
    check.enough(device, "dense", "Q4_K")
    gain = check.state()[("mps", "dense")]
    print(f"INT8 is {gain:.2f} times as fast as float on this Mac")
    assert gain > 0


# --------------------------------------------------------------------------------------------------- without Triton
def test_without_triton(ops, options, int8, gpu, monkeypatch):  # noqa: F811
    """As on most Windows machines: the weight through fp16 and comfy_kitchen's quantizer."""
    monkeypatch.setattr(int8, "HAS_TRITON", False)
    monkeypatch.setattr(ops, "INT8_GATE", int8.make_gate(*ops._int8_probe_tools))
    monkeypatch.setattr(int8, "_build", lambda: pytest.fail("Triton"))
    for name in ("Q4_K", "IQ4_NL"):
        w, x = blocks_weight(ops, name), tokens(gpu)
        ref = layer(ops, options, w, gpu)(x)
        lin = layer(ops, options, w, gpu, int8=True)
        out = lin(x)
        assert not torch.equal(out, ref) and rel(out, ref) < 0.03 and lin.__dict__["_gguf_int8"].error < 0.03
    assert {k[1]: ok for k, ok in ops.INT8_GATE.state().items()} == {"kitchen": True}


def test_gain_without_triton(ops, int8, gpu, monkeypatch):  # noqa: F811
    """The speed check itself must not need Triton: INT8_CR files stayed in float on Windows because it did."""
    monkeypatch.setattr(int8, "HAS_TRITON", False)
    monkeypatch.setattr(int8, "_build", lambda: pytest.fail("Triton"))
    check = int8.Gain(*ops._int8_probe_tools)
    check.ROWS = check.COLS = 512
    check.TOKENS, check.ROUNDS = 128, 2
    for name in ("Q4_K", "INT8_CR", "INT4_CR"):
        kind, = int8.kinds_of(name, gpu)
        check.enough(gpu, kind, name)
    assert {k[1] for k in check.state()} == {"kitchen", "INT8_CR"} and min(check.state().values()) > 0


def test_triton_that_fails(ops, options, int8, gpu, monkeypatch):  # noqa: F811
    """Triton is installed but builds nothing here: comfy_kitchen's quantizer takes over."""
    monkeypatch.setattr(int8, "HAS_TRITON", True)
    monkeypatch.setattr(ops, "INT8_GATE", int8.make_gate(*ops._int8_probe_tools))

    def broken():
        raise RuntimeError("no compiler")
    monkeypatch.setattr(int8, "_build", broken)
    w, x = blocks_weight(ops, "Q4_K"), tokens(gpu)
    ref = layer(ops, options, w, gpu)(x)
    out = layer(ops, options, w, gpu, int8=True)(x)
    assert not torch.equal(out, ref) and rel(out, ref) < 0.03
    assert {k[1]: ok for k, ok in ops.INT8_GATE.state().items()} == {"Q4_K": False, "kitchen": True}


def test_kinds_of(int8, monkeypatch):  # noqa: F811
    cuda, mps, cpu = (torch.device(d) for d in ("cuda", "mps", "cpu"))
    names = ("Q4_K", "IQ4_NL", "INT8_CR", "INT4_CR")
    monkeypatch.setattr(int8, "HAS_TRITON", True)
    assert [int8.kinds_of(n, cuda) for n in names] == [
        ("Q4_K", "kitchen"), ("dense", "kitchen"), ("INT8_CR",), ("INT4_CR", "kitchen")]
    assert {int8.kinds_of(n, mps) for n in names} == {("dense",)} and int8.kinds_of("Q4_K", cpu) == ("cpu",)
    monkeypatch.setattr(int8, "HAS_TRITON", False)
    assert [int8.kinds_of(n, cuda) for n in names] == [("kitchen",), ("kitchen",), ("INT8_CR",), ("kitchen",)]


# ------------------------------------------------------------------------------------------------------------- AMD
@pytest.fixture
def amd(int8, monkeypatch):  # noqa: F811
    """amd(arch, ...): this process sees these AMD GPUs, the first one in use."""
    if int8.comfy_kitchen is None or not hasattr(int8.comfy_kitchen, "int8_linear"):
        pytest.skip("needs comfy_kitchen")
    int8._unsupported_amd.cache_clear()
    real = torch.cuda.get_device_properties

    class Properties:
        def __init__(self, arch):
            self.gcnArchName = arch + ":sramecc-"

        def __getattr__(self, name):  # Triton builds for the GPU that is there
            return getattr(real(0), name)

    def see(*archs, wmma=None, version=(0, 2, 45)):
        int8._unsupported_amd.cache_clear()
        monkeypatch.setattr(torch.version, "hip", "7.14", raising=False)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: len(archs))
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d=None: Properties(archs[0]))
        monkeypatch.setattr(int8, "_kitchen_version", lambda: version)
        if wmma is not None:
            hip = types.ModuleType("comfy_kitchen.backends.hip")
            hip.has_wmma = lambda: wmma
            monkeypatch.setitem(sys.modules, "comfy_kitchen.backends.hip", hip)
            monkeypatch.setattr(int8.comfy_kitchen.backends, "hip", hip, raising=False)
        return int8.unsupported(torch.device("cuda"))
    yield see
    int8._unsupported_amd.cache_clear()


def test_which_amd_gpus(int8, amd, monkeypatch):  # noqa: F811
    assert amd("gfx1201", wmma=True) is None and amd("gfx1100", wmma=True) is None
    assert "RX 7000" in amd("gfx1030", wmma=False)
    assert "--cuda-device 0" in amd("gfx1201", "gfx1036", wmma=False)  # a Ryzen's own graphics next to an RX 9070
    assert "RX 7000" in amd("gfx1030", "gfx1036", wmma=False)
    for version, fine in (((0, 2, 41), True), ((0, 2, 42), False), ((0, 2, 43), False), ((0, 2, 44), True), ((), True)):
        assert (amd("gfx1200", wmma=True, version=version) is None) is fine
        assert amd("gfx1100", wmma=True, version=version) is None  # another kernel multiplies there
    monkeypatch.delattr(sys.modules["comfy_kitchen.backends.hip"], "has_wmma")
    int8._unsupported_amd.cache_clear()
    assert "AMD kernels" in int8.unsupported(torch.device("cuda"))  # an older comfy_kitchen


def test_kitchen_version(int8):  # noqa: F811
    if int8.comfy_kitchen is None:
        pytest.skip("needs comfy_kitchen")
    assert len(int8._kitchen_version()) == 3 and int8._kitchen_version() > (0, 2)


@pytest.mark.parametrize("group", [4, 16, 64, 256])
def test_rotation_without_a_product(_comfy, dq, group):
    rotation = importlib.import_module("gguf_pack.gguf_next.kernels.rotation")
    x = torch.randn(6, 512, generator=torch.Generator().manual_seed(9))
    want = torch.matmul(x.reshape(-1, group), dq.regular_hadamard(group, torch.device("cpu"))).reshape(x.shape)
    assert torch.allclose(rotation.rotate(x, group), want, atol=1e-5)
    assert torch.allclose(rotation.rotate(rotation.rotate(x, group), group), x, atol=1e-5)
    with pytest.raises(ValueError):
        rotation.rotate(x, group * 2)


class NoFp32Products(TorchFunctionMode):
    """hipBLASLt on RDNA4 ends the process at an fp32 matrix product; here it raises."""
    PRODUCTS = {"mm", "addmm", "bmm", "baddbmm", "matmul", "__matmul__", "linear", "einsum"}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        name = getattr(func, "__name__", "")
        found = [a for a in args if isinstance(a, torch.Tensor) and a.dtype in (torch.float32, torch.float64) and a.device.type == "cuda"]
        if (name in self.PRODUCTS or name.rstrip("_") in self.PRODUCTS) and found:
            pytest.fail(f"an fp32 product on the GPU: {func} {[tuple(a.shape) for a in found]}")
        return func(*args, **(kwargs or {}))


class FakeAmdKernels:
    """What comfy_kitchen's compiled AMD module does for INT8, on tensors of this GPU: its own Python side (argument
    checks, layouts, chunks) runs as it is."""

    def __init__(self, h, k_in_lds):
        self.h, self.k_in_lds, self.calls = h, k_in_lds, []

    def convrot_max_k(self, dtype):
        return self.k_in_lds

    def convrot_int8_needs_spill(self, m, k, dtype):
        return k > self.k_in_lds

    def quantize_int8_convrot(self, x, q, scales, rotated, partials, m, k, group, act, stream, weight, eps, tiled):
        x, q, scales = (torch.from_dlpack(t) for t in (x, q, scales))
        assert x.shape == (m, k) and q.shape == ((m + 127) // 128 * 128 if tiled else m, k) and scales.shape == (m,)
        assert x.data_ptr() % 16 == 0 and group == 256 and act == 0 and (rotated is not None) == (k > self.k_in_lds)
        r = torch.matmul(x.half().reshape(-1, 256), self.h.half()).reshape(m, k).float()
        s = r.abs().amax(1) / 127
        scales.copy_(torch.where(s > 0, s, torch.ones_like(s)))
        q.fill_(99)
        q[:m] = (r / scales[:, None]).round().clamp(-127, 127)

    def gemm(self, name, q, w, out, sx, sw, per_row, bias, m, n, k, dtype, stream):
        q, w, out, sx, sw = (torch.from_dlpack(t) for t in (q, w, out, sx, sw))
        self.calls.append((name, n))
        assert w.data_ptr() % 16 == 0 and w.is_contiguous() and per_row == 1
        assert sw.shape == (n,) and sw.dtype == sx.dtype == torch.float32
        acc = (q[:m].cpu().int() @ w.cpu().int()[:n].t()).to(out.device).float() * sx[:, None] * sw
        out.copy_(acc if bias is None else acc + torch.from_dlpack(bias).float())

    def int8_gemm(self, *args):
        self.gemm("rows", *args)

    def int8_gemm_a_tiled128(self, *args):
        self.gemm("tiled", *args[:12])


@pytest.mark.parametrize("triton", [True, False])
@pytest.mark.parametrize("arch, kernel", [("gfx1100", "rows"), ("gfx1201", "tiled")])
def test_layers_through_the_amd_backend(ops, options, int8, dq, gpu, amd, monkeypatch, arch, kernel, triton):  # noqa: F811
    """comfy_kitchen's AMD backend as it is installed, its compiled module replaced: every type gets through its checks,
    to the kernel large layers use on that chip, without one fp32 product on RDNA4."""
    from comfy_kitchen.backends import eager  # noqa: F401 - hip needs it
    from comfy_kitchen.registry import registry
    if int8.HAS_TRITON:
        from triton.runtime import driver
        driver.active.get_current_device()  # chosen by torch.version.hip
    elif triton:
        pytest.skip("needs Triton")
    hip = importlib.import_module("comfy_kitchen.backends.hip")
    if not hasattr(hip, "int8_linear"):
        pytest.skip("needs a comfy_kitchen with AMD kernels")
    with pytest.raises(pytest.fail.Exception), NoFp32Products():
        torch.nn.functional.linear(torch.ones(2, 4, device=gpu), torch.ones(3, 4, device=gpu))
    fake = FakeAmdKernels(dq.regular_hadamard(256, gpu), 1024)
    for name in ("_backends", "_capabilities", "_constraints", "_unavailable", "_priority"):
        value = getattr(registry, name)
        monkeypatch.setattr(registry, name, value.copy())
    monkeypatch.setattr(hip, "_C", fake)
    monkeypatch.setattr(hip, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(hip, "_convrot_max_k", {})
    weights = {(n, c): blocks_weight(ops, n, cols=c) for n in ("Q4_K", "Q8_0", "IQ4_NL") for c in (1024, 2048)}
    refs = {k: layer(ops, options, w, gpu)(tokens(gpu, w.tensor_shape[1])) for k, w in weights.items()}
    if arch.startswith("gfx12"):
        monkeypatch.setattr(ops, "INT8_GAIN", int8.Gain(*ops._int8_probe_tools))
    monkeypatch.setattr(int8, "HAS_TRITON", triton)
    monkeypatch.setattr(ops, "INT8_GATE", int8.make_gate(*ops._int8_probe_tools))
    hip._visible_gfx_arches.cache_clear()
    try:
        assert amd(arch) is None
        registry.register(name="hip", module=hip, capabilities=hip._build_constraints(True))
        registry.set_priority(["hip", "eager"])
        with NoFp32Products() if arch.startswith("gfx12") else torch.no_grad():
            for key, w in weights.items():
                x = tokens(gpu, w.tensor_shape[1])
                lin = layer(ops, options, w, gpu, int8=True)
                out = lin(x)
                assert out.dtype == x.dtype and not torch.equal(out, refs[key]) and rel(out, refs[key]) < 0.03, key
                assert torch.equal(lin(x), out)
            assert all(ops.INT8_GATE.state().values()) and {c[0] for c in fake.calls} == {kernel}
    finally:
        hip._visible_gfx_arches.cache_clear()


def test_convrot_file_without_fp32_products(ops, dq, gpu, monkeypatch):  # noqa: F811
    """INT8_CR and the other rotated types in float on RDNA4: the same weight, turned back without a product."""
    rotation = importlib.import_module("gguf_pack.gguf_next.kernels.rotation")
    codes = torch.randint(-127, 128, (32, 1024), dtype=torch.int8, generator=torch.Generator().manual_seed(2))
    w = ops.GGMLTensor(codes.to(gpu), tensor_type=dq.INT8_CONVROT, tensor_shape=torch.Size((32, 1024)))
    w.comfy_scale, w.convrot_groupsize = torch.rand(32).to(gpu) * 0.01, 256
    want = dq.dequantize_comfy_quant(w)
    assert not rotation.fp32_products_crash(gpu)
    monkeypatch.setattr(dq, "fp32_products_crash", lambda device: True)
    with NoFp32Products():
        got = dq.dequantize_comfy_quant(w)
    assert rel(got, want) < 1e-5


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1201"])  # RX 7900, RX 9070
def test_kernels_compile_for_amd(int8, arch):  # noqa: F811
    """Triton builds machine code for AMD chips without one. The values are checked on the GPU before first use."""
    if not int8.HAS_TRITON:
        pytest.skip("needs Triton")
    try:
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler.compiler import ASTSource
        target = GPUTarget("hip", arch, 32)
        kernel = int8._build()[0]
        types_ = {"u8": "*u8", "i8": "*i8", "i16": "*i16", "f16": "*fp16", "inv_ptr": "*fp32", "out_ptr": "*i8",
                  "groups_per_row": "i32", "n_groups": "i32"}
    except Exception as e:
        pytest.skip(f"no Triton with an AMD backend: {e}")
    for kind in ("Q8_0", "Q4_K", "dense"):
        source = ASTSource(kernel, types_, constexprs={"G": int8.GROUPS, "TYPE": kind}, attrs={})
        built = triton.compile(source, target=target, options={"num_warps": int8.WARPS, "arch": arch})
        assert len(built.asm["amdgcn"]) > 1000


# ------------------------------------------------------------------------------------------------- the speed check
def test_the_default_needs_a_gain(ops, options, int8, gpu, monkeypatch, caplog):  # noqa: F811
    """auto computes in float on a GPU where INT8 isn't faster; int8 doesn't ask."""
    w, x = blocks_weight(ops, "Q4_K"), tokens(gpu)
    ref = layer(ops, options, w, gpu)(x)
    for gain, used in ((0.9, False), (1.8, True)):
        check = int8.Gain(*ops._int8_probe_tools)
        measured = []
        monkeypatch.setattr(check, "measure", lambda *args, gain=gain, measured=measured: measured.append(1) or gain)
        monkeypatch.setattr(ops, "INT8_GAIN", check)
        caplog.clear()
        with caplog.at_level("INFO"):
            for _ in range(2):
                assert torch.equal(layer(ops, options, w, gpu, int8="auto")(x), ref) is not used
        assert len(measured) == 1 and len([r for r in caplog.records if f"{gain:.2f} times as fast" in r.getMessage()]) == 1
        assert not torch.equal(layer(ops, options, w, gpu, int8=True)(x), ref) and len(measured) == 1


def test_gain_is_measured(ops, int8, gpu, monkeypatch):  # noqa: F811
    for kind, name in (("Q4_K", "Q4_K"), ("dense", "IQ4_NL"), ("INT4_CR", "INT4_CR"), ("INT8_CR", "INT8_CR")):
        check = int8.Gain(*ops._int8_probe_tools)
        check.ROWS = check.COLS = 512
        check.TOKENS, check.ROUNDS = 128, 2
        check.enough(gpu, kind, name)
        assert list(check.state()) == [(str(gpu), kind)] and 0.01 < check.state()[(str(gpu), kind)] < 100


def test_out_of_memory_is_no_measurement(ops, int8, monkeypatch):  # noqa: F811
    check = int8.Gain(*ops._int8_probe_tools)

    def full(*args):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(check, "measure", full)
    assert not check.enough(torch.device("cuda"), "Q4_K", "Q4_K") and check.state() == {}
