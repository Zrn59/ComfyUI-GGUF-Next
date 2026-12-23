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
    want = int8.row_scales(x, h)
    assert torch.allclose(scale, want, rtol=1e-5) and scale[2] == 1
    codes = metal.codes(x, 1 / scale)
    off = (codes.float() - (int8.rotated(x, h) / want[:, None]).round().clamp(-127, 127)).abs()
    assert off.max() <= 1 and (off > 0).float().mean() < 0.01 and codes.abs().amax(1).tolist().count(127) == 6
    turned = metal.codes(x, 1 / scale, transposed=True)
    assert turned.is_contiguous() and torch.equal(turned, codes.t())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_metal_linear(metal, int8, dq, dtype, monkeypatch):  # noqa: F811
    monkeypatch.setattr(metal, "CHUNK", 64 * 96)  # several pieces, a ragged last one
    g = torch.Generator().manual_seed(4)
    w, x, bias = torch.randn(96, 512, generator=g).half() * 0.02, torch.randn(2, 75, 512, generator=g).to(dtype), torch.randn(96)
    scale = int8.row_scales(w, dq.regular_hadamard(256, torch.device("cpu")))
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
    assert list(ops.INT8_GATE.state().values()) == [True]


def test_kind_of(int8, monkeypatch):  # noqa: F811
    cuda, mps, cpu = (torch.device(d) for d in ("cuda", "mps", "cpu"))
    monkeypatch.setattr(int8, "HAS_TRITON", True)
    assert [int8.kind_of(n, cuda) for n in ("Q4_K", "IQ4_NL", "INT8_CR", "INT4_CR")] == ["Q4_K", "dense", "INT8_CR", "INT4_CR"]
    assert {int8.kind_of(n, mps) for n in ("Q4_K", "INT8_CR")} == {"dense"} and int8.kind_of("Q4_K", cpu) == "cpu"
    monkeypatch.setattr(int8, "HAS_TRITON", False)
    assert [int8.kind_of(n, cuda) for n in ("Q4_K", "INT8_CR", "INT4_CR")] == ["dense", "INT8_CR", "dense"]


# ------------------------------------------------------------------------------------------------------------- AMD
def test_which_amd_gpus(int8, monkeypatch):  # noqa: F811
    if int8.comfy_kitchen is None or not hasattr(int8.comfy_kitchen, "int8_linear"):
        pytest.skip("needs comfy_kitchen")
    monkeypatch.setattr(torch.version, "hip", "7.1", raising=False)
    fake = types.ModuleType("comfy_kitchen.backends.hip")
    monkeypatch.setitem(sys.modules, "comfy_kitchen.backends.hip", fake)
    monkeypatch.setattr(int8.comfy_kitchen.backends, "hip", fake, raising=False)
    assert "AMD kernels" in int8.unsupported(torch.device("cuda"))  # an older comfy_kitchen
    fake.has_wmma = lambda: True
    assert int8.unsupported(torch.device("cuda")) is None
    fake.has_wmma = lambda: False
    assert "RX 7000" in int8.unsupported(torch.device("cuda"))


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
