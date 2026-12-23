# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Validate the torch dequant kernels against gguf-py's numpy reference implementation.

    python -m pytest tests/test_dequant.py      (or)      python tests/test_dequant.py

Runs on CPU by default; set GGUF_TEST_DEVICE=cuda to test on GPU and
GGUF_TEST_COMPILE=1 to also exercise the torch.compile path.
"""
import importlib
import os
import sys
import types

import numpy as np
import pytest
import torch
import gguf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_dequant():
    """dequant.py with its relative imports (gguf_next/format), without running the pack's __init__: no ComfyUI."""
    if "gguf_kernels" not in sys.modules:
        pkg = types.ModuleType("gguf_kernels")
        pkg.__path__ = [REPO]
        sys.modules["gguf_kernels"] = pkg
    return importlib.import_module("gguf_kernels.dequant")


dequant = _load_dequant()

DEVICE = os.environ.get("GGUF_TEST_DEVICE", "cpu")
N_BLOCKS = 257  # odd on purpose
SEED = 1234

def random_blocks(qtype, n_blocks, rng):
    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    raw = rng.integers(0, 256, size=(n_blocks, type_size), dtype=np.uint8)
    return raw, block_size, type_size

def has_numpy_reference(qtype):
    if qtype not in gguf.GGML_QUANT_SIZES:  # unknown to this gguf-py (Q1_0 with 0.13): the pack's own member
        return False
    try:
        gguf.quants.dequantize(np.zeros(gguf.GGML_QUANT_SIZES[qtype][1], dtype=np.uint8), qtype)
        return True
    except NotImplementedError:
        return False

def run_torch(raw, qtype, block_size):
    n_blocks = raw.shape[0]
    data = torch.from_numpy(raw.copy()).to(DEVICE)
    out = dequant.dequantize(data, qtype, (n_blocks * block_size,), dtype=torch.float32)
    return out.float().cpu().numpy()

def check_against_reference(qtype):
    rng = np.random.default_rng(SEED + int(qtype))
    raw, block_size, _ = random_blocks(qtype, N_BLOCKS, rng)
    ref = gguf.quants.dequantize(raw, qtype).reshape(-1).astype(np.float32)
    got = run_torch(raw, qtype, block_size)
    assert got.shape == ref.shape, (qtype.name, got.shape, ref.shape)
    # exact: every value must equal the reference (NaN matches NaN)
    np.testing.assert_array_equal(got, ref, err_msg=qtype.name)

def test_all_reference_types():
    tested, skipped = [], []
    for qtype in dequant.dequantize_functions:
        if not has_numpy_reference(qtype):
            skipped.append(qtype.name)
            continue
        check_against_reference(qtype)
        tested.append(qtype.name)
    print(f"\nverified vs gguf-py reference: {', '.join(sorted(tested))}")
    print(f"no numpy reference available: {', '.join(sorted(skipped))}")

def test_q8_k():
    rng = np.random.default_rng(SEED)
    # Q8_K: d(f32) qs[256] bsums[16 x i16]
    q = gguf.GGMLQuantizationType.Q8_K
    if q in dequant.dequantize_functions:
        d = np.float32(0.0123)
        qs = rng.integers(-128, 128, size=256, dtype=np.int8)
        raw = np.concatenate([np.array([d], np.float32).view(np.uint8), qs.view(np.uint8), np.zeros(32, np.uint8)])
        got = run_torch(raw.reshape(1, -1), q, 256)
        np.testing.assert_allclose(got, d * qs.astype(np.float32), rtol=1e-6)

def test_q1_0():
    q = getattr(gguf.GGMLQuantizationType, "Q1_0", None)
    if q is None or q not in dequant.dequantize_functions:
        return
    d = np.float16(0.5)
    bits = np.random.default_rng(SEED).integers(0, 2, size=128).astype(np.uint8)
    packed = np.packbits(bits, bitorder="little")
    raw = np.concatenate([np.array([d], np.float16).view(np.uint8), packed]).reshape(1, -1)
    got = run_torch(raw, q, 128)
    np.testing.assert_allclose(got, np.where(bits == 1, 0.5, -0.5).astype(np.float32))

def test_low_precision_output():
    # dequant directly into fp16/bf16 should stay close to the fp32 result
    rng = np.random.default_rng(SEED)
    for name in ("Q4_K", "Q6_K", "IQ2_XS", "IQ3_S", "IQ4_XS", "Q8_0"):
        qtype = getattr(gguf.GGMLQuantizationType, name)
        block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
        # realistic data: quantize a gaussian with the reference quantizer if possible
        x = rng.standard_normal((64, block_size * 4)).astype(np.float32)
        try:
            raw = gguf.quants.quantize(x, qtype)
        except NotImplementedError:
            raw, _, _ = random_blocks(qtype, 256, rng)
            raw[:, :2] = np.array([0.01], np.float16).view(np.uint8)  # sane scale for IQ types (d first)
        data = torch.from_numpy(np.ascontiguousarray(raw)).to(DEVICE)
        shape = (data.numel() // type_size * block_size,)
        ref = dequant.dequantize(data, qtype, shape, dtype=torch.float32).float()
        for dt in (torch.float16, torch.bfloat16):
            out = dequant.dequantize(data, qtype, shape, dtype=dt).float()
            # random scale bytes can overflow fp16 intermediates; keep only sane blocks
            rb, ob = ref.reshape(-1, block_size), out.reshape(-1, block_size)
            keep = torch.isfinite(rb).all(-1) & (rb.abs().amax(-1) < 1e3)
            r, o = rb[keep], ob[keep]
            assert keep.float().mean() > 0.3, (name, "too few sane blocks")
            tol = 1e-2 if dt == torch.float16 else 4e-2
            assert torch.allclose(o, r, rtol=tol, atol=tol * r.abs().max().item()), (name, dt)

def test_compile_path():
    # torch.compile must reproduce the eager result for every type and output dtype:
    # bit for bit in fp32, and within rounding in fp16/bf16 (inductor keeps fp32 intermediates,
    # so for d*q - m types it is slightly *more* precise than eager)
    if os.environ.get("GGUF_TEST_COMPILE", "0") != "1":
        if "pytest" in sys.modules:
            sys.modules["pytest"].skip("set GGUF_TEST_COMPILE=1")
        return
    torch._dynamo.reset()
    rng = np.random.default_rng(SEED)
    try:
        for qtype in dequant.dequantize_functions:
            block_size, _ = gguf.GGML_QUANT_SIZES[qtype]
            for n_blocks in (N_BLOCKS, 64): # two sizes exercise the dynamic block count
                raw, _, _ = random_blocks(qtype, n_blocks, rng)
                data = torch.from_numpy(raw).to(DEVICE)
                shape = (n_blocks * block_size,)
                dequant.set_compile_dequant(False)
                exact = dequant.dequantize(data, qtype, shape, dtype=torch.float32)
                for dt in (torch.float32, None, torch.float16, torch.bfloat16):
                    dequant.set_compile_dequant(False)
                    ref = dequant.dequantize(data, qtype, shape, dtype=dt)
                    dequant.set_compile_dequant(True)
                    dequant.dequantize(data, qtype, shape, dtype=dt) # first call per device runs eager
                    out = dequant.dequantize(data, qtype, shape, dtype=dt)
                    assert out.dtype == ref.dtype, (qtype.name, dt)
                    # random fp16 scale bytes can overflow; compare finite values only
                    keep = torch.isfinite(ref) & torch.isfinite(out) & torch.isfinite(exact)
                    o, r, x = out[keep].float(), ref[keep].float(), exact[keep]
                    if dt == torch.float32 or ref.dtype == torch.float32:
                        assert torch.equal(o, r), (qtype.name, n_blocks, dt)
                    else:
                        eps = torch.finfo(ref.dtype).eps
                        bound = torch.maximum((r - x).abs(), eps * x.abs()) * 2 + 1e-7
                        bad = (o - x).abs() > bound
                        assert not bad.any(), (qtype.name, n_blocks, dt, int(bad.sum()))
    finally:
        dequant.set_compile_dequant(False)
    assert not dequant._compile_failed, dequant._compile_failed

def test_table_in_chunks_is_bit_identical():
    """dequantize_table (large tables at load, a few rows at a time) gives dequantize_tensor's bytes for every type
    and output dtype, NaN payloads included; with compile_dequant on it hands the whole table to dequantize_tensor."""
    rng = np.random.default_rng(SEED)
    saved = dequant.TABLE_CHUNK
    dequant.TABLE_CHUNK = 3 * 256  # 3 rows of 256 per chunk, the last one shorter
    try:
        for qtype in dequant.dequantize_functions:
            block_size, type_size = dequant.qtypes.GGML_QUANT_SIZES[qtype]
            rows, cols = 11, 256
            raw = rng.integers(0, 256, size=(rows, cols // block_size * type_size), dtype=np.uint8)
            t = torch.from_numpy(raw).to(DEVICE)
            t.tensor_type, t.tensor_shape = qtype, torch.Size((rows, cols))
            for dt, iv in ((torch.float16, torch.int16), (torch.bfloat16, torch.int16), (torch.float32, torch.int32)):
                ref = dequant.dequantize_tensor(t, dtype=dt)
                out = dequant.dequantize_table(t, dt)
                assert out.dtype == ref.dtype and out.shape == ref.shape and out.is_contiguous(), (qtype.name, dt)
                assert torch.equal(out.view(iv), ref.view(iv)), (qtype.name, dt)
        sentinel = object()
        real = dequant.dequantize_tensor
        dequant.dequantize_tensor = lambda tensor, dtype=None, dequant_dtype=None: sentinel
        dequant._COMPILE["enabled"] = True
        try:
            assert dequant.dequantize_table(t, torch.float16) is sentinel
        finally:
            dequant._COMPILE["enabled"] = False
            dequant.dequantize_tensor = real
    finally:
        dequant.TABLE_CHUNK = saved

def _exact_tier_or_skip():
    import importlib.util
    if DEVICE != "cuda" or importlib.util.find_spec("triton") is None:
        pytest.skip("the exact compiled tier runs on CUDA with Triton (GGUF_TEST_DEVICE=cuda)")
    return dequant.exact_tier


def test_exact_tier_bit_identical():
    """CUDA: every quantized type through dequantize() (the compiled tier, the cast fused) against the eager
    kernel with a separate cast, bit for bit, on sane/random/special blocks at odd block counts."""
    ex = _exact_tier_or_skip()
    tested = []
    for qtype in dequant.dequantize_functions:
        if qtype.name in ex.SKIP:
            continue
        block_size, type_size = dequant.qtypes.GGML_QUANT_SIZES[qtype]
        fn = dequant.dequantize_functions[qtype]
        for dt, out in ((None, torch.bfloat16), (None, torch.float16), (torch.float32, torch.float32)):
            for kind, n in (("sane", 257), ("random", 33), ("special", 1031)):
                raw = ex.probe_blocks(qtype.name, type_size, kind, n, seed=99).to(DEVICE)
                ref = fn(raw, block_size, type_size, dt).to(out).reshape(-1)
                got = dequant.dequantize(raw, qtype, (n * block_size,), dtype=dt, out_dtype=out)
                assert ex._same_bits(ref, got), (qtype.name, dt, out, kind)
            assert ex.GATE.state().get((str(raw.device), qtype, dt, out)) is True, (qtype.name, dt, out)
        tested.append(qtype.name)
    assert len(tested) >= 20
    print(f"\nexact compiled tier identical to eager: {', '.join(sorted(tested))}")


def test_exact_tier_beside_compile_dequant():
    """compile_dequant compiles the same block functions with inductor's defaults (not exact). With the exact tier
    calling the shared function and dynamo routing every wrapper through one helper frame, a session that had used
    compile_dequant reached dynamo's recompile limit and then ran compile_dequant's code inside the "exact" tier
    (129 values off on Q4_1, after its probe had passed). Each wrapper now has its own code object and a private
    copy of the block function, compiled with fullgraph=True."""
    ex = _exact_tier_or_skip()
    names = ("Q4_1", "Q5_1")
    try:
        dequant.set_compile_dequant(True)
        for name in names:
            q = dequant._qt(name)
            bs, ts = dequant.qtypes.GGML_QUANT_SIZES[q]
            raw = ex.probe_blocks(name, ts, "random", 129).to(DEVICE)
            for dt in (None, torch.float16, torch.bfloat16, torch.float32):
                for _ in range(2):  # the first call per device runs eager
                    dequant.dequantize(raw, q, (129 * bs,), dtype=dt)
    finally:
        dequant.set_compile_dequant(False)
    # more than dynamo's recompile limit (8) of other exact combinations
    for name in ("Q4_0", "Q8_0", "Q5_0", "Q4_K"):
        q = dequant._qt(name)
        bs, ts = dequant.qtypes.GGML_QUANT_SIZES[q]
        raw = ex.probe_blocks(name, ts, "sane", 64).to(DEVICE)
        for dt, out in ((None, None), (None, torch.bfloat16), (torch.float32, None)):
            dequant.dequantize(raw, q, (64 * bs,), dtype=dt, out_dtype=out)
    for name in names:
        q = dequant._qt(name)
        bs, ts = dequant.qtypes.GGML_QUANT_SIZES[q]
        fn = dequant.dequantize_functions[q]
        for dt, out in ((None, None), (None, torch.float16), (None, torch.bfloat16), (torch.float32, None)):
            for kind, n in (("random", 300), ("sane", 77)):
                raw = ex.probe_blocks(name, ts, kind, n, seed=5).to(DEVICE)
                ref = fn(raw, bs, ts, dt)
                ref = (ref if out is None else ref.to(out)).reshape(-1)
                got = dequant.dequantize(raw, q, (n * bs,), dtype=dt, out_dtype=out)
                assert ex._same_bits(ref, got), (name, dt, out, kind)
            assert ex.GATE.state().get((str(raw.device), q, dt, out)) is True, (name, dt, out)


def test_exact_tier_rules(monkeypatch):
    """Not while torch.compile traces, not with compile_dequant on, not on the CPU; a compile that fails turns its
    type off (eager, same values), and FAILED_TYPES_LIMIT failing types turn the tier off."""
    ex = _exact_tier_or_skip()
    q = dequant._qt("Q4_0")
    block_size, type_size = dequant.qtypes.GGML_QUANT_SIZES[q]
    fn = dequant.dequantize_functions[q]
    assert ex.block_fn(q, fn, block_size, type_size, torch.device("cpu"), None, torch.float16) is None
    monkeypatch.setattr(ex, "is_compiling", lambda: True)
    assert ex.block_fn(q, fn, block_size, type_size, torch.device(DEVICE), None, torch.float16) is None
    monkeypatch.setattr(ex, "is_compiling", lambda: False)
    calls = []
    real = ex.block_fn
    monkeypatch.setattr(ex, "block_fn", lambda *a: calls.append(1) or real(*a))
    raw = ex.probe_blocks("Q4_0", type_size, "sane", 64).to(DEVICE)
    dequant.set_compile_dequant(True)
    try:
        dequant.dequantize(raw, q, (64 * block_size,), dtype=None, out_dtype=torch.float16)
        assert not calls  # compile_dequant: 0.1.3's own compiled path, the exact tier stays out
    finally:
        dequant.set_compile_dequant(False)
    monkeypatch.setattr(ex, "block_fn", real)
    # failing compiles: the type is off, results stay the eager kernel's
    saved = (dict(ex.GATE._state), set(ex._failed), list(ex._off), dict(ex._compiled))

    def broken(*a):
        raise RuntimeError("no toolchain")
    monkeypatch.setattr(ex, "_compiled_fn", lambda *a: broken)
    try:
        ex.GATE._state.clear()
        ex._compiled.clear()
        for name in ("Q4_1", "Q5_0", "Q5_1"):
            qt = dequant._qt(name)
            bs, ts = dequant.qtypes.GGML_QUANT_SIZES[qt]
            raw = ex.probe_blocks(name, ts, "sane", 32).to(DEVICE)
            ref = dequant.dequantize_functions[qt](raw, bs, ts, None).to(torch.float16).reshape(-1)
            got = dequant.dequantize(raw, qt, (32 * bs,), dtype=None, out_dtype=torch.float16)
            assert ex._same_bits(ref, got) and name in ex._failed
        assert ex._off  # three types failed: the tier is off for the session
        assert ex.block_fn(q, fn, block_size, type_size, torch.device(DEVICE), None, torch.float16) is None
    finally:
        ex.GATE._state.clear()
        ex.GATE._state.update(saved[0])
        ex._failed.clear()
        ex._failed.update(saved[1])
        ex._off[:] = saved[2]
        ex._compiled.update(saved[3])

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")


def _metal_emulated(name, blocks):
    """gguf_next/kernels/metal.py's kernels line by line in numpy: one value per index i, the same byte offsets,
    nibble and bit picks, and fp16 arithmetic (numpy rounds a float16 product once, as half multiplication does)."""
    raw = blocks.cpu().numpy()
    n = raw.shape[0] * 32
    i = np.arange(n)
    type_size = {"Q8_0": 34, "Q4_0": 18, "Q5_0": 22}[name]
    blk = raw.reshape(-1)[(i >> 5)[:, None] * type_size + np.arange(type_size)[None, :]]  # each value's block
    d = (blk[:, 0].astype(np.uint16) | (blk[:, 1].astype(np.uint16) << 8)).view(np.float16)
    j = i & 31
    rows = np.arange(n)
    if name == "Q8_0":
        q = blk[rows, 2 + j].view(np.int8).astype(np.int32)
    elif name == "Q4_0":
        b = blk[rows, 2 + (j & 15)].astype(np.uint32)
        q = np.where(j < 16, b & 15, b >> 4).astype(np.int32) - 8
    else:
        qh = (blk[:, 2].astype(np.uint32) | (blk[:, 3].astype(np.uint32) << 8) |
              (blk[:, 4].astype(np.uint32) << 16) | (blk[:, 5].astype(np.uint32) << 24))
        b = blk[rows, 6 + (j & 15)].astype(np.uint32)
        lo = np.where(j < 16, b & 15, b >> 4)
        q = (lo | (((qh >> j.astype(np.uint32)) & 1) << 4)).astype(np.int32) - 16
    with np.errstate(all="ignore"):
        out = d * q.astype(np.float16)
    return torch.from_numpy(out.reshape(-1, 32).copy())


@pytest.mark.parametrize("name", ["Q8_0", "Q4_0", "Q5_0"])
def test_metal_kernel_math(name):
    """The Metal kernels' indexing and arithmetic, emulated on the CPU, give the eager kernel's bits on sane, random
    and special-value blocks (the Metal code itself runs only on a Mac, behind its own probe)."""
    metal = importlib.import_module("gguf_kernels.gguf_next.kernels.metal")
    assert f"GGUF_KERNELS({name.lower()})" in metal.SOURCE
    q = dequant._qt(name)
    block_size, type_size = dequant.qtypes.GGML_QUANT_SIZES[q]
    fn = dequant.dequantize_functions[q]
    for kind, n in (("sane", 67), ("random", 64), ("special", 131)):
        blocks = metal.probe_blocks(name, type_size, kind, n)
        ref = fn(blocks, block_size, type_size, None)
        got = _metal_emulated(name, blocks)
        assert metal._same_bits(ref, got), (name, kind)


def test_metal_same():
    metal = importlib.import_module("gguf_kernels.gguf_next.kernels.metal")
    nan = torch.tensor([0x7fc0, 0x3f80], dtype=torch.int16).view(torch.bfloat16)
    other = torch.tensor([0x7fc1, 0x3f80], dtype=torch.int16).view(torch.bfloat16)
    assert metal.same(nan, other) and not metal._same_bits(nan, other)
    assert not metal.same(nan, torch.tensor([1.0, 1.0], dtype=torch.bfloat16)) and not metal.same(nan, nan.half())
    assert not metal.same(torch.tensor([0.0]), torch.tensor([-0.0]))


def _difference(got, eager, cpu):
    """Where a Metal kernel and the eager one disagree on the Mac, next to the eager kernel on the CPU."""
    g, e, c = (t.contiguous().cpu().view(torch.int16) for t in (got, eager, cpu))
    off = g != e
    nan = got.cpu().isnan() & eager.cpu().isnan()
    show = [tuple(f"{int(t[i]) & 0xffff:04x}" for t in (g, e, c)) for i in map(tuple, (off & ~nan).nonzero()[:6].tolist())]
    return (f"{int(off.sum())} of {off.numel()} differ, {int((off & nan).sum())} of them NaN in both; Metal is the CPU's in "
            f"{int((g == c)[off].sum())}, eager on MPS in {int((e == c)[off].sum())}; (metal, eager, cpu): {show}")


def test_metal_tier_plumbing(monkeypatch):
    """The probe and the launch with a stand-in for the compiled Metal library: a matching kernel passes, a wrong one
    is turned off, a bf16 output that fails falls back to the half kernel. Off the Mac, block_fn never picks the
    tier."""
    metal = importlib.import_module("gguf_kernels.gguf_next.kernels.metal")
    q = dequant._qt("Q8_0")
    block_size, type_size = dequant.qtypes.GGML_QUANT_SIZES[q]
    fn = dequant.dequantize_functions[q]
    blocks = torch.zeros(4, type_size, dtype=torch.uint8)
    assert metal.block_fn(q, fn, block_size, type_size, blocks, None, torch.bfloat16) is None
    assert set(metal.TYPES) <= {k.name for k in dequant.dequantize_functions}
    for name in metal.TYPES:  # each type's kernels are instantiated (gguf_<type>_f16 / _bf16)
        assert f"GGUF_KERNELS({name.lower()})" in metal.SOURCE

    class Lib:
        def __init__(self, wrong):
            self.wrong = wrong

        def _q8(self, out, blocks, threads, bf16):
            assert threads == [out.numel()]
            got = _metal_emulated("Q8_0", blocks)
            got = -got if self.wrong else got
            out.copy_(got.to(torch.bfloat16) if bf16 else got)

        def gguf_q8_0_f16(self, out, blocks, threads):
            self._q8(out, blocks, threads, False)

        def gguf_q8_0_bf16(self, out, blocks, threads):
            self._q8(out, blocks, threads, True)

    saved = (list(metal._lib), dict(metal._refs), dict(metal.GATE._state))
    try:
        metal._refs["Q8_0"] = (fn, block_size, type_size)
        for wrong, ok in ((False, True), (True, False)):
            metal._lib[:] = [Lib(wrong)]
            metal.GATE._state.clear()
            assert metal.GATE.allowed(torch.device("cpu"), q, "f16") is ok
            assert metal.GATE.allowed(torch.device("cpu"), q, "bf16") is ok
    finally:
        metal._lib[:] = saved[0]
        metal._refs.clear(); metal._refs.update(saved[1])
        metal.GATE._state.clear(); metal.GATE._state.update(saved[2])


@pytest.mark.skipif(not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()), reason="needs an Apple GPU")
def test_metal_kernels_on_mps():
    """On a Mac: every Metal kernel, half and bfloat16 output, is the eager kernel bit for bit on sane, random and
    special-value blocks, at block counts large enough to use the whole GPU."""
    metal = importlib.import_module("gguf_kernels.gguf_next.kernels.metal")
    assert metal._library() is not None, "the Metal source doesn't compile"
    dev = torch.device("mps")
    for name in metal.TYPES:
        q = dequant._qt(name)
        block_size, type_size = dequant.qtypes.GGML_QUANT_SIZES[q]
        fn = dequant.dequantize_functions[q]
        for kind, n in (("sane", 20011), ("random", 20000), ("special", 10007)):
            blocks = metal.probe_blocks(name, type_size, kind, n, seed=7).to(dev)
            ref = fn(blocks, block_size, type_size, None)
            for out, dtype in metal.OUTPUTS.items():
                want = ref if out == "f16" else ref.to(dtype)
                got = metal.run(name, blocks, block_size, out)
                assert metal.same(want, got), (name, kind, out, _difference(got, want, fn(blocks.cpu(), block_size, type_size, None).to(dtype)))
