# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
The exact fused LoRA tail (gguf_next/kernels, PLAN.md M8) against ComfyUI's own LoRA math, bit for bit: the kernel
against ComfyUI's tail expression, and gguf_next.kernels.lora.calculate_weight against comfy.lora.calculate_weight
on plain LoRAs and on every case that must fall back (DoRA, LoCon mid weight, offsets, strength_model, functions,
patch_dtype, non-contiguous and CPU weights, other patch types, a failing kernel, torch.compile tracing).
bench/compare.py's lora scenario checks the same against 0.1.3 through the GGUF model patcher.

Needs a CUDA GPU with Triton and COMFYUI_PATH:

    COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/test_lora_kernels.py
"""
import importlib
import logging

import pytest
import torch


@pytest.fixture(scope="module")
def kern(_comfy):
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    lora = importlib.import_module("gguf_pack.gguf_next.kernels.lora")
    tail = importlib.import_module("gguf_pack.gguf_next.kernels.lora_tail")
    if not tail.HAS_TRITON:
        pytest.skip("needs Triton")
    if lora.LoRAAdapter is None:
        pytest.skip("this ComfyUI has no weight adapters")
    return lora, tail


def _bits(t):
    return t.view({torch.float32: torch.int32, torch.float64: torch.int64}.get(t.dtype, torch.int16)).cpu()


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a), _bits(b))


def _lora(lora, out_f, in_f, rank, alpha=None, dtype=torch.bfloat16, seed=0, mid=None, dora=None):
    g = torch.Generator().manual_seed(seed)
    up = (torch.randn(out_f, rank, generator=g) * 0.05).to(dtype)
    down = (torch.randn(rank, in_f, generator=g) * 0.05).to(dtype)
    return lora.LoRAAdapter(set(), (up, down, alpha, mid, dora, None))


def _weight(shape, dtype, seed=1):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g) * 0.1).to(dtype).cuda()


def _both(kern, patches, weight, *args):
    import comfy.lora
    lora, _ = kern
    ref = comfy.lora.calculate_weight(patches, weight.clone(), "k", *args)
    got = lora.calculate_weight(patches, weight.clone(), "k", *args)
    return ref, got


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_tail_kernel_matches_comfy_expression(kern, dtype):
    _, tail = kern
    assert tail._probe(torch.device("cuda"), dtype) is None
    g = torch.Generator().manual_seed(3)
    for n in (1, 7, 1023, 1024, 1025, 3 * 1024 * 1024 + 5):
        w = (torch.randn(n, generator=g) * 0.1).to(dtype).cuda()
        d = (torch.randn(n, generator=g) * 0.01).cuda()
        for scale in (1.0, -0.7, 2.5, 1 / 3):
            ref = tail.reference_tail_(w.clone(), d, scale)
            got = tail.tail_(w.clone(), d, scale)
            assert _same(ref, got), (n, scale)


@pytest.mark.parametrize("wdtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("fdtype", [torch.bfloat16, torch.float16, torch.float32])
def test_plain_lora_bit_identical(kern, wdtype, fdtype, monkeypatch):
    lora, tail = kern
    assert tail.GATE.allowed(torch.device("cuda:0"), wdtype)  # its probe runs the kernel too: before counting
    calls = []
    real_tail = tail.tail_
    monkeypatch.setattr(tail, "tail_", lambda *a: calls.append(1) or real_tail(*a))
    w = _weight((96, 160), wdtype)
    for strength, alpha, rank in ((1.0, None, 8), (0.7, 4.0, 8), (-1.0, 16.0, 16), (2.5, 3.0, 4), (0.0, 8.0, 8), (1, 2, 4)):
        patches = [(strength, _lora(lora, 96, 160, rank, alpha, fdtype, seed=rank), 1.0, None, None)]
        ref, got = _both(kern, patches, w)
        assert _same(ref, got), (strength, alpha, rank)
    # several plain LoRAs stacked on one weight
    patches = [(0.8, _lora(lora, 96, 160, 8, 8.0, fdtype, seed=s), 1.0, None, None) for s in range(3)]
    ref, got = _both(kern, patches, w)
    assert _same(ref, got)
    assert len(calls) == 9  # every plain patch took the fused tail


def test_fallbacks_bit_identical(kern):
    """Every patch the fused path must not take, alone and mixed with plain ones, in ComfyUI's order."""
    lora, _ = kern
    w = _weight((64, 96), torch.bfloat16)
    plain = (1.0, _lora(lora, 64, 96, 8, 4.0, seed=5), 1.0, None, None)
    g = torch.Generator().manual_seed(9)
    cases = {
        "dora": (1.0, _lora(lora, 64, 96, 8, 4.0, seed=6, dora=torch.rand(64, 1, generator=g) + 0.5), 1.0, None, None),
        "offset": (1.0, _lora(lora, 32, 96, 8, 4.0, seed=8), 1.0, (0, 16, 32), None),
        "strength_model": (1.0, _lora(lora, 64, 96, 8, 4.0, seed=10), 0.5, None, None),
        "function": (1.0, _lora(lora, 64, 96, 8, 4.0, seed=11), 1.0, None, lambda a: a * 0.5),
        "diff": (0.6, (torch.randn(64, 96, generator=g) * 0.01,), 1.0, None, None),
        "set": (1.0, ("set", (torch.randn(64, 96, generator=g).to(torch.bfloat16),)), 1.0, None, None),
        "shape_error": (1.0, _lora(lora, 64, 95, 8, 4.0, seed=12), 1.0, None, None),
    }
    for name, p in cases.items():
        for patches in ([p], [plain, p], [p, plain], [plain, p, plain]):
            ref, got = _both(kern, patches, w)
            assert _same(ref, got), name
    conv = _weight((64, 8, 3, 3), torch.bfloat16)  # LoCon with a CP mid weight: up (out, r, 1, 1), mid (r, r, k, k), down (r, in, 1, 1)
    up = (torch.randn(64, 4, 1, 1, generator=g) * 0.05).to(torch.bfloat16)
    down = (torch.randn(4, 8, 1, 1, generator=g) * 0.05).to(torch.bfloat16)
    mid = (torch.randn(4, 4, 3, 3, generator=g) * 0.05).to(torch.bfloat16)
    ref, got = _both(kern, [(1.0, lora.LoRAAdapter(set(), (up, down, 8.0, mid, None, None)), 1.0, None, None)], conv)
    assert _same(ref, got), "locon_mid"
    # intermediate dtype other than fp32 (patch_dtype), a non-contiguous weight, a CPU weight
    ref, got = _both(kern, [plain], w, torch.bfloat16)
    assert _same(ref, got)
    wt = _weight((96, 64), torch.bfloat16).t()
    ref, got = _both(kern, [plain], wt)
    assert _same(ref, got)
    ref, got = _both(kern, [plain], w.cpu())
    assert _same(ref, got)


def test_tracing_and_failing_kernel_fall_back(kern, monkeypatch, caplog):
    lora, tail = kern
    w = _weight((64, 96), torch.float16)
    patches = [(0.9, _lora(lora, 64, 96, 8, 4.0, seed=20), 1.0, None, None)]
    calls = []
    real_tail = tail.tail_
    monkeypatch.setattr(tail, "tail_", lambda *a: calls.append(1) or real_tail(*a))
    monkeypatch.setattr(lora, "is_compiling", lambda: True)
    ref, got = _both(kern, patches, w)
    assert _same(ref, got) and not calls  # while torch.compile traces: ComfyUI's ops only
    monkeypatch.setattr(lora, "is_compiling", lambda: False)
    ref, got = _both(kern, patches, w)
    assert _same(ref, got) and calls

    def broken(*a):
        raise RuntimeError("launch failed")
    monkeypatch.setattr(tail, "tail_", broken)
    saved = dict(tail.GATE._state)
    try:
        with caplog.at_level(logging.WARNING):
            ref, got = _both(kern, patches, w)
        assert _same(ref, got)
        assert tail.GATE.state()[("cuda:0", torch.float16)] is False
        assert "failed on cuda:0" in caplog.text
    finally:
        tail.GATE._state.clear()
        tail.GATE._state.update(saved)
