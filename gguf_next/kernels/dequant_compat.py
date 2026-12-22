# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Exact compiled dequantization, the compat tier (PLAN.md §4.5, spike S4). 0.1.3's eager block functions (dequant.py)
compiled by inductor with emulate_precision_casts, which rounds every intermediate result as eager does: one fused
kernel instead of 5-20 elementwise ones, with the same bits. The cast to the caller's dtype (0.1.3: a separate
.to() after the kernel) is compiled into the same kernel. S4: identical on all 25 quantized types, 1.2-32x faster.

CUDA (and ROCm, whose devices are "cuda" in torch) with Triton, and Apple GPUs (MPS), where inductor writes Metal
shaders; there the probe decides type by type whether the compiled kernel gives the eager bits. Not on the CPU:
inductor's C++ backend doesn't round intermediate fp16/bf16 results as eager does (Q4_K and Q5_K differ). On MPS,
Q8_0 / Q4_0 / Q5_0 use hand-written Metal kernels first (metal.py).

- Gate (dispatch.Gate): a (device, type, compute dtype, output dtype) runs compiled only after its probe, sane,
  random and special-value blocks at three block counts, matched the eager kernel bit for bit. The probe's eager
  run also builds the device's lookup tables (dequant._const) outside of tracing.
- Tracing rule (dispatch.is_compiling): under TorchCompileModel the eager functions are traced, as in 0.1.3.
- compile_dequant on: dequant.py keeps 0.1.3's own compiled path (not exact), this tier stays out.
- Every combination gets its own small wrapper function, so its own dynamo cache (one entry: the block count is
  dynamic, one graph for every tensor size). Combinations never evict each other at dynamo's recompile limit.
- The wrapper calls a copy of the block function with a code object of its own, and compiles with fullgraph=True.
  Dynamo keeps compiled code per code object: with the original function and graph breaks allowed, a session that
  had used compile_dequant hit dynamo's recompile limit on it, dynamo stopped inlining it, and the wrapper ran
  compile_dequant's (inexact) compiled code for it, while the probe had passed earlier (129 values off on Q4_1).
"""
import logging
import types

import torch

from .dispatch import HAS_TRITON, Gate, is_compiling

# types whose eager kernel is a cast, a view or nothing: no kernels to fuse
SKIP = frozenset({"F32", "F16", "BF16", "F64", "I8", "I16", "I32", "I64", "F8_E4M3"})
# compile_threads=1: inductor compiles in this process. Its default is a pool of compile workers (13 processes holding
# about 5.7 GB here), which every ComfyUI session would pay for on its first step; these graphs are one small kernel
# each and compile as fast in-process.
# triton.autotune_pointwise=False: inductor's default times a few block sizes on the first call and keeps the fastest;
# on a laptop GPU those timings are noisy, and fresh processes ended up 2-4x apart (IQ1_M 0.27 or 1.17 ms on 16M
# elements). Its fixed heuristic is as fast as the best pick here, every time, and compiles faster.
OPTIONS = {"emulate_precision_casts": True, "compile_threads": 1, "triton.autotune_pointwise": False}
FAILED_TYPES_LIMIT = 3  # this many types failing to compile: the tier is off for the session
_mark_dynamic = getattr(getattr(torch, "_dynamo", None), "maybe_mark_dynamic", None)
_compiled = {}  # (type name, dtype, out_dtype) -> compiled wrapper
_refs = {}  # type name -> (eager block function, elements per block, bytes per block)
_failed = set()  # types whose compile raised: eager for all their dtypes
_off = []  # set once FAILED_TYPES_LIMIT types failed: eager for everything


def _dname(dtype):
    return "native" if dtype is None else str(dtype).replace("torch.", "")


def _private_copy(fn):
    """fn with a code object of its own (see the module docstring)."""
    copy = types.FunctionType(fn.__code__.replace(), fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)
    copy.__kwdefaults__ = fn.__kwdefaults__
    return copy


def _template(blocks, block_size, type_size, dtype, out_dtype):
    out = _block_fn(blocks, block_size, type_size, dtype)  # noqa: F821 - in the clone's own globals
    return out if out_dtype is None else out.to(out_dtype)


def _wrapper(name, dtype, out_dtype, fn):
    """_template cloned for one combination: a code object of its own (so its own dynamo cache), calling a private
    copy of the block function; the traced graph is fn's. Cloned, not exec'd: dynamo routes a function without a
    source file through one shared helper frame (external_utils.wrap_inline), whose cache all wrappers would share
    and fill up to the recompile limit."""
    fname = f"exact_{name}_{_dname(dtype)}_{_dname(out_dtype)}"
    code = _template.__code__.replace(co_name=fname)
    f = types.FunctionType(code, {"__builtins__": __builtins__, "_block_fn": _private_copy(fn)}, fname)
    f.__qualname__ = fname
    return f


def _compiled_fn(qtype, dtype, out_dtype):
    key = (qtype.name, dtype, out_dtype)
    c = _compiled.get(key)
    if c is None:
        fn = _refs[qtype.name][0]
        c = torch.compile(_wrapper(qtype.name, dtype, out_dtype, fn), dynamic=None, fullgraph=True, options=OPTIONS)
        _compiled[key] = c
    return c


def _device_supported(device):
    """CUDA with Triton, or MPS (inductor's Metal backend); the probe then decides per type."""
    return (device.type == "cuda" and HAS_TRITON) or device.type == "mps"


def block_fn(qtype, fn, block_size, type_size, device, dtype, out_dtype):
    """The exact compiled function for this call (called as f(blocks, block_size, type_size, dtype, out_dtype)),
    or None: the eager kernel."""
    if is_compiling() or not _device_supported(device) or _off or getattr(qtype, "name", None) in SKIP:
        return None
    if qtype.name in _failed:
        return None
    if qtype.name not in _refs:
        _refs[qtype.name] = (fn, block_size, type_size)
    if not GATE.allowed(device, qtype, dtype, out_dtype):
        return None
    return _compiled_fn(qtype, dtype, out_dtype)


def mark_dynamic(blocks):
    if _mark_dynamic is not None:
        _mark_dynamic(blocks, 0)


# ------------------------------------------------------------------------------------------------- the probe
# byte offsets of the fp16 scales in one block (ggml-common.h layouts), as bench/corpus.py (in ComfyUI-GGUF-Next-benchmark) writes them
SCALES_F16 = {
    "Q4_0": [0], "Q4_1": [0, 2], "Q5_0": [0], "Q5_1": [0, 2], "Q8_0": [0], "Q1_0": [0], "Q2_0": [0],
    "Q2_K": [80, 82], "Q3_K": [108], "Q4_K": [0, 2], "Q5_K": [0, 2], "Q6_K": [208],
    "IQ2_XXS": [0], "IQ2_XS": [0], "IQ2_S": [0], "IQ3_XXS": [0], "IQ3_S": [0], "IQ1_S": [0],
    "IQ4_NL": [0], "IQ4_XS": [0], "TQ1_0": [52], "TQ2_0": [64],
}
SPECIAL_F16 = (0.0, -0.0, 6e-8, 6.1e-5, 65504.0, float("inf"), float("-inf"), float("nan"), 1.0, -1.0)
SPECIAL_F32 = (0.0, -0.0, 1e-40, 3e38, float("inf"), float("-inf"), float("nan"), 1.0)


def probe_blocks(name, type_size, kind, n, seed=1234):
    """uint8 [n, type_size]: random bytes, with sane or special values in the type's scale fields."""
    g = torch.Generator().manual_seed(seed + n)
    raw = torch.randint(0, 256, (n, type_size), dtype=torch.uint8, generator=g)
    if kind == "random":
        return raw
    if name in SCALES_F16:
        for off in SCALES_F16[name]:
            if kind == "sane":
                vals = (torch.rand(n, generator=g) * 0.01 + 0.001).to(torch.float16)
            else:
                vals = torch.tensor([SPECIAL_F16[(i + off) % len(SPECIAL_F16)] for i in range(n)], dtype=torch.float16)
            raw[:, off:off + 2] = vals.view(torch.uint8).reshape(n, 2)
    elif name == "Q8_K":
        vals = ((torch.rand(n, generator=g) * 0.01 + 0.001) if kind == "sane"
                else torch.tensor([SPECIAL_F32[i % len(SPECIAL_F32)] for i in range(n)])).to(torch.float32)
        raw[:, 0:4] = vals.view(torch.uint8).reshape(n, 4)
    elif name == "MXFP4":  # e8m0 exponent byte
        raw[:, 0] = (torch.randint(118, 131, (n,), generator=g) if kind == "sane"
                     else torch.tensor([0, 1, 2, 127, 254, 255]).repeat(n // 6 + 1)[:n]).to(torch.uint8)
    elif name == "NVFP4":  # four ue4m3 scale bytes
        raw[:, 0:4] = (torch.randint(0x18, 0x41, (n, 4), generator=g) if kind == "sane"
                       else torch.tensor([0x00, 0x7F, 0x01, 0x7E, 0xFF, 0x38]).repeat(n)[:4 * n].reshape(n, 4)).to(torch.uint8)
    return raw


def _same_bits(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    iv = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return torch.equal(a.contiguous().view(iv), b.contiguous().view(iv))


def _probe(device, qtype, dtype, out_dtype):
    fn, block_size, type_size = _refs[qtype.name]
    for kind, n in (("sane", 67), ("random", 64), ("special", 131)):
        blocks = probe_blocks(qtype.name, type_size, kind, n).to(device)
        ref = fn(blocks, block_size, type_size, dtype)  # eager first: the lookup tables get built outside of tracing
        if out_dtype is not None:
            ref = ref.to(out_dtype)
        mark_dynamic(blocks)
        try:
            got = _compiled_fn(qtype, dtype, out_dtype)(blocks, block_size, type_size, dtype, out_dtype)
        except Exception as e:  # can't compile here (no working Triton toolchain, an inductor bug)
            _failed.add(qtype.name)
            if len(_failed) >= FAILED_TYPES_LIMIT and not _off:
                _off.append(f"{len(_failed)} types failed to compile")
                logging.warning("ComfyUI-GGUF: exact compiled dequantization is off for this session "
                                f"({_off[0]}); the eager kernels give the same results")
            return f"compile failed: {type(e).__name__}: {e}"
        if not _same_bits(ref, got):
            return f"{kind} blocks differ from the eager kernel"
    return None


GATE = Gate("exact dequantization", _probe)
