# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Dequantization kernels written in Metal for Apple GPUs (MPS), with the bits of the eager kernels in dequant.py.

On MPS the eager kernels split each block into strided views (scales, quants), which MPS first copies into contiguous
buffers, then shift, mask, convert and multiply in further passes: many reads and writes of every weight per step,
where a BF16 model's weight goes straight into the matmul. These kernels read the GGUF blocks as they are stored and
write the weight in one pass, one thread per value.

Same bits: each value is computed with the eager kernel's operations, in its order and precision. Quants and scales
are exact integers converted to half; every product and sum is one half-precision operation, rounded as eager rounds
it (contraction into fused multiply-adds is off). With a bfloat16 output, the half result is rounded to bfloat16 as
eager's .to(torch.bfloat16) rounds it, in the same kernel.

- Gate (dispatch.Gate): a (device, type, output) runs here only after a probe of sane, random and special-value
  blocks (inf, NaN, signed zero, subnormal and extreme scales) matched the eager kernel on that device bit for bit
  (a NaN counts as any other: which bits it carries through the cast to bfloat16 differs between Macs);
  a bfloat16 output that doesn't match falls back to the half kernel and eager's cast. If the shaders don't compile
  (torch without torch.mps.compile_shader), MPS keeps the eager kernels.
- The kernels cover the native fp16 precision (no compute dtype, or float16). Other compute dtypes (the precise tier
  of compile_dequant, dequant_dtype) and the types without a kernel here use the eager kernels.
- No torch headers: the source includes only metal_stdlib, so it compiles in builds that ship without them
  (ComfyUI Desktop's torch, where inductor's Metal kernels fail on c10/metal/utils.h).
- Under torch.compile (TorchCompileModel) the eager kernels are traced, as everywhere.
"""
import logging

import torch

from .dispatch import Gate, is_compiling
from .dequant_compat import _same_bits, probe_blocks

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

static inline half f16_at(device const uchar* p) {  // a little-endian fp16
    return as_type<half>(ushort(ushort(p[0]) | (ushort(p[1]) << 8)));
}

// .to(torch.bfloat16) of a half value: round to nearest even; NaN stays a quiet NaN with its sign
static inline ushort bf16_of(half h) {
    uint u = as_type<uint>(float(h));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return ushort((u >> 16) | 0x40u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

// ---- legacy quants: 32 values per block; values 0-15 take the low nibbles, 16-31 the high ones
static inline uint nibble(device const uchar* qs, uint j) {
    const uint b = uint(qs[j & 15]);
    return j < 16 ? (b & 15u) : (b >> 4);
}

static inline half q8_0(device const uchar* blocks, uint i) {  // d, 32 int8
    device const uchar* blk = blocks + (i >> 5) * 34;
    return f16_at(blk) * half(int(as_type<char>(blk[2 + (i & 31)])));
}

static inline half q4_0(device const uchar* blocks, uint i) {  // d, 16 nibble bytes
    device const uchar* blk = blocks + (i >> 5) * 18;
    return f16_at(blk) * half(int(nibble(blk + 2, i & 31)) - 8);
}

static inline half q4_1(device const uchar* blocks, uint i) {  // d, m, 16 nibble bytes
    device const uchar* blk = blocks + (i >> 5) * 20;
    const half dq = f16_at(blk) * half(nibble(blk + 4, i & 31));
    return dq + f16_at(blk + 2);
}

static inline uint q5_hi(device const uchar* qh, uint j) {  // bit j of 4 little-endian bytes
    return (uint(qh[j >> 3]) >> (j & 7)) & 1u;
}

static inline half q5_0(device const uchar* blocks, uint i) {  // d, qh, 16 nibble bytes
    device const uchar* blk = blocks + (i >> 5) * 22;
    const uint j = i & 31;
    return f16_at(blk) * half(int(nibble(blk + 6, j) | (q5_hi(blk + 2, j) << 4)) - 16);
}

static inline half q5_1(device const uchar* blocks, uint i) {  // d, m, qh, 16 nibble bytes
    device const uchar* blk = blocks + (i >> 5) * 24;
    const uint j = i & 31;
    const half dq = f16_at(blk) * half(nibble(blk + 8, j) | (q5_hi(blk + 4, j) << 4));
    return dq + f16_at(blk + 2);
}

// ---- K-quants: 256 values per block
static inline uint k_scale(device const uchar* s, uint k) {  // get_scale_min's sc for sub-block k
    return k < 4 ? (uint(s[k]) & 63u) : ((uint(s[k + 4]) & 15u) | ((uint(s[k - 4]) >> 2) & 48u));
}

static inline uint k_min(device const uchar* s, uint k) {  // get_scale_min's min for sub-block k
    return k < 4 ? (uint(s[k + 4]) & 63u) : ((uint(s[k + 4]) >> 4) | ((uint(s[k]) >> 2) & 48u));
}

static inline half q2_k(device const uchar* blocks, uint i) {  // scales[16], qs[64], d, dmin
    device const uchar* blk = blocks + (i >> 8) * 84;
    const uint r = i & 255;
    const uint sc = uint(blk[r >> 4]);
    const half dl = f16_at(blk + 80) * half(sc & 15u);
    const half ml = f16_at(blk + 82) * half(sc >> 4);
    const uint q = (uint(blk[16 + (r >> 7) * 32 + (r & 31)]) >> (2 * ((r >> 5) & 3))) & 3u;
    const half v = dl * half(q);
    return v - ml;
}

static inline half q3_k(device const uchar* blocks, uint i) {  // hmask[32], qs[64], scales[12], d
    device const uchar* blk = blocks + (i >> 8) * 110;
    const uint r = i & 255;
    const uint j = r >> 4;
    const uint lo = j < 8 ? (uint(blk[96 + j]) & 15u) : ((uint(blk[88 + j]) >> 4) & 15u);
    const uint hi = (uint(blk[104 + (j & 3)]) >> (2 * (j >> 2))) & 3u;
    const half dl = f16_at(blk + 108) * half(int(lo | (hi << 4)) - 32);
    const int ql = int((uint(blk[32 + (r >> 7) * 32 + (r & 31)]) >> (2 * ((r >> 5) & 3))) & 3u);
    const int qh = int(((uint(blk[r & 31]) >> (r >> 5)) & 1u) ^ 1u);
    return dl * half(ql - (qh << 2));
}

static inline half q4_k(device const uchar* blocks, uint i) {  // d, dmin, scales[12], qs[128]
    device const uchar* blk = blocks + (i >> 8) * 144;
    const uint r = i & 255;
    const uint k = r >> 5;
    const half d = f16_at(blk) * half(k_scale(blk + 4, k));
    const half dm = f16_at(blk + 2) * half(k_min(blk + 4, k));
    const uint q = (uint(blk[16 + (k >> 1) * 32 + (r & 31)]) >> ((k & 1) * 4)) & 15u;
    const half v = d * half(q);
    return v - dm;
}

static inline half q5_k(device const uchar* blocks, uint i) {  // d, dmin, scales[12], qh[32], qs[128]
    device const uchar* blk = blocks + (i >> 8) * 176;
    const uint r = i & 255;
    const uint k = r >> 5;
    const half d = f16_at(blk) * half(k_scale(blk + 4, k));
    const half dm = f16_at(blk + 2) * half(k_min(blk + 4, k));
    const uint ql = (uint(blk[48 + (k >> 1) * 32 + (r & 31)]) >> ((k & 1) * 4)) & 15u;
    const uint qh = (uint(blk[16 + (r & 31)]) >> k) & 1u;
    const half v = d * half(ql | (qh << 4));
    return v - dm;
}

static inline half q6_k(device const uchar* blocks, uint i) {  // ql[128], qh[64], scales[16] (int8), d
    device const uchar* blk = blocks + (i >> 8) * 210;
    const uint r = i & 255;
    const uint ql = (uint(blk[(r >> 7) * 64 + (r & 63)]) >> (((r >> 6) & 1) * 4)) & 15u;
    const uint qh = (uint(blk[128 + (r >> 7) * 32 + (r & 31)]) >> (2 * ((r >> 5) & 3))) & 3u;
    const half d = f16_at(blk + 208) * half(int(as_type<char>(blk[192 + (r >> 4)])));
    return d * half(int(ql | (qh << 4)) - 32);
}

#define GGUF_KERNELS(T) \
kernel void gguf_##T##_f16(device half* out [[buffer(0)]], device const uchar* blocks [[buffer(1)]], \
                           uint i [[thread_position_in_grid]]) { out[i] = T(blocks, i); } \
kernel void gguf_##T##_bf16(device ushort* out [[buffer(0)]], device const uchar* blocks [[buffer(1)]], \
                            uint i [[thread_position_in_grid]]) { out[i] = bf16_of(T(blocks, i)); }

GGUF_KERNELS(q8_0)
GGUF_KERNELS(q4_0)
GGUF_KERNELS(q4_1)
GGUF_KERNELS(q5_0)
GGUF_KERNELS(q5_1)
GGUF_KERNELS(q2_k)
GGUF_KERNELS(q3_k)
GGUF_KERNELS(q4_k)
GGUF_KERNELS(q5_k)
GGUF_KERNELS(q6_k)
"""

TYPES = ("Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K")  # types with a kernel
OUTPUTS = {"f16": torch.float16, "bf16": torch.bfloat16}  # kernel suffix -> output dtype
_lib = []  # [library] once compiled, [None] when it can't be
_refs = {}  # type name -> (eager block function, elements per block, bytes per block)


def _library():
    if not _lib:
        try:
            _lib.append(torch.mps.compile_shader(SOURCE))
        except Exception as e:  # torch before compile_shader, a Metal compiler error
            logging.warning(f"ComfyUI-GGUF: the Metal dequantization kernels are off ({type(e).__name__}: "
                            f"{str(e)[:300]}); using the reference ops, same results")
            _lib.append(None)
    return _lib[0]


def run(name, blocks, block_size, out="f16"):
    """[n_blocks, block_size] in OUTPUTS[out] from contiguous uint8 blocks [n_blocks, bytes per block] on MPS."""
    result = torch.empty((blocks.shape[0], block_size), dtype=OUTPUTS[out], device=blocks.device)
    kernel = getattr(_library(), f"gguf_{name.lower()}_{out}")
    kernel(result, blocks, threads=[result.numel()])  # one thread per value, as inductor launches its kernels
    return result


def block_fn(qtype, fn, block_size, type_size, blocks, dtype, out_dtype):
    """The Metal kernel for this call, called as f(blocks) and returning the weight in out_dtype (None: fp16), or
    None: the other tiers."""
    name = getattr(qtype, "name", None)
    if is_compiling() or blocks.device.type != "mps" or name not in TYPES:
        return None
    if dtype not in (None, torch.float16) or blocks.numel() == 0 or not blocks.is_contiguous():
        return None
    if _library() is None:
        return None
    if name not in _refs:
        _refs[name] = (fn, block_size, type_size)
    if out_dtype == torch.bfloat16 and GATE.allowed(blocks.device, qtype, "bf16"):
        return lambda b: run(name, b, block_size, "bf16")
    if not GATE.allowed(blocks.device, qtype, "f16"):
        return None
    if out_dtype in (None, torch.float16):
        return lambda b: run(name, b, block_size)
    return lambda b: run(name, b, block_size).to(out_dtype)


def disable(device, qtype, reason=""):
    """A launch failed after the probe passed: the reference for this type from now on."""
    for out in OUTPUTS:
        GATE.disable(device, qtype, out, reason=reason)


def same(a, b):
    """Bit for bit, except that two NaNs are the same."""
    nan = a.isnan() & b.isnan()
    return a.dtype == b.dtype and _same_bits(a.masked_fill(nan, 0), b.masked_fill(nan, 0))


def _probe(device, qtype, out):
    fn, block_size, type_size = _refs[qtype.name]
    for kind, n in (("sane", 67), ("random", 64), ("special", 131)):
        blocks = probe_blocks(qtype.name, type_size, kind, n).to(device)
        ref = fn(blocks, block_size, type_size, None)
        if out != "f16":
            ref = ref.to(OUTPUTS[out])
        if not same(ref, run(qtype.name, blocks, block_size, out)):
            return f"{kind} blocks differ from the eager kernel"
    return None


GATE = Gate("Metal dequantization", _probe)
