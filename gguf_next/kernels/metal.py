# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Dequantization kernels written in Metal for Apple GPUs (MPS), with the bits of the eager kernels in dequant.py.

On MPS the eager kernels split each block into strided views (scale, quants), which MPS first copies into contiguous
buffers, then convert and multiply in further passes: several reads and writes of every weight per step, where a
BF16 model's weight goes straight into the matmul. These kernels read the GGUF blocks as they are stored and write
the fp16 weight in one pass, one thread per value.

Same bits: each value is computed with the operations of the eager kernel, in its precision. The quant is an exact
integer converted to half, multiplied by the block's fp16 scale in half precision, as `d * qs` does in dequant.py.

- Gate (dispatch.Gate): a (device, type) runs here only after a probe of sane, random and special-value blocks (inf,
  NaN, signed zero, subnormal and extreme scales) matched the eager kernel on that device bit for bit. If the shader
  doesn't compile (torch without torch.mps.compile_shader, an old macOS), MPS keeps the eager kernels.
- The kernels cover the native fp16 precision (no compute dtype, or float16). Other compute dtypes (the precise tier
  of compile_dequant, dequant_dtype) and the types without a kernel here use the eager kernels, or the compiled exact
  tier where it runs (dequant_compat.py).
- Under torch.compile (TorchCompileModel) the eager kernels are traced, as everywhere.
"""
import logging

import torch

from .dispatch import Gate, is_compiling
from .dequant_compat import _same_bits, probe_blocks

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

// the block's fp16 scale, stored little endian in its first two bytes
static inline half block_d(device const uchar* blk) {
    return as_type<half>(ushort(ushort(blk[0]) | (ushort(blk[1]) << 8)));
}

// Q8_0: 32 int8 quants after the scale (34 bytes)
kernel void gguf_q8_0(device half* out [[buffer(0)]],
                      device const uchar* blocks [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    device const uchar* blk = blocks + (i >> 5) * 34;
    const int q = int(as_type<char>(blk[2 + (i & 31)]));
    out[i] = block_d(blk) * half(q);
}

// Q4_0: 16 bytes of nibbles after the scale (18 bytes); values 0-15 are the low nibbles, 16-31 the high ones
kernel void gguf_q4_0(device half* out [[buffer(0)]],
                      device const uchar* blocks [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    device const uchar* blk = blocks + (i >> 5) * 18;
    const uint j = i & 31;
    const uint b = uint(blk[2 + (j & 15)]);
    const int q = int(j < 16 ? (b & 15u) : (b >> 4)) - 8;
    out[i] = block_d(blk) * half(q);
}

// Q5_0: 4 bytes of high bits (bit j for value j), then 16 bytes of nibbles as in Q4_0 (22 bytes)
kernel void gguf_q5_0(device half* out [[buffer(0)]],
                      device const uchar* blocks [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    device const uchar* blk = blocks + (i >> 5) * 22;
    const uint j = i & 31;
    const uint qh = uint(blk[2]) | (uint(blk[3]) << 8) | (uint(blk[4]) << 16) | (uint(blk[5]) << 24);
    const uint b = uint(blk[6 + (j & 15)]);
    const uint lo = j < 16 ? (b & 15u) : (b >> 4);
    const int q = int(lo | (((qh >> j) & 1u) << 4)) - 16;
    out[i] = block_d(blk) * half(q);
}
"""

KERNELS = {"Q8_0": "gguf_q8_0", "Q4_0": "gguf_q4_0", "Q5_0": "gguf_q5_0"}  # type name -> kernel in SOURCE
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


def run(name, blocks, block_size):
    """fp16 [n_blocks, block_size] from contiguous uint8 blocks [n_blocks, bytes per block] on an MPS device."""
    out = torch.empty((blocks.shape[0], block_size), dtype=torch.float16, device=blocks.device)
    getattr(_library(), KERNELS[name])(out, blocks, threads=[out.numel()])  # one thread per value, as inductor launches
    return out


def block_fn(qtype, fn, block_size, type_size, blocks, dtype):
    """The Metal kernel for this call (called as f(blocks)), or None: the other tiers."""
    name = getattr(qtype, "name", None)
    if is_compiling() or blocks.device.type != "mps" or name not in KERNELS:
        return None
    if dtype not in (None, torch.float16) or blocks.numel() == 0 or not blocks.is_contiguous():
        return None
    if _library() is None:
        return None
    if name not in _refs:
        _refs[name] = (fn, block_size, type_size)
    if not GATE.allowed(blocks.device, qtype):
        return None
    return lambda b: run(name, b, block_size)


def _probe(device, qtype):
    fn, block_size, type_size = _refs[qtype.name]
    for kind, n in (("sane", 67), ("random", 64), ("special", 131)):
        blocks = probe_blocks(qtype.name, type_size, kind, n).to(device)
        if not _same_bits(fn(blocks, block_size, type_size, None), run(qtype.name, blocks, block_size)):
            return f"{kind} blocks differ from the eager kernel"
    return None


GATE = Gate("Metal dequantization", _probe)
