# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
INT8 compute on Apple GPUs (kernels/int8.py has the math). torch multiplies INT8 matrices on MPS since 2.16
(torch._int_mm): with Metal's own matmul2d on macOS 26.2 and newer, which the M5's neural accelerators run, else in a
plain shader. The kernels here do the rest:

- gguf_rotated_max: the largest |value| of each rotated group of 256 activations, for a token's scale;
- gguf_rotated_codes: groups of 256 values, activations or weights, rotated and rounded to INT8. A weight is written
  transposed, one row per input: _int_mm's fast path wants both operands with their rows contiguous;
- gguf_scaled: the INT32 products times both scales, plus the bias, in the activations' dtype.

A weight becomes fp16 first, by the kernels of metal.py or the eager ones. Whether this beats float math depends on the
chip: before the M5 there is no fast INT8 product, so int8.py measures it on the device before it is used on its own
account. No torch headers, only metal_stdlib, as in metal.py. bf16 goes in and out as raw bits, so no chip needs to know
the type.
"""
import logging

import torch

GROUP = 256
CHUNK = 16 * 1024 * 1024  # INT32 products held at a time: 64 MB

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

static inline float value_at(device const ushort* x, ulong i, int bf16) {
    return bf16 ? as_type<float>(uint(x[i]) << 16) : float(as_type<half>(x[i]));
}

// a group times the rotation H, but back to front: H is four steps x -> sum(x) / 2 - x over the base-4 digits of the
// index, then a reversal
static inline void rotate(thread float* v) {
    for (uint s = 1; s < 256; s *= 4) {
        for (uint i = 0; i < 256; ++i) {
            if (((i / s) & 3) == 0) {
                const float h = (v[i] + v[i + s] + v[i + 2 * s] + v[i + 3 * s]) * 0.5f;
                v[i] = h - v[i];
                v[i + s] = h - v[i + s];
                v[i + 2 * s] = h - v[i + 2 * s];
                v[i + 3 * s] = h - v[i + 3 * s];
            }
        }
    }
}

// p: bf16 input, groups per row, rows, transposed output
kernel void gguf_rotated_max(device float* out [[buffer(0)]], device const ushort* x [[buffer(1)]],
                             constant int* p [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    float v[256];
    for (uint i = 0; i < 256; ++i) {
        v[i] = value_at(x, ulong(g) * 256 + i, p[0]);
    }
    rotate(v);
    float top = 0.0f;
    for (uint i = 0; i < 256; ++i) {
        top = max(top, fabs(v[i]));
    }
    out[g] = top;
}

kernel void gguf_rotated_codes(device char* out [[buffer(0)]], device const ushort* x [[buffer(1)]],
                               device const float* inv [[buffer(2)]], constant int* p [[buffer(3)]],
                               uint g [[thread_position_in_grid]]) {
    float v[256];
    for (uint i = 0; i < 256; ++i) {
        v[i] = value_at(x, ulong(g) * 256 + i, p[0]);
    }
    rotate(v);
    const uint row = g / uint(p[1]);
    const uint col = (g % uint(p[1])) * 256;
    for (uint i = 0; i < 256; ++i) {
        const char c = char(int(clamp(floor(v[255 - i] * inv[row] + 0.5f), -127.0f, 127.0f)));
        out[p[3] ? ulong(col + i) * uint(p[2]) + row : ulong(g) * 256 + i] = c;
    }
}

static inline ushort bf16_bits(float f) {  // round to nearest even; NaN stays NaN
    uint u = as_type<uint>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return ushort((u >> 16) | 0x40u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

// p: bf16 output, columns
kernel void gguf_scaled(device ushort* out [[buffer(0)]], device const int* acc [[buffer(1)]],
                        device const float* sx [[buffer(2)]], device const float* sw [[buffer(3)]],
                        device const float* bias [[buffer(4)]], constant int* p [[buffer(5)]],
                        uint i [[thread_position_in_grid]]) {
    const uint c = i % uint(p[1]);
    const float f = float(acc[i]) * (sx[i / uint(p[1])] * sw[c]) + bias[c];
    out[i] = p[0] ? bf16_bits(f) : as_type<ushort>(half(f));
}
"""

_lib = []  # [library] once compiled, [None] when it can't be
_params = {}


def unsupported():
    """Why this torch can't, or None."""
    if not hasattr(torch.mps, "compile_shader"):
        return "needs a torch with torch.mps.compile_shader on a Mac"
    has = getattr(torch._C, "_dispatch_has_kernel_for_dispatch_key", None)
    if has is None or not has("aten::_int_mm", "MPS"):
        return "needs torch 2.16 or newer on a Mac"
    return None


def _library():
    if not _lib:
        try:
            _lib.append(torch.mps.compile_shader(SOURCE))
        except Exception as e:
            logging.warning(f"ComfyUI-GGUF: the Metal INT8 kernels don't compile ({type(e).__name__}: {str(e)[:300]})")
            _lib.append(None)
    if _lib[0] is None:
        raise RuntimeError("the Metal INT8 kernels don't compile")
    return _lib[0]


def _ints(device, *values):
    """Small constants for a kernel, made once per device: every new one would be a copy to the GPU."""
    key = (str(device), values)
    if key not in _params:
        if len(_params) > 4096:
            _params.clear()
        _params[key] = torch.tensor(values, dtype=torch.int32, device=device)
    return _params[key]


def _raw(x):
    return x.contiguous().view(torch.int16)


def codes(x, inv_scale, transposed=False):
    """INT8 codes of the rows of x (fp16 or bf16, [rows, cols]), rotated: [rows, cols], or [cols, rows] transposed."""
    rows, cols = x.shape
    out = torch.empty((cols, rows) if transposed else (rows, cols), dtype=torch.int8, device=x.device)
    p = _ints(x.device, int(x.dtype == torch.bfloat16), cols // GROUP, rows, int(transposed))
    _library().gguf_rotated_codes(out, _raw(x), inv_scale, p, threads=[x.numel() // GROUP])
    return out


def token_scales(x):
    """fp32 [rows]: the largest |value| of each rotated row over 127 (1 for a row of zeros)."""
    rows, cols = x.shape
    top = torch.empty((rows, cols // GROUP), dtype=torch.float32, device=x.device)
    p = _ints(x.device, int(x.dtype == torch.bfloat16), cols // GROUP, rows, 0)
    _library().gguf_rotated_max(top, _raw(x), p, threads=[top.numel()])
    s = top.amax(1) / 127
    return torch.where(s > 0, s, torch.ones_like(s))


def linear(x, weight, scale, bias):
    """x · Wᵀ + bias from the transposed codes of the weight [cols, rows] and its row scales, some tokens at a time."""
    n = weight.shape[1]
    tokens = x.reshape(-1, x.shape[-1])
    out = torch.empty((tokens.shape[0], n), dtype=x.dtype, device=x.device)
    b = torch.zeros(n, dtype=torch.float32, device=x.device) if bias is None else bias.float().contiguous()
    p = _ints(x.device, int(x.dtype == torch.bfloat16), n)
    raw = out.view(torch.int16)
    step = max(64, CHUNK // n // 64 * 64)
    for at in range(0, tokens.shape[0], step):
        part = tokens[at:at + step]
        s = token_scales(part)
        acc = torch._int_mm(codes(part, 1 / s), weight)
        _library().gguf_scaled(raw[at:at + step], acc, s, scale, b, p, threads=[acc.numel()])
    return out.reshape(*x.shape[:-1], n)
