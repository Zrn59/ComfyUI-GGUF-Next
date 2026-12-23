# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
INT8 compute for GGUF weights: the GGUF loaders' default for diffusion models (GGUF Backend Options, compute). Its
results differ from float math.

The weight stays packed in memory as the file stores it. For each layer call one kernel turns its blocks into INT8 with
one scale per row, and comfy_kitchen's int8_linear multiplies it with activations it quantizes on the fly:

    W ≈ diag(s) · W8 · H        x · Wᵀ ≈ (x · H)₈ · W8ᵀ · diag(s · sₓ)

H is ComfyUI's ConvRot rotation (dequant.regular_hadamard, 256 values per group). It spreads outliers over a group, so
one scale per row loses less. The row scales s depend only on the weight and are computed once per layer.

- The rotation inside the kernel: the 4x4 block of H is h4 / 2 = P · (J / 2 - I), with J all ones and P the reversal.
  Over the four base-4 digits of the index in a group, each step is x -> sum(x) / 2 - x, and the four reversals
  together store the group back to front. A K-quant block is 256 values, one group.
- Types with a decoder in the kernel (FUSED) take one pass over the blocks. The others are dequantized to fp16 by the
  usual kernels first ("dense").
- Without Triton (Windows, mostly), or where its kernels fail, comfy_kitchen's own quantizer turns the dequantized
  weight into INT8 ("kitchen").
- Gate (dispatch.Gate): a (device, type) runs only after its codes matched the same steps in plain torch on that
  device, and int8_linear came out close to the float product. Otherwise the layer computes in float.
- Every layer is also checked on the model's own activations at its first call (layer_error): a layer that is further
  off than the option int8_max_error allows computes in float from then on.
- comfy_kitchen has the product for NVIDIA GPUs and, on ROCm, for AMD's with matrix cores (RDNA3 and RDNA4: RX 7000 and
  9000). RDNA4 gets no fp32 matrix products from here (rotation.py), and not the comfy_kitchen versions whose product
  is now and then wrong there (AMD_FAULTY).
- As the default ("auto"), a GPU also has to prove that INT8 is AUTO_GAIN times as fast as float math there (gain), with
  the unpacking counted on both sides: the ratio of INT8 to fp16 throughput differs from chip to chip (2x on RTX 30xx
  and RX 9000, 1x on RX 7000, none on a GTX 16xx).
- On Apple GPUs torch multiplies (metal_int8.py).
- On the CPU, oneDNN multiplies (AVX-512 VNNI, AVX-VNNI, AMX, whichever it finds). Unpacking a layer costs more there
  than the product, so the INT8 weight is kept in RAM, in oneDNN's layout: one byte per value, as long as RAM_FLOOR
  (as the default, AUTO_SPARE) stays free. Whether INT8 pays off on a CPU is measured, not read from its feature flags.
"""
import functools
import importlib.metadata
import logging
import re
import statistics
import threading
import time

import torch

from . import metal_int8
from .dispatch import HAS_TRITON, Gate, is_compiling, is_oom  # noqa: F401 - is_compiling is read by ops.py
from .rotation import fp32_products_crash, rotate

try:
    import comfy_kitchen
except ImportError:
    comfy_kitchen = None

GROUP = 256
FUSED = ("Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K")  # decoded inside the kernel
CONVROT = ("INT8_CR", "INT4_CR")  # molbal's ConvRot types: the file holds rotated codes with one scale per row
MIN_CAPABILITY = (7, 5)  # INT8 tensor cores: RTX 20xx and newer
AUTO_GAIN = 1.15  # as the default, INT8 has to be this much faster than float math on a GPU
AMD_FAULTY = ((0, 2, 42), (0, 2, 44))  # comfy_kitchen from, up to: wrong INT8 products on RDNA4 (its #380 and #399)
MIN_TOKENS = 64  # a layer called with fewer rows of activations (modulation) gains nothing
GROUPS, WARPS = 8, 2  # groups per program and warps per program: the fastest for every type on an RTX 3050
SCALE_CHUNK = 4 * 1024 * 1024  # values rotated per step while the row scales are computed
CHECK_TOKENS = 512  # rows of activations the check of a layer looks at
CPU_ENGINE = "onednn"
CPU_GAIN = 1.3  # INT8 has to be this much faster than fp32 on a CPU to be used there
RAM_FLOOR = 2 * 1024 ** 3  # RAM the kept INT8 weights leave free
AUTO_SPARE = 0.25  # as the default, without having been asked for: a quarter of all RAM
PROBE_TOKENS = 200  # rows of activations in the probe: not a multiple of any kernel's tile
MAX_ERROR = 0.05  # int8_linear against the float product on the probe's random data
_kernel = None
_engine_lock = threading.Lock()


class LayerState:
    """What a layer keeps for INT8 compute: its row scales on a device, on the CPU the packed weight, and how far its
    INT8 output was off at the first call (None before it)."""
    __slots__ = ("device", "scale", "inv_scale", "packed", "error")

    def __init__(self, device):
        self.device, self.scale, self.inv_scale, self.packed, self.error = device, None, None, None, None


class ScaleStore:
    """The row scales of a model's layers in one GPU allocation. They are made during the first step, among activations
    that come and go: as small tensors of their own they each kept a 32 MB piece of torch's pool from being given back,
    also after the model was unloaded (14 MB of scales held 1.3 GB on a 4 GB card)."""

    def __init__(self, rows):
        self.rows, self.used, self.data = int(rows), 0, None

    def __deepcopy__(self, memo):
        return ScaleStore(self.rows)

    def keep(self, scale):
        """(scale, 1 / scale), stored."""
        n = scale.numel()
        if self.data is None or self.data.device != scale.device or self.used + n > self.data.shape[1]:
            with torch.inference_mode(False):
                self.data, self.used = torch.empty((2, max(self.rows, n)), dtype=torch.float32, device=scale.device), 0
        kept = self.data[:, self.used:self.used + n]
        self.used += n
        kept[0] = scale
        torch.div(1, scale, out=kept[1])
        return kept[0], kept[1]


def _build():
    global _kernel
    if _kernel is None:
        import triton
        import triton.language as tl

        @triton.jit
        def rotate_quantize_kernel(u8, i8, i16, f16, inv_ptr, out_ptr, groups_per_row, n_groups, G: tl.constexpr,
                                   TYPE: tl.constexpr):
            # every byte of a block is loaded once and split into its values inside the kernel
            g = tl.program_id(0).to(tl.int64) * G + tl.arange(0, G)
            i = tl.arange(0, 256)[None, :]
            m = g < n_groups
            g2, m2 = g[:, None], m[:, None]
            g3, m3 = g[:, None, None], m[:, None, None]
            if TYPE == "dense":
                x = tl.load(f16 + g2 * 256 + i, mask=m2, other=0.0).to(tl.float32)
            elif TYPE == "Q8_0":  # d, 32 int8
                b = g3 * 8 + tl.arange(0, 8)[None, :, None]
                d = tl.load(f16 + b * 17, mask=m3, other=0.0).to(tl.float32)
                q = tl.load(i16 + b * 17 + 1 + tl.arange(0, 16)[None, None, :], mask=m3, other=0).to(tl.int32)
                q = (q[:, :, :, None] << (24 - tl.arange(0, 2) * 8)[None, None, None, :]) >> 24  # sign-extended bytes
                x = d * tl.reshape(q, (G, 8, 32))
            elif TYPE == "Q4_0" or TYPE == "Q4_1" or TYPE == "Q5_0" or TYPE == "Q5_1":
                # d, the min m of Q4_1 / Q5_1, 4 bytes of high bits of Q5_0 / Q5_1, then 16 bytes: values 0-15 in
                # the low nibbles, 16-31 in the high ones
                if TYPE == "Q4_0":
                    words = 9
                    first = 2
                elif TYPE == "Q4_1":
                    words = 10
                    first = 4
                elif TYPE == "Q5_0":
                    words = 11
                    first = 6
                else:
                    words = 12
                    first = 8
                b = g3 * 8 + tl.arange(0, 8)[None, :, None]
                d = tl.load(f16 + b * words, mask=m3, other=0.0).to(tl.float32)
                q = tl.load(u8 + b * (words * 2) + first + tl.arange(0, 16)[None, None, :], mask=m3, other=0).to(tl.int32)
                q = (q[:, :, None, :] >> (tl.arange(0, 2) * 4)[None, None, :, None]) & 15
                q = tl.reshape(q, (G, 8, 32))
                if TYPE == "Q5_0" or TYPE == "Q5_1":
                    qh = tl.load(u8 + b * (words * 2) + (first - 4) + tl.arange(0, 4)[None, None, :], mask=m3, other=0).to(tl.int32)
                    qh = (qh[:, :, :, None] >> tl.arange(0, 8)[None, None, None, :]) & 1
                    q = q | (tl.reshape(qh, (G, 8, 32)) << 4)
                if TYPE == "Q4_0":
                    x = d * (q - 8)
                elif TYPE == "Q5_0":
                    x = d * (q - 16)
                else:
                    x = d * q + tl.load(f16 + b * words + 1, mask=m3, other=0.0).to(tl.float32)
            elif TYPE == "Q2_K":  # scales[16]: scale | min << 4, qs[64], d, dmin
                b = g2 * 84
                sm = tl.load(u8 + b + tl.arange(0, 16)[None, :], mask=m2, other=0).to(tl.int32)
                q = tl.load(u8 + b + 16 + tl.arange(0, 64)[None, :], mask=m2, other=0).to(tl.int32)
                q = (tl.reshape(q, (G, 2, 1, 32)) >> (tl.arange(0, 4) * 2)[None, None, :, None]) & 3
                d = tl.load(f16 + g * 42 + 40, mask=m, other=0.0).to(tl.float32)[:, None]
                dmin = tl.load(f16 + g * 42 + 41, mask=m, other=0.0).to(tl.float32)[:, None]
                x = (d * (sm & 15))[:, :, None] * tl.reshape(q, (G, 16, 16)) - (dmin * (sm >> 4))[:, :, None]
            elif TYPE == "Q3_K":  # hmask[32], qs[64], scales[12]: 4 low bits, then 2 high bits of 16 scales, d
                b = g2 * 110
                ql = tl.load(u8 + b + 32 + tl.arange(0, 64)[None, :], mask=m2, other=0).to(tl.int32)
                ql = (tl.reshape(ql, (G, 2, 1, 32)) >> (tl.arange(0, 4) * 2)[None, None, :, None]) & 3
                qh = tl.load(u8 + b + tl.arange(0, 32)[None, :], mask=m2, other=0).to(tl.int32)
                qh = ((qh[:, None, :] >> tl.arange(0, 8)[None, :, None]) & 1) ^ 1
                q = tl.reshape(ql, (G, 16, 16)) - (tl.reshape(qh, (G, 16, 16)) << 2)
                k = tl.arange(0, 16)[None, :]
                lo = (tl.load(u8 + b + 96 + (k & 7), mask=m2, other=0).to(tl.int32) >> ((k >> 3) * 4)) & 15
                hi = (tl.load(u8 + b + 104 + (k & 3), mask=m2, other=0).to(tl.int32) >> ((k >> 2) * 2)) & 3
                d = tl.load(f16 + g * 55 + 54, mask=m, other=0.0).to(tl.float32)[:, None]
                x = (d * ((lo | (hi << 4)) - 32))[:, :, None] * q
            elif TYPE == "Q6_K":  # ql[128], qh[64], scales[16] (int8), d
                b = g2 * 210
                ql = tl.load(u8 + b + tl.arange(0, 128)[None, :], mask=m2, other=0).to(tl.int32)
                ql = (tl.reshape(ql, (G, 2, 1, 64)) >> (tl.arange(0, 2) * 4)[None, None, :, None]) & 15
                qh = tl.load(u8 + b + 128 + tl.arange(0, 64)[None, :], mask=m2, other=0).to(tl.int32)
                qh = (tl.reshape(qh, (G, 2, 1, 32)) >> (tl.arange(0, 4) * 2)[None, None, :, None]) & 3
                q = (tl.reshape(ql, (G, 16, 16)) | (tl.reshape(qh, (G, 16, 16)) << 4)) - 32
                d = tl.load(f16 + g * 105 + 104, mask=m, other=0.0).to(tl.float32)[:, None]
                x = (d * tl.load(i8 + b + 192 + tl.arange(0, 16)[None, :], mask=m2, other=0))[:, :, None] * q
            else:  # Q4_K: d, dmin, scales[12], qs[128]; Q5_K: d, dmin, scales[12], qh[32], qs[128]
                if TYPE == "Q5_K":
                    words = 88
                    first = 48
                else:
                    words = 72
                    first = 16
                b = g2 * (words * 2)
                q = tl.load(u8 + b + first + tl.arange(0, 128)[None, :], mask=m2, other=0).to(tl.int32)
                q = (tl.reshape(q, (G, 4, 1, 32)) >> (tl.arange(0, 2) * 4)[None, None, :, None]) & 15
                q = tl.reshape(q, (G, 8, 32))
                if TYPE == "Q5_K":
                    qh = tl.load(u8 + b + 16 + tl.arange(0, 32)[None, :], mask=m2, other=0).to(tl.int32)
                    q = q | (((qh[:, None, :] >> tl.arange(0, 8)[None, :, None]) & 1) << 4)
                # get_scale_min: 6-bit scales and mins of 8 sub-blocks, the high four's low bits in the last 4 bytes
                k = tl.arange(0, 8)[None, :]
                s_lo = tl.load(u8 + b + 4 + (k & 3), mask=m2, other=0).to(tl.int32)
                m_lo = tl.load(u8 + b + 8 + (k & 3), mask=m2, other=0).to(tl.int32)
                both = tl.load(u8 + b + 12 + (k & 3), mask=m2, other=0).to(tl.int32)
                sc = tl.where(k < 4, s_lo & 63, (both & 15) | ((s_lo >> 2) & 48))
                mn = tl.where(k < 4, m_lo & 63, (both >> 4) | ((m_lo >> 2) & 48))
                d = tl.load(f16 + g * words, mask=m, other=0.0).to(tl.float32)[:, None]
                dmin = tl.load(f16 + g * words + 1, mask=m, other=0.0).to(tl.float32)[:, None]
                x = (d * sc)[:, :, None] * q - (dmin * mn)[:, :, None]
            x = tl.reshape(x, (G, 4, 4, 4, 4))
            x = tl.sum(x, axis=1, keep_dims=True) * 0.5 - x
            x = tl.sum(x, axis=2, keep_dims=True) * 0.5 - x
            x = tl.sum(x, axis=3, keep_dims=True) * 0.5 - x
            x = tl.sum(x, axis=4, keep_dims=True) * 0.5 - x
            x = tl.reshape(x, (G, 256))
            inv = tl.load(inv_ptr + g // groups_per_row, mask=m, other=0.0)[:, None]
            c = tl.minimum(tl.maximum(tl.floor(x * inv + 0.5), -127.0), 127.0).to(tl.int8)
            tl.store(out_ptr + g2 * 256 + (255 - i), c, mask=m2)

        @triton.jit
        def unpack4_kernel(u8, out_ptr, n, BLOCK: tl.constexpr):
            offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            v = tl.load(u8 + offs, mask=m, other=0).to(tl.int32)
            tl.store(out_ptr + offs * 2, ((v << 28) >> 28).to(tl.int8), mask=m)  # even columns: the low nibble
            tl.store(out_ptr + offs * 2 + 1, ((v << 24) >> 28).to(tl.int8), mask=m)

        _kernel = (rotate_quantize_kernel, triton.cdiv, unpack4_kernel)
    return _kernel


def kinds_of(name, device):
    """The ways a quantized weight of this type can become INT8 on a device, the best first: its own name for a type the
    kernel decodes or whose codes are used as stored; "dense" and "kitchen", through fp16; "cpu" there."""
    if device.type == "cpu":
        return ("cpu",)
    if device.type != "cuda":
        return ("dense",)
    if name == "INT8_CR":
        return (name,)
    return ((name if name in FUSED + CONVROT else "dense",) if HAS_TRITON else ()) + ("kitchen",)


def multiply(x, source, kind, shape, scale, inv_scale, bias):
    """x · Wᵀ + bias on a GPU. source: as in rotate_quantize; the fp16 weight with kind "kitchen", which finds the row
    scales itself."""
    if x.device.type == "mps":
        return metal_int8.linear(x, metal_int8.codes(source, inv_scale, transposed=True), scale, bias)
    if kind == "kitchen":
        return linear(x, *kitchen_quantize(source), bias)
    return linear(x, rotate_quantize(source, kind, shape, inv_scale), scale, bias)


def kitchen_quantize(weight):
    """(codes, row scales) of an fp16 weight by comfy_kitchen's own rotating quantizer."""
    args = {"weight": weight, "group_size": GROUP, "stochastic_rounding": 0}
    codes, scale = comfy_kitchen.registry.get_implementation("quantize_int8_convrot_weight", kwargs=args)(**args)
    return codes, scale.reshape(-1)


def rotate_quantize(source, kind, shape, inv_scale):
    """INT8 [rows, cols] codes of the rotated weight. source: contiguous uint8 GGUF blocks of a type in FUSED, or the
    weight itself in fp16 with kind "dense"; inv_scale: fp32 [rows], one over the row scales."""
    kernel, cdiv, _ = _build()
    out = torch.empty(shape, dtype=torch.int8, device=source.device)
    groups = out.numel() // GROUP
    dense = kind == "dense"
    source = source.reshape(-1)
    u8 = source.view(torch.uint8) if dense else source
    f16 = source if dense else source.view(torch.float16)
    kernel[(cdiv(groups, GROUPS),)](u8, u8.view(torch.int8), u8.view(torch.int16), f16, inv_scale, out, shape[1] // GROUP, groups, G=GROUPS,
                                    TYPE=kind, num_warps=WARPS)
    return out


def unpack4(source, shape):
    """INT8 [rows, cols] codes from the INT4_CR nibbles [rows, cols / 2]."""
    _, cdiv, kernel = _build()
    source = source.reshape(-1).view(torch.uint8)
    out = torch.empty(shape, dtype=torch.int8, device=source.device)
    kernel[(cdiv(source.numel(), 1024),)](source, out, source.numel(), BLOCK=1024)
    return out


def rotated(weight):
    """weight [rows, cols] in fp32 times H, group by group."""
    return rotate(weight.float(), GROUP)


def float_product(x, weight):
    """x · Wᵀ in fp32, to compare with; in bf16 where fp32 products crash."""
    dtype = torch.bfloat16 if fp32_products_crash(x.device) else torch.float32
    return torch.nn.functional.linear(x.to(dtype), weight.to(dtype)).float()


def _chunks(weight):
    """A weight some rows at a time: a tensor, or an iterable of its row chunks as it is."""
    return weight.split(chunk_rows(weight.shape[1])) if isinstance(weight, torch.Tensor) else weight


def chunk_rows(cols):
    return max(1, SCALE_CHUNK // cols)


def row_scales(weight):
    """fp32 [rows]: the largest |value| of each rotated row over 127 (1 for a row of zeros). weight: a tensor or its
    row chunks."""
    s = torch.cat([rotated(w).abs().amax(1) for w in _chunks(weight)]) / 127
    return torch.where(s > 0, s, torch.ones_like(s))


def linear(x, codes, scale, bias, group=GROUP):
    return comfy_kitchen.int8_linear(x, codes, scale[:, None], bias, out_dtype=x.dtype, convrot=bool(group),
                                     convrot_groupsize=group or GROUP)


def _probe_with(dequantize, blocks_of):
    """The Gate's probe. dequantize(type name, blocks, shape): the weight in fp16; blocks_of(type name, n blocks):
    probe blocks. They come from dequant.py, which imports this package."""
    def probe(device, kind):
        reason = unsupported(device)
        if reason:
            return reason
        if device.type == "cpu":
            return _probe_cpu()
        shape = (96, 4 * GROUP)  # with PROBE_TOKENS: enough for the kernel comfy_kitchen has for large layers on RDNA4
        if kind == "kitchen" or device.type == "mps":
            return plain_product(device, kind, shape)
        gen = torch.Generator().manual_seed(7)
        if kind == "dense":
            source = weight = (torch.randn(shape, generator=gen) * 0.02).to(device, torch.float16)
        elif kind in CONVROT:
            top = 128 if kind == "INT8_CR" else 8
            want = torch.randint(1 - top, top, shape, generator=gen).to(device, torch.int8)
            scale = (torch.rand(shape[0], generator=gen) * 0.02 + 0.001).to(device)
            weight = rotated(want * scale[:, None])
            nibbles = want.view(torch.uint8) & 15
            codes = want if kind == "INT8_CR" else unpack4(nibbles[:, ::2].contiguous() | (nibbles[:, 1::2] << 4), shape)
            if not torch.equal(codes, want):
                return "codes differ from the reference"
            return product(device, weight, codes, scale, gen)
        else:
            source = blocks_of(kind, shape[0] * shape[1]).to(device)
            weight = dequantize(kind, source, shape)
        scale = row_scales(weight)
        codes = rotate_quantize(source, kind, shape, 1 / scale)
        want = (rotated(weight) / scale[:, None]).round().clamp(-127, 127)
        off = (codes.float() - want).abs()
        # the kernel keeps the block's arithmetic in fp32 where the eager one rounds to fp16: codes next to a
        # rounding boundary may move by one
        if off.max() > 1 or (off > 0).float().mean() > 0.05:
            return f"codes differ from the reference by up to {int(off.max())}, {float((off > 0).float().mean()):.1%} of them"
        return product(device, weight, codes, scale, gen)

    def product(device, weight, codes, scale, gen):
        x = torch.randn((PROBE_TOKENS, weight.shape[1]), generator=gen).to(device, torch.bfloat16)
        return off(linear(x, codes, scale, None), x, weight)

    def plain_product(device, kind, shape):
        """multiply() as a whole, where the codes aren't Triton's: on random values, in both dtypes, with a bias."""
        gen = torch.Generator().manual_seed(7)
        weight = (torch.randn(shape, generator=gen) * 0.02).to(device, torch.float16)
        weight[:, 3] *= 20
        weight[1] = 0
        bias = torch.linspace(-1, 1, shape[0]).to(device)
        scale = row_scales(weight)
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.randn((PROBE_TOKENS, shape[1]), generator=gen).to(device, dtype)
            x[5] = 0
            reason = off(multiply(x, weight, kind, shape, scale, 1 / scale, bias.to(dtype)), x, weight, bias.to(dtype))
            if reason:
                return reason
        return None

    def off(out, x, weight, bias=None):
        ref = float_product(x, weight)
        if bias is not None:
            out = out.float() - bias.float()
        err = float((out.float() - ref).norm() / ref.norm())
        return None if err < MAX_ERROR else f"the INT8 product is {err:.1%} off the float one"
    return probe


class Gain:
    """How many times as fast as float math INT8 compute is on a GPU, unpacking the weight included on both sides, for
    the default to decide by. Measured once per device and kind, on a layer of a usual size, in turns so that a rising
    clock or another program's load hits both."""
    ROWS, COLS, TOKENS, ROUNDS = 2048, 2048, 2048, 7

    def __init__(self, dequantize, blocks_of):
        self._dequantize, self._blocks_of = dequantize, blocks_of
        self._state, self._lock = {}, threading.Lock()

    def enough(self, device, kind, name):
        """kind: one of kinds_of(name, device)."""
        key = (str(device), kind)
        gain = self._state.get(key)
        if gain is None:
            with self._lock:
                gain = self._state.get(key)
                if gain is None:
                    try:
                        gain = self.measure(device, kind, name if name in FUSED else "Q4_K")
                    except Exception as e:
                        if is_oom(e):
                            return False  # not measured: float now, another try at the next layer
                        logging.info(f"ComfyUI-GGUF: INT8 compute couldn't be timed on {device} ({type(e).__name__}: {str(e)[:200]})")
                        gain = 0.0
                    self._state[key] = gain
                    what = "weights unpacked to fp16" if kind in ("dense", "kitchen") else kind
                    logging.info(f"ComfyUI-GGUF: INT8 compute is {gain:.2f} times as fast as float on {device} for {what}"
                                 + ("" if gain >= AUTO_GAIN else "; staying with float (compute = int8 in GGUF Backend "
                                    "Options uses it anyway)"))
        return gain >= AUTO_GAIN

    def measure(self, device, kind, name):
        shape = (self.ROWS, self.COLS)
        blocks = self._blocks_of(name, shape[0] * shape[1]).to(device)
        x = (torch.randn(self.TOKENS, shape[1], generator=torch.Generator().manual_seed(1))).to(device, torch.float16)
        weight = self._dequantize(name, blocks, shape)
        scale = row_scales(weight)
        inv = 1 / scale
        if kind in CONVROT:  # used as stored: the values don't matter
            stored = torch.zeros((shape[0], shape[1] if kind == "INT8_CR" else shape[1] // 2), dtype=torch.int8, device=device)

        def int8():
            if kind == "INT8_CR":
                return linear(x, stored, scale, None)
            if kind == "INT4_CR":
                return linear(x, unpack4(stored, shape), scale, None)
            return multiply(x, self._dequantize(name, blocks, shape) if kind in ("dense", "kitchen") else blocks, kind, shape, scale, inv, None)

        def in_float():
            return torch.nn.functional.linear(x, self._dequantize(name, blocks, shape))
        sync = torch.mps.synchronize if device.type == "mps" else functools.partial(torch.cuda.synchronize, device)
        times = ([], [])
        for i in range(self.ROUNDS + 2):
            for f, t in zip((in_float, int8), times):
                sync()
                start = time.perf_counter()
                for _ in range(2):
                    f()
                sync()
                if i >= 2:  # the first ones compile and wake the GPU
                    t.append(time.perf_counter() - start)
        return statistics.median(times[0]) / statistics.median(times[1])

    def state(self):
        return dict(self._state)


def layer_error(x, out, weight, bias):
    """The INT8 output against the float product of the dequantized weight, relative, on up to CHECK_TOKENS tokens
    spread over the input. weight: a tensor or its row chunks. Not in fp16, some rows of the weight at a time: activations
    can be beyond fp16's range (MiniMax H3), and a whole large weight may not fit in VRAM."""
    x = x.reshape(-1, x.shape[-1])
    step = max(1, x.shape[0] // CHECK_TOKENS)
    xs = x[::step]
    ref = torch.cat([float_product(xs, w) for w in _chunks(weight)], dim=1)
    got = out.reshape(-1, out.shape[-1])[::step].float()
    if bias is not None:
        got = got - bias.float()
    return float((got - ref).norm() / ref.norm().clamp_min(1e-12))


# ------------------------------------------------------------------------------------------------------------- the CPU
def pack_cpu(weight, scale):
    """The rotated INT8 weight in oneDNN's layout. weight: fp32 on the CPU."""
    w = torch.quantize_per_channel(rotated(weight), scale.double(), torch.zeros(len(scale), dtype=torch.long), 0,
                                   torch.qint8)
    with _engine_lock:  # the engine is a process-wide setting; the packed weight remembers its own
        before = torch.backends.quantized.engine
        torch.backends.quantized.engine = CPU_ENGINE
        try:
            return torch.ops.quantized.linear_prepack(w, None)
        finally:
            torch.backends.quantized.engine = before


def linear_cpu(x, packed, h, bias):
    """x · Wᵀ + bias with a packed weight. torch quantizes the whole input with one scale, so every token is brought to
    the same range first, which gives it a scale of its own."""
    r = torch.matmul(x.float().reshape(-1, GROUP), h).reshape(-1, x.shape[-1])
    s = r.abs().amax(1, keepdim=True)
    s = torch.where(s > 0, s, torch.ones_like(s))
    out = torch.ops.quantized.linear_dynamic(r.div_(s), packed, False).mul_(s)
    if bias is not None:
        out += bias.float()
    return out.reshape(*x.shape[:-1], out.shape[-1]).to(x.dtype)


def _probe_cpu():
    """None when INT8 is right and clearly faster than fp32 on this CPU. Without VNNI, oneDNN adds pairs of INT8
    products in 16 bits, which saturates near the ends of the range: values that are there after the rotation show
    it."""
    h = rotate(torch.eye(GROUP), GROUP)
    gen = torch.Generator().manual_seed(7)
    weight, x = torch.randn((1024, 4 * GROUP), generator=gen) * 0.02, torch.randn((512, 4 * GROUP), generator=gen)
    for w, y in ((rotated(weight.sign()), rotated(x.sign())), (weight, x)):
        packed = pack_cpu(w, row_scales(w))
        ref = torch.nn.functional.linear(y, w)
        err = float((linear_cpu(y, packed, h, None) - ref).norm() / ref.norm())
        if err > MAX_ERROR:
            return f"INT8 is {err:.1%} off the float product, a CPU without VNNI or AMX"

    def best(f):
        times = []
        for _ in range(7):
            t = time.perf_counter()
            f()
            times.append(time.perf_counter() - t)
        return min(times)
    gain = best(lambda: torch.nn.functional.linear(x, weight)) / best(lambda: linear_cpu(x, packed, h, None))
    return None if gain >= CPU_GAIN else f"INT8 is only {gain:.1f} times as fast as fp32 on this CPU"


def fits_in_ram(size, spare=0.0):
    """spare: the share of all RAM to leave free, if that is more than RAM_FLOOR."""
    try:
        import psutil
        ram = psutil.virtual_memory()
        return ram.available - size > max(RAM_FLOOR, spare * ram.total)
    except Exception:
        return False


def unsupported(device):
    """Why INT8 compute can't run on this device, or None."""
    if device.type == "cpu":
        if CPU_ENGINE not in torch.backends.quantized.supported_engines or not hasattr(torch.ops.quantized, "linear_dynamic"):
            return "needs a torch with oneDNN's quantized layers on a CPU"
        return None
    if device.type == "mps":
        return metal_int8.unsupported()
    if device.type != "cuda":
        return f"has no kernels for {device.type} devices"
    if comfy_kitchen is None or not hasattr(comfy_kitchen, "int8_linear"):
        return "needs a comfy_kitchen with int8_linear"
    if getattr(torch.version, "hip", None):
        return _unsupported_amd(device)
    if torch.cuda.get_device_capability(device) < MIN_CAPABILITY:
        return "needs an RTX 20xx or newer"
    return None


@functools.lru_cache(maxsize=None)
def _unsupported_amd(device):
    """comfy_kitchen's own rule: every visible GPU has matrix cores (RDNA3, RDNA4), or its kernels stay off."""
    try:
        from comfy_kitchen.backends import hip
        able = hip.has_wmma()
    except Exception:
        return "needs a comfy_kitchen with AMD kernels"
    arch = str(getattr(torch.cuda.get_device_properties(device), "gcnArchName", ""))
    if not able:
        if arch.startswith(("gfx11", "gfx12")) and torch.cuda.device_count() > 1:
            index = torch.cuda.current_device() if device.index is None else device.index
            return ("can't run while another GPU here, often the one inside the processor, has no matrix cores: start "
                    f"ComfyUI with --cuda-device {index} to hide it")
        return "needs an AMD GPU with matrix cores, RX 7000 or newer"
    if arch.startswith("gfx12") and AMD_FAULTY[0] <= _kitchen_version() < AMD_FAULTY[1]:
        return "needs comfy-kitchen 0.2.44 or newer on this GPU: 0.2.42 and 0.2.43 now and then multiply wrongly on it"
    return None


def _kitchen_version():
    try:
        return tuple(int(n) for n in re.findall(r"\d+", importlib.metadata.version("comfy-kitchen"))[:3])
    except importlib.metadata.PackageNotFoundError:
        return ()


def make_gate(dequantize, blocks_of):
    return Gate("INT8 compute", _probe_with(dequantize, blocks_of))
