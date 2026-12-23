# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
INT8 compute for GGUF weights on NVIDIA GPUs (GGUF Backend Options, compute = int8). Changes the results.

The weight stays packed in VRAM as the file stores it. For each layer call one kernel turns its blocks into INT8 with
one scale per row, and comfy_kitchen's int8_linear multiplies it with activations it quantizes on the fly:

    W ≈ diag(s) · W8 · H        x · Wᵀ ≈ (x · H)₈ · W8ᵀ · diag(s · sₓ)

H is ComfyUI's ConvRot rotation (dequant.regular_hadamard, 256 values per group). It spreads outliers over a group, so
one scale per row loses less. The row scales s depend only on the weight and are computed once per layer.

- The rotation inside the kernel: the 4x4 block of H is h4 / 2 = P · (J / 2 - I), with J all ones and P the reversal.
  Over the four base-4 digits of the index in a group, each step is x -> sum(x) / 2 - x, and the four reversals
  together store the group back to front. A K-quant block is 256 values, one group.
- Types with a decoder in the kernel (FUSED) take one pass over the blocks. The others are dequantized to fp16 by the
  usual kernels first ("dense").
- Gate (dispatch.Gate): a (device, type) runs only after its codes matched the same steps in plain torch on that
  device, and int8_linear came out close to the float product. Otherwise the layer computes as without the option.
"""
import torch

from .dispatch import HAS_TRITON, Gate, is_compiling  # noqa: F401 - is_compiling is read by ops.py

try:
    import comfy_kitchen
except ImportError:
    comfy_kitchen = None

GROUP = 256
FUSED = ("Q8_0", "Q4_0", "Q4_K", "Q5_K", "Q6_K")  # decoded inside the kernel
MIN_CAPABILITY = (7, 5)  # INT8 tensor cores: RTX 20xx and newer
MIN_TOKENS = 64  # a layer called with fewer rows of activations (modulation) gains nothing
LAUNCH = {"Q8_0": (1, 2)}  # groups per program and warps where (8, 2) isn't the fastest
SCALE_CHUNK = 4 * 1024 * 1024  # values rotated per step while the row scales are computed
MAX_ERROR = 0.05  # int8_linear against the float product on the probe's random data
_kernel = None


def _build():
    global _kernel
    if _kernel is None:
        import triton
        import triton.language as tl

        @triton.jit
        def rotate_quantize_kernel(u8, i8, f16, inv_ptr, out_ptr, groups_per_row, n_groups, G: tl.constexpr,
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
                x = d * tl.load(i8 + b * 34 + 2 + tl.arange(0, 32)[None, None, :], mask=m3, other=0)
            elif TYPE == "Q4_0":  # d, 16 bytes: values 0-15 in the low nibbles, 16-31 in the high ones
                b = g3 * 8 + tl.arange(0, 8)[None, :, None]
                d = tl.load(f16 + b * 9, mask=m3, other=0.0).to(tl.float32)
                q = tl.load(u8 + b * 18 + 2 + tl.arange(0, 16)[None, None, :], mask=m3, other=0).to(tl.int32)
                q = (q[:, :, None, :] >> (tl.arange(0, 2) * 4)[None, None, :, None]) & 15
                x = d * (tl.reshape(q, (G, 8, 32)) - 8)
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

        _kernel = (rotate_quantize_kernel, triton.cdiv)
    return _kernel


def rotate_quantize(source, kind, shape, inv_scale):
    """INT8 [rows, cols] codes of the rotated weight. source: contiguous uint8 GGUF blocks of a type in FUSED, or the
    weight itself in fp16 with kind "dense"; inv_scale: fp32 [rows], one over the row scales."""
    kernel, cdiv = _build()
    out = torch.empty(shape, dtype=torch.int8, device=source.device)
    groups = out.numel() // GROUP
    G, warps = LAUNCH.get(kind, (8, 2))
    dense = kind == "dense"
    source = source.reshape(-1)
    u8 = source.view(torch.uint8) if dense else source
    f16 = source if dense else source.view(torch.float16)
    kernel[(cdiv(groups, G),)](u8, u8.view(torch.int8), f16, inv_scale, out, shape[1] // GROUP, groups, G=G, TYPE=kind,
                               num_warps=warps)
    return out


def rotated(weight, h):
    """weight [rows, cols] in fp32 times H, group by group."""
    return torch.matmul(weight.float().reshape(-1, GROUP), h).reshape(weight.shape)


def row_scales(weight, h):
    """fp32 [rows]: the largest |value| of each rotated row over 127 (1 for a row of zeros)."""
    rows = max(1, SCALE_CHUNK // weight.shape[1])
    s = torch.cat([rotated(w, h).abs().amax(1) for w in weight.split(rows)]) / 127
    return torch.where(s > 0, s, torch.ones_like(s))


def linear(x, codes, scale, bias):
    return comfy_kitchen.int8_linear(x, codes, scale[:, None], bias, out_dtype=x.dtype, convrot=True,
                                     convrot_groupsize=GROUP)


def _probe_with(dequantize, blocks_of, h_of):
    """The Gate's probe. dequantize(type name, blocks, shape): the weight in fp16; blocks_of(type name, n blocks):
    probe blocks; h_of(device): the rotation. They come from dequant.py, which imports this package."""
    def probe(device, kind):
        reason = unsupported(device)
        if reason:
            return reason
        shape = (24, 4 * GROUP)
        gen = torch.Generator().manual_seed(7)
        if kind == "dense":
            source = weight = (torch.randn(shape, generator=gen) * 0.02).to(device, torch.float16)
        else:
            source = blocks_of(kind, shape[0] * shape[1]).to(device)
            weight = dequantize(kind, source, shape)
        h = h_of(device)
        scale = row_scales(weight, h)
        codes = rotate_quantize(source, kind, shape, 1 / scale)
        want = (rotated(weight, h) / scale[:, None]).round().clamp(-127, 127)
        off = (codes.float() - want).abs()
        # the kernel keeps the block's arithmetic in fp32 where the eager one rounds to fp16: codes next to a
        # rounding boundary may move by one
        if off.max() > 1 or (off > 0).float().mean() > 0.05:
            return f"codes differ from the reference by up to {int(off.max())}, {float((off > 0).float().mean()):.1%} of them"
        x = torch.randn((128, shape[1]), generator=gen).to(device, torch.bfloat16)
        ref = torch.nn.functional.linear(x.float(), weight.float())
        err = float((linear(x, codes, scale, None).float() - ref).norm() / ref.norm())
        return None if err < MAX_ERROR else f"int8_linear is {err:.1%} off the float product"
    return probe


def unsupported(device):
    """Why INT8 compute can't run on this device, or None."""
    if device.type != "cuda":
        return f"needs an NVIDIA GPU, not {device.type}"
    if getattr(torch.version, "hip", None):
        return "needs an NVIDIA GPU"
    if comfy_kitchen is None or not hasattr(comfy_kitchen, "int8_linear"):
        return "needs a comfy_kitchen with int8_linear"
    if not HAS_TRITON:
        return "needs Triton"
    if torch.cuda.get_device_capability(device) < MIN_CAPABILITY:
        return "needs an RTX 20xx or newer"
    return None


def make_gate(dequantize, blocks_of, h_of):
    return Gate("INT8 compute", _probe_with(dequantize, blocks_of, h_of))
