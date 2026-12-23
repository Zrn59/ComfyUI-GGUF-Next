# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
ComfyUI's ConvRot rotation H (dequant.regular_hadamard) without a matrix product, and the GPUs that need it so: hipBLASLt
kills the whole process on fp32 products on RDNA4 (ROCm/hipBLASLt#2302: RX 9070 XT, ROCm 7.13 and 7.14; fp16 and bf16
work). No exception comes back, so nothing can be tried there first.
"""
import torch


def rotate(x, group):
    """x [..., cols] times H, group by group; H is its own inverse. H is a Kronecker power of h4 / 2 = P · (J / 2 - I),
    with J all ones and P the reversal: over each base-4 digit of the index x -> sum(x) / 2 - x, then back to front."""
    digits = tuple(range(1, (group.bit_length() - 1) // 2 + 1))
    if group != 4 ** len(digits):
        raise ValueError(f"ConvRot group size must be a power of 4, got {group}")
    out = x.reshape(-1, *(4 for _ in digits))
    for d in digits:
        out = out.sum(d, keepdim=True).mul_(0.5) - out
    return out.flip(digits).reshape(x.shape)


def fp32_products_crash(device):
    """An RDNA4 GPU (gfx12)."""
    if device.type != "cuda" or not getattr(torch.version, "hip", None):
        return False
    return str(getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")).startswith("gfx12")
