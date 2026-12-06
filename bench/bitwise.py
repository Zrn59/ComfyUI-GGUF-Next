# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""Bit-for-bit comparison of tensors: NaN payloads and the sign of zero count, unlike torch.equal."""
import torch

_INT_VIEW = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def bits(t):
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bool:
        return t.to(torch.uint8)
    if t.is_floating_point() or t.is_complex():
        return t.view(_INT_VIEW[t.element_size()])
    return t


def diff(a, b):
    """None when a and b are identical bit for bit, else a short description of the difference."""
    if a.dtype != b.dtype:
        return f"dtype {a.dtype} vs {b.dtype}"
    if tuple(a.shape) != tuple(b.shape):
        return f"shape {tuple(a.shape)} vs {tuple(b.shape)}"
    ba, bb = bits(a), bits(b)
    neq = ba != bb
    n = int(neq.sum())
    if n == 0:
        return None
    first = [int(i) for i in neq.nonzero()[0].tolist()]
    detail = f"{n}/{a.numel()} elements differ, first at {first}"
    if a.is_floating_point():
        fa, fb = a.detach().float().cpu(), b.detach().float().cpu()
        finite = torch.isfinite(fa) & torch.isfinite(fb)
        if finite.any():
            detail += f", max |a-b| {float((fa - fb)[finite].abs().max()):.3g}"
        nan_a, nan_b = torch.isnan(fa), torch.isnan(fb)
        if (nan_a != nan_b).any():
            detail += f", NaN positions differ ({int((nan_a != nan_b).sum())})"
    return detail


def compare_dicts(a, b):
    """{key: difference} over two {name: tensor} dicts (missing keys included)."""
    out = {}
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            out[k] = "only in " + ("baseline" if k in a else "candidate")
            continue
        d = diff(a[k], b[k])
        if d:
            out[k] = d
    return out
