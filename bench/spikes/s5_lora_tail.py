# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Spike S5 (PLAN.md M3): an exact fused LoRA tail. For a LoRA on a quantized weight, 0.1.3 (through ComfyUI's
LoRAAdapter) computes, per forward:
    lora_diff = up @ down                                     (fp32, cuBLAS)
    weight += ((strength * alpha) * lora_diff).type(weight.dtype)
i.e. three elementwise kernels after the matmul: an fp32 multiply, a cast to the weight dtype, and an in-place
add computed in fp32 and rounded to the weight dtype; about 20 bytes of memory traffic per element. One Triton
kernel can do the same roundings in one pass (8 bytes per element for bf16/fp16), with FMA fusion off so the
multiply and the add stay separately rounded even for fp32 weights.

Checks the fused tail bit for bit against ComfyUI's expression (weights bf16/fp16/fp32; strengths 1, 0.7, -1,
2.5; alpha/rank 1, 0.5, 2; ordinary values and extremes: huge, tiny, subnormal results, signed zeros, inf) and
times the tail and the whole LoRA application at Anima's layer sizes.

    python bench/spikes/s5_lora_tail.py --out .cache/bench/spikes/s5.json
"""
import argparse
import json
import os
import statistics
import sys

import torch
import triton
import triton.language as tl

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import bitwise  # noqa: E402


@triton.jit
def _lora_tail(w_ptr, d_ptr, s, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    w = tl.load(w_ptr + offs, mask=m)
    d = tl.load(d_ptr + offs, mask=m)
    t = (d * s).to(w.dtype)  # fp32 multiply (the scalar as fp32, as PyTorch's opmath), round to the weight dtype
    tl.store(w_ptr + offs, (w.to(tl.float32) + t.to(tl.float32)).to(w.dtype), mask=m)  # add in fp32, round


def fused_tail_(weight, lora_diff, scale):
    """weight += (scale * lora_diff).type(weight.dtype), in place, in one kernel."""
    assert weight.is_contiguous() and lora_diff.is_contiguous() and lora_diff.dtype == torch.float32
    n = weight.numel()
    block = 1024
    _lora_tail[(triton.cdiv(n, block),)](weight, lora_diff, scale, n, BLOCK=block, enable_fp_fusion=False)
    return weight


def reference_tail_(weight, lora_diff, strength, alpha):
    """ComfyUI's LoRAAdapter.calculate_weight tail (function = identity)."""
    weight += ((strength * alpha) * lora_diff).type(weight.dtype)
    return weight


def cuda_ms(fn, warmup=3, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for a, b in ev:
        a.record()
        fn()
        b.record()
    torch.cuda.synchronize()
    return round(statistics.median(a.elapsed_time(b) for a, b in ev), 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = torch.device("cuda")
    g = torch.Generator(device="cuda").manual_seed(0)
    out = {"torch": torch.__version__, "triton": triton.__version__, "gpu": torch.cuda.get_device_name(0), "exact": {}, "timing": {}}

    # --- bitwise ---
    fails = 0
    for wdtype in (torch.bfloat16, torch.float16, torch.float32):
        for kind in ("normal", "extreme"):
            n = 1 << 20
            w = (torch.randn(n, device=dev, generator=g) * 0.05).to(wdtype)
            d = torch.randn(n, device=dev, generator=g, dtype=torch.float32) * 0.01
            if kind == "extreme":
                big = torch.finfo(wdtype).max
                specials = torch.tensor([0.0, -0.0, big, -big, big * 0.75, 1e-30, -1e-30, 1e-8, 6e-8, float("inf"), 3.4e38, -3.4e38],
                                        device=dev)
                d[:specials.numel()] = specials
                d[specials.numel():2 * specials.numel()] = specials.flip(0) * 0.5
                w[:specials.numel()] = specials.flip(0).to(wdtype)
                w[2 * specials.numel():3 * specials.numel()] = torch.tensor([0.0, -0.0] * 6, device=dev).to(wdtype)
            for strength in (1.0, 0.7, -1.0, 2.5):
                for alpha in (1.0, 0.5, 2.0, 16 / 32):
                    ref = reference_tail_(w.clone(), d, strength, alpha)
                    got = fused_tail_(w.clone(), d, strength * alpha)
                    diff = bitwise.diff(ref, got)
                    key = f"{str(wdtype).split('.')[1]}/{kind}/s{strength}/a{alpha}"
                    out["exact"][key] = diff is None or diff
                    fails += diff is not None
    print(f"bitwise: {len(out['exact']) - fails}/{len(out['exact'])} cases identical", flush=True)
    for k, v in out["exact"].items():
        if v is not True:
            print("   ", k, v)

    # --- timing at Anima's layer sizes, rank 32 ---
    for wdtype in (torch.bfloat16, torch.float16):
        for fin, fout in ((2048, 2048), (2048, 8192), (8192, 2048)):
            w = (torch.randn(fout, fin, device=dev, generator=g) * 0.05).to(wdtype)
            up = torch.randn(fout, 32, device=dev, generator=g) * 0.01
            down = torch.randn(32, fin, device=dev, generator=g) * 0.01
            diff = torch.mm(up, down)
            key = f"{str(wdtype).split('.')[1]}/{fin}x{fout}"
            work = w.clone()
            out["timing"][key] = {
                "tail_eager_ms": cuda_ms(lambda work=work, diff=diff: reference_tail_(work, diff, 1.0, 1.0)),
                "tail_fused_ms": cuda_ms(lambda work=work, diff=diff: fused_tail_(work, diff, 1.0)),
                "mm_ms": cuda_ms(lambda up=up, down=down: torch.mm(up, down)),
                "lora_eager_ms": cuda_ms(lambda work=work, up=up, down=down: reference_tail_(work, torch.mm(up, down), 1.0, 1.0)),
                "lora_fused_ms": cuda_ms(lambda work=work, up=up, down=down: fused_tail_(work, torch.mm(up, down), 1.0)),
            }
            t = out["timing"][key]
            print(f"{key:18} tail {t['tail_eager_ms']:.3f} -> {t['tail_fused_ms']:.3f} ms; mm {t['mm_ms']:.3f} ms; "
                  f"LoRA application {t['lora_eager_ms']:.3f} -> {t['lora_fused_ms']:.3f} ms", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
