# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Dequantization on an Apple GPU (MPS): the eager kernels and the Metal kernels (gguf_next/kernels/metal.py), checked
bit for bit against the eager kernels and timed ("compiled" is the CUDA tier, "-" on a Mac); then one linear layer: a
BF16/FP16 weight against a quantized one dequantized on every call, as ComfyUI runs it.

    python tests/mps_bench.py                 (needs no ComfyUI; prints a table and writes mps_bench.json)
    python tests/mps_bench.py --quick         (fewer types and rounds)
"""
import argparse
import importlib
import json
import os
import platform
import statistics
import sys
import time
import types

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_dequant():
    """dequant.py with its relative imports, without the pack's __init__ (no ComfyUI)."""
    pkg = types.ModuleType("gguf_kernels")
    pkg.__path__ = [REPO]
    sys.modules["gguf_kernels"] = pkg
    return importlib.import_module("gguf_kernels.dequant")


def timed(fn, rounds, sync):
    fn()  # warm-up: the first call builds Metal pipelines / compiles
    sync()
    times = []
    for _ in range(rounds):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1000


def _cell(r):
    if r is None:
        return "-"
    if "error" in r:
        return "error"
    return f"{r['ms']:7.2f} {'same' if r['same'] else 'DIFF'}"


def _tier(entry, label, f, ref, rounds, sync, same_bits):
    """Time f (None: the tier doesn't run here) and check its output against ref."""
    if f is None:
        return
    try:
        got = f()
        entry[label] = {"ms": round(timed(f, rounds, sync), 3), "same": same_bits(ref, got)}
    except Exception as e:
        entry[label] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}


def bench_dequant(dq, metal, exact, name, out_dtype, rows, cols, dev, rounds, sync):
    q = dq._qt(name)
    block_size, type_size = dq.qtypes.GGML_QUANT_SIZES[q]
    fn = dq.dequantize_functions[q]
    blocks = exact.probe_blocks(name, type_size, "sane", rows * cols // block_size).to(dev)

    def eager():
        return fn(blocks, block_size, type_size, None).to(out_dtype)

    ref = eager()
    entry = {"type": name, "out": str(out_dtype).replace("torch.", ""), "eager_ms": round(timed(eager, rounds, sync), 3)}
    m = metal.block_fn(q, fn, block_size, type_size, blocks, None, out_dtype)
    _tier(entry, "metal", None if m is None else (lambda: m(blocks)), ref, rounds, sync, exact._same_bits)
    c = exact.block_fn(q, fn, block_size, type_size, dev, None, out_dtype)
    _tier(entry, "compiled", None if c is None else (lambda: c(blocks, block_size, type_size, None, out_dtype)),
          ref, rounds, sync, exact._same_bits)
    entry["auto_ms"] = round(timed(lambda: dq.dequantize(blocks, q, (rows, cols), dtype=None, out_dtype=out_dtype),
                                   rounds, sync), 3)
    return entry


def bench_linear(dq, exact, name, cdt, rows, cols, tokens, dev, rounds, sync):
    q = dq._qt(name)
    block_size, type_size = dq.qtypes.GGML_QUANT_SIZES[q]
    blocks = exact.probe_blocks(name, type_size, "sane", rows * cols // block_size).to(dev)
    x = torch.randn(tokens, cols, device=dev, dtype=cdt)
    w = (torch.randn(rows, cols, device=dev) * 0.02).to(cdt)
    plain_ms, quant_ms = [], []
    for _ in range(rounds):  # alternating, so clock and thermal drift hit both alike
        plain_ms.append(timed(lambda: torch.nn.functional.linear(x, w), 1, sync))
        quant_ms.append(timed(lambda: torch.nn.functional.linear(
            x, dq.dequantize(blocks, q, (rows, cols), dtype=None, out_dtype=cdt)), 1, sync))
    plain, quant = statistics.median(plain_ms), statistics.median(quant_ms)
    return {"compute": str(cdt).replace("torch.", ""), "type": name, "plain_ms": round(plain, 3), "quant_ms": round(quant, 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="mps_bench.json")
    ap.add_argument("--device", default="mps", help="mps (default); cuda or cpu only to try the script elsewhere")
    args = ap.parse_args()

    dev = torch.device(args.device)
    if dev.type == "mps" and not torch.backends.mps.is_available():
        sys.exit("MPS is not available: run this on a Mac with Apple silicon")
    sync = {"mps": lambda: torch.mps.synchronize(), "cuda": torch.cuda.synchronize}.get(dev.type, lambda: None)
    dq = load_dequant()
    metal = importlib.import_module("gguf_kernels.gguf_next.kernels.metal")
    exact = importlib.import_module("gguf_kernels.gguf_next.kernels.dequant_compat")

    env = {"torch": torch.__version__, "macos": platform.mac_ver()[0], "machine": platform.machine(),
           "python": platform.python_version(), "compile_shader": hasattr(torch.mps, "compile_shader"), "device": str(dev)}
    print("environment:", json.dumps(env))
    a = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    t_end = time.perf_counter() + 3
    while time.perf_counter() < t_end:  # bring the GPU to its working clock before the first timing
        a @ a
        sync()
    report = {"env": env, "dequant": [], "linear": []}

    names = ["Q8_0", "Q4_0"] if args.quick else ["Q8_0", "Q4_0", "Q5_0", "Q4_K", "Q5_K", "Q6_K", "Q4_1", "Q3_K"]
    rounds = 5 if args.quick else 20
    rows, cols = 3072, 12288  # a DiT MLP weight

    print(f"\n== dequantize one {rows}x{cols} weight, ms (median of {rounds}); 'same' = bit for bit with eager")
    print(f"{'type':6} {'out':8} {'eager':>8} {'metal':>14} {'compiled':>14} {'auto':>8}")
    for name in names:
        if dq._qt(name) not in dq.dequantize_functions:
            continue
        for out_dtype in (torch.float16, torch.bfloat16):
            entry = bench_dequant(dq, metal, exact, name, out_dtype, rows, cols, dev, rounds, sync)
            report["dequant"].append(entry)
            cells = [_cell(entry.get(t)) for t in ("metal", "compiled")]
            print(f"{name:6} {entry['out']:8} {entry['eager_ms']:8.2f} {cells[0]:>14} {cells[1]:>14} {entry['auto_ms']:8.2f}")

    print("\n== one linear layer, 4096 tokens, ms: plain weight vs quantized weight dequantized per call")
    for cdt in (torch.float16, torch.bfloat16):
        for name in ("Q8_0", "Q4_0", "Q5_0", "Q4_K", "Q5_K", "Q6_K"):
            entry = bench_linear(dq, exact, name, cdt, rows, cols, 4096, dev, rounds, sync)
            report["linear"].append(entry)
            print(f"{entry['compute']:9} {name:5} plain {entry['plain_ms']:7.2f}   dequant + linear {entry['quant_ms']:7.2f}"
                  f"   (+{entry['quant_ms'] - entry['plain_ms']:.2f})")

    print("\nkernel gates:", {"metal": {str(k): v for k, v in metal.GATE.state().items()},
                             "compiled": {str(k): v for k, v in exact.GATE.state().items()}})
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1, default=str)
    print(f"written: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
