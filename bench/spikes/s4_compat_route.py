# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Spike S4 (PLAN.md M3): can inductor with emulate_precision_casts be the compat kernel tier, i.e. compiled
dequantization that is bit for bit the eager reference kernels? For every quantized type of the pack's
dequant.py and every compute dtype (native, fp16, bf16, fp32):
- bitwise: eager block function vs the same function compiled with options={"emulate_precision_casts": True}
  (and, for comparison, 0.1.3's default compile) on the sane, random and special corpora (NaN payloads and
  signed zeros count), with the block count marked dynamic as 0.1.3 does;
- speed: eager vs both compiled variants on 16M elements (CUDA events, median of 20);
- compile time of the first call.

    python bench/spikes/s4_compat_route.py --comfy ~/ComfyUI --out .cache/bench/spikes/s4.json
"""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

DTYPES = ("native", "float16", "bfloat16", "float32")
CONFIGS = {"emulate": {"emulate_precision_casts": True}, "default": {}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", default=os.path.dirname(HERE))
    ap.add_argument("--comfy", default=os.environ.get("COMFYUI_PATH"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--types", default="", help="only these types (comma-separated)")
    args = ap.parse_args()
    import worker
    worker.setup_comfy(os.path.expanduser(args.comfy), "cuda")
    import gguf
    import numpy as np
    import torch
    import bitwise
    import corpus
    side = worker.import_side(os.path.abspath(args.pack))
    dq = side.dequant
    mark = getattr(torch._dynamo, "maybe_mark_dynamic", None)
    torch._dynamo.config.cache_size_limit = 64
    qtypes = [qt for qt in sorted(dq.dequantize_functions, key=int)
              if qt.name not in ("F32", "F16", "BF16", "F64", "I8", "I16", "I32", "I64") and (not args.types or qt.name in args.types.split(","))]

    def cuda_ms(fn, warmup=3, iters=20):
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

    results = {}
    for cname, options in CONFIGS.items():
        torch._dynamo.reset()
        for qt in qtypes:
            fn = dq.dequantize_functions[qt]
            block, size = gguf.GGML_QUANT_SIZES[qt]
            cfn = torch.compile(fn, dynamic=None, fullgraph=False, options=options)
            small = {kind: corpus.kernel_blocks(gguf, qt, kind) for kind in corpus.KINDS}
            n_big = (1 << 24) // block
            big_np = small["sane"] if small["sane"] is not None else small["random"]
            big = torch.from_numpy(np.ascontiguousarray(np.resize(big_np, (n_big, size)))).cuda()
            for dname in DTYPES:
                dtype = None if dname == "native" else getattr(torch, dname)
                key = f"{qt.name}/{dname}"
                rec = results.setdefault(key, {})
                try:
                    t0 = time.perf_counter()
                    first = None
                    for kind, raw in small.items():
                        if raw is None:
                            continue
                        blocks = torch.from_numpy(raw.copy()).cuda()
                        if mark:
                            mark(blocks, 0)
                        ref = fn(blocks, block, size, dtype)
                        got = cfn(blocks, block, size, dtype)
                        if first is None:
                            torch.cuda.synchronize()
                            first = round(time.perf_counter() - t0, 2)
                        d = bitwise.diff(ref, got)
                        rec[f"{cname}_{kind}"] = d is None or d
                    rec[f"{cname}_compile_s"] = first
                    if mark:
                        mark(big, 0)
                    rec[f"{cname}_ms"] = cuda_ms(lambda cfn=cfn, x=big, b=block, z=size, dtype=dtype: cfn(x, b, z, dtype))
                    if "eager_ms" not in rec:
                        rec["eager_ms"] = cuda_ms(lambda fn=fn, x=big, b=block, z=size, dtype=dtype: fn(x, b, z, dtype))
                except Exception as e:
                    rec[f"{cname}_error"] = f"{type(e).__name__}: {e}"[:300]
                exact = all(v is True for k, v in rec.items() if k.startswith(f"{cname}_") and k.split("_", 1)[1] in corpus.KINDS)
                print(f"{cname:8} {key:22} bitwise {'yes' if exact else 'NO '}  eager {rec.get('eager_ms')} ms  compiled "
                      f"{rec.get(cname + '_ms')} ms  compile {rec.get(cname + '_compile_s')} s  {rec.get(cname + '_error', '')}", flush=True)
            big = None
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "results": results}, f, indent=1, default=str)


if __name__ == "__main__":
    main()
