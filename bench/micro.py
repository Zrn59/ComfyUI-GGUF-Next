# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Micro and layer benchmarks (PLAN.md M3): one side's pack in a fresh process, timed with CUDA events (CPU:
perf_counter); bench/run.py runs the sides in ABBA order over several rounds and compares them.
- micro: dequantize_tensor on every quantized type, 16M elements on CUDA and 8M on the CPU: native kernel
  precision cast to fp16, cast to bf16, and bf16 throughout (dequant_dtype=bfloat16). CUDA: median of CUDA-event
  times. CPU (one thread per physical core): the minimum of 15 calls, since other programs preempt threads.
- layer: GGMLOps.Linear forward at Anima's shapes (2048->2048, 2048->8192, 8192->2048) with 1024 and 4096
  tokens (512² and 1024²), Q4_K / Q5_K / Q6_K / Q8_0 weights, bf16 compute, without and with a rank-32 LoRA
  applied through the pack's GGUFModelPatcher (the LoRA is recomputed on every forward of a quantized layer).

    python bench/micro.py --pack . --comfy ~/ComfyUI --suite micro --device cuda --out micro.json
"""
import argparse
import json
import os
import random
import statistics
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DEQ_COMBOS = (("f16", None, "float16"), ("bf16", None, "bfloat16"), ("bf16_bf16", "bfloat16", "bfloat16"))  # (name, dequant, out)
LAYER_SHAPES = ((2048, 2048), (2048, 8192), (8192, 2048))  # (in, out)
LAYER_TOKENS = (1024, 4096)
LAYER_TYPES = ("Q4_K", "Q5_K", "Q6_K", "Q8_0")


def _timer(torch, device, warmup, iters):
    def run(fn):
        for _ in range(warmup):
            fn()
        if device == "cuda":
            torch.cuda.synchronize()
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
            for a, b in ev:
                a.record()
                fn()
                b.record()
            torch.cuda.synchronize()
            ms = [a.elapsed_time(b) for a, b in ev]
        else:
            ms = []
            for _ in range(iters):
                t0 = time.perf_counter()
                fn()
                ms.append((time.perf_counter() - t0) * 1000)
        q = statistics.quantiles(ms, n=4) if len(ms) > 1 else [ms[0]] * 3
        res = {"ms": round(statistics.median(ms), 5), "iqr_ms": round(q[2] - q[0], 5), "n": len(ms)}
        if device != "cuda":  # other programs preempt CPU threads: the least disturbed run is the cost
            res.update(ms=round(min(ms), 5), median_ms=round(statistics.median(ms), 5))
        if device == "cuda":
            try:  # NVML through torch: the clock and temperature the case ran at
                res.update(sm_mhz=torch.cuda.clock_rate(), temp_c=torch.cuda.temperature())
            except Exception:
                pass
        return res
    return run


def _gpu_warmup(torch, seconds=3.0):
    """Bring the GPU out of its idle clock state before the first measured case."""
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    t0 = time.time()
    while time.time() - t0 < seconds:
        for _ in range(10):
            a @ a
        torch.cuda.synchronize()


def _weight(ctx, qname, shape, seed):
    """scenarios._util.quant_weight, cached in .cache/bench/weights: gguf-py quantizes 16M elements slowly."""
    import numpy as np
    import common
    from scenarios import _util as _scen_util
    torch, gguf = ctx.torch, ctx.gguf
    qt = getattr(gguf.GGMLQuantizationType, qname)
    path = os.path.join(common.CACHE, "bench", "weights", f"{qname}-{'x'.join(map(str, shape))}-{seed}.npy")
    if not os.path.exists(path):
        try:
            raw = torch.Tensor(_scen_util.quant_weight(ctx, qname, shape, seed=seed)).numpy()
        except AttributeError:  # no known scale layout (IQ1_M): random blocks time the same
            import corpus
            block, _ = gguf.GGML_QUANT_SIZES[qt]
            raw = corpus.kernel_blocks(gguf, qt, "random", n_blocks=int(np.prod(shape)) // block, seed=seed).reshape(shape[0], -1)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, raw)
    return ctx.side.ops.GGMLTensor(torch.from_numpy(np.load(path)), tensor_type=qt, tensor_shape=torch.Size(shape))


def micro(ctx, args):
    from scenarios import _util as _scen_util
    torch, gguf, side = ctx.torch, ctx.gguf, ctx.side
    elements = 1 << 24 if ctx.device == "cuda" else 1 << 23
    rows = 4096 if ctx.device == "cuda" else 2048
    timer = _timer(torch, ctx.device, *((3, 20) if ctx.device == "cuda" else (2, 15)))
    out = {}
    qtypes = sorted(gguf.GGML_QUANT_SIZES, key=int)
    random.Random(args.seed).shuffle(qtypes)  # the same order for both sides of a round, another one per round
    for qt in qtypes:
        if qt.name in _scen_util.NATIVE or qt not in side.dequant.dequantize_functions:
            continue
        block, _ = gguf.GGML_QUANT_SIZES[qt]
        cols = elements // rows
        if cols % block:
            continue
        w = _weight(ctx, qt.name, (rows, cols), int(qt))
        w = side.ops.GGMLTensor(w.to(ctx.device), tensor_type=w.tensor_type, tensor_shape=w.tensor_shape)
        for name, dq, o in DEQ_COMBOS:
            dq_t, o_t = getattr(torch, dq) if dq else None, getattr(torch, o)
            out[f"deq/{qt.name}/{name}"] = timer(lambda w=w, o_t=o_t, dq_t=dq_t: side.dequant.dequantize_tensor(w, dtype=o_t, dequant_dtype=dq_t))
    return out


def layer(ctx, args):
    import comfy.lora
    torch, side = ctx.torch, ctx.side
    dev = torch.device(ctx.device)
    timer = _timer(torch, ctx.device, 3, 15)
    out = {}
    combos = [(q, shape, lora) for q in LAYER_TYPES for shape in LAYER_SHAPES for lora in (False, True)]
    random.Random(args.seed).shuffle(combos)  # the same order for both sides of a round, another one per round
    for qname, (fin, fout), lora in combos:
        g = torch.Generator().manual_seed(fin * 7 + fout * 3 + int(lora))  # the same data whatever the order
        net = torch.nn.Module()
        net.lin = side.ops.GGMLOps.Linear(fin, fout, bias=True)
        net.lin.weight = torch.nn.Parameter(_weight(ctx, qname, (fout, fin), fin + fout), requires_grad=False)
        net.lin.bias = torch.nn.Parameter(torch.randn(fout, generator=g) * 0.01, requires_grad=False)
        patcher = side.nodes.GGUFModelPatcher(net, load_device=dev, offload_device=torch.device("cpu"))
        if lora:
            sd = {"lin.lora_up.weight": torch.randn(fout, 32, generator=g) * 0.01,
                  "lin.lora_down.weight": torch.randn(32, fin, generator=g) * 0.01, "lin.alpha": torch.tensor(32.0)}
            patcher.add_patches(comfy.lora.load_lora(sd, {"lin": "lin.weight"}, log_missing=False), 1.0)
        patcher.patch_model(device_to=dev)
        try:
            for tokens in LAYER_TOKENS:
                x = torch.randn(tokens, fin, generator=g).to(dev, torch.bfloat16)
                key = f"lin/{qname}/{fin}x{fout}/T{tokens}/bf16" + ("/lora" if lora else "")
                with torch.no_grad():
                    out[key] = timer(lambda net=net, x=x: net.lin(x))
        finally:
            patcher.unpatch_model(device_to=torch.device("cpu"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--comfy", default=os.environ.get("COMFYUI_PATH"))
    ap.add_argument("--suite", choices=("micro", "layer"), required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0, help="case order (bench/run.py passes the round)")
    args = ap.parse_args()
    import worker
    worker.setup_comfy(os.path.expanduser(args.comfy), args.device)
    import gguf
    import torch
    ctx = types.SimpleNamespace(torch=torch, gguf=gguf, side=worker.import_side(os.path.abspath(args.pack)), device=args.device)
    if args.device == "cuda":
        _gpu_warmup(torch)
    else:  # one thread per physical core, the same in every process
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    t0 = time.time()
    results = {"micro": micro, "layer": layer}[args.suite](ctx, args)
    env = {"torch": torch.__version__, "device": args.device, "seconds": round(time.time() - t0, 1),
           "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
           "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "matmul_precision": torch.get_float32_matmul_precision(),
           "threads": torch.get_num_threads()}
    with open(args.out, "w") as f:
        json.dump({"env": env, "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
