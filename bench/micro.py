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
- layer-options: GGUF Backend Options (M11) at the layer shapes, Q4_K and Q8_0, this pack only: the layer without
  a LoRA (regular and precise_dequant) and with the rank-32 LoRA (exact, lora_mode bypass, precise_dequant), per call
  time and the error against float32 math on the exactly dequantized weight (relative to the output, and for a LoRA
  also relative to the LoRA's effect).
- load: GGUF file to state dict (loader.gguf_clip_loader / gguf_sd_loader) for the files of the "load" suite,
  cold (file and its mmproj evicted from the page cache) then warm: wall time, the process's anonymous memory
  (RssAnon + VmSwap, sampled every 5 ms) at its peak and with the state dict still alive, bytes read from disk.
- unload: a diffusion model kept memory-mapped (Unet Loader (GGUF/Advanced), mmap_policy "keep mmap"), loaded by
  ComfyUI's load_models_gpu (partly, on a small GPU), unloaded (unload_all_models), loaded and unloaded again:
  time of each step and the anonymous memory it leaves (M5, restore on unload).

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


def layer_options(ctx, args):
    import comfy.lora
    torch, side = ctx.torch, ctx.side
    extra = side.nodes_extra
    dev, cpu = torch.device(ctx.device), torch.device("cpu")
    timer = _timer(torch, ctx.device, 3, 15)
    out = {}
    combos = [(q, shape) for q in ("Q4_K", "Q8_0") for shape in LAYER_SHAPES]
    random.Random(args.seed).shuffle(combos)
    for qname, (fin, fout) in combos:
        g = torch.Generator().manual_seed(fin * 7 + fout * 3 + 1)
        net = torch.nn.Module()
        net.lin = side.ops.GGMLOps.Linear(fin, fout, bias=True)
        w = _weight(ctx, qname, (fout, fin), fin + fout)
        net.lin.weight = torch.nn.Parameter(w, requires_grad=False)
        bias = torch.randn(fout, generator=g) * 0.01
        net.lin.bias = torch.nn.Parameter(bias, requires_grad=False)
        # factors of 0.02: the LoRA changes the weight by about a tenth of its norm, as a turbo LoRA does
        up, down = torch.randn(fout, 32, generator=g) * 0.02, torch.randn(32, fin, generator=g) * 0.02
        base = side.nodes.GGUFModelPatcher(net, load_device=dev, offload_device=cpu)
        lora = base.clone()
        lora.add_patches(comfy.lora.load_lora({"lin.lora_up.weight": up, "lin.lora_down.weight": down,
                                               "lin.alpha": torch.tensor(32.0)}, {"lin": "lin.weight"}, log_missing=False), 1.0)
        variants = {"none": base, "precise": extra.backend_clone(base, precise=True), "lora": lora,
                    "lora_bypass": extra.backend_clone(lora, lora_bypass=True),
                    "lora_precise": extra.backend_clone(lora, precise=True)}
        w32 = side.dequant.dequantize_tensor(side.ops.GGMLTensor(w.to(dev), tensor_type=w.tensor_type, tensor_shape=w.tensor_shape),
                                             torch.float32, torch.float32)
        diff32 = up.to(dev) @ down.to(dev)  # alpha / rank = 1
        for tokens in LAYER_TOKENS:
            x = torch.randn(tokens, fin, generator=g).to(dev, torch.bfloat16)
            with torch.no_grad():
                ref = torch.nn.functional.linear(x.float(), w32, bias.to(dev))
                ref_lora = torch.nn.functional.linear(x.float(), w32 + diff32, bias.to(dev))
            for name, p in variants.items():
                p.patch_model(device_to=dev)
                try:
                    with torch.no_grad():
                        y = net.lin(x).float()
                        res = timer(lambda x=x: net.lin(x))
                    r = ref_lora if name.startswith("lora") else ref
                    res["rel_err"] = ((y - r).norm() / r.norm()).item()
                    if name.startswith("lora"):
                        res["rel_err_of_lora"] = ((y - r).norm() / (ref_lora - ref).norm()).item()
                    out[f"opt/{qname}/{fin}x{fout}/T{tokens}/{name}"] = res
                finally:
                    p.unpatch_model(device_to=cpu)
    return out


def _anon_mib():
    """RssAnon + VmSwap of this process in MiB (what the load costs in RAM; file pages of the mmap excluded)."""
    vals = {}
    with open("/proc/self/status") as f:
        for line in f:
            key, _, v = line.partition(":")
            if key in ("RssAnon", "VmSwap"):
                vals[key] = int(v.split()[0]) / 1024
    return vals.get("RssAnon", 0.0) + vals.get("VmSwap", 0.0)


def _read_mib():
    with open("/proc/self/io") as f:
        for line in f:
            if line.startswith("read_bytes:"):
                return int(line.split()[1]) / 2**20
    return 0.0


class _PeakAnon:
    """Samples _anon_mib() every 5 ms in a thread, from start() to stop() (returns the peak)."""
    def __init__(self, start_value):
        import threading
        self.peak, self._stop = start_value, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.wait(0.005):
            self.peak = max(self.peak, _anon_mib())

    def stop(self):
        self._stop.set()
        self._thread.join()
        return self.peak


def load(ctx, args):
    import ctypes
    import gc
    import suites
    try:
        trim = ctypes.CDLL("libc.so.6").malloc_trim
    except OSError:
        trim = None
    files = suites.SUITES["load"]["files"]
    order = list(range(len(files)))
    random.Random(args.seed).shuffle(order)
    out = {}
    for i in order:
        kind, (folder, name) = files[i]
        path = os.path.join(os.path.expanduser(args.comfy), "models", folder, name)
        label = f"load/{kind}/{os.path.basename(name)[:-5]}"
        if not os.path.exists(path):
            out[label] = {"error": f"missing {path}"}
            continue
        folder_path = os.path.dirname(path)
        related = [path] + [os.path.join(folder_path, f) for f in os.listdir(folder_path) if "mmproj" in f.lower() and f.endswith(".gguf")]
        for temp in ("cold", "warm"):
            if temp == "cold":
                for p in related:
                    fd = os.open(p, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
            gc.collect()
            if trim is not None:
                trim(0)
            anon0, read0 = _anon_mib(), _read_mib()
            sampler = _PeakAnon(anon0)
            t0 = time.perf_counter()
            sd = ctx.side.loader.gguf_clip_loader(path) if kind == "clip" else ctx.side.loader.gguf_sd_loader(path)[0]
            dt = time.perf_counter() - t0
            peak = sampler.stop()
            anon1 = _anon_mib()
            out[f"{label}/{temp}"] = {"ms": dt * 1000, "anon_peak_mib": max(peak, anon1) - anon0,
                                      "anon_end_mib": anon1 - anon0, "read_mib": _read_mib() - read0, "tensors": len(sd)}
            del sd
            print(f"{label}/{temp}: {dt:.2f} s", flush=True)
    return out


def unload(ctx, args):
    import gc
    import comfy.model_management as mm
    import suites
    torch = ctx.torch
    try:
        import ctypes
        trim = ctypes.CDLL("libc.so.6").malloc_trim
    except (OSError, AttributeError):
        trim = None
    out = {}
    for _folder, name in suites.SUITES["unload"]["files"]:
        label = f"unload/{os.path.basename(name)[:-5]}"
        model = ctx.side.nodes.UnetLoaderGGUFAdvanced().load_unet(name, dequant_dtype="default", patch_dtype="default",
                                                                 patch_on_device=False, mmap_policy="keep mmap")[0]
        gc.collect()
        if trim is not None:
            trim(0)
        base = _anon_mib()
        for step in ("load", "unload", "reload", "unload_again"):
            anon0 = _anon_mib()
            sampler = _PeakAnon(anon0)
            t0 = time.perf_counter()
            if step in ("load", "reload"):
                mm.load_models_gpu([model])
            else:
                mm.unload_all_models()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            peak = sampler.stop()
            anon1 = _anon_mib()
            out[f"{label}/{step}"] = {"ms": dt * 1000, "anon_peak_mib": max(peak, anon1) - anon0,
                                      "anon_end_mib": anon1 - base, "loaded_mib": model.loaded_size() / 2**20}
            print(f"{label}/{step}: {dt:.2f} s, anonymous memory {anon1 - base:+.0f} MiB", flush=True)
        del model
        gc.collect()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--comfy", default=os.environ.get("COMFYUI_PATH"))
    ap.add_argument("--suite", choices=("micro", "layer", "layer-options", "load", "unload"), required=True)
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
    results = {"micro": micro, "layer": layer, "layer-options": layer_options, "load": load, "unload": unload}[args.suite](ctx, args)
    env = {"torch": torch.__version__, "device": args.device, "seconds": round(time.time() - t0, 1),
           "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
           "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "matmul_precision": torch.get_float32_matmul_precision(),
           "threads": torch.get_num_threads()}
    with open(args.out, "w") as f:
        json.dump({"env": env, "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
