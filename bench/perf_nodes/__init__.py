# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Bench-only timing probe, mounted by bench/run.py next to the pack under test (never shipped). With
$GGUF_BENCH_PERF set it appends JSON lines to that file:
- prompt_start / prompt_end around every prompt's execution, with torch's peak allocated and reserved VRAM
  during the prompt (peak stats are reset at the start);
- glibc heap statistics at the end of every prompt (in use, free inside the heaps, mmapped);
- weight transfers at the end of every prompt (dynamic VRAM): how many weights comfy-aimdo read from their file
  (file slices) and how many MiB, how many it copied from its pinned buffers, and how many from other memory (no
  file slice: for a GGUF model before 0.2's M7, its memory map), with their MiB;
- pbar when a ComfyUI progress bar is created (a sampler creates one right before it loads the model and
  starts, so the first step includes moving the weights to the GPU), step on every update.
Every record has t (time.time(), aligned with bench/comfy_server.py's monitor) and pc (time.perf_counter()).
Steps are not synchronized with the GPU (as in a normal run), so one step's time can spill into the next; the
mean over the steps after the first is the throughput.

With $GGUF_BENCH_PROFILE (a directory) set, sampler steps $GGUF_BENCH_PROFILE_STEPS (default 3:6) of every
prompt run under torch.profiler (the whole prompt with GGUF_BENCH_PROFILE_STEPS=prompt, for jobs without a
sampler), with the pack's dequantization and ComfyUI's LoRA math as labelled ranges (gguf.dequant,
lora.calculate_weight); <dir>/<prompt_id>.json gets GPU busy time, kernel and CPU time per range, per kernel and
per CPU op (summarize_events).

Nodes (ported from the November 2026 benchmark's helper pack), for suites that sample large video models from a
conditioning encoded once, so the 12B / 32B text encoders stay out of the timed jobs: BenchSaveCond /
BenchLoadCond (a CONDITIONING in $GGUF_BENCH_CONDCACHE/<name>.pt), BenchMiniMaxEmptyLatent (the empty AV latent
MiniMaxH3ImageToVideo makes for text-to-video) and BenchSaveLatentAny (any LATENT, AV latents included, as
output/<name>.safetensors, where bench/e2e.py's outputs() finds it).
"""
import itertools
import json
import os
import threading
import time

import torch

import comfy.utils
import execution

_PATH = os.environ.get("GGUF_BENCH_PERF")
_lock = threading.Lock()
_state = {"prompt": None}
_ids = itertools.count(1)  # id() of a freed progress bar can be reused


def _write(rec):
    rec["t"], rec["pc"] = time.time(), time.perf_counter()
    with _lock, open(_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _cuda_peaks():
    try:
        torch.cuda.synchronize()
        return {"peak_allocated": torch.cuda.max_memory_allocated(), "peak_reserved": torch.cuda.max_memory_reserved()}
    except Exception as e:  # e.g. an allocator backend without peak statistics
        return {"peak_error": f"{type(e).__name__}: {e}"[:200]}


def _mallinfo():
    """glibc's heap at the end of a prompt, all arenas: in use, free inside the heaps (held by the process, not
    returned to the system) and in mmapped chunks, MiB. Empty where there is no glibc mallinfo2 (2.33+)."""
    try:
        import ctypes

        class MallInfo2(ctypes.Structure):
            _fields_ = [(n, ctypes.c_size_t) for n in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks",
                                                       "fsmblks", "uordblks", "fordblks", "keepcost")]
        libc = ctypes.CDLL("libc.so.6")
        libc.mallinfo2.restype = MallInfo2
        m = libc.mallinfo2()
        return {"heap_used_mib": round(m.uordblks / 2**20, 1), "heap_free_mib": round(m.fordblks / 2**20, 1),
                "heap_mmap_mib": round(m.hblkhd / 2**20, 1)}
    except Exception:
        return {}


_slices = {"file_slice_reads": 0, "file_slice_mib": 0.0, "pinned_copies": 0, "memory_copies": 0, "memory_copy_mib": 0.0}


def _count_file_slices():
    """Count comfy.memory_management.read_tensor_file_slice_into's leaf calls (a QuantizedTensor recurses into its
    raw blocks): True is a read from the file; on False ComfyUI copies the tensor itself, from a pinned buffer of
    comfy-aimdo (its storage has _comfy_hostbuf) or from other memory."""
    try:
        import comfy.memory_management as mm
        read = mm.read_tensor_file_slice_into
    except (ImportError, AttributeError):
        return

    def read_tensor_file_slice_into(tensor, *args, **kwargs):
        ok = read(tensor, *args, **kwargs)
        if not hasattr(tensor, "_qdata"):
            mib = tensor.numel() * tensor.element_size() / 2**20
            if ok:
                _slices["file_slice_reads"] += 1
                _slices["file_slice_mib"] += mib
            elif getattr(tensor.untyped_storage(), "_comfy_hostbuf", None) is not None:
                _slices["pinned_copies"] += 1
            else:
                _slices["memory_copies"] += 1
                _slices["memory_copy_mib"] += mib
        return ok
    mm.read_tensor_file_slice_into = read_tensor_file_slice_into


def _take_slices():
    out = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in _slices.items()}
    for k in _slices:
        _slices[k] = 0
    return out


if _PATH:
    _count_file_slices()
    _execute = execution.PromptExecutor.execute
    _init = comfy.utils.ProgressBar.__init__
    _update = comfy.utils.ProgressBar.update_absolute

    def execute(self, prompt, prompt_id, *args, **kwargs):
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
        _state["prompt"] = prompt_id
        _write({"e": "prompt_start", "prompt": prompt_id})
        try:
            return _execute(self, prompt, prompt_id, *args, **kwargs)
        finally:
            _write({"e": "prompt_end", "prompt": prompt_id, **(_cuda_peaks() if torch.cuda.is_available() else {}),
                    **_mallinfo(), **_take_slices()})
            _state["prompt"] = None

    def init(self, total, *args, **kwargs):
        _init(self, total, *args, **kwargs)
        self._gguf_bench_id = next(_ids)
        _write({"e": "pbar", "id": self._gguf_bench_id, "total": total, "prompt": _state["prompt"]})

    def update_absolute(self, value, total=None, preview=None):
        _write({"e": "step", "id": getattr(self, "_gguf_bench_id", None), "value": value, "total": total if total is not None else self.total,
                "prompt": _state["prompt"]})
        if _PROFILE:
            _profile_step(value)
        return _update(self, value, total, preview)

    _PROFILE = os.environ.get("GGUF_BENCH_PROFILE")
    _PSPEC = os.environ.get("GGUF_BENCH_PROFILE_STEPS", "3:6")
    _PSTEPS = None if _PSPEC == "prompt" else tuple(int(x) for x in _PSPEC.split(":"))  # None: the whole prompt
    _RANGES = ("gguf.dequant", "lora.calculate_weight")
    _prof = {"p": None, "done": set(), "patched": False}

    def _label(fn, name):
        def wrapped(*args, **kwargs):
            with torch.profiler.record_function(name):
                return fn(*args, **kwargs)
        return wrapped

    def _patch_ranges():
        """Label the pack's dequantization (the name its layers call) and ComfyUI's LoRA math."""
        import sys
        import comfy.lora
        for mod in list(sys.modules.values()):
            if getattr(mod, "GGMLLayer", None) is not None and callable(getattr(mod, "dequantize_tensor", None)):
                mod.dequantize_tensor = _label(mod.dequantize_tensor, "gguf.dequant")
        comfy.lora.calculate_weight = _label(comfy.lora.calculate_weight, "lora.calculate_weight")
        _prof["patched"] = True

    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _start():
        _sync()
        acts = [torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
        _prof["p"] = torch.profiler.profile(activities=acts)
        _prof["p"].__enter__()
        _prof["t0"] = time.perf_counter()

    def _union_us(intervals):
        total, end = 0.0, None
        for s, e in sorted(intervals):
            if end is None or s > end:
                total, end = total + e - s, e
            elif e > end:
                total, end = total + e - end, e
        return total

    def summarize_events(events, wall):
        """Attribution from the raw events (key_averages lists a kernel twice, once under the op that launched it):
        - device events (kernels, copies, memsets; the annotations left out): GPU busy time (union of the intervals)
          and the time per kernel name;
        - per range: kernel_us, the device time of everything launched inside it (no idle time), gpu_span_us, its
          GPU-side extent from first to last kernel (idle gaps included: the GPU waiting for the next launch), and
          cpu_us, the time the CPU spent inside it;
        - self CPU time per op, for runs on the CPU."""
        from torch.autograd import DeviceType
        dev = [e for e in events if e.device_type != DeviceType.CPU and not e.is_user_annotation]
        kernels, cpu_ops, ranges = {}, {}, {}
        for e in dev:
            k = kernels.setdefault(e.name[:160], [0, 0.0])
            k[0], k[1] = k[0] + 1, k[1] + e.time_range.elapsed_us()
        for e in events:
            if e.name in _RANGES:
                r = ranges.setdefault(e.name, {"count": 0, "kernel_us": 0.0, "gpu_span_us": 0.0, "cpu_us": 0.0})
                if e.device_type == DeviceType.CPU:
                    r["count"] += 1
                    r["kernel_us"] += e.device_time_total
                    r["cpu_us"] += e.cpu_time_total
                else:
                    r["gpu_span_us"] += e.time_range.elapsed_us()
            elif e.device_type == DeviceType.CPU and not e.is_async:
                c = cpu_ops.setdefault(e.name[:160], [0, 0.0])
                c[0], c[1] = c[0] + 1, c[1] + e.self_cpu_time_total
        top = lambda d, key: [{"name": n, "count": c, key: round(t, 1)} for n, (c, t) in sorted(d.items(), key=lambda kv: -kv[1][1])]  # noqa: E731
        return {"wall_s": wall, "gpu_busy_us": _union_us([(e.time_range.start, e.time_range.end) for e in dev]),
                "kernel_us_total": sum(v[1] for v in kernels.values()), "ranges": ranges,
                "top_kernels": top(kernels, "device_us")[:60], "top_cpu_ops": top(cpu_ops, "self_cpu_us")[:40]}

    def _stop(key):
        _sync()
        wall = time.perf_counter() - _prof["t0"]
        p, _prof["p"] = _prof["p"], None
        p.__exit__(None, None, None)
        _prof["done"].add(key)
        out = {"steps": list(_PSTEPS) if _PSTEPS else "prompt", **summarize_events(p.events(), wall)}
        os.makedirs(_PROFILE, exist_ok=True)
        with open(os.path.join(_PROFILE, f"{key}.json"), "w") as f:
            json.dump(out, f, indent=1)

    def _profile_step(value):
        key = _state["prompt"]
        if _PSTEPS is None:
            return
        if _prof["p"] is None and value == _PSTEPS[0] and key not in _prof["done"]:
            _start()
        elif _prof["p"] is not None and value == _PSTEPS[1]:
            _stop(key)

    _execute_profiled = execute

    def execute(self, prompt, prompt_id, *args, **kwargs):  # noqa: F811 - adds the lazy patching to the wrapper above
        if _PROFILE and not _prof["patched"]:
            _patch_ranges()
        if not (_PROFILE and _PSTEPS is None):
            return _execute_profiled(self, prompt, prompt_id, *args, **kwargs)
        _start()  # GGUF_BENCH_PROFILE_STEPS=prompt: jobs without sampler steps, e.g. a text encoder
        try:
            return _execute_profiled(self, prompt, prompt_id, *args, **kwargs)
        finally:
            _stop(prompt_id)

    execution.PromptExecutor.execute = execute
    comfy.utils.ProgressBar.__init__ = init
    comfy.utils.ProgressBar.update_absolute = update_absolute

_CONDCACHE = os.environ.get("GGUF_BENCH_CONDCACHE", "")


class BenchSaveCond:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",), "name": ("STRING", {"default": "cond"})}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = "bench"

    def save(self, conditioning, name):
        os.makedirs(_CONDCACHE, exist_ok=True)
        cpu = [[c[0].detach().cpu(), {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in c[1].items()}] for c in conditioning]
        torch.save(cpu, os.path.join(_CONDCACHE, name + ".pt"))
        return {}


class BenchLoadCond:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"name": ("STRING", {"default": "cond"})}}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "load"
    CATEGORY = "bench"

    def load(self, name):
        return (torch.load(os.path.join(_CONDCACHE, name + ".pt"), weights_only=False),)


class BenchMiniMaxEmptyLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"width": ("INT", {"default": 608}), "height": ("INT", {"default": 352}), "length": ("INT", {"default": 22})}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "make"
    CATEGORY = "bench"

    def make(self, width, height, length):
        from comfy_extras.nodes_minimax_h3 import _empty_av_latent
        return (_empty_av_latent(width, height, length)[0],)


class BenchSaveLatentAny:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "name": ("STRING", {"default": "latent"})}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = "bench"

    def save(self, samples, name):
        import folder_paths
        x = samples["samples"]
        from safetensors.torch import save_file
        parts = [t.detach().cpu() for t in x.tensors] if hasattr(x, "tensors") else [x.detach().cpu()]
        out = folder_paths.get_output_directory()
        os.makedirs(out, exist_ok=True)  # ComfyUI creates it lazily, in its own save nodes
        save_file({f"part{i}": t.contiguous() for i, t in enumerate(parts)}, os.path.join(out, name + ".safetensors"))
        return {}


NODE_CLASS_MAPPINGS = {"BenchSaveCond": BenchSaveCond, "BenchLoadCond": BenchLoadCond,
                       "BenchMiniMaxEmptyLatent": BenchMiniMaxEmptyLatent, "BenchSaveLatentAny": BenchSaveLatentAny}
