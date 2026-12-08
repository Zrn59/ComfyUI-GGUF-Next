# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Old-vs-new comparators (PLAN.md M2): the v0.1.3 baseline (git archive into .cache/baseline/<ref>) and the
current code run the same scenarios, each scenario in a fresh interpreter of its own (bench/worker.py), so a
result depends on nothing that ran before it in the process. Tensors are compared bit for bit (NaN payloads
and signed zeros included), the JSON results for equality. Baseline outputs are cached per environment
(Python, torch, CUDA, GPU, gguf, ComfyUI, scenario code, pinned variables) under .cache/compare.

    COMFYUI_PATH=~/AI/ComfyUI python bench/compare.py                       # quick set, cpu (+cuda if present)
    python bench/compare.py --scenarios kernels,state_dicts --devices cuda
    python bench/compare.py --determinism                                   # baseline twice first (noise floor)
    python bench/compare.py --scenarios real_files --real ~/AI/ComfyUI/models/unet/anima-turbo-v1.1-Q4_K_M.gguf
    python bench/compare.py --scenarios real_files --real all             # every GGUF under <ComfyUI>/models

Exit status 0 when every scenario is identical (differences listed in INTENDED are reported, not failed), 1 otherwise.
Report: .cache/compare/report.json
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bitwise  # noqa: E402
import common  # noqa: E402
import corpus  # noqa: E402

QUICK = ["kernels", "state_dicts", "layers", "lora", "compile", "compile_kernels", "interop", "nodes", "options"]

# Results that differ from 0.1.3 on purpose: scenario -> {tensor name or result path (prefix): why}. Only where 0.1.3
# raised an error (no output to keep) or under a documented exception (PLAN.md §4.2). Such differences are listed
# as intended and don't fail the comparison; any other difference still does.
_SAVE = "M5: saving a GGUF model works (0.1.3: RuntimeError)"
_MERGE = "M5: merging GGUF models works (0.1.3: RuntimeError)"
_DEQ = "M5: get_key_patches hands out quantized weights dequantized (0.1.3: raw blocks as values)"
_HOOKS = "M6: hook (scheduled) LoRAs reach quantized weights (E3; 0.1.3 skipped them)"
INTENDED = {
    "interop": {
        "save/": _SAVE, "/facts/save": _SAVE,
        "merge/": _MERGE, "/facts/merge_forward": _MERGE,
        "/facts/merge_largest_flag": "M5: the VRAM estimate's temp.weight entry stays out of get_key_patches "
                                     "(0.1.3: AttributeError)",
        "/merge_largest_flag_values": _DEQ,
        "/merge_plain_values/conv.weight": _DEQ, "/merge_plain_values/lin1.weight": _DEQ,
        "/merge_plain_values/lin2.weight": _DEQ,
        "hooks_0.2/": _HOOKS, "/facts_0.2": _HOOKS,
    },
    # the 0.2 default next to 0.1.3's result, which the side computes through GGUF Legacy Processing (v0.1.3)
    "options": {"0.2/": "M6: per-model dequant_dtype and compile_dequant (E1, E2), the precise tier (E5)"},
}


def _intended(scenario, name):
    for prefix, why in INTENDED.get(scenario, {}).items():
        if name == prefix or name.startswith(prefix if prefix.endswith("/") else prefix + "/"):
            return why
    return None


def split_intended(scenario, result):
    """Move the intended differences of a compare_outputs result to result["intended"]."""
    intended = []
    for k in list(result["tensor_diffs"]):
        why = _intended(scenario, k)
        if why:
            intended.append(f"{k}: {result['tensor_diffs'].pop(k)} ({why})")
    keep = []
    for line in result["meta_diffs"]:
        why = _intended(scenario, line.split(": ", 1)[0])
        if why:
            intended.append(f"{line[:160]} ({why})")
        else:
            keep.append(line)
    result["meta_diffs"] = keep
    result["intended"] = intended
    return result
ALL = QUICK + ["real_files"]


def env_key(comfy, device, real):
    import gguf
    import torch
    parts = [sys.version.split()[0], torch.__version__, str(torch.version.cuda), device,
             torch.cuda.get_device_name(0) if device == "cuda" else "", getattr(gguf, "__version__", ""),
             _comfy_version(comfy), corpus.CORPUS_VERSION]
    parts += [f"{p}:{os.path.getsize(p)}:{int(os.path.getmtime(p))}" for p in real]
    parts.append("process-per-scenario,private-inductor-cache," + json.dumps(common.PINNED_ENV, sort_keys=True))
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


def _comfy_version(comfy):
    try:
        with open(os.path.join(comfy, "comfyui_version.py")) as f:
            return f.read().split('"')[1]
    except Exception:
        return ""


def real_paths(spec, comfy):
    """--real: comma-separated files, or "all" = every GGUF under <ComfyUI>/models. mmproj files are left out:
    the CLIP loader merges them into their text encoder."""
    if spec.strip() == "all":
        paths = sorted(glob.glob(os.path.join(comfy, "models", "**", "*.gguf"), recursive=True))
        return [p for p in paths if "mmproj" not in os.path.basename(p).lower()]
    return [os.path.abspath(os.path.expanduser(p)) for p in spec.split(",") if p]


def run_worker(pack, comfy, device, scenarios, corpus_dir, real, out, log):
    """Every scenario in a fresh interpreter (logs: <log>-<scenario>.log), because baseline results are cached
    per scenario and a process carries state from one scenario to the next: torch.compile caches, and lookup
    tables built on first use (0.1.3's compiled IQ dequant in bf16 rounds differently when an earlier eager
    call has already built the bf16 grid)."""
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.dirname(log), exist_ok=True)
    for s in scenarios:
        cmd = [sys.executable, os.path.join(HERE, "worker.py"), "--pack", pack, "--comfy", comfy, "--device", device,
               "--scenarios", s, "--corpus", corpus_dir, "--real", ",".join(real), "--out", out]
        path = f"{log}-{s}.log"
        with open(path, "w") as f:
            res = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=7200, check=False,
                                 env=common.compile_env(os.path.join(out, "inductor-cache")))
        if res.returncode != 0:
            with open(path) as f:
                tail = f.read()[-4000:]
            raise RuntimeError(f"worker failed for {pack} on {device}, {s} (log {path}):\n{tail}")


def load_side(out, scenario):
    from safetensors.torch import load_file
    with open(os.path.join(out, f"{scenario}.json"), encoding="utf-8") as f:
        meta = json.load(f)
    path = os.path.join(out, f"{scenario}.safetensors")
    return (load_file(path) if os.path.exists(path) else {}), meta


def json_diff(a, b, path="", out=None, limit=40):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'baseline' if k in a else 'candidate'}")
            else:
                json_diff(a[k], b[k], f"{path}/{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            json_diff(x, y, f"{path}[{i}]", out, limit)
    elif a != b:
        out.append(f"{path}: {json.dumps(a, default=repr)[:200]} -> {json.dumps(b, default=repr)[:200]}")
    return out


def compare_outputs(base_dir, cand_dir, scenario):
    tb, mb = load_side(base_dir, scenario)
    tc, mc = load_side(cand_dir, scenario)
    tdiff = bitwise.compare_dicts(tb, tc)
    return {"tensors": len(tb), "tensor_diffs": tdiff, "meta_diffs": json_diff(mb["result"], mc["result"]),
            "env_diffs": json_diff(mb["env"], mc["env"]), "seconds": [mb["seconds"], mc["seconds"]]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--comfy", default=os.environ.get("COMFYUI_PATH"))
    ap.add_argument("--baseline", default=common.BASELINE_REF)
    ap.add_argument("--candidate", default=common.REPO)
    ap.add_argument("--scenarios", default=",".join(QUICK))
    ap.add_argument("--devices", default=None, help="cpu,cuda (default: cpu, plus cuda when available)")
    ap.add_argument("--real", default="", help='local GGUF files for the real_files scenario: comma-separated, or "all"')
    ap.add_argument("--determinism", action="store_true", help="run the baseline twice and compare it with itself")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--report", default=os.path.join(common.CACHE, "compare", "report.json"))
    args = ap.parse_args(argv)
    if not args.comfy:
        ap.error("--comfy or COMFYUI_PATH is required")
    import gguf
    import torch
    scenarios = [s for s in args.scenarios.split(",") if s]
    devices = args.devices.split(",") if args.devices else (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    comfy = os.path.abspath(os.path.expanduser(args.comfy))
    real = real_paths(args.real, comfy)
    if "real_files" in scenarios and not real:
        ap.error("real_files needs --real")
    corpus_dir = corpus.build(gguf, os.path.join(common.CACHE, "compare"))
    baseline = common.baseline_path(args.baseline)
    candidate = os.path.abspath(args.candidate)
    root = os.path.join(common.CACHE, "compare")
    report = {"baseline": args.baseline, "candidate": candidate, "comfyui": comfy, "devices": {}}
    failed = False
    for device in devices:
        key = env_key(comfy, device, real)
        bdirs = {s: os.path.join(root, f"baseline-{args.baseline}", key, device, f"{s}-{common.scenario_code_hash(s)}")
                 for s in scenarios}
        missing = [s for s in scenarios if args.no_cache or not os.path.exists(os.path.join(bdirs[s], f"{s}.json"))]
        if missing:
            print(f"[{device}] baseline {args.baseline}: {', '.join(missing)}", flush=True)
            tmp = os.path.join(root, f"baseline-{device}-new")
            shutil.rmtree(tmp, ignore_errors=True)
            run_worker(baseline, comfy, device, missing, corpus_dir, real, tmp, os.path.join(root, "logs", f"baseline-{device}"))
            for s in missing:
                shutil.rmtree(bdirs[s], ignore_errors=True)
                os.makedirs(bdirs[s])
                for ext in (".json", ".safetensors"):
                    if os.path.exists(os.path.join(tmp, s + ext)):
                        shutil.move(os.path.join(tmp, s + ext), os.path.join(bdirs[s], s + ext))
        cdir = os.path.join(root, "candidate", device)
        shutil.rmtree(cdir, ignore_errors=True)
        print(f"[{device}] candidate: {', '.join(scenarios)}", flush=True)
        run_worker(candidate, comfy, device, scenarios, corpus_dir, real, cdir, os.path.join(root, "logs", f"candidate-{device}"))
        results = {s: split_intended(s, compare_outputs(bdirs[s], cdir, s)) for s in scenarios}
        if args.determinism:
            rdir = os.path.join(root, f"baseline-{args.baseline}-rerun", device)
            shutil.rmtree(rdir, ignore_errors=True)
            print(f"[{device}] baseline again (determinism)", flush=True)
            run_worker(baseline, comfy, device, scenarios, corpus_dir, real, rdir, os.path.join(root, "logs", f"rerun-{device}"))
            for s in scenarios:
                rerun = compare_outputs(bdirs[s], rdir, s)
                results[s]["determinism"] = {"tensor_diffs": rerun["tensor_diffs"], "meta_diffs": rerun["meta_diffs"]}
        report["devices"][device] = results
        for s, r in results.items():
            det = r.get("determinism")
            nondet = det and (det["tensor_diffs"] or det["meta_diffs"])
            same = not r["tensor_diffs"] and not r["meta_diffs"]
            failed |= not same
            status = "identical" if same else f"DIFFERENT ({len(r['tensor_diffs'])} tensors, {len(r['meta_diffs'])} results)"
            if same and r["intended"]:
                status += f" (+{len(r['intended'])} intended differences)"
            if det is not None:
                status += "; baseline deterministic" if not nondet else "; BASELINE NOT DETERMINISTIC"
            print(f"  {device:4} {s:12} {r['tensors']:6} tensors  {status}  ({r['seconds'][0]}s / {r['seconds'][1]}s)")
            for k, v in list(r["tensor_diffs"].items())[:8]:
                print(f"      {k}: {v}")
            for line in r["meta_diffs"][:8]:
                print(f"      {line}")
            for line in r["intended"][:12]:
                print(f"      intended: {line}")
    common.dump_json(args.report, report)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
