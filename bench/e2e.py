# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
End-to-end comparator (PLAN.md M2): real workflows through a headless ComfyUI server, once per side; final
latents and conditionings are compared bit for bit, and so are the memory decisions (the batch shape of
every apply_model call, logged by bench/helper_nodes; full loads with their size, partial loads, dynamic
VRAM staging, unloads, parsed from the server log). R4: the baseline runs twice in fresh servers first; a
job whose two baseline runs give different outputs is classified as non-deterministic: its values are not
compared, but its status, the names, dtypes and shapes of its outputs and its decisions still are. Decisions
that vary between the two baseline runs are not held against the candidate. A job that fails in the
baseline must fail the same way in the candidate. Every server runs with common.PINNED_ENV and a private,
empty inductor cache. Baseline runs are cached per environment.

Each run is a throwaway ComfyUI instance (--base-directory) whose custom_nodes hold only the pack under test
and the helper pack; models come from the ComfyUI checkout through extra_model_paths. Jobs run in one server
per configuration, in order, like a user queueing prompts (ComfyUI's node cache shares loaders between
jobs). Prompts carry every widget value, optional ones included, as the frontend sends them.

    python bench/e2e.py --comfy ~/AI/ComfyUI                                   # all configurations
    python bench/e2e.py --comfy ~/AI/ComfyUI --configs default --jobs anima_512_cfg1
    python bench/e2e.py --comfy ~/AI/ComfyUI --runs candidate --configs default   # smoke test, no baseline
    python bench/e2e.py --comfy ~/AI/ComfyUI --flags=--disable-dynamic-vram    # added to every configuration

Exit status 0 when every deterministic job is identical (outputs and decisions), 1 otherwise.
Report: .cache/e2e/report.json
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bitwise  # noqa: E402
import common  # noqa: E402

PROMPT = "1girl, solo, silver hair, red eyes, looking at viewer, upper body, white background"
NEG = "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia"
ANIMA = ("unet", "anima-turbo-v1.1-Q4_K_M.gguf")
ANIMA_TE = ("text_encoders", "miaomiaoHarem_anima15_txt.safetensors")
ANIMA_LORA = ("loras", "anima-turbo-lora-v0.2.safetensors")
MODELS = (ANIMA, ANIMA_TE, ANIMA_LORA)

ADVANCED = {"dequant_dtype": "default", "patch_dtype": "default", "patch_on_device": False, "compile_dequant": False,
            "mmap_policy": "auto", "model_dtype": "default", "dynamic_vram": "off"}  # the widgets' defaults


def basic_unet():
    return {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": ANIMA[1]}}


def advanced_unet(**changes):
    return {"class_type": "UnetLoaderGGUFAdvanced", "inputs": dict(ADVANCED, unet_name=ANIMA[1], **changes)}


def anima(job, unet=None, lora=None, cfg=1.0, size=512, steps=4, seed=42, compile_model=False, legacy=False, backend=None):
    wf = {
        "unet": unet or basic_unet(),
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": ANIMA_TE[1], "type": "stable_diffusion", "device": "default"}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT, "clip": ["clip", 0]}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["clip", 0]}},
        "latent": {"class_type": "EmptyLatentImage", "inputs": {"width": size, "height": size, "batch_size": 1}},
    }
    model = ["unet", 0]
    if lora:
        wf["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": lora, "strength_model": 1.0}}
        model = ["lora", 0]
    if legacy:  # GGUF Legacy Processing (v0.1.3), where the side has it: the other side runs 0.1.3's own workflow
        wf["legacy"] = {"class_type": "GGUFLegacyProcessing", "inputs": {"model": model}}
        model = ["legacy", 0]
    if backend is not None:  # GGUF Backend Options (M11): {"precise_dequant", "lora_mode", "lora_vram_reserve"}
        inputs = dict({"precise_dequant": False, "lora_mode": "exact", "lora_vram_reserve": False}, **backend)
        wf["backend"] = {"class_type": "GGUFBackendOptions", "inputs": dict(inputs, model=model)}
        model = ["backend", 0]
    if compile_model:
        wf["compile"] = {"class_type": "TorchCompileModel", "inputs": {"model": model, "backend": "inductor"}}
        model = ["compile", 0]
    wf["sampler"] = {"class_type": "KSampler", "inputs": {
        "model": model, "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0], "seed": seed,
        "steps": steps, "cfg": cfg, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}}
    wf["save"] = {"class_type": "SaveLatent", "inputs": {"samples": ["sampler", 0], "filename_prefix": job}}
    return wf


def clip_gguf_encode(job):
    """CLIPLoaderGGUF given a .safetensors encoder (no GGUF metadata, tokenizer from ComfyUI's defaults)."""
    return {"clip": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": ANIMA_TE[1], "type": "stable_diffusion", "device": "default"}},
            "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT, "clip": ["clip", 0]}},
            "save": {"class_type": "BenchSaveConditioning", "inputs": {"conditioning": ["pos", 0], "filename": job}}}


JOBS = {
    "anima_512_cfg1": lambda j: anima(j),
    "anima_512_cfg4": lambda j: anima(j, cfg=4.0),
    "anima_512_lora": lambda j: anima(j, lora=ANIMA_LORA[1]),
    "clip_gguf_safetensors": clip_gguf_encode,
    "anima_512_adv_target": lambda j: anima(j, unet=advanced_unet(dequant_dtype="target")),
    "anima_512_fp16": lambda j: anima(j, unet=advanced_unet(model_dtype="float16")),
    "anima_512_bf16": lambda j: anima(j, unet=advanced_unet(model_dtype="bfloat16")),
    "anima_512_dynamic": lambda j: anima(j, unet=advanced_unet(dynamic_vram="on")),
    "anima_512_dynamic_lora": lambda j: anima(j, unet=advanced_unet(dynamic_vram="on"), lora=ANIMA_LORA[1]),
    "anima_512_torch_compile": lambda j: anima(j, compile_model=True),
    "anima_512_compile_dequant": lambda j: anima(j, unet=advanced_unet(compile_dequant=True)),
    "anima_512_lora_legacy": lambda j, legacy=False: anima(j, lora=ANIMA_LORA[1], legacy=legacy),
    "anima_512_compile_dequant_legacy": lambda j, legacy=False: anima(j, unet=advanced_unet(compile_dequant=True), legacy=legacy),
}
# jobs whose workflow passes the model through GGUF Legacy Processing on a side that has the node
LEGACY_JOBS = {"anima_512_lora_legacy", "anima_512_compile_dequant_legacy"}
# Differences made on purpose (PLAN.md §4.2), by configuration/job: the outputs may differ from 0.1.3's, nothing else
# may (status, output names, dtypes and shapes, decisions). The same workflow through GGUF Legacy Processing is a
# job of its own, compared bit for bit.
INTENDED = {
    "compile/anima_512_compile_dequant": "E5: compile_dequant=True dequantizes in fp32 with one rounding, 0.1.3 with "
                                         "inductor's roundings; through the Legacy node: legacy/anima_512_compile_dequant_legacy",
}
# One server per configuration, jobs in this order. v0.1.3 state that leaks between jobs decides the order:
# dequant_dtype/patch_dtype are class attributes set by every loader run (exception E1), and compile_dequant
# is a process-wide switch (E2), so the compile jobs get their own server and compile_dequant runs last.
# Each configuration keeps its memory decision away from the edge, so the decisions themselves are comparable:
# Anima Q4_K_M has ~150 MB of headroom on a 4 GB card with ComfyUI's default 400 MB reserve, and whether it
# then loads fully depends on what other programs hold in VRAM; the partial configuration leaves no doubt either.
CONFIGS = {
    "default": (["--reserve-vram", "0"], ["anima_512_cfg1", "anima_512_cfg4", "anima_512_lora", "clip_gguf_safetensors", "anima_512_adv_target",
                     "anima_512_fp16", "anima_512_bf16", "anima_512_dynamic", "anima_512_dynamic_lora"]),
    # less VRAM than the model needs: the classic path loads partially (lowvram), LoRA patches on offloaded layers
    "partial": (["--reserve-vram", "2.5"], ["anima_512_cfg1", "anima_512_lora"]),
    "compile": (["--reserve-vram", "0"], ["anima_512_torch_compile", "anima_512_compile_dequant"]),
    # GGUF Legacy Processing (v0.1.3) on the side that has it, 0.1.3's workflow without it on the other: the same
    # images and decisions (a server of its own, so that both sides load each model once; compile_dequant last)
    "legacy": (["--reserve-vram", "0"], ["anima_512_lora_legacy", "anima_512_compile_dequant_legacy"]),
}

ANSI = re.compile(r"\x1b\[[0-9;]*m")
# Server log lines that record a memory decision: (pattern, event, groups that must match, groups kept as info).
# A full load's size is model_size(), deterministic (and the GGUF VRAM accounting, PLAN.md R2); a partial
# load's split and the usable figure depend on free VRAM, so they are info.
EVENTS = [
    (re.compile(r"Requested to load (\S+)"), "request", (1,), ()),
    (re.compile(r"loaded completely;.*?([\d.]+) MB loaded, full load: (\w+)"), "load_full", (1, 2), ()),
    (re.compile(r"loaded partially;.*?([\d.]+) MB loaded, ([\d.]+) MB offloaded, ([\d.]+) MB buffer reserved, lowvram patches: (\d+)"),
     "load_partial", (4,), (1, 2, 3)),
    (re.compile(r"Model (\S+) prepared for dynamic VRAM loading\. (\d+)MB Staged\. (\d+) patches attached"), "dynamic", (1, 2, 3), ()),
    (re.compile(r"Unloaded partially: ([\d.]+) MB freed"), "unload_partial", (), (1,)),
    (re.compile(r"([1-9]\d*) models unloaded"), "unloaded", (1,), ()),  # "0 models unloaded" decides nothing
    # a weight adapter that failed (ComfyUI logs "ERROR <adapter> <key> <error>" and leaves the weight unpatched: an
    # out-of-memory error in a LoRA's matmul silently drops it from that layer, and the image changes)
    (re.compile(r"ERROR (lora|loha|lokr|glora|oft|boft|diff|set) (\S+) (.+)"), "patch_failed", (1, 2), (3,)),
]
STARTUP = re.compile(r"Using \S+ attention|Set vram state|DynamicVRAM|cuda malloc|Device:|pytorch version|ComfyUI version")


def _get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def _post(url, data):
    req = urllib.request.Request(url, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read()), None
    except urllib.error.HTTPError as e:
        return None, e.read().decode(errors="replace")[:2000]


def _pinned_flags(comfy):
    """ComfyUI behaviour the comparison must not depend on (PLAN.md R3): no network, and classic node caching
    instead of the default RAM-pressure cache, which drops cached outputs (re-running text encoders, reloading
    models) depending on how much RAM other programs leave free."""
    with open(os.path.join(comfy, "comfy", "cli_args.py"), encoding="utf-8") as f:
        text = f.read()
    flags = ["--offline"] if '"--offline"' in text else ["--disable-api-nodes"] if '"--disable-api-nodes"' in text else []
    return flags + (["--cache-classic"] if '"--cache-classic"' in text else [])


def _comfy_version(comfy):
    try:
        with open(os.path.join(comfy, "comfyui_version.py")) as f:
            return f.read().split('"')[1]
    except Exception:
        return ""


def env_key(comfy, config, jobs, flags):
    import torch
    parts = [sys.version.split()[0], torch.__version__, str(torch.version.cuda),
             torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", _comfy_version(comfy),
             common.file_sha(__file__, os.path.join(HERE, "helper_nodes", "__init__.py")), config, ",".join(jobs), " ".join(flags),
             "private-inductor-cache," + json.dumps(common.PINNED_ENV, sort_keys=True)]
    for folder, name in MODELS:
        p = os.path.join(comfy, "models", folder, name)
        parts.append(f"{name}:{os.path.getsize(p)}:{int(os.path.getmtime(p))}" if os.path.exists(p) else f"{name}:missing")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


def _instance(inst, pack, comfy):
    shutil.rmtree(inst, ignore_errors=True)
    os.makedirs(os.path.join(inst, "custom_nodes"))
    os.symlink(os.path.abspath(pack), os.path.join(inst, "custom_nodes", "ComfyUI-GGUF-Next"))
    os.symlink(os.path.join(HERE, "helper_nodes"), os.path.join(inst, "custom_nodes", "gguf_bench_helpers"))
    models = os.path.join(comfy, "models")
    with open(os.path.join(inst, "extra_model_paths.yaml"), "w") as f:
        f.write("shared:\n" + "".join(f"    {k}: {os.path.join(models, k)}\n" for k in (
            "text_encoders", "clip", "loras", "vae", "diffusion_models", "unet")))


def run_side(name, inst, pack, comfy, jobs, port, flags):
    """Start a fresh server for one side and configuration, queue the jobs one after another, record per-job results."""
    _instance(inst, pack, comfy)
    dec_path, log_path = os.path.join(inst, "decisions.jsonl"), os.path.join(inst, "server.log")
    env = dict(common.compile_env(os.path.join(inst, "inductor-cache")), GGUF_BENCH_DECISIONS=dec_path, PYTHONUNBUFFERED="1")
    cmd = [sys.executable, os.path.join(comfy, "main.py"), "--listen", "127.0.0.1", "--port", str(port),
           "--base-directory", inst, "--extra-model-paths-config", os.path.join(inst, "extra_model_paths.yaml"),
           "--disable-auto-launch", *_pinned_flags(comfy), *flags]
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True, cwd=inst)
    base, results = f"http://127.0.0.1:{port}", {}
    try:
        for _ in range(300):
            try:
                _get(base + "/system_stats", timeout=2)
                break
            except Exception:
                if proc.poll() is not None:
                    raise RuntimeError(f"{name}: server exited during startup, see {log_path}") from None
                time.sleep(1)
        else:
            raise RuntimeError(f"{name}: server did not start within 300 s, see {log_path}")
        for job in jobs:
            with open(dec_path, "a") as f:
                f.write(json.dumps({"event": "job", "name": job}) + "\n")
            log_start, t0 = os.path.getsize(log_path), time.time()
            build = JOBS[job]
            wf = build(job, legacy=os.path.exists(os.path.join(pack, "nodes_extra.py"))) if job in LEGACY_JOBS else build(job)
            res, error = _post(base + "/prompt", {"prompt": wf})
            status = {"status_str": "rejected", "messages": [["rejected", {"exception_message": error}]]} if error else None
            while status is None:
                hist = _get(base + f"/history/{res['prompt_id']}")
                if res["prompt_id"] in hist:
                    status = hist[res["prompt_id"]].get("status", {})
                elif proc.poll() is not None:
                    raise RuntimeError(f"{name}: server died during {job}, see {log_path}")
                elif time.time() - t0 > 1800:
                    raise RuntimeError(f"{name}: {job} did not finish within 30 minutes")
                else:
                    time.sleep(0.5)
            with open(log_path, errors="replace") as f:
                f.seek(log_start)
                job_log = f.read()
            results[job] = {"status": status.get("status_str"), "seconds": round(time.time() - t0, 1),
                            "errors": [m for m in status.get("messages", []) if m[0] in ("execution_error", "rejected")],
                            "events": _parse_events(job_log)}
            print(f"  {name:15} {job:26} {results[job]['status']:8} {results[job]['seconds']:6.1f}s", flush=True)
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        log.close()
    with open(log_path, errors="replace") as f:
        startup = [ANSI.sub("", ln).strip() for ln in f if STARTUP.search(ln)][:20]
    _apply_model_events(dec_path, results)
    common.dump_json(os.path.join(inst, "results.json"), {"jobs": results, "startup": startup, "cmd": cmd})
    return {"jobs": results, "startup": startup}


def _parse_events(text):
    events = []
    for line in ANSI.sub("", text).splitlines():
        for pattern, name, decided, info in EVENTS:
            m = pattern.search(line)
            if m:
                events.append({"event": name, "decision": [m.group(i) for i in decided], "info": [m.group(i) for i in info]})
                break
    return events


def _apply_model_events(dec_path, results):
    job = None
    for r in results.values():
        r["apply_model"] = []
    if not os.path.exists(dec_path):
        return
    with open(dec_path) as f:
        for line in f:
            e = json.loads(line)
            if e["event"] == "job":
                job = e["name"]
            elif job in results:
                results[job]["apply_model"].append([e["shape"], e["dtype"]])


def decisions(job_result):
    """What must not change between sides: the batch shape of every model call and every load/unload decision."""
    return {"apply_model": job_result["apply_model"],
            "events": [[e["event"], *e["decision"]] for e in job_result["events"]]}


def _error_signature(job_result):
    sig = []
    for kind, info in job_result.get("errors", []):
        info = info if isinstance(info, dict) else {"exception_message": str(info)}
        sig.append([kind, info.get("node_type"), info.get("exception_type"), str(info.get("exception_message", "")).strip()[:500]])
    return sig


def outputs(inst, job):
    from safetensors.torch import load_file
    out, folder = {}, os.path.join(inst, "output")
    pattern = re.compile(re.escape(job) + r"(_\d{5}_\.latent|\.safetensors)$")
    for fname in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if pattern.match(fname):
            for k, v in load_file(os.path.join(folder, fname)).items():
                out[f"{fname}/{k}"] = v
    return out


def _structure(tensors):
    return {k: [str(v.dtype), list(v.shape)] for k, v in tensors.items()}


def compare_runs(a_inst, a, b_inst, b, job):
    ra, rb = a["jobs"][job], b["jobs"][job]
    ta, tb = outputs(a_inst, job), outputs(b_inst, job)
    tdiff = bitwise.compare_dicts(ta, tb)
    if ra["status"] != rb["status"]:
        outputs_equal = False
    elif ra["status"] == "success":
        outputs_equal = len(ta) > 0 and not tdiff
    else:  # failed on both sides: the same node must fail with the same exception
        outputs_equal = _error_signature(ra) == _error_signature(rb)
    da, db = decisions(ra), decisions(rb)
    return {"outputs": len(ta), "tensor_diffs": tdiff, "status": [ra["status"], rb["status"]], "outputs_equal": outputs_equal,
            "structure_equal": ra["status"] == rb["status"] and _structure(ta) == _structure(tb),
            "errors": [_error_signature(ra), _error_signature(rb)] if ra["status"] != "success" or rb["status"] != "success" else None,
            "decisions_equal": da == db, "decisions": None if da == db else [da, db]}


def _same_kind(c):
    """Same status and, for a success, the same output names, dtypes and shapes; for a failure, the same error."""
    if c["status"][0] != c["status"][1]:
        return False
    return c["structure_equal"] if c["status"][0] == "success" else c["outputs_equal"]


def classify(det, cand, again=None, intended=None):
    """Status line and failure flag for one job (R4). det: baseline run 1 vs run 2 (None with one baseline run);
    cand: baseline run 1 vs the candidate; again: baseline run 2 vs the candidate. The values of a job whose two
    baseline runs differ are not compared, but its status (or the way it fails), the names, dtypes and shapes of
    its outputs and its decisions still are. intended: the reason from INTENDED, where the outputs may differ."""
    det_outputs = det is None or det["outputs_equal"]
    det_decisions = det is None or det["decisions_equal"]
    decisions_ok = cand["decisions_equal"] or not det_decisions
    if cand["status"][0] == "success" and cand["outputs"] == 0:
        return "NO OUTPUTS in the baseline (harness or workflow problem)", True
    if det_outputs and cand["outputs_equal"] and decisions_ok:
        status = "identical (outputs and decisions)" if det_decisions else "identical (outputs; decisions vary between baseline runs)"
        if cand["status"][0] != "success":
            status += f"; fails the same way: {cand['errors'][0]}"[:300]
        return status, False
    if intended and cand["status"] == ["success", "success"] and _same_kind(cand) and decisions_ok:
        return f"intended difference (outputs; status, output shapes and decisions identical): {intended}", False
    if not det_outputs and decisions_ok and any(_same_kind(c) for c in (cand, again) if c):
        which = ("equals baseline run 1" if cand["outputs_equal"] else
                 "equals baseline run 2" if again and again["outputs_equal"] else "equals neither baseline run")
        return f"baseline NOT DETERMINISTIC (values not compared; status, output shapes and decisions identical; {which})", False
    status = "DIFFERENT" if det_outputs else "DIFFERENT (baseline not deterministic)"
    if cand["status"][0] != cand["status"][1]:
        status += f" (status {cand['status'][0]} -> {cand['status'][1]}: {cand['errors']})"[:600]
    elif cand["status"][0] != "success" and not cand["outputs_equal"]:
        status += f" (errors {cand['errors']})"[:600]
    elif not det_outputs and not cand["structure_equal"]:
        status += " (output names, dtypes or shapes)"
    if det_outputs and cand["tensor_diffs"]:
        status += f" (tensors: {str(cand['tensor_diffs'])[:300]})"
    if det_decisions and not cand["decisions_equal"]:
        status += f" (decisions: {cand['decisions'][0]} -> {cand['decisions'][1]})"[:900]
    return status, True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--comfy", default=os.environ.get("COMFYUI_PATH"))
    ap.add_argument("--baseline", default=common.BASELINE_REF)
    ap.add_argument("--candidate", default=common.REPO)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--jobs", default="", help="only these jobs (default: every job of the chosen configurations)")
    ap.add_argument("--runs", default="baseline,baseline_again,candidate")
    ap.add_argument("--port", type=int, default=8288)
    ap.add_argument("--flags", default="", help="extra ComfyUI flags for every configuration, e.g. --flags=--disable-dynamic-vram")
    ap.add_argument("--no-cache", action="store_true", help="rerun the baseline even if cached for this environment")
    args = ap.parse_args(argv)
    if not args.comfy:
        ap.error("--comfy or COMFYUI_PATH is required")
    comfy = os.path.abspath(os.path.expanduser(args.comfy))
    configs = [c for c in args.configs.split(",") if c]
    only = [j for j in args.jobs.split(",") if j]
    unknown = [c for c in configs if c not in CONFIGS] + [j for j in only if j not in JOBS]
    if unknown:
        ap.error(f"unknown {unknown}; configurations: {', '.join(CONFIGS)}; jobs: {', '.join(JOBS)}")
    extra = [f for f in args.flags.split(" ") if f]
    missing = [os.path.join(folder, name) for folder, name in MODELS if not os.path.exists(os.path.join(comfy, "models", folder, name))]
    if missing:
        print(f"missing models under {comfy}/models: {missing}", file=sys.stderr)
        return 2
    root = os.path.join(common.CACHE, "e2e")
    report, failed, port = {"configs": {}}, False, args.port
    for config in configs:
        flags = CONFIGS[config][0] + extra
        jobs = [j for j in CONFIGS[config][1] if not only or j in only]
        if not jobs:
            continue
        base_root = os.path.join(root, f"baseline-{args.baseline}", env_key(comfy, config, jobs, flags))
        sides = {"baseline": (os.path.join(base_root, "run1"), common.baseline_path(args.baseline)),
                 "baseline_again": (os.path.join(base_root, "run2"), common.baseline_path(args.baseline)),
                 "candidate": (os.path.join(root, "candidate", config), os.path.abspath(args.candidate))}
        print(f"[{config}] {' '.join(flags) or 'default flags'}: {', '.join(jobs)}", flush=True)
        runs = {}
        for name in (r for r in args.runs.split(",") if r):
            inst, pack = sides[name]
            cached = os.path.join(inst, "results.json")
            if name != "candidate" and not args.no_cache and os.path.exists(cached):
                runs[name] = common.load_json(cached)
                print(f"  {name:15} cached ({inst})")
                continue
            runs[name] = run_side(name, inst, pack, comfy, jobs, port, flags)
            port += 1
        entry = report["configs"][config] = {"flags": flags, "runs": runs, "jobs": {}}
        if "baseline" not in runs:
            failed |= any(res["status"] != "success" for r in runs.values() for res in r["jobs"].values())
            continue
        b_inst = sides["baseline"][0]
        for job in jobs:
            je = entry["jobs"][job] = {}
            det = again = None
            if "baseline_again" in runs:
                det = je["determinism"] = compare_runs(b_inst, runs["baseline"], sides["baseline_again"][0], runs["baseline_again"], job)
            if "candidate" not in runs:
                continue
            cand = je["candidate"] = compare_runs(b_inst, runs["baseline"], sides["candidate"][0], runs["candidate"], job)
            if det is not None and not det["outputs_equal"]:
                again = je["candidate_vs_run2"] = compare_runs(sides["baseline_again"][0], runs["baseline_again"],
                                                               sides["candidate"][0], runs["candidate"], job)
            status, bad = classify(det, cand, again, INTENDED.get(f"{config}/{job}"))
            failed |= bad
            print(f"{config}/{job:26} {cand['outputs']:3} tensors  {status}")
    common.dump_json(os.path.join(root, "report.json"), report)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
