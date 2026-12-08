# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Benchmark runner (PLAN.md M3, §6). Two sides, by default 0.1.3 extracted from git (A) and this checkout (B),
run the same suite in ABBA order over several rounds. Each run records the machine state, and the report gives
per-case medians and the B/A ratio with a bootstrap 95% CI over rounds (bench/stats.py).

Suites (bench/suites.py):
  micro      dequantization of every quantized type, CUDA (16M elements) and CPU (8M)      (bench/micro.py)
  micro-cuda the same on CUDA only, 3 rounds
  layer      GGML Linear forward at Anima's shapes, without and with a rank-32 LoRA         (bench/micro.py)
  layer-options  the same with GGUF Backend Options (one side): time and error per option   (bench/micro.py)
  load       GGUF file to state dict: every local text encoder, two diffusion models; cold, warm (bench/micro.py)
  unload     a model kept memory-mapped, partly on the GPU: load, unload, reload, unload (bench/micro.py)
  e2e-quick  Anima Q4_K_M: 512² and 1024², with and without the turbo LoRA, cfg 4 at 1024²; 8 steps
  e2e-qwen   Qwen-Image 2.1 Q4_K_M at 1024², 8 steps, with and without the viggle LoRA r256
  te         text encoders from GGUF, load + encode: Gemma 4 12B, Qwen3-VL-8B, Qwen3-VL-32B, Qwen3.5-9B
  te-cpu     Gemma 4 12B on the CPU (on a 4 GB GPU it runs out of VRAM with 0.1.3)
  switch     Anima and Qwen-Image 2.1 alternately in one session: switch times, anonymous RAM
  ltx        LTX-2.5 22B Q4_K_M (15.7 GB, more than RAM), stage 1 of the template from a saved conditioning
  minimax    MiniMax H3 Q4_K (11.4 GB), the template's sampling half from a saved conditioning
  s1, s1-te  profiles (one side): Anima sampler steps; whole Gemma 4 12B prompts on the CPU
  s3, s3-vram  the dynamic VRAM path against the classic one, bit for bit (one side); s3-vram under VRAM pressure
  options    GGUF Backend Options on Anima (one side): turbo LoRA exact and bypass, precise, LoRA reserve;
             bench/quality.py then compares the decoded images
  options-ref, options-ref-precise  the same next to a float32-compute run, for bench/quality.py
Server suites run one fresh server per side and round; the model files are evicted from the page cache first,
so each server's first job is a cold start; repeated jobs use another seed (warm).

States (server suites): quiet (no limit; refuses to start with less than --min-avail GiB available), or a cgroup
memory limit on the server (systemd-run --user --scope): ram8, ram8-noswap, ram6, ram6-noswap, ram4, ram4-noswap.

    python bench/run.py --suite micro                                # 0.1.3 vs this checkout, 5 rounds
    python bench/run.py --suite e2e-quick --rounds 3 --state quiet
    python bench/run.py --report bench/results/e2e-quick-quiet-20261206-2300.json

Results: bench/results/<suite>-<state>-<time>.json (committed); server logs, monitor CSVs, outputs and per-step
records under .cache/bench/<suite>-<state>-<time>/.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
import comfy_server as server  # noqa: E402
import stats  # noqa: E402
from suites import SUITES  # noqa: E402

RESULTS = os.path.join(HERE, "results")
CONDCACHE = os.path.join(common.CACHE, "bench", "condcache")  # conditionings the prepare jobs save
STATES = {"quiet": (None, None), "ram8": ("8G", None), "ram8-noswap": ("8G", "0"), "ram6": ("6G", None),
          "ram6-noswap": ("6G", "0"), "ram4": ("4G", None), "ram4-noswap": ("4G", "0")}
MEM_FLOOR = 0.02  # memory metrics: G3's "not higher by more than 2%"
READ_FLOOR = 0.10  # disk reads depend on what the page cache kept: up to 22% between identical runs (M3)


# ----------------------------------------------------------------------------------------- machine state
def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def machine_state():
    mi = server.meminfo()
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    profile = subprocess.run(["powerprofilesctl", "get"], capture_output=True, text=True).stdout.strip() if \
        subprocess.run(["which", "powerprofilesctl"], capture_output=True).returncode == 0 else None
    import torch
    return {"time": time.strftime("%F %T"), "kernel": os.uname().release, "mem_total_gib": round(mi["MemTotal"] / 2**30, 2),
            "mem_available_gib": round(mi["MemAvailable"] / 2**30, 2), "swap_used_gib": round((mi["SwapTotal"] - mi["SwapFree"]) / 2**30, 2),
            "load_avg": os.getloadavg(), "on_ac": any(_read(p) == "1" for p in glob.glob("/sys/class/power_supply/*/online")),
            "cpu_governor": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"), "power_profile": profile,
            "gpu": server.gpu_query("name,driver_version,temperature.gpu,clocks.sm,clocks.max.sm,memory.used,power.draw,pstate"),
            "gpu_apps": apps.splitlines(), "torch": torch.__version__, "python": sys.version.split()[0]}


# ----------------------------------------------------------------------------------------- sides
def parse_sides(spec):
    """'0.1.3,.' -> [(A, 0.1.3, path), (B, ., path)]: '0.1.3' or a git ref is extracted from git, '.' or a
    directory is used as it is."""
    out = []
    for name, item in zip("AB", spec.split(",")):
        if item == "0.1.3":
            out.append({"name": name, "label": "0.1.3", "path": common.baseline_path(common.BASELINE_REF), "ref": common.BASELINE_REF})
        elif item == "." or os.path.isdir(item):
            path = common.REPO if item == "." else os.path.abspath(item)
            rev = subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
            dirty = bool(subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                                        text=True).stdout.strip())
            out.append({"name": name, "label": item, "path": path, "ref": rev + ("+dirty" if dirty else "")})
        else:
            out.append({"name": name, "label": item, "path": common.baseline_path(item), "ref": item})
    return out


# ----------------------------------------------------------------------------------------- one group
def run_process_group(suite_name, suite, side, rnd, run_dir, comfy):
    """bench/micro.py in a fresh process per device; returns {case: {"ms": ...}}."""
    res = {}
    for dev in suite["devices"]:
        out = os.path.join(run_dir, f"r{rnd}-{side['name']}-{dev}.json")
        log = os.path.join(run_dir, f"r{rnd}-{side['name']}-{dev}.log")
        with open(log, "w") as f:
            code = subprocess.run([sys.executable, os.path.join(HERE, "micro.py"), "--pack", side["path"], "--comfy", comfy, "--suite",
                                   suite.get("runs", suite_name), "--device", dev, "--out", out, "--seed", str(rnd)], stdout=f, stderr=subprocess.STDOUT, check=False,
                                  env=common.compile_env(os.path.join(run_dir, "inductor-cache"))).returncode
        if code != 0:
            res[f"error/{dev}"] = {"error": f"exit {code}, see {log}"}
            continue
        with open(out) as f:
            for case, v in json.load(f)["results"].items():
                res[f"{case}/{dev}"] = v
    return res


def slim_errors(errors):
    """ComfyUI's execution_error message without current_inputs / current_outputs (tensor printouts)."""
    out = []
    for e in errors or []:
        if isinstance(e, (list, tuple)) and len(e) > 1 and isinstance(e[1], dict):
            info = e[1]
            out.append([e[0], {k: info.get(k) for k in ("node_id", "node_type", "exception_type", "exception_message")} |
                        {"traceback": (info.get("traceback") or [])[-4:]}])
        else:
            out.append(e)
    return out


def run_server_group(suite, side, rnd, run_dir, comfy, state, port, jobs_list=None, flags=None):
    """A fresh ComfyUI server for one side and round, the suite's jobs in order."""
    jobs_list = suite["jobs"] if jobs_list is None else jobs_list
    flags = suite.get("flags", []) if flags is None else flags
    import e2e
    inst = os.path.join(run_dir, f"r{rnd}-{side['name']}")
    server.make_instance(inst, side["path"], comfy)
    perf, dec = os.path.join(inst, "perf.jsonl"), os.path.join(inst, "decisions.jsonl")
    env = dict(common.compile_env(os.path.join(inst, "inductor-cache")), GGUF_BENCH_PERF=perf, GGUF_BENCH_DECISIONS=dec,
               GGUF_BENCH_CONDCACHE=CONDCACHE, PYTHONUNBUFFERED="1")
    if suite.get("profile"):
        env["GGUF_BENCH_PROFILE"] = os.path.join(inst, "profiles")
        env["GGUF_BENCH_PROFILE_STEPS"] = suite.get("profile_steps", "3:6")
    paths = [os.path.join(comfy, "models", *m) for m in suite["models"]]
    group = {"evicted_left": server.evict(paths), "state": state}
    mem_max, swap_max = STATES[state]
    srv = server.Server(inst, comfy, port, flags=[*e2e._pinned_flags(comfy), *flags], env=env, mem_max=mem_max, swap_max=swap_max)
    mon = server.Monitor(srv.proc.pid, os.path.join(inst, "monitor.csv"))
    jobs = {}
    try:
        srv.wait_ready()
        group["ready_s"] = srv.ready_s
        for job in jobs_list:
            with open(dec, "a") as f:
                f.write(json.dumps({"event": "job", "name": job["id"]}) + "\n")
            log_start = os.path.getsize(srv.log_path)
            r = srv.run(job["build"](job["id"].replace("#", "_s"), job["seed"]), timeout=job.get("timeout", 3600))
            p = server.summarize_perf(server.perf_records(perf, r["prompt_id"])) if r["prompt_id"] else {"bars": []}
            w = mon.window(r["t_submit"], r["t_end"])
            with open(srv.log_path, errors="replace") as f:
                f.seek(log_start)
                events = e2e._parse_events(f.read())
            bar = max(p["bars"], key=lambda b: b["n"]) if p["bars"] else {}
            jobs[job["id"]] = {
                "status": r["status"], "errors": slim_errors(r["errors"]), "t0": r["t_submit"], "t1": r["t_end"],
                "wall_s": round(r["t_end"] - r["t_submit"], 3), "exec_s": p.get("exec_s"),
                "first_s": bar.get("first_s"), "steady_s": bar.get("steady_s"), "steps": bar.get("n"), "steps_s": bar.get("steps_s"),
                "bars": [{k: b[k] for k in ("total", "n", "first_s", "steady_s", "span_s")} for b in p["bars"]],
                "peak_alloc_mib": round(p["peak_allocated"] / 2**20, 1) if "peak_allocated" in p else None,
                "peak_reserved_mib": round(p["peak_reserved"] / 2**20, 1) if "peak_reserved" in p else None,
                "gpu_peak_mib": w["gpu_mem_peak_mib"], "anon_peak_mib": w["anon_peak_mib"], "anon_end_mib": w["anon_end_mib"],
                "rss_anon_peak_mib": w["rss_anon_peak_mib"], "rss_anon_end_mib": w["rss_anon_end_mib"], "rss_file_peak_mib": w["rss_file_peak_mib"],
                "major_faults_sys": w["major_faults_sys"],
                "read_mib": round(w["read_bytes"] / 2**20, 1) if w["read_bytes"] is not None else None,
                "swap_in_pages": w["swap_in_pages"], "swap_out_pages": w["swap_out_pages"], "cg_mem_peak_mib": w["cg_mem_peak_mib"],
                "sys_avail_min_mib": w["sys_avail_min_mib"], "psi_some_us": w["psi_some_us"], "temp_max": w["temp_max"],
                "sm_clock_mean": round(w["sm_clock_mean"], 1) if w["sm_clock_mean"] else None, "events": events}
            j = jobs[job["id"]]
            prof = os.path.join(inst, "profiles", f"{r['prompt_id']}.json")
            if os.path.exists(prof):
                with open(prof) as f:
                    j["profile"] = json.load(f)
            failed = sum(e["event"] == "patch_failed" for e in events)
            print(f"    {job['id']:22} {j['status']:8} wall {j['wall_s']:7.2f}s steady {j['steady_s'] or 0:7.4f}s first {j['first_s'] or 0:6.3f}s "
                  f"vram {j['gpu_peak_mib']} read {j['read_mib']} MiB" + (f" PATCHES FAILED {failed}" if failed else ""), flush=True)
            if r["status"] in ("server_died", "timeout"):
                break
    finally:
        mon.stop()
        srv.stop()
    e2e._apply_model_events(dec, jobs)
    group["jobs"] = jobs
    if suite.get("pairs"):  # jobs that must give the same latent (S3): bit for bit, and their memory decisions
        import bitwise
        group["pairs"] = {}
        for a, b in suite["pairs"]:
            ta, tb = e2e.outputs(inst, a.replace("#", "_s")), e2e.outputs(inst, b.replace("#", "_s"))
            ta = {k.split("/", 1)[1]: v for k, v in ta.items()}
            tb = {k.split("/", 1)[1]: v for k, v in tb.items()}
            diffs = bitwise.compare_dicts(ta, tb) if ta and tb else {"missing": f"{len(ta)} / {len(tb)} outputs"}
            group["pairs"][f"{a} vs {b}"] = {"identical": not diffs, "diffs": diffs,
                                             "batches": [jobs.get(a, {}).get("apply_model"), jobs.get(b, {}).get("apply_model")]}
            print(f"    {a} vs {b}: {'IDENTICAL' if not diffs else 'DIFFERENT ' + str(diffs)[:200]}", flush=True)
    return group


# ----------------------------------------------------------------------------------------- report
TIME_METRICS = ("steady_s", "first_s", "wall_s", "exec_s")
# anon_*: RssAnon + VmSwap of the server process (RssAnon alone depends on what the kernel swapped out)
MEM_METRICS = ("peak_alloc_mib", "gpu_peak_mib", "anon_peak_mib", "anon_end_mib", "read_mib")


def process_floor(suite, case):
    """A process suite's floor: one number, or per device (the case name ends with /cuda or /cpu)."""
    fl = suite["floor"]
    return fl.get(case.rsplit("/", 1)[-1], max(fl.values())) if isinstance(fl, dict) else fl


def summarize(res):
    """Per case and metric: per-round values of each side, medians, B/A ratio with CI, verdict and gate."""
    suite = SUITES[res["suite"]]
    rounds = res["rounds"]
    vals = {}  # (case, metric) -> {side: [per round]}
    floors = {}
    for run in res["runs"]:
        if suite["kind"] == "process":  # time, plus the memory metrics a case reports (load)
            items = [(case, m, v.get(m), process_floor(suite, case) if m == "ms" else READ_FLOOR if m == "read_mib" else MEM_FLOOR)
                     for case, v in run["results"].items() for m in ("ms", *MEM_METRICS) if m == "ms" or m in v]
        else:
            floor = {j["id"]: j["floor"] for j in suite["jobs"]}
            items = [(case, m, (j.get(m) if j.get("status") == "success" else None),
                      floor.get(case, 0.02) if m in TIME_METRICS else READ_FLOOR if m == "read_mib" else MEM_FLOOR)
                     for case, j in run["group"]["jobs"].items() for m in (*TIME_METRICS, *MEM_METRICS)]
        for case, metric, v, fl in items:
            vals.setdefault((case, metric), {s["name"]: [None] * rounds for s in res["sides"]})[run["side"]][run["round"]] = v
            floors[(case, metric)] = fl
    out = {}
    for (case, metric), by_side in vals.items():
        a, b = by_side.get("A"), by_side.get("B")
        r = stats.paired_ratio(a, b) if a and b else None
        fl, nz = floors[(case, metric)], stats.noise(a, b)
        out.setdefault(case, {})[metric] = {"A": a, "B": b, "median_A": stats.median(a or []), "median_B": stats.median(b or []),
                                            "spread_A": stats.spread(a or []), "spread_B": stats.spread(b or []), "ratio": r,
                                            "floor": fl, "noise": nz, "verdict": stats.verdict(r, fl, noise=nz),
                                            "gate": stats.gate(r, fl, noise=nz)}
    if suite["kind"] == "server":  # memory decisions per job: identical in every run?
        for case in out:
            decs = {json.dumps([run["group"]["jobs"].get(case, {}).get("apply_model"),
                                [e["event"] for e in run["group"]["jobs"].get(case, {}).get("events", [])]])
                    for run in res["runs"]}
            out[case]["decisions_identical"] = len(decs) == 1
    return out


def compare_outputs(res):
    """Every job's saved outputs in every group against the first group that has them, bit for bit: in an A/A run
    this shows which jobs are deterministic across fresh servers (PLAN.md R4), in an A/B run what B changes."""
    if SUITES[res["suite"]]["kind"] != "server":
        return {}
    import bitwise
    import e2e
    out = {}
    jobs = list(dict.fromkeys(j for run in res["runs"] for j in run["group"]["jobs"]))
    for job in jobs:
        ref, per = None, []
        for run in res["runs"]:
            inst = os.path.join(res["run_dir"], f"r{run['round']}-{run['side']}")
            t = {k.split("/", 1)[1]: v for k, v in e2e.outputs(inst, job.replace("#", "_s")).items()}
            if not t:
                per.append(None)
            elif ref is None:
                ref = t
                per.append(True)
            else:
                per.append(not bitwise.compare_dicts(ref, t))
        seen = [x for x in per if x is not None]
        out[job] = {"runs": len(per), "with_outputs": len(seen), "identical": all(seen) if seen else None, "per_run": per}
    return out


def print_report(res):
    s = res["summary"]
    two = len(res["sides"]) > 1
    sides = " vs ".join(f"{x['name']}={x['label']} ({x['ref']})" for x in res["sides"])
    print(f"\n{res['suite']} / {res['state']}: {sides}; {res['rounds']} rounds, order {''.join(''.join(o) for o in res['order'])}")
    if two:
        print(f"{'case':38} {'metric':16} {'A':>10} {'B':>10} {'B/A':>7} {'95% CI':>17} {'noise':>7}  verdict")
    else:
        print(f"{'case':38} {'metric':16} {'A':>10} {'spread':>8}")
    for case in sorted(s):
        for metric, m in s[case].items():
            if not isinstance(m, dict):
                continue
            fmt = (lambda v: f"{v:10.4f}") if metric in ("ms", *TIME_METRICS) else (lambda v: f"{v:10.1f}")
            a = fmt(m["median_A"]) if m["median_A"] is not None else f"{'-':>10}"
            if not two:
                sp = f"{m['spread_A'] * 100:7.2f}%" if m["spread_A"] is not None else f"{'-':>8}"
                print(f"{case:38} {metric:16} {a} {sp}")
                continue
            r = m["ratio"]
            ci = f"[{r['lo']:.3f}, {r['hi']:.3f}]" if r else "-"
            b = fmt(m["median_B"]) if m["median_B"] is not None else f"{'-':>10}"
            ratio = f"{r['ratio']:7.3f}" if r else f"{'-':>7}"
            nz = f"{m.get('noise', 0) * 100:6.2f}%"
            print(f"{case:38} {metric:16} {a} {b} {ratio} {ci:>17} {nz}  {m['verdict']}")
        if s[case].get("decisions_identical") is False:
            print(f"{case:38} decisions differ between runs")
    for job, o in (res.get("outputs") or {}).items():
        if o["with_outputs"]:
            state = "identical" if o["identical"] else "DIFFERENT"
            print(f"{job:38} outputs {state} in {o['with_outputs']} of {o['runs']} runs")


# ----------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=sorted(SUITES))
    ap.add_argument("--report", help="recompute and print the report of a results file (with the current floors) and exit")
    ap.add_argument("--write", action="store_true", help="with --report: store the recomputed summary in the file")
    ap.add_argument("--sides", default="0.1.3,.", help="A,B (or one side): 0.1.3, a git ref, '.' (this checkout) or a directory")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--state", default="quiet", choices=sorted(STATES))
    ap.add_argument("--comfy", default=os.environ.get("COMFYUI_PATH"))
    ap.add_argument("--max-temp", type=float, default=60.0, help="cool-down gate: GPU °C before every group")
    ap.add_argument("--min-avail", type=float, default=10.0, help="quiet state: GiB of MemAvailable required")
    ap.add_argument("--force", action="store_true", help="run even if the machine is not in the requested state")
    ap.add_argument("--port", type=int, default=8400)
    ap.add_argument("--label", default="")
    ap.add_argument("--redo-prepare", action="store_true", help="encode the saved conditionings again")
    args = ap.parse_args(argv)
    if args.report:
        with open(args.report) as f:
            res = json.load(f)
        res["summary"] = summarize(res)
        if os.path.isdir(res["run_dir"]):  # outputs stay under .cache/bench
            res["outputs"] = compare_outputs(res)
        print_report(res)
        if args.write:
            common.dump_json(args.report, res)
        return 0
    if not args.suite or not args.comfy:
        ap.error("--suite and --comfy (or COMFYUI_PATH) are required")
    comfy = os.path.abspath(os.path.expanduser(args.comfy))
    suite = SUITES[args.suite]
    rounds = args.rounds or suite["rounds"]
    machine = machine_state()
    if suite["kind"] == "server" and args.state == "quiet" and machine["mem_available_gib"] < args.min_avail and not args.force:
        print(f"quiet state needs {args.min_avail} GiB available, the machine has {machine['mem_available_gib']} GiB "
              f"(close other programs, or --force)", file=sys.stderr)
        return 2
    if not machine["on_ac"]:
        print("warning: not on AC power; laptop GPUs clock down on battery", file=sys.stderr)
    sides = parse_sides(args.sides)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = f"{args.suite}-{args.state}-{stamp}" + (f"-{args.label}" if args.label else "")
    run_dir = os.path.join(common.CACHE, "bench", name)
    os.makedirs(run_dir, exist_ok=True)
    order = [["A", "B"] if r % 2 == 0 else ["B", "A"] for r in range(rounds)] if len(sides) == 2 else [["A"]] * rounds
    res = {"suite": args.suite, "state": args.state, "label": args.label, "rounds": rounds, "order": order,
           "sides": [{k: v for k, v in s.items()} for s in sides], "machine": machine, "pinned_env": common.PINNED_ENV,
           "comfyui": comfy, "run_dir": run_dir, "runs": []}
    print(f"{name}: {' vs '.join(s['label'] + ' (' + s['ref'] + ')' for s in sides)}, {rounds} rounds; "
          f"{machine['mem_available_gib']} GiB available, GPU {machine['gpu'].get('temperature.gpu')} °C", flush=True)
    port = args.port
    by_name = {s["name"]: s for s in sides}
    prep = suite.get("prepare")
    if prep and (args.redo_prepare or not all(os.path.exists(os.path.join(CONDCACHE, n + ".pt")) for n in prep["outputs"])):
        print(f"  prepare (side A, once): {', '.join(j['id'] for j in prep['jobs'])}", flush=True)
        g = run_server_group(suite, sides[0], "prepare", run_dir, comfy, "quiet", port, prep["jobs"], prep["flags"])
        port += 1
        res["prepare"] = g
        bad = [k for k, j in g["jobs"].items() if j["status"] != "success"]
        if bad:
            print(f"prepare failed: {bad}", file=sys.stderr)
            common.dump_json(os.path.join(run_dir, "results.json"), res)
            return 1
    for rnd, ab in enumerate(order):
        for side_name in ab:
            side = by_name[side_name]
            cool = server.wait_cool(args.max_temp)
            print(f"  round {rnd + 1}/{rounds} {side_name}={side['label']} (GPU {cool[0]} -> {cool[1]} °C, waited {cool[2]} s)", flush=True)
            run = {"round": rnd, "side": side_name, "cool": cool, "mem_available_gib": round(server.meminfo()["MemAvailable"] / 2**30, 2),
                   "started": time.strftime("%F %T")}
            if suite["kind"] == "process":
                run["results"] = run_process_group(args.suite, suite, side, rnd, run_dir, comfy)
            else:
                run["group"] = run_server_group(suite, side, rnd, run_dir, comfy, args.state, port)
                port += 1
            res["runs"].append(run)
    res["finished"] = time.strftime("%F %T")
    res["summary"] = summarize(res)
    res["outputs"] = compare_outputs(res)
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name + ".json")
    common.dump_json(path, res)
    print_report(res)
    print(f"\nresults: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
