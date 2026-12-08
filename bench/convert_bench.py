# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
tools/convert.py against the converter of 0.2 M11 (tests/reference/convert_m11.py) on one model (PLAN.md M12): new,
old, new, each from a cold page cache (the source evicted first), in its own process. Reports the wall time, the peak
anonymous memory (RssAnon + VmSwap) and file-backed memory (RssFile: the source's mapped pages, which the kernel can
drop) of each run, and whether the outputs are byte for byte the same.

    python bench/convert_bench.py --src model.safetensors --out .cache/bench/convert [--json bench/results/x.json]
"""
import argparse
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True, help="a folder for the three outputs (about three times the model's size)")
ap.add_argument("--json", help="also write the results here")
ARGS = ap.parse_args()
SRC = os.path.abspath(ARGS.src)
OUT = os.path.abspath(ARGS.out)
os.makedirs(OUT, exist_ok=True)
PY = sys.executable
TOOLS = {"new": os.path.join(REPO, "tools", "convert.py"), "old": os.path.join(REPO, "tests", "reference", "convert_m11.py")}

def evict(path):
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)

def status(pid):
    vals = {}
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in ("RssAnon", "RssFile", "VmSwap"):
                    vals[k] = int(v.split()[0]) / 1024
    except FileNotFoundError:
        pass
    return vals

def run(kind, dst):
    if os.path.exists(dst):
        os.remove(dst)
    evict(SRC)
    t0 = time.time()
    p = subprocess.Popen([PY, TOOLS[kind], "--src", SRC, "--dst", dst], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=OUT)
    peak = {"anon_swap": 0.0, "file": 0.0}
    while p.poll() is None:
        s = status(p.pid)
        if s:
            peak["anon_swap"] = max(peak["anon_swap"], s.get("RssAnon", 0) + s.get("VmSwap", 0))
            peak["file"] = max(peak["file"], s.get("RssFile", 0))
        time.sleep(0.05)
    wall = time.time() - t0
    res = {"kind": kind, "exit": p.returncode, "wall_s": round(wall, 2), "peak_anon_swap_mib": round(peak["anon_swap"]),
           "peak_file_mib": round(peak["file"]), "size": os.path.getsize(dst) if os.path.exists(dst) else None}
    print(json.dumps(res), flush=True)
    return res

results = [run("new", os.path.join(OUT, "new1.gguf")), run("old", os.path.join(OUT, "old.gguf")), run("new", os.path.join(OUT, "new2.gguf"))]
same = subprocess.run(["cmp", os.path.join(OUT, "old.gguf"), os.path.join(OUT, "new1.gguf")]).returncode == 0
same2 = subprocess.run(["cmp", os.path.join(OUT, "new1.gguf"), os.path.join(OUT, "new2.gguf")]).returncode == 0
print("old == new:", same, "| new runs equal:", same2)
if ARGS.json:
    with open(ARGS.json, "w") as f:
        json.dump({"source": os.path.basename(SRC), "source_bytes": os.path.getsize(SRC), "results": results,
                   "old_equals_new": same, "new_runs_equal": same2, "when": time.strftime("%F %T")}, f, indent=1)
