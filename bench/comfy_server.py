# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
ComfyUI servers for the benchmarks (bench/run.py, bench/check_suites.py), ported from the November 2026 benchmark harness
(ComfyUI-GGUF-Next-benchmark, harness/run_suite.py):
- a throwaway instance per server: only the pack under test and the bench helper packs in custom_nodes, the
  models of the given ComfyUI through extra_model_paths;
- page-cache eviction of the model files (posix_fadvise DONTNEED, no root needed), so a server's first job is
  a cold start;
- an optional cgroup memory limit (systemd-run --user --scope -p MemoryMax/MemorySwapMax), i.e. a smaller
  machine on this one;
- a monitor sampling every 250 ms: the GPU (nvidia-smi: memory, clock, temperature, power), the server
  process (RSS anon/file, swap, bytes read from disk), the system (MemAvailable, swap traffic, major faults,
  memory pressure) and the cgroup's memory;
- prompts queued over the HTTP API; per-step times and torch peak VRAM come from bench/perf_nodes inside the
  server.
"""
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FOLDERS = ("diffusion_models", "unet", "text_encoders", "clip", "vae", "loras", "latent_upscale_models",
                 "upscale_models", "checkpoints")


def make_instance(inst, pack, comfy):
    """inst/custom_nodes = the pack under test + bench/helper_nodes + bench/perf_nodes; models from <comfy>/models."""
    shutil.rmtree(inst, ignore_errors=True)
    cn = os.path.join(inst, "custom_nodes")
    os.makedirs(cn)
    os.symlink(os.path.abspath(pack), os.path.join(cn, "ComfyUI-GGUF-Next"))
    os.symlink(os.path.join(HERE, "helper_nodes"), os.path.join(cn, "gguf_bench_helpers"))
    os.symlink(os.path.join(HERE, "perf_nodes"), os.path.join(cn, "gguf_bench_perf"))
    models = os.path.join(comfy, "models")
    with open(os.path.join(inst, "extra_model_paths.yaml"), "w") as f:
        f.write("shared:\n" + "".join(f"    {k}: {os.path.join(models, k)}\n" for k in MODEL_FOLDERS
                                      if os.path.isdir(os.path.join(models, k))))


def resident_bytes(path):
    """Bytes of the file in the page cache (fincore), or None."""
    try:
        out = subprocess.run(["fincore", "-b", "-n", "-o", "RES", path], capture_output=True, text=True, timeout=30).stdout.split()
        return int(out[0]) if out else None
    except Exception:
        return None


def evict(paths):
    """Drop the files from the page cache; returns the bytes still resident afterwards (0 when it worked)."""
    left = {}
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        left[p] = resident_bytes(p)
    return left


def gpu_query(fields="temperature.gpu,clocks.sm,memory.used,power.draw,pstate"):
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().split("\n")[0]
        return dict(zip(fields.split(","), (v.strip() for v in out.split(","))))
    except Exception:
        return {}


def wait_cool(max_temp, timeout=300):
    """Wait until the GPU is at or below max_temp °C (cool-down gate); returns (start °C, end °C, seconds waited)."""
    t0 = time.time()
    first = last = None
    while True:
        try:
            last = float(gpu_query("temperature.gpu").get("temperature.gpu"))
        except (TypeError, ValueError):
            return first, last, 0.0
        first = last if first is None else first
        if last <= max_temp or time.time() - t0 > timeout:
            return first, last, round(time.time() - t0, 1)
        time.sleep(5)


def meminfo():
    d = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            d[k] = int(v.split()[0]) * 1024
    return d


class Monitor:
    """250 ms time series of the GPU, the server process, the system and the server's cgroup."""

    FIELDS = ["t", "gpu_mem_mib", "gpu_util", "sm_clock", "temp", "power_w", "rss_anon_mib", "rss_file_mib", "vm_swap_mib",
              "read_bytes", "rchar", "sys_avail_mib", "sys_swap_used_mib", "pswpin", "pswpout", "pgmajfault",
              "psi_some_total_us", "cg_mem_mib"]

    def __init__(self, pid, csv_path, interval=0.25):
        self.pid, self.csv_path, self.interval = pid, csv_path, interval
        self.rows, self._gpu, self._stop = [], {}, threading.Event()
        self.cgroup = None
        try:
            with open(f"/proc/{pid}/cgroup") as f:
                path = "/sys/fs/cgroup" + f.read().strip().split("::", 1)[1]
            if os.path.exists(os.path.join(path, "memory.max")):
                with open(os.path.join(path, "memory.max")) as f:
                    if f.read().strip() != "max":
                        self.cgroup = path
        except Exception:
            pass
        self._smi = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,clocks.sm,temperature.gpu,power.draw",
                                      "--format=csv,noheader,nounits", "-lms", str(int(interval * 1000))],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        threading.Thread(target=self._read_smi, daemon=True).start()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _read_smi(self):
        for line in self._smi.stdout:
            try:
                v = [x.strip() for x in line.split(",")]
                self._gpu = {"gpu_mem_mib": float(v[0]), "gpu_util": float(v[1]), "sm_clock": float(v[2]), "temp": float(v[3]),
                             "power_w": None if "N/A" in v[4] else float(v[4])}
            except (ValueError, IndexError):
                pass

    @staticmethod
    def _kv(path, sep=":"):
        d = {}
        try:
            with open(path) as f:
                for line in f:
                    k, _, v = line.partition(sep)
                    d[k.strip()] = v.strip()
        except OSError:
            pass
        return d

    def sample(self):
        st, io = self._kv(f"/proc/{self.pid}/status"), self._kv(f"/proc/{self.pid}/io")
        mi = self._kv("/proc/meminfo")
        vm = {k: int(v) for k, v in self._kv("/proc/vmstat", " ").items() if k in ("pswpin", "pswpout", "pgmajfault")}

        def kib(d, k):
            try:
                return int(d[k].split()[0]) / 1024
            except (KeyError, ValueError, IndexError):
                return None

        def num(d, k):
            try:
                return int(d[k])
            except (KeyError, ValueError):
                return None
        psi = None
        try:
            with open("/proc/pressure/memory") as f:
                psi = int(f.readline().split("total=")[1])
        except (OSError, IndexError, ValueError):
            pass
        cg = None
        if self.cgroup:
            try:
                with open(os.path.join(self.cgroup, "memory.current")) as f:
                    cg = int(f.read()) / 2**20
            except (OSError, ValueError):
                pass
        return {"t": time.time(), **self._gpu, "rss_anon_mib": kib(st, "RssAnon"), "rss_file_mib": kib(st, "RssFile"),
                "vm_swap_mib": kib(st, "VmSwap"), "read_bytes": num(io, "read_bytes"), "rchar": num(io, "rchar"),
                "sys_avail_mib": kib(mi, "MemAvailable"), "sys_swap_used_mib": (kib(mi, "SwapTotal") or 0) - (kib(mi, "SwapFree") or 0),
                **vm, "psi_some_total_us": psi, "cg_mem_mib": cg}

    def _loop(self):
        while not self._stop.is_set():
            self.rows.append(self.sample())
            time.sleep(self.interval)

    def window(self, t0, t1):
        """Peaks, minima and deltas over [t0, t1]."""
        rows = [r for r in self.rows if t0 <= r["t"] <= t1]

        def vals(k):
            return [r[k] for r in rows if r.get(k) is not None]

        def mx(k):
            v = vals(k)
            return max(v) if v else None

        def delta(k):
            v = vals(k)
            return v[-1] - v[0] if len(v) > 1 else None
        clocks = vals("sm_clock")
        # the process's anonymous memory wherever it is: under pressure the kernel swaps part of it out, so RssAnon
        # alone varies by 10-60% between identical runs (M3), RssAnon + VmSwap does not
        anon = [r["rss_anon_mib"] + (r.get("vm_swap_mib") or 0) for r in rows if r.get("rss_anon_mib") is not None]
        return {"samples": len(rows), "anon_peak_mib": max(anon) if anon else None, "anon_end_mib": anon[-1] if anon else None,
                "gpu_mem_peak_mib": mx("gpu_mem_mib"), "rss_anon_peak_mib": mx("rss_anon_mib"),
                "rss_anon_end_mib": vals("rss_anon_mib")[-1] if vals("rss_anon_mib") else None,
                "rss_file_peak_mib": mx("rss_file_mib"), "vm_swap_peak_mib": mx("vm_swap_mib"),
                "sys_avail_min_mib": min(vals("sys_avail_mib")) if vals("sys_avail_mib") else None,
                "cg_mem_peak_mib": mx("cg_mem_mib"), "read_bytes": delta("read_bytes"), "rchar": delta("rchar"),
                "swap_in_pages": delta("pswpin"), "swap_out_pages": delta("pswpout"), "major_faults_sys": delta("pgmajfault"),
                "psi_some_us": delta("psi_some_total_us"), "temp_max": mx("temp"),
                "sm_clock_mean": sum(clocks) / len(clocks) if clocks else None}

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self._smi.terminate()
        with open(self.csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.rows)


class Server:
    """A ComfyUI server on 127.0.0.1:port for one instance, optionally inside a cgroup memory limit."""

    def __init__(self, inst, comfy, port, flags=(), env=None, mem_max=None, swap_max=None, log_name="server.log"):
        self.inst, self.port, self.base = inst, port, f"http://127.0.0.1:{port}"
        self.log_path = os.path.join(inst, log_name)
        cmd = [sys.executable, os.path.join(comfy, "main.py"), "--listen", "127.0.0.1", "--port", str(port), "--base-directory", inst,
               "--extra-model-paths-config", os.path.join(inst, "extra_model_paths.yaml"), "--disable-auto-launch", *flags]
        if mem_max:
            cmd = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mem_max}",
                   *(["-p", f"MemorySwapMax={swap_max}"] if swap_max is not None else []), *cmd]
        self.cmd = cmd
        self._log = open(self.log_path, "w")
        self.t_start = time.time()
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, env=env, start_new_session=True, cwd=inst)

    def get(self, path, timeout=10):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return json.loads(r.read())

    def wait_ready(self, timeout=300):
        while time.time() - self.t_start < timeout:
            try:
                stats = self.get("/system_stats", timeout=2)
                self.ready_s = round(time.time() - self.t_start, 1)
                return stats
            except Exception:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"server exited during startup (code {self.proc.returncode}), see {self.log_path}") from None
                time.sleep(0.5)
        raise RuntimeError(f"server did not start within {timeout} s, see {self.log_path}")

    def run(self, prompt, timeout=3600):
        """Queue one prompt and wait for it. Returns prompt_id, status, error messages, submit and end times."""
        t_submit = time.time()
        req = urllib.request.Request(self.base + "/prompt", data=json.dumps({"prompt": prompt}).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                pid = json.loads(r.read())["prompt_id"]
        except urllib.error.HTTPError as e:
            return {"prompt_id": None, "status": "rejected", "errors": [e.read().decode(errors="replace")[:2000]],
                    "t_submit": t_submit, "t_end": time.time()}
        while True:
            hist = self.get(f"/history/{pid}")
            if pid in hist:
                st = hist[pid].get("status", {})
                errors = [m for m in st.get("messages", []) if m[0] == "execution_error"]
                return {"prompt_id": pid, "status": st.get("status_str"), "errors": errors, "t_submit": t_submit, "t_end": time.time()}
            if self.proc.poll() is not None:
                return {"prompt_id": pid, "status": "server_died", "errors": [f"exit code {self.proc.returncode}"],
                        "t_submit": t_submit, "t_end": time.time()}
            if time.time() - t_submit > timeout:
                return {"prompt_id": pid, "status": "timeout", "errors": [], "t_submit": t_submit, "t_end": time.time()}
            time.sleep(0.25)

    def stop(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self._log.close()


def perf_records(path, prompt_id):
    """bench/perf_nodes records of one prompt."""
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("prompt") == prompt_id:
                    out.append(r)
    return out


def summarize_perf(recs):
    """Execution time and torch peak VRAM of the prompt; for every progress bar its step times. The first step of
    a sampler includes loading the model onto the GPU; steady = mean of the other steps (the throughput)."""
    start = next((r for r in recs if r["e"] == "prompt_start"), None)
    end = next((r for r in recs if r["e"] == "prompt_end"), None)
    out = {"exec_s": round(end["pc"] - start["pc"], 4) if start and end else None}
    if end:
        out.update({k: end[k] for k in ("peak_allocated", "peak_reserved", "peak_error") if k in end})
    bars = []
    for bar in (r for r in recs if r["e"] == "pbar"):
        steps = [r for r in recs if r["e"] == "step" and r["id"] == bar["id"]]
        times = [bar["pc"]] + [s["pc"] for s in steps]
        dts = [b - a for a, b in zip(times, times[1:])]
        bars.append({"total": bar["total"], "n": len(dts), "first_s": round(dts[0], 4) if dts else None,
                     "steady_s": round(sum(dts[1:]) / len(dts[1:]), 5) if len(dts) > 1 else None,
                     "steps_s": [round(d, 5) for d in dts], "span_s": round(times[-1] - times[0], 4)})
    out["bars"] = bars
    return out
