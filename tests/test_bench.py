# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
The analysis code behind every speed and memory claim (PLAN.md §6, G3/G4): bench/stats.py (paired ABBA ratio,
bootstrap CI, verdict, regression gate) and the step timing of bench/comfy_server.py. Pure functions; skipped
without bench/ (Comfy Registry package).
"""
import importlib
import os
import sys

import pytest

BENCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench")


def _bench(name):
    if not os.path.exists(os.path.join(BENCH, name + ".py")):
        pytest.skip("bench/ not present (Comfy Registry package)")
    saved = list(sys.path)
    sys.path.insert(0, BENCH)
    try:
        return importlib.import_module(name)
    finally:
        sys.path[:] = saved


def test_paired_ratio_and_verdict():
    stats = _bench("stats")
    same = stats.paired_ratio([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert same["ratio"] == 1.0 and same["lo"] == 1.0 and same["hi"] == 1.0
    assert stats.verdict(same, 0.02) == "same" and stats.gate(same, 0.02)
    # B 10% slower in every round, whatever the drift between rounds
    slow = stats.paired_ratio([1.0, 1.5, 0.8, 1.2], [1.1, 1.65, 0.88, 1.32])
    assert abs(slow["ratio"] - 1.1) < 1e-9 and slow["lo"] > 1
    assert stats.verdict(slow, 0.02) == "worse" and not stats.gate(slow, 0.02)
    fast = stats.paired_ratio([1.0, 1.0, 1.0], [0.9, 0.91, 0.89])
    assert stats.verdict(fast, 0.02) == "better" and stats.gate(fast, 0.02)
    # an effect below the noise floor is not a claim, even with a tight interval
    tiny = stats.paired_ratio([1.0, 1.0, 1.0], [0.995, 0.996, 0.994])
    assert tiny["hi"] < 1 and stats.verdict(tiny, 0.02) == "same"
    # noise in both directions: the interval contains 1
    noisy = stats.paired_ratio([1.0, 1.0, 1.0, 1.0], [1.08, 0.93, 1.05, 0.96])
    assert noisy["lo"] < 1 < noisy["hi"] and stats.verdict(noisy, 0.02) == "same"
    assert stats.verdict(stats.paired_ratio([1.0, 1.0], [2.0, 2.0]), 0.02).startswith("2 rounds")
    assert stats.paired_ratio([None, 1.0], [1.0, None]) is None and stats.verdict(None, 0.02) == "n/a"


def test_effect_inside_the_spread_is_not_a_claim():
    stats = _bench("stats")
    # A/A shape seen in M3: all three rounds lean one way by 2-3%, but each side varies by 6% between rounds
    a, b = [1.00, 1.03, 1.06], [1.03, 1.055, 1.08]
    r = stats.paired_ratio(a, b)
    assert r["lo"] > 1 and r["ratio"] - 1 >= 0.02
    assert stats.verdict(r, 0.02) == "worse" and not stats.gate(r, 0.02)  # the floor alone would claim it
    nz = stats.noise(a, b)
    assert abs(nz - 0.06 / 1.03) < 1e-9  # (max - min) / median of side A
    assert stats.verdict(r, 0.02, noise=nz) == "same" and stats.gate(r, 0.02, noise=nz)
    # a steady effect well past a tight spread stays a claim
    a, b = [1.0, 1.002, 0.999], [0.9, 0.901, 0.899]
    assert stats.verdict(stats.paired_ratio(a, b), 0.02, noise=stats.noise(a, b)) == "better"
    assert stats.noise([None], []) == 0.0


def test_anonymous_memory_counts_swap():
    srv = _bench("comfy_server")

    class Rows:  # Monitor.window only reads .rows
        rows = [{"t": 0.0, "rss_anon_mib": 1900.0, "vm_swap_mib": 0.0}, {"t": 1.0, "rss_anon_mib": 400.0, "vm_swap_mib": 1550.0},
                {"t": 2.0, "rss_anon_mib": 60.0, "vm_swap_mib": 1890.0}, {"t": 9.0, "rss_anon_mib": 5000.0, "vm_swap_mib": 0.0}]
    w = srv.Monitor.window(Rows(), 0.0, 2.0)
    assert w["anon_peak_mib"] == 1950.0 and w["anon_end_mib"] == 1950.0  # RssAnon alone: 1900 peak, 60 at the end
    assert w["rss_anon_peak_mib"] == 1900.0 and w["rss_anon_end_mib"] == 60.0


def test_runner_helpers():
    run = _bench("run")
    assert run.process_floor({"floor": {"cuda": 0.02, "cpu": 0.05}}, "deq/Q4_K/f16/cpu") == 0.05
    assert run.process_floor({"floor": {"cuda": 0.02, "cpu": 0.05}}, "deq/Q4_K/f16/cuda") == 0.02
    assert run.process_floor({"floor": 0.02}, "lin/x/cuda") == 0.02
    err = ["execution_error", {"node_id": "sampler", "node_type": "KSampler", "exception_type": "torch.OutOfMemoryError",
                               "exception_message": "out of memory", "traceback": [f"line {i}" for i in range(9)],
                               "current_inputs": {"latent_image": ["tensor([[0., 0.]])" * 1000]}, "current_outputs": {}}]
    slim = run.slim_errors([err, "server died"])
    assert slim[1] == "server died" and "current_inputs" not in slim[0][1]
    assert slim[0][1]["exception_type"] == "torch.OutOfMemoryError" and slim[0][1]["traceback"] == ["line 5", "line 6", "line 7", "line 8"]


def test_spread_and_median():
    stats = _bench("stats")
    assert stats.median([3, None, 1, 2]) == 2
    assert abs(stats.spread([1.0, 1.1, 0.9]) - 0.2) < 1e-12
    assert stats.spread([1.0]) is None


def test_step_timing():
    srv = _bench("comfy_server")
    recs = [{"e": "prompt_start", "pc": 0.0}, {"e": "pbar", "id": 1, "total": 4, "pc": 1.0}]
    recs += [{"e": "step", "id": 1, "value": i + 1, "pc": t} for i, t in enumerate((3.0, 3.5, 4.0, 4.6))]
    recs += [{"e": "prompt_end", "pc": 5.0, "peak_allocated": 2**30}]
    p = srv.summarize_perf(recs)
    bar = p["bars"][0]
    assert p["exec_s"] == 5.0 and p["peak_allocated"] == 2**30
    assert bar["first_s"] == 2.0 and bar["n"] == 4  # the first step includes loading the model
    assert abs(bar["steady_s"] - (0.5 + 0.5 + 0.6) / 3) < 1e-4 and bar["span_s"] == 3.6
