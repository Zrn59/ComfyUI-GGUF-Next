# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Statistics for bench/run.py (PLAN.md §6, G3/G4). Rounds are the unit: in round r both sides run once, in ABBA
order, so the ratio B/A of the same round cancels slow drift (temperature, page cache, other programs).
- paired_ratio: geometric mean of the per-round ratios, with a bootstrap 95% CI over rounds;
- verdict: "better" / "worse" only when the CI excludes 1 and the effect is at least the noise floor and the
  run-to-run spread of either side (G4); the regression gate (G3) passes when the CI's upper bound stays within
  1 + that threshold.
"""
import math
import random
import statistics


def paired_ratio(a, b, n_boot=10000, seed=0):
    """a, b: one value per round for sides A and B (None where a run failed). Ratio B/A."""
    logs = [math.log(y / x) for x, y in zip(a, b) if x is not None and y is not None and x > 0 and y > 0]
    if not logs:
        return None
    rng = random.Random(seed)
    boots = sorted(statistics.fmean(rng.choices(logs, k=len(logs))) for _ in range(n_boot))
    return {"ratio": round(math.exp(statistics.fmean(logs)), 5), "lo": round(math.exp(boots[int(0.025 * n_boot)]), 5),
            "hi": round(math.exp(boots[int(0.975 * n_boot) - 1]), 5), "n": len(logs),
            "per_round": [round(math.exp(x), 4) for x in logs]}


def noise(a, b):
    """The larger run-to-run spread of the two sides (0 when unknown)."""
    s = [x for x in (spread(a or []), spread(b or [])) if x is not None]
    return max(s) if s else 0.0


def verdict(r, floor, min_rounds=3, noise=0.0):
    """For a lower-is-better metric (time, memory). The effect must reach the noise floor and the larger run-to-run
    spread of the two sides (noise()): with three rounds the bootstrap CI excludes 1 whenever all rounds lean the same
    way, which an A/A comparison does one time in four; the M3 A/A runs gave false verdicts without this rule (6 of 78
    CPU dequantization cases at a 2% floor, cold first steps, swapped anonymous memory) and none with it."""
    if r is None:
        return "n/a"
    if r["n"] < min_rounds:
        return f"{r['n']} rounds (< {min_rounds})"
    threshold = max(floor, noise)
    if r["hi"] < 1 and 1 - r["ratio"] >= threshold:
        return "better"
    if r["lo"] > 1 and r["ratio"] - 1 >= threshold:
        return "worse"
    return "same"


def gate(r, floor, noise=0.0):
    """G3 regression gate: B is not slower / larger than A beyond the noise floor (or the measured spread, where
    that is larger: a smaller regression cannot be told from noise there)."""
    return None if r is None else r["hi"] <= 1 + max(floor, noise)


def median(values):
    v = [x for x in values if x is not None]
    return statistics.median(v) if v else None


def spread(values):
    """(max - min) / median of one side's per-round values: the noise floor measured by A/A runs."""
    v = [x for x in values if x is not None]
    return (max(v) - min(v)) / statistics.median(v) if len(v) > 1 and statistics.median(v) else None
