# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
The current code against GGUF-Next 0.1.3 (PLAN.md G2): bench/compare.py runs the kernel, state-dict, layer,
LoRA, torch.compile and interop scenarios once with 0.1.3 (extracted from git) and once with this checkout,
each in its own interpreter, and compares every tensor bit for bit and every recorded result for equality.

Needs COMFYUI_PATH and the git history of 0.1.3 (a shallow clone skips). CPU always; GGUF_TEST_DEVICE=cuda
adds the GPU, GGUF_TEST_COMPILE=1 the CPU torch.compile scenario. Baseline outputs are cached per
environment in .cache/compare, so only the first run pays for both sides.

Also checks bench/e2e.py's verdict per job, which needs neither ComfyUI nor models.
"""
import importlib
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(REPO, "bench")


def test_bit_identical_to_0_1_3(tmp_path):
    comfy = os.environ.get("COMFYUI_PATH")
    if not comfy:
        pytest.skip("COMFYUI_PATH not set")
    if not os.path.exists(os.path.join(BENCH, "compare.py")):
        pytest.skip("bench/ not present (Comfy Registry package)")
    sys.path.insert(0, BENCH)
    try:
        import common
    finally:
        sys.path.remove(BENCH)
    if not common.has_ref():
        pytest.skip(f"0.1.3 ({common.BASELINE_REF}) is not in the git history (shallow clone?)")
    devices = "cpu,cuda" if os.environ.get("GGUF_TEST_DEVICE") == "cuda" else "cpu"
    res = subprocess.run([sys.executable, os.path.join(BENCH, "compare.py"), "--comfy", comfy, "--devices", devices,
                          "--report", str(tmp_path / "report.json")], capture_output=True, text=True, timeout=3600)
    assert res.returncode == 0, f"bench/compare.py found differences or failed:\n{res.stdout[-8000:]}\n{res.stderr[-4000:]}"


def _bench_module(name):
    if not os.path.exists(os.path.join(BENCH, name + ".py")):
        pytest.skip("bench/ not present (Comfy Registry package)")
    saved = list(sys.path)
    sys.path.insert(0, BENCH)
    try:
        return importlib.import_module(name)
    finally:
        sys.path[:] = saved


def _cmp(status=("success", "success"), outputs=2, equal=True, structure=True, decisions=True):
    """One compare_runs() result."""
    return {"status": list(status), "outputs": outputs, "outputs_equal": equal, "structure_equal": structure,
            "tensor_diffs": {} if equal else {"a.latent/latent_tensor": "3/4 elements differ"},
            "errors": None if status == ("success", "success") else [[], [["exec", "KSampler", "RuntimeError", "x"]]],
            "decisions_equal": decisions, "decisions": None if decisions else [{"events": [1]}, {"events": [2]}]}


def test_e2e_job_verdict():
    """R4 in bench/e2e.py: a job whose two baseline runs differ is not compared value for value, but a candidate
    that fails, loses or reshapes outputs, or changes decisions is still caught."""
    classify = _bench_module("e2e").classify
    same, flaky = _cmp(), _cmp(equal=False)
    assert classify(same, same) == ("identical (outputs and decisions)", False)
    assert classify(None, same) == ("identical (outputs and decisions)", False)
    assert classify(same, _cmp(equal=False))[1]
    assert classify(same, _cmp(decisions=False))[1]
    assert classify(same, _cmp(outputs=0))[1]  # the baseline produced nothing: harness or workflow problem
    assert not classify(_cmp(decisions=False), _cmp(decisions=False))[1]  # decisions vary between baseline runs
    status, failed = classify(flaky, _cmp(equal=False), _cmp())
    assert not failed and "NOT DETERMINISTIC" in status and "equals baseline run 2" in status
    assert not classify(flaky, _cmp(equal=False), _cmp(equal=False))[1]
    broken = _cmp(equal=False, structure=False, status=("success", "error"))
    assert classify(flaky, broken, broken)[1]
    reshaped = _cmp(equal=False, structure=False)
    assert classify(flaky, reshaped, reshaped)[1]
    assert classify(flaky, _cmp(equal=False, decisions=False), _cmp(equal=False, decisions=False))[1]


def test_e2e_intended_difference():
    """An e2e job listed in INTENDED may change its outputs and nothing else: not its status, its output names, dtypes
    and shapes, or its decisions. Every entry names a job of a configuration, which has a Legacy twin."""
    e2e = _bench_module("e2e")
    classify, why, same = e2e.classify, "E5", _cmp()
    status, failed = classify(same, _cmp(equal=False), intended=why)
    assert not failed and status.startswith("intended difference") and status.endswith(why)
    assert classify(same, same, intended=why) == ("identical (outputs and decisions)", False)
    assert classify(same, _cmp(equal=False, decisions=False), intended=why)[1]
    assert classify(same, _cmp(equal=False, structure=False), intended=why)[1]
    assert classify(same, _cmp(equal=False, status=("success", "error")), intended=why)[1]
    jobs = {f"{c}/{j}" for c, (_flags, js) in e2e.CONFIGS.items() for j in js}
    assert set(e2e.INTENDED) <= jobs
    assert all(f"legacy/{k.split('/')[1]}_legacy" in jobs for k in e2e.INTENDED)
    assert all(j.split("/")[1] in e2e.LEGACY_JOBS for j in jobs if j.endswith("_legacy"))


def test_intended_differences_are_listed_not_failed():
    """compare.py's INTENDED: only the declared tensors and result paths (and what lies under them) move."""
    compare = _bench_module("compare")
    r = {"tensor_diffs": {"save/lin1.weight": "only in candidate", "hooks/none/lin": "max |diff| 1"},
         "meta_diffs": ["/facts/save: \"RuntimeError: x\" -> \"ok\"", "/merge_plain_values/lin1.weight/raw: a -> b",
                        "/merge_plain_values/lin3.weight/raw: a -> b", "/facts/saved: a -> b"]}
    out = compare.split_intended("interop", r)
    assert list(out["tensor_diffs"]) == ["hooks/none/lin"]
    assert out["meta_diffs"] == ["/merge_plain_values/lin3.weight/raw: a -> b", "/facts/saved: a -> b"]
    assert len(out["intended"]) == 3
    assert compare.split_intended("layers", {"tensor_diffs": {"save/x": "d"}, "meta_diffs": []})["tensor_diffs"] == {"save/x": "d"}


def test_failed_patches_are_decisions():
    """A LoRA that ComfyUI could not apply (it logs the error and leaves the weight unpatched) is recorded as an event
    and compared, like a load decision: the image changes with it."""
    e2e = _bench_module("e2e")
    log = ("\x1b[31m[ERROR]\x1b[0m ERROR lora diffusion_model.blocks.3.mlp.weight Allocation on device 0 would exceed "
           "allowed memory. (out of memory)\n[INFO] Requested to load QwenImage21\n")
    events = e2e._parse_events(log)
    assert [e["event"] for e in events] == ["patch_failed", "request"]
    assert e2e.decisions({"apply_model": [], "events": events})["events"][0] == ["patch_failed", "lora", "diffusion_model.blocks.3.mlp.weight"]
