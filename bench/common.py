# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""Shared paths and helpers for the comparators (bench/compare.py) and their worker (bench/worker.py)."""
import hashlib
import io
import json
import os
import subprocess
import tarfile

BENCH = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BENCH)
CACHE = os.path.join(REPO, ".cache")
BASELINE_REF = "310ad73"  # GGUF-Next 0.1.3: the reference every "bit-identical" claim is made against

# Environment pinned for every comparison process (PLAN.md R3): torch.compile output must be a function of
# the code alone.
# - Each process gets a private, empty TORCHINDUCTOR_CACHE_DIR (see compile_env): a shared cache replays what
#   earlier processes compiled and tuned.
# - No local "automatic dynamic" profile (PGO): a profile left by an earlier process turns static compiles
#   dynamic, which changes the generated kernels and the bits (the mutation test caught compile_dequant output
#   differing on an unchanged copy).
# - Inductor's deterministic mode: with an empty cache inductor benchmarks reduction configs on the device and
#   keeps the fastest, so the choice depends on timing; on Anima's TorchCompileModel two such choices give
#   latents up to 1.37 apart after 4 steps.
PINNED_ENV = {"TORCH_DYNAMO_AUTOMATIC_DYNAMIC_LOCAL_PGO": "0", "TORCHINDUCTOR_DETERMINISTIC": "1"}


def compile_env(cache_dir):
    """os.environ plus PINNED_ENV and a fresh, private inductor cache in cache_dir."""
    import shutil
    shutil.rmtree(cache_dir, ignore_errors=True)
    return dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache_dir, **PINNED_ENV)


def baseline_path(ref=BASELINE_REF):
    """v0.1.3 (or another ref) extracted from git into .cache/baseline/<ref>; created on first use.
    Needs the git history (CI: actions/checkout with fetch-depth: 0)."""
    path = os.path.join(CACHE, "baseline", ref)
    marker = os.path.join(path, ".extracted")
    if not os.path.exists(marker):
        os.makedirs(path, exist_ok=True)
        archive = subprocess.run(["git", "-C", REPO, "archive", "--format=tar", ref], check=True, capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            if hasattr(tarfile, "data_filter"):
                tar.extractall(path, filter="data")
            else:
                tar.extractall(path)
        with open(marker, "w") as f:
            f.write(ref)
    return path


def has_ref(ref=BASELINE_REF):
    try:
        return subprocess.run(["git", "-C", REPO, "cat-file", "-e", f"{ref}^{{commit}}"], capture_output=True).returncode == 0
    except OSError:
        return False


def file_sha(*paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def scenario_code_hash(scenario):
    """A scenario's cached baseline outputs are reused only while its code and the code it shares (helpers,
    registry, corpus, worker, the bitwise comparison its results may depend on) are unchanged."""
    import sys
    sys.path.insert(0, BENCH)
    import scenarios
    module = scenarios.MODULES[scenario]
    return file_sha(*(os.path.join(BENCH, n) for n in (f"scenarios/{module}.py", "scenarios/_util.py", "scenarios/__init__.py",
                                                       "corpus.py", "worker.py", "bitwise.py")))


def dump_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=repr)
        f.write("\n")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
