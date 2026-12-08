# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
# pytest glue: test_ops.py needs a ComfyUI checkout (COMFYUI_PATH), test_dequant.py doesn't
import json
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "comfy_probe.py")


def _run_probe(tmp_path_factory, command, folder_name):
    """Load the pack through ComfyUI's own custom-node loader in a separate interpreter (comfy_probe.py)."""
    comfy = os.environ.get("COMFYUI_PATH")
    if not comfy:
        pytest.skip("COMFYUI_PATH not set")
    work = tmp_path_factory.mktemp(f"probe-{command}")
    out = work / "report.json"
    res = subprocess.run([sys.executable, PROBE, comfy, REPO, str(work), command, "--folder-name", folder_name,
                          "--out", str(out)], capture_output=True, text=True, timeout=900)
    if res.returncode != 0:
        pytest.fail(f"comfy_probe {command} failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    return json.loads(out.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def node_info_report(tmp_path_factory):
    """What ComfyUI's /object_info shows for this pack, installed under its own folder name."""
    return _run_probe(tmp_path_factory, "node_info", "ComfyUI-GGUF-Next")


@pytest.fixture(scope="session")
def facade_report(tmp_path_factory):
    """Other packs' call patterns, with this pack installed as a drop-in ComfyUI-GGUF."""
    return _run_probe(tmp_path_factory, "facades", "ComfyUI-GGUF")

@pytest.fixture(scope="session")
def _comfy():
    import test_ops
    ops, dq = test_ops.setup()
    if ops is None:
        pytest.skip("COMFYUI_PATH not set")
    return ops, dq

@pytest.fixture
def ops(_comfy):
    return _comfy[0]

@pytest.fixture
def dq(_comfy):
    return _comfy[1]
