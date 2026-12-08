# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Regenerate tests/compat/interface_<era>.json from the git history: every released interface, loaded
through ComfyUI's own custom-node loader. Run by hand (needs git history and a ComfyUI checkout):

    python tests/make_interface_snapshots.py --comfy ~/AI/ComfyUI [--era 0.1.3]

The snapshots are the frozen reference; regenerating them is only right when a release is cut.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import interface_compat as ic  # noqa: E402

# era -> (commit, folder the pack was installed under)
ERA_SOURCES = {
    "city96-6ea2651": ("6ea2651", "ComfyUI-GGUF"),
    "0.1.0": ("00491c2", "ComfyUI-GGUF-Next"),
    "0.1.1": ("f891e32", "ComfyUI-GGUF-Next"),
    "0.1.2": ("72011d6", "ComfyUI-GGUF-Next"),
    "0.1.3": ("310ad73", "ComfyUI-GGUF-Next"),
}


def snapshot(comfy, era, workroot):
    commit, folder = ERA_SOURCES[era]
    src = os.path.join(workroot, f"src-{era}")
    os.makedirs(src, exist_ok=True)
    archive = subprocess.run(["git", "-C", REPO, "archive", commit], check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", src], input=archive, check=True)
    out = os.path.join(workroot, f"{era}.json")
    subprocess.run([sys.executable, os.path.join(HERE, "comfy_probe.py"), comfy, src, os.path.join(workroot, f"w-{era}"),
                    "node_info", "--folder-name", folder, "--out", out], check=True, capture_output=True)
    with open(out, encoding="utf-8") as f:
        report = json.load(f)
    comfy_version = subprocess.run(["git", "-C", comfy, "describe", "--tags"], capture_output=True, text=True).stdout.strip()
    return {"era": era, "commit": commit, "comfyui": comfy_version,
            "nodes": {k: v for k, v in ic.normalize(report).items() if k in ic.FROZEN_NODES}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True)
    ap.add_argument("--era", action="append", choices=sorted(ERA_SOURCES))
    args = ap.parse_args()
    os.makedirs(ic.COMPAT_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory() as workroot:
        for era in args.era or list(ERA_SOURCES):
            snap = snapshot(os.path.expanduser(args.comfy), era, workroot)
            path = os.path.join(ic.COMPAT_DIR, f"interface_{era}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(snap, f, indent=1, sort_keys=True)
                f.write("\n")
            print(f"{era}: {len(snap['nodes'])} nodes -> {os.path.relpath(path, REPO)}")


if __name__ == "__main__":
    main()
