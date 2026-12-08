# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
One side of a comparison, in its own interpreter: imports ComfyUI and one copy of the pack (the v0.1.3
baseline or the current code) as the package `gguf_side`, runs scenarios, writes
<out>/<scenario>.safetensors (tensors compared bit for bit) and <out>/<scenario>.json (meta compared for
equality, plus the environment). Started by bench/compare.py.
"""
import argparse
import importlib
import importlib.util
import json
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))


class Ctx:
    def __init__(self, torch, gguf, side, device, corpus, real, workdir):
        self.torch, self.gguf, self.side = torch, gguf, side
        self.device, self.corpus, self.real, self.workdir = device, corpus, real, workdir


def setup_comfy(comfy_path, device):
    sys.argv = [sys.argv[0]] + (["--cpu"] if device == "cpu" else [])
    sys.path.insert(0, comfy_path)
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.model_management  # noqa: F401 - device setup


def import_side(pack):
    spec = importlib.util.spec_from_file_location("gguf_side", os.path.join(pack, "__init__.py"), submodule_search_locations=[pack])
    module = importlib.util.module_from_spec(spec)
    sys.modules["gguf_side"] = module
    spec.loader.exec_module(module)
    ns = {name: importlib.import_module(f"gguf_side.{name}") for name in ("dequant", "ops", "loader", "nodes")}
    try:  # 0.2: GGUF Legacy Processing (v0.1.3); None on 0.1.3
        ns["nodes_extra"] = importlib.import_module("gguf_side.nodes_extra")
    except ImportError:
        ns["nodes_extra"] = None
    return types.SimpleNamespace(**ns)


def environment(torch, gguf, comfy_path):
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
           "gguf": getattr(gguf, "__version__", None) or _dist_version("gguf"),
           "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32,
           "fp32_matmul_precision": torch.get_float32_matmul_precision(),
           "cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_deterministic": torch.backends.cudnn.deterministic,
           "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
           "private_inductor_cache": bool(os.environ.get("TORCHINDUCTOR_CACHE_DIR")),
           "dynamo_local_pgo": os.environ.get("TORCH_DYNAMO_AUTOMATIC_DYNAMIC_LOCAL_PGO"),
           "inductor_deterministic": os.environ.get("TORCHINDUCTOR_DETERMINISTIC")}
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
    try:
        with open(os.path.join(comfy_path, "comfyui_version.py")) as f:
            env["comfyui"] = f.read().split('"')[1]
    except Exception:
        env["comfyui"] = None
    return env


def _dist_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--comfy", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--real", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    setup_comfy(args.comfy, args.device)
    import torch
    import gguf
    sys.path.insert(0, HERE)
    import scenarios
    from safetensors.torch import save_file
    side = import_side(os.path.abspath(args.pack))
    ctx = Ctx(torch, gguf, side, args.device, args.corpus, [p for p in args.real.split(",") if p], args.out)
    env = environment(torch, gguf, args.comfy)
    for name in args.scenarios.split(","):
        t0 = time.perf_counter()
        tensors, meta = scenarios.get(name)(ctx)
        meta = {"scenario": name, "seconds": round(time.perf_counter() - t0, 2), "env": env, "result": meta}
        if tensors:
            save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(args.out, f"{name}.safetensors"))
        meta["n_tensors"] = len(tensors)
        with open(os.path.join(args.out, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1, sort_keys=True, default=repr)
        print(f"{name}: {len(tensors)} tensors in {meta['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
