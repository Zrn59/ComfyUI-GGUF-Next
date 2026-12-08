# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Comparator scenarios (bench/compare.py). Each takes a Ctx (bench/worker.py) and returns (tensors, meta):
tensors are compared bit for bit between the two sides, meta (JSON) for equality. Scenarios use only the
pack's frozen Python API (PLAN.md D6: loader.gguf_sd_loader / gguf_clip_loader, dequant.dequantize_tensor /
is_quantized, ops.GGMLTensor / GGMLOps, nodes.GGUFModelPatcher), so they run unchanged against v0.1.3 and
against every later version; side.nodes_extra (GGUF Legacy Processing) is None on 0.1.3. One module per scenario: editing one only invalidates its own cached baseline.
"""
import importlib

MODULES = {"kernels": "kernels", "state_dicts": "state_dicts", "real_files": "state_dicts", "layers": "layers",
           "lora": "lora", "compile": "compile_", "compile_kernels": "compile_kernels", "interop": "interop",
           "nodes": "nodes", "options": "options"}


def get(name):
    return getattr(importlib.import_module(f"scenarios.{MODULES[name]}"), name)
