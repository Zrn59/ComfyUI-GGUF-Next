# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Bench-only helper pack, mounted next to the pack under test by bench/e2e.py (never shipped):
- BenchSaveConditioning: writes a CONDITIONING to <output>/<filename>.safetensors for exact comparison;
- decision log: every BaseModel.apply_model call appends its input shape to $GGUF_BENCH_DECISIONS, so
  memory-dependent choices (cond/uncond batching) become comparable between runs (PLAN.md R2, R4).
"""
import json
import os

import torch

import comfy.model_base
import folder_paths

_LOG = os.environ.get("GGUF_BENCH_DECISIONS")
_apply_model = comfy.model_base.BaseModel.apply_model


def _logged_apply_model(self, x, t, *args, **kwargs):
    if _LOG:
        with open(_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "apply_model", "shape": list(x.shape), "dtype": str(x.dtype)}) + "\n")
    return _apply_model(self, x, t, *args, **kwargs)


comfy.model_base.BaseModel.apply_model = _logged_apply_model


class BenchSaveConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",), "filename": ("STRING", {"default": "cond"})}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = "bench"

    def save(self, conditioning, filename):
        from safetensors.torch import save_file
        tensors = {}
        for i, (cond, extra) in enumerate(conditioning):
            tensors[f"{i}.cond"] = cond.detach().cpu().contiguous()
            for k, v in extra.items():
                if isinstance(v, torch.Tensor):
                    tensors[f"{i}.{k}"] = v.detach().cpu().contiguous()
        folder = folder_paths.get_output_directory()
        os.makedirs(folder, exist_ok=True)
        save_file(tensors, os.path.join(folder, f"{filename}.safetensors"))
        return {}


NODE_CLASS_MAPPINGS = {"BenchSaveConditioning": BenchSaveConditioning}
