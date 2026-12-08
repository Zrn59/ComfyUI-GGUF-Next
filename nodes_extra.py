# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Nodes added in 0.2 (PLAN.md §4.10). The six 0.1.3 nodes stay in nodes.py with their interface unchanged.

GGUF Legacy Processing (v0.1.3): models and text encoders passed through it compute as with 0.1.3, bit for bit, where
0.2 changes the default on purpose (PLAN.md §4.2):
- E1, E2: the Advanced loader's dequant_dtype, patch_dtype and compile_dequant are per model in 0.2; in 0.1.3 the last
  loader that ran set them for every GGUF model and text encoder in the process (the loaders still keep that record);
- E3: hook (scheduled) LoRAs reach quantized weights in 0.2; 0.1.3 skipped them.
"""
import uuid

from .nodes import GGUFModelPatcher


def legacy_clone(patcher):
    """A clone that runs with 0.1.3's processing, with a patch identity of its own, so that ComfyUI loads it anew when
    it switches between it and the original (they share the model). Anything else comes back unchanged."""
    if not isinstance(patcher, GGUFModelPatcher):
        return patcher
    n = patcher.clone()
    n.gguf_options = n.gguf_options._replace(legacy=True)
    n.patches_uuid = uuid.uuid4()
    return n


class GGUFLegacyProcessing:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {}, "optional": {"model": ("MODEL",), "clip": ("CLIP",)}}

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("model", "clip")
    FUNCTION = "apply"
    CATEGORY = "bootleg"
    TITLE = "GGUF Legacy Processing (v0.1.3)"
    DESCRIPTION = ("GGUF models and text encoders passed through this node compute exactly as with ComfyUI-GGUF-Next 0.1.3: "
                   "the last loader's dequant_dtype, patch_dtype and compile_dequant apply to every GGUF model, and hook "
                   "LoRAs skip quantized weights. Other models pass through unchanged.")

    def apply(self, model=None, clip=None):
        if model is not None:
            model = legacy_clone(model)
        if clip is not None:
            patcher = legacy_clone(clip.patcher)
            if patcher is not clip.patcher:
                clip = clip.clone()
                clip.patcher = patcher
        return (model, clip)


NODE_CLASS_MAPPINGS = {"GGUFLegacyProcessing": GGUFLegacyProcessing}
