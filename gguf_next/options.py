# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Per-model options (PLAN.md §4.10, M6). In 0.1.3 the Advanced loader's dequant_dtype and patch_dtype were class
attributes of the shared GGMLOps.Linear, and compile_dequant a process-wide switch: the last loader that ran set
them for every GGUF model and text encoder in the process (exceptions E1, E2). Now each loader's options travel
with its model:

- the patcher holds an Options value, copied by clone();
- the patcher's load() points every GGML layer of the model at one shared Slot and puts its Options in it, so the
  layers read the options of the patcher ComfyUI loaded last. Clones that differ in options also differ in patch
  identity (GGUF Legacy Processing gives its clone a new patches_uuid), so ComfyUI loads them anew when it
  switches between them;
- a layer without a slot (built outside the GGUF loaders, by another pack) and a model passed through GGUF Legacy
  Processing (v0.1.3) read the process-wide state, which the loaders still write on every run as 0.1.3 did;
- GGUF Backend Options (M11) sets the opt-ins on a clone (a new patch identity, like the Legacy node).

Imports neither ComfyUI nor the root modules.
"""
import logging
from typing import NamedTuple


class Options(NamedTuple):
    dequant_dtype: object = None  # None, "target" or a torch dtype: the Advanced loader's option (Linear layers)
    patch_dtype: object = None    # the same for the LoRA math
    compile_dequant: bool = False  # the precise compiled tier (E5) for this model's dequantization
    legacy: bool = False          # GGUF Legacy Processing (v0.1.3): 0.1.3's process-wide state and processing
    # GGUF Backend Options (M11), opt-ins that change the bits
    precise: bool = False         # every layer dequantizes in float32 and rounds once (the precise tier)
    lora_bypass: bool = False     # plain LoRAs on Linear layers as a side path on the activations
    int8: object = False          # Linear layers multiply in INT8 (kernels/int8.py): True, False, or "auto", the
                                  # loaders' default for diffusion models: unless another option asks for float math
    int8_max_error: float = 0.03  # a layer whose INT8 output is further off at its first call stays as without int8
    lora_reserve: bool = False    # the sampler keeps VRAM free for the LoRA math (nodes_extra.lora_reserve_bytes)

    @property
    def int8_on(self):
        if self.legacy or not self.int8:
            return False
        return self.int8 != "auto" or not (self.precise or self.dequant_dtype is not None or self.patch_dtype is not None)


DEFAULT = Options()
LEGACY = Options(legacy=True)


class Slot:
    """Shared by every GGML layer of one model: the options in effect, and the warnings given for it."""
    __slots__ = ("options", "warned", "ring", "scales")

    def __init__(self, options):
        self.options = options
        self.warned = set()
        self.ring = None  # classic/prefetch.WeightRing: the offloaded weights' way to the GPU
        self.scales = None  # kernels/int8.ScaleStore: the layers' row scales on the GPU

    def set_ring(self, ring):
        if self.ring is not None:
            self.ring.release()
        self.ring = ring


def attach(model, layer_types, options):
    """Give every layer of `layer_types` in `model` the model's slot (created on first use) and set `options` in it."""
    slot = model.__dict__.get("_gguf_slot")
    if slot is None:
        slot = Slot(options)
        model.__dict__["_gguf_slot"] = slot
        for m in model.modules():
            if isinstance(m, layer_types):
                m.__dict__["_gguf_slot"] = slot
    slot.options = options
    return slot


def slot_of(model):
    return model.__dict__.get("_gguf_slot")


def warn_once(slot, key, message, level=logging.WARNING):
    """A divergence warning, once per model and kind."""
    if slot is None or key in slot.warned:
        return
    slot.warned.add(key)
    logging.log(level, f"ComfyUI-GGUF: {message}")
