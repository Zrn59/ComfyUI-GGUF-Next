# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
# Modified by ComfyUI-GGUF-Next: compile_dequant option, load-time dequant hook, duplicate install warning,
# model saving and merging, RAM handling on load and unload (gguf_next/classic/offload.py), per-model options and
# hook LoRAs on quantized weights (gguf_next/options.py), dynamic VRAM weights read from the file
# (gguf_next/dynamic/fileslice.py)
import os
import re
import torch
import logging
import inspect
import collections

import nodes
import comfy.sd
import comfy.lora
import comfy.float
import comfy.utils
import comfy.hooks
import comfy.model_patcher
import comfy.model_management
import comfy.patcher_extension
import folder_paths

from .ops import GGMLOps, GGMLLayer, GGMLTensor, move_patch_to_device, dequant_on_copy, dequantize_bare_tensors
from .ops import _copy_convrot_attrs, _plain
from .loader import gguf_sd_loader, gguf_clip_loader, guard_missing_vision
from .dequant import dequantize_tensor, get_compile_dequant, is_quantized, is_torch_compatible, set_compile_dequant, supported_qtypes
from .memory import MMAP_POLICIES, annotate_file_path, dequant_reserve_bytes, release_mmap_policy, reserve_dequant_memory
from . import dynamic
from .gguf_next.kernels import int8 as int8_kernels, lora as lora_kernels
from .gguf_next.classic import after_sampling, offload, prefetch
from .gguf_next import options as gguf_options
from .gguf_next.dynamic import fileslice

logging.info(f"ComfyUI-GGUF-Next: native dequant for {', '.join(supported_qtypes())}")

# a pack registering the "UnetLoaderGGUF" node ID (city96's and its forks); comfyui-multigpu defines a class of
# that name for its own nodes without registering it, and was reported by the old test ("class UnetLoaderGGUF")
_REGISTERS_GGUF_NODES = re.compile(r"""["']UnetLoaderGGUF["']\s*:""")

def warn_on_duplicate_install():
    """Both packs register the same node IDs - whichever loads last silently wins."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    dupes = []
    try:
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if path == here or name.endswith(".disabled") or not os.path.isdir(path):
                continue
            for file_name in ("nodes.py", "__init__.py"):
                node_file = os.path.join(path, file_name)
                if os.path.isfile(node_file):
                    with open(node_file, "r", encoding="utf-8", errors="ignore") as f:
                        if _REGISTERS_GGUF_NODES.search(f.read()):
                            dupes.append(name)
                            break
    except OSError:
        return
    if dupes:
        logging.warning(
            "ComfyUI-GGUF-Next: another GGUF node pack is installed (%s). It registers the same nodes, "
            "so whichever loads last wins. Disable it (rename the folder to '<name>.disabled') to use GGUF-Next.",
            ", ".join(dupes))

warn_on_duplicate_install()

def update_folder_names_and_paths(key, targets=()):
    # check for existing key
    base = folder_paths.folder_names_and_paths.get(key, ([], {}))
    base = base[0] if isinstance(base[0], (list, set, tuple)) else []
    # find base key & add w/ fallback, sanity check + warning
    target = next((x for x in targets if x in folder_paths.folder_names_and_paths), targets[0])
    orig, _ = folder_paths.folder_names_and_paths.get(target, ([], {}))
    folder_paths.folder_names_and_paths[key] = (orig or base, {".gguf"})
    if base and base != orig:
        logging.warning(f"Unknown file list already present on key {key}: {base}")

# Add a custom keys for files ending in .gguf
update_folder_names_and_paths("unet_gguf", ["diffusion_models", "unet"])
update_folder_names_and_paths("clip_gguf", ["text_encoders", "clip"])

class GGUFModelPatcher(comfy.model_patcher.ModelPatcher):
    patch_on_device = False
    mmap_policy = "auto"
    mmap_kept = False # this patcher's load kept the model memory-mapped: restore on unload
    gguf_options = gguf_options.DEFAULT # the loader's options, per model (gguf_next/options.py)
    move_strays = False # text encoders: see _strays_to
    read_ahead = False # diffusion models: offloaded weights go to the GPU ahead of their layer (_weight_ring)

    def patch_weight_to_device(self, key, device_to=None, inplace_update=False, return_weight=False, force_cast=False):
        # return_weight / force_cast: ComfyUI's current signature. return_weight=True is how ComfyUI saves a model
        # (ModelSave, CheckpointSave, CLIPSave, which failed in 0.1.3). force_cast comes from ComfyUI's dynamic
        # patcher only and changes nothing here.
        if return_weight:
            return weight_for_saving(self, key, device_to)
        if key not in self.patches:
            return
        weight = comfy.utils.get_attr(self.model, key)

        patches = self.patches[key]
        if is_quantized(weight):
            out_weight = weight.to(device_to)
            patches = move_patch_to_device(patches, self.load_device if self.patch_on_device else self.offload_device)
            # TODO: do we ever have legitimate duplicate patches? (i.e. patch on top of patched weight)
            out_weight.patches = [(patches, key)]
        else:
            inplace_update = self.weight_inplace_update or inplace_update
            if key not in self.backup:
                self.backup[key] = collections.namedtuple('Dimension', ['weight', 'inplace_update'])(
                    weight.to(device=self.offload_device, copy=inplace_update), inplace_update
                )

            if device_to is not None:
                temp_weight = comfy.model_management.cast_to_device(weight, device_to, torch.float32, copy=True)
            else:
                temp_weight = weight.to(torch.float32, copy=True)

            out_weight = comfy.lora.calculate_weight(patches, temp_weight, key)
            out_weight = comfy.float.stochastic_rounding(out_weight, weight.dtype)

        if inplace_update:
            comfy.utils.copy_to_param(self.model, key, out_weight)
        else:
            comfy.utils.set_attr_param(self.model, key, out_weight)

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        if unpatch_weights:
            for p in self.model.parameters():
                if is_torch_compatible(p):
                    continue
                patches = getattr(p, "patches", [])
                if len(patches) > 0:
                    p.patches = []
            self._hook_state().clear()
            backing = self._restore_on_unload(device_to)
            if backing is not None: # ComfyUI's .to() below then has nothing to copy for these weights
                backing.repoint_all(self.model, self._patched_keys())
            slot = gguf_options.slot_of(self.model)
            if slot is not None:
                slot.set_ring(None)
                self._drop_scales(slot)
        # TODO: Find another way to not unload after patches
        out = super().unpatch_model(device_to=device_to, unpatch_weights=unpatch_weights)
        if unpatch_weights:
            offload.trim_heap()
        return out

    def partially_unload(self, device_to, *args, **kwargs):
        backing = self._restore_on_unload(device_to)
        if backing is None:
            return super().partially_unload(device_to, *args, **kwargs)
        with backing.on_module_moves(self.model, self._patched_keys):
            freed = super().partially_unload(device_to, *args, **kwargs)
        offload.trim_heap()
        return freed

    def _restore_on_unload(self, device_to):
        """The model's file backing (gguf_next/classic/offload.py), when unloading it to the CPU re-points weights
        to their file mapping: for models this patcher kept memory-mapped."""
        if not self.mmap_kept or device_to is None or torch.device(device_to).type != "cpu":
            return None
        return getattr(self.model, "_gguf_file_backing", None)

    def _patched_keys(self):
        """Weights ComfyUI restores from its own backups (patched or hooked unquantized weights)."""
        return set(self.backup) | set(getattr(self, "hook_backup", {}))

    def pin_weight_to_device(self, key):
        op_key = key.rsplit('.', 1)[0]
        if not self.mmap_released and op_key in self.named_modules_to_munmap:
            offload.release_to_ram(self.named_modules_to_munmap[op_key], self.load_device, self.offload_device)
            del self.named_modules_to_munmap[op_key]
        # GGUF weights are never pinned: ComfyUI's pin gate refuses the GGMLTensor class anyway, and this keeps a
        # memory-mapped model out of pinned RAM should that gate ever change
        if isinstance(comfy.utils.get_attr(self.model, key), GGMLTensor):
            return
        super().pin_weight_to_device(key)

    mmap_released = False
    named_modules_to_munmap = {}

    def load(self, *args, force_patch_weights=False, **kwargs):
        if not self.mmap_released and not release_mmap_policy(self.model_size(), path=getattr(self, "gguf_path", None), mode=self.mmap_policy):
            reason = "mmap_policy is 'keep mmap'" if self.mmap_policy == "keep mmap" else "it is larger than free RAM"
            logging.info(f"ComfyUI-GGUF: keeping the model ({self.model_size() / 2**30:.1f} GiB) memory-mapped instead of copying it to RAM: {reason}")
            self.mmap_released = True # nothing to release, weights stay file-backed
            self.mmap_kept = True
            if getattr(self.model, "_gguf_file_backing", None) is None: # before anything goes to the GPU
                self.model._gguf_file_backing = offload.FileBacking(self.model)
        if not self.mmap_released:
            self.named_modules_to_munmap = dict(self.model.named_modules())

        # always call `patch_weight_to_device` even for lowvram
        super().load(*args, force_patch_weights=True, **kwargs)

        # make sure nothing stays linked to mmap after first load
        if not self.mmap_released:
            linked = []
            if kwargs.get("lowvram_model_memory", 0) > 0:
                for n, m in self.named_modules_to_munmap.items():
                    if hasattr(m, "weight"):
                        device = getattr(m.weight, "device", None)
                        if device == self.offload_device:
                            linked.append((n, m))
                            continue
                    if hasattr(m, "bias"):
                        device = getattr(m.bias, "device", None)
                        if device == self.offload_device:
                            linked.append((n, m))
                            continue
            if linked and self.load_device != self.offload_device:
                logging.info(f"Attempting to release mmap ({len(linked)})")
                for _, m in linked:
                    offload.release_to_ram(m, self.load_device, self.offload_device)
            self.mmap_released = True
            self.named_modules_to_munmap = {}
        offload.trim_heap() # weights that went to the GPU left their RAM copies in the heap
        if self.move_strays and getattr(self.model, "model_lowvram", False):
            self._strays_to(args[0] if args else kwargs.get("device_to"))
        slot = gguf_options.attach(self.model, GGMLLayer, self.gguf_options)
        slot.set_ring(self._weight_ring())
        if slot.scales is None and self.gguf_options.int8_on:
            slot.scales = int8_kernels.ScaleStore(sum(tuple(m.weight.tensor_shape)[0] for m in self.model.modules()
                                                      if isinstance(m, GGMLOps.Linear) and is_quantized(m.weight)))
        for m in self.model.modules():
            if isinstance(m, GGMLOps.Linear):
                # with --fast fp16_accumulation, ComfyUI's model code takes some layers' weights itself instead of
                # calling them (comfy.ops.linear_input_act): INT8 compute needs the call
                m.comfy_force_forward = self.gguf_options.int8_on
        if not self.gguf_options.int8_on: # the INT8 weights kept in RAM on a CPU, one byte per value
            for m in self.model.modules():
                if getattr(m.__dict__.get("_gguf_int8"), "packed", None) is not None:
                    del m.__dict__["_gguf_int8"]
        self._warn_divergence(slot)

    def _drop_scales(self, slot):
        """The model leaves the GPU: so do its layers' INT8 row scales. What their check found stays."""
        slot.scales = None
        for m in self.model.modules():
            state = m.__dict__.get("_gguf_int8")
            if state is not None:
                state.scale = state.inv_scale = None

    def _weight_ring(self):
        """The buffers this model's offloaded weights go to the GPU through (gguf_next/classic/prefetch.py), or None:
        all of it is on the GPU, not an NVIDIA or AMD GPU, ComfyUI started with --disable-async-offload, or LoRAs that take
        their VRAM next to the dequantized weight (without INT8 compute, where they run beside the layer)."""
        o, device = self.gguf_options, self.load_device
        if (not self.read_ahead or o.legacy or getattr(device, "type", None) != "cuda"
                or not getattr(comfy.model_management, "NUM_STREAMS", 0) or not (o.int8_on or not self.patches)):
            return None
        data = [m.weight for m in self.model.modules() if isinstance(m, GGMLOps.Linear) and is_quantized(m.weight)]
        if not any(w.device.type == "cpu" for w in data):
            return None
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        return prefetch.WeightRing(device, max(_plain(w).numel() * w.element_size() for w in data))

    def _strays_to(self, device):
        """After a partial load, the parameters and buffers of modules that can't cast their weights on the fly, on
        the load device. ComfyUI's classic patcher loads modules largest first until its budget is spent, and leaves
        the rest where they are: for a module without weight casting (Gemma 4's ClippedLinear clip bounds and audio
        per_dim_scale, GPT-OSS's attention sinks) that is the CPU, next to activations on the GPU. ComfyUI's dynamic
        patcher moves them all. They are small, and unloading moves the model back as a whole."""
        if device is None:
            return
        for m in self.model.modules():
            if hasattr(m, "comfy_cast_weights"):
                continue
            for p in m._parameters.values():
                if p is not None and p.device != device:
                    p.data = p.data.to(device)
            for name, b in m._buffers.items():
                if b is not None and b.device != device:
                    m._buffers[name] = b.to(device)

    _torch_device = torch.device # module globals are gone when __del__ -> detach() runs at interpreter exit

    def model_patches_to(self, device):
        super().model_patches_to(device)
        # ComfyUI's LoadedModel.model_load calls this with the device, then with model_dtype() (a dtype, or None for
        # a text encoder), each time it hands the model out, also one still loaded; detach() calls it with a device.
        # 0.1.3 read the process-wide options at every call, so a loader that ran after this model loaded changed it.
        if not isinstance(device, self._torch_device):
            slot = gguf_options.slot_of(self.model)
            if slot is not None:
                self._warn_divergence(slot)

    def _warn_divergence(self, slot):
        """Once per model and setting, when this model computes with its own options where 0.1.3 would have used the
        process-wide ones the last loader set (E1, E2), and when its compile_dequant rounds otherwise than 0.1.3's (E5)."""
        o = self.gguf_options
        if o.int8 is True and not o.legacy and any("torch.compile" in by_key for by_key in getattr(self, "wrappers", {}).values()):
            gguf_options.warn_once(slot, ("int8", "compile"), "compute int8 has no effect together with TorchCompileModel; "
                                   "the model computes as without it")
        if o.legacy or o.precise: # GGUF Backend Options' precise_dequant replaces these settings, by the user's choice
            return
        L = GGMLOps.Linear
        checks = (("dequant_dtype", o.dequant_dtype, L.dequant_dtype, "linear"),
                  ("patch_dtype", o.patch_dtype, L.patch_dtype, "patched"),
                  ("compile_dequant", bool(o.compile_dequant), get_compile_dequant(), "any"))
        for name, mine, theirs, scope in checks:
            key = ("options", name, repr(mine), repr(theirs))
            if mine == theirs or key in slot.warned or not self._option_matters(scope):
                continue
            gguf_options.warn_once(slot, key, f"this model computes with its own {name}={mine!r}; 0.1.3 used the last "
                                   f"loader's {name}={theirs!r} for every GGUF model and text encoder. Connect GGUF "
                                   "Legacy Processing (v0.1.3) to get 0.1.3's result.")
        key = ("options", "compile_dequant", "exact")
        if o.compile_dequant and get_compile_dequant() and key not in slot.warned and self._option_matters("any"):
            gguf_options.warn_once(slot, key, "with compile_dequant this model dequantizes exactly as the regular kernels do "
                                   "in float32 (or in its dequant_dtype); 0.1.3's compiled kernels differed in the last bits. "
                                   "Connect GGUF Legacy Processing (v0.1.3) to get 0.1.3's result.")

    def _option_matters(self, scope):
        """Whether the model has weights an option acts on: quantized Linear weights (dequant_dtype), patched ones
        (patch_dtype), any quantized GGML weight (compile_dequant)."""
        for name, m in self.model.named_modules():
            if not isinstance(m, GGMLLayer) or not m.is_ggml_quantized():
                continue
            if scope == "any":
                return True
            if isinstance(m, GGMLOps.Linear):
                if scope == "linear":
                    return True
                if f"{name}.weight" in self.patches or f"{name}.bias" in self.patches:
                    return True
        return False

    def clone(self, *args, **kwargs):
        src_cls = self.__class__
        self.__class__ = GGUFModelPatcher
        n = super().clone(*args, **kwargs)
        n.__class__ = GGUFModelPatcher
        self.__class__ = src_cls
        # GGUF specific clone values below
        n.patch_on_device = getattr(self, "patch_on_device", False)
        n.mmap_released = getattr(self, "mmap_released", False)
        n.mmap_kept = getattr(self, "mmap_kept", False)
        n.gguf_options = getattr(self, "gguf_options", gguf_options.DEFAULT)
        n.move_strays = getattr(self, "move_strays", False)
        n.read_ahead = getattr(self, "read_ahead", False)
        n.gguf_files = getattr(self, "gguf_files", ())
        # shared, as ComfyUI shares hook_backup: the clones share the module (a ComfyUI patcher has none yet)
        n._hook_base = GGUFModelPatcher._hook_state(self) if issubclass(src_cls, GGUFModelPatcher) else {}
        n.gguf_path = getattr(self, "gguf_path", None)
        n.mmap_policy = getattr(self, "mmap_policy", "auto")
        if src_cls != GGUFModelPatcher:
            n.size = 0 # force recalc
        return n

    # ModelSave / CheckpointSave / CLIPSave and the ModelMerge nodes (all failed in 0.1.3)
    def model_state_dict(self, filter_prefix=None):
        sd = super().model_state_dict(filter_prefix)
        for k in [k for k in sd if is_reserve_key(self.model, k)]:
            sd.pop(k)
        return sd

    def get_key_patches(self, filter_prefix=None):
        p = super().get_key_patches(filter_prefix)
        for k, v in p.items():
            weight, convert = v[0]
            if isinstance(weight, GGMLTensor) and is_quantized(weight):
                p[k] = [(weight, DequantizeOnConvert(weight, convert))] + list(v[1:])
        return p

    def model_state_dict_for_saving(self, model=None, prefix=""):
        return state_dict_for_saving(self, self.model if model is None else model, prefix)

    # Hook (scheduled) LoRAs on quantized weights (E3). ComfyUI bakes a hook patch into the weight; for raw quantized
    # blocks that fails inside the LoRA code, which logs an error and leaves the weight as it was, so 0.1.3 silently
    # ran without them. Here they join the weight's patches, applied after dequantization like the regular ones (and
    # after them, as ComfyUI applies hooks on top of patched weights). GGUF Legacy Processing keeps 0.1.3's behaviour.
    def _hook_state(self):
        if "_hook_base" not in self.__dict__:
            self._hook_base = {} # key -> the weight's patches before hooks
        return self._hook_base

    def _hookable(self, key, patches):
        if self.gguf_options.legacy:
            return None
        weight = comfy.utils.get_attr(self.model, key)
        if not isinstance(weight, GGMLTensor) or not is_quantized(weight):
            return None
        if any(isinstance(p[1], (tuple, list)) and len(p[1]) == 2 and p[1][0] == "model_as_lora" for p in patches):
            return None # needs the original weights' values (comfy.lora), not raw blocks: as 0.1.3
        return weight

    def _attach_hook_patches(self, key, weight, patches):
        base = self._hook_state()
        if key not in base:
            base[key] = list(getattr(weight, "patches", []))
        weight.patches = base[key] + [(patches, key)]
        # ComfyUI applies forced hooks (a text encoder's) inside load(), before load() attaches the slot
        slot = gguf_options.slot_of(self.model) or gguf_options.attach(self.model, GGMLLayer, self.gguf_options)
        gguf_options.warn_once(slot, ("hooks",), "hook (scheduled) LoRAs now reach the "
                               "quantized weights of this GGUF model; 0.1.3 skipped them. Connect GGUF Legacy "
                               "Processing (v0.1.3) to get 0.1.3's result.")

    def patch_hook_weight_to_device(self, hooks, combined_patches, key, original_weights, memory_counter):
        weight = self._hookable(key, combined_patches[key]) if key in combined_patches else None
        if weight is None:
            return super().patch_hook_weight_to_device(hooks, combined_patches, key, original_weights, memory_counter)
        self._attach_hook_patches(key, weight, combined_patches[key])
        if original_weights is not None:
            original_weights.pop(key, None) # as ComfyUI does once a key is patched
        if self.hook_mode == comfy.hooks.EnumHookMode.MaxSpeed: # ComfyUI reapplies cached keys only
            self.cached_hook_patches.setdefault(hooks, {})[key] = (HookPatches(combined_patches[key]), weight.device)

    def patch_cached_hook_weights(self, cached_weights, key, memory_counter):
        entry = cached_weights[key][0]
        if not isinstance(entry, HookPatches):
            return super().patch_cached_hook_weights(cached_weights, key, memory_counter)
        self._attach_hook_patches(key, comfy.utils.get_attr(self.model, key), entry.patches)

    def unpatch_hooks(self, whitelist_keys_set=None):
        base = self._hook_state()
        for key in [k for k in base if not whitelist_keys_set or k in whitelist_keys_set]:
            comfy.utils.get_attr(self.model, key).patches = base.pop(key)
        return super().unpatch_hooks(whitelist_keys_set)

class HookPatches:
    """A cached hook patch on a quantized weight (cached_hook_patches holds baked weights for every other key)."""
    def __init__(self, patches):
        self.patches = patches

    def to(self, *args, **kwargs):
        return self

def is_reserve_key(model, key):
    """The VRAM-estimate entry ops.GGMLLayer puts in the state dict of the largest quantized layer,
    "<layer>.temp.weight": a meta tensor with no parameter behind it."""
    if not key.endswith("temp.weight"):
        return False
    layer_key = key[:-len("temp.weight")].rstrip(".")
    try:
        layer = comfy.utils.get_attr(model, layer_key) if layer_key else model
    except AttributeError:
        return False
    return isinstance(layer, GGMLLayer) and layer.largest_layer and "temp" not in layer._modules

def save_dtype(patcher):
    """The dtype quantized weights are saved in: the model's compute dtype, which its layers dequantize to."""
    m = patcher.model
    dtype = getattr(m, "manual_cast_dtype", None)
    if dtype is None and hasattr(m, "get_dtype"):
        try:
            dtype = m.get_dtype()
        except Exception:
            dtype = None
    if dtype is None:
        dtypes = getattr(m, "dtypes", None) # text encoders
        if isinstance(dtypes, (set, frozenset, list, tuple)) and len(dtypes) == 1:
            dtype = next(iter(dtypes))
    return dtype if isinstance(dtype, torch.dtype) and dtype.is_floating_point else torch.float32

def weight_for_saving(patcher, key, device_to=None):
    """patch_weight_to_device(key, return_weight=True): the weight as the model computes with it. A quantized weight
    goes through its layer's own get_weight (dequantized to the compute dtype with the layer's dequant_dtype, its
    patches applied after dequantization, as in a forward pass); an unquantized one gets its patches as
    patch_weight_to_device bakes them, unless they are baked in already."""
    weight = comfy.utils.get_attr(patcher.model, key)
    patches = patcher.patches.get(key)
    if isinstance(weight, GGMLTensor) and is_quantized(weight):
        op_key = key.rpartition(".")[0]
        layer = comfy.utils.get_attr(patcher.model, op_key) if op_key else None
        w = GGMLTensor(_plain(weight), tensor_type=weight.tensor_type, tensor_shape=weight.tensor_shape)
        _copy_convrot_attrs(weight, w)
        if device_to is not None:
            w = w.to(device_to)
        if patches:
            w.patches = [(patches, key)]
        dtype = save_dtype(patcher)
        out = layer.get_weight(w, dtype) if isinstance(layer, GGMLLayer) else dequantize_tensor(w, dtype)
        return _plain(out).to(dtype)
    if patches and key not in patcher.backup:
        if device_to is not None:
            temp_weight = comfy.model_management.cast_to_device(weight, device_to, torch.float32, copy=True)
        else:
            temp_weight = weight.to(torch.float32, copy=True)
        out_weight = comfy.lora.calculate_weight(patches, temp_weight, key)
        weight = comfy.float.stochastic_rounding(out_weight, weight.dtype)
    return _plain(weight)

def state_dict_for_saving(patcher, model, prefix):
    """ModelPatcher.model_state_dict_for_saving for a GGUF model. ComfyUI's version wraps raw quantized blocks in a
    float parameter (a RuntimeError) and keeps the fake meta tensors a GGUF layer's state dict holds. Here every GGML
    layer's weight and bias is a lazy parameter (ComfyUI's LazyCastingParam) over a meta tensor of the saved dtype
    and shape: safetensors writes that header and asks for the data, which weight_for_saving computes one tensor at
    a time. Other entries as in ComfyUI."""
    lazy = getattr(comfy.model_patcher, "LazyCastingParam", None)
    dtype = None
    out = {}
    for k, v in model.state_dict().items():
        if is_reserve_key(model, k):
            continue
        op_key, _, name = k.rpartition(".")
        try:
            op = comfy.utils.get_attr(model, op_key) if op_key else model
        except AttributeError:
            op = None
        if name not in ("weight", "bias") or op is None:
            out[k] = v
            continue
        if isinstance(op, GGMLLayer):
            w = getattr(op, name, None)
            if w is None:
                out[k] = v
                continue
            if is_quantized(w):
                dtype = dtype or save_dtype(patcher)
                carrier = torch.empty(tuple(w.tensor_shape), dtype=dtype, device="meta")
            else:
                carrier = torch.empty(tuple(w.size()), dtype=w.dtype, device="meta")
        elif not hasattr(op, "comfy_cast_weights") or getattr(op, "comfy_patched_weights", False) is True:
            out[k] = v
            continue
        else:
            carrier = comfy.utils.get_attr(patcher.model, prefix + k)
        if lazy is None: # a ComfyUI without lazy saving (it doesn't call this either): the weight itself
            out[k] = weight_for_saving(patcher, prefix + k, patcher.load_device).to("cpu")
        else:
            out[k] = lazy(patcher, prefix + k, carrier)
    return out

class DequantizeOnConvert:
    """get_key_patches' convert function for a quantized GGUF weight (ModelMergeSimple and the other merge nodes,
    original weights for hook patches). ComfyUI casts the weight to its float intermediate dtype before converting
    it (comfy.lora.calculate_weight): the raw block bytes come through that cast exactly (integers up to 255 are
    exact in fp16, bf16 and fp32), so they are cast back and dequantized to that dtype. On the raw tensor itself it
    dequantizes to float32."""
    def __init__(self, weight, convert):
        self.weight = weight
        self.convert = convert

    def __call__(self, t, inplace=False, **kwargs):
        w = self.weight
        dtype = t.dtype if t.dtype.is_floating_point else torch.float32
        raw = t if t.dtype == w.dtype else t.to(w.dtype)
        q = GGMLTensor(_plain(raw), tensor_type=w.tensor_type, tensor_shape=w.tensor_shape)
        _copy_convrot_attrs(w, q)
        out = _plain(dequantize_tensor(q, dtype))
        return self.convert(out, inplace=inplace, **kwargs) if self.convert is not None else out

class GGUFLoraPatch:
    """A LoRA patch on a dequantized GGUF weight, computed like the regular path (GGMLLayer.get_weight):
    comfy.lora.calculate_weight with its default fp32 intermediate. ComfyUI's LowVramPatch would do the
    math in the weight's own dtype (bf16/fp16), which changes the image."""
    def __init__(self, lowvram_patch):
        self.lowvram_patch = lowvram_patch

    def __call__(self, weight):
        p = self.lowvram_patch
        patches = getattr(p, "prepared_patches", None)
        if patches is None:
            patches = p.patches[p.key]
        return lora_kernels.calculate_weight(patches, weight, p.key)

class GGUFModelPatcherDynamic(comfy.model_patcher.ModelPatcherDynamic if hasattr(comfy.model_patcher, "ModelPatcherDynamic") else object):
    """ComfyUI's dynamic VRAM patcher for GGUF weights (dynamic_vram option). A LoRA can't be folded back
    into a GGUF block, so ComfyUI's requantizing patch path (*_lowvram_function) is turned into a patch
    applied after dequantization on every call (*_function), as Nif00/ComfyUI-GGUF does, with the
    regular path's fp32 LoRA math."""
    patch_on_device = False

    def load(self, *args, **kwargs):
        super().load(*args, **kwargs)
        for m in self.model.modules():
            for param in ("weight", "bias"):
                fn = getattr(m, param + "_lowvram_function", None)
                if fn is not None:
                    setattr(m, param + "_lowvram_function", None)
                    if getattr(fn, "is_lowvram_patch", False) and hasattr(fn, "patches") and hasattr(fn, "key"):
                        fn = GGUFLoraPatch(fn)
                    setattr(m, param + "_function", list(getattr(m, param + "_function", [])) + [fn])
        if self.patch_on_device:
            for key in self.patches:
                self.patches[key] = move_patch_to_device(self.patches[key], self.load_device)

    def clone(self, disable_dynamic=False, model_override=None, **kwargs):
        if disable_dynamic:
            # ComfyUI wants a regular (non-dynamic) copy: rebuild the model on the regular GGUF path
            # and give back our regular patcher, so a LoRA still patches the dequantized weights
            if model_override is None:
                temp = self.cached_patcher_init[0](*self.cached_patcher_init[1], disable_dynamic=True)
                model_override = temp.get_clone_model_override()
            src = self.__class__
            self.__class__ = GGUFModelPatcher
            try:
                n = comfy.model_patcher.ModelPatcher.clone(self, model_override=model_override, **kwargs)
            finally:
                self.__class__ = src
            n.__class__ = GGUFModelPatcher
            n.patch_on_device = self.patch_on_device
            n.gguf_path = getattr(self, "gguf_path", None)
            return n
        n = super().clone(disable_dynamic=disable_dynamic, model_override=model_override, **kwargs)
        n.patch_on_device = self.patch_on_device
        n.gguf_path = getattr(self, "gguf_path", None)
        return n

def as_gguf_dynamic_patcher(model_patcher):
    """Clone ComfyUI's dynamic patcher into the GGUF one (same model, patches and state)."""
    src = model_patcher.__class__
    model_patcher.__class__ = GGUFModelPatcherDynamic
    try:
        return model_patcher.clone()
    finally:
        model_patcher.__class__ = src

def load_unet_regular(unet_name, dequant_dtype, patch_dtype, patch_on_device, mmap_policy, model_dtype, disable_dynamic=True):
    """cached_patcher_init for the dynamic path: the same model on the regular GGUF path."""
    return UnetLoaderGGUF().load_unet(unet_name, dequant_dtype, patch_dtype, patch_on_device, None,
                                      mmap_policy, model_dtype, dynamic_vram="off")[0]

class UnetLoaderGGUF:
    @classmethod
    def INPUT_TYPES(s):
        unet_names = [x for x in folder_paths.get_filename_list("unet_gguf")]
        return {
            "required": {
                "unet_name": (unet_names,),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    CATEGORY = "bootleg"
    TITLE = "Unet Loader (GGUF)"

    def load_unet(self, unet_name, dequant_dtype=None, patch_dtype=None, patch_on_device=None, compile_dequant=None,
                  mmap_policy="auto", model_dtype="default", dynamic_vram="off"):
        if compile_dequant is not None:
            set_compile_dequant(compile_dequant)
        if dynamic_vram == "on":
            if dynamic.available():
                return (self.load_unet_dynamic(unet_name, dequant_dtype, patch_dtype, patch_on_device, mmap_policy, model_dtype),)
            logging.warning("ComfyUI-GGUF: dynamic VRAM isn't available in this ComfyUI (needs comfy-aimdo, and no "
                            "--disable-dynamic-vram), loading on the regular GGUF path")
        ops = GGMLOps()
        ops.Linear.dequant_dtype = _dtype_option(dequant_dtype)
        ops.Linear.patch_dtype = _dtype_option(patch_dtype)

        unet_path, sd, extra = _read_unet(unet_name)
        annotate_file_path(sd, unet_path)
        model_options = {"custom_operations": ops}
        if _dtype_option(model_dtype) is not None:
            model_options["dtype"] = _dtype_option(model_dtype)
        with dequant_on_copy():
            model = _load_diffusion_model(sd, extra, unet_path, model_options)
        fixed = dequantize_bare_tensors(model.model.diffusion_model, model.model.get_dtype())
        if fixed:
            logging.info(f"ComfyUI-GGUF: dequantized {fixed} quantized tensor(s) outside GGML layers")
        reserve_dequant_memory(model.model, dequant_reserve_bytes(model.model.diffusion_model))
        model = GGUFModelPatcher.clone(model)
        model.patch_on_device = patch_on_device
        model.gguf_path = unet_path
        model.mmap_policy = mmap_policy if mmap_policy in MMAP_POLICIES else "auto"
        # this model's own options (E1, E2); the class attributes and the switch above stay 0.1.3's global record,
        # which GGUF Legacy Processing (v0.1.3) and layers built outside these loaders read
        model.gguf_options = gguf_options.Options(dequant_dtype=_dtype_option(dequant_dtype), patch_dtype=_dtype_option(patch_dtype),
                                                  compile_dequant=bool(compile_dequant), int8="auto")
        model.read_ahead = True
        model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, after_sampling.KEY, after_sampling.wrapper)
        return (model,)

    def load_unet_dynamic(self, unet_name, dequant_dtype, patch_dtype, patch_on_device, mmap_policy, model_dtype):
        if dequant_dtype not in ("default", None) or patch_dtype not in ("default", None):
            logging.warning("ComfyUI-GGUF: dequant_dtype / patch_dtype apply to the regular path only, ignored with dynamic_vram")
        unet_path, sd, extra = _read_unet(unet_name)
        dtype = _dtype_option(model_dtype) or dynamic.regular_path_unet_dtype(sd, extra.get("metadata", {}))
        reserve = dequant_reserve_bytes(sd.values())
        sd = dynamic.quantized_state_dict(sd)
        annotate_file_path(sd, unet_path)
        if fileslice.supported(): # comfy-aimdo reads these weights from the file, not through the memory map
            logging.info(f"ComfyUI-GGUF: {fileslice.annotate(sd.values())} of {len(sd)} tensors are read from the file")
        model = _load_diffusion_model(sd, extra, unet_path, {"dtype": dtype} if dtype is not None else {})
        fixed = dynamic.dequantize_bare_quantized(model.model.diffusion_model, model.model.get_dtype())
        if fixed:
            logging.info(f"ComfyUI-GGUF: dequantized {fixed} quantized tensor(s) outside model layers")
        reserve_dequant_memory(model.model, reserve)
        model = as_gguf_dynamic_patcher(model)
        model.patch_on_device = patch_on_device
        model.gguf_path = unet_path
        model.cached_patcher_init = (load_unet_regular, (unet_name, dequant_dtype, patch_dtype, patch_on_device, mmap_policy, model_dtype))
        logging.info(f"ComfyUI-GGUF: '{unet_name}' loaded for dynamic VRAM, compute dtype {model.model.get_dtype()}")
        return model

def _dtype_option(name):
    """A loader dtype option: None for "default", "target" as is, a torch dtype for its name."""
    if name in ("default", None):
        return None
    return name if name == "target" else getattr(torch, name)

def _read_unet(unet_name):
    unet_path = folder_paths.get_full_path("unet", unet_name)
    sd, extra = gguf_sd_loader(unet_path)
    return unet_path, sd, extra

def _load_diffusion_model(sd, extra, unet_path, model_options):
    kwargs = {}
    if "metadata" in inspect.signature(comfy.sd.load_diffusion_model_state_dict).parameters:
        kwargs["metadata"] = extra.get("metadata", {})
    model = comfy.sd.load_diffusion_model_state_dict(sd, model_options=model_options, **kwargs)
    if model is None:
        logging.error("ERROR UNSUPPORTED UNET {}".format(unet_path))
        raise RuntimeError(
            "ERROR: Could not detect model type of: {}\n(gguf arch: {}) - this ComfyUI version may not support this model yet, try updating ComfyUI.".format(
                unet_path, extra.get("arch_str")))
    return model

class UnetLoaderGGUFAdvanced(UnetLoaderGGUF):
    @classmethod
    def INPUT_TYPES(s):
        unet_names = [x for x in folder_paths.get_filename_list("unet_gguf")]
        return {
            "required": {
                "unet_name": (unet_names,),
                "dequant_dtype": (["default", "target", "float32", "float16", "bfloat16"], {"default": "default"}),
                "patch_dtype": (["default", "target", "float32", "float16", "bfloat16"], {"default": "default"}),
                "patch_on_device": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "compile_dequant": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Fuse the dequantization kernels with torch.compile (needs triton). Global setting, first steps are slower while compiling.",
                }),
                "mmap_policy": (list(MMAP_POLICIES), {
                    "default": "auto",
                    "tooltip": "auto: copy the model into RAM when it fits (or when ComfyUI reports a slow disk), keep a model bigger than free RAM memory-mapped. copy to RAM: always copy, as the original ComfyUI-GGUF. keep mmap: never copy.",
                }),
                "model_dtype": (["default", "float16", "bfloat16", "float32"], {
                    "default": "default",
                    "tooltip": "dtype of the model's unquantized weights and of the computation. default lets ComfyUI pick it for your GPU.",
                }),
                "dynamic_vram": (["off", "on"], {
                    "default": "off",
                    "tooltip": "Experimental. on: hand the GGUF weights to ComfyUI's dynamic VRAM loader (comfy-aimdo), which pages them between disk, RAM and VRAM itself. Needs a ComfyUI with dynamic VRAM; otherwise the regular path is used.",
                }),
            }
        }
    TITLE = "Unet Loader (GGUF/Advanced)"

CLIP_DEVICE_INPUT = (["default", "cpu"], {
    "advanced": True,
    "tooltip": "cpu runs this text encoder on the CPU, like the stock CLIP loaders' option.",
})

class CLIPLoaderGGUF:
    @classmethod
    def INPUT_TYPES(s):
        base = nodes.CLIPLoader.INPUT_TYPES()
        return {
            "required": {
                "clip_name": (s.get_filename_list(),),
                "type": base["required"]["type"],
            },
            "optional": {
                "device": CLIP_DEVICE_INPUT,
            },
        }

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"
    CATEGORY = "bootleg"
    TITLE = "CLIPLoader (GGUF)"

    @classmethod
    def get_filename_list(s):
        files = []
        files += folder_paths.get_filename_list("clip")
        files += folder_paths.get_filename_list("clip_gguf")
        return sorted(files)

    def load_data(self, ckpt_paths):
        clip_data = []
        for p in ckpt_paths:
            if p.endswith(".gguf"):
                sd = gguf_clip_loader(p)
            else:
                sd = comfy.utils.load_torch_file(p, safe_load=True)
                if "scaled_fp8" in sd: # NOTE: Scaled FP8 would require different custom ops, but only one can be active
                    raise NotImplementedError(f"Mixing scaled FP8 with GGUF is not supported! Use regular CLIP loader or switch model(s)\n({p})")
            clip_data.append(sd)
        return clip_data

    def load_patcher(self, clip_paths, clip_type, clip_data, device="default"):
        for path, sd in zip(clip_paths, clip_data):
            annotate_file_path(sd, path)
        model_options = {
            "custom_operations": GGMLOps,
            "initial_device": comfy.model_management.text_encoder_offload_device(),
        }
        if device == "cpu": # same as the stock CLIP loaders' device option
            model_options["load_device"] = model_options["offload_device"] = torch.device("cpu")
        with dequant_on_copy():
            clip = comfy.sd.load_text_encoder_state_dicts(
                clip_type = clip_type,
                state_dicts = clip_data,
                model_options = model_options,
                embedding_directory = folder_paths.get_folder_paths("embeddings"),
            )
        te_dtype = clip.patcher.model_dtype() or comfy.model_management.text_encoder_dtype(clip.patcher.load_device)
        dequantize_bare_tensors(clip.cond_stage_model, te_dtype, plain_unquantized=True)
        clip.patcher = GGUFModelPatcher.clone(clip.patcher)
        clip.patcher.move_strays = True
        clip.patcher.gguf_files = tuple(clip_paths) # for GGUF Inspect
        # no mmproj: an image input raises a clear error instead of running the vision tower without its weights
        guard_missing_vision(clip_paths, clip.cond_stage_model)
        return clip

    def load_clip(self, clip_name, type="stable_diffusion", device="default"):
        clip_path = folder_paths.get_full_path("clip", clip_name)
        clip_type = getattr(comfy.sd.CLIPType, type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)
        return (self.load_patcher([clip_path], clip_type, self.load_data([clip_path]), device),)

class DualCLIPLoaderGGUF(CLIPLoaderGGUF):
    @classmethod
    def INPUT_TYPES(s):
        base = nodes.DualCLIPLoader.INPUT_TYPES()
        file_options = (s.get_filename_list(), )
        return {
            "required": {
                "clip_name1": file_options,
                "clip_name2": file_options,
                "type": base["required"]["type"],
            },
            "optional": {
                "device": CLIP_DEVICE_INPUT,
            },
        }

    TITLE = "DualCLIPLoader (GGUF)"

    def load_clip(self, clip_name1, clip_name2, type, device="default"):
        clip_path1 = folder_paths.get_full_path("clip", clip_name1)
        clip_path2 = folder_paths.get_full_path("clip", clip_name2)
        clip_paths = (clip_path1, clip_path2)
        clip_type = getattr(comfy.sd.CLIPType, type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)
        return (self.load_patcher(clip_paths, clip_type, self.load_data(clip_paths), device),)

class TripleCLIPLoaderGGUF(CLIPLoaderGGUF):
    @classmethod
    def INPUT_TYPES(s):
        file_options = (s.get_filename_list(), )
        return {
            "required": {
                "clip_name1": file_options,
                "clip_name2": file_options,
                "clip_name3": file_options,
            },
            "optional": {
                "device": CLIP_DEVICE_INPUT,
            },
        }

    TITLE = "TripleCLIPLoader (GGUF)"

    def load_clip(self, clip_name1, clip_name2, clip_name3, type="sd3", device="default"):
        clip_path1 = folder_paths.get_full_path("clip", clip_name1)
        clip_path2 = folder_paths.get_full_path("clip", clip_name2)
        clip_path3 = folder_paths.get_full_path("clip", clip_name3)
        clip_paths = (clip_path1, clip_path2, clip_path3)
        clip_type = getattr(comfy.sd.CLIPType, type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)
        return (self.load_patcher(clip_paths, clip_type, self.load_data(clip_paths), device),)

class QuadrupleCLIPLoaderGGUF(CLIPLoaderGGUF):
    @classmethod
    def INPUT_TYPES(s):
        file_options = (s.get_filename_list(), )
        return {
            "required": {
                "clip_name1": file_options,
                "clip_name2": file_options,
                "clip_name3": file_options,
                "clip_name4": file_options,
            },
            "optional": {
                "device": CLIP_DEVICE_INPUT,
            },
        }

    TITLE = "QuadrupleCLIPLoader (GGUF)"

    def load_clip(self, clip_name1, clip_name2, clip_name3, clip_name4, type="stable_diffusion", device="default"):
        clip_path1 = folder_paths.get_full_path("clip", clip_name1)
        clip_path2 = folder_paths.get_full_path("clip", clip_name2)
        clip_path3 = folder_paths.get_full_path("clip", clip_name3)
        clip_path4 = folder_paths.get_full_path("clip", clip_name4)
        clip_paths = (clip_path1, clip_path2, clip_path3, clip_path4)
        clip_type = getattr(comfy.sd.CLIPType, type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)
        return (self.load_patcher(clip_paths, clip_type, self.load_data(clip_paths), device),)

NODE_CLASS_MAPPINGS = {
    "UnetLoaderGGUF": UnetLoaderGGUF,
    "CLIPLoaderGGUF": CLIPLoaderGGUF,
    "DualCLIPLoaderGGUF": DualCLIPLoaderGGUF,
    "TripleCLIPLoaderGGUF": TripleCLIPLoaderGGUF,
    "QuadrupleCLIPLoaderGGUF": QuadrupleCLIPLoaderGGUF,
    "UnetLoaderGGUFAdvanced": UnetLoaderGGUFAdvanced,
}

