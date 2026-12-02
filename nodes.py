# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
# Modified by ComfyUI-GGUF-Next: compile_dequant option, load-time dequant hook, duplicate install warning
import os
import torch
import logging
import inspect
import collections

import nodes
import comfy.sd
import comfy.lora
import comfy.float
import comfy.utils
import comfy.model_patcher
import comfy.model_management
import folder_paths

from .ops import GGMLOps, GGMLLayer, move_patch_to_device, dequant_on_copy, dequantize_bare_tensors
from .loader import gguf_sd_loader, gguf_clip_loader
from .dequant import is_quantized, is_torch_compatible, set_compile_dequant, supported_qtypes, COMFY_QTYPES
from . import dequant
from . import dynamic

logging.info(f"ComfyUI-GGUF-Next: native dequant for {', '.join(supported_qtypes())}")

def warn_on_duplicate_install():
    """Both packs register the same node IDs - whichever loads last silently wins."""
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    dupes = []
    try:
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if path == here or name.endswith(".disabled") or not os.path.isdir(path):
                continue
            node_file = os.path.join(path, "nodes.py")
            if os.path.isfile(node_file):
                with open(node_file, "r", encoding="utf-8", errors="ignore") as f:
                    if "class UnetLoaderGGUF" in f.read():
                        dupes.append(name)
    except OSError:
        return
    if dupes:
        logging.warning(
            "ComfyUI-GGUF-Next: another GGUF node pack is installed (%s). It registers the same nodes, "
            "so whichever loads last wins. Disable it (rename the folder to '<name>.disabled') to use GGUF-Next.",
            ", ".join(dupes))

warn_on_duplicate_install()

def update_folder_names_and_paths(key, targets=[]):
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

def storage_is_slow(path):
    """True only when ComfyUI positively detects the file's disk as slow (comfy.storage.fast_storage is False).
    Unknown (None, e.g. btrfs, or a ComfyUI without comfy.storage) counts as fast."""
    if not path:
        return False
    try:
        import comfy.storage
        return comfy.storage.fast_storage(path) is False
    except Exception:
        return False

MMAP_POLICIES = ("auto", "copy to RAM", "keep mmap")

# Peak extra VRAM while one quantized weight is dequantized, in bytes per element of the weight:
# the bf16/fp16 output (2) plus the kernels' temporaries. Measured on CUDA with a 12288x4096 weight.
DEQUANT_PEAK_BYTES = {
    "BF16": 8, "Q1_0": 4, "Q2_K": 5.5, "Q3_K": 5.5, "Q4_0": 4, "Q4_1": 5, "Q4_K": 5.5, "Q5_0": 10, "Q5_1": 10,
    "Q5_K": 7.5, "Q6_K": 5.5, "Q8_0": 4, "Q8_K": 6, "TQ1_0": 13, "TQ2_0": 4, "IQ1_S": 7.5, "IQ1_M": 7.5,
    "IQ2_XXS": 9.5, "IQ2_XS": 9.5, "IQ2_S": 9, "IQ3_XXS": 9.5, "IQ3_S": 9.5, "IQ4_NL": 11, "IQ4_XS": 10.5,
    "MXFP4": 13.5, "NVFP4": 13.5,
}
DEQUANT_PEAK_DEFAULT = 13.5

def _dequant_peak_bytes(w):
    if w is None or not is_quantized(w):
        return 0
    numel = 1
    for v in getattr(w, "tensor_shape", w.shape):
        numel *= int(v)
    qtype = getattr(w, "tensor_type", None)
    if qtype in COMFY_QTYPES: # decoded in row chunks: the output plus three fp32 chunks
        return numel * 2 + 3 * dequant._CONVROT_CHUNK * 4
    return int(numel * DEQUANT_PEAK_BYTES.get(getattr(qtype, "name", ""), DEQUANT_PEAK_DEFAULT))

def dequant_reserve_bytes(module_or_tensors):
    """VRAM the largest quantized weight needs while it is dequantized for a layer call.
    ComfyUI only budgets the output tensor (2 bytes per element), so on a nearly full card the
    temporaries ran out of memory (Ideogram 4 and Qwen-Image 2.1 on 4 GB). Takes a model (its GGML
    layers' weights) or an iterable of tensors (a state dict's values)."""
    if isinstance(module_or_tensors, torch.nn.Module):
        tensors = (getattr(m, p, None) for m in module_or_tensors.modules() if isinstance(m, GGMLLayer)
                   for p in ("weight", "bias"))
    else:
        tensors = module_or_tensors
    return max((_dequant_peak_bytes(w) for w in tensors), default=0)

def reserve_dequant_memory(base_model, reserve_bytes):
    """Make the sampler keep reserve_bytes of VRAM free for dequantization when it decides how much
    of the model to load (comfy.sampler_helpers asks model.model.memory_required)."""
    if reserve_bytes <= 0 or getattr(base_model, "_gguf_dequant_reserve", 0) == reserve_bytes:
        return
    orig = getattr(base_model, "_gguf_memory_required", None) or base_model.memory_required
    def memory_required(*args, **kwargs):
        return orig(*args, **kwargs) + reserve_bytes
    base_model._gguf_memory_required = orig
    base_model._gguf_dequant_reserve = reserve_bytes
    base_model.memory_required = memory_required

def annotate_file_path(sd, path):
    """Tell ComfyUI which file the weights come from: its fast-disk check (dynamic VRAM, the
    "Model storage policy" log line) otherwise sees no path for GGUF models."""
    try:
        import comfy.storage
        comfy.storage.annotate_state_dict(sd, path)
    except Exception:
        pass

def release_mmap_policy(model_bytes, available_bytes=None, path=None, swap_free_bytes=None, mode="auto"):
    """Whether to copy the offloaded weights out of the file mmap on first load, as upstream does.
    For a model bigger than free RAM that copy can only land in swap, so it is skipped and the weights
    are read from the file through the page cache instead. From a slow disk (HDD) re-reading the file
    on every step costs more than one copy into RAM and swap, so there the model is copied whenever
    RAM and free swap can hold it. The mmap_policy option of Unet Loader (GGUF/Advanced) can force
    either way: "copy to RAM" (upstream behaviour) or "keep mmap"."""
    if mode == "copy to RAM":
        return True
    if mode == "keep mmap":
        return False
    try:
        import psutil
    except Exception:
        psutil = None
    if available_bytes is None:
        if psutil is None:
            return True
        try:
            available_bytes = psutil.virtual_memory().available
        except Exception:
            return True
    if model_bytes < available_bytes * 0.8:
        return True
    if storage_is_slow(path):
        if swap_free_bytes is None:
            try:
                swap_free_bytes = psutil.swap_memory().free if psutil is not None else 0
            except Exception:
                swap_free_bytes = 0
        if model_bytes < (available_bytes + swap_free_bytes) * 0.8:
            logging.info("ComfyUI-GGUF: model file is on a slow disk, copying it to RAM instead of re-reading it on every step")
            return True
    return False

class GGUFModelPatcher(comfy.model_patcher.ModelPatcher):
    patch_on_device = False
    mmap_policy = "auto"

    def patch_weight_to_device(self, key, device_to=None, inplace_update=False):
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
        # TODO: Find another way to not unload after patches
        return super().unpatch_model(device_to=device_to, unpatch_weights=unpatch_weights)


    def pin_weight_to_device(self, key):
        op_key = key.rsplit('.', 1)[0]
        if not self.mmap_released and op_key in self.named_modules_to_munmap:
            # TODO: possible to OOM, find better way to detach
            self.named_modules_to_munmap[op_key].to(self.load_device).to(self.offload_device)
            del self.named_modules_to_munmap[op_key]
        super().pin_weight_to_device(key)

    mmap_released = False
    named_modules_to_munmap = {}

    def load(self, *args, force_patch_weights=False, **kwargs):
        if not self.mmap_released and not release_mmap_policy(self.model_size(), path=getattr(self, "gguf_path", None), mode=self.mmap_policy):
            reason = "mmap_policy is 'keep mmap'" if self.mmap_policy == "keep mmap" else "it is larger than free RAM"
            logging.info(f"ComfyUI-GGUF: keeping the model ({self.model_size() / 2**30:.1f} GiB) memory-mapped instead of copying it to RAM: {reason}")
            self.mmap_released = True # nothing to release, weights stay file-backed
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
                for n, m in linked:
                    # TODO: possible to OOM, find better way to detach
                    m.to(self.load_device).to(self.offload_device)
            self.mmap_released = True
            self.named_modules_to_munmap = {}

    def clone(self, *args, **kwargs):
        src_cls = self.__class__
        self.__class__ = GGUFModelPatcher
        n = super().clone(*args, **kwargs)
        n.__class__ = GGUFModelPatcher
        self.__class__ = src_cls
        # GGUF specific clone values below
        n.patch_on_device = getattr(self, "patch_on_device", False)
        n.mmap_released = getattr(self, "mmap_released", False)
        n.gguf_path = getattr(self, "gguf_path", None)
        n.mmap_policy = getattr(self, "mmap_policy", "auto")
        if src_cls != GGUFModelPatcher:
            n.size = 0 # force recalc
        return n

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
        return comfy.lora.calculate_weight(patches, weight, p.key)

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
        if dynamic_vram == "on":
            if dynamic.available():
                if compile_dequant is not None:
                    set_compile_dequant(compile_dequant)
                return (self.load_unet_dynamic(unet_name, dequant_dtype, patch_dtype, patch_on_device, mmap_policy, model_dtype),)
            logging.warning("ComfyUI-GGUF: dynamic VRAM isn't available in this ComfyUI (needs comfy-aimdo, and no "
                            "--disable-dynamic-vram), loading on the regular GGUF path")
        ops = GGMLOps()
        if compile_dequant is not None:
            set_compile_dequant(compile_dequant)

        if dequant_dtype in ("default", None):
            ops.Linear.dequant_dtype = None
        elif dequant_dtype in ["target"]:
            ops.Linear.dequant_dtype = dequant_dtype
        else:
            ops.Linear.dequant_dtype = getattr(torch, dequant_dtype)

        if patch_dtype in ("default", None):
            ops.Linear.patch_dtype = None
        elif patch_dtype in ["target"]:
            ops.Linear.patch_dtype = patch_dtype
        else:
            ops.Linear.patch_dtype = getattr(torch, patch_dtype)

        # init model
        unet_path = folder_paths.get_full_path("unet", unet_name)
        sd, extra = gguf_sd_loader(unet_path)
        annotate_file_path(sd, unet_path)

        kwargs = {}
        valid_params = inspect.signature(comfy.sd.load_diffusion_model_state_dict).parameters
        if "metadata" in valid_params:
            kwargs["metadata"] = extra.get("metadata", {})

        model_options = {"custom_operations": ops}
        if model_dtype not in ("default", None):
            model_options["dtype"] = getattr(torch, model_dtype)
        with dequant_on_copy():
            model = comfy.sd.load_diffusion_model_state_dict(sd, model_options=model_options, **kwargs)
        if model is None:
            logging.error("ERROR UNSUPPORTED UNET {}".format(unet_path))
            raise RuntimeError(
                "ERROR: Could not detect model type of: {}\n(gguf arch: {}) - this ComfyUI version may not support this model yet, try updating ComfyUI.".format(
                    unet_path, extra.get("arch_str")))
        fixed = dequantize_bare_tensors(model.model.diffusion_model, model.model.get_dtype())
        if fixed:
            logging.info(f"ComfyUI-GGUF: dequantized {fixed} quantized tensor(s) outside GGML layers")
        reserve_dequant_memory(model.model, dequant_reserve_bytes(model.model.diffusion_model))
        model = GGUFModelPatcher.clone(model)
        model.patch_on_device = patch_on_device
        model.gguf_path = unet_path
        model.mmap_policy = mmap_policy if mmap_policy in MMAP_POLICIES else "auto"
        return (model,)

    def load_unet_dynamic(self, unet_name, dequant_dtype, patch_dtype, patch_on_device, mmap_policy, model_dtype):
        if dequant_dtype not in ("default", None) or patch_dtype not in ("default", None):
            logging.warning("ComfyUI-GGUF: dequant_dtype / patch_dtype apply to the regular path only, ignored with dynamic_vram")
        unet_path = folder_paths.get_full_path("unet", unet_name)
        sd, extra = gguf_sd_loader(unet_path)
        metadata = extra.get("metadata", {})
        if model_dtype not in ("default", None):
            dtype = getattr(torch, model_dtype)
        else:
            dtype = dynamic.regular_path_unet_dtype(sd, metadata)
        reserve = dequant_reserve_bytes(sd.values())
        sd = dynamic.quantized_state_dict(sd)
        annotate_file_path(sd, unet_path)

        kwargs = {}
        valid_params = inspect.signature(comfy.sd.load_diffusion_model_state_dict).parameters
        if "metadata" in valid_params:
            kwargs["metadata"] = metadata
        model = comfy.sd.load_diffusion_model_state_dict(sd, model_options={"dtype": dtype} if dtype is not None else {}, **kwargs)
        if model is None:
            raise RuntimeError(
                "ERROR: Could not detect model type of: {}\n(gguf arch: {}) - this ComfyUI version may not support this model yet, try updating ComfyUI.".format(
                    unet_path, extra.get("arch_str")))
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
                "device": (["default", "cpu"], {"advanced": True, "tooltip": "cpu runs this text encoder on the CPU, like the stock CLIP loaders' option."}),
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
        dequantize_bare_tensors(clip.cond_stage_model, te_dtype)
        clip.patcher = GGUFModelPatcher.clone(clip.patcher)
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
                "device": (["default", "cpu"], {"advanced": True, "tooltip": "cpu runs this text encoder on the CPU, like the stock CLIP loaders' option."}),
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
                "device": (["default", "cpu"], {"advanced": True, "tooltip": "cpu runs this text encoder on the CPU, like the stock CLIP loaders' option."}),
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
                "device": (["default", "cpu"], {"advanced": True, "tooltip": "cpu runs this text encoder on the CPU, like the stock CLIP loaders' option."}),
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

