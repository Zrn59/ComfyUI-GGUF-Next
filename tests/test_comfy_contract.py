# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Contract with ComfyUI internals (PLAN.md M1): every ComfyUI function, class or attribute the pack calls,
with the parameter positions it relies on, and every ComfyUI method the pack overrides. A failure here
means ComfyUI changed under us; it names the API instead of failing somewhere deep in a model load.
Runs in CI against both ends of the supported window (v0.3.68 and the newest release) and master.

    COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/test_comfy_contract.py
"""
import importlib
import inspect

import pytest

# (module, dotted attribute, kind, expected)
#   positional: the first parameters, in this order (the pack passes them positionally)
#   keywords:   these parameter names are accepted (the pack passes them by keyword)
#   exists:     the attribute exists
REQUIRED = [
    # the pack's wrapper passes calls on as made, but reads its own layers' calls by these positions
    ("comfy.ops", "cast_bias_weight", "positional", ["s", "input", "dtype", "device", "bias_dtype", "offloadable"]),
    ("comfy.ops", "manual_cast.Linear", "exists", None),
    ("comfy.ops", "manual_cast.Conv1d", "exists", None),
    ("comfy.ops", "manual_cast.Conv2d", "exists", None),
    ("comfy.ops", "manual_cast.Conv3d", "exists", None),
    ("comfy.ops", "manual_cast.ConvTranspose1d", "exists", None),
    ("comfy.ops", "manual_cast.ConvTranspose2d", "exists", None),
    ("comfy.ops", "manual_cast.Embedding", "exists", None),
    ("comfy.ops", "manual_cast.LayerNorm", "exists", None),
    ("comfy.ops", "manual_cast.GroupNorm", "exists", None),
    ("comfy.lora", "calculate_weight", "positional", ["patches", "weight", "key", "intermediate_dtype"]),
    ("comfy.float", "stochastic_rounding", "positional", ["value", "dtype"]),
    ("comfy.model_management", "cast_to_device", "positional", ["tensor", "device", "dtype"]),
    ("comfy.model_management", "device_supports_non_blocking", "exists", None),
    ("comfy.model_management", "text_encoder_offload_device", "exists", None),
    ("comfy.model_management", "text_encoder_dtype", "exists", None),
    ("comfy.model_management", "unet_dtype", "keywords", ["model_params", "supported_dtypes", "weight_dtype"]),
    ("comfy.utils", "get_attr", "exists", None),
    ("comfy.utils", "set_attr_param", "exists", None),
    ("comfy.utils", "copy_to_param", "exists", None),
    ("comfy.utils", "load_torch_file", "keywords", ["safe_load"]),
    ("comfy.utils", "calculate_parameters", "exists", None),
    ("comfy.utils", "weight_dtype", "exists", None),
    ("comfy.sd", "load_diffusion_model_state_dict", "keywords", ["model_options"]),
    ("comfy.sd", "load_text_encoder_state_dicts", "keywords", ["clip_type", "state_dicts", "model_options", "embedding_directory"]),
    ("comfy.sd", "CLIPType.STABLE_DIFFUSION", "exists", None),
    ("comfy.model_detection", "model_config_from_unet", "positional", ["state_dict", "unet_key_prefix"]),
    ("comfy.model_patcher", "ModelPatcher.patch_weight_to_device", "positional", ["self", "key", "device_to", "inplace_update"]),
    ("comfy.model_patcher", "ModelPatcher.unpatch_model", "positional", ["self", "device_to", "unpatch_weights"]),
    ("comfy.model_patcher", "ModelPatcher.pin_weight_to_device", "positional", ["self", "key"]),
    ("comfy.model_patcher", "ModelPatcher.load", "keywords", ["lowvram_model_memory", "force_patch_weights"]),
    ("comfy.model_patcher", "ModelPatcher.clone", "exists", None),
    ("comfy.model_patcher", "ModelPatcher.model_size", "exists", None),
    # GGUF Backend Options (M11): the LoRA VRAM reserve's sampling wrapper; GGUF Inspect
    ("comfy.model_patcher", "ModelPatcher.add_wrapper_with_key", "positional", ["self", "wrapper_type", "key", "wrapper"]),
    ("comfy.model_patcher", "ModelPatcher.remove_wrappers_with_key", "positional", ["self", "wrapper_type", "key"]),
    ("comfy.model_patcher", "ModelPatcher.loaded_size", "exists", None),
    ("comfy.patcher_extension", "WrappersMP.OUTER_SAMPLE", "exists", None),
    ("comfy.model_management", "current_loaded_models", "exists", None),
    ("nodes", "CLIPLoader", "exists", None),
    ("nodes", "DualCLIPLoader", "exists", None),
    ("folder_paths", "folder_names_and_paths", "exists", None),
    ("folder_paths", "get_filename_list", "exists", None),
    ("folder_paths", "get_full_path", "exists", None),
    ("folder_paths", "get_folder_paths", "exists", None),
]

# features the pack detects at runtime; absent on older ComfyUI versions, which is fine
OPTIONAL = [
    ("comfy.ops", "manual_cast.RMSNorm"),
    ("comfy.ops", "manual_cast.Embedding.host_rows"),
    ("comfy.ops", "uncast_bias_weight"),
    ("comfy.ops", "CastBiasWeightContext"),
    ("comfy.model_management", "cast_to"),
    ("comfy.model_management", "PINNING_ALLOWED_TYPES"),
    ("comfy.storage", "fast_storage"),
    ("comfy.storage", "annotate_state_dict"),
    ("comfy.model_patcher", "ModelPatcherDynamic"),
    ("comfy.model_patcher", "LowVramPatch"),
    ("comfy.memory_management", "aimdo_enabled"),
    ("comfy.memory_management", "TensorFileSlice"),
    ("comfy.memory_management", "read_tensor_file_slice_into"),
    ("comfy_kitchen.tensor", "QuantizedTensor"),
    ("comfy_kitchen.tensor", "BaseLayoutParams"),
    ("comfy_kitchen.tensor", "register_layout_class"),
]

# GGUFModelPatcher methods overriding ComfyUI's: they must accept every parameter ComfyUI may pass
OVERRIDES = ["patch_weight_to_device", "unpatch_model", "partially_unload", "pin_weight_to_device", "load", "clone",
             "model_state_dict", "get_key_patches", "model_state_dict_for_saving", "patch_hook_weight_to_device",
             "patch_cached_hook_weights", "unpatch_hooks", "model_patches_to"]
# overrides known to reject ComfyUI's parameters, as xfail (0.1.3's patch_weight_to_device lacked return_weight /
# force_cast, which ComfyUI passes when saving a model: fixed in M5)
KNOWN_BUGS = {}


def _resolve(module, dotted):
    obj = importlib.import_module(module)
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def _params(fn):
    return list(inspect.signature(fn).parameters.values())


@pytest.mark.parametrize("module,attr,kind,expected", REQUIRED, ids=[f"{m}.{a}" for m, a, _, _ in REQUIRED])
def test_required_comfy_api(_comfy, module, attr, kind, expected):
    try:
        obj = _resolve(module, attr)
    except (ImportError, AttributeError) as e:
        pytest.fail(f"{module}.{attr} is gone: {e}")
    if getattr(obj, "__name__", "") == "ggml_aware_cast_bias_weight":  # the pack's wrapper: check ComfyUI's own
        obj = importlib.import_module("gguf_pack.ops")._COMFY_CAST_BIAS_WEIGHT
    if kind == "positional":
        names = [p.name for p in _params(obj)][:len(expected)]
        assert names == expected, f"{module}.{attr} parameters {names}, the pack passes {expected} positionally"
    elif kind == "keywords":
        params = _params(obj)
        accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
        missing = [k for k in expected if k not in {p.name for p in params}]
        assert accepts_any or not missing, f"{module}.{attr} no longer accepts {missing}"


@pytest.mark.parametrize("module,attr", OPTIONAL, ids=[f"{m}.{a}" for m, a in OPTIONAL])
def test_optional_comfy_api(_comfy, module, attr):
    try:
        _resolve(module, attr)
    except (ImportError, AttributeError):
        pytest.skip(f"{module}.{attr} not in this ComfyUI (detected at runtime)")


def _accepts_all(ours, base):
    """Parameters of `base` that `ours` would reject."""
    op = _params(ours)
    names = {p.name for p in op}
    var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in op)
    rejected = []
    for p in _params(base):
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) or p.name in names:
            continue
        if not var_kw:
            rejected.append(p.name)
    return rejected


@pytest.mark.parametrize("method", OVERRIDES)
def test_patcher_overrides_accept_comfy_arguments(_comfy, method):
    import comfy.model_patcher
    nodes = importlib.import_module("gguf_pack.nodes")
    base = getattr(comfy.model_patcher.ModelPatcher, method, None)
    if base is None:
        pytest.skip(f"ModelPatcher.{method} not in this ComfyUI")
    rejected = _accepts_all(getattr(nodes.GGUFModelPatcher, method), base)
    if rejected and method in KNOWN_BUGS:  # only on ComfyUI versions whose method has the new parameters
        pytest.xfail(f"{KNOWN_BUGS[method]} (rejects {rejected})")
    assert not rejected, f"GGUFModelPatcher.{method} rejects ComfyUI's parameters {rejected}"


def test_file_slice_contract(_comfy):
    """The dynamic path marks GGUF tensors as ComfyUI's file slices (M7): it builds TensorFileSlice positionally and
    sets the storage attribute ComfyUI's reader looks for."""
    try:
        mm = importlib.import_module("comfy.memory_management")
        file_slice, reader = mm.TensorFileSlice, mm.read_tensor_file_slice_into
    except (ImportError, AttributeError):
        pytest.skip("ComfyUI before file slices (v0.18): GGUF tensors stay unmarked")
    assert file_slice._fields[:4] == ("file_ref", "lock", "offset", "size")
    assert "_comfy_tensor_file_slice" in inspect.getsource(reader)


def test_lora_reserve_contract(_comfy):
    """GGUF Backend Options' LoRA VRAM reserve (M11): an OUTER_SAMPLE wrapper finds the sampling patcher as
    executor.class_obj.model_patcher, and ComfyUI sizes the load (and the cond batches) by model.memory_required
    inside outer_sample."""
    samplers = importlib.import_module("comfy.samplers")
    ext = importlib.import_module("comfy.patcher_extension")
    helpers = importlib.import_module("comfy.sampler_helpers")
    assert "class_obj" in inspect.signature(ext.WrapperExecutor.__init__).parameters
    sample = inspect.getsource(samplers.CFGGuider.sample)
    assert "WrappersMP.OUTER_SAMPLE" in sample and "self.outer_sample" in sample
    assert "prepare_sampling(self.model_patcher" in inspect.getsource(samplers.CFGGuider.outer_sample)
    assert "memory_required" in inspect.getsource(helpers.estimate_memory)


def test_cast_wrapper_forwards_every_parameter(ops):
    # the module-level comfy.ops.cast_bias_weight wrapper must accept whatever ComfyUI's function takes
    rejected = _accepts_all(ops.ggml_aware_cast_bias_weight, ops._COMFY_CAST_BIAS_WEIGHT)
    assert not rejected, f"wrapper rejects {rejected}"
