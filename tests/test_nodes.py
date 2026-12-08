# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Loader node tests that need a ComfyUI checkout (CPU is fine, no model files):

    COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/test_nodes.py
"""
import importlib
import inspect

import gguf
import pytest
import torch

from test_ops import make_q

@pytest.fixture
def nodes(_comfy):
    return importlib.import_module("gguf_pack.nodes")

class _Stop(Exception):
    """Raised by a stub to end a loader call once the values under test have been seen."""

def _inputs(node_cls):
    spec = node_cls.INPUT_TYPES()
    return spec["required"], spec.get("optional", {})

def test_node_inputs_match_function_parameters(nodes):
    # ComfyUI calls FUNCTION with every input as a keyword: each input needs a parameter, and every
    # parameter without a default needs a required input
    extra = importlib.import_module("gguf_pack.nodes_extra")
    for name, cls in {**nodes.NODE_CLASS_MAPPINGS, **extra.NODE_CLASS_MAPPINGS}.items():
        required, optional = _inputs(cls)
        params = inspect.signature(getattr(cls, cls.FUNCTION)).parameters
        for key in (*required, *optional):
            assert key in params, (name, key)
        for key, p in params.items():
            if key != "self" and p.default is inspect.Parameter.empty:
                assert key in required, (name, key)
        for key in optional:
            assert params[key].default is not inspect.Parameter.empty, (name, key)

def test_new_loader_options_are_optional(nodes):
    required, optional = _inputs(nodes.UnetLoaderGGUFAdvanced)
    assert list(required) == ["unet_name", "dequant_dtype", "patch_dtype", "patch_on_device"]
    assert list(optional) == ["compile_dequant", "mmap_policy", "model_dtype", "dynamic_vram"]
    assert optional["mmap_policy"][0] == list(nodes.MMAP_POLICIES)
    assert optional["dynamic_vram"][1]["default"] == "off"
    _, plain_optional = _inputs(nodes.UnetLoaderGGUF)
    assert plain_optional == {}
    for cls in (nodes.CLIPLoaderGGUF, nodes.DualCLIPLoaderGGUF, nodes.TripleCLIPLoaderGGUF, nodes.QuadrupleCLIPLoaderGGUF):
        required, optional = _inputs(cls)
        assert "device" not in required and optional["device"][0] == ["default", "cpu"], cls.__name__
    # saved workflows pass the old positional order
    params = list(inspect.signature(nodes.UnetLoaderGGUF.load_unet).parameters)
    assert params[:5] == ["self", "unet_name", "dequant_dtype", "patch_dtype", "patch_on_device"]

def test_dtype_option(nodes):
    assert nodes._dtype_option(None) is None
    assert nodes._dtype_option("default") is None
    assert nodes._dtype_option("target") == "target"
    assert nodes._dtype_option("bfloat16") is torch.bfloat16
    assert nodes._dtype_option("float32") is torch.float32

def _stub_regular_load(nodes, monkeypatch):
    seen = {}
    monkeypatch.setattr(nodes, "_read_unet", lambda name: (f"/models/{name}", {}, {}))
    def load(sd, extra, path, model_options):
        seen["options"] = model_options
        raise _Stop
    monkeypatch.setattr(nodes, "_load_diffusion_model", load)
    return seen

def test_regular_load_options(nodes, monkeypatch):
    seen = _stub_regular_load(nodes, monkeypatch)
    loader = nodes.UnetLoaderGGUF()
    with pytest.raises(_Stop):
        loader.load_unet("m.gguf", "float16", "target", False, model_dtype="bfloat16")
    ops = seen["options"]["custom_operations"]
    assert ops.Linear.dequant_dtype is torch.float16 and ops.Linear.patch_dtype == "target"
    assert seen["options"]["dtype"] is torch.bfloat16
    with pytest.raises(_Stop):
        loader.load_unet("m.gguf")
    ops = seen["options"]["custom_operations"]
    assert ops.Linear.dequant_dtype is None and ops.Linear.patch_dtype is None
    assert "dtype" not in seen["options"]  # ComfyUI picks it

def test_dynamic_falls_back_to_regular(nodes, monkeypatch):
    seen = _stub_regular_load(nodes, monkeypatch)
    monkeypatch.setattr(nodes.dynamic, "available", lambda: False)
    with pytest.raises(_Stop):
        nodes.UnetLoaderGGUF().load_unet("m.gguf", dynamic_vram="on")
    assert "custom_operations" in seen["options"]

def test_dynamic_load_dtype(nodes, monkeypatch):
    if nodes.dynamic.QuantizedTensor is None:
        pytest.skip("comfy_kitchen not installed")
    seen = _stub_regular_load(nodes, monkeypatch)
    monkeypatch.setattr(nodes.dynamic, "available", lambda: True)
    monkeypatch.setattr(nodes.dynamic, "regular_path_unet_dtype", lambda sd, metadata: torch.float16)
    loader = nodes.UnetLoaderGGUF()
    with pytest.raises(_Stop):
        loader.load_unet("m.gguf", dynamic_vram="on")
    assert seen["options"] == {"dtype": torch.float16}  # the dtype the regular path would get
    with pytest.raises(_Stop):
        loader.load_unet("m.gguf", model_dtype="bfloat16", dynamic_vram="on")
    assert seen["options"] == {"dtype": torch.bfloat16}

def test_load_unet_regular_argument_order(nodes, monkeypatch):
    # cached_patcher_init rebuilds the dynamic model on the regular path with the same options
    calls = []
    monkeypatch.setattr(nodes.UnetLoaderGGUF, "load_unet", lambda self, *a, **kw: calls.append((a, kw)) or ("model",))
    assert nodes.load_unet_regular("m.gguf", "float16", "target", True, "keep mmap", "bfloat16") == "model"
    args, kwargs = calls[0]
    names = ["unet_name", "dequant_dtype", "patch_dtype", "patch_on_device", "compile_dequant", "mmap_policy", "model_dtype"]
    assert dict(zip(names, args)) == {"unet_name": "m.gguf", "dequant_dtype": "float16", "patch_dtype": "target",
                                      "patch_on_device": True, "compile_dequant": None, "mmap_policy": "keep mmap",
                                      "model_dtype": "bfloat16"}
    assert kwargs == {"dynamic_vram": "off"}

def test_clip_device_option(nodes, monkeypatch):
    import comfy.sd
    seen = {}
    def load(clip_type, state_dicts, model_options, embedding_directory):
        seen.update(model_options)
        raise _Stop
    monkeypatch.setattr(comfy.sd, "load_text_encoder_state_dicts", load)
    loader = nodes.CLIPLoaderGGUF()
    with pytest.raises(_Stop):
        loader.load_patcher(["/te.gguf"], comfy.sd.CLIPType.STABLE_DIFFUSION, [{}], device="cpu")
    assert seen["load_device"] == seen["offload_device"] == torch.device("cpu")
    seen.clear()
    with pytest.raises(_Stop):
        loader.load_patcher(["/te.gguf"], comfy.sd.CLIPType.STABLE_DIFFUSION, [{}])
    assert "load_device" not in seen and "offload_device" not in seen

def test_lora_patch_uses_fp32_math(nodes):
    # dynamic_vram: the LoRA on a dequantized bf16 weight is computed in fp32 like the regular path,
    # not in bf16 as ComfyUI's LowVramPatch does
    import comfy.model_patcher
    from comfy.weight_adapter.lora import LoRAAdapter
    g = torch.Generator().manual_seed(0)
    up, down = torch.randn(64, 8, generator=g), torch.randn(8, 128, generator=g)
    patches = {"w": [(0.7, LoRAAdapter(set(), (up, down, 8.0, None, None, None)), 1.0, None, None)]}
    weight = torch.randn(64, 128, generator=g).to(torch.bfloat16)
    lowvram = comfy.model_patcher.LowVramPatch("w", patches)
    ours = nodes.GGUFLoraPatch(lowvram)(weight.clone())
    fp32 = comfy.lora.calculate_weight(patches["w"], weight.clone(), "w", intermediate_dtype=torch.float32)
    bf16 = lowvram(weight.clone())
    assert ours.dtype == torch.bfloat16 and torch.equal(ours, fp32)
    assert not torch.equal(ours, bf16)  # the difference this patch exists for
    lowvram.prepared_patches = list(patches["w"])  # what LowVramPatch.prepare() leaves after a prefetch
    assert torch.equal(nodes.GGUFLoraPatch(lowvram)(weight.clone()), fp32)  # prepared_patches path

def test_cast_returns_plain_tensors_for_unquantized_ggml(nodes, ops):
    # an F32 GGUF weight in a GGML layer reaches ComfyUI's own cast; what comes back must be a plain tensor
    # (comfy_kitchen's fused ops under torch.compile reject the GGMLTensor subclass)
    import comfy.ops
    lin = ops.GGMLOps.Linear(8, 4, bias=True)
    w, b = torch.randn(4, 8), torch.randn(4)
    lin.load_state_dict({"weight": ops.GGMLTensor(w, tensor_type=gguf.GGMLQuantizationType.F32, tensor_shape=w.shape),
                         "bias": ops.GGMLTensor(b, tensor_type=gguf.GGMLQuantizationType.F32, tensor_shape=b.shape)}, strict=False)
    assert not lin.is_ggml_quantized()
    out = comfy.ops.cast_bias_weight(lin, torch.randn(1, 8))
    assert len(out) == 2 and all(type(t) is torch.Tensor for t in out)
    assert torch.equal(out[0], w) and torch.equal(out[1], b)
    out = comfy.ops.cast_bias_weight(lin, torch.randn(1, 8), offloadable=True)
    assert type(out[0]) is torch.Tensor and type(out[1]) is torch.Tensor and len(out) == 3

def test_dequantize_bare_quantized(nodes, ops, dq):
    dynamic = nodes.dynamic
    if dynamic.QuantizedTensor is None:
        pytest.skip("comfy_kitchen not installed")
    raw = make_q(torch.randn(4, 64), gguf.GGMLQuantizationType.Q8_0, ops)
    layer = ops.GGMLOps.Linear(64, 4, bias=False)
    root = torch.nn.Module()
    root.layer = layer
    root.layer.weight = torch.nn.Parameter(dynamic.to_quantized(raw), requires_grad=False)
    root.queries = torch.nn.Parameter(dynamic.to_quantized(raw), requires_grad=False)
    root.register_buffer("table", dynamic.to_quantized(raw))
    assert dynamic.dequantize_bare_quantized(root, torch.bfloat16) == 2
    expect = dq.dequantize_tensor(raw, dtype=torch.bfloat16)
    assert isinstance(root.queries, torch.nn.Parameter) and torch.equal(root.queries.data, expect)
    assert type(root.table) is torch.Tensor and torch.equal(root.table, expect)
    assert isinstance(root.layer.weight, dynamic.QuantizedTensor)  # a layer's own weight stays for ComfyUI to page

def test_native_dtype_is_cached(nodes):
    nd = nodes.dynamic.native_dtype
    Q = gguf.GGMLQuantizationType
    assert nd(Q.Q4_K) is nd(Q.Q4_K)
    assert nd.cache_info().hits >= 1
    assert isinstance(nd(Q.Q8_0), torch.dtype)

def test_annotate_file_path_is_harmless(nodes):
    memory = importlib.import_module("gguf_pack.memory")
    sd = {"w": torch.zeros(2)}
    memory.annotate_file_path(sd, "/models/m.gguf")  # no-op on ComfyUI without comfy.storage
    assert list(sd) == ["w"] and torch.equal(sd["w"], torch.zeros(2))
    memory.annotate_file_path(sd, None)
    assert list(sd) == ["w"]

def test_dequant_reserve_per_type(nodes, ops, dq):
    memory = importlib.import_module("gguf_pack.memory")
    q8 = make_q(torch.randn(16, 256), gguf.GGMLQuantizationType.Q8_0, ops)
    assert memory.dequant_reserve_bytes([q8]) == 16 * 256 * memory.DEQUANT_PEAK_BYTES["Q8_0"]
    cr = ops.GGMLTensor(torch.zeros(16, 256, dtype=torch.int8), tensor_type=dq.INT8_CONVROT, tensor_shape=torch.Size((16, 256)))
    # ConvRot decodes in row chunks: the output plus three fp32 chunks, whatever the weight's size
    assert memory.dequant_reserve_bytes([cr]) == 16 * 256 * 2 + 3 * dq.CONVROT_CHUNK * 4
    f32 = ops.GGMLTensor(torch.zeros(16, 256), tensor_type=gguf.GGMLQuantizationType.F32, tensor_shape=torch.Size((16, 256)))
    assert memory.dequant_reserve_bytes([f32, None]) == 0 and memory.dequant_reserve_bytes([]) == 0
    assert memory.dequant_reserve_bytes([q8, cr]) == max(memory.dequant_reserve_bytes([q8]), memory.dequant_reserve_bytes([cr]))
