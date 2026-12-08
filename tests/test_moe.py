# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
GGMLOps.MoEExperts (PLAN.md M10), with a ComfyUI checkout (CPU is enough):

    COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/test_moe.py

ComfyUI's GPT-OSS (Lens) and Ming-Image text encoders build their experts with ops.MoEExperts, which 0.1.3's GGMLOps
lacked. The GGUF op must give what ComfyUI's own op gives for the same weights: tiny GPT-OSS and Ming-Image expert
blocks built with ComfyUI's mixed-precision ops (the weights dequantized) and with GGMLOps (the weights quantized),
the same routing, bit for bit. Also: llama.cpp's GPT-OSS split of the gate_up bank (weight_odd), patches on a bank,
the VRAM-estimate state dict.
"""
import importlib

import gguf
import numpy as np
import pytest
import torch

Q = gguf.GGMLQuantizationType
E, H, I = 4, 64, 32  # experts, hidden, intermediate (multiples of the 32-element Q8_0 / Q4_0 blocks)


@pytest.fixture
def ops(_comfy):
    return importlib.import_module("gguf_pack.ops")


@pytest.fixture
def dq(_comfy):
    return importlib.import_module("gguf_pack.dequant")


def _bank(ops, dq, shape, qtype, seed):
    """A quantized [E, out, in] bank as the loader gives it, and its dequantized float32 values."""
    x = (np.random.default_rng(seed).standard_normal(shape) * 0.1).astype(np.float32)
    raw = torch.from_numpy(np.ascontiguousarray(gguf.quants.quantize(x, qtype)))
    q = ops.GGMLTensor(raw, tensor_type=qtype, tensor_shape=torch.Size(shape))
    return q, torch.Tensor(dq.dequantize_tensor(q, torch.float32))


def _routing(seed, tokens=11, top_k=2):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, H, generator=g)
    idx = torch.stack([torch.randperm(E, generator=g)[:top_k] for _ in range(tokens)])
    w = torch.softmax(torch.randn(tokens, top_k, generator=g), dim=-1)
    return x, idx, w


def _bits(a, b):
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


def test_gpt_oss_experts_match_comfy(_comfy, ops, dq):
    go = pytest.importorskip("comfy.text_encoders.gpt_oss", reason="ComfyUI without GPT-OSS (Lens)")
    cfg = go.GptOss20BConfig(hidden_size=H, intermediate_size=I, num_local_experts=E, num_hidden_layers=1)
    ref = go.GptOssExperts(cfg, dtype=torch.float32, ops=importlib.import_module("comfy.ops").mixed_precision_ops({}, torch.float32))
    ours = go.GptOssExperts(cfg, dtype=torch.float32, ops=ops.GGMLOps)
    gu, gu_f = _bank(ops, dq, (E, 2 * I, H), Q.Q8_0, 1)
    down, down_f = _bank(ops, dq, (E, H, I), Q.Q4_0, 2)
    g = torch.Generator().manual_seed(3)
    gu_b, down_b = torch.randn(E, 2 * I, generator=g) * 0.1, torch.randn(E, H, generator=g) * 0.1
    ref.load_state_dict({"gate_up_proj.weight": gu_f, "gate_up_proj.bias": gu_b, "down_proj.weight": down_f, "down_proj.bias": down_b})
    ours.load_state_dict({"gate_up_proj.weight": gu, "gate_up_proj.bias": gu_b, "down_proj.weight": down, "down_proj.bias": down_b})
    x, idx, w = _routing(4)
    with torch.no_grad():
        assert _bits(ours(x, idx, w), ref(x, idx, w))
    assert torch.equal(ours.gate_up_proj.expert_weight(2), gu_f[2])


def test_ming_experts_match_comfy(_comfy, ops, dq):
    mi = pytest.importorskip("comfy.text_encoders.ming_image", reason="ComfyUI without Ming-Image")
    cfg = mi.BailingMoeV2Config(hidden_size=H, moe_intermediate_size=I, num_experts=E, num_experts_per_tok=2, num_hidden_layers=1)
    ref = mi.BailingExperts(cfg, dtype=torch.float32, ops=importlib.import_module("comfy.ops").mixed_precision_ops({}, torch.float32))
    ours = mi.BailingExperts(cfg, dtype=torch.float32, ops=ops.GGMLOps)
    gu, gu_f = _bank(ops, dq, (E, 2 * I, H), Q.Q4_0, 5)
    down, down_f = _bank(ops, dq, (E, H, I), Q.Q8_0, 6)
    ref.load_state_dict({"gate_up_proj.weight": gu_f, "down_proj.weight": down_f})
    ours.load_state_dict({"gate_up_proj.weight": gu, "down_proj.weight": down})
    x, idx, w = _routing(7)
    with torch.no_grad():
        assert _bits(ours(x, idx, w), ref(x, idx, w))


def test_split_bank_rows_interleave(_comfy, ops, dq):
    """weight + weight_odd (llama.cpp's ffn_gate_exps / ffn_up_exps) act as one bank whose rows alternate."""
    gate, gate_f = _bank(ops, dq, (E, I, H), Q.Q8_0, 8)
    up, up_f = _bank(ops, dq, (E, I, H), Q.Q8_0, 9)
    joined = torch.stack((gate_f, up_f), dim=2).reshape(E, 2 * I, H)  # row 2j gate j, row 2j + 1 up j
    split, whole = ops.GGMLOps.MoEExperts(E, H, 2 * I, bias=False), ops.GGMLOps.MoEExperts(E, H, 2 * I, bias=False)
    split.load_state_dict({"weight": gate, "weight_odd": up})
    whole.load_state_dict({"weight": joined})
    x = torch.randn(5, H, generator=torch.Generator().manual_seed(10))
    with torch.no_grad(), split.bank_resident(x) as a, whole.bank_resident(x) as b:
        for i in range(E):
            assert _bits(a.expert_linear(x, i), b.expert_linear(x, i))
    assert torch.equal(split.expert_weight(1), joined[1])
    sd = split.state_dict()
    assert set(sd) == {"weight", "weight_odd"} and all(t.device.type == "meta" for t in sd.values())
    split.largest_layer = True
    assert tuple(split.state_dict()["temp.weight"].shape) == (2 * I, H)  # one expert's dequantization, not the bank's


def test_patched_bank(_comfy, ops, dq):
    """A patch on the bank (here a diff patch, as a LoRA on the experts would be) is applied to the dequantized bank,
    through the GGUF patcher like on any quantized weight."""
    import comfy.lora
    nodes = importlib.import_module("gguf_pack.nodes")
    bank, bank_f = _bank(ops, dq, (E, I, H), Q.Q8_0, 11)
    net = torch.nn.Sequential()
    net.add_module("experts", ops.GGMLOps.MoEExperts(E, H, I, bias=False))
    net.experts.load_state_dict({"weight": bank})
    diff = torch.randn(E, I, H, generator=torch.Generator().manual_seed(12)) * 0.01
    p = nodes.GGUFModelPatcher(net, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    p.add_patches(comfy.lora.load_lora({"experts.diff": diff}, {"experts": "experts.weight"}, log_missing=False), 1.0)
    p.patch_model(device_to=torch.device("cpu"))
    x = torch.randn(3, H, generator=torch.Generator().manual_seed(13))
    try:
        with torch.no_grad():
            out = net.experts.expert_linear(x, 2)
    finally:
        p.unpatch_model(device_to=torch.device("cpu"))
    assert torch.allclose(out, x @ (bank_f[2] + diff[2]).T, atol=1e-5)
    assert not torch.allclose(out, x @ bank_f[2].T, atol=1e-5)


def test_bare_tensor_cleanup(_comfy, ops, dq):
    """The loaders' clean-up of tensors outside a layer's own parameters (ops.dequantize_bare_tensors): a MoE layer's
    second bank is its own (ggml_params) and stays quantized; a quantized bare parameter is dequantized, as in 0.1.3;
    with plain_unquantized (text encoders) an assigned F32 GGMLTensor becomes a plain tensor, which would otherwise hand
    its class to everything computed from it (GPT-OSS's attention sinks)."""
    gate, _ = _bank(ops, dq, (E, I, H), Q.Q8_0, 20)
    up, _ = _bank(ops, dq, (E, I, H), Q.Q8_0, 21)
    root = torch.nn.Module()
    root.experts = ops.GGMLOps.MoEExperts(E, H, 2 * I, bias=False)
    root.experts.load_state_dict({"weight": gate, "weight_odd": up})
    root.stray = torch.nn.Parameter(_bank(ops, dq, (8, 32), Q.Q8_0, 22)[0], requires_grad=False)
    values = torch.randn(4)
    root.sinks = torch.nn.Parameter(ops.GGMLTensor(values.clone(), tensor_type=Q.F32, tensor_shape=torch.Size((4,))), requires_grad=False)
    assert ops.dequantize_bare_tensors(root, torch.float16) == 1
    assert dq.is_quantized(root.experts.weight_odd) and root.stray.dtype == torch.float16
    assert isinstance(root.sinks, ops.GGMLTensor)  # without plain_unquantized: as 0.1.3
    ops.dequantize_bare_tensors(root, torch.float16, plain_unquantized=True)
    assert not isinstance(root.sinks, ops.GGMLTensor) and torch.equal(root.sinks.data, values)
    assert dq.is_quantized(root.experts.weight_odd)
