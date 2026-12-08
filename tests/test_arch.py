# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
The architecture registry and the text encoders M10 added (PLAN.md M10), with a ComfyUI checkout (CPU is enough):

    COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/test_arch.py

- The registry (gguf_next/arch/) gives the loader 0.1.3's architecture lists; tools/convert.py still runs as a script.
- GPT-OSS in llama.cpp's layout becomes the state dict of ComfyUI's Lens text encoder: ComfyUI's own GptOssModel takes
  it with no missing or unexpected keys and runs; the split gate/up bank and biases go back together; the tokenizer is
  rebuilt from the file's vocab, merges and control tokens.
- Gemma 4's vision tower (llama.cpp's gemma4v mmproj) gets exactly the names of ComfyUI's Gemma 4 E2B vision tower;
  the patch embedding goes back to its linear layout bit for bit; the audio tower is left out.
- An mmproj found only by being alone in its folder must also fit the encoder's width.
"""
import importlib
import json
import os
import subprocess
import sys

import gguf
import numpy as np
import pytest
import torch

Q = gguf.GGMLQuantizationType
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def loader(_comfy):
    return importlib.import_module("gguf_pack.loader")


def test_registry_keeps_0_1_3_lists(loader):
    llama_like = {"llama", "mistral", "mistral3", "qwen2", "qwen2vl", "qwen25vl", "qwen3", "qwen3vl", "gemma2", "gemma3"}
    assert loader.LLAMA_LIKE_ARCHS == llama_like
    assert loader.TXT_ARCH_LIST == {"t5", "t5encoder"} | llama_like | {"gemma4", "qwen35", "qwen3next", "gpt-oss", "t5gemma"}
    assert loader.PERMUTED_QK_ARCHS == {"llama", "mistral", "mistral3"}
    qwen2 = {"qwen2vl_merger", "qwen2.5vl_merger"}
    assert loader.MMPROJ_PROJECTORS == {"qwen2vl": qwen2, "qwen25vl": qwen2, "qwen3vl": {"qwen3vl_merger"},
                                        "qwen35": {"qwen3vl_merger"}, "gemma4": {"gemma4v"}}  # gemma4: M10
    assert loader.OPTIONAL_MMPROJ_ARCHS == {"qwen3vl", "qwen35", "gemma4"}
    assert "flux" in loader.IMG_ARCH_LIST and "comfy_dit" in loader.IMG_ARCH_LIST
    assert loader.detect_arch is importlib.import_module("gguf_pack.tools.convert").detect_arch


def test_convert_runs_as_a_script():
    res = subprocess.run([sys.executable, os.path.join(REPO, "tools", "convert.py"), "--help"], capture_output=True, text=True,
                         timeout=120, cwd=os.path.dirname(REPO))
    assert res.returncode == 0 and "--arch" in res.stdout, res.stderr[-2000:]


# --------------------------------------------------------------------------------------------- GPT-OSS
E, H, I, HEADS, KV, HD, V = 4, 64, 32, 4, 2, 16, 96


def _gpt_oss_gguf(path):
    """A tiny GPT-OSS in llama.cpp's layout (names, split gate/up experts, sinks, tokenizer metadata)."""
    rng = np.random.default_rng(0)
    t = lambda *s: (rng.standard_normal(s) * 0.1).astype(np.float32)  # noqa: E731
    w = gguf.GGUFWriter(str(path), "gpt-oss")
    for k, v in (("gpt-oss.block_count", 1), ("gpt-oss.embedding_length", H), ("gpt-oss.attention.head_count", HEADS),
                 ("gpt-oss.attention.head_count_kv", KV), ("gpt-oss.expert_count", E)):
        w.add_uint32(k, v)
    base = [chr(c) for c in range(ord("a"), ord("z") + 1)] + ["Ġ", "Ġa", "ab"]
    tokens = base + [f"x{i}" for i in range(V - len(base) - 3)] + ["<|start|>", "<|end|>", "[PAD95]"]
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("gpt-4o")
    w.add_token_list(tokens)
    w.add_token_types([1] * (V - 3) + [3, 3, 5])
    w.add_token_merges(["Ġ a", "a b"])
    q = lambda a: gguf.quants.quantize(a, Q.Q8_0)  # noqa: E731
    arrays = {
        "token_embd.weight": (t(V, H), None), "output_norm.weight": (t(H), None), "output.weight": (t(V, H), None),
        "blk.0.attn_norm.weight": (t(H), None), "blk.0.post_attention_norm.weight": (t(H), None),
        "blk.0.attn_q.weight": (t(HEADS * HD, H), Q.Q8_0), "blk.0.attn_q.bias": (t(HEADS * HD), None),
        "blk.0.attn_k.weight": (t(KV * HD, H), Q.Q8_0), "blk.0.attn_k.bias": (t(KV * HD), None),
        "blk.0.attn_v.weight": (t(KV * HD, H), Q.Q8_0), "blk.0.attn_v.bias": (t(KV * HD), None),
        "blk.0.attn_output.weight": (t(H, HEADS * HD), Q.Q8_0), "blk.0.attn_output.bias": (t(H), None),
        "blk.0.attn_sinks.weight": (t(HEADS), None),
        "blk.0.ffn_gate_inp.weight": (t(E, H), None), "blk.0.ffn_gate_inp.bias": (t(E), None),
        "blk.0.ffn_gate_exps.weight": (t(E, I, H), Q.Q8_0), "blk.0.ffn_gate_exps.bias": (t(E, I), None),
        "blk.0.ffn_up_exps.weight": (t(E, I, H), Q.Q8_0), "blk.0.ffn_up_exps.bias": (t(E, I), None),
        "blk.0.ffn_down_exps.weight": (t(E, H, I), Q.Q8_0), "blk.0.ffn_down_exps.bias": (t(E, H), None),
    }
    for name, (a, qt) in arrays.items():
        if qt is None:
            w.add_tensor(name, a)
        else:
            w.add_tensor(name, q(a), raw_dtype=qt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path), {k: a for k, (a, _) in arrays.items()}, tokens


def test_gpt_oss_from_llama_cpp(loader, tmp_path):
    go = pytest.importorskip("comfy.text_encoders.gpt_oss", reason="ComfyUI without GPT-OSS (Lens)")
    ops = importlib.import_module("gguf_pack.ops")
    dq = importlib.import_module("gguf_pack.dequant")
    path, arrays, tokens = _gpt_oss_gguf(tmp_path / "gpt-oss-tiny.gguf")
    sd = loader.gguf_clip_loader(path)
    assert "output.weight" not in sd and "lm_head.weight" not in sd  # Lens reads hidden states: no output head
    p = "layers.0.mlp.experts.gate_up_proj."
    gate, up = arrays["blk.0.ffn_gate_exps.bias"], arrays["blk.0.ffn_up_exps.bias"]
    assert torch.equal(sd[p + "bias"][:, 0::2], torch.from_numpy(gate)) and torch.equal(sd[p + "bias"][:, 1::2], torch.from_numpy(up))
    assert sd[p + "weight"].tensor_type == Q.Q8_0 and tuple(sd[p + "weight_odd"].tensor_shape) == (E, I, H)

    cfg = go.GptOss20BConfig(vocab_size=V, hidden_size=H, intermediate_size=I, num_hidden_layers=1, num_attention_heads=HEADS,
                             num_key_value_heads=KV, head_dim=HD, num_local_experts=E, num_experts_per_tok=2)
    model = go.GptOssModel(cfg, dtype=torch.float32, ops=ops.GGMLOps)
    with ops.dequant_on_copy():
        missing, unexpected = model.load_state_dict({k: v for k, v in sd.items() if k != "tokenizer_json"}, strict=False)
    assert missing == [] and unexpected == []
    bank = model.layers[0].mlp.experts.gate_up_proj  # rows alternate gate / up, as ComfyUI's interleaved bank
    deq = lambda name: torch.Tensor(dq.dequantize_tensor(sd[f"layers.0.mlp.experts.gate_up_proj.{name}"], torch.float32))  # noqa: E731
    assert torch.equal(bank.expert_weight(1)[0::2], deq("weight")[1]) and torch.equal(bank.expert_weight(1)[1::2], deq("weight_odd")[1])
    with torch.inference_mode():
        out = model(torch.tensor([[1, 5, 9, 26, 2]]))

    def tensors(x):
        if torch.is_tensor(x):
            yield x
        elif isinstance(x, dict):
            for v in x.values():
                yield from tensors(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                yield from tensors(v)
    found = list(tensors(out))
    assert found and all(torch.isfinite(t.float()).all() for t in found)
    assert all(type(t) is torch.Tensor for t in found)  # no GGMLTensor in the output

    tok = json.loads(bytes(sd["tokenizer_json"].numpy()))
    assert tok["model"]["vocab"] == {t: i for i, t in enumerate(tokens[:V - 3])}
    assert tok["model"]["merges"] == [["Ġ", "a"], ["a", "b"]]
    assert [(a["id"], a["content"]) for a in tok["added_tokens"]] == [(V - 3, "<|start|>"), (V - 2, "<|end|>")]
    assert tok["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] == loader.O200K_PATTERN
    from tokenizers import Tokenizer
    assert Tokenizer.from_str(json.dumps(tok)).encode("ab a").tokens == ["ab", "Ġa"]


# --------------------------------------------------------------------------------------------- Gemma 4 vision
def _gemma4_mmproj_names(layers=16):
    names = ["v.patch_embd.weight", "v.position_embd.weight", "mm.input_projection.weight", "a.blk.0.attn_q.weight",
             "mm.a.input_projection.weight"]
    for n in range(layers):
        for lin in ("attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down"):
            names += [f"v.blk.{n}.{lin}.{s}" for s in ("weight", "input_max", "input_min", "output_max", "output_min")]
        names += [f"v.blk.{n}.{x}.weight" for x in ("attn_q_norm", "attn_k_norm", "ln1", "ln2", "attn_post_norm", "ffn_post_norm")]
    return names


def test_gemma4_vision_tower_names(loader):
    import comfy.ops
    g4 = pytest.importorskip("comfy.text_encoders.gemma4", reason="ComfyUI without Gemma 4")
    n, p = 8, 2
    linear = torch.randn(n, p * p * 3)
    conv = linear.reshape(n, p, p, 3).permute(0, 3, 1, 2).contiguous()  # llama.cpp's Gemma4VisionAudioModel
    vsd = {k: torch.randn(1 if k.endswith(("_max", "_min")) else 2) for k in _gemma4_mmproj_names()}
    vsd["v.patch_embd.weight"] = conv
    out = loader.gemma4_mmproj_sd(vsd)
    with torch.device("meta"):
        model = g4.Gemma4_E2B({}, torch.bfloat16, "meta", comfy.ops.manual_cast)
    expected = {k for k in model.state_dict() if k.startswith(("vision_model.", "multi_modal_projector."))}
    assert set(out) == expected  # every name of ComfyUI's tower, and no audio tensors
    assert torch.equal(out["vision_model.patch_embedder.input_proj.weight"], linear)
    assert out["vision_model.encoder.layers.3.self_attn.q_proj.input_max"].shape == ()
    assert "vision_model.encoder.layers.3.self_attn.q_proj.linear.weight" in out  # a ClippedLinear's weight


def test_lone_mmproj_must_fit_the_encoder(loader, tmp_path):
    w = gguf.GGUFWriter(str(tmp_path / "other-model-mmproj-f16.gguf"), "clip")
    w.add_string("clip.projector_type", "qwen3vl_merger")
    w.add_uint32("clip.vision.projection_dim", 64)
    w.add_tensor("mm.0.weight", np.zeros((4, 4), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    te = str(tmp_path / "Some-Encoder-Q4_K_M.gguf")
    assert loader.find_mmproj(te, {"qwen3vl_merger"}, expected_dim=64)[0] is not None
    assert loader.find_mmproj(te, {"qwen3vl_merger"})[0] is not None  # width unknown: as 0.1.3
    assert loader.find_mmproj(te, {"qwen3vl_merger"}, expected_dim=1024)[0] is None  # another model size
    assert loader.find_mmproj(te, {"gemma4v"}, expected_dim=64)[0] is None  # another projector
