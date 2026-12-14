# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Loader tests on tiny synthetic GGUF files (need a ComfyUI checkout, CPU is fine):

    COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/test_loader.py
"""
import importlib
import os

import numpy as np
import pytest
import torch
import gguf

Q = gguf.GGMLQuantizationType


@pytest.fixture(scope="module")
def loader(_comfy):
    return importlib.import_module("gguf_pack.loader")


@pytest.fixture(scope="module")
def convert(_comfy):
    return importlib.import_module("gguf_pack.tools.convert")


def write_gguf(path, arch, tensors, kv=None, quant=None):
    """tensors: {name: np.float32 array}; quant: {name: qtype} for quantized ones."""
    w = gguf.GGUFWriter(str(path), arch)
    for k, v in (kv or {}).items():
        if isinstance(v, str):
            w.add_string(k, v)
        elif isinstance(v, int):
            w.add_uint32(k, v)
        else:
            w.add_float32(k, v)
    for name, arr in tensors.items():
        qt = (quant or {}).get(name)
        if qt is None:
            w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32) if arr.dtype.kind == "f" else arr)
        else:
            w.add_tensor(name, gguf.quants.quantize(arr.astype(np.float32), qt), raw_dtype=qt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


def lcpp_permute(w, n_head):
    # LlamaModel.permute from llama.cpp convert_hf_to_gguf.py
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def deq(t, dq):
    # "target": compute in fp32 like the gguf-py reference (None would use fp16 scale math, as upstream)
    return dq.dequantize_tensor(t, dtype=torch.float32, dequant_dtype="target") if dq.is_quantized(t) else t.float()


def tiny_llama(rng, n_head, n_kv, hidden=64):
    head_dim = hidden // n_head
    return {
        "q": rng.standard_normal((hidden, hidden)).astype(np.float32),
        "k": rng.standard_normal((n_kv * head_dim, hidden)).astype(np.float32),
        "v": rng.standard_normal((n_kv * head_dim, hidden)).astype(np.float32),
        "emb": rng.standard_normal((100, hidden)).astype(np.float32),
        "norm": rng.standard_normal(hidden).astype(np.float32),
    }


@pytest.mark.parametrize("arch,permuted", [("llama", True), ("mistral3", True), ("qwen2", False), ("qwen3", False)])
def test_llama_like_keys_and_qk_permute(loader, dq, tmp_path, arch, permuted):
    rng = np.random.default_rng(0)
    n_head, n_kv = 4, 2  # not ComfyUI's default (32, 8): the counts must come from the metadata
    m = tiny_llama(rng, n_head, n_kv)
    q = lcpp_permute(m["q"], n_head) if permuted else m["q"]
    k = lcpp_permute(m["k"], n_kv) if permuted else m["k"]
    path = write_gguf(tmp_path / f"{arch}.gguf", arch, {
        "token_embd.weight": m["emb"],
        "blk.0.attn_q.weight": q,
        "blk.0.attn_k.weight": k,
        "blk.0.attn_v.weight": m["v"],
        "blk.0.attn_norm.weight": m["norm"],
        "output_norm.weight": m["norm"],
    }, kv={f"{arch}.attention.head_count": n_head, f"{arch}.attention.head_count_kv": n_kv},
       quant={"blk.0.attn_q.weight": Q.Q8_0, "blk.0.attn_k.weight": Q.Q8_0})
    sd = loader.gguf_clip_loader(path)
    for key in ("model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight",
                "model.layers.0.self_attn.v_proj.weight", "model.layers.0.input_layernorm.weight", "model.norm.weight"):
        assert key in sd, (arch, key, sorted(sd))
    # rows are independent Q8_0 blocks, so un-permuting the quantized rows is exact
    for name, orig in (("q_proj", m["q"]), ("k_proj", m["k"])):
        got = deq(sd[f"model.layers.0.self_attn.{name}.weight"], dq).numpy()
        ref = gguf.quants.dequantize(gguf.quants.quantize(orig, Q.Q8_0), Q.Q8_0)
        np.testing.assert_array_equal(got, ref, err_msg=f"{arch} {name}")
    np.testing.assert_array_equal(deq(sd["model.layers.0.self_attn.v_proj.weight"], dq).numpy(), m["v"])


def test_gemma2_norms_and_keys(loader, dq, tmp_path):
    rng = np.random.default_rng(1)
    norm = rng.standard_normal(64).astype(np.float32)
    path = write_gguf(tmp_path / "gemma2.gguf", "gemma2", {
        "token_embd.weight": rng.standard_normal((100, 64)).astype(np.float32),
        "blk.0.attn_norm.weight": norm + 1.0,         # llama.cpp stores Gemma norms as w + 1
        "blk.0.post_attention_norm.weight": norm + 1.0,
        "blk.0.ffn_norm.weight": norm + 1.0,
        "blk.0.post_ffw_norm.weight": norm + 1.0,
        "output_norm.weight": norm + 1.0,
        "blk.0.attn_q.weight": rng.standard_normal((64, 64)).astype(np.float32),
    })
    sd = loader.gguf_clip_loader(path)
    for key in ("model.layers.0.input_layernorm.weight", "model.layers.0.post_attention_layernorm.weight",
                "model.layers.0.pre_feedforward_layernorm.weight", "model.layers.0.post_feedforward_layernorm.weight",
                "model.norm.weight"):
        np.testing.assert_allclose(deq(sd[key], dq).numpy(), norm, atol=1e-6, err_msg=key)
    assert "model.layers.0.self_attn.q_proj.weight" in sd


def test_comfy_layout_text_passthrough(loader, dq, tmp_path):
    # e.g. a quantized CLIP-L or a Gemma 4 conversion with ComfyUI tensor names
    rng = np.random.default_rng(2)
    w = rng.standard_normal((64, 64)).astype(np.float32)
    names = {"text_model.encoder.layers.0.mlp.fc1.weight": w, "text_model.final_layer_norm.weight": w[0]}
    for arch in ("gemma4", "some_new_llm"):
        sd = loader.gguf_clip_loader(write_gguf(tmp_path / f"{arch}.gguf", arch, names, quant={"text_model.encoder.layers.0.mlp.fc1.weight": Q.Q8_0}))
        assert set(sd) == set(names), arch
    # llama.cpp names under an arch we can't map must be refused, not loaded garbled
    with pytest.raises(ValueError):
        loader.gguf_clip_loader(write_gguf(tmp_path / "unk.gguf", "some_new_llm", {"blk.0.attn_q.weight": w}))


def test_unet_loader_arch_handling(loader, tmp_path):
    rng = np.random.default_rng(3)
    w = rng.standard_normal((64, 64)).astype(np.float32)
    # unknown diffusion arch: accepted, ComfyUI's detection decides
    sd, extra = loader.gguf_sd_loader(write_gguf(tmp_path / "new.gguf", "brand_new_dit", {"blocks.0.attn.qkv.weight": w}))
    assert extra["arch_str"] == "brand_new_dit" and "blocks.0.attn.qkv.weight" in sd
    # a text encoder picked in the UNet loader gets a clear message
    with pytest.raises(ValueError, match="CLIP loader"):
        loader.gguf_sd_loader(write_gguf(tmp_path / "te.gguf", "qwen3", {"blk.0.attn_q.weight": w}))


def test_tensor_kinds(loader, dq, tmp_path):
    rng = np.random.default_rng(4)
    table = rng.standard_normal((4, 256)).astype(np.float32)
    vec = rng.standard_normal(256).astype(np.float32)
    ids = np.arange(10, dtype=np.int32)
    path = write_gguf(tmp_path / "kinds.gguf", "flux", {
        "double_blocks.0.img_attn.proj.weight": rng.standard_normal((64, 256)).astype(np.float32),
        "scale_shift_table": table,
        "final_layer.norm.weight": vec,
        "pos_ids": ids,
    }, quant={"double_blocks.0.img_attn.proj.weight": Q.Q8_0, "scale_shift_table": Q.Q8_0, "final_layer.norm.weight": Q.Q8_0})
    sd, extra = loader.gguf_sd_loader(path)
    assert dq.is_quantized(sd["double_blocks.0.img_attn.proj.weight"])
    assert sd["double_blocks.0.img_attn.proj.weight"].shape == (64, 256)
    # quantized 1D tensors are dequantized on load
    assert not dq.is_quantized(sd["final_layer.norm.weight"]) and sd["final_layer.norm.weight"].dtype == torch.float32
    # quantized bare 2D parameter keeps its shape (dequantized later by dequant_on_copy)
    assert sd["scale_shift_table"].shape == (4, 256)
    # integer payloads stay plain integer tensors
    assert sd["pos_ids"].dtype == torch.int32 and torch.equal(sd["pos_ids"], torch.from_numpy(ids))
    assert extra["qtypes"]["Q8_0"] == 3


def test_strip_quant_suffix(loader):
    cases = {
        "qwen2.5-vl-7b-instruct.q4_k_m": "qwen2.5-vl-7b-instruct",
        "qwen3-vl-32b-instruct-minimax-h3-l0-49-ud-q2_k_xl": "qwen3-vl-32b-instruct-minimax-h3-l0-49",
        "model-iq4_xs": "model",
        "model_q8_0": "model",
        "model-bf16": "model",
        "model.f16": "model",
        "plainname": "plainname",
    }
    for src, dst in cases.items():
        assert loader.strip_quant_suffix(src) == dst, src


def test_find_mmproj(loader, tmp_path):
    rng = np.random.default_rng(5)
    w = {"v.blk.0.ln1.weight": rng.standard_normal(64).astype(np.float32)}

    def mmproj(path, projector):
        return write_gguf(path, "clip", w, kv={"general.type": "mmproj", "clip.projector_type": projector})

    exp = loader.MMPROJ_PROJECTORS["qwen2vl"]
    # matched by name, quant suffix stripped
    d = tmp_path / "named"
    d.mkdir()
    te = write_gguf(d / "Qwen2.5-VL-7B.Q4_K_M.gguf", "qwen2vl", w)
    mm = mmproj(d / "Qwen2.5-VL-7B.mmproj-f16.gguf", "qwen2.5vl_merger")
    mmproj(d / "Other-Model-mmproj.gguf", "qwen3vl_merger")
    assert loader.find_mmproj(te, exp)[0] == mm
    # renamed files: the single mmproj is used only if its projector fits
    d = tmp_path / "single_ok"
    d.mkdir()
    te = write_gguf(d / "renamed-te.gguf", "qwen2vl", w)
    mm = mmproj(d / "mmproj-whatever.gguf", "qwen2vl_merger")
    assert loader.find_mmproj(te, exp)[0] == mm
    d = tmp_path / "single_wrong"
    d.mkdir()
    te = write_gguf(d / "renamed-te.gguf", "qwen2vl", w)
    mmproj(d / "mmproj-whatever.gguf", "qwen3vl_merger")
    assert loader.find_mmproj(te, exp)[0] is None



def test_missing_mmproj_refuses_images(loader, tmp_path):
    # Qwen2.5-VL without its mmproj: prompts still work, but an image raises a clear error naming the file and the
    # folder, instead of running the vision tower on weights that were never loaded (0.2 logged an error and went on)
    import comfy.ops
    from comfy.text_encoders import llama
    rng = np.random.default_rng(6)
    m = tiny_llama(rng, 4, 2)
    d = tmp_path / "te"
    d.mkdir()
    te = write_gguf(d / "Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf", "qwen25vl",
                    {"token_embd.weight": m["emb"], "blk.0.attn_q.weight": m["q"], "output_norm.weight": m["norm"]})
    sd = loader.gguf_clip_loader(te)
    assert not any("visual" in k for k in sd)
    msg = loader.MISSING_MMPROJ[te]
    for part in ("'Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf'", f"'{d}'", "'qwen2.5-vl-7b-instruct'", "qwen2.5vl_merger"):
        assert part in msg, (part, msg)

    # ComfyUI's own Qwen2.5-VL text encoder (Qwen-Image, Qwen-Image-Edit), built without allocating weights
    with torch.device("meta"):
        model = llama.Qwen25_7BVLI({"num_hidden_layers": 1}, dtype=torch.float16, device="meta",
                                   operations=comfy.ops.disable_weight_init)
    assert loader.guard_missing_vision([te], model) == 1
    with pytest.raises(loader.MissingMmprojError) as err:
        model.preprocess_embed({"type": "image", "data": torch.rand(1, 56, 56, 3)}, "meta")
    assert str(err.value) == msg
    assert model.preprocess_embed({"type": "text"}, "meta") == (None, None)
    assert not any(mod._forward_pre_hooks for name, mod in model.named_modules() if not name.startswith("visual"))

    # with its mmproj next to it the encoder gets its tower and no guard
    write_gguf(d / "Qwen2.5-VL-7B-Instruct.mmproj-f16.gguf", "clip", {"v.blk.0.ln1.weight": m["norm"]},
               kv={"general.type": "mmproj", "clip.projector_type": "qwen2.5vl_merger"})
    assert any(k.startswith("visual.") for k in loader.gguf_clip_loader(te))
    assert te not in loader.MISSING_MMPROJ
    model = torch.nn.Module()
    model.visual = torch.nn.Identity()
    assert loader.guard_missing_vision([te], model) == 0

def test_convert_fingerprints(convert):
    # every fingerprint must detect its own arch: none is shadowed by an earlier, looser one
    for cls in convert.arch_list:
        for keys in cls.keys_detect:
            sd = set(keys)
            if any(k in cls.keys_banned for k in keys):
                with pytest.raises(AssertionError):
                    convert.detect_arch(sd)
                continue
            got = convert.detect_arch(sd)
            assert type(got) is cls, (cls.__name__, keys, type(got).__name__)
    with pytest.raises(AssertionError):
        convert.detect_arch({"something.unknown.weight"})
    assert convert.detect_arch({"something.unknown.weight"}, fallback="comfy_dit").arch == "comfy_dit"


def test_release_mmap_policy(_comfy, monkeypatch):
    memory = importlib.import_module("gguf_pack.memory")
    pol = memory.release_mmap_policy
    assert pol(1 << 30, available_bytes=8 << 30)  # fits: copy out of the mmap, as upstream
    assert not pol(15 << 30, available_bytes=8 << 30)  # bigger than free RAM: stay file-backed
    assert pol(15 << 30, available_bytes=8 << 30, mode="copy to RAM")
    assert not pol(1 << 30, available_bytes=8 << 30, mode="keep mmap")
    assert memory.MMAP_POLICIES == ("auto", "copy to RAM", "keep mmap")


def test_release_mmap_policy_slow_disk(_comfy, monkeypatch):
    # From a slow disk the model is copied whenever RAM + free swap can hold it (benchmark issue N3);
    # an unknown disk type (fast_storage None) keeps the RAM-only rule.
    memory = importlib.import_module("gguf_pack.memory")
    pol = memory.release_mmap_policy
    monkeypatch.setattr(memory, "storage_is_slow", lambda path: path == "/hdd/model.gguf")
    big, ram = 13 << 30, 9 << 30
    assert pol(big, available_bytes=ram, path="/hdd/model.gguf", swap_free_bytes=64 << 30)
    assert not pol(big, available_bytes=ram, path="/hdd/model.gguf", swap_free_bytes=0)  # no room to copy: stay mmap'd
    assert not pol(big, available_bytes=ram, path="/nvme/model.gguf", swap_free_bytes=64 << 30)
    assert not pol(big, available_bytes=ram, path=None, swap_free_bytes=64 << 30)
    assert not pol(big, available_bytes=ram, path="/hdd/model.gguf", swap_free_bytes=64 << 30, mode="keep mmap")


def test_storage_is_slow_unknown_is_fast(_comfy):
    memory = importlib.import_module("gguf_pack.memory")
    assert memory.storage_is_slow(None) is False
    assert memory.storage_is_slow("/nonexistent/model.gguf") is False


def test_tekken_tokenizer_has_special_token_count(loader, tmp_path):
    # Mistral 3 / Ministral-3: ComfyUI >= 0.42 parses tekken itself and needs config.default_num_special_tokens
    import json
    from transformers.convert_slow_tokenizer import bytes_to_unicode
    enc = bytes_to_unicode()
    specials = ["<unk>", "<s>", "</s>"]
    regular = ["".join(enc[b] for b in t.encode()) for t in ("a", "b", "ab", " c")]
    w = gguf.GGUFWriter(str(tmp_path / "m3.gguf"), "mistral3")
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_token_list(specials + regular)
    w.add_token_types([3] * len(specials) + [1] * len(regular))
    w.add_tensor("token_embd.weight", np.zeros((4, 4), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    blob = loader.gguf_tekken_tokenizer_loader(str(tmp_path / "m3.gguf"), (131072, 3072))
    data = json.loads(bytes(blob.tolist()).decode("utf-8"))
    assert data["config"]["default_num_special_tokens"] == len(specials)
    try:
        from comfy.text_encoders.bpe_tokenizer import from_tekken_json
    except ImportError:
        pytest.skip("ComfyUI without its own tekken parser")
    from_tekken_json(bytes(blob.tolist()))


def _cr_gguf(path, fmt="int8_tensorwise"):
    import json
    rng = np.random.default_rng(0)
    w = gguf.GGUFWriter(str(path), "qwen_image21")
    w.add_string("comfy.gguf.quant.blocks.0.proj.weight", json.dumps(
        {"format": fmt, "convrot": True, "weight_rotated": True, "per_row": True, "convrot_groupsize": 256}))
    w.add_tensor("blocks.0.proj.weight", rng.integers(-127, 128, (16, 512), dtype=np.int8))
    w.add_tensor("blocks.0.proj.weight_scale", np.full((16, 1), 0.01, dtype=np.float32))
    w.add_tensor("blocks.0.norm.weight", np.ones(512, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


def test_comfy_int8_convrot_gguf(loader, dq, tmp_path):
    sd, _ = loader.gguf_sd_loader(_cr_gguf(tmp_path / "cr.gguf"))
    t = sd["blocks.0.proj.weight"]
    assert t.tensor_type is dq.INT8_CONVROT and tuple(t.tensor_shape) == (16, 512)
    assert t.convrot_groupsize == 256 and t.comfy_scale.shape == (16,)
    assert "blocks.0.proj.weight_scale" not in sd, "scale is folded into the weight"
    assert dq.dequantize_tensor(t, dtype=torch.float32).shape == (16, 512)


def test_comfy_quant_unsupported_format(loader, tmp_path):
    with pytest.raises(NotImplementedError, match="int2_future"):
        loader.gguf_sd_loader(_cr_gguf(tmp_path / "unknown.gguf", fmt="int2_future"))


def _cr_lowbit_gguf(path, fmt, n=16, k=512):
    import json
    rng = np.random.default_rng(0)
    w = gguf.GGUFWriter(str(path), "flux")
    if fmt == "int4_cr":
        conf = {"format": "int4_cr", "backing": "w4a8", "linear_dtype": "int8", "convrot_groupsize": 256,
                "quant_group_size": 64, "orig_shape": [n, k], "sym": True}
        w.add_tensor("x.weight", rng.integers(-128, 128, (n, k // 2), dtype=np.int8))
        w.add_tensor("x.weight_scale", np.full(n, 0.01, dtype=np.float16))
    else:
        conf = {"format": "int1_cr", "backing": "w1a16", "linear_dtype": "bf16", "convrot_groupsize": 256,
                "quant_group_size": 64, "orig_shape": [n, k], "weight_rotated": True}
        w.add_tensor("x.weight", rng.integers(-128, 128, (n, k // 8), dtype=np.int8))
        w.add_tensor("x.weight_scale", np.full((n, k // 64), 0.01, dtype=np.float16))
    w.add_string("comfy.gguf.quant.x.weight", json.dumps(conf))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


@pytest.mark.parametrize("fmt", ["int4_cr", "int1_cr"])
def test_comfy_lowbit_convrot_gguf(loader, dq, tmp_path, fmt):
    sd, _ = loader.gguf_sd_loader(_cr_lowbit_gguf(tmp_path / f"{fmt}.gguf", fmt))
    t = sd["x.weight"]
    assert t.tensor_type is (dq.INT4_CONVROT if fmt == "int4_cr" else dq.INT1_CONVROT)
    assert tuple(t.tensor_shape) == (16, 512) and "x.weight_scale" not in sd
    assert dq.dequantize_tensor(t, dtype=torch.float32).shape == (16, 512)


def test_raw_byte_tokenizer_payload(loader, tmp_path):
    # GGUF has no U8 type: converters store tokenizer blobs as I8, ComfyUI wants uint8 bytes
    blob = np.frombuffer('{"model": "\u00e9"}'.encode(), dtype=np.uint8)
    w = gguf.GGUFWriter(str(tmp_path / "tok.gguf"), "flux")
    w.add_tensor("tokenizer_json", blob.view(np.int8))
    w.add_tensor("x.weight", np.ones((4, 4), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    sd, _ = loader.gguf_sd_loader(str(tmp_path / "tok.gguf"))
    assert sd["tokenizer_json"].dtype == torch.uint8
    assert bytes(sd["tokenizer_json"].tolist()) == blob.tobytes()


def test_gemma4_tokenizer_json(loader):
    import json
    tokens = ["<pad>", "<eos>", "<bos>", "<unk>", "a", "b", "ab", "\u2581", "\u2581ab"]
    types = [3, 3, 3, 3, 1, 1, 1, 1, 1]
    data = json.loads(bytes(loader.gemma4_tokenizer_json(tokens, ["a b", "\u2581 ab"], types).tolist()))
    assert [a["content"] for a in data["added_tokens"]] == ["<pad>", "<eos>", "<bos>", "<unk>"]
    assert data["model"]["byte_fallback"] and data["model"]["merges"] == [["a", "b"], ["\u2581", "ab"]]
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return
    tok = Tokenizer.from_str(json.dumps(data))
    assert tok.encode(" ab", add_special_tokens=False).ids == [8]


def test_qwen35_corrections(loader):
    # llama.cpp stores norms as w + 1 and A_log as -exp(A_log); with equal head counts no permutation
    h, v = 4, 8
    sd = {
        "model.language_model.layers.0.linear_attn.A_log": -torch.exp(torch.zeros(h)),
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": torch.zeros(v, 16),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.zeros(v + 2 * v, 16),
        "model.language_model.layers.0.linear_attn.conv1d.weight": torch.zeros(3 * v, 4),
        "model.language_model.layers.0.input_layernorm.weight": torch.full((16,), 1.5),
    }
    out = loader.qwen35_corrections(dict(sd))
    assert torch.allclose(out["model.language_model.layers.0.linear_attn.A_log"], torch.zeros(h))
    assert torch.allclose(out["model.language_model.layers.0.input_layernorm.weight"], torch.full((16,), 0.5))
    assert out["model.language_model.layers.0.linear_attn.conv1d.weight"].shape == (3 * v, 1, 4)
    keys = loader.sd_map_replace({"blk.0.ssm_a": 0, "blk.3.attn_q.weight": 0, "blk.0.ssm_dt.bias": 0}, loader.QWEN35_SD_MAP)
    assert set(keys) == {"model.language_model.layers.0.linear_attn.A_log",
                         "model.language_model.layers.3.self_attn.q_proj.weight",
                         "model.language_model.layers.0.linear_attn.dt_bias"}


@pytest.mark.parametrize("lm_hidden,vis", [(2560, 1024), (4096, 1152), (5120, 1152)])
def test_qwen3vl_detection_markers(loader, lm_hidden, vis):
    m = loader.qwen3vl_detection_markers({"model.layers.0.input_layernorm.weight": torch.ones(lm_hidden)})
    if lm_hidden == 5120:
        assert m["visual.deepstack_merger_list.0.norm.weight"].shape == (vis * 4,)
    else:
        assert m["model.visual.merger.linear_fc2.weight"].shape == (lm_hidden, vis * 4)


def test_dequant_reserve(_comfy, ops, dq):
    # the sampler must keep room for the largest weight's dequant temporaries, not just its output
    import gguf as _gguf
    memory = importlib.import_module("gguf_pack.memory")
    m = torch.nn.Sequential(ops.GGMLOps.Linear(256, 64, bias=False), ops.GGMLOps.Linear(256, 128, bias=False))
    for lin, rows in zip(m, (64, 128)):
        raw = torch.zeros(rows, 256 // 32 * 18, dtype=torch.uint8)
        lin.weight = torch.nn.Parameter(ops.GGMLTensor(raw, tensor_type=_gguf.GGMLQuantizationType.Q4_0,
                                                       tensor_shape=torch.Size((rows, 256))), requires_grad=False)
    assert memory.dequant_reserve_bytes(m) == 128 * 256 * memory.DEQUANT_PEAK_BYTES["Q4_0"]

    class Base:
        def memory_required(self, input_shape, cond_shapes=None):
            return 1000
    b = Base()
    memory.reserve_dequant_memory(b, 24)
    memory.reserve_dequant_memory(b, 24)  # idempotent: not added twice
    assert b.memory_required([1, 4, 8, 8]) == 1024
    memory.reserve_dequant_memory(b, 100) # a reload with another model replaces the reserve
    assert b.memory_required([1, 4, 8, 8]) == 1100


# ---------------------------------------------------------------------------------------------------- M4 reader
def _sd_record(sd, dq):
    out = {}
    for k, v in sd.items():
        plain = torch.Tensor(v) if hasattr(v, "tensor_type") else v
        out[k] = (type(v).__name__, getattr(v, "tensor_type", None), tuple(getattr(v, "tensor_shape", v.shape)),
                  v.dtype, tuple(v.shape), plain.contiguous().view(torch.uint8).numpy().tobytes())
    return out


def test_split_gguf_loads_like_the_whole_file(loader, dq, tmp_path):
    """A model split by gguf-split loads through its first part, with the same state dict as the unsplit file."""
    rng = np.random.default_rng(5)
    arrays = {f"double_blocks.{i}.img_attn.proj.weight": rng.standard_normal((32, 64)).astype(np.float32) for i in range(4)}
    arrays["img_in.weight"] = rng.standard_normal((8, 16)).astype(np.float32)
    paths = {}
    for name, split in (("whole", 0), ("split", 2)):
        w = gguf.GGUFWriter(None, "flux", split_max_tensors=split)
        for key, arr in arrays.items():
            if key.endswith("proj.weight"):
                w.add_tensor(key, gguf.quants.quantize(arr, Q.Q4_0), raw_dtype=Q.Q4_0)
            else:
                w.add_tensor(key, arr)
        w.write_header_to_file(path=tmp_path / f"{name}.gguf")
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        paths[name] = sorted(str(p) for p in tmp_path.glob(f"{name}*.gguf"))
    assert len(paths["split"]) == 3
    whole, extra_w = loader.gguf_sd_loader(paths["whole"][0])
    split, extra_s = loader.gguf_sd_loader(paths["split"][0])
    assert list(split) == list(whole) and _sd_record(split, dq) == _sd_record(whole, dq)
    assert extra_s["qtypes"] == extra_w["qtypes"] and extra_s["arch_str"] == extra_w["arch_str"] == "flux"
    with pytest.raises(ValueError, match="part 2 of 3"):
        loader.gguf_sd_loader(paths["split"][1])


def test_metadata_helpers_accept_both_readers(loader, tmp_path):
    """get_field / get_list_field / get_orig_shape / get_gguf_metadata give the same values from this pack's
    reader and from a gguf-py GGUFReader (ComfyUI-Trellis2-GGUF passes its own to get_orig_shape)."""
    w = gguf.GGUFWriter(str(tmp_path / "meta.gguf"), "wan")
    w.add_string("tokenizer.ggml.model", "t5")
    w.add_array("tokenizer.ggml.tokens", ["<pad>", "▁a", "b"])
    w.add_array("tokenizer.ggml.scores", [0.0, -1.25, 0.1])
    w.add_array("tokenizer.ggml.token_type", [3, 1, 1])
    w.add_bool("tokenizer.ggml.add_space_prefix", True)
    w.add_uint32("tokenizer.ggml.eos_token_id", 1)
    w.add_float32("some.float", 0.1)
    w.add_array("comfy.gguf.orig_shape.x.weight", [2, 1, 4, 4])
    w.add_tensor("x.weight", np.ones((2, 16), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    path = str(tmp_path / "meta.gguf")
    ours, theirs = loader.open_gguf(path), gguf.GGUFReader(path)
    for name, typ in (("tokenizer.ggml.model", str), ("tokenizer.ggml.eos_token_id", int), ("some.float", float),
                      ("tokenizer.ggml.add_space_prefix", bool), ("missing", int), ("tokenizer.ggml.token_type", int)):
        a, b = loader.get_field(ours, name, typ), loader.get_field(theirs, name, typ)
        assert a == b and type(a) is type(b), name
    for name, typ in (("tokenizer.ggml.tokens", str), ("tokenizer.ggml.scores", float), ("tokenizer.ggml.token_type", int)):
        assert loader.get_list_field(ours, name, typ) == loader.get_list_field(theirs, name, typ), name
    assert loader.get_orig_shape(ours, "x.weight") == loader.get_orig_shape(theirs, "x.weight") == torch.Size((2, 1, 4, 4))
    assert loader.get_gguf_metadata(ours) == loader.get_gguf_metadata(theirs)
    with pytest.raises(TypeError, match="expected string"):
        loader.get_field(ours, "tokenizer.ggml.tokens", str)
    assert loader.open_gguf(ours) is ours


def test_text_encoder_file_is_opened_once(loader, tmp_path, monkeypatch):
    """State dict, Gemma tokenizer rebuild and metadata come from one open of the file (0.1.3 opened it twice)."""
    rng = np.random.default_rng(6)
    w = gguf.GGUFWriter(str(tmp_path / "gemma3.gguf"), "gemma3")
    n = 64 * 1024 + 8  # a vocab this large gets its tokenizer rebuilt
    w.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(n)])
    w.add_array("tokenizer.ggml.scores", [0.0] * n)
    w.add_array("tokenizer.ggml.token_type", [1] * n)
    w.add_tensor("token_embd.weight", rng.standard_normal((n, 32)).astype(np.float16))
    w.add_tensor("blk.0.attn_q.weight", rng.standard_normal((32, 32)).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    reader_cls = loader.GGUFFile
    opened = []

    class Counting(reader_cls):
        def __init__(self, path, _part=None):
            opened.append(os.path.basename(path))
            super().__init__(path, _part)
    monkeypatch.setattr(loader, "GGUFFile", Counting)
    sd = loader.gguf_clip_loader(str(tmp_path / "gemma3.gguf"))
    assert opened == ["gemma3.gguf"]
    assert "spiece_model" in sd and sd["spiece_model"].dtype == torch.uint8 and sd["spiece_model"].numel() > n


def test_byte_tensor_is_bytetensor_of_list(loader):
    rng = np.random.default_rng(7)
    for data in (b"", b"\x00", bytes(range(256)), rng.integers(0, 256, 100_003, dtype=np.uint8).tobytes()):
        a, b = loader._byte_tensor(data), torch.ByteTensor(list(data))
        assert type(a) is type(b) and a.dtype == b.dtype == torch.uint8 and a.shape == b.shape and torch.equal(a, b)
        assert a.is_contiguous() and a.storage_offset() == 0
