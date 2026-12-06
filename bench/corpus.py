# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Deterministic inputs for the comparators: raw quant blocks for every type (sane, random and special-value
scales) and a corpus of small synthetic GGUF files that walks every loader path of v0.1.3 (every text
encoder family, mmproj, tokenizer rebuilds, ConvRot, sd.cpp files, prefixes, 5-D tensors, error paths).
Both sides of a comparison read the same files; nothing here depends on the code under test.
"""
import json
import os

import numpy as np

CORPUS_VERSION = "2"

# byte offsets of the fp16 scale fields in one block, per type (ggml-common.h layouts)
SCALES_F16 = {
    "Q4_0": [0], "Q4_1": [0, 2], "Q5_0": [0], "Q5_1": [0, 2], "Q8_0": [0], "Q1_0": [0], "Q2_0": [0],
    "Q2_K": [80, 82], "Q3_K": [108], "Q4_K": [0, 2], "Q5_K": [0, 2], "Q6_K": [208],
    "IQ2_XXS": [0], "IQ2_XS": [0], "IQ2_S": [0], "IQ3_XXS": [0], "IQ3_S": [0], "IQ1_S": [0],
    "IQ4_NL": [0], "IQ4_XS": [0], "TQ1_0": [52], "TQ2_0": [64],
}
SPECIAL_F16 = [0.0, -0.0, 6e-8, 6.1e-5, 65504.0, np.inf, -np.inf, np.nan, 1.0, -1.0]
SPECIAL_F32 = [0.0, -0.0, 1e-40, 3e38, np.inf, -np.inf, np.nan, 1.0]
KINDS = ("sane", "random", "special")


def kernel_blocks(gguf, qtype, kind, n_blocks=17, seed=1234):
    """uint8 [n_blocks, type_size] for one quant type, or None when `kind` has no meaning for it."""
    block, size = gguf.GGML_QUANT_SIZES[qtype]
    rng = np.random.default_rng(seed + 7 * int(qtype) + KINDS.index(kind))
    raw = rng.integers(0, 256, size=(n_blocks, size), dtype=np.uint8)
    if kind == "random":
        return raw
    name = qtype.name
    if name in SCALES_F16:
        for off in SCALES_F16[name]:
            if kind == "sane":
                vals = (rng.random(n_blocks) * 0.01 + 0.001).astype(np.float16)
            else:
                vals = np.array([SPECIAL_F16[(i + off) % len(SPECIAL_F16)] for i in range(n_blocks)], dtype=np.float16)
            raw[:, off:off + 2] = vals.view(np.uint8).reshape(n_blocks, 2)
    elif name == "Q8_K":
        vals = ((rng.random(n_blocks) * 0.01 + 0.001) if kind == "sane"
                else np.array([SPECIAL_F32[i % len(SPECIAL_F32)] for i in range(n_blocks)])).astype(np.float32)
        raw[:, 0:4] = vals.view(np.uint8).reshape(n_blocks, 4)
    elif name == "MXFP4":  # e8m0 exponent byte
        raw[:, 0] = rng.integers(118, 131, n_blocks) if kind == "sane" else np.resize([0, 1, 2, 127, 254, 255], n_blocks)
    elif name == "NVFP4":  # four ue4m3 scale bytes
        raw[:, 0:4] = (rng.integers(0x18, 0x41, (n_blocks, 4)) if kind == "sane"
                       else np.resize([0x00, 0x7F, 0x01, 0x7E, 0xFF, 0x38], (n_blocks, 4)))
    elif name == "BF16" and kind == "sane":
        vals = rng.standard_normal(n_blocks * block).astype(np.float32)
        raw = (vals.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8).reshape(n_blocks, size)
    else:
        return None  # layout without known scale fields: "random" covers it
    return raw


# ---------------------------------------------------------------------------------------------------
# synthetic GGUF files
# ---------------------------------------------------------------------------------------------------

def _bytes_to_unicode():
    # GPT-2 byte-level BPE alphabet (same table as transformers' bytes_to_unicode)
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class Corpus:
    def __init__(self, gguf, root):
        self.gguf = gguf
        self.root = root
        self.rng = np.random.default_rng(4321)
        self.entries = []

    # -- writing helpers --------------------------------------------------------------------------
    def write(self, rel, arch, tensors, kv=None, kind="unet", drop_arch=False, note=""):
        g = self.gguf
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        w = g.GGUFWriter(path, arch or "dropped")
        for k, v in (kv or {}).items():
            if isinstance(v, bool):
                w.add_bool(k, v)
            elif isinstance(v, str):
                w.add_string(k, v)
            elif isinstance(v, int):
                w.add_uint32(k, v)
            elif isinstance(v, float):
                w.add_float32(k, v)
            else:
                w.add_array(k, list(v))
        for name, arr, qtype in tensors:
            if qtype is None:
                w.add_tensor(name, arr)
            else:
                w.add_tensor(name, arr, raw_dtype=qtype)
        if drop_arch:
            for d in (w.kv_data if isinstance(w.kv_data, list) else [w.kv_data]):
                d.pop("general.architecture", None)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        if kind is not None:
            self.entries.append({"name": rel, "kind": kind, "note": note})
        return path

    def f32(self, *shape):
        return self.rng.standard_normal(shape).astype(np.float32)

    def q(self, qname, *shape):
        """(array, qtype) quantized with gguf-py where it can, else sane random blocks."""
        g = self.gguf
        qt = getattr(g.GGMLQuantizationType, qname)
        try:
            return g.quants.quantize(self.f32(*shape), qt), qt
        except (NotImplementedError, AttributeError):
            block, size = g.GGML_QUANT_SIZES[qt]
            rows, cols = (1, shape[0]) if len(shape) == 1 else (int(np.prod(shape[:-1])), shape[-1])
            raw = kernel_blocks(g, qt, "sane", n_blocks=rows * cols // block, seed=int(self.rng.integers(1 << 30)))
            if raw is None:
                raw = kernel_blocks(g, qt, "random", n_blocks=rows * cols // block, seed=int(self.rng.integers(1 << 30)))
            return raw.reshape(*shape[:-1], cols // block * size), qt

    def qt(self, name, qname, *shape):
        arr, qt = self.q(qname, *shape)
        return (name, arr, qt)

    def ft(self, name, *shape):
        return (name, self.f32(*shape), None)

    # -- the corpus ---------------------------------------------------------------------------------
    def build(self):
        g = self.gguf
        # every storage type as a 2-D weight, plus 1-D quantized tensors (dequantized on load) and integers
        allq = []
        for qt in sorted(g.GGML_QUANT_SIZES, key=int):
            if qt.name in ("F32", "F16", "F64", "I8", "I16", "I32", "I64", "Q8_1"):
                continue
            block, size = g.GGML_QUANT_SIZES[qt]
            raw = kernel_blocks(g, qt, "sane", n_blocks=4)
            if raw is None:
                raw = kernel_blocks(g, qt, "random", n_blocks=4)
            allq.append((f"blocks.{qt.name}.weight", raw.reshape(2, 2 * size), qt))
        allq += [self.ft("blocks.f32.weight", 8, 32), ("blocks.f16.weight", self.f32(8, 32).astype(np.float16), None),
                 self.qt("blocks.q1d.weight", "Q8_0", 64), self.qt("blocks.bf16_1d.weight", "BF16", 64),
                 self.ft("blocks.norm.weight", 64),
                 ("blocks.i16", np.arange(-8, 8, dtype=np.int16), None), ("blocks.i32", np.arange(12, dtype=np.int32).reshape(3, 4), None)]
        self.write("dit/all_types.gguf", "comfy_dit", allq, note="every storage type, 1-D quantized, integers")
        self.write("dit/prefixed.gguf", "flux", [self.qt("model.diffusion_model.a.weight", "Q8_0", 8, 64),
                                                self.ft("model.diffusion_model.a.bias", 8),
                                                self.qt("first_stage_model.b.weight", "Q8_0", 8, 64)], note="prefix stripping")
        self.write("dit/sdcpp_flux.gguf", None, [self.qt("double_blocks.0.img_attn.proj.weight", "Q4_0", 8, 64),
                                                 self.ft("img_in.weight", 8, 16)], drop_arch=True, note="no arch, flux fingerprint")
        self.write("dit/sdcpp_unknown.gguf", None, [self.qt("foo.bar.weight", "Q8_0", 8, 64)], drop_arch=True, note="no arch, no fingerprint")
        self.write("dit/sdcpp_sdxl.gguf", None, [("down_blocks.0.downsamplers.0.conv.weight", self.f32(4, 4, 3, 3), None),
                                                 self.ft("add_embedding.linear_1.weight", 8, 16),
                                                 ("mid.proj_in.weight", self.f32(8, 16, 1, 1), None)],
                   drop_arch=True, note="sd.cpp SDXL proj_in squeeze")
        self.write("dit/mystery_arch.gguf", "mystery_dit", [self.qt("x.weight", "Q8_0", 8, 64)], note="unknown arch string")
        self.write("dit/text_arch.gguf", "llama", [self.qt("blk.0.attn_q.weight", "Q8_0", 8, 64)], note="text encoder in the UNet loader")
        self.write("dit/shapes_5d.gguf", "wan", [("patch_embedding.weight", self.f32(8, 4, 1, 2, 2), None),
                                                ("head.modulation", self.f32(16, 64), None)],
                   kv={"comfy.gguf.orig_shape.head.modulation": [1, 2, 8, 64]}, note="5-D tensor, orig_shape metadata")
        self.write("dit/tokenizer_blob.gguf", "flux", [("tokenizer_json", np.frombuffer('{"m": "é"}'.encode(), np.uint8).view(np.int8), None),
                                                      self.ft("x.weight", 4, 4)], note="I8 tokenizer blob")
        self._convrot()
        self._text_encoders()
        with open(os.path.join(self.root, "manifest.json"), "w") as f:
            json.dump({"version": CORPUS_VERSION, "files": self.entries}, f, indent=1)

    def _convrot(self):
        rng = self.rng
        n, k = 16, 512
        conf8 = {"format": "int8_tensorwise", "convrot": True, "weight_rotated": True, "per_row": True, "convrot_groupsize": 256}
        self.write("dit/convrot_q8.gguf", "qwen_image21", [("blocks.0.proj.weight", rng.integers(-127, 128, (n, k), dtype=np.int8), None),
                                                          ("blocks.0.proj.weight_scale", np.full((n, 1), 0.01, np.float32), None)],
                   kv={"comfy.gguf.quant.blocks.0.proj.weight": json.dumps(conf8)}, note="Q8_CR")
        conf4 = {"format": "int4_cr", "backing": "w4a8", "linear_dtype": "int8", "convrot_groupsize": 256,
                 "quant_group_size": 64, "orig_shape": [n, k], "sym": True}
        self.write("dit/convrot_q4.gguf", "flux", [("x.weight", rng.integers(-128, 128, (n, k // 2), dtype=np.int8), None),
                                                  ("x.weight_scale", (rng.random(n) * 0.01 + 0.001).astype(np.float16), None)],
                   kv={"comfy.gguf.quant.x.weight": json.dumps(conf4)}, note="Q4_CR")
        conf1 = {"format": "int1_cr", "backing": "w1a16", "linear_dtype": "bf16", "convrot_groupsize": 256,
                 "quant_group_size": 64, "orig_shape": [n, k], "weight_rotated": True}
        self.write("dit/convrot_q1.gguf", "flux", [("x.weight", rng.integers(-128, 128, (n, k // 8), dtype=np.int8), None),
                                                  ("x.weight_scale", (rng.random((n, k // 64)) * 0.01 + 0.001).astype(np.float16), None)],
                   kv={"comfy.gguf.quant.x.weight": json.dumps(conf1)}, note="Q1_CR_XL")
        for fmt, note in (("int2_future", "unsupported ConvRot format"), ("int4_pytorch", "retired Q4_PT")):
            self.write(f"dit/convrot_{fmt}.gguf", "flux", [("x.weight", rng.integers(-127, 128, (n, k), dtype=np.int8), None),
                                                          ("x.weight_scale", np.full((n, 1), 0.01, np.float32), None)],
                       kv={"comfy.gguf.quant.x.weight": json.dumps({"format": fmt})}, note=note)

    # -- text encoders ----------------------------------------------------------------------------
    def _llama_block(self, i, hidden=64, kv_dim=32, ffn=128, bias=False, qk_norm=False, qname="Q8_0"):
        t = [self.qt(f"blk.{i}.attn_q.weight", qname, hidden, hidden), self.qt(f"blk.{i}.attn_k.weight", qname, kv_dim, hidden),
             self.qt(f"blk.{i}.attn_v.weight", qname, kv_dim, hidden), self.qt(f"blk.{i}.attn_output.weight", qname, hidden, hidden),
             self.qt(f"blk.{i}.ffn_up.weight", qname, ffn, hidden), self.qt(f"blk.{i}.ffn_gate.weight", qname, ffn, hidden),
             self.qt(f"blk.{i}.ffn_down.weight", "Q8_0", hidden, ffn), self.ft(f"blk.{i}.attn_norm.weight", hidden),
             self.ft(f"blk.{i}.ffn_norm.weight", hidden)]
        if bias:
            t += [self.ft(f"blk.{i}.attn_q.bias", hidden), self.ft(f"blk.{i}.attn_k.bias", kv_dim), self.ft(f"blk.{i}.attn_v.bias", kv_dim)]
        if qk_norm:
            t += [self.ft(f"blk.{i}.attn_q_norm.weight", 16), self.ft(f"blk.{i}.attn_k_norm.weight", 16)]
        return t

    def _vocab(self, n, special=8, gpt2=False):
        b2u = _bytes_to_unicode()
        tokens, types = [], []
        for i in range(n):
            if i < special:
                tokens.append(f"<special_{i}>")
                types.append(3)
            elif gpt2:
                raw = i.to_bytes(3, "little").rstrip(b"\0") or b"\0"
                tokens.append("".join(b2u[c] for c in raw))
                types.append(1)
            else:
                tokens.append(f"▁t{i}")
                types.append(1)
        return tokens, types

    def _text_encoders(self):
        h = 64
        base = [self.qt("token_embd.weight", "Q8_0", 100, h), self.ft("output_norm.weight", h)]
        kv = lambda arch: {f"{arch}.attention.head_count": 4, f"{arch}.attention.head_count_kv": 2}  # noqa: E731
        self.write("te/llama/llama.gguf", "llama", self._llama_block(0) + self._llama_block(1, qname="Q5_1") + base,
                   kv=kv("llama"), kind="clip", note="Q/K un-permute (head counts from metadata)")
        self.write("te/qwen2/qwen2.gguf", "qwen2", self._llama_block(0, bias=True) + base, kind="clip", note="qwen2 biases")
        self.write("te/qwen3/qwen3.gguf", "qwen3", self._llama_block(0, qk_norm=True) + base, kind="clip", note="qwen3 q/k norms")
        # mistral3 with a 131072-token vocab: tekken tokenizer rebuilt, large embedding dequantized to fp16
        tokens, types = self._vocab(131072, special=1000, gpt2=True)
        self.write("te/mistral3/mistral3.gguf", "mistral3", self._llama_block(0) + [self.qt("token_embd.weight", "Q8_0", 131072, 32),
                   self.ft("output_norm.weight", h)],
                   kv={**kv("mistral3"), "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": types},
                   kind="clip", note="tekken rebuild, fp16 embedding")
        # gemma2 / gemma3: norm -1, sentencepiece rebuilt from a 65536 vocab, fp16 embedding
        tokens, types = self._vocab(65536, special=8)
        scores = [float(-i) for i in range(65536)]
        for arch in ("gemma2", "gemma3"):
            blk = self._llama_block(0, qk_norm=(arch == "gemma3")) + [self.ft("blk.0.post_attention_norm.weight", h),
                                                                      self.ft("blk.0.post_ffw_norm.weight", h)]
            self.write(f"te/{arch}/{arch}.gguf", arch, blk + [self.qt("token_embd.weight", "Q8_0", 65536, 32), self.ft("output_norm.weight", h)],
                       kv={"tokenizer.ggml.model": "llama", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.scores": scores,
                           "tokenizer.ggml.token_type": types}, kind="clip", note=f"{arch} norms, spiece rebuild")
        # gemma4 in llama.cpp layout: tokenizer.json rebuilt, per-layer inputs, rope_freqs dropped
        merges = [f"▁t{i} t{i}" for i in range(8, 1008)]
        g4 = self._llama_block(0, qk_norm=True) + [
            self.ft("blk.0.post_attention_norm.weight", h), self.ft("blk.0.post_ffw_norm.weight", h),
            self.qt("blk.0.inp_gate.weight", "Q8_0", 32, h), self.qt("blk.0.proj.weight", "Q8_0", h, 32),
            self.ft("blk.0.post_norm.weight", h), self.ft("blk.0.layer_output_scale.weight", 1),
            self.qt("per_layer_token_embd.weight", "Q8_0", 100, 64), self.qt("per_layer_model_proj.weight", "Q8_0", 64, h),
            self.ft("per_layer_proj_norm.weight", 32), self.ft("rope_freqs.weight", 16),
            self.qt("token_embd.weight", "Q8_0", 65536, 32), self.ft("output_norm.weight", h)]
        self.write("te/gemma4/gemma4.gguf", "gemma4", g4, kv={"tokenizer.ggml.model": "gemma4", "tokenizer.ggml.tokens": tokens,
                   "tokenizer.ggml.merges": merges, "tokenizer.ggml.token_type": types}, kind="clip", note="gemma4 lcpp layout")
        # gemma4 with ComfyUI tensor names (LTX-2.5 encoder style): passed through, large embedding -> fp16
        self.write("te/gemma4_comfy/gemma4_comfy.gguf", "gemma4", [self.qt("model.embed_tokens.weight", "Q8_0", 65536, 32),
                   self.qt("model.layers.0.self_attn.q_proj.weight", "Q4_K", 8, 256), self.ft("model.norm.weight", 32)],
                   kv={"comfy.gguf.tensor_name_layout": "comfy_state_dict"}, kind="clip", note="comfy layout passthrough")
        # qwen3.5 hybrid linear attention: w+1 norms, -exp(A_log), value-head order, conv1d shape
        nh, nkv, hd = 4, 2, 8
        v, qk = nh * hd, 2 * nkv * hd
        q35 = [self.ft("blk.0.ssm_a", nh), self.ft("blk.0.ssm_dt.bias", nh), self.qt("blk.0.attn_gate.weight", "Q8_0", v, h),
               self.qt("blk.0.attn_qkv.weight", "Q8_0", qk + v, h), self.ft("blk.0.ssm_conv1d.weight", qk + v, 4),
               self.qt("blk.0.ssm_alpha.weight", "Q8_0", nh, h), self.qt("blk.0.ssm_beta.weight", "Q8_0", nh, h),
               self.qt("blk.0.ssm_out.weight", "Q8_0", h, v),
               self.ft("blk.0.ssm_norm.weight", hd), self.ft("blk.0.attn_norm.weight", h), self.ft("blk.0.post_attention_norm.weight", h),
               self.qt("token_embd.weight", "Q8_0", 100, h), self.ft("output_norm.weight", h)]
        self.write("te/qwen35/qwen35.gguf", "qwen35", q35, kind="clip", note="qwen3.5 corrections, no mmproj")
        # t5 encoder keys
        t5 = [self.qt("enc.blk.0.attn_q.weight", "Q8_0", h, h), self.qt("enc.blk.0.attn_k.weight", "Q8_0", h, h),
              self.qt("enc.blk.0.attn_v.weight", "Q8_0", h, h), self.qt("enc.blk.0.attn_o.weight", "Q8_0", h, h),
              self.ft("enc.blk.0.attn_rel_b.weight", 32, 4), self.ft("enc.blk.0.attn_norm.weight", h),
              self.qt("enc.blk.0.ffn_up.weight", "Q8_0", 128, h), self.qt("enc.blk.0.ffn_gate.weight", "Q8_0", 128, h),
              self.qt("enc.blk.0.ffn_down.weight", "Q8_0", h, 128), self.ft("enc.blk.0.ffn_norm.weight", h),
              self.ft("enc.output_norm.weight", h), self.qt("token_embd.weight", "Q8_0", 100, h)]
        self.write("te/t5/t5.gguf", "t5encoder", t5, kind="clip", note="t5 key map")
        # Qwen2.5-VL + mmproj: split q/k/v fused (bf16 if quantized), patch_embd 4-D pair stacked to 5-D
        self.write("te/qwen25vl/Qwen25VLTest-Q8_0.gguf", "qwen2vl", self._llama_block(0, bias=True) + base, kind="clip",
                   note="qwen2.5-vl + mmproj")
        vis = [("v.patch_embd.weight", self.f32(16, 3, 2, 2).astype(np.float16), None),
               ("v.patch_embd.weight.1", self.f32(16, 3, 2, 2).astype(np.float16), None),
               self.qt("v.blk.0.attn_q.weight", "Q8_0", 32, 32), self.qt("v.blk.0.attn_k.weight", "Q8_0", 32, 32),
               self.qt("v.blk.0.attn_v.weight", "Q8_0", 32, 32), self.ft("v.blk.0.attn_q.bias", 32), self.ft("v.blk.0.attn_k.bias", 32),
               self.ft("v.blk.0.attn_v.bias", 32), self.qt("v.blk.0.attn_out.weight", "Q8_0", 32, 32), self.ft("v.blk.0.ln1.weight", 32),
               self.ft("v.blk.0.ln2.weight", 32), self.qt("v.blk.0.ffn_up.weight", "Q8_0", 64, 32), self.qt("v.blk.0.ffn_gate.weight", "Q8_0", 64, 32),
               self.qt("v.blk.0.ffn_down.weight", "Q8_0", 32, 64), self.qt("mm.0.weight", "Q8_0", 64, 128), self.qt("mm.2.weight", "Q8_0", 64, 64),
               self.ft("v.post_ln.weight", 32)]
        self.write("te/qwen25vl/Qwen25VLTest-mmproj-f16.gguf", "clip", vis,
                   kv={"general.type": "mmproj", "clip.projector_type": "qwen2.5vl_merger"}, kind=None)
        # Qwen3-VL (4B-style hidden 2560 in metadata): with mmproj (deepstack, model. prefix) and without (placeholders)
        q3vl_kv = {"qwen3vl.embedding_length": 2560, "qwen3vl.attention.head_count": 4, "qwen3vl.attention.head_count_kv": 2}
        q3vl = self._llama_block(0, qk_norm=True) + [self.qt("token_embd.weight", "Q8_0", 100, h), self.ft("output_norm.weight", h)]
        q3vl = [t if t[0] != "blk.0.attn_norm.weight" else ("blk.0.attn_norm.weight", self.f32(2560), None) for t in q3vl]
        self.write("te/qwen3vl/Qwen3VLTest-Q4_K_M.gguf", "qwen3vl", q3vl, kv=q3vl_kv, kind="clip", note="qwen3-vl + mmproj")
        vis3 = [("v.patch_embd.weight", self.f32(16, 3, 2, 2).astype(np.float16), None),
                ("v.patch_embd.weight.1", self.f32(16, 3, 2, 2).astype(np.float16), None),
                ("v.position_embd.weight", self.f32(16, 32).astype(np.float16), None),
                self.qt("v.blk.0.attn_qkv.weight", "Q8_0", 96, 32), self.ft("v.blk.0.attn_qkv.bias", 96),
                self.qt("v.blk.0.attn_out.weight", "Q8_0", 32, 32), self.ft("v.blk.0.ln1.weight", 32), self.ft("v.blk.0.ln2.weight", 32),
                self.qt("v.blk.0.ffn_up.weight", "Q8_0", 64, 32), self.qt("v.blk.0.ffn_down.weight", "Q8_0", 32, 64),
                self.qt("v.deepstack.3.fc1.weight", "Q8_0", 64, 128), self.qt("v.deepstack.3.fc2.weight", "Q8_0", 64, 64),
                self.ft("v.deepstack.3.norm.weight", 128), self.qt("mm.0.weight", "Q8_0", 64, 128), self.qt("mm.2.weight", "Q8_0", 64, 64),
                self.ft("v.post_ln.weight", 32)]
        self.write("te/qwen3vl/Qwen3VLTest-mmproj-BF16.gguf", "clip", vis3,
                   kv={"general.type": "mmproj", "clip.projector_type": "qwen3vl_merger"}, kind=None)
        self.write("te/qwen3vl_nommproj/Qwen3VLAlone-Q8_0.gguf", "qwen3vl", q3vl, kv=q3vl_kv, kind="clip", note="qwen3-vl text only")
        # raw ComfyUI-layout dump without arch, and an unknown arch with llama.cpp names (error)
        self.write("te/raw/raw_clip.gguf", None, [self.qt("text_model.encoder.layers.0.mlp.fc1.weight", "Q8_0", 64, 64),
                   self.ft("text_model.final_layer_norm.weight", 64)], drop_arch=True, kind="clip", note="raw dump, no arch")
        self.write("te/mystery/mystery.gguf", "mysterylm", [self.qt("blk.0.attn_q.weight", "Q8_0", 64, 64)], kind="clip",
                   note="unknown arch with llama.cpp names")


def build(gguf, cache_root):
    """Create the corpus once per version; returns its directory."""
    root = os.path.join(cache_root, "corpus", CORPUS_VERSION)
    if not os.path.exists(os.path.join(root, "manifest.json")):
        os.makedirs(root, exist_ok=True)
        Corpus(gguf, root).build()
    return root
