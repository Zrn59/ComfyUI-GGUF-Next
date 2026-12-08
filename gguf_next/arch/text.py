# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
# Key maps by city96 (T5, llama, vision), from leejet/ComfyUI-GGUF (Qwen3.5) and molbal/ComfyUI-GGUF (Gemma 4), Apache-2.0
"""
Text encoder architectures (PLAN.md §4.9, M10): how a text encoder in llama.cpp's layout becomes the state dict
ComfyUI builds its model from. One TextArch per family says, in the loader's order:

1. tokenizers: blobs rebuilt from the GGUF's tokenizer metadata, each under a condition on the token table;
2. embed: when the token table is dequantized to fp16 at load (ComfyUI reads whole tables for tied logits);
3. drop: tensors ComfyUI computes itself;
4. key_map: llama.cpp names -> ComfyUI names, ordered substring replacements;
5. fixups: what llama.cpp's converter changed in the values (permuted Q/K, norms stored as w+1, ...), by name;
6. vision: the mmproj file holding the vision tower, and what to do without one.

The loader (loader.py) runs these steps; the functions behind the names stay there. A file that already uses
ComfyUI's tensor names passes through untouched. Imports neither ComfyUI nor the root modules.
"""
from dataclasses import dataclass

# llama.cpp-style tensor names - if none of these are present the file already
# uses ComfyUI/HF state dict names and must not be remapped.
LCPP_KEY_MARKERS = ("blk.", "token_embd.", "output_norm.", "enc.blk.", "v.blk.", "dec.blk.")

# llama.cpp text architectures with a known llama.cpp -> HF key mapping
LLAMA_LIKE_ARCHS = {
    "llama", "mistral", "mistral3", "qwen2", "qwen2vl", "qwen25vl", "qwen3", "qwen3vl",
    "gemma2", "gemma3",
}
# archs whose Q/K weights were permuted by llama.cpp's LlamaModel converter
PERMUTED_QK_ARCHS = {"llama", "mistral", "mistral3"}
GEMMA_ARCHS = {"gemma", "gemma2", "gemma3", "gemma3n", "gemma4"}
VIS_TYPE_LIST = {"clip-vision", "mmproj"}

# for remapping llama.cpp -> original key names
T5_SD_MAP = {
    "enc.": "encoder.",
    ".blk.": ".block.",
    "token_embd": "shared",
    "output_norm": "final_layer_norm",
    "attn_q": "layer.0.SelfAttention.q",
    "attn_k": "layer.0.SelfAttention.k",
    "attn_v": "layer.0.SelfAttention.v",
    "attn_o": "layer.0.SelfAttention.o",
    "attn_norm": "layer.0.layer_norm",
    "attn_rel_b": "layer.0.SelfAttention.relative_attention_bias",
    "ffn_up": "layer.1.DenseReluDense.wi_1",
    "ffn_down": "layer.1.DenseReluDense.wo",
    "ffn_gate": "layer.1.DenseReluDense.wi_0",
    "ffn_norm": "layer.1.layer_norm",
}

LLAMA_SD_MAP = {
    "blk.": "model.layers.",
    "attn_norm": "input_layernorm",
    "attn_q_norm.": "self_attn.q_norm.",
    "attn_k_norm.": "self_attn.k_norm.",
    "attn_v_norm.": "self_attn.v_norm.",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_norm": "post_attention_layernorm",
    "token_embd": "model.embed_tokens",
    "output_norm": "model.norm",
    "output.weight": "lm_head.weight",
}

GEMMA3_SD_MAP = LLAMA_SD_MAP.copy()
GEMMA3_SD_MAP.update({
    "ffn_norm": "pre_feedforward_layernorm",
    "post_ffw_norm": "post_feedforward_layernorm",
    "post_attention_norm": "post_attention_layernorm",
})
# Gemma2 shares the 4-norm sandwich layout with Gemma3 (minus q/k norm)
GEMMA2_SD_MAP = GEMMA3_SD_MAP

# Gemma 4, llama.cpp layout -> HF names. The per-layer-input keys must be replaced before the
# generic ones (sd_map_replace works on substrings, in order). Follows molbal/ComfyUI-GGUF (Apache-2.0).
GEMMA4_SD_MAP = {
    "per_layer_token_embd": "model.embed_tokens_per_layer",
    "per_layer_model_proj": "model.per_layer_model_projection",
    "per_layer_proj_norm": "model.per_layer_projection_norm",
    "inp_gate": "per_layer_input_gate",
    "layer_output_scale.weight": "layer_scalar",
    "post_norm": "post_per_layer_input_norm",
    ".proj.": ".per_layer_projection.",
    **GEMMA3_SD_MAP,
}

# Qwen3.5 (hybrid Gated DeltaNet + full attention), llama.cpp layout -> HF names.
# Ported from leejet/ComfyUI-GGUF (Apache-2.0).
QWEN35_SD_MAP = {
    "attn_qkv": "linear_attn.in_proj_qkv",
    "attn_gate": "linear_attn.in_proj_z",
    "ssm_alpha": "linear_attn.in_proj_a",
    "ssm_beta": "linear_attn.in_proj_b",
    "ssm_conv1d": "linear_attn.conv1d",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_norm": "linear_attn.norm",
    "ssm_out": "linear_attn.out_proj",
    "ssm_a": "linear_attn.A_log",
    "post_attention_norm": "post_attention_layernorm",
    **LLAMA_SD_MAP,
    "blk.": "model.language_model.layers.",
    "token_embd": "model.language_model.embed_tokens",
    "output_norm": "model.language_model.norm",
}

CLIP_VISION_SD_MAP = {
    "mm.": "visual.merger.mlp.",
    "v.post_ln.": "visual.merger.ln_q.",
    "v.patch_embd": "visual.patch_embed.proj",
    "v.blk.": "visual.blocks.",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate": "mlp.gate_proj",
    "attn_out.": "attn.proj.",
    "ln1.": "norm1.",
    "ln2.": "norm2.",
}

QWEN3_VISION_SD_MAP = {
    "mm.0.": "visual.merger.linear_fc1.",
    "mm.2.": "visual.merger.linear_fc2.",
    "v.post_ln.": "visual.merger.norm.",
    "v.position_embd.": "visual.pos_embed.",
    "v.patch_embd": "visual.patch_embed.proj",
    "v.blk.": "visual.blocks.",
    "ffn_up": "mlp.linear_fc1",
    "ffn_down": "mlp.linear_fc2",
    "attn_qkv.": "attn.qkv.",
    "attn_out.": "attn.proj.",
    "ln1.": "norm1.",
    "ln2.": "norm2.",
}


# GPT-OSS (Lens's text encoder), llama.cpp layout -> the names of ComfyUI's Lens text encoder file (no "model."
# prefix, no lm_head). llama.cpp split the interleaved gate_up expert bank into gate (even rows) and up (odd rows);
# the up bank stays apart as weight_odd (GGMLOps.MoEExperts), its bias is interleaved back (fix-up "gpt_oss").
GPT_OSS_SD_MAP = {
    "blk.": "layers.",
    "attn_norm": "input_layernorm",
    "post_attention_norm": "post_attention_layernorm",
    "attn_sinks.weight": "self_attn.sinks",
    "attn_q.": "self_attn.q_proj.",
    "attn_k.": "self_attn.k_proj.",
    "attn_v.": "self_attn.v_proj.",
    "attn_output.": "self_attn.o_proj.",
    "ffn_gate_inp.": "mlp.router.",
    "ffn_gate_exps.": "mlp.experts.gate_up_proj.",
    "ffn_up_exps.weight": "mlp.experts.gate_up_proj.weight_odd",
    "ffn_up_exps.bias": "mlp.experts.gate_up_proj.bias_odd",
    "ffn_down_exps.": "mlp.experts.down_proj.",
    "token_embd": "embed_tokens",
    "output_norm": "norm",
}


@dataclass(frozen=True)
class Tokenizer:
    key: str      # the state dict key ComfyUI reads the blob from
    builder: str  # the loader's builder (loader.TOKENIZERS)
    when: str     # "umt5": a 256384 x 4096 token table; "large": >= 64k rows; "rows131072": 131072 rows; "absent": not
                  # in the state dict yet


@dataclass(frozen=True)
class Vision:
    projectors: frozenset          # llama.cpp clip.projector_type values that fit this encoder
    optional: bool = False         # mostly used for text: a missing mmproj is a warning, not an error
    markers: bool = False          # without an mmproj, add the tensors ComfyUI detects the encoder by
    model_prefix_hidden: tuple = ()  # hidden sizes whose vision tensors ComfyUI expects under "model."


@dataclass(frozen=True)
class TextArch:
    archs: tuple                   # llama.cpp general.architecture values
    key_map: dict = None
    tokenizers: tuple = ()
    embed: str = None              # "large" or "umt5" (Tokenizer.when), None: never
    drop: tuple = ()
    fixups: tuple = ()             # the loader's fix-ups (loader.FIXUPS), in order
    vision: Vision = None


_QWEN2_VL = Vision(frozenset({"qwen2vl_merger", "qwen2.5vl_merger"}))
_QWEN3_VL = Vision(frozenset({"qwen3vl_merger"}), optional=True, markers=True, model_prefix_hidden=(2560, 4096))

TEXT_ARCHS = (
    TextArch(("t5", "t5encoder"), T5_SD_MAP, tokenizers=(Tokenizer("spiece_model", "t5_spiece", "umt5"),), embed="umt5"),
    # L3 / Mistral / Ministral: Mistral Small 3.x and Ministral 3 bring Comfy-Org's tekken tokenizer (131072 tokens)
    TextArch(("llama", "mistral", "mistral3"), LLAMA_SD_MAP, tokenizers=(Tokenizer("tekken_model", "tekken", "rows131072"),),
             embed="large", fixups=("llama_permute",)),
    TextArch(("qwen2", "qwen3"), LLAMA_SD_MAP, embed="large"),
    TextArch(("qwen2vl", "qwen25vl"), LLAMA_SD_MAP, embed="large", vision=_QWEN2_VL),
    # text-only use (Krea 2, FLUX.3 klein, Ideogram 4 prompts) works without the mmproj
    TextArch(("qwen3vl",), LLAMA_SD_MAP, embed="large", vision=_QWEN3_VL),
    TextArch(("gemma3",), GEMMA3_SD_MAP, tokenizers=(Tokenizer("spiece_model", "gemma_spiece", "large"),), embed="large",
             fixups=("gemma_norms",)),
    TextArch(("gemma2",), GEMMA2_SD_MAP, tokenizers=(Tokenizer("spiece_model", "gemma_spiece", "large"),), embed="large",
             fixups=("gemma_norms",)),
    # ComfyUI computes Gemma 4's RoPE frequencies itself. The mmproj holds the vision and audio towers (optional: text
    # works without them)
    TextArch(("gemma4",), GEMMA4_SD_MAP, tokenizers=(Tokenizer("tokenizer_json", "gemma4_json", "absent"),), embed="large",
             drop=("rope_freqs.weight",), vision=Vision(frozenset({"gemma4v"}), optional=True)),
    # the vision tower is optional: text-only workflows don't need the mmproj
    TextArch(("qwen35",), QWEN35_SD_MAP, embed="large", fixups=("qwen35",),
             vision=Vision(frozenset({"qwen3vl_merger"}), optional=True)),
    # Lens's text encoder reads hidden states: the output head (1 GB) is left out
    TextArch(("gpt-oss",), GPT_OSS_SD_MAP, tokenizers=(Tokenizer("tokenizer_json", "gpt_oss_json", "absent"),), embed="large",
             drop=("output.weight",), fixups=("gpt_oss",)),
)
_BY_ARCH = {a: t for t in TEXT_ARCHS for a in t.archs}

# text archs accepted without a key mapping (their tensor names are loaded as they are, with a warning)
UNMAPPED_TEXT_ARCHS = {"qwen3next", "t5gemma"}
TXT_ARCH_LIST = set(_BY_ARCH) | UNMAPPED_TEXT_ARCHS
# llama.cpp mmproj projector types accepted per text encoder arch
MMPROJ_PROJECTORS = {a: set(t.vision.projectors) for t in TEXT_ARCHS if t.vision is not None for a in t.archs}
# text encoders that are mostly used for text only: a missing mmproj is a warning, not an error
OPTIONAL_MMPROJ_ARCHS = {a for t in TEXT_ARCHS if t.vision is not None and t.vision.optional for a in t.archs}


def text_arch(arch):
    """The TextArch for a llama.cpp architecture string, or None."""
    return _BY_ARCH.get(arch)
