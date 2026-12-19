# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
# Modified by ComfyUI-GGUF-Next: more architecture fingerprints, --arch override; moved here from tools/convert.py
"""
Diffusion model architectures (PLAN.md §4.9, M10): the fingerprints tools/convert.py writes the GGUF architecture
string from, and that the loader reads it back with when a file has none (stable-diffusion.cpp and other converters).
One list for both. A template also says what conversion keeps in high precision, ignores or refuses.

Imports neither ComfyUI nor the root modules.
"""
import logging
import os

import torch

# Architectures we know load correctly. Diffusion models are detected by ComfyUI itself from the tensor names, so
# unknown arch strings are accepted with a warning instead of being rejected outright (this is what makes new models
# "just work").
IMG_ARCH_LIST = {
    "flux", "flux2", "flux3", "chroma", "chroma_radiance", "sd1", "sd2", "sdxl", "sd3", "aura",
    "hidream", "hidream_o1", "cosmos", "cosmos_predict2", "anima", "ltxv", "ltxav", "hyvid",
    "hunyuan_video", "hunyuan_video15", "hunyuan_image", "hydit", "wan", "wan2.1", "wan22",
    "lumina2", "zimage", "ming_image", "qwen_image", "qwen_image21", "ideogram4", "krea2",
    "minimax", "minimax_h3", "mochi", "pixart", "cogvideox", "kandinsky5", "omnigen2", "boogu",
    "longcat_image", "ernie", "ace", "ace15", "lens", "pixeldit", "mage_flow", "moss_image",
    "joyimage", "seedvr2", "sensenova", "trellis2", "hunyuan3d", "stable_audio", "stable_cascade",
    "comfy_dit", # generic arch written by `convert.py --arch comfy_dit`
}


class ModelTemplate:
    arch = "invalid"  # string describing architecture
    shape_fix = False # whether to reshape tensors
    keys_detect = []  # list of lists to match in state dict
    keys_banned = []  # list of keys that should mark model as invalid for conversion
    keys_hiprec = []  # list of keys that need to be kept in fp32 for some reason
    keys_ignore = []  # list of strings to ignore keys by when found

    def handle_nd_tensor(self, key, data):
        raise NotImplementedError(f"Tensor detected that exceeds dims supported by C++ code! ({key} @ {data.shape})")

class ModelFlux(ModelTemplate):
    arch = "flux"
    keys_detect = [
        ("transformer_blocks.0.attn.norm_added_k.weight",),
        ("double_blocks.0.img_attn.proj.weight",),
    ]
    keys_banned = ["transformer_blocks.0.attn.norm_added_k.weight",]

class ModelSD3(ModelTemplate):
    arch = "sd3"
    keys_detect = [
        ("transformer_blocks.0.attn.add_q_proj.weight",),
        ("joint_blocks.0.x_block.attn.qkv.weight",),
    ]
    keys_banned = ["transformer_blocks.0.attn.add_q_proj.weight",]

class ModelAura(ModelTemplate):
    arch = "aura"
    keys_detect = [
        ("double_layers.3.modX.1.weight",),
        ("joint_transformer_blocks.3.ff_context.out_projection.weight",),
    ]
    keys_banned = ["joint_transformer_blocks.3.ff_context.out_projection.weight",]

class ModelHiDream(ModelTemplate):
    arch = "hidream"
    keys_detect = [
        (
            "caption_projection.0.linear.weight",
            "double_stream_blocks.0.block.ff_i.shared_experts.w3.weight"
        )
    ]
    keys_hiprec = [
        # nn.parameter, can't load from BF16 ver
        ".ff_i.gate.weight",
        "img_emb.emb_pos"
    ]

class CosmosPredict2(ModelTemplate):
    arch = "cosmos"
    keys_detect = [
        (
            "blocks.0.mlp.layer1.weight",
            "blocks.0.adaln_modulation_cross_attn.1.weight",
        )
    ]
    keys_hiprec = ["pos_embedder"]
    keys_ignore = ["_extra_state", "accum_"]

class ModelHyVid(ModelTemplate):
    arch = "hyvid"
    keys_detect = [
        (
            "double_blocks.0.img_attn_proj.weight",
            "txt_in.individual_token_refiner.blocks.1.self_attn_qkv.weight",
        )
    ]

    def handle_nd_tensor(self, key, data):
        # hacky but don't have any better ideas
        path = f"./fix_5d_tensors_{self.arch}.safetensors" # TODO: somehow get a path here??
        if os.path.isfile(path):
            raise RuntimeError(f"5D tensor fix file already exists! {path}")
        from safetensors.torch import save_file
        from tqdm import tqdm
        fsd = {key: torch.from_numpy(data)}
        tqdm.write(f"5D key found in state dict! Manual fix required! - {key} {data.shape}")
        save_file(fsd, path)

class ModelWan(ModelHyVid):
    arch = "wan"
    keys_detect = [
        (
            "blocks.0.self_attn.norm_q.weight",
            "text_embedding.2.weight",
            "head.modulation",
        )
    ]
    keys_hiprec = [
        ".modulation" # nn.parameter, can't load from BF16 ver
    ]

class ModelLTXV(ModelTemplate):
    arch = "ltxv"
    keys_detect = [
        (
            "adaln_single.emb.timestep_embedder.linear_2.weight",
            "transformer_blocks.27.scale_shift_table",
            "caption_projection.linear_2.weight",
        )
    ]
    keys_hiprec = [
        "scale_shift_table" # nn.parameter, can't load from BF16 base quant
    ]

class ModelSDXL(ModelTemplate):
    arch = "sdxl"
    shape_fix = True
    keys_detect = [
        ("down_blocks.0.downsamplers.0.conv.weight", "add_embedding.linear_1.weight",),
        (
            "input_blocks.3.0.op.weight", "input_blocks.6.0.op.weight",
            "output_blocks.2.2.conv.weight", "output_blocks.5.2.conv.weight",
        ), # Non-diffusers
        ("label_emb.0.0.weight",),
    ]

class ModelSD1(ModelTemplate):
    arch = "sd1"
    shape_fix = True
    keys_detect = [
        ("down_blocks.0.downsamplers.0.conv.weight",),
        (
            "input_blocks.3.0.op.weight", "input_blocks.6.0.op.weight", "input_blocks.9.0.op.weight",
            "output_blocks.2.1.conv.weight", "output_blocks.5.2.conv.weight", "output_blocks.8.2.conv.weight"
        ), # Non-diffusers
    ]

class ModelLumina2(ModelTemplate):
    arch = "lumina2"
    keys_detect = [
        ("cap_embedder.1.weight", "context_refiner.0.attention.qkv.weight")
    ]

# --- ComfyUI-GGUF-Next additions ---
# Fingerprints follow comfy/model_detection.py (reference / non-diffusers key names).
# The arch string mostly matters for logging; ComfyUI detects the model from the keys.

def _simple_arch(name, detect, hiprec=(), ignore=(), banned=(), base=ModelTemplate):
    return type(f"Model_{name}", (base,), {
        "arch": name,
        "keys_detect": list(detect),
        "keys_hiprec": list(hiprec),
        "keys_ignore": list(ignore),
        "keys_banned": list(banned),
    })

ModelFlux3 = _simple_arch("flux3", [("content_mode_blocks.image.0.attn_out.weight", "single_stream_modulations.txt.lin.weight")])
ModelFlux2 = _simple_arch("flux2", [("double_stream_modulation_img.lin.weight", "double_blocks.0.img_attn.proj.weight")])
ModelChroma = _simple_arch("chroma", [
    ("distilled_guidance_layer.norms.0.scale", "double_blocks.0.img_attn.proj.weight"),
    ("distilled_guidance_layer.norms.0.weight", "double_blocks.0.img_attn.proj.weight"),
    ("distilled_guidance_layer.0.norms.0.scale", "double_blocks.0.img_attn.proj.weight"),
])
ModelHiDreamO1 = _simple_arch("hidream_o1", [("t_embedder1.mlp.0.weight", "x_embedder.proj1.weight")])
ModelQwenImage = _simple_arch("qwen_image", [("txt_norm.weight", "transformer_blocks.0.img_mod.1.weight")])
ModelIdeogram4 = _simple_arch("ideogram4", [("embed_image_indicator.weight",)])
ModelKrea2 = _simple_arch("krea2", [("txtfusion.projector.weight",), ("text_fusion.projector.weight",)])
ModelMiniMax = _simple_arch("minimax", [("video_patch_proj.weight", "audio_patch_proj.weight")], hiprec=["adaln_t_table"])
QwenImage21 = _simple_arch("qwen_image21", [("txt_in.text_norm.weight",)])
# LTX-2 audio/video: written as "ltxv" so the patched llama.cpp applies the LTXV rules (they also match audio_*)
ModelLTXAV = _simple_arch("ltxv", [("adaln_single.emb.timestep_embedder.linear_2.weight", "audio_adaln_single.linear.weight")],
                          hiprec=["scale_shift_table"])
ModelMochi = _simple_arch("mochi", [("t5_yproj.weight",)])
ModelPixArt = _simple_arch("pixart", [("t_block.1.weight", "y_embedder.y_proj.fc1.weight")])
ModelHyDiT = _simple_arch("hydit", [("mlp_t5.0.weight",)])
ModelKandinsky5 = _simple_arch("kandinsky5", [("visual_transformer_blocks.0.cross_attention.key_norm.weight",)])
ModelBoogu = _simple_arch("boogu", [("double_stream_layers.0.img_instruct_attn.processor.img_to_q.weight",)])
ModelOmnigen2 = _simple_arch("omnigen2", [("time_caption_embed.timestep_embedder.linear_1.bias",)])
ModelMossImage = _simple_arch("moss_image", [("shared_block_modulation.weight", "layers.0.proj.ffn_up_gate.weight")])
ModelACE = _simple_arch("ace", [("genre_embedder.weight",)])
ModelErnie = _simple_arch("ernie", [("layers.0.mlp.linear_fc2.weight",)])

# order matters: more specific fingerprints first
arch_list = [ModelFlux3, ModelFlux2, ModelChroma, ModelFlux, ModelSD3, ModelAura, ModelHiDreamO1, ModelHiDream,
             CosmosPredict2, ModelMiniMax, ModelLTXAV, ModelLTXV, ModelHyVid, ModelWan, ModelSDXL, ModelSD1,
             ModelLumina2, ModelIdeogram4, ModelKrea2, QwenImage21, ModelQwenImage, ModelMochi, ModelPixArt,
             ModelHyDiT, ModelKandinsky5, ModelBoogu, ModelOmnigen2, ModelMossImage, ModelACE, ModelErnie]

def is_model_arch(model, state_dict):
    # check if model is correct
    matched = False
    invalid = False
    for match_list in model.keys_detect:
        if all(key in state_dict for key in match_list):
            matched = True
            invalid = any(key in state_dict for key in model.keys_banned)
            break
    return matched, invalid

def detect_arch(state_dict, fallback=None):
    model_arch = None
    banned_match = False
    for arch in arch_list:
        matched, invalid = is_model_arch(arch, state_dict)
        if matched:
            if invalid:
                banned_match = True
                continue
            model_arch = arch()
            break
    if model_arch is None and fallback:
        # unknown model: write it anyway, ComfyUI detects the model from the tensor names
        logging.warning(f"Unknown model architecture, using user supplied arch '{fallback}'")
        model_arch = _simple_arch(fallback, [])()
    assert model_arch is not None or not banned_match, "Model architecture not allowed for conversion! (i.e. reference VS diffusers format)"
    assert model_arch is not None, "Unknown model architecture! (use --arch <name> to force one)"
    return model_arch
