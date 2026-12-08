# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
The llama.cpp side of the architecture registry (PLAN.md M12): the image architectures tools/lcpp.patch teaches
llama-quantize, in the patch's order, with their C++ names, and the tensors each keeps in the source precision.
tools/lcpp_patch.py writes the patch from this table and tools/lcpp.patch.in; tests/test_tools.py checks that the
committed patch is what it writes, and that it knows every architecture tools/convert.py writes.

Imports nothing.
"""
from typing import NamedTuple


class Rules(NamedTuple):
    """Tensors kept in the source precision: names containing one of `keep`, names equal to one of `exact`."""
    keep: tuple
    exact: tuple = ()


# Lists the patch defines once and shares between architectures (by name)
KEEP_LISTS = {
    "keep_flux": ("txt_in.", "img_in.", "time_in.", "vector_in.", "guidance_in.", "final_layer."),
    # every architecture without rules of its own; the rows are the patch's lines
    "keep_generic": (
        ("img_in.", "txt_in.", "time_in.", "vector_in.", "guidance_in.", "final_layer."),
        ("x_embedder.", "t_embedder.", "y_embedder.", "p_embedder.", "pos_embed", "patch_embed"),
        ("patchify_proj.", "_patch_proj.", "proj_out.", "norm_out.", "time_text_embed.", "time_embed"),
        ("adaln_single.", "caption_projection.", "cap_embedder.", "distilled_guidance_layer."),
        ("time_projection.", "text_embedding.", "modulation", "scale_shift_table", "txt_norm."),
        ("nerf_", "t_block.", "adaln_t_table", "embed_image_indicator", "txtfusion."),
        ("text_fusion.", "genre_embedder."),
    ),
}
GENERIC = "keep_generic"

_SD = Rules(("class_embedding.", "time_embedding.", "add_embedding.", "time_embed.", "label_emb.", "conv_in.", "conv_out."),
            ("input_blocks.0.0.weight", "out.2.weight"))

# (arch string as tools/convert.py writes it, C++ enum suffix LLM_ARCH_<suffix>, rules: a Rules or a KEEP_LISTS name)
ARCHS = (
    ("flux", "FLUX", "keep_flux"),
    ("sd1", "SD1", _SD),
    ("sdxl", "SDXL", _SD),
    ("sd3", "SD3", Rules(("final_layer.", "time_text_embed.", "context_embedder.", "t_embedder.", "y_embedder.", "x_embedder."),
                         ("proj_out.weight", "pos_embed"))),
    ("aura", "AURA", Rules(("t_embedder.", "init_x_linear."),
                           ("modF.1.weight", "cond_seq_linear.weight", "final_linear.weight", "positional_encoding", "register_tokens"))),
    ("ltxv", "LTXV", Rules(("adaln_single.", "caption_projection.", "patchify_proj.", "proj_out.", "scale_shift_table"))),
    ("hyvid", "HYVID", "keep_flux"),
    ("wan", "WAN", Rules(("modulation.", "patch_embedding.", "text_embedding.", "time_projection.", "time_embedding.", "img_emb.", "head."))),
    ("hidream", "HIDREAM", Rules(("p_embedder.", "t_embedder.", "x_embedder.", "final_layer.", ".ff_i.gate.weight", "caption_projection."))),
    ("cosmos", "COSMOS", Rules(("p_embedder.", "t_embedder.", "t_embedding_norm.", "x_embedder.", "pos_embedder.", "final_layer."))),
    ("lumina2", "LUMINA2", Rules(("t_embedder.", "x_embedder.", "final_layer.", "cap_embedder.", "context_refiner.", "noise_refiner."))),
    ("flux2", "FLUX2", GENERIC),
    ("flux3", "FLUX3", GENERIC),
    ("chroma", "CHROMA", GENERIC),
    ("hidream_o1", "HIDREAM_O1", GENERIC),
    ("qwen_image", "QWEN_IMAGE", GENERIC),
    ("qwen_image21", "QWEN_IMAGE21", GENERIC),
    ("minimax", "MINIMAX", GENERIC),
    ("ideogram4", "IDEOGRAM4", GENERIC),
    ("krea2", "KREA2", GENERIC),
    ("mochi", "MOCHI", GENERIC),
    ("pixart", "PIXART", GENERIC),
    ("hydit", "HYDIT", GENERIC),
    ("kandinsky5", "KANDINSKY5", GENERIC),
    ("boogu", "BOOGU", GENERIC),
    ("omnigen2", "OMNIGEN2", GENERIC),
    ("moss_image", "MOSS_IMAGE", GENERIC),
    ("ace", "ACE", GENERIC),
    ("ernie", "ERNIE_IMAGE", GENERIC),  # not ERNIE: llama.cpp has text Ernie archs
    ("comfy_dit", "COMFY_DIT", GENERIC),  # convert.py --arch comfy_dit, for models without a fingerprint
)

ARCH_NAMES = tuple(a for a, _, _ in ARCHS)
