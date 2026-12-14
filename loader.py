# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
# Modified by ComfyUI-GGUF-Next: open architecture detection, more text encoders, comfy-layout passthrough,
# own GGUF reader (gguf_next/format/reader.py) opened once per file, architectures declared in gguf_next/arch/
import json
import warnings
import logging
import torch
import re
import os

from .ops import GGMLTensor
from .dequant import is_quantized, dequantize_tensor, dequantize_table, TORCH_NATIVE_DTYPES, INTEGER_QTYPES, INT8_CONVROT, INT4_CONVROT, INT1_CONVROT
from .gguf_next.format import qtypes
from .gguf_next.format.reader import GGUFFile, GGUFValueType
from .gguf_next.mappings import register_mapping

_I8 = qtypes.member("I8")

from .gguf_next.arch.diffusion import IMG_ARCH_LIST, detect_arch
from .gguf_next.arch.text import (LCPP_KEY_MARKERS, LLAMA_LIKE_ARCHS, PERMUTED_QK_ARCHS, GEMMA_ARCHS, VIS_TYPE_LIST, TXT_ARCH_LIST,
                                  T5_SD_MAP, LLAMA_SD_MAP, GEMMA3_SD_MAP, GEMMA2_SD_MAP, GEMMA4_SD_MAP, QWEN35_SD_MAP,
                                  CLIP_VISION_SD_MAP, QWEN3_VISION_SD_MAP, MMPROJ_PROJECTORS, OPTIONAL_MMPROJ_ARCHS, text_arch)

# defined in this module up to 0.1.3: other packs and tools still import them from here
_REEXPORTED = (LLAMA_LIKE_ARCHS, PERMUTED_QK_ARCHS, GEMMA_ARCHS, T5_SD_MAP, LLAMA_SD_MAP, GEMMA3_SD_MAP, GEMMA2_SD_MAP,
               GEMMA4_SD_MAP, QWEN35_SD_MAP)

def open_gguf(path):
    """One open GGUF file (the first part of a split model opens all parts). The helpers below take it, or a
    gguf-py GGUFReader, which other packs (ComfyUI-Trellis2-GGUF) still pass to get_orig_shape."""
    return path if isinstance(path, GGUFFile) else GGUFFile(path)

def get_orig_shape(reader, tensor_name):
    field_key = f"comfy.gguf.orig_shape.{tensor_name}"
    field = reader.get_field(field_key)
    if field is None:
        return None
    # Has original shape metadata, so we try to decode it.
    if len(field.types) != 2 or field.types[0] != GGUFValueType.ARRAY or field.types[1] != GGUFValueType.INT32:
        raise TypeError(f"Bad original shape metadata for {field_key}: Expected ARRAY of INT32, got {field.types}")
    if isinstance(reader, GGUFFile):
        return torch.Size(tuple(int(v) for v in field.numbers()))
    return torch.Size(tuple(int(field.parts[part_idx][0]) for part_idx in field.data))

def get_field(reader, field_name, field_type):
    field = reader.get_field(field_name)
    if field is None:
        return None
    elif field_type == str:
        # extra check here as this is used for checking arch string
        if len(field.types) != 1 or field.types[0] != GGUFValueType.STRING:
            raise TypeError(f"Bad type for GGUF {field_name} key: expected string, got {field.types!r}")
        if isinstance(reader, GGUFFile):
            return field.value()
        return str(field.parts[field.data[-1]], encoding="utf-8")
    elif field_type in [int, float, bool]:
        if isinstance(reader, GGUFFile):
            return field_type(field.numbers()[-1]) # the last element, as gguf-py's field.data[-1]
        return field_type(field.parts[field.data[-1]].item())
    else:
        raise TypeError(f"Unknown field type {field_type}")

def get_list_field(reader, field_name, field_type):
    field = reader.get_field(field_name)
    if field is None:
        return None
    elif field_type == str:
        if isinstance(reader, GGUFFile):
            return tuple(field.strings()) # decoded only now: a tokenizer's 150k-260k strings
        return tuple(str(field.parts[part_idx], encoding="utf-8") for part_idx in field.data)
    elif field_type in [int, float, bool]:
        if isinstance(reader, GGUFFile):
            return tuple(map(field_type, field.numbers()))
        return tuple(field_type(field.parts[part_idx][0]) for part_idx in field.data)
    else:
        raise TypeError(f"Unknown field type {field_type}")

_SCALAR_TYPES = {
    GGUFValueType.UINT8: int, GGUFValueType.INT8: int,
    GGUFValueType.UINT16: int, GGUFValueType.INT16: int,
    GGUFValueType.UINT32: int, GGUFValueType.INT32: int,
    GGUFValueType.UINT64: int, GGUFValueType.INT64: int,
    GGUFValueType.FLOAT32: float, GGUFValueType.FLOAT64: float,
    GGUFValueType.BOOL: bool,
}

def get_gguf_metadata(reader):
    """Extract all simple metadata fields like safetensors"""
    metadata = {}
    ours = isinstance(reader, GGUFFile)
    for field_name in reader.fields:
        try:
            field = reader.get_field(field_name)
            if len(field.types) != 1:  # Simple scalar fields only
                continue
            ftype = field.types[0]
            if ftype == GGUFValueType.STRING:
                metadata[field_name] = field.value() if ours else str(field.parts[field.data[-1]], "utf-8")
            elif ftype in _SCALAR_TYPES:
                metadata[field_name] = _SCALAR_TYPES[ftype](field.value() if ours else field.parts[field.data[-1]].item())
        except Exception:
            continue
    return metadata

COMFY_QUANT_PREFIX = "comfy.gguf.quant."
RAW_BYTE_TENSOR_KEYS = ("tokenizer_json", "spiece_model", "tekken_model") # tokenizer blobs stored as I8

def _plain(t):
    return t.as_subclass(torch.Tensor) if isinstance(t, GGMLTensor) else t

def apply_comfy_quant(reader, state_dict, tensors):
    """
    ComfyUI-native ConvRot weights inside a GGUF (molbal's "*_CR" and "U16G" files). For each
    "comfy.gguf.quant.<tensor>" key the file holds the weight codes as I8 and the scales as a
    separate "<tensor>_scale". They become one quantized tensor that carries its scales:
      int8_tensorwise           Q8_CR      int8 [N, K], F32 scale per row
      int4_cr (w4a4 / w4a8)     Q4_CR(_L)  signed int4 packed [N, K/2], F16 scale per row
      int1_cr (w1a16)           Q1_CR_XL   sign bits packed [N, K/8], F16 scale per row and group
    Other formats stop with a clear error instead of loading raw integers as weights.
    """
    names = {tensor.name: sd_key for sd_key, tensor in tensors}
    counts, unrotated = {}, False
    for field_name in reader.fields:
        if not field_name.startswith(COMFY_QUANT_PREFIX):
            continue
        name = field_name[len(COMFY_QUANT_PREFIX):]
        conf = json.loads(get_field(reader, field_name, str))
        fmt = conf.get("format")
        if fmt in ("int4_compact_gemm", "int4_pytorch"):
            raise NotImplementedError(f"'{fmt}' (Q4_PT) GGUF files are retired by their converter, reconvert them ({name})")
        if fmt not in ("int8_tensorwise", "int4_cr", "int1_cr"):
            raise NotImplementedError(f"ComfyUI-GGUF-Next can't load '{fmt}' tensors yet ({name})")
        w_key, s_key = names.get(name), names.get(f"{name}_scale")
        if w_key not in state_dict or s_key not in state_dict:
            logging.warning(f"ComfyUI-GGUF: missing weight or scale for quantized tensor {name}")
            continue
        weight = _plain(state_dict[w_key])
        if weight.dtype != torch.int8 or weight.ndim != 2:
            raise ValueError(f"Unexpected {fmt} weight for {name}: {weight.dtype} {tuple(weight.shape)}")
        scale = _plain(state_dict.pop(s_key)).float()
        group, quant_group = 0, 0
        if fmt == "int8_tensorwise":
            qtype, shape = INT8_CONVROT, tuple(weight.shape)
            scale = scale.reshape(-1)
            if scale.numel() not in (1, shape[0]):
                raise ValueError(f"Unexpected scale shape for {name}: {scale.numel()} values for {shape[0]} rows")
            if conf.get("convrot"):
                if not conf.get("weight_rotated", False):
                    unrotated = True # converter didn't rotate the weights: read them as plain INT8
                elif shape[1] % int(conf.get("convrot_groupsize", 256)) == 0:
                    group = int(conf.get("convrot_groupsize", 256))
        else:
            shape = tuple(int(v) for v in conf.get("orig_shape", ()))
            group = int(conf.get("convrot_groupsize", 256))
            if len(shape) != 2 or shape[1] % group:
                raise ValueError(f"Invalid {fmt} shape/group metadata for {name}: {shape} / {group}")
            if fmt == "int4_cr":
                if conf.get("backing") not in ("w4a4", "w4a8"):
                    raise NotImplementedError(f"Unsupported Q4_CR backing {conf.get('backing')!r} for {name}")
                qtype, packed, scale_numel = INT4_CONVROT, (shape[0], shape[1] // 2), shape[0]
            else:
                if conf.get("backing") != "w1a16":
                    raise NotImplementedError(f"Unsupported Q1_CR backing {conf.get('backing')!r} for {name}")
                quant_group = int(conf.get("quant_group_size", 64))
                if quant_group % 8 or shape[1] % quant_group:
                    raise ValueError(f"Invalid Q1_CR group size {quant_group} for {name} {shape}")
                qtype, packed, scale_numel = INT1_CONVROT, (shape[0], shape[1] // 8), shape[0] * (shape[1] // quant_group)
            if tuple(weight.shape) != packed or scale.numel() != scale_numel:
                raise ValueError(f"Unexpected {fmt} storage for {name}: {tuple(weight.shape)} / {scale.numel()} scales")
            scale = scale.reshape(-1)
        q = GGMLTensor(weight, tensor_type=qtype, tensor_shape=torch.Size(shape))
        q.comfy_scale = scale
        q.convrot_groupsize = group
        q.comfy_quant_group = quant_group
        state_dict[w_key] = q
        counts[qtype.name] = counts.get(qtype.name, 0) + 1
    if unrotated:
        logging.warning("ComfyUI-GGUF: this GGUF marks ConvRot without pre-rotated weights, reading them as plain INT8")
    if counts:
        logging.info("ComfyUI-GGUF: ConvRot tensors: " + ", ".join(f"{k} ({v})" for k, v in counts.items()))
    return sum(counts.values())

def uses_lcpp_names(keys):
    return any(k.startswith(LCPP_KEY_MARKERS) or ".blk." in k for k in keys)

def gguf_sd_loader(path, handle_prefix="model.diffusion_model.", is_text_model=False):
    """
    Read state dict as fake tensors
    """
    return _sd_loader(open_gguf(path), path, handle_prefix, is_text_model)

def _sd_loader(reader, path, handle_prefix="model.diffusion_model.", is_text_model=False):
    for part in reader.parts: # which tensors view the file (restore on unload, read-ahead)
        register_mapping(part._mm)

    # filter and strip prefix
    has_prefix = False
    if handle_prefix is not None:
        prefix_len = len(handle_prefix)
        tensor_names = set(tensor.name for tensor in reader.tensors)
        has_prefix = any(s.startswith(handle_prefix) for s in tensor_names)

    tensors = []
    for tensor in reader.tensors:
        sd_key = tensor_name = tensor.name
        if has_prefix:
            if not tensor_name.startswith(handle_prefix):
                continue
            sd_key = tensor_name[prefix_len:]
        tensors.append((sd_key, tensor))

    # detect and verify architecture
    compat = None
    arch_str = get_field(reader, "general.architecture", str)
    type_str = get_field(reader, "general.type", str)
    layout = get_field(reader, "comfy.gguf.tensor_name_layout", str)
    if arch_str in [None, "pig", "cow"]:
        if is_text_model:
            if arch_str is None and not uses_lcpp_names(k for k, _ in tensors):
                # raw ComfyUI/HF state dict stored as gguf (e.g. quantized CLIP-L/G, T5)
                compat = "raw"
                arch_str = "comfy_raw"
            else:
                raise ValueError(f"This gguf file is incompatible with llama.cpp!\nConsider using safetensors or a compatible gguf file\n({path})")
        else:
            compat = "sd.cpp" if arch_str is None else arch_str
            try:
                arch_str = detect_arch(set(val[0] for val in tensors)).arch
            except Exception as e:
                # let ComfyUI's own model detection have a go at it
                logging.warning(f"ComfyUI-GGUF: architecture not detected from keys ({e}), deferring to ComfyUI model detection")
                arch_str = "unknown"
    elif is_text_model:
        if arch_str not in TXT_ARCH_LIST and type_str not in VIS_TYPE_LIST:
            if layout == "comfy_state_dict" or not uses_lcpp_names(k for k, _ in tensors):
                logging.warning(f"ComfyUI-GGUF: unknown text architecture {arch_str!r}, loading tensor names as-is")
            else:
                raise ValueError(f"Unexpected text model architecture type in GGUF file: {arch_str!r}")
    else:
        if arch_str in TXT_ARCH_LIST and arch_str not in IMG_ARCH_LIST:
            raise ValueError(f"'{os.path.basename(path)}' is a text encoder ({arch_str}), load it with a CLIP loader instead!")
        if arch_str not in IMG_ARCH_LIST:
            logging.warning(f"ComfyUI-GGUF: unknown architecture {arch_str!r}, deferring to ComfyUI model detection")

    if compat:
        logging.warning(f"Warning: This gguf model file is loaded in compatibility mode '{compat}' [arch:{arch_str}]")

    # main loading loop
    state_dict = {}
    qtype_dict = {}
    for sd_key, tensor in tensors:
        tensor_name = tensor.name
        # torch_tensor = torch.from_numpy(tensor.data) # mmap

        # NOTE: line above replaced with this block to avoid persistent numpy warning about mmap
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            torch_tensor = torch.from_numpy(tensor.data) # mmap

        shape = get_orig_shape(reader, tensor_name)
        if shape is None:
            shape = torch.Size(tuple(int(v) for v in reversed(tensor.shape)))
            # Workaround for stable-diffusion.cpp SDXL detection.
            if compat == "sd.cpp" and arch_str == "sdxl":
                if any([tensor_name.endswith(x) for x in (".proj_in.weight", ".proj_out.weight")]):
                    while len(shape) > 2 and shape[-1] == 1:
                        shape = shape[:-1]

        # add to state dict (view(tuple(shape)), not view(*shape): a 0-d tensor's empty shape is no argument at all)
        if tensor.tensor_type in INTEGER_QTYPES:
            # integer payloads (tokenizer blobs, index tables) - plain tensors, never dequantized
            state_dict[sd_key] = torch_tensor.view(TORCH_NATIVE_DTYPES[tensor.tensor_type]).view(tuple(shape))
            if sd_key in RAW_BYTE_TENSOR_KEYS and tensor.tensor_type == _I8 and len(shape) == 1:
                # GGUF has no U8 type: byte blobs come as I8, ComfyUI expects uint8
                state_dict[sd_key] = state_dict[sd_key].view(torch.uint8)
        else:
            if tensor.tensor_type in TORCH_NATIVE_DTYPES:
                torch_tensor = torch_tensor.view(TORCH_NATIVE_DTYPES[tensor.tensor_type]).view(tuple(shape))
            state_dict[sd_key] = GGMLTensor(torch_tensor, tensor_type=tensor.tensor_type, tensor_shape=shape)

            # 1D tensors shouldn't be quantized - this is a fix for BF16 and for
            # converters (sd.cpp & co) that quantize 1D norm weights / scalars
            if len(shape) <= 1 and is_quantized(state_dict[sd_key]):
                state_dict[sd_key] = dequantize_tensor(state_dict[sd_key], dtype=torch.float32)

        # keep track of loaded tensor types
        tensor_type_str = getattr(tensor.tensor_type, "name", repr(tensor.tensor_type))
        qtype_dict[tensor_type_str] = qtype_dict.get(tensor_type_str, 0) + 1

    apply_comfy_quant(reader, state_dict, tensors)

    # print loaded tensor type counts
    logging.info("gguf qtypes: " + ", ".join(f"{k} ({v})" for k, v in qtype_dict.items()))

    # mark largest tensor for vram estimation
    qsd = {k:v for k,v in state_dict.items() if is_quantized(v)}
    if len(qsd) > 0:
        max_key = max(qsd.keys(), key=lambda k: qsd[k].numel())
        state_dict[max_key].is_largest_weight = True

    # extra info to return
    extra = {
        "arch_str": arch_str,
        "compat": compat,
        "qtypes": qtype_dict,
        "metadata": get_gguf_metadata(reader)
    }
    return (state_dict, extra)

def qwen3vl_detection_markers(sd):
    """Placeholder visual tensors so ComfyUI detects a Qwen3-VL text encoder whose mmproj is missing.
    Shapes match ComfyUI's vision config: 1024-wide vision for the 2B/4B, 1152 for the 8B/32B."""
    lm_hidden = int(sd["model.layers.0.input_layernorm.weight"].shape[0])
    merge_dim = (1024 if lm_hidden in (2048, 2560) else 1152) * 4 # spatial merge 2x2
    if lm_hidden == 5120: # MiniMax H3's truncated 32B encoder is detected by an unprefixed key + layer 49
        return {"visual.deepstack_merger_list.0.norm.weight": torch.zeros(merge_dim)}
    return {"model.visual.deepstack_merger_list.0.norm.weight": torch.zeros(merge_dim),
            "model.visual.merger.linear_fc2.weight": torch.zeros(lm_hidden, merge_dim)}

# Gemma 4's own tokenizer.json (ComfyUI ships none, so it's rebuilt from the GGUF vocab and merges).
GEMMA4_SPECIAL_TOKENS = (
    "<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>",
    "<|tool_response>", "<tool_response|>", '<|"|>', "<|think|>", "<|channel>", "<channel|>", "<|turn>",
    "<turn|>", "<|image>", "<|audio>", "<|image|>", "<|audio|>", "<image|>", "<audio|>", "<|video|>",
)

def gemma4_tokenizer_json(tokens, merges, token_types):
    """HF tokenizers JSON with the same normalizer, pre-tokenizer, decoder and BPE flags as Gemma 4's
    official tokenizer.json; special tokens are the control tokens plus Gemma 4's own special set."""
    if not tokens or not merges:
        raise ValueError("Gemma 4 GGUF has no tokenizer vocab/merges")
    special = set(GEMMA4_SPECIAL_TOKENS)
    types = token_types or ()
    added = [
        {"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
        for i, t in enumerate(tokens) if t in special or (i < len(types) and types[i] == 3)
    ]
    data = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
        "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False},
        "post_processor": {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}],
                           "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
                           "special_tokens": {}},
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}]},
        "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": True, "byte_fallback": True, "ignore_merges": False,
                  "vocab": {t: i for i, t in enumerate(tokens)},
                  "merges": [m.split(" ", 1) for m in merges]},
    }
    return _byte_tensor(json.dumps(data, ensure_ascii=False).encode("utf-8"))

# GPT-OSS's tokenizer.json (o200k_harmony), as ComfyUI's Lens text encoder file embeds it: byte-level BPE whose vocab,
# merges and special tokens the GGUF holds (normal tokens, merges, control tokens; the unused [PAD] slots are left
# out), with the o200k pre-tokenizer llama.cpp calls "gpt-4o".
O200K_PATTERN = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"

def gpt_oss_tokenizer_json(tokens, merges, token_types, pre=None):
    if not tokens or not merges or not token_types:
        raise ValueError("GPT-OSS GGUF has no tokenizer vocab/merges")
    if pre not in (None, "gpt-4o"):
        raise ValueError(f"GPT-OSS GGUF with pre-tokenizer {pre!r}, expected 'gpt-4o'")
    data = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True}
                         for i, (t, kind) in enumerate(zip(tokens, token_types)) if kind == 3],
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": O200K_PATTERN}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                  "vocab": {t: i for i, (t, kind) in enumerate(zip(tokens, token_types)) if kind == 1},
                  "merges": [m.split(" ", 1) for m in merges]},
    }
    return _byte_tensor(json.dumps(data, ensure_ascii=False).encode("utf-8"))

def gguf_gpt_oss_tokenizer_loader(path):
    logging.info("Recreating the GPT-OSS tokenizer from GGUF metadata...")
    reader = open_gguf(path)
    return gpt_oss_tokenizer_json(get_list_field(reader, "tokenizer.ggml.tokens", str),
                                  get_list_field(reader, "tokenizer.ggml.merges", str),
                                  get_list_field(reader, "tokenizer.ggml.token_type", int),
                                  pre=get_field(reader, "tokenizer.ggml.pre", str))

def _byte_tensor(data):
    """The bytes as a uint8 tensor: torch.ByteTensor(list(data)) without a Python int per byte (a Gemma 4
    tokenizer.json is ~30 MB)."""
    if not data:
        return torch.ByteTensor([])
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).clone()

def gguf_gemma4_tokenizer_loader(path):
    logging.info("Recreating the Gemma 4 tokenizer from GGUF metadata...")
    reader = open_gguf(path)
    out = gemma4_tokenizer_json(
        get_list_field(reader, "tokenizer.ggml.tokens", str),
        get_list_field(reader, "tokenizer.ggml.merges", str),
        get_list_field(reader, "tokenizer.ggml.token_type", int),
    )
    del reader
    return out

def sd_map_replace(raw_sd, key_map):
    sd = {}
    for k,v in raw_sd.items():
        for s,d in key_map.items():
            k = k.replace(s,d)
        sd[k] = v
    return sd

def llama_permute(raw_sd, n_head, n_head_kv):
    # Reverse version of LlamaModel.permute in llama.cpp convert script
    # NOTE: works directly on quantized data too - rows are independent blocks
    sd = {}
    permute = lambda x,h: x.reshape(h, x.shape[0] // h // 2, 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)
    for k,v in raw_sd.items():
        if k.endswith(("q_proj.weight", "q_proj.bias")):
            v.data = permute(v.data, n_head)
        if k.endswith(("k_proj.weight", "k_proj.bias")):
            v.data = permute(v.data, n_head_kv)
        sd[k] = v
    return sd

def gemma_norm_corrections(sd):
    # Reverse change from Gemma{2,3}Model modify_tensors in llama.cpp convert script (norm + 1)
    norm_patterns = [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "model.norm.weight"
    ]
    for key in list(sd.keys()):
        if any(p in key for p in norm_patterns):
            if is_quantized(sd[key]):
                sd[key] = dequantize_tensor(sd[key], dtype=torch.float32) - 1.0
            else:
                sd[key] = sd[key].float() - 1.0
    return sd

gemma3_norm_corrections = gemma_norm_corrections # backwards compat alias

def qwen35_permute(tensor, n_head, n_head_kv, dim=0, qk_rows=0):
    # undo llama.cpp's reordering of the linear-attention value heads (grouped -> interleaved)
    quantized = is_quantized(tensor)
    shape = tensor.shape
    # row permutations keep whole quant blocks together; column permutations would split them
    if quantized and dim == 1:
        tensor = dequantize_tensor(tensor, dtype=torch.float16)
        quantized = False
    data = torch.Tensor(tensor)
    qk = data[:qk_rows]
    if qk_rows:
        data = data[qk_rows:]
    data = data.unflatten(dim, (n_head // n_head_kv, n_head_kv, -1)).transpose(dim, dim + 1).reshape(data.shape)
    if qk_rows:
        data = torch.cat((qk, data), dim=0)
    if quantized:
        return GGMLTensor(data, tensor_type=tensor.tensor_type, tensor_shape=shape)
    return data

def qwen35_corrections(sd):
    # Reverse llama.cpp's Qwen3.5 conversion: norm weights stored as w+1, A_log stored as -exp(A_log),
    # value-head order, and the depthwise conv1d kernel shape. Ported from leejet/ComfyUI-GGUF (Apache-2.0).
    prefix = "model.language_model.layers.0.linear_attn."
    n_head = sd[prefix + "A_log"].shape[0]
    value_dim = sd[prefix + "in_proj_z.weight"].shape[0]
    qk_rows = sd[prefix + "in_proj_qkv.weight"].shape[0] - value_dim
    n_head_kv = qk_rows // 2 // (value_dim // n_head)
    norm_suffixes = ("input_layernorm.weight", "post_attention_layernorm.weight",
                     "self_attn.q_norm.weight", "self_attn.k_norm.weight", "model.language_model.norm.weight")
    for key, value in sd.items():
        if key.endswith(norm_suffixes):
            value = torch.Tensor(dequantize_tensor(value, dtype=torch.float32)) - 1.0
        elif key.endswith(".linear_attn.A_log"):
            value = (-torch.Tensor(dequantize_tensor(value, dtype=torch.float32))).log()
        if n_head != n_head_kv:
            if key.endswith((".linear_attn.in_proj_qkv.weight", ".linear_attn.conv1d.weight")):
                value = qwen35_permute(value, n_head, n_head_kv, qk_rows=qk_rows)
            elif key.endswith((".linear_attn.in_proj_z.weight", ".linear_attn.in_proj_a.weight",
                               ".linear_attn.in_proj_b.weight", ".linear_attn.A_log", ".linear_attn.dt_bias")):
                value = qwen35_permute(value, n_head, n_head_kv)
            elif key.endswith(".linear_attn.out_proj.weight"):
                value = qwen35_permute(value, n_head, n_head_kv, dim=1)
        if key.endswith(".linear_attn.conv1d.weight"):
            value = torch.Tensor(dequantize_tensor(value, dtype=torch.float32)).unsqueeze(1)
        sd[key] = value
    return sd

def gpt_oss_corrections(sd):
    # llama.cpp's GptOssModel split the interleaved gate_up expert bank into gate (even rows) and up (odd rows). The
    # weights stay two banks (GGMLOps.MoEExperts weight / weight_odd, no copy); the biases go back to one, interleaved.
    for key in [k for k in sd if k.endswith(".mlp.experts.gate_up_proj.bias_odd")]:
        up = _plain(sd.pop(key)).float()
        gate_key = key[:-len("_odd")]
        gate = _plain(sd[gate_key]).float()
        sd[gate_key] = torch.stack((gate, up), dim=-1).reshape(gate.shape[0], -1)
    return sd

def strip_quant_suffix(name):
    pattern = r"[-_.]?(?:ud-)?i?q[0-9]_[a-z0-9_\-]{1,8}$"
    match = re.search(pattern, name, re.IGNORECASE)
    if match:
        name = name[:match.start()]
    for suffix in ("-f16", "-bf16", "-f32", ".f16", ".bf16", "_f16", "_bf16"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    return name

def _mmproj_projector(path):
    return _mmproj_info(path)[0]

def _mmproj_info(path):
    """(projector type, projection width) of an mmproj file, None where unknown."""
    try:
        reader = open_gguf(path)
        # files with vision and audio towers name each tower's projector (Gemma 4: clip.vision.projector_type)
        projector = get_field(reader, "clip.projector_type", str) or get_field(reader, "clip.vision.projector_type", str)
        return projector, get_field(reader, "clip.vision.projection_dim", int)
    except Exception:
        return None, None

def find_mmproj(path, expected_projectors=None, expected_dim=None):
    # get name to match w/o quant suffix
    tenc_fname = os.path.basename(path)
    tenc = os.path.splitext(tenc_fname)[0].lower()
    tenc = strip_quant_suffix(tenc)

    # try and find matching mmproj
    candidates = []
    target = []
    root = os.path.dirname(path)
    for fname in sorted(os.listdir(root)):
        name, ext = os.path.splitext(fname)
        if ext.lower() != ".gguf" or "mmproj" not in name.lower():
            continue
        candidates.append(fname)
        if tenc in name.lower():
            target.append(fname)

    # names don't line up (renamed files): fall back to the only mmproj in the folder,
    # but only if it is the right kind of projector for this text encoder, and of its size (a folder holding two
    # sizes of one model, the mmproj of the other: its tower doesn't fit, 0.1.3 failed to load the encoder)
    if len(target) == 0 and len(candidates) == 1:
        projector, dim = _mmproj_info(os.path.join(root, candidates[0]))
        if expected_projectors is not None and projector not in expected_projectors:
            logging.warning(f"Ignoring '{candidates[0]}': projector type {projector!r} doesn't match this text encoder")
        elif expected_dim is not None and dim is not None and dim != expected_dim:
            logging.warning(f"Ignoring '{candidates[0]}': it projects to {dim}, this text encoder is {expected_dim} wide")
        else:
            target = candidates

    if len(target) == 0:
        return None, tenc
    if len(target) > 1:
        logging.error(f"Ambiguous mmproj for text encoder '{tenc_fname}', will use first match.")
    return os.path.join(root, target[0]), tenc

class MissingMmprojError(RuntimeError):
    """An image reached the vision tower of a text encoder that was loaded without its mmproj file."""
    __module__ = "ComfyUI-GGUF-Next" # ComfyUI names the error by its module: not the pack's folder path

# Text encoders loaded without their mmproj: path -> the message of the MissingMmprojError raised when an image
# reaches their vision tower. Filled by gguf_mmproj_loader, used by guard_missing_vision (the CLIP loader nodes).
MISSING_MMPROJ = {}

# the names ComfyUI's text encoders give their vision towers (Qwen2.5-VL, Qwen3-VL, Qwen3.5: visual; Gemma 4: vision_model)
VISION_TOWER_NAMES = ("visual", "vision_model")

def missing_mmproj_message(path, arch, tenc):
    projectors = ", ".join(sorted(MMPROJ_PROJECTORS.get(arch, ()))) or "?"
    return (f"The text encoder '{os.path.basename(path)}' got an image, but it was loaded without its mmproj file, "
            f"so it has no vision tower weights. Put the mmproj GGUF of this model (projector type: {projectors}) "
            f"in the same folder as the text encoder, '{os.path.dirname(path)}', with 'mmproj' and '{tenc}' in "
            f"its name (or as the only mmproj file in that folder), then load the text encoder again (free the "
            f"model cache or restart ComfyUI). Prompts without an image work without the mmproj.")

def guard_missing_vision(paths, model):
    """Make the vision towers of a text encoder loaded without its mmproj raise MissingMmprojError when an image
    reaches them, instead of running on weights that were never loaded. Text-only use is unaffected.
    Returns the number of towers guarded."""
    messages = [MISSING_MMPROJ[p] for p in paths if p in MISSING_MMPROJ]
    if not messages:
        return 0
    message = "\n".join(messages)
    def refuse(module, args):
        raise MissingMmprojError(message)
    towers = [m for name, m in model.named_modules() if name.rsplit(".", 1)[-1] in VISION_TOWER_NAMES]
    for tower in towers:
        tower.register_forward_pre_hook(refuse)
    return len(towers)

def gguf_mmproj_loader(path, arch=None):
    # Reverse version of Qwen2VLVisionModel.modify_tensors
    logging.info("Attempting to find mmproj file for text encoder...")
    try:
        width = get_field(open_gguf(path), f"{arch}.embedding_length", int) if arch else None
    except Exception:
        width = None
    target, tenc = find_mmproj(path, MMPROJ_PROJECTORS.get(arch), expected_dim=width)
    if target is None:
        if arch in OPTIONAL_MMPROJ_ARCHS:
            logging.warning(f"ComfyUI-GGUF: no mmproj for '{os.path.basename(path)}' (matching:'{tenc}'), text works but image inputs won't")
        else:
            logging.error(f"Error: Can't find mmproj file for '{os.path.basename(path)}' (matching:'{tenc}')! Vision input (e.g. Qwen-Image-Edit) will be broken!")
        MISSING_MMPROJ[path] = missing_mmproj_message(path, arch, tenc)
        return {}
    MISSING_MMPROJ.pop(path, None)

    logging.info(f"Using mmproj '{os.path.basename(target)}' for text encoder '{os.path.basename(path)}'.")
    vsd, extra = gguf_sd_loader(target, is_text_model=True)
    if extra["metadata"].get("clip.vision.projector_type") == "gemma4v":
        return gemma4_mmproj_sd(vsd)

    # concat 4D to 5D
    if "v.patch_embd.weight.1" in vsd:
        w1 = dequantize_tensor(vsd.pop("v.patch_embd.weight"), dtype=torch.float32)
        w2 = dequantize_tensor(vsd.pop("v.patch_embd.weight.1"), dtype=torch.float32)
        vsd["v.patch_embd.weight"] = torch.stack([w1, w2], dim=2)

    # run main replacement
    key_map = CLIP_VISION_SD_MAP
    if extra["metadata"].get("clip.projector_type") == "qwen3vl_merger":
        key_map = QWEN3_VISION_SD_MAP.copy()
        deepstack_layers = sorted({int(k.split(".")[2]) for k in vsd if k.startswith("v.deepstack.")})
        for i, layer in enumerate(deepstack_layers):
            for src, dst in (("fc1", "linear_fc1"), ("fc2", "linear_fc2"), ("norm", "norm")):
                key_map[f"v.deepstack.{layer}.{src}."] = f"visual.deepstack_merger_list.{i}.{dst}."
    vsd = sd_map_replace(vsd, key_map)

    # handle split Q/K/V
    if "visual.blocks.0.attn_q.weight" in vsd:
        attns = {}
        # filter out attentions + group
        for k,v in vsd.items():
            if any(x in k for x in ["attn_q", "attn_k", "attn_v"]):
                k_attn, k_name = k.rsplit(".attn_", 1)
                k_attn += ".attn.qkv." + k_name.split(".")[-1]
                if k_attn not in attns:
                    attns[k_attn] = {}
                attns[k_attn][k_name] = dequantize_tensor(
                    v, dtype=(torch.bfloat16 if is_quantized(v) else torch.float16)
                )

        # recombine
        for k,v in attns.items():
            suffix = k.split(".")[-1]
            vsd[k] = torch.cat([
                v[f"q.{suffix}"],
                v[f"k.{suffix}"],
                v[f"v.{suffix}"],
            ], dim=0)
        del attns

        # drop the now merged split tensors
        vsd = {k: v for k, v in vsd.items() if not re.search(r"\.attn_[qkv]\.", k)}

    return vsd

# Gemma 4's vision tower (llama.cpp's "gemma4v" mmproj) -> ComfyUI's names (comfy/text_encoders/gemma4.py), found with
# gguf-py's tensor map: llama.cpp's v.blk.N.* name -> ComfyUI's, in order (substrings of the name after the block number).
# Linears with clip bounds (input_max ...) are ComfyUI ClippedLinears: their weight is .linear.weight. The same files
# hold the audio tower ("gemma4a"); it is left out: mapped the same way, it gave unintelligible audio in ComfyUI while
# llama.cpp understood the same file (M10), and the cause wasn't found.
GEMMA4_VISION_MAP = (
    ("attn_q_norm.", "self_attn.q_norm."), ("attn_k_norm.", "self_attn.k_norm."),
    ("attn_q.", "self_attn.q_proj."), ("attn_k.", "self_attn.k_proj."), ("attn_v.", "self_attn.v_proj."),
    ("attn_out.", "self_attn.o_proj."), ("attn_post_norm.", "post_attention_layernorm."),
    ("ffn_gate.", "mlp.gate_proj."), ("ffn_up.", "mlp.up_proj."), ("ffn_down.", "mlp.down_proj."),
    ("ffn_post_norm.", "post_feedforward_layernorm."), ("ln1.", "input_layernorm."), ("ln2.", "pre_feedforward_layernorm."),
)
GEMMA4_VISION_KEYS = {
    "v.patch_embd.weight": "vision_model.patch_embedder.input_proj.weight",
    "v.position_embd.weight": "vision_model.patch_embedder.position_embedding_table",
    "mm.input_projection.weight": "multi_modal_projector.embedding_projection.weight",
}
_CLIP_BOUNDS = (".input_max", ".input_min", ".output_max", ".output_min")

def gemma4_mmproj_sd(vsd):
    """Reverse llama.cpp's Gemma4VisionAudioModel for the vision tower: names (above); clip bounds stored as [1] are
    scalars again; the patch embedding goes from the conv layout [n, 3, p, p] back to its linear [n, p * p * 3]."""
    clipped = {k[:-len(".input_max")] for k in vsd if k.endswith(".input_max")}
    out, audio = {}, 0
    for k, v in vsd.items():
        if k.startswith(("a.", "mm.a.")):
            audio += 1
            continue
        name = GEMMA4_VISION_KEYS.get(k)
        if name is None:
            m = re.match(r"v\.blk\.(\d+)\.(.+)$", k)
            if m is None:
                logging.warning(f"ComfyUI-GGUF: unknown Gemma 4 mmproj tensor {k}, skipped")
                continue
            block, rest = m.groups()
            for src, dst in GEMMA4_VISION_MAP:
                if rest.startswith(src):
                    rest = dst + rest[len(src):]
                    break
            else:
                logging.warning(f"ComfyUI-GGUF: unknown Gemma 4 mmproj tensor {k}, skipped")
                continue
            if k.rsplit(".", 1)[0] in clipped and k.endswith(".weight"):
                rest = rest[:-len("weight")] + "linear.weight"
            name = f"vision_model.encoder.layers.{block}.{rest}"
        if k.endswith(_CLIP_BOUNDS):
            v = torch.Tensor(dequantize_tensor(v, dtype=torch.float32)).reshape(())
        elif k == "v.patch_embd.weight":
            v = torch.Tensor(dequantize_tensor(v, dtype=torch.float32))
            v = v.permute(0, 2, 3, 1).reshape(v.shape[0], -1)
        out[name] = v
    if audio:
        logging.info(f"ComfyUI-GGUF: the mmproj's audio tower ({audio} tensors) is not loaded: audio inputs aren't supported from GGUF yet")
    return out

def gguf_tokenizer_loader(path, temb_shape):
    # convert gguf tokenizer to spiece
    logging.info("Attempting to recreate sentencepiece tokenizer from GGUF file metadata...")
    try:
        from sentencepiece import sentencepiece_model_pb2 as model
    except ImportError as e:
        raise ImportError("Please make sure sentencepiece and protobuf are installed.\npip install sentencepiece protobuf") from e
    spm = model.ModelProto()

    reader = open_gguf(path)

    if get_field(reader, "tokenizer.ggml.model", str) == "t5":
        if temb_shape == (256384, 4096): # probably UMT5
            spm.trainer_spec.model_type = 1 # Unigram (do we have a T5 w/ BPE?)
        else:
            raise NotImplementedError("Unknown model, can't set tokenizer!")
    else:
        raise NotImplementedError("Unknown model, can't set tokenizer!")

    spm.normalizer_spec.add_dummy_prefix = get_field(reader, "tokenizer.ggml.add_space_prefix", bool)
    spm.normalizer_spec.remove_extra_whitespaces = get_field(reader, "tokenizer.ggml.remove_extra_whitespaces", bool)

    tokens = get_list_field(reader, "tokenizer.ggml.tokens", str)
    scores = get_list_field(reader, "tokenizer.ggml.scores", float)
    toktypes = get_list_field(reader, "tokenizer.ggml.token_type", int)

    for token, score, toktype in zip(tokens, scores, toktypes):
        piece = spm.SentencePiece()
        piece.piece = token
        piece.score = score
        piece.type = toktype
        spm.pieces.append(piece)

    # unsure if any of these are correct
    spm.trainer_spec.byte_fallback = True
    spm.trainer_spec.vocab_size = len(tokens) # split off unused?
    spm.trainer_spec.max_sentence_length = 4096
    spm.trainer_spec.eos_id = get_field(reader, "tokenizer.ggml.eos_token_id", int)
    spm.trainer_spec.pad_id = get_field(reader, "tokenizer.ggml.padding_token_id", int)

    logging.info(f"Created tokenizer with vocab size of {len(spm.pieces)}")
    del reader
    return _byte_tensor(spm.SerializeToString())

def gguf_tekken_tokenizer_loader(path, temb_shape):
    # convert ggml (hf) tokenizer metadata to tekken/comfy data
    logging.info("Attempting to recreate tekken tokenizer from GGUF file metadata...")
    import json
    import base64
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    reader = open_gguf(path)

    model_str = get_field(reader, "tokenizer.ggml.model", str)
    if model_str == "gpt2":
        if temb_shape[0] == 131072: # Mistral Small 3.x (5120) / Ministral 3 (3072)
            data = {
                "config": {"num_vocab_tokens": 150000, "default_vocab_size": 131072},
                "vocab": [],
                "special_tokens": [],
            }
        else:
            raise NotImplementedError("Unknown model, can't set tokenizer!")
    else:
        raise NotImplementedError("Unknown model, can't set tokenizer!")

    tokens = get_list_field(reader, "tokenizer.ggml.tokens", str)
    toktypes = get_list_field(reader, "tokenizer.ggml.token_type", int)

    decoder = {v: k for k, v in bytes_to_unicode().items()}
    for idx, (token, toktype) in enumerate(zip(tokens, toktypes)):
        if toktype == 3:
            data["special_tokens"].append(
                {'rank': idx, 'token_str': token, 'is_control': True}
            )
        else:
            tok = bytes([decoder[char] for char in token])
            data["vocab"].append({
                "rank": len(data["vocab"]),
                "token_bytes": base64.b64encode(tok).decode("ascii"),
                "token_str": tok.decode("utf-8", errors="replace") # ?
            })

    # ComfyUI >= 0.42 parses tekken itself (comfy.text_encoders.bpe_tokenizer.from_tekken_json) and needs
    # this key: vocab ranks start after the specials, which in Mistral's GGUFs are ids 0..N-1.
    n_special = len(data["special_tokens"])
    if [t["rank"] for t in data["special_tokens"]] != list(range(n_special)):
        logging.warning("ComfyUI-GGUF: tekken special tokens are not ids 0..N-1, token ids may be off")
    data["config"]["default_num_special_tokens"] = n_special

    logging.info(f"Created tekken tokenizer with vocab size of {len(data['vocab'])} (+{len(data['special_tokens'])})")
    del reader
    return _byte_tensor(json.dumps(data).encode('utf-8'))

def gguf_gemma_tokenizer_loader(path):
    # Gemma 2 / Gemma 3 sentencepiece (BPE, byte fallback, identity normalizer)
    logging.info("Attempting to recreate sentencepiece tokenizer from GGUF file metadata...")
    try:
        from sentencepiece import sentencepiece_model_pb2 as model
    except ImportError as e:
        raise ImportError("Please install sentencepiece and protobuf.\npip install sentencepiece protobuf") from e
    spm = model.ModelProto()
    reader = open_gguf(path)

    spm.normalizer_spec.name = "identity"
    spm.normalizer_spec.add_dummy_prefix = False
    spm.trainer_spec.model_type = 2
    spm.trainer_spec.input_format = "tsv"
    spm.trainer_spec.byte_fallback = True
    spm.trainer_spec.max_sentence_length = 4192
    spm.trainer_spec.bos_piece = "<bos>"

    tokens = get_list_field(reader, "tokenizer.ggml.tokens", str)
    scores = get_list_field(reader, "tokenizer.ggml.scores", float)
    toktype = get_list_field(reader, "tokenizer.ggml.token_type", int)

    if not tokens or not scores or not toktype:
        raise ValueError("Missing tokenizer metadata")

    for idx in range(len(tokens)):
        piece = spm.SentencePiece()
        piece.piece = tokens[idx]
        if idx == 3:  # UNK position
            piece.type = 2  # UNK Token
            piece.score = 0.0 # UNK Score
        else:
            piece.type = toktype[idx]
            piece.score = scores[idx]
        spm.pieces.append(piece)

    spm.trainer_spec.vocab_size = len(spm.pieces)
    logging.info(f"Created tokenizer with vocab size of {len(spm.pieces)}")

    del reader
    return _byte_tensor(spm.SerializeToString())

gguf_gemma3_tokenizer_loader = gguf_gemma_tokenizer_loader # backwards compat alias

def _head_counts(metadata, arch, default=(32, 8)):
    n_head = metadata.get(f"{arch}.attention.head_count")
    n_head_kv = metadata.get(f"{arch}.attention.head_count_kv", n_head)
    if not n_head:
        return default
    return int(n_head), int(n_head_kv)

def gguf_clip_loader(path):
    reader = open_gguf(path) # opened once: state dict, tokenizer rebuild and metadata
    sd, extra = _sd_loader(reader, path, is_text_model=True)
    arch = extra.get("arch_str", None)
    metadata = extra.get("metadata", {})

    # Files that already store ComfyUI/HF tensor names (e.g. custom Gemma4 / Qwen3.5
    # conversions, quantized CLIP/T5 dumps) are passed through untouched.
    layout = metadata.get("comfy.gguf.tensor_name_layout")
    if layout == "comfy_state_dict" or not uses_lcpp_names(sd.keys()):
        logging.info(f"ComfyUI-GGUF: '{os.path.basename(path)}' uses ComfyUI tensor names, skipping llama.cpp remap [arch:{arch}]")
        # Same policy as below: tied-embedding logits (generate / prompt enhance) read the
        # whole table through comfy's own cast path, so large vocab tables can't stay quantized.
        for k in list(sd.keys()):
            if k.endswith(("embed_tokens.weight", "shared.weight")) and is_quantized(sd[k]) and sd[k].shape[0] >= (64 * 1024):
                logging.warning(f"Dequantizing {k} to prevent runtime OOM.")
                sd[k] = dequantize_table(sd[k], dtype=torch.float16)
        return sd

    spec = text_arch(arch)
    if spec is None:
        logging.warning(f"ComfyUI-GGUF: no llama.cpp key mapping for text architecture {arch!r}, loading tensor names as-is")
        return sd
    return apply_text_arch(spec, arch, reader, path, sd, metadata)

# Tokenizer blobs rebuilt from GGUF metadata (gguf_next/arch/text.py names them): (reader, token table shape) -> tensor
TOKENIZERS = {
    "t5_spiece": lambda reader, shape: gguf_tokenizer_loader(reader, shape),
    "tekken": lambda reader, shape: gguf_tekken_tokenizer_loader(reader, shape),
    "gemma_spiece": lambda reader, shape: gguf_gemma_tokenizer_loader(reader),
    "gemma4_json": lambda reader, shape: gguf_gemma4_tokenizer_loader(reader),
    "gpt_oss_json": lambda reader, shape: gguf_gpt_oss_tokenizer_loader(reader),
}

# What llama.cpp's converters changed in the values, undone after the key mapping: (sd, arch, metadata) -> sd
FIXUPS = {
    "llama_permute": lambda sd, arch, metadata: llama_permute(sd, *_head_counts(metadata, arch)),
    "gemma_norms": lambda sd, arch, metadata: gemma_norm_corrections(sd),
    "qwen35": lambda sd, arch, metadata: qwen35_corrections(sd),
    "gpt_oss": lambda sd, arch, metadata: gpt_oss_corrections(sd),
}

def _token_table_holds(when, shape):
    if shape is None:
        return False
    if when == "umt5":
        return shape == (256384, 4096)
    if when == "large":
        return shape[0] >= (64 * 1024)
    if when == "rows131072":
        return shape[0] >= (64 * 1024) and shape[0] == 131072
    raise ValueError(f"unknown token table condition {when!r}")

def apply_text_arch(spec, arch, reader, path, sd, metadata):
    """A text encoder in llama.cpp's layout as ComfyUI's state dict, by its TextArch (gguf_next/arch/text.py)."""
    temb_key = "token_embd.weight"
    shape = tuple(sd[temb_key].shape) if temb_key in sd else None
    for tok in spec.tokenizers:
        if (tok.key not in sd) if tok.when == "absent" else _token_table_holds(tok.when, shape):
            sd[tok.key] = TOKENIZERS[tok.builder](reader, shape)
    if spec.embed is not None and _token_table_holds(spec.embed, shape):
        # dequantizing token embed here is janky but otherwise we OOM due to tensor being massive.
        logging.warning(f"Dequantizing {temb_key} to prevent runtime OOM.")
        sd[temb_key] = dequantize_table(sd[temb_key], dtype=torch.float16)
    for key in spec.drop:
        sd.pop(key, None)
    if spec.key_map is not None:
        sd = sd_map_replace(sd, spec.key_map)
    for name in spec.fixups:
        sd = FIXUPS[name](sd, arch, metadata)
    if spec.vision is not None:
        vsd = gguf_mmproj_loader(path, arch)
        if not vsd and spec.vision.markers:
            # text-only use works without the mmproj: add the visual tensors ComfyUI detects the encoder by.
            # Follows molbal/ComfyUI-GGUF.
            vsd = qwen3vl_detection_markers(sd)
        elif vsd and metadata.get(f"{arch}.embedding_length") in spec.vision.model_prefix_hidden:
            # ComfyUI expects HF layout (model.visual.*) for the 4B/8B variants and a
            # flat layout (visual.*) for the truncated 32B MiniMax-H3 encoder.
            vsd = {f"model.{k}": v for k, v in vsd.items()}
        sd.update(vsd)
    return sd
