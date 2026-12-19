# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
# Modified by ComfyUI-GGUF-Next: more architecture fingerprints (now gguf_next/arch/diffusion.py), --arch override,
# F32 for bare params; streaming (PLAN.md M12): tensors are read, converted and written one at a time, and tensors
# with more than 4 dims are written as 4 dims with their shape in the metadata (no fix_5d_tensors.py step)
"""
Safetensors / ckpt diffusion model -> F16 / BF16 GGUF, for llama-quantize patched with tools/lcpp.patch.

Only one tensor is in memory at a time: the source is read lazily (safetensors' own reader, a memory-mapped torch
checkpoint), the file's header and tensor list are written first and every tensor's data right after it is converted.
The bytes are those 0.2 M11's converter wrote, which held the whole model in memory twice (tests/test_tools.py checks
it against that converter, kept in tests/reference/convert_m11.py). The one intended difference: a tensor with more
than 4 dims (the 3D patch embedding of Wan and HunyuanVideo) used to be left out of the file and saved to
fix_5d_tensors_<arch>.safetensors, to be put back after quantization with fix_5d_tensors.py; it is now written in
F32 as 4 dims, with its shape under comfy.gguf.orig_shape.<name>, which ComfyUI-GGUF loaders restore. llama-quantize
keeps it as it is (the patch leaves tensors that are not 2D unquantized) and copies the metadata.
"""
import os
import gguf
import pickle
import json
import struct
import torch
import logging
import argparse
import numpy as np
from tqdm import tqdm

QUANTIZATION_THRESHOLD = 1024
REARRANGE_THRESHOLD = 512
MAX_TENSOR_NAME_LENGTH = 127
MAX_TENSOR_DIMS = 4

# The architecture fingerprints live in the pack's registry (gguf_next/arch/diffusion.py), shared with the loader.
try:  # imported as part of the pack
    from ..gguf_next.arch import diffusion as _arch
except ImportError:  # run as a script: the pack's folder on the path
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from gguf_next.arch import diffusion as _arch
ModelTemplate = _arch.ModelTemplate
ModelFlux = _arch.ModelFlux
ModelSD3 = _arch.ModelSD3
ModelAura = _arch.ModelAura
ModelHiDream = _arch.ModelHiDream
CosmosPredict2 = _arch.CosmosPredict2
ModelHyVid = _arch.ModelHyVid
ModelWan = _arch.ModelWan
ModelLTXV = _arch.ModelLTXV
ModelSDXL = _arch.ModelSDXL
ModelSD1 = _arch.ModelSD1
ModelLumina2 = _arch.ModelLumina2
_simple_arch = _arch._simple_arch
ModelFlux3 = _arch.ModelFlux3
ModelFlux2 = _arch.ModelFlux2
ModelChroma = _arch.ModelChroma
ModelHiDreamO1 = _arch.ModelHiDreamO1
ModelQwenImage = _arch.ModelQwenImage
ModelIdeogram4 = _arch.ModelIdeogram4
ModelKrea2 = _arch.ModelKrea2
ModelMiniMax = _arch.ModelMiniMax
QwenImage21 = _arch.QwenImage21
ModelLTXAV = _arch.ModelLTXAV
ModelMochi = _arch.ModelMochi
ModelPixArt = _arch.ModelPixArt
ModelHyDiT = _arch.ModelHyDiT
ModelKandinsky5 = _arch.ModelKandinsky5
ModelBoogu = _arch.ModelBoogu
ModelOmnigen2 = _arch.ModelOmnigen2
ModelMossImage = _arch.ModelMossImage
ModelACE = _arch.ModelACE
ModelErnie = _arch.ModelErnie
arch_list = _arch.arch_list
is_model_arch = _arch.is_model_arch
detect_arch = _arch.detect_arch

FLOAT8 = tuple(getattr(torch, n) for n in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, n))

# Integer (and bool) tensors are written in a GGUF integer type with every value kept; the loaders hand them out as
# plain integer tensors. Before, they went through F16 like a float weight: index tables lost values past 2048 and
# came back as floats. GGUF has no unsigned types: uint8 goes to I16, bool to I8 (0 / 1).
INTEGER_TYPES = {  # torch dtype -> (GGUF type name, torch dtype the values are written in)
    torch.int8: ("I8", torch.int8), torch.int16: ("I16", torch.int16), torch.int32: ("I32", torch.int32),
    torch.int64: ("I64", torch.int64), torch.uint8: ("I16", torch.int16), torch.bool: ("I8", torch.int8),
}
_INTEGER_QTYPES = {gguf.GGMLQuantizationType[name]: dtype for name, dtype in INTEGER_TYPES.values()}
_NUMPY_INT = {torch.int8: np.int8, torch.int16: np.int16, torch.int32: np.int32, torch.int64: np.int64}

def parse_args():
    parser = argparse.ArgumentParser(description="Generate F16 GGUF files from single UNET")
    parser.add_argument("--src", required=True, help="Source model ckpt file.")
    parser.add_argument("--dst", help="Output unet gguf file.")
    parser.add_argument("--arch", default=None, help="Arch string to use if the model isn't auto-detected. Use 'comfy_dit' if you want to quantize the result with the patched llama.cpp (tools/lcpp.patch).")
    args = parser.parse_args()

    if not os.path.isfile(args.src):
        parser.error("No input provided!")

    return args

def strip_prefix(state_dict):
    # prefix for mixed state dict
    prefix = None
    for pfx in ["model.diffusion_model.", "model."]:
        if any([x.startswith(pfx) for x in state_dict.keys()]):
            prefix = pfx
            break

    # prefix for uniform state dict
    if prefix is None:
        for pfx in ["net."]:
            if all([x.startswith(pfx) for x in state_dict.keys()]):
                prefix = pfx
                break

    # strip prefix if found
    if prefix is not None:
        logging.info(f"State dict prefix found: '{prefix}'")
        # only keys that start with the prefix, and only that occurrence removed: "model." also occurs inside other
        # names (cond_stage_model.*, a block's inner_model.*), which a substring test and replace() mangled
        sd = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    else:
        logging.debug("State dict has no prefix")
        sd = state_dict

    return sd

def _load_torch(path, mmap):
    try:
        state_dict = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    except pickle.UnpicklingError as e:
        if "zipfile" not in str(e):
            raise
        # torch 2.16+ reads pre-zipfile checkpoints only with weights_only=False, which can run code from the file
        raise RuntimeError(f"{path} is an old-format PyTorch checkpoint (saved before torch 1.6 or with "
                           f"_use_new_zipfile_serialization=False), which torch {torch.__version__} won't load "
                           "safely. If the file comes from a source you trust, load it with "
                           "torch.load(path, weights_only=False), save it again with torch.save and convert that "
                           "file.") from e
    for subkey in ["model", "module"]:
        if subkey in state_dict:
            state_dict = state_dict[subkey]
            break
    if len(state_dict) < 20:
        raise RuntimeError(f"pt subkey load failed: {state_dict.keys()}")
    return state_dict

def load_state_dict(path):
    """The whole state dict in memory, prefix stripped (what the converter read before M12; kept for scripts)."""
    if any(path.endswith(x) for x in [".ckpt", ".pt", ".bin", ".pth"]):
        state_dict = _load_torch(path, mmap=False)
    else:
        from safetensors.torch import load_file
        state_dict = load_file(path)
    return strip_prefix(state_dict)

SAFETENSORS_DTYPES = {
    "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool,
    "F8_E4M3": getattr(torch, "float8_e4m3fn", None), "F8_E5M2": getattr(torch, "float8_e5m2", None),
}

def _load_file_order(header):
    """Tensor names in the order safetensors.torch.load_file returns them, which was the order of the converter's
    output before M12: their order in the file where load_file reads with get_tensors (safetensors 0.8), by name
    before (keys()). Taken from the header, not the JSON's own key order, which the format doesn't fix."""
    names = [k for k in header if k != "__metadata__"]
    try:
        import inspect
        import safetensors.torch
        if "get_tensors" in inspect.getsource(safetensors.torch.load_file):
            return sorted(names, key=lambda k: tuple(header[k]["data_offsets"]))
    except (ImportError, OSError, TypeError):
        pass
    return sorted(names)

class Source:
    """A checkpoint read one tensor at a time. `tensors`: {name (prefix stripped): (dtype, shape)} in the file's order,
    which is the order the whole-file readers give; read(name) loads that tensor. Use as a context manager."""
    def __init__(self, path):
        self._file = None
        if any(path.endswith(x) for x in [".ckpt", ".pt", ".bin", ".pth"]):
            try:  # a zip checkpoint (torch.save's format since 1.6): its storages are mapped, read when touched
                state_dict = _load_torch(path, mmap=True)
            except RuntimeError as e:
                if "mmap" not in str(e):
                    raise
                state_dict = _load_torch(path, mmap=False)  # an old pickle-only file: loaded whole, as before
            self._handles = strip_prefix(state_dict)  # name -> tensor
            self.tensors = {k: (v.dtype, tuple(v.shape)) for k, v in self._handles.items()}
            self._get = lambda tensor: tensor
        else:
            self._file = open(path, "rb")
            header_len = struct.unpack("<Q", self._file.read(8))[0]
            header = json.loads(self._file.read(header_len).decode("utf-8"))
            self._data_offset = 8 + header_len
            self._handles = strip_prefix({k: k for k in _load_file_order(header)})  # name -> name in the file
            self.tensors = {}
            for k, name in self._handles.items():
                info = header[name]
                self.tensors[k] = (SAFETENSORS_DTYPES.get(info["dtype"]), tuple(int(d) for d in info["shape"]))
            def _read_tensor(name):
                info = header[name]
                start, end = info["data_offsets"]
                self._file.seek(self._data_offset + start)
                raw = self._file.read(end - start)
                dt = SAFETENSORS_DTYPES.get(info["dtype"])
                shape = tuple(int(d) for d in info["shape"])
                if len(raw) == 0:
                    return torch.empty(shape, dtype=dt)
                return torch.frombuffer(bytearray(raw), dtype=dt).reshape(shape)
            self._get = _read_tensor

    def read(self, name):
        return self._get(self._handles[name])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._file is not None and hasattr(self._file, "__exit__"):
            self._file.__exit__(*exc)
        self._file = None

class TensorPlan:
    """What one tensor becomes: its type, the shape it is stored with, the metadata it needs."""
    __slots__ = ("key", "old_dtype", "qtype", "shape", "orig_shape", "n_params")

    def __init__(self, key, old_dtype, qtype, shape, orig_shape, n_params):
        self.key, self.old_dtype, self.qtype = key, old_dtype, qtype
        self.shape, self.orig_shape, self.n_params = shape, orig_shape, n_params

    def writer_info(self):
        """add_tensor_info's shape, numpy dtype and byte count: those of the array gguf.quants.quantize returns."""
        if self.qtype == gguf.GGMLQuantizationType.BF16:  # raw bytes, the last dim doubled
            return self.shape[:-1] + (self.shape[-1] * 2,), np.dtype(np.uint8), self.n_params * 2
        if self.qtype == gguf.GGMLQuantizationType.F16:
            return self.shape, np.dtype(np.float16), self.n_params * 2
        if self.qtype in _INTEGER_QTYPES:
            dtype = _INTEGER_QTYPES[self.qtype]
            return self.shape, np.dtype(_NUMPY_INT[dtype]), self.n_params * dtype.itemsize
        return self.shape, np.dtype(np.float32), self.n_params * 4

def _bf16_supported():
    try:
        gguf.quants.quantize(np.zeros((1, 1), dtype=np.float32), gguf.GGMLQuantizationType.BF16)
        return True
    except (AttributeError, gguf.QuantError):
        return False

def plan_tensor(key, old_dtype, shape, model_arch, bf16=True):
    """The rules of 0.1.3's handle_tensors, from the dtype and shape alone."""
    n_dims = len(shape)
    n_params = 1
    for dim_size in shape:
        n_params *= dim_size

    if old_dtype in INTEGER_TYPES:
        qtype = gguf.GGMLQuantizationType[INTEGER_TYPES[old_dtype][0]]
        if n_dims > MAX_TENSOR_DIMS:
            return TensorPlan(key, old_dtype, qtype, nd_storage_shape(shape), tuple(shape), n_params)
        return TensorPlan(key, old_dtype, qtype, tuple(shape), None, n_params)

    if n_dims > MAX_TENSOR_DIMS:
        # llama.cpp handles up to 4 dims: written in F32 (as fix_5d_tensors.py added it back), the shape in the metadata
        return TensorPlan(key, old_dtype, gguf.GGMLQuantizationType.F32, nd_storage_shape(shape), tuple(shape), n_params)

    if old_dtype == torch.bfloat16:
        data_qtype = gguf.GGMLQuantizationType.BF16
    else:
        data_qtype = gguf.GGMLQuantizationType.F16

    if old_dtype in (torch.float32, torch.bfloat16):
        if n_dims == 1:
            # one-dimensional tensors should be kept in F32
            # also speeds up inference due to not dequantizing
            data_qtype = gguf.GGMLQuantizationType.F32

        elif n_params <= QUANTIZATION_THRESHOLD:
            # very small tensors
            data_qtype = gguf.GGMLQuantizationType.F32

        elif any(x in key for x in model_arch.keys_hiprec):
            # tensors that require max precision
            data_qtype = gguf.GGMLQuantizationType.F32

        elif not key.endswith((".weight", ".bias")):
            # bare nn.Parameter / buffers (modulation, scale_shift_table, pos_embed, ...)
            # are not handled by the GGML layers, keep them in full precision
            data_qtype = gguf.GGMLQuantizationType.F32

    stored, orig_shape = tuple(shape), None
    if (model_arch.shape_fix                        # NEVER reshape for models such as flux
        and n_dims > 1                              # Skip one-dimensional tensors
        and n_params >= REARRANGE_THRESHOLD         # Only rearrange tensors meeting the size requirement
        and (n_params / 256).is_integer()           # Rearranging only makes sense if total elements is divisible by 256
        and not (shape[-1] / 256).is_integer()      # Only need to rearrange if the last dimension is not divisible by 256
    ):
        stored, orig_shape = (n_params // 256, 256), tuple(shape)

    if data_qtype == gguf.GGMLQuantizationType.BF16 and not bf16:
        data_qtype = gguf.GGMLQuantizationType.F16  # a gguf-py without BF16: 0.1.3's fallback
    return TensorPlan(key, old_dtype, data_qtype, stored, orig_shape, n_params)

def nd_storage_shape(shape):
    """The 4 dims a tensor with more dims is stored with: its trailing dims merged into the last one."""
    shape = tuple(int(d) for d in shape)
    last = 1
    for d in shape[MAX_TENSOR_DIMS - 1:]:
        last *= d
    return shape[:MAX_TENSOR_DIMS - 1] + (last,)

def convert_tensor(plan, tensor):
    """The bytes 0.1.3 wrote for this tensor: gguf.quants.quantize of the array it made from the torch tensor. A
    bfloat16 tensor written as BF16 is copied instead of going through float32 and back, with the same bits: bf16
    values round to themselves, and gguf-py's conversion only sets the quiet bit of signaling NaNs."""
    if plan.n_params == 0:
        _, np_dtype, _ = plan.writer_info()
        return np.empty(plan.shape, dtype=np_dtype)
    if plan.qtype == gguf.GGMLQuantizationType.BF16 and tensor.dtype == torch.bfloat16:
        bits = tensor.contiguous().view(torch.int16).numpy().view(np.uint16)
        nan = (bits & 0x7FFF) > 0x7F80
        if nan.any():
            bits = np.where(nan, bits | np.uint16(0x0040), bits)
        return bits.reshape(plan.shape).view(np.uint8)
    if plan.qtype in _INTEGER_QTYPES:  # the values as they are, no float round trip
        return tensor.to(_INTEGER_QTYPES[plan.qtype]).contiguous().numpy().reshape(plan.shape)
    if tensor.dtype == torch.bfloat16:
        data = tensor.to(torch.float32).numpy()
    elif tensor.dtype in FLOAT8:  # this is so we don't break torch 2.0.X
        data = tensor.to(torch.float16).numpy()
    else:
        data = tensor.numpy()
    if tuple(data.shape) != plan.shape:
        data = data.reshape(plan.shape)
    return gguf.quants.quantize(data, plan.qtype)

def plan_tensors(tensors, model_arch, bf16=True):
    """TensorPlans in file order, ignored keys left out; tensors: {name: (dtype, shape)}."""
    names = list(tensors)
    if names:
        too_long = [k for k in names if len(k) > MAX_TENSOR_NAME_LENGTH]
        if too_long:
            bad_list = ", ".join(f"{key!r} ({len(key)})" for key in sorted(too_long, key=len, reverse=True))
            raise ValueError(f"Can only handle tensor names up to {MAX_TENSOR_NAME_LENGTH} characters. Tensors exceeding the limit: {bad_list}")
    plans = []
    for key, (dtype, shape) in tensors.items():
        if any(x in key for x in model_arch.keys_ignore):
            tqdm.write(f"Filtering ignored key: '{key}'")
            continue
        plans.append(plan_tensor(key, dtype, shape, model_arch, bf16=bf16))
    return plans

def convert_file(path, dst_path=None, interact=True, overwrite=False, arch=None):
    with Source(path) as src:
        # run model detection logic on the tensor names
        model_arch = detect_arch(src.tensors, fallback=arch)
        logging.info(f"* Architecture detected from input: {model_arch.arch}")

        # detect & set dtype for output file
        dtypes = [dtype for dtype, _ in src.tensors.values()]
        dtypes = {x:dtypes.count(x) for x in set(dtypes)}
        main_dtype = max(dtypes, key=dtypes.get)

        if main_dtype == torch.bfloat16:
            ftype_name = "BF16"
            ftype_gguf = gguf.LlamaFileType.MOSTLY_BF16
        else:
            ftype_name = "F16"
            ftype_gguf = gguf.LlamaFileType.MOSTLY_F16

        if dst_path is None:
            dst_path = f"{os.path.splitext(path)[0]}-{ftype_name}.gguf"
        elif "{ftype}" in dst_path: # lcpp logic
            dst_path = dst_path.replace("{ftype}", ftype_name)

        if os.path.isfile(dst_path) and not overwrite:
            if interact:
                input("Output exists enter to continue or ctrl+c to abort!")
            else:
                raise OSError("Output exists and overwriting is disabled!")

        plans = plan_tensors(src.tensors, model_arch, bf16=_bf16_supported())

        # the header, metadata and tensor list first, in the order 0.1.3 added them
        writer = gguf.GGUFWriter(path=None, arch=model_arch.arch)
        writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
        if ftype_gguf is not None:
            writer.add_file_type(ftype_gguf)
        max_name_len = max((len(p.key) for p in plans), default=0)
        for p in plans:
            if p.orig_shape is not None:
                writer.add_array(f"comfy.gguf.orig_shape.{p.key}", tuple(int(dim) for dim in p.orig_shape))
            shape, dtype, nbytes = p.writer_info()
            writer.add_tensor_info(p.key, shape, dtype, nbytes, raw_dtype=p.qtype)

        part = dst_path + ".part"
        try:
            writer.write_header_to_file(path=part)
            writer.write_kv_data_to_file()
            if not plans:
                writer.write_tensors_to_file()
            else:
                writer.write_ti_data_to_file()
                for p in tqdm(plans):
                    shape_str = f"{{{', '.join(str(n) for n in reversed(p.shape))}}}"
                    tqdm.write(f"{f'%-{max_name_len + 4}s' % f'{p.key}'} {p.old_dtype} --> {p.qtype.name}, shape = {shape_str}")
                    data = convert_tensor(p, src.read(p.key))
                    writer.write_tensor_data(data)
                    del data
            writer.close()
            os.replace(part, dst_path)
        except BaseException:
            writer.close()
            if os.path.exists(part):
                os.remove(part)
            raise

    nd = [p.key for p in plans if p.orig_shape is not None and len(p.orig_shape) > MAX_TENSOR_DIMS]
    if nd:
        logging.info(f"* {len(nd)} tensor(s) with more than {MAX_TENSOR_DIMS} dims written as {MAX_TENSOR_DIMS} dims, "
                     f"their shape in the metadata ({', '.join(nd)}): no fix_5d_tensors.py step needed")
    return dst_path, model_arch

if __name__ == "__main__":
    args = parse_args()
    convert_file(args.src, args.dst, arch=args.arch)
