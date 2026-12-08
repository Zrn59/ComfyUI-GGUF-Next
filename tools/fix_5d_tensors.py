# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
# Modified by ComfyUI-GGUF-Next: reads with the pack's GGUF reader and writes one tensor at a time; the tensors with
# more than 4 dims are written as 4 dims with their shape in the metadata, as tools/convert.py writes them (PLAN.md M12)
"""
For a GGUF converted before ComfyUI-GGUF-Next 0.2 from a model with tensors of more than 4 dims (the 3D patch
embedding of Wan and HunyuanVideo): puts those tensors, which the old convert.py saved to
fix_5d_tensors_<arch>.safetensors, back into the quantized file. Since 0.2 convert.py keeps them in the file itself,
so files converted with it need no fix.

    python fix_5d_tensors.py --src raw/wan2.1-t2v-1.3b-Q8_0.gguf --dst wan2.1-t2v-1.3b-Q8_0.gguf

The tensors go in as F32 with their trailing dims merged and their shape under comfy.gguf.orig_shape.<name>, which
ComfyUI-GGUF loaders restore: the model loads exactly as with the 5-D tensors 0.1.3's version wrote, and gguf-py
versions that refuse more than 4 dims can write it.
"""
import os
import sys
import argparse

import gguf
import numpy as np
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
try:  # imported as part of the pack
    from ..gguf_next.format.reader import GGUFFile
    from .convert import nd_storage_shape
except ImportError:  # run as a script: the pack's folder on the path
    sys.path.insert(0, os.path.dirname(HERE))
    sys.path.insert(0, HERE)
    from gguf_next.format.reader import GGUFFile
    from convert import nd_storage_shape

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--fix", required=False, help="Defaults to ./fix_5d_tensors_[arch].safetensors")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not os.path.isfile(args.src):
        parser.error(f"Invalid source file '{args.src}'")
    if not args.overwrite and os.path.exists(args.dst):
        parser.error(f"Output exists, use '--overwrite' ({args.dst})")

    return args

def _data(tensor):
    """A tensor's data as gguf-py's writer takes it: a float array, or raw bytes with the last dim in bytes."""
    data = tensor.data
    if data.dtype not in (np.float32, np.float16):
        data = data.view(np.uint8)
    return data

def fix_file(src, dst, fix):
    from safetensors.torch import load_file
    reader = GGUFFile(src)
    arch = reader.get_field("general.architecture").value()
    file_type = gguf.LlamaFileType(int(reader.get_field("general.file_type").value()))
    print(f"Detected arch: '{arch}' (ftype: {str(file_type)})")

    sd5d = {k: v.numpy() for k, v in load_file(fix).items()}
    print("5D tensors:", sd5d.keys())

    # the order 0.1.3's version wrote: each 5D tensor after the bias of the same layer, the rest at the end
    order = []
    for tensor in reader.tensors:
        order.append(("file", tensor))
        key5d = tensor.name.replace(".bias", ".weight")
        if key5d in sd5d and all(k != key5d for kind, k in order if kind == "fix"):
            order.append(("fix", key5d))
    order += [("fix", k) for k in sd5d if all(k != key for kind, key in order if kind == "fix")]

    writer = gguf.GGUFWriter(path=None, arch=arch)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    writer.add_file_type(file_type)
    for name, field in reader.fields.items():  # shapes the converter stored (SD1 / SDXL)
        if name.startswith("comfy.gguf.orig_shape."):
            writer.add_array(name, [int(v) for v in field.numbers()])
    for kind, item in order:
        if kind == "file":
            data = _data(item)
            writer.add_tensor_info(item.name, data.shape, data.dtype, data.nbytes, raw_dtype=item.tensor_type)
        else:
            shape = sd5d[item].shape
            writer.add_array(f"comfy.gguf.orig_shape.{item}", [int(d) for d in shape])
            stored = nd_storage_shape(shape) if len(shape) > 4 else tuple(shape)
            writer.add_tensor_info(item, stored, np.dtype(np.float32), int(np.prod(shape)) * 4,
                                   raw_dtype=gguf.GGMLQuantizationType.F32)

    writer.write_header_to_file(path=dst)
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for kind, item in tqdm(order):
        if kind == "file":
            writer.write_tensor_data(_data(item))
        else:
            data = sd5d[item].astype(np.float32)
            tqdm.write(f"Adding key {item} ({data.shape})")
            writer.write_tensor_data(data.reshape(nd_storage_shape(data.shape) if data.ndim > 4 else data.shape))
    writer.close()

if __name__ == "__main__":
    args = get_args()
    if args.fix is None:
        arch = GGUFFile(args.src).get_field("general.architecture").value()
        args.fix = f"./fix_5d_tensors_{arch}.safetensors"
    if not os.path.isfile(args.fix):
        raise OSError(f"No 5D tensor fix file: {args.fix}")
    fix_file(args.src, args.dst, args.fix)
