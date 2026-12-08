#!/usr/bin/python3
# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
# Modified by ComfyUI-GGUF-Next: reads with the pack's GGUF reader (split models, tensors with more than 4 dims,
# types the installed gguf-py doesn't know)
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
try:  # imported as part of the pack
    from ..gguf_next.format.reader import GGUFFile
except ImportError:  # run as a script: the pack's folder on the path
    sys.path.insert(0, os.path.dirname(HERE))
    from gguf_next.format.reader import GGUFFile

def read_tensors(path):
    reader = GGUFFile(path)
    for tensor in reader.tensors:
        if getattr(tensor.tensor_type, "name", None) == "F32":
            continue
        print(f"{str(tensor.tensor_type):32}: {tensor.name}")

if __name__ == "__main__":
    try:
        path = sys.argv[1]
        assert os.path.isfile(path), "Invalid path"
        print(f"input: {path}")
    except Exception as e:
        input(f"failed: {e}")
    else:
        read_tensors(path)
        input()
