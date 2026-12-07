# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
# The type ids and block sizes are ggml's (ggml.h / ggml.c, MIT License, see THIRD_PARTY_NOTICES.md),
# as gguf-py 0.19.0 lists them in gguf/constants.py.
"""
GGML tensor types: ids and block sizes, vendored so that reading a GGUF file doesn't depend on which gguf-py
release is installed (0.13 lacks MXFP4, NVFP4 and Q1_0, and its reader rejects their files).

A type is handed out as the installed gguf-py's GGMLQuantizationType member whenever gguf-py knows the id:
other node packs compare `tensor_type` against those, and 0.1.3 handed out nothing else. Ids gguf-py doesn't
know get this module's member. Both are IntEnums with the same names and values, so they compare and hash
equal and either one finds the other in a dict. Types only a newer gguf-py knows (master's Q2_0 and F8_E4M3)
come from the installed gguf-py, with its sizes.
"""
from enum import IntEnum

try:
    import gguf as _gguf
except Exception:  # not installed, or broken: the vendored table alone
    _gguf = None


class GGMLQuantizationType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    TQ1_0 = 34
    TQ2_0 = 35
    MXFP4 = 39
    NVFP4 = 40
    Q1_0 = 41


QK_K = 256
# (elements per block, bytes per block)
_SIZES = {
    "F32": (1, 4), "F16": (1, 2), "Q4_0": (32, 2 + 16), "Q4_1": (32, 2 + 2 + 16), "Q5_0": (32, 2 + 4 + 16),
    "Q5_1": (32, 2 + 2 + 4 + 16), "Q8_0": (32, 2 + 32), "Q8_1": (32, 4 + 4 + 32),
    "Q2_K": (256, 2 + 2 + QK_K // 16 + QK_K // 4), "Q3_K": (256, 2 + QK_K // 4 + QK_K // 8 + 12),
    "Q4_K": (256, 2 + 2 + QK_K // 2 + 12), "Q5_K": (256, 2 + 2 + QK_K // 2 + QK_K // 8 + 12),
    "Q6_K": (256, 2 + QK_K // 2 + QK_K // 4 + QK_K // 16), "Q8_K": (256, 4 + QK_K + QK_K // 8),
    "IQ2_XXS": (256, 2 + QK_K // 4), "IQ2_XS": (256, 2 + QK_K // 4 + QK_K // 32),
    "IQ3_XXS": (256, 2 + QK_K // 4 + QK_K // 8), "IQ1_S": (256, 2 + QK_K // 8 + QK_K // 16), "IQ4_NL": (32, 2 + 16),
    "IQ3_S": (256, 2 + QK_K // 4 + QK_K // 8 + QK_K // 32 + 4), "IQ2_S": (256, 2 + QK_K // 4 + QK_K // 16),
    "IQ4_XS": (256, 2 + 2 + QK_K // 2 + QK_K // 64), "I8": (1, 1), "I16": (1, 2), "I32": (1, 4), "I64": (1, 8),
    "F64": (1, 8), "IQ1_M": (256, QK_K // 8 + QK_K // 16 + QK_K // 32), "BF16": (1, 2), "TQ1_0": (256, 2 + 4 * 13),
    "TQ2_0": (256, 2 + 64), "MXFP4": (32, 1 + 16), "NVFP4": (64, 4 + 32), "Q1_0": (128, 2 + 16),
}


def _build():
    by_id = {int(m): m for m in GGMLQuantizationType}
    sizes = {int(m): _SIZES[m.name] for m in GGMLQuantizationType}
    if _gguf is not None:
        try:
            for m, size in _gguf.GGML_QUANT_SIZES.items():
                by_id[int(m)] = m  # gguf-py's member: what other packs (and 0.1.3) compare against
                sizes.setdefault(int(m), tuple(size))  # the vendored sizes win for ids both know
        except Exception:
            pass
    return by_id, sizes


_BY_ID, _SIZES_BY_ID = _build()
_BY_NAME = {m.name: m for m in _BY_ID.values()}

# keyed by the member objects handed out; a lookup with the other enum's member finds the same entry
GGML_QUANT_SIZES = {_BY_ID[i]: _SIZES_BY_ID[i] for i in sorted(_BY_ID)}


def ggml_type(type_id):
    """The member for a type id read from a file, or None if neither table knows it."""
    return _BY_ID.get(int(type_id))


def member(name):
    """The member for a type name ("Q4_K"), or None if neither table knows it."""
    return _BY_NAME.get(name)


def block_sizes(qtype):
    """(elements per block, bytes per block) of a member, an id, or None if unknown."""
    return _SIZES_BY_ID.get(int(qtype))
