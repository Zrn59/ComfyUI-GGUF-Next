# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
GGUF reader (format: github.com/ggml-org/ggml/blob/master/docs/gguf.md).

gguf-py's GGUFReader turns every metadata value into numpy views, element by element. On llama.cpp text
encoders, whose tokenizer arrays hold 150k-260k strings each, one open costs seconds and hundreds of MB of
RAM. This reader parses the header with `struct`, keeps an array's position instead of its elements, and
decodes an array only when asked for (the tokenizer rebuilds). Every count, length and offset is checked
against the file size before it is used, and the work a header can ask for is capped, so a damaged or hostile
header raises GGUFError instead of hanging or allocating memory.

Tensors are the numpy views gguf-py hands out: one read-only memory map of the whole file, in the native
dtype for F32/F16/F64/I8-I64 and as raw bytes (last dimension in bytes) for every other type. State dicts
built from them are byte for byte 0.1.3's, and stay file-backed. `Field.types` is gguf-py's
`ReaderField.types` for the same key.

Also reads what gguf-py doesn't: files split by llama.cpp's gguf-split (`name-00001-of-00003.gguf`, opened
through the first part), types the installed gguf-py doesn't know (gguf_next.format.qtypes), and tensors with
more than 4 dimensions (gguf-py master rejects them). Big-endian and version 1 files are refused with a clear
error: gguf-py parsed big-endian headers, but their tensor data came out wrong.
"""
import os
import re
import struct
from enum import IntEnum

import numpy as np

from . import qtypes

GGUF_MAGIC = 0x46554747  # b"GGUF" as a little-endian uint32
DEFAULT_ALIGNMENT = 32
MAX_DIMS = 8  # ggml has 4; older converters wrote 5-D conv weights (Wan, HunyuanVideo)
MAX_DIM = 1 << 48  # one dimension (numpy can't reshape to sizes past int64)
MAX_TENSORS = 1 << 20
MAX_KV = 1 << 20
MAX_NESTING = 8
# strings and nested arrays one header may hold in all (a tokenizer has 0.3-1M), so a crafted header can't
# keep the parser busy for more than a few seconds
WALK_BUDGET = 1 << 24


class GGUFError(ValueError):
    """A file this reader refuses: not GGUF, an unsupported variant, or a damaged header. Names the file."""


class GGUFValueType(IntEnum):  # same names and values as gguf-py's, so `types` reprs match
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


VT = GGUFValueType
_SCALARS = {  # value type: (struct format, numpy dtype)
    VT.UINT8: (struct.Struct("<B"), "<u1"), VT.INT8: (struct.Struct("<b"), "<i1"),
    VT.UINT16: (struct.Struct("<H"), "<u2"), VT.INT16: (struct.Struct("<h"), "<i2"),
    VT.UINT32: (struct.Struct("<I"), "<u4"), VT.INT32: (struct.Struct("<i"), "<i4"),
    VT.FLOAT32: (struct.Struct("<f"), "<f4"), VT.BOOL: (struct.Struct("<?"), "?"),
    VT.UINT64: (struct.Struct("<Q"), "<u8"), VT.INT64: (struct.Struct("<q"), "<i8"),
    VT.FLOAT64: (struct.Struct("<d"), "<f8"),
}
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_TENSOR_TAIL = struct.Struct("<IQ")  # type id, offset
# types gguf-py hands out in their own dtype; every other type is raw bytes
_NATIVE = {0: np.float32, 1: np.float16, 28: np.float64, 24: np.int8, 25: np.int16, 26: np.int32, 27: np.int64}
_SPLIT_NAME = re.compile(r"^(?P<prefix>.*)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$")
_UNSET = object()


class Field:
    """One metadata key. Scalars are decoded while the header is parsed, strings and arrays when asked for.
    Holds the file's buffer, not the GGUFFile: no reference cycle, so dropping a GGUFFile frees it at once and the
    memory map lives exactly as long as the tensors made from it."""
    __slots__ = ("name", "type", "types", "count", "_mv", "_offset", "_value")

    def __init__(self, name, vtype, types, mv, offset, count=1, value=_UNSET):
        self.name, self.type, self.types, self.count = name, vtype, types, count
        self._mv, self._offset, self._value = mv, offset, value

    @property
    def item_type(self):
        """Element type of an array (None for an empty array or a non-array)."""
        return self.types[1] if self.type == VT.ARRAY and len(self.types) > 1 else None

    def value(self):
        """A scalar as int/float/bool, a string as str (strict UTF-8, as gguf-py decodes)."""
        if self._value is not _UNSET:
            return self._value
        if self.type == VT.STRING:
            mv, off = self._mv, self._offset
            n = _U64.unpack_from(mv, off)[0]
            return str(mv[off + 8:off + 8 + n], "utf-8")
        raise TypeError(f"GGUF key {self.name} is an array, not a single value")

    def strings(self):
        """A string array as a list of str (a single string as a one-element list)."""
        if self.type == VT.STRING:
            return [self.value()]
        if self.type != VT.ARRAY or (self.count and self.item_type != VT.STRING):
            raise TypeError(f"GGUF key {self.name} is not a string array ({self.types})")
        mv, off, unpack = self._mv, self._offset, _U64.unpack_from
        out = []
        append = out.append
        for _ in range(self.count):
            n = unpack(mv, off)[0]
            append(str(mv[off + 8:off + 8 + n], "utf-8"))
            off += 8 + n
        return out

    def array(self):
        """A numeric array as a read-only numpy view of the file (no copy)."""
        if self.type != VT.ARRAY or (self.count and self.item_type not in _SCALARS):
            raise TypeError(f"GGUF key {self.name} is not a numeric array ({self.types})")
        dtype = _SCALARS[self.item_type][1] if self.count else "<u1"
        return np.frombuffer(self._mv, dtype=dtype, count=self.count, offset=self._offset)

    def numbers(self):
        """A numeric array as a list of int/float/bool (a single number as a one-element list)."""
        if self.type in _SCALARS:
            return [self._value]
        return self.array().tolist()


class TensorInfo:
    """One tensor: name, type (a GGMLQuantizationType member), `shape` in GGUF order (ne0 first) as gguf-py's
    ReaderTensor.shape, element and byte counts, the absolute byte offset in `path`, and `data`."""
    __slots__ = ("name", "tensor_type", "shape", "n_elements", "n_bytes", "offset", "path", "_mm", "_dtype", "_np_shape")

    def __init__(self, name, tensor_type, shape, n_elements, n_bytes, offset, path, mm, dtype, np_shape):
        self.name, self.tensor_type, self.shape = name, tensor_type, shape
        self.n_elements, self.n_bytes, self.offset = n_elements, n_bytes, offset
        self.path, self._mm, self._dtype, self._np_shape = path, mm, dtype, np_shape

    @property
    def data(self):
        """gguf-py's ReaderTensor.data: a numpy view of the read-only file mapping (no copy, no read)."""
        arr = self._mm[self.offset:self.offset + self.n_bytes]
        if self._dtype is not None:
            arr = arr.view(self._dtype)
        return arr.reshape(self._np_shape)


class GGUFFile:
    """A GGUF file, or all parts of a split one, opened through the first part.

    fields:  {key: Field} in file order, after gguf-py's three entries GGUF.version, GGUF.tensor_count and
             GGUF.kv_count (a split model: the first part's)
    tensors: [TensorInfo] in file order (a split model: part after part)
    """

    def __init__(self, path, _part=None):
        self.path = os.fspath(path)
        self.name = os.path.basename(self.path)
        self.size = os.path.getsize(self.path)
        if self.size < 24:
            raise self._error(f"not a GGUF file ({self.size} bytes)")
        # the mapping gguf-py makes: tensors are views of it, and it lives as long as they do
        self._mm = np.memmap(self.path, mode="r")
        self._mv = memoryview(self._mm)
        self._budget = WALK_BUDGET
        self.alignment = DEFAULT_ALIGNMENT
        self._more_parts = []  # parts 2..n of a split model (not a list holding self: no reference cycle)
        self._parse()
        if _part is None:
            self._join_split_parts()

    # -- parsing -------------------------------------------------------------------------------------------
    def _error(self, msg):
        return GGUFError(f"{self.name}: {msg}")

    def _need(self, off, n):
        if off + n > self.size:
            raise self._error(f"header runs past the end of the file at byte {off} (damaged or incomplete file?)")

    def _u32(self, off):
        self._need(off, 4)
        return _U32.unpack_from(self._mv, off)[0]

    def _u64(self, off):
        self._need(off, 8)
        return _U64.unpack_from(self._mv, off)[0]

    def _str(self, off, what):
        n = self._u64(off)
        self._need(off + 8, n)
        try:
            return str(self._mv[off + 8:off + 8 + n], "utf-8"), off + 8 + n
        except UnicodeDecodeError:
            raise self._error(f"{what} at byte {off} is not valid UTF-8") from None

    def _vtype(self, raw, where):
        try:
            return VT(raw)
        except ValueError:
            raise self._error(f"unknown metadata value type {raw} at byte {where}") from None

    def _spend(self, n):
        self._budget -= n
        if self._budget < 0:
            raise self._error("metadata holds too many strings or nested arrays (damaged or hostile header?)")

    def _value(self, off, vtype, depth=0):
        """Check one value at `off`. Returns (gguf-py's types list, end offset, decoded scalar or _UNSET)."""
        scalar = _SCALARS.get(vtype)
        if scalar is not None:
            st = scalar[0]
            self._need(off, st.size)
            return [vtype], off + st.size, st.unpack_from(self._mv, off)[0]
        if vtype == VT.STRING:
            n = self._u64(off)
            self._need(off + 8, n)
            return [vtype], off + 8 + n, _UNSET
        if vtype != VT.ARRAY:
            raise self._error(f"unknown metadata value type {vtype} at byte {off}")
        if depth >= MAX_NESTING:
            raise self._error(f"arrays nested deeper than {MAX_NESTING} at byte {off}")
        raw_item, count = self._u32(off), self._u64(off + 4)
        off += 12
        if count == 0:  # gguf-py doesn't look at an empty array's element type
            return [vtype], off, _UNSET
        item = self._vtype(raw_item, off - 12)
        scalar = _SCALARS.get(item)
        if scalar is not None:
            self._need(off, count * scalar[0].size)
            return [vtype, item], off + count * scalar[0].size, _UNSET
        self._need(off, count * 8)  # every element takes at least 8 bytes
        self._spend(count)
        if item == VT.STRING:
            mv, size, unpack = self._mv, self.size, _U64.unpack_from
            for _ in range(count):
                if off + 8 > size:
                    self._need(off, 8)
                off += 8 + unpack(mv, off)[0]
            self._need(off, 0)
            return [vtype, item], off, _UNSET
        first = None
        for _ in range(count):  # arrays of arrays
            types, off, _ = self._value(off, item, depth + 1)
            first = first or types
        return [vtype] + first, off, _UNSET

    def _parse(self):
        if _U32.unpack_from(self._mv, 0)[0] != GGUF_MAGIC:
            raise self._error(f"not a GGUF file (starts with {bytes(self._mv[:4])!r})")
        version = _U32.unpack_from(self._mv, 4)[0]
        swapped = struct.unpack_from(">I", self._mv, 4)[0]
        if version & 0xFFFF == 0 and swapped in (2, 3):  # gguf-py's test for a file of the other byte order
            raise self._error(f"big-endian GGUF (version {swapped}) is not supported; convert it to little-endian, "
                              "e.g. with gguf-py's gguf_convert_endian.py")
        if version not in (2, 3):
            raise self._error(f"GGUF version {version} is not supported (2 and 3 are)"
                              + ("; version 1 files are from 2023, re-convert the model" if version == 1 else ""))
        self.version = version
        n_tensors, n_kv = _U64.unpack_from(self._mv, 8)[0], _U64.unpack_from(self._mv, 16)[0]
        if n_tensors > MAX_TENSORS or n_tensors * 24 > self.size:
            raise self._error(f"header claims {n_tensors} tensors (damaged file?)")
        if n_kv > MAX_KV or n_kv * 13 > self.size:
            raise self._error(f"header claims {n_kv} metadata keys (damaged file?)")
        self.fields = {
            "GGUF.version": Field("GGUF.version", VT.UINT32, [VT.UINT32], self._mv, 4, value=version),
            "GGUF.tensor_count": Field("GGUF.tensor_count", VT.UINT64, [VT.UINT64], self._mv, 8, value=n_tensors),
            "GGUF.kv_count": Field("GGUF.kv_count", VT.UINT64, [VT.UINT64], self._mv, 16, value=n_kv),
        }
        off = 24
        for _ in range(n_kv):
            key, off = self._str(off, "metadata key")
            vtype = self._vtype(self._u32(off), off)
            types, end, value = self._value(off + 4, vtype)
            if key in self.fields:
                raise self._error(f"duplicate metadata key {key!r}")
            if vtype == VT.ARRAY:
                self.fields[key] = Field(key, vtype, types, self._mv, off + 16, self._u64(off + 8), value)
            else:
                self.fields[key] = Field(key, vtype, types, self._mv, off + 4, 1, value)
            off = end
        infos = []
        for _ in range(n_tensors):
            name, off = self._str(off, "tensor name")
            n_dims = self._u32(off)
            if n_dims > MAX_DIMS:
                raise self._error(f"tensor {name!r} has {n_dims} dimensions (at most {MAX_DIMS} supported)")
            self._need(off + 4, 8 * n_dims + _TENSOR_TAIL.size)
            dims = struct.unpack_from(f"<{n_dims}Q", self._mv, off + 4)
            type_id, rel = _TENSOR_TAIL.unpack_from(self._mv, off + 4 + 8 * n_dims)
            infos.append((name, dims, type_id, rel))
            off += 4 + 8 * n_dims + _TENSOR_TAIL.size
        align = self.fields.get("general.alignment")
        if align is not None:
            value = align.value() if align.types == [VT.UINT32] else None
            if value is None or value == 0 or value & (value - 1):
                raise self._error(f"invalid general.alignment ({align.types}, {value}): must be a uint32 power of two")
            self.alignment = value
        self.data_offset = off + (-off % self.alignment)
        self.tensors = [self._tensor(*info) for info in infos]
        names = set()
        for t in self.tensors:
            if t.name in names:
                raise self._error(f"duplicate tensor {t.name!r}")
            names.add(t.name)

    def _tensor(self, name, dims, type_id, rel):
        qtype = qtypes.ggml_type(type_id)
        sizes = qtypes.block_sizes(type_id) if qtype is not None else None
        if sizes is None:
            raise self._error(f"tensor {name!r} has type id {type_id}, which neither this version nor the installed "
                              "gguf-py knows (a newer quant type? update ComfyUI-GGUF-Next)")
        block, type_size = sizes
        if any(d >= MAX_DIM for d in dims):
            raise self._error(f"tensor {name!r} has a dimension of {max(dims)} (damaged file?)")
        n_elements = 1
        for d in dims:
            n_elements *= d
        np_shape = tuple(reversed(dims))
        dtype = _NATIVE.get(type_id)
        if dtype is None:  # raw bytes, last dimension in bytes (gguf-py's quant_shape_to_byte_shape)
            if not dims:
                raise self._error(f"tensor {name!r}: a {qtype.name} tensor needs at least one dimension")
            if dims[0] % block:
                raise self._error(f"tensor {name!r}: row size {dims[0]} is not a multiple of the {qtype.name} "
                                  f"block size ({block})")
            np_shape = (*np_shape[:-1], np_shape[-1] // block * type_size)
        n_bytes = n_elements * type_size // block
        start = self.data_offset + rel
        if start + n_bytes > self.size:
            raise self._error(f"tensor {name!r} ends at byte {start + n_bytes}, past the end of the file "
                              f"({self.size} bytes): incomplete download?")
        return TensorInfo(name, qtype, dims, n_elements, n_bytes, start, self.path, self._mm, dtype, np_shape)

    # -- split files ---------------------------------------------------------------------------------------
    def _split_int(self, key):
        field = self.fields.get(key)
        if field is None:
            return None
        if field.type not in _SCALARS or field.type in (VT.FLOAT32, VT.FLOAT64, VT.BOOL):
            raise self._error(f"{key} is not an integer ({field.types})")
        return int(field.value())

    def _join_split_parts(self):
        count, no = self._split_int("split.count"), self._split_int("split.no") or 0
        if count is None or count <= 1:
            return
        m = _SPLIT_NAME.match(self.name)
        if no != 0:
            first = f"{m['prefix']}-00001-of-{count:05d}.gguf" if m else "the first part"
            raise self._error(f"part {no + 1} of {count} of a split model: load the first part ({first})")
        if m is None or int(m["count"]) != count:
            raise self._error(f"first part of a split model in {count} parts, but its name doesn't end in "
                              f"-00001-of-{count:05d}.gguf (llama.cpp's naming), so the other parts can't be found")
        folder, names = os.path.dirname(self.path), {t.name for t in self.tensors}
        for i in range(1, count):
            path = os.path.join(folder, f"{m['prefix']}-{i + 1:05d}-of-{count:05d}.gguf")
            if not os.path.exists(path):
                raise self._error(f"part {i + 1} of {count} is missing ({os.path.basename(path)})")
            part = GGUFFile(path, _part=i)
            if part._split_int("split.no") != i or part._split_int("split.count") != count:
                raise part._error(f"expected part {i + 1} of {count}, the file says part "
                                  f"{(part._split_int('split.no') or 0) + 1} of {part._split_int('split.count')}")
            for t in part.tensors:
                if t.name in names:
                    raise part._error(f"duplicate tensor {t.name!r} (also in an earlier part)")
                names.add(t.name)
            self.tensors.extend(part.tensors)
            self._more_parts.append(part)
        total = self._split_int("split.tensors.count")
        if total is not None and total != len(self.tensors):
            raise self._error(f"split model lists {total} tensors, its {count} parts hold {len(self.tensors)}")

    # -- access --------------------------------------------------------------------------------------------
    @property
    def parts(self):
        return [self, *self._more_parts]

    @property
    def paths(self):
        return [p.path for p in self.parts]

    def get_field(self, key):
        return self.fields.get(key)


def open_gguf(path):
    """Open a GGUF file (or the first part of a split one)."""
    return GGUFFile(path)
