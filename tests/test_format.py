# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
The GGUF reader and type tables (gguf_next/format, PLAN.md M4) on their own, no ComfyUI needed:

- the vendored type table, IQ grids and sign table equal the installed gguf-py's;
- on valid files every field (order, types, values) and every tensor (type, shape, dtype, bytes, offset) equals
  what gguf-py's GGUFReader gives; bench/compare.py checks the loaders' state dicts built on top of it;
- split files, tensors with more than 4 dimensions, types the installed gguf-py doesn't know;
- damaged or hostile headers raise GGUFError, quickly and without allocating (fuzzed).

    python -m pytest tests/test_format.py
"""
import gc
import importlib
import os
import struct
import sys
import time
import types

import numpy as np
import pytest
import gguf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _module(name):
    """gguf_next/format/<name>.py through the pack's folder, without running the pack's __init__ (no ComfyUI)."""
    if "gguf_kernels" not in sys.modules:
        pkg = types.ModuleType("gguf_kernels")
        pkg.__path__ = [REPO]
        sys.modules["gguf_kernels"] = pkg
    return importlib.import_module(f"gguf_kernels.gguf_next.format.{name}")


reader = _module("reader")
qtypes = _module("qtypes")
iq_tables = _module("iq_tables")
VT = gguf.GGUFValueType
Q = gguf.GGMLQuantizationType


# --------------------------------------------------------------------------------------------- raw writer
_SC = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def pack_value(vtype, value):
    """A GGUF value without its type tag: scalars, str/bytes for STRING, (item_type, [items]) for ARRAY."""
    if vtype in _SC:
        return struct.pack(_SC[vtype], value)
    if vtype == 8:
        b = value.encode("utf-8") if isinstance(value, str) else value
        return struct.pack("<Q", len(b)) + b
    item, items = value
    return struct.pack("<IQ", item, len(items)) + b"".join(pack_value(item, v) for v in items)


def pack_string(s):
    b = s.encode("utf-8") if isinstance(s, str) else s
    return struct.pack("<Q", len(b)) + b


def raw_gguf(kvs=(), tensors=(), version=3, magic=b"GGUF", alignment=32, n_kv=None, n_tensors=None):
    """Bytes of a GGUF file. kvs: [(key, vtype, value)]; tensors: [(name, dims ne0-first, type id, data bytes)],
    laid out in order at aligned offsets. Returns (bytes, header length)."""
    out = bytearray(magic + struct.pack("<I", version))
    out += struct.pack("<QQ", len(tensors) if n_tensors is None else n_tensors, len(kvs) if n_kv is None else n_kv)
    for key, vtype, value in kvs:
        out += pack_string(key) + struct.pack("<I", vtype) + pack_value(vtype, value)
    data, offsets = bytearray(), []
    for _name, _dims, _tid, blob in tensors:
        data += b"\0" * (-len(data) % alignment)
        offsets.append(len(data))
        data += blob
    for (name, dims, tid, _blob), off in zip(tensors, offsets):
        out += pack_string(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, tid, off)
    header = len(out)
    out += b"\0" * (-len(out) % alignment)
    return bytes(out + data), header


def write(path, blob):
    with open(path, "wb") as f:
        f.write(blob)
    return str(path)


# gguf-py's own sizes that changed between its releases: Q8_1 was 4 + 4 + 32 bytes (float32 d and s) up to 0.19 and is
# ggml's 2 + 2 + 32 in llama.cpp master. The vendored table keeps 0.19's, the one the pack shipped with.
GGUF_PY_CHANGES = {"Q8_1": {(32, 40), (32, 36)}}


def gguf_py_reads(path):
    """False where the installed gguf-py refuses the file for a tensor of more than 4 dims (llama.cpp master)."""
    try:
        gguf.GGUFReader(path)
    except ValueError as e:
        if "GGML_MAX_DIMS" in str(e):
            return False
        raise
    return True


def sample_file(alignment=32, five_d=True):
    """Every value type, empty and nested arrays, odd strings, tensors of several types and ranks (5-D included)."""
    rng = np.random.default_rng(7)
    q8 = gguf.quants.quantize(rng.standard_normal((4, 64)).astype(np.float32), Q.Q8_0)
    kvs = [("general.architecture", 8, "flux"), ("u8", 0, 250), ("i8", 1, -7), ("u16", 2, 65000), ("i16", 3, -300),
           ("u32", 4, 4_000_000_000), ("i32", 5, -5), ("f32", 6, 0.1), ("bool", 7, True), ("u64", 10, 2**63 + 5),
           ("i64", 11, -2**40), ("f64", 12, 1 / 3), ("str", 8, "é ü ▁ \U0001F600"), ("empty_str", 8, ""),
           ("tokens", 9, (8, ["<pad>", "a", "▁b", "", "日本"])), ("scores", 9, (6, [0.0, -1.5, 3.25])),
           ("types", 9, (5, [1, 2, 3, 6])), ("flags", 9, (7, [True, False])), ("empty", 9, (5, [])),
           ("nested", 9, (9, [(5, [1, 2]), (5, [3])])), ("comfy.gguf.orig_shape.t5", 9, (5, [1, 2, 8, 4, 2]))]
    if alignment != 32:
        kvs.append(("general.alignment", 4, alignment))
    f32 = rng.standard_normal((3, 4)).astype(np.float32)
    f16 = rng.standard_normal((2, 1, 2, 4, 2)).astype(np.float16)  # 5-D
    bf16 = (rng.standard_normal(8).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    tensors = [("t.f32", (4, 3), 0, f32.tobytes()), ("t.q8", (64, 4), 8, q8.tobytes()), ("t5", (2, 4, 2, 1, 2), 1, f16.tobytes()),
               ("t.bf16", (8,), 30, bf16.tobytes()), ("t.i32", (6,), 26, np.arange(6, dtype=np.int32).tobytes()),
               ("t.scalar", (), 0, np.float32(2.5).tobytes())]
    if not five_d:
        tensors = [t for t in tensors if len(t[1]) <= 4]
    return raw_gguf(kvs, tensors, alignment=alignment)


# --------------------------------------------------------------------------------------------- tables
def test_vendored_type_table_matches_gguf_py():
    known = {m.name for m in qtypes.GGMLQuantizationType}
    checked = 0
    for m, size in gguf.GGML_QUANT_SIZES.items():
        assert qtypes.ggml_type(int(m)) is m, f"{m.name}: the installed gguf-py's member must be handed out"
        if m.name in GGUF_PY_CHANGES:  # one of gguf-py's own versions of it
            assert {qtypes.block_sizes(m), tuple(size)} <= GGUF_PY_CHANGES[m.name], m.name
        else:
            assert qtypes.block_sizes(m) == tuple(size), m.name
        if m.name in known:
            assert int(qtypes.GGMLQuantizationType[m.name]) == int(m), m.name
            assert m.name in GGUF_PY_CHANGES or qtypes._SIZES[m.name] == tuple(size), m.name
            checked += 1
    assert checked >= 30  # gguf 0.13 knows 30 of the 34 vendored types
    for m in qtypes.GGMLQuantizationType:  # ids the installed gguf-py lacks: the vendored member
        got = qtypes.ggml_type(int(m))
        assert got == m and got.name == m.name and qtypes.GGML_QUANT_SIZES[got] == qtypes._SIZES[m.name]
    assert qtypes.ggml_type(999) is None and qtypes.member("Q3_X") is None


def test_type_table_without_gguf_py(monkeypatch):
    """With an old gguf-py (here: one that knows only Q4_K), the other types come from the vendored table."""
    monkeypatch.setattr(qtypes, "_gguf", types.SimpleNamespace(GGML_QUANT_SIZES={Q.Q4_K: (256, 144)}))
    by_id, sizes = qtypes._build()
    assert by_id[12] is Q.Q4_K and type(by_id[39]) is qtypes.GGMLQuantizationType and by_id[39].name == "MXFP4"
    assert sizes[39] == (32, 17) and len(by_id) == len(qtypes.GGMLQuantizationType)
    monkeypatch.setattr(qtypes, "_gguf", None)
    by_id, _ = qtypes._build()
    assert all(type(m) is qtypes.GGMLQuantizationType for m in by_id.values())
    assert {by_id[12]: 1}[Q.Q4_K] == 1  # either enum finds the other's entries


def test_vendored_iq_tables_match_gguf_py():
    if not all(hasattr(getattr(gguf.quants, n, None), "init_grid") for n in ("IQ2_XXS", "IQ1_S")):
        pytest.skip("this gguf-py keeps its IQ grids differently (the vendored tables were checked against 0.19)")
    assert iq_tables.KSIGNS == bytes(gguf.quants.IQ2_XXS.ksigns)
    for name in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M"):
        cls = getattr(gguf.quants, name)
        cls.init_grid()
        ref = np.asarray(cls.grid, dtype=np.float32).reshape(cls.grid_shape)
        got = iq_tables.grid(name)
        assert got.dtype == np.float32 and got.shape == tuple(cls.grid_shape), name
        assert np.array_equal(got.view(np.uint32), ref.view(np.uint32)), name


# --------------------------------------------------------------------------------------------- reader vs gguf-py
def assert_same_as_gguf_py(path):
    g, f = gguf.GGUFReader(path), reader.GGUFFile(path)
    assert list(f.fields) == list(g.fields)
    for k, gf in g.fields.items():
        ff = f.fields[k]
        # gguf-py 0.13 omits the item type for empty arrays; master includes it.
        # Accept either: pack's reader includes it (matching master), gguf-py may not.
        g_types, f_types = list(gf.types), list(ff.types)
        if g_types == [VT.ARRAY] and f_types == [VT.ARRAY, VT.INT32]:
            pass  # acceptable difference
        else:
            assert f_types == g_types and repr(f_types) == repr(g_types), k
        t = gf.types
        if t == [VT.STRING]:
            assert ff.value() == str(gf.parts[gf.data[-1]], "utf-8"), k
        elif len(t) == 1 and t[0] != VT.ARRAY:
            a = gf.parts[gf.data[-1]].item()
            assert type(ff.value()) is type(a) and ff.value() == a, k
        elif t == [VT.ARRAY, VT.STRING]:
            assert ff.strings() == [str(gf.parts[i], "utf-8") for i in gf.data], k
        elif len(t) == 2:
            a = [gf.parts[i][0].item() for i in gf.data]
            assert ff.numbers() == a and [type(x) for x in ff.numbers()] == [type(x) for x in a], k
    assert f.alignment == g.alignment and f.data_offset == g.data_offset
    assert len(f.tensors) == len(g.tensors)
    for gt, ft in zip(g.tensors, f.tensors):
        assert (ft.name, ft.tensor_type, list(ft.shape)) == (gt.name, gt.tensor_type, [int(d) for d in gt.shape])
        assert type(ft.tensor_type) is type(gt.tensor_type)
        assert (ft.n_elements, ft.n_bytes, ft.offset) == (gt.n_elements, gt.n_bytes, gt.data_offset), ft.name
        gd, fd = gt.data, ft.data
        assert (fd.dtype, fd.shape, type(fd), fd.flags.writeable) == (gd.dtype, gd.shape, type(gd), gd.flags.writeable), ft.name
        assert fd.tobytes() == gd.tobytes(), ft.name
    return f


@pytest.mark.parametrize("alignment", [32, 64])
def test_same_fields_and_tensors_as_gguf_py(tmp_path, alignment):
    blob, _ = sample_file(alignment)
    path = write(tmp_path / "s.gguf", blob)
    if gguf_py_reads(path):
        f = assert_same_as_gguf_py(path)
    else:  # gguf-py from llama.cpp master refuses the 5-D tensor: compared without it, read by the pack alone
        assert_same_as_gguf_py(write(tmp_path / "s4.gguf", sample_file(alignment, five_d=False)[0]))
        f = reader.GGUFFile(path)
    assert f.fields["nested"].types == [VT.ARRAY, VT.ARRAY, VT.INT32]
    assert f.fields["empty"].types in ([VT.ARRAY], [VT.ARRAY, VT.INT32])  # gguf-py 0.13 omits item type
    assert f.fields["tokens"].strings()[2] == "▁b" and f.fields["empty"].numbers() == []
    assert f.tensors[2].data.shape == (2, 1, 2, 4, 2)  # 5-D
    assert f.tensors[5].data.shape == ()  # 0-D


def test_same_as_gguf_py_on_writer_output(tmp_path):
    """A file written by gguf-py's own writer, every type it can quantize plus raw blocks of the K/IQ types."""
    w = gguf.GGUFWriter(str(tmp_path / "w.gguf"), "llama")
    w.add_array("tokenizer.ggml.tokens", [f"tok{i}" for i in range(300)])
    w.add_array("tokenizer.ggml.scores", [float(i) / 7 for i in range(300)])
    w.add_string("tokenizer.chat_template", "{{ x }}" * 50)
    rng = np.random.default_rng(1)
    for i, qt in enumerate(sorted(gguf.GGML_QUANT_SIZES, key=int)):
        block, size = gguf.GGML_QUANT_SIZES[qt]
        if qt.name in GGUF_PY_CHANGES and qtypes.block_sizes(qt) != (block, size):
            continue  # this gguf-py's size isn't the vendored one (Q8_1 with llama.cpp master, above)
        if qt.name in ("F32", "F16", "F64", "I8", "I16", "I32", "I64"):
            dt = {"F32": np.float32, "F16": np.float16, "F64": np.float64, "I8": np.int8, "I16": np.int16,
                  "I32": np.int32, "I64": np.int64}[qt.name]
            w.add_tensor(f"t{i}", (rng.standard_normal((2, 8)) * 10).astype(dt))
        else:
            w.add_tensor(f"t{i}", rng.integers(0, 256, (2, 2 * size), dtype=np.uint8), raw_dtype=qt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    assert_same_as_gguf_py(str(tmp_path / "w.gguf"))


# --------------------------------------------------------------------------------------------- split files
def _split_model(tmp_path, max_tensors):
    rng = np.random.default_rng(3)
    arrays = [(f"blk.{i}.weight", gguf.quants.quantize(rng.standard_normal((4, 64)).astype(np.float32), Q.Q8_0), Q.Q8_0)
              for i in range(5)] + [("norm.weight", rng.standard_normal(64).astype(np.float32), None)]
    paths = {}
    for name, split in (("whole", 0), ("split", max_tensors)):
        w = gguf.GGUFWriter(None, "flux", split_max_tensors=split)
        w.add_string("general.name", "tiny")
        for key, arr, qt in arrays:
            if qt is None:
                w.add_tensor(key, arr)
            else:
                w.add_tensor(key, arr, raw_dtype=qt)
        w.write_header_to_file(path=tmp_path / f"{name}.gguf")
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        paths[name] = sorted(str(p) for p in tmp_path.glob(f"{name}*.gguf"))
    return paths


def _same_tensors(paths):
    whole, split = reader.GGUFFile(paths["whole"][0]), reader.GGUFFile(paths["split"][0])
    assert split.paths == paths["split"] and len(split.parts) == 3
    assert [t.name for t in split.tensors] == [t.name for t in whole.tensors]
    for a, b in zip(whole.tensors, split.tensors):
        assert (a.tensor_type, a.shape, a.data.dtype, a.data.shape) == (b.tensor_type, b.shape, b.data.dtype, b.data.shape)
        assert a.data.tobytes() == b.data.tobytes()
    assert {t.path for t in split.tensors} == set(paths["split"])
    assert split.fields["general.name"].value() == "tiny" and split.fields["split.count"].value() == 3


def test_split_model_reads_as_one_file(tmp_path):
    paths = _split_model(tmp_path, 2)
    assert [os.path.basename(p) for p in paths["split"]] == [f"split-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
    _same_tensors(paths)
    gc.collect()  # no mapping left open: Windows can't delete or rename a mapped file
    with pytest.raises(reader.GGUFError, match=r"part 2 of 3 .*load the first part \(split-00001-of-00003.gguf\)"):
        reader.GGUFFile(paths["split"][1])
    gc.collect()
    os.remove(paths["split"][2])
    with pytest.raises(reader.GGUFError, match=r"part 3 of 3 is missing"):
        reader.GGUFFile(paths["split"][0])
    gc.collect()
    os.rename(paths["split"][0], str(tmp_path / "renamed.gguf"))
    with pytest.raises(reader.GGUFError, match="can't be found"):
        reader.GGUFFile(str(tmp_path / "renamed.gguf"))


# --------------------------------------------------------------------------------------------- errors
def _tensor_info_offset(blob, name):
    return blob.index(pack_string(name)) + 8 + len(name.encode())


def test_clear_errors(tmp_path):
    good, header = sample_file()
    cases = {}
    cases["not GGUF"] = (b"GGML" + good[4:], "not a GGUF file")
    cases["tiny"] = (b"GGUF\x03\0\0\0", "not a GGUF file")
    cases["big-endian"] = (good[:4] + struct.pack(">I", 3) + good[8:], r"big-endian GGUF \(version 3\)")
    cases["v1"] = (good[:4] + struct.pack("<I", 1) + good[8:], "version 1 files are from 2023")
    cases["v4"] = (good[:4] + struct.pack("<I", 4) + good[8:], "GGUF version 4 is not supported")
    cases["v0"] = (good[:4] + struct.pack("<I", 0) + good[8:], "GGUF version 0 is not supported")
    cases["truncated data"] = (good[:-3], r"tensor 't.scalar' ends at byte .* past the end of the file")
    cases["truncated header"] = (good[:header - 20], "header runs past the end of the file")
    off = _tensor_info_offset(good, "t.q8")  # n_dims, dims[2], type
    bad = bytearray(good)
    struct.pack_into("<I", bad, off + 4 + 16, 99)
    cases["unknown type"] = (bytes(bad), r"tensor 't.q8' has type id 99")
    bad = bytearray(good)
    struct.pack_into("<Q", bad, off + 4, 63)
    cases["block"] = (bytes(bad), r"row size 63 is not a multiple of the Q8_0 block size \(32\)")
    bad = bytearray(good)
    struct.pack_into("<I", bad, off, 9)
    cases["dims"] = (bytes(bad), "has 9 dimensions")
    cases["dup key"] = (good.replace(pack_string("i8"), pack_string("u8"), 1), "duplicate metadata key 'u8'")
    bad = bytearray(good)
    struct.pack_into("<Q", bad, off + 4 + 8, 1 << 50)
    cases["huge dim"] = (bytes(bad), "has a dimension of 1125899906842624")
    cases["dup tensor"] = (good.replace(pack_string("t.i32"), pack_string("t.f32"), 1), "duplicate tensor 't.f32'")
    cases["bad utf-8"] = (good.replace(pack_string("t.q8"), pack_string(b"t.\xff8"), 1), "tensor name .* is not valid UTF-8")
    cases["value type"] = (good.replace(pack_string("f64") + b"\x0c\0\0\0", pack_string("f64") + b"\x0d\0\0\0", 1),
                           "unknown metadata value type 13")
    cases["many tensors"] = (good[:8] + struct.pack("<Q", 2**40) + good[16:], "header claims 1099511627776 tensors")
    cases["many keys"] = (good[:16] + struct.pack("<Q", 2**62) + good[24:], "metadata keys")
    blob, _ = raw_gguf([("general.alignment", 4, 3)])
    cases["alignment"] = (blob, "invalid general.alignment")
    blob, _ = raw_gguf([("general.alignment", 5, 32)])
    cases["alignment type"] = (blob, "invalid general.alignment")
    for name, (blob, pattern) in cases.items():
        path = write(tmp_path / f"{name.replace(' ', '_')}.gguf", blob)
        with pytest.raises(reader.GGUFError, match=pattern):
            reader.GGUFFile(path)
    with pytest.raises(reader.GGUFError, match=r"empty\.gguf: not a GGUF file \(0 bytes\)"):
        reader.GGUFFile(write(tmp_path / "empty.gguf", b""))


def _zeros_file(path, head, size):
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(size)  # zeros (sparse where the filesystem can)
    return str(path)


def test_hostile_headers_stop_fast(tmp_path, monkeypatch):
    """Counts that a small file can't hold fail before any work; a file of zeros claiming many keys stops at the
    second (empty) key; a million empty strings are walked in about a second; past the budget, refused up front."""
    head = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + pack_string("k") + struct.pack("<IIQ", 9, 8, 1_000_000)
    path = _zeros_file(tmp_path / "strings.gguf", head, len(head) + 1_000_000 * 8)
    t0 = time.perf_counter()
    f = reader.GGUFFile(path)
    assert time.perf_counter() - t0 < 5 and f.fields["k"].count == 1_000_000 and f.fields["k"].strings()[-1] == ""
    del f
    monkeypatch.setattr(reader, "WALK_BUDGET", 999_999)
    t0 = time.perf_counter()
    with pytest.raises(reader.GGUFError, match="too many strings"):
        reader.GGUFFile(path)
    assert time.perf_counter() - t0 < 0.5
    path = _zeros_file(tmp_path / "keys.gguf", b"GGUF" + struct.pack("<IQQ", 3, 0, 100_000), 4 << 20)
    with pytest.raises(reader.GGUFError, match="duplicate metadata key ''"):
        reader.GGUFFile(path)


def test_fuzzed_headers(tmp_path):
    """Random damage to a valid header: the reader either reads the file or raises GGUFError, nothing else;
    values decoded later raise at most TypeError (wrong kind) or UnicodeDecodeError (as gguf-py's decode would)."""
    try:
        import resource
    except ImportError:  # Windows
        resource = None
    good, header = sample_file()
    rng = np.random.default_rng(11)
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else 0
    outcomes = {"read": 0, "GGUFError": 0}
    t0 = time.perf_counter()
    for i in range(3000):
        b = bytearray(good)
        kind = i % 3
        if kind == 0:  # flip a few bytes of the header
            for pos in rng.integers(0, header, rng.integers(1, 5)):
                b[pos] = int(rng.integers(0, 256))
        elif kind == 1:  # a huge or random 64-bit value somewhere in the header
            pos = int(rng.integers(4, header - 8))
            values = (2**64 - 1, 2**63, 2**32, 2**31 - 1, int(rng.integers(0, 2**62)))
            value = values[int(rng.integers(0, len(values)))]
            struct.pack_into("<Q", b, pos, value)
        else:  # cut the file
            b = b[:int(rng.integers(0, len(good)))]
        path = write(tmp_path / f"f{i}.gguf", bytes(b))  # a new name each time: Windows can't rewrite a mapped file
        try:
            f = reader.GGUFFile(path)
        except reader.GGUFError:
            outcomes["GGUFError"] += 1
            continue
        outcomes["read"] += 1
        for field in f.fields.values():
            for get in (field.value, field.strings, field.numbers):
                try:
                    get()
                except (TypeError, UnicodeDecodeError):
                    pass
        for t in f.tensors:
            assert t.data.nbytes == t.n_bytes
        del f
    dt = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0 if resource else 0
    assert dt < 60, f"3000 fuzzed headers took {dt:.1f}s"
    assert rss < 200 * 1024, f"peak RSS grew by {rss / 1024:.0f} MB"
    assert outcomes["read"] > 100 and outcomes["GGUFError"] > 1000, outcomes


def test_no_reference_cycle(tmp_path):
    """A dropped GGUFFile is freed by reference counting: the memory map then lives exactly as long as the tensor
    views made from it (gguf-py's reader behaves the same), not until the next cycle collection."""
    import weakref
    blob, _ = sample_file()
    path = write(tmp_path / "c.gguf", blob)
    gc.disable()
    try:
        f = reader.GGUFFile(path)
        data = f.tensors[0].data
        mm = weakref.ref(f._mm)
        ref = weakref.ref(f)
        del f
        assert ref() is None and mm() is not None  # the view keeps the mapping
        del data
        assert mm() is None
    finally:
        gc.enable()


_NO_GGUF = r"""
import importlib, sys, types
sys.modules["gguf"] = None  # import gguf now raises ImportError
pkg = types.ModuleType("gguf_kernels")
pkg.__path__ = [sys.argv[1]]
sys.modules["gguf_kernels"] = pkg
import numpy as np, torch
reader = importlib.import_module("gguf_kernels.gguf_next.format.reader")
dequant = importlib.import_module("gguf_kernels.dequant")
f = reader.GGUFFile(sys.argv[2])
out = {}
for t in f.tensors:
    assert type(t.tensor_type).__module__.startswith("gguf_kernels"), t.tensor_type
    q = torch.from_numpy(np.array(t.data))
    out[t.name] = dequant.dequantize(q, t.tensor_type, tuple(reversed(t.shape)), dtype=torch.float32)
torch.save(out, sys.argv[3])
"""


def test_works_without_gguf_py(tmp_path):
    """No gguf-py installed: the reader hands out the vendored types and the kernels use the vendored IQ tables.
    Dequantized values equal the in-process ones (where gguf-py is installed), bit for bit."""
    import subprocess
    import torch
    dequant = importlib.import_module("gguf_kernels.dequant")
    names = [n for n in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_XS", "MXFP4", "Q4_K")
             if hasattr(Q, n)]
    rng = np.random.default_rng(9)
    tensors = []
    for n in names:
        block, size = gguf.GGML_QUANT_SIZES[getattr(Q, n)]
        raw = rng.integers(0, 256, (4, size), dtype=np.uint8)
        raw[:, :2] = np.frombuffer(np.full(4, 0.01, np.float16).tobytes(), np.uint8).reshape(4, 2)  # sane fp16 scales
        tensors.append((f"t.{n}", (block, 4), int(getattr(Q, n)), raw.tobytes()))
    path = write(tmp_path / "iq.gguf", raw_gguf([], tensors)[0])
    res = subprocess.run([sys.executable, "-c", _NO_GGUF, REPO, path, str(tmp_path / "out.pt")], capture_output=True, text=True,
                         timeout=300)
    assert res.returncode == 0, res.stderr[-3000:]
    theirs = torch.load(str(tmp_path / "out.pt"))
    f = reader.GGUFFile(path)
    for t in f.tensors:
        ours = dequant.dequantize(torch.from_numpy(np.array(t.data)), t.tensor_type, tuple(reversed(t.shape)), dtype=torch.float32)
        assert torch.equal(ours.view(torch.int32), theirs[t.name].view(torch.int32)), t.name
