# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
The dynamic VRAM backend (PLAN.md M7), with a ComfyUI checkout (CPU is enough):

    COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/test_dynamic.py

- File slices: every GGUF tensor the dynamic path hands to ComfyUI that views the file unchanged is marked with
  where its bytes lie, and ComfyUI's own reader (comfy.memory_management.read_tensor_file_slice_into) reads exactly
  those bytes back from the file. Tensors the loader built anew are not marked.
"""
import importlib

import numpy as np
import pytest
import torch
import gguf

from test_loader import write_gguf

Q = gguf.GGMLQuantizationType


@pytest.fixture
def dynamic(_comfy):
    d = importlib.import_module("gguf_pack.dynamic")
    if d.QuantizedTensor is None:
        pytest.skip("comfy_kitchen not installed")
    return d


@pytest.fixture
def fileslice(_comfy):
    f = importlib.import_module("gguf_pack.gguf_next.dynamic.fileslice")
    mm = pytest.importorskip("comfy.memory_management", reason="ComfyUI before comfy-aimdo (v0.12)")
    if not hasattr(mm, "TensorFileSlice"):
        pytest.skip("ComfyUI before file slices (v0.18)")
    return f


def _model(tmp_path):
    rng = np.random.default_rng(5)
    t = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    return write_gguf(tmp_path / "dit.gguf", "flux", {
        "double_blocks.0.img_attn.qkv.weight": t(96, 256), "double_blocks.0.img_attn.proj.weight": t(64, 256),
        "double_blocks.0.img_mlp.0.weight": t(32, 512), "double_blocks.0.img_attn.proj.bias": t(64),
        "final_layer.linear.weight": t(16, 64).astype(np.float16),
    }, quant={"double_blocks.0.img_attn.qkv.weight": Q.Q4_0, "double_blocks.0.img_attn.proj.weight": Q.Q8_0,
              "double_blocks.0.img_mlp.0.weight": Q.Q5_1})


def _raw(t):
    data = getattr(t, "_qdata", t)
    return data, data.contiguous().view(torch.uint8).reshape(-1)


def test_file_slices_read_back_the_same_bytes(_comfy, dynamic, fileslice, tmp_path):
    loader = importlib.import_module("gguf_pack.loader")
    mm = importlib.import_module("comfy.memory_management")
    path = _model(tmp_path)
    sd, _ = loader.gguf_sd_loader(path)
    qsd = dynamic.quantized_state_dict(sd)
    assert any(isinstance(t, dynamic.QuantizedTensor) for t in qsd.values())
    assert fileslice.annotate(qsd.values()) == len(qsd)  # every tensor of this file is a view of it
    assert fileslice.annotate(qsd.values()) == 0  # marked once
    with open(path, "rb") as f:
        blob = f.read()
    for key, t in qsd.items():
        data, raw = _raw(t)
        info = data.untyped_storage()._comfy_tensor_file_slice
        assert info.size == raw.numel() and blob[info.offset:info.offset + info.size] == raw.numpy().tobytes(), key
        dest = torch.empty_like(data)
        assert mm.read_tensor_file_slice_into(data, dest), key  # ComfyUI's reader, from the file
        assert torch.equal(dest.view(torch.uint8), data.view(torch.uint8)), key
    # QuantizedTensors go through their raw blocks, the layout parameters are copied
    q = qsd["double_blocks.0.img_attn.qkv.weight"]
    dest = dynamic.QuantizedTensor(torch.empty_like(q._qdata), dynamic.LAYOUT, q._params)
    assert mm.read_tensor_file_slice_into(q, dest) and torch.equal(dest._qdata, q._qdata)
    assert torch.equal(dest.dequantize(), q.dequantize())


def test_copies_are_not_file_slices(_comfy, dynamic, fileslice, tmp_path):
    loader = importlib.import_module("gguf_pack.loader")
    sd, _ = loader.gguf_sd_loader(_model(tmp_path))
    w = sd["double_blocks.0.img_attn.proj.bias"]
    copy, part = torch.Tensor(w).clone(), torch.Tensor(w)[1:]  # new memory; a view, not its whole storage
    assert fileslice.annotate([copy, part, None]) == 0
    assert getattr(copy.untyped_storage(), "_comfy_tensor_file_slice", None) is None
    assert getattr(part.untyped_storage(), "_comfy_tensor_file_slice", None) is None


def test_supported_needs_aimdo(_comfy, fileslice, monkeypatch):
    mm = importlib.import_module("comfy.memory_management")
    monkeypatch.setattr(mm, "aimdo_enabled", False)
    assert not fileslice.supported()
    monkeypatch.setattr(mm, "aimdo_enabled", True)
    assert fileslice.supported()
