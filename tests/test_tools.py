# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
The tools (PLAN.md M12). No ComfyUI needed, except for the loading test at the end:

    python -m pytest tests/test_tools.py

- tools/lcpp.patch is what tools/lcpp_patch.py writes from tools/lcpp.patch.in and the registry's table
  (gguf_next/arch/lcpp.py), byte for byte. The table holds exactly the architectures tools/convert.py writes, the
  loader accepts all of them, and an architecture added to it lands in every list of the patch, hunk headers right.
- tools/convert.py (one tensor at a time) writes the bytes 0.2 M11's converter wrote (tests/reference/convert_m11.py)
  on synthetic models covering its rules: bf16 (with NaN payloads, infinities, subnormals, signed zeros), f32, f16,
  fp8 tensors; 1-D, 0-D, small and bare tensors; high-precision and ignored keys; the prefixes it strips; SDXL's
  rearranged conv weights with their shapes in the metadata; .safetensors and .pt files (zip and legacy).
- Intended differences from M11: integer and bool tensors keep their values in a GGUF integer type (M11 wrote them
  as F16), and only keys that start with the prefix lose it (M11 also renamed keys holding it elsewhere).
- A tensor with more than 4 dims: the old converter left it out of the file (to fix_5d_tensors_<arch>.safetensors);
  now it is written as 4 dims with its shape in the metadata, and the file loads exactly as the old converter's file
  after the old fix_5d_tensors.py; the new fix_5d_tensors.py gives the same from an old raw file (ComfyUI needed).
"""
import importlib
import importlib.util
import os
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
gguf = pytest.importorskip("gguf")


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def lcpp_patch():
    return _module("lcpp_patch_tool", os.path.join(REPO, "tools", "lcpp_patch.py"))


@pytest.fixture(scope="module")
def new():
    pytest.importorskip("safetensors")
    return _module("convert_m12", os.path.join(REPO, "tools", "convert.py"))


@pytest.fixture(scope="module")
def ref():
    pytest.importorskip("safetensors")
    return _module("convert_m11", os.path.join(REPO, "tests", "reference", "convert_m11.py"))


# ------------------------------------------------------------------------------------------------- lcpp.patch
def test_lcpp_patch_is_generated(lcpp_patch):
    with open(os.path.join(REPO, "tools", "lcpp.patch.in"), encoding="utf-8", newline="") as f:
        template = f.read()
    with open(os.path.join(REPO, "tools", "lcpp.patch"), encoding="utf-8", newline="") as f:
        committed = f.read()
    assert lcpp_patch.render(template) == committed.replace("\r\n", "\n"), "tools/lcpp.patch is stale: run python tools/lcpp_patch.py"
    # a CRLF checkout (git's autocrlf on Windows) of the template renders the same patch
    assert lcpp_patch.render(template.replace("\n", "\r\n")) == lcpp_patch.render(template)


def test_lcpp_archs_match_the_converter(lcpp_patch):
    sys.path.insert(0, REPO)
    try:
        diffusion = importlib.import_module("gguf_next.arch.diffusion")
    finally:
        sys.path.remove(REPO)
    reg = lcpp_patch.registry
    written = {cls.arch for cls in diffusion.arch_list} | {"comfy_dit"}  # convert.py --arch comfy_dit
    assert set(reg.ARCH_NAMES) == written
    assert len(reg.ARCH_NAMES) == len(set(reg.ARCH_NAMES))
    assert set(reg.ARCH_NAMES) <= diffusion.IMG_ARCH_LIST  # the loader accepts what the patch quantizes
    suffixes = [s for _, s, _ in reg.ARCHS]
    assert len(suffixes) == len(set(suffixes)) and all(re.fullmatch(r"[A-Z0-9_]+", s) for s in suffixes)
    for _, _, rules in reg.ARCHS:
        assert isinstance(rules, reg.Rules) or rules in reg.KEEP_LISTS


def _hunks(patch):
    """[(file, old_start, old_count, new_start, new_count, lines)] parsed independently of the generator."""
    out, path = [], None
    lines = patch.split("\n")[:-1]
    i = 0
    while i < len(lines):
        if lines[i].startswith("diff --git "):
            path = lines[i].split(" b/")[-1]
        m = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", lines[i])
        if m:
            j = i + 1
            while j < len(lines) and not lines[j].startswith(("@@ ", "diff --git ")):
                j += 1
            out.append((path, int(m[1]), int(m[2] or 1), int(m[3]), int(m[4] or 1), lines[i + 1:j]))
            i = j
        else:
            i += 1
    return out


def _check_hunks(patch):
    delta = {}
    for path, old_start, old_count, new_start, new_count, body in _hunks(patch):
        old = sum(1 for line in body if line[:1] in (" ", "-"))
        new = sum(1 for line in body if line[:1] in (" ", "+"))
        assert (old, new) == (old_count, new_count), (path, old_start)
        assert new_start == old_start + delta.get(path, 0), (path, old_start)
        delta[path] = delta.get(path, 0) + new - old


def test_lcpp_patch_grows_with_the_table(lcpp_patch, monkeypatch):
    reg = lcpp_patch.registry
    with open(os.path.join(REPO, "tools", "lcpp.patch.in"), encoding="utf-8", newline="") as f:
        template = f.read()
    before = lcpp_patch.render(template)
    _check_hunks(before)
    archs = list(reg.ARCHS)
    archs.insert(len(archs) - 1, ("new_dit", "NEW_DIT", reg.GENERIC))
    archs.insert(3, ("new_unet", "NEW_UNET", reg.Rules(("conv_in.",), ("out.weight",))))
    monkeypatch.setattr(reg, "ARCHS", tuple(archs))
    after = lcpp_patch.render(template)
    _check_hunks(after)
    added = sorted(line for line in after.split("\n") if "NEW_DIT" in line)
    name = f'+    {{ {"LLM_ARCH_NEW_DIT,":<23}"new_dit" }},'  # aligned with the longest, LLM_ARCH_QWEN_IMAGE21
    # enum, name, and a case in the image, rope and generic switches
    assert added == sorted(["+    LLM_ARCH_NEW_DIT,", name] + ["+        case LLM_ARCH_NEW_DIT:"] * 3)
    assert '+            keep  = { "conv_in." };' in after and '+            exact = { "out.weight" };' in after
    assert after.count("NEW_UNET") == 5  # enum, name, image and rope switches, its own rules case (not generic)
    assert len(after.split("\n")) == len(before.split("\n")) + 5 + 5 + 3  # + the rules case's keep, exact, break


# ------------------------------------------------------------------------------------------------- convert.py
def _bf16(values, shape):
    bits = np.array(values, dtype=np.uint16)
    return torch.from_numpy(bits.view(np.int16).copy()).view(torch.bfloat16).reshape(shape)


def _special_bf16(shape, seed):
    g = torch.Generator().manual_seed(seed)
    t = (torch.randn(shape, generator=g) * 0.05).to(torch.bfloat16)
    flat = t.view(-1).view(torch.int16)
    specials = [0x7F81, 0xFFC1, 0x7FC0, 0x7F80, 0xFF80, 0x0001, 0x8001, 0x8000, 0x0000, 0x7F7F, 0x0080]
    flat[:len(specials)] = torch.from_numpy(np.array(specials, dtype=np.uint16).view(np.int16))
    return t


def _models(seed=0):
    """{name: (state dict, suffix, save options)} covering the converter's rules."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) * 0.05  # noqa: E731
    pre = "model.diffusion_model."
    flux = {
        pre + "double_blocks.0.img_attn.proj.weight": r(256, 512).bfloat16(),
        pre + "double_blocks.0.img_attn.qkv.weight": _special_bf16((768, 256), seed),
        pre + "double_blocks.0.img_attn.qkv.bias": r(768).bfloat16(),
        pre + "double_blocks.0.img_mlp.0.weight": r(512, 256).bfloat16(),
        pre + "img_in.weight": r(256, 64),  # f32 -> F16
        pre + "final_layer.linear.weight": r(64, 256).half(),  # f16 stays F16
        pre + "small.weight": r(16, 32).bfloat16(),  # 512 elements -> F32
        pre + "guidance_in.scale": r(8, 256).bfloat16(),  # a bare parameter -> F32
        pre + "lora.weight": r(64, 64).to(torch.float8_e4m3fn),  # fp8 -> F16
        # integer tensors: written natively since M11 (test_integer_tensors_keep_their_values), not compared here
        pre + "scalar": torch.tensor(3.5),
        "first_stage_model.decoder.weight": r(4, 4).bfloat16(),  # dropped with the prefix
    }
    sdxl = {f"input_blocks.{i}.0.op.weight": r(320, 320, 3, 3).half() for i in (3, 6)}  # rearranged: shape in metadata
    sdxl.update({f"output_blocks.{i}.2.conv.weight": r(320, 320, 3, 3).half() for i in (2, 5)})
    sdxl.update({"label_emb.0.0.weight": r(1280, 2816), "out.2.bias": r(4), "odd.weight": r(10, 30).half()})
    cosmos = {"net.blocks.0.mlp.layer1.weight": r(512, 256).bfloat16(),
              "net.blocks.0.adaln_modulation_cross_attn.1.weight": r(256, 768).bfloat16(),
              "net.blocks.0.self_attn._extra_state": torch.zeros(4, dtype=torch.uint8),  # ignored
              "net.pos_embedder.dim_spatial_range": r(64, 32).bfloat16()}  # high precision -> F32
    qwen = {f"transformer_blocks.{i}.img_mod.1.weight": r(128, 256).bfloat16() for i in range(22)}
    qwen.update({"txt_norm.weight": r(256).bfloat16(), "transformer_blocks.0.attn.to_q.weight": r(256, 256).bfloat16()})
    return {
        "flux": (flux, ".safetensors", {}),
        "sdxl": (sdxl, ".safetensors", {}),
        "cosmos": (cosmos, ".safetensors", {}),
        "qwen_pt": ({"model": qwen}, ".pt", {}),
        "qwen_legacy_pt": ({"module": qwen}, ".ckpt", {"_use_new_zipfile_serialization": False}),
    }


def _save(sd, path, opts):
    if path.endswith(".safetensors"):
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in sd.items()}, path)
    else:
        torch.save(sd, path, **opts)


def _convert(module, src, dst, workdir, monkeypatch, arch=None):
    monkeypatch.chdir(workdir)  # the old converter writes its 5-D fix files here
    module.convert_file(src, dst, interact=False, overwrite=True, arch=arch)
    with open(dst, "rb") as f:
        return f.read()


def _torch_loads_legacy_safely():
    """torch 2.16 and newer refuse a pre-zipfile checkpoint with weights_only=True."""
    import io
    import pickle
    buf = io.BytesIO()
    torch.save({"x": torch.zeros(1)}, buf, _use_new_zipfile_serialization=False)
    buf.seek(0)
    try:
        torch.load(buf, weights_only=True)
    except pickle.UnpicklingError:
        return False
    return True


@pytest.mark.parametrize("model", ["flux", "sdxl", "cosmos", "qwen_pt", "qwen_legacy_pt"])
def test_convert_writes_the_same_bytes(new, ref, model, tmp_path, monkeypatch):
    sd, suffix, opts = _models()[model]
    src = str(tmp_path / f"{model}{suffix}")
    _save(sd, src, opts)
    if model == "qwen_legacy_pt" and not _torch_loads_legacy_safely():
        # neither converter can read it safely: the new one stops with an explanation and leaves no file
        with pytest.raises(RuntimeError, match="old-format PyTorch checkpoint"):
            _convert(new, src, str(tmp_path / "new.gguf"), tmp_path, monkeypatch)
        assert not os.path.exists(tmp_path / "new.gguf") and not os.path.exists(tmp_path / "new.gguf.part")
        return
    want = _convert(ref, src, str(tmp_path / "ref.gguf"), tmp_path, monkeypatch)
    got = _convert(new, src, str(tmp_path / "new.gguf"), tmp_path, monkeypatch)
    assert got == want
    assert not os.path.exists(tmp_path / "new.gguf.part")


def test_bf16_copy_matches_gguf_py(new):
    """The bf16 -> BF16 copy against gguf-py's float32 -> BF16 conversion, on every special value class."""
    t = _special_bf16((64, 256), 7)
    plan = new.plan_tensor("x.weight", torch.bfloat16, tuple(t.shape), new.ModelFlux())
    assert plan.qtype == gguf.GGMLQuantizationType.BF16
    got = new.convert_tensor(plan, t)
    want = gguf.quants.quantize(t.float().numpy(), gguf.GGMLQuantizationType.BF16)
    assert got.dtype == want.dtype and got.shape == want.shape and np.array_equal(got, want)
    quieted = got.view(np.uint16).reshape(-1)[:2]
    assert list(quieted) == [0x7FC1, 0xFFC1]  # gguf-py sets the quiet bit of a signaling NaN


def test_failed_conversion_leaves_no_file(new, tmp_path, monkeypatch):
    sd, suffix, opts = _models()["flux"]
    src = str(tmp_path / f"m{suffix}")
    _save(sd, src, opts)

    def fail(plan, tensor):
        raise RuntimeError("disk full")
    monkeypatch.setattr(new, "convert_tensor", fail)
    with pytest.raises(RuntimeError):
        new.convert_file(src, str(tmp_path / "out.gguf"), interact=False, overwrite=True)
    assert os.listdir(tmp_path) == [os.path.basename(src)]


# ------------------------------------------------------------------------------------------------- 5-D tensors
def _wan(seed=1):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) * 0.05  # noqa: E731
    return {
        "blocks.0.self_attn.norm_q.weight": r(256).bfloat16(),
        "blocks.0.self_attn.q.weight": r(256, 256).bfloat16(),
        "text_embedding.2.weight": r(256, 256).bfloat16(),
        "head.modulation": r(1, 2, 256).bfloat16(),
        "patch_embedding.weight": r(256, 16, 1, 2, 2).bfloat16(),  # Conv3d: 5 dims
        "patch_embedding.bias": r(256).bfloat16(),
        "head.head.weight": r(64, 256).bfloat16(),
    }


def test_5d_tensor_written_as_4d(new, tmp_path, monkeypatch):
    from safetensors.torch import save_file
    src = str(tmp_path / "wan.safetensors")
    save_file(_wan(), src)
    _convert(new, src, str(tmp_path / "wan.gguf"), tmp_path, monkeypatch)
    assert not [f for f in os.listdir(tmp_path) if f.startswith("fix_5d")]
    sys.path.insert(0, REPO)
    try:
        reader = importlib.import_module("gguf_next.format.reader")
    finally:
        sys.path.remove(REPO)
    f = reader.GGUFFile(str(tmp_path / "wan.gguf"))
    t = next(t for t in f.tensors if t.name == "patch_embedding.weight")
    assert t.tensor_type.name == "F32" and tuple(reversed(t.shape)) == (256, 16, 1, 4)
    assert f.get_field("comfy.gguf.orig_shape.patch_embedding.weight").numbers() == [256, 16, 1, 2, 2]
    assert np.array_equal(t.data.reshape(256, 16, 1, 2, 2), _wan()["patch_embedding.weight"].float().numpy())


def _loaded(loader, path):
    sd, _ = loader.gguf_sd_loader(path)
    return {k: (getattr(v, "tensor_type", None), tuple(getattr(v, "tensor_shape", v.shape)),
                bytes(torch.Tensor(v).contiguous().view(torch.uint8).numpy())) for k, v in sd.items()}


def test_5d_file_loads_as_the_old_flow(new, ref, _comfy, tmp_path, monkeypatch):
    """New converter == old converter + old fix_5d_tensors.py == old converter + new fix_5d_tensors.py, as loaded."""
    from safetensors.torch import save_file
    loader = importlib.import_module("gguf_pack.loader")
    src = str(tmp_path / "wan.safetensors")
    save_file(_wan(), src)
    _convert(new, src, str(tmp_path / "new.gguf"), tmp_path, monkeypatch)
    _convert(ref, src, str(tmp_path / "raw.gguf"), tmp_path, monkeypatch)
    fix = str(tmp_path / "fix_5d_tensors_wan.safetensors")
    assert os.path.isfile(fix)  # the old converter's side file
    old_fix = os.path.join(REPO, "tests", "reference", "fix_5d_tensors_m11.py")
    subprocess.run([sys.executable, old_fix, "--src", "raw.gguf", "--dst", "old_fixed.gguf", "--fix", fix],
                   cwd=tmp_path, check=True, capture_output=True)
    subprocess.run([sys.executable, os.path.join(REPO, "tools", "fix_5d_tensors.py"), "--src", "raw.gguf", "--dst",
                    "new_fixed.gguf", "--fix", fix], cwd=tmp_path, check=True, capture_output=True)
    want = _loaded(loader, str(tmp_path / "old_fixed.gguf"))
    assert want["patch_embedding.weight"][1] == (256, 16, 1, 2, 2)
    assert _loaded(loader, str(tmp_path / "new.gguf")) == want
    assert _loaded(loader, str(tmp_path / "new_fixed.gguf")) == want


def test_strip_prefix_only_at_the_start(new):
    sd = {"model.blocks.0.weight": 1, "model.blocks.0.inner_model.proj.weight": 2, "cond_stage_model.t.weight": 3}
    assert new.strip_prefix(sd) == {"blocks.0.weight": 1, "blocks.0.inner_model.proj.weight": 2}
    sd = {"model.diffusion_model.a.model.diffusion_model.b": 1, "first_stage_model.decoder.weight": 2}
    assert new.strip_prefix(sd) == {"a.model.diffusion_model.b": 1}


def _int_model():
    return {
        "double_blocks.0.img_attn.proj.weight": torch.randn(256, 512).bfloat16(),  # flux fingerprint
        "double_blocks.0.img_attn.qkv.weight": torch.randn(768, 256).bfloat16(),
        "pos_ids": torch.arange(5000, dtype=torch.int64).reshape(10, 500) * 3,  # past fp16's exact integers
        "index": torch.tensor([-7, 2 ** 31 - 1, 0], dtype=torch.int32),
        "codes": torch.arange(256, dtype=torch.int16).to(torch.uint8),  # 0..255
        "mask": torch.tensor([[True, False], [False, True]]),
        "small": torch.tensor([-3, 4], dtype=torch.int8),
        "scalar": torch.tensor(3.5),  # 0-D
    }


def test_integer_tensors_keep_their_values(new, tmp_path, monkeypatch):
    from safetensors.torch import save_file
    sd = _int_model()
    src = str(tmp_path / "ints.safetensors")
    save_file(sd, src)
    _convert(new, src, str(tmp_path / "ints.gguf"), tmp_path, monkeypatch)
    sys.path.insert(0, REPO)
    try:
        reader = importlib.import_module("gguf_next.format.reader")
    finally:
        sys.path.remove(REPO)
    tensors = {t.name: t for t in reader.GGUFFile(str(tmp_path / "ints.gguf")).tensors}
    want = {"pos_ids": "I64", "index": "I32", "codes": "I16", "mask": "I8", "small": "I8"}
    for name, qtype in want.items():
        t = tensors[name]
        assert t.tensor_type.name == qtype, name
        assert np.array_equal(t.data.reshape(tuple(sd[name].shape)), sd[name].to(torch.int64).numpy()), name
    assert tensors["scalar"].tensor_type.name == "F32" and tensors["scalar"].shape == ()


def test_integer_and_0d_tensors_load(new, _comfy, tmp_path, monkeypatch):
    """What the converter writes for integer and 0-D tensors loads, with the same values (a 0-D tensor raised a
    TypeError in the loader)."""
    from safetensors.torch import save_file
    loader = importlib.import_module("gguf_pack.loader")
    sd = _int_model()
    src = str(tmp_path / "ints.safetensors")
    save_file(sd, src)
    _convert(new, src, str(tmp_path / "ints.gguf"), tmp_path, monkeypatch)
    got, _ = loader.gguf_sd_loader(str(tmp_path / "ints.gguf"))
    for name in ("pos_ids", "index", "codes", "mask", "small"):
        assert type(got[name]) is torch.Tensor and not got[name].is_floating_point(), name
        assert torch.equal(got[name].to(torch.int64), sd[name].to(torch.int64)), name
    assert tuple(got["scalar"].shape) == () and float(torch.Tensor(got["scalar"])) == 3.5


def test_tools_run_as_scripts(tmp_path):
    for tool in ("convert.py", "fix_5d_tensors.py", "lcpp_patch.py"):
        res = subprocess.run([sys.executable, os.path.join(REPO, "tools", tool), "--help"], capture_output=True, text=True,
                             cwd=tmp_path)
        assert res.returncode == 0, (tool, res.stderr[-2000:])
    res = subprocess.run([sys.executable, os.path.join(REPO, "tools", "lcpp_patch.py"), "--check"], capture_output=True,
                         text=True, cwd=tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr


def test_banned_key_moves_on_to_the_next_arch(new):
    """Qwen-Image-Edit-2511 has the key that marks a diffusers-format Flux (attn.norm_added_k): detection goes on to
    Qwen-Image instead of refusing the file. A diffusers Flux, which no other architecture matches, is still refused."""
    qwen_edit = {"txt_norm.weight", "transformer_blocks.0.img_mod.1.weight", "transformer_blocks.0.attn.norm_added_k.weight"}
    assert new.detect_arch(qwen_edit).arch == "qwen_image"
    with pytest.raises(AssertionError, match="not allowed for conversion"):
        new.detect_arch({"transformer_blocks.0.attn.norm_added_k.weight", "x_embedder.weight"})
    with pytest.raises(AssertionError, match="Unknown model architecture"):
        new.detect_arch({"something.unknown.weight"})


def _zero_element_model():
    sd = {f"transformer_blocks.{i}.img_mod.1.weight": torch.randn(128, 256).bfloat16() for i in range(2)}
    sd["txt_norm.weight"] = torch.randn(256).bfloat16()
    sd["__index_timestep_zero__"] = torch.zeros(0, 1, 1, 1).bfloat16()  # Qwen-Image-Edit-2511's 0-element marker
    return sd


def test_zero_element_tensor_is_kept(new, _comfy, tmp_path, monkeypatch):
    """A 0-element tensor is written with its full shape and no data, and loads with that shape."""
    from safetensors.torch import save_file
    src = str(tmp_path / "edit.safetensors")
    save_file(_zero_element_model(), src)
    _convert(new, src, str(tmp_path / "edit.gguf"), tmp_path, monkeypatch)
    loader = importlib.import_module("gguf_pack.loader")
    got, _ = loader.gguf_sd_loader(str(tmp_path / "edit.gguf"))
    marker = got["__index_timestep_zero__"]
    assert tuple(marker.shape) == (0, 1, 1, 1) and marker.numel() == 0
    assert tuple(got["txt_norm.weight"].shape) == (256,)
