# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""What the loaders produce from the synthetic corpus, and from local model files (real_files)."""
import json
import os

from scenarios._util import err, sha


# ---------------------------------------------------------------------------------------------------
# state dicts: what the loaders produce from the synthetic corpus (and, with --real, from local files)
# ---------------------------------------------------------------------------------------------------

def _summarize(ctx, v, dequantize=True):
    torch, side = ctx.torch, ctx.side
    plain = torch.Tensor(v) if isinstance(v, side.ops.GGMLTensor) else v
    qtype = getattr(v, "tensor_type", None)
    d = {"cls": type(v).__name__, "dtype": str(v.dtype), "size": list(v.size()), "shape": list(v.shape),
         "qtype": getattr(qtype, "name", None if qtype is None else repr(qtype)),
         "tensor_shape": list(v.tensor_shape) if hasattr(v, "tensor_shape") else None,
         "raw": sha(plain, torch), "largest": bool(getattr(v, "is_largest_weight", False))}
    if hasattr(v, "comfy_scale"):
        d["convrot"] = [sha(v.comfy_scale, torch), int(getattr(v, "convrot_groupsize", 0) or 0), int(getattr(v, "comfy_quant_group", 0) or 0)]
    if dequantize and side.dequant.is_quantized(v):
        for name, dtype in (("deq_f32", torch.float32), ("deq_native", None)):
            try:
                y = torch.Tensor(side.dequant.dequantize_tensor(v, dtype=dtype))
                d[name] = [str(y.dtype), list(y.shape), sha(y, torch)]
            except Exception as e:
                d[name] = err(e)
    return d


def _summarize_extra(extra):
    if extra is None:
        return None
    return {"arch_str": extra.get("arch_str"), "compat": extra.get("compat"), "qtypes": extra.get("qtypes"),
            "metadata": json.loads(json.dumps(extra.get("metadata"), default=repr))}


def _load(ctx, path, kind):
    if kind == "unet":
        return ctx.side.loader.gguf_sd_loader(path)
    return ctx.side.loader.gguf_clip_loader(path), None


def state_dicts(ctx):
    manifest = json.load(open(os.path.join(ctx.corpus, "manifest.json")))
    return {}, {"files": _summarize_files(ctx, [(e["name"], os.path.join(ctx.corpus, e["name"]), e["kind"], True)
                                               for e in manifest["files"]])}


def real_files(ctx):
    """Local model files (bench/compare.py --real): raw bytes of every tensor, dequantized samples. Files in a
    text_encoders or clip folder go through the CLIP loader (which also merges their mmproj), the rest through
    the diffusion-model loader."""
    jobs = []
    for p in ctx.real:
        parts = os.path.normpath(p).split(os.sep)
        jobs.append((os.path.basename(p), p, "clip" if "text_encoders" in parts or "clip" in parts else "unet", False))
    return {}, {"files": _summarize_files(ctx, jobs)}


def _summarize_files(ctx, jobs):
    files = {}
    for name, path, kind, small in jobs:
        try:
            sd, extra = _load(ctx, path, kind)
        except Exception as e:
            files[name] = {"error": err(e)}
            continue
        seen, tensors = {}, {}
        for k, v in sd.items():
            q = getattr(getattr(v, "tensor_type", None), "name", None)
            # local files: dequantize a sample (first 3 tensors of each type) to keep the run short
            sample = small or seen.setdefault(q, 0) < 3
            seen[q] = seen.get(q, 0) + 1
            tensors[k] = _summarize(ctx, v, dequantize=sample)
        files[name] = {"keys": list(sd.keys()), "tensors": tensors, "extra": _summarize_extra(extra)}
        del sd
    return files


