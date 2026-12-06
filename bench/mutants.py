# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Mutation test of the comparators (PLAN.md M2): copies of 0.1.3 with one deliberate change each go through
bench/compare.py, and through bench/e2e.py where a change can only show end to end, as the candidate. Every
change that alters what a user gets must be flagged; the controls must not be.

    python bench/mutants.py --comfy ~/ComfyUI --dry-run                 # every edit applies exactly once
    python bench/mutants.py --comfy ~/ComfyUI                           # all of them: 2 to 3 hours
    python bench/mutants.py --comfy ~/ComfyUI ctl-noop k-q4k-fused      # only these

The edits are written against 0.1.3's source, and the copies start from 0.1.3 extracted from git, so the test
keeps working while the current code changes. Copies, logs and reports go to .cache/mutants, the results to
.cache/mutants/results.json. "expect" lists the comparators that flagged each change in M2 (information
only): the verdict is flagged or not. Exit status 0 when every change is flagged and no control is.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

ROOT = os.path.join(common.CACHE, "mutants")
COPY = ["__init__.py", "nodes.py", "ops.py", "loader.py", "dequant.py", "memory.py", "dynamic.py", "tools",
        "requirements.txt", "pyproject.toml", "LICENSE", "NOTICE"]
M = []


def mut(name, edits, devices="cpu", e2e=False, expect=(), note=""):
    """edits: (file, old, new), old must occur exactly once. e2e: False, True (every configuration) or one
    configuration of bench/e2e.py."""
    M.append({"name": name, "edits": edits, "devices": devices, "e2e": e2e, "expect": list(expect), "note": note})


# --- controls: must be identical everywhere ---
mut("ctl-noop", [], devices="cpu,cuda", e2e=True, note="unmodified copy")
mut("ctl-comment", [("dequant.py", "# Legacy Quants #", "# Legacy Quants (block formats) #")])
mut("ctl-refactor-q8", [("dequant.py", "    x = x.view(torch.int8)\n    return (d * x)", "    x = x.view(torch.int8)\n    return torch.mul(d, x)")],
    devices="cpu,cuda", note="same op spelled differently")

# --- kernels ---
mut("k-q4k-fused", [("dequant.py", "    return (d * qs - dm).reshape((n_blocks, QK_K))",
                     "    return torch.addcmul(-dm, d, qs.to(d.dtype)).reshape((n_blocks, QK_K))")],
    devices="cpu,cuda", e2e=True, expect=["kernels", "state_dicts", "layers", "lora", "compile", "interop", "e2e"],
    note="fused multiply-add: one rounding instead of two")
mut("k-q8_0-fp32-scale", [("dequant.py", "    d = _f16(d, dtype)\n    x = x.view(torch.int8)\n    return (d * x)",
                           "    d = _f16(d, torch.float32)\n    x = x.view(torch.int8)\n    return (d * x).to(dtype or torch.float16)")],
    devices="cpu,cuda", expect=["kernels", "layers", "compile", "interop"], note="Q8_0 scale product in fp32: only bf16 compute changes")
mut("k-iq4nl-nan-canonical", [("dequant.py", "    return d * _kvalues(d.device)[qs]",
                               "    d = torch.where(d.isnan(), torch.full_like(d, float('nan')), d)\n    return d * _kvalues(d.device)[qs]")],
    devices="cpu,cuda", expect=["kernels"], note="canonical NaN instead of the scale's payload")
mut("k-q4_0-signed-zero", [("dequant.py", "    qs = (qs & 0x0F).reshape((n_blocks, -1)).to(torch.int8) - 8\n    return (d * qs)",
                            "    qs = (qs & 0x0F).reshape((n_blocks, -1)).to(torch.int8) - 8\n    return (d * qs) + 0.0")],
    devices="cpu,cuda", expect=["kernels", "state_dicts"], note="-0.0 becomes +0.0, nothing else")
mut("s-deq-shape-native", [("dequant.py", "        return dequantize(tensor.data, qtype, oshape, dtype=dequant_dtype).to(dtype)",
                            "        out = dequantize(tensor.data, qtype, oshape, dtype=dequant_dtype).to(dtype)\n        return out.reshape(-1) if dtype is None else out")],
    expect=["kernels", "state_dicts"], note="same bytes, flat shape, only when no dtype is asked for")

# --- layers ---
mut("l-target-ignored", [("dequant.py", '        dequant_dtype = dtype if dequant_dtype == "target" else dequant_dtype',
                          '        dequant_dtype = None if dequant_dtype == "target" else dequant_dtype')],
    devices="cpu,cuda", e2e=True, expect=["layers", "interop", "e2e"])
mut("l-linear-bias-separate", [("ops.py", "            weight, bias = self.cast_bias_weight(input)\n            return torch.nn.functional.linear(input, weight, bias)",
                                "            weight, bias = self.cast_bias_weight(input)\n            out = torch.nn.functional.linear(input, weight)\n            return out if bias is None else out + bias")],
    devices="cpu,cuda", e2e=True, expect=["layers", "lora", "compile", "interop", "e2e"], note="bias added after the GEMM instead of fused")
mut("l-embed-gather-fp32", [("ops.py", "            out = dequantize(rows, w.tensor_type, (idx.shape[0], w.tensor_shape[1]), dtype=deq_dtype)",
                             "            out = dequantize(rows, w.tensor_type, (idx.shape[0], w.tensor_shape[1]), dtype=deq_dtype or torch.float32)")],
    devices="cpu,cuda", e2e=True, expect=["layers", "e2e"], note="row gather computes in fp32 instead of the kernel's native precision")

# --- LoRA ---
mut("r-lora-weight-dtype", [("ops.py", "                weight = comfy.lora.calculate_weight(patch_list, weight, key)\n",
                             "                weight = comfy.lora.calculate_weight(patch_list, weight, key, intermediate_dtype=weight.dtype)\n")],
    devices="cpu,cuda", e2e=True, expect=["lora", "interop", "e2e"], note="LoRA math in the weight dtype instead of fp32")
mut("r-patch-dtype-node-default", [("nodes.py", "        ops.Linear.patch_dtype = _dtype_option(patch_dtype)",
                                    "        ops.Linear.patch_dtype = _dtype_option(patch_dtype) or torch.float16")],
    e2e=True, expect=["e2e"], note="node-level default only")
mut("r-offsets-dropped", [("nodes.py", "            out_weight.patches = [(patches, key)]",
                           "            out_weight.patches = [([p[:3] + (None,) + p[4:] for p in patches], key)]")],
    expect=["lora"], note="offset keys (fused qkv) patch the whole weight")
mut("n-lowvram-lora-dropped", [("nodes.py", "        super().load(*args, force_patch_weights=True, **kwargs)",
                                "        super().load(*args, force_patch_weights=force_patch_weights, **kwargs)")],
    e2e="partial", expect=["lora", "e2e"],
    note="offloaded layers get ComfyUI's LowVramPatch, which GGML layers never call: the LoRA is lost under partial load")

# --- compile ---
mut("p-compile-dynamic", [("dequant.py", "        cfn = torch.compile(fn, dynamic=None, fullgraph=False)",
                           "        cfn = torch.compile(fn, dynamic=True, fullgraph=False)")],
    devices="cpu,cuda", expect=["compile_kernels"],
    note="0.1.3's comment: miscompiles Q2_K/Q3_K/Q6_K/TQ* on torch 2.11 (still on 2.12.1 with bf16 dequant)")
mut("p-plain-removed", [("ops.py", "        out = (_plain(out[0]), _plain(out[1])) + tuple(out[2:]) # tensors, fused kernels under torch.compile reject the subclass",
                         "        pass")],
    e2e="compile", expect=["e2e"], note="TorchCompileModel on Anima needs plain tensors")

# --- interop / memory accounting ---
mut("i-temp-weight-removed", [("ops.py", '            destination[prefix + "temp.weight"] = temp', "            pass")],
    e2e="default", expect=["interop", "nodes", "e2e"], note="also shrinks model_size (MB loaded)")
mut("m-temp-fp32", [("ops.py", '            dtype = self.dequant_dtype if self.dequant_dtype and self.dequant_dtype != "target" else torch.float16',
                     '            dtype = self.dequant_dtype if self.dequant_dtype and self.dequant_dtype != "target" else torch.float32')],
    e2e="default", expect=["nodes", "e2e"], note="R2 accounting change: model_size grows by the largest layer in fp16")
mut("m-reserve-x5", [("memory.py", "    return max((_dequant_peak_bytes(w) for w in tensors), default=0)",
                      "    return 5 * max((_dequant_peak_bytes(w) for w in tensors), default=0)")],
    e2e=True, expect=["nodes"], note="VRAM reserve 173 MB -> 863 MB on Anima")
mut("m-reserve-sum", [("memory.py", "    return max((_dequant_peak_bytes(w) for w in tensors), default=0)",
                       "    return sum(_dequant_peak_bytes(w) for w in tensors)")],
    e2e=True, expect=["nodes", "e2e"], note="VRAM reserve ~11 GB: everything offloaded, cfg 4 batching flips")

# --- nodes / options ---
mut("n-model-dtype-swap", [("nodes.py", '            model_options["dtype"] = _dtype_option(model_dtype)',
                            '            model_options["dtype"] = torch.float16 if model_dtype == "bfloat16" else _dtype_option(model_dtype)')],
    e2e="default", expect=["nodes", "e2e"], note="model_dtype mapping")
mut("n-dynamic-fp32-compute", [("dynamic.py", "                out = dequantize(qdata, qtype, params.orig_shape, dtype=None)",
                                "                out = dequantize(qdata, qtype, params.orig_shape, dtype=torch.float32)")],
    e2e="default", expect=["e2e"], note="dynamic_vram path")
mut("n-dualclip-type-ignored", [("nodes.py", "        clip_paths = (clip_path1, clip_path2)\n        clip_type = getattr(comfy.sd.CLIPType, type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)",
                                 "        clip_paths = (clip_path1, clip_path2)\n        clip_type = comfy.sd.CLIPType.STABLE_DIFFUSION")],
    expect=["nodes"], note="Dual/Triple/Quadruple CLIP loaders")
mut("n-compile-flag-inverted", [("nodes.py", "        if compile_dequant is not None:\n            set_compile_dequant(compile_dequant)",
                                 "        if compile_dequant is not None:\n            set_compile_dequant(not compile_dequant)")],
    e2e="default", expect=["nodes", "e2e"], note="compile_dequant=False from a prompt turns compile on")

# --- loader / state dicts ---
mut("s-gemma-norm-pattern", [("loader.py", '        "input_layernorm.weight",\n        "post_attention_layernorm.weight",',
                              '        "post_attention_layernorm.weight",')], expect=["state_dicts"])
mut("s-llama-permute-forward", [("loader.py", "    permute = lambda x,h: x.reshape(h, x.shape[0] // h // 2, 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)",
                                 "    permute = lambda x,h: x.reshape(h, 2, x.shape[0] // h // 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)")],
    expect=["state_dicts"])
mut("s-embed-bf16", [("loader.py", '            # See note above for T5.\n            logging.warning(f"Dequantizing {temb_key} to prevent runtime OOM.")\n            sd[temb_key] = dequantize_tensor(sd[temb_key], dtype=torch.float16)',
                      '            # See note above for T5.\n            logging.warning(f"Dequantizing {temb_key} to prevent runtime OOM.")\n            sd[temb_key] = dequantize_tensor(sd[temb_key], dtype=torch.bfloat16)')],
    expect=["state_dicts"])
mut("s-error-text", [("loader.py", "can't load '{fmt}' tensors yet ({name})", "can't load '{fmt}' tensors ({name})")],
    expect=["state_dicts"])


def make(m, source):
    """A copy of the pack at source (0.1.3) in .cache/mutants/<name> with m's edits applied."""
    d = os.path.join(ROOT, m["name"])
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for n in COPY:
        src = os.path.join(source, n)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(d, n), ignore=shutil.ignore_patterns("__pycache__", "llama.cpp*"))
        elif os.path.exists(src):
            shutil.copy2(src, os.path.join(d, n))
    for fname, old, new in m["edits"]:
        p = os.path.join(d, fname)
        with open(p, "rb") as f:
            raw = f.read().decode("utf-8")
        nl = "\r\n" if "\r\n" in raw else "\n"  # keep the file's own line endings (some are CRLF)
        old_, new_ = old.replace("\n", nl), new.replace("\n", nl)
        if raw.count(old_) != 1:
            raise ValueError(f"{m['name']}: {fname}: expected 1 match, found {raw.count(old_)}: {old[:80]!r}")
        with open(p, "wb") as f:
            f.write(raw.replace(old_, new_).encode("utf-8"))
    return d


def _run(cmd, log, timeout, comfy):
    t0 = time.time()
    with open(log, "w") as f:
        try:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, cwd=common.REPO, check=False,
                                  env=dict(os.environ, GGUF_TEST_COMPILE="1", COMFYUI_PATH=comfy)).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    with open(log, errors="replace") as f:
        return code, f.read(), round(time.time() - t0)


def _detected(text, kind):
    if kind == "compare":
        found = [f"{m.group(1)}:{m.group(2)}" for m in re.finditer(r"^\s+(cpu|cuda)\s+(\w+)\s+\d+ tensors\s+DIFFERENT", text, re.M)]
    else:
        found = [f"e2e:{m.group(1)}" for m in re.finditer(r"^([\w/]+)\s+\d+ tensors\s+(?:DIFFERENT|NO OUTPUTS)", text, re.M)]
    return found + ([f"crash:{kind}"] if "Traceback" in text else [])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="only these mutants (default: all)")
    ap.add_argument("--comfy", default=os.environ.get("COMFYUI_PATH"))
    ap.add_argument("--dry-run", action="store_true", help="only build the copies: every edit must apply exactly once")
    ap.add_argument("--no-e2e", action="store_true", help="skip bench/e2e.py")
    args = ap.parse_args(argv)
    unknown = [n for n in args.names if n not in {m["name"] for m in M}]
    if unknown:
        ap.error(f"unknown mutants {unknown}")
    todo = [m for m in M if not args.names or m["name"] in args.names]
    source = common.baseline_path()
    if args.dry_run:
        for m in todo:
            make(m, source)
            print("ok", m["name"])
        return 0
    if not args.comfy:
        ap.error("--comfy or COMFYUI_PATH is required")
    import torch
    cuda = torch.cuda.is_available()
    out = os.path.join(ROOT, "results.json")
    results = common.load_json(out) if os.path.exists(out) else {}
    bad = []
    for m in todo:
        d = make(m, source)
        devices = ",".join(x for x in m["devices"].split(",") if x != "cuda" or cuda)
        res = {"expect": m["expect"], "note": m["note"], "runs": {}}
        code, text, secs = _run([sys.executable, os.path.join(HERE, "compare.py"), "--comfy", args.comfy, "--candidate", d,
                                 "--devices", devices, "--report", d + ".compare.json"], d + ".compare.log", 3600, args.comfy)
        res["runs"]["compare"] = {"exit": code, "seconds": secs, "detected": _detected(text, "compare")}
        if m["e2e"] and not args.no_e2e:
            configs = ["--configs", m["e2e"]] if isinstance(m["e2e"], str) else []
            code, text, secs = _run([sys.executable, os.path.join(HERE, "e2e.py"), "--comfy", args.comfy, "--candidate", d, *configs],
                                    d + ".e2e.log", 3600, args.comfy)
            report = os.path.join(common.CACHE, "e2e", "report.json")
            if os.path.exists(report):
                shutil.copy(report, d + ".e2e.json")
            res["runs"]["e2e"] = {"exit": code, "seconds": secs, "detected": _detected(text, "e2e")}
        res["detected"] = sorted({x for r in res["runs"].values() for x in r["detected"]})
        res["flagged"] = bool(res["detected"]) or any(r["exit"] != 0 for r in res["runs"].values())
        control = m["name"].startswith("ctl-")
        if res["flagged"] == control:
            bad.append(m["name"])
        results[m["name"]] = res
        common.dump_json(out, results)
        times = ", ".join(f"{k} {v['seconds']}s" for k, v in res["runs"].items())
        print(f"{m['name']:28} {'FLAGGED' if res['flagged'] else 'identical':9} {res['detected']}  "
              f"expect {m['expect'] or 'identical'}  ({times})", flush=True)
    changes = [m for m in todo if not m["name"].startswith("ctl-")]
    print(f"{sum(results[m['name']]['flagged'] for m in changes)}/{len(changes)} changes flagged; "
          f"{'no control flagged' if not any(n.startswith('ctl-') for n in bad) else 'a control was flagged'}"
          + (f"; wrong verdict: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
