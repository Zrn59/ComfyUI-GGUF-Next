# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Out-of-process probe: loads a GGUF node pack through ComfyUI's own custom-node loader, the way ComfyUI
does at startup, and reports what ComfyUI and other node packs see. Runs in its own interpreter so that
mounting the pack a second time (under another folder name) cannot leak into the other tests.

    python tests/comfy_probe.py COMFYUI_PATH PACK_PATH WORKDIR {node_info,facades} --out report.json
                                [--folder-name ComfyUI-GGUF]

node_info: the /object_info data of every node the pack registers (mirror of server.py's node_info),
           the FUNCTION signatures, and whether the CLIP `type` inputs mirror the stock loaders.
facades:   the call patterns that other packs use on ComfyUI-GGUF internals (ComfyUI-MultiGPU,
           ComfyUI-KJNodes, ComfyUI-Trellis2-GGUF, comfyui_image_metadata_extension, WanVideoWrapper).
"""
import argparse
import asyncio
import importlib.util
import inspect
import json
import os
import shutil
import sys
import time
import traceback
import types

FROZEN_NODES = ("UnetLoaderGGUF", "UnetLoaderGGUFAdvanced", "CLIPLoaderGGUF", "DualCLIPLoaderGGUF",
                "TripleCLIPLoaderGGUF", "QuadrupleCLIPLoaderGGUF")


def setup_comfy(comfy_path):
    sys.argv = [sys.argv[0], "--cpu"]
    sys.path.insert(0, comfy_path)
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes  # ComfyUI's nodes.py
    return nodes


def mount_pack(nodes, pack_path, workdir, folder_name):
    """Put the pack at <workdir>/custom_nodes/<folder_name> and load it with ComfyUI's loader."""
    custom_nodes = os.path.join(workdir, "custom_nodes")
    os.makedirs(custom_nodes, exist_ok=True)
    mount = os.path.join(custom_nodes, folder_name)
    if not os.path.lexists(mount):
        try:
            os.symlink(os.path.abspath(pack_path), mount, target_is_directory=True)
        except OSError:  # no symlink rights (Windows): copy the code
            shutil.copytree(pack_path, mount, ignore=shutil.ignore_patterns(
                ".git", ".cache", "__pycache__", "docs", "bench", "tests"))
    before = set(nodes.NODE_CLASS_MAPPINGS)
    loaded = asyncio.run(nodes.load_custom_node(mount))
    added = sorted(set(nodes.NODE_CLASS_MAPPINGS) - before)
    return {"loaded": bool(loaded), "added": added, "module_name": mount.replace(".", "_x_"), "mount": mount}


def node_info(nodes, node_class):
    """Mirror of the node_info() closure in ComfyUI's server.py (v1 nodes)."""
    obj_class = nodes.NODE_CLASS_MAPPINGS[node_class]
    info = {}
    info["input"] = obj_class.INPUT_TYPES()
    info["input_order"] = {key: list(value.keys()) for (key, value) in obj_class.INPUT_TYPES().items()}
    info["is_input_list"] = getattr(obj_class, "INPUT_IS_LIST", False)
    info["output"] = obj_class.RETURN_TYPES
    info["output_is_list"] = obj_class.OUTPUT_IS_LIST if hasattr(obj_class, "OUTPUT_IS_LIST") else [False] * len(obj_class.RETURN_TYPES)
    info["output_name"] = obj_class.RETURN_NAMES if hasattr(obj_class, "RETURN_NAMES") else info["output"]
    info["name"] = node_class
    info["display_name"] = nodes.NODE_DISPLAY_NAME_MAPPINGS.get(node_class, node_class)
    info["description"] = obj_class.DESCRIPTION if hasattr(obj_class, "DESCRIPTION") else ""
    info["python_module"] = getattr(obj_class, "RELATIVE_PYTHON_MODULE", "nodes")
    info["category"] = getattr(obj_class, "CATEGORY", "sd")
    info["output_node"] = bool(getattr(obj_class, "OUTPUT_NODE", False) is True)
    for attr, key in (("DEPRECATED", "deprecated"), ("EXPERIMENTAL", "experimental"), ("DEV_ONLY", "dev_only")):
        if getattr(obj_class, attr, False):
            info[key] = True
    if hasattr(obj_class, "OUTPUT_TOOLTIPS"):
        info["output_tooltips"] = obj_class.OUTPUT_TOOLTIPS
    info["search_aliases"] = getattr(obj_class, "SEARCH_ALIASES", [])
    info["function"] = obj_class.FUNCTION
    info["function_params"] = signature_info(getattr(obj_class, obj_class.FUNCTION))
    return info


def signature_info(fn):
    out = []
    for p in inspect.signature(fn).parameters.values():
        has_default = p.default is not inspect.Parameter.empty
        out.append({"name": p.name, "kind": p.kind.name, "has_default": has_default,
                    "default": repr(p.default) if has_default else None})
    return out


def cmd_node_info(nodes, mounted):
    report = {"mount": mounted, "nodes": {}}
    for node_class in mounted["added"]:
        report["nodes"][node_class] = node_info(nodes, node_class)
    stock = {"CLIPLoader": nodes.CLIPLoader.INPUT_TYPES()["required"]["type"],
             "DualCLIPLoader": nodes.DualCLIPLoader.INPUT_TYPES()["required"]["type"]}
    report["stock_clip_type"] = stock
    mirrors = {}
    for gguf_node, stock_node in (("CLIPLoaderGGUF", "CLIPLoader"), ("DualCLIPLoaderGGUF", "DualCLIPLoader")):
        if gguf_node in nodes.NODE_CLASS_MAPPINGS:
            spec = nodes.NODE_CLASS_MAPPINGS[gguf_node].INPUT_TYPES()["required"].get("type")
            mirrors[gguf_node] = json.dumps(spec, default=repr) == json.dumps(stock[stock_node], default=repr)
    report["clip_type_mirrors_stock"] = mirrors
    return report


# ---------------------------------------------------------------------------------------------------
# facades: what other packs do with ComfyUI-GGUF internals (pack mounted as ComfyUI-GGUF)
# ---------------------------------------------------------------------------------------------------

def _check(results, name, fn):
    try:
        detail = fn()
        results[name] = {"ok": True, "detail": detail if isinstance(detail, str) else ""}
    except Exception as e:  # report, don't stop: every check is independent
        results[name] = {"ok": False, "detail": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=4)}


def _binds(fn, *args, **kwargs):
    inspect.signature(fn).bind(*args, **kwargs)


def _tiny_gguf(path, arch="comfy_dit"):
    import gguf
    import numpy as np
    w = gguf.GGUFWriter(path, arch)
    rng = np.random.default_rng(0)
    q = gguf.quants.quantize(rng.standard_normal((4, 64)).astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor("blocks.0.linear.weight", q, raw_shape=q.shape, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor("blocks.0.norm.weight", rng.standard_normal(64).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def cmd_facades(nodes, mounted, workdir, pack_path):
    import torch
    import comfy.model_patcher
    import folder_paths
    results = {}
    module_name = mounted["module_name"]
    mapping = nodes.NODE_CLASS_MAPPINGS

    def registration():
        missing = [n for n in FROZEN_NODES if n not in mapping]
        assert not missing, f"missing nodes {missing}"
        foreign = [n for n in FROZEN_NODES if not mapping[n].__module__.startswith(module_name)]
        assert not foreign, f"nodes not from the mounted pack: {foreign}"
    _check(results, "registration", registration)

    # ComfyUI-MultiGPU (nodes.py): wrappers call the registered loaders positionally
    def multigpu_loaders():
        unet = mapping["UnetLoaderGGUF"]()
        _binds(unet.load_unet, "m.gguf", None, None, None)
        _binds(mapping["UnetLoaderGGUFAdvanced"]().load_unet, "m.gguf", "default", "default", False)
        clip = mapping["CLIPLoaderGGUF"]()
        _binds(clip.load_data, ["a.gguf"])
        _binds(clip.load_patcher, ["a.gguf"], 1, [{}])
        _binds(clip.load_clip, "a.gguf", "stable_diffusion")
        _binds(mapping["DualCLIPLoaderGGUF"]().load_clip, "a.gguf", "b.gguf", "flux")
        _binds(mapping["TripleCLIPLoaderGGUF"]().load_clip, "a", "b", "c", "sd3")
        _binds(mapping["QuadrupleCLIPLoaderGGUF"]().load_clip, "a", "b", "c", "d", "stable_diffusion")
    _check(results, "multigpu_loader_signatures", multigpu_loaders)

    # ComfyUI-MultiGPU DisTorch v1 (distorch.py): patcher found through the loader's module
    def multigpu_distorch():
        module = sys.modules[mapping["UnetLoaderGGUF"].__module__]
        patcher = module.GGUFModelPatcher
        assert issubclass(patcher, comfy.model_patcher.ModelPatcher)
        _binds(patcher.load, object(), force_patch_weights=True)
        assert hasattr(patcher, "mmap_released"), "GGUFModelPatcher.mmap_released missing"
        assert hasattr(patcher, "patch_on_device"), "GGUFModelPatcher.patch_on_device missing"
    _check(results, "multigpu_distorch_patcher", multigpu_distorch)

    # ComfyUI-KJNodes GGUFLoaderKJ: package found in sys.modules by its key, then ops / loader / nodes
    def kjnodes():
        pkg = None
        for key, mod in list(sys.modules.items()):
            if (key.endswith("ComfyUI-GGUF") or key.endswith("comfyui-gguf")) and hasattr(mod, "ops") and hasattr(mod, "nodes"):
                pkg = mod
                break
        assert pkg is not None, "package not found the way KJNodes looks it up"
        assert hasattr(pkg, "loader"), "package has no loader attribute"
        ops = pkg.ops.GGMLOps()
        saved = {a: getattr(ops.Linear, a, None) for a in ("dequant_dtype", "patch_dtype")}
        try:
            for attr in ("dequant_dtype", "patch_dtype"):
                setattr(ops.Linear, attr, None)
                setattr(ops.Linear, attr, "target")
                setattr(ops.Linear, attr, torch.float16)
        finally:
            for a, v in saved.items():
                setattr(ops.Linear, a, v)
        path = _tiny_gguf(os.path.join(workdir, "kj_tiny.gguf"))
        out = pkg.loader.gguf_sd_loader(path)
        assert isinstance(out, tuple) and len(out) == 2, "gguf_sd_loader must return (state_dict, extra)"
        sd, extra = out
        assert isinstance(extra.get("metadata", {}), dict)
        assert "blocks.0.linear.weight" in sd
        base = comfy.model_patcher.ModelPatcher(torch.nn.Linear(2, 2), torch.device("cpu"), torch.device("cpu"))
        clone = pkg.nodes.GGUFModelPatcher.clone(base)
        assert isinstance(clone, pkg.nodes.GGUFModelPatcher)
        clone.patch_on_device = True
    _check(results, "kjnodes_internals", kjnodes)

    # ComfyUI-Trellis2-GGUF: dequant.py / ops.py / loader.py loaded again under a synthetic package
    def trellis2():
        import comfy.ops
        wrapper_before = comfy.ops.cast_bias_weight
        gguf_native = types.ModuleType("gguf_native")
        gguf_native.__path__ = [mounted["mount"]]
        sys.modules["gguf_native"] = gguf_native

        def load_module(name):
            spec = importlib.util.spec_from_file_location(f"gguf_native.{name}", os.path.join(mounted["mount"], f"{name}.py"))
            module = importlib.util.module_from_spec(spec)
            module.__package__ = "gguf_native"
            sys.modules[f"gguf_native.{name}"] = module
            spec.loader.exec_module(module)
            return module
        gdq, gops, gloader = load_module("dequant"), load_module("ops"), load_module("loader")
        for obj, attr in ((gops, "GGMLTensor"), (gops, "GGMLLayer"), (gops, "GGMLOps"), (gdq, "dequantize_tensor"),
                          (gdq, "is_quantized"), (gloader, "get_orig_shape")):
            assert hasattr(obj, attr), f"{attr} missing"
        _binds(gdq.dequantize_tensor, object(), dtype=None, dequant_dtype=None)
        import gguf
        import numpy as np
        raw = gguf.quants.quantize(np.linspace(-1, 1, 4 * 64, dtype=np.float32).reshape(4, 64), gguf.GGMLQuantizationType.Q8_0)
        t = gops.GGMLTensor(torch.from_numpy(raw), tensor_type=gguf.GGMLQuantizationType.Q8_0, tensor_shape=torch.Size((4, 64)))
        assert tuple(t.tensor_shape) == (4, 64)
        assert gdq.is_quantized(t)
        out = gdq.dequantize_tensor(t, dtype=torch.float32, dequant_dtype=None)
        assert tuple(out.shape) == (4, 64)
        assert comfy.ops.cast_bias_weight is wrapper_before, "second import re-wrapped comfy.ops.cast_bias_weight"
        return "loaded under gguf_native; module-level patch not applied twice"
    _check(results, "trellis2_native_import", trellis2)

    # comfyui_image_metadata_extension: reads unet_name by node class id; calls INPUT_TYPES for every node
    def metadata_extension():
        for name in ("UnetLoaderGGUF", "UnetLoaderGGUFAdvanced"):
            spec1 = mapping[name].INPUT_TYPES()
            t0 = time.perf_counter()
            spec2 = mapping[name].INPUT_TYPES()
            dt = time.perf_counter() - t0
            assert "unet_name" in spec1["required"]
            assert json.dumps(spec1, default=repr) == json.dumps(spec2, default=repr), "INPUT_TYPES not stable"
            assert dt < 0.5, f"INPUT_TYPES took {dt:.3f}s"
    _check(results, "metadata_extension", metadata_extension)

    # WanVideoWrapper (and others) use the unet_gguf / clip_gguf folder keys
    def folder_keys():
        for key, base in (("unet_gguf", ("diffusion_models", "unet")), ("clip_gguf", ("text_encoders", "clip"))):
            paths, exts = folder_paths.folder_names_and_paths[key]
            assert exts == {".gguf"}, f"{key} extensions {exts}"
            target = next(b for b in base if b in folder_paths.folder_names_and_paths)
            assert paths is folder_paths.folder_names_and_paths[target][0], f"{key} no longer shares the {target} path list"
    _check(results, "folder_keys", folder_keys)

    return {"mount": mounted, "checks": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("comfy_path")
    ap.add_argument("pack_path")
    ap.add_argument("workdir")
    ap.add_argument("command", choices=("node_info", "facades"))
    ap.add_argument("--folder-name", default="ComfyUI-GGUF-Next")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    nodes = setup_comfy(args.comfy_path)
    mounted = mount_pack(nodes, args.pack_path, args.workdir, args.folder_name)
    if args.command == "node_info":
        report = cmd_node_info(nodes, mounted)
    else:
        report = cmd_facades(nodes, mounted, args.workdir, args.pack_path)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=repr)


if __name__ == "__main__":
    main()
