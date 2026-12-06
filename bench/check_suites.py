# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Validates every job of the benchmark suites (bench/suites.py) without running it: ComfyUI's built-in nodes, the
pack and the bench helper packs are loaded in this process (CPU), the models of the given ComfyUI are registered,
and each prompt goes through ComfyUI's own validate_prompt (node types, input names and types, model file
names). Run it before a long suite.

    python bench/check_suites.py --comfy ~/ComfyUI [--pack .] [suite ...]
"""
import argparse
import asyncio
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suites", nargs="*")
    ap.add_argument("--comfy", default=os.environ.get("COMFYUI_PATH"))
    ap.add_argument("--pack", default=os.path.dirname(HERE))
    args = ap.parse_args()
    comfy_path = os.path.abspath(os.path.expanduser(args.comfy))
    sys.argv = [sys.argv[0], "--cpu"]
    sys.path.insert(0, comfy_path)
    import comfy.options
    comfy.options.enable_args_parsing()
    import execution
    import folder_paths
    import nodes
    import comfy_server
    from suites import SUITES
    for key in comfy_server.MODEL_FOLDERS:
        path = os.path.join(comfy_path, "models", key)
        if os.path.isdir(path):
            folder_paths.add_model_folder_path(key, path)
    asyncio.run(nodes.init_builtin_extra_nodes())
    work = tempfile.mkdtemp(prefix="gguf_bench_check_")
    for src, name in ((args.pack, "ComfyUI-GGUF-Next"), (os.path.join(HERE, "helper_nodes"), "gguf_bench_helpers"),
                      (os.path.join(HERE, "perf_nodes"), "gguf_bench_perf")):
        mount = os.path.join(work, "custom_nodes", name)
        os.makedirs(os.path.dirname(mount), exist_ok=True)
        os.symlink(os.path.abspath(src), mount)
        if not asyncio.run(nodes.load_custom_node(mount)):
            print(f"could not load {src}")
            return 2
    bad = 0
    for sname in args.suites or sorted(SUITES):
        suite = SUITES[sname]
        if suite["kind"] != "server":
            continue
        for job in [*suite.get("prepare", {}).get("jobs", []), *suite["jobs"]]:
            prompt = job["build"](job["id"].replace("#", "_s"), job["seed"])
            ok, error, _, node_errors = asyncio.run(execution.validate_prompt(job["id"], prompt, None))
            if ok and not node_errors:
                print(f"ok    {sname:10} {job['id']}")
            else:
                bad += 1
                errs = {n: [e.get("message", "") + ": " + str(e.get("details", ""))[:200] for e in v.get("errors", [])]
                        for n, v in (node_errors or {}).items()}
                print(f"ERROR {sname:10} {job['id']}: {error and error.get('message')} {errs}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
