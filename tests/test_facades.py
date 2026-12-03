# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
The de facto Python API (PLAN.md decision D6): other node packs call ComfyUI-GGUF internals when this
pack is installed as a drop-in replacement in a folder named ComfyUI-GGUF. comfy_probe.py mounts it that
way through ComfyUI's loader and replays their call patterns:

- ComfyUI-MultiGPU: positional load_unet / load_clip / load_data / load_patcher calls, and DisTorch v1
  patching GGUFModelPatcher.load found via UnetLoaderGGUF.__module__;
- ComfyUI-KJNodes: package found by its sys.modules key, ops.GGMLOps().Linear dtype attributes,
  loader.gguf_sd_loader() -> (sd, extra), nodes.GGUFModelPatcher.clone();
- ComfyUI-Trellis2-GGUF: dequant.py / ops.py / loader.py re-imported under a synthetic package;
- comfyui_image_metadata_extension: node ids, unet_name, cheap side-effect free INPUT_TYPES;
- WanVideoWrapper and others: the unet_gguf / clip_gguf folder keys.

    COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/test_facades.py
"""
import pytest

CHECKS = ("registration", "multigpu_loader_signatures", "multigpu_distorch_patcher", "kjnodes_internals",
          "trellis2_native_import", "metadata_extension", "folder_keys")


@pytest.mark.parametrize("check", CHECKS)
def test_other_packs_call_patterns(facade_report, check):
    result = facade_report["checks"].get(check)
    assert result is not None, f"probe did not run {check}"
    assert result["ok"], f"{check}: {result['detail']}\n{result.get('trace', '')}"


def test_mounted_as_drop_in(facade_report):
    mount = facade_report["mount"]
    assert mount["loaded"] and mount["module_name"].endswith("ComfyUI-GGUF")
