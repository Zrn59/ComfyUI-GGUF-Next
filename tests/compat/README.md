# Frozen interface references

Test data for the interface checks (`tests/test_interface.py`, `tests/test_interface_rules.py`,
`tests/test_facades.py`). Rules and frontend facts: `tests/interface_compat.py`.

| File | What it is | How it was made |
| --- | --- | --- |
| `interface_city96-6ea2651.json` | city96/ComfyUI-GGUF at the fork point (city96's `main` is still at this commit) | `python tests/make_interface_snapshots.py --comfy ~/AI/ComfyUI` |
| `interface_0.1.0.json` … `interface_0.1.2.json` | GGUF-Next 0.1.0, 0.1.1, 0.1.2 | same |
| `interface_0.1.3.json` | GGUF-Next 0.1.3: the frozen interface of the six nodes | same |
| `frontend_restore_1.59.6.json` | where the real ComfyUI frontend 1.59.6 puts the widget values of workflows saved in every era's format | below |

Each snapshot is ComfyUI's `/object_info` data for the six nodes, taken by loading that commit through
ComfyUI's own custom-node loader (`tests/comfy_probe.py`), then normalized: model-file lists become
`<model files>`, the CLIP `type` lists become `<mirror of the stock loader>` (they are copied from
ComfyUI's CLIPLoader / DualCLIPLoader at runtime), tooltips are kept as information only.
Regenerate them only when a release is cut.

`frontend_restore_1.59.6.json` was made on 2026-12-03 with ComfyUI v0.46.4 and frontend 1.59.6:
1. a throwaway ComfyUI (`--cpu --base-directory <tmp>`) with only this pack installed;
2. one workflow with 30 nodes: every node of every era, each with `widgets_values` from
   `interface_compat.distinctive_values()` (values that differ from the defaults) and the matching
   `widgets_values_named`;
3. in the browser, `app.loadGraphData()` with `Comfy.Workflow.NamedValuesRestore` off (positional, the
   default) and on (named), reading back every widget's value.
The real frontend placed every value exactly as `interface_compat.restore_positional()` /
`restore_named()` predict (0 mismatches); the test keeps that true.
