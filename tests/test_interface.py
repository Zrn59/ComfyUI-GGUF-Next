# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
The frozen public interface (PLAN.md M1). Needs a ComfyUI checkout; the pack is loaded through ComfyUI's
own custom-node loader in a separate process (comfy_probe.py):

    COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/test_interface.py

- every node of every released interface (city96 6ea2651, GGUF-Next 0.1.0-0.1.3) is still compatible:
  same id, display name, category, outputs, inputs in the same order with the same types, options and
  defaults, FUNCTION parameters in the same positions; only optional inputs appended at the end;
- the six nodes are exactly the 0.1.3 interface (new behaviour goes into new nodes);
- widget values saved by every era land on the same inputs after the frontend restores them.
"""
import json

import pytest

import interface_compat as ic


@pytest.fixture(scope="module")
def current(node_info_report):
    return ic.normalize(node_info_report)


def era_nodes():
    return [(era, node) for era in ic.ERAS for node in sorted(ic.load_snapshot(era)["nodes"])]


# the nodes 0.2 may add next to the six (PLAN.md §4.10 and G1); nothing else
NEW_NODES = {"GGUFLegacyProcessing", "GGUFBackendOptions", "GGUFInspect"}


def test_all_frozen_nodes_registered(current):
    missing = [n for n in ic.FROZEN_NODES if n not in current]
    assert not missing, f"nodes missing: {missing}"


def test_only_planned_nodes_added(current):
    added = set(current) - set(ic.FROZEN_NODES)
    assert added <= NEW_NODES, f"unplanned nodes: {sorted(added - NEW_NODES)}"
    assert "GGUFLegacyProcessing" in added


@pytest.mark.parametrize("node_id", ic.FROZEN_NODES)
def test_frozen_interface_is_exactly_0_1_3(current, node_id):
    """The six nodes keep the 0.1.3 interface; new features go into new nodes."""
    frozen = ic.load_snapshot(ic.FROZEN_ERA)["nodes"][node_id]
    assert ic.check_compatible(frozen, current[node_id]) == []
    extra = [i["name"] for i in current[node_id]["inputs"][len(frozen["inputs"]):]]
    assert not extra, f"{node_id}: inputs added to a frozen node: {extra}"
    assert len(current[node_id]["function_params"]) == len(frozen["function_params"])


@pytest.mark.parametrize("era,node_id", era_nodes())
def test_compatible_with_every_released_interface(current, era, node_id):
    old = ic.load_snapshot(era)["nodes"][node_id]
    assert node_id in current, f"{node_id} ({era}) no longer registered"
    assert ic.check_compatible(old, current[node_id]) == []


def test_clip_type_mirrors_stock_loaders(node_info_report):
    # CLIPLoaderGGUF / DualCLIPLoaderGGUF take their `type` list from ComfyUI's stock loaders at runtime
    assert node_info_report["clip_type_mirrors_stock"] == {"CLIPLoaderGGUF": True, "DualCLIPLoaderGGUF": True}


@pytest.mark.parametrize("era,node_id", era_nodes())
def test_saved_widget_values_restore_positionally(current, era, node_id):
    """A workflow saved by `era` restores every value onto the same input (frontend default: positional)."""
    old = ic.load_snapshot(era)["nodes"][node_id]
    saved = ic.distinctive_values(old, era)
    restored = ic.restore_positional(current[node_id], saved)
    for value, widget in zip(saved, ic.widgets(old)):
        assert restored.get(widget["name"]) == value, f"{era} {node_id}: {widget['name']} restored as {restored.get(widget['name'])!r}"
    for widget in ic.widgets(current[node_id])[len(saved):]:
        assert restored[widget["name"]] == ic.default_of(widget), f"new input {widget['name']} did not keep its default"


@pytest.mark.parametrize("node_id", ic.FROZEN_NODES)
def test_saved_widget_values_restore_by_name(current, node_id):
    """Same with the frontend's experimental named restore (widgets_values_named)."""
    old = ic.load_snapshot(ic.FROZEN_ERA)["nodes"][node_id]
    saved = ic.distinctive_values(old, "named")
    named = {w["name"]: v for w, v in zip(ic.widgets(old), saved)}
    assert ic.restore_named(current[node_id], named) == ic.restore_positional(current[node_id], saved)


def test_snapshots_are_normalized_like_the_live_interface(current):
    # the 0.1.3 snapshot was produced by the same normalization: if this fails, the snapshot or
    # interface_compat.normalize() changed, not the nodes
    frozen = ic.load_snapshot(ic.FROZEN_ERA)["nodes"]
    for node_id in ic.FROZEN_NODES:
        assert json.dumps(frozen[node_id]["inputs"], sort_keys=True) == json.dumps(current[node_id]["inputs"], sort_keys=True)
