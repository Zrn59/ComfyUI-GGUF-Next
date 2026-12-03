# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
The interface rules themselves (no ComfyUI needed): each way of breaking saved workflows, API prompts or
positional Python callers is caught, and the one safe change (an optional input appended at the end) is
allowed and restores correctly.
"""
import copy
import json
import os

import pytest

import interface_compat as ic


@pytest.fixture
def advanced():
    return copy.deepcopy(ic.load_snapshot(ic.FROZEN_ERA)["nodes"]["UnetLoaderGGUFAdvanced"])


def _optional(name, default):
    return {"section": "optional", "name": name, "type": "BOOLEAN", "default": default}


def test_unchanged_node_is_compatible(advanced):
    assert ic.check_compatible(advanced, copy.deepcopy(advanced)) == []


def test_appended_optional_input_is_allowed_and_restores(advanced):
    new = copy.deepcopy(advanced)
    new["inputs"].append(_optional("new_flag", False))
    new["function_params"].append({"name": "new_flag", "has_default": True, "default": "False"})
    assert ic.check_compatible(advanced, new) == []
    saved = ic.distinctive_values(advanced, "t")
    restored = ic.restore_positional(new, saved)
    assert [restored[w["name"]] for w in ic.widgets(advanced)] == saved
    assert restored["new_flag"] is False


def test_inserted_optional_input_is_caught(advanced):
    new = copy.deepcopy(advanced)
    first_optional = next(i for i, x in enumerate(new["inputs"]) if x["section"] == "optional")
    new["inputs"].insert(first_optional, _optional("inserted", False))
    assert ic.check_compatible(advanced, new)
    # and it really would misplace saved values
    saved = ic.distinctive_values(advanced, "t")
    restored = ic.restore_positional(new, saved)
    assert [restored.get(w["name"]) for w in ic.widgets(advanced)] != saved


@pytest.mark.parametrize("mutation", ["added_required", "removed_input", "renamed_input", "changed_type",
                                      "removed_option", "changed_default", "renamed_display", "changed_category",
                                      "changed_output", "moved_param", "required_param_added"])
def test_breaking_changes_are_caught(advanced, mutation):
    new = copy.deepcopy(advanced)
    inputs = new["inputs"]
    if mutation == "added_required":
        inputs.insert(1, {"section": "required", "name": "extra", "type": "BOOLEAN", "default": False})
    elif mutation == "removed_input":
        del inputs[-1]
    elif mutation == "renamed_input":
        inputs[1]["name"] = "dequant_type"
    elif mutation == "changed_type":
        inputs[3]["type"] = "INT"
    elif mutation == "removed_option":
        inputs[1]["options"] = inputs[1]["options"][:-1]
    elif mutation == "changed_default":
        next(i for i in inputs if i["name"] == "mmap_policy")["default"] = "keep mmap"
    elif mutation == "renamed_display":
        new["display_name"] = "Unet Loader (GGUF Advanced)"
    elif mutation == "changed_category":
        new["category"] = "loaders"
    elif mutation == "changed_output":
        new["output"] = ["MODEL", "CLIP"]
    elif mutation == "moved_param":
        p = new["function_params"]
        p[1], p[2] = p[2], p[1]
    elif mutation == "required_param_added":
        new["function_params"].append({"name": "must_have", "has_default": False, "default": None})
    assert ic.check_compatible(advanced, new), f"{mutation} was not caught"


@pytest.mark.parametrize("mode", ["positional", "named"])
def test_restore_model_matches_the_real_frontend(mode):
    """tests/compat/frontend_restore_1.59.6.json: workflows saved in every era's format, loaded into the real
    ComfyUI frontend 1.59.6 and read back (see tests/compat/README.md). The model must predict every value."""
    with open(os.path.join(ic.COMPAT_DIR, "frontend_restore_1.59.6.json"), encoding="utf-8") as f:
        golden = json.load(f)[mode]
    current = ic.load_snapshot(ic.FROZEN_ERA)["nodes"]
    for era in ic.ERAS:
        for node_id, node in ic.load_snapshot(era)["nodes"].items():
            saved = ic.distinctive_values(node, era)
            if mode == "positional":
                model = ic.restore_positional(current[node_id], saved)
            else:
                model = ic.restore_named(current[node_id], {w["name"]: v for w, v in zip(ic.widgets(node), saved)})
            real = golden[era][node_id]
            for name, value in model.items():
                if value is not None:  # None = first entry of a runtime list (model files), empty in that instance
                    assert real[name] == value, f"{mode} {era} {node_id}.{name}: frontend {real[name]!r}, model {value!r}"


def test_widget_order_follows_frontend_rules():
    node = {"inputs": [
        {"section": "required", "name": "model", "type": "MODEL"},            # a socket, not a widget
        {"section": "required", "name": "a", "type": "INT", "default": 1},
        {"section": "optional", "name": "b", "type": "COMBO", "options": ["x", "y"]},
        {"section": "hidden", "name": "prompt", "type": "PROMPT"},
    ]}
    assert [w["name"] for w in ic.widgets(node)] == ["a", "b"]
    assert ic.restore_positional(node, [5]) == {"a": 5, "b": "x"}          # missing value -> default (first option)
    assert ic.restore_positional(node, [5, "y", "extra"]) == {"a": 5, "b": "y"}  # extra values are ignored
    assert ic.restore_named(node, {"b": "y"}) == {"a": 1, "b": "y"}
