from __future__ import annotations

import copy

import pytest

from mirage.errors import MirageError
from mirage.model_package import validate_model_plan
from test_model_package import _plan


def _named_plan():
    old = _plan()
    return {
        **old,
        "schema_version": 2,
        "outputs": [
            {"name": name, "buffer_id": value}
            for name, value in old["outputs"].items()
        ],
    }


def test_v2_named_outputs_preserve_graph_accounting():
    old = _plan()
    new = _named_plan()
    original = copy.deepcopy(new)
    assert validate_model_plan(new) == validate_model_plan(old)
    assert new == original


def test_v2_accepts_arbitrary_output_names_and_order():
    plan = _named_plan()
    plan["outputs"] = [
        {"name": "zeta", "buffer_id": "greedy"},
        {"name": "middle", "buffer_id": "final_hidden"},
        {"name": "alpha", "buffer_id": "logits"},
    ]
    assert validate_model_plan(plan).output_buffer_bytes == 12


def test_v2_accepts_a_single_produced_output():
    plan = _named_plan()
    plan["outputs"] = [{"name": "result", "buffer_id": "final_hidden"}]
    plan["nodes"] = plan["nodes"][:4]
    plan["buffers"] = plan["buffers"][:7]
    plan["buffers"][6]["live_through"] = 4
    plan["resident_operands"] = plan["resident_operands"][:3]
    result = validate_model_plan(plan)
    assert result.node_count == 4
    assert result.buffer_count == 7
    assert result.output_buffer_bytes == 4


@pytest.mark.parametrize(
    "outputs",
    [
        [],
        _plan()["outputs"],
        [{"name": "same", "buffer_id": "final_hidden"},
         {"name": "same", "buffer_id": "logits"}],
        [{"name": "first", "buffer_id": "final_hidden"},
         {"name": "second", "buffer_id": "final_hidden"}],
        [{"name": "result", "buffer_id": "final_hidden", "extra": 1}],
        [{"name": "result"}],
        [{"buffer_id": "final_hidden"}],
        ["final_hidden"],
        [["result", "final_hidden"]],
    ],
    ids=[
        "empty", "v1-object", "duplicate-names", "duplicate-buffers",
        "extra-field", "missing-buffer", "missing-name", "string-row", "list-row",
    ],
)
def test_v2_rejects_invalid_output_declarations(outputs):
    plan = _named_plan()
    plan["outputs"] = outputs
    with pytest.raises(MirageError, match="outputs"):
        validate_model_plan(plan)


@pytest.mark.parametrize("field", ["name", "buffer_id"])
@pytest.mark.parametrize("value", ["", "bad\x00id", None, 1, True, []])
def test_v2_requires_valid_output_identifiers(field, value):
    plan = _named_plan()
    plan["outputs"][0][field] = value
    with pytest.raises(MirageError, match="outputs"):
        validate_model_plan(plan)


@pytest.mark.parametrize("buffer_id", ["tokens", "hidden0", "kv", "missing"])
def test_v2_rejects_non_output_or_unknown_buffers(buffer_id):
    plan = _named_plan()
    plan["outputs"][0]["buffer_id"] = buffer_id
    with pytest.raises(MirageError, match="output buffer"):
        validate_model_plan(plan)


def test_v2_requires_output_producers():
    plan = _named_plan()
    plan["nodes"][5]["outputs"] = []
    with pytest.raises(MirageError, match="no producer"):
        validate_model_plan(plan)


def test_v2_requires_all_output_storage_to_be_exported():
    plan = _named_plan()
    plan["outputs"].pop()
    with pytest.raises(MirageError, match="never consumed|liveness|closure"):
        validate_model_plan(plan)


@pytest.mark.parametrize("schema", [True, 1.0, 2.0, 0, -1, 3])
def test_dispatch_rejects_invalid_or_unknown_schema_versions(schema):
    plan = _named_plan()
    plan["schema_version"] = schema
    with pytest.raises(MirageError, match="schema"):
        validate_model_plan(plan)


def test_v1_rejects_v2_output_list():
    plan = _named_plan()
    plan["schema_version"] = 1
    with pytest.raises(MirageError, match="outputs.*object"):
        validate_model_plan(plan)


@pytest.mark.parametrize("change", ["missing", "extra", "duplicate"])
def test_v1_retains_exact_output_object(change):
    plan = _plan()
    if change == "missing":
        del plan["outputs"]["logits_buffer"]
    elif change == "extra":
        plan["outputs"]["other"] = "final_hidden"
    else:
        plan["outputs"]["logits_buffer"] = "final_hidden"
    with pytest.raises(MirageError, match="outputs"):
        validate_model_plan(plan)
