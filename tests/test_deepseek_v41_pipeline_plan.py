"""CPU-only stage graphs from native metadata, never payload admission."""

import copy
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from test_deepseek_v41_native_promotion import (
    native_plans, native_metadata, september_metadata,
)
from mirage.adapters.deepseek_v41_pipeline import (
    StageSpec, derive_stage_plan, stage_provider_contract, stage_spec,
    validate_stage_plan,
)
from mirage.adapters.deepseek_v41_composition_profile import NATIVE_CONFIG_SHA256
from mirage.adapters.deepseek_v41_plan import (
    deepseek_v41_buffer_liveness, deepseek_v41_graph_sha256,
    deepseek_v41_provider_contract,
)
from mirage.errors import MirageError
from mirage.model_package import validate_model_plan


@pytest.mark.parametrize("stage,rank,begin,end", (
    (0, 0, 0, 20), (0, 1, 0, 20), (1, 0, 20, 40), (1, 1, 20, 40),
))
def test_only_four_stage_rows_and_native_provider_geometry(stage, rank, begin, end):
    spec = stage_spec(stage, rank)
    assert spec == StageSpec(stage, rank, begin, end)
    with pytest.raises(FrozenInstanceError):
        spec.tp_rank = 1 - rank
    native = deepseek_v41_provider_contract(rank, attention_profile="flash_1017_v1")
    assert stage_provider_contract(spec) == dict(native,
        execution_topology="spmd-tp2-ep2-pp2-v1",
        execution_profile="deepseek-v41-flash-1017-tp2pp2-v1",
        pipeline={"schema_version": 1, "stage": stage, "stages": 2,
                  "layer_begin": begin, "layer_end": end,
                  "boundary_format": "hc4x5120-bf16-pre4-fp32-v1"})


@pytest.mark.parametrize("value", (True, False, 0.0, 1.0, "0", None, -1, 2))
@pytest.mark.parametrize("field", ("stage", "tp_rank"))
def test_stage_factory_rejects_noninteger_and_foreign_rank(value, field):
    args = {"stage": 0, "tp_rank": 0, field: value}
    with pytest.raises(MirageError):
        stage_spec(**args)


@pytest.mark.parametrize("args", (
    (0, 0, 20, 40), (1, 1, 0, 20), (0, 0, 20, 0), (1, 0, 40, 20),
    (0, 0, 0, 19), (1, 1, 21, 40), (2, 0, 40, 60), (0, 2, 0, 20),
    (False, 0, 0, 20), (0, True, 0, 20), (0, 0, False, 20),
    (0, 0, 0, 20.0), (1, 0, "20", 40),
))
def test_stage_constructor_rejects_invalid_rows(args):
    with pytest.raises(MirageError):
        StageSpec(*args)


def test_cut_has_no_cross_stage_state(native_plans):
    first = derive_stage_plan(native_plans[0], spec=stage_spec(0, 0))
    last = derive_stage_plan(native_plans[0], spec=stage_spec(1, 0))
    assert [d["layer_id"] for d in first["routed_domains"]] == list(range(20))
    assert [d["layer_id"] for d in last["routed_domains"]] == list(range(20, 40))
    assert [o["name"] for o in first["outputs"]] == ["hidden", "pre_mix"]
    ids = {b["buffer_id"] for b in last["buffers"]}
    assert "state.layer.20.compressed_kv" in ids
    assert "state.layer.14.compressed_kv" not in ids
    assert "state.engram.token_cache" not in ids


@pytest.mark.parametrize("stage", (0, 1))
@pytest.mark.parametrize("rank", (0, 1))
def test_stage_retains_exact_native_computation_and_closure(native_plans, stage, rank):
    parent = native_plans[rank]
    before = copy.deepcopy(parent)
    spec = stage_spec(stage, rank)
    plan = derive_stage_plan(parent, spec=spec)
    assert parent == before
    assert plan["schema_version"] == 2
    assert plan["limits"] == parent["limits"]
    assert len(plan["nodes"]) == (124 if stage == 0 else 123)
    parents = {node["node_id"]: node for node in parent["nodes"]}
    for node in plan["nodes"]:
        original = copy.deepcopy(parents[node["node_id"]])
        if stage == 1 and node["node_id"] == "layer.20.attention":
            assert original["dependencies"] == ["layer.19.ffn_finish"]
            original["dependencies"] = []
        assert node == original
    ids = {node["node_id"] for node in plan["nodes"]}
    if stage == 0:
        assert {"embedding", "engram.hash", "layer.1.engram", "layer.14.engram"} <= ids
        assert not {"final_norm", "lm_head", "greedy"} & ids
        assert plan["nodes"][-1]["node_id"] == "layer.19.ffn_finish"
    else:
        assert {"final_norm", "lm_head", "greedy"} <= ids
        assert not any("engram" in name or "embedding" in name for name in ids)
        assert plan["nodes"][0]["node_id"] == "layer.20.attention"
    referenced_buffers = {value for node in plan["nodes"]
                          for key in ("inputs", "outputs", "mutable_state")
                          for value in node[key]}
    assert {buffer["buffer_id"] for buffer in plan["buffers"]} == referenced_buffers
    referenced_views = {value for node in plan["nodes"] for value in node["resident_views"]}
    assert plan["resident_operands"] == [
        view for view in parent["resident_operands"] if view["view_id"] in referenced_views]
    assert {view["view_id"] for view in plan["resident_operands"]} == referenced_views
    originals = {buffer["buffer_id"]: buffer for buffer in parent["buffers"]}
    for buffer in plan["buffers"]:
        original = originals[buffer["buffer_id"]]
        changing = {"live_from", "live_through"}
        if buffer["buffer_id"] in {"activation.layer.19.output", "activation.layer.19.ffn_pre"}:
            changing |= {"storage", "initialization"}
        assert {k: v for k, v in buffer.items() if k not in changing} == {
            k: v for k, v in original.items() if k not in changing}
    validate_model_plan(plan)  # Independent generic producer/dependency/liveness authority.
    validate_stage_plan(plan, spec=spec, parent_plan=parent)
    assert parent == before
    plan["resident_operands"][0]["shape"][0] = 7
    plan["nodes"][0]["kernel_id"] = "mutated"
    plan["buffers"][0]["shape"][0] = 7
    assert parent == before  # No nested mutable result aliases into the parent.


@pytest.mark.parametrize("rank", (0, 1))
def test_real_stage_ports_and_exact_liveness(native_plans, rank):
    first = derive_stage_plan(native_plans[rank], spec=stage_spec(0, rank))
    last = derive_stage_plan(native_plans[rank], spec=stage_spec(1, rank))
    assert first["outputs"] == [
        {"name": "hidden", "buffer_id": "activation.layer.19.output"},
        {"name": "pre_mix", "buffer_id": "activation.layer.19.ffn_pre"}]
    assert last["outputs"] == [
        {"name": "final_hidden", "buffer_id": "output.final_hidden"},
        {"name": "logits", "buffer_id": "output.logits"},
        {"name": "greedy_token", "buffer_id": "output.greedy_token"}]
    assert [b["buffer_id"] for b in first["buffers"] if b["storage"] == "input"] == ["input.token_id"]
    assert {b["buffer_id"] for b in last["buffers"] if b["storage"] == "input"} == {
        "activation.layer.19.output", "activation.layer.19.ffn_pre"}
    first_buffers = {b["buffer_id"]: b for b in first["buffers"]}
    last_buffers = {b["buffer_id"]: b for b in last["buffers"]}
    for identifier, dtype, shape, size, producer in (
        ("activation.layer.19.output", "bf16", [1, 4, 5120], 40960, 123),
        ("activation.layer.19.ffn_pre", "fp32", [1, 4], 16, 119),
    ):
        out, incoming = first_buffers[identifier], last_buffers[identifier]
        assert (out["dtype"], out["shape"], out["bytes"]) == (dtype, shape, size)
        assert (incoming["dtype"], incoming["shape"], incoming["bytes"]) == (dtype, shape, size)
        assert (out["storage"], out["initialization"], out["live_from"], out["live_through"]) == (
            "output", "undefined", producer, 124)
        assert (incoming["storage"], incoming["initialization"],
                incoming["live_from"], incoming["live_through"]) == ("input", "caller", 0, 0)
    for identifier, dtype, shape, start, end in (
        ("output.final_hidden", "bf16", [1, 5120], 120, 123),
        ("output.logits", "fp32", [1, 129280], 121, 123),
        ("output.greedy_token", "int64", [1], 122, 123),
    ):
        value = last_buffers[identifier]
        assert (value["dtype"], value["shape"], value["live_from"], value["live_through"]) == (
            dtype, shape, start, end)


@pytest.mark.parametrize("stage", (0, 1))
def test_complementary_expert_ownership_preserves_native_abi(native_plans, stage):
    plans = [derive_stage_plan(parent, spec=stage_spec(stage, rank))
             for rank, parent in enumerate(native_plans)]
    for rank, plan in enumerate(plans):
        assert len(plan["routed_domains"]) == 20
        assert plan["routed_domains"] == [
            domain for domain in native_plans[rank]["routed_domains"]
            if 20 * stage <= domain["layer_id"] < 20 * (stage + 1)]
        for domain in plan["routed_domains"]:
            assert (domain["expert_id_start"], domain["expert_count"],
                    domain["owned_expert_start"], domain["owned_expert_count"]) == (0, 384, rank * 192, 192)
            assert domain["expert_kernel_id"] == "deepseek_v41.fp4_routed_expert.v1"
            assert domain["quantization_id"] == "fp4-e2m1-ue8m0-group32-v1"
        experts = [node for node in plan["nodes"] if node["node_kind"] == "routed-expert"]
        assert len(experts) == 20
        assert {node["workspace_bytes"] for node in experts} == {52480}
    for left, right in zip(plans[0]["routed_domains"], plans[1]["routed_domains"]):
        assert left["layer_id"] == right["layer_id"]
        assert left["owned_expert_start"] + left["owned_expert_count"] == right["owned_expert_start"]
        assert right["owned_expert_start"] + right["owned_expert_count"] == 384


@pytest.mark.parametrize("stage", (0, 1))
@pytest.mark.parametrize("rank", (0, 1))
def test_preserves_selected_composition_but_binds_new_graph(native_plans, stage, rank):
    parent = copy.deepcopy(native_plans[rank])
    parent["identity"].update(
        model_id="drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed",
        revision="selected-patched-composition",
        source_layout_sha256="b" * 64, tokenizer_sha256="c" * 64)
    spec = stage_spec(stage, rank)
    plan = derive_stage_plan(parent, spec=spec)
    for key, value in parent["identity"].items():
        if key not in {"graph_sha256", "graph_variant"}:
            assert plan["identity"][key] == value
    assert plan["identity"]["graph_variant"] == (
        f"deepseek-v41-flash-1017-text-decode-tp2-pp2-stage{stage}-rank{rank}")
    expected = deepseek_v41_graph_sha256(plan,
        config_canonical_sha256=NATIVE_CONFIG_SHA256,
        provider_contract=stage_provider_contract(spec))
    assert plan["identity"]["graph_sha256"] == expected
    assert expected != parent["identity"]["graph_sha256"]
    validate_stage_plan(plan, spec=spec, parent_plan=parent)


def _rehash(plan, rank, spec=None):
    output_ids = ([value["buffer_id"] for value in plan["outputs"]]
                  if plan["schema_version"] == 2 else list(plan["outputs"].values()))
    plan["buffers"] = deepseek_v41_buffer_liveness(plan["buffers"], plan["nodes"], output_ids)
    provider = (stage_provider_contract(spec) if spec is not None else
                deepseek_v41_provider_contract(rank, attention_profile="flash_1017_v1"))
    plan["identity"]["graph_sha256"] = deepseek_v41_graph_sha256(
        plan, config_canonical_sha256=NATIVE_CONFIG_SHA256, provider_contract=provider)


@pytest.mark.parametrize("identifier", ("activation.layer.19.output", "activation.layer.19.ffn_pre"))
@pytest.mark.parametrize("fault", ("width", "stride"))
def test_parent_boundary_requires_exact_wire_descriptor(native_plans, identifier, fault):
    parent = copy.deepcopy(native_plans[0])
    boundary = next(b for b in parent["buffers"] if b["buffer_id"] == identifier)
    if fault == "width":
        boundary["element_bytes"] *= 2
        boundary["bytes"] *= 2
    else:
        boundary["element_strides"][-1] = 2
    _rehash(parent, 0)
    validate_model_plan(parent)
    for stage in (0, 1):
        with pytest.raises(MirageError):
            derive_stage_plan(parent, spec=stage_spec(stage, 0))


@pytest.mark.parametrize("fault", ("state", "engram", "resident", "head", "producer",
                                   "first_dependency", "later_dependency", "future_state"))
def test_parent_cross_stage_dependency_rejected_even_with_valid_digest(native_plans, fault):
    parent = copy.deepcopy(native_plans[0])
    nodes = {node["node_id"]: node for node in parent["nodes"]}
    first = nodes["layer.20.attention"]
    stage = 1
    if fault == "state":
        first["mutable_state"].append("state.layer.14.compressed_kv")
    elif fault == "engram":
        first["mutable_state"].append("state.engram.token_cache")
    elif fault == "resident":
        first["resident_views"].append(nodes["layer.14.attention"]["resident_views"][0])
    elif fault == "head":
        nodes["layer.19.attention"]["resident_views"].append(nodes["lm_head"]["resident_views"][0])
        stage = 0
    elif fault == "producer":
        first["inputs"].append("activation.layer.18.output")
    elif fault == "first_dependency":
        first["dependencies"].append("layer.18.ffn_finish")
    elif fault == "later_dependency":
        nodes["layer.21.attention"]["dependencies"].append("layer.19.ffn_finish")
    else:
        nodes["layer.19.attention"]["mutable_state"].append("state.layer.20.compressed_kv")
        stage = 0
    _rehash(parent, 0)
    validate_model_plan(parent)
    with pytest.raises(MirageError):
        derive_stage_plan(parent, spec=stage_spec(stage, 0))


@pytest.mark.parametrize("fault", ("rank", "legacy_graph", "digest", "ownership", "kernel"))
def test_parent_native_rank_admission_is_required(native_plans, fault):
    parent = copy.deepcopy(native_plans[0])
    spec = stage_spec(0, 0)
    if fault == "rank":
        spec = stage_spec(0, 1)
    elif fault == "legacy_graph":
        parent["identity"]["graph_variant"] = "deepseek-v41-flash-text-decode-tp2-rank0"
    elif fault == "digest":
        parent["identity"]["graph_sha256"] = "a" * 64
    elif fault == "ownership":
        parent["routed_domains"][0]["owned_expert_start"] = 192
        _rehash(parent, 0)
    else:
        for node in parent["nodes"]:
            if node["node_kind"] == "routed-expert":
                node["kernel_id"] = "unsupported.expert.v1"
        for domain in parent["routed_domains"]:
            domain["expert_kernel_id"] = "unsupported.expert.v1"
        _rehash(parent, 0)
    validate_model_plan(parent)
    with pytest.raises(MirageError):
        derive_stage_plan(parent, spec=spec)


@pytest.mark.parametrize("fault", ("state", "kernel", "workspace", "output_order",
                                   "output_name", "identity", "digest"))
def test_stage_validation_binds_exact_parent_subset(native_plans, fault):
    parent = native_plans[0]
    spec = stage_spec(1, 0)
    plan = derive_stage_plan(parent, spec=spec)
    if fault == "state":
        plan["buffers"].append(copy.deepcopy(next(
            b for b in parent["buffers"] if b["buffer_id"] == "state.layer.14.compressed_kv")))
        plan["nodes"][0]["mutable_state"].append("state.layer.14.compressed_kv")
    elif fault == "kernel":
        plan["nodes"][0]["kernel_id"] = "changed.attention.v1"
    elif fault == "workspace":
        plan["nodes"][0]["workspace_bytes"] += 256
    elif fault == "output_order":
        plan["outputs"].reverse()
    elif fault == "output_name":
        plan["outputs"][0]["name"] = "unadmitted_output"
    elif fault == "identity":
        plan["identity"]["revision"] = "different-composition"
    _rehash(plan, 0, spec)
    if fault == "digest":
        plan["identity"]["graph_sha256"] = parent["identity"]["graph_sha256"]
    validate_model_plan(plan)
    with pytest.raises(MirageError):
        validate_stage_plan(plan, spec=spec, parent_plan=parent)


def test_derivation_and_validation_have_no_artifact_io(native_plans, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("pure stage planning attempted artifact I/O")
    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    spec = stage_spec(0, 0)
    plan = derive_stage_plan(native_plans[0], spec=spec)
    validate_stage_plan(plan, spec=spec, parent_plan=native_plans[0])
