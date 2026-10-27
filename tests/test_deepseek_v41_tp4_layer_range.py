"""TP4 layer-range pipeline stages (docs/plans/2026-10-27-tp-world-n.md, module A1).

Three parts:

1. range validation and the state closure of the 1017 graph (legal boundaries);
2. the P = 2 (layers 0-20, 20-40) stage Plans, Rule H profiles and group targets of
   the real compiled TP4 rank Plans: every node, buffer, operand and state of a stage
   is the parent's (only boundary storage / liveness / identity rebound);
3. the stage builder's I/O on a toy-sized parent stage (the real Plan's graph with
   tiny operand payloads and 4 KiB Expert slots): every Resident view and Expert
   block of a derived stage is byte-identical to the parent's, verified with the
   generic package verifier, bound and activated as tp4-bind does.

P = 1 goldens live in tests/test_deepseek_v41_tp4_p1_golden.py.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

from test_deepseek_v41_tp4_plan import native  # noqa: F401  (fixture)
from test_deepseek_v41_tp4_admission import RESIDENT_PACK
from test_deepseek_v41_tp4_p1_golden import load_tp4_target, target_payload

from mirage.adapters import deepseek_v41_nvfp4_colsplit as colsplit
from mirage.adapters import deepseek_v41_tp4_layer_range as lr
from mirage.adapters import deepseek_v41_tp4_pipeline as pp
from mirage.adapters.deepseek_v41_tp_profile import derive_tp4_rank_profile
from mirage.errors import MirageError
from mirage.model_package import validate_model_plan, verify_model_package
from runtime.experiments.deepseek_v41.full_target_build import build_package as bp
from runtime.experiments.deepseek_v41.full_target_build.plan_build import compile_tp4_rank_plans

GB = 10**9
P2 = [(0, 20), (20, 40)]


def encoded(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


@pytest.fixture(scope="module")
def tp4_plans(native):  # noqa: F811
    inspection, contract = native
    return compile_tp4_rank_plans(contract, model_id=inspection.model_id, revision=inspection.revision)


@pytest.fixture(scope="module")
def specs(tp4_plans):
    return pp.validate_tp4_stage_ranges(P2, plan=tp4_plans[0], dspark=True)


@pytest.fixture(scope="module")
def stage_plans(tp4_plans, specs):
    return {(spec.stage, rank): pp.derive_tp4_stage_plan(plan, spec=spec, tp_rank=rank)
            for spec in specs for rank, plan in enumerate(tp4_plans)}


def resident_pack_bytes(plan: dict) -> int:
    return sum((v["bytes"] + 4095) // 4096 * 4096 for v in plan["resident_operands"])


def stage_profile(plan, rank, **kwargs):
    return pp.derive_tp4_stage_profile(plan=plan, tp_rank=rank, model_index_sha256="a" * 64,
                                       plan_sha256=pp.tp4_plan_digest(plan),
                                       resident_pack_bytes=resident_pack_bytes(plan), **kwargs)


# ---- 1. ranges -------------------------------------------------------------------------------

def test_legal_boundaries_come_from_the_state_closure(tp4_plans):
    # Layer 20's compressed KV, index keys and candidates are read by layers 21-39.
    assert all(pp.tp4_legal_boundaries(plan) == [1, 2, 8, 14, 20] for plan in tp4_plans)


def test_p1_and_p2_ranges_are_admitted(tp4_plans):
    (single,) = pp.validate_tp4_stage_ranges([(0, 40)], plan=tp4_plans[0], dspark=True)
    assert single == pp.Tp4StageSpec(1, 0, 0, 40)
    first, last = pp.validate_tp4_stage_ranges(P2, plan=tp4_plans[2])
    assert (first.to_dict(), last.to_dict()) == (
        {"stages": 2, "stage": 0, "layer_begin": 0, "layer_end": 20},
        {"stages": 2, "stage": 1, "layer_begin": 20, "layer_end": 40})
    assert pp.Tp4StageSpec.from_dict(last.to_dict()) == last


@pytest.mark.parametrize("ranges, message", [
    ([(0, 20), (21, 40)], "contiguous"),
    ([(0, 20), (20, 39)], "cover"),
    ([(0, 20), (20, 20), (20, 40)], "non-empty"),
    ([(i, i + 1) for i in range(40)] + [(40, 41)], "P must be"),
    ([], "P must be"),
    ([(0, 21), (21, 40)], "boundary 21 splits session state ['state.layer.20."),
    ([(0, 30), (30, 40)], "legal boundaries: [1, 2, 8, 14, 20]"),
    ([(0, 14), (14, 40)], "Engram layers [1, 14] must lie in stage 0"),
    ([(0, 8), (8, 20), (20, 40)], "Engram layers"),
])
def test_invalid_ranges_are_rejected(tp4_plans, ranges, message):
    with pytest.raises(MirageError) as error:
        pp.validate_tp4_stage_ranges(ranges, plan=tp4_plans[0])
    assert message in str(error.value)


def test_dspark_needs_layers_37_to_39_on_the_last_stage(tp4_plans, monkeypatch):
    # Unreachable on the 1017 graph (boundaries > 20 split state); checked without the closure.
    monkeypatch.setattr(pp, "_state_layers", lambda plan: {})
    ranges = [(0, 20), (20, 38), (38, 40)]
    assert len(pp.validate_tp4_stage_ranges(ranges, plan=tp4_plans[0])) == 3
    with pytest.raises(MirageError, match="DSpark needs layers"):
        pp.validate_tp4_stage_ranges(ranges, plan=tp4_plans[0], dspark=True)
    pp.validate_tp4_stage_ranges([(0, 20), (20, 37), (37, 40)], plan=tp4_plans[0], dspark=True)


def test_stage_spec_rejects_inconsistent_fields():
    for args in ((2, 0, 0, 40), (2, 1, 0, 20), (2, 0, 1, 20), (1, 0, 0, 20), (2, 2, 20, 40), (0, 0, 0, 40)):
        with pytest.raises(MirageError):
            pp.Tp4StageSpec(*args)


# ---- 2. Plans, profiles, targets of the real TP4 rank Plans ---------------------------------

def test_p1_stage_plan_is_the_parent(tp4_plans):
    for rank, plan in enumerate(tp4_plans):
        assert pp.derive_tp4_stage_plan(plan, spec=pp.Tp4StageSpec(1, 0, 0, 40), tp_rank=rank) == plan


def test_parent_must_be_the_compiled_full_rank_plan(tp4_plans, specs):
    with pytest.raises(MirageError, match="rank 1"):
        pp.derive_tp4_stage_plan(tp4_plans[0], spec=specs[0], tp_rank=1)
    forged = copy.deepcopy(tp4_plans[0])
    forged["nodes"][5]["workspace_bytes"] += 256
    with pytest.raises(MirageError, match="graph digest"):
        pp.derive_tp4_stage_plan(forged, spec=specs[0], tp_rank=0)
    stage = pp.derive_tp4_stage_plan(tp4_plans[0], spec=specs[0], tp_rank=0)
    with pytest.raises(MirageError, match="not the full TP4 rank Plan"):
        pp.derive_tp4_stage_plan(stage, spec=specs[1], tp_rank=0)


def _layer(identifier: str):
    for prefix in ("layer.", "activation.layer.", "state.layer.", "resident.layers."):
        if identifier.startswith(prefix):
            return int(identifier[len(prefix):].split(".")[0])
    return None


@pytest.mark.parametrize("rank", range(4))
def test_p2_stage_plans_are_exact_slices_of_the_rank_plan(tp4_plans, specs, stage_plans, rank):
    parent = tp4_plans[rank]
    first, last = stage_plans[(0, rank)], stage_plans[(1, rank)]
    for spec, plan in ((specs[0], first), (specs[1], last)):
        validate_model_plan(plan)
        pp.validate_tp4_stage_plan(plan, spec=spec, parent_plan=parent, tp_rank=rank)
        assert pp.stage_plan_facts(plan) == (spec, rank)
        assert plan["identity"]["graph_variant"] == f"deepseek-v41-flash-1017-text-decode-tp4-pp2-stage{spec.stage}-rank{rank}"
        assert {k: v for k, v in plan["identity"].items() if k not in ("graph_variant", "graph_sha256")} == \
            {k: v for k, v in parent["identity"].items() if k not in ("graph_variant", "graph_sha256")}
        assert plan["identity"]["graph_sha256"] == pp.deepseek_v41_graph_sha256(
            plan, config_canonical_sha256=pp.NATIVE_CONFIG_SHA256,
            provider_contract=pp.tp4_stage_provider_contract(spec, rank))
        assert plan["limits"] == parent["limits"]
        assert [d["layer_id"] for d in plan["routed_domains"]] == list(range(spec.layer_begin, spec.layer_end))
        assert all(d in parent["routed_domains"] for d in plan["routed_domains"])
    # Nodes: each stage keeps the parent's nodes in parent order; together they are all of them.
    parent_nodes = {n["node_id"]: n for n in parent["nodes"]}
    order = [n["node_id"] for n in parent["nodes"]]
    for plan in (first, last):
        ids = [n["node_id"] for n in plan["nodes"]]
        assert ids == sorted(ids, key=order.index)
        for node in plan["nodes"]:
            expected = parent_nodes[node["node_id"]]
            if node["node_id"] == "layer.20.attention":
                assert expected["dependencies"] == ["layer.19.ffn_finish"] and node["dependencies"] == []
                node = dict(node, dependencies=expected["dependencies"])
            assert node == expected
    assert [n["node_id"] for n in first["nodes"]][:2] == ["engram.hash", "embedding"]
    assert [n["node_id"] for n in last["nodes"]][0] == "layer.20.attention"
    assert [n["node_id"] for n in last["nodes"]][-4:] == ["final_norm", "lm_head", "greedy", "main_hidden"]
    assert {n["node_id"] for n in first["nodes"]} | {n["node_id"] for n in last["nodes"]} == set(order)
    assert not {n["node_id"] for n in first["nodes"]} & {n["node_id"] for n in last["nodes"]}
    # Resident operands: parent descriptors; disjoint except the shared RoPE literal.
    parent_views = {v["view_id"]: v for v in parent["resident_operands"]}
    a = {v["view_id"] for v in first["resident_operands"]}
    b = {v["view_id"] for v in last["resident_operands"]}
    assert all(v == parent_views[v["view_id"]] for v in first["resident_operands"] + last["resident_operands"])
    assert a | b == set(parent_views) and a & b == {"resident.rope.compressed"}
    assert f"resident.embed.weight.rank{rank}" in a and f"resident.head.weight.rank{rank}" in b
    assert all(_layer(v) is None or _layer(v) < 20 for v in a) and all(_layer(v) is None or _layer(v) >= 20 for v in b)
    # Buffers: parent descriptors except storage/initialization/liveness; state partitioned by layer.
    fields = ("storage", "initialization", "live_from", "live_through")
    parent_buffers = {x["buffer_id"]: x for x in parent["buffers"]}
    for plan in (first, last):
        for buffer in plan["buffers"]:
            expected = parent_buffers[buffer["buffer_id"]]
            assert {k: v for k, v in buffer.items() if k not in fields} == \
                {k: v for k, v in expected.items() if k not in fields}
    states = lambda plan: {x["buffer_id"] for x in plan["buffers"] if x["storage"] == "session-state"}
    assert states(first) | states(last) == states(parent) and not states(first) & states(last)
    assert "state.engram.token_cache" in states(first)
    assert all(_layer(s) >= 20 for s in states(last)) and all(_layer(s) is None or _layer(s) < 20 for s in states(first))
    # Boundary ports: stage 0 outputs = stage 1 inputs, the TP2 pipeline format.
    ports = {"activation.layer.19.output": ("bf16", [1, 4, 5120]), "activation.layer.19.ffn_pre": ("fp32", [1, 4])}
    out = {x["buffer_id"]: x for x in first["buffers"]}
    inp = {x["buffer_id"]: x for x in last["buffers"]}
    for identifier, (dtype, shape) in ports.items():
        assert (out[identifier]["storage"], out[identifier]["dtype"], out[identifier]["shape"]) == ("output", dtype, shape)
        assert (inp[identifier]["storage"], inp[identifier]["initialization"]) == ("input", "caller")
    assert first["outputs"] == [{"name": "hidden", "buffer_id": "activation.layer.19.output"},
                                {"name": "pre_mix", "buffer_id": "activation.layer.19.ffn_pre"}]
    assert last["outputs"] == parent["outputs"]
    assert "input.token_id" in out and "input.token_id" not in inp


@pytest.mark.parametrize("rank", range(4))
def test_p2_rule_h_per_stage(stage_plans, rank):
    first, last = stage_plans[(0, rank)], stage_plans[(1, rank)]
    p0, p1 = stage_profile(first, rank), stage_profile(last, rank, dspark=True)
    for profile, spec in ((p0, pp.Tp4StageSpec(2, 0, 0, 20)), (p1, pp.Tp4StageSpec(2, 1, 20, 40))):
        pp.validate_tp4_stage_profile(profile)
        assert profile["pipeline"] == spec.to_dict()
        assert profile["expert_block_count"] == profile["slot_count"] == 7680
        assert profile["totals"]["expert_bytes"] == 7680 * colsplit.TP4_EXPERTS.slot_bytes == 38_786_826_240
        pool = profile["activation"]["expert_pools"][0]
        assert (pool["slots"], pool["prewarm_blocks"], pool["stream_slots"], pool["demand_slots"]) == (7680, 7680, 384, 24)
        assert profile["activation"]["io"]["queue_depth"] == 7680 + 384
        assert profile["totals"]["headroom_bytes"] > 50 * GB  # one stage process per Spark
    terms0 = {t["name"]: t["bytes"] for t in p0["memory_budget"]["terms"]}
    terms1 = {t["name"]: t["bytes"] for t in p1["memory_budget"]["terms"]}
    assert terms0["engram_row_cache"] == (1_071_378_432 if rank == 0 else 0) and terms1["engram_row_cache"] == 0
    assert terms0["dspark_drafter_reserve"] == 0 and terms1["dspark_drafter_reserve"] == pp.TP4_DSPARK_RESERVE_BYTES
    assert p0["totals"]["external_baseline_bytes"] == (3 if rank == 0 else 2) * GB
    assert p1["totals"]["external_baseline_bytes"] == 2 * GB
    # The two stages hold together less state than the full rank does (states split by layer).
    assert p0["totals"]["session_state_bytes"] + p1["totals"]["session_state_bytes"] < 2 * p0["totals"]["session_state_bytes"]
    with pytest.raises(MirageError, match="last stage"):
        stage_profile(first, rank, dspark=True)
    tampered = copy.deepcopy(p1)
    tampered["totals"]["headroom_bytes"] += 1
    with pytest.raises(MirageError):
        pp.validate_tp4_stage_profile(tampered)


def test_p2_colocated_on_four_sparks_needs_smaller_banks(stage_plans):
    """(4, 2) on four Sparks = two stage processes per host. With today's settings
    (three 1M banks, the 384-slot ring, the drafter reserve) the pair does not fit one
    MemTotal; one bank (or two banks without the ring) does."""
    rank = 0
    first, last = stage_plans[(0, rank)], stage_plans[(1, rank)]

    def pair(kw0, kw1):
        a, b = stage_profile(first, rank, **kw0), stage_profile(last, rank, **kw1)
        fa, fb = pp.tp4_stage_footprint_bytes(a), pp.tp4_stage_footprint_bytes(b)
        return (stage_profile(first, rank, co_tenant_bytes=fb, **kw0),
                stage_profile(last, rank, co_tenant_bytes=fa, **kw1))

    with pytest.raises(MirageError, match="holds only"):
        pair({}, {"dspark": True})
    with pytest.raises(MirageError, match="holds only"):
        pair({}, {})
    a, b = pair({"resident_states": 1}, {"resident_states": 1})
    assert 1 * GB < a["totals"]["headroom_bytes"] == b["totals"]["headroom_bytes"] < 3 * GB
    a, b = pair({"resident_states": 2, "stream_slots": 0}, {"resident_states": 2, "stream_slots": 0})
    assert a["activation"]["expert_pools"][0]["stream_slots"] == 0 and a["totals"]["headroom_bytes"] > GB


def write_stage_documents(stage: Path, plan: dict, rank: int, profile: dict, pipeline: dict | None) -> None:
    """The documents tp4_target.py reads, for a stage Plan."""
    (stage / "model" / "experts" / f"rank{rank}").mkdir(parents=True, exist_ok=True)
    (stage / "model" / "plan.json").write_bytes(encoded(plan))
    (stage / "model" / "experts" / f"rank{rank}" / "index.json").write_bytes(encoded({
        "kernel_id": colsplit.TP4_EXPERTS.kernel_id,
        "quantization": {"layout_sha256": colsplit.colsplit4_mxfp4_kernel_layout()["layout_sha256"]}}))
    (stage / "model" / "model.index.json").write_bytes(encoded({"rank": rank, "plan": pp.tp4_plan_digest(plan)}))
    control = {"tp_rank": rank, "build_plan_sha256": "b" * 64}
    if pipeline is not None:
        control["pipeline"] = pipeline
    (stage / "control.json").write_bytes(encoded(control))
    (stage / "tp4-profile.json").write_bytes(encoded(profile))
    (stage / "activation.json").write_bytes(encoded(profile["activation"]))


def test_p2_group_targets_carry_the_pipeline_object(stage_plans, specs, tmp_path):
    serve = tmp_path / "v41_serve"
    serve.write_bytes(b"serve executable stand-in\n")
    module = load_tp4_target()
    targets = []
    for spec in specs:
        stages = [tmp_path / f"s{spec.stage}" / f"rank{rank}" for rank in range(4)]
        for rank, stage in enumerate(stages):
            plan = stage_plans[(spec.stage, rank)]
            write_stage_documents(stage, plan, rank, stage_profile(plan, rank, dspark=spec.last), spec.to_dict())
        target = module.build(stages, serve)
        assert target["pipeline"] == spec.to_dict() and target["tp_world"] == 4
        assert target["profile_sha256"] == [json.loads((s / "tp4-profile.json").read_bytes())["profile_sha256"]
                                            for s in stages]
        targets.append(target)
    assert {k: v for k, v in targets[0].items() if k not in ("pipeline", "package_sha256", "activation_sha256",
                                                              "profile_sha256")} == \
        {k: v for k, v in targets[1].items() if k not in ("pipeline", "package_sha256", "activation_sha256",
                                                           "profile_sha256")}
    json.loads(target_payload(targets[0]))
    # A rank of another pipeline stage (or a full stage) in the group is refused.
    mixed = [tmp_path / "s0" / "rank0", *[tmp_path / "s1" / f"rank{r}" for r in (1, 2, 3)]]
    with pytest.raises(SystemExit, match="different pipeline stages"):
        module.build(mixed, serve)


# ---- 3. the stage builder on a toy-sized parent ---------------------------------------------

SLOT = 4096


def toy_plan(plan: dict) -> dict:
    """The real rank Plan with every Resident operand shrunk to a few bytes (uint8)."""
    toy = copy.deepcopy(plan)
    for index, view in enumerate(toy["resident_operands"]):
        size = 16 + (index % 5) * 8
        view.update(dtype="uint8", element_bytes=1, shape=[size], element_strides=[1], bytes=size)
    validate_model_plan(toy)
    return toy


def _random(seed: str, size: int) -> bytes:
    out, counter = bytearray(), 0
    while len(out) < size:
        out += hashlib.sha256(f"{seed}/{counter}".encode()).digest()
        counter += 1
    return bytes(out[:size])


def make_parent(root: Path, plan: dict, rank: int, *, overlay: bool = True) -> Path:
    """A full TP4 rank stage of the toy Plan: real pack files, documents bound to each other,
    the Expert pack outside the stage (mounted, as on the hosts)."""
    stage, package, owner = root / f"rank{rank}", root / f"rank{rank}" / "model", f"rank{rank}"
    (package / "resident").mkdir(parents=True)
    plan_raw = encoded(plan)
    (package / "plan.json").write_bytes(plan_raw)
    pack, views = bytearray(), []
    for view in plan["resident_operands"]:
        payload = _random(f"r{rank}/{view['view_id']}", view["bytes"])
        views.append({"view_id": view["view_id"], "offset": len(pack), "length": len(payload),
                      "dtype": view["dtype"], "element_bytes": 1, "shape": view["shape"],
                      "element_strides": [1], "alignment": 4096, "sha256": sha(payload),
                      "sources": [], "source_set_sha256": sha(b"[]")})
        pack += payload + bytes(-len(payload) % 4096)
    (package / "resident" / "resident.pack").write_bytes(pack)
    resident = {"schema_version": 1, "package_kind": "mirage-resident-execution-package", "compiler_id": "mirage.deepseek_v41.rank_resident.v1",
                "identity": plan["identity"], "plan_sha256": sha(plan_raw), "build_contract_sha256": "c" * 64,
                "pack_relative_path": "resident.pack", "pack_sha256": sha(bytes(pack)), "alignment": 4096,
                "data_bytes": sum(v["length"] for v in views), "padding_bytes": len(pack) - sum(v["length"] for v in views),
                "pack_bytes": len(pack), "views": views}
    resident_raw = encoded(resident)
    (package / "resident" / "index.json").write_bytes(resident_raw)
    useful = SLOT - 96 - 32 * rank
    blocks, expert_pack = [], bytearray()
    for i in range(40 * 384):
        data = _random(f"e{rank}/{i}", useful)
        blocks.append({"layer_id": i // 384, "expert_id": i % 384, "owner": owner, "pack_offset": i * SLOT,
                       "useful_bytes": useful, "stored_bytes": SLOT, "padding_bytes": SLOT - useful,
                       "sha256": sha(data + bytes(SLOT - useful)),
                       "tensors": [{"role": "w1_e2m1", "block_offset": 0, "length": useful, "dtype": "NVFP4_PACKED",
                                    "shape": [1, useful * 2], "element_strides": [useful * 2, 1], "sha256": sha(data),
                                    "sources": [{"name": f"layers.{i // 384}.ffn.experts.{i % 384}.w1.weight",
                                                 "shard": "model-00001.safetensors", "offset": 0,
                                                 "length": useful, "sha256": sha(data)}]}]})
        expert_pack += data + bytes(SLOT - useful)
    external = root / "payloads" / owner / "experts.pack"
    external.parent.mkdir(parents=True)
    external.write_bytes(expert_pack)
    identity = plan["identity"]
    expert = {"schema_version": 1, "package_kind": "mirage-expert-execution-package", "scope": "routed-experts",
              "compiler_id": "mirage.deepseek_v41.tp4_colsplit4_pack.v1", "model_id": identity["model_id"],
              "revision": identity["revision"], "source_layout_sha256": identity["source_layout_sha256"],
              "source_manifest_sha256": "d" * 64, "config_sha256": "e" * 64, "owner": owner,
              "target_sm": "sm_121", "kernel_id": colsplit.TP4_EXPERTS.kernel_id, "kernel_plugin_abi": 1,
              "quantization_id": colsplit.TP4_EXPERTS.quantization_id,
              "quantization": {"layout_sha256": colsplit.colsplit4_mxfp4_kernel_layout()["layout_sha256"]},
              "workspace": {"bytes_per_token": 0, "max_tokens": 1}, "alignment": 4096, "pack_gap_bytes": 0,
              "arena_slot_bytes": SLOT, "data_bytes": useful * len(blocks),
              "padding_bytes": (SLOT - useful) * len(blocks), "pack_bytes": len(expert_pack),
              "pack_sha256": sha(bytes(expert_pack)), "blocks": blocks}
    expert_raw = encoded(expert)
    (package / "experts" / owner).mkdir(parents=True)
    (package / "experts" / owner / "index.json").write_bytes(expert_raw)
    (package / "experts" / owner / "experts.pack").write_bytes(b"")  # placeholder, as on the hosts
    mounts = [{"target": f"model/experts/{owner}/experts.pack", "source": str(external),
               "bytes": len(expert_pack), "sha256": expert["pack_sha256"]}]
    artifacts = []
    if rank == 0:
        (package / "artifacts").mkdir()
        for layer in (1, 14):
            descriptor = encoded({"table": {"layer_id": layer}})
            (package / "artifacts" / f"engram-layer{layer}.json").write_bytes(descriptor)
            shard = f"model-{layer:05d}-of-00046.safetensors"
            (package / "artifacts" / shard).write_bytes(b"")
            (root / "payloads" / shard).write_bytes(_random(f"engram{layer}", 1000))
            mounts.append({"target": f"model/artifacts/{shard}", "source": str(root / "payloads" / shard),
                           "bytes": 1000, "sha256": sha(_random(f"engram{layer}", 1000))})
            artifacts += [{"artifact_id": f"engram.layer{layer}.rows.descriptor", "role": "random-access-index",
                           "relative_path": f"artifacts/engram-layer{layer}.json", "sha256": sha(descriptor),
                           "bytes": len(descriptor)},
                          {"artifact_id": f"engram.layer{layer}.rows.shard", "role": "random-access-store",
                           "relative_path": f"artifacts/{shard}", "sha256": mounts[-1]["sha256"], "bytes": 1000}]
    model_root = {"schema_version": 1, "package_kind": "mirage-model-execution-package",
                  "compiler_id": "mirage.deepseek_v41.rank_local_text.v1", "identity": identity,
                  "plan": {"relative_path": "plan.json", "index_sha256": sha(plan_raw)},
                  "resident": {"relative_path": "resident/index.json", "index_sha256": sha(resident_raw)},
                  "experts": [{"owner": owner, "relative_path": f"experts/{owner}/index.json",
                               "index_sha256": sha(expert_raw)}],
                  **({"artifacts": artifacts} if artifacts else {}),
                  "totals": {"resident_pack_bytes": len(pack), "expert_pack_bytes": len(expert_pack),
                             "expert_blocks": len(blocks), "expert_packages": 1}}
    root_raw = encoded(model_root)
    (package / "model.index.json").write_bytes(root_raw)
    verify_model_package(package, payload_hashes=False)
    (stage / "mounts.json").write_bytes(encoded({"schema_version": 1, "kind": lr.MOUNTS_KIND,
                                                 "model_index_sha256": sha(root_raw), "mounts": mounts}))
    (stage / "control.json").write_bytes(encoded({
        "schema_version": 1, "kind": lr.CONTROL_KIND, "model_id": identity["model_id"],
        "revision": identity["revision"], "source_layout_sha256": identity["source_layout_sha256"],
        "tp_world": 4, "tp_rank": rank, "host": pp.TP4_HOSTS[rank], "build_plan_sha256": "b" * 64,
        "model_plan_sha256": sha(plan_raw), "max_positions": 1_048_576,
        "resident_views": len(views)}))
    profile = derive_tp4_rank_profile(plan=plan, tp_rank=rank, model_index_sha256=sha(root_raw),
                                      plan_sha256=sha(plan_raw), resident_pack_bytes=len(pack))
    (stage / "tp4-profile.json").write_bytes(encoded(profile))
    (stage / "binding.json").write_bytes(b"{}\n")
    if overlay:
        changed = [v for v in views if ".attn.wo_b." in v["view_id"] and 10 <= _layer(v["view_id"]) <= 35]
        (stage / "overlay.json").write_bytes(encoded({
            "schema_version": 1, "kind": lr.OVERLAY_KIND, "tp_rank": rank,
            "patch": {"model_id": "m", "revision": "r", "filename": "f", "sha256": "9" * 64},
            "base_resident_pack_sha256": "8" * 64, "resident_pack_sha256": resident["pack_sha256"],
            "changed_views": [{"view_id": v["view_id"], "offset": v["offset"], "bytes": v["length"],
                               "before_sha256": "7" * 64, "after_sha256": v["sha256"]} for v in changed],
            "changed_bytes": sum(v["length"] for v in changed), "expert_payloads_read": False}))
    drafter = stage / "dspark" / "model" / "resident"
    drafter.mkdir(parents=True)
    (drafter / "resident.pack").write_bytes(_random("drafter", 5000))
    (stage / "dspark" / "model" / "model.index.json").write_bytes(b'{"drafter": true}\n')
    (stage / "dspark" / "adoption.json").write_bytes(b'{"kind": "adoption"}\n')
    (stage / "dspark" / "binding.json").write_bytes(b"{}\n")
    (stage / "dspark" / "activation.json").write_bytes(b"{}\n")
    return stage


@pytest.fixture()
def toy(monkeypatch, tp4_plans):
    """Toy parents admit the subset derivation without the real graph digest."""
    real = pp._validate_parent

    def structural(plan, tp_rank):
        restored = copy.deepcopy(plan)
        restored["resident_operands"] = tp4_plans[tp_rank]["resident_operands"]
        restored["identity"] = tp4_plans[tp_rank]["identity"]
        assert {k: v for k, v in plan.items() if k not in ("resident_operands",)} == \
            {k: v for k, v in tp4_plans[tp_rank].items() if k not in ("resident_operands",)}
        real(restored, tp_rank)

    monkeypatch.setattr(pp, "_validate_parent", structural)
    return [toy_plan(plan) for plan in tp4_plans]


def _pack_view(stage: Path, index_rel: str, view: dict) -> bytes:
    index = json.loads((stage / "model" / index_rel).read_bytes())
    with open((stage / "model" / index_rel).parent / index["pack_relative_path"], "rb") as stream:
        stream.seek(view["offset"])
        return stream.read(view["length"])


@pytest.mark.parametrize("rank", (0, 3))
def test_derived_stages_hold_byte_identical_tensors(toy, tmp_path, rank):
    parent = make_parent(tmp_path / "parent", toy[rank], rank)
    specs = pp.validate_tp4_stage_ranges(P2, plan=toy[rank], dspark=True)
    outputs = []
    for spec in specs:
        output = tmp_path / f"stage{spec.stage}" / f"rank{rank}"
        output.parent.mkdir()
        result = lr.derive_layer_range_stage(parent, output, spec=spec, tp_rank=rank, dspark=spec.last)
        assert result["expert_blocks"] == 7680 and result["expert_pack_bytes"] == 7680 * SLOT
        outputs.append(output)
    parent_resident = json.loads((parent / "model/resident/index.json").read_bytes())
    parent_views = {v["view_id"]: v for v in parent_resident["views"]}
    parent_expert = json.loads((parent / f"model/experts/rank{rank}/index.json").read_bytes())
    external = Path(json.loads((parent / "mounts.json").read_bytes())["mounts"][0]["source"])
    parent_pack = external.read_bytes()
    seen = set()
    for spec, output in zip(specs, outputs):
        package = output / "model"
        plan = json.loads((package / "plan.json").read_bytes())
        assert plan == pp.derive_tp4_stage_plan(toy[rank], spec=spec, tp_rank=rank)
        # Every Resident view is the parent's bytes.
        resident = json.loads((package / "resident/index.json").read_bytes())
        assert [v["view_id"] for v in resident["views"]] == \
            [v for v in parent_views if v in {o["view_id"] for o in plan["resident_operands"]}]
        for view in resident["views"]:
            assert _pack_view(output, "resident/index.json", view) == _pack_view(parent, "resident/index.json",
                                                                                 parent_views[view["view_id"]])
            assert {k: v for k, v in view.items() if k != "offset"} == \
                {k: v for k, v in parent_views[view["view_id"]].items() if k != "offset"}
            seen.add(view["view_id"])
        # Every Expert block is the parent's bytes; records unchanged except the rebased offset.
        expert = json.loads((package / f"experts/rank{rank}/index.json").read_bytes())
        pack = (package / f"experts/rank{rank}/experts.pack").read_bytes()
        begin = spec.layer_begin * 384
        assert len(expert["blocks"]) == 7680 and not (package / f"experts/rank{rank}/experts.pack").is_symlink()
        for position, block in enumerate(expert["blocks"]):
            source = parent_expert["blocks"][begin + position]
            assert block == dict(source, pack_offset=position * SLOT)
            assert pack[position * SLOT:(position + 1) * SLOT] == \
                parent_pack[source["pack_offset"]:source["pack_offset"] + SLOT]
        assert os.stat(package / f"experts/rank{rank}/experts.pack").st_ino != external.stat().st_ino
        # The generic verifier re-hashes both packs, every view and every block.
        if not (spec.first and rank == 0):  # rank 0 stage 0 holds 0-byte Engram mount placeholders
            verify_model_package(package, payload_hashes=True)
        else:
            verify_model_package(package, payload_hashes=False)
        control = json.loads((output / "control.json").read_bytes())
        assert control["pipeline"] == spec.to_dict() and control["model_plan_sha256"] == pp.tp4_plan_digest(plan)
        profile = json.loads((output / "tp4-profile.json").read_bytes())
        pp.validate_tp4_stage_profile(profile)
        assert profile["derivation_inputs"]["dspark"] is spec.last
        receipt = json.loads((output / "layer-range.json").read_bytes())
        assert receipt["parent"]["expert_pack_source"] == str(external)
        assert receipt["stage"]["expert_pack_sha256"] == hashlib.sha256(pack).hexdigest()
        overlay = json.loads((output / "overlay.json").read_bytes())
        assert overlay["resident_pack_sha256"] == resident["pack_sha256"]
        layers = sorted({_layer(v["view_id"]) for v in overlay["changed_views"]})
        assert layers == (list(range(10, 20)) if spec.first else list(range(20, 36)))
        mounts = json.loads((output / "mounts.json").read_bytes())["mounts"]
        root = json.loads((package / "model.index.json").read_bytes())
        if spec.first and rank == 0:
            assert len(mounts) == 2 and len(root["artifacts"]) == 4
        else:
            assert mounts == [] and "artifacts" not in root
        drafter = output / "dspark" / "model" / "resident" / "resident.pack"
        if spec.last:
            assert drafter.read_bytes() == (parent / "dspark/model/resident/resident.pack").read_bytes()
            assert not os.path.samefile(drafter, parent / "dspark/model/resident/resident.pack")
            assert not (output / "dspark" / "binding.json").exists()
        else:
            assert not (output / "dspark").exists()
    assert seen == set(parent_views)


def test_bind_and_activate_a_derived_stage(toy, tmp_path):
    rank = 3
    parent = make_parent(tmp_path / "parent", toy[rank], rank, overlay=False)
    spec = pp.Tp4StageSpec(2, 1, 20, 40)
    output = tmp_path / "stage1"
    args = argparse.Namespace(parent_stage=parent, stages=2, stage=1, layer_begin=20, layer_end=40, rank=rank,
                              expert_pack=None, dspark=False, mem_total=None, co_tenant_bytes=0,
                              resident_states=3, stream_slots=384, dry_run=True)
    planned = bp._derive_tp4_layer_range_stage(output, args)
    assert planned["dry_run"] and not output.exists()
    args.dry_run = False
    result = bp._derive_tp4_layer_range_stage(output, args)
    written = json.loads((output / "tp4-profile.json").read_bytes())
    assert planned["footprint_bytes"] == pp.tp4_stage_footprint_bytes(written)
    assert planned["totals"]["headroom_bytes"] == written["totals"]["headroom_bytes"]
    assert result["pipeline"] == spec.to_dict() and not (output / "overlay.json").exists()
    root_sha = sha((output / "model" / "model.index.json").read_bytes())
    bp.bind_with_inheritance(output / "model", output / "binding.json", root_sha, [], hash_large=None)
    written = bp.write_tp4_activation(output)
    activation = json.loads((output / "activation.json").read_bytes())
    assert written["activation_sha256"] == sha((output / "activation.json").read_bytes())
    assert activation["expert_pools"][0]["slots"] == 7680 and activation["target"]["graph_variant"].endswith("pp2-stage1-rank3")


def test_derivation_fails_closed(toy, tmp_path):
    rank = 3
    parent = make_parent(tmp_path / "parent", toy[rank], rank)
    spec = pp.Tp4StageSpec(2, 0, 0, 20)
    external = Path(json.loads((parent / "mounts.json").read_bytes())["mounts"][0]["source"])
    with pytest.raises(MirageError, match="DSpark drafter belongs to the last stage"):
        lr.derive_layer_range_stage(parent, tmp_path / "a", spec=spec, tp_rank=rank, dspark=True)
    with pytest.raises(MirageError, match="full TP4 stage of rank 2"):
        lr.derive_layer_range_stage(parent, tmp_path / "b", spec=spec, tp_rank=2)
    with pytest.raises(MirageError, match="P = 1"):
        lr.derive_layer_range_stage(parent, tmp_path / "c", spec=pp.Tp4StageSpec(1, 0, 0, 40), tp_rank=rank)
    # A flipped byte in the parent Expert pack is caught against the block record.
    payload = bytearray(external.read_bytes())
    payload[5 * SLOT + 7] ^= 1
    external.write_bytes(payload)
    with pytest.raises(MirageError, match="parent bytes differ"):
        lr.derive_layer_range_stage(parent, tmp_path / "d", spec=spec, tp_rank=rank)
    # A derived stage is never a parent.
    payload[5 * SLOT + 7] ^= 1
    external.write_bytes(payload)
    lr.derive_layer_range_stage(parent, tmp_path / "e", spec=spec, tp_rank=rank)
    with pytest.raises(MirageError, match="not a full TP4 stage"):
        lr.derive_layer_range_stage(tmp_path / "e", tmp_path / "f", spec=spec, tp_rank=rank)
    with pytest.raises(MirageError, match="new directory"):
        lr.derive_layer_range_stage(parent, tmp_path / "e", spec=spec, tp_rank=rank)
