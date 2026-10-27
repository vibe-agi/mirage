"""Python mirror of the native TP group admission on synthetic rank stages.

The stages carry the real TP4 rank Plans (fixture) and the documents
``derive_tp4_rank_profile`` writes; the Expert index, model index, control and
target are synthesized in the shape of module M2's build (as the native test
``serve/tests/tp_group_target_test.cpp`` does). ``make_stage`` / ``make_target``
are shared with the M5 re-derive tool's test.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from test_deepseek_v41_tp4_plan import native, plans  # noqa: F401  (fixtures)

from mirage.adapters import deepseek_v41_nvfp4_colsplit as colsplit
from mirage.adapters import deepseek_v41_tp4_admission as adm
from mirage.adapters.deepseek_v41_tp_profile import (
    TP4_DSPARK_RESERVE_BYTES,
    TP4_HOSTS,
    TP4_MEM_TOTAL_BYTES,
    derive_tp4_rank_profile,
)
from mirage.errors import MirageError

RESIDENT_PACK = 4_967_370_752  # the deployed 1017 rank stages (tests/test_deepseek_v41_tp4_build.py)
BUILD_PLAN_SHA = "b" * 64
HOST_MEM_TOTAL = 127_600_752 * 1024


def _encoded(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write(path: Path, value) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _encoded(value)
    path.write_bytes(payload)
    return payload


def expert_index(rank: int) -> dict:
    c4 = colsplit.TP4_EXPERTS
    useful = c4.useful_bytes(rank)
    return {"owner": f"rank{rank}", "kernel_id": c4.kernel_id, "quantization_id": c4.quantization_id,
            "arena_slot_bytes": c4.slot_bytes, "pack_bytes": 15360 * c4.slot_bytes,
            "data_bytes": 15360 * useful,
            "quantization": {"layout_sha256": colsplit.colsplit4_mxfp4_kernel_layout()["layout_sha256"]},
            "blocks": [{"layer_id": i // 384, "expert_id": i % 384, "stored_bytes": c4.slot_bytes,
                        "useful_bytes": useful, "padding_bytes": c4.slot_bytes - useful} for i in range(15360)]}


def make_stage(root: Path, plan: dict, rank: int, *, profile_kwargs: dict | None = None,
               derive=derive_tp4_rank_profile) -> dict:
    """Write rank ``rank``'s stage under ``root``; returns the profile."""
    stage = Path(root)
    package = stage / "model"
    plan_payload = _write(package / "plan.json", plan)
    plan_sha = _sha(plan_payload)
    index_payload = _write(package / "experts" / f"rank{rank}" / "index.json", expert_index(rank))
    _write(package / "resident" / "index.json", {"schema_version": 1, "plan_sha256": plan_sha, "views": []})
    artifacts = ([{"artifact_id": f"engram.layer{layer}.rows.{role}"} for layer in (1, 14)
                  for role in ("descriptor", "shard")] if rank == 0 else [])
    root_doc = {"schema_version": 1, "package_kind": "mirage-model-execution-package",
                "identity": plan["identity"],
                "plan": {"relative_path": "plan.json", "index_sha256": plan_sha},
                "resident": {"relative_path": "resident/index.json",
                             "index_sha256": _sha((package / "resident" / "index.json").read_bytes())},
                "experts": [{"owner": f"rank{rank}", "relative_path": f"experts/rank{rank}/index.json",
                             "index_sha256": _sha(index_payload)}],
                **({"artifacts": artifacts} if artifacts else {}),
                "totals": {"resident_pack_bytes": RESIDENT_PACK, "expert_pack_bytes": 15360 * 5_050_368,
                           "expert_blocks": 15360, "expert_packages": 1}}
    root_sha = _sha(_write(package / "model.index.json", root_doc))
    _write(stage / "control.json", {
        "schema_version": 1, "kind": "deepseek-v41-tp4-rank-build-control",
        "model_id": plan["identity"]["model_id"], "revision": plan["identity"]["revision"],
        "source_layout_sha256": plan["identity"]["source_layout_sha256"], "tp_world": 4, "tp_rank": rank,
        "host": TP4_HOSTS[rank], "build_plan_sha256": BUILD_PLAN_SHA, "model_plan_sha256": plan_sha,
        "max_positions": plan["limits"]["max_positions"], "resident_views": len(plan["resident_operands"])})
    profile = derive(plan=plan, tp_rank=rank, model_index_sha256=root_sha, plan_sha256=plan_sha,
                     resident_pack_bytes=RESIDENT_PACK, **(profile_kwargs or {}))
    _write(stage / "memory-budget.json", profile["memory_budget"])
    _write(stage / "tp4-profile.json", profile)
    _write(stage / "activation.json", profile["activation"])
    _write(stage / "mounts.json", {"schema_version": 1, "kind": "deepseek-v41-tp4-rank-mounts",
                                   "model_index_sha256": root_sha, "mounts": []})
    _write(stage / "binding.json", {"model_index_sha256": root_sha})
    return profile


def make_target(stages: list[Path], serve_sha: str = "e" * 64) -> dict:
    """The group target of four stage directories (tp4_target.py's shape)."""
    rows = []
    for rank, stage in enumerate(stages):
        profile = json.loads((stage / "tp4-profile.json").read_bytes())
        rows.append({"package": _sha((stage / "model" / "model.index.json").read_bytes()),
                     "activation": _sha((stage / "activation.json").read_bytes()),
                     "profile": profile["profile_sha256"]})
    plan = json.loads((stages[0] / "model" / "plan.json").read_bytes())
    return {"schema_version": 1, "kind": "mirage.v41.tp-group-target", "tp_world": 4,
            "architecture_profile": adm.ARCHITECTURE_PROFILE, "model_id": adm.MODEL_ID,
            "source_revision": adm.SOURCE_REVISION,
            "source_layout_sha256": plan["identity"]["source_layout_sha256"], "served_model": "deepseek-v4.1-flash",
            "build_plan_sha256": BUILD_PLAN_SHA, "kernel_id": adm.KERNEL_ID, "layout_id": adm.LAYOUT_ID,
            "layout_sha256": colsplit.colsplit4_mxfp4_kernel_layout()["layout_sha256"],
            "quantization_id": adm.QUANTIZATION_ID, "target_sm": "sm_121", "code_arch": "sm_121a",
            "block_bytes": adm.SLOT_BYTES, "package_sha256": [r["package"] for r in rows],
            "activation_sha256": [r["activation"] for r in rows],
            "profile_sha256": [r["profile"] for r in rows], "release_build_id": serve_sha}


@pytest.fixture(scope="module")
def group(plans, tmp_path_factory):  # noqa: F811
    root = tmp_path_factory.mktemp("tp4-group")
    stages = [root / f"rank{rank}" for rank in range(4)]
    for rank, plan in enumerate(plans):
        make_stage(stages[rank], plan, rank)
    return stages, make_target(stages)


def test_every_rank_admits_with_three_banks_and_the_drafter_reserve(group):
    stages, target = group
    for rank, stage in enumerate(stages):
        rule = adm.admit_tp4_rank_stage(stage, target, rank, HOST_MEM_TOTAL)
        assert rule["rank"] == rank and rule["expert_slots"] == 15360 and rule["stream_slots"] == 384
        assert rule["mem_available_floor_bytes"] == 16 * 1024**3 and rule["headroom_bytes"] > 0
        assert rule["mem_total_bytes"] == TP4_MEM_TOTAL_BYTES
        reserve = next(t for t in rule["terms"] if t["name"] == "dspark_drafter_reserve")
        assert reserve["bytes"] == TP4_DSPARK_RESERVE_BYTES and reserve["steady_state"] is True
        activation = json.loads((stage / "activation.json").read_bytes())
        assert activation["expert_pools"][0]["demand_slots"] == 44
    with pytest.raises(MirageError):
        adm.admit_tp4_rank_stage(stages[1], target, 2, HOST_MEM_TOTAL)
    with pytest.raises(MirageError):
        adm.admit_tp4_rank_stage(stages[3], target, 3, TP4_MEM_TOTAL_BYTES - 1)


def _rebuilt(plans, tmp_path, rank: int, **profile_kwargs):  # noqa: F811
    """A single-rank stage whose target names it (the other ranks' digests are placeholders)."""
    stage = tmp_path / f"rank{rank}"
    profile = make_stage(stage, plans[rank], rank, profile_kwargs=profile_kwargs)
    target = make_target([stage] * 4)
    return stage, target, profile


@pytest.mark.parametrize("rank", range(4))
def test_pre_m5_stages_are_rejected(plans, tmp_path, rank):  # noqa: F811
    """A stage derived with four banks, 41 demand slots or no drafter reserve (the
    deployed pre-M5 documents) fails the M5 admission; so does any forged pin."""
    from mirage.adapters import deepseek_v41_tp_profile as tp
    stage, target, _ = _rebuilt(plans, tmp_path, rank, dspark_reserve_bytes=0)
    with pytest.raises(MirageError, match="reserve"):
        adm.admit_tp4_rank_stage(stage, target, rank, HOST_MEM_TOTAL)
    old = dict(RESIDENT_STATES=tp.RESIDENT_STATES, DEMAND_SLOTS=tp.DEMAND_SLOTS)
    try:
        tp.RESIDENT_STATES, tp.DEMAND_SLOTS = 4, 41
        stage, target, _ = _rebuilt(plans, tmp_path / "old", rank)
    finally:
        tp.RESIDENT_STATES, tp.DEMAND_SLOTS = old["RESIDENT_STATES"], old["DEMAND_SLOTS"]
    with pytest.raises(MirageError, match="resident banks"):
        adm.admit_tp4_rank_stage(stage, target, rank, HOST_MEM_TOTAL)


def test_forged_documents_are_rejected(plans, tmp_path):  # noqa: F811
    stage, target, profile = _rebuilt(plans, tmp_path, 2)
    assert adm.admit_tp4_rank_stage(stage, target, 2, HOST_MEM_TOTAL)["expert_slots"] == 15360
    forged = copy.deepcopy(profile)
    forged["activation"]["expert_pools"][0]["demand_slots"] = 41
    forged["activation_sha256"] = adm.canonical_sha(forged["activation"])
    forged.pop("profile_sha256")
    forged["profile_sha256"] = adm.canonical_sha(forged)
    _write(stage / "tp4-profile.json", forged)
    _write(stage / "activation.json", forged["activation"])
    target = make_target([stage] * 4)
    with pytest.raises(MirageError, match="demand_slots|Expert pool"):
        adm.admit_tp4_rank_stage(stage, target, 2, HOST_MEM_TOTAL)


def test_paged_stage_admits_with_its_bounded_pool(plans, tmp_path):  # noqa: F811
    """A4: a paged rank stage (expert_residency="paged") admits with its own slot count
    and prewarm; the full stage still admits only with all 15,360 blocks."""
    stage, target, profile = _rebuilt(plans, tmp_path, 2, expert_residency="paged", expert_slots=7680,
                                      prewarm_blocks=1000)
    rule = adm.admit_tp4_rank_stage(stage, target, 2, HOST_MEM_TOTAL)
    assert rule["expert_slots"] == 7680 and rule["full_expert_residency"] is False
    assert rule["prewarm_blocks"] == 1000 and rule["expert_arena_bytes"] == 7680 * adm.SLOT_BYTES
    full_stage, full_target, _ = _rebuilt(plans, tmp_path / "full", 2)
    rule = adm.admit_tp4_rank_stage(full_stage, full_target, 2, HOST_MEM_TOTAL)
    assert rule["full_expert_residency"] is True and rule["prewarm_blocks"] == 15360


def _reseal(stage: Path, profile: dict) -> dict:
    profile = copy.deepcopy(profile)
    profile["activation_sha256"] = adm.canonical_sha(profile["activation"])
    profile["memory_budget_sha256"] = adm.canonical_sha(profile["memory_budget"])
    profile.pop("profile_sha256")
    profile["profile_sha256"] = adm.canonical_sha(profile)
    _write(stage / "tp4-profile.json", profile)
    _write(stage / "activation.json", profile["activation"])
    _write(stage / "memory-budget.json", profile["memory_budget"])
    return make_target([stage] * 4)


@pytest.mark.parametrize("edit", [
    lambda p: p.update(full_expert_residency=True),                      # paged geometry, full flag
    lambda p: p.update(slot_count=7000),                                 # profile slots != Rule H's
    lambda p: p["activation"]["expert_pools"][0].update(slots=7000),     # pool slots != profile's
    lambda p: p["activation"]["expert_pools"][0].update(prewarm_blocks=7681),
    lambda p: p["activation"]["io"].update(queue_depth=15360 + 384),
    lambda p: p["totals"].update(expert_arena_bytes=(15360 + 384) * adm.SLOT_BYTES),
    lambda p: p.update(slot_count=383, full_expert_residency=False),
])
def test_forged_paged_documents_are_rejected(plans, tmp_path, edit):  # noqa: F811
    stage, _, profile = _rebuilt(plans, tmp_path, 1, expert_residency="paged", expert_slots=7680)
    forged = copy.deepcopy(profile)
    edit(forged)
    target = _reseal(stage, forged)
    with pytest.raises(MirageError):
        adm.admit_tp4_rank_stage(stage, target, 1, HOST_MEM_TOTAL)


def test_full_stage_with_a_forged_partial_pool_is_rejected(plans, tmp_path):  # noqa: F811
    stage, _, profile = _rebuilt(plans, tmp_path, 3)
    forged = copy.deepcopy(profile)
    forged["activation"]["expert_pools"][0]["prewarm_blocks"] = 0
    target = _reseal(stage, forged)
    with pytest.raises(MirageError, match="all 15,360"):
        adm.admit_tp4_rank_stage(stage, target, 3, HOST_MEM_TOTAL)
