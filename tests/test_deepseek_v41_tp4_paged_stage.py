"""A4: tp4/paged_stage.py derives a paged-Expert copy of a full TP4 rank stage
(hard links, three new documents) that the admission mirror accepts, without
touching the source stage."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

from test_deepseek_v41_tp4_admission import HOST_MEM_TOTAL, make_stage, make_target
from test_deepseek_v41_tp4_plan import native, plans  # noqa: F401  (fixtures)

from mirage.adapters import deepseek_v41_tp4_admission as adm
from mirage.errors import MirageError

TOOL = Path(__file__).resolve().parents[1] / "runtime/experiments/deepseek_v41/tp4/paged_stage.py"


def _tool():
    spec = importlib.util.spec_from_file_location("paged_stage", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def test_paged_copy_admits_and_leaves_the_stage_unchanged(plans, tmp_path):  # noqa: F811
    tool = _tool()
    stage = tmp_path / "rank2"
    make_stage(stage, plans[2], 2)
    (stage / "overlay.json").write_text("{}\n")
    before = _snapshot(stage)
    full_rule = adm.admit_tp4_rank_stage(stage, make_target([stage] * 4), 2, HOST_MEM_TOTAL)
    assert full_rule["full_expert_residency"] is True

    report = tool.make_paged_stage(stage, tmp_path / "rank2-paged", 7680)
    out = Path(report["out"])
    assert _snapshot(stage) == before  # the source stage is byte-for-byte unchanged
    assert report["slots"] == 7680 and report["prewarm_blocks"] == 7680 and report["tp_rank"] == 2
    for name in ("model/plan.json", "model/model.index.json", "control.json", "mounts.json", "overlay.json"):
        assert os.stat(out / name).st_ino == os.stat(stage / name).st_ino  # linked, not copied
    for name in ("activation.json", "tp4-profile.json", "memory-budget.json"):
        assert os.stat(out / name).st_ino != os.stat(stage / name).st_ino
    rule = adm.admit_tp4_rank_stage(out, make_target([out] * 4), 2, HOST_MEM_TOTAL)
    assert rule["full_expert_residency"] is False and rule["expert_slots"] == 7680
    assert json.loads((out / "tp4-profile.json").read_bytes())["profile_sha256"] == report["profile_sha256"]

    quarter = tool.make_paged_stage(stage, tmp_path / "rank2-quarter", 3840, 0)
    assert (quarter["slots"], quarter["prewarm_blocks"]) == (3840, 0)
    assert adm.admit_tp4_rank_stage(Path(quarter["out"]), make_target([Path(quarter["out"])] * 4), 2,
                                    HOST_MEM_TOTAL)["prewarm_blocks"] == 0
    with pytest.raises(MirageError):
        tool.make_paged_stage(stage, tmp_path / "rank2-paged", 7680)  # OUT exists
    with pytest.raises(MirageError):
        tool.make_paged_stage(stage, tmp_path / "rank2-bad", 15360)  # not a bounded pool
    assert not (tmp_path / "rank2-bad").exists()
    assert _snapshot(stage) == before
