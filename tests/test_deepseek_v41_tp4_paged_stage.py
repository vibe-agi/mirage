"""A4: tp4/paged_stage.py switches a full TP4 rank stage to a paged Expert pool in
place (three documents, atomic replace, snapshot) and back, without touching any
other file's identity (binding.json pins model files by inode and ctime)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

from test_deepseek_v41_tp4_admission import HOST_MEM_TOTAL, make_stage, make_target
from test_deepseek_v41_tp4_plan import native, plans  # noqa: F401  (fixtures)

from mirage.adapters import deepseek_v41_tp4_admission as adm
from mirage.errors import MirageError

TOOL = Path(__file__).resolve().parents[1] / "runtime/experiments/deepseek_v41/tp4/paged_stage.py"
DOCUMENTS = ("tp4-profile.json", "memory-budget.json", "activation.json")


def _tool():
    spec = importlib.util.spec_from_file_location("paged_stage", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _identities(root: Path) -> dict[str, tuple]:
    """Every file but the three documents: bytes and the stat fields binding.json pins."""
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in DOCUMENTS:
            st = os.stat(path)
            out[str(path.relative_to(root))] = (path.read_bytes(), st.st_dev, st.st_ino, st.st_size,
                                                st.st_mtime_ns, st.st_ctime_ns)
    return out


def _admit(stage: Path) -> dict:
    return adm.admit_tp4_rank_stage(stage, make_target([stage] * 4), 2, HOST_MEM_TOTAL)


def test_apply_and_restore_switch_only_the_three_documents(plans, tmp_path):  # noqa: F811
    tool = _tool()
    stage = tmp_path / "rank2"
    make_stage(stage, plans[2], 2)
    others = _identities(stage)
    original = {name: (stage / name).read_bytes() for name in DOCUMENTS}
    assert _admit(stage)["full_expert_residency"] is True

    report = tool.apply(stage, tmp_path / "snap", 7680)
    assert (report["slots"], report["prewarm_blocks"], report["tp_rank"]) == (7680, 7680, 2)
    assert _identities(stage) == others  # no other file's bytes, inode or ctime moved
    rule = _admit(stage)
    assert rule["full_expert_residency"] is False and rule["expert_slots"] == 7680
    assert {name: (tmp_path / "snap" / name).read_bytes() for name in DOCUMENTS} == original

    with pytest.raises(MirageError, match="already paged"):
        tool.apply(stage, tmp_path / "snap", 3840)
    tool.restore(stage, tmp_path / "snap")
    assert {name: (stage / name).read_bytes() for name in DOCUMENTS} == original
    assert _identities(stage) == others and _admit(stage)["full_expert_residency"] is True

    # Again at 25 % without prewarm, reusing the (identical) snapshot.
    report = tool.apply(stage, tmp_path / "snap", 3840, 0)
    assert (report["slots"], report["prewarm_blocks"]) == (3840, 0)
    assert _admit(stage)["prewarm_blocks"] == 0
    tool.restore(stage, tmp_path / "snap")
    assert {name: (stage / name).read_bytes() for name in DOCUMENTS} == original


def test_apply_refuses_bad_requests_without_writing(plans, tmp_path):  # noqa: F811
    tool = _tool()
    stage = tmp_path / "rank2"
    make_stage(stage, plans[2], 2)
    before = {name: (stage / name).read_bytes() for name in DOCUMENTS}
    with pytest.raises(MirageError):
        tool.apply(stage, tmp_path / "snap", 15360)  # not a bounded pool
    with pytest.raises(MirageError):
        tool.apply(stage, tmp_path / "snap", 7680, 7681)  # prewarm beyond the slots
    assert not (tmp_path / "snap").exists()
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "tp4-profile.json").write_text("{}\n")
    with pytest.raises(MirageError, match="other documents"):
        tool.apply(stage, tmp_path / "other", 7680)
    assert {name: (stage / name).read_bytes() for name in DOCUMENTS} == before
