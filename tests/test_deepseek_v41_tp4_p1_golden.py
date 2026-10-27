"""P=1 goldens: the full TP4 rank Plans, profiles and group target stay byte-identical.

Pinned on tpn/world-n 2d804a2 (before the layer-range stage builder) so that the
pipeline (P > 1) additions provably leave today's full-model output unchanged:

* the four compiled TP4 rank Plans (frozen 1017 inventory fixture) as written by
  tp4-prepare (``encoded``: sort_keys, indent 2, trailing newline);
* ``derive_tp4_rank_profile`` over each Plan with the deployed resident pack size;
* ``tp4_target.build`` over four synthetic stage directories (with and without the
  1017 overlay receipts): the JSON bytes tp4_target.py writes.

The production target b5dcb5de... can only be regenerated on the hosts (it pins
the live stage files); these are its offline function-level equivalents.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from test_deepseek_v41_tp4_plan import native  # noqa: F401  (fixture)
from test_deepseek_v41_tp4_admission import RESIDENT_PACK, make_stage

from mirage.adapters.deepseek_v41_tp_profile import derive_tp4_rank_profile, validate_tp4_rank_profile
from runtime.experiments.deepseek_v41.full_target_build.plan_build import compile_tp4_rank_plans

REPO = Path(__file__).resolve().parents[1]
PLAN_SHA256 = (
    "876de6448b61e11fbdb76b60d17dccae6a91a4908bc624e5a96ae14ab0d682e9",
    "b0cc542ef10ef17a4fb9e1a36a1668d834a3e8749e82bfbcec4ddad20170b9e1",
    "aeb83f7469fe24eed6161c3aa865c317d5f9cab07f9e6a043b487032fdd1f79a",
    "5985cd299743bdde1a23ec229506c2dfd02455374af0aebc48bb5f28cf50c8d9",
)
PROFILE_SHA256 = (
    "5c07ba898d8a51f5033765d9f5147f7f4e92dd3b35e2f11fe26be70876ba4c66",
    "0772a9a726a38a92123471ab3b7aff41ce7f92f44280a0dbdaf0d4815076bbe1",
    "da217e7cecdc5cac798a7ee2ae138db881c2e28ddc0f011a91e842cc87312b20",
    "ec70ac95b89617dec8df485aa08544a66ed1c417bb986887d1452d4f6d3138ed",
)
TARGET_SHA256 = "51d07f975f3a42ddbb0e692f073635102e732b3c2117e5177e841e29fb555678"
TARGET_OVERLAY_SHA256 = "98f4a7b05f39acf63cf3b43b55c43e9bd04ad2da1fddde9e4eb0001f0f37b0d3"


def encoded(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def load_tp4_target():
    path = REPO / "runtime/experiments/deepseek_v41/tp4/tp4_target.py"
    spec = importlib.util.spec_from_file_location("tp4_target_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def target_payload(target: dict) -> bytes:
    return (json.dumps(target, indent=2, sort_keys=True) + "\n").encode()


@pytest.fixture(scope="module")
def tp4_plans(native):  # noqa: F811
    inspection, contract = native
    return compile_tp4_rank_plans(contract, model_id=inspection.model_id, revision=inspection.revision)


def full_stages(root: Path, plans, *, overlay: bool) -> list[Path]:
    stages = [root / f"rank{rank}" for rank in range(4)]
    for rank, plan in enumerate(plans):
        make_stage(stages[rank], plan, rank)
        if overlay:
            resident = json.loads((stages[rank] / "model/resident/index.json").read_bytes())
            resident["pack_sha256"] = f"{rank + 1:064x}"
            (stages[rank] / "model/resident/index.json").write_bytes(encoded(resident))
            (stages[rank] / "overlay.json").write_bytes(encoded({
                "schema_version": 1, "kind": "mirage.v41.tp4-resident-overlay", "tp_rank": rank,
                "patch": {"model_id": "m", "revision": "r", "filename": "f", "sha256": "9" * 64},
                "resident_pack_sha256": f"{rank + 1:064x}"}))
    return stages


def test_full_tp4_rank_plans_are_unchanged(tp4_plans):
    assert tuple(sha(encoded(plan)) for plan in tp4_plans) == PLAN_SHA256


def test_full_tp4_rank_profiles_are_unchanged(tp4_plans):
    digests = []
    for rank, plan in enumerate(tp4_plans):
        profile = derive_tp4_rank_profile(plan=plan, tp_rank=rank, model_index_sha256="a" * 64,
                                          plan_sha256=PLAN_SHA256[rank], resident_pack_bytes=RESIDENT_PACK)
        validate_tp4_rank_profile(profile)
        assert "pipeline" not in profile and "pipeline" not in profile["derivation_inputs"]
        digests.append(profile["profile_sha256"])
    assert tuple(digests) == PROFILE_SHA256


@pytest.mark.parametrize("overlay", (False, True))
def test_full_tp4_group_target_bytes_are_unchanged(tp4_plans, tmp_path, overlay):
    stages = full_stages(tmp_path, tp4_plans, overlay=overlay)
    serve = tmp_path / "v41_serve"
    serve.write_bytes(b"serve executable stand-in\n")
    target = load_tp4_target().build(stages, serve)
    assert "pipeline" not in target
    assert sha(target_payload(target)) == (TARGET_OVERLAY_SHA256 if overlay else TARGET_SHA256)
