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

KV2 (2026-10-28, docs/plans/2026-10-28-kv-cache.md): ten checkpoints per resident
bank instead of 8 + 4 + 4 re-pinned the profiles and targets (the Plans are
unchanged). ``PRE_KV2_PROFILE_SHA256`` keeps the previous pins: the pre-KV2
checkpoints term reproduces them byte for byte, so KV2 moves that term (and what
Rule H derives from it) and nothing else.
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
# Pinned for sanitized TP4_HOSTS=("node-0", "node-1", "node-2", "node-3") (86cb421f).
PROFILE_SHA256 = (
    "ae9223b48c4aa525e99a070245e97c196c454e7635c7f0c68a9122be29faf086",
    "bae95b419a1dfb362935599560f93e4b1634b7564b8b96607a78a3c96a7cf0b4",
    "1b8793ce598cbdee66471f0470a60f6e85686c8063483f0a827b6fd51bb4ac4e",
    "96b2f551ff48ecad4011c86f0dbcdde582ce236b2e7c6d6a8e9a9ca70553f02c",
)
TARGET_SHA256 = "9f779cd20d9655fd06cb6ca45a909e9c77715019d7ff659e060c8a32ac37919b"
TARGET_OVERLAY_SHA256 = "546ddaeab0272a832f04808e39b2122226d6c3006ce327de692c8b4c3baa8a5d"
# Before KV2 (8 + 4 x 2 checkpoints for three banks).
PRE_KV2_PROFILE_SHA256 = (
    "39da36003d858e4bea60c0c53062cb2ee3e0138f1e1bf8fa49ab21f1f184fe6b",
    "fe096bd383245aabc87c9dfad2d6f007a35b3e19c535045edae9e856743cd9d6",
    "cce0c272d140f60944f591b90e9c614f520426cb4d9fe782c4aeae202a2fcb00",
    "d71fc724bf2313403446dbdc0716ba5082e3d913c6b142c402e0d3b52ec0d5d6",
)
PRE_KV2_TARGET_SHA256 = "bf2a5e93b7254314ee5db56e58dd05fe982bba17a0cbbe6e1a7c72d502a07be8"
CHECKPOINT_BYTES = 5_267_456  # 40 window rings + the ratio-2 compressor tails, per rank


def pre_kv2_checkpoints(monkeypatch) -> None:
    """Derive the "checkpoints" term as before KV2: 8 for bank 0 + 4 per other bank."""
    from mirage.adapters import deepseek_v41_budget as budget

    original = budget.budget_term

    def term(name, value, **kwargs):
        if name == "checkpoints" and kwargs.get("note", "").startswith(f"{budget.RESIDENT_CHECKPOINTS} per resident"):
            states = value // (budget.RESIDENT_CHECKPOINTS * CHECKPOINT_BYTES)
            assert value == budget.RESIDENT_CHECKPOINTS * states * CHECKPOINT_BYTES
            value = (8 + 4 * (states - 1)) * CHECKPOINT_BYTES
            kwargs["note"] = (f"8 main + 4 x {states - 1} other resident states: checkpoints of "
                              "(40 window rings + compressor tails)")
        return original(name, value, **kwargs)

    monkeypatch.setattr(budget, "budget_term", term)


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


def test_kv2_moves_only_the_checkpoints_term(tp4_plans, monkeypatch):
    """The pre-KV2 term reproduces the previous pins; rederive_profile.py's allow-list
    accepts the KV2 delta: checkpoints 84,279,296 -> 158,023,680 B (+73,744,384 per rank)."""
    from runtime.experiments.deepseek_v41.tp4 import rederive_profile as rp

    for rank, plan in enumerate(tp4_plans):
        kwargs = dict(plan=plan, tp_rank=rank, model_index_sha256="a" * 64, plan_sha256=PLAN_SHA256[rank],
                      resident_pack_bytes=RESIDENT_PACK)
        new = derive_tp4_rank_profile(**kwargs)
        with monkeypatch.context() as m:
            pre_kv2_checkpoints(m)
            old = derive_tp4_rank_profile(**kwargs)
        assert old["profile_sha256"] == PRE_KV2_PROFILE_SHA256[rank]
        delta = rp.profile_delta(old, new)
        assert delta["terms"]["checkpoints"] == [16 * CHECKPOINT_BYTES, 30 * CHECKPOINT_BYTES]
        assert delta["terms"]["checkpoints"] == [84_279_296, 158_023_680]
        assert delta["headroom_delta_bytes"] == -73_744_384
        assert delta["plan"] == {"changed": False}
        assert {path for path in delta["changed_paths"] if not path.startswith(("rule_h.", "totals."))} == {
            "profile_sha256", "activation_sha256", "memory_budget_sha256", "activation.limits.cuda_uma_ceiling_bytes",
            "memory_budget.terms[checkpoints].bytes", "memory_budget.terms[checkpoints].note"}


@pytest.mark.parametrize("overlay", (False, True))
def test_full_tp4_group_target_bytes_are_unchanged(tp4_plans, tmp_path, overlay):
    stages = full_stages(tmp_path, tp4_plans, overlay=overlay)
    serve = tmp_path / "v41_serve"
    serve.write_bytes(b"serve executable stand-in\n")
    target = load_tp4_target().build(stages, serve)
    assert "pipeline" not in target
    assert sha(target_payload(target)) == (TARGET_OVERLAY_SHA256 if overlay else TARGET_SHA256)


def test_pre_kv2_group_target_bytes_are_reproduced(tp4_plans, tmp_path, monkeypatch):
    """The previous target pin comes back with the pre-KV2 checkpoints term."""
    pre_kv2_checkpoints(monkeypatch)
    stages = full_stages(tmp_path, tp4_plans, overlay=False)
    serve = tmp_path / "v41_serve"
    serve.write_bytes(b"serve executable stand-in\n")
    assert sha(target_payload(load_tp4_target().build(stages, serve))) == PRE_KV2_TARGET_SHA256
