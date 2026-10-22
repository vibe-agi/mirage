"""The drafter's loadable package and Activation (mirage.adapters.deepseek_v41_dspark_activation).

A tiny synthetic drafter checkpoint (the reduced geometry of test_deepseek_v41_dspark_plan,
real expert shapes) is cut by M2 for rank 3, its M3a Plan is compiled, and the adopted
package is written beside it: the loader's view of the package (plan.json, re-pointed
Resident index, hard-linked packs, root with shared_operands) verifies with the target's
verifiers, binds, and yields a valid Activation. The committed tiny Plan fixture the C++
drafter tests consume is pinned to the compiler's output.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures" / "deepseek_v41_dspark"))
from make_tiny_plan import IDENTITY, MAX_POSITIONS, RANK, TOKENIZER, render, tiny_config, tiny_plan  # noqa: E402
from test_deepseek_v41_tp4_experts import _write_safetensors  # noqa: E402

from mirage.adapters import deepseek_v41_dspark as d
from mirage.adapters import deepseek_v41_dspark_activation as da
from mirage.adapters import deepseek_v41_dspark_package as dp
from mirage.adapters import deepseek_v41_dspark_plan as pl
from mirage.adapters import deepseek_v41_tp4_experts as tx
from mirage.errors import MirageError
from mirage.model_activation import load_model_activation_manifest, validate_model_activation
from mirage.model_binding import load_model_binding_receipt
from mirage.model_package import verify_model_package

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/deepseek_v41_dspark/tiny_rank3_plan.json"
WORKSPACE = 91_392


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pattern(size: int, seed: int) -> bytes:
    return (hashlib.sha256(seed.to_bytes(4, "little")).digest() * (size // 32 + 1))[:size]


@pytest.fixture(scope="module")
def stage(tmp_path_factory):
    """M2's rank-3 package of the tiny checkpoint under <stage>/model/dspark."""
    source = tmp_path_factory.mktemp("official")
    config = tiny_config()
    geo = d.geometry(config)
    shards = {"model-00044-of-00048.safetensors": {}, "model-00045-of-00048.safetensors": {}}
    weight_map = {}
    for index, spec in enumerate(d.tensor_specs(geo)):
        shard = sorted(shards)[index % 2]
        shards[shard][spec.name] = (spec.dtype, spec.shape, _pattern(spec.bytes, index))
        weight_map[spec.name] = shard
    for name in d.SHARED_TARGET_TENSORS:
        weight_map[name] = "model-00001-of-00048.safetensors"
    # M12: the drafter's own head quarter is cut from the target shard (the embedding stays shared).
    head = next(t for t in d.shared_specs(geo) if t.name == "head.weight")
    shards["model-00001-of-00048.safetensors"] = {head.name: (head.dtype, head.shape, _pattern(head.bytes, 9_999))}
    manifest = {}
    for shard, tensors in shards.items():
        _write_safetensors(source / shard, tensors)
        raw = (source / shard).read_bytes()
        manifest[shard] = {"oid": "0" * 40, "sha256": _sha(raw), "size": len(raw)}
    (source / "config.json").write_text(json.dumps(config))
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    inv = d.load_inventory(source)
    receipt = tx.verify_official_shards(source, manifest, sorted(shards), model_id=IDENTITY["model_id"],
                                        revision=IDENTITY["revision"], workers=2)
    out = tmp_path_factory.mktemp("stage")
    dp.build_dspark_package(source, out / "model" / "dspark", RANK, inv=inv, records=dp.tensor_records(source, inv),
                            identity=IDENTITY, shard_receipt=receipt, workspace_bytes=WORKSPACE,
                            tokenizer_sha256=TOKENIZER, workers=2, direct_io=False)
    return out, inv, config


def test_committed_tiny_plan_fixture_is_the_compiler_output():
    assert FIXTURE.read_bytes() == render(tiny_plan()), "regenerate with make_tiny_plan.py"


def test_adopt_bind_and_activate(stage):
    out, inv, config = stage
    m2 = out / "model" / "dspark"
    plan = tiny_plan()
    record = da.adopt_dspark_package(m2, out / "dspark", plan)
    package = out / "dspark" / "model"
    assert record["kind"] == da.ADOPTION_KIND and record["tp_rank"] == RANK
    assert record["shared_operands"] == [f"resident.embed.weight.rank{RANK}"]   # M12: the head is a pack view
    assert plan["resident_operands"][-2]["view_id"] == f"resident.head.weight.rank{RANK}"
    assert plan["resident_operands"][-2]["dtype"] == "bf16"
    assert record["nodes"] == 16 and record["expert_blocks"] == 4
    # plan.json is the compiled Plan; the Resident index is M2's re-pointed to it.
    assert json.loads((package / "plan.json").read_bytes()) == plan
    resident = json.loads((package / "resident" / "index.json").read_bytes())
    m2_resident = json.loads((m2 / "resident" / "index.json").read_bytes())
    assert resident["plan_sha256"] == _sha((package / "plan.json").read_bytes()) == record["plan_sha256"]
    assert resident["identity"] == plan["identity"] and resident["views"] == m2_resident["views"]
    assert resident["build_contract_sha256"] == m2_resident["build_contract_sha256"]
    assert resident["pack_sha256"] == m2_resident["pack_sha256"]
    # Packs are hard links of M2's files, never copies.
    for relative in ("resident/resident.pack", f"experts/rank{RANK}/index.json", f"experts/rank{RANK}/experts.pack"):
        assert os.path.samefile(m2 / relative, package / relative)
    assert (m2 / "plan-stub.json").is_file() and not (package / "plan-stub.json").exists()
    root = json.loads((package / "model.index.json").read_bytes())
    assert root["shared_operands"] == record["shared_operands"] and root["compiler_id"] == da.COMPILER_ID
    assert root["totals"] == {"resident_pack_bytes": resident["pack_bytes"],
                              "expert_pack_bytes": record["expert_pack_bytes"], "expert_blocks": 4, "expert_packages": 1}
    # The target's verifier accepts the package with the shared view outside the closure.
    verification = verify_model_package(package)
    assert verification.resident_views == len(resident["views"]) and verification.expert_block_count == 4
    assert verification.model_index_sha256 == record["model_index_sha256"]
    # Idempotent.
    assert da.adopt_dspark_package(m2, out / "dspark", plan) == record
    # Binding + activation.
    bound = da.bind_dspark_package(out / "dspark", cuda_uma_ceiling_bytes=1 << 30)
    receipt = load_model_binding_receipt(out / "dspark" / "binding.json")
    assert receipt.model_index_sha256 == record["model_index_sha256"] and receipt.content_verified
    assert sorted(f.relative_path for f in receipt.files) == sorted([
        "model.index.json", "plan.json", "resident/index.json", "resident/resident.pack",
        f"experts/rank{RANK}/index.json", f"experts/rank{RANK}/experts.pack"])
    manifest = load_model_activation_manifest(out / "dspark" / "activation.json")
    assert manifest.limits.sessions == 1 and manifest.limits.positions == MAX_POSITIONS
    assert [(p.pool_id, p.kernel_id, p.slots, p.demand_slots, p.prewarm_blocks) for p in manifest.expert_pools] == [
        (da.POOL_ID, pl.EXPERT_KERNEL, 4, 4, 4)]
    assert validate_model_activation(manifest).pool_ids == (da.POOL_ID,)
    assert bound["activation_sha256"] == _sha((out / "dspark" / "activation.json").read_bytes())
    # Re-binding is idempotent; a different ceiling is a different activation.
    assert da.bind_dspark_package(out / "dspark", cuda_uma_ceiling_bytes=1 << 30) == bound
    with pytest.raises(MirageError, match="different activation"):
        da.bind_dspark_package(out / "dspark", cuda_uma_ceiling_bytes=2 << 30)


def test_adoption_fails_closed(stage, tmp_path):
    out, inv, config = stage
    m2 = out / "model" / "dspark"
    plan = tiny_plan()
    # Another rank's Plan does not adopt rank 3's pack.
    other = pl.compile_deepseek_v41_dspark_rank_plan(config, 2, inv, identity=IDENTITY,
                                                     tokenizer_sha256=TOKENIZER, max_positions=MAX_POSITIONS)
    with pytest.raises(MirageError, match="pack order"):
        da.adopt_dspark_package(m2, tmp_path / "a", other)
    # The shared views must be exactly the stub's.
    truncated = json.loads(json.dumps(plan))
    truncated["resident_operands"] = truncated["resident_operands"][:-1]
    with pytest.raises(MirageError):
        da.adopt_dspark_package(m2, tmp_path / "b", truncated)
    # A plan whose identity differs from the stub's (beyond graph_sha256) is another model.
    renamed = json.loads(json.dumps(plan))
    renamed["identity"]["revision"] = "f" * 40
    with pytest.raises(MirageError, match="identity"):
        da.adopt_dspark_package(m2, tmp_path / "c", renamed)
    # An existing adopted tree with a different plan is refused, not overwritten.
    da.adopt_dspark_package(m2, tmp_path / "d", plan)
    changed = json.loads(json.dumps(plan))
    changed["nodes"][0]["workspace_bytes"] += 256
    with pytest.raises(MirageError, match="different plan.json"):
        da.adopt_dspark_package(m2, tmp_path / "d", changed)
    # The activation's ceiling and demand slots are validated.
    with pytest.raises(MirageError, match="positive"):
        da.dspark_activation_manifest(tmp_path / "d", cuda_uma_ceiling_bytes=0)
    with pytest.raises(MirageError, match="demand_slots"):
        da.dspark_activation_manifest(tmp_path / "d", cuda_uma_ceiling_bytes=1, demand_slots=5)
