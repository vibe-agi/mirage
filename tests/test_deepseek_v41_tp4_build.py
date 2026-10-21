"""TP4 Build plan (full_target_build/plan_build.py) on the 1017 inventory."""

from __future__ import annotations

import hashlib
import os
import json

import pytest

from test_deepseek_v41_tp4_plan import native  # noqa: F401  (fixture)

from runtime.experiments.deepseek_v41.full_target_build.build_package import (
    TP4_LITERAL_VIEWS,
    _tp4_engram_descriptors,
    inherit_literal_views,
    verify_source_shards,
)
from runtime.experiments.deepseek_v41.full_target_build.plan_build import (
    TP4_KIND,
    compile_tp4_rank_plans,
    make_tp4_plan,
)
from mirage.errors import MirageError


def _manifest(inspection):
    return {path: {"oid": "0" * 40, "sha256": f"{index:064x}", "size": size}
            for index, (path, size) in enumerate(sorted(inspection.shard_file_bytes.items()))}


def test_tp4_build_plan_ranks_pools_and_sources(native):  # noqa: F811
    inspection, contract = native
    plan = make_tp4_plan(inspection, contract, manifest=_manifest(inspection))
    assert plan["kind"] == TP4_KIND and plan["target"]["tp_world_size"] == 4
    assert [r["host"] for r in plan["ranks"]] == ["spark-2a59", "spark-33bb", "spark-bc70",
                                                  "spark-c4e4"]
    for rank, item in enumerate(plan["ranks"]):
        assert item["graph_variant"] == f"deepseek-v41-flash-1017-text-decode-tp4-rank{rank}"
        assert (item["resident_views"], item["resident_bytes_before_alignment"],
                item["resident_pack_bytes"]) == (1219, 4_634_693_376, 4_636_413_952)
        pool = item["expert_pool"]
        assert (pool["blocks"], pool["slot_bytes"], pool["pack_bytes"]) == (
            15_360, 5_349_376, 82_166_415_360)
        assert pool["data_bytes"] == 15_360 * (5_345_304 if rank < 2 else 4_608_024)
        proposal = pool["mxfp4_proposal"]
        assert (proposal["slot_bytes"], proposal["pack_bytes"]) == (5_050_368, 77_573_652_480)
        assert proposal["data_bytes"] == 15_360 * (5_048_320 if rank < 2 else 4_352_000)
        assert bool(item["engram_tables"]) == (rank == 0)
    assert [t["layer_id"] for t in plan["ranks"][0]["engram_tables"]] == [1, 14]
    assert len({item["plan_sha256"] for item in plan["ranks"]}) == 4
    assert all("sha256" in row for row in plan["sources"]["resident_shards"])
    again = make_tp4_plan(inspection, contract, manifest=_manifest(inspection))
    assert json.dumps(again, sort_keys=True) == json.dumps(plan, sort_keys=True)


def _literal_package(directory, plan, *, corrupt=None):
    directory.mkdir()
    views, pack, offset = [], bytearray(), 0
    for operand in plan["resident_operands"]:
        if operand["view_id"] not in TP4_LITERAL_VIEWS:
            continue
        payload = os.urandom(operand["bytes"])
        views.append({"view_id": operand["view_id"], "dtype": operand["dtype"],
                      "shape": operand["shape"], "offset": offset, "length": len(payload),
                      "sha256": hashlib.sha256(payload).hexdigest()})
        pack += payload + bytes(-len(payload) % 4096)
        offset = len(pack)
    if corrupt is not None:
        pack[corrupt] ^= 1
    (directory / "resident.pack").write_bytes(bytes(pack))
    (directory / "index.json").write_text(json.dumps({"pack_relative_path": "resident.pack",
                                                      "views": views}))
    return views


def test_literal_views_are_inherited_verbatim(native, tmp_path):  # noqa: F811
    inspection, contract = native
    plan = compile_tp4_rank_plans(contract, model_id=inspection.model_id,
                                  revision=inspection.revision)[2]
    views = _literal_package(tmp_path / "ok", plan)
    literals, pins = inherit_literal_views(plan, tmp_path / "ok")
    assert sorted(literals) == sorted(TP4_LITERAL_VIEWS)
    assert pins["views"] == {v["view_id"]: v["sha256"] for v in views}
    _literal_package(tmp_path / "bad", plan, corrupt=5)
    with pytest.raises(ValueError):
        inherit_literal_views(plan, tmp_path / "bad")


def test_source_shard_verification_uses_manifest_pins(tmp_path):
    (tmp_path / "a.safetensors").write_bytes(b"abc")
    row = {"path": "a.safetensors", "bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
    assert verify_source_shards(tmp_path, [row]) == 3
    with pytest.raises(ValueError):
        verify_source_shards(tmp_path, [dict(row, sha256="0" * 64)])
    with pytest.raises(ValueError):
        verify_source_shards(tmp_path, [{"path": "a.safetensors", "bytes": 3}])


def test_tp4_engram_descriptors_name_the_official_tables(native):  # noqa: F811
    inspection, contract = native
    tables = _tp4_engram_descriptors(contract, inspection)
    assert sorted(tables) == [1, 14]
    assert tables[1]["model_id"] == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert (tables[1]["table"]["rows"], tables[14]["table"]["rows"]) == (384_006_168, 384_016_682)


def test_tp4_build_plan_rejects_a_manifest_size_mismatch(native):  # noqa: F811
    inspection, contract = native
    manifest = _manifest(inspection)
    first = make_tp4_plan(inspection, contract)["sources"]["resident_shards"][0]["path"]
    manifest[first] = dict(manifest[first], size=manifest[first]["size"] + 1)
    with pytest.raises((MirageError, ValueError)):
        make_tp4_plan(inspection, contract, manifest=manifest)
