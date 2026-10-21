"""TP4 Build plan (full_target_build/plan_build.py) on the 1017 inventory."""

from __future__ import annotations

import json

import pytest

from test_deepseek_v41_tp4_plan import native  # noqa: F401  (fixture)

from runtime.experiments.deepseek_v41.full_target_build.plan_build import TP4_KIND, make_tp4_plan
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
                item["resident_pack_bytes"]) == (1219, 3_571_973_376, 3_573_747_712)
        pool = item["expert_pool"]
        assert (pool["blocks"], pool["slot_bytes"], pool["pack_bytes"]) == (
            15_360, 5_050_368, 77_573_652_480)
        assert pool["data_bytes"] == 15_360 * (5_048_320 if rank < 2 else 4_352_000)
        assert bool(item["engram_tables"]) == (rank == 0)
    assert [t["layer_id"] for t in plan["ranks"][0]["engram_tables"]] == [1, 14]
    assert len({item["plan_sha256"] for item in plan["ranks"]}) == 4
    assert all("sha256" in row for row in plan["sources"]["resident_shards"])
    again = make_tp4_plan(inspection, contract, manifest=_manifest(inspection))
    assert json.dumps(again, sort_keys=True) == json.dumps(plan, sort_keys=True)


def test_tp4_build_plan_rejects_a_manifest_size_mismatch(native):  # noqa: F811
    inspection, contract = native
    manifest = _manifest(inspection)
    first = make_tp4_plan(inspection, contract)["sources"]["resident_shards"][0]["path"]
    manifest[first] = dict(manifest[first], size=manifest[first]["size"] + 1)
    with pytest.raises((MirageError, ValueError)):
        make_tp4_plan(inspection, contract, manifest=manifest)
