"""TP4 Build plan (full_target_build/plan_build.py) on the 1017 inventory."""

from __future__ import annotations

import hashlib
import json
import os

from pathlib import Path

import pytest

from test_deepseek_v41_tp4_plan import native  # noqa: F401  (fixture)

from runtime.experiments.deepseek_v41.full_target_build.build_package import (
    TP4_ENGRAM_SOURCE_SHA256,
    TP4_LITERAL_VIEWS,
    _tp4_engram_descriptors,
    load_tp4_literals,
    official_engram_tables,
    tp4_literal_pins,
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
        assert (pool["blocks"], pool["slot_bytes"], pool["pack_bytes"], pool["kernel_id"],
                pool["quantization_id"]) == (15_360, 5_050_368, 77_573_652_480,
                                             "deepseek_v41.fp4_routed_expert.colsplit4.v1",
                                             "fp4-e2m1-ue8m0-group32-v1")
        assert pool["data_bytes"] == 15_360 * (5_048_320 if rank < 2 else 4_352_000)
        assert bool(item["engram_tables"]) == (rank == 0)
    assert [t["layer_id"] for t in plan["ranks"][0]["engram_tables"]] == [1, 14]
    assert len({item["plan_sha256"] for item in plan["ranks"]}) == 4
    assert all("sha256" in row for row in plan["sources"]["resident_shards"])
    again = make_tp4_plan(inspection, contract, manifest=_manifest(inspection))
    assert json.dumps(again, sort_keys=True) == json.dumps(plan, sort_keys=True)


OFFICIAL = Path("/tmp/claude-1000/-workspace-github-vibe-agi-mirage/"
                "1ada8361-3b50-4624-a1d5-9695a3368302/scratchpad/official1017")


def _literal_dir(directory, *, corrupt=None):
    """A literals directory whose files match the pins only in size (fake bytes)."""
    directory.mkdir()
    files = {}
    for view_id, (name, size, sha) in tp4_literal_pins().items():
        payload = os.urandom(size)
        (directory / name).write_bytes(payload)
        files[view_id] = {"file": name, "bytes": size, "sha256": hashlib.sha256(payload).hexdigest()}
    (directory / "literals.json").write_text(json.dumps({"kind": "deepseek-v41-tp4-literals", "files": files}))
    return files


def test_literal_pins_come_from_the_repository_receipt():
    pins = tp4_literal_pins()
    assert sorted(pins) == sorted(TP4_LITERAL_VIEWS)
    assert pins["resident.engram.token_map"][1:] == (517_120, (
        "c60a86322ec1" + pins["resident.engram.token_map"][2][12:]))
    assert pins["resident.rope.compressed"][2].startswith("05106ae8")
    assert all(sha is not None and len(sha) == 64 for _, _, sha in pins.values())


def test_literal_loader_rejects_bytes_that_differ_from_the_pins(native, tmp_path):  # noqa: F811
    inspection, contract = native
    plan = compile_tp4_rank_plans(contract, model_id=inspection.model_id,
                                  revision=inspection.revision)[1]
    _literal_dir(tmp_path / "fake")
    with pytest.raises(ValueError):
        load_tp4_literals(tmp_path / "fake", plan)


@pytest.mark.skipif(not (OFFICIAL / "inference/engram.py").exists(),
                    reason="official 1017 inference/engram.py copy not present")
def test_official_engram_py_reproduces_the_pinned_hash_tables():
    import importlib.util
    pytest.importorskip("torch")
    pytest.importorskip("sympy")
    path = OFFICIAL / "inference/engram.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == TP4_ENGRAM_SOURCE_SHA256
    spec = importlib.util.spec_from_file_location("official_engram_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = json.loads((OFFICIAL / "inference/config.json").read_bytes())
    tables = official_engram_tables(module, cfg)
    pins = tp4_literal_pins()
    for view_id, payload in tables.items():
        name, size, sha = pins[view_id]
        assert (len(payload), hashlib.sha256(payload).hexdigest()) == (size, sha), view_id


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
