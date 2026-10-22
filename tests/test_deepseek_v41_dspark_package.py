"""The per-rank ``dspark`` drafter package (mirage.adapters.deepseek_v41_dspark_package).

Real inventory (pinned index fixture): resident views, byte totals and the Plan stub
without reading a payload. Synthetic checkpoint with a reduced drafter geometry but
the real expert shapes (the colsplit4 slot format is fixed): the whole package is
written for all four ranks and checked with the target's verifiers.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

import pytest

from test_deepseek_v41_tp4_experts import _write_safetensors

from mirage.adapters import deepseek_v41_dspark as d
from mirage.adapters import deepseek_v41_dspark_package as dp
from mirage.adapters import deepseek_v41_nvfp4_colsplit as colsplit
from mirage.adapters import deepseek_v41_tp4_experts as tx
from mirage.errors import MirageError
from mirage.model_package import verify_resident_package
from mirage.package import verify_execution_package

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "src/mirage/adapters/profiles/deepseek_v41_flash_1017_native_config.json"
FIXTURE = ROOT / "tests/fixtures/deepseek_v41_dspark/weight_map_mtp.json.gz"
LAYOUT = colsplit.COLSPLIT4_MXFP4
IDENTITY = {"model_id": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "revision": "1bae0e1088993b9b82de08f59de5be5a34e42170",
            "source_layout_sha256": "a" * 64, "source_manifest_sha256": "b" * 64,
            "config_sha256": "c" * 64}
TOKENIZER = "d" * 64
WORKSPACE = 91_392


def _sha(data) -> str:
    return hashlib.sha256(data).hexdigest()


def _real_inventory():
    weight_map = json.loads(gzip.decompress(FIXTURE.read_bytes()))["weight_map"]
    return d.inventory(json.loads(CONFIG.read_bytes()), weight_map)


# ---- the colsplit4 cut against the native header ----------------------------------------------

def test_layout_pins_equal_the_mxfp4_colsplit4_header():
    """The static_asserts of mxfp4_colsplit.hpp, which the Python mirror must reproduce."""
    full = [v.full_offset for v in LAYOUT.views] + [LAYOUT.full_block_bytes]
    assert full == [0, 5_898_240, 6_266_880, 12_165_120, 12_533_760, 18_432_000, 18_800_640]
    assert (LAYOUT.view_offset(5, 0), LAYOUT.view_offset(5, 2)) == (4_945_920, 4_270_080)
    assert [LAYOUT.useful_bytes(r) for r in range(4)] == [5_048_320, 5_048_320, 4_352_000, 4_352_000]
    assert LAYOUT.slot_bytes == 5_050_368 == 1233 * 4096 and LAYOUT.alignment == 4096
    assert (LAYOUT.kernel_id, LAYOUT.layout_id, LAYOUT.quantization_id) == (
        "deepseek_v41.fp4_routed_expert.colsplit4.v1", "mirage.mxfp4.sm121.colsplit4.v1",
        "fp4-e2m1-ue8m0-group32-v1")


def _header_cut(full_block: bytes, rank: int) -> bytes:
    """A literal transcription of mxfp4_colsplit4::cut (the C++ header), independent
    of the Python layout object."""
    hidden, intermediate, down_rows = 5120, 2304, 1280
    up_begin, up_rows = (0, 640, 1280, 1792), (640, 640, 512, 512)

    def view_k(view):
        return intermediate if view // 2 == 1 else hidden

    def row_bytes(view):
        return view_k(view) // 32 if view % 2 == 1 else view_k(view) // 2

    def full_rows(projection):
        return hidden if projection == 1 else intermediate

    def row_first(projection, r):
        return down_rows * r if projection == 1 else up_begin[r]

    def row_count(projection, r):
        return down_rows if projection == 1 else up_rows[r]

    def full_offset(view):
        return sum(full_rows(v // 2) * row_bytes(v) for v in range(view))

    def view_offset(view, r):
        return sum(row_count(v // 2, r) * row_bytes(v) for v in range(view))

    block = bytearray(5_050_368)
    for v in range(6):
        source = full_offset(v) + row_first(v // 2, rank) * row_bytes(v)
        destination, size = view_offset(v, rank), row_count(v // 2, rank) * row_bytes(v)
        block[destination:destination + size] = full_block[source:source + size]
    return bytes(block)


def test_one_cut_block_equals_the_reference_cut(tmp_path):
    full = b"".join(os.urandom(rows * row_bytes) for _, _, _, rows, row_bytes in tx.ROLES)
    assert len(full) == LAYOUT.full_block_bytes
    tensors, cursor = {}, 0
    for role, _, dtype, rows, row_bytes in tx.ROLES:
        tensors[f"mtp.1.ffn.experts.7.{role}"] = (dtype, (rows, row_bytes), full[cursor:cursor + rows * row_bytes])
        cursor += rows * row_bytes
    _write_safetensors(tmp_path / "s.safetensors", tensors)
    # Records of the one expert, straight from the header (the file holds a single
    # expert, so the inventory closure of tensor_records does not apply).
    from mirage.inspection import TensorRecord
    from mirage.model import ExpertKey
    with (tmp_path / "s.safetensors").open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(length))
    records = {}
    for name, entry in header.items():
        begin, end = entry["data_offsets"]
        records[name.rsplit(".", 2)[-2] + "." + name.rsplit(".", 1)[-1]] = TensorRecord(
            name, "s.safetensors", 8 + length + begin, end - begin, entry["dtype"],
            tuple(entry["shape"]), "dspark", ExpertKey(41, 7))
    reader = tx._ShardReader(tmp_path)
    try:
        payloads = {role: reader.read(record) for role, record in records.items()}
    finally:
        reader.close()
    cut = tx.cut_rank_blocks(payloads, records, range(4))
    for rank in range(4):
        assert cut[rank][0] == _header_cut(full, rank) == LAYOUT.block(full, rank)
        assert len(cut[rank][0]) == 5_050_368
        assert sum(view["length"] for view in cut[rank][1]) == LAYOUT.useful_bytes(rank)
        # W1/W3 tiles 5/5/4/4 and W2 rows [1280 r, +1280) are the drafter plan's shards.
        w1, w2 = cut[rank][1][0], cut[rank][1][2]
        assert (w1["shape"][0], w2["shape"][0]) == (d.tile_rows(2304, 4, rank)[1], 1280)
        assert w2["sources"][0]["offset"] == records["w2.weight"].offset + 1280 * rank * 1152


# ---- resident views on the real inventory ---------------------------------------------------

@pytest.mark.parametrize("rank", range(4))
def test_resident_views_follow_the_drafter_layout(rank):
    inv = _real_inventory()
    views = dp.resident_views(inv, rank)
    by = {v.view_id: v for v in views}
    expected = d.rank_bytes(inv)[rank]
    totals: dict[str, int] = {}
    for view in views:
        totals[view.component] = totals.get(view.component, 0) + view.bytes
    assert totals == {k: v for k, v in expected["by_component"].items() if k != "routed_expert"}
    assert sum(totals.values()) + 384 * LAYOUT.useful_bytes(rank) == expected["bytes"]
    head = 32320 * 5120 * 2   # M12: the drafter's own BF16 head quarter, the pack's last view
    assert expected["bytes"] == (2_199_094_920 if rank < 2 else 1_931_708_040) + head
    assert len(views) == 2401 - 3 * 128 * 6 - 3 + 1        # every non-expert tensor but bias_vl, + the head
    assert [v.name for v in views] == [t.name for t in inv.tensors
                                       if t.component != "routed_expert" and t.used] + ["head.weight"]
    last = views[-1]
    assert (last.view_id, last.transform, last.dtype, last.shape, last.stage, last.component) == (
        f"resident.head.weight.rank{rank}", f"tp4-rank{rank}-rows", "bf16", (32320, 5120), None, "target_head")
    assert last.bytes == head and head % 4096 == 0          # no padding: the pre-M12 pack is its prefix
    assert by[f"resident.mtp.0.attn.wq_b.weight.rank{rank}"].shape == (8192, 1280)
    assert by[f"resident.mtp.0.attn.wq_b.weight.rank{rank}"].transform == f"tp4-rank{rank}-rows"
    assert by[f"resident.mtp.2.attn.wo_b.weight.rank{rank}"].transform == f"tp4-rank{rank}-columns"
    assert by[f"resident.mtp.2.attn.wo_b.weight.rank{rank}"].shape == (5120, 2048)
    assert by[f"resident.mtp.2.attn.wo_b.scale.rank{rank}"].shape == (160, 64)
    assert by[f"resident.mtp.1.attn.wo_a.weight.rank{rank}"].dtype == "fp8_e4m3"   # kept FP8
    assert by["resident.mtp.0.attn.wq_a.weight"].transform == "identity"
    assert by[f"resident.mtp.0.main_proj.weight.rank{rank}"].shape == (1280, 15360)
    assert by[f"resident.mtp.2.markov_head.head.weight.rank{rank}"].shape == (32320, 256)
    assert by["resident.mtp.2.markov_head.embed.weight"].shape == (129280, 256)
    assert by[f"resident.mtp.0.ffn.shared_experts.w1.weight.rank{rank}"].shape == (576, 5120)
    assert by[f"resident.mtp.0.ffn.shared_experts.w2.weight.rank{rank}"].shape == (1280, 2304)
    assert by["resident.mtp.0.hc_attn_fn"].dtype == "fp32" and by["resident.mtp.0.hc_attn_fn"].element_bytes == 4
    assert by["resident.mtp.2.confidence_head.proj.weight"].operand() == {
        "view_id": "resident.mtp.2.confidence_head.proj.weight", "dtype": "bf16", "element_bytes": 2,
        "shape": [1, 5376], "element_strides": [5376, 1], "bytes": 10752}
    assert "resident.mtp.0.ffn.gate.bias_vl" not in by
    assert {v.dtype for v in views} == {"bf16", "fp32", "fp8_e4m3", "uint8"}


def test_expert_grid_is_stage_major_over_layer_ids_40_to_42():
    """384 keys in pack order (40, 0..127), (41, ...), (42, ...): records from the real
    inventory with fabricated shard offsets, no files."""
    from mirage.inspection import TensorRecord
    from mirage.model import ExpertKey
    inv = _real_inventory()
    records, cursor = {}, 0
    for tensor in inv.owned:
        expert = (ExpertKey(dp.layer_id(inv.geometry, tensor.stage), tensor.expert_id)
                  if tensor.component == "routed_expert" else None)
        records[tensor.name] = TensorRecord(tensor.name, inv.shards[tensor.name], cursor, tensor.bytes,
                                            tensor.dtype, tensor.shape, "dspark", expert)
        cursor += tensor.bytes
    grid = dp.expert_grid(inv, records)
    assert list(grid) == [(layer, e) for layer in (40, 41, 42) for e in range(128)]
    assert set(grid[(41, 7)]) == {"w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight", "w3.scale"}
    assert grid[(41, 7)]["w2.scale"].name == "mtp.1.ffn.experts.7.w2.scale"
    assert dp.select_records(records.values(), inv) == records
    short = {k: v for k, v in records.items() if k != "mtp.2.ffn.experts.127.w3.scale"}
    with pytest.raises(KeyError):
        dp.expert_grid(inv, short)


def test_plan_stub_and_expert_pool_on_the_real_inventory():
    inv = _real_inventory()
    stub = dp.plan_stub(inv, 2, identity=IDENTITY, tokenizer_sha256=TOKENIZER)
    assert stub["layer_ids"] == [40, 41, 42] and [dp.layer_id(inv.geometry, s) for s in range(3)] == [40, 41, 42]
    assert stub["identity"]["graph_variant"] == "deepseek-v41-flash-1017-dspark-draft-tp4-rank2"
    assert set(stub["identity"]) == {"model_id", "revision", "source_layout_sha256", "graph_sha256",
                                     "graph_variant", "target_sm", "kernel_plugin_abi",
                                     "checkpoint_storage_dtype", "compute_dtype", "accumulation_dtype",
                                     "router_scoring_dtype", "tokenizer_sha256"}
    assert stub["resident_operands"] == [v.operand() for v in dp.resident_views(inv, 2)]
    pool = stub["expert_pool"]
    assert (pool["blocks"], pool["slot_bytes"], pool["useful_bytes"], pool["pack_bytes"]) == (
        384, 5_050_368, 4_352_000, 384 * 5_050_368)
    assert pool["layer_ids"] == [40, 41, 42] and pool["kernel_id"] == LAYOUT.kernel_id
    assert stub["shared_target_views"] == ["resident.embed.weight.rank2"]   # M12: the head is a pack view
    assert stub["resident_operands"][-1] == {"view_id": "resident.head.weight.rank2", "dtype": "bf16",
                                             "element_bytes": 2, "shape": [32320, 5120],
                                             "element_strides": [5120, 1], "bytes": 330_956_800}
    assert stub["resident"]["transforms"] == ["identity", "tp4-rank2-columns", "tp4-rank2-rows"]
    # The stub is a function of its inputs only (deterministic plan_sha256).
    assert dp.plan_stub(inv, 2, identity=IDENTITY, tokenizer_sha256=TOKENIZER) == stub


# ---- the whole package on a synthetic checkpoint ---------------------------------------------

def _tiny_config() -> dict:
    """A drafter geometry small enough to cut on CPU; the routed experts keep the real
    [2304, 5120] shapes because the colsplit4 slot format is fixed."""
    return {"text_config": {
        "num_hidden_layers": 2, "num_nextn_predict_layers": 1, "dspark_target_layer_ids": [1],
        "compress_ratios": [0, 0, 0], "n_shared_experts": 1, "dspark_noise_token_id": 1000,
        "hidden_size": 5120, "moe_intermediate_size": 2304, "num_attention_heads": 4,
        "head_dim": 512, "qk_rope_head_dim": 64, "q_lora_rank": 128, "o_lora_rank": 64,
        "o_groups": 4, "vocab_size": 1024, "dspark_n_routed_experts": 4,
        "dspark_num_experts_per_tok": 3, "dspark_markov_rank": 8, "dspark_block_size": 5,
        "sliding_window": 8, "hc_mult": 4}}


def _pattern(size: int, seed: int) -> bytes:
    return (hashlib.sha256(seed.to_bytes(4, "little")).digest() * (size // 32 + 1))[:size]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("official")
    config = _tiny_config()
    geo = d.geometry(config)
    specs = d.tensor_specs(geo)
    shards = {"model-00044-of-00048.safetensors": {}, "model-00045-of-00048.safetensors": {}}
    weight_map, payloads = {}, {}
    for index, spec in enumerate(specs):
        shard = sorted(shards)[index % 2]
        data = os.urandom(spec.bytes) if spec.component == "routed_expert" else _pattern(spec.bytes, index)
        shards[shard][spec.name] = (spec.dtype, spec.shape, data)
        weight_map[spec.name] = shard
        payloads[spec.name] = data
    for name in d.SHARED_TARGET_TENSORS:
        weight_map[name] = "model-00001-of-00048.safetensors"
    # M12: the drafter cuts its own head quarter out of the target shard (the embedding is not read).
    head = next(t for t in d.shared_specs(geo) if t.name == "head.weight")
    payloads[head.name] = _pattern(head.bytes, 7_777)
    shards["model-00001-of-00048.safetensors"] = {head.name: (head.dtype, head.shape, payloads[head.name])}
    manifest = {}
    for shard, tensors in shards.items():
        _write_safetensors(root / shard, tensors)
        raw = (root / shard).read_bytes()
        manifest[shard] = {"oid": "0" * 40, "sha256": _sha(raw), "size": len(raw)}
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    inv = d.load_inventory(root, with_headers=False)
    receipt = tx.verify_official_shards(root, manifest, sorted(shards), model_id=IDENTITY["model_id"],
                                        revision=IDENTITY["revision"], workers=2)
    return root, inv, payloads, receipt


def test_tensor_records_read_only_headers_and_check_the_inventory(checkpoint):
    root, inv, payloads, _ = checkpoint
    records = dp.tensor_records(root, inv)
    assert set(records) == {t.name for t in inv.owned} == {t.name for t in inv.tensors} | {"head.weight"}
    for tensor in inv.owned:
        record = records[tensor.name]
        assert (record.dtype, record.shape, record.storage_bytes, record.shard) == (
            tensor.dtype, tensor.shape, tensor.bytes, inv.shards[tensor.name])
        with (root / record.shard).open("rb") as stream:
            stream.seek(record.offset)
            head = min(16, record.storage_bytes)
            assert stream.read(head) == payloads[tensor.name][:head]
    routed = records["mtp.0.ffn.experts.3.w2.scale"]
    assert (routed.expert.layer_id, routed.expert.expert_id) == (2, 3)   # target_layers + stage
    assert dp.select_records(records.values(), inv) == records
    broken = dict(records)
    broken["mtp.0.attn.wkv.weight"] = records["mtp.0.attn.wkv.scale"]
    with pytest.raises(MirageError, match="source record"):
        dp.select_records([broken[n] for n in broken if n != "mtp.0.attn.wkv.weight"], inv)


@pytest.fixture(scope="module")
def packages(checkpoint, tmp_path_factory):
    root, inv, _, receipt = checkpoint
    records = dp.tensor_records(root, inv)
    out = tmp_path_factory.mktemp("stage")
    results = {}
    for rank in range(4):
        results[rank] = dp.build_dspark_package(
            root, out / f"rank{rank}" / "model" / "dspark", rank, inv=inv, records=records,
            identity=IDENTITY, shard_receipt=receipt, workspace_bytes=WORKSPACE,
            tokenizer_sha256=TOKENIZER, workers=2, direct_io=False)
    return out, records, results


@pytest.mark.parametrize("rank", range(4))
def test_package_layout_and_verifiers(checkpoint, packages, rank):
    root, inv, payloads, _ = checkpoint
    out, records, results = packages
    package = out / f"rank{rank}" / "model" / "dspark"
    assert sorted(p.name for p in package.iterdir()) == ["byte-audit.json", "experts", "plan-stub.json",
                                                         "resident"]
    assert sorted(p.name for p in (package / "experts").iterdir()) == [f"rank{rank}"]
    expert_dir = package / "experts" / f"rank{rank}"
    assert sorted(p.name for p in expert_dir.iterdir()) == ["experts.pack", "index.json"]
    assert sorted(p.name for p in (package / "resident").iterdir()) == ["index.json", "resident.pack"]
    verify_execution_package(expert_dir)
    verification = verify_resident_package(package / "resident")
    stub = json.loads((package / "plan-stub.json").read_bytes())
    resident = json.loads((package / "resident/index.json").read_bytes())
    experts = json.loads((expert_dir / "index.json").read_bytes())
    audit = json.loads((package / "byte-audit.json").read_bytes())
    # Resident: the target's format, bound to the stub, views = the stub's operands in order.
    assert resident["package_kind"] == "mirage-resident-execution-package"
    assert resident["plan_sha256"] == _sha((package / "plan-stub.json").read_bytes())
    assert resident["identity"] == stub["identity"] and resident["compiler_id"] == dp.RESIDENT_COMPILER_ID
    assert [{k: v[k] for k in ("view_id", "dtype", "element_bytes", "shape", "element_strides")}
            for v in resident["views"]] == [{k: o[k] for k in o if k != "bytes"} for o in stub["resident_operands"]]
    assert all(v["offset"] % 4096 == 0 and v["alignment"] == 4096 for v in resident["views"])
    assert verification.verified_views == len(resident["views"]) == len(dp.resident_views(inv, rank))
    pack = (package / "resident/resident.pack").read_bytes()
    for view, spec in zip(resident["views"], dp.resident_views(inv, rank)):
        source = payloads[spec.name]
        assert view["sources"] == [{"name": spec.name, "shard": records[spec.name].shard,
                                    "offset": records[spec.name].offset, "length": len(source),
                                    "sha256": _sha(source)}]
        expected = dp.cut_resident_view(spec, source, rank)
        assert pack[view["offset"]:view["offset"] + view["length"]] == expected
        assert view["sha256"] == _sha(expected)
    # Experts: the target's colsplit4 package, keys (layer id, expert), blocks = the cut.
    assert (experts["kernel_id"], experts["owner"], experts["arena_slot_bytes"],
            experts["workspace"]["bytes_per_token"], experts["quantization_id"]) == (
        LAYOUT.kernel_id, f"rank{rank}", 5_050_368, WORKSPACE, "fp4-e2m1-ue8m0-group32-v1")
    assert [(b["layer_id"], b["expert_id"]) for b in experts["blocks"]] == [(2, e) for e in range(4)]
    epack = (expert_dir / "experts.pack").read_bytes()
    for position, block in enumerate(experts["blocks"]):
        full = b"".join(payloads[f"mtp.0.ffn.experts.{block['expert_id']}.{role}"] for role, *_ in tx.ROLES)
        assert epack[position * 5_050_368:(position + 1) * 5_050_368] == LAYOUT.block(full, rank)
    # Audit: the inventory's per-rank bytes, exactly.
    expected = d.rank_bytes(inv)[rank]
    assert audit["bytes"] == expected["bytes"] and audit["by_component"] == expected["by_component"]
    assert audit["expert_data_bytes"] == 4 * LAYOUT.useful_bytes(rank) and audit["matches_inventory"]
    assert results[rank]["bytes"] == expected["bytes"] and results[rank]["layer_ids"] == [2]


def test_rebuild_is_idempotent_and_tampering_fails_closed(checkpoint, packages):
    root, inv, _, receipt = checkpoint
    out, records, results = packages
    package = out / "rank1" / "model" / "dspark"
    again = dp.build_dspark_package(root, package, 1, inv=inv, records=records, identity=IDENTITY,
                                    shard_receipt=receipt, workspace_bytes=WORKSPACE,
                                    tokenizer_sha256=TOKENIZER, workers=2, direct_io=False)
    assert again == results[1]
    # Another identity against a finished stub/resident is refused.
    with pytest.raises(MirageError, match="different plan stub"):
        dp.build_dspark_package(root, package, 1, inv=inv, records=records,
                                identity=dict(IDENTITY, revision="other"), shard_receipt=receipt,
                                workspace_bytes=WORKSPACE, tokenizer_sha256=TOKENIZER, direct_io=False)
    # A changed shard identity fails the receipt check before anything is read.
    changed = json.loads(json.dumps(receipt))
    changed["files"][sorted(changed["files"])[0]]["identity"]["mtime_ns"] += 1
    with pytest.raises(MirageError, match="changed since"):
        dp.build_dspark_package(root, out / "fresh", 0, inv=inv, records=records, identity=IDENTITY,
                                shard_receipt=changed, workspace_bytes=WORKSPACE,
                                tokenizer_sha256=TOKENIZER, direct_io=False)
    # A damaged resident pack is caught by the target's verifier on the next run.
    pack = package / "resident/resident.pack"
    raw = bytearray(pack.read_bytes())
    raw[0] ^= 0xFF
    pack.write_bytes(raw)
    with pytest.raises(MirageError):
        dp.build_dspark_package(root, package, 1, inv=inv, records=records, identity=IDENTITY,
                                shard_receipt=receipt, workspace_bytes=WORKSPACE,
                                tokenizer_sha256=TOKENIZER, direct_io=False)
    raw[0] ^= 0xFF
    pack.write_bytes(raw)


def test_cli_phase_tp4_dspark_builds_the_stage_package(checkpoint, tmp_path, monkeypatch, capsys):
    """build_package.py --phase tp4-dspark: argument wiring, the control.json guard and
    the package under <stage>/model/dspark (the header scan is stubbed: the real one
    admits only the official checkpoint)."""
    import sys
    from types import SimpleNamespace
    from runtime.experiments.deepseek_v41.full_target_build import build_package, plan_build
    root, inv, _, receipt = checkpoint
    records = dp.tensor_records(root, inv)
    inspection = SimpleNamespace(model_id=IDENTITY["model_id"], revision=IDENTITY["revision"],
                                 layout_sha256="a" * 64, tensor_records=tuple(records.values()))
    monkeypatch.setattr(plan_build, "load_tp4_source",
                        lambda source: (inspection, SimpleNamespace(config_canonical_sha256="c" * 64)))
    manifest, receipt_path = tmp_path / "manifest.json", tmp_path / "shards.json"
    manifest.write_text("{}")
    receipt_path.write_text(json.dumps(receipt))
    stage = tmp_path / "rank3"
    stage.mkdir()
    control = {"schema_version": 1, "kind": "deepseek-v41-tp4-rank-build-control", "tp_rank": 1,
               "model_id": IDENTITY["model_id"], "revision": IDENTITY["revision"],
               "source_layout_sha256": "a" * 64}
    (stage / "control.json").write_text(json.dumps(control))
    argv = ["build_package", "--phase", "tp4-dspark", "--rank", "3", "--source", str(root),
            "--output", str(stage), "--shard-receipt", str(receipt_path), "--manifest", str(manifest),
            "--workers", "2", "--buffered-io"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="another TP4 rank"):
        build_package.main()
    (stage / "control.json").write_text(json.dumps(dict(control, tp_rank=3)))
    build_package.main()
    out = json.loads(capsys.readouterr().out)
    assert out["phase"] == "tp4-dspark" and out["tp_rank"] == 3 and out["layer_ids"] == [2]
    assert out["bytes"] == d.rank_bytes(inv)[3]["bytes"]
    package = stage / "model" / "dspark"
    verify_resident_package(package / "resident")
    verify_execution_package(package / "experts" / "rank3")
    experts = json.loads((package / "experts/rank3/index.json").read_bytes())
    assert (experts["source_manifest_sha256"], experts["workspace"]["bytes_per_token"]) == (
        _sha(b"{}"), 91_392)
    stub = json.loads((package / "plan-stub.json").read_bytes())
    assert stub["identity"]["tokenizer_sha256"] == build_package.TP4_TOKENIZER_SHA256
    without_manifest = argv[:argv.index("--manifest")] + argv[argv.index("--manifest") + 2:]
    monkeypatch.setattr(sys, "argv", without_manifest)
    with pytest.raises(ValueError, match="required"):
        build_package.main()


def test_byte_audit_rejects_a_short_package(checkpoint, packages):
    _, inv, _, _ = checkpoint
    out, _, _ = packages
    package = out / "rank3" / "model" / "dspark"
    resident = json.loads((package / "resident/index.json").read_bytes())
    experts = json.loads((package / "experts/rank3/index.json").read_bytes())
    assert dp.byte_audit(inv, 3, resident, experts)["matches_inventory"]
    short = dict(resident, views=resident["views"][1:])
    with pytest.raises(MirageError, match="bytes differ"):
        dp.byte_audit(inv, 3, short, experts)
    with pytest.raises(MirageError, match="expert index differs"):
        dp.byte_audit(inv, 3, resident, dict(experts, blocks=experts["blocks"][1:]))
