"""Freeze the two rank-local Package builds (D1: SPMD TP2/EP2) before building.

The frozen plan names, per rank, the rank-local Model Plan (by SHA-256), its
Resident closure and byte audit against the official TP2 rank shard, its owner
Expert pool (an EXISTING pack: never rebuilt) and its Engram role (P1: both
tables bound on rank 0).  It is read-only and deterministic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from mirage.adapters.deepseek_v41 import inspect_deepseek_v41
from mirage.adapters.deepseek_v41_plan import (
    DEEPSEEK_V41_POSITION_CAPACITIES,
    compile_deepseek_v41_rank_plan,
)
from mirage.adapters.deepseek_v41_rank_audit import audit_rank_resident
from mirage.model_package import validate_model_plan
from mirage.ownership import plan_expert_ownership
from mirage.resident_build import _write_json_atomic
from runtime.experiments.deepseek_v41.layer0_ffn.build_package import (
    MODEL,
    REVISION,
    TOKENIZER_SHA,
    encoded,
    load_inspection,
)

OWNERS = ("head", "worker")
EXPERT_BLOCK_BYTES = 18_800_640


def _require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError(reason)


def _snapshot_files(value: dict) -> dict[str, dict[str, object]]:
    _require(value.get("model_id") == MODEL and value.get("revision") == REVISION,
             "snapshot identity differs")
    result = {}
    for item in value.get("files", []):
        path = item.get("path")
        if not isinstance(path, str) or not path.endswith(".safetensors"):
            continue
        _require(path not in result and isinstance(item.get("size"), int) and
                 item["size"] > 0 and isinstance(item.get("lfs_sha256"), str) and
                 len(item["lfs_sha256"]) == 64, "snapshot shard descriptor differs")
        result[path] = item
    _require(len(result) == 48, "snapshot must contain exactly 48 model shards")
    return result


def load_contract(evidence: Path):
    evidence = evidence.resolve()
    inspection = load_inspection(evidence)
    config = json.loads((evidence / "bounded-inputs/reference/config.json").read_bytes())
    return inspection, inspect_deepseek_v41(config, inspection)


def compile_rank_plans(contract, max_positions: int) -> tuple[dict[str, object], ...]:
    return tuple(compile_deepseek_v41_rank_plan(
        contract, tp_rank=rank, model_id=MODEL, revision=REVISION,
        tokenizer_sha256=TOKENIZER_SHA, max_positions=max_positions)
        for rank in range(len(OWNERS)))


def make_plan(evidence: Path, *, max_positions: int = 131_072) -> dict[str, object]:
    """Return the deterministic, read-only rank-local Build plan."""
    _require(max_positions in DEEPSEEK_V41_POSITION_CAPACITIES,
             "positions must be 65,536, 131,072 or 1,048,576")
    evidence = evidence.resolve()
    inspection, contract = load_contract(evidence)
    ownership = plan_expert_ownership(inspection, OWNERS)
    owner_by_expert = {(item.expert.layer_id, item.expert.expert_id): item.owner
                       for item in ownership.assignments}
    snapshot = json.loads((evidence / "snapshot.json").read_bytes())
    files = _snapshot_files(snapshot)
    _require(set(files) == set(inspection.shard_file_bytes),
             "snapshot and inspection shard sets differ")
    for path, item in files.items():
        _require(item["size"] == inspection.shard_file_bytes[path],
                 "snapshot and inspection shard sizes differ: " + path)

    by_shard: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    engram: dict[int, set[str]] = defaultdict(set)
    for source in contract.source_tensors:
        shard = source.tensor.shard
        if source.scope != "text":
            key = "skipped_" + source.scope
        elif source.role.startswith("expert."):
            key = "expert_" + owner_by_expert[(source.layer_id, source.expert_id)]
        elif source.role in {"engram.embed.weight", "engram.embed.scale"}:
            key = "engram_table"
            engram[source.layer_id].add(shard)
        elif source.role == "router.bias_vl":
            key = "skipped_text_bias_vl"
        else:
            key = "resident_source"
        by_shard[shard][key] += source.tensor.storage_bytes
    _require(set(engram) == set(contract.engram_layer_ids) and
             all(len(shards) == 1 for shards in engram.values()),
             "each Engram table must live in exactly one shard")
    resident_shards = sorted(path for path, roles in by_shard.items()
                             if roles.get("resident_source"))
    engram_shards = {layer: next(iter(shards)) for layer, shards in sorted(engram.items())}

    headers = [(item.name, item.dtype, item.shape) for item in inspection.tensor_records]
    ranks = []
    for rank, plan in enumerate(compile_rank_plans(contract, max_positions)):
        validation = validate_model_plan(plan)
        audit = audit_rank_resident(headers, plan["resident_operands"], tp_rank=rank,
                                    compress_ratios=contract.compress_ratios)
        _require(audit["package_resident_bytes"] == validation.resident_operand_bytes,
                 "rank byte audit and Plan disagree")
        owner = OWNERS[rank]
        owned = [domain for domain in plan["routed_domains"]]
        start, count = owned[0]["owned_expert_start"], owned[0]["owned_expert_count"]
        blocks = [item for item in ownership.assignments if item.owner == owner]
        _require(all((domain["owned_expert_start"], domain["owned_expert_count"]) ==
                     (start, count) for domain in owned) and
                 all(start <= item.expert.expert_id < start + count for item in blocks) and
                 len(blocks) == count * contract.num_hidden_layers,
                 "rank Plan ownership differs from the frozen Expert ownership")
        ranks.append({
            "tp_rank": rank,
            "host": owner,
            "graph_variant": plan["identity"]["graph_variant"],
            "plan_sha256": hashlib.sha256(encoded(plan)).hexdigest(),
            "resident_views": validation.resident_operand_count,
            "resident_bytes_before_alignment": validation.resident_operand_bytes,
            "session_state_bytes": validation.session_state_bytes,
            "logical_buffer_bytes": validation.logical_buffer_bytes,
            "maximum_workspace_bytes": validation.maximum_workspace_bytes,
            "byte_audit": audit,
            "expert_pool": {
                "owner": owner, "owned_expert_start": start, "owned_expert_count": count,
                "blocks": len(blocks), "pack_bytes": len(blocks) * EXPERT_BLOCK_BYTES,
                "payload": "existing owner pack, bind-mounted; never rebuilt or copied",
            },
            "engram_tables": ([{
                "layer_id": layer, "shard": shard,
                "bytes": files[shard]["size"], "sha256": files[shard]["lfs_sha256"],
            } for layer, shard in engram_shards.items()] if rank == 0 else []),
        })

    return {
        "schema_version": 1,
        "kind": "deepseek-v41-rank-package-build-plan",
        "identity": {
            "model_id": MODEL,
            "revision": REVISION,
            "source_layout_sha256": inspection.layout_sha256,
            "snapshot_manifest_sha256": snapshot["manifest_sha256"],
            "config_canonical_sha256": contract.config_canonical_sha256,
        },
        "target": {"sm": "sm_121", "tp_world_size": 2,
                   "execution_topology": "spmd-tp2-ep2-v1",
                   "max_positions": max_positions, "token_capacity": 1},
        "topology": {"layers": contract.num_hidden_layers,
                     "experts_per_layer": contract.expert.num_experts,
                     "top_k": contract.expert.top_k,
                     "engram_layers": list(contract.engram_layer_ids)},
        "ownership": ownership.to_dict(),
        "ranks": ranks,
        "sources": {
            "resident_shards": [{"path": path, "bytes": files[path]["size"],
                                 "sha256": files[path]["lfs_sha256"],
                                 "resident_source_bytes": by_shard[path]["resident_source"]}
                                for path in resident_shards],
            "resident_source_bytes": sum(by_shard[path]["resident_source"]
                                         for path in resident_shards),
        },
        "strategy": {
            "resident": "rebuild each rank's official TP2 shard from verified source shards",
            "experts": "bind-mount the existing owner pack over a 0-byte placeholder; "
                       "binding inherits the verified identity of the same inode",
            "engram": "rank 0 binds both existing table shards the same way; rank 1 has none",
            "rope": "one CUDA-built 1,048,576-row literal; smaller Plans use its prefix",
        },
    }


# ---- TP4: four ranks of the official 1017 checkpoint (docs/plans/deepseek-v41-tp4-dspark.md) ----

TP4_KIND = "deepseek-v41-tp4-rank-package-build-plan"
TP4_POSITIONS = 1_048_576
TP4_TOKENIZER_SHA = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"


def compile_tp4_rank_plans(contract, *, model_id: str, revision: str) -> tuple[dict, ...]:
    return tuple(compile_deepseek_v41_rank_plan(
        contract, tp_rank=rank, model_id=model_id, revision=revision,
        tokenizer_sha256=TP4_TOKENIZER_SHA, max_positions=TP4_POSITIONS,
        attention_profile="flash_1017_v1", tp_world=4) for rank in range(4))


def load_tp4_source(source: Path):
    """Header-only scan of the verified official 1017 copy (no payload reads)."""
    from mirage.adapters.deepseek_v41_composition_profile import (
        NATIVE_MODEL_ID, NATIVE_REVISION, validate_native_profile)
    from mirage.adapters.deepseek_v41_source_metadata import scan_source_metadata
    inspection, _audit, config = scan_source_metadata(
        Path(source), model_id=NATIVE_MODEL_ID, revision=NATIVE_REVISION, native=True)
    validate_native_profile(config)
    return inspection, inspect_deepseek_v41(config, inspection)


def make_tp4_plan(inspection, contract, *, manifest: dict | None = None) -> dict[str, object]:
    """The deterministic, read-only TP4 Build plan of the four rank Packages.

    ``manifest`` is the official copy's ``official-1017-manifest.json``
    ({path: {oid, sha256, size}}); when given, every resident and Engram shard
    must appear in it with the inventory's size.
    """
    from mirage.adapters import deepseek_v41_nvfp4_colsplit as colsplit
    from mirage.adapters.deepseek_v41_composition_profile import NATIVE_MODEL_ID, NATIVE_REVISION
    from mirage.adapters.deepseek_v41_tp4_audit import audit_tp4_rank_resident
    from mirage.adapters.deepseek_v41_tp_profile import TP4_HOSTS
    _require(inspection.model_id == NATIVE_MODEL_ID and inspection.revision == NATIVE_REVISION,
             "TP4 requires the official 1017 checkpoint")
    c4 = colsplit.COLSPLIT4
    by_shard: dict[str, int] = defaultdict(int)
    engram: dict[int, dict[str, object]] = {}
    for source in contract.source_tensors:
        if source.scope != "text" or source.role.startswith("expert.") or \
                source.role == "router.bias_vl":
            continue
        if source.role in {"engram.embed.weight", "engram.embed.scale"}:
            item = engram.setdefault(source.layer_id, {"layer_id": source.layer_id,
                                                       "shard": source.tensor.shard, "bytes": 0})
            _require(item["shard"] == source.tensor.shard, "an Engram table spans shards")
            item["bytes"] += source.tensor.storage_bytes
            continue
        by_shard[source.tensor.shard] += source.tensor.storage_bytes
    shard_bytes = inspection.shard_file_bytes

    def shard_row(path: str) -> dict[str, object]:
        row = {"path": path, "bytes": shard_bytes[path]}
        if manifest is not None:
            entry = manifest.get(path)
            _require(isinstance(entry, dict) and entry.get("size") == shard_bytes[path] and
                     isinstance(entry.get("sha256"), str), f"manifest lacks shard {path}")
            row["sha256"] = entry["sha256"]
        return row

    headers = [(item.name, item.dtype, item.shape) for item in inspection.tensor_records]
    ranks = []
    for rank, plan in enumerate(compile_tp4_rank_plans(contract, model_id=inspection.model_id,
                                                       revision=inspection.revision)):
        validation = validate_model_plan(plan)
        audit = audit_tp4_rank_resident(headers, plan["resident_operands"], tp_rank=rank,
                                        compress_ratios=contract.compress_ratios)
        _require(audit["package_resident_bytes"] == validation.resident_operand_bytes,
                 "TP4 rank byte audit and Plan disagree")
        resident_pack = sum((v["bytes"] + 4095) // 4096 * 4096 for v in plan["resident_operands"])
        ranks.append({
            "tp_rank": rank, "host": TP4_HOSTS[rank],
            "graph_variant": plan["identity"]["graph_variant"],
            "graph_sha256": plan["identity"]["graph_sha256"],
            "plan_sha256": hashlib.sha256(encoded(plan)).hexdigest(),
            "resident_views": validation.resident_operand_count,
            "resident_bytes_before_alignment": validation.resident_operand_bytes,
            "resident_pack_bytes": resident_pack,
            "session_state_bytes": validation.session_state_bytes,
            "logical_buffer_bytes": validation.logical_buffer_bytes,
            "maximum_workspace_bytes": validation.maximum_workspace_bytes,
            "byte_audit": audit,
            "expert_pool": {
                "owner": f"rank{rank}", "kernel_id": c4.kernel_id, "layout_id": c4.layout_id,
                "quantization_id": c4.quantization_id,
                "layout_sha256": colsplit.colsplit4_kernel_layout()["layout_sha256"],
                "w1_w3_rows": list(c4.rows("w1", rank)), "w2_rows": list(c4.rows("w2", rank)),
                "blocks": 40 * c4.experts, "slot_bytes": c4.slot_bytes,
                "useful_bytes_per_block": c4.useful_bytes(rank),
                "pack_bytes": 40 * c4.experts * c4.slot_bytes,
                "data_bytes": 40 * c4.experts * c4.useful_bytes(rank),
                "source": f"piece copies of full EP2 blocks of {c4.full_kernel_id} "
                          f"({c4.full_block_bytes} B, both owner packs); no such 1017 blocks "
                          "exist yet (the official 1017 packs are MXFP4)",
                # Not admitted by tp4-assemble until the integrator selects it:
                # the same row ranges cut from the official MXFP4 EP2 packs.
                "mxfp4_proposal": {
                    "kernel_id": colsplit.COLSPLIT4_MXFP4.kernel_id,
                    "layout_id": colsplit.COLSPLIT4_MXFP4.layout_id,
                    "layout_sha256": colsplit.colsplit4_mxfp4_kernel_layout()["layout_sha256"],
                    "slot_bytes": colsplit.COLSPLIT4_MXFP4.slot_bytes,
                    "pack_bytes": 40 * c4.experts * colsplit.COLSPLIT4_MXFP4.slot_bytes,
                    "data_bytes": 40 * c4.experts * colsplit.COLSPLIT4_MXFP4.useful_bytes(rank),
                    "source": "official 1017 EP2 packs (deepseek_v41.fp4_routed_expert.v1, "
                              "18,800,640 B blocks)"},
            },
            "engram_tables": ([shard_row(item["shard"]) | {"layer_id": layer,
                                                           "table_bytes": item["bytes"]}
                               for layer, item in sorted(engram.items())] if rank == 0 else []),
        })
    return {
        "schema_version": 1, "kind": TP4_KIND,
        "identity": {"model_id": inspection.model_id, "revision": inspection.revision,
                     "source_layout_sha256": inspection.layout_sha256,
                     "config_canonical_sha256": contract.config_canonical_sha256},
        "target": {"sm": "sm_121", "tp_world_size": 4, "execution_topology": "spmd-tp4-colsplit4-v1",
                   "max_positions": TP4_POSITIONS, "token_capacity": 1,
                   "hosts": list(TP4_HOSTS)},
        "ranks": ranks,
        "sources": {"resident_shards": [shard_row(path) for path in sorted(by_shard)],
                    "resident_source_bytes": sum(by_shard.values())},
        "strategy": {
            "resident": "each rank's official world-4 shard (+ S5 index32 and the exact shared "
                        "column split) from the verified official source shards",
            "experts": "colsplit4 packs cut from both full EP2 1017 packs in one verified pass",
            "engram": "rank 0 binds both existing table shards; ranks 1-3 have none",
            "literals": "inherited verbatim from an accepted 1017 resident package",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-positions", type=int, default=131_072,
                        choices=DEEPSEEK_V41_POSITION_CAPACITIES)
    parser.add_argument("--tp-world", type=int, choices=(2, 4), default=2)
    parser.add_argument("--source", type=Path, help="TP4: the verified official 1017 copy")
    parser.add_argument("--manifest", type=Path, help="TP4: official-1017-manifest.json")
    args = parser.parse_args()
    if args.tp_world == 4:
        _require(args.source is not None, "--source is required with --tp-world 4")
        inspection, contract = load_tp4_source(args.source)
        manifest = json.loads(args.manifest.read_bytes()) if args.manifest else None
        plan = make_tp4_plan(inspection, contract, manifest=manifest)
    else:
        _require(args.evidence is not None, "--evidence is required")
        plan = make_plan(args.evidence, max_positions=args.max_positions)
    payload = (json.dumps(plan, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if args.output.exists():
        _require(args.output.read_bytes() == payload,
                 "refusing to replace a different frozen Build plan")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(args.output, plan)
    print(json.dumps({"output": str(args.output),
                      "sha256": hashlib.sha256(payload).hexdigest(),
                      "max_positions": plan["target"]["max_positions"],
                      "rank_resident_bytes": [item["resident_bytes_before_alignment"]
                                              for item in plan["ranks"]]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
