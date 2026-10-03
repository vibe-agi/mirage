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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-positions", type=int, default=131_072,
                        choices=DEEPSEEK_V41_POSITION_CAPACITIES)
    args = parser.parse_args()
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
                      "max_positions": args.max_positions,
                      "rank_resident_bytes": [item["resident_bytes_before_alignment"]
                                              for item in plan["ranks"]]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
