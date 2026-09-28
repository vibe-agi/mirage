"""Freeze the exact two-node source and output budget before the full Build."""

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
    compile_deepseek_v41_text_plan,
    deepseek_v41_workspace_bytes,
)
from mirage.model_package import validate_model_plan
from mirage.ownership import plan_expert_ownership
from mirage.resident_build import _write_json_atomic
from runtime.experiments.deepseek_v41.layer0_ffn.build_package import (
    MODEL,
    REVISION,
    TOKENIZER_SHA,
    load_inspection,
)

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


def make_plan(evidence: Path, *, build_node: str = "head",
              owners: tuple[str, str] = ("head", "worker"),
              max_positions: int = 4096) -> dict[str, object]:
    """Return a deterministic, read-only Build/acquisition plan."""
    evidence = evidence.resolve()
    inspection = load_inspection(evidence)
    config = json.loads((evidence / "bounded-inputs/reference/config.json").read_bytes())
    contract = inspect_deepseek_v41(config, inspection)
    _require(build_node in owners, "build node must be an Expert owner")
    ownership = plan_expert_ownership(inspection, owners)
    owner_by_expert = {
        (item.expert.layer_id, item.expert.expert_id): item.owner
        for item in ownership.assignments
    }
    snapshot = json.loads((evidence / "snapshot.json").read_bytes())
    files = _snapshot_files(snapshot)
    _require(set(files) == set(inspection.shard_file_bytes),
             "snapshot and inspection shard sets differ")
    for path, item in files.items():
        _require(item["size"] == inspection.shard_file_bytes[path],
                 "snapshot and inspection shard sizes differ: " + path)

    by_shard: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    layers_by_shard: dict[str, set[int]] = defaultdict(set)
    engram_layer_by_shard: dict[str, set[int]] = defaultdict(set)
    for source in contract.source_tensors:
        shard = source.tensor.shard
        if source.scope != "text":
            key = "skipped_" + source.scope
        elif source.role.startswith("expert."):
            key = "expert_" + owner_by_expert[(source.layer_id, source.expert_id)]
        elif source.role in {"engram.embed.weight", "engram.embed.scale"}:
            key = "engram_table"
            engram_layer_by_shard[shard].add(source.layer_id)
        elif source.role == "router.bias_vl":
            key = "skipped_text_bias_vl"
        else:
            key = "resident_source"
        by_shard[shard][key] += source.tensor.storage_bytes
        if source.scope == "text" and source.layer_id is not None:
            layers_by_shard[shard].add(source.layer_id)

    sizing_plan = compile_deepseek_v41_text_plan(
        contract, model_id=MODEL, revision=REVISION, tokenizer_sha256=TOKENIZER_SHA,
        workspace_bytes=deepseek_v41_workspace_bytes(),
        max_positions=max_positions)
    sizing = validate_model_plan(sizing_plan)
    shards = []
    required_file_bytes = 0
    skipped_file_bytes = 0
    for path in sorted(files):
        roles = dict(sorted(by_shard[path].items()))
        required = any(key == "resident_source" or key == "engram_table" or
                       key.startswith("expert_") for key in roles)
        size = int(files[path]["size"])
        required_file_bytes += size if required else 0
        skipped_file_bytes += 0 if required else size
        engram_layers = sorted(engram_layer_by_shard[path])
        _require(len(engram_layers) <= 1, "one shard contains multiple Engram tables")
        shard = {
            "path": path,
            "bytes": size,
            "sha256": files[path]["lfs_sha256"],
            "text_layers": sorted(layers_by_shard[path]),
            "payload_bytes": sum(roles.values()),
            "roles": roles,
            "acquire_on": build_node if required else None,
            "delete_after_verified_build": required and not engram_layers,
        }
        if engram_layers:
            layer = engram_layers[0]
            _require(layer in contract.engram_layer_ids, "Engram layer differs from contract")
            shard["retain_as_random_access_artifact_on"] = build_node
        shards.append(shard)

    totals = {key: sum(row.get(key, 0) for row in by_shard.values())
              for key in {key for row in by_shard.values() for key in row}}
    expert_output = {item.owner: item.resident_bytes for item in ownership.owners}
    _require(sum(expert_output.values()) == totals["expert_" + owners[0]] +
             totals["expert_" + owners[1]], "Expert source/output bytes differ")
    resident_bytes = sizing.resident_operand_bytes
    post_build = {}
    for owner in owners:
        retained_engram = sum(item["bytes"] for item in shards
                              if item.get("retain_as_random_access_artifact_on") == owner)
        post_build[owner] = {
            "runtime_role": "central-runtime-and-expert-owner" if owner == build_node
                            else "remote-expert-owner",
            "resident_package_bytes_before_alignment": (
                resident_bytes if owner == build_node else 0),
            "expert_package_bytes": expert_output[owner],
            "engram_artifact_bytes": retained_engram,
            "minimum_persistent_bytes_before_indexes": (
                (resident_bytes if owner == build_node else 0) +
                expert_output[owner] + retained_engram),
        }

    return {
        "schema_version": 1,
        "kind": "deepseek-v41-text-full-build-plan",
        "identity": {
            "model_id": MODEL,
            "revision": REVISION,
            "source_layout_sha256": inspection.layout_sha256,
            "snapshot_manifest_sha256": snapshot["manifest_sha256"],
        },
        "target": {"sm": "sm_121", "tp_world_size": 2,
                   "execution_topology": "central-tp2-sequential-v1",
                   "max_positions": max_positions, "token_capacity": 1},
        "topology": {"layers": contract.num_hidden_layers,
                     "experts_per_layer": contract.expert.num_experts,
                     "top_k": contract.expert.top_k,
                     "engram_layers": list(contract.engram_layer_ids)},
        "ownership": ownership.to_dict(),
        "source_totals": {
            **dict(sorted(totals.items())),
            "required_shards": sum(item["acquire_on"] is not None for item in shards),
            "required_file_bytes": required_file_bytes,
            "skipped_shards": sum(item["acquire_on"] is None for item in shards),
            "skipped_file_bytes": skipped_file_bytes,
        },
        "output_budget": {
            "resident_views": sizing.resident_operand_count,
            "resident_bytes_before_alignment": resident_bytes,
            "session_state_bytes": sizing.session_state_bytes,
            "expert_bytes_by_owner": expert_output,
            "post_build_by_owner": post_build,
            "build_node_peak_bytes_before_indexes": (
                required_file_bytes + sum(expert_output.values()) + resident_bytes),
        },
        "strategy": {
            "build_node": build_node,
            "source_acquisition": "one full verified copy per required shard",
            "resident_outputs": "build one central TP2-sequential package on build node",
            "expert_outputs": "build both 192-per-layer owner packages on build node",
            "publication": "transfer worker outputs only after independent verification",
            "source_retirement": "delete non-Engram shards only after both outputs publish",
            "engram_runtime": "retain both table shards on the central runtime node",
        },
        "shards": shards,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build-node", default="head")
    parser.add_argument("--owners", default="head,worker")
    parser.add_argument("--max-positions", type=int, default=4096)
    args = parser.parse_args()
    owners = tuple(args.owners.split(","))
    _require(len(owners) == 2 and all(owners), "exactly two owners are required")
    plan = make_plan(args.evidence, build_node=args.build_node,
                     owners=owners, max_positions=args.max_positions)
    payload = (json.dumps(plan, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if args.output.exists():
        _require(args.output.read_bytes() == payload,
                 "refusing to replace a different frozen Build plan")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(args.output, plan)
    print(json.dumps({"output": str(args.output),
                      "sha256": hashlib.sha256(payload).hexdigest(),
                      "required_shards": plan["source_totals"]["required_shards"],
                      "required_bytes": plan["source_totals"]["required_file_bytes"]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
