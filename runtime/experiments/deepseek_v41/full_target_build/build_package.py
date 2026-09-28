"""Build the official DeepSeek-V4.1 text Model Package from verified shards."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from mirage.adapters.deepseek_v41 import inspect_deepseek_v41
from mirage.adapters.deepseek_v41_fp4 import DeepseekV41Fp4ExpertBlockCompiler
from mirage.adapters.deepseek_v41_plan import (
    compile_deepseek_v41_text_plan,
    deepseek_v41_workspace_bytes,
)
from mirage.adapters.deepseek_v41_resident import (
    DeepseekV41ResidentCompiler,
    compile_deepseek_v41_resident_recipes,
    compile_deepseek_v41_rope_literal,
)
from mirage.execution_build import ExecutionBuildContract, compile_execution_package
from mirage.io_reader import BufferedPreadReader
from mirage.model_activation import (
    parse_model_activation_manifest,
    validate_model_activation,
)
from mirage.model_binding import bind_model_package
from mirage.model_package import validate_model_plan
from mirage.ownership import plan_expert_ownership
from mirage.physical import build_physical_manifest
from mirage.resident_build import (
    ResidentBuildContract,
    compile_resident_package,
)
from runtime.experiments.deepseek_v41.layer0_ffn.build_package import (
    LAYOUT_SHA,
    MODEL,
    NATIVE_RECEIPT_SHA,
    REVISION,
    ROUTED_WORKSPACE,
    TOKENIZER_SHA,
    digest,
    encoded,
    load_inspection,
    put,
    read,
    require,
)

OWNERS = ("head", "worker")
HASH_RECEIPT_SHA = "2c882d2594248377a89643773a6b257d32bddf803b80ab2f5d017a1c96433536"
ROPE_PREFIXES = (
    ("native-layer2-full/oracle/rope_positions0_1_fp32.bin", 512,
     "b50a45b77f4480dd8a9b214d1cd9f6ae1b94fe2c7c40dff28a6c763cde15fe4b"),
    ("native-layer24-full/oracle/rope_positions0_512_fp32.bin", 131_328,
     "a200fe1853de6354e53372e34550f6f21254660e0afd089e0675cd4cb8febc61"),
)
HASH_LITERALS = {
    "resident.engram.token_map": "token_map.i32",
    "resident.engram.primes": "primes.i64",
    "resident.engram.offsets": "offsets.i64",
    "resident.engram.multipliers": "multipliers.i64",
}


def _definition(evidence: Path, build_plan_path: Path):
    raw_build_plan = read(build_plan_path)
    build_plan = json.loads(raw_build_plan)
    require(build_plan.get("schema_version") == 1 and
            build_plan.get("kind") == "deepseek-v41-text-full-build-plan" and
            build_plan.get("identity", {}).get("model_id") == MODEL and
            build_plan["identity"].get("revision") == REVISION and
            build_plan["identity"].get("source_layout_sha256") == LAYOUT_SHA and
            build_plan.get("strategy", {}).get("build_node") == "head",
            "frozen full Build plan identity differs")
    inspection = load_inspection(evidence)
    config = json.loads(read(evidence / "bounded-inputs/reference/config.json"))
    require(digest(read(evidence / "bounded-inputs/reference/tokenizer.json")) ==
            TOKENIZER_SHA, "official tokenizer differs")
    contract = inspect_deepseek_v41(config, inspection)
    max_positions = build_plan.get("target", {}).get("max_positions")
    require(type(max_positions) is int, "frozen Build position capacity differs")
    plan = compile_deepseek_v41_text_plan(
        contract, model_id=MODEL, revision=REVISION,
        tokenizer_sha256=TOKENIZER_SHA,
        workspace_bytes=deepseek_v41_workspace_bytes(),
        max_positions=max_positions)
    validation = validate_model_plan(plan)
    budget = build_plan.get("output_budget", {})
    require((validation.resident_operand_count, validation.resident_operand_bytes,
             validation.session_state_bytes) ==
            (budget.get("resident_views"), budget.get("resident_bytes_before_alignment"),
             budget.get("session_state_bytes")),
            "frozen Build budget and Model Plan differ")
    ownership = plan_expert_ownership(inspection, OWNERS)
    require(ownership.to_dict() == build_plan.get("ownership"),
            "frozen Build Expert ownership differs")
    recipes = compile_deepseek_v41_resident_recipes(contract, plan)
    return (raw_build_plan, build_plan, inspection, contract, plan, ownership, recipes)


def _verify_acquisition(source: Path, raw_build_plan: bytes,
                        build_plan: dict[str, object]) -> bytes:
    payload = read(source / "acquisition.json")
    receipt = json.loads(payload)
    rows = [item for item in build_plan["shards"]
            if item.get("acquire_on") == "head"]
    require(receipt.get("schema_version") == 1 and
            receipt.get("kind") == "deepseek-v41-text-source-acquisition" and
            receipt.get("node") == "head" and receipt.get("model_id") == MODEL and
            receipt.get("revision") == REVISION and
            receipt.get("plan_sha256") == digest(raw_build_plan) and
            receipt.get("file_count") == len(rows) and
            receipt.get("verified_bytes") == sum(item["bytes"] for item in rows),
            "full source acquisition receipt differs")
    files = receipt.get("files")
    require(isinstance(files, list) and len(files) == len(rows),
            "full source acquisition file closure differs")
    by_path = {item.get("path"): item for item in files if isinstance(item, dict)}
    require(len(by_path) == len(rows), "full source acquisition paths differ")
    for row in rows:
        item = by_path.get(row["path"])
        require(item is not None and item.get("bytes") == row["bytes"] and
                item.get("sha256") == row["sha256"],
                "full source acquisition content identity differs: " + row["path"])
        reader = BufferedPreadReader(source / row["path"])
        try:
            identity = reader.identity
            require((identity.device, identity.inode, identity.size, identity.mtime_ns) ==
                    (item.get("device"), item.get("inode"), item.get("bytes"),
                     item.get("mtime_ns")),
                    "full source acquisition file identity differs: " + row["path"])
        finally:
            reader.close()
    return payload


def _control(raw_build_plan: bytes, acquisition: bytes, plan: dict[str, object],
             build_plan: dict[str, object]) -> dict[str, object]:
    return {
        "schema_version": 1,
        "model_id": MODEL,
        "revision": REVISION,
        "source_layout_sha256": LAYOUT_SHA,
        "build_plan_sha256": digest(raw_build_plan),
        "acquisition_receipt_sha256": digest(acquisition),
        "model_plan_sha256": digest(encoded(plan)),
        "max_positions": plan["limits"]["max_positions"],
        "resident_views": build_plan["output_budget"]["resident_views"],
        "expert_bytes_by_owner": build_plan["output_budget"]["expert_bytes_by_owner"],
    }


def _literals(evidence: Path, contract, max_positions: int) -> dict[str, bytes]:
    root = evidence / "native-engram-hash/oracle"
    receipt_payload = read(root / "receipt.json")
    require(digest(receipt_payload) == HASH_RECEIPT_SHA,
            "Engram hash Oracle receipt differs")
    receipt = json.loads(receipt_payload)
    literals = {}
    for view_id, filename in HASH_LITERALS.items():
        payload = read(root / filename)
        metadata = receipt.get("artifacts", {}).get(filename.rsplit(".", 1)[0], {})
        require(metadata.get("artifact") == filename and
                metadata.get("bytes") == len(payload) and
                metadata.get("sha256") == digest(payload),
                "Engram hash literal differs: " + filename)
        literals[view_id] = payload
    rope = compile_deepseek_v41_rope_literal(contract, max_positions)
    for relative, length, expected_sha in ROPE_PREFIXES:
        expected = read(evidence / relative)
        require(len(expected) == length and digest(expected) == expected_sha and
                rope[:length] == expected,
                "compressed RoPE literal differs from frozen Oracle: " + relative)
    literals["resident.rope.compressed"] = rope
    return literals


def _execution_contract(contract, owner: str) -> ExecutionBuildContract:
    return ExecutionBuildContract(
        compiler_id="mirage.deepseek_v41.fp4_direct.v1",
        package_kind="mirage-expert-execution-package",
        scope=f"text-routed-experts-{owner}",
        config_sha256=contract.config_canonical_sha256,
        target_sm="sm_121", kernel_id="deepseek_v41.fp4_routed_expert.v1",
        kernel_plugin_abi=1, quantization_id="fp4-e2m1-ue8m0-group32-v1",
        quantization={"method": "fp4", "weight": "e2m1-packed",
                      "scale": "e8m0", "group_size": 32,
                      "online_repack": False},
        workspace={"bytes_per_token": ROUTED_WORKSPACE, "max_tokens": 1,
                   "layout_id": "deepseek-v41-full-tp2-sequential-v1",
                   "native_receipt_sha256": NATIVE_RECEIPT_SHA},
        alignment=4096)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _link_verified(source: Path, target: Path, expected: dict[str, object]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    require(not source.is_symlink(), "Engram source must not be a symlink: " + source.name)
    source_info = source.stat()
    require(stat.S_ISREG(source_info.st_mode) and
            (source_info.st_dev, source_info.st_ino, source_info.st_size,
             source_info.st_mtime_ns) ==
            (expected["device"], expected["inode"], expected["bytes"],
             expected["mtime_ns"]),
            "Engram source identity differs: " + source.name)
    if not target.exists():
        os.link(source, target, follow_symlinks=False)
        _fsync_directory(target.parent)
    target_info = target.stat()
    require(stat.S_ISREG(target_info.st_mode) and
            (target_info.st_dev, target_info.st_ino) ==
            (source_info.st_dev, source_info.st_ino),
            "Engram artifact is not the admitted source hardlink: " + target.name)


def _publish_artifacts(package: Path, source: Path, acquisition: bytes,
                       build_plan: dict[str, object], contract) -> list[dict[str, object]]:
    receipt_files = {item["path"]: item
                     for item in json.loads(acquisition)["files"]}
    shard_plan = {item["path"]: item for item in build_plan["shards"]}
    tables = {}
    for tensor in contract.source_tensors:
        if tensor.role in {"engram.embed.weight", "engram.embed.scale"}:
            tables.setdefault(tensor.layer_id, {})[tensor.role] = tensor.tensor
    require(set(tables) == {1, 14} and all(len(item) == 2 for item in tables.values()),
            "Engram random-access table closure differs")
    artifacts = []
    for table_index, layer in enumerate((1, 14)):
        weight = tables[layer]["engram.embed.weight"]
        scale = tables[layer]["engram.embed.scale"]
        require(weight.shard == scale.shard and
                shard_plan[weight.shard].get("retain_as_random_access_artifact_on") == "head",
                "Engram random-access shard placement differs")
        shard_id = f"engram.layer{layer}.rows.shard"
        descriptor_id = f"engram.layer{layer}.rows.descriptor"
        shard_target = package / "artifacts" / weight.shard
        _link_verified(source / weight.shard, shard_target,
                       receipt_files[weight.shard])
        descriptor = {
            "schema_version": 1,
            "kind": "deepseek-v41-engram-shard-store",
            "model_id": MODEL,
            "revision": REVISION,
            "source_layout_sha256": LAYOUT_SHA,
            "table": {
                "table_index": table_index,
                "layer_id": layer,
                "rows": weight.shape[0],
                "artifact_id": shard_id,
                "weight": {"offset": weight.offset, "bytes": weight.storage_bytes,
                           "row_bytes": weight.shape[1], "dtype": weight.dtype},
                "scale": {"offset": scale.offset, "bytes": scale.storage_bytes,
                          "row_bytes": scale.shape[1], "dtype": scale.dtype},
            },
        }
        descriptor_path = package / "artifacts" / f"engram-layer{layer}.json"
        put(descriptor_path, descriptor)
        descriptor_payload = read(descriptor_path)
        artifacts.extend((
            {"artifact_id": descriptor_id, "role": "random-access-index",
             "relative_path": descriptor_path.relative_to(package).as_posix(),
             "sha256": digest(descriptor_payload), "bytes": len(descriptor_payload)},
            {"artifact_id": shard_id, "role": "random-access-store",
             "relative_path": shard_target.relative_to(package).as_posix(),
             "sha256": shard_plan[weight.shard]["sha256"],
             "bytes": shard_plan[weight.shard]["bytes"]},
        ))
    return artifacts


def run(args):
    evidence = args.evidence.resolve()
    source = args.source.resolve()
    stage = args.output.resolve()
    require(stage.parent.is_dir() and ".." not in stage.parts and
            all(not item.is_symlink() for item in (stage, *stage.parents)),
            "stage must be an explicit ordinary directory")
    definition = _definition(evidence, args.build_plan.resolve())
    (raw_build_plan, build_plan, inspection, contract, plan,
     ownership, recipes) = definition
    acquisition = _verify_acquisition(source, raw_build_plan, build_plan)
    control = _control(raw_build_plan, acquisition, plan, build_plan)
    package = stage / "model"
    package.mkdir(parents=True, exist_ok=True)
    if args.phase == "prepare":
        put(package / "plan.json", plan)
        put(stage / "control.json", control)
        return control
    require((stage / "control.json").exists() and
            json.loads(read(stage / "control.json")) == control and
            (package / "plan.json").exists() and
            read(package / "plan.json") == encoded(plan),
            "full Build prepare admission is missing or differs")

    if args.phase == "resident":
        literals = _literals(evidence, contract, plan["limits"]["max_positions"])
        result = compile_resident_package(
            package / "plan.json", inspection, source, package / "resident",
            contract=ResidentBuildContract(
                compiler_id="mirage.deepseek_v41.full_text_resident.v1",
                config_sha256=contract.config_canonical_sha256,
                transform_contract={
                    "source_layout_sha256": LAYOUT_SHA,
                    "transform": "tp2-wo-a-dequant-compressor-promote-generated-v1",
                    "engram_hash_receipt_sha256": HASH_RECEIPT_SHA,
                    "rope_oracle_sha256": ROPE_PREFIXES[-1][2],
                    "build_plan_sha256": digest(raw_build_plan),
                }),
            recipes=recipes,
            compile_recipe=DeepseekV41ResidentCompiler(
                {item.recipe_id: item for item in recipes}, literals),
            checkpoint_recipes=8)
        require(len(result["views"]) == build_plan["output_budget"]["resident_views"] and
                result["data_bytes"] ==
                build_plan["output_budget"]["resident_bytes_before_alignment"],
                "full Resident Package closure differs")
        return {"phase": "resident", "views": len(result["views"]),
                "pack_bytes": result["pack_bytes"]}

    if args.phase in {"experts-head", "experts-worker"}:
        owner = args.phase.removeprefix("experts-")
        experts = tuple(item.expert for item in ownership.assignments
                        if item.owner == owner)
        physical = build_physical_manifest(inspection, ownership)
        result = compile_execution_package(
            physical, source, package / "experts" / owner,
            owner=owner, experts=experts,
            contract=_execution_contract(contract, owner),
            compile_block=DeepseekV41Fp4ExpertBlockCompiler(contract.expert),
            checkpoint_blocks=16)
        expected = build_plan["output_budget"]["expert_bytes_by_owner"][owner]
        require(len(result.blocks) == 7_680 and result.pack_bytes == expected,
                "full Expert Package closure differs: " + owner)
        return {"phase": args.phase, "blocks": len(result.blocks),
                "pack_bytes": result.pack_bytes}

    resident = json.loads(read(package / "resident/index.json"))
    # The final binding below verifies every Expert byte.  Parsing the already
    # published indexes here avoids an otherwise identical 576 GB pre-scan.
    experts = {owner: json.loads(read(package / "experts" / owner / "index.json"))
               for owner in OWNERS}
    artifacts = _publish_artifacts(package, source, acquisition, build_plan, contract)
    root = {
        "schema_version": 1,
        "package_kind": "mirage-model-execution-package",
        "compiler_id": "mirage.deepseek_v41.full_text.v1",
        "identity": plan["identity"],
        "plan": {"relative_path": "plan.json",
                 "index_sha256": digest(read(package / "plan.json"))},
        "resident": {"relative_path": "resident/index.json",
                     "index_sha256": digest(read(package / "resident/index.json"))},
        "experts": [
            {"owner": owner, "relative_path": f"experts/{owner}/index.json",
             "index_sha256": digest(read(package / "experts" / owner / "index.json"))}
            for owner in OWNERS
        ],
        "artifacts": artifacts,
        "totals": {
            "resident_pack_bytes": resident["pack_bytes"],
            "expert_pack_bytes": sum(item["pack_bytes"] for item in experts.values()),
            "expert_blocks": sum(len(item["blocks"]) for item in experts.values()),
            "expert_packages": len(experts),
        },
    }
    put(package / "model.index.json", root)
    model_index_sha = digest(read(package / "model.index.json"))
    if not (stage / "binding.json").exists():
        bind_model_package(package, stage / "binding.json",
                           expected_model_index_sha256=model_index_sha)
    head = experts["head"]
    require(all((item["kernel_id"], item["quantization_id"]) ==
                (head["kernel_id"], head["quantization_id"])
                for item in experts.values()),
            "full Expert Package pool contract differs")
    activation = {
        "schema_version": 1,
        "runtime_abi": "mirage-model-runtime-v1",
        "target": plan["identity"],
        "model_package_dir": "model",
        "binding_receipt": "binding.json",
        "model_index_sha256": model_index_sha,
        "limits": {"sessions": 1, "positions": plan["limits"]["max_positions"],
                   "cuda_uma_ceiling_bytes": 96 * 1024**3},
        "expert_pools": [{
            "pool_id": "text-routed",
            "kernel_id": head["kernel_id"],
            "quantization_id": head["quantization_id"],
            "slots": args.slots,
            "demand_slots": 1,
            "prewarm_blocks": 0,
        }],
        "io": {"mode": "direct-pread", "queue_depth": args.slots,
               "register_files": False, "register_buffers": "disabled"},
        "integrity": {"activation": "verified-model-binding",
                      "fault": "retained-fd"},
    }
    admitted = validate_model_activation(
        parse_model_activation_manifest(activation, base=stage))
    put(stage / "activation.json", activation)
    result = {"phase": "publish", "activation": admitted.to_dict(),
              "model_executed": False, "numeric_comparison_passed": False}
    put(stage / "publication.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--build-plan", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=(
        "prepare", "resident", "experts-head", "experts-worker", "publish"),
        required=True)
    parser.add_argument("--slots", type=int, default=4096)
    print(json.dumps(run(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
