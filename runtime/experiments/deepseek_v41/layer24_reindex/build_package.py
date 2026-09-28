"""Build the bounded official DeepSeek-V4.1 layer-24 position-512 Package."""

from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from runtime.experiments.deepseek_v41.layer0_ffn.build_package import (
    BLOCK_BYTES,
    CSA2_MHC_RECEIPT_SHA,
    LAYOUT_SHA,
    MODEL,
    NATIVE_RECEIPT_SHA,
    OWNER,
    REVISION,
    ROUTED_WORKSPACE,
    ResidentCompiler,
    compile_plan,
    digest,
    encoded,
    load_inspection,
    put,
    read,
    require,
)
from mirage.adapters.deepseek_v41 import inspect_deepseek_v41
from mirage.adapters.deepseek_v41_fp4 import DeepseekV41Fp4ExpertBlockCompiler
from mirage.execution_build import ExecutionBuildContract, compile_execution_package
from mirage.io_reader import BufferedPreadReader
from mirage.model import ExpertKey
from mirage.model_activation import parse_model_activation_manifest, validate_model_activation
from mirage.model_binding import bind_model_package
from mirage.model_package import verify_model_package, verify_resident_package
from mirage.ownership import plan_expert_ownership
from mirage.package import load_execution_package_manifest, verify_execution_package
from mirage.physical import build_physical_manifest
from mirage.resident_build import ResidentBuildContract, compile_resident_package


LAYER = 24
SHARD = "model-00027-of-00048.safetensors"
SHARD_BYTES = 7_395_337_384
SHARD_SHA = "3066bd03043726d2400302cb9af759ec4e3957a935d56e241b83b52870322e28"
ORACLE_RECEIPT_SHA = "1c902d43c63c8d8b9c2c1bbc9b4cfd8f9e97ba6b637bd6f2c8c2ef8cbff3c47b"
INDEXER_RECEIPT_SHA = "fe9bc4baf092d308b186fc348b949c47f4910d471ed1041865409f0bfbfac550"
EXPERT_BYTES = 384 * BLOCK_BYTES
ROPE_VIEW = "resident.layer.24.rope.positions0_512"


def hash_shard(path: Path) -> str:
    with closing(BufferedPreadReader(path)) as reader:
        require(reader.identity.size == SHARD_BYTES,
                "official layer24 shard size differs")
        value = hashlib.sha256()
        for offset in range(0, SHARD_BYTES, 16 * 1024**2):
            value.update(reader.read_exact(
                offset, min(16 * 1024**2, SHARD_BYTES - offset), SHARD))
        reader.verify_unchanged()
        return value.hexdigest()


def run(args):
    evidence, source, stage = (args.evidence.resolve(), args.source.resolve(),
                               args.output.resolve())
    require(stage.parent.is_dir() and ".." not in stage.parts and
            all(not item.is_symlink() for item in (stage, *stage.parents)),
            "stage must be an explicit ordinary directory")
    inspection = load_inspection(evidence)
    config = json.loads(read(evidence / "bounded-inputs/reference/config.json"))
    oracle = evidence / "native-layer24-full/oracle"
    require(digest(read(oracle / "receipt.json")) == ORACLE_RECEIPT_SHA and
            digest(read(evidence / "native-layer24-reindex/oracle/receipt.json")) ==
            INDEXER_RECEIPT_SHA, "layer24 Oracle evidence differs")
    rope = read(oracle / "rope_positions0_512_fp32.bin")
    require(len(rope) == 513 * 32 * 2 * 4,
            "layer24 RoPE artifact differs")
    contract = inspect_deepseek_v41(config, inspection)
    plan, recipes = compile_plan(
        contract, inspection, layer_id=LAYER, max_positions=1,
        reindex_ratio1_513=True)
    package = stage / "model"
    package.mkdir(parents=True, exist_ok=True)
    put(package / "plan.json", plan)
    control = {
        "schema_version": 1, "model_id": MODEL, "revision": REVISION,
        "source_layout_sha256": LAYOUT_SHA, "source_shard": SHARD,
        "source_shard_bytes": SHARD_BYTES, "source_shard_sha256": SHARD_SHA,
        "native_receipt_sha256": NATIVE_RECEIPT_SHA,
        "csa2_mhc_receipt_sha256": CSA2_MHC_RECEIPT_SHA,
        "oracle_receipt_sha256": ORACLE_RECEIPT_SHA,
        "indexer_receipt_sha256": INDEXER_RECEIPT_SHA,
        "rope_sha256": digest(rope), "plan_sha256": digest(encoded(plan)),
        "expert_blocks": 384, "expert_pack_bytes": EXPERT_BYTES,
    }
    if args.phase == "prepare":
        require(hash_shard(source / SHARD) == SHARD_SHA,
                "official layer24 shard SHA-256 differs")
        put(stage / "control.json", control)
        return control
    require((stage / "control.json").exists() and
            json.loads(read(stage / "control.json")) == control,
            "prepare admission is missing or differs")
    require((source / SHARD).is_file() and
            (source / SHARD).stat().st_size == SHARD_BYTES,
            "prepared layer24 source shard is unavailable")
    if args.phase == "resident":
        compiler = ResidentCompiler(
            {item.recipe_id: item for item in recipes}, {ROPE_VIEW: rope})
        result = compile_resident_package(
            package / "plan.json", inspection, source, package / "resident",
            contract=ResidentBuildContract(
                compiler_id="mirage.deepseek_v41.layer24_reindex_resident.v1",
                config_sha256=contract.config_canonical_sha256,
                transform_contract={
                    "source_layout_sha256": LAYOUT_SHA,
                    "transform": "tp2-wo-a-dequant-reindex-rope-v1",
                    "oracle_receipt_sha256": ORACLE_RECEIPT_SHA,
                    "indexer_receipt_sha256": INDEXER_RECEIPT_SHA,
                }),
            recipes=recipes, compile_recipe=compiler, checkpoint_recipes=2)
        require(len(result["views"]) == 41,
                "layer24 Resident view closure differs")
        return {"phase": "resident", "views": 41,
                "pack_bytes": result["pack_bytes"]}
    if args.phase == "experts":
        physical = build_physical_manifest(
            inspection, plan_expert_ownership(inspection, (OWNER,)))
        build = ExecutionBuildContract(
            compiler_id="mirage.deepseek_v41.fp4_direct.v1",
            package_kind="mirage-expert-execution-package",
            scope="layer24-routed-experts",
            config_sha256=contract.config_canonical_sha256,
            target_sm="sm_121", kernel_id="deepseek_v41.fp4_routed_expert.v1",
            kernel_plugin_abi=1,
            quantization_id="fp4-e2m1-ue8m0-group32-v1",
            quantization={"method": "fp4", "weight": "e2m1-packed",
                          "scale": "e8m0", "group_size": 32,
                          "online_repack": False},
            workspace={"bytes_per_token": ROUTED_WORKSPACE, "max_tokens": 1,
                       "layout_id": "deepseek-v41-layer24-tp2-sequential-v1",
                       "native_receipt_sha256": NATIVE_RECEIPT_SHA},
            alignment=4096)
        result = compile_execution_package(
            physical, source, package / "experts", owner=OWNER,
            experts=tuple(ExpertKey(LAYER, expert) for expert in range(384)),
            contract=build,
            compile_block=DeepseekV41Fp4ExpertBlockCompiler(contract.expert),
            checkpoint_blocks=16)
        require(len(result.blocks) == 384 and result.pack_bytes == EXPERT_BYTES,
                "layer24 Expert Package closure differs")
        return {"phase": "experts", "blocks": 384,
                "pack_bytes": result.pack_bytes}

    resident = verify_resident_package(package / "resident")
    experts = verify_execution_package(package / "experts")
    expert_manifest = load_execution_package_manifest(package / "experts")
    require(resident.verified_views == 41 and experts.verified_blocks == 384 and
            experts.pack_bytes == EXPERT_BYTES,
            "bounded layer24 child Package differs")
    index = {
        "schema_version": 1,
        "package_kind": "mirage-model-execution-package",
        "compiler_id": "mirage.deepseek_v41.layer24_reindex.v1",
        "identity": plan["identity"],
        "plan": {"relative_path": "plan.json",
                 "index_sha256": digest(read(package / "plan.json"))},
        "resident": {"relative_path": "resident/index.json",
                     "index_sha256": digest(read(package / "resident/index.json"))},
        "experts": [{"owner": OWNER, "relative_path": "experts/index.json",
                     "index_sha256": digest(read(package / "experts/index.json"))}],
        "totals": {"resident_pack_bytes": resident.pack_bytes,
                   "expert_pack_bytes": experts.pack_bytes,
                   "expert_blocks": 384, "expert_packages": 1},
    }
    put(package / "model.index.json", index)
    verified = verify_model_package(package)
    if not (stage / "binding.json").exists():
        bind_model_package(package, stage / "binding.json",
                           expected_model_index_sha256=verified.model_index_sha256)
    activation = {
        "schema_version": 1, "runtime_abi": "mirage-model-runtime-v1",
        "target": plan["identity"], "model_package_dir": "model",
        "binding_receipt": "binding.json",
        "model_index_sha256": verified.model_index_sha256,
        "limits": {"sessions": 1, "positions": 1,
                   "cuda_uma_ceiling_bytes": 96 * 1024**3},
        "expert_pools": [{"pool_id": "layer24",
                          "kernel_id": expert_manifest.kernel_id,
                          "quantization_id": expert_manifest.quantization_id,
                          "slots": 12, "demand_slots": 1,
                          "prewarm_blocks": 0}],
        "io": {"mode": "direct-pread", "queue_depth": 12,
               "register_files": False, "register_buffers": "disabled"},
        "integrity": {"activation": "verified-model-binding",
                      "fault": "retained-fd"},
    }
    admitted = validate_model_activation(
        parse_model_activation_manifest(activation, base=stage.resolve()))
    put(stage / "activation.json", activation)
    result = {"verification": verified.to_dict(),
              "activation": admitted.to_dict(), "model_executed": False,
              "numeric_comparison_passed": False}
    put(stage / "publication.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase",
                        choices=("prepare", "resident", "experts", "publish"),
                        required=True)
    print(json.dumps(run(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
