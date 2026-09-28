"""Build the bounded official DeepSeek-V4.1 layer-1 Engram Model Package."""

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
    BLOCK_BYTES, CSA2_MHC_RECEIPT_SHA, LAYOUT_SHA, MODEL, NATIVE_RECEIPT_SHA,
    OWNER, REVISION, ROUTED_WORKSPACE, ResidentCompiler, compile_plan, digest,
    encoded, load_inspection, put, read, require,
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


LAYER = 1
SHARD = "model-00004-of-00048.safetensors"
SHARD_BYTES = 7_389_759_032
SHARD_SHA = "79456c9db0cda3b8115fe1c726fe3db1a34b434584a3991917088a0ab56a39de"
ENGRAM_SHARD = "model-00047-of-00048.safetensors"
ENGRAM_SHARD_BYTES = 101_535_150_936
ENGRAM_SHARD_SHA = "824db4881320407ac340736d14dcee5ecd748c27d0f5836b8127ecc2e3781b0f"
ENGRAM_WEIGHT_OFFSET = 664
ENGRAM_SCALE_OFFSET = 98_305_579_672
ENGRAM_INPUT_RECEIPT_SHA = "7f72d5131d6048e2d5800d06057ee4d47e602348bc87ab440963288e014cebf2"
ORACLE_RECEIPT_SHA = "2d0f5c50dd845546b3888619db9928b802542f119418708d772630036835b067"
HASH_ORACLE_RECEIPT_SHA = "2c882d2594248377a89643773a6b257d32bddf803b80ab2f5d017a1c96433536"
ROW_STORE_RECEIPT_SHA = "16f66321657c50beb8314f2d8ab9df7d51305dd1ed17f6862d2160d614cd8bf3"
EXPERT_BYTES = 384 * BLOCK_BYTES
LITERALS = {
    "resident.layer.1.engram.rows.weight": "embed_weight_rows.bin",
    "resident.layer.1.engram.rows.scale": "embed_scale_rows.bin",
    "resident.layer.1.engram.wkv.weight": "wkv_weight.bin",
    "resident.layer.1.engram.wkv.scale": "wkv_scale.bin",
    "resident.layer.1.engram.q_weight": "q_weight.bin",
    "resident.layer.1.engram.k_weight": "k_weight.bin",
}
HASH_LITERALS = {
    "resident.engram.token_map": "token_map.i32",
    "resident.engram.primes": "primes.i64",
    "resident.engram.offsets": "offsets.i64",
    "resident.engram.multipliers": "multipliers.i64",
}


def hash_shard(path: Path) -> str:
    return hash_file(path, SHARD_BYTES, "official layer1 shard")


def hash_file(path: Path, expected_bytes: int, label: str) -> str:
    with closing(BufferedPreadReader(path)) as reader:
        require(reader.identity.size == expected_bytes, label + " size differs")
        value = hashlib.sha256()
        for offset in range(0, expected_bytes, 16 * 1024**2):
            value.update(reader.read_exact(
                offset, min(16 * 1024**2, expected_bytes - offset), label))
        reader.verify_unchanged()
        return value.hexdigest()


def load_literals(path: Path) -> dict[str, bytes]:
    receipt_path = path / "receipt.json"
    require(digest(read(receipt_path)) == ENGRAM_INPUT_RECEIPT_SHA,
            "position-0 Engram input receipt differs")
    receipt = json.loads(read(receipt_path))
    require((receipt["contract"]["layer"], receipt["contract"]["position"]) == (1, 0),
            "position-0 Engram input contract differs")
    result = {}
    for identifier, artifact in LITERALS.items():
        role = {"embed_weight_rows.bin": "embed_weight_rows",
                "embed_scale_rows.bin": "embed_scale_rows",
                "wkv_weight.bin": "wkv.weight", "wkv_scale.bin": "wkv.scale",
                "q_weight.bin": "q_weight", "k_weight.bin": "k_weight"}[artifact]
        metadata = receipt["artifacts"][role]
        payload = read(path / artifact, limit=160 * 1024**2)
        require(len(payload) == metadata["bytes"] and digest(payload) == metadata["sha256"],
                "position-0 Engram literal differs: " + role)
        result[identifier] = payload
    return result


def load_hash_literals(evidence: Path) -> dict[str, bytes]:
    root = evidence / "native-engram-hash/oracle"
    receipt_bytes = read(root / "receipt.json")
    require(digest(receipt_bytes) == HASH_ORACLE_RECEIPT_SHA,
            "Engram hash Oracle receipt differs")
    receipt = json.loads(receipt_bytes)
    result = {}
    for identifier, artifact in HASH_LITERALS.items():
        role = identifier.rsplit(".", 1)[-1]
        metadata = receipt["artifacts"][role]
        payload = read(root / artifact)
        require(len(payload) == metadata["bytes"] and
                digest(payload) == metadata["sha256"],
                "Engram hash literal differs: " + role)
        result[identifier] = payload
    return result


def verify_row_store(path: Path) -> None:
    payload = read(path / "receipt.json")
    require(digest(payload) == ROW_STORE_RECEIPT_SHA,
            "Engram sparse row-store receipt differs")
    receipt = json.loads(payload)
    require(receipt["kind"] == "deepseek-v41-engram-sparse-row-store-fixture" and
            receipt["layer"] == 1 and receipt["rows"] == 384_006_168,
            "Engram sparse row-store contract differs")
    for name, expected in (("weight.pack", 384_006_168 * 256),
                           ("scale.pack", 384_006_168 * 8)):
        artifact = path / name
        require(artifact.is_file() and not artifact.is_symlink() and
                artifact.stat().st_size == expected,
                "Engram sparse row-store extent differs: " + name)


def shard_store_descriptor() -> dict[str, object]:
    return {
        "schema_version": 1,
        "kind": "deepseek-v41-engram-shard-store",
        "model_id": MODEL,
        "revision": REVISION,
        "source_layout_sha256": LAYOUT_SHA,
        "table": {
            "table_index": 0,
            "layer_id": LAYER,
            "rows": 384_006_168,
            "artifact_id": "engram.layer1.rows.shard",
            "weight": {
                "offset": ENGRAM_WEIGHT_OFFSET,
                "bytes": 384_006_168 * 256,
                "row_bytes": 256,
                "dtype": "F8_E4M3",
            },
            "scale": {
                "offset": ENGRAM_SCALE_OFFSET,
                "bytes": 384_006_168 * 8,
                "row_bytes": 8,
                "dtype": "F8_E8M0",
            },
        },
    }


def run(args):
    evidence, source, engram_inputs, stage = (
        args.evidence.resolve(), args.source.resolve(), args.engram_inputs.resolve(),
        args.output.resolve())
    streamed = bool(args.streamed)
    bind_row_store = bool(args.bind_engram_row_store)
    row_store = args.engram_row_store.resolve() if args.engram_row_store else None
    shard_store = (args.engram_shard_store.resolve()
                   if args.engram_shard_store else None)
    require(((row_store is not None) + (shard_store is not None) == 1) == streamed,
            "streamed layer1 requires exactly one Engram store")
    require(not bind_row_store or streamed,
            "bound Engram row store requires streamed layer1")
    require(shard_store is None or bind_row_store,
            "Engram shard store must be a bound Model Package artifact")
    require(stage.parent.is_dir() and ".." not in stage.parts and
            all(not item.is_symlink() for item in (stage, *stage.parents)),
            "stage must be an explicit ordinary directory")
    inspection = load_inspection(evidence)
    config = json.loads(read(evidence / "bounded-inputs/reference/config.json"))
    oracle = evidence / "native-layer1-engram/oracle"
    require(digest(read(oracle / "receipt.json")) == ORACLE_RECEIPT_SHA,
            "layer1 Engram Oracle evidence differs")
    contract = inspect_deepseek_v41(config, inspection)
    plan, recipes = compile_plan(
        contract, inspection, layer_id=LAYER, max_positions=1,
        bounded_engram24=not streamed, streamed_engram24=streamed)
    package = stage / "model"
    package.mkdir(parents=True, exist_ok=True)
    store_path = row_store if row_store is not None else shard_store
    require(not bind_row_store or store_path.is_relative_to(package),
            "bound Engram row store must live inside the Model Package")
    descriptor = shard_store_descriptor() if shard_store is not None else None
    descriptor_path = shard_store.parent / "descriptor.json" if shard_store else None
    put(package / "plan.json", plan)
    control = {
        "schema_version": 1, "model_id": MODEL, "revision": REVISION,
        "source_layout_sha256": LAYOUT_SHA, "source_shard": SHARD,
        "source_shard_bytes": SHARD_BYTES, "source_shard_sha256": SHARD_SHA,
        "native_receipt_sha256": NATIVE_RECEIPT_SHA,
        "csa2_mhc_receipt_sha256": CSA2_MHC_RECEIPT_SHA,
        "engram_input_receipt_sha256": ENGRAM_INPUT_RECEIPT_SHA,
        "oracle_receipt_sha256": ORACLE_RECEIPT_SHA,
        "plan_sha256": digest(encoded(plan)), "expert_blocks": 384,
        "expert_pack_bytes": EXPERT_BYTES,
    }
    if streamed:
        control.update(
            engram_mode="streamed-row-store",
            engram_hash_oracle_receipt_sha256=HASH_ORACLE_RECEIPT_SHA,
        )
        if row_store is not None:
            control["engram_row_store_receipt_sha256"] = ROW_STORE_RECEIPT_SHA
        else:
            control.update(
                engram_store_mode="source-layout-shard",
                engram_store_descriptor_sha256=digest(encoded(descriptor)),
                engram_store_shard=ENGRAM_SHARD,
                engram_store_shard_bytes=ENGRAM_SHARD_BYTES,
                engram_store_shard_sha256=ENGRAM_SHARD_SHA,
            )
        if bind_row_store:
            control["engram_row_store_bound"] = True
    if args.phase == "prepare":
        require(hash_shard(source / SHARD) == SHARD_SHA,
                "official layer1 shard SHA-256 differs")
        load_literals(engram_inputs)
        if streamed:
            load_hash_literals(evidence)
            if row_store is not None:
                verify_row_store(row_store)
            else:
                require(hash_file(shard_store, ENGRAM_SHARD_BYTES,
                                  "official layer1 Engram shard") == ENGRAM_SHARD_SHA,
                        "official layer1 Engram shard SHA-256 differs")
                put(descriptor_path, descriptor)
        put(stage / "control.json", control)
        return control
    require((stage / "control.json").exists() and
            json.loads(read(stage / "control.json")) == control,
            "prepare admission is missing or differs")
    require((source / SHARD).is_file() and
            (source / SHARD).stat().st_size == SHARD_BYTES,
            "prepared layer1 source shard is unavailable")
    if shard_store is not None:
        require(shard_store.is_file() and not shard_store.is_symlink() and
                shard_store.stat().st_size == ENGRAM_SHARD_BYTES and
                descriptor_path.is_file() and
                read(descriptor_path) == encoded(descriptor),
                "prepared layer1 Engram shard store differs")
    if args.phase == "resident":
        literals = load_literals(engram_inputs)
        if streamed:
            literals.update(load_hash_literals(evidence))
            if row_store is not None:
                verify_row_store(row_store)
        compiler = ResidentCompiler({item.recipe_id: item for item in recipes}, literals)
        transform = {
            "source_layout_sha256": LAYOUT_SHA,
            "transform": ("tp2-wo-a-dequant-engram-streamed-v1"
                          if streamed else
                          "tp2-wo-a-dequant-engram-bounded24-v1"),
            "engram_input_receipt_sha256": ENGRAM_INPUT_RECEIPT_SHA,
            "oracle_receipt_sha256": ORACLE_RECEIPT_SHA,
        }
        if streamed:
            transform["engram_hash_oracle_receipt_sha256"] = HASH_ORACLE_RECEIPT_SHA
            if row_store is not None:
                transform["engram_row_store_receipt_sha256"] = ROW_STORE_RECEIPT_SHA
            else:
                transform.update(
                    engram_store_descriptor_sha256=digest(encoded(descriptor)),
                    engram_store_shard_sha256=ENGRAM_SHARD_SHA,
                )
        result = compile_resident_package(
            package / "plan.json", inspection, source, package / "resident",
            contract=ResidentBuildContract(
                compiler_id=("mirage.deepseek_v41.layer1_engram_streamed_resident.v1"
                             if streamed else
                             "mirage.deepseek_v41.layer1_engram_resident.v1"),
                config_sha256=contract.config_canonical_sha256,
                transform_contract=transform),
            recipes=recipes, compile_recipe=compiler, checkpoint_recipes=2)
        expected_views = 42 if streamed else 40
        require(len(result["views"]) == expected_views,
                "layer1 Resident view closure differs")
        return {"phase": "resident", "views": expected_views,
                "pack_bytes": result["pack_bytes"]}
    if args.phase == "experts":
        physical = build_physical_manifest(
            inspection, plan_expert_ownership(inspection, (OWNER,)))
        build = ExecutionBuildContract(
            compiler_id="mirage.deepseek_v41.fp4_direct.v1",
            package_kind="mirage-expert-execution-package",
            scope="layer1-routed-experts", config_sha256=contract.config_canonical_sha256,
            target_sm="sm_121", kernel_id="deepseek_v41.fp4_routed_expert.v1",
            kernel_plugin_abi=1, quantization_id="fp4-e2m1-ue8m0-group32-v1",
            quantization={"method": "fp4", "weight": "e2m1-packed", "scale": "e8m0",
                          "group_size": 32, "online_repack": False},
            workspace={"bytes_per_token": ROUTED_WORKSPACE, "max_tokens": 1,
                       "layout_id": "deepseek-v41-layer1-tp2-sequential-v1",
                       "native_receipt_sha256": NATIVE_RECEIPT_SHA},
            alignment=4096)
        result = compile_execution_package(
            physical, source, package / "experts", owner=OWNER,
            experts=tuple(ExpertKey(LAYER, expert) for expert in range(384)),
            contract=build,
            compile_block=DeepseekV41Fp4ExpertBlockCompiler(contract.expert),
            checkpoint_blocks=16)
        require(len(result.blocks) == 384 and result.pack_bytes == EXPERT_BYTES,
                "layer1 Expert Package closure differs")
        return {"phase": "experts", "blocks": 384, "pack_bytes": result.pack_bytes}

    resident = verify_resident_package(package / "resident")
    experts = verify_execution_package(package / "experts")
    expert_manifest = load_execution_package_manifest(package / "experts")
    require(resident.verified_views == (42 if streamed else 40) and
            experts.verified_blocks == 384 and
            experts.pack_bytes == EXPERT_BYTES, "bounded layer1 child Package differs")
    index = {
        "schema_version": 1, "package_kind": "mirage-model-execution-package",
        "compiler_id": ("mirage.deepseek_v41.layer1_engram_streamed.v1"
                        if streamed else "mirage.deepseek_v41.layer1_engram.v1"),
        "identity": plan["identity"],
        "plan": {"relative_path": "plan.json",
                 "index_sha256": digest(read(package / "plan.json"))},
        "resident": {"relative_path": "resident/index.json",
                     "index_sha256": digest(read(package / "resident/index.json"))},
        "experts": [{"owner": OWNER, "relative_path": "experts/index.json",
                     "index_sha256": digest(read(package / "experts/index.json"))}],
        "totals": {"resident_pack_bytes": resident.pack_bytes,
                   "expert_pack_bytes": experts.pack_bytes, "expert_blocks": 384,
                   "expert_packages": 1},
    }
    if bind_row_store:
        artifacts = []
        rows = (
            (("engram.layer1.rows.receipt", "random-access-index",
              row_store / "receipt.json", (row_store / "receipt.json").stat().st_size,
              ROW_STORE_RECEIPT_SHA),
             ("engram.layer1.rows.weight", "random-access-weight",
              row_store / "weight.pack", 384_006_168 * 256, None),
             ("engram.layer1.rows.scale", "random-access-scale",
              row_store / "scale.pack", 384_006_168 * 8, None))
            if row_store is not None else
            (("engram.layer1.rows.descriptor", "random-access-index",
              descriptor_path, descriptor_path.stat().st_size,
              digest(read(descriptor_path))),
             ("engram.layer1.rows.shard", "random-access-store", shard_store,
              ENGRAM_SHARD_BYTES, ENGRAM_SHARD_SHA))
        )
        for artifact_id, role, path, bytes_, sha in rows:
            artifacts.append({
                "artifact_id": artifact_id,
                "role": role,
                "relative_path": path.relative_to(package).as_posix(),
                "sha256": sha or hash_file(path, bytes_, artifact_id),
                "bytes": bytes_,
            })
        index["artifacts"] = artifacts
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
        "expert_pools": [{"pool_id": "layer1", "kernel_id": expert_manifest.kernel_id,
                          "quantization_id": expert_manifest.quantization_id,
                          "slots": 8, "demand_slots": 1, "prewarm_blocks": 0}],
        "io": {"mode": "direct-pread", "queue_depth": 8,
               "register_files": False, "register_buffers": "disabled"},
        "integrity": {"activation": "verified-model-binding", "fault": "retained-fd"},
    }
    admitted = validate_model_activation(
        parse_model_activation_manifest(activation, base=stage.resolve()))
    put(stage / "activation.json", activation)
    result = {"verification": verified.to_dict(), "activation": admitted.to_dict(),
              "model_executed": False, "numeric_comparison_passed": False}
    put(stage / "publication.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--engram-inputs", type=Path, required=True)
    parser.add_argument("--streamed", action="store_true")
    parser.add_argument("--engram-row-store", type=Path)
    parser.add_argument("--engram-shard-store", type=Path)
    parser.add_argument("--bind-engram-row-store", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("prepare", "resident", "experts", "publish"),
                        required=True)
    print(json.dumps(run(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
