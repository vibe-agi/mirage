"""Single-writer control assembly using Mirage's existing offline builders.

This experiment pins one official snapshot and the completed bounded native
Expert check. It is not an alternative publisher/runtime or numerical gate.
Keep source, Plan and artifacts immutable throughout a build; generic builders
reopen their input paths. Each child publishes atomically; model root is last.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))
from mirage.adapters.qwen3_moe_compiler import Qwen3MoeFp8BlockCompiler
from mirage.adapters.qwen3_moe_fp8_contract import inspect_qwen3_moe_fp8
from mirage.adapters.qwen3_moe_plan import compile_qwen3_moe_model_plan
from mirage.adapters.qwen3_moe_resident import compile_qwen3_moe_resident_package
from mirage.execution_build import ExecutionBuildContract, compile_execution_package
from mirage.inspection import inspect_model
from mirage.io_reader import BufferedPreadReader
from mirage.model_activation import load_model_activation_manifest, validate_model_activation
from mirage.model_binding import bind_model_package
from mirage.model_package import validate_model_plan, verify_model_package, verify_resident_package
from mirage.ownership import plan_expert_ownership
from mirage.package import load_execution_package_manifest, verify_execution_package
from mirage.physical import build_physical_manifest
from mirage.resident_build import _write_json_atomic

MODEL = "Qwen/Qwen3-30B-A3B-FP8"
REVISION = "d206ba732169f29bb77fbf80fc2c4b81d4d30782"
CONFIG_SHA = "d33c579e6a0f520344712e22dfb9d6fa49ed23e43ce3f32f12daea43597eddae"
INDEX_SHA = "a717fb908d242fd5cca4b1323ceb33e3f4cabf66bca8997df802bee728f22519"
ROPE_SHA = "b748baeb1dc82a8a64e77b6eb1e9e1e1b4a4607d2d4f31881e2f2d75093c0bce"
ROUTED_PROOF_SHA = "2481e89744e59e6884fee0d8fa8cae1c91652d3bc5efe49d7c818179552f2a9a"
BLOCK_BYTES = 4759552
OWNER = "control-head"
CEILING = 96 * 1024**3


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, limit=64 * 1024**2):
    with closing(BufferedPreadReader(path)) as reader:
        require(0 < reader.identity.size <= limit, "metadata extent exceeds bound")
        raw = reader.read_exact(0, reader.identity.size, str(path))
        reader.verify_unchanged()
        return raw


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def put(path, value):
    if path.exists():
        require(read(path) == encoded(value), "refusing to replace different published control metadata")
    else:
        _write_json_atomic(path, value)


def run(args):
    source, stage = args.model_source, args.output.absolute()
    require(stage.parent.is_dir() and ".." not in stage.parts and
            all(not p.is_symlink() for p in (stage, *stage.parents)), "stage must be an explicit ordinary directory")
    config_raw, index_raw = read(source / "config.json"), read(source / "model.safetensors.index.json")
    require(sha(config_raw) == CONFIG_SHA and sha(index_raw) == INDEX_SHA, "official snapshot metadata changed")
    proof_raw = read(args.routed_proof)
    require(sha(proof_raw) == ROUTED_PROOF_SHA, "bounded native Expert evidence differs")
    proof = json.loads(proof_raw)
    require(proof["bit_exact"] is True and proof["route_outputs_checked"] == 8 and proof["local_rows"] == 64,
            "bounded native Expert execution has not passed")
    inspection = replace(inspect_model(source, hash_router=False), model_id=MODEL, revision=REVISION)
    contract = inspect_qwen3_moe_fp8(json.loads(config_raw), inspection)
    plan = compile_qwen3_moe_model_plan(contract, model_id=MODEL, revision=REVISION,
        tokenizer_sha256=sha(read(source / "tokenizer.json")), routed_workspace_bytes=proof["workspace_bytes"])
    checked = validate_model_plan(plan)
    require(checked.routed_domain_count == 48 and len(inspection.expert_resident_bytes) == 6144,
            "control must retain the complete official Target")
    table_raw = read(args.rope / "weight2.bin")
    table_record_raw = read(args.rope / "reference.json")
    table_record = json.loads(table_record_raw)
    require(sha(table_raw) == ROPE_SHA and table_record["table_generation_complete"] is True and
            table_record["model_revision"] == REVISION and table_record["table"]["shape"] == [8192, 128] and
            table_record["operands"]["weight2.bin"]["sha256"] == ROPE_SHA,
            "actual normal-constructor CUDA RoPE artifact differs")
    align = lambda size: (size + 4095) // 4096 * 4096
    resident_bytes = sum(align(v["bytes"]) for v in plan["resident_operands"])
    expert_bytes = 6144 * BLOCK_BYTES
    # Conservative extra space reserve; actual UMA still requires runtime evidence.
    planned = resident_bytes + expert_bytes + checked.logical_buffer_bytes + checked.maximum_workspace_bytes
    require(planned + 12 * 1024**3 < CEILING, "control no longer fits its memory envelope")
    fs = os.statvfs(stage.parent)
    reserve = (fs.f_blocks * fs.f_frsize * 15 + 99) // 100
    require(fs.f_bavail * fs.f_frsize >= reserve + resident_bytes + expert_bytes,
            "insufficient disk with 15 percent free reserve")
    package = stage / "model"
    package.mkdir(parents=True, exist_ok=True)
    put(package / "plan.json", plan)
    control = {"schema_version": 1, "model_id": MODEL, "revision": REVISION,
               "source_layout_sha256": inspection.layout_sha256, "config_sha256": CONFIG_SHA,
               "plan_sha256": sha(encoded(plan)), "routed_proof_sha256": ROUTED_PROOF_SHA,
               "rope_record_sha256": sha(table_record_raw), "rope_sha256": ROPE_SHA,
               "resident_pack_bytes": resident_bytes, "expert_pack_bytes": expert_bytes,
               "expert_blocks": 6144, "planned_runtime_payload_bytes": planned,
               "complete_96gib_ledger": False, "numeric_gate_passed": False}
    put(stage / "control.json", control)
    if args.phase == "prepare":
        return control
    if args.phase == "resident":
        result = compile_qwen3_moe_resident_package(contract, inspection, package / "plan.json",
            source, package / "resident", rope_table_path=args.rope / "weight2.bin", rope_table_sha256=ROPE_SHA,
            rope_provenance={"producer": "pinned RotaryEmbedding constructor", "producer_device": "cuda:0",
                "source_sha256": {name: item["sha256"]
                                  for name, item in table_record["environment"]["source_inputs"].items()},
                "export_receipt_sha256": sha(table_record_raw)}, checkpoint_recipes=16)
        require(result["pack_bytes"] == resident_bytes and len(result["views"]) == 436,
                "complete Resident extent differs")
        return {"phase": "resident", "views": len(result["views"]), "pack_bytes": result["pack_bytes"]}
    if args.phase == "experts":
        manifest = build_physical_manifest(inspection, plan_expert_ownership(inspection, (OWNER,)))
        build = ExecutionBuildContract(compiler_id="mirage.qwen3_moe.fp8.v1",
            package_kind="mirage-expert-execution-package", scope="routed-experts", config_sha256=CONFIG_SHA,
            target_sm="sm_121", kernel_id="qwen3_moe.fp8_routed_expert.v1", kernel_plugin_abi=1,
            quantization_id="qwen3_moe.fp8_e4m3.ue8m0.v1",
            quantization={"method": "fp8", "source_weight_format": "e4m3fn", "source_scale_dtype": "fp32",
                "source_weight_block_size": [128, 128], "final_weight_format": "e4m3fn",
                "final_scale_format": "ue8m0", "final_scale_storage_dtype": "int32",
                "final_scale_values_per_word": 4, "final_scale_layout": "deepgemm-mn-major-packed-ue8m0-v1",
                "activation_scheme": "dynamic", "activation_group_size": 128},
            workspace={"bytes_per_token": proof["workspace_bytes"], "max_tokens": 1,
                "layout_id": "qwen3-grouped-r64-v1", "bounded_native_proof_sha256": ROUTED_PROOF_SHA}, alignment=4096)
        result = compile_execution_package(manifest, source, package / "experts", owner=OWNER,
            experts=tuple(sorted(inspection.expert_resident_bytes)), contract=build,
            compile_block=Qwen3MoeFp8BlockCompiler(contract), checkpoint_blocks=64)
        require(len(result.blocks) == 6144 and result.pack_bytes == expert_bytes, "complete Expert extent differs")
        return {"phase": "experts", "blocks": len(result.blocks), "pack_bytes": result.pack_bytes}
    resident = verify_resident_package(package / "resident")
    expert = verify_execution_package(package / "experts")
    manifest = load_execution_package_manifest(package / "experts")
    require(resident.pack_bytes == resident_bytes and expert.pack_bytes == expert_bytes and len(manifest.blocks) == 6144,
            "cannot publish an incomplete control model")
    index = {"schema_version": 1, "package_kind": "mirage-model-execution-package",
        "compiler_id": "mirage.qwen3-resident-control.v1", "identity": plan["identity"],
        "plan": {"relative_path": "plan.json", "index_sha256": sha(read(package / "plan.json"))},
        "resident": {"relative_path": "resident/index.json", "index_sha256": sha(read(package / "resident/index.json"))},
        "experts": [{"owner": OWNER, "relative_path": "experts/index.json", "index_sha256": sha(read(package / "experts/index.json"))}],
        "totals": {"resident_pack_bytes": resident.pack_bytes, "expert_pack_bytes": expert.pack_bytes,
                   "expert_blocks": len(manifest.blocks), "expert_packages": 1}}
    put(package / "model.index.json", index)
    verified = verify_model_package(package)
    if not (stage / "binding.json").exists():
        bind_model_package(package, stage / "binding.json", expected_model_index_sha256=verified.model_index_sha256)
    activation = {"schema_version": 1, "runtime_abi": "mirage-model-runtime-v1", "target": plan["identity"],
        "model_package_dir": "model", "binding_receipt": "binding.json", "model_index_sha256": verified.model_index_sha256,
        "limits": {"sessions": 1, "positions": 8192, "cuda_uma_ceiling_bytes": CEILING},
        "expert_pools": [{"pool_id": "resident-control", "kernel_id": manifest.kernel_id,
                          "quantization_id": manifest.quantization_id, "slots": 6144, "demand_slots": 8,
                          "prewarm_blocks": 6144}],
        # Existing activation admits the entire prewarm batch against this
        # bound. direct-pread remains synchronous; this is not 6144-way I/O.
        "io": {"mode": "direct-pread", "queue_depth": 6144, "register_files": False, "register_buffers": "disabled"},
        "integrity": {"activation": "verified-model-binding", "fault": "retained-fd"}}
    put(stage / "activation.json", activation)
    admitted = validate_model_activation(load_model_activation_manifest(stage / "activation.json"))
    result = {"verification": verified.to_dict(), "activation": admitted.to_dict(),
              "model_executed": False, "numeric_comparison_passed": False}
    put(stage / "publication.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-source", "output", "rope", "routed-proof"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--phase", choices=("prepare", "resident", "experts", "publish"), required=True)
    print(json.dumps(run(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
