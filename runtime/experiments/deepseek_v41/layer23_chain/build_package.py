"""Build the bounded official DeepSeek-V4.1 layer-2 -> layer-3 Package."""

from __future__ import annotations

import argparse
from contextlib import closing
from copy import deepcopy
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
from mirage.model_package import validate_model_plan, verify_model_package, verify_resident_package
from mirage.ownership import plan_expert_ownership
from mirage.package import load_execution_package_manifest, verify_execution_package
from mirage.physical import build_physical_manifest
from mirage.resident_build import ResidentBuildContract, compile_resident_package


SHARDS = {
    "model-00005-of-00048.safetensors": (
        7_405_953_784,
        "4a42dc78698bee6b1a821aa01c9650749ef1f716143751f1cdb815c6400280a9",
    ),
    "model-00006-of-00048.safetensors": (
        7_389_759_032,
        "020a6df51a2853452561d91268a65481f7a7d7954ed47f8e6c9ce69a4a134f77",
    ),
}
ORACLE2_SHA = "7dbf525d727638956d389e8b4154d41a767fb5e18d15ba9295d9a8f09e116c76"
ORACLE3_SHA = "374eb60cdebd5771bbfe519241b2de53ccedda11136c399c0db3a725d7374afa"
EXPERT_BYTES = 2 * 384 * BLOCK_BYTES
ROPE2_VIEW = "resident.layer.2.rope.positions0_1"
ROPE3_VIEW = "resident.layer.3.rope.positions0_1"


def _buffer_name(layer: int, name: str) -> str:
    if layer == 2:
        return {
            "input.hidden": "input.hidden",
            "input.pre_mix": "input.pre_mix",
            "output.hidden": "activation.layer2.output_hidden",
            "output.pre_mix": "activation.layer2.output_pre_mix",
            "state.compressed_kv": "state.layer2.compressed_kv",
            "state.index_topk": "state.layer2.index_topk",
        }.get(name, f"layer2.{name}")
    return {
        "input.hidden": "activation.layer2.output_hidden",
        "input.pre_mix": "activation.layer2.output_pre_mix",
        "output.hidden": "output.hidden",
        "output.pre_mix": "output.pre_mix",
        "output.route_ids": "output.route_ids",
        "state.compressed_kv": "state.layer2.compressed_kv",
        "state.index_topk": "state.layer2.index_topk",
    }.get(name, f"layer3.{name}")


def compile_chain_plan(contract, inspection):
    layer2, recipes2 = compile_plan(
        contract, inspection, layer_id=2, max_positions=2, full_ratio2=True)
    layer3, recipes3 = compile_plan(
        contract, inspection, layer_id=3, max_positions=2, reuse_ratio2=True)

    buffers: list[dict] = []
    by_id: dict[str, dict] = {}
    for layer, plan in ((2, layer2), (3, layer3)):
        for source in plan["buffers"]:
            item = deepcopy(source)
            original = item["buffer_id"]
            item["buffer_id"] = _buffer_name(layer, original)
            if layer == 2 and item["storage"] == "output":
                item["storage"] = "scratch"
                item["initialization"] = "undefined"
            previous = by_id.get(item["buffer_id"])
            if previous is not None:
                for field in ("dtype", "element_bytes", "shape", "element_strides",
                              "bytes", "alignment"):
                    require(previous[field] == item[field],
                            f"layer2/3 shared buffer {field} differs")
                continue
            by_id[item["buffer_id"]] = item
            buffers.append(item)

    nodes: list[dict] = []
    for layer, plan in ((2, layer2), (3, layer3)):
        for ordinal, source in enumerate(plan["nodes"]):
            item = deepcopy(source)
            for field in ("inputs", "outputs", "mutable_state"):
                item[field] = [_buffer_name(layer, name) for name in item[field]]
            if layer == 3 and ordinal == 0:
                item["dependencies"] = [layer2["nodes"][-1]["node_id"]]
            nodes.append(item)

    domains = []
    for layer, plan in ((2, layer2), (3, layer3)):
        for source in plan["routed_domains"]:
            item = deepcopy(source)
            item["route_ids_buffer"] = _buffer_name(layer, item["route_ids_buffer"])
            item["route_weights_buffer"] = _buffer_name(layer, item["route_weights_buffer"])
            domains.append(item)

    outputs = {
        "final_hidden_buffer": "output.hidden",
        "logits_buffer": "output.pre_mix",
        "greedy_token_buffer": "output.route_ids",
    }
    producers: dict[str, int] = {}
    uses = {item["buffer_id"]: [] for item in buffers}
    for ordinal, node in enumerate(nodes):
        for name in node["outputs"]:
            producers[name] = ordinal
        for name in node["inputs"] + node["mutable_state"]:
            uses[name].append(ordinal)
    for name in outputs.values():
        uses[name].append(len(nodes))
    for item in buffers:
        name = item["buffer_id"]
        item["live_from"] = 0 if item["storage"] in {"input", "session-state"} else producers[name]
        item["live_through"] = max([item["live_from"], *uses[name]])

    views = layer2["resident_operands"] + layer3["resident_operands"]
    graph = {"buffers": buffers, "resident_operands": views, "nodes": nodes,
             "routed_domains": domains, "provider_contract": {"tp_world_size": 2}}
    identity = deepcopy(layer2["identity"])
    identity["graph_variant"] = "deepseek-v41-layer2-full-layer3-reuse-chain-exact"
    identity["graph_sha256"] = digest(json.dumps(
        graph, sort_keys=True, separators=(",", ":")).encode())
    plan = {
        "schema_version": 1,
        "plan_kind": layer2["plan_kind"],
        "identity": identity,
        "limits": layer2["limits"],
        "buffers": buffers,
        "resident_operands": views,
        "nodes": nodes,
        "routed_domains": domains,
        "outputs": outputs,
    }
    validation = validate_model_plan(plan)
    require((validation.node_count, validation.routed_domain_count,
             validation.resident_operand_count) == (12, 2, 81),
            "layer2/3 chain Plan closure differs")
    return plan, recipes2 + recipes3


def hash_shard(path: Path, expected_bytes: int, label: str) -> str:
    with closing(BufferedPreadReader(path)) as reader:
        require(reader.identity.size == expected_bytes, f"{label} size differs")
        value = hashlib.sha256()
        for offset in range(0, expected_bytes, 16 * 1024**2):
            value.update(reader.read_exact(
                offset, min(16 * 1024**2, expected_bytes - offset), label))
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
    oracle2 = evidence / "native-layer2-full/oracle"
    oracle3 = evidence / "native-layer3-reuse/oracle"
    require(digest(read(oracle2 / "receipt.json")) == ORACLE2_SHA and
            digest(read(oracle3 / "receipt.json")) == ORACLE3_SHA,
            "layer2/3 Oracle evidence differs")
    ropes = {ROPE2_VIEW: read(oracle2 / "rope_positions0_1_fp32.bin"),
             ROPE3_VIEW: read(oracle3 / "rope_positions0_1_fp32.bin")}
    require(all(len(value) == 512 for value in ropes.values()),
            "layer2/3 RoPE artifacts differ")
    contract = inspect_deepseek_v41(config, inspection)
    plan, recipes = compile_chain_plan(contract, inspection)
    package = stage / "model"
    package.mkdir(parents=True, exist_ok=True)
    put(package / "plan.json", plan)
    control = {
        "schema_version": 1,
        "model_id": MODEL,
        "revision": REVISION,
        "source_layout_sha256": LAYOUT_SHA,
        "source_shards": [
            {"file": name, "bytes": size, "sha256": sha}
            for name, (size, sha) in SHARDS.items()
        ],
        "native_receipt_sha256": NATIVE_RECEIPT_SHA,
        "csa2_mhc_receipt_sha256": CSA2_MHC_RECEIPT_SHA,
        "layer2_oracle_receipt_sha256": ORACLE2_SHA,
        "layer3_oracle_receipt_sha256": ORACLE3_SHA,
        "rope_sha256": {name: digest(value) for name, value in ropes.items()},
        "plan_sha256": digest(encoded(plan)),
        "expert_blocks": 768,
        "expert_pack_bytes": EXPERT_BYTES,
    }
    if args.phase == "prepare":
        for name, (size, sha) in SHARDS.items():
            require(hash_shard(source / name, size, name) == sha,
                    f"official {name} SHA-256 differs")
        put(stage / "control.json", control)
        return control
    require((stage / "control.json").exists() and
            json.loads(read(stage / "control.json")) == control,
            "prepare admission is missing or differs")
    if args.phase == "resident":
        compiler = ResidentCompiler({item.recipe_id: item for item in recipes}, ropes)
        result = compile_resident_package(
            package / "plan.json", inspection, source, package / "resident",
            contract=ResidentBuildContract(
                compiler_id="mirage.deepseek_v41.layer23_chain_resident.v1",
                config_sha256=contract.config_canonical_sha256,
                transform_contract={
                    "source_layout_sha256": LAYOUT_SHA,
                    "transform": "tp2-layer2-full-layer3-reuse-v1",
                    "layer2_oracle_receipt_sha256": ORACLE2_SHA,
                    "layer3_oracle_receipt_sha256": ORACLE3_SHA,
                }),
            recipes=recipes, compile_recipe=compiler, checkpoint_recipes=4)
        require(len(result["views"]) == 81, "layer2/3 Resident view closure differs")
        return {"phase": "resident", "views": 81, "pack_bytes": result["pack_bytes"]}
    if args.phase == "experts":
        physical = build_physical_manifest(
            inspection, plan_expert_ownership(inspection, (OWNER,)))
        build = ExecutionBuildContract(
            compiler_id="mirage.deepseek_v41.fp4_direct.v1",
            package_kind="mirage-expert-execution-package",
            scope="layer2-layer3-routed-experts",
            config_sha256=contract.config_canonical_sha256,
            target_sm="sm_121",
            kernel_id="deepseek_v41.fp4_routed_expert.v1",
            kernel_plugin_abi=1,
            quantization_id="fp4-e2m1-ue8m0-group32-v1",
            quantization={"method": "fp4", "weight": "e2m1-packed",
                          "scale": "e8m0", "group_size": 32,
                          "online_repack": False},
            workspace={"bytes_per_token": ROUTED_WORKSPACE, "max_tokens": 1,
                       "layout_id": "deepseek-v41-layer23-tp2-sequential-v1",
                       "native_receipt_sha256": NATIVE_RECEIPT_SHA},
            alignment=4096)
        keys = tuple(ExpertKey(layer, expert)
                     for layer in (2, 3) for expert in range(384))
        result = compile_execution_package(
            physical, source, package / "experts", owner=OWNER, experts=keys,
            contract=build,
            compile_block=DeepseekV41Fp4ExpertBlockCompiler(contract.expert),
            checkpoint_blocks=16)
        require(len(result.blocks) == 768 and result.pack_bytes == EXPERT_BYTES,
                "layer2/3 Expert Package closure differs")
        return {"phase": "experts", "blocks": 768, "pack_bytes": result.pack_bytes}

    resident = verify_resident_package(package / "resident")
    experts = verify_execution_package(package / "experts")
    expert_manifest = load_execution_package_manifest(package / "experts")
    require(resident.verified_views == 81 and experts.verified_blocks == 768 and
            experts.pack_bytes == EXPERT_BYTES, "layer2/3 child Package differs")
    index = {
        "schema_version": 1,
        "package_kind": "mirage-model-execution-package",
        "compiler_id": "mirage.deepseek_v41.layer23_chain.v1",
        "identity": plan["identity"],
        "plan": {"relative_path": "plan.json",
                 "index_sha256": digest(read(package / "plan.json"))},
        "resident": {"relative_path": "resident/index.json",
                     "index_sha256": digest(read(package / "resident/index.json"))},
        "experts": [{"owner": OWNER, "relative_path": "experts/index.json",
                     "index_sha256": digest(read(package / "experts/index.json"))}],
        "totals": {"resident_pack_bytes": resident.pack_bytes,
                   "expert_pack_bytes": experts.pack_bytes,
                   "expert_blocks": 768, "expert_packages": 1},
    }
    put(package / "model.index.json", index)
    verified = verify_model_package(package)
    if not (stage / "binding.json").exists():
        bind_model_package(package, stage / "binding.json",
                           expected_model_index_sha256=verified.model_index_sha256)
    activation = {
        "schema_version": 1,
        "runtime_abi": "mirage-model-runtime-v1",
        "target": plan["identity"],
        "model_package_dir": "model",
        "binding_receipt": "binding.json",
        "model_index_sha256": verified.model_index_sha256,
        "limits": {"sessions": 1, "positions": 2,
                   "cuda_uma_ceiling_bytes": 96 * 1024**3},
        "expert_pools": [{"pool_id": "layer23",
                          "kernel_id": expert_manifest.kernel_id,
                          "quantization_id": expert_manifest.quantization_id,
                          "slots": 24, "demand_slots": 1,
                          "prewarm_blocks": 0}],
        "io": {"mode": "direct-pread", "queue_depth": 24,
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
    parser.add_argument("--phase", choices=("prepare", "resident", "experts", "publish"),
                        required=True)
    print(json.dumps(run(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
