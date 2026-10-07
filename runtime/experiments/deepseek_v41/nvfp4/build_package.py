"""Compile and atomically publish one complete DeepSeek NVFP4 rank package."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from mirage.adapters.deepseek_v41_nvfp4 import (
    CONFIG_CANONICAL_SHA256, MODEL_ID, ORIGINAL_INDEX_SHA256,
    QUANTIZATION_METADATA_SHA256, REVISION, SHARD_HEADERS_SHA256,
    DeepseekV41Nvfp4ExpertContract,
)
from mirage.adapters.deepseek_v41_nvfp4_pack import (
    KERNEL_ID, QUANTIZATION_ID, DeepseekV41Nvfp4ExpertBlockCompiler,
    load_nvfp4_kernel_layout,
)
from mirage.adapters.deepseek_fp4 import DeepseekFp4ExpertSource
from mirage.errors import MirageError
from mirage.execution_build import ExecutionBuildContract, compile_execution_package
from mirage.model import ExpertKey
from mirage.physical import load_physical_manifest
from .acquire import _authoritative_files, _verify_pinned_file

CONTROLLER_RECEIPT_SHA256 = "5917ac641a9a36e464b385e29ee862739468b30a189bb95781eddc2b9d87f0ab"
EXPECTED_ROLES = {f"{projection}.{kind}" for projection in ("w1", "w2", "w3")
                  for kind in ("weight", "weight_scale", "weight_scale_2", "input_scale")}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""): digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path, label: str) -> dict[str, object]:
    try: value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc: raise MirageError(f"invalid {label}") from exc
    if not isinstance(value, dict): raise MirageError(f"{label} must be an object")
    return value


def _validate_source(source: Path) -> tuple[dict[str, object], dict[str, object]]:
    receipt = _json(source / "acquisition.json", "source acquisition receipt")
    if (receipt.get("model_id") != MODEL_ID or receipt.get("revision") != REVISION or
            receipt.get("payload_verified") is not True or receipt.get("source_tree") != "task1-pinned"):
        raise MirageError("source receipt is not an authenticated Task 1 pinned acquisition")
    authoritative = _authoritative_files()
    expected_names = {"config.json", "hf_quant_config.json", "model.safetensors.index.json"} | {f"model-{i:05d}-of-00048.safetensors" for i in range(1, 49)}
    entries = receipt.get("files")
    if not isinstance(entries, list) or {item.get("path") for item in entries if isinstance(item, dict)} != expected_names:
        raise MirageError("source receipt does not contain the exact pinned file set")
    for item in entries:
        if not isinstance(item, dict) or item.get("path") not in expected_names: raise MirageError("source receipt file entry is malformed")
        name = str(item["path"]); path = source / name; expected = authoritative.get(name)
        if expected is None or not path.is_file(): raise MirageError(f"pinned source file is missing: {name}")
        _verify_pinned_file(path, name, expected)
        if (item.get("bytes") != expected.get("bytes") or item.get("sha256") != _sha(path) or
                item.get("lfs_oid") != expected.get("lfs_oid")): raise MirageError(f"source receipt is stale or self-authored: {name}")
    gate = _json(source / "task2-gate.json", "Task 2 gate")
    if (gate.get("qualified") is not True or gate.get("task2_commit") != "8310200" or
            gate.get("hardware_runtime_sm") != "sm_121" or gate.get("shard_headers_sha256") != SHARD_HEADERS_SHA256 or
            gate.get("controller_source_receipt_sha256") != CONTROLLER_RECEIPT_SHA256):
        raise MirageError("Task 2 gate is not authenticated to Task 1 evidence")
    return receipt, gate


def _validate_rank_plan(plan: dict[str, object], rank: int, layout_sha256: str) -> None:
    if plan.get("schema_version") != 1 or plan.get("plan_kind") != "mirage-model-execution-plan": raise MirageError("rank plan schema is unsupported")
    identity = plan.get("identity")
    if not isinstance(identity, dict): raise MirageError("rank plan identity is missing")
    required = ("model_id", "revision", "source_layout_sha256", "target_sm", "tokenizer_sha256", "graph_sha256")
    if any(not isinstance(identity.get(key), str) or not identity[key] for key in required): raise MirageError("rank plan identity is incomplete")
    if (identity["model_id"] != MODEL_ID or identity["revision"] != REVISION or identity["source_layout_sha256"] != layout_sha256 or
            identity["target_sm"] != "sm_121" or identity.get("graph_variant") != f"deepseek-v41-flash-text-decode-tp2-rank{rank}" or
            len(identity["tokenizer_sha256"]) != 64 or any(c not in "0123456789abcdef" for c in identity["tokenizer_sha256"])): raise MirageError("rank plan identity does not match requested package")
    graph = {name: plan.get(name) for name in ("buffers", "resident_operands", "nodes", "routed_domains")}
    graph_sha = hashlib.sha256(json.dumps(graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if identity["graph_sha256"] != graph_sha: raise MirageError("rank plan graph digest differs")
    nodes = plan.get("nodes")
    if not isinstance(nodes, list) or not nodes: raise MirageError("rank plan has no nodes")
    if KERNEL_ID not in {node.get("kernel_id") for node in nodes if isinstance(node, dict)}: raise MirageError("rank plan does not select the native NVFP4 kernel")
    domains = plan.get("routed_domains")
    if not isinstance(domains, list) or not any(isinstance(d, dict) and d.get("expert_owner_range") == [rank * 192, 192] for d in domains): raise MirageError("rank plan expert ownership differs from requested rank")


def build_package(source: Path, layout: Path, rank: int, output: Path) -> dict[str, object]:
    if type(rank) is not int or rank not in (0, 1): raise MirageError("rank must be 0 or 1")
    loaded = load_nvfp4_kernel_layout(layout); source = source.expanduser().resolve(); output = output.expanduser().resolve()
    receipt, _ = _validate_source(source)
    physical_path, plan_path = source / "physical-manifest.json", source / "rank-plan.json"
    physical, plan = load_physical_manifest(physical_path), _json(plan_path, "rank plan")
    if (physical.model_id != MODEL_ID or physical.revision != REVISION or physical.layout_sha256 != loaded.layout_sha256 or
            Path(physical.source).expanduser().resolve() != source): raise MirageError("physical manifest does not match validated native source/layout")
    _validate_rank_plan(plan, rank, loaded.layout_sha256)
    by_owner = [block for block in physical.experts if block.owner == f"rank{rank}"]
    if len(physical.experts) != 40 * 384 or len(by_owner) != 40 * 384 // 2: raise MirageError("physical manifest does not contain the complete 40x384 expert grid")
    expected_keys = {ExpertKey(layer, expert) for layer in range(40) for expert in range(384)}
    if {block.expert for block in physical.experts} != expected_keys: raise MirageError("physical manifest expert coordinates are incomplete")
    records: list[DeepseekFp4ExpertSource] = []
    for block in physical.experts:
        roles: set[str] = set()
        for tensor in block.tensors:
            parts = tensor.name.rsplit(".", 2); role = f"{parts[-2]}.{parts[-1]}" if len(parts) == 3 else ""
            if role in roles or role not in EXPECTED_ROLES: raise MirageError(f"physical manifest has invalid expert roles: {block.expert}")
            roles.add(role); records.append(DeepseekFp4ExpertSource(role, block.expert, tensor))
        if roles != EXPECTED_ROLES: raise MirageError(f"physical manifest expert roles are incomplete: {block.expert}")
    contract = DeepseekV41Nvfp4ExpertContract(5120, 2304, 40, 384, 6, 10.0, tuple(records), CONFIG_CANONICAL_SHA256, loaded.layout_sha256, QUANTIZATION_METADATA_SHA256)
    if output.exists(): raise MirageError("refusing to overwrite an existing package")
    output.parent.mkdir(parents=True, exist_ok=True); stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        (stage / "inputs").mkdir(); shutil.copy2(physical_path, stage / "inputs/physical-manifest.json"); shutil.copy2(plan_path, stage / "plan.json")
        identity = {"schema_version": 1, "kind": "deepseek-v41-nvfp4-rank-package", "model_id": MODEL_ID, "revision": REVISION, "tp_rank": rank, "target_sm": "sm_121", "code_arch": loaded.code_arch, "kernel_id": KERNEL_ID, "quantization_id": QUANTIZATION_ID, "layout_sha256": loaded.layout_sha256, "config_sha256": CONFIG_CANONICAL_SHA256, "quantization_metadata_sha256": QUANTIZATION_METADATA_SHA256, "index_sha256": ORIGINAL_INDEX_SHA256, "plan_sha256": _sha(plan_path), "physical_manifest_sha256": _sha(physical_path), "tokenizer_sha256": plan["identity"]["tokenizer_sha256"], "source_receipt_sha256": _sha(source / "acquisition.json"), "gate_sha256": _sha(source / "task2-gate.json")}
        (stage / "package-identity.json").write_text(json.dumps(identity, sort_keys=True, indent=2) + "\n")
        resident_inputs = {"schema_version": 1, "kind": "deepseek-v41-rank-resident-inputs", "model_id": MODEL_ID, "revision": REVISION, "tp_rank": rank, "source_layout_sha256": loaded.layout_sha256, "index_sha256": ORIGINAL_INDEX_SHA256, "operands": plan.get("resident_operands", [])}
        (stage / "inputs/resident-inputs.json").write_text(json.dumps(resident_inputs, sort_keys=True, indent=2) + "\n")
        requested = tuple(sorted(block.expert for block in by_owner))
        build = ExecutionBuildContract("mirage.deepseek_v41.nvfp4.v1", "mirage-expert-execution-package", "routed-experts", CONFIG_CANONICAL_SHA256, "sm_121", KERNEL_ID, 1, QUANTIZATION_ID, {"group_size": 16, "layout_sha256": loaded.layout_sha256}, {"bytes": loaded.scratch_bytes, "max_tokens": 1}, alignment=loaded.alignment)
        result = compile_execution_package(physical, source, stage / "experts", owner=f"rank{rank}", experts=requested, contract=build, compile_block=DeepseekV41Nvfp4ExpertBlockCompiler(contract, loaded))
        memory = {"logical_source_bytes": sum(int(item["bytes"]) for item in receipt["files"]), "stored_block_bytes": result.pack_bytes, "useful_block_bytes": result.data_bytes, "arena_slot_bytes": result.arena_slot_bytes, "layout_slot_bytes": loaded.slot_bytes, "scratch_bytes": loaded.scratch_bytes, "padding_bytes": result.padding_bytes, "host_headroom_bytes": 8 * 1024**3}
        (stage / "memory-receipt.json").write_text(json.dumps(memory, sort_keys=True, indent=2) + "\n"); (stage / "source-receipt.json").write_bytes((source / "acquisition.json").read_bytes())
        (stage / "publication.json").write_text(json.dumps({"atomic": True, "identity_sha256": hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest(), "experts": len(requested)}, sort_keys=True, indent=2) + "\n")
        for path in stage.rglob("*"):
            if path.is_file():
                with path.open("rb") as stream: os.fsync(stream.fileno())
        os.replace(stage, output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True); raise
    return identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--source", type=Path, required=True); parser.add_argument("--layout", type=Path, required=True); parser.add_argument("--rank", type=int, choices=(0, 1), required=True); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); print(json.dumps(build_package(args.source, args.layout, args.rank, args.output), sort_keys=True, indent=2))


if __name__ == "__main__": main()
