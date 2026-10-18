"""Compile and publish an expert-only DeepSeek NVFP4 rank package.

Use stage.py to compile resident tensors and assemble a complete native stage.
"""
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
    NORMALIZED_INDEX_SHA256, QUANTIZATION_METADATA_SHA256, REVISION,
    SHARD_HEADERS_SHA256, SOURCE_INVENTORY_SHA256, SOURCE_LAYOUT_SHA256,
    _normalized_layout,
    DeepseekV41Nvfp4ExpertContract,
)
from mirage.adapters.deepseek_v41_nvfp4_pack import (
    CODE_ARCH, HARDWARE_SM, KERNEL_ID, MIN_PROJECTION_WORKSPACE_BYTES,
    QUANTIZATION_ID, DeepseekV41Nvfp4ExpertBlockCompiler, load_nvfp4_kernel_layout,
)
from mirage.adapters.deepseek_fp4 import DeepseekFp4ExpertSource
from mirage.errors import MirageError
from mirage.model_composition import Nvfp4SourceLock, verify_source_files, source_receipt, source_receipt_bytes
from mirage.execution_build import ExecutionBuildContract, compile_execution_package
from mirage.model import ExpertKey
from mirage.physical import load_physical_manifest
from .acquire import (
    CONTROLLER_PROVENANCE_SHA256, CONTROLLER_SOURCE_RECEIPT_SHA256,
    SOURCE_METADATA_SHA256, SOURCE_TREE_SHA256, _authoritative_files,
    _validate_controller_gate, _verify_pinned_file,
)

CONTROLLER_RECEIPT_SHA256 = "5917ac641a9a36e464b385e29ee862739468b30a189bb95781eddc2b9d87f0ab"
SOURCE_NORMALIZED_LAYOUT_SHA256 = _normalized_layout(SOURCE_LAYOUT_SHA256, NORMALIZED_INDEX_SHA256)
EXPECTED_ROLES = {f"{projection}.{kind}" for projection in ("w1", "w2", "w3")
                  for kind in ("weight", "weight_scale", "weight_scale_2", "input_scale")}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""): digest.update(chunk)
    return digest.hexdigest()


def _sha_value(value: object) -> str:
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise MirageError("NVFP4 package provenance is not finite JSON") from exc
    return hashlib.sha256(encoded).hexdigest()


def _source_operand_sha256(physical: object) -> str:
    """Digest every source operand descriptor, independent of file receipts."""
    try:
        blocks = physical.experts
    except AttributeError as exc:
        raise MirageError("physical manifest has no source operands") from exc
    value = []
    for block in blocks:
        value.append({
            "layer_id": block.expert.layer_id,
            "expert_id": block.expert.expert_id,
            "owner": block.owner,
            "resident_bytes": block.resident_bytes,
            "tensors": [
                {"name": tensor.name, "shard": tensor.shard,
                 "offset": tensor.offset, "length": tensor.storage_bytes,
                 "dtype": tensor.dtype, "shape": list(tensor.shape)}
                for tensor in block.tensors
            ],
        })
    return _sha_value(value)


def _json(path: Path, label: str) -> dict[str, object]:
    try: value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc: raise MirageError(f"invalid {label}") from exc
    if not isinstance(value, dict): raise MirageError(f"{label} must be an object")
    return value


def _validate_source(source: Path, *, source_lock: Nvfp4SourceLock | None = None) -> tuple[dict[str, object], dict[str, object]]:
    if source_lock is not None:
        verify_source_files(source,source_lock)
        return source_receipt(source_lock), {}
    receipt = _json(source / "acquisition.json", "source acquisition receipt")
    if (receipt.get("model_id") != MODEL_ID or receipt.get("revision") != REVISION or
            receipt.get("payload_verified") is not True or receipt.get("source_tree") != "task1-pinned"
            or receipt.get("controller_provenance_sha256") != CONTROLLER_PROVENANCE_SHA256
            or receipt.get("controller_source_receipt_sha256") != CONTROLLER_SOURCE_RECEIPT_SHA256
            or receipt.get("source_tree_sha256") != SOURCE_TREE_SHA256
            or receipt.get("source_metadata_sha256") != SOURCE_METADATA_SHA256):
        raise MirageError("source receipt is not an authenticated Task 1 pinned acquisition")
    authoritative = _authoritative_files()
    expected_names = {"config.json", "hf_quant_config.json", "model.safetensors.index.json"} | {f"model-{i:05d}-of-00048.safetensors" for i in range(1, 49)}
    entries = receipt.get("files")
    if (not isinstance(entries, list) or len(entries) != len(expected_names) or
            {item.get("path") for item in entries if isinstance(item, dict)} != expected_names):
        raise MirageError("source receipt does not contain the exact pinned file set")
    for item in entries:
        if not isinstance(item, dict) or item.get("path") not in expected_names: raise MirageError("source receipt file entry is malformed")
        name = str(item["path"]); path = source / name; expected = authoritative.get(name)
        if expected is None or not path.is_file(): raise MirageError(f"pinned source file is missing: {name}")
        actual_sha = _verify_pinned_file(path, name, expected)
        expected_sha = expected.get("sha256")
        if (item.get("bytes") != expected.get("bytes") or item.get("sha256") != actual_sha or
                (isinstance(expected_sha, str) and actual_sha != expected_sha) or
                item.get("lfs_oid") != expected.get("lfs_oid")):
            raise MirageError(f"source receipt is stale or self-authored: {name}")
    gate_path = source / "task2-gate.json"
    gate = _validate_controller_gate(_json(gate_path, "Task 2 gate"))
    if (receipt.get("gate_sha256") != _sha(gate_path) or
            receipt.get("controller_provenance_sha256") != CONTROLLER_PROVENANCE_SHA256 or
            receipt.get("source_tree_sha256") != SOURCE_TREE_SHA256 or
            receipt.get("source_metadata_sha256") != SOURCE_METADATA_SHA256):
        raise MirageError("source receipt is not bound to its authenticated Task 2 gate")
    return receipt, gate


def _expected_provider_contract(rank: int) -> dict[str, object]:
    return {
        "execution_topology": "spmd-tp2-ep2-v1", "tp_world_size": 2,
        "tp_rank": rank, "local_heads": 32, "csa2_head_chunk": 16,
        "csa2_launches_per_rank": 2, "local_index_heads": 16,
        "local_o_groups": 4, "vocab_shard": [rank * 64640, 64640],
        "expert_owner_range": [rank * 192, 192],
        "collectives": {
            "embedding": "bf16-all-reduce", "engram_rows": "bf16-all-reduce",
            "index_score": "bf16-all-reduce", "wo_b": "fp32-all-reduce",
            "routed_experts": "fp32-all-reduce", "lm_head": "fp32-all-gather"},
        "engram_row_store": ("verified-random-access-artifact-v1" if rank == 0
                             else "peer-contributes-zero-v1"),
    }


def _validate_rank_plan(plan: dict[str, object], rank: int,
                        source_layout_sha256: str, kernel_layout_sha256: str,
                        physical: object, *, source_lock: Nvfp4SourceLock | None = None,
                        architecture_profile: str | None = None) -> None:
    from mirage.model_composition import NativeSourceLock
    from mirage.adapters.deepseek_v41_composition_profile import (
        resolve_v41_composition_profile, load_native_expert_layout,
    )
    kernel_id, quantization_id = KERNEL_ID, QUANTIZATION_ID
    kernel_description = 'native NVFP4 kernel'
    workspace = MIN_PROJECTION_WORKSPACE_BYTES
    graph_variant = f"deepseek-v41-flash-text-decode-tp2-rank{rank}"
    provider = _expected_provider_contract(rank)
    config_sha = source_lock.config_sha256 if source_lock else CONFIG_CANONICAL_SHA256
    native = type(source_lock) is NativeSourceLock
    if architecture_profile is not None:
        profile = resolve_v41_composition_profile(architecture_profile)
        if (profile.source_format == 'mxfp4') != native:
            raise MirageError("rank plan source/profile format differs")
    if native:
        if architecture_profile is None:
            raise MirageError("native rank plan requires an explicit native architecture profile")
        layout = load_native_expert_layout()
        if kernel_layout_sha256 != layout.layout_sha256:
            raise MirageError("rank plan native layout differs from registered definition")
        kernel_id, quantization_id = layout.kernel_id, layout.quantization_id
        kernel_description = 'native FP4 kernel'
        workspace = layout.workspace_bytes_per_token
        graph_variant = f"deepseek-v41-flash-1017-text-decode-tp2-rank{rank}"
        provider = {**provider, 'attention_profile': profile.attention_profile}
    if plan.get("schema_version") != 1 or plan.get("plan_kind") != "mirage-model-execution-plan": raise MirageError("rank plan schema is unsupported")
    identity = plan.get("identity")
    if not isinstance(identity, dict): raise MirageError("rank plan identity is missing")
    required = ("model_id", "revision", "source_layout_sha256", "target_sm",
                "tokenizer_sha256", "graph_sha256")
    if any(not isinstance(identity.get(key), str) or not identity[key] for key in required): raise MirageError("rank plan identity is incomplete")
    if (identity["model_id"] != (source_lock.model_id if source_lock else MODEL_ID) or identity["revision"] != (source_lock.revision if source_lock else REVISION) or
            identity["source_layout_sha256"] != source_layout_sha256 or
            identity["target_sm"] != "sm_121" or identity.get("graph_variant") != graph_variant or
            len(identity["tokenizer_sha256"]) != 64 or any(c not in "0123456789abcdef" for c in identity["tokenizer_sha256"])): raise MirageError("rank plan identity does not match requested package")
    if source_lock is not None and identity["tokenizer_sha256"] != source_lock.tokenizer_sha256:
        raise MirageError("rank plan tokenizer differs from selected source lock")
    if identity.get("kernel_layout_sha256") not in (None, kernel_layout_sha256):
        raise MirageError("rank plan kernel layout differs from the loaded layout")
    if identity.get("kernel_id") not in (None, kernel_id) or identity.get("quantization_id") not in (None, quantization_id):
        raise MirageError("rank plan native kernel identity differs")
    graph = {name: plan.get(name) for name in ("buffers", "resident_operands", "nodes", "routed_domains")}
    graph_sha = hashlib.sha256(json.dumps(graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    nodes = plan.get("nodes")
    if not isinstance(nodes, list) or not nodes: raise MirageError("rank plan has no nodes")
    if kernel_id not in {node.get("kernel_id") for node in nodes if isinstance(node, dict)}: raise MirageError(f"rank plan does not select the {kernel_description}")
    routed_nodes = [node for node in nodes if isinstance(node, dict) and node.get("node_kind") == "routed-expert"]
    if (len(routed_nodes) != 40 or any(
            node.get("kernel_id") != kernel_id or node.get("kernel_plugin_abi") != 1 or
            node.get("workspace_bytes") != workspace
            for node in routed_nodes)):
        raise MirageError(f"rank plan routed expert nodes do not select the {kernel_description}")
    domains = plan.get("routed_domains")
    if not isinstance(domains, list) or len(domains) != 40:
        raise MirageError("rank plan does not contain all routed domains")
    seen_layers: set[int] = set()
    for domain in domains:
        if not isinstance(domain, dict):
            raise MirageError("rank plan routed domain is malformed")
        layer = domain.get("layer_id")
        if type(layer) is not int or layer in seen_layers or not 0 <= layer < 40:
            raise MirageError("rank plan routed domain layer set differs")
        seen_layers.add(layer)
        expected_node_id = f"layer.{layer}.experts"
        node = next((item for item in routed_nodes if item.get("node_id") == expected_node_id), None)
        if node is None or domain.get("expert_node_id") != expected_node_id:
            raise MirageError("rank plan routed domain node ownership differs")
        if (domain.get("expert_id_start") != 0 or domain.get("expert_count") != 384
                or domain.get("owned_expert_start") != rank * 192
                or domain.get("owned_expert_count") != 192
                or domain.get("expert_kernel_id") != kernel_id
                or domain.get("expert_kernel_plugin_abi") != 1
                or domain.get("quantization_id") != quantization_id
                or domain.get("router_node_id") != f"layer.{layer}.router"):
            raise MirageError("rank plan expert owner range/kernel/quantization differs")
    if seen_layers != set(range(40)):
        raise MirageError("rank plan routed domain layer set is incomplete")
    full_graph = {"config_canonical_sha256": config_sha,
                  "provider_contract": provider, **graph}
    full_sha = hashlib.sha256(json.dumps(full_graph, sort_keys=True,
                                         separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if identity["graph_sha256"] != full_sha:
        raise MirageError("rank plan graph digest differs")
    # The rank plan and physical manifest must describe the same owner set;
    # this catches a plan copied from the other rank even when its graph hash
    # was recomputed.
    by_key = {block.expert: block.owner for block in physical.experts}
    for layer in range(40):
        for expert_id in range(384):
            expected = f"rank{expert_id // 192}"
            if by_key.get(ExpertKey(layer, expert_id)) != expected:
                raise MirageError("physical manifest owner mapping differs from the audited rank policy")


def build_package(source: Path, layout: Path, rank: int, output: Path, *,
                  physical_manifest: Path | None = None,
                  rank_plan: Path | None = None,
                  source_lock: Nvfp4SourceLock | None = None) -> dict[str, object]:
    if type(rank) is not int or rank not in (0, 1): raise MirageError("rank must be 0 or 1")
    if source_lock is not None and type(source_lock) is not Nvfp4SourceLock:
        raise MirageError('NVFP4 expert package requires Nvfp4SourceLock')
    loaded = load_nvfp4_kernel_layout(layout); source = source.expanduser().resolve(); output = output.expanduser().resolve()
    verified = None
    if source_lock is not None:
        from .stage import load_verified_nvfp4_source
        verified = load_verified_nvfp4_source(source,source_lock=source_lock)
        receipt = verified.receipt
    else:
        receipt, _ = _validate_source(source)
    model_id = source_lock.model_id if source_lock else MODEL_ID
    revision = source_lock.revision if source_lock else REVISION
    config_sha = source_lock.config_sha256 if source_lock else CONFIG_CANONICAL_SHA256
    quant_sha = source_lock.quantization_metadata_sha256 if source_lock else QUANTIZATION_METADATA_SHA256
    source_layout = source_lock.normalized_layout_sha256 if source_lock else SOURCE_NORMALIZED_LAYOUT_SHA256
    original_index = source_lock.audit.original_index_sha256 if source_lock else ORIGINAL_INDEX_SHA256
    normalized_index = source_lock.audit.normalized_index_sha256 if source_lock else NORMALIZED_INDEX_SHA256
    inventory_sha = source_lock.audit.inspection_inventory_sha256 if source_lock else SOURCE_INVENTORY_SHA256
    physical_path = physical_manifest if physical_manifest is not None else source / "physical-manifest.json"
    plan_path = rank_plan if rank_plan is not None else source / "rank-plan.json"
    physical, plan = load_physical_manifest(physical_path), _json(plan_path, "rank plan")
    if (physical.model_id != model_id or physical.revision != revision or
            physical.layout_sha256 != source_layout or
            Path(physical.source).expanduser().resolve() != source):
        raise MirageError("physical manifest does not match the pinned source inventory")
    _validate_rank_plan(plan, rank, physical.layout_sha256, loaded.layout_sha256, physical, source_lock=source_lock)
    if verified is not None:
        actual = {t.name:t for t in verified.inspection.tensor_records}
        for block in physical.experts:
            for tensor in block.tensors:
                if actual.get(tensor.name) != tensor:
                    raise MirageError('physical source operand differs from selected locked inventory')
    by_owner = [block for block in physical.experts if block.owner == f"rank{rank}"]
    if len(physical.experts) != 40 * 384 or len(by_owner) != 40 * 384 // 2: raise MirageError("physical manifest does not contain the complete 40x384 expert grid")
    expected_keys = {ExpertKey(layer, expert) for layer in range(40) for expert in range(384)}
    if {block.expert for block in physical.experts} != expected_keys: raise MirageError("physical manifest expert coordinates are incomplete")
    for block in physical.experts:
        expected_owner = f"rank{block.expert.expert_id // 192}"
        if block.owner != expected_owner:
            raise MirageError("physical manifest owner must equal rank == expert_id // 192")
    owner_summaries = {item.get("owner"): item for item in physical.owners}
    if (set(owner_summaries) != {"rank0", "rank1"} or
            any(item.get("experts") != 40 * 192 for item in owner_summaries.values())):
        raise MirageError("physical manifest owner summaries are incomplete")
    records: list[DeepseekFp4ExpertSource] = []
    for block in physical.experts:
        roles: set[str] = set()
        for tensor in block.tensors:
            parts = tensor.name.rsplit(".", 2); role = f"{parts[-2]}.{parts[-1]}" if len(parts) == 3 else ""
            if role in roles or role not in EXPECTED_ROLES: raise MirageError(f"physical manifest has invalid expert roles: {block.expert}")
            roles.add(role); records.append(DeepseekFp4ExpertSource(role, block.expert, tensor))
        if roles != EXPECTED_ROLES: raise MirageError(f"physical manifest expert roles are incomplete: {block.expert}")
    contract = DeepseekV41Nvfp4ExpertContract(
        5120, 2304, 40, 384, 6, 10.0, tuple(records),
        config_sha, physical.layout_sha256,
        quant_sha,
    )
    if output.exists(): raise MirageError("refusing to overwrite an existing package")
    output.parent.mkdir(parents=True, exist_ok=True); stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        source_operand_sha256 = _source_operand_sha256(physical)
        resident_inputs = {"schema_version": 1, "kind": "deepseek-v41-rank-resident-inputs", "model_id": model_id, "revision": revision, "tp_rank": rank, "source_layout_sha256": physical.layout_sha256, "kernel_layout_sha256": loaded.layout_sha256, "index_sha256": original_index, "operands": plan.get("resident_operands", [])}
        resident_inputs_sha256 = _sha_value(resident_inputs)
        toolchain_sha256 = _sha_value({"code_arch": loaded.code_arch,
                                       "hardware_compute_capability": loaded.hardware_compute_capability,
                                       "cutlass_revision": loaded.cutlass_revision,
                                       "kernel_id": KERNEL_ID})
        cutlass_sha256 = hashlib.sha256(loaded.cutlass_revision.encode()).hexdigest()
        authority_sha256 = _sha_value({
            "controller_provenance_sha256": CONTROLLER_PROVENANCE_SHA256,
            "controller_source_receipt_sha256": CONTROLLER_SOURCE_RECEIPT_SHA256,
            "source_tree_sha256": SOURCE_TREE_SHA256,
            "source_metadata_sha256": SOURCE_METADATA_SHA256,
        })
        build_identity_sha256 = _sha_value({"compiler_id": "mirage.deepseek_v41.nvfp4.v1",
                                            "package_schema_version": 1,
                                            "target_sm": HARDWARE_SM,
                                            "kernel_id": KERNEL_ID,
                                            "quantization_id": QUANTIZATION_ID,
                                            "kernel_layout_sha256": loaded.layout_sha256,
                                            "scratch_bytes": loaded.scratch_bytes,
                                            "alignment": loaded.alignment})
        identity = {
            "schema_version": 1, "kind": "deepseek-v41-nvfp4-rank-package",
            "model_id": model_id, "revision": revision, "tp_rank": rank,
            "target_sm": HARDWARE_SM, "code_arch": CODE_ARCH,
            "kernel_id": KERNEL_ID, "quantization_id": QUANTIZATION_ID,
            # Keep layout_sha256 as the historical kernel-layout spelling;
            # source and kernel layout identities are separately bound below.
            "layout_sha256": loaded.layout_sha256,
            "source_layout_sha256": physical.layout_sha256,
            "kernel_layout_sha256": loaded.layout_sha256,
            "config_sha256": config_sha,
            "quantization_metadata_sha256": quant_sha,
            "index_sha256": original_index,
            "original_index_sha256": original_index,
            "normalized_index_sha256": normalized_index,
            "source_inventory_sha256": inventory_sha,
            "source_operand_manifest_sha256": source_operand_sha256,
            "plan_sha256": _sha(plan_path),
            "physical_manifest_sha256": _sha(physical_path),
            "resident_inputs_sha256": resident_inputs_sha256,
            "tokenizer_sha256": plan["identity"]["tokenizer_sha256"],
            "source_receipt_sha256": hashlib.sha256(source_receipt_bytes(source_lock)).hexdigest() if source_lock else _sha(source / "acquisition.json"),
            "gate_sha256": None if source_lock else _sha(source / "task2-gate.json"),
            "controller_provenance_sha256": CONTROLLER_PROVENANCE_SHA256,
            "controller_source_receipt_sha256": CONTROLLER_SOURCE_RECEIPT_SHA256,
            "source_tree_sha256": SOURCE_TREE_SHA256,
            "source_metadata_sha256": SOURCE_METADATA_SHA256,
            "authority_sha256": authority_sha256,
            "build_identity_sha256": build_identity_sha256,
            "toolchain_sha256": toolchain_sha256,
            "cutlass_sha256": cutlass_sha256,
            "cutlass_revision": loaded.cutlass_revision,
        }
        if source_lock is not None:
            for key in ('controller_provenance_sha256','controller_source_receipt_sha256','source_tree_sha256','source_metadata_sha256'):
                identity.pop(key)
            identity.update(source_authority='adopted-local-bytes',source_lock_sha256=source_lock.source_sha256,
                            authority_sha256=source_lock.source_sha256)
        requested = tuple(sorted(block.expert for block in by_owner))
        build = ExecutionBuildContract(
            "mirage.deepseek_v41.nvfp4.v1", "mirage-expert-execution-package",
            "routed-experts", config_sha, HARDWARE_SM, KERNEL_ID, 1,
            QUANTIZATION_ID,
            {"group_size": 16, "layout_sha256": loaded.layout_sha256,
             "source_layout_sha256": physical.layout_sha256},
            {"bytes_per_token": loaded.scratch_bytes, "max_tokens": 1},
            alignment=loaded.alignment,
        )
        _emit_candidate(stage, source=source, physical=physical, physical_path=physical_path,
            plan_path=plan_path, rank=rank, requested=requested, identity=identity,
            resident_inputs=resident_inputs, build=build,
            compiler=DeepseekV41Nvfp4ExpertBlockCompiler(contract, loaded),
            layout_slot_bytes=loaded.slot_bytes, scratch_bytes=loaded.scratch_bytes,
            logical_source_bytes=sum(int(item["bytes"]) for item in receipt["files"]),
            receipt_bytes=source_receipt_bytes(source_lock) if source_lock else (source / "acquisition.json").read_bytes())
        if verified is not None:
            from .stage import _check_files
            _check_files(source,verified.identities)
        os.replace(stage, output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True); raise
    return identity


def _emit_candidate(candidate, *, source, physical, physical_path, plan_path, rank,
                    requested, identity, resident_inputs, build, compiler,
                    layout_slot_bytes, scratch_bytes, logical_source_bytes,
                    receipt_bytes, native=False):
    """Emit shared package bytes; callers own format admission and publication."""
    (candidate / 'inputs').mkdir()
    shutil.copy2(physical_path, candidate / 'inputs/physical-manifest.json')
    shutil.copy2(plan_path, candidate / 'plan.json')
    def put(name, value):
        (candidate / name).write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    put('package-identity.json', identity)
    put('inputs/resident-inputs.json', resident_inputs)
    result = compile_execution_package(physical, source, candidate / 'experts',
        owner=f'rank{rank}', experts=requested, contract=build, compile_block=compiler)
    if result.arena_slot_bytes != layout_slot_bytes:
        raise MirageError('generic publication arena slot differs from loaded layout slot')
    memory = {'logical_source_bytes': logical_source_bytes,
        'stored_block_bytes': result.pack_bytes, 'useful_block_bytes': result.data_bytes,
        'arena_slot_bytes': result.arena_slot_bytes, 'layout_slot_bytes': layout_slot_bytes,
        'scratch_bytes': scratch_bytes, 'padding_bytes': result.padding_bytes}
    if not native:
        memory['host_headroom_bytes'] = 8 * 1024**3
    put('memory-receipt.json', memory)
    (candidate / 'source-receipt.json').write_bytes(receipt_bytes)
    put('publication.json', {'atomic': True, 'identity_sha256': _sha_value(identity),
                             'experts': len(requested)})
    for path in candidate.rglob('*'):
        if path.is_file():
            with path.open('rb') as stream:
                os.fsync(stream.fileno())


def build_composition_experts(source: Path, *, inputs: Path, composition,
                              rank: int, output: Path) -> dict:
    """Compile a registered native base rank without reading its optional patch."""
    from mirage.adapters.deepseek_v41_fp4 import DeepseekV41Fp4ExpertBlockCompiler
    from mirage.adapters.deepseek_v41_native_source import _check_native_exclusions
    from .. import native_package as native
    from . import stage
    stage._check_output_roots(output, source, inputs)
    stage._rank(rank)
    stage._native_profile(composition)
    source, inputs = Path(source).expanduser().resolve(), Path(inputs).expanduser().resolve()
    verified = stage.load_composition_source(source, composition=composition)
    physical, plans, layout, input_identities = stage._load_inputs(
        verified, inputs, composition=composition)
    actual = {t.name: t for t in verified.inspection.tensor_records}
    for block in physical.experts:
        for tensor in block.tensors:
            stage._require(actual.get(tensor.name) == tensor,
                'physical source operand differs from selected locked native inventory')
    identity = native.native_producer_identity(verified, inputs, rank, physical,
        plans[rank], layout, composition=composition)
    requested = tuple(sorted(b.expert for b in physical.experts if b.owner == f'rank{rank}'))
    stage._require(len(requested) == 7680, 'native expert owner closure differs')
    def build(candidate):
        _emit_candidate(candidate, source=source, physical=physical,
            physical_path=inputs / 'physical-manifest.json',
            plan_path=inputs / f'rank{rank}/plan.json', rank=rank, requested=requested,
            identity=identity, resident_inputs=native._resident_inputs(verified, rank, plans[rank], layout),
            build=native.native_execution_contract(verified, layout),
            compiler=DeepseekV41Fp4ExpertBlockCompiler(verified.contract.expert),
            layout_slot_bytes=layout.block_bytes, scratch_bytes=layout.workspace_bytes_per_token,
            logical_source_bytes=sum(f.bytes for f in composition.source.files),
            receipt_bytes=source_receipt_bytes(composition.source), native=True)
        stage._expert_admission(verified, inputs, candidate, rank, physical, plans[rank],
                                layout, composition=composition)
        stage._check_files(inputs, input_identities)
        stage._check_files(source, verified.identities)
        _check_native_exclusions(source)
        return identity
    return stage._publish(output, build)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--source", type=Path, required=True); parser.add_argument("--layout", type=Path, required=True); parser.add_argument("--rank", type=int, choices=(0, 1), required=True); parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-manifest", type=Path)
    parser.add_argument("--rank-plan", type=Path)
    parser.add_argument("--composition-lock",type=Path)
    args = parser.parse_args()
    from mirage.model_composition import load_composition_lock
    source_lock = load_composition_lock(args.composition_lock).source if args.composition_lock else None
    print(json.dumps(build_package(args.source, args.layout, args.rank, args.output,
        physical_manifest=args.physical_manifest, rank_plan=args.rank_plan,source_lock=source_lock), sort_keys=True, indent=2))


if __name__ == "__main__": main()
