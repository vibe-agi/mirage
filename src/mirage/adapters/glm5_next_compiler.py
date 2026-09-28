"""Offline compiler for the first GLM FP8 Expert execution-package ABI."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from ..errors import MirageError
from ..inspection import ModelInspection, TensorRecord
from ..io_reader import BufferedPreadReader
from ..model import ExpertKey
from ..package import (
    ExecutionExpertBlock,
    ExecutionPackageManifest,
    ExecutionTensorView,
    RouterImageManifest,
    SourceTensorIdentity,
    contiguous_element_strides,
)
from ..physical import (
    ExpertBlock,
    MaterializationRange,
    PhysicalManifest,
    ShardSummary,
)

_COMPILER_ID = "mirage-glm-fp8-expert-compiler-v1"
_PACKAGE_KIND = "mirage-expert-execution-pilot"
_SOURCE_SUFFIXES = {
    "gate_weight": ".gate_proj.weight",
    "up_weight": ".up_proj.weight",
    "down_weight": ".down_proj.weight",
    "gate_scale": ".gate_proj.weight_scale_inv",
    "up_scale": ".up_proj.weight_scale_inv",
    "down_scale": ".down_proj.weight_scale_inv",
}


@dataclass(frozen=True)
class _GlmFp8Spec:
    hidden_size: int
    intermediate_size: int
    routed_experts: int
    block_n: int
    block_k: int

    @property
    def gate_shape(self) -> tuple[int, int]:
        return self.intermediate_size, self.hidden_size

    @property
    def down_shape(self) -> tuple[int, int]:
        return self.hidden_size, self.intermediate_size

    @property
    def gate_scale_shape(self) -> tuple[int, int]:
        return (
            (self.intermediate_size + self.block_n - 1) // self.block_n,
            (self.hidden_size + self.block_k - 1) // self.block_k,
        )

    @property
    def down_scale_shape(self) -> tuple[int, int]:
        return (
            (self.hidden_size + self.block_n - 1) // self.block_n,
            (self.intermediate_size + self.block_k - 1) // self.block_k,
        )


@dataclass(frozen=True)
class _ExecutionBuildReceipt:
    compiler_id: str
    model_id: str
    revision: str
    source_layout_sha256: str
    source_manifest_sha256: str
    config_sha256: str
    owner: str
    target_sm: str
    kernel_abi: str
    scope: str
    alignment: int
    pack_gap_bytes: int
    experts_sha256: str
    completed_blocks: int
    pack_bytes: int
    data_bytes: int
    padding_bytes: int

    def to_dict(self) -> dict[str, object]:
        return {"schema_version": 1, **asdict(self)}


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _load_spec(source_root: Path) -> tuple[_GlmFp8Spec, str]:
    config_path = source_root / "config.json"
    try:
        payload = config_path.read_bytes()
        config = json.loads(payload)
    except FileNotFoundError as exc:
        raise MirageError(f"Target config is missing: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid Target config: {exc.msg}") from exc
    if not isinstance(config, dict):
        raise MirageError("Target config must be an object")
    text = config.get("text_config", config)
    quant = config.get("quantization_config")
    if not isinstance(text, dict) or not isinstance(quant, dict):
        raise MirageError("GLM FP8 compiler requires text and quantization configs")
    if quant.get("quant_method") != "fp8":
        raise MirageError("GLM Expert package requires an FP8 Target checkpoint")
    raw_block = quant.get("weight_block_size")
    if (
        not isinstance(raw_block, list)
        or len(raw_block) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in raw_block)
    ):
        raise MirageError("GLM FP8 weight_block_size must contain two positive integers")

    def positive(field: str) -> int:
        value = text.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise MirageError(f"GLM text config {field} must be positive")
        return value

    return (
        _GlmFp8Spec(
            hidden_size=positive("hidden_size"),
            intermediate_size=positive("moe_intermediate_size"),
            routed_experts=positive("n_routed_experts"),
            block_n=raw_block[0],
            block_k=raw_block[1],
        ),
        hashlib.sha256(payload).hexdigest(),
    )


def _router_runtime_config(source_root: Path) -> dict[str, object]:
    try:
        config = json.loads((source_root / "config.json").read_bytes())
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise MirageError(f"cannot load GLM Router config: {exc}") from exc
    text = config.get("text_config", config) if isinstance(config, dict) else None
    if not isinstance(text, dict):
        raise MirageError("GLM Router text config must be an object")
    values = {
        "top_k": text.get("num_experts_per_tok"),
        "routed_scaling_factor": text.get("routed_scaling_factor", 1.0),
        "renormalize": text.get("norm_topk_prob", True),
        "n_group": text.get("n_group", 1),
        "topk_group": text.get("topk_group", 1),
    }
    if (
        isinstance(values["top_k"], bool)
        or not isinstance(values["top_k"], int)
        or values["top_k"] <= 0
        or not isinstance(values["routed_scaling_factor"], (int, float))
        or not isinstance(values["renormalize"], bool)
        or values["n_group"] != 1
        or values["topk_group"] != 1
    ):
        raise MirageError("GLM Router pilot requires valid ungrouped Top-K settings")
    return values


def _source_roles(block: ExpertBlock, spec: _GlmFp8Spec) -> dict[str, TensorRecord]:
    roles: dict[str, TensorRecord] = {}
    for record in block.tensors:
        matches = [role for role, suffix in _SOURCE_SUFFIXES.items() if record.name.endswith(suffix)]
        if len(matches) != 1 or matches[0] in roles:
            raise MirageError(
                f"Expert {block.expert} has unknown or duplicate tensor: {record.name}"
            )
        roles[matches[0]] = record
    if set(roles) != set(_SOURCE_SUFFIXES):
        missing = sorted(set(_SOURCE_SUFFIXES) - set(roles))
        raise MirageError(f"Expert {block.expert} is missing tensor role: {missing[0]}")

    expected = {
        "gate_weight": ("F8_E4M3", spec.gate_shape),
        "up_weight": ("F8_E4M3", spec.gate_shape),
        "down_weight": ("F8_E4M3", spec.down_shape),
        "gate_scale": ("F32", spec.gate_scale_shape),
        "up_scale": ("F32", spec.gate_scale_shape),
        "down_scale": ("F32", spec.down_scale_shape),
    }
    element_bytes = {"F8_E4M3": 1, "F32": 4}
    for role, (dtype, shape) in expected.items():
        record = roles[role]
        required = element_bytes[dtype] * shape[0] * shape[1]
        if record.dtype != dtype or record.shape != shape or record.storage_bytes != required:
            raise MirageError(
                f"Expert {block.expert} {role} does not match kernel ABI: "
                f"dtype={record.dtype} shape={record.shape} bytes={record.storage_bytes}"
            )
    return roles


def _write_json_atomic(path: Path, value: dict[str, object]) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.replace(path)
    _fsync_directory(path.parent)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _load_build_receipt(
    path: Path, expected: _ExecutionBuildReceipt
) -> _ExecutionBuildReceipt:
    try:
        value = json.loads(path.read_bytes())
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise MirageError(f"invalid Execution Build receipt: {exc}") from exc
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise MirageError("Execution Build receipt schema_version must be 1")
    identity_fields = (
        "compiler_id",
        "model_id",
        "revision",
        "source_layout_sha256",
        "source_manifest_sha256",
        "config_sha256",
        "owner",
        "target_sm",
        "kernel_abi",
        "scope",
        "alignment",
        "pack_gap_bytes",
        "experts_sha256",
    )
    for field in identity_fields:
        if value.get(field) != getattr(expected, field):
            raise MirageError(f"Execution Build receipt has stale {field}")
    counters: dict[str, int] = {}
    for field in ("completed_blocks", "pack_bytes", "data_bytes", "padding_bytes"):
        raw = value.get(field)
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise MirageError(f"Execution Build receipt {field} is invalid")
        counters[field] = raw
    return _ExecutionBuildReceipt(
        compiler_id=expected.compiler_id,
        model_id=expected.model_id,
        revision=expected.revision,
        source_layout_sha256=expected.source_layout_sha256,
        source_manifest_sha256=expected.source_manifest_sha256,
        config_sha256=expected.config_sha256,
        owner=expected.owner,
        target_sm=expected.target_sm,
        kernel_abi=expected.kernel_abi,
        scope=expected.scope,
        alignment=expected.alignment,
        pack_gap_bytes=expected.pack_gap_bytes,
        experts_sha256=expected.experts_sha256,
        **counters,
    )


def _hash_prefix(path: Path, length: int) -> hashlib._Hash:
    digest = hashlib.sha256()
    reader = BufferedPreadReader(path)
    try:
        if reader.identity.size < length:
            raise MirageError("Execution Build data is shorter than its receipt")
        offset = 0
        while offset < length:
            payload = reader.read_exact(
                offset,
                min(8 * 1024 * 1024, length - offset),
                "Execution Build durable prefix",
            )
            digest.update(payload)
            offset += len(payload)
    finally:
        reader.close()
    return digest


def _compile_expert_block(
    block: ExpertBlock,
    spec: _GlmFp8Spec,
    shard_readers: dict[str, BufferedPreadReader],
    alignment: int,
) -> tuple[bytes, tuple[ExecutionTensorView, ...], int, int, str]:
    roles = _source_roles(block, spec)
    operands = (
        (
            "w13_weight",
            "F8_E4M3",
            (2 * spec.intermediate_size, spec.hidden_size),
            (roles["gate_weight"], roles["up_weight"]),
        ),
        ("w2_weight", "F8_E4M3", spec.down_shape, (roles["down_weight"],)),
        (
            "w13_weight_scale_inv",
            "F32",
            (2 * spec.gate_scale_shape[0], spec.gate_scale_shape[1]),
            (roles["gate_scale"], roles["up_scale"]),
        ),
        (
            "w2_weight_scale_inv",
            "F32",
            spec.down_scale_shape,
            (roles["down_scale"],),
        ),
    )
    payload = bytearray()
    views: list[ExecutionTensorView] = []
    for role, dtype, shape, source_records in operands:
        view_offset = len(payload)
        tensor_digest = hashlib.sha256()
        sources: list[SourceTensorIdentity] = []
        for record in source_records:
            source_payload = shard_readers[record.shard].read_exact(
                record.offset, record.storage_bytes, record.name
            )
            payload.extend(source_payload)
            tensor_digest.update(source_payload)
            sources.append(
                SourceTensorIdentity(
                    name=record.name,
                    shard=record.shard,
                    offset=record.offset,
                    length=record.storage_bytes,
                    sha256=hashlib.sha256(source_payload).hexdigest(),
                )
            )
        views.append(
            ExecutionTensorView(
                role=role,
                block_offset=view_offset,
                length=len(payload) - view_offset,
                dtype=dtype,
                shape=shape,
                element_strides=contiguous_element_strides(shape),
                sha256=tensor_digest.hexdigest(),
                sources=tuple(sources),
            )
        )
    useful_bytes = len(payload)
    padding_bytes = _align(useful_bytes, alignment) - useful_bytes
    if padding_bytes:
        payload.extend(bytes(padding_bytes))
    encoded = bytes(payload)
    return (
        encoded,
        tuple(views),
        useful_bytes,
        padding_bytes,
        hashlib.sha256(encoded).hexdigest(),
    )


def compile_glm_fp8_expert_package(
    manifest: PhysicalManifest,
    source_root: Path,
    output_dir: Path,
    *,
    owner: str,
    experts: tuple[ExpertKey, ...],
    target_sm: str,
    kernel_abi: str = "glm5-next-fp8-block128-swiglu-w8a8-pilot-v1",
    alignment: int = 4096,
    pack_gap_bytes: int = 0,
    scope: str = "expert-layer-pilot",
    checkpoint_blocks: int = 8,
) -> ExecutionPackageManifest:
    """Compile selected GLM Experts into one-read, fixed-slot execution blocks."""
    if not re.fullmatch(r"sm_[0-9]+[a-z]?", target_sm):
        raise MirageError(f"invalid CUDA target architecture: {target_sm}")
    if not kernel_abi:
        raise MirageError("kernel ABI must not be empty")
    if alignment <= 0 or alignment & (alignment - 1):
        raise MirageError("Execution Package alignment must be a positive power of two")
    if pack_gap_bytes < 0 or pack_gap_bytes % alignment:
        raise MirageError("Execution Package gap must be a non-negative alignment multiple")
    if checkpoint_blocks <= 0:
        raise MirageError("Execution Build checkpoint_blocks must be positive")
    requested = tuple(dict.fromkeys(experts))
    if not requested:
        raise MirageError("Execution Package requires at least one Expert")

    source_root = source_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    data_path = output_dir / "experts.pack"
    partial_path = output_dir / "experts.pack.partial"
    package_path = output_dir / "index.json"
    receipt_path = output_dir / "receipt.json"
    if package_path.exists() and not data_path.exists():
        raise MirageError("Execution Package index exists without final data")
    if (package_path.exists() or data_path.exists()) and not receipt_path.exists():
        raise MirageError(f"Execution Package output already exists: {output_dir}")
    if data_path.exists() and partial_path.exists():
        raise MirageError("Execution Build has both final and partial data files")
    if partial_path.exists() != receipt_path.exists() and not data_path.exists():
        raise MirageError("Execution Build partial data and receipt must coexist")
    spec, config_sha256 = _load_spec(source_root)
    blocks_by_key = {block.expert: block for block in manifest.experts}
    selected: list[ExpertBlock] = []
    for key in requested:
        block = blocks_by_key.get(key)
        if block is None or block.owner != owner:
            raise MirageError(f"Expert is unavailable for owner {owner!r}: {key}")
        _source_roles(block, spec)
        selected.append(block)

    source_manifest_sha256 = _canonical_sha256(manifest.to_dict())
    experts_sha256 = _canonical_sha256(
        [
            {"layer_id": key.layer_id, "expert_id": key.expert_id}
            for key in requested
        ]
    )
    empty_receipt = _ExecutionBuildReceipt(
        compiler_id=_COMPILER_ID,
        model_id=manifest.model_id,
        revision=manifest.revision,
        source_layout_sha256=manifest.layout_sha256,
        source_manifest_sha256=source_manifest_sha256,
        config_sha256=config_sha256,
        owner=owner,
        target_sm=target_sm,
        kernel_abi=kernel_abi,
        scope=scope,
        alignment=alignment,
        pack_gap_bytes=pack_gap_bytes,
        experts_sha256=experts_sha256,
        completed_blocks=0,
        pack_bytes=0,
        data_bytes=0,
        padding_bytes=0,
    )

    shard_sizes = {item.shard: item.file_bytes for item in manifest.shards}
    shard_readers: dict[str, BufferedPreadReader] = {}
    try:
        for shard in sorted({record.shard for block in selected for record in block.tensors}):
            reader = BufferedPreadReader(source_root / shard)
            expected_size = shard_sizes.get(shard)
            if expected_size is None or reader.identity.size != expected_size:
                reader.close()
                raise MirageError(f"source shard size differs for {shard}")
            shard_readers[shard] = reader

        output_dir.mkdir(parents=True, exist_ok=True)
        if receipt_path.exists():
            receipt = _load_build_receipt(receipt_path, empty_receipt)
            if receipt.completed_blocks > len(selected):
                raise MirageError("Execution Build receipt exceeds requested blocks")
            working_path = data_path if data_path.exists() else partial_path
            if data_path.exists() and receipt.completed_blocks != len(selected):
                raise MirageError("final Execution data has an incomplete receipt")
            if working_path.stat().st_size < receipt.pack_bytes:
                raise MirageError("Execution Build data is shorter than its receipt")
            if working_path == partial_path:
                with partial_path.open("r+b") as stream:
                    stream.truncate(receipt.pack_bytes)
            elif working_path.stat().st_size != receipt.pack_bytes:
                raise MirageError("final Execution data size differs from receipt")
            pack_digest = _hash_prefix(working_path, receipt.pack_bytes)
        else:
            output_dir.mkdir(parents=True, exist_ok=True)
            with partial_path.open("xb") as stream:
                stream.flush()
                os.fsync(stream.fileno())
            receipt = empty_receipt
            _write_json_atomic(receipt_path, receipt.to_dict())
            working_path = partial_path
            pack_digest = hashlib.sha256()

        package_blocks: list[ExecutionExpertBlock] = []
        pack_offset = data_bytes = padding_bytes = 0
        slot_bytes: int | None = None
        open_mode = "rb" if working_path == data_path else "r+b"
        with working_path.open(open_mode) as destination:
            for block_index, block in enumerate(selected):
                encoded, views, useful_bytes, trailing, block_sha256 = (
                    _compile_expert_block(block, spec, shard_readers, alignment)
                )
                stored_bytes = len(encoded)
                block_offset = _align(
                    pack_offset + (pack_gap_bytes if block_index else 0), alignment
                )
                leading = block_offset - pack_offset
                if block_index < receipt.completed_blocks:
                    if leading:
                        observed_leading = os.pread(
                            destination.fileno(), leading, pack_offset
                        )
                        if observed_leading != bytes(leading):
                            raise MirageError(
                                "durable Execution Build alignment bytes differ"
                            )
                    observed = os.pread(
                        destination.fileno(), stored_bytes, block_offset
                    )
                    if observed != encoded:
                        raise MirageError(
                            f"durable Execution Block differs for {block.expert}"
                        )
                else:
                    if working_path == data_path:
                        raise MirageError("cannot append to final Execution data")
                    destination.seek(pack_offset)
                    if leading:
                        zeros = bytes(leading)
                        destination.write(zeros)
                        pack_digest.update(zeros)
                    destination.write(encoded)
                    pack_digest.update(encoded)

                if slot_bytes is None:
                    slot_bytes = stored_bytes
                elif slot_bytes != stored_bytes:
                    raise MirageError(
                        "Execution Package produced non-uniform Arena slots"
                    )
                package_blocks.append(
                    ExecutionExpertBlock(
                        expert=block.expert,
                        owner=owner,
                        pack_offset=block_offset,
                        useful_bytes=useful_bytes,
                        stored_bytes=stored_bytes,
                        padding_bytes=trailing,
                        sha256=block_sha256,
                        tensors=views,
                    )
                )
                data_bytes += useful_bytes
                padding_bytes += leading + trailing
                pack_offset = block_offset + stored_bytes
                completed = block_index + 1
                if completed == receipt.completed_blocks and (
                    pack_offset,
                    data_bytes,
                    padding_bytes,
                ) != (
                    receipt.pack_bytes,
                    receipt.data_bytes,
                    receipt.padding_bytes,
                ):
                    raise MirageError("Execution Build receipt byte state differs")
                if block_index >= receipt.completed_blocks and (
                    completed % checkpoint_blocks == 0
                    or completed == len(selected)
                ):
                    destination.flush()
                    os.fsync(destination.fileno())
                    receipt = _ExecutionBuildReceipt(
                        compiler_id=empty_receipt.compiler_id,
                        model_id=empty_receipt.model_id,
                        revision=empty_receipt.revision,
                        source_layout_sha256=empty_receipt.source_layout_sha256,
                        source_manifest_sha256=empty_receipt.source_manifest_sha256,
                        config_sha256=empty_receipt.config_sha256,
                        owner=empty_receipt.owner,
                        target_sm=empty_receipt.target_sm,
                        kernel_abi=empty_receipt.kernel_abi,
                        scope=empty_receipt.scope,
                        alignment=empty_receipt.alignment,
                        pack_gap_bytes=empty_receipt.pack_gap_bytes,
                        experts_sha256=empty_receipt.experts_sha256,
                        completed_blocks=completed,
                        pack_bytes=pack_offset,
                        data_bytes=data_bytes,
                        padding_bytes=padding_bytes,
                    )
                    _write_json_atomic(receipt_path, receipt.to_dict())
            if working_path != data_path:
                destination.flush()
                os.fsync(destination.fileno())
        if working_path != data_path:
            partial_path.replace(data_path)
            _fsync_directory(output_dir)
    finally:
        for reader in shard_readers.values():
            reader.close()

    assert slot_bytes is not None
    input_q_bytes = spec.hidden_size
    input_scale_bytes = (
        (spec.hidden_size + spec.block_k - 1) // spec.block_k
    ) * 4
    activation_bytes = spec.intermediate_size * 4
    activation_q_bytes = spec.intermediate_size
    activation_scale_bytes = (
        (spec.intermediate_size + spec.block_k - 1) // spec.block_k
    ) * 4
    workspace_bytes = _align(
        input_q_bytes
        + input_scale_bytes
        + activation_bytes
        + activation_q_bytes
        + activation_scale_bytes,
        alignment,
    )
    result = ExecutionPackageManifest(
        schema_version=1,
        package_kind=_PACKAGE_KIND,
        scope=scope,
        compiler_id=_COMPILER_ID,
        model_id=manifest.model_id,
        revision=manifest.revision,
        source_layout_sha256=manifest.layout_sha256,
        source_manifest_sha256=source_manifest_sha256,
        config_sha256=config_sha256,
        owner=owner,
        target_sm=target_sm,
        kernel_id=kernel_abi,
        kernel_plugin_abi=1,
        quantization_id="fp8-e4m3-block128-dynamic-w8a8",
        quantization={
            "method": "fp8",
            "format": "e4m3",
            "activation": "dynamic",
            "weight_block_size": [spec.block_n, spec.block_k],
        },
        workspace={
            "max_tokens": 1,
            "layout_id": "dynamic-fp8-grouped-v1",
            "bytes_per_token": workspace_bytes,
            "input_quantized_bytes": input_q_bytes,
            "input_scale_bytes": input_scale_bytes,
            "expert_activation_bytes": activation_bytes,
            "activation_quantized_bytes": activation_q_bytes,
            "activation_scale_bytes": activation_scale_bytes,
        },
        alignment=alignment,
        pack_gap_bytes=pack_gap_bytes,
        arena_slot_bytes=slot_bytes,
        data_bytes=data_bytes,
        padding_bytes=padding_bytes,
        pack_bytes=pack_offset,
        pack_sha256=pack_digest.hexdigest(),
        blocks=tuple(package_blocks),
    )
    _write_json_atomic(package_path, result.to_dict())
    receipt_path.unlink()
    _fsync_directory(output_dir)
    return result


def compile_glm_shared_expert_package(
    inspection: ModelInspection,
    source_root: Path,
    output_dir: Path,
    *,
    layer_id: int,
    target_sm: str,
    alignment: int = 4096,
) -> ExecutionPackageManifest:
    """Compile one always-resident GLM shared Expert through the same operand ABI."""
    marker = f".layers.{layer_id}.mlp.shared_experts."
    records = tuple(
        record
        for record in inspection.tensor_records
        if record.category == "shared_expert" and marker in record.name
    )
    if len(records) != len(_SOURCE_SUFFIXES):
        raise MirageError(
            f"GLM layer {layer_id} must contain one six-tensor shared Expert"
        )
    expert = ExpertKey(layer_id, 0)
    block = ExpertBlock(
        expert=expert,
        owner="resident",
        resident_bytes=sum(record.storage_bytes for record in records),
        tensors=records,
    )
    shard_bytes: dict[str, int] = {}
    for record in records:
        shard_bytes[record.shard] = (
            shard_bytes.get(record.shard, 0) + record.storage_bytes
        )
    physical = PhysicalManifest(
        schema_version=1,
        source=inspection.root,
        model_id=inspection.model_id,
        revision=inspection.revision,
        layout_sha256=inspection.layout_sha256,
        ownership_policy="resident_shared_expert",
        resident_bytes=block.resident_bytes,
        auxiliary_bytes=0,
        owners=(
            {
                "owner": "resident",
                "experts": 1,
                "resident_bytes": block.resident_bytes,
            },
        ),
        shards=tuple(
            ShardSummary(
                shard=shard,
                file_bytes=inspection.shard_file_bytes[shard],
                main_expert_bytes=selected_bytes,
                owners=("resident",),
                ranges=sum(record.shard == shard for record in records),
            )
            for shard, selected_bytes in sorted(shard_bytes.items())
        ),
        ranges=tuple(
            MaterializationRange(
                owner="resident",
                shard=record.shard,
                offset=record.offset,
                length=record.storage_bytes,
                tensor_count=1,
            )
            for record in records
        ),
        experts=(block,),
    )
    return compile_glm_fp8_expert_package(
        physical,
        source_root,
        output_dir,
        owner="resident",
        experts=(expert,),
        target_sm=target_sm,
        kernel_abi="glm5-next-fp8-block128-swiglu-w8a8-pilot-v1",
        alignment=alignment,
        scope="resident-shared-expert-pilot",
    )


def compile_glm_router_image(
    inspection: ModelInspection,
    source_root: Path,
    output_dir: Path,
    *,
    layer_id: int,
    target_sm: str,
    kernel_abi: str = "auto",
    alignment: int = 4096,
) -> RouterImageManifest:
    """Compile one resident GLM Router into a fixed CUDA operand image."""
    if layer_id < 0:
        raise MirageError("Router layer must be non-negative")
    if not re.fullmatch(r"sm_[0-9]+[a-z]?", target_sm):
        raise MirageError(f"invalid CUDA target architecture: {target_sm}")
    if alignment <= 0 or alignment & (alignment - 1):
        raise MirageError("Router image alignment must be a positive power of two")
    source_root = source_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    data_path = output_dir / "router.bin"
    partial_path = output_dir / "router.bin.partial"
    index_path = output_dir / "router.json"
    if any(path.exists() for path in (data_path, partial_path, index_path)):
        raise MirageError(f"Router image output already exists: {output_dir}")

    spec, config_sha256 = _load_spec(source_root)
    route_config = _router_runtime_config(source_root)
    marker = f".layers.{layer_id}.mlp.gate"
    weight_matches = [
        item
        for item in inspection.tensor_records
        if item.category == "router" and item.name.endswith(f"{marker}.weight")
    ]
    bias_matches = [
        item
        for item in inspection.tensor_records
        if item.category == "router"
        and item.name.endswith(f"{marker}.e_score_correction_bias")
    ]
    if len(weight_matches) != 1 or len(bias_matches) != 1:
        raise MirageError(f"GLM layer {layer_id} does not have one Router weight/bias")
    weight = weight_matches[0]
    bias = bias_matches[0]
    expected_weight_shape = (spec.routed_experts, spec.hidden_size)
    expected_bias_shape = (spec.routed_experts,)
    storage_bytes = {"BF16": 2, "F32": 4}.get(weight.dtype)
    if storage_bytes is None:
        raise MirageError(f"unsupported GLM Router storage dtype: {weight.dtype}")
    if (
        weight.shape != expected_weight_shape
        or weight.storage_bytes
        != spec.routed_experts * spec.hidden_size * storage_bytes
    ):
        raise MirageError("GLM Router weight does not match the resident kernel ABI")
    if (
        bias.dtype != "F32"
        or bias.shape != expected_bias_shape
        or bias.storage_bytes != spec.routed_experts * 4
    ):
        raise MirageError("GLM Router correction bias does not match the kernel ABI")
    if kernel_abi == "auto":
        storage_name = "bf16" if weight.dtype == "BF16" else "fp32"
        kernel_abi = f"glm-sigmoid-topk-router-{storage_name}-fp32acc-v1"

    readers: dict[str, BufferedPreadReader] = {}
    try:
        for shard in {weight.shard, bias.shard}:
            reader = BufferedPreadReader(source_root / shard)
            expected_size = inspection.shard_file_bytes.get(shard)
            if expected_size is None or reader.identity.size != expected_size:
                reader.close()
                raise MirageError(f"Router source shard size differs for {shard}")
            readers[shard] = reader
        output_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        sources: list[SourceTensorIdentity] = []
        with partial_path.open("xb") as destination:
            for record in (weight, bias):
                payload = readers[record.shard].read_exact(
                    record.offset, record.storage_bytes, record.name
                )
                destination.write(payload)
                digest.update(payload)
                sources.append(
                    SourceTensorIdentity(
                        name=record.name,
                        shard=record.shard,
                        offset=record.offset,
                        length=record.storage_bytes,
                        sha256=hashlib.sha256(payload).hexdigest(),
                    )
                )
            useful_bytes = weight.storage_bytes + bias.storage_bytes
            stored_bytes = _align(useful_bytes, alignment)
            padding = stored_bytes - useful_bytes
            if padding:
                zeros = bytes(padding)
                destination.write(zeros)
                digest.update(zeros)
            destination.flush()
            os.fsync(destination.fileno())
        partial_path.replace(data_path)
    finally:
        for reader in readers.values():
            reader.close()

    result = RouterImageManifest(
        schema_version=1,
        package_kind="mirage-resident-router-pilot",
        model_id=inspection.model_id,
        revision=inspection.revision,
        source_layout_sha256=inspection.layout_sha256,
        config_sha256=config_sha256,
        layer_id=layer_id,
        target_sm=target_sm,
        kernel_abi=kernel_abi,
        hidden_size=spec.hidden_size,
        routed_experts=spec.routed_experts,
        storage_dtype=weight.dtype,
        compute_dtype="F32",
        accumulation_dtype="F32",
        top_k=int(route_config["top_k"]),
        scoring_func="sigmoid",
        renormalize=bool(route_config["renormalize"]),
        routed_scaling_factor=float(route_config["routed_scaling_factor"]),
        weight_offset=0,
        weight_bytes=weight.storage_bytes,
        bias_offset=weight.storage_bytes,
        bias_bytes=bias.storage_bytes,
        stored_bytes=stored_bytes,
        sha256=digest.hexdigest(),
        sources=tuple(sources),
    )
    _write_json_atomic(index_path, result.to_dict())
    return result
