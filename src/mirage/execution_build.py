"""Crash-safe, model-independent Offline Build for Expert packages.

Model Adapters compile one logical Expert into final Kernel-native bytes.  This
module owns every generic concern around those bytes: deterministic ordering,
source descriptor retention, alignment, durable recovery, atomic publication,
and independent package verification.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from .errors import MirageError
from .io_reader import BufferedPreadReader
from .model import ExpertKey
from .package import (
    ExecutionExpertBlock,
    ExecutionPackageManifest,
    ExecutionTensorView,
    SourceTensorIdentity,
    load_execution_package_manifest,
    verify_execution_package,
)
from .physical import ExpertBlock, PhysicalManifest
from .source_reader import SourceTensorReader

_EMPTY_SHA256 = hashlib.sha256().hexdigest()
_RECEIPT_FIELDS = frozenset(
    (
        "schema_version",
        "contract_sha256",
        "completed_blocks",
        "pack_bytes",
        "journal_bytes",
        "data_bytes",
        "padding_bytes",
        "arena_slot_bytes",
        "pack_sha256",
        "journal_sha256",
    )
)
_BLOCK_FIELDS = frozenset(
    (
        "layer_id",
        "expert_id",
        "owner",
        "pack_offset",
        "useful_bytes",
        "stored_bytes",
        "padding_bytes",
        "sha256",
        "tensors",
    )
)
_VIEW_FIELDS = frozenset(
    (
        "role",
        "block_offset",
        "length",
        "dtype",
        "shape",
        "element_strides",
        "sha256",
        "sources",
    )
)
_SOURCE_FIELDS = frozenset(("name", "shard", "offset", "length", "sha256"))


@dataclass(frozen=True)
class ExecutionBuildContract:
    """Immutable package and Kernel contract supplied by an Adapter."""

    compiler_id: str
    package_kind: str
    scope: str
    config_sha256: str
    target_sm: str
    kernel_id: str
    kernel_plugin_abi: int
    quantization_id: str
    quantization: dict[str, object]
    workspace: dict[str, object]
    alignment: int = 4096
    pack_gap_bytes: int = 0


@dataclass(frozen=True)
class CompiledExpertPayload:
    """One unpadded Expert image emitted in final online execution layout."""

    payload: bytes
    tensors: tuple[ExecutionTensorView, ...]


class ExpertBlockCompiler(Protocol):
    def __call__(
        self, block: ExpertBlock, source: SourceTensorReader
    ) -> CompiledExpertPayload: ...


@dataclass(frozen=True)
class _BuildReceipt:
    contract_sha256: str
    completed_blocks: int
    pack_bytes: int
    journal_bytes: int
    data_bytes: int
    padding_bytes: int
    arena_slot_bytes: int
    pack_sha256: str
    journal_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {"schema_version": 1, **asdict(self)}


def _integer(value: object, label: str, *, positive: bool = False) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < (1 if positive else 0)
    ):
        raise MirageError(f"Execution Build {label} is invalid")
    return value


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise MirageError(f"Execution Build {label} is invalid")
    return value


def _digest(value: object, label: str) -> str:
    result = _string(value, label)
    if len(result) != 64 or any(
        character not in "0123456789abcdef" for character in result
    ):
        raise MirageError(f"Execution Build {label} is not a lowercase SHA-256")
    return result


def _canonical_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
    except (TypeError, ValueError) as exc:
        raise MirageError(
            f"Execution Build contract is not canonical JSON: {exc}"
        ) from exc


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_json_atomic(path: Path, value: dict[str, object]) -> None:
    payload = (
        json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n"
    ).encode()
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.replace(path)
    _fsync_directory(path.parent)


def _hash_prefix(path: Path, length: int) -> hashlib._Hash:
    result = hashlib.sha256()
    reader = BufferedPreadReader(path)
    try:
        if reader.identity.size < length:
            raise MirageError(
                f"Execution Build file is shorter than receipt: {path.name}"
            )
        offset = 0
        while offset < length:
            payload = reader.read_exact(
                offset,
                min(8 * 1024 * 1024, length - offset),
                f"Execution Build durable {path.name} prefix",
            )
            result.update(payload)
            offset += len(payload)
    finally:
        reader.close()
    return result


def _portable_manifest_value(manifest: PhysicalManifest) -> dict[str, object]:
    value = manifest.to_dict()
    value.pop("source", None)
    return value


def _validate_contract(contract: ExecutionBuildContract) -> None:
    for field in (
        "compiler_id",
        "package_kind",
        "scope",
        "kernel_id",
        "quantization_id",
    ):
        _string(getattr(contract, field), field)
    _digest(contract.config_sha256, "config_sha256")
    if not re.fullmatch(r"sm_[0-9]+[a-z]?", contract.target_sm):
        raise MirageError(f"invalid CUDA target architecture: {contract.target_sm}")
    if contract.kernel_plugin_abi != 1:
        raise MirageError("Execution Build requires Kernel Plugin ABI v1")
    if contract.alignment <= 0 or contract.alignment & (contract.alignment - 1):
        raise MirageError("Execution Build alignment must be a positive power of two")
    if contract.pack_gap_bytes < 0 or contract.pack_gap_bytes % contract.alignment:
        raise MirageError("Execution Build gap must be an alignment multiple")
    if not isinstance(contract.quantization, dict) or not isinstance(
        contract.workspace, dict
    ):
        raise MirageError("Execution Build quantization/workspace must be objects")
    bytes_per_token = contract.workspace.get("bytes_per_token")
    max_tokens = contract.workspace.get("max_tokens")
    _integer(bytes_per_token, "workspace.bytes_per_token")
    _integer(max_tokens, "workspace.max_tokens", positive=True)
    _canonical_bytes(contract.quantization)
    _canonical_bytes(contract.workspace)


def _build_identity(
    manifest: PhysicalManifest,
    contract: ExecutionBuildContract,
    owner: str,
    experts: tuple[ExpertKey, ...],
) -> tuple[str, str]:
    source_manifest_sha256 = _canonical_sha256(_portable_manifest_value(manifest))
    identity = {
        "schema_version": 1,
        "model_id": manifest.model_id,
        "revision": manifest.revision,
        "source_layout_sha256": manifest.layout_sha256,
        "source_manifest_sha256": source_manifest_sha256,
        "owner": owner,
        "experts": [
            {"layer_id": item.layer_id, "expert_id": item.expert_id} for item in experts
        ],
        "contract": asdict(contract),
    }
    return source_manifest_sha256, _canonical_sha256(identity)


def _validate_compiled_payload(
    block: ExpertBlock, compiled: CompiledExpertPayload
) -> None:
    if not isinstance(compiled.payload, bytes) or not compiled.payload:
        raise MirageError(f"Adapter emitted an empty/non-bytes Expert: {block.expert}")
    if not compiled.tensors:
        raise MirageError(f"Adapter emitted no tensor views: {block.expert}")
    roles: set[str] = set()
    ranges: list[tuple[int, int]] = []
    for index, view in enumerate(compiled.tensors):
        label = f"Adapter Expert {block.expert} tensors[{index}]"
        if not view.role or view.role in roles or not view.dtype:
            raise MirageError(f"{label} has an invalid/duplicate role or dtype")
        roles.add(view.role)
        if (
            view.block_offset < 0
            or view.length <= 0
            or view.block_offset + view.length > len(compiled.payload)
        ):
            raise MirageError(f"{label} range is invalid")
        if (
            not view.shape
            or len(view.shape) > 4
            or len(view.element_strides) != len(view.shape)
            or any(extent <= 0 for extent in view.shape)
            or any(
                stride <= 0 or stride > (1 << 63) - 1 for stride in view.element_strides
            )
        ):
            raise MirageError(f"{label} shape/strides are invalid")
        payload = compiled.payload[view.block_offset : view.block_offset + view.length]
        if hashlib.sha256(payload).hexdigest() != _digest(
            view.sha256, f"{label}.sha256"
        ):
            raise MirageError(f"{label} digest differs from emitted bytes")
        if not view.sources:
            raise MirageError(f"{label} has no source provenance")
        for source in view.sources:
            _string(source.name, f"{label}.source.name")
            _string(source.shard, f"{label}.source.shard")
            _integer(source.offset, f"{label}.source.offset")
            _integer(source.length, f"{label}.source.length", positive=True)
            _digest(source.sha256, f"{label}.source.sha256")
        ranges.append((view.block_offset, view.block_offset + view.length))
    ranges.sort()
    if ranges[0][0] != 0 or ranges[-1][1] != len(compiled.payload):
        raise MirageError(f"Adapter Expert {block.expert} views do not cover payload")
    if any(left[1] != right[0] for left, right in zip(ranges, ranges[1:])):
        raise MirageError(f"Adapter Expert {block.expert} views overlap or have gaps")


def _parse_source(value: object, label: str) -> SourceTensorIdentity:
    if not isinstance(value, dict) or frozenset(value) != _SOURCE_FIELDS:
        raise MirageError(f"Execution Build {label} fields differ")
    return SourceTensorIdentity(
        name=_string(value["name"], f"{label}.name"),
        shard=_string(value["shard"], f"{label}.shard"),
        offset=_integer(value["offset"], f"{label}.offset"),
        length=_integer(value["length"], f"{label}.length", positive=True),
        sha256=_digest(value["sha256"], f"{label}.sha256"),
    )


def _parse_journal_block(value: object, label: str) -> ExecutionExpertBlock:
    if not isinstance(value, dict) or frozenset(value) != _BLOCK_FIELDS:
        raise MirageError(f"Execution Build {label} fields differ")
    raw_views = value["tensors"]
    if not isinstance(raw_views, list) or not raw_views:
        raise MirageError(f"Execution Build {label}.tensors is invalid")
    views: list[ExecutionTensorView] = []
    for index, raw in enumerate(raw_views):
        view_label = f"{label}.tensors[{index}]"
        if not isinstance(raw, dict) or frozenset(raw) != _VIEW_FIELDS:
            raise MirageError(f"Execution Build {view_label} fields differ")
        shape = raw["shape"]
        strides = raw["element_strides"]
        sources = raw["sources"]
        if (
            not isinstance(shape, list)
            or not shape
            or len(shape) > 4
            or any(
                _integer(item, f"{view_label}.shape", positive=True) <= 0
                for item in shape
            )
            or not isinstance(strides, list)
            or len(strides) != len(shape)
            or any(
                _integer(item, f"{view_label}.element_strides", positive=True) <= 0
                for item in strides
            )
            or not isinstance(sources, list)
            or not sources
        ):
            raise MirageError(f"Execution Build {view_label} is invalid")
        views.append(
            ExecutionTensorView(
                role=_string(raw["role"], f"{view_label}.role"),
                block_offset=_integer(
                    raw["block_offset"], f"{view_label}.block_offset"
                ),
                length=_integer(raw["length"], f"{view_label}.length", positive=True),
                dtype=_string(raw["dtype"], f"{view_label}.dtype"),
                shape=tuple(shape),
                element_strides=tuple(strides),
                sha256=_digest(raw["sha256"], f"{view_label}.sha256"),
                sources=tuple(
                    _parse_source(item, f"{view_label}.sources[{source_index}]")
                    for source_index, item in enumerate(sources)
                ),
            )
        )
    return ExecutionExpertBlock(
        expert=ExpertKey(
            _integer(value["layer_id"], f"{label}.layer_id"),
            _integer(value["expert_id"], f"{label}.expert_id"),
        ),
        owner=_string(value["owner"], f"{label}.owner"),
        pack_offset=_integer(value["pack_offset"], f"{label}.pack_offset"),
        useful_bytes=_integer(
            value["useful_bytes"], f"{label}.useful_bytes", positive=True
        ),
        stored_bytes=_integer(
            value["stored_bytes"], f"{label}.stored_bytes", positive=True
        ),
        padding_bytes=_integer(value["padding_bytes"], f"{label}.padding_bytes"),
        sha256=_digest(value["sha256"], f"{label}.sha256"),
        tensors=tuple(views),
    )


def _parse_journal(path: Path, length: int) -> tuple[ExecutionExpertBlock, ...]:
    payload = path.read_bytes()[:length]
    if length and (len(payload) != length or not payload.endswith(b"\n")):
        raise MirageError("Execution Build journal durable prefix is incomplete")
    result: list[ExecutionExpertBlock] = []
    for index, line in enumerate(payload.splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise MirageError(
                f"Execution Build journal line {index} is invalid: {exc.msg}"
            ) from exc
        result.append(_parse_journal_block(value, f"journal[{index}]"))
    return tuple(result)


def _load_receipt(path: Path, contract_sha256: str) -> _BuildReceipt:
    try:
        value = json.loads(path.read_bytes())
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise MirageError(f"invalid Execution Build receipt: {exc}") from exc
    if not isinstance(value, dict) or frozenset(value) != _RECEIPT_FIELDS:
        raise MirageError("Execution Build receipt fields differ from schema v1")
    if value["schema_version"] != 1:
        raise MirageError("Execution Build receipt schema_version must be 1")
    if _digest(value["contract_sha256"], "receipt.contract_sha256") != contract_sha256:
        raise MirageError("Execution Build receipt has a stale contract")
    return _BuildReceipt(
        contract_sha256=contract_sha256,
        completed_blocks=_integer(
            value["completed_blocks"], "receipt.completed_blocks"
        ),
        pack_bytes=_integer(value["pack_bytes"], "receipt.pack_bytes"),
        journal_bytes=_integer(value["journal_bytes"], "receipt.journal_bytes"),
        data_bytes=_integer(value["data_bytes"], "receipt.data_bytes"),
        padding_bytes=_integer(value["padding_bytes"], "receipt.padding_bytes"),
        arena_slot_bytes=_integer(
            value["arena_slot_bytes"], "receipt.arena_slot_bytes"
        ),
        pack_sha256=_digest(value["pack_sha256"], "receipt.pack_sha256"),
        journal_sha256=_digest(value["journal_sha256"], "receipt.journal_sha256"),
    )


def _reconcile_journal(
    blocks: tuple[ExecutionExpertBlock, ...],
    receipt: _BuildReceipt,
    experts: tuple[ExpertKey, ...],
    owner: str,
    alignment: int,
    pack_gap_bytes: int,
) -> None:
    if len(blocks) != receipt.completed_blocks or len(blocks) > len(experts):
        raise MirageError("Execution Build journal count differs from receipt")
    pack_bytes = data_bytes = padding_bytes = 0
    slot_bytes = 0
    for index, block in enumerate(blocks):
        expected_offset = pack_bytes + (pack_gap_bytes if index else 0)
        if (
            block.expert != experts[index]
            or block.owner != owner
            or block.pack_offset != expected_offset
            or block.pack_offset % alignment
            or block.stored_bytes % alignment
            or block.useful_bytes + block.padding_bytes != block.stored_bytes
        ):
            raise MirageError(f"Execution Build journal block {index} differs")
        if slot_bytes and block.stored_bytes != slot_bytes:
            raise MirageError("Execution Build journal has non-uniform slots")
        slot_bytes = block.stored_bytes
        data_bytes += block.useful_bytes
        padding_bytes += (pack_gap_bytes if index else 0) + block.padding_bytes
        pack_bytes = block.pack_offset + block.stored_bytes
    if (
        pack_bytes != receipt.pack_bytes
        or data_bytes != receipt.data_bytes
        or padding_bytes != receipt.padding_bytes
        or slot_bytes != receipt.arena_slot_bytes
    ):
        raise MirageError("Execution Build journal counters differ from receipt")


def _manifest_matches(
    value: ExecutionPackageManifest,
    manifest: PhysicalManifest,
    contract: ExecutionBuildContract,
    source_manifest_sha256: str,
    owner: str,
    experts: tuple[ExpertKey, ...],
) -> bool:
    return (
        value.schema_version == 1
        and value.package_kind == contract.package_kind
        and value.scope == contract.scope
        and value.compiler_id == contract.compiler_id
        and value.model_id == manifest.model_id
        and value.revision == manifest.revision
        and value.source_layout_sha256 == manifest.layout_sha256
        and value.source_manifest_sha256 == source_manifest_sha256
        and value.config_sha256 == contract.config_sha256
        and value.owner == owner
        and value.target_sm == contract.target_sm
        and value.kernel_id == contract.kernel_id
        and value.kernel_plugin_abi == contract.kernel_plugin_abi
        and value.quantization_id == contract.quantization_id
        and _canonical_bytes(value.quantization)
        == _canonical_bytes(contract.quantization)
        and _canonical_bytes(value.workspace) == _canonical_bytes(contract.workspace)
        and value.alignment == contract.alignment
        and value.pack_gap_bytes == contract.pack_gap_bytes
        and tuple(block.expert for block in value.blocks) == experts
    )


def _cleanup_recovery(output_dir: Path, *paths: Path) -> None:
    changed = False
    for path in paths:
        try:
            path.unlink()
            changed = True
        except FileNotFoundError:
            pass
    if changed:
        _fsync_directory(output_dir)


def compile_execution_package(
    manifest: PhysicalManifest,
    source_root: Path,
    output_dir: Path,
    *,
    owner: str,
    experts: tuple[ExpertKey, ...],
    contract: ExecutionBuildContract,
    compile_block: ExpertBlockCompiler,
    checkpoint_blocks: int = 8,
) -> ExecutionPackageManifest:
    """Build or resume one deterministic Expert Execution Package."""
    _validate_contract(contract)
    _string(owner, "owner")
    if checkpoint_blocks <= 0:
        raise MirageError("Execution Build checkpoint_blocks must be positive")
    if len(set(experts)) != len(experts):
        raise MirageError("Execution Build Expert request contains duplicates")
    requested = tuple(sorted(experts))
    if not requested:
        raise MirageError("Execution Build requires at least one Expert")
    by_key = {block.expert: block for block in manifest.experts}
    selected: list[ExpertBlock] = []
    for expert in requested:
        block = by_key.get(expert)
        if block is None or block.owner != owner:
            raise MirageError(f"Expert is unavailable for owner {owner!r}: {expert}")
        selected.append(block)
    selected_blocks = tuple(selected)

    source_manifest_sha256, contract_sha256 = _build_identity(
        manifest, contract, owner, requested
    )
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / "experts.pack"
    partial_path = output_dir / "experts.pack.partial"
    index_path = output_dir / "index.json"
    journal_path = output_dir / "blocks.jsonl.partial"
    receipt_path = output_dir / "receipt.json"

    if index_path.exists() and not data_path.exists():
        raise MirageError("Execution Package index exists without final data")
    if data_path.exists() and partial_path.exists():
        raise MirageError("Execution Build has both final and partial data")
    if index_path.exists() and data_path.exists():
        existing = load_execution_package_manifest(output_dir)
        if not _manifest_matches(
            existing,
            manifest,
            contract,
            source_manifest_sha256,
            owner,
            requested,
        ):
            raise MirageError("existing Execution Package has a different contract")
        _cleanup_recovery(output_dir, journal_path, receipt_path)
        return existing
    if data_path.exists() and not receipt_path.exists():
        raise MirageError("final Execution data exists without recovery receipt")

    if not receipt_path.exists():
        for orphan in (partial_path, journal_path):
            if orphan.exists() and orphan.stat().st_size:
                raise MirageError(
                    f"Execution Build has an unowned non-empty {orphan.name}"
                )
            orphan.unlink(missing_ok=True)
        with partial_path.open("xb") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        with journal_path.open("xb") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        _fsync_directory(output_dir)
        receipt = _BuildReceipt(
            contract_sha256=contract_sha256,
            completed_blocks=0,
            pack_bytes=0,
            journal_bytes=0,
            data_bytes=0,
            padding_bytes=0,
            arena_slot_bytes=0,
            pack_sha256=_EMPTY_SHA256,
            journal_sha256=_EMPTY_SHA256,
        )
        _write_json_atomic(receipt_path, receipt.to_dict())
    else:
        receipt = _load_receipt(receipt_path, contract_sha256)

    if receipt.completed_blocks > len(requested):
        raise MirageError("Execution Build receipt exceeds requested Experts")
    working_path = data_path if data_path.exists() else partial_path
    if not working_path.exists() or not journal_path.exists():
        raise MirageError("Execution Build recovery files are incomplete")
    if data_path.exists() and receipt.completed_blocks != len(requested):
        raise MirageError("final Execution data has an incomplete receipt")
    if working_path.stat().st_size < receipt.pack_bytes:
        raise MirageError("Execution Build data is shorter than receipt")
    if journal_path.stat().st_size < receipt.journal_bytes:
        raise MirageError("Execution Build journal is shorter than receipt")
    if working_path == partial_path:
        with partial_path.open("r+b") as stream:
            stream.truncate(receipt.pack_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        with journal_path.open("r+b") as stream:
            stream.truncate(receipt.journal_bytes)
            stream.flush()
            os.fsync(stream.fileno())
    elif working_path.stat().st_size != receipt.pack_bytes:
        raise MirageError("final Execution data size differs from receipt")
    elif journal_path.stat().st_size != receipt.journal_bytes:
        raise MirageError("final Execution journal size differs from receipt")

    pack_digest = _hash_prefix(working_path, receipt.pack_bytes)
    journal_digest = _hash_prefix(journal_path, receipt.journal_bytes)
    if (
        pack_digest.hexdigest() != receipt.pack_sha256
        or journal_digest.hexdigest() != receipt.journal_sha256
    ):
        raise MirageError("Execution Build durable prefix digest differs")
    package_blocks = list(_parse_journal(journal_path, receipt.journal_bytes))
    _reconcile_journal(
        tuple(package_blocks),
        receipt,
        requested,
        owner,
        contract.alignment,
        contract.pack_gap_bytes,
    )

    pack_bytes = receipt.pack_bytes
    journal_bytes = receipt.journal_bytes
    data_bytes = receipt.data_bytes
    padding_bytes = receipt.padding_bytes
    slot_bytes = receipt.arena_slot_bytes
    durable_completed = receipt.completed_blocks
    if durable_completed < len(selected_blocks):
        if working_path == data_path:
            raise MirageError("final Execution data cannot require more compilation")
        with (
            SourceTensorReader.for_expert_blocks(
                source_root, manifest, selected_blocks
            ) as source,
            partial_path.open("r+b") as destination,
            journal_path.open("r+b") as journal,
        ):
            destination.seek(pack_bytes)
            journal.seek(journal_bytes)
            for index in range(durable_completed, len(selected_blocks)):
                block = selected_blocks[index]
                compiled = compile_block(block, source)
                _validate_compiled_payload(block, compiled)
                trailing = _align(len(compiled.payload), contract.alignment) - len(
                    compiled.payload
                )
                encoded = compiled.payload + bytes(trailing)
                current_slot = len(encoded)
                if slot_bytes and current_slot != slot_bytes:
                    raise MirageError(
                        "Execution Build produced non-uniform Arena slots"
                    )
                slot_bytes = current_slot
                leading = contract.pack_gap_bytes if index else 0
                block_offset = pack_bytes + leading
                if block_offset % contract.alignment:
                    raise MirageError(
                        "Execution Build computed an unaligned block offset"
                    )
                if leading:
                    zeros = bytes(leading)
                    if destination.write(zeros) != len(zeros):
                        raise MirageError("Execution Build short pack-gap write")
                    pack_digest.update(zeros)
                if destination.write(encoded) != len(encoded):
                    raise MirageError("Execution Build short Expert Block write")
                pack_digest.update(encoded)
                built = ExecutionExpertBlock(
                    expert=block.expert,
                    owner=owner,
                    pack_offset=block_offset,
                    useful_bytes=len(compiled.payload),
                    stored_bytes=current_slot,
                    padding_bytes=trailing,
                    sha256=hashlib.sha256(encoded).hexdigest(),
                    tensors=compiled.tensors,
                )
                line = _canonical_bytes(built.to_dict()) + b"\n"
                if journal.write(line) != len(line):
                    raise MirageError("Execution Build short journal write")
                journal_digest.update(line)
                package_blocks.append(built)
                pack_bytes = block_offset + current_slot
                journal_bytes += len(line)
                data_bytes += len(compiled.payload)
                padding_bytes += leading + trailing
                completed = index + 1
                if (
                    completed % checkpoint_blocks == 0
                    or completed == len(selected_blocks)
                ):
                    destination.flush()
                    os.fsync(destination.fileno())
                    journal.flush()
                    os.fsync(journal.fileno())
                    receipt = _BuildReceipt(
                        contract_sha256=contract_sha256,
                        completed_blocks=completed,
                        pack_bytes=pack_bytes,
                        journal_bytes=journal_bytes,
                        data_bytes=data_bytes,
                        padding_bytes=padding_bytes,
                        arena_slot_bytes=slot_bytes,
                        pack_sha256=pack_digest.hexdigest(),
                        journal_sha256=journal_digest.hexdigest(),
                    )
                    _write_json_atomic(receipt_path, receipt.to_dict())
                    durable_completed = completed

    if working_path != data_path:
        partial_path.replace(data_path)
        _fsync_directory(output_dir)
    result = ExecutionPackageManifest(
        schema_version=1,
        package_kind=contract.package_kind,
        scope=contract.scope,
        compiler_id=contract.compiler_id,
        model_id=manifest.model_id,
        revision=manifest.revision,
        source_layout_sha256=manifest.layout_sha256,
        source_manifest_sha256=source_manifest_sha256,
        config_sha256=contract.config_sha256,
        owner=owner,
        target_sm=contract.target_sm,
        kernel_id=contract.kernel_id,
        kernel_plugin_abi=contract.kernel_plugin_abi,
        quantization_id=contract.quantization_id,
        quantization=contract.quantization,
        workspace=contract.workspace,
        alignment=contract.alignment,
        pack_gap_bytes=contract.pack_gap_bytes,
        arena_slot_bytes=slot_bytes,
        data_bytes=data_bytes,
        padding_bytes=padding_bytes,
        pack_bytes=pack_bytes,
        pack_sha256=pack_digest.hexdigest(),
        blocks=tuple(package_blocks),
    )
    _write_json_atomic(index_path, result.to_dict())
    verification = verify_execution_package(output_dir)
    if (
        verification.pack_sha256 != result.pack_sha256
        or verification.pack_bytes != result.pack_bytes
        or verification.verified_blocks != len(requested)
    ):
        raise MirageError("published Execution Package verification differs")
    _cleanup_recovery(output_dir, journal_path, receipt_path)
    return result
