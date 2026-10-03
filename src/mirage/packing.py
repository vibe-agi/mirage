"""Sequential owner pack writer for materializable Expert tensors."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from .errors import MirageError
from .inspection import TensorRecord
from .model import ExpertKey
from .physical import MaterializationRange, PhysicalManifest


@dataclass(frozen=True)
class PackedTensor:
    name: str
    layer_id: int
    expert_id: int
    pack_offset: int
    length: int
    dtype: str
    shape: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["shape"] = list(self.shape)
        return result


@dataclass(frozen=True)
class PackedOwnerManifest:
    schema_version: int
    model_id: str
    revision: str
    layout_sha256: str
    owner: str
    alignment: int
    data_bytes: int
    padding_bytes: int
    pack_bytes: int
    pack_sha256: str
    tensors: tuple[PackedTensor, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "revision": self.revision,
            "layout_sha256": self.layout_sha256,
            "owner": self.owner,
            "alignment": self.alignment,
            "data_bytes": self.data_bytes,
            "padding_bytes": self.padding_bytes,
            "pack_bytes": self.pack_bytes,
            "pack_sha256": self.pack_sha256,
            "tensors": [item.to_dict() for item in self.tensors],
        }


@dataclass(frozen=True)
class _PackReceipt:
    model_id: str
    revision: str
    layout_sha256: str
    owner: str
    alignment: int
    ranges_sha256: str
    completed_ranges: int
    pack_bytes: int
    data_bytes: int
    padding_bytes: int
    durable_prefix_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {"schema_version": 2, **asdict(self)}


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _copy_range(
    source: Path,
    destination,
    item: MaterializationRange,
    digest,
) -> None:
    remaining = item.length
    with source.open("rb") as stream:
        stream.seek(item.offset)
        while remaining:
            chunk = stream.read(min(8 * 1024 * 1024, remaining))
            if not chunk:
                raise MirageError(
                    f"short source read for {item.shard} at offset {item.offset}"
                )
            destination.write(chunk)
            digest.update(chunk)
            remaining -= len(chunk)


def _ranges_sha256(values: tuple[MaterializationRange, ...]) -> str:
    payload = json.dumps(
        [item.to_dict() for item in values],
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _write_json_atomic(path: Path, value: dict[str, object]) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.replace(path)


def _load_receipt(path: Path, expected: _PackReceipt) -> _PackReceipt:
    try:
        value = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid pack receipt: {exc.msg}") from exc
    if isinstance(value, dict) and value.get("schema_version") == 1:
        raise MirageError(
            "pack receipt schema_version 1 cannot authenticate the durable prefix; "
            "rebuild in a new output directory"
        )
    if (
        not isinstance(value, dict)
        or type(value.get("schema_version")) is not int
        or value.get("schema_version") != 2
    ):
        raise MirageError("pack receipt schema_version must be 2")
    identity_fields = (
        "model_id",
        "revision",
        "layout_sha256",
        "owner",
        "alignment",
        "ranges_sha256",
    )
    for field in identity_fields:
        if value.get(field) != getattr(expected, field):
            raise MirageError(f"pack receipt {field} does not match requested pack")
    integers: dict[str, int] = {}
    for field in (
        "completed_ranges",
        "pack_bytes",
        "data_bytes",
        "padding_bytes",
    ):
        raw = value.get(field)
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise MirageError(f"pack receipt {field} must be non-negative integer")
        integers[field] = raw
    durable_prefix_sha256 = value.get("durable_prefix_sha256")
    if (
        not isinstance(durable_prefix_sha256, str)
        or len(durable_prefix_sha256) != 64
        or any(char not in "0123456789abcdefABCDEF" for char in durable_prefix_sha256)
    ):
        raise MirageError(
            "pack receipt durable_prefix_sha256 must be 64 hexadecimal characters"
        )
    return _PackReceipt(
        model_id=expected.model_id,
        revision=expected.revision,
        layout_sha256=expected.layout_sha256,
        owner=expected.owner,
        alignment=expected.alignment,
        ranges_sha256=expected.ranges_sha256,
        durable_prefix_sha256=durable_prefix_sha256.lower(),
        **integers,
    )


def _hash_prefix(path: Path, length: int) -> hashlib._Hash:
    digest = hashlib.sha256()
    remaining = length
    with path.open("rb") as stream:
        while remaining:
            chunk = stream.read(min(8 * 1024 * 1024, remaining))
            if not chunk:
                raise MirageError("partial pack is shorter than its receipt")
            digest.update(chunk)
            remaining -= len(chunk)
    return digest


def _records_for_ranges(
    ranges: tuple[MaterializationRange, ...],
    records_by_shard: dict[str, list[TensorRecord]],
) -> tuple[tuple[TensorRecord, ...], ...]:
    positions: dict[str, int] = defaultdict(int)
    result: list[tuple[TensorRecord, ...]] = []
    for item in ranges:
        records = records_by_shard[item.shard]
        position = positions[item.shard]
        range_end = item.offset + item.length
        selected: list[TensorRecord] = []
        while position < len(records) and records[position].offset < range_end:
            record = records[position]
            if (
                record.offset < item.offset
                or record.offset + record.storage_bytes > range_end
            ):
                raise MirageError(
                    f"tensor is not contained by one owner range: {record.name}"
                )
            if record.expert is None:
                raise MirageError(f"packed tensor has no Expert: {record.name}")
            selected.append(record)
            position += 1
        positions[item.shard] = position
        if len(selected) != item.tensor_count:
            raise MirageError(
                f"range tensor count differs for {item.shard}@{item.offset}: "
                f"{len(selected)} != {item.tensor_count}"
            )
        result.append(tuple(selected))
    if any(
        positions[shard] != len(records) for shard, records in records_by_shard.items()
    ):
        raise MirageError("owner ranges do not cover every selected tensor")
    return tuple(result)


def _state_after_ranges(
    ranges: tuple[MaterializationRange, ...], alignment: int
) -> tuple[int, int, int]:
    pack_bytes = data_bytes = padding_bytes = 0
    for item in ranges:
        aligned = _align(pack_bytes, alignment)
        padding_bytes += aligned - pack_bytes
        pack_bytes = aligned + item.length
        data_bytes += item.length
    return pack_bytes, data_bytes, padding_bytes


def _ranges_for_records(
    owner: str, records: list[TensorRecord]
) -> tuple[MaterializationRange, ...]:
    ranges: list[MaterializationRange] = []
    for record in sorted(records, key=lambda item: (item.shard, item.offset, item.name)):
        if (
            ranges
            and ranges[-1].shard == record.shard
            and ranges[-1].offset + ranges[-1].length == record.offset
        ):
            previous = ranges[-1]
            ranges[-1] = MaterializationRange(
                owner=owner,
                shard=record.shard,
                offset=previous.offset,
                length=previous.length + record.storage_bytes,
                tensor_count=previous.tensor_count + 1,
            )
        else:
            ranges.append(
                MaterializationRange(
                    owner=owner,
                    shard=record.shard,
                    offset=record.offset,
                    length=record.storage_bytes,
                    tensor_count=1,
                )
            )
    return tuple(ranges)


def pack_owner(
    manifest: PhysicalManifest,
    source_root: Path,
    owner: str,
    output_dir: Path,
    *,
    alignment: int = 4096,
    checkpoint_ranges: int = 8,
    experts: Iterable[ExpertKey] | None = None,
) -> PackedOwnerManifest:
    """Pack one owner's Expert ranges and atomically publish its index."""
    if alignment <= 0 or alignment & (alignment - 1):
        raise MirageError("alignment must be a positive power of two")
    if checkpoint_ranges <= 0:
        raise MirageError("checkpoint_ranges must be positive")
    declared_owners = {
        value.get("owner")
        for value in manifest.owners
        if isinstance(value.get("owner"), str)
    }
    if owner not in declared_owners:
        raise MirageError(f"owner is absent from physical manifest: {owner!r}")
    source_root = source_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    pack_path = output_dir / "experts.pack"
    index_path = output_dir / "index.json"
    partial_path = output_dir / "experts.pack.partial"
    receipt_path = output_dir / "receipt.json"
    partial_index = output_dir / "index.json.partial"
    if pack_path.exists() or index_path.exists() or partial_index.exists():
        raise MirageError(f"packing output already exists: {output_dir}")

    requested = None if experts is None else frozenset(experts)
    if requested is not None and not requested:
        raise MirageError("Expert filter must not be empty")
    records_by_shard: dict[str, list[TensorRecord]] = defaultdict(list)
    selected_records = 0
    selected_experts: set[ExpertKey] = set()
    flat_records: list[TensorRecord] = []
    for block in manifest.experts:
        if block.owner != owner:
            continue
        if requested is not None and block.expert not in requested:
            continue
        selected_experts.add(block.expert)
        for record in block.tensors:
            records_by_shard[record.shard].append(record)
            flat_records.append(record)
            selected_records += 1
    if requested is not None and selected_experts != requested:
        missing = sorted(requested - selected_experts)
        raise MirageError(
            f"Expert filter is unavailable for owner {owner!r}: {missing[0]}"
        )
    selected_ranges = (
        tuple(item for item in manifest.ranges if item.owner == owner)
        if requested is None
        else _ranges_for_records(owner, flat_records)
    )
    if not selected_ranges:
        raise MirageError(f"physical manifest has no ranges for owner {owner!r}")
    for records in records_by_shard.values():
        records.sort(key=lambda item: (item.offset, item.name))
    records_per_range = _records_for_ranges(selected_ranges, records_by_shard)
    shard_bytes = {item.shard: item.file_bytes for item in manifest.shards}
    for shard in sorted({item.shard for item in selected_ranges}):
        if shard not in shard_bytes:
            raise MirageError(f"range references unknown shard: {shard}")
        source = source_root / shard
        try:
            actual_file_bytes = source.stat().st_size
        except FileNotFoundError as exc:
            raise MirageError(f"source shard is missing: {source}") from exc
        if actual_file_bytes != shard_bytes[shard]:
            raise MirageError(
                f"source shard size differs for {shard}: "
                f"{actual_file_bytes} != {shard_bytes[shard]}"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    empty_receipt = _PackReceipt(
        model_id=manifest.model_id,
        revision=manifest.revision,
        layout_sha256=manifest.layout_sha256,
        owner=owner,
        alignment=alignment,
        ranges_sha256=_ranges_sha256(selected_ranges),
        completed_ranges=0,
        pack_bytes=0,
        data_bytes=0,
        padding_bytes=0,
        durable_prefix_sha256=hashlib.sha256().hexdigest(),
    )
    if partial_path.exists() != receipt_path.exists():
        raise MirageError(
            "partial pack and receipt must either both exist or be absent"
        )
    if partial_path.exists():
        receipt = _load_receipt(receipt_path, empty_receipt)
        if receipt.completed_ranges > len(selected_ranges):
            raise MirageError("pack receipt completed_ranges exceeds range count")
        expected_state = _state_after_ranges(
            selected_ranges[: receipt.completed_ranges], alignment
        )
        if expected_state != (
            receipt.pack_bytes,
            receipt.data_bytes,
            receipt.padding_bytes,
        ):
            raise MirageError("pack receipt byte accounting is inconsistent")
        if partial_path.stat().st_size < receipt.pack_bytes:
            raise MirageError("partial pack is shorter than its receipt")
        digest = _hash_prefix(partial_path, receipt.pack_bytes)
        if digest.hexdigest() != receipt.durable_prefix_sha256:
            raise MirageError("partial pack durable prefix SHA-256 differs from receipt")
        with partial_path.open("r+b") as stream:
            stream.truncate(receipt.pack_bytes)
    else:
        with partial_path.open("xb") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        receipt = empty_receipt
        _write_json_atomic(receipt_path, receipt.to_dict())
        digest = hashlib.sha256()

    packed_tensors: list[PackedTensor] = []
    pack_offset = 0
    data_bytes = 0
    padding_bytes = 0
    with partial_path.open("r+b") as destination:
        destination.seek(receipt.pack_bytes)
        for range_index, (item, records) in enumerate(
            zip(selected_ranges, records_per_range)
        ):
            aligned_offset = _align(pack_offset, alignment)
            padding = aligned_offset - pack_offset
            if padding and range_index >= receipt.completed_ranges:
                zeros = bytes(padding)
                destination.write(zeros)
                digest.update(zeros)
            padding_bytes += padding
            pack_offset = aligned_offset
            range_pack_offset = pack_offset
            if range_index >= receipt.completed_ranges:
                _copy_range(source_root / item.shard, destination, item, digest)
            for record in records:
                assert record.expert is not None
                packed_tensors.append(
                    PackedTensor(
                        name=record.name,
                        layer_id=record.expert.layer_id,
                        expert_id=record.expert.expert_id,
                        pack_offset=(range_pack_offset + record.offset - item.offset),
                        length=record.storage_bytes,
                        dtype=record.dtype,
                        shape=record.shape,
                    )
                )
            pack_offset += item.length
            data_bytes += item.length
            completed = range_index + 1
            if range_index >= receipt.completed_ranges and (
                completed % checkpoint_ranges == 0 or completed == len(selected_ranges)
            ):
                destination.flush()
                os.fsync(destination.fileno())
                receipt = _PackReceipt(
                    model_id=empty_receipt.model_id,
                    revision=empty_receipt.revision,
                    layout_sha256=empty_receipt.layout_sha256,
                    owner=empty_receipt.owner,
                    alignment=empty_receipt.alignment,
                    ranges_sha256=empty_receipt.ranges_sha256,
                    completed_ranges=completed,
                    pack_bytes=pack_offset,
                    data_bytes=data_bytes,
                    padding_bytes=padding_bytes,
                    durable_prefix_sha256=digest.hexdigest(),
                )
                _write_json_atomic(receipt_path, receipt.to_dict())
        destination.flush()
        os.fsync(destination.fileno())

    if len(packed_tensors) != selected_records:
        raise MirageError(
            f"packed tensor count differs: {len(packed_tensors)} != {selected_records}"
        )
    expected_data_bytes = sum(item.length for item in selected_ranges)
    if data_bytes != expected_data_bytes:
        raise MirageError(
            f"pack data bytes differ: {data_bytes} != {expected_data_bytes}"
        )
    if pack_offset != data_bytes + padding_bytes:
        raise MirageError(
            f"pack size accounting differs: {pack_offset} != "
            f"{data_bytes} + {padding_bytes}"
        )
    partial_path.replace(pack_path)
    result = PackedOwnerManifest(
        schema_version=1,
        model_id=manifest.model_id,
        revision=manifest.revision,
        layout_sha256=manifest.layout_sha256,
        owner=owner,
        alignment=alignment,
        data_bytes=data_bytes,
        padding_bytes=padding_bytes,
        pack_bytes=pack_offset,
        pack_sha256=digest.hexdigest(),
        tensors=tuple(sorted(packed_tensors, key=lambda item: item.name)),
    )
    temporary_index = output_dir / "index.json.partial"
    _write_json_atomic(temporary_index, result.to_dict())
    temporary_index.replace(index_path)
    receipt_path.unlink()
    return result
