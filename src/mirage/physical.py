"""Validated physical tensor manifest for predictive materialization."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from .errors import MirageError
from .inspection import ModelInspection, TensorRecord
from .model import ExpertKey
from .ownership import OwnershipPlan


@dataclass(frozen=True)
class ExpertBlock:
    expert: ExpertKey
    owner: str
    resident_bytes: int
    tensors: tuple[TensorRecord, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "layer_id": self.expert.layer_id,
            "expert_id": self.expert.expert_id,
            "owner": self.owner,
            "resident_bytes": self.resident_bytes,
            "tensors": [
                {
                    "name": item.name,
                    "shard": item.shard,
                    "offset": item.offset,
                    "length": item.storage_bytes,
                    "dtype": item.dtype,
                    "shape": list(item.shape),
                }
                for item in self.tensors
            ],
        }


@dataclass(frozen=True)
class MaterializationRange:
    owner: str
    shard: str
    offset: int
    length: int
    tensor_count: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ShardSummary:
    shard: str
    file_bytes: int
    main_expert_bytes: int
    owners: tuple[str, ...]
    ranges: int

    def to_dict(self) -> dict[str, object]:
        return {
            "shard": self.shard,
            "file_bytes": self.file_bytes,
            "main_expert_bytes": self.main_expert_bytes,
            "owners": list(self.owners),
            "ranges": self.ranges,
        }


@dataclass(frozen=True)
class PhysicalManifest:
    schema_version: int
    source: str
    model_id: str
    revision: str
    layout_sha256: str
    ownership_policy: str
    resident_bytes: int
    auxiliary_bytes: int
    owners: tuple[dict[str, object], ...]
    shards: tuple[ShardSummary, ...]
    ranges: tuple[MaterializationRange, ...]
    experts: tuple[ExpertBlock, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "model_id": self.model_id,
            "revision": self.revision,
            "layout_sha256": self.layout_sha256,
            "ownership_policy": self.ownership_policy,
            "resident_bytes": self.resident_bytes,
            "auxiliary_bytes": self.auxiliary_bytes,
            "owners": list(self.owners),
            "shards": [item.to_dict() for item in self.shards],
            "ranges": [item.to_dict() for item in self.ranges],
            "experts": [item.to_dict() for item in self.experts],
        }


def _manifest_int(value: object, field: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MirageError(f"physical manifest {field} must be an integer")
    if value < (1 if positive else 0):
        qualifier = "positive" if positive else "non-negative"
        raise MirageError(f"physical manifest {field} must be {qualifier}")
    return value


def _manifest_string(value: object, field: str, *, empty: bool = False) -> str:
    if not isinstance(value, str) or (not empty and not value):
        raise MirageError(f"physical manifest {field} must be a string")
    return value


def load_physical_manifest(path: Path) -> PhysicalManifest:
    """Load the portable physical-range contract without inspecting source shards."""
    try:
        value = json.loads(path.expanduser().read_bytes())
    except FileNotFoundError as exc:
        raise MirageError(f"physical manifest is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid physical manifest: {exc.msg}") from exc
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise MirageError("physical manifest schema_version must be 1")

    raw_owners = value.get("owners")
    if not isinstance(raw_owners, list) or not raw_owners:
        raise MirageError("physical manifest owners must be a non-empty array")
    owners: list[dict[str, object]] = []
    for index, raw in enumerate(raw_owners):
        if not isinstance(raw, dict):
            raise MirageError(f"physical manifest owners[{index}] must be an object")
        _manifest_string(raw.get("owner"), f"owners[{index}].owner")
        owners.append(dict(raw))

    raw_shards = value.get("shards")
    if not isinstance(raw_shards, list) or not raw_shards:
        raise MirageError("physical manifest shards must be a non-empty array")
    shards: list[ShardSummary] = []
    for index, raw in enumerate(raw_shards):
        if not isinstance(raw, dict):
            raise MirageError(f"physical manifest shards[{index}] must be an object")
        raw_shard_owners = raw.get("owners")
        if not isinstance(raw_shard_owners, list) or any(
            not isinstance(owner, str) or not owner for owner in raw_shard_owners
        ):
            raise MirageError(
                f"physical manifest shards[{index}].owners must be strings"
            )
        shards.append(
            ShardSummary(
                shard=_manifest_string(raw.get("shard"), f"shards[{index}].shard"),
                file_bytes=_manifest_int(
                    raw.get("file_bytes"), f"shards[{index}].file_bytes", positive=True
                ),
                main_expert_bytes=_manifest_int(
                    raw.get("main_expert_bytes"),
                    f"shards[{index}].main_expert_bytes",
                ),
                owners=tuple(raw_shard_owners),
                ranges=_manifest_int(raw.get("ranges"), f"shards[{index}].ranges"),
            )
        )

    raw_ranges = value.get("ranges")
    if not isinstance(raw_ranges, list) or not raw_ranges:
        raise MirageError("physical manifest ranges must be a non-empty array")
    ranges: list[MaterializationRange] = []
    for index, raw in enumerate(raw_ranges):
        if not isinstance(raw, dict):
            raise MirageError(f"physical manifest ranges[{index}] must be an object")
        ranges.append(
            MaterializationRange(
                owner=_manifest_string(raw.get("owner"), f"ranges[{index}].owner"),
                shard=_manifest_string(raw.get("shard"), f"ranges[{index}].shard"),
                offset=_manifest_int(raw.get("offset"), f"ranges[{index}].offset"),
                length=_manifest_int(
                    raw.get("length"), f"ranges[{index}].length", positive=True
                ),
                tensor_count=_manifest_int(
                    raw.get("tensor_count"),
                    f"ranges[{index}].tensor_count",
                    positive=True,
                ),
            )
        )

    raw_experts = value.get("experts")
    if not isinstance(raw_experts, list) or not raw_experts:
        raise MirageError("physical manifest experts must be a non-empty array")
    experts: list[ExpertBlock] = []
    seen: set[ExpertKey] = set()
    for index, raw in enumerate(raw_experts):
        if not isinstance(raw, dict):
            raise MirageError(f"physical manifest experts[{index}] must be an object")
        expert = ExpertKey(
            _manifest_int(raw.get("layer_id"), f"experts[{index}].layer_id"),
            _manifest_int(raw.get("expert_id"), f"experts[{index}].expert_id"),
        )
        if expert in seen:
            raise MirageError(f"physical manifest has duplicate Expert: {expert}")
        seen.add(expert)
        raw_tensors = raw.get("tensors")
        if not isinstance(raw_tensors, list) or not raw_tensors:
            raise MirageError(
                f"physical manifest experts[{index}].tensors must be non-empty"
            )
        tensors: list[TensorRecord] = []
        for tensor_index, tensor in enumerate(raw_tensors):
            location = f"experts[{index}].tensors[{tensor_index}]"
            if not isinstance(tensor, dict):
                raise MirageError(f"physical manifest {location} must be an object")
            shape = tensor.get("shape")
            if not isinstance(shape, list) or any(
                isinstance(item, bool) or not isinstance(item, int) or item < 0
                for item in shape
            ):
                raise MirageError(f"physical manifest {location}.shape is invalid")
            tensors.append(
                TensorRecord(
                    name=_manifest_string(tensor.get("name"), f"{location}.name"),
                    shard=_manifest_string(tensor.get("shard"), f"{location}.shard"),
                    offset=_manifest_int(tensor.get("offset"), f"{location}.offset"),
                    storage_bytes=_manifest_int(
                        tensor.get("length"), f"{location}.length", positive=True
                    ),
                    dtype=_manifest_string(tensor.get("dtype"), f"{location}.dtype"),
                    shape=tuple(shape),
                    category="routed_expert",
                    expert=expert,
                )
            )
        resident_bytes = _manifest_int(
            raw.get("resident_bytes"),
            f"experts[{index}].resident_bytes",
            positive=True,
        )
        observed_bytes = sum(item.storage_bytes for item in tensors)
        if observed_bytes != resident_bytes:
            raise MirageError(
                f"physical manifest Expert bytes differ for {expert}: "
                f"{observed_bytes} != {resident_bytes}"
            )
        experts.append(
            ExpertBlock(
                expert=expert,
                owner=_manifest_string(raw.get("owner"), f"experts[{index}].owner"),
                resident_bytes=resident_bytes,
                tensors=tuple(tensors),
            )
        )

    return PhysicalManifest(
        schema_version=1,
        source=_manifest_string(value.get("source"), "source"),
        model_id=_manifest_string(value.get("model_id"), "model_id"),
        revision=_manifest_string(value.get("revision"), "revision", empty=True),
        layout_sha256=_manifest_string(value.get("layout_sha256"), "layout_sha256"),
        ownership_policy=_manifest_string(
            value.get("ownership_policy"), "ownership_policy"
        ),
        resident_bytes=_manifest_int(value.get("resident_bytes"), "resident_bytes"),
        auxiliary_bytes=_manifest_int(
            value.get("auxiliary_bytes"), "auxiliary_bytes"
        ),
        owners=tuple(owners),
        shards=tuple(shards),
        ranges=tuple(ranges),
        experts=tuple(experts),
    )


def _validate_tensor_layout(inspection: ModelInspection) -> None:
    by_shard: dict[str, list[TensorRecord]] = defaultdict(list)
    for record in inspection.tensor_records:
        if record.storage_bytes < 0 or record.offset < 0:
            raise MirageError(f"tensor has invalid physical range: {record.name}")
        try:
            shard_bytes = inspection.shard_file_bytes[record.shard]
        except KeyError as exc:
            raise MirageError(
                f"tensor references unknown shard: {record.name}"
            ) from exc
        if record.offset + record.storage_bytes > shard_bytes:
            raise MirageError(f"tensor extends past shard end: {record.name}")
        by_shard[record.shard].append(record)
    for shard, records in by_shard.items():
        previous: TensorRecord | None = None
        for record in sorted(records, key=lambda item: (item.offset, item.name)):
            if (
                previous is not None
                and previous.offset + previous.storage_bytes > record.offset
            ):
                raise MirageError(
                    f"tensor ranges overlap in {shard}: "
                    f"{previous.name} and {record.name}"
                )
            previous = record


def _coalesce_ranges(
    records: list[tuple[str, TensorRecord]],
) -> tuple[MaterializationRange, ...]:
    ranges: list[MaterializationRange] = []
    for owner, record in sorted(
        records,
        key=lambda item: (item[0], item[1].shard, item[1].offset, item[1].name),
    ):
        if (
            ranges
            and ranges[-1].owner == owner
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


def build_physical_manifest(
    inspection: ModelInspection,
    ownership: OwnershipPlan,
) -> PhysicalManifest:
    """Bind validated safetensors ranges to exactly one owner per Expert."""
    metadata_pairs = (
        ("model_id", ownership.model_id, inspection.model_id),
        ("revision", ownership.revision, inspection.revision),
        ("layout_sha256", ownership.layout_sha256, inspection.layout_sha256),
    )
    for field, planned, inspected in metadata_pairs:
        if planned != inspected:
            raise MirageError(
                f"ownership {field} does not match inspection: "
                f"{planned!r} != {inspected!r}"
            )
    _validate_tensor_layout(inspection)

    owner_by_expert: dict[ExpertKey, str] = {}
    planned_bytes: dict[ExpertKey, int] = {}
    for assignment in ownership.assignments:
        if assignment.expert in owner_by_expert:
            raise MirageError(f"duplicate ownership assignment: {assignment.expert}")
        owner_by_expert[assignment.expert] = assignment.owner
        planned_bytes[assignment.expert] = assignment.resident_bytes
    expected_experts = set(inspection.expert_resident_bytes)
    if set(owner_by_expert) != expected_experts:
        raise MirageError("ownership and inspection Expert coordinate sets differ")

    records_by_expert: dict[ExpertKey, list[TensorRecord]] = defaultdict(list)
    for record in inspection.tensor_records:
        if record.category != "routed_expert":
            continue
        if record.expert is None:
            raise MirageError(f"main Expert tensor has no coordinate: {record.name}")
        records_by_expert[record.expert].append(record)
    if set(records_by_expert) != expected_experts:
        raise MirageError("physical tensors and inspection Expert coordinates differ")

    blocks: list[ExpertBlock] = []
    owned_records: list[tuple[str, TensorRecord]] = []
    for expert in sorted(expected_experts):
        records = tuple(
            sorted(
                records_by_expert[expert],
                key=lambda item: (item.shard, item.offset, item.name),
            )
        )
        observed_bytes = sum(item.storage_bytes for item in records)
        expected_bytes = inspection.expert_resident_bytes[expert]
        if observed_bytes != expected_bytes or planned_bytes[expert] != expected_bytes:
            raise MirageError(
                f"Expert byte count mismatch for {expert}: "
                f"records={observed_bytes}, inspection={expected_bytes}, "
                f"ownership={planned_bytes[expert]}"
            )
        owner = owner_by_expert[expert]
        blocks.append(ExpertBlock(expert, owner, expected_bytes, records))
        owned_records.extend((owner, record) for record in records)

    ranges = _coalesce_ranges(owned_records)
    range_bytes = sum(item.length for item in ranges)
    expert_bytes = sum(item.resident_bytes for item in blocks)
    if range_bytes != expert_bytes:
        raise MirageError(
            f"coalesced range bytes differ from Expert bytes: "
            f"{range_bytes} != {expert_bytes}"
        )

    ranges_by_shard: dict[str, list[MaterializationRange]] = defaultdict(list)
    for item in ranges:
        ranges_by_shard[item.shard].append(item)
    shard_summaries: list[ShardSummary] = []
    for shard in sorted(inspection.shard_file_bytes):
        shard_ranges = ranges_by_shard.get(shard, [])
        shard_summaries.append(
            ShardSummary(
                shard=shard,
                file_bytes=inspection.shard_file_bytes[shard],
                main_expert_bytes=sum(item.length for item in shard_ranges),
                owners=tuple(sorted({item.owner for item in shard_ranges})),
                ranges=len(shard_ranges),
            )
        )

    resident_categories = {"router", "shared_expert", "other"}
    auxiliary_categories = {
        "auxiliary_router",
        "auxiliary_expert",
        "auxiliary",
    }
    resident_bytes = sum(
        item.storage_bytes
        for item in inspection.tensor_records
        if item.category in resident_categories
    )
    auxiliary_bytes = sum(
        item.storage_bytes
        for item in inspection.tensor_records
        if item.category in auxiliary_categories
    )
    return PhysicalManifest(
        schema_version=1,
        source=inspection.root,
        model_id=inspection.model_id,
        revision=inspection.revision,
        layout_sha256=inspection.layout_sha256,
        ownership_policy=ownership.policy,
        resident_bytes=resident_bytes,
        auxiliary_bytes=auxiliary_bytes,
        owners=tuple(item.to_dict() for item in ownership.owners),
        shards=tuple(shard_summaries),
        ranges=ranges,
        experts=tuple(blocks),
    )
