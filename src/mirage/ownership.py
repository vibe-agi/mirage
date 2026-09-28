"""Deterministic per-layer Expert ownership planning."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

from .errors import MirageError
from .inspection import ModelInspection
from .model import ExpertKey


@dataclass(frozen=True)
class ExpertAssignment:
    expert: ExpertKey
    resident_bytes: int
    owner: str

    def to_dict(self) -> dict[str, object]:
        return {
            "layer_id": self.expert.layer_id,
            "expert_id": self.expert.expert_id,
            "resident_bytes": self.resident_bytes,
            "owner": self.owner,
        }


@dataclass(frozen=True)
class OwnerSummary:
    owner: str
    experts: int
    resident_bytes: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OwnershipPlan:
    schema_version: int
    model_id: str
    revision: str
    layout_sha256: str
    policy: str
    owners: tuple[OwnerSummary, ...]
    assignments: tuple[ExpertAssignment, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "revision": self.revision,
            "layout_sha256": self.layout_sha256,
            "policy": self.policy,
            "owners": [item.to_dict() for item in self.owners],
            "assignments": [item.to_dict() for item in self.assignments],
        }


def _partition_layer(
    values: list[tuple[ExpertKey, int]], owners: tuple[str, ...]
) -> tuple[ExpertAssignment, ...]:
    total = sum(size for _, size in values)
    assignments: list[ExpertAssignment] = []
    cumulative = 0
    owner_index = 0
    assigned_to_current = 0
    for item_index, (expert, size) in enumerate(values):
        remaining_items = len(values) - item_index
        remaining_owners = len(owners) - owner_index - 1
        if (
            owner_index < len(owners) - 1
            and assigned_to_current
            and (
                cumulative >= total * (owner_index + 1) / len(owners)
                or remaining_items == remaining_owners
            )
        ):
            owner_index += 1
            assigned_to_current = 0
        assignments.append(ExpertAssignment(expert, size, owners[owner_index]))
        cumulative += size
        assigned_to_current += 1
    return tuple(assignments)


def _stripe_layer(
    values: list[tuple[ExpertKey, int]], owners: tuple[str, ...]
) -> tuple[ExpertAssignment, ...]:
    owner_bytes = [0] * len(owners)
    assignments: list[ExpertAssignment] = []
    for expert, size in values:
        owner_index = min(
            range(len(owners)), key=lambda index: (owner_bytes[index], index)
        )
        assignments.append(ExpertAssignment(expert, size, owners[owner_index]))
        owner_bytes[owner_index] += size
    return tuple(assignments)


def plan_expert_ownership(
    inspection: ModelInspection,
    owners: tuple[str, ...],
    *,
    policy: str = "contiguous",
) -> OwnershipPlan:
    """Assign every layer with a deterministic byte-balanced policy."""
    if not owners or any(not isinstance(owner, str) or not owner for owner in owners):
        raise MirageError("owners must be non-empty strings")
    if len(set(owners)) != len(owners):
        raise MirageError("owners must be unique")
    if not inspection.expert_resident_bytes:
        raise MirageError("inspection contains no main routed Experts")
    if policy not in ("contiguous", "striped"):
        raise MirageError(f"unsupported ownership policy: {policy}")
    by_layer: dict[int, list[tuple[ExpertKey, int]]] = defaultdict(list)
    for expert, size in inspection.expert_resident_bytes.items():
        if size <= 0:
            raise MirageError(f"Expert has non-positive resident bytes: {expert}")
        by_layer[expert.layer_id].append((expert, size))

    assignments: list[ExpertAssignment] = []
    for layer_id in sorted(by_layer):
        layer = sorted(by_layer[layer_id], key=lambda item: item[0].expert_id)
        if len(layer) < len(owners):
            raise MirageError(
                f"layer {layer_id} has fewer Experts than owners: "
                f"{len(layer)} < {len(owners)}"
            )
        partition = _partition_layer if policy == "contiguous" else _stripe_layer
        assignments.extend(partition(layer, owners))

    summaries: list[OwnerSummary] = []
    for owner in owners:
        selected = tuple(item for item in assignments if item.owner == owner)
        summaries.append(
            OwnerSummary(
                owner=owner,
                experts=len(selected),
                resident_bytes=sum(item.resident_bytes for item in selected),
            )
        )
    if {item.expert for item in assignments} != set(inspection.expert_resident_bytes):
        raise MirageError("ownership planner lost or duplicated Expert coordinates")
    return OwnershipPlan(
        schema_version=1,
        model_id=inspection.model_id,
        revision=inspection.revision,
        layout_sha256=inspection.layout_sha256,
        policy=f"{policy}_per_layer_byte_balance",
        owners=tuple(summaries),
        assignments=tuple(assignments),
    )
