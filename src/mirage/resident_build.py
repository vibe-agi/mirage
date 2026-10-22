"""Crash-safe, model-independent Offline Build for Resident packages.

Model Adapters describe ordered source recipes and compile them into the final
operand bytes required by their CUDA Plugins.  This module owns the generic
concerns: exact Plan closure, retained source reads, deterministic placement,
durable-prefix recovery, atomic publication, and independent verification.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from .errors import MirageError
from .inspection import ModelInspection, TensorRecord
from .io_reader import BufferedPreadReader
from .model_package import (
    RESIDENT_PACKAGE_KIND_V1,
    validate_model_plan,
    verify_resident_package,
)
from .source_reader import SourceTensorPayload, SourceTensorReader

_EMPTY_SHA256 = hashlib.sha256().hexdigest()
_U64_MAX = (1 << 64) - 1
_RECEIPT_FIELDS = frozenset(
    (
        "schema_version",
        "contract_sha256",
        "completed_recipes",
        "completed_views",
        "pack_bytes",
        "journal_bytes",
        "data_bytes",
        "padding_bytes",
        "pack_sha256",
        "journal_sha256",
    )
)
_VIEW_FIELDS = frozenset(
    (
        "view_id",
        "offset",
        "length",
        "dtype",
        "element_bytes",
        "shape",
        "element_strides",
        "alignment",
        "sha256",
        "sources",
        "source_set_sha256",
    )
)
_SOURCE_FIELDS = frozenset(("name", "shard", "offset", "length", "sha256"))


@dataclass(frozen=True)
class ResidentBuildContract:
    """Immutable Adapter/compiler facts not already carried by the Plan."""

    compiler_id: str
    config_sha256: str
    transform_contract: dict[str, object]
    alignment: int = 4096


@dataclass(frozen=True)
class ResidentBuildRecipe:
    """Atomic transform over Plan views; derived operands may have no source tensors."""

    recipe_id: str
    transform_id: str
    view_ids: tuple[str, ...]
    sources: tuple[TensorRecord, ...]


@dataclass(frozen=True)
class CompiledResidentView:
    """Final unpadded bytes for one Plan Resident view."""

    view_id: str
    payload: bytes


class ResidentRecipeCompiler(Protocol):
    def __call__(
        self,
        recipe: ResidentBuildRecipe,
        sources: tuple[SourceTensorPayload, ...],
    ) -> tuple[CompiledResidentView, ...]: ...


@dataclass(frozen=True)
class _BuildReceipt:
    contract_sha256: str
    completed_recipes: int
    completed_views: int
    pack_bytes: int
    journal_bytes: int
    data_bytes: int
    padding_bytes: int
    pack_sha256: str
    journal_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {"schema_version": 1, **asdict(self)}


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise MirageError(f"Resident Build {label} is invalid")
    return value


def _integer(value: object, label: str, *, positive: bool = False) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < (1 if positive else 0)
        or value > _U64_MAX
    ):
        raise MirageError(f"Resident Build {label} is invalid")
    return value


def _digest(value: object, label: str) -> str:
    result = _string(value, label)
    if len(result) != 64 or any(
        character not in "0123456789abcdef" for character in result
    ):
        raise MirageError(f"Resident Build {label} is not a lowercase SHA-256")
    return result


def _power_of_two(value: object, label: str) -> int:
    result = _integer(value, label, positive=True)
    if result & (result - 1):
        raise MirageError(f"Resident Build {label} must be a power of two")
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
        raise MirageError(f"Resident Build value is not canonical JSON: {exc}") from exc


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _align(value: int, alignment: int) -> int:
    if value > _U64_MAX - (alignment - 1):
        raise MirageError("Resident Build alignment overflows uint64")
    result = (value + alignment - 1) // alignment * alignment
    if result > _U64_MAX:
        raise MirageError("Resident Build aligned value exceeds uint64")
    return result


def _checked_add(left: int, right: int, label: str) -> int:
    if left < 0 or right < 0 or left > _U64_MAX - right:
        raise MirageError(f"Resident Build {label} overflows uint64")
    return left + right


def _write_zeros(stream, digest, length: int) -> None:
    chunk = bytes(min(length, 1024 * 1024))
    remaining = length
    while remaining:
        payload = chunk[: min(remaining, len(chunk))]
        _write_exact(stream, payload, "Resident alignment padding")
        digest.update(payload)
        remaining -= len(payload)


def _write_exact(stream, payload: bytes, label: str) -> None:
    written = stream.write(payload)
    if written != len(payload):
        raise MirageError(f"{label} short write: {written} != {len(payload)}")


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
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            _write_exact(stream, payload, f"Resident Build {path.name}")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        temporary = None
        _fsync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _reject_duplicate_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise MirageError(f"Resident Build JSON contains duplicate field: {key}")
        result[key] = value
    return result


def _read_json(path: Path, label: str) -> tuple[bytes, dict[str, Any]]:
    try:
        payload = path.read_bytes()
        value = json.loads(payload, object_pairs_hook=_reject_duplicate_fields)
    except FileNotFoundError as exc:
        raise MirageError(f"Resident Build {label} is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid Resident Build {label}: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise MirageError(f"Resident Build {label} must be an object")
    return payload, value


def _hash_prefix(path: Path, length: int):
    result = hashlib.sha256()
    reader = BufferedPreadReader(path)
    try:
        if reader.identity.size < length:
            raise MirageError(
                f"Resident Build file is shorter than receipt: {path.name}"
            )
        offset = 0
        while offset < length:
            payload = reader.read_exact(
                offset,
                min(8 * 1024 * 1024, length - offset),
                f"Resident Build durable {path.name} prefix",
            )
            result.update(payload)
            offset += len(payload)
    finally:
        reader.close()
    return result


def _record_value(record: TensorRecord) -> dict[str, object]:
    value: dict[str, object] = {
        "name": record.name,
        "shard": record.shard,
        "offset": record.offset,
        "length": record.storage_bytes,
        "dtype": record.dtype,
        "shape": list(record.shape),
        "category": record.category,
    }
    if record.expert is not None:
        value["layer_id"] = record.expert.layer_id
        value["expert_id"] = record.expert.expert_id
    return value


def _source_record_descriptor(record: TensorRecord) -> dict[str, object]:
    name = _string(record.name, "source.name")
    shard = _string(record.shard, "source.shard")
    relative = Path(shard)
    if (
        relative.is_absolute()
        or relative == Path(".")
        or ".." in relative.parts
        or relative.as_posix() != shard
    ):
        raise MirageError(f"Resident Build source shard is not canonical: {shard}")
    offset = _integer(record.offset, "source.offset")
    length = _integer(record.storage_bytes, "source.length", positive=True)
    _checked_add(offset, length, "source range")
    return {
        "name": name,
        "shard": shard,
        "offset": offset,
        "length": length,
    }


def _recipe_source_descriptors(
    recipe: ResidentBuildRecipe,
) -> list[dict[str, object]]:
    result = [_source_record_descriptor(record) for record in recipe.sources]
    result.sort(
        key=lambda item: (
            str(item["name"]),
            str(item["shard"]),
            int(item["offset"]),
            int(item["length"]),
        )
    )
    return result


def _source_static_projection(value: object) -> list[dict[str, object]] | None:
    if not isinstance(value, list):
        return None
    result: list[dict[str, object]] = []
    for source in value:
        if not isinstance(source, dict):
            return None
        try:
            result.append(
                {
                    "name": source["name"],
                    "shard": source["shard"],
                    "offset": source["offset"],
                    "length": source["length"],
                }
            )
        except KeyError:
            return None
    return result


def _inventory_sha256(inspection: ModelInspection) -> str:
    records = sorted(
        (_record_value(record) for record in inspection.tensor_records),
        key=lambda item: (
            str(item["name"]),
            str(item["shard"]),
            int(item["offset"]),
            int(item["length"]),
        ),
    )
    categories = sorted(
        (
            {
                "category": item.category,
                "tensor_count": item.tensor_count,
                "storage_bytes": item.storage_bytes,
                "dtypes": sorted(
                    (dtype.to_dict() for dtype in item.dtypes),
                    key=lambda value: str(value["dtype"]),
                ),
            }
            for item in inspection.categories
        ),
        key=lambda item: str(item["category"]),
    )
    experts = [
        {
            "layer_id": key.layer_id,
            "expert_id": key.expert_id,
            "resident_bytes": resident_bytes,
        }
        for key, resident_bytes in sorted(
            inspection.expert_resident_bytes.items(),
            key=lambda item: (item[0].layer_id, item[0].expert_id),
        )
    ]
    return _canonical_sha256(
        {
            "schema_version": inspection.schema_version,
            "model_id": inspection.model_id,
            "revision": inspection.revision,
            "architectures": list(inspection.architectures),
            "model_type": inspection.model_type,
            "quantization": {
                "method": inspection.quant_method,
                "scope": inspection.quant_scope,
            },
            "topology": {
                "hidden_layers": inspection.hidden_layers,
                "routed_experts": inspection.routed_experts,
                "experts_per_token": inspection.experts_per_token,
            },
            "indexed_tensors": inspection.indexed_tensors,
            "indexed_storage_bytes": inspection.indexed_storage_bytes,
            "observed_storage_bytes": inspection.observed_storage_bytes,
            "layout_sha256": inspection.layout_sha256,
            "router_content_sha256": inspection.router_content_sha256,
            "categories": categories,
            "experts": experts,
            "shards": dict(sorted(inspection.shard_file_bytes.items())),
            "records": records,
            "warnings": list(inspection.warnings),
        }
    )


def _validate_contract(contract: ResidentBuildContract) -> None:
    _string(contract.compiler_id, "compiler_id")
    _digest(contract.config_sha256, "config_sha256")
    _power_of_two(contract.alignment, "alignment")
    if not isinstance(contract.transform_contract, dict):
        raise MirageError("Resident Build transform_contract must be an object")
    _canonical_bytes(contract.transform_contract)


def _load_plan(path: Path) -> tuple[bytes, dict[str, Any], tuple[dict[str, Any], ...]]:
    payload, plan = _read_json(path, "Plan")
    validation = validate_model_plan(plan)
    raw_operands = plan.get("resident_operands")
    if not isinstance(raw_operands, list) or len(raw_operands) != (
        validation.resident_operand_count
    ):
        raise MirageError("Resident Build Plan operand closure differs")
    operands: list[dict[str, Any]] = []
    for raw in raw_operands:
        if not isinstance(raw, dict):  # pragma: no cover - Plan validator owns detail
            raise MirageError("Resident Build Plan operand is invalid")
        operands.append(raw)
    return payload, plan, tuple(operands)


def _validate_inputs(
    plan: dict[str, Any],
    operands: tuple[dict[str, Any], ...],
    inspection: ModelInspection,
    recipes: tuple[ResidentBuildRecipe, ...],
) -> None:
    identity = plan["identity"]
    if not isinstance(identity, dict):  # pragma: no cover - Plan validator owns detail
        raise MirageError("Resident Build Plan identity is invalid")
    for field, observed in (
        ("model_id", inspection.model_id),
        ("revision", inspection.revision),
        ("source_layout_sha256", inspection.layout_sha256),
    ):
        if identity.get(field) != observed:
            raise MirageError(f"Resident Build inspection {field} differs from Plan")
    if inspection.schema_version != 1 or inspection.warnings:
        raise MirageError("Resident Build requires a strict warning-free inspection v1")
    if (
        inspection.indexed_tensors <= 0
        or len(inspection.tensor_records) != inspection.indexed_tensors
        or len({record.name for record in inspection.tensor_records})
        != inspection.indexed_tensors
        or sum(record.storage_bytes for record in inspection.tensor_records)
        != inspection.indexed_storage_bytes
    ):
        raise MirageError("Resident Build inspection tensor inventory is incomplete")
    if not recipes:
        raise MirageError("Resident Build requires at least one recipe")
    recipe_ids: set[str] = set()
    flattened: list[str] = []
    inventory = frozenset(inspection.tensor_records)
    for index, recipe in enumerate(recipes):
        label = f"recipes[{index}]"
        _string(recipe.recipe_id, f"{label}.recipe_id")
        _string(recipe.transform_id, f"{label}.transform_id")
        if recipe.recipe_id in recipe_ids:
            raise MirageError(f"Resident Build duplicate recipe: {recipe.recipe_id}")
        recipe_ids.add(recipe.recipe_id)
        if not recipe.view_ids or len(set(recipe.view_ids)) != len(recipe.view_ids):
            raise MirageError(f"Resident Build {label}.view_ids is invalid")
        if (
            not isinstance(recipe.sources, tuple)
            or any(not isinstance(record, TensorRecord) for record in recipe.sources)
            or len(set(recipe.sources)) != len(recipe.sources)
        ):
            raise MirageError(f"Resident Build {label}.sources is invalid")
        for view_id in recipe.view_ids:
            flattened.append(_string(view_id, f"{label}.view_id"))
        for record in recipe.sources:
            if record not in inventory:
                raise MirageError(
                    f"Resident Build recipe source is absent from inspection: "
                    f"{record.name}"
                )
        _recipe_source_descriptors(recipe)
    expected = [str(operand["view_id"]) for operand in operands]
    if flattened != expected:
        raise MirageError("Resident Build recipes do not close Plan order exactly")


def _build_identity(
    plan_sha256: str,
    inspection: ModelInspection,
    contract: ResidentBuildContract,
    recipes: tuple[ResidentBuildRecipe, ...],
) -> str:
    return _canonical_sha256(
        {
            "schema_version": 1,
            "plan_sha256": plan_sha256,
            "source_inventory_sha256": _inventory_sha256(inspection),
            "contract": asdict(contract),
            "recipes": [
                {
                    "recipe_id": recipe.recipe_id,
                    "transform_id": recipe.transform_id,
                    "view_ids": list(recipe.view_ids),
                    "sources": [_record_value(record) for record in recipe.sources],
                }
                for recipe in recipes
            ],
        }
    )


def _load_receipt(path: Path, contract_sha256: str) -> _BuildReceipt:
    _payload, value = _read_json(path, "receipt")
    if frozenset(value) != _RECEIPT_FIELDS:
        raise MirageError("Resident Build receipt fields differ from schema v1")
    if value["schema_version"] != 1:
        raise MirageError("Resident Build receipt schema_version must be 1")
    if _digest(value["contract_sha256"], "receipt.contract_sha256") != (
        contract_sha256
    ):
        raise MirageError("Resident Build receipt has a stale contract")
    return _BuildReceipt(
        contract_sha256=contract_sha256,
        completed_recipes=_integer(
            value["completed_recipes"], "receipt.completed_recipes"
        ),
        completed_views=_integer(value["completed_views"], "receipt.completed_views"),
        pack_bytes=_integer(value["pack_bytes"], "receipt.pack_bytes"),
        journal_bytes=_integer(value["journal_bytes"], "receipt.journal_bytes"),
        data_bytes=_integer(value["data_bytes"], "receipt.data_bytes"),
        padding_bytes=_integer(value["padding_bytes"], "receipt.padding_bytes"),
        pack_sha256=_digest(value["pack_sha256"], "receipt.pack_sha256"),
        journal_sha256=_digest(value["journal_sha256"], "receipt.journal_sha256"),
    )


def _parse_journal_view(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or frozenset(value) != _VIEW_FIELDS:
        raise MirageError(f"Resident Build {label} fields differ")
    shape = value["shape"]
    strides = value["element_strides"]
    if (
        not isinstance(shape, list)
        or not shape
        or len(shape) > 4
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in shape
        )
        or not isinstance(strides, list)
        or len(strides) != len(shape)
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in strides
        )
    ):
        raise MirageError(f"Resident Build {label} shape/strides are invalid")
    raw_sources = value["sources"]
    if not isinstance(raw_sources, list):
        raise MirageError(f"Resident Build {label}.sources is invalid")
    sources: list[dict[str, object]] = []
    for index, raw_source in enumerate(raw_sources):
        source_label = f"{label}.sources[{index}]"
        if not isinstance(raw_source, dict) or frozenset(raw_source) != _SOURCE_FIELDS:
            raise MirageError(f"Resident Build {source_label} fields differ")
        shard = _string(raw_source["shard"], f"{source_label}.shard")
        relative = Path(shard)
        if relative.is_absolute() or relative == Path(".") or ".." in relative.parts:
            raise MirageError(f"Resident Build {source_label}.shard is unsafe")
        offset = _integer(raw_source["offset"], f"{source_label}.offset")
        length = _integer(raw_source["length"], f"{source_label}.length", positive=True)
        _checked_add(offset, length, f"{source_label}.range")
        sources.append(
            {
                "name": _string(raw_source["name"], f"{source_label}.name"),
                "shard": shard,
                "offset": offset,
                "length": length,
                "sha256": _digest(raw_source["sha256"], f"{source_label}.sha256"),
            }
        )
    source_keys = [
        (
            str(item["name"]),
            str(item["shard"]),
            int(item["offset"]),
            int(item["length"]),
            str(item["sha256"]),
        )
        for item in sources
    ]
    if source_keys != sorted(source_keys) or len(set(source_keys)) != len(source_keys):
        raise MirageError(f"Resident Build {label}.sources are not canonical")
    source_set_sha256 = _digest(
        value["source_set_sha256"], f"{label}.source_set_sha256"
    )
    if _canonical_sha256(sources) != source_set_sha256:
        raise MirageError(f"Resident Build {label}.source_set_sha256 differs")
    return {
        "view_id": _string(value["view_id"], f"{label}.view_id"),
        "offset": _integer(value["offset"], f"{label}.offset"),
        "length": _integer(value["length"], f"{label}.length", positive=True),
        "dtype": _string(value["dtype"], f"{label}.dtype"),
        "element_bytes": _integer(
            value["element_bytes"], f"{label}.element_bytes", positive=True
        ),
        "shape": list(shape),
        "element_strides": list(strides),
        "alignment": _power_of_two(value["alignment"], f"{label}.alignment"),
        "sha256": _digest(value["sha256"], f"{label}.sha256"),
        "sources": sources,
        "source_set_sha256": source_set_sha256,
    }


def _parse_journal(path: Path, length: int) -> tuple[dict[str, object], ...]:
    with path.open("rb") as stream:
        payload = stream.read(length)
    if len(payload) != length or (length and not payload.endswith(b"\n")):
        raise MirageError("Resident Build journal durable prefix is incomplete")
    result: list[dict[str, object]] = []
    for index, line in enumerate(payload.splitlines()):
        try:
            value = json.loads(line, object_pairs_hook=_reject_duplicate_fields)
        except json.JSONDecodeError as exc:
            raise MirageError(
                f"Resident Build journal line {index} is invalid: {exc.msg}"
            ) from exc
        result.append(_parse_journal_view(value, f"journal[{index}]"))
    return tuple(result)


def _plan_view_descriptor(operand: dict[str, Any]) -> dict[str, object]:
    return {
        "view_id": operand["view_id"],
        "length": operand["bytes"],
        "dtype": operand["dtype"],
        "element_bytes": operand["element_bytes"],
        "shape": operand["shape"],
        "element_strides": operand["element_strides"],
    }


def _reconcile_journal(
    views: tuple[dict[str, object], ...],
    receipt: _BuildReceipt,
    operands: tuple[dict[str, Any], ...],
    recipes: tuple[ResidentBuildRecipe, ...],
    alignment: int,
) -> None:
    if receipt.completed_recipes > len(recipes):
        raise MirageError("Resident Build receipt exceeds recipes")
    expected_views = sum(
        len(recipe.view_ids) for recipe in recipes[: receipt.completed_recipes]
    )
    if receipt.completed_views != expected_views or len(views) != expected_views:
        raise MirageError("Resident Build journal count differs from receipt")
    durable_recipes = recipes[: receipt.completed_recipes]
    recipe_by_view = tuple(
        recipe for recipe in durable_recipes for _view_id in recipe.view_ids
    )
    recipe_provenance: dict[str, tuple[object, object]] = {}
    cursor = data_bytes = 0
    for index, (view, recipe) in enumerate(zip(views, recipe_by_view)):
        expected = _plan_view_descriptor(operands[index])
        for field, expected_value in expected.items():
            if view[field] != expected_value:
                raise MirageError(
                    f"Resident Build journal view {index} differs from Plan: {field}"
                )
        if view["offset"] != cursor or view["alignment"] != alignment:
            raise MirageError(f"Resident Build journal view {index} placement differs")
        if _source_static_projection(view["sources"]) != _recipe_source_descriptors(
            recipe
        ):
            raise MirageError(
                f"Resident Build journal view {index} source descriptors differ"
            )
        provenance = (view["sources"], view["source_set_sha256"])
        existing = recipe_provenance.setdefault(recipe.recipe_id, provenance)
        if existing != provenance:
            raise MirageError(
                f"Resident Build recipe provenance differs: {recipe.recipe_id}"
            )
        cursor = _align(
            _checked_add(cursor, int(view["length"]), "journal placement"),
            alignment,
        )
        data_bytes = _checked_add(data_bytes, int(view["length"]), "journal data bytes")
    if (
        cursor != receipt.pack_bytes
        or data_bytes != receipt.data_bytes
        or cursor - data_bytes != receipt.padding_bytes
    ):
        raise MirageError("Resident Build journal counters differ from receipt")


def _source_identities(
    sources: tuple[SourceTensorPayload, ...],
) -> list[dict[str, object]]:
    identities = [asdict(source.identity) for source in sources]
    identities.sort(
        key=lambda item: (
            str(item["name"]),
            str(item["shard"]),
            int(item["offset"]),
            int(item["length"]),
            str(item["sha256"]),
        )
    )
    return identities


def _validate_compiled(
    recipe: ResidentBuildRecipe,
    compiled: tuple[CompiledResidentView, ...],
    operand_by_id: dict[str, dict[str, Any]],
) -> None:
    if (
        not isinstance(compiled, tuple)
        or any(not isinstance(item, CompiledResidentView) for item in compiled)
        or tuple(item.view_id for item in compiled) != recipe.view_ids
    ):
        raise MirageError(
            f"Resident Adapter output differs for recipe {recipe.recipe_id}"
        )
    for item in compiled:
        if not isinstance(item.payload, bytes) or not item.payload:
            raise MirageError(
                f"Resident Adapter emitted empty/non-bytes view: {item.view_id}"
            )
        expected = int(operand_by_id[item.view_id]["bytes"])
        if len(item.payload) != expected:
            raise MirageError(
                f"Resident Adapter view bytes differ: {item.view_id}: "
                f"{len(item.payload)} != {expected}"
            )


def _index_matches(
    value: dict[str, Any],
    *,
    compiler_id: str,
    identity: object,
    plan_sha256: str,
    build_contract_sha256: str,
    operands: tuple[dict[str, Any], ...],
    recipes: tuple[ResidentBuildRecipe, ...],
    alignment: int,
) -> bool:
    if (
        value.get("schema_version") != 1
        or value.get("package_kind") != RESIDENT_PACKAGE_KIND_V1
        or value.get("compiler_id") != compiler_id
        or value.get("identity") != identity
        or value.get("plan_sha256") != plan_sha256
        or value.get("build_contract_sha256") != build_contract_sha256
        or value.get("pack_relative_path") != "resident.pack"
        or value.get("alignment") != alignment
    ):
        return False
    raw_views = value.get("views")
    if not isinstance(raw_views, list) or len(raw_views) != len(operands):
        return False
    recipe_by_view = tuple(recipe for recipe in recipes for _view in recipe.view_ids)
    recipe_provenance: dict[str, tuple[object, object]] = {}
    for raw, operand, recipe in zip(raw_views, operands, recipe_by_view):
        if not isinstance(raw, dict):
            return False
        expected = _plan_view_descriptor(operand)
        if any(
            raw.get(field) != expected_value
            for field, expected_value in expected.items()
        ):
            return False
        if raw.get("alignment") != alignment or _source_static_projection(
            raw.get("sources")
        ) != _recipe_source_descriptors(recipe):
            return False
        provenance = (raw.get("sources"), raw.get("source_set_sha256"))
        existing = recipe_provenance.setdefault(recipe.recipe_id, provenance)
        if existing != provenance:
            return False
    return True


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


def reseal_resident_package(
    plan_path: Path,
    inspection: ModelInspection,
    output_dir: Path,
    *,
    contract: ResidentBuildContract,
    recipes: tuple[ResidentBuildRecipe, ...],
    previous: ResidentBuildContract,
    previous_plan_sha256: str,
    transform_keys: frozenset[str],
) -> dict[str, object]:
    """Re-point a complete Resident Package at a Plan whose views it already holds.

    A Plan change that adds no Resident operand (DeepSeek-V4.1 TP4 M6: the
    ``main_hidden`` export node) changes ``plan_sha256`` and
    ``identity.graph_sha256``, which the index pins directly and through
    ``build_contract_sha256``; rebuilding the pack would re-read every source
    shard for identical bytes.  This rewrites ``index.json`` only, after proving

    * that the existing index is exactly the build of ``previous`` at
      ``previous_plan_sha256`` with these recipes (its recorded
      ``build_contract_sha256`` is re-derived, so the recipes, sources and
      inspection are the ones that built the pack);
    * that ``contract`` differs from ``previous`` only in the
      ``transform_contract`` keys named by ``transform_keys`` (TP4: the frozen
      Build plan digest that moves with the Plan), the Plan identity differs in
      ``graph_sha256`` alone, and every view descriptor, source provenance and
      alignment matches the new Plan's operands;
    * that the pack verifies before and after the rewrite.

    Any other difference fails closed; a package already sealed for this Plan
    and contract is verified and returned unchanged.
    """

    _validate_contract(contract)
    _validate_contract(previous)
    _digest(previous_plan_sha256, "previous_plan_sha256")
    plan_payload, plan, operands = _load_plan(plan_path.expanduser().resolve())
    _validate_inputs(plan, operands, inspection, recipes)
    plan_sha256 = hashlib.sha256(plan_payload).hexdigest()
    contract_sha256 = _build_identity(plan_sha256, inspection, contract, recipes)
    output_dir = output_dir.expanduser().resolve()
    index_path = output_dir / "index.json"
    data_path = output_dir / "resident.pack"
    for stray in ("resident.pack.partial", "views.jsonl.partial", "receipt.json"):
        if (output_dir / stray).exists():
            raise MirageError(f"Resident Package reseal requires a complete build (found {stray})")
    if not index_path.exists() or not data_path.exists():
        raise MirageError("Resident Package reseal requires an existing index and pack")
    _payload, existing = _read_json(index_path, "index")
    shared = dict(
        compiler_id=contract.compiler_id,
        operands=operands,
        recipes=recipes,
        alignment=contract.alignment,
    )
    if _index_matches(
        existing,
        identity=plan["identity"],
        plan_sha256=plan_sha256,
        build_contract_sha256=contract_sha256,
        **shared,
    ):
        verification = verify_resident_package(output_dir)
        if verification.verified_views != len(operands):
            raise MirageError("existing Resident Package verification differs")
        return existing
    old_contract, new_contract = asdict(previous), asdict(contract)
    old_transform = old_contract.pop("transform_contract")
    new_transform = new_contract.pop("transform_contract")
    if (
        old_contract != new_contract
        or not isinstance(old_transform, dict)
        or not isinstance(new_transform, dict)
        or set(old_transform) != set(new_transform)
        or any(
            old_transform[key] != new_transform[key]
            for key in new_transform
            if key not in transform_keys
        )
    ):
        raise MirageError(
            "Resident Package reseal: the contract changes outside the named transform keys"
        )
    old_identity = existing.get("identity")
    previous_contract_sha256 = _build_identity(
        previous_plan_sha256, inspection, previous, recipes
    )
    if not (
        isinstance(old_identity, dict)
        and set(old_identity) == set(plan["identity"])
        and all(
            old_identity[key] == plan["identity"][key]
            for key in plan["identity"]
            if key != "graph_sha256"
        )
        and _index_matches(
            existing,
            identity=old_identity,
            plan_sha256=previous_plan_sha256,
            build_contract_sha256=previous_contract_sha256,
            **shared,
        )
    ):
        raise MirageError(
            "Resident Package reseal: the existing package is not the previous build of exactly "
            "the new Plan's views"
        )
    before = verify_resident_package(output_dir)
    if before.verified_views != len(operands) or before.pack_sha256 != existing.get("pack_sha256"):
        raise MirageError("Resident Package reseal: existing pack verification differs")
    resealed = dict(existing)
    resealed["identity"] = dict(plan["identity"])
    resealed["plan_sha256"] = plan_sha256
    resealed["build_contract_sha256"] = contract_sha256
    _write_json_atomic(index_path, resealed)
    _fsync_directory(output_dir)
    after = verify_resident_package(output_dir)
    if after.verified_views != len(operands) or after.pack_sha256 != before.pack_sha256:
        raise MirageError("Resident Package reseal: verification differs after the rewrite")
    return resealed


def compile_resident_package(
    plan_path: Path,
    inspection: ModelInspection,
    source_root: Path,
    output_dir: Path,
    *,
    contract: ResidentBuildContract,
    recipes: tuple[ResidentBuildRecipe, ...],
    compile_recipe: ResidentRecipeCompiler,
    checkpoint_recipes: int = 8,
) -> dict[str, object]:
    """Build or resume one deterministic CUDA-ready Resident Package.

    A receipt acknowledges only a fully written and fsynced recipe.  Bytes or
    journal rows beyond that receipt are orphan tails and are truncated on the
    next invocation.  Once the final data file exists, recovery and idempotent
    verification never instantiate the source-reader seam.
    """

    _validate_contract(contract)
    checkpoint_recipes = _integer(
        checkpoint_recipes, "checkpoint_recipes", positive=True
    )
    plan_payload, plan, operands = _load_plan(plan_path.expanduser().resolve())
    _validate_inputs(plan, operands, inspection, recipes)
    plan_sha256 = hashlib.sha256(plan_payload).hexdigest()
    contract_sha256 = _build_identity(plan_sha256, inspection, contract, recipes)
    operand_by_id = {str(item["view_id"]): item for item in operands}

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / "resident.pack"
    partial_path = output_dir / "resident.pack.partial"
    index_path = output_dir / "index.json"
    journal_path = output_dir / "views.jsonl.partial"
    receipt_path = output_dir / "receipt.json"

    if index_path.exists() and not data_path.exists():
        raise MirageError("Resident Package index exists without final data")
    if data_path.exists() and partial_path.exists():
        raise MirageError("Resident Build has both final and partial data")
    if index_path.exists() and data_path.exists():
        _payload, existing = _read_json(index_path, "index")
        if not _index_matches(
            existing,
            compiler_id=contract.compiler_id,
            identity=plan["identity"],
            plan_sha256=plan_sha256,
            build_contract_sha256=contract_sha256,
            operands=operands,
            recipes=recipes,
            alignment=contract.alignment,
        ):
            raise MirageError("existing Resident Package has a different contract")
        verification = verify_resident_package(output_dir)
        if verification.verified_views != len(operands):
            raise MirageError("existing Resident Package verification differs")
        _cleanup_recovery(output_dir, journal_path, receipt_path)
        return existing
    if data_path.exists() and not receipt_path.exists():
        raise MirageError("final Resident data exists without recovery receipt")

    if not receipt_path.exists():
        for orphan in (partial_path, journal_path):
            if orphan.exists() and orphan.stat().st_size:
                raise MirageError(
                    f"Resident Build has an unowned non-empty {orphan.name}"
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
            completed_recipes=0,
            completed_views=0,
            pack_bytes=0,
            journal_bytes=0,
            data_bytes=0,
            padding_bytes=0,
            pack_sha256=_EMPTY_SHA256,
            journal_sha256=_EMPTY_SHA256,
        )
        _write_json_atomic(receipt_path, receipt.to_dict())
    else:
        receipt = _load_receipt(receipt_path, contract_sha256)

    working_path = data_path if data_path.exists() else partial_path
    if not working_path.exists() or not journal_path.exists():
        raise MirageError("Resident Build recovery files are incomplete")
    if data_path.exists() and receipt.completed_recipes != len(recipes):
        raise MirageError("final Resident data has an incomplete receipt")
    if working_path.stat().st_size < receipt.pack_bytes:
        raise MirageError("Resident Build data is shorter than receipt")
    if journal_path.stat().st_size < receipt.journal_bytes:
        raise MirageError("Resident Build journal is shorter than receipt")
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
        raise MirageError("final Resident data size differs from receipt")
    elif journal_path.stat().st_size != receipt.journal_bytes:
        raise MirageError("final Resident journal size differs from receipt")

    pack_digest = _hash_prefix(working_path, receipt.pack_bytes)
    journal_digest = _hash_prefix(journal_path, receipt.journal_bytes)
    if (
        pack_digest.hexdigest() != receipt.pack_sha256
        or journal_digest.hexdigest() != receipt.journal_sha256
    ):
        raise MirageError("Resident Build durable prefix digest differs")
    package_views = list(_parse_journal(journal_path, receipt.journal_bytes))
    _reconcile_journal(
        tuple(package_views),
        receipt,
        operands,
        recipes,
        contract.alignment,
    )

    pack_bytes = receipt.pack_bytes
    journal_bytes = receipt.journal_bytes
    data_bytes = receipt.data_bytes
    padding_bytes = receipt.padding_bytes
    completed_recipes = receipt.completed_recipes
    completed_views = receipt.completed_views
    if completed_recipes < len(recipes):
        if working_path == data_path:
            raise MirageError("final Resident data cannot require more compilation")
        remaining_records = tuple(
            record
            for recipe in recipes[completed_recipes:]
            for record in recipe.sources
        )
        source_reader = (
            SourceTensorReader(
                source_root, inspection.shard_file_bytes, remaining_records
            )
            if remaining_records
            else nullcontext()
        )
        with (
            source_reader as source,
            partial_path.open("r+b") as destination,
            journal_path.open("r+b") as journal,
        ):
            destination.seek(pack_bytes)
            journal.seek(journal_bytes)
            for recipe_index in range(completed_recipes, len(recipes)):
                recipe = recipes[recipe_index]
                loaded = tuple(source.read(record) for record in recipe.sources)
                compiled = compile_recipe(recipe, loaded)
                _validate_compiled(recipe, compiled, operand_by_id)
                source_identities = _source_identities(loaded)
                source_set_sha256 = _canonical_sha256(source_identities)
                for item in compiled:
                    operand = operand_by_id[item.view_id]
                    view_offset = pack_bytes
                    trailing = _align(len(item.payload), contract.alignment) - len(
                        item.payload
                    )
                    next_pack_bytes = _checked_add(
                        pack_bytes,
                        len(item.payload) + trailing,
                        "pack bytes",
                    )
                    next_data_bytes = _checked_add(
                        data_bytes, len(item.payload), "data bytes"
                    )
                    next_padding_bytes = _checked_add(
                        padding_bytes, trailing, "padding bytes"
                    )
                    _write_exact(destination, item.payload, "Resident view payload")
                    pack_digest.update(item.payload)
                    if trailing:
                        _write_zeros(destination, pack_digest, trailing)
                    view = {
                        "view_id": item.view_id,
                        "offset": view_offset,
                        "length": len(item.payload),
                        "dtype": operand["dtype"],
                        "element_bytes": operand["element_bytes"],
                        "shape": operand["shape"],
                        "element_strides": operand["element_strides"],
                        "alignment": contract.alignment,
                        "sha256": hashlib.sha256(item.payload).hexdigest(),
                        "sources": source_identities,
                        "source_set_sha256": source_set_sha256,
                    }
                    line = _canonical_bytes(view) + b"\n"
                    _write_exact(journal, line, "Resident journal row")
                    journal_digest.update(line)
                    journal_bytes = _checked_add(
                        journal_bytes, len(line), "journal bytes"
                    )
                    package_views.append(view)
                    pack_bytes = next_pack_bytes
                    data_bytes = next_data_bytes
                    padding_bytes = next_padding_bytes
                    completed_views = _checked_add(
                        completed_views, 1, "completed views"
                    )
                completed = recipe_index + 1
                if completed % checkpoint_recipes == 0 or completed == len(recipes):
                    destination.flush()
                    os.fsync(destination.fileno())
                    journal.flush()
                    os.fsync(journal.fileno())
                    receipt = _BuildReceipt(
                        contract_sha256=contract_sha256,
                        completed_recipes=completed,
                        completed_views=completed_views,
                        pack_bytes=pack_bytes,
                        journal_bytes=journal_bytes,
                        data_bytes=data_bytes,
                        padding_bytes=padding_bytes,
                        pack_sha256=pack_digest.hexdigest(),
                        journal_sha256=journal_digest.hexdigest(),
                    )
                    _write_json_atomic(receipt_path, receipt.to_dict())
                    completed_recipes = completed

    if working_path != data_path:
        partial_path.replace(data_path)
        _fsync_directory(output_dir)
    result: dict[str, object] = {
        "schema_version": 1,
        "package_kind": RESIDENT_PACKAGE_KIND_V1,
        "compiler_id": contract.compiler_id,
        "identity": plan["identity"],
        "plan_sha256": plan_sha256,
        "build_contract_sha256": contract_sha256,
        "pack_relative_path": "resident.pack",
        "pack_sha256": pack_digest.hexdigest(),
        "alignment": contract.alignment,
        "data_bytes": data_bytes,
        "padding_bytes": padding_bytes,
        "pack_bytes": pack_bytes,
        "views": package_views,
    }
    _write_json_atomic(index_path, result)
    verification = verify_resident_package(output_dir)
    if (
        verification.pack_sha256 != result["pack_sha256"]
        or verification.pack_bytes != result["pack_bytes"]
        or verification.verified_views != len(operands)
    ):
        raise MirageError("published Resident Package verification differs")
    _cleanup_recovery(output_dir, journal_path, receipt_path)
    return result
