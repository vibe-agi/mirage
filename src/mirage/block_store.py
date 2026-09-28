"""Block Store interface with in-memory and sequential-pack adapters."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from .errors import MirageError
from .io_reader import LocalFileIdentity, ReadStats, open_reader
from .model import ExpertKey


@dataclass(frozen=True)
class ExpertDescriptor:
    expert: ExpertKey
    resident_bytes: int


@dataclass(frozen=True)
class TensorPayload:
    name: str
    dtype: str
    shape: tuple[int, ...]
    data: bytes


@dataclass(frozen=True)
class ExpertPayload:
    expert: ExpertKey
    tensors: tuple[TensorPayload, ...]

    @property
    def resident_bytes(self) -> int:
        return sum(len(item.data) for item in self.tensors)


@dataclass(frozen=True)
class LocalBindingReceipt:
    schema_version: int
    package_kind: str
    index_sha256: str
    model_id: str
    revision: str
    layout_sha256: str
    owner: str
    pack_relative_path: str
    pack_sha256: str
    content_verified: bool
    reader_mode: str
    resolved_path: str
    file: LocalFileIdentity

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["file"] = asdict(self.file)
        return value

    @classmethod
    def from_dict(cls, value: object) -> LocalBindingReceipt:
        expected = frozenset(
            (
                "schema_version",
                "package_kind",
                "index_sha256",
                "model_id",
                "revision",
                "layout_sha256",
                "owner",
                "pack_relative_path",
                "pack_sha256",
                "content_verified",
                "reader_mode",
                "resolved_path",
                "file",
            )
        )
        schema = value.get("schema_version") if isinstance(value, dict) else None
        if (
            not isinstance(value, dict)
            or isinstance(schema, bool)
            or schema != 1
        ):
            raise MirageError("binding receipt schema_version must be 1")
        if frozenset(value) != expected:
            raise MirageError("binding receipt fields do not match schema v1")
        strings: dict[str, str] = {}
        for field in (
            "package_kind",
            "index_sha256",
            "model_id",
            "revision",
            "layout_sha256",
            "owner",
            "pack_relative_path",
            "pack_sha256",
            "reader_mode",
            "resolved_path",
        ):
            raw = value.get(field)
            if not isinstance(raw, str) or (field != "revision" and not raw):
                raise MirageError(f"binding receipt {field} must be a string")
            strings[field] = raw
        content_verified = value.get("content_verified")
        if not isinstance(content_verified, bool):
            raise MirageError("binding receipt content_verified must be boolean")
        raw_file = value.get("file")
        if not isinstance(raw_file, dict):
            raise MirageError("binding receipt file must be an object")
        if frozenset(raw_file) != frozenset(
            ("device", "inode", "size", "mtime_ns", "ctime_ns")
        ):
            raise MirageError("binding receipt file fields do not match schema v1")
        integers: dict[str, int] = {}
        for field in ("device", "inode", "size", "mtime_ns", "ctime_ns"):
            raw = raw_file.get(field)
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
                raise MirageError(
                    f"binding receipt file.{field} must be a non-negative integer"
                )
            integers[field] = raw
        return cls(
            schema_version=1,
            content_verified=content_verified,
            file=LocalFileIdentity(**integers),
            **strings,
        )


@runtime_checkable
class BlockStore(Protocol):
    def describe(self, expert: ExpertKey) -> ExpertDescriptor: ...

    def load(self, expert: ExpertKey) -> ExpertPayload: ...


class MemoryBlockStore:
    def __init__(self, blocks: Mapping[ExpertKey, bytes]) -> None:
        self._blocks = dict(blocks)
        if not self._blocks or any(not value for value in self._blocks.values()):
            raise MirageError("memory Block Store requires non-empty Expert blocks")

    def describe(self, expert: ExpertKey) -> ExpertDescriptor:
        try:
            value = self._blocks[expert]
        except KeyError as exc:
            raise MirageError(f"Block Store has no Expert Block: {expert}") from exc
        return ExpertDescriptor(expert, len(value))

    def load(self, expert: ExpertKey) -> ExpertPayload:
        descriptor = self.describe(expert)
        return ExpertPayload(
            expert=expert,
            tensors=(
                TensorPayload(
                    name=f"expert.{expert.layer_id}.{expert.expert_id}",
                    dtype="U8",
                    shape=(descriptor.resident_bytes,),
                    data=self._blocks[expert],
                ),
            ),
        )


@dataclass(frozen=True)
class _PackedRecord:
    expert: ExpertKey
    name: str
    offset: int
    length: int
    dtype: str
    shape: tuple[int, ...]


def _non_negative_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MirageError(f"packed index {field} must be a non-negative integer")
    return value


def _sha256_reader(reader, length: int) -> str:
    digest = hashlib.sha256()
    offset = 0
    while offset < length:
        chunk = reader.read_exact(
            offset,
            min(8 * 1024 * 1024, length - offset),
            "pack content verification",
        )
        digest.update(chunk)
        offset += len(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.replace(path)


def load_local_binding_receipt(path: Path) -> LocalBindingReceipt:
    """Load one machine-local binding receipt without opening its package."""
    try:
        value = json.loads(path.read_bytes())
    except FileNotFoundError as exc:
        raise MirageError(f"binding receipt is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise MirageError(f"invalid binding receipt: {exc.msg}") from exc
    return LocalBindingReceipt.from_dict(value)


class PackedBlockStore:
    """Bind one indexed pack once and read Expert Blocks through a retained FD."""

    def __init__(
        self,
        root: Path,
        *,
        expected_owner: str | None = None,
        verify_pack: bool = False,
        reader_mode: str = "buffered",
        direct_alignment: int = 4096,
        binding_receipt: Path | None = None,
    ) -> None:
        self.root = root.expanduser().resolve()
        self.pack_path = self.root / "experts.pack"
        index_path = self.root / "index.json"
        try:
            index_payload = index_path.read_bytes()
            value = json.loads(index_payload)
        except FileNotFoundError as exc:
            raise MirageError(f"packed index is missing: {index_path}") from exc
        except json.JSONDecodeError as exc:
            raise MirageError(f"invalid packed index: {exc.msg}") from exc
        self.index_sha256 = hashlib.sha256(index_payload).hexdigest()
        if not isinstance(value, dict) or value.get("schema_version") != 1:
            raise MirageError("packed index schema_version is unsupported")
        self.package_kind = value.get("package_kind", "source-owner-pack")
        if not isinstance(self.package_kind, str) or not self.package_kind:
            raise MirageError("packed index package_kind must be a string")
        self.model_id = value.get("model_id")
        self.revision = value.get("revision")
        self.layout_sha256 = value.get(
            "layout_sha256", value.get("source_layout_sha256")
        )
        self.owner = value.get("owner")
        for field in ("model_id", "revision", "layout_sha256", "owner"):
            if not isinstance(getattr(self, field), str):
                raise MirageError(f"packed index {field} must be a string")
        if expected_owner is not None and self.owner != expected_owner:
            raise MirageError(
                f"packed owner does not match: {self.owner!r} != {expected_owner!r}"
            )
        self.pack_bytes = _non_negative_int(value.get("pack_bytes"), "pack_bytes")
        self.pack_sha256 = value.get("pack_sha256")
        if not isinstance(self.pack_sha256, str) or len(self.pack_sha256) != 64:
            raise MirageError("packed index pack_sha256 must be a sha256 string")

        raw_tensors = value.get("tensors")
        if raw_tensors is None:
            raw_blocks = value.get("blocks")
            if isinstance(raw_blocks, list):
                raw_tensors = [
                    {
                        "name": (
                            f"execution_block.{raw.get('layer_id')}."
                            f"{raw.get('expert_id')}"
                        ),
                        "layer_id": raw.get("layer_id"),
                        "expert_id": raw.get("expert_id"),
                        "pack_offset": raw.get("pack_offset"),
                        "length": raw.get("stored_bytes"),
                        "dtype": "MIRAGE_EXECUTION_BLOCK_V1",
                        "shape": [raw.get("stored_bytes")],
                    }
                    for raw in raw_blocks
                    if isinstance(raw, dict)
                ]
        if not isinstance(raw_tensors, list) or not raw_tensors:
            raise MirageError("packed index tensors must be a non-empty array")
        records: list[_PackedRecord] = []
        names: set[str] = set()
        for index, raw in enumerate(raw_tensors):
            if not isinstance(raw, dict):
                raise MirageError(f"packed tensor {index} must be an object")
            name = raw.get("name")
            dtype = raw.get("dtype")
            shape = raw.get("shape")
            if not isinstance(name, str) or not name or name in names:
                raise MirageError(f"packed tensor {index} has invalid/duplicate name")
            if not isinstance(dtype, str) or not dtype:
                raise MirageError(f"packed tensor {index} has invalid dtype")
            if not isinstance(shape, list) or any(
                isinstance(item, bool) or not isinstance(item, int) or item < 0
                for item in shape
            ):
                raise MirageError(f"packed tensor {index} has invalid shape")
            record = _PackedRecord(
                expert=ExpertKey(
                    _non_negative_int(raw.get("layer_id"), "layer_id"),
                    _non_negative_int(raw.get("expert_id"), "expert_id"),
                ),
                name=name,
                offset=_non_negative_int(raw.get("pack_offset"), "pack_offset"),
                length=_non_negative_int(raw.get("length"), "length"),
                dtype=dtype,
                shape=tuple(shape),
            )
            if record.length <= 0 or record.offset + record.length > self.pack_bytes:
                raise MirageError(f"packed tensor {name} has invalid byte range")
            records.append(record)
            names.add(name)
        previous: _PackedRecord | None = None
        for record in sorted(records, key=lambda item: (item.offset, item.name)):
            if (
                previous is not None
                and previous.offset + previous.length > record.offset
            ):
                raise MirageError(
                    f"packed tensor ranges overlap: {previous.name} and {record.name}"
                )
            previous = record
        self._records: dict[ExpertKey, tuple[_PackedRecord, ...]] = {}
        grouped: dict[ExpertKey, list[_PackedRecord]] = defaultdict(list)
        for record in records:
            grouped[record.expert].append(record)
        self._records = {
            expert: tuple(sorted(items, key=lambda item: item.name))
            for expert, items in grouped.items()
        }

        reader = open_reader(
            self.pack_path,
            mode=reader_mode,
            direct_alignment=direct_alignment,
        )
        try:
            self.file_identity = reader.identity
            if self.file_identity.size != self.pack_bytes:
                raise MirageError(
                    f"Expert pack size differs: "
                    f"{self.file_identity.size} != {self.pack_bytes}"
                )
            receipt_verified = False
            if binding_receipt is not None:
                receipt = load_local_binding_receipt(
                    binding_receipt.expanduser().resolve()
                )
                expected = {
                    "package_kind": self.package_kind,
                    "index_sha256": self.index_sha256,
                    "model_id": self.model_id,
                    "revision": self.revision,
                    "layout_sha256": self.layout_sha256,
                    "owner": self.owner,
                    "pack_relative_path": "experts.pack",
                    "pack_sha256": self.pack_sha256,
                }
                for field, expected_value in expected.items():
                    if getattr(receipt, field) != expected_value:
                        raise MirageError(f"binding receipt has stale {field}")
                if not receipt.content_verified:
                    raise MirageError("binding receipt did not verify pack content")
                if receipt.file != self.file_identity:
                    raise MirageError("binding receipt has stale local file identity")
                receipt_verified = True
            if verify_pack:
                if _sha256_reader(reader, self.pack_bytes) != self.pack_sha256:
                    raise MirageError("Expert pack sha256 does not match its index")
                receipt_verified = True
        except Exception:
            reader.close()
            raise
        reader.reset_stats()
        self._reader = reader
        self.content_verified = receipt_verified

    def __enter__(self) -> PackedBlockStore:  # noqa: PYI034
        self._require_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __del__(self) -> None:
        reader = getattr(self, "_reader", None)
        if reader is not None:
            try:
                reader.close()
            except OSError:
                pass
            self._reader = None

    def _require_open(self):
        reader = getattr(self, "_reader", None)
        if reader is None:
            raise MirageError("Packed Block Store is closed")
        return reader

    def close(self) -> None:
        reader = getattr(self, "_reader", None)
        if reader is not None:
            reader.close()
            self._reader = None

    def io_snapshot(self) -> ReadStats:
        return self._require_open().snapshot()

    def drop_file_cache(self) -> None:
        self._require_open().drop_file_cache()

    def binding_receipt(self) -> LocalBindingReceipt:
        self._require_open()
        return LocalBindingReceipt(
            schema_version=1,
            package_kind=self.package_kind,
            index_sha256=self.index_sha256,
            model_id=self.model_id,
            revision=self.revision,
            layout_sha256=self.layout_sha256,
            owner=self.owner,
            pack_relative_path="experts.pack",
            pack_sha256=self.pack_sha256,
            content_verified=self.content_verified,
            reader_mode=self._require_open().mode,
            resolved_path=str(self.pack_path),
            file=self.file_identity,
        )

    def write_binding_receipt(self, path: Path) -> LocalBindingReceipt:
        if not self.content_verified:
            raise MirageError("cannot publish a binding receipt before content verification")
        receipt = self.binding_receipt()
        _write_json_atomic(path.expanduser().resolve(), receipt.to_dict())
        return receipt

    def describe(self, expert: ExpertKey) -> ExpertDescriptor:
        try:
            records = self._records[expert]
        except KeyError as exc:
            raise MirageError(f"Block Store has no Expert Block: {expert}") from exc
        return ExpertDescriptor(expert, sum(item.length for item in records))

    @property
    def available_experts(self) -> tuple[ExpertKey, ...]:
        return tuple(sorted(self._records))

    def load(self, expert: ExpertKey) -> ExpertPayload:
        self.describe(expert)
        reader = self._require_open()
        tensors: list[TensorPayload] = []
        for record in self._records[expert]:
            tensors.append(
                TensorPayload(
                    name=record.name,
                    dtype=record.dtype,
                    shape=record.shape,
                    data=reader.read_exact(
                        record.offset, record.length, record.name
                    ),
                )
            )
        return ExpertPayload(expert=expert, tensors=tuple(tensors))
