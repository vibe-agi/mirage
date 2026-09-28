"""Retained, descriptor-checked source tensor reads for Offline Build."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .errors import MirageError
from .inspection import TensorRecord
from .io_reader import BufferedPreadReader
from .package import SourceTensorIdentity

if TYPE_CHECKING:
    from .physical import ExpertBlock, PhysicalManifest


@dataclass(frozen=True)
class SourceTensorPayload:
    payload: bytes
    identity: SourceTensorIdentity


class SourceTensorReader:
    """Open each required shard once and permit only declared tensor ranges."""

    def __init__(
        self,
        source_root: Path,
        shard_file_bytes: dict[str, int],
        records: tuple[TensorRecord, ...],
    ) -> None:
        self._root = source_root.expanduser().resolve()
        self._allowed = frozenset(records)
        if not self._allowed:
            raise MirageError("Source Tensor Reader requires at least one tensor")
        names = sorted({record.shard for record in records})
        self._readers: dict[str, BufferedPreadReader] = {}
        try:
            for name in names:
                relative = Path(name)
                if (
                    relative.is_absolute()
                    or relative == Path(".")
                    or ".." in relative.parts
                ):
                    raise MirageError(
                        f"source shard is not a safe relative path: {name}"
                    )
                expected_size = shard_file_bytes.get(name)
                if (
                    isinstance(expected_size, bool)
                    or not isinstance(expected_size, int)
                    or expected_size <= 0
                ):
                    raise MirageError(f"source shard is absent from inventory: {name}")
                reader = BufferedPreadReader(self._root / relative)
                if reader.identity.size != expected_size:
                    reader.close()
                    raise MirageError(f"source shard size differs for {name}")
                self._readers[name] = reader
        except BaseException:
            self.close()
            raise

    @classmethod
    def for_expert_blocks(
        cls,
        source_root: Path,
        manifest: PhysicalManifest,
        blocks: tuple[ExpertBlock, ...],
    ) -> SourceTensorReader:
        expected_sizes = {item.shard: item.file_bytes for item in manifest.shards}
        records = tuple(record for block in blocks for record in block.tensors)
        return cls(source_root, expected_sizes, records)

    def read(self, record: TensorRecord) -> SourceTensorPayload:
        if record not in self._allowed:
            raise MirageError(f"source tensor descriptor was not declared: {record.name}")
        try:
            reader = self._readers[record.shard]
        except KeyError as exc:
            raise MirageError(
                f"source shard descriptor is not retained: {record.shard}"
            ) from exc
        payload = reader.read_exact(record.offset, record.storage_bytes, record.name)
        return SourceTensorPayload(
            payload=payload,
            identity=SourceTensorIdentity(
                name=record.name,
                shard=record.shard,
                offset=record.offset,
                length=record.storage_bytes,
                sha256=hashlib.sha256(payload).hexdigest(),
            ),
        )

    def close(self) -> None:
        for reader in self._readers.values():
            reader.close()
        self._readers.clear()

    def __enter__(self) -> SourceTensorReader:  # noqa: PYI034
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
