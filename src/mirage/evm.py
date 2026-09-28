"""Executable reference model for Exact Expert Virtual Memory semantics."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from threading import RLock

from .block_store import BlockStore, ExpertPayload
from .errors import MirageError
from .model import ExpertKey


@dataclass(frozen=True)
class RuntimeSnapshot:
    capacity_bytes: int
    resident_bytes: int
    resident_experts: tuple[ExpertKey, ...]
    pinned_experts: tuple[ExpertKey, ...]
    exact_hits: int
    expert_faults: int
    materializations: int
    prefetch_hits: int
    prefetch_materializations: int
    prefetch_skips: int
    evictions: int


@dataclass(frozen=True)
class PrefetchReceipt:
    requested: int
    hits: int
    materialized: int
    skipped: int


@dataclass
class _ArenaEntry:
    payload: ExpertPayload
    pin_count: int
    last_use: int


class ExpertLease:
    def __init__(
        self,
        runtime: ExactExpertVirtualMemory,
        blocks: Mapping[ExpertKey, ExpertPayload],
    ) -> None:
        self._runtime = runtime
        self.blocks = dict(blocks)
        self._released = False

    def __enter__(self) -> ExpertLease:  # noqa: PYI034
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()

    def release(self) -> None:
        self._runtime.release(self)


class ExactExpertVirtualMemory:
    """Synchronous correctness reference for Page Table and Arena behavior."""

    def __init__(self, store: BlockStore, *, capacity_bytes: int) -> None:
        if capacity_bytes <= 0:
            raise MirageError("Expert Arena capacity must be positive")
        self._store = store
        self._capacity = capacity_bytes
        self._entries: dict[ExpertKey, _ArenaEntry] = {}
        self._resident_bytes = 0
        self._clock = 0
        self._lock = RLock()
        self._exact_hits = 0
        self._faults = 0
        self._materializations = 0
        self._prefetch_hits = 0
        self._prefetch_materializations = 0
        self._prefetch_skips = 0
        self._evictions = 0

    def _touch(self, entry: _ArenaEntry) -> None:
        self._clock += 1
        entry.last_use = self._clock

    def _evict_until(self, required_bytes: int) -> None:
        while self._resident_bytes + required_bytes > self._capacity:
            candidates = [
                (entry.last_use, expert)
                for expert, entry in self._entries.items()
                if entry.pin_count == 0
            ]
            if not candidates:
                raise MirageError(
                    "Expert Arena has insufficient evictable capacity for Expert Fault"
                )
            _, victim = min(candidates)
            removed = self._entries.pop(victim)
            self._resident_bytes -= removed.payload.resident_bytes
            self._evictions += 1

    def _materialize(self, expert: ExpertKey, *, evict: bool) -> ExpertPayload | None:
        descriptor = self._store.describe(expert)
        if descriptor.resident_bytes > self._capacity:
            raise MirageError(
                f"Expert Block exceeds Arena capacity: "
                f"{descriptor.resident_bytes} > {self._capacity}"
            )
        if self._resident_bytes + descriptor.resident_bytes > self._capacity:
            if not evict:
                return None
            self._evict_until(descriptor.resident_bytes)
        payload = self._store.load(expert)
        if (
            payload.expert != expert
            or payload.resident_bytes != descriptor.resident_bytes
        ):
            raise MirageError(
                f"Block Store payload does not match descriptor: {expert}"
            )
        entry = _ArenaEntry(payload=payload, pin_count=0, last_use=0)
        self._touch(entry)
        self._entries[expert] = entry
        self._resident_bytes += payload.resident_bytes
        self._materializations += 1
        return payload

    def acquire(self, experts: Iterable[ExpertKey]) -> ExpertLease:
        """Resolve Expert Faults and pin every requested block until release."""
        requested = tuple(dict.fromkeys(experts))
        if not requested:
            raise MirageError("acquire requires at least one Expert Key")
        with self._lock:
            required = sum(
                self._store.describe(key).resident_bytes for key in requested
            )
            if required > self._capacity:
                raise MirageError(
                    f"requested Expert working set exceeds Arena capacity: "
                    f"{required} > {self._capacity}"
                )
            pinned: list[ExpertKey] = []
            blocks: dict[ExpertKey, ExpertPayload] = {}
            try:
                for expert in requested:
                    entry = self._entries.get(expert)
                    if entry is None:
                        self._faults += 1
                        payload = self._materialize(expert, evict=True)
                        assert payload is not None
                        entry = self._entries[expert]
                    else:
                        self._exact_hits += 1
                    entry.pin_count += 1
                    self._touch(entry)
                    pinned.append(expert)
                    blocks[expert] = entry.payload
            except Exception:
                for expert in pinned:
                    self._entries[expert].pin_count -= 1
                raise
            return ExpertLease(self, blocks)

    def prefetch(self, experts: Iterable[ExpertKey]) -> PrefetchReceipt:
        """Materialize hints only into free Arena capacity; never evict exact state."""
        requested = tuple(dict.fromkeys(experts))
        hits = materialized = skipped = 0
        with self._lock:
            for expert in requested:
                entry = self._entries.get(expert)
                if entry is not None:
                    hits += 1
                    self._prefetch_hits += 1
                    self._touch(entry)
                    continue
                payload = self._materialize(expert, evict=False)
                if payload is None:
                    skipped += 1
                    self._prefetch_skips += 1
                else:
                    materialized += 1
                    self._prefetch_materializations += 1
        return PrefetchReceipt(len(requested), hits, materialized, skipped)

    def release(self, lease: ExpertLease) -> None:
        with self._lock:
            if lease._runtime is not self:
                raise MirageError("Expert Lease belongs to another Runtime")
            if lease._released:
                raise MirageError("Expert Lease was already released")
            for expert in lease.blocks:
                entry = self._entries.get(expert)
                if entry is None or entry.pin_count <= 0:
                    raise MirageError(f"leased Expert is not pinned: {expert}")
                entry.pin_count -= 1
            lease._released = True

    def snapshot(self) -> RuntimeSnapshot:
        with self._lock:
            return RuntimeSnapshot(
                capacity_bytes=self._capacity,
                resident_bytes=self._resident_bytes,
                resident_experts=tuple(sorted(self._entries)),
                pinned_experts=tuple(
                    sorted(
                        expert
                        for expert, entry in self._entries.items()
                        if entry.pin_count
                    )
                ),
                exact_hits=self._exact_hits,
                expert_faults=self._faults,
                materializations=self._materializations,
                prefetch_hits=self._prefetch_hits,
                prefetch_materializations=self._prefetch_materializations,
                prefetch_skips=self._prefetch_skips,
                evictions=self._evictions,
            )
