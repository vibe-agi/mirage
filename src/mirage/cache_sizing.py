"""Host memory of one Expert store (LRU cache + streaming ring), for Rule H.

Memory Rule H1 (docs/plans/deepseek-v41-agent-design.md §3.2) is derived by
:mod:`mirage.rule_h`; this module supplies the Expert-store term it needs. The
numbers mirror the native Loader ledger exactly: the Arena of LRU cache plus
streaming-ring slots (one mapped host allocation), the device Page Table
(24 bytes per admitted Expert Block) and the upper bound of the store's host
metadata (``StoreLedger`` in ``runtime/src/expert_store.hpp``; static_asserts
keep those constants above the real layouts). Nothing here allocates at
request time: the native store allocates all of it at activation (Rule H2).
"""

from __future__ import annotations

from .errors import MirageError

PAGE_TABLE_ENTRY_BYTES = 24
# runtime/src/expert_store.hpp StoreLedger (keep in sync; the native and
# Python store tests both pin the V4.1 reference value below).
STORE_FIXED_BYTES = 64 * 1024
STORE_PER_SLOT_BYTES = 512
STORE_PER_PAGE_BYTES = 256
STORE_PER_DEMAND_KEY_BYTES = 160
STORE_PER_DEMAND_PAGE_BYTES = 24
STORE_PER_PREFETCH_BYTES = 128
STORE_PREFETCH_HANDLES = 64
STORE_PER_QUEUE_ENTRY_BYTES = 128
STORE_PER_PREWARM_BLOCK_BYTES = 8
# sizeof(RuntimeState) + sizeof(ExpertStore), bounded.
STORE_OBJECT_BYTES = 16 * 1024
MAX_SLOTS = 1 << 20
MAX_QUEUE_DEPTH = 1 << 15


def _count(value: object, label: str, *, positive: bool = False, maximum: int = (1 << 64) - 1) -> int:
    if type(value) is not int or value < (1 if positive else 0) or value > maximum:
        raise MirageError(f"Expert store {label} must be an integer in range")
    return value


def expert_store_metadata_bytes(*, slots: int, stream_slots: int, blocks: int,
                                demand_slots: int, queue_depth: int,
                                prewarm_blocks: int = 0) -> int:
    """Upper bound of the store's host metadata (``StoreLedger::bytes``)."""
    slots = _count(slots, "slots", positive=True, maximum=MAX_SLOTS)
    stream_slots = _count(stream_slots, "stream_slots", maximum=MAX_SLOTS)
    blocks = _count(blocks, "blocks", positive=True)
    demand_slots = _count(demand_slots, "demand_slots", positive=True, maximum=1 << 10)
    queue_depth = _count(queue_depth, "queue_depth", positive=True, maximum=MAX_QUEUE_DEPTH)
    prewarm_blocks = _count(prewarm_blocks, "prewarm_blocks", maximum=slots)
    arena_slots = slots + stream_slots
    queue = 1
    while queue < queue_depth:
        queue <<= 1
    return (STORE_FIXED_BYTES + arena_slots * STORE_PER_SLOT_BYTES
            + blocks * STORE_PER_PAGE_BYTES
            + demand_slots * (arena_slots * STORE_PER_DEMAND_KEY_BYTES
                              + blocks * STORE_PER_DEMAND_PAGE_BYTES)
            + STORE_PREFETCH_HANDLES * STORE_PER_PREFETCH_BYTES
            + queue * 3 * STORE_PER_QUEUE_ENTRY_BYTES
            + prewarm_blocks * STORE_PER_PREWARM_BLOCK_BYTES)


def expert_store_bytes(*, slots: int, stream_slots: int, blocks: int, demand_slots: int,
                       queue_depth: int, slot_bytes: int, prewarm_blocks: int = 0,
                       alignment: int = 4096) -> dict[str, int]:
    """Loader-ledger bytes of one Expert pool: Arena + Page Table + metadata.

    ``slots`` is the LRU cache, ``stream_slots`` the streaming ring, ``blocks``
    the admitted (owner-filtered) Expert Blocks. The total is what the native
    Loader counts for this pool against ``cuda_uma_ceiling_bytes``.
    """
    slot_bytes = _count(slot_bytes, "slot_bytes", positive=True)
    alignment = _count(alignment, "alignment", positive=True)
    if alignment & (alignment - 1):
        raise MirageError("Expert store alignment must be a power of two")
    if queue_depth < min(slots + stream_slots, 1 << 16):
        raise MirageError("Expert store queue depth cannot cover one Arena demand wave")
    metadata = expert_store_metadata_bytes(
        slots=slots, stream_slots=stream_slots, blocks=blocks, demand_slots=demand_slots,
        queue_depth=queue_depth, prewarm_blocks=prewarm_blocks)
    arena = (slots + stream_slots) * slot_bytes
    page_table = blocks * PAGE_TABLE_ENTRY_BYTES
    total = arena + alignment - 1 + page_table + metadata + STORE_OBJECT_BYTES
    return {"arena_bytes": arena, "cache_bytes": slots * slot_bytes,
            "ring_bytes": stream_slots * slot_bytes, "page_table_bytes": page_table,
            "metadata_bytes": metadata, "total_bytes": total}
