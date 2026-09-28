from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from test_inspection import write_model

from mirage.block_store import ExpertDescriptor, MemoryBlockStore, PackedBlockStore
from mirage.errors import MirageError
from mirage.evm import ExactExpertVirtualMemory
from mirage.inspection import inspect_model
from mirage.model import ExpertKey
from mirage.ownership import plan_expert_ownership
from mirage.packing import pack_owner
from mirage.physical import build_physical_manifest


class ExactExpertVirtualMemoryTest(unittest.TestCase):
    def test_failed_block_read_never_publishes_resident_state(self) -> None:
        expert = ExpertKey(0, 0)

        class FailingStore:
            def describe(self, requested):
                return ExpertDescriptor(requested, 2)

            def load(self, requested):
                raise MirageError(f"injected short read: {requested}")

        runtime = ExactExpertVirtualMemory(FailingStore(), capacity_bytes=2)
        with self.assertRaisesRegex(MirageError, "short read"):
            runtime.acquire((expert,))
        snapshot = runtime.snapshot()
        self.assertEqual(snapshot.resident_bytes, 0)
        self.assertEqual(snapshot.resident_experts, ())
        self.assertEqual(snapshot.pinned_experts, ())
        self.assertEqual(snapshot.materializations, 0)

    def setUp(self) -> None:
        self.a = ExpertKey(0, 0)
        self.b = ExpertKey(0, 1)
        self.c = ExpertKey(0, 2)
        self.store = MemoryBlockStore({self.a: b"aa", self.b: b"bb", self.c: b"cc"})

    def test_fault_then_hit_and_lease_release(self) -> None:
        runtime = ExactExpertVirtualMemory(self.store, capacity_bytes=4)
        with runtime.acquire((self.a,)) as lease:
            self.assertEqual(lease.blocks[self.a].resident_bytes, 2)
            self.assertEqual(runtime.snapshot().pinned_experts, (self.a,))
        with runtime.acquire((self.a,)):
            pass
        snapshot = runtime.snapshot()
        self.assertEqual(snapshot.expert_faults, 1)
        self.assertEqual(snapshot.exact_hits, 1)
        self.assertEqual(snapshot.materializations, 1)

    def test_prefetch_avoids_fault_without_evicting_exact_state(self) -> None:
        runtime = ExactExpertVirtualMemory(self.store, capacity_bytes=4)
        receipt = runtime.prefetch((self.a, self.b))
        self.assertEqual((receipt.materialized, receipt.skipped), (2, 0))
        skipped = runtime.prefetch((self.c,))
        self.assertEqual(skipped.skipped, 1)
        with runtime.acquire((self.a, self.b)):
            pass
        snapshot = runtime.snapshot()
        self.assertEqual(snapshot.expert_faults, 0)
        self.assertEqual(snapshot.exact_hits, 2)
        self.assertEqual(snapshot.evictions, 0)

    def test_exact_fault_evicts_least_recently_used_unpinned_block(self) -> None:
        runtime = ExactExpertVirtualMemory(self.store, capacity_bytes=4)
        with runtime.acquire((self.a, self.b)):
            pass
        with runtime.acquire((self.a,)):
            pass
        with runtime.acquire((self.c,)):
            pass
        snapshot = runtime.snapshot()
        self.assertEqual(snapshot.resident_experts, (self.a, self.c))
        self.assertEqual(snapshot.evictions, 1)

    def test_pinned_block_cannot_be_evicted(self) -> None:
        runtime = ExactExpertVirtualMemory(self.store, capacity_bytes=2)
        lease = runtime.acquire((self.a,))
        with self.assertRaisesRegex(MirageError, "evictable"):
            runtime.acquire((self.b,))
        lease.release()
        with runtime.acquire((self.b,)):
            pass

    def test_oversized_working_set_fails_before_materialization(self) -> None:
        runtime = ExactExpertVirtualMemory(self.store, capacity_bytes=2)
        with self.assertRaisesRegex(MirageError, "working set"):
            runtime.acquire((self.a, self.b))
        self.assertEqual(runtime.snapshot().materializations, 0)

    def test_packed_block_store_satisfies_same_runtime_interface(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            packed = root / "packed"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a",))
            manifest = build_physical_manifest(inspection, ownership)
            pack_owner(manifest, model, "a", packed)
            store = PackedBlockStore(packed, expected_owner="a", verify_pack=True)
            runtime = ExactExpertVirtualMemory(store, capacity_bytes=4)
            expert = ExpertKey(3, 0)
            with runtime.acquire((expert,)) as lease:
                payload = lease.blocks[expert]
                self.assertEqual(payload.resident_bytes, 2)
                self.assertEqual(payload.tensors[0].data, b"ex")


if __name__ == "__main__":
    unittest.main()
