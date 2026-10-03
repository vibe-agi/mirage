from __future__ import annotations

import unittest

from mirage.cache_sizing import expert_store_bytes, expert_store_metadata_bytes
from mirage.errors import MirageError

# DeepSeek-V4.1 owner pool on one host: 4,862 LRU + 192 ring slots of
# 18,800,640 B, 7,680 owned blocks, 2 demand contexts, a full-Arena queue.
V41 = dict(slots=4862, stream_slots=192, blocks=7680, demand_slots=2,
           queue_depth=5054, prewarm_blocks=4862)


class ExpertStoreBudgetTest(unittest.TestCase):
    def test_metadata_matches_the_native_ledger_reference(self):
        # Pinned identically by runtime/tests/expert_store_test.cpp
        # (StoreLedger::bytes); a drift on either side fails both tests.
        self.assertEqual(expert_store_metadata_bytes(**V41), 9_798_000)

    def test_arena_holds_cache_and_ring_in_one_allocation(self):
        result = expert_store_bytes(**V41, slot_bytes=18_800_640)
        self.assertEqual(result["cache_bytes"], 4862 * 18_800_640)
        self.assertEqual(result["ring_bytes"], 192 * 18_800_640)
        self.assertEqual(result["arena_bytes"], result["cache_bytes"] + result["ring_bytes"])
        self.assertEqual(result["page_table_bytes"], 7680 * 24)
        self.assertEqual(result["total_bytes"],
                         result["arena_bytes"] + 4095 + result["page_table_bytes"]
                         + result["metadata_bytes"] + 16 * 1024)
        # Metadata stays far below the 16 MiB slack the Rule H budget declares.
        self.assertLess(result["metadata_bytes"], 16 * 1024 * 1024)

    def test_metadata_grows_with_every_bounded_dimension(self):
        base = expert_store_metadata_bytes(**V41)
        for field, value in (("slots", 4863), ("stream_slots", 193), ("blocks", 7681),
                             ("demand_slots", 3), ("queue_depth", 8193),
                             ("prewarm_blocks", 4862)):
            changed = expert_store_metadata_bytes(**{**V41, field: value})
            self.assertGreaterEqual(changed, base, field)

    def test_rejects_invalid_or_unadmittable_geometry(self):
        for field, value in (("slots", 0), ("slots", True), ("stream_slots", -1),
                             ("blocks", 0), ("demand_slots", 1025), ("queue_depth", (1 << 15) + 1),
                             ("prewarm_blocks", 4863)):
            with self.subTest(field=field, value=value), self.assertRaises(MirageError):
                expert_store_metadata_bytes(**{**V41, field: value})
        with self.assertRaisesRegex(MirageError, "demand wave"):
            expert_store_bytes(**{**V41, "queue_depth": 5053}, slot_bytes=18_800_640)
        with self.assertRaisesRegex(MirageError, "power of two"):
            expert_store_bytes(**V41, slot_bytes=18_800_640, alignment=3000)


if __name__ == "__main__":
    unittest.main()
