from pathlib import Path
import unittest

from runtime.experiments.deepseek_v41.full_target_build.plan_build import make_plan

EVIDENCE = (Path(__file__).resolve().parents[4] /
            "reports/deepseek-v41-flash-admission-20260919")


@unittest.skipUnless(EVIDENCE.is_dir(), "official V4.1 evidence is not present")
class RankPackageBuildPlanTest(unittest.TestCase):
    def test_rank_plans_close_official_shards_owner_pools_and_engram_role(self):
        plan = make_plan(EVIDENCE)
        self.assertEqual(plan["target"]["max_positions"], 131_072)
        self.assertEqual(plan["target"]["execution_topology"], "spmd-tp2-ep2-v1")
        ranks = plan["ranks"]
        self.assertEqual([item["host"] for item in ranks], ["head", "worker"])
        for rank, item in enumerate(ranks):
            self.assertEqual(item["graph_variant"],
                             f"deepseek-v41-flash-text-decode-tp2-rank{rank}")
            self.assertEqual((item["resident_views"], item["resident_bytes_before_alignment"],
                              item["session_state_bytes"]),
                             (1219, 7_569_627_392 - 1_332_346_880, 425_771_012))
            # S5: the other rank's Indexer halves; storage pair: FP8 wo_a + scales, BF16 head
            self.assertEqual((item["byte_audit"]["official_rank_shard_bytes"],
                              item["byte_audit"]["index_replication_bytes"]),
                             (7_513_252_288 - 1_332_346_880, 22_302_720))
            self.assertEqual(item["expert_pool"], {
                "owner": item["host"], "owned_expert_start": 192 * rank,
                "owned_expert_count": 192, "blocks": 7_680,
                "pack_bytes": 144_388_915_200,
                "payload": "existing owner pack, bind-mounted; never rebuilt or copied"})
        self.assertEqual([(table["layer_id"], table["shard"])
                          for table in ranks[0]["engram_tables"]],
                         [(1, "model-00047-of-00048.safetensors"),
                          (14, "model-00048-of-00048.safetensors")])
        self.assertEqual(ranks[1]["engram_tables"], [])
        self.assertNotEqual(ranks[0]["plan_sha256"], ranks[1]["plan_sha256"])
        self.assertEqual(plan["sources"]["resident_source_bytes"], 9_846_687_168)
        self.assertEqual(len(plan["sources"]["resident_shards"]), 44)

    def test_only_admitted_capacities(self):
        self.assertEqual(make_plan(EVIDENCE, max_positions=1_048_576)["ranks"][1]
                         ["session_state_bytes"], 3_369_123_844)
        with self.assertRaisesRegex(ValueError, "positions"):
            make_plan(EVIDENCE, max_positions=4096)


if __name__ == "__main__":
    unittest.main()
