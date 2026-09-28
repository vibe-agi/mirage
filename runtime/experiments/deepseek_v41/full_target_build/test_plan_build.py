from pathlib import Path
import unittest

from runtime.experiments.deepseek_v41.full_target_build.plan_build import make_plan


class FullTargetBuildPlanTest(unittest.TestCase):
    def test_official_text_plan_closes_source_and_central_runtime_budget(self):
        evidence = (Path(__file__).resolve().parents[4] /
                    "reports/deepseek-v41-flash-admission-20260919")
        plan = make_plan(evidence)
        totals = plan["source_totals"]
        self.assertEqual((totals["required_shards"], totals["skipped_shards"]), (44, 4))
        self.assertEqual(totals["resident_source"], 9_846_687_168)
        self.assertEqual(totals["engram_table"], 202_758_032_400)
        self.assertEqual(totals["expert_head"], 144_388_915_200)
        self.assertEqual(totals["expert_worker"], 144_388_915_200)
        self.assertEqual(plan["output_budget"]["resident_views"], 1443)
        self.assertEqual(plan["output_budget"]["resident_bytes_before_alignment"],
                         12_544_404_736)
        layer_shards = [item for item in plan["shards"]
                        if any(key.startswith("expert_") for key in item["roles"])]
        self.assertEqual(len(layer_shards), 40)
        self.assertTrue(all(len(item["text_layers"]) == 1 for item in layer_shards))
        engram = [item for item in plan["shards"]
                  if "retain_as_random_access_artifact_on" in item]
        self.assertEqual([(item["text_layers"], item["retain_as_random_access_artifact_on"])
                          for item in engram], [([1], "head"), ([14], "head")])
        post_build = plan["output_budget"]["post_build_by_owner"]
        self.assertEqual(post_build["worker"]["resident_package_bytes_before_alignment"], 0)
        self.assertEqual(post_build["worker"]["engram_artifact_bytes"], 0)
        self.assertEqual(post_build["head"]["resident_package_bytes_before_alignment"],
                         12_544_404_736)


if __name__ == "__main__":
    unittest.main()
