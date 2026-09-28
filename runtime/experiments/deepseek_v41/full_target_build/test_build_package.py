from pathlib import Path
import unittest

from runtime.experiments.deepseek_v41.full_target_build.build_package import _definition


class FullTargetPackageBuildTest(unittest.TestCase):
    def test_frozen_plan_closes_full_model_build_inputs(self):
        evidence = (Path(__file__).resolve().parents[4] /
                    "reports/deepseek-v41-flash-admission-20260919")
        (_raw, build, _inspection, _contract, plan,
         ownership, recipes) = _definition(
            evidence, evidence / "full-target-build/plan.json")
        self.assertEqual((len(plan["nodes"]), len(plan["routed_domains"])), (247, 40))
        self.assertEqual((len(plan["resident_operands"]), len(recipes)), (1443, 1179))
        self.assertEqual(len(ownership.assignments), 15_360)
        self.assertEqual(build["output_budget"]["expert_bytes_by_owner"], {
            "head": 144_388_915_200, "worker": 144_388_915_200,
        })


if __name__ == "__main__":
    unittest.main()
