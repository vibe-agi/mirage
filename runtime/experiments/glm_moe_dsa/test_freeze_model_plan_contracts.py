from __future__ import annotations

import json
import unittest
from pathlib import Path

from freeze_model_plan_contracts import (
    _main_resident_source_bytes,
    build_report,
)

from mirage.errors import MirageError


class FreezeModelPlanContractsTest(unittest.TestCase):
    def test_rejects_duplicate_resident_categories(self) -> None:
        inspection = {
            "categories": [
                {"category": "router", "storage_bytes": 1},
                {"category": "router", "storage_bytes": 2},
                {"category": "shared_expert", "storage_bytes": 3},
                {"category": "other", "storage_bytes": 4},
            ]
        }
        with self.assertRaisesRegex(MirageError, "category is duplicated: router"):
            _main_resident_source_bytes(inspection)

    def test_frozen_report_is_reproducible(self) -> None:
        repository = Path(__file__).resolve().parents[3]
        observed = build_report(
            graph_path=repository / "reports/glm53-753b-fp8-native-graph.json",
            fp8_inspection_path=(repository / "reports/glm53-753b-fp8-inspection.json"),
            bf16_inspection_path=(
                repository / "reports/glm53-753b-bf16-inspection.json"
            ),
            prompt_fixture_path=(
                repository / "reports/glm53-753b-public-prompt-tokens.json"
            ),
            max_sessions=1,
            max_positions=128,
            target_sm="sm_121",
        )
        expected = json.loads(
            # This snapshot includes measured dense, selector and head workspaces;
            # earlier reports remain untouched historical evidence.
            (
                repository
                / "reports/glm53-753b-layer0-workspaces-model-plan-contracts.json"
            ).read_bytes()
        )
        self.assertEqual(observed, expected)


if __name__ == "__main__":
    unittest.main()
