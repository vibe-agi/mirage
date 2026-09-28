from __future__ import annotations

import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

FIXTURE_DIR = Path(__file__).parent
sys.path.insert(0, str(FIXTURE_DIR))

from resident_evidence import (
    ResidentEvidenceError,
    compile_bridge_resident_evidence,
    select_bridge_recipes,
)

from mirage.errors import MirageError


@dataclass(frozen=True)
class _Recipe:
    recipe_id: str
    transform_id: str
    view_ids: tuple[str, ...]


class BridgeResidentEvidenceTests(unittest.TestCase):
    def test_invalid_plan_is_rejected_before_any_target_source_is_opened(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = root / "plan.json"
            plan.write_text("{}\n")
            with self.assertRaisesRegex(MirageError, "missing"):
                compile_bridge_resident_evidence(root, plan)

    def _recipes(self) -> tuple[_Recipe, ...]:
        return (
            _Recipe("unrelated", "identity", ("resident.layer.3.input_norm.gamma",)),
            _Recipe(
                "router",
                "identity",
                ("resident.layer.3.router.weight",),
            ),
            _Recipe(
                "correction",
                "identity",
                ("resident.layer.3.router.correction_bias",),
            ),
            _Recipe(
                "gate-up",
                "deepgemm",
                (
                    "resident.layer.3.shared.gate_up.weight",
                    "resident.layer.3.shared.gate_up.inverse_scale",
                ),
            ),
            _Recipe(
                "down",
                "deepgemm",
                (
                    "resident.layer.3.shared.down.weight",
                    "resident.layer.3.shared.down.inverse_scale",
                ),
            ),
        )

    def test_selects_four_plan_ordered_atomic_recipes(self) -> None:
        selected = select_bridge_recipes(self._recipes())
        self.assertEqual(
            [recipe.recipe_id for recipe in selected],
            ["router", "correction", "gate-up", "down"],
        )

    def test_missing_duplicate_or_partially_overlapping_recipe_fails_closed(
        self,
    ) -> None:
        recipes = self._recipes()
        cases = (
            recipes[:-1],
            recipes + (recipes[1],),
            recipes[:-2]
            + (
                _Recipe(
                    "partial-gate",
                    "deepgemm",
                    ("resident.layer.3.shared.gate_up.weight",),
                ),
            )
            + recipes[-1:],
        )
        for index, case in enumerate(cases):
            with (
                self.subTest(case=index),
                self.assertRaises(ResidentEvidenceError),
            ):
                select_bridge_recipes(case)


if __name__ == "__main__":
    unittest.main()
