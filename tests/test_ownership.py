from __future__ import annotations

import unittest

from mirage.errors import MirageError
from mirage.inspection import ModelInspection, TensorCategorySummary
from mirage.model import ExpertKey
from mirage.ownership import plan_expert_ownership


def inspection(experts: dict[ExpertKey, int]) -> ModelInspection:
    categories = tuple(
        TensorCategorySummary(name, 0, 0, ())
        for name in (
            "router",
            "routed_expert",
            "shared_expert",
            "auxiliary_router",
            "auxiliary_expert",
            "auxiliary",
            "other",
        )
    )
    return ModelInspection(
        schema_version=1,
        root="model",
        model_id="model",
        revision="revision",
        architectures=("Model",),
        model_type="model",
        quant_method="fp8",
        quant_scope="",
        hidden_layers=2,
        routed_experts=4,
        experts_per_token=2,
        indexed_tensors=0,
        indexed_storage_bytes=sum(experts.values()),
        observed_storage_bytes=sum(experts.values()),
        layout_sha256="layout",
        router_content_sha256="",
        categories=categories,
        expert_resident_bytes=experts,
        shard_file_bytes={},
        tensor_records=(),
        warnings=(),
    )


class OwnershipTest(unittest.TestCase):
    def test_balances_contiguous_ranges_per_layer(self) -> None:
        values = {
            ExpertKey(layer, expert): 10 for layer in range(2) for expert in range(4)
        }
        plan = plan_expert_ownership(inspection(values), ("a", "b"))
        self.assertEqual([item.resident_bytes for item in plan.owners], [40, 40])
        for layer in range(2):
            layer_assignments = [
                item for item in plan.assignments if item.expert.layer_id == layer
            ]
            self.assertEqual(
                [(item.expert.expert_id, item.owner) for item in layer_assignments],
                [(0, "a"), (1, "a"), (2, "b"), (3, "b")],
            )

    def test_variable_sizes_are_byte_balanced_without_losing_experts(self) -> None:
        values = {
            ExpertKey(0, 0): 2,
            ExpertKey(0, 1): 2,
            ExpertKey(0, 2): 6,
            ExpertKey(0, 3): 6,
        }
        plan = plan_expert_ownership(inspection(values), ("a", "b"))
        self.assertEqual(
            {item.expert for item in plan.assignments},
            set(values),
        )
        self.assertEqual(sum(item.resident_bytes for item in plan.owners), 16)

    def test_rejects_duplicate_owners(self) -> None:
        values = {ExpertKey(0, expert): 1 for expert in range(2)}
        with self.assertRaisesRegex(MirageError, "unique"):
            plan_expert_ownership(inspection(values), ("same", "same"))

    def test_striped_policy_breaks_contiguous_id_correlation(self) -> None:
        values = {ExpertKey(0, expert): 2 for expert in range(8)}
        plan = plan_expert_ownership(
            inspection(values), ("west", "east"), policy="striped"
        )
        self.assertEqual(plan.policy, "striped_per_layer_byte_balance")
        self.assertEqual(
            [(item.expert.expert_id, item.owner) for item in plan.assignments],
            [
                (0, "west"),
                (1, "east"),
                (2, "west"),
                (3, "east"),
                (4, "west"),
                (5, "east"),
                (6, "west"),
                (7, "east"),
            ],
        )
        self.assertEqual([item.resident_bytes for item in plan.owners], [8, 8])

    def test_rejects_unknown_ownership_policy(self) -> None:
        values = {ExpertKey(0, expert): 2 for expert in range(2)}
        with self.assertRaisesRegex(MirageError, "ownership policy"):
            plan_expert_ownership(
                inspection(values), ("west", "east"), policy="unknown"
            )


if __name__ == "__main__":
    unittest.main()
