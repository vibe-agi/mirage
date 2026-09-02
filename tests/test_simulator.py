from __future__ import annotations

import unittest

from mirage.errors import MirageError
from mirage.model import (
    Candidate,
    EventKey,
    ExpertKey,
    ExpertLayout,
    RouteEvent,
    SimulationConfig,
)
from mirage.simulator import simulate


def event(
    request: str,
    token: int,
    layer: int,
    candidates: tuple[int, ...],
    selected: tuple[int, ...],
) -> RouteEvent:
    return RouteEvent(
        key=EventKey(request, token, layer),
        candidates=tuple(
            Candidate(expert_id=value, score=float(len(candidates) - index))
            for index, value in enumerate(candidates)
        ),
        selected_expert_ids=frozenset(selected),
    )


class SimulatorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.proxy = (
            event("r", 0, 0, (0, 1), (0,)),
            event("r", 0, 1, (0, 1), (0,)),
            event("r", 1, 0, (0, 1), (0,)),
            event("r", 1, 1, (0, 1), (0,)),
        )
        self.target = (
            event("r", 0, 0, (), (0,)),
            event("r", 0, 1, (), (1,)),
            event("r", 1, 0, (), (0,)),
            event("r", 1, 1, (), (1,)),
        )
        self.layout = ExpertLayout(
            resident_bytes={
                ExpertKey(layer, expert): 1 for layer in (0, 1) for expert in (0, 1)
            }
        )

    def test_recall_is_monotonic_with_budget(self) -> None:
        report = simulate(
            self.proxy,
            self.target,
            self.layout,
            SimulationConfig(budgets=(1, 2, 4), window_sizes=(1,)),
        )
        request = [point for point in report.curves if point.scope == "request"]
        self.assertEqual([point.path_recall for point in request], [0.5, 0.5, 1.0])
        self.assertEqual(request[-1].full_path_coverage, 1.0)

    def test_layer_scope_needs_less_memory_than_request_union(self) -> None:
        report = simulate(
            self.proxy,
            self.target,
            self.layout,
            SimulationConfig(budgets=(2,), window_sizes=(1,)),
        )
        points = {point.scope: point for point in report.curves}
        self.assertEqual(points["request"].full_path_coverage, 0.0)
        self.assertEqual(points["layer"].full_path_coverage, 1.0)

    def test_candidate_ceiling_exposes_proxy_miss(self) -> None:
        target = list(self.target)
        target[0] = event("r", 0, 0, (), (2,))
        layout = ExpertLayout(
            resident_bytes={**self.layout.resident_bytes, ExpertKey(0, 2): 1}
        )
        report = simulate(
            self.proxy,
            target,
            layout,
            SimulationConfig(budgets=(10,), window_sizes=(1,)),
        )
        point = next(item for item in report.curves if item.scope == "request")
        self.assertLess(point.candidate_ceiling_recall, 1.0)
        self.assertEqual(point.candidate_ceiling_full_path_coverage, 0.0)
        self.assertEqual(point.path_recall, point.candidate_ceiling_recall)
        self.assertEqual(point.path_miss_rate, 1.0 - point.path_recall)

    def test_mismatched_event_keys_fail_closed(self) -> None:
        with self.assertRaisesRegex(MirageError, "event keys differ"):
            simulate(
                self.proxy,
                self.target[:-1],
                self.layout,
                SimulationConfig(budgets=(1,)),
            )

    def test_variable_sizes_keep_budget_curve_monotonic(self) -> None:
        proxy = (event("r", 0, 0, (0, 1, 2), (0,)),)
        target = (event("r", 0, 0, (), (1, 2)),)
        layout = ExpertLayout(
            resident_bytes={
                ExpertKey(0, 0): 2,
                ExpertKey(0, 1): 1,
                ExpertKey(0, 2): 1,
            }
        )
        report = simulate(
            proxy,
            target,
            layout,
            SimulationConfig(budgets=(1, 2, 3, 4), window_sizes=(1,)),
        )
        recalls = [
            point.path_recall for point in report.curves if point.scope == "request"
        ]
        self.assertEqual(recalls, sorted(recalls))

    def test_micro_recall_does_not_hide_full_path_failure(self) -> None:
        proxy = (
            event("a", 0, 0, (0,), (0,)),
            event("b", 0, 0, (2,), (2,)),
        )
        target = (
            event("a", 0, 0, (), (0, 1)),
            event("b", 0, 0, (), (2, 3)),
        )
        layout = ExpertLayout(
            resident_bytes={ExpertKey(0, expert): 1 for expert in range(4)}
        )
        report = simulate(
            proxy,
            target,
            layout,
            SimulationConfig(budgets=(4,), window_sizes=(1,)),
        )
        request = next(point for point in report.curves if point.scope == "request")
        self.assertEqual(request.path_recall, 0.5)
        self.assertEqual(request.full_path_coverage, 0.0)
        self.assertEqual(request.candidate_ceiling_full_path_coverage, 0.0)


if __name__ == "__main__":
    unittest.main()
