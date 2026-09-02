from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mirage.errors import MirageError
from mirage.mapping import fit_correspondence
from mirage.model import (
    Candidate,
    EventKey,
    ExpertKey,
    ExpertLayout,
    MapFitConfig,
    RouteEvent,
    SimulationConfig,
)
from mirage.simulator import simulate
from mirage.trace_io import load_execution_map, write_execution_map


def event(
    request: str,
    token: int,
    candidates: tuple[int, ...],
    selected: tuple[int, ...],
) -> RouteEvent:
    return RouteEvent(
        key=EventKey(request, token, 0),
        candidates=tuple(
            Candidate(expert_id=expert, score=float(len(candidates) - rank))
            for rank, expert in enumerate(candidates)
        ),
        selected_expert_ids=frozenset(selected),
    )


class MappingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.training_proxy = (
            event("train-a", 0, (0,), ()),
            event("train-b", 0, (0,), ()),
        )
        self.training_target = (
            event("train-a", 0, (), (2,)),
            event("train-b", 0, (), (2,)),
        )
        self.layout = ExpertLayout(
            resident_bytes={ExpertKey(0, 0): 1, ExpertKey(0, 2): 1}
        )

    def test_learned_map_improves_disjoint_evaluation_ceiling(self) -> None:
        execution_map = fit_correspondence(self.training_proxy, self.training_target)
        source = ExpertKey(0, 0)
        self.assertEqual(execution_map.source_support[source], 2)
        self.assertEqual(execution_map.targets_for(source)[0].expert, ExpertKey(0, 2))
        self.assertEqual(execution_map.targets_for(source)[0].probability, 1.0)

        evaluation_proxy = (event("test", 0, (0,), ()),)
        evaluation_target = (event("test", 0, (), (2,)),)
        config = SimulationConfig(budgets=(1,), window_sizes=(1,))
        identity = simulate(evaluation_proxy, evaluation_target, self.layout, config)
        mapped = simulate(
            evaluation_proxy,
            evaluation_target,
            self.layout,
            config,
            execution_map,
        )
        identity_request = next(
            point for point in identity.curves if point.scope == "request"
        )
        mapped_request = next(
            point for point in mapped.curves if point.scope == "request"
        )
        self.assertEqual(identity_request.candidate_ceiling_recall, 0.0)
        self.assertEqual(mapped_request.candidate_ceiling_recall, 1.0)
        self.assertEqual(
            mapped_request.candidate_ceiling_full_path_coverage,
            1.0,
        )
        self.assertEqual(mapped_request.path_recall, 1.0)
        self.assertEqual(mapped.predictor, "conditional_coactivation")

    def test_unknown_source_does_not_fall_back_to_identity(self) -> None:
        execution_map = fit_correspondence(self.training_proxy, self.training_target)
        proxy = (event("test", 0, (9,), ()),)
        target = (event("test", 0, (), (9,)),)
        layout = ExpertLayout(resident_bytes={ExpertKey(0, 9): 1})
        report = simulate(
            proxy,
            target,
            layout,
            SimulationConfig(budgets=(1,), window_sizes=(1,)),
            execution_map,
        )
        request = next(point for point in report.curves if point.scope == "request")
        self.assertEqual(request.predicted_units, 0)
        self.assertEqual(request.candidate_ceiling_recall, 0.0)

    def test_calibration_request_cannot_be_reused_for_evaluation(self) -> None:
        execution_map = fit_correspondence(self.training_proxy, self.training_target)
        with self.assertRaisesRegex(MirageError, "overlap"):
            simulate(
                self.training_proxy,
                self.training_target,
                self.layout,
                SimulationConfig(budgets=(1,), window_sizes=(1,)),
                execution_map,
            )

    def test_support_filter_and_target_cap(self) -> None:
        proxy = (
            event("a", 0, (0, 1), ()),
            event("b", 0, (0,), ()),
        )
        target = (
            event("a", 0, (), (2, 3)),
            event("b", 0, (), (2,)),
        )
        execution_map = fit_correspondence(
            proxy,
            target,
            MapFitConfig(min_support=2, max_targets_per_source=1),
        )
        self.assertEqual(set(execution_map.entries), {ExpertKey(0, 0)})
        self.assertEqual(
            tuple(item.expert for item in execution_map.entries[ExpertKey(0, 0)]),
            (ExpertKey(0, 2),),
        )

    def test_execution_map_round_trip_and_identity_guard(self) -> None:
        bound_layout = ExpertLayout(
            resident_bytes=self.layout.resident_bytes,
            target_id="target",
            target_sha256="target-sha",
            proxy_id="proxy",
            proxy_sha256="proxy-sha",
        )
        execution_map = fit_correspondence(
            self.training_proxy,
            self.training_target,
            model_metadata=bound_layout,
        )
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "execution-map.json"
            write_execution_map(path, execution_map)
            restored = load_execution_map(path)
        self.assertEqual(restored, execution_map)

        wrong_layout = ExpertLayout(
            resident_bytes=self.layout.resident_bytes,
            target_id="other-target",
            target_sha256="target-sha",
            proxy_id="proxy",
            proxy_sha256="proxy-sha",
        )
        with self.assertRaisesRegex(MirageError, "target id does not match"):
            restored.validate_layout(wrong_layout)

        with self.assertRaisesRegex(MirageError, "layout does not"):
            restored.validate_layout(self.layout)


if __name__ == "__main__":
    unittest.main()
