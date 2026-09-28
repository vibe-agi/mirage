from __future__ import annotations

import unittest

from mirage.agreement import compare_routes
from mirage.errors import MirageError
from mirage.model import Candidate, EventKey, RouteEvent


def event(
    token: int,
    layer: int,
    candidates: tuple[int, ...],
    selected: tuple[int, ...],
) -> RouteEvent:
    return RouteEvent(
        key=EventKey("request", token, layer),
        candidates=tuple(
            Candidate(expert_id=value, score=float(len(candidates) - index))
            for index, value in enumerate(candidates)
        ),
        selected_expert_ids=frozenset(selected),
    )


class AgreementTest(unittest.TestCase):
    def test_separates_top_k_drift_from_candidate_ceiling(self) -> None:
        proxy = (
            event(0, 3, (0, 1, 2), ()),
            event(4, 4, (3, 4, 5), ()),
        )
        target = (
            event(0, 3, (), (0, 2)),
            event(4, 4, (), (3, 4)),
        )
        report = compare_routes(proxy, target, position_bucket_tokens=4)
        overall = next(item for item in report.slices if item.scope == "overall")
        self.assertEqual(overall.top_k_recall, 0.75)
        self.assertEqual(overall.candidate_ceiling_recall, 1.0)
        self.assertEqual(overall.exact_top_k_rate, 0.5)
        positions = [item for item in report.slices if item.scope == "position"]
        self.assertEqual([item.key for item in positions], ["0:4", "4:8"])
        requests = [item for item in report.slices if item.scope == "request"]
        self.assertEqual([item.key for item in requests], ["request"])

    def test_rejects_invalid_bucket(self) -> None:
        with self.assertRaisesRegex(MirageError, "positive"):
            compare_routes((), (), position_bucket_tokens=0)


if __name__ == "__main__":
    unittest.main()
