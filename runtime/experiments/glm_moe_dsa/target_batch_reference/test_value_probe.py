from __future__ import annotations

import unittest

from target_batch_reference import value_probe as probe


class ValueProbeTest(unittest.TestCase):
    def test_boundaries_statistics_and_fail_closed_verification(self):
        events = []

        class Event:
            def record(self):
                events.append("record")

            def synchronize(self):
                events.append("end-sync")

            def elapsed_time(self, other):
                events.append("elapsed")
                return 2.5

        class Cuda:
            @staticmethod
            def Event(**kwargs):
                self.assertEqual(kwargs, {"enable_timing": True})
                events.append("event-create")
                return Event()

            @staticmethod
            def synchronize():
                events.append("restore-sync")

        ticks = iter((10.0, 10.004))

        def clock():
            events.append("clock")
            return next(ticks)

        def execute():
            events.append("execute")
            return {"hidden": b"actual"}

        def verify(result):
            events.append("verify")
            return probe.require_bytes(result, {"hidden": b"actual"})

        gpu, wall, checked = probe.measure(lambda: events.append("restore"), execute, verify, Cuda, clock)
        self.assertEqual(events, ["event-create", "event-create", "restore", "restore-sync", "clock",
                                  "record", "execute", "record", "end-sync", "clock", "elapsed", "verify"])
        self.assertEqual(gpu, 2.5)
        self.assertAlmostEqual(wall, 4.0)
        self.assertEqual(checked["hidden"]["bytes"], 6)
        self.assertEqual(probe.summary(list(range(1, 21)))["p95"], 19)
        self.assertEqual(probe.summary([3., 1., 2.])["median"], 2.)
        for values in ([], [0.], [-1.], [float("nan")], [float("inf")]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                probe.summary(values)
        for expected in ({"hidden": b"wrong"}, {"residual": b"actual"}):
            with self.subTest(expected=expected), self.assertRaises(probe.s.NormRopeSuffixError):
                probe.require_bytes({"hidden": b"actual"}, expected)


if __name__ == "__main__":
    unittest.main()
