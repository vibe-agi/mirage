"""Bind numerical comparisons to explicit reference identities, not arbitrary scripts."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import compare_continuation as comparison


class ReferenceIdentityTest(unittest.TestCase):
    def test_route_union_is_not_per_token_agreement(self):
        left = np.array([[[1, 2], [3, 4]], [[1, 2], [1, 2]]], dtype=np.int32)
        swapped = left[:, ::-1].copy()
        self.assertFalse(np.array_equal(left, swapped))
        self.assertEqual(comparison.route_union_metrics(left, swapped), {
            "native_unique_routes": 6, "official_unique_routes": 6,
            "route_intersection": 6, "route_agreement": 1.0})
        changed = swapped.copy()
        changed[1, 0, 0] = 5
        record = comparison.route_union_metrics(left, changed)
        self.assertEqual(record["route_agreement"], 6 / 7)
        with self.assertRaisesRegex(ValueError, "shape differs"):
            comparison.route_union_metrics(left, changed[:, :1])

    def test_single_router_contract_rejects_missing_disabled_and_wrong_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "official_chunked_prefill_tp2_oracle.py").write_bytes(b"pinned fixture")
            dispatch = {
                "kind": "single-provider-router-result",
                "router_evaluations_per_layer": 1,
                "unloaded_expert_guard": True,
                "single_router_evaluation": True,
                "load_and_dispatch_closure": True,
                "chunk_driver_sha256": comparison.sha(root / "official_chunked_prefill_tp2_oracle.py"),
                "helper_sha256": "helper fixture",
                "wrapper_sha256": "wrapper fixture",
            }
            with patch.object(comparison, "EVIDENCE", root):
                comparison.check_router_dispatch(dispatch, "helper fixture", "wrapper fixture")
                for key in dispatch:
                    with self.subTest(missing=key):
                        bad = {k: v for k, v in dispatch.items() if k != key}
                        with self.assertRaisesRegex(ValueError, "provenance differs"):
                            comparison.check_router_dispatch(bad, "helper fixture", "wrapper fixture")
                for key, value in (("router_evaluations_per_layer", True),
                                   ("unloaded_expert_guard", False),
                                   ("helper_sha256", "different"),
                                   ("wrapper_sha256", "different"),
                                   ("chunk_driver_sha256", "different")):
                    with self.subTest(key=key, value=value):
                        with self.assertRaisesRegex(ValueError, "provenance differs"):
                            comparison.check_router_dispatch({**dispatch, key: value}, "helper fixture",
                                                             "wrapper fixture")

    def test_named_runner_prefix_and_location_are_bound(self):
        names = ("official_full_position0_tp2_oracle.py",
                 "official_chunked_prefill_tp2_oracle.py",
                 "official_single_route_chunked_tp2_oracle.py")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in names:
                (root / name).touch()
            (root / "unrelated.py").touch()
            outside = root / "outside"
            outside.mkdir()
            (outside / names[2]).touch()
            with patch.object(comparison, "EVIDENCE", root):
                self.assertIn("official-tp2", comparison.reference_kind(16, root / names[0]))
                self.assertNotIn("single-route", comparison.reference_kind(32, root / names[1]))
                self.assertIn("single-route", comparison.reference_kind(32, root / names[2]))
                for prefix, runner in ((16, root / names[2]), (32, root / names[0]),
                                       (48, root / names[1]), (32, root / "unrelated.py"),
                                       (32, outside / names[2])):
                    with self.subTest(prefix=prefix, runner=runner):
                        with self.assertRaisesRegex(ValueError, "explicitly selected"):
                            comparison.reference_kind(prefix, runner)


if __name__ == "__main__":
    unittest.main()
