import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from target_batch_reference import routed_difference_probe as probe


class RoutedDifferenceProbeTest(unittest.TestCase):
    def setUp(self):
        self.root = probe.s.REPO / "reports/glm53-753b-routed-batch-value-20260918/a1"

    def test_actual_A1_binds_all_roles_sources_and_branch_inputs(self):
        files, a1, raw = probe.load_a1(self.root)
        files.reverify()
        self.assertEqual(len(raw), 3)
        self.assertEqual(len(raw["m2"]["input_hidden"]), 24576)
        self.assertEqual(a1["layers"][3]["indexer_source_layer"], 2)

    def test_receipt_cannot_be_substituted(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / "receipt.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                probe.load_a1(root)

    def test_missing_role_and_changed_source_binding_reject(self):
        receipt_bytes = (self.root / "receipt.json").read_bytes()
        parse = probe.frozen.json_object
        original = parse(receipt_bytes)
        for change in ("missing_role", "source_sha", "wrong_shape"):
            bad = copy.deepcopy(original)
            if change == "missing_role":
                del bad["layers"][3]["cases"]["m2"]["artifacts"]["before_mla_cache"]
            elif change == "source_sha":
                first = next(iter(bad["implementation"]["source_sha256"]))
                bad["implementation"]["source_sha256"][first] = "0" * 64
            else:
                bad["layers"][3]["cases"]["m2"]["artifacts"]["input_hidden"]["shape"] = [1, 12288]
            def altered_receipt(data):
                return bad if data == receipt_bytes else parse(data)
            with self.subTest(change=change), patch.object(probe.frozen, "json_object", side_effect=altered_receipt):
                with self.assertRaises((RuntimeError, ValueError)):
                    probe.load_a1(self.root)


if __name__ == "__main__":
    unittest.main()
