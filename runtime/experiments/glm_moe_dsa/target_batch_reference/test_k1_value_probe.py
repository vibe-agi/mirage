import unittest
from pathlib import Path

from target_batch_reference import k1_value_probe as probe


class K1ReferenceTest(unittest.TestCase):
    def test_feedback_parent_requires_fixed_sha_and_complete_cycle(self):
        class Files:
            def read(self, path, maximum, digest):
                self.digest = digest
                return probe.frozen.encoded({"cycles": [{"cycle": 0, "position": 4,
                    "pending": 358, "layers": [{"layer": n} for n in range(77)]}]})
        files = Files()
        with self.assertRaises(probe.s.NormRopeSuffixError):
            probe.load_b1_state(files, Path("unused"), None)
        self.assertEqual(files.digest, probe.B1_SHA)

    def test_tail_uses_source_roles_not_native_aliases(self):
        raw = {(-1, "final_norm"): b"hidden", (-1, "all_logits"): b"scores",
               (-1, "greedy"): b"token", (-1, "logits"): b"wrong alias"}
        self.assertEqual(probe.tail_reference(raw), (b"hidden", b"scores", b"token"))
        del raw[-1, "all_logits"]
        with self.assertRaises(KeyError):
            probe.tail_reference(raw)

    def test_tail_recovery_rejects_partial_or_other_manifest_before_io(self):
        for manifest in ({"kind": "other", "layers": 78},
                         {"kind": "glm53-k1-complete-layers-tail-recovery", "layers": 7},
                         {"kind": "glm53-k1-complete-layers-tail-recovery", "layers": 78,
                          "layer_receipt_sha256": ["0" * 64] * 77}):
            with self.assertRaises(probe.s.NormRopeSuffixError):
                probe.import_completed_layers(None, None, manifest, None, None, None)


if __name__ == "__main__":
    unittest.main()
