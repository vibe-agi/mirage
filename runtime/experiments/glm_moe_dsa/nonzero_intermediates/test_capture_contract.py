"""Same-profile companion admission, not a numerical implementation."""
from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace

from nonzero_intermediates.capture import (
    require_same_profile,
    require_state_layout,
    source_files,
)


class CaptureContractTests(unittest.TestCase):
    def test_same_bytes_cannot_mask_a_changed_state_dtype_or_shape(self):
        expected = SimpleNamespace(role="hidden", dtype="BF16", shape=(1, 6144))
        require_state_layout(SimpleNamespace(dtype="torch.bfloat16", shape=(1, 6144)), expected)
        for actual in (SimpleNamespace(dtype="torch.bfloat16", shape=(6144,)),
                       SimpleNamespace(dtype="torch.float16", shape=(1, 6144))):
            with self.assertRaises(ValueError):
                require_state_layout(actual, expected)

    def test_reader_pin_migration_is_narrow_and_restored_even_on_failure(self):
        old = {
            "qkv_a_probe.py": "3a47d51044dd835408ecdbcb90ad82b8467adda0aa589db05d8efbe4be9a8e64",
            "verify_resident_operand_oracle.py": "d4f34de21fc5416211dcce37cca899225a9b0e9f691f7389dcc44051109d35a9",
            "untouched.py": "unchanged-pin",
        }
        upstream = SimpleNamespace(_HELPERS=copy.deepcopy(old))
        original = upstream._HELPERS
        calls = []

        def check(*args):
            calls.append(args)
            self.assertEqual(upstream._HELPERS, {
                "qkv_a_probe.py": "d2efdd27f0d6ace4aeb0d1272780b3343ec3ece17159b7ebc2943767eca08319",
                "verify_resident_operand_oracle.py": "a7813b2f694539b9c32817ae3be11bef5baf90f689595aab60ec8872e60bac49",
                "untouched.py": "unchanged-pin",
            })
            raise OSError("actual source hash differs")

        upstream._source_files = check
        with self.assertRaisesRegex(OSError, "actual source hash differs"):
            source_files(upstream, "arguments", "installed-site", "binding")
        self.assertEqual(calls, [("arguments", "installed-site", "binding")])
        self.assertIs(upstream._HELPERS, original)
        self.assertEqual(original, old)
        upstream._HELPERS["qkv_a_probe.py"] = "unknown-old-pin"
        with self.assertRaises(ValueError):
            source_files(upstream, "arguments")
        self.assertEqual(len(calls), 1)

    def test_only_the_documented_offline_helper_transition_is_admitted(self):
        previous = {"math": {"tf32": False, "precision": "highest"},
                    "sources": {"helper_source_sha256": {"aot_freeze_support":
                        "614829fda3288c179183ea997c7c3f4759716987c67681bfe72e7e233e91885b"}}}
        current = copy.deepcopy(previous)
        current["sources"]["helper_source_sha256"]["aot_freeze_support"] = (
            "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380")
        untouched = copy.deepcopy(previous)
        require_same_profile(previous, current)
        self.assertEqual(previous, untouched)
        current["math"]["tf32"] = True
        with self.assertRaises(ValueError):
            require_same_profile(previous, current)


if __name__ == "__main__":
    unittest.main()
