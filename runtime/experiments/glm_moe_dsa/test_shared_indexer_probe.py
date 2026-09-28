"""Byte comparison tests, not a CUDA or original-reference qualification."""

import unittest
from types import SimpleNamespace

import shared_indexer_probe as probe
from shared_indexer_probe import compare_state_bytes


class SharedStateComparisonTest(unittest.TestCase):
    def test_restored_raw_bytes_are_not_passed_to_a_json_comparator(self):
        probe.require_same_bytes(b"\x00\xff\x80", b"\x00\xff\x80", "restored cache")
        with self.assertRaisesRegex(ValueError, "restored cache byte offset 1"):
            probe.require_same_bytes(b"\x00\x00\x80", b"\x00\xff\x80", "restored cache")
        for value in (bytearray(b"abc"), memoryview(b"abc"), b"ab", "abc"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                probe.require_same_bytes(value, b"abc", "original TopK")

    def test_requires_complete_immutable_exact_states(self):
        states = (
            SimpleNamespace(role="hidden", raw=b"abcd"),
            SimpleNamespace(role="topk", raw=b"1234"),
        )
        result = compare_state_bytes(
            states, {"hidden": b"abcd", "topk": b"1234"}, position=63
        )
        self.assertEqual([row["role"] for row in result], ["hidden", "topk"])
        self.assertTrue(all(row["byte_exact"] for row in result))
        for actual in (
            {"hidden": b"abcd"},
            {"hidden": b"abcd", "topk": b"1234", "extra": b""},
            {"hidden": bytearray(b"abcd"), "topk": b"1234"},
            {"hidden": b"abc", "topk": b"1234"},
        ):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                compare_state_bytes(states, actual, position=63)

    def test_mismatch_is_a_failure_with_actual_position_role_and_offset(self):
        states = (SimpleNamespace(role="hidden", raw=b"abcd"),)
        with self.assertRaisesRegex(ValueError, "p64 hidden byte offset 2"):
            compare_state_bytes(states, {"hidden": b"abXd"}, position=64)


if __name__ == "__main__":
    unittest.main()
