"""Literal producer wire fixtures; these are not model numerical Oracles."""

import hashlib
import json
import struct
import unittest

from nonzero_intermediates.compare import freeze_reference
from nonzero_intermediates.negative_compare import compare_negative
from nonzero_intermediates.test_compare import fixture


def negative_fixture():
    sequence, captures, wire = fixture()
    # Keep the independent fixture's full frame layout, but give the final
    # selector its real N=65, K=2048 causal IDs and padding contract.
    topk = struct.pack("<2048i", *range(65), *([-1] * 1983))
    states = list(sequence.frames[64].states)
    state = states[-1]
    original = bytearray(sequence.expected)
    original[state.output_offset:state.output_offset + 8192] = topk
    states[-1] = state._replace(digest=hashlib.sha256(topk).hexdigest())
    mla = states[3]
    original[mla.output_offset + 42640:mla.output_offset + 43296] = bytes(656)
    states[3] = mla._replace(digest=hashlib.sha256(
        bytes(original[mla.output_offset:mla.output_offset + mla.size])).hexdigest())
    frames = list(sequence.frames)
    frames[64] = frames[64]._replace(
        states=tuple(states), digest=hashlib.sha256(bytes(original[-145920:])).hexdigest())
    sequence = sequence._replace(expected=bytes(original), frames=tuple(frames))
    captures[64]["topk"] = topk
    changed = bytearray(wire)
    changed[9920280:9928472] = topk  # Literal p64 + six-state Top-K offset.
    changed[9782552 + 36864 + 42640:9782552 + 36864 + 43296] = bytes(656)
    # Explicit synthetic Sparse contract: split 0 is finite FP32 1.5;
    # inactive splits retain -infinity sentinels, not arbitrary filler bytes.
    mid_lse = (b"\0\0\xc0\x3f" + b"\0\0\x80\xff" * 31) * 64
    for position, start in ((1, 145920), (63, 9414796), (64, 9782552)):
        captures[position]["mid_lse"] = mid_lse
        changed[start + 293764:start + 301956] = mid_lse
    return freeze_reference(sequence, captures), bytes(changed)


def replace_reference_role(reference, role, raw):
    """Forge valid metadata hashes, so tests exercise semantics, not stale SHA."""
    frame = reference.frames[64]
    parts = frame.states + frame.intermediates
    part = next(p for p in parts if p.role == role)
    changed = bytearray(reference.expected)
    changed[part.output_offset:part.output_offset + part.size] = raw
    replacement = part._replace(digest=hashlib.sha256(raw).hexdigest())
    frame = frame._replace(
        states=tuple(replacement if p.role == role else p for p in frame.states),
        intermediates=tuple(replacement if p.role == role else p for p in frame.intermediates),
        digest=hashlib.sha256(changed[frame.output_offset:]).hexdigest())
    return reference._replace(expected=bytes(changed), frames=reference.frames[:64] + (frame,))


class NegativeComparisonTests(unittest.TestCase):
    full_cases = ("selector_short_length", "sparse_short_length",
                  "future_selected_id", "swapped_mla_pages")

    @classmethod
    def setUpClass(cls):
        cls.reference, cls.control = negative_fixture()

    def test_control_requires_the_entire_original_65_position_wire(self):
        report = compare_negative("control", self.control, self.reference)
        self.assertTrue(report["passed"])
        self.assertEqual(report["bytes"], 10150308)
        self.assertIsNone(report["first_divergence"])
        self.assertEqual(report["divergence_order"], "packed_output")
        self.assertFalse(report["native_execution_verified"])
        self.assertFalse(report["production_device_guard_qualified"])
        self.assertEqual(json.loads(json.dumps(report)), report)

    def test_selector_short_length_checks_the_exact_id_and_valid_logit_prefix(self):
        changed = bytearray(self.control)
        changed[9782552 + 12288] = 255  # A downstream hidden output may differ.
        changed[9782552 + 137728 + 64 * 4:9782552 + 137728 + 65 * 4] = b"\xff" * 4
        changed[9782552 + 227968 + 256:9782552 + 227968 + 260] = b"\x99" * 4
        changed[9782552 + 301956] = 0x90
        changed[10150300:10150304] = b"\x40\0\0\0"
        report = compare_negative("selector_short_length", bytes(changed), self.reference)
        self.assertTrue(report["passed"])
        self.assertEqual(report["prefix_bytes"], 9782552)
        self.assertTrue(report["prefix_byte_exact"])
        self.assertEqual(report["selector_length"], 64)
        self.assertEqual(report["sparse_length"], 65)
        self.assertEqual(report["topk_changed_indices"], [64])
        self.assertEqual(report["valid_logits_compared_bytes"], 256)
        self.assertTrue(report["sparse_output_changed"])
        self.assertEqual(report["first_divergence"]["role"], "hidden")
        self.assertTrue(report["external_producer_evidence_required"])

    def test_selector_cannot_count_nan_or_infinity_as_valid_sparse_output_change(self):
        for bad_bf16 in (0x7F80, 0xFF80, 0x7FC1, 0xFFFF):
            changed = bytearray(self.control)
            changed[9782552 + 137728 + 256:9782552 + 137728 + 260] = b"\xff" * 4
            changed[10150300:10150304] = b"\x40\0\0\0"
            # Test the last value, not only the first element of the output.
            changed[9782552 + 301956 + 65534:9782552 + 301956 + 65536] = struct.pack("<H", bad_bf16)
            with self.subTest(bf16=bad_bf16):
                report = compare_negative("selector_short_length", bytes(changed), self.reference)
                self.assertFalse(report["passed"])
                self.assertIn("sparse_output_finite", report["failed_checks"])

    def test_sparse_short_length_preserves_all_65_selector_ids_and_logits(self):
        changed = bytearray(self.control)
        changed[9782552 + 301956] = 0x90
        changed[10150304:10150308] = b"\x40\0\0\0"
        report = compare_negative("sparse_short_length", bytes(changed), self.reference)
        self.assertTrue(report["passed"])
        self.assertEqual(report["selector_length"], 65)
        self.assertEqual(report["sparse_length"], 64)
        self.assertEqual(report["topk_changed_indices"], [])
        self.assertEqual(report["valid_logits_compared_bytes"], 260)

    def test_future_selected_id_is_only_id_zero_changed_to_the_zero_initialized_row_65(self):
        changed = bytearray(self.control)
        changed[9920280:9920284] = b"\x41\0\0\0"
        changed[9782552 + 301956] = 0x90
        report = compare_negative("future_selected_id", bytes(changed), self.reference)
        self.assertTrue(report["passed"])
        self.assertEqual(report["selector_length"], 65)
        self.assertEqual(report["sparse_length"], 65)
        self.assertEqual(report["topk_changed_indices"], [0])
        self.assertEqual(report["valid_logits_compared_bytes"], 260)
        self.assertTrue(report["checks"]["future_mla_row_zero"])

    def test_swapped_page_result_keeps_the_runtime_caches_ids_and_lengths_unchanged(self):
        changed = bytearray(self.control)
        changed[9782552 + 301956] = 0x90
        report = compare_negative("swapped_mla_pages", bytes(changed), self.reference)
        self.assertTrue(report["passed"])
        self.assertEqual(report["selector_length"], 65)
        self.assertEqual(report["sparse_length"], 65)
        self.assertEqual(report["topk_changed_indices"], [])
        self.assertTrue(report["checks"]["unchanged.model.layers.0.self_attn.attn"])
        self.assertTrue(report["external_producer_evidence_required"])
        self.assertFalse(report["native_execution_verified"])

    def test_out_of_range_wire_is_64_complete_frames_then_the_real_2048_id_audit(self):
        audit = b"\x80\0\0\0" + self.control[9920284:9928472]
        wire = self.control[:9782552] + audit
        report = compare_negative("out_of_range_selected_id", wire, self.reference)
        self.assertTrue(report["passed"])
        self.assertEqual(report["bytes"], 9790744)
        self.assertEqual(report["wire_format"], "prefix64_then_topk_audit")
        self.assertEqual(report["prefix_bytes"], 9782552)
        self.assertEqual(report["topk_changed_indices"], [0])
        self.assertEqual(report["first_divergence"], {
            "kind": "value", "position": 64, "role": "audit_topk",
            "sequence_byte_offset": 9782552, "frame_byte_offset": 0,
            "state_byte_offset": 0, "expected_byte": 0, "actual_byte": 128,
        })
        self.assertFalse(report["production_device_guard_qualified"])
        self.assertFalse(report["native_execution_verified"])
        self.assertTrue(report["external_producer_evidence_required"])

    def test_forged_reference_hashes_cannot_redefine_the_frozen_position_64_ids_or_lengths(self):
        for role, raw in (("topk", bytes(8192)),
                          ("selector_length", b"\x40\0\0\0"),
                          ("sparse_length", b"\x40\0\0\0")):
            forged = replace_reference_role(self.reference, role, raw)
            with self.subTest(role=role), self.assertRaises(ValueError):
                compare_negative("control", forged.expected, forged)

    def test_control_change_reports_a_concrete_failed_check_and_prefix_status(self):
        changed = bytearray(self.control)
        changed[9414796] = 255
        report = compare_negative("control", bytes(changed), self.reference)
        self.assertFalse(report["passed"])
        self.assertEqual(report["failed_checks"], ["control_byte_exact"])
        self.assertFalse(report["prefix_byte_exact"])
        self.assertEqual(report["first_divergence"]["position"], 63)
        self.assertEqual(report["first_divergence"]["role"], "input_hidden")

    def full_wire(self, case):
        # Literal child-output recipes; no descriptors/constants from the
        # implementation under test participate in constructing these bytes.
        patches = {
            "selector_short_length": ((9920536, b"\xff" * 4), (10150300, b"\x40\0\0\0")),
            "sparse_short_length": ((10150304, b"\x40\0\0\0"),),
            "future_selected_id": ((9920280, b"\x41\0\0\0"),),
            "swapped_mla_pages": (),
        }
        changed = bytearray(self.control)
        changed[10084508] = 0x90
        for start, raw in patches[case]:
            changed[start:start + len(raw)] = raw
        return bytes(changed)

    def audit_wire(self):
        return self.control[:9782552] + b"\x80\0\0\0" + self.control[9920284:9928472]

    def test_no_injection_and_changes_only_outside_sparse_output_never_qualify(self):
        for case in self.full_cases:
            for raw in (self.control, self.full_wire(case)):
                changed = bytearray(raw)
                changed[10084508:10150044] = self.control[10084508:10150044]
                changed[9782552 + 12288] = 255
                changed[9782552 + 228228] = 255
                with self.subTest(case=case):
                    report = compare_negative(case, bytes(changed), self.reference)
                    self.assertFalse(report["passed"])
                    self.assertIn("sparse_output_changed", report["failed_checks"])

    def test_each_complete_negative_rejects_each_unchanged_upstream_role_even_with_valid_injection(self):
        roles = (("input_hidden", 12287),
                 ("model.layers.0.self_attn.attn", 120831),
                 ("model.layers.0.self_attn.indexer.k_cache", 137727),
                 ("normalized_q", 150015), ("query", 223743),
                 ("index_q", 227839), ("adjusted_weights", 227967))
        for case in self.full_cases:
            raw = self.full_wire(case)
            for role, frame_offset in roles:
                changed = bytearray(raw)
                changed[9782552 + frame_offset] ^= 1
                with self.subTest(case=case, role=role):
                    report = compare_negative(case, bytes(changed), self.reference)
                    self.assertFalse(report["passed"])
                    self.assertIn("unchanged." + role, report["failed_checks"])

    def test_corruption_anywhere_in_history_and_an_injection_at_position_63_fail_closed(self):
        rows = [(case, self.full_wire(case)) for case in self.full_cases]
        rows.append(("out_of_range_selected_id", self.audit_wire()))
        for case, raw in rows:
            # First frame, p1 intermediates/padding, an interior frame, and
            # final p63 byte: all must stay exact, not merely p63's state.
            for offset in (0, 145919, 145920 + 227968 + 8, 5000000, 9782551):
                changed = bytearray(raw)
                changed[offset] ^= 1
                with self.subTest(case=case, offset=offset):
                    report = compare_negative(case, bytes(changed), self.reference)
                    self.assertFalse(report["passed"])
                    self.assertIn("prefix_byte_exact", report["failed_checks"])
                    self.assertLess(report["first_divergence"]["position"], 64)
                    self.assertEqual(report["first_divergence"]["sequence_byte_offset"], offset)
        moved = bytearray(self.control)
        moved[9414796 + 367748:9414796 + 367752] = b"\x3f\0\0\0"
        moved[9782552 + 301956] = 0x90
        report = compare_negative("selector_short_length", bytes(moved), self.reference)
        self.assertFalse(report["passed"])
        self.assertIn("prefix_byte_exact", report["failed_checks"])
        self.assertIn("selector_length_matches_case", report["failed_checks"])

    def test_lengths_and_every_topk_id_including_padding_are_exact_not_just_a_changed_byte(self):
        for case in self.full_cases:
            raw = self.full_wire(case)
            for offset, size, check in ((10150300, 4, "selector_length_matches_case"),
                                        (10150304, 4, "sparse_length_matches_case"),
                                        (9920280, 4, "topk_matches_case"),
                                        (9920284, 4, "topk_matches_case"),
                                        (9920536, 4, "topk_matches_case"),
                                        (9928468, 4, "topk_matches_case")):
                changed = bytearray(raw)
                changed[offset:offset + size] = b"\x7f\0\0\0"
                with self.subTest(case=case, offset=offset):
                    report = compare_negative(case, bytes(changed), self.reference)
                    self.assertFalse(report["passed"])
                    self.assertIn(check, report["failed_checks"])

    def test_valid_logit_bound_is_64_only_for_the_short_selector_otherwise_65(self):
        for case in self.full_cases:
            for byte_index in (0, 255, 256, 259):
                changed = bytearray(self.full_wire(case))
                changed[9782552 + 227968 + byte_index] ^= 1
                with self.subTest(case=case, byte=byte_index):
                    report = compare_negative(case, bytes(changed), self.reference)
                    if case == "selector_short_length" and byte_index >= 256:
                        self.assertTrue(report["passed"])
                    else:
                        self.assertFalse(report["passed"])
                        self.assertIn("valid_logits_prefix_byte_exact", report["failed_checks"])

    def test_all_four_complete_cases_require_every_sparse_bf16_output_to_be_finite(self):
        for case in self.full_cases:
            changed = bytearray(self.full_wire(case))
            changed[10084508 + 31334:10084508 + 31336] = b"\x80\x7f"
            with self.subTest(case=case):
                report = compare_negative(case, bytes(changed), self.reference)
                self.assertFalse(report["passed"])
                self.assertIn("sparse_output_finite", report["failed_checks"])

    def test_all_four_complete_cases_require_every_active_mid_out_bf16_to_be_finite(self):
        for case in self.full_cases:
            for index, bits in ((0, 0x7F80), (16384, 0xFF80), (32767, 0x7FC1)):
                changed = bytearray(self.full_wire(case))
                start = 9782552 + 228228 + index * 2
                changed[start:start + 2] = struct.pack("<H", bits)
                with self.subTest(case=case, index=index, bits=bits):
                    report = compare_negative(case, bytes(changed), self.reference)
                    self.assertFalse(report["passed"])
                    self.assertEqual(report["failed_checks"], ["active_mid_out_finite"])

    def test_all_four_complete_cases_require_each_out_lse_fp32_to_be_finite(self):
        for case in self.full_cases:
            for head, bits in ((0, 0x7F800000), (32, 0xFF800000), (63, 0x7FC00001)):
                changed = bytearray(self.full_wire(case))
                start = 9782552 + 367492 + head * 4
                changed[start:start + 4] = struct.pack("<I", bits)
                with self.subTest(case=case, head=head, bits=bits):
                    report = compare_negative(case, bytes(changed), self.reference)
                    self.assertFalse(report["passed"])
                    self.assertEqual(report["failed_checks"], ["out_lse_finite"])

    def test_all_four_complete_cases_require_mid_lse_split_zero_for_every_head_to_be_finite(self):
        for case in self.full_cases:
            for head, bits in ((0, 0x7F800000), (32, 0xFF800000), (63, 0x7FC00001)):
                changed = bytearray(self.full_wire(case))
                start = 9782552 + 293764 + head * 128
                changed[start:start + 4] = struct.pack("<I", bits)
                with self.subTest(case=case, head=head, bits=bits):
                    report = compare_negative(case, bytes(changed), self.reference)
                    self.assertFalse(report["passed"])
                    self.assertEqual(report["failed_checks"], ["mid_lse_active_finite"])

    def test_all_four_complete_cases_reject_any_inactive_mid_lse_sentinel_change(self):
        for case in self.full_cases:
            for head, split, bits in ((0, 1, 0), (0, 31, 0x7F800000),
                                      (32, 16, 0x7FC00001), (63, 31, 0x3FC00000)):
                changed = bytearray(self.full_wire(case))
                start = 9782552 + 293764 + head * 128 + split * 4
                changed[start:start + 4] = struct.pack("<I", bits)
                with self.subTest(case=case, head=head, split=split, bits=bits):
                    report = compare_negative(case, bytes(changed), self.reference)
                    self.assertFalse(report["passed"])
                    self.assertEqual(report["failed_checks"], ["mid_lse_inactive_byte_exact"])

    def test_changed_finite_active_results_and_preserved_nonfinite_sentinel_bits_are_admissible(self):
        # A synthetic reference sentinel can even carry a NaN payload. It is
        # compared as bytes, never numeric equality or a global finite check.
        mid_lse = bytearray(self.control[9782552 + 293764:9782552 + 301956])
        mid_lse[17 * 128 + 31 * 4:17 * 128 + 32 * 4] = b"\x34\x12\xc0\x7f"
        reference = replace_reference_role(self.reference, "mid_lse", bytes(mid_lse))
        for case in self.full_cases:
            changed = bytearray(self.full_wire(case))
            changed[9782552 + 293764:9782552 + 301956] = mid_lse
            changed[9782552 + 293764 + 17 * 128:9782552 + 293764 + 17 * 128 + 4] = struct.pack("<f", 2.5)
            changed[9782552 + 228228:9782552 + 228230] = b"\x80\x3f"  # BF16 1.0.
            changed[9782552 + 367492:9782552 + 367496] = struct.pack("<f", -2.5)
            with self.subTest(case=case):
                report = compare_negative(case, bytes(changed), reference)
                self.assertTrue(report["passed"])
                self.assertTrue(report["checks"]["mid_lse_active_finite"])
                self.assertTrue(report["checks"]["mid_lse_inactive_byte_exact"])

    def test_future_row_must_be_provably_zero_even_when_reference_and_actual_cache_agree(self):
        mla = self.control[9782552 + 36864:9782552 + 120832]
        changed_mla = bytearray(mla)
        changed_mla[42640 + 655] = 1
        forged = replace_reference_role(self.reference, "model.layers.0.self_attn.attn", bytes(changed_mla))
        changed = bytearray(forged.expected)
        changed[9920280:9920284] = b"\x41\0\0\0"
        changed[10084508] = 0x90
        report = compare_negative("future_selected_id", bytes(changed), forged)
        self.assertFalse(report["passed"])
        self.assertEqual(report["failed_checks"], ["future_mla_row_zero"])
        self.assertTrue(report["checks"]["unchanged.model.layers.0.self_attn.attn"])

    def test_out_of_range_audit_must_have_only_id_zero_equal_128_and_all_remaining_ids_unchanged(self):
        for index, raw in ((0, b"\0" * 4), (0, b"\x41\0\0\0"),
                           (0, b"\x7f\0\0\0"), (0, b"\x81\0\0\0"),
                           (1, b"\x80\0\0\0"), (64, b"\xff" * 4), (2047, b"\0" * 4)):
            changed = bytearray(self.audit_wire())
            changed[9782552 + index * 4:9782552 + index * 4 + 4] = raw
            with self.subTest(index=index, raw=raw):
                report = compare_negative("out_of_range_selected_id", bytes(changed), self.reference)
                self.assertFalse(report["passed"])
                self.assertEqual(report["failed_checks"], ["topk_matches_case"])

    def test_unknown_cases_mutable_bytes_and_all_truncated_or_extra_wires_are_rejected(self):
        class CaseString(str):
            pass

        for case in (None, False, [], b"control", "", "sparse", CaseString("control")):
            with self.subTest(case=case), self.assertRaises(ValueError):
                compare_negative(case, self.control, self.reference)
        for actual in (None, "bytes", bytearray(self.control), memoryview(self.control)):
            with self.subTest(actual_type=type(actual)), self.assertRaises(ValueError):
                compare_negative("control", actual, self.reference)
        rows = [(case, self.full_wire(case)) for case in self.full_cases]
        rows.extend((("control", self.control), ("out_of_range_selected_id", self.audit_wire())))
        for case, wire in rows:
            for malformed in (b"", wire[:-1], wire + b"\0", wire[:9782552]):
                with self.subTest(case=case, length=len(malformed)), self.assertRaises(ValueError):
                    compare_negative(case, malformed, self.reference)
        with self.assertRaises(ValueError):
            compare_negative("out_of_range_selected_id", self.full_wire("future_selected_id"), self.reference)
        with self.assertRaises(ValueError):
            compare_negative("future_selected_id", self.audit_wire(), self.reference)

    def test_reference_geometry_roles_extents_and_hashes_cannot_be_rebound(self):
        frame = self.reference.frames[64]
        role = frame.intermediates[0]
        malformed = [None, self.reference._replace(expected=bytearray(self.control)),
                     self.reference._replace(expected=self.control[:-1]),
                     self.reference._replace(frames=list(self.reference.frames)),
                     self.reference._replace(frames=self.reference.frames[:-1])]
        for field, value in (("position", 63), ("token", 1), ("output_offset", 9782551),
                             ("size", 367755), ("digest", "0" * 64)):
            malformed.append(self.reference._replace(frames=self.reference.frames[:64]
                                                     + (frame._replace(**{field: value}),)))
        for field, value in (("shape", (1, 2047)), ("output_offset", 0), ("size", 1),
                             ("valid_bytes", 1), ("dtype", "FP32"), ("digest", "0" * 64)):
            changed_frame = frame._replace(intermediates=(role._replace(**{field: value}),)
                                          + frame.intermediates[1:])
            malformed.append(self.reference._replace(frames=self.reference.frames[:64] + (changed_frame,)))
        for index, bad in enumerate(malformed):
            with self.subTest(index=index), self.assertRaises(ValueError):
                compare_negative("swapped_mla_pages", self.full_wire("swapped_mla_pages"), bad)

    def test_reports_are_json_safe_detached_facts_and_never_promote_native_evidence(self):
        rows = [(case, self.full_wire(case)) for case in self.full_cases]
        rows.extend((("control", self.control), ("out_of_range_selected_id", self.audit_wire())))
        for case, actual in rows:
            with self.subTest(case=case):
                report = compare_negative(case, actual, self.reference)
                self.assertTrue(report["passed"])
                self.assertEqual(json.loads(json.dumps(report)), report)
                self.assertFalse(report["native_execution_verified"])
                self.assertFalse(report["production_device_guard_qualified"])
                self.assertTrue(report["external_producer_evidence_required"])
                report["checks"].clear()
                report["failed_checks"].append("caller mutation")
                again = compare_negative(case, actual, self.reference)
                self.assertTrue(again["passed"])
                self.assertNotEqual(again["checks"], {})
                self.assertEqual(again["failed_checks"], [])


if __name__ == "__main__":
    unittest.main()
