"""Pure externally supplied byte fixtures, never a model numerical Oracle."""

import hashlib
import json
import unittest

from layer0_runtime import run_sequence
from nonzero_intermediates.compare import compare_intermediates, freeze_reference


def fixture():
    states = (
        ("input_hidden", "BF16", [1, 6144], 12288),
        ("hidden", "BF16", [1, 6144], 12288),
        ("residual", "BF16", [1, 6144], 12288),
        ("model.layers.0.self_attn.attn", "U8", [2, 64, 656], 83968),
        ("model.layers.0.self_attn.indexer.k_cache", "U8", [2, 64, 132], 16896),
        ("topk", "I32", [2048], 8192),
    )
    chunks, positions, offset = [], [], 0
    for position in range(65):
        row, frame = [], b""
        for index, (role, dtype, shape, size) in enumerate(states):
            value = bytes([position + index + 1]) * size
            row.append({"role": role, "dtype": dtype, "shape": shape.copy(), "bytes": size,
                        "output_offset": offset, "sha256": hashlib.sha256(value).hexdigest()})
            offset += size
            frame += value
        positions.append({"position": position, "supplied_token_id": position + 42,
                          "output_offset": position * 145920, "bytes": 145920,
                          "states": row, "sha256": hashlib.sha256(frame).hexdigest()})
        chunks.append(frame)
    expected = b"".join(chunks)
    sequence = run_sequence.freeze_reference({
        "expected_only": True, "native_input_authorized": False,
        "positions_count": 65, "bytes_per_position": 145920, "positions": positions,
        "artifact": {"bytes": 9484800, "sha256": hashlib.sha256(expected).hexdigest()},
    }, expected)
    captures = {}
    for position in (1, 63, 64):
        captures[position] = {
            "normalized_q": b"\x81" * 4096,
            "query": b"\x82" * 73728,
            "index_q": b"\x83" * 4096,
            "adjusted_weights": b"\x84" * 128,
            "valid_logits": b"\x85" * (4 * (position + 1)),
            "topk": bytes([position + 6]) * 8192,
            "active_mid_out": b"\x86" * 65536,
            "mid_lse": b"\x87" * 8192,
            "sparse_output": b"\x88" * 65536,
            "out_lse": b"\x89" * 256,
        }
    # Wire fixture independently spells out the agreed C++ frame layout. It is
    # not generated from the comparison module's own reference or descriptors.
    native = []
    for position, frame in enumerate(chunks):
        native.append(frame)
        if position in (1, 63, 64):
            length = {1: b"\x02\0\0\0", 63: b"\x40\0\0\0", 64: b"\x41\0\0\0"}[position]
            native.extend((b"\x81" * 4096, b"\x82" * 73728, b"\x83" * 4096, b"\x84" * 128,
                           b"\x85" * (4 * (position + 1)), bytes(256 - 4 * position),
                           b"\x86" * 65536, b"\x87" * 8192, b"\x88" * 65536,
                           b"\x89" * 256, length, length))
    return sequence, captures, b"".join(native)


class ComparisonTest(unittest.TestCase):
    def test_complete_wire_frame_has_390_states_and_33_selected_intermediates(self):
        sequence, captures, actual = fixture()
        reference = freeze_reference(sequence, captures)
        report = compare_intermediates(actual, reference)
        self.assertTrue(report["byte_exact"])
        self.assertIsNone(report["first_divergence"])
        self.assertEqual(report["bytes"], 10150308)
        self.assertEqual(report["expected_bytes"], 10150308)
        self.assertEqual(report["sha256"], hashlib.sha256(actual).hexdigest())
        self.assertEqual(len(report["positions"]), 65)
        self.assertEqual(sum(len(row["states"]) for row in report["positions"]), 390)
        self.assertEqual(sum(len(row["intermediates"]) for row in report["positions"]), 33)
        self.assertEqual(report["positions"][1]["bytes"], 367756)
        self.assertEqual(report["positions"][2]["output_offset"], 513676)
        self.assertEqual(report["positions"][64]["output_offset"], 9782552)
        self.assertEqual([part["role"] for part in report["positions"][1]["intermediates"]], [
            "normalized_q", "query", "index_q", "adjusted_weights", "valid_logits",
            "active_mid_out", "mid_lse", "sparse_output", "out_lse",
            "selector_length", "sparse_length",
        ])
        self.assertEqual(json.loads(json.dumps(report)), report)

    def test_first_divergence_names_the_packed_role_and_exact_byte(self):
        sequence, captures, actual = fixture()
        reference = freeze_reference(sequence, captures)
        changed = bytearray(actual)
        changed[9782552 + 150016 + 7] = 255
        report = compare_intermediates(bytes(changed), reference)
        self.assertFalse(report["byte_exact"])
        self.assertEqual(report["divergence_order"], "packed_output")
        self.assertEqual(report["first_divergence"], {
            "kind": "value", "position": 64, "role": "query",
            "sequence_byte_offset": 9932575, "frame_byte_offset": 150023,
            "state_byte_offset": 7, "expected_byte": 130, "actual_byte": 255,
        })

    def test_capture_topk_must_match_the_frozen_six_state_reference(self):
        sequence, captures, _ = fixture()
        captures[63]["topk"] = b"x" * 8192
        with self.assertRaises(ValueError):
            freeze_reference(sequence, captures)

    def test_capture_geometry_types_and_role_set_cannot_redefine_the_wire_contract(self):
        sequence, original, _ = fixture()
        cases = [None, list(original.items()), {1: original[1], 63: original[63]},
                 {**original, 0: original[1]},
                 {True: original[1], 63: original[63], 64: original[64]}]
        for mutate in (
            lambda roles: roles.pop("normalized_q"),
            lambda roles: roles.update(extra=b""),
            lambda roles: roles.update(normalized_q=b"x" * 4095),
            lambda roles: roles.update(query=b"x" * 73729),
            lambda roles: roles.update(valid_logits=b"x" * 260),
            lambda roles: roles.update(index_q=bytearray(4096)),
            lambda roles: roles.update(topk=bytearray(roles["topk"])),
            lambda roles: roles.update(adjusted_weights=memoryview(bytes(128))),
            lambda roles: roles.update(out_lse=None),
        ):
            captures = {position: dict(roles) for position, roles in original.items()}
            mutate(captures[1])
            cases.append(captures)
        cases.append({**original, 1: list(original[1].items())})
        for index, captures in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                freeze_reference(sequence, captures)

    def test_sequence_descriptor_cannot_change_verified_geometry_or_hashes(self):
        sequence, captures, _ = fixture()
        class MutableRole(str):
            pass

        for field, value in (("shape", (1, 1)), ("shape", [1, 6144]),
                             ("role", MutableRole("input_hidden")),
                             ("output_offset", 0), ("size", 1), ("digest", "0" * 64)):
            frames = list(sequence.frames)
            states = list(frames[1].states)
            states[0] = states[0]._replace(**{field: value})
            frames[1] = frames[1]._replace(states=tuple(states))
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                freeze_reference(sequence._replace(frames=tuple(frames)), captures)
        for malformed in (sequence._replace(frames=list(sequence.frames)),
                          sequence._replace(expected=bytearray(sequence.expected)),
                          sequence._replace(expected=sequence.expected[:-1]),
                          sequence._replace(frames=sequence.frames[:-1])):
            with self.assertRaises(ValueError):
                freeze_reference(malformed, captures)

    def test_actual_and_frozen_reference_must_not_admit_mutable_or_malformed_values(self):
        sequence, captures, actual = fixture()
        reference = freeze_reference(sequence, captures)
        for malformed in (bytearray(actual), memoryview(actual), None, "not bytes"):
            with self.subTest(actual_type=type(malformed)), self.assertRaises(ValueError):
                compare_intermediates(malformed, reference)
        bad_frames = list(reference.frames)
        bad_frames[1] = bad_frames[1]._replace(states=list(bad_frames[1].states))
        for malformed in (reference._replace(expected=actual[:-1]),
                          reference._replace(frames=list(reference.frames)),
                          reference._replace(frames=reference.frames[:-1]),
                          reference._replace(frames=tuple(bad_frames))):
            with self.subTest(reference_type=type(malformed)), self.assertRaises(ValueError):
                compare_intermediates(actual, malformed)

    def test_each_old_and_new_role_has_its_own_precise_first_divergence(self):
        sequence, captures, actual = fixture()
        reference = freeze_reference(sequence, captures)
        # Literal offsets from the agreed native wire format, not reference metadata.
        roles = (
            ("input_hidden", 0, 12288), ("hidden", 12288, 12288), ("residual", 24576, 12288),
            ("model.layers.0.self_attn.attn", 36864, 83968),
            ("model.layers.0.self_attn.indexer.k_cache", 120832, 16896), ("topk", 137728, 8192),
            ("normalized_q", 145920, 4096), ("query", 150016, 73728),
            ("index_q", 223744, 4096), ("adjusted_weights", 227840, 128),
            ("valid_logits", 227968, 260), ("active_mid_out", 228228, 65536),
            ("mid_lse", 293764, 8192), ("sparse_output", 301956, 65536),
            ("out_lse", 367492, 256), ("selector_length", 367748, 4), ("sparse_length", 367752, 4),
        )
        for position, start in ((1, 145920), (63, 9414796), (64, 9782552)):
            for role, offset, size in roles:
                index = min(7, size - 1)
                changed = bytearray(actual)
                absolute = start + offset + index
                changed[absolute] = 255
                with self.subTest(position=position, role=role):
                    report = compare_intermediates(bytes(changed), reference)
                    self.assertFalse(report["byte_exact"])
                    self.assertEqual(report["first_divergence"], {
                        "kind": "value", "position": position, "role": role,
                        "sequence_byte_offset": absolute, "frame_byte_offset": offset + index,
                        "state_byte_offset": index, "expected_byte": actual[absolute], "actual_byte": 255,
                    })
                    row = report["positions"][position]
                    failed = [part["role"] for part in row["states"] + row["intermediates"]
                              if not part["byte_exact"]]
                    self.assertEqual(failed, [role])

    def test_diagnostic_logit_padding_and_missing_or_trailing_output_cannot_qualify(self):
        sequence, captures, actual = fixture()
        reference = freeze_reference(sequence, captures)
        changed = bytearray(actual)
        changed[145920 + 227968 + 8] = 1
        report = compare_intermediates(bytes(changed), reference)
        self.assertFalse(report["byte_exact"])
        self.assertEqual(report["first_divergence"]["role"], "valid_logits")
        self.assertEqual(report["first_divergence"]["state_byte_offset"], 8)
        self.assertEqual(report["first_divergence"]["expected_byte"], 0)
        self.assertEqual(report["positions"][1]["intermediates"][4]["valid_bytes"], 8)
        for cut, position, role, within in (
            (0, 0, "input_hidden", 0), (291840, 1, "normalized_q", 0),
            (9932575, 64, "query", 7), (10150307, 64, "sparse_length", 3),
        ):
            with self.subTest(cut=cut):
                report = compare_intermediates(actual[:cut], reference)
                self.assertFalse(report["byte_exact"])
                first = report["first_divergence"]
                self.assertEqual((first["kind"], first["position"], first["role"],
                                  first["sequence_byte_offset"], first["state_byte_offset"]),
                                 ("missing", position, role, cut, within))
                self.assertIsNone(first["actual_byte"])
        report = compare_intermediates(actual + b"extra", reference)
        self.assertFalse(report["byte_exact"])
        self.assertEqual(report["first_divergence"], {
            "kind": "extra", "position": None, "role": "trailing_output",
            "sequence_byte_offset": 10150308, "frame_byte_offset": None,
            "state_byte_offset": None, "expected_byte": None, "actual_byte": 101,
        })

    def test_reference_and_reports_have_no_mutable_caller_aliases(self):
        sequence, captures, actual = fixture()
        reference = freeze_reference(sequence, captures)
        report = compare_intermediates(actual, reference)
        captures[1]["query"] = b"wrong"
        captures[63].clear()
        captures.clear()
        report["positions"][1]["intermediates"][0]["shape"][1] = 1
        report["positions"][64]["states"].clear()
        again = compare_intermediates(actual, reference)
        self.assertTrue(again["byte_exact"])
        self.assertEqual(again["positions"][1]["intermediates"][0]["shape"], [1, 2048])
        self.assertEqual(len(again["positions"][64]["states"]), 6)
        with self.assertRaises(AttributeError):
            reference.expected = b"wrong"
        with self.assertRaises(TypeError):
            reference.frames[1].intermediates[0].shape[1] = 1

    def test_first_packed_difference_does_not_claim_cuda_causality(self):
        sequence, captures, actual = fixture()
        reference = freeze_reference(sequence, captures)
        changed = bytearray(actual)
        changed[145920 + 137728 + 3] = 255  # Top-K is before normalized Q in the wire frame.
        changed[145920 + 145920 + 2] = 255  # But its CUDA operation ran after normalized Q.
        report = compare_intermediates(bytes(changed), reference)
        self.assertEqual(report["first_divergence"]["role"], "topk")
        self.assertEqual(report["divergence_order"], "packed_output")


if __name__ == "__main__":
    unittest.main()
