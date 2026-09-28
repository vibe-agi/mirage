"""Pure producer-negative output contracts, not evidence of native execution.

The caller authenticates the original Reference and the real child process.
No file access, execution, tolerance or reference rewriting belongs here.
First divergence is packed output order, never CUDA causal order.
"""

from __future__ import annotations

import struct
from hashlib import sha256

from nonzero_intermediates.compare import Reference, compare_intermediates


def compare_negative(case: str, actual: bytes, reference: Reference) -> dict:
    """Compare immutable actual bytes through the private experiment seam."""
    if type(case) is not str or case not in ("control", "selector_short_length",
                                           "sparse_short_length", "future_selected_id",
                                           "swapped_mla_pages", "out_of_range_selected_id"):
        raise ValueError("unknown producer-negative case")
    comparison = compare_intermediates(actual, reference)
    frame = reference.frames[64]
    audit_only = case == "out_of_range_selected_id"
    expected_bytes = frame.output_offset + 8192 if audit_only else len(reference.expected)
    if len(actual) != expected_bytes:
        raise ValueError("native output extent differs")
    report = {
        "case": case, "bytes": len(actual), "passed": comparison["byte_exact"],
        "sha256": sha256(actual).hexdigest(), "expected_bytes": expected_bytes,
        "wire_format": "prefix64_then_topk_audit" if audit_only else "sequence65_intermediates",
        "divergence_order": "packed_output",
        "first_divergence": comparison["first_divergence"],
        "native_execution_verified": False,
        "production_device_guard_qualified": False,
        "external_producer_evidence_required": True,
    }
    parts = {part.role: part for part in frame.states + frame.intermediates}

    def value(source, role):
        part = parts[role]
        return source[part.output_offset:part.output_offset + part.size]

    original_topk = struct.unpack("<2048i", value(reference.expected, "topk"))
    if (original_topk != tuple(range(65)) + (-1,) * 1983
            or value(reference.expected, "selector_length") != b"\x41\0\0\0"
            or value(reference.expected, "sparse_length") != b"\x41\0\0\0"):
        raise ValueError("frozen position 64 selector IDs or context lengths differ")
    if case == "control":
        report.update({"checks": {"control_byte_exact": comparison["byte_exact"]},
                       "failed_checks": [] if comparison["byte_exact"] else ["control_byte_exact"],
                       "prefix_bytes": frame.output_offset,
                       "prefix_byte_exact": actual[:frame.output_offset]
                       == reference.expected[:frame.output_offset]})
        return report
    actual_topk = struct.unpack("<2048i", actual[frame.output_offset:] if audit_only else value(actual, "topk"))
    if audit_only:
        # compare_intermediates validated all immutable reference descriptors
        # and the first 64 frames. Its p64 interpretation is deliberately NOT
        # used: this wire ends in a device audit, not a complete p64 frame.
        prefix_equal = actual[:frame.output_offset] == reference.expected[:frame.output_offset]
        wanted_audit = (128,) + tuple(range(1, 65)) + (-1,) * 1983
        checks = {"prefix_byte_exact": prefix_equal, "topk_matches_case": actual_topk == wanted_audit}
        first = comparison["first_divergence"] if not prefix_equal else None
        if prefix_equal:
            audit, wanted = actual[frame.output_offset:], value(reference.expected, "topk")
            difference = next((i for i, pair in enumerate(zip(audit, wanted)) if pair[0] != pair[1]), None)
            if difference is not None:
                first = {"kind": "value", "position": 64, "role": "audit_topk",
                         "sequence_byte_offset": frame.output_offset + difference,
                         "frame_byte_offset": difference, "state_byte_offset": difference,
                         "expected_byte": wanted[difference], "actual_byte": audit[difference]}
        report.update({"passed": all(checks.values()), "checks": checks,
                       "failed_checks": [name for name, passed in checks.items() if not passed],
                       "prefix_bytes": frame.output_offset, "prefix_byte_exact": prefix_equal,
                       "topk_changed_indices": [i for i, pair in enumerate(zip(actual_topk, original_topk))
                                                 if pair[0] != pair[1]],
                       "first_divergence": first})
        return report
    selector_length = int.from_bytes(value(actual, "selector_length"), "little")
    sparse_length = int.from_bytes(value(actual, "sparse_length"), "little", signed=True)
    unchanged = ("input_hidden", "model.layers.0.self_attn.attn",
                 "model.layers.0.self_attn.indexer.k_cache", "normalized_q", "query",
                 "index_q", "adjusted_weights")
    selector_short = case == "selector_short_length"
    valid_logits_bytes = 256 if selector_short else 260
    wanted_topk = tuple(range(64 if selector_short else 65)) + (-1,) * (1984 if selector_short else 1983)
    if case == "future_selected_id":
        wanted_topk = (65,) + wanted_topk[1:]
    checks = {"prefix_byte_exact": actual[:frame.output_offset]
              == reference.expected[:frame.output_offset],
              "selector_length_matches_case": selector_length == (64 if selector_short else 65),
              "sparse_length_matches_case": sparse_length == (64 if case == "sparse_short_length" else 65),
              "topk_matches_case": actual_topk == wanted_topk,
              "valid_logits_prefix_byte_exact": value(actual, "valid_logits")[:valid_logits_bytes]
              == value(reference.expected, "valid_logits")[:valid_logits_bytes],
              "active_mid_out_finite": all((bits & 0x7F80) != 0x7F80
                                           for (bits,) in struct.iter_unpack(
                                               "<H", value(actual, "active_mid_out"))),
              "out_lse_finite": all((bits & 0x7F800000) != 0x7F800000
                                    for (bits,) in struct.iter_unpack("<I", value(actual, "out_lse"))),
              "mid_lse_active_finite": all((row[0] & 0x7F800000) != 0x7F800000
                                           for row in struct.iter_unpack("<32I", value(actual, "mid_lse"))),
              "sparse_output_finite": all((bits & 0x7F80) != 0x7F80
                                          for (bits,) in struct.iter_unpack(
                                              "<H", value(actual, "sparse_output"))),
              "sparse_output_changed": value(actual, "sparse_output")
              != value(reference.expected, "sparse_output")}
    checks.update({"unchanged." + role: value(actual, role) == value(reference.expected, role)
                   for role in unchanged})
    # Only split 0 is defined math at N<=65. The other 31 FP32 values per
    # head are frozen sentinel bytes, which need not represent finite values.
    mid_lse, original_mid_lse = value(actual, "mid_lse"), value(reference.expected, "mid_lse")
    checks["mid_lse_inactive_byte_exact"] = all(
        mid_lse[start + 4:start + 128] == original_mid_lse[start + 4:start + 128]
        for start in range(0, 8192, 128))
    if case == "future_selected_id":
        # Frozen original-profile fixture: 128 slots, 656 physical bytes/row.
        # This is not a generic Runtime/model rule. The full cache also must
        # remain bit-exact; an uninitialized future row cannot qualify.
        checks["future_mla_row_zero"] = (
            value(actual, "model.layers.0.self_attn.attn")[42640:43296] == bytes(656)
            and value(reference.expected, "model.layers.0.self_attn.attn")[42640:43296] == bytes(656))
    report.update({"passed": all(checks.values()), "checks": checks,
                   "failed_checks": [name for name, passed in checks.items() if not passed],
                   "prefix_bytes": frame.output_offset,
                   "prefix_byte_exact": checks["prefix_byte_exact"],
                   "selector_length": selector_length, "sparse_length": sparse_length,
                   "topk_changed_indices": [index for index, pair in
                                             enumerate(zip(actual_topk, original_topk))
                                             if pair[0] != pair[1]],
                   "valid_logits_compared_bytes": valid_logits_bytes,
                   "sparse_output_changed": checks["sparse_output_changed"]})
    return report
