"""Offline fixture/result seam for the real C2 Resident Plugin harness."""
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import shared_indexer_plugin_gate as gate


class SharedPluginWireTest(unittest.TestCase):
    def test_native_binary_is_bound_to_one_complete_build_mode(self):
        build = {"schema_version": "v1", "completed": True,
                 "kind": "shared-indexer-native-plugin-build",
                 "source_sha256": {"runtime/CMakeLists.txt": "1" * 64},
                 "rows": [{"mode": "release", "probe_sha256": "2" * 64,
                           "ctest": {"tests": 14, "failures": 0, "skipped": 0}}]}
        self.assertEqual(gate.select_build(build, "release", "2" * 64), build["rows"][0])
        with self.assertRaisesRegex(ValueError, "binary/build"):
            gate.select_build(build, "sanitized", "2" * 64)
        with self.assertRaisesRegex(ValueError, "binary/build"):
            gate.select_build(build, "release", "3" * 64)
        build["rows"][0]["ctest"]["tests"] = 0
        with self.assertRaisesRegex(ValueError, "CTest"):
            gate.select_build(build, "release", "2" * 64)

    def test_timeout_retires_descendant_and_preserves_partial_diagnostics(self):
        # Both processes retain stdout/stderr. communicate() can finish promptly
        # after timeout only if the descendant is retired as well as its parent.
        command = [sys.executable, "-u", "-c",
                   ("import os,time; child=os.fork(); "
                    "print('parent' if child else 'descendant', flush=True); time.sleep(60)")]
        with tempfile.TemporaryDirectory(prefix="mirage-plugin-timeout-") as temporary:
            case = Path(temporary)
            started = time.monotonic()
            with self.assertRaises(subprocess.TimeoutExpired):
                gate.run_native(command, b"", case, {}, timeout=0.25)
            self.assertLess(time.monotonic() - started, 5)
            self.assertEqual(set((case / "stdout.bin").read_bytes().splitlines()),
                             {b"parent", b"descendant"})
            self.assertEqual((case / "stderr.log").read_bytes(), b"")

    def test_actual_plan_query_has_unchanged_rope_suffix_per_head(self):
        data = {
            "positions": struct.pack("<q", 63),
            "q_gamma": bytes(4096), "kv_gamma": bytes(1024),
            "q_c": bytes(4096), "kv_c": bytes(1024), "k_pe": bytes(128),
            "q_pe": b"\x13\x37" * 4096, "ql_nope": bytes(65536),
            "inherited_topk": bytes(8192), "mla_cache_before": bytes(83968),
        }
        wire = gate.make_input_wire(data, bytes(16384), position=63)
        self.assertEqual(len(wire), 217224)
        self.assertEqual(wire[:8], struct.pack("<q", 63))
        # Q starts after position/table/gammas/Q/KV/KPE, at byte 26760.
        self.assertEqual(wire[26760:27144], b"\xa5" * 384)
        self.assertEqual(wire[27144:27272], b"\x13\x37" * 64)
        self.assertEqual(wire[59400:59528], b"\x13\x37" * 64)

    def test_native_result_checks_all_four_complete_modes(self):
        expected = {
            "normalized_q": b"\x01" * 4096, "mla_cache": b"\x02" * 83968,
            "q_pe_out": b"\x03" * 8192, "query": b"\x04" * 73728,
            "inherited_topk": b"\x05" * 8192,
        }
        raw = b"".join(expected.values()) * 4
        self.assertEqual(len(gate.check_native_wire(raw, expected, position=64)), 4)
        with self.assertRaisesRegex(ValueError, "byte-exact"):
            gate.check_native_wire(raw[:-1] + b"\x06", expected, position=64)
        with self.assertRaisesRegex(ValueError, "length"):
            gate.check_native_wire(raw[:-1], expected, position=64)

    def test_expected_only_data_never_enters_child_and_heads_keep_order(self):
        data = {
            "positions": struct.pack("<q", 1),
            "q_gamma": bytes(4096), "kv_gamma": bytes(1024),
            "q_c": bytes(4096), "kv_c": bytes(1024), "k_pe": bytes(128),
            "q_pe": b"".join(bytes([head]) * 128 for head in range(64)),
            "ql_nope": bytes(65536), "inherited_topk": bytes(8192),
            "mla_cache_before": b"\x11" * 83968,
        }
        first = gate.make_input_wire(data, bytes(16384), position=1)
        for role in ("normalized_q", "mla_cache", "query", "q_pe_out"):
            data[role] = b"unusable expected output must never be uploaded"
        self.assertEqual(gate.make_input_wire(data, bytes(16384), position=1), first)
        self.assertEqual(first[-83968:], b"\x11" * 83968)
        self.assertEqual(first[27656:27784], b"\x01" * 128)
        self.assertEqual(first[59400:59528], b"\x3f" * 128)
        with self.assertRaisesRegex(ValueError, "position differs"):
            gate.make_input_wire(data, bytes(16384), position=0)
        data["q_pe"] = bytes(8191)
        with self.assertRaisesRegex(ValueError, "span differs"):
            gate.make_input_wire(data, bytes(16384), position=1)


if __name__ == "__main__":
    unittest.main()
