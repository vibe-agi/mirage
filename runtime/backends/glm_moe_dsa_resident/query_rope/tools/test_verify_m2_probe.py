"""Host-only corruption/protocol checks; subprocess is the external Driver seam."""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import verify_m2_probe as verifier


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fixture_data():
    data = {"rope": b"\x00" * 270336}
    for name, tokens, marker in (("m1", 1, b"\x11"), ("m2", 2, b"\x22")):
        data[name] = {role: marker * (size * tokens) for role, size in verifier.INPUTS.items()}
        data[name]["positions"] = bytes(8) if tokens == 1 else struct.pack("<qq", 2048, 2049)
        data[name].update(query=struct.pack("<H", 0x4000 + tokens) * (36864 * tokens),
                          index_q_fp8=bytes([tokens]) * (4096 * tokens),
                          adjusted_weights=struct.pack("<f", float(tokens)) * (32 * tokens))
    return data


def native_result(expected, mode):
    capacity, tokens, _ = verifier.CASES[mode]
    one = b"".join(expected[role] + b"\xa5" * ((capacity - tokens) * size)
                   for role, size in verifier.OUTPUTS.items())
    return one * 4


class VerifyM2ProbeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.data = fixture_data()

    def test_three_cases_and_real_m1_selection(self):
        for mode in verifier.CASES:
            wire, expected = verifier.build_case(self.data, mode)
            capacity, tokens, rows = verifier.CASES[mode]
            self.assertEqual(len(wire), 123208 if mode == "c1-t1" else 483984)
            actual = self.data["m2" if tokens == 2 else "m1"]
            self.assertEqual(expected, {role: actual[role] for role in verifier.OUTPUTS})
            offset = rows * 128
            for role, size in verifier.INPUTS.items():
                self.assertEqual(wire[offset:offset + tokens * size], actual[role])
                self.assertEqual(wire[offset + tokens * size:offset + capacity * size],
                                 bytes((capacity - tokens) * size))
                offset += capacity * size
            raw = native_result(expected, mode)
            self.assertTrue(verifier.check_result(raw, expected, mode)["numerical_gate_passed"])
            for bad in (raw[:-1], raw + b"x"):
                with self.assertRaisesRegex(ValueError, "stdout extent"):
                    verifier.check_result(bad, expected, mode)

    def test_every_output_and_mode_is_byte_exact(self):
        for mode in verifier.CASES:
            _, expected = verifier.build_case(self.data, mode)
            original = native_result(expected, mode)
            capacity = verifier.CASES[mode][0]
            for index in range(4):
                offset = index * capacity * 77952
                for size in verifier.OUTPUTS.values():
                    bad = bytearray(original)
                    bad[offset] ^= 1
                    with self.assertRaisesRegex(ValueError, "byte-exact"):
                        verifier.check_result(bytes(bad), expected, mode)
                    offset += capacity * size

    def test_every_inactive_tail_is_a5(self):
        _, expected = verifier.build_case(self.data, "c2-t1")
        original = native_result(expected, "c2-t1")
        for index in range(4):
            offset = index * 155904
            for size in verifier.OUTPUTS.values():
                bad = bytearray(original)
                bad[offset + size] = 0
                with self.assertRaisesRegex(ValueError, "inactive tail"):
                    verifier.check_result(bytes(bad), expected, "c2-t1")
                offset += 2 * size

    def test_nonfinite_oracle_cannot_pass_even_if_equal(self):
        _, expected = verifier.build_case(self.data, "c2-t2")
        for role, nan in (("query", b"\xc0\x7f"), ("index_q_fp8", b"\x7f"),
                          ("adjusted_weights", struct.pack("<f", float("inf")))):
            bad = dict(expected)
            bad[role] = nan + bad[role][len(nan):]
            with self.assertRaisesRegex(ValueError, "Oracle extent/nonfinite"):
                verifier.check_result(native_result(bad, "c2-t2"), bad, "c2-t2")

    def test_fd_sources_refuse_corruption_symlinks_and_fifo(self):
        source = self.root / "source"
        source.write_bytes(b"frozen source")
        expected = sha(b"frozen source")
        self.assertEqual(verifier.checked_file(source, expected), b"frozen source")
        source.write_bytes(b"changed source")
        with self.assertRaisesRegex(ValueError, "SHA differs"):
            verifier.checked_file(source, expected)
        link = self.root / "link"
        link.symlink_to(source)
        with self.assertRaisesRegex(ValueError, "symlink"):
            verifier.checked_file(link, sha(b"changed source"))
        fifo = self.root / "fifo"
        os.mkfifo(fifo)
        with self.assertRaisesRegex(Exception, "regular file"):
            verifier.checked_file(fifo, expected)
        bad_reference = self.root / "reference"
        bad_reference.mkdir()
        (bad_reference / "receipt.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "SHA differs"):
            verifier.load_m2_pair(bad_reference, bad_reference)

    def references(self):
        # Tiny, explicitly test-only manifests. Production pins are never relaxed.
        pins = {}
        for label, roles in (("a", verifier.M2_ROLES), ("b", verifier.M2_ROLES),
                             ("m1", verifier.M1_ROLES)):
            root = self.root / label
            root.mkdir()
            raw = {role: self.data["m1" if label == "m1" else "m2"][key] for key, role in roles.items()}
            if label == "m1":
                raw.update({name + "." + form: self.data["rope"]
                            for name in ("q_rope_table", "index_rope_table") for form in ("logical", "storage")})
            else:
                raw["query_q_rope_table_logical_part0"] = self.data["rope"]
            artifacts = {}
            for role, payload in raw.items():
                name = role.replace("_", "-") + ".bin"
                (root / name).write_bytes(payload)
                record = {"file": name, "bytes": len(payload), "sha256": sha(payload)}
                record.update({"role": role} if label == "m1" else
                              {"dtype": "U8", "shape": [len(payload)], "element_strides": [1]})
                artifacts[role] = record
            receipt = json.dumps({"artifacts": artifacts}).encode()
            (root / ("measurement.json" if label == "m1" else "receipt.json")).write_bytes(receipt)
            pins[label] = sha(receipt)
        return pins

    def arguments(self, output="run", memcheck=False):
        probe = self.root / "probe"
        probe.write_bytes(b"externally pinned executable")
        return argparse.Namespace(reference_a=self.root / "a", reference_b=self.root / "b",
                                  m1_reference=self.root / "m1", native_probe=probe,
                                  native_sha256=sha(b"externally pinned executable"), mode="c2-t1",
                                  output=self.root / output, memcheck=memcheck, compute_sanitizer=None)

    def test_raw_corruption_and_current_source_pin_reject(self):
        pins = self.references()
        (self.root / "b/query-index-q-fp8-logical.bin").write_bytes(b"corrupt")
        with mock.patch.dict(verifier.REFERENCE_SHA256, pins), mock.patch.object(verifier, "ROPE_SHA256", sha(self.data["rope"])):
            with self.assertRaisesRegex(ValueError, "raw bytes/hash differ"):
                verifier.load_references(self.root / "a", self.root / "b", self.root / "m1")
        different = b"\x03" * 8192
        (self.root / "b/query-index-q-fp8-logical.bin").write_bytes(different)
        receipt_path = self.root / "b/receipt.json"
        receipt = json.loads(receipt_path.read_bytes())
        receipt["artifacts"]["query_index_q_fp8_logical"]["sha256"] = sha(different)
        receipt_path.write_bytes(json.dumps(receipt).encode())
        pins["b"] = sha(receipt_path.read_bytes())
        with mock.patch.dict(verifier.REFERENCE_SHA256, pins), mock.patch.object(verifier, "ROPE_SHA256", sha(self.data["rope"])):
            with self.assertRaisesRegex(ValueError, "A/B raw differs"):
                verifier.load_m2_pair(self.root / "a", self.root / "b")
        path = next(iter(verifier.SOURCE_PINS))
        with mock.patch.dict(verifier.SOURCE_PINS, {path: "0" * 64}):
            with self.assertRaisesRegex(ValueError, "SHA differs"):
                verifier.source_hashes()

    def test_process_failure_and_timeout_retain_actual_bytes(self):
        pins = self.references()
        for timeout in (False, True):
            args = self.arguments("timeout" if timeout else "exit")
            child = subprocess.CompletedProcess([], 7, b"partial output", b"actual stderr")
            failure = subprocess.TimeoutExpired([], 300, output=child.stdout, stderr=child.stderr)
            with mock.patch.dict(verifier.REFERENCE_SHA256, pins), mock.patch.object(verifier, "ROPE_SHA256", sha(self.data["rope"])), \
                    mock.patch.object(verifier.subprocess, "run", side_effect=failure if timeout else None, return_value=child):
                receipt = verifier.run(args)
            self.assertEqual(receipt["status"], "failed")
            self.assertEqual(receipt["returncode"], None if timeout else 7)
            self.assertEqual(receipt["timed_out"], timeout)
            self.assertEqual((args.output / "native.bin").read_bytes(), child.stdout)
            self.assertEqual((args.output / "stderr.log").read_bytes(), child.stderr)
            self.assertTrue((args.output / "failure.json").is_file())
            self.assertTrue((args.output / "receipt.json").is_file())
            self.assertFalse((args.output / "receipt.pending.json").exists())

    def test_binary_drift_after_exact_result_is_failure(self):
        pins, args = self.references(), self.arguments()
        wire, expected = verifier.build_case(self.data, args.mode)
        def execute(command, **kwargs):
            self.assertEqual(kwargs["input"], wire)
            self.assertEqual(command[-6:], ["--capacity", "2", "--tokens", "1", "--rope-rows", "2112"])
            args.native_probe.write_bytes(b"changed executable")
            return subprocess.CompletedProcess(command, 0, native_result(expected, args.mode), b"")
        with mock.patch.dict(verifier.REFERENCE_SHA256, pins), mock.patch.object(verifier, "ROPE_SHA256", sha(self.data["rope"])), \
                mock.patch.object(verifier.subprocess, "run", side_effect=execute):
            receipt = verifier.run(args)
        self.assertEqual(receipt["returncode"], 0)
        self.assertFalse(receipt["numerical_gate_passed"])
        self.assertIn("SHA differs", receipt["failure"])

    def test_memcheck_requires_pinned_tool_and_unique_zero_summaries(self):
        pins = self.references()
        for clean in (True, False):
            args = self.arguments("clean" if clean else "duplicate", memcheck=True)
            args.compute_sanitizer = self.root / "sanitizer"
            args.compute_sanitizer.write_bytes(b"pinned sanitizer")
            wire, expected = verifier.build_case(self.data, args.mode)
            def execute(command, **kwargs):
                self.assertEqual(kwargs["input"], wire)
                self.assertEqual(command[1:9], ["--tool", "memcheck", "--padding", "128",
                                               "--leak-check", "full", "--error-exitcode", "99"])
                log = b"========= ERROR SUMMARY: 0 errors\n========= LEAK SUMMARY: 0 bytes leaked in 0 allocations\n"
                Path(command[command.index("--log-file") + 1]).write_bytes(log if clean else log + log)
                return subprocess.CompletedProcess(command, 0, native_result(expected, args.mode), b"")
            with mock.patch.dict(verifier.REFERENCE_SHA256, pins), mock.patch.object(verifier, "ROPE_SHA256", sha(self.data["rope"])), \
                    mock.patch.object(verifier, "SANITIZER_SHA256", sha(b"pinned sanitizer")), \
                    mock.patch.object(verifier.subprocess, "run", side_effect=execute):
                receipt = verifier.run(args)
            self.assertEqual(receipt["status"], "accepted" if clean else "failed")
            self.assertFalse(receipt["package_qualified"])
            self.assertFalse(receipt["expected_outputs_uploaded"])
        args = self.arguments("bad-tool", memcheck=True)
        args.compute_sanitizer = self.root / "sanitizer"
        with mock.patch.dict(verifier.REFERENCE_SHA256, pins), mock.patch.object(verifier, "ROPE_SHA256", sha(self.data["rope"])), \
                mock.patch.object(verifier.subprocess, "run") as execute:
            receipt = verifier.run(args)
            execute.assert_not_called()
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("SHA differs", receipt["failure"])


if __name__ == "__main__":
    unittest.main()
