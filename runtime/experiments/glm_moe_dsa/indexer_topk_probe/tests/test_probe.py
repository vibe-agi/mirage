"""Host-only input/report protocol tests, never synthetic CUDA acceptance."""
from __future__ import annotations

import copy
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROBE = Path(__file__).resolve().parents[1]
ROOT = PROBE.parents[3]
sys.path.insert(0, str(PROBE.parent))
from indexer_topk_probe import support

MEASUREMENT = ROOT / "reports/glm53-753b-plan-review/sparse-mla-measurement.json"
# Original payloads fetched and independently hash-checked by Main. This is not
# a recomputed numerical logit or a replacement implementation of TopK.
VECTORS = {
    "valid_logits": bytes.fromhex("2c6fa541"),
    "lengths": bytes.fromhex("01000000"),
    "topk": bytes(4) + bytes.fromhex("ffffffff") * 2047,
}


def inputs(root):
    vectors = root / "vectors"
    vectors.mkdir()
    for role, raw in VECTORS.items():
        (vectors / (role + ".bin")).write_bytes(raw)
    return vectors


def observation_protocol(delta=0):
    """Synthetic external trace only, not a substitute for an original GPU call."""
    addresses = [0x10000000 + delta, 0x20000000 + delta, 0x30000000 + delta, 0x40000000 + delta]
    roles = ("logits_backing", "selected", "lengths", "topk_workspace")
    sizes = (1024, 8192, 4, 1048576)
    bindings = {"schema_version": 1, "stream": "0", "buffers": {
        role: {"address": format(address, "x"), "bytes": size}
        for role, address, size in zip(roles, addresses, sizes)}}
    parameters = struct.pack("<QQQQIIIIII", *addresses, 1, 256, 2048, 256, 1, 128)
    rows = [
        {"event": "begin", "schema_version": 1},
        {"event": "memset", "api": "cudaMemsetAsync", "destination": format(addresses[3], "x"),
         "stream": "0", "bytes": 3088, "value": 0, "status": 0},
        {"event": "launch", "api": "__cudaLaunchKernel",
         "name": "synthetic_external_persistent_topk_kernel_for_host_protocol",
         "grid": [1, 1, 1], "block": [1024, 1, 1], "shared_bytes": 35968, "stream": "0", "status": 0,
         "attributes": {"binary_version": 121, "ptx_version": 130, "registers": 32,
                        "static_shared_bytes": 0, "max_threads_per_block": 1024,
                        "max_dynamic_shared_bytes": 35968},
         "parameters": [{"index": 0, "offset": 16, "size": 56, "hex": parameters.hex()}]},
        {"event": "end", "launches": 1, "memsets": 1, "errors": 0},
    ]
    return rows, bindings


def trace_bytes(rows):
    return b"".join(json.dumps(row).encode() + b"\n" for row in rows)


class ReferenceTests(unittest.TestCase):
    def test_original_defined_domain_is_bound_without_inventing_padding(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            reference = support.load_reference(MEASUREMENT, inputs(root))
            self.assertEqual(reference["measurement_sha256"],
                             "68d82b4136345397d9ddb103cfcd076d9d8f4c6932e79a951067c2fd3b7ddb8f")
            self.assertEqual(reference["vectors"], VECTORS)
            self.assertEqual(reference["logits"], {
                "shape": [1, 128], "element_strides": [256, 1],
                "backing_bytes": 1024, "defined_bytes": 4,
                "padding_observed": False,
            })

    def test_changed_missing_and_oversized_original_inputs_are_rejected(self):
        for role, original in VECTORS.items():
            for failure in ("changed", "missing", "oversized"):
                with self.subTest(role=role, failure=failure), tempfile.TemporaryDirectory() as raw:
                    root = Path(raw).resolve()
                    vectors = inputs(root)
                    path = vectors / (role + ".bin")
                    if failure == "missing":
                        path.unlink()
                    elif failure == "oversized":
                        path.write_bytes(original + b"X")
                    else:
                        value = bytearray(original); value[0] ^= 1
                        path.write_bytes(value)
                    with self.assertRaises(support.CaptureError):
                        support.load_reference(MEASUREMENT, vectors)
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            altered = root / "measurement.json"
            altered.write_bytes(MEASUREMENT.read_bytes() + b" ")
            with self.assertRaisesRegex(support.CaptureError, "measurement SHA"):
                support.load_reference(altered, inputs(root))

    def test_shared_fd_reader_rejects_fifo_symlink_and_growth(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            fifo = root / "fifo"
            os.mkfifo(fifo)
            code = ("import sys; from pathlib import Path; "
                    f"sys.path.insert(0, {str(PROBE.parent)!r}); "
                    "from indexer_topk_probe import support\n"
                    "try: support.read_regular(Path(sys.argv[1]), 8)\n"
                    "except support.CaptureError: pass\n"
                    "else: raise RuntimeError('FIFO admitted')\n"
                    "assert 'torch' not in sys.modules\n"
                    "assert not any('freeze_m1_w2' in x for x in sys.modules)\n")
            child = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(fifo)],
                                   capture_output=True, timeout=3, check=False)
            self.assertEqual(child.returncode, 0, child.stderr)
            regular = root / "regular"
            regular.write_bytes(b"data")
            linked = root / "linked"
            linked.symlink_to(regular)
            with self.assertRaisesRegex(support.CaptureError, "symlink"):
                support.read_regular(linked, 8)
            pread = os.pread

            def grow(fd, size, offset):
                payload = pread(fd, size, offset)
                with regular.open("ab") as stream:
                    stream.write(b"X")
                return payload

            with patch("os.pread", side_effect=grow), self.assertRaisesRegex(support.CaptureError, "changed"):
                support.read_regular(regular, 8)

    def test_actual_nonregular_descriptor_is_closed(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw).resolve() / "regular"
            path.write_bytes(b"data")
            descriptor = os.open(os.devnull, os.O_RDONLY)
            try:
                with patch("os.open", return_value=descriptor), self.assertRaisesRegex(support.CaptureError, "regular"):
                    support.read_regular(path, 8)
                with self.assertRaises(OSError):
                    os.fstat(descriptor)
            finally:
                try: os.close(descriptor)
                except OSError: pass


class TraceInterpositionTests(unittest.TestCase):
    def test_actual_interposer_observes_and_forwards_the_external_abi(self):
        compiler = shutil.which("clang++") or shutil.which("c++")
        if compiler is None:
            self.skipTest("a host C++ compiler is required")
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            executable = root / "trace-host"
            command = [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                       "-Ddlsym=topk_test_dlsym", "-I" + str(PROBE / "tests/fakes"),
                       str(PROBE / "trace.cpp"), str(PROBE / "tests/trace_harness.cpp"),
                       "-o", str(executable)]
            built = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
            self.assertEqual(built.returncode, 0, built.stderr)
            for mode in ("success", "ptsz", "bad-info"):
                trace = root / (mode + ".jsonl")
                child = subprocess.run([str(executable), str(trace), mode],
                                       capture_output=True, text=True, timeout=5, check=False)
                self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
                rows = [json.loads(line) for line in trace.read_text().splitlines()]
                self.assertEqual(rows[0]["event"], "begin")
                self.assertEqual(rows[-1]["event"], "end")
                if mode != "bad-info":
                    clear = next(row for row in rows if row["event"] == "memset")
                    self.assertEqual(clear["api"], "cudaMemsetAsync_ptsz" if mode == "ptsz" else "cudaMemsetAsync")
                    launch = next(row for row in rows if row["event"] == "launch")
                    self.assertEqual([clear["bytes"], clear["value"], clear["status"]], [3088, 0, 0])
                    self.assertEqual([launch["grid"], launch["block"], launch["shared_bytes"]],
                                     [[1, 1, 1], [1024, 1, 1], 35968])
                    self.assertEqual([launch["parameters"][0]["offset"],
                                      launch["parameters"][0]["size"]], [16, 56])
                    self.assertEqual(len(bytes.fromhex(launch["parameters"][0]["hex"])), 56)
                    self.assertEqual(clear["stream"], launch["stream"])
                else:
                    self.assertGreater(rows[-1]["errors"], 0)


class NormalizedObservationTests(unittest.TestCase):
    def test_report_retains_observed_abi_but_never_uses_aslr_as_identity(self):
        results = []
        for delta in (0, 0x50000000):
            rows, bindings = observation_protocol(delta)
            result = support.normalize_trace(trace_bytes(rows), bindings)
            self.assertEqual(result["compiled_parameters"], [{"index": 0, "offset": 16, "size": 56, "by_value": True}])
            self.assertEqual(result["fields"]["input"], {"role": "logits_backing", "offset": 0})
            self.assertEqual(result["fields"]["output"], {"role": "selected", "offset": 0})
            self.assertEqual(result["fields"]["num_rows"], 1)
            self.assertEqual(result["row_state_memset"]["bytes"], 3088)
            self.assertNotIn("hex", json.dumps(result))
            result.pop("raw_trace_sha256")
            results.append(result)
        self.assertEqual(results[0], results[1])

    def test_partial_or_inconsistent_external_trace_cannot_become_abi_evidence(self):
        for failure in ("partial", "duplicate", "error", "stream", "memset-size", "memset-role",
                        "return", "parameter-size", "parameter-bytes", "pointer-role", "scalar",
                        "attribute", "field-type", "order"):
            with self.subTest(failure=failure):
                rows, bindings = observation_protocol()
                if failure == "partial": rows.pop()
                elif failure == "duplicate": rows.insert(2, copy.deepcopy(rows[2]))
                elif failure == "error": rows[-1]["errors"] = 1
                elif failure == "stream": rows[1]["stream"] = "1"
                elif failure == "memset-size": rows[1]["bytes"] = 3072
                elif failure == "memset-role": rows[1]["destination"] = "10000000"
                elif failure == "return": rows[2]["status"] = 1
                elif failure == "parameter-size": rows[2]["parameters"][0]["size"] = 64
                elif failure == "parameter-bytes": rows[2]["parameters"][0]["hex"] = "00"
                elif failure in ("pointer-role", "scalar"):
                    parameters = bytearray.fromhex(rows[2]["parameters"][0]["hex"])
                    struct.pack_into("<Q" if failure == "pointer-role" else "<I", parameters,
                                     8 if failure == "pointer-role" else 32, 0)
                    rows[2]["parameters"][0]["hex"] = parameters.hex()
                elif failure == "attribute": rows[2]["attributes"]["max_threads_per_block"] = 512
                elif failure == "field-type": rows[-1]["launches"] = True
                else: rows[1], rows[2] = rows[2], rows[1]
                with self.assertRaises(support.CaptureError):
                    support.normalize_trace(trace_bytes(rows), bindings)
        rows, bindings = observation_protocol()
        with self.assertRaisesRegex(support.CaptureError, "duplicate"):
            support.normalize_trace(trace_bytes(rows).replace(b'"event": "begin"', b'"event":"begin","event":"begin"'), bindings)


def fake_external_worker(command):
    """External process protocol fixture; never asserts a GPU was exercised."""
    staging = Path(command[command.index("--staging") + 1])
    rows, bindings = observation_protocol()
    cubin = bytearray(64)
    cubin[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HH", cubin, 16, 2, 190)
    measured = json.loads(MEASUREMENT.read_bytes())
    profile = {key: measured["worker_reference_profile"]["runtime"][key] for key in support.PROFILE_FIELDS}
    profile["multiprocessor_count"] = 48
    report = {
        "schema_version": 1, "measurement_sha256": support.MEASUREMENT_SHA256,
        "source_sha256": command[command.index("--sources-sha256") + 1],
        "profile": profile, "dso": {"relative_path": "vllm/_C_stable_libtorch.abi3.so",
                                     "bytes": support.DSO_BYTES, "sha256": support.DSO_SHA256},
        "cubin": {"file": "persistent_topk.cubin", "bytes": len(cubin), "sha256": support.digest(cubin),
                  "entry": rows[2]["name"], "elf_arch": "sm_121",
                  "binding_method": "unique-original-dso-entry-and-binary-version",
                  "loaded_image_bytes_observed": False,
                  "cuobjdump": {"bytes": 1, "sha256": "a" * 64, "version": "external host protocol fake"}},
        "readonly_unchanged": True, "model_loaded": False, "original_provider_calls": 1,
    }
    outputs = {"private/bindings.json": json.dumps(bindings).encode(),
               "private/trace.jsonl": trace_bytes(rows), "private/worker.json": json.dumps(report).encode(),
               "persistent_topk.cubin": bytes(cubin), "selected.bin": VECTORS["topk"],
               "valid_logits.bin": VECTORS["valid_logits"],
               "prepared_logits.bin": VECTORS["valid_logits"] + bytes([0xA5]) * 1020}
    for name, raw in outputs.items():
        path = staging / name
        path.write_bytes(raw)
        path.chmod(0o600)


class PublicationTests(unittest.TestCase):
    def test_valid_external_observation_publishes_a_new_scoped_receipt(self):
        from indexer_topk_probe import capture
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            compiler = root / "compiler"
            compiler.write_text("synthetic external compiler protocol\n")
            compiler.chmod(0o700)
            cuda_root = root / "cuda"
            (cuda_root / "include").mkdir(parents=True)
            for name in ("cuda.h", "cuda_runtime_api.h", "driver_types.h", "vector_types.h"):
                (cuda_root / "include" / name).write_text("synthetic SDK protocol\n")
            vectors = inputs(root)

            def external(command, **kwargs):
                if "--version" in command:
                    return subprocess.CompletedProcess(command, 0, b"host protocol compiler\n", b"")
                if "-o" in command:
                    Path(command[command.index("-o") + 1]).write_bytes(b"external compiler output")
                else:
                    fake_external_worker(command)
                return subprocess.CompletedProcess(command, 0, b"", b"")

            with patch("subprocess.run", side_effect=external):
                capture.run(MEASUREMENT, vectors, root / "result", cuda_root=cuda_root, cxx=str(compiler))
            report = json.loads((root / "result/receipt.json").read_bytes())
            self.assertTrue(report["capture_completed"])
            self.assertTrue(report["selected_byte_exact"])
            self.assertFalse(report["full_selector_qualified"])
            self.assertFalse(report["logits_numerical_chain_qualified"])
            self.assertFalse(report["nonshortcut_topk_qualified"])
            self.assertFalse(report["logits_input"]["padding_observed"])
            self.assertEqual((root / "result/selected.bin").read_bytes(), VECTORS["topk"])
            self.assertNotIn("address", json.dumps(report))

    def test_failures_keep_private_diagnostics_without_publishing_acceptance(self):
        from indexer_topk_probe import capture
        for failure in ("worker-exit", "selected", "profile", "source", "dso", "cubin", "trace", "late-input", "publish"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as raw:
                root = Path(raw).resolve()
                compiler = root / "compiler"
                compiler.write_text("synthetic compiler\n"); compiler.chmod(0o700)
                cuda_root = root / "cuda"
                (cuda_root / "include").mkdir(parents=True)
                for name in ("cuda.h", "cuda_runtime_api.h", "driver_types.h", "vector_types.h"):
                    (cuda_root / "include" / name).write_text("synthetic SDK\n")
                vectors = inputs(root)
                output = root / "result"

                def external(command, *, failure=failure, vectors=vectors, **kwargs):
                    if "--version" in command:
                        return subprocess.CompletedProcess(command, 0, b"host compiler\n", b"")
                    if "-o" in command:
                        Path(command[command.index("-o") + 1]).write_bytes(b"external compiler output")
                    else:
                        staging = Path(command[command.index("--staging") + 1])
                        if failure == "worker-exit":
                            return subprocess.CompletedProcess(command, 1, b"", b"external worker failed\n")
                        fake_external_worker(command)
                        if failure in ("profile", "source", "dso"):
                            path = staging / "private/worker.json"
                            report = json.loads(path.read_bytes())
                            if failure == "profile": report["profile"]["cuda_matmul_allow_tf32"] = True
                            elif failure == "source": report["source_sha256"] = "0" * 64
                            else: report["dso"]["sha256"] = "0" * 64
                            path.write_text(json.dumps(report))
                        elif failure == "selected": (staging / "selected.bin").write_bytes(bytes(8192))
                        elif failure == "cubin": (staging / "persistent_topk.cubin").write_bytes(b"changed")
                        elif failure == "trace": (staging / "private/trace.jsonl").write_bytes(b'{}\n')
                        elif failure == "late-input": (vectors / "valid_logits.bin").write_bytes(b"BAD!")
                    return subprocess.CompletedProcess(command, 0, b"", b"")

                fsync = os.fsync
                root_identity = (root.stat().st_dev, root.stat().st_ino)

                def fail_publication(fd, *, failure=failure, root_identity=root_identity, output=output, fsync=fsync):
                    info = os.fstat(fd)
                    if (failure == "publish" and stat.S_ISDIR(info.st_mode) and
                            (info.st_dev, info.st_ino) == root_identity and output.exists()):
                        raise OSError("injected final directory fsync failure")
                    return fsync(fd)

                with (
                    patch("subprocess.run", side_effect=external),
                    patch("os.fsync", side_effect=fail_publication),
                    self.assertRaises((support.CaptureError, OSError)),
                ):
                    capture.run(MEASUREMENT, vectors, output, cuda_root=cuda_root, cxx=str(compiler))
                self.assertFalse(output.exists())
                stages = list(root.glob(".indexer-topk-*"))
                self.assertEqual(len(stages), 1)
                self.assertFalse(json.loads((stages[0] / "failure.json").read_bytes())["capture_completed"])

    def test_existing_output_and_invalid_reference_never_start_native_work(self):
        from indexer_topk_probe import capture
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            vectors = inputs(root)
            output = root / "existing"
            output.mkdir(); (output / "keep").write_text("user data")
            with patch("subprocess.run") as child, self.assertRaisesRegex(support.CaptureError, "exists"):
                capture.run(MEASUREMENT, vectors, output)
            child.assert_not_called()
            self.assertEqual((output / "keep").read_text(), "user data")
            bad = root / "bad.json"; bad.write_text("{}")
            child = subprocess.run([sys.executable, "-I", "-B", str(PROBE / "capture.py"),
                                    "--measurement", str(bad), "--vectors-dir", str(vectors),
                                    "--output", str(root / "new")], capture_output=True, timeout=5, check=False)
            self.assertNotEqual(child.returncode, 0)
            self.assertIn(b"measurement SHA", child.stderr)
            self.assertFalse((root / "new").exists())


class OriginalCubinCorrespondenceTests(unittest.TestCase):
    def test_failed_inspection_durably_retains_completed_commands_without_acceptance(self):
        from indexer_topk_probe import worker
        for mode in ("arch-mismatch", "inspector-error", "timeout"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as raw:
                root = Path(raw).resolve()
                private = root / "private"
                private.mkdir()
                cuda_root = root / "cuda"
                (cuda_root / "bin").mkdir(parents=True)
                (cuda_root / "bin/cuobjdump").write_bytes(b"synthetic inspection tool")
                dso = root / "original.so"
                dso.write_bytes(b"external DSO protocol, not GPU bytes")
                rows, bindings = observation_protocol()
                observed = support.normalize_trace(trace_bytes(rows), bindings)
                completed = []
                synced = set()
                fsync = os.fsync

                def sync(fd, *, synced=synced, fsync=fsync):
                    info = os.fstat(fd)
                    synced.add((info.st_dev, info.st_ino))
                    return fsync(fd)

                def inspect(command, *, mode=mode, completed=completed, **kwargs):
                    if "--version" in command:
                        out, err, status = b"original tool version\n", b"", 0
                    elif "-lelf" in command:
                        if mode == "timeout":
                            raise subprocess.TimeoutExpired(command, 60)
                        out = b"ELF file 1: original.1.sm_120.cubin\n"
                        err = b"inspection failed\n" if mode == "inspector-error" else b""
                        status = 1 if mode == "inspector-error" else 0
                    else:
                        self.fail("architecture mismatch must not extract a different image")
                    completed.append({"arguments": command[1:], "returncode": status,
                                      "stdout": out.decode(), "stderr": err.decode()})
                    return subprocess.CompletedProcess(command, status, out, err)

                with (
                    patch("subprocess.run", side_effect=inspect),
                    patch("os.fsync", side_effect=sync),
                    self.assertRaises((support.CaptureError, subprocess.TimeoutExpired)),
                ):
                    worker.extract_original_cubin(dso, cuda_root, root, observed)
                journal = private / "cuobjdump.json"
                self.assertEqual(json.loads(journal.read_bytes()), completed)
                self.assertEqual(journal.stat().st_mode & 0o077, 0)
                for path in (journal, private):
                    self.assertIn((path.stat().st_dev, path.stat().st_ino), synced)
                self.assertFalse((root / "persistent_topk.cubin").exists())
                self.assertFalse((root / "receipt.json").exists())

    def test_extraction_requires_one_original_entry_at_the_observed_binary_arch(self):
        from indexer_topk_probe import worker
        for mode in ("unique", "ambiguous", "missing"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as raw:
                root = Path(raw).resolve()
                (root / "private").mkdir()
                cuda_root = root / "cuda"
                (cuda_root / "bin").mkdir(parents=True)
                (cuda_root / "bin/cuobjdump").write_bytes(b"synthetic external CUDA inspection tool")
                dso = root / "original.so"; dso.write_bytes(b"external DSO fixture, not pinned GPU bytes")
                rows, bindings = observation_protocol()
                observed = support.normalize_trace(trace_bytes(rows), bindings)
                image = bytearray(64); image[:7] = b"\x7fELF\x02\x01\x01"
                struct.pack_into("<HH", image, 16, 2, 190)

                def inspect(command, *, mode=mode, image=image, observed=observed, **kwargs):
                    output = b""
                    if "--version" in command: output = b"external cuobjdump protocol\n"
                    elif "-lelf" in command:
                        output = b"ELF file 1: original.1.sm_121.cubin\n"
                        if mode == "ambiguous": output += b"ELF file 2: original.2.sm_121.cubin\n"
                    elif "-xelf" in command:
                        (Path(kwargs["cwd"]) / command[2]).write_bytes(image)
                    elif "-symbols" in command:
                        name = "not_the_observed_entry" if mode == "missing" else observed["entry"]
                        output = ("STT_FUNC STO_ENTRY " + name + "\n").encode()
                    elif "-lptx" in command: output = b"No PTX file found\n"
                    return subprocess.CompletedProcess(command, 0, output, b"")

                with patch("subprocess.run", side_effect=inspect):
                    if mode == "unique":
                        result = worker.extract_original_cubin(dso, cuda_root, root, observed)
                        self.assertEqual(result["sha256"], support.digest(image))
                        self.assertFalse(result["loaded_image_bytes_observed"])
                        self.assertEqual((root / "persistent_topk.cubin").read_bytes(), image)
                    else:
                        with self.assertRaisesRegex(support.CaptureError, "uniquely"):
                            worker.extract_original_cubin(dso, cuda_root, root, observed)
                        self.assertFalse((root / "persistent_topk.cubin").exists())
                    diagnostics = json.loads((root / "private/cuobjdump.json").read_bytes())
                    self.assertEqual(diagnostics[0]["arguments"], ["--version"])
                    self.assertTrue(any(row["arguments"][0] == "-lelf" for row in diagnostics))


if __name__ == "__main__":
    unittest.main()
