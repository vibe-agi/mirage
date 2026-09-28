"""Host protocol/filesystem tests; the external executable is not a GPU Oracle."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "experiments/glm_moe_dsa"))
from test_verify_resident_operand_oracle import _publish_metadata, package_fixture

SPEC = importlib.util.spec_from_file_location(
    "q_b_native_verifier", HERE.parent / "tools/verify_native_probe.py"
)
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)


def reference_bytes(*, indexer=False, tokens=1):
    # Four 16-byte groups, each containing one or two active packed I32 words.
    scale = b"".join(
        b"".join(bytes([group * tokens + token + 1, 0, 0, 0]) for token in range(tokens))
        + bytes(16 - tokens * 4) for group in range(4))
    output_elements = tokens * (4096 if indexer else 16384)
    return {"input_fp8": b"\x38" * (tokens * 2048),
            "oracle_input_scale": scale[:48 + tokens * 4],
            "index_q" if indexer else "q_output": b"\x80\x3f" * output_elements}, scale


def fixture(root, *, indexer=False, tokens=1):
    """Real portable Package; synthetic bytes and external build/probe protocol."""
    measurement, package, build = (root / name for name in ("measurement", "package", "build"))
    measurement.mkdir()
    build.mkdir()
    if tokens == 1:
        measured_path = (HERE.parents[4] / "reports/glm53-753b-plan-review" /
                         ("indexer-q-b-measurement.json" if indexer else "q-b-measurement.json"))
    else:
        measured_path = (HERE.parents[4] / "reports/glm53-753b-layer0-m2-prefix/q-b-measurement" /
                         ("indexer_q_b-a" if indexer else "q_b-a") / "measurement.json")
    measured = json.loads(measured_path.read_bytes())
    # This is a newly constructed synthetic protocol receipt, not a rewrite of
    # the frozen GPU measurement. Bind the actual reader used by this fixture.
    reference, scale = reference_bytes(indexer=indexer, tokens=tokens)
    raw = {**reference, "candidate_input_scale": scale,
           "normalized_q_c": b"\x00\x40" * (tokens * 2048),
           "weight": b"\x38" * (8388608 if indexer else 33554432),
           "weight_scale": b"\x7f" * (65536 if indexer else 262144)}
    if not indexer:
        raw.update(q_nope=b"\x80\x3f" * (tokens * 12288),
                   q_pe=b"\x80\x3f" * (tokens * 4096))
    for role, payload in raw.items():
        (measurement / (role + ".bin")).write_bytes(payload)
        measured["raw_artifacts"][role]["sha256"] = package_fixture._sha(payload)
    measured["norm_input_binding"]["artifact"]["sha256"] = package_fixture._sha(raw["normalized_q_c"])
    built = package_fixture._build_package(package)
    identity = measured["package_verification"]["identity"]
    for target in (built["model"]["identity"], built["plan"]["identity"], built["resident"]["identity"]):
        target.update(identity)
    built["expert"].update(model_id=identity["model_id"], revision=identity["revision"],
                           source_layout_sha256=identity["source_layout_sha256"])
    built["model"]["experts"][0]["index_sha256"] = package_fixture._write_json(
        package / "experts/node-a/index.json", built["expert"])
    names, offset = {}, 0
    for index, (operand, view) in enumerate(zip(built["plan"]["resident_operands"], built["resident"]["views"])):
        payload = b"ABCD"
        if index < 2:
            role = ("weight", "weight_scale")[index]
            template = measured["package_reads"][role]["view"]
            names[operand["view_id"]] = template["view_id"]
            for key in ("view_id", "dtype", "element_bytes", "shape", "element_strides", "bytes"):
                operand[key] = template[key]
            view.update({key: operand[key] for key in ("view_id", "dtype", "element_bytes", "shape", "element_strides")})
            payload = raw[role]
        view.update(offset=offset, length=len(payload), sha256=package_fixture._sha(payload))
        offset += len(payload)
    for node in built["plan"]["nodes"]:
        node["resident_views"] = [names.get(name, name) for name in node["resident_views"]]
    pack = raw["weight"] + raw["weight_scale"] + b"ABCDABCD"
    (package / "resident/resident.pack").write_bytes(pack)
    built["resident"].update(pack_bytes=len(pack), data_bytes=len(pack), pack_sha256=package_fixture._sha(pack))
    built["model"]["totals"]["resident_pack_bytes"] = len(pack)
    package_sha = _publish_metadata(package, built)
    # The reader really parses, verifies and retains this fixture's pack.
    with verifier.comparison.operands._verified_package(package, package_sha) as (verified, _):
        measured["package_verification"] = verified["verification"]
        for role, view in zip(("weight", "weight_scale"), verified["views"]):
            measured["package_reads"][role] = {"view": view, "view_relative_offset": 0,
                                               "read_bytes": len(raw[role]), "raw_sha256": package_fixture._sha(raw[role])}
    measured["expected_model_root_sha256"] = package_sha
    measurement_sha = package_fixture._write_json(measurement / "measurement.json", measured)
    measured_m1 = json.loads((HERE.parents[4] / "reports/glm53-753b-plan-review/q-b-measurement.json").read_bytes())
    modules = [("gemm", "gemm", 1, measured_m1), ("quant", "quant", 1, measured_m1)]
    if tokens == 2:
        modules += [("gemm_m2", "gemm", 2, measured), ("quant_m2", "quant", 2, measured)]
    for artifact, module, module_tokens, source_measurement in modules:
        cubin = b"synthetic-host-build-protocol-" + artifact.encode()
        (build / ("q_b_" + artifact + ".cubin")).write_bytes(cubin)
        if module == "gemm":
            source = HERE.parent / f"cuda/gemm_m{module_tokens}.cu"
        elif module_tokens == 1:
            source = HERE.parent.parent / "cuda/shared_m1_glue.cu"
        else:
            source = HERE.parent / "cuda/quant_m2.cu"
        attestation = {
            "schema_version": 1, "kind": "q-b-private-module-build", "module": module,
            "measurement_sha256": verifier.MEASUREMENT_SHA256 if module_tokens == 1 else verifier.M2_MEASUREMENT_SHA256,
            "source_sha256": package_fixture._sha(source.read_bytes()),
            "cubin_sha256": package_fixture._sha(cubin), "cubin_bytes": len(cubin),
            "compiler_version": "13.0.88", "compiler_sha256": "a" * 64,
            "entry_symbols": source_measurement["jit_artifacts"][0]["entry_symbols"] if module == "gemm" else (
                ["mirage_glm_shared_add_m1", "mirage_glm_shared_quantize_hidden_m1",
                 "mirage_glm_shared_swiglu_quantize_m1"] if module_tokens == 1 else
                ["mirage_glm_q_b_quantize_hidden_m2"]),
            "binary": {"elf_arch": "sm_120", "embedded_ptx": False},
            "native_header_hashes_sha256": package_fixture._sha(verifier.capture.aot.canonical_json({
                **source_measurement["jit_header_sha256"],
                **source_measurement["jit_cutlass"]["header_files"]})) if module == "gemm" else None,
            "base_header_hashes_sha256": package_fixture._sha(verifier.capture.aot.canonical_json({
                **source_measurement["jit_header_sha256"],
                **source_measurement["jit_cutlass"]["header_files"]})) if module == "gemm" else None,
            "header_override": None,
            "helper_source_sha256": measured["helper_source_sha256"]["aot_freeze_support"],
            "attester_source_sha256": package_fixture._sha((HERE.parent / "tools/attest_build.py").read_bytes()),
            "numerical_acceptance": False,
        }
        if module_tokens == 2:
            attestation.update(tokens=2,
                               measurement_sha256_by_run=verifier._M2_MEASUREMENT_SHA256_BY_RUN)
        package_fixture._write_json(build / ("q_b_" + artifact + "_build.json"), attestation)
    (root / "fake-results.bin").write_bytes(reference["input_fp8"] + scale + reference["index_q" if indexer else "q_output"])
    native = root / "fake-native"
    native.write_text(
        f"#!{sys.executable}\nimport hashlib,sys\nfrom pathlib import Path\n"
        f"assert sys.argv[1:]=={((['--indexer'] if indexer else []) + (['--tokens', '2'] if tokens == 2 else []))!r}\n"
        f"raw=sys.stdin.buffer.read()\nassert len(raw)=={tokens*4096 + len(raw['weight']) + len(raw['weight_scale'])}\n"
        f"assert hashlib.sha256(raw[:{tokens*4096}]).hexdigest()=={package_fixture._sha(raw['normalized_q_c'])!r}\n"
        f"assert hashlib.sha256(raw[{tokens*4096}:{tokens*4096+len(raw['weight'])}]).hexdigest()=={package_fixture._sha(raw['weight'])!r}\n"
        f"assert hashlib.sha256(raw[{tokens*4096+len(raw['weight'])}:]).hexdigest()=={package_fixture._sha(raw['weight_scale'])!r}\n"
        f"sys.stdout.buffer.write(Path({str(root / 'fake-results.bin')!r}).read_bytes())\n")
    native.chmod(0o700)
    args = {"measurement": measurement, "package_root": package, "probe": native,
            "output": root / "result", "build_dir": build,
            "expected_measurement_sha256": measurement_sha, "expected_model_root_sha256": package_sha}
    if indexer:
        args["indexer"] = True
    if tokens == 2:
        args["tokens"] = 2
    return args


class QbVerifierTest(unittest.TestCase):
    def test_m2_q_b_and_indexer_use_the_exact_capacity_two_protocol(self):
        for indexer in (False, True):
            with self.subTest(indexer=indexer), tempfile.TemporaryDirectory() as temporary:
                args = fixture(Path(temporary).resolve(), indexer=indexer, tokens=2)
                verifier.run(**args)
                report = json.loads((args["output"] / "receipt.json").read_bytes())
                output_role = "index_q" if indexer else "q_output"
                self.assertTrue(report["numerical_gate_passed"])
                self.assertTrue(report["comparisons"][output_role]["bitwise_equal"])
                self.assertTrue(report["gates"]["q_bitwise_equality_required"])
                self.assertEqual((report["tokens"], report["descriptor_capacity"],
                                  report["workspace_bytes"]), (2, 2, 4160))
                self.assertEqual(report["input_bytes"], 8462336 if indexer else 33824768)
                self.assertEqual((args["output"] / "native.bin").stat().st_size,
                                 20544 if indexer else 69696)
                self.assertEqual(set(report["build_artifacts"]),
                                 {"gemm", "quant", "gemm_m2", "quant_m2"})

    def test_m2_rejects_each_exact_quant_scale_and_output_mismatch_class(self):
        reference, scale = reference_bytes(tokens=2)
        raw = bytearray(reference["input_fp8"] + scale + reference["q_output"])
        for label, offset in (("second quantized row", 2048),
                              ("complete scale padding", 4096 + 63),
                              ("finite near output", 4160)):
            with self.subTest(label=label):
                changed = bytearray(raw)
                changed[offset] ^= 1
                result = verifier.check_result(bytes(changed), reference, tokens=2)
                self.assertFalse(result["numerical_gate_passed"])
        nonfinite = bytearray(raw)
        nonfinite[4160:4162] = b"\xc0\x7f"
        self.assertFalse(verifier.check_result(bytes(nonfinite), reference, tokens=2)[
            "comparisons"]["q_output"]["all_finite"])
        for invalid in (0, 3, True, "2", None):
            with self.subTest(tokens=invalid), self.assertRaisesRegex(ValueError, "tokens"):
                verifier.check_result(bytes(raw), reference, tokens=invalid)

    def test_original_inventory_is_checked_without_an_override_too(self):
        for module in ("gemm", "quant"):
            with self.subTest(module=module), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                args = fixture(root)
                path = args["build_dir"] / f"q_b_{module}_build.json"
                build = json.loads(path.read_bytes())
                build["base_header_hashes_sha256"] = "0" * 64
                package_fixture._write_json(path, build)
                with self.assertRaisesRegex(RuntimeError, "base_header_hashes_sha256"):
                    verifier.run(**args)
                self.assertFalse(any(root.glob(".q-b-native-*/native.bin")))

    def test_gemm_override_cannot_be_attributed_to_quant(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            args = fixture(root)
            path = args["build_dir"] / "q_b_quant_build.json"
            build = json.loads(path.read_bytes())
            build["header_override"] = {"claimed_patch": "not admitted"}
            package_fixture._write_json(path, build)
            with self.assertRaisesRegex(ValueError, "override"):
                verifier.run(**args)
            self.assertFalse(args["output"].exists())
            self.assertFalse(any(root.glob(".q-b-native-*/native.bin")))

    def test_unproven_gemm_override_is_rejected_before_native_execution(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            args = fixture(root)
            path = args["build_dir"] / "q_b_gemm_build.json"
            build = json.loads(path.read_bytes())
            build["header_override"] = {"claimed_patch": "not admitted"}
            package_fixture._write_json(path, build)
            with self.assertRaisesRegex((ValueError, RuntimeError), "override"):
                verifier.run(**args)
            self.assertFalse(args["output"].exists())
            self.assertFalse(any(root.glob(".q-b-native-*/native.bin")))

    def test_exact_override_requires_both_original_and_effective_inventories(self):
        sys.path.insert(0, str(HERE.parents[1] / "tools"))
        import sm120_stage_release_override as correction

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            args = fixture(root)
            path = args["build_dir"] / "q_b_gemm_build.json"
            build = json.loads(path.read_bytes())
            measured = json.loads((args["measurement"] / "measurement.json").read_bytes())
            headers = {**measured["jit_header_sha256"], **measured["jit_cutlass"]["header_files"]}
            build["header_override"] = correction.expected_provenance()
            build["base_header_hashes_sha256"] = build["native_header_hashes_sha256"]
            # Exact policy + a stale original effective map must be rejected.
            package_fixture._write_json(path, build)
            with self.assertRaisesRegex(RuntimeError, "native_header_hashes_sha256"):
                verifier.run(**args)
            headers[correction.HEADER.as_posix()] = correction.MODIFIED_SHA256
            build["native_header_hashes_sha256"] = package_fixture._sha(verifier.capture.aot.canonical_json(headers))
            package_fixture._write_json(path, build)
            verifier.run(**args)
            result = json.loads((args["output"] / "receipt.json").read_bytes())
            self.assertEqual(result["build_artifacts"]["gemm"]["attestation"]["header_override"],
                             correction.expected_provenance())

    def test_indexer_reads_the_two_retained_package_views_and_seven_raw_roles(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = fixture(Path(temporary).resolve(), indexer=True)
            measured = json.loads((args["measurement"] / "measurement.json").read_bytes())
            with verifier.comparison.operands._verified_package(args["package_root"], args["expected_model_root_sha256"]) as (package, read):
                native, reference, selected = verifier._inputs(args["measurement"], measured, package, read, indexer=True)
            self.assertEqual(len(native), 8458240)
            self.assertEqual(len(reference), 7)
            self.assertEqual([row["view"]["view_id"] for row in selected.values()], [
                "resident.layer.0.indexer.q_b.weight", "resident.layer.0.indexer.q_b.inverse_scale"])
            self.assertEqual(native[:4096], b"\x00\x40" * 2048)
            self.assertEqual(native[4096:8392704], b"\x38" * 8388608)
            self.assertEqual(native[8392704:], b"\x7f" * 65536)

    def test_indexer_uses_the_same_numeric_gate_but_only_its_exact_output_extent(self):
        original, scale = reference_bytes()
        reference = {key: original[key] for key in ("input_fp8", "oracle_input_scale")}
        reference["index_q"] = b"\x80\x3f" * 4096
        raw = reference["input_fp8"] + scale + b"\x81\x3f" + reference["index_q"][2:]
        result = verifier.check_result(raw, reference, indexer=True)
        self.assertTrue(result["numerical_gate_passed"])
        self.assertFalse(result["comparisons"]["index_q"]["bitwise_equal"])
        self.assertEqual(result["raw_artifacts"]["index_q"]["bytes"], 8192)
        self.assertEqual(result["gates"], verifier.check_result(
            original["input_fp8"] + scale + original["q_output"], original)["gates"])
        for bad in (raw[:-1], raw + b"x", raw * 2):
            with self.assertRaises(ValueError):
                verifier.check_result(bad, reference, indexer=True)
        for invalid in (0, 1, "indexer", None):
            with self.assertRaisesRegex(ValueError, "indexer"):
                verifier.check_result(raw, reference, indexer=invalid)

    def test_quant_and_full_scale_are_exact_but_q_uses_the_frozen_metric_gate(self):
        reference, scale = reference_bytes()
        q = reference["q_output"]
        raw = reference["input_fp8"] + scale + b"\x81\x3f" + q[2:]
        result = verifier.check_result(raw, reference)
        self.assertTrue(result["numerical_gate_passed"])
        self.assertTrue(result["comparisons"]["input_fp8"]["bitwise_equal"])
        self.assertTrue(result["comparisons"]["input_scale"]["bitwise_equal"])
        metric = result["comparisons"]["q_output"]
        self.assertFalse(metric["bitwise_equal"])
        self.assertEqual(metric["max_abs"], 0.0078125)
        self.assertLess(metric["normalized_rmse"], 0.01)
        self.assertEqual(len(reference["oracle_input_scale"]), 52)
        self.assertEqual(result["raw_artifacts"]["input_scale"]["bytes"], 64)
        for offset in (0, 2048, 2052, 2111):
            bad = bytearray(raw)
            bad[offset] ^= 1
            with self.subTest(offset=offset):
                self.assertFalse(verifier.check_result(bytes(bad), reference)["numerical_gate_passed"])
        for bad_q in (b"\x00\x40" * 16384, b"\xc0\x7f" + q[2:]):
            result = verifier.check_result(reference["input_fp8"] + scale + bad_q, reference)
            self.assertFalse(result["numerical_gate_passed"])
            json.dumps(result, allow_nan=False)
        with self.assertRaisesRegex(ValueError, "length"):
            verifier.check_result(raw + b"x", reference)

    def test_true_package_operands_enter_the_native_protocol_before_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = fixture(Path(temporary).resolve())
            verifier.run(**args)
            report = json.loads((args["output"] / "receipt.json").read_bytes())
            self.assertTrue(report["numerical_gate_passed"])
            self.assertEqual(report["input_bytes"], 33820672)
            self.assertEqual(report["package"]["model_index_sha256"], args["expected_model_root_sha256"])
            self.assertEqual(len(report["input_artifacts"]), 9)
            self.assertEqual(set(report["build_artifacts"]), {"gemm", "quant"})
            self.assertFalse(report["expected_outputs_uploaded"])
            self.assertFalse(report["full_layer_qualified"])
            self.assertFalse(report["model_runtime_qualified"])
            self.assertFalse(report["launch_allocation_trace"])
            self.assertEqual((args["output"] / "native.bin").stat().st_size, 34880)

    def test_exit_numeric_padding_and_late_changes_keep_diagnostics_not_acceptance(self):
        for failure in ("exit", "numbers", "padding", "length", "late-pack", "late-binary", "late-measurement", "late-cubin", "late-raw"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                args = fixture(root)
                native = args["probe"]
                if failure == "exit":
                    native.write_text(native.read_text() + "sys.exit(9)\n")
                elif failure in ("numbers", "padding", "length"):
                    path = root / "fake-results.bin"
                    raw = bytearray(path.read_bytes())
                    if failure == "numbers":
                        raw[2112:] = b"\x00\x40" * 16384
                    elif failure == "padding":
                        raw[2111] = 1
                    else:
                        raw = b"short"
                    path.write_bytes(raw)
                else:
                    path = {"late-pack": args["package_root"] / "resident/resident.pack",
                            "late-binary": native, "late-measurement": args["measurement"] / "measurement.json",
                            "late-cubin": args["build_dir"] / "q_b_gemm.cubin",
                            "late-raw": args["measurement"] / "q_pe.bin"}[failure]
                    native.write_text(native.read_text() +
                                      f"with Path({str(path)!r}).open('r+b') as changed: changed.write(b'X')\n")
                with self.assertRaises((ValueError, RuntimeError)):
                    verifier.run(**args)
                self.assertFalse(args["output"].exists())
                staging = next(root.glob(".q-b-native-*"))
                self.assertTrue((staging / "native.bin").is_file())
                self.assertTrue((staging / "stderr.log").is_file())
                self.assertFalse((staging / "receipt.json").exists())
                self.assertFalse(json.loads((staging / "failure.json").read_text())["accepted"])
                if failure in ("numbers", "padding"):
                    self.assertFalse(json.loads((staging / "comparison.json").read_text())["numerical_gate_passed"])

    def test_external_binding_raw_shapes_hashes_and_build_entries_fail_before_native(self):
        for failure in ("external-measurement", "external-package", "raw-hash", "raw-fifo", "raw-shape", "raw-role", "raw-path", "view-offset", "build-entry", "build-hash"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                args = fixture(root)
                if failure == "external-measurement":
                    args["expected_measurement_sha256"] = "0" * 64
                elif failure == "external-package":
                    args["expected_model_root_sha256"] = "0" * 64
                elif failure in ("raw-hash", "raw-fifo"):
                    path = args["measurement"] / "q_nope.bin"
                    if failure == "raw-fifo":
                        path.unlink()
                        os.mkfifo(path)
                    else:
                        path.write_bytes(bytes(24576))
                elif failure in ("raw-shape", "raw-role", "raw-path", "view-offset"):
                    path = args["measurement"] / "measurement.json"
                    measured = json.loads(path.read_bytes())
                    if failure == "raw-shape":
                        measured["raw_artifacts"]["weight_scale"]["element_strides"] = [4, 1]
                    elif failure == "raw-role":
                        del measured["raw_artifacts"]["q_pe"]
                    elif failure == "raw-path":
                        measured["raw_artifacts"]["q_pe"]["file"] = "../fake-results.bin"
                    else:
                        measured["package_reads"]["weight"]["view"]["offset"] += 4
                    args["expected_measurement_sha256"] = package_fixture._write_json(path, measured)
                else:
                    path = args["build_dir"] / "q_b_gemm_build.json"
                    attestation = json.loads(path.read_bytes())
                    attestation["entry_symbols" if failure == "build-entry" else "cubin_sha256"] = ["wrong"] if failure == "build-entry" else "0" * 64
                    package_fixture._write_json(path, attestation)
                with self.assertRaises((ValueError, RuntimeError)) as caught:
                    verifier.run(**args)
                expected_reason = {"raw-shape": "weight_scale element_strides",
                                   "raw-role": "exact raw roles", "raw-path": "q_pe file",
                                   "view-offset": "complete bound view weight"}.get(failure)
                if expected_reason is not None:
                    self.assertIn(expected_reason, str(caught.exception))
                self.assertFalse(args["output"].exists())
                staging = next(root.glob(".q-b-native-*"))
                self.assertFalse((staging / "native.bin").exists())
                self.assertFalse((staging / "receipt.json").exists())

    def test_memcheck_requires_unique_zero_error_and_leak_summaries(self):
        clean = "========= ERROR SUMMARY: 0 errors\n========= LEAK SUMMARY: 0 bytes leaked in 0 allocations\n"
        for summary in (clean, clean.replace("0 errors", "1 error"), clean.splitlines()[0] + "\n", clean + clean):
            with self.subTest(summary=summary), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                args = fixture(root)
                sanitizer = root / "sanitizer-binary"
                sanitizer.write_text(
                    f"#!{sys.executable}\nimport subprocess,sys\nfrom pathlib import Path\n"
                    "assert sys.argv[1:9]==['--tool','memcheck','--padding','128','--leak-check','full','--error-exitcode','99']\n"
                    "child=subprocess.run([sys.argv[-1]],input=sys.stdin.buffer.read(),capture_output=True,check=False)\n"
                    f"Path(sys.argv[sys.argv.index('--log-file')+1]).write_text({summary!r})\n"
                    "sys.stdout.buffer.write(child.stdout)\nsys.stderr.buffer.write(child.stderr)\nsys.exit(child.returncode)\n")
                sanitizer.chmod(0o700)
                # CUDA installations commonly expose this tool through a symlink.
                (root / "compute-sanitizer").symlink_to(sanitizer)
                with patch.dict(os.environ, {"PATH": str(root) + os.pathsep + os.environ["PATH"]}):
                    if summary == clean:
                        verifier.run(**args, memcheck=True)
                        report = json.loads((args["output"] / "receipt.json").read_bytes())
                        self.assertTrue(report["device_memcheck"])
                        self.assertEqual(report["compute_sanitizer"]["log_sha256"], package_fixture._sha(clean.encode()))
                    else:
                        with self.assertRaisesRegex(ValueError, "memcheck"):
                            verifier.run(**args, memcheck=True)
                        self.assertFalse(args["output"].exists())

    def test_cli_runs_the_same_real_file_protocol(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = fixture(Path(temporary).resolve())
            command = [sys.executable, str(HERE.parent / "tools/verify_native_probe.py")]
            for name, value in args.items():
                command.extend(["--" + name.replace("_", "-"), str(value)])
            child = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(child.returncode, 0, child.stderr)
            self.assertTrue((args["output"] / "receipt.json").is_file())

    def test_cli_routes_indexer_m2_to_the_same_capacity_two_protocol(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = fixture(Path(temporary).resolve(), indexer=True, tokens=2)
            command = [sys.executable, str(HERE.parent / "tools/verify_native_probe.py")]
            for name in ("measurement", "package_root", "probe", "output", "build_dir",
                         "expected_measurement_sha256", "expected_model_root_sha256"):
                command.extend(["--" + name.replace("_", "-"), str(args[name])])
            command.extend(("--indexer", "--tokens", "2"))
            child = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(child.returncode, 0, child.stderr)
            report = json.loads((args["output"] / "receipt.json").read_bytes())
            self.assertEqual((report["tokens"], report["descriptor_capacity"]), (2, 2))


if __name__ == "__main__":
    unittest.main()
