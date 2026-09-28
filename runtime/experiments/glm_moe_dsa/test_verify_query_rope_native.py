"""Host protocol boundaries only; no CUDA or invented numerical Oracle."""

import copy
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import verify_query_rope_native as verify


def results():
    expected = {
        "query": b"\x80\x3f" * 36864,
        "index_q_fp8": b"\x38" * 4096,
        "adjusted_weights": b"\x00\x00\x80\x3f" * 32,
    }
    return expected, b"".join(expected.values()) * 4


def host_elf_with_cubin_sections(cubin, sections):
    """Synthetic external ELF section protocol, never executable CUDA evidence."""
    names = b"\0.shstrtab\0" + b"".join(name.encode() + b"\0" for name, _ in sections)
    raw = bytearray(64)
    raw[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<H", raw, 18, 183)
    table = [(0,) * 10, (1, 3, 0, 0, 64, len(names), 0, 0, 1, 0)]
    raw.extend(names)
    for name, flags in sections:
        table.append((names.index(name.encode() + b"\0"), 1, flags, 0,
                      len(raw), len(cubin), 0, 0, 16, 0))
        raw.extend(cubin)
    struct.pack_into("<Q", raw, 40, len(raw))
    struct.pack_into("<HHH", raw, 58, 64, len(table), 1)
    for row in table:
        raw.extend(struct.pack("<IIQQQQIIQQ", *row))
    return bytes(raw)


class QueryNativeTest(unittest.TestCase):
    def test_reviewed_consumer_sources_do_not_relabel_historical_capture(self):
        path = (Path(__file__).resolve().parents[3]
                / "reports/glm53-753b-plan-review/query-rope-measurement-repeat.json")
        encoded = path.read_bytes()
        measured = json.loads(encoded)
        verify.measurement_contract(measured)
        observed = verify._sources(measured)
        self.assertEqual(observed["qkv_a_probe.py"],
                         "d2efdd27f0d6ace4aeb0d1272780b3343ec3ece17159b7ebc2943767eca08319")
        self.assertEqual(observed["verify_resident_operand_oracle.py"],
                         "a7813b2f694539b9c32817ae3be11bef5baf90f689595aab60ec8872e60bac49")
        self.assertEqual(observed["mirage/io_reader.py"],
                         "aed58d6107ef2cc52c7bf9cdab41567f36b472268ee543f3b5bcd8c8d5461749")
        self.assertEqual(measured["helper_source_sha256"]["qkv_a_probe.py"],
                         "3a47d51044dd835408ecdbcb90ad82b8467adda0aa589db05d8efbe4be9a8e64")
        self.assertEqual(measured["helper_source_sha256"]["verify_resident_operand_oracle.py"],
                         "d4f34de21fc5416211dcce37cca899225a9b0e9f691f7389dcc44051109d35a9")
        self.assertEqual(path.read_bytes(), encoded)

    def test_non_bool_mode_cannot_select_sources_or_start_a_child(self):
        expected, _ = results()
        with patch.object(verify.subprocess, "run") as child:
            for invalid in (0, 1, "true", None):
                with self.assertRaisesRegex(ValueError, "resident_plugin"):
                    verify._sources({}, resident_plugin=invalid)
                with self.assertRaisesRegex(ValueError, "resident_plugin"):
                    verify.execute_native(
                        Path("probe"),
                        bytes(123208),
                        expected,
                        Path("unused"),
                        memcheck=False,
                        resident_plugin=invalid,
                    )
            child.assert_not_called()

    def test_native_plugin_selection_reaches_comparison_without_changing_wire(self):
        expected, output = results()
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            with (
                patch.object(
                    verify.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 0, output, b""),
                ) as child,
                patch.dict(verify.os.environ, {}, clear=True),
            ):
                result, _ = verify.execute_native(
                    root / "plugin-probe",
                    bytes(123208),
                    expected,
                    root,
                    memcheck=False,
                    resident_plugin=True,
                )
                self.assertEqual(list(result["modes"]), list(verify.PLUGIN_MODES))
                self.assertEqual(child.call_args.args[0], [str(root / "plugin-probe")])
                self.assertEqual(child.call_args.kwargs["input"], bytes(123208))

    def test_run_rejects_non_bool_plugin_mode_before_creating_output(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            for invalid in (0, 1, "true", None):
                with self.assertRaisesRegex(ValueError, "resident_plugin"):
                    verify.run(
                        root,
                        root,
                        root / "probe",
                        root / "result",
                        expected_probe_sha256="0" * 64,
                        resident_plugin=invalid,
                    )
                self.assertEqual(list(root.iterdir()), [])

    def test_plugin_source_provenance_is_separate_from_the_default_driver(self):
        measured = json.loads(
            (
                Path(__file__).resolve().parents[3]
                / "reports/glm53-753b-plan-review/query-rope-measurement-repeat.json"
            ).read_bytes()
        )
        driver = verify._sources(measured)
        plugin = verify._sources(measured, resident_plugin=True)
        self.assertIn("native_probe.cpp", driver)
        self.assertNotIn("native_probe.cpp", plugin)
        for name, digest in verify.PLUGIN_SOURCE_SHA256.items():
            self.assertNotIn(name, driver)
            self.assertEqual(plugin[name], digest)
            changed = dict(verify.PLUGIN_SOURCE_SHA256, **{name: "0" * 64})
            with patch.object(verify, "PLUGIN_SOURCE_SHA256", changed):
                with self.assertRaises(RuntimeError):
                    verify._sources(measured, resident_plugin=True)
                self.assertEqual(verify._sources(measured), driver)
        with patch.object(verify, "PROBE_SOURCE_SHA256", "0" * 64):
            with self.assertRaises(RuntimeError):
                verify._sources(measured)
            self.assertEqual(verify._sources(measured, resident_plugin=True), plugin)

    def test_resident_plugin_is_explicit_and_checks_all_four_instance_outputs(self):
        expected, raw = results()
        self.assertEqual(
            list(verify.check_result(raw, expected)["modes"]), list(verify.MODES)
        )
        result = verify.check_result(raw, expected, resident_plugin=True)
        self.assertEqual(
            list(result["modes"]),
            [
                "instance0_guarded",
                "instance1_guarded",
                "instance0_exact",
                "instance1_exact",
            ],
        )
        for mode in range(4):
            changed = bytearray(raw)
            changed[mode * 77952] ^= 1
            with self.assertRaisesRegex(ValueError, "byte-exact"):
                verify.check_result(bytes(changed), expected, resident_plugin=True)
        for invalid in (0, 1, "true", None):
            with self.assertRaisesRegex(ValueError, "resident_plugin"):
                verify.check_result(raw, expected, resident_plugin=invalid)

    def test_binary_requires_external_identity_and_exactly_one_embedded_cubin(self):
        # Synthetic ELF protocol fixture, never an executable or numerical Oracle.
        cubin = b"host-only-cubin" + bytes(34128 - len(b"host-only-cubin"))
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            probe = root / "probe"
            inspector = root / "bin/cuobjdump"
            inspector.parent.mkdir()
            inspector.write_bytes(b"host-only-inspector")
            for damage in (None, "debug-copy", "hash", "architecture", "missing", "duplicate", "unclassified-copy"):
                with self.subTest(damage=damage):
                    sections = [] if damage == "missing" else [(".rodata", 2)]
                    if damage == "duplicate":
                        sections.append((".rodata.second", 2))
                    elif damage == "debug-copy":
                        sections.append((".debug_info", 0))
                    elif damage == "unclassified-copy":
                        sections.append((".unclassified", 0))
                    raw = host_elf_with_cubin_sections(cubin, sections)
                    if damage == "architecture":
                        raw = b"not-elf" + raw[7:]
                    probe.write_bytes(raw)
                    digest = "0" * 64 if damage == "hash" else verify.aot.sha256(raw)
                    with (
                        patch.object(verify, "CUBIN_SHA256", verify.aot.sha256(cubin)),
                        patch.object(
                            verify.aot,
                            "inspect_single_elf_no_ptx",
                            return_value={"elf_arch": "sm_121a", "embedded_ptx": False},
                        ),
                        patch.object(
                            verify.aot,
                            "kernel_entry_symbols",
                            return_value=["_fused_q_kernel"],
                        ),
                    ):
                        if damage in (None, "debug-copy"):
                            evidence = verify._probe_evidence(
                                probe, digest, cubin, root, root / "kernel.cubin"
                            )
                            self.assertEqual(evidence["embedded_cubin_occurrences"], 2 if damage == "debug-copy" else 1)
                            self.assertEqual(evidence["loadable_cubin_occurrences"], 1)
                            self.assertEqual(evidence["nonloaded_debug_cubin_occurrences"], int(damage == "debug-copy"))
                            self.assertEqual(evidence["sha256"], digest)
                        else:
                            with self.assertRaises((ValueError, RuntimeError)):
                                verify._probe_evidence(
                                    probe, digest, cubin, root, root / "kernel.cubin"
                                )

    def test_memcheck_requires_one_zero_error_and_leak_summary(self):
        expected, output = results()
        good = b"========= LEAK SUMMARY: 0 bytes leaked in 0 allocations\n========= ERROR SUMMARY: 0 errors\n"
        for log in (good, b"", good.replace(b"0 errors", b"1 errors"), good + good):
            with self.subTest(log=log), tempfile.TemporaryDirectory() as name:
                root = Path(name).resolve()
                tool = root / "compute-sanitizer"
                tool.write_bytes(b"host-only-external-tool")

                def child(*args, root=root, log=log, **kwargs):
                    (root / "memcheck.log").write_bytes(log)
                    return subprocess.CompletedProcess([], 0, output, b"")

                with (
                    patch.object(verify.shutil, "which", return_value=str(tool)),
                    patch.object(verify.subprocess, "run", side_effect=child),
                    patch.dict(verify.os.environ, {}, clear=True),
                ):
                    if log == good:
                        result, sanitizer = verify.execute_native(
                            root / "probe", bytes(123208), expected, root, memcheck=True
                        )
                        self.assertTrue(result["numerical_gate_passed"])
                        self.assertEqual(
                            sanitizer["log_sha256"], verify.aot.sha256(good)
                        )
                    else:
                        with self.assertRaisesRegex(ValueError, "memcheck"):
                            verify.execute_native(
                                root / "probe",
                                bytes(123208),
                                expected,
                                root,
                                memcheck=True,
                            )
                    self.assertFalse((root / "receipt.json").exists())

    def test_existing_output_is_untouched(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            output = root / "result"
            output.mkdir()
            (output / "receipt.json").write_bytes(b"existing evidence")
            with self.assertRaisesRegex(ValueError, "fresh"):
                verify.run(
                    root, root, root / "probe", output, expected_probe_sha256="0" * 64
                )
            self.assertEqual(
                (output / "receipt.json").read_bytes(), b"existing evidence"
            )
            self.assertEqual(list(root.iterdir()), [output])

    def test_native_failure_timeout_and_bad_comparison_retain_raw_without_receipt(self):
        expected, output = results()
        for mode in ("ok", "native-failure", "short", "trailing", "changed", "timeout"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as name:
                root = Path(name).resolve()
                raw = output
                if mode == "short":
                    raw = raw[:-1]
                elif mode == "trailing":
                    raw += b"x"
                elif mode == "changed":
                    raw = b"x" + raw[1:]
                completed = subprocess.CompletedProcess(
                    [], 1 if mode == "native-failure" else 0, raw, b"native diagnostic"
                )
                error = subprocess.TimeoutExpired(
                    [], 300, output=b"partial", stderr=b"timeout"
                )
                with patch.object(
                    verify.subprocess,
                    "run",
                    side_effect=error if mode == "timeout" else None,
                    return_value=completed,
                ) as run:
                    if mode == "ok":
                        result, _ = verify.execute_native(
                            root / "probe",
                            bytes(123208),
                            expected,
                            root,
                            memcheck=False,
                        )
                        self.assertTrue(result["numerical_gate_passed"])
                    else:
                        with self.assertRaises((ValueError, subprocess.TimeoutExpired)):
                            verify.execute_native(
                                root / "probe",
                                bytes(123208),
                                expected,
                                root,
                                memcheck=False,
                            )
                    self.assertEqual(run.call_args.kwargs["input"], bytes(123208))
                    self.assertEqual(run.call_args.kwargs["timeout"], 300)
                self.assertEqual(
                    (root / "native.bin").read_bytes(),
                    b"partial" if mode == "timeout" else raw,
                )
                self.assertTrue((root / "stderr.log").is_file())
                self.assertFalse((root / "receipt.json").exists())

    def test_cli_rejects_unbound_reference_without_starting_native_or_publishing(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            (root / "measurement.json").write_text("{}")
            command = [
                sys.executable,
                str(Path(verify.__file__)),
                "--measurement",
                str(root),
                "--package-root",
                str(root),
                "--probe",
                str(root / "absent-probe"),
                "--expected-probe-sha256",
                "0" * 64,
                "--output",
                str(root / "result"),
            ]
            for options in ([], ["--resident-plugin"]):
                completed = subprocess.run(
                    command + options, capture_output=True, timeout=15, check=False
                )
                self.assertEqual(completed.returncode, 1)
            self.assertFalse((root / "result").exists())
            self.assertEqual(
                len(list(root.glob(".query-rope-native-*/failure.json"))), 2
            )
            self.assertEqual(list(root.glob(".query-rope-native-*/receipt.json")), [])

    def test_prepared_input_uses_the_package_rope_and_never_expected_outputs(self):
        from test_norm_rope_probe import package_metadata

        package = package_metadata()
        package["verification"]["model_index_sha256"] = verify.MODEL_ROOT_SHA256
        package["verification"]["identity"] = {
            "model_id": "zai-org/GLM-5.3",
            "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
            "source_layout_sha256": "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb",
            "target_sm": "sm_121",
            "compute_dtype": "bf16",
            "checkpoint_storage_dtype": "fp8",
            "accumulation_dtype": "fp32",
            "kernel_plugin_abi": 1,
        }
        package["plan"]["nodes"].append(
            {
                "node_id": "layer.0.query_rope_quant",
                "kernel_id": "glm_moe_dsa.fused_query_rope_quant.v1",
                "inputs": [
                    "activation.layer.0.q",
                    "activation.layer.0.q_latent",
                    "input.positions",
                    "activation.layer.0.raw_index_query",
                    "activation.layer.0.index_weights",
                ],
                "outputs": [
                    "activation.layer.0.mla_query",
                    "activation.layer.0.index_query_fp8",
                    "activation.layer.0.index_query_weight",
                ],
                "resident_views": ["resident.rope.cos_sin_cache"],
                "mutable_state": [],
                "workspace_bytes": 0,
                "workspace_alignment": 256,
            }
        )
        rope = b"\x80\x3f" * 8192
        raw = {
            "q_pe.storage": bytes(32768),
            "ql_nope.storage": bytes(65536),
            "index_q.storage": bytes(8192),
            "index_weights.storage": bytes(320),
            "positions.storage": bytes(8),
        }
        raw.update(
            {
                role + "." + form: rope
                for role in ("q_rope_table", "index_rope_table")
                for form in ("logical", "storage")
            }
        )
        roots = (
            verify.MODEL_ROOT_SHA256,
            "53ac677ca1087e0d546ae1a762f6f49c244e6214ef6bcccef4630012e2f9d442",
        )
        for selected_root, damage in (
            (root, failure)
            for root in roots
            for failure in (None, "rope", "position", "root", "node")
        ):
            with self.subTest(root=selected_root, damage=damage):
                current, inputs = copy.deepcopy(package), dict(raw)
                current["verification"]["model_index_sha256"] = selected_root
                if damage == "rope":
                    inputs["q_rope_table.logical"] = bytes(16384)
                elif damage == "position":
                    inputs["positions.storage"] = struct.pack("<q", 1)
                elif damage == "root":
                    current["verification"]["model_index_sha256"] = "0" * 64
                elif damage == "node":
                    current["plan"]["nodes"][-1]["resident_views"] = []
                reads = []

                def read(view, reads=reads):
                    reads.append(view)
                    return rope

                if damage is None:
                    payload, selected = verify.package_input(
                        current, read, inputs, selected_root
                    )
                    self.assertEqual(
                        payload,
                        rope
                        + b"".join(
                            raw[name]
                            for name in (
                                "q_pe.storage",
                                "ql_nope.storage",
                                "index_q.storage",
                                "index_weights.storage",
                                "positions.storage",
                            )
                        ),
                    )
                    self.assertEqual(len(payload), 123208)
                    self.assertEqual(reads, ["resident.rope.cos_sin_cache"])
                    self.assertEqual(selected["read_bytes"], 16384)
                else:
                    with self.assertRaises((RuntimeError, ValueError)):
                        verify.package_input(
                            current, read, inputs, selected_root
                        )

    def test_artifact_reader_refuses_tamper_short_trailing_traversal_and_symlink(self):
        for damage in (None, "tamper", "short", "trailing", "traversal", "symlink"):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as name:
                root = Path(name).resolve()
                path = root / "q_scale.logical.bin"
                raw = struct.pack("<f", 1.0)
                path.write_bytes(raw)
                row = {
                    "role": "q_scale.logical",
                    "file": path.name,
                    "bytes": 4,
                    "sha256": verify.aot.sha256(raw),
                }
                if damage == "tamper":
                    path.write_bytes(b"zero")
                elif damage == "short":
                    path.write_bytes(raw[:-1])
                elif damage == "trailing":
                    path.write_bytes(raw + b"x")
                elif damage == "traversal":
                    row["file"] = "../outside"
                elif damage == "symlink":
                    target = root / "target"
                    path.replace(target)
                    path.symlink_to(target)
                if damage is None:
                    self.assertEqual(
                        verify.verify_artifacts(root, {"q_scale.logical": row}),
                        {"q_scale.logical": raw},
                    )
                else:
                    with self.assertRaises((RuntimeError, ValueError)):
                        verify.verify_artifacts(root, {"q_scale.logical": row})

    def test_frozen_measurement_contract_binds_layout_profile_and_source_scope(self):
        raw = (
            Path(__file__).resolve().parents[3]
            / "reports/glm53-753b-plan-review/query-rope-measurement-repeat.json"
        ).read_bytes()
        original = json.loads(raw)
        verify.measurement_contract(original)
        self.assertEqual(
            verify._sources(original)["native_probe.cpp"], verify.PROBE_SOURCE_SHA256
        )
        for path, value in (
            (("captures", "q_pe", "tensor", "storage_offset"), 0),
            (("captures", "adjusted_weights", "tensor", "element_strides"), [32, 1]),
            (("worker_reference_profile", "full_layer_qualified"), True),
            (("backend_source_reconciliation", "installed", "sha256"), "0" * 64),
            (
                (
                    "installed_source_extension",
                    "vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py",
                ),
                "0" * 64,
            ),
            (("compiler", "shared_memory_bytes"), 16),
            (
                ("compiler", "driver_parameters", 26, "packed_little_endian_hex"),
                "00000000",
            ),
        ):
            with self.subTest(path=path):
                changed = copy.deepcopy(original)
                target = changed
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(RuntimeError):
                    verify.measurement_contract(changed)

    def test_four_ordered_modes_compare_every_output_byte(self):
        expected, raw = results()
        result = verify.check_result(raw, expected)
        self.assertTrue(result["numerical_gate_passed"])
        self.assertEqual(
            list(result["modes"]),
            ["upstream_guarded", "plan_guarded", "upstream_exact", "plan_exact"],
        )
        self.assertEqual(result["result_bytes"], 311808)

    def test_short_trailing_changed_or_nonfinite_results_are_rejected(self):
        expected, raw = results()
        for changed in (b"", raw[:-1], raw + b"x"):
            with self.assertRaises(ValueError):
                verify.check_result(changed, expected)
        for mode in range(4):
            for offset in (0, 73727, 73728, 77823, 77824, 77951):
                with self.subTest(mode=mode, offset=offset):
                    changed = bytearray(raw)
                    changed[mode * 77952 + offset] ^= 1
                    with self.assertRaises(ValueError):
                        verify.check_result(bytes(changed), expected)
        for role, value in (
            ("query", b"\x80\x7f" * 36864),
            ("index_q_fp8", b"\x7f" * 4096),
            ("adjusted_weights", struct.pack("<f", float("inf")) * 32),
        ):
            changed = dict(expected, **{role: value})
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                verify.check_result(b"".join(changed.values()) * 4, changed)


if __name__ == "__main__":
    unittest.main()
