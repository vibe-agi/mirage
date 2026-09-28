"""Real CLI/file integration; synthetic receipts do not prove CUDA numerics."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[5]
PROJECTION_FILES = {
    "receipt.json",
    "receipt.sha256",
    "kernel.cu",
    "kernel.cubin",
    "LICENSE.DeepGEMM",
    "LICENSE.CUTLASS",
    "LICENSE.vLLM",
}
ROUTED_FILES = {
    "receipt.json",
    "receipt.sha256",
    "routed_m1_glue.cu",
    "routed_m1_glue.cubin",
    "LICENSE.DeepGEMM",
    "LICENSE.CUTLASS",
    "LICENSE.vLLM",
}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def publish(root: Path, receipt: dict) -> str:
    # Intentionally different whitespace from upstream: export must not reserialize.
    raw = (json.dumps(receipt, indent=1, sort_keys=False) + "\n\n").encode()
    (root / "receipt.json").write_bytes(raw)
    pin = digest(raw)
    (root / "receipt.sha256").write_text(pin + "\n")
    return pin


def seal_recipe(receipt: dict) -> None:
    """Fixture construction follows the frozen public canonical-JSON subsets."""
    if receipt["kind"] == "mirage-deepgemm-aot-launch-receipt":
        fields = {
            key: receipt[key]
            for key in ("operation", "target", "tma_descriptors", "expert_block", "workspace")
        }
        fields.update(
            kernel_config=receipt["kernel"]["config"],
            launch=receipt["kernel"]["launch"],
            arguments=receipt["kernel"]["arguments"],
        )
        destination = receipt["kernel"]
    else:
        fields = {
            key: receipt[key]
            for key in (
                "operation", "target", "upstream", "projection_bundles", "glue",
                "workspace", "expert_block", "online_contract",
            )
        }
        destination = receipt
    destination["launch_recipe_sha256"] = digest(
        json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    )


def projection_fixture(root: Path, kind="w2") -> tuple[dict, str]:
    # Reuse immutable schema metadata only, never any historical numerical result.
    template = (
        REPO / "reports/glm53-753b-deepgemm-aot-w2-m1/bundle-receipt.json"
    )
    receipt = json.loads(template.read_bytes())
    root.mkdir()
    sizes = {
        "input_bf16": 4096,
        "input_fp8": 2048,
        "input_scale_i32": 64,
        "expected_bf16": 12288,
    }
    if kind == "w13":
        receipt["operation"]["id"] = "deepgemm.fp8_e4m3.ue8m0.normal_nt.w13.m1.v1"
        receipt["operation"]["logical"] = {"m": 1, "n": 4096, "k": 6144}
        receipt["operation"]["effective"] = {"m": 4096, "n": 1, "k": 6144}
        receipt["kernel"]["symbol"] = "_Z_synthetic_w13_no_cuda_execution"
        dimensions = ((6144, 4096), (6144, 1), (4096, 12), (4, 12), (4096, 4096))
        strides = (6144, 6144, 16384, 16, 8192)
        for row, dimensions_row, stride in zip(
            receipt["tma_descriptors"], dimensions, strides, strict=True
        ):
            row["global_dimensions"] = list(dimensions_row)
            row["global_strides_bytes"] = [stride]
        receipt["expert_block"]["weight"] = {
            "role": "w13_weight", "offset": 0, "bytes": 25165824,
            "shape": [4096, 6144], "element_strides": [6144, 1], "dtype": "F8_E4M3",
        }
        receipt["expert_block"]["scale"] = {
            "role": "w13_weight_scale_inv", "offset": 25165824, "bytes": 196608,
            "shape": [4096, 12], "element_strides": [1, 4096], "dtype": "I32",
        }
        sizes = {"input_bf16": 12288, "input_fp8": 6144,
                 "input_scale_i32": 192, "expected_bf16": 8192}
        seal_recipe(receipt)
    for artifact in receipt["artifacts"]:
        role = artifact["role"]
        payload = bytes([31 + len(role)]) * sizes.get(role, 31 + len(role))
        (root / artifact["file"]).write_bytes(payload)
        artifact["bytes"] = len(payload)
        artifact["sha256"] = digest(payload)
    return receipt, publish(root, receipt)


def routed_fixture(root: Path) -> tuple[dict, str]:
    template = REPO / "reports/glm53-753b-deepgemm-aot-routed-m1/bundle-receipt.json"
    receipt = json.loads(template.read_bytes())
    root.mkdir()
    for child, name in zip(receipt["projection_bundles"], ("gate-up", "down"), strict=True):
        value, pin = projection_fixture(root / name, child["role"])
        child["directory"] = name
        child["receipt_sha256"] = pin
        child["launch_recipe_sha256"] = value["kernel"]["launch_recipe_sha256"]
    sizes = {
        "input_bf16": 12288, "route_ids_i32": 32, "route_weights_f32": 32,
        "expected_input_fp8": 6144, "expected_input_scale_i32": 192,
        "expected_gate_up_bf16": 8192, "expected_activation_fp8": 2048,
        "expected_activation_scale_i32": 64, "expected_route_outputs_bf16": 98304,
        "expected_output_bf16": 12288,
    }
    for artifact in receipt["artifacts"]:
        role = artifact["role"]
        payload = bytes([31 + len(role)]) * sizes.get(role, 31 + len(role))
        (root / artifact["file"]).write_bytes(payload)
        artifact["bytes"] = len(payload)
        artifact["sha256"] = digest(payload)
    seal_recipe(receipt)
    return receipt, publish(root, receipt)


def rebind_child(root: Path, parent: dict, role: str, child: dict) -> str:
    reference = next(row for row in parent["projection_bundles"] if row["role"] == role)
    seal_recipe(child)
    reference["receipt_sha256"] = publish(root / reference["directory"], child)
    reference["launch_recipe_sha256"] = child["kernel"]["launch_recipe_sha256"]
    seal_recipe(parent)
    return publish(root, parent)


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = Path(os.environ["MIRAGE_AOT_EXECUTION_EXPORT"]).resolve(strict=True)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="mirage-aot-export-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root / "source"
        self.output = self.root / "output"
        self.receipt, self.pin = projection_fixture(self.source)

    def run_export(self, *, kind="projection", pin=None, source=None, output=None,
                   preexec_fn=None):
        return subprocess.run(
            [
                str(self.binary),
                "--kind", kind,
                "--source", str(source or self.source),
                "--receipt-sha256", pin or self.pin,
                "--output", str(output or self.output),
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            preexec_fn=preexec_fn,
        )

    def assert_rejected(self, result, diagnostic):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(diagnostic, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob(".mirage-aot-export-*")))

    def test_projection_exports_only_execution_files_and_original_receipt_bytes(self):
        original = {p.name: p.read_bytes() for p in self.source.iterdir()}
        result = self.run_export()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual({p.name for p in self.output.iterdir()}, PROJECTION_FILES)
        for name in PROJECTION_FILES:
            self.assertEqual((self.output / name).read_bytes(), original[name])
        self.assertEqual(
            {p.name: p.read_bytes() for p in self.source.iterdir()}, original
        )
        evidence = json.loads(result.stdout)
        self.assertEqual(evidence["receipt_sha256"], self.pin)
        self.assertEqual(evidence["files_copied"], 7)
        self.assertIs(evidence["full_evidence_validated"], True)
        self.assertIs(evidence["execution_validated"], True)
        self.assertIs(evidence["full_reader_rejects_export"], True)

    def test_routed_export_validates_both_full_children_and_preserves_relative_names(self):
        source = self.root / "routed"
        _, pin = routed_fixture(source)
        original = {p.relative_to(source).as_posix(): p.read_bytes()
                    for p in source.rglob("*") if p.is_file()}
        result = self.run_export(kind="routed", source=source, pin=pin)
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = ROUTED_FILES | {f"{d}/{f}" for d in ("gate-up", "down")
                                   for f in PROJECTION_FILES}
        actual = {p.relative_to(self.output).as_posix() for p in self.output.rglob("*")
                  if p.is_file()}
        self.assertEqual(actual, expected)
        for name in expected:
            self.assertEqual((self.output / name).read_bytes(), original[name])
        self.assertEqual({p.relative_to(source).as_posix(): p.read_bytes()
                          for p in source.rglob("*") if p.is_file()}, original)
        evidence = json.loads(result.stdout)
        self.assertEqual(evidence["receipt_sha256"], pin)
        self.assertEqual(evidence["files_copied"], 21)
        self.assertIs(evidence["full_evidence_validated"], True)
        self.assertIs(evidence["execution_validated"], True)
        self.assertIs(evidence["full_reader_rejects_export"], True)

    def test_output_inside_original_evidence_tree_is_rejected_without_mutation(self):
        nested = self.source / "exported"
        before = {p.name: p.read_bytes() for p in self.source.iterdir()}
        result = self.run_export(output=nested)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("outside the source", result.stderr)
        self.assertFalse(nested.exists())
        self.assertEqual({p.name: p.read_bytes() for p in self.source.iterdir()}, before)

    def test_explicit_receipt_pin_is_mandatory_and_cannot_be_self_supplied(self):
        self.assert_rejected(self.run_export(pin="a" * 64), "explicit receipt SHA-256 pin differs")
        self.assert_rejected(self.run_export(pin="not-a-digest"), "64 lowercase")
        result = subprocess.run(
            [str(self.binary), "--kind", "projection", "--source", str(self.source),
             "--output", str(self.output)],
            capture_output=True, text=True, timeout=5, check=False,
        )
        self.assert_rejected(result, "usage:")

    def test_full_source_oracle_corruption_is_not_hidden_by_the_execution_reader(self):
        (self.source / "expected.bf16.raw").write_bytes(b"!" * 12288)
        self.assert_rejected(self.run_export(), "artifact SHA-256/size differs: expected_bf16")

    def test_old_52_byte_scale_cannot_be_exported_even_with_a_resealed_receipt(self):
        for row in self.receipt["artifacts"]:
            if row["role"] == "input_scale_i32":
                raw = b"!" * 52
                (self.source / row["file"]).write_bytes(raw)
                row.update(bytes=52, sha256=digest(raw))
        self.pin = publish(self.source, self.receipt)
        self.assert_rejected(self.run_export(), "TMA-safe projection")

    def test_witness_fifo_is_rejected_without_waiting_for_a_writer(self):
        path = self.source / "input.bf16.raw"
        path.unlink()
        os.mkfifo(path)
        self.assert_rejected(self.run_export(), "opened artifact FD is not a regular file")

    def test_root_receipt_fifo_is_rejected_without_waiting_for_a_writer(self):
        path = self.source / "receipt.json"
        path.unlink()
        os.mkfifo(path)
        self.assert_rejected(self.run_export(), "opened artifact FD is not a regular file")

    def test_artifact_directory_and_symlink_are_rejected(self):
        path = self.source / "kernel.cubin"
        original = path.read_bytes()
        path.unlink()
        path.mkdir()
        self.assert_rejected(self.run_export(), "opened artifact FD is not a regular file")
        path.rmdir()
        target = self.root / "same-cubin"
        target.write_bytes(original)
        path.symlink_to(target)
        self.assert_rejected(self.run_export(), "cannot open non-symlink")
        self.assertEqual(target.read_bytes(), original)

    def test_source_and_parent_directory_symlinks_are_rejected(self):
        link = self.root / "source-link"
        link.symlink_to(self.source, target_is_directory=True)
        self.assert_rejected(self.run_export(source=link), "cannot open non-symlink")
        parent = self.root / "parent"
        parent.mkdir()
        parent_link = self.root / "parent-link"
        parent_link.symlink_to(parent, target_is_directory=True)
        self.assert_rejected(self.run_export(output=parent_link / "output"), "cannot open non-symlink")
        self.assertEqual(list(parent.iterdir()), [])

    def test_artifact_path_traversal_is_rejected_before_legacy_reader(self):
        outside = self.root / "outside.cubin"
        outside.write_bytes((self.source / "kernel.cubin").read_bytes())
        for row in self.receipt["artifacts"]:
            if row["role"] == "kernel_cubin":
                row["file"] = "../outside.cubin"
        self.pin = publish(self.source, self.receipt)
        self.assert_rejected(self.run_export(), "artifact path traversal is forbidden")

    def test_existing_output_is_never_overwritten_even_when_empty(self):
        for kind in ("directory", "file", "symlink", "fifo"):
            with self.subTest(kind=kind):
                if kind == "directory":
                    self.output.mkdir()
                elif kind == "file":
                    self.output.write_bytes(b"caller-owned")
                elif kind == "symlink":
                    self.output.symlink_to(self.source, target_is_directory=True)
                else:
                    os.mkfifo(self.output)
                result = self.run_export()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("output already exists", result.stderr)
                self.assertEqual(result.stdout, "")
                if kind == "directory":
                    self.assertEqual(list(self.output.iterdir()), [])
                    self.output.rmdir()
                else:
                    if kind == "file":
                        self.assertEqual(self.output.read_bytes(), b"caller-owned")
                    self.output.unlink()

    def test_real_write_failure_retires_staging_and_never_publishes(self):
        def limit_output_file():
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (64, 64))

        before = {p.name: p.read_bytes() for p in self.source.iterdir()}
        result = self.run_export(preexec_fn=limit_output_file)
        self.assert_rejected(result, "cannot write export artifact: receipt.json")
        self.assertEqual({p.name: p.read_bytes() for p in self.source.iterdir()}, before)

    def test_routed_child_oracle_must_be_validated_not_just_its_receipt_pin(self):
        source = self.root / "routed"
        _, pin = routed_fixture(source)
        (source / "gate-up/expected.bf16.raw").write_bytes(b"!" * 8192)
        self.assert_rejected(self.run_export(kind="routed", source=source, pin=pin),
                             "artifact SHA-256/size differs: expected_bf16")

    def test_routed_child_type_mismatch_fails_after_all_hashes_are_resealed(self):
        source = self.root / "routed"
        parent, _ = routed_fixture(source)
        shutil.copytree(source / "down", source / "gate-up", dirs_exist_ok=True)
        child = json.loads((source / "gate-up/receipt.json").read_bytes())
        pin = rebind_child(source, parent, "w13", child)
        self.assert_rejected(self.run_export(kind="routed", source=source, pin=pin),
                             "routed child projection/receipt/launch recipe differs")

    def test_routed_child_target_mismatch_fails_after_all_hashes_are_resealed(self):
        source = self.root / "routed"
        parent, _ = routed_fixture(source)
        child = json.loads((source / "gate-up/receipt.json").read_bytes())
        child["target"]["num_sms"] = 47
        child["kernel"]["launch"]["grid"][0] = 47
        pin = rebind_child(source, parent, "w13", child)
        self.assert_rejected(self.run_export(kind="routed", source=source, pin=pin),
                             "routed child target differs")

    def test_routed_child_recipe_reference_must_match_the_actual_child(self):
        source = self.root / "routed"
        parent, _ = routed_fixture(source)
        parent["projection_bundles"][0]["launch_recipe_sha256"] = "f" * 64
        seal_recipe(parent)
        pin = publish(source, parent)
        self.assert_rejected(self.run_export(kind="routed", source=source, pin=pin),
                             "routed child projection/receipt/launch recipe differs")

    def test_stale_child_receipt_pin_cannot_be_replaced_with_its_local_sidecar(self):
        source = self.root / "routed"
        parent, _ = routed_fixture(source)
        parent["projection_bundles"][0]["receipt_sha256"] = "b" * 64
        seal_recipe(parent)
        pin = publish(source, parent)
        self.assert_rejected(self.run_export(kind="routed", source=source, pin=pin),
                             "explicit receipt SHA-256 pin differs")

    def test_routed_child_fifo_is_rejected_before_the_legacy_child_reader(self):
        source = self.root / "routed"
        _, pin = routed_fixture(source)
        path = source / "gate-up/input.bf16.raw"
        path.unlink()
        os.mkfifo(path)
        self.assert_rejected(self.run_export(kind="routed", source=source, pin=pin),
                             "opened artifact FD is not a regular file")

    def test_routed_child_directory_symlink_is_rejected(self):
        source = self.root / "routed"
        _, pin = routed_fixture(source)
        original = source / "gate-up"
        external = self.root / "original-gate-up"
        original.rename(external)
        original.symlink_to(external, target_is_directory=True)
        self.assert_rejected(self.run_export(kind="routed", source=source, pin=pin),
                             "cannot open non-symlink")

    def test_routed_child_directory_cannot_traverse_outside_the_tree(self):
        source = self.root / "routed"
        parent, _ = routed_fixture(source)
        parent["projection_bundles"][0]["directory"] = "../source"
        seal_recipe(parent)
        pin = publish(source, parent)
        self.assert_rejected(self.run_export(kind="routed", source=source, pin=pin),
                             "routed child path traversal is forbidden")

    def test_no_newline_digest_sidecar_is_preserved_exactly(self):
        (self.source / "receipt.sha256").write_bytes(self.pin.encode())
        result = self.run_export()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.output / "receipt.sha256").read_bytes(), self.pin.encode())

    def test_help_requires_no_source_or_output_and_performs_no_publication(self):
        result = subprocess.run([str(self.binary), "--help"], capture_output=True,
                                text=True, check=False, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--receipt-sha256", result.stdout)
        self.assertIn("projection|routed", result.stdout)
        self.assertEqual(result.stderr, "")
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
