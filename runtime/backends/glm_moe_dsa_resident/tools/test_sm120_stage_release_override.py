"""Filesystem-only admission tests; no CUDA compiler, driver, or GPU calls."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import sm120_stage_release_override as override

HEADER = Path("deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh")
PINNED_INCLUDE = Path(os.environ.get(
    "MIRAGE_TEST_DEEPGEMM_INCLUDE_ROOT",
    "/tmp/mirage-aot-upstream.cjUmmh/deepgemm/deep_gemm/include",
)).resolve()


class StageReleaseOverrideTest(unittest.TestCase):
    def pinned_include(self):
        if not (PINNED_INCLUDE / HEADER).is_file():
            self.skipTest("set MIRAGE_TEST_DEEPGEMM_INCLUDE_ROOT to the pinned headers")
        return PINNED_INCLUDE

    def copied_admitter(self, root):
        """An isolated deployment filesystem, never edits repository resources."""
        tools = root / "runtime/backends/glm_moe_dsa_resident/tools"
        tools.mkdir(parents=True)
        source = tools / "sm120_stage_release_override.py"
        source.write_bytes(Path(override.__file__).read_bytes())
        patch = tools.parent / "patches/sm120-math-stage-release.patch"
        patch.parent.mkdir()
        patch.write_bytes((Path(override.__file__).parent.parent / "patches" / patch.name).read_bytes())
        license_path = root / "third_party/native-kernels/LICENSE.deepgemm.txt"
        license_path.parent.mkdir(parents=True)
        repository = Path(__file__).resolve().parents[4]
        license_path.write_bytes((repository / "third_party/native-kernels" / license_path.name).read_bytes())
        spec = importlib.util.spec_from_file_location("isolated_stage_override", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, source, patch, license_path

    def test_prepare_rejects_untrusted_small_header_without_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            include = root / "base"
            header = include / HEADER
            header.parent.mkdir(parents=True)
            header.write_bytes(b"not the pinned DeepGEMM header\n")
            output = root / "overlay"
            with self.assertRaises(ValueError):
                override.prepare(include, output)
            self.assertFalse(output.exists())

    def test_pinned_header_round_trip_preserves_original_and_authenticates_override(self):
        include = self.pinned_include()
        original = (include / HEADER).read_bytes()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary).resolve() / "overlay"
            prepared = override.prepare(include, output)
            self.assertEqual(prepared, override.validate(include, output))
            self.assertEqual(prepared, override.expected_provenance())
            self.assertEqual(json.loads((output / "receipt.json").read_bytes()), prepared)
            self.assertEqual(prepared["upstream_revision"],
                             "8b1392b978f5a03c828dd1711090d7fb50958b8a")
            self.assertEqual(prepared["original_header"]["sha256"],
                             "21b18f54b16fdc4903638471ffc7c6185b52d94de3006e984d70749a979d4aef")
            patched = (output / "include" / HEADER).read_bytes()
            self.assertEqual(hashlib.sha256(patched).hexdigest(),
                             "e54e82782793b5bb2431616fcc504c445de9e339739c68105120de120168e022")
            self.assertEqual(len(patched), 84452)
            self.assertEqual((include / HEADER).read_bytes(), original)
            self.assertNotIn(str(include), json.dumps(prepared))
            self.assertFalse(prepared["compiler_command_observed"])
            self.assertFalse(prepared["base_inventory_verified"])
            self.assertFalse(prepared["numerical_acceptance"])

    def test_prepare_rejects_symlinks_in_any_input_path_component(self):
        include = self.pinned_include()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            linked_root = root / "linked-base"
            linked_root.symlink_to(include, target_is_directory=True)
            linked_component = root / "component-base"
            linked_component.mkdir()
            (linked_component / "deep_gemm").symlink_to(include / "deep_gemm", target_is_directory=True)
            linked_file = root / "file-base"
            (linked_file / HEADER).parent.mkdir(parents=True)
            (linked_file / HEADER).symlink_to(include / HEADER)
            for position, candidate in enumerate((linked_root, linked_component, linked_file)):
                with self.subTest(position=position), self.assertRaises(ValueError):
                    override.prepare(candidate, root / ("out-" + str(position)))

    def test_fifo_input_is_rejected_without_blocking(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            include = root / "base"
            (include / HEADER).parent.mkdir(parents=True)
            os.mkfifo(include / HEADER)
            child = subprocess.run(
                [sys.executable, "-B", "-c",
                 ("import sys; from pathlib import Path; import sm120_stage_release_override as m; "
                  "m.prepare(Path(sys.argv[1]), Path(sys.argv[2]))"), str(include), str(root / "out")],
                env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent),
                     "PYTHONDONTWRITEBYTECODE": "1"},
                capture_output=True, timeout=2, check=False,
            )
            self.assertNotEqual(child.returncode, 0)
            self.assertIn(b"regular", child.stderr)
            self.assertFalse((root / "out").exists())

    def test_output_symlink_ancestor_is_rejected_before_any_write(self):
        include = self.pinned_include()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            destination = root / "real-parent"
            destination.mkdir()
            alias = root / "linked-parent"
            alias.symlink_to(destination, target_is_directory=True)
            with self.assertRaises(ValueError):
                override.prepare(include, alias / "overlay")
            self.assertEqual(list(destination.iterdir()), [])

    def test_prepare_never_overwrites_existing_output_including_dangling_symlink(self):
        include = self.pinned_include()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            directory = root / "directory"
            directory.mkdir()
            (directory / "owned").write_bytes(b"preserve")
            regular = root / "regular"
            regular.write_bytes(b"preserve")
            dangling = root / "dangling"
            dangling.symlink_to(root / "absent")
            for output in (directory, regular, dangling):
                with self.subTest(output=output.name), self.assertRaises(ValueError):
                    override.prepare(include, output)
            self.assertEqual((directory / "owned").read_bytes(), b"preserve")
            self.assertEqual(regular.read_bytes(), b"preserve")
            self.assertTrue(dangling.is_symlink())

    def test_validate_rejects_extra_files_and_even_empty_extra_directories(self):
        include = self.pinned_include()
        for extra_directory in (False, True):
            with self.subTest(directory=extra_directory), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary).resolve() / "overlay"
                override.prepare(include, output)
                output.chmod(0o755)
                extra = output / "unexpected"
                if extra_directory:
                    extra.mkdir(mode=0o555)
                else:
                    extra.write_bytes(b"unexpected header search input")
                    extra.chmod(0o444)
                output.chmod(0o555)
                with self.assertRaises(ValueError):
                    override.validate(include, output)

    def test_validate_rejects_writable_override_files_and_directories(self):
        include = self.pinned_include()
        for relative in (Path(), Path("include"), Path("include") / HEADER, Path("receipt.json")):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary).resolve() / "overlay"
                override.prepare(include, output)
                target = output / relative
                target.chmod(0o755 if target.is_dir() else 0o644)
                with self.assertRaises(ValueError):
                    override.validate(include, output)

    def test_cli_prepares_once_and_refuses_existing_output(self):
        include = self.pinned_include()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary).resolve() / "overlay"
            command = [sys.executable, "-B", str(Path(override.__file__).absolute()),
                       "--include-root", str(include), "--output", str(output)]
            child = subprocess.run(command, capture_output=True, timeout=5, check=False)
            self.assertEqual(child.returncode, 0, child.stderr)
            self.assertTrue((output / "receipt.json").is_file())
            self.assertEqual(json.loads(child.stdout), override.validate(include, output))
            repeated = subprocess.run(command, capture_output=True, timeout=5, check=False)
            self.assertEqual(repeated.returncode, 1)
            self.assertEqual(repeated.stdout, b"")
            self.assertIn(b"already exists", repeated.stderr)

    def test_expected_provenance_is_offline_and_authenticates_patch_and_license(self):
        for changed_asset in (None, "patch", "license"):
            with self.subTest(asset=changed_asset), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                module, source, patch, license_path = self.copied_admitter(root)
                if changed_asset:
                    (patch if changed_asset == "patch" else license_path).write_bytes(b"different bytes\n")
                    with self.assertRaises(ValueError):
                        module.expected_provenance()
                else:
                    result = module.expected_provenance()
                    self.assertEqual(result["admitter_source_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
                    self.assertEqual(result["patch"]["sha256"],
                                     "04f56f43b7baa34ef9c0f02343952ca2ef4bb7579ed10635bc83fe38abecd1c5")
                    self.assertNotIn(str(root), json.dumps(result))
                    self.assertFalse((root / "include").exists())

    def test_validate_rejects_changed_artifacts_missing_files_and_metadata(self):
        include = self.pinned_include()
        roles = ("modified_header", "patch", "license")
        mutations = [("changed", role) for role in roles]
        mutations += [("missing", role) for role in (*roles, "receipt")]
        mutations += [("metadata", "receipt"), ("forged_checksum", "modified_header")]
        for mutation, role in mutations:
            with self.subTest(mutation=mutation, role=role), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary).resolve() / "overlay"
                provenance = override.prepare(include, output)
                target = output / ("receipt.json" if role == "receipt" else provenance[role]["path"])
                if mutation == "missing":
                    target.parent.chmod(0o755)
                    target.unlink()
                    target.parent.chmod(0o555)
                else:
                    target.chmod(0o644)
                    if mutation == "metadata":
                        provenance["compiler_command_observed"] = True
                        target.write_text(json.dumps(provenance, sort_keys=True, separators=(",", ":")) + "\n")
                    else:
                        target.write_bytes(target.read_bytes() + b"changed\n")
                    target.chmod(0o444)
                    if mutation == "forged_checksum":
                        provenance[role]["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
                        provenance[role]["bytes"] = target.stat().st_size
                        receipt = output / "receipt.json"
                        receipt.chmod(0o644)
                        receipt.write_text(json.dumps(provenance, sort_keys=True, separators=(",", ":")) + "\n")
                        receipt.chmod(0o444)
                with self.assertRaises(ValueError):
                    override.validate(include, output)

    def test_validate_rejects_same_content_symlink_and_fifo_entries(self):
        include = self.pinned_include()
        for object_type in ("symlink", "fifo", "directory"):
            with self.subTest(object_type=object_type), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                output = root / "overlay"
                override.prepare(include, output)
                target = output / "include" / HEADER
                identical = root / "identical.cuh"
                identical.write_bytes(target.read_bytes())
                target.parent.chmod(0o755)
                target.unlink()
                if object_type == "symlink":
                    target.symlink_to(identical)
                elif object_type == "fifo":
                    os.mkfifo(target, 0o444)
                else:
                    target.mkdir(mode=0o555)
                target.parent.chmod(0o555)
                with self.assertRaises(ValueError):
                    override.validate(include, output)

    def test_validate_rejects_changed_base_and_changed_admitter(self):
        include = self.pinned_include()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            base = root / "base"
            header = base / HEADER
            header.parent.mkdir(parents=True)
            header.write_bytes((include / HEADER).read_bytes())
            output = root / "overlay"
            override.prepare(base, output)
            header.write_bytes(b"base changed after preparation\n")
            with self.assertRaises(ValueError):
                override.validate(base, output)
            module, source, _, _ = self.copied_admitter(root / "other-admitter")
            source.write_bytes(source.read_bytes() + b"\n# different admission source\n")
            with self.assertRaises(ValueError):
                module.validate(include, output)

    def test_write_failure_never_publishes_a_partial_output(self):
        include = self.pinned_include()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary).resolve() / "overlay"
            with (
                mock.patch("os.write", side_effect=OSError("simulated interrupted write")),
                self.assertRaises((OSError, ValueError)),
            ):
                override.prepare(include, output)
            self.assertFalse(output.exists())

    def test_final_validation_failure_never_publishes_output(self):
        include = self.pinned_include()
        write = os.write

        def corrupt_generated_header(descriptor, data):
            payload = bytes(data)
            if payload.startswith(b"#pragma once"):
                payload = b"!" + payload[1:]
            return write(descriptor, payload)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary).resolve() / "overlay"
            with (
                mock.patch("os.write", side_effect=corrupt_generated_header),
                self.assertRaisesRegex(ValueError, "artifact differs"),
            ):
                override.prepare(include, output)
            self.assertFalse(output.exists())

    def test_publisher_retracts_output_when_parent_fsync_fails(self):
        include = self.pinned_include()
        fsync = os.fsync
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            identity = root.stat()
            output = root / "overlay"

            def fail_commit(descriptor):
                metadata = os.fstat(descriptor)
                if (metadata.st_dev, metadata.st_ino) == (identity.st_dev, identity.st_ino):
                    raise OSError("simulated parent fsync failure")
                return fsync(descriptor)

            with (
                mock.patch("os.fsync", side_effect=fail_commit),
                self.assertRaises((OSError, ValueError)),
            ):
                override.prepare(include, output)
            self.assertFalse(output.exists())

    def test_expected_provenance_rejects_same_content_resource_symlinks(self):
        for role in ("admitter", "patch", "license"):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                module, source, patch, license_path = self.copied_admitter(root)
                target = {"admitter": source, "patch": patch, "license": license_path}[role]
                identical = root / "identical-resource"
                identical.write_bytes(target.read_bytes())
                target.unlink()
                target.symlink_to(identical)
                with self.assertRaises(ValueError):
                    module.expected_provenance()


if __name__ == "__main__":
    unittest.main()
