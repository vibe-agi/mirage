from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from test_activation import _manifest, _write_package
from test_model_package import _build_package, _sha, _write_activation, _write_json

from mirage.activation import load_activation_manifest, validate_activation_inputs
from mirage.activation_io import (
    check_io_activation,
    derive_io_activation,
    io_admission_errors,
    required_queue_depth,
    write_new_activation,
)
from mirage.cli import main
from mirage.errors import MirageError
from mirage.model_activation import (
    load_model_activation_manifest,
    validate_model_activation,
)
from mirage.model_binding import bind_model_package

PREAD = {
    "mode": "direct-pread",
    "queue_depth": 2,
    "register_files": False,
    "register_buffers": "disabled",
}


def _model_activation(workspace: Path, *, io_policy: dict[str, object]) -> Path:
    root = workspace / "package"
    _build_package(root)
    model_sha = _sha((root / "model.index.json").read_bytes())
    binding = workspace / "binding.json"
    bind_model_package(root, binding, expected_model_index_sha256=model_sha)
    return _write_activation(
        workspace, root, binding, model_sha, updates={"io": io_policy}
    )


def _cli(*argv: str) -> tuple[int, dict]:
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        code = main(list(argv))
    return code, json.loads(output.getvalue())


class ActivationIoTest(unittest.TestCase):
    def test_short_queue_io_uring_sibling_is_rejected_for_the_native_reason(
        self,
    ) -> None:
        # The rejected V4.1 sibling kept 4096 slots but set queue_depth 64.
        short = {
            **PREAD,
            "mode": "io-uring-direct",
            "register_files": True,
            "queue_depth": 1,
        }
        with tempfile.TemporaryDirectory() as raw:
            path = _model_activation(Path(raw), io_policy=short)
            report = check_io_activation(path)
            self.assertFalse(report["admitted"])
            self.assertEqual(report["required_queue_depth"], 2)
            self.assertEqual(len(report["errors"]), 1)
            self.assertIn("cannot cover one Arena demand wave", report["errors"][0])
            with self.assertRaisesRegex(MirageError, "cannot cover one demand wave"):
                validate_model_activation(load_model_activation_manifest(path))
            code, printed = _cli(
                "derive-activation-io", "--manifest", str(path), "--check"
            )
        self.assertEqual(code, 1)
        self.assertEqual(printed["errors"], report["errors"])

    def test_rules_cover_modes_fixed_files_buffers_and_capacity(self) -> None:
        value = {
            "runtime_abi": "mirage-package-runtime-v1",
            "arena": {"slots": 70000, "demand_slots": 2},
            "io": {**PREAD, "queue_depth": 32768, "prewarm_blocks": 0},
        }
        self.assertEqual(required_queue_depth(value), 65536)
        self.assertEqual(len(io_admission_errors(value)), 1)
        value["arena"]["slots"] = 32768
        self.assertEqual(io_admission_errors(value), [])
        # The streaming ring holds outstanding reads too.
        value["arena"].update(slots=32000, stream_slots=768)
        self.assertEqual(required_queue_depth(value), 32768)
        self.assertEqual(io_admission_errors(value), [])
        value["arena"]["stream_slots"] = 769
        errors = io_admission_errors(value)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("stream_slots=769", errors[0])
        value["arena"].update(slots=32768, stream_slots=0)
        value["io"].update(
            mode="io-uring-direct", register_buffers="pinned", queue_depth=0
        )
        errors = io_admission_errors(value)
        self.assertEqual(len(errors), 3, errors)
        self.assertTrue(any("fixed-file registration" in error for error in errors))
        self.assertTrue(any("register_buffers" in error for error in errors))
        self.assertTrue(any("queue_depth must be" in error for error in errors))
        value["io"].update(
            mode="posix-aio", register_files=True, register_buffers="disabled"
        )
        value["io"]["queue_depth"] = 32768
        self.assertEqual(len(io_admission_errors(value)), 1)
        model = {
            "runtime_abi": "mirage-model-runtime-v1",
            "limits": {"sessions": 2},
            "expert_pools": [
                {"pool_id": "p", "slots": 4, "demand_slots": 1, "prewarm_blocks": 5}
            ],
            "io": {**PREAD, "queue_depth": 4},
        }
        errors = io_admission_errors(model)
        self.assertEqual(len(errors), 2, errors)
        with self.assertRaisesRegex(MirageError, "unsupported Activation Runtime ABI"):
            io_admission_errors({"runtime_abi": "other", "io": dict(PREAD)})

    def test_derives_model_activation_next_to_input_without_editing_it(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            source = _model_activation(workspace, io_policy=dict(PREAD))
            before = source.read_bytes()
            result = derive_io_activation(source, io_mode="io-uring-direct")
            self.assertEqual(
                result["io_after"],
                {
                    "mode": "io-uring-direct",
                    "queue_depth": 2,
                    "register_files": True,
                    "register_buffers": "disabled",
                },
            )
            self.assertEqual(result["io_before"], PREAD)
            self.assertTrue(result["inputs_validated"])
            self.assertEqual(
                result["input_activation_sha256"], hashlib.sha256(before).hexdigest()
            )
            self.assertEqual(
                result["activation_sha256"],
                hashlib.sha256(result["payload"]).hexdigest(),
            )
            output = workspace / "activation-uring.json"
            write_new_activation(
                output, result["payload"], base=Path(result["activation_base"])
            )
            self.assertEqual(output.read_bytes(), result["payload"])
            self.assertEqual(source.read_bytes(), before)
            checked = validate_model_activation(load_model_activation_manifest(output))
            self.assertEqual(checked.required_queue_depth, 2)
            with self.assertRaises(FileExistsError):
                write_new_activation(output, result["payload"], base=workspace)
            elsewhere = workspace / "other"
            elsewhere.mkdir()
            with self.assertRaisesRegex(MirageError, "next to its input"):
                write_new_activation(
                    elsewhere / "a.json", result["payload"], base=workspace
                )
            self.assertFalse((elsewhere / "a.json").exists())
            for kwargs, message in (
                ({"queue_depth": 1}, "cannot cover one Arena demand wave"),
                ({"queue_depth": 40000}, "queue_depth must be"),
                ({"register_buffers": "pinned"}, "register_buffers must be"),
            ):
                with (
                    self.subTest(**kwargs),
                    self.assertRaisesRegex(MirageError, message),
                ):
                    derive_io_activation(source, io_mode="io-uring-direct", **kwargs)
            with self.assertRaisesRegex(MirageError, "io_mode must be"):
                derive_io_activation(source, io_mode="posix-aio")

    def test_derives_package_activation_both_ways_and_keeps_prewarm(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            first = _write_package(root, "first", "node-a", 1)
            second = _write_package(root, "second", "node-b", 2)
            source = _manifest(
                root,
                [(*first, "node-a"), (*second, "node-b")],
                io={**PREAD, "prewarm_blocks": 1},
            )
            validate_activation_inputs(load_activation_manifest(source))
            result = derive_io_activation(source, io_mode="io-uring-direct")
            self.assertEqual(result["io_after"]["prewarm_blocks"], 1)
            self.assertTrue(result["io_after"]["register_files"])
            uring = root / "activation-uring.json"
            write_new_activation(uring, result["payload"], base=root)
            admitted = validate_activation_inputs(load_activation_manifest(uring))
            self.assertEqual(admitted.expert_count, 2)
            back = derive_io_activation(uring, io_mode="direct-pread")
            self.assertEqual(back["io_after"], {**PREAD, "prewarm_blocks": 1})
            code, printed = _cli(
                "derive-activation-io",
                "--manifest",
                str(source),
                "--output",
                str(root / "activation-cli.json"),
            )
            self.assertEqual(code, 0)
            self.assertEqual(printed["activation_sha256"], result["activation_sha256"])
            self.assertEqual(
                hashlib.sha256((root / "activation-cli.json").read_bytes()).hexdigest(),
                result["activation_sha256"],
            )
            self.assertNotIn("payload", printed)
            code, printed = _cli(
                "derive-activation-io", "--manifest", str(uring), "--check"
            )
            self.assertEqual(code, 0)
            self.assertTrue(printed["admitted"])

    def test_manifest_only_derivation_skips_package_reads(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            value = {
                "schema_version": 1,
                "runtime_abi": "mirage-package-runtime-v1",
                "arena": {"slots": 4096, "demand_slots": 1},
                "io": {**PREAD, "queue_depth": 4096, "prewarm_blocks": 0},
                "packages": [],
            }
            source = workspace / "activation.json"
            _write_json(source, value)
            with self.assertRaises(MirageError):
                derive_io_activation(source, io_mode="io-uring-direct")
            result = derive_io_activation(
                source, io_mode="io-uring-direct", validate_inputs=False
            )
            self.assertEqual(result["io_after"]["queue_depth"], 4096)
            self.assertFalse(result["inputs_validated"])


if __name__ == "__main__":
    unittest.main()
