"""CPU admission/provenance checks without importing the GPU reference engine."""

from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import itertools
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REFERENCE = (
    Path(__file__).resolve().parents[1]
    / "runtime/experiments/deepseek_v41/official_reference"
)
SPEC = importlib.util.spec_from_file_location(
    "v41_reference_source_test", REFERENCE / "official_source.py"
)
source = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(source)

SEPTEMBER = "dba1be0a40aa45a94ad051997016db3960a90277"
OCTOBER = "1bae0e1088993b9b82de08f59de5be5a34e42170"
MODULE_NAMES = ("model", "kernel", "engram", "image_processor", "vision")
MISSING = object()


@contextlib.contextmanager
def preserve_imports():
    saved = {name: sys.modules.get(name, MISSING) for name in MODULE_NAMES}
    try:
        yield
    finally:
        for name, module in saved.items():
            if module is MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class SourceSelectionTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(preserve_imports())
        self.directory = stack.enter_context(tempfile.TemporaryDirectory())
        self.root = Path(self.directory)
        self.inference = self.root / "inference"
        self.inference.mkdir()
        self.import_marker = self.root / "imported"
        self.model_path = self.inference / "model.py"
        self.model_path.write_text(
            "from pathlib import Path\nimport kernel, engram\n"
            f"Path({str(self.import_marker)!r}).write_text('imported')\n"
            "VALUE = 'model fixture'\n"
        )
        (self.inference / "kernel.py").write_text("VALUE = 'official kernel fixture'\n")
        (self.inference / "engram.py").write_text("VALUE = 'engram fixture'\n")
        (self.inference / "config.json").write_text('{"fixture": true}\n')
        self.payloads = {
            path.name: path.read_bytes() for path in self.inference.iterdir()
        }
        self.override = self.root / "cpu_kernel.py"
        self.override.write_text("VALUE = 'CPU override'\n")

    def fixture_spec(self, revision):
        return source._SOURCE_SPECS[revision]._replace(
            model_sha256=hashlib.sha256(self.payloads["model.py"]).hexdigest(),
            kernel_sha256=hashlib.sha256(self.payloads["kernel.py"]).hexdigest(),
            engram_sha256=hashlib.sha256(self.payloads["engram.py"]).hexdigest(),
            config_sha256=hashlib.sha256(self.payloads["config.json"]).hexdigest(),
        )

    def fixture_pins(self, revision):
        return mock.patch.object(
            source, "_SOURCE_SPECS",
            {**source._SOURCE_SPECS, revision: self.fixture_spec(revision)},
        )

    def test_registry_admits_only_exact_official_pins_and_preserves_legacy_aliases(self):
        self.assertEqual(source.SOURCE_REVISIONS, (SEPTEMBER, OCTOBER))
        expected = (
            (
                SEPTEMBER,
                "deepseek-ai/DeepSeek-V4.1-Flash",
                "4e9ae23620edc8028ccc5d5fef552ab7fdc7dcd6f79608754fe9f67644056f65",
            ),
            (
                OCTOBER,
                "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d",
            ),
        )
        self.assertEqual(set(source._SOURCE_SPECS), {SEPTEMBER, OCTOBER})
        for revision, model_id, model_sha in expected:
            record = source._SOURCE_SPECS[revision]
            self.assertEqual(
                (record.model_id, record.revision, record.model_sha256),
                (model_id, revision, model_sha),
            )
            self.assertEqual(
                record.kernel_sha256,
                "1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455",
            )
            self.assertEqual(
                record.engram_sha256,
                "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
            )
            self.assertEqual(
                record.config_sha256,
                "2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809",
            )
            with self.assertRaises(AttributeError):
                record.revision = "arbitrary"
        legacy = source._SOURCE_SPECS[SEPTEMBER]
        self.assertEqual(source.REVISION, SEPTEMBER)
        self.assertEqual(source.OFFICIAL_MODEL_SHA, legacy.model_sha256)
        self.assertEqual(source.OFFICIAL_KERNEL_SHA, legacy.kernel_sha256)
        self.assertEqual(source.OFFICIAL_ENGRAM_SHA, legacy.engram_sha256)
        self.assertEqual(source.INFERENCE_CONFIG_SHA, legacy.config_sha256)

    def test_each_supported_selection_imports_verified_fixture_and_reports_identity(self):
        for revision, model_id in (
            (SEPTEMBER, "deepseek-ai/DeepSeek-V4.1-Flash"),
            (OCTOBER, "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
        ):
            with self.subTest(revision=revision), self.fixture_pins(revision):
                official, kernel, provenance = source.load_official(
                    self.root, source_revision=revision
                )
                self.assertEqual(official.VALUE, "model fixture")
                self.assertEqual(kernel.VALUE, "official kernel fixture")
                self.assertTrue(self.import_marker.exists())
                self.assertEqual(provenance["model_id"], model_id)
                self.assertEqual(provenance["revision"], revision)
                self.assertIs(provenance["source_verified"], True)
                self.assertIsNone(provenance["kernel_override"])
                for filename, field in (
                    ("model.py", "model_py_sha256"),
                    ("kernel.py", "kernel_py_sha256"),
                    ("engram.py", "engram_py_sha256"),
                    ("config.json", "inference_config_sha256"),
                ):
                    self.assertEqual(
                        provenance[field],
                        hashlib.sha256(self.payloads[filename]).hexdigest(),
                    )

    def test_default_selection_stays_september(self):
        with self.fixture_pins(SEPTEMBER):
            _, _, provenance = source.load_official(self.root)
        self.assertEqual(provenance["revision"], SEPTEMBER)
        self.assertEqual(provenance["model_id"], "deepseek-ai/DeepSeek-V4.1-Flash")
        self.assertIs(provenance["source_verified"], True)

    def test_unknown_revision_rejected_before_reading_or_mutating_imports(self):
        before = {name: sys.modules.get(name, MISSING) for name in MODULE_NAMES}
        with self.assertRaisesRegex(ValueError, "unsupported source revision"):
            source.load_official(
                self.root / "does-not-exist", source_revision="untrusted"
            )
        self.assertEqual(
            before, {name: sys.modules.get(name, MISSING) for name in MODULE_NAMES}
        )

    def test_corruption_of_every_required_file_is_rejected_before_import(self):
        cases = itertools.product(
            (SEPTEMBER, OCTOBER), self.payloads, (None, self.override)
        )
        for revision, filename, override in cases:
            if filename == "kernel.py" and override is not None:
                continue  # The unused official kernel's hash is observed only.
            with contextlib.ExitStack() as stack:
                stack.enter_context(
                    self.subTest(revision=revision, filename=filename, override=override)
                )
                stack.enter_context(self.fixture_pins(revision))
                stack.enter_context(preserve_imports())
                sentinels = {name: types.ModuleType(name) for name in MODULE_NAMES}
                sys.modules.update(sentinels)
                path = self.inference / filename
                path.write_bytes(self.payloads[filename] + b"\nCHANGED = True\n")
                try:
                    with self.assertRaisesRegex(
                        ValueError, re.escape(filename) + " differs"
                    ):
                        source.load_official(
                            self.root,
                            source_revision=revision,
                            kernel_override=override,
                        )
                    self.assertFalse(self.import_marker.exists())
                    for name, sentinel in sentinels.items():
                        self.assertIs(sys.modules[name], sentinel)
                finally:
                    path.write_bytes(self.payloads[filename])

    def test_october_cannot_disable_verification_even_with_kernel_override(self):
        for override in (None, self.override):
            with self.subTest(override=override):
                with self.assertRaisesRegex(ValueError, "verification.*required"):
                    source.load_official(
                        self.root / "does-not-exist",
                        source_revision=OCTOBER,
                        verify=False,
                        kernel_override=override,
                    )
        self.assertFalse(self.import_marker.exists())

    def test_unverified_september_fixture_is_labeled_unverified_with_observed_config(self):
        _, _, provenance = source.load_official(self.root, verify=False)
        self.assertEqual(provenance["revision"], SEPTEMBER)
        self.assertIs(provenance["source_verified"], False)
        self.assertEqual(
            provenance["inference_config_sha256"],
            hashlib.sha256(self.payloads["config.json"]).hexdigest(),
        )

    def test_kernel_override_remains_explicit_and_never_claims_all_official_source_execution(self):
        for revision in (SEPTEMBER, OCTOBER):
            with self.subTest(revision=revision), self.fixture_pins(revision):
                # The unused official kernel is recorded, but its pin is not required.
                (self.inference / "kernel.py").write_text(
                    "UNUSED = 'different kernel'\n"
                )
                _, kernel, provenance = source.load_official(
                    self.root, source_revision=revision, kernel_override=self.override
                )
                self.assertEqual(kernel.VALUE, "CPU override")
                self.assertEqual(provenance["kernel_override"], str(self.override))
                self.assertIs(provenance["source_verified"], False)
                self.assertEqual(
                    provenance["kernel_py_sha256"],
                    hashlib.sha256(
                        (self.inference / "kernel.py").read_bytes()
                    ).hexdigest(),
                )

    def test_fixture_cleanup_restores_preexisting_module_names(self):
        sentinels = {name: types.ModuleType(name) for name in MODULE_NAMES}
        sys.modules.update(sentinels)
        with preserve_imports(), self.fixture_pins(SEPTEMBER):
            source.load_official(self.root)
            self.assertIsNot(sys.modules["model"], sentinels["model"])
        for name, sentinel in sentinels.items():
            self.assertIs(sys.modules[name], sentinel)

    def test_synthetic_bootstrap_is_legacy_only_and_records_unverified_execution(self):
        tree = ast.parse((REFERENCE / "test_reference.py").read_text())
        bootstrap = next(
            ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id == "SYNTHETIC_REFERENCE_BOOTSTRAP"
                for target in node.targets
            )
        )
        observed = []

        def run_fixture_main(path, run_name):
            self.assertEqual(Path(path), REFERENCE / "reference.py")
            self.assertEqual(run_name, "__main__")
            self.assertEqual(sys.argv[1:], [str(self.root), "output"])
            _, kernel, provenance = source.load_official(
                self.root, kernel_override=self.override
            )
            observed.append((kernel.VALUE, provenance))
            forbidden = (
                {"root": self.root, "kernel_override": self.override,
                 "source_revision": OCTOBER},
                {"root": self.root, "kernel_override": None},
                {"root": self.root, "kernel_override": self.root / "other.py"},
                {"root": self.root / "other", "kernel_override": self.override},
            )
            for kwargs in forbidden:
                with self.assertRaisesRegex(ValueError, "synthetic reference fixture"):
                    source.load_official(**kwargs)

        fake_runpy = types.ModuleType("runpy")
        fake_runpy.run_path = run_fixture_main
        argv = [
            "-c", str(REFERENCE), str(self.override), str(self.root), "output"
        ]
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(
                sys.modules, {"official_source": source, "runpy": fake_runpy}
            ))
            stack.enter_context(mock.patch.object(sys, "argv", argv))
            stack.enter_context(mock.patch.object(sys, "path", sys.path.copy()))
            stack.enter_context(mock.patch.object(
                source, "load_official", source.load_official
            ))
            exec(bootstrap, {})
        self.assertEqual(observed[0][0], "CPU override")
        self.assertEqual(observed[0][1]["revision"], SEPTEMBER)
        self.assertIs(observed[0][1]["source_verified"], False)
        self.assertEqual(observed[0][1]["kernel_override"], str(self.override))


class CliSelectionTests(unittest.TestCase):
    def harness(self, filename):
        """Execute actual parser/loader AST, leaving the heavy GPU engine unloaded."""
        tree = ast.parse((REFERENCE / filename).read_text())
        main = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        parser_body = []
        for node in main.body:
            parser_body.append(copy.deepcopy(node))
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "args"
                for target in node.targets
            ):
                break
        parse_function = copy.deepcopy(main)
        parse_function.name = "parse_cli"
        parse_function.body = parser_body + [
            ast.Return(value=ast.Name(id="args", ctx=ast.Load()))
        ]
        function_name = "run" if filename == "reference.py" else "main"
        function = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == function_name
        )
        loader_assignment = next(
            node for node in ast.walk(function)
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "load_official"
        )
        forward_function = ast.FunctionDef(
            name="forward",
            args=ast.arguments(
                posonlyargs=[], args=[ast.arg(arg="args")],
                kwonlyargs=[], kw_defaults=[], defaults=[],
            ),
            body=[copy.deepcopy(loader_assignment)],
            decorator_list=[],
        )
        imports = []
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "official_source":
                aliases = [
                    copy.deepcopy(alias) for alias in node.names
                    if alias.name in ("REVISION", "SOURCE_REVISIONS")
                ]
                if aliases:
                    imports.append(
                        ast.ImportFrom(module=node.module, names=aliases, level=0)
                    )
        calls = []

        def fake_loader(root, **kwargs):
            calls.append((root, kwargs))
            return None, None, None
        env = {
            "argparse": argparse, "Path": Path, "__doc__": "test CLI",
            "load_official": fake_loader,
        }
        module = ast.fix_missing_locations(ast.Module(
            body=imports + [parse_function, forward_function], type_ignores=[]
        ))
        with mock.patch.dict(sys.modules, {"official_source": source}):
            exec(compile(module, str(REFERENCE / filename), "exec"), env)
        return env, calls

    def test_both_cli_parsers_choose_and_forward_the_selected_revision(self):
        for filename in ("reference.py", "probe_row_invariance.py"):
            env, calls = self.harness(filename)
            for revision in (SEPTEMBER, OCTOBER):
                argv = [filename, "model-root", "output", "--source-revision", revision]
                with self.subTest(filename=filename, revision=revision), mock.patch.object(sys, "argv", argv):
                    args = env["parse_cli"]()
                    self.assertEqual(args.source_revision, revision)
                    env["forward"](args)
                    self.assertEqual(calls[-1], (
                        Path("model-root"),
                        {"kernel_override": None, "source_revision": revision},
                    ))

    def test_both_clis_default_to_september_and_reject_unknown_revision(self):
        for filename in ("reference.py", "probe_row_invariance.py"):
            env, calls = self.harness(filename)
            argv = [filename, "model-root", "output"]
            with self.subTest(filename=filename), mock.patch.object(sys, "argv", argv):
                args = env["parse_cli"]()
                self.assertEqual(args.source_revision, SEPTEMBER)
                env["forward"](args)
                self.assertEqual(calls[-1][1]["source_revision"], SEPTEMBER)
            argv = [filename, "model-root", "output", "--source-revision", "untrusted"]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    env["parse_cli"]()
                self.assertEqual(error.exception.code, 2)

    def test_reference_cli_world_defaults_to_two_and_admits_four(self):
        env, _ = self.harness("reference.py")
        for argv, world in ((["model-root", "output"], 2), (["m", "o", "--world", "4"], 4)):
            with mock.patch.object(sys, "argv", ["reference.py", *argv]):
                self.assertEqual(env["parse_cli"]().world, world)
        argv = ["reference.py", "m", "o", "--world", "3"]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                env["parse_cli"]()

    def test_legacy_namespace_callers_retain_september_default(self):
        for filename in ("reference.py", "probe_row_invariance.py"):
            with self.subTest(filename=filename):
                env, calls = self.harness(filename)
                env["forward"](argparse.Namespace(
                    model=Path("legacy-root"), kernel_override=Path("cpu.py")
                ))
                self.assertEqual(calls[-1], (
                    Path("legacy-root"),
                    {"kernel_override": Path("cpu.py"), "source_revision": SEPTEMBER},
                ))


if __name__ == "__main__":
    unittest.main()
