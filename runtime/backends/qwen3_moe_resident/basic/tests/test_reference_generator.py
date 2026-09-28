"""CPU-only generator admission tests; importing this file never imports Torch."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import contextlib
import io
from pathlib import Path
import tempfile
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("qwen_basic_reference", ROOT / "tools/generate_reference.py")
assert SPEC and SPEC.loader
reference = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reference)


class ReferenceAdmissionTests(unittest.TestCase):
    def directory(self):
        return tempfile.TemporaryDirectory(prefix="build-reference-test-", dir=ROOT)

    def test_source_pin_is_exact_and_symlinks_are_rejected(self):
        with self.directory() as directory:
            path = Path(directory) / "source.py"
            path.write_bytes(b"pinned source\n")
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            result = reference.verify_source(path, expected)
            self.assertEqual(result["sha256"], expected)
            self.assertEqual(result["bytes"], 14)
            with self.assertRaises(ValueError):
                reference.verify_source(path, "0" * 64)
            link = Path(directory) / "link.py"
            link.symlink_to(path)
            with self.assertRaises((ValueError, OSError)):
                reference.verify_source(link, expected)

    def test_witness_dtype_layout_identity_and_filename(self):
        row = {"parameter": "model.layers.0.input_layernorm.weight", "expert": None,
               "dtype": "torch.bfloat16", "shape": [2048], "element_strides": [1],
               "element_bytes": 2, "bytes": 4096, "logical_bytes": 4096,
               "storage_bytes": 4096, "storage_offset_elements": 0,
               "file": "operand-05.bin", "sha256": "a" * 64}
        document = {"model_revision": reference.MODEL_REVISION, "view_witnesses": [row]}
        self.assertEqual(reference.witness_entry(document, row["parameter"], (2048,)), row)
        for key, value in (("dtype", "torch.float32"), ("element_strides", [2]),
                           ("shape", [2047]), ("bytes", 4095), ("file", "../operand.bin"),
                           ("storage_offset_elements", 1), ("sha256", "invalid"),
                           ("element_strides", [True]), ("storage_offset_elements", False)):
            invalid = copy.deepcopy(document)
            invalid["view_witnesses"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                reference.witness_entry(invalid, row["parameter"], (2048,))
        invalid = copy.deepcopy(document)
        invalid["model_revision"] = "other target"
        with self.assertRaises(ValueError):
            reference.witness_entry(invalid, row["parameter"], (2048,))
        duplicate = copy.deepcopy(document)
        duplicate["view_witnesses"].append(row)
        with self.assertRaises(ValueError):
            reference.witness_entry(duplicate, row["parameter"], (2048,))

    def test_computed_reference_never_overwrites_an_existing_file(self):
        with self.directory() as directory:
            path = Path(directory) / "expected.bin"
            row = reference.write_bytes(path, b"independent expected")
            self.assertEqual(row["sha256"], hashlib.sha256(b"independent expected").hexdigest())
            with self.assertRaises(FileExistsError):
                reference.write_bytes(path, b"replacement")
            self.assertEqual(path.read_bytes(), b"independent expected")

    def test_all_nine_kernel_ports_have_independent_reference_cases(self):
        cases = reference.case_plan("all")
        operations = {case["operation"] for case in cases}
        self.assertEqual(operations, {"embedding", "greedy_argmax", "initialize_residual_rmsnorm",
                                     "input_residual_rmsnorm", "post_attention_residual_rmsnorm",
                                     "final_rmsnorm", "router_gate", "router_softmax_top8", "lm_head"})
        self.assertEqual(len({case["name"] for case in cases}), len(cases))
        self.assertTrue(all(case["kernel_id"] == f"qwen3_moe.{case['operation']}.v1" for case in cases))
        self.assertEqual(len(reference.case_plan("norm")), 8)
        self.assertEqual(len(reference.case_plan("top8")), 3)
        with self.assertRaises(ValueError):
            reference.case_plan("old-glm")
        self.assertEqual(reference.MOE_EXTENSION, "vllm._moe_C_stable_libtorch")

    def test_list_cases_imports_neither_torch_nor_vllm(self):
        before = set(sys.modules)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(reference.main(["--group", "all", "--list-cases"]), 0)
        self.assertIn("router_softmax_top8", output.getvalue())
        self.assertFalse({"torch", "vllm"} & (set(sys.modules) - before))

    def test_batch_plan_is_one_case_per_id_with_explicit_actual_tokens(self):
        for tokens in (1, 17, 1024):
            cases = reference.case_plan("all", batch_tokens=tokens)
            self.assertEqual(len(cases), 9)
            self.assertEqual(len({case["kernel_id"] for case in cases}), 9)
            self.assertTrue(all(case["capacity"] == 1024 and case["tokens"] == tokens for case in cases))
            self.assertTrue(all(case["name"].endswith(f"-c1024-t{tokens}") for case in cases))
            self.assertEqual(len(reference.case_plan("norm", batch_tokens=tokens)), 4)
        self.assertEqual(len(reference.case_plan("all")), 20)
        for invalid in (0, -1, 1025, True, 1.5):
            with self.subTest(tokens=invalid), self.assertRaises(ValueError):
                reference.case_plan("all", batch_tokens=invalid)
        before = set(sys.modules)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(reference.main(["--group", "all", "--batch-tokens", "17", "--list-cases"]), 0)
        self.assertFalse({"torch", "vllm"} & (set(sys.modules) - before))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            reference.arguments(["--batch-tokens", "1025", "--list-cases"])

    def test_top8_requires_external_dso_pin_and_existing_output_is_refused(self):
        with self.directory() as directory, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                reference.arguments(["--group", "top8", "--output", str(Path(directory) / "new")])
            with self.assertRaises(SystemExit):
                reference.arguments(["--group", "norm", "--output", directory])
            args = reference.arguments(["--group", "top8", "--output", str(Path(directory) / "new"),
                                        "--moe-dso-sha256", "a" * 64])
            self.assertEqual(args.moe_dso_sha256, "a" * 64)


if __name__ == "__main__":
    unittest.main()
