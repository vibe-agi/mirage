"""Private p0 OFFLINE reference supplement, not Mirage execution evidence."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import prefix_extra_capture as capture

REFERENCE = Path(
    os.environ.get(
        "MIRAGE_ORIGINAL_WORKER_REFERENCE",
        "/private/tmp/mirage-performance.7OHfX9/worker-reference",
    )
)


def literal_capture(replay):
    """Finite literal new intermediates; only existing states come from Oracle.

    This fixture checks the byte contract, not whether these invented new values
    were computed by vLLM. Real worker provenance is independently required.
    """
    old = {value.role: value.raw for value in replay.case.expected_states}
    return {
        "ffn_input": b"\x80\x3f" * 6144,
        "router_logits": bytes(1024),
        "route_ids": old["route_ids"],
        "route_weights": struct.pack("<8f", *([0.3125] * 8)),
        "shared_output": bytes(12288),
        "routed_output": old["hidden"],
        "combined_output": old["hidden"],
        "layer_hidden": old["hidden"],
        "layer_residual": old["residual"],
        "mla_cache": old["model.layers.3.self_attn.attn"],
        "inherited_topk": old["topk"],
        "final_norm": b"\x80\x3f" * 6144,
        "final_residual": b"\x00\x40" * 6144,
        # First maximum is token 7; token 19 has an equal maximum.
        "all_logits": bytes(14) + b"\x80\x3f" + bytes(22) + b"\x80\x3f" + bytes(309720),
        "greedy": struct.pack("<q", 7),
    }


class ExternalTensorMetadata:
    """Opaque external dtype/device objects, with no Torch dependency."""

    class DType:
        def __str__(self):
            return "torch.bfloat16"

    class Device:
        def __str__(self):
            return "cuda:0"

    def __init__(self):
        self.dtype = self.DType()
        self.device = self.Device()
        self.shape = (1, 6144)
        self.strides = (6144, 1)

    def stride(self):
        return self.strides


class ExternalLayoutTests(unittest.TestCase):
    def test_opaque_dtype_is_compared_without_json_serialization(self):
        value = ExternalTensorMetadata()
        with self.assertRaises(TypeError):
            json.dumps(value.dtype)
        with self.assertRaises(TypeError):
            json.dumps(value.device)
        capture.validate_output_layout(value, "ffn_input", value.dtype)

    def test_same_dtype_spelling_cannot_replace_the_required_dtype_object(self):
        value = ExternalTensorMetadata()
        wrong = ExternalTensorMetadata.DType()
        self.assertEqual(str(value.dtype), str(wrong))
        with self.assertRaisesRegex(ValueError, "dtype differs"):
            capture.validate_output_layout(value, "ffn_input", wrong)

    def test_original_geometry_constraints_remain_strict(self):
        for field, wrong in (
            ("shape", (1, 6143)),
            ("strides", (6145, 1)),
            ("device", "cpu"),
        ):
            with self.subTest(field=field):
                value = ExternalTensorMetadata()
                setattr(value, field, wrong)
                with self.assertRaisesRegex(ValueError, "actual output geometry"):
                    capture.validate_output_layout(value, "ffn_input", value.dtype)

    def test_role_sets_are_order_independent_and_json_safe(self):
        actual = {"final_norm", "route_ids", "greedy"}
        with self.assertRaises(TypeError):
            json.dumps(actual)
        capture.validate_role_set(
            actual, ("greedy", "final_norm", "route_ids"), "roles"
        )
        with self.assertRaises(ValueError):
            capture.validate_role_set(actual, {"final_norm", "route_ids"}, "roles")


class CompilerWrapperTests(unittest.TestCase):
    def setUp(self):
        # External compiler environment is an explicit fixture; never erase
        # or silently approve these variables in the production wrapper.
        variables = {
            "CC",
            "CXX",
            "CPP",
            "DG_JIT_NVCC_COMPILER",
            "CFLAGS",
            "CXXFLAGS",
            "CPPFLAGS",
            "LDFLAGS",
            "CUDAHOSTCXX",
            "NVCC_CCBIN",
            "NVCC_APPEND_FLAGS",
            "NVCC_PREPEND_FLAGS",
            "GCC_EXEC_PREFIX",
            "COMPILER_PATH",
            "CPATH",
            "C_INCLUDE_PATH",
            "CPLUS_INCLUDE_PATH",
            "LIBRARY_PATH",
            "DG_JIT_USE_NVRTC",
            "DG_JIT_CPP_STANDARD",
            "DG_JIT_WITH_LINEINFO",
            "DG_JIT_DEBUG",
            "DG_JIT_PTXAS_VERBOSE",
            "DG_JIT_PTXAS_CHECK",
            "DG_JIT_DUMP_ASM",
            "DG_JIT_DUMP_PTX",
            "DG_JIT_DUMP_SASS",
        }
        environment = patch.dict(
            os.environ,
            {k: v for k, v in os.environ.items() if k not in variables},
            clear=True,
        )
        environment.start()
        self.addCleanup(environment.stop)

    def test_real_cc_child_only_receives_the_exact_source_prefix_map(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            compiler = root / "real-cc"
            compiler.write_text(
                "#!" + sys.executable + "\n"
                "import json, sys\nfrom pathlib import Path\n"
                "out=Path(sys.argv[sys.argv.index('-o')+1])\n"
                "out.write_bytes(b'actual external compiler output')\n"
                "print(json.dumps(sys.argv[1:]))\n"
            )
            compiler.chmod(0o700)
            source = root / "cuda_utils.c"
            source.write_bytes(b"abc")
            wrappers = capture.install_compiler_wrappers(
                root / "wrappers",
                cc=compiler,
                cc_sha256=hashlib.sha256(compiler.read_bytes()).hexdigest(),
                cuda_utils_sha256="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )
            original = [
                str(source),
                "-O3",
                "-shared",
                "-fPIC",
                "-Wno-psabi",
                "-o",
                str(root / "out.so"),
                "-l:libcuda.so.1",
                "-L/usr/lib",
                "-I/usr/include",
                "-I" + str(root),
            ]
            result = subprocess.run(
                [wrappers["environment"]["CC"], *original],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
                env={**os.environ, **wrappers["environment"]},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            expected = original + [f"-ffile-prefix-map={root}=/tmp/tmpmirage00"]
            self.assertEqual(json.loads(result.stdout), expected)
            self.assertEqual(
                (root / "out.so").read_bytes(), b"actual external compiler output"
            )
            calls = list((root / "wrappers" / "calls").glob("*/result.json"))
            self.assertEqual(len(calls), 1)
            receipt = json.loads(calls[0].read_bytes())
            self.assertEqual(receipt["original_argv"], original)
            self.assertEqual(receipt["command"], [str(compiler), *expected])
            self.assertEqual(
                receipt["source"]["sha256"],
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )
            self.assertEqual(receipt["exit_code"], 0)

    def test_unrelated_real_cc_compile_is_delegated_without_added_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            compiler = root / "real-cc"
            compiler.write_text(
                "#!" + sys.executable + "\n"
                "import json, sys\nfrom pathlib import Path\n"
                "Path(sys.argv[sys.argv.index('-o')+1]).write_bytes(b'output')\n"
                "print(json.dumps(sys.argv[1:]))\n"
            )
            compiler.chmod(0o700)
            source = root / "other.c"
            source.write_bytes(b"other source")
            wrappers = capture.install_compiler_wrappers(
                root / "wrappers",
                cc=compiler,
                cc_sha256=hashlib.sha256(compiler.read_bytes()).hexdigest(),
                cuda_utils_sha256="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )
            original = [str(source), "-O3", "-shared", "-o", str(root / "other.so")]
            result = subprocess.run(
                [wrappers["environment"]["CC"], *original],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
                env={**os.environ, **wrappers["environment"]},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), original)

    def test_fresh_nvcc_children_share_only_verified_source_and_keep_separate_outputs(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            compiler = root / "real-compiler"
            compiler.write_text(
                "#!" + sys.executable + "\n"
                "import json, os, sys\nfrom pathlib import Path\n"
                "out=Path(sys.argv[sys.argv.index('-o')+1])\n"
                "out.write_bytes(b'independently compiled')\n"
                "print(json.dumps({'argv':sys.argv[1:], 'cwd':os.getcwd(), 'pid':os.getpid()}))\n"
            )
            compiler.chmod(0o700)
            compiler_sha = hashlib.sha256(compiler.read_bytes()).hexdigest()
            source_sha = (
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            )
            source_root = root / "compile-sources"
            source_root.mkdir()
            children = []
            for name in ("first", "second"):
                worker = root / name
                worker.mkdir()
                source = worker / "kernel.cu"
                source.write_bytes(b"abc")
                wrappers = capture.install_compiler_wrappers(
                    worker / "wrappers",
                    cc=compiler,
                    cc_sha256=compiler_sha,
                    cuda_utils_sha256=source_sha,
                    nvcc=compiler,
                    nvcc_sha256=compiler_sha,
                    compile_sources=source_root,
                )
                original = [
                    str(source),
                    "-cubin",
                    "-o",
                    str(worker / "kernel.cubin"),
                    "-std=c++20",
                    "--diag-suppress=39,161,174,177,186,940",
                    "--ptxas-options=--register-usage-level=10",
                    "-I/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include",
                    "-gencode=arch=compute_120f,code=sm_120f",
                    "--compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi",
                    "-O3",
                    "--expt-relaxed-constexpr",
                    "--expt-extended-lambda",
                ]
                result = subprocess.run(
                    [wrappers["environment"]["DG_JIT_NVCC_COMPILER"], *original],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                    env={**os.environ, **wrappers["environment"]},
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                actual = json.loads(result.stdout)
                fixed_source = source_root / source_sha / "kernel.cu"
                self.assertEqual(
                    actual["argv"],
                    [str(fixed_source), *original[1:], "--frandom-seed=0xba7816b"],
                )
                self.assertEqual(actual["cwd"], str(fixed_source.parent))
                self.assertEqual(
                    (worker / "kernel.cubin").read_bytes(), b"independently compiled"
                )
                receipt = json.loads(
                    next(
                        (worker / "wrappers" / "calls").glob("*/result.json")
                    ).read_bytes()
                )
                self.assertEqual(receipt["original_argv"], original)
                self.assertEqual(receipt["source"]["path"], str(source))
                self.assertEqual(receipt["compiled_source"]["path"], str(fixed_source))
                self.assertEqual(receipt["compiled_source"]["sha256"], source_sha)
                children.append(actual)
            self.assertNotEqual(children[0]["pid"], children[1]["pid"])
            self.assertEqual(
                [
                    p.relative_to(source_root).as_posix()
                    for p in source_root.rglob("*")
                    if p.is_file()
                ],
                [source_sha + "/kernel.cu"],
            )

    def test_real_nvcc_version_probe_is_not_a_compile_or_seeded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            compiler = root / "real-nvcc"
            compiler.write_text(
                "#!"
                + sys.executable
                + "\nimport sys\nassert sys.argv[1:] == ['--version']\nprint('Cuda compilation tools, release 13.0, V13.0.88')\n"
            )
            compiler.chmod(0o700)
            digest = hashlib.sha256(compiler.read_bytes()).hexdigest()
            (root / "sources").mkdir()
            wrappers = capture.install_compiler_wrappers(
                root / "wrappers",
                cc=compiler,
                cc_sha256=digest,
                cuda_utils_sha256="0" * 64,
                nvcc=compiler,
                nvcc_sha256=digest,
                compile_sources=root / "sources",
            )
            result = subprocess.run(
                [wrappers["environment"]["DG_JIT_NVCC_COMPILER"], "--version"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
                env={**os.environ, **wrappers["environment"]},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                result.stdout, "Cuda compilation tools, release 13.0, V13.0.88\n"
            )
            receipt = json.loads(
                next((root / "wrappers" / "calls").glob("*/result.json")).read_bytes()
            )
            self.assertEqual(receipt["command"], [str(compiler), "--version"])
            self.assertIsNone(receipt["source"])
            self.assertNotIn("output", receipt)
            self.assertEqual(list((root / "sources").iterdir()), [])

    def test_existing_override_flags_and_environment_never_reach_real_compiler(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            marker = root / "compiler-called"
            compiler = root / "real-cc"
            compiler.write_text(
                "#!"
                + sys.executable
                + "\nimport sys\nfrom pathlib import Path\n"
                + f"Path({str(marker)!r}).touch()\n"
                + "Path(sys.argv[sys.argv.index('-o')+1]).write_bytes(b'wrong')\n"
            )
            compiler.chmod(0o700)
            (root / "cuda_utils.c").write_bytes(b"abc")
            wrappers = capture.install_compiler_wrappers(
                root / "wrappers",
                cc=compiler,
                cc_sha256=hashlib.sha256(compiler.read_bytes()).hexdigest(),
                cuda_utils_sha256="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )
            for extra, override in (
                (["-ffile-prefix-map=/tmp=/unexpected"], {}),
                (["-fmacro-prefix-map=/tmp=/unexpected"], {}),
                (["--frandom-seed=7"], {}),
                (["-DNDEBUG"], {}),
                (["@options"], {}),
                (["-ffast-math"], {}),
                (["-fno-builtin"], {}),
                (["--compiler-options=-funsafe-math-optimizations"], {}),
                ([], {"CFLAGS": "-Ofast"}),
                ([], {"NVCC_APPEND_FLAGS": "--use_fast_math"}),
                ([], {"DG_JIT_USE_NVRTC": "1"}),
                ([], {"CC": "/unapproved/compiler"}),
                ([], {"CXX": "/unapproved/compiler"}),
                ([], {"CPP": "/unapproved/preprocessor"}),
            ):
                with self.subTest(extra=extra, override=override):
                    result = subprocess.run(
                        [
                            wrappers["environment"]["CC"],
                            str(root / "cuda_utils.c"),
                            "-O3",
                            "-shared",
                            "-o",
                            str(root / "out.so"),
                            *extra,
                        ],
                        capture_output=True,
                        text=True,
                        timeout=5,
                        check=False,
                        env={**os.environ, **wrappers["environment"], **override},
                    )
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn("unapproved compiler", result.stderr)
                    self.assertFalse(marker.exists())

    def test_stale_output_or_invalid_shared_source_never_runs_the_compiler(self):
        for invalid in (
            "output-exists",
            "output-elsewhere",
            "wrong-bytes",
            "fifo",
            "symlink",
            "directory",
        ):
            with (
                self.subTest(invalid=invalid),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory).resolve()
                marker = root / "called"
                compiler = root / "real-compiler"
                compiler.write_text(
                    "#!"
                    + sys.executable
                    + "\nimport sys\nfrom pathlib import Path\n"
                    + f"Path({str(marker)!r}).touch()\n"
                    + "Path(sys.argv[sys.argv.index('-o')+1]).write_bytes(b'new')\n"
                )
                compiler.chmod(0o700)
                digest = hashlib.sha256(compiler.read_bytes()).hexdigest()
                source_sha = (
                    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
                )
                worker = root / "worker"
                worker.mkdir()
                source = worker / "kernel.cu"
                source.write_bytes(b"abc")
                sources = root / "sources"
                sources.mkdir()
                entry = sources / source_sha
                entry.mkdir()
                fixed = entry / "kernel.cu"
                if invalid == "fifo":
                    os.mkfifo(fixed)
                elif invalid == "symlink":
                    fixed.symlink_to(source)
                elif invalid == "directory":
                    fixed.mkdir()
                else:
                    fixed.write_bytes(b"bad" if invalid == "wrong-bytes" else b"abc")
                out = worker / "kernel.cubin"
                if invalid == "output-exists":
                    out.write_bytes(b"old evidence")
                elif invalid == "output-elsewhere":
                    out = root / "outside-worker.cubin"
                wrappers = capture.install_compiler_wrappers(
                    worker / "wrappers",
                    cc=compiler,
                    cc_sha256=digest,
                    cuda_utils_sha256=source_sha,
                    nvcc=compiler,
                    nvcc_sha256=digest,
                    compile_sources=sources,
                )
                result = subprocess.run(
                    [
                        wrappers["environment"]["DG_JIT_NVCC_COMPILER"],
                        str(source),
                        "-cubin",
                        "-o",
                        str(out),
                        "-O3",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                    env={**os.environ, **wrappers["environment"]},
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(marker.exists())
                if invalid == "output-exists":
                    self.assertEqual(out.read_bytes(), b"old evidence")

    def test_parent_rechecks_real_invocation_bytes_and_rejects_forged_command(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            compiler = root / "real-cc"
            compiler.write_text(
                "#!"
                + sys.executable
                + "\nimport sys\nfrom pathlib import Path\nPath(sys.argv[sys.argv.index('-o')+1]).write_bytes(b'abc')\n"
            )
            compiler.chmod(0o700)
            source = root / "cuda_utils.c"
            source.write_bytes(b"abc")
            digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            wrappers = capture.install_compiler_wrappers(
                root / "wrappers",
                cc=compiler,
                cc_sha256=hashlib.sha256(compiler.read_bytes()).hexdigest(),
                cuda_utils_sha256=digest,
            )
            result = subprocess.run(
                [
                    wrappers["environment"]["CC"],
                    str(source),
                    "-O3",
                    "-shared",
                    "-o",
                    str(root / "out.so"),
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
                env={**os.environ, **wrappers["environment"]},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            artifacts = {"out.so": {"file": "out.so", "bytes": 3, "sha256": digest}}
            sealed_config = json.loads(
                json.dumps(wrappers["configuration"], sort_keys=True)
            )
            verified = capture.verify_compiler_wrappers(
                root / "wrappers", sealed_config, artifacts
            )
            self.assertEqual(verified["actual_compile_count"], 1)
            self.assertEqual(verified["version_probe_count"], 0)
            self.assertIn("wrappers/cc", verified["files"])
            receipt_path = next((root / "wrappers" / "calls").glob("*/result.json"))
            original = receipt_path.read_bytes()
            value = json.loads(original)
            value["command"].append("--use_fast_math")
            receipt_path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "compiler.*command"):
                capture.verify_compiler_wrappers(
                    root / "wrappers", wrappers["configuration"], artifacts
                )
            receipt_path.write_bytes(original)
            request_path = receipt_path.with_name("request.json")
            original_request = request_path.read_bytes()
            for mutation in ("wrong-compiler-size", "extra-claim"):
                with self.subTest(mutation=mutation):
                    request, value = json.loads(original_request), json.loads(original)
                    if mutation == "wrong-compiler-size":
                        request["compiler"]["bytes"] += 1
                        value["compiler"]["bytes"] += 1
                    else:
                        request["unmeasured_numerical_guarantee"] = True
                        value["unmeasured_numerical_guarantee"] = True
                    request_path.write_text(json.dumps(request))
                    receipt_path.write_text(json.dumps(value))
                    with self.assertRaisesRegex(ValueError, "compiler"):
                        capture.verify_compiler_wrappers(
                            root / "wrappers", wrappers["configuration"], artifacts
                        )
                    request_path.write_bytes(original_request)
                    receipt_path.write_bytes(original)
            (root / "out.so").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "compiler.*artifact"):
                capture.verify_compiler_wrappers(
                    root / "wrappers", wrappers["configuration"], artifacts
                )


class ReplayContractTests(unittest.TestCase):
    def test_original_p0_is_bounded_immutable_upstream_only_replay(self):
        with capture.replay_p0(REFERENCE) as replay:
            self.assertEqual((replay.case.position, replay.case.token), (0, 42))
            self.assertIsNone(replay.case.prior_cache)
            self.assertTrue(replay.case.original_reset_zero)
            self.assertEqual(
                tuple(value.role for value in replay.case.current_inputs),
                ("input_hidden", "input_residual"),
            )
            self.assertEqual(
                [value.sha256 for value in replay.case.current_inputs],
                [
                    "33720a6dc01dd32760d30f3ac6785ef2e36dbb47a41e24ad505325c29fc70ae7",
                    "8c5f9ab335de4e8c2559414284e709e19ed8464a7d7196f2a2ef0ce72879fad9",
                ],
            )
            self.assertEqual(
                struct.unpack("<2048i", replay.case.inherited_topk.raw),
                (0,) + (-1,) * 2047,
            )
            self.assertEqual(
                replay.receipt()["scope"],
                {
                    "offline_upstream_replay_only": True,
                    "mirage_native_input_authorized": False,
                    "positions": [0],
                    "positions_1_through_64_executed": False,
                    "continuous_prefix_execution": False,
                    "complete_C4": False,
                    "tail_is_prefix_diagnostic_not_full_model_prediction": True,
                },
            )
            with self.assertRaises(dataclasses.FrozenInstanceError):
                replay.case = None

    def test_only_reviewed_helper_metadata_transition_preserves_profile(self):
        with capture.replay_p0(REFERENCE) as replay:
            current = json.loads(replay.worker_profile_json)
            current["sources"]["helper_source_sha256"]["aot_freeze_support"] = (
                "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380"
            )
            self.assertEqual(
                capture.validate_profile(replay, current),
                "c5aac5895b146506c72240ea8a467a283fdd7be98a062806ecd370ff5a82a9d1",
            )
            wrong = copy.deepcopy(current)
            wrong["unapproved_numerical_override"] = True
            with self.assertRaises(ValueError):
                capture.validate_profile(replay, wrong)

    def test_retained_original_receipt_change_is_rejected_on_context_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for name in ("receipt.json", "first.safetensors"):
                shutil.copyfile(REFERENCE / name, root / name)
            with (
                self.assertRaises(ValueError),
                capture.replay_p0(root),
                (root / "receipt.json").open("ab") as stream,
            ):
                stream.write(b"\n")

    def test_original_reference_fifo_is_rejected_without_waiting_for_a_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            os.mkfifo(root / "receipt.json")
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys; from prefix_extra_capture import replay_p0\nwith replay_p0(sys.argv[1]): pass",
                    str(root),
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("regular", result.stderr)


class CaptureBytesTests(unittest.TestCase):
    def test_complete_raw_outputs_close_original_state_and_first_argmax(self):
        with capture.replay_p0(REFERENCE) as replay:
            actual = literal_capture(replay)
            result = capture.validate_capture(actual, replay)
            self.assertTrue(result["old_states_byte_exact"])
            self.assertEqual(result["greedy_token"], 7)
            self.assertFalse(result["upstream_execution_proven_by_bytes"])
            self.assertEqual(result["artifacts"]["all_logits"]["bytes"], 309760)
            self.assertEqual(len(result["artifacts"]), 15)

    def test_nonfinite_new_math_is_never_a_valid_capture(self):
        with capture.replay_p0(REFERENCE) as replay:
            for role, prefix in (
                ("ffn_input", b"\xc0\x7f"),
                ("router_logits", struct.pack("<f", float("nan"))),
                ("route_weights", struct.pack("<f", float("inf"))),
                ("shared_output", b"\x80\x7f"),
                ("routed_output", b"\xc0\x7f"),
                ("combined_output", b"\x80\xff"),
                ("final_norm", b"\x80\x7f"),
                ("final_residual", b"\xc0\x7f"),
                ("all_logits", b"\xc0\x7f"),
            ):
                with self.subTest(role=role):
                    actual = literal_capture(replay)
                    actual[role] = prefix + actual[role][len(prefix) :]
                    with self.assertRaisesRegex(ValueError, "nonfinite"):
                        capture.validate_capture(actual, replay)

    def test_old_state_pollution_wrong_ids_and_truncated_or_mutable_bytes_fail_closed(
        self,
    ):
        with capture.replay_p0(REFERENCE) as replay:
            for role in (
                "layer_hidden",
                "layer_residual",
                "mla_cache",
                "inherited_topk",
                "route_ids",
            ):
                with self.subTest(old_role=role):
                    actual = literal_capture(replay)
                    actual[role] = bytes([actual[role][0] ^ 1]) + actual[role][1:]
                    with self.assertRaisesRegex(ValueError, "original p0"):
                        capture.validate_capture(actual, replay)
            for role in literal_capture(replay):
                for kind in ("missing", "truncated", "mutable"):
                    with self.subTest(role=role, kind=kind):
                        actual = literal_capture(replay)
                        if kind == "missing":
                            del actual[role]
                        elif kind == "truncated":
                            actual[role] = actual[role][:-1]
                        else:
                            actual[role] = bytearray(actual[role])
                        with self.assertRaises(ValueError):
                            capture.validate_capture(actual, replay)

    def test_tied_greedy_is_first_maximum_not_any_valid_token(self):
        with capture.replay_p0(REFERENCE) as replay:
            actual = literal_capture(replay)
            actual["greedy"] = struct.pack("<q", 19)
            with self.assertRaisesRegex(ValueError, "first maximum"):
                capture.validate_capture(actual, replay)


class CliTests(unittest.TestCase):
    def test_cli_rejects_unexecuted_positions_before_any_upstream_import(self):
        result = subprocess.run(
            [sys.executable, capture.__file__, "--position", "1"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid choice: 1", result.stderr)
        self.assertNotIn("torch", result.stderr)

    def test_existing_output_is_rejected_before_model_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            command = [sys.executable, capture.__file__]
            for name in (
                "model-root",
                "vllm-source",
                "deepgemm-source",
                "flashinfer-source",
                "image-binding",
                "reference",
                "output",
            ):
                command += ["--" + name, str(root)]
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=5, check=False
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("fresh nonexistent output", result.stderr)
            self.assertEqual(list(root.iterdir()), [])

    def test_pair_compares_every_raw_byte_not_just_old_state_or_greedy(self):
        with capture.replay_p0(REFERENCE) as replay:
            first = literal_capture(replay)
            second = dict(first)
            self.assertTrue(
                capture.compare_capture_pair(first, second, replay)["byte_exact"]
            )
            second["final_norm"] = b"\x81\x3f" + second["final_norm"][2:]
            with self.assertRaisesRegex(ValueError, "final_norm.*byte offset 0"):
                capture.compare_capture_pair(first, second, replay)

    def test_real_worker_failure_retains_both_logs_and_rejects_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "worker exit 7"):
                capture.run_worker(
                    [
                        sys.executable,
                        "-c",
                        "import sys; print('actual-child'); print('error', file=sys.stderr); sys.exit(7)",
                    ],
                    root,
                    timeout=5,
                    environment=os.environ.copy(),
                )
            self.assertEqual(
                (root / "worker.stdout.log").read_bytes(), b"actual-child\n"
            )
            self.assertEqual((root / "worker.stderr.log").read_bytes(), b"error\n")
            self.assertFalse((root / "receipt.json").exists())

    def test_real_successful_worker_authenticates_empty_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            result = capture.run_worker(
                [sys.executable, "-c", "pass"],
                root,
                timeout=5,
                environment=os.environ.copy(),
            )
            self.assertEqual(result["logs"]["worker.stdout.log"]["bytes"], 0)
            self.assertEqual(
                result["logs"]["worker.stderr.log"]["sha256"],
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            )

    def test_timeout_kills_the_actual_forked_worker_group(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root / "orphan-wrote"
            script = (
                "import os,sys,time; from pathlib import Path\n"
                "child=os.fork()\n"
                "if child == 0:\n"
                " time.sleep(.4); Path(sys.argv[1]).write_text('orphan'); os._exit(0)\n"
                "print('forked', flush=True); time.sleep(10)\n"
            )
            with self.assertRaises((ValueError, subprocess.TimeoutExpired)):
                capture.run_worker(
                    [sys.executable, "-c", script, str(marker)],
                    root,
                    timeout=0.15,
                    environment=os.environ.copy(),
                )
            time.sleep(0.5)
            self.assertFalse(marker.exists(), "timed-out descendant wrote after return")
            self.assertEqual((root / "worker.stdout.log").read_bytes(), b"forked\n")

    def test_zero_exit_with_live_child_is_not_successful_teardown(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            marker = root / "late-child"
            script = (
                "import os,sys,time; from pathlib import Path\n"
                "child=os.fork()\n"
                "if child == 0:\n"
                " time.sleep(.3); Path(sys.argv[1]).write_text('late'); os._exit(0)\n"
                "os._exit(0)\n"
            )
            rejected = False
            try:
                capture.run_worker(
                    [sys.executable, "-c", script, str(marker)],
                    root,
                    timeout=5,
                    environment=os.environ.copy(),
                )
            except ValueError as error:
                self.assertIn("live descendants", str(error))
                rejected = True
            time.sleep(0.4)
            self.assertTrue(rejected, "parent zero exit hid a live writer")
            self.assertFalse(marker.exists())

    def test_separate_branches_must_reproduce_the_actual_layer_output(self):
        with capture.replay_p0(REFERENCE) as replay:
            actual = literal_capture(replay)
            actual["shared_output"] = b"\x80\x3f" * 6144
            with self.assertRaisesRegex(ValueError, "shared.*routed"):
                capture.validate_capture(actual, replay)

    def test_weights_preserve_official_positive_scaled_router_semantics(self):
        with capture.replay_p0(REFERENCE) as replay:
            for weights in ([0.125] * 8, [0.0] * 8, [-0.3125] * 8):
                with self.subTest(weights=weights):
                    actual = literal_capture(replay)
                    actual["route_weights"] = struct.pack("<8f", *weights)
                    with self.assertRaisesRegex(ValueError, "route weights"):
                        capture.validate_capture(actual, replay)


if __name__ == "__main__":
    unittest.main()
