"""Host admission only: these fixtures are not CUDA numerical evidence."""

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import norm_rope_probe as probe
from test_kw_probe import kw_package

ROOT_SHA = "b" * 64

# Parameter/header excerpt from the fresh GPU capture's PTX, SHA-256
# b4ea9aba4376908e4b46198a94da991d9737735c347ba1620ce92791610b5a18.
# This host protocol fixture replaces the body and is not executable evidence.
OBSERVED_PTX = """.version 9.0
.target sm_121a
.address_size 64
.visible .entry _fused_norm_rope_kernel(
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_0,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_1,
.param .u32 _fused_norm_rope_kernel_param_2,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_3,
.param .f32 _fused_norm_rope_kernel_param_4,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_5,
.param .u32 _fused_norm_rope_kernel_param_6,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_7,
.param .u32 _fused_norm_rope_kernel_param_8,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_9,
.param .f32 _fused_norm_rope_kernel_param_10,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_11,
.param .u32 _fused_norm_rope_kernel_param_12,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_13,
.param .u32 _fused_norm_rope_kernel_param_14,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_15,
.param .u32 _fused_norm_rope_kernel_param_16,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_17,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_18,
.param .f32 _fused_norm_rope_kernel_param_19,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_20,
.param .u32 _fused_norm_rope_kernel_param_21,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_22,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_23,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_24,
.param .u32 _fused_norm_rope_kernel_param_25,
.param .u32 _fused_norm_rope_kernel_param_26,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_27,
.param .u32 _fused_norm_rope_kernel_param_28,
.param .u32 _fused_norm_rope_kernel_param_29,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_30,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_31,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_32,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_33,
.param .u32 _fused_norm_rope_kernel_param_34,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_35,
.param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_36
)
.reqntid 128
{ ret; }
"""


def package_metadata():
    package = kw_package()
    package["verification"] = {"model_index_sha256": ROOT_SHA}
    for name, dtype, size, shape, strides in (
        ("rope.cos_sin_cache", "bf16", 2, [128, 64], [64, 1]),
        ("layer.0.q_a_norm.gamma", "bf16", 2, [2048], [1]),
        ("layer.0.kv_a_norm.gamma", "bf16", 2, [512], [1]),
        ("layer.0.indexer.k_norm.weight", "fp32", 4, [128], [1]),
        ("layer.0.indexer.k_norm.bias", "fp32", 4, [128], [1]),
    ):
        length = size
        for dimension in shape:
            length *= dimension
        package["views"].append(
            {
                "view_id": "resident." + name,
                "dtype": dtype,
                "element_bytes": size,
                "shape": shape,
                "element_strides": strides,
                "bytes": length,
                "length": length,
            }
        )
    package["plan"]["nodes"].append(
        {
            "node_id": "layer.0.norm_rope_cache",
            "kernel_id": "glm_moe_dsa.fused_norm_rope_cache.v1",
            "dependencies": ["layer.0.full_indexer_kw"],
            "inputs": [
                "activation.layer.0.q_c",
                "activation.layer.0.kv_c",
                "activation.layer.0.k_pe",
                "input.positions",
                "activation.layer.0.index_k",
            ],
            "outputs": ["activation.layer.0.normalized_q_c"],
            "resident_views": [row["view_id"] for row in package["views"][-5:]],
            "mutable_state": ["state.layer.0.mla_cache", "state.layer.0.indexer_cache"],
            "workspace_bytes": 0,
            "workspace_alignment": 256,
        }
    )
    for name, dtype, size, shape, strides in (
        ("input.positions", "int64", 8, [1], [1]),
        ("activation.layer.0.normalized_q_c", "bf16", 2, [1, 2048], [2048, 1]),
        ("state.layer.0.mla_cache", "uint8", 1, [2, 64, 656], [41984, 656, 1]),
        ("state.layer.0.indexer_cache", "uint8", 1, [2, 64, 132], [8448, 132, 1]),
    ):
        length = size
        for dimension in shape:
            length *= dimension
        package["plan"]["buffers"].append(
            {
                "buffer_id": name,
                "dtype": dtype,
                "element_bytes": size,
                "shape": shape,
                "element_strides": strides,
                "bytes": length,
            }
        )
    return package


def receipts(root, package):
    root = root.resolve(strict=True)
    paths, documents = {}, {}
    for kind, width in (("qkv", 2624), ("kw", 160)):
        directory = root / kind
        directory.mkdir()
        artifacts = {}
        for role, columns in (("norm_output", 6144), (kind + "_output", width)):
            raw = bytes(columns * 2)
            (directory / (role + ".bin")).write_bytes(raw)
            artifacts[role] = {
                "role": role,
                "file": role + ".bin",
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "dtype": "torch.bfloat16",
                "shape": [1, columns],
                "element_strides": [columns, 1],
                "finite": True,
            }
        reads = {}
        for role, view in zip(("embedding", "gamma"), package["views"][:2]):
            reads[role] = {
                "view": copy.deepcopy(view),
                "view_relative_offset": 42 * 12288 if role == "embedding" else 0,
                "read_bytes": 12288,
                "raw_sha256": "a" * 64,
            }
        documents[kind] = {
            "measurement_completed": True,
            "worker_execution_completed": True,
            "parity_verified": False,
            "aot_bundle": False,
            "expected_model_root_sha256": ROOT_SHA,
            "package_verification": copy.deepcopy(package["verification"]),
            "worker_reference_profile": {
                "full_layer_qualified": False,
                "fixture": True,
            },
            "package_reads": reads,
            "raw_artifacts": artifacts,
        }
        paths[kind] = directory / "measurement.json"
    return paths, documents


def admit(package, paths, documents):
    hashes = {}
    for kind, path in paths.items():
        payload = json.dumps(documents[kind], sort_keys=True).encode()
        path.write_bytes(payload)
        hashes[kind] = hashlib.sha256(payload).hexdigest()
    return probe.measurement_inputs(
        package,
        ROOT_SHA,
        paths["qkv"],
        hashes["qkv"],
        paths["kw"],
        hashes["kw"],
    )


def compiled_fixture():
    # Only external CompiledKernel/Tensor metadata is doubled. No fake executor.
    pointer = 0x10000
    arguments, bindings, signature, constants, attrs = {}, {}, {}, {}, {}
    for index, name in enumerate(probe._ARG_NAMES):
        if name in probe._CONSTANTS:
            arguments[name] = probe._CONSTANTS[name]
            signature[name] = "constexpr"
            constants[(index,)] = arguments[name]
        elif name in probe._SCALARS:
            arguments[name] = probe._SCALARS[name]
            signature[name] = "fp32" if type(arguments[name]) is float else "i32"
        else:
            tensor = SimpleNamespace(
                dtype=probe._TORCH_DTYPES[probe._POINTER_TYPES[name]],
                shape=(128,),
                stride=lambda: (1,),
                storage_offset=lambda: 0,
                untyped_storage=lambda: SimpleNamespace(nbytes=lambda: 1024),
                data_ptr=lambda pointer=pointer: pointer,
                device="cuda:0",
            )
            pointer += 0x1000
            arguments[name] = tensor
            bindings[name] = tensor
            signature[name] = "*" + probe._POINTER_TYPES[name]
        if name not in probe._CONSTANTS and (
            name in bindings
            or type(arguments[name]) is int
            and arguments[name] % 16 == 0
        ):
            attrs[(index,)] = [("tt.divisibility", 16)]
    # Independently observed in Main's GPU capture: 48 keys, 31 nonempty.
    # The 16 constexpr parameters and stride132 retain explicit empty attrs;
    # the three FP32 epsilon parameters have no attrs keys.
    for index in (7, 8, 13, 18, 24, 25, 28, 33, 37, 41, 42, 43, 46, 47, 48, 49, 50):
        attrs[(index,)] = []
    metadata = {
        "name": "_fused_norm_rope_kernel",
        "target": SimpleNamespace(backend="cuda", arch=121, warp_size=32),
        "num_warps": 4,
        "num_ctas": 1,
        "shared": 16,
        "launch_pdl": False,
        "launch_cooperative_grid": False,
        "global_scratch_size": 0,
        "global_scratch_align": 1,
        "profile_scratch_size": 0,
        "profile_scratch_align": 1,
    }
    kernel = SimpleNamespace(
        name="_fused_norm_rope_kernel",
        hash="host-compiler-fixture",
        src=SimpleNamespace(
            fn=SimpleNamespace(arg_names=list(probe._ARG_NAMES)),
            signature=signature,
            constants=constants,
            attrs=attrs,
        ),
        metadata=SimpleNamespace(**metadata, _asdict=lambda: metadata.copy()),
        packed_metadata=(4, 1, 16),
        asm={"ptx": OBSERVED_PTX, "cubin": b"\x7fELFhost-fixture"},
    )
    return kernel, arguments, bindings


class NormRopeProbeTest(unittest.TestCase):
    def test_actual_assembler_admission_records_the_gpu_observed_selection(self):
        observed = {
            "path": "/usr/local/cuda/bin/ptxas",
            "resolved_path": "/usr/local/cuda-13.0/bin/ptxas",
            "sha256": "a1941a04ca4fd233b2fbe50c625b1e72b3d5f79ebe80209a272c85482dfbb487",
            "version_output": "ptxas: NVIDIA (R) Ptx optimizing assembler\nCuda compilation tools, release 13.0, V13.0.88\n",
        }
        before = copy.deepcopy(observed)
        accepted = probe.assembler_evidence(**observed)
        self.assertEqual(accepted, {**observed, "version": "13.0.88"})
        self.assertEqual(observed, before)

    def test_assembler_admission_rejects_unselected_or_changed_tool_identity(self):
        observed = {
            "path": "/usr/local/cuda/bin/ptxas",
            "resolved_path": "/usr/local/cuda-13.0/bin/ptxas",
            "sha256": "a1941a04ca4fd233b2fbe50c625b1e72b3d5f79ebe80209a272c85482dfbb487",
            "version_output": "Cuda compilation tools, release 13.0, V13.0.88\n",
        }
        for changed in (
            {"path": "/other/ptxas"},
            {"resolved_path": "/usr/local/cuda-13.1/bin/ptxas"},
            {"sha256": "0" * 64},
            {"version_output": "Cuda compilation tools, release 13.1, V13.1.80\n"},
            {"version_output": "V13.0.88\nV13.1.80\n"},
            {"version_output": "V13.0.880\n"},
            {"version_output": None},
            {
                "path": "/usr/local/lib/python3.12/dist-packages/triton/backends/nvidia/bin/ptxas-blackwell",
                "resolved_path": "/usr/local/lib/python3.12/dist-packages/triton/backends/nvidia/bin/ptxas-blackwell",
                "sha256": "39c5a1275fd0809d5f1f009497f3f78fd5e7c7450361e6902ecfdb8b42780b07",
                "version_output": "Cuda compilation tools, release 13.1, V13.1.80\n",
            },
        ):
            with self.subTest(changed=changed), self.assertRaises(RuntimeError):
                probe.assembler_evidence(**{**observed, **changed})

    def test_accepts_measurement_not_parity_and_only_five_resident_operands(self):
        package = package_metadata()
        before = copy.deepcopy(package)
        with tempfile.TemporaryDirectory() as directory:
            paths, documents = receipts(Path(directory), package)
            selected, payloads, binding = admit(package, paths, documents)
        self.assertEqual(
            list(selected), ["rope", "q_gamma", "kv_gamma", "k_weight", "k_bias"]
        )
        self.assertEqual(
            {key: len(value) for key, value in payloads.items()},
            {"qkv_output": 5248, "kw_output": 320},
        )
        self.assertEqual(
            binding["norm_output_sha256"], hashlib.sha256(bytes(12288)).hexdigest()
        )
        self.assertEqual(package, before)

    def test_rejects_root_profile_norm_and_incomplete_measurement(self):
        for mutate in (
            lambda d: d["kw"].update(expected_model_root_sha256="c" * 64),
            lambda d: d["kw"]["worker_reference_profile"].update(fixture=False),
            lambda d: d["kw"].update(measurement_completed=False),
            lambda d: d["kw"].update(worker_execution_completed=1),
            lambda d: d["kw"]["package_reads"]["embedding"].update(
                view_relative_offset=0
            ),
            lambda d: d["kw"]["raw_artifacts"]["norm_output"].update(sha256="c" * 64),
        ):
            with (
                self.subTest(mutate=mutate),
                tempfile.TemporaryDirectory() as directory,
            ):
                package = package_metadata()
                paths, documents = receipts(Path(directory), package)
                mutate(documents)
                with self.assertRaises(RuntimeError):
                    admit(package, paths, documents)

    def test_rejects_wrong_resident_or_plan_binding(self):
        for mutate in (
            lambda p: p["views"][-1].update(dtype="bf16"),
            lambda p: p["views"][-5].update(shape=[64, 128]),
            lambda p: p["views"].append(copy.deepcopy(p["views"][-1])),
            lambda p: p["plan"]["nodes"][-1].update(resident_views=[]),
            lambda p: p["plan"]["nodes"][-1].update(workspace_bytes=256),
            lambda p: p["plan"]["buffers"][-1].update(element_strides=[132, 1, 1]),
        ):
            with (
                self.subTest(mutate=mutate),
                tempfile.TemporaryDirectory() as directory,
            ):
                package = package_metadata()
                paths, documents = receipts(Path(directory), package)
                mutate(package)
                with self.assertRaises(RuntimeError):
                    admit(package, paths, documents)

    def test_compiler_abi_removes_constexpr_and_records_two_null_scratch_arguments(
        self,
    ):
        kernel, arguments, bindings = compiled_fixture()
        result = probe.compiled_kernel_evidence(
            kernel, arguments, bindings, (4, 1), False
        )
        self.assertEqual(len(result["ordered_signature"]), 51)
        self.assertEqual(len(result["driver_parameters"]), 37)
        self.assertEqual(
            [row["name"] for row in result["driver_parameters"][-2:]],
            ["global_scratch", "profile_scratch"],
        )
        self.assertTrue(
            all(row["value"] is None for row in result["driver_parameters"][-2:])
        )
        self.assertEqual(result["grid"], [4, 1, 1])
        self.assertEqual(result["shared_memory_bytes"], 16)
        self.assertEqual(len(result["attrs"]), 48)
        self.assertEqual(
            [row["index"][0] for row in result["attrs"] if row["value"] == []],
            [7, 8, 13, 18, 24, 25, 28, 33, 37, 41, 42, 43, 46, 47, 48, 49, 50],
        )

    def test_compiler_rejects_implicit_scratch_or_open_parameter_contract(self):
        for mutate in (
            lambda k, a, b: setattr(k.metadata, "global_scratch_size", 16),
            lambda k, a, b: setattr(k.metadata, "profile_scratch_size", 16),
            lambda k, a, b: k.src.signature.update(q_c_ptr="*fp32"),
            lambda k, a, b: k.src.constants.update({(50,): True}),
            lambda k, a, b: k.src.fn.arg_names.reverse(),
            lambda k, a, b: b.pop("mla_cache_ds_rope_ptr"),
            lambda k, a, b: a.update(index_k_layer_norm_eps=1e-5),
            lambda k, a, b: k.asm.update(
                ptx=k.asm["ptx"].replace(
                    ".param .u64 .ptr .global .align 1 _fused_norm_rope_kernel_param_36",
                    ".param .u32 _fused_norm_rope_kernel_param_36",
                )
            ),
            lambda k, a, b: k.src.attrs.update({(0,): [("tt.divisibility", 32)]}),
            lambda k, a, b: a.update(q_c_ptr=b["kv_ptr"]),
        ):
            with self.subTest(mutate=mutate):
                kernel, arguments, bindings = compiled_fixture()
                mutate(kernel, arguments, bindings)
                with self.assertRaises(RuntimeError):
                    probe.compiled_kernel_evidence(
                        kernel, arguments, bindings, (4, 1), False
                    )

    def test_attrs_failure_reports_only_actual_and_expected_compiler_attrs(self):
        kernel, arguments, bindings = compiled_fixture()
        kernel.src.attrs[(0,)] = [("tt.divisibility", 32)]
        with self.assertRaisesRegex(RuntimeError, "compiler alignment attrs") as error:
            probe.compiled_kernel_evidence(kernel, arguments, bindings, (4, 1), False)
        diagnostic = json.loads(str(error.exception).partition(": ")[2])
        self.assertEqual(set(diagnostic), {"actual", "expected"})
        self.assertEqual(
            diagnostic["actual"][0], {"index": [0], "value": [["tt.divisibility", 32]]}
        )
        self.assertEqual(
            diagnostic["expected"][0],
            {"index": [0], "value": [["tt.divisibility", 16]]},
        )
        self.assertNotIn("device_pointer", str(error.exception))
        self.assertNotIn("cuda:0", str(error.exception))

    def test_compiler_attrs_require_all_48_exact_keys_and_values(self):
        for mutate in (
            lambda k, a: k.src.attrs.pop((7,)),
            lambda k, a: k.src.attrs.pop((33,)),
            lambda k, a: k.src.attrs.update({(4,): []}),
            lambda k, a: k.src.attrs.update({(12,): []}),
            lambda k, a: k.src.attrs.update({(23,): []}),
            lambda k, a: k.src.attrs.update({(51,): []}),
            lambda k, a: k.src.attrs.update({(33,): [("tt.divisibility", 16)]}),
            lambda k, a: k.src.attrs.update({(7,): [("tt.divisibility", 16)]}),
            lambda k, a: k.src.attrs.update({(0,): []}),
            lambda k, a: k.src.attrs.update({(0,): [("tt.divisibility", 16.0)]}),
            lambda k, a: (
                setattr(a["pos_ptr"], "data_ptr", lambda: 0x10008),
                k.src.attrs.pop((0,)),
            ),
        ):
            with self.subTest(mutate=mutate):
                kernel, arguments, bindings = compiled_fixture()
                mutate(kernel, arguments)
                with self.assertRaises(RuntimeError):
                    probe.compiled_kernel_evidence(
                        kernel, arguments, bindings, (4, 1), False
                    )

    def test_ptx_requires_observed_pointer_scalar_and_parameter_name_contract(self):
        for old, new in (
            (".u64 .ptr .global .align 1", ".u64"),
            (".u64 .ptr .global .align 1", ".b64 .ptr .global .align 1"),
            (".ptr .global", ".ptr .const"),
            (".ptr .global", ".ptr .local"),
            (".align 1 ", ".align 16 "),
            (
                ".f32 _fused_norm_rope_kernel_param_4",
                ".u32 _fused_norm_rope_kernel_param_4",
            ),
            (
                ".u32 _fused_norm_rope_kernel_param_2",
                ".f32 _fused_norm_rope_kernel_param_2",
            ),
            ("_fused_norm_rope_kernel_param_35", "_fused_norm_rope_kernel_param_36"),
            ("_fused_norm_rope_kernel_param_0", "other_kernel_param_0"),
        ):
            with self.subTest(old=old, new=new):
                kernel, arguments, bindings = compiled_fixture()
                kernel.asm["ptx"] = kernel.asm["ptx"].replace(old, new)
                with self.assertRaisesRegex(RuntimeError, "PTX parameter"):
                    probe.compiled_kernel_evidence(
                        kernel, arguments, bindings, (4, 1), False
                    )

    def test_compiler_requires_observed_shared_memory_ptx_version_and_threads(self):
        for mutate in (
            lambda k: (
                setattr(k.metadata, "shared", 0),
                setattr(k, "packed_metadata", (4, 1, 0)),
            ),
            lambda k: (
                setattr(k.metadata, "shared", 32),
                setattr(k, "packed_metadata", (4, 1, 32)),
            ),
            lambda k: k.asm.update(
                ptx=k.asm["ptx"].replace(".version 9.0", ".version 9.1")
            ),
            lambda k: k.asm.update(
                ptx=k.asm["ptx"].replace(".reqntid 128", ".reqntid 64")
            ),
            lambda k: k.asm.update(ptx=k.asm["ptx"].replace(".reqntid 128", "")),
            lambda k: k.asm.update(
                ptx=k.asm["ptx"].replace(".address_size 64", ".address_size 32")
            ),
        ):
            with self.subTest(mutate=mutate):
                kernel, arguments, bindings = compiled_fixture()
                mutate(kernel)
                with self.assertRaises(RuntimeError):
                    probe.compiled_kernel_evidence(
                        kernel, arguments, bindings, (4, 1), False
                    )

    def test_rejects_changed_bytes_traversal_symlink_and_fifo_before_read(self):
        for kind in ("bytes", "traversal", "symlink", "fifo"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                package = package_metadata()
                paths, documents = receipts(Path(directory), package)
                raw = paths["kw"].parent / "kw_output.bin"
                if kind == "bytes":
                    raw.write_bytes(bytes(318))
                elif kind == "traversal":
                    documents["kw"]["raw_artifacts"]["kw_output"]["file"] = (
                        "../kw/kw_output.bin"
                    )
                else:
                    raw.unlink()
                    if kind == "symlink":
                        raw.symlink_to(paths["qkv"].parent / "qkv_output.bin")
                    else:
                        os.mkfifo(raw)
                with self.assertRaises(RuntimeError):
                    admit(package, paths, documents)

    def test_external_receipt_digest_is_not_self_attested(self):
        with tempfile.TemporaryDirectory() as directory:
            package = package_metadata()
            paths, documents = receipts(Path(directory), package)
            admit(package, paths, documents)
            with self.assertRaisesRegex(RuntimeError, "external receipt SHA"):
                probe.measurement_inputs(
                    package, ROOT_SHA, paths["qkv"], "c" * 64, paths["kw"], "d" * 64
                )

    def test_failed_worker_never_publishes_success_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve() / "capture"
            args = SimpleNamespace(
                output=output,
                **{
                    name: output.parent for name in probe._PATH_ARGS if name != "output"
                },
                **{name: ROOT_SHA for name in probe._SHA_ARGS},
            )
            with (
                patch.object(
                    probe.subprocess, "run", return_value=SimpleNamespace(returncode=1)
                ) as run,
                self.assertRaisesRegex(RuntimeError, "worker failed"),
            ):
                probe._parent(args)
            self.assertFalse(output.exists())
            self.assertEqual(run.call_args.kwargs["timeout"], 300)
            failures = list(output.parent.glob(".capture-*/failure.json"))
            self.assertEqual(len(failures), 1)
            self.assertFalse(
                json.loads(failures[0].read_bytes())["measurement_completed"]
            )

    def test_cli_invalid_external_hash_never_imports_torch_or_creates_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "capture"
            command = [sys.executable, str(Path(probe.__file__))]
            for name in probe._PATH_ARGS:
                command.extend(
                    [
                        "--" + name.replace("_", "-"),
                        str(output if name == "output" else directory),
                    ]
                )
            for name in probe._SHA_ARGS:
                command.extend(["--" + name.replace("_", "-"), "invalid"])
            result = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("external", json.loads(result.stdout)["error"])
            self.assertNotIn("torch", result.stderr)
            self.assertFalse(output.exists())

    def test_post_rename_publish_failure_leaves_no_accepted_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve() / "capture"
            args = SimpleNamespace(
                output=output,
                **{
                    name: output.parent for name in probe._PATH_ARGS if name != "output"
                },
                **{name: ROOT_SHA for name in probe._SHA_ARGS},
            )

            def worker(command, **_):
                staging = Path(command[command.index("--output") + 1])
                (staging / "host-fixture.bin").write_bytes(b"host protocol only")
                probe.common._json(
                    staging / "worker.json",
                    {
                        "worker_execution_completed": True,
                        "measurement_completed": False,
                        "artifacts": {
                            "fixture": probe.aot.artifact_receipt(
                                "fixture", "host-fixture.bin", staging
                            )
                        },
                    },
                )
                return SimpleNamespace(returncode=0)

            original_fsync = os.fsync
            injected = []

            def fsync(descriptor):
                if (
                    not injected
                    and output.exists()
                    and os.fstat(descriptor).st_ino == output.parent.stat().st_ino
                ):
                    injected.append(True)
                    raise OSError("host post-rename parent fsync fault")
                return original_fsync(descriptor)

            with (
                patch.object(probe.subprocess, "run", side_effect=worker),
                patch.object(probe.aot.os, "fsync", side_effect=fsync),
                self.assertRaises(OSError),
            ):
                probe._parent(args)
            self.assertEqual(injected, [True])
            marker = output / "measurement.json"
            self.assertFalse(
                marker.exists()
                and json.loads(marker.read_bytes())["measurement_completed"]
            )


if __name__ == "__main__":
    unittest.main()
