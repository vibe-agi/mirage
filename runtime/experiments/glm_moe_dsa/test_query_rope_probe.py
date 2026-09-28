"""Host protocol tests only; no Torch, CUDA, or numerical implementation."""

import inspect
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import query_rope_probe as probe
from test_latent_bmm_probe import tensor


def boundary():
    events = []
    values = {
        "positions": tensor((1,), (1,)),
        "q_pe": tensor((1, 64, 64), (16384, 256, 1), offset=192),
        "rope": tensor((128, 64), (64, 1)),
        "index_q": tensor((1, 32, 128), (4096, 128, 1)),
        "ql_nope": tensor((1, 64, 512), (512, 512, 1)),
        "q_scale": tensor((), ()),
        "weights": tensor((1, 32), (160, 1)),
        "q_pe_out": tensor((1, 64, 64), (4096, 64, 1)),
        "index_fp8": tensor((1, 32, 128), (4096, 128, 1)),
        "weights_out": tensor((1, 32), (32, 1)),
        "query": tensor((1, 64, 576), (36864, 576, 1)),
    }
    for name, dtype, width in (
        ("positions", "torch.int64", 8),
        ("q_scale", "torch.float32", 4),
        ("index_fp8", "torch.float8_e4m3fn", 1),
        ("weights_out", "torch.float32", 4),
    ):
        value = values[name]
        value.dtype = dtype
        value.element_size = lambda width=width: width
        value.untyped_storage().nbytes = lambda value=value, width=width: (
            (1 + sum((n - 1) * s for n, s in zip(value.shape, value.stride()))) * width
        )

    def cat(*args, **kwargs):
        events.append(("cat", args, kwargs))
        values["query"].marker = "actual-cat"
        return values["query"]

    torch = SimpleNamespace(cat=cat, cuda=SimpleNamespace(synchronize=lambda: None))

    class FlashInferMLASparseSM120Impl:
        supports_quant_query_input = False
        supports_dense_mha_prefill = False
        num_heads = 64
        kv_lora_rank = 512
        qk_nope_head_dim = 192
        qk_rope_head_dim = 64
        kernel_qk_rope_head_dim = 64
        rope_pad = 0
        kv_cache_dtype = "fp8_ds_mla"

        def forward_mqa(self, q):
            return torch.cat(q, dim=-1)

    FlashInferMLASparseSM120Impl.__module__ = (
        "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120"
    )
    attention = SimpleNamespace(impl=FlashInferMLASparseSM120Impl(), _fp8_query=False)
    arguments = dict.fromkeys(probe.ARGUMENT_NAMES, 0)
    arguments.update(
        pos_ptr=values["positions"],
        q_pe_ptr=values["q_pe"],
        q_pe_stride0=16384,
        q_pe_stride1=256,
        NUM_Q_HEADS=64,
        q_pe_cos_sin_ptr=values["rope"],
        q_pe_cos_sin_stride=64,
        Q_PE_HALF_ROT_DIM=32,
        index_q_ptr=values["index_q"],
        index_q_stride0=4096,
        index_q_stride1=128,
        NUM_INDEX_Q_HEADS=32,
        index_q_cos_sin_ptr=values["rope"],
        index_q_cos_sin_stride=64,
        INDEX_Q_HALF_ROT_DIM=32,
        index_q_fp8_ptr=values["index_fp8"],
        index_q_fp8_stride0=4096,
        index_q_fp8_stride1=128,
        INDEX_Q_HEAD_DIM=128,
        ql_nope_ptr=values["ql_nope"],
        ql_nope_stride0=512,
        ql_nope_stride1=512,
        mqa_q_fp8_ptr=values["q_pe_out"],
        mqa_q_fp8_stride0=4096,
        mqa_q_fp8_stride1=64,
        q_scale_ptr=values["q_scale"],
        QL_NOPE_DIM=512,
        QL_NOPE_BLOCK=512,
        q_pe_out_ptr=values["q_pe_out"],
        q_pe_out_stride0=4096,
        q_pe_out_stride1=64,
        index_weights_ptr=values["weights"],
        index_weights_stride=160,
        index_weights_softmax_scale=128**-0.5,
        index_weights_head_scale=32**-0.5,
        index_weights_out_ptr=values["weights_out"],
        index_weights_out_stride=32,
        HAS_INDEXER=True,
        INDEX_ROPE_INTERLEAVE=True,
        QUANTIZE_MQA=False,
        USE_PDL=False,
    )

    def _fused_q_kernel():
        pass

    _fused_q_kernel.__signature__ = inspect.Signature(
        [
            inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for name in probe.ARGUMENT_NAMES
        ]
    )

    def run(*args, **kwargs):
        events.append(("run", args, kwargs))
        for name in ("q_pe_out", "index_fp8", "weights_out"):
            values[name].marker = "actual-kernel"
        return SimpleNamespace(name="_fused_q_kernel")

    kernels = SimpleNamespace(
        _fused_q_kernel=SimpleNamespace(fn=_fused_q_kernel, run=run)
    )

    def capture(role, value):
        return {"role": role, "marker": value.marker}

    return torch, kernels, attention, capture, events, values, arguments


def compiled_fixture(arguments):
    """Non-executable compiler protocol fixture; no GPU result is represented."""
    constants = {
        "NUM_Q_HEADS",
        "Q_PE_HALF_ROT_DIM",
        "NUM_INDEX_Q_HEADS",
        "INDEX_Q_HALF_ROT_DIM",
        "INDEX_Q_HEAD_DIM",
        "QL_NOPE_DIM",
        "QL_NOPE_BLOCK",
        "HAS_INDEXER",
        "INDEX_ROPE_INTERLEAVE",
        "QUANTIZE_MQA",
        "USE_PDL",
    }
    signature = {}
    declarations = []
    constant_values = {}
    for index, (name, value) in enumerate(arguments.items()):
        if name in constants:
            signature[name] = "constexpr"
            constant_values[(index,)] = value
        elif name.endswith("_ptr"):
            signature[name] = (
                "*"
                + {
                    "torch.int64": "i64",
                    "torch.bfloat16": "bf16",
                    "torch.float32": "fp32",
                    "torch.float8_e4m3fn": "fp8e4nv",
                }[value.dtype]
            )
            declarations.append(".param .u64 .ptr .global .align 1")
        else:
            signature[name] = "fp32" if type(value) is float else "i32"
            declarations.append(
                ".param .f32" if type(value) is float else ".param .u32"
            )
    declarations += [".param .u64 .ptr .global .align 1"] * 2
    parameters = ",\n".join(
        f"{value} _fused_q_kernel_param_{index}"
        for index, value in enumerate(declarations)
    )
    metadata = namedtuple(
        "Metadata",
        "name target num_warps num_ctas shared launch_pdl global_scratch_size profile_scratch_size",
    )
    return SimpleNamespace(
        name="_fused_q_kernel",
        hash="host-only-compiled-key",
        src=SimpleNamespace(
            fn=SimpleNamespace(arg_names=list(arguments)),
            signature=signature,
            constants=constant_values,
            attrs={},
        ),
        metadata=metadata(
            "_fused_q_kernel",
            SimpleNamespace(backend="cuda", arch=121, warp_size=32),
            1,
            1,
            48,
            False,
            0,
            0,
        ),
        packed_metadata=(1, 1, 48),
        asm={
            "cubin": b"\x7fELFhost-protocol-only",
            "ptx": ".version 9.0\n.target sm_121a\n.address_size 64\n"
            f".visible .entry _fused_q_kernel(\n{parameters}\n)\n.reqntid 32\n{{ret;}}",
        },
    )


def worker_files(command, **kwargs):
    """A successful child protocol, explicitly not real numerical evidence."""
    output = Path(command[command.index("--output") + 1])
    *_, values, _ = boundary()
    captures, artifacts = {}, {}
    selected = {
        "positions": "positions",
        "q_pe": "q_pe",
        "q_rope_table": "rope",
        "index_q": "index_q",
        "index_rope_table": "rope",
        "ql_nope": "ql_nope",
        "q_scale": "q_scale",
        "index_weights": "weights",
        "q_pe_out": "q_pe_out",
        "index_q_fp8": "index_fp8",
        "adjusted_weights": "weights_out",
        "concat_ql_nope": "ql_nope",
        "concat_q_pe": "q_pe_out",
        "query": "query",
    }
    for role, key in selected.items():
        value = values[key]
        metadata = probe.layer_probe._tensor(value)
        logical_bytes = value.element_size()
        for size in value.shape:
            logical_bytes *= size
        for form, size in (
            ("logical", logical_bytes),
            ("storage", metadata["storage_bytes"]),
        ):
            name = role + "." + form
            (output / (name + ".bin")).write_bytes(bytes(size))
            artifacts[name] = probe.aot.artifact_receipt(name, name + ".bin", output)
        captures[role] = {
            "tensor": metadata,
            "logical": role + ".logical",
            "storage": role + ".storage",
        }
    for role, name in probe.ARTIFACT_FILES.items():
        (output / name).write_bytes(b"host protocol only")
        artifacts[role] = probe.aot.artifact_receipt(role, name, output)
    probe.common._json(
        output / "worker.json",
        {
            "worker_execution_completed": True,
            "measurement_completed": False,
            "parity_verified": False,
            "full_layer_qualified": False,
            "full_model": False,
            "unhooked_chain": False,
            "aot_bundle": False,
            "attention_patch_qualification": "pending",
            "backend_geometry": {
                "num_heads": 64,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 192,
                "qk_rope_head_dim": 64,
                "kernel_qk_rope_head_dim": 64,
                "rope_pad": 0,
                "kv_cache_dtype": "fp8_ds_mla",
                "supports_dense_mha_prefill": False,
                "supports_quant_query_input": False,
            },
            "kernel_calls": 1,
            "concat_calls": 1,
            "layer_id": 0,
            "token_id": 42,
            "position": 0,
            "max_positions": 128,
            "block_size": 64,
            "artifacts": artifacts,
            "captures": captures,
            "probe_source_sha256": probe.aot.file_sha256(Path(probe.__file__)),
            "helper_source_sha256": probe.HELPERS,
        },
    )
    return SimpleNamespace(returncode=0)


class QueryRopeProbeTest(unittest.TestCase):
    def test_backend_padding_or_geometry_drift_cannot_publish_an_unchanged_concat(self):
        for phase, field, value in (
            ("entry", "rope_pad", 64),
            ("entry", "qk_rope_head_dim", 0),
            ("entry", "kernel_qk_rope_head_dim", 128),
            ("entry", "supports_dense_mha_prefill", True),
            ("cat", "rope_pad", 64),
            ("exit", "rope_pad", 64),
        ):
            with self.subTest(phase=phase, field=field):
                torch, kernels, attention, capture, events, values, arguments = (
                    boundary()
                )
                original_run, original_cat = kernels._fused_q_kernel.run, torch.cat
                if phase == "entry":
                    setattr(attention.impl, field, value)
                with (
                    self.assertRaisesRegex(RuntimeError, "backend geometry"),
                    probe.observe_query_rope(torch, kernels, attention, capture),
                ):
                    kernels._fused_q_kernel.run(
                        **arguments, grid=(3, 1, 32), launch_pdl=False, num_warps=1
                    )
                    if phase == "cat":
                        setattr(attention.impl, field, value)
                    attention.impl.forward_mqa((values["ql_nope"], values["q_pe_out"]))
                    if phase == "exit":
                        setattr(attention.impl, field, value)
                self.assertIs(kernels._fused_q_kernel.run, original_run)
                self.assertIs(torch.cat, original_cat)
                if phase == "entry":
                    self.assertFalse(events)

    def test_source_reconciliation_requires_the_complete_bound_row_and_both_hashes(
        self,
    ):
        row = {
            "path": "vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py",
            "expected_bytes": 5660,
            "expected_sha256": "dad776336da92d0a7f65cf1b6f1f53221a35e2c1236045057a8e963a36614808",
            "observed_bytes": 7159,
            "observed_sha256": "d665ef2109b0183d48e3541ecd24e9fa8e1dc3e410983bc29b8d997af9d7cd01",
            "reason": "adds-valid-topk-length-empty-row-and-no-dense-prefill-handling",
            "status": "allowed-mismatch",
        }
        for damage in (
            None,
            "installed-hash",
            "upstream-hash",
            "bytes",
            "reason",
            "status",
            "extra-row-key",
            "duplicate",
            "missing",
        ):
            with self.subTest(damage=damage):
                binding = {"python_source": {"files": [dict(row)]}}
                upstream = {"bytes": 5660, "sha256": row["expected_sha256"]}
                installed = {"bytes": 7159, "sha256": row["observed_sha256"]}
                selected = binding["python_source"]["files"][0]
                if damage == "installed-hash":
                    installed["sha256"] = "0" * 64
                elif damage == "upstream-hash":
                    upstream["sha256"] = installed["sha256"]
                elif damage == "bytes":
                    installed["bytes"] = 5660
                elif damage in ("reason", "status", "extra-row-key"):
                    selected[damage] = "unreviewed"
                elif damage == "duplicate":
                    binding["python_source"]["files"].append(dict(row))
                elif damage == "missing":
                    binding["python_source"]["files"].clear()
                if damage is None:
                    evidence = probe.backend_source_evidence(
                        binding, upstream, installed
                    )
                    self.assertEqual(evidence["binding_row"], row)
                    self.assertEqual(
                        evidence["attention_patch_qualification"], "pending"
                    )
                    self.assertFalse(evidence["numerical_approval"])
                    self.assertEqual(evidence["upstream"], upstream)
                    self.assertEqual(evidence["installed"], installed)
                else:
                    with self.assertRaises(RuntimeError):
                        probe.backend_source_evidence(binding, upstream, installed)

    def test_scalar_raw_capture_flattens_only_the_cpu_view_before_dtype_view(self):
        events = []
        raw = struct.pack("<f", 1.0)

        class Scalar:
            shape = ()

            def reshape(self, size):
                events.append(("reshape", size))
                return SimpleNamespace(
                    view=lambda dtype: (
                        events.append(("view", dtype))
                        or SimpleNamespace(
                            numpy=lambda: SimpleNamespace(tobytes=lambda: raw)
                        )
                    )
                )

            def view(self, dtype):
                raise RuntimeError("0D dtype view cannot change element width")

        scalar = Scalar()
        self.assertEqual(
            probe._logical_bytes(scalar, SimpleNamespace(uint8="uint8")), raw
        )
        self.assertEqual(events, [("reshape", -1), ("view", "uint8")])
        self.assertEqual(scalar.shape, ())

    def test_worker_admits_official_metadata_before_importing_torch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}")
            args = SimpleNamespace(
                model_root=root,
                vllm_source=root,
                image_binding=root / "binding",
                output=root / "output",
            )
            with (
                patch.dict(sys.modules, {"torch": None}),
                self.assertRaisesRegex(RuntimeError, "official"),
            ):
                probe._worker(args)
            self.assertFalse(args.output.exists())

    def test_publish_requires_exact_retained_bytes_hashes_and_does_not_upgrade_scope(
        self,
    ):
        for damage in (
            None,
            "hash",
            "path",
            "query_bytes",
            "calls",
            "source-diff",
            "qualification",
            "geometry",
        ):
            with (
                self.subTest(damage=damage),
                tempfile.TemporaryDirectory() as directory,
            ):
                args = SimpleNamespace(
                    output=Path(directory) / "new",
                    model_root=Path(directory),
                    vllm_source=Path(directory),
                    image_binding=Path(directory) / "binding",
                )

                def child(command, *, damage=damage, **kwargs):
                    result = worker_files(command, **kwargs)
                    staging = Path(command[command.index("--output") + 1])
                    path = staging / "worker.json"
                    receipt = json.loads(path.read_text())
                    if damage == "hash":
                        (staging / "query.logical.bin").write_bytes(b"wrong")
                    if damage == "path":
                        receipt["artifacts"]["query.logical"]["file"] = "../escape"
                    if damage == "query_bytes":
                        receipt["captures"]["query"]["tensor"]["shape"] = [1, 64, 64]
                    if damage == "calls":
                        receipt["kernel_calls"] = 0
                    if damage == "source-diff":
                        (staging / "sm120-backend-source.diff").write_bytes(b"changed")
                    if damage == "qualification":
                        receipt["attention_patch_qualification"] = "accepted"
                    if damage == "geometry":
                        receipt["backend_geometry"]["rope_pad"] = 64
                    probe.common._json(path, receipt)
                    return result

                with patch.object(probe.subprocess, "run", side_effect=child):
                    if damage is None:
                        probe._parent(args)
                    else:
                        with self.assertRaises(RuntimeError):
                            probe._parent(args)
                self.assertEqual(args.output.exists(), damage is None)
                if damage is None:
                    receipt = json.loads((args.output / "measurement.json").read_text())
                    self.assertTrue(receipt["measurement_completed"])
                    self.assertFalse(receipt["full_layer_qualified"])
                    self.assertFalse(receipt["parity_verified"])
                    self.assertEqual(
                        receipt["artifacts"]["query.logical"]["bytes"], 73728
                    )

    def test_failed_child_retains_failure_and_never_publishes(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                output=Path(directory) / "new",
                model_root=Path(directory),
                vllm_source=Path(directory),
                image_binding=Path(directory) / "binding",
            )
            with (
                patch.dict(
                    probe.os.environ,
                    {"CUBLASLT_LOG_LEVEL": "5", "CUBLASLT_WORKSPACE_SIZE": "123"},
                    clear=True,
                ),
                patch.object(
                    probe.subprocess, "run", return_value=SimpleNamespace(returncode=7)
                ) as run,
                self.assertRaisesRegex(RuntimeError, "worker failed"),
            ):
                probe._parent(args)
            self.assertFalse(args.output.exists())
            failures = list(Path(directory).glob(".new-*/failure.json"))
            self.assertEqual(len(failures), 1)
            self.assertFalse(
                json.loads(failures[0].read_text())["measurement_completed"]
            )
            self.assertNotIn("CUBLASLT_LOG_LEVEL", run.call_args.kwargs["env"])
            self.assertEqual(
                run.call_args.kwargs["env"]["CUBLASLT_WORKSPACE_SIZE"], "123"
            )
            self.assertGreater(run.call_args.kwargs["timeout"], 0)

    def test_cli_rejects_unpinned_metadata_before_torch_or_output_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}")
            command = [
                sys.executable,
                str(Path(probe.__file__)),
                "--model-root",
                str(root),
                "--vllm-source",
                str(root),
                "--image-binding",
                str(root / "binding"),
                "--output",
                str(root / "new"),
            ]
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=15, check=False
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("official", result.stdout)
            self.assertNotIn("torch", result.stderr)
            self.assertFalse((root / "new").exists())

    def test_compiler_evidence_derives_query_grid_block_and_actual_shared_memory(self):
        *_, arguments = boundary()
        compiled = compiled_fixture(arguments)
        evidence = probe.compiled_kernel_evidence(
            compiled,
            arguments,
            {"grid": (3, 1, 32), "launch_pdl": False, "num_warps": 1},
        )
        self.assertEqual(evidence["grid"], [3, 1, 32])
        self.assertEqual(evidence["block"], [32, 1, 1])
        self.assertEqual(evidence["shared_memory_bytes"], 48)
        self.assertEqual(len(evidence["driver_parameters"]), 32)
        self.assertEqual(
            evidence["implicit_scratch_bytes"], {"global": 0, "profile": 0}
        )

    def test_compiler_rejects_changed_ptx_abi_or_unclosed_implicit_scratch(self):
        for damage in (
            "ptx-type",
            "ptx-count",
            "grid",
            "global-scratch",
            "profile-scratch",
        ):
            with self.subTest(damage=damage):
                *_, arguments = boundary()
                compiled = compiled_fixture(arguments)
                launch = {"grid": (3, 1, 32), "launch_pdl": False, "num_warps": 1}
                if damage == "ptx-type":
                    compiled.asm["ptx"] = compiled.asm["ptx"].replace(
                        ".param .f32", ".param .u32", 1
                    )
                elif damage == "ptx-count":
                    compiled.asm["ptx"] = compiled.asm["ptx"].replace(
                        ",\n.param .u64 .ptr .global .align 1 _fused_q_kernel_param_31",
                        "",
                    )
                elif damage == "grid":
                    launch["grid"] = (4, 1, 1)
                else:
                    compiled.metadata = compiled.metadata._replace(
                        **{damage.replace("-", "_") + "_size": 64}
                    )
                with self.assertRaises(RuntimeError):
                    probe.compiled_kernel_evidence(compiled, arguments, launch)

    def test_wrong_provider_or_branch_is_rejected_before_installing_hooks(self):
        for mode in ("provider", "quantized", "indexer"):
            with self.subTest(mode=mode):
                torch, kernels, attention, capture, events, values, arguments = (
                    boundary()
                )
                original_run, original_cat = kernels._fused_q_kernel.run, torch.cat
                if mode == "provider":
                    type(attention.impl).__module__ = "unreviewed.backend"
                elif mode == "quantized":
                    attention._fp8_query = True
                else:
                    arguments["HAS_INDEXER"] = False
                with (
                    self.assertRaisesRegex(RuntimeError, "provider|branch|HAS_INDEXER"),
                    probe.observe_query_rope(torch, kernels, attention, capture),
                ):
                    kernels._fused_q_kernel.run(
                        **arguments, grid=(3, 1, 32), launch_pdl=False, num_warps=1
                    )
                    attention.impl.forward_mqa((values["ql_nope"], values["q_pe_out"]))
                self.assertFalse(events)
                self.assertIs(kernels._fused_q_kernel.run, original_run)
                self.assertIs(torch.cat, original_cat)

    def test_zero_duplicate_and_native_exception_restore_both_hooks(self):
        for mode in (
            "zero",
            "duplicate",
            "exception",
            "no-concat",
            "concat-duplicate",
            "concat-exception",
        ):
            with self.subTest(mode=mode):
                torch, kernels, attention, capture, _, values, arguments = boundary()
                if mode in ("exception", "concat-exception"):

                    def failing(*args, **kwargs):
                        raise RuntimeError("native failure")

                    if mode == "exception":
                        kernels._fused_q_kernel.run = failing
                    else:
                        torch.cat = failing
                original_run, original_cat = kernels._fused_q_kernel.run, torch.cat
                with (
                    self.assertRaises(RuntimeError),
                    probe.observe_query_rope(torch, kernels, attention, capture),
                ):
                    if mode != "zero":
                        kernels._fused_q_kernel.run(
                            **arguments, grid=(3, 1, 32), launch_pdl=False, num_warps=1
                        )
                    if mode == "duplicate":
                        kernels._fused_q_kernel.run(
                            **arguments, grid=(3, 1, 32), launch_pdl=False, num_warps=1
                        )
                    if mode.startswith("concat-"):
                        attention.impl.forward_mqa(
                            (values["ql_nope"], values["q_pe_out"])
                        )
                        attention.impl.forward_mqa(
                            (values["ql_nope"], values["q_pe_out"])
                        )
                self.assertIs(kernels._fused_q_kernel.run, original_run)
                self.assertIs(torch.cat, original_cat)

    def test_observes_original_kernel_and_backend_concat_before_later_overwrite(self):
        torch, kernels, attention, capture, events, values, arguments = boundary()
        original_run, original_cat = kernels._fused_q_kernel.run, torch.cat
        with probe.observe_query_rope(torch, kernels, attention, capture) as observed:
            compiled = kernels._fused_q_kernel.run(
                **arguments, grid=(3, 1, 32), launch_pdl=False, num_warps=1
            )
            result = attention.impl.forward_mqa((values["ql_nope"], values["q_pe_out"]))
            result.marker = "later-overwrite"
        self.assertIs(kernels._fused_q_kernel.run, original_run)
        self.assertIs(torch.cat, original_cat)
        self.assertIs(observed["compiled"], compiled)
        self.assertEqual([row[0] for row in events], ["run", "cat"])
        self.assertEqual(observed["outputs"]["query"]["marker"], "actual-cat")
        self.assertEqual(observed["outputs"]["q_pe_out"]["marker"], "actual-kernel")
        self.assertIs(result, values["query"])


if __name__ == "__main__":
    unittest.main()
