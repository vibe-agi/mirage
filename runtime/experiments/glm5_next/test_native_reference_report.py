from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import native_reference_report as report


def _digest(index: int) -> str:
    return hashlib.sha256(f"fixture-{index}".encode()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


class NativeReferenceReportTest(unittest.TestCase):
    def _fixture(self, root: Path) -> dict[str, Path]:
        inventory_path = root / "inventory.json"
        probe_path = root / "probe.json"
        agreement_path = root / "agreement.json"
        mapped_path = root / "mapped.sha256"
        jit_path = root / "jit.sha256"
        log_path = root / "reference.log"

        operations = []
        for binding in report.OPERATION_BINDINGS:
            operations.append(
                {
                    "kernel_id": binding.kernel_id,
                    "count": 1,
                    "storage_operands": [],
                    "input": "input",
                    "accumulation": "F32",
                    "output": "output",
                    "kv_behavior": "none",
                    "workspace_upper_bytes": 0,
                }
            )
        inventory = {
            "status": "accounting-and-single-token-reference-complete-prompt-suite-pending",
            "model": {"model_id": "fixture/model", "revision": "revision"},
            "topology": {
                "hidden_size": 4096,
                "selected_acceptance_positions": 128,
                "mlp": {
                    "experts_per_token": 8,
                    "routed_experts_per_layer": 288,
                    "expert_intermediate_size": 2048,
                },
                "mhc": {"residual_streams": 4},
            },
            "acceptance_memory_budget": {
                "kernel_workspace_reserved_bytes": 1024 * 1024 * 1024
            },
            "reference": {
                "vllm": "vllm-fixture",
                "torch": "torch-fixture",
                "container_image_id": "sha256:image",
                "image_repository": "example.invalid/image:tag",
                "launch_contract": {
                    "torch_float32_matmul_precision": "highest",
                    "cuda_matmul_allow_tf32": False,
                    "cuda_matmul_allow_bf16_reduced_precision_reduction": True,
                    "cuda_matmul_allow_fp16_reduced_precision_reduction": True,
                },
            },
            "operation_inventory": operations,
        }
        _write_json(inventory_path, inventory)

        source_names = sorted(
            {
                name
                for binding in report.OPERATION_BINDINGS
                for name in binding.source_operations
            }
        )
        sources = [
            {
                "operation": name,
                "symbol": f"fixture.{name}",
                "source_path": f"fixture/{name}.py",
                "source_sha256": _digest(index),
                "first_line": index + 1,
            }
            for index, name in enumerate(source_names)
        ]
        probe = {
            "status": "pass",
            "environment": {
                "vllm": "vllm-fixture",
                "torch": "torch-fixture",
                "cuda": {"capability": [12, 1]},
                "math_policy": {
                    "torch_float32_matmul_precision": "highest",
                    "cuda_matmul_allow_tf32": False,
                    "cuda_matmul_allow_bf16_reduced_precision_reduction": True,
                    "cuda_matmul_allow_fp16_reduced_precision_reduction": True,
                },
            },
            "explicit_workspace_facts": {
                "flashinfer_sparse_mla": {"bytes": 394 * 1024 * 1024},
                "sparse_indexer_radix_topk": {"bytes": 1024 * 1024},
            },
            "acceptance_backend_shape_facts": {
                "hidden_size": 4096,
                "routed_experts": 288,
                "top_k": 8,
                "expert_intermediate_size": 2048,
                "hc_residual_streams": 4,
                "tokens_per_launch": 1,
                "deep_gemm_moe_alignment_used": 64,
                "deep_gemm_moe_padded_rows": 512,
                "mhc_standalone_pre_split_count": 48,
            },
            "sources": sources,
            "source_hashes": {
                row["source_path"]: row["source_sha256"] for row in sources
            },
        }
        _write_json(probe_path, probe)

        mapped_paths = [
            "/usr/local/lib/python3.12/dist-packages/torch/lib/libtorch_cuda.so",
            "/usr/local/lib/python3.12/dist-packages/torch/lib/libc10_cuda.so",
            "/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/libcublas.so.13",
            "/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/libcublasLt.so.13",
            "/usr/local/lib/python3.12/dist-packages/vllm/_C_stable_libtorch.abi3.so",
            "/usr/local/lib/python3.12/dist-packages/vllm/_moe_C_stable_libtorch.abi3.so",
            "/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/_C.cpython-312-aarch64-linux-gnu.so",
            "/usr/local/lib/python3.12/dist-packages/flashinfer_jit_cache/jit_cache/sparse_mla_sm120/sparse_mla_sm120.so",
            "/usr/local/lib/python3.12/dist-packages/tilelang/lib/libtilelang.so",
            "/usr/local/lib/python3.12/dist-packages/tilelang/lib/libtvm_runtime.so",
            "/usr/local/lib/python3.12/dist-packages/tilelang/lib/libtvm_compiler.so",
            "/usr/local/lib/python3.12/dist-packages/triton/_C/libtriton.so",
        ]
        mapped_path.write_text(
            "".join(
                f"{_digest(index + 100)}  {path}\n"
                for index, path in enumerate(mapped_paths)
            )
        )

        jit_paths = [
            "/root/.cache/vllm/deep_gemm/cache/kernel.sm120_fp8_fp4_gemm_1d1d.a/kernel.cubin",
            "/root/.cache/vllm/deep_gemm/cache/kernel.sm120_m_grouped_fp8_fp4_gemm_contiguous_1d1d.a/kernel.cubin",
            "/root/.cache/vllm/deep_gemm/cache/kernel.sm120_fp8_paged_mqa_logits.a/kernel.cubin",
            "/root/.cache/vllm/deep_gemm/cache/kernel.sm120_tf32_hc_prenorm_gemm.a/kernel.cubin",
            "/tmp/torchinductor_root/a/_causal_conv1d_update_kernel.cubin",
            "/tmp/torchinductor_root/b/fused_recurrent_gated_delta_rule_fwd_kernel.cubin",
            "/tmp/torchinductor_root/c/layer_norm_gated_fwd_kernel.cubin",
            "/tmp/torchinductor_root/d/_fwht_quant_kernel.cubin",
            "/tmp/torchinductor_root/e/_fwd_kernel_ep_gather.cubin",
        ]
        jit_path.write_text(
            "".join(
                f"{_digest(index + 200)}  {path}\n"
                for index, path in enumerate(jit_paths)
            )
        )
        log_path.write_text("\n".join(report.REQUIRED_LOG_MARKERS.values()) + "\n")

        agreement = {
            "status": "pass",
            "environment": {"cuda_capability": [12, 1]},
            "identity": {"container_image_id": "sha256:image"},
            "evidence": {
                "native_mapped_manifest": {
                    "sha256": report._sha256(mapped_path)
                },
                "native_jit_manifest": {"sha256": report._sha256(jit_path)},
            },
        }
        _write_json(agreement_path, agreement)
        return {
            "inventory": inventory_path,
            "probe": probe_path,
            "agreement": agreement_path,
            "mapped": mapped_path,
            "jit": jit_path,
            "log": log_path,
        }

    def test_build_report_closes_every_operation_and_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self._fixture(Path(directory))
            value = report.build_report(
                paths["inventory"],
                paths["probe"],
                paths["agreement"],
                paths["mapped"],
                paths["jit"],
                paths["log"],
            )
        self.assertEqual(value["status"], "pass")
        self.assertEqual(len(value["operations"]), 15)
        ledger = value["workspace_ledger"]
        self.assertEqual(ledger["shared_workspace_manager_peak_bytes"], 8 * 1024**2)
        self.assertEqual(
            ledger["explicit_native_workspace_upper_bytes"], 402 * 1024**2
        )
        self.assertTrue(ledger["passes_reserve"])

    def test_missing_backend_selection_marker_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self._fixture(Path(directory))
            paths["log"].write_text("")
            with self.assertRaisesRegex(
                report.NativeReferenceReportError, "missing reference-log marker"
            ):
                report.build_report(
                    paths["inventory"],
                    paths["probe"],
                    paths["agreement"],
                    paths["mapped"],
                    paths["jit"],
                    paths["log"],
                )

    def test_math_policy_drift_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self._fixture(Path(directory))
            probe = json.loads(paths["probe"].read_text())
            probe["environment"]["math_policy"]["cuda_matmul_allow_tf32"] = True
            _write_json(paths["probe"], probe)
            with self.assertRaisesRegex(
                report.NativeReferenceReportError,
                "CUDA math policy cuda_matmul_allow_tf32 mismatch",
            ):
                report.build_report(
                    paths["inventory"],
                    paths["probe"],
                    paths["agreement"],
                    paths["mapped"],
                    paths["jit"],
                    paths["log"],
                )

    def test_absolute_paths_are_not_published(self) -> None:
        self.assertEqual(
            report._logical_path(
                "/usr/local/lib/python3.12/dist-packages/vllm/native.so"
            ),
            "site-packages/vllm/native.so",
        )
        self.assertEqual(
            report._logical_path("/root/.cache/vllm/deep_gemm/kernel.cubin"),
            "vllm-cache/deep_gemm/kernel.cubin",
        )


if __name__ == "__main__":
    unittest.main()
