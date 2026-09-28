"""Offline single-call layer0 KW measurement; not numerical acceptance.

Fresh-process cuBLAS public API logs and BF16 outputs are retained for review.
No warmup, BLAS preference override, workspace override, or algorithm parser.
In the bound image, the detailed cuBLASLt logger correlated with heap-corruption
aborts on normal exit in A/B diagnostics; the internal cause is not established.
Those failed-process traces are not accepted Oracle evidence.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import qkv_a_probe as common

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1] / "backends/deepgemm_aot/tools"))
import aot_freeze_support as aot

_COMMON_SHA256 = "3a47d51044dd835408ecdbcb90ad82b8467adda0aa589db05d8efbe4be9a8e64"
_SOURCES = {
    "vllm/model_executor/layers/linear.py": "fc4e96ba5e36895513b801b99e746e2b07959d402e36d56aae7d8ad3f124cfe7",
    "vllm/model_executor/layers/utils.py": "2ef004bf7b04faecd471b701fb9a9911e729f135f5a459269e752e306f53a8a1",
    "vllm/models/deepseek_v32/attention.py": "1f79c44a58e60bc15e00ba57790e1e4a1853df3cf03b39067e8b51e004bf9e52",
}
_LIBRARIES = {
    "libcublas.so.13": "4e346a7b60a01552bd9bf4bbc6c862e11eb851559c3da3572293345de6aaed75",
    "libcublasLt.so.13": "930418840b747413584867cb7167dd5911dcf4184135589e0334527e9abbac9f",
    "libtorch_cuda.so": "3db19ad428ce41d67d5267cae04872e101a4cf72449eee27cfc4c424f6eb50b7",
}


def kw_package_inputs(package):
    """Select three roles from an externally root-verified Model Package."""
    prefix = common.qkv_package_inputs(package)
    matches = [
        row
        for row in package["views"]
        if row["view_id"] == "resident.layer.0.indexer.wk_weights"
    ]
    if len(matches) != 1:
        raise common.QkvProbeError("KW requires one published weight view")
    weight = matches[0]
    for key, expected in {
        "dtype": "bf16",
        "element_bytes": 2,
        "shape": [160, 6144],
        "element_strides": [6144, 1],
        "bytes": 1966080,
        "length": 1966080,
    }.items():
        common._same(weight.get(key), expected, f"KW weight {key}")
    nodes = package["plan"]["nodes"]
    if len(nodes) < 4:
        raise common.QkvProbeError("Package lacks the layer0 KW node")
    for key, expected in {
        "node_id": "layer.0.full_indexer_kw",
        "kernel_id": "glm_moe_dsa.full_indexer_kw.v1",
        "dependencies": ["layer.0.qkv_a"],
        "inputs": ["activation.layer.0.attention_input"],
        "outputs": ["activation.layer.0.index_k", "activation.layer.0.index_weights"],
        "resident_views": [weight["view_id"]],
        "mutable_state": [],
    }.items():
        common._same(nodes[3].get(key), expected, f"KW node {key}")
    for role, width in (("index_k", 128), ("index_weights", 32)):
        buffers = [
            row
            for row in package["plan"]["buffers"]
            if row["buffer_id"] == "activation.layer.0." + role
        ]
        if len(buffers) != 1:
            raise common.QkvProbeError(f"KW requires one {role} buffer")
        for key, expected in {
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [1, width],
            "element_strides": [width, 1],
            "bytes": width * 2,
        }.items():
            common._same(buffers[0].get(key), expected, f"KW {role} {key}")
    return {
        "embedding": prefix["embedding"],
        "gamma": prefix["gamma"],
        "weight": weight,
    }


def mapped_library_paths(text):
    """Select actual live mappings; installed filenames alone are not evidence."""
    paths = {name: set() for name in _LIBRARIES}
    for line in text.splitlines():
        fields = line.split(None, 5)
        if len(fields) != 6:
            continue
        raw = fields[5]
        name = Path(raw.removesuffix(" (deleted)")).name
        if name in paths:
            if raw.endswith(" (deleted)") or not raw.startswith("/"):
                raise common.QkvProbeError("BLAS library mapping is not a live path")
            paths[name].add(raw)
    if any(len(values) != 1 for values in paths.values()):
        raise common.QkvProbeError("BLAS library mappings are missing or ambiguous")
    return {name: next(iter(values)) for name, values in paths.items()}


def _vendor_environment(output):
    return {
        "CUBLAS_LOGINFO_DBG": "1",
        "CUBLAS_LOGDEST_DBG": str(output / "cublas.log"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }


def _worker(args):
    # These checks precede all Torch imports; no math/workspace environment is set.
    for name, expected in _vendor_environment(args.output).items():
        common._same(os.environ.get(name), expected, f"KW environment {name}")
    sys.path.insert(0, str(_HERE.parents[2] / "src"))
    import layer_forward_probe as forward
    import layer_load_probe as load
    import reference_profile
    import verify_resident_operand_oracle as operands

    for path, digest in (
        (Path(common.__file__), _COMMON_SHA256),
        (Path(reference_profile.__file__), common._PROFILE_SHA256),
        (Path(operands.__file__), common._PACKAGE_READER_SHA256),
        (args.model_root / "config.json", operands._CONFIG_SHA256),
        (args.model_root / "model.safetensors.index.json", operands._INDEX_SHA256),
    ):
        common._same(aot.file_sha256(path), digest, f"KW pinned input {path.name}")
    for relative, digest in _SOURCES.items():
        common._same(aot.file_sha256(args.vllm_source / relative), digest, relative)

    payloads, inputs = {}, {}
    with operands._verified_package(args.package, args.expected_model_root_sha256) as (
        package,
        read,
    ):
        selected = kw_package_inputs(package)
        common._same(
            package["plan"]["identity"]["source_layout_sha256"],
            operands._LAYOUT_SHA256,
            "KW source layout",
        )
        for role, view in selected.items():
            offset, length = (
                (42 * 12288, 12288) if role == "embedding" else (0, view["bytes"])
            )
            payloads[role] = read(view["view_id"], offset=offset, length=length)
            inputs[role] = {
                "view": view,
                "view_relative_offset": offset,
                "read_bytes": length,
                "raw_sha256": aot.sha256(payloads[role]),
            }
        verification = package["verification"]

    import torch
    import vllm
    from vllm.model_executor.layers import linear as linear_module
    from vllm.model_executor.layers import utils as linear_utils
    from vllm.model_executor.layers.layernorm import RMSNorm

    if not torch.cuda.is_available():
        raise common.QkvProbeError("KW measurement requires the pinned CUDA image")
    torch.cuda.set_device(0)
    common._same(
        torch.version.git_version,
        "cf30153c4c131c8164ee7798e5022d810682e2cb",
        "Torch git version",
    )
    site_root = Path(vllm.__file__).resolve().parent.parent
    for relative, digest in _SOURCES.items():
        common._same(
            aot.file_sha256(site_root / relative), digest, f"installed {relative}"
        )

    def callable_identity(function, relative):
        path = Path(inspect.getsourcefile(function)).resolve()
        common._same(str(path), str(site_root / relative), "KW actual callable path")
        return {
            "module": function.__module__,
            "qualname": function.__qualname__,
            "source_file": relative,
            "file_sha256": aot.file_sha256(path),
            "function_sha256": aot.sha256(inspect.getsource(function).encode()),
        }

    artifacts = {}

    def remember(role, value):
        raw = value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        if not bool(torch.isfinite(value.float()).all().item()):
            raise common.QkvProbeError(f"nonfinite KW artifact: {role}")
        filename = role + ".bin"
        (args.output / filename).write_bytes(raw)
        artifacts[role] = {
            **aot.artifact_receipt(role, filename, args.output),
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "element_strides": list(value.stride()),
            "storage_offset": value.storage_offset(),
            "finite": True,
            "device_pointer": value.data_ptr(),
        }
        return raw

    def blas_facts():
        return {
            "preferred_library": str(torch.backends.cuda.preferred_blas_library()),
            "configured_cublas_workspace_bytes": torch.backends.cuda.cublas_workspace_size(),
            "configured_cublaslt_workspace_bytes": torch.backends.cuda.cublaslt_workspace_size(),
            "workspace_values_are_not_algorithm_requirements": True,
            "environment": {
                name: os.environ.get(name)
                for name in (
                    "TORCH_BLAS_PREFER_CUBLASLT",
                    "CUBLAS_WORKSPACE_CONFIG",
                    "CUBLASLT_WORKSPACE_SIZE",
                    "TORCH_CUBLASLT_UNIFIED_WORKSPACE",
                    "NVIDIA_TF32_OVERRIDE",
                    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
                )
            },
        }

    config = forward._make_vllm_config(args.model_root, 128, 64)
    with (
        load._single_rank(config),
        reference_profile.worker_reference_profile(
            config,
            image_binding=args.image_binding,
            vllm_source=args.vllm_source,
            pdl_enabled=False,
        ) as profile,
        torch.inference_mode(),
    ):
        tensors = {}
        for role, payload in payloads.items():
            shape = [1, 6144] if role == "embedding" else selected[role]["shape"]
            tensors[role] = (
                torch.frombuffer(bytearray(payload), dtype=torch.bfloat16)
                .to("cuda:0")
                .reshape(shape)
            )
            common._same(
                remember(role, tensors[role]) == payload, True, f"uploaded {role}"
            )
        with torch.device("cuda:0"):
            norm = RMSNorm(6144, eps=1e-5, dtype=torch.bfloat16)
            projection = linear_module.MergedColumnParallelLinear(
                6144,
                [128, 32],
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=None,
                disable_tp=True,
                prefix="model.layers.0.self_attn.indexer.wk_weights_proj",
            )
        if (
            type(projection) is not linear_module.MergedColumnParallelLinear
            or type(projection.quant_method)
            is not linear_module.UnquantizedLinearMethod
            or projection.forward.__func__
            is not linear_module.ColumnParallelLinear.forward
            or projection.quant_method.apply.__func__
            is not linear_module.UnquantizedLinearMethod.apply
            or torch.nn.functional.linear is not torch._C._nn.linear
        ):
            raise common.QkvProbeError("actual KW type/method/F.linear differs")
        norm.weight.copy_(tensors["gamma"])
        projection.weight.copy_(tensors["weight"])
        with profile.observe_norms() as norm_dispatch:
            hidden = norm(tensors["embedding"])
        remember("norm_output", hidden)
        methods = {
            name: callable_identity(function, "vllm/model_executor/layers/linear.py")
            for name, function in (
                ("constructor", type(projection).__init__),
                ("forward", projection.forward.__func__),
                ("apply", projection.quant_method.apply.__func__),
            )
        }
        observed = []
        original = linear_module.dispatch_unquantized_gemm
        if original is not linear_utils.dispatch_unquantized_gemm:
            raise common.QkvProbeError("KW dispatcher binding differs")

        def dispatch():
            implementation = original()
            if observed or implementation is not linear_utils.default_unquantized_gemm:
                raise common.QkvProbeError("KW requires one actual default CUDA GEMM")
            observed.append(
                callable_identity(implementation, "vllm/model_executor/layers/utils.py")
            )
            return implementation

        before = blas_facts()
        torch.cuda.synchronize(0)
        # The thin observer returns the original callable; one real forward, no warmup.
        with patch.object(linear_module, "dispatch_unquantized_gemm", dispatch):
            output, bias = projection(hidden)
        torch.cuda.synchronize(0)
        if len(observed) != 1 or bias is not None:
            raise common.QkvProbeError("KW actual GEMM call was not observed")
        common._same(blas_facts(), before, "unchanged BLAS preference/workspace")
        common._same(
            [str(output.dtype), list(output.shape), list(output.stride())],
            ["torch.bfloat16", [1, 160], [160, 1]],
            "KW output",
        )
        remember("kw_output", output)
        remember("index_k", output[:, :128])
        remember("index_weights", output[:, 128:])
        common._same(
            remember("weight", projection.weight) == payloads["weight"],
            True,
            "consumed KW weight",
        )
        libraries = {}
        for name, raw in mapped_library_paths(
            Path("/proc/self/maps").read_text()
        ).items():
            path = Path(raw).resolve(strict=True)
            expected_dir = (
                "torch/lib" if name == "libtorch_cuda.so" else "nvidia/cu13/lib"
            )
            common._same(
                str(path),
                str((site_root / expected_dir / name).resolve(strict=True)),
                "actual BLAS library path",
            )
            digest = aot.file_sha256(path)
            common._same(digest, _LIBRARIES[name], "actual BLAS library hash")
            libraries[name] = {
                "mapped_path": raw,
                "path": str(path),
                "sha256": digest,
                "bytes": path.stat().st_size,
            }
        profile_identity = profile.identity

    common._json(
        args.output / "worker.json",
        {
            "worker_execution_completed": True,
            "measurement_completed": False,
            "parity_verified": False,
            "aot_bundle": False,
            "full_layer_execution": False,
            "scope": "token42 Package embedding -> native RMSNorm -> one native merged KW projection only",
            "expected_model_root_sha256": args.expected_model_root_sha256,
            "package_verification": verification,
            "package_reads": inputs,
            "raw_artifacts": artifacts,
            "worker_reference_profile": profile_identity,
            "norm_dispatch": norm_dispatch,
            "actual_projection_type": type(projection).__module__
            + "."
            + type(projection).__qualname__,
            "actual_quant_method_type": type(projection.quant_method).__module__
            + "."
            + type(projection.quant_method).__qualname__,
            "methods": methods,
            "gemm_dispatch": observed,
            "gemm_calls": 1,
            "warmup_calls": 0,
            "functional_binding": "torch.nn.functional.linear is torch._C._nn.linear",
            "torch_git_version": torch.version.git_version,
            "blas_configuration": before,
            "loaded_libraries": libraries,
            "vllm_source_extension": _SOURCES,
            "vendor_log_interpretation_pending": True,
            "algorithm": None,
            "algorithm_workspace_bytes": None,
            "probe_source_sha256": aot.file_sha256(Path(__file__)),
            "qkv_helper_source_sha256": _COMMON_SHA256,
        },
    )


def _parent(args):
    args.output.mkdir(parents=False, exist_ok=False)
    environment = {**os.environ, **_vendor_environment(args.output)}
    for name in ("CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_MASK", "CUBLASLT_LOG_FILE"):
        environment.pop(name, None)
    try:
        with (
            (args.output / "worker.stdout.log").open("wb") as stdout,
            (args.output / "worker.stderr.log").open("wb") as stderr,
        ):
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                    "--worker",
                ],
                env=environment,
                stdout=stdout,
                stderr=stderr,
                check=False,
                timeout=300,
            )
        if result.returncode:
            raise common.QkvProbeError(
                f"KW worker failed: exit {result.returncode}; see retained logs"
            )
        receipt = json.loads((args.output / "worker.json").read_bytes())
        common._same(
            receipt.get("worker_execution_completed"), True, "KW worker completion"
        )
        logs = [
            name
            for name in ("cublas.log", "cublaslt.log")
            if (args.output / name).is_file()
        ]
        if not any((args.output / name).stat().st_size for name in logs):
            raise common.QkvProbeError("no nonempty vendor BLAS log was produced")
        receipt["log_artifacts"] = [
            aot.artifact_receipt("raw_log", name, args.output)
            for name in (*logs, "worker.stdout.log", "worker.stderr.log")
        ]
        receipt["missing_vendor_logs"] = sorted(
            {"cublas.log", "cublaslt.log"} - set(logs)
        )
        for row in receipt["raw_artifacts"].values():
            actual = aot.artifact_receipt(row["role"], row["file"], args.output)
            common._same(
                [actual["bytes"], actual["sha256"]],
                [row["bytes"], row["sha256"]],
                "KW raw artifact",
            )
        receipt["measurement_completed"] = True
        common._json(args.output / "measurement.json", receipt)
    except Exception as error:
        common._json(
            args.output / "failure.json",
            {
                "measurement_completed": False,
                "parity_verified": False,
                "error": str(error),
            },
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "model-root", "vllm-source", "image-binding", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-model-root-sha256", required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if re.fullmatch(r"[0-9a-f]{64}", args.expected_model_root_sha256) is None:
            raise common.QkvProbeError("invalid external Model root SHA-256")
        for name in ("package", "model_root", "vllm_source", "image_binding", "output"):
            value = getattr(args, name)
            if value.is_symlink():
                raise common.QkvProbeError(f"symlink argument is forbidden: {name}")
            setattr(args, name, value.absolute())
        if not args.worker and args.output.exists():
            raise common.QkvProbeError("output must be a fresh nonexistent directory")
        _worker(args) if args.worker else _parent(args)
        return 0
    except Exception as error:  # noqa: BLE001 -- CLI must report CUDA/import failures without acceptance
        print(json.dumps({"measurement_completed": False, "error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
