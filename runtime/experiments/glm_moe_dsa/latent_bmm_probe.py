"""Offline real-layer0 BMM observation, never native/parity acceptance.

One official token42/position0 forward; original strided operands and out= are
not replaced. Synchronous before/after copies are diagnostic perturbations,
not an unhooked-chain or performance measurement. Public BLAS API remains
unknown until the retained cuBLAS log is independently interpreted.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import kw_probe as kw
from bridge_fixture import freezer

common = kw.common
aot = kw.aot
_PATH_ARGS = ("model_root", "vllm_source", "image_binding", "output")
_HELPERS = {
    "kw_probe.py": "c4b7a23482ddf26692f6e8d0b5429c794fd828f5e2a7f5ea2b9d4919ded3439f",
    "qkv_a_probe.py": "3a47d51044dd835408ecdbcb90ad82b8467adda0aa589db05d8efbe4be9a8e64",
    "reference_profile.py": "37bd4308080e3c6c270b6280f83ea4cf1bb8fbf7f328b1f25b09bb01afd7f245",
    "full_model_reference.py": "cddbc6916c9546009ddef40c4aa8ce1cc410ad7fb4c6eb56aaa9114239919008",
    "layer_forward_probe.py": "7877d9dcb5812f0b1fff82bf29c293376ee4a660cd0b142ad98109b28a45d073",
    "layer_load_probe.py": "8236dec469467d5c10276874c898970a03b98c75923b68f8ae5926f4ee80d365",
    "verify_resident_operand_oracle.py": "d4f34de21fc5416211dcce37cca899225a9b0e9f691f7389dcc44051109d35a9",
}
_UPSTREAM = {
    "vllm/models/deepseek_v32/attention.py": "1f79c44a58e60bc15e00ba57790e1e4a1853df3cf03b39067e8b51e004bf9e52",
    "vllm/models/deepseek_v32/nvidia/model.py": "e3b329da4d411ae9ef54043a3a664dc5defef1271a9aae4ff77267165a9e8574",
}


def _tensor(value):
    storage = value.untyped_storage()
    metadata = {
        "dtype": str(value.dtype),
        "device": str(value.device),
        "shape": list(value.shape),
        "element_strides": list(value.stride()),
        "storage_offset": value.storage_offset(),
        "storage_bytes": storage.nbytes(),
        "storage_pointer": storage.data_ptr(),
        "device_pointer": value.data_ptr(),
        "object_id": id(value),
        "element_bytes": value.element_size(),
    }
    offset, shape, strides = (
        metadata["storage_offset"],
        metadata["shape"],
        metadata["element_strides"],
    )
    if (
        type(offset) is not int
        or offset < 0
        or len(shape) != len(strides)
        or any(type(size) is not int or size <= 0 for size in shape)
        or any(type(stride) is not int or stride < 0 for stride in strides)
    ):
        raise common.QkvProbeError("invalid BMM storage view")
    end = (
        offset + 1 + sum((size - 1) * stride for size, stride in zip(shape, strides))
    ) * value.element_size()
    if end > storage.nbytes():
        raise common.QkvProbeError("BMM view exceeds its actual storage")
    return metadata


@contextmanager
def observe_latent_bmms(torch, attention, capture, blas_facts):
    """Observe two real external calls; capture immediately, restore on error."""
    original = torch.bmm
    calls = []
    cases = (
        ("q_latent_bmm", attention.W_UK_T, [64, 1, 192], [64, 192, 512], [64, 1, 512]),
        (
            "value_latent_bmm",
            attention.W_UV,
            [64, 1, 512],
            [64, 512, 256],
            [64, 1, 256],
        ),
    )

    def checked(value, shape):
        metadata = _tensor(value)
        common._same(
            [metadata["dtype"], metadata["device"], metadata["shape"]],
            ["torch.bfloat16", "cuda:0", shape],
            "actual BMM tensor",
        )
        return metadata

    def bmm(*args, **kwargs):
        caller = sys._getframe(1)
        call_site = {
            "file": caller.f_code.co_filename,
            "function": caller.f_code.co_name,
            "line": caller.f_lineno,
        }
        del caller
        if len(calls) >= 2 or len(args) != 2:
            raise common.QkvProbeError("expected exactly two ordered latent BMM calls")
        name, weight, a_shape, b_shape, result_shape = cases[len(calls)]
        common._same(sorted(kwargs), [] if not calls else ["out"], "BMM out keyword")
        if args[1] is not weight:
            raise common.QkvProbeError("BMM did not consume the actual layer weight")
        arguments = {"a": checked(args[0], a_shape), "b": checked(args[1], b_shape)}
        out = kwargs.get("out")
        arguments["out"] = None if out is None else checked(out, result_shape)
        torch.cuda.synchronize()
        inputs = {
            role: capture(name + "." + role, value)
            for role, value in zip(("a", "b"), args)
        }
        if out is not None:
            inputs["out_before"] = capture(name + ".out_before", out, initialized=False)
        before = blas_facts()
        result = original(*args, **kwargs)
        torch.cuda.synchronize()
        common._same(blas_facts(), before, "unchanged BMM BLAS configuration")
        result_metadata = checked(result, result_shape)
        if out is not None and (
            result is not out or result_metadata != arguments["out"]
        ):
            raise common.QkvProbeError("BMM out object/pointer/layout identity differs")
        output = capture(name + ".output", result)
        calls.append(
            {
                "operation": name,
                "arguments": arguments,
                "inputs": inputs,
                "result": result_metadata,
                "output": output,
                "returned_is_out": None if out is None else result is out,
                "blas_configuration": before,
                "public_blas_api": None,
                "algorithm": None,
                "algorithm_workspace_bytes": None,
                "call_site": call_site,
            }
        )
        return result

    with patch.object(torch, "bmm", bmm):
        yield calls
        if len(calls) != 2:
            raise common.QkvProbeError("expected exactly two ordered latent BMM calls")


def _validated_metadata(args):
    import layer_load_probe as load

    for path, digest in (
        (args.model_root / "config.json", freezer.CONFIG_SHA256),
        (args.model_root / "model.safetensors.index.json", freezer.INDEX_SHA256),
        (args.image_binding, freezer.REFERENCE_BINDING_SHA256),
    ):
        common._same(aot.file_sha256(path), digest, f"official input {path.name}")
    return load._validate_target(
        load._load_object(args.model_root / "config.json", "Target config"), 0
    )


def _worker(args):
    # No Torch import, CUDA work or BLAS policy override before input admission.
    for name, expected in kw._vendor_environment(args.output).items():
        common._same(os.environ.get(name), expected, f"BMM environment {name}")
    for name in ("CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_MASK", "CUBLASLT_LOG_FILE"):
        if name in os.environ:
            raise common.QkvProbeError(
                "detailed Lt logger is forbidden in this diagnostic"
            )
    text = _validated_metadata(args)
    here = Path(__file__).resolve().parent
    for name, digest in _HELPERS.items():
        common._same(aot.file_sha256(here / name), digest, f"BMM helper {name}")
    sys.path.insert(0, str(here.parents[2] / "src"))
    import full_model_reference as full
    import layer_forward_probe as forward
    import layer_load_probe as load
    import reference_profile
    import torch
    import verify_resident_operand_oracle as operands
    import vllm
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention
    from vllm.models.deepseek_v32.nvidia.model import DeepseekV32DecoderLayer

    common._same(
        torch.version.git_version,
        "cf30153c4c131c8164ee7798e5022d810682e2cb",
        "Torch git version",
    )
    if torch.bmm is not torch._C._VariableFunctions.bmm:
        raise common.QkvProbeError("torch.bmm is not the actual ATen builtin")
    torch.cuda.set_device(0)
    site = Path(vllm.__file__).resolve().parent.parent
    for relative, digest in _UPSTREAM.items():
        for root in (args.vllm_source, site):
            common._same(
                aot.file_sha256(root / relative), digest, f"BMM source {relative}"
            )
    finalizer = operands._finalizer_source(
        args.vllm_source, site, process_weights_after_loading
    )
    artifacts = {}

    def capture(role, value, *, initialized=True):
        metadata = _tensor(value)
        storage = value.untyped_storage()
        # A raw storage view preserves offset/holes/shared backing, not just a
        # contiguous serialization. Copies happen outside the original BMM.
        storage_view = torch.empty(0, dtype=torch.uint8, device=value.device).set_(
            storage, 0, (storage.nbytes(),), (1,)
        )
        logical = value.detach().contiguous().cpu()
        finite = (
            bool(torch.isfinite(logical.float()).all().item()) if initialized else None
        )
        if initialized and not finite:
            raise common.QkvProbeError(f"nonfinite BMM artifact: {role}")
        for form, raw in (
            ("storage", storage_view.cpu().numpy().tobytes()),
            ("logical", logical.view(torch.uint8).numpy().tobytes()),
        ):
            name = role + "." + form
            path = args.output / (name + ".bin")
            with path.open("xb") as stream:
                stream.write(raw)
            artifacts[name] = aot.artifact_receipt(name, path.name, args.output)
        return {
            "tensor": metadata,
            "logical": role + ".logical",
            "storage": role + ".storage",
            "initialized": initialized,
            "finite": finite,
        }

    def blas_facts():
        return {
            "preferred_library": str(torch.backends.cuda.preferred_blas_library()),
            "configured_cublas_workspace_bytes": torch.backends.cuda.cublas_workspace_size(),
            "configured_cublaslt_workspace_bytes": torch.backends.cuda.cublaslt_workspace_size(),
            "workspace_values_are_not_algorithm_requirements": True,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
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
        torch.cuda.reset_peak_memory_stats()
        topk = torch.empty((128, 2048), dtype=torch.int32, device="cuda")
        embedding = forward._read_tensor_row(
            args.model_root, "model.embed_tokens.weight", 42
        ).to(device="cuda", dtype=config.model_config.dtype)
        embedding_receipt = forward._tensor_receipt(embedding)
        with forward._loaded_layer(args.model_root, 0, config, topk) as loaded:
            layer = loaded.module
            if (
                type(layer) is not DeepseekV32DecoderLayer
                or type(layer.self_attn) is not DeepseekV32Attention
            ):
                raise common.QkvProbeError("actual layer0/attention type differs")
            methods = {}
            for name, function in (
                ("layer_forward", layer.forward.__func__),
                ("attention_forward", layer.self_attn.forward.__func__),
                ("attention_decode", layer.self_attn._sparse_indexer_and_attn.__func__),
            ):
                function = inspect.unwrap(function)
                path = Path(inspect.getsourcefile(function)).resolve()
                relative = str(path.relative_to(site))
                common._same(
                    aot.file_sha256(path),
                    _UPSTREAM.get(relative),
                    "actual layer callable",
                )
                methods[name] = {
                    "module": function.__module__,
                    "qualname": function.__qualname__,
                    "file": relative,
                    "source_sha256": aot.sha256(inspect.getsource(function).encode()),
                }
            with (
                profile.observe_norms() as norm_dispatch,
                observe_latent_bmms(
                    torch,
                    layer.self_attn,
                    capture,
                    blas_facts,
                ) as calls,
            ):
                carry, execution = full._execute_layer(
                    layer, full.Carry(embedding, None), topk, config, text, 0
                )
            for row, function_name in zip(
                calls, ("forward", "_sparse_indexer_and_attn")
            ):
                common._same(
                    str(Path(row["call_site"]["file"]).resolve()),
                    str(site / "vllm/models/deepseek_v32/attention.py"),
                    "actual BMM call-site file",
                )
                common._same(
                    row["call_site"]["function"],
                    function_name,
                    "actual BMM call-site function",
                )
            observed_memory = max(
                torch.cuda.max_memory_allocated(),
                torch.cuda.max_memory_reserved(),
                load._rss_bytes(),
            )
            if observed_memory > 96 * 1024**3:
                raise common.QkvProbeError(
                    "BMM diagnostic exceeded allocator/RSS ceiling"
                )
            load_receipt = loaded.load_receipt
        del loaded, layer, carry, embedding, topk
        libraries = {}
        for name, raw in kw.mapped_library_paths(
            Path("/proc/self/maps").read_text()
        ).items():
            path = Path(raw).resolve(strict=True)
            directory = "torch/lib" if name == "libtorch_cuda.so" else "nvidia/cu13/lib"
            common._same(
                str(path),
                str((site / directory / name).resolve(strict=True)),
                "actual BLAS library path",
            )
            common._same(
                aot.file_sha256(path), kw._LIBRARIES[name], "actual BLAS library hash"
            )
            libraries[name] = {
                "mapped_path": raw,
                "path": str(path),
                "sha256": kw._LIBRARIES[name],
                "bytes": path.stat().st_size,
            }
        identity = profile.identity
    _validated_metadata(args)
    for name, digest in _HELPERS.items():
        common._same(
            aot.file_sha256(here / name), digest, f"unchanged BMM helper {name}"
        )
    common._json(
        args.output / "worker.json",
        {
            "worker_execution_completed": True,
            "measurement_completed": False,
            "parity_verified": False,
            "full_layer_qualified": False,
            "full_model": False,
            "unhooked_chain": False,
            "bmm_calls": 2,
            "warmup_calls": 0,
            "scope": "official layer0 token42 position0 forward; two original strided BMMs only are measured",
            "diagnostic_perturbation": "synchronize and copy logical/full-storage raw before/after BMM; no operand/layout/math replacement",
            "target": {
                "model_id": freezer.MODEL_ID,
                "revision": freezer.MODEL_REVISION,
                "config_sha256": freezer.CONFIG_SHA256,
                "index_sha256": freezer.INDEX_SHA256,
            },
            "token_id": 42,
            "position": 0,
            "layer_id": 0,
            "max_positions": 128,
            "block_size": 64,
            "embedding": embedding_receipt,
            "load": load_receipt,
            "execution": execution,
            "norm_dispatch": norm_dispatch,
            "calls": calls,
            "raw_artifacts": artifacts,
            "worker_reference_profile": identity,
            "actual_callables": methods,
            "finalizer": finalizer,
            "loaded_libraries": libraries,
            "torch_git_version": torch.version.git_version,
            "vendor_log_interpretation_pending": True,
            "source_extension": _UPSTREAM,
            "observed_allocator_rss_max_bytes": observed_memory,
            "complete_uma_budget_proven": False,
            "helper_source_sha256": _HELPERS,
            "probe_source_sha256": aot.file_sha256(Path(__file__)),
        },
    )


def _publish(args, staging):
    aot.artifact_receipt("worker", "worker.json", staging)
    receipt = json.loads((staging / "worker.json").read_bytes())
    for key, expected in {
        "worker_execution_completed": True,
        "measurement_completed": False,
        "parity_verified": False,
        "full_layer_qualified": False,
        "full_model": False,
        "unhooked_chain": False,
        "bmm_calls": 2,
        "probe_source_sha256": aot.file_sha256(Path(__file__)),
    }.items():
        common._same(receipt.get(key), expected, f"BMM worker {key}")
    common._same(
        [row["operation"] for row in receipt["calls"]],
        ["q_latent_bmm", "value_latent_bmm"],
        "BMM call closure",
    )
    common._same(
        [row["public_blas_api"] for row in receipt["calls"]],
        [None, None],
        "uninterpreted BMM API",
    )
    expected_roles = {
        role + "." + form
        for role in (
            "q_latent_bmm.a",
            "q_latent_bmm.b",
            "q_latent_bmm.output",
            "value_latent_bmm.a",
            "value_latent_bmm.b",
            "value_latent_bmm.out_before",
            "value_latent_bmm.output",
        )
        for form in ("logical", "storage")
    }
    common._same(
        sorted(receipt["raw_artifacts"]), sorted(expected_roles), "BMM artifact closure"
    )
    for role, row in receipt["raw_artifacts"].items():
        common._same(
            [row["role"], row["file"]], [role, role + ".bin"], "BMM artifact path"
        )
        actual = aot.artifact_receipt(role, row["file"], staging)
        common._same(
            [actual["bytes"], actual["sha256"]],
            [row["bytes"], row["sha256"]],
            "BMM raw artifact",
        )
    logs = [
        aot.artifact_receipt("raw_log", name, staging)
        for name in ("cublas.log", "worker.stdout.log", "worker.stderr.log")
    ]
    if not logs[0]["bytes"]:
        raise common.QkvProbeError("no nonempty public cuBLAS log was produced")
    receipt["log_artifacts"] = logs
    receipt["measurement_completed"] = True
    common._json(staging / "measurement.json", receipt)
    aot.publish_staging_directory(staging, args.output)


def _parent(args):
    if args.output.exists() or args.output.is_symlink():
        raise common.QkvProbeError("output must be a fresh nonexistent directory")
    staging = Path(
        tempfile.mkdtemp(prefix="." + args.output.name + "-", dir=args.output.parent)
    )
    environment = {**os.environ, **kw._vendor_environment(staging)}
    for name in ("CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_MASK", "CUBLASLT_LOG_FILE"):
        environment.pop(name, None)
    command = [sys.executable, str(Path(__file__).resolve()), "--worker"]
    for name in _PATH_ARGS:
        command.extend(
            [
                "--" + name.replace("_", "-"),
                str(staging if name == "output" else getattr(args, name)),
            ]
        )
    try:
        with (
            (staging / "worker.stdout.log").open("wb") as stdout,
            (staging / "worker.stderr.log").open("wb") as stderr,
        ):
            worker = subprocess.run(
                command,
                env=environment,
                stdout=stdout,
                stderr=stderr,
                timeout=900,
                check=False,
            )
        if worker.returncode:
            raise common.QkvProbeError(
                f"BMM worker failed: exit {worker.returncode}; retained {staging}"
            )
        _publish(args, staging)
    except Exception as error:
        if staging.is_dir():
            common._json(
                staging / "failure.json",
                {
                    "measurement_completed": False,
                    "parity_verified": False,
                    "error": str(error),
                    "retained_directory": str(staging),
                },
            )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in _PATH_ARGS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        for name in _PATH_ARGS:
            path = getattr(args, name)
            if path.is_symlink():
                raise common.QkvProbeError(f"symlink argument is forbidden: {name}")
            setattr(args, name, path.absolute())
        if not args.worker and args.output.exists():
            raise common.QkvProbeError("output must be a fresh nonexistent directory")
        _validated_metadata(args)
        _worker(args) if args.worker else _parent(args)
        return 0
    except Exception as error:  # noqa: BLE001 -- retain failures, never announce acceptance
        print(json.dumps({"measurement_completed": False, "error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
