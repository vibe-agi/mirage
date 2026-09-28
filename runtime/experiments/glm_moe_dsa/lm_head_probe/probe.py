"""Offline, one-call prefix0 LM-head observation; never full-Target acceptance."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

_HERE = Path(__file__).resolve().parent
_EXPERIMENTS = _HERE.parent
sys.path.insert(0, str(_EXPERIMENTS))
sys.path.insert(0, str(_EXPERIMENTS.parents[2] / "src"))

import kw_probe as kw
import verify_resident_operand_oracle as operands
from latent_bmm_probe import _tensor

from mirage.io_reader import BufferedPreadReader

common, aot = kw.common, kw.aot
MODEL_ROOT_SHA256 = "53ac677ca1087e0d546ae1a762f6f49c244e6214ef6bcccef4630012e2f9d442"
SEQUENCE_SHA256 = "52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64"
DENSE_INPUT_SHA256 = "f787c9ecb83b51620e18f16eaac14f93f08f222d329545e36a16c4ad56cd0f1c"
PROFILE_IDENTITY_SHA256 = (
    "c5aac5895b146506c72240ea8a467a283fdd7be98a062806ecd370ff5a82a9d1"
)
# Independently captured by Main with the original native final Norm. No
# self-declared input or old full78 hidden may replace this bounded capture.
INPUT_RECEIPT_SHA256 = (
    "3e42753563ae70c126024a8ec47abdae9a743cff2370930730a587434498cf17"
)
INPUT_RAW_SHA256 = {
    "normalized_hidden": "ca24e077cefb5f393484a6da444a2643927cfd12edeedf3e9bc035d626ec85da",
    "source_hidden": "6fd60f36bf060a29be86f8952035c9418b45e483d5650a1b86be31b0900389b1",
    "source_residual": "83d549b5c24744acae75d14bcc69c43ea4aded82869c71225d55c00f159573bb",
    "norm_gamma": "4ecafb80e014a27ed61983b299f6c6344cb6a67d55c3b12259ddefade6235c6a",
    "final_residual": "3b9909563efc81acde40d0adcaf3c2f50fa502469b97540565ce2b0d47d54bfa",
}
_INPUT_ROLES = tuple(INPUT_RAW_SHA256)
_TARGET = {
    "model_id": operands._MODEL_ID,
    "revision": operands._REVISION,
    "config_sha256": operands._CONFIG_SHA256,
    "index_sha256": operands._INDEX_SHA256,
}
_NORM_SOURCES = {
    "vllm/model_executor/layers/layernorm.py": "3460eba01758849027bb59b8592626406e33ab25b23d2def729bb0ec42afce67",
    "vllm/models/common/ops/fused_allreduce_rms_norm.py": "036e07b212f3154fb58a26da97c18015315cc736f89097eac1b733456d4c3e4c",
    "vllm/model_executor/model_loader/weight_utils.py": "b42ff2bd9301c4034592598f86a03df7d60a9fc7e13576054deb44bce9ceccf7",
}
_HEAD_SOURCES = {
    "vllm/model_executor/layers/logits_processor.py": "46c9e079b5428e8d6a0140042c827206ce4b50050b515ebe8cf8f65c6e96da89",
    "vllm/model_executor/layers/vocab_parallel_embedding.py": "b3e8a07296607153424b4b7ca5f75f00dcec1bce0f49e54b5eff6262fdf80201",
    "vllm/model_executor/layers/utils.py": "2ef004bf7b04faecd471b701fb9a9911e729f135f5a459269e752e306f53a8a1",
}
_HELPERS = {
    "kw_probe.py": "c4b7a23482ddf26692f6e8d0b5429c794fd828f5e2a7f5ea2b9d4919ded3439f",
    "qkv_a_probe.py": "d2efdd27f0d6ace4aeb0d1272780b3343ec3ece17159b7ebc2943767eca08319",
    "latent_bmm_probe.py": "9b505134a9196b57eab57b03708a6e60e23b3abb2a547577c69ffbae245c44c9",
    "full_model_reference.py": "cddbc6916c9546009ddef40c4aa8ce1cc410ad7fb4c6eb56aaa9114239919008",
    "layer_forward_probe.py": "7877d9dcb5812f0b1fff82bf29c293376ee4a660cd0b142ad98109b28a45d073",
    "layer_load_probe.py": "8236dec469467d5c10276874c898970a03b98c75923b68f8ae5926f4ee80d365",
    "reference_profile.py": "37bd4308080e3c6c270b6280f83ea4cf1bb8fbf7f328b1f25b09bb01afd7f245",
    "verify_resident_operand_oracle.py": "a7813b2f694539b9c32817ae3be11bef5baf90f689595aab60ec8872e60bac49",
}
_OUTPUTS = {
    "input_before": (12288, "torch.bfloat16", [1, 6144], [6144, 1]),
    "input_after": (12288, "torch.bfloat16", [1, 6144], [6144, 1]),
    "head_projection": (309760, "torch.bfloat16", [1, 154880], [154880, 1]),
    "logits": (309760, "torch.bfloat16", [1, 154880], [154880, 1]),
    "greedy": (8, "torch.int64", [1], [1]),
}


def _read(path, maximum):
    path = Path(path).absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise common.QkvProbeError("head input symlink is forbidden")
    reader = BufferedPreadReader(path)
    try:
        size = reader.identity.size
        if size > maximum:
            raise common.QkvProbeError("head input exceeds its bounded extent")
        raw = reader.read_exact(0, size, path.name) if size else b""
        reader.verify_unchanged()
        return raw
    finally:
        reader.close()


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise common.QkvProbeError("head JSON duplicate key")
        result[key] = value
    return result


def load_input(path, expected_sha256):
    """Authenticate the independent input and all five raw files before Torch."""
    if INPUT_RECEIPT_SHA256 is None or INPUT_RAW_SHA256 is None:
        raise common.QkvProbeError("head input pins are not frozen")
    if (
        type(expected_sha256) is not str
        or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None
        or expected_sha256 != INPUT_RECEIPT_SHA256
    ):
        raise common.QkvProbeError("head external input receipt SHA differs")
    path = Path(path)
    raw = _read(path, 4 * 1024 * 1024)
    common._same(aot.sha256(raw), expected_sha256, "head input receipt SHA")
    value = json.loads(raw, object_pairs_hook=_object)
    for key, expected in {
        "schema_version": 1,
        "kind": "glm-moe-dsa-layer0-lm-head-input",
        "measurement_completed": True,
        "layer_id": 0,
        "token_id": 42,
        "position": 0,
        "model_root_sha256": MODEL_ROOT_SHA256,
        "source_sequence_receipt_sha256": SEQUENCE_SHA256,
        "source_dense_input_receipt_sha256": DENSE_INPUT_SHA256,
        "target": _TARGET,
        "full_layer_qualified": False,
    }.items():
        common._same(value.get(key), expected, "head input " + key)
    common._same(
        aot.sha256(aot.canonical_json(value["worker_reference_profile"])),
        PROFILE_IDENTITY_SHA256,
        "head input Worker profile",
    )
    norm = value["norm"]
    for key, expected in {
        "provider": "vllm_c",
        "epsilon": 1e-5,
        "native_parameter_matches_package": True,
        "two_calls_byte_identical": True,
        "callable": "fused_allreduce_rms_norm(..., RMSNorm)",
        "callable_sha256": "1a90d99b3f9ac1087e4dab4ead4410418439967e7a7992edec0053a0f94ef0f9",
    }.items():
        common._same(norm.get(key), expected, "head input Norm " + key)
    for name, digest in _NORM_SOURCES.items():
        common._same(
            norm["native_sources_sha256"].get(name), digest, "head Norm source"
        )
    if not norm["observations"]:
        raise common.QkvProbeError("head input lacks actual Norm observation")
    for row in norm["observations"]:
        common._same(
            row,
            {
                "op": "fused_add_rms_norm",
                "actual_provider": "vllm_c",
                "batch_invariant": False,
                "pinned_implementation": True,
            },
            "head input actual Norm dispatch",
        )
    if (
        not isinstance(value.get("source_provenance"), dict)
        or not value["source_provenance"]
    ):
        raise common.QkvProbeError("head input source provenance is missing")
    common._same(
        sorted(value["artifacts"]), sorted(_INPUT_ROLES), "head input raw roles"
    )
    payloads = {}
    for role in _INPUT_ROLES:
        row = value["artifacts"][role]
        shape, strides = (
            ([6144], [1]) if role == "norm_gamma" else ([1, 6144], [6144, 1])
        )
        for key, expected in {
            "file": role + ".bin",
            "dtype": "torch.bfloat16",
            "shape": shape,
            "element_strides": strides,
            "bytes": 12288,
            "storage_offset": 0,
            "storage_bytes": 12288,
            "sha256": INPUT_RAW_SHA256[role],
        }.items():
            common._same(
                row.get(key), expected, "head input artifact " + role + "/" + key
            )
        payload = _read(path.parent / row["file"], 12288)
        common._same(
            [len(payload), aot.sha256(payload)],
            [12288, row["sha256"]],
            "head input raw bytes",
        )
        if any(
            bits & 0x7F80 == 0x7F80 for (bits,) in struct.iter_unpack("<H", payload)
        ):
            raise common.QkvProbeError("head input artifact is nonfinite")
        payloads[role] = payload
    return value, payloads


@contextmanager
def observe_head(torch, embedding, utils, hidden, weight, capture_call):
    """Observe one original dispatcher/F.linear call without replacing its math."""
    functional = torch.nn.functional
    original = functional.linear
    dispatch = embedding.dispatch_unquantized_gemm
    if (
        original is not torch._C._nn.linear
        or dispatch is not utils.dispatch_unquantized_gemm
    ):
        raise common.QkvProbeError("head actual F.linear/dispatcher binding differs")
    calls = {"dispatch_calls": 0, "linear_calls": 0}

    def observed_dispatch():
        implementation = dispatch()
        if (
            calls["dispatch_calls"]
            or implementation is not utils.default_unquantized_gemm
        ):
            raise common.QkvProbeError(
                "head requires one actual default CUDA GEMM provider"
            )
        calls["dispatch_calls"] += 1
        return implementation

    def linear(x, w, bias=None):
        if (
            calls != {"dispatch_calls": 1, "linear_calls": 0}
            or x is not hidden
            or w is not weight
            or bias is not None
        ):
            raise common.QkvProbeError("head F.linear count/input/weight/bias differs")
        calls["linear_calls"] += 1
        return capture_call(original, x, w, bias)

    with (
        patch.object(embedding, "dispatch_unquantized_gemm", observed_dispatch),
        patch.object(functional, "linear", linear),
    ):
        yield calls
        common._same(
            calls, {"dispatch_calls": 1, "linear_calls": 1}, "head observed call count"
        )


def _sources():
    actual = {name: operands._file_sha256(_EXPERIMENTS / name) for name in _HELPERS}
    common._same(actual, _HELPERS, "head frozen consumer helpers")
    for name, digest in common._PACKAGE_IO_SHA256.items():
        actual["mirage/" + name] = operands._file_sha256(
            _EXPERIMENTS.parents[2] / "src/mirage" / name
        )
        common._same(actual["mirage/" + name], digest, "head Package I/O source")
    actual["aot_freeze_support"] = operands._file_sha256(Path(aot.__file__))
    common._same(
        actual["aot_freeze_support"],
        "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380",
        "head publisher source",
    )
    actual["producer"] = operands._file_sha256(Path(__file__))
    return actual


def _metadata(args):
    for path, expected in (
        (args.model_root / "config.json", operands._CONFIG_SHA256),
        (args.model_root / "model.safetensors.index.json", operands._INDEX_SHA256),
        (
            args.image_binding,
            "112390f952f2aad1832aa58ad633488812feeafa840cc745424b4ec398c68851",
        ),
    ):
        common._same(
            operands._file_sha256(path), expected, "head official metadata " + path.name
        )
    for name, digest in _HEAD_SOURCES.items():
        common._same(
            operands._file_sha256(args.vllm_source / name),
            digest,
            "head upstream source",
        )


def head_views(package, input_receipt):
    """Select actual published global operands and their Plan consumers."""
    common._same(
        package["verification"]["model_index_sha256"],
        MODEL_ROOT_SHA256,
        "head Package root",
    )
    identity = package["verification"]["identity"]
    for name, expected in {
        "model_id": operands._MODEL_ID,
        "revision": operands._REVISION,
        "source_layout_sha256": operands._LAYOUT_SHA256,
        "graph_variant": "base-text-greedy-no-mtp-prefix-1-v1",
        "target_sm": "sm_121",
        "compute_dtype": "bf16",
        "checkpoint_storage_dtype": "fp8",
        "accumulation_dtype": "fp32",
        "kernel_plugin_abi": 1,
    }.items():
        common._same(identity[name], expected, "head Package identity " + name)
    selected = {}
    for role, name, shape, strides, size in (
        ("weight", "resident.lm_head.weight", [154880, 6144], [6144, 1], 1903165440),
        ("gamma", "resident.final_norm.gamma", [6144], [1], 12288),
    ):
        rows = [row for row in package["views"] if row["view_id"] == name]
        if len(rows) != 1:
            raise common.QkvProbeError("head requires one actual published " + role)
        view = rows[0]
        for key, expected in {
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": shape,
            "element_strides": strides,
            "bytes": size,
            "length": size,
        }.items():
            common._same(view[key], expected, "head Package " + role + "/" + key)
        selected[role] = view
    common._same(
        selected["gamma"],
        input_receipt["source_provenance"]["gamma_package_view"],
        "head input gamma Package binding",
    )
    nodes = package["plan"]["nodes"]
    for name, kernel, inputs, outputs, resident in (
        (
            "model.final_rmsnorm",
            "glm_moe_dsa.final_rmsnorm.v1",
            ["activation.layer.0.ffn_output", "state.residual"],
            ["output.final_hidden"],
            [selected["gamma"]["view_id"]],
        ),
        (
            "model.lm_head",
            "glm_moe_dsa.lm_head_logits.v1",
            ["output.final_hidden"],
            ["output.logits"],
            [selected["weight"]["view_id"]],
        ),
        (
            "model.greedy_argmax",
            "glm_moe_dsa.greedy_argmax.v1",
            ["output.logits"],
            ["output.greedy_token"],
            [],
        ),
    ):
        matches = [node for node in nodes if node["node_id"] == name]
        if len(matches) != 1:
            raise common.QkvProbeError("head Package node is missing or duplicated")
        for key, expected in {
            "kernel_id": kernel,
            "inputs": inputs,
            "outputs": outputs,
            "resident_views": resident,
            "mutable_state": [],
        }.items():
            common._same(
                matches[0][key], expected, "head Package node " + name + "/" + key
            )
    # Workspace is deliberately recorded, not accepted as executable capacity.
    return selected


def _worker(args):
    for name, expected in kw._vendor_environment(args.output).items():
        common._same(os.environ.get(name), expected, "head logger environment " + name)
    if any(
        name in os.environ
        for name in ("CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_MASK", "CUBLASLT_LOG_FILE")
    ):
        raise common.QkvProbeError("detailed Lt logger is forbidden")
    input_receipt, payloads = load_input(
        args.input_receipt, args.expected_input_receipt_sha256
    )
    sources = _sources()
    _metadata(args)
    import full_model_reference as full
    import layer_forward_probe as forward
    import layer_load_probe as load
    import reference_profile
    import torch
    import vllm
    from vllm.model_executor.layers import (
        logits_processor,
        utils,
    )
    from vllm.model_executor.layers import (
        vocab_parallel_embedding as embedding,
    )
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.utils.torch_utils import set_default_torch_dtype

    common._same(
        torch.version.git_version,
        "cf30153c4c131c8164ee7798e5022d810682e2cb",
        "head Torch git version",
    )
    if not torch.cuda.is_available():
        raise common.QkvProbeError("head requires the pinned CUDA image")
    torch.cuda.set_device(0)
    site = Path(vllm.__file__).resolve().parent.parent
    for name, digest in _HEAD_SOURCES.items():
        common._same(
            operands._file_sha256(site / name), digest, "head installed source"
        )
    finalizer = operands._finalizer_source(
        args.vllm_source, site, process_weights_after_loading
    )

    def callable_identity(function, relative):
        path = Path(inspect.getsourcefile(function) or "").resolve(strict=True)
        common._same(str(path), str(site / relative), "head actual callable path")
        return {
            "module": function.__module__,
            "qualname": function.__qualname__,
            "source_file": relative,
            "file_sha256": operands._file_sha256(path),
            "function_sha256": aot.sha256(inspect.getsource(function).encode()),
        }

    def tensor_bytes(value):
        return (
            value.detach()
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .cpu()
            .numpy()
            .tobytes()
        )

    artifacts = {}

    def remember(role, value):
        size, dtype, shape, strides = _OUTPUTS[role]
        metadata = _tensor(value)
        common._same(
            [
                metadata[key]
                for key in (
                    "dtype",
                    "shape",
                    "element_strides",
                    "storage_offset",
                    "storage_bytes",
                    "device",
                )
            ],
            [dtype, shape, strides, 0, size, "cuda:0"],
            "head output layout " + role,
        )
        raw = tensor_bytes(value)
        common._same(len(raw), size, "head output bytes")
        if not bool(torch.isfinite(value).all().item()):
            raise common.QkvProbeError("head output is nonfinite")
        with (args.output / (role + ".bin")).open("xb") as stream:
            stream.write(raw)
        artifacts[role] = {
            **aot.artifact_receipt(role, role + ".bin", args.output),
            "tensor": metadata,
            "finite": True,
        }
        return raw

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
    with operands._verified_package(args.package, args.expected_model_root_sha256) as (
        package,
        read,
    ):
        selected = head_views(package, input_receipt)
        gamma = read(selected["gamma"]["view_id"])
        common._same(
            gamma == payloads["norm_gamma"], True, "head actual Package gamma bytes"
        )
        weight_raw = read(selected["weight"]["view_id"])
        inspection = operands.inspect_model(args.model_root, hash_router=False)
        common._same(
            inspection.layout_sha256,
            operands._LAYOUT_SHA256,
            "head fresh source layout",
        )
        records = [
            record
            for record in inspection.tensor_records
            if record.name == "lm_head.weight"
        ]
        if len(records) != 1 or len(selected["weight"]["sources"]) != 1:
            raise common.QkvProbeError("head source tensor is missing or duplicated")
        source_record = records[0]
        source_identity = {
            "name": source_record.name,
            "shard": source_record.shard,
            "offset": source_record.offset,
            "length": source_record.storage_bytes,
            "sha256": aot.sha256(weight_raw),
        }
        common._same(
            source_identity,
            selected["weight"]["sources"][0],
            "head source descriptor/Package bytes",
        )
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
            common._same(
                profile.identity,
                input_receipt["worker_reference_profile"],
                "head same frozen Worker profile",
            )
            torch.cuda.reset_peak_memory_stats(0)
            with (
                set_default_torch_dtype(config.model_config.dtype),
                torch.device("cuda:0"),
            ):
                head = embedding.ParallelLMHead(
                    154880, 6144, quant_config=config.quant_config, prefix="lm_head"
                )
            if (
                type(head) is not embedding.ParallelLMHead
                or type(head.quant_method) is not embedding.UnquantizedEmbeddingMethod
            ):
                raise common.QkvProbeError(
                    "head native type/quantization method differs"
                )
            for key, expected in {
                "tp_size": 1,
                "tp_rank": 0,
                "num_embeddings": 154880,
                "num_embeddings_padded": 154880,
                "org_vocab_size": 154880,
                "padding_size": 64,
                "embedding_dim": 6144,
                "bias": None,
            }.items():
                common._same(getattr(head, key), expected, "head native field " + key)
            source_tensor = full._read_source_tensor(args.model_root, "lm_head.weight")
            common._same(
                [str(source_tensor.dtype), list(source_tensor.shape)],
                ["torch.bfloat16", [154880, 6144]],
                "head native source tensor",
            )
            common._same(
                tensor_bytes(source_tensor) == weight_raw,
                True,
                "head native source equals actual Package",
            )
            loader = getattr(head.weight, "weight_loader", None)
            if (
                getattr(loader, "__func__", None)
                is not embedding.VocabParallelEmbedding.weight_loader
            ):
                raise common.QkvProbeError("head actual native weight loader differs")
            loader(head.weight, source_tensor)
            del source_tensor
            gc.collect()
            process_weights_after_loading(
                head, config.model_config, torch.device("cuda:0")
            )
            weight_metadata = _tensor(head.weight)
            common._same(
                [
                    weight_metadata[key]
                    for key in (
                        "dtype",
                        "shape",
                        "element_strides",
                        "storage_offset",
                        "storage_bytes",
                        "device",
                    )
                ],
                ["torch.bfloat16", [154880, 6144], [6144, 1], 0, 1903165440, "cuda:0"],
                "head finalized native layout",
            )
            common._same(
                tensor_bytes(head.weight) == weight_raw,
                True,
                "head finalized native weight equals Package",
            )
            processor = logits_processor.LogitsProcessor(154880)
            if type(processor) is not logits_processor.LogitsProcessor:
                raise common.QkvProbeError("head actual LogitsProcessor type differs")
            settings = {
                name: getattr(processor, name)
                for name in (
                    "scale",
                    "soft_cap",
                    "vocab_size",
                    "org_vocab_size",
                    "logits_as_input",
                    "use_all_gather",
                )
            }
            common._same(
                {
                    name: settings[name]
                    for name in (
                        "scale",
                        "soft_cap",
                        "vocab_size",
                        "org_vocab_size",
                        "logits_as_input",
                    )
                },
                {
                    "scale": 1.0,
                    "soft_cap": None,
                    "vocab_size": 154880,
                    "org_vocab_size": 154880,
                    "logits_as_input": False,
                },
                "head LogitsProcessor settings",
            )
            common._same(
                str(processor.head_dtype), "torch.bfloat16", "head effective head dtype"
            )
            methods = {}
            for name, function, source in (
                (
                    "constructor",
                    embedding.ParallelLMHead.__init__,
                    "vocab_parallel_embedding.py",
                ),
                ("weight_loader", loader.__func__, "vocab_parallel_embedding.py"),
                (
                    "apply",
                    head.quant_method.apply.__func__,
                    "vocab_parallel_embedding.py",
                ),
                (
                    "processor_forward",
                    processor.forward.__func__,
                    "logits_processor.py",
                ),
                ("apply_head", processor._apply_head.__func__, "logits_processor.py"),
                ("gemm", utils.default_unquantized_gemm, "utils.py"),
                ("dispatch", utils.dispatch_unquantized_gemm, "utils.py"),
            ):
                methods[name] = callable_identity(
                    function, "vllm/model_executor/layers/" + source
                )
            hidden = (
                torch.frombuffer(
                    bytearray(payloads["normalized_hidden"]), dtype=torch.bfloat16
                )
                .to("cuda:0")
                .reshape(1, 6144)
            )
            before = blas_facts()
            stream = torch.cuda.current_stream(0).cuda_stream

            def capture_call(function, x, w, bias):
                torch.cuda.synchronize(0)
                common._same(
                    remember("input_before", x) == payloads["normalized_hidden"],
                    True,
                    "head uploaded normalized input",
                )
                result = function(x, w, bias)
                torch.cuda.synchronize(0)
                remember("head_projection", result)
                common._same(
                    remember("input_after", x) == payloads["normalized_hidden"],
                    True,
                    "head input is readonly",
                )
                common._same(
                    blas_facts(), before, "head unchanged BLAS policy/workspace"
                )
                common._same(
                    torch.cuda.current_stream(0).cuda_stream,
                    stream,
                    "head unchanged caller stream",
                )
                return result

            with observe_head(
                torch, embedding, utils, hidden, head.weight, capture_call
            ) as calls:
                logits = processor(head, hidden)
            logits_raw = remember("logits", logits)
            common._same(
                logits_raw == _read(args.output / "head_projection.bin", 309760),
                True,
                "head processor keeps all BF16 logits",
            )
            remember("greedy", torch.argmax(logits[0]).reshape(1))
            common._same(
                tensor_bytes(head.weight) == weight_raw,
                True,
                "head native weight remains readonly",
            )
            torch.cuda.synchronize(0)
            memory = {
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
                "rss_bytes": load._rss_bytes(),
            }
            profile_identity = profile.identity
            libraries = {}
            for name, mapped in kw.mapped_library_paths(
                Path("/proc/self/maps").read_text()
            ).items():
                path = Path(mapped).resolve(strict=True)
                expected_path = (
                    site
                    / ("torch/lib" if name == "libtorch_cuda.so" else "nvidia/cu13/lib")
                    / name
                )
                common._same(
                    str(path),
                    str(expected_path.resolve(strict=True)),
                    "head actual BLAS library path",
                )
                digest = operands._file_sha256(path)
                common._same(
                    digest, kw._LIBRARIES[name], "head actual BLAS library hash"
                )
                libraries[name] = {
                    "mapped_path": mapped,
                    "path": str(path),
                    "sha256": digest,
                    "bytes": path.stat().st_size,
                }
    _metadata(args)
    common._same(_sources(), sources, "head unchanged sources")
    load_input(args.input_receipt, args.expected_input_receipt_sha256)
    common._json(
        args.output / "worker.json",
        {
            "schema_version": 1,
            "kind": "glm-moe-dsa-lm-head-measurement",
            "worker_execution_completed": True,
            "measurement_completed": False,
            "parity_verified": False,
            "full_layer_qualified": False,
            "full_model": False,
            "scope": "official native LM head on authenticated layer0-prefix final hidden; not full78 logits or ModelRuntime",
            "input_receipt_sha256": args.expected_input_receipt_sha256,
            "input_reference": input_receipt,
            "package_verification": package["verification"],
            "package_reads": selected,
            "native_weight": {
                "tensor": weight_metadata,
                "source": source_identity,
                "sha256": aot.sha256(weight_raw),
                "native_parameter_matches_package": True,
                "readonly": True,
            },
            "source_sha256": sources,
            "vllm_source_extension": _HEAD_SOURCES,
            "finalizer": finalizer,
            "actual_callables": methods,
            "actual_quant_method": "UnquantizedEmbeddingMethod",
            "head_dtype": str(processor.head_dtype),
            "processor_settings": settings,
            "head_tp_size": head.tp_size,
            "head_vocab_padded": head.num_embeddings_padded,
            "torch_git_version": torch.version.git_version,
            "worker_reference_profile": profile_identity,
            "norm_executed_by_this_probe": False,
            "calls": calls,
            "warmup_calls": 0,
            "raw_artifacts": artifacts,
            "blas_configuration": before,
            "caller_stream": stream,
            "loaded_libraries": libraries,
            "memory": memory,
            "public_blas_api": None,
            "algorithm": None,
            "algorithm_workspace_bytes": None,
            "vendor_log_interpretation_pending": True,
            "plan_workspace_qualified": False,
            "launch_allocation_trace": False,
            "complete_uma_budget_proven": False,
            "unhooked_chain": False,
        },
    )


def _publish(args, staging, sources):
    receipt = json.loads(
        _read(staging / "worker.json", 4 * 1024 * 1024), object_pairs_hook=_object
    )
    input_receipt, inputs = load_input(
        args.input_receipt, args.expected_input_receipt_sha256
    )
    for key, expected in {
        "schema_version": 1,
        "kind": "glm-moe-dsa-lm-head-measurement",
        "worker_execution_completed": True,
        "measurement_completed": False,
        "parity_verified": False,
        "full_layer_qualified": False,
        "full_model": False,
        "input_receipt_sha256": args.expected_input_receipt_sha256,
        "source_sha256": sources,
        "calls": {"dispatch_calls": 1, "linear_calls": 1},
        "warmup_calls": 0,
        "head_dtype": "torch.bfloat16",
        "head_tp_size": 1,
        "head_vocab_padded": 154880,
        "actual_quant_method": "UnquantizedEmbeddingMethod",
        "worker_reference_profile": input_receipt["worker_reference_profile"],
        "input_reference": input_receipt,
        "norm_executed_by_this_probe": False,
        "public_blas_api": None,
        "algorithm": None,
        "algorithm_workspace_bytes": None,
        "vendor_log_interpretation_pending": True,
        "plan_workspace_qualified": False,
        "launch_allocation_trace": False,
        "complete_uma_budget_proven": False,
        "unhooked_chain": False,
    }.items():
        common._same(receipt.get(key), expected, "head worker receipt " + key)
    common._same(
        receipt["package_verification"]["model_index_sha256"],
        MODEL_ROOT_SHA256,
        "head worker Package root",
    )
    common._same(
        sorted(receipt["raw_artifacts"]), sorted(_OUTPUTS), "head output roles"
    )
    raw = {}
    for role, (size, dtype, shape, strides) in _OUTPUTS.items():
        row = receipt["raw_artifacts"][role]
        common._same(
            [row["role"], row["file"], row["bytes"], row["finite"]],
            [role, role + ".bin", size, True],
            "head output artifact metadata",
        )
        common._same(
            [
                row["tensor"][key]
                for key in (
                    "dtype",
                    "shape",
                    "element_strides",
                    "storage_offset",
                    "storage_bytes",
                    "device",
                )
            ],
            [dtype, shape, strides, 0, size, "cuda:0"],
            "head output tensor metadata",
        )
        payload = _read(staging / row["file"], size)
        common._same(
            [len(payload), aot.sha256(payload)],
            [size, row["sha256"]],
            "head output raw closure",
        )
        if dtype == "torch.bfloat16" and any(
            bits & 0x7F80 == 0x7F80 for (bits,) in struct.iter_unpack("<H", payload)
        ):
            raise common.QkvProbeError("head worker output is nonfinite")
        raw[role] = payload
    common._same(
        raw["input_before"] == inputs["normalized_hidden"] == raw["input_after"],
        True,
        "head exact normalized input before/after",
    )
    common._same(
        raw["head_projection"] == raw["logits"], True, "head complete logits crop"
    )
    if not 0 <= struct.unpack("<q", raw["greedy"])[0] < 154880:
        raise common.QkvProbeError("head greedy token is outside vocabulary")
    log = _read(staging / "cublas.log", 16 * 1024 * 1024)
    if not log:
        raise common.QkvProbeError("head public cuBLAS log is empty")
    receipt["log_artifacts"] = [
        aot.artifact_receipt("raw_log", name, staging)
        for name in ("cublas.log", "worker.stdout.log", "worker.stderr.log")
    ]
    common._same(_sources(), sources, "head sources unchanged after worker exit")
    receipt["measurement_completed"] = True
    common._json(staging / "measurement.pending.json", receipt)
    aot.publish_staging_directory(staging, args.output)
    # The final marker is the last fallible operation, after successful child
    # teardown, hash checks and the shared directory publisher's durability gate.
    (args.output / "measurement.pending.json").replace(args.output / "measurement.json")


def _parent(args):
    args.output = args.output.absolute()
    if args.output.exists() or any(
        part.is_symlink() for part in (args.output, *args.output.parents)
    ):
        raise common.QkvProbeError("head output must be a fresh non-symlink directory")
    load_input(args.input_receipt, args.expected_input_receipt_sha256)
    sources = _sources()
    staging = Path(tempfile.mkdtemp(prefix=".lm-head-", dir=args.output.parent))
    environment = {**os.environ, **kw._vendor_environment(staging)}
    # Detailed Lt logging correlated with exit-time heap corruption in this
    # exact image. Do not inherit it, bypass teardown, or alter math/workspace.
    for name in ("CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_MASK", "CUBLASLT_LOG_FILE"):
        environment.pop(name, None)
    command = [sys.executable, str(Path(__file__).resolve()), "--worker"]
    for name in (
        "input_receipt",
        "package",
        "model_root",
        "vllm_source",
        "image_binding",
        "output",
    ):
        command += [
            "--" + name.replace("_", "-"),
            str(staging if name == "output" else getattr(args, name).absolute()),
        ]
    command += [
        "--expected-input-receipt-sha256",
        args.expected_input_receipt_sha256,
        "--expected-model-root-sha256",
        args.expected_model_root_sha256,
    ]
    try:
        with (
            (staging / "worker.stdout.log").open("xb") as stdout,
            (staging / "worker.stderr.log").open("xb") as stderr,
        ):
            child = subprocess.run(
                command,
                env=environment,
                stdout=stdout,
                stderr=stderr,
                timeout=300,
                check=False,
            )
        if child.returncode:
            raise common.QkvProbeError(
                f"head worker failed with exit {child.returncode}; retained {staging}"
            )
        _publish(args, staging, sources)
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
    for name in (
        "input-receipt",
        "package",
        "model-root",
        "vllm-source",
        "image-binding",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-input-receipt-sha256", required=True)
    parser.add_argument("--expected-model-root-sha256", required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        common._same(
            args.expected_model_root_sha256, MODEL_ROOT_SHA256, "head Model root"
        )
        load_input(args.input_receipt, args.expected_input_receipt_sha256)
        _worker(args) if args.worker else _parent(args)
        return 0
    except Exception as error:  # noqa: BLE001 -- CUDA/import failures must exit without acceptance
        print(json.dumps({"measurement_completed": False, "error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
