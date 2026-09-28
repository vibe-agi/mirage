"""Recover the frozen layer-0 M=2 suffix and capture its real Norm/RoPE seam.

This is an offline reference worker.  It authenticates two retained official
boundary captures, restores their byte-identical prefix caches, and executes
only the fixed ``[358, 2776]`` suffix at positions ``[2048, 2049]``.  No part of
this module is an online Runtime dependency or an alternative model path.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import os
import re
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

PARENT = Path(__file__).resolve().parent.parent
REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO / "src"), str(PARENT)]

import layer_forward_probe as forward
import layer_load_probe as load
import reference_profile
from full_generation_reference.capture import encoded, json_object, load_raw, read_regular, save_raw, sha
from mtp_reference import capture as pinned
from target_batch_reference import boundary
from target_batch_reference import capture as batch


REFERENCE_RECEIPT_SHA256 = {
    "a": "f953f7c495d77ae3eec98002762b504e6c78f00337f450459c7a21f1b97371d3",
    "b": "8defca94733eb4da52b396328d539a4322e0b79ae3b98d27e6143c5addb028ab",
}
NORM_CUBIN_SHA256 = "c0c8b7294ca5e4c2e1028f6a054cc0c1e434a607975e4ef1d1baf54105bef48a"
NORM_CUBIN_BYTES = 67_312
NORM_PROBE_SHA256 = "e089fa48cd3a50b0b3cb583fa7fac15e9613a5792fc3cb05c5c79752170d4891"
TOKENS = (358, 2776)
POSITIONS = (2048, 2049)
MAX_POSITIONS = 2112
TOPK = 2048
MEMORY_CEILING = 96 * 1024**3

_ARTIFACT_SPECS = {
    "hidden": ("hidden.bin", "BF16", [2, 6144], [6144, 1], 24_576),
    "residual": ("residual.bin", "BF16", [2, 6144], [6144, 1], 24_576),
    "indexer_wk": ("indexer-wk.bin", "BF16", [2, 160], [160, 1], 640),
    "indexer_logits": (
        "indexer-logits.bin",
        "F32",
        [2, MAX_POSITIONS],
        [MAX_POSITIONS, 1],
        16_896,
    ),
    "mqa_query": (
        "mqa-query.bin",
        "BF16",
        [2, 64, 576],
        [36_864, 576, 1],
        147_456,
    ),
    "topk": ("topk.bin", "I32", [2, TOPK], [TOPK, 1], 16_384),
}
_CACHE_SPECS = {
    "model.layers.0.self_attn.attn": {
        "ordinal": 0,
        "layout": {
            "backend": "FLASHINFER_MLA_SPARSE_SM120",
            "shape": [33, 64, 656],
            "dtype": "torch.uint8",
            "page_size_bytes": 41_984,
            "storage_block_size": 64,
            "kernel_block_size": 64,
            "physical_blocks_per_logical_page": 1,
            "cache_dtype_str": "fp8_ds_mla",
            "logical_pages": 33,
            "max_positions": MAX_POSITIONS,
        },
        "bytes": 1_385_472,
    },
    "model.layers.0.self_attn.indexer.k_cache": {
        "ordinal": 1,
        "layout": {
            "backend": "DEEPSEEK_V32_INDEXER",
            "shape": [33, 64, 132],
            "dtype": "torch.uint8",
            "page_size_bytes": 8_448,
            "storage_block_size": 64,
            "kernel_block_size": 64,
            "physical_blocks_per_logical_page": 1,
            "cache_dtype_str": "auto",
            "logical_pages": 33,
            "max_positions": MAX_POSITIONS,
        },
        "bytes": 278_784,
    },
}
_CAPTURE_SPECS = {
    "attention_input": ("BF16", [2, 6144]),
    "qkv_combined": ("BF16", [2, 2624]),
    "q_c": ("BF16", [2, 2048]),
    "kv_c": ("BF16", [2, 512]),
    "k_pe": ("BF16", [2, 64]),
    "index_k": ("BF16", [2, 128]),
    "positions": ("I64", [2]),
    "slot_mapping": ("I64", [2]),
    "q_gamma": ("BF16", [2048]),
    "kv_gamma": ("BF16", [512]),
    "k_weight": ("F32", [128]),
    "k_bias": ("F32", [128]),
    "kpe_rope_rows": ("BF16", [2, 64]),
    "index_rope_rows": ("BF16", [2, 64]),
    "topk_before": ("I32", [2, TOPK]),
    "normalized_q_c": ("BF16", [2, 2048]),
}
_TORCH_DTYPES = {
    "BF16": "torch.bfloat16",
    "F32": "torch.float32",
    "I32": "torch.int32",
    "I64": "torch.int64",
}


class NormRopeSuffixError(RuntimeError):
    """The immutable snapshot or recovered official execution differed."""


def _same(actual, expected, label: str) -> None:
    if type(actual) is not type(expected) or actual != expected:
        raise NormRopeSuffixError(label + " differs")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha_field(value: object, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise NormRopeSuffixError(label + " is not a lowercase SHA-256")
    return value


def _expected_fixture() -> dict[str, object]:
    fixture = boundary.target_fixture(2)
    return {
        "prefix_length": boundary.PREFIX_LENGTH,
        "prefix_palette": list(boundary.PREFIX_PALETTE),
        "suffix_ids": list(fixture["suffix_ids"]),
        "suffix": boundary.boundary_descriptor(
            boundary.PREFIX_LENGTH, TOPK, fixture["suffix_positions"]
        ),
        "continuation_id": fixture["continuation_id"],
        "continuation_position": fixture["continuation_position"],
    }


def _load_typed(directory: Path, record: object, spec: tuple, label: str) -> bytes:
    if not isinstance(record, dict):
        raise NormRopeSuffixError(label + " descriptor is absent")
    file_name, dtype, shape, strides, length = spec
    _sha_field(record.get("sha256"), label + " descriptor SHA-256")
    _same(
        {key: value for key, value in record.items() if key != "sha256"},
        {
            "file": file_name,
            "dtype": dtype,
            "shape": shape,
            "element_strides": strides,
            "bytes": length,
        },
        label + " descriptor",
    )
    try:
        return load_raw(directory, record)
    except (OSError, RuntimeError, ValueError) as error:
        raise NormRopeSuffixError(label + " bytes cannot be admitted") from error


def load_reference(root: Path, expected_receipt_sha256: str, label: str) -> dict[str, object]:
    """Authenticate one retained boundary root and detach every required byte."""

    _sha_field(expected_receipt_sha256, label + " receipt SHA-256")
    root = Path(root).absolute()
    try:
        receipt_raw = read_regular(root / "receipt.json", 1 << 20)
    except (OSError, RuntimeError, ValueError) as error:
        raise NormRopeSuffixError(label + " receipt cannot be admitted") from error
    _same(sha(receipt_raw), expected_receipt_sha256, label + " receipt SHA-256")
    receipt = json_object(receipt_raw)
    for key, expected in {
        "schema_version": 1,
        "kind": "glm53-753b-target-layer0-m2-topk-boundary",
        "status": "diagnostic-complete",
        "fixture": _expected_fixture(),
    }.items():
        _same(receipt.get(key), expected, label + " " + key)
    _same(
        (receipt.get("target") or {}).get("model_id"),
        pinned.MODEL_ID,
        label + " model",
    )
    _same(
        (receipt.get("target") or {}).get("revision"),
        pinned.REVISION,
        label + " revision",
    )
    scope = receipt.get("scope")
    if not isinstance(scope, dict):
        raise NormRopeSuffixError(label + " scope is absent")
    for key, expected in {
        "offline_only": True,
        "layer_id": 0,
        "target_batch_size": 2,
        "causal_topk_ranking_exercised": True,
        "canonical_topk_order": True,
        "thresholds_relaxed": False,
    }.items():
        _same(scope.get(key), expected, label + " scope " + key)

    branches = receipt.get("branches")
    branch = branches.get("batched_target") if isinstance(branches, dict) else None
    if not isinstance(branch, dict) or branch.get("directory") != "batched-m2":
        raise NormRopeSuffixError(label + " batched branch is absent")
    directory = root / "batched-m2"
    records = branch.get("artifacts")
    if not isinstance(records, dict) or set(records) != set(_ARTIFACT_SPECS):
        raise NormRopeSuffixError(label + " artifact inventory differs")
    artifacts = {
        role: _load_typed(directory, records[role], spec, label + " " + role)
        for role, spec in _ARTIFACT_SPECS.items()
    }

    cache_records = branch.get("caches")
    if not isinstance(cache_records, dict) or set(cache_records) != set(_CACHE_SPECS):
        raise NormRopeSuffixError(label + " cache inventory differs")
    caches = {}
    for owner, spec in _CACHE_SPECS.items():
        row = cache_records[owner]
        if not isinstance(row, dict):
            raise NormRopeSuffixError(label + " cache descriptor differs")
        _same(row.get("layout"), spec["layout"], label + " " + owner + " layout")
        ordinal = spec["ordinal"]
        typed = (
            f"cache-{ordinal}-before.bin",
            "U8",
            [spec["bytes"]],
            [1],
            spec["bytes"],
        )
        after_typed = (
            f"cache-{ordinal}-after.bin",
            "U8",
            [spec["bytes"]],
            [1],
            spec["bytes"],
        )
        caches[owner] = {
            "layout": copy.deepcopy(row["layout"]),
            "before": _load_typed(
                directory, row.get("before"), typed, label + " " + owner + " before"
            ),
            "after": _load_typed(
                directory,
                row.get("after"),
                after_typed,
                label + " " + owner + " after",
            ),
        }
    prefix = receipt.get("prefix")
    if not isinstance(prefix, dict):
        raise NormRopeSuffixError(label + " prefix receipt is absent")
    _sha_field(prefix.get("cache_sha256"), label + " prefix cache SHA-256")
    return {
        "root": str(root),
        "receipt": receipt,
        "receipt_sha256": expected_receipt_sha256,
        "artifacts": artifacts,
        "caches": caches,
    }


def compare_references(left: dict[str, object], right: dict[str, object]) -> None:
    """Require two independent receipts to bind one identical suffix boundary."""

    for key in ("target", "fixture", "implementation", "load"):
        _same(left["receipt"].get(key), right["receipt"].get(key), key)
    _same(
        left["receipt"]["prefix"].get("cache_sha256"),
        right["receipt"]["prefix"].get("cache_sha256"),
        "prefix cache SHA-256",
    )
    for role in _ARTIFACT_SPECS:
        _same(left["artifacts"][role], right["artifacts"][role], role + " bytes")
    for owner in _CACHE_SPECS:
        _same(left["caches"][owner], right["caches"][owner], owner + " bytes")


def _helper_identity(reference: dict[str, object]) -> dict[str, object]:
    implementation = reference["receipt"]["implementation"]
    expected = implementation.get("helper_source_sha256")
    actual = {
        "capture": pinned._file_sha(Path(batch.__file__).resolve()),
        "layer_forward_probe": pinned._file_sha(Path(forward.__file__).resolve()),
        "layer_load_probe": pinned._file_sha(Path(load.__file__).resolve()),
        "reference_profile": pinned._file_sha(Path(reference_profile.__file__).resolve()),
    }
    _same(actual, expected, "retained helper source identity")
    runner = pinned._file_sha(Path(boundary.__file__).resolve())
    _same(runner, implementation.get("runner_sha256"), "retained boundary runner")
    norm_probe = pinned._file_sha(PARENT / "norm_rope_probe.py")
    _same(norm_probe, NORM_PROBE_SHA256, "Norm/RoPE probe source")
    return {"boundary": runner, "norm_rope_probe": norm_probe, **actual}


def _contiguous_strides(shape: list[int]) -> list[int]:
    result = [1] * len(shape)
    for index in range(len(shape) - 2, -1, -1):
        result[index] = result[index + 1] * shape[index + 1]
    return result


def _capture_tensor(torch, role: str, value, *, expected_strides=None) -> dict[str, object]:
    dtype, shape = _CAPTURE_SPECS[role]
    if (
        str(value.dtype) != _TORCH_DTYPES[dtype]
        or str(value.device) != "cuda:0"
        or list(value.shape) != shape
    ):
        raise NormRopeSuffixError(role + " tensor contract differs")
    if expected_strides is not None and list(value.stride()) != expected_strides:
        raise NormRopeSuffixError(role + " physical strides differ")
    frozen = value.detach().contiguous()
    if frozen.is_floating_point() and not bool(torch.isfinite(frozen.float()).all().item()):
        raise NormRopeSuffixError(role + " contains a non-finite value")
    raw = batch._raw(frozen)
    return {
        "raw": raw,
        "dtype": dtype,
        "shape": shape.copy(),
        "element_strides": _contiguous_strides(shape),
        "actual_view": {
            "element_strides": list(value.stride()),
            "storage_offset": int(value.storage_offset()),
            "storage_bytes": int(value.untyped_storage().nbytes()),
        },
    }


def _same_storage(left, right, byte_offset: int, label: str) -> None:
    if (
        left.untyped_storage().data_ptr() != right.untyped_storage().data_ptr()
        or left.untyped_storage().nbytes() != right.untyped_storage().nbytes()
        or left.data_ptr() != right.data_ptr() + byte_offset
    ):
        raise NormRopeSuffixError(label + " storage alias differs")


@contextmanager
def _observe_norm_rope(torch, layer):
    """Capture one original QKV projection and one original fused Norm/RoPE."""

    import norm_rope_probe as norm
    from vllm.models.deepseek_v32.common import kernels

    native = kernels._fused_norm_rope_kernel
    original = native.run
    captures: dict[str, dict[str, object]] = {}
    qkv = None
    call_count = 0
    kernel_evidence = None

    def remember(role: str, value, *, expected_strides=None) -> None:
        if role in captures:
            raise NormRopeSuffixError("duplicate capture role: " + role)
        captures[role] = _capture_tensor(
            torch, role, value, expected_strides=expected_strides
        )

    def qkv_hook(_module, inputs, result):
        nonlocal qkv
        if qkv is not None or len(inputs) != 1:
            raise NormRopeSuffixError("QKV projection call count differs")
        value = result[0] if isinstance(result, tuple) else result
        qkv = value
        remember("attention_input", inputs[0], expected_strides=[6144, 1])
        remember("qkv_combined", value, expected_strides=[2624, 1])

    def norm_run(*args, **kwargs):
        nonlocal call_count, kernel_evidence
        call_count += 1
        if call_count != 1 or qkv is None:
            raise NormRopeSuffixError("Norm/RoPE did not follow one QKV projection")
        unknown = set(kwargs) - set(norm._ARG_NAMES) - {
            "grid",
            "launch_pdl",
            "num_warps",
            "warmup",
        }
        if unknown or kwargs.get("warmup", False):
            raise NormRopeSuffixError("Norm/RoPE launch options differ")
        actual = dict(
            inspect.signature(native.fn)
            .bind(
                *args,
                **{name: value for name, value in kwargs.items() if name in norm._ARG_NAMES},
            )
            .arguments
        )
        _same(list(actual), norm._ARG_NAMES, "Norm/RoPE source argument order")
        expected_scalars = norm._SCALARS
        for name, expected in {**norm._CONSTANTS, **expected_scalars}.items():
            _same(actual[name], expected, "Norm/RoPE " + name)
        _same(list(kwargs.get("grid", ())), [4, 2], "Norm/RoPE grid")
        _same(kwargs.get("launch_pdl"), False, "Norm/RoPE PDL")
        for role, name, strides in (
            ("q_c", "q_c_ptr", [2624, 1]),
            ("kv_c", "kv_ptr", [2624, 1]),
            ("k_pe", "kpe_ptr", [2624, 1]),
            ("index_k", "index_k_ptr", [160, 1]),
            ("positions", "pos_ptr", [1]),
            ("slot_mapping", "slot_mapping_ptr", [1]),
            ("q_gamma", "q_rms_norm_w_ptr", [1]),
            ("kv_gamma", "kv_rms_norm_w_ptr", [1]),
            ("k_weight", "index_k_layer_norm_w_ptr", [1]),
            ("k_bias", "index_k_layer_norm_bias_ptr", [1]),
        ):
            remember(role, actual[name], expected_strides=strides)
        topk_rows = actual["topk_indices_ptr"][:2]
        if not bool(torch.all(topk_rows == -2).item()):
            raise NormRopeSuffixError("TopK pre-clear sentinel differs")
        remember("topk_before", topk_rows, expected_strides=[TOPK, 1])
        _same(batch._raw(actual["pos_ptr"]), batch._raw(actual["slot_mapping_ptr"]), "position/slot bytes")
        _same(actual["pos_ptr"].tolist(), list(POSITIONS), "Norm/RoPE positions")
        _same(actual["slot_mapping_ptr"].tolist(), list(POSITIONS), "Norm/RoPE slots")
        _same_storage(actual["q_c_ptr"], qkv, 0, "QKV q_c")
        _same_storage(actual["kv_ptr"], qkv, 4096, "QKV kv_c")
        _same_storage(actual["kpe_ptr"], qkv, 5120, "QKV k_pe")
        remember(
            "kpe_rope_rows",
            actual["kpe_rope_cos_sin_cache_ptr"][POSITIONS[0] : POSITIONS[-1] + 1],
            expected_strides=[64, 1],
        )
        remember(
            "index_rope_rows",
            actual["index_k_rope_cos_sin_cache_ptr"][POSITIONS[0] : POSITIONS[-1] + 1],
            expected_strides=[64, 1],
        )
        kernel = original(*args, **kwargs)
        torch.cuda.synchronize()
        remember(
            "normalized_q_c", actual["q_c_out_ptr"], expected_strides=[2048, 1]
        )
        cubin = kernel.asm["cubin"]
        if not isinstance(cubin, bytes):
            raise NormRopeSuffixError("Norm/RoPE cubin is absent")
        _same(len(cubin), NORM_CUBIN_BYTES, "Norm/RoPE cubin bytes")
        _same(_sha256(cubin), NORM_CUBIN_SHA256, "Norm/RoPE cubin SHA-256")
        metadata = dict(kernel.metadata._asdict())
        target = metadata.pop("target")
        _same(
            [target.backend, target.arch, target.warp_size],
            ["cuda", 121, 32],
            "Norm/RoPE compiled target",
        )
        for name, expected in {
            "name": "_fused_norm_rope_kernel",
            "num_warps": 4,
            "num_ctas": 1,
            "shared": 16,
            "global_scratch_size": 0,
            "profile_scratch_size": 0,
            "launch_pdl": False,
        }.items():
            _same(metadata.get(name), expected, "Norm/RoPE metadata " + name)
        _same(kernel.name, "_fused_norm_rope_kernel", "Norm/RoPE entry")
        kernel_evidence = {
            "entry": kernel.name,
            "cubin_bytes": len(cubin),
            "cubin_sha256": _sha256(cubin),
            "target": {"backend": target.backend, "arch": target.arch, "warp_size": target.warp_size},
            "grid": [4, 2, 1],
            "block": [128, 1, 1],
            "shared_memory_bytes": 16,
            "launch_pdl": False,
        }
        return kernel

    hook = layer.self_attn.fused_qkv_a_proj.register_forward_hook(qkv_hook)
    try:
        with patch.object(native, "run", norm_run):
            result = {}
            yield result
            if call_count != 1 or qkv is None or set(captures) != set(_CAPTURE_SPECS):
                raise NormRopeSuffixError("QKV/Norm/RoPE capture inventory differs")
            result.update(captures=captures, kernel=kernel_evidence)
    finally:
        hook.remove()


def _restore_caches(torch, layer, config, reference):
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    reset_workspace_manager()
    init_workspace_manager(torch.device("cuda"))
    caches, layouts = forward._allocate_caches(
        layer, config, max_positions=MAX_POSITIONS
    )
    _same(set(caches), set(_CACHE_SPECS), "actual cache inventory")
    for owner, value in caches.items():
        expected = reference["caches"][owner]
        _same(layouts[owner], expected["layout"], owner + " actual layout")
        raw = expected["before"]
        source = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(value.shape)
        value.copy_(source.to(device="cuda"))
    _same(
        boundary._cache_digest(caches),
        reference["receipt"]["prefix"]["cache_sha256"],
        "restored prefix cache digest",
    )
    return caches, layouts


def _actual_outputs(torch, result, caches, topk) -> dict[str, bytes]:
    hidden, residual, indexer_wk, _, indexer_logits, mqa_query = result
    return {
        "hidden": batch._raw(hidden),
        "residual": batch._raw(residual),
        "indexer_wk": batch._raw(indexer_wk),
        "indexer_logits": batch._raw(indexer_logits),
        "mqa_query": batch._raw(mqa_query),
        "topk": batch._raw(topk[:2]),
        **{owner: batch._raw(value) for owner, value in caches.items()},
    }


def _require_reference_outputs(actual: dict[str, bytes], reference) -> dict[str, object]:
    rows = {}
    for role in _ARTIFACT_SPECS:
        expected = reference["artifacts"][role]
        _same(actual[role], expected, "recovered " + role)
        rows[role] = {"bytes": len(expected), "sha256": _sha256(expected), "byte_exact": True}
    for owner in _CACHE_SPECS:
        expected = reference["caches"][owner]["after"]
        _same(actual[owner], expected, "recovered " + owner)
        rows[owner] = {"bytes": len(expected), "sha256": _sha256(expected), "byte_exact": True}
    return rows


def _publish(output: Path, captures, receipt: dict[str, object], extra=None) -> dict[str, object]:
    if extra is not None:
        if not isinstance(extra, dict) or set(extra) != {"captures", "evidence"}:
            raise NormRopeSuffixError("extra observation is incomplete")
        additions = extra["captures"]
        if (not isinstance(additions, dict) or not additions
                or any(not isinstance(role, str) or not re.fullmatch(r"(?:bmm|query)_[a-z0-9_]+", role)
                       for role in additions)
                or set(additions) & set(captures)):
            raise NormRopeSuffixError("extra observation artifact namespace differs")
        if not isinstance(extra["evidence"], dict) or not extra["evidence"]:
            raise NormRopeSuffixError("extra observation evidence is missing")
        captures = {**captures, **additions}
        receipt["extra_observation"] = extra["evidence"]
    root = pinned._safe_output_root(output)
    artifacts, physical_views = {}, {}
    for role in sorted(captures):
        row = captures[role]
        artifacts[role] = save_raw(
            root,
            role.replace("_", "-"),
            row["raw"],
            row["dtype"],
            row["shape"],
            row["element_strides"],
        )
        physical_views[role] = row["actual_view"]
    receipt["artifacts"] = artifacts
    receipt["physical_views"] = physical_views
    raw = encoded(receipt)
    with (root / "receipt.json").open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return receipt


def run(args, *, extra_observer=None) -> dict[str, object]:
    if "torch" in sys.modules:
        raise NormRopeSuffixError("run the suffix capture before importing Torch")
    references = {
        "a": load_reference(args.reference_a, REFERENCE_RECEIPT_SHA256["a"], "reference A"),
        "b": load_reference(args.reference_b, REFERENCE_RECEIPT_SHA256["b"], "reference B"),
    }
    compare_references(references["a"], references["b"])
    helper_identity = _helper_identity(references["a"])
    model_root = args.source.resolve(strict=True)
    text, _, target_sources = pinned._validate_target(model_root)
    _same(references["a"]["receipt"]["target"]["metadata_sources"], target_sources, "Target metadata")

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="mirage-norm-rope-suffix-") as temporary:
        for variable, name in (("DG_JIT_CACHE_DIR", "deepgemm"), ("TRITON_CACHE_DIR", "triton")):
            directory = Path(temporary) / name
            directory.mkdir()
            os.environ[variable] = str(directory)

        import torch
        import vllm
        from vllm.config import set_current_vllm_config
        from vllm.models.deepseek_v32.attention import DeepseekV32Attention
        from vllm.models.deepseek_v32.nvidia.model import DeepseekV32DecoderLayer
        from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import FlashInferMLASparseSM120Impl

        torch.cuda.set_device(0)
        _same(list(torch.cuda.get_device_capability(0)), [12, 1], "CUDA capability")
        _same(int(text["index_topk"]), TOPK, "Target index_topk")
        vllm_source = args.vllm_source.resolve(strict=True)
        vllm_identity = pinned._verify_vllm_sources(vllm_source)
        old_implementation = references["a"]["receipt"]["implementation"]
        _same(vllm_identity, old_implementation["vllm"], "vLLM identity")
        config = boundary._make_config(model_root, 2)
        torch.cuda.reset_peak_memory_stats()
        with (
            load._single_rank(config),
            set_current_vllm_config(config),
            reference_profile.worker_reference_profile(
                config,
                image_binding=args.image_binding,
                vllm_source=vllm_source,
                pdl_enabled=False,
            ) as profile,
            boundary._canonical_topk_order(),
            forward._loaded_layer(
                model_root,
                0,
                config,
                torch.empty((MAX_POSITIONS, TOPK), dtype=torch.int32, device="cuda"),
            ) as loaded,
        ):
            layer = loaded.module
            if (
                type(layer) is not DeepseekV32DecoderLayer
                or type(layer.self_attn) is not DeepseekV32Attention
                or type(layer.self_attn.impl) is not FlashInferMLASparseSM120Impl
                or layer.self_attn.indexer is None
                or load._is_moe_layer(text, 0)
            ):
                raise NormRopeSuffixError("official layer-0/provider topology differs")
            _same(profile.identity, old_implementation["worker_reference_profile"], "Worker profile")
            # SourceSelection.shards is a tuple in memory and an array in receipts.
            _same(json_object(encoded(loaded.load_receipt)),
                  references["a"]["receipt"]["load"], "layer load")
            caches, layouts = _restore_caches(torch, layer, config, references["a"])
            topk = layer.self_attn.topk_indices_buffer
            topk.fill_(-2)
            descriptor = boundary.boundary_descriptor(
                boundary.PREFIX_LENGTH, TOPK, POSITIONS
            )
            metadata, slots = batch._metadata(layer, layouts, descriptor)
            positions = torch.tensor(POSITIONS, dtype=torch.int64, device="cuda")
            inputs = torch.cat(
                [
                    forward._read_tensor_row(
                        model_root, "model.embed_tokens.weight", token_id
                    ).to(device="cuda", dtype=config.model_config.dtype)
                    for token_id in TOKENS
                ]
            )
            with (
                _observe_norm_rope(torch, layer) as observed,
                (nullcontext() if extra_observer is None
                 else extra_observer(torch, layer)) as extra,
            ):
                result = boundary._execute_observed(
                    layer, config, metadata, slots, positions, inputs, profile
                )
            boundary._ranked_topk(topk[:2], [2049, 2050], TOPK)
            comparisons = _require_reference_outputs(
                _actual_outputs(torch, result, caches, topk), references["a"]
            )

            site = Path(vllm.__file__).resolve(strict=True).parent.parent
            from vllm.model_executor.layers import sparse_attn_indexer as indexer
            from vllm.utils.flashinfer import flashinfer_trtllm_batch_decode_with_kv_cache_mla

            provider = {
                "sparse_indexer": batch._callable_identity(
                    indexer.sparse_attn_indexer, site, vllm_source
                ),
                "sparse_mla_forward": boundary._installed_sm120_callable(
                    type(layer.self_attn.impl).forward_mqa, site, vllm_source
                ),
                "flashinfer_wrapper": batch._callable_identity(
                    flashinfer_trtllm_batch_decode_with_kv_cache_mla,
                    site,
                    vllm_source,
                ),
            }
            _same(provider, old_implementation["provider_callables"], "provider callables")
            sparse_native = boundary._mapped_sparse_mla()
            _same(sparse_native, old_implementation["sparse_mla_native"], "sparse MLA native")
            memory = {
                "allocated_bytes": torch.cuda.memory_allocated(),
                "reserved_bytes": torch.cuda.memory_reserved(),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "rss_bytes": load._rss_bytes(),
            }
            if max(memory.values()) > MEMORY_CEILING:
                raise NormRopeSuffixError("suffix capture exceeded the 96 GiB gate")
            worker_profile = profile.identity
            load_receipt = loaded.load_receipt

    receipt = {
        "schema_version": 1,
        "kind": "glm53-753b-target-layer0-m2-norm-rope-suffix-reference",
        "status": "reference-complete",
        "scope": {
            "offline_only": True,
            "online_runtime_dependency": False,
            "layer_id": 0,
            "prefix_recomputed": False,
            "real_m2_suffix_calls": 1,
            "thresholds_relaxed": False,
            "native_plugin_parity_claimed": False,
        },
        "target": {
            "model_id": pinned.MODEL_ID,
            "revision": pinned.REVISION,
            "metadata_sources": target_sources,
        },
        "fixture": {
            "token_ids": list(TOKENS),
            "positions": list(POSITIONS),
            "slot_mapping": list(POSITIONS),
            "prefix_length": boundary.PREFIX_LENGTH,
        },
        "references": {
            key: {
                "root": value["root"],
                "receipt_sha256": value["receipt_sha256"],
            }
            for key, value in references.items()
        },
        "implementation": {
            "runner_sha256": pinned._file_sha(Path(__file__).resolve()),
            "helper_source_sha256": helper_identity,
            "reference_image": pinned.REFERENCE_IMAGE,
            "reference_image_id": pinned.REFERENCE_IMAGE_ID,
            "vllm": vllm_identity,
            "worker_reference_profile": worker_profile,
            "provider_callables": provider,
            "sparse_mla_native": sparse_native,
            "norm_rope_kernel": observed["kernel"],
            "cuda_device": torch.cuda.get_device_name(0),
            "cuda_capability": list(torch.cuda.get_device_capability(0)),
            "torch_version": torch.__version__,
        },
        "load": load_receipt,
        "whole_suffix_comparison": comparisons,
        "memory": memory,
        "memory_ceiling_bytes": MEMORY_CEILING,
        "elapsed_seconds": time.monotonic() - started,
    }
    return _publish(args.output, observed["captures"], receipt, extra)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--vllm-source", type=Path, required=True)
    parser.add_argument("--image-binding", type=Path, required=True)
    parser.add_argument("--reference-a", type=Path, required=True)
    parser.add_argument("--reference-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = run(args)
    except (NormRopeSuffixError, OSError, RuntimeError, ValueError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 1
    print(
        "status="
        + str(receipt["status"])
        + " hidden_exact="
        + str(receipt["whole_suffix_comparison"]["hidden"]["byte_exact"])
        + " norm_cubin="
        + str(receipt["implementation"]["norm_rope_kernel"]["cubin_sha256"])
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
