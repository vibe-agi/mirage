# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false
"""Publish the fixed eight-Expert routed M=1 CUDA Driver bundle.

This offline-only freezer combines two independently attested DeepGEMM
projection bundles, three clean-room CUDA glue kernels, and the pinned routed
numerical Oracle. The immutable online bundle has no Python, PyTorch, vLLM,
compiler, JIT, repack, or allocation dependency.

The gate is deliberately narrow: official GLM-5.3 layer 3, experts 0..7,
GB10/sm_121, one token, and the frozen four-view Expert Block. Every input is
re-hashed and structurally validated before durable atomic publication.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

_SHARED_TOOLS = str(Path(__file__).resolve().parents[2] / "tools")
if _SHARED_TOOLS not in sys.path:
    sys.path.insert(0, _SHARED_TOOLS)
import aot_freeze_support as _support

FreezeError = _support.AotFreezeError

MODEL_ID = "zai-org/GLM-5.3"
MODEL_REVISION = "187fb9fff6319062325ff825627ef6db084d9bc6"
VLLM_REVISION = "487ecf187d3dfe74d2cf6119a92881dba403c219"
DEEPGEMM_REVISION = "8b1392b978f5a03c828dd1711090d7fb50958b8a"
CUTLASS_REVISION = "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8"
REFERENCE_IMAGE_ID = (
    "sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa"
)
ROUTED_KIND = "mirage-deepgemm-aot-routed-m1-launch-receipt"
ROUTED_OPERATION = "glm_moe_dsa.fp8_e4m3.ue8m0.routed_mlp.m1.v1"
CHILD_KIND = "mirage-deepgemm-aot-launch-receipt"
FIXED_INPUT_ID = "affine-mod257-qdiv64-bf16-v1"
BLOCK_BYTES = 38_043_648
PACK_BYTES = 304_349_184
MAXIMUM_EVIDENCE_BYTES = 512 * 1024 * 1024
GLUE_SOURCE_SHA256 = "586c131786ac236e93d2e38187c84e852d8baf337e71ec6ae6b6c4736855f468"

SOURCE_HASHES = {
    "vllm/model_executor/layers/quantization/utils/fp8_utils.py": (
        "ba29e79fa8ef4060b49111257550643223dbc8047ccde09ca66cb601d279bd90"
    ),
    "csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu": (
        "1ad4e18b627643a32108a40219e21e7fd517aee5ff82f04f3ff7e5e282f34105"
    ),
    "vllm/model_executor/layers/fused_moe/deep_gemm_utils.py": (
        "bfe74bf4c15bc25c27c27031ce708cb0f66d0c1ab1178c4e3f41afa1edd78b6b"
    ),
    "vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py": (
        "16911a64a72eafc26a1bcb544a91f90144d85dc41e3ee57cf20e89925227bbb7"
    ),
    "vllm/utils/deep_gemm.py": (
        "ad35146abb793b6d3e05cb4accb2dbd114b54ef9cc68b11e644f6374e28a954b"
    ),
}

EXPECTED_GLUE_SYMBOLS = (
    "mirage_deepgemm_aot_quantize_hidden_m1",
    "mirage_deepgemm_aot_swiglu_quantize_m1",
    "mirage_deepgemm_aot_weighted_reduce_m1",
)
GLUE_KERNELS = (
    ("quantize_hidden", EXPECTED_GLUE_SYMBOLS[0], [3, 1, 1], [256, 1, 1]),
    ("swiglu_quantize", EXPECTED_GLUE_SYMBOLS[1], [2, 1, 1], [128, 1, 1]),
    ("weighted_reduce", EXPECTED_GLUE_SYMBOLS[2], [6, 1, 1], [256, 1, 1]),
)

ONLINE_CONTRACT = {
    "python": False,
    "pytorch": False,
    "vllm_runtime": False,
    "jit": False,
    "weight_repack": False,
    "launch_time_allocation": False,
}

CHILD_ARGUMENTS = tuple(
    zip(
        (
            "gmem_d",
            "gmem_c",
            "gmem_a_ptr",
            "gmem_b_ptr",
            "grouped_layout",
            "tensor_map_buffer",
            "gmem_workspace",
            "shape_m",
            "shape_n",
            "shape_k",
            "stride_cd_m",
            "stride_cd_n",
            "stride_cd_batch",
            "tensor_map_a",
            "tensor_map_b",
            "tensor_map_sfa",
            "tensor_map_sfb",
            "tensor_map_cd",
        ),
        ("device_pointer",) * 7 + ("u32",) * 6 + ("cu_tensor_map",) * 5,
    )
)

CHILD_ARTIFACT_FILES = {
    "kernel_source": "kernel.cu",
    "kernel_cubin": "kernel.cubin",
    "input_bf16": "input.bf16.raw",
    "input_fp8": "input.fp8.raw",
    "input_scale_i32": "input-scale.i32.raw",
    "expected_bf16": "expected.bf16.raw",
    "build_log": "build.log",
    "deepgemm_license": "LICENSE.DeepGEMM",
    "cutlass_license": "LICENSE.CUTLASS",
    "vllm_license": "LICENSE.vLLM",
}

ORACLE_ARTIFACTS = {
    "input.bf16.raw": ("input_bf16", 12_288),
    "route-ids.i32.raw": ("route_ids_i32", 32),
    "route-weights.f32.raw": ("route_weights_f32", 32),
    "expected-input.fp8.raw": ("expected_input_fp8", 6_144),
    "expected-input-scale.i32.raw": ("expected_input_scale_i32", 192),
    "expected-gate-up.bf16.raw": ("expected_gate_up_bf16", 8_192),
    "expected-activation.fp8.raw": ("expected_activation_fp8", 2_048),
    "expected-activation-scale.i32.raw": (
        "expected_activation_scale_i32",
        64,
    ),
    "expected-route-outputs.bf16.raw": (
        "expected_route_outputs_bf16",
        98_304,
    ),
    "expected-output.bf16.raw": ("expected_output_bf16", 12_288),
}

_DIGEST = re.compile(r"[0-9a-f]{64}")
_VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)")


@dataclass(frozen=True)
class ProjectionSpec:
    role: str
    operation_id: str
    logical_n: int
    logical_k: int
    input_bytes: int
    input_fp8_bytes: int
    input_scale_bytes: int
    expected_bytes: int
    weight: Mapping[str, object]
    scale: Mapping[str, object]


PROJECTIONS = {
    "w13": ProjectionSpec(
        "w13",
        "deepgemm.fp8_e4m3.ue8m0.normal_nt.w13.m1.v1",
        4_096,
        6_144,
        12_288,
        6_144,
        192,
        8_192,
        {
            "role": "w13_weight",
            "offset": 0,
            "bytes": 25_165_824,
            "shape": [4_096, 6_144],
            "element_strides": [6_144, 1],
            "dtype": "F8_E4M3",
        },
        {
            "role": "w13_weight_scale_inv",
            "offset": 25_165_824,
            "bytes": 196_608,
            "shape": [4_096, 12],
            "element_strides": [1, 4_096],
            "dtype": "I32",
        },
    ),
    "w2": ProjectionSpec(
        "w2",
        "deepgemm.fp8_e4m3.ue8m0.normal_nt.w2.m1.v1",
        6_144,
        2_048,
        4_096,
        2_048,
        64,
        12_288,
        {
            "role": "w2_weight",
            "offset": 25_362_432,
            "bytes": 12_582_912,
            "shape": [6_144, 2_048],
            "element_strides": [2_048, 1],
            "dtype": "F8_E4M3",
        },
        {
            "role": "w2_weight_scale_inv",
            "offset": 37_945_344,
            "bytes": 98_304,
            "shape": [6_144, 4],
            "element_strides": [1, 6_144],
            "dtype": "I32",
        },
    ),
}


@dataclass(frozen=True)
class PackageIdentity:
    index_sha256: str
    pack_sha256: str
    block_sha256: tuple[str, ...]


@dataclass(frozen=True)
class SourceIdentity:
    vllm_root: Path
    deepgemm_root: Path
    cutlass_root: Path
    source_sha256: Mapping[str, str]
    vllm_license: bytes
    deepgemm_license: bytes
    cutlass_license: bytes


@dataclass(frozen=True)
class ChildIdentity:
    role: str
    root: Path
    receipt: Mapping[str, object]
    receipt_bytes: bytes
    receipt_sha256: str
    launch_recipe_sha256: str
    artifacts: Mapping[str, bytes]
    toolchain: Mapping[str, object]
    extension_sha256: str


@dataclass(frozen=True)
class OracleIdentity:
    root: Path
    artifacts: Mapping[str, bytes]
    package: PackageIdentity


@dataclass(frozen=True)
class GlueBuild:
    source: bytes
    cubin: bytes
    nvcc_version: str
    cuda_toolkit_version: int
    compiler_command_sha256: str
    build_log: bytes


def _fail(message: str) -> NoReturn:
    _support.fail(message)


def _object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(f"{label} must be an object")
    return value


def _array(value: object, label: str) -> list[Any]:
    if not isinstance(value, list):
        _fail(f"{label} must be an array")
    return value


def _exact_keys(value: Mapping[str, object], keys: Iterable[str], label: str) -> None:
    expected = set(keys)
    observed = set(value)
    if observed != expected:
        _fail(
            f"{label} has missing or unknown fields: "
            f"missing={sorted(expected - observed)!r}, "
            f"unknown={sorted(observed - expected)!r}"
        )


def _integer(value: object, label: str, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(f"{label} must be an integer")
    if value < 0 or (value == 0 and not allow_zero):
        requirement = "non-negative" if allow_zero else "positive"
        _fail(f"{label} must be {requirement}")
    return value


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        _fail(f"{label} must be a non-empty string")
    return value


def _digest(value: object, label: str) -> str:
    result = _string(value, label)
    if _DIGEST.fullmatch(result) is None:
        _fail(f"{label} must be a lowercase SHA-256")
    return result


def _safe_basename(value: object, label: str) -> str:
    result = _string(value, label)
    if result in (".", "..") or "/" in result or "\\" in result:
        _fail(f"{label} must be a safe basename")
    return result


def _regular(path: Path, label: str) -> Path:
    if not path.is_file() or path.is_symlink():
        _fail(f"{label} must be a regular non-symlink file: {path}")
    return path


def _load_json(path: Path, label: str) -> dict[str, Any]:
    _regular(path, label)
    payload = path.read_bytes()
    return _parse_json(payload, label)


def _parse_json(payload: bytes, label: str) -> dict[str, Any]:
    if len(payload) > 4 * 1024 * 1024:
        _fail(f"{label} exceeds the bounded receipt size")
    try:
        return _object(json.loads(payload), label)
    except json.JSONDecodeError as error:
        raise FreezeError(f"invalid {label}: {error.msg}") from error


def _require_equal(observed: object, expected: object, label: str) -> None:
    if observed != expected:
        _fail(f"{label} differs from the pinned contract")


def _require_exact_tree(root: Path, expected_files: Iterable[str], label: str) -> None:
    if not root.is_dir() or root.is_symlink():
        _fail(f"{label} root must be a non-symlink directory")
    expected = set(expected_files)
    observed = set()
    for entry in root.iterdir():
        if not entry.is_file() or entry.is_symlink():
            _fail(f"{label} contains a non-regular entry: {entry.name}")
        observed.add(entry.name)
    if observed != expected:
        _fail(
            f"{label} file set differs: missing={sorted(expected - observed)!r}, "
            f"unknown={sorted(observed - expected)!r}"
        )


def _fixed_input_bytes() -> bytes:
    payload = bytearray()
    for index in range(6_144):
        mixed = (index * 73 + 19) % 257
        value = struct.unpack("<f", struct.pack("<f", (mixed - 128) / 64.0))[0]
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        bits += 0x7FFF + ((bits >> 16) & 1)
        payload.extend(struct.pack("<H", bits >> 16))
    return bytes(payload)


def _expected_package_metadata() -> Mapping[str, object]:
    return {
        "schema_version": 1,
        "package_kind": "mirage-expert-execution-package",
        "scope": "routed-experts",
        "compiler_id": "mirage-glm-moe-dsa-fp8-deepgemm-compiler-v1",
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "target_sm": "sm_121",
        "kernel_id": "glm_moe_dsa.fp8_routed_expert.v1",
        "kernel_plugin_abi": 1,
        "quantization_id": "glm-moe-dsa-fp8-block128-e8m0-v1",
        "alignment": 4_096,
        "pack_gap_bytes": 0,
        "arena_slot_bytes": BLOCK_BYTES,
        "data_bytes": PACK_BYTES,
        "padding_bytes": 0,
        "pack_bytes": PACK_BYTES,
    }


def _validate_package(root: Path) -> PackageIdentity:
    if root.is_symlink() or not root.is_dir():
        _fail("Expert Package root must be a non-symlink directory")
    root = root.resolve(strict=True)
    index_path = _regular(root / "index.json", "Expert Package index")
    pack_path = _regular(root / "experts.pack", "Expert Package data")
    index_bytes = index_path.read_bytes()
    index = _parse_json(index_bytes, "Expert Package index")
    for name, expected in _expected_package_metadata().items():
        _require_equal(index.get(name), expected, f"package.{name}")
    declared_pack_sha = _digest(index.get("pack_sha256"), "package.pack_sha256")
    if pack_path.stat().st_size != PACK_BYTES:
        _fail("Expert Package byte extent differs")
    blocks = _array(index.get("blocks"), "package.blocks")
    if len(blocks) != 8:
        _fail("package.blocks must contain exactly eight Expert Blocks")
    block_hashes: list[str] = []
    pack_digest = hashlib.sha256()
    with pack_path.open("rb") as stream:
        for slot, raw in enumerate(blocks):
            block = _object(raw, f"package.blocks[{slot}]")
            expected = {
                "layer_id": 3,
                "expert_id": slot,
                "pack_offset": slot * BLOCK_BYTES,
                "useful_bytes": BLOCK_BYTES,
                "stored_bytes": BLOCK_BYTES,
                "padding_bytes": 0,
            }
            for name, expected_value in expected.items():
                _require_equal(
                    block.get(name),
                    expected_value,
                    f"package.blocks[{slot}].{name}",
                )
            block_sha = _digest(block.get("sha256"), f"package.blocks[{slot}].sha256")
            stream.seek(slot * BLOCK_BYTES)
            payload = stream.read(BLOCK_BYTES)
            if len(payload) != BLOCK_BYTES or _support.sha256(payload) != block_sha:
                _fail(f"package.blocks[{slot}] bytes differ")
            pack_digest.update(payload)
            block_hashes.append(block_sha)
        if stream.read(1):
            _fail("Expert Package contains bytes outside the declared Blocks")
    observed_pack_sha = pack_digest.hexdigest()
    if observed_pack_sha != declared_pack_sha:
        _fail("Expert Package SHA-256 differs")
    return PackageIdentity(
        _support.sha256(index_bytes), observed_pack_sha, tuple(block_hashes)
    )


def _validate_sources(
    vllm_root: Path, deepgemm_root: Path, cutlass_root: Path
) -> SourceIdentity:
    vllm_root = vllm_root.resolve(strict=True)
    deepgemm_root = deepgemm_root.resolve(strict=True)
    cutlass_root = cutlass_root.resolve(strict=True)
    _support.require_git_revision(vllm_root, VLLM_REVISION, "vLLM")
    _support.require_git_revision(deepgemm_root, DEEPGEMM_REVISION, "DeepGEMM")
    _support.require_git_revision(cutlass_root, CUTLASS_REVISION, "CUTLASS")
    observed: dict[str, str] = {}
    for relative, expected in SOURCE_HASHES.items():
        source = _regular(vllm_root / relative, f"pinned vLLM source {relative}")
        digest = _support.file_sha256(source)
        if digest != expected:
            _fail(f"pinned vLLM source SHA-256 differs: {relative}")
        observed[relative] = digest
    return SourceIdentity(
        vllm_root,
        deepgemm_root,
        cutlass_root,
        observed,
        _regular(vllm_root / "LICENSE", "vLLM license").read_bytes(),
        _regular(deepgemm_root / "LICENSE", "DeepGEMM license").read_bytes(),
        _regular(cutlass_root / "LICENSE.txt", "CUTLASS license").read_bytes(),
    )


def _swizzle_name(value: int) -> str:
    if value not in (0, 32, 64, 128):
        _fail("child kernel has an unsupported TMA swizzle")
    return "none" if value == 0 else f"{value}b"


def _tma(
    name: str,
    dtype: str,
    dimensions: Sequence[int],
    strides: Sequence[int],
    box: Sequence[int],
    swizzle: str,
) -> Mapping[str, object]:
    return {
        "name": name,
        "dtype": dtype,
        "rank": 2,
        "global_dimensions": list(dimensions),
        "global_strides_bytes": list(strides),
        "box_dimensions": list(box),
        "element_strides": [1, 1],
        "interleave": "none",
        "swizzle": swizzle,
        "l2_promotion": "256b",
        "oob_fill": "none",
    }


def _expected_child_tma(
    spec: ProjectionSpec, config: Mapping[str, object]
) -> list[Mapping[str, object]]:
    block_m = _integer(config.get("block_m"), "kernel.config.block_m")
    block_n = _integer(config.get("block_n"), "kernel.config.block_n")
    block_k = _integer(config.get("block_k"), "kernel.config.block_k")
    swizzle_a = _integer(
        config.get("swizzle_a_bytes"), "kernel.config.swizzle_a_bytes", True
    )
    swizzle_b = _integer(
        config.get("swizzle_b_bytes"), "kernel.config.swizzle_b_bytes", True
    )
    swizzle_cd = _integer(
        config.get("swizzle_cd_bytes"), "kernel.config.swizzle_cd_bytes", True
    )
    return [
        _tma(
            "a",
            "UINT8",
            [spec.logical_k, spec.logical_n],
            [spec.logical_k],
            [swizzle_a or block_k, block_m],
            _swizzle_name(swizzle_a),
        ),
        _tma(
            "b",
            "UINT8",
            [spec.logical_k, 1],
            [spec.logical_k],
            [swizzle_b or block_k, block_n],
            _swizzle_name(swizzle_b),
        ),
        _tma(
            "sfa",
            "INT32",
            [spec.logical_n, spec.logical_k // 512],
            [spec.logical_n * 4],
            [block_m, 1],
            "none",
        ),
        _tma(
            "sfb",
            "INT32",
            [4, spec.logical_k // 512],
            [16],
            [block_n, 1],
            "none",
        ),
        _tma(
            "cd",
            "BF16",
            [spec.logical_n, spec.logical_n],
            [spec.logical_n * 2],
            [(swizzle_cd // 2) if swizzle_cd else block_n, block_m],
            _swizzle_name(swizzle_cd),
        ),
    ]


def _child_launch_recipe(receipt: Mapping[str, object]) -> str:
    kernel = _object(receipt.get("kernel"), "child.kernel")
    recipe = {
        "operation": receipt.get("operation"),
        "target": receipt.get("target"),
        "kernel_config": kernel.get("config"),
        "launch": kernel.get("launch"),
        "arguments": kernel.get("arguments"),
        "tma_descriptors": receipt.get("tma_descriptors"),
        "expert_block": receipt.get("expert_block"),
        "workspace": receipt.get("workspace"),
    }
    return _support.sha256(_support.canonical_json(recipe))


def _validate_child(
    role: str,
    root: Path,
    sources: SourceIdentity,
    cuda_home: Path,
    package: PackageIdentity,
) -> ChildIdentity:
    spec = PROJECTIONS[role]
    if root.is_symlink() or not root.is_dir():
        _fail(f"{role} child root must be a non-symlink directory")
    root = root.resolve(strict=True)
    receipt_path = _regular(root / "receipt.json", f"{role} child receipt")
    digest_path = _regular(root / "receipt.sha256", f"{role} child digest")
    receipt_bytes = receipt_path.read_bytes()
    receipt_sha = _support.sha256(receipt_bytes)
    if digest_path.read_bytes() != (receipt_sha + "\n").encode("ascii"):
        _fail(f"{role} child receipt SHA-256 differs")
    receipt = _parse_json(receipt_bytes, f"{role} child receipt")
    _exact_keys(
        receipt,
        (
            "schema_version",
            "kind",
            "operation",
            "target",
            "upstream",
            "toolchain",
            "artifacts",
            "kernel",
            "tma_descriptors",
            "expert_block",
            "workspace",
            "numerical_gate",
            "online_contract",
        ),
        f"{role} child receipt",
    )
    _require_equal(receipt.get("schema_version"), 1, f"{role}.schema_version")
    _require_equal(receipt.get("kind"), CHILD_KIND, f"{role}.kind")

    operation = _object(receipt.get("operation"), f"{role}.operation")
    _exact_keys(
        operation,
        (
            "id",
            "logical",
            "effective",
            "swap_ab",
            "with_accumulation",
            "gran_k_a",
            "gran_k_b",
            "split_k",
            "output_dtype",
        ),
        f"{role}.operation",
    )
    expected_operation = {
        "id": spec.operation_id,
        "logical": {"m": 1, "n": spec.logical_n, "k": spec.logical_k},
        "effective": {"m": spec.logical_n, "n": 1, "k": spec.logical_k},
        "swap_ab": True,
        "with_accumulation": False,
        "gran_k_a": 128,
        "gran_k_b": 128,
        "split_k": 1,
        "output_dtype": "BF16",
    }
    _require_equal(operation, expected_operation, f"{role}.operation")

    target = _object(receipt.get("target"), f"{role}.target")
    _exact_keys(
        target,
        (
            "binary_arch",
            "elf_arch",
            "embedded_ptx",
            "device_compute_capability",
            "num_sms",
            "tc_util",
        ),
        f"{role}.target",
    )
    for name, expected in {
        "binary_arch": "sm_120f",
        "elf_arch": "sm_120",
        "embedded_ptx": False,
        "device_compute_capability": [12, 1],
        "num_sms": 48,
    }.items():
        _require_equal(target.get(name), expected, f"{role}.target.{name}")
    tc_util = _integer(target.get("tc_util"), f"{role}.target.tc_util", True)
    if tc_util > 100:
        _fail(f"{role}.target.tc_util exceeds 100")

    upstream = _object(receipt.get("upstream"), f"{role}.upstream")
    _exact_keys(
        upstream,
        (
            "vllm_revision",
            "deepgemm_revision",
            "cutlass_revision",
            "deepgemm_extension_sha256",
            "vllm_wrapper_sha256",
            "vllm_quantizer_sha256",
            "reference_image_id",
        ),
        f"{role}.upstream",
    )
    expected_upstream = {
        "vllm_revision": VLLM_REVISION,
        "deepgemm_revision": DEEPGEMM_REVISION,
        "cutlass_revision": CUTLASS_REVISION,
        "vllm_wrapper_sha256": SOURCE_HASHES["vllm/utils/deep_gemm.py"],
        "vllm_quantizer_sha256": SOURCE_HASHES[
            "vllm/model_executor/layers/quantization/utils/fp8_utils.py"
        ],
        "reference_image_id": REFERENCE_IMAGE_ID,
    }
    for name, expected in expected_upstream.items():
        _require_equal(upstream.get(name), expected, f"{role}.upstream.{name}")
    extension_sha = _digest(
        upstream.get("deepgemm_extension_sha256"),
        f"{role}.upstream.deepgemm_extension_sha256",
    )

    toolchain = _object(receipt.get("toolchain"), f"{role}.toolchain")
    _exact_keys(
        toolchain,
        (
            "nvcc_version",
            "cuda_toolkit_version",
            "driver_version_at_build",
            "online_minimum_driver_version",
            "compiler_command_sha256",
        ),
        f"{role}.toolchain",
    )
    _string(toolchain.get("nvcc_version"), f"{role}.toolchain.nvcc_version")
    if _integer(toolchain.get("cuda_toolkit_version"), f"{role}.cuda") < 12_090:
        _fail(f"{role} child CUDA toolkit predates sm_120f support")
    _integer(toolchain.get("driver_version_at_build"), f"{role}.driver")
    if (
        _integer(toolchain.get("online_minimum_driver_version"), f"{role}.min_driver")
        < 12_090
    ):
        _fail(f"{role} child minimum Driver predates sm_120f support")
    _digest(toolchain.get("compiler_command_sha256"), f"{role}.compiler command")

    artifacts = _array(receipt.get("artifacts"), f"{role}.artifacts")
    if len(artifacts) != len(CHILD_ARTIFACT_FILES):
        _fail(f"{role} child artifacts differ from the exact evidence set")
    by_role: dict[str, bytes] = {}
    expected_sizes = {
        "input_bf16": spec.input_bytes,
        "input_fp8": spec.input_fp8_bytes,
        # Full four-row backing allocation required by the frozen TMA descriptor.
        "input_scale_i32": spec.input_scale_bytes,
        "expected_bf16": spec.expected_bytes,
    }
    for index, raw in enumerate(artifacts):
        artifact = _object(raw, f"{role}.artifacts[{index}]")
        _exact_keys(
            artifact,
            ("role", "file", "bytes", "sha256"),
            f"{role}.artifacts[{index}]",
        )
        artifact_role = _string(artifact.get("role"), f"{role}.artifacts[{index}].role")
        expected_file = CHILD_ARTIFACT_FILES.get(artifact_role)
        if expected_file is None or artifact_role in by_role:
            _fail(f"{role} child has an unknown or duplicate artifact role")
        name = _safe_basename(artifact.get("file"), f"{role}.artifacts[{index}].file")
        _require_equal(name, expected_file, f"{role}.{artifact_role}.file")
        path = _regular(root / name, f"{role} artifact {artifact_role}")
        declared_bytes = _integer(
            artifact.get("bytes"), f"{role}.{artifact_role}.bytes"
        )
        if declared_bytes > MAXIMUM_EVIDENCE_BYTES:
            _fail(f"{role} artifact exceeds the bounded evidence size")
        if artifact_role in expected_sizes:
            _require_equal(
                declared_bytes,
                expected_sizes[artifact_role],
                f"{role}.{artifact_role}.bytes",
            )
        payload = path.read_bytes()
        if len(payload) != declared_bytes:
            _fail(f"{role} artifact size differs: {artifact_role}")
        expected_sha = _digest(artifact.get("sha256"), f"{role}.{artifact_role}.sha256")
        if _support.sha256(payload) != expected_sha:
            _fail(f"{role} artifact SHA-256 differs: {artifact_role}")
        by_role[artifact_role] = payload
    _require_exact_tree(
        root,
        tuple(CHILD_ARTIFACT_FILES.values()) + ("receipt.json", "receipt.sha256"),
        f"{role} child bundle",
    )
    for artifact_role, source_payload in {
        "vllm_license": sources.vllm_license,
        "deepgemm_license": sources.deepgemm_license,
        "cutlass_license": sources.cutlass_license,
    }.items():
        if by_role[artifact_role] != source_payload:
            _fail(f"{role} child {artifact_role} differs from pinned source")

    kernel = _object(receipt.get("kernel"), f"{role}.kernel")
    _exact_keys(
        kernel,
        ("symbol", "config", "launch", "arguments", "launch_recipe_sha256"),
        f"{role}.kernel",
    )
    symbol = _string(kernel.get("symbol"), f"{role}.kernel.symbol")
    config = _object(kernel.get("config"), f"{role}.kernel.config")
    _exact_keys(
        config,
        (
            "block_m",
            "block_n",
            "block_k",
            "load_block_m",
            "load_block_n",
            "store_block_m",
            "num_stages",
            "swizzle_a_bytes",
            "swizzle_b_bytes",
            "swizzle_cd_bytes",
        ),
        f"{role}.kernel.config",
    )
    for name in (
        "block_m",
        "block_n",
        "block_k",
        "load_block_m",
        "load_block_n",
        "store_block_m",
        "num_stages",
    ):
        _integer(config.get(name), f"{role}.kernel.config.{name}")
    _require_equal(
        config.get("load_block_m"),
        config.get("block_m"),
        f"{role}.load_block_m",
    )
    _require_equal(
        config.get("load_block_n"),
        config.get("block_n"),
        f"{role}.load_block_n",
    )
    for name in ("swizzle_a_bytes", "swizzle_b_bytes", "swizzle_cd_bytes"):
        _swizzle_name(_integer(config.get(name), f"{role}.kernel.config.{name}", True))
    _require_equal(config.get("swizzle_cd_bytes"), 0, f"{role}.swizzle_cd_bytes")

    launch = _object(kernel.get("launch"), f"{role}.kernel.launch")
    _exact_keys(
        launch,
        (
            "grid",
            "block",
            "dynamic_smem_bytes",
            "cluster",
            "programmatic_stream_serialization",
        ),
        f"{role}.kernel.launch",
    )
    _require_equal(launch.get("grid"), [48, 1, 1], f"{role}.kernel.launch.grid")
    _require_equal(launch.get("block"), [384, 1, 1], f"{role}.kernel.launch.block")
    _require_equal(launch.get("cluster"), [1, 1, 1], f"{role}.kernel.launch.cluster")
    _integer(launch.get("dynamic_smem_bytes"), f"{role}.dynamic_smem_bytes", True)
    if not isinstance(launch.get("programmatic_stream_serialization"), bool):
        _fail(f"{role}.programmatic_stream_serialization must be boolean")
    arguments = _array(kernel.get("arguments"), f"{role}.kernel.arguments")
    expected_arguments = [
        {"name": name, "type": kind} for name, kind in CHILD_ARGUMENTS
    ]
    _require_equal(arguments, expected_arguments, f"{role}.kernel.arguments")
    _require_equal(
        receipt.get("tma_descriptors"),
        _expected_child_tma(spec, config),
        f"{role}.tma_descriptors",
    )

    expert_block = _object(receipt.get("expert_block"), f"{role}.expert_block")
    expected_block = {
        "bytes": BLOCK_BYTES,
        "alignment": 4_096,
        "weight": dict(spec.weight),
        "scale": dict(spec.scale),
        "oracle_coordinate": {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "layer_id": 3,
            "expert_id": 0,
            "block_sha256": package.block_sha256[0],
        },
    }
    _require_equal(expert_block, expected_block, f"{role}.expert_block")
    _require_equal(
        receipt.get("workspace"),
        {"bytes": 0, "preallocated": True},
        f"{role}.workspace",
    )
    _require_equal(
        receipt.get("numerical_gate"),
        {"cosine_min": 0.9999, "max_abs_max": 0.01},
        f"{role}.numerical_gate",
    )
    _require_equal(receipt.get("online_contract"), ONLINE_CONTRACT, f"{role}.online")
    recipe_sha = _digest(
        kernel.get("launch_recipe_sha256"),
        f"{role}.kernel.launch_recipe_sha256",
    )
    if _child_launch_recipe(receipt) != recipe_sha:
        _fail(f"{role} child launch recipe SHA-256 differs")
    # Inspect exactly the bytes authenticated above.  Inspecting the source path
    # again would leave a validation/copy race in which a replaced file could be
    # inspected while the previously cached (and potentially different) bytes
    # are published.
    with tempfile.TemporaryDirectory(prefix=f"mirage-{role}-cubin-inspect-") as raw:
        frozen_cubin = Path(raw) / "kernel.cubin"
        frozen_cubin.write_bytes(by_role["kernel_cubin"])
        cubin_identity = _support.inspect_single_elf_no_ptx(
            cuda_home, frozen_cubin, "sm_120"
        )
        _require_equal(
            cubin_identity,
            {"elf_arch": "sm_120", "embedded_ptx": False},
            f"{role}.cubin",
        )
        if _support.kernel_entry_symbols(cuda_home, frozen_cubin) != (symbol,):
            _fail(f"{role} child cubin entry differs from its receipt")
    return ChildIdentity(
        role,
        root,
        receipt,
        receipt_bytes,
        receipt_sha,
        recipe_sha,
        by_role,
        toolchain,
        extension_sha,
    )


def _validate_oracle(
    root: Path, package: PackageIdentity, sources: SourceIdentity
) -> OracleIdentity:
    if root.is_symlink() or not root.is_dir():
        _fail("routed Oracle root must be a non-symlink directory")
    root = root.resolve(strict=True)
    expected_files = tuple(ORACLE_ARTIFACTS) + ("oracle.json",)
    _require_exact_tree(root, expected_files, "routed Oracle")
    report = _load_json(root / "oracle.json", "routed Oracle report")
    _exact_keys(
        report,
        (
            "schema_version",
            "kind",
            "status",
            "scope",
            "target",
            "fixture",
            "package",
            "reference",
            "semantics",
            "artifacts",
        ),
        "routed Oracle report",
    )
    expected_root = {
        "schema_version": 1,
        "kind": "mirage-deepgemm-aot-routed-m1-upstream-oracle",
        "status": "pass",
        "scope": "fixed-layer3-experts0-7-direct-primitives-not-router-or-layer",
    }
    for name, expected in expected_root.items():
        _require_equal(report.get(name), expected, f"oracle.{name}")
    _require_equal(
        report.get("target"),
        {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "target_sm": "sm_121",
        },
        "oracle.target",
    )
    input_bytes = _fixed_input_bytes()
    route_ids = struct.pack("<8i", *range(8))
    route_weights = struct.pack(
        "<8f",
        0.25,
        0.1875,
        0.15625,
        0.125,
        0.09375,
        0.078125,
        0.0625,
        0.046875,
    )
    expected_weights = [
        0.25,
        0.1875,
        0.15625,
        0.125,
        0.09375,
        0.078125,
        0.0625,
        0.046875,
    ]
    _require_equal(
        report.get("fixture"),
        {
            "generator_id": FIXED_INPUT_ID,
            "layer_id": 3,
            "expert_ids": list(range(8)),
            "route_weights": expected_weights,
            "hidden_sha256": _support.sha256(input_bytes),
            "route_ids_sha256": _support.sha256(route_ids),
            "route_weights_sha256": _support.sha256(route_weights),
        },
        "oracle.fixture",
    )
    _require_equal(
        report.get("package"),
        {
            "index_sha256": package.index_sha256,
            "pack_sha256": package.pack_sha256,
            "pack_bytes": PACK_BYTES,
            "block_sha256": list(package.block_sha256),
        },
        "oracle.package",
    )
    reference = _object(report.get("reference"), "oracle.reference")
    _exact_keys(
        reference,
        (
            "image_id",
            "vllm_revision",
            "deepgemm_revision",
            "cutlass_revision",
            "source_sha256",
            "cuda_device",
            "compute_capability",
            "torch_version",
        ),
        "oracle.reference",
    )
    for name, expected in {
        "image_id": REFERENCE_IMAGE_ID,
        "vllm_revision": VLLM_REVISION,
        "deepgemm_revision": DEEPGEMM_REVISION,
        "cutlass_revision": CUTLASS_REVISION,
        "source_sha256": dict(sources.source_sha256),
        "compute_capability": [12, 1],
    }.items():
        _require_equal(reference.get(name), expected, f"oracle.reference.{name}")
    _string(reference.get("cuda_device"), "oracle.reference.cuda_device")
    _string(reference.get("torch_version"), "oracle.reference.torch_version")
    _require_equal(
        report.get("semantics"),
        {
            "input_quant": "native-packed-e4m3-ue8m0-group128",
            "w13": "DeepGEMM-fp8-gemm-nt",
            "activation": "pinned-triton-silu-mul-bf16-round",
            "activation_quant": "e4m3-packed-ue8m0-group128",
            "w2": "DeepGEMM-fp8-gemm-nt",
            "reduction": "pinned-ep-gather-fp32-route-order-final-bf16",
            "transient_capture": "last-route-expert7",
            "repeat_bitwise_equal": True,
        },
        "oracle.semantics",
    )

    artifact_rows = _array(report.get("artifacts"), "oracle.artifacts")
    if len(artifact_rows) != len(ORACLE_ARTIFACTS):
        _fail("Oracle artifacts differ from the exact evidence set")
    artifacts: dict[str, bytes] = {}
    for index, raw in enumerate(artifact_rows):
        artifact = _object(raw, f"oracle.artifacts[{index}]")
        _exact_keys(
            artifact,
            ("file", "bytes", "sha256"),
            f"oracle.artifacts[{index}]",
        )
        name = _safe_basename(artifact.get("file"), f"oracle.artifacts[{index}].file")
        if name not in ORACLE_ARTIFACTS or name in artifacts:
            _fail("Oracle has an unknown or duplicate artifact")
        expected_bytes = ORACLE_ARTIFACTS[name][1]
        _require_equal(
            artifact.get("bytes"), expected_bytes, f"oracle artifact {name}.bytes"
        )
        path = _regular(root / name, f"Oracle artifact {name}")
        payload = path.read_bytes()
        if len(payload) != expected_bytes:
            _fail(f"Oracle artifact size differs: {name}")
        declared_sha = _digest(artifact.get("sha256"), f"oracle artifact {name}.sha256")
        if _support.sha256(payload) != declared_sha:
            _fail(f"Oracle artifact SHA-256 differs: {name}")
        artifacts[name] = payload
    if artifacts["input.bf16.raw"] != input_bytes:
        _fail("Oracle fixed BF16 input bytes differ")
    if artifacts["route-ids.i32.raw"] != route_ids:
        _fail("Oracle route ID bytes differ")
    if artifacts["route-weights.f32.raw"] != route_weights:
        _fail("Oracle route weight bytes differ")
    return OracleIdentity(root, artifacts, package)


def _parse_cuda_version(nvcc_version: str) -> int:
    match = _VERSION.fullmatch(nvcc_version)
    if match is None:
        _fail("NVCC version is not major.minor.patch")
    return int(match.group(1)) * 1_000 + int(match.group(2)) * 10


def _compile_once(
    source: Path, cuda_home: Path, build: Path
) -> tuple[bytes, str, tuple[str, ...]]:
    build.mkdir()
    local_source = build / "routed_m1_glue.cu"
    _support.copy_regular_file(source, local_source)
    argv = (
        str(cuda_home / "bin" / "nvcc"),
        "routed_m1_glue.cu",
        "-cubin",
        "-o",
        "routed_m1_glue.cubin",
        "-std=c++20",
        "-O3",
        "-gencode=arch=compute_120f,code=sm_120f",
        "--compiler-options=-fPIC",
    )
    environment = os.environ.copy()
    environment.update({"LC_ALL": "C", "LANG": "C"})
    completed = subprocess.run(
        list(argv),
        cwd=build,
        env=environment,
        check=False,
        shell=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if completed.returncode != 0:
        raise FreezeError("routed glue NVCC failed:\n" + completed.stdout[-8_000:])
    output = _regular(build / "routed_m1_glue.cubin", "compiled routed glue cubin")
    return output.read_bytes(), completed.stdout, argv


def _compile_glue_twice(source: Path, cuda_home: Path, scratch: Path) -> GlueBuild:
    source_payload = _regular(source, "routed glue source").read_bytes()
    if _support.sha256(source_payload) != GLUE_SOURCE_SHA256:
        _fail("routed glue source SHA-256 differs")
    scratch.mkdir()
    frozen_source = scratch / "attested-routed_m1_glue.cu"
    frozen_source.write_bytes(source_payload)
    first, first_log, argv = _compile_once(
        frozen_source, cuda_home, scratch / "compile-a"
    )
    second, second_log, second_argv = _compile_once(
        frozen_source, cuda_home, scratch / "compile-b"
    )
    if argv != second_argv or first != second:
        _fail("two fixed routed glue compilations are not byte-identical")
    cubin = scratch / "routed_m1_glue.cubin"
    cubin.write_bytes(first)
    expected_identity = {"elf_arch": "sm_120", "embedded_ptx": False}
    if (
        _support.inspect_single_elf_no_ptx(cuda_home, cubin, "sm_120")
        != expected_identity
    ):
        _fail("routed glue cubin identity differs")
    entries = _support.kernel_entry_symbols(cuda_home, cubin)
    if len(entries) != 3 or set(entries) != set(EXPECTED_GLUE_SYMBOLS):
        _fail("routed glue cubin must expose exactly the three pinned entries")
    replacements = {
        str(scratch / "compile-a"): "$COMPILE_ROOT",
        str(scratch / "compile-b"): "$COMPILE_ROOT",
        str(cuda_home): "$CUDA_HOME",
    }
    normalized_first = _support.sanitize_text(first_log, replacements)
    normalized_second = _support.sanitize_text(second_log, replacements)
    if normalized_first != normalized_second:
        _fail("two routed glue compiler logs differ after path sanitization")
    nvcc = _support.nvcc_version(cuda_home)
    sanitized_argv = [
        "$CUDA_HOME/bin/nvcc" if index == 0 else argument
        for index, argument in enumerate(argv)
    ]
    command_sha = _support.sha256(_support.canonical_json(sanitized_argv))
    log = {
        "schema_version": 1,
        "kind": "mirage-routed-m1-deterministic-build-log",
        "nvcc_version": nvcc,
        "argv": sanitized_argv,
        "compiler_command_sha256": command_sha,
        "source_sha256": GLUE_SOURCE_SHA256,
        "cubin_sha256": _support.sha256(first),
        "repeat_byte_identical": True,
        "elf_arch": "sm_120",
        "embedded_ptx": False,
        "entry_symbols": sorted(entries),
        "compiler_output": normalized_first,
    }
    return GlueBuild(
        source_payload,
        first,
        nvcc,
        _parse_cuda_version(nvcc),
        command_sha,
        (json.dumps(log, indent=2, sort_keys=True) + "\n").encode(),
    )


def _copy_child(child: ChildIdentity, destination: Path) -> None:
    destination.mkdir()
    for role, name in CHILD_ARTIFACT_FILES.items():
        (destination / name).write_bytes(child.artifacts[role])
    (destination / "receipt.json").write_bytes(child.receipt_bytes)
    (destination / "receipt.sha256").write_bytes(
        (child.receipt_sha256 + "\n").encode("ascii")
    )


def _routed_recipe(receipt: Mapping[str, object]) -> str:
    recipe = {
        "operation": receipt.get("operation"),
        "target": receipt.get("target"),
        "upstream": receipt.get("upstream"),
        "projection_bundles": receipt.get("projection_bundles"),
        "glue": receipt.get("glue"),
        "workspace": receipt.get("workspace"),
        "expert_block": receipt.get("expert_block"),
        "online_contract": receipt.get("online_contract"),
    }
    return _support.sha256(_support.canonical_json(recipe))


def _artifact_rows(staging: Path) -> list[Mapping[str, object]]:
    specifications: list[tuple[str, str]] = [
        ("glue_source", "routed_m1_glue.cu"),
        ("glue_cubin", "routed_m1_glue.cubin"),
    ]
    specifications.extend(
        (role, name) for name, (role, _bytes) in ORACLE_ARTIFACTS.items()
    )
    specifications.extend(
        (
            ("build_log", "build.log"),
            ("vllm_license", "LICENSE.vLLM"),
            ("deepgemm_license", "LICENSE.DeepGEMM"),
            ("cutlass_license", "LICENSE.CUTLASS"),
        )
    )
    return [
        _support.artifact_receipt(role, name, staging) for role, name in specifications
    ]


def _build_receipt(
    staging: Path,
    w13: ChildIdentity,
    w2: ChildIdentity,
    oracle: OracleIdentity,
    sources: SourceIdentity,
    glue: GlueBuild,
) -> dict[str, object]:
    w13_toolchain = w13.toolchain
    w2_toolchain = w2.toolchain
    if w13.extension_sha256 != w2.extension_sha256:
        _fail("w13 and w2 child DeepGEMM extension identities differ")
    for name in (
        "nvcc_version",
        "cuda_toolkit_version",
        "driver_version_at_build",
        "online_minimum_driver_version",
    ):
        _require_equal(
            w13_toolchain.get(name),
            w2_toolchain.get(name),
            f"child toolchain.{name}",
        )
    _require_equal(
        w13_toolchain.get("nvcc_version"),
        glue.nvcc_version,
        "glue/child nvcc_version",
    )
    _require_equal(
        w13_toolchain.get("cuda_toolkit_version"),
        glue.cuda_toolkit_version,
        "glue/child cuda_toolkit_version",
    )
    receipt: dict[str, object] = {
        "schema_version": 1,
        "kind": ROUTED_KIND,
        "operation": {
            "id": ROUTED_OPERATION,
            "hidden_size": 6_144,
            "intermediate_size": 2_048,
            "top_k": 8,
            "group_size": 128,
            "fp8_max": 448.0,
            "activation": "silu",
            "round_swiglu_to_bf16": True,
            "route_reduction": "fp32-route-order",
            "output_dtype": "BF16",
        },
        "target": {
            "binary_arch": "sm_120f",
            "elf_arch": "sm_120",
            "embedded_ptx": False,
            "device_compute_capability": [12, 1],
            "num_sms": 48,
        },
        "upstream": {
            "vllm_revision": VLLM_REVISION,
            "deepgemm_revision": DEEPGEMM_REVISION,
            "cutlass_revision": CUTLASS_REVISION,
            "vllm_fp8_utils_sha256": sources.source_sha256[
                "vllm/model_executor/layers/quantization/utils/fp8_utils.py"
            ],
            "vllm_native_quantizer_sha256": sources.source_sha256[
                "csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu"
            ],
            "vllm_deep_gemm_utils_sha256": sources.source_sha256[
                "vllm/model_executor/layers/fused_moe/deep_gemm_utils.py"
            ],
            "vllm_deep_gemm_moe_sha256": sources.source_sha256[
                "vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py"
            ],
            "reference_image_id": REFERENCE_IMAGE_ID,
        },
        "toolchain": {
            "nvcc_version": glue.nvcc_version,
            "cuda_toolkit_version": glue.cuda_toolkit_version,
            "driver_version_at_build": w13_toolchain["driver_version_at_build"],
            "online_minimum_driver_version": w13_toolchain[
                "online_minimum_driver_version"
            ],
            "compiler_command_sha256": glue.compiler_command_sha256,
        },
        "projection_bundles": [
            {
                "role": "w13",
                "directory": "w13",
                "receipt_sha256": w13.receipt_sha256,
                "launch_recipe_sha256": w13.launch_recipe_sha256,
            },
            {
                "role": "w2",
                "directory": "w2",
                "receipt_sha256": w2.receipt_sha256,
                "launch_recipe_sha256": w2.launch_recipe_sha256,
            },
        ],
        "artifacts": _artifact_rows(staging),
        "glue": {
            "kernels": [
                {
                    "role": role,
                    "symbol": symbol,
                    "grid": grid,
                    "block": block,
                    "dynamic_smem_bytes": 0,
                }
                for role, symbol, grid, block in GLUE_KERNELS
            ]
        },
        "workspace": {
            "layout_id": "glm-moe-dsa-routed-m1-workspace-v1",
            "bytes": 115_200,
            "alignment": 256,
        },
        "expert_block": {
            "layout_id": "glm-moe-dsa-fp8-four-view-block-v1",
            "bytes": BLOCK_BYTES,
            "alignment": 4_096,
        },
        "oracle": {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "layer_id": 3,
            "expert_ids": list(range(8)),
            "package_index_sha256": oracle.package.index_sha256,
            "pack_sha256": oracle.package.pack_sha256,
            "fixed_input_id": FIXED_INPUT_ID,
        },
        "numerical_gate": {
            "cosine_min": 0.9999,
            "normalized_rmse_max": 0.01,
        },
        "online_contract": dict(ONLINE_CONTRACT),
        "launch_recipe_sha256": "",
    }
    receipt["launch_recipe_sha256"] = _routed_recipe(receipt)
    return receipt


def _regular_tree(root: Path, label: str) -> tuple[Mapping[str, Path], tuple[str, ...]]:
    if not root.is_dir() or root.is_symlink():
        _fail(f"{label} must be a non-symlink directory")
    files: dict[str, Path] = {}
    directories: list[str] = []
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            _fail(f"{label} contains a symlink: {relative}")
        if path.is_file():
            files[relative] = path
        elif path.is_dir():
            directories.append(relative)
        else:
            _fail(f"{label} contains a non-regular entry: {relative}")
    return files, tuple(sorted(directories))


def _publish_or_accept_identical(staging: Path, output: Path) -> None:
    """Publish once, or accept a byte-identical already-published bundle."""

    if not output.exists() and not output.is_symlink():
        _support.publish_staging_directory(staging, output)
        return
    if output.is_symlink() or not output.is_dir():
        _fail("existing output is not an immutable routed bundle directory")
    expected, expected_directories = _regular_tree(staging, "staging routed bundle")
    observed, observed_directories = _regular_tree(output, "existing routed bundle")
    if set(expected) != set(observed) or expected_directories != observed_directories:
        _fail("existing routed bundle file set conflicts with requested output")
    for name in sorted(expected):
        if expected[name].stat().st_size != observed[
            name
        ].stat().st_size or _support.file_sha256(
            expected[name]
        ) != _support.file_sha256(observed[name]):
            _fail(f"existing routed bundle conflicts at {name}")
    shutil.rmtree(staging)


def freeze(args: argparse.Namespace) -> None:
    output = Path(args.output).absolute()
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        _fail("existing output is not an immutable routed bundle directory")
    if args.reference_image_id != REFERENCE_IMAGE_ID:
        _fail("reference image ID differs from the pinned offline toolchain")
    package = _validate_package(Path(args.package))
    sources = _validate_sources(
        Path(args.vllm_source_root),
        Path(args.deepgemm_source_root),
        Path(args.cutlass_source_root),
    )
    cuda_home = Path(args.cuda_home).resolve(strict=True)
    oracle = _validate_oracle(Path(args.oracle), package, sources)
    w13 = _validate_child("w13", Path(args.w13_bundle), sources, cuda_home, package)
    w2 = _validate_child("w2", Path(args.w2_bundle), sources, cuda_home, package)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mirage-routed-m1-freeze-") as scratch_raw:
        scratch = Path(scratch_raw)
        glue_source = _regular(Path(args.glue_source), "routed glue source")
        glue = _compile_glue_twice(glue_source, cuda_home, scratch / "glue")
        staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
        try:
            _copy_child(w13, staging / "w13")
            _copy_child(w2, staging / "w2")
            (staging / "routed_m1_glue.cu").write_bytes(glue.source)
            (staging / "routed_m1_glue.cubin").write_bytes(glue.cubin)
            for name, payload in oracle.artifacts.items():
                (staging / name).write_bytes(payload)
            (staging / "build.log").write_bytes(glue.build_log)
            for payload, name in (
                (sources.vllm_license, "LICENSE.vLLM"),
                (sources.deepgemm_license, "LICENSE.DeepGEMM"),
                (sources.cutlass_license, "LICENSE.CUTLASS"),
            ):
                (staging / name).write_bytes(payload)
            receipt = _build_receipt(staging, w13, w2, oracle, sources, glue)
            receipt_bytes = (
                json.dumps(receipt, indent=2, sort_keys=True) + "\n"
            ).encode()
            (staging / "receipt.json").write_bytes(receipt_bytes)
            (staging / "receipt.sha256").write_bytes(
                (_support.sha256(receipt_bytes) + "\n").encode("ascii")
            )
            _publish_or_accept_identical(staging, output)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True)
    parser.add_argument("--oracle", required=True)
    parser.add_argument("--w13-bundle", required=True)
    parser.add_argument("--w2-bundle", required=True)
    parser.add_argument("--glue-source", required=True)
    parser.add_argument("--vllm-source-root", required=True)
    parser.add_argument("--deepgemm-source-root", required=True)
    parser.add_argument("--cutlass-source-root", required=True)
    parser.add_argument("--cuda-home", required=True)
    parser.add_argument("--reference-image-id", required=True)
    parser.add_argument("--output", required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        freeze(args)
    except (FreezeError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
