# pyright: reportMissingImports=false
"""Freeze a pinned-vLLM numerical oracle for Mirage's routed Expert harness.

This is an *offline* acceptance tool.  It deliberately uses Python, PyTorch,
and the pinned vLLM runtime to load/finalize one official decoder layer.  None
of those dependencies are part of Mirage's online execution path.

The tool accepts only the honest eight-distinct-Expert harness gate.  It first
reconstructs the deterministic input independently, verifies the complete
Mirage Package and all eight finalized Expert Blocks byte-for-byte, and only
then runs the same fixed routes through upstream ``forward_modular`` twice.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import struct
import tempfile
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, cast

import layer_forward_probe as forward_support
import layer_load_probe as load_support
import verify_expert_package_oracle as byte_support

if TYPE_CHECKING:
    import torch


class OracleError(RuntimeError):
    """Raised when the fixed fixture or pinned upstream oracle cannot close."""


MODEL_ID = "zai-org/GLM-5.3"
REVISION = "187fb9fff6319062325ff825627ef6db084d9bc6"
CONFIG_SHA256 = "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69"
CHECKPOINT_INDEX_SHA256 = (
    "e0fe7f28c1f853d4824e4d796374e3dacf1fe470988773952c79b063768134bf"
)
SOURCE_LAYOUT_SHA256 = (
    "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb"
)
KERNEL_ID = "glm_moe_dsa.fp8_routed_expert.v1"
QUANTIZATION_ID = "glm-moe-dsa-fp8-block128-e8m0-v1"
TARGET_SM = "sm_121"
PLUGIN_ID = "mirage.glm_moe_dsa.reference_routed_expert.v1"
PLUGIN_IMPLEMENTATION = "scalar-cuda-correctness-reference"
DECODE_WORKSPACE_BYTES = 12_582_912
COMPILER_ID = "mirage-glm-moe-dsa-fp8-deepgemm-compiler-v1"
WORKSPACE_LAYOUT_ID = "deepgemm-dynamic-fp8-group128-v1"
WORKSPACE_BYTES_PER_TOKEN = 20_480
FIXED_GENERATOR_ID = "affine-mod257-qdiv64-bf16-v1"
FIXED_HIDDEN_SHA256 = "7ed931f082f900d554d69bfc4e296729e16af9a68b65d3f3f519bea92cb109aa"
FIXED_ROUTE_IDS = tuple(range(8))
FIXED_ROUTE_WEIGHTS = (
    0.25,
    0.1875,
    0.15625,
    0.125,
    0.09375,
    0.078125,
    0.0625,
    0.046875,
)
HIDDEN_SIZE = 6_144
BLOCK_BYTES = 38_043_648
PACK_BYTES = BLOCK_BYTES * len(FIXED_ROUTE_IDS)
_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
PINNED_VLLM_IMAGE = "ghcr.io/miaai-lab/glm-5.3-flash-2x-dgx-sparks:exl3"
PINNED_VLLM_IMAGE_ID = (
    "sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa"
)
PINNED_VLLM_REVISION = "487ecf187d3dfe74d2cf6119a92881dba403c219"
_OPERANDS = (
    ("w13_weight", "F8_E4M3", [4_096, 6_144], [6_144, 1]),
    ("w13_weight_scale_inv", "I32", [4_096, 12], [1, 4_096]),
    ("w2_weight", "F8_E4M3", [6_144, 2_048], [2_048, 1]),
    ("w2_weight_scale_inv", "I32", [6_144, 4], [1, 6_144]),
)


@dataclass(frozen=True)
class FixedFixture:
    layer_id: int
    layer_expert_ids: tuple[int, ...]
    route_weights: tuple[float, ...]
    hidden_sha256: str
    route_ids_sha256: str
    route_weights_sha256: str
    input_raw_file: str
    package_index_sha256: str
    package_pack_sha256: str
    route_pack_offsets: tuple[int, ...]
    route_block_sha256: tuple[str, ...]


def _fail(message: str) -> NoReturn:
    raise OracleError(message)


def _object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        _fail(f"{label} must be an object")
    return value


def _array(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        _fail(f"{label} must be an array")
    return value


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(f"{label} must be an integer")
    return value


def _string(value: object, label: str) -> str:
    if not isinstance(value, str):
        _fail(f"{label} must be a string")
    return value


def _digest(value: object, label: str) -> str:
    encoded = _string(value, label)
    if _DIGEST.fullmatch(encoded) is None:
        _fail(f"{label} must be a lowercase SHA-256")
    return encoded


def _safe_basename(value: object, label: str) -> str:
    encoded = _string(value, label)
    if not encoded or Path(encoded).name != encoded or encoded in {".", ".."}:
        _fail(f"{label} must be a non-empty basename")
    return encoded


def _validate_source_provenance(value: object, label: str) -> None:
    sources = _array(value, f"{label}.sources")
    if not sources:
        _fail(f"{label}.sources must retain source provenance")
    for index, source in enumerate(sources):
        _object(source, f"{label}.sources[{index}]")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            while chunk := stream.read(16 * 1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise OracleError(f"cannot hash {path.name}: {exc}") from exc
    return digest.hexdigest()


def _load_object(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_bytes())
    except OSError as exc:
        raise OracleError(f"cannot read {label}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise OracleError(f"invalid {label}: {exc.msg}") from exc
    return _object(value, label)


def _bf16_bits(value: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    bits += 0x7FFF + ((bits >> 16) & 1)
    return bits >> 16


def fixed_hidden_bytes() -> bytes:
    """Independently reproduce the C++ fixed-input generator."""

    result = bytearray()
    for index in range(HIDDEN_SIZE):
        mixed = (index * 73 + 19) % 257
        value = struct.unpack("<f", struct.pack("<f", (mixed - 128) / 64.0))[0]
        result.extend(struct.pack("<H", _bf16_bits(value)))
    return bytes(result)


def validate_harness_report(report: dict[str, object]) -> FixedFixture:
    """Validate and normalize an untrusted harness receipt.

    This function is host-only and intentionally does not touch package files
    or import CUDA dependencies, which keeps the contract independently
    unit-testable.
    """

    if report.get("schema_version") != 1:
        _fail("harness schema is not v1")
    if report.get("kind") != "glm-moe-dsa-fixed-routed-expert-result":
        _fail("harness kind differs")
    if report.get("status") != "completed-not-compared":
        _fail("harness did not complete before comparison")

    target = _object(report.get("target"), "target")
    expected_target = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "config_sha256": CONFIG_SHA256,
        "source_layout_sha256": SOURCE_LAYOUT_SHA256,
    }
    for name, expected in expected_target.items():
        if target.get(name) != expected:
            _fail(f"target.{name} differs from the pinned Target")

    gate = _object(report.get("evidence_gate"), "evidence_gate")
    if (
        gate.get("name") != "bounded-eight-distinct-experts"
        or gate.get("weak") is not False
        or gate.get("distinct_block_count") != 8
        or gate.get("p4_numerical_candidate") is not True
    ):
        _fail("upstream Oracle requires the honest eight-distinct-Expert gate")

    package = _object(report.get("package"), "package")
    if package.get("pack_bytes") != PACK_BYTES:
        _fail("package.pack_bytes differs from the bounded eight-Block package")
    if package.get("kernel_id") != KERNEL_ID:
        _fail("package.kernel_id differs")
    if package.get("quantization_id") != QUANTIZATION_ID:
        _fail("package.quantization_id differs")
    if package.get("target_sm") != TARGET_SM:
        _fail("package.target_sm differs")
    package_index_sha256 = _digest(package.get("index_sha256"), "package.index_sha256")
    package_pack_sha256 = _digest(package.get("pack_sha256"), "package.pack_sha256")

    invocation = _object(report.get("invocation"), "invocation")
    layer_id = _integer(invocation.get("layer_id"), "invocation.layer_id")
    if layer_id != 3 or invocation.get("weak_alias_requested") is not False:
        _fail("harness invocation is not the fixed strong layer-3 gate")

    fixed = _object(report.get("fixed_input"), "fixed_input")
    if (
        fixed.get("generator_id") != FIXED_GENERATOR_ID
        or fixed.get("byte_order") != "little"
    ):
        _fail("fixed-input generator identity differs")
    hidden = _object(fixed.get("hidden"), "fixed_input.hidden")
    if (
        hidden.get("dtype") != "BF16"
        or hidden.get("shape") != [1, HIDDEN_SIZE]
        or hidden.get("bytes") != HIDDEN_SIZE * 2
    ):
        _fail("fixed hidden descriptor differs")
    hidden_sha256 = _digest(hidden.get("sha256"), "fixed_input.hidden.sha256")
    if hidden_sha256 != FIXED_HIDDEN_SHA256:
        _fail("fixed hidden identity differs from the frozen generator")
    input_raw_file = _safe_basename(
        hidden.get("raw_file"), "fixed_input.hidden.raw_file"
    )

    ids = _object(fixed.get("route_ids"), "fixed_input.route_ids")
    raw_ids = _array(ids.get("values"), "fixed_input.route_ids.values")
    layer_expert_ids = tuple(
        _integer(value, f"fixed_input.route_ids.values[{index}]")
        for index, value in enumerate(raw_ids)
    )
    if (
        ids.get("dtype") != "I32"
        or ids.get("shape") != [1, 8]
        or layer_expert_ids != FIXED_ROUTE_IDS
    ):
        _fail("fixed route IDs differ")
    route_ids_sha256 = _digest(ids.get("sha256"), "fixed_input.route_ids.sha256")
    if route_ids_sha256 != _sha256(struct.pack("<8i", *layer_expert_ids)):
        _fail("fixed route ID bytes differ")

    weights = _object(fixed.get("route_weights"), "fixed_input.route_weights")
    raw_weights = _array(weights.get("values"), "fixed_input.route_weights.values")
    if len(raw_weights) != 8 or any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        for value in raw_weights
    ):
        _fail("fixed route weights must contain eight numbers")
    route_weights_values: list[float] = []
    for value in raw_weights:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _fail("fixed route weights must contain eight numbers")
        route_weights_values.append(float(value))
    route_weights = tuple(route_weights_values)
    if (
        weights.get("dtype") != "F32"
        or weights.get("shape") != [1, 8]
        or route_weights != FIXED_ROUTE_WEIGHTS
        or not math.isclose(sum(route_weights), 1.0, rel_tol=0.0, abs_tol=0.0)
    ):
        _fail("fixed route weights differ")
    route_weights_sha256 = _digest(
        weights.get("sha256"), "fixed_input.route_weights.sha256"
    )
    if route_weights_sha256 != _sha256(struct.pack("<8f", *route_weights)):
        _fail("fixed route weight bytes differ")

    routes = _array(report.get("routes"), "routes")
    if len(routes) != 8:
        _fail("harness must contain eight route-order bindings")
    block_sha256: list[str] = []
    pack_offsets: list[int] = []
    for index, raw_route in enumerate(routes):
        route = _object(raw_route, f"routes[{index}]")
        pack_offset = _integer(route.get("pack_offset"), f"routes[{index}].pack_offset")
        if (
            route.get("route_index") != index
            or route.get("route_expert_id") != layer_expert_ids[index]
            or route.get("source_expert_id") != layer_expert_ids[index]
            or pack_offset < 0
            or pack_offset % BLOCK_BYTES != 0
            or pack_offset + BLOCK_BYTES > PACK_BYTES
            or route.get("block_bytes") != BLOCK_BYTES
            or route.get("unique_block_index") != index
            or route.get("aliased") is not False
        ):
            _fail(f"routes[{index}] is not a direct distinct Expert binding")
        block_sha256.append(
            _digest(
                route.get("source_block_sha256"), f"routes[{index}].source_block_sha256"
            )
        )
        pack_offsets.append(pack_offset)
    if set(pack_offsets) != {index * BLOCK_BYTES for index in range(8)}:
        _fail("eight-Expert gate does not cover eight distinct Package ranges")

    plugin = _object(report.get("plugin"), "plugin")
    expected_plugin = {
        "abi_version": 1,
        "plugin_id": PLUGIN_ID,
        "implementation": PLUGIN_IMPLEMENTATION,
        "online_python": False,
        "online_pytorch": False,
        "online_vllm_runtime": False,
        "online_repack": False,
        "online_jit": False,
        "launch_time_cuda_malloc": False,
    }
    for name, expected in expected_plugin.items():
        if plugin.get(name) != expected:
            _fail(f"plugin.{name} differs from the P4 CUDA harness")

    execution = _object(report.get("execution"), "execution")
    expected_execution = {
        "tokens": 1,
        "route_count": 8,
        "workspace_bytes": DECODE_WORKSPACE_BYTES,
        "workspace_preallocated": True,
        "blocks_materialized_before_launch": True,
    }
    for name, expected in expected_execution.items():
        if execution.get(name) != expected:
            _fail(f"execution.{name} differs from the P4 CUDA harness")
    launch_milliseconds = execution.get("launch_milliseconds")
    if (
        isinstance(launch_milliseconds, bool)
        or not isinstance(launch_milliseconds, (int, float))
        or not math.isfinite(float(launch_milliseconds))
        or launch_milliseconds < 0
    ):
        _fail("execution.launch_milliseconds must be finite and non-negative")
    for name in ("free_bytes_before_launch", "free_bytes_after_launch"):
        if _integer(execution.get(name), f"execution.{name}") < 0:
            _fail(f"execution.{name} must be non-negative")

    hardware = _object(report.get("hardware"), "hardware")
    if hardware.get("compute_capability") != [12, 1]:
        _fail("hardware.compute_capability is not SM121")
    if not _string(hardware.get("cuda_device"), "hardware.cuda_device"):
        _fail("hardware.cuda_device must not be empty")
    total_device_bytes = _integer(
        hardware.get("total_device_bytes"), "hardware.total_device_bytes"
    )
    if total_device_bytes <= 0:
        _fail("hardware.total_device_bytes must be positive")
    for name in ("cuda_driver_version", "cuda_runtime_version"):
        if _integer(hardware.get(name), f"hardware.{name}") <= 0:
            _fail(f"hardware.{name} must be positive")
    if any(
        _integer(execution.get(name), f"execution.{name}") > total_device_bytes
        for name in ("free_bytes_before_launch", "free_bytes_after_launch")
    ):
        _fail("execution free-byte receipt exceeds device capacity")

    return FixedFixture(
        layer_id=layer_id,
        layer_expert_ids=layer_expert_ids,
        route_weights=route_weights,
        hidden_sha256=hidden_sha256,
        route_ids_sha256=route_ids_sha256,
        route_weights_sha256=route_weights_sha256,
        input_raw_file=input_raw_file,
        package_index_sha256=package_index_sha256,
        package_pack_sha256=package_pack_sha256,
        route_pack_offsets=tuple(pack_offsets),
        route_block_sha256=tuple(block_sha256),
    )


def _safe_sibling(parent: Path, basename: str, label: str) -> Path:
    candidate = parent / basename
    try:
        resolved_parent = parent.resolve(strict=True)
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise OracleError(f"cannot resolve {label}: {exc}") from exc
    if resolved.parent != resolved_parent or not resolved.is_file():
        _fail(f"{label} is not a regular sibling file")
    return resolved


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        Path(temporary).replace(path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    _atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def _tensor_bytes(value: torch.Tensor) -> bytes:
    import torch

    frozen = value.detach().contiguous().cpu()
    return frozen.view(torch.uint8).numpy().tobytes()


def _output_statistics(value: torch.Tensor) -> dict[str, object]:
    import torch

    fp32 = value.detach().float().reshape(-1)
    return {
        "all_finite": bool(torch.isfinite(fp32).all().item()),
        "sum_fp64": float(fp32.double().sum().item()),
        "squared_l2_fp64": float(torch.square(fp32.double()).sum().item()),
        "min": float(fp32.min().item()),
        "max": float(fp32.max().item()),
    }


def _validate_package_metadata(
    package: dict[str, object], fixture: FixedFixture
) -> list[object]:
    expected = {
        "schema_version": 1,
        "package_kind": "mirage-expert-execution-package",
        "scope": "routed-experts",
        "compiler_id": COMPILER_ID,
        "model_id": MODEL_ID,
        "revision": REVISION,
        "config_sha256": CONFIG_SHA256,
        "source_layout_sha256": SOURCE_LAYOUT_SHA256,
        "kernel_id": KERNEL_ID,
        "quantization_id": QUANTIZATION_ID,
        "target_sm": TARGET_SM,
        "kernel_plugin_abi": 1,
        "alignment": 4_096,
        "pack_gap_bytes": 0,
        "arena_slot_bytes": BLOCK_BYTES,
        "data_bytes": PACK_BYTES,
        "padding_bytes": 0,
        "pack_bytes": PACK_BYTES,
        "pack_sha256": fixture.package_pack_sha256,
    }
    for name, expected_value in expected.items():
        if package.get(name) != expected_value:
            _fail(f"Package index {name} differs")
    if not _string(package.get("owner"), "Package index owner"):
        _fail("Package index owner must not be empty")
    _digest(
        package.get("source_manifest_sha256"),
        "Package index source_manifest_sha256",
    )
    quantization = _object(package.get("quantization"), "Package quantization")
    if quantization.get("method") != "fp8":
        _fail("Package quantization method differs")
    workspace = _object(package.get("workspace"), "Package workspace")
    expected_workspace = {
        "layout_id": WORKSPACE_LAYOUT_ID,
        "max_tokens": 1,
        "bytes_per_token": WORKSPACE_BYTES_PER_TOKEN,
    }
    for name, expected_value in expected_workspace.items():
        if workspace.get(name) != expected_value:
            _fail(f"Package workspace {name} differs")
    raw_blocks = _array(package.get("blocks"), "Package blocks")
    if len(raw_blocks) != 8:
        _fail("Package index does not contain exactly eight Blocks")
    return raw_blocks


def _validate_package_and_fixture(
    package_root: Path,
    harness_path: Path,
    fixture: FixedFixture,
) -> tuple[dict[str, object], Path, bytes]:
    package_root = package_root.resolve(strict=True)
    harness_path = harness_path.resolve(strict=True)
    index_path = package_root / "index.json"
    pack_path = package_root / "experts.pack"
    if not index_path.is_file() or not pack_path.is_file():
        _fail("Package must contain regular index.json and experts.pack files")
    if _file_sha256(index_path) != fixture.package_index_sha256:
        _fail("Package index differs from the CUDA harness receipt")
    if pack_path.stat().st_size != PACK_BYTES:
        _fail("Package data is not exactly eight final Expert Blocks")
    if _file_sha256(pack_path) != fixture.package_pack_sha256:
        _fail("complete Package data differs from the CUDA harness receipt")

    package = _load_object(index_path, "Package index")
    _validate_package_metadata(package, fixture)

    input_path = _safe_sibling(
        harness_path.parent, fixture.input_raw_file, "fixed input artifact"
    )
    hidden = input_path.read_bytes()
    independently_generated = fixed_hidden_bytes()
    if (
        len(hidden) != HIDDEN_SIZE * 2
        or _sha256(hidden) != fixture.hidden_sha256
        or hidden != independently_generated
    ):
        _fail("fixed hidden bytes differ from the independent generator")
    return package, pack_path, hidden


def _verify_final_blocks(
    routed: object,
    package: dict[str, object],
    pack_path: Path,
    fixture: FixedFixture,
) -> list[dict[str, object]]:
    raw_blocks = _array(package.get("blocks"), "Package blocks")
    blocks_by_expert: dict[int, dict[str, object]] = {}
    for index, raw_block in enumerate(raw_blocks):
        block = _object(raw_block, f"Package blocks[{index}]")
        expert_id = _integer(
            block.get("expert_id"), f"Package blocks[{index}].expert_id"
        )
        if expert_id in blocks_by_expert:
            _fail(f"Package contains duplicate Expert {expert_id}")
        blocks_by_expert[expert_id] = block
    result: list[dict[str, object]] = []
    with pack_path.open("rb") as pack:
        for slot, expert_id in enumerate(fixture.layer_expert_ids):
            try:
                block = blocks_by_expert[expert_id]
            except KeyError as exc:
                raise OracleError(f"Package omits routed Expert {expert_id}") from exc
            pack_offset = fixture.route_pack_offsets[slot]
            if (
                block.get("layer_id") != fixture.layer_id
                or block.get("expert_id") != expert_id
                or block.get("pack_offset") != pack_offset
                or block.get("useful_bytes") != BLOCK_BYTES
                or block.get("stored_bytes") != BLOCK_BYTES
                or block.get("padding_bytes") != 0
            ):
                _fail(f"Package Block {slot} coordinate/accounting differs")
            raw_views = _array(block.get("tensors"), f"Package blocks[{slot}].tensors")
            if len(raw_views) != len(_OPERANDS):
                _fail(f"Package Block {slot} operand count differs")
            expected_block = bytearray()
            operands: list[dict[str, object]] = []
            for view_index, (role, dtype, shape, strides) in enumerate(_OPERANDS):
                try:
                    whole = getattr(routed, role)
                except AttributeError as exc:
                    raise OracleError(
                        f"upstream final operand is missing: {role}"
                    ) from exc
                if int(whole.shape[0]) <= expert_id:
                    _fail(f"upstream Expert axis is too small for {role}")
                payload, observed_shape, observed_strides = (
                    byte_support._physical_tensor_bytes(whole[expert_id])
                )
                view = _object(
                    raw_views[view_index],
                    f"Package blocks[{slot}].tensors[{view_index}]",
                )
                _validate_source_provenance(
                    view.get("sources"),
                    f"Package blocks[{slot}].tensors[{view_index}]",
                )
                offset = len(expected_block)
                payload_sha256 = _sha256(payload)
                if (
                    observed_shape != shape
                    or observed_strides != strides
                    or view.get("role") != role
                    or view.get("dtype") != dtype
                    or view.get("shape") != shape
                    or view.get("element_strides") != strides
                    or view.get("block_offset") != offset
                    or view.get("length") != len(payload)
                    or view.get("sha256") != payload_sha256
                ):
                    _fail(f"Package Expert {expert_id} operand {role} differs")
                expected_block.extend(payload)
                operands.append(
                    {
                        "role": role,
                        "dtype": dtype,
                        "shape": shape,
                        "element_strides": strides,
                        "bytes": len(payload),
                        "sha256": payload_sha256,
                    }
                )
            if len(expected_block) != BLOCK_BYTES:
                _fail(f"upstream Expert {expert_id} final Block size differs")
            pack.seek(pack_offset)
            observed_block = pack.read(BLOCK_BYTES)
            block_sha256 = _sha256(observed_block)
            if (
                len(observed_block) != BLOCK_BYTES
                or observed_block != expected_block
                or block.get("sha256") != block_sha256
                or fixture.route_block_sha256[slot] != block_sha256
            ):
                _fail(f"complete Package Expert Block {expert_id} differs")
            result.append(
                {
                    "layer_id": fixture.layer_id,
                    "expert_id": expert_id,
                    "pack_offset": pack_offset,
                    "bytes": BLOCK_BYTES,
                    "sha256": block_sha256,
                    "operands": operands,
                    "byte_equal": True,
                }
            )
    return result


def freeze_oracle(
    *,
    model_root: Path,
    package_root: Path,
    harness_report_path: Path,
    model_id: str,
    revision: str,
    expected_config_sha256: str,
    expected_index_sha256: str,
    expected_layout_sha256: str,
    container_image: str,
    container_image_id: str,
    memory_ceiling_bytes: int,
    output_path: Path,
) -> dict[str, object]:
    """Build the strong eight-Expert pinned-vLLM numerical receipt."""

    import torch
    from vllm.config import set_current_vllm_config
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    if model_id != MODEL_ID or revision != REVISION:
        _fail("Oracle only accepts the pinned official Target")
    if (
        expected_config_sha256 != CONFIG_SHA256
        or expected_index_sha256 != CHECKPOINT_INDEX_SHA256
        or expected_layout_sha256 != SOURCE_LAYOUT_SHA256
    ):
        _fail("Oracle pinned Target hashes differ")
    if _IMAGE_ID.fullmatch(container_image_id) is None:
        _fail("container image ID must be immutable")
    if (
        container_image != PINNED_VLLM_IMAGE
        or container_image_id != PINNED_VLLM_IMAGE_ID
    ):
        _fail("Oracle reference image differs from the pinned P4 image")
    if memory_ceiling_bytes <= 0:
        _fail("memory ceiling must be positive")

    model_root = model_root.resolve(strict=True)
    harness_report_path = harness_report_path.resolve(strict=True)
    harness_report = _load_object(harness_report_path, "CUDA harness report")
    fixture = validate_harness_report(harness_report)
    package, pack_path, hidden_payload = _validate_package_and_fixture(
        package_root, harness_report_path, fixture
    )
    if _file_sha256(model_root / "config.json") != expected_config_sha256:
        _fail("Target config differs from the pinned receipt")
    if (
        _file_sha256(model_root / "model.safetensors.index.json")
        != expected_index_sha256
    ):
        _fail("Target checkpoint index differs from the pinned receipt")
    config = load_support._load_object(model_root / "config.json", "Target config")
    text = load_support._validate_target(config, fixture.layer_id)
    if not load_support._is_moe_layer(text, fixture.layer_id):
        _fail("fixed layer is not a routed MoE layer")

    torch.cuda.set_device(0)
    capability = tuple(torch.cuda.get_device_capability(0))
    if capability != (12, 1):
        _fail(f"pinned routed Oracle requires SM121, observed {capability}")
    torch.cuda.reset_peak_memory_stats()
    vllm_config = forward_support._make_vllm_config(model_root, 1, 64)
    started = time.monotonic()
    output_first: bytes | None = None
    output_repeat: bytes | None = None
    output_statistics: dict[str, object] | None = None
    block_receipts: list[dict[str, object]] = []
    loaded_receipt: dict[str, object] | None = None
    resource_receipt: dict[str, object] | None = None
    layer = None
    try:
        with (
            load_support._single_rank(vllm_config),
            set_current_vllm_config(vllm_config),
        ):
            topk_buffer = torch.empty(
                1,
                load_support._positive_int(text.get("index_topk"), "index_topk"),
                dtype=torch.int32,
                device="cuda",
            )
            with forward_support._loaded_layer(
                model_root, fixture.layer_id, vllm_config, topk_buffer
            ) as loaded:
                layer = loaded.module
                loaded_receipt = loaded.load_receipt
                try:
                    typed_layer = cast(Any, layer)
                    routed = typed_layer.mlp.experts.routed_experts
                except AttributeError as exc:
                    raise OracleError(
                        "loaded layer does not expose routed_experts"
                    ) from exc
                routed._ensure_moe_quant_config_init()
                block_receipts = _verify_final_blocks(
                    routed, package, pack_path, fixture
                )

                hidden = (
                    torch.frombuffer(bytearray(hidden_payload), dtype=torch.bfloat16)
                    .clone()
                    .reshape(1, HIDDEN_SIZE)
                    .to(device="cuda")
                )
                route_ids = torch.tensor(
                    fixture.layer_expert_ids,
                    dtype=torch.int32,
                    device="cuda",
                ).reshape(1, 8)
                route_weights = torch.tensor(
                    fixture.route_weights,
                    dtype=torch.float32,
                    device="cuda",
                ).reshape(1, 8)

                def run_once() -> torch.Tensor:
                    reset_workspace_manager()
                    init_workspace_manager(torch.device("cuda"))
                    with torch.inference_mode():
                        output = routed.forward_modular(
                            hidden.clone(), route_weights, route_ids
                        )
                    torch.cuda.synchronize()
                    if output.dtype != torch.bfloat16 or tuple(output.shape) != (
                        1,
                        HIDDEN_SIZE,
                    ):
                        _fail("upstream routed output descriptor differs")
                    if not bool(torch.isfinite(output.float()).all().item()):
                        _fail("upstream routed output is non-finite")
                    return output

                first = run_once()
                output_first = _tensor_bytes(first)
                output_statistics = _output_statistics(first)
                repeat = run_once()
                output_repeat = _tensor_bytes(repeat)
                if output_first != output_repeat:
                    _fail("pinned upstream repeated routed execution differs bitwise")

                observed_memory = max(
                    torch.cuda.max_memory_allocated(),
                    torch.cuda.max_memory_reserved(),
                    load_support._rss_bytes(),
                )
                if observed_memory > memory_ceiling_bytes:
                    _fail(
                        f"Oracle exceeded memory ceiling: {observed_memory} > {memory_ceiling_bytes}"
                    )
                resource_receipt = {
                    "allocated_bytes": torch.cuda.memory_allocated(),
                    "reserved_bytes": torch.cuda.memory_reserved(),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "rss_bytes": load_support._rss_bytes(),
                    "memory_ceiling_bytes": memory_ceiling_bytes,
                }
    finally:
        layer = None
        reset_workspace_manager()
        gc.collect()
        torch.cuda.empty_cache()

    if output_first is None or output_repeat is None or output_statistics is None:
        _fail("upstream routed execution produced no output")
    if loaded_receipt is None or resource_receipt is None or len(block_receipts) != 8:
        _fail("upstream routed package closure is incomplete")
    output_path = output_path.absolute()
    raw_output_path = output_path.with_name(output_path.stem + ".output.bf16")
    _atomic_bytes(raw_output_path, output_first)
    output_sha256 = _sha256(output_first)
    report: dict[str, object] = {
        "schema_version": 1,
        "kind": "glm-moe-dsa-fixed-routed-expert-upstream-oracle",
        "status": "pass",
        "target": {
            "model_id": model_id,
            "revision": revision,
            "source": f"hf://{model_id}@{revision}",
            "config_sha256": expected_config_sha256,
            "checkpoint_index_sha256": expected_index_sha256,
            "source_layout_sha256": expected_layout_sha256,
        },
        "fixture": {
            "generator_id": FIXED_GENERATOR_ID,
            "layer_id": fixture.layer_id,
            "hidden_sha256": fixture.hidden_sha256,
            "route_ids_sha256": fixture.route_ids_sha256,
            "route_weights_sha256": fixture.route_weights_sha256,
            "route_ids": list(fixture.layer_expert_ids),
            "route_weights": list(fixture.route_weights),
        },
        "package_verification": {
            "index_sha256": fixture.package_index_sha256,
            "pack_sha256": fixture.package_pack_sha256,
            "pack_bytes": PACK_BYTES,
            "block_count": len(block_receipts),
            "all_blocks_byte_equal": True,
            "blocks": block_receipts,
        },
        "reference": {
            "container_image": container_image,
            "container_image_id": container_image_id,
            "vllm_revision": PINNED_VLLM_REVISION,
            "runner_sha256": _file_sha256(Path(__file__).resolve()),
            "load_support_sha256": _file_sha256(Path(load_support.__file__).resolve()),
            "forward_support_sha256": _file_sha256(
                Path(forward_support.__file__).resolve()
            ),
            "byte_support_sha256": _file_sha256(Path(byte_support.__file__).resolve()),
            "harness_report_sha256": _file_sha256(harness_report_path),
            "cuda_device": torch.cuda.get_device_name(0),
            "cuda_capability": list(capability),
            "torch_version": torch.__version__,
            "vllm_version": version("vllm"),
        },
        "upstream_execution": {
            "entry": "RoutedExperts.forward_modular",
            "manual_routes": True,
            "shared_expert_included": False,
            "repeat_bitwise_equal": True,
            "load": loaded_receipt,
        },
        "output": {
            "dtype": "BF16",
            "shape": [1, HIDDEN_SIZE],
            "bytes": len(output_first),
            "sha256": output_sha256,
            "raw_file": raw_output_path.name,
            "statistics": output_statistics,
        },
        "resources": {
            **resource_receipt,
            "elapsed_seconds": round(time.monotonic() - started, 6),
        },
    }
    _atomic_json(output_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--harness-report", type=Path, required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--expected-config-sha256", default=CONFIG_SHA256)
    parser.add_argument("--expected-index-sha256", default=CHECKPOINT_INDEX_SHA256)
    parser.add_argument("--expected-layout-sha256", default=SOURCE_LAYOUT_SHA256)
    parser.add_argument("--container-image", required=True)
    parser.add_argument("--container-image-id", required=True)
    parser.add_argument("--memory-ceiling-bytes", type=int, default=96 * 1024**3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = freeze_oracle(
            model_root=args.model,
            package_root=args.package,
            harness_report_path=args.harness_report,
            model_id=args.model_id,
            revision=args.revision,
            expected_config_sha256=args.expected_config_sha256,
            expected_index_sha256=args.expected_index_sha256,
            expected_layout_sha256=args.expected_layout_sha256,
            container_image=args.container_image,
            container_image_id=args.container_image_id,
            memory_ceiling_bytes=args.memory_ceiling_bytes,
            output_path=args.output,
        )
    except OracleError as exc:
        parser.error(str(exc))
    package = _object(report.get("package_verification"), "package_verification")
    output = _object(report.get("output"), "output")
    print(
        f"status={report['status']} blocks={package['block_count']} "
        f"output_sha256={output['sha256']} report={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
