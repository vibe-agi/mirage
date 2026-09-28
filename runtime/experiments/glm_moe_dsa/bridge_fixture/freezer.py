"""Crash-safe freezer for the pinned GLM-5.3 layer-3 MoE bridge fixture.

This module is deliberately independent of Torch and vLLM.  A caller supplies
one side-effect-free capture boundary returning raw, contiguous tensor bytes.
The freezer validates two independent captures, records content addresses, and
publishes the complete directory with one atomic rename.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import stat
import struct
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class BridgeFixtureError(RuntimeError):
    """Raised when the pinned bridge fixture cannot be proven complete."""


MODEL_ID = "zai-org/GLM-5.3"
MODEL_REVISION = "187fb9fff6319062325ff825627ef6db084d9bc6"
CONFIG_SHA256 = "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69"
INDEX_SHA256 = "e0fe7f28c1f853d4824e4d796374e3dacf1fe470988773952c79b063768134bf"
SOURCE_LAYOUT_SHA256 = (
    "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb"
)
REFERENCE_IMAGE = "ghcr.io/miaai-lab/glm-5.3-flash-2x-dgx-sparks:exl3"
REFERENCE_IMAGE_ID = (
    "sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa"
)
REFERENCE_BINDING_SHA256 = (
    "112390f952f2aad1832aa58ad633488812feeafa840cc745424b4ec398c68851"
)
VLLM_REVISION = "487ecf187d3dfe74d2cf6119a92881dba403c219"
OFFICIAL_LAYER3_ROUTE_IDS = (250, 82, 183, 102, 248, 160, 140, 211)

_KIND = "glm-moe-dsa-layer3-routed-mlp-bridge-fixture"
_DTYPE_BYTES = {"bf16": 2, "fp32": 4, "int32": 4, "fp8_e4m3": 1}
_TARGET_FIELDS = frozenset(
    (
        "model_id",
        "revision",
        "source",
        "config_sha256",
        "index_sha256",
        "source_layout_sha256",
        "model_plan_sha256",
    )
)
_REFERENCE_FIELDS = frozenset(
    (
        "container_image",
        "container_image_id",
        "image_binding_sha256",
        "vllm_revision",
        "capture_runner_sha256",
        "capture_hook_sha256",
        "full_model_reference_sha256",
        "layer_forward_support_sha256",
        "freezer_sha256",
        "resident_evidence_sha256",
        "resident_adapter_sha256",
        "fp8_transform_sha256",
        "source_reader_sha256",
        "native_operand_oracle_sha256",
    )
)
_INPUT_FIELDS = frozenset(
    (
        "execution_mode",
        "token_id",
        "position",
        "upstream_layer_ids",
        "capture_layer_id",
        "max_positions",
        "block_size",
    )
)
_ENVIRONMENT_FIELDS = frozenset(
    ("cuda_device", "cuda_capability", "torch_version", "vllm_version")
)
_ARTIFACT_RECEIPT_FIELDS = frozenset(
    ("file", "dtype", "shape", "element_strides", "bytes", "sha256")
)
_RESIDENT_FIELDS = frozenset(
    (
        "view_id",
        "file",
        "transform_id",
        "dtype",
        "element_bytes",
        "shape",
        "element_strides",
        "bytes",
        "sha256",
        "sources",
        "source_set_sha256",
    )
)
_SOURCE_FIELDS = frozenset(("name", "shard", "offset", "length", "sha256"))

RECEIPT_FIELDS = frozenset(
    (
        "schema_version",
        "kind",
        "target",
        "reference",
        "input",
        "environment",
        "artifacts",
        "resident_views",
        "resident_oracle",
        "first_capture_sha256",
        "second_capture_sha256",
        "bitwise_repeatable",
    )
)


@dataclass(frozen=True)
class ArtifactSpec:
    dtype: str
    shape: tuple[int, ...]
    element_strides: tuple[int, ...]
    filename: str

    @property
    def byte_count(self) -> int:
        return math.prod(self.shape) * _DTYPE_BYTES[self.dtype]


@dataclass(frozen=True)
class CapturedTensor:
    """One contiguous host snapshot from the upstream capture boundary."""

    dtype: str
    shape: tuple[int, ...]
    element_strides: tuple[int, ...]
    payload: bytes


@dataclass(frozen=True)
class CapturePass:
    """One upstream execution and its independently finalized native operands."""

    artifacts: dict[str, CapturedTensor]
    native_operands: dict[str, CapturedTensor]


ARTIFACT_SPECS = {
    "ffn_input": ArtifactSpec("bf16", (1, 6144), (6144, 1), "ffn_input.bf16.bin"),
    "router_logits": ArtifactSpec("fp32", (1, 256), (256, 1), "router_logits.fp32.bin"),
    "route_ids": ArtifactSpec("int32", (1, 8), (8, 1), "route_ids.i32.bin"),
    "route_weights": ArtifactSpec("fp32", (1, 8), (8, 1), "route_weights.fp32.bin"),
    "routed_output": ArtifactSpec(
        "bf16", (1, 6144), (6144, 1), "routed_output.bf16.bin"
    ),
    "shared_output": ArtifactSpec(
        "bf16", (1, 6144), (6144, 1), "shared_output.bf16.bin"
    ),
    "combined_output": ArtifactSpec(
        "bf16", (1, 6144), (6144, 1), "combined_output.bf16.bin"
    ),
}

_IDENTITY_TRANSFORM = "glm-moe-dsa.identity.v1"
_DEEPGEMM_TRANSFORM = "glm-moe-dsa.deepgemm-fp8-e8m0.v1"
_REQUIRED_RESIDENT_SPECS = {
    "resident.layer.3.router.weight": (
        "bf16",
        2,
        (256, 6144),
        (6144, 1),
        _IDENTITY_TRANSFORM,
    ),
    "resident.layer.3.router.correction_bias": (
        "fp32",
        4,
        (256,),
        (1,),
        _IDENTITY_TRANSFORM,
    ),
    "resident.layer.3.shared.gate_up.weight": (
        "fp8_e4m3",
        1,
        (4096, 6144),
        (6144, 1),
        _DEEPGEMM_TRANSFORM,
    ),
    "resident.layer.3.shared.gate_up.inverse_scale": (
        "int32",
        4,
        (4096, 12),
        (1, 4096),
        _DEEPGEMM_TRANSFORM,
    ),
    "resident.layer.3.shared.down.weight": (
        "fp8_e4m3",
        1,
        (6144, 2048),
        (2048, 1),
        _DEEPGEMM_TRANSFORM,
    ),
    "resident.layer.3.shared.down.inverse_scale": (
        "int32",
        4,
        (6144, 4),
        (1, 6144),
        _DEEPGEMM_TRANSFORM,
    ),
}
REQUIRED_RESIDENT_VIEW_IDS = frozenset(_REQUIRED_RESIDENT_SPECS)
_RESIDENT_ORACLE = {
    "comparison": "native-physical-storage-byte-exact",
    "verified_views": 6,
    "capture_passes": 2,
}
_SHARED_GATE_UP_SOURCES = {
    "model.layers.3.mlp.shared_experts.gate_proj.weight": 2048 * 6144,
    "model.layers.3.mlp.shared_experts.gate_proj.weight_scale_inv": 16 * 48 * 4,
    "model.layers.3.mlp.shared_experts.up_proj.weight": 2048 * 6144,
    "model.layers.3.mlp.shared_experts.up_proj.weight_scale_inv": 16 * 48 * 4,
}
_SHARED_DOWN_SOURCES = {
    "model.layers.3.mlp.shared_experts.down_proj.weight": 6144 * 2048,
    "model.layers.3.mlp.shared_experts.down_proj.weight_scale_inv": 48 * 16 * 4,
}
REQUIRED_RESIDENT_SOURCE_LENGTHS = {
    "resident.layer.3.router.weight": {
        "model.layers.3.mlp.gate.weight": 256 * 6144 * 2
    },
    "resident.layer.3.router.correction_bias": {
        "model.layers.3.mlp.gate.e_score_correction_bias": 256 * 4
    },
    "resident.layer.3.shared.gate_up.weight": _SHARED_GATE_UP_SOURCES,
    "resident.layer.3.shared.gate_up.inverse_scale": _SHARED_GATE_UP_SOURCES,
    "resident.layer.3.shared.down.weight": _SHARED_DOWN_SOURCES,
    "resident.layer.3.shared.down.inverse_scale": _SHARED_DOWN_SOURCES,
}


def resident_payload_filename(view_id: str, sha256: str) -> str:
    """Name a final operand by both its semantic identity and content address."""

    if view_id not in REQUIRED_RESIDENT_VIEW_IDS:
        raise BridgeFixtureError("unknown Resident view identity")
    _digest(sha256, "Resident payload hash")
    return f"{view_id}.{sha256}.bin"


def _canonical_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value, allow_nan=False, separators=(",", ":"), sort_keys=True
        ).encode()
    except (TypeError, ValueError) as exc:
        raise BridgeFixtureError(f"value is not canonical JSON: {exc}") from exc


def canonical_sha256(value: object) -> str:
    """Return the receipt's canonical JSON content address."""

    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _payload_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _exact_mapping(value: object, fields: frozenset[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != fields:
        observed = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise BridgeFixtureError(f"{label} keys differ: {observed}")
    return value


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise BridgeFixtureError(f"{label} is invalid")
    return value


def _integer(value: object, label: str, *, positive: bool = False) -> int:
    lower = 1 if positive else 0
    if isinstance(value, bool) or not isinstance(value, int) or value < lower:
        raise BridgeFixtureError(f"{label} is invalid")
    return value


def _digest(value: object, label: str) -> str:
    result = _string(value, label)
    if len(result) != 64 or any(
        character not in "0123456789abcdef" for character in result
    ):
        raise BridgeFixtureError(f"{label} is not a lowercase SHA-256")
    return result


def _shape(value: object, label: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise BridgeFixtureError(f"{label} is invalid")
    return tuple(_integer(item, f"{label}[]", positive=True) for item in value)


def _strides(value: object, rank: int, label: str) -> tuple[int, ...]:
    result = _shape(value, label)
    if len(result) != rank:
        raise BridgeFixtureError(f"{label} rank differs")
    return result


def _validate_target(value: object) -> dict[str, Any]:
    target = _exact_mapping(value, _TARGET_FIELDS, "target")
    expected = {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "source": f"hf://{MODEL_ID}@{MODEL_REVISION}",
        "config_sha256": CONFIG_SHA256,
        "index_sha256": INDEX_SHA256,
        "source_layout_sha256": SOURCE_LAYOUT_SHA256,
    }
    if any(target.get(key) != item for key, item in expected.items()):
        raise BridgeFixtureError("bridge fixture does not bind the pinned Target")
    _digest(target["model_plan_sha256"], "target.model_plan_sha256")
    return target


def _validate_reference(value: object) -> dict[str, Any]:
    reference = _exact_mapping(value, _REFERENCE_FIELDS, "reference")
    expected = {
        "container_image": REFERENCE_IMAGE,
        "container_image_id": REFERENCE_IMAGE_ID,
        "image_binding_sha256": REFERENCE_BINDING_SHA256,
        "vllm_revision": VLLM_REVISION,
    }
    if any(reference.get(key) != item for key, item in expected.items()):
        raise BridgeFixtureError("bridge fixture reference image/revision differs")
    for field in (
        "capture_runner_sha256",
        "capture_hook_sha256",
        "full_model_reference_sha256",
        "layer_forward_support_sha256",
        "freezer_sha256",
        "resident_evidence_sha256",
        "resident_adapter_sha256",
        "fp8_transform_sha256",
        "source_reader_sha256",
        "native_operand_oracle_sha256",
    ):
        _digest(reference[field], f"reference.{field}")
    return reference


def _validate_input(value: object) -> dict[str, Any]:
    binding = _exact_mapping(value, _INPUT_FIELDS, "input")
    expected = {
        "execution_mode": "official-layer-streamed-single-rank",
        "token_id": 42,
        "position": 0,
        "upstream_layer_ids": [0, 1, 2],
        "capture_layer_id": 3,
        "max_positions": 128,
        "block_size": 64,
    }
    if _canonical_bytes(binding) != _canonical_bytes(expected):
        raise BridgeFixtureError("bridge fixture upstream input differs")
    return binding


def _validate_environment(value: object) -> dict[str, Any]:
    environment = _exact_mapping(value, _ENVIRONMENT_FIELDS, "environment")
    for field in ("cuda_device", "torch_version", "vllm_version"):
        _string(environment[field], f"environment.{field}")
    if _canonical_bytes(environment.get("cuda_capability")) != b"[12,1]":
        raise BridgeFixtureError("bridge fixture requires SM121")
    return environment


def _validate_source(value: object, label: str) -> dict[str, Any]:
    source = _exact_mapping(value, _SOURCE_FIELDS, label)
    _string(source["name"], f"{label}.name")
    shard = _string(source["shard"], f"{label}.shard")
    relative = Path(shard)
    if (
        relative.is_absolute()
        or relative == Path(".")
        or ".." in relative.parts
        or relative.as_posix() != shard
        or "\\" in shard
    ):
        raise BridgeFixtureError(f"{label}.shard is not canonical")
    offset = _integer(source["offset"], f"{label}.offset")
    length = _integer(source["length"], f"{label}.length", positive=True)
    if offset + length >= 1 << 64:
        raise BridgeFixtureError(f"{label} range overflows uint64")
    _digest(source["sha256"], f"{label}.sha256")
    return source


def _validate_resident_views(value: object) -> dict[str, dict[str, Any]]:
    if not isinstance(value, dict) or set(value) != REQUIRED_RESIDENT_VIEW_IDS:
        raise BridgeFixtureError("required Resident view set differs")
    result: dict[str, dict[str, Any]] = {}
    for view_id in sorted(REQUIRED_RESIDENT_VIEW_IDS):
        row = _exact_mapping(value[view_id], _RESIDENT_FIELDS, f"resident {view_id}")
        if row.get("view_id") != view_id:
            raise BridgeFixtureError(f"Resident view identity differs: {view_id}")
        dtype, element_bytes, shape, strides, transform_id = _REQUIRED_RESIDENT_SPECS[
            view_id
        ]
        observed_shape = _shape(row.get("shape"), f"{view_id}.shape")
        observed_strides = _strides(
            row.get("element_strides"), len(shape), f"{view_id}.element_strides"
        )
        expected_bytes = math.prod(shape) * element_bytes
        _integer(row.get("bytes"), f"{view_id}.bytes", positive=True)
        _integer(row.get("element_bytes"), f"{view_id}.element_bytes", positive=True)
        if (
            row.get("dtype") != dtype
            or row.get("element_bytes") != element_bytes
            or observed_shape != shape
            or observed_strides != strides
            or row.get("bytes") != expected_bytes
            or row.get("transform_id") != transform_id
        ):
            raise BridgeFixtureError(f"Resident view descriptor differs: {view_id}")
        digest = _digest(row.get("sha256"), f"{view_id}.sha256")
        if row.get("file") != resident_payload_filename(view_id, digest):
            raise BridgeFixtureError(f"Resident payload filename differs: {view_id}")
        sources = row.get("sources")
        if not isinstance(sources, list) or not sources:
            raise BridgeFixtureError(f"Resident sources are missing: {view_id}")
        validated = [
            _validate_source(item, f"{view_id}.sources[{index}]")
            for index, item in enumerate(sources)
        ]
        canonical_order = sorted(
            validated,
            key=lambda item: (
                item["name"],
                item["shard"],
                item["offset"],
                item["length"],
                item["sha256"],
            ),
        )
        if validated != canonical_order:
            raise BridgeFixtureError(f"Resident sources are not canonical: {view_id}")
        expected_sources = REQUIRED_RESIDENT_SOURCE_LENGTHS[view_id]
        if (
            len(validated) != len(expected_sources)
            or {item["name"]: item["length"] for item in validated} != expected_sources
        ):
            raise BridgeFixtureError(f"Resident source descriptors differ: {view_id}")
        expected_source_hash = canonical_sha256(validated)
        if row.get("source_set_sha256") != expected_source_hash:
            raise BridgeFixtureError(f"Resident source set hash differs: {view_id}")
        if transform_id == _IDENTITY_TRANSFORM and validated[0]["sha256"] != digest:
            raise BridgeFixtureError(
                f"Resident identity source hash differs: {view_id}"
            )
        result[view_id] = row

    for prefix in (
        "resident.layer.3.shared.gate_up",
        "resident.layer.3.shared.down",
    ):
        weight = result[f"{prefix}.weight"]
        scale = result[f"{prefix}.inverse_scale"]
        if (
            weight["transform_id"] != scale["transform_id"]
            or weight["sources"] != scale["sources"]
            or weight["source_set_sha256"] != scale["source_set_sha256"]
        ):
            raise BridgeFixtureError(
                f"atomic Resident recipe provenance differs: {prefix}"
            )
    return result


def _validate_resident_payloads(
    payloads: object, views: dict[str, dict[str, Any]]
) -> dict[str, bytes]:
    if not isinstance(payloads, dict) or set(payloads) != REQUIRED_RESIDENT_VIEW_IDS:
        raise BridgeFixtureError("required Resident payload set differs")
    for view_id, row in views.items():
        payload = payloads[view_id]
        if not isinstance(payload, bytes) or len(payload) != row["bytes"]:
            raise BridgeFixtureError(f"Resident payload length differs: {view_id}")
        if _payload_sha256(payload) != row["sha256"]:
            raise BridgeFixtureError(f"Resident payload hash differs: {view_id}")
    return payloads


def _validate_native_pass(
    value: object,
    views: dict[str, dict[str, Any]],
    payloads: dict[str, bytes],
    label: str,
) -> dict[str, CapturedTensor]:
    if (
        not isinstance(value, CapturePass)
        or not isinstance(value.native_operands, dict)
        or set(value.native_operands) != REQUIRED_RESIDENT_VIEW_IDS
    ):
        raise BridgeFixtureError(f"{label} independent native operand set differs")
    for view_id, row in views.items():
        native = value.native_operands[view_id]
        if (
            not isinstance(native, CapturedTensor)
            or native.dtype != row["dtype"]
            or native.shape != tuple(row["shape"])
            or native.element_strides != tuple(row["element_strides"])
            or not isinstance(native.payload, bytes)
            or native.payload != payloads[view_id]
        ):
            raise BridgeFixtureError(
                f"{label} native Resident operand differs: {view_id}"
            )
    return value.artifacts


def _validate_bf16_finite(payload: bytes, label: str) -> None:
    for (word,) in struct.iter_unpack("<H", payload):
        if word & 0x7F80 == 0x7F80:
            raise BridgeFixtureError(f"{label} contains non-finite BF16")


def _validate_final_add(tensors: dict[str, CapturedTensor], label: str) -> None:
    branches = zip(
        struct.iter_unpack("<H", tensors["shared_output"].payload),
        struct.iter_unpack("<H", tensors["routed_output"].payload),
        struct.iter_unpack("<H", tensors["combined_output"].payload),
    )
    for (shared,), (routed,), (combined,) in branches:
        shared_f32 = struct.unpack("<f", struct.pack("<I", shared << 16))[0]
        routed_f32 = struct.unpack("<f", struct.pack("<I", routed << 16))[0]
        try:
            result = struct.unpack("<I", struct.pack("<f", shared_f32 + routed_f32))[0]
        except OverflowError as exc:
            raise BridgeFixtureError(f"{label} final-add overflows FP32") from exc
        rounded = ((result + 0x7FFF + ((result >> 16) & 1)) >> 16) & 0xFFFF
        if rounded != combined:
            raise BridgeFixtureError(f"{label} BF16 shared+routed final-add differs")


def _validate_capture(
    value: object, label: str
) -> tuple[dict[str, CapturedTensor], dict[str, dict[str, object]], str]:
    if not isinstance(value, dict) or set(value) != set(ARTIFACT_SPECS):
        raise BridgeFixtureError(f"{label} artifact set differs")
    tensors: dict[str, CapturedTensor] = {}
    receipts: dict[str, dict[str, object]] = {}
    for name, spec in ARTIFACT_SPECS.items():
        tensor = value[name]
        if not isinstance(tensor, CapturedTensor):
            raise BridgeFixtureError(f"{label} {name} is not a CapturedTensor")
        if (
            tensor.dtype != spec.dtype
            or tensor.shape != spec.shape
            or tensor.element_strides != spec.element_strides
        ):
            raise BridgeFixtureError(f"{label} {name} descriptor differs")
        if (
            not isinstance(tensor.payload, bytes)
            or len(tensor.payload) != spec.byte_count
        ):
            raise BridgeFixtureError(f"{label} {name} byte count differs")
        if tensor.dtype == "bf16":
            _validate_bf16_finite(tensor.payload, f"{label} {name}")
        tensors[name] = tensor
        receipts[name] = {
            "file": spec.filename,
            "dtype": spec.dtype,
            "shape": list(spec.shape),
            "element_strides": list(spec.element_strides),
            "bytes": len(tensor.payload),
            "sha256": _payload_sha256(tensor.payload),
        }

    route_ids = struct.unpack("<8i", tensors["route_ids"].payload)
    if route_ids != OFFICIAL_LAYER3_ROUTE_IDS:
        raise BridgeFixtureError(f"{label} official route differs: {list(route_ids)}")
    logits = struct.unpack("<256f", tensors["router_logits"].payload)
    route_weights = struct.unpack("<8f", tensors["route_weights"].payload)
    if not all(math.isfinite(item) for item in logits):
        raise BridgeFixtureError(f"{label} router logits are non-finite")
    if not all(
        math.isfinite(item) and item > 0 for item in route_weights
    ) or not math.isclose(sum(route_weights), 2.5, rel_tol=1e-5, abs_tol=1e-5):
        raise BridgeFixtureError(f"{label} route weights violate pinned semantics")
    _validate_final_add(tensors, label)
    return tensors, receipts, canonical_sha256(receipts)


def _reject_duplicate_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise BridgeFixtureError(f"receipt has duplicate key: {key}")
        result[key] = value
    return result


def _write_exact(stream, payload: bytes, label: str) -> None:
    written = stream.write(payload)
    if written != len(payload):
        raise BridgeFixtureError(f"{label} short write: {written} != {len(payload)}")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_file_durable(path: Path, payload: bytes) -> None:
    with path.open("xb") as stream:
        _write_exact(stream, payload, path.name)
        stream.flush()
        os.fsync(stream.fileno())


def _write_receipt_durable(path: Path, receipt: dict[str, object]) -> None:
    payload = (
        json.dumps(receipt, allow_nan=False, indent=2, sort_keys=True) + "\n"
    ).encode()
    temporary: Path | None = None
    try:
        descriptor, name = tempfile.mkstemp(prefix=".receipt.", dir=path.parent)
        temporary = Path(name)
        with os.fdopen(descriptor, "wb") as stream:
            _write_exact(stream, payload, "receipt.json")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        _fsync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def fixture_output_path(path: Path) -> Path:
    """Resolve the parent only, so an unsafe output leaf is never dereferenced."""

    raw = Path(path).expanduser()
    if raw.name in ("", ".", "..") or ".." in raw.parts or raw.is_symlink():
        raise BridgeFixtureError(f"fixture output path is unsafe: {raw}")
    return raw.parent.resolve(strict=False) / raw.name


def _remove_private_staging(path: Path, expected_files: set[str]) -> None:
    # Only our flat, recognized private files are recoverable scratch. Never
    # recursively delete an unknown directory or follow a staging symlink.
    if path.is_symlink() or not path.is_dir():
        raise BridgeFixtureError("private staging path is unsafe")
    children = list(path.iterdir())
    for child in children:
        if (
            child.is_symlink()
            or not child.is_file()
            or child.stat().st_nlink != 1
            or (
                child.name not in expected_files
                and not child.name.startswith(".receipt.")
            )
        ):
            raise BridgeFixtureError(
                f"private staging contains unsafe/unknown file: {child.name}"
            )
    for child in children:
        child.unlink()
    path.rmdir()


def _read_regular_file(path: Path, maximum: int, label: str) -> bytes:
    try:
        descriptor = os.open(
            path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
        )
    except OSError as exc:
        raise BridgeFixtureError(f"{label} is missing or unsafe: {path}") from exc
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size > maximum
        ):
            raise BridgeFixtureError(f"{label} is unsafe or oversized: {path}")
        payload = stream.read(maximum + 1)
        if len(payload) > maximum:
            raise BridgeFixtureError(f"{label} is oversized: {path}")
        return payload


def _read_receipt(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            _read_regular_file(path, 128 * 1024, "fixture receipt"),
            object_pairs_hook=_reject_duplicate_fields,
        )
    except FileNotFoundError as exc:
        raise BridgeFixtureError(f"fixture receipt is missing: {path}") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise BridgeFixtureError(f"fixture receipt is invalid: {exc}") from exc
    return _exact_mapping(value, RECEIPT_FIELDS, "receipt")


def verify_bridge_fixture(root: Path) -> dict[str, object]:
    """Independently verify one complete, published bridge fixture."""

    root = fixture_output_path(root)
    if root.is_symlink() or not root.is_dir():
        raise BridgeFixtureError(f"fixture directory is missing or unsafe: {root}")
    receipt = _read_receipt(root / "receipt.json")
    if (
        type(receipt.get("schema_version")) is not int
        or receipt.get("schema_version") != 1
        or receipt.get("kind") != _KIND
    ):
        raise BridgeFixtureError("fixture receipt identity differs")
    _validate_target(receipt.get("target"))
    _validate_reference(receipt.get("reference"))
    _validate_input(receipt.get("input"))
    _validate_environment(receipt.get("environment"))
    resident_views = _validate_resident_views(receipt.get("resident_views"))
    if _canonical_bytes(receipt.get("resident_oracle")) != _canonical_bytes(
        _RESIDENT_ORACLE
    ):
        raise BridgeFixtureError("Resident native Oracle receipt differs")
    artifacts = receipt.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != set(ARTIFACT_SPECS):
        raise BridgeFixtureError("fixture artifact set differs")
    expected_files = {"receipt.json"}
    captured: dict[str, CapturedTensor] = {}
    for name, spec in ARTIFACT_SPECS.items():
        row = _exact_mapping(
            artifacts[name], _ARTIFACT_RECEIPT_FIELDS, f"artifact {name}"
        )
        expected = {
            "file": spec.filename,
            "dtype": spec.dtype,
            "shape": list(spec.shape),
            "element_strides": list(spec.element_strides),
            "bytes": spec.byte_count,
        }
        observed = {key: row.get(key) for key in expected}
        if _canonical_bytes(observed) != _canonical_bytes(expected):
            raise BridgeFixtureError(f"artifact descriptor differs: {name}")
        _digest(row.get("sha256"), f"artifact {name}.sha256")
        path = root / spec.filename
        if path.is_symlink() or not path.is_file():
            raise BridgeFixtureError(f"artifact is missing or unsafe: {name}")
        payload = _read_regular_file(path, spec.byte_count, f"artifact {name}")
        if len(payload) != spec.byte_count:
            raise BridgeFixtureError(f"artifact length differs: {name}")
        if _payload_sha256(payload) != row["sha256"]:
            raise BridgeFixtureError(f"artifact hash differs: {name}")
        captured[name] = CapturedTensor(
            dtype=spec.dtype,
            shape=spec.shape,
            element_strides=spec.element_strides,
            payload=payload,
        )
        expected_files.add(spec.filename)
    for view_id, row in resident_views.items():
        payload = _read_regular_file(
            root / row["file"], row["bytes"], f"Resident {view_id}"
        )
        if len(payload) != row["bytes"]:
            raise BridgeFixtureError(f"Resident payload length differs: {view_id}")
        if _payload_sha256(payload) != row["sha256"]:
            raise BridgeFixtureError(f"Resident payload hash differs: {view_id}")
        expected_files.add(row["file"])
    if {path.name for path in root.iterdir()} != expected_files:
        raise BridgeFixtureError("fixture directory contains unknown files")
    _tensors, verified_artifacts, capture_sha256 = _validate_capture(
        captured, "published fixture"
    )
    if verified_artifacts != artifacts:
        raise BridgeFixtureError("published artifact receipts differ")
    if (
        receipt.get("first_capture_sha256") != capture_sha256
        or receipt.get("second_capture_sha256") != capture_sha256
        or receipt.get("bitwise_repeatable") is not True
    ):
        raise BridgeFixtureError("fixture repeatability receipt differs")
    return receipt


def _require_request_match(
    receipt: dict[str, object],
    *,
    target: dict[str, Any],
    reference: dict[str, Any],
    input_binding: dict[str, Any],
    environment: dict[str, Any],
    resident_views: dict[str, dict[str, Any]],
) -> None:
    expected = {
        "target": target,
        "reference": reference,
        "input": input_binding,
        "environment": environment,
        "resident_views": resident_views,
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise BridgeFixtureError("published fixture request differs")


def freeze_bridge_fixture(
    output_dir: Path,
    *,
    capture_once: Callable[[], CapturePass],
    target: dict[str, object],
    reference: dict[str, object],
    input_binding: dict[str, object],
    environment: dict[str, object],
    resident_views: dict[str, dict[str, object]],
    resident_payloads: dict[str, bytes],
) -> dict[str, object]:
    """Capture twice and atomically publish a content-addressed fixture.

    A complete public directory is immutable and idempotently reused.  A fully
    durable staging directory left by a crash immediately before rename is
    promoted without repeating the expensive upstream forward.  Any incomplete
    private staging directory is discarded before a fresh two-pass capture.
    """

    validated_target = _validate_target(target)
    validated_reference = _validate_reference(reference)
    validated_input = _validate_input(input_binding)
    validated_environment = _validate_environment(environment)
    validated_views = _validate_resident_views(resident_views)
    validated_payloads = _validate_resident_payloads(resident_payloads, validated_views)
    output = fixture_output_path(output_dir)
    parent = output.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = parent / f".{output.name}.partial"
    lock_path = parent / f".{output.name}.lock"

    try:
        lock_descriptor = os.open(
            lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
        )
    except OSError as exc:
        raise BridgeFixtureError("fixture lock path is unsafe") from exc
    with os.fdopen(lock_descriptor, "r+b") as lock:
        lock_info = os.fstat(lock.fileno())
        if not stat.S_ISREG(lock_info.st_mode) or lock_info.st_nlink != 1:
            raise BridgeFixtureError("fixture lock path is unsafe")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if output.exists() or output.is_symlink():
            published = verify_bridge_fixture(output)
            _require_request_match(
                published,
                target=validated_target,
                reference=validated_reference,
                input_binding=validated_input,
                environment=validated_environment,
                resident_views=validated_views,
            )
            return published
        if staging.exists() or staging.is_symlink():
            try:
                recovered = verify_bridge_fixture(staging)
            except BridgeFixtureError:
                _remove_private_staging(
                    staging,
                    {"receipt.json"}
                    | {spec.filename for spec in ARTIFACT_SPECS.values()}
                    | {row["file"] for row in validated_views.values()},
                )
            else:
                _require_request_match(
                    recovered,
                    target=validated_target,
                    reference=validated_reference,
                    input_binding=validated_input,
                    environment=validated_environment,
                    resident_views=validated_views,
                )
                os.replace(staging, output)
                _fsync_directory(parent)
                return recovered

        first, first_receipts, first_sha256 = _validate_capture(
            _validate_native_pass(
                capture_once(), validated_views, validated_payloads, "first capture"
            ),
            "first capture",
        )
        second, second_receipts, second_sha256 = _validate_capture(
            _validate_native_pass(
                capture_once(), validated_views, validated_payloads, "second capture"
            ),
            "second capture",
        )
        if first_receipts != second_receipts or any(
            first[name].payload != second[name].payload for name in ARTIFACT_SPECS
        ):
            raise BridgeFixtureError("two captures are not bitwise identical")
        if first_sha256 != second_sha256:
            raise BridgeFixtureError("two capture content addresses differ")

        receipt: dict[str, object] = {
            "schema_version": 1,
            "kind": _KIND,
            "target": validated_target,
            "reference": validated_reference,
            "input": validated_input,
            "environment": validated_environment,
            "artifacts": first_receipts,
            "resident_views": validated_views,
            "resident_oracle": dict(_RESIDENT_ORACLE),
            "first_capture_sha256": first_sha256,
            "second_capture_sha256": second_sha256,
            "bitwise_repeatable": True,
        }
        staging.mkdir(mode=0o755)
        for name, spec in ARTIFACT_SPECS.items():
            _write_file_durable(staging / spec.filename, first[name].payload)
        for view_id, row in validated_views.items():
            _write_file_durable(staging / row["file"], validated_payloads[view_id])
        _write_receipt_durable(staging / "receipt.json", receipt)
        verify_bridge_fixture(staging)
        _fsync_directory(staging)
        os.replace(staging, output)
        _fsync_directory(parent)
        return verify_bridge_fixture(output)
