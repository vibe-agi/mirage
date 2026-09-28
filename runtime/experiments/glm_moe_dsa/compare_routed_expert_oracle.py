"""Compare Mirage and pinned-vLLM fixed routed-Expert BF16 outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import tempfile
from pathlib import Path
from typing import NoReturn


class ComparisonError(RuntimeError):
    """Raised when receipts are incompatible or artifacts are untrusted."""


_DIGEST_LENGTH = 64
_COSINE_GATE = 0.9999
_NORMALIZED_RMSE_GATE = 0.01
_MODEL_ID = "zai-org/GLM-5.3"
_REVISION = "187fb9fff6319062325ff825627ef6db084d9bc6"
_CONFIG_SHA256 = "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69"
_SOURCE_LAYOUT_SHA256 = (
    "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb"
)
_GENERATOR_ID = "affine-mod257-qdiv64-bf16-v1"
_HIDDEN_SHA256 = "7ed931f082f900d554d69bfc4e296729e16af9a68b65d3f3f519bea92cb109aa"
_ROUTE_IDS_SHA256 = "ff1f6ee5d67458cfac950f62e93042e21fcb867e2234dcc8721801231064ad40"
_ROUTE_WEIGHTS_SHA256 = (
    "581a97dad2b12cd494aba9dd4309a88770bd462d43ae930bbcaa3b809560d2b2"
)
_ROUTE_IDS = list(range(8))
_ROUTE_WEIGHTS = [
    0.25,
    0.1875,
    0.15625,
    0.125,
    0.09375,
    0.078125,
    0.0625,
    0.046875,
]
_HIDDEN_SIZE = 6_144
_PACK_BYTES = 304_349_184
_KERNEL_ID = "glm_moe_dsa.fp8_routed_expert.v1"
_QUANTIZATION_ID = "glm-moe-dsa-fp8-block128-e8m0-v1"
_TARGET_SM = "sm_121"
_PLUGIN_ID = "mirage.glm_moe_dsa.reference_routed_expert.v1"
_PLUGIN_IMPLEMENTATION = "scalar-cuda-correctness-reference"
_PINNED_VLLM_IMAGE = "ghcr.io/miaai-lab/glm-5.3-flash-2x-dgx-sparks:exl3"
_PINNED_VLLM_IMAGE_ID = (
    "sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa"
)
_PINNED_VLLM_REVISION = "487ecf187d3dfe74d2cf6119a92881dba403c219"


def _fail(message: str) -> NoReturn:
    raise ComparisonError(message)


def _object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        _fail(f"{label} must be an object")
    return value


def _load(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_bytes())
    except OSError as exc:
        raise ComparisonError(f"cannot read {label}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ComparisonError(f"invalid {label}: {exc.msg}") from exc
    return _object(value, label)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _safe_raw(report_path: Path, output: dict[str, object], label: str) -> bytes:
    raw_name = output.get("raw_file")
    if (
        not isinstance(raw_name, str)
        or not raw_name
        or Path(raw_name).name != raw_name
        or raw_name in {".", ".."}
    ):
        _fail(f"{label}.raw_file must be a safe basename")
    try:
        parent = report_path.resolve(strict=True).parent
        path = (parent / raw_name).resolve(strict=True)
    except OSError as exc:
        raise ComparisonError(f"cannot resolve {label} artifact: {exc}") from exc
    if path.parent != parent or not path.is_file():
        _fail(f"{label} artifact must be a regular sibling file")
    payload = path.read_bytes()
    if output.get("dtype") != "BF16":
        _fail(f"{label} dtype is not BF16")
    shape = output.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in shape
        )
    ):
        _fail(f"{label} shape is invalid")
    elements = shape[0] * shape[1]
    if output.get("bytes") != elements * 2 or len(payload) != elements * 2:
        _fail(f"{label} byte accounting differs")
    digest = output.get("sha256")
    if (
        not isinstance(digest, str)
        or len(digest) != _DIGEST_LENGTH
        or _sha256(payload) != digest
    ):
        _fail(f"{label} SHA-256 differs")
    return payload


def _fixture(report: dict[str, object], label: str) -> dict[str, object]:
    direct = report.get("fixture")
    if isinstance(direct, dict):
        return direct
    # The CUDA harness keeps the same facts in a richer fixed_input object.
    fixed = _object(report.get("fixed_input"), f"{label}.fixed_input")
    hidden = _object(fixed.get("hidden"), f"{label}.fixed_input.hidden")
    route_ids = _object(fixed.get("route_ids"), f"{label}.fixed_input.route_ids")
    weights = _object(fixed.get("route_weights"), f"{label}.fixed_input.route_weights")
    invocation = report.get("invocation")
    layer_id = invocation.get("layer_id") if isinstance(invocation, dict) else None
    return {
        "generator_id": fixed.get("generator_id"),
        "layer_id": layer_id,
        "hidden_sha256": hidden.get("sha256"),
        "route_ids_sha256": route_ids.get("sha256"),
        "route_weights_sha256": weights.get("sha256"),
        "route_ids": route_ids.get("values"),
        "route_weights": weights.get("values"),
    }


def _bf16_values(payload: bytes) -> list[float]:
    result: list[float] = []
    for (bits,) in struct.iter_unpack("<H", payload):
        result.append(struct.unpack("<f", struct.pack("<I", bits << 16))[0])
    return result


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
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


def compare_reports(mirage_path: Path, oracle_path: Path) -> dict[str, object]:
    mirage_path = Path(mirage_path)
    oracle_path = Path(oracle_path)
    mirage = _load(mirage_path, "Mirage report")
    oracle = _load(oracle_path, "upstream Oracle report")
    if (
        mirage.get("schema_version") != 1
        or mirage.get("kind") != "glm-moe-dsa-fixed-routed-expert-result"
        or mirage.get("status") != "completed-not-compared"
    ):
        _fail("Mirage receipt is not a completed v1 fixed-routed result")
    if (
        oracle.get("schema_version") != 1
        or oracle.get("kind") != "glm-moe-dsa-fixed-routed-expert-upstream-oracle"
        or oracle.get("status") != "pass"
    ):
        _fail("upstream Oracle receipt is not a passing v1 result")
    mirage_target = _object(mirage.get("target"), "Mirage target")
    oracle_target = _object(oracle.get("target"), "Oracle target")
    expected_target = {
        "model_id": _MODEL_ID,
        "revision": _REVISION,
        "config_sha256": _CONFIG_SHA256,
        "source_layout_sha256": _SOURCE_LAYOUT_SHA256,
    }
    for key, expected in expected_target.items():
        if mirage_target.get(key) != oracle_target.get(key):
            _fail(f"Target {key} differs between receipts")
        if mirage_target.get(key) != expected:
            _fail(f"Target {key} differs from the pinned fixture")
    mirage_fixture = _fixture(mirage, "Mirage")
    oracle_fixture = _fixture(oracle, "Oracle")
    for key in (
        "generator_id",
        "layer_id",
        "hidden_sha256",
        "route_ids_sha256",
        "route_weights_sha256",
        "route_ids",
        "route_weights",
    ):
        if mirage_fixture.get(key) != oracle_fixture.get(key):
            _fail(f"fixed fixture {key} differs between receipts")
    if (
        mirage_fixture.get("generator_id") != _GENERATOR_ID
        or mirage_fixture.get("layer_id") != 3
        or mirage_fixture.get("hidden_sha256") != _HIDDEN_SHA256
        or mirage_fixture.get("route_ids_sha256") != _ROUTE_IDS_SHA256
        or mirage_fixture.get("route_weights_sha256") != _ROUTE_WEIGHTS_SHA256
        or mirage_fixture.get("route_ids") != _ROUTE_IDS
        or mirage_fixture.get("route_weights") != _ROUTE_WEIGHTS
    ):
        _fail("fixed routed fixture differs from the P4 acceptance vector")
    gate = _object(mirage.get("evidence_gate"), "Mirage evidence_gate")
    if (
        gate.get("name") != "bounded-eight-distinct-experts"
        or gate.get("weak") is not False
        or gate.get("distinct_block_count") != 8
    ):
        _fail("comparison requires eight real Mirage Expert Blocks")
    plugin = _object(mirage.get("plugin"), "Mirage plugin")
    expected_plugin = {
        "abi_version": 1,
        "plugin_id": _PLUGIN_ID,
        "implementation": _PLUGIN_IMPLEMENTATION,
        "online_python": False,
        "online_pytorch": False,
        "online_vllm_runtime": False,
        "online_repack": False,
        "online_jit": False,
        "launch_time_cuda_malloc": False,
    }
    for key, expected in expected_plugin.items():
        if plugin.get(key) != expected:
            _fail(f"Mirage plugin {key} differs from the accepted CUDA harness")
    hardware = _object(mirage.get("hardware"), "Mirage hardware")
    if hardware.get("compute_capability") != [12, 1]:
        _fail("Mirage execution did not run on SM121")
    reference = _object(oracle.get("reference"), "Oracle reference")
    expected_reference = {
        "container_image": _PINNED_VLLM_IMAGE,
        "container_image_id": _PINNED_VLLM_IMAGE_ID,
        "vllm_revision": _PINNED_VLLM_REVISION,
        "cuda_capability": [12, 1],
        "harness_report_sha256": _sha256(mirage_path.read_bytes()),
    }
    for key, expected in expected_reference.items():
        if reference.get(key) != expected:
            _fail(f"Oracle reference {key} differs from the pinned evidence chain")
    mirage_package = _object(mirage.get("package"), "Mirage package")
    if (
        mirage_package.get("kernel_id") != _KERNEL_ID
        or mirage_package.get("quantization_id") != _QUANTIZATION_ID
        or mirage_package.get("target_sm") != _TARGET_SM
    ):
        _fail("Mirage Package kernel/quantization/SM identity differs")
    package = _object(oracle.get("package_verification"), "Oracle package_verification")
    if (
        package.get("block_count") != 8
        or package.get("all_blocks_byte_equal") is not True
        or package.get("pack_bytes") != _PACK_BYTES
    ):
        _fail("upstream Oracle did not byte-close all eight Expert Blocks")
    for mirage_key, oracle_key in (
        ("index_sha256", "index_sha256"),
        ("pack_sha256", "pack_sha256"),
        ("pack_bytes", "pack_bytes"),
    ):
        if mirage_package.get(mirage_key) != package.get(oracle_key):
            _fail(f"Package {mirage_key} differs between receipts")

    mirage_output = _object(mirage.get("output"), "Mirage output")
    oracle_output = _object(oracle.get("output"), "Oracle output")
    if mirage_output.get("shape") != [1, _HIDDEN_SIZE] or oracle_output.get(
        "shape"
    ) != [1, _HIDDEN_SIZE]:
        _fail("output shapes differ")
    mirage_raw = _safe_raw(mirage_path, mirage_output, "Mirage output")
    oracle_raw = _safe_raw(oracle_path, oracle_output, "Oracle output")
    if len(mirage_raw) != len(oracle_raw):
        _fail("output byte sizes differ")
    left = _bf16_values(mirage_raw)
    right = _bf16_values(oracle_raw)
    finite = all(math.isfinite(value) for value in left + right)
    dot = sum(a * b for a, b in zip(left, right))
    left_l2 = sum(value * value for value in left)
    right_l2 = sum(value * value for value in right)
    difference_l2 = sum((a - b) ** 2 for a, b in zip(left, right))
    if left_l2 == 0.0 or right_l2 == 0.0:
        cosine = 1.0 if left == right else 0.0
    else:
        cosine = dot / math.sqrt(left_l2 * right_l2)
    normalized_rmse = (
        math.sqrt(difference_l2 / right_l2)
        if right_l2 > 0.0
        else (0.0 if difference_l2 == 0.0 else math.inf)
    )
    accepted = (
        finite and cosine >= _COSINE_GATE and normalized_rmse <= _NORMALIZED_RMSE_GATE
    )
    return {
        "schema_version": 1,
        "kind": "glm-moe-dsa-fixed-routed-expert-comparison",
        "status": "pass" if accepted else "fail",
        "target": {
            "model_id": mirage_target.get("model_id"),
            "revision": mirage_target.get("revision"),
        },
        "fixture": {
            key: mirage_fixture.get(key)
            for key in (
                "generator_id",
                "layer_id",
                "hidden_sha256",
                "route_ids_sha256",
                "route_weights_sha256",
                "route_ids",
                "route_weights",
            )
        },
        "outputs": {
            "elements": len(left),
            "mirage_sha256": _sha256(mirage_raw),
            "oracle_sha256": _sha256(oracle_raw),
        },
        "metrics": {
            "all_finite": finite,
            "bitwise_equal": mirage_raw == oracle_raw,
            "cosine_similarity": cosine,
            "normalized_rmse": normalized_rmse,
        },
        "gates": {
            "cosine_similarity_min": _COSINE_GATE,
            "normalized_rmse_max": _NORMALIZED_RMSE_GATE,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirage-report", type=Path, required=True)
    parser.add_argument("--oracle-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = compare_reports(args.mirage_report, args.oracle_report)
    except ComparisonError as exc:
        parser.error(str(exc))
    _atomic_json(args.output, result)
    metrics = _object(result.get("metrics"), "comparison metrics")
    cosine = metrics.get("cosine_similarity")
    normalized_rmse = metrics.get("normalized_rmse")
    if not isinstance(cosine, float) or not isinstance(normalized_rmse, float):
        _fail("comparison metrics are not floating-point values")
    print(
        f"status={result['status']} cosine={cosine:.9f} "
        f"normalized_rmse={normalized_rmse:.9f} output={args.output}"
    )
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
