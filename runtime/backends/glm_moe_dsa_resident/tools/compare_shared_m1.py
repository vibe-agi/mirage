"""Host-only comparison of frozen native and independent shared-MLP stages."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
from pathlib import Path
from typing import Any

from shared_m1_oracle import (
    MODEL_ID,
    MODEL_REVISION,
    OUTPUT_BYTES,
    REFERENCE_IMAGE_ID,
    SOURCE_HASHES,
    VLLM_REVISION,
)


class ComparisonError(ValueError):
    pass


def require(value: bool, reason: str) -> None:
    if not value:
        raise ComparisonError(reason)


def canonical(value: Any) -> bytes:
    return json.dumps(
        value, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).encode()


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def read_regular(filename: Path, maximum: int) -> bytes:
    require(
        filename.is_file() and not filename.is_symlink(),
        "artifact is not a regular file",
    )
    require(0 < filename.stat().st_size <= maximum, "artifact exceeds bounded extent")
    with filename.open("rb") as stream:
        result = stream.read(maximum + 1)
    require(0 < len(result) <= maximum, "artifact changed during bounded read")
    return result


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON field: {key}")
        result[key] = value
    return result


def read_result(
    root: Path, filename: str, expected_kind: str
) -> tuple[dict[str, Any], dict[str, bytes]]:
    require(root.is_dir() and not root.is_symlink(), "result root is unsafe")
    metadata = json.loads(
        read_regular(root / filename, 128 * 1024),
        object_pairs_hook=_unique_object,
        parse_constant=lambda value: (_ for _ in ()).throw(
            ComparisonError(f"nonfinite JSON: {value}")
        ),
    )
    require(
        type(metadata) is dict
        and type(metadata.get("schema_version")) is int
        and metadata["schema_version"] == 1
        and metadata.get("kind") == expected_kind,
        "result identity differs",
    )
    rows = metadata.get("artifacts")
    require(
        type(rows) is dict and set(rows) == set(OUTPUT_BYTES),
        "stage artifact set differs",
    )
    artifacts: dict[str, bytes] = {}
    for role, size in OUTPUT_BYTES.items():
        row = rows[role]
        require(type(row) is dict, "artifact row is not an object")
        name = row.get("file")
        require(
            isinstance(name, str)
            and name not in ("", ".", "..")
            and "/" not in name
            and "\\" not in name,
            "artifact is not a safe basename",
        )
        require(
            type(row.get("bytes")) is int
            and row["bytes"] == size
            and re.fullmatch(r"[0-9a-f]{64}", str(row.get("sha256"))) is not None,
            "artifact descriptor differs",
        )
        if "role" in row:
            require(row["role"] == role, "artifact role differs")
        payload = read_regular(root / name, size)
        require(
            len(payload) == size and digest(payload) == row["sha256"],
            "artifact content differs",
        )
        artifacts[role] = payload
    return metadata, artifacts


def compare_bf16(actual: bytes, expected: bytes) -> dict[str, Any]:
    require(
        len(actual) == len(expected) and len(actual) != 0 and len(actual) % 2 == 0,
        "BF16 comparison extents differ",
    )
    a_bits = struct.unpack(f"<{len(actual) // 2}H", actual)
    b_bits = struct.unpack(f"<{len(expected) // 2}H", expected)
    a = [struct.unpack("<f", struct.pack("<I", item << 16))[0] for item in a_bits]
    b = [struct.unpack("<f", struct.pack("<I", item << 16))[0] for item in b_bits]
    finite = all(math.isfinite(item) for item in a + b)
    exact = sum(x == y for x, y in zip(a_bits, b_bits))
    result: dict[str, Any] = {
        "all_finite": finite,
        "bitwise_equal": actual == expected,
        "exact_elements": exact,
        "passed": False,
    }
    if not finite:
        result.update(cosine=None, normalized_rmse=None, max_abs=None)
        return result
    aa = math.fsum(x * x for x in a)
    bb = math.fsum(y * y for y in b)
    error = math.fsum((x - y) ** 2 for x, y in zip(a, b))
    cosine = (
        1.0
        if aa == bb == 0
        else 0.0
        if aa == 0 or bb == 0
        else math.fsum(x * y for x, y in zip(a, b)) / math.sqrt(aa * bb)
    )
    nrmse = 0.0 if bb == error == 0 else None if bb == 0 else math.sqrt(error / bb)
    result.update(
        cosine=cosine,
        normalized_rmse=nrmse,
        max_abs=max(abs(x - y) for x, y in zip(a, b)),
        passed=cosine >= 0.9999 and nrmse is not None and nrmse <= 0.01,
    )
    return result


def compare(
    native_root: Path, oracle_root: Path, expected_fixture_sha256: str
) -> dict[str, Any]:
    require(
        re.fullmatch(r"[0-9a-f]{64}", expected_fixture_sha256) is not None,
        "external fixture digest is malformed",
    )
    native, actual = read_result(
        native_root, "result.json", "mirage-glm-shared-m1-native-result"
    )
    oracle, expected = read_result(
        oracle_root, "oracle.json", "mirage-glm-shared-m1-upstream-oracle"
    )
    require(
        native.get("fixture_sha256")
        == oracle.get("fixture_sha256")
        == expected_fixture_sha256,
        "results do not bind the externally selected Bridge fixture",
    )
    require(
        oracle.get("model_id") == MODEL_ID
        and oracle.get("revision") == MODEL_REVISION
        and type(oracle.get("layer_id")) is int
        and oracle["layer_id"] == 3
        and oracle.get("vllm_revision") == VLLM_REVISION
        and oracle.get("reference_image_id") == REFERENCE_IMAGE_ID
        and oracle.get("source_sha256") == SOURCE_HASHES,
        "independent Oracle provenance differs",
    )
    require(
        oracle.get("bitwise_repeatable") is True
        and oracle.get("source_to_final_operand_equality") is True
        and type(oracle.get("independent_loads")) is int
        and oracle["independent_loads"] == 2,
        "independent native-path equality evidence is absent",
    )
    require(
        native.get("workspace_bytes") == 16896
        and native.get("traced_nontraced_equal") is True,
        "native execution evidence differs",
    )
    for key in ("glue_source_sha256", "glue_cubin_sha256"):
        require(
            re.fullmatch(r"[0-9a-f]{64}", str(native.get(key))) is not None,
            "native glue hash missing",
        )
    stages: dict[str, Any] = {}
    for role in OUTPUT_BYTES:
        if role.endswith(("fp8", "scale_i32")):
            equal = actual[role] == expected[role]
            stages[role] = {
                "bitwise_equal": equal,
                "passed": equal,
                "differing_bytes": sum(
                    a != b for a, b in zip(actual[role], expected[role])
                ),
            }
        else:
            stages[role] = compare_bf16(actual[role], expected[role])
    passed = all(stage["passed"] for stage in stages.values())
    return {
        "schema_version": 1,
        "kind": "mirage-glm-shared-m1-stage-comparison",
        "status": "shared-standalone-numerically-accepted"
        if passed
        else "numerical-gate-failed",
        "scope": "one official layer-3 shared-MLP input; no Router, lifecycle, performance, or whole-model claim",
        "fixture_sha256": expected_fixture_sha256,
        "native_receipt_sha256": digest(canonical(native)),
        "oracle_receipt_sha256": digest(canonical(oracle)),
        "fixed_gate": {
            "fp8_and_complete_packed_scales": "byte-exact",
            "bf16_cosine_min": 0.9999,
            "bf16_normalized_rmse_max": 0.01,
            "all_bf16_finite": True,
        },
        "stages": stages,
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--oracle-root", type=Path, required=True)
    parser.add_argument("--expected-fixture-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = compare(
            args.native_root, args.oracle_root, args.expected_fixture_sha256
        )
        with args.output.open("xb") as stream:
            stream.write(canonical(result) + b"\n")
        return 0 if result["passed"] else 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"shared comparison failed: {error}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
