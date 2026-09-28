"""Verify the real M=2 latent-BMM Plugin against two frozen captures."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[3] / "experiments/glm_moe_dsa"
sys.path.insert(0, str(EXPERIMENTS))

from full_generation_reference import capture
import verify_latent_bmm_native as comparison


REFERENCE_SHA256 = {
    "a": "2421f0b80cb3093863b814da6b29097a254c7a2d5b3a779e98d4f321cb81d1fb",
    "b": "ea9c0a5b2093e11952be5f89c24c666448aac383bcf214069db3def1e5f36a36",
}
MODEL_ROOT_SHA256 = comparison.MODEL_ROOT_SHA256
SOURCE_PINS = {
    "native_probe": "6551d1ce631367776455529db92f586b7b237c341b95aa7f1058cc2ea337e330",
    "comparison": "5bc739f5a050164eaba316ca6436c865194206c63b78fef11a2d5ea33af47cfc",
    "package_reader": "a7813b2f694539b9c32817ae3be11bef5baf90f689595aab60ec8872e60bac49",
    "capture_reader": "996652f989c7281dd77f7c74081808cea7cc537a0d552ab36c85962208dd5465",
}
_BLAS_ENVIRONMENT = (
    "CUBLASLT_WORKSPACE_SIZE", "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "TORCH_BLAS_PREFER_CUBLASLT",
    "TORCH_CUBLASLT_UNIFIED_WORKSPACE",
)

_BASE_ROLES = {
    "attention_input", "index_k", "index_rope_rows", "k_bias", "k_pe",
    "k_weight", "kpe_rope_rows", "kv_c", "kv_gamma", "normalized_q_c",
    "positions", "q_c", "q_gamma", "qkv_combined", "slot_mapping",
    "topk_before",
}
_ARTIFACT_ROLES = _BASE_ROLES | {
    f"bmm_{operation}_{operand}_{form}"
    for operation in ("q", "value")
    for operand in ("input", "weight", "output")
    for form in ("logical", "storage")
}
_WIRE_ARTIFACTS = {
    "bmm_q_input_storage": ("U8", [65536], [1], 65536),
    "bmm_value_input_storage": ("U8", [131072], [1], 131072),
    "bmm_q_weight_logical": ("BF16", [64, 192, 512], [98304, 512, 1], 12582912),
    "bmm_value_weight_logical": ("BF16", [64, 512, 256], [131072, 256, 1], 16777216),
    "bmm_q_output_logical": ("BF16", [64, 2, 512], [1024, 512, 1], 131072),
    "bmm_value_output_logical": ("BF16", [64, 2, 256], [512, 256, 1], 65536),
}
_PACKAGE_OPERANDS = (
    ("q", "resident.layer.0.w_uk_t", [64, 192, 512], [98304, 512, 1], 12582912),
    ("value", "resident.layer.0.w_uv", [64, 512, 256], [131072, 256, 1], 16777216),
)


def _same(actual, expected, label: str) -> None:
    comparison._same(actual, expected, "M2 " + label)


def _read(path: Path, maximum: int = 64 * 1024**2) -> bytes:
    return capture.read_regular(path, maximum)


def _sha_file(path: Path) -> str:
    return capture.sha(_read(path))


def _source_hashes() -> dict[str, str]:
    return {
        "plugin": _sha_file(HERE.parent / "src/plugin.cpp"),
        "plugin_header": _sha_file(
            HERE.parent / "include/mirage/backends/glm_moe_dsa_resident/latent_bmm_plugin.hpp"
        ),
        "native_probe": _sha_file(HERE / "native_probe.cpp"),
        "comparison": _sha_file(Path(comparison.__file__)),
        "package_reader": _sha_file(Path(comparison.operands.__file__)),
        "capture_reader": _sha_file(Path(capture.__file__)),
        "verifier": _sha_file(Path(__file__)),
    }


def _load_reference(root: Path, expected_sha256: str) -> tuple[dict, dict[str, bytes]]:
    root = Path(root).absolute()
    receipt_raw = _read(root / "receipt.json", 1024 * 1024)
    _same(capture.sha(receipt_raw), expected_sha256, "frozen reference receipt")
    receipt = capture.json_object(receipt_raw)
    for call in receipt["extra_observation"]["calls"]:
        environment = call["blas_configuration"]["environment"]
        _same(sorted(environment), sorted(_BLAS_ENVIRONMENT), "BLAS environment names")
        if any(environment[name] is not None for name in _BLAS_ENVIRONMENT):
            raise ValueError("M2 frozen BLAS environment differs")
    for name in _BLAS_ENVIRONMENT:
        if os.environ.get(name) is not None:
            raise ValueError("M2 current BLAS environment differs: " + name)
    artifacts = receipt.get("artifacts")
    physical = receipt.get("physical_views")
    if not isinstance(artifacts, dict) or set(artifacts) != _ARTIFACT_ROLES:
        raise ValueError("M2 frozen reference artifact roles differ")
    if not isinstance(physical, dict) or set(physical) != _ARTIFACT_ROLES:
        raise ValueError("M2 frozen reference physical-view roles differ")
    for role, (dtype, shape, strides, size) in _WIRE_ARTIFACTS.items():
        row = artifacts[role]
        _same(
            [row.get(key) for key in ("dtype", "shape", "element_strides", "bytes")],
            [dtype, shape, strides, size],
            role + " typed extent",
        )
    # These actual storage views justify the head/token transpose below.
    _same(
        physical["bmm_q_input_storage"].get("source_view"),
        {"dtype": "BF16", "element_bytes": 2, "shape": [64, 2, 192],
         "element_strides": [256, 16384, 1], "storage_offset": 0, "storage_bytes": 65536},
        "q input storage view",
    )
    _same(
        physical["bmm_value_input_storage"].get("source_view"),
        {"dtype": "BF16", "element_bytes": 2, "shape": [64, 2, 512],
         "element_strides": [512, 32768, 1], "storage_offset": 0, "storage_bytes": 131072},
        "value input storage view",
    )
    _same(
        [physical[role].get("element_strides") for role in
         ("bmm_q_output_logical", "bmm_value_output_logical")],
        [[1024, 512, 1], [256, 16384, 1]],
        "actual output layouts",
    )
    return receipt, {
        role: capture.load_raw(root, artifacts[role]) for role in sorted(artifacts)
    }


def _load_references(reference_a: Path, reference_b: Path) -> tuple[dict, dict[str, bytes]]:
    left_receipt, left = _load_reference(reference_a, REFERENCE_SHA256["a"])
    _, right = _load_reference(reference_b, REFERENCE_SHA256["b"])
    for role in sorted(_ARTIFACT_ROLES):
        if left[role] != right[role]:
            raise ValueError("M2 frozen A/B raw differs: " + role)
    if left["bmm_q_weight_storage"] != left["bmm_value_weight_storage"]:
        raise ValueError("M2 captured shared weight storage differs")
    return left_receipt, left


def _transpose_head_token(raw: bytes, heads: int, tokens: int, width: int) -> bytes:
    row_bytes = width * 2
    if len(raw) != heads * tokens * row_bytes:
        raise ValueError("M2 BMM transpose extent differs")
    view = memoryview(raw)
    return b"".join(
        view[(head * tokens + token) * row_bytes:(head * tokens + token + 1) * row_bytes]
        for token in range(tokens)
        for head in range(heads)
    )


def _expected_outputs(payloads: dict[str, bytes]) -> dict[str, bytes]:
    expected = {
        "q": _transpose_head_token(payloads["bmm_q_output_logical"], 64, 2, 512),
        "value": _transpose_head_token(payloads["bmm_value_output_logical"], 64, 2, 256),
    }
    if expected["value"] != payloads["bmm_value_output_storage"]:
        raise ValueError("M2 value Plan/output storage differs")
    return expected


def _package_wire(package: dict, read, payloads: dict[str, bytes]):
    identity = package["verification"]["identity"]
    _same(
        [identity.get(key) for key in ("model_id", "revision", "target_sm", "compute_dtype")],
        ["zai-org/GLM-5.3", "187fb9fff6319062325ff825627ef6db084d9bc6", "sm_121", "bf16"],
        "Package identity",
    )
    rows = package.get("views")
    if not isinstance(rows, list):
        raise ValueError("M2 Package views are absent")
    selected, weights = [], []
    for role, view_id, shape, strides, size in _PACKAGE_OPERANDS:
        matches = [row for row in rows if isinstance(row, dict) and row.get("view_id") == view_id]
        if len(matches) != 1:
            raise ValueError("M2 Package operand count differs: " + view_id)
        view = matches[0]
        _same(
            [view.get(key) for key in ("dtype", "element_bytes", "shape", "element_strides", "length")],
            ["bf16", 2, shape, strides, size],
            "Package " + role + " operand",
        )
        value = read(view_id)
        if value != payloads[f"bmm_{role}_weight_logical"]:
            raise ValueError("M2 Package/captured weight differs: " + role)
        selected.append(dict(view))
        weights.append(value)
    parts = [payloads["bmm_q_input_storage"], payloads["bmm_value_input_storage"], *weights]
    _same([len(part) for part in parts], [65536, 131072, 12582912, 16777216], "native wire extents")
    return b"".join(parts), selected, {
        name: {"bytes": len(value), "sha256": capture.sha(value)}
        for name, value in zip(("q_input_storage", "value_input_storage", "w_uk_t", "w_uv"), parts)
    }


def check_result(raw: bytes, reference: dict[str, bytes]) -> dict:
    _same([len(raw), len(reference["q"]), len(reference["value"])],
          [196608, 131072, 65536], "result extents")
    pieces = {"q": raw[:131072], "value": raw[131072:]}
    comparisons, per_token = {}, {}
    for name, value in pieces.items():
        comparisons[name] = comparison._metrics(value, reference[name])
        size = len(value) // 2
        per_token[name] = [
            comparison._metrics(value[token * size:(token + 1) * size],
                                reference[name][token * size:(token + 1) * size])
            for token in range(2)
        ]
    rows = list(comparisons.values()) + [row for pair in per_token.values() for row in pair]
    return {
        "numerical_gate_passed": all(row["gate_passed"] for row in rows),
        "comparisons": comparisons,
        "per_token_comparisons": per_token,
        "gates": {"all_finite": True, "cosine_similarity_min": 0.9999,
                  "normalized_rmse_max": 0.01, "bitwise_equality_required": False,
                  "per_token_bitwise_and_max_abs_recorded": True},
        "result_sha256": capture.sha(raw),
        "raw_artifacts": {name: {"bytes": len(value), "sha256": capture.sha(value)}
                          for name, value in pieces.items()},
        "reference_sha256": {name: capture.sha(value) for name, value in reference.items()},
    }


def run(reference_a: Path, reference_b: Path, package_root: Path, probe: Path,
        output: Path, *, memcheck: bool = False) -> None:
    if output.exists() or output.is_symlink():
        raise ValueError("output already exists")
    staging = Path(tempfile.mkdtemp(prefix=".latent-bmm-m2-", dir=output.parent))
    try:
        sources = _source_hashes()
        _same({name: sources[name] for name in SOURCE_PINS}, SOURCE_PINS, "pinned sources")
        receipt, payloads = _load_references(reference_a, reference_b)
        reference = _expected_outputs(payloads)
        reference_hashes = {role: capture.sha(value) for role, value in payloads.items()}
        probe = Path(probe).absolute()
        probe_sha256 = _sha_file(probe)
        command = [str(probe), "--tokens", "2", "--capacity", "2"]
        sanitizer = None
        if memcheck:
            executable = shutil.which("compute-sanitizer")
            if executable is None:
                raise ValueError("Compute Sanitizer is unavailable")
            sanitizer = {"tool_sha256": comparison.operands._file_sha256(Path(executable)),
                         "padding_bytes": 128}
            command = [executable, "--tool", "memcheck", "--padding", "128",
                       "--leak-check", "full", "--error-exitcode", "99", "--log-file",
                       str(staging.resolve() / "memcheck.log"), *command]
        with comparison.operands._verified_package(package_root, MODEL_ROOT_SHA256) as (package, read):
            wire, selected, input_artifacts = _package_wire(package, read, payloads)
            try:
                child = subprocess.run(command, input=wire, capture_output=True,
                                       timeout=300, check=False)
            except subprocess.TimeoutExpired as error:
                (staging / "native.bin").write_bytes(error.stdout or b"")
                (staging / "stderr.log").write_bytes(error.stderr or b"")
                raise
            (staging / "native.bin").write_bytes(child.stdout)
            (staging / "stderr.log").write_bytes(child.stderr)
            if child.returncode:
                raise ValueError(f"M2 latent BMM probe failed with exit {child.returncode}")
            if memcheck:
                log = _read(staging / "memcheck.log", 16 * 1024**2)
                summaries = sorted(re.findall(rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log))
                if summaries != [(b"ERROR", b"0 errors"),
                                 (b"LEAK", b"0 bytes leaked in 0 allocations")]:
                    raise ValueError("M2 BMM memcheck did not report zero errors and zero leaks")
                sanitizer["log_sha256"] = capture.sha(log)
            result = check_result(child.stdout, reference)
            comparison._json(staging / "comparison.json", result)
            if not result["numerical_gate_passed"]:
                raise ValueError("M2 latent BMM numerical gate failed; raw/metrics retained")
        _same(_source_hashes(), sources, "unchanged verifier sources")
        _same(_sha_file(probe), probe_sha256, "unchanged probe binary")
        _, post_payloads = _load_references(reference_a, reference_b)
        _same({role: capture.sha(value) for role, value in post_payloads.items()},
              reference_hashes, "unchanged frozen raw evidence")
        result.update({
            "schema_version": 1, "status": "accepted", "references": dict(REFERENCE_SHA256),
            "package": package["verification"], "package_operands": selected,
            "input_artifacts": input_artifacts, "input_bytes": len(wire),
            "input_sha256": capture.sha(wire), "expected_outputs_uploaded": False,
            "observed_weight_storage_uploaded": False, "tokens": 2, "capacity": 2,
            "workspace_bytes": 33554432, "guard_bytes": 256, "instances": 2,
            "streams": 2, "rounds": 2, "plugin_launches": 8,
            "probe_sha256": probe_sha256, "source_sha256": sources,
            "reference_worker_profile": receipt["implementation"]["worker_reference_profile"],
            "vendor_parameter_log_gate": "external-review-required; not interpreted here",
            "device_memcheck": memcheck, "compute_sanitizer": sanitizer,
            "full_layer_qualified": False, "model_runtime_qualified": False,
            "unhooked_chain": False,
            "scope": "isolated M=2 actual Plugin with frozen original calls and Package operands",
            "stderr": {"bytes": len(child.stderr), "sha256": capture.sha(child.stderr)},
        })
        comparison._json(staging / "receipt.pending.json", result)
        comparison.aot.publish_staging_directory(staging, output)
        (output / "receipt.pending.json").replace(output / "receipt.json")
    except BaseException as error:
        if staging.is_dir():
            (staging / "receipt.json").unlink(missing_ok=True)
            comparison._json(staging / "failure.json", {"accepted": False, "reason": str(error)})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference-a", "reference-b", "package-root", "probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--memcheck", action="store_true")
    args = parser.parse_args()
    run(args.reference_a, args.reference_b, args.package_root, args.probe, args.output,
        memcheck=args.memcheck)


if __name__ == "__main__":
    main()
