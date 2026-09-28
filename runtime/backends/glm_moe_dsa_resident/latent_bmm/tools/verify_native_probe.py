"""Verify only the two real BMM Plugin outputs against the bound measurement."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[3] / "experiments/glm_moe_dsa"))
import verify_latent_bmm_native as comparison

_COMPARISON_SHA256 = "5bc739f5a050164eaba316ca6436c865194206c63b78fef11a2d5ea33af47cfc"
_PACKAGE_READER_SHA256 = "a7813b2f694539b9c32817ae3be11bef5baf90f689595aab60ec8872e60bac49"


def _measurement(raw: bytes, expected_sha256: str):
    comparison._same(comparison.digest(raw), expected_sha256, "measurement root")
    comparison._same(comparison.aot.file_sha256(Path(comparison.operands.__file__)),
                     _PACKAGE_READER_SHA256, "current Package reader source")
    # The complete pinned historical document authenticates its old source and
    # layout. Do not rewrite it to pretend today's safer reader produced it.
    measured = (json.loads(raw) if expected_sha256 == comparison.MEASUREMENT_SHA256
                else comparison._measurement(raw))
    for call in measured["calls"]:
        for name, value in call["blas_configuration"]["environment"].items():
            if value is not None or os.environ.get(name) is not None:
                raise ValueError("latent BMM BLAS environment differs: " + name)
    return measured


def check_result(raw: bytes, reference: dict[str, bytes], *, capacity: int = 1) -> dict:
    wire_sha = comparison.digest(raw)
    if capacity not in (1, 2) or len(raw) != 98304 * capacity:
        raise ValueError("Plugin BMM probe/capacity length differs")
    if capacity == 2:
        if raw[65536:131072] != b"\xa5" * 65536 or raw[163840:] != b"\xa5" * 32768:
            raise ValueError("Plugin BMM inactive capacity rows changed")
        raw = raw[:65536] + raw[131072:163840]
    if len(raw) != 98304 or len(reference["q"]) != 65536 or len(reference["value"]) != 32768:
        raise ValueError("Plugin BMM probe/reference length differs")
    pieces = {"q": raw[:65536], "value": raw[65536:]}
    metrics = {name: comparison._metrics(value, reference[name]) for name, value in pieces.items()}
    result = {
        "numerical_gate_passed": all(row["gate_passed"] for row in metrics.values()),
        "comparisons": metrics,
        "gates": {"cosine_similarity_min": 0.9999, "normalized_rmse_max": 0.01,
                  "bitwise_equality_required": False},
        "result_sha256": comparison.digest(raw),
        "raw_artifacts": {name: {"bytes": len(value), "sha256": comparison.digest(value)}
                          for name, value in pieces.items()},
    }
    if capacity == 2:
        result.update(capacity=2, tokens=1, inactive_output_rows_unchanged=True,
                      full_capacity_result_sha256=wire_sha)
    return result


def _sources():
    return {name: comparison.digest(comparison._read_regular(_HERE.parent / name)) for name in (
        "src/plugin.cpp", "include/mirage/backends/glm_moe_dsa_resident/latent_bmm_plugin.hpp",
        "tools/native_probe.cpp", "tools/verify_native_probe.py")}


def run(measurement: Path, package_root: Path, probe: Path, output: Path, *,
        expected_measurement_sha256: str = comparison.MEASUREMENT_SHA256,
        expected_model_root_sha256: str = comparison.MODEL_ROOT_SHA256, memcheck: bool = False,
        capacity: int = 1) -> None:
    if capacity not in (1, 2):
        raise ValueError("Plugin BMM capacity must be 1 or 2")
    if output.exists() or output.is_symlink():
        raise ValueError("output already exists")
    staging = Path(tempfile.mkdtemp(prefix=".latent-bmm-plugin-", dir=output.parent))
    try:
        comparison._same(comparison.aot.file_sha256(Path(comparison.__file__)), _COMPARISON_SHA256, "comparison helper source")
        if measurement.is_symlink():
            raise ValueError("measurement directory symlink is forbidden")
        raw = comparison._read_regular(measurement / "measurement.json")
        measured = _measurement(raw, expected_measurement_sha256)
        source_hashes = _sources()
        probe_sha = comparison.digest(comparison._read_regular(probe))
        command = [str(probe.resolve(strict=True))]
        if capacity == 2:
            command += ["--tokens", "1", "--capacity", "2"]
        sanitizer = None
        if memcheck:
            executable = shutil.which("compute-sanitizer")
            if executable is None:
                raise ValueError("Compute Sanitizer is unavailable")
            sanitizer = {"tool_sha256": comparison.aot.file_sha256(Path(executable)), "padding_bytes": 128}
            command = [executable, "--tool", "memcheck", "--padding", "128", "--leak-check", "full",
                       "--error-exitcode", "99", "--log-file", str(staging.resolve() / "memcheck.log"), *command]
        with comparison.operands._verified_package(package_root, expected_model_root_sha256) as (package, read):
            bound, reference, selected, artifacts = comparison._inputs(measurement, measured, package, read)
            # The shared admission checks original W backing as well. Remove
            # only that protocol field: actual Package UK/UV remain unchanged.
            comparison._same(len(bound), 58818560, "bound input protocol length")
            native_input = bound[:98304] + bound[29458432:]
            del bound
            if capacity == 2:
                # Real M1 inputs and weights are unchanged. Only inactive input
                # rows are padded; the probe must leave inactive outputs alone.
                native_input = (native_input[:32768] + bytes(32768)
                                + native_input[32768:98304] + bytes(65536)
                                + native_input[98304:])
            try:
                child = subprocess.run(command, input=native_input, capture_output=True, timeout=300, check=False)
            except subprocess.TimeoutExpired as error:
                (staging / "native.bin").write_bytes(error.stdout or b"")
                (staging / "stderr.log").write_bytes(error.stderr or b"")
                raise
            (staging / "native.bin").write_bytes(child.stdout)
            (staging / "stderr.log").write_bytes(child.stderr)
            if child.returncode:
                raise ValueError(f"BMM Plugin probe failed with exit {child.returncode}")
            if memcheck:
                log = comparison._read_regular(staging / "memcheck.log")
                if sorted(re.findall(rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)) != [
                    (b"ERROR", b"0 errors"), (b"LEAK", b"0 bytes leaked in 0 allocations")
                ]:
                    raise ValueError("BMM Plugin memcheck did not report zero errors and zero leaks")
                sanitizer["log_sha256"] = comparison.digest(log)
            result = check_result(child.stdout, reference, capacity=capacity)
            comparison._json(staging / "comparison.json", result)
            if not result["numerical_gate_passed"]:
                raise ValueError("BMM Plugin numerical gate failed; raw/metrics retained")
        # Retained FD/pack and all metadata have passed the final post-run check.
        comparison._same(_sources(), source_hashes, "unchanged Plugin/probe sources")
        comparison._same(comparison.digest(comparison._read_regular(probe)), probe_sha, "unchanged binary")
        comparison._same(comparison.digest(comparison._read_regular(measurement / "measurement.json")),
                         expected_measurement_sha256, "unchanged measurement")
        comparison._same(comparison.aot.file_sha256(Path(comparison.__file__)), _COMPARISON_SHA256, "unchanged comparison helper")
        comparison._same(comparison.aot.file_sha256(Path(comparison.operands.__file__)),
                         _PACKAGE_READER_SHA256, "unchanged Package reader")
        result.update({
            "schema_version": 1, "measurement_sha256": expected_measurement_sha256,
            "package": package["verification"], "package_operands": selected,
            "input_artifacts": artifacts, "input_bytes": len(native_input), "input_sha256": comparison.digest(native_input),
            "observed_weight_storage_uploaded": False, "expected_outputs_uploaded": False,
            "probe_sha256": probe_sha, "source_sha256": source_hashes, "comparison_helper_sha256": _COMPARISON_SHA256,
            "package_reader_sha256": _PACKAGE_READER_SHA256,
            "historical_measurement_reader_sha256": measured["helper_source_sha256"]["verify_resident_operand_oracle.py"],
            "reference_worker_profile": measured["worker_reference_profile"],
            "workspace_bytes": 33554432, "guard_bytes": 256, "readonly_allocations_exact_size": True,
            "readonly_full_readback": True, "instances": 2, "streams": 2, "rounds": 2, "plugin_launches": 8,
            "full_layer_qualified": False, "model_runtime_qualified": False, "unhooked_chain": False,
            "launch_allocation_trace": False, "vendor_workspace_intermediate_oracle": False,
            "device_memcheck": memcheck, "compute_sanitizer": sanitizer,
            "scope": "isolated two-ID Resident Plugin with actual Package operands; no observed-layout replay or complete layer",
        })
        comparison._json(staging / "receipt.pending.json", result)
        comparison.aot.publish_staging_directory(staging, output)
        (output / "receipt.pending.json").replace(output / "receipt.json")
    except BaseException as error:
        if staging.is_dir():
            comparison._json(staging / "failure.json", {"accepted": False, "reason": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("measurement", "package-root", "probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-measurement-sha256", default=comparison.MEASUREMENT_SHA256)
    parser.add_argument("--expected-model-root-sha256", default=comparison.MODEL_ROOT_SHA256)
    parser.add_argument("--memcheck", action="store_true")
    parser.add_argument("--capacity", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    run(args.measurement, args.package_root, args.probe, args.output,
        expected_measurement_sha256=args.expected_measurement_sha256,
        expected_model_root_sha256=args.expected_model_root_sha256, memcheck=args.memcheck,
        capacity=args.capacity)


if __name__ == "__main__":
    main()
