"""Isolated layer-0 native BLAS layout comparison, not Plugin/layer acceptance."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[2] / "src"))
sys.path.insert(0, str(_HERE.parents[1] / "backends/deepgemm_aot/tools"))
import aot_freeze_support as aot
import verify_resident_operand_oracle as operands

MEASUREMENT_SHA256 = "8c87880226e1a6d8e1d4d4a0ad56524c09b37cff5ee1ace97c63e8ec34bde064"
MODEL_ROOT_SHA256 = "1a28dd005b11bb32729ced6d8ecd520f3f5f9ced6a31798202fb33e44a3a3ee4"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _metrics(raw: bytes, reference: bytes) -> dict:
    def values(payload):
        return [struct.unpack("<f", struct.pack("<I", bits << 16))[0]
                for (bits,) in struct.iter_unpack("<H", payload)]

    left, right = values(raw), values(reference)
    finite = all(math.isfinite(value) for value in left + right)
    cosine = nrmse = maximum = None
    if finite:
        aa = sum(value * value for value in left)
        bb = sum(value * value for value in right)
        error = sum((a - b) ** 2 for a, b in zip(left, right))
        cosine = (max(-1.0, min(1.0, sum(a * b for a, b in zip(left, right))
                              / math.sqrt(aa * bb))) if aa and bb
                  else (1.0 if left == right else 0.0))
        nrmse = math.sqrt(error / bb) if bb else (0.0 if error == 0 else None)
        maximum = max(abs(a - b) for a, b in zip(left, right))
    return {
        "all_finite": finite,
        "bitwise_equal": raw == reference,
        "cosine_similarity": cosine,
        "normalized_rmse": nrmse,
        "max_abs": maximum,
        "gate_passed": finite and cosine >= 0.9999 and nrmse is not None and nrmse <= 0.01,
    }


def check_result(raw: bytes, reference: dict[str, bytes]) -> dict:
    if len(raw) != 196608 or len(reference["q"]) != 65536 or len(reference["value"]) != 32768:
        raise ValueError("latent BMM probe/reference result length differs")
    pieces = {
        "observed_q": raw[:65536],
        "observed_value": raw[65536:98304],
        "package_q": raw[98304:163840],
        "package_value": raw[163840:],
    }
    comparisons = {name: _metrics(payload, reference[name.split("_")[-1]])
                   for name, payload in pieces.items()}
    return {
        "numerical_gate_passed": all(row["gate_passed"] for row in comparisons.values()),
        "comparisons": comparisons,
        "layout_comparisons": {name: _metrics(pieces["package_" + name], pieces["observed_" + name])
                               for name in ("q", "value")},
        "gates": {"cosine_similarity_min": 0.9999, "normalized_rmse_max": 0.01,
                  "reference": "each mode against the official measured BMM output",
                  "bitwise_equality_required": False},
        "result_sha256": digest(raw),
        "raw_artifacts": {name: {"bytes": len(payload), "sha256": digest(payload)}
                          for name, payload in pieces.items()},
    }


def _read_regular(path: Path, size: int | None = None) -> bytes:
    # Static admission only, not protection against malicious concurrent renames.
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"not a regular non-symlink file: {path.name}")
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"file length differs: {path.name}")
    raw = path.read_bytes()
    if size is not None and len(raw) != size:
        raise ValueError(f"file changed length: {path.name}")
    return raw


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def _same(actual, expected, label):
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"latent BMM {label} differs")


def _measurement(raw):
    measured = json.loads(raw)
    for key, expected in {"measurement_completed": True, "worker_execution_completed": True,
                          "full_layer_qualified": False, "parity_verified": False,
                          "full_model": False, "layer_id": 0, "token_id": 42,
                          "position": 0, "max_positions": 128, "block_size": 64}.items():
        _same(measured.get(key), expected, key)
    _same([measured["target"]["model_id"], measured["target"]["revision"]],
          ["zai-org/GLM-5.3", "187fb9fff6319062325ff825627ef6db084d9bc6"], "Target")
    _same([row["operation"] for row in measured["calls"]],
          ["q_latent_bmm", "value_latent_bmm"], "ordered calls")
    layouts = (
        (([64, 1, 192], [256, 16384, 1], 0, 32768),
         ([64, 192, 512], [448, 1, 28672], 0, 29360128)),
        (([64, 1, 512], [512, 32768, 1], 0, 65536),
         ([64, 512, 256], [448, 28672, 1], 192, 29360128)),
    )
    for call, layout in zip(measured["calls"], layouts):
        for name, (shape, strides, offset, size) in zip(("a", "b"), layout):
            tensor = call["arguments"][name]
            _same([tensor[key] for key in ("dtype", "device", "element_bytes", "shape",
                                          "element_strides", "storage_offset", "storage_bytes")],
                  ["torch.bfloat16", "cuda:0", 2, shape, strides, offset, size], "observed storage")
        config = call["blas_configuration"]
        for key, expected in {"allow_bf16_reduced_precision_reduction": True, "allow_tf32": False,
                              "float32_matmul_precision": "highest", "configured_cublas_workspace_bytes": 33554432,
                              "preferred_library": "_BlasBackend.Cublas"}.items():
            _same(config[key], expected, key)
        for name, value in config["environment"].items():
            if value is not None or os.environ.get(name) is not None:
                raise ValueError(f"latent BMM BLAS environment differs: {name}")
    _same(aot.file_sha256(Path(operands.__file__)),
          measured["helper_source_sha256"]["verify_resident_operand_oracle.py"], "Package reader source")
    return measured


def _artifact(measured, role, size):
    artifact = measured["raw_artifacts"][role]
    _same([artifact["file"], artifact["bytes"]], [role + ".bin", size], "raw artifact path/size")
    if type(artifact["sha256"]) is not str or re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"]) is None:
        raise ValueError("invalid latent BMM raw artifact hash")
    return artifact


def _inputs(measurement, measured, package, read):
    identity = package["verification"]["identity"]
    _same([identity[key] for key in ("model_id", "revision", "target_sm", "compute_dtype")],
          [measured["target"]["model_id"], measured["target"]["revision"], "sm_121", "bf16"], "Package Target")
    payloads = {}
    for role, size in (("q_latent_bmm.a.storage", 32768), ("value_latent_bmm.a.storage", 65536),
                       ("q_latent_bmm.b.storage", 29360128), ("q_latent_bmm.output.logical", 65536),
                       ("value_latent_bmm.output.logical", 32768)):
        artifact = _artifact(measured, role, size)
        payload = _read_regular(measurement / artifact["file"], size)
        _same(digest(payload), artifact["sha256"], "raw artifact hash")
        payloads[role] = payload
    _same(_artifact(measured, "value_latent_bmm.b.storage", 29360128)["sha256"],
          digest(payloads["q_latent_bmm.b.storage"]), "shared original W storage")
    views = {view["view_id"]: view for view in package["views"]}
    selected = []
    for name, operation, shape, strides, size in (
        ("w_uk_t", "q", [64, 192, 512], [98304, 512, 1], 12582912),
        ("w_uv", "value", [64, 512, 256], [131072, 256, 1], 16777216),
    ):
        view = views["resident.layer.0." + name]
        _same([view[key] for key in ("dtype", "element_bytes", "shape", "element_strides", "length")],
              ["bf16", 2, shape, strides, size], "contiguous Package operand")
        payload = read(view["view_id"])
        # Read the actual retained Package range. Never substitute the observed
        # logical artifact merely because its independently measured hash matches.
        _same([len(payload), digest(payload)],
              [size, _artifact(measured, operation + "_latent_bmm.b.logical", size)["sha256"]],
              "Package operand versus native finalizer logical bytes")
        payloads[name] = payload
        selected.append(dict(view))
    ordered = [payloads[name] for name in ("q_latent_bmm.a.storage", "value_latent_bmm.a.storage",
                                          "q_latent_bmm.b.storage", "w_uk_t", "w_uv")]
    inputs = b"".join(ordered)
    reference = {name: payloads[name + "_latent_bmm.output.logical"] for name in ("q", "value")}
    return inputs, reference, selected, {name: {"bytes": len(value), "sha256": digest(value)}
                                        for name, value in payloads.items()}


def run(measurement: Path, package_root: Path, probe: Path, output: Path, *,
        expected_measurement_sha256: str = MEASUREMENT_SHA256,
        expected_model_root_sha256: str = MODEL_ROOT_SHA256,
        memcheck: bool = False) -> None:
    if output.exists() or output.is_symlink():
        raise ValueError("output already exists")
    staging = Path(tempfile.mkdtemp(prefix=".latent-bmm-native-", dir=output.parent))
    try:
        if measurement.is_symlink():
            raise ValueError("measurement directory symlink is forbidden")
        raw = _read_regular(measurement / "measurement.json")
        if (type(expected_measurement_sha256) is not str
                or re.fullmatch(r"[0-9a-f]{64}", expected_measurement_sha256) is None
                or digest(raw) != expected_measurement_sha256):
            raise ValueError("latent BMM measurement root differs")
        measured = _measurement(raw)
        source = _HERE / "latent_bmm_native_probe.cpp"
        source_sha = digest(_read_regular(source))
        probe_sha = digest(_read_regular(probe))
        command = [str(probe.resolve(strict=True))]
        sanitizer = None
        if memcheck:
            executable = shutil.which("compute-sanitizer")
            if executable is None:
                raise ValueError("Compute Sanitizer is unavailable")
            sanitizer = {"tool_sha256": aot.file_sha256(Path(executable)), "padding_bytes": 128}
            command = [executable, "--tool", "memcheck", "--padding", "128", "--leak-check", "full",
                       "--error-exitcode", "99", "--log-file", str(staging.resolve() / "memcheck.log"), *command]
        with operands._verified_package(package_root, expected_model_root_sha256) as (package, read):
            inputs, reference, selected, artifacts = _inputs(measurement, measured, package, read)
            try:
                child = subprocess.run(command, input=inputs, capture_output=True, timeout=300, check=False)
            except subprocess.TimeoutExpired as error:
                (staging / "native.bin").write_bytes(error.stdout or b"")
                (staging / "stderr.log").write_bytes(error.stderr or b"")
                raise
            (staging / "native.bin").write_bytes(child.stdout)
            (staging / "stderr.log").write_bytes(child.stderr)
            if child.returncode:
                raise ValueError(f"native BMM failed with exit {child.returncode}")
            records = [json.loads(line) for line in child.stderr.splitlines()
                       if line.startswith(b'{"protocol":')]
            if len(records) != 1:
                raise ValueError("native BMM identity record is missing or duplicated")
            native = records[0]
            _same({key: native.get(key) for key in ("protocol", "source_sha256", "compute_capability", "sm_count")},
                  {"protocol": "latent-bmm-native-v1", "source_sha256": source_sha,
                   "compute_capability": [12, 1], "sm_count": 48}, "native identity")
            if any(type(native.get(key)) is not int or native[key] <= 0
                   for key in ("cublas_version", "driver_version")):
                raise ValueError("native BLAS/Driver version is invalid")
            if memcheck:
                log = _read_regular(staging / "memcheck.log")
                if sorted(re.findall(rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)) != [
                    (b"ERROR", b"0 errors"), (b"LEAK", b"0 bytes leaked in 0 allocations")
                ]:
                    raise ValueError("BMM memcheck did not report zero errors and zero leaks")
                sanitizer["log_sha256"] = digest(log)
            result = check_result(child.stdout, reference)
            _json(staging / "comparison.json", result)
            if not result["numerical_gate_passed"]:
                raise ValueError("native BMM numerical gate failed; raw/metrics retained")
            _same(digest(_read_regular(probe)), probe_sha, "unchanged native binary")
            _same(digest(_read_regular(source)), source_sha, "unchanged native source")
            _same(digest(_read_regular(measurement / "measurement.json")), expected_measurement_sha256, "unchanged measurement")
        # The retained FD's final full-pack hash/metadata check has now succeeded.
        _same(aot.file_sha256(Path(operands.__file__)),
              measured["helper_source_sha256"]["verify_resident_operand_oracle.py"], "unchanged Package reader source")
        result.update({
            "schema_version": 1, "measurement_sha256": expected_measurement_sha256,
            "package": package["verification"], "package_operands": selected,
            "input_artifacts": artifacts, "input_bytes": len(inputs), "input_sha256": digest(inputs),
            "probe_sha256": probe_sha, "native_source_sha256": source_sha,
            "verifier_sha256": aot.file_sha256(Path(__file__)),
            "package_reader_sha256": aot.file_sha256(Path(operands.__file__)),
            "native": native, "worker_reference_profile": measured["worker_reference_profile"],
            "workspace_bytes": 33554432, "guard_bytes": 256, "readonly_allocations_exact_size": True,
            "readonly_full_readback": True, "repetitions_per_mode": 2, "blas_calls": 8,
            "device_memcheck": memcheck, "compute_sanitizer": sanitizer,
            "full_layer_qualified": False, "plugin_qualified": False,
            "unhooked_chain": False, "launch_allocation_trace": False,
            "vendor_workspace_intermediate_oracle": False,
            "scope": "isolated measured layer0 BMMs, observed storage versus actual Package views; not ModelRuntime",
        })
        # Only receipt.json denotes acceptance. Even a failed directory publish
        # cannot expose that marker: install it as the last fallible operation.
        _json(staging / "receipt.pending.json", result)
        aot.publish_staging_directory(staging, output)
        (output / "receipt.pending.json").replace(output / "receipt.json")
    except BaseException as error:
        if staging.is_dir():
            (staging / "receipt.json").unlink(missing_ok=True)
            _json(staging / "failure.json", {"accepted": False, "reason": str(error)})
        raise


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("measurement", "package-root", "probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-measurement-sha256", default=MEASUREMENT_SHA256)
    parser.add_argument("--expected-model-root-sha256", default=MODEL_ROOT_SHA256)
    parser.add_argument("--memcheck", action="store_true")
    args = parser.parse_args()
    run(args.measurement, args.package_root, args.probe, args.output,
        expected_measurement_sha256=args.expected_measurement_sha256,
        expected_model_root_sha256=args.expected_model_root_sha256, memcheck=args.memcheck)


if __name__ == "__main__":
    main()
