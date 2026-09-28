"""Offline checker for the four-mode Driver/Resident Plugin Norm/RoPE probe.

This accepts one measured position-0 operator, not a ModelRuntime layer or an
arbitrary KV position. CUDA input allocation and raw capture are test setup.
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
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[2] / "deepgemm_aot/tools"))
import aot_freeze_support as aot

MEASUREMENT_SHA256 = "5005d338a990b98e9777ea5e3c65b38cad52c9e5eb612b5b41a7ff2b38bd204f"
INPUTS = (
    ("rope", 16384), ("q_gamma", 4096), ("kv_gamma", 1024),
    ("k_weight", 512), ("k_bias", 512), ("qkv_output", 5248),
    ("kw_output", 320), ("positions", 8), ("slot_mapping", 8),
)
OUTPUTS = (
    ("normalized_q_c", 4096), ("mla_cache_after", 83968),
    ("indexer_cache_after", 16896), ("topk_after", 8192),
)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def check_result(raw: bytes, expected: dict[str, bytes]) -> dict:
    if len(raw) != 4 * 113152:
        raise ValueError("Norm/RoPE result length differs")
    for role, size in (*OUTPUTS, ("topk_before", 8192)):
        if len(expected[role]) != size:
            raise ValueError("Norm/RoPE reference length differs")
    if any(bits & 0x7F80 == 0x7F80 for (bits,) in struct.iter_unpack("<H", expected["normalized_q_c"])):
        raise ValueError("Norm/RoPE normalized Q is nonfinite")
    modes, offset = {}, 0
    for mode in ("merged_four_cta", "separate_four_cta", "separate_three_cta", "resident_plugin_three_cta"):
        pieces = {}
        for role, size in OUTPUTS:
            reference = "topk_before" if mode.endswith("three_cta") and role == "topk_after" else role
            piece = raw[offset:offset + size]
            if piece != expected[reference]:
                raise ValueError(f"Norm/RoPE {mode}/{role} is not byte-exact")
            pieces[role] = {"bytes": size, "sha256": digest(piece)}
            offset += size
        modes[mode] = pieces
    return {
        "result_sha256": digest(raw), "modes": modes,
        "normalized_q_bf16_exact_elements_per_mode": 2048,
        "three_cta_topk_untouched": True,
    }


def regular(path: Path) -> bytes:
    if not path.is_file() or any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("regular non-symlink input required")
    return path.read_bytes()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("measurement", "probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--memcheck", action="store_true")
    args = parser.parse_args()
    root = args.measurement.absolute()
    measured_raw = regular(root / "measurement.json")
    if digest(measured_raw) != MEASUREMENT_SHA256:
        raise ValueError("Norm/RoPE accepted measurement root differs")
    measured = json.loads(measured_raw)
    expected = {}
    for role, size in (*INPUTS, *OUTPUTS, ("topk_before", 8192)):
        row = measured["artifacts"][role]
        if row["file"] != role + ".bin" or row["bytes"] != size:
            raise ValueError("Norm/RoPE artifact name or size differs")
        value = regular(root / row["file"])
        if len(value) != size or digest(value) != row["sha256"]:
            raise ValueError(f"Norm/RoPE measured {role} differs")
        expected[role] = value
    probe_sha = digest(regular(args.probe.absolute()))
    output = args.output.absolute()
    if output.exists() or any(part.is_symlink() for part in (output, *output.parents)):
        raise ValueError("output must be a fresh non-symlink path")
    staging = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    command = [str(args.probe.absolute())]
    memcheck = None
    if args.memcheck:
        executable = shutil.which("compute-sanitizer")
        if executable is None:
            raise ValueError("Compute Sanitizer is unavailable")
        memcheck = {"tool_sha256": digest(regular(Path(executable))), "padding_bytes": 128}
        command = [
            executable, "--tool", "memcheck", "--padding", "128", "--leak-check", "full",
            "--error-exitcode", "99", "--log-file", str(staging / "memcheck.log"), *command,
        ]
    run = subprocess.run(
        command, input=b"".join(expected[role] for role, _ in INPUTS),
        capture_output=True, timeout=300, check=False,
        env={**os.environ, "CUDA_DISABLE_PTX_JIT": "1", "CUDA_CACHE_DISABLE": "1"},
    )
    (staging / "stderr.log").write_bytes(run.stderr)
    if run.returncode:
        raise ValueError(f"Norm/RoPE native probe failed with exit {run.returncode}; see {staging}")
    if args.memcheck:
        log = (staging / "memcheck.log").read_bytes()
        if sorted(re.findall(rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)) != [
            (b"ERROR", b"0 errors"), (b"LEAK", b"0 bytes leaked in 0 allocations")
        ]:
            raise ValueError("Norm/RoPE device memcheck was not clean")
        memcheck["log_sha256"] = digest(log)
    result = check_result(run.stdout, expected)
    (staging / "result.bin").write_bytes(run.stdout)
    receipt = {
        "schema_version": 1, "kind": "glm-moe-dsa-norm-rope-native-probe",
        "scope": "position0 full-indexer M1, three raw Driver modes plus Resident Plugin",
        "measurement_sha256": MEASUREMENT_SHA256,
        "probe_binary_sha256": probe_sha,
        "probe_source_sha256": digest(regular(_HERE / "native_probe.cpp")),
        "verifier_sha256": digest(regular(Path(__file__).resolve())),
        "full_layer_execution": False, "model_runtime_execution": False,
        "resident_plugin_execution": True,
        "plugin_source_sha256": digest(regular(_HERE.parent / "src/plugin.cpp")),
        "device_memcheck": memcheck, **result,
    }
    (staging / "receipt.json").write_bytes(aot.canonical_json(receipt) + b"\n")
    aot.publish_staging_directory(staging, output)


if __name__ == "__main__":
    main()
