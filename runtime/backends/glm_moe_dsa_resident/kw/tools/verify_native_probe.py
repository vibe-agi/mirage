"""Check the isolated native KW Plugin against the accepted Package measurement."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import subprocess
from pathlib import Path

MEASUREMENT_SHA256 = "644693b74f35755cc8225a680120e60e86f09a36da3971c72e416b1e257ca692"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def clean_memcheck(log: bytes) -> bool:
    return sorted(re.findall(rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)) == [
        (b"ERROR", b"0 errors"), (b"LEAK", b"0 bytes leaked in 0 allocations")
    ]


def check_result(raw: bytes, expected: bytes) -> dict:
    if len(expected) not in (320, 640) or len(raw) != 2 * len(expected):
        raise ValueError("KW probe/reference result length differs")
    tokens = len(expected) // 320
    index_k = raw[len(expected):len(expected) + tokens * 256]
    index_weights = raw[len(expected) + tokens * 256:]
    expected_k = b"".join(expected[row * 320:row * 320 + 256]
                          for row in range(tokens))
    expected_weights = b"".join(expected[row * 320 + 256:(row + 1) * 320]
                                for row in range(tokens))
    if raw[:len(expected)] != expected or index_k != expected_k or \
            index_weights != expected_weights:
        raise ValueError("KW combined or split output is not byte-exact")
    if any(bits & 0x7F80 == 0x7F80 for (bits,) in struct.iter_unpack("<H", expected)):
        raise ValueError("KW BF16 output is nonfinite")
    pieces = {"kw_output": raw[:len(expected)], "index_k": index_k,
              "index_weights": index_weights}
    return {
        "result_sha256": digest(raw),
        "raw_artifacts": {
            name: {"bytes": len(value), "sha256": digest(value)}
            for name, value in pieces.items()
        },
        "combined_bf16_exact_elements": tokens * 160,
        "split_output_exact_elements": [tokens * 128, tokens * 32],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("measurement", "probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--memcheck", action="store_true")
    args = parser.parse_args()
    receipt_path = args.measurement / "measurement.json"
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise ValueError("KW measurement is not a regular file")
    measured_raw = receipt_path.read_bytes()
    if digest(measured_raw) != MEASUREMENT_SHA256:
        raise ValueError("KW accepted measurement root differs")
    measured = json.loads(measured_raw)
    expected = {}
    for role, size in (
        ("norm_output", 12288), ("weight", 1966080),
        ("kw_output", 320), ("index_k", 256), ("index_weights", 64),
    ):
        artifact = measured["raw_artifacts"][role]
        if artifact["file"] != role + ".bin" or artifact["bytes"] != size:
            raise ValueError("unexpected KW artifact path or size")
        path = args.measurement / artifact["file"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("KW raw input is not a regular file")
        raw = path.read_bytes()
        if len(raw) != size or digest(raw) != artifact["sha256"]:
            raise ValueError(f"KW measured {role} differs")
        expected[role] = raw
    if expected["index_k"] + expected["index_weights"] != expected["kw_output"]:
        raise ValueError("KW reference split rows differ")
    probe_sha = digest(args.probe.read_bytes())
    args.output.mkdir(parents=False, exist_ok=False)
    command = [str(args.probe.resolve(strict=True))]
    memcheck = None
    if args.memcheck:
        executable = shutil.which("compute-sanitizer")
        if executable is None:
            raise ValueError("Compute Sanitizer is unavailable")
        memcheck = {"tool_sha256": digest(Path(executable).read_bytes()), "padding_bytes": 128}
        command = [
            executable, "--tool", "memcheck", "--padding", "128",
            "--leak-check", "full", "--error-exitcode", "99",
            "--log-file", str(args.output.resolve() / "memcheck.log"), *command,
        ]
    run = subprocess.run(
        command, input=expected["norm_output"] + expected["weight"],
        capture_output=True, timeout=300, check=False,
    )
    (args.output / "stderr.log").write_bytes(run.stderr)
    if run.returncode:
        raise ValueError(f"KW native probe failed with exit {run.returncode}")
    if args.memcheck:
        log = (args.output / "memcheck.log").read_bytes()
        if not clean_memcheck(log):
            raise ValueError("KW memcheck did not report zero errors and zero leaks")
        memcheck["log_sha256"] = digest(log)
    if digest(args.probe.read_bytes()) != probe_sha:
        raise ValueError("KW probe binary changed during acceptance")
    result = check_result(run.stdout, expected["kw_output"])
    (args.output / "native.bin").write_bytes(run.stdout)
    result.update({
        "schema_version": 1,
        "measurement_sha256": MEASUREMENT_SHA256,
        "probe_sha256": probe_sha,
        "verifier_sha256": digest(Path(__file__).read_bytes()),
        "workspace_bytes": 33554944,
        "workspace_alignment": 256,
        "interleaved_launches": 100,
        "instances": 2,
        "concurrent_streams": 2,
        "readonly_and_guard_checks": True,
        "scope": "isolated measured KW, not ModelRuntime or a complete layer",
        "device_memcheck": args.memcheck,
        "compute_sanitizer": memcheck,
        "launch_allocation_trace": False,
        "vendor_workspace_intermediate_oracle": False,
    })
    temporary = args.output / ".receipt.json.tmp"
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    # Last fallible step: no stdout write can turn a published pass into failure.
    temporary.replace(args.output / "receipt.json")


if __name__ == "__main__":
    main()
