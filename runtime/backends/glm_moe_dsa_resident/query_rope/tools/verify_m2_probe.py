"""Offline three-case Query/RoPE Plugin gate; not Package or ModelRuntime acceptance."""
from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path[:0] = [str(HERE.parents[3] / "experiments/glm_moe_dsa"),
                str(HERE.parents[2] / "deepgemm_aot/tools")]
from full_generation_reference import capture
import aot_freeze_support as aot

REFERENCE_SHA256 = {
    "a": "0bda1454d58f4419664ca7432014b7a64fc81545083c7e285b24697ac072c15d",
    "b": "83a9e55ff6fff8f40dd3094e122323c58a4a57a74fb41501a98f21cc6f3245e9",
    "m1": "87efa281d0673adae554b6c50851ea2cf5aaa70c682383278cb2abe7dda647a1",
}
ROPE_SHA256 = "6c4a9a8b8d6fe8674cf85ff94ee0ad94d05703b69df0de07853f939f8ef79ea2"
SANITIZER_SHA256 = "7a7fcdefb67042731daf021478176f4919e1843d0b10cb697af28a7d8a3d108b"
SOURCE_PINS = {
    "runtime/backends/glm_moe_dsa_resident/query_rope/src/plugin.cpp":
        "59b36496551f824d767ea822a70b90601b2c3b5f6398802143b8c8fdfbef1506",
    "runtime/backends/glm_moe_dsa_resident/query_rope/tools/plugin_probe.cpp":
        "25caa5b91d4b41ea145cdf24d2c19b478b5820312603be429b0452358dc50089",
    "runtime/backends/glm_moe_dsa_resident/query_rope/CMakeLists.txt":
        "86310eb4126fd503856e30591d4b7edcd054e5e8e807295b04eb8b36d1a23930",
    "runtime/backends/glm_moe_dsa_resident/query_rope/include/mirage/backends/glm_moe_dsa_resident/query_rope_plugin.hpp":
        "b6e606a855d5ad59f63b3f9571a21949c0b8393ef18d09ba55f4ee94fc4e8292",
    "runtime/experiments/glm_moe_dsa/full_generation_reference/capture.py":
        "996652f989c7281dd77f7c74081808cea7cc537a0d552ab36c85962208dd5465",
    "runtime/backends/deepgemm_aot/tools/aot_freeze_support.py":
        "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380",
    "src/mirage/io_reader.py":
        "aed58d6107ef2cc52c7bf9cdab41567f36b472268ee543f3b5bcd8c8d5461749",
}
CASES = {"c1-t1": (1, 1, 128), "c2-t2": (2, 2, 2112), "c2-t1": (2, 1, 2112)}
OUTPUTS = {"query": 73728, "index_q_fp8": 4096, "adjusted_weights": 128}
MODES = ("instance0_guarded", "instance1_guarded", "instance0_exact", "instance1_exact")
M2_ROLES = {"q": "query_q_pe_storage", "ql": "query_q_latent_logical",
            "index": "query_index_q_logical", "weights": "query_index_weights_storage",
            "positions": "query_positions_logical", "query": "query_mla_query_logical",
            "index_q_fp8": "query_index_q_fp8_logical",
            "adjusted_weights": "query_adjusted_weights_logical"}
M1_ROLES = {"q": "q_pe.storage", "ql": "ql_nope.logical", "index": "index_q.logical",
            "weights": "index_weights.storage", "positions": "positions.logical",
            **{role: role + ".logical" for role in OUTPUTS}}
INPUTS = {"q": 32768, "ql": 65536, "index": 8192, "weights": 320, "positions": 8}
require = capture.require


def checked_file(path, expected, maximum=128 * 1024**2):
    require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected), "invalid SHA pin")
    raw = capture.read_regular(path, maximum)
    require(capture.sha(raw) == expected, "file SHA differs: " + str(path))
    return raw


def source_hashes():
    result = {name: capture.sha(checked_file(REPO / name, digest, 4 * 1024**2))
              for name, digest in SOURCE_PINS.items()}
    result[str(Path(__file__).relative_to(REPO))] = capture.sha(capture.read_regular(__file__, 4 * 1024**2))
    return result


def load_m2_pair(reference_a, reference_b):
    roots = (Path(reference_a), Path(reference_b))
    receipts = [capture.json_object(checked_file(root / "receipt.json", REFERENCE_SHA256[key], 1024**2))
                for root, key in zip(roots, ("a", "b"))]
    require(receipts[0]["artifacts"].keys() == receipts[1]["artifacts"].keys(), "M2 A/B roles differ")
    kept, rope = {}, None
    for role, record in receipts[0]["artifacts"].items():
        left = capture.load_raw(roots[0], record)
        right = capture.load_raw(roots[1], receipts[1]["artifacts"][role])
        require(left == right, "M2 A/B raw differs: " + role)
        if role in M2_ROLES.values():
            kept[role] = left
        if "_rope_table_" in role and role.endswith("_part0"):
            require(capture.sha(left[:270336]) == ROPE_SHA256, "M2 RoPE prefix differs")
            rope = left[:270336]
    require(rope is not None, "M2 RoPE prefix missing")
    return {key: kept[role] for key, role in M2_ROLES.items()}, rope


def load_references(reference_a, reference_b, m1_reference):
    m2, rope = load_m2_pair(reference_a, reference_b)
    old = capture.json_object(checked_file(Path(m1_reference) / "measurement.json",
                                          REFERENCE_SHA256["m1"], 1024**2))
    old_kept = {}
    for role, record in old["artifacts"].items():
        name = record["file"]
        require(isinstance(name, str) and Path(name).name == name and name not in (".", ".."),
                "invalid M1 artifact path")
        raw = checked_file(Path(m1_reference) / name, record["sha256"], record["bytes"])
        require(len(raw) == record["bytes"], "M1 raw extent differs")
        if role in M1_ROLES.values():
            old_kept[role] = raw
        if role.startswith(("q_rope_table.", "index_rope_table.")):
            require(raw[:270336] == rope, "M1/M2 true RoPE prefixes differ")
    data = {"m2": m2,
            "m1": {key: old_kept[role] for key, role in M1_ROLES.items()}, "rope": rope}
    require(data["m1"]["positions"] == bytes(8), "M1 is not the frozen position0 call")
    require(data["m2"]["positions"] == struct.pack("<qq", 2048, 2049), "M2 positions differ")
    return data


def build_case(data, mode):
    capacity, tokens, rows = CASES[mode]
    actual = data["m2" if tokens == 2 else "m1"]
    pieces = [data["rope"][:rows * 128]]
    require(len(pieces[0]) == rows * 128, "RoPE wire extent differs")
    for role, size in INPUTS.items():
        require(len(actual[role]) == tokens * size, "input extent differs: " + role)
        pieces.append(actual[role] + bytes((capacity - tokens) * size))
    wire = b"".join(pieces)
    require(len(wire) == (123208 if capacity == 1 else 483984), "native wire extent differs")
    return wire, {role: actual[role] for role in OUTPUTS}


def finite(role, raw):
    if role == "query":
        return all(bits & 0x7F80 != 0x7F80 for (bits,) in struct.iter_unpack("<H", raw))
    if role == "index_q_fp8":
        return all(bits & 0x7F != 0x7F for bits in raw)
    return all(math.isfinite(value) for (value,) in struct.iter_unpack("<f", raw))


def check_result(raw, expected, mode):
    capacity, tokens, _ = CASES[mode]
    require(len(raw) == 4 * capacity * 77952, "native stdout extent differs")
    result, offset = {}, 0
    for label in MODES:
        result[label] = {}
        for role, size in OUTPUTS.items():
            require(len(expected[role]) == tokens * size and finite(role, expected[role]),
                    "Oracle extent/nonfinite: " + role)
            piece = raw[offset:offset + capacity * size]
            active, inactive = piece[:tokens * size], piece[tokens * size:]
            require(finite(role, active) and active == expected[role], "not finite/byte-exact: " + label + "/" + role)
            require(inactive == b"\xa5" * ((capacity - tokens) * size), "inactive tail changed: " + label + "/" + role)
            result[label][role] = {"bytes": len(piece), "sha256": capture.sha(piece),
                                  "bitwise_equal": True, "inactive_tail_unchanged": True}
            offset += len(piece)
    return {"numerical_gate_passed": True, "modes": result}


def run(args):
    output = args.output.absolute()
    require(not output.exists() and not output.is_symlink(), "output already exists")
    staging = Path(tempfile.mkdtemp(prefix=".query-rope-three-case-", dir=output.parent))
    receipt = {"schema_version": 1, "status": "failed", "mode": args.mode,
               "returncode": None, "timed_out": False, "numerical_gate_passed": False,
               "references": dict(REFERENCE_SHA256), "expected_outputs_uploaded": False,
               "package_qualified": False, "model_runtime_qualified": False, "full_layer_qualified": False,
               "scope": "isolated full-indexer Query/RoPE Plugin; no Package mutation or Runtime claim"}
    try:
        sources = source_hashes()
        data = load_references(args.reference_a, args.reference_b, args.m1_reference)
        wire, expected = build_case(data, args.mode)
        probe = args.native_probe.absolute()
        checked_file(probe, args.native_sha256)
        capacity, tokens, rows = CASES[args.mode]
        command = [str(probe), "--capacity", str(capacity), "--tokens", str(tokens), "--rope-rows", str(rows)]
        sanitizer = None
        if args.memcheck:
            executable = str(args.compute_sanitizer) if args.compute_sanitizer else shutil.which("compute-sanitizer")
            require(executable is not None, "Compute Sanitizer unavailable")
            tool = Path(executable).resolve(strict=True)
            checked_file(tool, SANITIZER_SHA256)
            sanitizer = {"path": str(tool), "sha256": SANITIZER_SHA256, "padding_bytes": 128}
            command = [str(tool), "--tool", "memcheck", "--padding", "128", "--leak-check", "full",
                       "--error-exitcode", "99", "--log-file", str(staging / "memcheck.log"), *command]
        receipt.update(capacity=capacity, tokens=tokens, rope_rows=rows, command=command,
                       native_sha256=args.native_sha256, source_sha256=sources,
                       input_bytes=len(wire), input_sha256=capture.sha(wire),
                       oracle="m2 A/B" if tokens == 2 else "frozen M1 position0",
                       device_memcheck=args.memcheck, compute_sanitizer=sanitizer,
                       instances=2, streams=2, plugin_launches=8, guard_bytes=256)
        try:
            child = subprocess.run(command, input=wire, capture_output=True, timeout=300, check=False,
                                   env={**os.environ, "CUDA_DISABLE_PTX_JIT": "1", "CUDA_CACHE_DISABLE": "1"})
            stdout, stderr = child.stdout, child.stderr
            receipt["returncode"] = child.returncode
        except subprocess.TimeoutExpired as error:
            stdout, stderr = error.stdout or b"", error.stderr or b""
            receipt["timed_out"] = True
        (staging / "native.bin").write_bytes(stdout)
        (staging / "stderr.log").write_bytes(stderr)
        receipt.update(stdout={"bytes": len(stdout), "sha256": capture.sha(stdout)},
                       stderr={"bytes": len(stderr), "sha256": capture.sha(stderr)})
        require(not receipt["timed_out"] and receipt["returncode"] == 0, "native process failed or timed out")
        if sanitizer is not None:
            log = capture.read_regular(staging / "memcheck.log", 64 * 1024**2)
            require(sorted(re.findall(rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)) ==
                    [(b"ERROR", b"0 errors"), (b"LEAK", b"0 bytes leaked in 0 allocations")],
                    "memcheck must report zero errors and zero leaked allocations")
            sanitizer["log_sha256"] = capture.sha(log)
            checked_file(tool, SANITIZER_SHA256)
        receipt.update(check_result(stdout, expected, args.mode))
        require(source_hashes() == sources, "sources changed during native execution")
        checked_file(probe, args.native_sha256)
        for root, name, pin in ((args.reference_a, "receipt.json", "a"),
                                (args.reference_b, "receipt.json", "b"),
                                (args.m1_reference, "measurement.json", "m1")):
            checked_file(root / name, REFERENCE_SHA256[pin], 1024**2)
        receipt["status"] = "accepted"
    except Exception as error:
        receipt.update(status="failed", numerical_gate_passed=False, failure=str(error))
        (staging / "failure.json").write_bytes(capture.encoded({"failure": str(error)}))
    (staging / "receipt.pending.json").write_bytes(capture.encoded(receipt))
    aot.publish_staging_directory(staging, output)
    (output / "receipt.pending.json").replace(output / "receipt.json")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference-a", "reference-b", "m1-reference", "native-probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--mode", choices=CASES, required=True)
    parser.add_argument("--memcheck", action="store_true")
    parser.add_argument("--compute-sanitizer", type=Path)
    args = parser.parse_args()
    if args.compute_sanitizer is not None and not args.memcheck:
        parser.error("--compute-sanitizer requires --memcheck")
    receipt = run(args)
    print(receipt["status"] + ": " + str(args.output))
    return 0 if receipt["status"] == "accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
