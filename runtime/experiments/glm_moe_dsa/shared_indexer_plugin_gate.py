"""Offline actual-Plugin/Plan-layout Oracle for the frozen shared capture.

This is an isolated operator gate, not Package/ModelRuntime or continuous prefix
execution. Expected final outputs never enter the native process. The full Q
projection's unused prefix is a sentinel; only its captured RoPE suffix is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from query_rope_probe import aot
from shared_indexer_capture import compare_shared_outputs

OUTPUTS = (("normalized_q", 4096), ("mla_cache", 83968), ("q_pe_out", 8192),
           ("query", 73728), ("inherited_topk", 8192))


def run_native(command, wire, case, env, *, timeout=300):
    # A sanitizer launcher can outlive or leave behind its GPU child. Own the
    # entire group and preserve partial raw evidence on timeout/cancellation.
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, env=env, start_new_session=True)
    try:
        out, err = process.communicate(wire, timeout=timeout)
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = process.communicate(timeout=5)
        (case / "stdout.bin").write_bytes(out)
        (case / "stderr.log").write_bytes(err)
        raise
    (case / "stdout.bin").write_bytes(out)
    (case / "stderr.log").write_bytes(err)
    return subprocess.CompletedProcess(command, process.returncode, out, err)


def check_native_wire(raw, expected, *, position):
    if type(raw) is not bytes or len(raw) != 712704:
        raise ValueError("shared native output length differs")
    modes, offset = [], 0
    for mode in range(4):
        actual = {}
        for role, length in OUTPUTS:
            actual[role] = raw[offset:offset + length]
            offset += length
            if role in ("normalized_q", "q_pe_out", "query") and any(
                bits & 0x7F80 == 0x7F80 for (bits,) in struct.iter_unpack("<H", actual[role])
            ):
                raise ValueError("shared native BF16 output is nonfinite: " + role)
        row = compare_shared_outputs(actual, expected, position=position)
        if not row["byte_exact"]:
            raise ValueError(f"shared mode {mode} not byte-exact: {row['first_divergence']}")
        modes.append(row)
    return modes


def make_input_wire(data, rope, *, position):
    if type(position) is not int or position not in (0, 1, 63, 64):
        raise ValueError("shared Plugin position must be 0/1/63/64")
    sizes = {
        "positions": 8, "q_gamma": 4096, "kv_gamma": 1024,
        "q_c": 4096, "kv_c": 1024, "k_pe": 128, "q_pe": 8192,
        "ql_nope": 65536, "inherited_topk": 8192, "mla_cache_before": 83968,
    }
    for role, length in sizes.items():
        if type(data.get(role)) is not bytes or len(data[role]) != length:
            raise ValueError("shared input byte span differs: " + role)
    if type(rope) is not bytes or len(rope) != 16384:
        raise ValueError("bounded original RoPE table byte span differs")
    if data["positions"] != struct.pack("<q", position):
        raise ValueError("host/device position differs")
    q_plan = bytearray(b"\xa5" * 32768)
    for head in range(64):
        q_plan[head * 512 + 384:(head + 1) * 512] = data["q_pe"][head * 128:(head + 1) * 128]
    return b"".join((data["positions"], rope, data["q_gamma"], data["kv_gamma"],
                     data["q_c"], data["kv_c"], data["k_pe"], bytes(q_plan),
                     data["ql_nope"], data["inherited_topk"], data["mla_cache_before"]))


def select_build(build, mode, probe_sha):
    if (build.get("schema_version") != "v1" or not build.get("completed") or
            build.get("kind") != "shared-indexer-native-plugin-build"):
        raise ValueError("shared Plugin build receipt contract differs")
    rows = [row for row in build["rows"] if row.get("mode") == mode]
    if len(rows) != 1 or rows[0]["probe_sha256"] != probe_sha:
        raise ValueError("shared Plugin binary/build mode differs")
    row = rows[0]
    if row.get("ctest") != {"tests": 14, "failures": 0, "skipped": 0}:
        raise ValueError("shared Plugin native CTest gate differs")
    if not build.get("source_sha256"):
        raise ValueError("shared Plugin build sources missing")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "norm-capture", "probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--probe-sha256", required=True)
    parser.add_argument("--build-receipt", type=Path, required=True)
    parser.add_argument("--build-receipt-sha256", required=True)
    parser.add_argument("--build-mode", choices=("release", "sanitized"), required=True)
    parser.add_argument("--memcheck", type=Path)
    parser.add_argument("--memcheck-sha256")
    args = parser.parse_args()
    build_helpers = Path(__file__).resolve().parents[2] / "backends/glm_moe_dsa_resident/cmake"
    sys.path.insert(0, str(build_helpers))
    from verified_cubin import read_verified

    if bool(args.memcheck) != bool(args.memcheck_sha256):
        raise ValueError("memcheck tool and SHA-256 must be supplied together")
    build_raw = read_verified(args.build_receipt, args.build_receipt_sha256)
    build = json.loads(build_raw)
    select_build(build, args.build_mode, args.probe_sha256)
    if args.memcheck:
        read_verified(args.memcheck, args.memcheck_sha256, maximum=128 * 1024 * 1024)
    native_env = {**os.environ, "CUDA_DISABLE_PTX_JIT": "1", "CUDA_CACHE_DISABLE": "1"}
    if args.build_mode == "sanitized":
        native_env.update(ASAN_OPTIONS="detect_leaks=1:abort_on_error=1",
                          UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
    capture_sha = "200a8e40012fd9656c8e6d34e755cae85c52d466c4a98fb42208429e1c2c33a6"
    norm_sha = "5005d338a990b98e9777ea5e3c65b38cad52c9e5eb612b5b41a7ff2b38bd204f"
    capture_raw = read_verified(args.capture / "receipt.json", capture_sha)
    norm_raw = read_verified(args.norm_capture / "measurement.json", norm_sha)
    capture, norm = json.loads(capture_raw), json.loads(norm_raw)
    rope_info = norm["artifacts"]["rope"]
    if rope_info["file"] != "rope.bin" or rope_info["bytes"] != 16384:
        raise ValueError("original bounded RoPE artifact contract differs")
    rope = read_verified(args.norm_capture / "rope.bin", rope_info["sha256"], maximum=16384)
    binary_raw = read_verified(args.probe, args.probe_sha256, maximum=128 * 1024 * 1024)
    del binary_raw
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("shared native output must be a new directory")
    staging = Path(tempfile.mkdtemp(prefix=".shared-plugin-", dir=output.parent))
    source_root = Path(__file__).resolve().parents[3]
    source_raw = {str(source_root / name): read_verified(source_root / name, digest)
                  for name, digest in build["source_sha256"].items()}
    # Bind the complete repository-local offline import closure, including the
    # actual comparator and atomic publisher, not just their importing facade.
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == ".py" and source_root in path.parents:
                raw = path.read_bytes()
                if str(path) in source_raw and source_raw[str(path)] != raw:
                    raise ValueError("imported build source changed before execution")
                source_raw[str(path)] = raw
    rows = []
    try:
        if [row["position"] for row in capture["rows"]] != [0, 1, 63, 64]:
            raise ValueError("capture positions differ")
        for original in capture["rows"]:
            position = original["position"]
            captured = original["runs"][1]
            if not captured["hooked"] or not captured["states_byte_exact"]:
                raise ValueError("original observed forward was not qualified")
            root = args.capture / f"position-{position}" / "observed"
            data = {}
            for role, info in captured["artifacts"].items():
                if info["file"] != role + ".bin":
                    raise ValueError("original artifact path differs")
                value = read_verified(root / info["file"], info["sha256"], maximum=100000)
                if len(value) != info["bytes"]:
                    raise ValueError("original artifact extent differs")
                data[role] = value
            if rope[position * 128:(position + 1) * 128] != data["rope_row"]:
                raise ValueError("bounded Plan RoPE differs from shared original")
            wire = make_input_wire(data, rope, position=position)
            case = staging / f"position-{position}"
            case.mkdir()
            (case / "input.bin").write_bytes(wire)
            command = [str(args.probe.absolute())]
            if args.memcheck:
                command = [str(args.memcheck.absolute()), "--tool", "memcheck", "--padding", "128",
                           "--leak-check", "full", "--error-exitcode", "86",
                           "--log-file", str(case / "memcheck.log"), *command]
            run = run_native(command, wire, case, native_env)
            if run.returncode != 0:
                raise ValueError(f"shared native p{position} exited {run.returncode}; see {case}")
            expected_log = (f"shared-plugins: position={position} modes=4 repetitions=2 "
                            "norm_launches=8 query_launches=8 retired=true\n").encode()
            if run.stderr != expected_log:
                raise ValueError("shared native diagnostics/retirement differ")
            modes = check_native_wire(run.stdout, {role: data[role] for role, _ in OUTPUTS},
                                      position=position)
            memcheck_sha = None
            if args.memcheck:
                log = (case / "memcheck.log").read_bytes()
                summaries = re.findall(rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)
                if sorted(summaries) != [(b"ERROR", b"0 errors"),
                                         (b"LEAK", b"0 bytes leaked in 0 allocations")]:
                    raise ValueError("shared native complete memcheck summaries differ")
                memcheck_sha = hashlib.sha256(log).hexdigest()
            rows.append({"position": position, "modes": modes,
                         "input_sha256": hashlib.sha256(wire).hexdigest(),
                         "output_sha256": hashlib.sha256(run.stdout).hexdigest(),
                         "output_bytes": len(run.stdout), "exit_code": run.returncode,
                         "log_sha256": hashlib.sha256(run.stderr).hexdigest(),
                         "memcheck_log_sha256": memcheck_sha,
                         "norm_launches": 8, "query_launches": 8})
        read_verified(args.probe, args.probe_sha256, maximum=128 * 1024 * 1024)
        read_verified(args.capture / "receipt.json", capture_sha)
        read_verified(args.norm_capture / "measurement.json", norm_sha)
        read_verified(args.build_receipt, args.build_receipt_sha256)
        if args.memcheck:
            read_verified(args.memcheck, args.memcheck_sha256, maximum=128 * 1024 * 1024)
        if any(Path(name).read_bytes() != raw for name, raw in source_raw.items()):
            raise ValueError("shared gate source changed during execution")
        receipt = {"schema_version": "v1", "kind": "shared-indexer-native-plugin-isolated-gate",
                   "capture_sha256": capture_sha, "norm_capture_sha256": norm_sha,
                   "probe_sha256": args.probe_sha256, "rows": rows,
                   "build_receipt_sha256": args.build_receipt_sha256,
                   "build_mode": args.build_mode, "memcheck_tool_sha256": args.memcheck_sha256,
                   "native_environment": {key: native_env.get(key) for key in
                                          ("CUDA_DISABLE_PTX_JIT", "CUDA_CACHE_DISABLE",
                                           "ASAN_OPTIONS", "UBSAN_OPTIONS")},
                   "native_plugin_layout_byte_exact": True,
                   "full_branch_regression_included": False,
                   "continuous_ModelRuntime": False, "complete_layer": False,
                   "memcheck": bool(args.memcheck),
                   "source_sha256": {name: hashlib.sha256(raw).hexdigest()
                                     for name, raw in source_raw.items()}}
        (staging / "receipt.json").write_bytes(aot.canonical_json(receipt) + b"\n")
        aot.publish_staging_directory(staging, output)
        print(json.dumps({"output": str(output), "positions": len(rows),
                          "complete_layer": False}, sort_keys=True))
    except BaseException as error:
        (staging / "failed.json").write_text(json.dumps({"error": str(error), "completed": False}))
        raise


if __name__ == "__main__":
    main()
