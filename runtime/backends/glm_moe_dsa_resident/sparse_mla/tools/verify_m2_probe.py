"""Offline C1/T1, C2/T2 and C2/T1 Sparse MLA gate; no full-layer claim."""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path[:0] = [str(REPO / "src"), str(REPO / "runtime/experiments/glm_moe_dsa"),
                str(REPO / "runtime/backends/deepgemm_aot/tools")]
from full_generation_reference import capture
import aot_freeze_support as aot

PINS = ("ac30d61f5a5bc7cf163b1d6ed6082406f240c7f547ebad3da4c5a7ac6941a515",
        "c8c7799857b58019b2ff3845cdd730b483018eb0728cb58f60e64f5f21de45de")
M1_PIN = "68d82b4136345397d9ddb103cfcd076d9d8f4c6932e79a951067c2fd3b7ddb8f"
SAN_PIN = "7a7fcdefb67042731daf021478176f4919e1843d0b10cb697af28a7d8a3d108b"
CASES = {"c1-t1": (1, 1, 0), "c2-t2": (2, 2, 2048), "c2-t1": (2, 1, 0)}
ROLES = {"query": "sparse_query", "cache": "mla_cache", "indices": "physical_indices",
         "mid": "sparse_mid_out_defined", "mid_lse": "sparse_mid_lse",
         "output": "sparse_output", "out_lse": "sparse_out_lse", "lengths": "valid_lengths"}
M1_ROLES = {"query": "query", "cache": "kv_cache", "indices": "physical_indices",
            "mid": "active_mid_out", "mid_lse": "mid_lse", "output": "output",
            "out_lse": "out_lse", "lengths": "valid_lengths"}
require = capture.require


def checked(path, digest, maximum=128 * 1024**2):
    require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), "invalid SHA")
    raw = capture.read_regular(path, maximum)
    require(capture.sha(raw) == digest, "SHA differs: " + str(path))
    return raw


def references(root, m1_root):
    pair = []
    for tag, pin in zip("ab", PINS):
        receipt = capture.json_object(checked(root / tag / "receipt.json", pin))
        pair.append({key: capture.load_raw(root / tag, receipt["artifacts"]["query_attention_" + role])
                     for key, role in ROLES.items()})
    require(pair[0] == pair[1], "M2 A/B raw differs")
    old = capture.json_object(checked(m1_root / "measurement.json", M1_PIN))
    m1 = {}
    for key, role in M1_ROLES.items():
        record = old["observation"]["captures"][role]["artifact"]
        require(record["file"] == role + ".bin", "old raw path differs")
        m1[key] = checked(m1_root / record["file"], record["sha256"], record["bytes"])
        require(len(m1[key]) == record["bytes"], "old raw extent differs")
    require(m1["indices"] == struct.pack("<i", 0) + b"\xff" * 8188, "M1 selects only real slot 0")
    require(m1["lengths"] == struct.pack("<i", 1), "M1 valid length differs")
    require(pair[0]["lengths"] == struct.pack("<ii", 2048, 2048), "M2 lengths differ")
    for row in range(2):
        ids = list(struct.unpack_from("<2048i", pair[0]["indices"], row * 8192))
        require(ids == sorted(set(ids)) and min(ids) >= 0 and max(ids) <= 2048 + row,
                "M2 selection is not unique ascending causal IDs")
    return m1, pair[0]


def case(data, name):
    capacity, tokens, position = CASES[name]
    active = data[tokens - 1]
    pages = 2 if capacity == 1 else 33
    # Keep all observed cache bytes. Extra pages/unused Q and ID rows are zero;
    # real M1 IDs address only slot 0. No expected result is sent to the device.
    wire = b"".join(active[key] + bytes(size - len(active[key])) for key, size in (
        ("query", capacity * 73728), ("cache", pages * 41984), ("indices", capacity * 8192)))
    regions = {"mid": active["mid"]}
    for key, row_bytes in (("mid_lse", 8192), ("output", 65536), ("out_lse", 256), ("lengths", 4)):
        require(len(active[key]) == tokens * row_bytes, "active extent differs: " + key)
        regions[key] = active[key] + b"\xa5" * ((capacity - tokens) * row_bytes)
    require(len(active["query"]) == tokens * 73728 and len(active["indices"]) == tokens * 8192,
            "input extent differs")
    require(len(active["cache"]) == (41984 if tokens == 1 else 1385472), "cache extent differs")
    require(len(active["mid"]) == (65536 if tokens == 1 else 786432), "defined mid-output extent differs")
    return wire, regions


def compare(raw, regions):
    require(len(raw) == sum(map(len, regions.values())), "native stdout extent differs")
    offset, result = 0, {}
    for role, expected in regions.items():
        actual = raw[offset:offset + len(expected)]
        require(actual == expected, "not bit-exact or inactive row changed: " + role)
        result[role] = {"bytes": len(actual), "sha256": capture.sha(actual), "bitwise_equal": True}
        offset += len(expected)
    return result


def source_hashes():
    paths = list((HERE.parent / "src").glob("*.cpp")) + list((HERE.parent / "cuda").glob("*.cu"))
    paths += list((HERE.parent / "include").rglob("*.hpp"))
    paths += [HERE / "native_probe.cpp", HERE / "attest_build.py", HERE / "verify_m2_probe.py",
              HERE.parent / "CMakeLists.txt", Path(capture.__file__), Path(aot.__file__), REPO / "src/mirage/io_reader.py"]
    return {str(p.relative_to(REPO)): capture.sha(capture.read_regular(p)) for p in paths}


def run(args, data):
    output = args.output.absolute()
    require(".." not in output.parts and not any(p.is_symlink() for p in (output, *output.parents)), "unsafe output path")
    require(not output.exists(), "immutable output already exists")
    staging = Path(tempfile.mkdtemp(prefix=".sparse-mla-c2-", dir=output.parent))
    receipt = {"schema_version": 1, "status": "failed", "case": args.case,
               "full_layer_qualified": False, "model_runtime_qualified": False,
               "expected_outputs_uploaded": False, "numerical_gate_passed": False,
               "references": {"m1": M1_PIN, "m2": list(PINS)}}
    try:
        sources = source_hashes()
        checked(args.probe, args.probe_sha256)
        wire, regions = case(data, args.case)
        capacity, tokens, position = CASES[args.case]
        command = [str(args.probe), str(capacity), str(tokens), str(position)]
        if args.sanitizer:
            checked(args.sanitizer, SAN_PIN)
            command = [str(args.sanitizer), "--tool", "memcheck", "--padding", "128", "--leak-check", "full",
                       "--error-exitcode", "99", "--log-file", str(staging / "memcheck.log"), *command]
        receipt.update(source_sha256=sources, probe_sha256=args.probe_sha256, command=command,
                       input_bytes=len(wire), input_sha256=capture.sha(wire), capacity=capacity,
                       tokens=tokens, position=position, workspace_bytes=2105856 if capacity == 1 else 4211456,
                       plugin_launches=200, instances=2, streams=2, stream_execution="alternating synchronized",
                       allocation_modes=["guarded", "exact"], device_memcheck=bool(args.sanitizer))
        try:
            child = subprocess.run(command, input=wire, capture_output=True, timeout=300, check=False,
                                   env={**os.environ, "CUDA_DISABLE_PTX_JIT": "1", "CUDA_CACHE_DISABLE": "1"})
        except subprocess.TimeoutExpired as error:
            (staging / "native.bin").write_bytes(error.stdout or b"")
            (staging / "stderr.log").write_bytes(error.stderr or b"")
            raise
        (staging / "native.bin").write_bytes(child.stdout)
        (staging / "stderr.log").write_bytes(child.stderr)
        receipt["returncode"] = child.returncode
        require(child.returncode == 0, "native process failed")
        receipt["regions"] = compare(child.stdout, regions)
        if args.sanitizer:
            log = capture.read_regular(staging / "memcheck.log")
            require(sorted(re.findall(rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)) ==
                    [(b"ERROR", b"0 errors"), (b"LEAK", b"0 bytes leaked in 0 allocations")], "memcheck failed")
            receipt["sanitizer"] = {"sha256": SAN_PIN, "log_sha256": capture.sha(log)}
            checked(args.sanitizer, SAN_PIN)
        require(source_hashes() == sources, "sources changed")
        checked(args.probe, args.probe_sha256)
        require(references(args.reference, args.m1_reference) == data, "references changed")
        receipt.update(status="accepted", numerical_gate_passed=True)
    except Exception as error:
        receipt["failure"] = str(error)
    (staging / "receipt.pending.json").write_bytes(capture.encoded(receipt))
    aot.publish_staging_directory(staging, output)
    (output / "receipt.pending.json").replace(output / "receipt.json")
    print(receipt["status"] + ": " + str(output))
    return 0 if receipt["status"] == "accepted" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "m1-reference", "probe", "output", "sanitizer"):
        parser.add_argument("--" + name, type=Path, required=name in ("reference", "m1-reference"))
    parser.add_argument("--probe-sha256")
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    data = references(args.reference, args.m1_reference)
    if args.self_test:
        for name in CASES:
            _, expected = case(data, name)
            raw = b"".join(expected.values())
            compare(raw, expected)
            for index in (0, len(expected["mid"]), len(raw) - 1):
                bad = bytearray(raw); bad[index] ^= 1
                try:
                    compare(bytes(bad), expected)
                except ValueError:
                    pass
                else:
                    raise AssertionError("changed numerical/inactive result accepted")
        print("PASS: three frozen cases and nine changed-output refusals; no GPU")
    else:
        if not all((args.probe, args.probe_sha256, args.output, args.case)):
            parser.error("native run needs --probe, --probe-sha256, --output and --case")
        raise SystemExit(run(args, data))
