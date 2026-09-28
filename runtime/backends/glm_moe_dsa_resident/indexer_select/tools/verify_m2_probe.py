"""Offline C1/T1, C2/T2 and C2/T1 selector gate; defined outputs, not a full layer."""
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
# workspace bytes, logits row stride in floats, rowstate/schedule/length/table/tail offsets.
LAYOUT = {1: (4608, 256, 1024, 4112, 4504, 4508, 4516),
          2: (25344, 2304, 18432, 24608, 25000, 25008, 25140)}
ROLES = {"query": "index_q", "weights": "index_weights", "cache": "index_cache",
         "logits": "logits_defined", "schedule": "schedule", "selected": "selected_positions",
         "lengths": "context_lengths"}
M1_ROLES = {"query": "index_q", "weights": "weights", "cache": "index_cache",
            "logits": "valid_logits", "schedule": "schedule", "selected": "topk", "lengths": "lengths"}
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
        require(record["file"] == role + ".bin" and record["role"] == role, "old raw path/role differs")
        m1[key] = checked(m1_root / record["file"], record["sha256"], record["bytes"])
        require(len(m1[key]) == record["bytes"], "old raw extent differs")
    for data, tokens, position in ((m1, 1, 0), (pair[0], 2, 2048)):
        lengths = tuple(position + row + 1 for row in range(tokens))
        require(data["lengths"] == struct.pack("<" + "i" * tokens, *lengths), "context lengths differ")
        for key, size in (("query", tokens * 4096), ("weights", tokens * 128),
                          ("cache", 8448 if tokens == 1 else 33 * 8448), ("schedule", 392),
                          ("selected", tokens * 8192), ("logits", sum(lengths) * 4)):
            require(len(data[key]) == size, "reference extent differs: " + key)
        for row, length in enumerate(lengths):
            ids = list(struct.unpack_from("<2048i", data["selected"], row * 8192))
            count = min(length, 2048)
            require(ids[:count] == sorted(set(ids[:count])) and
                    0 <= min(ids[:count]) <= max(ids[:count]) < length and
                    ids[count:] == [-1] * (2048 - count), "selected IDs are not ascending causal IDs with -1 tail")
    return m1, pair[0]


def case(data, name):
    capacity, tokens, position = CASES[name]
    active = data[tokens - 1]  # C2/T1 uses the real M1 observation, never the M2 first row.
    pages = 2 if capacity == 1 else 33
    wire = b"".join(active[key] + bytes(size - len(active[key])) for key, size in (
        ("query", capacity * 4096), ("weights", capacity * 128), ("cache", pages * 8448)))
    workspace, stride, rowstate, schedule, lengths, table, tail = LAYOUT[capacity]
    regions, cursor = {}, 0
    for row in range(tokens):
        count = (position + row + 1) * 4
        regions["logits_row_" + str(row)] = (row * stride * 4, active["logits"][cursor:cursor + count])
        cursor += count
    require(cursor == len(active["logits"]), "causal logits extent differs")
    regions.update(schedule=(schedule, active["schedule"]),
                   lengths=(lengths, active["lengths"] + b"\xa5" * ((capacity - tokens) * 4)),
                   block_table=(table, struct.pack("<" + "i" * pages, *range(pages))),
                   workspace_tail=(tail, b"\xa5" * (workspace - tail)),
                   selected_positions=(workspace, active["selected"] + b"\xa5" * ((capacity - tokens) * 8192)))
    if tokens < capacity:
        regions.update(inactive_logits=(stride * 4, b"\xa5" * (stride * 4)),
                       inactive_rowstate=(rowstate + 3088, b"\xa5" * 3088))
    return wire, regions


def compare(raw, regions):
    require(len(raw) == max(offset + len(expected) for offset, expected in regions.values()),
            "native stdout extent differs")
    result = {}
    for role, (offset, expected) in regions.items():
        actual = raw[offset:offset + len(expected)]
        require(actual == expected, "not bit-exact or inactive bytes changed: " + role)
        result[role] = {"offset": offset, "bytes": len(actual), "sha256": capture.sha(actual), "bitwise_equal": True}
    return result


def source_hashes():
    paths = list((HERE.parent / "src").glob("*.cpp")) + list((HERE.parent / "cuda").glob("*.cu"))
    paths += list((HERE.parent / "include").rglob("*.hpp"))
    paths += [HERE / "native_probe.cpp", HERE / "admit_cubin.py", HERE / "verify_m2_probe.py",
              HERE.parent / "CMakeLists.txt", Path(capture.__file__), Path(aot.__file__), REPO / "src/mirage/io_reader.py",
              REPO / "runtime/experiments/glm_moe_dsa/indexer_topk_probe/support.py"]
    return {str(p.relative_to(REPO)): capture.sha(capture.read_regular(p)) for p in paths}


def run(args, data):
    output = args.output.absolute()
    require(".." not in output.parts and not any(p.is_symlink() for p in (output, *output.parents)), "unsafe output path")
    require(not output.exists(), "immutable output already exists")
    staging = Path(tempfile.mkdtemp(prefix=".indexer-select-c2-", dir=output.parent))
    receipt = {"schema_version": 1, "status": "failed", "case": args.case,
               "full_layer_qualified": False, "model_runtime_qualified": False,
               "expected_outputs_uploaded": False, "numerical_gate_passed": False,
               "references": {"m1": M1_PIN, "m2": list(PINS)},
               "comparison_scope": "causal logits, complete schedule/lengths/table/selected, inactive and tail sentinels",
               "uncompared_scope": "active TopK rowstate and active-row noncausal logits padding; full raw retained"}
    try:
        sources = source_hashes()
        checked(args.probe, args.probe_sha256)
        wire, regions = case(data, args.case)
        capacity, tokens, position = CASES[args.case]
        workspace = LAYOUT[capacity][0]
        command = [str(args.probe), str(capacity), str(tokens), str(position)]
        if args.sanitizer:
            checked(args.sanitizer, SAN_PIN)
            command = [str(args.sanitizer), "--tool", "memcheck", "--padding", "128", "--leak-check", "full",
                       "--error-exitcode", "99", "--log-file", str(staging / "memcheck.log"), *command]
        receipt.update(source_sha256=sources, probe_sha256=args.probe_sha256, command=command,
                       input_bytes=len(wire), input_sha256=capture.sha(wire), capacity=capacity,
                       tokens=tokens, position=position, workspace_bytes=workspace,
                       uncompared_workspace_bytes=workspace - sum(len(value) for offset, value in regions.values() if offset < workspace),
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
        receipt["native_output"] = {"bytes": len(child.stdout), "sha256": capture.sha(child.stdout)}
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
        refusals = 0
        for name, (capacity, tokens, _) in CASES.items():
            _, regions = case(data, name)
            workspace, stride, rowstate, _, lengths, _, _ = LAYOUT[capacity]
            raw = bytearray(b"\xa5" * (workspace + capacity * 8192))
            for offset, expected in regions.values():
                raw[offset:offset + len(expected)] = expected
            compare(bytes(raw), regions)
            corrupt = [0, workspace, workspace - 1]
            if capacity == 2:
                corrupt.append(stride * 4)  # M2 causal row 1 or C2/T1 inactive logits.
            if tokens < capacity:
                corrupt += [rowstate + 3088, lengths + 4, workspace + 8192]
            for index in corrupt:
                bad = bytearray(raw); bad[index] ^= 1
                try:
                    compare(bytes(bad), regions)
                except ValueError:
                    refusals += 1
                else:
                    raise AssertionError("changed causal/selected/inactive result accepted")
        print(f"PASS: three frozen cases and {refusals} changed-output refusals; no GPU")
    else:
        if not all((args.probe, args.probe_sha256, args.output, args.case)):
            parser.error("native run needs --probe, --probe-sha256, --output and --case")
        raise SystemExit(run(args, data))
