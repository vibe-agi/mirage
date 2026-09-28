"""Main-only real-Package layer0 sequence gate; expected bytes are never child input."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

sys.path[:0] = ["/source/src", "/source/runtime/experiments/glm_moe_dsa",
                "/source/runtime/experiments/glm_moe_dsa/layer0_runtime",
                str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import run_probe as shared
from run_probe import bound, publish_review, read_file_bytes, require, sha

from mirage.errors import MirageError
from mirage.model_activation import (
    load_model_activation_manifest,
    validate_model_activation,
)

FRAME_BYTES = 145920
SEQUENCE_BYTES = 9484800
STATE_SHAPES = (
    ("input_hidden", "BF16", (1, 6144), 12288),
    ("hidden", "BF16", (1, 6144), 12288),
    ("residual", "BF16", (1, 6144), 12288),
    ("model.layers.0.self_attn.attn", "U8", (2, 64, 656), 83968),
    ("model.layers.0.self_attn.indexer.k_cache", "U8", (2, 64, 132), 16896),
    ("topk", "I32", (2048,), 8192),
)
LIFECYCLE = b"whole_plan_steps=260 reset_replays=2 sessions=2 platform_resources_retired=true"
OBSERVATION = b"layer0_sequence_positions=65 state_copies_per_step=6 caller_event_drained=true"
MODEL_SHA = "7a46f36fa0e301e01cdd040be5172e744e469474040abc5c0e5f8422419fb2c5"
PLAN_SHA = "16105dc933667b84cc36a1ff348f2f99f79f0a4e6187db4f9c1ddcc159aac6e6"
REFERENCE_SHA = "6ed16cf8cd991f92469ce4062f8b188d4499637b0ba0345a5016ec58576602d7"
EXPECTED_SHA = "23410a0132b52e2103dc72b1aad4ba74d967717e6015cc02526ca894a1251d9e"
WORKER_SHA = "52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64"
ARCHIVE_SHA = "67188427dea5ab4839d0ebc05573b43b545eddec4b5959605e344ca9349ce856"
EXTRACTOR_SHA = "0de317254d0c3552270ebb6ee6560619d09ec7fc20f1de8c9ff3d9552a08f578"
BINARY = "mirage_glm_moe_dsa_layer0_sequence_probe"


class State(NamedTuple):
    role: str
    dtype: str
    shape: tuple
    output_offset: int
    size: int
    digest: str


class Frame(NamedTuple):
    position: int
    token: int
    output_offset: int
    digest: str
    states: tuple


class Reference(NamedTuple):
    expected: bytes
    frames: tuple


def freeze_reference(metadata, expected):
    """Close all extents/hashes and detach descriptors from caller-owned JSON.

    This comparison seam admits synthetic tests; the executable additionally
    requires the pinned official receipt and artifact SHAs before reaching it.
    """
    require(type(expected) is bytes and len(expected) == SEQUENCE_BYTES,
            "sequence reference extent differs")
    require(metadata["expected_only"] is True and metadata["native_input_authorized"] is False,
            "reference must never be native input")
    require(metadata["positions_count"] == 65 and metadata["bytes_per_position"] == FRAME_BYTES
            and len(metadata["positions"]) == 65, "reference sequence geometry differs")
    require(metadata["artifact"]["bytes"] == SEQUENCE_BYTES
            and metadata["artifact"]["sha256"] == sha(expected), "reference artifact differs")
    frames, offset = [], 0
    for position, frame in enumerate(metadata["positions"]):
        require([frame["position"], frame["supplied_token_id"], frame["output_offset"], frame["bytes"]]
                == [position, position + 42, position * FRAME_BYTES, FRAME_BYTES],
                "reference position/token/extent differs")
        require(len(frame["states"]) == 6, "reference state count differs")
        states = []
        for part, (role, dtype, shape, size) in zip(frame["states"], STATE_SHAPES):
            require((part["role"], part["dtype"], tuple(part["shape"]), part["bytes"], part["output_offset"])
                    == (role, dtype, shape, size, offset), "reference state descriptor differs")
            require(sha(expected[offset:offset + size]) == part["sha256"], "reference state SHA differs")
            states.append(State(role, dtype, shape, offset, size, part["sha256"]))
            offset += size
        require(sha(expected[position * FRAME_BYTES:offset]) == frame["sha256"],
                "reference frame SHA differs")
        frames.append(Frame(position, position + 42, position * FRAME_BYTES, frame["sha256"], tuple(states)))
    require(offset == SEQUENCE_BYTES, "reference state closure differs")
    return Reference(expected, tuple(frames))


def compare_sequence(actual, reference):
    """Return fresh JSON-safe byte-exact comparisons; never accept a tolerance."""
    positions, first = [], None
    for frame in reference.frames:
        states = []
        for part in frame.states:
            value = actual[part.output_offset:part.output_offset + part.size]
            wanted = reference.expected[part.output_offset:part.output_offset + part.size]
            if first is None and value != wanted:
                difference = next((i for i, (a, b) in enumerate(zip(value, wanted)) if a != b), len(value))
                absolute = part.output_offset + difference
                first = {"kind": "value" if difference < len(value) else "missing",
                         "position": frame.position, "role": part.role,
                         "sequence_byte_offset": absolute,
                         "frame_byte_offset": absolute - frame.output_offset,
                         "state_byte_offset": difference, "expected_byte": wanted[difference],
                         "actual_byte": value[difference] if difference < len(value) else None}
            states.append({"role": part.role, "dtype": part.dtype, "shape": list(part.shape),
                           "output_offset": part.output_offset, "bytes": len(value),
                           "expected_bytes": part.size, "sha256": sha(value),
                           "expected_sha256": part.digest,
                           "byte_exact": len(value) == part.size and sha(value) == part.digest})
        value = actual[frame.output_offset:frame.output_offset + FRAME_BYTES]
        positions.append({"position": frame.position, "supplied_token_id": frame.token,
                          "bytes": len(value), "sha256": sha(value), "expected_sha256": frame.digest,
                          "byte_exact": len(value) == FRAME_BYTES and sha(value) == frame.digest,
                          "states": states})
    if first is None and len(actual) > SEQUENCE_BYTES:
        first = {"kind": "extra", "position": None, "role": "trailing_output",
                 "sequence_byte_offset": SEQUENCE_BYTES, "frame_byte_offset": None,
                 "state_byte_offset": None, "expected_byte": None,
                 "actual_byte": actual[SEQUENCE_BYTES]}
    return {"bytes": len(actual), "sha256": sha(actual), "expected_bytes": SEQUENCE_BYTES,
            "expected_sha256": sha(reference.expected), "byte_exact": actual == reference.expected,
            "positions": positions, "first_divergence": first}


def run_native(binary, binary_sha256, activation, directory, reference, *, mode, memcheck=False):
    """Run the qualification binary with no reference bytes/paths in its inputs."""
    bound(binary, binary_sha256)
    directory.mkdir()
    command = [str(binary), str(activation)]
    if memcheck:
        command = ["/old-sanitizer/compute-sanitizer", "--tool", "memcheck", "--padding", "128",
                   "--leak-check", "full", "--error-exitcode", "99", "--log-file",
                   str(directory / "memcheck.log"), *command]
    timed_out, process_error = False, None
    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, start_new_session=True)
        try:
            stdout, stderr = process.communicate(input=b"", timeout=1200)
        except subprocess.TimeoutExpired as error:
            timed_out, process_error = True, str(error)
            # Kill the native child as well as the memcheck wrapper. An expired
            # qualification remains a failure even if cleanup later exits zero.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                stdout, stderr = process.communicate(timeout=30)
            except subprocess.TimeoutExpired as cleanup_error:
                process_error += "; process-group drain timed out"
                stdout, stderr = cleanup_error.stdout or error.stdout or b"", cleanup_error.stderr or error.stderr or b""
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate(timeout=30)
            raise
        child = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    except OSError as error:
        process_error = str(error)
        child = subprocess.CompletedProcess(command, -1, b"", b"")
    (directory / "native.bin").write_bytes(child.stdout)
    (directory / "stderr.log").write_bytes(child.stderr)
    bound(binary, binary_sha256)
    lines = child.stderr.splitlines()
    lifecycle = [line for line in lines if line.startswith(b"whole_plan_steps=")] == [LIFECYCLE]
    observation = [line for line in lines if line.startswith(b"layer0_sequence_positions=")] == [OBSERVATION]
    comparison = compare_sequence(child.stdout, reference)
    row = {"mode": mode, "memcheck": memcheck, "command": command,
            "binary_sha256": binary_sha256, "returncode": child.returncode,
            "timed_out": timed_out, "process_error": process_error,
            "comparison": comparison, "lifecycle": lifecycle, "observation": observation,
            "passed": not timed_out and process_error is None and child.returncode == 0
                      and lifecycle and observation and comparison["byte_exact"]}
    if memcheck:
        row["zero_device_errors_and_leaks"] = False
        try:
            log = read_file_bytes(directory / "memcheck.log")
            row["memcheck_log_sha256"] = sha(log)
            row["zero_device_errors_and_leaks"] = sorted(re.findall(
                rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)) == [
                    (b"ERROR", b"0 errors"), (b"LEAK", b"0 bytes leaked in 0 allocations")]
        except (OSError, MirageError) as error:
            row["memcheck_log_error"] = str(error)
        row["passed"] &= row["zero_device_errors_and_leaks"]
    return row


def publish_sequence_review(output, report):
    """Only the complete Release, sanitizer, and memcheck conjunction can publish."""
    rows = report["rows"]
    require(report["completed"] is True and [(row["mode"], row["memcheck"]) for row in rows]
            == [("release", False), ("sanitized", False), ("release", True)],
            "all three sequence qualification rows required")
    for row in rows:
        require(row["passed"] is True and row["returncode"] == 0 and row["timed_out"] is False
                and row["process_error"] is None and row["lifecycle"] is True
                and row["observation"] is True and row["comparison"]["byte_exact"] is True,
                "failed sequence row cannot be accepted")
    require(rows[-1]["zero_device_errors_and_leaks"] is True, "clean memcheck required")
    publish_review(output, report)


def source_path(source, name):
    relative = Path(name)
    require(name and not relative.is_absolute() and ".." not in relative.parts
            and relative != Path("."), "invalid build/helper source path")
    return source / relative


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-sha256", required=True)
    parser.add_argument("--reference-sha256", required=True)
    args = parser.parse_args(argv)
    require(re.fullmatch(r"[0-9a-f]{64}", args.build_sha256) is not None, "invalid build SHA")
    require(args.reference_sha256 == REFERENCE_SHA, "different sequence reference is not admitted")
    source, candidate, work = Path("/source"), Path("/candidate"), Path("/work")
    output, build_root = candidate / "sequence-gate", candidate / "build-complete"
    require(not output.exists() and not output.is_symlink(), "fresh sequence gate root required")

    # Every source/artifact is checked again after all children, before root-last
    # publication. This script is copied separately after Main review, not hidden
    # inside the already-frozen C++ build snapshot.
    identities = [(Path(__file__), sha(read_file_bytes(Path(__file__))))]

    def read(path, digest):
        value = bound(path, digest)
        identities.append((path, digest))
        return value

    build_raw = read(build_root / "build.json", args.build_sha256)
    build = json.loads(build_raw)
    require(build["completed"] is True and [row["mode"] for row in build["rows"]]
            == ["release", "sanitized"], "two completed source-bound builds required")
    required_sources = {
        "runtime/experiments/glm_moe_dsa/layer0_runtime/native_main.cpp",
        "runtime/experiments/glm_moe_dsa/layer0_runtime/state_probe.hpp",
        "runtime/experiments/glm_moe_dsa/layer0_runtime/CMakeLists.txt",
        "runtime/experiments/glm_moe_dsa/layer0_runtime/build_probe.py",
        "runtime/experiments/glm_moe_dsa/layer0_runtime/run_probe.py",
        "runtime/backends/glm_moe_dsa_resident/query_rope/src/plugin.cpp",
        "runtime/backends/glm_moe_dsa_resident/indexer_select/src/plugin.cpp",
        "runtime/backends/glm_moe_dsa_resident/sparse_mla/src/plugin.cpp",
    }
    require(required_sources <= build["source_sha256"].keys(), "sequence build source closure incomplete")
    for name, digest in sorted(build["source_sha256"].items()):
        read(source_path(source, name), digest)
    read(Path(shared.__file__), build["source_sha256"][
        "runtime/experiments/glm_moe_dsa/layer0_runtime/run_probe.py"])
    binaries = tuple((row["mode"], row["binaries"][BINARY]) for row in build["rows"])
    for mode, digest in binaries:
        read(build_root / mode / "experiments/glm_moe_dsa/layer0_runtime" / BINARY, digest)

    activation = work / "prefix0-layer0-workspaces/activation.json"
    activation_raw = read(activation, sha(read_file_bytes(activation)))
    manifest = load_model_activation_manifest(activation)
    admitted = validate_model_activation(manifest).to_dict()
    require(admitted["package"]["model_index_sha256"] == MODEL_SHA
            and manifest.limits.positions >= 65, "actual Package/position admission differs")
    model_raw = read(manifest.model_package_dir / "model.index.json", MODEL_SHA)
    plan = json.loads(model_raw)["plan"]
    require(plan["index_sha256"] == PLAN_SHA, "actual Plan differs")
    read(source_path(manifest.model_package_dir, plan["relative_path"]), PLAN_SHA)
    binding_raw = read(manifest.binding_receipt, sha(read_file_bytes(manifest.binding_receipt)))

    extracted_raw = read(candidate / "sequence-reference/receipt.json", REFERENCE_SHA)
    extracted = json.loads(extracted_raw)
    require(extracted["extractor_source_sha256"] == EXTRACTOR_SHA,
            "different sequence extractor is not admitted")
    read(source / "runtime/experiments/glm_moe_dsa/layer0_sequence_reference/extract.py", EXTRACTOR_SHA)
    for name, digest in extracted["helper_source_sha256"].items():
        read(source_path(source, name), digest)
    expected = read(candidate / "sequence-reference/expected.bin", EXPECTED_SHA)
    reference = freeze_reference(extracted, expected)
    worker_raw = read(Path("/sequence/receipt.json"), WORKER_SHA)
    read(Path("/sequence/first.safetensors"), ARCHIVE_SHA)
    require(extracted["source_receipt"]["sha256"] == WORKER_SHA
            and extracted["source_archive"]["sha256"] == ARCHIVE_SHA,
            "extraction provenance differs")
    worker = json.loads(worker_raw)
    old_profile = worker["implementation"]["worker_reference_profile"]
    require(extracted["original_worker"]["worker_reference_profile"] == old_profile,
            "extractor reference profile differs")
    proof_raw = read(work / "prefix0-layer0-workspaces-oracle/resident-oracle.json",
                     "467aaa1237d79789c05e08a56ecaeb6379005aebf5bedf4aed1b7c65e80bee60")
    current_profile = json.loads(proof_raw)["implementation"]["worker_reference_profile"]
    reconciled = copy.deepcopy(old_profile)
    helpers = reconciled["sources"]["helper_source_sha256"]
    old_helper = "614829fda3288c179183ea997c7c3f4759716987c67681bfe72e7e233e91885b"
    new_helper = "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380"
    require(helpers["aot_freeze_support"] == old_helper, "frozen profile helper differs")
    helpers["aot_freeze_support"] = new_helper
    require(reconciled == current_profile, "numerical profile differs beyond recorded offline helper update")

    output.mkdir()
    rows = []
    shared.oracle._atomic_json(output / "progress.json", {"completed": False, "rows": rows})
    for mode, memcheck in (("release", False), ("sanitized", False), ("release", True)):
        digest = dict(binaries)[mode]
        binary = build_root / mode / "experiments/glm_moe_dsa/layer0_runtime" / BINARY
        directory = output / (mode + ("-memcheck" if memcheck else ""))
        print("START", directory.name, flush=True)
        row = run_native(binary, digest, activation, directory, reference, mode=mode, memcheck=memcheck)
        rows.append(row)
        shared.oracle._atomic_json(output / "progress.json", {"completed": False, "rows": rows})
        print(json.dumps({key: row[key] for key in ("mode", "memcheck", "returncode", "passed")}
                         | {"first_divergence": row["comparison"]["first_divergence"]}), flush=True)
        require(row["passed"], "sequence gate failed; raw output and first divergence retained")
    for path, digest in identities:
        bound(path, digest)
    require(validate_model_activation(load_model_activation_manifest(activation)).to_dict() == admitted,
            "actual Package/Binding changed during sequence execution")
    report = {"schema_version": 1, "kind": "main-real-package-layer0-sequence-gate", "completed": True,
              "model_index_sha256": MODEL_SHA, "plan_sha256": PLAN_SHA,
              "activation_sha256": sha(activation_raw), "binding_sha256": sha(binding_raw),
              "build_sha256": sha(build_raw), "sequence_reference_sha256": sha(extracted_raw),
              "worker_reference_sha256": sha(worker_raw), "worker_archive_sha256": ARCHIVE_SHA,
              "resident_oracle_sha256": sha(proof_raw), "gate_source_sha256": identities[0][1],
              "same_numerical_profile": True, "offline_helper_only_transition": [old_helper, new_helper],
              "rows": rows, "only_uploaded_inputs": {"token_ids": list(range(42, 107)),
                                                       "positions": list(range(65))},
              "reference_tensors_uploaded": False, "consecutive_supplied_tokens": True,
              "layer0_positions_0_through_64_byte_exact": True,
              "completed_cache_page_preserved_at_63_to_64": True,
              "steps_per_process": 260, "sessions_per_process": 2, "reset_replays_per_process": 2,
              "first_divergence_order": "position/state-output-byte-order, not earliest CUDA operator",
              "p6_complete": False, "generated_tokens": False, "full_model_qualified": False,
              "layer3_qualified": False, "layer6_qualified": False, "position127_qualified": False,
              "sparse_selection_n_gt_2048_qualified": False, "concurrent_probe_qualified": False,
              "full_online_purity_trace_qualified": False, "full_memory_ledger_qualified": False,
              "scope": "single sequential caller; real 18-node layer0 Plan; six internal states; prefix head diagnostic only"}
    publish_sequence_review(output, report)


if __name__ == "__main__":
    main()
