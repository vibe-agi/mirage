"""Main-only companion gate: authenticated original calls vs real Package history.

The native child receives only its Activation path. Captures and expected states
are comparison-only parent inputs; no Python is part of the native execution.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent),
                str(Path(__file__).resolve().parent.parent / "layer0_runtime")]
import run_sequence as sequence
from nonzero_intermediates.capture import require_same_profile
from run_probe import bound, read_file_bytes, require, sha

BINARY = "mirage_glm_moe_dsa_layer0_intermediate_probe"
OBSERVATION = b"layer0_intermediate_positions=1,63,64 sequence_positions=65 caller_event_drained=true"


def require_distinct_captures(roots, digests):
    require(len(roots) == len(digests) == 2 and roots[0].resolve() != roots[1].resolve()
            and digests[0] != digests[1], "two independently captured roots/receipts required")


def producer_contract(report, old_profile):
    require(report["kind"] == "original-nonzero-layer0-intermediate-capture"
            and report["capture_completed"] is True
            and report["numerical_acceptance"] is False
            and report["mirage_native_qualified"] is False
            and report["continuous_execution"] is False,
            "producer capture scope differs")
    require_same_profile(old_profile, report["worker_reference_profile"])
    fixture = report["fixture"]
    require(fixture["source_receipt_sha256"] == sequence.WORKER_SHA
            and fixture["source_archive_sha256"] == sequence.ARCHIVE_SHA
            and fixture["mirage_input_authorized"] is False
            and fixture["original_reference_rerun"] is False
            and fixture["history_restore_offline_only"] is True,
            "producer historical source differs")
    require(report["package_verification"]["model_index_sha256"] == sequence.MODEL_SHA
            and report["package_verification"]["plan_sha256"] == sequence.PLAN_SHA,
            "producer immutable Package differs")
    require([(r["position"], r["token"]) for r in report["rows"]]
            == [(1,43), (63,105), (64,106)], "three producer positions required")
    for row in report["rows"]:
        require([r["hooked"] for r in row["runs"]] == [False, True]
                and all(r["six_states_byte_exact"] is True for r in row["runs"]),
                "unhooked and observed six-state agreement required")
        require(row["runs"][0]["observation"] is None
                and row["runs"][0]["artifacts"] == {}, "unhooked run was observed")
        observed = row["runs"][1]["observation"]
        require(observed["completed"] is True
                and observed["position"] == row["position"]
                and observed["context_length"] == row["position"] + 1
                and observed["captures"] == row["runs"][1]["artifacts"],
                "completed original observation closure differs")


def run_native(binary, digest, activation, output, reference, *, mode, memcheck):
    from nonzero_intermediates.compare import compare_intermediates

    bound(binary, digest)
    output.mkdir()
    command = [str(binary), str(activation)]
    if memcheck:
        command = ["/old-sanitizer/compute-sanitizer", "--tool", "memcheck", "--padding", "128",
                   "--leak-check", "full", "--error-exitcode", "99", "--log-file",
                   str(output / "memcheck.log"), *command]
    timed_out, error, code, stdout, stderr = False, None, -1, b"", b""
    sanitizer_environment = {"ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
                             "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
    environment = {**os.environ, **sanitizer_environment}
    try:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, start_new_session=True, env=environment)
        try:
            stdout, stderr = process.communicate(timeout=1200)
        except subprocess.TimeoutExpired as initial_timeout:
            timed_out, error = True, "native process exceeded 1200 seconds"
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                stdout, stderr = process.communicate(timeout=30)
            except subprocess.TimeoutExpired as cleanup_timeout:
                error += "; process-group drain timed out"
                stdout = cleanup_timeout.stdout or initial_timeout.stdout or b""
                stderr = cleanup_timeout.stderr or initial_timeout.stderr or b""
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate(timeout=30)
            raise
        code = process.returncode
    except (OSError, subprocess.TimeoutExpired) as failure:
        error = str(failure)
    (output / "native.bin").write_bytes(stdout)
    (output / "stderr.log").write_bytes(stderr)
    bound(binary, digest)
    lines = stderr.splitlines()
    lifecycle = [r for r in lines if r.startswith(b"whole_plan_steps=")] == [sequence.LIFECYCLE]
    observation = [r for r in lines if r.startswith(b"layer0_intermediate_positions=")] == [OBSERVATION]
    diagnostics_absent = re.search(
        rb"runtime error:|(?:Address|UndefinedBehavior|Leak)Sanitizer:", stderr) is None
    comparison = compare_intermediates(stdout, reference)
    row = {"mode": mode, "memcheck": memcheck, "command": command, "binary_sha256": digest,
           "returncode": code, "timed_out": timed_out, "process_error": error,
           "sanitizer_environment": sanitizer_environment,
           "sanitizer_diagnostics_absent": diagnostics_absent,
           "lifecycle": lifecycle, "observation": observation, "comparison": comparison,
           "passed": code == 0 and error is None and not timed_out and lifecycle
                     and observation and diagnostics_absent and comparison["byte_exact"]}
    if memcheck:
        log = read_file_bytes(output / "memcheck.log")
        row["memcheck_log_sha256"] = sha(log)
        row["zero_device_errors_and_leaks"] = sorted(re.findall(
            rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)) == [
                (b"ERROR", b"0 errors"), (b"LEAK", b"0 bytes leaked in 0 allocations")]
        row["passed"] &= row["zero_device_errors_and_leaks"]
    return row


def main(argv=None):
    from nonzero_intermediates.compare import freeze_reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-sha256", required=True)
    parser.add_argument("--capture", nargs=2, type=Path, required=True)
    parser.add_argument("--capture-sha256", nargs=2, required=True)
    args = parser.parse_args(argv)
    require(all(re.fullmatch(r"[0-9a-f]{64}", d)
                for d in [args.build_sha256, *args.capture_sha256]), "invalid external SHA")
    require_distinct_captures(args.capture, args.capture_sha256)
    source, candidate = Path("/source"), Path("/candidate")
    output, build_root = candidate / "intermediate-gate", candidate / "build-complete"
    require(not output.exists() and not output.is_symlink(), "fresh gate root required")
    identities = []

    def read(path, digest):
        raw = bound(path, digest)
        identities.append((path, digest))
        return raw

    read(Path(__file__), sha(read_file_bytes(Path(__file__))))
    build = json.loads(read(build_root / "build.json", args.build_sha256))
    require(build["completed"] is True and [r["mode"] for r in build["rows"]]
            == ["release", "sanitized"], "two fresh source-bound builds required")
    for name, digest in build["source_sha256"].items():
        read(sequence.source_path(source, name), digest)
    for name in ("native_main.cpp", "intermediate_probe.hpp", "intermediate_probe_test.cpp"):
        require("runtime/experiments/glm_moe_dsa/layer0_runtime/" + name in build["source_sha256"],
                "missing actual intermediate build source")
    for module in (sequence, sequence.shared, sys.modules["nonzero_intermediates.compare"]):
        path = Path(module.__file__).resolve()
        read(path, sha(read_file_bytes(path)))
    original = json.loads(read(Path("/sequence/receipt.json"), sequence.WORKER_SHA))
    read(Path("/sequence/first.safetensors"), sequence.ARCHIVE_SHA)
    old_profile = original["implementation"]["worker_reference_profile"]
    extracted = json.loads(read(Path("/sequence-reference/receipt.json"), sequence.REFERENCE_SHA))
    expected = read(Path("/sequence-reference/expected.bin"), sequence.EXPECTED_SHA)
    states = sequence.freeze_reference(extracted, expected)

    captures, reports, compiler_ids = [], [], []
    for root, digest in zip(args.capture, args.capture_sha256):
        report = json.loads(read(root / "receipt.json", digest))
        producer_contract(report, old_profile)
        for name, helper_digest in report["source_sha256"].items():
            if name.startswith("/source/"):
                read(sequence.source_path(source, name[len("/source/"):]), helper_digest)
        by_position, kernels = {}, {}
        for row in report["rows"]:
            position = row["position"]
            run = row["runs"][1]
            for replay in row["runs"]:
                require([(p["role"],p["sha256"],p["byte_exact"]) for p in replay["states"]]
                        == [(p.role,p.digest,True) for p in states.frames[position].states],
                        "producer states differ from authenticated Worker")
            artifacts = {}
            for role, descriptor in run["artifacts"].items():
                artifact = descriptor["artifact"]
                require(role.replace("_", "").isalnum() and artifact["role"] == role
                        and artifact["file"] == role + ".bin", "unsafe capture artifact path")
                raw = read(root / f"position-{position}" / "observed" / (role + ".bin"),
                           artifact["sha256"])
                require(len(raw) == artifact["bytes"], "capture artifact extent differs")
                artifacts[role] = raw
            by_position[position] = artifacts
            kernels[position] = {name: {key: kernel[key] for key in ("cubin_sha256", "ptx_sha256")}
                                 for name, kernel in run["observation"]["compiled_kernels"].items()}
        captures.append(by_position)
        compiler_ids.append(kernels)
        reports.append(report)
    require(captures[0] == captures[1], "two fresh original captures differ")
    require(compiler_ids[0] == compiler_ids[1], "two fresh Norm/Query compiler artifacts differ")
    for key in ("upstream_sources", "mapped_libraries", "worker_reference_profile", "helper_pin_transitions"):
        require(reports[0][key] == reports[1][key], "fresh producer identity differs: " + key)
    reference = freeze_reference(states, captures[0])

    activation = Path("/work/prefix0-layer0-workspaces/activation.json")
    manifest = sequence.load_model_activation_manifest(activation)
    admitted = sequence.validate_model_activation(manifest).to_dict()
    require(admitted["package"]["model_index_sha256"] == sequence.MODEL_SHA
            and manifest.limits.positions >= 65, "native Package differs")
    root = json.loads(read(manifest.model_package_dir / "model.index.json", sequence.MODEL_SHA))
    require(root["plan"]["index_sha256"] == sequence.PLAN_SHA, "native Plan differs")
    read(sequence.source_path(manifest.model_package_dir, root["plan"]["relative_path"]), sequence.PLAN_SHA)
    read(activation, sha(read_file_bytes(activation)))
    read(manifest.binding_receipt, sha(read_file_bytes(manifest.binding_receipt)))
    output.mkdir()
    rows = []
    for mode, memcheck in (("release",False), ("sanitized",False), ("release",True)):
        digest = next(r["binaries"][BINARY] for r in build["rows"] if r["mode"] == mode)
        directory = output / (mode + ("-memcheck" if memcheck else ""))
        print("START", directory.name, flush=True)
        row = run_native(build_root / mode / "experiments/glm_moe_dsa/layer0_runtime" / BINARY,
                         digest, activation, directory, reference, mode=mode, memcheck=memcheck)
        rows.append(row)
        sequence.shared.oracle._atomic_json(output / "progress.json", {"completed": False, "rows": rows})
        print(json.dumps({"mode": mode, "memcheck": memcheck, "passed": row["passed"],
                          "first_divergence": row["comparison"]["first_divergence"]}), flush=True)
        require(row["passed"], "companion gate failed; actual output retained")
    for path, digest in identities:
        bound(path, digest)
    require(sequence.validate_model_activation(sequence.load_model_activation_manifest(activation)).to_dict()
            == admitted, "native Package/Binding changed")
    report = {"schema_version": 1, "kind": "main-real-package-layer0-nonzero-intermediate-gate",
              "completed": True, "rows": rows, "build_sha256": args.build_sha256,
              "producer_receipt_sha256": args.capture_sha256, "compiler_artifacts": compiler_ids[0],
              "sequence_reference_sha256": sequence.REFERENCE_SHA,
              "worker_reference_sha256": sequence.WORKER_SHA, "worker_archive_sha256": sequence.ARCHIVE_SHA,
              "model_index_sha256": sequence.MODEL_SHA, "plan_sha256": sequence.PLAN_SHA,
              "same_numerical_profile": True, "two_fresh_original_captures_byte_exact": True,
              "native_consecutive_supplied_tokens": True, "reference_tensors_uploaded": False,
              "intermediate_positions": [1,63,64], "steps_per_process": 260,
              "first_divergence_order": "output packing order, not earliest CUDA operation",
              "logits_padding": "diagnostic zeros; not upstream numerical domain",
              "producer_negative_gates_complete": False, "n_gt_k_qualified": False,
              "position127_qualified": False, "layer3_qualified": False, "layer6_qualified": False,
              "full_model_qualified": False, "generated_tokens": False,
              "full_online_purity_trace_qualified": False, "full_memory_ledger_qualified": False}
    sequence.publish_sequence_review(output, report)


if __name__ == "__main__":
    main()
