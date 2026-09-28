"""Main-only producer-negative gate; original references never become child input."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent),
                str(Path(__file__).resolve().parent.parent / "layer0_runtime")]
import run_sequence as sequence
from nonzero_intermediates import compare
from nonzero_intermediates import qualify as positive
from nonzero_intermediates.negative_compare import compare_negative
from run_probe import bound, read_file_bytes, require, sha

from mirage.errors import MirageError

BINARY = "mirage_glm_moe_dsa_layer0_producer_negative"
CASES = ("control", "selector_short_length", "sparse_short_length", "future_selected_id",
         "out_of_range_selected_id", "swapped_mla_pages")
AUDIT_BYTES = 184320


def verify_ctest(path, digest):
    """Admit actual per-test JUnit records from the source-bound build."""
    raw = bound(path, digest)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as failure:
        raise ValueError("invalid CTest JUnit") from failure
    require(root.tag == "testsuite" and root.get("tests") == "44"
            and all(root.get(key, "0") == "0" for key in ("failures", "errors", "skipped", "disabled")),
            "failed or incompatible CTest suite")
    cases = list(root.iter("testcase"))
    names = [case.get("name") for case in cases]
    require(len(cases) == len(root.findall("testcase")) == 44 and len(set(names)) == 44
            and all(type(name) is str and name for name in names)
            and all(case.get("status") == "run" and not any(case.find(key) is not None
                    for key in ("failure", "error", "skipped")) for case in cases),
            "44 unique actually-run successful CTests required")
    require({"mirage_glm_moe_dsa_layer0_producer_negative_test",
             "mirage_glm_moe_dsa_layer0_producer_negative_adversarial_test"}.issubset(names),
            "both new producer host tests required")
    bound(path, digest)
    return {"passed": True, "test_count": 44, "test_names": names, "sha256": digest}


def _json(raw):
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def constant(value):
        raise ValueError("nonfinite JSON constant: " + value)

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def _markers(stderr, case):
    stopped = case == "out_of_range_selected_id"
    expected = {
        "case": case, "position": 64, "injections": 0 if case == "control" else 1,
        "selector_calls": 65, "sparse_calls": 64 if stopped else 65,
        "selector_at_fault": 1, "sparse_at_fault": 0 if stopped else 1,
        "selector_position": 63 if case == "selector_short_length" else 64,
        "sparse_position": 0 if stopped else 63 if case == "sparse_short_length" else 64,
        "audit_parts": 7 if stopped else 15, "audit_bytes": AUDIT_BYTES,
        "preconsumer_rejected": stopped, "session_poisoned": stopped,
        "failed_steps": 1 if stopped else 0, "producer_pointer_matched": True,
        "production_device_guard": False, "diagnostic_device_bytes": 83968,
    }
    lines = stderr.splitlines()
    rows = [line[len(b"producer_negative="):] for line in lines if line.startswith(b"producer_negative=")]
    marker, error = None, None
    try:
        require(len(rows) == 1, "one producer marker required")
        marker = _json(rows[0])
    except (RuntimeError, ValueError, UnicodeError) as failure:
        error = str(failure)
    fields_match = (type(marker) is dict and marker.keys() == expected.keys()
                    and all(type(marker[key]) is type(value) and marker[key] == value for key, value in expected.items()))
    expected_lines = {
        b"whole_plan_steps=": f"whole_plan_steps={64 if stopped else 65} reset_replays=0 sessions=1 platform_resources_retired=true".encode(),
        b"layer0_intermediate_positions=": b"layer0_intermediate_positions=1,63,64 sequence_positions=65 caller_event_drained=true",
        b"producer_negative_resources_retired=": b"producer_negative_resources_retired=true caller_event_drained=true",
    }
    checks = {prefix.decode().rstrip("="): [line for line in lines if line.startswith(prefix)] == [wanted]
              for prefix, wanted in expected_lines.items()}
    checks["producer_fields"] = fields_match and error is None
    return {"passed": all(checks.values()), "checks": checks, "actual": marker,
            "parse_error": error, "successful_steps": 64 if stopped else 65,
            "experimental_preconsumer_guard_only": stopped}


def _fresh_directory(path):
    require(path.is_absolute() and ".." not in path.parts, "absolute artifact directory required")
    require(not any(part.is_symlink() for part in (path, *path.parents)), "symlink artifact path rejected")
    path.mkdir(mode=0o700)


def _write(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _audit(raw, wire, reference, case):
    require(len(raw) == AUDIT_BYTES, "complete native producer audit required")
    parts = {p.role: p for p in reference.frames[64].states}

    def expected(role):
        part = parts[role]
        return reference.expected[part.output_offset:part.output_offset + part.size]

    selector, consumer, cache, submitted = raw[:8192], raw[8192:16384], raw[16384:100352], raw[100352:]
    expected_selector = expected("topk")
    if case == "selector_short_length":
        expected_selector = expected_selector[:256] + b"\xff" * 4 + expected_selector[260:]
    ids_part, cache_part = parts["topk"], parts["model.layers.0.self_attn.attn"]
    stopped = case == "out_of_range_selected_id"
    expected_consumer = wire[-8192:] if stopped else wire[ids_part.output_offset:ids_part.output_offset + 8192]
    expected_cache = expected("model.layers.0.self_attn.attn")
    expected_submitted = (bytes(83968) if stopped else cache[41984:] + cache[:41984]
                          if case == "swapped_mla_pages" else cache)
    checks = {"selector_ids": selector == expected_selector,
              "consumer_ids": consumer == expected_consumer,
              "input_cache": cache == expected("model.layers.0.self_attn.attn"),
              "submitted_cache": submitted == expected_submitted}
    if not stopped:
        checks["cache_matches_actual_frame"] = cache == wire[cache_part.output_offset:cache_part.output_offset + 83968]
    if case == "swapped_mla_pages":
        checks["swap_changes_submitted_bytes"] = submitted != cache
    values = (("selector_ids", selector, expected_selector), ("consumer_ids", consumer, expected_consumer),
              ("input_cache", cache, expected_cache), ("submitted_cache", submitted, expected_submitted))
    return {"passed": all(checks.values()), "checks": checks, "bytes": len(raw), "sha256": sha(raw),
            "page_table_qualified": False, "raw_file_offset": len(wire),
            "parts": [{"role": role, "offset": offset, "bytes": len(value), "sha256": sha(value),
                       "expected_sha256": sha(wanted), "byte_exact": value == wanted,
                       "page_sha256": [sha(value[:41984]), sha(value[41984:])] if len(value) == 83968 else []}
                      for offset, (role, value, wanted) in zip((0,8192,16384,100352), values)]}


def run_case(binary, digest, activation, output, reference, *, case, mode, memcheck, timeout=1200,
             memcheck_binary=Path("/old-sanitizer/compute-sanitizer")):
    """Private external-process/file seam; fake host children are not CUDA proof."""
    require(type(case) is str and case in CASES and type(mode) is str and mode in ("release", "sanitized")
            and type(memcheck) is bool and (not memcheck or mode == "release"),
            "unsupported qualification row")
    require(type(timeout) in (int, float) and 0 < timeout <= 1200, "invalid child timeout")
    bound(binary, digest)
    _fresh_directory(output)
    command = [str(binary), str(activation), case]
    memcheck_sha256 = None
    if memcheck:
        memcheck_sha256 = sha(read_file_bytes(memcheck_binary))
        command = [str(memcheck_binary), "--tool", "memcheck", "--padding", "128",
                   "--leak-check", "full", "--error-exitcode", "99", "--log-file",
                   str(output / "memcheck.log"), *command]
    environment = {**os.environ, "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
                   "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
    stdout, stderr, returncode, timed_out, process_error = b"", b"", -1, False, None
    interruption = None
    try:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, start_new_session=True, env=environment)
        try:
            stdout, stderr = child.communicate(timeout=timeout)
        except BaseException as failure:  # noqa: BLE001 -- drain the process group, then re-raise non-timeouts.
            timed_out = isinstance(failure, subprocess.TimeoutExpired)
            process_error = "native process timed out" if timed_out else str(failure)
            interruption = None if timed_out else failure
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                stdout, stderr = child.communicate(timeout=30)
            except subprocess.TimeoutExpired as cleanup:
                process_error += "; process-group drain timed out"
                stdout = cleanup.stdout or getattr(failure, "stdout", None) or b""
                stderr = cleanup.stderr or getattr(failure, "stderr", None) or b""
        returncode = child.returncode
    except OSError as failure:
        process_error = str(failure)
    _write(output / "native.bin", stdout)
    _write(output / "stderr.log", stderr)
    if interruption is not None:
        raise interruption
    bound(binary, digest)
    wire, trailer = stdout[:-AUDIT_BYTES], stdout[-AUDIT_BYTES:]
    comparison, audit, comparison_error = {"passed": False, "first_divergence": None}, {"passed": False}, None
    try:
        comparison = compare_negative(case, wire, reference)
        audit = _audit(trailer, wire, reference, case)
    except (ValueError, RuntimeError) as failure:
        comparison_error = str(failure)
    markers = _markers(stderr, case)
    diagnostics_absent = re.search(rb"runtime error:|(?:Address|UndefinedBehavior|Leak)Sanitizer:", stderr) is None
    row = {"case": case, "mode": mode, "memcheck": memcheck, "command": command,
            "binary_sha256": digest, "returncode": returncode,
            "timed_out": timed_out, "process_error": process_error,
            "output_directory": str(output), "raw_bytes": len(stdout), "raw_sha256": sha(stdout),
            "stderr_sha256": sha(stderr),
            "comparison": comparison, "audit": audit, "markers": markers, "comparison_error": comparison_error,
            "sanitizer_diagnostics_absent": diagnostics_absent,
            "sanitizer_environment": {key: environment[key] for key in ("ASAN_OPTIONS", "UBSAN_OPTIONS")},
            "passed": returncode == 0 and not timed_out and process_error is None and diagnostics_absent
                      and comparison["passed"] and audit["passed"] and markers["passed"]}
    if memcheck:
        row.update(memcheck_binary_sha256=memcheck_sha256, zero_device_errors_and_leaks=False)
        bound(memcheck_binary, memcheck_sha256)
        try:
            log = read_file_bytes(output / "memcheck.log")
            _write(output / "memcheck-retained.log", log)
            row["memcheck_log_sha256"] = sha(log)
            row["zero_device_errors_and_leaks"] = sorted(re.findall(
                rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)) == [
                    (b"ERROR", b"0 errors"), (b"LEAK", b"0 bytes leaked in 0 allocations")]
        except (OSError, MirageError) as failure:
            row["memcheck_log_error"] = str(failure)
        row["passed"] &= row["zero_device_errors_and_leaks"]
    return row


def publish_negative_review(output, report):
    """Publish only the complete matrix with retained, still-bound raw evidence."""
    rows = report["rows"]
    require(report["completed"] is True and report["source_and_artifact_identities_rechecked"] is True
            and report["package_binding_rechecked"] is True and report["producer_negative_gates_complete"] is True
            and report["production_device_guard_qualified"] is False and report["reference_tensors_uploaded"] is False,
            "incomplete identity/scope gate")
    require([(r["mode"], r["memcheck"], r["case"]) for r in rows]
            == [(mode, checked, case) for mode, checked in (("release", False), ("sanitized", False), ("release", True))
                for case in CASES], "all 18 distinct qualification rows required")
    for row in rows:
        require(row["passed"] is True and type(row["returncode"]) is int and row["returncode"] == 0
                and row["timed_out"] is False and row["process_error"] is None
                and row["comparison_error"] is None and row["sanitizer_diagnostics_absent"] is True,
                "failed native row cannot be published")
        require(all(row[key]["passed"] is True and row[key]["checks"]
                    and all(value is True for value in row[key]["checks"].values())
                    for key in ("comparison", "audit", "markers")), "failed row subgate")
        directory = Path(row["output_directory"])
        require(directory.parent == output and not directory.is_symlink(), "row artifacts escape gate root")
        raw = bound(directory / "native.bin", row["raw_sha256"])
        require(len(raw) == row["raw_bytes"] and sha(raw[:-AUDIT_BYTES]) == row["comparison"]["sha256"]
                and sha(raw[-AUDIT_BYTES:]) == row["audit"]["sha256"], "wire/audit evidence closure differs")
        stderr = bound(directory / "stderr.log", row["stderr_sha256"])
        require(_markers(stderr, row["case"]) == row["markers"], "retained native markers differ")
        if row["memcheck"]:
            require(row["zero_device_errors_and_leaks"] is True, "clean memcheck required")
            bound(directory / "memcheck.log", row["memcheck_log_sha256"])
            bound(directory / "memcheck-retained.log", row["memcheck_log_sha256"])
    sequence.shared.publish_review(output, report)


def _qualify(args):
    source, output, build_root = Path("/source"), args.output_dir, args.build_root
    identities = []

    def read(path, digest):
        require(type(digest) is str and re.fullmatch(r"[0-9a-f]{64}", digest), "invalid artifact SHA")
        raw = bound(path, digest)
        identities.append((path, digest))
        return raw

    positive.require_distinct_captures(args.capture, args.capture_sha256)
    build = _json(read(build_root / "build.json", args.build_sha256))
    require(build["schema_version"] == 1 and build["kind"] == "layer0-intermediate-probe-build"
            and build["completed"] is True and build["numerical_gate_passed"] is False
            and [r["mode"] for r in build["rows"]] == ["release", "sanitized"],
            "two fresh source-bound builds required")
    for name, digest in build["source_sha256"].items():
        read(sequence.source_path(source, name), digest)
    required = {"runtime/CMakeLists.txt", "src/mirage/io_reader.py"}
    required.update("runtime/experiments/glm_moe_dsa/layer0_runtime/" + name for name in (
        "CMakeLists.txt", "native_main.cpp", "intermediate_probe.hpp", "intermediate_probe_test.cpp",
        "producer_negative.hpp", "producer_negative_test.cpp", "producer_negative_adversarial_test.cpp",
        "state_probe.hpp", "build_probe.py", "run_sequence.py", "run_probe.py"))
    required.update("runtime/experiments/glm_moe_dsa/nonzero_intermediates/" + name for name in (
        "qualify_negatives.py", "test_qualify_negatives.py", "negative_compare.py", "test_negative_compare.py",
        "compare.py", "qualify.py", "capture.py"))
    require(required <= build["source_sha256"].keys(), "missing actual producer-negative build source")
    for module in (sys.modules[__name__], sequence, sequence.shared, compare, positive,
                   sys.modules["nonzero_intermediates.negative_compare"]):
        path = Path(module.__file__).resolve()
        name = str(path.relative_to(source))
        require(name in build["source_sha256"], "loaded gate module not source-bound")
        read(path, build["source_sha256"][name])
    log_root = Path(build["log_root"])
    require(log_root.is_relative_to(build_root) and ".." not in log_root.parts,
            "build log root escapes bound build")
    ctests = []
    for row in build["rows"]:
        path = log_root / (row["mode"] + "-ctest.xml")
        require(row["ctest_junit_path"] == str(path), "CTest path differs")
        command = row["commands"][2]
        require(command[1:] == ["--test-dir", str(build_root / row["mode"]), "--output-on-failure",
                               "--no-tests=error", "--output-junit", str(path)], "CTest command differs")
        read(path, row["ctest_junit_sha256"])
        ctests.append({"mode": row["mode"], "path": str(path), **verify_ctest(path, row["ctest_junit_sha256"])})
        read(build_root / row["mode"] / "experiments/glm_moe_dsa/layer0_runtime" / BINARY,
             row["binaries"][BINARY])
    original = _json(read(Path("/sequence/receipt.json"), sequence.WORKER_SHA))
    read(Path("/sequence/first.safetensors"), sequence.ARCHIVE_SHA)
    old_profile = original["implementation"]["worker_reference_profile"]
    extracted = _json(read(Path("/sequence-reference/receipt.json"), sequence.REFERENCE_SHA))
    states = sequence.freeze_reference(extracted, read(Path("/sequence-reference/expected.bin"), sequence.EXPECTED_SHA))
    captures, reports, compiler_ids = [], [], []
    for root, digest in zip(args.capture, args.capture_sha256):
        report = _json(read(root / "receipt.json", digest))
        positive.producer_contract(report, old_profile)
        for name, helper_digest in report["source_sha256"].items():
            if name.startswith("/source/"):
                read(sequence.source_path(source, name[len("/source/"):]), helper_digest)
        by_position, kernels = {}, {}
        for row in report["rows"]:
            position, run = row["position"], row["runs"][1]
            for replay in row["runs"]:
                require([(p["role"], p["sha256"], p["byte_exact"]) for p in replay["states"]]
                        == [(p.role, p.digest, True) for p in states.frames[position].states],
                        "producer states differ from authenticated Worker")
            artifacts = {}
            for role, descriptor in run["artifacts"].items():
                artifact = descriptor["artifact"]
                require(role.replace("_", "").isalnum() and artifact["role"] == role
                        and artifact["file"] == role + ".bin", "unsafe capture artifact path")
                raw = read(root / f"position-{position}" / "observed" / (role + ".bin"), artifact["sha256"])
                require(len(raw) == artifact["bytes"], "capture artifact extent differs")
                artifacts[role] = raw
            by_position[position] = artifacts
            kernels[position] = {name: {key: kernel[key] for key in ("cubin_sha256", "ptx_sha256")}
                                 for name, kernel in run["observation"]["compiled_kernels"].items()}
        captures.append(by_position)
        compiler_ids.append(kernels)
        reports.append(report)
    require(captures[0] == captures[1] and compiler_ids[0] == compiler_ids[1],
            "two fresh original captures/compiler artifacts differ")
    for key in ("upstream_sources", "mapped_libraries", "worker_reference_profile", "helper_pin_transitions"):
        require(reports[0][key] == reports[1][key], "fresh producer identity differs: " + key)
    reference = compare.freeze_reference(states, captures[0])
    require(compare_negative("control", reference.expected, reference)["passed"], "invalid original reference")
    activation = Path("/work/prefix0-layer0-workspaces/activation.json")
    read(activation, sha(read_file_bytes(activation)))
    manifest = sequence.load_model_activation_manifest(activation)
    read(manifest.binding_receipt, sha(read_file_bytes(manifest.binding_receipt)))
    admitted = sequence.validate_model_activation(manifest).to_dict()
    require(admitted["package"]["model_index_sha256"] == sequence.MODEL_SHA
            and manifest.limits.positions >= 65, "native Package differs")
    root = _json(read(manifest.model_package_dir / "model.index.json", sequence.MODEL_SHA))
    require(root["plan"]["index_sha256"] == sequence.PLAN_SHA, "native Plan differs")
    read(sequence.source_path(manifest.model_package_dir, root["plan"]["relative_path"]), sequence.PLAN_SHA)
    rows = []
    for mode, memcheck in (("release", False), ("sanitized", False), ("release", True)):
        digest = next(r["binaries"][BINARY] for r in build["rows"] if r["mode"] == mode)
        for case in CASES:
            directory = output / (mode + ("-memcheck" if memcheck else "") + "-" + case)
            print("START", directory.name, flush=True)
            row = run_case(build_root / mode / "experiments/glm_moe_dsa/layer0_runtime" / BINARY,
                           digest, activation, directory, reference, mode=mode, memcheck=memcheck, case=case)
            rows.append(row)
            sequence.shared.oracle._atomic_json(output / "progress.json", {"completed": False, "rows": rows})
            print(json.dumps({"mode": mode, "memcheck": memcheck, "case": case, "passed": row["passed"],
                              "first_divergence": row["comparison"].get("first_divergence")}), flush=True)
            require(row["passed"], "producer-negative gate failed; actual output retained")
    for path, digest in identities:
        bound(path, digest)
    require(sequence.validate_model_activation(sequence.load_model_activation_manifest(activation)).to_dict()
            == admitted, "native Package/Binding changed")
    report = {"schema_version": 1, "kind": "main-real-package-layer0-producer-negative-gate",
              "completed": True, "rows": rows, "build_sha256": args.build_sha256, "ctests": ctests,
              "source_and_artifact_identities_rechecked": True, "package_binding_rechecked": True,
              "identity_sha256": {str(path): digest for path, digest in identities},
              "producer_receipt_sha256": args.capture_sha256, "compiler_artifacts": compiler_ids[0],
              "sequence_reference_sha256": sequence.REFERENCE_SHA, "worker_reference_sha256": sequence.WORKER_SHA,
              "worker_archive_sha256": sequence.ARCHIVE_SHA, "model_index_sha256": sequence.MODEL_SHA,
              "plan_sha256": sequence.PLAN_SHA, "same_numerical_profile": True,
              "two_fresh_original_captures_byte_exact": True, "reference_tensors_uploaded": False,
              "native_consecutive_supplied_tokens": True, "sessions_per_process": 1, "reset_replays": 0,
              "first_divergence_order": "output packing order, not earliest CUDA operation",
              "producer_negative_gates_complete": True, "production_device_guard_qualified": False,
              "experimental_preconsumer_guard_only": True, "page_table_qualified": False,
              "n_gt_k_qualified": False, "position127_qualified": False, "layer3_qualified": False,
              "layer6_qualified": False, "full_model_qualified": False, "generated_tokens": False,
              "full_online_purity_trace_qualified": False, "full_memory_ledger_qualified": False}
    publish_negative_review(output, report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--build-sha256", required=True)
    parser.add_argument("--capture", nargs=2, type=Path, required=True)
    parser.add_argument("--capture-sha256", nargs=2, required=True)
    args = parser.parse_args(argv)
    _fresh_directory(args.output_dir)
    try:
        require(args.build_root.is_absolute() and ".." not in args.build_root.parts, "absolute build root required")
        require(all(type(d) is str and re.fullmatch(r"[0-9a-f]{64}", d)
                    for d in [args.build_sha256, *args.capture_sha256]), "invalid external SHA")
        _qualify(args)
    except BaseException as failure:
        sequence.shared.oracle._atomic_json(args.output_dir / "failed.json",
            {"completed": False, "passed": False, "error_type": type(failure).__name__, "error": str(failure)})
        raise


if __name__ == "__main__":
    main()
