"""Main native state gate; expected bytes are never child inputs."""
import argparse
import copy
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path[:0] = ["/source/src", "/source/runtime/experiments/glm_moe_dsa"]
import verify_resident_operand_oracle as oracle
from export_causal_routes import aot

from mirage.io_reader import read_file_bytes
from mirage.model_activation import (
    load_model_activation_manifest,
    validate_model_activation,
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(ok, label):
    if not ok:
        raise RuntimeError(label)


def bound(path, digest):
    raw = read_file_bytes(path)
    require(sha(raw) == digest, "artifact SHA differs: " + str(path))
    return raw


def publish_review(output, report):
    # Only accepted/review.json is final. A parent fsync failure must not leave
    # a completed final record; reuse the already-qualified directory publisher.
    staging = Path(tempfile.mkdtemp(prefix=".approval-", dir=output))
    try:
        oracle._atomic_json(staging / "review.json", report)
        aot.publish_staging_directory(staging, output / "accepted")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-sha256", required=True)
    args = parser.parse_args()
    candidate, work = Path("/candidate"), Path("/work")
    output = candidate / "native-gate"
    require(not output.exists(), "fresh native gate root required")
    build_raw = bound(candidate / "build-complete/build.json", args.build_sha256)
    build = json.loads(build_raw)
    require(build["completed"] and [r["mode"] for r in build["rows"]] == ["release", "sanitized"],
            "two completed builds required")
    for path, digest in build["source_sha256"].items():
        require(not Path(path).is_absolute() and ".." not in Path(path).parts, "invalid build source path")
        bound(Path("/source") / path, digest)
    root_sha = "7a46f36fa0e301e01cdd040be5172e744e469474040abc5c0e5f8422419fb2c5"
    activation = work / "prefix0-layer0-workspaces/activation.json"
    admitted = validate_model_activation(load_model_activation_manifest(activation)).to_dict()
    require(admitted["package"]["model_index_sha256"] == root_sha, "actual Package differs")
    prior = bound(work / "layer0-package-native-gate/review.json",
                  "509f3cb98c0ade38d7d0c9d3ddeec43c5052836d308c2765e51e05003f8d605e")
    expected_public = bound(work / "layer0-package-native-gate/release/native.bin",
                            "d6e2734f01ac0614c1963fbb631740262c14e08f7f0fb294f0b6a60a01b85209")
    require(len(expected_public) == 322056, "public output extent differs")
    extracted_raw = bound(candidate / "reference/receipt.json",
                          "fa85755002e3b3176e890f4f8f42faffb29ed84ab6df8cdb16e4e595de77fdb8")
    extracted = json.loads(extracted_raw)
    expected_state = bound(candidate / "reference/expected.bin",
                           "d7b847e5462be755dc8661f07a1f584e81d2ae4a6a957caa91444158b132a499")
    require(len(expected_state) == 145920 and extracted["native_input_authorized"] is False,
            "state reference contract differs")
    worker_raw = bound(Path("/sequence/receipt.json"),
                       "52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64")
    proof_raw = bound(work / "prefix0-layer0-workspaces-oracle/resident-oracle.json",
                      "467aaa1237d79789c05e08a56ecaeb6379005aebf5bedf4aed1b7c65e80bee60")
    old_profile = json.loads(worker_raw)["implementation"]["worker_reference_profile"]
    current_profile = json.loads(proof_raw)["implementation"]["worker_reference_profile"]
    reconciled = copy.deepcopy(old_profile)
    helpers = reconciled["sources"]["helper_source_sha256"]
    old_helper = "614829fda3288c179183ea997c7c3f4759716987c67681bfe72e7e233e91885b"
    new_helper = "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380"
    require(helpers["aot_freeze_support"] == old_helper, "frozen helper source differs")
    helpers["aot_freeze_support"] = new_helper
    require(reconciled == current_profile, "reference differs beyond the recorded offline helper update")
    output.mkdir()
    rows = []
    for mode, observed, memcheck in (("release", False, False), ("sanitized", False, False),
                                     ("release", True, False), ("sanitized", True, False),
                                     ("release", True, True)):
        name = "mirage_glm_moe_dsa_layer0_" + ("state_probe" if observed else "native")
        binary = candidate / "build-complete" / mode / "experiments/glm_moe_dsa/layer0_runtime" / name
        digest = next(r for r in build["rows"] if r["mode"] == mode)["binaries"][name]
        bound(binary, digest)
        directory = output / (mode + ("-observed" if observed else "-plain") + ("-memcheck" if memcheck else ""))
        directory.mkdir()
        command = [str(binary), str(activation)]
        if memcheck:
            command = ["/old-sanitizer/compute-sanitizer", "--tool", "memcheck", "--padding", "128",
                       "--leak-check", "full", "--error-exitcode", "99", "--log-file",
                       str(directory / "memcheck.log"), *command]
        print("START", directory.name, flush=True)
        child = subprocess.run(command, input=b"", capture_output=True, timeout=600, check=False)
        (directory / "native.bin").write_bytes(child.stdout)
        (directory / "stderr.log").write_bytes(child.stderr)
        bound(binary, digest)
        expected = expected_public + (expected_state if observed else b"")
        comparisons = {}
        for part in extracted["states"] if observed else []:
            start = 322056 + part["output_offset"]
            actual = child.stdout[start:start+part["bytes"]]
            comparisons[part["role"]] = {
                "bytes": len(actual), "sha256": sha(actual), "expected_sha256": part["sha256"],
                "byte_exact": len(actual) == part["bytes"] and sha(actual) == part["sha256"]}
        lifecycle = b"whole_plan_steps=4 reset_replays=2 sessions=2 platform_resources_retired=true" in child.stderr
        row = {"mode": mode, "observed": observed, "memcheck": memcheck, "command": command,
               "binary_sha256": digest, "returncode": child.returncode, "bytes": len(child.stdout),
               "sha256": sha(child.stdout), "public_outputs_byte_exact": child.stdout[:322056] == expected_public,
               "state_comparisons": comparisons, "lifecycle": lifecycle,
               "passed": child.returncode == 0 and lifecycle and child.stdout == expected}
        if observed:
            row["passed"] &= b"layer0_state_bytes=145920 state_copies_per_step=6 caller_event_drained=true" in child.stderr
        if memcheck:
            log = read_file_bytes(directory / "memcheck.log")
            row["memcheck_log_sha256"] = sha(log)
            row["zero_device_errors_and_leaks"] = sorted(re.findall(
                rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)) == [
                    (b"ERROR", b"0 errors"), (b"LEAK", b"0 bytes leaked in 0 allocations")]
            row["passed"] &= row["zero_device_errors_and_leaks"]
        rows.append(row)
        oracle._atomic_json(output / "progress.json", {"completed": False, "rows": rows})
        print(json.dumps(row), flush=True)
        require(row["passed"], "native state gate failed; raw output retained")
    report = {"schema_version": 1, "kind": "main-real-package-layer0-state-gate", "completed": True,
              "model_index_sha256": root_sha, "plan_sha256": "16105dc933667b84cc36a1ff348f2f99f79f0a4e6187db4f9c1ddcc159aac6e6",
              "build_sha256": sha(build_raw), "previous_public_gate_sha256": sha(prior),
              "state_reference_sha256": sha(extracted_raw), "worker_reference_sha256": sha(worker_raw),
              "same_numerical_profile": True, "offline_helper_only_transition": [old_helper, new_helper],
              "rows": rows, "only_uploaded_inputs": {"token_id": 42, "position": 0},
              "reference_tensors_uploaded": False, "position0_internal_state_qualified": True,
              "p6_complete": False, "nonzero_positions_qualified": False, "full_model_qualified": False,
              "concurrent_probe_qualified": False, "full_online_purity_trace_qualified": False,
              "full_memory_ledger_qualified": False,
              "scope": "single sequential caller; four complete position0 steps per process; prefix head diagnostic only",
              "gate_source_sha256": sha(read_file_bytes(Path(__file__)))}
    publish_review(output, report)


if __name__ == "__main__":
    main()
