"""Recheck the fixed 12 native cases locally; stdout JSON, no CUDA execution."""

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "runtime/backends/glm_moe_dsa_resident/q_b/tools"))
import verify_native_probe as gate

same, sha, aot = gate._same, gate.comparison.digest, gate.capture.aot
SOURCE_MAP = "c8db547f1ef94096eef29b05efe0cd8b8e98da7269d5173bdab2eed231d8716b"
EMBEDDED = "c2ff3bec2c3f7742b468e388d1bce614342c4b3e6ae4ccaf05a27ce14244cd97"
MEMCHECK = "be43266a7d902f3876c503fc344bb7ca8b0dc750da7ca06ce64389b6b8a019db"
MEASUREMENTS = {
    (1, "q_b"): gate.MEASUREMENT_SHA256,
    (1, "indexer_q_b"): gate.INDEXER_MEASUREMENT_SHA256,
    (2, "q_b"): gate.M2_MEASUREMENT_SHA256,
    (2, "indexer_q_b"): gate.M2_INDEXER_MEASUREMENT_SHA256,
}


def raw(path):
    return gate.capture.read_regular(path, 128 * 1024**2)


def document(path, expected_sha=None):
    payload = raw(path)
    if expected_sha is not None:
        same(sha(payload), expected_sha, str(path) + " SHA")
    return json.loads(payload)


def exact(observed, expected, label):
    same(observed == expected, True, label)


def clean_memcheck(log):
    exact(sorted(re.findall(rb"(?m)^========= (ERROR|LEAK) SUMMARY: (.*)$", log)),
         [(b"ERROR", b"0 errors"), (b"LEAK", b"0 bytes leaked in 0 allocations")],
         "unique zero-error/zero-leak summaries")


def reference(base, tokens, operation):
    root = (base / "reference-m1" / operation if tokens == 1 else
            HERE / "q-b-measurement" / (operation + "-a"))
    measured = document(root / "measurement.json", MEASUREMENTS[tokens, operation])
    same(measured["expected_model_root_sha256"], gate.MODEL_ROOT_SHA256, "reference Package root")
    same(measured["package_verification"]["model_index_sha256"], gate.MODEL_ROOT_SHA256,
         "reference complete Package verification root")
    output = "index_q" if operation == "indexer_q_b" else "q_output"
    payloads = {}
    for role in ("input_fp8", "candidate_input_scale", "oracle_input_scale", output):
        row = measured["raw_artifacts"][role]
        same(row["file"], role + ".bin", "reference artifact path")
        payloads[role] = value = raw(root / row["file"])
        same([len(value), sha(value)], [row["bytes"], row["sha256"]], "reference " + role)
    exact(payloads["candidate_input_scale"],
          gate.capture.prepare_candidate_scale(payloads["oracle_input_scale"], tokens),
          "complete candidate scale including zero padding")
    expected = payloads["input_fp8"] + payloads["candidate_input_scale"] + payloads[output]
    return measured, payloads, expected


def builds_and_embedding(base, sources, measured):
    # Reuse existing complete source/header/attestation checks; no new build parser.
    builds = gate._build_artifacts(base / "release-a", measured, sources, tokens=2)
    embedded = document(base / "embedded-cubin-recheck.json", EMBEDDED)
    same(sorted(embedded), ["release-a", "sanitized"], "both native ELF identities")
    for variant, evidence in embedded.items():
        binary = raw(base / variant / "mirage_glm_moe_dsa_q_b_native_probe")
        same(sha(binary), evidence["elf_sha256"], variant + " actual ELF")
        same(sorted(evidence["modules"]), sorted(builds), variant + " all four cubins")
        for name, build in builds.items():
            attestation = raw(base / variant / ("q_b_" + name + "_build.json"))
            same([sha(attestation), json.loads(attestation)],
                 [build["attestation_sha256"], build["attestation"]], variant + " build " + name)
            cubin = raw(base / "release-a" / ("q_b_" + name + ".cubin"))
            record = evidence["modules"][name]
            same([len(cubin), sha(cubin)], [record["bytes"], record["sha256"]], "actual cubin " + name)
            same([len(cubin), sha(cubin)],
                 [build["attestation"]["cubin_bytes"], build["attestation"]["cubin_sha256"]],
                 "build/cubin closure " + name)
            same(binary.count(cubin), record["whole_file_occurrences"], "actual ELF cubin occurrences")
            # Section attribution is Main's frozen evidence, NOT reparsed here.
            same(record["allocated_section_occurrences"], 1, "reused allocated-section attribution")
    return builds, embedded


def case(base, tokens, operation, mode, sources, builds, embedded, ref, input_digests):
    label = f"m{tokens}-{operation}-{mode}"
    root = base / label
    measured, payloads, expected_bytes = ref
    native = raw(root / "native.bin")
    exact(native, expected_bytes, label + " complete native bytes, including M1 output")
    computed = gate.check_result(native, payloads, indexer=operation == "indexer_q_b", tokens=tokens)
    same(document(root / "comparison.json"), computed, label + " recomputed complete comparison")
    exact(raw(root / "stderr.log"), b"", label + " clean native/sanitizer stderr")
    receipt = document(root / "receipt.json")
    input_digest = receipt["input_sha256"]
    same(bool(re.fullmatch(r"[0-9a-f]{64}", input_digest)), True, "declared input digest")
    key = (tokens, operation)
    same(input_digest, input_digests.setdefault(key, input_digest), "input identity across modes")
    memcheck = mode == "memcheck"
    sanitizer = None
    if memcheck:
        log = raw(root / "memcheck.log")
        clean_memcheck(log)
        same(sha(log), MEMCHECK, label + " complete memcheck log")
        sanitizer = {"resolved_tool": "/opt/compute-sanitizer/compute-sanitizer",
                     "tool_sha256": "7a7fcdefb67042731daf021478176f4919e1843d0b10cb697af28a7d8a3d108b",
                     "padding_bytes": 128, "log_sha256": sha(log)}
    variant = "sanitized" if mode == "sanitized" else "release-a"
    expected = {
        **computed, "schema_version": 1, "measurement_sha256": MEASUREMENTS[key],
        "tokens": tokens, "descriptor_capacity": tokens,
        "package": measured["package_verification"], "package_operands": measured["package_reads"],
        "input_artifacts": measured["raw_artifacts"],
        "input_bytes": tokens * 4096 + (8454144 if operation == "indexer_q_b" else 33816576),
        "input_sha256": input_digest, "expected_outputs_uploaded": False,
        "oracle_weight_copies_uploaded": False, "probe_sha256": embedded[variant]["elf_sha256"],
        "source_sha256": sources, "build_artifacts": {
            name: build for name, build in builds.items() if tokens == 2 or name in ("gemm", "quant")},
        "build_command_observed": False, "embedded_cubin_linkage_verified_by_this_tool": False,
        "reference_worker_profile": measured["worker_reference_profile"],
        "norm_input_binding": measured["norm_input_binding"],
        "oracle_scale_span_bytes": 48 + tokens * 4, "native_scale_storage_bytes": 64,
        "native_scale_padding_bytes": (4 - tokens) * 16, "oracle_scale_storage_modified": False,
        "workspace_bytes": tokens * 2048 + 64, "guard_bytes": 256,
        "allocation_modes": ["guarded", "exact-sized"], "instances": 2, "streams": 1,
        "plugin_launches": 100, "readonly_allocations_exact_size": True, "readonly_full_readback": True,
        "full_layer_qualified": False, "model_runtime_qualified": False, "unhooked_chain": False,
        "launch_allocation_trace": False, "device_memcheck": memcheck, "compute_sanitizer": sanitizer,
        "scope": "isolated q_b Resident Plugin on actual Package W/SF; not old Plan workspace admission or complete layer",
    }
    same(receipt, expected, label + " complete receipt/source/Package/metadata closure")
    return {"case": label, "native_bytes": len(native), "native_sha256": sha(native),
            "receipt_sha256": sha(raw(root / "receipt.json")), "all_bytes_exact": True,
            "plugin_launches_source_bound": 100, "workspace_bytes": tokens * 2048 + 64,
            "memcheck_log_sha256": sha(log) if memcheck else None}


def self_test():
    rejected = []
    clean = (b"========= LEAK SUMMARY: 0 bytes leaked in 0 allocations\n"
             b"========= ERROR SUMMARY: 0 errors\n")
    for label, function, args in (
        ("changed native byte", exact, (b"abc", b"abd", "changed byte")),
        ("truncated native bytes", exact, (b"ab", b"abc", "truncated bytes")),
        ("duplicate memcheck summary", clean_memcheck, (clean + clean,)),
    ):
        try:
            function(*args)
        except gate.capture.common.QkvProbeError:
            rejected.append(label)
        else:
            raise ValueError("self-test failed to reject " + label)
    return rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=HERE / "q-b-native-build")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    sources = gate._sources()
    same(sha(aot.canonical_json(sources)), SOURCE_MAP, "complete frozen current source map")
    refs = {key: reference(args.directory, *key) for key in MEASUREMENTS}
    for name, digest in gate._M2_MEASUREMENT_SHA256_BY_RUN.items():
        document(HERE / "q-b-measurement" / name / "measurement.json", digest)
    builds, embedded = builds_and_embedding(args.directory, sources, refs[2, "q_b"][0])
    input_digests = {}
    cases = [case(args.directory, tokens, operation, mode, sources, builds, embedded,
                  refs[tokens, operation], input_digests)
             for tokens, operation in MEASUREMENTS for mode in ("release", "sanitized", "memcheck")]
    same(gate._sources(), sources, "unchanged complete source map")
    print(json.dumps({"status": "12-native-cases-byte-exact", "cases": cases,
          "complete_source_map_sha256": SOURCE_MAP, "source_sha256": sources,
          "package_root_sha256": gate.MODEL_ROOT_SHA256,
          "embedded_evidence_sha256": EMBEDDED, "elf_binding": embedded,
          "allocated_section_attribution": "reused Main's frozen embedded-cubin-recheck.json; no section reparse",
          "actual_elf_cubin_hashes_and_whole_file_counts_rechecked": True,
          "launch_and_readonly_checks": "source-bound successful producer receipts; only its final output is retained",
          "input_weight_bytes_rehashed_locally": False, "input_digests_consistent_across_modes": True,
          "gpu_execution": False, "full_layer_qualified": False, "model_runtime_qualified": False,
          "launch_allocation_trace": False, "self_test_rejected": self_test() if args.self_test else []},
          sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, gate.capture.common.QkvProbeError, aot.AotFreezeError) as error:
        print(json.dumps({"status": "fail", "error": str(error), "qualified": False}))
        sys.exit(1)
