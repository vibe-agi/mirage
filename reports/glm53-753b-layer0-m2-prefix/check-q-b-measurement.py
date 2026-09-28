"""Recheck four frozen fresh-JIT M=2 measurements; no CUDA, AOT or parity gate."""

import argparse
import copy
import json
import re
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "runtime/experiments/glm_moe_dsa"))
import q_b_probe as qb
import indexer_q_b_probe as iqb

aot = qb.aot
PINS = {
    "q_b-a": "c9c39ab39f39df468a645a6ff52983bacc4f0e0165b761704e0f755341913f39",
    "q_b-b": "bda15c6c424e22b29a80fa2c67ecba3b0286d09d51a433f3ebc7672d090316cb",
    "indexer_q_b-a": "617da99433b39d2876fea3b78b027b22aba0f107f6c2e2e7b06fc3dac1ae0ede",
    "indexer_q_b-b": "2d68934e958bfc0667e8eaed9b6d5da43251666c404c24b4de7015201a95d8b3",
}
WORKERS = dict(zip(PINS, (
    "972f92d9d736bc721e572b9e2bb09f6c3d469eea9de6aaa18687a553a1cf85b3",
    "03c176fbd0775f49b1c9d9e92c8b444c4ede1d0fc1eef634e39f9fc88ac1bd0c",
    "b369c15de449acd58b998d63749edb711ef345b4adee1fb35b4805a33348d049",
    "1f41701c4641ec9c10598d676583c0d5c1284d278a759793f247b2a33881bc66",
)))
PROFILE = "c5aac5895b146506c72240ea8a467a283fdd7be98a062806ecd370ff5a82a9d1"
RUNNER = "37d7880dbc0afcdbfb0c4e48e2be350055a8cce415cb1199bdd8956944a24142"


def same(actual, expected, label):
    if isinstance(actual, (bytes, Path)) or isinstance(expected, (bytes, Path)):
        qb.common._same(actual == expected, True, label)
    else:
        qb.common._same(actual, expected, label)


def raw(path):
    return qb.read_regular(path, 64 * 1024**2)


def canonical_sha(value):
    return aot.sha256(aot.canonical_json(value))


def rehash(root, row):
    name = Path(row["file"])
    same(name.is_absolute() or ".." in name.parts, False, "relative artifact path")
    payload = raw(root / name)
    same([len(payload), aot.sha256(payload)], [row["bytes"], row["sha256"]], str(name))
    return payload


def close_raw(document, retained):
    same(aot.sha256(retained["normalized_q_c"]), qb._M2_NORM_INPUT_SHA256,
         "frozen normalized input")
    same(retained["candidate_input_scale"],
         qb.prepare_candidate_scale(retained["oracle_input_scale"], 2),
         "independent zero-padded candidate scale")
    if "q_output" in retained:
        for role, start, size in (("q_nope", 0, 384), ("q_pe", 384, 128)):
            split = b"".join(retained["q_output"][head * 512 + start:head * 512 + start + size]
                             for head in range(128))
            same(retained[role], split, "full q_b output split " + role)
    same(document["quant"]["scale_layout"], qb.scale_layout(2), "actual scale layout")


def close_jit(document, log, sources, indexer):
    if indexer:
        measured, phases = iqb.measurement_evidence(log, sources, 2)
    else:
        phases = qb.jit_phases(log, sources)
        phase = phases["measured"]
        measured = qb.measurement_evidence(phase["log"],
                    [sources[path] for path in phase["sources"]], 2)
    qb.close_workspace_observation(document, measured, 2)
    same(document["observed_jit"], measured, "recomputed complete observed_jit")
    for name, receipt in (("measured", document), ("preparation", document["preparation_jit"])):
        phase = phases[name]
        for key in ("loaded_cubins", "nvcc_commands"):
            same(receipt[key], phase[key], name + " " + key)
        expected_sources = sorted(str(path) for path in phase["sources"])
        recorded_sources = sorted(str(Path(path).with_name("kernel.cu"))
                                  for path in receipt["loaded_cubins"])
        same(recorded_sources, expected_sources, name + " source closure")
        # Parse recorded commands only; the installed include tree remains on Head.
        cache = Path(phase["sources"][0]).parents[2]
        for command in phase["nvcc_commands"]:
            words = shlex.split(command)
            same(words[:4], ["cd", str(cache / "tmp"), "&&", "/usr/local/cuda/bin/nvcc"],
                 "actual NVCC prefix")
            source = Path(words[4])
            same(source.parent.parent, cache / "tmp", "NVCC temporary root")
            same(bool(re.fullmatch(r"\d+-[0-9a-f]+(?:-[0-9a-f]+)+", source.parent.name)),
                 True, "NVCC temporary key")
            same([source.name, *words[5:8]],
                 ["kernel.cu", "-cubin", "-o", str(source.with_name("kernel.cubin"))],
                 "actual NVCC operands")
            options = ["-I$DEEPGEMM_INCLUDE" if value ==
                       "-I/usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include"
                       else value for value in words[8:]]
            same(options, list(qb.common._NVCC_OPTIONS), "exact frozen NVCC options")
    same(document["preparation_jit"]["log_sha256"], phases["preparation"]["log_sha256"],
         "preparation log")
    same(document["measurement_log_phase"]["measured_log_sha256"],
         phases["measured"]["log_sha256"], "measured log")
    same(document["measurement_log_phase"]["postlude_sha256"], phases["postlude_sha256"],
         "postlude log")
    roles = ["weight", "input_fp8", "weight_scale", "oracle_input_scale",
             "index_q" if indexer else "q_output"]
    same(measured["ab_swap"], True, "frozen measured AB swap")
    same([row["device_pointer"] for row in measured["tma"]],
         [document["raw_artifacts"][role]["device_pointer"] for role in roles],
         "actual TMA pointer/operand closure")
    tma = measured["tma"][3]
    same(tma["outer_stride_elements"] * tma["global_dimensions"][1] * tma["element_bytes"],
         64, "actual input-scale TMA footprint")
    return measured


def check_run(base, name):
    root = base / name
    payload = raw(root / "measurement.json")
    same(aot.sha256(payload), PINS[name], name + " frozen receipt")
    document = json.loads(payload)
    same(raw(base / (name + ".exit-status")), b"0\n", name + " exit status")
    worker_bytes = raw(root / "worker.json")
    same(aot.sha256(worker_bytes), WORKERS[name], name + " frozen worker receipt")
    worker = json.loads(worker_bytes)
    same(worker["measurement_completed"], False, "unpublished worker receipt")
    for key, value in worker.items():
        if key != "measurement_completed":
            same(document[key], value, "worker/publication closure " + key)
    for key, expected in {"measurement_completed": True, "worker_execution_completed": True,
                          "tokens": 2, "gemm_calls": 1, "warmup_calls": 0,
                          "aot_bundle": False, "parity_verified": False,
                          "full_layer_execution": False, "native_plan_workspace_finalized": False}.items():
        same(document[key], expected, name + " " + key)
    for profile in (document["worker_reference_profile"],
                    document["norm_input_binding"]["worker_reference_profile"]):
        same(canonical_sha(profile), PROFILE, "complete frozen Worker profile")
    same(document["norm_input_binding"]["receipt_sha256"],
         qb._M2_NORM_RECEIPT_SHA256[name.endswith("-b")], "frozen A/B Norm receipt binding")
    same(canonical_sha(document["deepgemm_source_files"]),
         qb.common._DEEPGEMM_SOURCE_TREE_SHA256, "complete DeepGEMM source manifest")
    same(document["jit_header_sha256"], {key.removeprefix("deep_gemm/include/"): value
         for key, value in document["deepgemm_source_files"].items()
         if key.startswith("deep_gemm/include/")}, "complete actual JIT header manifest")
    cutlass = document["jit_cutlass"]
    same([len(cutlass["header_files"]), canonical_sha(cutlass["header_files"])],
         [802, "f842ecf2ab9e67846a0504a4195f59874797bde213f0ff78f2e2004178849fb0"],
         "complete CUTLASS/CuTe manifest")
    same(document["vllm_source_extension"], qb._SOURCES, "frozen vLLM source extension")
    source_hashes = {}
    for key, expected in {**document["helper_source_sha256"],
                          name.rsplit("-", 1)[0] + "_probe.py": document["probe_source_sha256"]}.items():
        path = Path(aot.__file__) if key == "aot_freeze_support" else qb._HERE / (key if key.endswith(".py") else key + ".py")
        source_hashes[str(path.relative_to(REPO))] = digest = aot.sha256(raw(path))
        same(digest, expected, "local measurement source " + key)
    retained, pending, file_hashes = {}, [], {}
    for role, row in document["raw_artifacts"].items():
        if role in ("weight", "weight_scale"):
            record = document["package_reads"][role]
            same([row["sha256"], row["bytes"]], [record["raw_sha256"], record["read_bytes"]],
                 "declared weight/read closure")
            same(record["raw_sha256"], record["view"]["sha256"], "declared weight/view closure")
            same(canonical_sha(record["view"]["sources"]), record["view"]["source_set_sha256"],
                 "weight source provenance manifest")
            if not (root / row["file"]).exists():
                pending.append(role)
                continue
        retained[role] = rehash(root, row)
        file_hashes[row["file"]] = row["sha256"]
    close_raw(document, retained)
    artifacts = document["jit_artifacts"] + document["preparation_jit"]["jit_artifacts"]
    sources, cubins = {}, {}
    loaded = document["loaded_cubins"] + document["preparation_jit"]["loaded_cubins"]
    same(len(loaded), len(set(loaded)), "unique phase-loaded cubins")
    for artifact in artifacts:
        for key in ("source", "cubin", "compiled_elf_metadata"):
            if key in artifact:
                row = artifact[key]
                value = rehash(root, row)
                file_hashes[row["file"]] = row["sha256"]
                if key == "source":
                    paths = [Path(path).with_name("kernel.cu") for path in loaded
                             if path.endswith("/" + artifact["cubin"]["file"])]
                    same(len(paths), 1, "local/original source path identity")
                    sources[paths[0]] = value.decode()
                elif key == "cubin":
                    aot._elf_string_table_ranges(value)  # Host-only ELF bounds validation.
                    cubins[row["file"]] = value
    same(sorted(str(path.relative_to(root)) for path in root.glob("deepgemm-cache/cache/*/kernel.cu")),
         sorted(row["source"]["file"] for row in artifacts), "all retained generated sources")
    same(sorted(str(path.relative_to(root)) for path in root.glob("deepgemm-cache/cache/*/kernel.cubin")),
         sorted(cubins), "all retained generated cubins")
    for row in document["log_artifacts"]:
        rehash(root, row)
        file_hashes[row["file"]] = row["sha256"]
    log = raw(root / "worker.stdout.log").decode()
    measured = close_jit(document, log, sources, name.startswith("indexer"))
    return {"name": name, "receipt_sha256": PINS[name], "worker_sha256": WORKERS[name],
            "api_shape_mnk": measured["api_shape_mnk"],
            "effective_shape_mnk": measured["effective_shape_mnk"], "split_k": measured["split_k"],
            "workspace_bytes": measured["split_k_workspace_bytes_observed"],
            "output_bytes": measured["output_tensor_bytes"], "launches": measured["launches"],
            "tma_descriptor_extent_bytes": [row["outer_stride_elements"] * row["global_dimensions"][1]
                                            * row["element_bytes"] for row in measured["tma"]],
            "cd_tma_extent_is_not_an_allocation_size": True,
            "oracle_scale_span_bytes": 56, "candidate_tma_scale_bytes": 64,
            "locally_rehashed_raw_roles": sorted(retained), "pending_local_weight_rehash": pending,
            "file_sha256": file_hashes, "source_sha256": source_hashes}, document, retained, cubins, (log, sources)


def compare_pair(left, right):
    _, a, ar, ac, _ = left
    _, b, br, bc, _ = right
    same(sorted(ar), sorted(br), "A/B retained raw roles")
    for role in ar:
        same(ar[role], br[role], "A/B raw bytes " + role)
    for key in ("package_reads", "package_verification", "worker_reference_profile",
                "deepgemm_source_files", "jit_header_sha256", "jit_cutlass", "methods"):
        same(a[key], b[key], "A/B complete " + key)
    artifacts_a = a["jit_artifacts"] + a["preparation_jit"]["jit_artifacts"]
    artifacts_b = b["jit_artifacts"] + b["preparation_jit"]["jit_artifacts"]
    same([row["source"] for row in artifacts_a], [row["source"] for row in artifacts_b],
         "A/B all generated source bytes")
    diagnostics = []
    for artifact in artifacts_a:
        path = artifact["cubin"]["file"]
        x, y = ac[path], bc[path]
        row = {"file": path, "a_sha256": aot.sha256(x), "b_sha256": aot.sha256(y),
               "byte_exact": x == y, "different_byte_count": sum(a != b for a, b in zip(x, y)) + abs(len(x) - len(y))}
        # Diagnostic only: no STB_LOCAL attestation and no normalized binary is emitted.
        if x != y:
            try:
                normalized = [aot.canonicalize_deepgemm_local_symbols(value, artifact["source"]["sha256"],
                              aot.LocalSymbolPolicy(10, 1))[0] for value in (x, y)]
                row["equal_after_string_table_local_name_normalization"] = normalized[0] == normalized[1]
            except aot.AotFreezeError as error:
                row["local_name_normalization_unavailable"] = str(error)
        diagnostics.append(row)
    return {"operation": left[0]["name"].rsplit("-", 1)[0], "retained_raw_byte_exact": True,
            "declared_weight_provenance_exact": True, "all_generated_sources_exact": True,
            "cubins": diagnostics}


def self_test(rows):
    rejected = []
    document, retained = rows[0][1:3]
    for label, mutate in (("candidate padding", lambda value: value.update(candidate_input_scale=b"x" * 64)),
                          ("output split", lambda value: value.update(q_pe=b"x" * 16384))):
        changed = dict(retained)
        mutate(changed)
        try:
            close_raw(document, changed)
        except qb.common.QkvProbeError:
            rejected.append(label)
        else:
            raise ValueError("self-test did not reject " + label)
    changed = copy.deepcopy(document)
    changed["observed_jit"]["split_k"] = 2
    try:
        close_jit(changed, *rows[0][4], False)
    except qb.common.QkvProbeError:
        rejected.append("reported split-K")
    same(rejected, ["candidate padding", "output split", "reported split-K"], "self-test coverage")
    return rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=HERE / "q-b-measurement")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    same(aot.sha256(raw(args.directory / "measure.sh")), RUNNER, "frozen fresh-run harness")
    rows = [check_run(args.directory, name) for name in PINS]
    pairs = [compare_pair(rows[index], rows[index + 1]) for index in (0, 2)]
    for role in ("normalized_q_c", "input_fp8", "oracle_input_scale", "candidate_input_scale"):
        same(rows[0][2][role], rows[2][2][role], "q_b/indexer common raw input " + role)
    report = {"status": "retained-measurements-rechecked", "runs": [row[0] for row in rows], "pairs": pairs,
              "complete_frozen_profile_sha256": PROFILE, "runner_sha256": RUNNER,
              "gpu_execution": False, "aot_accepted": False, "native_parity_accepted": False,
              "full_layer_accepted": False, "performance_claim": False,
              "pending": ["AOT freeze and local-symbol binding/Driver ABI qualification",
                          "native Plugin numerical parity and memory-safety execution",
                          "original Norm receipts and vendor trees are not rehashed here; their frozen bindings/manifests are checked",
                          "any omitted weight bytes are listed per run as pending_local_weight_rehash"],
              "self_test_rejected": self_test(rows) if args.self_test else []}
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, qb.common.QkvProbeError, aot.AotFreezeError) as error:
        print(json.dumps({"status": "fail", "error": str(error), "aot_accepted": False}))
        sys.exit(1)
