"""Recheck the two fixed M=2 latent-BMM observations; never execute GPU code."""

import argparse
import copy
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "runtime/experiments/glm_moe_dsa")]
from full_generation_reference.capture import json_object, load_raw, read_regular, save_raw, sha
from target_batch_reference import latent_bmm_suffix as observer

norm = observer.norm
same = norm._same
PROFILE = "c5aac5895b146506c72240ea8a467a283fdd7be98a062806ecd370ff5a82a9d1"
SOURCES = {
    "target_batch_reference/latent_bmm_suffix.py": "dede13274119e6b4b4e9468f3802f5ec5b72a7b816008af6e00099d3fb0991c2",
    "target_batch_reference/norm_rope_suffix.py": "1055682a83fcd136c7c638eb1c995da47a1a10807a954d3e5366ab8412b9573c",
}
REFERENCES = {
    "a": "df47d010cb621daca4756695a34d59d8d845bd051cf962dc7e2c11b81fca4c36",
    "b": "854d71fbde6d029f5aedae40e072fbcf422e9b7dc138d18635a07aa6d98d736a",
}
Q_STORAGE = "63df3dc1950d61ea9d5a7d7e2e4be302ba8a03c5068b1b1d221e3330a93c4372"
PINS = {"a": ("2421f0b80cb3093863b814da6b29097a254c7a2d5b3a779e98d4f321cb81d1fb",
              "7d0170627db7a6474be01c97eaf24c14275157625312bcda71f6437bb2b16f4d"),
        "b": ("ea9c0a5b2093e11952be5f89c24c666448aac383bcf214069db3def1e5f36a36",
              "387117ef4c87717262c67e2d61b8ab700048e04f2b2e30e7bc42270a17c4a177")}
API_ORDER = ["cublasSetStream_v2", "cublasSetWorkspace_v2", "cublasSetMathMode",
             "cublasGetMathMode", "cublasGemmStridedBatchedEx", "cublasGetMathMode"]


def canonical_sha(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def logical_bytes(storage, view):
    """Read the six captured rank-3 BF16 views without repacking the evidence."""
    same(view["dtype"], "BF16", "BMM view dtype")
    same(view["element_bytes"], 2, "BMM element width")
    shape, strides = view["shape"], view["element_strides"]
    same(len(shape), 3, "BMM rank")
    same(len(strides), 3, "BMM stride rank")
    same(all(type(v) is int and v > 0 for v in shape + strides), True, "BMM positive view")
    offset = view["storage_offset"]
    same(type(offset) is int and offset >= 0, True, "BMM storage offset")
    same(len(storage), view["storage_bytes"], "BMM full storage length")
    end = offset + 1 + sum((size - 1) * stride for size, stride in zip(shape, strides))
    same(end * 2 <= len(storage), True, "BMM view storage bounds")
    covered = 1
    for stride, size in sorted(zip(strides, shape)):
        same(stride >= covered, True, "BMM view nonoverlap")
        covered += (size - 1) * stride
    words = memoryview(storage).cast("H")
    return b"".join(words[start:start + shape[2] * strides[2]:strides[2]].tobytes()
                    for batch in range(shape[0]) for row in range(shape[1])
                    for start in (offset + batch * strides[0] + row * strides[1],))


def close_views(document, payloads):
    evidence = document["extra_observation"]
    same([row["operation"] for row in evidence["calls"]],
         ["q_latent_bmm", "value_latent_bmm"], "ordered BMM identities")
    for case, call in zip(observer._CASES, evidence["calls"]):
        name = case["name"]
        same(call["cublas_operand_mapping"], {"A": "weight", "B": "input", "C": "output"},
             name + " cuBLAS operand mapping")
        same(set(call["argument_pointers"]), {"input", "weight", "output"}, name + " pointers")
        for role in ("input", "weight", "output"):
            view = call[role]
            same(set(view), {"dtype", "shape", "element_strides", "storage_offset",
                             "storage_bytes", "element_bytes"}, name + " view fields")
            same(view["shape"], case[role + "_shape"], name + " " + role + " shape")
            for suffix, key in (("strides", "element_strides"), ("offset", "storage_offset"),
                                ("storage", "storage_bytes")):
                expected = case.get(role + "_" + suffix)
                if expected is not None:
                    same(view[key], expected, name + " " + role + " " + key)
            pointer = call["argument_pointers"][role]
            same(set(pointer), {"device_pointer", "storage_pointer", "object_id"}, "pointer fields")
            same(all(type(v) is int and v > 0 for v in pointer.values()), True, "positive pointers")
            same(pointer["device_pointer"], pointer["storage_pointer"] + 2 * view["storage_offset"],
                 name + " " + role + " pointer/offset")
            prefix = "bmm_" + name + "_" + role
            logical, storage = (prefix + "_" + suffix for suffix in ("logical", "storage"))
            for artifact, expected in ((logical, ["BF16", view["shape"], norm._contiguous_strides(view["shape"])]),
                                       (storage, ["U8", [view["storage_bytes"]], [1]])):
                same([document["artifacts"][artifact][key] for key in ("dtype", "shape", "element_strides")],
                     expected, artifact + " typed raw/view closure")
            same(document["physical_views"][logical], view, prefix + " physical view")
            same(document["physical_views"][storage], {"element_strides": [1], "storage_offset": 0,
                 "storage_bytes": view["storage_bytes"], "source_view": view}, prefix + " storage view")
            same(payloads[logical], logical_bytes(payloads[storage], view), prefix + " logical/storage")
        same(call["out_before"], call["output"] if case["out_required"] else None, name + " out view")
        same(call["returned_is_out"], True if case["out_required"] else None, name + " out identity")
        same(call["call_site"]["source"], observer._ATTENTION_SOURCE["path"], name + " call source")
        same(call["call_site"]["source_sha256"], observer._ATTENTION_SOURCE["sha256"], name + " source hash")
        same(call["call_site"]["function"], case["function"], name + " source function")
        same(call["call_site"]["line"], 425 if name == "q" else 531, name + " source line")
        same(canonical_sha(call["blas_configuration"]),
             "c0d656992b4982d368b1d4d8074f53bce1ddda420b84fe67d9852ba887d93492", "full observed BLAS configuration")
        for key in ("public_blas_api", "algorithm", "algorithm_workspace_bytes"):
            same(call[key], None, name + " uninterpreted observer field " + key)
    same(sha(payloads["bmm_q_input_storage"]), Q_STORAGE, "measured q_b full Q storage binding")
    same(payloads["bmm_q_weight_storage"], payloads["bmm_value_weight_storage"], "shared UK/UV storage")
    same(evidence["calls"][0]["argument_pointers"]["weight"]["storage_pointer"],
         evidence["calls"][1]["argument_pointers"]["weight"]["storage_pointer"], "shared UK/UV pointer")


def pointer(text):
    match = re.fullmatch(r"POINTER \(IN HEX:0x(0x[0-9a-f]+|\(nil\))\)", text)
    same(match is not None, True, "cuBLAS pointer syntax")
    return 0 if match[1] == "(nil)" else int(match[1], 16)


def log_records(region):
    pattern = r"^I! cuBLAS \(([^)]+)\) function cublasStatus_t (\w+)\([^\n]*\) called:\n(.*?)(?=^I! cuBLAS|\Z)"
    matches = list(re.finditer(pattern, region.strip() + "\n", re.M | re.S))
    same("".join(match[0] for match in matches), region.strip() + "\n", "complete cuBLAS marker region")
    records = []
    for match in matches:
        fields = re.findall(r"^i!  (\w+): type=([^;\n]+); val=([^\n]+)$", match[3], re.M)
        same(len(fields), len({name for name, _, _ in fields}), "unique cuBLAS fields")
        lines = match[3].splitlines()
        same(len(lines), len(fields) + 3, "complete cuBLAS fields/tail")
        same(lines[-3].startswith("i! Time: "), True, "cuBLAS timestamp record")
        same(lines[-1], "i! COMPILED WITH: GNU GCC/G++ / 8.3.0", "cuBLAS compiler record")
        tail = re.fullmatch(r"i!Process=(\d+); Thread=(\d+); GPU=(\d+); Handle=(.*?); "
                           r"StreamId=(.*?) \(defaultStream\); MathMode=(\w+)", lines[-2])
        same(tail is not None, True, "cuBLAS execution context record")
        records.append({"api": match[2], "version": match[1],
                        "fields": {name: value for name, _, value in fields},
                        "context": list(tail.groups())})
    return records


def close_log(text, calls):
    markers = ["MIRAGE_LATENT_BMM_M2_" + name + "_" + edge
               for name in ("Q", "VALUE") for edge in ("BEGIN", "END")]
    same(re.findall(r"^MIRAGE_LATENT_BMM_M2_.*$", text, re.M), markers, "four ordered BMM markers")
    result = []
    for index, call in enumerate(calls):
        begin, end = markers[index * 2:index * 2 + 2]
        same(call["vendor_log_markers"], {"begin": begin, "end": end}, "receipt/log markers")
        region = text.split(begin + "\n", 1)[1].split(end + "\n", 1)[0]
        rows = log_records(region)
        names = [row["api"] for row in rows]
        same(names, API_ORDER, "complete original cuBLAS API sequence")
        selected = {}
        for api in ("cublasSetStream_v2", "cublasSetWorkspace_v2", "cublasGemmStridedBatchedEx"):
            same(names.count(api), 1, "one original " + api)
            selected[api] = rows[names.index(api)]["fields"]
        same(names.index("cublasSetStream_v2") < names.index("cublasSetWorkspace_v2") <
             names.index("cublasGemmStridedBatchedEx"), True, "stream/workspace/GEMM ordering")
        stream, workspace, gemm = selected.values()
        handle = pointer(gemm["handle"])
        same(handle > 0, True, "live cuBLAS handle")
        for row in rows:
            same(pointer(row["fields"]["handle"]), handle, "same handle throughout original BMM")
            same(row["version"], "v13.1.1", "cuBLAS logger version")
            same(row["context"], rows[0]["context"], "same cuBLAS execution context")
        context = rows[0]["context"]
        same([int(context[2]), pointer(context[3]), pointer(context[4]), context[5]],
             [0, handle, pointer(stream["streamId"]), "CUBLAS_DEFAULT_MATH"], "actual cuBLAS GPU/handle/stream/math")
        for row in rows:
            fields = row["fields"]
            if row["api"] == "cublasSetMathMode":
                same(fields, {"handle": gemm["handle"], "mode": "CUBLAS_DEFAULT_MATH(0)"}, "actual SetMathMode")
            if row["api"] == "cublasGetMathMode":
                same(set(fields), {"handle", "mode"}, "GetMathMode fields")
                same(pointer(fields["mode"]) > 0, True, "GetMathMode output pointer")
        same(set(stream), {"handle", "streamId"}, "SetStream fields")
        same(set(workspace), {"handle", "workspace", "workspaceSizeInBytes"}, "SetWorkspace fields")
        for letter, role in (("A", "weight"), ("B", "input"), ("C", "output")):
            same(pointer(gemm[letter]), call["argument_pointers"][role]["device_pointer"],
                 "cuBLAS " + letter + "=" + role + " pointer")
            same(gemm[letter + "type"], "CUDA_R_16BF(14)", "cuBLAS " + letter + " dtype")
        weight, inputs, output = (call[role] for role in ("weight", "input", "output"))
        wa, ib, oc = (view["element_strides"] for view in (weight, inputs, output))
        transa = "CUBLAS_OP_T(1)" if wa[1] == 1 else "CUBLAS_OP_N(0)"
        same(wa[1] == 1 or wa[2] == 1, True, "cuBLAS weight unit stride")
        same([ib[2], oc[2]], [1, 1], "cuBLAS input/output unit stride")
        expected = {"transa": transa, "transb": "CUBLAS_OP_N(0)",
                    "m": weight["shape"][2], "n": inputs["shape"][1], "k": weight["shape"][1],
                    "lda": wa[2] if wa[1] == 1 else wa[1], "ldb": ib[1], "ldc": oc[1],
                    "strideA": wa[0], "strideB": ib[0], "strideC": oc[0], "batchCount": 64,
                    "Atype": "CUDA_R_16BF(14)", "Btype": "CUDA_R_16BF(14)", "Ctype": "CUDA_R_16BF(14)",
                    "computeType": "CUBLAS_COMPUTE_32F(68)", "algo": "CUBLAS_GEMM_DEFAULT_TENSOR_OP(99)"}
        same(set(gemm), set(expected) | {"handle", "A", "B", "C", "alpha", "beta"}, "complete BatchedEx fields")
        for key, value in expected.items():
            same(gemm[key], str(value), "cuBLAS tensor geometry/enum " + key)
        size = int(workspace["workspaceSizeInBytes"])
        same(size, call["blas_configuration"]["configured_cublas_workspace_bytes"], "actual workspace/configuration")
        same(pointer(workspace["workspace"]) > 0 and size > 0, True, "actual workspace binding")
        same(pointer(gemm["alpha"]) > 0 and pointer(gemm["beta"]) > 0, True, "scalar addresses only")
        result.append({"operation": call["operation"], "api_order": names, "parameters": expected,
                       "workspace_bytes": size, "workspace_pointer": pointer(workspace["workspace"]),
                       "handle": handle, "stream": pointer(stream["streamId"]),
                       "alpha_pointer": pointer(gemm["alpha"]), "beta_pointer": pointer(gemm["beta"]),
                       "operand_pointers_joined": True, "marker_region_sha256": sha(region.encode())})
    return result


def check_run(base, name):
    root = base / name
    receipt_raw, log_raw = read_regular(root / "receipt.json"), read_regular(base / (name + ".stderr.log"))
    same((sha(receipt_raw), sha(log_raw)), PINS[name], name + " frozen receipt/log")
    same(read_regular(base / (name + ".exit-status")), b"0\n", name + " exit status")
    reference_raw = read_regular(base / ("reference-" + name + ".json"))
    same(sha(reference_raw), REFERENCES[name], name + " old frozen Norm receipt")
    document, reference = json_object(receipt_raw), json_object(reference_raw)
    same(set(document), set(reference) | {"extra_observation"}, "receipt inventory")
    for key in ("schema_version", "kind", "status", "scope", "target", "fixture", "load",
                "whole_suffix_comparison", "memory_ceiling_bytes"):
        same(document[key], reference[key], "unchanged frozen " + key)
    same(document["scope"]["prefix_recomputed"], False, "prefix not recomputed")
    same({key: row["receipt_sha256"] for key, row in document["references"].items()},
         norm.REFERENCE_RECEIPT_SHA256, "two original full-suffix reference identities")
    implementation = document["implementation"]
    old = {**reference["implementation"], "runner_sha256": SOURCES["target_batch_reference/norm_rope_suffix.py"]}
    same(implementation, old, "complete frozen implementation except new runner")
    same(canonical_sha(implementation["worker_reference_profile"]), PROFILE, "complete frozen Worker profile")
    source_hashes = {name: sha(read_regular(norm.PARENT / name)) for name in SOURCES}
    same(source_hashes, SOURCES, "current observer/runner source binding")
    paths = {"boundary": norm.boundary.__file__, "capture": norm.batch.__file__,
             "layer_forward_probe": norm.forward.__file__, "layer_load_probe": norm.load.__file__,
             "reference_profile": norm.reference_profile.__file__, "norm_rope_probe": norm.PARENT / "norm_rope_probe.py"}
    helper_hashes = {key: sha(read_regular(path)) for key, path in paths.items()}
    same(helper_hashes, implementation["helper_source_sha256"], "all local helper sources")
    extra = document["extra_observation"]
    for key, value in {"schema_version": 1, "kind": "glm53-753b-layer0-m2-original-latent-bmm-observation",
                       "offline_only": True, "original_torch_bmm_preserved": True,
                       "call_count": 2, "warmup_calls": 0}.items():
        same(extra[key], value, "observation " + key)
    same(extra["source"], {"observer": {"path": next(iter(SOURCES)), "sha256": next(iter(SOURCES.values()))},
                           "attention": observer._ATTENTION_SOURCE}, "observer/source evidence")
    same(extra["profile_binding"], {"enforced_by_outer_norm_rope_suffix": True,
         "reference_image": implementation["reference_image"], "reference_image_id": implementation["reference_image_id"]},
         "outer image/profile binding")
    same(extra["vendor_logger"], {"environment": observer._LOGGER_ENVIRONMENT,
         "markers_delimit_only_original_calls": True, "interpretation_pending": True}, "vendor logger contract")
    libraries = extra["loaded_libraries"]
    same(set(libraries), set(observer._LIBRARIES), "complete loaded BLAS/Torch libraries")
    for library, size in (("libcublas.so.13", 61910216), ("libcublasLt.so.13", 629945952), ("libtorch_cuda.so", 430140497)):
        directory = "torch/lib" if library == "libtorch_cuda.so" else "nvidia/cu13/lib"
        path = "/usr/local/lib/python3.12/dist-packages/" + directory + "/" + library
        same(libraries[library], {"bytes": size, "mapped_path": path, "resolved_path": path,
             "sha256": observer._LIBRARIES[library]}, "actual mapped library " + library)
    original = set(norm._CAPTURE_SPECS)
    additions = {"bmm_" + case + "_" + role + "_" + kind for case in ("q", "value")
                 for role in ("input", "weight", "output") for kind in ("logical", "storage")}
    same(set(document["artifacts"]), original | additions, "exact 28 artifact inventory")
    same(set(document["physical_views"]), original | additions, "exact 28 physical views")
    for key in ("artifacts", "physical_views"):
        same({role: document[key][role] for role in original}, reference[key], "frozen 16 Norm " + key)
    for role, row in document["artifacts"].items():
        same(row["file"], role.replace("_", "-") + ".bin", "artifact role/filename")
    payloads = {role: load_raw(root, row) for role, row in document["artifacts"].items()}
    close_views(document, payloads)
    calls = close_log(log_raw.decode(), extra["calls"])
    same(set(document["memory"]), {"allocated_bytes", "reserved_bytes", "peak_allocated_bytes",
         "peak_reserved_bytes", "rss_bytes"}, "memory observations")
    same(all(type(v) is int and 0 < v <= 96 * 1024**3 for v in document["memory"].values()), True, "96 GiB gate")
    summary = {"receipt_sha256": sha(receipt_raw), "stderr_sha256": sha(log_raw),
               "reference_receipt_sha256": sha(reference_raw), "artifacts": len(payloads),
               "artifact_bytes": sum(map(len, payloads.values())), "source_sha256": source_hashes,
               "helper_source_sha256": helper_hashes, "calls": calls, "memory": document["memory"]}
    return document, payloads, summary


def self_test(base):
    def rejected(label, operation, guard):
        try:
            operation()
        except (ValueError, norm.NormRopeSuffixError) as error:
            same(guard in str(error), True, label + " reached intended guard")
            return
        raise ValueError(label + " was accepted")

    with tempfile.TemporaryDirectory(prefix="mirage-latent-check-") as temporary:
        root = Path(temporary).resolve()
        row = save_raw(root, "small", b"\x01\x02", "U8", [2], [1])
        (root / row["file"]).write_bytes(b"\x01\x03")
        rejected("corrupt raw", lambda: load_raw(root, row), "raw bytes/hash")
    text = read_regular(base / "a.stderr.log").decode()
    calls = json_object(read_regular(base / "a/receipt.json"))["extra_observation"]["calls"]
    changed = text.replace("i!  ldc: type=int; val=512\n", "i!  ldc: type=int; val=513\n", 1)
    same(changed != text, True, "self-test changed real Q ldc")
    rejected("corrupt log", lambda: close_log(changed, calls), "tensor geometry/enum ldc")
    bad = copy.deepcopy(calls)
    bad[0]["argument_pointers"]["weight"]["device_pointer"] += 2
    rejected("wrong pointer", lambda: close_log(text, bad), "A=weight pointer")
    return ["corrupt raw/hash", "corrupt actual log ldc", "wrong A=weight pointer"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HERE / "latent-measurement")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        checked = [check_run(args.directory, name) for name in ("a", "b")]
        same(checked[0][1], checked[1][1], "all 28 A/B raw artifacts byte-exact")
        stable = []
        for document, _, _ in checked:
            value = copy.deepcopy(document)
            for key in ("elapsed_seconds", "memory"):
                del value[key]
            for call in value["extra_observation"]["calls"]:
                del call["argument_pointers"]
            stable.append(value)
        same(stable[0], stable[1], "complete A/B metadata except runtime addresses/time/memory")
        result = {"status": "fixed-latent-measurement-rechecked", "runs": dict(zip(("a", "b"), [v[2] for v in checked])),
                  "all_28_artifacts_byte_exact": True, "six_logical_storage_views_per_run_exact": True,
                  "whole_suffix_comparison_matches_frozen_receipts": True, "worker_profile_sha256": PROFILE,
                  "q_input_storage_sha256": Q_STORAGE, "library_binaries_locally_rehashed": False,
                  "library_binding": "source-pinned observer hashes of live Head mappings in frozen image/profile",
                  "alpha_beta_values_observed": False, "internal_kernel_or_minimum_scratch_claimed": False,
                  "performance_claimed": False, "full_layer_qualified": False, "native_plugin_parity_claimed": False,
                  "package_weights_locally_compared": False}
        if args.self_test:
            result["self_test"] = self_test(args.directory)
    except (OSError, KeyError, TypeError, ValueError, norm.NormRopeSuffixError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}))
        return 1
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
