"""Recheck the two actual M2 DeepGEMM attention launches; no GPU."""
import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MEASURE_PATH = HERE / "measure-deepgemm-attention.py"
SPEC = importlib.util.spec_from_file_location("measure_deepgemm_attention", MEASURE_PATH)
measure = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(measure)
capture = measure.capture

RUN_PINS = ("54c493e1339b1fa45432d3152373b38877a09ddbc9497c90d3516a0659279ea8",
            "96228dd0baa6264a16cbeb4301d946946edcb8e57db4d186bb9c79a0bb9bc3a7")
TRACE_LIBRARY_SHA = "9fff9579bb5a1e4dc92161ce1b95310cf406aa2b19d3eb79b1e0cd74ff7bf943"
SCHEDULE_ENTRY = "_ZN9deep_gemm5sched31sm120_paged_mqa_logits_metadataILj32ELj128ELj48ELb0EEEvjjbjPKjS3_Pj"
LOGITS_ENTRY = "_ZN9deep_gemm26sm120_fp8_paged_mqa_logitsILj2ELj32ELj128ELj64ELb1ELb0ELj2ELj3ELj128ELj128ELj256EfEEvjjjPKjPT10_S2_S2_S2_14CUtensorMap_stS5_S5_S5_"
ABIS = (((0, 4), (4, 4), (8, 1), (12, 4), (16, 8), (24, 8), (32, 8)),
        ((0, 4), (4, 4), (8, 4), (16, 8), (24, 8), (32, 8), (40, 8), (48, 8),
         (128, 128), (256, 128), (384, 128), (512, 128)))
ATTRIBUTES = (
    {"binary_version": 121, "ptx_version": 120, "registers": 20,
     "static_shared_bytes": 0, "max_threads_per_block": 32, "max_dynamic_shared_bytes": 128},
    {"binary_version": 121, "ptx_version": 120, "registers": 168,
     "static_shared_bytes": 0, "max_threads_per_block": 384, "max_dynamic_shared_bytes": 76804},
)
BINDINGS = {
    "index_q": (1, [1, 2, 32, 128], [8192, 4096, 128, 1], 8192),
    "index_cache": (1, [33, 64, 1, 132], [8448, 132, 132, 1], 278784),
    "index_weights": (4, [2, 32], [32, 1], 256),
    "context_lengths": (4, [1, 2], [2, 1], 8),
    "block_table": (4, [1, 33], [33, 1], 132),
    "schedule": (4, [49, 2], [2, 1], 392),
    "logits": (4, [2, 2112], [2304, 1], 18432),
}
MAPS = (
    ("index_q", 0, 0, 2, [128, 64], [128], [128, 64], [1, 1], 3),
    ("index_cache", 0, 0, 3, [128, 64, 33], [128, 8448], [128, 64, 1], [1, 1, 1], 3),
    ("index_cache", 8192, 7, 2, [64, 33], [8448], [64, 1], [1, 1], 0),
    ("index_weights", 0, 7, 2, [32, 2], [128], [32, 2], [1, 1], 0),
)
GENERATED = {
    "cache/kernel.sm120_fp8_paged_mqa_logits.026371e3189ad84624d3a8c41fff6185/kernel.cu",
    "cache/kernel.sm120_fp8_paged_mqa_logits.026371e3189ad84624d3a8c41fff6185/kernel.cubin",
    "cache/kernel.sm120_paged_mqa_logits_metadata.062ee3d4ae6990c7d81866fad26c654e/kernel.cu",
    "cache/kernel.sm120_paged_mqa_logits_metadata.062ee3d4ae6990c7d81866fad26c654e/kernel.cubin",
}


def same(actual, expected, label):
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(label + " differs")


def frozen(path, digest):
    raw = capture.read_regular(path)
    same(capture.sha(raw), digest, "frozen replay receipt SHA")
    return capture.json_object(raw)


def pointer(value, label):
    if type(value) is not str:
        raise ValueError(label + " pointer differs")
    try:
        result = int(value, 16)
    except ValueError as error:
        raise ValueError(label + " pointer differs") from error
    if result < 0 or result >= 1 << 64:
        raise ValueError(label + " pointer differs")
    return result


def parameter(row, index, offset, size, label, *, encode_index=None):
    keys = {"index", "offset", "size", "hex"}
    if encode_index is not None:
        keys.add("encode_index")
    same(set(row), keys, label + " parameter fields")
    same((row["index"], row["offset"], row["size"]), (index, offset, size), label + " compiled ABI")
    if encode_index is not None:
        same(row["encode_index"], encode_index, label + " encoded map index")
    try:
        raw = bytes.fromhex(row["hex"])
    except (TypeError, ValueError) as error:
        raise ValueError(label + " parameter bytes differ") from error
    same(len(raw), size, label + " parameter bytes")
    return raw


def bindings(document):
    actual = document["runtime_bindings"]
    same(set(actual), set(BINDINGS), "runtime binding roles")
    pointers = {}
    for name, (width, shape, strides, storage_bytes) in BINDINGS.items():
        row = actual[name]
        same(set(row), {"device_pointer", "element_bytes", "element_strides", "shape",
                        "storage_bytes", "storage_offset", "storage_pointer"},
             "runtime binding fields " + name)
        same((row["element_bytes"], row["shape"], row["element_strides"], row["storage_bytes"]),
             (width, shape, strides, storage_bytes), "runtime binding layout " + name)
        device = pointer(row["device_pointer"], name)
        storage = pointer(row["storage_pointer"], name)
        same(type(row["storage_offset"]), int, "runtime binding offset " + name)
        same(device, storage + row["storage_offset"] * width, "runtime binding pointer " + name)
        if device == 0:
            raise ValueError("runtime binding pointer " + name + " differs")
        pointers[name] = device
    return pointers


def trace_rows(raw):
    lines = raw.splitlines()
    same(len(lines), 45, "complete trace row count")
    return [capture.json_object(line) for line in lines]


def decode_trace(rows, actual_pointers):
    cursor = 0

    def take(event):
        nonlocal cursor
        if cursor >= len(rows) or rows[cursor].get("event") != event:
            raise ValueError("trace event order differs")
        result = rows[cursor]
        cursor += 1
        return result

    same(take("begin"), {"event": "begin", "schema_version": 1, "cupti_api_version": 130001},
         "trace begin")
    launches, functions, contexts, maps = [], [], [], []
    for launch_index in range(2):
        if launch_index == 1:
            for index, (role, byte_offset, dtype, rank, dims, strides, box, elements, swizzle) in enumerate(MAPS):
                enter = take("tma_enter")
                same(set(enter), {"event", "index", "cbid", "correlation", "output", "global_address",
                                  "data_type", "rank", "global_dim", "global_strides", "box_dim",
                                  "element_strides", "interleave", "swizzle", "l2_promotion", "oob_fill"},
                     "TMA fields")
                same((enter["index"], enter["cbid"], enter["correlation"], enter["data_type"],
                      enter["rank"], enter["global_dim"], enter["global_strides"], enter["box_dim"],
                      enter["element_strides"], enter["interleave"], enter["swizzle"],
                      enter["l2_promotion"], enter["oob_fill"]),
                     (index, 697, index + 2, dtype, rank, dims, strides, box, elements, 0, swizzle, 3, 0),
                     "TMA physical descriptor")
                expected_address = actual_pointers[role] + byte_offset
                same(pointer(enter["global_address"], "TMA global"), expected_address,
                     "TMA actual address")
                if pointer(enter["output"], "TMA output") == 0:
                    raise ValueError("TMA output pointer differs")
                exit_row = take("tma_exit")
                same(set(exit_row), {"event", "index", "cbid", "correlation", "status", "hex"},
                     "TMA exit fields")
                same((exit_row["index"], exit_row["cbid"], exit_row["correlation"], exit_row["status"]),
                     (index, 697, index + 2, 0), "TMA successful exit")
                try:
                    encoded = bytes.fromhex(exit_row["hex"])
                except (TypeError, ValueError) as error:
                    raise ValueError("TMA raw map differs") from error
                same(len(encoded), 128, "TMA raw map extent")
                same(int.from_bytes(encoded[:8], "little"), expected_address, "TMA raw map address")
                maps.append(encoded)

        row = take("launch_enter")
        same(set(row), {"event", "index", "cbid", "correlation", "entry", "function", "context",
                        "stream", "grid", "block", "shared_bytes", "attributes", "parameters"},
             "launch fields")
        entry = SCHEDULE_ENTRY if launch_index == 0 else LOGITS_ENTRY
        geometry = ([1, 1, 1], [32, 1, 1], 128) if launch_index == 0 else (
                    [48, 1, 1], [384, 1, 1], 76804)
        same((row["index"], row["cbid"], row["correlation"], row["entry"], row["stream"],
              row["grid"], row["block"], row["shared_bytes"], row["attributes"]),
             (launch_index, 652, 1 if launch_index == 0 else 6, entry, "0", *geometry, []),
             "actual launch geometry/attributes")
        functions.append(pointer(row["function"], "launch function"))
        contexts.append(pointer(row["context"], "launch context"))
        same(len(row["parameters"]), len(ABIS[launch_index]), "complete launch ABI")
        params = [parameter(value, index, *ABIS[launch_index][index], "launch",
                            encode_index=index - 8 if launch_index == 1 and index >= 8 else None)
                  for index, value in enumerate(row["parameters"])]
        if launch_index == 0:
            scalars = tuple(int.from_bytes(params[index], "little") for index in range(4))
            pointers = tuple(int.from_bytes(params[index], "little") for index in range(4, 7))
            same(scalars, (1, 2, 1, 1), "scheduler launch scalars")
            same(pointers, (actual_pointers["context_lengths"], 0, actual_pointers["schedule"]),
                 "scheduler actual pointers")
        else:
            scalars = tuple(int.from_bytes(params[index], "little") for index in range(3))
            pointers = tuple(int.from_bytes(params[index], "little") for index in range(3, 8))
            same(scalars, (1, 2304, 33), "logits launch scalars/stride/pages")
            same(pointers, (actual_pointers["context_lengths"], actual_pointers["logits"],
                            actual_pointers["block_table"], 0, actual_pointers["schedule"]),
                 "logits actual pointers")
            for index, encoded in enumerate(maps):
                same(parameter(row["parameters"][index + 8], index + 8, *ABIS[1][index + 8],
                               "logits", encode_index=index), encoded, "launch/TMA raw map join")
        exit_row = take("launch_exit")
        same(exit_row, {"event": "launch_exit", "index": launch_index, "cbid": 652,
                        "correlation": 1 if launch_index == 0 else 6, "status": 0},
             "successful launch exit")
        launches.append({"entry": entry, "grid": geometry[0], "block": geometry[1],
                         "shared_bytes": geometry[2], "parameters": len(params)})

    same(contexts[0], contexts[1], "shared launch context")
    if contexts[0] == 0 or functions[0] == 0 or functions[1] == 0 or functions[0] == functions[1]:
        raise ValueError("actual launch identity differs")
    for launch_index, abi in enumerate(ABIS):
        for index, (offset, size) in enumerate(abi):
            same(take("abi_query"), {"event": "abi_query", "launch": launch_index, "index": index,
                                     "offset": offset, "size": size, "status": 0},
                 "compiled ABI")
        for name, value in ATTRIBUTES[launch_index].items():
            same(take("attribute_query"), {"event": "attribute_query", "launch": launch_index,
                                           "attribute": name, "value": value, "status": 0},
                 "compiled attributes")
    same(take("end"), {"event": "end", "launches": 2, "maps": 4, "errors": 0,
                       "unsubscribe_status": 0}, "trace end")
    same(cursor, len(rows), "complete trace consumption")
    return {"launches": launches, "tma_maps": 4, "compiled_attributes": ATTRIBUTES}


def check(base):
    reference, expected = measure.references(HERE / "attention-measurement")
    trace_library = capture.read_regular(base / "deepgemm-attention-trace.so")
    same(capture.sha(trace_library), TRACE_LIBRARY_SHA, "actual trace library SHA")
    runs, normalized, generated = {}, [], []
    for index, tag in enumerate("ab"):
        root = base / tag
        receipt = frozen(root / "receipt.json", RUN_PINS[index])
        same(capture.read_regular(base / (tag + ".exit-status")), b"0\n", "process exit")
        same(capture.read_regular(base / (tag + ".stderr.log")), b"", "process stderr")
        same(capture.read_regular(base / (tag + ".stdout.log")).endswith(
             b"status=original-outputs-equal\n"), True, "process stdout status")
        same((receipt["schema_version"], receipt["kind"], receipt["status"], receipt["offline_only"],
              receipt["expected_outputs_uploaded"], receipt["reference_receipt_sha256"]),
             (1, "original-deepgemm-attention-m2-replay", "original-outputs-equal", True, False,
              list(measure.PINS)), "replay scope")
        same(receipt["worker_reference_profile"], reference["implementation"]["worker_reference_profile"],
             "unchanged Worker profile")
        same(receipt["trace_library_sha256"], TRACE_LIBRARY_SHA, "receipt trace library")
        for path, digest in receipt["source_sha256"].items():
            same(capture.sha(capture.read_regular(REPO / path)), digest, "current replay source " + path)
        actual = {name: capture.load_raw(root, receipt["artifacts"][name])
                  for name in ("schedule", "logits_defined")}
        for name, raw in actual.items():
            same(raw, expected[name], "independent original causal output " + name)
        pointers = bindings(receipt)
        trace = capture.read_regular(root / "trace" / "trace.jsonl")
        same((len(trace), capture.sha(trace)),
             (receipt["trace"]["bytes"], receipt["trace"]["sha256"]), "actual trace bytes")
        normalized.append(decode_trace(trace_rows(trace), pointers))
        same(set(receipt["generated_artifacts"]), GENERATED, "generated source/cubin inventory")
        run_generated = {}
        for name, row in receipt["generated_artifacts"].items():
            raw = capture.load_raw(root, row)
            if name.endswith(".cubin"):
                measure.support.require_cuda_elf(raw)
            run_generated[name] = raw
        generated.append(run_generated)
        profile = receipt["worker_reference_profile"]
        runs[tag] = {
            "receipt_sha256": RUN_PINS[index], "trace_sha256": receipt["trace"]["sha256"],
            "schedule_sha256": capture.sha(actual["schedule"]),
            "causal_logits_sha256": capture.sha(actual["logits_defined"]),
            "generated_cubin_sha256": [capture.sha(raw) for name, raw in run_generated.items()
                                         if name.endswith(".cubin")],
            "deepgemm_native_sha256": profile["sources"]["deep_gemm"]["native_artifact"]["sha256"],
        }
    same(normalized[0], normalized[1], "A/B normalized native launches")
    for name in GENERATED:
        if name.endswith(".cu"):
            same(generated[0][name], generated[1][name], "A/B generated source " + name)
    profile_raw = json.dumps(reference["implementation"]["worker_reference_profile"], sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode()
    return {
        "status": "actual-deepgemm-attention-m2-rechecked", "runs": runs,
        "worker_profile_sha256": capture.sha(profile_raw), "trace_library_sha256": TRACE_LIBRARY_SHA,
        "actual_launch": normalized[0], "abi_parameters": [7, 12], "tma_raw_maps": 4,
        "runtime_binding_stride": {"logits": 2304, "cache_page": 8448, "pages": 33},
        "causal_outputs_exact": True, "generated_sources_equal": True,
        "limits": "Original upstream scheduler/logits call admission only; no native Plugin, complete-layer or performance claim.",
    }


def self_test(base):
    def rejects(label, action):
        try:
            action()
        except (RuntimeError, ValueError) as error:
            same(label in str(error), True, "negative reached intended guard")
        else:
            raise ValueError("negative falsely accepted: " + label)

    document = frozen(base / "a" / "receipt.json", RUN_PINS[0])
    actual_pointers = bindings(document)
    original = trace_rows(capture.read_regular(base / "a" / "trace" / "trace.jsonl"))
    rows = copy.deepcopy(original)
    next(row for row in rows if row.get("event") == "launch_enter" and row.get("index") == 1)[
        "parameters"][1]["hex"] = "01090000"
    rejects("logits launch scalars/stride/pages", lambda: decode_trace(rows, actual_pointers))
    rows = copy.deepcopy(original)
    next(row for row in rows if row.get("event") == "tma_enter")["global_address"] = "1"
    rejects("TMA actual address", lambda: decode_trace(rows, actual_pointers))
    rows = copy.deepcopy(original)
    next(row for row in rows if row.get("event") == "abi_query")["offset"] = 1
    rejects("compiled ABI", lambda: decode_trace(rows, actual_pointers))
    rows = copy.deepcopy(original)
    next(row for row in rows if row.get("event") == "attribute_query")["value"] = 0
    rejects("compiled attributes", lambda: decode_trace(rows, actual_pointers))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HERE / "deepgemm-attention-measurement")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(args.directory)
    result = check(args.directory)
    if args.self_test:
        result["self_test_negative_guards"] = ["logits stride", "TMA address", "ABI", "attributes"]
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
