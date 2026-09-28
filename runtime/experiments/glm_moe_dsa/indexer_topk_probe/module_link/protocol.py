"""Strict offline linkage of copied CUPTI events; no CUDA calls or name join."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from indexer_topk_probe import support as s

ENTRY = "_ZN4vllm10persistent22persistent_topk_kernelILi2048ELj4EEEvNS0_20PersistentTopKParamsE"
DRIVER_IDS = {
    "cuModuleLoad": 18, "cuModuleLoadData": 19, "cuModuleLoadDataEx": 20,
    "cuModuleLoadFatBinary": 21, "cuModuleUnload": 22, "cuCtxGetCurrent": 304,
    "cuLaunchKernel": 307, "cuLaunchKernel_ptsz": 442, "cuFuncGetModule": 566,
    "cuLaunchKernelEx": 652, "cuLaunchKernelEx_ptsz": 653,
    "cuLibraryLoadData": 678, "cuLibraryLoadFromFile": 679, "cuLibraryUnload": 680,
    "cuLibraryGetModule": 682, "cuKernelGetFunction": 683,
    "cuKernelGetName": 719, "cuKernelGetLibrary": 754,
}
MODULE_LOADS = {"cuModuleLoad", "cuModuleLoadData", "cuModuleLoadDataEx", "cuModuleLoadFatBinary"}
LIBRARY_LOADS = {"cuLibraryLoadData", "cuLibraryLoadFromFile"}
LOADS = MODULE_LOADS | LIBRARY_LOADS
SUBMITS = {"cuLaunchKernel", "cuLaunchKernel_ptsz", "cuLaunchKernelEx", "cuLaunchKernelEx_ptsz"}
QUERIES = ("cuCtxGetCurrent", "cuKernelGetName", "cuKernelGetFunction",
           "cuFuncGetModule", "cuKernelGetLibrary", "cuLibraryGetModule")
COMMON = {"seq", "event", "thread", "call", "parent", "api", "cbid", "correlation",
          "context", "input", "slot", "origin", "query"}
IMAGE_BYTES = 2150816
DISK_SHA256 = "2dc6f4ac1e4371f3ac505691f9d1d5e627b034563c2452bd142c58772ec2af2c"
LOADED_SHA256 = "ff88e51dac9ab30a0f1eef58c9984658a72b9e852c6ff1619a0c439612d26a54"


def fields(row, expected):
    s.require(type(row) is dict and set(row) == set(expected), "trace event fields differ")


def verify_trace(raw):
    """Return event-ID/role edges only after an explicit successful load-return join.

    This validates the foreign observation protocol, not image/source authenticity.
    The directory verifier separately binds the captured bytes to the frozen pair.
    """
    s.require(type(raw) is bytes and len(raw) <= 8 * 1024 * 1024, "trace byte bound exceeded")
    rows = [s.json_value(line) for line in raw.splitlines()]
    s.require(3 <= len(rows) <= 65536, "trace record bound exceeded")
    for seq, row in enumerate(rows, 1):
        s.require(type(row) is dict, "trace record is not an object")
        s.same(row.get("seq"), seq, "trace sequence")
    s.same(rows[0], {"seq": 1, "event": "begin", "schema_version": 1, "cupti_api_version": 130001},
           "observer start")
    s.same(rows[-1], {"seq": len(rows), "event": "end", "launches": 1, "errors": 0,
                      "unsubscribe_status": 0}, "observer completion")
    stacks, calls, exits, resources, unloads, queries = {}, {}, {}, [], [], []
    launch, completion = None, None
    for row in rows[1:-1]:
        thread = s.integer(row.get("thread"), "thread", positive=True, maximum=64)
        stack = stacks.setdefault(thread, [])
        event = row.get("event")
        if event in ("driver_enter", "driver_exit"):
            fields(row, COMMON | ({"status", "output"} if event == "driver_exit" else set()))
            s.require(row["api"] in DRIVER_IDS, "unobserved driver API")
            s.same(row["cbid"], DRIVER_IDS[row["api"]], "driver callback ID")
            for key in ("call", "parent", "correlation", "query"):
                s.integer(row[key], key)
            for key in ("context", "input", "slot"):
                s.pointer(row[key], key)
            if row["api"] in LOADS or row["api"] in QUERIES:
                s.require(row["slot"] != "0", "missing actual output slot")
            else:
                s.same(row["slot"], "0", "non-output driver API slot")
            if row["query"]:
                s.require(launch is not None and completion is None and thread == launch["thread"],
                          "observer query outside the original launch")
                s.same([row["origin"], row["query"]], ["observer-query", len(queries) + 1],
                       "observer query ownership")
            else:
                s.same(row["origin"], "provider-forward" if launch is not None and completion is None
                       else "provider-setup", "provider ownership")
            if event == "driver_enter":
                s.same(row["call"], row["seq"], "unique driver invocation ID")
                s.same(row["parent"], stack[-1] if stack else 0, "driver nesting")
                s.require(len(stack) < 64, "driver nesting bound exceeded")
                calls[row["call"]] = row
                stack.append(row["call"])
            else:
                s.require(stack and stack[-1] == row["call"], "unmatched driver EXIT")
                entered = calls[stack.pop()]
                s.same({key: row[key] for key in COMMON - {"seq", "event"}},
                       {key: entered[key] for key in COMMON - {"seq", "event"}}, "driver ENTER/EXIT pairing")
                s.integer(row["status"], "driver return status")
                s.pointer(row["output"], "copied output handle")
                s.require(row["status"] == 0 or row["output"] == "0", "failed API output was consumed")
                exits[row["call"]] = row
        elif event in ("module_loaded", "module_unload"):
            expected = {"seq", "event", "thread", "parent", "origin", "query", "context", "module_id"}
            fields(row, expected | ({"file", "bytes"} if event == "module_loaded" else set()))
            s.same(row["parent"], stack[-1] if stack else 0, "resource callback stack")
            s.pointer(row["context"], "resource context")
            s.integer(row["module_id"], "CUPTI module ID", maximum=(1 << 32) - 1)
            if stack:
                s.same([row["origin"], row["query"]],
                       [calls[stack[-1]]["origin"], calls[stack[-1]]["query"]], "resource callback ownership")
            else:
                s.same([row["origin"], row["query"]], ["provider-setup", 0], "unscoped resource ownership")
            if event == "module_loaded":
                s.same(row["file"], f"module-{row['seq']}.cubin", "resource file name")
                s.integer(row["bytes"], "resource image bytes", positive=True, maximum=128 * 1024 * 1024)
                s.require(row["bytes"] >= 64, "resource image is shorter than an ELF64 header")
                s.require(not any((other["context"], other["module_id"]) ==
                                  (row["context"], row["module_id"]) for other in resources),
                          "CUPTI module ID is reused within this observation")
                resources.append(row)
            else:
                unloads.append(row)
        elif event == "launch_begin":
            fields(row, {"seq", "event", "thread", "kernel", "stream", "grid", "block", "shared_bytes"})
            s.require(launch is None and not stack, "multiple or nested original launches")
            s.require(s.pointer(row["kernel"], "original CUkernel") > 0, "null original CUkernel")
            s.same([row["stream"], row["grid"], row["block"], row["shared_bytes"]],
                   ["0", [1, 1, 1], [1024, 1, 1], 35968], "frozen original launch geometry")
            launch = row
        elif event == "query":
            fields(row, {"seq", "event", "thread", "query", "api", "input", "output", "status"})
            s.require(launch is not None and completion is None and thread == launch["thread"] and not stack,
                      "query completion outside its launch")
            s.require(len(queries) < len(QUERIES), "extra observer query")
            s.same([row["query"], row["api"], row["status"]],
                   [len(queries) + 1, QUERIES[len(queries)], 0], "query order/status")
            s.pointer(row["input"], "query input")
            s.require(s.pointer(row["output"], "query output") > 0, "null query result")
            matching = [call for call in calls.values() if call["thread"] == thread and
                        call["origin"] == "observer-query" and call["query"] == row["query"] and
                        call["api"] == row["api"]]
            s.require(len(matching) == 1, "observer query lacks one actual driver ENTER/EXIT")
            call = matching[0]
            result = exits.get(call["call"], {})
            s.same([call["input"], result.get("output"), result.get("status")],
                   [row["input"], row["output"], 0], "query result differs from copied driver return")
            queries.append({**row, "call": call["call"], "context": call["context"]})
        elif event == "launch_end":
            fields(row, {"seq", "event", "thread", "entry", "status"})
            s.require(launch is not None and completion is None and not stack and thread == launch["thread"],
                      "unmatched original launch completion")
            s.same([row["entry"], row["status"], len(queries)], [ENTRY, 0, 6], "original launch completion")
            completion = row
        else:
            raise s.CaptureError("unknown or failed observer event")
    s.require(launch is not None and completion is not None and all(not stack for stack in stacks.values()),
              "incomplete callback/launch trace")
    context, _, function, module, library, library_module = [row["output"] for row in queries]
    kernel = launch["kernel"]
    s.same([row["input"] for row in queries], ["0", kernel, kernel, function, kernel, library],
           "actual kernel/function/library query inputs")
    s.same([row["context"] for row in queries], [context] * 6, "query context stability")
    s.same(module, library_module, "two query chains have different modules")
    submits = [row for row in calls.values() if row["origin"] == "provider-forward" and row["api"] in SUBMITS]
    s.require(submits, "no actual provider driver submission")
    for row in submits:
        s.require(row["thread"] == launch["thread"] and row["context"] == context and
                  row["input"] in (kernel, function) and exits[row["call"]]["status"] == 0,
                  "actual provider submitted a different kernel/context or failed")
    submission_ids = {row["call"] for row in submits}
    s.require(sum(row["parent"] not in submission_ids for row in submits) == 1,
              "multiple independent provider submissions")
    candidates = []
    for resource in resources:
        owner = resource["parent"]
        while owner and calls[owner]["api"] not in LOADS:
            owner = calls[owner]["parent"]
        if not owner:
            continue
        call, result = calls[owner], exits[owner]
        target = module if call["api"] in MODULE_LOADS else library
        if result["status"] == 0 and result["output"] == target:
            siblings = [other for other in resources if other["parent"] == resource["parent"]]
            s.require(len(siblings) == 1 and resource["context"] == context and call["context"] == context,
                      "load-return does not have one same-context module resource")
            s.require(result["seq"] < completion["seq"], "module load completed after the original call")
            candidates.append((resource, call))
    s.require(len(candidates) == 1, "no unique explicit load-return association; names/time are insufficient")
    resource, load = candidates[0]
    s.require(not any(row["context"] == context and row["module_id"] == resource["module_id"]
                      for row in unloads), "associated CUPTI module has an unload event")
    s.require(not any((row["api"] == "cuModuleUnload" and row["input"] == module) or
                      (row["api"] == "cuLibraryUnload" and row["input"] == library)
                      for row in calls.values()), "associated CUDA module/library has an unload call")
    return {"method": "module-load-return" if load["api"] in MODULE_LOADS else "library-load-return",
            "load_call": load["call"], "load_origin": load["origin"], "resource_event": resource["seq"],
            "module_id": resource["module_id"], "image_file": resource["file"], "image_bytes": resource["bytes"],
            "query_calls": [row["call"] for row in queries], "submission_calls": sorted(submission_ids),
            "entry": ENTRY, "two_query_chains_same_module": True, "opaque_handles_are_identity": False,
            "raw_trace_sha256": s.digest(raw)}


def verify_directory(directory, disk_cubin):
    """Bind one complete linkage trace to Main's exact, unmodified ELF pair.

    The caller must bind this observer's source/build and the original provider
    invocation separately. This function never publishes or relabels a receipt.
    """
    s.verify_shared_sources()
    directory = Path(directory)
    raw = s.read_regular(directory / "trace.jsonl", 8 * 1024 * 1024)
    linked = verify_trace(raw)
    loaded_path = directory / linked["image_file"]
    loaded = s.read_regular(loaded_path, IMAGE_BYTES)
    s.same([linked["image_bytes"], len(loaded), s.digest(loaded)],
           [IMAGE_BYTES, IMAGE_BYTES, LOADED_SHA256], "frozen loaded image")
    disk = s.read_regular(disk_cubin, IMAGE_BYTES)
    s.same([len(disk), s.digest(disk)], [IMAGE_BYTES, DISK_SHA256], "frozen original disk image")
    s.require_cuda_elf(loaded)
    s.require_cuda_elf(disk)
    s.require(disk[:49] == loaded[:49] and disk[49] == 120 and loaded[49] == 121 and
              disk[50:] == loaded[50:], "known exact ELF pair differs outside its one observed byte")
    s.require(s.read_regular(directory / "trace.jsonl", 8 * 1024 * 1024) == raw, "private trace changed")
    s.require(s.read_regular(loaded_path, IMAGE_BYTES) == loaded, "loaded image changed")
    s.require(s.read_regular(disk_cubin, IMAGE_BYTES) == disk, "original disk image changed")
    s.verify_shared_sources()
    return {"schema_version": 1, "kind": "original-topk-module-link-verification", "link": linked,
            "disk_image": {"bytes": IMAGE_BYTES, "sha256": DISK_SHA256},
            "loaded_image": {"bytes": IMAGE_BYTES, "sha256": LOADED_SHA256},
            "exact_differences": [{"offset": 49, "disk": 120, "loaded": 121}],
            "images_modified_or_normalized": False, "original_provider_dso_sha256": s.DSO_SHA256,
            "caller_must_bind_original_provider_and_observer_build": True,
            "producer_publication_qualified": False, "full_selector_qualified": False,
            "nonshortcut_topk_qualified": False, "full_layer_qualified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--disk-cubin", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = verify_directory(args.private, args.disk_cubin)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"TopK module link rejected: {error}\n")
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
