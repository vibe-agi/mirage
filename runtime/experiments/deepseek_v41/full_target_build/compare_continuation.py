"""Locate continuation differences against the explicitly bound reference.

Prefix16 uses the unchanged provider; prefix32 uses the offline chunk Adapter.
This reports evidence, not a new/relaxed numerical qualification policy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from check_continuation import check, schedule
from qualify_prefill2 import canonical, file_record, require, sha
from qualify_prefill16 import MODEL, REVISION, bf16, numerical
from regress_execution import EVIDENCE


def reference_kind(prefix: int, runner: Path) -> str:
    names = ({"official_full_position0_tp2_oracle.py":
              "deepseek-v41-full-prefix16-decode2-official-tp2-reference"}
             if prefix == 16 else {
                 "official_chunked_prefill_tp2_oracle.py":
                 "deepseek-v41-full-prefix32-decode2-chunk16-adapted-tp2-reference",
                 "official_single_route_chunked_tp2_oracle.py":
                 "deepseek-v41-full-prefix32-single-route-chunk16-adapted-tp2-reference"})
    require(prefix in (16, 32) and runner.name in names and
            runner.resolve(strict=True) == (EVIDENCE / runner.name).resolve(strict=True),
            "continuation requires the explicitly selected reference runner")
    return names[runner.name]


def check_router_dispatch(dispatch: dict, helper_sha256: str, wrapper_sha256: str) -> None:
    expected = {
        "kind": "single-provider-router-result",
        "router_evaluations_per_layer": 1,
        "unloaded_expert_guard": True,
        "single_router_evaluation": True,
        "load_and_dispatch_closure": True,
        "chunk_driver_sha256": sha(EVIDENCE / "official_chunked_prefill_tp2_oracle.py"),
        "helper_sha256": helper_sha256,
        "wrapper_sha256": wrapper_sha256,
    }
    require(all(type(dispatch.get(k)) is type(v) and dispatch.get(k) == v
                for k, v in expected.items()), "single-router dispatch provenance differs")


def route_union_metrics(left: np.ndarray, right: np.ndarray) -> dict:
    require(left.shape == right.shape and left.ndim == 3 and left.size > 0,
            "route comparison shape differs")
    sets = [{(layer, int(expert)) for layer, rows in enumerate(values)
             for expert in rows.reshape(-1)} for values in (left, right)]
    overlap = len(sets[0] & sets[1])
    return {"native_unique_routes": len(sets[0]),
            "official_unique_routes": len(sets[1]),
            "route_intersection": overlap,
            "route_agreement": overlap / max(map(len, sets))}


def compare(native: Path, reference: Path, prefill_prefix: int = 16,
            reference_runner: Path | None = None) -> dict:
    reset = check(native, prefill_prefix)
    _, expected_steps = schedule(prefill_prefix)
    base_runner = EVIDENCE / "official_full_position0_tp2_oracle.py"
    runner = reference_runner or base_runner
    expected_kind = reference_kind(prefill_prefix, runner)
    receipt_path = reference / "receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    require(receipt["kind"] == expected_kind
            and receipt["model_id"] == MODEL and receipt["revision"] == REVISION
            and receipt["token_ids"] == reset["execution"]["tokens"]
            and receipt["world_size"] == 2 and receipt["layers"] == 40,
            "official continuation identity/schedule differs")
    continuation = receipt["continuation"]
    require(continuation["prefill_prefix"] == prefill_prefix and
            continuation["decode_positions"] == [prefill_prefix, prefill_prefix + 1] and
            continuation["teacher_forced_tokens"] == prefill_prefix + 2 and
            [(s["start_position"], s["end_position"], s["tokens"])
             for s in continuation["chunks"]] ==
            [(start, start + count - 1, count) for start, count in expected_steps],
            "reference execution chunks differ")
    provider = receipt["reference"]
    for key, name in (("model_py_sha256", "inference/model.py"),
                      ("kernel_py_sha256", "inference/kernel.py"),
                      ("engram_py_sha256", "inference/engram.py"),
                      ("config_sha256", "inference/config.json"),
                      ("tokenizer_sha256", "tokenizer.json")):
        require(provider[key] == sha(EVIDENCE / "bounded-inputs/reference" / name),
                f"official provider changed: {key}")
    require(provider["script_sha256"] == sha(runner)
            and provider["allow_tf32"] is False,
            "official runner/precision differs")
    if prefill_prefix == 32:
        adapter = provider["chunk_adapter"]
        require(adapter["helper_sha256"] == sha(EVIDENCE / "chunked_prefill_reference.py") and
                adapter["base_runner_sha256"] == sha(base_runner) and
                adapter["provider_model_sha256"] == provider["model_py_sha256"] and
                adapter["supported_extension"] == [16, 16] and
                adapter["provider_file_modified"] is False and
                adapter["installed"] is True and
                adapter["provider_modified_in_memory"] is True and
                adapter["provider_revision"] == REVISION and
                provider["execution_mode"] == "chunked-prefill-plus-streaming-decode",
                "offline chunk Adapter provenance differs")
        if runner.name == "official_single_route_chunked_tp2_oracle.py":
            check_router_dispatch(provider["router_dispatch"], adapter["helper_sha256"],
                                  provider["script_sha256"])
    results = {}
    for start, rows in expected_steps:
        position = start + rows - 1
        directory = f"position-{position}"
        files = {}
        for name, expected in reset["outputs"][str(position)].items():
            left, right = native / "cold" / directory / name, reference / directory / name
            record = file_record(right)
            require(record == receipt["files"][f"{directory}/{name}"] and
                    record["bytes"] == expected["bytes"],
                    f"official capture integrity/size differs: {directory}/{name}")
            result = {"native": expected, "official": record,
                      "bit_exact": expected == record}
            if "bf16" in name or "fp32" in name:
                loader = bf16 if "bf16" in name else lambda p: np.fromfile(p, dtype="<f4")
                a, b = loader(left), loader(right)
                require(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite capture")
                result["numerical"] = numerical(a, b)
                if name == "logits_all_fp32.bin":
                    # The frozen C16 agreement gate scores the last row, not
                    # a flattening that can dilute a bad final prediction.
                    result["last_position_numerical"] = numerical(
                        a.reshape(rows, -1)[-1], b.reshape(rows, -1)[-1])
            else:
                dtype = "<i4" if "i32" in name else "<i8"
                a, b = np.fromfile(left, dtype=dtype), np.fromfile(right, dtype=dtype)
                result["mismatch_elements"] = int(np.count_nonzero(a != b))
                if name == "greedy_all_i64.bin":
                    result.update(native_ids=a.tolist(), official_ids=b.tolist())
                if name == "layer_route_ids_i32.bin":
                    a, b = a.reshape(40, rows, 6), b.reshape(40, rows, 6)
                    result["equal_route_sets"] = int(np.all(
                        np.sort(a, axis=-1) == np.sort(b, axis=-1), axis=-1).sum())
                    result["route_rows"] = 40 * rows
                    result["unique_route_union"] = route_union_metrics(a, b)
            if name.startswith("layer_"):
                equal = (a.reshape(40, -1) == b.reshape(40, -1)).all(axis=1)
                result["first_different_layer"] = next(
                    (i for i, same in enumerate(equal) if not same), None)
                result["equal_layers"] = np.flatnonzero(equal).tolist()
                if name in ("layer_input_bf16.bin", "layer_hidden_bf16.bin"):
                    # bf16() expands bits exactly; byte equality also preserves
                    # signed-zero distinctions lost by ordinary float equality.
                    result["first12_layer_prefix_bit_exact"] = (
                        a.reshape(40, -1)[:12].tobytes() ==
                        b.reshape(40, -1)[:12].tobytes())
            files[name] = result
        results[str(position)] = files
    return {"schema_version": 1, "kind": "deepseek-v41-continuation-comparison",
            "native_reset_check": reset,
            "official_receipt": file_record(receipt_path),
            "provider": provider, "results": results,
            "checker": file_record(Path(__file__)),
            "helpers": {name: file_record(Path(__file__).with_name(name)) for name in
                        ("check_continuation.py", "qualify_prefill2.py",
                         "qualify_prefill16.py", "regress_execution.py")},
            "continuation_numeric_qualified": False,
            "long_context_qualified": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefill-prefix", type=int, choices=(16, 32), default=16)
    parser.add_argument("--reference-runner", type=Path)
    args = parser.parse_args()
    result = compare(args.native, args.reference, args.prefill_prefix, args.reference_runner)
    with args.output.open("xb") as stream:
        stream.write(canonical(result))
    for position, files in result["results"].items():
        print(position, json.dumps({name: {k: v for k, v in record.items()
                                          if k not in ("native", "official", "equal_layers")}
                                    for name, record in files.items()}, sort_keys=True))
