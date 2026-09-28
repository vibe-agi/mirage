"""Measure aligned-C16 cold/reset captures and their explicitly adapted Oracle.

Reports evidence only. A long working set may cause reset cache misses; all
captured numerical bytes must still repeat. No serving qualification is granted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
from pathlib import Path
import sys

import numpy as np

from check_continuation import ROW_BYTES, KV_FILE
from compare_continuation import check_router_dispatch
from qualify_prefill2 import canonical, file_record, require, sha
from qualify_prefill16 import MODEL, REVISION, bf16
from regress_execution import EVIDENCE, expected_outputs

sys.path.insert(0, str(EVIDENCE))
import aligned_prefill_reference as adapter
import official_aligned_prefill_tp2_oracle as oracle


BOUNDARY_FIELDS = {
    "layer_attention_bf16.bin": "attention_hidden_bf16.bin",
    "layer_attention_norm_bf16.bin": "attention_norm_bf16.bin",
    "layer_attention_output_bf16.bin": "attention_output_bf16.bin",
    "layer_attention_pre_fp32.bin": "attention_pre_fp32.bin",
    "layer_ffn_comb_fp32.bin": "ffn_comb_fp32.bin",
    "layer_ffn_input_bf16.bin": "ffn_input_bf16.bin",
    "layer_ffn_post_fp32.bin": "ffn_post_fp32.bin",
    "layer_ffn_pre_norm_bf16.bin": "ffn_pre_norm_bf16.bin",
    "layer_pre_mix_fp32.bin": "pre_mix_fp32.bin",
    "layer_shared_bf16.bin": "shared_bf16.bin",
}


def execution_schedule(execution):
    tokens, prefix = execution["tokens"], execution["prefill_tokens"]
    chunks = oracle.chunks(prefix, tokens)
    require(execution["numeric_qualified"] is False and
            execution["reset_requires_zero_expert_io"] is False and
            type(execution["kv_trace_rows"]) is int and
            type(execution["decode_tokens"]) is int and
            execution["kv_trace_rows"] == adapter.KV_TRACE_ROWS and
            execution["decode_tokens"] == len(tokens) - prefix,
            "aligned execution contract differs")
    steps = execution["steps"]
    require(all(type(s[k]) is int for s in steps for k in ("pass", "position", "tokens")),
            "step coordinates must be integers")
    require([(s["pass"], s["position"], s["tokens"]) for s in steps] ==
            [(p, start, end - begin) for p in (0, 1) for start, begin, end in chunks],
            "aligned execution steps differ")
    previous = {"faults": 0, "filesystem_bytes": 0}
    for step in steps:
        require(type(step["elapsed_ns"]) is int and step["elapsed_ns"] > 0,
                "invalid step duration")
        for key in previous:
            require(type(step[key]) is int and step[key] >= previous[key],
                    "nonmonotonic Expert I/O counters")
            previous[key] = step[key]
    require(type(execution["reset_expert_io_bytes"]) is int and
            execution["reset_expert_io_bytes"] ==
            steps[-1]["filesystem_bytes"] - steps[len(chunks) - 1]["filesystem_bytes"],
            "reported reset I/O differs from actual counters")
    return chunks


def run(capture, reference=None):
    execution = json.loads((capture / "execution.json").read_bytes())
    chunks = execution_schedule(execution)
    outputs = {}
    for start, begin, end in chunks:
        count, position = end - begin, end - 1
        sizes = {name: count * size for name, size in ROW_BYTES.items()}
        sizes[KV_FILE] = 40 * adapter.KV_TRACE_ROWS * 512 * 2
        pair = []
        for pass_name in ("cold", "reset"):
            root = capture / pass_name / f"position-{position}"
            require({p.name for p in root.iterdir()} == set(sizes),
                    "aligned capture inventory differs")
            records = {name: file_record(root / name) for name in sizes}
            require(all(records[name]["bytes"] == size for name, size in sizes.items()),
                    "aligned capture size differs")
            pair.append(records)
        require(pair[0] == pair[1], f"reset numerical bytes differ at {position}")
        outputs[str(position)] = pair[0]
    frozen = expected_outputs()["c16"]
    common = set(outputs["15"]) & set(frozen)
    require(len(common) == 8 and all(outputs["15"][n] == frozen[n] for n in common),
            "aligned first chunk changed the canonical C16 outputs")
    result = {"schema_version": 1, "kind": "deepseek-v41-aligned-prefill-comparison",
              "execution": execution, "outputs": outputs,
              "all_reset_outputs_bit_exact": True, "fresh_invocation": False,
              "numeric_qualified": False, "long_context_qualified": False,
              "checker": file_record(Path(__file__))}
    if reference is None:
        return result
    receipt_path = reference / "receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    require(receipt["kind"] == "deepseek-v41-aligned-c16-tp2-reference" and
            receipt["model_id"] == MODEL and receipt["revision"] == REVISION and
            receipt["world_size"] == 2 and receipt["layers"] == 40 and
            receipt["token_ids"] == execution["tokens"], "aligned reference identity differs")
    provider = receipt["reference"]
    require(provider["script_sha256"] == sha(Path(oracle.__file__)) and
            provider["chunk_adapter"] == adapter.provenance() and
            provider["execution_controls"] == oracle.CONTROLS and
            provider["execution_mode"] == "aligned-c16-prefill-plus-streaming-decode" and
            provider["allow_tf32"] is False,
            "aligned reference provider/configuration differs")
    check_router_dispatch(provider["router_dispatch"], adapter.BOUNDED_SHA256,
                          oracle.ROUTED_SHA256)
    require(receipt["continuation"]["prefill_prefix"] == execution["prefill_tokens"] and
            receipt["continuation"]["teacher_forced_tokens"] == len(execution["tokens"]) and
            receipt["continuation"]["decode_positions"] ==
            list(range(execution["prefill_tokens"], len(execution["tokens"]))),
            "reference prefix/tail contract differs")
    nodes = receipt["runtime"]["nodes"]
    require(len(nodes) == 2 and [n["rank"] for n in nodes] == [0, 1] and
            all(nodes[0][key] == nodes[1][key] for key in
                ("selected_experts", "routes", "continuation_traces", "prefix_boundaries")),
            "reference TP2 ranks diverge")
    diagnostic = reference.with_name(reference.name + "-rank0-diagnostic") / "prefix-boundaries"
    boundary_exact = 0
    for _, begin, end in chunks:
        position, count = end - 1, end - begin
        cold = capture / "cold" / f"position-{position}-boundaries"
        reset = capture / "reset" / f"position-{position}-boundaries"
        require(cold.is_dir() and reset.is_dir(), "aligned native boundary taps are missing")
        for native_name, reference_name in BOUNDARY_FIELDS.items():
            # The C16 pre_mix tap is allocated but only scalar execution writes it.
            if count == 16 and native_name == "layer_pre_mix_fp32.bin":
                continue
            native_path, reset_path = cold / native_name, reset / native_name
            require(file_record(native_path) == file_record(reset_path),
                    "aligned boundary reset differs: " + native_name)
            with native_path.open("rb") as stream, mmap.mmap(
                    stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
                require(len(data) % 40 == 0, "aligned native boundary layer stride differs")
                row_bytes = len(data) // 40
                for layer in range(4):
                    name = f"position-{position}-layer-{layer}-{reference_name}"
                    expected = file_record(diagnostic / name)
                    require(expected["bytes"] == row_bytes and
                            expected["sha256"] == nodes[0]["prefix_boundaries"][name] and
                            hashlib.sha256(data[layer * row_bytes:(layer + 1) * row_bytes]).hexdigest() ==
                            expected["sha256"], "aligned boundary differs: " + name)
                    boundary_exact += 1
    for key, name in (("model_py_sha256", "inference/model.py"),
                      ("kernel_py_sha256", "inference/kernel.py"),
                      ("engram_py_sha256", "inference/engram.py"),
                      ("config_sha256", "inference/config.json"),
                      ("tokenizer_sha256", "tokenizer.json"),
                      ("index_sha256", "model.safetensors.index.json")):
        require(provider[key] == sha(EVIDENCE / "bounded-inputs/reference" / name),
                "pinned provider file differs: " + name)
    require([(s["start_position"], s["end_position"], s["tokens"], s["attention_kv_rows"])
             for s in receipt["continuation"]["chunks"]] ==
            [(p, b - 1, b - a, oracle.kv_rows(p, b - a)) for p, a, b in chunks],
            "reference chunk/attention-row schedule differs")
    differences = {}
    exact = 0
    for position, records in outputs.items():
        for name, actual in records.items():
            relative = f"position-{position}/{name}"
            expected = file_record(reference / relative)
            require(expected == receipt["files"][relative] and
                    expected["bytes"] == actual["bytes"], "reference payload differs: " + relative)
            same = actual == expected
            exact += int(same)
            load = bf16 if "bf16" in name else lambda p: np.fromfile(
                p, dtype="<f4" if "fp32" in name else "<i4" if "i32" in name else "<i8")
            a, b = load(capture / "cold" / relative), load(reference / relative)
            require(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite capture: " + relative)
            if not same:
                detail = {"native": actual, "reference": expected,
                          "different_elements": int(np.count_nonzero(a != b))}
                if name.startswith("layer_"):
                    equal = (a.reshape(40, -1) == b.reshape(40, -1)).all(axis=1)
                    detail["first_different_layer"] = next(
                        (i for i, value in enumerate(equal) if not value), None)
                differences[relative] = detail
    result.update(reference_receipt=file_record(receipt_path),
                  bit_exact_artifacts=exact, total_artifacts=sum(map(len, outputs.values())),
                  differences=differences, boundary_exact_artifacts=boundary_exact)
    return result


def self_test():
    from copy import deepcopy
    chunks = oracle.chunks(64, [1] * 66)
    e = {"tokens": [1] * 66, "prefill_tokens": 64, "decode_tokens": 2,
         "numeric_qualified": False, "kv_trace_rows": 655,
         "reset_requires_zero_expert_io": False,
         "reset_expert_io_bytes": len(chunks) * 4096,
         "steps": [{"pass": p, "position": start, "tokens": end - begin,
                    "elapsed_ns": 1, "faults": p * len(chunks) + i + 1,
                    "filesystem_bytes": (p * len(chunks) + i + 1) * 4096}
                   for p in (0, 1) for i, (start, begin, end) in enumerate(chunks)]}
    assert execution_schedule(e) == chunks
    for change in (lambda v: v.update(reset_expert_io_bytes=0),
                   lambda v: v["steps"].pop(),
                   lambda v: v["steps"][-1].update(filesystem_bytes=-1),
                   lambda v: v["steps"][0].update(tokens=True),
                   lambda v: v.update(kv_trace_rows=641)):
        invalid = deepcopy(e)
        change(invalid)
        try:
            execution_schedule(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid schedule/false zero-I/O claim admitted")
    print("aligned checker: real cache reloads accepted; false accounting, shapes and schedules rejected")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("capture", type=Path)
        parser.add_argument("output", type=Path)
        parser.add_argument("--reference", type=Path)
        args = parser.parse_args()
        result = run(args.capture, args.reference)
        with args.output.open("xb") as stream:
            stream.write(canonical(result))
        print(json.dumps({k: v for k, v in result.items() if k in (
            "all_reset_outputs_bit_exact", "numeric_qualified", "bit_exact_artifacts",
            "total_artifacts", "boundary_exact_artifacts", "differences")}, sort_keys=True))
