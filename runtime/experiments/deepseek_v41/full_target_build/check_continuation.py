"""Check C16 -> scalar capture completeness/reset stability, not its Oracle."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

from qualify_prefill2 import canonical, file_record, require
from regress_execution import CASES, expected_outputs


ROW_BYTES = {
    "layer_input_bf16.bin": 40 * 4 * 5120 * 2,
    "layer_hidden_bf16.bin": 40 * 4 * 5120 * 2,
    "layer_route_ids_i32.bin": 40 * 6 * 4,
    "engram_hashes_i64.bin": 2 * 24 * 8,
    "engram_gate_layer1_fp32.bin": 4 * 4,
    "engram_gate_layer14_fp32.bin": 4 * 4,
    "engram_kv_layer1_bf16.bin": 5 * 5120 * 2,
    "engram_kv_layer14_bf16.bin": 5 * 5120 * 2,
    "final_hidden_bf16.bin": 5120 * 2,
    "logits_all_fp32.bin": 129280 * 4,
    "greedy_all_i64.bin": 8,
}
KV_FILE = "layer_attention_kv_bf16.bin"


def schedule(prefill_prefix: int = 16) -> tuple[list[int], list[tuple[int, int]]]:
    require(prefill_prefix in (16, 32), "only 16/32-token diagnostic prefixes are admitted")
    tokens = list(map(int, CASES["c16"][1:])) * (prefill_prefix // 16) + [1, 16]
    steps = [(pos, 16) for pos in range(0, prefill_prefix, 16)] + [
        (prefill_prefix, 1), (prefill_prefix + 1, 1)]
    return tokens, steps


def check(root: Path, prefill_prefix: int = 16) -> dict:
    tokens, expected_steps = schedule(prefill_prefix)
    execution = json.loads((root / "execution.json").read_bytes())
    require(execution["numeric_qualified"] is False,
            "a diagnostic capture cannot claim numerical qualification")
    require(execution["tokens"] == tokens,
            "continuation token schedule differs")
    steps = execution["steps"]
    require([(s["pass"], s["position"], s["tokens"]) for s in steps] ==
            [(p, pos, count) for p in range(2)
             for pos, count in expected_steps],
            "continuation execution schedule differs")
    first_pass_end = len(expected_steps) - 1
    require(execution["reset_expert_io_bytes"] == 0 and
            all(s["faults"] == steps[first_pass_end]["faults"] and
                s["filesystem_bytes"] == steps[first_pass_end]["filesystem_bytes"]
                for s in steps[len(expected_steps):]), "reset replay performed new Expert I/O")
    outputs = {}
    for start, count in expected_steps:
        position = start + count - 1
        records = []
        for run in ("cold", "reset"):
            directory = root / run / f"position-{position}"
            sizes = {name: count * size for name, size in ROW_BYTES.items()}
            sizes[KV_FILE] = 40 * 641 * 512 * 2
            require({p.name for p in directory.iterdir()} == set(sizes),
                    "continuation capture inventory differs")
            current = {name: file_record(directory / name) for name in sizes}
            require(all(current[name]["bytes"] == size for name, size in sizes.items()),
                    "continuation capture size differs")
            records.append(current)
        require(records[0] == records[1], f"position {position} reset is not bit-exact")
        outputs[str(position)] = records[0]
    frozen = expected_outputs()["c16"]
    prefix = outputs["15"]
    common = sorted(set(prefix) & set(frozen))
    require(len(common) == 8 and all(prefix[name] == frozen[name] for name in common),
            "continuation prefix differs from frozen C16 reference")
    return {
        "schema_version": 1,
        "kind": "deepseek-v41-prefill-decode-reset-check",
        "checker": file_record(Path(__file__)),
        "helpers": {name: file_record(Path(__file__).with_name(name)) for name in
                    ("qualify_prefill2.py", "regress_execution.py")},
        "execution": execution,
        "frozen_c16_artifacts": common,
        "outputs": outputs,
        "all_reset_outputs_bit_exact": True,
        "fresh_invocation": False,
        "continuation_numeric_qualified": False,
        "long_context_qualified": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--activation", type=Path)
    parser.add_argument("--prefill-prefix", type=int, choices=(16, 32), default=16)
    args = parser.parse_args()
    require((args.binary is None) == (args.activation is None),
            "fresh execution requires both binary and activation")
    execution_identity = None
    if args.binary is not None:
        binary = args.binary.resolve(strict=True)
        activation = args.activation.resolve(strict=True)
        require(not args.capture.exists() and not args.capture.is_symlink() and
                args.capture.parent.is_dir(), "fresh capture directory must not exist")
        require("MIRAGE_DEEPSEEK_DEPLOYMENT" not in os.environ and
                "MIRAGE_DEEPSEEK_PEER_KEY" not in os.environ,
                "continuation trace requires central execution")
        execution_identity = {"binary": file_record(binary),
                              "activation": file_record(activation)}
        command = [str(binary), str(activation), "--prefill16-decode",
                   *map(str, schedule(args.prefill_prefix)[0]), str(args.capture)]
        with args.output.with_suffix(".log").open("xb") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=900)
        require(execution_identity == {"binary": file_record(binary),
                                        "activation": file_record(activation)},
                "continuation execution identity changed")
    result = check(args.capture, args.prefill_prefix)
    if execution_identity is not None:
        result.update(fresh_invocation=True, execution_identity=execution_identity,
                      exit_status=0)
    with args.output.open("xb") as stream:
        stream.write(canonical(result))
    print(f"{12 * len(result['outputs'])} captures bit-exact after reset; "
          "frozen C16 prefix preserved; Oracle pending")
