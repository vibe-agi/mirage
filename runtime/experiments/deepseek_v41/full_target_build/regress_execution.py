"""Run current C1/C2/C16 and sequential-decode gates on one C16 Package.

Offline acceptance only. Every output must come from a fresh invocation of the
same binary; a historical C2 receipt alone does not qualify a changed cubin.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

from qualify_prefill2 import canonical, file_record, require, sha


EVIDENCE = Path(__file__).resolve().parents[4] / "reports" / (
    "deepseek-v41-flash-admission-20260919"
)
RECEIPTS = {
    "c2": ("modelruntime-batched-prefill2-native",
           "a86006479c0d6f1cc2be6fe6426188dcae96e2574589c4fad759f602933ceb98"),
    "c16": ("modelruntime-batched-prefill16-native",
            "078d3d8c7deeba6b17e3aac235935b655cc9390bbd3c4e4e77274fe3c1df860e"),
}
CASES = {
    "c1": ["19923"],
    "c2": ["--prefill2", "671", "4787"],
    "c16": ["--prefill16", "671", "4787", "13769", "46012", "54994",
            "1060", "270", "41638", "6397", "16", "56518", "705",
            "109029", "6319", "16846", "16"],
    "generation16": ["--generate", "16", "671", "4787"],
}


def expected_outputs() -> dict[str, dict[str, dict[str, object]]]:
    receipts = {}
    for name, (directory, digest) in RECEIPTS.items():
        path = EVIDENCE / directory / "receipt.json"
        require(sha(path) == digest, f"frozen {name} receipt changed")
        receipts[name] = json.loads(path.read_bytes())
    c2 = receipts["c2"]
    return {
        "c1": c2["canonical_c1_regression"],
        "c2": {**c2["outputs"],
               "layer_hidden_bf16.bin": c2["all_layer_hidden_bf16"],
               "routes.tsv": c2["unique_expert_routes"]},
        "c16": receipts["c16"]["native_outputs"],
        "generation16": {"generated_ids_i64.bin": {
            "bytes": 128,
            "sha256": "a76e8b7d0ad37975698211d6be675e6a8b08527bee3c115b6b50c3ba4f7b214b",
        }},
    }


def verify_outputs(directory: Path, expected: dict) -> dict:
    actual = {}
    for name, record in expected.items():
        actual[name] = file_record(directory / name)
        require(all(actual[name][key] == value for key, value in record.items()),
                f"{directory.name}/{name} differs from frozen reference")
    return actual


def run(args: argparse.Namespace) -> dict:
    expected = expected_outputs()
    binary = args.binary.resolve(strict=True)
    activation = args.activation.resolve(strict=True)
    identity = file_record(binary)
    activation_identity = file_record(activation)
    output = args.output.absolute()
    output.mkdir()  # Fail on existing output; never accept reused artifacts.
    env = os.environ.copy()
    require("MIRAGE_DEEPSEEK_DEPLOYMENT" not in env and
            "MIRAGE_DEEPSEEK_PEER_KEY" not in env,
            "this per-layer regression gate requires central execution")
    results = {}
    for name, options in CASES.items():
        env.pop("MIRAGE_DEEPSEEK_TRACE", None)
        if name != "generation16":
            env["MIRAGE_DEEPSEEK_TRACE"] = "1"
        with (output / f"{name}.log").open("xb") as log:
            subprocess.run([str(binary), str(activation), *options,
                            str(output / name)], env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=900)
        require(file_record(binary) == identity and
                file_record(activation) == activation_identity,
                "execution identity changed during regression")
        results[name] = verify_outputs(output / name, expected[name])
        print(f"{name}: {len(results[name])} frozen outputs bit-exact", flush=True)
    receipt = {
        "schema_version": 1,
        "kind": "deepseek-v41-cross-shape-execution-regression",
        "native_binary": identity,
        "activation": activation_identity,
        "runner": file_record(Path(__file__)),
        "verifier_helper": file_record(Path(__file__).with_name("qualify_prefill2.py")),
        "baseline_receipts": {name: digest for name, (_, digest) in RECEIPTS.items()},
        "executions": CASES,
        "outputs": results,
        "all_frozen_outputs_bit_exact": True,
        "long_context_qualified": False,
    }
    (output / "receipt.json").write_bytes(canonical(receipt))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--activation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args()), sort_keys=True))
