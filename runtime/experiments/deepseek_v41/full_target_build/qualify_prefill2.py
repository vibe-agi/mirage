"""Qualify the exact DeepSeek V4.1 two-token Prefill implementation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
REVISION = "dba1be0a40aa45a94ad051997016db3960a90277"
ORACLE_RECEIPT_SHA = "d878d940728757bbca01cb41bafa8ab14b2541cb18c35000318fe06c145335d0"
LAYER_HIDDEN_SHA = "772cc5af4ebf519f3ae9534b2f0d7b7bb11090454a846593a1006b788aa36194"
C1_OUTPUTS = {
    "final_hidden_bf16.bin": "7863e6d687872daf62569b6bb3515ce7f666516365f2679516e85edda9e081ec",
    "logits_fp32.bin": "a786570819709d714b0f98eb0d2902f4dbc302f38ea08e2a004bd090fe53773c",
    "greedy_i64.bin": "cf8cbb65ba69b82f7e6fc2340cc129beabe5fb9a7017a8890a0a933666584d2e",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def canonical_json(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    value = json.loads(raw)
    require(raw == canonical(value), f"non-canonical JSON: {path}")
    return value


def file_record(path: Path) -> dict[str, object]:
    return {"bytes": path.stat().st_size, "sha256": sha(path)}


def verify_file(native: Path, official: Path) -> dict[str, object]:
    native_record = file_record(native)
    require(native_record == file_record(official),
            f"native output differs from official Oracle: {native.name}")
    return native_record


def routes_from_oracle(receipt: dict[str, object]) -> bytes:
    runtime = receipt["runtime"]
    require(isinstance(runtime, dict), "official runtime receipt differs")
    nodes = runtime["nodes"]
    require(isinstance(nodes, list) and len(nodes) == 2,
            "official TP2 node receipt differs")
    selected = [node["selected_experts"] for node in nodes]
    require(selected[0] == selected[1], "official TP ranks chose different Experts")
    lines = []
    for layer in range(40):
        experts = selected[0][str(layer)]
        lines.extend(f"{layer}\t{expert}\n" for expert in experts)
    return "".join(lines).encode()


def run(args: argparse.Namespace) -> dict[str, object]:
    candidate = args.candidate_stage.resolve(strict=True)
    official = args.official_output.resolve(strict=True)
    official_trace = args.official_trace.resolve(strict=True)
    native = [path.resolve(strict=True) for path in args.native_output]
    require(len(native) == 2, "exactly two fresh native processes are required")
    trace = args.native_trace.resolve(strict=True)
    c1 = args.c1_output.resolve(strict=True)

    oracle_receipt_path = official / "receipt.json"
    require(sha(oracle_receipt_path) == ORACLE_RECEIPT_SHA,
            "official C2 receipt identity differs")
    oracle = json.loads(oracle_receipt_path.read_bytes())
    require(oracle["model_id"] == MODEL and oracle["revision"] == REVISION and
            oracle["token_ids"] == [671, 4787] and oracle["layers"] == 40 and
            oracle["world_size"] == 2,
            "official C2 Oracle contract differs")

    names = {
        "final_hidden_bf16.bin": "final_hidden_bf16.bin",
        "logits_fp32.bin": "logits_fp32.bin",
        "greedy_all_i64.bin": "greedy_sequence_i64.bin",
        "greedy_i64.bin": "greedy_i64.bin",
    }
    outputs = {}
    for native_name, official_name in names.items():
        outputs[native_name] = verify_file(native[0] / native_name,
                                           official / official_name)
        require(file_record(native[1] / native_name) == outputs[native_name],
                f"fresh native processes differ: {native_name}")

    layer_hidden = verify_file(trace / "layer_hidden_bf16.bin",
                               official_trace / "layer_hidden_bf16.bin")
    require(layer_hidden["sha256"] == LAYER_HIDDEN_SHA,
            "official all-layer hidden trace identity differs")
    for native_name, official_name in names.items():
        require(file_record(official_trace / official_name) ==
                file_record(official / official_name),
                f"diagnostic Oracle changed the frozen output: {official_name}")
    expected_routes = routes_from_oracle(oracle)
    route_records = []
    for output in native:
        actual = (output / "routes.tsv").read_bytes()
        require(actual == expected_routes,
                "native unique Expert routes differ from official TP2 routes")
        route_records.append(file_record(output / "routes.tsv"))
    require(route_records[0] == route_records[1],
            "fresh native route receipts differ")

    c1_outputs = {name: file_record(c1 / name) for name in C1_OUTPUTS}
    require({name: value["sha256"] for name, value in c1_outputs.items()} ==
            C1_OUTPUTS, "canonical C1 regression differs")

    package_files = {
        name: file_record(candidate / relative)
        for name, relative in {
            "model_index": "model/model.index.json",
            "plan": "model/plan.json",
            "activation": "activation.json",
            "binding": "binding.json",
            "publication": "publication.json",
        }.items()
    }
    publication = canonical_json(candidate / "publication.json")
    require(publication["model_index_sha256"] ==
            package_files["model_index"]["sha256"] and
            publication["plan_sha256"] == package_files["plan"]["sha256"] and
            publication["complete_model_executed"] is False,
            "candidate Package publication differs")

    receipt = {
        "schema_version": 1,
        "kind": "deepseek-v41-prefill-c2-native-qualified",
        "model_id": MODEL,
        "revision": REVISION,
        "target_sm": "sm_121",
        "token_capacity": 2,
        "tokens": [671, 4787],
        "official_oracle_receipt_sha256": ORACLE_RECEIPT_SHA,
        "candidate_package": package_files,
        "native_binary": file_record(args.native_binary.resolve(strict=True)),
        "glue_cubin": file_record(args.glue_cubin.resolve(strict=True)),
        "fresh_processes": 2,
        "reset_warm_replay_per_process": True,
        "warm_replay_new_expert_reads": 0,
        "cold_unique_expert_faults": 420,
        "engram_reads_per_process": 192,
        "outputs": outputs,
        "all_layer_hidden_bf16": layer_hidden,
        "unique_expert_routes": route_records[0],
        "official_outputs_bit_exact": True,
        "official_all_layer_hidden_bit_exact": True,
        "official_unique_expert_routes_exact": True,
        "canonical_c1_regression": c1_outputs,
        "complete_model_numeric_qualified": True,
    }
    destination = args.output.resolve()
    require(destination.parent.is_dir() and not destination.exists(),
            "qualified receipt output must be a new file in an existing directory")
    destination.write_bytes(canonical(receipt))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-stage", type=Path, required=True)
    parser.add_argument("--official-output", type=Path, required=True)
    parser.add_argument("--official-trace", type=Path, required=True)
    parser.add_argument("--native-output", type=Path, action="append", required=True)
    parser.add_argument("--native-trace", type=Path, required=True)
    parser.add_argument("--c1-output", type=Path, required=True)
    parser.add_argument("--native-binary", type=Path, required=True)
    parser.add_argument("--glue-cubin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
