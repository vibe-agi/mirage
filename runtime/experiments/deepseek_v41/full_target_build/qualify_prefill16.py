"""Qualify the deterministic DeepSeek V4.1 C16 canonical execution path."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
REVISION = "dba1be0a40aa45a94ad051997016db3960a90277"
TOKENS = [
    671, 4787, 13769, 46012, 54994, 1060, 270, 41638,
    6397, 16, 56518, 705, 109029, 6319, 16846, 16,
]
CANDIDATE_ROOT_SHA = "f0afa144b713ae44d456e750d0e5a9ef1096226db22484b8f31c4be968394b58"
CANDIDATE_PLAN_SHA = "2f0d11756f932344b7e4c99058e0bf7b6f6900e95ceb701d219ec4cef4e1423a"
CANDIDATE_RECEIPT_SHA = "eb22199abe306511927d7bc7d13d666b5c96ea9d0173ce9a743c24e2b9237e83"
NATIVE_BINARY_SHA = "60a979627141c43e6953c013d7d3c2931711a2e41204e45f7c99ac46c1a569b9"
GLUE_CUBIN_SHA = "273b24f82f51f4f37c587a9af2e1458b1c6810bd382bb92fedc39716b703d732"
C16_GLUE_CUBIN_SHA = "fe6674afa980226d4f96b7d2f06eeea5bce04ff9dc4ccd120322f50c298f957f"
C2_RECEIPT_SHA = "a86006479c0d6f1cc2be6fe6426188dcae96e2574589c4fad759f602933ceb98"
CANONICAL_CORE_SHA = {
    "final_hidden_bf16.bin": "7d74af1968b4f67b0a3952aad68c65667a0fb4f54a91683f354d105315cd85f7",
    "layer_hidden_bf16.bin": "4757acf6d75189e616849187b9220d9b120fec64c3be11e66bea5f13866cb75e",
    "logits_fp32.bin": "892c2630d7bd092b4af334bb6bf35d2619653b694e8dc0516a99859acd9908df",
    "greedy_all_i64.bin": "f76045509c44a8f409f71080ec7147da3b2c139cf7d9d00e8a14333f294ccb47",
    "greedy_i64.bin": "7c9fa136d4413fa6173637e883b6998d32e1d675f88cddff9dcbcf331820f4b8",
    "routes.tsv": "de76faa96b3abf836328f3080cf0df9f87f96d57910a3665acf19e7eebadc280",
}
TRACE_NAMES = (
    "engram_gate_layer14_fp32.bin", "engram_gate_layer1_fp32.bin",
    "engram_kv_layer14_bf16.bin", "engram_kv_layer1_bf16.bin",
    "final_hidden_bf16.bin", "greedy_all_i64.bin", "greedy_i64.bin",
    "layer_attention_bf16.bin", "layer_attention_mixes_fp32.bin",
    "layer_attention_output_bf16.bin", "layer_attention_pre_fp32.bin",
    "layer_attention_raw_mixes_fp32.bin", "layer_ffn_comb_fp32.bin",
    "layer_ffn_input_bf16.bin", "layer_ffn_mixes_fp32.bin",
    "layer_ffn_post_fp32.bin", "layer_ffn_pre_norm_bf16.bin",
    "layer_ffn_raw_mixes_fp32.bin", "layer_hidden_bf16.bin",
    "layer_input_bf16.bin", "layer_routed_fp32.bin",
    "layer_shared_bf16.bin", "logits_fp32.bin", "routes.tsv",
)
OFFICIAL_FILES = (
    "final_hidden_bf16.bin", "greedy_i64.bin", "greedy_sequence_i64.bin",
    "layer_hidden_bf16.bin", "layer_input_bf16.bin",
    "layer_pre_mix_fp32.bin", "logits_fp32.bin", "receipt.json",
)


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


def json_file(path: Path) -> dict[str, object]:
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), f"JSON root is not an object: {path}")
    return value


def file_record(path: Path) -> dict[str, object]:
    return {"bytes": path.stat().st_size, "sha256": sha(path)}


def records(root: Path, names: tuple[str, ...]) -> dict[str, dict[str, object]]:
    actual = {path.name for path in root.iterdir() if path.is_file()}
    require(actual == set(names), f"unexpected evidence files in {root}")
    return {name: file_record(root / name) for name in names}


def official_receipt(root: Path, layers: int) -> dict[str, object]:
    receipt = json_file(root / "receipt.json")
    require(
        receipt["kind"] == "deepseek-v41-full-batched-prefix16-official-tp2-reference"
        and receipt["model_id"] == MODEL
        and receipt["revision"] == REVISION
        and receipt["token_ids"] == TOKENS
        and receipt["world_size"] == 2
        and receipt["layers"] == layers,
        f"official C16 receipt contract differs: {root}",
    )
    claimed = receipt["files"]
    require(isinstance(claimed, dict), "official file receipt differs")
    for name in OFFICIAL_FILES[:-1]:
        require(claimed[name] == file_record(root / name),
                f"official file receipt differs: {root / name}")
    return receipt


def prefix_record(native: Path, official: Path) -> dict[str, object]:
    expected = official.read_bytes()
    with native.open("rb") as stream:
        actual = stream.read(len(expected))
    require(actual == expected,
            f"native prefix differs from repeated official prefix: {native.name}")
    return {"bytes": len(expected), "sha256": hashlib.sha256(expected).hexdigest()}


def bf16(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype="<u2")
    return (raw.astype(np.uint32) << 16).view(np.float32)


def numerical(left: np.ndarray, right: np.ndarray) -> dict[str, object]:
    require(left.shape == right.shape, "numerical comparison shape differs")
    left64 = left.astype(np.float64)
    right64 = right.astype(np.float64)
    denominator = float(np.linalg.norm(left64) * np.linalg.norm(right64))
    require(denominator > 0.0, "numerical comparison has a zero norm")
    delta = np.abs(left64 - right64)
    return {
        "elements": int(left.size),
        "mismatch_elements": int(np.count_nonzero(left != right)),
        "cosine": float(np.dot(left64, right64) / denominator),
        "max_abs": float(delta.max(initial=0.0)),
    }


def route_set(receipt: dict[str, object]) -> set[tuple[int, int]]:
    runtime = receipt["runtime"]
    require(isinstance(runtime, dict), "official runtime receipt differs")
    nodes = runtime["nodes"]
    require(isinstance(nodes, list) and len(nodes) == 2,
            "official TP2 node receipt differs")
    selected = [node["selected_experts"] for node in nodes]
    require(selected[0] == selected[1], "official ranks selected different Experts")
    return {(layer, int(expert)) for layer in range(40)
            for expert in selected[0][str(layer)]}


def native_route_set(path: Path) -> set[tuple[int, int]]:
    routes = set()
    for line in path.read_text().splitlines():
        layer, expert = line.split("\t")
        routes.add((int(layer), int(expert)))
    return routes


def compare_official(native: Path, official: Path,
                     receipt: dict[str, object]) -> dict[str, object]:
    native_greedy = np.fromfile(native / "greedy_all_i64.bin", dtype="<i8")
    official_greedy = np.fromfile(official / "greedy_sequence_i64.bin", dtype="<i8")
    require(native_greedy.size == official_greedy.size == 16,
            "C16 greedy output shape differs")
    native_routes = native_route_set(native / "routes.tsv")
    official_routes = route_set(receipt)
    overlap = len(native_routes & official_routes)
    return {
        "receipt": file_record(official / "receipt.json"),
        "final_hidden_bf16": numerical(
            bf16(native / "final_hidden_bf16.bin"),
            bf16(official / "final_hidden_bf16.bin")),
        "logits_fp32": numerical(
            np.fromfile(native / "logits_fp32.bin", dtype="<f4"),
            np.fromfile(official / "logits_fp32.bin", dtype="<f4")),
        "greedy_matches": int(np.count_nonzero(native_greedy == official_greedy)),
        "native_final_greedy": int(native_greedy[-1]),
        "official_final_greedy": int(official_greedy[-1]),
        "native_unique_routes": len(native_routes),
        "official_unique_routes": len(official_routes),
        "route_intersection": overlap,
        "route_agreement": overlap / max(len(native_routes), len(official_routes)),
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    candidate = args.candidate_stage.resolve(strict=True)
    native = [path.resolve(strict=True) for path in args.native_output]
    prefixes = [path.resolve(strict=True) for path in args.official_prefix]
    official = [path.resolve(strict=True) for path in args.official_full]
    require(len(native) == len(prefixes) == len(official) == 2,
            "two native, prefix and full-reference runs are required")

    candidate_receipt = canonical_json(candidate / "candidate-receipt.json")
    publication = canonical_json(candidate / "publication.json")
    package = {
        "model_index": file_record(candidate / "model/model.index.json"),
        "plan": file_record(candidate / "model/plan.json"),
        "candidate_receipt": file_record(candidate / "candidate-receipt.json"),
        "activation": file_record(candidate / "activation.json"),
        "binding": file_record(candidate / "binding.json"),
        "publication": file_record(candidate / "publication.json"),
    }
    require(
        package["model_index"]["sha256"] == CANDIDATE_ROOT_SHA
        and package["plan"]["sha256"] == CANDIDATE_PLAN_SHA
        and package["candidate_receipt"]["sha256"] == CANDIDATE_RECEIPT_SHA
        and candidate_receipt["complete_model_numeric_qualified"] is False
        and publication["model_index_sha256"] == CANDIDATE_ROOT_SHA
        and publication["plan_sha256"] == CANDIDATE_PLAN_SHA
        and publication["complete_model_executed"] is False,
        "C16 candidate Package identity differs",
    )

    native_records = [records(path, TRACE_NAMES) for path in native]
    require(native_records[0] == native_records[1],
            "fresh native C16 processes differ")
    require({name: native_records[0][name]["sha256"]
             for name in CANONICAL_CORE_SHA} == CANONICAL_CORE_SHA,
            "canonical C16 output identity differs")

    prefix_receipts = [official_receipt(path, 12) for path in prefixes]
    prefix_records = [records(path, OFFICIAL_FILES) for path in prefixes]
    require(prefix_records[0] == prefix_records[1],
            "fresh official 12-layer prefixes differ")
    prefix_matches = {
        official_name: prefix_record(
            native[0] / native_name, prefixes[0] / official_name)
        for official_name, native_name in (
            ("layer_input_bf16.bin", "layer_input_bf16.bin"),
            ("layer_hidden_bf16.bin", "layer_hidden_bf16.bin"),
        )
    }

    official_receipts = [official_receipt(path, 40) for path in official]
    stable_reference_keys = (
        "config_sha256", "engram_py_sha256", "index_sha256",
        "kernel_py_sha256", "model_py_sha256", "script_sha256",
        "tokenizer_sha256",
    )
    for key in stable_reference_keys:
        require(official_receipts[0]["reference"][key] ==
                official_receipts[1]["reference"][key],
                f"official reference provider changed: {key}")
    require(file_record(official[0] / "layer_hidden_bf16.bin") !=
            file_record(official[1] / "layer_hidden_bf16.bin"),
            "two full official trajectories unexpectedly became byte-identical")
    comparisons = [compare_official(native[0], path, receipt)
                   for path, receipt in zip(official, official_receipts)]
    anchor, repeat = comparisons
    require(
        anchor["final_hidden_bf16"]["cosine"] >= 0.998
        and anchor["logits_fp32"]["cosine"] >= 0.990
        and anchor["greedy_matches"] == 16
        and anchor["route_agreement"] >= 0.995,
        "canonical path misses the frozen full-reference agreement gate",
    )
    require(
        repeat["final_hidden_bf16"]["cosine"] >= 0.980
        and repeat["logits_fp32"]["cosine"] >= 0.970
        and repeat["greedy_matches"] >= 15
        and repeat["route_agreement"] >= 0.960,
        "canonical path misses the independent full-reference agreement gate",
    )

    binary = file_record(args.native_binary.resolve(strict=True))
    glue = file_record(args.glue_cubin.resolve(strict=True))
    c16_glue = file_record(args.c16_glue_cubin.resolve(strict=True))
    require(binary["sha256"] == NATIVE_BINARY_SHA and
            glue["sha256"] == GLUE_CUBIN_SHA and
            c16_glue["sha256"] == C16_GLUE_CUBIN_SHA,
            "C16 executable/provider identity differs")
    c2_path = args.c2_receipt.resolve(strict=True)
    c2 = canonical_json(c2_path)
    require(sha(c2_path) == C2_RECEIPT_SHA and
            c2["kind"] == "deepseek-v41-prefill-c2-native-qualified" and
            c2["complete_model_numeric_qualified"] is True,
            "qualified C2 regression receipt differs")

    receipt = {
        "schema_version": 1,
        "kind": "deepseek-v41-prefill-c16-native-canonical-qualified",
        "model_id": MODEL,
        "revision": REVISION,
        "target_sm": "sm_121",
        "token_capacity": 16,
        "tokens": TOKENS,
        "candidate_package": package,
        "native_binary": binary,
        "glue_cubin": glue,
        "c16_glue_cubin": c16_glue,
        "qualified_c2_receipt": file_record(c2_path),
        "fresh_native_processes": 2,
        "native_all_trace_artifacts_bit_exact": True,
        "native_outputs": native_records[0],
        "fresh_official_prefix_processes": 2,
        "official_prefix_layers": 12,
        "official_prefix_trace_bit_exact": prefix_matches,
        "official_full_trajectory_bit_exact": False,
        "official_full_trajectory_policy":
            "two pinned executions are retained; neither replaces the canonical path",
        "official_full_comparisons": comparisons,
        "acceptance_gates": {
            "frozen_reference": {
                "minimum_final_hidden_cosine": 0.998,
                "minimum_logits_cosine": 0.990,
                "minimum_greedy_matches": 16,
                "minimum_route_agreement": 0.995,
            },
            "independent_reference": {
                "minimum_final_hidden_cosine": 0.980,
                "minimum_logits_cosine": 0.970,
                "minimum_greedy_matches": 15,
                "minimum_route_agreement": 0.960,
            },
        },
        "deterministic_canonical_execution_qualified": True,
        "complete_model_executed": True,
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
    parser.add_argument("--native-output", type=Path, action="append", required=True)
    parser.add_argument("--official-prefix", type=Path, action="append", required=True)
    parser.add_argument("--official-full", type=Path, action="append", required=True)
    parser.add_argument("--native-binary", type=Path, required=True)
    parser.add_argument("--glue-cubin", type=Path, required=True)
    parser.add_argument("--c16-glue-cubin", type=Path, required=True)
    parser.add_argument("--c2-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
