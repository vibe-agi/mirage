"""Recheck this retained, fixed Head experiment; no CUDA or model execution."""

import hashlib
import json
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "runtime/experiments/glm_moe_dsa")]
from full_generation_reference.capture import load_raw, read_regular


def require(condition, message):
    if not condition:
        raise ValueError(message)


def raw(path):
    return read_regular(Path(path), 2 * 1024 * 1024)


def sha(value):
    return hashlib.sha256(value).hexdigest()


references = (
    ("/tmp/mirage-norm-rope-m2-upstream-a.G68JcD/run",
     "df47d010cb621daca4756695a34d59d8d845bd051cf962dc7e2c11b81fca4c36"),
    ("/tmp/mirage-norm-rope-m2-upstream-b.mfnMZS/run",
     "854d71fbde6d029f5aedae40e072fbcf422e9b7dc138d18635a07aa6d98d736a"),
)
captured = []
receipts = []
for directory, expected in references:
    root = Path(directory)
    document = raw(root / "receipt.json")
    require(sha(document) == expected, "upstream receipt identity changed")
    receipt = json.loads(document)
    require(receipt["status"] == "reference-complete", "upstream did not complete")
    require(receipt["fixture"]["token_ids"] == [358, 2776] and
            receipt["fixture"]["positions"] == [2048, 2049], "fixture changed")
    require(receipt["implementation"]["runner_sha256"] ==
            "6808e01bb4fef8f2b5dd284693c6a92e09231addb6c8cebf9484a40c59fd40e3",
            "capture source changed")
    require(all(row["byte_exact"] for row in receipt["whole_suffix_comparison"].values()),
            "recovered whole layer differs")
    captured.append({role: load_raw(root, record)
                     for role, record in receipt["artifacts"].items()})
    receipts.append(receipt)
require(len(captured[0]) == 16 and captured[0] == captured[1],
        "independent upstream intermediates differ")
require(receipts[0]["whole_suffix_comparison"] == receipts[1]["whole_suffix_comparison"],
        "independent whole-layer comparisons differ")

chain = Path("/tmp/mirage-prefix-chain-m2-a.94UoY7")
qkv = Path("/tmp/mirage-prefix-qkv-m2.lCWA9C")
norm = Path("/tmp/mirage-norm-rope-c2-chain.OnyMq3")
qkv_raw = raw(qkv / "qkv.raw")
kw_raw = raw(chain / "kw.raw")
require(len(qkv_raw) == 75520 and len(kw_raw) == 1280, "native wire length differs")
rope = raw("/tmp/mirage-rope-c2.TN9nUm/rope-a/cos_sin_cache.bf16.bin")
require(sha(rope) == "6c4a9a8b8d6fe8674cf85ff94ee0ad94d05703b69df0de07853f939f8ef79ea2",
        "RoPE table identity changed")
native = {
    "attention_input": raw(chain / "norm/initial_m2.output.bf16.bin"),
    "qkv_combined": qkv_raw[12544:23040],
    "q_c": raw(qkv / "q_c.bin"),
    "kv_c": raw(qkv / "kv_c.bin"),
    "k_pe": raw(qkv / "k_pe.bin"),
    "index_k": kw_raw[640:1152],
    "q_gamma": raw(norm / "q_gamma.bin"),
    "kv_gamma": raw(norm / "kv_gamma.bin"),
    "k_weight": raw(norm / "k_weight.bin"),
    "k_bias": raw(norm / "k_bias.bin"),
    "kpe_rope_rows": rope[2048 * 128:2050 * 128],
    "index_rope_rows": rope[2048 * 128:2050 * 128],
    "normalized_q_c": raw(norm / "normalized_q_c.bin"),
}
for role, value in native.items():
    require(value == captured[0][role], "native " + role + " differs from upstream")
for role in ("positions", "slot_mapping"):
    require(captured[0][role] == struct.pack("<qq", 2048, 2049), role + " differs")
expected_suffix = receipts[0]["whole_suffix_comparison"]
require(sha(kw_raw[:640]) == expected_suffix["indexer_wk"]["sha256"], "KW identity differs")

for reference in ("/tmp/mirage-target-layer0-m2-param-a.2GgUfo/run/batched-m2",
                  "/tmp/mirage-target-layer0-m2-param-b.2HzM9D/run/batched-m2"):
    require(kw_raw[:640] == raw(Path(reference) / "indexer-wk.bin"), "KW differs")
    for ordinal, size in ((0, 1385472), (1, 278784)):
        value = raw(norm / f"cache-{ordinal}-after.bin")
        owner = ("model.layers.0.self_attn.attn", "model.layers.0.self_attn.indexer.k_cache")[ordinal]
        require(sha(value) == expected_suffix[owner]["sha256"], "native cache identity differs")
        require(len(value) == size and value == raw(Path(reference) / f"cache-{ordinal}-after.bin"),
                "complete native cache differs")

for path in (
    "/tmp/mirage-prefix-m2-memcheck.TH8QyK/token.memcheck.log",
    "/tmp/mirage-prefix-m2-memcheck.TH8QyK/norm.memcheck.log",
    "/tmp/mirage-prefix-m2-memcheck.TH8QyK/kw.memcheck.log",
    str(qkv / "qkv.memcheck.log"), str(norm / "norm-rope.memcheck.log"),
):
    require(sha(raw(path)) == "be43266a7d902f3876c503fc344bb7ca8b0dc750da7ca06ce64389b6b8a019db",
            "memcheck is not the accepted 0-error/0-leak result")

print(json.dumps({"status": "native-prefix-byte-exact", "tokens": 2,
                  "fresh_reference_artifacts": len(captured[0]),
                  "native_intermediate_comparisons": len(native),
                  "complete_cache_bytes": 1664256,
                  "clean_memcheck_probes": 5,
                  "model_runtime_execution": False}, sort_keys=True))
