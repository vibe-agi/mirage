"""Check the official layer-0 one-key sparse Attention against its closed form."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def check(root: Path) -> None:
    receipt = json.loads((root / "receipt.json").read_bytes())
    if (receipt.get("kind") != "deepseek-v4-official-layer0-full-tp1-reference" or
            receipt.get("token_id") != 671):
        raise ValueError("layer-0 reference identity differs")
    artifacts = {}
    for row in receipt["artifacts"]:
        role = row["role"]
        if role in artifacts:
            raise ValueError("duplicate reference artifact")
        payload = (root / f"{role}.bin").read_bytes()
        if len(payload) != row["bytes"] or hashlib.sha256(payload).hexdigest() != row["sha256"]:
            raise ValueError(f"reference artifact differs: {role}")
        artifacts[role] = (row, payload)

    def bf16(role: str, shape: tuple[int, ...]):
        row, payload = artifacts[role]
        if row["dtype"] != "bfloat16" or row["shape"] != list(shape):
            raise ValueError(f"BF16 reference shape differs: {role}")
        bits = np.frombuffer(payload, dtype="<u2").reshape(shape)
        return (bits.astype(np.uint32) << 16).view(np.float32), bits

    q, _ = bf16("sparse_q_bf16", (1, 1, 64, 512))
    kv, _ = bf16("sparse_kv_bf16", (1, 1, 512))
    actual, actual_bits = bf16("sparse_output_bf16", (1, 1, 64, 512))
    sink_row, sink_raw = artifacts["sparse_sink_fp32"]
    index_row, index_raw = artifacts["sparse_indices_i32"]
    if (sink_row["dtype"] != "float32" or sink_row["shape"] != [64] or
            index_row["dtype"] != "int32" or index_row["shape"] != [1, 1, 1] or
            np.frombuffer(index_raw, dtype="<i4").tolist() != [0]):
        raise ValueError("one-key sparse Attention operands differ")
    sink = np.frombuffer(sink_raw, dtype="<f4")
    scale = np.float32(receipt["attention_softmax_scale"])
    score = np.sum(q[0, 0] * kv[0, 0], axis=1, dtype=np.float32) * scale
    probability = np.float32(1) / (np.float32(1) + np.exp(sink - score, dtype=np.float32))
    expected_fp32 = probability[:, None] * kv[0, 0][None, :]
    words = expected_fp32.view(np.uint32)
    expected_bits = ((words + np.uint32(0x7FFF) + ((words >> 16) & 1)) >> 16).astype(np.uint16)
    equal = int(np.count_nonzero(expected_bits == actual_bits[0, 0]))
    if not np.isfinite(actual).all() or equal != actual_bits.size:
        raise ValueError(f"one-key sparse Attention BF16 differs: {equal}/{actual_bits.size}")
    print(json.dumps({"bf16_bit_exact": equal, "elements": actual_bits.size,
                      "layer_output_sha256": next(row["sha256"] for row in receipt["artifacts"]
                                                  if row["role"] == "layer_output_bf16")},
                     sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    check(args.reference)
