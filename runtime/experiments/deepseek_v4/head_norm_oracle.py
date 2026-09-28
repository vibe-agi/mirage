"""Freeze the BF16 intermediate arithmetic of official V4 Q-head norm."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def raw(value: torch.Tensor) -> bytes:
    return value.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def run(reference: Path, output: Path) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("head-norm output must be a new child directory")
    receipt_raw = (reference / "receipt.json").read_bytes()
    receipt = json.loads(receipt_raw)
    if (receipt.get("kind") != "deepseek-v4-official-layer0-full-tp1-reference" or
            receipt.get("token_id") != 671):
        raise ValueError("official layer-0 reference identity differs")
    rows = {item["role"]: item for item in receipt["artifacts"]}

    def tensor(role: str, shape: tuple[int, ...]):
        payload = (reference / f"{role}.bin").read_bytes()
        row = rows[role]
        if (row["dtype"] != "bfloat16" or row["shape"] != list(shape) or
                len(payload) != row["bytes"] or sha(payload) != row["sha256"]):
            raise ValueError(f"official BF16 artifact differs: {role}")
        return torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(shape).to("cuda")

    q = tensor("wq_b_bf16", (1, 1, 32768)).view(1, 1, 64, 512)
    expected = tensor("sparse_q_bf16", (1, 1, 64, 512))
    square = q.square()
    mean = square.mean(-1, keepdim=True)
    shifted = mean + 1e-6
    scale = torch.rsqrt(shifted)
    normalized = q * scale
    if raw(normalized) != raw(expected):
        raise ValueError("decomposed BF16 Q-head norm differs from sparse Q")
    artifacts = {"square_bf16": square, "mean_bf16": mean,
                 "shifted_bf16": shifted, "scale_bf16": scale,
                 "normalized_bf16": normalized}
    output.mkdir()
    entries = []
    for role, value in artifacts.items():
        payload = raw(value)
        (output / f"{role}.bin").write_bytes(payload)
        entries.append({"role": role, "dtype": str(value.dtype).removeprefix("torch."),
                        "shape": list(value.shape), "bytes": len(payload),
                        "sha256": sha(payload)})
    frozen = {"schema_version": 1, "kind": "deepseek-v4-layer0-bf16-head-norm-oracle",
              "reference_receipt_sha256": sha(receipt_raw),
              "script_sha256": sha(Path(__file__).read_bytes()),
              "torch": torch.__version__, "artifacts": entries}
    (output / "receipt.json").write_text(json.dumps(frozen, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"scale_sha256": entries[3]["sha256"],
                      "normalized_sha256": entries[4]["sha256"]}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.reference, args.output)
