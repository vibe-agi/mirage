"""Freeze the official V4 layer-0 hash Router at one bounded token."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


def raw(value: torch.Tensor) -> bytes:
    return value.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def run(root: Path, output: Path, token_id: int) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("output must be new under an existing directory")
    sys.path.insert(0, str(root / "inference"))
    import model as official  # noqa: PLC0415 - pinned offline Oracle only

    config = json.loads((root / "inference/config.json").read_bytes())
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    args = official.ModelArgs(**config)
    if not 0 <= token_id < args.vocab_size:
        raise ValueError("token is outside official vocabulary")
    torch.set_default_dtype(torch.bfloat16)
    torch.set_float32_matmul_precision("highest")

    def tensor(name: str) -> torch.Tensor:
        with safe_open(root / index[name], framework="pt", device="cpu") as shard:
            return shard.get_tensor(name).to("cuda")

    weight = tensor("layers.0.ffn.gate.weight")
    table = tensor("layers.0.ffn.gate.tid2eid")
    if (weight.shape != (args.n_routed_experts, args.dim) or
            weight.dtype != torch.bfloat16 or
            table.shape != (args.vocab_size, args.n_activated_experts) or
            table.dtype != torch.int64 or
            bool((table < 0).any()) or
            bool((table >= args.n_routed_experts).any())):
        raise ValueError("official hash Router operands differ")
    gate = official.Gate(0, args).to("cuda")
    gate.weight.data.copy_(weight)
    gate.tid2eid.data.copy_(table.to(torch.int32))
    columns = torch.arange(args.dim, dtype=torch.int32)
    hidden = (((columns * 37) % 257).float() - 128.0).div(32.0)
    hidden = hidden.to(torch.bfloat16).reshape(1, args.dim).to("cuda")
    token = torch.tensor([token_id], dtype=torch.int64, device="cuda")

    logits = F.linear(hidden.float(), weight.float())
    scores = F.softplus(logits).sqrt()
    ids = table[token].to(torch.int32)
    selected = scores.gather(1, ids.long())
    weights = selected / selected.sum(dim=-1, keepdim=True)
    weights *= args.route_scale
    official_weights, official_ids = gate(hidden, token)
    if (not torch.equal(ids, official_ids) or
            not torch.equal(weights, official_weights) or
            len(set(ids[0].tolist())) != args.n_activated_experts):
        raise ValueError("decomposed Router differs from official Gate")

    artifacts = {
        "input_bf16": hidden, "token_i64": token,
        "logits_fp32": logits, "scores_fp32": scores,
        "route_ids_i32": ids, "route_weights_fp32": weights,
    }
    output.mkdir()
    rows = []
    for role, value in artifacts.items():
        payload = raw(value)
        (output / f"{role}.bin").write_bytes(payload)
        rows.append({"role": role, "dtype": str(value.dtype).removeprefix("torch."),
                     "shape": list(value.shape), "bytes": len(payload),
                     "sha256": sha(payload)})
    receipt = {
        "schema_version": 1, "kind": "deepseek-v4-official-layer0-hash-router",
        "scope": "official Gate and decomposed FP32 logits/sqrtsoftplus; not TP2",
        "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
        "config_sha256": sha((root / "config.json").read_bytes()),
        "index_sha256": sha((root / "model.safetensors.index.json").read_bytes()),
        "reference_model_sha256": sha((root / "inference/model.py").read_bytes()),
        "script_sha256": sha(Path(__file__).read_bytes()),
        "token_id": token_id, "route_ids": ids[0].tolist(),
        "artifacts": rows,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"route_ids": ids[0].tolist(),
                      "weights_sha256": rows[-1]["sha256"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--token-id", type=int, default=671)
    args = parser.parse_args()
    run(args.model, args.output, args.token_id)
