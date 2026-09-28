"""Freeze official V4 layer-0 Hyper-Connections around real Attention/FFN outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def raw(value: torch.Tensor) -> bytes:
    return value.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def run(model: Path, reference: Path, output: Path) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("HC Oracle output must be new under an existing directory")
    source_receipt_raw = (reference / "receipt.json").read_bytes()
    source_receipt = json.loads(source_receipt_raw)
    token_id = source_receipt.get("token_id")
    layer_id = source_receipt.get("layer_id", 0)
    if (source_receipt.get("kind") not in {
            "deepseek-v4-official-layer0-full-tp1-reference",
            "deepseek-v4-official-window-layer-full-tp1-reference"} or
            type(token_id) is not int or not 0 <= token_id < 129280 or
            type(layer_id) is not int or not 0 <= layer_id < 3):
        raise ValueError("frozen layer-0 reference identity differs")
    artifacts = {item["role"]: item for item in source_receipt["artifacts"]}

    def frozen(role: str, shape: tuple[int, ...]):
        row = artifacts[role]
        payload = (reference / f"{role}.bin").read_bytes()
        if (row["dtype"] != "bfloat16" or row["shape"] != list(shape) or
                len(payload) != row["bytes"] or sha(payload) != row["sha256"]):
            raise ValueError(f"frozen layer-0 boundary differs: {role}")
        return torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(shape).to("cuda")

    sys.path.insert(0, str(model / "inference"))
    import model as official  # noqa: PLC0415 - pinned offline reference only

    config = json.loads((model / "inference/config.json").read_bytes())
    args = official.ModelArgs(**config)
    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    torch.set_default_dtype(torch.bfloat16)
    context = SimpleNamespace(norm_eps=args.norm_eps, hc_mult=args.hc_mult,
                              hc_sinkhorn_iters=args.hc_sinkhorn_iters,
                              hc_eps=args.hc_eps)
    if args.hc_mult != 4 or args.dim != 4096:
        raise ValueError("selected native HC dimension differs")
    source_hashes = {}

    def parameter(name: str, dtype: torch.dtype):
        full = f"layers.{layer_id}." + name
        with safe_open(model / index[full], framework="pt", device="cpu") as shard:
            value = shard.get_tensor(full)
        source_hashes[full] = sha(raw(value))
        return value.to("cuda", dtype=dtype)

    weights = {}
    for side in ("attn", "ffn"):
        weights[side] = (
            parameter(f"hc_{side}_fn", torch.float32),
            parameter(f"hc_{side}_scale", torch.float32),
            parameter(f"hc_{side}_base", torch.float32),
        )
        if tuple(item.shape for item in weights[side]) != ((24, 16384), (3,), (24,)):
            raise ValueError(f"official {side} HC parameter shapes differ")
    norms = {}
    for side in ("attn", "ffn"):
        norm = official.RMSNorm(args.dim, args.norm_eps).to("cuda")
        norm.weight.data.copy_(parameter(f"{side}_norm.weight", torch.bfloat16))
        norms[side] = norm

    expanded = frozen("expanded_input_bf16", (1, 1, 4, 4096))
    attention = frozen("attention_output_bf16", (1, 1, 4096))
    ffn = frozen("ffn_output_bf16", (1, 1, 4096))

    def once():
        result = {}
        state = expanded
        for side, branch in (("attn", attention), ("ffn", ffn)):
            flat = state.flatten(2).float()
            rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + args.norm_eps)
            mixes = F.linear(flat, weights[side][0]) * rsqrt
            pre, post, comb = official.Block.hc_pre(context, state, *weights[side])
            normalized = norms[side](pre)
            reference_role = "attention_input_bf16" if side == "attn" else "ffn_input_bf16"
            if raw(normalized) != raw(frozen(reference_role, (1, 1, 4096))):
                raise ValueError(f"official {side} HC pre/norm differs from full layer")
            next_state = official.Block.hc_post(context, branch, state, post, comb)
            for role, value in ((f"{side}_rsqrt_fp32", rsqrt),
                                (f"{side}_mixes_fp32", mixes),
                                (f"{side}_pre_bf16", pre),
                                (f"{side}_post_fp32", post),
                                (f"{side}_comb_fp32", comb),
                                (f"{side}_after_hc_bf16", next_state)):
                result[role] = (raw(value), value)
            state = next_state
        if raw(state) != raw(frozen("layer_output_bf16", (1, 1, 4, 4096))):
            raise ValueError("official HC post differs from frozen layer output")
        return result

    with torch.inference_mode():
        first, second = once(), once()
    if first.keys() != second.keys() or any(first[key][0] != second[key][0] for key in first):
        raise RuntimeError("official layer-0 HC replay differs")
    output.mkdir()
    entries = []
    for role, (payload, value) in second.items():
        (output / f"{role}.bin").write_bytes(payload)
        entries.append({"role": role, "dtype": str(value.dtype).removeprefix("torch."),
                        "shape": list(value.shape), "bytes": len(payload),
                        "sha256": sha(payload)})
    receipt = {"schema_version": 1, "kind": "deepseek-v4-window-layer-hc-tp1-oracle",
               "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
               "token_id": token_id, "layer_id": layer_id,
               "input_receipt_sha256": sha(source_receipt_raw),
               "config_sha256": sha((model / "config.json").read_bytes()),
               "index_sha256": sha((model / "model.safetensors.index.json").read_bytes()),
               "reference_model_sha256": sha((model / "inference/model.py").read_bytes()),
               "reference_kernel_sha256": sha((model / "inference/kernel.py").read_bytes()),
               "script_sha256": sha(Path(__file__).read_bytes()),
               "source_tensor_sha256": source_hashes, "artifacts": entries}
    (output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({role: row["sha256"] for role, row in
                      ((item["role"], item) for item in entries)
                      if role in ("attn_after_hc_bf16", "ffn_after_hc_bf16")},
                     sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("layer_reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.model, args.layer_reference, args.output)
