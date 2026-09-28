"""Recover official V4 layer-0 WO-B input from frozen sparse Attention."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def raw(value: torch.Tensor) -> bytes:
    return value.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def run(model: Path, reference: Path, output: Path) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("WO projection output must be new under an existing directory")
    input_receipt = json.loads((reference / "receipt.json").read_bytes())
    if (input_receipt.get("kind") != "deepseek-v4-official-layer0-full-tp1-reference" or
            input_receipt.get("token_id") != 671):
        raise ValueError("WO projection reference identity differs")
    by_role = {row["role"]: row for row in input_receipt["artifacts"]}

    def reference_tensor(role: str, dtype: torch.dtype, shape: tuple[int, ...]):
        row = by_role[role]
        payload = (reference / f"{role}.bin").read_bytes()
        if (row["shape"] != list(shape) or len(payload) != row["bytes"] or
                sha(payload) != row["sha256"]):
            raise ValueError(f"frozen Attention artifact differs: {role}")
        return torch.frombuffer(bytearray(payload), dtype=dtype).reshape(shape).to("cuda")

    source = (model / "inference/kernel.py").read_bytes()
    old = b"T.Pipelined(K_iters, num_stages=4)"
    if source.count(old) != 1:
        raise ValueError("pinned official FP8 patch point differs")
    patched = source.replace(old, b"T.Pipelined(K_iters, num_stages=1)")
    begin = patched.index(b"def sparse_attn_kernel(")
    end = patched.index(b"\ndef sparse_attn(", begin)
    region = patched[begin:end]
    if region.count(b"block = 64") != 1:
        raise ValueError("pinned official sparse Attention patch point differs")
    patched = patched[:begin] + region.replace(b"block = 64", b"block = 16") + patched[end:]
    if sha(patched) != input_receipt["patched_kernel_sha256"]:
        raise ValueError("WO projection kernel source differs from layer reference")
    with tempfile.TemporaryDirectory(prefix="v4-wo-kernel-") as staging:
        (Path(staging) / "kernel.py").write_bytes(patched)
        sys.path[:0] = [staging, str(model / "inference")]
        import kernel as official_kernel  # noqa: PLC0415 - offline reference
        import model as official  # noqa: PLC0415 - offline reference

        args = official.ModelArgs(**json.loads((model / "inference/config.json").read_bytes()))
        index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
        torch.set_default_dtype(torch.bfloat16)
        official.scale_fmt = "ue8m0"
        official.scale_dtype = torch.float8_e8m0fnu
        official.default_dtype = torch.float8_e4m3fn

        def tensor(name: str):
            with safe_open(model / index[name], framework="pt", device="cpu") as shard:
                return shard.get_tensor(name)

        weight = tensor("layers.0.attn.wo_a.weight")
        scale = tensor("layers.0.attn.wo_a.scale")
        if (weight.shape != (8192, 4096) or scale.shape != (64, 32) or
                weight.dtype != torch.float8_e4m3fn or
                scale.dtype != torch.float8_e8m0fnu):
            raise ValueError("official WO-A source layout differs")
        converted = (weight.unflatten(0, (-1, 128))
                     .unflatten(-1, (-1, 128)).float() *
                     scale[:, None, :, None].float())
        converted = converted.flatten(2, 3).flatten(0, 1).bfloat16().to("cuda")
        wo_b_weight = tensor("layers.0.attn.wo_b.weight").to("cuda")
        wo_b_scale = tensor("layers.0.attn.wo_b.scale").to("cuda")
        sparse = reference_tensor("sparse_output_bf16", torch.bfloat16,
                                  (1, 1, 64, 512))
        # Position zero has the same rotary factors whether precomputed for
        # one position or the full context; use the official operation itself.
        frequencies = official.precompute_freqs_cis(
            args.rope_head_dim, 1, 0, args.rope_theta,
            args.rope_factor, args.beta_fast, args.beta_slow).to("cuda")
        official.apply_rotary_emb(sparse[..., -args.rope_head_dim:], frequencies,
                                  inverse=True)
        grouped = sparse.view(1, 1, args.o_groups, -1)
        wo_a = converted.view(args.o_groups, args.o_lora_rank, -1)
        middle = torch.einsum("bsgd,grd->bsgr", grouped, wo_a).flatten(2)
        quantized, activation_scale = official_kernel.act_quant(
            middle, 128, "ue8m0", torch.float8_e8m0fnu)
        output_value = official_kernel.fp8_gemm(
            quantized, activation_scale, wo_b_weight, wo_b_scale,
            torch.float8_e8m0fnu)
        expected = reference_tensor("attention_output_bf16", torch.bfloat16,
                                    (1, 1, args.dim))
        if raw(output_value) != raw(expected):
            raise ValueError("official WO-A/WO-B decomposition differs from layer output")
        artifacts = {"wo_b_input_bf16": middle, "wo_b_output_bf16": output_value}
        output.mkdir()
        rows = []
        for role, value in artifacts.items():
            payload = raw(value)
            (output / f"{role}.bin").write_bytes(payload)
            rows.append({"role": role, "dtype": str(value.dtype).removeprefix("torch."),
                         "shape": list(value.shape), "bytes": len(payload),
                         "sha256": sha(payload)})
        receipt = {
            "schema_version": 1, "kind": "deepseek-v4-layer0-wo-projection-oracle",
            "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
            "input_receipt_sha256": sha((reference / "receipt.json").read_bytes()),
            "config_sha256": sha((model / "config.json").read_bytes()),
            "index_sha256": sha((model / "model.safetensors.index.json").read_bytes()),
            "reference_kernel_sha256": sha(source),
            "patched_kernel_sha256": sha(patched),
            "script_sha256": sha(Path(__file__).read_bytes()),
            "artifacts": rows,
        }
        (output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
        print(json.dumps({row["role"]: row["sha256"] for row in rows}, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("layer_reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.model, args.layer_reference, args.output)
