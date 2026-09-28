"""Bounded layer-0 FFN composition of official V4 Gate and Expert classes.

This is offline reference work, not an online Mirage backend or a TP2 run.
"""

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


def run(root: Path, output: Path, token_id: int,
        hidden_reference: Path | None = None, layer_id: int = 0) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("output must be new under an existing directory")
    sys.path.insert(0, str(root / "inference"))
    import model as official  # noqa: PLC0415 - pinned offline source, never online
    import kernel as official_kernel  # noqa: PLC0415 - same pinned offline source

    config = json.loads((root / "inference/config.json").read_bytes())
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    args = official.ModelArgs(**config)
    if not 0 <= token_id < args.vocab_size or not 0 <= layer_id < 3:
        raise ValueError("input token or hash layer is outside the bounded reference")
    torch.set_default_dtype(torch.bfloat16)
    official.default_dtype = torch.float8_e4m3fn
    official.scale_fmt = "ue8m0"
    official.scale_dtype = torch.float8_e8m0fnu

    def tensor(name: str, dtype: torch.dtype) -> torch.Tensor:
        with safe_open(root / index[name], framework="pt", device="cpu") as shard:
            value = shard.get_tensor(name)
        if dtype == torch.int32:
            value = value.to(dtype)
        elif value.dtype != dtype:
            value = value.view(dtype)
        return value.to("cuda")

    prefix = f"layers.{layer_id}"
    gate = official.Gate(layer_id, args).to("cuda")
    gate.weight.data.copy_(tensor(f"{prefix}.ffn.gate.weight", torch.bfloat16))
    gate.tid2eid.data.copy_(tensor(f"{prefix}.ffn.gate.tid2eid", torch.int32))

    def expert(prefix: str, dtype: torch.dtype) -> official.Expert:
        selected = official.Expert(args.dim, args.moe_inter_dim, dtype=dtype,
                                   swiglu_limit=args.swiglu_limit).to("cuda")
        for projection in ("w1", "w2", "w3"):
            linear = getattr(selected, projection)
            weight_type = (torch.float4_e2m1fn_x2 if dtype == torch.float4_e2m1fn_x2
                           else torch.float8_e4m3fn)
            for kind, expected in (("weight", weight_type),
                                   ("scale", torch.float8_e8m0fnu)):
                getattr(linear, kind).data.copy_(tensor(
                    f"{prefix}.{projection}.{kind}", expected))
        return selected

    input_receipt = None
    frozen_shared = frozen_ffn = None
    if hidden_reference is None:
        columns = torch.arange(args.dim, dtype=torch.int32)
        hidden = (((columns * 37) % 257).float() - 128.0).div(32.0)
        hidden = hidden.to(torch.bfloat16).reshape(1, args.dim).to("cuda")
    else:
        receipt_raw = (hidden_reference / "receipt.json").read_bytes()
        source = json.loads(receipt_raw)
        source_layers = source.get("layer_ids", [source.get("layer_id", 0)])
        if (source.get("kind") not in {
                "deepseek-v4-official-layer0-full-tp1-reference",
                "deepseek-v4-official-window-layer-full-tp1-reference",
                "deepseek-v4-official-ratio4-layer-full-tp1-reference",
                "deepseek-v4-official-hash-prefix3-full-tp1-reference",
                "deepseek-v4-official-window-prefix2-full-tp1-reference"} or
                source.get("token_id") != token_id or
                not isinstance(source_layers, list) or
                not source_layers or source_layers[-1] != layer_id):
            raise ValueError("real FFN input reference identity differs")
        rows = [row for row in source["artifacts"] if row["role"] == "ffn_input_bf16"]
        if len(rows) != 1 or rows[0]["shape"] != [1, 1, args.dim] or rows[0]["dtype"] != "bfloat16":
            raise ValueError("real FFN input descriptor differs")
        payload = (hidden_reference / "ffn_input_bf16.bin").read_bytes()
        if len(payload) != args.dim * 2 or sha(payload) != rows[0]["sha256"]:
            raise ValueError("real FFN input artifact differs")
        hidden = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16)
        hidden = hidden.reshape(1, args.dim).to("cuda")
        by_role = {row["role"]: row for row in source["artifacts"]}
        if {"shared_bf16", "ffn_output_bf16"} <= set(by_role):
            values = []
            for role in ("shared_bf16", "ffn_output_bf16"):
                row = by_role[role]
                payload = (hidden_reference / f"{role}.bin").read_bytes()
                if (row["dtype"] != "bfloat16" or len(payload) != args.dim * 2 or
                        sha(payload) != row["sha256"]):
                    raise ValueError(f"real FFN {role} artifact differs")
                values.append(torch.frombuffer(
                    bytearray(payload), dtype=torch.bfloat16).reshape(
                        1, args.dim).to("cuda"))
            frozen_shared, frozen_ffn = values
        input_receipt = sha(receipt_raw)
    token = torch.tensor([token_id], dtype=torch.int64, device="cuda")
    route_weights, route_ids = gate(hidden, token)
    logits = F.linear(hidden.float(), gate.weight.float())
    scores = F.softplus(logits).sqrt()
    actual_ids = [int(value) for value in route_ids[0].tolist()]
    if len(actual_ids) != args.n_activated_experts or len(set(actual_ids)) != len(actual_ids):
        raise ValueError("official Router did not select six unique Experts")

    artifacts = {"input_bf16": hidden, "token_i64": token,
                 "logits_fp32": logits, "scores_fp32": scores,
                 "route_ids_i32": route_ids,
                 "route_ids_i64": route_ids.to(torch.int64),
                 "route_weights_fp32": route_weights}
    partials = []
    owner_split = args.n_routed_experts // 2
    for owner in range(2):
        partial = torch.zeros_like(hidden, dtype=torch.float32)
        for expert_id in sorted(actual_ids):
            if (expert_id < owner_split) != (owner == 0):
                continue
            slot = actual_ids.index(expert_id)
            path = f"{prefix}.ffn.experts.{expert_id}"
            routed = expert(path, torch.float4_e2m1fn_x2)(
                hidden, route_weights[:, slot, None])
            artifacts[f"expert_{expert_id}_bf16"] = routed
            partial += routed.float()
        partials.append(partial)
        artifacts[f"owner{owner}_fp32"] = partial
    routed = partials[0] + partials[1]
    artifacts["routed_fp32"] = routed
    if frozen_shared is not None:
        artifacts["shared_bf16"] = frozen_shared
        artifacts["ffn_bf16"] = frozen_ffn
        if raw((routed + frozen_shared.float()).to(hidden.dtype)) != raw(frozen_ffn):
            raise ValueError("official routed/full-block shared composition differs")
    else:
        shared_model = expert(f"{prefix}.ffn.shared_experts", torch.float8_e4m3fn)
        # The pinned FP8 helper allocates a fresh output on each call. On GB10 its
        # first call at a new output address is not repeatable. Keep all operand
        # addresses fixed, discard one launch per projection, and require two
        # subsequent outputs to match before publishing a numerical reference.
        def shared_project(linear, value, value_scale, output):
            compiled = official_kernel.fp8_gemm_kernel(
                output.shape[-1], value.shape[-1], scale_dtype=official_kernel.FE8M0)
            for _ in range(2):
                compiled(value, linear.weight, output, value_scale, linear.scale)
            torch.cuda.synchronize()
            frozen = raw(output)
            compiled(value, linear.weight, output, value_scale, linear.scale)
            torch.cuda.synchronize()
            if raw(output) != frozen:
                raise RuntimeError("fixed-buffer official shared FP8 projection differs")
            return output

        shared_input, shared_input_scale = official_kernel.act_quant(
            hidden, 128, "ue8m0", torch.float8_e8m0fnu)
        shared_gate = shared_project(
            shared_model.w1, shared_input, shared_input_scale,
            torch.empty((1, args.moe_inter_dim), dtype=torch.bfloat16, device="cuda"))
        shared_up = shared_project(
            shared_model.w3, shared_input, shared_input_scale,
            torch.empty((1, args.moe_inter_dim), dtype=torch.bfloat16, device="cuda"))
        shared_activation = (
            F.silu(torch.clamp(shared_gate.float(), max=args.swiglu_limit)) *
            torch.clamp(shared_up.float(), -args.swiglu_limit,
                        args.swiglu_limit)).to(hidden.dtype)
        shared_input2, shared_input_scale2 = official_kernel.act_quant(
            shared_activation, 128, "ue8m0", torch.float8_e8m0fnu)
        shared = shared_project(
            shared_model.w2, shared_input2, shared_input_scale2,
            torch.empty((1, args.dim), dtype=torch.bfloat16, device="cuda"))
        artifacts["shared_gate_bf16"] = shared_gate
        artifacts["shared_up_bf16"] = shared_up
        artifacts["shared_activation_bf16"] = shared_activation
        artifacts["shared_bf16"] = shared
        artifacts["ffn_bf16"] = (routed + shared).to(hidden.dtype)
    torch.cuda.synchronize()
    if hidden_reference is not None:
        source = json.loads((hidden_reference / "receipt.json").read_bytes())
        rows = [row for row in source["artifacts"] if row["role"] == "ffn_output_bf16"]
        expected = (hidden_reference / "ffn_output_bf16.bin").read_bytes()
        if len(rows) != 1 or len(expected) != args.dim * 2 or (
                sha(expected) != rows[0]["sha256"] or raw(artifacts["ffn_bf16"]) != expected):
            raise ValueError("official real-input FFN composition differs from full layer")

    output.mkdir()
    rows = []
    for role, value in artifacts.items():
        payload = raw(value)
        (output / f"{role}.bin").write_bytes(payload)
        rows.append({"role": role, "dtype": str(value.dtype).removeprefix("torch."),
                     "shape": list(value.shape), "bytes": len(payload),
                     "sha256": sha(payload)})
    receipt = {
        "schema_version": 1, "kind": "deepseek-v4-official-hash-ffn-composition",
        "scope": "official Gate/FP4 Expert classes plus fixed-buffer official FP8 shared kernels; not TP2",
        "reference_warmup": "fixed addresses; discard first FP8 GEMM launch and verify the next two",
        "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
        "config_sha256": sha((root / "config.json").read_bytes()),
        "index_sha256": sha((root / "model.safetensors.index.json").read_bytes()),
        "reference_model_sha256": sha((root / "inference/model.py").read_bytes()),
        "reference_kernel_sha256": sha((root / "inference/kernel.py").read_bytes()),
        "script_sha256": sha(Path(__file__).read_bytes()),
        "input_reference_receipt_sha256": input_receipt,
        "token_id": token_id, "layer_id": layer_id, "route_ids": actual_ids,
        "owner0_ids": sorted(value for value in actual_ids if value < owner_split),
        "owner1_ids": sorted(value for value in actual_ids if value >= owner_split),
        "artifacts": rows,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"route_ids": actual_ids,
                      "output_sha256": next(row["sha256"] for row in rows
                                            if row["role"] == "ffn_bf16")}, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--token-id", type=int, default=671)
    parser.add_argument("--hidden-reference", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    args = parser.parse_args()
    run(args.model, args.output, args.token_id, args.hidden_reference,
        args.layer)
