"""Offline official V4 FP4 Expert oracle; never imported by the online Runtime."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def raw(tensor: torch.Tensor) -> bytes:
    return tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def run(model: Path, output: Path, layer: int, expert: int,
        route_weight: float | None = None) -> None:
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("oracle output must be a new child of an existing directory")
    if (route_weight is not None and
            (not math.isfinite(route_weight) or route_weight < 0)):
        raise ValueError("route weight must be finite and nonnegative")
    config_bytes = (model / "config.json").read_bytes()
    index_bytes = (model / "model.safetensors.index.json").read_bytes()
    config = json.loads(config_bytes)
    index = json.loads(index_bytes)["weight_map"]
    if (config.get("model_type") != "deepseek_v4" or
            not 0 <= layer < config["num_hidden_layers"] or
            not 0 <= expert < config["n_routed_experts"]):
        raise ValueError("source model or Expert ID differs")
    source = model / "inference"
    sys.path.insert(0, str(source))
    spec = importlib.util.spec_from_file_location("deepseek_v4_official_kernel", source / "kernel.py")
    if spec is None or spec.loader is None:
        raise ValueError("official V4 kernel source is unavailable")
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)

    prefix = f"layers.{layer}.ffn.experts.{expert}"
    source_hashes = {}
    operands = {}
    for projection in ("w1", "w2", "w3"):
        for kind, dtype in (("weight", torch.float4_e2m1fn_x2),
                            ("scale", torch.float8_e8m0fnu)):
            name = f"{prefix}.{projection}.{kind}"
            with safe_open(model / index[name], framework="pt", device="cpu") as shard:
                encoded = shard.get_tensor(name)
            source_hashes[name] = digest(raw(encoded))
            operands[name] = encoded.view(dtype).to("cuda")

    torch.set_default_dtype(torch.bfloat16)
    hidden = config["hidden_size"]
    intermediate = config["moe_intermediate_size"]
    indices = torch.arange(hidden, dtype=torch.int32)
    hidden_input = (((indices * 37) % 257).float() - 128.0).div(32.0)
    hidden_input = hidden_input.to(torch.bfloat16).reshape(1, hidden).to("cuda")

    def projection(which: str, value: torch.Tensor):
        quantized, scale = kernel.act_quant(
            value, 128, "ue8m0", torch.float8_e8m0fnu)
        result = kernel.fp4_gemm(
            quantized, scale, operands[f"{prefix}.{which}.weight"],
            operands[f"{prefix}.{which}.scale"], torch.float8_e8m0fnu)
        return quantized, scale, result

    input_fp8, input_scale, gate = projection("w1", hidden_input)
    repeated_fp8, repeated_scale, up = projection("w3", hidden_input)
    if raw(input_fp8) != raw(repeated_fp8) or raw(input_scale) != raw(repeated_scale):
        raise ValueError("the same V4 input quantized differently for w1 and w3")
    activation_f32 = (F.silu(torch.clamp(gate.float(), max=config["swiglu_limit"])) *
                      torch.clamp(up.float(), -config["swiglu_limit"],
                                  config["swiglu_limit"]))
    if route_weight is not None:
        activation_f32 *= torch.tensor(route_weight, dtype=torch.float32, device="cuda")
    activation = activation_f32.to(torch.bfloat16)
    activation_fp8, activation_scale, result = projection("w2", activation)
    torch.cuda.synchronize()

    values = {
        "input_bf16": hidden_input,
        "input_fp8": input_fp8,
        "input_scale_e8m0": input_scale,
        "gate_bf16": gate,
        "up_bf16": up,
        "swiglu_bf16": activation,
        "swiglu_fp8": activation_fp8,
        "swiglu_scale_e8m0": activation_scale,
        "output_bf16": result,
    }
    output.mkdir()
    artifacts = []
    for role, value in values.items():
        payload = raw(value)
        (output / f"{role}.bin").write_bytes(payload)
        artifacts.append({"role": role, "dtype": str(value.dtype).removeprefix("torch."),
                          "shape": list(value.shape), "bytes": len(payload),
                          "sha256": digest(payload)})
    receipt = {
        "schema_version": 1,
        "kind": "deepseek-v4-official-single-expert-reference",
        "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
        "layer": layer, "expert": expert,
        "route_weight": route_weight,
        "config_sha256": digest(config_bytes),
        "index_sha256": digest(index_bytes),
        "reference_model_sha256": digest((source / "model.py").read_bytes()),
        "reference_kernel_sha256": digest((source / "kernel.py").read_bytes()),
        "script_sha256": digest(Path(__file__).read_bytes()),
        "source_tensors_sha256": source_hashes,
        "contract": {"hidden_size": hidden, "intermediate_size": intermediate,
                     "activation_group": 128, "weight_group": 32,
                     "swiglu_limit": config["swiglu_limit"]},
        "environment": {"python": platform.python_version(),
                        "torch": torch.__version__, "cuda": torch.version.cuda,
                        "device": torch.cuda.get_device_name(),
                        "capability": list(torch.cuda.get_device_capability())},
        "artifacts": artifacts,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"receipt": str(output / "receipt.json"),
                      "output_sha256": artifacts[-1]["sha256"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--route-weight", type=float)
    args = parser.parse_args()
    run(args.model, args.output, args.layer, args.expert, args.route_weight)
