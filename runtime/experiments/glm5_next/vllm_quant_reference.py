"""Compare the pilot CUDA quantizer with vLLM's dynamic FP8 helper."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    input_payload = (root / "input.f32").read_bytes()
    values = torch.frombuffer(bytearray(input_payload), dtype=torch.float32).clone()
    values = values.reshape(1, -1).cuda()
    quantized, scales = per_token_group_quant_fp8(
        values,
        128,
        use_ue8m0=False,
    )
    quantized_payload = (
        quantized.view(torch.uint8).contiguous().cpu().numpy().tobytes()
    )
    scale_payload = scales.contiguous().cpu().numpy().tobytes()
    (root / "vllm-quantized.fp8").write_bytes(quantized_payload)
    (root / "vllm-scales.f32").write_bytes(scale_payload)

    mirage_quantized = (root / "quantized.fp8").read_bytes()
    mirage_scales = torch.frombuffer(
        bytearray((root / "scales.f32").read_bytes()), dtype=torch.float32
    )
    vllm_scales = scales.float().cpu().reshape(-1)
    report = {
        "quantized_equal": mirage_quantized == quantized_payload,
        "quantized_differences": sum(
            left != right
            for left, right in zip(mirage_quantized, quantized_payload)
        ),
        "scale_max_abs_error": float(
            (mirage_scales - vllm_scales).abs().max().item()
        ),
        "mirage_quantized_sha256": digest(mirage_quantized),
        "vllm_quantized_sha256": digest(quantized_payload),
        "mirage_scales_sha256": digest((root / "scales.f32").read_bytes()),
        "vllm_scales_sha256": digest(scale_payload),
    }
    (root / "conformance.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
