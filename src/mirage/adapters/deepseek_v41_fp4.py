"""DeepSeek-V4.1 routed-Expert source contract and zero-repack finalizer."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from ..errors import MirageError
from ..execution_build import CompiledExpertPayload
from ..inspection import ModelInspection, TensorRecord
from ..model import ExpertKey
from ..physical import ExpertBlock
from ..source_reader import SourceTensorReader
from .deepseek_fp4 import (
    DeepseekFp4ExpertSource,
    collect_expert_grid,
    compile_expert_block,
    expert_records,
)


def _fixed(values: dict, name: str, expected: object) -> None:
    actual = values.get(name)
    if name not in values or type(actual) is not type(expected) or actual != expected:
        raise MirageError(f"unsupported DeepSeek-V4.1 {name}: {actual!r}")


def _positive_int(values: dict, name: str) -> int:
    value = values.get(name)
    if type(value) is not int or value <= 0:
        raise MirageError(f"DeepSeek-V4.1 {name} must be a positive integer")
    return value


DeepseekV41Fp4ExpertSource = DeepseekFp4ExpertSource


@dataclass(frozen=True)
class DeepseekV41Fp4ExpertContract:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_experts: int
    top_k: int
    swiglu_limit: float
    source_tensors: tuple[DeepseekV41Fp4ExpertSource, ...]
    config_canonical_sha256: str
    source_layout_sha256: str


def inspect_deepseek_v41_fp4_experts(
    config: dict, inspection: ModelInspection
) -> DeepseekV41Fp4ExpertContract:
    """Strictly admit the complete main routed-Expert grid, not the full model."""
    if type(config) is not dict or not isinstance(inspection, ModelInspection):
        raise MirageError("DeepSeek-V4.1 Expert admission requires config and inspection")
    _fixed(config, "architectures", ["DeepseekV41ForCausalLM"])
    _fixed(config, "model_type", "deepseek_v41")
    _fixed(config, "dtype", "bfloat16")
    quantization = config.get("quantization_config")
    if type(quantization) is not dict or set(quantization) != {
        "quant_method", "activation_scheme", "weight_block_size", "scale_fmt", "expert_dtype"
    }:
        raise MirageError("DeepSeek-V4.1 requires the supported FP8/FP4 serialization")
    for name, expected in (
        ("quant_method", "fp8"), ("activation_scheme", "dynamic"),
        ("weight_block_size", [32, 32]), ("scale_fmt", "ue8m0"),
        ("expert_dtype", "fp4"),
    ):
        _fixed(quantization, name, expected)
    text = config.get("text_config")
    if type(text) is not dict:
        raise MirageError("DeepSeek-V4.1 text_config is missing")
    for name, expected in (
        ("model_type", "deepseek_v41_text"), ("hidden_act", "silu"),
        ("n_shared_experts", 1), ("scoring_func", "sqrtsoftplus"),
        ("topk_method", "noaux_tc"), ("norm_topk_prob", True),
    ):
        _fixed(text, name, expected)
    hidden = _positive_int(text, "hidden_size")
    intermediate = _positive_int(text, "moe_intermediate_size")
    layers = _positive_int(text, "num_hidden_layers")
    experts = _positive_int(text, "n_routed_experts")
    top_k = _positive_int(text, "num_experts_per_tok")
    limit = text.get("swiglu_limit")
    if type(limit) not in (int, float) or not math.isfinite(float(limit)) or float(limit) <= 0:
        raise MirageError("DeepSeek-V4.1 swiglu_limit must be finite and positive")
    if top_k > experts or hidden % 32 or intermediate % 32:
        raise MirageError("DeepSeek-V4.1 Expert dimensions/top-k are unsupported")
    for name, expected in (
        ("schema_version", 1), ("architectures", ("DeepseekV41ForCausalLM",)),
        ("model_type", "deepseek_v41"), ("quant_method", "fp8"),
        ("hidden_layers", layers), ("routed_experts", experts),
        ("experts_per_token", top_k),
    ):
        actual = getattr(inspection, name)
        if type(actual) is not type(expected) or actual != expected:
            raise MirageError(f"DeepSeek-V4.1 inspection {name} differs from config")

    sources = collect_expert_grid(inspection, hidden, intermediate, layers, experts)
    try:
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":"),
                               allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise MirageError("DeepSeek-V4.1 config must contain finite JSON") from exc
    return DeepseekV41Fp4ExpertContract(
        hidden, intermediate, layers, experts, top_k, float(limit), sources,
        hashlib.sha256(canonical).hexdigest(), inspection.layout_sha256,
    )


class DeepseekV41Fp4ExpertBlockCompiler:
    """Copy the six source operands into the final direct-consumption layout."""

    def __init__(self, contract: DeepseekV41Fp4ExpertContract) -> None:
        if not isinstance(contract, DeepseekV41Fp4ExpertContract):
            raise MirageError("DeepSeek-V4.1 finalizer requires its detected contract")
        self._contract = contract
        self._experts = expert_records(contract.source_tensors)

    def __call__(self, block: ExpertBlock,
                 source: SourceTensorReader) -> CompiledExpertPayload:
        return compile_expert_block(
            block, source, self._experts,
            self._contract.hidden_size, self._contract.intermediate_size,
        )
