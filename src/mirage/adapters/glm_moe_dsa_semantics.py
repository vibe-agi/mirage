"""Offline semantic selection for the pinned MoE-DSA native kernel family."""

from __future__ import annotations

import math

from ..errors import MirageError

# These are architecture/kernel behavior, not configurable checkpoint defaults.
# Sources: pinned deepseek_v32/attention.py and common/kernels.py in the graph.
_OPERATION_SEMANTICS = {
    "indexer_norm_epsilon": 1e-6,
    "indexer_norm_intermediate_dtype": "fp32",
    "mla_scale_rule": "fp32-amax-per-128",
    "indexer_scale_rule": "fp32-power-of-two-per-head",
    "indexer_weight_rule": "weight-times-qscale-times-softmax-scale-times-head-scale",
}
_SELECTED_NATIVE_PROFILE = {
    **_OPERATION_SEMANTICS,
    "rms_norm_epsilon": 1e-5,
    "rope_type": "default",
    "rope_theta": 8000000.0,
    "rotary_dim": 64,
    "partial_rotary_factor": 1.0,
    "attention_rope_interleaved": True,
    "indexer_rope_interleaved": True,
    "compute_dtype": "bf16",
    "rope_table_dtype": "bf16",
}


def _positive_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MirageError(f"GLM MoE-DSA {label} must be finite and positive")
    try:
        number = float(value)
    except OverflowError as exc:
        raise MirageError(f"GLM MoE-DSA {label} is too large") from exc
    if not math.isfinite(number) or number <= 0:
        raise MirageError(f"GLM MoE-DSA {label} must be finite and positive")
    return number


def derive_execution_semantics(config: dict[str, object]) -> dict[str, object]:
    """Read actual config values; do not substitute the selected kernel profile."""
    rope = config.get("rope_parameters")
    if (
        not isinstance(rope, dict)
        or rope.keys() - {"rope_type", "rope_theta", "partial_rotary_factor"}
        or rope.get("rope_type") != "default"
    ):
        raise MirageError("GLM MoE-DSA requires explicit default RoPE parameters")
    head = config.get("qk_rope_head_dim")
    factor = _positive_number(rope.get("partial_rotary_factor", 1.0), "rotary factor")
    if type(head) is not int or head <= 0 or head % 2 or factor > 1:
        raise MirageError("GLM MoE-DSA rotary dimensions are unsupported")
    rotary_dim = int(head * factor)
    if rotary_dim < 2 or rotary_dim % 2:
        raise MirageError("GLM MoE-DSA rotary dimensions must be positive and even")
    for field in ("rope_interleave", "indexer_rope_interleave"):
        if type(config.get(field)) is not bool:
            raise MirageError(f"GLM MoE-DSA {field} must be boolean")
    if config.get("dtype") != "bfloat16":
        raise MirageError("GLM MoE-DSA selected execution requires bfloat16 compute")
    return {
        **_OPERATION_SEMANTICS,
        "rms_norm_epsilon": _positive_number(config.get("rms_norm_eps"), "RMS epsilon"),
        "rope_type": rope["rope_type"],
        "rope_theta": _positive_number(rope.get("rope_theta"), "RoPE theta"),
        "rotary_dim": rotary_dim,
        "partial_rotary_factor": factor,
        "attention_rope_interleaved": config["rope_interleave"],
        "indexer_rope_interleaved": config["indexer_rope_interleave"],
        "compute_dtype": "bf16",
        "rope_table_dtype": "bf16",
    }


def require_native_execution_semantics(value: object) -> None:
    """Fail closed before emitting opaque Kernel IDs with fixed math semantics."""
    if (
        not isinstance(value, dict)
        or value.keys() != _SELECTED_NATIVE_PROFILE.keys()
        or any(
            type(value[key]) is not type(expected) or value[key] != expected
            for key, expected in _SELECTED_NATIVE_PROFILE.items()
        )
    ):
        raise MirageError("GLM MoE-DSA execution semantics have no selected native ABI")
