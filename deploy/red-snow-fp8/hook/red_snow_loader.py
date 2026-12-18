from __future__ import annotations

from collections.abc import Iterable, Iterator
import sys
from typing import Any


_FUSED_A_PROJECTIONS = (".q_a_proj.", ".kv_a_proj_with_mqa.")
_PER_TENSOR_SCALES = (".input_scale", ".weight_scale")
_KDA_FORGET_GATE_PROJECTIONS = (
    "model.layers.*.self_attn.f_a_proj",
    "model.layers.*.self_attn.f_b_proj",
)


def ensure_kda_forget_gate_is_unquantized(quant_config: Any) -> None:
    """Match the BF16 KDA state-path weights shipped by RED-SNOW FP8."""
    if quant_config is None or quant_config.get_name() != "modelopt_fp8":
        return
    quant_config.exclude_modules = list(
        dict.fromkeys(
            [*quant_config.exclude_modules, *_KDA_FORGET_GATE_PROJECTIONS]
        )
    )


def normalize_fused_qkv_a_scales(
    weights: Iterable[tuple[str, Any]],
) -> Iterator[tuple[str, Any]]:
    """Make paired ModelOpt scalars concatenable by the GLM5Next fused loader."""
    for name, value in weights:
        if (
            value.dim() == 0
            and any(part in name for part in _FUSED_A_PROJECTIONS)
            and name.endswith(_PER_TENSOR_SCALES)
        ):
            value = value.reshape(1)
        yield name, value


def install() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def before_model_init(*args, **kwargs):
        quant_config = kwargs.get("quant_config")
        if quant_config is None and len(args) > 2:
            quant_config = args[2]
        ensure_kda_forget_gate_is_unquantized(quant_config)

    def around_load_weights(original, model, weights, *args, **kwargs):
        last: dict[str, Any] = {}

        def observed_weights():
            for name, value in normalize_fused_qkv_a_scales(weights):
                last.update(name=name, dtype=str(value.dtype), shape=tuple(value.shape))
                yield name, value

        try:
            return original(model, observed_weights(), *args, **kwargs)
        except Exception:
            print(f"RED_SNOW_LAST_WEIGHT={last!r}", file=sys.stderr, flush=True)
            raise

    HookRegistry.register(
        "sglang.srt.models.glm5_next.Glm5NextForConditionalGeneration.__init__",
        before_model_init,
        HookType.BEFORE,
    )
    HookRegistry.register(
        "sglang.srt.models.glm5_next.Glm5NextForConditionalGeneration.load_weights",
        around_load_weights,
        HookType.AROUND,
    )
