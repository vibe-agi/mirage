"""Offline Qwen3 MoE source contract, not a CUDA/kernel qualification."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from ..errors import MirageError
from ..inspection import ModelInspection, TensorRecord
from ..model import ExpertKey


def _fixed(values: dict, name: str, expected: object) -> None:
    actual = values.get(name)
    if name not in values or type(actual) is not type(expected) or actual != expected:
        raise MirageError(f"unsupported Qwen3 MoE {name}: {actual!r}")


def _positive_int(values: dict, name: str) -> int:
    value = values.get(name)
    if type(value) is not int or value <= 0:
        raise MirageError(f"Qwen3 MoE {name} must be a positive integer, not bool")
    return value


def _positive_float(values: dict, name: str) -> float:
    value = values.get(name)
    if type(value) not in (int, float):
        raise MirageError(f"Qwen3 MoE {name} must be finite and positive")
    try:
        result = float(value)
    except OverflowError as exc:
        raise MirageError(f"Qwen3 MoE {name} must be finite and positive") from exc
    if not math.isfinite(result) or result <= 0:
        raise MirageError(f"Qwen3 MoE {name} must be finite and positive")
    return result


@dataclass(frozen=True)
class Qwen3MoeSourceTensor:
    """One source role; the actual stored dtype is never a loader-cast claim."""

    role: str
    layer_id: int | None
    expert_id: int | None
    tensor: TensorRecord


@dataclass(frozen=True)
class Qwen3MoeFp8Contract:
    """Immutable source facts; no Package layout or native capability promise."""

    hidden_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_experts: int
    num_experts_per_tok: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    # (projection, first output channel, output channel count), Q then K then V.
    qkv_segments: tuple[tuple[str, int, int], ...]
    source_tensors: tuple[Qwen3MoeSourceTensor, ...]
    config_canonical_sha256: str
    source_layout_sha256: str


def inspect_qwen3_moe_fp8(
    config: dict, inspection: ModelInspection
) -> Qwen3MoeFp8Contract:
    """Extract the complete serialization contract from supplied metadata.

    This function does not read inspection.root or any tensor payload. The caller
    must bind config and inspection to the same authenticated source snapshot.
    config_canonical_sha256 identifies this dictionary, NOT the original raw
    config.json bytes. In particular, inventory cannot independently prove the
    original epsilon/theta values. No native shape/provider support is implied.

    Supported source weights are E4M3 with F32 block scales; unquantized roles
    accept F32/BF16 and retain their actual source dtype. No payload validation,
    dtype conversion, requantization, or native alignment admission happens here.
    torch_dtype must be "bfloat16". An optional dtype alias is accepted only as
    the identical "bfloat16" string; it never overrides torch_dtype.
    Unsupported/inconsistent metadata raises MirageError. Physical file-range
    verification remains the supplied ModelInspection producer's responsibility.
    """
    if type(config) is not dict:
        raise MirageError("Qwen3 MoE config must be a dictionary")
    if "rope_parameters" in config or "text_config" in config:
        raise MirageError("Qwen3 MoE requires its supported flat config and legacy unscaled RoPE")
    for name, expected in (
        ("architectures", ["Qwen3MoeForCausalLM"]), ("model_type", "qwen3_moe"),
        ("hidden_act", "silu"), ("attention_bias", False),
        ("use_sliding_window", False), ("sliding_window", None),
        ("rope_scaling", None), ("decoder_sparse_step", 1), ("mlp_only_layers", []),
        ("norm_topk_prob", True), ("tie_word_embeddings", False), ("torch_dtype", "bfloat16"),
    ):
        _fixed(config, name, expected)
    if "dtype" in config:
        _fixed(config, "dtype", "bfloat16")
    quantization = config.get("quantization_config")
    if type(quantization) is not dict or set(quantization) != {
        "quant_method", "fmt", "activation_scheme", "weight_block_size", "modules_to_not_convert"
    }:
        raise MirageError("Qwen3 MoE requires a block FP8 quantization_config")
    for name, expected in (("quant_method", "fp8"), ("fmt", "e4m3"),
                           ("activation_scheme", "dynamic"), ("weight_block_size", [128, 128])):
        _fixed(quantization, name, expected)
    dimensions = {name: _positive_int(config, name) for name in (
        "hidden_size", "moe_intermediate_size", "num_hidden_layers", "num_experts",
        "num_experts_per_tok", "num_attention_heads", "num_key_value_heads",
        "head_dim", "vocab_size", "max_position_embeddings",
    )}
    epsilon = _positive_float(config, "rms_norm_eps")
    theta = _positive_float(config, "rope_theta")
    if dimensions["num_experts_per_tok"] > dimensions["num_experts"]:
        raise MirageError("Qwen3 MoE Top-K exceeds its Expert count")
    if (dimensions["num_attention_heads"] % dimensions["num_key_value_heads"] or
            dimensions["head_dim"] % 2):
        raise MirageError("Qwen3 MoE requires integral GQA head groups and an even RoPE head_dim")
    if not isinstance(inspection, ModelInspection):
        raise MirageError("Qwen3 MoE requires a complete ModelInspection")
    for name, expected in (
        ("schema_version", 1), ("architectures", ("Qwen3MoeForCausalLM",)),
        ("model_type", "qwen3_moe"), ("quant_method", "fp8"), ("quant_scope", ""),
        ("hidden_layers", dimensions["num_hidden_layers"]),
        ("experts_per_token", dimensions["num_experts_per_tok"]),
    ):
        actual = getattr(inspection, name)
        if type(actual) is not type(expected) or actual != expected:
            raise MirageError(f"Qwen3 MoE inspection {name} differs from config")
    # Current generic inspection has no num_experts alias. The complete actual
    # Expert grid below is authoritative even when that summary field is None.
    if inspection.routed_experts is not None and (
            type(inspection.routed_experts) is not int or
            inspection.routed_experts != dimensions["num_experts"]):
        raise MirageError("Qwen3 MoE inspection Expert count differs from config")
    q_width = dimensions["num_attention_heads"] * dimensions["head_dim"]
    kv_width = dimensions["num_key_value_heads"] * dimensions["head_dim"]
    expected_count = 3 + dimensions["num_hidden_layers"] * (13 + 6 * dimensions["num_experts"])
    if inspection.indexed_tensors != expected_count or len(inspection.tensor_records) != expected_count:
        raise MirageError("Qwen3 MoE requires the complete source tensor inventory")
    exclusions = quantization.get("modules_to_not_convert")
    expected_exclusions = {"lm_head"} | {
        f"model.layers.{layer}.{name}"
        for layer in range(dimensions["num_hidden_layers"])
        for name in ("input_layernorm", "mlp.gate", "post_attention_layernorm")
    }
    if (type(exclusions) is not list or any(type(name) is not str for name in exclusions) or
            len(exclusions) != len(expected_exclusions) or set(exclusions) != expected_exclusions):
        raise MirageError("Qwen3 MoE FP8 modules_to_not_convert differs from the supported source family")
    records: dict[str, TensorRecord] = {}
    for tensor in inspection.tensor_records:
        if tensor.name in records:
            raise MirageError(f"Qwen3 MoE source inventory repeats tensor {tensor.name}")
        records[tensor.name] = tensor
    sources: list[Qwen3MoeSourceTensor] = []

    def add(
        name: str, role: str, shape: tuple[int, ...],
        dtypes: tuple[str, ...] = ("F32", "BF16"),
        layer: int | None = None, expert: int | None = None,
    ) -> None:
        try:
            tensor = records.pop(name)
        except KeyError as exc:
            raise MirageError(f"Qwen3 MoE source inventory is missing tensor {name}") from exc
        if (type(tensor.shape) is not tuple or
                any(type(axis) is not int or axis <= 0 for axis in tensor.shape) or
                tensor.shape != shape or tensor.dtype not in dtypes):
            raise MirageError(f"Qwen3 MoE source tensor {name} shape/dtype differs from config")
        element_bytes = {"F8_E4M3": 1, "BF16": 2, "F32": 4}[tensor.dtype]
        if type(tensor.storage_bytes) is not int or tensor.storage_bytes != math.prod(shape) * element_bytes:
            raise MirageError(f"Qwen3 MoE source tensor {name} byte count differs")
        key = None if expert is None else ExpertKey(layer, expert)
        category = "routed_expert" if key is not None else "router" if role == "router.weight" else "other"
        if (tensor.expert != key or tensor.category != category or
                (key is not None and (type(tensor.expert.layer_id) is not int or
                                      type(tensor.expert.expert_id) is not int))):
            raise MirageError(f"Qwen3 MoE source tensor {name} role/Expert identity differs")
        sources.append(Qwen3MoeSourceTensor(role, layer, expert, tensor))

    def projection(
        base: str, role: str, shape: tuple[int, int], layer: int,
        expert: int | None = None,
    ) -> None:
        add(base + ".weight", role + ".weight", shape, ("F8_E4M3",), layer, expert)
        # Source block grids include partial edge blocks. A selected native
        # provider may impose stronger shape/padding rules during Offline Build.
        add(base + ".weight_scale_inv", role + ".scale", tuple((v + 127) // 128 for v in shape),
            ("F32",), layer, expert)

    hidden = dimensions["hidden_size"]
    intermediate = dimensions["moe_intermediate_size"]
    vocab = dimensions["vocab_size"]
    add("model.embed_tokens.weight", "embedding.weight", (vocab, hidden))
    add("model.norm.weight", "final_norm.weight", (hidden,))
    add("lm_head.weight", "lm_head.weight", (vocab, hidden))
    for layer in range(dimensions["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        for source, role, shape in (
            ("input_layernorm", "input_norm.weight", (hidden,)),
            ("post_attention_layernorm", "post_attention_norm.weight", (hidden,)),
            ("self_attn.q_norm", "q_norm.weight", (dimensions["head_dim"],)),
            ("self_attn.k_norm", "k_norm.weight", (dimensions["head_dim"],)),
            ("mlp.gate", "router.weight", (dimensions["num_experts"], hidden)),
        ):
            add(f"{prefix}.{source}.weight", role, shape, layer=layer)
        for name, shape in (("q", (q_width, hidden)), ("k", (kv_width, hidden)),
                            ("v", (kv_width, hidden)), ("o", (hidden, q_width))):
            projection(f"{prefix}.self_attn.{name}_proj", f"attention.{name}", shape, layer)
        for expert in range(dimensions["num_experts"]):
            for name, shape in (("gate", (intermediate, hidden)), ("up", (intermediate, hidden)),
                                ("down", (hidden, intermediate))):
                projection(f"{prefix}.mlp.experts.{expert}.{name}_proj", f"expert.{name}",
                           shape, layer, expert)
    total_bytes = sum(source.tensor.storage_bytes for source in sources)
    if (type(inspection.indexed_storage_bytes) is not int or
            type(inspection.observed_storage_bytes) is not int or
            inspection.indexed_storage_bytes != total_bytes or
            inspection.observed_storage_bytes != total_bytes):
        raise MirageError("Qwen3 MoE inspection source byte totals differ from tensor inventory")
    expert_bytes: dict[ExpertKey, int] = {}
    for source in sources:
        key = source.tensor.expert
        if key is not None:
            expert_bytes[key] = expert_bytes.get(key, 0) + source.tensor.storage_bytes
    if inspection.expert_resident_bytes != expert_bytes:
        raise MirageError("Qwen3 MoE inspection Expert inventory differs from source tensors")
    try:
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise MirageError("Qwen3 MoE config must contain finite JSON values") from exc
    return Qwen3MoeFp8Contract(
        **dimensions,
        rms_norm_eps=epsilon,
        rope_theta=theta,
        qkv_segments=(("q", 0, q_width), ("k", q_width, kv_width),
                      ("v", q_width + kv_width, kv_width)),
        source_tensors=tuple(sources),
        config_canonical_sha256=hashlib.sha256(canonical).hexdigest(),
        source_layout_sha256=inspection.layout_sha256,
    )
