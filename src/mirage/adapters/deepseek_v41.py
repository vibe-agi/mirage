"""Strict source-family contract for the official DeepSeek-V4.1 checkpoint."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from ..errors import MirageError
from ..inspection import ModelInspection, TensorRecord
from .deepseek_v41_fp4 import (
    DeepseekV41Fp4ExpertContract,
    inspect_deepseek_v41_fp4_experts,
)
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ..model_composition import Nvfp4SourceLock
    from .deepseek_v41_nvfp4 import DeepseekV41Nvfp4ExpertContract

_ELEMENT_BYTES = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}


def _fixed(values: dict, name: str, expected: object) -> None:
    actual = values.get(name)
    if name not in values or type(actual) is not type(expected) or actual != expected:
        raise MirageError(f"unsupported DeepSeek-V4.1 {name}: {actual!r}")


def _positive_int(values: dict, name: str) -> int:
    value = values.get(name)
    if type(value) is not int or value <= 0:
        raise MirageError(f"DeepSeek-V4.1 {name} must be a positive integer")
    return value


def _positive_float(values: dict, name: str) -> float:
    value = values.get(name)
    if type(value) not in (int, float) or not math.isfinite(float(value)) or value <= 0:
        raise MirageError(f"DeepSeek-V4.1 {name} must be finite and positive")
    return float(value)


def _int_tuple(values: dict, name: str, *, length: int | None = None) -> tuple[int, ...]:
    value = values.get(name)
    if (type(value) is not list or any(type(item) is not int or item < 0 for item in value)
            or (length is not None and len(value) != length)):
        raise MirageError(f"DeepSeek-V4.1 {name} must be an integer array")
    return tuple(value)


@dataclass(frozen=True)
class DeepseekV41SourceTensor:
    scope: str
    role: str
    layer_id: int | None
    expert_id: int | None
    tensor: TensorRecord


@dataclass(frozen=True)
class DeepseekV41Contract:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    head_dim: int
    rope_head_dim: int
    q_lora_rank: int
    o_lora_rank: int
    o_groups: int
    vocab_size: int
    max_position_embeddings: int
    compress_rope_theta: int
    rope_factor: int
    rope_original_seq_len: int
    rope_beta_fast: int
    rope_beta_slow: int
    rms_norm_eps: float
    routed_scaling_factor: float
    sliding_window: int
    compress_ratios: tuple[int, ...]
    kv_source_layers: tuple[int, ...]
    index_source_layers: tuple[int, ...]
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    candidate_source_layer: int
    candidate_topk_blocks: int
    candidate_block_size: int
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    engram_layer_ids: tuple[int, ...]
    engram_num_embeddings: tuple[int, ...]
    engram_max_ngram_size: int
    engram_n_heads: int
    engram_head_dim: int
    num_mtp_layers: int
    dspark_target_layer_ids: tuple[int, ...]
    dspark_markov_rank: int
    vision_num_hidden_layers: int
    vision_hidden_size: int
    vision_intermediate_size: int
    vision_patch_size: int
    expert: DeepseekV41Fp4ExpertContract | 'DeepseekV41Nvfp4ExpertContract'
    source_tensors: tuple[DeepseekV41SourceTensor, ...]
    config_canonical_sha256: str
    source_layout_sha256: str


def _inspect_deepseek_v41_with_expert(config: dict, inspection: ModelInspection,
                                      expert: object) -> DeepseekV41Contract:
    """Admit the complete serialized family; make no native-kernel promise."""
    if not isinstance(expert, DeepseekV41Fp4ExpertContract):
        from .deepseek_v41_nvfp4 import DeepseekV41Nvfp4ExpertContract
        if not isinstance(expert, DeepseekV41Nvfp4ExpertContract):
            raise MirageError("DeepSeek-V4.1 Expert contract is unsupported")
    text = config.get("text_config")
    vision = config.get("vision_config")
    if type(text) is not dict or type(vision) is not dict:
        raise MirageError("DeepSeek-V4.1 text_config and vision_config are required")
    for name, expected in (
        ("attention_bias", False), ("attention_dropout", 0.0),
        ("use_cache", True), ("tie_word_embeddings", False),
        ("num_key_value_heads", 1), ("n_shared_experts", 1),
    ):
        _fixed(text, name, expected)

    hidden = _positive_int(text, "hidden_size")
    intermediate = _positive_int(text, "moe_intermediate_size")
    layers = _positive_int(text, "num_hidden_layers")
    heads = _positive_int(text, "num_attention_heads")
    head_dim = _positive_int(text, "head_dim")
    rope_dim = _positive_int(text, "qk_rope_head_dim")
    q_rank = _positive_int(text, "q_lora_rank")
    o_rank = _positive_int(text, "o_lora_rank")
    o_groups = _positive_int(text, "o_groups")
    vocab = _positive_int(text, "vocab_size")
    max_positions = _positive_int(text, "max_position_embeddings")
    _fixed(text, "compress_rope_theta", 160000)
    window = _positive_int(text, "sliding_window")
    index_heads = _positive_int(text, "index_n_heads")
    index_dim = _positive_int(text, "index_head_dim")
    index_topk = _positive_int(text, "index_topk")
    candidate_source = _positive_int(text, "candidate_source_layer_id")
    candidate_topk = _positive_int(text, "candidate_topk_blocks")
    candidate_block = _positive_int(text, "candidate_block_size")
    hc_mult = _positive_int(text, "hc_mult")
    hc_iters = _positive_int(text, "hc_sinkhorn_iters")
    engram_max_ngram = _positive_int(text, "engram_max_ngram_size")
    engram_heads = _positive_int(text, "engram_n_heads")
    engram_dim = _positive_int(text, "engram_head_dim")
    mtp_layers = _positive_int(text, "num_nextn_predict_layers")
    dspark_experts = _positive_int(text, "dspark_n_routed_experts")
    dspark_topk = _positive_int(text, "dspark_num_experts_per_tok")
    dspark_rank = _positive_int(text, "dspark_markov_rank")
    compress = _int_tuple(text, "compress_ratios", length=layers + mtp_layers)
    kv_sources = _int_tuple(text, "kv_source_layer_ids")
    index_sources = _int_tuple(text, "index_source_layer_ids")
    engram_layers = _int_tuple(text, "engram_layer_ids")
    engram_rows = _int_tuple(text, "engram_num_embeddings", length=len(engram_layers))
    target_layers = _int_tuple(text, "dspark_target_layer_ids")
    if (rope_dim > head_dim or heads % o_groups or hidden % 32 or intermediate % 32 or
            q_rank % 32 or head_dim % 32 or index_dim % 32 or dspark_topk > dspark_experts or
            any(layer >= layers for layer in kv_sources + index_sources + engram_layers + target_layers) or
            not set(kv_sources).issubset(index_sources) or candidate_source not in index_sources or
            any(compress[layer] <= 0 for layer in kv_sources) or
            any(compress[layer] == 0 for layer in index_sources)):
        raise MirageError("DeepSeek-V4.1 topology relationships are unsupported")
    for name, expected in (
        ("model_type", "deepseek_v41_vision"),
        ("num_attention_heads", 16),
        ("rope_theta", 10000),
    ):
        _fixed(vision, name, expected)
    vision_layers = _positive_int(vision, "num_hidden_layers")
    vision_hidden = _positive_int(vision, "hidden_size")
    vision_intermediate = _positive_int(vision, "intermediate_size")
    vision_patch = _positive_int(vision, "patch_size")
    rope = text.get("rope_scaling")
    if type(rope) is not dict or set(rope) != {
        "rope_type", "factor", "beta_fast", "beta_slow", "original_max_position_embeddings"
    }:
        raise MirageError("DeepSeek-V4.1 YaRN contract differs")
    for name, expected in (("rope_type", "yarn"), ("factor", 16), ("beta_fast", 32),
                           ("beta_slow", 1), ("original_max_position_embeddings", 65536)):
        _fixed(rope, name, expected)

    records: dict[str, TensorRecord] = {}
    for tensor in inspection.tensor_records:
        if tensor.name in records:
            raise MirageError(f"DeepSeek-V4.1 repeats source tensor {tensor.name}")
        records[tensor.name] = tensor
    if (inspection.indexed_tensors != len(records) or
            inspection.indexed_storage_bytes != inspection.observed_storage_bytes or
            inspection.observed_storage_bytes != sum(item.storage_bytes for item in records.values())):
        raise MirageError("DeepSeek-V4.1 source inventory byte totals differ")
    sources: list[DeepseekV41SourceTensor] = []

    def take(name: str, role: str, shape: tuple[int, ...], dtype: str, category: str,
             *, scope: str = "text", layer: int | None = None,
             expert_id: int | None = None) -> None:
        try:
            tensor = records.pop(name)
        except KeyError as exc:
            raise MirageError(f"DeepSeek-V4.1 source tensor is missing: {name}") from exc
        expected_bytes = math.prod(shape) * _ELEMENT_BYTES[dtype]
        if (tensor.shape != shape or tensor.dtype != dtype or
                tensor.storage_bytes != expected_bytes or tensor.category != category or
                tensor.expert is not None and category != "routed_expert"):
            raise MirageError(f"DeepSeek-V4.1 source tensor differs: {name}")
        sources.append(DeepseekV41SourceTensor(scope, role, layer, expert_id, tensor))

    def fp8(base: str, role: str, rows: int, columns: int, *, scope: str, layer: int,
            category: str = "other") -> None:
        take(base + ".weight", role + ".weight", (rows, columns), "F8_E4M3", category,
             scope=scope, layer=layer)
        take(base + ".scale", role + ".scale", ((rows + 31) // 32, (columns + 31) // 32),
             "F8_E8M0", category, scope=scope, layer=layer)

    def attention(prefix: str, *, scope: str, layer: int) -> None:
        take(prefix + ".attn_sink", "attention.sink", (heads,), "F32", "other",
             scope=scope, layer=layer)
        fp8(prefix + ".wq_a", "attention.wq_a", q_rank, hidden, scope=scope, layer=layer)
        take(prefix + ".q_norm.weight", "attention.q_norm", (q_rank,), "BF16", "other",
             scope=scope, layer=layer)
        fp8(prefix + ".wq_b", "attention.wq_b", heads * head_dim, q_rank,
             scope=scope, layer=layer)
        fp8(prefix + ".wkv", "attention.wkv", head_dim, hidden, scope=scope, layer=layer)
        take(prefix + ".kv_norm.weight", "attention.kv_norm", (head_dim,), "BF16", "other",
             scope=scope, layer=layer)
        fp8(prefix + ".wo_a", "attention.wo_a", o_groups * o_rank,
             heads * head_dim // o_groups, scope=scope, layer=layer)
        fp8(prefix + ".wo_b", "attention.wo_b", hidden, o_groups * o_rank,
             scope=scope, layer=layer)

    def shared(prefix: str, *, scope: str, layer: int) -> None:
        for projection, rows, columns in (("w1", intermediate, hidden),
                                          ("w2", hidden, intermediate),
                                          ("w3", intermediate, hidden)):
            fp8(f"{prefix}.{projection}", f"shared.{projection}", rows, columns,
                 scope=scope, layer=layer, category="shared_expert")

    def hyper(prefix: str, *, scope: str, layer: int) -> None:
        mix = (2 + hc_mult) * hc_mult
        for side in ("attn", "ffn"):
            take(f"{prefix}.hc_{side}_fn", f"hc.{side}.fn", (mix, hc_mult * hidden),
                 "F32", "other", scope=scope, layer=layer)
            take(f"{prefix}.hc_{side}_base", f"hc.{side}.base", (mix,), "F32", "other",
                 scope=scope, layer=layer)
            take(f"{prefix}.hc_{side}_scale", f"hc.{side}.scale", (3,), "F32", "other",
                 scope=scope, layer=layer)

    take("embed.weight", "embedding.weight", (vocab, hidden), "BF16", "other")
    take("norm.weight", "final_norm.weight", (hidden,), "BF16", "other")
    take("head.weight", "lm_head.weight", (vocab, hidden), "BF16", "other")
    for layer in range(layers):
        prefix = f"layers.{layer}"
        attention(prefix + ".attn", scope="text", layer=layer)
        for name in ("attn_norm", "ffn_norm"):
            take(f"{prefix}.{name}.weight", name, (hidden,), "BF16", "other", layer=layer)
        hyper(prefix, scope="text", layer=layer)
        take(f"{prefix}.ffn.gate.weight", "router.weight", (expert.num_experts, hidden),
             "BF16", "router", layer=layer)
        take(f"{prefix}.ffn.gate.bias", "router.bias", (expert.num_experts,),
             "F32", "router", layer=layer)
        take(f"{prefix}.ffn.gate.bias_vl", "router.bias_vl", (expert.num_experts,),
             "F32", "other", layer=layer)
        shared(prefix + ".ffn.shared_experts", scope="text", layer=layer)
        if layer in kv_sources:
            take(f"{prefix}.attn.compressor.norm.weight", "compressor.norm", (head_dim,),
                 "BF16", "other", layer=layer)
            take(f"{prefix}.attn.compressor.wkv.weight", "compressor.wkv", (head_dim, hidden),
                 "BF16", "other", layer=layer)
            if compress[layer] > 1:
                take(f"{prefix}.attn.compressor.wgate.weight", "compressor.wgate",
                     (head_dim, hidden), "BF16", "other", layer=layer)
        if layer in index_sources:
            fp8(f"{prefix}.attn.indexer.wq_b", "indexer.wq_b",
                 index_heads * index_dim, q_rank, scope="text", layer=layer)
            take(f"{prefix}.attn.indexer.weights_proj.weight", "indexer.weights_proj",
                 (index_heads, hidden), "BF16", "other", layer=layer)
            if layer in kv_sources:
                take(f"{prefix}.attn.indexer.wk.weight", "indexer.wk", (index_dim, head_dim),
                     "BF16", "other", layer=layer)
                take(f"{prefix}.attn.indexer.k_norm.weight", "indexer.k_norm", (index_dim,),
                     "BF16", "other", layer=layer)
        if layer in engram_layers:
            slot = engram_layers.index(layer)
            rows = engram_rows[slot]
            take(f"{prefix}.engram.embed.weight", "engram.embed.weight",
                 (rows, engram_dim), "F8_E4M3", "other", layer=layer)
            take(f"{prefix}.engram.embed.scale", "engram.embed.scale",
                 (rows, engram_dim // 32), "F8_E8M0", "other", layer=layer)
            ncols = (engram_max_ngram - 1) * engram_heads
            fp8(f"{prefix}.engram.wkv", "engram.wkv", hidden * (hc_mult + 1),
                 ncols * engram_dim, scope="text", layer=layer)
            for side in ("q", "k"):
                take(f"{prefix}.engram.{side}_weight", f"engram.{side}_weight",
                     (hc_mult, hidden), "BF16", "other", layer=layer)

    for source in expert.source_tensors:
        actual = records.pop(source.tensor.name, None)
        if actual != source.tensor:
            raise MirageError(f"DeepSeek-V4.1 Expert tensor changed: {source.tensor.name}")
        sources.append(DeepseekV41SourceTensor(
            "text", "expert." + source.role, source.expert.layer_id,
            source.expert.expert_id, source.tensor))

    for stage in range(mtp_layers):
        prefix = f"mtp.{stage}"
        attention(prefix + ".attn", scope="dspark", layer=stage)
        for name in ("attn_norm", "ffn_norm"):
            take(f"{prefix}.{name}.weight", name, (hidden,), "BF16", "other",
                 scope="dspark", layer=stage)
        hyper(prefix, scope="dspark", layer=stage)
        take(f"{prefix}.ffn.gate.weight", "router.weight", (dspark_experts, hidden),
             "BF16", "router", scope="dspark", layer=stage)
        take(f"{prefix}.ffn.gate.bias", "router.bias", (dspark_experts,), "F32", "router",
             scope="dspark", layer=stage)
        take(f"{prefix}.ffn.gate.bias_vl", "router.bias_vl", (dspark_experts,), "F32", "other",
             scope="dspark", layer=stage)
        shared(prefix + ".ffn.shared_experts", scope="dspark", layer=stage)
        for expert_id in range(dspark_experts):
            base = f"{prefix}.ffn.experts.{expert_id}"
            for projection, rows, columns in (("w1", intermediate, hidden),
                                              ("w2", hidden, intermediate),
                                              ("w3", intermediate, hidden)):
                take(f"{base}.{projection}.weight", f"expert.{projection}.weight",
                     (rows, columns // 2), "I8", "other", scope="dspark", layer=stage,
                     expert_id=expert_id)
                take(f"{base}.{projection}.scale", f"expert.{projection}.scale",
                     (rows, columns // 32), "F8_E8M0", "other", scope="dspark", layer=stage,
                     expert_id=expert_id)
        if stage == 0:
            fp8(prefix + ".main_proj", "main_proj", hidden, hidden * len(target_layers),
                 scope="dspark", layer=stage)
            take(prefix + ".main_norm.weight", "main_norm", (hidden,), "BF16", "other",
                 scope="dspark", layer=stage)
        if stage == mtp_layers - 1:
            take(prefix + ".norm.weight", "draft_norm", (hidden,), "BF16", "other",
                 scope="dspark", layer=stage)
            take(prefix + ".markov_head.embed.weight", "markov.embedding",
                 (vocab, dspark_rank), "BF16", "other", scope="dspark", layer=stage)
            take(prefix + ".markov_head.head.weight", "markov.head",
                 (vocab, dspark_rank), "BF16", "other", scope="dspark", layer=stage)
            take(prefix + ".confidence_head.proj.weight", "confidence.weight",
                 (1, hidden + dspark_rank), "BF16", "other", scope="dspark", layer=stage)

    take("vision.patch_embed.proj.weight", "patch_embed.weight",
         (vision_hidden, 3 * vision_patch * vision_patch), "BF16", "other", scope="vision")
    take("vision.patch_embed.proj.bias", "patch_embed.bias", (vision_hidden,),
         "BF16", "other", scope="vision")
    for layer in range(vision_layers):
        prefix = f"vision.blocks.{layer}"
        for name in ("norm1", "norm2"):
            take(f"{prefix}.{name}.weight", name, (vision_hidden,), "BF16", "other",
                 scope="vision", layer=layer)
        take(f"{prefix}.attn.wqkv.weight", "attention.qkv.weight",
             (3 * vision_hidden, vision_hidden), "BF16", "other", scope="vision", layer=layer)
        take(f"{prefix}.attn.wqkv.bias", "attention.qkv.bias", (3 * vision_hidden,),
             "BF16", "other", scope="vision", layer=layer)
        take(f"{prefix}.attn.wo.weight", "attention.out.weight",
             (vision_hidden, vision_hidden), "BF16", "other", scope="vision", layer=layer)
        take(f"{prefix}.attn.wo.bias", "attention.out.bias", (vision_hidden,),
             "BF16", "other", scope="vision", layer=layer)
        take(f"{prefix}.mlp.w1.weight", "mlp.w1", (2 * vision_intermediate, vision_hidden),
             "BF16", "other", scope="vision", layer=layer)
        take(f"{prefix}.mlp.w2.weight", "mlp.w2", (vision_hidden, vision_intermediate),
             "BF16", "other", scope="vision", layer=layer)
    take("vision.norm.weight", "vision.norm", (vision_hidden,), "BF16", "other", scope="vision")
    downsample = _positive_int(vision, "downsample_ratio")
    take("aligner.w1.weight", "aligner.w1.weight",
         (hidden, vision_hidden * downsample * downsample), "BF16", "other", scope="vision")
    take("aligner.w1.bias", "aligner.w1.bias", (hidden,), "BF16", "other", scope="vision")
    take("aligner.w2.weight", "aligner.w2.weight", (hidden, hidden), "BF16", "other",
         scope="vision")
    take("aligner.w2.bias", "aligner.w2.bias", (hidden,), "BF16", "other", scope="vision")
    for name in ("image_start", "image_end", "image_newline"):
        take(name, name, (hidden,), "BF16", "other", scope="vision")
    if records:
        raise MirageError(f"DeepSeek-V4.1 source inventory has unexpected tensor: {min(records)}")

    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"),
                           allow_nan=False).encode()
    return DeepseekV41Contract(
        hidden, intermediate, layers, heads, head_dim, rope_dim, q_rank, o_rank, o_groups,
        vocab, max_positions, text["compress_rope_theta"], rope["factor"],
        rope["original_max_position_embeddings"], rope["beta_fast"], rope["beta_slow"],
        _positive_float(text, "rms_norm_eps"),
        _positive_float(text, "routed_scaling_factor"), window, compress, kv_sources,
        index_sources, index_heads, index_dim, index_topk, candidate_source, candidate_topk,
        candidate_block, hc_mult, hc_iters, _positive_float(text, "hc_eps"),
        engram_layers, engram_rows, engram_max_ngram, engram_heads, engram_dim, mtp_layers,
        target_layers, dspark_rank, vision_layers, vision_hidden, vision_intermediate,
        vision_patch, expert, tuple(sources), hashlib.sha256(canonical).hexdigest(),
        inspection.layout_sha256,
    )


def inspect_deepseek_v41(config: dict, inspection: ModelInspection) -> DeepseekV41Contract:
    """Admit the complete serialized family using the legacy FP4 experts."""
    return _inspect_deepseek_v41_with_expert(
        config, inspection, inspect_deepseek_v41_fp4_experts(config, inspection))


def inspect_deepseek_v41_nvfp4(config: dict, inspection: ModelInspection, *,
                               hf_quant_config: dict, source_lock: "Nvfp4SourceLock | None" = None) -> DeepseekV41Contract:
    from .deepseek_v41_nvfp4 import inspect_deepseek_v41_nvfp4 as _inspect
    return _inspect(config, inspection, hf_quant_config=hf_quant_config, source_lock=source_lock)
