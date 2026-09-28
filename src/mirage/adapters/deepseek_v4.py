"""Text-only source contract for the official DeepSeek-V4 FP8/FP4 family."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from ..errors import MirageError
from ..inspection import ModelInspection, TensorRecord
from .deepseek_v4_fp4 import (
    DeepseekV4Fp4ExpertContract,
    _fixed,
    _positive_int,
    inspect_deepseek_v4_fp4_experts,
)

_WIDTH = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "I64": 8}


@dataclass(frozen=True)
class DeepseekV4SourceTensor:
    role: str
    layer_id: int | None
    expert_id: int | None
    tensor: TensorRecord


@dataclass(frozen=True)
class DeepseekV4TextContract:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_experts: int
    top_k: int
    num_attention_heads: int
    head_dim: int
    rope_head_dim: int
    q_lora_rank: int
    o_lora_rank: int
    o_groups: int
    vocab_size: int
    max_positions: int
    sliding_window: int
    compress_ratios: tuple[int, ...]
    hash_layers: int
    index_heads: int
    index_dim: int
    index_topk: int
    hc_mult: int
    hc_iters: int
    hc_eps: float
    rms_eps: float
    expert: DeepseekV4Fp4ExpertContract
    source_tensors: tuple[DeepseekV4SourceTensor, ...]
    excluded_draft_tensors: tuple[TensorRecord, ...]
    config_canonical_sha256: str
    source_layout_sha256: str


def inspect_deepseek_v4_text(config: dict, inspection: ModelInspection) -> DeepseekV4TextContract:
    """Close every main-graph tensor; DSpark is an explicit excluded namespace."""
    expert = inspect_deepseek_v4_fp4_experts(config, inspection)
    hidden = _positive_int(config, "hidden_size")
    intermediate = _positive_int(config, "moe_intermediate_size")
    layers = _positive_int(config, "num_hidden_layers")
    experts = _positive_int(config, "n_routed_experts")
    top_k = _positive_int(config, "num_experts_per_tok")
    heads = _positive_int(config, "num_attention_heads")
    head_dim = _positive_int(config, "head_dim")
    rope_dim = _positive_int(config, "qk_rope_head_dim")
    q_rank = _positive_int(config, "q_lora_rank")
    o_rank = _positive_int(config, "o_lora_rank")
    groups = _positive_int(config, "o_groups")
    vocab = _positive_int(config, "vocab_size")
    positions = _positive_int(config, "max_position_embeddings")
    window = _positive_int(config, "sliding_window")
    index_heads = _positive_int(config, "index_n_heads")
    index_dim = _positive_int(config, "index_head_dim")
    index_topk = _positive_int(config, "index_topk")
    hc_mult = _positive_int(config, "hc_mult")
    hc_iters = _positive_int(config, "hc_sinkhorn_iters")
    hash_layers = _positive_int(config, "num_hash_layers")
    _positive_int(config, "num_nextn_predict_layers")
    raw_ratios = config.get("compress_ratios")
    draft_layers = len(raw_ratios) - layers if type(raw_ratios) is list else 0
    if (draft_layers <= 0 or
            any(type(ratio) is not int or ratio not in (0, 4, 128)
                for ratio in raw_ratios) or any(raw_ratios[layers:])):
        raise MirageError("DeepSeek-V4 compression schedule differs")
    ratios = tuple(raw_ratios[:layers])
    if (hash_layers > layers or rope_dim > head_dim or heads % groups or
            index_heads % 2 or any(value % 32 for value in
                                 (hidden, intermediate, head_dim, q_rank, o_rank, index_dim))):
        raise MirageError("DeepSeek-V4 text dimensions are unsupported")
    for name, expected in (("n_shared_experts", 1), ("scoring_func", "sqrtsoftplus"),
                           ("topk_method", "noaux_tc"), ("norm_topk_prob", True),
                           ("hidden_act", "silu"), ("tie_word_embeddings", False),
                           ("compress_rope_theta", 160000)):
        _fixed(config, name, expected)
    for name in ("hc_eps", "rms_norm_eps"):
        value = config.get(name)
        if type(value) not in (int, float) or not math.isfinite(float(value)) or value <= 0:
            raise MirageError(f"DeepSeek-V4 {name} must be finite and positive")
    records = {tensor.name: tensor for tensor in inspection.tensor_records}
    if (len(records) != inspection.indexed_tensors or
            inspection.indexed_storage_bytes != inspection.observed_storage_bytes or
            inspection.observed_storage_bytes != sum(t.storage_bytes for t in records.values())):
        raise MirageError("DeepSeek-V4 tensor inventory totals differ")
    sources: list[DeepseekV4SourceTensor] = []

    def take(name: str, role: str, shape: tuple[int, ...], dtype: str,
             category: str, layer: int | None = None,
             expert_id: int | None = None) -> None:
        try:
            tensor = records.pop(name)
        except KeyError as exc:
            raise MirageError(f"DeepSeek-V4 source tensor is missing: {name}") from exc
        if (tensor.shape != shape or tensor.dtype != dtype or
                tensor.storage_bytes != math.prod(shape) * _WIDTH[dtype] or
                tensor.category != category or
                (category != "routed_expert" and tensor.expert is not None)):
            raise MirageError(f"DeepSeek-V4 source tensor differs: {name}")
        sources.append(DeepseekV4SourceTensor(role, layer, expert_id, tensor))

    def fp8(base: str, role: str, rows: int, columns: int,
            category: str = "other", layer: int | None = None) -> None:
        take(base + ".weight", role + ".weight", (rows, columns),
             "F8_E4M3", category, layer)
        take(base + ".scale", role + ".scale",
             ((rows + 127) // 128, (columns + 127) // 128),
             "F8_E8M0", category, layer)

    def attention(prefix: str, layer: int) -> None:
        take(prefix + ".attn_sink", "attention.sink", (heads,), "F32", "other", layer)
        fp8(prefix + ".wq_a", "attention.wq_a", q_rank, hidden, layer=layer)
        take(prefix + ".q_norm.weight", "attention.q_norm", (q_rank,),
             "BF16", "other", layer)
        fp8(prefix + ".wq_b", "attention.wq_b", heads * head_dim, q_rank, layer=layer)
        fp8(prefix + ".wkv", "attention.wkv", head_dim, hidden, layer=layer)
        take(prefix + ".kv_norm.weight", "attention.kv_norm", (head_dim,),
             "BF16", "other", layer)
        fp8(prefix + ".wo_a", "attention.wo_a", groups * o_rank,
             heads * head_dim // groups, layer=layer)
        fp8(prefix + ".wo_b", "attention.wo_b", hidden,
             groups * o_rank, layer=layer)

    def compressor(prefix: str, ratio: int, dimension: int, layer: int,
                   role: str) -> None:
        doubled = 2 if ratio == 4 else 1
        take(prefix + ".ape", role + ".ape", (ratio, doubled * dimension),
             "F32", "other", layer)
        take(prefix + ".norm.weight", role + ".norm", (dimension,),
             "BF16", "other", layer)
        for name in ("wkv", "wgate"):
            take(prefix + f".{name}.weight", role + f".{name}",
                 (doubled * dimension, hidden), "BF16", "other", layer)

    def shared(prefix: str, layer: int) -> None:
        for projection, rows, columns in (("w1", intermediate, hidden),
                                          ("w2", hidden, intermediate),
                                          ("w3", intermediate, hidden)):
            fp8(f"{prefix}.{projection}", f"shared.{projection}", rows,
                 columns, "shared_expert", layer)

    take("embed.weight", "embedding.weight", (vocab, hidden), "BF16", "other")
    take("norm.weight", "final_norm.weight", (hidden,), "BF16", "other")
    take("head.weight", "lm_head.weight", (vocab, hidden), "BF16", "other")
    take("hc_head_fn", "hc_head.fn", (hc_mult, hc_mult * hidden), "F32", "other")
    take("hc_head_base", "hc_head.base", (hc_mult,), "F32", "other")
    take("hc_head_scale", "hc_head.scale", (1,), "F32", "other")
    for layer, ratio in enumerate(ratios):
        prefix = f"layers.{layer}"
        attention(prefix + ".attn", layer)
        if ratio:
            compressor(prefix + ".attn.compressor", ratio, head_dim,
                       layer, "compressor")
        if ratio == 4:
            indexer = prefix + ".attn.indexer"
            compressor(indexer + ".compressor", 4, index_dim,
                       layer, "indexer.compressor")
            fp8(indexer + ".wq_b", "indexer.wq_b", index_heads * index_dim,
                 q_rank, layer=layer)
            take(indexer + ".weights_proj.weight", "indexer.weights_proj",
                 (index_heads, hidden), "BF16", "other", layer)
        for name in ("attn_norm", "ffn_norm"):
            take(f"{prefix}.{name}.weight", name, (hidden,), "BF16", "other", layer)
        mix = (2 + hc_mult) * hc_mult
        for side in ("attn", "ffn"):
            take(f"{prefix}.hc_{side}_fn", f"hc.{side}.fn",
                 (mix, hc_mult * hidden), "F32", "other", layer)
            take(f"{prefix}.hc_{side}_base", f"hc.{side}.base",
                 (mix,), "F32", "other", layer)
            take(f"{prefix}.hc_{side}_scale", f"hc.{side}.scale",
                 (3,), "F32", "other", layer)
        router = prefix + ".ffn.gate"
        take(router + ".weight", "router.weight", (experts, hidden),
             "BF16", "router", layer)
        if layer < hash_layers:
            take(router + ".tid2eid", "router.tid2eid", (vocab, top_k),
                 "I64", "router", layer)
        else:
            take(router + ".bias", "router.bias", (experts,),
                 "F32", "router", layer)
        shared(prefix + ".ffn.shared_experts", layer)

    for item in expert.source_tensors:
        if records.pop(item.tensor.name, None) != item.tensor:
            raise MirageError(f"DeepSeek-V4 Expert tensor changed: {item.tensor.name}")
        sources.append(DeepseekV4SourceTensor(
            "expert." + item.role, item.expert.layer_id,
            item.expert.expert_id, item.tensor))
    excluded = tuple(sorted((tensor for name, tensor in records.items()
                             if name.startswith("mtp.")), key=lambda item: item.name))
    if not excluded:
        raise MirageError("DeepSeek-V4 text profile is missing its draft namespace")
    if len(excluded) != len(records):
        unexpected = min(name for name in records if not name.startswith("mtp."))
        raise MirageError(f"DeepSeek-V4 text profile has an unexpected tensor: {unexpected}")
    stages = {int(name.split(".")[1]) for name in records}
    if stages != set(range(draft_layers)):
        raise MirageError("DeepSeek-V4 draft namespace is incomplete")
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"),
                           allow_nan=False).encode()
    return DeepseekV4TextContract(
        hidden, intermediate, layers, experts, top_k, heads, head_dim, rope_dim,
        q_rank, o_rank, groups, vocab, positions, window, ratios, hash_layers,
        index_heads, index_dim, index_topk, hc_mult, hc_iters,
        float(config["hc_eps"]), float(config["rms_norm_eps"]), expert,
        tuple(sources), excluded, hashlib.sha256(canonical).hexdigest(),
        inspection.layout_sha256,
    )
