"""DeepSeek-V4.1 Flash rank-local text/decode graph at the Model Plan v1 seam.

Decision D1 (docs/plans/deepseek-v41-agent-design.md): SPMD TP2/EP2 with the
official ``world_size=2`` layout.  Each rank gets its own Plan; both Plans have
the same nodes, buffers and view order.  Every tensor the official model
splits (``ColumnParallelLinear``/``RowParallelLinear``/``ParallelEmbedding``/
``ParallelHead``/per-rank ``attn_sink``) appears as ONE local view
``resident.<checkpoint name>.rank{r}``; every replicated tensor keeps its
central view ID.  Rank ``r`` executes routed Experts ``[192r, 192r + 192)`` of
each 384-Expert domain (``owned_expert_start``/``owned_expert_count``).

S5 (docs/plans/deepseek-v41-long-context.md §10): the Indexer's ``wq_b``
(+ scale) and ``weights_proj`` of the 8 index sources are ColumnParallel in the
official model, but both rank Plans hold them whole (+22,302,720 B per rank), so
in prefill either rank computes the all-reduced index score of all 32 index heads
for its own query rows and only the top-k lists cross the link (query split).
Decode is unchanged: it reads its own half, the contiguous slice at rank offset
``r``, and all-reduces scores as before.  The ``full``/``reindex`` attention
kernels carry this ``index32`` operand contract.

Storage pair (S5): every rank view keeps the checkpoint's own dtype.  ``wo_a`` is
the FP8 E4M3 weight with its 32x32 UE8M0 block scales (rank r: weight rows
[4096r, 4096r + 4096), scale rows [128r, 128r + 128)), not convert.py's BF16; the
LM head is its BF16 vocab half, not the official FP32 head.  Both conversions are
exact and replayed by the ``.v2`` kernels, so the official arithmetic is kept.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from collections.abc import Mapping

from ..errors import MirageError
from ..model_package import MODEL_PLAN_KIND_V1, validate_model_plan
from . import deepseek_v41_nvfp4_colsplit as colsplit
from .deepseek_v41 import DeepseekV41Contract, DeepseekV41SourceTensor
from .deepseek_v41_nvfp4 import DeepseekV41Nvfp4ExpertContract

# Tensor-parallel world: DEEPSEEK_V41_TP_WORLD or MIRAGE_V41_TP_WORLD.
# Admitted: 2 (two-host TP2, frozen digests) and 4 (four-Spark TP4,
# docs/plans/deepseek-v41-tp4-dspark.md §3); other values fail closed.
DEEPSEEK_V41_TP_WORLDS = (2, 4)


def configured_deepseek_v41_tp_world(environ=None) -> int:
    """The configured world; the Plan variable wins over the serve variable."""
    environ = os.environ if environ is None else environ
    text = environ.get("DEEPSEEK_V41_TP_WORLD") or environ.get("MIRAGE_V41_TP_WORLD") or "2"
    try:
        value = int(text, 10)
    except ValueError as exc:
        raise MirageError(
            "DEEPSEEK_V41_TP_WORLD/MIRAGE_V41_TP_WORLD must be 2 or 4 "
            f"(unset defaults to 2); got {text!r}"
        ) from exc
    if value not in DEEPSEEK_V41_TP_WORLDS:
        raise MirageError(
            "DEEPSEEK_V41_TP_WORLD/MIRAGE_V41_TP_WORLD must be 2 or 4 "
            f"(unset defaults to 2); got {value}"
        )
    return value


DEEPSEEK_V41_TP_WORLD = configured_deepseek_v41_tp_world()


def _world(tp_world: object = None) -> int:
    """An explicit world (2 or 4), or the configured default."""
    if tp_world is None:
        return DEEPSEEK_V41_TP_WORLD
    if type(tp_world) is not int or tp_world not in DEEPSEEK_V41_TP_WORLDS:
        raise MirageError("DeepSeek tensor-parallel world must be 2 or 4")
    return tp_world
# Admitted serving capacities (design §3.6 / §4.4 U4); every RoPE table is a
# prefix of the proven 1,048,576-row literal.
DEEPSEEK_V41_POSITION_CAPACITIES = (65_536, 131_072, 524_288, 1_048_576)

_DTYPE = {
    "BF16": ("bf16", 2),
    "F32": ("fp32", 4),
    "F8_E4M3": ("fp8_e4m3", 1),
    "F8_E8M0": ("uint8", 1),
}
_EXPERT_KERNEL = "deepseek_v41.fp4_routed_expert.v1"
_EXPERT_QUANTIZATION = "fp4-e2m1-ue8m0-group32-v1"
_NVFP4_EXPERT_KERNEL = "deepseek_v41.nvfp4_routed_expert.v1"
_NVFP4_EXPERT_QUANTIZATION = "nvfp4-e2m1-e4m3-group16-w4a4-v1"
# Bound to Task 2's integrated NVFP4 projection probe (full_expert rows=1).
# The legacy FP4 plan keeps its independent 52,480 B workspace below.
_NVFP4_EXPERT_WORKSPACE_BYTES = 11_149_568
# The full/reindex kernels take the whole Indexer wq_b/weights_proj (S5).
_INDEX_REPLICATED_KINDS = frozenset(("full", "reindex"))
_ATTENTION_KERNEL = {
    kind: (f"deepseek_v41.attention.{kind}.tp2_local_h16x2_index32.v2"
           if kind in _INDEX_REPLICATED_KINDS else
           f"deepseek_v41.attention.{kind}.tp2_local_h16x2.v2")
    for kind in ("window", "full", "reindex", "reuse")
}
_EMBEDDING_KERNEL = "deepseek_v41.embedding.tp2_local.v1"
_ENGRAM_KERNEL = "deepseek_v41.engram_streamed.tp2_local.v1"
_LM_HEAD_KERNEL = "deepseek_v41.lm_head.tp2_local.v2"
_SHARED_KERNEL = "deepseek_v41.fp8_shared_expert.v1"
# TP4 (world 4): today's TP2 ids with tp2 -> tp4 and h16x2 -> h16x1 (16 local
# heads, one CSA2 launch). The shared expert is folded into the routed-expert
# node (module M4): decode computes its rows beside the routed experts and
# shares their two gathers; prefill uses it replicated, so the package keeps
# it whole. Routed experts are colsplit4 in the official MXFP4 format
# (deepseek_v41_nvfp4_colsplit.TP4_EXPERTS).
_TP4_ATTENTION_KERNEL = {
    kind: (f"deepseek_v41.attention.{kind}.tp4_local_h16x1_index32.v2"
           if kind in _INDEX_REPLICATED_KINDS else
           f"deepseek_v41.attention.{kind}.tp4_local_h16x1.v2")
    for kind in ("window", "full", "reindex", "reuse")
}
_TP4_EMBEDDING_KERNEL = "deepseek_v41.embedding.tp4_local.v1"
_TP4_ENGRAM_KERNEL = "deepseek_v41.engram_streamed.tp4_local.v1"
_TP4_LM_HEAD_KERNEL = "deepseek_v41.lm_head.tp4_local.v2"
# The world-4 head: torch's cuBLAS workspace (32 MiB selects the kernel torch's
# F.linear runs on GB10) plus the FP32 widening of one token's input row.
TP4_LM_HEAD_WORKSPACE_BYTES = 32 * 1024**2 + 5120 * 4
_TP4_EXPERT_KERNEL = colsplit.TP4_EXPERTS.kernel_id
_TP4_EXPERT_QUANTIZATION = colsplit.TP4_EXPERTS.quantization_id
# TP4 attention keeps the TP2 8 MiB (fewer local heads need no more). The
# colsplit4 node with the folded shared expert declares module M4's
# mxfp4_colsplit4_workspace_bytes_per_token (mxfp4_colsplit4_plugin.hpp).
_TP4_EXPERT_WORKSPACE_BYTES = 91_392
# DSpark target export (module M6, docs/plans/deepseek-v41-dspark-drafter.md
# §1): main_hidden = cat(mean_hc(h_37), mean_hc(h_38), mean_hc(h_39)), BF16
# [15,360], h_L the hc stream at layer L's attention input (the official
# ``main_hiddens.append(h.mean(dim=2))`` before ``layer(h, ...)``). The hc
# stream is replicated at TP4, so the node is identical on every rank and
# needs no collective. Decode exports one row per step; the prefill driver
# runs the same kernel over its span rows outside the Plan.
_TP4_MAIN_HIDDEN_KERNEL = "deepseek_v41.main_hidden.tp4_local.v1"
_MAIN_HIDDEN_LAYERS = (37, 38, 39)
# Resident sources that never enter a rank Package: routed Experts live in the
# Expert pools, Engram tables are random-access artifacts, bias_vl is vision.
_NON_RESIDENT_ROLES = frozenset(("engram.embed.weight", "engram.embed.scale", "router.bias_vl"))


def deepseek_v41_workspace_bytes(*, tp_world: int | None = None) -> dict[str, int]:
    """Exact per-session C1 workspace of every node kernel (Memory Rule H1/H3).

    These are the selected sm_121 rank-local Plugin's declared, context-length
    independent scratch sizes; the Plugin rejects any other value at node
    validation, and the Runtime allocates them once at activation (H2).
    """
    # 4 MiB BLAS + V3's own buffers + V4's decode-layer helper declared for the
    # largest admitted capacity (mirage_v41_decode_layer_workspace_bytes(2^20)
    # = 3,486,464 B), so the value does not grow with context (H3).
    attention = 8 * 1024**2
    if _world(tp_world) == 4:
        return {
            "deepseek_v41.ngram_hash.v1": 1024,
            _TP4_EMBEDDING_KERNEL: 0,
            _TP4_ENGRAM_KERNEL: 128 * 1024,
            **{kernel: attention for kernel in _TP4_ATTENTION_KERNEL.values()},
            "deepseek_v41.ffn_prepare.v1": 5 * 1024**2,
            "deepseek_v41.router_sqrtsoftplus_top6.v1": 4 * 1024**2 + 4_608,
            _TP4_EXPERT_KERNEL: _TP4_EXPERT_WORKSPACE_BYTES,
            "deepseek_v41.ffn_finish.v1": 0,
            "deepseek_v41.final_norm.v1": 0,
            _TP4_LM_HEAD_KERNEL: TP4_LM_HEAD_WORKSPACE_BYTES,
            "deepseek_v41.greedy_argmax.v1": 0,
            _TP4_MAIN_HIDDEN_KERNEL: 0,
        }
    return {
        "deepseek_v41.ngram_hash.v1": 1024,
        _EMBEDDING_KERNEL: 0,
        _ENGRAM_KERNEL: 128 * 1024,
        **{kernel: attention for kernel in _ATTENTION_KERNEL.values()},
        "deepseek_v41.ffn_prepare.v1": 5 * 1024**2,
        "deepseek_v41.router_sqrtsoftplus_top6.v1": 4 * 1024**2 + 4_608,
        _EXPERT_KERNEL: 52_480,
        "deepseek_v41.fp8_shared_expert.v1": 32_000,
        "deepseek_v41.ffn_finish.v1": 0,
        "deepseek_v41.final_norm.v1": 0,
        _LM_HEAD_KERNEL: 0,  # the BF16 twin needs no conversion buffer or cuBLAS workspace
        "deepseek_v41.greedy_argmax.v1": 0,
    }


def _check_attention_profile(attention_profile: str, *, column_split: bool = False) -> None:
    if attention_profile not in ("september_v1", "flash_1017_v1"):
        raise MirageError("unsupported V4.1 attention profile")
    if attention_profile == "flash_1017_v1" and column_split:
        raise MirageError("1017 native attention requires EP2")


def _check_tp4(attention_profile: str, column_split: bool) -> None:
    # TP4 is defined for the official 1017 checkpoint only; its routed experts
    # are always colsplit4 (no EP4 or colsplit2 variant).
    if attention_profile != "flash_1017_v1" or column_split:
        raise MirageError("DeepSeek TP4 requires the 1017 attention profile (colsplit4 experts)")


def deepseek_v41_rank_graph_variant(tp_rank: int, *, column_split: bool = False,
                                    attention_profile: str = "september_v1",
                                    tp_world: int | None = None) -> str:
    if _world(tp_world) == 4:
        _rank(tp_rank, 4)
        _check_tp4(attention_profile, column_split)
        return f"deepseek-v41-flash-1017-text-decode-tp4-rank{tp_rank}"
    _rank(tp_rank, 2)
    _check_attention_profile(attention_profile, column_split=column_split)
    if attention_profile == "flash_1017_v1":
        return f"deepseek-v41-flash-1017-text-decode-tp2-rank{tp_rank}"
    if column_split:
        return f"deepseek-v41-flash-text-decode-colsplit2-tp2-rank{tp_rank}"
    return f"deepseek-v41-flash-text-decode-tp2-rank{tp_rank}"


def _tp4_provider_contract(rank: int) -> dict[str, object]:
    """The TP4 provider contract (docs/plans/deepseek-v41-tp4-dspark.md §1, §3).

    Official ``world_size=4`` shards plus the declared substitutions: S5
    ``index32`` (whole Indexer projections; decode uses heads [8 r, +8)), the
    exact shared-expert column split, colsplit4 routed experts (four group sums
    over experts [96 g, +96), folded locally in rank order) and R4, the
    rank-ordered fold ``((x0 + x1) + x2) + x3`` of every reduction.
    """
    begin, count = colsplit.TP4_EXPERTS.rows("w1", rank)
    return {
        "execution_topology": "spmd-tp4-colsplit4-v1", "tp_world_size": 4, "tp_rank": rank,
        "local_heads": 16, "csa2_head_chunk": 16, "csa2_launches_per_rank": 1,
        "local_index_heads": 8, "index_decode_heads": [8 * rank, 8], "local_o_groups": 2,
        "vocab_shard": [32320 * rank, 32320], "expert_owner_range": [0, colsplit.EXPERTS],
        "expert_column_split": {"transform": "tp4-colsplit4-v1", "rank": rank,
                                "w1_w3_rows": [begin, count],
                                "w2_rows": list(colsplit.TP4_EXPERTS.rows("w2", rank)),
                                "group_experts": colsplit.TP4_EXPERTS.group_experts, "groups": 4},
        "shared_expert": {"storage": "replicated", "prefill": "replicated",
                          "decode": "column-split-in-routed-node",
                          "decode_w1_w3_rows": [colsplit.shared_up_rows(4) * rank,
                                                colsplit.shared_up_rows(4)],
                          "decode_w2_rows": [colsplit.shared_down_rows(4) * rank,
                                             colsplit.shared_down_rows(4)]},
        "reduction": "r4-rank-ordered-fold-v1",
        "collectives": {
            # Engram: rank 0 reads the rows, ranks 1-3 contribute +0, BF16 R4
            # all-reduce (value + 0 normalizes -0 to +0, as at TP2).
            "embedding": "bf16-r4-all-reduce", "engram_rows": "bf16-r4-all-reduce",
            "index_score": "bf16-r4-all-reduce", "wo_b": "fp32-r4-all-reduce",
            "routed_experts": "fp32-all-gather-columns",
            "routed_activation": "bf16-all-gather-columns",
            "shared_expert": "fused-into-routed-gathers", "lm_head": "fp32-all-gather"},
        "engram_row_store": ("verified-random-access-artifact-v1" if rank == 0
                             else "peer-contributes-zero-v1"),
        "attention_profile": "flash_1017_v1",
    }


def deepseek_v41_provider_contract(tp_rank: int, *, column_split: bool = False,
                                   attention_profile: str = "september_v1",
                                   tp_world: int | None = None) -> dict[str, object]:
    """The official TP2 provider contract hashed into a rank Plan's graph_sha256.

    These are the values compile_deepseek_v41_rank_plan derives for the one
    admitted contract (_check_official_contract). ``column_split`` selects the
    colsplit2 routed-Expert topology: every rank holds the column half of all
    384 Experts (W1/W3 rows [1152 r, +1152), W2 rows [2560 r, +2560)) and the
    routed output halves are all-gathered instead of all-reduced. World 4
    returns the TP4 contract (1017 only).
    """
    if _world(tp_world) == 4:
        rank = _rank(tp_rank, 4)
        _check_tp4(attention_profile, column_split)
        return _tp4_provider_contract(rank)
    rank = _rank(tp_rank, 2)
    _check_attention_profile(attention_profile, column_split=column_split)
    contract: dict[str, object] = {
        "execution_topology": "spmd-tp2-ep2-v1", "tp_world_size": 2,
        "tp_rank": rank, "local_heads": 32, "csa2_head_chunk": 16,
        "csa2_launches_per_rank": 2, "local_index_heads": 16, "local_o_groups": 4,
        "vocab_shard": [rank * 64640, 64640], "expert_owner_range": [rank * 192, 192],
        "collectives": {
            "embedding": "bf16-all-reduce", "engram_rows": "bf16-all-reduce",
            "index_score": "bf16-all-reduce", "wo_b": "fp32-all-reduce",
            "routed_experts": "fp32-all-reduce", "lm_head": "fp32-all-gather"},
        "engram_row_store": ("verified-random-access-artifact-v1" if rank == 0
                             else "peer-contributes-zero-v1"),
    }
    if attention_profile == "flash_1017_v1":
        contract["attention_profile"] = attention_profile
    if column_split:
        collectives = dict(contract["collectives"],
                           routed_experts="fp32-all-gather-columns",
                           routed_activation="bf16-all-gather-columns")
        contract.update(
            execution_topology="spmd-tp2-colsplit2-v1",
            expert_owner_range=[0, colsplit.EXPERTS],
            expert_column_half={"transform": "tp2-colsplit2-v1", "rank": rank,
                                "w1_w3_rows": [colsplit.UP_ROWS * rank, colsplit.UP_ROWS],
                                "w2_rows": [colsplit.DOWN_ROWS * rank, colsplit.DOWN_ROWS],
                                "split_expert": colsplit.SPLIT_EXPERT},
            collectives=collectives)
    return contract


def deepseek_v41_graph_sha256(plan: Mapping[str, object], *, config_canonical_sha256: str,
                              provider_contract: Mapping[str, object]) -> str:
    """graph_sha256 exactly as compile_deepseek_v41_rank_plan computes it."""
    graph = {"config_canonical_sha256": config_canonical_sha256,
             "provider_contract": provider_contract,
             **{name: plan[name] for name in ("buffers", "resident_operands", "nodes", "routed_domains")}}
    return hashlib.sha256(json.dumps(
        graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def deepseek_v41_buffer_liveness(
    buffers: list[dict[str, object]], nodes: list[dict[str, object]],
    output_ids: list[str],
) -> list[dict[str, object]]:
    """Return descriptors with exact execution-ordinal lifetimes, without mutation.

    Callers supply a closed graph and its actual public outputs. The generic
    Model Plan validator remains the independent authority for that closure.
    """
    producers: dict[str, int] = {}
    uses = {item["buffer_id"]: [] for item in buffers}
    for ordinal, item in enumerate(nodes):
        for output in item["outputs"]:
            producers[output] = ordinal
        for value in item["inputs"] + item["mutable_state"]:
            uses[value].append(ordinal)
    for output in output_ids:
        uses[output].append(len(nodes))
    result = []
    for item in buffers:
        identifier = item["buffer_id"]
        start = 0 if item["storage"] in {"input", "session-state"} else producers[identifier]
        result.append(dict(item, live_from=start, live_through=max(uses[identifier] + [start])))
    return result


def deepseek_v41_colsplit_rank_plan(plan: Mapping[str, object], *, tp_rank: int,
                                    config_canonical_sha256: str) -> dict[str, object]:
    """The colsplit2 rank Plan of an audited EP2 NVFP4 rank Plan.

    Buffers, resident operands, nodes and their order are unchanged. Every
    routed-expert node selects the colsplit2 kernel, every routed domain owns
    its whole Expert range on this rank, the graph variant names the column
    split and graph_sha256 is recomputed over the colsplit2 provider contract.
    The input must be the EP2 graph its own digest claims (EP2 provider
    contract, complementary half ownership, the native NVFP4 kernel).
    """
    rank = _rank(tp_rank)
    validate_model_plan(plan)
    identity = plan.get("identity")
    if (not isinstance(identity, Mapping) or
            identity.get("graph_variant") != deepseek_v41_rank_graph_variant(rank, tp_world=2) or
            identity.get("graph_sha256") != deepseek_v41_graph_sha256(
                plan, config_canonical_sha256=config_canonical_sha256,
                provider_contract=deepseek_v41_provider_contract(rank, tp_world=2))):
        raise MirageError("colsplit2 Plan requires the audited EP2 rank Plan of this rank")
    routed = [node for node in plan["nodes"] if node.get("node_kind") == "routed-expert"]
    domains = plan["routed_domains"]
    if (not routed or len(routed) != len(domains) or
            any(node.get("kernel_id") != _NVFP4_EXPERT_KERNEL for node in routed)):
        raise MirageError("colsplit2 Plan requires native NVFP4 routed-expert nodes")
    for domain in domains:
        owned = domain.get("owned_expert_count")
        if (domain.get("expert_kernel_id") != _NVFP4_EXPERT_KERNEL or
                domain.get("quantization_id") != _NVFP4_EXPERT_QUANTIZATION or
                domain.get("expert_id_start") != 0 or type(owned) is not int or
                owned * 2 != domain.get("expert_count") or
                domain.get("owned_expert_start") != rank * owned):
            raise MirageError("colsplit2 Plan requires complementary EP2 ownership")
    result = copy.deepcopy(dict(plan))
    for node in result["nodes"]:
        if node["node_kind"] == "routed-expert":
            node["kernel_id"] = colsplit.KERNEL_ID
    for domain in result["routed_domains"]:
        domain.update(owned_expert_start=domain["expert_id_start"],
                      owned_expert_count=domain["expert_count"],
                      expert_kernel_id=colsplit.KERNEL_ID)
    result["identity"] = dict(identity, graph_variant=deepseek_v41_rank_graph_variant(
        rank, column_split=True, tp_world=2))
    result["identity"]["graph_sha256"] = deepseek_v41_graph_sha256(
        result, config_canonical_sha256=config_canonical_sha256,
        provider_contract=deepseek_v41_provider_contract(rank, column_split=True, tp_world=2))
    validate_model_plan(result)
    return result


def _rank(tp_rank: object, world: int = 2) -> int:
    if type(tp_rank) is not int or not 0 <= tp_rank < world:
        raise MirageError("DeepSeek rank Plan requires tp_rank 0 or 1" if world == 2 else
                          f"DeepSeek TP{world} rank Plan requires tp_rank in [0, {world})")
    return tp_rank


def _check_official_contract(contract: DeepseekV41Contract) -> None:
    expected = (
        contract.hidden_size == 5120 and contract.intermediate_size == 2304 and
        contract.num_hidden_layers == 40 and contract.num_attention_heads == 64 and
        contract.head_dim == 512 and contract.rope_head_dim == 64 and
        contract.q_lora_rank == 1280 and contract.o_lora_rank == 1024 and
        contract.o_groups == 8 and contract.vocab_size == 129280 and
        contract.rms_norm_eps == 1e-20 and contract.routed_scaling_factor == 1.5 and
        contract.sliding_window == 128 and
        contract.compress_ratios[:40] == (0, 0) + (2,) * 18 + (1,) * 20 and
        contract.kv_source_layers == (2, 8, 14, 20) and
        contract.index_source_layers == (2, 8, 14, 20, 24, 28, 32, 36) and
        (contract.index_n_heads, contract.index_head_dim, contract.index_topk) == (32, 128, 512) and
        (contract.candidate_source_layer, contract.candidate_topk_blocks,
         contract.candidate_block_size) == (20, 2048, 8) and
        (contract.hc_mult, contract.hc_sinkhorn_iters, contract.hc_eps) == (4, 20, 1e-6) and
        contract.engram_layer_ids == (1, 14) and
        contract.engram_max_ngram_size == 4 and
        (contract.engram_n_heads, contract.engram_head_dim) == (8, 256) and
        (contract.expert.num_experts, contract.expert.top_k,
         contract.expert.swiglu_limit) == (384, 6, 10.0)
    )
    if not expected:
        raise MirageError("DeepSeek dimensions/semantics have no selected native Plugin instance")


def compile_deepseek_v41_rank_plan(
    contract: DeepseekV41Contract,
    *,
    tp_rank: int,
    model_id: str,
    revision: str,
    tokenizer_sha256: str,
    max_positions: int,
    workspace_bytes: Mapping[str, int] | None = None,
    target_sm: str = "sm_121",
    attention_profile: str = "september_v1",
    tp_world: int | None = None,
) -> dict[str, object]:
    """Compile rank ``tp_rank``'s complete 40-layer C1 text graph.

    ``tp_world`` 2 is the frozen TP2/EP2 graph. ``tp_world`` 4 (1017 only) is
    the TP4 graph: official ``world_size=4`` shards, S5 ``index32`` Indexer
    projections, the shared expert column split four ways and colsplit4 routed
    experts (every rank owns its rows of all 384 experts).
    """
    if not isinstance(contract, DeepseekV41Contract):
        raise MirageError("DeepSeek Plan requires its validated source-family contract")
    world = _world(tp_world)
    rank = _rank(tp_rank, world)
    if world == 4:
        _check_tp4(attention_profile, False)
    _check_attention_profile(attention_profile)
    if target_sm != "sm_121":
        raise MirageError("DeepSeek rank Plan requires sm_121")
    if (type(max_positions) is not int or
            max_positions not in DEEPSEEK_V41_POSITION_CAPACITIES or
            max_positions > contract.max_position_embeddings):
        raise MirageError("DeepSeek Plan position capacity must be 65,536, 131,072, 524,288 or 1,048,576")
    if workspace_bytes is None:
        workspace_bytes = deepseek_v41_workspace_bytes(tp_world=world)
    if type(workspace_bytes) is not dict:
        raise MirageError("DeepSeek Plan requires an explicit workspace map")
    for kernel, size in workspace_bytes.items():
        if (type(kernel) is not str or not kernel or type(size) is not int or size < 0 or
                size > (1 << 63) - 1):
            raise MirageError("DeepSeek Plan workspace facts are malformed")
    _check_official_contract(contract)
    native_nvfp4 = isinstance(contract.expert, DeepseekV41Nvfp4ExpertContract)
    if attention_profile == "flash_1017_v1" and native_nvfp4:
        raise MirageError("1017 native attention requires native FP4")
    expert_kernel = _NVFP4_EXPERT_KERNEL if native_nvfp4 else _EXPERT_KERNEL
    expert_quantization = _NVFP4_EXPERT_QUANTIZATION if native_nvfp4 else _EXPERT_QUANTIZATION
    if native_nvfp4:
        workspace_bytes = dict(workspace_bytes)
        workspace_bytes.pop(_EXPERT_KERNEL, None)
        if (_NVFP4_EXPERT_KERNEL in workspace_bytes and
                workspace_bytes[_NVFP4_EXPERT_KERNEL] != _NVFP4_EXPERT_WORKSPACE_BYTES):
            raise MirageError("DeepSeek native NVFP4 workspace differs from the Task 2 probe")
        workspace_bytes.setdefault(expert_kernel, _NVFP4_EXPERT_WORKSPACE_BYTES)
    kernels = {"attention": _ATTENTION_KERNEL, "embedding": _EMBEDDING_KERNEL,
               "engram": _ENGRAM_KERNEL, "lm_head": _LM_HEAD_KERNEL, "shared": _SHARED_KERNEL}
    if world == 4:
        if native_nvfp4:
            raise MirageError("DeepSeek TP4 colsplit4 requires the 1017 MXFP4 experts")
        expert_kernel, expert_quantization = _TP4_EXPERT_KERNEL, _TP4_EXPERT_QUANTIZATION
        kernels = {"attention": _TP4_ATTENTION_KERNEL, "embedding": _TP4_EMBEDDING_KERNEL,
                   "engram": _TP4_ENGRAM_KERNEL, "lm_head": _TP4_LM_HEAD_KERNEL, "shared": None}
    token_capacity = 1
    experts = contract.expert.num_experts
    # TP2: EP2 halves; TP4: colsplit4 (every rank owns its rows of all experts).
    owned_start, owned = (rank * (experts // 2), experts // 2) if world == 2 else (0, experts)
    vocab_part = contract.vocab_size // world

    buffers: list[dict[str, object]] = []
    views: list[dict[str, object]] = []
    nodes: list[dict[str, object]] = []
    domains: list[dict[str, object]] = []
    used_kernels: set[str] = set()

    def descriptor(identifier: str, dtype: str, shape: tuple[int, ...] | list[int], *,
                   operand: bool = False) -> dict[str, object]:
        shape = list(shape)
        element_bytes = {"uint8": 1, "fp8_e4m3": 1, "bf16": 2,
                         "fp32": 4, "int32": 4, "int64": 8}[dtype]
        strides = [math.prod(shape[index + 1:]) for index in range(len(shape))]
        return {"view_id" if operand else "buffer_id": identifier, "dtype": dtype,
                "element_bytes": element_bytes, "shape": shape,
                "element_strides": strides, "bytes": math.prod(shape) * element_bytes}

    def buffer(identifier: str, dtype: str, shape: tuple[int, ...] | list[int], *,
               storage: str = "scratch") -> str:
        value = descriptor(identifier, dtype, shape)
        value.update(storage=storage, alignment=256, live_from=0, live_through=0,
                     initialization={"input": "caller", "scratch": "undefined",
                                     "session-state": "zero", "output": "undefined"}[storage])
        buffers.append(value)
        return identifier

    def view(identifier: str, dtype: str, shape: tuple[int, ...] | list[int]) -> str:
        views.append(descriptor(identifier, dtype, shape, operand=True))
        return identifier

    def node(identifier: str, kernel: str, inputs: tuple[str, ...] | list[str],
             outputs: tuple[str, ...] | list[str], *, operands: tuple[str, ...] | list[str] = (),
             state: tuple[str, ...] | list[str] = (), kind: str = "resident") -> str:
        used_kernels.add(kernel)
        nodes.append({"node_id": identifier, "node_kind": kind,
                      "operation_id": identifier, "kernel_id": kernel,
                      "kernel_plugin_abi": 1,
                      "dependencies": [nodes[-1]["node_id"]] if nodes else [],
                      "inputs": list(inputs), "outputs": list(outputs),
                      "mutable_state": list(state), "resident_views": list(operands),
                      "workspace_bytes": workspace_bytes.get(kernel, -1),
                      "workspace_alignment": 256})
        return identifier

    selected: dict[tuple[int | None, str], DeepseekV41SourceTensor] = {}
    for source in contract.source_tensors:
        if (source.scope != "text" or source.role.startswith("expert.") or
                source.role in _NON_RESIDENT_ROLES):
            continue
        key = (source.layer_id, source.role)
        if key in selected:
            raise MirageError(f"DeepSeek repeats a Resident role: {key}")
        selected[key] = source

    def take(layer: int | None, role: str) -> DeepseekV41SourceTensor:
        try:
            return selected.pop((layer, role))
        except KeyError as exc:
            raise MirageError(f"DeepSeek Resident source is missing: layer={layer}, role={role}") from exc

    def source_dtype(source: DeepseekV41SourceTensor) -> str:
        try:
            dtype, width = _DTYPE[source.tensor.dtype]
        except KeyError as exc:
            raise MirageError(
                f"DeepSeek resident dtype is unsupported: {source.tensor.dtype}") from exc
        if source.tensor.storage_bytes != math.prod(source.tensor.shape) * width:
            raise MirageError(f"DeepSeek resident tensor bytes differ: {source.tensor.name}")
        return dtype

    def identity(layer: int | None, role: str) -> str:
        source = take(layer, role)
        return view("resident." + source.tensor.name, source_dtype(source), source.tensor.shape)

    def local(layer: int | None, role: str, axis: int) -> str:
        """This rank's half along ``axis`` (official Column/Row/vocab split), checkpoint dtype."""
        source = take(layer, role)
        shape = list(source.tensor.shape)
        if not 0 <= axis < len(shape) or shape[axis] % world:
            raise MirageError(f"DeepSeek TP{world} source shape differs: {source.tensor.name}")
        shape[axis] //= world
        return view(f"resident.{source.tensor.name}.rank{rank}", source_dtype(source), shape)

    def local_fp32(layer: int | None, role: str, axis: int) -> str:
        """This rank's part along ``axis``, BF16 rows widened to FP32 (exact)."""
        source = take(layer, role)
        shape = list(source.tensor.shape)
        if source_dtype(source) != "bf16" or not 0 <= axis < len(shape) or shape[axis] % world:
            raise MirageError(f"DeepSeek TP{world} FP32 source differs: {source.tensor.name}")
        shape[axis] //= world
        return view(f"resident.{source.tensor.name}.rank{rank}", "fp32", shape)

    def local_pair(layer: int, weight_role: str, scale_role: str, axis: int) -> list[str]:
        return [local(layer, weight_role, axis), local(layer, scale_role, axis)]

    def wo_a(layer: int) -> list[str]:
        weight = selected.get((layer, "attention.wo_a.weight"))
        scale = selected.get((layer, "attention.wo_a.scale"))
        if (weight is None or scale is None or source_dtype(weight) != "fp8_e4m3" or
                source_dtype(scale) != "uint8" or weight.tensor.shape != (8192, 4096) or
                scale.tensor.shape != (256, 128)):
            raise MirageError(f"DeepSeek wo_a storage source differs: layer={layer}")
        # ColumnParallelLinear keeps output rows [4096r, 4096r + 4096) = this
        # rank's four o-groups; the 32x32 block scales split with them.
        return local_pair(layer, "attention.wo_a.weight", "attention.wo_a.scale", 0)

    def promote_fp32(layer: int | None, role: str) -> str:
        source = take(layer, role)
        if source_dtype(source) != "bf16":
            raise MirageError(f"DeepSeek FP32 promotion source differs: {source.tensor.name}")
        return view("resident." + source.tensor.name, "fp32", source.tensor.shape)

    def index_query(layer: int) -> list[str]:
        # S5: both halves on every rank (official row order, index heads 0..31).
        return [identity(layer, "indexer.wq_b.weight"), identity(layer, "indexer.wq_b.scale"),
                identity(layer, "indexer.weights_proj")]

    def attention_operands(layer: int, kind: str) -> list[str]:
        result = [
            identity(layer, "hc.attn.fn"), identity(layer, "hc.attn.scale"),
            identity(layer, "hc.attn.base"), identity(layer, "attn_norm"),
            identity(layer, "attention.wq_a.weight"),
            identity(layer, "attention.wq_a.scale"), identity(layer, "attention.q_norm"),
            *local_pair(layer, "attention.wq_b.weight", "attention.wq_b.scale", 0),
            identity(layer, "attention.wkv.weight"),
            identity(layer, "attention.wkv.scale"), identity(layer, "attention.kv_norm"),
            local(layer, "attention.sink", 0), *wo_a(layer),
            *local_pair(layer, "attention.wo_b.weight", "attention.wo_b.scale", 1),
        ]
        if kind == "full":
            result += [
                identity(layer, "compressor.norm"),
                (promote_fp32(layer, "compressor.wkv")
                 if contract.compress_ratios[layer] > 1
                 else identity(layer, "compressor.wkv")),
            ]
            if contract.compress_ratios[layer] > 1:
                result.append(promote_fp32(layer, "compressor.wgate"))
            result += [*index_query(layer), identity(layer, "indexer.wk"),
                       identity(layer, "indexer.k_norm")]
        elif kind == "reindex":
            result += index_query(layer)
        if kind != "window":
            result.append(generated["rope_compressed"])
        expected_count = ({"window": 17, "reuse": 18, "reindex": 21}[kind]
                          if kind != "full" else
                          25 + int(contract.compress_ratios[layer] > 1))
        if len(result) != expected_count:
            raise MirageError(f"DeepSeek {kind} attention operand closure differs")
        return result

    generated = {
        "token_map": view("resident.engram.token_map", "int32", (contract.vocab_size,)),
        "primes": view("resident.engram.primes", "int64", (2, 3, 8)),
        "offsets": view("resident.engram.offsets", "int64", (2, 24)),
        "multipliers": view("resident.engram.multipliers", "int64", (2, 4)),
        "rope_compressed": view("resident.rope.compressed", "fp32", (max_positions, 32, 2)),
    }

    token = buffer("input.token_id", "int64", (token_capacity,), storage="input")
    hash_cache = buffer("state.engram.token_cache", "int64", (max_positions,), storage="session-state")
    hash_buffers = [buffer(f"activation.engram.hashes.{layer}", "int64", (token_capacity, 24))
                    for layer in contract.engram_layer_ids]
    node("engram.hash", "deepseek_v41.ngram_hash.v1", [token], hash_buffers,
         state=[hash_cache], operands=[generated[k] for k in
                                      ("token_map", "primes", "offsets", "multipliers")])

    hidden = buffer("activation.embedding", "bf16", (token_capacity, 4, 5120))
    pre_mix = buffer("activation.pre_mix.initial", "fp32", (token_capacity, 4))
    node("embedding", kernels["embedding"], [token], [hidden, pre_mix],
         operands=[local(None, "embedding.weight", 0)])

    window_states = {
        layer: buffer(f"state.layer.{layer}.window_kv", "bf16", (128, 512),
                      storage="session-state") for layer in range(40)
    }
    compressed_states: dict[int, str] = {}
    index_states: dict[int, str] = {}
    partial_states: dict[int, tuple[str, str]] = {}
    for layer in contract.kv_source_layers:
        ratio = contract.compress_ratios[layer]
        compressed_states[layer] = buffer(
            f"state.layer.{layer}.compressed_kv", "bf16", (max_positions // ratio, 512),
            storage="session-state")
        index_states[layer] = buffer(
            f"state.layer.{layer}.index_k", "bf16", (max_positions // ratio, 128),
            storage="session-state")
        if ratio > 1:
            partial_states[layer] = (
                buffer(f"state.layer.{layer}.compressor_kv_tail", "fp32", (ratio, 512),
                       storage="session-state"),
                buffer(f"state.layer.{layer}.compressor_score_tail", "fp32", (ratio, 512),
                       storage="session-state"),
            )
    topk_states = {
        layer: buffer(f"state.layer.{layer}.index_topk", "int32", (token_capacity, 512),
                      storage="session-state") for layer in contract.index_source_layers
    }
    # Layer 20's candidate set for the current step: the top candidate_topk_blocks
    # block ids plus their count (V4's decode-layer helper); O(1) in context.
    candidates = buffer("state.layer.20.candidates", "int32",
                        (token_capacity, contract.candidate_topk_blocks + 1),
                        storage="session-state")

    def latest(sources: tuple[int, ...], layer: int) -> int:
        return max(source for source in sources if source <= layer)

    # TP4: the hc stream at the attention input of each DSpark target layer
    # (after that layer's Engram, as in the official loop; none of 37..39 is an
    # Engram layer). Every layer writes its own output buffer, so these three
    # are distinct buffers that simply stay live until the export node.
    main_hidden_inputs: list[str] = []
    for layer in range(40):
        prefix = f"layer.{layer}"
        if layer in contract.engram_layer_ids:
            engram_hidden = buffer(f"activation.{prefix}.engram", "bf16",
                                   (token_capacity, 4, 5120))
            hash_input = hash_buffers[contract.engram_layer_ids.index(layer)]
            # Rank 0 reads both tables' rows; rank 1 contributes +0 to the BF16
            # all-reduce, which reproduces the official value + 0 exactly.
            node(f"{prefix}.engram", kernels["engram"],
                 [hidden, hash_input], [engram_hidden], operands=[
                     identity(layer, role) for role in (
                         "engram.wkv.weight", "engram.wkv.scale",
                         "engram.q_weight", "engram.k_weight")
                 ])
            hidden = engram_hidden
        if world == 4 and layer in _MAIN_HIDDEN_LAYERS:
            main_hidden_inputs.append(hidden)

        if contract.compress_ratios[layer] == 0:
            attention_kind = "window"
        elif layer in contract.kv_source_layers:
            attention_kind = "full"
        elif layer in contract.index_source_layers:
            attention_kind = "reindex"
        else:
            attention_kind = "reuse"
        state = [window_states[layer]]
        if contract.compress_ratios[layer]:
            kv_source = latest(contract.kv_source_layers, layer)
            index_source = latest(contract.index_source_layers, layer)
            state.append(compressed_states[kv_source])
            if layer in contract.kv_source_layers:
                state += [index_states[layer], *partial_states.get(layer, ()),
                          topk_states[layer]]
            else:
                state.append(topk_states[index_source])
                if layer in contract.index_source_layers:
                    state.append(index_states[kv_source])
            if layer == contract.candidate_source_layer or (
                    layer > contract.candidate_source_layer and
                    layer in contract.index_source_layers):
                state.append(candidates)
        attention_hidden = buffer(f"activation.{prefix}.attention", "bf16",
                                  (token_capacity, 4, 5120))
        attention_pre = buffer(f"activation.{prefix}.attention_pre", "fp32",
                               (token_capacity, 4))
        attention_views = attention_operands(layer, attention_kind)
        node(f"{prefix}.attention", kernels["attention"][attention_kind], [hidden, pre_mix],
             [attention_hidden, attention_pre], state=state, operands=attention_views)

        ffn_input = buffer(f"activation.{prefix}.ffn_input", "bf16", (token_capacity, 5120))
        next_pre = buffer(f"activation.{prefix}.ffn_pre", "fp32", (token_capacity, 4))
        ffn_post = buffer(f"activation.{prefix}.ffn_post", "fp32", (token_capacity, 4))
        ffn_comb = buffer(f"activation.{prefix}.ffn_comb", "fp32", (token_capacity, 4, 4))
        node(f"{prefix}.ffn_prepare", "deepseek_v41.ffn_prepare.v1",
             [attention_hidden, attention_pre], [ffn_input, next_pre, ffn_post, ffn_comb],
             operands=[identity(layer, role) for role in
                       ("hc.ffn.fn", "hc.ffn.scale", "hc.ffn.base", "ffn_norm")])
        route_ids = buffer(f"activation.{prefix}.route_ids", "int32", (token_capacity, 6))
        route_weights = buffer(f"activation.{prefix}.route_weights", "fp32", (token_capacity, 6))
        router = node(f"{prefix}.router", "deepseek_v41.router_sqrtsoftplus_top6.v1",
                      [ffn_input], [route_ids, route_weights], kind="router",
                      operands=[identity(layer, "router.weight"),
                                identity(layer, "router.bias")])
        # Owned Experts accumulate an FP32 partial in ascending ID; the FP32
        # all-reduce of both partials precedes the BF16 shared add and cast.
        routed = buffer(f"activation.{prefix}.routed", "fp32", (token_capacity, 5120))
        shared_roles = ("shared.w1.weight", "shared.w1.scale", "shared.w2.weight",
                        "shared.w2.scale", "shared.w3.weight", "shared.w3.scale")
        if world == 2:
            expert = node(f"{prefix}.experts", expert_kernel,
                          [ffn_input, route_ids, route_weights], [routed], kind="routed-expert")
            shared = buffer(f"activation.{prefix}.shared", "bf16", (token_capacity, 5120))
            node(f"{prefix}.shared", kernels["shared"], [ffn_input], [shared],
                 operands=[identity(layer, role) for role in shared_roles])
            # Routed and shared Experts consume the same prepared activation and
            # join only in ffn_finish, so preserve that fork in the Plan.
            nodes[-1]["dependencies"] = [f"{prefix}.ffn_prepare"]
            finish_dependencies = [expert, f"{prefix}.shared"]
        else:
            # TP4: the whole shared expert (prefill replicates it) is an operand
            # of the routed node, which writes both outputs; decode computes
            # this rank's shared rows and fuses them into the routed gathers.
            shared = buffer(f"activation.{prefix}.shared", "bf16", (token_capacity, 5120))
            expert = node(f"{prefix}.experts", expert_kernel,
                          [ffn_input, route_ids, route_weights], [routed, shared],
                          operands=[identity(layer, role) for role in shared_roles],
                          kind="routed-expert")
            finish_dependencies = [expert]
        next_hidden = buffer(f"activation.{prefix}.output", "bf16", (token_capacity, 4, 5120))
        node(f"{prefix}.ffn_finish", "deepseek_v41.ffn_finish.v1",
             [attention_hidden, routed, shared, ffn_post, ffn_comb], [next_hidden])
        nodes[-1]["dependencies"] = finish_dependencies
        domains.append({"domain_id": f"{prefix}.routed", "layer_id": layer,
                        "router_node_id": router, "expert_node_id": expert,
                        "route_ids_buffer": route_ids, "route_weights_buffer": route_weights,
                        "expert_id_start": 0, "expert_count": experts,
                        "owned_expert_start": owned_start, "owned_expert_count": owned,
                        "top_k": contract.expert.top_k,
                        "expert_kernel_id": expert_kernel,
                        "expert_kernel_plugin_abi": 1,
                        "quantization_id": expert_quantization})
        hidden, pre_mix = next_hidden, next_pre

    final = buffer("output.final_hidden", "bf16", (token_capacity, 5120), storage="output")
    node("final_norm", "deepseek_v41.final_norm.v1", [hidden, pre_mix], [final],
         operands=[identity(None, "final_norm.weight")])
    # Local vocab half in the checkpoint's BF16; the Plugin computes the official
    # FP32 logits (exact promotion), writes them at column 64640r and all-gathers
    # the other half in place.
    logits = buffer("output.logits", "fp32", (token_capacity, contract.vocab_size), storage="output")
    # World 4: the official ParallelHead's FP32 quarter, so the head is the
    # official cuBLAS call itself (no gemvx twin reproduces cuBLAS's 32,320-row
    # order; see the TP4 plan). World 2 keeps the BF16 storage twin.
    node("lm_head", kernels["lm_head"], [final], [logits],
         operands=[(local_fp32 if world == 4 else local)(None, "lm_head.weight", 0)])
    greedy = buffer("output.greedy_token", "int64", (token_capacity,), storage="output")
    node("greedy", "deepseek_v41.greedy_argmax.v1", [logits], [greedy])
    outputs = [final, logits, greedy]
    if world == 4:
        # M6: the per-token DSpark target row, appended after the head so the
        # existing node ordinals and output ordinals 0..2 are unchanged
        # (main_hidden is output 3). It depends on the last target layer's
        # input only; the serve reads it after the step, before the next one.
        if len(main_hidden_inputs) != len(_MAIN_HIDDEN_LAYERS):
            raise MirageError("DeepSeek TP4 main_hidden source closure differs")
        main_hidden = buffer("output.main_hidden", "bf16",
                             (token_capacity, len(_MAIN_HIDDEN_LAYERS) * 5120), storage="output")
        node("main_hidden", _TP4_MAIN_HIDDEN_KERNEL, main_hidden_inputs, [main_hidden])
        nodes[-1]["dependencies"] = [f"layer.{_MAIN_HIDDEN_LAYERS[-1] - 1}.ffn_finish"]
        outputs.append(main_hidden)

    if selected:
        raise MirageError(f"DeepSeek text Plan left a resident tensor unbound: {min(selected)}")
    missing = used_kernels - workspace_bytes.keys()
    extra = workspace_bytes.keys() - used_kernels
    if missing or extra:
        raise MirageError(f"DeepSeek workspace map differs; missing={sorted(missing)}, extra={sorted(extra)}")

    buffers = deepseek_v41_buffer_liveness(buffers, nodes, outputs)

    graph = {
        "config_canonical_sha256": contract.config_canonical_sha256,
        "provider_contract": {
            "execution_topology": "spmd-tp2-ep2-v1",
            "tp_world_size": world, "tp_rank": rank,
            "local_heads": contract.num_attention_heads // world,
            "csa2_head_chunk": 16, "csa2_launches_per_rank": 2,
            "local_index_heads": contract.index_n_heads // world,
            "local_o_groups": contract.o_groups // world,
            "vocab_shard": [rank * vocab_part, vocab_part],
            "expert_owner_range": [owned_start, owned],
            "collectives": {
                "embedding": "bf16-all-reduce", "engram_rows": "bf16-all-reduce",
                "index_score": "bf16-all-reduce", "wo_b": "fp32-all-reduce",
                "routed_experts": "fp32-all-reduce", "lm_head": "fp32-all-gather"},
            "engram_row_store": ("verified-random-access-artifact-v1" if rank == 0
                                 else "peer-contributes-zero-v1"),
        },
        "buffers": buffers, "resident_operands": views, "nodes": nodes,
        "routed_domains": domains,
    }
    if attention_profile == "flash_1017_v1":
        graph["provider_contract"]["attention_profile"] = attention_profile
    if world == 4:
        graph["provider_contract"] = _tp4_provider_contract(rank)
    graph_sha = hashlib.sha256(json.dumps(
        graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    plan = {
        "schema_version": 1, "plan_kind": MODEL_PLAN_KIND_V1,
        "identity": {"model_id": model_id, "revision": revision,
                     "source_layout_sha256": contract.source_layout_sha256,
                     "graph_sha256": graph_sha,
                     "graph_variant": deepseek_v41_rank_graph_variant(
                         rank, attention_profile=attention_profile, tp_world=world),
                     "target_sm": target_sm, "kernel_plugin_abi": 1,
                     "checkpoint_storage_dtype": "fp8-fp4-mixed",
                     "compute_dtype": "bf16", "accumulation_dtype": "fp32",
                     "router_scoring_dtype": "fp32", "tokenizer_sha256": tokenizer_sha256},
        "limits": {"max_sessions": 1, "max_positions": max_positions,
                   "vocab_size": contract.vocab_size},
        "buffers": buffers, "resident_operands": views, "nodes": nodes,
        "routed_domains": domains,
        "outputs": {"final_hidden_buffer": final, "logits_buffer": logits,
                    "greedy_token_buffer": greedy},
    }
    if world == 4:
        # Schema 1 admits exactly the three head outputs; the named-output
        # list (schema 2, as the pipeline stage Plans use) carries the fourth.
        # List order is output ordinal order: 0 final_hidden, 1 logits,
        # 2 greedy_token, 3 main_hidden.
        plan["schema_version"] = 2
        plan["outputs"] = [{"name": name, "buffer_id": identifier} for name, identifier in zip(
            ("final_hidden", "logits", "greedy_token", "main_hidden"), outputs)]
    validate_model_plan(plan)
    return plan
