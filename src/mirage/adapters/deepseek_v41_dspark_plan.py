"""The drafter rank Plan of the DeepSeek-V4.1-Flash-1017 DSpark drafter (TP4 rank r, module M3a).

One Plan execution is ONE draft step for ONE slot, the official ``forward_spec``
(docs/plans/deepseek-v41-dspark-drafter.md §1) under the multi-row update rule (§2):

1. **Window update** (``append_main``): ``main_proj`` over the E committed rows of
   ``input.main_hidden`` (this rank's 1,280 output rows, one BF16 all-gather),
   ``main_norm``, then per drafter layer ``act_quant(rope(kv_norm(wkv(main_x))))`` into
   the layer's ring slot ``q mod W`` and the slot -> position map.
2. **Draft block**: the target's embedding of ``[t, noise x 4]`` expanded to the hc copies,
   identity pre-mix, three ``DSparkBlock``s (mHC, attention over the valid window entries
   plus the five block rows, non-causal inside the block, MoE over 128 experts top-3 with
   the fused shared expert), ``hc_pre`` + ``mtp.2.norm`` and the head over the five rows
   (M12: the drafter's own BF16 copy of the target's vocab quarter, one weight read for the
   five rows; each rank keeps its quarter of every row: drafts are not bit-gated).
3. **Markov**: five sequential steps, each a rank-256 bias over this rank's vocab quarter,
   a local argmax and an 8-byte ``(value, index)`` all-gather (greedy drafts, v1).
4. **Confidence**: ``proj_fp32(cat(x_i, markov.embed(tok_i)))`` per row, packed with the
   five draft tokens into the two outputs.

**Positions and ring slots** (the target's convention, no position buffer):
``ResidentLaunchV1.position`` is the anchor P = the position of the LAST committed row
(the official ``start_pos``), ``ResidentLaunchV1.tokens`` is E = the number of valid rows
of ``input.main_hidden`` (1 <= E <= W = 128; decode and verify commits use E <= 6, the
prefill seed uses the last min(n, W) rows). Row i holds position q = P - E + 1 + i and
writes ring slot ``q mod W`` of every drafter layer; ``state.dspark.slot_position[s]``
holds ``q + 1`` (0 = empty, so the zero-initialized session state is all-invalid and a
``truncate(L)`` can invalidate entries). Block row i sits at position P + 1 + i. The
ModelRuntime passes ONE ``tokens`` per step, so only the two window nodes read it as a row
count: every node after ``window.append`` takes its row count B = 5 from its buffer shapes
and must not validate ``launch.tokens`` as its row count (the plugin admits capacity 5 and
runs the 5 buffer rows; see ``REUSED_KERNEL_NEEDS``). **Routed rows (M3c):** the
ModelRuntime reads ``tokens x top_k`` route ids of a routed node and caps a step at the
route buffers' rows, so every drafter domain declares ``rows = B`` (``routed_domains[].rows``,
the fixed-rows domain mode): the Runtime reads B x top_k route ids and launches the Expert
node with ``tokens = B`` whatever E is, and a step's ``tokens`` is bounded by the largest
input capacity (W) instead of the route rows. A ring slot s is valid for the draft iff
``slot_position[s] == q + 1`` for the unique q in (P - W, P] with ``q mod W == s`` (the
official ``get_dspark_topk_idxs`` list with the reference's -1 for invalid slots). The
ModelSession's position is the anchor, not a history: the runtime sets it to P before
each step (M3c, ``DsparkDrafter``).

**Operands.** ``resident_operands`` is M2's ``plan-stub.json`` list (the views of
``resident.pack`` in pack order; since M12 its last view is the drafter's own BF16 head
quarter ``resident.head.weight.rank{r}``, the checkpoint's rows) followed by the shared
target view ``resident.embed.weight.rank{r}`` (BF16, the target TP4 Plan's own
descriptor): the Plan validator closes node operands over the operand list, so the
embedding node cannot name views outside it. Adopting the M2 pack therefore means
re-pointing the Resident index's ``plan_sha256`` and ``identity.graph_sha256`` to this
Plan and binding the trailing operand from the target package (a loader extension; see
§8 of the drafter design). Before M12 the head also borrowed the target's FP32 quarter
(662 MB read per draft step, 2.87 ms of ~6.5 ms).

**Kernels.** Target kernels are reused where their contract fits (glue norms/mHC, the
colsplit4 routed experts with the fused shared expert); every new kernel
id ``deepseek_v41.dspark_*`` carries a ``kernel_contract`` in ``kernel_contracts`` — the
specification module M3b implements. ``REUSED_KERNEL_NEEDS`` lists what the reused
kernels must additionally admit (5 block rows, layer ids 40..42, top-3 routes, shared
quarter operands). Workspace bytes are explicit per kernel (rows x per-row bytes where the
plugin's own formulas are known) and, as for the target, the selected Plugin pins them at
node validation.

Pure Python, stdlib only; everything fails closed with ``MirageError``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

from ..errors import MirageError
from ..model_activation import MODEL_PAGE_TABLE_ENTRY_BYTES_V1
from ..model_package import MODEL_PLAN_KIND_V1, validate_model_plan
from . import deepseek_v41_dspark as dspark
from . import deepseek_v41_dspark_package as dp
from . import deepseek_v41_nvfp4_colsplit as colsplit
from .deepseek_v41_plan import (
    DEEPSEEK_V41_POSITION_CAPACITIES,
    _tp4_provider_contract,
    deepseek_v41_buffer_liveness,
    deepseek_v41_graph_sha256,
)

WORLD = dp.WORLD
# Target kernels the drafter reuses (ids of deepseek_v41_plan at TP4).
FFN_PREPARE_KERNEL = "deepseek_v41.ffn_prepare.v1"
FFN_FINISH_KERNEL = "deepseek_v41.ffn_finish.v1"
HEAD_NORM_KERNEL = "deepseek_v41.final_norm.v1"          # hc_pre(last ffn_pre) + mtp.2.norm
EXPERT_KERNEL = colsplit.TP4_EXPERTS.kernel_id            # deepseek_v41.fp4_routed_expert.colsplit4.v1
EXPERT_QUANTIZATION = colsplit.TP4_EXPERTS.quantization_id
# The target's router family with the drafter Gate's parameters (128 experts, top-3):
# the plugin matches kernel ids by exact string and the top-k is part of the name.
ROUTER_KERNEL = "deepseek_v41.router_sqrtsoftplus_top3.v1"
# New drafter kernels (contracts below).
EMBEDDING_KERNEL = "deepseek_v41.dspark_embedding.tp4_local.v1"
MAIN_PROJ_KERNEL = "deepseek_v41.dspark_main_proj.tp4_local.v1"
WINDOW_APPEND_KERNEL = "deepseek_v41.dspark_window_append.v1"
ATTENTION_KERNEL = "deepseek_v41.dspark_attention.tp4_local.v1"
MARKOV_KERNEL = "deepseek_v41.dspark_markov_step.tp4_local.v1"
CONFIDENCE_KERNEL = "deepseek_v41.dspark_confidence.v1"
# M12: the head over the B block rows on the drafter's own BF16 vocab quarter (one weight
# read, each rank keeps its quarter of every row). Before M12: the target's
# deepseek_v41.lm_head.tp4_local.v2 at capacity 5 on the target's FP32 quarter.
LM_HEAD_KERNEL = "deepseek_v41.dspark_lm_head.tp4_local_bf16.v1"
# D4 (H8): the same head on the drafter's FP8 vocab quarter (E4M3 + UE8M0 32 x 32 blocks; an
# inventory with head_numerics "fp8"). Drafts are not bit-gated; the acceptance was measured
# (docs/plans/deepseek-v41-d4-drafter-numerics-and-finetune.md).
LM_HEAD_FP8_KERNEL = "deepseek_v41.dspark_lm_head.tp4_local_fp8.v1"
NEW_KERNELS = (EMBEDDING_KERNEL, MAIN_PROJ_KERNEL, WINDOW_APPEND_KERNEL, ATTENTION_KERNEL,
               ROUTER_KERNEL, LM_HEAD_KERNEL, MARKOV_KERNEL, CONFIDENCE_KERNEL)


def lm_head_kernel(head_numerics: str = "bf16") -> str:
    """The head kernel of a drafter whose head quarter is stored in ``head_numerics``."""
    _require(head_numerics in dspark.HEAD_NUMERICS, f"head numerics differ: {head_numerics}")
    return LM_HEAD_KERNEL if head_numerics == "bf16" else LM_HEAD_FP8_KERNEL


def new_kernels(head_numerics: str = "bf16") -> tuple[str, ...]:
    """NEW_KERNELS with the head kernel of ``head_numerics``."""
    head = lm_head_kernel(head_numerics)
    return tuple(head if kernel == LM_HEAD_KERNEL else kernel for kernel in NEW_KERNELS)

# The plugin's workspace formulas (runtime/backends/deepseek_v41_ffn/src/plugin.cpp):
# small_blas_workspace, mxfp4_colsplit4_workspace_bytes_per_token. The glue kernels
# (dspark_glue_plugin.hpp) and the M12 head use no cuBLAS.
_SMALL_BLAS = 4 * 1024**2
_EXPERT_PER_ROW = 91_392
_ATTENTION_WORKSPACE = 8 * 1024**2        # the target's window attention value (tokens 1, 2)
_FFN_PREPARE_WORKSPACE = 5 * 1024**2      # the target's small_ffn_prepare_workspace
_FP8_BLOCK = dspark.FP8_BLOCK
_ELEMENT_BYTES = {"uint8": 1, "fp8_e4m3": 1, "bf16": 2, "fp32": 4, "int32": 4, "int64": 8}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MirageError("DeepSeek-V4.1 dspark plan: " + message)


def _fp8_row_bytes(width: int) -> int:
    """Bytes of one act_quant'ed row: FP8 values plus one FP32 scale per 32-block."""
    return width + width // _FP8_BLOCK * 4


def deepseek_v41_dspark_workspace_bytes(geo: dspark.DsparkGeometry,
                                        head_numerics: str = "bf16") -> dict[str, int]:
    """Explicit per-node workspace of every drafter kernel (Memory Rule H1/H3).

    Reused kernels follow the plugin's own formulas at the drafter's row counts. The
    Plugin rejects any other value at node validation, as for the target. Pinned by M3b
    (plugin_dspark_nodes_v41.inc static_asserts): WINDOW_APPEND_KERNEL = 5,718,016 and
    ATTENTION_KERNEL = 8 MiB (M3b-attn); MAIN_PROJ_KERNEL = 3,338,240, MARKOV_KERNEL = 4,352
    and 0 for the embedding, router and confidence kernels (M3b-glue, dspark_glue_v41.h
    MIRAGE_V41_DSPARK_*_WORKSPACE_BYTES), exactly as below.
    """
    rows, window, hidden = geo.block_size, geo.window, geo.hidden
    return {
        EMBEDDING_KERNEL: 0,
        # M3b-glue: act_quant of the W input rows (FP8 values + one UE8M0 byte per
        # 32-block, the admitted twin's layout) + the gathered BF16 [WORLD, W, hidden/4]
        # staging of the row quarters (3,338,240 B). No cuBLAS: the FP8 GEMM is its own.
        MAIN_PROJ_KERNEL: window * geo.main_hidden_width + window * (geo.main_hidden_width // _FP8_BLOCK)
        + WORLD * window * (hidden // WORLD) * 2,
        # act_quant of main_x rows + FP32 kv rows of every stage before their act_quant.
        WINDOW_APPEND_KERNEL: _SMALL_BLAS + window * _fp8_row_bytes(hidden)
        + geo.stages * window * geo.head_dim * 4,
        ATTENTION_KERNEL: _ATTENTION_WORKSPACE,
        FFN_PREPARE_KERNEL: _FFN_PREPARE_WORKSPACE,
        # M3b-glue: the FP32 Gate GEMV and the top-3 are one kernel (no cuBLAS logits).
        ROUTER_KERNEL: 0,
        EXPERT_KERNEL: rows * _EXPERT_PER_ROW,
        FFN_FINISH_KERNEL: 0,
        HEAD_NORM_KERNEL: 0,
        # M12: the BF16 gemvx rows twin reads the BF16 input rows directly, no collective
        # (D4: the FP8 rows twin likewise).
        lm_head_kernel(head_numerics): 0,
        # M3b-glue: 505 x 8 B (max, index) block partials padded to 4,096 + the
        # WORLD x 8 B gather slots padded to 256 (4,352 B).
        MARKOV_KERNEL: 4_096 + 256,
        CONFIDENCE_KERNEL: 0,
    }


# ---- identity -------------------------------------------------------------------------------

def deepseek_v41_dspark_graph_variant(rank: int) -> str:
    _require(type(rank) is int and 0 <= rank < WORLD, f"tp_rank must be in [0, {WORLD})")
    return dp.GRAPH_VARIANT.format(rank=rank)


def deepseek_v41_dspark_provider_contract(rank: int, geo: dspark.DsparkGeometry,
                                          head_numerics: str = "bf16") -> dict:
    """The drafter's provider contract hashed into graph_sha256: the target's TP4
    contract (heads, o-groups, vocab shard, colsplit4 rows, R4) plus the drafter's own
    placements (docs/plans/deepseek-v41-dspark-drafter.md §3) and the position contract."""
    target = _tp4_provider_contract(rank)
    vocab_part = geo.vocab // WORLD
    return {
        "execution_topology": "spmd-tp4-dspark-draft-v1", "tp_world_size": WORLD, "tp_rank": rank,
        "local_heads": geo.heads // WORLD, "local_o_groups": geo.o_groups // WORLD,
        "vocab_shard": target["vocab_shard"],
        "layer_ids": [dp.layer_id(geo, s) for s in range(geo.stages)],
        "experts": geo.experts, "top_k": geo.topk, "block_size": geo.block_size,
        "window": geo.window, "noise_token_id": geo.noise_token_id,
        "main_hidden_sources": list(geo.hidden_sources),
        "expert_owner_range": [0, geo.experts],
        "expert_column_split": dict(target["expert_column_split"], experts=geo.experts),
        "shared_expert": {"storage": "rank-quarter-views",
                          "decode": "column-split-in-routed-node",
                          "w1_w3_rows": [colsplit.shared_up_rows(WORLD) * rank,
                                         colsplit.shared_up_rows(WORLD)],
                          "w2_rows": [colsplit.shared_down_rows(WORLD) * rank,
                                      colsplit.shared_down_rows(WORLD)]},
        "main_proj": {"placement": "output-rows", "rows": [geo.hidden // WORLD * rank,
                                                            geo.hidden // WORLD]},
        "markov_head": {"embed": "replicated", "head_rows": [vocab_part * rank, vocab_part]},
        "lm_head": {"storage": {"bf16": "drafter-bf16-checkpoint-rows",
                                "fp8": "drafter-fp8-e4m3-ue8m0-32x32-rows"}[head_numerics],
                    "rows": [vocab_part * rank, vocab_part],
                    "logits": "rank-local-quarter-of-every-row"},
        "reduction": target["reduction"],
        "collectives": {
            "embedding": "bf16-r4-all-reduce", "main_proj": "bf16-all-gather-rows",
            "wo_b": "fp32-r4-all-reduce", "routed_experts": "fp32-all-gather-columns",
            "routed_activation": "bf16-all-gather-columns",
            "shared_expert": "fused-into-routed-gathers", "lm_head": "none",
            "markov_step": "argmax-value-index-all-gather-8b"},
        "positions": {"launch_position": "anchor P: the last committed row's position",
                      "launch_tokens": "E: valid rows of input.main_hidden, 1..window; nodes after "
                                       "window.append take B rows from their buffer shapes",
                      "routed_rows": "fixed at block_size per routed domain (routed_domains[].rows): "
                                     "the ModelRuntime reads B x top_k route ids whatever tokens is",
                      "row_position": "P - E + 1 + i", "ring_slot": "position mod window",
                      "slot_position": "position + 1; 0 = empty", "block_rows": "P + 1 .. P + block_size"},
        "sampling": "greedy-argmax-lowest-index",
        "attention_profile": target["attention_profile"],
    }


# ---- kernel contracts (M3b's specification) -----------------------------------------------

def kernel_contracts(geo: dspark.DsparkGeometry, rank: int, head_numerics: str = "bf16") -> dict[str, dict]:
    """Inputs/outputs/operands (dtype, shape) and semantics of every NEW drafter kernel.

    Shapes are per node; ``launch.tokens`` / ``launch.position`` are E and P as described
    in the module docstring. Views are named by their checkpoint tensor as the Plan
    operands are (``resident.<name>`` replicated, ``resident.<name>.rank{r}`` split).
    """
    _require(type(rank) is int and 0 <= rank < WORLD, "rank differs")
    B, W, d, hc = geo.block_size, geo.window, geo.hidden, geo.hc_mult
    heads, o_groups = geo.heads // WORLD, geo.o_groups // WORLD
    vocab_part = geo.vocab // WORLD
    r = f".rank{rank}"
    last = dp.layer_id(geo, geo.stages - 1)
    _require(head_numerics in dspark.HEAD_NUMERICS, f"head numerics differ: {head_numerics}")
    contracts = {
        EMBEDDING_KERNEL: {
            "inputs": [("input.anchor_token", "int64", [1])],
            "outputs": [("activation.embedding", "bf16", [B, hc, d]),
                        ("activation.pre_mix.initial", "fp32", [B, hc])],
            "resident_operands": [(f"resident.embed.weight{r}", "bf16", [vocab_part, d])],
            "collectives": ["bf16-r4-all-reduce per row (one non-zero rank; +0 normalizes -0)"],
            "semantics": (
                f"ids = [anchor_token, noise x {B - 1}] with noise = {geo.noise_token_id} "
                "(the official forward_embed); row j = the target's ParallelEmbedding of ids[j] "
                "(this rank's vocab quarter + R4 all-reduce, exactly the target's "
                "deepseek_v41.embedding.tp4_local.v1 per row), repeated to the hc copies; "
                "pre_mix = the identity one-hot [1, 0, 0, 0] per row (make_identity_pre_mix). "
                "Row count B from the output shapes; launch.tokens (= E) is not a row count here."),
        },
        MAIN_PROJ_KERNEL: {
            "inputs": [("input.main_hidden", "bf16", [W, geo.main_hidden_width])],
            "outputs": [("activation.window.main_x", "bf16", [W, d])],
            "resident_operands": [
                (f"resident.mtp.0.main_proj.weight{r}", "fp8_e4m3", [d // WORLD, geo.main_hidden_width]),
                (f"resident.mtp.0.main_proj.scale{r}", "uint8",
                 [d // WORLD // _FP8_BLOCK, geo.main_hidden_width // _FP8_BLOCK]),
                ("resident.mtp.0.main_norm.weight", "bf16", [d])],
            "collectives": ["bf16-all-gather of [E, d/4] output rows into [E, d] (rank order)"],
            "semantics": (
                "Rows 0..E-1 (E = launch.tokens, 1 <= E <= W): act_quant(main_hidden) then the "
                "FP8 GEMM against this rank's 1,280 output rows (full-K dot products, the "
                "official Linear), BF16 results all-gathered over ranks into the [E, d] row, then "
                "main_norm (RMSNorm, eps 1e-20). Rows >= E are undefined. The official main_x "
                "of the committed positions P-E+1..P."),
        },
        WINDOW_APPEND_KERNEL: {
            "inputs": [("activation.window.main_x", "bf16", [W, d])],
            "outputs": [],
            "mutable_state": [(f"state.dspark.kv.{dp.layer_id(geo, s)}", "bf16", [W, geo.head_dim])
                              for s in range(geo.stages)]
            + [("state.dspark.slot_position", "int64", [W])],
            "resident_operands": [
                item for s in range(geo.stages) for item in (
                    (f"resident.mtp.{s}.attn.wkv.weight", "fp8_e4m3", [geo.head_dim, d]),
                    (f"resident.mtp.{s}.attn.wkv.scale", "uint8", [geo.head_dim // _FP8_BLOCK, d // _FP8_BLOCK]),
                    (f"resident.mtp.{s}.attn.kv_norm.weight", "bf16", [geo.head_dim]))],
            "collectives": [],
            "semantics": (
                "For each valid row i < E (E = launch.tokens) at position q = P - E + 1 + i and "
                "each drafter layer s: "
                "main_kv = act_quant(rope(kv_norm_s(wkv_s(main_x[i])), q)) (RoPE on the last "
                f"{geo.rope_dim} dims at position q, window rope_theta, no YaRN; act_quant = the "
                "FP8 E4M3 round trip with UE8M0 32-blocks, values kept BF16 as the official "
                "window_kv_cache holds them); kv_s[q mod W] = main_kv; slot_position[q mod W] = q + 1. "
                "One atomic state update of the three rings and the slot map; no outputs (the "
                "effect is the state write). Rank-identical (replicated weights, inputs)."),
        },
        ATTENTION_KERNEL: {
            "inputs": [("activation.layer.L.input (hc stream)", "bf16", [B, hc, d]),
                       ("activation.layer.L.pre_mix (the previous ffn_pre; identity at L=40)", "fp32", [B, hc])],
            "outputs": [("activation.layer.L.attention", "bf16", [B, hc, d]),
                        ("activation.layer.L.attention_pre", "fp32", [B, hc])],
            "mutable_state": [("state.dspark.kv.L (read only)", "bf16", [W, geo.head_dim]),
                              ("state.dspark.slot_position (read only)", "int64", [W])],
            "resident_operands": [
                ("resident.mtp.s.hc_attn_fn", "fp32", [geo.mix_hc, hc * d]),
                ("resident.mtp.s.hc_attn_scale", "fp32", [3]),
                ("resident.mtp.s.hc_attn_base", "fp32", [geo.mix_hc]),
                ("resident.mtp.s.attn_norm.weight", "bf16", [d]),
                ("resident.mtp.s.attn.wq_a.weight", "fp8_e4m3", [geo.q_rank, d]),
                ("resident.mtp.s.attn.wq_a.scale", "uint8", [geo.q_rank // _FP8_BLOCK, d // _FP8_BLOCK]),
                ("resident.mtp.s.attn.q_norm.weight", "bf16", [geo.q_rank]),
                (f"resident.mtp.s.attn.wq_b.weight{r}", "fp8_e4m3", [heads * geo.head_dim, geo.q_rank]),
                (f"resident.mtp.s.attn.wq_b.scale{r}", "uint8",
                 [heads * geo.head_dim // _FP8_BLOCK, geo.q_rank // _FP8_BLOCK]),
                ("resident.mtp.s.attn.wkv.weight", "fp8_e4m3", [geo.head_dim, d]),
                ("resident.mtp.s.attn.wkv.scale", "uint8", [geo.head_dim // _FP8_BLOCK, d // _FP8_BLOCK]),
                ("resident.mtp.s.attn.kv_norm.weight", "bf16", [geo.head_dim]),
                (f"resident.mtp.s.attn.attn_sink{r}", "fp32", [heads]),
                (f"resident.mtp.s.attn.wo_a.weight{r}", "fp8_e4m3",
                 [o_groups * geo.o_rank, geo.heads * geo.head_dim // geo.o_groups]),
                (f"resident.mtp.s.attn.wo_a.scale{r}", "uint8",
                 [o_groups * geo.o_rank // _FP8_BLOCK, geo.heads * geo.head_dim // geo.o_groups // _FP8_BLOCK]),
                (f"resident.mtp.s.attn.wo_b.weight{r}", "fp8_e4m3", [d, o_groups * geo.o_rank]),
                (f"resident.mtp.s.attn.wo_b.scale{r}", "uint8", [d // _FP8_BLOCK, o_groups * geo.o_rank // _FP8_BLOCK])],
            "collectives": ["fp32-r4-all-reduce of the wo_b K-split partials (rank-ordered fold)"],
            "semantics": (
                "The target's window attention node at TP4 (the same 17 operands in the same "
                "order) with the DSpark block semantics: hc_mixes(x) -> (attn_pre, attn_post, "
                "attn_comb); h = attn_norm(hc_pre(x, pre_mix)); q = rope(wq_b(q_norm(wq_a(h))), "
                f"P+1+i) for the {heads} local heads; block kv_i = act_quant(rope(kv_norm(wkv(h_i)), "
                "P+1+i)); keys/values = the ring slots s with slot_position[s] == q_s + 1 for the "
                "unique q_s in (P-W, P] with q_s mod W == s (invalid slots skipped, as the "
                "official sparse_attn skips -1), then the B block rows (every row sees all B: "
                "non-causal); sparse_attn with attn_sink and scale head_dim^-0.5; inverse RoPE; "
                "act_quant; wo_a over the local o-groups; wo_b over this rank's K range with the "
                "R4 FP32 fold; hc_post(o, x, attn_post, attn_comb) -> attention; attention_pre = "
                "attn_pre. The layer id is parsed from the node id layer.{40..42}.attention."),
        },
        ROUTER_KERNEL: {
            "inputs": [("activation.layer.L.ffn_input", "bf16", [B, d])],
            "outputs": [("activation.layer.L.route_ids", "int32", [B, geo.topk]),
                        ("activation.layer.L.route_weights", "fp32", [B, geo.topk])],
            "resident_operands": [("resident.mtp.s.ffn.gate.weight", "bf16", [geo.experts, d]),
                                  ("resident.mtp.s.ffn.gate.bias", "fp32", [geo.experts])],
            "collectives": [],
            "semantics": (
                "The target's router_sqrtsoftplus_top6 family with the drafter Gate's "
                f"get_moe_config: {geo.experts} experts, top-{geo.topk}; scores = sqrt(softplus(x_f32 "
                "@ W_f32^T)); selection by (scores + bias) top-k, weights = scores gathered, "
                "normalized by (sum + 1e-20), x route_scale 1.5; bias_vl never read (text). "
                "A parameter change of the target kernel (384/6 -> 128/3), new id."),
        },
        LM_HEAD_KERNEL: {
            "inputs": [("activation.head.input", "bf16", [B, d])],
            "outputs": [("activation.logits", "fp32", [B, geo.vocab])],
            "resident_operands": [(f"resident.head.weight{r}", "bf16", [vocab_part, d])],
            "collectives": [],
            "semantics": (
                "logits[i, 32,320 r + v] = dot(float(W_quarter[v]), float(x_i)) for the B block rows "
                "and this rank's vocab rows v < 32,320 (the official ParallelHead's FP32 math: its "
                "FP32 parameter is the exact widening of these BF16 checkpoint rows), one weight "
                "read for the B rows (the decode's BF16 gemvx chain, mirage_v41_lm_head_bf16_rows); "
                "the other ranks' quarters of each row are left unwritten (the Markov steps read only "
                "this rank's quarter). Row count B from the buffer shapes."),
        },
        MARKOV_KERNEL: {
            "inputs": [("activation.logits", "fp32", [B, geo.vocab]),
                       ("tok_i: input.anchor_token (i = 0) | activation.markov.{i}.token", "int64", [1])],
            "outputs": [("activation.markov.{i+1}.token", "int64", [1]),
                        ("activation.markov.{i}.embed", "bf16", [1, geo.markov_rank])],
            "resident_operands": [
                ("resident.mtp.2.markov_head.embed.weight", "bf16", [geo.vocab, geo.markov_rank]),
                (f"resident.mtp.2.markov_head.head.weight{r}", "bf16", [vocab_part, geo.markov_rank])],
            "collectives": ["all-gather of (fp32 max, int32 index) 8 B per rank; global argmax"],
            "semantics": (
                "Step i (parsed from the node id markov.{i}, i = 0..B-1): embed = "
                "markov.embed[tok_i] (BF16 row, replicated); bias = embed_f32 @ head_quarter_f32^T "
                "(FP32 logits over this rank's vocab rows [32,320 r, +32,320), the official "
                "ParallelHead math); local (max, index) of logits[i, quarter] + bias; all-gather "
                "the four pairs; tok_{i+1} = the global argmax, ties -> the lowest vocab index "
                "(rank-identical by construction: followers compare drafts). The biased logits are "
                "not written back (greedy v1; coupled sampling would add an output)."),
        },
        CONFIDENCE_KERNEL: {
            "inputs": [(f"activation.layer.{last}.output", "bf16", [B, hc, d]),
                       (f"activation.layer.{last}.ffn_pre", "fp32", [B, hc])]
            + [(f"activation.markov.{i}.embed", "bf16", [1, geo.markov_rank]) for i in range(B)]
            + [(f"activation.markov.{i + 1}.token", "int64", [1]) for i in range(B)],
            "outputs": [("output.dspark.drafts", "int64", [B]), ("output.dspark.confidence", "fp32", [B])],
            "resident_operands": [("resident.mtp.2.confidence_head.proj.weight", "bf16",
                                   [1, d + geo.markov_rank])],
            "collectives": [],
            "semantics": (
                "x_i = hc_pre(output_i, ffn_pre_i) recomputed in FP32 and rounded to BF16 (the "
                "official x before mtp.2.norm; final_norm.v1 does not expose it); confidence_i = "
                "dot(proj_f32, cat(x_i, embed_i)_f32) — a logit, no sigmoid (the official "
                "DSparkConfidenceHead); drafts[i] = tok_{i+1} (the guess for position P+2+i), a "
                f"{B * 8}-byte pack that saves a launch."),
        },
    }
    if head_numerics == "fp8":
        contracts.pop(LM_HEAD_KERNEL)
        contracts[LM_HEAD_FP8_KERNEL] = {
            "inputs": [("activation.head.input", "bf16", [B, d])],
            "outputs": [("activation.logits", "fp32", [B, geo.vocab])],
            "resident_operands": [(f"resident.head.weight{r}", "bf16", [vocab_part, d]),
                                  (f"resident.head.fp8{r}", "fp8_e4m3", [vocab_part, d]),
                                  (f"resident.head.scale{r}", "uint8",
                                   [vocab_part // _FP8_BLOCK, d // _FP8_BLOCK])],
            "collectives": [],
            "semantics": (
                "D4 (H8): operand 0 is the BF16 quarter the target's decode/span heads read (held, not "
                "read here). logits[i, 32,320 r + v] = sum_j float(x_i[j]) * float(E4M3 W[v][j]) * "
                "2^(S[v / 32][j / 32] - 127) in FP32 for the B block rows and this rank's vocab rows "
                "v < 32,320, the weights being the checkpoint's BF16 rows quantized per 32 x 32 block "
                "(deepseek_v41_dspark_head_fp8: power-of-two scales, E4M3 round-to-nearest-even); one "
                "weight read for the B rows (the FP8 gemvx rows twin, mirage_v41_lm_head_fp8_rows); the "
                "other ranks' quarters of each row are left unwritten. Drafts are not bit-gated."),
        }
    return contracts


# What the reused target kernels must admit beyond today's contract (plugin.cpp facts).
# Row-count rule for all of them: 5 rows from the node's buffer shapes (capacity 5, which
# no target Plan carries); launch.tokens carries E (the window rows, 1..128) and is not
# a row count: the plugin admits capacity 5 and runs the 5 buffer rows (M3c,
# dspark_glue_node / launch_shape).
_ROWS_RULE = "5 rows from the buffer shapes, launch.tokens (= E) not validated as the row count"
REUSED_KERNEL_NEEDS = {
    FFN_PREPARE_KERNEL: f"{_ROWS_RULE} (supported_capacity admits 1, 2, 5, 16); layer ids 40..42 in "
                        "the node id (ffn_layer admits < 43); workspace at 5 rows = the small formula",
    FFN_FINISH_KERNEL: f"{_ROWS_RULE}; layer ids 40..42 in the node id",
    HEAD_NORM_KERNEL: f"{_ROWS_RULE}; operand resident.mtp.2.norm.weight",
    EXPERT_KERNEL: f"{_ROWS_RULE}; route buffers [5, 3] (top-3) over expert ids 0..127 at layer ids "
                   "40..42 of the dspark Expert pool (M2, kernel id unchanged so the pool binds); "
                   "the six shared-expert operands are this rank's row QUARTERS ([576, 5120] / "
                   "[1280, 2304] + scales) read at row offset 0, not the whole tensor offset by "
                   "576 r as the target node passes; workspace 5 x 91,392",
}


# ---- the Plan --------------------------------------------------------------------------------

def _check_gate_config(config: Mapping) -> None:
    """The router kernel family encodes the Gate's scoring; anything else has no kernel."""
    text = config.get("text_config", config)
    expected = {"scoring_func": "sqrtsoftplus", "topk_method": "noaux_tc", "norm_topk_prob": True,
                "routed_scaling_factor": 1.5}
    for key, value in expected.items():
        _require(text.get(key) == value, f"Gate {key} differs from the router kernel family: {text.get(key)!r}")


def compile_deepseek_v41_dspark_rank_plan(
    config: Mapping,
    tp_rank: int,
    inventory: dspark.DsparkInventory,
    *,
    identity: Mapping,
    tokenizer_sha256: str,
    max_positions: int,
    workspace_bytes: Mapping[str, int] | None = None,
    target_sm: str = "sm_121",
) -> dict:
    """Compile rank ``tp_rank``'s drafter Plan (one draft step for one slot).

    ``config`` is the HF config (``text_config``) the inventory was built from;
    ``identity`` carries model_id, revision, source_layout_sha256 and config_sha256
    (M2's package identity; config_sha256 is the canonical config digest the target
    hashes into its graph). The Plan passes ``validate_model_plan``.
    """
    _require(type(tp_rank) is int and 0 <= tp_rank < WORLD, f"tp_rank must be in [0, {WORLD})")
    _require(isinstance(inventory, dspark.DsparkInventory), "inventory must be a DsparkInventory")
    geo = inventory.geometry
    _require(dspark.geometry(config) == geo, "config geometry differs from the inventory")
    _check_gate_config(config)
    _require(target_sm == "sm_121", "requires sm_121")
    _require(type(max_positions) is int and max_positions in DEEPSEEK_V41_POSITION_CAPACITIES,
             "position capacity must be 65,536, 131,072, 524,288 or 1,048,576")
    _require(set(identity) >= {"model_id", "revision", "source_layout_sha256", "config_sha256"},
             "identity is incomplete")
    _require(geo.heads % WORLD == 0 and geo.o_groups % WORLD == 0 and geo.vocab % WORLD == 0 and
             geo.hidden % WORLD == 0, f"heads, o_groups, vocab and hidden must split {WORLD} ways")
    head_numerics = inventory.head_numerics
    _require(head_numerics in dspark.HEAD_NUMERICS, f"head numerics differ: {head_numerics}")
    if workspace_bytes is None:
        workspace_bytes = deepseek_v41_dspark_workspace_bytes(geo, head_numerics)
    _require(type(workspace_bytes) is dict and all(
        type(k) is str and k and type(v) is int and 0 <= v < 1 << 63 for k, v in workspace_bytes.items()),
        "workspace map is malformed")
    rank = tp_rank
    B, W, d, hc = geo.block_size, geo.window, geo.hidden, geo.hc_mult
    layers = [dp.layer_id(geo, s) for s in range(geo.stages)]

    buffers: list[dict] = []
    nodes: list[dict] = []
    domains: list[dict] = []
    used_kernels: set[str] = set()

    def descriptor(identifier: str, dtype: str, shape, *, operand: bool = False) -> dict:
        shape = list(shape)
        strides = [math.prod(shape[i + 1:]) for i in range(len(shape))]
        return {"view_id" if operand else "buffer_id": identifier, "dtype": dtype,
                "element_bytes": _ELEMENT_BYTES[dtype], "shape": shape, "element_strides": strides,
                "bytes": math.prod(shape) * _ELEMENT_BYTES[dtype]}

    def buffer(identifier: str, dtype: str, shape, *, storage: str = "scratch") -> str:
        value = descriptor(identifier, dtype, shape)
        value.update(storage=storage, alignment=256, live_from=0, live_through=0,
                     initialization={"input": "caller", "scratch": "undefined",
                                     "session-state": "zero", "output": "undefined"}[storage])
        buffers.append(value)
        return identifier

    # Operands: M2's pack order first (the stub; its last view is the drafter's own BF16
    # head quarter), then the shared target view(s) (placement "target": the embedding).
    views = dp.resident_views(inventory, rank)
    operands = [v.operand() for v in views]
    by_name = {v.name: v.view_id for v in views}
    shards = {s.name: s for s in dspark.rank_layout(inventory, WORLD, rank)}
    shared_ids: dict[str, str] = {}
    for tensor in inventory.shared:
        shard = shards[tensor.name]
        if shard.placement != "target":
            continue
        _require(tensor.component == "target_embed" and tensor.dtype == "BF16",
                 f"shared view differs: {tensor.name}")
        # The target TP4 Plan's descriptor: the BF16 embedding quarter.
        view_id = f"resident.{tensor.name}.rank{rank}"
        operands.append(descriptor(view_id, "bf16", shard.shape, operand=True))
        shared_ids[tensor.component] = view_id
    _require(list(shared_ids.values()) == dp.shared_target_views(inventory, rank),
             "shared target views differ from the stub's")

    def ref(name: str) -> str:
        view_id = by_name.get(name)
        _require(view_id is not None, f"resident view is missing: {name}")
        return view_id

    def stage_ref(stage: int, suffix: str) -> str:
        return ref(f"mtp.{stage}.{suffix}")

    def node(identifier: str, kernel: str, inputs, outputs, *, operands_=(), state=(),
             kind: str = "resident", dependencies=None) -> str:
        used_kernels.add(kernel)
        _require(kernel in workspace_bytes, f"workspace map lacks {kernel}")
        nodes.append({"node_id": identifier, "node_kind": kind, "operation_id": identifier,
                      "kernel_id": kernel, "kernel_plugin_abi": 1,
                      "dependencies": ([nodes[-1]["node_id"]] if nodes else []) if dependencies is None
                      else list(dependencies),
                      "inputs": list(inputs), "outputs": list(outputs),
                      "mutable_state": list(state), "resident_views": list(operands_),
                      "workspace_bytes": workspace_bytes[kernel], "workspace_alignment": 256})
        return identifier

    # -- inputs and session state ---------------------------------------------------------
    anchor = buffer("input.anchor_token", "int64", (1,), storage="input")
    main_hidden = buffer("input.main_hidden", "bf16", (W, geo.main_hidden_width), storage="input")
    rings = {layer: buffer(f"state.dspark.kv.{layer}", "bf16", (W, geo.head_dim), storage="session-state")
             for layer in layers}
    slot_position = buffer("state.dspark.slot_position", "int64", (W,), storage="session-state")

    # -- (a) window update ------------------------------------------------------------------
    main_x = buffer("activation.window.main_x", "bf16", (W, d))
    node("window.main_proj", MAIN_PROJ_KERNEL, [main_hidden], [main_x],
         operands_=[stage_ref(0, role) for role in
                    ("main_proj.weight", "main_proj.scale", "main_norm.weight")])
    node("window.append", WINDOW_APPEND_KERNEL, [main_x], [],
         state=[*rings.values(), slot_position],
         operands_=[stage_ref(s, role) for s in range(geo.stages)
                    for role in ("attn.wkv.weight", "attn.wkv.scale", "attn.kv_norm.weight")])

    # -- (b) draft block ----------------------------------------------------------------------
    hidden = buffer("activation.embedding", "bf16", (B, hc, d))
    pre_mix = buffer("activation.pre_mix.initial", "fp32", (B, hc))
    node("embedding", EMBEDDING_KERNEL, [anchor], [hidden, pre_mix], operands_=[shared_ids["target_embed"]])

    shared_roles = ("ffn.shared_experts.w1.weight", "ffn.shared_experts.w1.scale",
                    "ffn.shared_experts.w2.weight", "ffn.shared_experts.w2.scale",
                    "ffn.shared_experts.w3.weight", "ffn.shared_experts.w3.scale")
    for stage, layer in enumerate(layers):
        prefix = f"layer.{layer}"
        attention_hidden = buffer(f"activation.{prefix}.attention", "bf16", (B, hc, d))
        attention_pre = buffer(f"activation.{prefix}.attention_pre", "fp32", (B, hc))
        # The target's window-attention operand closure (17 views, same order).
        attention_views = [stage_ref(stage, role) for role in (
            "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm.weight",
            "attn.wq_a.weight", "attn.wq_a.scale", "attn.q_norm.weight",
            "attn.wq_b.weight", "attn.wq_b.scale", "attn.wkv.weight", "attn.wkv.scale",
            "attn.kv_norm.weight", "attn.attn_sink", "attn.wo_a.weight", "attn.wo_a.scale",
            "attn.wo_b.weight", "attn.wo_b.scale")]
        node(f"{prefix}.attention", ATTENTION_KERNEL, [hidden, pre_mix],
             [attention_hidden, attention_pre], state=[rings[layer], slot_position],
             operands_=attention_views)
        ffn_input = buffer(f"activation.{prefix}.ffn_input", "bf16", (B, d))
        next_pre = buffer(f"activation.{prefix}.ffn_pre", "fp32", (B, hc))
        ffn_post = buffer(f"activation.{prefix}.ffn_post", "fp32", (B, hc))
        ffn_comb = buffer(f"activation.{prefix}.ffn_comb", "fp32", (B, hc, hc))
        node(f"{prefix}.ffn_prepare", FFN_PREPARE_KERNEL, [attention_hidden, attention_pre],
             [ffn_input, next_pre, ffn_post, ffn_comb],
             operands_=[stage_ref(stage, role) for role in
                        ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn_norm.weight")])
        route_ids = buffer(f"activation.{prefix}.route_ids", "int32", (B, geo.topk))
        route_weights = buffer(f"activation.{prefix}.route_weights", "fp32", (B, geo.topk))
        router = node(f"{prefix}.router", ROUTER_KERNEL, [ffn_input], [route_ids, route_weights],
                      kind="router", operands_=[stage_ref(stage, "ffn.gate.weight"),
                                                stage_ref(stage, "ffn.gate.bias")])
        # The target's TP4 routed node: routed FP32 columns + the fused shared expert, whose
        # six operands are this rank's quarters here (M2's views), not the whole tensor.
        routed = buffer(f"activation.{prefix}.routed", "fp32", (B, d))
        shared = buffer(f"activation.{prefix}.shared", "bf16", (B, d))
        expert = node(f"{prefix}.experts", EXPERT_KERNEL, [ffn_input, route_ids, route_weights],
                      [routed, shared], kind="routed-expert",
                      operands_=[stage_ref(stage, role) for role in shared_roles])
        next_hidden = buffer(f"activation.{prefix}.output", "bf16", (B, hc, d))
        node(f"{prefix}.ffn_finish", FFN_FINISH_KERNEL,
             [attention_hidden, routed, shared, ffn_post, ffn_comb], [next_hidden])
        domains.append({"domain_id": f"{prefix}.routed", "layer_id": layer,
                        "router_node_id": router, "expert_node_id": expert,
                        "route_ids_buffer": route_ids, "route_weights_buffer": route_weights,
                        "expert_id_start": 0, "expert_count": geo.experts,
                        "owned_expert_start": 0, "owned_expert_count": geo.experts,
                        "top_k": geo.topk, "rows": B, "expert_kernel_id": EXPERT_KERNEL,
                        "expert_kernel_plugin_abi": 1, "quantization_id": EXPERT_QUANTIZATION})
        hidden, pre_mix = next_hidden, next_pre

    # -- (c) head: hc_pre + mtp.2.norm, the drafter's BF16 head quarter over the B rows ----
    head_input = buffer("activation.head.input", "bf16", (B, d))
    node("draft_norm", HEAD_NORM_KERNEL, [hidden, pre_mix], [head_input],
         operands_=[stage_ref(geo.stages - 1, "norm.weight")])
    logits = buffer("activation.logits", "fp32", (B, geo.vocab))
    if head_numerics == "fp8":
        # D4 (H8): the BF16 quarter first (the target's shared head reads it; the drafter runtime
        # holds it as this node's operand, the kernel does not read it), then the FP8 values and
        # their UE8M0 scales the drafter's head reads.
        head_views = [f"resident.head.weight.rank{rank}", f"resident.head.fp8.rank{rank}",
                      f"resident.head.scale.rank{rank}"]
        _require(all(any(o.get("view_id") == v for o in operands) for v in head_views),
                 "FP8 head views are missing")
    else:
        head_views = [ref("head.weight")]
    node("lm_head", lm_head_kernel(head_numerics), [head_input], [logits], operands_=head_views)

    # -- (d) Markov: B sequential steps, tok_0 = the anchor token ---------------------------
    tokens = [anchor]
    embeds = []
    markov_views = [stage_ref(geo.stages - 1, "markov_head.embed.weight"),
                    stage_ref(geo.stages - 1, "markov_head.head.weight")]
    for step in range(B):
        next_token = buffer(f"activation.markov.{step + 1}.token", "int64", (1,))
        embed = buffer(f"activation.markov.{step}.embed", "bf16", (1, geo.markov_rank))
        node(f"markov.{step}", MARKOV_KERNEL, [logits, tokens[-1]], [next_token, embed],
             operands_=markov_views)
        tokens.append(next_token)
        embeds.append(embed)

    # -- (e) confidence + the draft pack ------------------------------------------------------
    drafts = buffer("output.dspark.drafts", "int64", (B,), storage="output")
    confidence = buffer("output.dspark.confidence", "fp32", (B,), storage="output")
    node("finish", CONFIDENCE_KERNEL, [hidden, pre_mix, *embeds, *tokens[1:]], [drafts, confidence],
         operands_=[stage_ref(geo.stages - 1, "confidence_head.proj.weight")])

    missing = used_kernels - workspace_bytes.keys()
    extra = workspace_bytes.keys() - used_kernels
    _require(not missing and not extra,
             f"workspace map differs; missing={sorted(missing)}, extra={sorted(extra)}")
    buffers = deepseek_v41_buffer_liveness(buffers, nodes, [drafts, confidence])

    plan = {
        "schema_version": 2, "plan_kind": MODEL_PLAN_KIND_V1,
        "identity": {"model_id": identity["model_id"], "revision": identity["revision"],
                     "source_layout_sha256": identity["source_layout_sha256"],
                     "graph_sha256": "",
                     "graph_variant": deepseek_v41_dspark_graph_variant(rank), "target_sm": target_sm,
                     "kernel_plugin_abi": 1, "checkpoint_storage_dtype": "fp8-fp4-mixed",
                     "compute_dtype": "bf16", "accumulation_dtype": "fp32",
                     "router_scoring_dtype": "fp32", "tokenizer_sha256": tokenizer_sha256},
        "limits": {"max_sessions": 1, "max_positions": max_positions, "vocab_size": geo.vocab},
        "buffers": buffers, "resident_operands": operands, "nodes": nodes, "routed_domains": domains,
        "outputs": [{"name": "drafts", "buffer_id": drafts}, {"name": "confidence", "buffer_id": confidence}],
    }
    # graph_sha256 exactly as the target computes it, over the drafter's provider contract.
    plan["identity"]["graph_sha256"] = deepseek_v41_graph_sha256(
        plan, config_canonical_sha256=identity["config_sha256"],
        provider_contract=deepseek_v41_dspark_provider_contract(rank, geo, head_numerics))
    validate_model_plan(plan)
    return plan


# ---- Memory Rule H: the TP4 rank budget's dspark_drafter_reserve term (M5) ------------------

# Explicit scratch of the drafter ModelRuntime beyond its ledger terms (its CUDA
# graphs, cuBLAS handle state for the batched head call, launch arrays).
DSPARK_SCRATCH_MARGIN_BYTES = 64 * 1024**2
_MIB = 1024**2


def deepseek_v41_dspark_reserve_bytes(plan: Mapping, inventory: dspark.DsparkInventory, tp_rank: int, *,
                                      resident_states: int,
                                      scratch_margin_bytes: int = DSPARK_SCRATCH_MARGIN_BYTES) -> dict[str, int]:
    """The bytes the TP4 rank budget reserves for the drafter (``dspark_drafter_reserve``).

    Every term mirrors how the target budgets the same object
    (``deepseek_v41_budget.deepseek_v41_memory_budget``), applied to the M2 package
    and this drafter Plan:

    * ``resident_device_image``: the M2 Resident pack (every view 4 KiB aligned, as
      ``deepseek_v41_dspark_package.write_resident_package`` writes it) placed on the
      device: round_up(pack + 2 MiB alignment slack, 1 MiB);
    * ``expert_arena``: the drafter's Expert pool, 3 x 128 colsplit4 blocks in the
      target's slot format, all resident, no stream ring (the target's Windows route
      them); ``expert_page_table`` as the target's page table term;
    * ``runtime_state_bank`` / ``runtime_state_bank_alignment``: the drafter
      ModelRuntime's bank for ``resident_states`` slots: the per-slot session state
      (three 128-position rings + the slot map, 394,240 B) x slots, the shared
      buffers x 1, 2 x the largest node workspace and the 16 MiB native metadata
      reserve, with the target's alignment bound;
    * ``main_hidden_export``: the target serve's per-rank export of the last W rows
      (M6, ``prefill_driver.hpp`` ``main_hidden_rows`` x ``main_hidden_width`` BF16),
      allocated outside the budget's ``prefill_workspace`` term;
    * ``scratch_margin``: the explicit margin above.

    Returns the breakdown with ``total``. Rank-identical for the 1017 drafter (every
    dense view is an even quarter and the slot padding absorbs the 5/5/4/4 tile
    difference), but derived per rank.
    """
    _require(type(tp_rank) is int and 0 <= tp_rank < WORLD, f"tp_rank must be in [0, {WORLD})")
    _require(type(resident_states) is int and 1 <= resident_states <= 8,
             "resident_states must be an integer from 1 through 8")
    _require(type(scratch_margin_bytes) is int and 0 <= scratch_margin_bytes < 1 << 40,
             "scratch margin is malformed")
    _require(isinstance(inventory, dspark.DsparkInventory), "inventory must be a DsparkInventory")
    validation = validate_model_plan(plan)
    _require(validation.identity.graph_variant == deepseek_v41_dspark_graph_variant(tp_rank),
             "plan is not the drafter Plan of this rank")
    views = dp.resident_views(inventory, tp_rank)
    pool = dp.expert_pool(inventory, tp_rank)
    _require(sum(view.bytes for view in views) + pool["data_bytes"] ==
             dspark.rank_bytes(inventory, WORLD)[tp_rank]["bytes"],
             "resident views and Expert pool do not close the rank's drafter bytes")
    _require([op["view_id"] for op in plan["resident_operands"]][:len(views)] == [v.view_id for v in views],
             "plan operands do not start with the M2 pack views")
    pack = sum(-(-view.bytes // dp.ALIGNMENT) * dp.ALIGNMENT for view in views)
    image = -(-(pack + 2 * _MIB) // _MIB) * _MIB
    buffers, nodes = plan["buffers"], plan["nodes"]
    buffer_payload = sum((item["bytes"] + item["alignment"] - 1)
                         * (resident_states if item["storage"] == "session-state" else 1)
                         for item in buffers)
    buffer_alignment = max(item["alignment"] for item in buffers)
    workspace_alignment = max(node["workspace_alignment"] for node in nodes)
    bank = (buffer_payload + 2 * (validation.maximum_workspace_bytes + workspace_alignment - 1)
            + 16 * _MIB)
    alignment = 2 * (resident_states + 1) * (buffer_alignment - 1) + 2 * (workspace_alignment - 1)
    geo = inventory.geometry
    terms = {
        "resident_device_image": image,
        "expert_arena": pool["pack_bytes"],
        "expert_page_table": pool["blocks"] * MODEL_PAGE_TABLE_ENTRY_BYTES_V1,
        "runtime_state_bank": bank,
        "runtime_state_bank_alignment": alignment,
        "main_hidden_export": geo.window * geo.main_hidden_width * 2,
        "scratch_margin": scratch_margin_bytes,
    }
    return {**terms, "total": sum(terms.values())}


def draft_step_node_sequence(geo: dspark.DsparkGeometry) -> list[str]:
    """The node ids of one draft step in execution order: the official forward_spec
    (append_main, forward_embed, the DSparkBlocks, forward_head's norm/head, the B
    Markov steps, the confidence head)."""
    sequence = ["window.main_proj", "window.append", "embedding"]
    for stage in range(geo.stages):
        layer = dp.layer_id(geo, stage)
        sequence += [f"layer.{layer}.{name}" for name in
                     ("attention", "ffn_prepare", "router", "experts", "ffn_finish")]
    sequence += ["draft_norm", "lm_head"]
    sequence += [f"markov.{i}" for i in range(geo.block_size)]
    return sequence + ["finish"]
