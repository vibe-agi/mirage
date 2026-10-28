"""DeepSeek-V4.1 rank Package terms of Memory Rule H (design §3.2).

Package/Plan terms are measured from the rank Package itself; the others are
declared, context-length independent caps (H3) owned by the modules that will
allocate them at activation (H2):

* prefill workspace: V8's single per-rank allocation (``WorkspaceModel`` /
  ``chunk_layout`` in serve/prefill_plan.hpp): per-super-chunk-row arrays for
  32,768 rows plus one phase region aliasing V5's attention span scratch
  (4,096 rows, Indexer tile 256 MiB + block maxima 64 MiB + top-k 16 MiB) and
  V6's FFN scratch; mirrored exactly by :func:`deepseek_v41_prefill_workspace_bytes`;
* Engram row service (V9; rank 0 only in P1), Expert streaming ring
  (``stream_slots``, V7), CUDA context / cuBLAS / NCCL / pinned staging (V3);
* side slots (V11e ``v4st::SessionStates``): ``side_slots`` parked state
  prefixes of ``side_positions`` positions each, ``8 + 4 x side_slots``
  ring+tail checkpoints (M8) and one swap scratch, the largest single parked
  buffer (layer 20's ratio-1 ``compressed_kv`` prefix); all taken from the
  Expert Arena.
* resident states: opt-in full persistent histories on one lane, shared
  derived scratch, two padded node workspaces and a 16 MiB native metadata
  reserve; bank payload and physical alignment are separate loader terms;
  ``RESIDENT_CHECKPOINTS`` ring+tail checkpoints per state (KV2).
  Native exact admission rejects layouts that exceed the supplied ceiling.
"""

from __future__ import annotations

import math
import json
import tempfile
from pathlib import Path

from ..errors import MirageError
from ..model_activation import MODEL_PAGE_TABLE_ENTRY_BYTES_V1
from ..model_package import validate_model_plan
from ..rule_h import (
    MEMORY_BUDGET_KIND_V1,
    OS_FLOOR_BYTES,
    budget_term,
    validate_memory_budget,
)

GB = 10**9
MIB = 1024**2
# V11e serve defaults: MIRAGE_V41_SIDE_SLOTS, _AUX_POSITIONS (clamped to the
# Plan's capacity), _CHECKPOINTS (main) and _AUX_CHECKPOINTS (per side slot).
SIDE_SLOTS = 3
SIDE_POSITIONS = 131_072
MAIN_CHECKPOINTS = 8
SIDE_CHECKPOINTS = 4
# KV2 (docs/plans/2026-10-28-kv-cache.md): checkpoints per resident bank, every
# bank alike (the banks are equal histories; 8 + 4 + 4 was a leftover of the
# main/side-slot design). The serve's default when MIRAGE_SESSION_CHECKPOINTS is
# unset (serve/resident_session.hpp resident_checkpoints_default; a test ties
# the two); the native admission requires banks x checkpoints <= this term.
RESIDENT_CHECKPOINTS = 10
MAX_SIDE_SLOTS = 16
# V8 PrefillConfig / WorkspaceModel defaults (runtime/experiments/deepseek_v41/
# serve/prefill_plan.hpp); V8's check_workspace fails closed against this term.
PREFILL_SUPER_CHUNK_ROWS = 32_768
PREFILL_SUB_CHUNK_ROWS = 4_096
PREFILL_ATTENTION_PER_SPAN_ROW = 390_625  # V5 upper bound
PREFILL_ATTENTION_FIXED = (256 + 64 + 16) * MIB  # Indexer tile, block maxima, top-k
PREFILL_FFN_PER_ROW = 16_152  # V6 beyond the FP32 y
PREFILL_FFN_FIXED = 16_384 * 12_832 + 8_192  # V6 wave pairs + alignment
# EngramRowService::memory_bytes(production config) (V9): 3,538,944-row cache x
# 264 B + index + refs ring + token buffer + bounce, one populated mapping on
# rank 0; rank 1 runs no row service in P1 (it contributes +0).
ENGRAM_ROW_CACHE_BYTES = (1_071_378_432, 0)
# V7: the ring must hold one layer's owned Experts (V8 pins a whole layer).
STREAMING_RING_SLOTS = 192
# Expert store metadata (page/demand tables, io_uring rings) until V7's
# cache_sizing.expert_store_bytes mirrors the native ledger exactly.
EXPERT_STORE_METADATA_BYTES = 16 * MIB
CUDA_CONTEXT_BYTES = 2 * GB
# Measured by V3 (window3, v3f: eager NCCL connect + warm-up before the ready
# line): MemAvailable at activation minus at ready, per rank. It covers NCCL's
# pinned proxy buffers, lazily loaded CUDA/cuBLAS modules and the first
# layer-major prefill's GPU memory; nothing grows after ready.
RUNTIME_WARMUP_BYTES = (1_700_000_000, 1_700_000_000)
RUNTIME_WARMUP_NOTE = "V3 window3 (v3f, NCCL_MAX_NCHANNELS=16): warm-up start to end 1,559 MB per rank (1,605 MB at 64 channels), rank 0 = rank 1; GPU +1,055 MiB at the first layer-major prefill (modules, local memory, cuBLAS) + ~0.43 GiB host; nothing grows after ready; declared max + ~6%"
EXPERT_STORE_SCRATCH_BYTES = 64 * MIB
EXTERNAL_BASELINE_BYTES = (3 * GB, 2 * GB)  # Head (rank 0, Rust service), Worker
MINIMUM_CACHE_SLOTS = 192  # one layer's owned Experts
# TP4 (four hosts, docs/plans/deepseek-v41-tp4-dspark.md §2/§4): rank 0 runs the
# frontend and the Engram row service and broadcasts rows; ranks 1-3 hold none.
# Warm-up is the TP2 measurement, declared per rank until measured at TP4 (M7).
TP4_ENGRAM_ROW_CACHE_BYTES = (ENGRAM_ROW_CACHE_BYTES[0], 0, 0, 0)
TP4_EXTERNAL_BASELINE_BYTES = (3 * GB, 2 * GB, 2 * GB, 2 * GB)
TP4_RUNTIME_WARMUP_BYTES = (RUNTIME_WARMUP_BYTES[0],) * 4
TP4_LAYER_BLOCKS = 384  # colsplit4: every rank holds its rows of all 384 experts


def _plan_world(plan: dict[str, object]) -> int:
    variant = str(plan.get("identity", {}).get("graph_variant", ""))
    # TP4 rank Plans (...-tp4-rank<r>) and TP4 pipeline stage Plans (...-tp4-pp<P>-stage<s>-rank<r>).
    return 4 if "-text-decode-tp4-rank" in variant or "-text-decode-tp4-pp" in variant else 2


def _parked_prefix(plan: dict[str, object], positions: int) -> dict[str, int]:
    """Per session-state buffer, the bytes one side slot parks (V11e store layout).

    Window rings and compressor tails are parked whole; append-only rows
    (``compressed_kv``, ``index_k``, the Engram token cache) up to the rows that
    positions < ``positions`` touch; the per-step Top-K lists and the layer-20
    candidate set are scratch, rewritten before every read, and never parked.
    """
    capacity = int(plan["limits"]["max_positions"])
    parked = {}
    for item in plan["buffers"]:
        if item["storage"] != "session-state":
            continue
        name, shape = str(item["buffer_id"]), list(item["shape"])
        if name.endswith((".window_kv", "_tail")):
            parked[name] = item["bytes"]
        elif name == "state.engram.token_cache" or name.endswith(
            (".compressed_kv", ".index_k")
        ):
            extent = shape[0]  # position p lives in row p // ratio
            if capacity % extent:
                raise MirageError(f"DeepSeek Rule H state extent differs: {name}")
            parked[name] = item["bytes"] // extent * math.ceil(
                positions * extent / capacity
            )
        elif name.endswith((".index_topk", ".candidates")):
            parked[name] = 0
        else:
            raise MirageError(f"DeepSeek Rule H state buffer is unclassified: {name}")
    return parked


def _state_prefix_bytes(plan: dict[str, object], positions: int) -> int:
    """One side slot's parked state at ``positions`` positions."""
    return sum(_parked_prefix(plan, positions).values())


def _swap_scratch_bytes(plan: dict[str, object], positions: int) -> int:
    """A slot switch swaps one buffer prefix at a time through this scratch."""
    return max(_parked_prefix(plan, positions).values())


def _checkpoint_bytes(plan: dict[str, object]) -> int:
    """One checkpoint = every window ring + every compressor tail (M8 layout)."""
    return sum(
        item["bytes"]
        for item in plan["buffers"]
        if item["storage"] == "session-state"
        and item["buffer_id"].endswith((".window_kv", "_tail"))
    )


def deepseek_v41_prefill_workspace_bytes(
    hidden: int = 5120, hc_mult: int = 4
) -> dict[str, int]:
    """V8 ``chunk_layout``: per-row arrays, then the aliased attention|FFN phase region."""
    rows, alignment = PREFILL_SUPER_CHUNK_ROWS, 256

    def align(value: int) -> int:
        return -(-value // alignment) * alignment

    arrays = {  # bytes per super-chunk row, in V8's layout order
        "hc": hc_mult * hidden * 2,
        "pre": hc_mult * 4,
        "ffn_input": hidden * 2,
        "ffn_post": hc_mult * 4,
        "ffn_comb": hc_mult * hc_mult * 4,
        "route_ids": 6 * 4,
        "route_weights": 6 * 4,
        "topk_lists": 512 * 4,
        "candidates": 2048 * 4,
    }
    phase = 0
    for row_bytes in arrays.values():
        phase = align(phase + row_bytes * rows)
    attention = align(
        PREFILL_SUB_CHUNK_ROWS * PREFILL_ATTENTION_PER_SPAN_ROW
        + PREFILL_ATTENTION_FIXED
    )
    ffn_scratch = align(phase + hidden * 4 * rows)
    ffn = ffn_scratch + align(rows * PREFILL_FFN_PER_ROW + PREFILL_FFN_FIXED) - phase
    return {
        "per_row_arrays": phase,
        "phase_region": max(attention, ffn),
        "attention_scratch": attention,
        "ffn_y_and_scratch": ffn,
    }


def validate_nvfp4_layout(layout):
    """Re-admit normalized facts, including the mutable raw dictionary and hash."""
    from .deepseek_v41_nvfp4_pack import Nvfp4KernelLayout, load_nvfp4_kernel_layout
    if not isinstance(layout, Nvfp4KernelLayout):
        raise MirageError("NVFP4 profile requires a loaded kernel layout")
    with tempfile.TemporaryDirectory(prefix="mirage-nvfp4-layout-") as directory:
        path = Path(directory) / "layout.json"
        try:
            path.write_text(json.dumps(layout.raw, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise MirageError("NVFP4 kernel layout is not finite JSON") from exc
        admitted = load_nvfp4_kernel_layout(path)
    if admitted != layout:
        raise MirageError("NVFP4 kernel layout object differs from normalized facts")
    return admitted


def deepseek_v41_nvfp4_prefill_workspace_bytes(layout) -> dict[str, int]:
    """Native chunk_layout NV backend (32768 rows, 16384 wave pairs).

    The attention and FFN phase regions alias. Each projection packs its own
    activation/scales inside the measured projection workspace; serial launches
    share that maximum, while BF16 gate/up/hidden staging remains concurrent.
    """
    layout = validate_nvfp4_layout(layout)
    base = deepseek_v41_prefill_workspace_bytes()
    rows, wave, intermediate = PREFILL_SUPER_CHUNK_ROWS, 16_384, 2304
    extra_input = rows * 5120 * 2
    staging = wave * intermediate * 2
    scratch = (rows * PREFILL_FFN_PER_ROW + PREFILL_FFN_FIXED
               + extra_input + 3 * staging + layout.scratch_bytes)
    scratch = (scratch + 255) // 256 * 256
    ffn = rows * 5120 * 4 + scratch
    phase = max(base["attention_scratch"], ffn)
    return {
        "alignment": 256,
        "super_chunk_rows": rows, "sub_chunk_rows": PREFILL_SUB_CHUNK_ROWS,
        "wave_pairs": wave,
        "per_row_arrays": base["per_row_arrays"],
        "attention_scratch": base["attention_scratch"],
        "ffn_y": rows * 5120 * 4,
        "legacy_ffn_per_row": PREFILL_FFN_PER_ROW,
        "legacy_ffn_fixed": PREFILL_FFN_FIXED,
        "nvfp4_bf16_input": extra_input,
        "nvfp4_gate_staging": staging, "nvfp4_up_staging": staging,
        "nvfp4_hidden_staging": staging,
        "nvfp4_projection_scratch": layout.scratch_bytes,
        "ffn_scratch": scratch, "ffn_y_and_scratch": ffn,
        "phase_region": phase,
        "workspace_bytes": base["per_row_arrays"] + phase,
    }


def deepseek_v41_memory_budget(
    plan: dict[str, object],
    *,
    tp_rank: int,
    model_index_sha256: str,
    plan_sha256: str,
    resident_pack_bytes: int,
    expert_block_count: int,
    slot_bytes: int,
    resident_device_copy: bool = True,
    side_slots: int = SIDE_SLOTS,
    side_positions: int = SIDE_POSITIONS,
    resident_states: int = 0,
    prefill_workspace: dict[str, int] | None = None,
    layer_blocks: int = STREAMING_RING_SLOTS,
    dspark_reserve_bytes: int = 0,
    stream_slots: int | None = None,
) -> dict[str, object]:
    """Rule H document for one rank Package (bound to its root and Plan).

    ``layer_blocks`` is the rank's expert blocks per layer: both the stream
    ring and the minimum cache hold one whole layer (EP2: 192 owned experts;
    TP2 column split: the halves of all 384; TP4 colsplit4: 384).
    ``dspark_reserve_bytes`` reserves the DSpark drafter (T-B) package; the
    term is always present at TP4 (0 by default) and at TP2 only when set.
    ``stream_slots`` (TP4 only) is the prefill streaming ring: one layer (384),
    two layers (768; S1, a paged pool: layer L+1 streams in while L computes)
    or 0 when the store holds every block (no ring is allocated); the minimum
    cache stays one layer either way.
    """
    world = _plan_world(plan)
    if type(layer_blocks) is not int or layer_blocks not in (
            (STREAMING_RING_SLOTS, 2 * STREAMING_RING_SLOTS) if world == 2 else (TP4_LAYER_BLOCKS,)):
        raise MirageError("DeepSeek Rule H layer blocks must be 192 (EP2) or 384 (column split)")
    if stream_slots is None:
        stream_slots = layer_blocks
    if type(stream_slots) is not int or stream_slots not in (
            (layer_blocks,) if world == 2 else (0, TP4_LAYER_BLOCKS, 2 * TP4_LAYER_BLOCKS)):
        raise MirageError("DeepSeek Rule H stream slots must be one layer (TP4: two layers, or 0 when fully "
                          "resident)")
    if type(dspark_reserve_bytes) is not int or not 0 <= dspark_reserve_bytes < 1 << 63:
        raise MirageError("DeepSeek Rule H DSpark reserve must be a non-negative integer")
    validation = validate_model_plan(plan)
    if (
        type(tp_rank) is not int
        or tp_rank not in range(world)
        or validation.max_sessions != 1
        or not validation.identity.graph_variant.endswith(f"-rank{tp_rank}")
    ):
        raise MirageError("DeepSeek Rule H budget requires a one-session rank Plan")
    engram_bytes = (ENGRAM_ROW_CACHE_BYTES if world == 2 else TP4_ENGRAM_ROW_CACHE_BYTES)[tp_rank]
    warmup_bytes = (RUNTIME_WARMUP_BYTES if world == 2 else TP4_RUNTIME_WARMUP_BYTES)[tp_rank]
    external = (EXTERNAL_BASELINE_BYTES if world == 2 else TP4_EXTERNAL_BASELINE_BYTES)[tp_rank]
    if (
        type(side_slots) is not int
        or not 0 <= side_slots <= MAX_SIDE_SLOTS
        or type(side_positions) is not int
        or side_positions <= 0
    ):
        raise MirageError("DeepSeek Rule H side slots are malformed")
    if type(resident_states) is not int or not 0 <= resident_states <= 8:
        raise MirageError("DeepSeek Rule H resident states must be an integer from 0 through 8")
    if resident_states and side_slots != 0:
        raise MirageError("DeepSeek Rule H resident states require explicit side_slots=0")
    side_positions = min(side_positions, validation.max_positions)
    terms = []
    if resident_device_copy:
        device = -(-(resident_pack_bytes + 2 * MIB) // MIB) * MIB
        terms += [
            budget_term(
                "resident_mapped_source",
                resident_pack_bytes,
                source="package",
                loader_ledger=True,
                steady_state=False,
                note="released right after device placement, before the Arena",
            ),
            budget_term(
                "resident_device_image",
                device,
                source="package",
                loader_ledger=True,
                note="round_up(resident + 2 MiB alignment slack, 1 MiB)",
            ),
        ]
    else:
        terms.append(
            budget_term(
                "resident_mapped",
                resident_pack_bytes,
                source="package",
                loader_ledger=True,
            )
        )
    prefill = deepseek_v41_prefill_workspace_bytes() if prefill_workspace is None else dict(prefill_workspace)
    if (not {"per_row_arrays", "phase_region"} <= set(prefill)
            or any(type(value) is not int or value < 0 for value in prefill.values())):
        raise MirageError("DeepSeek Rule H prefill workspace ledger is malformed")
    if resident_states:
        # Reuse the known-state classification; unknown persistent history must
        # never silently become shared scratch. Prefix parking is not budgeted.
        _parked_prefix(plan, validation.max_positions)
        buffer_payload = sum(
            (item["bytes"] + item["alignment"] - 1)
            * (resident_states if item["storage"] == "session-state"
               and not item["buffer_id"].endswith((".index_topk", ".candidates")) else 1)
            for item in plan["buffers"]
        )
        buffer_alignment = max(item["alignment"] for item in plan["buffers"])
        workspace_alignment = max(node["workspace_alignment"] for node in plan["nodes"])
        payload = (buffer_payload
                   + 2 * (validation.maximum_workspace_bytes + workspace_alignment - 1)
                   + 16 * MIB)
        alignment = (2 * (resident_states + 1) * (buffer_alignment - 1)
                     + 2 * (workspace_alignment - 1))
        terms += [
            budget_term(
                "runtime_state_bank", payload, source="plan", loader_ledger=True,
                note=f"{resident_states} resident states: sum((bytes + alignment - 1) "
                "x persistent multiplicity; shared scratch x 1) + 2 x (max node "
                "workspace + max workspace alignment - 1) + 16 MiB native metadata "
                "reserve (launch arrays, bank and optional side-fork records); "
                "computed admission ceiling, exact native payload admission required",
            ),
            budget_term(
                "runtime_state_bank_alignment", alignment, source="plan", loader_ledger=True,
                note="physical arena alignment bound: 2 x (states + 1) x "
                "(max buffer alignment - 1) + 2 x (max workspace alignment - 1)",
            ),
        ]
    else:
        terms += [
            budget_term(
                "plan_buffers_main_slot",
                validation.logical_buffer_bytes,
                source="plan",
                loader_ledger=True,
                note=f"session state at {validation.max_positions} positions "
                f"({validation.session_state_bytes} B) + C1 scratch/io",
            ),
            budget_term(
                "plan_node_workspace",
                validation.maximum_workspace_bytes,
                source="plan",
                loader_ledger=True,
                note="largest declared C1 node workspace",
            ),
        ]
    terms += [
        budget_term(
            "expert_page_table",
            expert_block_count * MODEL_PAGE_TABLE_ENTRY_BYTES_V1,
            source="package",
            loader_ledger=True,
        ),
        budget_term(
            "expert_store_scratch",
            EXPERT_STORE_SCRATCH_BYTES,
            source="declared",
            loader_ledger=True,
            note="owner ExpertStoreFactory host scratch (V3)",
        ),
        budget_term(
            "aux_slot_state",
            side_slots * _state_prefix_bytes(plan, side_positions),
            source="plan",
            loader_ledger=False,
            note=("resident state bank: no parked auxiliary prefixes" if resident_states else
                  f"{side_slots} side slots x parked state prefix at {side_positions} positions"),
        ),
        budget_term(
            "checkpoints",
            (RESIDENT_CHECKPOINTS * resident_states if resident_states else
             MAIN_CHECKPOINTS + SIDE_CHECKPOINTS * side_slots) * _checkpoint_bytes(plan),
            source="plan",
            loader_ledger=False,
            note=(f"{RESIDENT_CHECKPOINTS} per resident state x {resident_states} (KV2: every bank "
                  "alike): checkpoints of (40 window rings + compressor tails)"
                  if resident_states else
                  f"{MAIN_CHECKPOINTS} main + {SIDE_CHECKPOINTS} x {side_slots} side "
                  "checkpoints of (40 window rings + compressor tails)"),
        ),
        budget_term(
            "swap_scratch",
            _swap_scratch_bytes(plan, side_positions) if side_slots else 0,
            source="plan",
            loader_ledger=False,
            note="slot switch scratch: the largest single parked buffer prefix",
        ),
        budget_term(
            "prefill_workspace",
            prefill["per_row_arrays"] + prefill["phase_region"],
            source="declared",
            loader_ledger=False,
            note="V8 WorkspaceModel: "
            + ", ".join(f"{key} {value}" for key, value in prefill.items()),
        ),
        budget_term(
            "engram_row_cache",
            engram_bytes,
            source="declared",
            loader_ledger=True,
            note=(
                "EngramRowService upper bound, both tables (V9), declared as "
                "ModelArtifactFactory.additional_allocation_bytes"
                if tp_rank == 0
                else ("no Engram row service on rank 1 (P1)" if world == 2 else
                      f"no Engram row service on rank {tp_rank} (TP4: rank 0 broadcasts rows)")
            ),
        ),
        budget_term(
            "expert_store_metadata",
            EXPERT_STORE_METADATA_BYTES,
            source="declared",
            loader_ledger=True,
            note="Expert store tables and io_uring rings (V7)",
        ),
        budget_term(
            "cuda_context_collectives",
            CUDA_CONTEXT_BYTES,
            source="declared",
            loader_ledger=False,
            note="CUDA context, cuBLAS 32 MiB, NCCL/RDMA, pinned staging, heaps",
        ),
        budget_term(
            "runtime_warmup",
            warmup_bytes,
            source="measured",
            loader_ledger=False,
            note=RUNTIME_WARMUP_NOTE if world == 2 else
            RUNTIME_WARMUP_NOTE + "; TP4: the TP2 value, declared until measured with 4 ranks",
        ),
    ]
    if world == 4 or dspark_reserve_bytes:
        terms.append(budget_term(
            "dspark_drafter_reserve", dspark_reserve_bytes, source="declared", loader_ledger=False,
            note="DSpark drafter (T-B, M5): the dspark package's resident device image + its "
            "384-block colsplit4 Expert arena (no stream ring) + page table + the drafter "
            "ModelRuntime's resident state bank (per-slot rings x resident states, 2 x max node "
            "workspace, 16 MiB metadata) + the target's main_hidden export (128 x 15360 BF16) + "
            "an explicit scratch margin; deepseek_v41_dspark_plan.deepseek_v41_dspark_reserve_bytes"))
    budget = {
        "schema_version": 1,
        "kind": MEMORY_BUDGET_KIND_V1,
        "model_index_sha256": model_index_sha256,
        "plan_sha256": plan_sha256,
        "tp_rank": tp_rank,
        "slot_bytes": slot_bytes,
        "minimum_slots": layer_blocks,
        "maximum_slots": expert_block_count,
        "stream_slots": stream_slots,
        "external_baseline_bytes": external,
        "os_floor_bytes": OS_FLOOR_BYTES,
        "terms": terms,
    }
    return validate_memory_budget(budget)
