// The TP4 group's fixed facts (docs/plans/deepseek-v41-tp4-dspark.md §2-§4):
// rank map, rank-local kernel ids, the routed-Expert format and the Rule H
// constants that admission (tp_group_target.cpp) and activation (v41_serve.cpp)
// check. Host-only: no CUDA or backend dependency.
//
// Expert format (integrator decision 2026-10-21): the official 1017 MXFP4
// blocks (fp4-e2m1-ue8m0-group32, W4A8 official arithmetic) cut into
// colsplit4 pieces (W1/W3 tiles 5/5/4/4, W2 1,280 rows per rank), no
// requantization. The ids below are that target; they are the one place to
// change if module M4 registers its kernel under other names.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace mirage::experiments::deepseek_v41::serve::tp4 {

inline constexpr std::uint32_t world = 4;
inline constexpr std::uint32_t layers = 40;
inline constexpr std::uint32_t experts = 384;
inline constexpr std::uint64_t expert_blocks = std::uint64_t{layers} * experts;  // 15,360
inline constexpr std::uint64_t stream_slots = experts;                            // one layer
// Demand slots: the decode's own, one per layer for the prepared device-routed
// Expert Windows (v41_serve.cpp OwnerStore::prepare_windows) and the verify-span
// Lease sets: prefill_bindings.cpp span_sets() = (demand_slots - windows) - 1,
// the -1 being the decode's own slot, so three pipelined span sets need 44 (M5).
inline constexpr std::uint64_t verify_span_sets = 3;
inline constexpr std::uint64_t demand_slots = 1 + layers + verify_span_sets;
inline constexpr std::uint64_t positions = 1'048'576;
// Resident 1,048,576-position banks (the cursor frontend's histories): three
// since M5 (four before), the fourth bank's memory re-budgeted to the DSpark
// drafter reserve below (deepseek_v41_tp_profile.py RESIDENT_STATES).
inline constexpr std::uint64_t resident_states = 3;
// The budget's dspark_drafter_reserve term, one value for every rank
// (deepseek_v41_tp_profile.py TP4_DSPARK_RESERVE_BYTES, derived by
// deepseek_v41_dspark_plan.deepseek_v41_dspark_reserve_bytes at 3 banks).
// M12: the drafter's own BF16 head quarter (+331 MB image) and the head's
// zero workspace (-51 MB bank); M5's value was 2,368,809,576.
inline constexpr std::string_view dspark_reserve_term = "dspark_drafter_reserve";
inline constexpr std::uint64_t dspark_reserve_bytes = 2'649'623'144;

// Ring order (cabling A-B-C-D); rank 2 has no cable to rank 0.
inline constexpr std::array<std::string_view, world> hosts{"spark-2a59", "spark-33bb", "spark-bc70",
                                                           "spark-c4e4"};

struct ExpertFormat final {
  std::string_view kernel_id, layout_id, quantization_id;
  std::uint64_t slot_bytes;
  std::array<std::uint64_t, world> useful_bytes;  // per rank (5/5/4/4 W1/W3 tiles)
};
// src/mirage/adapters/deepseek_v41_nvfp4_colsplit.py COLSPLIT4_MXFP4 (M2):
// w1, w1 scale, w2, w2 scale, w3, w3 scale back to back, 4 KiB slot.
inline constexpr ExpertFormat mxfp4_colsplit4{
    "deepseek_v41.fp4_routed_expert.colsplit4.v1", "mirage.mxfp4.sm121.colsplit4.v1",
    "fp4-e2m1-ue8m0-group32-v1", 5'050'368, {5'048'320, 5'048'320, 4'352'000, 4'352'000}};
inline constexpr const ExpertFormat& expert_format = mxfp4_colsplit4;

inline constexpr std::string_view architecture_profile = "deepseek-v41-flash-1017-mxfp4-sm121a-v1";
inline constexpr std::string_view model_id = "deepseek-ai/DeepSeek-V4.1-Flash-1017";
inline constexpr std::string_view source_revision = "1bae0e1088993b9b82de08f59de5be5a34e42170";
inline constexpr std::string_view graph_variant_prefix = "deepseek-v41-flash-1017-text-decode-tp4-rank";
// Module A2: rank r of stage s of a P-stage pipeline of TP4 groups (by
// analogy with TP2 x PP2's "...-tp2-pp2-stage{s}-rank{r}").
inline std::string stage_graph_variant(std::uint32_t stages, std::uint32_t stage, std::uint32_t rank) {
  return "deepseek-v41-flash-1017-text-decode-tp4-pp" + std::to_string(stages) + "-stage" + std::to_string(stage) +
         "-rank" + std::to_string(rank);
}

// Rank-local kernels of the TP4 Plan (deepseek_v41_plan.py, module M2/M3).
inline constexpr std::array<std::string_view, 4> attention_kernels{
    "deepseek_v41.attention.window.tp4_local_h16x1.v2",
    "deepseek_v41.attention.full.tp4_local_h16x1_index32.v2",
    "deepseek_v41.attention.reindex.tp4_local_h16x1_index32.v2",
    "deepseek_v41.attention.reuse.tp4_local_h16x1.v2"};
inline constexpr std::string_view embedding_kernel = "deepseek_v41.embedding.tp4_local.v1";
inline constexpr std::string_view lm_head_kernel = "deepseek_v41.lm_head.tp4_local.v2";
inline constexpr std::string_view engram_kernel = "deepseek_v41.engram_streamed.tp4_local.v1";

// Rule H: MemAvailable >= 16 GiB on every host (8 GiB OS floor + 8 GiB
// additional host reserve); nothing is allocated after activation.
inline constexpr std::uint64_t gib = std::uint64_t{1} << 30;
inline constexpr std::uint64_t os_floor_bytes = 8 * gib;
inline constexpr std::uint64_t additional_host_reserve_bytes = 8 * gib;
inline constexpr std::uint64_t mem_available_floor_bytes = os_floor_bytes + additional_host_reserve_bytes;
// Rank 0 also runs the frontend (3 GB external baseline) and the Engram row
// service; the other ranks declare 2 GB.
inline constexpr std::array<std::uint64_t, world> external_baseline_bytes{3'000'000'000, 2'000'000'000,
                                                                          2'000'000'000, 2'000'000'000};
inline constexpr std::uint64_t engram_row_cache_bytes = 1'071'378'432;
// R4 staging of the world-4 collective (tp2_serving::SpmdCollective::
// staging_bytes(): world x spmd_reduce_chunk_bytes), allocated before
// activation and part of the budget's cuda_context_collectives term.
inline constexpr std::uint64_t r4_chunk_bytes = std::uint64_t{8} << 20;
inline constexpr std::uint64_t r4_staging_bytes = world * r4_chunk_bytes;
inline constexpr std::string_view collectives_term = "cuda_context_collectives";

}  // namespace mirage::experiments::deepseek_v41::serve::tp4
