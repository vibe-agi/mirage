#pragma once
// The DSpark drafter's glue Resident Plugin (module M3b-glue, TP4 rank-local):
// the five small drafter nodes of the rank Plan
// (src/mirage/adapters/deepseek_v41_dspark_plan.py kernel_contracts()):
//   embedding      deepseek_v41.dspark_embedding.tp4_local.v1
//   window.main_proj deepseek_v41.dspark_main_proj.tp4_local.v1
//   layer.L.router deepseek_v41.router_sqrtsoftplus_top3.v1
//   markov.{0..4}  deepseek_v41.dspark_markov_step.tp4_local.v1
//   finish         deepseek_v41.dspark_confidence.v1
// A second ResidentKernelPluginV1 next to resident_plugin() (the registry binds
// by kernel id and the ModelRuntime groups nodes per binding), so the target's
// gated plugin.cpp is untouched: the drafter's nodes carry row counts 1 / 128 /
// 5 from their buffer shapes and ResidentLaunchV1::tokens is E (the valid rows
// of input.main_hidden), which only the main_proj node reads.
//
// create() takes the rank's ActivationInput (plugin.hpp): tensor_parallel_world
// 4, its rank, and the official collectives all_reduce_bf16 (embedding) and
// all_gather_fp32 (main_proj's BF16 row quarters as packed words, the Markov
// step's 8-byte (max, index) pairs), exactly as the tp4_local kernels of
// plugin.cpp learn their rank and gather. Kernels: cuda/dspark_glue_v41.cu.
#include "mirage/kernel_plugin.hpp"

#include <cstddef>

namespace mirage::backends::deepseek_v41_ffn {

inline constexpr char dspark_glue_plugin_id[] = "mirage.deepseek_v41.dspark_glue.resident.v1";
inline constexpr char dspark_embedding_kernel_id[] = "deepseek_v41.dspark_embedding.tp4_local.v1";
inline constexpr char dspark_main_proj_kernel_id[] = "deepseek_v41.dspark_main_proj.tp4_local.v1";
inline constexpr char dspark_router_kernel_id[] = "deepseek_v41.router_sqrtsoftplus_top3.v1";
inline constexpr char dspark_markov_kernel_id[] = "deepseek_v41.dspark_markov_step.tp4_local.v1";
inline constexpr char dspark_confidence_kernel_id[] = "deepseek_v41.dspark_confidence.v1";

// Pinned workspace bytes (the Plan's deepseek_v41_dspark_workspace_bytes must
// equal these; validate() rejects any other value). main_proj: act_quant of
// the 128 input rows (FP8 [128][15360] + UE8M0 [128][480]) and the gathered
// BF16 [4][128][1280] staging. Markov: 505 x 8 B (max, index) partials padded
// to 4,096 and the 4 x 8 B gather slots padded to 256.
inline constexpr std::size_t dspark_embedding_workspace_bytes = 0;
inline constexpr std::size_t dspark_main_proj_workspace_bytes = 128U * 15360U + 128U * 480U + 4U * 128U * 1280U * 2U;
inline constexpr std::size_t dspark_router_workspace_bytes = 0;
inline constexpr std::size_t dspark_markov_workspace_bytes = 4096U + 256U;
inline constexpr std::size_t dspark_confidence_workspace_bytes = 0;
static_assert(dspark_main_proj_workspace_bytes == 3'338'240U);

[[nodiscard]] const ResidentKernelPluginV1& dspark_glue_resident_plugin() noexcept;

}  // namespace mirage::backends::deepseek_v41_ffn
