#pragma once
// Stages of the M-token (prefill) FFN side of DeepSeek-V4-Flash-0731 under the
// program's contract R (decode-equivalent; docs/plans/deepseek-v4-0731-prefill-ffn.md):
// row i of any M-row launch equals the frozen M = 1 decode result (M-v1) bit
// for bit. Per rank (TP2, packed shard r) and token, M-v1 computes
//   Router:  cuBLAS SGEMM at M = 1 (gemvx order), learned_route / hash_route;
//   routed:  checked_routes, the frozen B12X 0.15.3 W4A16 M = 1 fused MoE +
//            Top-K sum on the rank's packed I = 1024 shard;
//   shared:  the official stage-1 FP8 kernels on the rank's I half;
//   local = bf16(routed_r + shared_r);  y = bf16(local_0 + local_1) (NCCL BF16
//   all-reduce). The plain C entries are in prefill_ffn.hpp; this header
//   exposes the stages for the bit-exact gate (tests/prefill_ffn_test.cu).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mirage::backends::deepseek_v4_ffn::prefill {

inline constexpr int hidden = 4096;
inline constexpr int experts = 256;
inline constexpr int top_k = 6;
inline constexpr int shard_intermediate = 1024;  // one packed TP2 shard / shared half
inline constexpr int vocab = 129280;
inline constexpr int route_groups = experts * top_k;  // (Expert, route slot)
inline constexpr int twin_tile_rows = 32;             // pairs per routed twin CTA

// Routed twin tiles for `tokens` rows: every tile holds >= 1 pair and every
// (Expert, slot) group adds at most one partial tile.
constexpr int max_twin_tiles(int tokens) noexcept {
  const int pairs = tokens * top_k;
  const int bound = pairs / twin_tile_rows + route_groups;
  return pairs < bound ? pairs : bound;
}

// One packed TP2 shard of one layer as the decode path holds it
// (PackedTpLayer: b12x prepare_w4a16_fp4_e8m0_k32 layout, gate | up in fc1).
struct PackedShard {
  const std::uint32_t* w13{};       // [256][4096/16][2048/64 * 128]
  const std::uint8_t* w13_scale{};  // [256][4096/32][2048]
  const float* w13_global{};        // [256]
  const std::uint32_t* w2{};        // [256][1024/16][4096/64 * 128]
  const std::uint8_t* w2_scale{};   // [256][1024/32][4096]
  const float* w2_global{};         // [256]
};

// ---- Router (M = 1 order per row) ---------------------------------------------
// logits[M][256], every row in the order of the decode Router's cuBLAS SGEMM at
// M = 1 (gemvx, 32 lanes: lane t chains fma over k = t, t + 32, ... from +0,
// halving tree s[t] + s[t + w/2], y = fma(1, s, +0) + (+0)); x is the BF16 FFN
// input (widened exactly).
cudaError_t router_logits_rows(const float* weight, const __nv_bfloat16* x,
                               float* logits, int rows, cudaStream_t stream) noexcept;
// Per row exactly what the decode Router writes: learned_route.cuh (top-6 of
// sqrt(softplus) + bias, lower ID first on ties, NaN / -inf never selected, a
// missing ID as -1 with weight 0, weights s / (sum + 1e-20) * 1.5) and
// hash_route (tid2eid[token], weights s / sum * 1.5; traps on an invalid token,
// table row or score, as the decode does); sum = ((s0+s4)+s2)+((s1+s5)+s3).
cudaError_t select_learned(const float* logits, const float* bias, int rows,
                           std::int32_t* ids, float* weights, cudaStream_t stream) noexcept;
cudaError_t select_hash(const float* logits, const std::int64_t* table,
                        const std::int64_t* tokens, int rows, std::int32_t* ids,
                        float* weights, cudaStream_t stream) noexcept;
// checked_routes (b12x_glue.cu) per row: a row is valid when *status was 0 at
// launch (snapshot), its IDs are in [0, 256) and distinct and its weights
// finite; invalid rows get IDs 0..5 with weight 0 and set bit 0 of *status.
cudaError_t checked_routes(const std::int32_t* ids, const float* weights, int rows,
                           std::int32_t* safe_ids, float* safe_weights,
                           std::uint32_t* status, std::uint32_t* snapshot,
                           cudaStream_t stream) noexcept;

// ---- Routed Experts: per-row twin of the frozen B12X M = 1 instance ------------
// Pair p = token * 6 + slot (B12X's route row). Pairs are grouped by
// (Expert, slot) g = expert * 6 + slot: sorted_pairs lists the groups in
// ascending g, tiles[i] = {g, first sorted index, rows <= 32, 0}.
struct RoutedGroups {
  std::int32_t* counts{};        // [1536]
  std::int32_t* cursors{};       // [1536]
  std::int32_t* sorted_pairs{};  // [M * 6]
  std::int32_t* tiles{};         // [max_twin_tiles(M)][4]
  std::int32_t* tile_count{};    // [1]
};
cudaError_t group_routes(const std::int32_t* ids, int rows, const RoutedGroups& groups,
                         cudaStream_t stream) noexcept;
// fc1[p][2048] (gate | up) = the B12X fc1 of pair p: B12X's split-K stripes of
// its (slot, N tile), BF16 HMMA m16n8k16 on FP4 x E8M0 -> BF16 weights, fold,
// reverse-k merge, bf16(acc * (w13_global * 2^119)).
cudaError_t routed_fc1(const PackedShard& shard, const RoutedGroups& groups,
                       const __nv_bfloat16* x, int rows, __nv_bfloat16* fc1,
                       cudaStream_t stream) noexcept;
// activated[p][1024] = bf16(bf16(silu(min(g, 10))) * bf16(clamp(u, -10, 10))),
// B12X's fast-math SiLU (ex2.approx, IEEE divide).
cudaError_t routed_activation(const __nv_bfloat16* fc1, int rows, __nv_bfloat16* activated,
                              cudaStream_t stream) noexcept;
// fc2[p][4096] = bf16(acc) * bf16_satfinite(w_p * (w2_global * 2^119)) (BF16).
cudaError_t routed_fc2(const PackedShard& shard, const RoutedGroups& groups,
                       const __nv_bfloat16* activated, const float* route_weights,
                       int rows, __nv_bfloat16* fc2, cudaStream_t stream) noexcept;
// B12X Top-K sum (acc = 0, += fc2 of slots 0..5, BF16) of every token into out:
// BF16 rows, FP32 rows (the decode's exact widening) when fp32_out, or with
// shared non-null (BF16 only) the local combine bf16(sum + shared).
cudaError_t routed_sum(const __nv_bfloat16* fc2, const __nv_bfloat16* shared, int rows,
                       void* out, bool fp32_out, cudaStream_t stream) noexcept;
// ffn_add_shared_bf16 per row: out = bf16(routed + shared).
cudaError_t add_shared_rows(const __nv_bfloat16* routed, const __nv_bfloat16* shared,
                            int rows, __nv_bfloat16* out, cudaStream_t stream) noexcept;

// ---- Shared Expert half (official stage-1 FP8 kernels, row-invariant) ----------
// act_quant (TileLang act_quant_kernel, block 128) of x[M][columns].
cudaError_t act_quant_rows(const __nv_bfloat16* x, int rows, int columns,
                           std::uint8_t* fp8, std::uint8_t* scales,
                           cudaStream_t stream) noexcept;
// Glue SwiGLU of gate_up[M][2 * columns] (gate | up), then act_quant.
cudaError_t swiglu_quant_rows(const __nv_bfloat16* gate_up, int rows, int columns,
                              std::uint8_t* fp8, std::uint8_t* scales,
                              cudaStream_t stream) noexcept;

}  // namespace mirage::backends::deepseek_v4_ffn::prefill
