#pragma once
// V4 learned Router selection, one thread per Expert. Bit-identical to the
// former single-lane insertion sort: descending selection score, lower Expert
// ID first on equal scores, NaN and -inf never selected. Normalization keeps
// the former warp-shuffle summation order ((s0+s4)+s2)+((s1+s5)+s3).
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>

namespace mirage::backends::deepseek_v4_ffn {
namespace {
constexpr int learned_route_experts = 256;
constexpr int learned_route_top_k = 6;
constexpr float learned_route_scale = 1.5F;

// Launch as exactly one block of learned_route_experts threads.
__global__ void __launch_bounds__(learned_route_experts)
learned_route(const float* logits, const float* bias, float* scores,
              float* selection_scores, std::int32_t* ids, float* weights) {
  __shared__ float keys[learned_route_experts];
  __shared__ float values[learned_route_experts];
  __shared__ int selected_ids[learned_route_top_k];
  const int expert = static_cast<int>(threadIdx.x);
  const float x = logits[expert];
  const float score = sqrtf(x > 20.0F ? x : log1pf(expf(x)));
  const float selected = score + bias[expert];
  scores[expert] = score;
  selection_scores[expert] = selected;
  // The former -inf sentinel admitted only scores that compare greater than it.
  const bool eligible = selected > -CUDART_INF_F;
  keys[expert] = eligible ? selected : -CUDART_INF_F;
  values[expert] = score;
  if (expert < learned_route_top_k) selected_ids[expert] = -1;
  __syncthreads();
  if (eligible) {
    // Unique rank under (score descending, Expert ID ascending).
    int rank = 0;
#pragma unroll 16
    for (int other = 0; other < learned_route_experts; ++other) {
      const float key = keys[other];
      rank += key > selected || (key == selected && other < expert);
    }
    if (rank < learned_route_top_k) selected_ids[rank] = expert;
  }
  __syncthreads();
  if (expert >= 32) return;
  const int lane = expert;
  const int id = lane < learned_route_top_k ? selected_ids[lane] : -1;
  // A missing ID fails downstream route validation; never read outside the row.
  float total = id >= 0 ? values[id] : 0.0F;
  for (int offset = 16; offset > 0; offset >>= 1)
    total += __shfl_down_sync(0xffffffffU, total, offset);
  total = __shfl_sync(0xffffffffU, total, 0);
  if (lane < learned_route_top_k) {
    ids[lane] = id;
    weights[lane] = id >= 0 ? values[id] / (total + 1.0e-20F) * learned_route_scale
                            : 0.0F;
  }
}
}  // namespace
}  // namespace mirage::backends::deepseek_v4_ffn
