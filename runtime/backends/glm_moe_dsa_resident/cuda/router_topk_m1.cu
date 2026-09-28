/*
 * Copyright (c) 2025, The vLLM team.
 * SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION &
 * AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room fixed-shape translation of the pinned vLLM grouped Top-K
 * semantics. It retains the upstream accurate-sigmoid formula, finite-value
 * policy, smaller-ID tie break, selection-only correction bias, unbiased
 * weights, normalization, and scaling. See PROVENANCE.md.
 */

#include "cuda_dispatch.hpp"
#include "mirage/backends/glm_moe_dsa_resident/contract.hpp"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {

namespace cg = cooperative_groups;
constexpr int kThreads = static_cast<int>(routed_expert_count);
constexpr int kTopK = static_cast<int>(routed_top_k);
constexpr float kInvalid = -std::numeric_limits<float>::infinity();
constexpr std::int32_t kInvalidExpertId =
    std::numeric_limits<std::int32_t>::max();

__device__ __forceinline__ float sigmoid_accurate(const float value) {
  return 0.5F * tanhf(0.5F * value) + 0.5F;
}

__device__ __forceinline__ bool better(const float candidate,
                                        const int candidate_id,
                                        const float incumbent,
                                        const int incumbent_id) {
  return candidate > incumbent ||
         (candidate == incumbent && candidate_id < incumbent_id);
}

__global__ __launch_bounds__(kThreads, 1) void router_topk_m1(
    const float* logits, const float* correction_bias, std::int32_t* route_ids,
    float* route_weights) {
  __shared__ float unbiased[routed_expert_count];
  __shared__ float selection[routed_expert_count];
  __shared__ float selected_scores[routed_top_k];
  __shared__ std::int32_t selected_ids[routed_top_k];

  const int expert = static_cast<int>(threadIdx.x);
  const float logit = logits[expert];
  const float bias = correction_bias[expert];
  float raw = 0.0F;
  float biased = kInvalid;
  if (isfinite(logit) && isfinite(bias)) {
    raw = sigmoid_accurate(logit);
    biased = raw + bias;
    biased = biased == 0.0F ? 0.0F : biased;
  }
  unbiased[expert] = raw;
  selection[expert] = biased;
  __syncthreads();

  if (expert == 0) {
#pragma unroll
    for (int slot = 0; slot < kTopK; ++slot) {
      selected_scores[slot] = kInvalid;
      selected_ids[slot] = kInvalidExpertId;
    }
    for (int candidate_id = 0;
         candidate_id < static_cast<int>(routed_expert_count);
         ++candidate_id) {
      const float candidate = selection[candidate_id];
      int position = 0;
      while (position < kTopK &&
             !better(candidate, candidate_id, selected_scores[position],
                     selected_ids[position])) {
        ++position;
      }
      if (position == kTopK) continue;
      for (int slot = kTopK - 1; slot > position; --slot) {
        selected_scores[slot] = selected_scores[slot - 1];
        selected_ids[slot] = selected_ids[slot - 1];
      }
      selected_scores[position] = candidate;
      selected_ids[position] = candidate_id;
    }
  }
  __syncthreads();

  if (expert >= 32) return;
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  const bool selected = expert < kTopK && selected_scores[expert] != kInvalid;
  const float selected_unbiased =
      selected ? unbiased[selected_ids[expert]] : 0.0F;
  const unsigned selected_mask = __ballot_sync(0xffffffffU, selected);
  const float sum = cg::reduce(warp, selected_unbiased, cg::plus<float>{});
  if (expert < kTopK) {
    float output = 0.0F;
    if (selected_mask == 0U) {
      output = 1.0F / static_cast<float>(kTopK);
    } else if (selected) {
      output = selected_unbiased *
               (routed_scaling_factor / (sum + 1.0e-20F));
    }
    route_ids[expert] = selected_ids[expert];
    route_weights[expert] = output;
  }
}

}  // namespace

KernelStatusV1 prepare_router_topk_m1_cuda() noexcept {
  cudaFuncAttributes attributes{};
  return cudaFuncGetAttributes(&attributes, router_topk_m1) == cudaSuccess
             ? KernelStatusV1::success
             : KernelStatusV1::launch_failure;
}

KernelStatusV1 launch_router_topk_m1_cuda(
    const ResidentLaunchV1& launch) noexcept {
  const auto stream = reinterpret_cast<cudaStream_t>(launch.stream);
  router_topk_m1<<<1, kThreads, 0, stream>>>(
      static_cast<const float*>(launch.inputs[0]),
      static_cast<const float*>(launch.resident_operands[0]),
      static_cast<std::int32_t*>(launch.outputs[0]),
      static_cast<float*>(launch.outputs[1]));
  return cudaGetLastError() == cudaSuccess ? KernelStatusV1::success
                                           : KernelStatusV1::launch_failure;
}

}  // namespace mirage::backends::glm_moe_dsa_resident
