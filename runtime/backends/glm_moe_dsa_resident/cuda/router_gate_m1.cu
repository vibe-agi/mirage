/*
 * Adapted from SGLang's sgl-kernel implementation, which was adapted from
 * NVIDIA TensorRT-LLM's dsv3RouterGemm.cu.
 * Copyright (c) 2019-2023, NVIDIA CORPORATION. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Mirage narrow M=1 adaptation of vLLM's dsv3_router_gemm_bf16_out.cu at
 * revision 487ecf187d3dfe74d2cf6119a92881dba403c219. The Torch entry,
 * runtime shape dispatch, and unused instantiations were removed. See
 * PROVENANCE.md for source URLs, hashes, and the modification record.
 */

#include "cuda_dispatch.hpp"
#include "mirage/backends/glm_moe_dsa_resident/contract.hpp"

#include <cuda_bf16.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {

constexpr int kThreads = 128;
constexpr int kVectorElements = 8;
constexpr int kWarps = kThreads / 32;
constexpr int kElementsPerIteration = kThreads * kVectorElements;
constexpr int kIterations = static_cast<int>(hidden_size) / kElementsPerIteration;

static_assert(hidden_size % kElementsPerIteration == 0);

__device__ __forceinline__ void unpack_bf16x8(const uint4 value,
                                               float* output) {
  const auto* values = reinterpret_cast<const __nv_bfloat16*>(&value);
#pragma unroll
  for (int index = 0; index < kVectorElements; ++index) {
    output[index] = __bfloat162float(values[index]);
  }
}

__global__ __launch_bounds__(kThreads, 1) void router_gate_bf16_m1(
    __nv_bfloat16* output, const __nv_bfloat16* input,
    const __nv_bfloat16* weight) {
  const int expert = static_cast<int>(blockIdx.x);
  const int thread = static_cast<int>(threadIdx.x);
  const int warp = thread / 32;
  const int lane = thread % 32;
  __shared__ float warp_sums[kWarps];
  float accumulator = 0.0F;
  const auto* expert_weight = weight + expert * hidden_size;

#pragma unroll
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    const int offset =
        iteration * kElementsPerIteration + thread * kVectorElements;
    const auto input_vector =
        *reinterpret_cast<const uint4*>(input + offset);
    const auto weight_vector =
        *reinterpret_cast<const uint4*>(expert_weight + offset);
    float input_values[kVectorElements];
    float weight_values[kVectorElements];
    unpack_bf16x8(input_vector, input_values);
    unpack_bf16x8(weight_vector, weight_values);
#pragma unroll
    for (int element = 0; element < kVectorElements; ++element) {
      accumulator += input_values[element] * weight_values[element];
    }
  }

#pragma unroll
  for (int delta = 16; delta > 0; delta /= 2) {
    accumulator += __shfl_xor_sync(0xffffffffU, accumulator, delta);
  }
  if (lane == 0) warp_sums[warp] = accumulator;
  __syncthreads();
  if (thread == 0) {
    float sum = 0.0F;
#pragma unroll
    for (int index = 0; index < kWarps; ++index) sum += warp_sums[index];
    output[expert] = __float2bfloat16(sum);
  }
}

// The public result is FP32 while the pinned fallback rounds through BF16.
// All 256 BF16 values are staged before any overlapping FP32 store, allowing
// the first half of the caller's FP32 result buffer to serve as the temporary.
__global__ __launch_bounds__(256, 1) void expand_gate_bf16_to_fp32(
    void* storage) {
  __shared__ __nv_bfloat16 values[routed_expert_count];
  const int index = static_cast<int>(threadIdx.x);
  auto* bf16 = static_cast<__nv_bfloat16*>(storage);
  values[index] = bf16[index];
  __syncthreads();
  static_cast<float*>(storage)[index] = __bfloat162float(values[index]);
}

}  // namespace

void* current_router_cuda_context() noexcept {
  CUcontext context{};
  return cuCtxGetCurrent(&context) == CUDA_SUCCESS ? context : nullptr;
}

KernelStatusV1 prepare_router_gate_m1_cuda() noexcept {
  cudaFuncAttributes attributes{};
  if (cudaFuncGetAttributes(&attributes, router_gate_bf16_m1) != cudaSuccess ||
      cudaFuncGetAttributes(&attributes, expand_gate_bf16_to_fp32) != cudaSuccess) {
    return KernelStatusV1::launch_failure;
  }
  return KernelStatusV1::success;
}

KernelStatusV1 launch_router_gate_m1_cuda(
    const ResidentLaunchV1& launch) noexcept {
  auto* output = static_cast<void*>(launch.outputs[0]);
  const auto* input = static_cast<const __nv_bfloat16*>(launch.inputs[0]);
  const auto* weight =
      static_cast<const __nv_bfloat16*>(launch.resident_operands[0]);
  const auto stream = reinterpret_cast<cudaStream_t>(launch.stream);
  router_gate_bf16_m1<<<routed_expert_count, kThreads, 0, stream>>>(
      static_cast<__nv_bfloat16*>(output), input, weight);
  if (cudaGetLastError() != cudaSuccess) return KernelStatusV1::launch_failure;
  expand_gate_bf16_to_fp32<<<1, routed_expert_count, 0, stream>>>(output);
  return cudaGetLastError() == cudaSuccess ? KernelStatusV1::success
                                           : KernelStatusV1::launch_failure;
}

}  // namespace mirage::backends::glm_moe_dsa_resident
