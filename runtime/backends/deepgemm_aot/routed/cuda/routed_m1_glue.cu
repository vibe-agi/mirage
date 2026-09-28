// SPDX-License-Identifier: Apache-2.0
//
// Clean-room CUDA implementation of the fixed one-token glue surrounding two
// pinned DeepGEMM normal-NT projections. Semantic references (not copied
// source) are vLLM revision 487ecf187d3dfe74d2cf6119a92881dba403c219:
//   - csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu
//   - vllm/model_executor/layers/quantization/utils/fp8_utils.py
//   - vllm/model_executor/layers/fused_moe/deep_gemm_utils.py
// The offline bundle preserves vLLM's Apache-2.0 license and exact file hashes.

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kGroupSize = 128;
constexpr int kGroupsPerPack = 4;
constexpr int kAlignedRows = 4;
constexpr int kHiddenSize = 6'144;
constexpr int kIntermediateSize = 2'048;
constexpr int kTopK = 8;
constexpr float kFp8Maximum = 448.0F;

__device__ __forceinline__ float reduce_max_group16(float value) {
  const unsigned mask =
      threadIdx.x % 32 >= 16 ? 0xffff0000U : 0x0000ffffU;
  value = fmaxf(value, __shfl_xor_sync(mask, value, 8));
  value = fmaxf(value, __shfl_xor_sync(mask, value, 4));
  value = fmaxf(value, __shfl_xor_sync(mask, value, 2));
  value = fmaxf(value, __shfl_xor_sync(mask, value, 1));
  return value;
}

__device__ __forceinline__ int scale_exponent(const float absolute_maximum) {
  const float scale_raw =
      fmaxf(absolute_maximum * (1.0F / kFp8Maximum), 1.0e-10F);
  return static_cast<int>(ceilf(log2f(scale_raw)));
}

__device__ __forceinline__ std::uint8_t encoded_scale(const int exponent) {
  const int biased = exponent + 127;
  return static_cast<std::uint8_t>(biased < 0 ? 0 : (biased > 255 ? 255 : biased));
}

__device__ __forceinline__ float scale_value(const int exponent) {
  return exp2f(static_cast<float>(exponent));
}

__device__ __forceinline__ float clamp_fp8(const float value) {
  return fminf(fmaxf(value, -kFp8Maximum), kFp8Maximum);
}

__device__ __forceinline__ std::uint32_t pack_scales(
    const std::uint8_t* exponents, const int first) {
  return static_cast<std::uint32_t>(exponents[first]) |
         (static_cast<std::uint32_t>(exponents[first + 1]) << 8U) |
         (static_cast<std::uint32_t>(exponents[first + 2]) << 16U) |
         (static_cast<std::uint32_t>(exponents[first + 3]) << 24U);
}

}  // namespace

// Fixed input shape: BF16 [1,6144] -> E4M3 [1,6144] plus packed UE8M0
// [1,12], element strides [1,4]. Three CTAs each process 16 groups; each
// 16-lane logical group caches exactly 128 BF16 elements before quantizing.
extern "C" __global__ void mirage_deepgemm_aot_quantize_hidden_m1(
    const __nv_bfloat16* __restrict__ input,
    __nv_fp8_e4m3* __restrict__ output,
    std::uint32_t* __restrict__ output_scales) {
  constexpr int kGroupsPerBlock = 16;
  constexpr int kThreadsPerGroup = 16;
  __shared__ __align__(16) __nv_bfloat16 cached[kGroupsPerBlock * kGroupSize];
  __shared__ float scales[kGroupsPerBlock];
  __shared__ std::uint8_t exponents[kGroupsPerBlock];

  const int local_group = static_cast<int>(threadIdx.x) / kThreadsPerGroup;
  const int lane = static_cast<int>(threadIdx.x) % kThreadsPerGroup;
  const int global_group =
      static_cast<int>(blockIdx.x) * kGroupsPerBlock + local_group;
  const int group_offset = global_group * kGroupSize;
  const int shared_offset = local_group * kGroupSize;
  float local_maximum = 1.0e-10F;
  for (int index = lane; index < kGroupSize; index += kThreadsPerGroup) {
    const __nv_bfloat16 value = input[group_offset + index];
    cached[shared_offset + index] = value;
    local_maximum =
        fmaxf(local_maximum, fabsf(__bfloat162float(value)));
  }
  local_maximum = reduce_max_group16(local_maximum);
  if (lane == 0) {
    // Pinned vLLM's register-resident native input quantizer computes the
    // ceil-log2 UE8M0 byte by inspecting the positive FP32 exponent/mantissa.
    // Preserve that path rather than substituting the Triton glue formula.
    const float raw_scale = fmaxf(local_maximum / kFp8Maximum, 1.0e-10F);
    const std::uint32_t bits = __float_as_uint(raw_scale);
    const std::uint32_t exponent_bits = (bits >> 23U) & 0xffU;
    const std::uint32_t mantissa_bits = bits & 0x7fffffU;
    const auto scale_byte = static_cast<std::uint8_t>(
        exponent_bits + (mantissa_bits != 0U ? 1U : 0U));
    exponents[local_group] = scale_byte;
    scales[local_group] =
        __uint_as_float(static_cast<std::uint32_t>(scale_byte) << 23U);
  }
  __syncthreads();

  const float scale = scales[local_group];
  const float reciprocal = 1.0F / scale;
  for (int index = lane; index < kGroupSize; index += kThreadsPerGroup) {
    const float value = __bfloat162float(cached[shared_offset + index]);
    output[group_offset + index] =
        __nv_fp8_e4m3(clamp_fp8(value * reciprocal));
  }
  __syncthreads();

  if (threadIdx.x < kGroupsPerBlock / kGroupsPerPack) {
    const int local_pack = static_cast<int>(threadIdx.x);
    const int global_pack =
        static_cast<int>(blockIdx.x) * (kGroupsPerBlock / kGroupsPerPack) +
        local_pack;
    const int word = global_pack * kAlignedRows;
    output_scales[word] =
        pack_scales(exponents, local_pack * kGroupsPerPack);
    output_scales[word + 1] = 0;
    output_scales[word + 2] = 0;
    output_scales[word + 3] = 0;
  }
}

// Fixed input shape: BF16 [1,4096] (gate[2048], up[2048]) -> E4M3
// [1,2048] plus packed UE8M0 [1,4], element strides [1,4]. The explicit
// BF16 round before quantization is part of the pinned vLLM contract.
extern "C" __global__ void mirage_deepgemm_aot_swiglu_quantize_m1(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_fp8_e4m3* __restrict__ output,
    std::uint32_t* __restrict__ output_scales) {
  constexpr int kGroupsPerBlock = 8;
  constexpr int kThreadsPerGroup = 16;
  __shared__ __align__(16) __nv_bfloat16 cached[kGroupsPerBlock * kGroupSize];
  __shared__ float scales[kGroupsPerBlock];
  __shared__ std::uint8_t exponents[kGroupsPerBlock];

  const int local_group = static_cast<int>(threadIdx.x) / kThreadsPerGroup;
  const int lane = static_cast<int>(threadIdx.x) % kThreadsPerGroup;
  const int global_group =
      static_cast<int>(blockIdx.x) * kGroupsPerBlock + local_group;
  const int group_offset = global_group * kGroupSize;
  const int shared_offset = local_group * kGroupSize;
  float local_maximum = 1.0e-10F;
  for (int index = lane; index < kGroupSize; index += kThreadsPerGroup) {
    const int activation_index = group_offset + index;
    const float gate = __bfloat162float(gate_up[activation_index]);
    const float up =
        __bfloat162float(gate_up[kIntermediateSize + activation_index]);
    const float silu = gate / (1.0F + expf(-gate));
    const __nv_bfloat16 rounded = __float2bfloat16_rn(up * silu);
    cached[shared_offset + index] = rounded;
    local_maximum =
        fmaxf(local_maximum, fabsf(__bfloat162float(rounded)));
  }
  local_maximum = reduce_max_group16(local_maximum);
  if (lane == 0) {
    const int exponent = scale_exponent(local_maximum);
    scales[local_group] = scale_value(exponent);
    exponents[local_group] = encoded_scale(exponent);
  }
  __syncthreads();

  const float scale = scales[local_group];
  for (int index = lane; index < kGroupSize; index += kThreadsPerGroup) {
    const float value = __bfloat162float(cached[shared_offset + index]);
    output[group_offset + index] = __nv_fp8_e4m3(clamp_fp8(value / scale));
  }
  __syncthreads();

  if (threadIdx.x < kGroupsPerBlock / kGroupsPerPack) {
    const int local_pack = static_cast<int>(threadIdx.x);
    const int global_pack =
        static_cast<int>(blockIdx.x) * (kGroupsPerBlock / kGroupsPerPack) +
        local_pack;
    const int word = global_pack * kAlignedRows;
    output_scales[word] =
        pack_scales(exponents, local_pack * kGroupsPerPack);
    output_scales[word + 1] = 0;
    output_scales[word + 2] = 0;
    output_scales[word + 3] = 0;
  }
}

// route_outputs is route-major BF16 [8,6144]. Each element accumulates routes
// in their public ABI order in FP32 and performs exactly one final BF16 round.
extern "C" __global__ void mirage_deepgemm_aot_weighted_reduce_m1(
    const __nv_bfloat16* __restrict__ route_outputs,
    const float* __restrict__ route_weights,
    __nv_bfloat16* __restrict__ output) {
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  for (int column = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
       column < kHiddenSize; column += stride) {
    float accumulator = 0.0F;
#pragma unroll
    for (int route = 0; route < kTopK; ++route) {
      accumulator = fmaf(
          __bfloat162float(route_outputs[route * kHiddenSize + column]),
          route_weights[route], accumulator);
    }
    output[column] = __float2bfloat16_rn(accumulator);
  }
}
