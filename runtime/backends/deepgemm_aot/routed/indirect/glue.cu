// SPDX-License-Identifier: Apache-2.0
// Group-indexing extension of routed/cuda/routed_m1_glue.cu. Arithmetic stays
// on the same pinned vLLM 487ecf187 BF16/FP8 E4M3/UE8M0 reference path.
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace {
constexpr int kGroupSize = 128;
constexpr int kRows = 512;
constexpr int kLocalRows = 64;
constexpr int kHidden = 6'144;
constexpr int kIntermediate = 2'048;
constexpr float kFp8Maximum = 448.0F;

__device__ __forceinline__ float reduce_max_group16(float value) {
  const unsigned mask =
      threadIdx.x % 32 >= 16 ? 0xffff0000U : 0x0000ffffU;
  value = fmaxf(value, __shfl_xor_sync(mask, value, 8));
  value = fmaxf(value, __shfl_xor_sync(mask, value, 4));
  value = fmaxf(value, __shfl_xor_sync(mask, value, 2));
  return fmaxf(value, __shfl_xor_sync(mask, value, 1));
}

__device__ __forceinline__ float clamp_fp8(float value) {
  return fminf(fmaxf(value, -kFp8Maximum), kFp8Maximum);
}

__device__ __forceinline__ std::uint32_t pack4(
    const std::uint8_t* values, int first) {
  return static_cast<std::uint32_t>(values[first]) |
         (static_cast<std::uint32_t>(values[first + 1]) << 8U) |
         (static_cast<std::uint32_t>(values[first + 2]) << 16U) |
         (static_cast<std::uint32_t>(values[first + 3]) << 24U);
}
}  // namespace

// grid=(3,active,1), block=(256,1,1). Only row ordinal*64 is live; all
// remaining physical rows were zeroed by the caller and stay padding.
extern "C" __global__ void mirage_glm_indirect_quantize(
    const __nv_bfloat16* input, __nv_fp8_e4m3* output,
    std::uint32_t* output_scales, int* indices, unsigned rows,
    unsigned active) {
  if (rows != kRows || active == 0 || active > 8 || blockIdx.y >= active) {
    if (threadIdx.x == 0) asm volatile("trap;");
    return;
  }
  constexpr int groups_per_block = 16;
  constexpr int threads_per_group = 16;
  __shared__ __align__(16) __nv_bfloat16 cached[groups_per_block * kGroupSize];
  __shared__ float scales[groups_per_block];
  __shared__ std::uint8_t exponents[groups_per_block];
  const int ordinal = static_cast<int>(blockIdx.y);
  const int row = ordinal * kLocalRows;
  if (blockIdx.x == 0 && threadIdx.x < kLocalRows)
    indices[row + threadIdx.x] = threadIdx.x == 0 ? ordinal : -1;
  const int local_group = static_cast<int>(threadIdx.x) / threads_per_group;
  const int lane = static_cast<int>(threadIdx.x) % threads_per_group;
  const int global_group = static_cast<int>(blockIdx.x) * groups_per_block + local_group;
  const int group_offset = global_group * kGroupSize;
  const int shared_offset = local_group * kGroupSize;
  float maximum = 1.0e-10F;
  for (int index = lane; index < kGroupSize; index += threads_per_group) {
    const auto value = input[group_offset + index];
    cached[shared_offset + index] = value;
    maximum = fmaxf(maximum, fabsf(__bfloat162float(value)));
  }
  maximum = reduce_max_group16(maximum);
  if (lane == 0) {
    const float raw = fmaxf(maximum / kFp8Maximum, 1.0e-10F);
    const std::uint32_t bits = __float_as_uint(raw);
    const auto exponent = static_cast<std::uint8_t>(
        ((bits >> 23U) & 0xffU) + ((bits & 0x7fffffU) != 0U));
    exponents[local_group] = exponent;
    scales[local_group] = __uint_as_float(static_cast<std::uint32_t>(exponent) << 23U);
  }
  __syncthreads();
  const float reciprocal = 1.0F / scales[local_group];
  for (int index = lane; index < kGroupSize; index += threads_per_group) {
    output[row * kHidden + group_offset + index] =
        __nv_fp8_e4m3(clamp_fp8(__bfloat162float(cached[shared_offset + index]) * reciprocal));
  }
  __syncthreads();
  if (threadIdx.x < groups_per_block / 4) {
    const int pack = static_cast<int>(blockIdx.x) * (groups_per_block / 4) +
                     static_cast<int>(threadIdx.x);
    output_scales[pack * rows + row] = pack4(exponents, threadIdx.x * 4);
  }
}

// grid=(2,active,1), block=(128,1,1). This is the direct M=1 kernel's exact
// 16-lane reduction/BF16-rounding order, addressed at each padded group row.
extern "C" __global__ void mirage_glm_indirect_swiglu(
    const __nv_bfloat16* gate_up, __nv_fp8_e4m3* output,
    std::uint32_t* output_scales, unsigned rows, unsigned active) {
  if (rows != kRows || active == 0 || active > 8 || blockIdx.y >= active) {
    if (threadIdx.x == 0) asm volatile("trap;");
    return;
  }
  constexpr int groups_per_block = 8;
  constexpr int threads_per_group = 16;
  __shared__ __align__(16) __nv_bfloat16 cached[groups_per_block * kGroupSize];
  __shared__ float scales[groups_per_block];
  __shared__ std::uint8_t exponents[groups_per_block];
  const int row = static_cast<int>(blockIdx.y) * kLocalRows;
  const int local_group = static_cast<int>(threadIdx.x) / threads_per_group;
  const int lane = static_cast<int>(threadIdx.x) % threads_per_group;
  const int global_group = static_cast<int>(blockIdx.x) * groups_per_block + local_group;
  const int group_offset = global_group * kGroupSize;
  const int shared_offset = local_group * kGroupSize;
  float maximum = 1.0e-10F;
  for (int index = lane; index < kGroupSize; index += threads_per_group) {
    const int column = group_offset + index;
    const float gate = __bfloat162float(gate_up[row * 4'096 + column]);
    const float up = __bfloat162float(gate_up[row * 4'096 + kIntermediate + column]);
    const auto rounded = __float2bfloat16_rn(up * (gate / (1.0F + expf(-gate))));
    cached[shared_offset + index] = rounded;
    maximum = fmaxf(maximum, fabsf(__bfloat162float(rounded)));
  }
  maximum = reduce_max_group16(maximum);
  if (lane == 0) {
    const int exponent = static_cast<int>(ceilf(log2f(
        fmaxf(maximum / kFp8Maximum, 1.0e-10F))));
    scales[local_group] = exp2f(static_cast<float>(exponent));
    exponents[local_group] = static_cast<std::uint8_t>(exponent + 127);
  }
  __syncthreads();
  for (int index = lane; index < kGroupSize; index += threads_per_group) {
    output[row * kIntermediate + group_offset + index] = __nv_fp8_e4m3(
        clamp_fp8(__bfloat162float(cached[shared_offset + index]) /
                  scales[local_group]));
  }
  __syncthreads();
  if (threadIdx.x < groups_per_block / 4) {
    const int pack = static_cast<int>(blockIdx.x) * (groups_per_block / 4) +
                     static_cast<int>(threadIdx.x);
    output_scales[pack * rows + row] = pack4(exponents, threadIdx.x * 4);
  }
}

extern "C" __global__ void mirage_glm_indirect_reduce(
    const __nv_bfloat16* route_rows, const float* weights,
    __nv_bfloat16* output, unsigned route_count, unsigned row_stride) {
  for (unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
       column < kHidden; column += gridDim.x * blockDim.x) {
    float accumulator = 0.0F;
    for (unsigned route = 0; route < route_count; ++route)
      accumulator = fmaf(__bfloat162float(route_rows[route * row_stride + column]),
                         weights[route], accumulator);
    output[column] = __float2bfloat16_rn(accumulator);
  }
}
