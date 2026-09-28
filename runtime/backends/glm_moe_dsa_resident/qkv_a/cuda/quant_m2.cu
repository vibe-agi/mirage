// SPDX-License-Identifier: Apache-2.0
// Fixed M=2 form of Mirage's qualified packed-E8M0 input quantizer.
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace {

constexpr int kTokens = 2;
constexpr int kHidden = 6'144;
constexpr int kGroup = 128;
constexpr int kGroupsPerBlock = 16;
constexpr int kLanes = 16;
constexpr int kScaleRows = 4;

}  // namespace

extern "C" __global__ void mirage_glm_shared_quantize_hidden_m2(
    const __nv_bfloat16* input, __nv_fp8_e4m3* output,
    std::uint32_t* output_scales) {
  const int row = static_cast<int>(blockIdx.y);
  if (row >= kTokens) {
    if (threadIdx.x < 4) {
      const int column = static_cast<int>(blockIdx.x) * 4 +
                         static_cast<int>(threadIdx.x);
      output_scales[column * kScaleRows + row] = 0;
    }
    return;
  }

  __shared__ __nv_bfloat16 cached[kGroupsPerBlock * kGroup];
  __shared__ float reciprocal[kGroupsPerBlock];
  __shared__ std::uint8_t exponents[kGroupsPerBlock];
  const int group = static_cast<int>(threadIdx.x) / kLanes;
  const int lane = static_cast<int>(threadIdx.x) % kLanes;
  const int first = row * kHidden +
                    (static_cast<int>(blockIdx.x) * kGroupsPerBlock + group) *
                        kGroup;
  float absolute_maximum = 1.0e-10F;
  for (int index = lane; index < kGroup; index += kLanes) {
    const auto value = input[first + index];
    cached[group * kGroup + index] = value;
    absolute_maximum =
        fmaxf(absolute_maximum, fabsf(__bfloat162float(value)));
  }
  const unsigned mask =
      (threadIdx.x & 16U) != 0 ? 0xffff0000U : 0x0000ffffU;
#pragma unroll
  for (int offset = 8; offset != 0; offset /= 2) {
    absolute_maximum = fmaxf(
        absolute_maximum,
        __shfl_xor_sync(mask, absolute_maximum, offset));
  }
  if (lane == 0) {
    const float raw = fmaxf(absolute_maximum / 448.0F, 1.0e-10F);
    const auto bits = __float_as_uint(raw);
    const auto exponent = static_cast<std::uint8_t>(
        ((bits >> 23U) & 0xffU) +
        ((bits & 0x7fffffU) != 0U ? 1U : 0U));
    exponents[group] = exponent;
    reciprocal[group] =
        1.0F /
        __uint_as_float(static_cast<std::uint32_t>(exponent) << 23U);
  }
  __syncthreads();
  for (int index = lane; index < kGroup; index += kLanes) {
    const float value =
        __bfloat162float(cached[group * kGroup + index]) * reciprocal[group];
    output[first + index] =
        __nv_fp8_e4m3(fminf(fmaxf(value, -448.0F), 448.0F));
  }
  if (threadIdx.x < 4) {
    const int pack = static_cast<int>(threadIdx.x);
    const int exponent = pack * 4;
    const int column = static_cast<int>(blockIdx.x) * 4 + pack;
    output_scales[column * kScaleRows + row] =
        static_cast<std::uint32_t>(exponents[exponent]) |
        (static_cast<std::uint32_t>(exponents[exponent + 1]) << 8U) |
        (static_cast<std::uint32_t>(exponents[exponent + 2]) << 16U) |
        (static_cast<std::uint32_t>(exponents[exponent + 3]) << 24U);
  }
}
