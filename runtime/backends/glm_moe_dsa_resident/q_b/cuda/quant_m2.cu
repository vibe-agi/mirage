// SPDX-License-Identifier: Apache-2.0
// Mirage's qualified qkv_a/cuda/quant_m2.cu, specialized to q_b's 2048 columns.
// Same group-128 UE8M0 arithmetic; independent token rows, full TMA padding.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

extern "C" __global__ void mirage_glm_q_b_quantize_hidden_m2(
    const __nv_bfloat16* input, __nv_fp8_e4m3* output, std::uint32_t* scales) {
  const int row = static_cast<int>(blockIdx.y);
  if (row >= 2) {
    if (threadIdx.x < 4) scales[threadIdx.x * 4 + row] = 0;
    return;
  }
  __shared__ __nv_bfloat16 cached[2048];
  __shared__ float reciprocal[16];
  __shared__ std::uint8_t exponents[16];
  const int group = static_cast<int>(threadIdx.x) / 16;
  const int lane = static_cast<int>(threadIdx.x) % 16;
  const int first = row * 2048 + group * 128;
  float maximum = 1.0e-10F;
  for (int index = lane; index < 128; index += 16) {
    const auto value = input[first + index];
    cached[group * 128 + index] = value;
    maximum = fmaxf(maximum, fabsf(__bfloat162float(value)));
  }
  const unsigned mask = (threadIdx.x & 16U) != 0 ? 0xffff0000U : 0x0000ffffU;
#pragma unroll
  for (int offset = 8; offset != 0; offset /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, offset));
  if (lane == 0) {
    const float raw = fmaxf(maximum / 448.0F, 1.0e-10F);
    const auto bits = __float_as_uint(raw);
    const auto exponent = static_cast<std::uint8_t>(
        ((bits >> 23U) & 0xffU) + ((bits & 0x7fffffU) != 0U ? 1U : 0U));
    exponents[group] = exponent;
    reciprocal[group] = 1.0F / __uint_as_float(static_cast<std::uint32_t>(exponent) << 23U);
  }
  __syncthreads();
  for (int index = lane; index < 128; index += 16) {
    const float value = __bfloat162float(cached[group * 128 + index]) * reciprocal[group];
    output[first + index] = __nv_fp8_e4m3(fminf(fmaxf(value, -448.0F), 448.0F));
  }
  if (threadIdx.x < 4) {
    const int pack = static_cast<int>(threadIdx.x), exponent = pack * 4;
    scales[pack * 4 + row] = static_cast<std::uint32_t>(exponents[exponent]) |
        (static_cast<std::uint32_t>(exponents[exponent + 1]) << 8U) |
        (static_cast<std::uint32_t>(exponents[exponent + 2]) << 16U) |
        (static_cast<std::uint32_t>(exponents[exponent + 3]) << 24U);
  }
}
