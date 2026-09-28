// SPDX-License-Identifier: Apache-2.0
// Independently written bounded E8M0 input quantizer, no upstream kernel copy.
// Semantic reference: vLLM 487ecf187d3dfe74d2cf6119a92881dba403c219,
// csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu.
// Each CTA owns four complete 128-channel groups of one actual token row.
// The original M1 entries retain four-row zero-padded scale storage.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {
template<unsigned K, bool Batch>
__device__ void quantize(const __nv_bfloat16* input, std::uint8_t* output,
                         std::uint32_t* scales, unsigned tokens = 1) {
  const unsigned row = Batch ? blockIdx.y : 0;
  const unsigned sf_rows = Batch ? (tokens + 3) / 4 * 4 : 4;
  // The valid-row launch also covers each packed-scale padding row exactly
  // once, without reading input or writing quantized activation padding.
  if constexpr (Batch) {
    if (row >= tokens) {
      if (threadIdx.x == 0) scales[blockIdx.x * sf_rows + row] = 0;
      return;
    }
  }
  const unsigned lane = threadIdx.x % 32;
  const unsigned group = threadIdx.x / 32;
  const unsigned first = row * K + blockIdx.x * 512 + group * 128 + lane;
  float values[4];
  float maximum = 0.0F;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    values[i] = __bfloat162float(input[first + i * 32]);
    maximum = fmaxf(maximum, fabsf(values[i]));
  }
#pragma unroll
  for (int distance = 16; distance > 0; distance /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, distance));
  // Native packed input quantization floors the SCALE, not only the absmax.
  const float raw_scale = fmaxf(maximum / 448.0F, 1.0e-10F);
  const std::uint32_t bits = __float_as_uint(raw_scale);
  const unsigned exponent = ((bits >> 23U) & 255U) + ((bits & 0x7fffffU) != 0U);
  const unsigned encoded = exponent > 255U ? 255U : exponent;
  const float scale = __uint_as_float(encoded << 23U);
  const float reciprocal = 1.0F / scale;
  __shared__ unsigned bytes[4];
  if (lane == 0) bytes[group] = encoded;
  __syncthreads();
  if (threadIdx.x == 0)
    scales[blockIdx.x * sf_rows + row] = bytes[0] | (bytes[1] << 8U) | (bytes[2] << 16U) | (bytes[3] << 24U);
  else if (!Batch && threadIdx.x < 4)
    scales[blockIdx.x * 4 + threadIdx.x] = 0;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    const float value = fminf(448.0F, fmaxf(-448.0F, values[i] * reciprocal));
    output[first + i * 32] = __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
  }
}
}

extern "C" __global__ void mirage_qwen_quantize_2048_m1(
    const __nv_bfloat16* input, std::uint8_t* output, std::uint32_t* scales) {
  quantize<2048, false>(input, output, scales);
}
extern "C" __global__ void mirage_qwen_quantize_4096_m1(
    const __nv_bfloat16* input, std::uint8_t* output, std::uint32_t* scales) {
  quantize<4096, false>(input, output, scales);
}
extern "C" __global__ void mirage_qwen_quantize_2048_rows(
    const __nv_bfloat16* input, std::uint8_t* output, std::uint32_t* scales, unsigned tokens) {
  quantize<2048, true>(input, output, scales, tokens);
}
extern "C" __global__ void mirage_qwen_quantize_4096_rows(
    const __nv_bfloat16* input, std::uint8_t* output, std::uint32_t* scales, unsigned tokens) {
  quantize<4096, true>(input, output, scales, tokens);
}
