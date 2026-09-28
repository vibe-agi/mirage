// SPDX-License-Identifier: Apache-2.0
// Original Mirage fixed-M=1 shared-MLP implementation. Semantic references:
// vLLM 487ecf187d3dfe74d2cf6119a92881dba403c219 activation_kernels.cu and
// per_token_group_quant.cu. No routed SwiGLU/quantize kernel is used.
// See PROVENANCE.md for immutable source hashes and numerical-gate status.

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace {

// Sixteen independent group-128 quantizers per CTA. Both entry points use
// the native UE8M0 positive-FP32 exponent/mantissa ceil, never log2/exp2.
template <bool SwiGLU>
__device__ __forceinline__ void quantize_shared_m1(
    const __nv_bfloat16* input, __nv_fp8_e4m3* output,
    std::uint32_t* output_scales, __nv_bfloat16* diagnostic) {
  constexpr int kGroup = 128;
  constexpr int kGroups = 16;
  constexpr int kLanes = 16;
  constexpr int kIntermediate = 2'048;
  __shared__ __nv_bfloat16 cached[kGroups * kGroup];
  __shared__ float reciprocal[kGroups];
  __shared__ std::uint8_t exponents[kGroups];
  const int group = static_cast<int>(threadIdx.x) / kLanes;
  const int lane = static_cast<int>(threadIdx.x) % kLanes;
  const int first = (static_cast<int>(blockIdx.x) * kGroups + group) * kGroup;
  float absolute_maximum = 1.0e-10F;
  for (int index = lane; index < kGroup; index += kLanes) {
    __nv_bfloat16 value = input[first + index];
    if constexpr (SwiGLU) {
      const float gate = __bfloat162float(value);
      const float up = __bfloat162float(input[kIntermediate + first + index]);
      // The unfused shared path narrows SiLU BEFORE multiplication, then
      // narrows the product again. Routed packed Triton does not do this.
      const auto activated = __float2bfloat16_rn(gate / (1.0F + expf(-gate)));
      value = __float2bfloat16_rn(__bfloat162float(activated) * up);
      if (diagnostic != nullptr) diagnostic[first + index] = value;
    }
    cached[group * kGroup + index] = value;
    absolute_maximum = fmaxf(absolute_maximum, fabsf(__bfloat162float(value)));
  }
  const unsigned mask = (threadIdx.x & 16U) != 0 ? 0xffff0000U : 0x0000ffffU;
#pragma unroll
  for (int offset = 8; offset != 0; offset /= 2) {
    absolute_maximum = fmaxf(absolute_maximum,
        __shfl_xor_sync(mask, absolute_maximum, offset));
  }
  if (lane == 0) {
    const float raw = fmaxf(absolute_maximum / 448.0F, 1.0e-10F);
    const auto bits = __float_as_uint(raw);
    const auto exponent = static_cast<std::uint8_t>(
        ((bits >> 23U) & 0xffU) + ((bits & 0x7fffffU) != 0U ? 1U : 0U));
    exponents[group] = exponent;
    reciprocal[group] = 1.0F / __uint_as_float(static_cast<std::uint32_t>(exponent) << 23U);
  }
  __syncthreads();
  for (int index = lane; index < kGroup; index += kLanes) {
    const float value = __bfloat162float(cached[group * kGroup + index]) * reciprocal[group];
    output[first + index] = __nv_fp8_e4m3(fminf(fmaxf(value, -448.0F), 448.0F));
  }
  if (threadIdx.x < 4) {
    const int pack = static_cast<int>(threadIdx.x);
    const int exponent = pack * 4;
    const int word = (static_cast<int>(blockIdx.x) * 4 + pack) * 4;
    output_scales[word] = static_cast<std::uint32_t>(exponents[exponent]) |
        (static_cast<std::uint32_t>(exponents[exponent + 1]) << 8U) |
        (static_cast<std::uint32_t>(exponents[exponent + 2]) << 16U) |
        (static_cast<std::uint32_t>(exponents[exponent + 3]) << 24U);
    // The complete TMA footprint is initialized, not only the logical row.
    output_scales[word + 1] = 0;
    output_scales[word + 2] = 0;
    output_scales[word + 3] = 0;
  }
}

}  // namespace

extern "C" __global__ void mirage_glm_shared_quantize_hidden_m1(
    const __nv_bfloat16* input, __nv_fp8_e4m3* output, std::uint32_t* scales) {
  quantize_shared_m1<false>(input, output, scales, nullptr);
}

extern "C" __global__ void mirage_glm_shared_swiglu_quantize_m1(
    const __nv_bfloat16* input, __nv_fp8_e4m3* output, std::uint32_t* scales,
    __nv_bfloat16* diagnostic) {
  quantize_shared_m1<true>(input, output, scales, diagnostic);
}

// In-place output == shared is intentional; no restrict aliasing promise.
extern "C" __global__ void mirage_glm_shared_add_m1(
    const __nv_bfloat16* shared, const __nv_bfloat16* routed,
    __nv_bfloat16* output) {
  const int column = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (column < 6'144) {
    output[column] = __float2bfloat16_rn(
        __bfloat162float(shared[column]) + __bfloat162float(routed[column]));
  }
}
