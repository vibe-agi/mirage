// SPDX-License-Identifier: Apache-2.0
// Original Mirage fixed-M1 dense activation, not a port of the native
// vectorized kernel and not shared/routed fused SwiGLU quantization.
// Pinned vLLM semantic source and pending native gate: ../PROVENANCE.md.

#include <cuda_bf16.h>
#include <cmath>

extern "C" __global__ void mirage_glm_dense_silu_mul_m1(
    const __nv_bfloat16* input, __nv_bfloat16* output) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < 12'288) {
    const float gate = __bfloat162float(input[index]);
    const float up = __bfloat162float(input[12'288 + index]);
    // The original BF16 SiLU result is narrowed BEFORE multiplying up.
    // Preserve the native beta=+0 addition as well as both RN conversions.
    const __nv_bfloat16 silu = __float2bfloat16_rn(gate / (1.0F + expf(-gate)));
    output[index] = __float2bfloat16_rn(__bfloat162float(silu) * (up + 0.0F));
  }
}
