// Mirage-owned V4 C1 final FFN cast after TP2 routed accumulation.
#include <cuda_bf16.h>

extern "C" __global__ void deepseek_v4_ffn_add_shared(
    const float* routed, const __nv_bfloat16* shared,
    __nv_bfloat16* output) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= 4096) return;
  output[index] = __float2bfloat16_rn(__fadd_rn(
      routed[index], __bfloat162float(shared[index])));
}
