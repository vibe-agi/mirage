#include <cuda_bf16.h>

extern "C" __global__ void deepseek_v4_swiglu(
    const __nv_bfloat16* gate, const __nv_bfloat16* up,
    __nv_bfloat16* output) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= 2048) return;
  const float gate_value = fminf(__bfloat162float(gate[index]), 10.0F);
  const float up_value = fminf(fmaxf(__bfloat162float(up[index]), -10.0F), 10.0F);
  output[index] = __float2bfloat16_rn(
      (gate_value / (1.0F + expf(-gate_value))) * up_value);
}

extern "C" __global__ void deepseek_v4_weighted_swiglu(
    const __nv_bfloat16* gate, const __nv_bfloat16* up,
    float route_weight, __nv_bfloat16* output) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= 2048) return;
  const float gate_value = fminf(__bfloat162float(gate[index]), 10.0F);
  const float up_value = fminf(fmaxf(__bfloat162float(up[index]), -10.0F), 10.0F);
  const float activation = __fmul_rn(
      gate_value / (1.0F + expf(-gate_value)), up_value);
  output[index] = __float2bfloat16_rn(__fmul_rn(activation, route_weight));
}

extern "C" __global__ void deepseek_v4_weighted_swiglu_device(
    const __nv_bfloat16* gate, const __nv_bfloat16* up,
    const float* route_weights, int slot, __nv_bfloat16* output) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= 2048) return;
  const float gate_value = fminf(__bfloat162float(gate[index]), 10.0F);
  const float up_value = fminf(fmaxf(__bfloat162float(up[index]), -10.0F), 10.0F);
  const float activation = __fmul_rn(
      gate_value / (1.0F + expf(-gate_value)), up_value);
  output[index] = __float2bfloat16_rn(
      __fmul_rn(activation, route_weights[slot]));
}

extern "C" __global__ void deepseek_v4_accumulate_route(
    const __nv_bfloat16* expert_output, float* partial) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= 4096) return;
  partial[index] = __fadd_rn(partial[index],
                             __bfloat162float(expert_output[index]));
}

extern "C" __global__ void deepseek_v4_add_fp32_partial(
    const float* rank1, float* rank0) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= 4096) return;
  rank0[index] = __fadd_rn(rank0[index], rank1[index]);
}
