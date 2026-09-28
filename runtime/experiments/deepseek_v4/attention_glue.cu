// Mirage-owned V4 Attention glue. All operands are device-resident, C1.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

__device__ float deepseek_v4_norm_scale(const __nv_bfloat16* input,
                                         int elements, float* partial,
                                         bool bf16_intermediate = false) {
  float sums[4]{};
  for (int index = static_cast<int>(threadIdx.x); index < elements / 4;
       index += static_cast<int>(blockDim.x)) {
    const int base = index * 4;
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      const float value = __bfloat162float(input[base + lane]);
      const float square = __fmul_rn(value, value);
      sums[lane] = __fadd_rn(sums[lane],
          bf16_intermediate ? __bfloat162float(__float2bfloat16_rn(square)) : square);
    }
  }
  float square_sum = __fadd_rn(__fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]),
                               sums[3]);
  const int tid = static_cast<int>(threadIdx.x);
  partial[tid] = square_sum;
  for (int offset = static_cast<int>(blockDim.x) / 2; offset >= 32;
       offset /= 2) {
    __syncthreads();
    if (tid < offset) {
      square_sum = __fadd_rn(square_sum, partial[tid + offset]);
      partial[tid] = square_sum;
    }
  }
  __syncthreads();
  if (tid < 32) {
    for (int offset = 16; offset != 0; offset /= 2)
      square_sum = __fadd_rn(
          square_sum, __shfl_down_sync(0xffffffffU, square_sum, offset));
  }
  if (tid == 0) {
    const float inverse = elements == 1024 ? 0x1p-10F : 0x1p-9F;
    float mean = __fmul_rn(square_sum, inverse);
    if (bf16_intermediate)
      mean = __bfloat162float(__float2bfloat16_rn(mean));
    float shifted = __fadd_rn(mean, 1e-6F);
    if (bf16_intermediate)
      shifted = __bfloat162float(__float2bfloat16_rn(shifted));
    float result = rsqrtf(shifted);
    if (bf16_intermediate)
      result = __bfloat162float(__float2bfloat16_rn(result));
    partial[0] = result;
  }
  __syncthreads();
  return partial[0];
}

extern "C" __global__ void deepseek_v4_weighted_rmsnorm(
    const __nv_bfloat16* input, const __nv_bfloat16* weight,
    __nv_bfloat16* output, int elements) {
  if (elements != 1024 && elements != 512) return;
  __shared__ float partial[256];
  const float scale = deepseek_v4_norm_scale(input, elements, partial);
  for (int index = static_cast<int>(threadIdx.x); index < elements;
       index += static_cast<int>(blockDim.x)) {
    const float normalized = __fmul_rn(__bfloat162float(input[index]), scale);
    output[index] = __float2bfloat16_rn(
        __fmul_rn(__bfloat162float(weight[index]), normalized));
  }
}

extern "C" __global__ void deepseek_v4_head_rmsnorm(
    const __nv_bfloat16* input, __nv_bfloat16* output,
    __nv_bfloat16* scale_output) {
  const int head = static_cast<int>(blockIdx.x);
  input += head * 512;
  output += head * 512;
  __shared__ float partial[256];
  const float scale = deepseek_v4_norm_scale(input, 512, partial, true);
  if (threadIdx.x == 0) scale_output[head] = __float2bfloat16_rn(scale);
  for (int index = static_cast<int>(threadIdx.x); index < 512;
       index += static_cast<int>(blockDim.x))
    output[index] = __float2bfloat16_rn(
        __fmul_rn(__bfloat162float(input[index]), scale));
}

extern "C" __global__ void deepseek_v4_base_rope(
    __nv_bfloat16* values, int position, int heads, int inverse) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= heads * 32) return;
  const int head = index / 32, pair = index % 32;
  const int offset = head * 512 + 448 + pair * 2;
  const float frequency = 1.0F / powf(10000.0F, static_cast<float>(pair) / 32.0F);
  const float phase = __fmul_rn(static_cast<float>(position), frequency);
  float sine, cosine;
  sincosf(phase, &sine, &cosine);
  if (inverse) sine = -sine;
  const float real = __bfloat162float(values[offset]);
  const float imag = __bfloat162float(values[offset + 1]);
  values[offset] = __float2bfloat16_rn(
      fmaf(real, cosine, __fmul_rn(-imag, sine)));
  values[offset + 1] = __float2bfloat16_rn(
      fmaf(imag, cosine, __fmul_rn(real, sine)));
}
