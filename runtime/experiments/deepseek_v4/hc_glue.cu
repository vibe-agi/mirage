// Mirage-owned V4 C1 Hyper-Connection kernels, adapted from the V4.1 backend.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

extern "C" __global__ void deepseek_v4_hc_bf16_to_fp32(
    const __nv_bfloat16* input, float* output) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index < 4 * 4096) output[index] = __bfloat162float(input[index]);
}

extern "C" __global__ void deepseek_v4_hc_scale_mixes(
    const float* flat, float* mixes, float* rsqrt_output) {
  float sums[4]{};
  const auto* vectors = reinterpret_cast<const float4*>(flat);
  const int thread = static_cast<int>(threadIdx.x);
  for (int index = thread; index < 4 * 4096 / 4;
       index += static_cast<int>(blockDim.x)) {
    const float4 value = vectors[index];
    sums[0] = __fadd_rn(sums[0], __fmul_rn(value.x, value.x));
    sums[1] = __fadd_rn(sums[1], __fmul_rn(value.y, value.y));
    sums[2] = __fadd_rn(sums[2], __fmul_rn(value.z, value.z));
    sums[3] = __fadd_rn(sums[3], __fmul_rn(value.w, value.w));
  }
  float square_sum = __fadd_rn(__fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]),
                               sums[3]);
  __shared__ float partial[256];
  partial[thread] = square_sum;
  for (int offset = 128; offset >= 32; offset /= 2) {
    __syncthreads();
    if (thread < offset) {
      square_sum = __fadd_rn(square_sum, partial[thread + offset]);
      partial[thread] = square_sum;
    }
  }
  __syncthreads();
  if (thread < 32) {
    for (int offset = 16; offset != 0; offset /= 2)
      square_sum = __fadd_rn(
          square_sum, __shfl_down_sync(0xffffffffU, square_sum, offset));
  }
  __shared__ float scale;
  if (thread == 0) {
    scale = rsqrtf(__fadd_rn(__fmul_rn(square_sum, 0x1p-14F), 1e-6F));
    rsqrt_output[0] = scale;
  }
  __syncthreads();
  if (thread < 24) mixes[thread] = __fmul_rn(mixes[thread], scale);
}

extern "C" __global__ void deepseek_v4_hc_pre(
    const __nv_bfloat16* input, const float* pre, __nv_bfloat16* output) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= 4096) return;
  float sum = 0.0F;
#pragma unroll
  for (int copy = 0; copy < 4; ++copy)
    sum = __fadd_rn(sum, __fmul_rn(pre[copy],
        __bfloat162float(input[copy * 4096 + index])));
  output[index] = __float2bfloat16_rn(sum);
}

extern "C" __global__ void deepseek_v4_hc_post(
    const __nv_bfloat16* branch, const __nv_bfloat16* residual,
    const float* post, const float* comb, __nv_bfloat16* output) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= 4 * 4096) return;
  const int destination = index / 4096, column = index % 4096;
  float residual_sum = 0.0F;
#pragma unroll
  for (int source = 0; source < 4; ++source)
    residual_sum = __fadd_rn(residual_sum, __fmul_rn(
        comb[source * 4 + destination],
        __bfloat162float(residual[source * 4096 + column])));
  const float update = __fmul_rn(post[destination],
                                 __bfloat162float(branch[column]));
  output[index] = __float2bfloat16_rn(__fadd_rn(update, residual_sum));
}

extern "C" __global__ void deepseek_v4_hc_rmsnorm4096(
    const __nv_bfloat16* input, const __nv_bfloat16* gamma,
    __nv_bfloat16* output) {
  const int thread = static_cast<int>(threadIdx.x);
  float sums[4]{};
  for (int index = thread; index < 4096 / 4; index += 256) {
    const int base = index * 4;
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      const float value = __bfloat162float(input[base + lane]);
      sums[lane] = __fadd_rn(sums[lane], __fmul_rn(value, value));
    }
  }
  float square_sum = __fadd_rn(__fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]),
                               sums[3]);
  __shared__ float partial[256];
  partial[thread] = square_sum;
  for (int offset = 128; offset >= 32; offset /= 2) {
    __syncthreads();
    if (thread < offset) {
      square_sum = __fadd_rn(square_sum, partial[thread + offset]);
      partial[thread] = square_sum;
    }
  }
  __syncthreads();
  if (thread < 32) {
    for (int offset = 16; offset != 0; offset /= 2)
      square_sum = __fadd_rn(
          square_sum, __shfl_down_sync(0xffffffffU, square_sum, offset));
  }
  __shared__ float scale;
  if (thread == 0)
    scale = rsqrtf(__fadd_rn(__fmul_rn(square_sum, 0x1p-12F), 1e-6F));
  __syncthreads();
  for (int index = thread; index < 4096; index += 256) {
    const float normalized = __fmul_rn(__bfloat162float(input[index]), scale);
    output[index] = __float2bfloat16_rn(
        __fmul_rn(__bfloat162float(gamma[index]), normalized));
  }
}
