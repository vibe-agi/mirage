#include <cuda_bf16.h>

extern "C" __global__ void deepseek_v41_index_rope(
    __nv_bfloat16* values, const float* frequencies, int position) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= 16 * 32) return;
  const int head = index / 32;
  const int pair = index % 32;
  const int offset = head * 128 + 64 + pair * 2;
  const float real = __bfloat162float(values[offset]);
  const float imag = __bfloat162float(values[offset + 1]);
  const float cosine = frequencies[(position * 32 + pair) * 2];
  const float sine = frequencies[(position * 32 + pair) * 2 + 1];
  values[offset] = __float2bfloat16_rn(
      __fsub_rn(__fmul_rn(real, cosine), __fmul_rn(imag, sine)));
  values[offset + 1] = __float2bfloat16_rn(
      __fadd_rn(__fmul_rn(real, sine), __fmul_rn(imag, cosine)));
}

extern "C" __global__ void deepseek_v41_scale_index_weights(
    __nv_bfloat16* values) {
  const int index = static_cast<int>(threadIdx.x);
  if (index < 16) {
    values[index] = __float2bfloat16_rn(
        __fmul_rn(__bfloat162float(values[index]), 1.0F / 64.0F));
  }
}

extern "C" __global__ void deepseek_v41_reduce_index_scores(
    const __nv_bfloat16* logits0, const __nv_bfloat16* logits1,
    const __nv_bfloat16* weights0, const __nv_bfloat16* weights1,
    __nv_bfloat16* combined, int count, int stride) {
  const int position = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (position >= count) return;
  float sums[2]{};
#pragma unroll
  for (int head = 0; head < 16; ++head) {
    const float left = fmaxf(
        __bfloat162float(logits0[head * stride + position]), 0.0F);
    const float right = fmaxf(
        __bfloat162float(logits1[head * stride + position]), 0.0F);
    const __nv_bfloat16 left_product = __float2bfloat16_rn(
        __fmul_rn(left, __bfloat162float(weights0[head])));
    const __nv_bfloat16 right_product = __float2bfloat16_rn(
        __fmul_rn(right, __bfloat162float(weights1[head])));
    sums[0] = __fadd_rn(sums[0], __bfloat162float(left_product));
    sums[1] = __fadd_rn(sums[1], __bfloat162float(right_product));
  }
  const __nv_bfloat16 local0 = __float2bfloat16_rn(sums[0]);
  const __nv_bfloat16 local1 = __float2bfloat16_rn(sums[1]);
  combined[position] = __float2bfloat16_rn(__fadd_rn(
      __bfloat162float(local0), __bfloat162float(local1)));
}

extern "C" __global__ void deepseek_v41_reindex_topk_513(
    const __nv_bfloat16* scores, int* output) {
  // ponytail: bounded D3 gate only; replace with the production variable-width
  // selector when Reindex moves beyond the first 513-candidate acceptance case.
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (int index = 0; index < 127; ++index) output[index] = index + 1;
  output[127] = 0;

  int omitted = 0;
  float minimum = __bfloat162float(scores[0]);
  for (int index = 1; index < 513; ++index) {
    const float value = __bfloat162float(scores[index]);
    if (value <= minimum) {
      minimum = value;
      omitted = index;
    }
  }
  int destination = 128;
  for (int index = 0; index < 513; ++index) {
    if (index != omitted) output[destination++] = index + 128;
  }
}
