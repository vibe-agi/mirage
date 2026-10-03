// HC post of the V4 prefill for M rows (Block.hc_post; the admitted glue
// deepseek_v4_hc_post per row: elementwise, so any rows per launch).
#include "prefill_common.cuh"

namespace {

using namespace mirage_v4_prefill;

// Official hc_post: y[d] = bf16(post[d] * x + ((((0 + comb[0][d] r0) + comb[1][d] r1)
// + comb[2][d] r2) + comb[3][d] r3)), products in fp32 (torch's 4-input sum over the
// source dim keeps this order for every M).
__global__ void hc_post_rows(const __nv_bfloat16* __restrict__ branch,
                             const __nv_bfloat16* __restrict__ residual,
                             const float* __restrict__ post, const float* __restrict__ comb,
                             __nv_bfloat16* __restrict__ output, long long total) {
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) return;
  const long long row = index / 16384;
  const int within = static_cast<int>(index % 16384);
  const int destination = within / 4096, column = within % 4096;
  const auto* r = residual + row * 16384;
  const float* c = comb + row * 16;
  float residual_sum = 0.0F;
#pragma unroll
  for (int source = 0; source < 4; ++source)
    residual_sum = add_rn(residual_sum, mul_rn(c[source * 4 + destination], bf(r[source * 4096 + column])));
  const float update = mul_rn(post[row * 4 + destination], bf(branch[row * 4096 + column]));
  output[index] = __float2bfloat16_rn(add_rn(update, residual_sum));
}

}  // namespace

// HC post for M rows: branch bf16 [M][4096], residual bf16 [M][4][4096], post
// fp32 [M][4], comb fp32 [M][16] -> output bf16 [M][4][4096].
extern "C" cudaError_t mirage_deepseek_v4_prefill_hc_post(const void* branch, const void* residual,
                                                          const void* post, const void* comb,
                                                          void* output, int rows,
                                                          cudaStream_t stream) {
  const long long total = static_cast<long long>(rows) * 16384;
  if (total <= 0) return cudaErrorInvalidValue;
  hc_post_rows<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(branch), static_cast<const __nv_bfloat16*>(residual),
      static_cast<const float*>(post), static_cast<const float*>(comb),
      static_cast<__nv_bfloat16*>(output), total);
  return cudaGetLastError();
}
