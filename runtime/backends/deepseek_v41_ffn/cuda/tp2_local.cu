// Rank-local TP2 half of an admitted central glue kernel (design D1): one
// rank's share of the official world_size=2 arithmetic; the cross-rank part is
// an NCCL sum over both ranks (tests/v41_tp2_local_test.cu gates it against
// the central kernel).
#include <cuda_bf16.h>
#include "pdl_v41.cuh"

// ParallelEmbedding on one vocabulary half: rank r holds rows
// [begin, begin + count). A token outside the half contributes the official
// masked +0 row, so the BF16 all-reduce of both ranks returns value + 0
// (the official semantics: -0 becomes +0). Same grid and outputs as
// glue.cu deepseek_v41_embedding_expand: 4 copies of the row, pre-mix e0.
extern "C" __global__ void deepseek_v41_tp2_embedding(
    const long long* token, const __nv_bfloat16* weight, long long begin,
    long long count, __nv_bfloat16* hidden, float* pre_mix) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int token_index = static_cast<int>(blockIdx.y);
  const long long local = token[token_index] - begin;
  if (index < 4 * 5120) {
    hidden[token_index * 4 * 5120 + index] =
        local >= 0 && local < count ? weight[local * 5120 + index % 5120]
                                    : __float2bfloat16_rn(0.0F);
  }
  if (index < 4) {
    pre_mix[token_index * 4 + index] = index == 0 ? 1.0F : 0.0F;
  }
}
