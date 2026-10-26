// Compressor of the V4.1 KV sources for M rows (layers 2, 8, 14: ratio 2;
// layer 20: ratio 1) and the index keys they publish. Each compressed row and
// every state byte equals the C1 decode step sequence (src/plugin.cpp):
//
// ratio 2 (no overlap), decode step p:
//   kv_tail[p % 2]    = cublas fp32 GEMV(x, wkv)     (gemvx Tx 32)
//   score_tail[p % 2] = cublas fp32 GEMV(x, wgate)   (gemvx Tx 32)
//   p odd, group j = p / 2: row = glue compressor_pool_norm(tails, norm)
// ratio 1, step p: row p = rmsnorm(cublas bf16 GEMV(x, wkv), norm)   (gemvx Tx 16)
// then for every new row j (position j * ratio): index key = FP4(index_rope(
// rmsnorm(cublas bf16 GEMV(row, wk), k_norm))), and the row itself gets RoPE +
// the FP4 E4M3-scaled quant (admitted cubins), in that order (the index key
// reads the pre-RoPE row).
#include "prefill_common_v41.cuh"
#include "prefill_internal_v41.hpp"

#include <algorithm>

namespace mirage_v41_prefill {
namespace {

// glue deepseek_v41_compressor_pool_norm, one 256-thread CTA per group; slot 0
// = the group's even position (the state tail when it precedes the span).
__device__ __forceinline__ float block_sum_glue(float value) {
  __shared__ float warps[32];
  for (int offset = 16; offset != 0; offset /= 2)
    value = add_rn(value, __shfl_down_sync(0xffffffffU, value, offset));
  if ((threadIdx.x & 31) == 0) warps[threadIdx.x >> 5] = value;
  __syncthreads();
  value = threadIdx.x < (blockDim.x + 31) / 32 ? warps[threadIdx.x] : 0.0F;
  if (threadIdx.x < 32) {
    for (int offset = 16; offset != 0; offset /= 2)
      value = add_rn(value, __shfl_down_sync(0xffffffffU, value, offset));
  }
  return value;
}

__global__ void __launch_bounds__(256) pool_norm_rows(const float* __restrict__ kv_rows,
                                                      const float* __restrict__ score_rows,
                                                      const float* __restrict__ kv_tail,
                                                      const float* __restrict__ score_tail,
                                                      const __nv_bfloat16* __restrict__ weight,
                                                      __nv_bfloat16* __restrict__ kv_cache, int p0,
                                                      int first_group) {
  MIRAGE_V41_PDL_ENTRY();
  __shared__ __nv_bfloat16 pooled[512];
  const int j = first_group + static_cast<int>(blockIdx.x);
  const int even = 2 * j, odd = 2 * j + 1;
  const float* kv0 = even >= p0 ? kv_rows + static_cast<std::size_t>(even - p0) * 512 : kv_tail;
  const float* sc0 = even >= p0 ? score_rows + static_cast<std::size_t>(even - p0) * 512 : score_tail;
  const float* kv1 = kv_rows + static_cast<std::size_t>(odd - p0) * 512;
  const float* sc1 = score_rows + static_cast<std::size_t>(odd - p0) * 512;
  for (int index = static_cast<int>(threadIdx.x); index < 512; index += static_cast<int>(blockDim.x)) {
    const float maximum = fmaxf(sc0[index], sc1[index]);
    const float left = expf(sub_rn(sc0[index], maximum));
    const float right = expf(sub_rn(sc1[index], maximum));
    const float numerator = add_rn(mul_rn(kv0[index], left), mul_rn(kv1[index], right));
    pooled[index] = __float2bfloat16_rn(__fdiv_rn(numerator, add_rn(left, right)));
  }
  __syncthreads();
  float square_sum = 0.0F;
  for (int index = static_cast<int>(threadIdx.x); index < 512; index += static_cast<int>(blockDim.x)) {
    const float value = __bfloat162float(pooled[index]);
    square_sum = add_rn(square_sum, mul_rn(value, value));
  }
  square_sum = block_sum_glue(square_sum);
  __shared__ float scale;
  if (threadIdx.x == 0) scale = rsqrtf(add_rn(__fdiv_rn(square_sum, 512.0F), 1e-20F));
  __syncthreads();
  __nv_bfloat16* out = kv_cache + static_cast<std::size_t>(j) * 512;
  for (int index = static_cast<int>(threadIdx.x); index < 512; index += static_cast<int>(blockDim.x))
    out[index] = __float2bfloat16_rn(
        mul_rn(__bfloat162float(weight[index]), mul_rn(__bfloat162float(pooled[index]), scale)));
}

// Tail slot s <- the latest span row with position % 2 == s.
__global__ void store_tails(const float* __restrict__ kv_rows, const float* __restrict__ score_rows,
                            float* kv_tail, float* score_tail, int p0, int rows) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(threadIdx.x) + 256 * static_cast<int>(blockIdx.x);  // [0, 1024)
  const int slot = index / 512, column = index % 512;
  const int last = p0 + rows - 1;
  const int position = last % 2 == slot ? last : last - 1;
  if (position < p0) return;
  const std::size_t o = static_cast<std::size_t>(position - p0) * 512 + column;
  kv_tail[slot * 512 + column] = kv_rows[o];
  score_tail[slot * 512 + column] = score_rows[o];
}

}  // namespace

cudaError_t compressor(const MirageV41Prefill& k, const CompressorArgs& a, cudaStream_t stream) {
  if (a.rows <= 0) return cudaSuccess;
  int first = 0, count = 0;
  auto* kv_cache = static_cast<__nv_bfloat16*>(a.kv_cache);
  auto* index_cache = static_cast<__nv_bfloat16*>(a.index_cache);
  cudaError_t status = cudaSuccess;
  if (a.ratio == 2) {
    float* kv_rows = a.scratch;
    float* score_rows = a.scratch + static_cast<std::size_t>(a.rows) * 512;
    // Span rows (<= 8): both GEMVs in one few-row launch (M10-3, same bits), else the tiles.
    status = gemvx_rows(a.x, 5120, a.wkv, a.wgate, true, kv_rows, score_rows, 512, false, a.rows, 512, 5120, 32,
                        stream);
    if (status == cudaErrorInvalidValue &&
        ((status = gemvx(a.x, 5120, a.wkv, true, kv_rows, 512, false, a.rows, 512, 5120, 32, stream)) ==
         cudaSuccess))
      status = gemvx(a.x, 5120, a.wgate, true, score_rows, 512, false, a.rows, 512, 5120, 32, stream);
    if (status != cudaSuccess) return status;
    if (a.journal_projections != nullptr &&
        (status = cudaMemcpyAsync(a.journal_projections, a.scratch, static_cast<std::size_t>(a.rows) * 2 * 512 * 4,
                                  cudaMemcpyDeviceToDevice, stream)) != cudaSuccess)
      return status;
    first = a.p0 / 2;
    count = (a.p0 + a.rows) / 2 - first;
    if (count > 0)
      pdl_launch(pool_norm_rows, dim3(static_cast<unsigned>(count)), dim3(256), 0, stream, kv_rows, score_rows,
                 a.kv_tail, a.score_tail, static_cast<const __nv_bfloat16*>(a.norm), kv_cache, a.p0, first);
    pdl_launch(store_tails, dim3(4), dim3(256), 0, stream, kv_rows, score_rows, a.kv_tail, a.score_tail, a.p0, a.rows);
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
  } else {
    first = a.p0;
    count = a.rows;
    __nv_bfloat16* rows = kv_cache + static_cast<std::size_t>(first) * 512;
    status = gemvx_rows(a.x, 5120, a.wkv, nullptr, false, rows, nullptr, 512, true, a.rows, 512, 5120, 16, stream);
    if (status == cudaErrorInvalidValue)
      status = gemvx(a.x, 5120, a.wkv, false, rows, 512, true, a.rows, 512, 5120, 16, stream);
    if (status != cudaSuccess ||
        (status = rmsnorm(k, rows, a.norm, rows, 512, a.rows, stream)) != cudaSuccess)
      return status;
  }
  if (count <= 0) return cudaSuccess;
  __nv_bfloat16* rows = kv_cache + static_cast<std::size_t>(first) * 512;
  __nv_bfloat16* keys = index_cache + static_cast<std::size_t>(first) * 128;
  if ((status = gemvx_v16(rows, 512, a.wk, keys, 128, count, 128, 512, stream)) != cudaSuccess ||
      (status = rmsnorm(k, keys, a.k_norm, keys, 128, count, stream)) != cudaSuccess ||
      (status = index_rope_rows(keys, 1, a.rope, first * a.ratio, a.ratio, count, stream)) != cudaSuccess ||
      (status = act_quant(k.fp4_index, keys, keys, a.scales, 4, count, stream)) != cudaSuccess ||
      (status = rope_rows(rows, 512, 0, rows, 512, 0, 1, a.rope, first * a.ratio, a.ratio, count, false, stream)) !=
          cudaSuccess)
    return status;
  return act_quant(k.fp4_compressed, rows, rows, a.scales, 32, count, stream);
}

// J2: compressor() with the projections over every bank's rows at once. Per
// bank the steps after compressor()'s projections, in its order, on its rows.
cudaError_t compressor_banks(const MirageV41Prefill& k, const CompressorArgs* banks, const int* begin, int count,
                             const void* x_all, int total, void* projected, cudaStream_t stream) {
  if (count <= 0 || total <= 0 || banks == nullptr || begin == nullptr || projected == nullptr || x_all == nullptr)
    return cudaErrorInvalidValue;
  const int ratio = banks[0].ratio;
  for (int b = 0; b < count; ++b)
    if (banks[b].ratio != ratio || (ratio != 1 && ratio != 2) || banks[b].wkv != banks[0].wkv ||
        banks[b].wgate != banks[0].wgate || banks[b].rows <= 0 || begin[b] < 0 || begin[b] + banks[b].rows > total ||
        banks[b].x != static_cast<const __nv_bfloat16*>(x_all) + static_cast<std::size_t>(begin[b]) * 5120)
      return cudaErrorInvalidValue;
  auto* kv_all = static_cast<float*>(projected);
  auto* score_all = kv_all + static_cast<std::size_t>(total) * 512;
  auto* rows_all = static_cast<__nv_bfloat16*>(projected);
  cudaError_t status = cudaSuccess;
  // The projections of every row: compressor()'s calls at `total` rows (the
  // gemvx chains and tree are per output row: gemvx_rows == gemvx bit for bit).
  if (ratio == 2) {
    status = gemvx_rows(x_all, 5120, banks[0].wkv, banks[0].wgate, true, kv_all, score_all, 512, false, total, 512, 5120,
                        32, stream);
    if (status == cudaErrorInvalidValue &&
        ((status = gemvx(x_all, 5120, banks[0].wkv, true, kv_all, 512, false, total, 512, 5120, 32, stream)) ==
         cudaSuccess))
      status = gemvx(x_all, 5120, banks[0].wgate, true, score_all, 512, false, total, 512, 5120, 32, stream);
  } else {
    status = gemvx_rows(x_all, 5120, banks[0].wkv, nullptr, false, rows_all, nullptr, 512, true, total, 512, 5120, 16,
                        stream);
    if (status == cudaErrorInvalidValue)
      status = gemvx(x_all, 5120, banks[0].wkv, false, rows_all, 512, true, total, 512, 5120, 16, stream);
  }
  if (status != cudaSuccess) return status;
  for (int b = 0; b < count; ++b) {
    const CompressorArgs& a = banks[b];
    const auto at = static_cast<std::size_t>(begin[b]) * 512;
    auto* kv_cache = static_cast<__nv_bfloat16*>(a.kv_cache);
    auto* index_cache = static_cast<__nv_bfloat16*>(a.index_cache);
    int first = 0, rows_new = 0;
    if (ratio == 2) {
      const float* kv_rows = kv_all + at;
      const float* score_rows = score_all + at;
      // The journal's [2][rows][512]: the bank's kv rows, then its score rows.
      const std::size_t bytes = static_cast<std::size_t>(a.rows) * 512 * 4;
      if (a.journal_projections != nullptr &&
          ((status = cudaMemcpyAsync(a.journal_projections, kv_rows, bytes, cudaMemcpyDeviceToDevice, stream)) !=
               cudaSuccess ||
           (status = cudaMemcpyAsync(a.journal_projections + static_cast<std::size_t>(a.rows) * 512, score_rows, bytes,
                                     cudaMemcpyDeviceToDevice, stream)) != cudaSuccess))
        return status;
      first = a.p0 / 2;
      rows_new = (a.p0 + a.rows) / 2 - first;
      if (rows_new > 0)
        pdl_launch(pool_norm_rows, dim3(static_cast<unsigned>(rows_new)), dim3(256), 0, stream, kv_rows, score_rows,
                   a.kv_tail, a.score_tail, static_cast<const __nv_bfloat16*>(a.norm), kv_cache, a.p0, first);
      pdl_launch(store_tails, dim3(4), dim3(256), 0, stream, kv_rows, score_rows, a.kv_tail, a.score_tail, a.p0,
                 a.rows);
      if ((status = cudaGetLastError()) != cudaSuccess) return status;
    } else {
      // The bank's projected rows -> its compressed rows (the glue rmsnorm is
      // one CTA per row; out of place here, in place in compressor(): the same bits).
      first = a.p0;
      rows_new = a.rows;
      if ((status = rmsnorm(k, rows_all + at, a.norm, kv_cache + static_cast<std::size_t>(first) * 512, 512, a.rows,
                            stream)) != cudaSuccess)
        return status;
    }
    if (rows_new <= 0) continue;
    __nv_bfloat16* rows = kv_cache + static_cast<std::size_t>(first) * 512;
    __nv_bfloat16* keys = index_cache + static_cast<std::size_t>(first) * 128;
    if ((status = gemvx_v16(rows, 512, a.wk, keys, 128, rows_new, 128, 512, stream)) != cudaSuccess ||
        (status = rmsnorm(k, keys, a.k_norm, keys, 128, rows_new, stream)) != cudaSuccess ||
        (status = index_rope_rows(keys, 1, a.rope, first * a.ratio, a.ratio, rows_new, stream)) != cudaSuccess ||
        (status = act_quant(k.fp4_index, keys, keys, a.scales, 4, rows_new, stream)) != cudaSuccess ||
        (status = rope_rows(rows, 512, 0, rows, 512, 0, 1, a.rope, first * a.ratio, a.ratio, rows_new, false,
                            stream)) != cudaSuccess ||
        (status = act_quant(k.fp4_compressed, rows, rows, a.scales, 32, rows_new, stream)) != cudaSuccess)
      return status;
  }
  return cudaSuccess;
}

}  // namespace mirage_v41_prefill
