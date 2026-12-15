// GLM-5.3-Flash DSA indexer with k-pool compression (Glm5NextTextIndexer, Transformers 5.20.2), for one query
// at the newest position of an unpadded sequence (every cached key visible and valid; pooling starts at 0):
//
//   pool keys   (get_pooled_states, complete pools p = tokens 4p .. 4p + 3):
//               probs[j][c] = bf16(softmax_j(float(gate[4p + j][c]) + float(ape[j][c])))      (FP32 softmax)
//               pool_key[p][c] = bf16(sum_j bf16(probs[j][c] * key[4p + j][c]))              (FP32 sum)
//   scores      score[p] = sum_h (float(w[h]) * 32^-0.5) * relu(dot(q[h], pool_key[p]) * 128^-0.5)  (FP32)
//   selection   the min(index_topk / 4, P) complete pools with the largest score; ties: lower pool index first
//               (the official torch.topk leaves tie order unspecified; this rule makes it deterministic).
//               Output: their tokens 4p .. 4p + 3, then the incomplete tail pool's tokens (T % 4 of them), then
//               -1 up to index_topk + 3 entries.
//
// Layouts: packed indexer cache [T][257] BF16 (key 128 | gate 128 | valid 1, the official update_indexer layout),
// ape [4][128] BF16, q [32][128] BF16 (wq_b output), w [32] BF16 (weights_proj output). Index dim 128, 32 heads.
#include "mirage/backends/glm53_flash/pdl.cuh"
#include "mirage/backends/glm53_flash/indexer.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <cstdlib>

namespace {

constexpr int kDim = 128;
constexpr int kHeads = 32;
constexpr int kPool = 4;
constexpr int kPacked = 2 * kDim + 1;

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// One warp per pool; lane l handles channels l, l + 32, l + 64, l + 96.
__global__ void pool_keys(const __nv_bfloat16* __restrict__ packed, const __nv_bfloat16* __restrict__ ape,
                          int first_pool, int pools, __nv_bfloat16* __restrict__ out) {
  glm53_pdl::wait();
  const int p = first_pool + (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  if (p >= first_pool + pools) return;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = lane + 32 * i;
    float logit[kPool], mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < kPool; ++j) {
      logit[j] = __bfloat162float(packed[(4LL * p + j) * kPacked + kDim + c]) + __bfloat162float(ape[j * kDim + c]);
      mx = fmaxf(mx, logit[j]);
    }
    float e[kPool], s = 0.0f;
#pragma unroll
    for (int j = 0; j < kPool; ++j) { e[j] = expf(logit[j] - mx); s += e[j]; }
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < kPool; ++j) {
      const float prob = bf16r(e[j] / s);
      acc += bf16r(prob * __bfloat162float(packed[(4LL * p + j) * kPacked + c]));
    }
    out[static_cast<long long>(p) * kDim + c] = __float2bfloat16_rn(acc);
  }
}

// Prefill #4: one warp per complete pool, computing pool_keys directly from contiguous chunk (key, gate) [4*pools][128]
// BF16 using the exact FP32/BF16 arithmetic chain of pool_key_step / pool_key_ring.
__global__ void pool_keys_direct(const __nv_bfloat16* __restrict__ key, const __nv_bfloat16* __restrict__ gate,
                                 const __nv_bfloat16* __restrict__ ape, int first_pool, int pools,
                                 __nv_bfloat16* __restrict__ out) {
  glm53_pdl::wait();
  const int lp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  if (lp >= pools) return;
  const int p = first_pool + lp;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = lane + 32 * i;
    float logit[kPool], mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < kPool; ++j) {
      logit[j] = __bfloat162float(gate[(4LL * lp + j) * kDim + c]) + __bfloat162float(ape[j * kDim + c]);
      mx = fmaxf(mx, logit[j]);
    }
    float e[kPool], s = 0.0f;
#pragma unroll
    for (int j = 0; j < kPool; ++j) { e[j] = expf(logit[j] - mx); s += e[j]; }
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < kPool; ++j) {
      acc += bf16r(bf16r(e[j] / s) * __bfloat162float(key[(4LL * lp + j) * kDim + c]));
    }
    out[static_cast<long long>(p) * kDim + c] = __float2bfloat16_rn(acc);
  }
}

// One warp per pool, lane h = head h. q is staged transposed ([dim][head]) so lanes read consecutive words.
__global__ void __launch_bounds__(256) pool_scores(const __nv_bfloat16* __restrict__ q,
                                                   const __nv_bfloat16* __restrict__ w,
                                                   const __nv_bfloat16* __restrict__ keys, int pools,
                                                   float* __restrict__ scores, const int* __restrict__ state = nullptr,
                                                   long long scores_ld = 0, const int* __restrict__ active = nullptr,
                                                   int live_only = 0) {
  glm53_pdl::wait();
  if (active && static_cast<int>(blockIdx.y) >= max(1, *active)) return;  // a verify row past the drafter's cutoff
  if (state) {  // graph replay, span row blockIdx.y: tokens = position + 1 + row; q / w / scores of that row
    pools = (state[1] + 1 + static_cast<int>(blockIdx.y)) / kPool;
    q += static_cast<long long>(blockIdx.y) * kHeads * kDim;
    w += static_cast<long long>(blockIdx.y) * kHeads;
    scores += static_cast<long long>(blockIdx.y) * scores_ld;
  }
  // live_only (MIRAGE_GLM53_POOL_LIVE): a CTA none of whose warps has a pool of the live context returns before the
  // query's staging (the grid is sized for --max-tokens at capture); every pool keeps its warp, so the same scores
  if (live_only && static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x / 32) >= pools) return;
  __shared__ float qt[kDim][kHeads];
  __shared__ float wh[kHeads];
  for (int i = threadIdx.x; i < kDim * kHeads; i += blockDim.x) {
    const int h = i / kDim, d = i % kDim;
    qt[d][h] = __bfloat162float(q[i]);
  }
  // n_heads ** -0.5 and head_dim ** -0.5 as the FP32 constants the official Python floats round to
  constexpr float kWeightScale = 0.17677669529663688f;   // 32 ** -0.5
  constexpr float kSoftmaxScale = 0.08838834764831845f;  // 128 ** -0.5
  if (threadIdx.x < kHeads) wh[threadIdx.x] = __bfloat162float(w[threadIdx.x]) * kWeightScale;
  __syncthreads();
  const int warps = blockDim.x / 32, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (int p = blockIdx.x * warps + warp; p < pools; p += gridDim.x * warps) {
    const __nv_bfloat16* k = keys + static_cast<long long>(p) * kDim;
    float dot = 0.0f;
#pragma unroll 8
    for (int d = 0; d < kDim; ++d) dot = fmaf(qt[d][lane], __bfloat162float(k[d]), dot);
    float v = wh[lane] * fmaxf(dot * kSoftmaxScale, 0.0f);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
    if (lane == 0) scores[p] = v;
  }
}

// Order-preserving map of an FP32 score to uint32 (larger float -> larger key; NaN never produced here).
__device__ __forceinline__ unsigned orderable(float f) {
  const unsigned u = __float_as_uint(f);
  return (u & 0x80000000U) ? ~u : (u | 0x80000000U);
}

// One CTA. Radix select on the 32-bit orderable score: the k-th largest key K*; then every pool with key > K*,
// plus the lowest-index pools with key == K* until k. Writes the selected pools' tokens (ascending pool order),
// then the tail tokens, then -1.
constexpr int kSelThreads = 1024;
__global__ void __launch_bounds__(kSelThreads) select_topk(const float* __restrict__ scores, int pools, int k,
                                                           int tail_start, int tail_count, int width,
                                                           int* __restrict__ out, const int* __restrict__ state = nullptr,
                                                           long long scores_ld = 0,
                                                           const int* __restrict__ active = nullptr) {
  glm53_pdl::wait();
  if (active && static_cast<int>(blockIdx.x) >= max(1, *active)) return;  // a verify row past the drafter's cutoff
  if (state) {  // graph replay, span row blockIdx.x: tokens = position + 1 + row
    const int tokens = state[1] + 1 + static_cast<int>(blockIdx.x);
    scores += static_cast<long long>(blockIdx.x) * scores_ld;
    out += static_cast<long long>(blockIdx.x) * width;
    pools = tokens / kPool;
    tail_count = tokens % kPool;
    tail_start = tokens - tail_count;
  }
  __shared__ unsigned hist[256];
  __shared__ unsigned prefix, prefix_mask;
  __shared__ int remaining;
  __shared__ int written, eq_taken;
  if (threadIdx.x == 0) { prefix = 0; prefix_mask = 0; remaining = k; written = 0; eq_taken = 0; }
  __syncthreads();
  const bool all = k >= pools;
  if (!all) {
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
      __syncthreads();
      for (int p = threadIdx.x; p < pools; p += blockDim.x) {
        const unsigned key = orderable(scores[p]);
        if ((key & prefix_mask) == prefix) atomicAdd(&hist[(key >> shift) & 0xffU], 1U);
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        int need = remaining;
        int digit = 255;
        for (; digit > 0; --digit) {
          if (static_cast<int>(hist[digit]) >= need) break;
          need -= static_cast<int>(hist[digit]);
        }
        remaining = need;
        prefix |= static_cast<unsigned>(digit) << shift;
        prefix_mask |= 0xffU << shift;
      }
      __syncthreads();
    }
  }
  // prefix = K*; `remaining` = how many pools with key == K* to take (the lowest indices).
  const unsigned kstar = prefix;
  const int take_eq = remaining;
  // Ascending pool order, single pass in chunks of blockDim.x with a block-wide exclusive scan per chunk.
  __shared__ int scan[kSelThreads];
  for (int base = 0; base < pools; base += blockDim.x) {
    const int p = base + threadIdx.x;
    int sel = 0, eq = 0;
    if (p < pools) {
      const unsigned key = orderable(scores[p]);
      if (all || key > kstar) sel = 1;
      else if (key == kstar) eq = 1;
    }
    // rank of this pool among the equal-key pools seen so far
    scan[threadIdx.x] = eq;
    __syncthreads();
    for (int off = 1; off < blockDim.x; off <<= 1) {
      const int t = threadIdx.x >= off ? scan[threadIdx.x - off] : 0;
      __syncthreads();
      scan[threadIdx.x] += t;
      __syncthreads();
    }
    const int eq_rank = eq_taken + scan[threadIdx.x] - eq;
    if (eq && eq_rank < take_eq) sel = 1;
    __syncthreads();
    if (threadIdx.x == blockDim.x - 1) eq_taken += scan[threadIdx.x];
    scan[threadIdx.x] = sel;
    __syncthreads();
    for (int off = 1; off < blockDim.x; off <<= 1) {
      const int t = threadIdx.x >= off ? scan[threadIdx.x - off] : 0;
      __syncthreads();
      scan[threadIdx.x] += t;
      __syncthreads();
    }
    if (sel) {
      const int slot = written + scan[threadIdx.x] - 1;
#pragma unroll
      for (int j = 0; j < kPool; ++j) out[kPool * slot + j] = kPool * p + j;
    }
    __syncthreads();
    if (threadIdx.x == blockDim.x - 1) written += scan[threadIdx.x];
    __syncthreads();
  }
  const int used = kPool * written;
  for (int i = threadIdx.x; i < width - used; i += blockDim.x)
    out[used + i] = i < tail_count ? tail_start + i : -1;
}

}  // namespace

extern "C" cudaError_t mirage_glm53_indexer_pool_keys(const void* packed, const void* ape, int first_pool, int pools,
                                                      void* pool_keys_out, cudaStream_t stream) {
  if (pools <= 0) return cudaSuccess;
  glm53_pdl::launch(pool_keys, (pools * 32 + 255) / 256, 256, 0, stream, static_cast<const __nv_bfloat16*>(packed),
                                                          static_cast<const __nv_bfloat16*>(ape), first_pool, pools,
                                                          static_cast<__nv_bfloat16*>(pool_keys_out));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_pool_key_direct(const void* key, const void* gate, const void* ape, int first_pool,
                                                    int pools, void* pool_keys_out, cudaStream_t stream) {
  if (pools <= 0) return cudaSuccess;
  glm53_pdl::launch(pool_keys_direct, (pools * 32 + 255) / 256, 256, 0, stream, static_cast<const __nv_bfloat16*>(key),
                    static_cast<const __nv_bfloat16*>(gate), static_cast<const __nv_bfloat16*>(ape), first_pool, pools,
                    static_cast<__nv_bfloat16*>(pool_keys_out));
  return cudaGetLastError();
}

namespace {
int pool_live_flag = -1;  // -1: unset (MIRAGE_GLM53_POOL_LIVE, default 1)
}  // namespace

extern "C" void mirage_glm53_set_pool_live(int on) { pool_live_flag = on ? 1 : 0; }

extern "C" int mirage_glm53_pool_live() {
  if (pool_live_flag < 0) {
    const char* e = std::getenv("MIRAGE_GLM53_POOL_LIVE");
    pool_live_flag = (e && e[0] == '0') ? 0 : 1;
  }
  return pool_live_flag;
}

extern "C" cudaError_t mirage_glm53_indexer_select(const void* q, const void* w, const void* pool_keys_in, int tokens,
                                                   int index_topk, float* scores_scratch, int* topk_out,
                                                   cudaStream_t stream) {
  if (tokens <= 0 || index_topk % kPool != 0) return cudaErrorInvalidValue;
  const int pools = tokens / kPool;  // complete pools
  if (pools > 0) {
    const int ctas = (pools + 7) / 8 < 1024 ? (pools + 7) / 8 : 1024;
    glm53_pdl::launch(pool_scores, ctas, 256, 0, stream, static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(w),
                                          static_cast<const __nv_bfloat16*>(pool_keys_in), pools, scores_scratch,
                      static_cast<const int*>(nullptr), 0LL, static_cast<const int*>(nullptr), 0);
  }
  const int k = index_topk / kPool;
  const int tail = tokens % kPool;
  glm53_pdl::launch(select_topk, 1, kSelThreads, 0, stream, scores_scratch, pools, k, tokens - tail, tail, index_topk + kPool - 1,
                                             topk_out, static_cast<const int*>(nullptr), 0LL, static_cast<const int*>(nullptr));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_indexer_select_rows(const void* q, const void* w, const void* pool_keys_in,
                                                        const int* state, int rows, int max_pools, int index_topk,
                                                        float* scores_scratch, int* topk_out, const int* active,
                                                        cudaStream_t stream) {
  if (rows <= 0 || rows > 16 || max_pools <= 0 || index_topk % kPool != 0) return cudaErrorInvalidValue;
  const int ctas = (max_pools + 7) / 8 < 1024 ? (max_pools + 7) / 8 : 1024;
  const int live = mirage_glm53_pool_live();
  glm53_pdl::launch(pool_scores, dim3(ctas, rows), 256, 0, stream, static_cast<const __nv_bfloat16*>(q),
                                                    static_cast<const __nv_bfloat16*>(w),
                                                    static_cast<const __nv_bfloat16*>(pool_keys_in), max_pools,
                                                    scores_scratch, state, static_cast<long long>(max_pools), active,
                                                    live);
  glm53_pdl::launch(select_topk, rows, kSelThreads, 0, stream, scores_scratch, 0, index_topk / kPool, 0, 0, index_topk + kPool - 1,
                                                topk_out, state, static_cast<long long>(max_pools), active);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_indexer_select_dev(const void* q, const void* w, const void* pool_keys_in,
                                                       const int* state, int max_pools, int index_topk,
                                                       float* scores_scratch, int* topk_out, cudaStream_t stream) {
  return mirage_glm53_indexer_select_rows(q, w, pool_keys_in, state, 1, max_pools, index_topk, scores_scratch,
                                          topk_out, nullptr, stream);
}
