// GLM-5.3-Flash DSA indexer, exact-order many-row kernels (fast prefill phase 1; the design's "Tier A": the same
// arithmetic as indexer.cu's pool_scores + select_topk for every output element, bit for bit, restructured for
// throughput; gated by backend/tests/idx_exact_test.cu against those kernels).
//
//   idx_score_exact  a register-tiled CUDA-core GEMM: one CTA = 4 rows x 32 heads x 128 pools, d in 32-wide chunks
//                    staged through shared memory. Each (row, head, pool) dot is pool_scores' chain,
//                    dot = fmaf(q[d], k[d], dot) for d = 0 .. 127 from 0.0f (q, k BF16 widened exactly). Epilogue per
//                    (row, pool): v_h = wh_h x max(dot_h x 128^-0.5, 0) with wh_h = float(w_h) x 32^-0.5 (FP32
//                    products, pool_scores' constants), then the 32 heads summed in pool_scores' xor-butterfly order
//                    (16, 8, 4, 2, 1): a thread holds heads j, j + 4, ..., j + 28 (j = lane & 3) and forms the xor-16 /
//                    8 / 4 levels in registers, the xor-2 / 1 levels by shuffles within its 4-lane group. FP32 addition
//                    is commutative, so every partial sum equals the reference's. Explicit __fmul_rn / __fadd_rn:
//                    nothing in the epilogue is left to the compiler's contraction.
//   idx_sel_*        select_topk's selection as five launches over many CTAs per row: three histogram levels (11, 11
//                    and 10 bits of the orderable key, the same map) give K* (the k-th largest key) and how many keys
//                    equal to K* to take, which is the reference's radix result in another digit split (both are
//                    defined by the multiset of keys alone); a count pass (per CTA: keys > K*, keys == K*); a write pass
//                    (each CTA places its selected pools at the offset the earlier CTAs' counts give, ascending, ties
//                    in index order). The output is select_topk's: the k pools with the largest keys, ties to the
//                    lower pool, their tokens 4p .. 4p + 3 in ascending pool order, then the tail pool's tokens, then
//                    -1 to index_topk + 3 entries; every pool when k >= pools.
// Rows past *active (a verify's cutoff) are skipped as the reference skips them. Workspace per row
// (mirage_glm53_indexer_exact_ws_bytes): the three histograms (zeroed by idx_score_exact each call), K* / take, and two
// counts per selection CTA.
#include "mirage/backends/glm53_flash/pdl.cuh"
#include "mirage/backends/glm53_flash/indexer.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace {

constexpr int kDim = 128;
constexpr int kHeads = 32;
constexpr int kPool = 4;
// n_heads ** -0.5 and head_dim ** -0.5: indexer.cu pool_scores' FP32 constants
constexpr float kWeightScale = 0.17677669529663688f;
constexpr float kSoftmaxScale = 0.08838834764831845f;

__device__ __forceinline__ unsigned orderable(float f) {  // indexer.cu's map: larger float -> larger key
  const unsigned u = __float_as_uint(f);
  return (u & 0x80000000U) ? ~u : (u | 0x80000000U);
}
// a 32-bit word of two BF16 (element 0 in the low half) -> the two floats, exactly (as __bfloat162float)
__device__ __forceinline__ float bf_lo(unsigned v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf_hi(unsigned v) { return __uint_as_float(v & 0xffff0000U); }

// ------------------------------------------------------------------------------------------------------ scores
constexpr int kSRows = 4;        // rows per CTA
constexpr int kSPools = 128;     // pools per CTA
constexpr int kSD = 32;          // d per shared chunk
constexpr int kSThreads = 256;   // warp w: row w / 2, pools (w % 2) * 64 + g + 8 p (g = lane / 4, p = 0 .. 7)
constexpr int kKPitch = kSD + 8; // BF16 per pool row in shared: 64 B of keys + 16 B (rows 8 apart hit other banks)

// selection workspace layout per row (u32 words)
constexpr int kBins = 2048;
constexpr int kHistWords = 3 * kBins;          // levels 1 (bits 31 .. 21), 2 (20 .. 10), 3 (9 .. 0: 1024 bins used)
constexpr int kResWord = kHistWords;           // [K*, take]
constexpr int kCntWord = kHistWords + 4;       // per selection CTA: [keys > K*, keys == K*]
constexpr int kSelPools = 8192;                // pools per selection CTA
constexpr int kSelThreads = 256;

__global__ void __launch_bounds__(kSThreads, 2)
    idx_score_exact(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ w,
                    const __nv_bfloat16* __restrict__ keys, const int* __restrict__ state, int rows, int max_pools,
                    float* __restrict__ scores, long long scores_ld, const int* __restrict__ active,
                    unsigned* __restrict__ ws, long long ws_row) {
  glm53_pdl::wait();
  __shared__ __align__(16) float qs[kSRows][kSD][kHeads];       // the chunk's q, heads in slot (h % 4) * 8 + h / 4
  __shared__ __align__(16) __nv_bfloat16 ks[kSPools][kKPitch];  // the chunk's keys of the tile's pools
  __shared__ float whs[kSRows][kHeads];
  int live = rows;
  if (active) live = min(live, max(1, *active));
  const int r0 = static_cast<int>(blockIdx.x) * kSRows, p0 = static_cast<int>(blockIdx.y) * kSPools;
  if (r0 >= live) return;
  const int nr = min(kSRows, live - r0);
  if (ws && blockIdx.y == 0)  // this call's selection histograms start at zero (idx_sel_hist adds into them)
    for (int r = 0; r < nr; ++r)
      for (int i = threadIdx.x; i < kHistWords; i += kSThreads) ws[static_cast<long long>(r0 + r) * ws_row + i] = 0U;
  const int pos = state[1];
  const int pmax = min(max_pools, (pos + r0 + nr) / kPool);  // the group's last row (tokens pos + 1 + row) has the most
  if (p0 >= pmax) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int rr = warp >> 1, half = (warp & 1) * 64, g = lane >> 2, j = lane & 3;
  if (threadIdx.x < kSRows * kHeads) {
    const int r = static_cast<int>(threadIdx.x) / kHeads, h = static_cast<int>(threadIdx.x) % kHeads;
    whs[r][h] = r < nr ? __fmul_rn(__bfloat162float(w[static_cast<long long>(r0 + r) * kHeads + h]), kWeightScale) : 0.0f;
  }
  float acc[8][8];  // [slot i: head j + 4 i][p: pool half + g + 8 p]
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int p = 0; p < 8; ++p) acc[i][p] = 0.0f;
  for (int dc = 0; dc < kDim; dc += kSD) {
    __syncthreads();  // the previous chunk's shared reads are done
    for (int v = threadIdx.x; v < kSPools * (kSD / 8); v += kSThreads) {  // keys: 16-byte pieces
      const int p = v / (kSD / 8), c = v % (kSD / 8);
      uint4 x = make_uint4(0U, 0U, 0U, 0U);
      if (p0 + p < max_pools) x = *reinterpret_cast<const uint4*>(keys + static_cast<long long>(p0 + p) * kDim + dc + 8 * c);
      *reinterpret_cast<uint4*>(&ks[p][8 * c]) = x;
    }
    for (int v = threadIdx.x; v < kSRows * kHeads * (kSD / 8); v += kSThreads) {  // q: 8 d of one (row, head) each
      const int c = v % (kSD / 8), rh = v / (kSD / 8), r = rh / kHeads, h = rh % kHeads;
      const int slot = (h & 3) * 8 + (h >> 2);
      uint4 x = make_uint4(0U, 0U, 0U, 0U);
      if (r < nr) x = *reinterpret_cast<const uint4*>(q + (static_cast<long long>(r0 + r) * kHeads + h) * kDim + dc + 8 * c);
      const unsigned u[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        qs[r][8 * c + 2 * e][slot] = bf_lo(u[e]);
        qs[r][8 * c + 2 * e + 1][slot] = bf_hi(u[e]);
      }
    }
    __syncthreads();
#pragma unroll 2
    for (int d = 0; d < kSD; d += 2) {
      float qa[8], qb[8];
      {
        const float4 a0 = *reinterpret_cast<const float4*>(&qs[rr][d][j * 8]);
        const float4 a1 = *reinterpret_cast<const float4*>(&qs[rr][d][j * 8 + 4]);
        const float4 b0 = *reinterpret_cast<const float4*>(&qs[rr][d + 1][j * 8]);
        const float4 b1 = *reinterpret_cast<const float4*>(&qs[rr][d + 1][j * 8 + 4]);
        qa[0] = a0.x; qa[1] = a0.y; qa[2] = a0.z; qa[3] = a0.w; qa[4] = a1.x; qa[5] = a1.y; qa[6] = a1.z; qa[7] = a1.w;
        qb[0] = b0.x; qb[1] = b0.y; qb[2] = b0.z; qb[3] = b0.w; qb[4] = b1.x; qb[5] = b1.y; qb[6] = b1.z; qb[7] = b1.w;
      }
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const unsigned kk = *reinterpret_cast<const unsigned*>(&ks[half + g + 8 * p][d]);
        const float ka = bf_lo(kk), kb = bf_hi(kk);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i][p] = fmaf(qa[i], ka, acc[i][p]);  // d
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i][p] = fmaf(qb[i], kb, acc[i][p]);  // d + 1
      }
    }
  }
  if (rr >= nr) return;  // a dead row of the group (its slots computed zeros; nothing is written)
  const int pools_row = min(max_pools, (pos + 1 + r0 + rr) / kPool);
  float* out = scores + static_cast<long long>(r0 + rr) * scores_ld;
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __fmul_rn(whs[rr][j + 4 * i], fmaxf(__fmul_rn(acc[i][p], kSoftmaxScale), 0.0f));
    // xor 16 (heads h, h + 16: slots i, i + 4), xor 8 (slots i, i + 2), xor 4 (slots 0, 1), then lanes j ^ 2, j ^ 1
    const float a0 = __fadd_rn(v[0], v[4]), a1 = __fadd_rn(v[1], v[5]), a2 = __fadd_rn(v[2], v[6]),
                a3 = __fadd_rn(v[3], v[7]);
    const float b0 = __fadd_rn(a0, a2), b1 = __fadd_rn(a1, a3);
    float c = __fadd_rn(b0, b1);
    c = __fadd_rn(c, __shfl_xor_sync(0xffffffffU, c, 2));
    c = __fadd_rn(c, __shfl_xor_sync(0xffffffffU, c, 1));
    // the group's 4 lanes hold the same sum; lane j writes pools p = 2 j, 2 j + 1
    const int pool = p0 + half + g + 8 * p;
    if ((p >> 1) == j && pool < pools_row) out[pool] = c;
  }
}

// ------------------------------------------------------------------------------------------------------ selection
// The radix state after `levels` levels of this row's histograms: prefix / mask of the key bits fixed so far and
// `need` (how many keys with that prefix still to take), the reference's (prefix, prefix_mask, remaining). Block-wide;
// every thread returns the same values. Level l: bits [shift(l), shift(l) + width(l)).
__device__ __forceinline__ int level_shift(int l) { return l == 0 ? 21 : l == 1 ? 10 : 0; }
__device__ __forceinline__ int level_bins(int l) { return l == 2 ? 1024 : 2048; }

struct Radix {
  unsigned prefix, mask;
  int need;
};

__device__ Radix derive(const unsigned* __restrict__ hist, int levels, int k) {
  __shared__ unsigned part[kSelThreads];
  __shared__ unsigned s_digit;
  __shared__ int s_need;
  Radix st{0U, 0U, k};
  for (int l = 0; l < levels; ++l) {
    const int bins = level_bins(l), per = bins / kSelThreads;  // 8 or 4 bins per thread, thread 0 = the top bins
    const unsigned* h = hist + l * kBins;
    const int top = bins - 1 - static_cast<int>(threadIdx.x) * per;
    unsigned sum = 0;
    for (int b = 0; b < per; ++b) sum += h[top - b];
    __syncthreads();
    part[threadIdx.x] = sum;
    __syncthreads();
    // exclusive prefix over threads (descending bins): counts above this thread's bins (Hillis-Steele on 256 words)
    for (int off = 1; off < kSelThreads; off <<= 1) {
      const unsigned t = threadIdx.x >= static_cast<unsigned>(off) ? part[threadIdx.x - off] : 0U;
      __syncthreads();
      part[threadIdx.x] += t;
      __syncthreads();
    }
    const unsigned above = part[threadIdx.x] - sum;  // keys in bins above this thread's range
    // the reference walks digits downwards, taking the first digit whose count reaches `need` (digit 0 if none does)
    const unsigned need = static_cast<unsigned>(st.need);
    if (above < need && above + sum >= need) {
      unsigned acc = above;
      int b = 0;
      for (; b < per - 1; ++b) {
        const unsigned c = h[top - b];
        if (acc + c >= need) break;
        acc += c;
      }
      s_digit = static_cast<unsigned>(top - b);
      s_need = static_cast<int>(need - acc);
    } else if (threadIdx.x == kSelThreads - 1 && above + sum < need) {  // no digit reaches need: digit 0 (unreached)
      s_digit = 0U;
      s_need = static_cast<int>(need - (above + sum - h[0]));
    }
    __syncthreads();
    st.prefix |= s_digit << level_shift(l);
    st.mask |= static_cast<unsigned>(bins - 1) << level_shift(l);
    st.need = s_need;
    __syncthreads();
  }
  return st;
}

// tokens and pools of row `row` (the reference: tokens = position + 1 + row), or false when the row is skipped
__device__ __forceinline__ bool row_pools(const int* state, const int* active, int rows, int max_pools, int row,
                                          int& tokens, int& pools) {
  int live = rows;
  if (active) live = min(live, max(1, *active));
  if (row >= live) return false;
  tokens = state[1] + 1 + row;
  pools = min(max_pools, tokens / kPool);
  return true;
}

__device__ __forceinline__ void warp_aggregated_add(unsigned* sh, unsigned bin) {
  const unsigned peers = __match_any_sync(__activemask(), bin);
  if ((threadIdx.x & 31U) == static_cast<unsigned>(__ffs(peers) - 1)) atomicAdd(&sh[bin], static_cast<unsigned>(__popc(peers)));
}

template <int L>  // level 0, 1, 2
__global__ void __launch_bounds__(kSelThreads)
    idx_sel_hist(const float* __restrict__ scores, long long scores_ld, const int* __restrict__ state, int rows,
                 int max_pools, int k, const int* __restrict__ active, unsigned* __restrict__ ws, long long ws_row) {
  glm53_pdl::wait();
  __shared__ unsigned sh[kBins];
  const int row = static_cast<int>(blockIdx.y);
  int tokens = 0, pools = 0;
  if (!row_pools(state, active, rows, max_pools, row, tokens, pools)) return;
  const int base = static_cast<int>(blockIdx.x) * kSelPools;
  if (k >= pools || base >= pools) return;
  unsigned* wr = ws + static_cast<long long>(row) * ws_row;
  const Radix st = derive(wr, L, k);
  constexpr int bins = L == 2 ? 1024 : 2048;
  constexpr int shift = L == 0 ? 21 : L == 1 ? 10 : 0;
  for (int b = threadIdx.x; b < bins; b += kSelThreads) sh[b] = 0U;
  __syncthreads();
  const float* sc = scores + static_cast<long long>(row) * scores_ld;
  const int end = min(pools, base + kSelPools);
  for (int p = base + static_cast<int>(threadIdx.x); p < end; p += kSelThreads) {
    const unsigned key = orderable(sc[p]);
    if ((key & st.mask) == st.prefix) warp_aggregated_add(sh, (key >> shift) & static_cast<unsigned>(bins - 1));
  }
  __syncthreads();
  for (int b = threadIdx.x; b < bins; b += kSelThreads)
    if (sh[b]) atomicAdd(&wr[L * kBins + b], sh[b]);
}

// per CTA: keys > K*, keys == K* (and CTA 0: the row's [K*, take])
__global__ void __launch_bounds__(kSelThreads)
    idx_sel_count(const float* __restrict__ scores, long long scores_ld, const int* __restrict__ state, int rows,
                  int max_pools, int k, const int* __restrict__ active, unsigned* __restrict__ ws, long long ws_row) {
  glm53_pdl::wait();
  __shared__ unsigned red[2][kSelThreads / 32];
  const int row = static_cast<int>(blockIdx.y);
  int tokens = 0, pools = 0;
  if (!row_pools(state, active, rows, max_pools, row, tokens, pools)) return;
  const int base = static_cast<int>(blockIdx.x) * kSelPools;
  if (k >= pools || base >= pools) return;
  unsigned* wr = ws + static_cast<long long>(row) * ws_row;
  const Radix st = derive(wr, 3, k);
  const unsigned kstar = st.prefix;
  const float* sc = scores + static_cast<long long>(row) * scores_ld;
  const int end = min(pools, base + kSelPools);
  unsigned gt = 0, eq = 0;
  for (int p = base + static_cast<int>(threadIdx.x); p < end; p += kSelThreads) {
    const unsigned key = orderable(sc[p]);
    gt += key > kstar;
    eq += key == kstar;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    gt += __shfl_xor_sync(0xffffffffU, gt, off);
    eq += __shfl_xor_sync(0xffffffffU, eq, off);
  }
  if ((threadIdx.x & 31U) == 0) { red[0][threadIdx.x >> 5] = gt; red[1][threadIdx.x >> 5] = eq; }
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned a = 0, b = 0;
    for (int i = 0; i < kSelThreads / 32; ++i) { a += red[0][i]; b += red[1][i]; }
    wr[kCntWord + 2 * blockIdx.x] = a;
    wr[kCntWord + 2 * blockIdx.x + 1] = b;
    if (blockIdx.x == 0) { wr[kResWord] = kstar; wr[kResWord + 1] = static_cast<unsigned>(st.need); }
  }
}

// block-wide exclusive prefix of a 0/1 flag over the CTA's 256 threads (thread order) and the block total
__device__ __forceinline__ unsigned block_prefix(bool flag, unsigned* warp_sums, unsigned& total) {
  const unsigned lane = threadIdx.x & 31U, wid = threadIdx.x >> 5;
  const unsigned ballot = __ballot_sync(0xffffffffU, flag);
  const unsigned in_warp = __popc(ballot & ((1U << lane) - 1U));
  __syncthreads();
  if (lane == 0) warp_sums[wid] = __popc(ballot);
  __syncthreads();
  unsigned before = 0, all = 0;
  for (unsigned i = 0; i < kSelThreads / 32; ++i) {
    const unsigned c = warp_sums[i];
    before += i < wid ? c : 0U;
    all += c;
  }
  total = all;
  return before + in_warp;
}

__global__ void __launch_bounds__(kSelThreads)
    idx_sel_write(const float* __restrict__ scores, long long scores_ld, const int* __restrict__ state, int rows,
                  int max_pools, int k, int width, const int* __restrict__ active, const unsigned* __restrict__ ws,
                  long long ws_row, int* __restrict__ out_base) {
  glm53_pdl::wait();
  __shared__ unsigned warp_sums[kSelThreads / 32];
  const int row = static_cast<int>(blockIdx.y);
  int tokens = 0, pools = 0;
  if (!row_pools(state, active, rows, max_pools, row, tokens, pools)) return;
  int* out = out_base + static_cast<long long>(row) * width;
  const bool all = k >= pools;
  const int used = kPool * (all ? pools : k);
  if (blockIdx.x == 0) {  // the tail pool's tokens, then -1 (select_topk's last loop)
    const int tail_count = tokens % kPool, tail_start = tokens - tail_count;
    for (int i = threadIdx.x; i < width - used; i += kSelThreads) out[used + i] = i < tail_count ? tail_start + i : -1;
  }
  const int base = static_cast<int>(blockIdx.x) * kSelPools;
  if (base >= pools) return;
  const int end = min(pools, base + kSelPools);
  if (all) {  // every complete pool, ascending
    for (int p = base + static_cast<int>(threadIdx.x); p < end; p += kSelThreads)
#pragma unroll
      for (int jj = 0; jj < kPool; ++jj) out[kPool * p + jj] = kPool * p + jj;
    return;
  }
  const unsigned* wr = ws + static_cast<long long>(row) * ws_row;
  const unsigned kstar = wr[kResWord];
  const unsigned take = wr[kResWord + 1];
  unsigned gt_before = 0, eq_before = 0;
  for (int c = 0; c < static_cast<int>(blockIdx.x); ++c) {
    gt_before += wr[kCntWord + 2 * c];
    eq_before += wr[kCntWord + 2 * c + 1];
  }
  unsigned eq_seen = eq_before;                                  // ties at pools below this chunk
  unsigned sel_seen = gt_before + min(eq_before, take);          // selected pools below this chunk
  const float* sc = scores + static_cast<long long>(row) * scores_ld;
  for (int c0 = base; c0 < end; c0 += kSelThreads) {
    const int p = c0 + static_cast<int>(threadIdx.x);
    unsigned key = 0;
    if (p < end) key = orderable(sc[p]);
    const bool is_gt = p < end && key > kstar, is_eq = p < end && key == kstar;
    unsigned eq_total = 0;
    const unsigned eq_rank = eq_seen + block_prefix(is_eq, warp_sums, eq_total);
    const bool sel = is_gt || (is_eq && eq_rank < take);
    unsigned sel_total = 0;
    const unsigned slot = sel_seen + block_prefix(sel, warp_sums, sel_total);
    if (sel)
#pragma unroll
      for (int jj = 0; jj < kPool; ++jj) out[kPool * slot + jj] = kPool * p + jj;
    eq_seen += eq_total;
    sel_seen += sel_total;
  }
}

}  // namespace

extern "C" size_t mirage_glm53_indexer_exact_ws_bytes(int max_pools) {
  const int ctas = max_pools > 0 ? (max_pools + kSelPools - 1) / kSelPools : 1;
  return sizeof(unsigned) * (static_cast<size_t>(kCntWord) + 2 * static_cast<size_t>(ctas));
}

extern "C" cudaError_t mirage_glm53_indexer_select_rows_exact(const void* q, const void* w, const void* pool_keys_in,
                                                              const int* state, int rows, int max_pools, int index_topk,
                                                              float* scores_scratch, int* topk_out, const int* active,
                                                              void* ws, cudaStream_t stream) {
  if (rows <= 0 || rows > 16 || max_pools <= 0 || index_topk < kPool || index_topk % kPool != 0 || !ws)
    return cudaErrorInvalidValue;
  const long long ld = max_pools;
  const long long ws_row = static_cast<long long>(mirage_glm53_indexer_exact_ws_bytes(max_pools) / sizeof(unsigned));
  auto* wsu = static_cast<unsigned*>(ws);
  const int k = index_topk / kPool, width = index_topk + kPool - 1;
  const dim3 sgrid((rows + kSRows - 1) / kSRows, (max_pools + kSPools - 1) / kSPools);
  glm53_pdl::launch(idx_score_exact, sgrid, kSThreads, 0, stream, static_cast<const __nv_bfloat16*>(q),
                    static_cast<const __nv_bfloat16*>(w), static_cast<const __nv_bfloat16*>(pool_keys_in), state, rows,
                    max_pools, scores_scratch, ld, active, wsu, ws_row);
  const dim3 grid((max_pools + kSelPools - 1) / kSelPools, rows);
  glm53_pdl::launch(idx_sel_hist<0>, grid, kSelThreads, 0, stream, static_cast<const float*>(scores_scratch), ld, state,
                    rows, max_pools, k, active, wsu, ws_row);
  glm53_pdl::launch(idx_sel_hist<1>, grid, kSelThreads, 0, stream, static_cast<const float*>(scores_scratch), ld, state,
                    rows, max_pools, k, active, wsu, ws_row);
  glm53_pdl::launch(idx_sel_hist<2>, grid, kSelThreads, 0, stream, static_cast<const float*>(scores_scratch), ld, state,
                    rows, max_pools, k, active, wsu, ws_row);
  glm53_pdl::launch(idx_sel_count, grid, kSelThreads, 0, stream, static_cast<const float*>(scores_scratch), ld, state,
                    rows, max_pools, k, active, wsu, ws_row);
  glm53_pdl::launch(idx_sel_write, grid, kSelThreads, 0, stream, static_cast<const float*>(scores_scratch), ld, state,
                    rows, max_pools, k, width, active, static_cast<const unsigned*>(wsu), ws_row, topk_out);
  return cudaGetLastError();
}

// Test entry (idx_exact_test): the selection alone on scores the caller wrote (the rows' live pools, row stride
// max_pools), its histograms zeroed here (idx_score_exact zeroes them in the engine's path). The same five launches.
extern "C" cudaError_t mirage_glm53_indexer_select_scores_exact(const float* scores, const int* state, int rows,
                                                                int max_pools, int index_topk, int* topk_out,
                                                                const int* active, void* ws, cudaStream_t stream) {
  if (rows <= 0 || rows > 16 || max_pools <= 0 || index_topk < kPool || index_topk % kPool != 0 || !ws)
    return cudaErrorInvalidValue;
  const long long ld = max_pools;
  const long long ws_row = static_cast<long long>(mirage_glm53_indexer_exact_ws_bytes(max_pools) / sizeof(unsigned));
  auto* wsu = static_cast<unsigned*>(ws);
  const int k = index_topk / kPool, width = index_topk + kPool - 1;
  for (int r = 0; r < rows; ++r) {
    const cudaError_t e = cudaMemsetAsync(wsu + r * ws_row, 0, kHistWords * sizeof(unsigned), stream);
    if (e != cudaSuccess) return e;
  }
  const dim3 grid((max_pools + kSelPools - 1) / kSelPools, rows);
  glm53_pdl::launch(idx_sel_hist<0>, grid, kSelThreads, 0, stream, scores, ld, state, rows, max_pools, k, active, wsu, ws_row);
  glm53_pdl::launch(idx_sel_hist<1>, grid, kSelThreads, 0, stream, scores, ld, state, rows, max_pools, k, active, wsu, ws_row);
  glm53_pdl::launch(idx_sel_hist<2>, grid, kSelThreads, 0, stream, scores, ld, state, rows, max_pools, k, active, wsu, ws_row);
  glm53_pdl::launch(idx_sel_count, grid, kSelThreads, 0, stream, scores, ld, state, rows, max_pools, k, active, wsu, ws_row);
  glm53_pdl::launch(idx_sel_write, grid, kSelThreads, 0, stream, scores, ld, state, rows, max_pools, k, width, active,
                    static_cast<const unsigned*>(wsu), ws_row, topk_out);
  return cudaGetLastError();
}
