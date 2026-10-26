// Indexer of the V4.1 index sources (layers 2, 8, 14, 20, 24, 28, 32, 36) for
// the full rows of a span on one TP rank (query split, S5), and the test
// placeholder Indexer ops.
//
// Rank r scores the rows it owns, owner(p) = (p / 2048) % world (one or two runs
// of consecutive positions per span of <= 4,096 rows). Per
// owned row the prefill reproduces the decode step (V4's long_context_v41.h) of
// EVERY rank (I = 32 / world index heads per rank):
//   index q  = FP4(index_rope(fp8_gemm(q_lora_fp8, index_wq_b share h)))  h < world
//              (cubin twin at that rank's N = 128 I, glue index_rope, admitted
//              FP4 quant cubin)
//   weights  = weights_proj share h GEMV (cuBLAS gemvx Tx 32, m = I, raw bf16)
//   scores   = ops.scores (dense) or ops.scores_candidates (layers 24/28/32/36,
//              inside layer 20's candidate blocks): V4's fused entries, bit for
//              bit the decode's BF16 all-reduce of the ranks' partials (world 4:
//              world_ops, the R4 fold of four 8-head partials)
//   layer 20 = ops.candidate_blocks; every index source = ops.index_topk
// then the ranks all-gather the lists (int32 rows; no score crosses the link).
// The ops are per query, so M rows equal M decode calls with queries = 1. A
// score tile is capped by kMirageV41ScoreTileBytes and selected in batches that
// fit the scratch caps (Rule H3).
#include "prefill_common_v41.cuh"
#include "prefill_internal_v41.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>

namespace mirage_v41_prefill {
namespace {

constexpr int kTopK = 512;
constexpr int kBlocks = 2048;
constexpr int kBlockSize = 8;

__global__ void pad_rows(int* rows, int width, const int* counts, int count_rows) {
  const int row = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= count_rows || i >= width) return;
  if (i >= counts[row]) rows[static_cast<std::size_t>(row) * width + i] = -1;
}

// Rows that do not select (c = (p + 1) / ratio <= 512 visible compressed rows,
// the decode's `select` false): the list is every visible row ascending, as
// index_topk emits it at k = c (and the decode's topk_prefix_kernel), -1 after;
// layer 20's candidate blocks are every block ascending (candidate_blocks at
// k = ceil(c / 8) <= 64), -1 after. Row r of `lists` / `blocks` is position p0 + r.
__global__ void prefix_lists_kernel(int* lists, long long p0, int ratio) {
  const int row = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= kTopK) return;
  const long long c = (p0 + row + 1) / ratio;
  lists[static_cast<std::size_t>(row) * kTopK + i] = i < c ? i : -1;
}
__global__ void prefix_blocks_kernel(int* blocks, long long p0, int ratio) {
  const int row = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= kBlocks) return;
  const long long c = (p0 + row + 1) / ratio;
  blocks[static_cast<std::size_t>(row) * kBlocks + i] = i < (c + kBlockSize - 1) / kBlockSize ? i : -1;
}

__global__ void count_blocks_kernel(const int* blocks, int rows, int* counts) {
  const int row = static_cast<int>(blockIdx.x);
  __shared__ int total;
  if (threadIdx.x == 0) total = 0;
  __syncthreads();
  int n = 0;
  for (int i = static_cast<int>(threadIdx.x); i < kBlocks; i += static_cast<int>(blockDim.x))
    n += blocks[static_cast<std::size_t>(row) * kBlocks + i] >= 0 ? 1 : 0;
  atomicAdd(&total, n);
  __syncthreads();
  if (threadIdx.x == 0 && row < rows) counts[row] = total;
}

// -------------------------------------------------------- placeholder ops
__device__ __forceinline__ long long query_position(const void* cursor, long long position, int s) {
  return (cursor != nullptr ? static_cast<long long>(*static_cast<const unsigned long long*>(cursor)) : position) + s;
}
__device__ __forceinline__ int visible(long long p, int ratio, int rows) {
  const long long c = (p + 1) / ratio;
  return static_cast<int>(c < rows ? c : rows);
}
__device__ __forceinline__ unsigned short sort_key(unsigned short bits) {
  return (bits & 0x8000U) ? static_cast<unsigned short>(~bits) : static_cast<unsigned short>(bits | 0x8000U);
}
constexpr unsigned short kNegInfBits = 0xff80U;

// Score of query s (q row qs, scaled weights ws) against key t.
__device__ float placeholder_score(const float (&qs)[16][128], const float (&ws)[16], const __nv_bfloat16* key) {
  float k[128];
  const auto* kr = reinterpret_cast<const uint4*>(key);
#pragma unroll
  for (int v = 0; v < 16; ++v) {
    const uint4 u = kr[v];
    k[v * 8 + 0] = bf_lo(u.x); k[v * 8 + 1] = bf_hi(u.x);
    k[v * 8 + 2] = bf_lo(u.y); k[v * 8 + 3] = bf_hi(u.y);
    k[v * 8 + 4] = bf_lo(u.z); k[v * 8 + 5] = bf_hi(u.z);
    k[v * 8 + 6] = bf_lo(u.w); k[v * 8 + 7] = bf_hi(u.w);
  }
  float sum = 0.0F;
  for (int h = 0; h < 16; ++h) {
    float logit = 0.0F;
#pragma unroll
    for (int d = 0; d < 128; ++d) logit = fma_rn(qs[h][d], k[d], logit);
    const float l = __bfloat162float(__float2bfloat16_rn(logit));
    const float relu = l > 0.0F ? l : (l != l ? l : 0.0F);
    sum = add_rn(sum, __bfloat162float(__float2bfloat16_rn(mul_rn(relu, ws[h]))));
  }
  return sum;
}

// Both halves of query s: q0/q1 bf16 [queries][16][128], w0/w1 bf16 [queries][16].
struct QueryHalves {
  const __nv_bfloat16* q[2];
  const __nv_bfloat16* w[2];
};
__device__ void load_query(const QueryHalves& in, int s, float (&qs)[2][16][128], float (&ws)[2][16]) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat16* qr = in.q[h] + static_cast<std::size_t>(s) * 16 * 128;
    for (int i = static_cast<int>(threadIdx.x); i < 16 * 128; i += static_cast<int>(blockDim.x))
      qs[h][i / 128][i % 128] = __bfloat162float(qr[i]);
    if (threadIdx.x < 16)
      ws[h][threadIdx.x] = __bfloat162float(__float2bfloat16_rn(
          mul_rn(__bfloat162float(in.w[h][static_cast<std::size_t>(s) * 16 + threadIdx.x]), 1.0F / 64.0F)));
  }
  __syncthreads();
}
// The all-reduced score of the two halves: bf16(bf16(partial0) + bf16(partial1)).
__device__ __nv_bfloat16 fused_score(const float (&qs)[2][16][128], const float (&ws)[2][16],
                                     const __nv_bfloat16* key) {
  const float p0 = __bfloat162float(__float2bfloat16_rn(placeholder_score(qs[0], ws[0], key)));
  const float p1 = __bfloat162float(__float2bfloat16_rn(placeholder_score(qs[1], ws[1], key)));
  return __float2bfloat16_rn(add_rn(p0, p1));
}

__global__ void __launch_bounds__(128) placeholder_dense(QueryHalves in, const __nv_bfloat16* keys, int rows,
                                                         int ratio, const void* cursor, long long position,
                                                         int col_begin, int col_end, __nv_bfloat16* out,
                                                         int out_stride) {
  __shared__ float qs[2][16][128];
  __shared__ float ws[2][16];
  const int s = static_cast<int>(blockIdx.y);
  load_query(in, s, qs, ws);
  const int t = col_begin + static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  if (t >= col_end) return;
  const int c = visible(query_position(cursor, position, s), ratio, rows);
  __nv_bfloat16 value = __ushort_as_bfloat16(kNegInfBits);
  if (t < c) value = fused_score(qs, ws, keys + static_cast<std::size_t>(t) * 128);
  out[static_cast<std::size_t>(s) * out_stride + (t - col_begin)] = value;
}

__global__ void __launch_bounds__(128) placeholder_compact(QueryHalves in, const __nv_bfloat16* keys, int rows,
                                                           int ratio, const void* cursor, long long position,
                                                           const int* blocks, int block_stride,
                                                           const int* block_counts, int max_blocks,
                                                           __nv_bfloat16* out, int out_stride) {
  __shared__ float qs[2][16][128];
  __shared__ float ws[2][16];
  const int s = static_cast<int>(blockIdx.y);
  load_query(in, s, qs, ws);
  const int e = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  if (e >= kBlockSize * max_blocks) return;
  const int c = visible(query_position(cursor, position, s), ratio, rows);
  const int j = e / kBlockSize;
  __nv_bfloat16 value = __ushort_as_bfloat16(kNegInfBits);
  if (j < block_counts[s]) {
    const int t = blocks[static_cast<std::size_t>(s) * block_stride + j] * kBlockSize + e % kBlockSize;
    if (t < c) value = fused_score(qs, ws, keys + static_cast<std::size_t>(t) * 128);
  }
  out[static_cast<std::size_t>(s) * out_stride + e] = value;
}

// Block-wide exclusive scan (256 threads).
__device__ __forceinline__ int block_exclusive_scan(int value, int* total) {
  __shared__ int warp_sums[8];
  const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
  int inclusive = value;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int n = __shfl_up_sync(0xffffffffU, inclusive, o);
    if (lane >= o) inclusive += n;
  }
  if (lane == 31) warp_sums[warp] = inclusive;
  __syncthreads();
  int base = 0, all = 0;
  for (int i = 0; i < 8; ++i) {
    if (i < warp) base += warp_sums[i];
    all += warp_sums[i];
  }
  __syncthreads();
  *total = all;
  return base + inclusive - value;
}

// Radix select over 16-bit keys (256 threads): the threshold key with fewer
// than k keys above it and >= k at or above it; *greater = keys above it.
// Keys equal to `skip` never count (absent elements).
template <class Get>
__device__ unsigned select_threshold(Get get, int n, int k, int* greater) {
  __shared__ int histogram[256];
  __shared__ unsigned prefix_shared;
  __shared__ int remaining_shared;
  unsigned prefix = 0;
  int remaining = k;
  for (int pass = 0; pass < 2; ++pass) {
    const int shift = pass == 0 ? 8 : 0;
    histogram[threadIdx.x] = 0;
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < n; i += 256) {
      const unsigned key = get(i);
      if (key == 0U) continue;  // absent
      if (pass == 1 && (key >> 8) != (prefix >> 8)) continue;
      atomicAdd(&histogram[(key >> shift) & 255U], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int acc = 0, bin = 255;
      for (; bin >= 0; --bin) {
        if (acc + histogram[bin] >= remaining) break;
        acc += histogram[bin];
      }
      if (bin < 0) bin = 0;
      prefix_shared = prefix | (static_cast<unsigned>(bin) << shift);
      remaining_shared = remaining - acc;
    }
    __syncthreads();
    prefix = prefix_shared;
    remaining = remaining_shared;
    __syncthreads();
  }
  *greater = k - remaining;
  return prefix;
}

// Emits map(i) for i < n ascending with key > threshold, plus the first
// `equal_needed` with key == threshold; returns the number emitted.
template <class Get, class Map>
__device__ int emit_selected(Get get, Map map, int n, unsigned threshold, int equal_needed, int* out) {
  __shared__ int base_shared, equal_shared;
  if (threadIdx.x == 0) {
    base_shared = 0;
    equal_shared = 0;
  }
  __syncthreads();
  for (int start = 0; start < n; start += 256) {
    const int i = start + static_cast<int>(threadIdx.x);
    const unsigned key = i < n ? get(i) : 0U;
    const bool present = key != 0U;
    const bool greater = present && key > threshold;
    const bool equal = present && key == threshold;
    int equal_total = 0;
    const int equal_rank = block_exclusive_scan(equal ? 1 : 0, &equal_total);
    const bool take = greater || (equal && equal_shared + equal_rank < equal_needed);
    int taken_total = 0;
    const int position = block_exclusive_scan(take ? 1 : 0, &taken_total);
    if (take) out[base_shared + position] = map(i);
    __syncthreads();
    if (threadIdx.x == 0) {
      base_shared += taken_total;
      equal_shared += equal_total;
    }
    __syncthreads();
  }
  return base_shared;
}

__global__ void __launch_bounds__(256) placeholder_topk(const unsigned short* scores, int score_stride,
                                                        const int* blocks, int block_stride,
                                                        const int* block_counts, int rows, int ratio,
                                                        const void* cursor, long long position, int* topk,
                                                        int topk_stride, int* counts) {
  const int s = static_cast<int>(blockIdx.x);
  const int c = visible(query_position(cursor, position, s), ratio, rows);
  const unsigned short* row = scores + static_cast<std::size_t>(s) * score_stride;
  int* out = topk + static_cast<std::size_t>(s) * topk_stride;
  const int k = c < kTopK ? c : kTopK;
  int emitted = 0;
  if (blocks == nullptr) {
    auto get = [row](int i) -> unsigned { return sort_key(row[i]); };
    auto map = [](int i) { return i; };
    int greater = 0;
    const unsigned threshold = select_threshold(get, c, k, &greater);
    emitted = emit_selected(get, map, c, threshold, k - greater, out);
  } else {
      const int* b = blocks + static_cast<std::size_t>(s) * block_stride;
      const int n = kBlockSize * block_counts[s];
      auto position_of = [b](int e) { return b[e / kBlockSize] * kBlockSize + e % kBlockSize; };
      auto get = [row, position_of, c](int e) -> unsigned {
        return position_of(e) < c ? sort_key(row[e]) : 0U;  // positions >= c do not exist
      };
      int greater = 0;
      const unsigned threshold = select_threshold(get, n, k, &greater);
      emitted = emit_selected(get, position_of, n, threshold, k - greater, out);
  }
  for (int i = emitted + static_cast<int>(threadIdx.x); i < topk_stride && i < kTopK; i += 256) out[i] = -1;
  if (threadIdx.x == 0) counts[s] = emitted;
}

__global__ void __launch_bounds__(256) placeholder_blocks(const unsigned short* scores, int score_stride, int rows,
                                                          int ratio, const void* cursor, long long position,
                                                          int* blocks, int block_stride, int* counts) {
  const int s = static_cast<int>(blockIdx.x);
  const int c = visible(query_position(cursor, position, s), ratio, rows);
  const unsigned short* row = scores + static_cast<std::size_t>(s) * score_stride;
  int* out = blocks + static_cast<std::size_t>(s) * block_stride;
  const int nb = (c + kBlockSize - 1) / kBlockSize, last = (c - 1) / kBlockSize;
  constexpr unsigned kNegInfKey = 0x007FU, kPosInfKey = 0xFF80U;
  auto get = [row, c, last](int b) -> unsigned {
    if (b == last) return kPosInfKey;
    unsigned best = 0U;
    for (int t = b * kBlockSize; t < b * kBlockSize + kBlockSize && t < c; ++t) {
      const unsigned key = sort_key(row[t]);
      best = key > best ? key : best;
    }
    return best > kNegInfKey ? best : 0U;  // -inf blocks are dropped (absent)
  };
  auto map = [](int b) { return b; };
  int greater = 0;
  const int k = nb < kBlocks ? nb : kBlocks;
  const unsigned threshold = select_threshold(get, nb, k, &greater);
  const int emitted = emit_selected(get, map, nb, threshold, k - greater, out);
  for (int i = emitted + static_cast<int>(threadIdx.x); i < block_stride && i < kBlocks; i += 256) out[i] = -1;
  if (threadIdx.x == 0) counts[s] = emitted;
}

QueryHalves halves(const void* q0, const void* w0, const void* q1, const void* w1) {
  return {{static_cast<const __nv_bfloat16*>(q0), static_cast<const __nv_bfloat16*>(q1)},
          {static_cast<const __nv_bfloat16*>(w0), static_cast<const __nv_bfloat16*>(w1)}};
}
cudaError_t op_scores(const void* q0, const void* w0, const void* q1, const void* w1, int queries, const void* keys,
                      int rows, int ratio, const void* cursor, long long position, int col_begin, int col_end,
                      void* out, int out_stride, cudaStream_t stream) {
  if (queries <= 0 || col_end <= col_begin) return cudaSuccess;
  placeholder_dense<<<dim3(static_cast<unsigned>((col_end - col_begin + 127) / 128), static_cast<unsigned>(queries)),
                      128, 0, stream>>>(halves(q0, w0, q1, w1), static_cast<const __nv_bfloat16*>(keys), rows, ratio,
                                        cursor, position, col_begin, col_end, static_cast<__nv_bfloat16*>(out),
                                        out_stride);
  return cudaGetLastError();
}
cudaError_t op_scores_candidates(const void* q0, const void* w0, const void* q1, const void* w1, int queries,
                                 const void* keys, int rows, int ratio, const void* cursor, long long position,
                                 const void* blocks, int block_stride, const void* block_counts, int max_blocks,
                                 void* out, int out_stride, cudaStream_t stream) {
  if (queries <= 0 || max_blocks <= 0) return cudaSuccess;
  placeholder_compact<<<dim3(static_cast<unsigned>((kBlockSize * max_blocks + 127) / 128),
                             static_cast<unsigned>(queries)),
                        128, 0, stream>>>(halves(q0, w0, q1, w1), static_cast<const __nv_bfloat16*>(keys), rows,
                                          ratio, cursor, position, static_cast<const int*>(blocks), block_stride,
                                          static_cast<const int*>(block_counts), max_blocks,
                                          static_cast<__nv_bfloat16*>(out), out_stride);
  return cudaGetLastError();
}
unsigned long long op_scratch_bytes(int, int) { return 0; }
cudaError_t op_candidate_blocks(const void* scores, int score_stride, int queries, int rows, int ratio,
                                const void* cursor, long long position, void*, unsigned long long, void* blocks,
                                int block_stride, void* counts, cudaStream_t stream) {
  if (queries <= 0) return cudaSuccess;
  placeholder_blocks<<<static_cast<unsigned>(queries), 256, 0, stream>>>(
      static_cast<const unsigned short*>(scores), score_stride, rows, ratio, cursor, position,
      static_cast<int*>(blocks), block_stride, static_cast<int*>(counts));
  return cudaGetLastError();
}
cudaError_t op_index_topk(const void* scores, int score_stride, const void* blocks, int block_stride,
                          const void* block_counts, int queries, int rows, int ratio, const void* cursor,
                          long long position, void*, unsigned long long, void* topk, int topk_stride, void* counts,
                          cudaStream_t stream) {
  if (queries <= 0) return cudaSuccess;
  placeholder_topk<<<static_cast<unsigned>(queries), 256, 0, stream>>>(
      static_cast<const unsigned short*>(scores), score_stride, static_cast<const int*>(blocks), block_stride,
      static_cast<const int*>(block_counts), rows, ratio, cursor, position, static_cast<int*>(topk), topk_stride,
      static_cast<int*>(counts));
  return cudaGetLastError();
}

const MirageV41IndexerOps kReferenceOps{op_scores, op_scores_candidates, op_scratch_bytes,
                                        op_candidate_blocks, op_scratch_bytes, op_index_topk};

// ------------------------------------------------------- query split (S5)
// owner(p) = (p / B) % world: a pure function of the absolute position (layer
// 24 reads the candidates its own rank computed at layer 20). B = 2048 at
// world 2; at world 4 B = 1024 (P1: a 4,096-row span gives every rank 1,024
// rows instead of two ranks 2,048 and two none; the owner only decides which
// rank computes a row, never its arithmetic). MIRAGE_V41_PREFILL_INDEXER_BLOCK=
// 512|1024|2048 overrides B at world 4 (2048: the pre-P1 split); it must be
// equal on every rank. Anything else fails closed.
int owner_block(int world) {
  if (world != 4) return 2048;
  static const int block = [] {
    const char* text = std::getenv("MIRAGE_V41_PREFILL_INDEXER_BLOCK");
    if (text == nullptr || text[0] == '\0') return 1024;
    const std::string value = text;
    if (value == "512") return 512;
    if (value == "1024") return 1024;
    if (value == "2048") return 2048;
    return 0;
  }();
  return block;
}
// L1: a call of at most span_twin_rows() rows (a verify span; span_rows is the call's
// row count M, equal for every layer of the span, so layers 20 and 24 agree)
// at world 4 uses B = 1 (M <= 4), 2 (M = 5..8) or 4 (M = 9..16, A1b): owner(p) = (p / B) % 4, so
// the four ranks score the span's rows in parallel (w = 4: one row each)
// instead of one rank scoring all of them while three wait at the lists
// all-gather. Still a pure function of the
// position within the call; it only chooses which rank computes a row.
// MIRAGE_V41_SPAN_INDEXER_ROWS=0: the block rule for every call (read per call,
// equal on every rank); anything but unset / 0 / 1 fails closed.
// A1b: calls of 9..16 rows (MIRAGE_V41_PREFILL_ROWS16) use B = 4, so each rank
// owns <= 4 rows and keeps the fused few-row index-q path.
int indexer_block(const IndexerArgs& a) {
  const int block = owner_block(a.world);
  if (block == 0 || a.world != 4 || a.span_rows <= 0 || a.span_rows > span_twin_rows()) return block;
  const char* value = std::getenv("MIRAGE_V41_SPAN_INDEXER_ROWS");
  // Calls of 5..8 rows use B = 2: every rank's rows stay one consecutive run
  // (one key pass per run; single rows would stream the keys once per row).
  if (value == nullptr || (value[0] == '1' && value[1] == '\0'))
    return a.span_rows <= 4 ? 1 : a.span_rows <= 8 ? 2 : 4;
  if (value[0] == '0' && value[1] == '\0') return block;
  return 0;
}
int owner_of(long long position, int world, long long block) {
  return static_cast<int>((position / block) % world);
}
// f(begin, end) for each run [begin, end) of the rows 0 .. rows - 1 (positions
// p0 + i) that `owner` owns, in row order (owner(p) = (p / block) % world).
template <class F>
void for_each_run(long long p0, int rows, int owner, int world, long long block, F&& f) {
  for (int i = 0; i < rows;) {
    const long long position = p0 + i;
    const int end = static_cast<int>(std::min<long long>(rows, (position / block + 1) * block - p0));
    if (owner_of(position, world, block) == owner) f(i, end);
    i = end;
  }
}
int owned_count(long long p0, int rows, int owner, int world, long long block) {
  int n = 0;
  for_each_run(p0, rows, owner, world, block, [&](int begin, int end) { n += end - begin; });
  return n;
}

// Scores, [layer 20: candidate blocks] and top-512 lists of the rows [b, e) (one
// run: consecutive positions) whose q / weights sit at index k0 of the halves.
cudaError_t score_run(const IndexerArgs& a, int b, int e, int k0, cudaStream_t stream) {
  const MirageV41IndexerOps& ops = *a.ops;
  const int heads = 32 / a.world;  // index heads per rank share
  const auto* q = static_cast<const __nv_bfloat16*>(a.index_q);
  const auto* w = static_cast<const __nv_bfloat16*>(a.weights);
  const std::size_t q_share = static_cast<std::size_t>(a.owned) * heads * 128,
                    w_share = static_cast<std::size_t>(a.owned) * heads;
  cudaError_t status = cudaSuccess;
  for (int t0 = b; t0 < e;) {
    const long long first = static_cast<long long>(a.p0) + t0;
    auto columns = [&](int n) { return static_cast<int>((first + n) / a.ratio); };
    auto stride_of = [&](int n) { return a.uses_candidates ? kBlocks * kBlockSize : (columns(n) + 7) / 8 * 8; };
    auto tile_fits = [&](int n) {
      return static_cast<unsigned long long>(n) * stride_of(n) * 2 <= kMirageV41ScoreTileBytes;
    };
    int tile = e - t0;
    while (tile > 1 && !tile_fits(tile)) tile = std::max(1, tile / 2);
    if (!tile_fits(tile)) return cudaErrorInvalidValue;
    const int keys = columns(tile);
    const int stride = stride_of(tile);
    const int k = k0 + (t0 - b);
    const void* qs[4]{};
    const void* ws[4]{};
    for (int h = 0; h < a.world; ++h) {
      qs[h] = q + h * q_share + static_cast<std::size_t>(k) * heads * 128;
      ws[h] = w + h * w_share + static_cast<std::size_t>(k) * heads;
    }
    int* blocks = a.candidates != nullptr ? a.candidates + static_cast<std::size_t>(t0) * kBlocks : nullptr;
    if (a.world == 4 && (a.world_ops == nullptr || a.world_ops->scores == nullptr ||
                         a.world_ops->scores_candidates == nullptr))
      return cudaErrorInvalidValue;
    if (a.uses_candidates)
      status = a.world == 2
                   ? ops.scores_candidates(qs[0], ws[0], qs[1], ws[1], tile, a.keys, keys, a.ratio, nullptr, first,
                                           blocks, kBlocks, a.block_counts + k, kBlocks, a.scores, stride, stream)
                   : a.world_ops->scores_candidates(a.world, qs, ws, tile, a.keys, keys, a.ratio, nullptr, first,
                                                    blocks, kBlocks, a.block_counts + k, kBlocks, a.scores, stride,
                                                    stream);
    else
      status = a.world == 2
                   ? ops.scores(qs[0], ws[0], qs[1], ws[1], tile, a.keys, keys, a.ratio, nullptr, first, 0, keys,
                                a.scores, stride, stream)
                   : a.world_ops->scores(a.world, qs, ws, tile, a.keys, keys, a.ratio, nullptr, first, 0, keys,
                                         a.scores, stride, stream);
    if (status != cudaSuccess) return status;
    mark_stage("indexer_scores", stream);
    // The tile's selection, in batches that fit the scratch caps.
    auto batch_fits = [&](int n) {
      return (!a.candidate_source || ops.candidate_scratch_bytes(n, keys) <= kMirageV41CandidateScratchBytes) &&
             ops.index_topk_scratch_bytes(n, keys) <= kMirageV41TopkScratchBytes;
    };
    for (int u0 = 0; u0 < tile;) {
      int batch = tile - u0;
      while (batch > 1 && !batch_fits(batch)) batch = std::max(1, batch / 2);
      if (!batch_fits(batch)) return cudaErrorInvalidValue;
      const void* scores = static_cast<const unsigned char*>(a.scores) + static_cast<std::size_t>(u0) * stride * 2;
      const long long position = first + u0;
      int* batch_blocks = blocks != nullptr ? blocks + static_cast<std::size_t>(u0) * kBlocks : nullptr;
      int* lists = a.lists + static_cast<std::size_t>(t0 + u0) * kTopK;
      if (a.candidate_source &&
          ((status = ops.candidate_blocks(scores, stride, batch, keys, a.ratio, nullptr, position,
                                          a.candidate_scratch, kMirageV41CandidateScratchBytes, batch_blocks,
                                          kBlocks, a.counts, stream)) != cudaSuccess ||
           (status = pad_after_counts(batch_blocks, kBlocks, a.counts, batch, stream)) != cudaSuccess))
        return status;
      if ((status = ops.index_topk(scores, stride, a.uses_candidates ? batch_blocks : nullptr, kBlocks,
                                   a.uses_candidates ? a.block_counts + k + u0 : nullptr, batch, keys, a.ratio,
                                   nullptr, position, a.topk_scratch, kMirageV41TopkScratchBytes, lists, kTopK,
                                   a.counts, stream)) != cudaSuccess ||
          (status = pad_after_counts(lists, kTopK, a.counts, batch, stream)) != cudaSuccess)
        return status;
      u0 += batch;
    }
    mark_stage("indexer_topk", stream);
    t0 += tile;
  }
  return status;
}

// Index q and raw weights of every rank's share (each with that rank's decode
// arithmetic) for every row `owner` owns, packed in row order, then its scores,
// [candidates] and lists, run by run.
cudaError_t score_owner(const MirageV41Prefill& k, const IndexerArgs& a, int owner, int block, cudaStream_t stream) {
  const int heads = 32 / a.world;  // index heads per rank share
  auto* q = static_cast<__nv_bfloat16*>(a.index_q);
  auto* q_scale_out = static_cast<unsigned char*>(a.index_scale);
  auto* w = static_cast<__nv_bfloat16*>(a.weights);
  const std::size_t q_share = static_cast<std::size_t>(a.owned) * heads * 128,
                    s_share = static_cast<std::size_t>(a.owned) * heads * 4,
                    w_share = static_cast<std::size_t>(a.owned) * heads;
  const auto* q_fp8 = static_cast<const unsigned char*>(a.q_fp8);
  const auto* q_scale = static_cast<const unsigned char*>(a.q_scale);
  const auto* x = static_cast<const __nv_bfloat16*>(a.x);
  const auto* wq_b = static_cast<const unsigned char*>(a.index_wq_b);
  const auto* wq_b_scale = static_cast<const unsigned char*>(a.index_wq_b_scale);
  const auto* proj = static_cast<const __nv_bfloat16*>(a.weights_proj);
  cudaError_t status = cudaSuccess;
  int packed = 0;
  const int n_q = heads * 128;  // index_q GEMM columns of one share
  // L1: the rows of a verify span (<= 8 owned rows) compute every share in one
  // launch per step and run: the index_q GEMM over all 128 * 32 columns with
  // the per-share output split, one RoPE launch over the shares' rows (share
  // stride), the FP4 quant (one launch when the shares' rows are contiguous),
  // and weights_proj on the few-row gemvx (all 32 heads; the per-share gemvx
  // tile ran 8 of its 32 outputs on one CTA). Every element's arithmetic is the
  // per-share call's. MIRAGE_V41_SPAN_INDEX_Q_FUSED=0: the per-share calls
  // (read per call, so a gate can compare both in one process).
  const char* fused_env = std::getenv("MIRAGE_V41_SPAN_INDEX_Q_FUSED");
  const bool fused_enabled = fused_env == nullptr || fused_env[0] != '0';
  const int owned_here = owned_count(a.p0, a.rows, owner, a.world, block);
  if (fused_enabled && owned_here <= 8) {
    const int shares = a.world;
    for_each_run(a.p0, a.rows, owner, a.world, block, [&](int b, int e) {
      if (status != cudaSuccess) return;
      const int n = e - b;
      __nv_bfloat16* q0 = q + static_cast<std::size_t>(packed) * n_q;
      unsigned char* s0 = q_scale_out + static_cast<std::size_t>(packed) * heads * 4;
      if ((status = fp8_gemm_rows(q_fp8 + static_cast<std::size_t>(b) * 1280,
                                  q_scale + static_cast<std::size_t>(b) * 40, wq_b, wq_b_scale, q0, n_q, n_q,
                                  static_cast<long long>(q_share), n, shares * n_q, 1280, a.gemm_scratch, stream)) !=
          cudaSuccess)
        return;
      mark_stage("indexer_q.gemm", stream);
      if ((status = index_rope_rows(q0, heads, a.rope, a.p0 + b, 1, shares * n, stream, n,
                                    static_cast<long long>(q_share))) != cudaSuccess)
        return;
      mark_stage("indexer_q.rope", stream);
      if (static_cast<std::size_t>(n) * n_q == q_share) {  // the shares' rows are contiguous
        status = act_quant(k.fp4_index, q0, q0, s0, 4, shares * n * heads, stream);
      } else {
        for (int h = 0; h < shares && status == cudaSuccess; ++h)
          status = act_quant(k.fp4_index, q0 + h * q_share, q0 + h * q_share, s0 + h * s_share, 4, n * heads, stream);
      }
      if (status != cudaSuccess) return;
      mark_stage("indexer_q.quant", stream);
      if ((status = gemvx_rows(x + static_cast<std::size_t>(b) * 5120, 5120, proj, nullptr, false,
                               w + static_cast<std::size_t>(packed) * heads, nullptr, heads, true, n, shares * heads,
                               5120, 32, stream, heads, static_cast<long long>(w_share))) != cudaSuccess)
        return;
      mark_stage("indexer_q.weights", stream);
      if (a.uses_candidates)
        status = count_blocks(a.candidates + static_cast<std::size_t>(b) * kBlocks, n, a.block_counts + packed, stream);
      packed += n;
    });
  } else {
  for_each_run(a.p0, a.rows, owner, a.world, block, [&](int b, int e) {
    const int n = e - b;
    for (int h = 0; h < a.world && status == cudaSuccess; ++h) {
      __nv_bfloat16* qh = q + h * q_share + static_cast<std::size_t>(packed) * n_q;
      unsigned char* sh = q_scale_out + h * s_share + static_cast<std::size_t>(packed) * heads * 4;
      __nv_bfloat16* wh = w + h * w_share + static_cast<std::size_t>(packed) * heads;
      if ((status = fp8_gemm_rows(q_fp8 + static_cast<std::size_t>(b) * 1280, q_scale + static_cast<std::size_t>(b) * 40,
                                  wq_b + static_cast<std::size_t>(h) * n_q * 1280,
                                  wq_b_scale + static_cast<std::size_t>(h) * heads * 4 * 40, qh, n_q, n_q, 0, n, n_q,
                                  1280, a.gemm_scratch, stream)) == cudaSuccess &&
          (mark_stage("indexer_q.gemm", stream), true) &&
          (status = index_rope_rows(qh, heads, a.rope, a.p0 + b, 1, n, stream)) == cudaSuccess &&
          (mark_stage("indexer_q.rope", stream), true) &&
          (status = act_quant(k.fp4_index, qh, qh, sh, 4, n * heads, stream)) == cudaSuccess &&
          (mark_stage("indexer_q.quant", stream), true))
        status = gemvx(x + static_cast<std::size_t>(b) * 5120, 5120,
                       proj + static_cast<std::size_t>(h) * heads * 5120, false, wh, heads, true, n, heads, 5120,
                       32, stream);
      if (status == cudaSuccess) mark_stage("indexer_q.weights", stream);
    }
    if (status == cudaSuccess && a.uses_candidates)
      status = count_blocks(a.candidates + static_cast<std::size_t>(b) * kBlocks, n, a.block_counts + packed, stream);
    packed += n;
  });
  }
  if (status != cudaSuccess) return status;
  mark_stage("indexer_q", stream);
  packed = 0;
  for_each_run(a.p0, a.rows, owner, a.world, block, [&](int b, int e) {
    if (status == cudaSuccess) status = score_run(a, b, e, packed, stream);
    packed += e - b;
  });
  if (status == cudaSuccess) mark_stage("indexer_scores_topk", stream);
  return status;
}

// Lists all-gather: rank r packs its rows' lists (row order) at staging +
// r * part, part = max_r(n_r) rows of 2 KB; after the in-place gather every
// other rank's part is unpacked into its rows. The staging is the score region
// (the tiles are done; stream order).
cudaError_t gather_lists(const IndexerArgs& a, int block, cudaStream_t stream) {
  constexpr std::size_t kRowBytes = kTopK * sizeof(int);
  int most = 0;
  for (int r = 0; r < a.world; ++r) most = std::max(most, owned_count(a.p0, a.rows, r, a.world, block));
  const std::size_t part = static_cast<std::size_t>(most) * kRowBytes;
  auto* staging = static_cast<unsigned char*>(a.scores);
  cudaError_t status = cudaSuccess;
  std::size_t at = 0;
  for_each_run(a.p0, a.rows, a.rank, a.world, block, [&](int b, int e) {
    const std::size_t bytes = static_cast<std::size_t>(e - b) * kRowBytes;
    if (status == cudaSuccess)
      status = cudaMemcpyAsync(staging + a.rank * part + at, a.lists + static_cast<std::size_t>(b) * kTopK, bytes,
                               cudaMemcpyDeviceToDevice, stream);
    at += bytes;
  });
  if (status != cudaSuccess) return status;
  if (!a.all_gather(a.collective, staging, part, stream)) return cudaErrorLaunchFailure;
  for (int other = 0; other < a.world && status == cudaSuccess; ++other) {
    if (other == a.rank) continue;
    at = 0;
    for_each_run(a.p0, a.rows, other, a.world, block, [&](int b, int e) {
      const std::size_t bytes = static_cast<std::size_t>(e - b) * kRowBytes;
      if (status == cudaSuccess)
        status = cudaMemcpyAsync(a.lists + static_cast<std::size_t>(b) * kTopK, staging + other * part + at, bytes,
                                 cudaMemcpyDeviceToDevice, stream);
      at += bytes;
    });
  }
  return status;
}

}  // namespace

cudaError_t pad_after_counts(int* rows, int width, const int* counts, int count_rows, cudaStream_t stream) {
  if (count_rows <= 0) return cudaSuccess;
  pad_rows<<<dim3(static_cast<unsigned>((width + 255) / 256), static_cast<unsigned>(count_rows)), 256, 0, stream>>>(
      rows, width, counts, count_rows);
  return cudaGetLastError();
}

cudaError_t count_blocks(const int* blocks, int rows, int* counts, cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  count_blocks_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(blocks, rows, counts);
  return cudaGetLastError();
}

int indexer_owned_rows(int rows, int world) {
  if (rows <= 0 || (world != 2 && world != 4)) return 0;
  const int block = owner_block(world);
  if (block == 0) return 0;
  const int period = world * block;
  return rows / period * block + std::min(rows % period, block);
}

std::size_t indexer_scores_bytes(int rows) {
  std::size_t staging = 0;
  for (const int world : {2, 4})
    staging = std::max(staging, static_cast<std::size_t>(world) * indexer_owned_rows(rows, world) * kTopK * sizeof(int));
  return std::max<std::size_t>(kMirageV41ScoreTileBytes, staging);
}

cudaError_t indexer(const MirageV41Prefill& k, const IndexerArgs& a, cudaStream_t stream) {
  if (a.rows <= 0) return cudaSuccess;
  const int block = indexer_block(a);
  if ((a.world != 2 && a.world != 4) || block == 0 || a.owned < indexer_owned_rows(a.rows, a.world))
    return cudaErrorInvalidValue;
  // No row selects (the last row sees c = (p0 + rows) / ratio <= 512): the
  // decode runs no Indexer at such a step (decode_layer_v41.cu, select false),
  // and the lists are the visible prefix on every rank without scores, top-k or
  // the lists all-gather (the condition is rank-uniform). Layer 20's candidate
  // blocks of the rows this rank scores (every row without hooks) are written
  // as candidate_blocks would. MIRAGE_V41_PREFILL_INDEXER_PREFIX=0: score anyway.
  static const bool prefix_enabled = [] {
    const char* value = std::getenv("MIRAGE_V41_PREFILL_INDEXER_PREFIX");
    return value == nullptr || value[0] != '0';
  }();
  if (prefix_enabled && (static_cast<long long>(a.p0) + a.rows) / a.ratio <= kTopK) {
    prefix_lists_kernel<<<dim3((kTopK + 255) / 256, static_cast<unsigned>(a.rows)), 256, 0, stream>>>(
        a.lists, a.p0, a.ratio);
    cudaError_t status = cudaGetLastError();
    if (a.candidate_source) {
      for (int owner = 0; owner < a.world && status == cudaSuccess; ++owner) {
        if (a.all_gather != nullptr && owner != a.rank) continue;
        for_each_run(a.p0, a.rows, owner, a.world, block, [&](int b, int e) {
          if (status != cudaSuccess) return;
          prefix_blocks_kernel<<<dim3((kBlocks + 255) / 256, static_cast<unsigned>(e - b)), 256, 0, stream>>>(
              a.candidates + static_cast<std::size_t>(b) * kBlocks, static_cast<long long>(a.p0) + b, a.ratio);
          status = cudaGetLastError();
        });
      }
    }
    if (status == cudaSuccess) mark_stage("indexer_prefix", stream);
    return status;
  }
  if (a.all_gather == nullptr) {  // one GPU: it scores the rows of every owner
    for (int owner = 0; owner < a.world; ++owner)
      if (const cudaError_t status = score_owner(k, a, owner, block, stream); status != cudaSuccess) return status;
    return cudaSuccess;
  }
  if (const cudaError_t status = score_owner(k, a, a.rank, block, stream); status != cudaSuccess) return status;
  const cudaError_t status = gather_lists(a, block, stream);
  if (status == cudaSuccess) mark_stage("indexer_gather", stream);
  return status;
}

}  // namespace mirage_v41_prefill

extern "C" const MirageV41IndexerOps* mirage_v41_prefill_reference_indexer() {
  return &mirage_v41_prefill::kReferenceOps;
}
