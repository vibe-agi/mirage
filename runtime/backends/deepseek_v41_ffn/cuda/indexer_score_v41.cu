// Contract "R-idx" for DeepSeek-V4.1: the pinned Indexer score of one TP2
// rank (16 heads), or of both ranks fused. The C ABI and the contract text are
// in include/mirage/backends/deepseek_v41_ffn/indexer_score_v41.h; derivations
// and probes in docs/plans/deepseek-v41-long-context.md.
//
// Every kernel issues, per (key row, head) element, the same chain: keys as
// the A operand (ldmatrix from a swizzled tile), the head's query as B, eight
// mma.m16n8k16 (bf16 -> f32) over k-blocks 0..7 from +0.0, then
// cvt.rn.bf16. So the decode, batch, candidate and logits entries agree bit
// for bit, independently of c, tiling, batch and head count. The 16-head sum
// is the official order (lane tree for c == 1, four accumulators otherwise),
// through shared memory (decode, candidates) or warp shuffles (batch).
// Ranks = 2 computes both ranks' partial sums and adds them (the all-reduce).
#include "mirage/backends/deepseek_v41_ffn/indexer_score_v41.h"

#include "lc_common_v41.cuh"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace {

using namespace mirage_v41_lc;

constexpr int kThreads = 256;
constexpr int kTileRows = 64;                 // 4 m-tiles x 2 warp columns = 8 warps
constexpr int kProductStride = kIndexHeads + 8;
constexpr int kDecodeGrid = 96;               // 2 CTAs on each of GB10's 48 SMs
constexpr float kWeightScale = 0x1p-6F;       // fl32(128^-0.5 * 32^-0.5) = 2^-6

__device__ __forceinline__ unsigned short bits_of(const __nv_bfloat16* p) {
  return __bfloat16_as_ushort(*p);
}
__device__ __forceinline__ float scaled_weight(unsigned short w) {
  return bf16_value(bf16_rn(f_mul(bf16_value(w), kWeightScale)));
}
// x = bf16(relu(bf16 logit) * w'), as float.
__device__ __forceinline__ float product(float logit, float w) {
  return bf16_value(bf16_rn(f_mul(torch_relu(bf16_value(bf16_rn(logit))), w)));
}
// The all-reduce of the two ranks' BF16 partial scores.
__device__ __forceinline__ unsigned short add_ranks(float part0, float part1) {
  return bf16_rn(f_add(bf16_value(bf16_rn(part0)), bf16_value(bf16_rn(part1))));
}

// Key rows [row0, row0 + 64) into swizzled shared memory; rows >= limit are 0.
__device__ __forceinline__ void issue_key_tile(unsigned base, const unsigned char* key_bytes,
                                               long long row0, long long limit, int tid) {
#pragma unroll
  for (int c = tid; c < kTileRows * 16; c += kThreads) {
    const int r = c >> 4, ch = c & 15;
    const long long row = row0 + r;
    const bool valid = row < limit;
    cp_async16(base + r * kIndexRowBytes + ((ch ^ (r & 7)) << 4),
               key_bytes + (valid ? row * kIndexRowBytes + ch * 16 : 0), valid);
  }
  cp_commit();
}
// The 8 rows of candidate blocks first_block .. first_block + 7 of a query's
// block list; rows past `rows` or blocks past `block_count` are 0.
__device__ __forceinline__ void issue_block_tile(unsigned base, const unsigned char* key_bytes,
                                                 const int* blocks, int first_block,
                                                 int block_count, long long rows, int tid) {
#pragma unroll
  for (int c = tid; c < kTileRows * 16; c += kThreads) {
    const int r = c >> 4, ch = c & 15;
    const int j = first_block + (r >> 3);
    long long row = -1;
    if (j < block_count) row = static_cast<long long>(blocks[j]) * kBlockSize + (r & 7);
    const bool valid = row >= 0 && row < rows;
    cp_async16(base + r * kIndexRowBytes + ((ch ^ (r & 7)) << 4),
               key_bytes + (valid ? row * kIndexRowBytes + ch * 16 : 0), valid);
  }
  cp_commit();
}
// A fragment (16 key rows x k16) of m-tile `mtile` for k-block ks.
__device__ __forceinline__ void key_fragment(unsigned (&a)[4], unsigned base, int mtile, int ks,
                                             int lane) {
  const int r = mtile * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ch = 2 * ks + (lane >> 4);
  ldsm_x4(a, base + r * kIndexRowBytes + ((ch ^ (r & 7)) << 4));
}
__device__ __forceinline__ void load_key_fragments(unsigned (&a)[8][4], unsigned base, int mtile,
                                                   int lane) {
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) key_fragment(a[ks], base, mtile, ks, lane);
}
// B fragments of 8 query rows (n-tile): B[k][n] = q[row0 + n][16 ks + k]; rows
// >= q_rows read as 0.
__device__ __forceinline__ void query_fragments(unsigned (&b)[8][2],
                                                const __nv_bfloat16* __restrict__ q,
                                                long long row0, long long q_rows, int lane) {
  const int g = lane >> 2, t4 = lane & 3;
  const long long row = row0 + g;
  const auto* q32 = reinterpret_cast<const unsigned*>(q);
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    if (row < q_rows) {
      b[ks][0] = q32[(row * kIndexDim + 16 * ks + 2 * t4) / 2];
      b[ks][1] = q32[(row * kIndexDim + 16 * ks + 8 + 2 * t4) / 2];
    } else {
      b[ks][0] = 0U;
      b[ks][1] = 0U;
    }
  }
}
// The pinned chain of one 16 x 8 (rows x heads) tile.
__device__ __forceinline__ void logit_chain(float (&acc)[4], const unsigned (&a)[8][4],
                                            const unsigned (&b)[8][2]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) acc[i] = 0.0F;
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) mma_bf16(acc, a[ks], b[ks][0], b[ks][1]);
}

// The 16-head sum in torch's order for width `count`, from shared-memory
// products (see the header). All four lanes of the row's quad call it (tid & 3
// = part); the result is valid in part 0.
__device__ __forceinline__ float head_sum16(const unsigned short* x, int count, int part) {
  const auto v = [&](int h) { return bf16_value(x[h]); };
  if (count == 1) {  // block_x_reduce over 16 lanes: offsets 8, 4, 2, 1
    float total = 0.0F;
    if (part == 0) {
      float s[16];
#pragma unroll
      for (int h = 0; h < 16; ++h) s[h] = f_add(0.0F, v(h));
#pragma unroll
      for (int offset = 8; offset > 0; offset >>= 1)
#pragma unroll
        for (int h = 0; h < offset; ++h) s[h] = f_add(s[h], s[h + offset]);
      total = s[0];
    }
    return total;
  }
  // thread_reduce with vt0 = 4 accumulators, then their in-order combine.
  const float acc = f_add(f_add(f_add(f_add(0.0F, v(part)), v(part + 4)), v(part + 8)),
                          v(part + 12));
  const float a1 = __shfl_down_sync(0xffffffffU, acc, 1);
  const float a2 = __shfl_down_sync(0xffffffffU, acc, 2);
  const float a3 = __shfl_down_sync(0xffffffffU, acc, 3);
  return f_add(f_add(f_add(acc, a1), a2), a3);
}
// The same sum straight from the MMA registers of a lane: x[nt][i] = product of
// row g (i < 2) / g + 8 (i >= 2) and head 8 nt + 2 t4 + (i & 1). Every lane of
// the warp calls it with the same count; the result for row g (hi = 0) or g + 8
// (hi = 1) is valid in the lanes with t4 == 0.
__device__ __forceinline__ float head_sum16_registers(const float (&x)[2][4], int hi, int count) {
  const float v0 = x[0][2 * hi], v1 = x[0][2 * hi + 1];  // heads 2 t4, 2 t4 + 1
  const float v8 = x[1][2 * hi], v9 = x[1][2 * hi + 1];  // heads 8 + 2 t4, 9 + 2 t4
  if (count == 1) {
    // lane tree: s_h = 0 + x_h; += s_{h+8} (same lane); += s_{h+4} (lane t4 ^ 2);
    // += s_{h+2} (lane t4 ^ 1); s_0 + s_1.
    const float a0 = f_add(f_add(0.0F, v0), f_add(0.0F, v8));
    const float a1 = f_add(f_add(0.0F, v1), f_add(0.0F, v9));
    const float b0 = f_add(a0, __shfl_xor_sync(0xffffffffU, a0, 2));
    const float b1 = f_add(a1, __shfl_xor_sync(0xffffffffU, a1, 2));
    const float c0 = f_add(b0, __shfl_xor_sync(0xffffffffU, b0, 1));
    const float c1 = f_add(b1, __shfl_xor_sync(0xffffffffU, b1, 1));
    return f_add(c0, c1);
  }
  // Lanes t4 = 0, 1 build acc_{2 t4} and acc_{2 t4 + 1} with the heads + 4 / + 12
  // of lane t4 ^ 2; lane 0 then combines ((acc0 + acc1) + acc2) + acc3.
  const float u0 = __shfl_xor_sync(0xffffffffU, v0, 2);
  const float u1 = __shfl_xor_sync(0xffffffffU, v1, 2);
  const float u8 = __shfl_xor_sync(0xffffffffU, v8, 2);
  const float u9 = __shfl_xor_sync(0xffffffffU, v9, 2);
  const float even = f_add(f_add(f_add(f_add(0.0F, v0), u0), v8), u8);
  const float odd = f_add(f_add(f_add(f_add(0.0F, v1), u1), v9), u9);
  const float even1 = __shfl_xor_sync(0xffffffffU, even, 1);
  const float odd1 = __shfl_xor_sync(0xffffffffU, odd, 1);
  return f_add(f_add(f_add(even, odd), even1), odd1);
}

// ------------------------------------------------------------ query pointers
// Ranks = 1: one rank's 16 heads; Ranks = 2: rank 0 then rank 1.
struct RankInputs {
  const __nv_bfloat16* q[2];  // [queries][16][128]
  const __nv_bfloat16* w[2];  // [queries][16]
};

// ------------------------------------------------------------ decode
template <int Ranks>
struct DecodeSmem {
  unsigned char keys[2][kTileRows * kIndexRowBytes];  // 2 x 16 KB, XOR-swizzled
  unsigned short products[Ranks][kTileRows][kProductStride];
};

// One query, columns [col_begin, col_end): grid-stride over the 64-row tiles
// of its visible rows; query fragments in registers, key tiles double-buffered.
// Warp w = m-tile (w & 3) x n-tiles: Ranks = 1 -> the 8 heads (w >> 2) * 8;
// Ranks = 2 -> the 16 heads of rank (w >> 2).
template <int Ranks>
__global__ void __launch_bounds__(kThreads, 2) decode_scores_kernel(
    const __nv_bfloat16* __restrict__ keys, int rows, int ratio, RankInputs in,
    const std::uint64_t* __restrict__ cursor, long long position, int col_begin, int col_end,
    unsigned short* __restrict__ out) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  DecodeSmem<Ranks>& sm = *reinterpret_cast<DecodeSmem<Ranks>*>(smem_raw);
  const int count = visible_rows(query_position(cursor, position, 0), ratio, rows);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int scored_end = count < col_end ? count : col_end;
  for (int t = (count > col_begin ? count : col_begin) + static_cast<int>(blockIdx.x) * kThreads +
               tid;
       t < col_end; t += static_cast<int>(gridDim.x) * kThreads)
    out[t - col_begin] = kBf16NegInf;
  if (scored_end <= col_begin) return;
  const int tiles = (scored_end - col_begin + kTileRows - 1) / kTileRows;
  if (static_cast<int>(blockIdx.x) >= tiles) return;
  constexpr int kTiles = Ranks;  // n-tiles per warp
  const int mtile = warp & 3, rank = Ranks == 2 ? warp >> 2 : 0;
  const int t4 = lane & 3;
  unsigned bq[kTiles][8][2];
  float w0[kTiles], w1[kTiles];
  int head0[kTiles];
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    head0[j] = Ranks == 2 ? 8 * j : 8 * (warp >> 2);
    query_fragments(bq[j], in.q[rank], head0[j], kIndexHeads, lane);
    w0[j] = scaled_weight(bits_of(in.w[rank] + head0[j] + 2 * t4));
    w1[j] = scaled_weight(bits_of(in.w[rank] + head0[j] + 2 * t4 + 1));
  }
  const auto* key_bytes = reinterpret_cast<const unsigned char*>(keys);
  int stage = 0;
  issue_key_tile(smem_addr(sm.keys[0]), key_bytes,
                 col_begin + static_cast<long long>(blockIdx.x) * kTileRows, scored_end, tid);
  const int g = lane >> 2;
  for (int tile = static_cast<int>(blockIdx.x); tile < tiles;
       tile += static_cast<int>(gridDim.x)) {
    const int next = tile + static_cast<int>(gridDim.x);
    if (next < tiles)
      issue_key_tile(smem_addr(sm.keys[stage ^ 1]), key_bytes,
                     col_begin + static_cast<long long>(next) * kTileRows, scored_end, tid);
    else
      cp_commit();
    cp_wait<1>();
    __syncthreads();
    unsigned a[8][4];
    load_key_fragments(a, smem_addr(sm.keys[stage]), mtile, lane);
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      float acc[4];
      logit_chain(acc, a, bq[j]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        sm.products[rank][mtile * 16 + g + (i >= 2 ? 8 : 0)][head0[j] + 2 * t4 + (i & 1)] =
            bf16_rn(f_mul(torch_relu(bf16_value(bf16_rn(acc[i]))), (i & 1) ? w1[j] : w0[j]));
    }
    __syncthreads();
    {
      const int row = tid >> 2, part = tid & 3;
      const int t = col_begin + tile * kTileRows + row;
      const float total0 = head_sum16(sm.products[0][row], count, part);
      if constexpr (Ranks == 2) {
        const float total1 = head_sum16(sm.products[Ranks - 1][row], count, part);
        if (part == 0 && t < scored_end) out[t - col_begin] = add_ranks(total0, total1);
      } else {
        if (part == 0 && t < scored_end) out[t - col_begin] = bf16_rn(total0);
      }
    }
    stage ^= 1;
    __syncthreads();
  }
  cp_wait<0>();
}

// ------------------------------------------------------------ candidates
template <int Ranks>
struct CandidateSmem {
  unsigned char keys[kTileRows * kIndexRowBytes];  // 16 KB, XOR-swizzled
  unsigned short products[Ranks][kTileRows][kProductStride];
};

// Candidate positions: CTA (x, s) = blocks 8 x .. 8 x + 7 of query s's list.
template <int Ranks>
__global__ void __launch_bounds__(kThreads, 2) candidate_scores_kernel(
    const __nv_bfloat16* __restrict__ keys, int rows, int ratio, RankInputs in,
    const std::uint64_t* __restrict__ cursor, long long position,
    const int* __restrict__ blocks, int block_stride, const int* __restrict__ block_counts,
    unsigned short* __restrict__ out, int out_stride) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  CandidateSmem<Ranks>& sm = *reinterpret_cast<CandidateSmem<Ranks>*>(smem_raw);
  const int s = static_cast<int>(blockIdx.y);
  const int first_block = static_cast<int>(blockIdx.x) * (kTileRows / kBlockSize);
  const int block_count = block_counts[s];
  if (first_block >= block_count) return;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  constexpr int kTiles = Ranks;
  const int mtile = warp & 3, rank = Ranks == 2 ? warp >> 2 : 0;
  const int g = lane >> 2, t4 = lane & 3;
  const int count = visible_rows(query_position(cursor, position, s), ratio, rows);
  const int* list = blocks + static_cast<std::size_t>(s) * block_stride;
  issue_block_tile(smem_addr(sm.keys), reinterpret_cast<const unsigned char*>(keys), list,
                   first_block, block_count, count, tid);
  const __nv_bfloat16* q = in.q[rank] + static_cast<std::size_t>(s) * kIndexHeads * kIndexDim;
  const __nv_bfloat16* w = in.w[rank] + static_cast<std::size_t>(s) * kIndexHeads;
  unsigned bq[kTiles][8][2];
  float w0[kTiles], w1[kTiles];
  int head0[kTiles];
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    head0[j] = Ranks == 2 ? 8 * j : 8 * (warp >> 2);
    query_fragments(bq[j], q, head0[j], kIndexHeads, lane);
    w0[j] = scaled_weight(bits_of(w + head0[j] + 2 * t4));
    w1[j] = scaled_weight(bits_of(w + head0[j] + 2 * t4 + 1));
  }
  cp_wait<0>();
  __syncthreads();
  unsigned a[8][4];
  load_key_fragments(a, smem_addr(sm.keys), mtile, lane);
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    float acc[4];
    logit_chain(acc, a, bq[j]);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      sm.products[rank][mtile * 16 + g + (i >= 2 ? 8 : 0)][head0[j] + 2 * t4 + (i & 1)] =
          bf16_rn(f_mul(torch_relu(bf16_value(bf16_rn(acc[i]))), (i & 1) ? w1[j] : w0[j]));
  }
  __syncthreads();
  const int row = tid >> 2, part = tid & 3;
  const int j = first_block + (row >> 3);
  const float total0 = head_sum16(sm.products[0][row], count, part);
  float total1 = 0.0F;
  if constexpr (Ranks == 2) total1 = head_sum16(sm.products[Ranks - 1][row], count, part);
  if (part == 0 && j < block_count) {
    const long long position_of_row = static_cast<long long>(list[j]) * kBlockSize + (row & 7);
    unsigned short value = kBf16NegInf;
    if (position_of_row < count) value = Ranks == 2 ? add_ranks(total0, total1) : bf16_rn(total0);
    out[static_cast<std::size_t>(s) * out_stride + static_cast<std::size_t>(j) * kBlockSize +
        (row & 7)] = value;
  }
}

// ------------------------------------------------------------ batch (M rows)
// CTA = a tile of Q queries (staged in shared memory once) x a chunk of up to
// kBatchChunkTiles 64-row key tiles (double-buffered). Warp w = m-tile (w & 3)
// x query half (w >> 2); per query it runs the chain for all of its heads and
// reduces the heads in registers (head_sum16_registers).
constexpr int kBatchChunkTiles = 4;
template <int Ranks>
struct BatchShape {
  static constexpr int kQueries = 16 / Ranks;  // staged queries per CTA
  static constexpr int kHeads = 16 * Ranks;    // staged heads per query
};
template <int Ranks>
struct BatchSmem {
  unsigned char q[BatchShape<Ranks>::kQueries * BatchShape<Ranks>::kHeads * kIndexRowBytes];
  unsigned char keys[2][kTileRows * kIndexRowBytes];
  float weight[BatchShape<Ranks>::kQueries][BatchShape<Ranks>::kHeads];
};

template <int Ranks>
__global__ void __launch_bounds__(kThreads, 1) batch_scores_kernel(
    const __nv_bfloat16* __restrict__ keys, int rows, int ratio, RankInputs in, int queries,
    const std::uint64_t* __restrict__ cursor, long long position, int col_begin, int col_end,
    unsigned short* __restrict__ out, int out_stride) {
  constexpr int kQ = BatchShape<Ranks>::kQueries, kH = BatchShape<Ranks>::kHeads;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  BatchSmem<Ranks>& sm = *reinterpret_cast<BatchSmem<Ranks>*>(smem_raw);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int mtile = warp & 3, half = warp >> 2;
  const int g = lane >> 2, t4 = lane & 3;
  const int first = static_cast<int>(blockIdx.x) * kQ;
  const int last = first + kQ < queries ? first + kQ : queries;
  const long long chunk0 =
      col_begin + static_cast<long long>(blockIdx.y) * kBatchChunkTiles * kTileRows;
  const long long chunk_end = chunk0 + kBatchChunkTiles * kTileRows < col_end
                                  ? chunk0 + kBatchChunkTiles * kTileRows : col_end;
  const auto count_of = [&](int s) {
    return visible_rows(query_position(cursor, position, s), ratio, rows);
  };
  // c grows with s: the last query bounds the rows any query of the CTA scores.
  const int count_last = count_of(last - 1);
  const long long limit = count_last < chunk_end ? count_last : chunk_end;
  if (chunk0 >= limit) {  // no query sees these rows: -inf only
    for (int s = first; s < last; ++s)
      for (long long t = chunk0 + tid; t < chunk_end; t += kThreads)
        out[static_cast<std::size_t>(s) * out_stride + (t - col_begin)] = kBf16NegInf;
    return;
  }
  // Stage the queries (row (s * kH + head), 16-byte chunk c at c ^ (row & 7)).
  const unsigned q_s = smem_addr(sm.q);
  for (int c = tid; c < kQ * kH * 16; c += kThreads) {
    const int row = c >> 4, ch = c & 15;
    const int s = first + row / kH, head = row % kH;
    const bool live = s < last;
    const __nv_bfloat16* src =
        in.q[head / 16] + (static_cast<std::size_t>(live ? s : first) * kIndexHeads + head % 16) *
                              kIndexDim;
    cp_async16(q_s + row * kIndexRowBytes + ((ch ^ (row & 7)) << 4),
               reinterpret_cast<const unsigned char*>(src) + ch * 16, live);
  }
  for (int e = tid; e < kQ * kH; e += kThreads) {
    const int s = first + e / kH, head = e % kH;
    sm.weight[e / kH][head] =
        s < last ? scaled_weight(bits_of(in.w[head / 16] + static_cast<std::size_t>(s) *
                                                               kIndexHeads + head % 16))
                 : 0.0F;
  }
  const auto* key_bytes = reinterpret_cast<const unsigned char*>(keys);
  const int tiles = static_cast<int>((chunk_end - chunk0 + kTileRows - 1) / kTileRows);
  issue_key_tile(smem_addr(sm.keys[0]), key_bytes, chunk0, limit, tid);
  int stage = 0;
  for (int tile = 0; tile < tiles; ++tile) {
    if (tile + 1 < tiles)
      issue_key_tile(smem_addr(sm.keys[stage ^ 1]), key_bytes, chunk0 + (tile + 1) * kTileRows,
                     limit, tid);
    else
      cp_commit();
    cp_wait<1>();
    __syncthreads();
    unsigned a[8][4];
    load_key_fragments(a, smem_addr(sm.keys[stage]), mtile, lane);
    const long long row0 = chunk0 + static_cast<long long>(tile) * kTileRows + mtile * 16;
    for (int j = 0; j < kQ / 2; ++j) {
      const int local = half * (kQ / 2) + j;
      const int s = first + local;
      if (s >= last) break;  // warp-uniform
      const int count = count_of(s);
      float part[Ranks][2];
#pragma unroll
      for (int r = 0; r < Ranks; ++r) {
        float x[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
          const int qrow0 = local * kH + 16 * r + 8 * nt;
#pragma unroll
          for (int kp = 0; kp < 4; ++kp) {  // two k-blocks per ldmatrix.x4
            unsigned b[4];
            const int qrow = qrow0 + (lane & 7);
            const int ch = 4 * kp + (lane >> 3);
            ldsm_x4(b, q_s + qrow * kIndexRowBytes + ((ch ^ (qrow & 7)) << 4));
            mma_bf16(acc, a[2 * kp], b[0], b[1]);
            mma_bf16(acc, a[2 * kp + 1], b[2], b[3]);
          }
          const float wa = sm.weight[local][16 * r + 8 * nt + 2 * t4];
          const float wb = sm.weight[local][16 * r + 8 * nt + 2 * t4 + 1];
#pragma unroll
          for (int i = 0; i < 4; ++i) x[nt][i] = product(acc[i], (i & 1) ? wb : wa);
        }
        part[r][0] = head_sum16_registers(x, 0, count);
        part[r][1] = head_sum16_registers(x, 1, count);
      }
      if (t4 == 0) {
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
          const long long t = row0 + g + 8 * hi;
          if (t < chunk_end) {
            unsigned short value = kBf16NegInf;
            if (t < count) value = Ranks == 2 ? add_ranks(part[0][hi], part[Ranks - 1][hi])
                                              : bf16_rn(part[0][hi]);
            out[static_cast<std::size_t>(s) * out_stride + (t - col_begin)] = value;
          }
        }
      }
    }
    stage ^= 1;
    __syncthreads();
  }
  cp_wait<0>();
}

// ------------------------------------------------------------ logits (V1 hook)
// Logits of q_rows query rows (any head count) against `rows` keys:
// out[q][t] = cvt.rn.bf16(chain). CTA (x, y): key rows 64 x .., query n-tiles
// y * 8 .. y * 8 + 7 (two per warp pair).
constexpr int kLogitTilesPerCta = 8;
__global__ void __launch_bounds__(kThreads, 2) logits_kernel(
    const __nv_bfloat16* __restrict__ keys, long long rows, const __nv_bfloat16* __restrict__ q,
    long long q_rows, unsigned short* __restrict__ out) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int mtile = warp & 3, half = warp >> 2;
  const long long row0 = static_cast<long long>(blockIdx.x) * kTileRows;
  issue_key_tile(smem_addr(smem_raw), reinterpret_cast<const unsigned char*>(keys), row0, rows,
                 tid);
  cp_wait<0>();
  __syncthreads();
  unsigned a[8][4];
  load_key_fragments(a, smem_addr(smem_raw), mtile, lane);
  const int g = lane >> 2, t4 = lane & 3;
  const long long tile0 = static_cast<long long>(blockIdx.y) * kLogitTilesPerCta;
  for (int i = half; i < kLogitTilesPerCta; i += 2) {
    const long long qrow0 = (tile0 + i) * 8;
    if (qrow0 >= q_rows) break;
    unsigned bq[8][2];
    query_fragments(bq, q, qrow0, q_rows, lane);
    float acc[4];
    logit_chain(acc, a, bq);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const long long t = row0 + mtile * 16 + g + (e >= 2 ? 8 : 0);
      const long long qrow = qrow0 + 2 * t4 + (e & 1);
      if (t < rows && qrow < q_rows) out[qrow * rows + t] = bf16_rn(acc[e]);
    }
  }
}

__global__ void add_partials_kernel(const unsigned short* __restrict__ a,
                                    const unsigned short* __restrict__ b,
                                    unsigned short* __restrict__ out, long long count) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<long long>(gridDim.x) * blockDim.x)
    out[i] = bf16_rn(f_add(bf16_value(a[i]), bf16_value(b[i])));
}

// ------------------------------------------------------------ launchers
std::atomic<bool> batch_prepared{false};
cudaError_t prepare_batch() {
  if (batch_prepared.load(std::memory_order_acquire)) return cudaSuccess;
  cudaError_t status = cudaFuncSetAttribute(batch_scores_kernel<1>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(sizeof(BatchSmem<1>)));
  if (status == cudaSuccess)
    status = cudaFuncSetAttribute(batch_scores_kernel<2>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(sizeof(BatchSmem<2>)));
  if (status == cudaSuccess) batch_prepared.store(true, std::memory_order_release);
  return status;
}

template <int Ranks>
cudaError_t launch_scores(const RankInputs& in, int queries, const void* keys, int rows, int ratio,
                          const void* cursor, long long position, int col_begin, int col_end,
                          void* out, int out_stride, cudaStream_t stream) {
  if (queries < 0 || rows < 0 || (ratio != 1 && ratio != 2) || position < 0 || col_begin < 0 ||
      col_end < col_begin)
    return cudaErrorInvalidValue;
  if (queries == 0 || col_end == col_begin) return cudaSuccess;
  for (int r = 0; r < Ranks; ++r)
    if (!in.q[r] || !in.w[r]) return cudaErrorInvalidValue;
  if (!out || (rows > 0 && !keys) || (queries > 1 && out_stride < col_end - col_begin))
    return cudaErrorInvalidValue;
  const auto* cursor_value = static_cast<const std::uint64_t*>(cursor);
  const int width = col_end - col_begin;
  if (queries == 1) {
    const int tiles = (width + kTileRows - 1) / kTileRows;
    decode_scores_kernel<Ranks><<<tiles < kDecodeGrid ? tiles : kDecodeGrid, kThreads,
                                  sizeof(DecodeSmem<Ranks>), stream>>>(
        static_cast<const __nv_bfloat16*>(keys), rows, ratio, in, cursor_value, position,
        col_begin, col_end, static_cast<unsigned short*>(out));
    return cudaGetLastError();
  }
  const cudaError_t status = prepare_batch();
  if (status != cudaSuccess) return status;
  constexpr int kQ = BatchShape<Ranks>::kQueries;
  const long long chunks = (width + kBatchChunkTiles * kTileRows - 1) / (kBatchChunkTiles * kTileRows);
  if (chunks > 65535) return cudaErrorInvalidValue;
  const dim3 grid(static_cast<unsigned>((queries + kQ - 1) / kQ), static_cast<unsigned>(chunks));
  batch_scores_kernel<Ranks><<<grid, kThreads, sizeof(BatchSmem<Ranks>), stream>>>(
      static_cast<const __nv_bfloat16*>(keys), rows, ratio, in, queries, cursor_value, position,
      col_begin, col_end, static_cast<unsigned short*>(out), out_stride);
  return cudaGetLastError();
}

template <int Ranks>
cudaError_t launch_candidates(const RankInputs& in, int queries, const void* keys, int rows,
                              int ratio, const void* cursor, long long position,
                              const void* blocks, int block_stride, const void* block_counts,
                              int max_blocks, void* out, int out_stride, cudaStream_t stream) {
  if (queries < 0 || rows < 0 || (ratio != 1 && ratio != 2) || position < 0 || max_blocks < 0 ||
      max_blocks > kTopBlocks)
    return cudaErrorInvalidValue;
  if (queries == 0 || max_blocks == 0) return cudaSuccess;
  for (int r = 0; r < Ranks; ++r)
    if (!in.q[r] || !in.w[r]) return cudaErrorInvalidValue;
  if (!out || !blocks || !block_counts || (rows > 0 && !keys) || block_stride < max_blocks ||
      out_stride < max_blocks * kBlockSize || queries > 65535)
    return cudaErrorInvalidValue;
  const dim3 grid(static_cast<unsigned>((max_blocks + 7) / 8), static_cast<unsigned>(queries));
  candidate_scores_kernel<Ranks><<<grid, kThreads, sizeof(CandidateSmem<Ranks>), stream>>>(
      static_cast<const __nv_bfloat16*>(keys), rows, ratio, in,
      static_cast<const std::uint64_t*>(cursor), position, static_cast<const int*>(blocks),
      block_stride, static_cast<const int*>(block_counts), static_cast<unsigned short*>(out),
      out_stride);
  return cudaGetLastError();
}

RankInputs one_rank(const void* q, const void* w) {
  RankInputs in{};
  in.q[0] = in.q[1] = static_cast<const __nv_bfloat16*>(q);
  in.w[0] = in.w[1] = static_cast<const __nv_bfloat16*>(w);
  return in;
}
RankInputs two_ranks(const void* q0, const void* w0, const void* q1, const void* w1) {
  RankInputs in{};
  in.q[0] = static_cast<const __nv_bfloat16*>(q0);
  in.w[0] = static_cast<const __nv_bfloat16*>(w0);
  in.q[1] = static_cast<const __nv_bfloat16*>(q1);
  in.w[1] = static_cast<const __nv_bfloat16*>(w1);
  return in;
}

}  // namespace

extern "C" const char* mirage_v41_indexer_contract(void) {
  return "R-idx/v41: logit=cvt.rn.bf16(mma.m16n8k16.bf16.f32 chain over k16 blocks 0..7 from +0) "
         "(=R-idx/1); x=bf16(relu(logit)*bf16(w*2^-6)); part=bf16(16-head sum: c==1 lane tree "
         "8,4,2,1, else 4 accumulators h%4 then ((a0+a1)+a2)+a3); score=bf16(part0+part1); "
         "c=min((p+1)/ratio,rows)";
}

extern "C" int mirage_v41_indexer_score(const void* q, const void* kv, void* out, int queries,
                                        int heads, int rows, void* cuda_stream) {
  if (queries < 0 || heads < 0 || rows < 0 ||
      static_cast<long long>(queries) * heads > (1LL << 30))
    return static_cast<int>(cudaErrorInvalidValue);
  const long long q_rows = static_cast<long long>(queries) * heads;
  if (q_rows == 0 || rows == 0) return static_cast<int>(cudaSuccess);
  if (!q || !kv || !out) return static_cast<int>(cudaErrorInvalidValue);
  const long long n_tiles = (q_rows + 7) / 8;
  const dim3 grid(static_cast<unsigned>((rows + kTileRows - 1) / kTileRows),
                  static_cast<unsigned>((n_tiles + kLogitTilesPerCta - 1) / kLogitTilesPerCta));
  if (grid.y > 65535U) return static_cast<int>(cudaErrorInvalidValue);
  logits_kernel<<<grid, kThreads, kTileRows * kIndexRowBytes,
                  static_cast<cudaStream_t>(cuda_stream)>>>(
      static_cast<const __nv_bfloat16*>(kv), rows, static_cast<const __nv_bfloat16*>(q), q_rows,
      static_cast<unsigned short*>(out));
  return static_cast<int>(cudaGetLastError());
}

extern "C" cudaError_t mirage_v41_indexer_partial_scores(
    const void* q, const void* weights, int queries, const void* keys, int rows, int ratio,
    const void* cursor, long long position, int col_begin, int col_end, void* out,
    int out_stride, cudaStream_t stream) {
  return launch_scores<1>(one_rank(q, weights), queries, keys, rows, ratio, cursor, position,
                          col_begin, col_end, out, out_stride, stream);
}

extern "C" cudaError_t mirage_v41_indexer_scores(const void* q0, const void* w0, const void* q1,
                                                 const void* w1, int queries, const void* keys,
                                                 int rows, int ratio, const void* cursor,
                                                 long long position, int col_begin, int col_end,
                                                 void* out, int out_stride, cudaStream_t stream) {
  return launch_scores<2>(two_ranks(q0, w0, q1, w1), queries, keys, rows, ratio, cursor, position,
                          col_begin, col_end, out, out_stride, stream);
}

extern "C" cudaError_t mirage_v41_indexer_partial_scores_candidates(
    const void* q, const void* weights, int queries, const void* keys, int rows, int ratio,
    const void* cursor, long long position, const void* blocks, int block_stride,
    const void* block_counts, int max_blocks, void* out, int out_stride, cudaStream_t stream) {
  return launch_candidates<1>(one_rank(q, weights), queries, keys, rows, ratio, cursor, position,
                              blocks, block_stride, block_counts, max_blocks, out, out_stride,
                              stream);
}

extern "C" cudaError_t mirage_v41_indexer_scores_candidates(
    const void* q0, const void* w0, const void* q1, const void* w1, int queries, const void* keys,
    int rows, int ratio, const void* cursor, long long position, const void* blocks,
    int block_stride, const void* block_counts, int max_blocks, void* out, int out_stride,
    cudaStream_t stream) {
  return launch_candidates<2>(two_ranks(q0, w0, q1, w1), queries, keys, rows, ratio, cursor,
                              position, blocks, block_stride, block_counts, max_blocks, out,
                              out_stride, stream);
}

extern "C" cudaError_t mirage_v41_indexer_add_partials(const void* a, const void* b, void* out,
                                                       long long count, cudaStream_t stream) {
  if (count < 0) return cudaErrorInvalidValue;
  if (count == 0) return cudaSuccess;
  if (!a || !b || !out) return cudaErrorInvalidValue;
  const long long blocks = (count + 255) / 256;
  add_partials_kernel<<<static_cast<unsigned>(blocks < 1024 ? blocks : 1024), 256, 0, stream>>>(
      static_cast<const unsigned short*>(a), static_cast<const unsigned short*>(b),
      static_cast<unsigned short*>(out), count);
  return cudaGetLastError();
}
