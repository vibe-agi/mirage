// Contract "R-idx": the pinned DeepSeek-V4 Indexer score and the official
// decode-path index list of a ratio-4 layer. The C ABI and the contract text
// are in include/mirage/backends/deepseek_v4_ffn/indexer_score.h; derivations
// in docs/plans/deepseek-v4-0731-long-context.md.
//
//  * logit[s][h][t] = cvt.rn.bf16(D), D = mma.m16n8k16 (bf16 -> f32) chained
//    over k-blocks 0..7 in order from +0.0. Both kernels below issue exactly
//    that chain per element (keys as the A operand, query heads as B), so the
//    decode kernel, the multi-query kernel and the logits entry agree bit for
//    bit, independently of c, tiling and batch.
//  * x[h] = bf16(relu(logit) * bf16(w[h] * fl(128^-0.5 * 64^-0.5))), relu =
//    torch clamp_min (NaN stays NaN).
//  * score = bf16(sum_h x[h]) in torch's order for a [1, 1, 64, c] bf16 tensor
//    summed over dim 2 (gpu_reduce_kernel, vt0 = 4, float accumulate):
//      c == 1:                  lane tree (x_i + x_{i+32}, then 16, 8, 4, 2, 1)
//      c % 4 == 0 && c >= 128:  4 y-threads, a_i(y) = sum_j x[y+4i+16j],
//                               P_y = ((a0+a1)+a2)+a3, then (P0+P2)+(P1+P3)
//      otherwise:               acc_i = sum_j x[i+4j], ((acc0+acc1)+acc2)+acc3
//    and c10::BFloat16 rounding (NaN -> 0x7fc0).
//  * index_score.topk(min(512, c)) (sorted, largest; torch 2.11 CUDA): gather
//    [> kth] then the first [== kth] in row order (TopKTypeConfig<bf16> keys:
//    NaN top, -0 < +0); then k <= 32: SmallBitonicSort (32 slots, GTOp, the
//    unstable network reproduced), 33..128: WarpMergeSort, > 128: radix sort,
//    both stable, which for these scores (never -0.0, one NaN encoding) is
//    (key desc, row asc).
//  * window list (get_window_topk_idxs, decode): p == 0 -> [0]; p < 127 ->
//    [0..p] then -1; p >= 127 -> [(p % 128) + 1 .. 127, 0 .. p % 128].
#include "mirage/backends/deepseek_v4_ffn/indexer_score.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kHeads = 64;
constexpr int kDim = 128;
constexpr int kRowBytes = kDim * 2;
constexpr float kWeightScale = 0x1.6a09e6p-7F;  // fl(128^-0.5 * 64^-0.5)
constexpr int kTopK = 512;
constexpr unsigned short kNegativeInfinity = 0xff80;

// ------------------------------------------------------------- PTX helpers
__device__ __forceinline__ unsigned smem_addr(const void* pointer) {
  return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int Pending> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(Pending) : "memory");
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float f_add(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float f_mul(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ unsigned short bf16_rn(float x) {
  unsigned short r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float bf16_value(unsigned short bits) {
  return __uint_as_float(static_cast<unsigned>(bits) << 16);
}
// c10::BFloat16(float): round to nearest even, every NaN -> 0x7fc0.
__device__ __forceinline__ unsigned short torch_bf16(float x) {
  const unsigned u = __float_as_uint(x);
  if ((u & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
  return static_cast<unsigned short>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}
__device__ __forceinline__ bool bf16_nan(unsigned short bits) {
  return (bits & 0x7f80U) == 0x7f80U && (bits & 0x7fU) != 0U;
}
// at::native::TopKTypeConfig<at::BFloat16>::convert.
__device__ __forceinline__ unsigned topk_key(unsigned short bits) {
  if (bf16_nan(bits)) return 0xffffU;
  const unsigned mask = (bits & 0x8000U) ? 0xffffU : 0x8000U;
  return (static_cast<unsigned>(bits) ^ mask) & 0xffffU;
}
// at::native::GTOp<at::BFloat16, true>.
__device__ __forceinline__ bool gt_op(unsigned short a, unsigned short b) {
  const bool na = bf16_nan(a), nb = bf16_nan(b);
  return (na && !nb) || (!na && !nb && bf16_value(a) > bf16_value(b));
}
__device__ __forceinline__ int query_position(const std::uint64_t* cursor, int position, int s) {
  return (cursor ? static_cast<int>(*cursor) : position) + s;
}
__device__ __forceinline__ int visible_rows(int position, int rows) {
  return min((position + 1) / 4, rows);
}
// Official decode window list entry i (length 128; p == 0 uses entry 0 only).
__device__ __forceinline__ int window_entry(int position, int i) {
  if (position == 0) return i == 0 ? 0 : -1;
  if (position < 127) return i <= position ? i : -1;
  return (position % 128 + 1 + i) & 127;
}
__device__ __forceinline__ float torch_relu(float x) {
  return x > 0.0F ? x : (x != x ? x : 0.0F);
}
__device__ __forceinline__ float scaled_weight(const __nv_bfloat16* weights, int head) {
  return bf16_value(bf16_rn(f_mul(bf16_value(__bfloat16_as_ushort(weights[head])), kWeightScale)));
}

// Sum of the 64 head products of one row in torch's order (see the header).
// All threads of the warp call it; part = the thread's slot among the four
// consecutive lanes of the row; the result is valid in part 0.
__device__ __forceinline__ float ordered_head_sum(const unsigned short* x, int count, int part) {
  const auto v = [&](int h) { return bf16_value(x[h]); };
  float total = 0.0F;
  if (count == 1) {
    if (part == 0) {
      float s[64];
#pragma unroll
      for (int t = 0; t < 64; ++t) s[t] = f_add(0.0F, v(t));
#pragma unroll
      for (int t = 0; t < 32; ++t) s[t] = f_add(s[t], s[t + 32]);
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
#pragma unroll
        for (int t = 0; t < offset; ++t) s[t] = f_add(s[t], s[t + offset]);
      total = s[0];
    }
    return total;
  }
  if ((count & 3) == 0 && count >= 128) {
    float a[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float s = 0.0F;
#pragma unroll
      for (int j = 0; j < 4; ++j) s = f_add(s, v(part + 4 * i + 16 * j));
      a[i] = s;
    }
    const float mine = f_add(f_add(f_add(a[0], a[1]), a[2]), a[3]);
    const float p1 = __shfl_down_sync(0xffffffffU, mine, 1);
    const float p2 = __shfl_down_sync(0xffffffffU, mine, 2);
    const float p3 = __shfl_down_sync(0xffffffffU, mine, 3);
    total = f_add(f_add(mine, p2), f_add(p1, p3));
  } else {
    float s = 0.0F;
#pragma unroll
    for (int j = 0; j < 16; ++j) s = f_add(s, v(part + 4 * j));
    const float a1 = __shfl_down_sync(0xffffffffU, s, 1);
    const float a2 = __shfl_down_sync(0xffffffffU, s, 2);
    const float a3 = __shfl_down_sync(0xffffffffU, s, 3);
    total = f_add(f_add(f_add(s, a1), a2), a3);
  }
  return total;
}

// ------------------------------------------------------------ score kernels
constexpr int kScoreThreads = 256;
constexpr int kTileRows = 64;  // 4 m-tiles x 2 head halves of 8 warps
constexpr int kProductStride = kHeads + 8;
constexpr int kDecodeGrid = 96;  // 2 CTAs on each of GB10's 48 SMs
constexpr int kBatchQueries = 8;

// Key tile rows [row0, row0 + 64) into swizzled shared memory (zero past rows).
__device__ __forceinline__ void issue_key_tile(unsigned base, const unsigned char* key_bytes,
                                               int row0, int rows, int tid) {
#pragma unroll
  for (int c = tid; c < kTileRows * 16; c += kScoreThreads) {
    const int r = c >> 4, ch = c & 15;
    const int row = row0 + r;
    const bool valid = row < rows;
    cp_async16(base + r * kRowBytes + ((ch ^ (r & 7)) << 4),
               key_bytes + (valid ? static_cast<std::size_t>(row) * kRowBytes + ch * 16 : 0),
               valid);
  }
  cp_commit();
}
// A fragments (16 key rows x k16) of this warp's m-tile for k-block ks.
__device__ __forceinline__ void key_fragment(unsigned (&a)[4], unsigned base, int mtile, int ks,
                                             int lane) {
  const int r = mtile * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ch = 2 * ks + (lane >> 4);
  ldsm_x4(a, base + r * kRowBytes + ((ch ^ (r & 7)) << 4));
}
// relu(bf16 logit) * w into the products tile [row][head].
__device__ __forceinline__ void store_products(unsigned short (*products)[kProductStride],
                                               const float (&acc)[4][4], const float* weight,
                                               int mtile, int half, int lane) {
  const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = mtile * 16 + g + (i >= 2 ? 8 : 0);
      const int head = 32 * half + 8 * nt + 2 * t4 + (i & 1);
      const float relu = torch_relu(bf16_value(bf16_rn(acc[nt][i])));
      products[row][head] = bf16_rn(f_mul(relu, weight[head]));
    }
}

struct DecodeSmem {
  unsigned char keys[2][kTileRows * kRowBytes];  // 2 x 16 KB, XOR-swizzled
  unsigned short products[kTileRows][kProductStride];
  unsigned hist[256];
  float weight[kHeads];
};

// One query: grid-stride over the 64-row tiles of its c rows; the query
// fragments stay in registers, key tiles are double-buffered.
__global__ void __launch_bounds__(kScoreThreads, 2) decode_scores_kernel(
    const __nv_bfloat16* __restrict__ keys, int rows, const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ weights, const std::uint64_t* __restrict__ cursor,
    int position, unsigned short* __restrict__ scores, int mask_to,
    unsigned* __restrict__ histogram) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  DecodeSmem& sm = *reinterpret_cast<DecodeSmem*>(smem_raw);
  const int count = visible_rows(query_position(cursor, position, 0), rows);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  for (int t = count + static_cast<int>(blockIdx.x) * kScoreThreads + tid; t < mask_to;
       t += static_cast<int>(gridDim.x) * kScoreThreads)
    scores[t] = kNegativeInfinity;
  const int tiles = (count + kTileRows - 1) / kTileRows;
  if (static_cast<int>(blockIdx.x) >= tiles) return;
  const bool keep_histogram = histogram != nullptr;
  if (keep_histogram)
    for (int i = tid; i < 256; i += kScoreThreads) sm.hist[i] = 0;
  if (tid < kHeads) sm.weight[tid] = scaled_weight(weights, tid);
  const int half = warp >> 2, mtile = warp & 3;
  const int g = lane >> 2, t4 = lane & 3;
  // B fragments: B[k][n] = q[32 half + 8 nt + n][16 ks + k].
  unsigned bq[4][8][2];
  const auto* q32 = reinterpret_cast<const unsigned*>(query);
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int head = 32 * half + 8 * nt + g;
      bq[nt][ks][0] = q32[(head * kDim + 16 * ks + 2 * t4) / 2];
      bq[nt][ks][1] = q32[(head * kDim + 16 * ks + 8 + 2 * t4) / 2];
    }
  const auto* key_bytes = reinterpret_cast<const unsigned char*>(keys);
  int stage = 0;
  issue_key_tile(smem_addr(sm.keys[0]), key_bytes, static_cast<int>(blockIdx.x) * kTileRows,
                 count, tid);
  for (int tile = static_cast<int>(blockIdx.x); tile < tiles;
       tile += static_cast<int>(gridDim.x)) {
    const int next = tile + static_cast<int>(gridDim.x);
    if (next < tiles) issue_key_tile(smem_addr(sm.keys[stage ^ 1]), key_bytes, next * kTileRows,
                                     count, tid);
    else cp_commit();
    cp_wait<1>();
    __syncthreads();
    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0F;
    const unsigned base = smem_addr(sm.keys[stage]);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      unsigned a[4];
      key_fragment(a, base, mtile, ks, lane);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) mma_bf16(acc[nt], a, bq[nt][ks][0], bq[nt][ks][1]);
    }
    store_products(sm.products, acc, sm.weight, mtile, half, lane);
    __syncthreads();
    {
      const int row = tid >> 2, part = tid & 3;
      const int global_row = tile * kTileRows + row;
      const float total = ordered_head_sum(sm.products[row], count, part);
      if (part == 0 && global_row < count) {
        const unsigned short bits = torch_bf16(total);
        scores[global_row] = bits;
        if (keep_histogram) atomicAdd(&sm.hist[topk_key(bits) >> 8], 1U);
      }
    }
    stage ^= 1;
    __syncthreads();
  }
  cp_wait<0>();
  if (keep_histogram)
    for (int i = tid; i < 256; i += kScoreThreads)
      if (sm.hist[i]) atomicAdd(&histogram[i], sm.hist[i]);
}

struct BatchSmem {
  unsigned char keys[kTileRows * kRowBytes];  // 16 KB, XOR-swizzled
  unsigned char query[kHeads * kRowBytes];    // 16 KB, XOR-swizzled
  unsigned short products[kTileRows][kProductStride];
  float weight[kHeads];
};

// Many queries: CTA (x, y) = key tile x for queries 8y .. 8y + 7. The key
// fragments stay in registers across the queries; each query is staged in
// shared memory. Logits: out [query rows][out_stride] for the first q_rows
// rows of 128 (a query = 64 consecutive rows; the rest of the last one is
// zero and not written); scores: out [queries][out_stride] with [c, mask_to)
// set to -inf.
template <bool Logits>
__global__ void __launch_bounds__(kScoreThreads, 2) batch_kernel(
    const __nv_bfloat16* __restrict__ keys, int rows, const __nv_bfloat16* __restrict__ query,
    int queries, int q_rows, const __nv_bfloat16* __restrict__ weights,
    const std::uint64_t* __restrict__ cursor, int position, unsigned short* __restrict__ out,
    int out_stride, int mask_to) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  BatchSmem& sm = *reinterpret_cast<BatchSmem*>(smem_raw);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int half = warp >> 2, mtile = warp & 3;
  const int row0 = static_cast<int>(blockIdx.x) * kTileRows;
  const int first = static_cast<int>(blockIdx.y) * kBatchQueries;
  const int last = min(first + kBatchQueries, queries);
  const auto count_of = [&](int s) {
    return Logits ? rows : visible_rows(query_position(cursor, position, s), rows);
  };
  // c grows with s, so the last query decides whether this tile is scored.
  const bool scored = row0 < count_of(last - 1);
  unsigned a[8][4];
  if (scored) {
    const unsigned key_base = smem_addr(sm.keys);
    issue_key_tile(key_base, reinterpret_cast<const unsigned char*>(keys), row0, rows, tid);
    cp_wait<0>();
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) key_fragment(a[ks], key_base, mtile, ks, lane);
  }
  const unsigned query_base = smem_addr(sm.query);
  for (int s = first; s < last; ++s) {
    const int count = count_of(s);
    if (count <= row0) {  // nothing of this tile is visible to query s
      if constexpr (!Logits) {
        const int end = min(row0 + kTileRows, mask_to);
        for (int t = row0 + tid; t < end; t += kScoreThreads)
          out[static_cast<std::size_t>(s) * out_stride + t] = kNegativeInfinity;
      }
      continue;
    }
    const auto* q_bytes = reinterpret_cast<const unsigned char*>(query) +
                          static_cast<std::size_t>(s) * kHeads * kRowBytes;
    const int live_rows = min(kHeads, q_rows - s * kHeads);
#pragma unroll
    for (int c = tid; c < kHeads * 16; c += kScoreThreads) {
      const int r = c >> 4, ch = c & 15;
      const bool live = r < live_rows;
      cp_async16(query_base + r * kRowBytes + ((ch ^ (r & 7)) << 4),
                 q_bytes + (live ? r * kRowBytes + ch * 16 : 0), live);
    }
    cp_commit();
    if (!Logits && tid < kHeads)
      sm.weight[tid] = scaled_weight(weights + static_cast<std::size_t>(s) * kHeads, tid);
    cp_wait<0>();
    __syncthreads();
    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0F;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        // matrices: heads h0 + 0..7 / + 8..15 x k-halves lo / hi of block ks.
        const int head = 32 * half + 16 * pair + (lane & 7) + 8 * (lane >> 4);
        const int ch = 2 * ks + ((lane >> 3) & 1);
        unsigned b[4];
        ldsm_x4(b, query_base + head * kRowBytes + ((ch ^ (head & 7)) << 4));
        mma_bf16(acc[2 * pair], a[ks], b[0], b[1]);
        mma_bf16(acc[2 * pair + 1], a[ks], b[2], b[3]);
      }
    }
    __syncthreads();  // the staged query is free again
    if constexpr (Logits) {
      const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int t = row0 + mtile * 16 + g + (i >= 2 ? 8 : 0);
          const int head = 32 * half + 8 * nt + 2 * t4 + (i & 1);
          if (t < rows && head < live_rows)
            out[(static_cast<std::size_t>(s) * kHeads + head) * out_stride + t] =
                bf16_rn(acc[nt][i]);
        }
    } else {
      store_products(sm.products, acc, sm.weight, mtile, half, lane);
      __syncthreads();
      const int row = tid >> 2, part = tid & 3;
      const int t = row0 + row;
      const float total = ordered_head_sum(sm.products[row], count, part);
      if (part == 0) {
        if (t < count)
          out[static_cast<std::size_t>(s) * out_stride + t] = torch_bf16(total);
        else if (t < mask_to)
          out[static_cast<std::size_t>(s) * out_stride + t] = kNegativeInfinity;
      }
      // The next query's products are written only after its staging barrier.
    }
  }
}

// ------------------------------------------------------------------- lists
// count <= 512 takes every row, in one CTA: k <= 32 the bitonic network on
// the gathered order, k > 32 the stable order (key desc, row asc).
// count > 512 (k = 512, a total order (key desc, row asc)): radix-select the
// 512th key on the high byte (the scorer's histogram) and then the low byte,
// collect the rows above it and the first rows (in row order) equal to it,
// and rank them. With scratch the two select passes run on kSelectCtas CTAs;
// without, in the list CTA.
constexpr int kListThreads = 1024;
constexpr int kSelectCtas = 96;
constexpr int kSelectThreads = 256;
// Scratch of the multi-CTA select (one query).
constexpr std::size_t kScratchLow = 0;             // u32[256] low-byte histogram
constexpr std::size_t kScratchGreaterCount = 1024; // u32 rows above the k-th key
constexpr std::size_t kScratchZeroed = 1040;       // bytes cleared by each call
constexpr std::size_t kScratchEqualCount = 1040;   // u32[kSelectCtas] rows == k-th key
constexpr std::size_t kScratchGreaterRows = 1536;  // i32[512]
constexpr std::size_t kScratchEqualRows = 4096;    // i32[kSelectCtas][512]
constexpr std::size_t kScratchBytes =
    kScratchEqualRows + std::size_t{kSelectCtas} * kTopK * sizeof(int);
static_assert(kScratchEqualCount + kSelectCtas * sizeof(unsigned) <= kScratchGreaterRows);

// bin b with sum(hist[b+1..255]) < target <= sum(hist[b..255]); *above =
// sum(hist[b+1..255]). Every thread of the block calls it (>= 256 threads).
__device__ void select_bin(const unsigned* hist, unsigned* scan, unsigned target, int* bin,
                           int* above) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 256) scan[tid] = hist[255 - tid];  // scan[t] = sum(hist[255 - t .. 255])
  __syncthreads();
  for (int offset = 1; offset < 256; offset <<= 1) {
    unsigned add = 0;
    if (tid < 256 && tid >= offset) add = scan[tid - offset];
    __syncthreads();
    if (tid < 256) scan[tid] += add;
    __syncthreads();
  }
  if (tid < 256) {
    const unsigned inclusive = scan[tid];
    const unsigned exclusive = tid ? scan[tid - 1] : 0U;
    if (exclusive < target && inclusive >= target) {
      *bin = 255 - tid;
      *above = static_cast<int>(exclusive);
    }
  }
  __syncthreads();
}
__device__ __forceinline__ int select_chunk(int count) {
  return (((count + kSelectCtas - 1) / kSelectCtas) + 7) & ~7;
}

// Pass 1: low-byte histogram of the rows in the k-th key's high-byte bin.
__global__ void __launch_bounds__(kSelectThreads) select_low_kernel(
    const unsigned short* __restrict__ scores, const unsigned* __restrict__ histogram, int rows,
    const std::uint64_t* __restrict__ cursor, int position, unsigned char* __restrict__ scratch) {
  __shared__ unsigned hist[256], scan[256], low[256];
  __shared__ int bin, above;
  const int count = visible_rows(query_position(cursor, position, 0), rows);
  if (count <= kTopK) return;
  const int tid = static_cast<int>(threadIdx.x);
  hist[tid] = histogram[tid];
  low[tid] = 0;
  __syncthreads();
  select_bin(hist, scan, kTopK, &bin, &above);
  const int high = bin;
  const int chunk = select_chunk(count);
  const int begin = static_cast<int>(blockIdx.x) * chunk;
  const int end = min(begin + chunk, count);
  for (int i = begin + tid; i < end; i += kSelectThreads) {
    const unsigned key = topk_key(scores[i]);
    if (static_cast<int>(key >> 8) == high) atomicAdd(&low[key & 255U], 1U);
  }
  __syncthreads();
  if (low[tid]) atomicAdd(reinterpret_cast<unsigned*>(scratch + kScratchLow) + tid, low[tid]);
}

// Pass 2: rows above the k-th key (any order) and, per chunk, the first rows
// equal to it in row order (at most the number still to take).
__global__ void __launch_bounds__(kSelectThreads) select_collect_kernel(
    const unsigned short* __restrict__ scores, const unsigned* __restrict__ histogram, int rows,
    const std::uint64_t* __restrict__ cursor, int position, unsigned char* __restrict__ scratch) {
  __shared__ unsigned hist[256], scan[256], low[256];
  __shared__ unsigned warp_equal[kSelectThreads / 32];
  __shared__ int bin, above, running;
  const int count = visible_rows(query_position(cursor, position, 0), rows);
  if (count <= kTopK) return;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  hist[tid] = histogram[tid];
  low[tid] = reinterpret_cast<const unsigned*>(scratch + kScratchLow)[tid];
  if (tid == 0) running = 0;
  __syncthreads();
  select_bin(hist, scan, kTopK, &bin, &above);
  const int high = bin, above_high = above;
  select_bin(low, scan, static_cast<unsigned>(kTopK - above_high), &bin, &above);
  const unsigned kth = (static_cast<unsigned>(high) << 8) | static_cast<unsigned>(bin);
  const int take = kTopK - (above_high + above);
  auto* greater_count = reinterpret_cast<unsigned*>(scratch + kScratchGreaterCount);
  auto* greater_rows = reinterpret_cast<int*>(scratch + kScratchGreaterRows);
  auto* equal_rows = reinterpret_cast<int*>(scratch + kScratchEqualRows) +
                     static_cast<std::size_t>(blockIdx.x) * kTopK;
  const int chunk = select_chunk(count);
  const int begin = static_cast<int>(blockIdx.x) * chunk;
  const int end = min(begin + chunk, count);
  for (int base = begin; base < end; base += kSelectThreads) {
    const int i = base + tid;
    const unsigned key = i < end ? topk_key(scores[i]) : 0U;
    const bool equal = i < end && key == kth;
    if (i < end && key > kth) greater_rows[atomicAdd(greater_count, 1U)] = i;
    const unsigned mask = __ballot_sync(0xffffffffU, equal);
    if (lane == 0) warp_equal[warp] = static_cast<unsigned>(__popc(mask));
    __syncthreads();
    int slot = running + __popc(mask & ((1U << lane) - 1U));
    for (int w = 0; w < warp; ++w) slot += static_cast<int>(warp_equal[w]);
    if (equal && slot < take) equal_rows[slot] = i;
    __syncthreads();
    if (tid == 0) {
      int total = 0;
      for (int w = 0; w < kSelectThreads / 32; ++w) total += static_cast<int>(warp_equal[w]);
      running += total;
    }
    __syncthreads();
  }
  if (tid == 0)
    reinterpret_cast<unsigned*>(scratch + kScratchEqualCount)[blockIdx.x] =
        static_cast<unsigned>(running);
}

struct ListSmem {
  unsigned hist[256];
  unsigned scan[kListThreads];
  unsigned long long order[kTopK];  // (0xffff - key) << 32 | row: ascending = torch order
  int row[kTopK];
  // bitonic network state (k <= 32)
  unsigned short bkey[32];
  int bval[32];
  bool bvalid[32];
  int bin, above;
};

// Exclusive scan of one value per thread (1024 threads).
__device__ unsigned block_exclusive(ListSmem& sm, unsigned value, unsigned* total) {
  const int tid = static_cast<int>(threadIdx.x);
  sm.scan[tid] = value;
  __syncthreads();
  for (int offset = 1; offset < kListThreads; offset <<= 1) {
    const unsigned add = tid >= offset ? sm.scan[tid - offset] : 0U;
    __syncthreads();
    sm.scan[tid] += add;
    __syncthreads();
  }
  const unsigned inclusive = sm.scan[tid];
  *total = sm.scan[kListThreads - 1];
  __syncthreads();
  return inclusive - value;
}

__device__ __forceinline__ void bitonic_swap(ListSmem& sm, int a, int b, bool direction) {
  const bool swap = (gt_op(sm.bkey[a], sm.bkey[b]) && sm.bvalid[a]) || !sm.bvalid[b];
  if (swap == direction) {
    const unsigned short key = sm.bkey[a];
    sm.bkey[a] = sm.bkey[b];
    sm.bkey[b] = key;
    const int val = sm.bval[a];
    sm.bval[a] = sm.bval[b];
    sm.bval[b] = val;
    const bool valid = sm.bvalid[a];
    sm.bvalid[a] = sm.bvalid[b];
    sm.bvalid[b] = valid;
  }
}
// at::native::bitonicSortKVInPlace<.., 16 threads, 2 items> with GTOp, on
// one warp (lanes < 16 hold the comparators).
__device__ void small_bitonic(ListSmem& sm, int lane) {
  for (unsigned size = 2; size < 32; size *= 2) {
    const bool flag = (static_cast<unsigned>(lane) & (size / 2)) != 0;
    for (unsigned stride = size / 2; stride > 0; stride /= 2) {
      __syncwarp();
      if (lane < 16) {
        const unsigned pos = 2 * lane - (lane & (stride - 1));
        bitonic_swap(sm, static_cast<int>(pos), static_cast<int>(pos + stride), flag);
      }
    }
  }
  for (unsigned stride = 16; stride > 0; stride /= 2) {
    __syncwarp();
    if (lane < 16) {
      const unsigned pos = 2 * lane - (lane & (stride - 1));
      bitonic_swap(sm, static_cast<int>(pos), static_cast<int>(pos + stride), false);
    }
  }
  __syncwarp();
}
__device__ __forceinline__ unsigned long long order_key(unsigned key, int row) {
  return (static_cast<unsigned long long>(0xffffU - key) << 32) | static_cast<unsigned>(row);
}
// Ranks the k candidates sm.row[0..k) by (key desc, row asc) into the list.
__device__ void rank_candidates(ListSmem& sm, const unsigned short* scores, int k, int* list) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < k) sm.order[tid] = order_key(topk_key(scores[sm.row[tid]]), sm.row[tid]);
  __syncthreads();
  if (tid < k) {
    const unsigned long long mine = sm.order[tid];
    int rank = 0;
    for (int j = 0; j < k; ++j) rank += sm.order[j] < mine;
    list[128 + rank] = 128 + static_cast<int>(mine & 0xffffffffULL);
  }
}

// One CTA per query: window entries, the compressed entries in official
// order, the -1 padding up to pad_to and the list length.
__global__ void __launch_bounds__(kListThreads) list_kernel(
    const unsigned short* __restrict__ all_scores, int score_stride,
    const unsigned* __restrict__ histograms, int rows, const std::uint64_t* __restrict__ cursor,
    int position, int* __restrict__ lists, int list_stride, int* __restrict__ lengths,
    int pad_to, const unsigned char* __restrict__ scratch) {
  __shared__ ListSmem sm;
  const int s = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
  const int p = query_position(cursor, position, s);
  const int count = visible_rows(p, rows);
  const int k = min(kTopK, count);
  const int base = p == 0 ? 1 : 128;
  const int total_length = base + k;
  const unsigned short* scores = all_scores + static_cast<std::size_t>(s) * score_stride;
  int* list = lists + static_cast<std::size_t>(s) * list_stride;
  if (tid < 128) list[tid] = window_entry(p, tid);
  for (int i = max(total_length, 128) + tid; i < pad_to; i += kListThreads) list[i] = -1;
  if (lengths && tid == 0) lengths[s] = total_length;
  if (k == 0) return;

  if (count <= 32) {
    // Every row is taken (kth = the minimum key); gather [> kth] then
    // [== kth], each in row order, then the torch bitonic network.
    if (tid >= 32) return;
    const bool live = lane < count;
    const unsigned short bits = live ? scores[lane] : 0;
    const unsigned key = live ? topk_key(bits) : 0xffffffffU;
    unsigned kth = key;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      kth = min(kth, __shfl_xor_sync(0xffffffffU, kth, offset));
    const unsigned greater = __ballot_sync(0xffffffffU, live && key > kth);
    const unsigned equal = __ballot_sync(0xffffffffU, live && key == kth);
    const unsigned below = (1U << lane) - 1U;
    sm.bkey[lane] = 0;
    sm.bval[lane] = 0;
    sm.bvalid[lane] = lane < count;
    __syncwarp();
    if (live) {
      const int slot = key > kth ? __popc(greater & below)
                                 : __popc(greater) + __popc(equal & below);
      sm.bkey[slot] = bits;
      sm.bval[slot] = lane;
    }
    small_bitonic(sm, lane);
    if (lane < count) list[128 + lane] = 128 + sm.bval[lane];
    return;
  }
  if (count <= kTopK) {  // every row is taken and k > 32
    if (tid < count) sm.row[tid] = tid;
    __syncthreads();
    rank_candidates(sm, scores, count, list);
    return;
  }

  // count > 512: the k-th key from the high-byte and low-byte histograms.
  const int segment = (((count + kListThreads - 1) / kListThreads) + 7) & ~7;
  const int first = tid * segment;
  const int last = min(first + segment, count);
  if (histograms) {
    if (tid < 256) sm.hist[tid] = histograms[static_cast<std::size_t>(s) * 256 + tid];
    __syncthreads();
  } else {
    if (tid < 256) sm.hist[tid] = 0;
    __syncthreads();
    for (int i = first; i < last; ++i) atomicAdd(&sm.hist[topk_key(scores[i]) >> 8], 1U);
    __syncthreads();
  }
  select_bin(sm.hist, sm.scan, kTopK, &sm.bin, &sm.above);
  const int high = sm.bin, above_high = sm.above;
  if (scratch) {
    if (tid < 256) sm.hist[tid] = reinterpret_cast<const unsigned*>(scratch + kScratchLow)[tid];
  } else {
    if (tid < 256) sm.hist[tid] = 0;
    __syncthreads();
    for (int i = first; i < last; ++i) {
      const unsigned key = topk_key(scores[i]);
      if (static_cast<int>(key >> 8) == high) atomicAdd(&sm.hist[key & 255U], 1U);
    }
  }
  __syncthreads();
  select_bin(sm.hist, sm.scan, static_cast<unsigned>(kTopK - above_high), &sm.bin, &sm.above);
  const unsigned kth = (static_cast<unsigned>(high) << 8) | static_cast<unsigned>(sm.bin);
  const int greater_total = above_high + sm.above;
  const int take = kTopK - greater_total;
  if (scratch) {
    // Rows above kth (collected in any order), then the first `take` rows
    // equal to kth: chunk c holds its first ones, after prefix[c] in row order.
    if (tid < greater_total)
      sm.row[tid] = reinterpret_cast<const int*>(scratch + kScratchGreaterRows)[tid];
    if (tid == 0) {
      const auto* equal_count = reinterpret_cast<const unsigned*>(scratch + kScratchEqualCount);
      unsigned prefix = 0;
      for (int c = 0; c < kSelectCtas; ++c) {
        sm.scan[c] = prefix;
        prefix += equal_count[c];
      }
    }
    __syncthreads();
    if (tid < take) {
      int c = kSelectCtas - 1;
      while (sm.scan[c] > static_cast<unsigned>(tid)) --c;
      sm.row[greater_total + tid] = reinterpret_cast<const int*>(scratch + kScratchEqualRows)
          [static_cast<std::size_t>(c) * kTopK + (tid - static_cast<int>(sm.scan[c]))];
    }
    __syncthreads();
  } else {
    unsigned n_greater = 0, n_equal = 0;
    for (int i = first; i < last; ++i) {
      const unsigned key = topk_key(scores[i]);
      n_greater += key > kth;
      n_equal += key == kth;
    }
    unsigned greater_sum = 0, equal_sum = 0;
    const unsigned greater_offset = block_exclusive(sm, n_greater, &greater_sum);
    const unsigned equal_offset = block_exclusive(sm, n_equal, &equal_sum);
    unsigned g = greater_offset, e = equal_offset;
    for (int i = first; i < last; ++i) {
      const unsigned key = topk_key(scores[i]);
      if (key > kth) {
        sm.row[g++] = i;
      } else if (key == kth) {
        if (e < static_cast<unsigned>(take)) sm.row[greater_total + e] = i;
        ++e;
      }
    }
    __syncthreads();
  }
  rank_candidates(sm, scores, kTopK, list);
}

}  // namespace

extern "C" const char* mirage_v4_indexer_contract(void) {
  return "R-idx/1: logit=cvt.rn.bf16(mma.m16n8k16.bf16.f32 chain over k16 blocks 0..7 from +0); "
         "x=bf16(relu(logit)*bf16(w*0x1.6a09e6p-7)); score=bf16(torch sum(dim=2) order of c); "
         "list=official decode window + 128+torch.topk(min(512,c)) order; c=min((p+1)/4,rows)";
}

// Every entry treats an empty problem (no queries, no rows) as a no-op before
// it looks at pointers: torch hands out null data pointers for empty tensors,
// e.g. the Indexer einsum over the zero rows of positions 0..2.
namespace {
// Logits of q_rows rows of 128 (any head count) against `rows` keys.
cudaError_t pinned_logits(const void* q, int q_rows, const void* keys, int rows, void* logits,
                          cudaStream_t stream) {
  if (q_rows < 0 || rows < 0) return cudaErrorInvalidValue;
  if (q_rows == 0 || rows == 0) return cudaSuccess;
  if (!q || !keys || !logits) return cudaErrorInvalidValue;
  const int queries = (q_rows + kHeads - 1) / kHeads;
  const dim3 grid(static_cast<unsigned>((rows + kTileRows - 1) / kTileRows),
                  static_cast<unsigned>((queries + kBatchQueries - 1) / kBatchQueries));
  batch_kernel<true><<<grid, kScoreThreads, sizeof(BatchSmem), stream>>>(
      static_cast<const __nv_bfloat16*>(keys), rows, static_cast<const __nv_bfloat16*>(q),
      queries, q_rows, nullptr, nullptr, 0, static_cast<unsigned short*>(logits), rows, 0);
  return cudaGetLastError();
}
}  // namespace

extern "C" cudaError_t mirage_v4_indexer_logits(const void* q, int queries, const void* keys,
                                                int rows, void* logits, cudaStream_t stream) {
  if (queries < 0 || queries > (1 << 24)) return cudaErrorInvalidValue;
  return pinned_logits(q, queries * kHeads, keys, rows, logits, stream);
}

extern "C" int mirage_v4_indexer_score(const void* q, const void* kv, void* out, int queries,
                                       int heads, int rows, void* cuda_stream) {
  if (queries < 0 || heads < 0 ||
      static_cast<long long>(queries) * heads > (1LL << 30))
    return static_cast<int>(cudaErrorInvalidValue);
  return static_cast<int>(pinned_logits(q, queries * heads, kv, rows, out,
                                        static_cast<cudaStream_t>(cuda_stream)));
}

extern "C" cudaError_t mirage_v4_indexer_scores(const void* q, const void* weights, int queries,
                                                const void* keys, int rows, const void* cursor,
                                                int position, void* scores, int score_stride,
                                                int mask_to, void* histogram,
                                                cudaStream_t stream) {
  if (queries < 0 || rows < 0 || position < 0 || mask_to < 0) return cudaErrorInvalidValue;
  const int covered = rows > mask_to ? rows : mask_to;
  if (queries == 0 || covered == 0) return cudaSuccess;
  if (!q || !weights || !scores || (rows > 0 && !keys)) return cudaErrorInvalidValue;
  const auto* cursor_value = static_cast<const std::uint64_t*>(cursor);
  if (queries == 1) {
    const int tiles = (covered + kTileRows - 1) / kTileRows;
    decode_scores_kernel<<<tiles < kDecodeGrid ? tiles : kDecodeGrid, kScoreThreads,
                           sizeof(DecodeSmem), stream>>>(
        static_cast<const __nv_bfloat16*>(keys), rows, static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(weights), cursor_value, position,
        static_cast<unsigned short*>(scores), mask_to, static_cast<unsigned*>(histogram));
    return cudaGetLastError();
  }
  // Several queries: no histogram (the list kernel builds its own).
  if (histogram || score_stride < rows || score_stride < mask_to) return cudaErrorInvalidValue;
  const dim3 grid(static_cast<unsigned>((covered + kTileRows - 1) / kTileRows),
                  static_cast<unsigned>((queries + kBatchQueries - 1) / kBatchQueries));
  batch_kernel<false><<<grid, kScoreThreads, sizeof(BatchSmem), stream>>>(
      static_cast<const __nv_bfloat16*>(keys), rows, static_cast<const __nv_bfloat16*>(q),
      queries, queries * kHeads, static_cast<const __nv_bfloat16*>(weights), cursor_value,
      position, static_cast<unsigned short*>(scores), score_stride, mask_to);
  return cudaGetLastError();
}

extern "C" unsigned long long mirage_v4_indexer_list_scratch_bytes(void) { return kScratchBytes; }

extern "C" cudaError_t mirage_v4_indexer_list(const void* scores, int score_stride,
                                              const void* histogram, int queries, int rows,
                                              const void* cursor, int position, void* list,
                                              int list_stride, void* length, int pad_to,
                                              void* scratch, cudaStream_t stream) {
  const int longest = 128 + (rows < kTopK ? rows : kTopK);
  if (queries < 0 || rows < 0 || position < 0 || pad_to < 0) return cudaErrorInvalidValue;
  if (queries == 0) return cudaSuccess;
  if (!list || (rows > 0 && !scores) || list_stride < pad_to || list_stride < longest ||
      (queries > 1 && score_stride < rows))
    return cudaErrorInvalidValue;
  const auto* cursor_value = static_cast<const std::uint64_t*>(cursor);
  // The multi-CTA select needs the scorer's histogram; it serves one query.
  auto* select = queries == 1 && rows > kTopK && histogram
                     ? static_cast<unsigned char*>(scratch) : nullptr;
  if (select) {
    cudaError_t status = cudaMemsetAsync(select, 0, kScratchZeroed, stream);
    if (status != cudaSuccess) return status;
    select_low_kernel<<<kSelectCtas, kSelectThreads, 0, stream>>>(
        static_cast<const unsigned short*>(scores), static_cast<const unsigned*>(histogram), rows,
        cursor_value, position, select);
    select_collect_kernel<<<kSelectCtas, kSelectThreads, 0, stream>>>(
        static_cast<const unsigned short*>(scores), static_cast<const unsigned*>(histogram), rows,
        cursor_value, position, select);
  }
  list_kernel<<<queries, kListThreads, 0, stream>>>(
      static_cast<const unsigned short*>(scores), score_stride,
      static_cast<const unsigned*>(histogram), rows, cursor_value, position,
      static_cast<int*>(list), list_stride, static_cast<int*>(length), pad_to, select);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_v4_indexer_prefill_scorer(void* /*opaque*/, const void* q,
                                                        void* weights, const void* cache,
                                                        void* scores, int score_stride,
                                                        int columns, int position_base, int rows,
                                                        cudaStream_t stream) {
  if (rows < 0 || columns < 0) return cudaErrorInvalidValue;
  return mirage_v4_indexer_scores(q, weights, rows, cache, columns, nullptr, position_base,
                                  scores, score_stride, columns, nullptr, stream);
}
