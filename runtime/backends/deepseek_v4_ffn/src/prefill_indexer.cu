// Prefill (many-query) Indexer of a ratio-4 layer under contract R-idx
// (indexer_score.h): scores and index lists bit-identical to M2's
// src/indexer_score.cu (mirage_v4_indexer_prefill_scorer + mirage_v4_indexer_list),
// restructured for throughput. Design and entry points: prefill_indexer.cuh.
//
// Per element the arithmetic is M2's, instruction for instruction:
//  * logit = cvt.rn.bf16(D), D = mma.m16n8k16.row.col.f32.bf16.bf16.f32 chained
//    over k16 blocks 0..7 in order from +0; keys are the A operand (M2's
//    swizzled ldmatrix layout, key t at MMA row t % 16), query heads the B
//    operand with M2's k layout. Only the column that carries a head changes
//    (an MMA element depends only on its A row, B column and C input).
//  * x = bf16(relu(logit) * bf16(w * fl(128^-0.5 * 64^-0.5))) in FP32; relu is
//    max.NaN on the BF16 logit (zero signs cannot reach the sum: every partial
//    starts as +0 + x; NaN stays NaN and every NaN score is 0x7fc0).
//  * score = torch_bf16(head sum) in M2's order for the query's c (c == 1 lane
//    tree; c % 4 == 0 && c >= 128: (P0+P2)+(P1+P3) of P_r = ((a0+a1)+a2)+a3,
//    a_i = sum_j x[r+4i+16j]; otherwise ((A0+A1)+A2)+A3, A_r = sum_j x[r+4j]).
//  * list: M2's decode list (window entries, torch.topk order of min(512, c)
//    rows: c <= 32 the replica of torch's bitonic network, otherwise the total
//    order (key desc, row asc) of TopKTypeConfig<bf16> keys).
#include "prefill_indexer.cuh"

#include "mirage/backends/deepseek_v4_ffn/indexer_score.h"
#include "prefill_layer.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kHeads = 64;
constexpr int kDim = 128;
constexpr int kRowBytes = kDim * 2;
constexpr float kWeightScale = 0x1.6a09e6p-7F;  // fl(128^-0.5 * 64^-0.5)
constexpr int kTopK = 512;
constexpr unsigned short kNegativeInfinity = 0xff80;
constexpr unsigned kFull = 0xffffffffU;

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
// {hi, lo} -> packed BF16 pair (the same RN conversion as bf16_rn per half).
__device__ __forceinline__ unsigned bf16x2_rn(float hi, float lo) {
  unsigned r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// relu of both halves: x > 0 -> x, x <= 0 -> +-0, NaN -> NaN.
__device__ __forceinline__ unsigned relu_bf16x2(unsigned x) {
  unsigned r;
  asm("max.NaN.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(0U));
  return r;
}
__device__ __forceinline__ float lo_value(unsigned x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float hi_value(unsigned x) { return __uint_as_float(x & 0xffff0000U); }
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
__device__ __forceinline__ int visible_rows(int position, int rows) {
  return min((position + 1) / 4, rows);
}
// Official decode window list entry i (length 128; p == 0 uses entry 0 only).
__device__ __forceinline__ int window_entry(int position, int i) {
  if (position == 0) return i == 0 ? 0 : -1;
  if (position < 127) return i <= position ? i : -1;
  return (position % 128 + 1 + i) & 127;
}
__device__ __forceinline__ float scaled_weight(const __nv_bfloat16* weights, int head) {
  return bf16_value(bf16_rn(f_mul(bf16_value(__bfloat16_as_ushort(weights[head])), kWeightScale)));
}
__device__ __forceinline__ int warp_exclusive(int value, int lane) {
  int x = value;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(kFull, x, d);
    if (lane >= d) x += t;
  }
  return x - value;
}

// ------------------------------------------------------------------ lists
struct WarpList {
  unsigned low[256];
  int row[kTopK];
  unsigned comp[kTopK];
  unsigned short bkey[32];
  int bval[32];
  bool bvalid[32];
};

// Rows [0, count) of one score row in order, 256 per step: lane l gets rows
// base + 8l - off .. + 7 (16-byte loads where the 8 are all valid, L2 path).
struct RowScan {
  const unsigned short* aligned;
  int off, total;
  __device__ RowScan(const unsigned short* row, int count) {
    off = static_cast<int>((reinterpret_cast<std::uintptr_t>(row) >> 1) & 7U);
    aligned = row - off;
    total = off + count;
  }
  __device__ __forceinline__ unsigned load(int e, unsigned short (&v)[8]) const {
    if (e >= off && e + 8 <= total) {
      const uint4 u = __ldcg(reinterpret_cast<const uint4*>(aligned + e));
      v[0] = static_cast<unsigned short>(u.x & 0xffffU);
      v[1] = static_cast<unsigned short>(u.x >> 16);
      v[2] = static_cast<unsigned short>(u.y & 0xffffU);
      v[3] = static_cast<unsigned short>(u.y >> 16);
      v[4] = static_cast<unsigned short>(u.z & 0xffffU);
      v[5] = static_cast<unsigned short>(u.z >> 16);
      v[6] = static_cast<unsigned short>(u.w & 0xffffU);
      v[7] = static_cast<unsigned short>(u.w >> 16);
      return 0xffU;
    }
    unsigned valid = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int index = e + i;
      if (index >= off && index < total) {
        v[i] = __ldcg(aligned + index);
        valid |= 1U << i;
      } else {
        v[i] = 0;
      }
    }
    return valid;
  }
};
constexpr int kScanBatch = 4;  // 256-row steps in flight per lane

// High-byte histogram of TopKTypeConfig keys (a lane-local run cache keeps
// clustered scores from serializing on one shared-memory bin).
__device__ void high_histogram(const unsigned short* row, int count, unsigned* hist, int lane) {
  const RowScan scan(row, count);
  unsigned cached = 0xffffffffU, run = 0;
  for (int base = 0; base < scan.total; base += 256 * kScanBatch) {
    unsigned short v[kScanBatch][8];
    unsigned valid[kScanBatch];
#pragma unroll
    for (int b = 0; b < kScanBatch; ++b) valid[b] = scan.load(base + 256 * b + 8 * lane, v[b]);
#pragma unroll
    for (int b = 0; b < kScanBatch; ++b)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (!((valid[b] >> i) & 1U)) continue;
        const unsigned bin = topk_key(v[b][i]) >> 8;
        if (bin == cached) {
          ++run;
        } else {
          if (run) atomicAdd(&hist[cached], run);
          cached = bin;
          run = 1;
        }
      }
  }
  if (run) atomicAdd(&hist[cached], run);
}

// bin b with sum(hist[b+1..255]) < target <= sum(hist[b..255]) (target <= the
// total); *above = sum(hist[b+1..255]). Lane l owns bins 255 - 8l .. 248 - 8l.
__device__ __forceinline__ int warp_select_bin(const unsigned* hist, unsigned target,
                                               unsigned* above, int lane) {
  unsigned v[8], sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = hist[255 - 8 * lane - i];
    sum += v[i];
  }
  unsigned inclusive = sum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const unsigned t = __shfl_up_sync(kFull, inclusive, d);
    if (lane >= d) inclusive += t;
  }
  const unsigned exclusive = inclusive - sum;
  const bool mine = exclusive < target && target <= inclusive;
  const int owner = __ffs(__ballot_sync(kFull, mine)) - 1;
  int bin = 0;
  unsigned run = exclusive;
  if (mine) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (run + v[i] >= target) {
        bin = 255 - 8 * lane - i;
        break;
      }
      run += v[i];
    }
  }
  *above = __shfl_sync(kFull, run, owner);
  return __shfl_sync(kFull, bin, owner);
}

// Ascending bitonic sort of 512 distinct keys, 16 per lane (element 16 lane + r).
__device__ __forceinline__ void warp_bitonic512(unsigned (&v)[16], int lane) {
#pragma unroll
  for (int k = 2; k <= 512; k <<= 1) {
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (j >= 16) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          const int i = lane * 16 + r;
          const unsigned other = __shfl_xor_sync(kFull, v[r], j >> 4);
          const bool up = (i & k) == 0, lower = (i & j) == 0;
          v[r] = lower == up ? min(v[r], other) : max(v[r], other);
        }
      } else {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          if (r & j) continue;
          const int i = lane * 16 + r;
          const bool up = (i & k) == 0;
          const unsigned a = v[r], b = v[r | j];
          const bool swap = up ? a > b : a < b;
          v[r] = swap ? b : a;
          v[r | j] = swap ? a : b;
        }
      }
    }
  }
}

// M2's replica of at::native::bitonicSortKVInPlace<.., 16 threads, 2 items>
// with GTOp (indexer_score.cu small_bitonic), on one warp.
__device__ __forceinline__ void bitonic_swap(WarpList& ws, int a, int b, bool direction) {
  const bool swap = (gt_op(ws.bkey[a], ws.bkey[b]) && ws.bvalid[a]) || !ws.bvalid[b];
  if (swap == direction) {
    const unsigned short key = ws.bkey[a];
    ws.bkey[a] = ws.bkey[b];
    ws.bkey[b] = key;
    const int val = ws.bval[a];
    ws.bval[a] = ws.bval[b];
    ws.bval[b] = val;
    const bool valid = ws.bvalid[a];
    ws.bvalid[a] = ws.bvalid[b];
    ws.bvalid[b] = valid;
  }
}
__device__ void small_bitonic(WarpList& ws, int lane) {
  for (unsigned size = 2; size < 32; size *= 2) {
    const bool flag = (static_cast<unsigned>(lane) & (size / 2)) != 0;
    for (unsigned stride = size / 2; stride > 0; stride /= 2) {
      __syncwarp();
      if (lane < 16) {
        const unsigned pos = 2 * lane - (lane & (stride - 1));
        bitonic_swap(ws, static_cast<int>(pos), static_cast<int>(pos + stride), flag);
      }
    }
  }
  for (unsigned stride = 16; stride > 0; stride /= 2) {
    __syncwarp();
    if (lane < 16) {
      const unsigned pos = 2 * lane - (lane & (stride - 1));
      bitonic_swap(ws, static_cast<int>(pos), static_cast<int>(pos + stride), false);
    }
  }
  __syncwarp();
}

// The decode list of one query by one warp (M2's list_kernel, same output):
// window entries, entries 128 + i = entry_offset + row_i for i < k = min(512, c),
// -1 in [max(length, 128), pad_to), *length. `row` = the query's scores (read
// through L2); `hist` = the high-byte key histogram of the c scores (c > 512).
__device__ void warp_list(const unsigned short* row, int count, int position, const unsigned* hist,
                          WarpList& ws, int* list, int pad_to, int* length, int entry_offset,
                          int lane) {
  const int k = min(kTopK, count);
  const int total_length = (position == 0 ? 1 : 128) + k;
  for (int i = lane; i < 128; i += 32) list[i] = window_entry(position, i);
  for (int i = max(total_length, 128) + lane; i < pad_to; i += 32) list[i] = -1;
  if (length && lane == 0) *length = total_length;
  if (k == 0) return;

  if (count <= 32) {
    // Every row is taken (kth = the minimum key): [> kth] then [== kth], each in
    // row order, then torch's bitonic network.
    const bool live = lane < count;
    const unsigned short bits = live ? __ldcg(row + lane) : static_cast<unsigned short>(0);
    const unsigned key = live ? topk_key(bits) : 0xffffffffU;
    unsigned kth = key;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) kth = min(kth, __shfl_xor_sync(kFull, kth, offset));
    const unsigned greater = __ballot_sync(kFull, live && key > kth);
    const unsigned equal = __ballot_sync(kFull, live && key == kth);
    const unsigned below = (1U << lane) - 1U;
    ws.bkey[lane] = 0;
    ws.bval[lane] = 0;
    ws.bvalid[lane] = lane < count;
    __syncwarp();
    if (live) {
      const int slot = key > kth ? __popc(greater & below) : __popc(greater) + __popc(equal & below);
      ws.bkey[slot] = bits;
      ws.bval[slot] = lane;
    }
    small_bitonic(ws, lane);
    if (lane < count) list[128 + lane] = entry_offset + ws.bval[lane];
    return;
  }

  unsigned v[16];
  if (count <= kTopK) {
    // Every row, ordered by (key desc, row asc).
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int i = 16 * lane + r;
      v[r] = i < count ? ((0xffffU - topk_key(__ldcg(row + i))) << 9) | static_cast<unsigned>(i)
                       : 0xffffffffU;
    }
    warp_bitonic512(v, lane);
#pragma unroll
    for (int r = 0; r < 16; ++r) ws.comp[16 * lane + r] = v[r];
    __syncwarp();
    for (int i = lane; i < count; i += 32) list[128 + i] = entry_offset + static_cast<int>(ws.comp[i] & 511U);
    return;
  }

  // count > 512: the 512th key from the high-byte and low-byte histograms.
  const RowScan scan(row, count);
  unsigned above_high = 0, above_low = 0;
  const int high = warp_select_bin(hist, kTopK, &above_high, lane);
  for (int i = lane; i < 256; i += 32) ws.low[i] = 0;
  __syncwarp();
  for (int base = 0; base < scan.total; base += 256 * kScanBatch) {
    unsigned short sv[kScanBatch][8];
    unsigned valid[kScanBatch];
#pragma unroll
    for (int b = 0; b < kScanBatch; ++b) valid[b] = scan.load(base + 256 * b + 8 * lane, sv[b]);
#pragma unroll
    for (int b = 0; b < kScanBatch; ++b)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const unsigned key = topk_key(sv[b][i]);
        if (((valid[b] >> i) & 1U) && static_cast<int>(key >> 8) == high) atomicAdd(&ws.low[key & 255U], 1U);
      }
  }
  __syncwarp();
  const int low = warp_select_bin(ws.low, kTopK - above_high, &above_low, lane);
  const unsigned kth = (static_cast<unsigned>(high) << 8) | static_cast<unsigned>(low);
  const int take = kTopK - static_cast<int>(above_high + above_low);
  // Rows above kth and the first `take` rows equal to it, in row order (slot =
  // rank among the selected rows); stops once all 512 are found.
  int run_equal = 0, run_selected = 0;
  for (int base = 0; base < scan.total && run_selected < kTopK; base += 256 * kScanBatch) {
    unsigned short sv[kScanBatch][8];
    unsigned valid[kScanBatch];
#pragma unroll
    for (int b = 0; b < kScanBatch; ++b) valid[b] = scan.load(base + 256 * b + 8 * lane, sv[b]);
#pragma unroll
    for (int b = 0; b < kScanBatch; ++b) {
      unsigned gt = 0, eq = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const unsigned key = topk_key(sv[b][i]);
        const bool in = (valid[b] >> i) & 1U;
        gt |= (in && key > kth ? 1U : 0U) << i;
        eq |= (in && key == kth ? 1U : 0U) << i;
      }
      if (__ballot_sync(kFull, (gt | eq) != 0U) == 0U) continue;
      const int n_equal = __popc(eq);
      const int equal_before = warp_exclusive(n_equal, lane);
      const int equal_total = __shfl_sync(kFull, equal_before + n_equal, 31);
      unsigned sel = gt;
      int rank = run_equal + equal_before;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if ((eq >> i) & 1U) {
          if (rank < take) sel |= 1U << i;
          ++rank;
        }
      const int n_selected = __popc(sel);
      const int selected_before = warp_exclusive(n_selected, lane);
      const int selected_total = __shfl_sync(kFull, selected_before + n_selected, 31);
      int slot = run_selected + selected_before;
      const int first_row = base + 256 * b + 8 * lane - scan.off;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if ((sel >> i) & 1U) {
          ws.row[slot] = first_row + i;
          ws.comp[slot] = ((0xffffU - topk_key(sv[b][i])) << 9) | static_cast<unsigned>(slot);
          ++slot;
        }
      run_equal += equal_total;
      run_selected += selected_total;
    }
  }
  __syncwarp();
#pragma unroll
  for (int r = 0; r < 16; ++r) v[r] = ws.comp[16 * lane + r];
  warp_bitonic512(v, lane);
  __syncwarp();
#pragma unroll
  for (int r = 0; r < 16; ++r) ws.comp[16 * lane + r] = v[r];
  __syncwarp();
#pragma unroll
  for (int j = 0; j < kTopK / 32; ++j) {
    const int i = 32 * j + lane;
    list[128 + i] = entry_offset + ws.row[ws.comp[i] & 511U];
  }
}

// ---------------------------------------------------------------- scorer
constexpr int kWarps = 4;  // queries per CTA (one per warp)
constexpr int kThreads = 32 * kWarps;
constexpr int kTile = 64;  // keys per pipeline stage
constexpr int kStageBytes = kTile * kRowBytes;

struct ScoreSmem {
  union {
    unsigned char keys[2][kStageBytes];  // 2 x 16 KB, XOR-swizzled key rows
    WarpList list[kWarps];               // fused list scratch (after the key loop)
  } u;
  unsigned hist[kWarps][256];
  float products[kWarps][kHeads];  // c == 1 only
  int last;                        // fused, split: this CTA finishes the group
};

struct ScoreParams {
  const __nv_bfloat16* q;
  const __nv_bfloat16* weights;
  const __nv_bfloat16* keys;
  unsigned short* scores;
  int* lists;
  int* lengths;
  unsigned* histograms;  // fused with splits: [queries][256] high-byte counts (zero on entry)
  unsigned* arrivals;    // fused with splits: [groups] CTAs done (zero on entry)
  int queries, rows, position, score_stride, mask_to, split_tiles;
  int list_stride, pad_to, entry_offset;
};

// Key rows [row0, row0 + 64) into a swizzled stage (zero past `limit`).
__device__ __forceinline__ void issue_tile(unsigned base, const unsigned char* key_bytes, int row0,
                                           int limit, int tid) {
#pragma unroll
  for (int i = 0; i < kTile * 16 / kThreads; ++i) {
    const int c = tid + i * kThreads;
    const int r = c >> 4, ch = c & 15;
    const int row = row0 + r;
    const bool valid = row < limit;
    cp_async16(base + r * kRowBytes + ((ch ^ (r & 7)) << 4),
               key_bytes + (valid ? static_cast<std::size_t>(row) * kRowBytes + ch * 16 : 0), valid);
  }
  cp_commit();
}
// A fragments (16 key rows x k16) of m-tile mt, k-block ks (M2's key_fragment).
__device__ __forceinline__ void key_fragment(unsigned (&a)[4], unsigned base, int mt, int ks, int lane) {
  const int r = mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ch = 2 * ks + (lane >> 4);
  ldsm_x4(a, base + r * kRowBytes + ((ch ^ (r & 7)) << 4));
}

// Scores of the 16 keys kbase .. kbase + 15 for the warp's query. acc[nt][i]:
// key kbase + g (i < 2) / + g + 8 (i >= 2), head 4 (2 nt + (i & 1)) + t4.
__device__ __forceinline__ void score_epilogue(const float (&acc)[8][4], const float (&wv)[16],
                                               bool tree, int count, int kbase, int lane,
                                               unsigned short* out, unsigned* hist,
                                               float* products) {
  const int g = lane >> 2, t4 = lane & 3;
  float xa[16], xb[16];  // products x[4j + t4] of key g / key g + 8
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const unsigned la = relu_bf16x2(bf16x2_rn(acc[nt][1], acc[nt][0]));
    const unsigned lb = relu_bf16x2(bf16x2_rn(acc[nt][3], acc[nt][2]));
    const unsigned pa = bf16x2_rn(f_mul(hi_value(la), wv[2 * nt + 1]), f_mul(lo_value(la), wv[2 * nt]));
    const unsigned pb = bf16x2_rn(f_mul(hi_value(lb), wv[2 * nt + 1]), f_mul(lo_value(lb), wv[2 * nt]));
    xa[2 * nt] = lo_value(pa);
    xa[2 * nt + 1] = hi_value(pa);
    xb[2 * nt] = lo_value(pb);
    xb[2 * nt + 1] = hi_value(pb);
  }
  if (count == 1) {  // key 0 only: torch's 64-lane tree (M2's ordered_head_sum, c == 1)
    if (g == 0)
#pragma unroll
      for (int j = 0; j < 16; ++j) products[4 * j + t4] = xa[j];
    __syncwarp();
    if (lane == 0) {
      float s[64];
#pragma unroll
      for (int t = 0; t < 64; ++t) s[t] = f_add(0.0F, products[t]);
#pragma unroll
      for (int t = 0; t < 32; ++t) s[t] = f_add(s[t], s[t + 32]);
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
#pragma unroll
        for (int t = 0; t < offset; ++t) s[t] = f_add(s[t], s[t + offset]);
      const unsigned short bits = torch_bf16(s[0]);
      out[0] = bits;
      if (hist) atomicAdd(&hist[topk_key(bits) >> 8], 1U);
    }
    __syncwarp();
    return;
  }
  float pa, pb;  // this lane's residue-class partial (P_t4 / A_t4) of key g / g + 8
  if (tree) {
    float a[4], b[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float sa = 0.0F, sb = 0.0F;
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        sa = f_add(sa, xa[i + 4 * jj]);
        sb = f_add(sb, xb[i + 4 * jj]);
      }
      a[i] = sa;
      b[i] = sb;
    }
    pa = f_add(f_add(f_add(a[0], a[1]), a[2]), a[3]);
    pb = f_add(f_add(f_add(b[0], b[1]), b[2]), b[3]);
  } else {
    float sa = 0.0F, sb = 0.0F;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      sa = f_add(sa, xa[j]);
      sb = f_add(sb, xb[j]);
    }
    pa = sa;
    pb = sb;
  }
  // Lane t4 = 0 gathers the four partials of key g, lane t4 = 1 those of g + 8.
  const float r1 = __shfl_xor_sync(kFull, t4 == 0 ? pb : pa, 1);
  const float r2 = __shfl_xor_sync(kFull, t4 == 2 ? pa : pb, 2);
  const float r3 = __shfl_xor_sync(kFull, t4 == 3 ? pa : pb, 3);
  if (t4 < 2) {
    const float p0 = t4 == 0 ? pa : r1, p1 = t4 == 0 ? r1 : pb;
    const float p2 = t4 == 0 ? r2 : r3, p3 = t4 == 0 ? r3 : r2;
    const float total = tree ? f_add(f_add(p0, p2), f_add(p1, p3)) : f_add(f_add(f_add(p0, p1), p2), p3);
    const int t = kbase + g + 8 * t4;
    if (t < count) {
      const unsigned short bits = torch_bf16(total);
      out[t] = bits;
      if (hist) atomicAdd(&hist[topk_key(bits) >> 8], 1U);
    }
  }
}

// CTA (x, y) = queries 4x .. 4x + 3 (one per warp) x key tiles
// [y * split_tiles, (y + 1) * split_tiles). Fused: each warp then builds its
// query's list from its scores (re-read through L2; with several splits the
// CTA of the group that finishes last does it).
template <bool kFused>
__global__ void __launch_bounds__(kThreads, 2) score_kernel(const ScoreParams prm) {
  __shared__ __align__(128) ScoreSmem sm;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  const int first = static_cast<int>(blockIdx.x) * kWarps;
  const int s = first + warp;
  const bool live = s < prm.queries;
  const int last = min(first + kWarps, prm.queries) - 1;
  const int c_max = visible_rows(prm.position + last, prm.rows);
  const int count = live ? visible_rows(prm.position + s, prm.rows) : 0;
  const int tiles = (c_max + kTile - 1) / kTile;
  const int tile_begin = static_cast<int>(blockIdx.y) * prm.split_tiles;
  const int tile_end = min(tile_begin + prm.split_tiles, tiles);
  const int range_lo = tile_begin * kTile;
  const int range_hi = static_cast<int>(blockIdx.y) + 1 == static_cast<int>(gridDim.y)
                           ? prm.mask_to
                           : min(prm.mask_to, range_lo + prm.split_tiles * kTile);
  const int q_index = live ? s : last;
  unsigned short* out = prm.scores + static_cast<std::size_t>(q_index) * prm.score_stride;
  unsigned* hist = kFused ? sm.hist[warp] : nullptr;
  if (kFused)
    for (int i = lane; i < 256; i += 32) sm.hist[warp][i] = 0;
  if (live)
    for (int t = max(count, range_lo) + lane; t < range_hi; t += 32) out[t] = kNegativeInfinity;

  // The query as B fragments: n-tile nt, column n = g holds head
  // 8 nt + 4 (g & 1) + (g >> 1); b0/b1 = k pairs 2 t4 / 8 + 2 t4 of block ks.
  unsigned bq[8][8][2];
  float wv[16];  // scaled weight of head 4j + t4
  {
    const auto* q32 = reinterpret_cast<const unsigned*>(prm.q) +
                      static_cast<std::size_t>(q_index) * (kHeads * kDim / 2);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int head = 8 * nt + 4 * (g & 1) + (g >> 1);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        bq[nt][ks][0] = __ldg(q32 + head * 64 + 8 * ks + t4);
        bq[nt][ks][1] = __ldg(q32 + head * 64 + 8 * ks + 4 + t4);
      }
    }
    const __nv_bfloat16* w = prm.weights + static_cast<std::size_t>(q_index) * kHeads;
#pragma unroll
    for (int j = 0; j < 16; ++j) wv[j] = scaled_weight(w, 4 * j + t4);
  }
  const bool tree = (count & 3) == 0 && count >= 128;

  const auto* key_bytes = reinterpret_cast<const unsigned char*>(prm.keys);
  const unsigned stage0 = smem_addr(sm.u.keys[0]);
  if (tile_begin < tile_end) issue_tile(stage0, key_bytes, tile_begin * kTile, c_max, tid);
  int stage = 0;
  for (int tile = tile_begin; tile < tile_end; ++tile) {
    if (tile + 1 < tile_end)
      issue_tile(stage0 + static_cast<unsigned>((stage ^ 1) * kStageBytes), key_bytes, (tile + 1) * kTile,
                 c_max, tid);
    else cp_commit();
    cp_wait<1>();
    __syncthreads();
    const unsigned base = stage0 + static_cast<unsigned>(stage * kStageBytes);
#pragma unroll 1
    for (int mt = 0; mt < kTile / 16; ++mt) {
      const int kbase = tile * kTile + 16 * mt;
      if (kbase >= count) break;
      float acc[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0F;
      unsigned a[4];
      key_fragment(a, base, mt, 0, lane);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        unsigned next[4];
        if (ks < 7) key_fragment(next, base, mt, ks + 1, lane);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) mma_bf16(acc[nt], a, bq[nt][ks][0], bq[nt][ks][1]);
        if (ks < 7)
#pragma unroll
          for (int i = 0; i < 4; ++i) a[i] = next[i];
      }
      score_epilogue(acc, wv, tree, count, kbase, lane, out, hist, sm.products[warp]);
    }
    __syncthreads();
    stage ^= 1;
  }
  cp_wait<0>();

  if constexpr (kFused) {
    if (gridDim.y > 1) {
      // Several CTAs score this group: merge the histograms; the CTA that
      // arrives last (it sees every score row complete) builds the lists.
      if (live)
        for (int i = lane; i < 256; i += 32)
          if (sm.hist[warp][i]) atomicAdd(&prm.histograms[static_cast<std::size_t>(s) * 256 + i], sm.hist[warp][i]);
      __threadfence();
      __syncthreads();
      if (tid == 0) sm.last = atomicAdd(&prm.arrivals[blockIdx.x], 1U) == gridDim.y - 1;
      __syncthreads();
      if (!sm.last) return;
      __threadfence();
      if (live)
        for (int i = lane; i < 256; i += 32) {
          unsigned* h = &prm.histograms[static_cast<std::size_t>(s) * 256 + i];
          sm.hist[warp][i] = __ldcg(h);
          *h = 0;  // clean for the next call
        }
      if (tid == 0) prm.arrivals[blockIdx.x] = 0;
    }
    __syncthreads();  // the key stages become list scratch
    if (live) {
      __threadfence();
      __syncwarp();
      warp_list(out, count, prm.position + s, sm.hist[warp], sm.u.list[warp],
                prm.lists + static_cast<std::size_t>(s) * prm.list_stride, prm.pad_to,
                prm.lengths ? prm.lengths + s : nullptr, prm.entry_offset, lane);
    }
  }
}

// ------------------------------------------------------------ list kernel
struct ListParams {
  const unsigned short* scores;
  int* lists;
  int* lengths;
  int score_stride, queries, rows, position, list_stride, pad_to, entry_offset;
};
struct ListSmem {
  unsigned hist[kWarps][256];
  WarpList list[kWarps];
};

__global__ void __launch_bounds__(kThreads) list_kernel(const ListParams prm) {
  __shared__ __align__(16) ListSmem sm;
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int s = static_cast<int>(blockIdx.x) * kWarps + warp;
  if (s >= prm.queries) return;
  const int position = prm.position + s;
  const int count = visible_rows(position, prm.rows);
  const unsigned short* row = prm.scores + static_cast<std::size_t>(s) * prm.score_stride;
  if (count > kTopK) {
    for (int i = lane; i < 256; i += 32) sm.hist[warp][i] = 0;
    __syncwarp();
    high_histogram(row, count, sm.hist[warp], lane);
    __syncwarp();
  }
  warp_list(row, count, position, sm.hist[warp], sm.list[warp],
            prm.lists + static_cast<std::size_t>(s) * prm.list_stride, prm.pad_to,
            prm.lengths ? prm.lengths + s : nullptr, prm.entry_offset, lane);
}

// Grid of the scorer: groups of 4 queries x key splits (about 8 waves of the
// 48 SMs x 2 CTAs, at least 16 tiles per split; one split without `splittable`).
dim3 score_grid(int queries, int rows, int position, bool splittable, int* split_tiles) {
  const int groups = (queries + kWarps - 1) / kWarps;
  const int c_last = std::min((position + queries) / 4, rows);  // c of the last query
  const int tiles = (c_last + kTile - 1) / kTile;
  int splits = 1;
  if (splittable) {
    const int want = (768 + groups - 1) / groups;
    splits = std::max(1, std::min(want, tiles / 16));
  }
  const int per_split = splits > 1 ? (tiles + splits - 1) / splits : std::max(tiles, 1);
  if (splits > 1) splits = (tiles + per_split - 1) / per_split;
  *split_tiles = per_split;
  return dim3(static_cast<unsigned>(groups), static_cast<unsigned>(std::max(splits, 1)));
}

}  // namespace

extern "C" cudaError_t mirage_v4_prefill_indexer_scorer(void* opaque, const void* q, void* weights,
                                                        const void* cache, void* scores,
                                                        int score_stride, int columns,
                                                        int position_base, int rows,
                                                        cudaStream_t stream) {
  if (rows <= 0 || columns <= 0 || position_base < 0 || !q || !weights || !cache || !scores)
    return cudaErrorInvalidValue;
  // One query: M2's decode kernel (the same values by contract R-idx).
  if (rows == 1)
    return mirage_v4_indexer_prefill_scorer(opaque, q, weights, cache, scores, score_stride, columns,
                                            position_base, rows, stream);
  if (score_stride < columns) return cudaErrorInvalidValue;
  ScoreParams prm{};
  prm.q = static_cast<const __nv_bfloat16*>(q);
  prm.weights = static_cast<const __nv_bfloat16*>(weights);
  prm.keys = static_cast<const __nv_bfloat16*>(cache);
  prm.scores = static_cast<unsigned short*>(scores);
  prm.queries = rows;
  prm.rows = columns;
  prm.position = position_base;
  prm.score_stride = score_stride;
  prm.mask_to = columns;
  const dim3 grid = score_grid(rows, columns, position_base, true, &prm.split_tiles);
  score_kernel<false><<<grid, kThreads, 0, stream>>>(prm);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_v4_prefill_indexer_list_ex(const void* scores, int score_stride,
                                                         int queries, int rows, int position,
                                                         void* list, int list_stride, void* length,
                                                         int pad_to, int entry_offset,
                                                         cudaStream_t stream) {
  const int longest = 128 + (rows < kTopK ? rows : kTopK);
  if (queries <= 0 || rows < 0 || position < 0 || pad_to < 0 || !scores || !list ||
      list_stride < pad_to || list_stride < longest || (queries > 1 && score_stride < rows))
    return cudaErrorInvalidValue;
  ListParams prm{};
  prm.scores = static_cast<const unsigned short*>(scores);
  prm.lists = static_cast<int*>(list);
  prm.lengths = static_cast<int*>(length);
  prm.score_stride = score_stride;
  prm.queries = queries;
  prm.rows = rows;
  prm.position = position;
  prm.list_stride = list_stride;
  prm.pad_to = pad_to;
  prm.entry_offset = entry_offset;
  list_kernel<<<(queries + kWarps - 1) / kWarps, kThreads, 0, stream>>>(prm);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_v4_prefill_indexer_lists(const void* scores, int score_stride, int columns,
                                                       int position_base, int rows, void* lists,
                                                       int width, int row0, int legacy,
                                                       cudaStream_t stream) {
  if (!scores || !lists || rows <= 0 || columns <= 0 || position_base < 0 || width < 640 ||
      score_stride < columns || row0 < 128)
    return cudaErrorInvalidValue;
  if (legacy)
    return mirage_deepseek_v4_prefill_index_lists(scores, score_stride, columns, position_base, rows,
                                                  lists, width, row0, legacy, stream);
  return mirage_v4_prefill_indexer_list_ex(scores, score_stride, rows, columns, position_base, lists,
                                           width, nullptr, 0, row0, stream);
}

extern "C" unsigned long long mirage_v4_prefill_indexer_fused_scratch_bytes(int rows) {
  if (rows <= 0) return 0;
  const unsigned long long groups = (static_cast<unsigned long long>(rows) + kWarps - 1) / kWarps;
  return static_cast<unsigned long long>(rows) * 256 * 4 + groups * 4;
}

extern "C" cudaError_t mirage_v4_prefill_indexer_fused(const void* q, const void* weights,
                                                       const void* cache, int columns,
                                                       int position_base, int rows, void* scores,
                                                       int score_stride, void* lists, int width,
                                                       int row0, void* scratch, cudaStream_t stream) {
  if (rows <= 0 || columns <= 0 || position_base < 0 || !q || !weights || !cache || !scores ||
      !lists || width < 640 || score_stride < columns || row0 < 128)
    return cudaErrorInvalidValue;
  ScoreParams prm{};
  prm.q = static_cast<const __nv_bfloat16*>(q);
  prm.weights = static_cast<const __nv_bfloat16*>(weights);
  prm.keys = static_cast<const __nv_bfloat16*>(cache);
  prm.scores = static_cast<unsigned short*>(scores);
  prm.lists = static_cast<int*>(lists);
  prm.lengths = nullptr;
  prm.queries = rows;
  prm.rows = columns;
  prm.position = position_base;
  prm.score_stride = score_stride;
  prm.mask_to = columns;
  prm.list_stride = width;
  prm.pad_to = 0;
  prm.entry_offset = row0;
  const dim3 grid = score_grid(rows, columns, position_base, scratch != nullptr, &prm.split_tiles);
  if (grid.y > 1) {
    prm.histograms = static_cast<unsigned*>(scratch);
    prm.arrivals = prm.histograms + static_cast<std::size_t>(rows) * 256;
    const cudaError_t status =
        cudaMemsetAsync(scratch, 0, mirage_v4_prefill_indexer_fused_scratch_bytes(rows), stream);
    if (status != cudaSuccess) return status;
  }
  score_kernel<true><<<grid, kThreads, 0, stream>>>(prm);
  return cudaGetLastError();
}
