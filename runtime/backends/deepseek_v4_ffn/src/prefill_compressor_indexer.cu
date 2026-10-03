// M-row (prefill) Compressor-state and Indexer kernels of the V4 attention side
// (prefill contract R: every row equals the serving decode path of that token).
//
// Compressor state: after a chunk, the ratio-4 / ratio-128 kv/score state holds
// exactly the bytes the decode store/commit kernels leave (compressor_state).
// The pooled rows themselves are prefill_decode_rows.cu (decode-twin order).
// Indexer: query RoPE + Hadamard + FP4 fake quant, the weights scale, scores
// (BF16 MMA logits, relu * weight, head sum in the long-context decode's torch
// order for each query's own visible count) and torch.topk's selection/order.
#include "prefill_common.cuh"

namespace {

using namespace mirage_v4_prefill;

// ------------------------------------------------------ compressor rows
// Chunk positions p0 .. p0 + rows - 1 with their fp32 projections kv / score
// (row stride `stride` = coff * d; score without ape). Rows of groups already
// open at p0 come from the decode state (scores there include ape): ratio 4
// (overlap) slots [0, 4) = group p0/4 - 1, slots [4, 4 + p0 % 4) = rows of group
// p0/4 before p0; ratio 128 slots [0, p0 % 128). Positions < 0 are the official
// overlap padding (kv 0, score -inf).
template <int RATIO>
struct CompressorRows {
  const float* kv;
  const float* score;
  const float* ape;
  const float* state_kv;
  const float* state_score;
  int stride, p0;
  __device__ __forceinline__ void fetch(int q, int column, float& v, float& s) const {
    constexpr bool overlap = RATIO == 4;
    if (q < 0) {
      v = 0.0F;
      s = neg_inf();
      return;
    }
    if (q >= p0) {
      const std::size_t o = static_cast<std::size_t>(q - p0) * stride + column;
      v = kv[o];
      s = add_rn(score[o], ape[(q % RATIO) * stride + column]);
      return;
    }
    const int g0 = p0 / RATIO;
    const int slot = overlap && q < g0 * RATIO ? q - (g0 - 1) * RATIO
                                              : (overlap ? RATIO : 0) + q - g0 * RATIO;
    v = state_kv[static_cast<std::size_t>(slot) * stride + column];
    s = state_score[static_cast<std::size_t>(slot) * stride + column];
  }
};

// Decode state after the chunk (positions p0 .. end - 1), byte for byte as the
// serving store/commit kernels leave it (graph_glue.cu ratio4_store /
// ratio128_store / ratio4_commit): open slot j holds the last position q < end
// with q % RATIO == j; ratio 4's overlap slots [0, 4) hold the group of the
// last commit (q % 4 == 3); a slot the chunk never writes keeps its bytes,
// except that a chunk starting at position 0 first sets every score slot to
// -inf (the store at position 0). Written into `next` (a copy of the old state).
template <int RATIO>
__global__ void compressor_state(CompressorRows<RATIO> rows, int end, int columns,
                                 float* __restrict__ next_kv, float* __restrict__ next_score) {
  constexpr bool overlap = RATIO == 4;
  const int column = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (column >= columns) return;
  const int p0 = rows.p0;
  const int slot = static_cast<int>(blockIdx.y);
  int q = -1;
  if (overlap && slot < 4) {
    const int commit = end - 1 >= 3 ? 3 + 4 * ((end - 4) / 4) : -1;
    if (commit >= p0) q = commit - 3 + slot;
    else if (p0 != 0) return;
  } else {
    const int j = slot - (overlap ? 4 : 0);
    const int last = end - 1 >= j ? j + RATIO * ((end - 1 - j) / RATIO) : -1;
    if (last >= p0) q = last;
    else if (p0 != 0) return;
  }
  if (q < 0) {
    next_score[static_cast<std::size_t>(slot) * columns + column] = neg_inf();
    return;
  }
  float v, s;
  rows.fetch(q, column, v, s);
  next_kv[static_cast<std::size_t>(slot) * columns + column] = v;
  next_score[static_cast<std::size_t>(slot) * columns + column] = s;
}

// ------------------------------------------------------ Indexer query
// Per (row, head): RoPE of dims 64..127 at position base + row, Hadamard 128,
// FP4 fake quant (block 32). One warp per head, in place.
__global__ void __launch_bounds__(256) index_query_rows(__nv_bfloat16* __restrict__ q,
                                                        const float* __restrict__ rope_table,
                                                        int position_base, long long heads_total) {
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const long long head = static_cast<long long>(blockIdx.x) * 8 + warp;
  if (head >= heads_total) return;
  const int row = static_cast<int>(head / 64);
  auto* values = q + head * 128;
  uint2 raw = reinterpret_cast<const uint2*>(values)[lane];
  float v[4]{bf(static_cast<unsigned short>(raw.x & 0xffff)), bf(static_cast<unsigned short>(raw.x >> 16)),
             bf(static_cast<unsigned short>(raw.y & 0xffff)), bf(static_cast<unsigned short>(raw.y >> 16))};
  if (lane >= 16) {
    // columns 4 lane .. +3 = pairs 2 (lane - 16), 2 (lane - 16) + 1 of the tail.
    const int position = position_base + row;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int pair = 2 * (lane - 16) + h;
      const float cosine = rope_table[(static_cast<std::size_t>(position) * 32 + pair) * 2];
      const float sine = rope_table[(static_cast<std::size_t>(position) * 32 + pair) * 2 + 1];
      const float real = v[2 * h], imag = v[2 * h + 1];
      v[2 * h] = round_bf16(fmaf(real, cosine, __fmul_rn(-imag, sine)));
      v[2 * h + 1] = round_bf16(fmaf(imag, cosine, __fmul_rn(real, sine)));
    }
  }
#pragma unroll
  for (int stride = 1; stride < 4; stride <<= 1)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (!(i & stride)) {
        const float a = v[i], b = v[i + stride];
        v[i] = a + b;
        v[i + stride] = a - b;
      }
#pragma unroll
  for (int stride = 4; stride < 128; stride <<= 1) {
    const int mask = stride >> 2;
    const bool upper = (lane & mask) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = __shfl_xor_sync(0xffffffffU, v[i], mask);
      v[i] = upper ? other - v[i] : v[i] + other;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = round_bf16(mul_rn(v[i], 0x1.6a09e6p-4F));
  float amax = 0.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
  for (int d = 4; d != 0; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, d));
  amax = fmaxf(amax, 6.0F * 0x1p-126F);
  const unsigned bits = __float_as_uint(mul_rn(amax, 0x1.555556p-3F));
  const int exponent = static_cast<int>((bits >> 23) & 255U) - 127 + ((bits & 0x7fffffU) != 0U ? 1 : 0);
  const float scale = __int_as_float((exponent + 127) << 23);
  float y[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float qv = fminf(fmaxf(__fdiv_rn(v[i], scale), -6.0F), 6.0F);
    const __nv_fp4_storage_t f = __nv_cvt_float_to_fp4(qv, __NV_E2M1, cudaRoundNearest);
    const __half_raw h = __nv_cvt_fp4_to_halfraw(f, __NV_E2M1);
    y[i] = mul_rn(__half2float(__half(h)), scale);
  }
  reinterpret_cast<uint2*>(values)[lane] = make_uint2(pack_bf16(y[0], y[1]), pack_bf16(y[2], y[3]));
}

// weights = bf16(bf16(weights_proj(x)) * fl(128^-0.5 * 64^-0.5)).
__global__ void scale_index_weights(__nv_bfloat16* __restrict__ weights, long long count) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) weights[i] = __float2bfloat16_rn(mul_rn(bf(weights[i]), 0x1.6a09e6p-7F));
}

// ------------------------------------------------------ Indexer scores
// For query row q (position base + q) and Indexer cache rows t < columns:
//   logit = bf16(m16n8k16 BF16 MMA chain over k = 0..127 from +0) (the tensor-core
//     cuBLAS GEMM behind the official einsum),
//   product = bf16(relu(logit) * w[h]) (relu keeps NaN like torch clamp_min),
//   score = bf16(head sum), masked to -inf for t >= (p + 1) / 4.
// Head-sum order `mode`: 0 = the legacy p16/p256 decode kernel (graph_glue.cu
// ratio4_scored_indices: heads 0..63 in order from +0); 1 = torch at M = 1 (the
// long-context decode of each query: T = its visible rows, so the order is
// chosen per row); 2 = torch for T = official_rows. torch 2.11 reduces [.., 64,
// T] over dim 2 (setReduceConfig):
//   T == 1: one lane per head, lanes t + 32 then shfl_down 16, 8, 4, 2, 1;
//   T % 4 == 0 and T >= 128 (output vec 4, block_height 4): thread row y sums
//     heads y + 4i + 16k into a_{y,i}, part_y = ((a0 + a1) + a2) + a3, total =
//     (part_0 + part_2) + (part_1 + part_3);
//   otherwise one thread: a_i = heads i + 4k, ((a0 + a1) + a2) + a3.
// CTA: 256 threads, one 64-column tile x 8 query rows.
constexpr int kScoreQueries = 8;
// torch relu (clamp_min(x, 0) keeps NaN); the legacy decode kernel used fmaxf.
__device__ __forceinline__ float relu_nan(float x, int mode) {
  return mode != 0 && x != x ? x : fmaxf(x, 0.0F);
}
__global__ void __launch_bounds__(256) index_scores(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ weights,
    const __nv_bfloat16* __restrict__ cache, __nv_bfloat16* __restrict__ scores,
    int score_stride, int columns, int position_base, int rows, int mode,
    long long official_rows) {
  __shared__ __align__(128) uint4 k_tile[64 * 16];
  __shared__ __align__(128) uint4 q_tile[64 * 16];
  __shared__ unsigned short products[64][64 + 2];
  __shared__ float partials[4][64];
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int col0 = static_cast<int>(blockIdx.x) * 64;
  const unsigned k_base = smem_u32(k_tile);
  const unsigned q_base = smem_u32(q_tile);
  for (int i = tid; i < 64 * 16; i += 256) {
    const int r = i >> 4, c = i & 15;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (col0 + r < columns)
      v = reinterpret_cast<const uint4*>(cache + static_cast<std::size_t>(col0 + r) * 128)[c];
    k_tile[r * 16 + (c ^ (r & 7))] = v;
  }
  const int m_tile = warp & 3, n_group = warp >> 2;
  const int g = lane >> 2, t4 = lane & 3;
  for (int local = 0; local < kScoreQueries; ++local) {
    const int row = static_cast<int>(blockIdx.y) * kScoreQueries + local;
    if (row >= rows) break;
    __syncthreads();
    for (int i = tid; i < 64 * 16; i += 256) {
      const int r = i >> 4, c = i & 15;
      q_tile[r * 16 + (c ^ (r & 7))] =
          reinterpret_cast<const uint4*>(q + (static_cast<std::size_t>(row) * 64 + r) * 128)[c];
    }
    __syncthreads();
    float d[4][4] = {};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      unsigned a[4];
      {
        const int r = m_tile * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int c = 2 * ks + (lane >> 4);
        ldsm_x4_b16(a, q_base + (r * 16 + (c ^ (r & 7))) * 16);
      }
#pragma unroll
      for (int j = 0; j < 4; j += 2) {
        const int r = n_group * 32 + j * 8 + (lane & 7) + (lane >> 4) * 8;
        const int c = 2 * ks + ((lane >> 3) & 1);
        unsigned b[4];
        ldsm_x4_b16(b, k_base + (r * 16 + (c ^ (r & 7))) * 16);
        mma_bf16(d[j], a, b[0], b[1]);
        mma_bf16(d[j + 1], a, b[2], b[3]);
      }
    }
    const int h_lo = m_tile * 16 + g, h_hi = h_lo + 8;
    const float w_lo = bf(weights[static_cast<std::size_t>(row) * 64 + h_lo]);
    const float w_hi = bf(weights[static_cast<std::size_t>(row) * 64 + h_hi]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = n_group * 32 + j * 8 + 2 * t4;
      products[h_lo][c] = bf16_bits(mul_rn(relu_nan(round_bf16(d[j][0]), mode), w_lo));
      products[h_lo][c + 1] = bf16_bits(mul_rn(relu_nan(round_bf16(d[j][1]), mode), w_lo));
      products[h_hi][c] = bf16_bits(mul_rn(relu_nan(round_bf16(d[j][2]), mode), w_hi));
      products[h_hi][c + 1] = bf16_bits(mul_rn(relu_nan(round_bf16(d[j][3]), mode), w_hi));
    }
    __syncthreads();
    const int visible = (position_base + row + 1) / 4;
    const long long reference_rows = mode == 1 ? visible : official_rows;
    const bool split = mode != 0 && reference_rows % 4 == 0 && reference_rows >= 128;
    float total = 0.0F;
    int c = tid;
    if (mode == 0) {
      if (tid < 64) {
        for (int h = 0; h < 64; ++h) total = add_rn(total, bf(products[h][c]));
      }
    } else if (reference_rows == 1) {
      // Lane tree; only column 0 is visible (and a single candidate is its own
      // top-1), kept for completeness.
      c = tid & 63;
      if (tid < 64) partials[0][c] = add_rn(0.0F, bf(products[tid][0]));
      __syncthreads();
      if (tid < 32) {
        float v = add_rn(partials[0][tid], partials[0][tid + 32]);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) v = add_rn(v, __shfl_down_sync(0xffffffffU, v, offset));
        if (tid == 0) partials[1][0] = v;
      }
      __syncthreads();
      total = c == 0 ? partials[1][0] : 0.0F;
    } else if (split) {
      c = tid & 63;
      const int y = tid >> 6;
      float a[4]{};
#pragma unroll
      for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = add_rn(a[i], bf(products[y + 4 * i + 16 * k][c]));
      partials[y][c] = add_rn(add_rn(add_rn(a[0], a[1]), a[2]), a[3]);
      __syncthreads();
      if (tid < 64)
        total = add_rn(add_rn(partials[0][c], partials[2][c]), add_rn(partials[1][c], partials[3][c]));
    } else if (tid < 64) {
      float a[4]{};
      for (int k = 0; k < 16; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = add_rn(a[i], bf(products[i + 4 * k][c]));
      total = add_rn(add_rn(add_rn(a[0], a[1]), a[2]), a[3]);
    }
    if (tid < 64) {
      const int column = col0 + c;
      if (column < columns)
        scores[static_cast<std::size_t>(row) * score_stride + column] =
            column < visible ? __float2bfloat16_rn(total) : __ushort_as_bfloat16(0xff80);
    }
  }
}

// ------------------------------------------------------ Indexer top-k
// Official: topk(k' = min(512, T)) of the BF16 scores, sorted (torch 2.11, never
// the full-sort path). Gather order: keys > kth in index order, then the
// lowest-index keys == kth (kth = the minimum when k' = T). Sort of the k'
// gathered (value, index) pairs by sortKeyValueInplace(descending, unstable):
//   k' <= 32: SmallBitonicSort (16 threads x 2 items, GTOp<bf16, handleNaN>,
//     unstable network; emulated step by step on one thread);
//   k' > 32: WarpMergeSort / BlockRadixSort, both stable, and the scores are
//     never -0 and every NaN sorts first -> (key desc, index asc).
// Keys: torch's TopKTypeConfig<BFloat16> (NaN largest).
__device__ __forceinline__ unsigned topk_key(unsigned short bits) {
  if ((bits & 0x7fffU) > 0x7f80U) return 0xffffU;
  return (bits & 0x8000U) ? (~bits & 0xffffU) : (bits | 0x8000U);
}
// at::native GTOp<BFloat16, true>: NaN above every number, else float compare.
__device__ __forceinline__ bool torch_gt(unsigned short a, unsigned short b) {
  const float x = bf(a), y = bf(b);
  return (x != x && y == y) || x > y;
}
// SortUtils.cuh bitonicSort<32> for one slice, dir/valid rules verbatim.
__device__ void torch_small_bitonic(unsigned short (&k)[32], int (&v)[32], bool (&valid)[32]) {
  auto step = [&](unsigned a, unsigned b, bool dir) {
    const bool swap = (torch_gt(k[a], k[b]) && valid[a]) || !valid[b];
    if (swap == dir) {
      const unsigned short tk = k[a];
      k[a] = k[b];
      k[b] = tk;
      const int tv = v[a];
      v[a] = v[b];
      v[b] = tv;
      const bool tb = valid[a];
      valid[a] = valid[b];
      valid[b] = tb;
    }
  };
  for (unsigned size = 2; size < 32; size *= 2)
    for (unsigned stride = size / 2; stride > 0; stride /= 2)
      for (unsigned t = 0; t < 16; ++t) step(2 * t - (t & (stride - 1)), 2 * t - (t & (stride - 1)) + stride,
                                            (t & (size / 2)) != 0);
  for (unsigned stride = 16; stride > 0; stride /= 2)
    for (unsigned t = 0; t < 16; ++t) step(2 * t - (t & (stride - 1)), 2 * t - (t & (stride - 1)) + stride, false);
}
constexpr int kTopkMax = 512;
constexpr int kTopkThreads = 512;
__global__ void __launch_bounds__(kTopkThreads) index_topk(
    const __nv_bfloat16* __restrict__ scores, int score_stride, int columns, int k,
    int position_base, int rows, int* __restrict__ lists, int list_stride, int list_offset,
    int row0) {
  __shared__ unsigned long long keys[kTopkMax];
  __shared__ unsigned histogram[256];
  __shared__ int warp_counts[kTopkThreads / 32];
  __shared__ int selected;
  __shared__ unsigned threshold_shared;
  __shared__ int remaining_shared;
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const auto* score = reinterpret_cast<const unsigned short*>(scores) +
                      static_cast<std::size_t>(row) * score_stride;
  int* list = lists + static_cast<std::size_t>(row) * list_stride + list_offset;
  const int visible_raw = (position_base + row + 1) / 4;
  const int visible = visible_raw < columns ? visible_raw : columns;
  const int need = k < visible ? k : visible;
  if (need <= 0) {
    for (int i = tid; i < k; i += kTopkThreads) list[i] = -1;
    return;
  }
  // kth largest key (radix select over two 8-bit digits; the minimum if need == visible).
  if (tid == 0) threshold_shared = 0xffffffffU;
  __syncthreads();
  if (visible > k) {
    unsigned prefix = 0;
    int remaining = k;
    for (int pass = 0; pass < 2; ++pass) {
      const int shift = pass == 0 ? 8 : 0;
      for (int i = tid; i < 256; i += kTopkThreads) histogram[i] = 0;
      __syncthreads();
      // Warp-aggregated counts (BF16 scores crowd a few high-byte bins, where
      // per-element shared atomics serialize); the counts are order-free.
      for (int base = 0; base < visible; base += kTopkThreads) {
        const int c = base + tid;
        unsigned bin = 256U;
        if (c < visible) {
          const unsigned key = topk_key(score[c]);
          if (pass == 0 || (key >> 8) == (prefix >> 8)) bin = (key >> shift) & 255U;
        }
        const unsigned peers = __match_any_sync(0xffffffffU, bin);
        if (bin < 256U && lane == __ffs(peers) - 1) atomicAdd(&histogram[bin], static_cast<unsigned>(__popc(peers)));
      }
      __syncthreads();
      if (tid == 0) {
        int digit = 255;
        for (; digit > 0; --digit) {
          if (static_cast<int>(histogram[digit]) >= remaining) break;
          remaining -= static_cast<int>(histogram[digit]);
        }
        threshold_shared = prefix | (static_cast<unsigned>(digit) << shift);
        remaining_shared = remaining;
      }
      __syncthreads();
      prefix = threshold_shared;
      remaining = remaining_shared;
      __syncthreads();
    }
  } else {
    unsigned low = 0xffffffffU;
    for (int c = tid; c < visible; c += kTopkThreads) low = min(low, topk_key(score[c]));
    atomicMin(&threshold_shared, low);
  }
  if (tid == 0) selected = 0;
  __syncthreads();
  const unsigned threshold = threshold_shared;
  // Ordered compaction: class 0 = keys > kth, class 1 = the first keys == kth.
  for (int cls = 0; cls < 2; ++cls) {
    for (int base = 0; base < visible; base += kTopkThreads) {
      if (selected >= need) break;  // uniform: read after a barrier
      const int c = base + tid;
      unsigned key = 0;
      bool hit = false;
      if (c < visible) {
        key = topk_key(score[c]);
        hit = cls == 0 ? key > threshold : key == threshold;
      }
      const unsigned ballot = __ballot_sync(0xffffffffU, hit);
      if (lane == 0) warp_counts[warp] = __popc(ballot);
      __syncthreads();
      int before = selected;
      int total = 0;
      for (int w = 0; w < kTopkThreads / 32; ++w) {
        if (w < warp) before += warp_counts[w];
        total += warp_counts[w];
      }
      before += __popc(ballot & ((1U << lane) - 1U));
      if (hit && before < need)
        keys[before] = (static_cast<unsigned long long>(score[c]) << 32) | static_cast<unsigned>(c);
      __syncthreads();
      if (tid == 0) selected = selected + total < need ? selected + total : need;
      __syncthreads();
    }
  }
  if (need <= 32) {
    // keys[i] = (bf16 bits << 32) | index, in gather order.
    if (tid == 0) {
      unsigned short kk[32];
      int vv[32];
      bool valid[32];
      for (int i = 0; i < 32; ++i) {
        valid[i] = i < need;
        kk[i] = valid[i] ? static_cast<unsigned short>(keys[i] >> 32) : 0;
        vv[i] = valid[i] ? static_cast<int>(keys[i] & 0xffffffffULL) : 0;
      }
      if (need > 1) torch_small_bitonic(kk, vv, valid);
      for (int i = 0; i < need; ++i) list[i] = row0 + vv[i];
    }
    for (int i = need + tid; i < k; i += kTopkThreads) list[i] = -1;
    return;
  }
  // Stable order (key desc, index asc) as one strict total order: bitonic sort
  // of (radix key << 32 | ~index).
  int size = 1;
  while (size < need) size <<= 1;
  {
    // size <= kTopkMax == kTopkThreads: one slot per thread.
    unsigned long long v = 0;
    if (tid < need) {
      const unsigned bits = static_cast<unsigned>(keys[tid] >> 32);
      v = (static_cast<unsigned long long>(topk_key(static_cast<unsigned short>(bits))) << 32) |
          (0xffffffffULL - (keys[tid] & 0xffffffffULL));
    }
    __syncthreads();
    if (tid < size) keys[tid] = v;
    __syncthreads();
  }
  for (int width = 2; width <= size; width <<= 1) {
    for (int stride = width >> 1; stride > 0; stride >>= 1) {
      for (int i = tid; i < size; i += kTopkThreads) {
        const int j = i ^ stride;
        if (j > i) {
          const unsigned long long a = keys[i], b = keys[j];
          const bool descending = (i & width) == 0;
          if ((a < b) == descending) {
            keys[i] = b;
            keys[j] = a;
          }
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < k; i += kTopkThreads)
    list[i] = i < need ? row0 + static_cast<int>(0xffffffffULL - (keys[i] & 0xffffffffULL)) : -1;
}

// ------------------------------------------ Indexer, legacy p16/p256 decode
// The eager scored-indices epilogue (layer-shell glue
// deepseek_v4_ratio4_scored_indices, graph twin ratio4_scored_indices) on the
// per-query cuBLAS logits [64][c] (c = (p + 1) / 4, ldc c): product =
// bf16(fmaxf(logit, 0) * w_h) with w already bf16(w * 2^-6.5), heads 0..63
// summed in order from +0, bf16; columns >= c are -inf.
__global__ void __launch_bounds__(128) index_legacy_scores(
    const __nv_bfloat16* __restrict__ logits, long long logit_stride,
    const __nv_bfloat16* __restrict__ weights, __nv_bfloat16* __restrict__ scores,
    int score_stride, int columns, int position_base) {
  const int row = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  if (c >= columns) return;
  const int count = (position_base + row + 1) / 4;
  __nv_bfloat16* out = scores + static_cast<std::size_t>(row) * score_stride + c;
  if (c >= count) {
    *out = __ushort_as_bfloat16(0xff80);
    return;
  }
  const __nv_bfloat16* l = logits + static_cast<std::size_t>(row) * logit_stride;
  const __nv_bfloat16* w = weights + static_cast<std::size_t>(row) * 64;
  float sum = 0.0F;
  for (int h = 0; h < 64; ++h)
    sum = add_rn(sum, round_bf16(mul_rn(fmaxf(bf(l[static_cast<std::size_t>(h) * count + c]), 0.0F), bf(w[h]))));
  *out = __float2bfloat16_rn(sum);
}

// Legacy top rows: the first c = min((p + 1) / 4, columns) scores sorted by
// (score desc, row desc) - a strict total order without NaN, so each row's rank
// is its place - into list[0 .. c); with a NaN score the glue kernel's one-lane
// selection sort (whose NaN placement depends on the comparison sequence) is
// replayed on one thread. c <= 512 (the glue kernel's bound).
__global__ void __launch_bounds__(512) index_topk_legacy(
    const __nv_bfloat16* __restrict__ scores, int score_stride, int columns, int position_base,
    int* __restrict__ lists, int list_stride, int list_offset, int row0) {
  __shared__ float values[512];
  __shared__ int ids[512];
  __shared__ int unordered;
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int count = min(min((position_base + row + 1) / 4, columns), 512);
  int* list = lists + static_cast<std::size_t>(row) * list_stride + list_offset;
  if (tid == 0) unordered = 0;
  __syncthreads();
  if (tid < count) {
    const float v = bf(scores[static_cast<std::size_t>(row) * score_stride + tid]);
    values[tid] = v;
    ids[tid] = tid;
    if (v != v) atomicOr(&unordered, 1);
  }
  __syncthreads();
  if (!unordered) {
    if (tid < count) {
      const float v = values[tid];
      int rank = 0;
      for (int other = 0; other < count; ++other) {
        const float u = values[other];
        rank += u > v || (u == v && other > tid);
      }
      list[rank] = row0 + tid;
    }
    return;
  }
  if (tid != 0) return;
  for (int destination = 0; destination < count; ++destination) {
    int best = destination;
    for (int candidate = destination + 1; candidate < count; ++candidate)
      if (values[candidate] > values[best] ||
          (values[candidate] == values[best] && ids[candidate] > ids[best]))
        best = candidate;
    const float v = values[destination];
    values[destination] = values[best];
    values[best] = v;
    const int id = ids[destination];
    ids[destination] = ids[best];
    ids[best] = id;
    list[destination] = row0 + ids[destination];
  }
}

}  // namespace

namespace {
template <int RATIO>
CompressorRows<RATIO> make_rows(const void* kv, const void* score, int stride, const void* ape,
                                const void* state_kv, const void* state_score, int p0) {
  return {static_cast<const float*>(kv), static_cast<const float*>(score),
          static_cast<const float*>(ape), static_cast<const float*>(state_kv),
          static_cast<const float*>(state_score), stride, p0};
}
}  // namespace

// Decode state after a chunk (the tail of mirage_deepseek_v4_prefill_compressor,
// shared by the decode-twin pooling path): overlap slots [0, 4) = the last
// complete group, open-group rows after them (scores + ape); other slots keep
// their bytes. scratch >= 2 x state bytes.
extern "C" cudaError_t mirage_deepseek_v4_prefill_compressor_state(
    int ratio, int d, const void* kv, const void* score, int stride, const void* ape,
    void* state_kv, void* state_score, int position_base, int rows, void* scratch,
    cudaStream_t stream) {
  if (rows <= 0 || (ratio != 4 && ratio != 128) || stride != (ratio == 4 ? 2 : 1) * d)
    return cudaErrorInvalidValue;
  const int slots = (ratio == 4 ? 2 : 1) * ratio;
  const std::size_t state_bytes = static_cast<std::size_t>(slots) * stride * sizeof(float);
  auto* next_kv = static_cast<float*>(scratch);
  auto* next_score = next_kv + static_cast<std::size_t>(slots) * stride;
  cudaError_t status;
  if ((status = cudaMemcpyAsync(next_kv, state_kv, state_bytes, cudaMemcpyDeviceToDevice, stream)) !=
          cudaSuccess ||
      (status = cudaMemcpyAsync(next_score, state_score, state_bytes, cudaMemcpyDeviceToDevice,
                                stream)) != cudaSuccess)
    return status;
  const dim3 grid((stride + 255) / 256, static_cast<unsigned>(slots));
  if (ratio == 4)
    compressor_state<4><<<grid, 256, 0, stream>>>(
        make_rows<4>(kv, score, stride, ape, state_kv, state_score, position_base),
        position_base + rows, stride, next_kv, next_score);
  else
    compressor_state<128><<<grid, 256, 0, stream>>>(
        make_rows<128>(kv, score, stride, ape, state_kv, state_score, position_base),
        position_base + rows, stride, next_kv, next_score);
  if ((status = cudaGetLastError()) != cudaSuccess) return status;
  if ((status = cudaMemcpyAsync(state_kv, next_kv, state_bytes, cudaMemcpyDeviceToDevice, stream)) !=
      cudaSuccess)
    return status;
  return cudaMemcpyAsync(state_score, next_score, state_bytes, cudaMemcpyDeviceToDevice, stream);
}

// Indexer query rows in place: q bf16 [rows][64][128] (the WQ-B output) ->
// RoPE(64..127 at base + row) -> Hadamard -> FP4 fake quant.
extern "C" cudaError_t mirage_deepseek_v4_prefill_index_query(
    void* q, const void* rope_table, int position_base, int rows, cudaStream_t stream) {
  const long long heads = static_cast<long long>(rows) * 64;
  if (heads <= 0) return cudaErrorInvalidValue;
  index_query_rows<<<static_cast<unsigned>((heads + 7) / 8), 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(q), static_cast<const float*>(rope_table), position_base,
      heads);
  return cudaGetLastError();
}

// weights_proj output (bf16 [rows][64], in place) times fl(1/sqrt(8192)).
extern "C" cudaError_t mirage_deepseek_v4_prefill_index_weights(void* weights, int rows,
                                                                cudaStream_t stream) {
  const long long count = static_cast<long long>(rows) * 64;
  if (count <= 0) return cudaErrorInvalidValue;
  scale_index_weights<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(weights), count);
  return cudaGetLastError();
}

// Indexer scores: q bf16 [rows][64][128], weights bf16 [rows][64] (scaled),
// cache bf16 [columns][128] (Indexer rows visible to the chunk) -> scores bf16
// [rows][score_stride] (-inf past each row's causal limit). official_rows = T of
// the official call (the prompt's Indexer rows) selects torch's head-sum order.
extern "C" cudaError_t mirage_deepseek_v4_prefill_index_scores(
    const void* q, const void* weights, const void* cache, void* scores, int score_stride,
    int columns, int position_base, int rows, int mode, long long official_rows,
    cudaStream_t stream) {
  if (rows <= 0 || columns <= 0 || score_stride < columns) return cudaErrorInvalidValue;
  const dim3 grid(static_cast<unsigned>((columns + 63) / 64),
                  static_cast<unsigned>((rows + kScoreQueries - 1) / kScoreQueries));
  const auto* qq = static_cast<const __nv_bfloat16*>(q);
  const auto* w = static_cast<const __nv_bfloat16*>(weights);
  const auto* c = static_cast<const __nv_bfloat16*>(cache);
  auto* s = static_cast<__nv_bfloat16*>(scores);
  if (mode < 0 || mode > 2) return cudaErrorInvalidValue;
  index_scores<<<grid, 256, 0, stream>>>(qq, w, c, s, score_stride, columns, position_base, rows, mode,
                                         official_rows);
  return cudaGetLastError();
}

// Indexer top-k into the sparse lists: list[row][list_offset + i], i < k, =
// row0 + selected Indexer row, or -1. k = min(512, official T).
extern "C" cudaError_t mirage_deepseek_v4_prefill_index_topk(
    const void* scores, int score_stride, int columns, int k, int position_base, int rows,
    void* lists, int list_stride, int list_offset, int row0, cudaStream_t stream) {
  if (rows <= 0 || k <= 0 || k > kTopkMax) return cudaErrorInvalidValue;
  index_topk<<<rows, kTopkThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(scores), score_stride, columns, k, position_base, rows,
      static_cast<int*>(lists), list_stride, list_offset, row0);
  return cudaGetLastError();
}

// Legacy p16/p256 scores from per-query cuBLAS logits (see index_legacy_scores).
extern "C" cudaError_t mirage_deepseek_v4_prefill_index_legacy_scores(
    const void* logits, long long logit_stride, const void* weights, void* scores, int score_stride,
    int columns, int position_base, int rows, cudaStream_t stream) {
  if (rows <= 0 || columns <= 0 || score_stride < columns || logit_stride < 64LL * columns)
    return cudaErrorInvalidValue;
  index_legacy_scores<<<dim3(static_cast<unsigned>((columns + 127) / 128), static_cast<unsigned>(rows)), 128, 0,
                        stream>>>(static_cast<const __nv_bfloat16*>(logits), logit_stride,
                                  static_cast<const __nv_bfloat16*>(weights),
                                  static_cast<__nv_bfloat16*>(scores), score_stride, columns, position_base);
  return cudaGetLastError();
}

// Legacy p16/p256 top rows into the sparse lists: list[row][list_offset + i],
// i < c, = row0 + Indexer row, ordered as the decode's scored indices.
extern "C" cudaError_t mirage_deepseek_v4_prefill_index_topk_legacy(
    const void* scores, int score_stride, int columns, int position_base, int rows, void* lists,
    int list_stride, int list_offset, int row0, cudaStream_t stream) {
  if (rows <= 0 || columns <= 0 || columns > 512) return cudaErrorInvalidValue;
  index_topk_legacy<<<rows, 512, 0, stream>>>(static_cast<const __nv_bfloat16*>(scores), score_stride, columns,
                                              position_base, static_cast<int*>(lists), list_stride, list_offset,
                                              row0);
  return cudaGetLastError();
}
