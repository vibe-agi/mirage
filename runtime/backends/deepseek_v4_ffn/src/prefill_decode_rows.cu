// Decode-equivalent M-row kernels (prefill contract R, deepseek-v4-0731-prefill-
// contract.md): row i of every launch equals, bit for bit, what the M = 1 decode
// path computes for that token. Each kernel names the decode kernel whose per-row
// arithmetic it repeats; only the schedule (rows per launch) differs.
#include "prefill_common.cuh"

#include <algorithm>

namespace {

using namespace mirage_v4_prefill;

// ------------------------------------------------ HC F.linear (M = 1 cuBLAS)
// graph_glue.cu hc_dot_bf16 + hc_reduce_scale_sinkhorn (the dot_kernel<float,
// 128, 0> grid (18, 1, 24) + reduce_1Block_kernel<float, 128, 7> cuBLAS 13.1.1
// runs for cublasSgemm(T, N, 24, 1, 16384)): per output j, virtual thread g of
// 18 x 128 keeps acc0/acc1 over e = 2g + 4608 i and e + 1; per virtual block
// red[t] = (0 + acc0) + acc1, tree 64..2, partial = red[0] + red[1]; then four
// lanes sum partial slots l, l + 4, .. (fadd(p, r) from +0), ((((0 + r0) + r1)
// + r2) + r3), y = fma(sum, 1, 0) + 0.
// Schedule: CTA (block b, 12 outputs, 32 rows) keeps its fn slice in registers
// (thread t = virtual thread g = 128 b + t) and runs the block-b tree for each
// row: shared-memory levels 64 and 32, then shfl_down 16 .. 1 in warp 0 (the
// same additions as the shared-memory levels 16 .. 2 and red[0] + red[1]).
constexpr int kHcBlocks = 18;
constexpr int kHcOutputs = 12;
constexpr int kHcRowsPerCta = 32;
__global__ void __launch_bounds__(128) hc_dot_rows(const __nv_bfloat16* __restrict__ state,
                                                   const float* __restrict__ fn,
                                                   float* __restrict__ partial, int rows) {
  __shared__ float red[kHcOutputs][128];
  const int b = static_cast<int>(blockIdx.x);
  const int j0 = static_cast<int>(blockIdx.y) * kHcOutputs;
  const int row0 = static_cast<int>(blockIdx.z) * kHcRowsPerCta;
  const int t = static_cast<int>(threadIdx.x);
  const int g = b * 128 + t;
  float f0[kHcOutputs][4], f1[kHcOutputs][4];
#pragma unroll
  for (int jj = 0; jj < kHcOutputs; ++jj)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = 2 * g + 4608 * i;
      f0[jj][i] = e < 16384 ? fn[static_cast<std::size_t>(j0 + jj) * 16384 + e] : 0.0F;
      f1[jj][i] = e < 16384 ? fn[static_cast<std::size_t>(j0 + jj) * 16384 + e + 1] : 0.0F;
    }
  for (int r = 0; r < kHcRowsPerCta; ++r) {
    const int row = row0 + r;
    if (row >= rows) break;  // uniform
    const auto* x = reinterpret_cast<const unsigned*>(state + static_cast<std::size_t>(row) * 16384);
    float x0[4], x1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = 2 * g + 4608 * i;
      const unsigned pair = e < 16384 ? x[e / 2] : 0U;
      x0[i] = __uint_as_float(pair << 16);
      x1[i] = __uint_as_float(pair & 0xffff0000U);
    }
#pragma unroll
    for (int jj = 0; jj < kHcOutputs; ++jj) {
      float acc0 = 0.0F, acc1 = 0.0F;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (2 * g + 4608 * i < 16384) {
          acc0 = fma_rn(f0[jj][i], x0[i], acc0);
          acc1 = fma_rn(f1[jj][i], x1[i], acc1);
        }
      red[jj][t] = add_rn(add_rn(0.0F, acc0), acc1);
    }
    __syncthreads();
    if (t < 64) {
#pragma unroll
      for (int jj = 0; jj < kHcOutputs; ++jj) red[jj][t] = add_rn(red[jj][t], red[jj][t + 64]);
    }
    __syncthreads();
    if (t < 32) {
#pragma unroll
      for (int jj = 0; jj < kHcOutputs; ++jj) {
        float v = add_rn(red[jj][t], red[jj][t + 32]);
#pragma unroll
        for (int h = 16; h > 0; h >>= 1) v = add_rn(v, __shfl_down_sync(0xffffffffU, v, h));
        if (t == 0) partial[(static_cast<std::size_t>(row) * 24 + j0 + jj) * kHcBlocks + b] = v;
      }
    }
    __syncthreads();
  }
}
__global__ void hc_reduce_rows(const float* __restrict__ partial, float* __restrict__ linear,
                               long long outputs) {
  const long long o = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (o >= outputs) return;
  const float* p = partial + o * kHcBlocks;
  float lane[4];
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    float v = 0.0F;
    for (int j = l; j < 32; j += 4) v = add_rn(j < kHcBlocks ? p[j] : 0.0F, v);
    lane[l] = v;
  }
  float sum = add_rn(0.0F, lane[0]);
  sum = add_rn(sum, lane[1]);
  sum = add_rn(sum, lane[2]);
  sum = add_rn(sum, lane[3]);
  linear[o] = add_rn(fma_rn(sum, 1.0F, 0.0F), 0.0F);
}

// ---------------------------------------------- Q head rms (decode twin)
// graph_glue.cu head_norm_rope (fused_norm_scale(512, bf16 intermediates) on
// 256 threads: lanes 0..127 own elements 4t..4t+3, squares rounded to BF16,
// ((s0+s1)+s2)+s3, tree 128 (zeros) .. 32, shfl 16..1; mean, +eps, rsqrt each
// rounded to BF16), then the RoPE tail (table, or base 10000 for window layers).
// 128 threads per head, two heads per CTA.
__global__ void __launch_bounds__(256) head_norm_rope_decode(
    __nv_bfloat16* __restrict__ q, int heads, const float* __restrict__ rope_table,
    int position_base, long long items) {
  __shared__ float scratch[256];
  __shared__ float scales[2];
  __shared__ __align__(16) unsigned short tail[2][64];
  const int tid = static_cast<int>(threadIdx.x);
  const int local = tid >> 7, t = tid & 127;
  const long long item = static_cast<long long>(blockIdx.x) * 2 + local;
  const bool live = item < items;
  auto* head = q + (live ? item : 0) * 512;
  const uint2 raw = reinterpret_cast<const uint2*>(head)[t];
  const float v[4]{bf(static_cast<unsigned short>(raw.x & 0xffff)), bf(static_cast<unsigned short>(raw.x >> 16)),
                   bf(static_cast<unsigned short>(raw.y & 0xffff)), bf(static_cast<unsigned short>(raw.y >> 16))};
  float sums[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) sums[c] = add_rn(0.0F, round_bf16(mul_rn(v[c], v[c])));
  float value = add_rn(add_rn(add_rn(sums[0], sums[1]), sums[2]), sums[3]);
  value = block_x_sum<128>(value, scratch + local * 128, t);
  if (t == 0) {
    const float mean = round_bf16(mul_rn(value, 0x1p-9F));
    const float shifted = round_bf16(add_rn(mean, 1e-6F));
    scales[local] = round_bf16(rsqrtf(shifted));
  }
  __syncthreads();
  const float scale = scales[local];
  unsigned short out[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) out[c] = bf16_bits(mul_rn(v[c], scale));
  if (t >= 112) {
#pragma unroll
    for (int c = 0; c < 4; ++c) tail[local][(t - 112) * 4 + c] = out[c];
  }
  __syncthreads();
  if (t >= 112) {
    const int row = static_cast<int>(item / heads);
    const int position = position_base + row;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int pair = 2 * (t - 112) + h;
      float cosine, sine;
      rope_angle(rope_table, position, pair, cosine, sine);
      const float real = bf(tail[local][2 * pair]), imag = bf(tail[local][2 * pair + 1]);
      out[2 * h] = bf16_bits(fmaf(real, cosine, __fmul_rn(-imag, sine)));
      out[2 * h + 1] = bf16_bits(fmaf(imag, cosine, __fmul_rn(real, sine)));
    }
  }
  if (live)
    reinterpret_cast<uint2*>(head)[t] =
        make_uint2(out[0] | (static_cast<unsigned>(out[1]) << 16), out[2] | (static_cast<unsigned>(out[3]) << 16));
}

// ---------------------------------------------- cuBLAS gemvx rows (M = 1)
// bf16_gemv.cu gemv_warp_rows: output o of token r = Tx chains t (k = t, t +
// Tx, .. ascending, fma(w, x, acc) from +0), halving tree over the Tx lanes, y =
// fma(1, acc, 0) + 0; fp32 (compressor) or rounded to BF16 (weights_proj).
// Tile: 32 tokens x (8 x 256 / Tx / 4) outputs; thread (class t, group q) keeps
// an 8 x 8 block of chains of its class; the Tx classes of a group are Tx
// consecutive lanes, so the tree is the twin's shuffle tree.
template <int TX, bool Bf16Out>
__global__ void __launch_bounds__(256) gemvx_tile(const __nv_bfloat16* __restrict__ x, int ldx,
                                                  const __nv_bfloat16* __restrict__ w, int ldw,
                                                  void* __restrict__ y, int ldy, int tokens,
                                                  int outputs, int k) {
  constexpr int groups = 256 / TX, GT = 4, GO = groups / GT, RT = 8, RO = 8;
  constexpr int TOK = GT * RT, OUT = GO * RO, KC = TX * 8, PITCH = KC + 8;
  __shared__ __align__(16) unsigned short xs[TOK][PITCH];
  __shared__ __align__(16) unsigned short ws[OUT][PITCH];
  const int tid = static_cast<int>(threadIdx.x);
  const int t = tid % TX, q = tid / TX, gt = q % GT, go = q / GT;
  const int token0 = static_cast<int>(blockIdx.y) * TOK, out0 = static_cast<int>(blockIdx.x) * OUT;
  float acc[RT][RO];
#pragma unroll
  for (int i = 0; i < RT; ++i)
#pragma unroll
    for (int j = 0; j < RO; ++j) acc[i][j] = 0.0F;
  for (int k0 = 0; k0 < k; k0 += KC) {
    for (int i = tid; i < TOK * (KC / 8); i += 256) {
      const int r = i / (KC / 8), c = i % (KC / 8);
      uint4 v = make_uint4(0, 0, 0, 0);
      if (token0 + r < tokens)
        v = *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(token0 + r) * ldx + k0 + c * 8);
      *reinterpret_cast<uint4*>(&xs[r][c * 8]) = v;
    }
    for (int i = tid; i < OUT * (KC / 8); i += 256) {
      const int r = i / (KC / 8), c = i % (KC / 8);
      uint4 v = make_uint4(0, 0, 0, 0);
      if (out0 + r < outputs)
        v = *reinterpret_cast<const uint4*>(w + static_cast<std::size_t>(out0 + r) * ldw + k0 + c * 8);
      *reinterpret_cast<uint4*>(&ws[r][c * 8]) = v;
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int kk = t + TX * u;
      float xv[RT], wv[RO];
#pragma unroll
      for (int i = 0; i < RT; ++i) xv[i] = bf(xs[gt * RT + i][kk]);
#pragma unroll
      for (int j = 0; j < RO; ++j) wv[j] = bf(ws[go * RO + j][kk]);
#pragma unroll
      for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int j = 0; j < RO; ++j) acc[i][j] = __fmaf_rn(wv[j], xv[i], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < RT; ++i)
#pragma unroll
    for (int j = 0; j < RO; ++j) {
      float v = acc[i][j];
#pragma unroll
      for (int h = TX / 2; h >= 1; h >>= 1) {
        const float other = __shfl_down_sync(0xffffffffU, v, h, TX);
        if (t < h) v = __fadd_rn(v, other);
      }
      const int token = token0 + gt * RT + i, output = out0 + go * RO + j;
      if (t == 0 && token < tokens && output < outputs) {
        const float result = __fadd_rn(__fmaf_rn(1.0F, v, 0.0F), 0.0F);
        const std::size_t o = static_cast<std::size_t>(token) * ldy + output;
        if constexpr (Bf16Out) static_cast<__nv_bfloat16*>(y)[o] = __float2bfloat16_rn(result);
        else static_cast<float*>(y)[o] = result;
      }
    }
}

// ---------------------------------------------- compressor pool (decode twin)
// layer0_glue.cu deepseek_v4_ratio4_pool_norm / graph_glue.cu ratio128_pool on
// the rows of group g: max = fmaxf fold from -inf, numerator = fma(kv, e, num),
// denominator += e (slot order), pooled = bf16(num / den); sum of fmaf(v, v, s)
// over index t, t + 256 on 256 threads, shared tree 128 .. 1, scale =
// rsqrtf(sum / d + 1e-6), out = bf16(w * (pooled * scale)).
template <int RATIO>
struct PoolRows {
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

template <int RATIO, int D>
__global__ void __launch_bounds__(256) pool_norm_decode(PoolRows<RATIO> rows, int first_group,
                                                        const __nv_bfloat16* __restrict__ gamma,
                                                        __nv_bfloat16* __restrict__ output) {
  constexpr int S = RATIO == 4 ? 8 : 128;
  __shared__ __nv_bfloat16 pooled[D];
  __shared__ float reduction[256];
  const int g = first_group + static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  auto slot = [&](int s, int e, float& v, float& x) {
    if constexpr (RATIO == 4) {
      if (s < 4) rows.fetch((g - 1) * 4 + s, e, v, x);
      else rows.fetch(g * 4 + s - 4, D + e, v, x);
    } else {
      rows.fetch(g * 128 + s, e, v, x);
    }
  };
  for (int e = tid; e < D; e += 256) {
    float maximum = neg_inf();
    for (int s = 0; s < S; ++s) {
      float v, x;
      slot(s, e, v, x);
      maximum = fmaxf(maximum, x);
    }
    float numerator = 0.0F, denominator = 0.0F;
    for (int s = 0; s < S; ++s) {
      float v, x;
      slot(s, e, v, x);
      const float factor = expf(sub_rn(x, maximum));
      numerator = fma_rn(v, factor, numerator);
      denominator = add_rn(denominator, factor);
    }
    pooled[e] = __float2bfloat16_rn(div_rn(numerator, denominator));
  }
  __syncthreads();
  float square_sum = 0.0F;
  for (int e = tid; e < D; e += 256) {
    const float value = bf(pooled[e]);
    square_sum = fma_rn(value, value, square_sum);
  }
  reduction[tid] = square_sum;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (tid < stride) reduction[tid] = add_rn(reduction[tid], reduction[tid + stride]);
    __syncthreads();
  }
  const float scale = rsqrtf(add_rn(div_rn(reduction[0], static_cast<float>(D)), 1.0e-6F));
  for (int e = tid; e < D; e += 256)
    output[static_cast<std::size_t>(blockIdx.x) * D + e] =
        __float2bfloat16_rn(mul_rn(bf(gamma[e]), mul_rn(bf(pooled[e]), scale)));
}

// Tail of a compressed row (decode commit): RoPE at the group start, then the
// main row's 64-block FP8 fake quant of columns 0..447 (quant_kv twin), or the
// Indexer row's RoPE of 64..127 + Hadamard + FP4 (index_rope, hadamard128,
// quant_index). One warp per row; writes cache row first + g.
template <int D>
__global__ void __launch_bounds__(256) compressed_tail(const __nv_bfloat16* __restrict__ normed,
                                                       const float* __restrict__ rope_table,
                                                       int first_group, int ratio,
                                                       __nv_bfloat16* __restrict__ cache, int groups) {
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int g = static_cast<int>(blockIdx.x) * 8 + warp;
  if (g >= groups) return;
  const int position = (first_group + g) * ratio;
  const auto* in = reinterpret_cast<const unsigned short*>(normed) + static_cast<std::size_t>(g) * D;
  auto* out = cache + static_cast<std::size_t>(first_group + g) * D;
  if constexpr (D == 512) {
    for (int block = 0; block < 7; ++block) {
      const float a = bf(in[block * 64 + lane * 2]), b = bf(in[block * 64 + lane * 2 + 1]);
      const float scale = act_quant_scale(warp_amax(fmaxf(fmaxf(0.0F, fabsf(a)), fabsf(b))));
      reinterpret_cast<unsigned*>(out)[block * 32 + lane] = fake_quant_pair(a, b, scale);
    }
    float cosine, sine;
    rope_angle(rope_table, position, lane, cosine, sine);
    const float real = bf(in[448 + 2 * lane]), imag = bf(in[449 + 2 * lane]);
    reinterpret_cast<unsigned*>(out)[224 + lane] =
        pack_bf16(fmaf(real, cosine, __fmul_rn(-imag, sine)), fmaf(imag, cosine, __fmul_rn(real, sine)));
  } else {
    float v[4]{bf(in[lane * 4]), bf(in[lane * 4 + 1]), bf(in[lane * 4 + 2]), bf(in[lane * 4 + 3])};
    if (lane >= 16) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int pair = 2 * (lane - 16) + h;
        float cosine, sine;
        rope_angle(rope_table, position, pair, cosine, sine);
        const float real = v[2 * h], imag = v[2 * h + 1];
        v[2 * h] = round_bf16(fmaf(real, cosine, __fmul_rn(-imag, sine)));
        v[2 * h + 1] = round_bf16(fmaf(imag, cosine, __fmul_rn(real, sine)));
      }
    }
    hadamard_fp4_lane(v, lane, true);
    reinterpret_cast<uint2*>(out)[lane] = make_uint2(pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3]));
  }
}

}  // namespace

// F.linear(flat, hc_fn) for M rows with the M = 1 cuBLAS dot/reduce_1Block order.
// scratch: fp32 [rows][24][18] (block partials).
extern "C" cudaError_t mirage_deepseek_v4_prefill_hc_linear_decode(const void* state,
                                                                   const void* fn, void* scratch,
                                                                   void* linear, int rows,
                                                                   cudaStream_t stream) {
  if (rows <= 0 || !scratch) return cudaErrorInvalidValue;
  const dim3 grid(kHcBlocks, 24 / kHcOutputs,
                  static_cast<unsigned>((rows + kHcRowsPerCta - 1) / kHcRowsPerCta));
  hc_dot_rows<<<grid, 128, 0, stream>>>(static_cast<const __nv_bfloat16*>(state),
                                        static_cast<const float*>(fn), static_cast<float*>(scratch),
                                        rows);
  const long long outputs = static_cast<long long>(rows) * 24;
  hc_reduce_rows<<<static_cast<unsigned>((outputs + 255) / 256), 256, 0, stream>>>(
      static_cast<const float*>(scratch), static_cast<float*>(linear), outputs);
  return cudaGetLastError();
}

// Q head rms + RoPE with the decode twin's order, in place, q [M][heads][512].
extern "C" cudaError_t mirage_deepseek_v4_prefill_head_norm_rope_decode(void* q, int heads,
                                                                        const void* rope_table,
                                                                        int position_base, int rows,
                                                                        cudaStream_t stream) {
  const long long items = static_cast<long long>(rows) * heads;
  if (items <= 0) return cudaErrorInvalidValue;
  head_norm_rope_decode<<<static_cast<unsigned>((items + 1) / 2), 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(q), heads, static_cast<const float*>(rope_table), position_base,
      items);
  return cudaGetLastError();
}

// y[token][o] = W[o] . x[token] with the cuBLAS gemvx arithmetic of Tx (16 or
// 32: the Tx cuBLAS uses for the decode call's row count); fp32 or BF16 output.
// k % (8 Tx) == 0, 16-byte aligned rows.
extern "C" cudaError_t mirage_deepseek_v4_prefill_gemvx_rows(
    const void* x, int ldx, const void* w, int ldw, void* y, int ldy, int tokens, int outputs,
    int k, int threads_x, int bf16_out, cudaStream_t stream) {
  if (tokens <= 0 || outputs <= 0 || (threads_x != 16 && threads_x != 32) ||
      k % (8 * threads_x) || ldx % 8 || ldw % 8)
    return cudaErrorInvalidValue;
  const auto* xb = static_cast<const __nv_bfloat16*>(x);
  const auto* wb = static_cast<const __nv_bfloat16*>(w);
  const int out_tile = threads_x == 16 ? 32 : 16;
  const dim3 grid(static_cast<unsigned>((outputs + out_tile - 1) / out_tile),
                  static_cast<unsigned>((tokens + 31) / 32));
  if (threads_x == 16) {
    if (bf16_out) gemvx_tile<16, true><<<grid, 256, 0, stream>>>(xb, ldx, wb, ldw, y, ldy, tokens, outputs, k);
    else gemvx_tile<16, false><<<grid, 256, 0, stream>>>(xb, ldx, wb, ldw, y, ldy, tokens, outputs, k);
  } else {
    if (bf16_out) gemvx_tile<32, true><<<grid, 256, 0, stream>>>(xb, ldx, wb, ldw, y, ldy, tokens, outputs, k);
    else gemvx_tile<32, false><<<grid, 256, 0, stream>>>(xb, ldx, wb, ldw, y, ldy, tokens, outputs, k);
  }
  return cudaGetLastError();
}

// Decode-twin pooling + norm + RoPE + quant of the groups completed by a chunk
// (positions position_base .. + rows - 1; views as mirage_deepseek_v4_prefill_
// compressor), written to cache row g (bf16 [.., d]); scratch = bf16 [groups][d].
// Only groups >= min_group are produced (the TP2 token split: projections of a
// halo before the rank's first group, whose own group belongs to the other rank).
extern "C" cudaError_t mirage_deepseek_v4_prefill_compressed_rows_range(
    int ratio, int d, const void* kv, const void* score, int stride, const void* ape,
    const void* state_kv, const void* state_score, int position_base, int rows,
    const void* norm_weight, const void* rope_table, void* cache, void* scratch, int min_group,
    cudaStream_t stream) {
  const int first = position_base / ratio > min_group ? position_base / ratio : min_group;
  const int groups = (position_base + rows) / ratio - first;
  if (groups <= 0) return cudaSuccess;
  const auto* g = static_cast<const __nv_bfloat16*>(norm_weight);
  auto* normed = static_cast<__nv_bfloat16*>(scratch);
  auto* out = static_cast<__nv_bfloat16*>(cache);
  const auto* table = static_cast<const float*>(rope_table);
  if (ratio == 4) {
    const PoolRows<4> view{static_cast<const float*>(kv), static_cast<const float*>(score),
                           static_cast<const float*>(ape), static_cast<const float*>(state_kv),
                           static_cast<const float*>(state_score), stride, position_base};
    if (d == 512) pool_norm_decode<4, 512><<<groups, 256, 0, stream>>>(view, first, g, normed);
    else if (d == 128) pool_norm_decode<4, 128><<<groups, 256, 0, stream>>>(view, first, g, normed);
    else return cudaErrorInvalidValue;
  } else if (ratio == 128 && d == 512) {
    const PoolRows<128> view{static_cast<const float*>(kv), static_cast<const float*>(score),
                             static_cast<const float*>(ape), static_cast<const float*>(state_kv),
                             static_cast<const float*>(state_score), stride, position_base};
    pool_norm_decode<128, 512><<<groups, 256, 0, stream>>>(view, first, g, normed);
  } else {
    return cudaErrorInvalidValue;
  }
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  if (d == 512) compressed_tail<512><<<(groups + 7) / 8, 256, 0, stream>>>(normed, table, first, ratio, out, groups);
  else compressed_tail<128><<<(groups + 7) / 8, 256, 0, stream>>>(normed, table, first, ratio, out, groups);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_prefill_compressed_rows_decode(
    int ratio, int d, const void* kv, const void* score, int stride, const void* ape,
    const void* state_kv, const void* state_score, int position_base, int rows,
    const void* norm_weight, const void* rope_table, void* cache, void* scratch,
    cudaStream_t stream) {
  return mirage_deepseek_v4_prefill_compressed_rows_range(ratio, d, kv, score, stride, ape, state_kv,
                                                          state_score, position_base, rows, norm_weight,
                                                          rope_table, cache, scratch, 0, stream);
}
