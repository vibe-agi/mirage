// HC (hyper-connection) of the V4 prefill attention side (prefill_hc.cuh):
// the layer-start pair and the after-attention triple of prefill_layer.cu as two
// persistent, pipelined launches with the same bytes.
//
// Work items (one CTA of 256 threads each), taken in ticket order:
//   P(rb, q)  ffn only: hc_post of 8 rows, one warp per row (prefill_rows.cu
//             hc_post_rows per element); lane l owns the decode threads
//             t = l + 32 k of the square mean, so the item also leaves the HC
//             rsqrt of each residual row (hc_coeff_pre_norm_rows' sums over
//             vectors t + 256 s and block_x_sum<256>);
//   D(rb, b)  virtual block b of the M = 1 cuBLAS dot for the rows of row block
//             rb, all 24 outputs (hc_dot_rows: thread g = 128 b + t keeps acc0 /
//             acc1 over e = 2g + 4608 i, red = (0 + acc0) + acc1, tree 64 .. 1).
//             Warp w owns outputs 3w .. 3w + 2 with fn in registers; lane l
//             owns virtual threads l, l + 32, l + 64, l + 96, so tree levels 64
//             and 32 are register adds and 16 .. 1 exchanges / shuffles of the
//             same pairs (see dot_rows);
//   C(rb, q)  8 rows, one warp per row: the 18-partial reduce_1Block
//             (hc_reduce_rows), the square mean (attn: computed first, it only
//             reads the input; ffn: the P item's rsqrt), the Sinkhorn split,
//             hc_pre + RMSNorm(4096) + act_quant (hc_coeff_pre_norm_rows). Lane
//             l owns decode threads t = 2 l + e + 64 k (16-byte vectors), so
//             block_x_sum<256>'s pairs are register adds and shuffles.
// Step s of the ticket order holds P(s), D(s - lag_d), C(s - lag_c): D waits for
// its row block's P items (ffn), C for its row block's 18 D items, so the rows a
// C item reads were read (attn) or written (ffn) a few steps earlier and are
// served by L2; DRAM sees one read of each input and one write of each output.
#include "prefill_hc.cuh"

#include "prefill_common.cuh"

#include <algorithm>

namespace {

using namespace mirage_v4_prefill;

constexpr unsigned kFull = 0xffffffffU;
constexpr int kThreads = 256;
constexpr int kBlocks = 18;     // virtual blocks of the M = 1 dot (18 x 128 threads)
constexpr int kOutputs = 24;
constexpr int kCoeffRows = 8;   // rows per C item (one warp per row)
constexpr int kPostRows = 8;    // rows per P item (one warp per row)
constexpr int kStageRows = 4;   // D item: rows per stage (fp32 copy in shared memory)
constexpr int kDotSmem = kStageRows * 4 * 2 * 32 * 16;  // [rows][4 segments][2][32 lanes] float4: 16 KiB

struct Params {
  const __nv_bfloat16* state;   // hc_state [rows][16384]
  const __nv_bfloat16* branch;  // ffn: attention output [rows][4096] (null: attn launch)
  const float* post_in;         // ffn: hc(attn) post [rows][4]
  const float* comb_in;         // ffn: hc(attn) comb [rows][16]
  __nv_bfloat16* residual;      // ffn: hc_post output [rows][16384]
  const __nv_bfloat16* source;  // rows of the HC linear / coeff: state (attn) or residual (ffn)
  const float* fn;              // [24][16384]
  const float* hc_scale;        // [3]
  const float* hc_base;         // [24]
  const __nv_bfloat16* gamma;   // [4096]
  float* linear;                // [rows][24] or null
  float* pre;                   // [rows][4] or null
  float* post;                  // [rows][4]
  float* comb;                  // [rows][16]
  __nv_bfloat16* out;           // [rows][4096]
  std::uint8_t* fp8;            // [rows][4096]
  std::uint8_t* scales;         // [rows][32]
  float* partial;               // [rows][24][18]
  float* rsqrt;                 // [rows] (ffn)
  unsigned* ctl;                // [0] ticket, [1 + rb] P done, [1 + blocks + rb] D done
  unsigned long long* trace;    // test hook: per ticket {start, ready, end, kind | rb << 8 | sm << 40}
  int rows, block_rows, blocks, lag_d, lag_c, post_items, coeff_items, slots, tickets;
};

// ------------------------------------------------------------------ helpers
__device__ __forceinline__ unsigned load_acquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// All threads: wait until *counter >= expected (published by signal()).
__device__ __forceinline__ void wait_count(const unsigned* counter, unsigned expected) {
  if (threadIdx.x == 0)
    while (load_acquire(counter) < expected) __nanosleep(64);
  __syncthreads();
}
// All threads: publish this item's global writes, then count it.
__device__ __forceinline__ void signal(unsigned* counter) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(counter, 1U);
}
__device__ __forceinline__ float lo16(unsigned bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ float hi16(unsigned bits) { return __uint_as_float(bits & 0xffff0000U); }

// quant_pair (prefill_common.cuh) with x / scale computed as x * (1 / scale):
// act_quant_scale is 2^e with e in [-22, 120] (amax clamped to 1e-4 below,
// finite amax / 448 < 2^120) or +inf (amax = inf), so 1 / scale = __frcp_rn(scale)
// is exact (2^-e, or +0) and both forms are the correctly rounded value of the
// same real number (x * 0 and x / inf agree, incl. NaN -> clamp -448).
__device__ __forceinline__ unsigned quant_pair_inverse(float a, float b, float inverse) {
  const float2 clamped = make_float2(fminf(fmaxf(__fmul_rn(a, inverse), -448.0F), 448.0F),
                                     fminf(fmaxf(__fmul_rn(b, inverse), -448.0F), 448.0F));
  return __nv_cvt_float2_to_fp8x2(clamped, __NV_SATFINITE, __NV_E4M3);
}

// block_x_sum<256> of the values of decode threads t = lane + 32 k held by one
// warp (v[k]): levels 128, 64, 32 are the pairs (k, k + 4), (k, k + 2), (0, 1);
// then shfl_down 16 .. 1; the sum is returned to every lane.
__device__ __forceinline__ float warp_sum256(const float (&v)[8]) {
  const float a0 = add_rn(v[0], v[4]), a1 = add_rn(v[1], v[5]), a2 = add_rn(v[2], v[6]), a3 = add_rn(v[3], v[7]);
  float value = add_rn(add_rn(a0, a2), add_rn(a1, a3));
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) value = add_rn(value, __shfl_down_sync(kFull, value, offset));
  return __shfl_sync(kFull, value, 0);
}

// ------------------------------------------------ Sinkhorn (prefill_attention.cu)
// The TileLang hc_split_sinkhorn (hc = 4, 20 iterations, eps 1e-6) as the
// admitted SASS computes it: the same code as hc_sinkhorn_warp, with the 24
// scaled mixes held one per lane (lane j < 24) instead of in shared memory.
__device__ __forceinline__ float hc_ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
struct HcExp {
  float scale, mantissa;
};
__device__ __forceinline__ HcExp hc_exp(float x) {
  const float t = __saturatef(__fmaf_rn(x, __uint_as_float(0x3bbb989dU), 0.5F));
  const float j = __fmaf_rd(t, 252.0F, 12582913.0F);
  float r = __fadd_rn(j, -12583039.0F);
  r = __fmaf_rn(x, __uint_as_float(0x3fb8aa3bU), -r);
  r = __fmaf_rn(x, __uint_as_float(0x32a57060U), r);
  return {__uint_as_float(__float_as_uint(j) << 23), hc_ex2(r)};
}
__device__ __forceinline__ float hc_sigmoid(float mix, float scale, float base) {
  const HcExp e = hc_exp(__fsub_rn(0.0F, __fmaf_rn(mix, scale, base)));
  return __frcp_rn(__fmaf_rn(e.scale, e.mantissa, 1.0F));
}
__device__ __forceinline__ float hc_row_sum(float value) {
  value = __fadd_rn(0.0F, value);
  value = __fadd_rn(value, __shfl_xor_sync(kFull, value, 2));
  return __fadd_rn(value, __shfl_xor_sync(kFull, value, 1));
}
__device__ __forceinline__ float hc_column_sum(float value) {
  value = __fadd_rn(0.0F, value);
  value = __fadd_rn(value, __shfl_xor_sync(kFull, value, 8));
  return __fadd_rn(value, __shfl_xor_sync(kFull, value, 4));
}
// Returns pre[lane] on lanes 0..3.
__device__ __forceinline__ float hc_sinkhorn_lanes(float scaled, int lane, const float* hc_scale,
                                                   const float* hc_base, float* pre, float* post, float* comb) {
  const float gate_mix = __shfl_sync(kFull, scaled, lane & 3);
  const float out_mix = __shfl_sync(kFull, scaled, (lane & 3) + 4);
  const int cell = lane & 15;
  const float cell_mix = __shfl_sync(kFull, scaled, cell + 8);
  float pre_value = 0.0F;
  if (lane < 4) {
    const float gate = hc_sigmoid(gate_mix, hc_scale[0], hc_base[lane]);
    pre_value = __fadd_rn(gate, 1.0e-6F);
    const float out = hc_sigmoid(out_mix, hc_scale[1], hc_base[lane + 4]);
    if (pre) pre[lane] = pre_value;
    post[lane] = __fadd_rn(out, out);
  }
  const float logit = __fmaf_rn(cell_mix, hc_scale[2], hc_base[cell + 8]);
  float maximum = fmaxf(logit, neg_inf());
  maximum = fmaxf(maximum, __shfl_xor_sync(kFull, maximum, 2));
  maximum = fmaxf(maximum, __shfl_xor_sync(kFull, maximum, 1));
  const HcExp e = hc_exp(__fsub_rn(logit, maximum));
  float value = __fmul_rn(e.scale, e.mantissa);
  value = __fadd_rn(__fdiv_rn(value, hc_row_sum(value)), 1.0e-6F);
  value = __fdiv_rn(value, __fadd_rn(hc_column_sum(value), 1.0e-6F));
  for (int iteration = 1; iteration < 20; ++iteration) {
    value = __fdiv_rn(value, __fadd_rn(hc_row_sum(value), 1.0e-6F));
    value = __fdiv_rn(value, __fadd_rn(hc_column_sum(value), 1.0e-6F));
  }
  if (lane < 16) comb[cell] = value;
  return pre_value;
}

// ------------------------------------------------------------- P item
// hc_post of one row per warp (hc_post_rows: y = bf16(post[d] b + ((((0 +
// c[0][d] r0) + c[1][d] r1) + c[2][d] r2) + c[3][d] r3))). Lane l owns the decode
// threads t = l + 32 k of the residual row's square mean (float4-vectors t +
// 256 s, s = 4 d + step, hc_coeff_pre_norm_rows' order) -> rsqrt[row].
__device__ __forceinline__ void post_row(const Params& a, int row) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const auto* state = reinterpret_cast<const uint2*>(a.state) + static_cast<std::size_t>(row) * 4096;
  const auto* branch = reinterpret_cast<const uint2*>(a.branch) + static_cast<std::size_t>(row) * 1024;
  auto* out = reinterpret_cast<uint2*>(a.residual) + static_cast<std::size_t>(row) * 4096;
  const float4 post4 = __ldg(reinterpret_cast<const float4*>(a.post_in) + row);
  const float post[4]{post4.x, post4.y, post4.z, post4.w};
  float comb[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 c4 = __ldg(reinterpret_cast<const float4*>(a.comb_in) + static_cast<std::size_t>(row) * 4 + i);
    comb[4 * i] = c4.x;
    comb[4 * i + 1] = c4.y;
    comb[4 * i + 2] = c4.z;
    comb[4 * i + 3] = c4.w;
  }
  float total[8];
#pragma unroll 2
  for (int k = 0; k < 8; ++k) {
    const int t = lane + 32 * k;
    uint2 sv[16], bv[4];
#pragma unroll
    for (int s = 0; s < 16; ++s) sv[s] = __ldcs(state + t + 256 * s);
#pragma unroll
    for (int step = 0; step < 4; ++step) bv[step] = __ldcs(branch + t + 256 * step);
    float sums[4]{};
#pragma unroll
    for (int d = 0; d < 4; ++d)
#pragma unroll
      for (int step = 0; step < 4; ++step) {
        float y[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          float residual_sum = 0.0F;
#pragma unroll
          for (int source = 0; source < 4; ++source) {
            const unsigned bits = c < 2 ? sv[source * 4 + step].x : sv[source * 4 + step].y;
            residual_sum = add_rn(residual_sum, mul_rn(comb[source * 4 + d], (c & 1) ? hi16(bits) : lo16(bits)));
          }
          const unsigned branch_bits = c < 2 ? bv[step].x : bv[step].y;
          const float update = mul_rn(post[d], (c & 1) ? hi16(branch_bits) : lo16(branch_bits));
          y[c] = round_bf16(add_rn(update, residual_sum));
        }
        out[d * 1024 + t + 256 * step] = make_uint2(pack_bf16(y[0], y[1]), pack_bf16(y[2], y[3]));
#pragma unroll
        for (int c = 0; c < 4; ++c) sums[c] = add_rn(sums[c], mul_rn(y[c], y[c]));
      }
    total[k] = add_rn(add_rn(add_rn(sums[0], sums[1]), sums[2]), sums[3]);
  }
  const float value = warp_sum256(total);
  if (lane == 0) a.rsqrt[row] = rsqrtf(add_rn(mul_rn(value, 0x1p-14F), 1e-6F));
}

// ------------------------------------------------------------- D item
// Dot partials of virtual block b (NI = 4 K segments for b < 10, 3 after) for
// rows [row0, row0 + n): partial[row][j][b] for all 24 outputs j.
// red = acc0 + acc1 without the leading 0 + : it differs from the cuBLAS order
// only in the sign of an all-zero partial (-0 + -0 vs (0 + -0) + -0); a sign of
// zero never changes a nonzero sum, and linear = fma(sum, 1, 0) + 0 maps both
// zeros to +0, so linear is unchanged (partials are scratch). Tree levels 16 and
// 8 of four rows x three outputs are transposing exchanges: lanes l and l ^ h
// add the same pair as the stride-halving tree (IEEE addition commutes), then
// shfl_down 4, 2, 1 inside groups of 8 lanes; lane 8 r ends with row r's three
// partials.
template <int NI>
__device__ __forceinline__ void dot_rows(const Params& a, int b, int row0, int n, float4* xf) {
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  // fn[j][e], fn[j][e + 1] for e = 2 g + 4608 i, g = 128 b + lane + 32 k.
  float2 f[3][4][NI];
#pragma unroll
  for (int jj = 0; jj < 3; ++jj)
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
      for (int i = 0; i < NI; ++i)
        f[jj][k][i] = __ldg(reinterpret_cast<const float2*>(
            a.fn + static_cast<std::size_t>(3 * warp + jj) * 16384 + 256 * b + 2 * lane + 64 * k + 4608 * i));
  // Rows go through registers (kDepth stages in flight) into a shared fp32 copy,
  // transposed so that lane l reads its four virtual threads t = l + 32 k of
  // segment i, half p (element 2t + p) as one float4: xf[r][i][p][l].k.
  const int stages = (n + kStageRows - 1) / kStageRows;
  constexpr int kTasks = kStageRows * NI * 32;  // (row, segment, lane) per stage
  constexpr int kPerThread = (kTasks + kThreads - 1) / kThreads;
  const auto* words = reinterpret_cast<const unsigned*>(a.source);  // bf16 pairs, 8192 per row
  auto load = [&](int st, unsigned (&w)[kPerThread][4]) {
#pragma unroll
    for (int it = 0; it < kPerThread; ++it) {
      const int task = tid + it * kThreads;
      const int r = task / (NI * 32), i = (task / 32) % NI, l = task % 32;
      const int local = st * kStageRows + r;
      const bool live = task < kTasks && st < stages && local < n;
      const unsigned* segment = words + static_cast<std::size_t>(live ? row0 + local : 0) * 8192 + 128 * b + 2304 * i + l;
#pragma unroll
      for (int k = 0; k < 4; ++k) w[it][k] = live ? __ldcg(segment + 32 * k) : 0U;
    }
  };
  auto store = [&](const unsigned (&w)[kPerThread][4]) {
#pragma unroll
    for (int it = 0; it < kPerThread; ++it) {
      const int task = tid + it * kThreads;
      if (task < kTasks) {
        const int r = task / (NI * 32), i = (task / 32) % NI, l = task % 32;
        float4* slot = xf + ((r * NI + i) * 2) * 32 + l;
        slot[0] = make_float4(lo16(w[it][0]), lo16(w[it][1]), lo16(w[it][2]), lo16(w[it][3]));
        slot[32] = make_float4(hi16(w[it][0]), hi16(w[it][1]), hi16(w[it][2]), hi16(w[it][3]));
      }
    }
  };
  auto compute = [&](int st) {
    static_assert(kStageRows == 4, "the exchange below pairs 4 rows x 3 outputs over 32 lanes");
    const int count = min(kStageRows, n - st * kStageRows);
    float v[kStageRows * 3];  // [row][output] after tree levels 64 and 32
#pragma unroll
    for (int r = 0; r < kStageRows; ++r) {  // rows >= count: stale data, never stored
      float4 x[NI][2];
#pragma unroll
      for (int i = 0; i < NI; ++i) {
        x[i][0] = xf[((r * NI + i) * 2) * 32 + lane];
        x[i][1] = xf[((r * NI + i) * 2 + 1) * 32 + lane];
      }
#pragma unroll
      for (int jj = 0; jj < 3; ++jj) {
        float red[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float acc0 = 0.0F, acc1 = 0.0F;
#pragma unroll
          for (int i = 0; i < NI; ++i) {
            const float x0 = k == 0 ? x[i][0].x : k == 1 ? x[i][0].y : k == 2 ? x[i][0].z : x[i][0].w;
            const float x1 = k == 0 ? x[i][1].x : k == 1 ? x[i][1].y : k == 2 ? x[i][1].z : x[i][1].w;
            acc0 = fma_rn(f[jj][k][i].x, x0, acc0);
            acc1 = fma_rn(f[jj][k][i].y, x1, acc1);
          }
          red[k] = add_rn(acc0, acc1);
        }
        v[r * 3 + jj] = add_rn(add_rn(red[0], red[2]), add_rn(red[1], red[3]));
      }
    }
    const bool up16 = (lane & 16) != 0, up8 = (lane & 8) != 0;
    float u[6], w[3];
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      const float send = up16 ? v[i] : v[i + 6];
      u[i] = add_rn(up16 ? v[i + 6] : v[i], __shfl_xor_sync(kFull, send, 16));
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const float send = up8 ? u[i] : u[i + 3];
      w[i] = add_rn(up8 ? u[i + 3] : u[i], __shfl_xor_sync(kFull, send, 8));
    }
#pragma unroll
    for (int h = 4; h > 0; h >>= 1)
#pragma unroll
      for (int i = 0; i < 3; ++i) w[i] = add_rn(w[i], __shfl_down_sync(kFull, w[i], h));
    const int r = lane >> 3;
    if ((lane & 7) == 0 && r < count) {
      const std::size_t row = static_cast<std::size_t>(row0 + st * kStageRows + r);
#pragma unroll
      for (int jj = 0; jj < 3; ++jj) a.partial[(row * kOutputs + 3 * warp + jj) * kBlocks + b] = w[jj];
    }
  };
  // kDepth stages (kDepth * 8 KiB of rows) in flight.
  constexpr int kDepth = 4;
  unsigned w[kDepth][kPerThread][4];
#pragma unroll
  for (int d = 0; d < kDepth; ++d) load(d, w[d]);
  for (int st = 0; st < stages; st += kDepth) {
#pragma unroll
    for (int d = 0; d < kDepth; ++d) {
      if (st + d >= stages) break;
      store(w[d]);
      load(st + d + kDepth, w[d]);
      __syncthreads();
      compute(st + d);
      __syncthreads();
    }
  }
}

// ------------------------------------------------------------- C item
// One warp per row. Lane l owns the decode threads t = 2 l + e + 64 k (e < 2,
// k < 4) of hc_coeff_pre_norm_rows (float4-vectors t + 256 s): the uint4
// l + 32 k + 128 s holds float4-vectors t + 256 s for e = 0, 1. block_x_sum<256>
// pairs: levels 128 (k, k + 2) and 64 (0, 1) in registers, 32 .. 2 = shfl_down
// 16 .. 1 on both e, level 1 = (e 0, e 1) on lane 0 (own value first throughout).
__device__ __forceinline__ float warp_sum256_pairs(const float (&v)[4][2]) {
  float b[2];
#pragma unroll
  for (int e = 0; e < 2; ++e) b[e] = add_rn(add_rn(v[0][e], v[2][e]), add_rn(v[1][e], v[3][e]));
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
#pragma unroll
    for (int e = 0; e < 2; ++e) b[e] = add_rn(b[e], __shfl_down_sync(kFull, b[e], offset));
  return __shfl_sync(kFull, add_rn(b[0], b[1]), 0);
}
__device__ __forceinline__ unsigned word4(const uint4& q, int i) {
  return i == 0 ? q.x : i == 1 ? q.y : i == 2 ? q.z : q.w;
}
// HC rsqrt of a state row: square sums in order s, block_x_sum<256>, rsqrt(sum *
// 2^-14 + 1e-6) (hc_coeff_pre_norm_rows / the decode's hc_scale_sinkhorn_body).
template <int Unroll>
__device__ __forceinline__ float square_rsqrt16(const Params& a, int row) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const auto* in = reinterpret_cast<const uint4*>(a.source) + static_cast<std::size_t>(row) * 2048;
  float sums[4][2][4];
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int e = 0; e < 2; ++e)
#pragma unroll
      for (int c = 0; c < 4; ++c) sums[k][e][c] = 0.0F;
#pragma unroll Unroll
  for (int s = 0; s < 16; ++s) {
    uint4 q[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) q[k] = __ldcg(in + lane + 32 * k + 128 * s);
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const unsigned bits = word4(q[k], 2 * e + (c >> 1));
          const float x = (c & 1) ? hi16(bits) : lo16(bits);
          sums[k][e][c] = add_rn(sums[k][e][c], mul_rn(x, x));
        }
  }
  float value[4][2];
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int e = 0; e < 2; ++e)
      value[k][e] = add_rn(add_rn(add_rn(sums[k][e][0], sums[k][e][1]), sums[k][e][2]), sums[k][e][3]);
  return rsqrtf(add_rn(mul_rn(warp_sum256_pairs(value), 0x1p-14F), 1e-6F));
}
__device__ __forceinline__ float reduce_linear(const Params& a, int row, int lane) {
  float linear = 0.0F;
  if (lane < kOutputs) {
    const float* p = a.partial + (static_cast<std::size_t>(row) * kOutputs + lane) * kBlocks;
    float part[kBlocks];
#pragma unroll
    for (int s = 0; s < kBlocks; s += 2) {
      const float2 v = __ldcg(reinterpret_cast<const float2*>(p + s));
      part[s] = v.x;
      part[s + 1] = v.y;
    }
    float lanes[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      float v = 0.0F;
#pragma unroll
      for (int j = l; j < 32; j += 4) v = add_rn(j < kBlocks ? part[j] : 0.0F, v);
      lanes[l] = v;
    }
    float sum = add_rn(0.0F, lanes[0]);
    sum = add_rn(sum, lanes[1]);
    sum = add_rn(sum, lanes[2]);
    sum = add_rn(sum, lanes[3]);
    linear = add_rn(fma_rn(sum, 1.0F, 0.0F), 0.0F);
    if (a.linear) a.linear[static_cast<std::size_t>(row) * kOutputs + lane] = linear;
  }
  return linear;
}
__device__ __forceinline__ void coeff_row16(const Params& a, int row, float scale) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const auto* in = reinterpret_cast<const uint4*>(a.source) + static_cast<std::size_t>(row) * 2048;
  const float linear = reduce_linear(a, row, lane);
  const float pre_lane = hc_sinkhorn_lanes(mul_rn(linear, scale), lane, a.hc_scale, a.hc_base,
                                           a.pre ? a.pre + static_cast<std::size_t>(row) * 4 : nullptr,
                                           a.post + static_cast<std::size_t>(row) * 4,
                                           a.comb + static_cast<std::size_t>(row) * 16);
  const float mix[4]{__shfl_sync(kFull, pre_lane, 0), __shfl_sync(kFull, pre_lane, 1),
                     __shfl_sync(kFull, pre_lane, 2), __shfl_sync(kFull, pre_lane, 3)};
  unsigned hidden[4][4][2][2];  // [step][k][e][word]: BF16 hc_pre values, packed
  float squares[4][2][4];
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int e = 0; e < 2; ++e)
#pragma unroll
      for (int c = 0; c < 4; ++c) squares[k][e][c] = 0.0F;
#pragma unroll
  for (int step = 0; step < 4; ++step) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint4 q[4];
#pragma unroll
      for (int copy = 0; copy < 4; ++copy) q[copy] = __ldcg(in + copy * 512 + lane + 32 * k + 128 * step);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float h[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          float sum = 0.0F;
#pragma unroll
          for (int copy = 0; copy < 4; ++copy) {
            const unsigned bits = word4(q[copy], 2 * e + (c >> 1));
            sum = add_rn(sum, mul_rn(mix[copy], (c & 1) ? hi16(bits) : lo16(bits)));
          }
          h[c] = round_bf16(sum);
          squares[k][e][c] = add_rn(squares[k][e][c], mul_rn(h[c], h[c]));
        }
        hidden[step][k][e][0] = pack_bf16(h[0], h[1]);
        hidden[step][k][e][1] = pack_bf16(h[2], h[3]);
      }
    }
  }
  float norm[4][2];
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int e = 0; e < 2; ++e)
      norm[k][e] = add_rn(add_rn(add_rn(squares[k][e][0], squares[k][e][1]), squares[k][e][2]), squares[k][e][3]);
  const float rms = rsqrtf(add_rn(mul_rn(warp_sum256_pairs(norm), 0x1p-12F), 1e-6F));
  // Chunk pair (2 j, 2 j + 1), j = lane + 32 k + 128 step; its 128-column act_quant
  // block j / 16 is held by the 16 lanes of this half-warp (max: order-free).
  const auto* weight = reinterpret_cast<const uint2*>(a.gamma);
  auto* out = reinterpret_cast<uint4*>(a.out) + static_cast<std::size_t>(row) * 512;
  auto* row_fp8 = reinterpret_cast<uint2*>(a.fp8 + static_cast<std::size_t>(row) * 4096);
  std::uint8_t* row_scales = a.scales + static_cast<std::size_t>(row) * 32;
#pragma unroll
  for (int step = 0; step < 4; ++step)
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int j = lane + 32 * k + 128 * step;
      const uint2 w[2]{__ldg(weight + 2 * j), __ldg(weight + 2 * j + 1)};
      float stored[2][4];
      float amax = 0.0F;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float hv[4]{lo16(hidden[step][k][e][0]), hi16(hidden[step][k][e][0]), lo16(hidden[step][k][e][1]),
                          hi16(hidden[step][k][e][1])};
        const float g[4]{lo16(w[e].x), hi16(w[e].x), lo16(w[e].y), hi16(w[e].y)};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          stored[e][c] = round_bf16(mul_rn(g[c], mul_rn(hv[c], rms)));
          amax = fmaxf(amax, fabsf(stored[e][c]));
        }
      }
      out[j] = make_uint4(pack_bf16(stored[0][0], stored[0][1]), pack_bf16(stored[0][2], stored[0][3]),
                          pack_bf16(stored[1][0], stored[1][1]), pack_bf16(stored[1][2], stored[1][3]));
#pragma unroll
      for (int distance = 8; distance != 0; distance /= 2)
        amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, distance));
      const float quant_scale = act_quant_scale(amax);
      const float inverse = __frcp_rn(quant_scale);
      row_fp8[j] = make_uint2(
          quant_pair_inverse(stored[0][0], stored[0][1], inverse) | (quant_pair_inverse(stored[0][2], stored[0][3], inverse) << 16),
          quant_pair_inverse(stored[1][0], stored[1][1], inverse) | (quant_pair_inverse(stored[1][2], stored[1][3], inverse) << 16));
      if ((lane & 15) == 0) row_scales[j / 16] = ue8m0(quant_scale);
    }
}

// ------------------------------------------------------------- pipeline
__global__ void __launch_bounds__(kThreads, 1) hc_pipeline(const Params a) {
  extern __shared__ float4 xf[];
  __shared__ int ticket_shared;
  const int tid = static_cast<int>(threadIdx.x);
  unsigned* post_done = a.ctl + 1;
  unsigned* dot_done = a.ctl + 1 + a.blocks;
  auto now = []() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
  };
  for (;;) {
    if (tid == 0) ticket_shared = static_cast<int>(atomicAdd(a.ctl, 1U));
    __syncthreads();
    const int ticket = ticket_shared;
    __syncthreads();
    if (ticket >= a.tickets) return;
    const unsigned long long start = a.trace && tid == 0 ? now() : 0;
    unsigned long long ready = start;
    const int step = ticket / a.slots, slot = ticket % a.slots;
    int kind, rb;
    if (slot < a.post_items) {
      kind = 0;
      rb = step;
      if (rb >= a.blocks) continue;
      const int row = rb * a.block_rows + slot * kPostRows + (tid >> 5);
      if (row < min(a.rows, (rb + 1) * a.block_rows)) post_row(a, row);
      signal(post_done + rb);
    } else if (slot < a.post_items + kBlocks) {
      kind = 1;
      rb = step - a.lag_d;
      if (rb < 0 || rb >= a.blocks) continue;
      if (a.post_items) wait_count(post_done + rb, static_cast<unsigned>(a.post_items));
      if (a.trace && tid == 0) ready = now();
      const int b = slot - a.post_items;
      const int row0 = rb * a.block_rows, n = min(a.block_rows, a.rows - row0);
      if (b < 10) dot_rows<4>(a, b, row0, n, xf);
      else dot_rows<3>(a, b, row0, n, xf);
      signal(dot_done + rb);
    } else {
      kind = 2;
      rb = step - a.lag_c;
      if (rb < 0 || rb >= a.blocks) continue;
      const int row = rb * a.block_rows + (slot - a.post_items - kBlocks) * kCoeffRows + (tid >> 5);
      const bool live = row < min(a.rows, (rb + 1) * a.block_rows);
      // attn (no P items): the square mean only reads the input, so it runs
      // before the wait for the row block's D items.
      float scale = 0.0F;
      if (!a.post_items && live) scale = square_rsqrt16<4>(a, row);
      wait_count(dot_done + rb, kBlocks);
      if (a.trace && tid == 0) ready = now();
      if (live) {
        if (a.post_items) scale = __ldcg(a.rsqrt + row);
        coeff_row16(a, row, scale);
      }
      if (a.trace) __syncthreads();  // trace: the item ends when its last warp does
    }
    if (a.trace && tid == 0) {
      unsigned sm;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
      unsigned long long* record = a.trace + static_cast<std::size_t>(ticket) * 4;
      record[0] = start;
      record[1] = ready;
      record[2] = now();
      record[3] = static_cast<unsigned long long>(kind) | (static_cast<unsigned long long>(rb) << 8) |
                  (static_cast<unsigned long long>(sm) << 40);
    }
  }
}

struct Tune {
  int block_rows, lag_d, lag_c, grid;
};
Tune g_tune{0, 0, 0, 0};
unsigned long long* g_trace = nullptr;
long long g_trace_records = 0;

unsigned long long align256(unsigned long long bytes) { return (bytes + 255) & ~255ULL; }
bool aligned(const void* p, unsigned long long bytes) {
  return (reinterpret_cast<unsigned long long>(p) & (bytes - 1)) == 0;
}
int max_blocks(int rows) { return (rows + 15) / 16 + 1; }  // row blocks of >= 16 rows

cudaError_t launch(Params a, void* workspace, int rows, bool ffn, int max_ctas, cudaStream_t stream) {
  if (rows <= 0 || !workspace || max_ctas < 0) return cudaErrorInvalidValue;
  // Defaults (GB10 sweeps at M = 512 / 2048): attn 64-row blocks (32 / 16 for
  // fewer rows), C two steps behind D; ffn 32-row blocks, D 3 and C 6 steps
  // behind P (the rows between first and last touch stay within L2).
  int block_rows = g_tune.block_rows > 0 ? g_tune.block_rows
                   : ffn                 ? (rows >= 256 ? 32 : 16)
                                         : (rows >= 512 ? 64 : rows >= 256 ? 32 : 16);
  block_rows = std::max(16, block_rows / 8 * 8);
  a.rows = rows;
  a.block_rows = block_rows;
  a.blocks = (rows + block_rows - 1) / block_rows;
  a.post_items = ffn ? block_rows / kPostRows : 0;
  a.coeff_items = block_rows / kCoeffRows;
  a.lag_d = ffn ? (g_tune.lag_d > 0 ? g_tune.lag_d : 3) : 0;
  a.lag_c = std::max(a.lag_d + 1, g_tune.lag_c > 0 ? g_tune.lag_c : ffn ? 6 : 2);
  a.slots = a.post_items + kBlocks + a.coeff_items;
  a.tickets = a.slots * (a.blocks + a.lag_c);
  a.trace = g_trace && g_trace_records >= a.tickets ? g_trace : nullptr;
  auto* base = static_cast<unsigned char*>(workspace);
  const auto r = static_cast<unsigned long long>(rows);
  a.partial = reinterpret_cast<float*>(base);
  a.rsqrt = reinterpret_cast<float*>(base + align256(r * kOutputs * kBlocks * 4));
  a.ctl = reinterpret_cast<unsigned*>(base + align256(r * kOutputs * kBlocks * 4) + align256(r * 4));
  cudaError_t e = cudaMemsetAsync(a.ctl, 0, static_cast<std::size_t>(1 + 2 * a.blocks) * 4, stream);
  if (e != cudaSuccess) return e;
  static int resident[64];
  int device = 0;
  if ((e = cudaGetDevice(&device)) != cudaSuccess) return e;
  if (device < 0 || device >= 64) return cudaErrorInvalidDevice;
  if (!resident[device]) {
    int sms = 0, per_sm = 0;
    if ((e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device)) != cudaSuccess) return e;
    if ((e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, hc_pipeline, kThreads, kDotSmem)) !=
        cudaSuccess)
      return e;
    resident[device] = std::max(1, sms * per_sm);
  }
  int grid = std::min(a.tickets, resident[device]);
  if (max_ctas > 0) grid = std::min(grid, max_ctas);
  if (g_tune.grid > 0) grid = std::min(grid, g_tune.grid);
  hc_pipeline<<<grid, kThreads, kDotSmem, stream>>>(a);
  return cudaGetLastError();
}

}  // namespace

extern "C" unsigned long long mirage_deepseek_v4_prefill_hc_workspace(int rows) {
  if (rows <= 0) return 0;
  const auto r = static_cast<unsigned long long>(rows);
  return align256(r * kOutputs * kBlocks * 4) + align256(r * 4) +
         align256(static_cast<unsigned long long>(1 + 2 * max_blocks(rows)) * 4);
}

extern "C" cudaError_t mirage_deepseek_v4_prefill_hc_attn(const void* state, const void* fn, const void* hc_scale,
                                                          const void* hc_base, const void* gamma, void* linear,
                                                          void* pre, void* post, void* comb, void* x, void* x_fp8,
                                                          void* x_scale, void* workspace, int rows, int max_ctas,
                                                          cudaStream_t stream) {
  if (!state || !fn || !hc_scale || !hc_base || !gamma || !post || !comb || !x || !x_fp8 || !x_scale)
    return cudaErrorInvalidValue;
  // Vector accesses: rows 16-byte, fn / gamma / FP8 8-byte, fp32 rows 4-byte.
  if (!aligned(state, 16) || !aligned(x, 16) || !aligned(workspace, 16) || !aligned(fn, 8) || !aligned(gamma, 8) ||
      !aligned(x_fp8, 8) || !aligned(post, 4) || !aligned(comb, 4) || !aligned(linear, 4) || !aligned(pre, 4))
    return cudaErrorInvalidValue;
  Params a{};
  a.state = static_cast<const __nv_bfloat16*>(state);
  a.source = a.state;
  a.fn = static_cast<const float*>(fn);
  a.hc_scale = static_cast<const float*>(hc_scale);
  a.hc_base = static_cast<const float*>(hc_base);
  a.gamma = static_cast<const __nv_bfloat16*>(gamma);
  a.linear = static_cast<float*>(linear);
  a.pre = static_cast<float*>(pre);
  a.post = static_cast<float*>(post);
  a.comb = static_cast<float*>(comb);
  a.out = static_cast<__nv_bfloat16*>(x);
  a.fp8 = static_cast<std::uint8_t*>(x_fp8);
  a.scales = static_cast<std::uint8_t*>(x_scale);
  return launch(a, workspace, rows, false, max_ctas, stream);
}

extern "C" cudaError_t mirage_deepseek_v4_prefill_hc_post_ffn(const void* branch, const void* state, const void* post,
                                                              const void* comb, const void* fn, const void* hc_scale,
                                                              const void* hc_base, const void* gamma, void* residual,
                                                              void* linear, void* pre, void* ffn_post, void* ffn_comb,
                                                              void* ffn_input, void* ffn_fp8, void* ffn_scale,
                                                              void* workspace, int rows, int max_ctas,
                                                              cudaStream_t stream) {
  if (!branch || !state || !post || !comb || !fn || !hc_scale || !hc_base || !gamma || !residual || !ffn_post ||
      !ffn_comb || !ffn_input || !ffn_fp8 || !ffn_scale || residual == state || residual == branch)
    return cudaErrorInvalidValue;
  if (!aligned(branch, 16) || !aligned(state, 16) || !aligned(residual, 16) || !aligned(ffn_input, 16) ||
      !aligned(post, 16) || !aligned(comb, 16) || !aligned(workspace, 16) || !aligned(fn, 8) || !aligned(gamma, 8) ||
      !aligned(ffn_fp8, 8) || !aligned(ffn_post, 4) || !aligned(ffn_comb, 4) || !aligned(linear, 4) || !aligned(pre, 4))
    return cudaErrorInvalidValue;
  Params a{};
  a.state = static_cast<const __nv_bfloat16*>(state);
  a.branch = static_cast<const __nv_bfloat16*>(branch);
  a.post_in = static_cast<const float*>(post);
  a.comb_in = static_cast<const float*>(comb);
  a.residual = static_cast<__nv_bfloat16*>(residual);
  a.source = a.residual;
  a.fn = static_cast<const float*>(fn);
  a.hc_scale = static_cast<const float*>(hc_scale);
  a.hc_base = static_cast<const float*>(hc_base);
  a.gamma = static_cast<const __nv_bfloat16*>(gamma);
  a.linear = static_cast<float*>(linear);
  a.pre = static_cast<float*>(pre);
  a.post = static_cast<float*>(ffn_post);
  a.comb = static_cast<float*>(ffn_comb);
  a.out = static_cast<__nv_bfloat16*>(ffn_input);
  a.fp8 = static_cast<std::uint8_t*>(ffn_fp8);
  a.scales = static_cast<std::uint8_t*>(ffn_scale);
  return launch(a, workspace, rows, true, max_ctas, stream);
}

extern "C" void mirage_deepseek_v4_prefill_hc_tune(int block_rows, int lag_d, int lag_c, int grid_limit) {
  g_tune = Tune{block_rows, lag_d, lag_c, grid_limit};
}

// Test hook: record {start, ready, end, kind | rb << 8 | sm << 40} (globaltimer ns)
// per ticket into buffer (records of 4 u64; null disables).
extern "C" void mirage_deepseek_v4_prefill_hc_trace(void* buffer, long long records) {
  g_trace = static_cast<unsigned long long*>(buffer);
  g_trace_records = buffer ? records : 0;
}
