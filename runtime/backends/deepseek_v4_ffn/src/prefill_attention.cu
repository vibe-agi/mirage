// M-row (prefill) kernels of the V4 attention side: HC coefficients and
// pre-norm, Q/KV norms with RoPE and fake quant, window commit.
//
// Numerics (prefill contract R, docs/plans/deepseek-v4-0731-prefill-contract.md):
// every row repeats the serving decode kernel of that token (graph_glue.cu):
// the reduction shape per row is the decode twin's (HC square mean and
// RMSNorm(4096): 256 lanes; q_norm: 256 lanes; kv_norm: 128 lanes), so any
// number of rows per launch gives the decode bytes. Every rounding is spelled
// out so FMA contraction cannot change it.
#include "prefill_common.cuh"

namespace {

using namespace mirage_v4_prefill;

// ------------------------------------------------------------------ HC
// The TileLang hc_split_sinkhorn (hc = 4, 20 iterations, eps 1e-6) as the
// admitted SASS computes it (same code as graph_glue.cu's decode twin).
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
  value = __fadd_rn(value, __shfl_xor_sync(0xffffffffU, value, 2));
  return __fadd_rn(value, __shfl_xor_sync(0xffffffffU, value, 1));
}
__device__ __forceinline__ float hc_column_sum(float value) {
  value = __fadd_rn(0.0F, value);
  value = __fadd_rn(value, __shfl_xor_sync(0xffffffffU, value, 8));
  return __fadd_rn(value, __shfl_xor_sync(0xffffffffU, value, 4));
}
// Warp 0 of the CTA: pre/post/comb of one row from its 24 scaled mixes.
__device__ __forceinline__ void hc_sinkhorn_warp(const float* scaled, const float* hc_scale,
                                                 const float* hc_base, float* pre, float* post,
                                                 float* comb) {
  const int thread = static_cast<int>(threadIdx.x);
  if (thread < 4) {
    const float gate = hc_sigmoid(scaled[thread], hc_scale[0], hc_base[thread]);
    pre[thread] = __fadd_rn(gate, 1.0e-6F);
    const float out = hc_sigmoid(scaled[thread + 4], hc_scale[1], hc_base[thread + 4]);
    post[thread] = __fadd_rn(out, out);
  }
  const int cell = thread & 15;
  const float logit = __fmaf_rn(scaled[cell + 8], hc_scale[2], hc_base[cell + 8]);
  float maximum = fmaxf(logit, neg_inf());
  maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, 2));
  maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, 1));
  const HcExp e = hc_exp(__fsub_rn(logit, maximum));
  float value = __fmul_rn(e.scale, e.mantissa);
  value = __fadd_rn(__fdiv_rn(value, hc_row_sum(value)), 1.0e-6F);
  value = __fdiv_rn(value, __fadd_rn(hc_column_sum(value), 1.0e-6F));
  for (int iteration = 1; iteration < 20; ++iteration) {
    value = __fdiv_rn(value, __fadd_rn(hc_row_sum(value), 1.0e-6F));
    value = __fdiv_rn(value, __fadd_rn(hc_column_sum(value), 1.0e-6F));
  }
  if (thread < 16) comb[cell] = value;
}

// One row per CTA of BW x BY threads (thread l = x + BW*y): the square mean of
// the fp32-widened 4 x 4096 state (vectors l + BW*BY*j), rsqrt, mixes = linear *
// rsqrt and the Sinkhorn split. `linear` is F.linear(flat, hc_fn) (M = 1 cuBLAS
// order: prefill_decode_rows.cu). (256, 1) is the decode twin's order
// (graph_glue.cu hc_scale_sinkhorn_body); (512, 1) torch at M = 1; (32, 16)
// torch at M >= 16.
template <int BW, int BY>
__global__ void __launch_bounds__(BW * BY) hc_coeff_rows(
    const __nv_bfloat16* __restrict__ state, const float* __restrict__ linear,
    const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
    float* __restrict__ pre, float* __restrict__ post, float* __restrict__ comb,
    float* __restrict__ rsqrt_out, float* __restrict__ mixes_out) {
  constexpr int threads = BW * BY;
  constexpr int per_thread = 4096 / threads;
  __shared__ float scratch[threads];
  __shared__ float scaled[24];
  __shared__ float scale_shared;
  const int row = static_cast<int>(blockIdx.x);
  const int thread = static_cast<int>(threadIdx.x);
  const int x = thread % BW, y = thread / BW;
  const auto* pairs = reinterpret_cast<const uint2*>(state + static_cast<std::size_t>(row) * 16384);
  float sums[4]{};
  // vectors (4 fp32) l + threads * j; the bf16 -> fp32 widening is exact.
#pragma unroll
  for (int j = 0; j < per_thread; ++j) {
    const uint2 v = pairs[thread + threads * j];
    const float a = __uint_as_float(v.x << 16), b = __uint_as_float(v.x & 0xffff0000U);
    const float c = __uint_as_float(v.y << 16), d = __uint_as_float(v.y & 0xffff0000U);
    sums[0] = add_rn(sums[0], mul_rn(a, a));
    sums[1] = add_rn(sums[1], mul_rn(b, b));
    sums[2] = add_rn(sums[2], mul_rn(c, c));
    sums[3] = add_rn(sums[3], mul_rn(d, d));
  }
  float value = add_rn(add_rn(add_rn(sums[0], sums[1]), sums[2]), sums[3]);
  value = block_x_sum<BW>(value, scratch + y * BW, x);
  if constexpr (BY > 1) {
    // torch's block_y_reduce over the x == 0 results (shared-memory tree).
    __syncthreads();
    if (x == 0) scratch[y] = value;
#pragma unroll
    for (int offset = BY / 2; offset > 0; offset /= 2) {
      __syncthreads();
      if (x == 0 && y < offset) {
        value = add_rn(value, scratch[y + offset]);
        scratch[y] = value;
      }
    }
  }
  if (thread == 0) {
    // mean = sum * (1 / 16384) exactly, + eps, rsqrt.
    const float scale = rsqrtf(add_rn(mul_rn(value, 0x1p-14F), 1e-6F));
    scale_shared = scale;
    if (rsqrt_out) rsqrt_out[row] = scale;
  }
  __syncthreads();
  if (thread < 24) {
    const float mixed = mul_rn(linear[static_cast<std::size_t>(row) * 24 + thread], scale_shared);
    scaled[thread] = mixed;
    if (mixes_out) mixes_out[static_cast<std::size_t>(row) * 24 + thread] = mixed;
  }
  __syncthreads();
  if (thread < 32)
    hc_sinkhorn_warp(scaled, hc_scale, hc_base, pre + row * 4, post + row * 4, comb + row * 16);
}

// ------------------------------------------------------ HC pre + RMSNorm(4096)
// Per row: y = bf16(((0 + p0 x0) + p1 x1) + p2 x2) + p3 x3) (products fp32), then
// RMSNorm(4096) with the torch order for BW threads per row (vectors x + BW j),
// weight, BF16, and the TileLang act_quant of each 128-column block.
// CTA = BW x RPC threads, RPC rows (BW >= 32; the M = 1 shape is the decode path's).
template <int BW, int RPC>
__global__ void __launch_bounds__(BW * RPC) hc_pre_norm_rows(
    const __nv_bfloat16* __restrict__ state, const float* __restrict__ pre,
    const __nv_bfloat16* __restrict__ gamma, __nv_bfloat16* __restrict__ output,
    std::uint8_t* __restrict__ fp8, std::uint8_t* __restrict__ scales, int rows) {
  static_assert(BW >= 32 && BW <= 256 && BW * RPC <= 256);
  constexpr int rows_per_cta = RPC;
  constexpr int warps = BW * RPC / 32;
  constexpr int per_lane = 1024 / BW;  // float4 vectors per lane
  __shared__ float scratch[BW * RPC];
  __shared__ float row_scale[rows_per_cta];
  __shared__ __align__(16) unsigned short normed[rows_per_cta][4096];
  const int thread = static_cast<int>(threadIdx.x);
  const int local = thread / BW, x = thread % BW;
  const int row = static_cast<int>(blockIdx.x) * rows_per_cta + local;
  const bool live = row < rows;
  const int safe_row = live ? row : 0;
  const auto* in = reinterpret_cast<const uint2*>(state + static_cast<std::size_t>(safe_row) * 16384);
  const float mix[4]{pre[safe_row * 4], pre[safe_row * 4 + 1], pre[safe_row * 4 + 2],
                     pre[safe_row * 4 + 3]};
  // Pass 1: the BF16 hc_pre output into shared memory and its square sums.
  float sums[4]{};
#pragma unroll 4
  for (int j = 0; j < per_lane; ++j) {
    const int vector = x + BW * j;
    float h[4]{};
#pragma unroll
    for (int copy = 0; copy < 4; ++copy) {
      const uint2 v = in[copy * 1024 + vector];
      h[0] = add_rn(h[0], mul_rn(mix[copy], __uint_as_float(v.x << 16)));
      h[1] = add_rn(h[1], mul_rn(mix[copy], __uint_as_float(v.x & 0xffff0000U)));
      h[2] = add_rn(h[2], mul_rn(mix[copy], __uint_as_float(v.y << 16)));
      h[3] = add_rn(h[3], mul_rn(mix[copy], __uint_as_float(v.y & 0xffff0000U)));
    }
    unsigned short hb[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      hb[c] = bf16_bits(h[c]);
      const float rounded = bf(hb[c]);
      sums[c] = add_rn(sums[c], mul_rn(rounded, rounded));
    }
    *reinterpret_cast<uint2*>(&normed[local][vector * 4]) =
        make_uint2(hb[0] | (static_cast<unsigned>(hb[1]) << 16),
                   hb[2] | (static_cast<unsigned>(hb[3]) << 16));
  }
  float value = add_rn(add_rn(add_rn(sums[0], sums[1]), sums[2]), sums[3]);
  value = block_x_sum<BW>(value, scratch + local * BW, x);
  if (x == 0) row_scale[local] = rsqrtf(add_rn(mul_rn(value, 0x1p-12F), 1e-6F));
  __syncthreads();
  const float scale = row_scale[local];
  const auto* weight = reinterpret_cast<const uint2*>(gamma);
  // Pass 2: weight * (x * rsqrt) -> BF16, in place (each lane rewrites its own vectors).
#pragma unroll 4
  for (int j = 0; j < per_lane; ++j) {
    const int vector = x + BW * j;
    const uint2 w = weight[vector];
    const uint2 hv = *reinterpret_cast<const uint2*>(&normed[local][vector * 4]);
    const float g[4]{__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000U),
                     __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000U)};
    const float hidden[4]{__uint_as_float(hv.x << 16), __uint_as_float(hv.x & 0xffff0000U),
                          __uint_as_float(hv.y << 16), __uint_as_float(hv.y & 0xffff0000U)};
    unsigned short out[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) out[c] = bf16_bits(mul_rn(g[c], mul_rn(hidden[c], scale)));
    *reinterpret_cast<uint2*>(&normed[local][vector * 4]) =
        make_uint2(out[0] | (static_cast<unsigned>(out[1]) << 16),
                   out[2] | (static_cast<unsigned>(out[3]) << 16));
  }
  __syncthreads();
  // Store + act_quant: warp w of the CTA handles blocks of the CTA's rows.
  const int warp = thread >> 5, lane = thread & 31;
  for (int item = warp; item < rows_per_cta * 32; item += warps) {
    const int r = item / 32, block = item % 32;
    const int out_row = static_cast<int>(blockIdx.x) * rows_per_cta + r;
    if (out_row >= rows) continue;
    const uint2 packed = *reinterpret_cast<const uint2*>(&normed[r][block * 128 + lane * 4]);
    reinterpret_cast<uint2*>(output + static_cast<std::size_t>(out_row) * 4096)[block * 32 + lane] =
        packed;
    const float v[4]{bf(static_cast<unsigned short>(packed.x & 0xffff)),
                     bf(static_cast<unsigned short>(packed.x >> 16)),
                     bf(static_cast<unsigned short>(packed.y & 0xffff)),
                     bf(static_cast<unsigned short>(packed.y >> 16))};
    quant_block4(v, reinterpret_cast<unsigned*>(fp8 + static_cast<std::size_t>(out_row) * 4096 +
                                                block * 128) + lane,
                 scales + static_cast<std::size_t>(out_row) * 32 + block, lane);
  }
}

// ------------------------------------------ HC coeff + pre + RMSNorm(4096) fused
// hc_coeff_rows<256, 1> followed by hc_pre_norm_rows<256, 1> on the same row in
// one CTA, reading the row once: both decode twins (graph_glue.cu
// hc_scale_sinkhorn_body and hc_pre_norm) give thread t the float4 vectors
// t + 256 s of the flat state (s = 4 copy + step), so the registers loaded for
// the square mean are exactly the ones hc_pre needs, and every rounding of both
// halves is unchanged.
__global__ void __launch_bounds__(256) hc_coeff_pre_norm_rows(
    const __nv_bfloat16* __restrict__ state, const float* __restrict__ linear,
    const float* __restrict__ hc_scale, const float* __restrict__ hc_base, float* __restrict__ pre,
    float* __restrict__ post, float* __restrict__ comb, const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ output, std::uint8_t* __restrict__ fp8, std::uint8_t* __restrict__ scales) {
  __shared__ float scratch[256];
  __shared__ float scaled[24];
  __shared__ float scale_shared;
  const int row = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  const auto* in = reinterpret_cast<const uint2*>(state + static_cast<std::size_t>(row) * 16384);
  uint2 raw[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) raw[s] = in[t + 256 * s];
  // Square mean of the fp32-widened state (hc_scale_sinkhorn_body order).
  float sums[4]{};
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const float a = __uint_as_float(raw[s].x << 16), b = __uint_as_float(raw[s].x & 0xffff0000U);
    const float c = __uint_as_float(raw[s].y << 16), d = __uint_as_float(raw[s].y & 0xffff0000U);
    sums[0] = add_rn(sums[0], mul_rn(a, a));
    sums[1] = add_rn(sums[1], mul_rn(b, b));
    sums[2] = add_rn(sums[2], mul_rn(c, c));
    sums[3] = add_rn(sums[3], mul_rn(d, d));
  }
  float value = add_rn(add_rn(add_rn(sums[0], sums[1]), sums[2]), sums[3]);
  value = block_x_sum<256>(value, scratch, t);
  if (t == 0) scale_shared = rsqrtf(add_rn(mul_rn(value, 0x1p-14F), 1e-6F));
  __syncthreads();
  if (t < 24) scaled[t] = mul_rn(linear[static_cast<std::size_t>(row) * 24 + t], scale_shared);
  __syncthreads();
  float* row_pre = pre + static_cast<std::size_t>(row) * 4;
  if (t < 32) hc_sinkhorn_warp(scaled, hc_scale, hc_base, row_pre, post + row * 4, comb + row * 16);
  __syncthreads();  // pre (global, written by warp 0) is visible to the CTA
  const float mix[4]{row_pre[0], row_pre[1], row_pre[2], row_pre[3]};
  // hc_pre (((0 + p0 x0) + p1 x1) + p2 x2) + p3 x3 -> BF16, RMSNorm(4096) (hc_pre_norm order).
  float hidden[16];
  float squares[4]{};
#pragma unroll
  for (int step = 0; step < 4; ++step) {
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      float sum = 0.0F;
#pragma unroll
      for (int copy = 0; copy < 4; ++copy) {
        const unsigned bits = lane < 2 ? raw[copy * 4 + step].x : raw[copy * 4 + step].y;
        sum = add_rn(sum, mul_rn(mix[copy], __uint_as_float((lane & 1) ? bits & 0xffff0000U : bits << 16)));
      }
      hidden[step * 4 + lane] = round_bf16(sum);
    }
  }
#pragma unroll
  for (int step = 0; step < 4; ++step)
#pragma unroll
    for (int lane = 0; lane < 4; ++lane)
      squares[lane] = add_rn(squares[lane], mul_rn(hidden[step * 4 + lane], hidden[step * 4 + lane]));
  float norm = add_rn(add_rn(add_rn(squares[0], squares[1]), squares[2]), squares[3]);
  __syncthreads();  // scratch reuse
  norm = block_x_sum<256>(norm, scratch, t);
  if (t == 0) scale_shared = rsqrtf(add_rn(mul_rn(norm, 0x1p-12F), 1e-6F));
  __syncthreads();
  const float scale = scale_shared;
  const auto* weight = reinterpret_cast<const uint2*>(gamma);
  auto* out = reinterpret_cast<uint2*>(output + static_cast<std::size_t>(row) * 4096);
  std::uint8_t* row_fp8 = fp8 + static_cast<std::size_t>(row) * 4096;
  std::uint8_t* row_scales = scales + static_cast<std::size_t>(row) * 32;
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int chunk = t + 256 * step;
    const uint2 w = weight[chunk];
    float stored[4];
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      const unsigned bits = lane < 2 ? w.x : w.y;
      const float g = __uint_as_float((lane & 1) ? bits & 0xffff0000U : bits << 16);
      stored[lane] = round_bf16(mul_rn(g, mul_rn(hidden[step * 4 + lane], scale)));
    }
    out[chunk] = make_uint2(pack_bf16(stored[0], stored[1]), pack_bf16(stored[2], stored[3]));
    quant_block4(stored, reinterpret_cast<unsigned*>(row_fp8) + chunk, row_scales + chunk / 32, t & 31);
  }
}

// ------------------------------------------------------ RMSNorm(W) + quant
// y = bf16(w * (x * rsqrt(mean(x^2) + eps))) per row with the torch order for BW
// threads per row; optional act_quant (128 blocks) or quant_kv (64-block fake
// quant of the first 448 columns) and RoPE of the last 64 columns at a per-row
// position (the KV path). Used for q_norm (1024), kv_norm (512) and the
// compressor norms (512 / 128).
enum class NormTail { quant, kv_rope_fake_quant };

template <int WIDTH, int BW, NormTail Tail>
__global__ void __launch_bounds__(256) norm_rows(
    const __nv_bfloat16* __restrict__ input, int input_stride,
    const __nv_bfloat16* __restrict__ gamma, __nv_bfloat16* __restrict__ output,
    int output_stride, std::uint8_t* __restrict__ fp8, std::uint8_t* __restrict__ scales,
    const float* __restrict__ rope_table, const int* __restrict__ positions,
    int position_base, int position_step, int rows) {
  static_assert(BW >= 32 && BW <= 256 && WIDTH % (4 * BW) == 0);
  constexpr int rows_per_cta = 256 / BW;
  constexpr int per_lane = WIDTH / 4 / BW;
  __shared__ float scratch[256];
  __shared__ float row_scale[rows_per_cta];
  __shared__ __align__(16) unsigned short normed[rows_per_cta][WIDTH];
  const int thread = static_cast<int>(threadIdx.x);
  const int local = thread / BW, x = thread % BW;
  const int row = static_cast<int>(blockIdx.x) * rows_per_cta + local;
  const bool live = row < rows;
  const auto* in = reinterpret_cast<const uint2*>(
      input + static_cast<std::size_t>(live ? row : 0) * input_stride);
  float value4[per_lane][4];
  float sums[4]{};
#pragma unroll
  for (int j = 0; j < per_lane; ++j) {
    const uint2 v = in[x + BW * j];
    value4[j][0] = __uint_as_float(v.x << 16);
    value4[j][1] = __uint_as_float(v.x & 0xffff0000U);
    value4[j][2] = __uint_as_float(v.y << 16);
    value4[j][3] = __uint_as_float(v.y & 0xffff0000U);
#pragma unroll
    for (int c = 0; c < 4; ++c) sums[c] = add_rn(sums[c], mul_rn(value4[j][c], value4[j][c]));
  }
  float value = add_rn(add_rn(add_rn(sums[0], sums[1]), sums[2]), sums[3]);
  value = block_x_sum<BW>(value, scratch + local * BW, x);
  if (x == 0) {
    // mean = sum / WIDTH (a power of two: exact), + eps, rsqrt.
    const float inverse = WIDTH == 4096 ? 0x1p-12F : WIDTH == 1024 ? 0x1p-10F
                        : WIDTH == 512 ? 0x1p-9F : 0x1p-7F;
    row_scale[local] = rsqrtf(add_rn(mul_rn(value, inverse), 1e-6F));
  }
  __syncthreads();
  const float scale = row_scale[local];
  const auto* weight = reinterpret_cast<const uint2*>(gamma);
#pragma unroll
  for (int j = 0; j < per_lane; ++j) {
    const int vector = x + BW * j;
    const uint2 w = weight[vector];
    const float g[4]{__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000U),
                     __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000U)};
    unsigned short out[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) out[c] = bf16_bits(mul_rn(g[c], mul_rn(value4[j][c], scale)));
    *reinterpret_cast<uint2*>(&normed[local][vector * 4]) =
        make_uint2(out[0] | (static_cast<unsigned>(out[1]) << 16),
                   out[2] | (static_cast<unsigned>(out[3]) << 16));
  }
  __syncthreads();
  const int warp = thread >> 5, lane = thread & 31;
  if constexpr (Tail == NormTail::quant) {
    constexpr int blocks = WIDTH / 128;
    for (int item = warp; item < rows_per_cta * blocks; item += 8) {
      const int r = item / blocks, block = item % blocks;
      const int out_row = static_cast<int>(blockIdx.x) * rows_per_cta + r;
      if (out_row >= rows) continue;
      const uint2 packed = *reinterpret_cast<const uint2*>(&normed[r][block * 128 + lane * 4]);
      reinterpret_cast<uint2*>(output + static_cast<std::size_t>(out_row) * output_stride)
          [block * 32 + lane] = packed;
      {
        const float v[4]{bf(static_cast<unsigned short>(packed.x & 0xffff)),
                         bf(static_cast<unsigned short>(packed.x >> 16)),
                         bf(static_cast<unsigned short>(packed.y & 0xffff)),
                         bf(static_cast<unsigned short>(packed.y >> 16))};
        quant_block4(v, reinterpret_cast<unsigned*>(fp8 + static_cast<std::size_t>(out_row) * WIDTH +
                                                    block * 128) + lane,
                     scales + static_cast<std::size_t>(out_row) * blocks + block, lane);
      }
    }
  } else {
    static_assert(WIDTH == 512);
    // RoPE of columns WIDTH-64.. (32 pairs) at the row's position, then (KV) the
    // 64-block fake quant of the first 448 columns. One warp per row.
    for (int r = warp; r < rows_per_cta; r += 8) {
      const int out_row = static_cast<int>(blockIdx.x) * rows_per_cta + r;
      if (out_row >= rows) continue;
      const int position = positions ? positions[out_row] : position_base + out_row * position_step;
      auto* out = output + static_cast<std::size_t>(out_row) * output_stride;
      {
        const int pair = lane;
        const int offset = WIDTH - 64 + pair * 2;
        float cosine, sine;
        rope_angle(rope_table, position, pair, cosine, sine);
        const float real = bf(normed[r][offset]);
        const float imag = bf(normed[r][offset + 1]);
        reinterpret_cast<unsigned*>(out)[offset / 2] =
            pack_bf16(fmaf(real, cosine, __fmul_rn(-imag, sine)),
                      fmaf(imag, cosine, __fmul_rn(real, sine)));
      }
      {
        // Seven 64-column blocks: lane pairs (2 columns per lane per block).
        for (int block = 0; block < 7; ++block) {
          const unsigned pair_bits =
              *reinterpret_cast<const unsigned*>(&normed[r][block * 64 + lane * 2]);
          const float a = bf(static_cast<unsigned short>(pair_bits & 0xffff));
          const float b = bf(static_cast<unsigned short>(pair_bits >> 16));
          const float block_scale =
              act_quant_scale(warp_amax(fmaxf(fmaxf(0.0F, fabsf(a)), fabsf(b))));
          reinterpret_cast<unsigned*>(out)[block * 32 + lane] = fake_quant_pair(a, b, block_scale);
          if (lane == 0 && scales)
            scales[static_cast<std::size_t>(out_row) * 7 + block] = ue8m0(block_scale);
        }
      }
    }
  }
}

// ------------------------------------------------------ window KV commit
// Ring slots of the last min(M, 128) chunk rows: slot = position % 128.
__global__ void commit_window_rows(__nv_bfloat16* __restrict__ state,
                                   const __nv_bfloat16* __restrict__ chunk, int position_base,
                                   int rows) {
  const int first = rows > 128 ? rows - 128 : 0;
  const int row = first + static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int slot = (position_base + row) % 128;
  reinterpret_cast<uint4*>(state + static_cast<std::size_t>(slot) * 512)[threadIdx.x] =
      reinterpret_cast<const uint4*>(chunk + static_cast<std::size_t>(row) * 512)[threadIdx.x];
}

}  // namespace

// ============================================================ entry points

// HC coefficients for M rows: state bf16 [M][4][4096], linear = F.linear(flat,
// hc_fn) fp32 [M][24], pre/post fp32 [M][4], comb fp32 [M][16]; rsqrt/mixes
// optional traces. (bw, by) = the square-mean reduction shape (see hc_coeff_rows).
extern "C" cudaError_t mirage_deepseek_v4_prefill_hc_coeff(
    const void* state, const void* linear, const void* hc_scale, const void* hc_base,
    void* pre, void* post, void* comb, void* rsqrt_out, void* mixes_out, int rows, int bw,
    int by, cudaStream_t stream) {
  if (rows <= 0) return cudaErrorInvalidValue;
  const auto* s = static_cast<const __nv_bfloat16*>(state);
  const auto* l = static_cast<const float*>(linear);
  const auto* sc = static_cast<const float*>(hc_scale);
  const auto* ba = static_cast<const float*>(hc_base);
  auto* pr = static_cast<float*>(pre);
  auto* po = static_cast<float*>(post);
  auto* co = static_cast<float*>(comb);
  auto* rs = static_cast<float*>(rsqrt_out);
  auto* mx = static_cast<float*>(mixes_out);
#define MIRAGE_HC(BW, BY) \
  if (bw == BW && by == BY) { \
    hc_coeff_rows<BW, BY><<<rows, BW * BY, 0, stream>>>(s, l, sc, ba, pr, po, co, rs, mx); \
    return cudaGetLastError(); \
  }
  MIRAGE_HC(256, 1)
#undef MIRAGE_HC
  return cudaErrorInvalidValue;
}

// y = attn_norm(hc_pre(state, pre)) for M rows: bf16 [M][4096], plus the
// act_quant FP8 [M][4096] and UE8M0 scales [M][32] of y.
// bw = lanes per row of the RMSNorm(4096) square sum (256: the decode twin and
// torch at M = 2..3; 512 would be torch at M = 1; 32: torch at M >= 16).
extern "C" cudaError_t mirage_deepseek_v4_prefill_hc_pre_norm_quant(
    const void* state, const void* pre, const void* gamma, void* output, void* fp8, void* scales,
    int rows, int bw, cudaStream_t stream) {
  if (rows <= 0) return cudaErrorInvalidValue;
  const auto* s = static_cast<const __nv_bfloat16*>(state);
  const auto* p = static_cast<const float*>(pre);
  const auto* g = static_cast<const __nv_bfloat16*>(gamma);
  auto* o = static_cast<__nv_bfloat16*>(output);
  auto* f = static_cast<std::uint8_t*>(fp8);
  auto* sc = static_cast<std::uint8_t*>(scales);
  if (bw != 256) return cudaErrorInvalidValue;
  hc_pre_norm_rows<256, 1><<<rows, 256, 0, stream>>>(s, p, g, o, f, sc, rows);
  return cudaGetLastError();
}

namespace {
template <int WIDTH, NormTail Tail>
cudaError_t launch_norm(const void* input, int input_stride, const void* gamma, void* output,
                        int output_stride, void* fp8, void* scales, const void* table,
                        const int* positions, int position_base, int position_step, int rows,
                        int bw, cudaStream_t stream) {
  const auto* in = static_cast<const __nv_bfloat16*>(input);
  const auto* g = static_cast<const __nv_bfloat16*>(gamma);
  auto* out = static_cast<__nv_bfloat16*>(output);
  auto* f = static_cast<std::uint8_t*>(fp8);
  auto* sc = static_cast<std::uint8_t*>(scales);
  const auto* t = static_cast<const float*>(table);
#define MIRAGE_NORM_CASE(BW)                                                                 \
  case BW:                                                                                   \
    if constexpr (WIDTH % (4 * BW) == 0) {                                                   \
      norm_rows<WIDTH, BW, Tail><<<(rows + 256 / BW - 1) / (256 / BW), 256, 0, stream>>>(   \
          in, input_stride, g, out, output_stride, f, sc, t, positions, position_base,       \
          position_step, rows);                                                              \
      return cudaGetLastError();                                                             \
    }                                                                                        \
    return cudaErrorInvalidValue;
  switch (bw) {
    MIRAGE_NORM_CASE(128)
    MIRAGE_NORM_CASE(256)
    default: return cudaErrorInvalidValue;
  }
#undef MIRAGE_NORM_CASE
}
}  // namespace

// q_norm (1024) + act_quant: q latent bf16 [M][1024] (row stride), FP8 + scales.
// bw = lanes per row (256: decode twin = torch M = 1; 32: torch M >= 16).
extern "C" cudaError_t mirage_deepseek_v4_prefill_q_norm_quant(
    const void* input, int input_stride, const void* gamma, void* output, void* fp8,
    void* scales, int rows, int bw, cudaStream_t stream) {
  return launch_norm<1024, NormTail::quant>(input, input_stride, gamma, output, 1024, fp8,
                                            scales, nullptr, nullptr, 0, 0, rows, bw, stream);
}

// kv_norm (512) + RoPE at position_base + row + 64-block fake quant of the
// first 448 columns: raw kv bf16 [M][512] (row stride) -> kv rows [M][512].
// bw = lanes per row (128: decode twin = torch M = 1; 32: torch M >= 16).
// rope_table null: base-10000 RoPE computed as the decode twin does (window layers).
extern "C" cudaError_t mirage_deepseek_v4_prefill_kv_norm_rope_quant(
    const void* input, int input_stride, const void* gamma, void* output, void* scales,
    const void* rope_table, int position_base, int rows, int bw, cudaStream_t stream) {
  return launch_norm<512, NormTail::kv_rope_fake_quant>(
      input, input_stride, gamma, output, 512, nullptr, scales, rope_table, nullptr,
      position_base, 1, rows, bw, stream);
}

// Window ring commit of a chunk's KV rows.
extern "C" cudaError_t mirage_deepseek_v4_prefill_commit_window(
    void* state, const void* chunk_rows, int position_base, int rows, cudaStream_t stream) {
  if (rows <= 0) return cudaErrorInvalidValue;
  commit_window_rows<<<rows < 128 ? rows : 128, 64, 0, stream>>>(
      static_cast<__nv_bfloat16*>(state), static_cast<const __nv_bfloat16*>(chunk_rows),
      position_base, rows);
  return cudaGetLastError();
}

// HC coefficients + hc_pre + RMSNorm(4096) + act_quant for M rows in one pass
// over the state (hc_coeff (256, 1) + hc_pre_norm_quant (256) fused, same bytes).
extern "C" cudaError_t mirage_deepseek_v4_prefill_hc_coeff_pre_norm_quant(
    const void* state, const void* linear, const void* hc_scale, const void* hc_base, void* pre,
    void* post, void* comb, const void* gamma, void* output, void* fp8, void* scales, int rows,
    cudaStream_t stream) {
  if (rows <= 0) return cudaErrorInvalidValue;
  hc_coeff_pre_norm_rows<<<rows, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(state), static_cast<const float*>(linear),
      static_cast<const float*>(hc_scale), static_cast<const float*>(hc_base), static_cast<float*>(pre),
      static_cast<float*>(post), static_cast<float*>(comb), static_cast<const __nv_bfloat16*>(gamma),
      static_cast<__nv_bfloat16*>(output), static_cast<std::uint8_t*>(fp8), static_cast<std::uint8_t*>(scales));
  return cudaGetLastError();
}
