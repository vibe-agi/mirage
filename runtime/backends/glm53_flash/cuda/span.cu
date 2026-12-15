// GLM-5.3-Flash multi-row ("span") kernels: R consecutive positions p0 .. p0 + R - 1 of one sequence in one step
// (prefill chunks and speculative verify). Every row has the single-row numerics of the matching kernel; rows that
// depend on earlier rows (KDA conv and recurrence, the indexer's causal token count) process them in order.
//
//   KDA rows             the sequence = the layer's pending rows (n_pend, accepted by the previous verify step but
//                        not yet folded into the state) followed by the R new rows. kda_conv_span: conv step of
//                        kda.cu over the sequence (post-conv output for every sequence row); kda_recurrent_span:
//                        the recurrent step over it (state in registers, outputs for the new rows). Both write the
//                        state after all rows (commit_all, prefill / decode) or after the pending rows only (verify:
//                        the new rows' inputs are stashed and replayed by the next step once accepted).
//   kda_stash            after a verify step: the first n_commit new rows' inputs become the pending rows
//   mhc_pre_norm_rows    mhc.cu mhc_pre_norm per row (grid rows)
//   indexer rows         per row: packed entry, the pools its position completes, its own top-k (tokens <= its
//                        position)
//   moe_prep / moe_*_rows  the union of the rows' routed experts (ascending id) + the shared expert; per slot the
//                        rows' routing weights (0 = not routed); gate/up for all rows of a slot, the weighted down
//   logits_summary_rows / advance_rows   per-row vocab-slice summaries and the forced / argmax next tokens
#include "mirage/backends/glm53_flash/pdl.cuh"
#include "mirage/backends/glm53_flash/kda.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace {

constexpr int kD = 128;
constexpr int kVTile = 32;
constexpr int kWarps = 4;

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// ------------------------------------------------------------------------------------------------ KDA conv
__global__ void kda_conv_span(const __nv_bfloat16* __restrict__ x_pend, const __nv_bfloat16* __restrict__ x_new,
                              const int* __restrict__ n_pend, int rows, int channels, __nv_bfloat16* __restrict__ state,
                              const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out, int commit_all,
                              const int* __restrict__ active) {
  glm53_pdl::wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  if (active) rows = min(rows, max(1, *active));  // a verify's rows past the drafter's cutoff: never accepted
  const int np = n_pend ? *n_pend : 0, total = np + rows;
  __nv_bfloat16* s = state + 4LL * c;
  // window sequence: s[1], s[2], s[3], the pending inputs, the new inputs
  __nv_bfloat16 win[3 + 32];
  win[0] = s[1]; win[1] = s[2]; win[2] = s[3];
  for (int t = 0; t < np; ++t) win[3 + t] = x_pend[static_cast<long long>(t) * channels + c];
  for (int t = 0; t < rows; ++t) win[3 + np + t] = x_new[static_cast<long long>(t) * channels + c];
  float wc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) wc[j] = __bfloat162float(w[4LL * c + j]);
  for (int t = 0; t < total; ++t) {
    float y = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) y = fmaf(wc[j], __bfloat162float(win[t + j]), y);
    const float yb = bf16r(y);
    out[static_cast<long long>(t) * channels + c] = __float2bfloat16_rn(yb * sigmoidf_(yb));
  }
  const int commit = commit_all ? total : np;
  if (commit > 0) {  // the window of sequence row commit - 1: win[commit - 1 .. commit + 2]
#pragma unroll
    for (int j = 0; j < 4; ++j) s[j] = win[commit - 1 + j];
  }
}

// ------------------------------------------------------------------------------------------------ KDA recurrence
// Grid (heads, d / 32), 128 threads; thread (warp w, lane l): v = 32 * blockIdx.y + l, k rows 32 w .. 32 w + 31.
// Sequence row t: q / k / v from qkv row t (the conv output, qkv_ld apart), f / b from the pending rows (t < np) or
// the new rows; outputs for the new rows (out row t - np).
__global__ void __launch_bounds__(kWarps * 32) kda_recurrent_span(
    const __nv_bfloat16* __restrict__ qkv, long long qkv_ld, int qkv_dim, const __nv_bfloat16* __restrict__ f_pend,
    const __nv_bfloat16* __restrict__ f_new, long long f_ld, const __nv_bfloat16* __restrict__ b_pend,
    const __nv_bfloat16* __restrict__ b_new, long long b_ld, const float* __restrict__ dt_bias,
    const float* __restrict__ a_log, float lower, float* __restrict__ state, __nv_bfloat16* __restrict__ out,
    long long out_ld, const int* __restrict__ n_pend, int rows, int commit_all, const int* __restrict__ active) {
  glm53_pdl::wait();
  if (active) rows = min(rows, max(1, *active));  // a verify's rows past the drafter's cutoff: never accepted
  __shared__ float qs[kD], ks[kD], decay[kD];
  __shared__ float red[kWarps][kVTile];
  __shared__ float norms[2];
  const int h = blockIdx.x;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int v = blockIdx.y * kVTile + lane;
  const int np = n_pend ? *n_pend : 0, total = np + rows;
  const int commit = commit_all ? total : np;
  float* S = state + static_cast<long long>(h) * kD * kD;
  float s[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) s[j] = S[(warp * 32 + j) * kD + v];
  const float rate = expf(a_log[h]);
  const float qscale = 1.0f / sqrtf(static_cast<float>(kD));
  for (int t = 0; t < total; ++t) {
    const __nv_bfloat16* q = qkv + t * qkv_ld + static_cast<long long>(h) * kD;
    const __nv_bfloat16* k = q + qkv_dim;
    const __nv_bfloat16* vv = q + 2LL * qkv_dim;
    const __nv_bfloat16* f = t < np ? f_pend + t * f_ld : f_new + (t - np) * f_ld;
    const __nv_bfloat16* b = t < np ? b_pend + t * b_ld : b_new + (t - np) * b_ld;
    if (warp < 2) {
      const __nv_bfloat16* src = warp == 0 ? q : k;
      float ss = 0.0f;
      for (int i = lane; i < kD; i += 32) { const float tt = __bfloat162float(src[i]); ss = fmaf(tt, tt, ss); }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffU, ss, off);
      if (lane == 0) norms[warp] = sqrtf(ss + 1e-6f);
    }
    for (int i = threadIdx.x; i < kD; i += blockDim.x) {
      const float g = lower * sigmoidf_(rate * (__bfloat162float(f[h * kD + i]) + dt_bias[h * kD + i]));
      decay[i] = expf(g);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kD; i += blockDim.x) {
      qs[i] = (__bfloat162float(q[i]) / norms[0]) * qscale;
      ks[i] = __bfloat162float(k[i]) / norms[1];
    }
    __syncthreads();
    const float beta = bf16r(sigmoidf_(__bfloat162float(b[h])));
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int kr = warp * 32 + j;
      s[j] = s[j] * decay[kr];
      m = fmaf(s[j], ks[kr], m);
    }
    red[warp][lane] = m;
    __syncthreads();
    m = ((red[0][lane] + red[1][lane]) + red[2][lane]) + red[3][lane];
    __syncthreads();
    const float delta = (__bfloat162float(vv[v]) - m) * beta;
    float o = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int kr = warp * 32 + j;
      s[j] = fmaf(ks[kr], delta, s[j]);
      o = fmaf(s[j], qs[kr], o);
    }
    red[warp][lane] = o;
    __syncthreads();
    o = ((red[0][lane] + red[1][lane]) + red[2][lane]) + red[3][lane];
    if (warp == 0 && t >= np) out[(t - np) * out_ld + static_cast<long long>(h) * kD + v] = __float2bfloat16_rn(o);
    __syncthreads();
    if (t + 1 == commit) {
#pragma unroll
      for (int j = 0; j < 32; ++j) S[(warp * 32 + j) * kD + v] = s[j];
    }
  }
}

// ------------------------------------------------------------------------------------------------ KDA chunk (Prefill #1)
// Register-resident bit-exact chunk conv: shift-register window w0..w3 over [*n_pend pending, rows new].
// Supports out_new == x_new in-place (each thread owns one channel c and reads x_new[t] before writing out_new[t]).
__global__ void __launch_bounds__(64) kda_conv_chunk(
    const __nv_bfloat16* __restrict__ x_pend, const __nv_bfloat16* __restrict__ x_new,
    const int* __restrict__ n_pend, int rows, int channels, __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out_pend,
    __nv_bfloat16* __restrict__ out_new) {
  glm53_pdl::wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  const int np = n_pend ? *n_pend : 0;
  __nv_bfloat16* s = state + 4LL * c;
  const float wc0 = __bfloat162float(w[4LL * c + 0]);
  const float wc1 = __bfloat162float(w[4LL * c + 1]);
  const float wc2 = __bfloat162float(w[4LL * c + 2]);
  const float wc3 = __bfloat162float(w[4LL * c + 3]);
  __nv_bfloat16 w0 = s[0], w1 = s[1], w2 = s[2], w3 = s[3];
  for (int t = 0; t < np; ++t) {
    w0 = w1; w1 = w2; w2 = w3;
    w3 = x_pend[static_cast<long long>(t) * channels + c];
    float y = 0.0f;
    y = fmaf(wc0, __bfloat162float(w0), y);
    y = fmaf(wc1, __bfloat162float(w1), y);
    y = fmaf(wc2, __bfloat162float(w2), y);
    y = fmaf(wc3, __bfloat162float(w3), y);
    const float yb = bf16r(y);
    out_pend[static_cast<long long>(t) * channels + c] = __float2bfloat16_rn(yb * sigmoidf_(yb));
  }
  for (int t = 0; t < rows; ++t) {
    w0 = w1; w1 = w2; w2 = w3;
    w3 = x_new[static_cast<long long>(t) * channels + c];
    float y = 0.0f;
    y = fmaf(wc0, __bfloat162float(w0), y);
    y = fmaf(wc1, __bfloat162float(w1), y);
    y = fmaf(wc2, __bfloat162float(w2), y);
    y = fmaf(wc3, __bfloat162float(w3), y);
    const float yb = bf16r(y);
    out_new[static_cast<long long>(t) * channels + c] = __float2bfloat16_rn(yb * sigmoidf_(yb));
  }
  if (np + rows > 0) {
    s[0] = w0; s[1] = w1; s[2] = w2; s[3] = w3;
  }
}

__device__ __forceinline__ void kda_prep_token(
    const __nv_bfloat16* __restrict__ qkv_pend, const __nv_bfloat16* __restrict__ qkv_new, long long qkv_ld,
    int qkv_dim, const __nv_bfloat16* __restrict__ f_pend, const __nv_bfloat16* __restrict__ f_new, long long f_ld,
    int h, int tid, int warp, int lane, int np, int t, float rate, float lower, float dtb,
    float norms_slot[2], float decay_slot[kD], float& qf, float& kf) {
  const __nv_bfloat16* q =
      (t < np ? qkv_pend + static_cast<long long>(t) * qkv_ld
              : qkv_new + static_cast<long long>(t - np) * qkv_ld) +
      static_cast<long long>(h) * kD;
  const __nv_bfloat16* k = q + qkv_dim;
  const __nv_bfloat16* f = t < np ? f_pend + static_cast<long long>(t) * f_ld
                                  : f_new + static_cast<long long>(t - np) * f_ld;
  if (warp < 2) {
    const __nv_bfloat16* src = warp == 0 ? q : k;
    float ss = 0.0f;
#pragma unroll
    for (int i = lane; i < kD; i += 32) {
      const float tt = __bfloat162float(src[i]);
      ss = fmaf(tt, tt, ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffU, ss, off);
    if (lane == 0) norms_slot[warp] = sqrtf(ss + 1e-6f);
  }
  const float g = lower * sigmoidf_(rate * (__bfloat162float(f[static_cast<long long>(h) * kD + tid]) + dtb));
  decay_slot[tid] = expf(g);
  qf = __bfloat162float(q[tid]);
  kf = __bfloat162float(k[tid]);
}

// Register-resident bit-exact chunk recurrence: keeps S [128][128] in s[32] across all np + rows tokens (1 load,
// 1 store per chunk), pipelines token t+1 norms/decay/loads with token t qs/ks preparation (3 syncs/token instead of
// 6), and preserves the exact FP32 instruction and reduction order of kda_recurrent_span.
__global__ void __launch_bounds__(kWarps * 32) kda_recurrent_chunk(
    const __nv_bfloat16* __restrict__ qkv_pend, const __nv_bfloat16* __restrict__ qkv_new, long long qkv_ld,
    int qkv_dim, const __nv_bfloat16* __restrict__ f_pend, const __nv_bfloat16* __restrict__ f_new, long long f_ld,
    const __nv_bfloat16* __restrict__ b_pend, const __nv_bfloat16* __restrict__ b_new, long long b_ld,
    const float* __restrict__ dt_bias, const float* __restrict__ a_log, float lower, float* __restrict__ state,
    __nv_bfloat16* __restrict__ out, long long out_ld, const int* __restrict__ n_pend, int rows) {
  glm53_pdl::wait();
  __shared__ float qs[2][kD], ks[2][kD], decay[2][kD];
  __shared__ float red_m[kWarps][kVTile];
  __shared__ float red_o[kWarps][kVTile];
  __shared__ float norms[2][2];
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid / 32, lane = tid % 32;
  const int v = blockIdx.y * kVTile + lane;
  const int np = n_pend ? *n_pend : 0;
  const int total = np + rows;
  float* S = state + static_cast<long long>(h) * kD * kD;
  float s[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) s[j] = S[(warp * 32 + j) * kD + v];
  const float rate = expf(a_log[h]);
  const float qscale = 1.0f / sqrtf(static_cast<float>(kD));
  const float dtb = dt_bias[static_cast<long long>(h) * kD + tid];

  float qf_cur = 0.0f, kf_cur = 0.0f;
  if (total > 0) {
    kda_prep_token(qkv_pend, qkv_new, qkv_ld, qkv_dim, f_pend, f_new, f_ld, h, tid, warp, lane, np, 0, rate, lower,
                   dtb, norms[0], decay[0], qf_cur, kf_cur);
    __syncthreads();
  }
  for (int t = 0; t < total; ++t) {
    const int cur = t & 1;
    const int nxt = cur ^ 1;
    qs[cur][tid] = (qf_cur / norms[cur][0]) * qscale;
    ks[cur][tid] = kf_cur / norms[cur][1];
    float qf_nxt = 0.0f, kf_nxt = 0.0f;
    if (t + 1 < total) {
      kda_prep_token(qkv_pend, qkv_new, qkv_ld, qkv_dim, f_pend, f_new, f_ld, h, tid, warp, lane, np, t + 1, rate,
                     lower, dtb, norms[nxt], decay[nxt], qf_nxt, kf_nxt);
    }
    __syncthreads();

    const __nv_bfloat16* q =
        (t < np ? qkv_pend + static_cast<long long>(t) * qkv_ld
                : qkv_new + static_cast<long long>(t - np) * qkv_ld) +
        static_cast<long long>(h) * kD;
    const __nv_bfloat16* vv = q + 2LL * qkv_dim;
    const __nv_bfloat16* b = t < np ? b_pend + static_cast<long long>(t) * b_ld
                                    : b_new + static_cast<long long>(t - np) * b_ld;
    const float beta = bf16r(sigmoidf_(__bfloat162float(b[h])));
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int kr = warp * 32 + j;
      s[j] = s[j] * decay[cur][kr];
      m = fmaf(s[j], ks[cur][kr], m);
    }
    red_m[warp][lane] = m;
    __syncthreads();
    m = ((red_m[0][lane] + red_m[1][lane]) + red_m[2][lane]) + red_m[3][lane];
    const float delta = (__bfloat162float(vv[v]) - m) * beta;
    float o = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int kr = warp * 32 + j;
      s[j] = fmaf(ks[cur][kr], delta, s[j]);
      o = fmaf(s[j], qs[cur][kr], o);
    }
    red_o[warp][lane] = o;
    __syncthreads();
    if (warp == 0 && t >= np) {
      const float ov = ((red_o[0][lane] + red_o[1][lane]) + red_o[2][lane]) + red_o[3][lane];
      out[static_cast<long long>(t - np) * out_ld + static_cast<long long>(h) * kD + v] = __float2bfloat16_rn(ov);
    }
    qf_cur = qf_nxt;
    kf_cur = kf_nxt;
  }
  if (total > 0) {
#pragma unroll
    for (int j = 0; j < 32; ++j) S[(warp * 32 + j) * kD + v] = s[j];
  }
}

// ------------------------------------------------------------------------------------------------ KDA stash
// buf: [layers][2][rmax][row_elems] BF16 (half 0 = pending rows, half 1 = new rows); rows < *n_commit copied
// new -> pending. Grid (ceil(row_elems / 2048), rmax, layers), 256 threads x 8 elements.
__global__ void kda_stash(__nv_bfloat16* __restrict__ buf, int rmax, int row_elems, const int* __restrict__ n_commit) {
  glm53_pdl::wait();
  const int r = blockIdx.y;
  if (r >= *n_commit) return;
  const long long layer = static_cast<long long>(blockIdx.z) * 2 * rmax * row_elems;
  const __nv_bfloat16* src = buf + layer + (static_cast<long long>(rmax) + r) * row_elems;
  __nv_bfloat16* dst = buf + layer + static_cast<long long>(r) * row_elems;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8; i < row_elems; i += gridDim.x * blockDim.x * 8) {
    if (i + 8 <= row_elems) *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(src + i);
    else for (int j = i; j < row_elems; ++j) dst[j] = src[j];
  }
}

// ------------------------------------------------------------------------------------------------ gated norm rows
__global__ void gated_rmsnorm_rows(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ gate,
                                   const __nv_bfloat16* __restrict__ weight, float eps, __nv_bfloat16* __restrict__ out,
                                   int heads, int rows) {
  glm53_pdl::wait();
  const int g = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (g >= heads * rows) return;
  const long long base = static_cast<long long>(g) * kD;  // row-major [rows][heads][128]
  float t[4], ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) { t[i] = __bfloat162float(x[base + lane + 32 * i]); ss = fmaf(t[i], t[i], ss); }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffU, ss, off);
  const float r = rsqrtf(ss / static_cast<float>(kD) + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane + 32 * i;
    const float y = __bfloat162float(weight[d]) * (t[i] * r);
    out[base + d] = __float2bfloat16_rn(y * sigmoidf_(__bfloat162float(gate[base + d])));
  }
}

// ------------------------------------------------------------------------------------ Wave 2: Chunk-32 WY Dual-TF32 KDA
constexpr int kWyChunk = 32;

__device__ __forceinline__ float warp_sum_(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
  return v;
}

__device__ __forceinline__ unsigned f32_to_tf32_rna(float x) {
  unsigned r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void split_tf32(float x, unsigned& hi, unsigned& lo) {
  hi = f32_to_tf32_rna(x);
  lo = f32_to_tf32_rna(x - __uint_as_float(hi));
}

__device__ __forceinline__ void mma_tf32(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 20-bit mantissa Dual-TF32 MMA: (ah + al) * (bh + bl) ~= ah*bh + ah*bl + al*bh -> ~1e-6 FP32 / ~3e-5 BF16 accuracy!
__device__ __forceinline__ void mma_dual_tf32(float (&d)[4], unsigned ah0, unsigned ah1, unsigned ah2, unsigned ah3,
                                              unsigned al0, unsigned al1, unsigned al2, unsigned al3, unsigned bh0,
                                              unsigned bh1, unsigned bl0, unsigned bl1) {
  mma_tf32(d, ah0, ah1, ah2, ah3, bh0, bh1);
  mma_tf32(d, ah0, ah1, ah2, ah3, bl0, bl1);
  mma_tf32(d, al0, al1, al2, al3, bh0, bh1);
}

// Lightweight bit-exact pending-row flush for WY KDA: immediately exits before touching state when *n_pend == 0.
__global__ void __launch_bounds__(kWarps * 32) kda_flush_pending(
    const __nv_bfloat16* __restrict__ qkv_pend, long long qkv_ld, int qkv_dim,
    const __nv_bfloat16* __restrict__ f_pend, long long f_ld, const __nv_bfloat16* __restrict__ b_pend, long long b_ld,
    const float* __restrict__ dt_bias, const float* __restrict__ a_log, float lower, float* __restrict__ state,
    const int* __restrict__ n_pend) {
  glm53_pdl::wait();
  const int np = n_pend ? *n_pend : 0;
  if (np <= 0) return;
  __shared__ float ks[kD], decay[kD];
  __shared__ float red_m[kWarps][kVTile];
  __shared__ float knorm_s;
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid / 32, lane = tid % 32;
  const int v = blockIdx.y * kVTile + lane;
  float* S = state + static_cast<long long>(h) * kD * kD;
  float s[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) s[j] = S[(warp * 32 + j) * kD + v];
  const float rate = expf(a_log[h]);
  const float dtb = dt_bias[static_cast<long long>(h) * kD + tid];
  for (int t = 0; t < np; ++t) {
    const __nv_bfloat16* q = qkv_pend + static_cast<long long>(t) * qkv_ld + static_cast<long long>(h) * kD;
    const __nv_bfloat16* k = q + qkv_dim;
    const __nv_bfloat16* vv = q + 2LL * qkv_dim;
    const __nv_bfloat16* f = f_pend + static_cast<long long>(t) * f_ld;
    const __nv_bfloat16* b = b_pend + static_cast<long long>(t) * b_ld;
    if (warp == 0) {
      float ss = 0.0f;
#pragma unroll
      for (int i = lane; i < kD; i += 32) {
        const float tt = __bfloat162float(k[i]);
        ss = fmaf(tt, tt, ss);
      }
      ss = warp_sum_(ss);
      if (lane == 0) knorm_s = sqrtf(ss + 1e-6f);
    }
    const float g = lower * sigmoidf_(rate * (__bfloat162float(f[static_cast<long long>(h) * kD + tid]) + dtb));
    decay[tid] = expf(g);
    const float kf = __bfloat162float(k[tid]);
    __syncthreads();
    ks[tid] = kf / knorm_s;
    __syncthreads();
    const float beta = bf16r(sigmoidf_(__bfloat162float(b[h])));
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int kr = warp * 32 + j;
      s[j] = s[j] * decay[kr];
      m = fmaf(s[j], ks[kr], m);
    }
    red_m[warp][lane] = m;
    __syncthreads();
    m = ((red_m[0][lane] + red_m[1][lane]) + red_m[2][lane]) + red_m[3][lane];
    const float delta = (__bfloat162float(vv[v]) - m) * beta;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int kr = warp * 32 + j;
      s[j] = fmaf(ks[kr], delta, s[j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < 32; ++j) S[(warp * 32 + j) * kD + v] = s[j];
}

// Step 1 of Chunk-32 WY KDA: prepare W, U, Q_inter, K_end, M, dec for all (head, chunk) in one launch.
// Grid: (heads, num_chunks), Block: 128 threads. Static SMEM: 36.5 KB (< 48 KB -> 2 CTAs/SM).
// Stores exact original BF16 q/k + FP32 inv-norms in SMEM so all dot products and transforms keep full FP32 precision.
__global__ void __launch_bounds__(128) kda_wy_prep(
    const __nv_bfloat16* __restrict__ qkv_new, long long qkv_ld, int heads, int qkv_dim,
    const __nv_bfloat16* __restrict__ f_new, long long f_ld, const __nv_bfloat16* __restrict__ b_new, long long b_ld,
    const float* __restrict__ dt_bias, const float* __restrict__ a_log, float lower, int rows,
    float* __restrict__ W_all, float* __restrict__ U_all, float* __restrict__ Q_all, float* __restrict__ K_all,
    float* __restrict__ M_all, float* __restrict__ dec_all) {
  glm53_pdl::wait();
  const int h = blockIdx.x;
  const int ch_id = blockIdx.y;
  const int t0 = ch_id * kWyChunk;
  const int C = min(kWyChunk, rows - t0);
  const int d = threadIdx.x;  // 0..127
  const int warp = d >> 5, lane = d & 31;
  const float rate = expf(a_log[h]);
  const float dt_d = dt_bias[static_cast<long long>(h) * kD + d];
  const float qscale = 1.0f / sqrtf(static_cast<float>(kD));

  __shared__ float G_s[kWyChunk * kD];            // 16 KB
  __shared__ __nv_bfloat16 q_raw[kWyChunk * kD];  //  8 KB (zero-loss BF16 inputs)
  __shared__ __nv_bfloat16 k_raw[kWyChunk * kD];  //  8 KB (zero-loss BF16 inputs)
  __shared__ float A_s[kWyChunk * kWyChunk];      //  4 KB
  __shared__ float beta_s[kWyChunk];
  __shared__ float q_inv[kWyChunk];
  __shared__ float k_inv[kWyChunk];
  __shared__ float red4[2][4];

  float bv[kWyChunk];
  float g_cum = 0.0f;
  for (int t = 0; t < C; ++t) {
    const __nv_bfloat16* qp = qkv_new + static_cast<long long>(t0 + t) * qkv_ld + static_cast<long long>(h) * kD;
    const __nv_bfloat16 q_bf = qp[d];
    const __nv_bfloat16 k_bf = qp[qkv_dim + d];
    const __nv_bfloat16 v_bf = qp[2LL * qkv_dim + d];
    q_raw[t * kD + d] = q_bf;
    k_raw[t * kD + d] = k_bf;
    const float qv = __bfloat162float(q_bf);
    const float kv = __bfloat162float(k_bf);
    const float vv = __bfloat162float(v_bf);
    const float qq = warp_sum_(qv * qv);
    const float kk = warp_sum_(kv * kv);
    if (lane == 0) {
      red4[0][warp] = qq;
      red4[1][warp] = kk;
    }
    __syncthreads();
    if (d == 0) {
      const float qs = (red4[0][0] + red4[0][1]) + (red4[0][2] + red4[0][3]);
      const float ks = (red4[1][0] + red4[1][1]) + (red4[1][2] + red4[1][3]);
      q_inv[t] = qscale / sqrtf(qs + 1e-6f);
      k_inv[t] = 1.0f / sqrtf(ks + 1e-6f);
    }
    const float fv = __bfloat162float(f_new[static_cast<long long>(t0 + t) * f_ld + static_cast<long long>(h) * kD + d]);
    const float g = lower * sigmoidf_(rate * (fv + dt_d));
    g_cum += g;
    G_s[t * kD + d] = g_cum;
    const float bt = bf16r(sigmoidf_(__bfloat162float(b_new[static_cast<long long>(t0 + t) * b_ld + h])));
    bv[t] = bt * vv;
    if (d == 0) beta_s[t] = bt;
    __syncthreads();
  }
  const float G_last = g_cum;
  const size_t ch_head = static_cast<size_t>(ch_id) * static_cast<size_t>(heads) + static_cast<size_t>(h);
  dec_all[ch_head * kD + d] = expf(G_last);

  float* M_out = M_all + ch_head * (kWyChunk * kWyChunk);
  for (int idx = d; idx < kWyChunk * kWyChunk; idx += 128) {
    M_out[idx] = 0.0f;
    A_s[idx] = 0.0f;
  }
  __syncthreads();

  const int total_pairs = C * (C + 1) / 2;
  for (int pid = warp; pid < total_pairs; pid += 4) {
    int i = static_cast<int>(floorf((sqrtf(8.0f * static_cast<float>(pid) + 1.0f) - 1.0f) * 0.5f));
    while ((i + 1) * (i + 2) / 2 <= pid) ++i;
    while (i * (i + 1) / 2 > pid) --i;
    const int j = pid - i * (i + 1) / 2;
    const float qi_s = q_inv[i], ki_s = k_inv[i], kj_s = k_inv[j];
    float dot_qk = 0.0f, dot_kk = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int col = lane + u * 32;
      const float dec = expf(G_s[i * kD + col] - G_s[j * kD + col]);
      const float kj = (__bfloat162float(k_raw[j * kD + col]) * kj_s) * dec;
      dot_qk = fmaf(__bfloat162float(q_raw[i * kD + col]) * qi_s, kj, dot_qk);
      if (i > j) dot_kk = fmaf(__bfloat162float(k_raw[i * kD + col]) * ki_s, kj, dot_kk);
    }
    dot_qk = warp_sum_(dot_qk);
    if (i > j) dot_kk = warp_sum_(dot_kk);
    if (lane == 0) {
      M_out[i * kWyChunk + j] = dot_qk;
      if (i > j) A_s[i * kWyChunk + j] = beta_s[i] * dot_kk;
    }
  }
  __syncthreads();

  // Exact race-free 1-warp forward solve T = (I + A)^{-1} for C <= 32.
  if (warp == 0) {
    for (int i = 0; i < C; ++i) {
      float val = 0.0f;
      if (lane < i) {
        for (int m = lane; m < i; ++m) val = fmaf(A_s[i * kWyChunk + m], A_s[m * kWyChunk + lane], val);
        val = -val;
      } else if (lane == i) {
        val = 1.0f;
      }
      __syncwarp();
      if (lane <= i) A_s[i * kWyChunk + lane] = val;
      __syncwarp();
    }
  }
  __syncthreads();

  float bk[kWyChunk];
  float* W_out = W_all + ch_head * (kWyChunk * kD);
  float* U_out = U_all + ch_head * (kWyChunk * kD);
  float* Q_out = Q_all + ch_head * (kWyChunk * kD);
  float* K_out = K_all + ch_head * (kWyChunk * kD);
  for (int t = 0; t < C; ++t) {
    const float gt = G_s[t * kD + d];
    const float e_gt = expf(gt);
    const float kv = __bfloat162float(k_raw[t * kD + d]) * k_inv[t];
    const float qv = __bfloat162float(q_raw[t * kD + d]) * q_inv[t];
    bk[t] = beta_s[t] * kv * e_gt;
    Q_out[t * kD + d] = qv * e_gt;
    K_out[t * kD + d] = kv * expf(G_last - gt);
  }
  for (int i = 0; i < C; ++i) {
    float sw = 0.0f, su = 0.0f;
    for (int j = 0; j <= i; ++j) {
      const float tij = A_s[i * kWyChunk + j];
      sw = fmaf(tij, bk[j], sw);
      su = fmaf(tij, bv[j], su);
    }
    W_out[i * kD + d] = sw;
    U_out[i * kD + d] = su;
  }
  for (int i = C; i < kWyChunk; ++i) {
    W_out[i * kD + d] = 0.0f;
    U_out[i * kD + d] = 0.0f;
    Q_out[i * kD + d] = 0.0f;
    K_out[i * kD + d] = 0.0f;
  }
}

// Step 2 of Chunk-32 WY KDA: SMEM-resident Dual-TF32 Tensor-Core scan across all chunks.
// Grid: (heads, 4), Block: 128 threads. Static SMEM: 45.0 KB (< 48 KB). Loads & stores S [128][32] ONCE.
__global__ void __launch_bounds__(128) kda_wy_scan_tf32(
    const float* __restrict__ W_all, const float* __restrict__ U_all, const float* __restrict__ Q_all,
    const float* __restrict__ K_all, const float* __restrict__ M_all, const float* __restrict__ dec_all,
    float* __restrict__ state, __nv_bfloat16* __restrict__ out, long long out_ld, int heads, int rows,
    int num_chunks) {
  glm53_pdl::wait();
  const int h = blockIdx.x;
  const int v0 = static_cast<int>(blockIdx.y) * 32;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int gr = lane >> 2, qd = lane & 3;
  const int wm = warp >> 1;          // 0..1 -> rows [wm*16 .. wm*16+15]
  const int wc0 = (warp & 1) * 16;   // 0 or 16
  const int wc1 = wc0 + 8;

  __shared__ float s_S[128][36];     // 18.4 KB
  __shared__ float s_mat[32][132];   // 16.9 KB (reused for W, Q_inter, K_end)
  __shared__ float s_U[32][36];      //  4.6 KB
  __shared__ float s_M[32][36];      //  4.6 KB
  __shared__ float s_dec[128];       //  0.5 KB

  float* S_glob = state + static_cast<long long>(h) * kD * kD;
  for (int i = tid; i < 128 * 8; i += 128) {
    const int kr = i >> 3, vc = (i & 7) << 2;
    const float4 v = *reinterpret_cast<const float4*>(&S_glob[kr * kD + v0 + vc]);
    s_S[kr][vc + 0] = v.x; s_S[kr][vc + 1] = v.y; s_S[kr][vc + 2] = v.z; s_S[kr][vc + 3] = v.w;
  }
  __syncthreads();

  auto stage_32x128 = [&](const float* src) {
    for (int i = tid; i < 32 * 32; i += 128) {
      const int r = i >> 5, c = (i & 31) << 2;
      const float4 v = *reinterpret_cast<const float4*>(&src[r * kD + c]);
      s_mat[r][c + 0] = v.x; s_mat[r][c + 1] = v.y; s_mat[r][c + 2] = v.z; s_mat[r][c + 3] = v.w;
    }
  };

  for (int ch = 0; ch < num_chunks; ++ch) {
    const size_t ch_head = static_cast<size_t>(ch) * static_cast<size_t>(heads) + static_cast<size_t>(h);
    const float* W_ptr = W_all + ch_head * (kWyChunk * kD);
    const float* U_ptr = U_all + ch_head * (kWyChunk * kD);
    const float* Q_ptr = Q_all + ch_head * (kWyChunk * kD);
    const float* K_ptr = K_all + ch_head * (kWyChunk * kD);
    const float* M_ptr = M_all + ch_head * (kWyChunk * kWyChunk);
    const float* dec_ptr = dec_all + ch_head * kD;

    // 1) s_U = U_in - W @ s_S
    stage_32x128(W_ptr);
    for (int i = tid; i < 32 * 8; i += 128) {
      const int r = i >> 3, c = (i & 7) << 2;
      const float4 u = *reinterpret_cast<const float4*>(&U_ptr[r * kD + v0 + c]);
      s_U[r][c + 0] = u.x; s_U[r][c + 1] = u.y; s_U[r][c + 2] = u.z; s_U[r][c + 3] = u.w;
    }
    __syncthreads();
    {
      float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
      for (int k = 0; k < 128; k += 8) {
        unsigned ah0, al0, ah1, al1, ah2, al2, ah3, al3;
        split_tf32(s_mat[wm * 16 + gr    ][k + qd    ], ah0, al0);
        split_tf32(s_mat[wm * 16 + gr + 8][k + qd    ], ah1, al1);
        split_tf32(s_mat[wm * 16 + gr    ][k + qd + 4], ah2, al2);
        split_tf32(s_mat[wm * 16 + gr + 8][k + qd + 4], ah3, al3);
        unsigned bh0, bl0, bh1, bl1;
        split_tf32(s_S[k + qd    ][wc0 + gr], bh0, bl0);
        split_tf32(s_S[k + qd + 4][wc0 + gr], bh1, bl1);
        mma_dual_tf32(d0, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
        split_tf32(s_S[k + qd    ][wc1 + gr], bh0, bl0);
        split_tf32(s_S[k + qd + 4][wc1 + gr], bh1, bl1);
        mma_dual_tf32(d1, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
      }
      s_U[wm * 16 + gr    ][wc0 + 2 * qd    ] -= d0[0];
      s_U[wm * 16 + gr    ][wc0 + 2 * qd + 1] -= d0[1];
      s_U[wm * 16 + gr + 8][wc0 + 2 * qd    ] -= d0[2];
      s_U[wm * 16 + gr + 8][wc0 + 2 * qd + 1] -= d0[3];
      s_U[wm * 16 + gr    ][wc1 + 2 * qd    ] -= d1[0];
      s_U[wm * 16 + gr    ][wc1 + 2 * qd + 1] -= d1[1];
      s_U[wm * 16 + gr + 8][wc1 + 2 * qd    ] -= d1[2];
      s_U[wm * 16 + gr + 8][wc1 + 2 * qd + 1] -= d1[3];
    }
    __syncthreads();

    // 2) O = Q_inter @ s_S + M @ s_U -> store BF16 directly to out
    stage_32x128(Q_ptr);
    for (int i = tid; i < 32 * 8; i += 128) {
      const int r = i >> 3, c = (i & 7) << 2;
      const float4 mv = *reinterpret_cast<const float4*>(&M_ptr[r * kWyChunk + c]);
      s_M[r][c + 0] = mv.x; s_M[r][c + 1] = mv.y; s_M[r][c + 2] = mv.z; s_M[r][c + 3] = mv.w;
    }
    s_dec[tid] = dec_ptr[tid];
    __syncthreads();
    {
      float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
      for (int k = 0; k < 128; k += 8) {
        unsigned ah0, al0, ah1, al1, ah2, al2, ah3, al3;
        split_tf32(s_mat[wm * 16 + gr    ][k + qd    ], ah0, al0);
        split_tf32(s_mat[wm * 16 + gr + 8][k + qd    ], ah1, al1);
        split_tf32(s_mat[wm * 16 + gr    ][k + qd + 4], ah2, al2);
        split_tf32(s_mat[wm * 16 + gr + 8][k + qd + 4], ah3, al3);
        unsigned bh0, bl0, bh1, bl1;
        split_tf32(s_S[k + qd    ][wc0 + gr], bh0, bl0);
        split_tf32(s_S[k + qd + 4][wc0 + gr], bh1, bl1);
        mma_dual_tf32(d0, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
        split_tf32(s_S[k + qd    ][wc1 + gr], bh0, bl0);
        split_tf32(s_S[k + qd + 4][wc1 + gr], bh1, bl1);
        mma_dual_tf32(d1, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
      }
#pragma unroll
      for (int k = 0; k < 32; k += 8) {
        unsigned ah0, al0, ah1, al1, ah2, al2, ah3, al3;
        split_tf32(s_M[wm * 16 + gr    ][k + qd    ], ah0, al0);
        split_tf32(s_M[wm * 16 + gr + 8][k + qd    ], ah1, al1);
        split_tf32(s_M[wm * 16 + gr    ][k + qd + 4], ah2, al2);
        split_tf32(s_M[wm * 16 + gr + 8][k + qd + 4], ah3, al3);
        unsigned bh0, bl0, bh1, bl1;
        split_tf32(s_U[k + qd    ][wc0 + gr], bh0, bl0);
        split_tf32(s_U[k + qd + 4][wc0 + gr], bh1, bl1);
        mma_dual_tf32(d0, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
        split_tf32(s_U[k + qd    ][wc1 + gr], bh0, bl0);
        split_tf32(s_U[k + qd + 4][wc1 + gr], bh1, bl1);
        mma_dual_tf32(d1, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
      }
      const int t_base = ch * kWyChunk;
      const int r0 = t_base + wm * 16 + gr;
      const int r1 = r0 + 8;
      if (r0 < rows) {
        __nv_bfloat16* o0 = out + static_cast<long long>(r0) * out_ld + static_cast<long long>(h) * kD + v0;
        o0[wc0 + 2 * qd    ] = __float2bfloat16_rn(d0[0]);
        o0[wc0 + 2 * qd + 1] = __float2bfloat16_rn(d0[1]);
        o0[wc1 + 2 * qd    ] = __float2bfloat16_rn(d1[0]);
        o0[wc1 + 2 * qd + 1] = __float2bfloat16_rn(d1[1]);
      }
      if (r1 < rows) {
        __nv_bfloat16* o1 = out + static_cast<long long>(r1) * out_ld + static_cast<long long>(h) * kD + v0;
        o1[wc0 + 2 * qd    ] = __float2bfloat16_rn(d0[2]);
        o1[wc0 + 2 * qd + 1] = __float2bfloat16_rn(d0[3]);
        o1[wc1 + 2 * qd    ] = __float2bfloat16_rn(d1[2]);
        o1[wc1 + 2 * qd + 1] = __float2bfloat16_rn(d1[3]);
      }
    }
    __syncthreads();

    // 3) s_S = diag(s_dec) * s_S + K_end^T @ s_U
    stage_32x128(K_ptr);
    __syncthreads();
#pragma unroll
    for (int sub_m = 0; sub_m < 2; ++sub_m) {
      const int m0 = warp * 32 + sub_m * 16;
      const float dec0 = s_dec[m0 + gr];
      const float dec1 = s_dec[m0 + gr + 8];
      float ds[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int cn = nt * 8;
        ds[nt][0] = s_S[m0 + gr    ][cn + 2 * qd    ] * dec0;
        ds[nt][1] = s_S[m0 + gr    ][cn + 2 * qd + 1] * dec0;
        ds[nt][2] = s_S[m0 + gr + 8][cn + 2 * qd    ] * dec1;
        ds[nt][3] = s_S[m0 + gr + 8][cn + 2 * qd + 1] * dec1;
      }
#pragma unroll
      for (int t = 0; t < 32; t += 8) {
        unsigned ah0, al0, ah1, al1, ah2, al2, ah3, al3;
        split_tf32(s_mat[t + qd    ][m0 + gr    ], ah0, al0);
        split_tf32(s_mat[t + qd    ][m0 + gr + 8], ah1, al1);
        split_tf32(s_mat[t + qd + 4][m0 + gr    ], ah2, al2);
        split_tf32(s_mat[t + qd + 4][m0 + gr + 8], ah3, al3);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int cn = nt * 8;
          unsigned bh0, bl0, bh1, bl1;
          split_tf32(s_U[t + qd    ][cn + gr], bh0, bl0);
          split_tf32(s_U[t + qd + 4][cn + gr], bh1, bl1);
          mma_dual_tf32(ds[nt], ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int cn = nt * 8;
        s_S[m0 + gr    ][cn + 2 * qd    ] = ds[nt][0];
        s_S[m0 + gr    ][cn + 2 * qd + 1] = ds[nt][1];
        s_S[m0 + gr + 8][cn + 2 * qd    ] = ds[nt][2];
        s_S[m0 + gr + 8][cn + 2 * qd + 1] = ds[nt][3];
      }
    }
    __syncthreads();
  }

  for (int i = tid; i < 128 * 8; i += 128) {
    const int kr = i >> 3, vc = (i & 7) << 2;
    *reinterpret_cast<float4*>(&S_glob[kr * kD + v0 + vc]) =
        make_float4(s_S[kr][vc + 0], s_S[kr][vc + 1], s_S[kr][vc + 2], s_S[kr][vc + 3]);
  }
}

}  // namespace

extern "C" {
cudaError_t mirage_glm53_kda_conv_span(const void* x_pend, const void* x_new, const int* n_pend, int rows,
                                       int channels, void* state, const void* weight, void* out, int commit_all,
                                       const int* active, cudaStream_t s) {
  if (rows <= 0 || rows > 16 || channels <= 0 || (active && commit_all)) return cudaErrorInvalidValue;
  glm53_pdl::launch(kda_conv_span, (channels + 255) / 256, 256, 0, s, 
      static_cast<const __nv_bfloat16*>(x_pend), static_cast<const __nv_bfloat16*>(x_new), n_pend, rows, channels,
      static_cast<__nv_bfloat16*>(state), static_cast<const __nv_bfloat16*>(weight), static_cast<__nv_bfloat16*>(out),
      commit_all, active);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_kda_recurrent_span(const void* qkv, long long qkv_ld, int heads, const void* f_pend,
                                            const void* f_new, long long f_ld, const void* b_pend, const void* b_new,
                                            long long b_ld, const float* dt_bias, const float* a_log, float lower,
                                            float* state, void* out, long long out_ld, const int* n_pend, int rows,
                                            int commit_all, const int* active, cudaStream_t s) {
  if (heads <= 0 || rows <= 0 || rows > 16 || (active && commit_all)) return cudaErrorInvalidValue;
  glm53_pdl::launch(kda_recurrent_span, dim3(heads, kD / kVTile), kWarps * 32, 0, s, 
      static_cast<const __nv_bfloat16*>(qkv), qkv_ld, heads * kD, static_cast<const __nv_bfloat16*>(f_pend),
      static_cast<const __nv_bfloat16*>(f_new), f_ld, static_cast<const __nv_bfloat16*>(b_pend),
      static_cast<const __nv_bfloat16*>(b_new), b_ld, dt_bias, a_log, lower, state, static_cast<__nv_bfloat16*>(out),
      out_ld, n_pend, rows, commit_all, active);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_kda_stash(void* buf, int layers, int rmax, int row_elems, const int* n_commit,
                                   cudaStream_t s) {
  if (layers <= 0 || rmax <= 0 || rmax > 16 || row_elems <= 0 || row_elems % 8 != 0) return cudaErrorInvalidValue;
  glm53_pdl::launch(kda_stash, dim3((row_elems + 2047) / 2048, rmax, layers), 256, 0, s, static_cast<__nv_bfloat16*>(buf), rmax,
                                                                         row_elems, n_commit);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_gated_rmsnorm_rows(const void* x, const void* gate, const void* weight, float eps, void* out,
                                            int heads, int rows, cudaStream_t s) {
  if (heads <= 0 || rows <= 0) return cudaErrorInvalidValue;
  const unsigned ctas = static_cast<unsigned>((static_cast<long long>(heads) * rows * 32 + 127) / 128);
  glm53_pdl::launch(gated_rmsnorm_rows, ctas, 128, 0, s,
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(gate),
      static_cast<const __nv_bfloat16*>(weight), eps, static_cast<__nv_bfloat16*>(out), heads, rows);
  return cudaGetLastError();
}
cudaError_t mirage_glm53_kda_conv_chunk(const void* x_pend, const void* x_new, const int* n_pend, int rows,
                                        int channels, void* state, const void* weight, void* out_pend, void* out_new,
                                        cudaStream_t s) {
  if (rows <= 0 || channels <= 0) return cudaErrorInvalidValue;
  glm53_pdl::launch(kda_conv_chunk, (channels + 63) / 64, 64, 0, s,
      static_cast<const __nv_bfloat16*>(x_pend), static_cast<const __nv_bfloat16*>(x_new), n_pend, rows, channels,
      static_cast<__nv_bfloat16*>(state), static_cast<const __nv_bfloat16*>(weight),
      static_cast<__nv_bfloat16*>(out_pend), static_cast<__nv_bfloat16*>(out_new));
  return cudaGetLastError();
}
cudaError_t mirage_glm53_kda_recurrent_chunk(const void* qkv_pend, const void* qkv_new, long long qkv_ld, int heads,
                                             const void* f_pend, const void* f_new, long long f_ld,
                                             const void* b_pend, const void* b_new, long long b_ld,
                                             const float* dt_bias, const float* a_log, float lower, float* state,
                                             void* out, long long out_ld, const int* n_pend, int rows,
                                             cudaStream_t s) {
  if (heads <= 0 || rows <= 0) return cudaErrorInvalidValue;
  glm53_pdl::launch(kda_recurrent_chunk, dim3(heads, kD / kVTile), kWarps * 32, 0, s,
      static_cast<const __nv_bfloat16*>(qkv_pend), static_cast<const __nv_bfloat16*>(qkv_new), qkv_ld, heads * kD,
      static_cast<const __nv_bfloat16*>(f_pend), static_cast<const __nv_bfloat16*>(f_new), f_ld,
      static_cast<const __nv_bfloat16*>(b_pend), static_cast<const __nv_bfloat16*>(b_new), b_ld, dt_bias, a_log,
      lower, state, static_cast<__nv_bfloat16*>(out), out_ld, n_pend, rows);
  return cudaGetLastError();
}
size_t mirage_glm53_kda_wy_workspace_bytes(int heads, int rows) {
  if (heads <= 0 || rows <= 0) return 0;
  const size_t nch = static_cast<size_t>((rows + kWyChunk - 1) / kWyChunk);
  const size_t ch_heads = nch * static_cast<size_t>(heads);
  const auto align256 = [](size_t b) { return (b + 255ULL) & ~size_t(255); };
  const size_t mat_b = align256(ch_heads * static_cast<size_t>(kWyChunk) * kD * sizeof(float));
  const size_t m_b = align256(ch_heads * static_cast<size_t>(kWyChunk) * kWyChunk * sizeof(float));
  const size_t dec_b = align256(ch_heads * kD * sizeof(float));
  return 4ULL * mat_b + m_b + dec_b;
}
cudaError_t mirage_glm53_kda_recurrent_wy(const void* qkv_pend, const void* qkv_new, long long qkv_ld, int heads,
                                          const void* f_pend, const void* f_new, long long f_ld,
                                          const void* b_pend, const void* b_new, long long b_ld,
                                          const float* dt_bias, const float* a_log, float lower, float* state,
                                          void* out, long long out_ld, const int* n_pend, int rows,
                                          void* ws, size_t ws_bytes, cudaStream_t s) {
  if (heads <= 0 || rows <= 0 || !ws) return cudaErrorInvalidValue;
  const size_t need = mirage_glm53_kda_wy_workspace_bytes(heads, rows);
  if (ws_bytes < need || reinterpret_cast<std::uintptr_t>(ws) % 16 != 0) return cudaErrorInvalidValue;
  if (n_pend != nullptr) {
    glm53_pdl::launch(kda_flush_pending, dim3(heads, kD / kVTile), kWarps * 32, 0, s,
        static_cast<const __nv_bfloat16*>(qkv_pend), qkv_ld, heads * kD,
        static_cast<const __nv_bfloat16*>(f_pend), f_ld, static_cast<const __nv_bfloat16*>(b_pend), b_ld,
        dt_bias, a_log, lower, state, n_pend);
  }
  const int num_chunks = (rows + kWyChunk - 1) / kWyChunk;
  const size_t ch_heads = static_cast<size_t>(num_chunks) * static_cast<size_t>(heads);
  const auto align256 = [](size_t b) { return (b + 255ULL) & ~size_t(255); };
  const size_t mat_b = align256(ch_heads * static_cast<size_t>(kWyChunk) * kD * sizeof(float));
  const size_t m_b = align256(ch_heads * static_cast<size_t>(kWyChunk) * kWyChunk * sizeof(float));
  auto* base = static_cast<char*>(ws);
  auto* W_all = reinterpret_cast<float*>(base);
  auto* U_all = reinterpret_cast<float*>(base + mat_b);
  auto* Q_all = reinterpret_cast<float*>(base + 2ULL * mat_b);
  auto* K_all = reinterpret_cast<float*>(base + 3ULL * mat_b);
  auto* M_all = reinterpret_cast<float*>(base + 4ULL * mat_b);
  auto* dec_all = reinterpret_cast<float*>(base + 4ULL * mat_b + m_b);
  glm53_pdl::launch(kda_wy_prep, dim3(heads, num_chunks), 128, 0, s,
      static_cast<const __nv_bfloat16*>(qkv_new), qkv_ld, heads, heads * kD,
      static_cast<const __nv_bfloat16*>(f_new), f_ld, static_cast<const __nv_bfloat16*>(b_new), b_ld,
      dt_bias, a_log, lower, rows, W_all, U_all, Q_all, K_all, M_all, dec_all);
  glm53_pdl::launch(kda_wy_scan_tf32, dim3(heads, kD / 32), 128, 0, s,
      W_all, U_all, Q_all, K_all, M_all, dec_all, state, static_cast<__nv_bfloat16*>(out), out_ld, heads, rows,
      num_chunks);
  return cudaGetLastError();
}
}
