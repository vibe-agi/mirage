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
  glm53_pdl::launch(gated_rmsnorm_rows, (heads * rows * 32 + 127) / 128, 128, 0, s, 
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(gate),
      static_cast<const __nv_bfloat16*>(weight), eps, static_cast<__nv_bfloat16*>(out), heads, rows);
  return cudaGetLastError();
}
}
