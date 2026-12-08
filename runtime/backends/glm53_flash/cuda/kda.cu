// GLM-5.3-Flash KDA (Kimi delta attention) decode step, one token, per the official decode path of
// Glm5NextTextLinearAttention.forward (Transformers 5.20.2, seq_len == 1 with a cache):
//
//   conv step   (causal_conv1d_update, activation silu): per channel c of the concatenated q | k | v projections,
//               window = [state[c][1], state[c][2], state[c][3], x[c]] (BF16), state[c] <- window,
//               y = bf16(sum_j w[c][j] * window[j])  (FP32 sum),  out[c] = bf16(silu(y))
//   recurrent   (recurrent_kimi_delta_attention, use_qk_l2norm_in_kernel): per head, FP32
//               q, k <- x / sqrt(sum x^2 + 1e-6); q *= 1 / sqrt(d)
//               g[k] = lower * sigmoid(exp(A_log[h]) * (f[k] + dt_bias[k]))   (Glm5NextTextForgetGate, safe bound)
//               beta = float(bf16(sigmoid(b[h])))                              (sigmoid of the BF16 projection)
//               S[k][v] *= exp(g[k]); m[v] = sum_k S[k][v] k[k]; delta[v] = (v[v] - m[v]) * beta
//               S[k][v] += k[k] delta[v]; o[v] = sum_k S[k][v] q[k];  out = bf16(o)
//   gated norm  (Glm5NextTextRMSNormGated): y = x * rsqrt(mean(x^2) + eps) (FP32), y *= float(weight),
//               y *= sigmoid(float(gate)); out = bf16(y)
//
// The per-head state S is FP32 [heads][d][d] (k-major: S[h][k][v]), updated in place. d = 128. Reductions over k
// and over the head dimension use this kernel's order (tolerance-gated against the official functions).
#include "mirage/backends/glm53_flash/pdl.cuh"
#include "mirage/backends/glm53_flash/kda.h"

#include <cuda_bf16.h>

namespace {

constexpr int kD = 128;       // head dim (k and v)
constexpr int kVTile = 32;    // v columns per CTA
constexpr int kWarps = 4;     // warps per CTA: each owns 32 k rows

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__global__ void conv_step(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ state,
                          const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out, int channels) {
  glm53_pdl::wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  __nv_bfloat16* s = state + 4LL * c;
  const __nv_bfloat16 win[4] = {s[1], s[2], s[3], x[c]};
  float y = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) y = fmaf(__bfloat162float(w[4LL * c + j]), __bfloat162float(win[j]), y);
#pragma unroll
  for (int j = 0; j < 4; ++j) s[j] = win[j];
  const float yb = bf16r(y);
  out[c] = __float2bfloat16_rn(yb * sigmoidf_(yb));
}

// Sum over the 128 lanes of a CTA's 4 warps (each lane holds one partial for its v column): returns the total for
// the caller's v column in every warp.
__device__ __forceinline__ float sum_over_warps(float v, float (*red)[kVTile]) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  red[warp][lane] = v;
  __syncthreads();
  const float t = ((red[0][lane] + red[1][lane]) + red[2][lane]) + red[3][lane];
  __syncthreads();
  return t;
}

// Grid (heads, d / 32). Thread (warp w, lane l): v = 32 * blockIdx.y + l, k rows 32 w .. 32 w + 31.
__global__ void __launch_bounds__(kWarps * 32) recurrent_step(const __nv_bfloat16* __restrict__ qkv, int qkv_dim,
                                                              const __nv_bfloat16* __restrict__ f,
                                                              const __nv_bfloat16* __restrict__ b,
                                                              const float* __restrict__ dt_bias,
                                                              const float* __restrict__ a_log, float lower,
                                                              float* __restrict__ state,
                                                              __nv_bfloat16* __restrict__ out) {
  glm53_pdl::wait();
  __shared__ float qs[kD], ks[kD], decay[kD];
  __shared__ float red[kWarps][kVTile];
  __shared__ float norms[2];
  const int h = blockIdx.x;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int v = blockIdx.y * kVTile + lane;
  const __nv_bfloat16* q = qkv + static_cast<long long>(h) * kD;
  const __nv_bfloat16* k = qkv + qkv_dim + static_cast<long long>(h) * kD;
  const __nv_bfloat16* vv = qkv + 2LL * qkv_dim + static_cast<long long>(h) * kD;
  // l2 norms of q and k (warp 0: q, warp 1: k), the decay of every k row
  if (warp < 2) {
    const __nv_bfloat16* src = warp == 0 ? q : k;
    float ss = 0.0f;
    for (int i = lane; i < kD; i += 32) { const float t = __bfloat162float(src[i]); ss = fmaf(t, t, ss); }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffU, ss, off);
    if (lane == 0) norms[warp] = sqrtf(ss + 1e-6f);
  }
  const float rate = expf(a_log[h]);
  for (int i = threadIdx.x; i < kD; i += blockDim.x) {
    const float g = lower * sigmoidf_(rate * (__bfloat162float(f[h * kD + i]) + dt_bias[h * kD + i]));
    decay[i] = expf(g);
  }
  __syncthreads();
  const float qscale = 1.0f / sqrtf(static_cast<float>(kD));
  for (int i = threadIdx.x; i < kD; i += blockDim.x) {
    qs[i] = (__bfloat162float(q[i]) / norms[0]) * qscale;
    ks[i] = __bfloat162float(k[i]) / norms[1];
  }
  __syncthreads();
  const float beta = bf16r(sigmoidf_(__bfloat162float(b[h])));
  float* S = state + static_cast<long long>(h) * kD * kD;
  float s[32];
  float m = 0.0f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const int kr = warp * 32 + j;
    s[j] = S[kr * kD + v] * decay[kr];
    m = fmaf(s[j], ks[kr], m);
  }
  m = sum_over_warps(m, red);
  const float delta = (__bfloat162float(vv[v]) - m) * beta;
  float o = 0.0f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const int kr = warp * 32 + j;
    s[j] = fmaf(ks[kr], delta, s[j]);
    S[kr * kD + v] = s[j];
    o = fmaf(s[j], qs[kr], o);
  }
  o = sum_over_warps(o, red);
  if (warp == 0) out[static_cast<long long>(h) * kD + v] = __float2bfloat16_rn(o);
}

// One warp per head.
__global__ void gated_rmsnorm(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ gate,
                              const __nv_bfloat16* __restrict__ weight, float eps, __nv_bfloat16* __restrict__ out,
                              int heads) {
  glm53_pdl::wait();
  const int h = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (h >= heads) return;
  float t[4], ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) { t[i] = __bfloat162float(x[h * kD + lane + 32 * i]); ss = fmaf(t[i], t[i], ss); }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffU, ss, off);
  const float r = rsqrtf(ss / static_cast<float>(kD) + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane + 32 * i;
    const float y = __bfloat162float(weight[d]) * (t[i] * r);
    out[h * kD + d] = __float2bfloat16_rn(y * sigmoidf_(__bfloat162float(gate[h * kD + d])));
  }
}

}  // namespace

extern "C" cudaError_t mirage_glm53_kda_conv_step(const void* x, void* state, const void* weight, void* out,
                                                  int channels, cudaStream_t stream) {
  if (channels <= 0) return cudaErrorInvalidValue;
  glm53_pdl::launch(conv_step, (channels + 255) / 256, 256, 0, stream, static_cast<const __nv_bfloat16*>(x),
                                                        static_cast<__nv_bfloat16*>(state),
                                                        static_cast<const __nv_bfloat16*>(weight),
                                                        static_cast<__nv_bfloat16*>(out), channels);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_kda_recurrent_step(const void* qkv, int heads, const void* f, const void* b,
                                                       const float* dt_bias, const float* a_log, float lower,
                                                       float* state, void* out, cudaStream_t stream) {
  if (heads <= 0) return cudaErrorInvalidValue;
  glm53_pdl::launch(recurrent_step, dim3(heads, kD / kVTile), kWarps * 32, 0, stream, 
      static_cast<const __nv_bfloat16*>(qkv), heads * kD, static_cast<const __nv_bfloat16*>(f),
      static_cast<const __nv_bfloat16*>(b), dt_bias, a_log, lower, state, static_cast<__nv_bfloat16*>(out));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_gated_rmsnorm(const void* x, const void* gate, const void* weight, float eps,
                                                  void* out, int heads, cudaStream_t stream) {
  if (heads <= 0) return cudaErrorInvalidValue;
  glm53_pdl::launch(gated_rmsnorm, (heads * 32 + 127) / 128, 128, 0, stream, static_cast<const __nv_bfloat16*>(x),
                                                              static_cast<const __nv_bfloat16*>(gate),
                                                              static_cast<const __nv_bfloat16*>(weight), eps,
                                                              static_cast<__nv_bfloat16*>(out), heads);
  return cudaGetLastError();
}
