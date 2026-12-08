// GLM-5.3-Flash per-row glue kernels (Transformers 5.20.2 glm5_next semantics):
//
//   rmsnorm      Glm5NextTextRMSNorm: y = weight * bf16(x * rsqrt(mean(x^2) + eps))   (FP32 inside; the official
//                module casts the normalized FP32 value to the input dtype, then multiplies the BF16 weight in BF16)
//   layernorm    nn.LayerNorm(eps) on BF16 input, BF16 weight / bias: FP32 mean / biased variance inside,
//                y = bf16((x - mean) * rsqrt(var + eps) * weight + bias)
//   router       Glm5NextTextTopkRouter (n_group 1, noaux_tc): scores = sigmoid(logits) (FP32),
//                choice = scores + correction bias; the top_k largest choices (ties: lower expert index),
//                weights = scores[top] / (sum + 1e-20) * routed_scaling_factor
//   swiglu       Glm5NextTextMLP / experts: g = min(gate, limit), u = clamp(up, -limit, limit) (BF16 inputs),
//                out = bf16(bf16(silu(g)) * u)
#include "mirage/backends/glm53_flash/pdl.cuh"
#include "mirage/backends/glm53_flash/glue.h"

#include <cuda_bf16.h>

namespace {

__device__ __forceinline__ float block_sum256(float v, float* red) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    float t = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffU, t, off);
    if (threadIdx.x == 0) red[0] = t;
  }
  __syncthreads();
  return red[0];
}

__global__ void rmsnorm(const __nv_bfloat16* __restrict__ x, long long ldx, const __nv_bfloat16* __restrict__ w,
                        int n, float eps, __nv_bfloat16* __restrict__ y, long long ldy) {
  glm53_pdl::wait();
  __shared__ float red[32];
  const __nv_bfloat16* xr = x + blockIdx.x * ldx;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) { const float t = __bfloat162float(xr[i]); ss = fmaf(t, t, ss); }
  const float r = rsqrtf(block_sum256(ss, red) / static_cast<float>(n) + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float normed = __bfloat162float(__float2bfloat16_rn(__bfloat162float(xr[i]) * r));
    y[blockIdx.x * ldy + i] = __float2bfloat16_rn(__bfloat162float(w[i]) * normed);
  }
}

__global__ void layernorm(const __nv_bfloat16* __restrict__ x, long long ldx, const __nv_bfloat16* __restrict__ w,
                          const __nv_bfloat16* __restrict__ b, int n, float eps, __nv_bfloat16* __restrict__ y,
                          long long ldy) {
  glm53_pdl::wait();
  __shared__ float red[32];
  const __nv_bfloat16* xr = x + blockIdx.x * ldx;
  float s = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) s += __bfloat162float(xr[i]);
  const float mean = block_sum256(s, red) / static_cast<float>(n);
  float v = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) { const float d = __bfloat162float(xr[i]) - mean; v = fmaf(d, d, v); }
  const float r = rsqrtf(block_sum256(v, red) / static_cast<float>(n) + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    y[blockIdx.x * ldy + i] =
        __float2bfloat16_rn(fmaf((__bfloat162float(xr[i]) - mean) * r, __bfloat162float(w[i]), __bfloat162float(b[i])));
}

// One warp routes one row; experts <= 512; top_k <= 16.
__device__ __forceinline__ void route_row(const float* __restrict__ logits, const float* __restrict__ bias, int experts,
                                          int top_k, float scale, int* __restrict__ index, float* __restrict__ weight,
                                          int row) {
  const int lane = threadIdx.x % 32;
  const float* l = logits + static_cast<long long>(row) * experts;
  constexpr int kPer = 16;  // experts per lane (<= 512 / 32)
  float sc[kPer], ch[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int e = lane + 32 * j;
    sc[j] = e < experts ? 1.0f / (1.0f + expf(-l[e])) : 0.0f;
    ch[j] = e < experts ? sc[j] + bias[e] : -INFINITY;
  }
  float picked_w[16];
  int picked_e[16];
  for (int t = 0; t < top_k; ++t) {
    // lane-local best (largest choice, then lowest expert index), then warp argmax with the same order
    float best = -INFINITY; int be = 0x7fffffff;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      const int e = lane + 32 * j;
      if (ch[j] > best || (ch[j] == best && e < be)) { best = ch[j]; be = e; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ob = __shfl_xor_sync(0xffffffffU, best, off);
      const int oe = __shfl_xor_sync(0xffffffffU, be, off);
      if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; }
    }
    picked_e[t] = be;
    // the owner lane retires the expert; everyone learns its score
    float s_be = 0.0f;
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if (lane + 32 * j == be) { s_be = sc[j]; ch[j] = -INFINITY; }
    picked_w[t] = __shfl_sync(0xffffffffU, s_be, be % 32);
  }
  if (lane == 0) {
    float sum = 0.0f;
    for (int t = 0; t < top_k; ++t) sum += picked_w[t];
    for (int t = 0; t < top_k; ++t) {
      index[row * top_k + t] = picked_e[t];
      weight[row * top_k + t] = picked_w[t] / (sum + 1e-20f) * scale;
    }
  }
}

__global__ void router(const float* __restrict__ logits, const float* __restrict__ bias, int experts, int top_k,
                       float scale, int* __restrict__ index, float* __restrict__ weight, int rows) {
  glm53_pdl::wait();
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (row >= rows) return;
  route_row(logits, bias, experts, top_k, scale, index, weight, row);
}

// Routing of `rows` rows (warp r: row r) + the union slot table of fp8t.cu moe_prep (ascending experts, then the
// shared slot; slot_w [129][16]), one CTA of 512 threads.
constexpr int kUnionSlots = 129;
__global__ void __launch_bounds__(512) router_union(const float* __restrict__ logits, const float* __restrict__ bias,
                                                    int experts, int top_k, float scale, int* __restrict__ index,
                                                    float* __restrict__ weight, int rows, int* __restrict__ slot_expert,
                                                    float* __restrict__ slot_w, int* __restrict__ nslots,
                                                    const int* __restrict__ active) {
  glm53_pdl::wait();
  __shared__ int flag[512];
  __shared__ int pos[512];
  __shared__ int warp_tot[16];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int act = active ? min(rows, max(1, *active)) : rows;
  flag[t] = 0;
  for (int i = t; i < kUnionSlots * 16; i += 512) slot_w[i] = 0.0f;
  if (warp < act) route_row(logits, bias, experts, top_k, scale, index, weight, warp);
  __syncthreads();  // index / weight (global) visible to the block
  for (int i = t; i < act * top_k; i += 512) flag[index[i]] = 1;
  __syncthreads();
  const int f = t < experts ? flag[t] : 0;
  const unsigned bal = __ballot_sync(0xffffffffU, f);
  if (lane == 0) warp_tot[warp] = __popc(bal);
  __syncthreads();
  int base = 0, total = 0;
#pragma unroll
  for (int w = 0; w < 16; ++w) { base += w < warp ? warp_tot[w] : 0; total += warp_tot[w]; }
  const int p = base + __popc(bal & ((1u << lane) - 1u));
  pos[t] = p;
  if (f) slot_expert[p] = t;
  if (t == 0) {
    slot_expert[total] = -1;
    *nslots = total + 1;
  }
  __syncthreads();
  for (int i = t; i < act * top_k; i += 512) slot_w[pos[index[i]] * 16 + i / top_k] = weight[i];
  if (t < rows) slot_w[total * 16 + t] = 1.0f;
}

// router_union with a row mask instead of a prefix cutoff (roadmap #3 phase 1, the 2-bank joint verify step: bank b's
// rows [8b, 8b + 8) verify up to slot b's own cutoff, so the live rows are two ranges). A row with mask[r] == 0 neither
// routes nor adds experts to the union and keeps zero routed weights; the shared slot keeps weight 1 for every row, as
// router_union does past its cutoff. mask nullptr: every row. A copy of router_union (which the solo graphs keep, its
// code unchanged): with mask[r] = (r < *active) its outputs equal router_union's, bit for bit (joint_test G1).
__global__ void __launch_bounds__(512) router_union_mask(const float* __restrict__ logits,
                                                         const float* __restrict__ bias, int experts, int top_k,
                                                         float scale, int* __restrict__ index,
                                                         float* __restrict__ weight, int rows,
                                                         int* __restrict__ slot_expert, float* __restrict__ slot_w,
                                                         int* __restrict__ nslots, const int* __restrict__ mask) {
  glm53_pdl::wait();
  __shared__ int flag[512];
  __shared__ int pos[512];
  __shared__ int warp_tot[16];
  __shared__ int live[16];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  if (t < 16) live[t] = t < rows && (!mask || mask[t] != 0) ? 1 : 0;
  flag[t] = 0;
  for (int i = t; i < kUnionSlots * 16; i += 512) slot_w[i] = 0.0f;
  __syncthreads();  // live (shared) visible to the block
  if (warp < rows && live[warp]) route_row(logits, bias, experts, top_k, scale, index, weight, warp);
  __syncthreads();  // index / weight (global) visible to the block
  for (int i = t; i < rows * top_k; i += 512)
    if (live[i / top_k]) flag[index[i]] = 1;
  __syncthreads();
  const int f = t < experts ? flag[t] : 0;
  const unsigned bal = __ballot_sync(0xffffffffU, f);
  if (lane == 0) warp_tot[warp] = __popc(bal);
  __syncthreads();
  int base = 0, total = 0;
#pragma unroll
  for (int w = 0; w < 16; ++w) { base += w < warp ? warp_tot[w] : 0; total += warp_tot[w]; }
  const int p = base + __popc(bal & ((1u << lane) - 1u));
  pos[t] = p;
  if (f) slot_expert[p] = t;
  if (t == 0) {
    slot_expert[total] = -1;
    *nslots = total + 1;
  }
  __syncthreads();
  for (int i = t; i < rows * top_k; i += 512)
    if (live[i / top_k]) slot_w[pos[index[i]] * 16 + i / top_k] = weight[i];
  if (t < rows) slot_w[total * 16 + t] = 1.0f;
}

__global__ void swiglu(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up, long long n,
                       float limit, __nv_bfloat16* __restrict__ out) {
  glm53_pdl::wait();
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = fminf(__bfloat162float(gate[i]), limit);
  const float u = fminf(fmaxf(__bfloat162float(up[i]), -limit), limit);
  const float s = __bfloat162float(__float2bfloat16_rn(g / (1.0f + expf(-g))));
  out[i] = __float2bfloat16_rn(s * u);
}

}  // namespace

extern "C" cudaError_t mirage_glm53_rmsnorm(const void* x, long long ldx, const void* w, int rows, int n, float eps,
                                            void* y, long long ldy, cudaStream_t stream) {
  if (rows <= 0 || n <= 0) return cudaErrorInvalidValue;
  glm53_pdl::launch(rmsnorm, rows, 256, 0, stream, static_cast<const __nv_bfloat16*>(x), ldx, static_cast<const __nv_bfloat16*>(w),
                                    n, eps, static_cast<__nv_bfloat16*>(y), ldy);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_layernorm(const void* x, long long ldx, const void* w, const void* b, int rows,
                                              int n, float eps, void* y, long long ldy, cudaStream_t stream) {
  if (rows <= 0 || n <= 0) return cudaErrorInvalidValue;
  glm53_pdl::launch(layernorm, rows, 128, 0, stream, static_cast<const __nv_bfloat16*>(x), ldx, static_cast<const __nv_bfloat16*>(w),
                                      static_cast<const __nv_bfloat16*>(b), n, eps, static_cast<__nv_bfloat16*>(y), ldy);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_router(const float* logits, const float* bias, int rows, int experts, int top_k,
                                           float scale, int* index, float* weight, cudaStream_t stream) {
  if (rows <= 0 || experts <= 0 || experts > 512 || top_k <= 0 || top_k > 16) return cudaErrorInvalidValue;
  glm53_pdl::launch(router, (rows * 32 + 127) / 128, 128, 0, stream, logits, bias, experts, top_k, scale, index, weight, rows);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_router_union(const float* logits, const float* bias, int rows, int experts,
                                                 int top_k, float scale, int* index, float* weight, int* slot_expert,
                                                 float* slot_w, int* nslots, const int* active, cudaStream_t stream) {
  if (rows <= 0 || rows > 16 || experts <= 0 || experts > 512 || top_k <= 0 || top_k > 8) return cudaErrorInvalidValue;
  glm53_pdl::launch(router_union, 1, 512, 0, stream, logits, bias, experts, top_k, scale, index, weight, rows, slot_expert, slot_w,
                                      nslots, active);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_router_union_mask(const float* logits, const float* bias, int rows, int experts,
                                                      int top_k, float scale, int* index, float* weight,
                                                      int* slot_expert, float* slot_w, int* nslots, const int* mask,
                                                      cudaStream_t stream) {
  if (rows <= 0 || rows > 16 || experts <= 0 || experts > 512 || top_k <= 0 || top_k > 8) return cudaErrorInvalidValue;
  glm53_pdl::launch(router_union_mask, 1, 512, 0, stream, logits, bias, experts, top_k, scale, index, weight, rows,
                    slot_expert, slot_w, nslots, mask);
  return cudaGetLastError();
}

// L2 prefetch of up to kPrefetchRanges address ranges (one prefetch per 128-byte line), for a stream branch that runs
// while the main stream waits on the network (the tensor-parallel gather): the next sublayer's weights are then partly
// L2 hits.
namespace {
constexpr int kPrefetchRanges = 6;
struct PrefetchRanges {
  const char* p[kPrefetchRanges];
  unsigned long long n[kPrefetchRanges];
  int count;
};
__global__ void __launch_bounds__(256) l2_prefetch(const __grid_constant__ PrefetchRanges r) {
  const unsigned long long step = static_cast<unsigned long long>(gridDim.x) * blockDim.x * 128ULL;
  const unsigned long long first = (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) * 128ULL;
  for (int i = 0; i < r.count; ++i)
    for (unsigned long long off = first; off < r.n[i]; off += step)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(r.p[i] + off));
}
}  // namespace

extern "C" cudaError_t mirage_glm53_l2_prefetch(const void* const* ptrs, const unsigned long long* bytes, int count,
                                                cudaStream_t stream) {
  if (count < 0 || count > kPrefetchRanges) return cudaErrorInvalidValue;
  PrefetchRanges r{};
  for (int i = 0; i < count; ++i) {
    r.p[i] = static_cast<const char*>(ptrs[i]);
    r.n[i] = ptrs[i] ? bytes[i] : 0ULL;
  }
  r.count = count;
  l2_prefetch<<<32, 256, 0, stream>>>(r);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_swiglu(const void* gate, const void* up, long long n, float limit, void* out,
                                           cudaStream_t stream) {
  if (n <= 0) return cudaErrorInvalidValue;
  glm53_pdl::launch(swiglu, static_cast<unsigned>((n + 255) / 256), 256, 0, stream, static_cast<const __nv_bfloat16*>(gate),
                                                                      static_cast<const __nv_bfloat16*>(up), n, limit,
                                                                      static_cast<__nv_bfloat16*>(out));
  return cudaGetLastError();
}
