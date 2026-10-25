// DSpark drafter glue kernels (module M3b-glue); contract in
// include/mirage/backends/deepseek_v41_ffn/dspark_glue_v41.h. Each kernel is one
// rank's local piece of a drafter node; the Plugin runs the collective between
// the pieces. The arithmetic follows the official formulas (model.py:
// ParallelEmbedding, Linear over FP8 with UE8M0 32-blocks, RMSNorm, Gate,
// DSparkMarkovHead, DSparkConfidenceHead) with FP32 accumulation; drafts are
// not bit-gated, so summation orders are the kernels' own.
#include "mirage/backends/deepseek_v41_ffn/dspark_glue_v41.h"
#include "pdl_launch_v41.hpp"
#include "pdl_v41.cuh"
#include "mirage/backends/deepseek_v4_ffn/sampler.hpp"  // SamplerParams / SamplerDecision (V2 coupled drafts)

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace {

using mirage::backends::deepseek_v4_ffn::SamplerDecision;
using mirage::backends::deepseek_v4_ffn::SamplerParams;
constexpr int kHidden = MIRAGE_V41_DSPARK_HIDDEN;
constexpr int kHc = MIRAGE_V41_DSPARK_HC;
constexpr int kBlock = MIRAGE_V41_DSPARK_BLOCK;
constexpr int kMainWidth = MIRAGE_V41_DSPARK_MAIN_WIDTH;
constexpr int kMainRows = kHidden / MIRAGE_V41_DSPARK_WORLD;  // 1,280 output rows per rank
constexpr int kVocab = MIRAGE_V41_DSPARK_VOCAB;
constexpr int kPart = MIRAGE_V41_DSPARK_VOCAB_PART;
constexpr int kExperts = MIRAGE_V41_DSPARK_EXPERTS;
constexpr int kTopK = MIRAGE_V41_DSPARK_TOPK;
constexpr int kRank = MIRAGE_V41_DSPARK_MARKOV_RANK;
constexpr int kScaleBlock = 32;
constexpr int kMarkovRowsPerBlock = 64;
static_assert(kPart % kMarkovRowsPerBlock == 0);
static_assert(kPart / kMarkovRowsPerBlock == MIRAGE_V41_DSPARK_MARKOV_BLOCKS);
static_assert(kMainWidth % 512 == 0 && kMainRows % 8 == 0 && kHidden % 8 == 0);

__device__ __forceinline__ float bf16_to_f32(unsigned short bits) {
  return __uint_as_float(static_cast<unsigned>(bits) << 16);
}
__device__ __forceinline__ unsigned short f32_to_bf16(float x) {
  unsigned short r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
// UE8M0 byte -> FP32 as cuda_fp8.hpp converts it (0x00 -> 2^-127, 0xff -> NaN).
__device__ __forceinline__ float e8m0_to_f32(unsigned byte) {
  if (byte == 0U) return __uint_as_float(0x00400000U);
  if (byte == 255U) return __uint_as_float(0x7fff0000U);
  return __uint_as_float(byte << 23);
}
// Two E4M3 codes (low byte first) -> two floats (exact through half).
__device__ __forceinline__ float2 e4m3x2_to_f32(unsigned short pair) {
  const __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair), __NV_E4M3);
  return __half22float2(__half2(raw));
}
__device__ __forceinline__ void unpack_e4m3x16(const uint4& v, float out[16]) {
  const unsigned words[4]{v.x, v.y, v.z, v.w};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const float2 lo = e4m3x2_to_f32(static_cast<unsigned short>(words[w] & 0xffffU));
    const float2 hi = e4m3x2_to_f32(static_cast<unsigned short>(words[w] >> 16));
    out[4 * w + 0] = lo.x;
    out[4 * w + 1] = lo.y;
    out[4 * w + 2] = hi.x;
    out[4 * w + 3] = hi.y;
  }
}
__device__ __forceinline__ void unpack_bf16x8(const uint4& v, float out[8]) {
  const unsigned words[4]{v.x, v.y, v.z, v.w};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    out[2 * w] = __uint_as_float(words[w] << 16);
    out[2 * w + 1] = __uint_as_float(words[w] & 0xffff0000U);
  }
}
// Warp sum with lane 0's association order broadcast to every lane.
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) v += __shfl_down_sync(0xffffffffU, v, offset);
  return __shfl_sync(0xffffffffU, v, 0);
}
template <int Threads>
__device__ __forceinline__ float block_sum(float v, float* scratch) {
  static_assert(Threads % 32 == 0 && Threads <= 1024);
  v = warp_sum(v);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  float total = 0.0F;
  if (threadIdx.x == 0) {
    for (int w = 0; w < Threads / 32; ++w) total += scratch[w];
    scratch[0] = total;
  }
  __syncthreads();
  return scratch[0];
}

// ---- embedding ------------------------------------------------------------
__global__ void __launch_bounds__(256) embedding_kernel(const long long* anchor, long long noise,
                                                        const unsigned short* __restrict__ weight,
                                                        long long begin, long long count,
                                                        unsigned short* __restrict__ hidden,
                                                        float* __restrict__ pre_mix) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const long long id = row == 0 ? anchor[0] : noise;
  const long long local = id - begin;
  if (index < kHc * kHidden) {
    hidden[static_cast<std::size_t>(row) * kHc * kHidden + index] =
        local >= 0 && local < count ? weight[local * kHidden + index % kHidden] : 0U;
  }
  if (index < kHc) pre_mix[row * kHc + index] = index == 0 ? 1.0F : 0.0F;
}

// ---- main_proj (FP8 x FP8, UE8M0 32-blocks, FP32 accumulate) --------------
// One warp per output row n; a lane owns 16 consecutive K elements per step
// (half a scale block, one scale each); up to 8 activation rows per pass.
constexpr int kMpWarps = 8;
constexpr int kMpChunk = 8;
constexpr int kMpStep = 512;
constexpr int kMpSteps = kMainWidth / kMpStep;
__global__ void __launch_bounds__(256) main_proj_kernel(const std::uint8_t* __restrict__ x,
                                                        const std::uint8_t* __restrict__ xs,
                                                        const std::uint8_t* __restrict__ w,
                                                        const std::uint8_t* __restrict__ ws,
                                                        unsigned short* __restrict__ out, int rows) {
  MIRAGE_V41_PDL_ENTRY();
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int n = static_cast<int>(blockIdx.x) * kMpWarps + warp;
  const std::uint8_t* wrow = w + static_cast<std::size_t>(n) * kMainWidth;
  const std::uint8_t* wsrow = ws + static_cast<std::size_t>(n / kScaleBlock) * (kMainWidth / kScaleBlock);
  for (int e0 = 0; e0 < rows; e0 += kMpChunk) {
    float acc[kMpChunk];
#pragma unroll
    for (int j = 0; j < kMpChunk; ++j) acc[j] = 0.0F;
    uint4 next = *reinterpret_cast<const uint4*>(wrow + lane * 16);
    for (int s = 0; s < kMpSteps; ++s) {
      const int k0 = s * kMpStep + lane * 16;
      const int kb = k0 / kScaleBlock;
      const uint4 wv = next;
      if (s + 1 < kMpSteps) next = *reinterpret_cast<const uint4*>(wrow + k0 + kMpStep);
      float wf[16];
      unpack_e4m3x16(wv, wf);
      const float sw = e8m0_to_f32(wsrow[kb]);
#pragma unroll
      for (int j = 0; j < kMpChunk; ++j) {
        const int e = e0 + j;
        if (e < rows) {
          const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(e) * kMainWidth + k0);
          const float sx = e8m0_to_f32(xs[static_cast<std::size_t>(e) * (kMainWidth / kScaleBlock) + kb]);
          float xf[16];
          unpack_e4m3x16(xv, xf);
          float dot = 0.0F;
#pragma unroll
          for (int t = 0; t < 16; ++t) dot = fmaf(xf[t], wf[t], dot);
          acc[j] = fmaf(sw * sx, dot, acc[j]);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < kMpChunk; ++j) {
      const float total = warp_sum(acc[j]);
      const int e = e0 + j;
      if (lane == 0 && e < rows) out[static_cast<std::size_t>(e) * kMainRows + n] = f32_to_bf16(total);
    }
  }
}

// ---- main_norm over the gathered quarters ---------------------------------
__global__ void __launch_bounds__(512) main_norm_kernel(const unsigned short* __restrict__ gathered,
                                                        const unsigned short* __restrict__ weight,
                                                        unsigned short* __restrict__ out, int rows) {
  MIRAGE_V41_PDL_ENTRY();
  __shared__ float scratch[16];
  const int e = static_cast<int>(blockIdx.x);
  const auto value = [&](int c) {
    const int quarter = c / kMainRows, column = c % kMainRows;
    return bf16_to_f32(gathered[(static_cast<std::size_t>(quarter) * rows + e) * kMainRows + column]);
  };
  float sum = 0.0F;
  for (int c = static_cast<int>(threadIdx.x); c < kHidden; c += 512) {
    const float v = value(c);
    sum = fmaf(v, v, sum);
  }
  const float total = block_sum<512>(sum, scratch);
  const float scale = rsqrtf(total * (1.0F / static_cast<float>(kHidden)) + 1e-20F);
  for (int c = static_cast<int>(threadIdx.x); c < kHidden; c += 512) {
    out[static_cast<std::size_t>(e) * kHidden + c] =
        f32_to_bf16(bf16_to_f32(weight[c]) * (value(c) * scale));
  }
}

// ---- router: 128 experts, top-3, ascending expert id ----------------------
// One CTA per row; warp w computes experts w, w + Threads / 32, ... (each expert's dot
// is one warp's lane-strided chain + warp_sum whatever the CTA width, so the width
// changes only how many experts run concurrently: M11 launches 1,024 threads, 4
// experts per warp, instead of 256 / 16; MIRAGE_V41_DSPARK_ROUTER_WIDE=0 = 256).
template <int Threads>
__global__ void __launch_bounds__(Threads) router_kernel(const unsigned short* __restrict__ x,
                                                         const unsigned short* __restrict__ gate,
                                                         const float* __restrict__ bias,
                                                         int* __restrict__ route_ids,
                                                         float* __restrict__ route_weights) {
  static_assert(Threads % 32 == 0 && Threads >= kExperts);
  MIRAGE_V41_PDL_ENTRY();
  __shared__ float xs[kHidden];
  __shared__ float score[kExperts];
  __shared__ float selection[kExperts];
  __shared__ int selected[kTopK];
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i < kHidden; i += Threads) xs[i] = bf16_to_f32(x[static_cast<std::size_t>(row) * kHidden + i]);
  if (tid < kTopK) selected[tid] = -1;
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31;
  for (int e = warp; e < kExperts; e += Threads / 32) {
    const unsigned short* g = gate + static_cast<std::size_t>(e) * kHidden;
    float acc = 0.0F;
    for (int k = lane * 8; k < kHidden; k += 256) {
      float gf[8];
      unpack_bf16x8(*reinterpret_cast<const uint4*>(g + k), gf);
#pragma unroll
      for (int t = 0; t < 8; ++t) acc = fmaf(xs[k + t], gf[t], acc);
    }
    const float logit = warp_sum(acc);
    if (lane == 0) {
      const float s = sqrtf(log1pf(expf(logit)));
      score[e] = s;
      selection[e] = s + bias[e];
    }
  }
  __syncthreads();
  if (tid < kExperts) {
    const float mine = selection[tid];
    if (!isnan(mine)) {
      int rank = 0;
      for (int other = 0; other < kExperts; ++other) {
        const float v = selection[other];
        rank += (v > mine || (v == mine && other < tid)) ? 1 : 0;
      }
      if (rank < kTopK) selected[rank] = tid;
    }
  }
  __syncthreads();
  if (tid == 0) {
    int ids[kTopK]{selected[0], selected[1], selected[2]};
    // Ascending expert id; missing (-1) slots last.
    const auto key = [](int id) { return id < 0 ? INT_MAX : id; };
#pragma unroll
    for (int a = 0; a < kTopK - 1; ++a)
#pragma unroll
      for (int b = 0; b < kTopK - 1 - a; ++b)
        if (key(ids[b]) > key(ids[b + 1])) {
          const int t = ids[b];
          ids[b] = ids[b + 1];
          ids[b + 1] = t;
        }
    float total = 0.0F;
#pragma unroll
    for (int slot = 0; slot < kTopK; ++slot) total += ids[slot] >= 0 ? score[ids[slot]] : 0.0F;
#pragma unroll
    for (int slot = 0; slot < kTopK; ++slot) {
      route_ids[row * kTopK + slot] = ids[slot];
      route_weights[row * kTopK + slot] =
          ids[slot] >= 0 ? score[ids[slot]] / (total + 1e-20F) * 1.5F : 0.0F;
    }
  }
}

// ---- Markov step ------------------------------------------------------------
__device__ __forceinline__ bool better(float v, int i, float best, int best_i) {
  return v > best || (v == best && i < best_i);
}
// kStoreValues (V2 coupled drafts): also writes every candidate to values_out[v]; the
// greedy instantiation (false) is the M3b-glue kernel unchanged.
template <bool kStoreValues>
__global__ void __launch_bounds__(256) markov_local_kernel(const float* __restrict__ logits_row,
                                                           const long long* token,
                                                           const unsigned short* __restrict__ embed,
                                                           const unsigned short* __restrict__ head,
                                                           long long begin,
                                                           unsigned short* __restrict__ embed_out,
                                                           int2* __restrict__ partials,
                                                           float* __restrict__ values_out) {
  MIRAGE_V41_PDL_ENTRY();
  __shared__ float emb[kRank];
  __shared__ int2 warp_best[8];
  const int tid = static_cast<int>(threadIdx.x);
  const long long tok = token[0];
  const bool valid = tok >= 0 && tok < kVocab;
  const unsigned short bits = valid ? embed[static_cast<std::size_t>(tok) * kRank + tid] : 0U;
  emb[tid] = bf16_to_f32(bits);
  if (blockIdx.x == 0) embed_out[tid] = bits;
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31;
  float best = -CUDART_INF_F;
  int best_i = INT_MAX;
  if (valid) {
    const int v0 = static_cast<int>(blockIdx.x) * kMarkovRowsPerBlock + warp * 8;
    uint4 hv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      hv[j] = *reinterpret_cast<const uint4*>(head + static_cast<std::size_t>(v0 + j) * kRank + lane * 8);
    float ef[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) ef[t] = emb[lane * 8 + t];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float hf[8];
      unpack_bf16x8(hv[j], hf);
      float acc = 0.0F;
#pragma unroll
      for (int t = 0; t < 8; ++t) acc = fmaf(ef[t], hf[t], acc);
      const float bias = warp_sum(acc);
      const int v = v0 + j;
      const int gid = static_cast<int>(begin) + v;
      const float candidate = logits_row[gid] + bias;
      if constexpr (kStoreValues) {
        if (lane == 0) values_out[v] = candidate;
      }
      if (better(candidate, gid, best, best_i)) {
        best = candidate;
        best_i = gid;
      }
    }
  }
  if (lane == 0) warp_best[warp] = make_int2(__float_as_int(best), best_i);
  __syncthreads();
  if (tid == 0) {
    int2 result = warp_best[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      const int2 candidate = warp_best[w];
      if (better(__int_as_float(candidate.x), candidate.y, __int_as_float(result.x), result.y))
        result = candidate;
    }
    partials[blockIdx.x] = result;
  }
}
__global__ void __launch_bounds__(512) markov_reduce_kernel(const int2* __restrict__ partials,
                                                            int count, int2* __restrict__ pair_out) {
  MIRAGE_V41_PDL_ENTRY();
  __shared__ int2 scratch[512];
  const int tid = static_cast<int>(threadIdx.x);
  int2 best = make_int2(__float_as_int(-CUDART_INF_F), INT_MAX);
  for (int i = tid; i < count; i += 512) {
    const int2 candidate = partials[i];
    if (better(__int_as_float(candidate.x), candidate.y, __int_as_float(best.x), best.y)) best = candidate;
  }
  scratch[tid] = best;
  __syncthreads();
  for (int width = 256; width > 0; width /= 2) {
    if (tid < width) {
      const int2 other = scratch[tid + width];
      if (better(__int_as_float(other.x), other.y, __int_as_float(scratch[tid].x), scratch[tid].y))
        scratch[tid] = other;
    }
    __syncthreads();
  }
  if (tid == 0) pair_out[0] = scratch[0];
}
__global__ void markov_select_kernel(const int2* __restrict__ pairs, int world,
                                     long long* __restrict__ token_out) {
  MIRAGE_V41_PDL_ENTRY();
  int2 best = make_int2(__float_as_int(-CUDART_INF_F), INT_MAX);
  for (int r = 0; r < world; ++r) {
    const int2 candidate = pairs[r];
    if (better(__int_as_float(candidate.x), candidate.y, __int_as_float(best.x), best.y)) best = candidate;
  }
  token_out[0] = best.y >= 0 && best.y < kVocab ? static_cast<long long>(best.y) : -1LL;
}
// V2 coupled drafts: the M7b header and the draw's device SamplerParams (sampler.hpp).
__global__ void markov_sample_prepare_kernel(const int2* __restrict__ pairs, int world,
                                             float* __restrict__ header, SamplerParams params,
                                             SamplerParams* __restrict__ params_out) {
  MIRAGE_V41_PDL_ENTRY();
  const int r = static_cast<int>(threadIdx.x);
  if (r < world) {
    const int2 pair = pairs[r];
    header[2 * r] = __int_as_float(pair.x);
    header[2 * r + 1] = pair.y >= 0 && pair.y < kVocab ? static_cast<float>(pair.y) : -1.0F;
  }
  if (r == 0) *params_out = params;
}
__global__ void markov_sample_finish_kernel(const SamplerDecision* __restrict__ decision,
                                            long long* __restrict__ token_out) {
  MIRAGE_V41_PDL_ENTRY();
  const SamplerDecision d = *decision;
  if ((d.path == 0U || d.path == 1U) && d.token >= 0 && d.token < kVocab) token_out[0] = d.token;
}

// ---- confidence head + draft pack -------------------------------------------
__global__ void __launch_bounds__(512) confidence_kernel(const unsigned short* __restrict__ hidden,
                                                         const float* __restrict__ pre_mix,
                                                         MirageV41DsparkConfidenceInputs inputs,
                                                         const unsigned short* __restrict__ proj,
                                                         long long* __restrict__ drafts,
                                                         float* __restrict__ confidence) {
  MIRAGE_V41_PDL_ENTRY();
  __shared__ float scratch[16];
  const int i = static_cast<int>(blockIdx.x);
  float pre[kHc];
#pragma unroll
  for (int c = 0; c < kHc; ++c) pre[c] = pre_mix[i * kHc + c];
  const unsigned short* rows = hidden + static_cast<std::size_t>(i) * kHc * kHidden;
  const auto* embed = static_cast<const unsigned short*>(inputs.embed_bf16[i]);
  float acc = 0.0F;
  for (int d = static_cast<int>(threadIdx.x); d < kHidden; d += 512) {
    // hc_pre: the glue's sequential FP32 fold over the copies, rounded to BF16.
    float sum = 0.0F;
#pragma unroll
    for (int c = 0; c < kHc; ++c)
      sum = __fadd_rn(sum, __fmul_rn(pre[c], bf16_to_f32(rows[c * kHidden + d])));
    const float x = bf16_to_f32(f32_to_bf16(sum));
    acc = fmaf(bf16_to_f32(proj[d]), x, acc);
  }
  for (int j = static_cast<int>(threadIdx.x); j < kRank; j += 512)
    acc = fmaf(bf16_to_f32(proj[kHidden + j]), bf16_to_f32(embed[j]), acc);
  const float total = block_sum<512>(acc, scratch);
  if (threadIdx.x == 0) {
    confidence[i] = total;
    drafts[i] = inputs.token[i][0];
  }
}

bool misaligned(const void* pointer, std::uintptr_t alignment) {
  return pointer == nullptr || reinterpret_cast<std::uintptr_t>(pointer) % alignment != 0;
}

}  // namespace

extern "C" cudaError_t mirage_v41_dspark_embedding(const long long* anchor, long long noise_token,
                                                   const void* weight_bf16, long long begin,
                                                   long long count, void* hidden_bf16, float* pre_mix,
                                                   int rows, cudaStream_t stream) {
  if (misaligned(anchor, 8) || misaligned(weight_bf16, 2) || misaligned(hidden_bf16, 2) ||
      misaligned(pre_mix, 4) || rows < 1 || rows > 65535 || begin < 0 || count < 1 ||
      noise_token < 0 || noise_token >= kVocab)
    return cudaErrorInvalidValue;
  return mirage_v41_pdl_launch(embedding_kernel, dim3(kHc * kHidden / 256, static_cast<unsigned>(rows)),
                               dim3(256), 0, stream, anchor, noise_token,
                               static_cast<const unsigned short*>(weight_bf16), begin, count,
                               static_cast<unsigned short*>(hidden_bf16), pre_mix);
}

extern "C" cudaError_t mirage_v41_dspark_main_proj_rows(const void* x_fp8, const void* x_scale,
                                                        const void* w_fp8, const void* w_scale,
                                                        void* out_bf16, int rows, cudaStream_t stream) {
  if (misaligned(x_fp8, 16) || misaligned(x_scale, 1) || misaligned(w_fp8, 16) ||
      misaligned(w_scale, 1) || misaligned(out_bf16, 2) || rows < 1 || rows > MIRAGE_V41_DSPARK_WINDOW)
    return cudaErrorInvalidValue;
  return mirage_v41_pdl_launch(main_proj_kernel, dim3(kMainRows / kMpWarps), dim3(256), 0, stream,
                               static_cast<const std::uint8_t*>(x_fp8),
                               static_cast<const std::uint8_t*>(x_scale),
                               static_cast<const std::uint8_t*>(w_fp8),
                               static_cast<const std::uint8_t*>(w_scale),
                               static_cast<unsigned short*>(out_bf16), rows);
}

extern "C" cudaError_t mirage_v41_dspark_main_norm_gathered(const void* gathered_bf16,
                                                            const void* norm_weight_bf16,
                                                            void* main_x_bf16, int rows,
                                                            cudaStream_t stream) {
  if (misaligned(gathered_bf16, 2) || misaligned(norm_weight_bf16, 2) || misaligned(main_x_bf16, 2) ||
      rows < 1 || rows > MIRAGE_V41_DSPARK_WINDOW)
    return cudaErrorInvalidValue;
  return mirage_v41_pdl_launch(main_norm_kernel, dim3(static_cast<unsigned>(rows)), dim3(512), 0, stream,
                               static_cast<const unsigned short*>(gathered_bf16),
                               static_cast<const unsigned short*>(norm_weight_bf16),
                               static_cast<unsigned short*>(main_x_bf16), rows);
}

extern "C" cudaError_t mirage_v41_dspark_router_top3(const void* x_bf16, const void* gate_bf16,
                                                     const float* bias, int* route_ids,
                                                     float* route_weights, int rows,
                                                     cudaStream_t stream) {
  if (misaligned(x_bf16, 2) || misaligned(gate_bf16, 16) || misaligned(bias, 4) ||
      misaligned(route_ids, 4) || misaligned(route_weights, 4) || rows < 1 || rows > 65535)
    return cudaErrorInvalidValue;
  static const bool wide = [] {
    const char* value = std::getenv("MIRAGE_V41_DSPARK_ROUTER_WIDE");
    return value == nullptr || value[0] != '0';
  }();
  if (wide)
    return mirage_v41_pdl_launch(router_kernel<1024>, dim3(static_cast<unsigned>(rows)), dim3(1024), 0, stream,
                                 static_cast<const unsigned short*>(x_bf16),
                                 static_cast<const unsigned short*>(gate_bf16), bias, route_ids, route_weights);
  return mirage_v41_pdl_launch(router_kernel<256>, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                               static_cast<const unsigned short*>(x_bf16),
                               static_cast<const unsigned short*>(gate_bf16), bias, route_ids,
                               route_weights);
}

extern "C" cudaError_t mirage_v41_dspark_markov_local(const float* logits_row, const long long* token,
                                                      const void* embed_bf16, const void* head_bf16,
                                                      long long begin, void* embed_out_bf16,
                                                      void* partials, void* pair_out,
                                                      cudaStream_t stream) {
  if (misaligned(logits_row, 4) || misaligned(token, 8) || misaligned(embed_bf16, 2) ||
      misaligned(head_bf16, 16) || misaligned(embed_out_bf16, 2) || misaligned(partials, 8) ||
      misaligned(pair_out, 8) || begin < 0 || begin + kPart > kVocab || begin % kPart != 0)
    return cudaErrorInvalidValue;
  const cudaError_t status = mirage_v41_pdl_launch(
      markov_local_kernel<false>, dim3(MIRAGE_V41_DSPARK_MARKOV_BLOCKS), dim3(256), 0, stream, logits_row, token,
      static_cast<const unsigned short*>(embed_bf16), static_cast<const unsigned short*>(head_bf16), begin,
      static_cast<unsigned short*>(embed_out_bf16), static_cast<int2*>(partials), static_cast<float*>(nullptr));
  if (status != cudaSuccess) return status;
  return mirage_v41_pdl_launch(markov_reduce_kernel, dim3(1), dim3(512), 0, stream,
                               static_cast<const int2*>(partials), MIRAGE_V41_DSPARK_MARKOV_BLOCKS,
                               static_cast<int2*>(pair_out));
}

extern "C" cudaError_t mirage_v41_dspark_markov_local_values(const float* logits_row, const long long* token,
                                                             const void* embed_bf16, const void* head_bf16,
                                                             long long begin, void* embed_out_bf16,
                                                             void* partials, void* pair_out, float* values_out,
                                                             cudaStream_t stream) {
  if (misaligned(logits_row, 4) || misaligned(token, 8) || misaligned(embed_bf16, 2) ||
      misaligned(head_bf16, 16) || misaligned(embed_out_bf16, 2) || misaligned(partials, 8) ||
      misaligned(pair_out, 8) || misaligned(values_out, 16) || begin < 0 || begin + kPart > kVocab ||
      begin % kPart != 0)
    return cudaErrorInvalidValue;
  const cudaError_t status = mirage_v41_pdl_launch(
      markov_local_kernel<true>, dim3(MIRAGE_V41_DSPARK_MARKOV_BLOCKS), dim3(256), 0, stream, logits_row, token,
      static_cast<const unsigned short*>(embed_bf16), static_cast<const unsigned short*>(head_bf16), begin,
      static_cast<unsigned short*>(embed_out_bf16), static_cast<int2*>(partials), values_out);
  if (status != cudaSuccess) return status;
  return mirage_v41_pdl_launch(markov_reduce_kernel, dim3(1), dim3(512), 0, stream,
                               static_cast<const int2*>(partials), MIRAGE_V41_DSPARK_MARKOV_BLOCKS,
                               static_cast<int2*>(pair_out));
}

extern "C" cudaError_t mirage_v41_dspark_markov_sample_prepare(const void* pairs, int world, float* header,
                                                               const MirageV41DsparkSampling* sampling,
                                                               unsigned long long position, void* params_out,
                                                               cudaStream_t stream) {
  if (misaligned(pairs, 8) || misaligned(header, 4) || misaligned(params_out, 8) || sampling == nullptr ||
      sampling->mode != 1U || !(sampling->temperature > 0.0F) || world < 2 || world > 32)
    return cudaErrorInvalidValue;
  SamplerParams params{};
  params.mode = 1U;
  params.temperature = sampling->temperature;
  params.top_p = sampling->top_p;
  params.top_k = sampling->top_k;
  params.seed = sampling->seed;
  params.position = position;
  return mirage_v41_pdl_launch(markov_sample_prepare_kernel, dim3(1), dim3(32), 0, stream,
                               static_cast<const int2*>(pairs), world, header, params,
                               static_cast<SamplerParams*>(params_out));
}

extern "C" cudaError_t mirage_v41_dspark_markov_sample_finish(const void* decision, long long* token_out,
                                                              cudaStream_t stream) {
  if (misaligned(decision, 8) || misaligned(token_out, 8)) return cudaErrorInvalidValue;
  return mirage_v41_pdl_launch(markov_sample_finish_kernel, dim3(1), dim3(1), 0, stream,
                               static_cast<const SamplerDecision*>(decision), token_out);
}

extern "C" cudaError_t mirage_v41_dspark_markov_select(const void* pairs, int world, long long* token_out,
                                                       cudaStream_t stream) {
  if (misaligned(pairs, 8) || misaligned(token_out, 8) || world < 1 || world > 64)
    return cudaErrorInvalidValue;
  return mirage_v41_pdl_launch(markov_select_kernel, dim3(1), dim3(1), 0, stream,
                               static_cast<const int2*>(pairs), world, token_out);
}

extern "C" cudaError_t mirage_v41_dspark_confidence(const void* hidden_bf16, const float* pre_mix,
                                                    const MirageV41DsparkConfidenceInputs* inputs,
                                                    const void* proj_bf16, long long* drafts,
                                                    float* confidence, cudaStream_t stream) {
  if (misaligned(hidden_bf16, 2) || misaligned(pre_mix, 4) || inputs == nullptr || misaligned(proj_bf16, 2) ||
      misaligned(drafts, 8) || misaligned(confidence, 4))
    return cudaErrorInvalidValue;
  for (int i = 0; i < kBlock; ++i)
    if (misaligned(inputs->embed_bf16[i], 2) || misaligned(inputs->token[i], 8)) return cudaErrorInvalidValue;
  return mirage_v41_pdl_launch(confidence_kernel, dim3(kBlock), dim3(512), 0, stream,
                               static_cast<const unsigned short*>(hidden_bf16), pre_mix, *inputs,
                               static_cast<const unsigned short*>(proj_bf16), drafts, confidence);
}
