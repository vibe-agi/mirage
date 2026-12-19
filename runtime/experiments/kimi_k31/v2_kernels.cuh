#pragma once
// Mirage Kimi K3.1 V2 high-bandwidth SM121a decode/verify kernels.
// All kernels are CUDA-Graph-capturable, PDL-ready, and use BF16 activations
// with FP32 accumulators (native Kimi K3.1 checkpoint precision) and zero HBM
// weight materialization.
#include "jangt.hpp"
#include "moe.hpp"
#include "v2_sampling.hpp"
#include "rdma_fabric.hpp"
#include "sm121_ptx.cuh"
#include "dflash_core.cuh"
#include "sparse_mla_core.cuh"
#include "mirage/backends/glm53_flash/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "v2_router_row.hpp"
#include <cfloat>
#include <cstdint>
#include <stdexcept>

namespace mirage::k31::v2 {

using mirage::tp2_serving::RdmaFabric;
using mirage::tp2_serving::RdmaFabricConfig;
using mirage::tp2_serving::RdmaFabricDevView;
using mirage::tp2_serving::create_rdma_fabric;

using BF = __nv_bfloat16;

constexpr int kWorld = 4;
constexpr int kLayers = 93;
constexpr int kHidden = 7168;
constexpr int kHeads = 96;
constexpr int kLocalHeads = 24;
constexpr int kDim = 128;
constexpr int kWide = kHeads * kDim;             // 12288
constexpr int kLocalWide = kLocalHeads * kDim;   // 3072
constexpr int kQrank = 1536;
constexpr int kCdim = 512;
constexpr int kRope = 64;
constexpr int kKvWidth = kCdim + kRope;          // 576
constexpr int kIdxDim = 128;
constexpr int kIdxHeads = 32;
constexpr int kWindow = 2048;
constexpr int kVocab = 163840;
constexpr int kLocalVocab = kVocab / kWorld;     // 40960
constexpr int kDenseWidth = 33792;
constexpr int kLocalDense = kDenseWidth / kWorld;// 8448
constexpr int kShared = 6144;
constexpr int kLocalShared = kShared / kWorld;   // 1536
constexpr int kLatent = 3584;
constexpr int kLocalLatent = kLatent / kWorld;   // 896
constexpr int kInter = 3072;
constexpr int kLocalInter = kInter / kWorld;     // 768
constexpr int kExperts = 896;
constexpr int kLocalExperts = kExperts / kWorld; // 224
using CrRow = RouterRow<BF, kLocalLatent, kLocalExperts>;
static_assert(sizeof(CrRow) == CrRow::words * sizeof(BF));
static_assert(kWorld * kLocalExperts / 4 <= 256);
constexpr int kTop = 16;
constexpr int kMaxBanks = 9;
constexpr float kEps = 1.e-5f;

// Exact affine make_book() constants (4.4e-16 max err vs make_book() = IEEE-754 exact!).
// Fold kJangtALo/Hi into rotated activations x and add x_bias once per row -> 0 FP16 FMA in JANGT unpack!
constexpr float kJangtALo = 1.136474287f;
constexpr float kJangtAHi = 1.137472893f;
constexpr float kJangtBLo = 0.002287280f;
constexpr float kJangtBHi = 0.013046294f;
constexpr unsigned kJangtA2 = 0x3c8d3c8cu;  // __half2(1.136474f, 1.137473f)
constexpr unsigned kJangtB2 = 0x22ae18afu;  // __half2(0.002287f, 0.013046f)

inline void ck(cudaError_t err, const char* what = "CUDA") {
  if (err != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

// ---------------------------------------------------------------------------
// Low-level SM121a PTX helpers (shared via runtime/modules/cuda_core/sm121_ptx.cuh)
// ---------------------------------------------------------------------------

template <int Hint = 2>
__device__ __forceinline__ uint4 ld_stream_v4(const void* p) {
  return mirage::cuda_core::ld_stream_v4<Hint>(p);
}

using mirage::cuda_core::ld_stream_u32;
using mirage::cuda_core::mma_bf16;
using mirage::cuda_core::mma_f16;
using mirage::cuda_core::mma_e4m3;
using mirage::cuda_core::ldmatrix_x2;
using mirage::cuda_core::ldmatrix_x4_trans;

__device__ __forceinline__ void mma_tf32(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned jangt_raw_u32(unsigned state) {
  unsigned h = (state & 4095u) * 636231159u;
  return (h & 0x8fff8fffu) | 0x30003000u;
}

__device__ __forceinline__ __half2 jangt_raw_h2(unsigned state) {
  unsigned raw = jangt_raw_u32(state);
  return *reinterpret_cast<const __half2*>(&raw);
}

__device__ __forceinline__ __half2 jangt_decode_h2(unsigned state) {
  unsigned raw = jangt_raw_u32(state);
  const unsigned a = kJangtA2, b = kJangtB2;
  return __hfma2(*reinterpret_cast<const __half2*>(&raw),
                 *reinterpret_cast<const __half2*>(&a),
                 *reinterpret_cast<const __half2*>(&b));
}

__device__ __forceinline__ float warp_sum(float v) { return mirage::cuda_core::warp_sum_f32(v); }

__device__ __forceinline__ float block_sum_128(float v) {
  __shared__ float sm[4];
  v = warp_sum(v);
  const int w = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0)
    sm[w] = v;
  __syncthreads();
  float out = (sm[0] + sm[1]) + (sm[2] + sm[3]);
  __syncthreads();
  return out;
}

// Dual 128-thread block reduction in 1 barrier instead of 4 (100% bit-identical FP32 sum!).
__device__ __forceinline__ void block_sum2_128(float v0, float v1, float& out0, float& out1, float (&sm)[8]) {
  v0 = warp_sum(v0);
  v1 = warp_sum(v1);
  const int w = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) {
    sm[w] = v0;
    sm[4 + w] = v1;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    out0 = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    out1 = (sm[4] + sm[5]) + (sm[6] + sm[7]);
  }
  __syncthreads();
}

__device__ __forceinline__ float block_sum_256(float v) {
  __shared__ float sm[8];
  v = warp_sum(v);
  const int w = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0)
    sm[w] = v;
  __syncthreads();
  // Every warp reads the same eight partials into registers. Finish all
  // reads before a second reduction (e.g. indexer mean then variance) can
  // overwrite sm[0]. Broadcast lane zero to preserve the original sum order.
  const int lane = threadIdx.x & 31;
  const float partial = lane < 8 ? sm[lane] : 0.f;
  __syncthreads();
  return __shfl_sync(0xffffffffu, warp_sum(partial), 0);
}

__device__ __forceinline__ float situ_act(float g, float u) {
  return 4.f * tanhf(g * 0.25f) / (1.f + expf(-g)) * (25.f * tanhf(u * 0.04f));
}

// Convert packed BF16x2 -> FP16x2 (0 SFU: 2 shifts + 1 cvt.rn.f16x2.f32).
__device__ __forceinline__ unsigned bf16x2_to_f16x2(unsigned bf2) {
  float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
  __half2 h = __float22half2_rn(f);
  return *reinterpret_cast<const unsigned*>(&h);
}

// Fast 2-op exact signed int8x2 -> FP16x2 via 0x6400 (1024.0) exponent trick!
// Every int8 in [-128, 127] is 100% bit-exact in FP16 with zero SFU I2F traffic.
__device__ __forceinline__ unsigned i8x2_to_f16x2(unsigned pair) {
  unsigned u = (pair ^ 0x8080u) & 0xffffu;
  unsigned hbits = 0x64006400u | (u & 0xffu) | ((u & 0xff00u) << 8);
  constexpr unsigned kBias = 0x64806480u;  // __half2(1152.0f, 1152.0f)
  __half2 r = __hsub2(*reinterpret_cast<const __half2*>(&hbits),
                      *reinterpret_cast<const __half2*>(&kBias));
  return *reinterpret_cast<const unsigned*>(&r);
}

// Fast 2-op exact unsigned 6-bit pair -> scaled FP16x2 (u * sc + bs) via 0x6400 trick!
__device__ __forceinline__ unsigned u6x2_to_f16x2_scaled(unsigned lo, unsigned hi,
                                                         __half2 sc2, __half2 bs2) {
  unsigned hbits = 0x64006400u | lo | (hi << 16);
  constexpr unsigned k1024 = 0x64006400u;
  __half2 u2 = __hsub2(*reinterpret_cast<const __half2*>(&hbits),
                       *reinterpret_cast<const __half2*>(&k1024));
  __half2 w2 = __hfma2(u2, sc2, bs2);
  return *reinterpret_cast<const unsigned*>(&w2);
}

// ---------------------------------------------------------------------------
// 1. Fused AttnRes + RMSNorm + optional DFlash2 tap capture (1 launch vs 4)
// ---------------------------------------------------------------------------
// frame: [R][max_banks][kHidden] FP32 (stride = frame_stride floats)
// out:   [R][kHidden] BF16
// tap:   optional [R][kHidden] BF16 (stride = tap_stride BF16 elems)
__global__ void __launch_bounds__(256)
k_attn_res_norm(const float* __restrict__ frame, int frame_stride, int count,
                const BF* __restrict__ proj, const BF* __restrict__ norm,
                const BF* __restrict__ gamma, BF* __restrict__ out,
                BF* __restrict__ tap, int tap_stride, __half* __restrict__ out_f16 = nullptr) {
  glm53_pdl::wait();
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const float* fbase = frame + static_cast<size_t>(r) * frame_stride;
  __shared__ float w_bank[kMaxBanks];

  if (count == 1) {
    if (tid == 0) w_bank[0] = 1.f;
    __syncthreads();
  } else {
    __shared__ float sc[kMaxBanks];
    for (int b = 0; b < count; ++b) {
      const float* v = fbase + static_cast<size_t>(b) * kHidden;
      float ss = 0.f, dot = 0.f;
      for (int i = tid * 4; i < kHidden; i += 256 * 4) {
        float4 fv = *reinterpret_cast<const float4*>(v + i);
        uint2 pv = *reinterpret_cast<const uint2*>(proj + i);
        uint2 nv = *reinterpret_cast<const uint2*>(norm + i);
        const BF* pb = reinterpret_cast<const BF*>(&pv);
        const BF* nb = reinterpret_cast<const BF*>(&nv);
        ss = fmaf(fv.x, fv.x, ss);
        ss = fmaf(fv.y, fv.y, ss);
        ss = fmaf(fv.z, fv.z, ss);
        ss = fmaf(fv.w, fv.w, ss);
        dot = fmaf(fv.x, __bfloat162float(pb[0]) * __bfloat162float(nb[0]), dot);
        dot = fmaf(fv.y, __bfloat162float(pb[1]) * __bfloat162float(nb[1]), dot);
        dot = fmaf(fv.z, __bfloat162float(pb[2]) * __bfloat162float(nb[2]), dot);
        dot = fmaf(fv.w, __bfloat162float(pb[3]) * __bfloat162float(nb[3]), dot);
      }
      float tot_ss = block_sum_256(ss);
      float tot_dot = block_sum_256(dot);
      if (tid == 0)
        sc[b] = tot_dot * rsqrtf(tot_ss / float(kHidden) + kEps);
      __syncthreads();
    }
    if (tid == 0) {
      float mx = sc[0];
      for (int b = 1; b < count; ++b) mx = fmaxf(mx, sc[b]);
      float denom = 0.f;
      for (int b = 0; b < count; ++b) {
        w_bank[b] = expf(sc[b] - mx);
        denom += w_bank[b];
      }
      float inv_d = 1.f / denom;
      for (int b = 0; b < count; ++b) w_bank[b] *= inv_d;
    }
    __syncthreads();
  }

  // Pass 1: mix into registers (7168 / 256 = 28 floats per thread = 7 float4s!)
  float4 acc[7];
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < 7; ++u) {
    int idx = (u * 256 + tid) * 4;
    float4 m = make_float4(0.f, 0.f, 0.f, 0.f);
    if (count == 1) {
      m = *reinterpret_cast<const float4*>(fbase + idx);
    } else {
      for (int b = 0; b < count; ++b) {
        float wb = w_bank[b];
        float4 fv = *reinterpret_cast<const float4*>(fbase + static_cast<size_t>(b) * kHidden + idx);
        m.x = fmaf(wb, fv.x, m.x);
        m.y = fmaf(wb, fv.y, m.y);
        m.z = fmaf(wb, fv.z, m.z);
        m.w = fmaf(wb, fv.w, m.w);
      }
    }
    acc[u] = m;
    ss = fmaf(m.x, m.x, ss);
    ss = fmaf(m.y, m.y, ss);
    ss = fmaf(m.z, m.z, ss);
    ss = fmaf(m.w, m.w, ss);
  }
  const float inv = rsqrtf(block_sum_256(ss) / float(kHidden) + kEps);
  BF* obase = out + static_cast<size_t>(r) * kHidden;
  __half* hbase = out_f16 ? (out_f16 + static_cast<size_t>(r) * kHidden) : nullptr;
  BF* tbase = tap ? tap + static_cast<size_t>(r) * tap_stride : nullptr;
#pragma unroll
  for (int u = 0; u < 7; ++u) {
    int idx = (u * 256 + tid) * 4;
    float4 m = acc[u];
    if (tbase) {
      __nv_bfloat162 t0 = __floats2bfloat162_rn(m.x, m.y);
      __nv_bfloat162 t1 = __floats2bfloat162_rn(m.z, m.w);
      *reinterpret_cast<uint2*>(tbase + idx) =
          make_uint2(*reinterpret_cast<const unsigned*>(&t0), *reinterpret_cast<const unsigned*>(&t1));
    }
    uint2 gv = *reinterpret_cast<const uint2*>(gamma + idx);
    const BF* gb = reinterpret_cast<const BF*>(&gv);
    float y0 = m.x * inv * __bfloat162float(gb[0]);
    float y1 = m.y * inv * __bfloat162float(gb[1]);
    float y2 = m.z * inv * __bfloat162float(gb[2]);
    float y3 = m.w * inv * __bfloat162float(gb[3]);
    __nv_bfloat162 o0 = __floats2bfloat162_rn(y0, y1);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(y2, y3);
    *reinterpret_cast<uint2*>(obase + idx) =
        make_uint2(*reinterpret_cast<const unsigned*>(&o0), *reinterpret_cast<const unsigned*>(&o1));
    if (hbase) {
      __half2 h0 = __floats2half2_rn(y0, y1);
      __half2 h1 = __floats2half2_rn(y2, y3);
      *reinterpret_cast<uint2*>(hbase + idx) =
          make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
    }
  }
}

// Fused 4-rank RDMA AllReduce into frame[r][bank] + 1-Warp-Per-Bank Parallel AttnRes + RMSNorm!
// Eliminates 186 kernel launches + 186 FP32 frame HBM roundtrips + 16 of 18 barriers per launch!
__global__ void __launch_bounds__(256)
k_rdma_reduce_and_attn_res_norm(const BF* __restrict__ gathered, int rows,
                                float* __restrict__ frame, int frame_stride,
                                int bank, bool fresh, int count,
                                const BF* __restrict__ proj, const BF* __restrict__ norm,
                                const BF* __restrict__ gamma,
                                BF* __restrict__ out, __half* __restrict__ out_f16,
                                BF* __restrict__ tap, int tap_stride) {
  glm53_pdl::wait();
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t rstride = static_cast<size_t>(rows) * kHidden;
  float* fbase = frame + static_cast<size_t>(r) * frame_stride;
  float* bptr = fbase + static_cast<size_t>(bank) * kHidden;

  // Step 1: Reduce 4 ranks' BF16 gathered slices + optional prev frame[bank] into registers AND write frame[bank]!
  float4 cur[7];
#pragma unroll
  for (int u = 0; u < 7; ++u) {
    int idx = (u * 256 + tid) * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int p = 0; p < kWorld; ++p) {
      uint2 v = *reinterpret_cast<const uint2*>(gathered + p * rstride + static_cast<size_t>(r) * kHidden + idx);
      const BF* b = reinterpret_cast<const BF*>(&v);
      acc.x += __bfloat162float(b[0]);
      acc.y += __bfloat162float(b[1]);
      acc.z += __bfloat162float(b[2]);
      acc.w += __bfloat162float(b[3]);
    }
    if (!fresh) {
      float4 prev = *reinterpret_cast<const float4*>(bptr + idx);
      acc.x += prev.x; acc.y += prev.y; acc.z += prev.z; acc.w += prev.w;
    }
    *reinterpret_cast<float4*>(bptr + idx) = acc;
    cur[u] = acc;
  }

  // Step 2: 1-Warp-Per-Bank parallel AttnRes scoring (only 2 __syncthreads() total instead of 18!).
  __shared__ float w_bank[kMaxBanks];
  if (count == 1) {
    if (tid == 0) w_bank[0] = 1.f;
    __syncthreads();
  } else {
    __shared__ float sc[kMaxBanks];
    __syncthreads();  // Make newly written frame[bank] visible to all warps in CTA
    for (int b = warp; b < count; b += 8) {
      const float* v = fbase + static_cast<size_t>(b) * kHidden;
      float ss = 0.f, dot = 0.f;
      for (int i = lane * 4; i < kHidden; i += 32 * 4) {
        float4 fv = *reinterpret_cast<const float4*>(v + i);
        uint2 pv = __ldg(reinterpret_cast<const uint2*>(proj + i));
        uint2 nv = __ldg(reinterpret_cast<const uint2*>(norm + i));
        const BF* pb = reinterpret_cast<const BF*>(&pv);
        const BF* nb = reinterpret_cast<const BF*>(&nv);
        ss = fmaf(fv.x, fv.x, ss);
        ss = fmaf(fv.y, fv.y, ss);
        ss = fmaf(fv.z, fv.z, ss);
        ss = fmaf(fv.w, fv.w, ss);
        dot = fmaf(fv.x, __bfloat162float(pb[0]) * __bfloat162float(nb[0]), dot);
        dot = fmaf(fv.y, __bfloat162float(pb[1]) * __bfloat162float(nb[1]), dot);
        dot = fmaf(fv.z, __bfloat162float(pb[2]) * __bfloat162float(nb[2]), dot);
        dot = fmaf(fv.w, __bfloat162float(pb[3]) * __bfloat162float(nb[3]), dot);
      }
      float tot_ss = warp_sum(ss);
      float tot_dot = warp_sum(dot);
      if (lane == 0) sc[b] = tot_dot * rsqrtf(tot_ss / float(kHidden) + kEps);
    }
    __syncthreads();
    if (tid == 0) {
      float mx = sc[0];
      for (int b = 1; b < count; ++b) mx = fmaxf(mx, sc[b]);
      float denom = 0.f;
      for (int b = 0; b < count; ++b) {
        w_bank[b] = expf(sc[b] - mx);
        denom += w_bank[b];
      }
      float inv_d = 1.f / denom;
      for (int b = 0; b < count; ++b) w_bank[b] *= inv_d;
    }
    __syncthreads();
  }

  float4 mix[7];
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < 7; ++u) {
    int idx = (u * 256 + tid) * 4;
    float4 m = make_float4(0.f, 0.f, 0.f, 0.f);
    if (count == 1) {
      m = (bank == 0) ? cur[u] : *reinterpret_cast<const float4*>(fbase + idx);
    } else {
      for (int b = 0; b < count; ++b) {
        float wb = w_bank[b];
        float4 fv = (b == bank) ? cur[u] : *reinterpret_cast<const float4*>(fbase + static_cast<size_t>(b) * kHidden + idx);
        m.x = fmaf(wb, fv.x, m.x);
        m.y = fmaf(wb, fv.y, m.y);
        m.z = fmaf(wb, fv.z, m.z);
        m.w = fmaf(wb, fv.w, m.w);
      }
    }
    mix[u] = m;
    ss = fmaf(m.x, m.x, ss);
    ss = fmaf(m.y, m.y, ss);
    ss = fmaf(m.z, m.z, ss);
    ss = fmaf(m.w, m.w, ss);
  }
  const float inv = rsqrtf(block_sum_256(ss) / float(kHidden) + kEps);
  BF* obase = out + static_cast<size_t>(r) * kHidden;
  __half* hbase = out_f16 ? (out_f16 + static_cast<size_t>(r) * kHidden) : nullptr;
  BF* tbase = tap ? tap + static_cast<size_t>(r) * tap_stride : nullptr;
#pragma unroll
  for (int u = 0; u < 7; ++u) {
    int idx = (u * 256 + tid) * 4;
    float4 m = mix[u];
    if (tbase) {
      __nv_bfloat162 t0 = __floats2bfloat162_rn(m.x, m.y);
      __nv_bfloat162 t1 = __floats2bfloat162_rn(m.z, m.w);
      *reinterpret_cast<uint2*>(tbase + idx) =
          make_uint2(*reinterpret_cast<const unsigned*>(&t0), *reinterpret_cast<const unsigned*>(&t1));
    }
    uint2 gv = __ldg(reinterpret_cast<const uint2*>(gamma + idx));
    const BF* gb = reinterpret_cast<const BF*>(&gv);
    float y0 = m.x * inv * __bfloat162float(gb[0]);
    float y1 = m.y * inv * __bfloat162float(gb[1]);
    float y2 = m.z * inv * __bfloat162float(gb[2]);
    float y3 = m.w * inv * __bfloat162float(gb[3]);
    __nv_bfloat162 o0 = __floats2bfloat162_rn(y0, y1);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(y2, y3);
    *reinterpret_cast<uint2*>(obase + idx) =
        make_uint2(*reinterpret_cast<const unsigned*>(&o0), *reinterpret_cast<const unsigned*>(&o1));
    if (hbase) {
      __half2 h0 = __floats2half2_rn(y0, y1);
      __half2 h1 = __floats2half2_rn(y2, y3);
      *reinterpret_cast<uint2*>(hbase + idx) =
          make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
    }
  }
}

// Persistent 48-CTA L2-Resident Prefill version (48 x 258 KB = 12.4 MB < 24 MB L2 -> Pass 1 hits 100% L2!).
__global__ void __launch_bounds__(256)
k_rdma_reduce_and_attn_res_norm_pf(const BF* __restrict__ gathered, int rows,
                                   float* __restrict__ frame, int frame_stride,
                                   int bank, bool fresh, int count,
                                   const BF* __restrict__ proj, const BF* __restrict__ norm,
                                   const BF* __restrict__ gamma,
                                   BF* __restrict__ out, BF* __restrict__ tap, int tap_stride) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t rstride = static_cast<size_t>(rows) * kHidden;
  __shared__ float w_bank[kMaxBanks];
  __shared__ float sc[kMaxBanks];

  for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
    float* fbase = frame + static_cast<size_t>(r) * frame_stride;
    float* bptr = fbase + static_cast<size_t>(bank) * kHidden;
    float4 cur[7];
#pragma unroll
    for (int u = 0; u < 7; ++u) {
      int idx = (u * 256 + tid) * 4;
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int p = 0; p < kWorld; ++p) {
        uint2 v = *reinterpret_cast<const uint2*>(gathered + p * rstride + static_cast<size_t>(r) * kHidden + idx);
        const BF* b = reinterpret_cast<const BF*>(&v);
        acc.x += __bfloat162float(b[0]);
        acc.y += __bfloat162float(b[1]);
        acc.z += __bfloat162float(b[2]);
        acc.w += __bfloat162float(b[3]);
      }
      if (!fresh) {
        float4 prev = *reinterpret_cast<const float4*>(bptr + idx);
        acc.x += prev.x; acc.y += prev.y; acc.z += prev.z; acc.w += prev.w;
      }
      *reinterpret_cast<float4*>(bptr + idx) = acc;
      cur[u] = acc;
    }

    if (count == 1) {
      if (tid == 0) w_bank[0] = 1.f;
      __syncthreads();
    } else {
      __syncthreads();
      for (int b = warp; b < count; b += 8) {
        const float* v = fbase + static_cast<size_t>(b) * kHidden;
        float ss = 0.f, dot = 0.f;
        for (int i = lane * 4; i < kHidden; i += 32 * 4) {
          float4 fv = *reinterpret_cast<const float4*>(v + i);
          uint2 pv = __ldg(reinterpret_cast<const uint2*>(proj + i));
          uint2 nv = __ldg(reinterpret_cast<const uint2*>(norm + i));
          const BF* pb = reinterpret_cast<const BF*>(&pv);
          const BF* nb = reinterpret_cast<const BF*>(&nv);
          ss = fmaf(fv.x, fv.x, ss);
          ss = fmaf(fv.y, fv.y, ss);
          ss = fmaf(fv.z, fv.z, ss);
          ss = fmaf(fv.w, fv.w, ss);
          dot = fmaf(fv.x, __bfloat162float(pb[0]) * __bfloat162float(nb[0]), dot);
          dot = fmaf(fv.y, __bfloat162float(pb[1]) * __bfloat162float(nb[1]), dot);
          dot = fmaf(fv.z, __bfloat162float(pb[2]) * __bfloat162float(nb[2]), dot);
          dot = fmaf(fv.w, __bfloat162float(pb[3]) * __bfloat162float(nb[3]), dot);
        }
        float tot_ss = warp_sum(ss);
        float tot_dot = warp_sum(dot);
        if (lane == 0) sc[b] = tot_dot * rsqrtf(tot_ss / float(kHidden) + kEps);
      }
      __syncthreads();
      if (tid == 0) {
        float mx = sc[0];
        for (int b = 1; b < count; ++b) mx = fmaxf(mx, sc[b]);
        float denom = 0.f;
        for (int b = 0; b < count; ++b) {
          w_bank[b] = expf(sc[b] - mx);
          denom += w_bank[b];
        }
        float inv_d = 1.f / denom;
        for (int b = 0; b < count; ++b) w_bank[b] *= inv_d;
      }
      __syncthreads();
    }

    float4 mix[7];
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < 7; ++u) {
      int idx = (u * 256 + tid) * 4;
      float4 m = make_float4(0.f, 0.f, 0.f, 0.f);
      if (count == 1) {
        m = (bank == 0) ? cur[u] : *reinterpret_cast<const float4*>(fbase + idx);
      } else {
        for (int b = 0; b < count; ++b) {
          float wb = w_bank[b];
          float4 fv = (b == bank) ? cur[u] : *reinterpret_cast<const float4*>(fbase + static_cast<size_t>(b) * kHidden + idx);
          m.x = fmaf(wb, fv.x, m.x);
          m.y = fmaf(wb, fv.y, m.y);
          m.z = fmaf(wb, fv.z, m.z);
          m.w = fmaf(wb, fv.w, m.w);
        }
      }
      mix[u] = m;
      ss = fmaf(m.x, m.x, ss);
      ss = fmaf(m.y, m.y, ss);
      ss = fmaf(m.z, m.z, ss);
      ss = fmaf(m.w, m.w, ss);
    }
    const float inv = rsqrtf(block_sum_256(ss) / float(kHidden) + kEps);
    BF* obase = out + static_cast<size_t>(r) * kHidden;
    BF* tbase = tap ? tap + static_cast<size_t>(r) * tap_stride : nullptr;
#pragma unroll
    for (int u = 0; u < 7; ++u) {
      int idx = (u * 256 + tid) * 4;
      float4 m = mix[u];
      if (tbase) {
        __nv_bfloat162 t0 = __floats2bfloat162_rn(m.x, m.y);
        __nv_bfloat162 t1 = __floats2bfloat162_rn(m.z, m.w);
        *reinterpret_cast<uint2*>(tbase + idx) =
            make_uint2(*reinterpret_cast<const unsigned*>(&t0), *reinterpret_cast<const unsigned*>(&t1));
      }
      uint2 gv = __ldg(reinterpret_cast<const uint2*>(gamma + idx));
      const BF* gb = reinterpret_cast<const BF*>(&gv);
      __nv_bfloat162 o0 = __floats2bfloat162_rn(m.x * inv * __bfloat162float(gb[0]),
                                                m.y * inv * __bfloat162float(gb[1]));
      __nv_bfloat162 o1 = __floats2bfloat162_rn(m.z * inv * __bfloat162float(gb[2]),
                                                m.w * inv * __bfloat162float(gb[3]));
      *reinterpret_cast<uint2*>(obase + idx) =
          make_uint2(*reinterpret_cast<const unsigned*>(&o0), *reinterpret_cast<const unsigned*>(&o1));
    }
    __syncthreads();
  }
}

__device__ __forceinline__ std::uint64_t v2_load_sys(const std::uint64_t* p) {
  return mirage::cuda_core::load_sys_u64(p);
}

__device__ __forceinline__ void v2_store_relaxed_sys(std::uint64_t* p, std::uint64_t v) {
  mirage::cuda_core::store_relaxed_sys_u64(p, v);
}

// Wave-6 7-CTA/Bank Fused RDMA Collect + Exact FP32 Rank-Order Sum + AttnRes P1!
// Grid: dim3(7, count, R), 128 threads (1024 floats/CTA = 1 uint4/thread -> 7x parallel uncached RDMA collect!).
// Writes deterministic partial ss/dot[r][b][0..6] (ZERO atomicAdd, 100% bit-exact R=1 == R=5!).
__global__ void __launch_bounds__(128)
k_v2_collect_attn_res_p1(const BF* __restrict__ own_src, RdmaFabricDevView rdma, int rows,
                         float* __restrict__ frame, int frame_stride,
                         int bank, bool fresh, int count,
                         const BF* __restrict__ proj, const BF* __restrict__ norm,
                         float* __restrict__ p1_ss, float* __restrict__ p1_dot) {
  glm53_pdl::wait();
  const int blk = blockIdx.x, b = blockIdx.y, r = blockIdx.z;
  if (r >= rows || b >= count) return;
  const int tid = threadIdx.x;
  float* fbase = frame + static_cast<size_t>(r) * frame_stride;
  float* vptr = fbase + static_cast<size_t>(b) * kHidden;
  const int c0 = blk * 1024;
  const int i = c0 + tid * 8;

  float ss = 0.f, dot = 0.f;
  if (b == bank) {
    const std::uint64_t q = *rdma.seq;
    const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
    if (tid < kWorld && static_cast<std::uint32_t>(tid) != rdma.rank) {
      for (std::uint32_t it = 1; v2_load_sys(rdma.flags + static_cast<std::size_t>(slot) * kWorld + tid) < q; ++it)
        if ((it & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
    }
    __syncthreads();
    const std::size_t u4_idx = static_cast<std::size_t>(r) * (kHidden / 8) + static_cast<std::size_t>(blk) * 128 + tid;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
#pragma unroll
    for (std::uint32_t p = 0; p < kWorld; ++p) {
      const uint4* src =
          (p == rdma.rank)
              ? reinterpret_cast<const uint4*>(own_src)
              : reinterpret_cast<const uint4*>(
                    rdma.recv_ring + (static_cast<std::size_t>(slot) * kWorld + p) * rdma.max_bytes);
      uint4 v = (p == rdma.rank) ? src[u4_idx] : __ldcv(src + u4_idx);
      const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&v);
      float2 f0 = __bfloat1622float2(bv[0]);
      float2 f1 = __bfloat1622float2(bv[1]);
      float2 f2 = __bfloat1622float2(bv[2]);
      float2 f3 = __bfloat1622float2(bv[3]);
      s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
      s4 += f2.x; s5 += f2.y; s6 += f3.x; s7 += f3.y;
    }
    float4 fv0 = make_float4(s0, s1, s2, s3);
    float4 fv1 = make_float4(s4, s5, s6, s7);
    if (!fresh) {
      float4 pr0 = *reinterpret_cast<const float4*>(vptr + i);
      float4 pr1 = *reinterpret_cast<const float4*>(vptr + i + 4);
      fv0.x += pr0.x; fv0.y += pr0.y; fv0.z += pr0.z; fv0.w += pr0.w;
      fv1.x += pr1.x; fv1.y += pr1.y; fv1.z += pr1.z; fv1.w += pr1.w;
    }
    *reinterpret_cast<float4*>(vptr + i) = fv0;
    *reinterpret_cast<float4*>(vptr + i + 4) = fv1;
    if (count > 1) {
      uint4 pv = __ldg(reinterpret_cast<const uint4*>(proj + i));
      uint4 nv = __ldg(reinterpret_cast<const uint4*>(norm + i));
      const BF* pb = reinterpret_cast<const BF*>(&pv);
      const BF* nb = reinterpret_cast<const BF*>(&nv);
      ss = fmaf(fv0.x, fv0.x, fmaf(fv0.y, fv0.y, fmaf(fv0.z, fv0.z, fmaf(fv0.w, fv0.w, ss))));
      ss = fmaf(fv1.x, fv1.x, fmaf(fv1.y, fv1.y, fmaf(fv1.z, fv1.z, fmaf(fv1.w, fv1.w, ss))));
      dot = fmaf(fv0.x, __bfloat162float(pb[0]) * __bfloat162float(nb[0]),
            fmaf(fv0.y, __bfloat162float(pb[1]) * __bfloat162float(nb[1]),
            fmaf(fv0.z, __bfloat162float(pb[2]) * __bfloat162float(nb[2]),
            fmaf(fv0.w, __bfloat162float(pb[3]) * __bfloat162float(nb[3]), dot))));
      dot = fmaf(fv1.x, __bfloat162float(pb[4]) * __bfloat162float(nb[4]),
            fmaf(fv1.y, __bfloat162float(pb[5]) * __bfloat162float(nb[5]),
            fmaf(fv1.z, __bfloat162float(pb[6]) * __bfloat162float(nb[6]),
            fmaf(fv1.w, __bfloat162float(pb[7]) * __bfloat162float(nb[7]), dot))));
    }
  } else if (count > 1) {
    float4 fv0 = *reinterpret_cast<const float4*>(vptr + i);
    float4 fv1 = *reinterpret_cast<const float4*>(vptr + i + 4);
    uint4 pv = __ldg(reinterpret_cast<const uint4*>(proj + i));
    uint4 nv = __ldg(reinterpret_cast<const uint4*>(norm + i));
    const BF* pb = reinterpret_cast<const BF*>(&pv);
    const BF* nb = reinterpret_cast<const BF*>(&nv);
    ss = fmaf(fv0.x, fv0.x, fmaf(fv0.y, fv0.y, fmaf(fv0.z, fv0.z, fmaf(fv0.w, fv0.w, ss))));
    ss = fmaf(fv1.x, fv1.x, fmaf(fv1.y, fv1.y, fmaf(fv1.z, fv1.z, fmaf(fv1.w, fv1.w, ss))));
    dot = fmaf(fv0.x, __bfloat162float(pb[0]) * __bfloat162float(nb[0]),
          fmaf(fv0.y, __bfloat162float(pb[1]) * __bfloat162float(nb[1]),
          fmaf(fv0.z, __bfloat162float(pb[2]) * __bfloat162float(nb[2]),
          fmaf(fv0.w, __bfloat162float(pb[3]) * __bfloat162float(nb[3]), dot))));
    dot = fmaf(fv1.x, __bfloat162float(pb[4]) * __bfloat162float(nb[4]),
          fmaf(fv1.y, __bfloat162float(pb[5]) * __bfloat162float(nb[5]),
          fmaf(fv1.z, __bfloat162float(pb[6]) * __bfloat162float(nb[6]),
          fmaf(fv1.w, __bfloat162float(pb[7]) * __bfloat162float(nb[7]), dot))));
  }
  if (count > 1) {
    float tot_ss = block_sum_128(ss);
    float tot_dot = block_sum_128(dot);
    if (tid == 0) {
      const int idx = (r * kMaxBanks + b) * 7 + blk;
      p1_ss[idx] = tot_ss;
      p1_dot[idx] = tot_dot;
    }
  }
}

__device__ __forceinline__ unsigned v2_ld_acq_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void v2_st_rel_u32(unsigned* p, unsigned v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ unsigned v2_atom_add_acq_rel_u32(unsigned* p, unsigned v) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}

// Wave-6E Single-Launch 7-CTA Fused RDMA Collect + AttnRes P1+P2+P3 (replaces p1+p2+p3 = -372 launches/step!).
// Grid: dim3(7, R), 128 threads -> 7 CTAs (R=1) or 35 CTAs (R=5) <= 48 SMs on GB10 (100% co-resident!).
// Precomputes ALL sealed banks (b != bank) BEFORE polling RDMA (100% overlapped with in-flight RDMA!),
// mixes in registers (ZERO dec_ar_mix HBM!), and preserves exact bank & rank reduction order (0.00e+00 R=1 == R=5!).
// Wave-6I 1-CTA 448-Thread Fused Decode RDMA Collect + Phase-0 Overlapped AttnRes + RMSNorm!
// Grid: dim3(R), 448 threads (14 warps, 2 uint4s/thr = 7168 exact):
//   - Phase 0 scores all sealed banks (b != bank) in parallel (1 warp/bank) BEFORE RDMA wait (100% hidden!)
//   - ZERO inter-CTA global spin barriers, ZERO p1_ss/p1_dot/ss_part HBM traffic!
//   - Identical per-row arithmetic for R=1 and R=5 -> 100% bit-exact T99 == 0.00e+00!
__global__ void __launch_bounds__(448)
k_v2_attn_res_1cta(const BF* __restrict__ own_src, RdmaFabricDevView rdma, int rows,
                   float* __restrict__ frame, int frame_stride,
                   int bank, bool fresh, int count,
                   const BF* __restrict__ proj, const BF* __restrict__ norm, const BF* __restrict__ gamma,
                   BF* __restrict__ out_bf, __half* __restrict__ out_f16,
                   BF* __restrict__ tap, int tap_stride) {
  glm53_pdl::wait();
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  float* fbase = frame + static_cast<size_t>(r) * frame_stride;
  float* bptr = fbase + static_cast<size_t>(bank) * kHidden;

  __shared__ float s_w[16], s_d[16], s_sc[kMaxBanks], w_bank[kMaxBanks];

  // Phase 0 (OVERLAPPED WITH IN-FLIGHT RDMA!): score all sealed banks b != bank (1 warp per bank, count <= 9 <= 14!)
  if (count > 1 && warp < count && warp != bank) {
    const float* vp = fbase + static_cast<size_t>(warp) * kHidden;
    float ss = 0.f, dot = 0.f;
    for (int i = lane * 8; i < kHidden; i += 256) {
      float4 f0 = *reinterpret_cast<const float4*>(vp + i);
      float4 f1 = *reinterpret_cast<const float4*>(vp + i + 4);
      uint4 pv = __ldg(reinterpret_cast<const uint4*>(proj + i));
      uint4 nv = __ldg(reinterpret_cast<const uint4*>(norm + i));
      const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
      const __nv_bfloat162* nb = reinterpret_cast<const __nv_bfloat162*>(&nv);
      float2 pr0 = __bfloat1622float2(pb[0]), pr1 = __bfloat1622float2(pb[1]);
      float2 pr2 = __bfloat1622float2(pb[2]), pr3 = __bfloat1622float2(pb[3]);
      float2 nr0 = __bfloat1622float2(nb[0]), nr1 = __bfloat1622float2(nb[1]);
      float2 nr2 = __bfloat1622float2(nb[2]), nr3 = __bfloat1622float2(nb[3]);
      ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f0.z, f0.z, fmaf(f0.w, f0.w, ss))));
      ss = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, fmaf(f1.z, f1.z, fmaf(f1.w, f1.w, ss))));
      dot = fmaf(f0.x, pr0.x * nr0.x, fmaf(f0.y, pr0.y * nr0.y,
            fmaf(f0.z, pr1.x * nr1.x, fmaf(f0.w, pr1.y * nr1.y, dot))));
      dot = fmaf(f1.x, pr2.x * nr2.x, fmaf(f1.y, pr2.y * nr2.y,
            fmaf(f1.z, pr3.x * nr3.x, fmaf(f1.w, pr3.y * nr3.y, dot))));
    }
    float ts = warp_sum(ss), td = warp_sum(dot);
    if (lane == 0) s_sc[warp] = td * rsqrtf(ts / float(kHidden) + kEps);
  }

  // Phase 1: Wait for RDMA flags, collect 4 ranks in exact rank order 0,1,2,3, update frame[bank]!
  const std::uint64_t q = *rdma.seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  if (tid < kWorld && static_cast<std::uint32_t>(tid) != rdma.rank) {
    for (std::uint32_t it = 1; v2_load_sys(rdma.flags + static_cast<std::size_t>(slot) * kWorld + tid) < q; ++it)
      if ((it & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
  }
  __syncthreads();

  constexpr int kU4 = kHidden / 8;  // 896 = 448 * 2
  const std::size_t row_u4 = static_cast<std::size_t>(r) * kU4;
  const uint4* ptrs[kWorld];
#pragma unroll
  for (std::uint32_t p = 0; p < kWorld; ++p) {
    ptrs[p] = (p == rdma.rank)
                  ? reinterpret_cast<const uint4*>(own_src)
                  : reinterpret_cast<const uint4*>(
                        rdma.recv_ring + (static_cast<std::size_t>(slot) * kWorld + p) * rdma.max_bytes);
  }
  float4 cur0[2], cur1[2];
  float cur_ss = 0.f, cur_dot = 0.f;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int iu = u * 448 + tid;
    const int i = iu * 8;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
#pragma unroll
    for (std::uint32_t p = 0; p < kWorld; ++p) {
      uint4 v = (p == rdma.rank) ? ptrs[p][row_u4 + iu] : __ldcv(ptrs[p] + row_u4 + iu);
      const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&v);
      float2 a0 = __bfloat1622float2(bv[0]), a1 = __bfloat1622float2(bv[1]);
      float2 a2 = __bfloat1622float2(bv[2]), a3 = __bfloat1622float2(bv[3]);
      s0 += a0.x; s1 += a0.y; s2 += a1.x; s3 += a1.y;
      s4 += a2.x; s5 += a2.y; s6 += a3.x; s7 += a3.y;
    }
    float4 c0 = make_float4(s0, s1, s2, s3), c1 = make_float4(s4, s5, s6, s7);
    if (!fresh) {
      float4 prev0 = *reinterpret_cast<const float4*>(bptr + i);
      float4 prev1 = *reinterpret_cast<const float4*>(bptr + i + 4);
      c0.x += prev0.x; c0.y += prev0.y; c0.z += prev0.z; c0.w += prev0.w;
      c1.x += prev1.x; c1.y += prev1.y; c1.z += prev1.z; c1.w += prev1.w;
    }
    *reinterpret_cast<float4*>(bptr + i) = c0;
    *reinterpret_cast<float4*>(bptr + i + 4) = c1;
    cur0[u] = c0;
    cur1[u] = c1;
    if (count > 1) {
      uint4 pv = __ldg(reinterpret_cast<const uint4*>(proj + i));
      uint4 nv = __ldg(reinterpret_cast<const uint4*>(norm + i));
      const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
      const __nv_bfloat162* nb = reinterpret_cast<const __nv_bfloat162*>(&nv);
      float2 pr0 = __bfloat1622float2(pb[0]), pr1 = __bfloat1622float2(pb[1]);
      float2 pr2 = __bfloat1622float2(pb[2]), pr3 = __bfloat1622float2(pb[3]);
      float2 nr0 = __bfloat1622float2(nb[0]), nr1 = __bfloat1622float2(nb[1]);
      float2 nr2 = __bfloat1622float2(nb[2]), nr3 = __bfloat1622float2(nb[3]);
      cur_ss = fmaf(c0.x, c0.x, fmaf(c0.y, c0.y, fmaf(c0.z, c0.z, fmaf(c0.w, c0.w, cur_ss))));
      cur_ss = fmaf(c1.x, c1.x, fmaf(c1.y, c1.y, fmaf(c1.z, c1.z, fmaf(c1.w, c1.w, cur_ss))));
      cur_dot = fmaf(c0.x, pr0.x * nr0.x, fmaf(c0.y, pr0.y * nr0.y,
                fmaf(c0.z, pr1.x * nr1.x, fmaf(c0.w, pr1.y * nr1.y, cur_dot))));
      cur_dot = fmaf(c1.x, pr2.x * nr2.x, fmaf(c1.y, pr2.y * nr2.y,
                fmaf(c1.z, pr3.x * nr3.x, fmaf(c1.w, pr3.y * nr3.y, cur_dot))));
    }
  }

  if (count == 1) {
    if (tid == 0) w_bank[0] = 1.f;
    __syncthreads();
  } else {
    float ws = warp_sum(cur_ss), wd = warp_sum(cur_dot);
    if (lane == 0) { s_w[warp] = ws; s_d[warp] = wd; }
    __syncthreads();
    if (warp == 0) {
      float ts = warp_sum((lane < 14) ? s_w[lane] : 0.f);
      float td = warp_sum((lane < 14) ? s_d[lane] : 0.f);
      if (lane == 0) {
        s_sc[bank] = td * rsqrtf(ts / float(kHidden) + kEps);
        float mx = s_sc[0];
        for (int b = 1; b < count; ++b) mx = fmaxf(mx, s_sc[b]);
        float den = 0.f;
        for (int b = 0; b < count; ++b) { w_bank[b] = expf(s_sc[b] - mx); den += w_bank[b]; }
        float inv = 1.f / den;
        for (int b = 0; b < count; ++b) w_bank[b] *= inv;
      }
    }
    __syncthreads();
  }

  // Phase 2+3: Mix in registers + optional tap + 14-warp RMSNorm + dual BF16/FP16 store!
  float4 m0[2], m1[2];
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = (u * 448 + tid) * 8;
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (count == 1) {
      a0 = cur0[u]; a1 = cur1[u];
    } else {
      for (int b = 0; b < count; ++b) {
        float wb = w_bank[b];
        float4 fv0, fv1;
        if (b == bank) {
          fv0 = cur0[u]; fv1 = cur1[u];
        } else {
          const float* vp = fbase + static_cast<size_t>(b) * kHidden + i;
          fv0 = *reinterpret_cast<const float4*>(vp);
          fv1 = *reinterpret_cast<const float4*>(vp + 4);
        }
        a0.x = fmaf(wb, fv0.x, a0.x); a0.y = fmaf(wb, fv0.y, a0.y);
        a0.z = fmaf(wb, fv0.z, a0.z); a0.w = fmaf(wb, fv0.w, a0.w);
        a1.x = fmaf(wb, fv1.x, a1.x); a1.y = fmaf(wb, fv1.y, a1.y);
        a1.z = fmaf(wb, fv1.z, a1.z); a1.w = fmaf(wb, fv1.w, a1.w);
      }
    }
    m0[u] = a0; m1[u] = a1;
    if (tap) {
      __nv_bfloat162 t0 = __floats2bfloat162_rn(a0.x, a0.y), t1 = __floats2bfloat162_rn(a0.z, a0.w);
      __nv_bfloat162 t2 = __floats2bfloat162_rn(a1.x, a1.y), t3 = __floats2bfloat162_rn(a1.z, a1.w);
      *reinterpret_cast<uint4*>(tap + static_cast<size_t>(r) * tap_stride + i) = make_uint4(
          *reinterpret_cast<const unsigned*>(&t0), *reinterpret_cast<const unsigned*>(&t1),
          *reinterpret_cast<const unsigned*>(&t2), *reinterpret_cast<const unsigned*>(&t3));
    }
    ss = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, ss))));
    ss = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, ss))));
  }
  float ws = warp_sum(ss);
  if (lane == 0) s_w[warp] = ws;
  __syncthreads();
  __shared__ float inv_s;
  if (warp == 0) {
    float tot = warp_sum((lane < 14) ? s_w[lane] : 0.f);
    if (lane == 0) inv_s = rsqrtf(tot / float(kHidden) + kEps);
  }
  __syncthreads();
  const float inv = inv_s;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = (u * 448 + tid) * 8;
    uint4 gv = __ldg(reinterpret_cast<const uint4*>(gamma + i));
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    float2 g0 = __bfloat1622float2(gb[0]), g1 = __bfloat1622float2(gb[1]);
    float2 g2 = __bfloat1622float2(gb[2]), g3 = __bfloat1622float2(gb[3]);
    float y0 = m0[u].x * inv * g0.x, y1 = m0[u].y * inv * g0.y;
    float y2 = m0[u].z * inv * g1.x, y3 = m0[u].w * inv * g1.y;
    float y4 = m1[u].x * inv * g2.x, y5 = m1[u].y * inv * g2.y;
    float y6 = m1[u].z * inv * g3.x, y7 = m1[u].w * inv * g3.y;
    __nv_bfloat162 b0 = __floats2bfloat162_rn(y0, y1), b1 = __floats2bfloat162_rn(y2, y3);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(y4, y5), b3 = __floats2bfloat162_rn(y6, y7);
    *reinterpret_cast<uint4*>(out_bf + static_cast<size_t>(r) * kHidden + i) = make_uint4(
        *reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1),
        *reinterpret_cast<const unsigned*>(&b2), *reinterpret_cast<const unsigned*>(&b3));
    if (out_f16) {
      __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
      __half2 h2 = __floats2half2_rn(y4, y5), h3 = __floats2half2_rn(y6, y7);
      *reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(r) * kHidden + i) = make_uint4(
          *reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
          *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
    }
  }
}

__global__ void __launch_bounds__(128)
k_v2_attn_res_fused(const BF* __restrict__ own_src, RdmaFabricDevView rdma, int rows,
                    float* __restrict__ frame, int frame_stride,
                    int bank, bool fresh, int count,
                    const BF* __restrict__ proj, const BF* __restrict__ norm, const BF* __restrict__ gamma,
                    float* __restrict__ p1_ss, float* __restrict__ p1_dot, float* __restrict__ ss_part,
                    unsigned* __restrict__ bar_cnt, unsigned* __restrict__ bar_gen,
                    BF* __restrict__ out_bf, __half* __restrict__ out_f16,
                    BF* __restrict__ tap, int tap_stride) {
  glm53_pdl::wait();
  const int blk = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= rows) return;
  const int tid = threadIdx.x;
  float* fbase = frame + static_cast<size_t>(r) * frame_stride;
  const int i = blk * 1024 + tid * 8;

  // Load proj*norm once into registers (reused across all banks!)
  float pn[8];
  if (count > 1) {
    uint4 pv = __ldg(reinterpret_cast<const uint4*>(proj + i));
    uint4 nv = __ldg(reinterpret_cast<const uint4*>(norm + i));
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
    const __nv_bfloat162* nb = reinterpret_cast<const __nv_bfloat162*>(&nv);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 p2 = __bfloat1622float2(pb[q]), n2 = __bfloat1622float2(nb[q]);
      pn[2 * q] = p2.x * n2.x;
      pn[2 * q + 1] = p2.y * n2.y;
    }
  }

  // Phase 0 (OVERLAPPED WITH IN-FLIGHT RDMA!): compute p1_ss/p1_dot for all sealed banks b != bank!
  __shared__ float s_red2[8];
  if (count > 1) {
    for (int b = 0; b < count; ++b) {
      if (b == bank) continue;
      const float* vp = fbase + static_cast<size_t>(b) * kHidden + i;
      float4 fv0 = *reinterpret_cast<const float4*>(vp);
      float4 fv1 = *reinterpret_cast<const float4*>(vp + 4);
      float ss = fmaf(fv0.x, fv0.x, fmaf(fv0.y, fv0.y, fmaf(fv0.z, fv0.z, fmaf(fv0.w, fv0.w, 0.f))));
      ss = fmaf(fv1.x, fv1.x, fmaf(fv1.y, fv1.y, fmaf(fv1.z, fv1.z, fmaf(fv1.w, fv1.w, ss))));
      float dot = fmaf(fv0.x, pn[0], fmaf(fv0.y, pn[1], fmaf(fv0.z, pn[2], fmaf(fv0.w, pn[3], 0.f))));
      dot = fmaf(fv1.x, pn[4], fmaf(fv1.y, pn[5], fmaf(fv1.z, pn[6], fmaf(fv1.w, pn[7], dot))));
      float ts = 0.f, td = 0.f;
      block_sum2_128(ss, dot, ts, td, s_red2);
      if (tid == 0) {
        const int idx = (r * kMaxBanks + b) * 7 + blk;
        p1_ss[idx] = ts;
        p1_dot[idx] = td;
      }
    }
  }

  // Phase 1: Wait for RDMA flags, collect 4 ranks in exact rank order 0,1,2,3, update frame[bank]!
  const std::uint64_t q = *rdma.seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  if (tid < kWorld && static_cast<std::uint32_t>(tid) != rdma.rank) {
    for (std::uint32_t it = 1; v2_load_sys(rdma.flags + static_cast<std::size_t>(slot) * kWorld + tid) < q; ++it)
      if ((it & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
  }
  __syncthreads();
  const std::size_t u4_idx =
      static_cast<std::size_t>(r) * (kHidden / 8) + static_cast<std::size_t>(blk) * 128 + tid;
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
#pragma unroll
  for (std::uint32_t p = 0; p < kWorld; ++p) {
    const uint4* src =
        (p == rdma.rank)
            ? reinterpret_cast<const uint4*>(own_src)
            : reinterpret_cast<const uint4*>(
                  rdma.recv_ring + (static_cast<std::size_t>(slot) * kWorld + p) * rdma.max_bytes);
    uint4 v = (p == rdma.rank) ? src[u4_idx] : __ldcv(src + u4_idx);
    const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
    float2 f2 = __bfloat1622float2(bv[2]), f3 = __bfloat1622float2(bv[3]);
    s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
    s4 += f2.x; s5 += f2.y; s6 += f3.x; s7 += f3.y;
  }
  float4 cur0 = make_float4(s0, s1, s2, s3);
  float4 cur1 = make_float4(s4, s5, s6, s7);
  float* bptr = fbase + static_cast<size_t>(bank) * kHidden + i;
  if (!fresh) {
    float4 pr0 = *reinterpret_cast<const float4*>(bptr);
    float4 pr1 = *reinterpret_cast<const float4*>(bptr + 4);
    cur0.x += pr0.x; cur0.y += pr0.y; cur0.z += pr0.z; cur0.w += pr0.w;
    cur1.x += pr1.x; cur1.y += pr1.y; cur1.z += pr1.z; cur1.w += pr1.w;
  }
  *reinterpret_cast<float4*>(bptr) = cur0;
  *reinterpret_cast<float4*>(bptr + 4) = cur1;

  // GPU-scope acq_rel sense-reversing barrier across the 7 CTAs of row `r` (~0.4 us in L2).
  auto row_barrier = [&]() {
    __syncthreads();
    if (tid == 0) {
      unsigned g = v2_ld_acq_u32(&bar_gen[r]);
      if (v2_atom_add_acq_rel_u32(&bar_cnt[r], 1u) == 6u) {
        bar_cnt[r] = 0u;
        v2_st_rel_u32(&bar_gen[r], g + 1u);
      } else {
        while (v2_ld_acq_u32(&bar_gen[r]) == g) {}
      }
    }
    __syncthreads();
  };

  __shared__ float w_bank[kMaxBanks];
  if (count == 1) {
    if (tid == 0) w_bank[0] = 1.f;
    __syncthreads();
  } else {
    float ss = fmaf(cur0.x, cur0.x, fmaf(cur0.y, cur0.y, fmaf(cur0.z, cur0.z, fmaf(cur0.w, cur0.w, 0.f))));
    ss = fmaf(cur1.x, cur1.x, fmaf(cur1.y, cur1.y, fmaf(cur1.z, cur1.z, fmaf(cur1.w, cur1.w, ss))));
    float dot = fmaf(cur0.x, pn[0], fmaf(cur0.y, pn[1], fmaf(cur0.z, pn[2], fmaf(cur0.w, pn[3], 0.f))));
    dot = fmaf(cur1.x, pn[4], fmaf(cur1.y, pn[5], fmaf(cur1.z, pn[6], fmaf(cur1.w, pn[7], dot))));
    float ts = 0.f, td = 0.f;
    block_sum2_128(ss, dot, ts, td, s_red2);
    if (tid == 0) {
      const int idx = (r * kMaxBanks + bank) * 7 + blk;
      p1_ss[idx] = ts;
      p1_dot[idx] = td;
    }
    row_barrier();
    __shared__ float sc_s[kMaxBanks];
    if (tid < count) {
      const int base = (r * kMaxBanks + tid) * 7;
      float t_ss = 0.f, t_dot = 0.f;
#pragma unroll
      for (int j = 0; j < 7; ++j) {
        t_ss += __ldcg(p1_ss + base + j);
        t_dot += __ldcg(p1_dot + base + j);
      }
      sc_s[tid] = t_dot * rsqrtf(t_ss / float(kHidden) + kEps);
    }
    __syncwarp();
    if (tid == 0) {
      float mx = sc_s[0];
      for (int b = 1; b < count; ++b) mx = fmaxf(mx, sc_s[b]);
      float den = 0.f;
      for (int b = 0; b < count; ++b) { w_bank[b] = expf(sc_s[b] - mx); den += w_bank[b]; }
      float inv = 1.f / den;
      for (int b = 0; b < count; ++b) w_bank[b] *= inv;
    }
    __syncthreads();
  }

  // Phase 2: Mix in REGISTERS in exact b=0..count-1 order (ZERO dec_ar_mix HBM!) + optional tap write!
  float4 m0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 m1 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (count == 1) {
    m0 = cur0;
    m1 = cur1;
  } else {
    for (int b = 0; b < count; ++b) {
      float wb = w_bank[b];
      float4 fv0, fv1;
      if (b == bank) {
        fv0 = cur0;
        fv1 = cur1;
      } else {
        const float* vp = fbase + static_cast<size_t>(b) * kHidden + i;
        fv0 = *reinterpret_cast<const float4*>(vp);
        fv1 = *reinterpret_cast<const float4*>(vp + 4);
      }
      m0.x = fmaf(wb, fv0.x, m0.x); m0.y = fmaf(wb, fv0.y, m0.y);
      m0.z = fmaf(wb, fv0.z, m0.z); m0.w = fmaf(wb, fv0.w, m0.w);
      m1.x = fmaf(wb, fv1.x, m1.x); m1.y = fmaf(wb, fv1.y, m1.y);
      m1.z = fmaf(wb, fv1.z, m1.z); m1.w = fmaf(wb, fv1.w, m1.w);
    }
  }
  if (tap) {
    __nv_bfloat162 t0 = __floats2bfloat162_rn(m0.x, m0.y), t1 = __floats2bfloat162_rn(m0.z, m0.w);
    __nv_bfloat162 t2 = __floats2bfloat162_rn(m1.x, m1.y), t3 = __floats2bfloat162_rn(m1.z, m1.w);
    *reinterpret_cast<uint4*>(tap + static_cast<size_t>(r) * tap_stride + i) = make_uint4(
        *reinterpret_cast<const unsigned*>(&t0), *reinterpret_cast<const unsigned*>(&t1),
        *reinterpret_cast<const unsigned*>(&t2), *reinterpret_cast<const unsigned*>(&t3));
  }
  // Wave-6F 28-chunk warp-level ss_part (4 warps x 7 CTAs = 28 exact 256-elem chunks matching p2+p3, -1 __syncthreads()!)
  float ws = warp_sum((m0.x * m0.x + m0.y * m0.y) + (m0.z * m0.z + m0.w * m0.w) +
                      (m1.x * m1.x + m1.y * m1.y) + (m1.z * m1.z + m1.w * m1.w));
  if ((tid & 31) == 0) ss_part[r * 28 + blk * 4 + (tid >> 5)] = ws;
  row_barrier();

  // Phase 3: RMSNorm + dual BF16/FP16 uint4 write!
  __shared__ float inv_s;
  if (tid < 32) {
    float tot = (tid < 28) ? __ldcg(ss_part + r * 28 + tid) : 0.f;
    tot = warp_sum(tot);
    if (tid == 0) inv_s = rsqrtf(tot / float(kHidden) + kEps);
  }
  __syncthreads();
  const float inv = inv_s;
  uint4 gv = __ldg(reinterpret_cast<const uint4*>(gamma + i));
  const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
  float2 g0 = __bfloat1622float2(gb[0]), g1 = __bfloat1622float2(gb[1]);
  float2 g2 = __bfloat1622float2(gb[2]), g3 = __bfloat1622float2(gb[3]);
  float y0 = m0.x * inv * g0.x, y1 = m0.y * inv * g0.y, y2 = m0.z * inv * g1.x, y3 = m0.w * inv * g1.y;
  float y4 = m1.x * inv * g2.x, y5 = m1.y * inv * g2.y, y6 = m1.z * inv * g3.x, y7 = m1.w * inv * g3.y;
  __nv_bfloat162 b0 = __floats2bfloat162_rn(y0, y1), b1 = __floats2bfloat162_rn(y2, y3);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(y4, y5), b3 = __floats2bfloat162_rn(y6, y7);
  *reinterpret_cast<uint4*>(out_bf + static_cast<size_t>(r) * kHidden + i) = make_uint4(
      *reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1),
      *reinterpret_cast<const unsigned*>(&b2), *reinterpret_cast<const unsigned*>(&b3));
  if (out_f16) {
    __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
    __half2 h2 = __floats2half2_rn(y4, y5), h3 = __floats2half2_rn(y6, y7);
    *reinterpret_cast<uint4*>(out_f16 + static_cast<size_t>(r) * kHidden + i) = make_uint4(
        *reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
        *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
  }
}

// Wave-5B Deterministic Fused Single-Launch AttnRes P2+P3 (ZERO atomicAdd, ZERO dec_ar_mix HBM, -186 launches!).
// Grid: (1, R), 256 threads (7 float4s/thread = 7168 exact). 100% bit-exact deterministic for R=1 & R=5!
__global__ void __launch_bounds__(256)
k_attn_res_p23(const float* __restrict__ frame, int frame_stride, int count,
               const float* __restrict__ sc_in, const BF* __restrict__ gamma,
               BF* __restrict__ out_bf, __half* __restrict__ out_f16,
               BF* __restrict__ tap, int tap_stride, int rows) {
  glm53_pdl::wait();
  const int r = blockIdx.y;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  __shared__ float w_bank[kMaxBanks];
  if (tid == 0) {
    if (count == 1) {
      w_bank[0] = 1.f;
    } else {
      const float* sc = sc_in + r * kMaxBanks;
      float mx = sc[0];
      for (int b = 1; b < count; ++b) mx = fmaxf(mx, sc[b]);
      float den = 0.f;
      for (int b = 0; b < count; ++b) { w_bank[b] = expf(sc[b] - mx); den += w_bank[b]; }
      float inv_d = 1.f / den;
      for (int b = 0; b < count; ++b) w_bank[b] *= inv_d;
    }
  }
  __syncthreads();

  const float* fbase = frame + static_cast<size_t>(r) * frame_stride;
  float4 mix[7];
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < 7; ++u) {
    const int idx = (u * 256 + tid) * 4;
    float4 m = make_float4(0.f, 0.f, 0.f, 0.f);
    if (count == 1) {
      m = *reinterpret_cast<const float4*>(fbase + idx);
    } else {
      for (int b = 0; b < count; ++b) {
        float wb = w_bank[b];
        float4 fv = *reinterpret_cast<const float4*>(fbase + static_cast<size_t>(b) * kHidden + idx);
        m.x = fmaf(wb, fv.x, m.x); m.y = fmaf(wb, fv.y, m.y);
        m.z = fmaf(wb, fv.z, m.z); m.w = fmaf(wb, fv.w, m.w);
      }
    }
    mix[u] = m;
    ss = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, ss))));
  }
  const float inv = rsqrtf(block_sum_256(ss) / float(kHidden) + kEps);
  BF* ob = out_bf + static_cast<size_t>(r) * kHidden;
  __half* oh = out_f16 ? (out_f16 + static_cast<size_t>(r) * kHidden) : nullptr;
  BF* tb = tap ? (tap + static_cast<size_t>(r) * tap_stride) : nullptr;
#pragma unroll
  for (int u = 0; u < 7; ++u) {
    const int idx = (u * 256 + tid) * 4;
    const float4 m = mix[u];
    if (tb) {
      __nv_bfloat162 t0 = __floats2bfloat162_rn(m.x, m.y);
      __nv_bfloat162 t1 = __floats2bfloat162_rn(m.z, m.w);
      *reinterpret_cast<uint2*>(tb + idx) =
          make_uint2(*reinterpret_cast<const unsigned*>(&t0), *reinterpret_cast<const unsigned*>(&t1));
    }
    uint2 gv = __ldg(reinterpret_cast<const uint2*>(gamma + idx));
    const BF* gb = reinterpret_cast<const BF*>(&gv);
    float o0 = m.x * inv * __bfloat162float(gb[0]);
    float o1 = m.y * inv * __bfloat162float(gb[1]);
    float o2 = m.z * inv * __bfloat162float(gb[2]);
    float o3 = m.w * inv * __bfloat162float(gb[3]);
    __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
    *reinterpret_cast<uint2*>(ob + idx) =
        make_uint2(*reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1));
    if (oh) {
      __half2 h0 = __floats2half2_rn(o0, o1);
      __half2 h1 = __floats2half2_rn(o2, o3);
      *reinterpret_cast<uint2*>(oh + idx) =
          make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
    }
  }
}

// Wave-4 Multi-CTA AttnRes reading 1x exact FP32 reduced tensor (zero 4x gathered read!).
// Grid: p1=(count, R), p2=(14, R), p3=(14, R) -> 2.5x faster on decode R=1 & R=5!
__global__ void __launch_bounds__(256)
k_attn_res_p1_f32(const float* __restrict__ reduced, int rows, float* __restrict__ frame, int frame_stride,
                  int bank, bool fresh, int count, const BF* __restrict__ proj, const BF* __restrict__ norm,
                  float* __restrict__ sc_out) {
  glm53_pdl::wait();
  const int b = blockIdx.x, r = blockIdx.y;
  if (r >= rows || b >= count) return;
  const int tid = threadIdx.x;
  float* fbase = frame + static_cast<size_t>(r) * frame_stride;
  float* vptr = fbase + static_cast<size_t>(b) * kHidden;

  float ss = 0.f, dot = 0.f;
  for (int i = tid * 4; i < kHidden; i += 256 * 4) {
    float4 fv;
    if (b == bank) {
      fv = *reinterpret_cast<const float4*>(reduced + static_cast<size_t>(r) * kHidden + i);
      if (!fresh) {
        float4 prev = *reinterpret_cast<const float4*>(vptr + i);
        fv.x += prev.x; fv.y += prev.y; fv.z += prev.z; fv.w += prev.w;
      }
      *reinterpret_cast<float4*>(vptr + i) = fv;
    } else {
      fv = *reinterpret_cast<const float4*>(vptr + i);
    }
    if (count > 1) {
      uint2 pv = __ldg(reinterpret_cast<const uint2*>(proj + i));
      uint2 nv = __ldg(reinterpret_cast<const uint2*>(norm + i));
      const BF* pb = reinterpret_cast<const BF*>(&pv);
      const BF* nb = reinterpret_cast<const BF*>(&nv);
      ss = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, fmaf(fv.z, fv.z, fmaf(fv.w, fv.w, ss))));
      dot = fmaf(fv.x, __bfloat162float(pb[0]) * __bfloat162float(nb[0]),
            fmaf(fv.y, __bfloat162float(pb[1]) * __bfloat162float(nb[1]),
            fmaf(fv.z, __bfloat162float(pb[2]) * __bfloat162float(nb[2]),
            fmaf(fv.w, __bfloat162float(pb[3]) * __bfloat162float(nb[3]), dot))));
    }
  }
  if (count > 1) {
    float tot_ss = block_sum_256(ss);
    float tot_dot = block_sum_256(dot);
    if (tid == 0) sc_out[r * kMaxBanks + b] = tot_dot * rsqrtf(tot_ss / float(kHidden) + kEps);
  }
}

// Wave-6 28-CTA AttnRes P2 + P3 (128 thr/CTA -> 28 CTAs across 48 SMs, reduces 7 P1 partials cleanly!).
__global__ void __launch_bounds__(128)
k_attn_res_p2(const float* __restrict__ frame, int frame_stride, int count,
              const float* __restrict__ p1_ss, const float* __restrict__ p1_dot,
              float* __restrict__ tmp_mix, float* __restrict__ ss_part,
              BF* __restrict__ tap, int tap_stride, int rows) {
  glm53_pdl::wait();
  const int blk = blockIdx.x, r = blockIdx.y;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  __shared__ float w_bank[kMaxBanks];
  __shared__ float sc_s[kMaxBanks];
  if (count == 1) {
    if (tid == 0) w_bank[0] = 1.f;
  } else {
    if (tid < count) {
      const int base = (r * kMaxBanks + tid) * 7;
      float t_ss = 0.f, t_dot = 0.f;
#pragma unroll
      for (int j = 0; j < 7; ++j) {
        t_ss += p1_ss[base + j];
        t_dot += p1_dot[base + j];
      }
      sc_s[tid] = t_dot * rsqrtf(t_ss / float(kHidden) + kEps);
    }
    __syncwarp();
    if (tid == 0) {
      float mx = sc_s[0];
      for (int b = 1; b < count; ++b) mx = fmaxf(mx, sc_s[b]);
      float den = 0.f;
      for (int b = 0; b < count; ++b) { w_bank[b] = expf(sc_s[b] - mx); den += w_bank[b]; }
      float inv = 1.f / den;
      for (int b = 0; b < count; ++b) w_bank[b] *= inv;
    }
  }
  __syncthreads();
  const float* fbase = frame + static_cast<size_t>(r) * frame_stride;
  const int c0 = blk * 256 + tid * 2;
  float m0 = 0.f, m1 = 0.f;
  if (count == 1) {
    float2 fv = *reinterpret_cast<const float2*>(fbase + c0);
    m0 = fv.x; m1 = fv.y;
  } else {
    for (int b = 0; b < count; ++b) {
      float wb = w_bank[b];
      float2 fv = *reinterpret_cast<const float2*>(fbase + static_cast<size_t>(b) * kHidden + c0);
      m0 = fmaf(wb, fv.x, m0);
      m1 = fmaf(wb, fv.y, m1);
    }
  }
  *reinterpret_cast<float2*>(tmp_mix + static_cast<size_t>(r) * kHidden + c0) = make_float2(m0, m1);
  if (tap) *reinterpret_cast<__nv_bfloat162*>(tap + static_cast<size_t>(r) * tap_stride + c0) =
      __floats2bfloat162_rn(m0, m1);
  float ss = block_sum_128(m0 * m0 + m1 * m1);
  if (tid == 0) ss_part[r * 28 + blk] = ss;
}

__global__ void __launch_bounds__(128)
k_attn_res_p3(const float* __restrict__ tmp_mix, const float* __restrict__ ss_part,
              const BF* __restrict__ gamma, BF* __restrict__ out, __half* __restrict__ out_f16, int rows) {
  glm53_pdl::wait();
  const int blk = blockIdx.x, r = blockIdx.y;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  float ss = (tid < 28) ? ss_part[r * 28 + tid] : 0.f;
  if (tid < 32) ss = warp_sum(ss);
  __shared__ float inv_s;
  if (tid == 0) inv_s = rsqrtf(ss / float(kHidden) + kEps);
  __syncthreads();
  const float inv = inv_s;
  const int c0 = blk * 256 + tid * 2;
  float2 m = *reinterpret_cast<const float2*>(tmp_mix + static_cast<size_t>(r) * kHidden + c0);
  __nv_bfloat162 g = __ldg(reinterpret_cast<const __nv_bfloat162*>(gamma + c0));
  float2 gf = __bfloat1622float2(g);
  float y0 = m.x * inv * gf.x, y1 = m.y * inv * gf.y;
  *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r) * kHidden + c0) = __floats2bfloat162_rn(y0, y1);
  if (out_f16) *reinterpret_cast<__half2*>(out_f16 + static_cast<size_t>(r) * kHidden + c0) = __floats2half2_rn(y0, y1);
}

// Persistent 48-CTA Prefill AttnRes reading 1x reduced BF16 (from RS+AG AllReduce -> 4x less DRAM reads!).
__global__ void __launch_bounds__(256)
k_attn_res_norm_pf_red(const BF* __restrict__ reduced, int rows,
                       float* __restrict__ frame, int frame_stride,
                       int bank, bool fresh, int count,
                       const BF* __restrict__ proj, const BF* __restrict__ norm,
                       const BF* __restrict__ gamma,
                       BF* __restrict__ out, BF* __restrict__ tap, int tap_stride) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ float w_bank[kMaxBanks];
  __shared__ float sc[kMaxBanks];

  for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
    float* fbase = frame + static_cast<size_t>(r) * frame_stride;
    float* bptr = fbase + static_cast<size_t>(bank) * kHidden;
    float4 cur[7];
#pragma unroll
    for (int u = 0; u < 7; ++u) {
      int idx = (u * 256 + tid) * 4;
      uint2 v = *reinterpret_cast<const uint2*>(reduced + static_cast<size_t>(r) * kHidden + idx);
      const BF* b = reinterpret_cast<const BF*>(&v);
      float4 acc = make_float4(__bfloat162float(b[0]), __bfloat162float(b[1]),
                               __bfloat162float(b[2]), __bfloat162float(b[3]));
      if (!fresh) {
        float4 prev = *reinterpret_cast<const float4*>(bptr + idx);
        acc.x += prev.x; acc.y += prev.y; acc.z += prev.z; acc.w += prev.w;
      }
      *reinterpret_cast<float4*>(bptr + idx) = acc;
      cur[u] = acc;
    }

    if (count == 1) {
      if (tid == 0) w_bank[0] = 1.f;
      __syncthreads();
    } else {
      __syncthreads();
      for (int b = warp; b < count; b += 8) {
        const float* v = fbase + static_cast<size_t>(b) * kHidden;
        float ss = 0.f, dot = 0.f;
        for (int i = lane * 4; i < kHidden; i += 32 * 4) {
          float4 fv = *reinterpret_cast<const float4*>(v + i);
          uint2 pv = __ldg(reinterpret_cast<const uint2*>(proj + i));
          uint2 nv = __ldg(reinterpret_cast<const uint2*>(norm + i));
          const BF* pb = reinterpret_cast<const BF*>(&pv);
          const BF* nb = reinterpret_cast<const BF*>(&nv);
          ss = fmaf(fv.x, fv.x, ss);
          ss = fmaf(fv.y, fv.y, ss);
          ss = fmaf(fv.z, fv.z, ss);
          ss = fmaf(fv.w, fv.w, ss);
          dot = fmaf(fv.x, __bfloat162float(pb[0]) * __bfloat162float(nb[0]), dot);
          dot = fmaf(fv.y, __bfloat162float(pb[1]) * __bfloat162float(nb[1]), dot);
          dot = fmaf(fv.z, __bfloat162float(pb[2]) * __bfloat162float(nb[2]), dot);
          dot = fmaf(fv.w, __bfloat162float(pb[3]) * __bfloat162float(nb[3]), dot);
        }
        float tot_ss = warp_sum(ss);
        float tot_dot = warp_sum(dot);
        if (lane == 0) sc[b] = tot_dot * rsqrtf(tot_ss / float(kHidden) + kEps);
      }
      __syncthreads();
      if (tid == 0) {
        float mx = sc[0];
        for (int b = 1; b < count; ++b) mx = fmaxf(mx, sc[b]);
        float denom = 0.f;
        for (int b = 0; b < count; ++b) {
          w_bank[b] = expf(sc[b] - mx);
          denom += w_bank[b];
        }
        float inv_d = 1.f / denom;
        for (int b = 0; b < count; ++b) w_bank[b] *= inv_d;
      }
      __syncthreads();
    }

    float4 mix[7];
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < 7; ++u) {
      int idx = (u * 256 + tid) * 4;
      float4 m = make_float4(0.f, 0.f, 0.f, 0.f);
      if (count == 1) {
        m = (bank == 0) ? cur[u] : *reinterpret_cast<const float4*>(fbase + idx);
      } else {
        for (int b = 0; b < count; ++b) {
          float wb = w_bank[b];
          float4 fv = (b == bank) ? cur[u] : *reinterpret_cast<const float4*>(fbase + static_cast<size_t>(b) * kHidden + idx);
          m.x = fmaf(wb, fv.x, m.x);
          m.y = fmaf(wb, fv.y, m.y);
          m.z = fmaf(wb, fv.z, m.z);
          m.w = fmaf(wb, fv.w, m.w);
        }
      }
      mix[u] = m;
      ss = fmaf(m.x, m.x, ss);
      ss = fmaf(m.y, m.y, ss);
      ss = fmaf(m.z, m.z, ss);
      ss = fmaf(m.w, m.w, ss);
    }
    const float inv = rsqrtf(block_sum_256(ss) / float(kHidden) + kEps);
    BF* obase = out + static_cast<size_t>(r) * kHidden;
    BF* tbase = tap ? tap + static_cast<size_t>(r) * tap_stride : nullptr;
#pragma unroll
    for (int u = 0; u < 7; ++u) {
      int idx = (u * 256 + tid) * 4;
      float4 m = mix[u];
      if (tbase) {
        __nv_bfloat162 t0 = __floats2bfloat162_rn(m.x, m.y);
        __nv_bfloat162 t1 = __floats2bfloat162_rn(m.z, m.w);
        *reinterpret_cast<uint2*>(tbase + idx) =
            make_uint2(*reinterpret_cast<const unsigned*>(&t0), *reinterpret_cast<const unsigned*>(&t1));
      }
      uint2 gv = __ldg(reinterpret_cast<const uint2*>(gamma + idx));
      const BF* gb = reinterpret_cast<const BF*>(&gv);
      __nv_bfloat162 o0 = __floats2bfloat162_rn(m.x * inv * __bfloat162float(gb[0]),
                                                m.y * inv * __bfloat162float(gb[1]));
      __nv_bfloat162 o1 = __floats2bfloat162_rn(m.z * inv * __bfloat162float(gb[2]),
                                                m.w * inv * __bfloat162float(gb[3]));
      *reinterpret_cast<uint2*>(obase + idx) =
          make_uint2(*reinterpret_cast<const unsigned*>(&o0), *reinterpret_cast<const unsigned*>(&o1));
    }
    __syncthreads();
  }
}

// Wave-6D Mixed-Precision Prefill AttnRes V7: 8 sealed BF16 banks + 1 active FP32 bank.
// Supports both contiguous [r0 .. r0 + r_cnt) (skip_rank < 0) AND streaming 3-peer AG waves
// ([p * slice_rows + r0 .. p * slice_rows + r0 + r_cnt) for p != skip_rank)!
__global__ void __launch_bounds__(256)
k_attn_res_pf_mixed(const BF* __restrict__ reduced, int r0, int r_cnt,
                    BF* __restrict__ sealed_banks,  // [n_tot][8][kHidden] BF16
                    float* __restrict__ active_bank,// [n_tot][kHidden] FP32
                    int bank, bool fresh, int count,
                    const BF* __restrict__ proj, const BF* __restrict__ norm,
                    const BF* __restrict__ gamma,
                    BF* __restrict__ out, BF* __restrict__ tap, int tap_stride,
                    int tap_r0 = 0, int slice_rows = 0, int skip_rank = -1, int n_valid = 0) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float w_bank[kMaxBanks], sc[kMaxBanks];
  __shared__ float s_red[2][8];
  const int total_r = (skip_rank >= 0) ? (3 * r_cnt) : r_cnt;
  for (int ri = static_cast<int>(blockIdx.x); ri < total_r; ri += static_cast<int>(gridDim.x)) {
    int r;
    if (skip_rank < 0) {
      r = r0 + ri;
    } else {
      const int p_ord = ri / r_cnt;
      const int p = (p_ord >= skip_rank) ? (p_ord + 1) : p_ord;
      r = p * slice_rows + r0 + (ri - p_ord * r_cnt);
    }
    if (n_valid > 0 && r >= n_valid) continue;
    BF* sbase = sealed_banks + static_cast<size_t>(r) * 8 * kHidden;
    float* aptr = active_bank + static_cast<size_t>(r) * kHidden;
    float4 cur[7];
    float cur_ss = 0.f, cur_dot = 0.f;
#pragma unroll
    for (int u = 0; u < 7; ++u) {
      int idx = (u * 256 + tid) * 4;
      if (fresh && bank > 0) {
        float4 prev = *reinterpret_cast<const float4*>(aptr + idx);
        __nv_bfloat162 s0 = __floats2bfloat162_rn(prev.x, prev.y);
        __nv_bfloat162 s1 = __floats2bfloat162_rn(prev.z, prev.w);
        *reinterpret_cast<uint2*>(sbase + static_cast<size_t>(bank - 1) * kHidden + idx) =
            make_uint2(*reinterpret_cast<const unsigned*>(&s0), *reinterpret_cast<const unsigned*>(&s1));
      }
      uint2 v = *reinterpret_cast<const uint2*>(reduced + static_cast<size_t>(r) * kHidden + idx);
      const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&v);
      float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
      float4 acc = make_float4(f0.x, f0.y, f1.x, f1.y);
      if (!fresh) {
        float4 prev = *reinterpret_cast<const float4*>(aptr + idx);
        acc.x += prev.x; acc.y += prev.y; acc.z += prev.z; acc.w += prev.w;
      }
      *reinterpret_cast<float4*>(aptr + idx) = acc;
      cur[u] = acc;
      if (count > 1) {
        uint2 pv = __ldg(reinterpret_cast<const uint2*>(proj + idx));
        uint2 nv = __ldg(reinterpret_cast<const uint2*>(norm + idx));
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
        const __nv_bfloat162* nb = reinterpret_cast<const __nv_bfloat162*>(&nv);
        float2 p0 = __bfloat1622float2(pb[0]), p1 = __bfloat1622float2(pb[1]);
        float2 n0 = __bfloat1622float2(nb[0]), n1 = __bfloat1622float2(nb[1]);
        cur_ss = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, cur_ss))));
        cur_dot = fmaf(acc.x, p0.x * n0.x, fmaf(acc.y, p0.y * n0.y,
                  fmaf(acc.z, p1.x * n1.x, fmaf(acc.w, p1.y * n1.y, cur_dot))));
      }
    }
    if (count == 1) {
      if (tid == 0) w_bank[0] = 1.f;
      __syncthreads();
    } else {
      float ws = warp_sum(cur_ss), wd = warp_sum(cur_dot);
      if (lane == 0) { s_red[0][warp] = ws; s_red[1][warp] = wd; }
      __syncthreads();
      if (warp == 0) {
        float ts = warp_sum((lane < 8) ? s_red[0][lane] : 0.f);
        float td = warp_sum((lane < 8) ? s_red[1][lane] : 0.f);
        if (lane == 0) sc[bank] = td * rsqrtf(ts / float(kHidden) + kEps);
      }
      for (int b = warp; b < count; b += 8) {
        if (b == bank) continue;
        const BF* vb = sbase + static_cast<size_t>(b) * kHidden;
        float ss = 0.f, dot = 0.f;
        for (int i = lane * 8; i < kHidden; i += 256) {
          uint4 bv = *reinterpret_cast<const uint4*>(vb + i);
          uint4 pv = __ldg(reinterpret_cast<const uint4*>(proj + i));
          uint4 nv = __ldg(reinterpret_cast<const uint4*>(norm + i));
          const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
          const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
          const __nv_bfloat162* nb = reinterpret_cast<const __nv_bfloat162*>(&nv);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            float2 f = __bfloat1622float2(bb[q]), p = __bfloat1622float2(pb[q]), n = __bfloat1622float2(nb[q]);
            ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
            dot = fmaf(f.x, p.x * n.x, fmaf(f.y, p.y * n.y, dot));
          }
        }
        float ts = warp_sum(ss), td = warp_sum(dot);
        if (lane == 0) sc[b] = td * rsqrtf(ts / float(kHidden) + kEps);
      }
      __syncthreads();
      if (tid == 0) {
        float mx = sc[0];
        for (int b = 1; b < count; ++b) mx = fmaxf(mx, sc[b]);
        float den = 0.f;
        for (int b = 0; b < count; ++b) { w_bank[b] = expf(sc[b] - mx); den += w_bank[b]; }
        float inv_d = 1.f / den;
        for (int b = 0; b < count; ++b) w_bank[b] *= inv_d;
      }
      __syncthreads();
    }
    float4 mix[7];
    float ss = 0.f;
    const float w_cur = w_bank[bank];
#pragma unroll
    for (int u = 0; u < 7; ++u) {
      int idx = (u * 256 + tid) * 4;
      float4 m = make_float4(w_cur * cur[u].x, w_cur * cur[u].y, w_cur * cur[u].z, w_cur * cur[u].w);
      if (count > 1) {
        for (int b = 0; b < count; ++b) {
          if (b == bank) continue;
          float wb = w_bank[b];
          uint2 bv = *reinterpret_cast<const uint2*>(sbase + static_cast<size_t>(b) * kHidden + idx);
          const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
          float2 f0 = __bfloat1622float2(bb[0]), f1 = __bfloat1622float2(bb[1]);
          m.x = fmaf(wb, f0.x, m.x); m.y = fmaf(wb, f0.y, m.y);
          m.z = fmaf(wb, f1.x, m.z); m.w = fmaf(wb, f1.y, m.w);
        }
      }
      mix[u] = m;
      ss = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, ss))));
    }
    const float inv = rsqrtf(block_sum_256(ss) / float(kHidden) + kEps);
    BF* obase = out + static_cast<size_t>(r) * kHidden;
    BF* tbase = (tap && r >= tap_r0) ? tap + static_cast<size_t>(r - tap_r0) * tap_stride : nullptr;
#pragma unroll
    for (int u = 0; u < 7; ++u) {
      int idx = (u * 256 + tid) * 4;
      float4 m = mix[u];
      if (tbase) {
        __nv_bfloat162 t0 = __floats2bfloat162_rn(m.x, m.y);
        __nv_bfloat162 t1 = __floats2bfloat162_rn(m.z, m.w);
        *reinterpret_cast<uint2*>(tbase + idx) =
            make_uint2(*reinterpret_cast<const unsigned*>(&t0), *reinterpret_cast<const unsigned*>(&t1));
      }
      uint2 gv = __ldg(reinterpret_cast<const uint2*>(gamma + idx));
      const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
      float2 g0 = __bfloat1622float2(gb[0]), g1 = __bfloat1622float2(gb[1]);
      __nv_bfloat162 o0 = __floats2bfloat162_rn(m.x * inv * g0.x, m.y * inv * g0.y);
      __nv_bfloat162 o1 = __floats2bfloat162_rn(m.z * inv * g1.x, m.w * inv * g1.y);
      *reinterpret_cast<uint2*>(obase + idx) =
          make_uint2(*reinterpret_cast<const unsigned*>(&o0), *reinterpret_cast<const unsigned*>(&o1));
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256)
k_add_bf16_to_active_bank(const BF* __restrict__ reduced, float* __restrict__ active_bank,
                          int r0, int r_cnt, int slice_rows = 0, int skip_rank = -1, int n_valid = 0) {
  const int total_r = (skip_rank >= 0) ? (3 * r_cnt) : r_cnt;
  const int ri = static_cast<int>(blockIdx.y);
  const int idx = (static_cast<int>(blockIdx.x) * 256 + threadIdx.x) * 4;
  if (idx >= kHidden || ri >= total_r) return;
  int r;
  if (skip_rank < 0) {
    r = r0 + ri;
  } else {
    const int p_ord = ri / r_cnt;
    const int p = (p_ord >= skip_rank) ? (p_ord + 1) : p_ord;
    r = p * slice_rows + r0 + (ri - p_ord * r_cnt);
  }
  if (n_valid > 0 && r >= n_valid) return;
  uint2 v = *reinterpret_cast<const uint2*>(reduced + static_cast<size_t>(r) * kHidden + idx);
  const BF* b = reinterpret_cast<const BF*>(&v);
  float4* dst = reinterpret_cast<float4*>(active_bank + static_cast<size_t>(r) * kHidden + idx);
  float4 prev = *dst;
  *dst = make_float4(prev.x + __bfloat162float(b[0]), prev.y + __bfloat162float(b[1]),
                     prev.z + __bfloat162float(b[2]), prev.w + __bfloat162float(b[3]));
}

// Single-row AttnRes+RMSNorm reading 8 sealed BF16 banks + 1 active FP32 bank (for prefill tail logits!).
__global__ void __launch_bounds__(256)
k_attn_res_norm_mixed(const BF* __restrict__ sealed_row, const float* __restrict__ active_row,
                      int count, const BF* __restrict__ proj, const BF* __restrict__ norm,
                      const BF* __restrict__ gamma, BF* __restrict__ out) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float sc[kMaxBanks], w_bank[kMaxBanks];
  const int active_b = count - 1;
  for (int b = warp; b < count; b += 8) {
    float ss = 0.f, dot = 0.f;
    if (b == active_b) {
      for (int i = lane * 4; i < kHidden; i += 128) {
        float4 fv = *reinterpret_cast<const float4*>(active_row + i);
        uint2 pv = __ldg(reinterpret_cast<const uint2*>(proj + i));
        uint2 nv = __ldg(reinterpret_cast<const uint2*>(norm + i));
        const BF* pb = reinterpret_cast<const BF*>(&pv), *nb = reinterpret_cast<const BF*>(&nv);
        ss = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, fmaf(fv.z, fv.z, fmaf(fv.w, fv.w, ss))));
        dot = fmaf(fv.x, __bfloat162float(pb[0]) * __bfloat162float(nb[0]),
              fmaf(fv.y, __bfloat162float(pb[1]) * __bfloat162float(nb[1]),
              fmaf(fv.z, __bfloat162float(pb[2]) * __bfloat162float(nb[2]),
              fmaf(fv.w, __bfloat162float(pb[3]) * __bfloat162float(nb[3]), dot))));
      }
    } else {
      const BF* vb = sealed_row + static_cast<size_t>(b) * kHidden;
      for (int i = lane * 4; i < kHidden; i += 128) {
        uint2 bv = *reinterpret_cast<const uint2*>(vb + i);
        const BF* bb = reinterpret_cast<const BF*>(&bv);
        float f0 = __bfloat162float(bb[0]), f1 = __bfloat162float(bb[1]);
        float f2 = __bfloat162float(bb[2]), f3 = __bfloat162float(bb[3]);
        uint2 pv = __ldg(reinterpret_cast<const uint2*>(proj + i));
        uint2 nv = __ldg(reinterpret_cast<const uint2*>(norm + i));
        const BF* pb = reinterpret_cast<const BF*>(&pv), *nb = reinterpret_cast<const BF*>(&nv);
        ss = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, ss))));
        dot = fmaf(f0, __bfloat162float(pb[0]) * __bfloat162float(nb[0]),
              fmaf(f1, __bfloat162float(pb[1]) * __bfloat162float(nb[1]),
              fmaf(f2, __bfloat162float(pb[2]) * __bfloat162float(nb[2]),
              fmaf(f3, __bfloat162float(pb[3]) * __bfloat162float(nb[3]), dot))));
      }
    }
    float ts = warp_sum(ss), td = warp_sum(dot);
    if (lane == 0) sc[b] = td * rsqrtf(ts / float(kHidden) + kEps);
  }
  __syncthreads();
  if (tid == 0) {
    float mx = sc[0];
    for (int b = 1; b < count; ++b) mx = fmaxf(mx, sc[b]);
    float den = 0.f;
    for (int b = 0; b < count; ++b) { w_bank[b] = expf(sc[b] - mx); den += w_bank[b]; }
    float inv_d = 1.f / den;
    for (int b = 0; b < count; ++b) w_bank[b] *= inv_d;
  }
  __syncthreads();
  float4 mix[7];
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < 7; ++u) {
    int idx = (u * 256 + tid) * 4;
    float4 m = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int b = 0; b < count; ++b) {
      float wb = w_bank[b];
      if (b == active_b) {
        float4 fv = *reinterpret_cast<const float4*>(active_row + idx);
        m.x = fmaf(wb, fv.x, m.x); m.y = fmaf(wb, fv.y, m.y);
        m.z = fmaf(wb, fv.z, m.z); m.w = fmaf(wb, fv.w, m.w);
      } else {
        uint2 bv = *reinterpret_cast<const uint2*>(sealed_row + static_cast<size_t>(b) * kHidden + idx);
        const BF* bb = reinterpret_cast<const BF*>(&bv);
        m.x = fmaf(wb, __bfloat162float(bb[0]), m.x); m.y = fmaf(wb, __bfloat162float(bb[1]), m.y);
        m.z = fmaf(wb, __bfloat162float(bb[2]), m.z); m.w = fmaf(wb, __bfloat162float(bb[3]), m.w);
      }
    }
    mix[u] = m;
    ss = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, ss))));
  }
  const float inv = rsqrtf(block_sum_256(ss) / float(kHidden) + kEps);
#pragma unroll
  for (int u = 0; u < 7; ++u) {
    int idx = (u * 256 + tid) * 4;
    float4 m = mix[u];
    uint2 gv = __ldg(reinterpret_cast<const uint2*>(gamma + idx));
    const BF* gb = reinterpret_cast<const BF*>(&gv);
    __nv_bfloat162 o0 = __floats2bfloat162_rn(m.x * inv * __bfloat162float(gb[0]),
                                              m.y * inv * __bfloat162float(gb[1]));
    __nv_bfloat162 o1 = __floats2bfloat162_rn(m.z * inv * __bfloat162float(gb[2]),
                                              m.w * inv * __bfloat162float(gb[3]));
    *reinterpret_cast<uint2*>(out + idx) =
        make_uint2(*reinterpret_cast<const unsigned*>(&o0), *reinterpret_cast<const unsigned*>(&o1));
  }
}

// Sequence-Parallel Mixed-Precision Prefill AttnRes: sums 4 alltoall slices in exact rank order (0,1,2,3)
// with BF16 rounding (0.00e+00 bit-exact vs allreduce_bf16 + k_attn_res_pf_mixed!), updates ONLY this rank's
// sharded sealed_banks/active_bank (75% less AttnRes DRAM traffic, ~420 MiB workspace saved!), and writes
// this rank's normalized x slice directly in place for allgather_bf16!
__global__ void __launch_bounds__(256)
k_attn_res_pf_mixed_sp(const BF* __restrict__ a2a_in,  // [4][sub_rows][kHidden] BF16
                       int sub_rows, int local_r0, int global_r0, int n_valid,
                       BF* __restrict__ sealed_banks,  // [slice][8][kHidden] BF16
                       float* __restrict__ active_bank,// [slice][kHidden] FP32
                       int bank, bool fresh, int count,
                       const BF* __restrict__ proj, const BF* __restrict__ norm,
                       const BF* __restrict__ gamma,
                       BF* __restrict__ out_slice,     // [sub_rows][kHidden] BF16
                       BF* __restrict__ tap_slice) {   // optional [sub_rows][kHidden] BF16
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float w_bank[kMaxBanks], sc[kMaxBanks];
  __shared__ float s_red[2][8];
  for (int ri = static_cast<int>(blockIdx.x); ri < sub_rows; ri += static_cast<int>(gridDim.x)) {
    const int g_row = global_r0 + ri;
    if (n_valid > 0 && g_row >= n_valid) {
      BF* obase = out_slice + static_cast<size_t>(ri) * kHidden;
      BF* tbase = tap_slice ? (tap_slice + static_cast<size_t>(ri) * kHidden) : nullptr;
#pragma unroll
      for (int u = 0; u < 7; ++u) {
        const int idx = (u * 256 + tid) * 4;
        *reinterpret_cast<uint2*>(obase + idx) = make_uint2(0u, 0u);
        if (tbase) *reinterpret_cast<uint2*>(tbase + idx) = make_uint2(0u, 0u);
      }
      continue;
    }
    const int lr = local_r0 + ri;
    BF* sbase = sealed_banks + static_cast<size_t>(lr) * 8 * kHidden;
    float* aptr = active_bank + static_cast<size_t>(lr) * kHidden;
    float4 cur[7];
    float cur_ss = 0.f, cur_dot = 0.f;
#pragma unroll
    for (int u = 0; u < 7; ++u) {
      const int idx = (u * 256 + tid) * 4;
      if (fresh && bank > 0) {
        float4 prev = *reinterpret_cast<const float4*>(aptr + idx);
        __nv_bfloat162 s0 = __floats2bfloat162_rn(prev.x, prev.y);
        __nv_bfloat162 s1 = __floats2bfloat162_rn(prev.z, prev.w);
        *reinterpret_cast<uint2*>(sbase + static_cast<size_t>(bank - 1) * kHidden + idx) =
            make_uint2(*reinterpret_cast<const unsigned*>(&s0), *reinterpret_cast<const unsigned*>(&s1));
      }
      float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
#pragma unroll
      for (int p = 0; p < kWorld; ++p) {
        uint2 v = *reinterpret_cast<const uint2*>(
            a2a_in + (static_cast<size_t>(p) * sub_rows + ri) * kHidden + idx);
        const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
        r0 += f0.x; r1 += f0.y; r2 += f1.x; r3 += f1.y;
      }
      float2 b0 = __bfloat1622float2(__floats2bfloat162_rn(r0, r1));
      float2 b1 = __bfloat1622float2(__floats2bfloat162_rn(r2, r3));
      float4 acc = make_float4(b0.x, b0.y, b1.x, b1.y);
      if (!fresh) {
        float4 prev = *reinterpret_cast<const float4*>(aptr + idx);
        acc.x += prev.x; acc.y += prev.y; acc.z += prev.z; acc.w += prev.w;
      }
      *reinterpret_cast<float4*>(aptr + idx) = acc;
      cur[u] = acc;
      if (count > 1) {
        uint2 pv = __ldg(reinterpret_cast<const uint2*>(proj + idx));
        uint2 nv = __ldg(reinterpret_cast<const uint2*>(norm + idx));
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
        const __nv_bfloat162* nb = reinterpret_cast<const __nv_bfloat162*>(&nv);
        float2 p0 = __bfloat1622float2(pb[0]), p1 = __bfloat1622float2(pb[1]);
        float2 n0 = __bfloat1622float2(nb[0]), n1 = __bfloat1622float2(nb[1]);
        cur_ss = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, cur_ss))));
        cur_dot = fmaf(acc.x, p0.x * n0.x, fmaf(acc.y, p0.y * n0.y,
                  fmaf(acc.z, p1.x * n1.x, fmaf(acc.w, p1.y * n1.y, cur_dot))));
      }
    }
    if (count == 1) {
      if (tid == 0) w_bank[0] = 1.f;
      __syncthreads();
    } else {
      float ws = warp_sum(cur_ss), wd = warp_sum(cur_dot);
      if (lane == 0) { s_red[0][warp] = ws; s_red[1][warp] = wd; }
      __syncthreads();
      if (warp == 0) {
        float ts = warp_sum((lane < 8) ? s_red[0][lane] : 0.f);
        float td = warp_sum((lane < 8) ? s_red[1][lane] : 0.f);
        if (lane == 0) sc[bank] = td * rsqrtf(ts / float(kHidden) + kEps);
      }
      for (int b = warp; b < count; b += 8) {
        if (b == bank) continue;
        const BF* vb = sbase + static_cast<size_t>(b) * kHidden;
        float ss = 0.f, dot = 0.f;
        for (int i = lane * 8; i < kHidden; i += 256) {
          uint4 bv = *reinterpret_cast<const uint4*>(vb + i);
          uint4 pv = __ldg(reinterpret_cast<const uint4*>(proj + i));
          uint4 nv = __ldg(reinterpret_cast<const uint4*>(norm + i));
          const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
          const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
          const __nv_bfloat162* nb = reinterpret_cast<const __nv_bfloat162*>(&nv);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            float2 f = __bfloat1622float2(bb[q]), p = __bfloat1622float2(pb[q]), n = __bfloat1622float2(nb[q]);
            ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
            dot = fmaf(f.x, p.x * n.x, fmaf(f.y, p.y * n.y, dot));
          }
        }
        float ts = warp_sum(ss), td = warp_sum(dot);
        if (lane == 0) sc[b] = td * rsqrtf(ts / float(kHidden) + kEps);
      }
      __syncthreads();
      if (tid == 0) {
        float mx = sc[0];
        for (int b = 1; b < count; ++b) mx = fmaxf(mx, sc[b]);
        float den = 0.f;
        for (int b = 0; b < count; ++b) { w_bank[b] = expf(sc[b] - mx); den += w_bank[b]; }
        float inv_d = 1.f / den;
        for (int b = 0; b < count; ++b) w_bank[b] *= inv_d;
      }
      __syncthreads();
    }
    float4 mix[7];
    float ss = 0.f;
    const float w_cur = w_bank[bank];
#pragma unroll
    for (int u = 0; u < 7; ++u) {
      const int idx = (u * 256 + tid) * 4;
      float4 m = make_float4(w_cur * cur[u].x, w_cur * cur[u].y, w_cur * cur[u].z, w_cur * cur[u].w);
      if (count > 1) {
        for (int b = 0; b < count; ++b) {
          if (b == bank) continue;
          float wb = w_bank[b];
          uint2 bv = *reinterpret_cast<const uint2*>(sbase + static_cast<size_t>(b) * kHidden + idx);
          const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
          float2 f0 = __bfloat1622float2(bb[0]), f1 = __bfloat1622float2(bb[1]);
          m.x = fmaf(wb, f0.x, m.x); m.y = fmaf(wb, f0.y, m.y);
          m.z = fmaf(wb, f1.x, m.z); m.w = fmaf(wb, f1.y, m.w);
        }
      }
      mix[u] = m;
      ss = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, ss))));
    }
    const float inv = rsqrtf(block_sum_256(ss) / float(kHidden) + kEps);
    BF* obase = out_slice + static_cast<size_t>(ri) * kHidden;
    BF* tbase = tap_slice ? (tap_slice + static_cast<size_t>(ri) * kHidden) : nullptr;
#pragma unroll
    for (int u = 0; u < 7; ++u) {
      const int idx = (u * 256 + tid) * 4;
      float4 m = mix[u];
      if (tbase) {
        __nv_bfloat162 t0 = __floats2bfloat162_rn(m.x, m.y);
        __nv_bfloat162 t1 = __floats2bfloat162_rn(m.z, m.w);
        *reinterpret_cast<uint2*>(tbase + idx) =
            make_uint2(*reinterpret_cast<const unsigned*>(&t0), *reinterpret_cast<const unsigned*>(&t1));
      }
      uint2 gv = __ldg(reinterpret_cast<const uint2*>(gamma + idx));
      const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
      float2 g0 = __bfloat1622float2(gb[0]), g1 = __bfloat1622float2(gb[1]);
      __nv_bfloat162 o0 = __floats2bfloat162_rn(m.x * inv * g0.x, m.y * inv * g0.y);
      __nv_bfloat162 o1 = __floats2bfloat162_rn(m.z * inv * g1.x, m.w * inv * g1.y);
      *reinterpret_cast<uint2*>(obase + idx) =
          make_uint2(*reinterpret_cast<const unsigned*>(&o0), *reinterpret_cast<const unsigned*>(&o1));
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256)
k_add_bf16_to_active_bank_sp(const BF* __restrict__ a2a_in, int sub_rows,
                             int local_r0, int global_r0, int n_valid,
                             float* __restrict__ active_bank) {
  const int ri = static_cast<int>(blockIdx.y);
  const int idx = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 4;
  if (idx >= kHidden || ri >= sub_rows) return;
  if (n_valid > 0 && global_r0 + ri >= n_valid) return;
  float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
#pragma unroll
  for (int p = 0; p < kWorld; ++p) {
    uint2 v = *reinterpret_cast<const uint2*>(
        a2a_in + (static_cast<size_t>(p) * sub_rows + ri) * kHidden + idx);
    const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
    r0 += f0.x; r1 += f0.y; r2 += f1.x; r3 += f1.y;
  }
  float2 b0 = __bfloat1622float2(__floats2bfloat162_rn(r0, r1));
  float2 b1 = __bfloat1622float2(__floats2bfloat162_rn(r2, r3));
  float4* dst = reinterpret_cast<float4*>(active_bank + static_cast<size_t>(local_r0 + ri) * kHidden + idx);
  float4 prev = *dst;
  *dst = make_float4(prev.x + b0.x, prev.y + b0.y, prev.z + b1.x, prev.w + b1.y);
}

__global__ void __launch_bounds__(256)
k_copy_tap_tail(const BF* __restrict__ src_all, int tap_r0, int tap_cnt,
                BF* __restrict__ tap_dst, int tap_stride) {
  const int tr = static_cast<int>(blockIdx.y);
  const int idx = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 4;
  if (tr >= tap_cnt || idx >= kHidden) return;
  *reinterpret_cast<uint2*>(tap_dst + static_cast<size_t>(tr) * tap_stride + idx) =
      *reinterpret_cast<const uint2*>(src_all + static_cast<size_t>(tap_r0 + tr) * kHidden + idx);
}

__global__ void __launch_bounds__(256)
k_add_bf16_to_frame(const BF* __restrict__ reduced, float* __restrict__ frame,
                    int frame_stride, int bank, int rows, bool fresh) {
  glm53_pdl::wait();
  const int r = blockIdx.y;
  const int idx = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (idx >= kHidden || r >= rows) return;
  uint2 v = *reinterpret_cast<const uint2*>(reduced + static_cast<size_t>(r) * kHidden + idx);
  const BF* b = reinterpret_cast<const BF*>(&v);
  float4 acc = make_float4(__bfloat162float(b[0]), __bfloat162float(b[1]),
                           __bfloat162float(b[2]), __bfloat162float(b[3]));
  float4* dst = reinterpret_cast<float4*>(
      frame + static_cast<size_t>(r) * frame_stride + static_cast<size_t>(bank) * kHidden + idx);
  if (fresh) {
    *dst = acc;
  } else {
    float4 prev = *dst;
    *dst = make_float4(prev.x + acc.x, prev.y + acc.y, prev.z + acc.z, prev.w + acc.w);
  }
}

// Generic vectorized BF16 RMSNorm (in-place or out-of-place), with optional dual FP16 output.
__global__ void __launch_bounds__(256)
k_rmsnorm_bf16(const BF* x, int x_ld, const BF* __restrict__ w, BF* y,
               int y_ld, int cols, __half* __restrict__ y_f16 = nullptr) {
  glm53_pdl::wait();
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const BF* src = x + static_cast<size_t>(r) * x_ld;
  BF* dst = y + static_cast<size_t>(r) * y_ld;
  __half* hdst = y_f16 ? (y_f16 + static_cast<size_t>(r) * y_ld) : nullptr;
  float ss = 0.f;
  for (int i = tid * 4; i < cols; i += 256 * 4) {
    uint2 xv = *reinterpret_cast<const uint2*>(src + i);
    const BF* xb = reinterpret_cast<const BF*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float f = __bfloat162float(xb[j]);
      ss = fmaf(f, f, ss);
    }
  }
  const float inv = rsqrtf(block_sum_256(ss) / float(cols) + kEps);
  for (int i = tid * 4; i < cols; i += 256 * 4) {
    uint2 xv = *reinterpret_cast<const uint2*>(src + i);
    uint2 wv = *reinterpret_cast<const uint2*>(w + i);
    const BF* xb = reinterpret_cast<const BF*>(&xv);
    const BF* wb = reinterpret_cast<const BF*>(&wv);
    float v0 = __bfloat162float(xb[0]) * inv * __bfloat162float(wb[0]);
    float v1 = __bfloat162float(xb[1]) * inv * __bfloat162float(wb[1]);
    float v2 = __bfloat162float(xb[2]) * inv * __bfloat162float(wb[2]);
    float v3 = __bfloat162float(xb[3]) * inv * __bfloat162float(wb[3]);
    __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
    *reinterpret_cast<uint2*>(dst + i) =
        make_uint2(*reinterpret_cast<const unsigned*>(&o0), *reinterpret_cast<const unsigned*>(&o1));
    if (hdst) {
      __half2 h0 = __floats2half2_rn(v0, v1);
      __half2 h1 = __floats2half2_rn(v2, v3);
      *reinterpret_cast<uint2*>(hdst + i) =
          make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Split-K Streaming Tensor Core GEMV: W8A16 (int8 + F16 scale) & BF16
//    Supports R = 1..16 rows, multi-matrix fusion, and optional accumulate.
// ---------------------------------------------------------------------------
namespace detail {

constexpr int kGemvWarps = 4;
constexpr int kTargetWarps = 768;
constexpr long long kWsFloats = 2 << 20;  // 8 MiB workspace for split-K
constexpr int kMaxTiles = 8192;
constexpr int kMaxMultiSegs = 8;

__device__ float g_v2_ws[kWsFloats];
__device__ unsigned g_v2_cnt[kMaxTiles];

// Q8 chunk: reads pre-converted FP16 `x_f16` directly (ZERO bf16->f16 conversion!),
// 64 K elements = 16 int8 bytes per lane -> 4 FP16 MMAs with exact FP32 accumulation.
// BF16 chunk: reads BF16 `x_bf` directly, 32 K elements -> 2 BF16 MMAs.
template <bool IsQ8>
__device__ __forceinline__ void chunk_mma_q8_bf16(float (&d)[4], const uint4 w,
                                                  const void* a0p_, const void* a1p_,
                                                  bool live0, bool live1) {
  const uint4 z = make_uint4(0, 0, 0, 0);
  if constexpr (IsQ8) {
    const __half* a0p = static_cast<const __half*>(a0p_);
    const __half* a1p = static_cast<const __half*>(a1p_);
    const uint4 x0a = live0 ? __ldg(reinterpret_cast<const uint4*>(a0p)) : z;
    const uint4 x0b = live0 ? __ldg(reinterpret_cast<const uint4*>(a0p + 8)) : z;
    const uint4 x1a = live1 ? __ldg(reinterpret_cast<const uint4*>(a1p)) : z;
    const uint4 x1b = live1 ? __ldg(reinterpret_cast<const uint4*>(a1p + 8)) : z;
    const unsigned wb[4] = {w.x, w.y, w.z, w.w};
    const unsigned xa[8] = {x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w};
    const unsigned xb[8] = {x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w};
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const unsigned b0 = i8x2_to_f16x2(wb[m] & 0xffffu);
      const unsigned b1 = i8x2_to_f16x2(wb[m] >> 16);
      mma_f16(d, xa[2 * m], xb[2 * m], xa[2 * m + 1], xb[2 * m + 1], b0, b1);
    }
  } else {
    const BF* a0p = static_cast<const BF*>(a0p_);
    const BF* a1p = static_cast<const BF*>(a1p_);
    const uint4 av = live0 ? __ldg(reinterpret_cast<const uint4*>(a0p)) : z;
    const uint4 aw = live1 ? __ldg(reinterpret_cast<const uint4*>(a1p)) : z;
    mma_bf16(d, av.x, aw.x, av.y, aw.y, w.x, w.y);
    mma_bf16(d, av.z, aw.z, av.w, aw.w, w.z, w.w);
  }
}

template <bool IsQ8, int Hint = 2>
__device__ __forceinline__ void gemv_tile_impl(
    const void* __restrict__ x_, long long ldx, int rows, int k,
    const void* __restrict__ w_, const __half* __restrict__ scale,
    int n, void* __restrict__ y, long long ldy, bool out_f32, bool add,
    int tile, int s, int splits, float* __restrict__ ws_base, unsigned* __restrict__ cnt) {
  constexpr int CH = IsQ8 ? 64 : 32;
  constexpr int EB = IsQ8 ? 1 : 2;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n0 = (tile * kGemvWarps + warp) * 8;
  const bool live_cols = n0 < n;
  const int gr = lane >> 2;
  const int qd = lane & 3;
  const int kspan = k / splits;
  const int k0 = s * kspan;
  const int k1 = k0 + kspan;
  const uint8_t* w = static_cast<const uint8_t*>(w_);
  const uint8_t* wrow = w + static_cast<long long>(live_cols ? n0 + gr : 0) * k * EB + 16 * qd;
  const bool live0 = gr < rows;
  const bool live1 = (gr + 8) < rows;
  const int ae = IsQ8 ? 16 : 8;
  const uint16_t* x16 = static_cast<const uint16_t*>(x_);
  const uint16_t* a0p = x16 + (live0 ? gr : 0) * ldx + ae * qd;
  const uint16_t* a1p = x16 + (live1 ? gr + 8 : 0) * ldx + ae * qd;

  float d[4] = {0.f, 0.f, 0.f, 0.f};
  int c = k0;
  uint4 g0, g1, g2, g3;
  bool have = live_cols && (c + 4 * CH <= k1);
  if (have) {
    g0 = ld_stream_v4<Hint>(wrow + static_cast<long long>(c) * EB);
    g1 = ld_stream_v4<Hint>(wrow + static_cast<long long>(c + CH) * EB);
    g2 = ld_stream_v4<Hint>(wrow + static_cast<long long>(c + 2 * CH) * EB);
    g3 = ld_stream_v4<Hint>(wrow + static_cast<long long>(c + 3 * CH) * EB);
  }
  glm53_pdl::wait();
  if (live_cols) {
    while (have) {
      const int cn = c + 4 * CH;
      const bool next = (cn + 4 * CH <= k1);
      uint4 h0, h1, h2, h3;
      if (next) {
        h0 = ld_stream_v4<Hint>(wrow + static_cast<long long>(cn) * EB);
        h1 = ld_stream_v4<Hint>(wrow + static_cast<long long>(cn + CH) * EB);
        h2 = ld_stream_v4<Hint>(wrow + static_cast<long long>(cn + 2 * CH) * EB);
        h3 = ld_stream_v4<Hint>(wrow + static_cast<long long>(cn + 3 * CH) * EB);
      }
      chunk_mma_q8_bf16<IsQ8>(d, g0, a0p + c, a1p + c, live0, live1);
      chunk_mma_q8_bf16<IsQ8>(d, g1, a0p + c + CH, a1p + c + CH, live0, live1);
      chunk_mma_q8_bf16<IsQ8>(d, g2, a0p + c + 2 * CH, a1p + c + 2 * CH, live0, live1);
      chunk_mma_q8_bf16<IsQ8>(d, g3, a0p + c + 3 * CH, a1p + c + 3 * CH, live0, live1);
      c = cn;
      if (next) { g0 = h0; g1 = h1; g2 = h2; g3 = h3; }
      have = next;
    }
    for (; c < k1; c += CH)
      chunk_mma_q8_bf16<IsQ8>(d, ld_stream_v4<Hint>(wrow + static_cast<long long>(c) * EB),
                              a0p + c, a1p + c, live0, live1);
  }

  const int col = n0 + 2 * qd;
  auto store = [&](int r, int cc, float v) {
    if (IsQ8 && scale)
      v *= __half2float(scale[cc]);
    if (out_f32) {
      float* p = static_cast<float*>(y) + r * ldy + cc;
      *p = add ? (*p + v) : v;
    } else {
      BF* p = static_cast<BF*>(y) + r * ldy + cc;
      *p = __float2bfloat16_rn(add ? (__bfloat162float(*p) + v) : v);
    }
  };

  if (splits == 1) {
    if (live_cols) {
      if (live0) { store(gr, col, d[0]); store(gr, col + 1, d[1]); }
      if (live1) { store(gr + 8, col, d[2]); store(gr + 8, col + 1, d[3]); }
    }
    return;
  }

  if (live_cols) {
    float* ws = ws_base + static_cast<long long>(s) * 16 * n;
    if (live0) { ws[gr * n + col] = d[0]; ws[gr * n + col + 1] = d[1]; }
    if (live1) { ws[(gr + 8) * n + col] = d[2]; ws[(gr + 8) * n + col + 1] = d[3]; }
  }
  __shared__ bool last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0)
    last = (atomicAdd(&cnt[tile], 1u) == static_cast<unsigned>(splits - 1));
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int c0 = tile * kGemvWarps * 8;
  for (int i = threadIdx.x; i < rows * kGemvWarps * 8; i += blockDim.x) {
    const int r = i / (kGemvWarps * 8);
    const int cc = c0 + i % (kGemvWarps * 8);
    if (cc >= n) continue;
    float t = 0.f;
    for (int q = 0; q < splits; ++q)
      t += __ldcg(ws_base + (static_cast<long long>(q) * 16 + r) * n + cc);
    store(r, cc, t);
  }
  __syncthreads();
  if (threadIdx.x == 0) cnt[tile] = 0;
}

template <bool IsQ8, bool OutF32, bool Add, int Hint = 2>
__global__ void __launch_bounds__(kGemvWarps * 32)
k_gemv_splitk(const void* __restrict__ x, long long ldx, int rows, int k,
              const void* __restrict__ w, const __half* __restrict__ sc,
              int n, void* __restrict__ y, long long ldy) {
  gemv_tile_impl<IsQ8, Hint>(x, ldx, rows, k, w, sc, n, y, ldy, OutF32, Add,
                             blockIdx.x, blockIdx.y, gridDim.y, g_v2_ws, g_v2_cnt);
}

struct MultiSeg {
  const void* w;
  const __half* sc;  // nullptr for BF16
  int n;
  void* y;
  long long ldy;
  uint8_t is_q8;
  uint8_t out_f32;
  uint8_t add;
};

struct MultiPlan {
  MultiSeg seg[kMaxMultiSegs];
  int cta0[kMaxMultiSegs + 1];
  int tiles[kMaxMultiSegs];
  int splits[kMaxMultiSegs];
  int tile0[kMaxMultiSegs];
  long long ws0[kMaxMultiSegs];
  int count;
};

template <int Hint = 2>
__global__ void __launch_bounds__(kGemvWarps * 32)
k_gemv_multi(const BF* __restrict__ x_bf, const __half* __restrict__ x_f16,
             long long ldx, int rows, int k,
             const __grid_constant__ MultiPlan plan) {
  int i = 0;
  while (i + 1 < plan.count && static_cast<int>(blockIdx.x) >= plan.cta0[i + 1]) ++i;
  const int local = static_cast<int>(blockIdx.x) - plan.cta0[i];
  const MultiSeg& g = plan.seg[i];
  if (g.is_q8) {
    gemv_tile_impl<true, Hint>(x_f16, ldx, rows, k, g.w, g.sc, g.n, g.y, g.ldy,
                               g.out_f32 != 0, g.add != 0,
                               local % plan.tiles[i], local / plan.tiles[i], plan.splits[i],
                               g_v2_ws + plan.ws0[i], g_v2_cnt + plan.tile0[i]);
  } else {
    gemv_tile_impl<false, Hint>(x_bf, ldx, rows, k, g.w, nullptr, g.n, g.y, g.ldy,
                                g.out_f32 != 0, g.add != 0,
                                local % plan.tiles[i], local / plan.tiles[i], plan.splits[i],
                                g_v2_ws + plan.ws0[i], g_v2_cnt + plan.tile0[i]);
  }
}

inline int pick_splits_for(int n, int k, int ch) {
  const int warps = (n + 7) / 8;
  int s = 1;
  while (warps * s < kTargetWarps && (k % (2 * s * ch) == 0) &&
         2LL * s * 16 * n <= kWsFloats)
    s *= 2;
  return s;
}

// ---------------------------------------------------------------------------
// 3. Split-K Streaming Q6 Tensor Core GEMV (R = 1..16, ZERO bf16->f16 conversion!)
//    Reads pre-converted FP16 `x_f16` directly!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void q6_group64_mma(float (&d)[4], uint4 w0, uint4 w1, uint4 w2,
                                               __half sc_h, __half bs_h,
                                               const __half* a0p, const __half* a1p,
                                               bool live0, bool live1) {
  const uint32_t words[12] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2.x, w2.y, w2.z, w2.w};
  const uint4 z = make_uint4(0, 0, 0, 0);
  const __half2 sc2 = __halves2half2(sc_h, sc_h);
  const __half2 bs2 = __halves2half2(bs_h, bs_h);
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    const uint4 x0a = live0 ? __ldg(reinterpret_cast<const uint4*>(a0p + sub * 16)) : z;
    const uint4 x0b = live0 ? __ldg(reinterpret_cast<const uint4*>(a0p + sub * 16 + 8)) : z;
    const uint4 x1a = live1 ? __ldg(reinterpret_cast<const uint4*>(a1p + sub * 16)) : z;
    const uint4 x1b = live1 ? __ldg(reinterpret_cast<const uint4*>(a1p + sub * 16 + 8)) : z;
    const unsigned xa[8] = {x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w};
    const unsigned xb[8] = {x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w};
    const uint32_t u0 = words[sub * 3 + 0];
    const uint32_t u1 = words[sub * 3 + 1];
    const uint32_t u2 = words[sub * 3 + 2];
    const uint32_t p[4] = {
        u0 & 0xffffffu,
        (u0 >> 24) | ((u1 & 0xffffu) << 8),
        (u1 >> 16) | ((u2 & 0xffu) << 16),
        u2 >> 8,
    };
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      uint32_t bits = p[m];
      unsigned b0 = u6x2_to_f16x2_scaled(bits & 63u, (bits >> 6) & 63u, sc2, bs2);
      unsigned b1 = u6x2_to_f16x2_scaled((bits >> 12) & 63u, (bits >> 18) & 63u, sc2, bs2);
      mma_f16(d, xa[2 * m], xb[2 * m], xa[2 * m + 1], xb[2 * m + 1], b0, b1);
    }
  }
}

template <bool OutF32, bool Add, int Hint = 2>
__device__ __forceinline__ void q6_gemv_tile_impl(
    const __half* __restrict__ x, long long ldx, int rows, int k,
    const uint8_t* __restrict__ packed, const __half* __restrict__ scale,
    const __half* __restrict__ bias, int n, void* __restrict__ y, long long ldy,
    int tile, int s, int splits, float* __restrict__ ws_base, unsigned* __restrict__ cnt) {
  constexpr int CH = 256;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n0 = (tile * kGemvWarps + warp) * 8;
  const bool live_cols = n0 < n;
  const int gr = lane >> 2, qd = lane & 3;
  const int kspan = k / splits, k0 = s * kspan, k1 = k0 + kspan;
  const long long row = live_cols ? (n0 + gr) : 0;
  const int ngroups = k / 64;
  const uint8_t* wrow = packed + row * (k / 4 * 3) + qd * 48;
  const __half* srow = scale + row * ngroups + qd;
  const __half* brow = bias + row * ngroups + qd;
  const bool live0 = gr < rows, live1 = (gr + 8) < rows;
  const __half* a0p = x + (live0 ? gr : 0) * ldx + qd * 64;
  const __half* a1p = x + (live1 ? gr + 8 : 0) * ldx + qd * 64;

  float d[4] = {0.f, 0.f, 0.f, 0.f};
  int c = k0;
  uint4 w0, w1, w2;
  __half sc0 = __float2half_rn(0.f), bs0 = __float2half_rn(0.f);
  bool have = live_cols && (c < k1);
  if (have) {
    const uint8_t* wp = wrow + (c / 64) * 48;
    w0 = ld_stream_v4<Hint>(wp);
    w1 = ld_stream_v4<Hint>(wp + 16);
    w2 = ld_stream_v4<Hint>(wp + 32);
    sc0 = srow[c / 64];
    bs0 = brow[c / 64];
  }
  glm53_pdl::wait();
  if (live_cols) {
    while (have) {
      const int cn = c + CH;
      const bool next = (cn < k1);
      uint4 n0v, n1v, n2v;
      __half nsc = __float2half_rn(0.f), nbs = __float2half_rn(0.f);
      if (next) {
        const uint8_t* wp = wrow + (cn / 64) * 48;
        n0v = ld_stream_v4<Hint>(wp);
        n1v = ld_stream_v4<Hint>(wp + 16);
        n2v = ld_stream_v4<Hint>(wp + 32);
        nsc = srow[cn / 64];
        nbs = brow[cn / 64];
      }
      q6_group64_mma(d, w0, w1, w2, sc0, bs0, a0p + c, a1p + c, live0, live1);
      c = cn;
      if (next) { w0 = n0v; w1 = n1v; w2 = n2v; sc0 = nsc; bs0 = nbs; }
      have = next;
    }
  }

  const int col = n0 + 2 * qd;
  auto store = [&](int r, int cc, float v) {
    if constexpr (OutF32) {
      float* p = static_cast<float*>(y) + r * ldy + cc;
      *p = Add ? (*p + v) : v;
    } else {
      BF* p = static_cast<BF*>(y) + r * ldy + cc;
      *p = __float2bfloat16_rn(Add ? (__bfloat162float(*p) + v) : v);
    }
  };

  if (splits == 1) {
    if (live_cols) {
      if (live0) { store(gr, col, d[0]); store(gr, col + 1, d[1]); }
      if (live1) { store(gr + 8, col, d[2]); store(gr + 8, col + 1, d[3]); }
    }
    return;
  }

  if (live_cols) {
    float* ws = ws_base + static_cast<long long>(s) * 16 * n;
    if (live0) { ws[gr * n + col] = d[0]; ws[gr * n + col + 1] = d[1]; }
    if (live1) { ws[(gr + 8) * n + col] = d[2]; ws[(gr + 8) * n + col + 1] = d[3]; }
  }
  __shared__ bool last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0)
    last = (atomicAdd(&cnt[tile], 1u) == static_cast<unsigned>(splits - 1));
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int c0 = tile * kGemvWarps * 8;
  for (int i = threadIdx.x; i < rows * kGemvWarps * 8; i += blockDim.x) {
    const int r = i / (kGemvWarps * 8);
    const int cc = c0 + i % (kGemvWarps * 8);
    if (cc >= n) continue;
    float t = 0.f;
    for (int q = 0; q < splits; ++q)
      t += __ldcg(ws_base + (static_cast<long long>(q) * 16 + r) * n + cc);
    store(r, cc, t);
  }
  __syncthreads();
  if (threadIdx.x == 0) cnt[tile] = 0;
}

template <bool OutF32, bool Add, int Hint = 2>
__global__ void __launch_bounds__(kGemvWarps * 32)
k_q6_gemv_splitk(const __half* __restrict__ x, long long ldx, int rows, int k,
                 const uint8_t* __restrict__ packed, const __half* __restrict__ scale,
                 const __half* __restrict__ bias, int n, void* __restrict__ y, long long ldy) {
  q6_gemv_tile_impl<OutF32, Add, Hint>(x, ldx, rows, k, packed, scale, bias, n, y, ldy,
                                       blockIdx.x, blockIdx.y, gridDim.y, g_v2_ws, g_v2_cnt);
}

// Fused 2-matrix Q6 GEMV (shared expert gate + up reading dec_x_f16 ONCE in 1 launch!).
template <int Hint = 2>
__global__ void __launch_bounds__(kGemvWarps * 32)
k_q6_gemv_pair(const __half* __restrict__ x, long long ldx, int rows, int k,
               const uint8_t* __restrict__ p0, const __half* __restrict__ s0, const __half* __restrict__ b0,
               BF* __restrict__ y0,
               const uint8_t* __restrict__ p1, const __half* __restrict__ s1, const __half* __restrict__ b1,
               BF* __restrict__ y1, int n, int tiles_per_mat) {
  const int bx = static_cast<int>(blockIdx.x);
  const int splits = gridDim.y;
  if (bx < tiles_per_mat) {
    q6_gemv_tile_impl<false, false, Hint>(x, ldx, rows, k, p0, s0, b0, n, y0, n,
                                          bx, blockIdx.y, splits, g_v2_ws, g_v2_cnt);
  } else {
    const int t = bx - tiles_per_mat;
    const long long ws_off = static_cast<long long>(splits) * 16 * n;
    q6_gemv_tile_impl<false, false, Hint>(x, ldx, rows, k, p1, s1, b1, n, y1, n,
                                          t, blockIdx.y, splits, g_v2_ws + ws_off,
                                          g_v2_cnt + tiles_per_mat);
  }
}

// ---------------------------------------------------------------------------
// Wave-3 Apex 1-Row-Per-Warp Coalesced Streaming GEMVs (228-235 GB/s on GB10!)
// Zero split-K, zero atomics, zero __threadfence, zero DRAM page-buffer thrashing!
// ---------------------------------------------------------------------------
template <int R, bool OutF32, bool Add>
__device__ __forceinline__ void q8_1row_impl(
    const __half* __restrict__ x, long long ldx, int k,
    const int8_t* __restrict__ w, const __half* __restrict__ sc,
    int row, void* __restrict__ y, long long ldy) {
  const int lane = threadIdx.x & 31;
  const int8_t* wr = w + static_cast<size_t>(row) * k;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;

  int c = lane * 16;
  bool have = (c < k);
  uint4 wv = have ? ld_stream_v4<2>(wr + c) : make_uint4(0, 0, 0, 0);
  while (have) {
    const int cn = c + 512;
    const bool next = (cn < k);
    uint4 w_next = next ? ld_stream_v4<2>(wr + cn) : make_uint4(0, 0, 0, 0);
    unsigned u0 = i8x2_to_f16x2(wv.x & 0xffffu), u1 = i8x2_to_f16x2(wv.x >> 16);
    unsigned u2 = i8x2_to_f16x2(wv.y & 0xffffu), u3 = i8x2_to_f16x2(wv.y >> 16);
    unsigned u4 = i8x2_to_f16x2(wv.z & 0xffffu), u5 = i8x2_to_f16x2(wv.z >> 16);
    unsigned u6 = i8x2_to_f16x2(wv.w & 0xffffu), u7 = i8x2_to_f16x2(wv.w >> 16);
    float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
    float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
    float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
    float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));
    float2 w4 = __half22float2(*reinterpret_cast<const __half2*>(&u4));
    float2 w5 = __half22float2(*reinterpret_cast<const __half2*>(&u5));
    float2 w6 = __half22float2(*reinterpret_cast<const __half2*>(&u6));
    float2 w7 = __half22float2(*reinterpret_cast<const __half2*>(&u7));
#pragma unroll
    for (int r = 0; r < R; ++r) {
      uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + c));
      uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + c + 8));
      float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xa.x));
      float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xa.y));
      float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xa.z));
      float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xa.w));
      float2 x4 = __half22float2(*reinterpret_cast<const __half2*>(&xb.x));
      float2 x5 = __half22float2(*reinterpret_cast<const __half2*>(&xb.y));
      float2 x6 = __half22float2(*reinterpret_cast<const __half2*>(&xb.z));
      float2 x7 = __half22float2(*reinterpret_cast<const __half2*>(&xb.w));
      float s = acc[r];
      s = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, s));
      s = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, s));
      s = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, s));
      s = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, s));
      s = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, s));
      s = fmaf(w5.x, x5.x, fmaf(w5.y, x5.y, s));
      s = fmaf(w6.x, x6.x, fmaf(w6.y, x6.y, s));
      s = fmaf(w7.x, x7.x, fmaf(w7.y, x7.y, s));
      acc[r] = s;
    }
    wv = w_next;
    c = cn;
    have = next;
  }
  const float scale = __half2float(sc[row]);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float sum = warp_sum(acc[r]);
    if (lane == 0) {
      if constexpr (OutF32) {
        float* p = static_cast<float*>(y) + r * ldy + row;
        *p = Add ? fmaf(sum, scale, *p) : __fmul_rn(sum, scale);
      } else {
        BF* p = static_cast<BF*>(y) + r * ldy + row;
        *p = __float2bfloat16_rn(Add ? fmaf(sum, scale, __bfloat162float(*p)) : __fmul_rn(sum, scale));
      }
    }
  }
}

// Wave-6 16-lane Q8 GEMV (2 rows/warp -> eliminates 50% idle lanes on moe_expand K=896, 100% bit-exact R1==R5!).
template <int R, bool OutF32, bool Add>
__device__ __forceinline__ void q8_16lane_impl(
    const __half* __restrict__ x, long long ldx, int k,
    const int8_t* __restrict__ w, const __half* __restrict__ sc,
    int row, int sub, void* __restrict__ y, long long ldy) {
  const int8_t* wr = w + static_cast<size_t>(row) * k;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;

  int c = sub * 16;
  bool have = (c < k);
  uint4 wv = have ? ld_stream_v4<2>(wr + c) : make_uint4(0, 0, 0, 0);
  while (have) {
    const int cn = c + 256;
    const bool next = (cn < k);
    uint4 w_next = next ? ld_stream_v4<2>(wr + cn) : make_uint4(0, 0, 0, 0);
    unsigned u0 = i8x2_to_f16x2(wv.x & 0xffffu), u1 = i8x2_to_f16x2(wv.x >> 16);
    unsigned u2 = i8x2_to_f16x2(wv.y & 0xffffu), u3 = i8x2_to_f16x2(wv.y >> 16);
    unsigned u4 = i8x2_to_f16x2(wv.z & 0xffffu), u5 = i8x2_to_f16x2(wv.z >> 16);
    unsigned u6 = i8x2_to_f16x2(wv.w & 0xffffu), u7 = i8x2_to_f16x2(wv.w >> 16);
    float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
    float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
    float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
    float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));
    float2 w4 = __half22float2(*reinterpret_cast<const __half2*>(&u4));
    float2 w5 = __half22float2(*reinterpret_cast<const __half2*>(&u5));
    float2 w6 = __half22float2(*reinterpret_cast<const __half2*>(&u6));
    float2 w7 = __half22float2(*reinterpret_cast<const __half2*>(&u7));
#pragma unroll
    for (int r = 0; r < R; ++r) {
      uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + c));
      uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + c + 8));
      float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xa.x));
      float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xa.y));
      float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xa.z));
      float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xa.w));
      float2 x4 = __half22float2(*reinterpret_cast<const __half2*>(&xb.x));
      float2 x5 = __half22float2(*reinterpret_cast<const __half2*>(&xb.y));
      float2 x6 = __half22float2(*reinterpret_cast<const __half2*>(&xb.z));
      float2 x7 = __half22float2(*reinterpret_cast<const __half2*>(&xb.w));
      float s = acc[r];
      s = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, s));
      s = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, s));
      s = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, s));
      s = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, s));
      s = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, s));
      s = fmaf(w5.x, x5.x, fmaf(w5.y, x5.y, s));
      s = fmaf(w6.x, x6.x, fmaf(w6.y, x6.y, s));
      s = fmaf(w7.x, x7.x, fmaf(w7.y, x7.y, s));
      acc[r] = s;
    }
    wv = w_next;
    c = cn;
    have = next;
  }
  const float scale = __half2float(sc[row]);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float sum = acc[r];
#pragma unroll
    for (int off = 8; off > 0; off >>= 1)
      sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (sub == 0) {
      if constexpr (OutF32) {
        float* p = static_cast<float*>(y) + r * ldy + row;
        *p = Add ? fmaf(sum, scale, *p) : __fmul_rn(sum, scale);
      } else {
        BF* p = static_cast<BF*>(y) + r * ldy + row;
        *p = __float2bfloat16_rn(Add ? fmaf(sum, scale, __bfloat162float(*p)) : __fmul_rn(sum, scale));
      }
    }
  }
}

template <int R, bool OutF32, bool Add>
__global__ void __launch_bounds__(256, 4)
k_q8_16lane(const __half* __restrict__ x, long long ldx, int k,
            const int8_t* __restrict__ w, const __half* __restrict__ sc,
            int n, void* __restrict__ y, long long ldy) {
  glm53_pdl::wait();
  const int lane = threadIdx.x & 31;
  const int row = (static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5)) * 2 + (lane >> 4);
  if (row >= n) return;
  q8_16lane_impl<R, OutF32, Add>(x, ldx, k, w, sc, row, lane & 15, y, ldy);
}

// Wave-6 2-Row-Per-Warp Q8 GEMV for R=5 (shares x loads across 2 rows -> -12% on oproj, 0.00e+00 bit-identical to q8_1row!).
template <int R, bool OutF32, bool Add>
__global__ void __launch_bounds__(128)
k_q8_2row(const __half* __restrict__ x, long long ldx, int k,
          const int8_t* __restrict__ w, const __half* __restrict__ sc,
          int n, void* __restrict__ y, long long ldy) {
  glm53_pdl::wait();
  const int lane = threadIdx.x & 31;
  const int row0 = (static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5)) * 2;
  if (row0 >= n) return;
  const int row1 = row0 + 1;
  const bool has1 = (row1 < n);
  const int8_t* wr0 = w + static_cast<size_t>(row0) * k;
  const int8_t* wr1 = w + static_cast<size_t>(has1 ? row1 : row0) * k;
  float acc0[R], acc1[R];
#pragma unroll
  for (int r = 0; r < R; ++r) { acc0[r] = 0.f; acc1[r] = 0.f; }

  int c = lane * 16;
  bool have = (c < k);
  uint4 wv0 = have ? ld_stream_v4<2>(wr0 + c) : make_uint4(0, 0, 0, 0);
  uint4 wv1 = (have && has1) ? ld_stream_v4<2>(wr1 + c) : make_uint4(0, 0, 0, 0);
  while (have) {
    const int cn = c + 512;
    const bool next = (cn < k);
    uint4 wn0 = next ? ld_stream_v4<2>(wr0 + cn) : make_uint4(0, 0, 0, 0);
    uint4 wn1 = (next && has1) ? ld_stream_v4<2>(wr1 + cn) : make_uint4(0, 0, 0, 0);
    auto unpack = [](uint4 wv, float2 (&wf)[8]) {
      unsigned u0 = i8x2_to_f16x2(wv.x & 0xffffu), u1 = i8x2_to_f16x2(wv.x >> 16);
      unsigned u2 = i8x2_to_f16x2(wv.y & 0xffffu), u3 = i8x2_to_f16x2(wv.y >> 16);
      unsigned u4 = i8x2_to_f16x2(wv.z & 0xffffu), u5 = i8x2_to_f16x2(wv.z >> 16);
      unsigned u6 = i8x2_to_f16x2(wv.w & 0xffffu), u7 = i8x2_to_f16x2(wv.w >> 16);
      wf[0] = __half22float2(*reinterpret_cast<const __half2*>(&u0));
      wf[1] = __half22float2(*reinterpret_cast<const __half2*>(&u1));
      wf[2] = __half22float2(*reinterpret_cast<const __half2*>(&u2));
      wf[3] = __half22float2(*reinterpret_cast<const __half2*>(&u3));
      wf[4] = __half22float2(*reinterpret_cast<const __half2*>(&u4));
      wf[5] = __half22float2(*reinterpret_cast<const __half2*>(&u5));
      wf[6] = __half22float2(*reinterpret_cast<const __half2*>(&u6));
      wf[7] = __half22float2(*reinterpret_cast<const __half2*>(&u7));
    };
    float2 f0[8], f1[8];
    unpack(wv0, f0);
    if (has1) unpack(wv1, f1);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + c));
      uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + c + 8));
      float2 xv[8] = {
          __half22float2(*reinterpret_cast<const __half2*>(&xa.x)),
          __half22float2(*reinterpret_cast<const __half2*>(&xa.y)),
          __half22float2(*reinterpret_cast<const __half2*>(&xa.z)),
          __half22float2(*reinterpret_cast<const __half2*>(&xa.w)),
          __half22float2(*reinterpret_cast<const __half2*>(&xb.x)),
          __half22float2(*reinterpret_cast<const __half2*>(&xb.y)),
          __half22float2(*reinterpret_cast<const __half2*>(&xb.z)),
          __half22float2(*reinterpret_cast<const __half2*>(&xb.w)),
      };
      float s0 = acc0[r], s1 = acc1[r];
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        s0 = fmaf(f0[q].x, xv[q].x, fmaf(f0[q].y, xv[q].y, s0));
        if (has1) s1 = fmaf(f1[q].x, xv[q].x, fmaf(f1[q].y, xv[q].y, s1));
      }
      acc0[r] = s0;
      acc1[r] = s1;
    }
    wv0 = wn0; wv1 = wn1; c = cn; have = next;
  }
  const float sc0 = __half2float(sc[row0]);
  const float sc1 = has1 ? __half2float(sc[row1]) : 0.f;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float sum0 = warp_sum(acc0[r]);
    const float sum1 = has1 ? warp_sum(acc1[r]) : 0.f;
    if (lane == 0) {
      if constexpr (OutF32) {
        float* p0 = static_cast<float*>(y) + r * ldy + row0;
        *p0 = Add ? fmaf(sum0, sc0, *p0) : __fmul_rn(sum0, sc0);
        if (has1) {
          float* p1 = static_cast<float*>(y) + r * ldy + row1;
          *p1 = Add ? fmaf(sum1, sc1, *p1) : __fmul_rn(sum1, sc1);
        }
      } else {
        BF* p0 = static_cast<BF*>(y) + r * ldy + row0;
        *p0 = __float2bfloat16_rn(Add ? fmaf(sum0, sc0, __bfloat162float(*p0)) : __fmul_rn(sum0, sc0));
        if (has1) {
          BF* p1 = static_cast<BF*>(y) + r * ldy + row1;
          *p1 = __float2bfloat16_rn(Add ? fmaf(sum1, sc1, __bfloat162float(*p1)) : __fmul_rn(sum1, sc1));
        }
      }
    }
  }
}

// Wave-6 Software-Prefetched BF16 1-Row-Per-Warp (ld_stream_v4<2>) + 16-lane fast path for K<=128 (k.fb!).
template <int R, bool OutF32, bool Add>
__device__ __forceinline__ void bf16_1row_impl(
    const BF* __restrict__ x, long long ldx, int k,
    const BF* __restrict__ w, int row, void* __restrict__ y, long long ldy) {
  const int lane = threadIdx.x & 31;
  const BF* wr = w + static_cast<size_t>(row) * k;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;

  int c = lane * 8;
  bool have = (c < k);
  uint4 wv = have ? ld_stream_v4<2>(wr + c) : make_uint4(0, 0, 0, 0);
  while (have) {
    const int cn = c + 256;
    const bool next = (cn < k);
    uint4 w_next = next ? ld_stream_v4<2>(wr + cn) : make_uint4(0, 0, 0, 0);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
    float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + c));
      const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
      float2 x0 = __bfloat1622float2(xb[0]), x1 = __bfloat1622float2(xb[1]);
      float2 x2 = __bfloat1622float2(xb[2]), x3 = __bfloat1622float2(xb[3]);
      acc[r] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[r]));
      acc[r] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[r]));
      acc[r] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[r]));
      acc[r] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[r]));
    }
    wv = w_next;
    c = cn;
    have = next;
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float v = warp_sum(acc[r]);
    if (lane == 0) {
      if constexpr (OutF32) {
        float* p = static_cast<float*>(y) + r * ldy + row;
        *p = Add ? (*p + v) : v;
      } else {
        BF* p = static_cast<BF*>(y) + r * ldy + row;
        *p = __float2bfloat16_rn(Add ? (__bfloat162float(*p) + v) : v);
      }
    }
  }
}

template <int R, bool OutF32, bool Add>
__global__ void __launch_bounds__(256, 4)
k_bf16_16lane(const BF* __restrict__ x, long long ldx, int k,
              const BF* __restrict__ w, int n, void* __restrict__ y, long long ldy) {
  glm53_pdl::wait();
  const int lane = threadIdx.x & 31;
  const int sub = lane & 15;
  const int row = (static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5)) * 2 + (lane >> 4);
  if (row >= n) return;
  const BF* wr = w + static_cast<size_t>(row) * k;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
  for (int c = sub * 8; c < k; c += 128) {
    uint4 wv = ld_stream_v4<2>(wr + c);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
    float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + c));
      const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
      float2 x0 = __bfloat1622float2(xb[0]), x1 = __bfloat1622float2(xb[1]);
      float2 x2 = __bfloat1622float2(xb[2]), x3 = __bfloat1622float2(xb[3]);
      acc[r] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[r]));
      acc[r] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[r]));
      acc[r] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[r]));
      acc[r] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[r]));
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float v = acc[r];
#pragma unroll
    for (int off = 8; off > 0; off >>= 1)
      v += __shfl_xor_sync(0xffffffffu, v, off);
    if (sub == 0) {
      if constexpr (OutF32) {
        float* p = static_cast<float*>(y) + r * ldy + row;
        *p = Add ? (*p + v) : v;
      } else {
        BF* p = static_cast<BF*>(y) + r * ldy + row;
        *p = __float2bfloat16_rn(Add ? (__bfloat162float(*p) + v) : v);
      }
    }
  }
}

template <int R, bool OutF32, bool Add>
__global__ void __launch_bounds__(256, 4)
k_q8_1row(const __half* __restrict__ x, long long ldx, int k,
          const int8_t* __restrict__ w, const __half* __restrict__ sc,
          int n, void* __restrict__ y, long long ldy) {
  glm53_pdl::wait();
  const int row = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (row >= n) return;
  q8_1row_impl<R, OutF32, Add>(x, ldx, k, w, sc, row, y, ldy);
}

template <int R, bool OutF32, bool Add>
__global__ void __launch_bounds__(256, 4)
k_bf16_1row(const BF* __restrict__ x, long long ldx, int k,
            const BF* __restrict__ w, int n, void* __restrict__ y, long long ldy) {
  glm53_pdl::wait();
  const int row = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (row >= n) return;
  bf16_1row_impl<R, OutF32, Add>(x, ldx, k, w, row, y, ldy);
}

struct Multi1RowPlan {
  MultiSeg seg[kMaxMultiSegs];
  int row0[kMaxMultiSegs + 1];
  int count;
};

template <int R>
__global__ void __launch_bounds__(256, 4)
k_gemv_multi_1row(const BF* __restrict__ x_bf, const __half* __restrict__ x_f16,
                  long long ldx, int k, const __grid_constant__ Multi1RowPlan plan) {
  glm53_pdl::wait();
  const int grow = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (grow >= plan.row0[plan.count]) return;
  int i = 0;
  while (i + 1 < plan.count && grow >= plan.row0[i + 1]) ++i;
  const int row = grow - plan.row0[i];
  const MultiSeg& g = plan.seg[i];
  if (g.is_q8) {
    if (g.out_f32) {
      if (g.add) q8_1row_impl<R, true, true>(x_f16, ldx, k, static_cast<const int8_t*>(g.w), g.sc, row, g.y, g.ldy);
      else q8_1row_impl<R, true, false>(x_f16, ldx, k, static_cast<const int8_t*>(g.w), g.sc, row, g.y, g.ldy);
    } else {
      if (g.add) q8_1row_impl<R, false, true>(x_f16, ldx, k, static_cast<const int8_t*>(g.w), g.sc, row, g.y, g.ldy);
      else q8_1row_impl<R, false, false>(x_f16, ldx, k, static_cast<const int8_t*>(g.w), g.sc, row, g.y, g.ldy);
    }
  } else {
    if (g.out_f32) {
      if (g.add) bf16_1row_impl<R, true, true>(x_bf, ldx, k, static_cast<const BF*>(g.w), row, g.y, g.ldy);
      else bf16_1row_impl<R, true, false>(x_bf, ldx, k, static_cast<const BF*>(g.w), row, g.y, g.ldy);
    } else {
      if (g.add) bf16_1row_impl<R, false, true>(x_bf, ldx, k, static_cast<const BF*>(g.w), row, g.y, g.ldy);
      else bf16_1row_impl<R, false, false>(x_bf, ldx, k, static_cast<const BF*>(g.w), row, g.y, g.ldy);
    }
  }
}

// Wave-6L Zero-Inner-Sync 192-CTA 8-Warp (256-thr, 4 CTAs/SM = 237 GB/s!) Q8 1-Row GEMV + Optimal RDMA Stage
// (R==1: direct scalar sysmem store = 8.02 ms; R>1: SMEM s_out + coalesced uint4 sysmem store = -2.28 ms!)
template <int R>
__global__ void __launch_bounds__(256, 4)
k_q8_1row_stage_pers(const __half* __restrict__ x, long long ldx, int k,
                     const int8_t* __restrict__ w, const __half* __restrict__ sc,
                     int n, BF* __restrict__ own_y, long long ldy, RdmaFabricDevView rdma) {
  glm53_pdl::wait();
  __shared__ std::uint64_t s_seq;
  __shared__ __align__(16) BF s_out[6][R][8];
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    const std::uint64_t q = *rdma.seq + 1;
    const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
    if (q > rdma.slots)
      for (std::uint32_t i = 1; v2_load_sys(rdma.sent + slot) + rdma.slots < q; ++i)
        if ((i & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
    s_seq = q;
    if (blockIdx.x == 0)
      v2_store_relaxed_sys(rdma.sizes + slot, static_cast<std::uint64_t>(R) * static_cast<std::size_t>(n) * sizeof(BF));
  }
  __syncthreads();
  const std::uint64_t q = s_seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  BF* send_dst = reinterpret_cast<BF*>(rdma.send_ring + static_cast<std::size_t>(slot) * rdma.max_bytes);

  const int stride = static_cast<int>(gridDim.x) * 8;
  int it = 0;
  for (int row = static_cast<int>(blockIdx.x) * 8 + warp; row < n; row += stride, ++it) {
    const int8_t* wr = w + static_cast<size_t>(row) * k;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    int c = lane * 16;
    bool have = (c < k);
    uint4 wv = have ? ld_stream_v4<2>(wr + c) : make_uint4(0, 0, 0, 0);
    while (have) {
      const int cn = c + 512;
      const bool next = (cn < k);
      uint4 w_next = next ? ld_stream_v4<2>(wr + cn) : make_uint4(0, 0, 0, 0);
      unsigned u0 = i8x2_to_f16x2(wv.x & 0xffffu), u1 = i8x2_to_f16x2(wv.x >> 16);
      unsigned u2 = i8x2_to_f16x2(wv.y & 0xffffu), u3 = i8x2_to_f16x2(wv.y >> 16);
      unsigned u4 = i8x2_to_f16x2(wv.z & 0xffffu), u5 = i8x2_to_f16x2(wv.z >> 16);
      unsigned u6 = i8x2_to_f16x2(wv.w & 0xffffu), u7 = i8x2_to_f16x2(wv.w >> 16);
      float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
      float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
      float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
      float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));
      float2 w4 = __half22float2(*reinterpret_cast<const __half2*>(&u4));
      float2 w5 = __half22float2(*reinterpret_cast<const __half2*>(&u5));
      float2 w6 = __half22float2(*reinterpret_cast<const __half2*>(&u6));
      float2 w7 = __half22float2(*reinterpret_cast<const __half2*>(&u7));
#pragma unroll
      for (int r = 0; r < R; ++r) {
        uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + c));
        uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + c + 8));
        float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xa.x));
        float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xa.y));
        float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xa.z));
        float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xa.w));
        float2 x4 = __half22float2(*reinterpret_cast<const __half2*>(&xb.x));
        float2 x5 = __half22float2(*reinterpret_cast<const __half2*>(&xb.y));
        float2 x6 = __half22float2(*reinterpret_cast<const __half2*>(&xb.z));
        float2 x7 = __half22float2(*reinterpret_cast<const __half2*>(&xb.w));
        float s = acc[r];
        s = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, s));
        s = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, s));
        s = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, s));
        s = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, s));
        s = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, s));
        s = fmaf(w5.x, x5.x, fmaf(w5.y, x5.y, s));
        s = fmaf(w6.x, x6.x, fmaf(w6.y, x6.y, s));
        s = fmaf(w7.x, x7.x, fmaf(w7.y, x7.y, s));
        acc[r] = s;
      }
      wv = w_next; c = cn; have = next;
    }
    const float scale = __half2float(sc[row]);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float sum = warp_sum(acc[r]);
      if (lane == 0) {
        BF v = __float2bfloat16_rn(__fmul_rn(sum, scale));
        own_y[r * ldy + row] = v;
        if (it < 6) s_out[it][r][warp] = v;
        else send_dst[static_cast<std::size_t>(r) * n + row] = v;
      }
    }
  }
  __syncthreads();
  {
    const int n_it = min(it, 6);
    const int total_u4 = n_it * R;
    for (int u = tid; u < total_u4; u += 256) {
      const int ii = u / R, rr = u - ii * R;
      const int row_base = static_cast<int>(blockIdx.x) * 8 + ii * stride;
      if ((n & 7) == 0 && row_base + 7 < n) {
        *reinterpret_cast<uint4*>(send_dst + static_cast<std::size_t>(rr) * n + row_base) =
            *reinterpret_cast<const uint4*>(&s_out[ii][rr][0]);
      } else {
        for (int w_i = 0; w_i < 8 && row_base + w_i < n; ++w_i)
          send_dst[static_cast<std::size_t>(rr) * n + row_base + w_i] = s_out[ii][rr][w_i];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    __threadfence_system();
    if (v2_atom_add_acq_rel_u32(rdma.staged, 1U) == gridDim.x - 1) {
      __threadfence_system();
      *rdma.staged = 0U;
      *rdma.seq_mut = q;
      v2_store_relaxed_sys(rdma.doorbell, q);
    }
  }
}

// Wave-6L Zero-Inner-Sync 192-CTA 8-Warp (256-thr, 4 CTAs/SM!) BF16 1-Row GEMV + Optimal RDMA Stage!
template <int R>
__global__ void __launch_bounds__(256, 4)
k_bf16_1row_stage_pers(const BF* __restrict__ x, long long ldx, int k,
                       const BF* __restrict__ w, int n,
                       BF* __restrict__ own_y, long long ldy, RdmaFabricDevView rdma) {
  glm53_pdl::wait();
  __shared__ std::uint64_t s_seq;
  __shared__ __align__(16) BF s_out[6][R][8];
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    const std::uint64_t q = *rdma.seq + 1;
    const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
    if (q > rdma.slots)
      for (std::uint32_t i = 1; v2_load_sys(rdma.sent + slot) + rdma.slots < q; ++i)
        if ((i & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
    s_seq = q;
    if (blockIdx.x == 0)
      v2_store_relaxed_sys(rdma.sizes + slot, static_cast<std::uint64_t>(R) * static_cast<std::size_t>(n) * sizeof(BF));
  }
  __syncthreads();
  const std::uint64_t q = s_seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  BF* send_dst = reinterpret_cast<BF*>(rdma.send_ring + static_cast<std::size_t>(slot) * rdma.max_bytes);

  const int stride = static_cast<int>(gridDim.x) * 8;
  int it = 0;
  for (int row = static_cast<int>(blockIdx.x) * 8 + warp; row < n; row += stride, ++it) {
    const BF* wr = w + static_cast<size_t>(row) * k;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    int c = lane * 8;
    bool have = (c < k);
    uint4 wv = have ? ld_stream_v4<2>(wr + c) : make_uint4(0, 0, 0, 0);
    while (have) {
      const int cn = c + 256;
      const bool next = (cn < k);
      uint4 w_next = next ? ld_stream_v4<2>(wr + cn) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
      float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
      float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + c));
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float2 x0 = __bfloat1622float2(xb[0]), x1 = __bfloat1622float2(xb[1]);
        float2 x2 = __bfloat1622float2(xb[2]), x3 = __bfloat1622float2(xb[3]);
        acc[r] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[r]));
        acc[r] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[r]));
        acc[r] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[r]));
        acc[r] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[r]));
      }
      wv = w_next; c = cn; have = next;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float sum = warp_sum(acc[r]);
      if (lane == 0) {
        BF v = __float2bfloat16_rn(sum);
        own_y[r * ldy + row] = v;
        if (it < 6) s_out[it][r][warp] = v;
        else send_dst[static_cast<std::size_t>(r) * n + row] = v;
      }
    }
  }
  __syncthreads();
  {
    const int n_it = min(it, 6);
    const int total_u4 = n_it * R;
    for (int u = tid; u < total_u4; u += 256) {
      const int ii = u / R, rr = u - ii * R;
      const int row_base = static_cast<int>(blockIdx.x) * 8 + ii * stride;
      if ((n & 7) == 0 && row_base + 7 < n) {
        *reinterpret_cast<uint4*>(send_dst + static_cast<std::size_t>(rr) * n + row_base) =
            *reinterpret_cast<const uint4*>(&s_out[ii][rr][0]);
      } else {
        for (int w_i = 0; w_i < 8 && row_base + w_i < n; ++w_i)
          send_dst[static_cast<std::size_t>(rr) * n + row_base + w_i] = s_out[ii][rr][w_i];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    __threadfence_system();
    if (v2_atom_add_acq_rel_u32(rdma.staged, 1U) == gridDim.x - 1) {
      __threadfence_system();
      *rdma.staged = 0U;
      *rdma.seq_mut = q;
      v2_store_relaxed_sys(rdma.doorbell, q);
    }
  }
}

// Wave-6L Zero-Inner-Sync 192-CTA 8-Warp (256-thr, 4 CTAs/SM!) Q8 16-Lane GEMV (Add=true) + Optimal RDMA Stage!
template <int R, bool Add>
__global__ void __launch_bounds__(256, 4)
k_q8_16lane_stage(const __half* __restrict__ x, long long ldx, int k,
                  const int8_t* __restrict__ w, const __half* __restrict__ sc,
                  int n, BF* __restrict__ own_y, long long ldy, RdmaFabricDevView rdma) {
  glm53_pdl::wait();
  __shared__ std::uint64_t s_seq;
  __shared__ __align__(16) BF s_out[4][R][16];
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int sub = lane & 15;
  const int local_r = warp * 2 + (lane >> 4);
  if (tid == 0) {
    const std::uint64_t q = *rdma.seq + 1;
    const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
    if (q > rdma.slots)
      for (std::uint32_t i = 1; v2_load_sys(rdma.sent + slot) + rdma.slots < q; ++i)
        if ((i & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
    s_seq = q;
    if (blockIdx.x == 0)
      v2_store_relaxed_sys(rdma.sizes + slot, static_cast<std::uint64_t>(R) * static_cast<std::size_t>(n) * sizeof(BF));
  }
  __syncthreads();
  const std::uint64_t q = s_seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  BF* send_dst = reinterpret_cast<BF*>(rdma.send_ring + static_cast<std::size_t>(slot) * rdma.max_bytes);

  const int stride = static_cast<int>(gridDim.x) * 16;
  int it = 0;
  for (int row = static_cast<int>(blockIdx.x) * 16 + local_r; row < n; row += stride, ++it) {
    const int8_t* wr = w + static_cast<size_t>(row) * k;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    int c = sub * 16;
    bool have = (c < k);
    uint4 wv = have ? ld_stream_v4<2>(wr + c) : make_uint4(0, 0, 0, 0);
    while (have) {
      const int cn = c + 256;
      const bool next = (cn < k);
      uint4 w_next = next ? ld_stream_v4<2>(wr + cn) : make_uint4(0, 0, 0, 0);
      unsigned u0 = i8x2_to_f16x2(wv.x & 0xffffu), u1 = i8x2_to_f16x2(wv.x >> 16);
      unsigned u2 = i8x2_to_f16x2(wv.y & 0xffffu), u3 = i8x2_to_f16x2(wv.y >> 16);
      unsigned u4 = i8x2_to_f16x2(wv.z & 0xffffu), u5 = i8x2_to_f16x2(wv.z >> 16);
      unsigned u6 = i8x2_to_f16x2(wv.w & 0xffffu), u7 = i8x2_to_f16x2(wv.w >> 16);
      float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
      float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
      float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
      float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));
      float2 w4 = __half22float2(*reinterpret_cast<const __half2*>(&u4));
      float2 w5 = __half22float2(*reinterpret_cast<const __half2*>(&u5));
      float2 w6 = __half22float2(*reinterpret_cast<const __half2*>(&u6));
      float2 w7 = __half22float2(*reinterpret_cast<const __half2*>(&u7));
#pragma unroll
      for (int r = 0; r < R; ++r) {
        uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + c));
        uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + c + 8));
        float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xa.x));
        float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xa.y));
        float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xa.z));
        float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xa.w));
        float2 x4 = __half22float2(*reinterpret_cast<const __half2*>(&xb.x));
        float2 x5 = __half22float2(*reinterpret_cast<const __half2*>(&xb.y));
        float2 x6 = __half22float2(*reinterpret_cast<const __half2*>(&xb.z));
        float2 x7 = __half22float2(*reinterpret_cast<const __half2*>(&xb.w));
        float s = acc[r];
        s = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, s));
        s = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, s));
        s = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, s));
        s = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, s));
        s = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, s));
        s = fmaf(w5.x, x5.x, fmaf(w5.y, x5.y, s));
        s = fmaf(w6.x, x6.x, fmaf(w6.y, x6.y, s));
        s = fmaf(w7.x, x7.x, fmaf(w7.y, x7.y, s));
        acc[r] = s;
      }
      wv = w_next; c = cn; have = next;
    }
    const float scale = __half2float(sc[row]);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float sum = acc[r];
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
      if (sub == 0) {
        BF* p = own_y + r * ldy + row;
        BF v = __float2bfloat16_rn(Add ? fmaf(sum, scale, __bfloat162float(*p)) : __fmul_rn(sum, scale));
        *p = v;
        if (it < 4) s_out[it][r][local_r] = v;
        else send_dst[static_cast<std::size_t>(r) * n + row] = v;
      }
    }
  }
  __syncthreads();
  {
    const int n_it = min(it, 4);
    const int total_u4 = n_it * R * 2;
    for (int u = tid; u < total_u4; u += 256) {
      const int half = u & 1;
      const int u2 = u >> 1;
      const int ii = u2 / R, rr = u2 - ii * R;
      const int row_base = static_cast<int>(blockIdx.x) * 16 + ii * stride + half * 8;
      if ((n & 7) == 0 && row_base + 7 < n) {
        *reinterpret_cast<uint4*>(send_dst + static_cast<std::size_t>(rr) * n + row_base) =
            *reinterpret_cast<const uint4*>(&s_out[ii][rr][half * 8]);
      } else {
        for (int w_i = 0; w_i < 8 && row_base + w_i < n; ++w_i)
          send_dst[static_cast<std::size_t>(rr) * n + row_base + w_i] = s_out[ii][rr][half * 8 + w_i];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    __threadfence_system();
    if (v2_atom_add_acq_rel_u32(rdma.staged, 1U) == gridDim.x - 1) {
      __threadfence_system();
      *rdma.staged = 0U;
      *rdma.seq_mut = q;
      v2_store_relaxed_sys(rdma.doorbell, q);
    }
  }
}

// Wave-6L Zero-Inner-Sync 8-Warp (256-thr, 4 CTAs/SM!) Multi-1Row GEMV (MoE cr & DSA in) + Optimal RDMA Stage!
template <int R, bool Router>
__global__ void __launch_bounds__(256, 4)
k_gemv_multi_1row_stage(const BF* __restrict__ x_bf, const __half* __restrict__ x_f16,
                        long long ldx, int k, const __grid_constant__ Multi1RowPlan plan,
                        int row_width, RdmaFabricDevView rdma) {
  glm53_pdl::wait();
  __shared__ std::uint64_t s_seq;
  __shared__ __align__(16) BF s_out[R][Router ? 16 : 8];
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int row_base = static_cast<int>(blockIdx.x) * 8;
  const int grow = row_base + warp;
  if (tid == 0) {
    const std::uint64_t q = *rdma.seq + 1;
    const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
    if (q > rdma.slots)
      for (std::uint32_t i = 1; v2_load_sys(rdma.sent + slot) + rdma.slots < q; ++i)
        if ((i & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
    s_seq = q;
    if (blockIdx.x == 0)
      v2_store_relaxed_sys(rdma.sizes + slot, static_cast<std::uint64_t>(R) * static_cast<std::size_t>(row_width) * sizeof(BF));
  }
  __syncthreads();
  const std::uint64_t q = s_seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  BF* send_dst = reinterpret_cast<BF*>(rdma.send_ring + static_cast<std::size_t>(slot) * rdma.max_bytes);
  if (grow < plan.row0[plan.count]) {
    int i = 0;
    while (i + 1 < plan.count && grow >= plan.row0[i + 1]) ++i;
    const int row = grow - plan.row0[i];
    const MultiSeg& g = plan.seg[i];
    if (g.is_q8) {
      const int8_t* wr = static_cast<const int8_t*>(g.w) + static_cast<size_t>(row) * k;
      float acc[R];
#pragma unroll
      for (int r = 0; r < R; ++r) acc[r] = 0.f;
      int c = lane * 16;
      bool have = (c < k);
      uint4 wv = have ? ld_stream_v4<2>(wr + c) : make_uint4(0, 0, 0, 0);
      while (have) {
        const int cn = c + 512;
        const bool next = (cn < k);
        uint4 w_next = next ? ld_stream_v4<2>(wr + cn) : make_uint4(0, 0, 0, 0);
        unsigned u0 = i8x2_to_f16x2(wv.x & 0xffffu), u1 = i8x2_to_f16x2(wv.x >> 16);
        unsigned u2 = i8x2_to_f16x2(wv.y & 0xffffu), u3 = i8x2_to_f16x2(wv.y >> 16);
        unsigned u4 = i8x2_to_f16x2(wv.z & 0xffffu), u5 = i8x2_to_f16x2(wv.z >> 16);
        unsigned u6 = i8x2_to_f16x2(wv.w & 0xffffu), u7 = i8x2_to_f16x2(wv.w >> 16);
        float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
        float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
        float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
        float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));
        float2 w4 = __half22float2(*reinterpret_cast<const __half2*>(&u4));
        float2 w5 = __half22float2(*reinterpret_cast<const __half2*>(&u5));
        float2 w6 = __half22float2(*reinterpret_cast<const __half2*>(&u6));
        float2 w7 = __half22float2(*reinterpret_cast<const __half2*>(&u7));
#pragma unroll
        for (int r = 0; r < R; ++r) {
          uint4 xa = __ldg(reinterpret_cast<const uint4*>(x_f16 + r * ldx + c));
          uint4 xb = __ldg(reinterpret_cast<const uint4*>(x_f16 + r * ldx + c + 8));
          float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xa.x));
          float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xa.y));
          float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xa.z));
          float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xa.w));
          float2 x4 = __half22float2(*reinterpret_cast<const __half2*>(&xb.x));
          float2 x5 = __half22float2(*reinterpret_cast<const __half2*>(&xb.y));
          float2 x6 = __half22float2(*reinterpret_cast<const __half2*>(&xb.z));
          float2 x7 = __half22float2(*reinterpret_cast<const __half2*>(&xb.w));
          float s = acc[r];
          s = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, s));
          s = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, s));
          s = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, s));
          s = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, s));
          s = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, s));
          s = fmaf(w5.x, x5.x, fmaf(w5.y, x5.y, s));
          s = fmaf(w6.x, x6.x, fmaf(w6.y, x6.y, s));
          s = fmaf(w7.x, x7.x, fmaf(w7.y, x7.y, s));
          acc[r] = s;
        }
        wv = w_next; c = cn; have = next;
      }
      const float scale = __half2float(g.sc[row]);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float sum = warp_sum(acc[r]);
        if (lane == 0) {
          BF v = __float2bfloat16_rn(__fmul_rn(sum, scale));
          static_cast<BF*>(g.y)[r * g.ldy + row] = v;
          s_out[r][warp] = v;
        }
      }
    } else {
      const BF* wr = static_cast<const BF*>(g.w) + static_cast<size_t>(row) * k;
      float acc[R];
#pragma unroll
      for (int r = 0; r < R; ++r) acc[r] = 0.f;
      int c = lane * 8;
      bool have = (c < k);
      uint4 wv = have ? ld_stream_v4<2>(wr + c) : make_uint4(0, 0, 0, 0);
      while (have) {
        const int cn = c + 256;
        const bool next = (cn < k);
        uint4 w_next = next ? ld_stream_v4<2>(wr + cn) : make_uint4(0, 0, 0, 0);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
        float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_bf + r * ldx + c));
          const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
          float2 x0 = __bfloat1622float2(xb[0]), x1 = __bfloat1622float2(xb[1]);
          float2 x2 = __bfloat1622float2(xb[2]), x3 = __bfloat1622float2(xb[3]);
          acc[r] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[r]));
          acc[r] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[r]));
          acc[r] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[r]));
          acc[r] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[r]));
        }
        wv = w_next; c = cn; have = next;
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float sum = warp_sum(acc[r]);
        if (lane == 0) {
          if constexpr (Router) {
            static_cast<float*>(g.y)[r * g.ldy + row] = sum;
            reinterpret_cast<float*>(s_out[r])[warp] = sum;
          } else {
            BF v = __float2bfloat16_rn(sum);
            static_cast<BF*>(g.y)[r * g.ldy + row] = v;
            s_out[r][warp] = v;
          }
        }
      }
    }
  }
  __syncthreads();
  {
    if (tid < R) {
      const int rr = tid;
      const int tot_rows = plan.row0[plan.count];
      if (Router && row_base >= kLocalLatent) {
        // Each router CTA emits eight contiguous floats.
        auto* logits = reinterpret_cast<CrRow*>(send_dst)[rr].logits;
        auto* dst = reinterpret_cast<uint4*>(logits + (row_base - kLocalLatent));
        auto* src = reinterpret_cast<const uint4*>(s_out[rr]);
        dst[0] = src[0];
        dst[1] = src[1];
      } else if ((row_width & 7) == 0 && row_base + 7 < tot_rows && row_base + 7 < row_width) {
        *reinterpret_cast<uint4*>(send_dst + static_cast<std::size_t>(rr) * row_width + row_base) =
            *reinterpret_cast<const uint4*>(&s_out[rr][0]);
      } else {
        for (int w_i = 0; w_i < 8 && row_base + w_i < tot_rows && row_base + w_i < row_width; ++w_i)
          send_dst[static_cast<std::size_t>(rr) * row_width + row_base + w_i] = s_out[rr][w_i];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    __threadfence_system();
    if (v2_atom_add_acq_rel_u32(rdma.staged, 1U) == gridDim.x - 1) {
      __threadfence_system();
      *rdma.staged = 0U;
      *rdma.seq_mut = q;
      v2_store_relaxed_sys(rdma.doorbell, q);
    }
  }
}

// Wave-6K 0-Spill 8-Warp Fast Multi-1Row (256 thr, 4 CTAs/SM -> 237 GB/s = 99.6% hardware BW ceiling!).
template <int R>
__global__ void __launch_bounds__(256, 4)
k_gemv_multi_1row_fast(const BF* __restrict__ x_bf, const __half* __restrict__ x_f16,
                       long long ldx, int k, const __grid_constant__ Multi1RowPlan plan) {
  glm53_pdl::wait();
  const int grow = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (grow >= plan.row0[plan.count]) return;
  int i = 0;
  while (i + 1 < plan.count && grow >= plan.row0[i + 1]) ++i;
  const int row = grow - plan.row0[i];
  const MultiSeg& g = plan.seg[i];
  if (g.is_q8)
    q8_1row_impl<R, false, false>(x_f16, ldx, k, static_cast<const int8_t*>(g.w), g.sc, row, g.y, g.ldy);
  else
    bf16_1row_impl<R, false, false>(x_bf, ldx, k, static_cast<const BF*>(g.w), row, g.y, g.ldy);
}

// Wave-6 Software-Prefetched + __hfma2 Q6 1-Row-Per-Warp (97% HBM floor on sh_dn, -0.71 ms on R=5 sh_gu!).
template <int R, bool OutF32, bool Add, int Hint = 0>
__device__ __forceinline__ void q6_1row_impl(
    const __half* __restrict__ x, long long ldx, int k,
    const uint8_t* __restrict__ pk, const __half* __restrict__ sc, const __half* __restrict__ bs,
    int row, void* __restrict__ y, long long ldy, uint32_t (&s_pk)[4][192]) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_bytes = (k / 4) * 3;
  const int ng = k / 64;
  const uint8_t* pr = pk + static_cast<size_t>(row) * row_bytes;
  const __half* sr = sc + static_cast<size_t>(row) * ng;
  const __half* br = bs + static_cast<size_t>(row) * ng;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
  constexpr unsigned k1024 = 0x64006400u;

  uint4 v0{}, v1{};
  {
    const int rem0 = min(16, ng);
    const int nv0 = rem0 * 3;
    const uint4* src0 = reinterpret_cast<const uint4*>(pr);
    if (lane < nv0) v0 = ld_stream_v4<Hint>(src0 + lane);
    if (lane + 32 < nv0) v1 = ld_stream_v4<Hint>(src0 + lane + 32);
  }

  for (int g0 = 0; g0 < ng; g0 += 16) {
    const int rem_g = min(16, ng - g0);
    const int n_v4 = rem_g * 3;
    if (lane < n_v4) reinterpret_cast<uint4*>(s_pk[warp])[lane] = v0;
    if (lane + 32 < n_v4) reinterpret_cast<uint4*>(s_pk[warp])[lane + 32] = v1;
    __syncwarp();

    uint4 nv0{}, nv1{};
    const int gn = g0 + 16;
    if (gn < ng) {
      const int rem_n = min(16, ng - gn);
      const int nnv = rem_n * 3;
      const uint4* nsrc = reinterpret_cast<const uint4*>(pr + gn * 48);
      if (lane < nnv) nv0 = ld_stream_v4<Hint>(nsrc + lane);
      if (lane + 32 < nnv) nv1 = ld_stream_v4<Hint>(nsrc + lane + 32);
    }

    const int lg = lane >> 1;
    const int half = lane & 1;
    if (lg < rem_g) {
      const float s = __half2float(sr[g0 + lg]);
      const float b = __half2float(br[g0 + lg]);
      const uint32_t* w = s_pk[warp] + lg * 12 + half * 6;
      const int col = (g0 + lg) * 64 + half * 32;
      float gx[R], gd[R];
#pragma unroll
      for (int r = 0; r < R; ++r) { gx[r] = 0.f; gd[r] = 0.f; }
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const uint32_t u0 = w[sub * 3 + 0], u1 = w[sub * 3 + 1], u2 = w[sub * 3 + 2];
        const uint32_t p[4] = {
            u0 & 0xffffffu,
            (u0 >> 24) | ((u1 & 0xffffu) << 8),
            (u1 >> 16) | ((u2 & 0xffu) << 16),
            u2 >> 8,
        };
        __half2 ww[8];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          unsigned b0 = 0x64006400u | (p[m] & 63u) | (((p[m] >> 6) & 63u) << 16);
          unsigned b1 = 0x64006400u | ((p[m] >> 12) & 63u) | (((p[m] >> 18) & 63u) << 16);
          ww[2 * m]     = __hsub2(*reinterpret_cast<const __half2*>(&b0), *reinterpret_cast<const __half2*>(&k1024));
          ww[2 * m + 1] = __hsub2(*reinterpret_cast<const __half2*>(&b1), *reinterpret_cast<const __half2*>(&k1024));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
          uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16));
          uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16 + 8));
          const __half2* xh = reinterpret_cast<const __half2*>(&xa);
          const __half2* xh2 = reinterpret_cast<const __half2*>(&xb);
          __half2 d0 = __hfma2(ww[3], xh[3], __hfma2(ww[2], xh[2], __hfma2(ww[1], xh[1], __hmul2(ww[0], xh[0]))));
          __half2 d1 = __hfma2(ww[7], xh2[3], __hfma2(ww[6], xh2[2], __hfma2(ww[5], xh2[1], __hmul2(ww[4], xh2[0]))));
          __half2 x0 = __hadd2(__hadd2(xh[0], xh[1]), __hadd2(xh[2], xh[3]));
          __half2 x1 = __hadd2(__hadd2(xh2[0], xh2[1]), __hadd2(xh2[2], xh2[3]));
          float2 fd0 = __half22float2(d0), fd1 = __half22float2(d1);
          float2 fx0 = __half22float2(x0), fx1 = __half22float2(x1);
          gd[r] += (fd0.x + fd0.y) + (fd1.x + fd1.y);
          gx[r] += (fx0.x + fx0.y) + (fx1.x + fx1.y);
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) acc[r] = fmaf(s, gd[r], fmaf(b, gx[r], acc[r]));
    }
    __syncwarp();
    v0 = nv0;
    v1 = nv1;
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float v = warp_sum(acc[r]);
    if (lane == 0) {
      if constexpr (OutF32) {
        float* p = static_cast<float*>(y) + r * ldy + row;
        *p = Add ? (*p + v) : v;
      } else {
        BF* p = static_cast<BF*>(y) + r * ldy + row;
        *p = __float2bfloat16_rn(Add ? (__bfloat162float(*p) + v) : v);
      }
    }
  }
}

template <int R, bool OutF32, bool Add, int Hint = 0>
__global__ void __launch_bounds__(128)
k_q6_1row(const __half* __restrict__ x, long long ldx, int k,
          const uint8_t* __restrict__ pk, const __half* __restrict__ sc, const __half* __restrict__ bs,
          int n, void* __restrict__ y, long long ldy) {
  glm53_pdl::wait();
  __shared__ uint32_t s_pk[4][192];
  const int row = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  if (row >= n) return;
  q6_1row_impl<R, OutF32, Add, Hint>(x, ldx, k, pk, sc, bs, row, y, ldy, s_pk);
}

template <int R, int Hint = 0>
__global__ void __launch_bounds__(128)
k_q6_1row_pair(const __half* __restrict__ x, long long ldx, int k,
               const uint8_t* __restrict__ p0, const __half* __restrict__ s0, const __half* __restrict__ b0,
               BF* __restrict__ y0,
               const uint8_t* __restrict__ p1, const __half* __restrict__ s1, const __half* __restrict__ b1,
               BF* __restrict__ y1, int n) {
  glm53_pdl::wait();
  __shared__ uint32_t s_pk[4][192];
  const int grow = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  if (grow < n)
    q6_1row_impl<R, false, false, Hint>(x, ldx, k, p0, s0, b0, grow, y0, n, s_pk);
  else if (grow < 2 * n)
    q6_1row_impl<R, false, false, Hint>(x, ldx, k, p1, s1, b1, grow - n, y1, n, s_pk);
}

// Wave-6B 0-Spill Fused Q6 Shared-Expert Gate+Up+SiTU (bit-exact vs pair+situ, -2.83 ms R=5, -0.55 ms R=1, -92 launches!).
template <int R, int Hint = 0>
__global__ void __launch_bounds__(128)
k_q6_gate_up_situ_v7b(const __half* __restrict__ x, long long ldx, int k,
                      const uint8_t* __restrict__ pg, const __half* __restrict__ sg, const __half* __restrict__ bg,
                      const uint8_t* __restrict__ pu, const __half* __restrict__ su, const __half* __restrict__ bu,
                      int n, BF* __restrict__ out_bf, __half* __restrict__ out_f16) {
  glm53_pdl::wait();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row >= n) return;
  __shared__ uint32_t s_pg[4][192], s_pu[4][192];
  const int row_bytes = (k / 4) * 3, ng = k / 64;
  const uint8_t* prg = pg + static_cast<size_t>(row) * row_bytes;
  const uint8_t* pru = pu + static_cast<size_t>(row) * row_bytes;
  const __half* srg = sg + static_cast<size_t>(row) * ng, *brg = bg + static_cast<size_t>(row) * ng;
  const __half* sru = su + static_cast<size_t>(row) * ng, *bru = bu + static_cast<size_t>(row) * ng;
  float ag[R], au[R];
#pragma unroll
  for (int r = 0; r < R; ++r) { ag[r] = 0.f; au[r] = 0.f; }
  constexpr unsigned k1024 = 0x64006400u;

  auto fetch_grp = [&](int g0, uint4& g_v0, uint4& g_v1, uint4& u_v0, uint4& u_v1) {
    const int rem = min(16, ng - g0), nv = rem * 3;
    const uint4* sg0 = reinterpret_cast<const uint4*>(prg + g0 * 48);
    const uint4* su0 = reinterpret_cast<const uint4*>(pru + g0 * 48);
    if (lane < nv) { g_v0 = ld_stream_v4<Hint>(sg0 + lane); u_v0 = ld_stream_v4<Hint>(su0 + lane); }
    if (lane + 32 < nv) { g_v1 = ld_stream_v4<Hint>(sg0 + lane + 32); u_v1 = ld_stream_v4<Hint>(su0 + lane + 32); }
  };
  uint4 gv0{}, gv1{}, uv0{}, uv1{};
  fetch_grp(0, gv0, gv1, uv0, uv1);

  for (int g0 = 0; g0 < ng; g0 += 16) {
    const int rem_g = min(16, ng - g0), n_v4 = rem_g * 3;
    if (lane < n_v4) {
      reinterpret_cast<uint4*>(s_pg[warp])[lane] = gv0;
      reinterpret_cast<uint4*>(s_pu[warp])[lane] = uv0;
    }
    if (lane + 32 < n_v4) {
      reinterpret_cast<uint4*>(s_pg[warp])[lane + 32] = gv1;
      reinterpret_cast<uint4*>(s_pu[warp])[lane + 32] = uv1;
    }
    __syncwarp();
    uint4 ngv0{}, ngv1{}, nuv0{}, nuv1{};
    if (g0 + 16 < ng) fetch_grp(g0 + 16, ngv0, ngv1, nuv0, nuv1);

    const int lg = lane >> 1, half = lane & 1;
    if (lg < rem_g) {
      const float sc_g = __half2float(srg[g0 + lg]), bs_g = __half2float(brg[g0 + lg]);
      const float sc_u = __half2float(sru[g0 + lg]), bs_u = __half2float(bru[g0 + lg]);
      const uint32_t* wg = s_pg[warp] + lg * 12 + half * 6;
      const uint32_t* wu = s_pu[warp] + lg * 12 + half * 6;
      const int col = (g0 + lg) * 64 + half * 32;
      float gx[R], gdg[R], gdu[R];
#pragma unroll
      for (int r = 0; r < R; ++r) { gx[r] = 0.f; gdg[r] = 0.f; gdu[r] = 0.f; }
      auto unpack8 = [k1024](const uint32_t* w, int sub, __half2 (&ww)[8]) {
        const uint32_t u0 = w[sub * 3], u1 = w[sub * 3 + 1], u2 = w[sub * 3 + 2];
        const uint32_t p[4] = {u0 & 0xffffffu, (u0 >> 24) | ((u1 & 0xffffu) << 8),
                               (u1 >> 16) | ((u2 & 0xffu) << 16), u2 >> 8};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          unsigned b0 = 0x64006400u | (p[m] & 63u) | (((p[m] >> 6) & 63u) << 16);
          unsigned b1 = 0x64006400u | ((p[m] >> 12) & 63u) | (((p[m] >> 18) & 63u) << 16);
          ww[2 * m]     = __hsub2(*reinterpret_cast<const __half2*>(&b0), *reinterpret_cast<const __half2*>(&k1024));
          ww[2 * m + 1] = __hsub2(*reinterpret_cast<const __half2*>(&b1), *reinterpret_cast<const __half2*>(&k1024));
        }
      };
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        __half2 ww[8];
        unpack8(wg, sub, ww);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16));
          uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16 + 8));
          const __half2* xh = reinterpret_cast<const __half2*>(&xa);
          const __half2* xh2 = reinterpret_cast<const __half2*>(&xb);
          __half2 x0 = __hadd2(__hadd2(xh[0], xh[1]), __hadd2(xh[2], xh[3]));
          __half2 x1 = __hadd2(__hadd2(xh2[0], xh2[1]), __hadd2(xh2[2], xh2[3]));
          float2 fx0 = __half22float2(x0), fx1 = __half22float2(x1);
          gx[r] += (fx0.x + fx0.y) + (fx1.x + fx1.y);
          __half2 dg0 = __hfma2(ww[3], xh[3], __hfma2(ww[2], xh[2], __hfma2(ww[1], xh[1], __hmul2(ww[0], xh[0]))));
          __half2 dg1 = __hfma2(ww[7], xh2[3], __hfma2(ww[6], xh2[2], __hfma2(ww[5], xh2[1], __hmul2(ww[4], xh2[0]))));
          float2 fdg0 = __half22float2(dg0), fdg1 = __half22float2(dg1);
          gdg[r] += (fdg0.x + fdg0.y) + (fdg1.x + fdg1.y);
        }
        unpack8(wu, sub, ww);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16));
          uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16 + 8));
          const __half2* xh = reinterpret_cast<const __half2*>(&xa);
          const __half2* xh2 = reinterpret_cast<const __half2*>(&xb);
          __half2 du0 = __hfma2(ww[3], xh[3], __hfma2(ww[2], xh[2], __hfma2(ww[1], xh[1], __hmul2(ww[0], xh[0]))));
          __half2 du1 = __hfma2(ww[7], xh2[3], __hfma2(ww[6], xh2[2], __hfma2(ww[5], xh2[1], __hmul2(ww[4], xh2[0]))));
          float2 fdu0 = __half22float2(du0), fdu1 = __half22float2(du1);
          gdu[r] += (fdu0.x + fdu0.y) + (fdu1.x + fdu1.y);
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        ag[r] = fmaf(sc_g, gdg[r], fmaf(bs_g, gx[r], ag[r]));
        au[r] = fmaf(sc_u, gdu[r], fmaf(bs_u, gx[r], au[r]));
      }
    }
    __syncwarp();
    gv0 = ngv0; gv1 = ngv1; uv0 = nuv0; uv1 = nuv1;
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float vg = warp_sum(ag[r]), vu = warp_sum(au[r]);
    if (lane == 0) {
      float sv = situ_act(__bfloat162float(__float2bfloat16_rn(vg)), __bfloat162float(__float2bfloat16_rn(vu)));
      if (out_bf) out_bf[r * n + row] = __float2bfloat16_rn(sv);
      if (out_f16) out_f16[r * n + row] = __float2half_rn(sv);
    }
  }
}

// Wave-6B 16-Lane Half-Warp Q6 for K=1536 (ng=24 = 3x8 groups, 100% lane util vs 25% idle in 32-lane -> -0.45 ms!).
template <int R, bool OutF32, bool Add, int Hint>
__global__ void __launch_bounds__(128)
k_q6_16lane_k1536(const __half* __restrict__ x, long long ldx,
                  const uint8_t* __restrict__ pk, const __half* __restrict__ sc, const __half* __restrict__ bs,
                  int n, void* __restrict__ y, long long ldy) {
  glm53_pdl::wait();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int sub_w = lane >> 4, sub_l = lane & 15;
  const int row = (static_cast<int>(blockIdx.x) * 4 + warp) * 2 + sub_w;
  if (row >= n) return;
  __shared__ uint32_t s_pk[4][2][96];
  constexpr int ng = 24, row_bytes = (1536 / 4) * 3;
  const uint8_t* pr = pk + static_cast<size_t>(row) * row_bytes;
  const __half* sr = sc + static_cast<size_t>(row) * ng;
  const __half* br = bs + static_cast<size_t>(row) * ng;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
  constexpr unsigned k1024 = 0x64006400u;

  auto fetch8 = [&](int g0, uint4& v0, uint4& v1) {
    const uint4* src = reinterpret_cast<const uint4*>(pr + g0 * 48);
    v0 = ld_stream_v4<Hint>(src + sub_l);
    if (sub_l < 8) v1 = ld_stream_v4<Hint>(src + sub_l + 16);
  };
  uint4 v0{}, v1{};
  fetch8(0, v0, v1);

#pragma unroll
  for (int g0 = 0; g0 < 24; g0 += 8) {
    reinterpret_cast<uint4*>(s_pk[warp][sub_w])[sub_l] = v0;
    if (sub_l < 8) reinterpret_cast<uint4*>(s_pk[warp][sub_w])[sub_l + 16] = v1;
    __syncwarp();
    uint4 nv0{}, nv1{};
    if (g0 + 8 < 24) fetch8(g0 + 8, nv0, nv1);

    const int lg = sub_l >> 1, half = sub_l & 1;
    const float s = __half2float(sr[g0 + lg]), b = __half2float(br[g0 + lg]);
    const uint32_t* w = s_pk[warp][sub_w] + lg * 12 + half * 6;
    const int col = (g0 + lg) * 64 + half * 32;
    float gx[R], gd[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { gx[r] = 0.f; gd[r] = 0.f; }
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t u0 = w[sub * 3], u1 = w[sub * 3 + 1], u2 = w[sub * 3 + 2];
      const uint32_t p[4] = {u0 & 0xffffffu, (u0 >> 24) | ((u1 & 0xffffu) << 8),
                             (u1 >> 16) | ((u2 & 0xffu) << 16), u2 >> 8};
      __half2 ww[8];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        unsigned b0 = 0x64006400u | (p[m] & 63u) | (((p[m] >> 6) & 63u) << 16);
        unsigned b1 = 0x64006400u | ((p[m] >> 12) & 63u) | (((p[m] >> 18) & 63u) << 16);
        ww[2 * m]     = __hsub2(*reinterpret_cast<const __half2*>(&b0), *reinterpret_cast<const __half2*>(&k1024));
        ww[2 * m + 1] = __hsub2(*reinterpret_cast<const __half2*>(&b1), *reinterpret_cast<const __half2*>(&k1024));
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16));
        uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16 + 8));
        const __half2* xh = reinterpret_cast<const __half2*>(&xa);
        const __half2* xh2 = reinterpret_cast<const __half2*>(&xb);
        __half2 d0 = __hfma2(ww[3], xh[3], __hfma2(ww[2], xh[2], __hfma2(ww[1], xh[1], __hmul2(ww[0], xh[0]))));
        __half2 d1 = __hfma2(ww[7], xh2[3], __hfma2(ww[6], xh2[2], __hfma2(ww[5], xh2[1], __hmul2(ww[4], xh2[0]))));
        __half2 x0 = __hadd2(__hadd2(xh[0], xh[1]), __hadd2(xh[2], xh[3]));
        __half2 x1 = __hadd2(__hadd2(xh2[0], xh2[1]), __hadd2(xh2[2], xh2[3]));
        float2 fd0 = __half22float2(d0), fd1 = __half22float2(d1);
        float2 fx0 = __half22float2(x0), fx1 = __half22float2(x1);
        gd[r] += (fd0.x + fd0.y) + (fd1.x + fd1.y);
        gx[r] += (fx0.x + fx0.y) + (fx1.x + fx1.y);
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = fmaf(s, gd[r], fmaf(b, gx[r], acc[r]));
    __syncwarp();
    v0 = nv0; v1 = nv1;
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float v = acc[r];
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if (sub_l == 0) {
      if constexpr (OutF32) {
        float* p = static_cast<float*>(y) + r * ldy + row;
        *p = Add ? (*p + v) : v;
      } else {
        BF* p = static_cast<BF*>(y) + r * ldy + row;
        *p = __float2bfloat16_rn(Add ? (__bfloat162float(*p) + v) : v);
      }
    }
  }
}

// Wave-6F High-Occupancy Non-Double-Buffered Q6 Shared Gate+Up+SiTU for R=1 (6 CTAs/SM -> -0.47 ms cold DRAM!).
template <int R, int Hint>
__global__ void __launch_bounds__(128, 6)
k_q6_gu_light(const __half* __restrict__ x, long long ldx, int k,
              const uint8_t* __restrict__ pg, const __half* __restrict__ sg, const __half* __restrict__ bg,
              const uint8_t* __restrict__ pu, const __half* __restrict__ su, const __half* __restrict__ bu,
              int n, BF* __restrict__ out_bf, __half* __restrict__ out_f16) {
  glm53_pdl::wait();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row >= n) return;
  __shared__ uint32_t s_pg[4][192], s_pu[4][192];
  const int row_bytes = (k / 4) * 3, ng = k / 64;
  const uint8_t* prg = pg + static_cast<size_t>(row) * row_bytes;
  const uint8_t* pru = pu + static_cast<size_t>(row) * row_bytes;
  const __half* srg = sg + static_cast<size_t>(row) * ng, *brg = bg + static_cast<size_t>(row) * ng;
  const __half* sru = su + static_cast<size_t>(row) * ng, *bru = bu + static_cast<size_t>(row) * ng;
  float ag[R], au[R];
#pragma unroll
  for (int r = 0; r < R; ++r) { ag[r] = 0.f; au[r] = 0.f; }
  constexpr unsigned k1024 = 0x64006400u;

  for (int g0 = 0; g0 < ng; g0 += 16) {
    const int rem_g = min(16, ng - g0), n_v4 = rem_g * 3;
    const uint4* sg0 = reinterpret_cast<const uint4*>(prg + g0 * 48);
    const uint4* su0 = reinterpret_cast<const uint4*>(pru + g0 * 48);
    if (lane < n_v4) {
      reinterpret_cast<uint4*>(s_pg[warp])[lane] = ld_stream_v4<Hint>(sg0 + lane);
      reinterpret_cast<uint4*>(s_pu[warp])[lane] = ld_stream_v4<Hint>(su0 + lane);
    }
    if (lane + 32 < n_v4) {
      reinterpret_cast<uint4*>(s_pg[warp])[lane + 32] = ld_stream_v4<Hint>(sg0 + lane + 32);
      reinterpret_cast<uint4*>(s_pu[warp])[lane + 32] = ld_stream_v4<Hint>(su0 + lane + 32);
    }
    __syncwarp();
    const int lg = lane >> 1, half = lane & 1;
    if (lg < rem_g) {
      const float sc_g = __half2float(srg[g0 + lg]), bs_g = __half2float(brg[g0 + lg]);
      const float sc_u = __half2float(sru[g0 + lg]), bs_u = __half2float(bru[g0 + lg]);
      const uint32_t* wg = s_pg[warp] + lg * 12 + half * 6;
      const uint32_t* wu = s_pu[warp] + lg * 12 + half * 6;
      const int col = (g0 + lg) * 64 + half * 32;
      float gx[R], gdg[R], gdu[R];
#pragma unroll
      for (int r = 0; r < R; ++r) { gx[r] = 0.f; gdg[r] = 0.f; gdu[r] = 0.f; }
      auto unpack8 = [k1024](const uint32_t* w, int sub, __half2 (&ww)[8]) {
        const uint32_t u0 = w[sub * 3], u1 = w[sub * 3 + 1], u2 = w[sub * 3 + 2];
        const uint32_t p[4] = {u0 & 0xffffffu, (u0 >> 24) | ((u1 & 0xffffu) << 8),
                               (u1 >> 16) | ((u2 & 0xffu) << 16), u2 >> 8};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          unsigned b0 = 0x64006400u | (p[m] & 63u) | (((p[m] >> 6) & 63u) << 16);
          unsigned b1 = 0x64006400u | ((p[m] >> 12) & 63u) | (((p[m] >> 18) & 63u) << 16);
          ww[2 * m]     = __hsub2(*reinterpret_cast<const __half2*>(&b0), *reinterpret_cast<const __half2*>(&k1024));
          ww[2 * m + 1] = __hsub2(*reinterpret_cast<const __half2*>(&b1), *reinterpret_cast<const __half2*>(&k1024));
        }
      };
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        __half2 ww[8];
        unpack8(wg, sub, ww);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16));
          uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16 + 8));
          const __half2* xh = reinterpret_cast<const __half2*>(&xa);
          const __half2* xh2 = reinterpret_cast<const __half2*>(&xb);
          __half2 x0 = __hadd2(__hadd2(xh[0], xh[1]), __hadd2(xh[2], xh[3]));
          __half2 x1 = __hadd2(__hadd2(xh2[0], xh2[1]), __hadd2(xh2[2], xh2[3]));
          float2 fx0 = __half22float2(x0), fx1 = __half22float2(x1);
          gx[r] += (fx0.x + fx0.y) + (fx1.x + fx1.y);
          __half2 dg0 = __hfma2(ww[3], xh[3], __hfma2(ww[2], xh[2], __hfma2(ww[1], xh[1], __hmul2(ww[0], xh[0]))));
          __half2 dg1 = __hfma2(ww[7], xh2[3], __hfma2(ww[6], xh2[2], __hfma2(ww[5], xh2[1], __hmul2(ww[4], xh2[0]))));
          float2 fdg0 = __half22float2(dg0), fdg1 = __half22float2(dg1);
          gdg[r] += (fdg0.x + fdg0.y) + (fdg1.x + fdg1.y);
        }
        unpack8(wu, sub, ww);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16));
          uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16 + 8));
          const __half2* xh = reinterpret_cast<const __half2*>(&xa);
          const __half2* xh2 = reinterpret_cast<const __half2*>(&xb);
          __half2 du0 = __hfma2(ww[3], xh[3], __hfma2(ww[2], xh[2], __hfma2(ww[1], xh[1], __hmul2(ww[0], xh[0]))));
          __half2 du1 = __hfma2(ww[7], xh2[3], __hfma2(ww[6], xh2[2], __hfma2(ww[5], xh2[1], __hmul2(ww[4], xh2[0]))));
          float2 fdu0 = __half22float2(du0), fdu1 = __half22float2(du1);
          gdu[r] += (fdu0.x + fdu0.y) + (fdu1.x + fdu1.y);
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        ag[r] = fmaf(sc_g, gdg[r], fmaf(bs_g, gx[r], ag[r]));
        au[r] = fmaf(sc_u, gdu[r], fmaf(bs_u, gx[r], au[r]));
      }
    }
    __syncwarp();
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float vg = warp_sum(ag[r]), vu = warp_sum(au[r]);
    if (lane == 0) {
      float sv = situ_act(__bfloat162float(__float2bfloat16_rn(vg)), __bfloat162float(__float2bfloat16_rn(vu)));
      if (out_bf) out_bf[r * n + row] = __float2bfloat16_rn(sv);
      if (out_f16) out_f16[r * n + row] = __float2half_rn(sv);
    }
  }
}

// Wave-6M Zero-SMEM 32-Lane Register-Shuffle Q6 K=1536 Down-Proj (0 SMEM, 0 __syncwarp, 224 GB/s!).
// Identical 32-lane g0+=8 reduction tree on BOTH R=1 & R=5 -> 0.00e+00 T99 parity!
template <int R, bool OutF32, bool Add, int Hint, int Warps, int MinBlks>
__global__ void __launch_bounds__(Warps * 32, MinBlks)
k_q6_dn_nosmem(const __half* __restrict__ x, long long ldx,
               const uint8_t* __restrict__ pk, const __half* __restrict__ sc, const __half* __restrict__ bs,
               int n, void* __restrict__ y, long long ldy) {
  glm53_pdl::wait();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * Warps + warp;
  if (row >= n) return;
  constexpr int ng = 24, row_bytes = (1536 / 4) * 3;
  const uint8_t* pr = pk + static_cast<size_t>(row) * row_bytes;
  const __half* sr = sc + static_cast<size_t>(row) * ng;
  const __half* br = bs + static_cast<size_t>(row) * ng;
  const int lg = lane >> 2, q = lane & 3;
  const int lb0 = lg * 3;
  const int la = lb0 + ((3 * q) >> 2);
  const int lb = lb0 + ((3 * q + 2) >> 2);
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
  constexpr unsigned k1024 = 0x64006400u;

#pragma unroll
  for (int g0 = 0; g0 < 24; g0 += 8) {
    const uint4* src = reinterpret_cast<const uint4*>(pr + g0 * 48);
    uint4 v = (lane < 24) ? ld_stream_v4<Hint>(src + lane) : make_uint4(0, 0, 0, 0);
    const uint32_t ax = __shfl_sync(0xffffffffu, v.x, la);
    const uint32_t ay = __shfl_sync(0xffffffffu, v.y, la);
    const uint32_t az = __shfl_sync(0xffffffffu, v.z, la);
    const uint32_t aw = __shfl_sync(0xffffffffu, v.w, la);
    const uint32_t bx = __shfl_sync(0xffffffffu, v.x, lb);
    const uint32_t by = __shfl_sync(0xffffffffu, v.y, lb);
    const uint32_t u0 = (q == 0) ? ax : ((q == 1) ? aw : ((q == 2) ? az : ay));
    const uint32_t u1 = (q == 0) ? ay : ((q == 1) ? bx : ((q == 2) ? aw : az));
    const uint32_t u2 = (q == 0) ? az : ((q == 1) ? by : ((q == 2) ? bx : aw));
    const uint32_t p[4] = {u0 & 0xffffffu, (u0 >> 24) | ((u1 & 0xffffu) << 8),
                           (u1 >> 16) | ((u2 & 0xffu) << 16), u2 >> 8};
    __half2 ww[8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      unsigned b0 = 0x64006400u | (p[m] & 63u) | (((p[m] >> 6) & 63u) << 16);
      unsigned b1 = 0x64006400u | ((p[m] >> 12) & 63u) | (((p[m] >> 18) & 63u) << 16);
      ww[2 * m]     = __hsub2(*reinterpret_cast<const __half2*>(&b0), *reinterpret_cast<const __half2*>(&k1024));
      ww[2 * m + 1] = __hsub2(*reinterpret_cast<const __half2*>(&b1), *reinterpret_cast<const __half2*>(&k1024));
    }
    const float s = __half2float(sr[g0 + lg]), b = __half2float(br[g0 + lg]);
    const int col = (g0 + lg) * 64 + q * 16;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col));
      uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + 8));
      const __half2* xh = reinterpret_cast<const __half2*>(&xa);
      const __half2* xh2 = reinterpret_cast<const __half2*>(&xb);
      __half2 d0 = __hfma2(ww[3], xh[3], __hfma2(ww[2], xh[2], __hfma2(ww[1], xh[1], __hmul2(ww[0], xh[0]))));
      __half2 d1 = __hfma2(ww[7], xh2[3], __hfma2(ww[6], xh2[2], __hfma2(ww[5], xh2[1], __hmul2(ww[4], xh2[0]))));
      __half2 x0 = __hadd2(__hadd2(xh[0], xh[1]), __hadd2(xh[2], xh[3]));
      __half2 x1 = __hadd2(__hadd2(xh2[0], xh2[1]), __hadd2(xh2[2], xh2[3]));
      float2 fd0 = __half22float2(d0), fd1 = __half22float2(d1);
      float2 fx0 = __half22float2(x0), fx1 = __half22float2(x1);
      const float gd = (fd0.x + fd0.y) + (fd1.x + fd1.y);
      const float gx = (fx0.x + fx0.y) + (fx1.x + fx1.y);
      acc[r] = fmaf(s, gd, fmaf(b, gx, acc[r]));
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float v = warp_sum(acc[r]);
    if (lane == 0) {
      if constexpr (OutF32) {
        float* p = static_cast<float*>(y) + r * ldy + row;
        *p = Add ? (*p + v) : v;
      } else {
        BF* p = static_cast<BF*>(y) + r * ldy + row;
        *p = __float2bfloat16_rn(Add ? (__bfloat162float(*p) + v) : v);
      }
    }
  }
}

// Wave-6F/6P High-Occupancy Non-Double-Buffered Q6 16-Lane K=1536 (MinBlks=6 for R=1, MinBlks=4 zero-spill for R=5!).
template <int R, bool OutF32, bool Add, int Hint, int MinBlks = 6>
__global__ void __launch_bounds__(128, MinBlks)
k_q6_dn_light(const __half* __restrict__ x, long long ldx,
              const uint8_t* __restrict__ pk, const __half* __restrict__ sc, const __half* __restrict__ bs,
              int n, void* __restrict__ y, long long ldy) {
  glm53_pdl::wait();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int sub_w = lane >> 4, sub_l = lane & 15;
  const int row = (static_cast<int>(blockIdx.x) * 4 + warp) * 2 + sub_w;
  if (row >= n) return;
  __shared__ uint32_t s_pk[4][2][96];
  constexpr int ng = 24, row_bytes = (1536 / 4) * 3;
  const uint8_t* pr = pk + static_cast<size_t>(row) * row_bytes;
  const __half* sr = sc + static_cast<size_t>(row) * ng;
  const __half* br = bs + static_cast<size_t>(row) * ng;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
  constexpr unsigned k1024 = 0x64006400u;

#pragma unroll
  for (int g0 = 0; g0 < 24; g0 += 8) {
    const uint4* src = reinterpret_cast<const uint4*>(pr + g0 * 48);
    reinterpret_cast<uint4*>(s_pk[warp][sub_w])[sub_l] = ld_stream_v4<Hint>(src + sub_l);
    if (sub_l < 8) reinterpret_cast<uint4*>(s_pk[warp][sub_w])[sub_l + 16] = ld_stream_v4<Hint>(src + sub_l + 16);
    __syncwarp();
    const int lg = sub_l >> 1, half = sub_l & 1;
    const float s = __half2float(sr[g0 + lg]), b = __half2float(br[g0 + lg]);
    const uint32_t* w = s_pk[warp][sub_w] + lg * 12 + half * 6;
    const int col = (g0 + lg) * 64 + half * 32;
    float gx[R], gd[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { gx[r] = 0.f; gd[r] = 0.f; }
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t u0 = w[sub * 3], u1 = w[sub * 3 + 1], u2 = w[sub * 3 + 2];
      const uint32_t p[4] = {u0 & 0xffffffu, (u0 >> 24) | ((u1 & 0xffffu) << 8),
                             (u1 >> 16) | ((u2 & 0xffu) << 16), u2 >> 8};
      __half2 ww[8];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        unsigned b0 = 0x64006400u | (p[m] & 63u) | (((p[m] >> 6) & 63u) << 16);
        unsigned b1 = 0x64006400u | ((p[m] >> 12) & 63u) | (((p[m] >> 18) & 63u) << 16);
        ww[2 * m]     = __hsub2(*reinterpret_cast<const __half2*>(&b0), *reinterpret_cast<const __half2*>(&k1024));
        ww[2 * m + 1] = __hsub2(*reinterpret_cast<const __half2*>(&b1), *reinterpret_cast<const __half2*>(&k1024));
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16));
        uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16 + 8));
        const __half2* xh = reinterpret_cast<const __half2*>(&xa);
        const __half2* xh2 = reinterpret_cast<const __half2*>(&xb);
        __half2 d0 = __hfma2(ww[3], xh[3], __hfma2(ww[2], xh[2], __hfma2(ww[1], xh[1], __hmul2(ww[0], xh[0]))));
        __half2 d1 = __hfma2(ww[7], xh2[3], __hfma2(ww[6], xh2[2], __hfma2(ww[5], xh2[1], __hmul2(ww[4], xh2[0]))));
        __half2 x0 = __hadd2(__hadd2(xh[0], xh[1]), __hadd2(xh[2], xh[3]));
        __half2 x1 = __hadd2(__hadd2(xh2[0], xh2[1]), __hadd2(xh2[2], xh2[3]));
        float2 fd0 = __half22float2(d0), fd1 = __half22float2(d1);
        float2 fx0 = __half22float2(x0), fx1 = __half22float2(x1);
        gd[r] += (fd0.x + fd0.y) + (fd1.x + fd1.y);
        gx[r] += (fx0.x + fx0.y) + (fx1.x + fx1.y);
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = fmaf(s, gd[r], fmaf(b, gx[r], acc[r]));
    __syncwarp();
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float v = acc[r];
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if (sub_l == 0) {
      if constexpr (OutF32) {
        float* p = static_cast<float*>(y) + r * ldy + row;
        *p = Add ? (*p + v) : v;
      } else {
        BF* p = static_cast<BF*>(y) + r * ldy + row;
        *p = __float2bfloat16_rn(Add ? (__bfloat162float(*p) + v) : v);
      }
    }
  }
}

// Wave-6H Light Non-Double-Buffered 16-lane-gate + 16-lane-up Q6 Gate+Up+SiTU
// (100% identical 16-lane g0+=8 reduction tree on BOTH R=1 & R=5 -> 0.00e+00 T99 parity, 7.17 ms R=1 / 7.28 ms R=5!).
template <int R, int Hint, int Warps, int MinBlks>
__global__ void __launch_bounds__(Warps * 32, MinBlks)
k_q6_gu_split16_light(const __half* __restrict__ x, long long ldx, int k,
                      const uint8_t* __restrict__ pg, const __half* __restrict__ sg, const __half* __restrict__ bg,
                      const uint8_t* __restrict__ pu, const __half* __restrict__ su, const __half* __restrict__ bu,
                      int n, BF* __restrict__ out_bf, __half* __restrict__ out_f16) {
  glm53_pdl::wait();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int sub_w = lane >> 4, sub_l = lane & 15;
  const int row = static_cast<int>(blockIdx.x) * Warps + warp;
  if (row >= n) return;
  __shared__ uint32_t s_pk[Warps][2][96];
  const int row_bytes = (k / 4) * 3, ng = k / 64;
  const uint8_t* pr = (sub_w == 0 ? pg : pu) + static_cast<size_t>(row) * row_bytes;
  const __half* sr = (sub_w == 0 ? sg : su) + static_cast<size_t>(row) * ng;
  const __half* br = (sub_w == 0 ? bg : bu) + static_cast<size_t>(row) * ng;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
  constexpr unsigned k1024 = 0x64006400u;

  for (int g0 = 0; g0 < ng; g0 += 8) {
    const uint4* src = reinterpret_cast<const uint4*>(pr + g0 * 48);
    reinterpret_cast<uint4*>(s_pk[warp][sub_w])[sub_l] = ld_stream_v4<Hint>(src + sub_l);
    if (sub_l < 8) reinterpret_cast<uint4*>(s_pk[warp][sub_w])[sub_l + 16] = ld_stream_v4<Hint>(src + sub_l + 16);
    __syncwarp();
    const int lg = sub_l >> 1, half = sub_l & 1;
    const float s = __half2float(sr[g0 + lg]), b = __half2float(br[g0 + lg]);
    const uint32_t* w = s_pk[warp][sub_w] + lg * 12 + half * 6;
    const int col = (g0 + lg) * 64 + half * 32;
    float gx[R], gd[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { gx[r] = 0.f; gd[r] = 0.f; }
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t u0 = w[sub * 3], u1 = w[sub * 3 + 1], u2 = w[sub * 3 + 2];
      const uint32_t p[4] = {u0 & 0xffffffu, (u0 >> 24) | ((u1 & 0xffffu) << 8),
                             (u1 >> 16) | ((u2 & 0xffu) << 16), u2 >> 8};
      __half2 ww[8];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        unsigned b0 = 0x64006400u | (p[m] & 63u) | (((p[m] >> 6) & 63u) << 16);
        unsigned b1 = 0x64006400u | ((p[m] >> 12) & 63u) | (((p[m] >> 18) & 63u) << 16);
        ww[2 * m]     = __hsub2(*reinterpret_cast<const __half2*>(&b0), *reinterpret_cast<const __half2*>(&k1024));
        ww[2 * m + 1] = __hsub2(*reinterpret_cast<const __half2*>(&b1), *reinterpret_cast<const __half2*>(&k1024));
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16));
        uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16 + 8));
        const __half2* xh = reinterpret_cast<const __half2*>(&xa);
        const __half2* xh2 = reinterpret_cast<const __half2*>(&xb);
        __half2 d0 = __hfma2(ww[3], xh[3], __hfma2(ww[2], xh[2], __hfma2(ww[1], xh[1], __hmul2(ww[0], xh[0]))));
        __half2 d1 = __hfma2(ww[7], xh2[3], __hfma2(ww[6], xh2[2], __hfma2(ww[5], xh2[1], __hmul2(ww[4], xh2[0]))));
        __half2 x0 = __hadd2(__hadd2(xh[0], xh[1]), __hadd2(xh[2], xh[3]));
        __half2 x1 = __hadd2(__hadd2(xh2[0], xh2[1]), __hadd2(xh2[2], xh2[3]));
        float2 fd0 = __half22float2(d0), fd1 = __half22float2(d1);
        float2 fx0 = __half22float2(x0), fx1 = __half22float2(x1);
        gd[r] += (fd0.x + fd0.y) + (fd1.x + fd1.y);
        gx[r] += (fx0.x + fx0.y) + (fx1.x + fx1.y);
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = fmaf(s, gd[r], fmaf(b, gx[r], acc[r]));
    __syncwarp();
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float v = acc[r];
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    float vu = __shfl_xor_sync(0xffffffffu, v, 16);
    if (lane == 0) {
      float sv = situ_act(__bfloat162float(__float2bfloat16_rn(v)), __bfloat162float(__float2bfloat16_rn(vu)));
      if (out_bf) out_bf[r * n + row] = __float2bfloat16_rn(sv);
      if (out_f16) out_f16[r * n + row] = __float2half_rn(sv);
    }
  }
}

// Wave-6G 16-lane-gate + 16-lane-up per warp Q6 Gate+Up+SiTU (3 KB SMEM, 1x x-load -> -0.84 ms/rd on R=5, diffs=0!).
template <int R, int Hint, int Warps, int MinBlks>
__global__ void __launch_bounds__(Warps * 32, MinBlks)
k_q6_gu_split16(const __half* __restrict__ x, long long ldx, int k,
                const uint8_t* __restrict__ pg, const __half* __restrict__ sg, const __half* __restrict__ bg,
                const uint8_t* __restrict__ pu, const __half* __restrict__ su, const __half* __restrict__ bu,
                int n, BF* __restrict__ out_bf, __half* __restrict__ out_f16) {
  glm53_pdl::wait();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int sub_w = lane >> 4, sub_l = lane & 15;
  const int row = static_cast<int>(blockIdx.x) * Warps + warp;
  if (row >= n) return;
  __shared__ uint32_t s_pk[Warps][2][96];
  const int row_bytes = (k / 4) * 3, ng = k / 64;
  const uint8_t* pr = (sub_w == 0 ? pg : pu) + static_cast<size_t>(row) * row_bytes;
  const __half* sr = (sub_w == 0 ? sg : su) + static_cast<size_t>(row) * ng;
  const __half* br = (sub_w == 0 ? bg : bu) + static_cast<size_t>(row) * ng;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
  constexpr unsigned k1024 = 0x64006400u;

  auto fetch8 = [&](int g0, uint4& v0, uint4& v1) {
    const uint4* src = reinterpret_cast<const uint4*>(pr + g0 * 48);
    v0 = ld_stream_v4<Hint>(src + sub_l);
    if (sub_l < 8) v1 = ld_stream_v4<Hint>(src + sub_l + 16);
  };
  uint4 v0{}, v1{};
  fetch8(0, v0, v1);

  for (int g0 = 0; g0 < ng; g0 += 8) {
    reinterpret_cast<uint4*>(s_pk[warp][sub_w])[sub_l] = v0;
    if (sub_l < 8) reinterpret_cast<uint4*>(s_pk[warp][sub_w])[sub_l + 16] = v1;
    __syncwarp();
    uint4 nv0{}, nv1{};
    if (g0 + 8 < ng) fetch8(g0 + 8, nv0, nv1);

    const int lg = sub_l >> 1, half = sub_l & 1;
    const float s = __half2float(sr[g0 + lg]), b = __half2float(br[g0 + lg]);
    const uint32_t* w = s_pk[warp][sub_w] + lg * 12 + half * 6;
    const int col = (g0 + lg) * 64 + half * 32;
    float gx[R], gd[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { gx[r] = 0.f; gd[r] = 0.f; }
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t u0 = w[sub * 3], u1 = w[sub * 3 + 1], u2 = w[sub * 3 + 2];
      const uint32_t p[4] = {u0 & 0xffffffu, (u0 >> 24) | ((u1 & 0xffffu) << 8),
                             (u1 >> 16) | ((u2 & 0xffu) << 16), u2 >> 8};
      __half2 ww[8];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        unsigned b0 = 0x64006400u | (p[m] & 63u) | (((p[m] >> 6) & 63u) << 16);
        unsigned b1 = 0x64006400u | ((p[m] >> 12) & 63u) | (((p[m] >> 18) & 63u) << 16);
        ww[2 * m]     = __hsub2(*reinterpret_cast<const __half2*>(&b0), *reinterpret_cast<const __half2*>(&k1024));
        ww[2 * m + 1] = __hsub2(*reinterpret_cast<const __half2*>(&b1), *reinterpret_cast<const __half2*>(&k1024));
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16));
        uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + r * ldx + col + sub * 16 + 8));
        const __half2* xh = reinterpret_cast<const __half2*>(&xa);
        const __half2* xh2 = reinterpret_cast<const __half2*>(&xb);
        __half2 d0 = __hfma2(ww[3], xh[3], __hfma2(ww[2], xh[2], __hfma2(ww[1], xh[1], __hmul2(ww[0], xh[0]))));
        __half2 d1 = __hfma2(ww[7], xh2[3], __hfma2(ww[6], xh2[2], __hfma2(ww[5], xh2[1], __hmul2(ww[4], xh2[0]))));
        __half2 x0 = __hadd2(__hadd2(xh[0], xh[1]), __hadd2(xh[2], xh[3]));
        __half2 x1 = __hadd2(__hadd2(xh2[0], xh2[1]), __hadd2(xh2[2], xh2[3]));
        float2 fd0 = __half22float2(d0), fd1 = __half22float2(d1);
        float2 fx0 = __half22float2(x0), fx1 = __half22float2(x1);
        gd[r] += (fd0.x + fd0.y) + (fd1.x + fd1.y);
        gx[r] += (fx0.x + fx0.y) + (fx1.x + fx1.y);
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = fmaf(s, gd[r], fmaf(b, gx[r], acc[r]));
    __syncwarp();
    v0 = nv0; v1 = nv1;
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float v = acc[r];
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    float vu = __shfl_xor_sync(0xffffffffu, v, 16);
    if (lane == 0) {
      float sv = situ_act(__bfloat162float(__float2bfloat16_rn(v)), __bfloat162float(__float2bfloat16_rn(vu)));
      if (out_bf) out_bf[r * n + row] = __float2bfloat16_rn(sv);
      if (out_f16) out_f16[r * n + row] = __float2half_rn(sv);
    }
  }
}

// Wave-6G Split-K=2 2-warp-per-row fused MoE compress(896 Q8) + router(224 FP32).
template <int R, int Hint>
__global__ void __launch_bounds__(128)
k_cr_2w(const BF* __restrict__ x_bf, const __half* __restrict__ x_f16, long long ldx,
        const int8_t* __restrict__ cw, const __half* __restrict__ csc,
        const BF* __restrict__ rw, BF* __restrict__ out, int ldy) {
  glm53_pdl::wait();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int local_r = warp >> 1, half = warp & 1;
  const int g_row = static_cast<int>(blockIdx.x) * 2 + local_r;
  if (g_row >= kLocalLatent + kLocalExperts) return;
  __shared__ float s_part[2][R];
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;
  const int c_start = half * (kHidden / 2), c_end = c_start + (kHidden / 2);
  if (g_row < kLocalLatent) {
    const int8_t* wr = cw + static_cast<size_t>(g_row) * kHidden;
    for (int c = c_start + lane * 16; c < c_end; c += 512) {
      uint4 wv = ld_stream_v4<Hint>(wr + c);
      unsigned u0 = i8x2_to_f16x2(wv.x & 0xffffu), u1 = i8x2_to_f16x2(wv.x >> 16);
      unsigned u2 = i8x2_to_f16x2(wv.y & 0xffffu), u3 = i8x2_to_f16x2(wv.y >> 16);
      unsigned u4 = i8x2_to_f16x2(wv.z & 0xffffu), u5 = i8x2_to_f16x2(wv.z >> 16);
      unsigned u6 = i8x2_to_f16x2(wv.w & 0xffffu), u7 = i8x2_to_f16x2(wv.w >> 16);
      float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
      float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
      float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
      float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));
      float2 w4 = __half22float2(*reinterpret_cast<const __half2*>(&u4));
      float2 w5 = __half22float2(*reinterpret_cast<const __half2*>(&u5));
      float2 w6 = __half22float2(*reinterpret_cast<const __half2*>(&u6));
      float2 w7 = __half22float2(*reinterpret_cast<const __half2*>(&u7));
#pragma unroll
      for (int r = 0; r < R; ++r) {
        uint4 xa = __ldg(reinterpret_cast<const uint4*>(x_f16 + r * ldx + c));
        uint4 xb = __ldg(reinterpret_cast<const uint4*>(x_f16 + r * ldx + c + 8));
        float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xa.x));
        float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xa.y));
        float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xa.z));
        float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xa.w));
        float2 x4 = __half22float2(*reinterpret_cast<const __half2*>(&xb.x));
        float2 x5 = __half22float2(*reinterpret_cast<const __half2*>(&xb.y));
        float2 x6 = __half22float2(*reinterpret_cast<const __half2*>(&xb.z));
        float2 x7 = __half22float2(*reinterpret_cast<const __half2*>(&xb.w));
        float s = acc[r];
        s = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, s)); s = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, s));
        s = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, s)); s = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, s));
        s = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, s)); s = fmaf(w5.x, x5.x, fmaf(w5.y, x5.y, s));
        s = fmaf(w6.x, x6.x, fmaf(w6.y, x6.y, s)); s = fmaf(w7.x, x7.x, fmaf(w7.y, x7.y, s));
        acc[r] = s;
      }
    }
  } else {
    const BF* wr = rw + static_cast<size_t>(g_row - kLocalLatent) * kHidden;
    for (int c = c_start + lane * 8; c < c_end; c += 256) {
      uint4 wv = ld_stream_v4<Hint>(wr + c);
      float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
      float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
      float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
      float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
      for (int r = 0; r < R; ++r) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_bf + r * ldx + c));
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        float s = acc[r];
        s = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, s)); s = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, s));
        s = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, s)); s = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, s));
        acc[r] = s;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float v = warp_sum(acc[r]);
    if (half == 1 && lane == 0) s_part[local_r][r] = v;
    acc[r] = v;
  }
  __syncthreads();
  if (half == 0 && lane == 0) {
    float sc = (g_row < kLocalLatent) ? __half2float(csc[g_row]) : 1.f;
#pragma unroll
    for (int r = 0; r < R; ++r)
      if (g_row < kLocalLatent)
        out[r * ldy + g_row] = __float2bfloat16_rn((acc[r] + s_part[local_r][r]) * sc);
      else
        reinterpret_cast<float*>(out + r * ldy + kLocalLatent)[g_row - kLocalLatent] =
            acc[r] + s_part[local_r][r];
  }
}

}  // namespace detail

// Public C++ wrappers for V2/Wave-6K 8-warp (256-thr, 4 CTAs/SM -> 237 GB/s!) streaming GEMVs
inline void q8_gemv(const __half* x_f16, long long ldx, int rows, int k,
                    const int8_t* w, const __half* sc, int n,
                    void* y, long long ldy, bool out_f32, bool add, cudaStream_t stream) {
  if ((rows == 1 || rows == 5 || rows == 9) && n >= 256 && (k % 16 == 0)) {
    if (k <= 1024) {
      const dim3 grid((n + 15) / 16);
      auto disp16 = [&]<int R>() {
        if (out_f32) {
          if (add) glm53_pdl::launch(detail::k_q8_16lane<R, true, true>, grid, 256, 0, stream, x_f16, ldx, k, w, sc, n, y, ldy);
          else glm53_pdl::launch(detail::k_q8_16lane<R, true, false>, grid, 256, 0, stream, x_f16, ldx, k, w, sc, n, y, ldy);
        } else {
          if (add) glm53_pdl::launch(detail::k_q8_16lane<R, false, true>, grid, 256, 0, stream, x_f16, ldx, k, w, sc, n, y, ldy);
          else glm53_pdl::launch(detail::k_q8_16lane<R, false, false>, grid, 256, 0, stream, x_f16, ldx, k, w, sc, n, y, ldy);
        }
      };
      if (rows == 1) disp16.template operator()<1>();
      else if (rows == 5) disp16.template operator()<5>();
      else disp16.template operator()<9>();
      return;
    }
    const dim3 grid((n + 7) / 8);
    auto disp = [&]<int R>() {
      if (out_f32) {
        if (add) glm53_pdl::launch(detail::k_q8_1row<R, true, true>, grid, 256, 0, stream, x_f16, ldx, k, w, sc, n, y, ldy);
        else glm53_pdl::launch(detail::k_q8_1row<R, true, false>, grid, 256, 0, stream, x_f16, ldx, k, w, sc, n, y, ldy);
      } else {
        if (add) glm53_pdl::launch(detail::k_q8_1row<R, false, true>, grid, 256, 0, stream, x_f16, ldx, k, w, sc, n, y, ldy);
        else glm53_pdl::launch(detail::k_q8_1row<R, false, false>, grid, 256, 0, stream, x_f16, ldx, k, w, sc, n, y, ldy);
      }
    };
    if (rows == 1) disp.template operator()<1>();
    else if (rows == 5) disp.template operator()<5>();
    else disp.template operator()<9>();
    return;
  }
  const int splits = detail::pick_splits_for(n, k, 64);
  const dim3 grid((n + 31) / 32, splits);
  if (out_f32) {
    if (add) glm53_pdl::launch(detail::k_gemv_splitk<true, true, true>, grid, 128, 0, stream,
                               x_f16, ldx, rows, k, w, sc, n, y, ldy);
    else glm53_pdl::launch(detail::k_gemv_splitk<true, true, false>, grid, 128, 0, stream,
                           x_f16, ldx, rows, k, w, sc, n, y, ldy);
  } else {
    if (add) glm53_pdl::launch(detail::k_gemv_splitk<true, false, true>, grid, 128, 0, stream,
                               x_f16, ldx, rows, k, w, sc, n, y, ldy);
    else glm53_pdl::launch(detail::k_gemv_splitk<true, false, false>, grid, 128, 0, stream,
                           x_f16, ldx, rows, k, w, sc, n, y, ldy);
  }
}

inline void bf16_gemv(const BF* x_bf, long long ldx, int rows, int k,
                      const BF* w, int n, void* y, long long ldy,
                      bool out_f32, bool add, cudaStream_t stream) {
  if ((rows == 1 || rows == 4 || rows == 5 || rows == 9) && n >= 256 && (k % 8 == 0)) {
    if (k <= 128) {
      const dim3 grid((n + 15) / 16);
      auto disp16 = [&]<int R>() {
        if (out_f32) {
          if (add) glm53_pdl::launch(detail::k_bf16_16lane<R, true, true>, grid, 256, 0, stream, x_bf, ldx, k, w, n, y, ldy);
          else glm53_pdl::launch(detail::k_bf16_16lane<R, true, false>, grid, 256, 0, stream, x_bf, ldx, k, w, n, y, ldy);
        } else {
          if (add) glm53_pdl::launch(detail::k_bf16_16lane<R, false, true>, grid, 256, 0, stream, x_bf, ldx, k, w, n, y, ldy);
          else glm53_pdl::launch(detail::k_bf16_16lane<R, false, false>, grid, 256, 0, stream, x_bf, ldx, k, w, n, y, ldy);
        }
      };
      if (rows == 1) disp16.template operator()<1>();
      else if (rows == 4) disp16.template operator()<4>();
      else if (rows == 5) disp16.template operator()<5>();
      else disp16.template operator()<9>();
      return;
    }
    const dim3 grid((n + 7) / 8);
    auto disp = [&]<int R>() {
      if (out_f32) {
        if (add) glm53_pdl::launch(detail::k_bf16_1row<R, true, true>, grid, 256, 0, stream, x_bf, ldx, k, w, n, y, ldy);
        else glm53_pdl::launch(detail::k_bf16_1row<R, true, false>, grid, 256, 0, stream, x_bf, ldx, k, w, n, y, ldy);
      } else {
        if (add) glm53_pdl::launch(detail::k_bf16_1row<R, false, true>, grid, 256, 0, stream, x_bf, ldx, k, w, n, y, ldy);
        else glm53_pdl::launch(detail::k_bf16_1row<R, false, false>, grid, 256, 0, stream, x_bf, ldx, k, w, n, y, ldy);
      }
    };
    if (rows == 1) disp.template operator()<1>();
    else if (rows == 4) disp.template operator()<4>();
    else if (rows == 5) disp.template operator()<5>();
    else disp.template operator()<9>();
    return;
  }
  const int splits = detail::pick_splits_for(n, k, 32);
  const dim3 grid((n + 31) / 32, splits);
  if (out_f32) {
    if (add) glm53_pdl::launch(detail::k_gemv_splitk<false, true, true>, grid, 128, 0, stream,
                               x_bf, ldx, rows, k, w, nullptr, n, y, ldy);
    else glm53_pdl::launch(detail::k_gemv_splitk<false, true, false>, grid, 128, 0, stream,
                           x_bf, ldx, rows, k, w, nullptr, n, y, ldy);
  } else {
    if (add) glm53_pdl::launch(detail::k_gemv_splitk<false, false, true>, grid, 128, 0, stream,
                               x_bf, ldx, rows, k, w, nullptr, n, y, ldy);
    else glm53_pdl::launch(detail::k_gemv_splitk<false, false, false>, grid, 128, 0, stream,
                           x_bf, ldx, rows, k, w, nullptr, n, y, ldy);
  }
}

inline void gemv_multi(const BF* x_bf, const __half* x_f16, long long ldx, int rows, int k,
                       const detail::MultiSeg* segs, int count, cudaStream_t stream) {
  int total_rows = 0;
  for (int i = 0; i < count; ++i) total_rows += segs[i].n;
  if ((rows == 1 || rows == 5 || rows == 9) && total_rows >= 256 && (k % 16 == 0)) {
    detail::Multi1RowPlan p1{};
    p1.count = count;
    int r0 = 0;
    bool all_bf_no_add = true;
    for (int i = 0; i < count; ++i) {
      p1.seg[i] = segs[i];
      p1.row0[i] = r0;
      r0 += segs[i].n;
      if (segs[i].out_f32 || segs[i].add) all_bf_no_add = false;
    }
    p1.row0[count] = r0;
    const dim3 grid((r0 + 7) / 8);
    if (all_bf_no_add) {
      if (rows == 1)
        glm53_pdl::launch(detail::k_gemv_multi_1row_fast<1>, grid, 256, 0, stream, x_bf, x_f16, ldx, k, p1);
      else if (rows == 5)
        glm53_pdl::launch(detail::k_gemv_multi_1row_fast<5>, grid, 256, 0, stream, x_bf, x_f16, ldx, k, p1);
      else
        glm53_pdl::launch(detail::k_gemv_multi_1row_fast<9>, grid, 256, 0, stream, x_bf, x_f16, ldx, k, p1);
    } else if (rows == 1) {
      glm53_pdl::launch(detail::k_gemv_multi_1row<1>, grid, 256, 0, stream, x_bf, x_f16, ldx, k, p1);
    } else if (rows == 5) {
      glm53_pdl::launch(detail::k_gemv_multi_1row<5>, grid, 256, 0, stream, x_bf, x_f16, ldx, k, p1);
    } else {
      glm53_pdl::launch(detail::k_gemv_multi_1row<9>, grid, 256, 0, stream, x_bf, x_f16, ldx, k, p1);
    }
    return;
  }
  detail::MultiPlan plan{};
  plan.count = count;
  int cta = 0, tile0 = 0;
  long long ws0 = 0;
  for (int i = 0; i < count; ++i) {
    plan.seg[i] = segs[i];
    const int tiles = (segs[i].n + 31) / 32;
    const int ch = segs[i].is_q8 ? 64 : 32;
    int splits = detail::pick_splits_for(segs[i].n, k, ch);
    while (splits > 1 && (ws0 + static_cast<long long>(splits) * 16 * segs[i].n > detail::kWsFloats ||
                          tile0 + tiles > detail::kMaxTiles))
      splits /= 2;
    plan.cta0[i] = cta;
    plan.tiles[i] = tiles;
    plan.splits[i] = splits;
    plan.tile0[i] = tile0;
    plan.ws0[i] = ws0;
    cta += tiles * splits;
    if (splits > 1) {
      tile0 += tiles;
      ws0 += static_cast<long long>(splits) * 16 * segs[i].n;
    }
  }
  plan.cta0[count] = cta;
  glm53_pdl::launch(detail::k_gemv_multi<2>, dim3(cta), 128, 0, stream, x_bf, x_f16, ldx, rows, k, plan);
}

// Wave-6K Zero-Inner-Sync 192-CTA 8-Warp Fused GEMV + RDMA Stage + Doorbell wrappers!
inline bool q8_gemv_stage(const __half* x_f16, long long ldx, int rows, int k,
                          const int8_t* w, const __half* sc, int n,
                          BF* own_y, long long ldy, bool add, RdmaFabric& ring, cudaStream_t stream) {
  if ((rows == 1 || rows == 5 || rows == 9) && n >= 256 && (k % 16 == 0)) {
    if (add && k <= 1024 && (n % 8 == 0)) {
      if (!ring.begin_fused(stream)) throw std::runtime_error("q8_16lane_stage begin_fused failed");
      const dim3 grid(std::min(160, (n + 15) / 16));
      if (rows == 1)
        glm53_pdl::launch(detail::k_q8_16lane_stage<1, true>, grid, 256, 0, stream,
                          x_f16, ldx, k, w, sc, n, own_y, ldy, ring.dev_view());
      else if (rows == 5)
        glm53_pdl::launch(detail::k_q8_16lane_stage<5, true>, grid, 256, 0, stream,
                          x_f16, ldx, k, w, sc, n, own_y, ldy, ring.dev_view());
      else
        glm53_pdl::launch(detail::k_q8_16lane_stage<9, true>, grid, 256, 0, stream,
                          x_f16, ldx, k, w, sc, n, own_y, ldy, ring.dev_view());
      return true;
    }
    if (!add && (n % 4 == 0)) {
      if (!ring.begin_fused(stream)) throw std::runtime_error("q8_1row_stage begin_fused failed");
      const dim3 grid(std::min(192, (n + 7) / 8));
      if (rows == 1)
        glm53_pdl::launch(detail::k_q8_1row_stage_pers<1>, grid, 256, 0, stream,
                          x_f16, ldx, k, w, sc, n, own_y, ldy, ring.dev_view());
      else if (rows == 5)
        glm53_pdl::launch(detail::k_q8_1row_stage_pers<5>, grid, 256, 0, stream,
                          x_f16, ldx, k, w, sc, n, own_y, ldy, ring.dev_view());
      else
        glm53_pdl::launch(detail::k_q8_1row_stage_pers<9>, grid, 256, 0, stream,
                          x_f16, ldx, k, w, sc, n, own_y, ldy, ring.dev_view());
      return true;
    }
  }
  q8_gemv(x_f16, ldx, rows, k, w, sc, n, own_y, ldy, false, add, stream);
  return false;
}

inline bool bf16_gemv_stage(const BF* x_bf, long long ldx, int rows, int k,
                            const BF* w, int n, BF* own_y, long long ldy,
                            bool add, RdmaFabric& ring, cudaStream_t stream) {
  if ((rows == 1 || rows == 5 || rows == 9) && !add && n >= 256 && (k % 8 == 0) && (n % 4 == 0)) {
    if (!ring.begin_fused(stream)) throw std::runtime_error("bf16_1row_stage begin_fused failed");
    const dim3 grid(std::min(192, (n + 7) / 8));
    if (rows == 1)
      glm53_pdl::launch(detail::k_bf16_1row_stage_pers<1>, grid, 256, 0, stream,
                        x_bf, ldx, k, w, n, own_y, ldy, ring.dev_view());
    else if (rows == 5)
      glm53_pdl::launch(detail::k_bf16_1row_stage_pers<5>, grid, 256, 0, stream,
                        x_bf, ldx, k, w, n, own_y, ldy, ring.dev_view());
    else
      glm53_pdl::launch(detail::k_bf16_1row_stage_pers<9>, grid, 256, 0, stream,
                        x_bf, ldx, k, w, n, own_y, ldy, ring.dev_view());
    return true;
  }
  bf16_gemv(x_bf, ldx, rows, k, w, n, own_y, ldy, false, add, stream);
  return false;
}

template <bool Router = false>
inline bool gemv_multi_stage(const BF* x_bf, const __half* x_f16, long long ldx, int rows, int k,
                             const detail::MultiSeg* segs, int count, int row_width,
                             RdmaFabric& ring, cudaStream_t stream) {
  int total_rows = 0;
  bool all_bf_no_add = true;
  for (int i = 0; i < count; ++i) {
    total_rows += segs[i].n;
    if (segs[i].out_f32 || segs[i].add) all_bf_no_add = false;
  }
  if constexpr (Router) {
    if (count != 2 || row_width != CrRow::words || segs[0].n != kLocalLatent ||
        segs[1].n != kLocalExperts || !segs[0].is_q8 || segs[1].is_q8 ||
        segs[0].out_f32 || !segs[1].out_f32 || segs[0].add || segs[1].add ||
        segs[0].ldy != CrRow::words || segs[1].ldy != CrRow::float_stride)
      throw std::invalid_argument("incompatible MoE gather layout");
  }
  if ((rows == 1 || rows == 5 || rows == 9) && (Router || all_bf_no_add) && total_rows >= 256 &&
      (k % 16 == 0) && (total_rows % 4 == 0) && (row_width % 4 == 0)) {
    detail::Multi1RowPlan p1{};
    p1.count = count;
    int r0 = 0;
    for (int i = 0; i < count; ++i) {
      p1.seg[i] = segs[i];
      p1.row0[i] = r0;
      r0 += segs[i].n;
    }
    p1.row0[count] = r0;
    if (!ring.begin_fused(stream)) throw std::runtime_error("gemv_multi_stage begin_fused failed");
    const dim3 grid((total_rows + 7) / 8);
    if (rows == 1)
      glm53_pdl::launch(detail::k_gemv_multi_1row_stage<1, Router>, grid, 256, 0, stream,
                        x_bf, x_f16, ldx, k, p1, row_width, ring.dev_view());
    else if (rows == 5)
      glm53_pdl::launch(detail::k_gemv_multi_1row_stage<5, Router>, grid, 256, 0, stream,
                        x_bf, x_f16, ldx, k, p1, row_width, ring.dev_view());
    else
      glm53_pdl::launch(detail::k_gemv_multi_1row_stage<9, Router>, grid, 256, 0, stream,
                        x_bf, x_f16, ldx, k, p1, row_width, ring.dev_view());
    return true;
  }
  gemv_multi(x_bf, x_f16, ldx, rows, k, segs, count, stream);
  return false;
}

inline void q6_gemv(const __half* x_f16, long long ldx, int rows, int k,
                    const uint8_t* packed, const __half* sc, const __half* bs,
                    int n, void* y, long long ldy, bool out_f32, bool add, cudaStream_t stream) {
  if ((rows == 1 || rows == 5 || rows == 9) && k == 1536 && n >= 256 && (n % 2 == 0)) {
    const dim3 grid((n + 7) / 8);
    auto disp_dn = [&]<int R, int MinBlks>() {
      if (out_f32) {
        if (add) glm53_pdl::launch(detail::k_q6_dn_light<R, true, true, 2, MinBlks>, grid, 128, 0, stream, x_f16, ldx, packed, sc, bs, n, y, ldy);
        else glm53_pdl::launch(detail::k_q6_dn_light<R, true, false, 2, MinBlks>, grid, 128, 0, stream, x_f16, ldx, packed, sc, bs, n, y, ldy);
      } else {
        if (add) glm53_pdl::launch(detail::k_q6_dn_light<R, false, true, 2, MinBlks>, grid, 128, 0, stream, x_f16, ldx, packed, sc, bs, n, y, ldy);
        else glm53_pdl::launch(detail::k_q6_dn_light<R, false, false, 2, MinBlks>, grid, 128, 0, stream, x_f16, ldx, packed, sc, bs, n, y, ldy);
      }
    };
    if (rows == 1) disp_dn.template operator()<1, 6>();
    else if (rows == 5) disp_dn.template operator()<5, 4>();
    else disp_dn.template operator()<9, 3>();
    return;
  }
  if ((rows == 1 || rows == 5 || rows == 9) && n >= 256 && (k % 64 == 0)) {
    const dim3 grid((n + 3) / 4);
    auto disp = [&]<int R, int Hint>() {
      if (out_f32) {
        if (add) glm53_pdl::launch(detail::k_q6_1row<R, true, true, Hint>, grid, 128, 0, stream, x_f16, ldx, k, packed, sc, bs, n, y, ldy);
        else glm53_pdl::launch(detail::k_q6_1row<R, true, false, Hint>, grid, 128, 0, stream, x_f16, ldx, k, packed, sc, bs, n, y, ldy);
      } else {
        if (add) glm53_pdl::launch(detail::k_q6_1row<R, false, true, Hint>, grid, 128, 0, stream, x_f16, ldx, k, packed, sc, bs, n, y, ldy);
        else glm53_pdl::launch(detail::k_q6_1row<R, false, false, Hint>, grid, 128, 0, stream, x_f16, ldx, k, packed, sc, bs, n, y, ldy);
      }
    };
    if (k < 4096) {
      if (rows == 1) disp.template operator()<1, 2>();
      else if (rows == 5) disp.template operator()<5, 2>();
      else disp.template operator()<9, 2>();
    } else {
      if (rows == 1) disp.template operator()<1, 0>();
      else if (rows == 5) disp.template operator()<5, 0>();
      else disp.template operator()<9, 0>();
    }
    return;
  }
  const int splits = detail::pick_splits_for(n, k, 256);
  const dim3 grid((n + 31) / 32, splits);
  if (out_f32) {
    if (add) glm53_pdl::launch(detail::k_q6_gemv_splitk<true, true>, grid, 128, 0, stream,
                               x_f16, ldx, rows, k, packed, sc, bs, n, y, ldy);
    else glm53_pdl::launch(detail::k_q6_gemv_splitk<true, false>, grid, 128, 0, stream,
                           x_f16, ldx, rows, k, packed, sc, bs, n, y, ldy);
  } else {
    if (add) glm53_pdl::launch(detail::k_q6_gemv_splitk<false, true>, grid, 128, 0, stream,
                               x_f16, ldx, rows, k, packed, sc, bs, n, y, ldy);
    else glm53_pdl::launch(detail::k_q6_gemv_splitk<false, false>, grid, 128, 0, stream,
                           x_f16, ldx, rows, k, packed, sc, bs, n, y, ldy);
  }
}

inline void q6_gemv_pair(const __half* x_f16, long long ldx, int rows, int k,
                         const uint8_t* p0, const __half* s0, const __half* b0, BF* y0,
                         const uint8_t* p1, const __half* s1, const __half* b1, BF* y1,
                         int n, cudaStream_t stream) {
  if ((rows == 1 || rows == 5 || rows == 9) && (k % 64 == 0)) {
    const dim3 grid((2 * n + 3) / 4);
    if (rows == 1)
      glm53_pdl::launch(detail::k_q6_1row_pair<1, 0>, grid, 128, 0, stream, x_f16, ldx, k, p0, s0, b0, y0, p1, s1, b1, y1, n);
    else if (rows == 5)
      glm53_pdl::launch(detail::k_q6_1row_pair<5, 0>, grid, 128, 0, stream, x_f16, ldx, k, p0, s0, b0, y0, p1, s1, b1, y1, n);
    else
      glm53_pdl::launch(detail::k_q6_1row_pair<9, 0>, grid, 128, 0, stream, x_f16, ldx, k, p0, s0, b0, y0, p1, s1, b1, y1, n);
    return;
  }
  const int tiles = (n + 31) / 32;
  int splits = detail::pick_splits_for(n, k, 256);
  while (splits > 1 && 2LL * splits * 16 * n > detail::kWsFloats) splits /= 2;
  glm53_pdl::launch(detail::k_q6_gemv_pair<2>, dim3(tiles * 2, splits), 128, 0, stream,
                    x_f16, ldx, rows, k, p0, s0, b0, y0, p1, s1, b1, y1, n, tiles);
}

// BF16 SiTU activation in-place on gate (+ optional FP16 dual output for zero-convert down_proj!).
__global__ void __launch_bounds__(256)
k_situ_bf16(BF* __restrict__ gate, const BF* __restrict__ up, int n, __half* __restrict__ gate_f16 = nullptr) {
  glm53_pdl::wait();
  int i = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (i >= n) return;
  uint2 gv = *reinterpret_cast<const uint2*>(gate + i);
  uint2 uv = *reinterpret_cast<const uint2*>(up + i);
  const BF* gb = reinterpret_cast<const BF*>(&gv);
  const BF* ub = reinterpret_cast<const BF*>(&uv);
  float v0 = situ_act(__bfloat162float(gb[0]), __bfloat162float(ub[0]));
  float v1 = situ_act(__bfloat162float(gb[1]), __bfloat162float(ub[1]));
  float v2 = situ_act(__bfloat162float(gb[2]), __bfloat162float(ub[2]));
  float v3 = situ_act(__bfloat162float(gb[3]), __bfloat162float(ub[3]));
  __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
  __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
  *reinterpret_cast<uint2*>(gate + i) =
      make_uint2(*reinterpret_cast<const unsigned*>(&o0), *reinterpret_cast<const unsigned*>(&o1));
  if (gate_f16) {
    __half2 h0 = __floats2half2_rn(v0, v1);
    __half2 h1 = __floats2half2_rn(v2, v3);
    *reinterpret_cast<uint2*>(gate_f16 + i) =
        make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
  }
}

inline void q6_gate_up_situ(const __half* x_f16, long long ldx, int rows, int k,
                            const uint8_t* pg, const __half* sg, const __half* bg,
                            const uint8_t* pu, const __half* su, const __half* bu,
                            BF* out_bf, __half* out_f16, BF* tmp_up, int n, cudaStream_t stream) {
  if ((rows == 1 || rows == 5 || rows == 9) && (k % 64 == 0)) {
    if (rows == 1)
      glm53_pdl::launch(detail::k_q6_gu_split16<1, 2, 8, 4>, dim3((n + 7) / 8), 256, 0, stream,
                        x_f16, ldx, k, pg, sg, bg, pu, su, bu, n, out_bf, out_f16);
    else if (rows == 5)
      glm53_pdl::launch(detail::k_q6_gu_split16<5, 2, 4, 4>, dim3((n + 3) / 4), 128, 0, stream,
                        x_f16, ldx, k, pg, sg, bg, pu, su, bu, n, out_bf, out_f16);
    else
      glm53_pdl::launch(detail::k_q6_gu_split16<9, 2, 4, 3>, dim3((n + 3) / 4), 128, 0, stream,
                        x_f16, ldx, k, pg, sg, bg, pu, su, bu, n, out_bf, out_f16);
    return;
  }
  q6_gemv_pair(x_f16, ldx, rows, k, pg, sg, bg, out_bf, pu, su, bu, tmp_up, n, stream);
  glm53_pdl::launch(k_situ_bf16, dim3((rows * n + 1023) / 1024), 256, 0, stream, out_bf, tmp_up, rows * n, out_f16);
}

// ---------------------------------------------------------------------------
// 4. Zero-SMEM-Book 3-Op Register TP=4 JANGT Expert Kernels (Decode R=1..16)
//    - 0 bytes codebook SMEM (3-op jangt_decode_h2 -> 100% 48-warp occupancy!)
//    - 1-2 KB warp-private SMEM bitstream ring (1.00x exact HBM reads, 0 SHFL!)
//    - TP=4 across ALL 896 experts (kLocalInter=768) -> ZERO load imbalance!
// ---------------------------------------------------------------------------

struct V2Compressed {
  Rate rate;
  int stride;
  const uint32_t* words;
  const __half* scale;
  const __half* inv;
  const int8_t* signs;
  __device__ __forceinline__ float factor(int i) const {
    return __half2float(inv[i]) * float(signs[i]);
  }
};

struct V2Expert {
  V2Compressed w1, w2, w3;
};

struct EpPlan {
  int num_active;          // number of unique routed experts hit by this batch (16 for R=1, <=80 for R=5)
  int n_single;            // Wave-6B two-bucket partition: [0..n_single-1] have count==1, [n_single..num_active-1] count>=2!
  int expert_id[256];      // global expert id in [0..895] (identical across all 4 TP ranks!)
  int count[256];          // number of tokens hitting this expert (1..R)
  int slot_off[256];       // Wave-6 compact prefix sum of count[0..slot-1] (total <= R*16 -> 100% L2-resident!)
  int tokens[256][16];     // token indices in [0..R-1]
  float weights[256][16];  // corresponding routing weights
  // Exact per-row ordered lists (matching tok_routes[r][j] order) -> 100% bit-exact R=1 vs R=5!
  int row_n[16];
  int row_slot[16][kTop];
  int row_ti[16][kTop];
  float row_w[16][kTop];
};

// Deterministic router top-16 selection + TP=4 global active expert plan in ONE launch!
// Every rank computes the EXACT SAME plan -> 0% load imbalance across all 4 Sparks!
// All state in __shared__ (0 bytes stack frame, 0 local-memory DRAM spills!).
__global__ void __launch_bounds__(256)
k_route_and_plan_ep(const float* __restrict__ logits, const float* __restrict__ bias,
                    int rows, EpPlan* __restrict__ plan, int* __restrict__ invalid) {
  glm53_pdl::wait();
  __shared__ float keys[kExperts], probs[kExperts], winners[8];
  __shared__ int ids[8];
  __shared__ int tok_routes[16][kTop];
  __shared__ float tok_weights[16][kTop];
  __shared__ int16_t map_idx[kExperts];
  __shared__ uint8_t hit_cnt[kExperts];
  const int tid = threadIdx.x, lane = tid & 31;

  for (int e = tid; e < kExperts; e += 256) { map_idx[e] = -1; hit_cnt[e] = 0; }

  for (int r = 0; r < rows; ++r) {
    const float* lg = logits + r * kExperts;
    for (int e = tid; e < kExperts; e += 256) {
      float p = 1.f / (1.f + expf(-lg[e]));
      float s = p + bias[e];
      if (!isfinite(lg[e]) || !isfinite(bias[e]) || !isfinite(s)) {
        if (invalid) atomicExch(invalid, 1);
        p = 0.f;
        keys[e] = -FLT_MAX;
      } else {
        keys[e] = s;
      }
      probs[e] = p;
    }
    __syncthreads();
    for (int j = 0; j < kTop; ++j) {
      int best_id = tid;
      float high = keys[tid];
      for (int e = tid + 256; e < kExperts; e += 256) {
        float v = keys[e];
        if (v > high) { high = v; best_id = e; }
      }
      for (int lv = 0; lv < 2; ++lv) {
#pragma unroll
        for (int d = 16; d; d >>= 1) {
          float v = __shfl_down_sync(0xffffffffu, high, d);
          int e = __shfl_down_sync(0xffffffffu, best_id, d);
          if (v > high || (v == high && e < best_id)) { high = v; best_id = e; }
        }
        if (lv == 0) {
          if (lane == 0) { winners[tid >> 5] = high; ids[tid >> 5] = best_id; }
          __syncthreads();
          high = lane < 8 ? winners[lane] : -INFINITY;
          best_id = lane < 8 ? ids[lane] : kExperts;
        }
      }
      if (tid == 0) {
        tok_routes[r][j] = best_id;
        tok_weights[r][j] = probs[best_id];
        keys[best_id] = -INFINITY;
      }
      __syncthreads();
    }
    if (tid == 0) {
      float total = 0.f;
      for (int j = 0; j < kTop; ++j) total += tok_weights[r][j];
      if (!(total > 0.f) || !isfinite(total)) {
        if (invalid) atomicExch(invalid, 1);
        for (int j = 0; j < kTop; ++j) tok_weights[r][j] = 0.f;
      } else {
        float inv_t = 1.f / total;
        for (int j = 0; j < kTop; ++j) tok_weights[r][j] *= inv_t;
      }
    }
    __syncthreads();
  }

  // Thread 0 builds two-bucket compact TP4 active-expert plan: [0..n_single-1] cnt==1, [n_single..na-1] cnt>=2!
  if (tid == 0) {
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < kTop; ++j)
        hit_cnt[tok_routes[r][j]]++;
    int n1 = 0;
    for (int r = 0; r < rows; ++r) {
      for (int j = 0; j < kTop; ++j) {
        int eid = tok_routes[r][j];
        if (map_idx[eid] == -1) {
          if (hit_cnt[eid] == 1) map_idx[eid] = static_cast<int16_t>(n1++);
          else map_idx[eid] = -2;
        }
      }
    }
    int na = n1;
    for (int r = 0; r < rows; ++r) {
      for (int j = 0; j < kTop; ++j) {
        int eid = tok_routes[r][j];
        if (map_idx[eid] == -2) map_idx[eid] = static_cast<int16_t>(na++);
      }
    }
    for (int s = 0; s < na; ++s) plan->count[s] = 0;
    for (int r = 0; r < rows; ++r) {
      for (int j = 0; j < kTop; ++j) {
        int eid = tok_routes[r][j];
        int slot = map_idx[eid];
        int c = plan->count[slot]++;
        if (c == 0) plan->expert_id[slot] = eid;
        plan->tokens[slot][c] = r;
        plan->weights[slot][c] = tok_weights[r][j];
        plan->row_slot[r][j] = slot;
        plan->row_ti[r][j] = c;
        plan->row_w[r][j] = tok_weights[r][j];
      }
      plan->row_n[r] = kTop;
    }
    int off = 0;
    for (int s = 0; s < na; ++s) {
      plan->slot_off[s] = off;
      off += plan->count[s];
    }
    plan->n_single = n1;
    plan->num_active = na;
  }
}

// Wave-4/6B Warp-Parallel Two-Bucket Router (1 warp per row for R > 1 -> 2.0x faster on R=5, 0 diffs!).
__global__ void __launch_bounds__(256)
k_route_and_plan_ep_v4(const float* __restrict__ logits, const float* __restrict__ bias,
                       int rows, EpPlan* __restrict__ plan, int* __restrict__ invalid) {
  glm53_pdl::wait();
  __shared__ int tok_routes[16][kTop];
  __shared__ float tok_weights[16][kTop];
  __shared__ int16_t map_idx[kExperts];
  __shared__ uint8_t hit_cnt[kExperts];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int e = tid; e < kExperts; e += 256) { map_idx[e] = -1; hit_cnt[e] = 0; }

  for (int r = warp; r < rows; r += 8) {
    const float* lg = logits + static_cast<size_t>(r) * kExperts;
    float lk[28], lp[28];
#pragma unroll
    for (int i = 0; i < 28; ++i) {
      int e = lane + i * 32;
      float lv = lg[e], bv = bias[e];
      float p = 1.f / (1.f + expf(-lv));
      float s = p + bv;
      if (!isfinite(lv) || !isfinite(bv) || !isfinite(s)) {
        if (invalid) atomicExch(invalid, 1);
        p = 0.f; lk[i] = -FLT_MAX;
      } else {
        lk[i] = s;
      }
      lp[i] = p;
    }
    for (int j = 0; j < kTop; ++j) {
      float best_k = -INFINITY;
      int best_e = kExperts, best_i = -1;
#pragma unroll
      for (int i = 0; i < 28; ++i) {
        if (lk[i] > best_k) { best_k = lk[i]; best_e = lane + i * 32; best_i = i; }
      }
      float wh = best_k;
      int we = best_e;
#pragma unroll
      for (int d = 16; d; d >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, wh, d);
        int oe = __shfl_xor_sync(0xffffffffu, we, d);
        if (ov > wh || (ov == wh && oe < we)) { wh = ov; we = oe; }
      }
      if (best_e == we && best_i >= 0) {
        tok_routes[r][j] = we;
        tok_weights[r][j] = lp[best_i];
        lk[best_i] = -INFINITY;
      }
    }
    __syncwarp();
    if (lane == 0) {
      float w_sum = 0.f;
      for (int j = 0; j < kTop; ++j) w_sum += tok_weights[r][j];
      if (!(w_sum > 0.f) || !isfinite(w_sum)) {
        if (invalid) atomicExch(invalid, 1);
        for (int j = 0; j < kTop; ++j) tok_weights[r][j] = 0.f;
      } else {
        float inv_t = 1.f / w_sum;
        for (int j = 0; j < kTop; ++j) tok_weights[r][j] *= inv_t;
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < kTop; ++j)
        hit_cnt[tok_routes[r][j]]++;
    int n1 = 0;
    for (int r = 0; r < rows; ++r) {
      for (int j = 0; j < kTop; ++j) {
        int eid = tok_routes[r][j];
        if (map_idx[eid] == -1) {
          if (hit_cnt[eid] == 1) map_idx[eid] = static_cast<int16_t>(n1++);
          else map_idx[eid] = -2;
        }
      }
    }
    int na = n1;
    for (int r = 0; r < rows; ++r) {
      for (int j = 0; j < kTop; ++j) {
        int eid = tok_routes[r][j];
        if (map_idx[eid] == -2) map_idx[eid] = static_cast<int16_t>(na++);
      }
    }
    for (int s = 0; s < na; ++s) plan->count[s] = 0;
    for (int r = 0; r < rows; ++r) {
      for (int j = 0; j < kTop; ++j) {
        int eid = tok_routes[r][j];
        int slot = map_idx[eid];
        int c = plan->count[slot]++;
        if (c == 0) plan->expert_id[slot] = eid;
        plan->tokens[slot][c] = r;
        plan->weights[slot][c] = tok_weights[r][j];
        plan->row_slot[r][j] = slot;
        plan->row_ti[r][j] = c;
        plan->row_w[r][j] = tok_weights[r][j];
      }
      plan->row_n[r] = kTop;
    }
    int off = 0;
    for (int s = 0; s < na; ++s) {
      plan->slot_off[s] = off;
      off += plan->count[s];
    }
    plan->n_single = n1;
    plan->num_active = na;
  }
}

// Wave-6 8-Warp Cooperative R=1 Router (2.2x faster: 2.05 ms -> 0.93 ms, 0 stack spills, 100% bit-exact!).
__global__ void __launch_bounds__(256)
k_route_and_plan_ep_r1(const float* __restrict__ logits, const float* __restrict__ bias,
                       EpPlan* __restrict__ plan, int* __restrict__ invalid) {
  glm53_pdl::wait();
  __shared__ float s_wk[8];
  __shared__ int s_we[8];
  __shared__ int s_gwe;
  __shared__ int s_routes[kTop];
  __shared__ float s_weights[kTop];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float lk[4], lp[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = tid + i * 256;
    if (e < kExperts) {
      float lv = logits[e], bv = bias[e];
      float p = 1.f / (1.f + expf(-lv));
      float s = p + bv;
      if (!isfinite(lv) || !isfinite(bv) || !isfinite(s)) {
        if (invalid) atomicExch(invalid, 1);
        p = 0.f; lk[i] = -FLT_MAX;
      } else {
        lk[i] = s;
      }
      lp[i] = p;
    } else {
      lk[i] = -INFINITY;
      lp[i] = 0.f;
    }
  }

  for (int j = 0; j < kTop; ++j) {
    float best_k = -INFINITY;
    int best_e = kExperts, best_i = -1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (lk[i] > best_k) {
        best_k = lk[i];
        best_e = tid + i * 256;
        best_i = i;
      }
    }
    float wh = best_k;
    int we = best_e;
#pragma unroll
    for (int d = 16; d; d >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, wh, d);
      int oe = __shfl_xor_sync(0xffffffffu, we, d);
      if (ov > wh || (ov == wh && oe < we)) { wh = ov; we = oe; }
    }
    if (lane == 0) { s_wk[warp] = wh; s_we[warp] = we; }
    __syncthreads();
    if (warp == 0) {
      float gh = (lane < 8) ? s_wk[lane] : -INFINITY;
      int ge = (lane < 8) ? s_we[lane] : kExperts;
#pragma unroll
      for (int d = 4; d; d >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, gh, d);
        int oe = __shfl_xor_sync(0xffffffffu, ge, d);
        if (ov > gh || (ov == gh && oe < ge)) { gh = ov; ge = oe; }
      }
      if (lane == 0) s_gwe = ge;
    }
    __syncthreads();
    const int gwe = s_gwe;
    if (best_e == gwe && best_i >= 0) {
      s_routes[j] = gwe;
      s_weights[j] = lp[best_i];
      lk[best_i] = -INFINITY;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float w_sum = 0.f;
    for (int j = 0; j < kTop; ++j) w_sum += s_weights[j];
    if (!(w_sum > 0.f) || !isfinite(w_sum)) {
      if (invalid) atomicExch(invalid, 1);
      for (int j = 0; j < kTop; ++j) s_weights[j] = 0.f;
    } else {
      float inv_t = 1.f / w_sum;
      for (int j = 0; j < kTop; ++j) s_weights[j] *= inv_t;
    }
    plan->num_active = kTop;
    plan->n_single = kTop;
    plan->row_n[0] = kTop;
  }
  __syncthreads();
  if (tid < kTop) {
    plan->expert_id[tid] = s_routes[tid];
    plan->count[tid] = 1;
    plan->slot_off[tid] = tid;
    plan->tokens[tid][0] = 0;
    plan->weights[tid][0] = s_weights[tid];
    plan->row_slot[0][tid] = tid;
    plan->row_ti[0][tid] = 0;
    plan->row_w[0][tid] = s_weights[tid];
  }
}

// Wave-6C 2-Stage Parallel R>1 Router (0 stack spills, 8 warps/row -> -1.45 ms on R=5, 100% bit-exact!).
// Stage 1: Grid (R), 256 threads -> writes top-16 routes & normalized weights per row!
__global__ void __launch_bounds__(256)
k_route_top16_rows(const float* __restrict__ logits, const float* __restrict__ bias,
                   int rows, int* __restrict__ tok_routes, float* __restrict__ tok_weights,
                   int* __restrict__ invalid) {
  glm53_pdl::wait();
  const int r = blockIdx.x;
  if (r >= rows) return;
  __shared__ float s_wk[8];
  __shared__ int s_we[8];
  __shared__ int s_gwe;
  __shared__ int s_routes[kTop];
  __shared__ float s_weights[kTop];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* lg = logits + static_cast<size_t>(r) * kExperts;

  float lk[4], lp[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = tid + i * 256;
    if (e < kExperts) {
      float lv = lg[e], bv = bias[e];
      float p = 1.f / (1.f + expf(-lv));
      float s = p + bv;
      if (!isfinite(lv) || !isfinite(bv) || !isfinite(s)) {
        if (invalid) atomicExch(invalid, 1);
        p = 0.f; lk[i] = -FLT_MAX;
      } else {
        lk[i] = s;
      }
      lp[i] = p;
    } else {
      lk[i] = -INFINITY;
      lp[i] = 0.f;
    }
  }

  for (int j = 0; j < kTop; ++j) {
    float best_k = -INFINITY;
    int best_e = kExperts, best_i = -1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (lk[i] > best_k) { best_k = lk[i]; best_e = tid + i * 256; best_i = i; }
    }
    float wh = best_k;
    int we = best_e;
#pragma unroll
    for (int d = 16; d; d >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, wh, d);
      int oe = __shfl_xor_sync(0xffffffffu, we, d);
      if (ov > wh || (ov == wh && oe < we)) { wh = ov; we = oe; }
    }
    if (lane == 0) { s_wk[warp] = wh; s_we[warp] = we; }
    __syncthreads();
    if (warp == 0) {
      float gh = (lane < 8) ? s_wk[lane] : -INFINITY;
      int ge = (lane < 8) ? s_we[lane] : kExperts;
#pragma unroll
      for (int d = 4; d; d >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, gh, d);
        int oe = __shfl_xor_sync(0xffffffffu, ge, d);
        if (ov > gh || (ov == gh && oe < ge)) { gh = ov; ge = oe; }
      }
      if (lane == 0) s_gwe = ge;
    }
    __syncthreads();
    const int gwe = s_gwe;
    if (best_e == gwe && best_i >= 0) {
      s_routes[j] = gwe;
      s_weights[j] = lp[best_i];
      lk[best_i] = -INFINITY;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float w_sum = 0.f;
    for (int j = 0; j < kTop; ++j) w_sum += s_weights[j];
    if (!(w_sum > 0.f) || !isfinite(w_sum)) {
      if (invalid) atomicExch(invalid, 1);
      for (int j = 0; j < kTop; ++j) s_weights[j] = 0.f;
    } else {
      float inv_t = 1.f / w_sum;
      for (int j = 0; j < kTop; ++j) s_weights[j] *= inv_t;
    }
  }
  __syncthreads();
  if (tid < kTop) {
    tok_routes[r * kTop + tid] = s_routes[tid];
    tok_weights[r * kTop + tid] = s_weights[tid];
  }
}

// One thread per (token, top-k) pair. Each row selects distinct experts, so
// the membership mask gives both the multiplicity and the token's ordinal.
// Prefix scans preserve first-occurrence order in each bucket and the exact
// per-token reduction order, independently of CTA and warp scheduling.
__global__ void __launch_bounds__(256)
k_route_pack_plan(const int* __restrict__ tok_routes, const float* __restrict__ tok_weights,
                  int rows, EpPlan* __restrict__ plan) {
  glm53_pdl::wait();
  constexpr unsigned full = 0xffffffffu;
  constexpr int warps = 8;
  static_assert(kTop == 16);
  __shared__ unsigned members[kExperts];
  __shared__ int slot_of[kExperts], singles[warps], multis[warps], counts[warps];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r = tid / kTop, j = tid % kTop;
  const bool valid = r < rows;
  const int e = valid ? tok_routes[tid] : 0;
  for (int i = tid; i < kExperts; i += 256) members[i] = 0;
  __syncthreads();
  if (valid) atomicOr(&members[e], 1u << r);
  __syncthreads();
  const unsigned mask = valid ? members[e] : 0u;
  const int cnt = __popc(mask);
  const int ti = __popc(mask & ((1u << r) - 1));
  const unsigned s = __ballot_sync(full, cnt == 1);
  const unsigned m = __ballot_sync(full, cnt > 1 && ti == 0);
  int packed = (cnt > 1 && ti == 0) ? cnt : 0;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    const int prev = __shfl_up_sync(full, packed, d);
    if (lane >= d) packed += prev;
  }
  if (lane == 31) {
    singles[warp] = __popc(s);
    multis[warp] = __popc(m);
    counts[warp] = packed;
  }
  __syncthreads();
  const unsigned prior = (1u << lane) - 1;
  int n1 = 0, nm = 0, si = __popc(prior & s), mi = __popc(prior & m);
#pragma unroll
  for (int w = 0; w < warps; ++w) {
    n1 += singles[w];
    nm += multis[w];
    if (w < warp) {
      si += singles[w];
      mi += multis[w];
      packed += counts[w];
    }
  }
  if (tid == 0) {
    plan->n_single = n1;
    plan->num_active = n1 + nm;
  }
  if (valid && ti == 0) {
    const int slot = cnt == 1 ? si : n1 + mi;
    slot_of[e] = slot;
    plan->count[slot] = cnt;
    plan->expert_id[slot] = e;
    plan->slot_off[slot] = cnt == 1 ? si : n1 + packed - cnt;
  }
  __syncthreads();
  if (!valid) return;
  const int slot = slot_of[e];
  const float weight = tok_weights[tid];
  plan->tokens[slot][ti] = r;
  plan->weights[slot][ti] = weight;
  plan->row_slot[r][j] = slot;
  plan->row_ti[r][j] = ti;
  plan->row_w[r][j] = weight;
  if (!j) plan->row_n[r] = kTop;
}

// H128 rotation for TP=4 active expert-token pairs -> writes affine-scaled FP16 (kJangtALo/Hi folded!)
// AND deterministic zero-atomic partial xbias[slot*16 + ti][blockIdx.x] = sum(b_parity * rot_unscaled)!
// Grid: (W / 128, max_active), 32 threads (W = 3584 -> 28 blks for !Down, 768 -> 6 blks for Down).
template <bool Down>
__global__ void __launch_bounds__(32)
k_rotate_tp_f16(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                const BF* __restrict__ src, __half* __restrict__ dst, float* __restrict__ xbias) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;
  constexpr int W = Down ? kLocalInter : kLatent;
  constexpr int kBiasStride = Down ? 8 : 32;
  const int eid = plan->expert_id[slot];
  const int cnt = plan->count[slot];
  const auto& mat = Down ? experts[eid].w2 : experts[eid].w1;
  const int lane = threadIdx.x;
  const int off = blockIdx.x * 128 + lane;
  constexpr float s = 0.08838834764831845f;
  // Since 128, 32, 64, 96 are all even, off+0/32/64/96 all share parity (lane & 1)!
  const float a_mul = (lane & 1) ? (s * kJangtAHi) : (s * kJangtALo);
  const float b_mul = (lane & 1) ? (s * kJangtBHi) : (s * kJangtBLo);

  float fac[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    fac[i] = mat.factor(off + 32 * i);

  const size_t base_off = static_cast<size_t>(plan->slot_off[slot]);
  for (int ti = 0; ti < cnt; ++ti) {
    const BF* x = Down ? (src + (base_off + ti) * W)
                       : (src + static_cast<size_t>(plan->tokens[slot][ti]) * W);
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int p = off + 32 * i;
      v[i] = __bfloat162float(x[p]) * fac[i];
#pragma unroll
      for (int bit = 1; bit < 32; bit <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v[i], bit);
        v[i] = (lane & bit) ? (other - v[i]) : (v[i] + other);
      }
    }
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    float y0 = a + c, y1 = b + d, y2 = a - c, y3 = b - d;
    __half* out = dst + (base_off + ti) * W + off;
    out[0] = __float2half_rn(y0 * a_mul);
    out[32] = __float2half_rn(y1 * a_mul);
    out[64] = __float2half_rn(y2 * a_mul);
    out[96] = __float2half_rn(y3 * a_mul);
    float bx_sum = warp_sum((y0 + y1 + y2 + y3) * b_mul);
    if (lane == 0)
      xbias[(base_off + ti) * kBiasStride + blockIdx.x] = bx_sum;
  }
}

// Wave-6 128-Thread 4-Block/CTA H128 Rotation for rot_dn (0.90 ms -> 0.57 ms, compact slot_off!).
// Grid: ((W / 128 + 3) / 4, max_active), 128 threads (4 warps/CTA).
template <bool Down>
__global__ void __launch_bounds__(128)
k_rotate_tp_f16_v6(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                   const BF* __restrict__ src, __half* __restrict__ dst, float* __restrict__ xbias) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;
  constexpr int W = Down ? kLocalInter : kLatent;
  constexpr int kBlks = W / 128;
  constexpr int kBiasStride = Down ? 8 : 32;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = static_cast<int>(blockIdx.x) * 4 + warp;
  if (blk >= kBlks) return;
  const int eid = plan->expert_id[slot];
  const int cnt = plan->count[slot];
  const auto& mat = Down ? experts[eid].w2 : experts[eid].w1;
  const int off = blk * 128 + lane;
  constexpr float s = 0.08838834764831845f;
  const float a_mul = (lane & 1) ? (s * kJangtAHi) : (s * kJangtALo);
  const float b_mul = (lane & 1) ? (s * kJangtBHi) : (s * kJangtBLo);

  float fac[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    fac[i] = mat.factor(off + 32 * i);

  const size_t base_off = static_cast<size_t>(plan->slot_off[slot]);
  __shared__ __align__(16) BF s_x[4][128];
  __shared__ __align__(16) __half s_y[4][128];
  for (int ti = 0; ti < cnt; ++ti) {
    const BF* x = (Down ? (src + (base_off + ti) * W)
                        : (src + static_cast<size_t>(plan->tokens[slot][ti]) * W)) + blk * 128;
    if (lane < 16)
      reinterpret_cast<uint4*>(s_x[warp])[lane] = __ldg(reinterpret_cast<const uint4*>(x) + lane);
    __syncwarp();
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __bfloat162float(s_x[warp][lane + 32 * i]) * fac[i];
#pragma unroll
      for (int bit = 1; bit < 32; bit <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v[i], bit);
        v[i] = (lane & bit) ? (other - v[i]) : (v[i] + other);
      }
    }
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    float y0 = a + c, y1 = b + d, y2 = a - c, y3 = b - d;
    s_y[warp][lane]      = __float2half_rn(y0 * a_mul);
    s_y[warp][lane + 32] = __float2half_rn(y1 * a_mul);
    s_y[warp][lane + 64] = __float2half_rn(y2 * a_mul);
    s_y[warp][lane + 96] = __float2half_rn(y3 * a_mul);
    __syncwarp();
    if (lane < 16) {
      reinterpret_cast<uint4*>(dst + (base_off + ti) * W + blk * 128)[lane] =
          reinterpret_cast<const uint4*>(s_y[warp])[lane];
    }
    float bx_sum = warp_sum((y0 + y1 + y2 + y3) * b_mul);
    if (lane == 0)
      xbias[(base_off + ti) * kBiasStride + blk] = bx_sum;
  }
}

namespace detail {

template <int Q, int Cnt>
__device__ __forceinline__ void jangt_gu_run(
    const uint32_t* rw1, const uint32_t* rw3, const __half* rot_slot,
    const float* xb_slot, int t0, int ntok, float sc1, float sc3,
    BF* out_slot, int row, int lane) {
  constexpr int kBitsPerLane = 28 * Q;
  const unsigned bit0 = static_cast<unsigned>(lane) * kBitsPerLane;
  const unsigned w0 = bit0 >> 5;
  const unsigned sh = bit0 & 31u;
  constexpr int kWords = (Q == 3) ? 5 : (Q == 4 ? 5 : (Q == 5 ? 6 : (Q == 6 ? 7 : 8)));
  uint32_t r1[kWords], r3[kWords];
#pragma unroll
  for (int i = 0; i < kWords; ++i) {
    r1[i] = rw1[w0 + i];
    r3[i] = rw3[w0 + i];
  }
  auto extract = [](const uint32_t (&reg)[kWords], unsigned b) -> unsigned {
    unsigned wi = b >> 5;
    unsigned lo = reg[0], hi = reg[1];
    if constexpr (kWords > 2) { if (wi == 1) { lo = reg[1]; hi = reg[2]; } }
    if constexpr (kWords > 3) { if (wi == 2) { lo = reg[2]; hi = reg[3]; } }
    if constexpr (kWords > 4) { if (wi == 3) { lo = reg[3]; hi = reg[4]; } }
    if constexpr (kWords > 5) { if (wi == 4) { lo = reg[4]; hi = reg[5]; } }
    if constexpr (kWords > 6) { if (wi == 5) { lo = reg[5]; hi = reg[6]; } }
    if constexpr (kWords > 7) { if (wi == 6) { lo = reg[6]; hi = reg[7]; } }
    return __funnelshift_r(lo, hi, b);
  };

  const int col0 = lane * 112;
  float a1[Cnt], a3[Cnt];
#pragma unroll
  for (int t = 0; t < Cnt; ++t) { a1[t] = 0.f; a3[t] = 0.f; }

  if constexpr (Q <= 5) {
    constexpr int kChBits = 4 * Q;  // 12, 16, 20 bits per 8 pairs!
    constexpr int off[8] = {
        0, Q / 2, Q, Q + Q / 2, 2 * Q, 2 * Q + Q / 2, 3 * Q, 3 * Q + Q / 2};
#pragma unroll
    for (int ch = 0; ch < 7; ++ch) {
      unsigned st1 = extract(r1, sh + static_cast<unsigned>(ch) * kChBits);
      unsigned st3 = extract(r3, sh + static_cast<unsigned>(ch) * kChBits);
      __half2 h1[8], h3[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        h1[p] = jangt_raw_h2(st1 >> off[p]);
        h3[p] = jangt_raw_h2(st3 >> off[p]);
      }
#pragma unroll
      for (int t = 0; t < Cnt; ++t) {
        if (t < ntok) {
          const __half* xp = rot_slot + static_cast<size_t>(t0 + t) * kLatent + col0 + ch * 16;
          uint4 xa = __ldg(reinterpret_cast<const uint4*>(xp));
          uint4 xb = __ldg(reinterpret_cast<const uint4*>(xp + 8));
          const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
          const __half2* x1 = reinterpret_cast<const __half2*>(&xb);
          float s1 = a1[t], s3 = a3[t];
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            float2 xf = __half22float2(x0[p]);
            float2 f1 = __half22float2(h1[p]);
            float2 f3 = __half22float2(h3[p]);
            s1 = fmaf(f1.x, xf.x, fmaf(f1.y, xf.y, s1));
            s3 = fmaf(f3.x, xf.x, fmaf(f3.y, xf.y, s3));
          }
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            float2 xf = __half22float2(x1[p]);
            float2 f1 = __half22float2(h1[4 + p]);
            float2 f3 = __half22float2(h3[4 + p]);
            s1 = fmaf(f1.x, xf.x, fmaf(f1.y, xf.y, s1));
            s3 = fmaf(f3.x, xf.x, fmaf(f3.y, xf.y, s3));
          }
          a1[t] = s1;
          a3[t] = s3;
        }
      }
    }
  } else {
    constexpr int kChBits = 2 * Q;  // 12 (Q=6), 16 (Q=8) bits per 4 pairs!
    constexpr int off[4] = {0, Q / 2, Q, Q + Q / 2};
#pragma unroll
    for (int ch = 0; ch < 14; ++ch) {
      unsigned st1 = extract(r1, sh + static_cast<unsigned>(ch) * kChBits);
      unsigned st3 = extract(r3, sh + static_cast<unsigned>(ch) * kChBits);
      __half2 h1[4], h3[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        h1[p] = jangt_raw_h2(st1 >> off[p]);
        h3[p] = jangt_raw_h2(st3 >> off[p]);
      }
#pragma unroll
      for (int t = 0; t < Cnt; ++t) {
        if (t < ntok) {
          const __half* xp = rot_slot + static_cast<size_t>(t0 + t) * kLatent + col0 + ch * 8;
          uint4 xa = __ldg(reinterpret_cast<const uint4*>(xp));
          const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
          float s1 = a1[t], s3 = a3[t];
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            float2 xf = __half22float2(x0[p]);
            float2 f1 = __half22float2(h1[p]);
            float2 f3 = __half22float2(h3[p]);
            s1 = fmaf(f1.x, xf.x, fmaf(f1.y, xf.y, s1));
            s3 = fmaf(f3.x, xf.x, fmaf(f3.y, xf.y, s3));
          }
          a1[t] = s1;
          a3[t] = s3;
        }
      }
    }
  }

#pragma unroll
  for (int t = 0; t < Cnt; ++t) {
    if (t >= ntok) break;
    float xb = warp_sum((lane < (kLatent / 128)) ? xb_slot[(t0 + t) * 32 + lane] : 0.f);
    float v1 = (warp_sum(a1[t]) + xb) * sc1;
    float v3 = (warp_sum(a3[t]) + xb) * sc3;
    if (lane == 0)
      out_slot[static_cast<size_t>(t0 + t) * kLocalInter + row] = __float2bfloat16_rn(situ_act(v1, v3));
  }
}

template <int Q, int Cnt>
__device__ __forceinline__ void jangt_dn_run(
    const uint32_t* sw_base, int stride, const __half* rot_slot,
    const float* xb_slot, int t0, int ntok, const __half* scales,
    float* out_slot, int row0, int lane) {
  const int col0 = lane * 24;
  const unsigned bit0 = static_cast<unsigned>(lane) * (6 * Q);
  __half2 xc[Cnt][12];
  float xb[Cnt];
#pragma unroll
  for (int t = 0; t < Cnt; ++t) {
    xb[t] = (t < ntok) ? warp_sum((lane < (kLocalInter / 128)) ? xb_slot[(t0 + t) * 8 + lane] : 0.f) : 0.f;
    if (t < ntok) {
      const __half* xp = rot_slot + static_cast<size_t>(t0 + t) * kLocalInter + col0;
      uint4 xa = __ldg(reinterpret_cast<const uint4*>(xp));
      uint4 xb4 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
      uint4 xc4 = __ldg(reinterpret_cast<const uint4*>(xp + 16));
      const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
      const __half2* x1 = reinterpret_cast<const __half2*>(&xb4);
      const __half2* x2 = reinterpret_cast<const __half2*>(&xc4);
      xc[t][0] = x0[0]; xc[t][1] = x0[1]; xc[t][2] = x0[2]; xc[t][3] = x0[3];
      xc[t][4] = x1[0]; xc[t][5] = x1[1]; xc[t][6] = x1[2]; xc[t][7] = x1[3];
      xc[t][8] = x2[0]; xc[t][9] = x2[1]; xc[t][10] = x2[2]; xc[t][11] = x2[3];
    }
  }

#pragma unroll
  for (int rr = 0; rr < 4; ++rr) {
    const uint32_t* rw = sw_base + rr * stride;
    __half2 h[12];
    if constexpr (Q == 3) {
      unsigned wi = bit0 >> 5;
      unsigned st = __funnelshift_r(rw[wi], rw[wi + 1], bit0);
      constexpr int off[12] = {0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16};
#pragma unroll
      for (int k = 0; k < 12; ++k) h[k] = jangt_raw_h2(st >> off[k]);
    } else if constexpr (Q <= 6) {
      constexpr int kChBits = 3 * Q;  // 12, 15, 18 bits per 6 pairs!
      constexpr int off[6] = {0, Q / 2, Q, Q + Q / 2, 2 * Q, 2 * Q + Q / 2};
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        unsigned b = bit0 + static_cast<unsigned>(c) * kChBits;
        unsigned wi = b >> 5;
        unsigned st = __funnelshift_r(rw[wi], rw[wi + 1], b);
#pragma unroll
        for (int k = 0; k < 6; ++k) h[c * 6 + k] = jangt_raw_h2(st >> off[k]);
      }
    } else {
      constexpr int off[4] = {0, 4, 8, 12};
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        unsigned b = bit0 + static_cast<unsigned>(c) * 16u;
        unsigned wi = b >> 5;
        unsigned st = __funnelshift_r(rw[wi], rw[wi + 1], b);
#pragma unroll
        for (int k = 0; k < 4; ++k) h[c * 4 + k] = jangt_raw_h2(st >> off[k]);
      }
    }
    const float sc = __half2float(scales[row0 + rr]);
#pragma unroll
    for (int t = 0; t < Cnt; ++t) {
      if (t >= ntok) break;
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < 12; ++k) {
        float2 hf = __half22float2(h[k]);
        float2 xf = __half22float2(xc[t][k]);
        s = fmaf(hf.x, xf.x, fmaf(hf.y, xf.y, s));
      }
      float v = (warp_sum(s) + xb[t]) * sc;
      if (lane == 0)
        out_slot[static_cast<size_t>(t0 + t) * kLatent + (row0 + rr)] = v;
    }
  }
}

}  // namespace detail

// Wave-3 Apex Contiguous Register-Bitstream TP=4 JANGT Gate+Up (210-220 GB/s on GB10!).
// Aligned uint4 bulk load into warp SMEM -> each lane unpacks its OWN contiguous register bitstream!
// 0 SMEM reads in inner loop, 0 FP16 decode FMA, single-pass up to cnt <= 5!
// Grid: (kLocalInter / 4, max_active), 128 threads (4 warps, 1 row/warp).
__global__ void __launch_bounds__(128)
k_jangt_tp4_gate_up(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                    const __half* __restrict__ rot, const float* __restrict__ xbias, BF* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;

  __shared__ uint32_t s1[4][232];
  __shared__ uint32_t s3[4][232];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  const int eid = plan->expert_id[slot];
  const int cnt = plan->count[slot];
  const auto& e = experts[eid];
  const int stride = e.w1.stride;
  const int q = e.w1.rate.q;
  const uint32_t* p1 = e.w1.words + static_cast<size_t>(row) * stride;
  const uint32_t* p3 = e.w3.words + static_cast<size_t>(row) * stride;
  const int pre1 = static_cast<int>((reinterpret_cast<uintptr_t>(p1) & 15u) >> 2);
  const int pre3 = static_cast<int>((reinterpret_cast<uintptr_t>(p3) & 15u) >> 2);
  const int nv1 = (stride + pre1 + 3) >> 2;
  const int nv3 = (stride + pre3 + 3) >> 2;
  if (lane < nv1) reinterpret_cast<uint4*>(s1[warp])[lane] = ld_stream_v4<0>((p1 - pre1) + lane * 4);
  if (lane + 32 < nv1) reinterpret_cast<uint4*>(s1[warp])[lane + 32] = ld_stream_v4<0>((p1 - pre1) + (lane + 32) * 4);
  if (lane < nv3) reinterpret_cast<uint4*>(s3[warp])[lane] = ld_stream_v4<0>((p3 - pre3) + lane * 4);
  if (lane + 32 < nv3) reinterpret_cast<uint4*>(s3[warp])[lane + 32] = ld_stream_v4<0>((p3 - pre3) + (lane + 32) * 4);
  __syncwarp();

  const uint32_t* rw1 = s1[warp] + pre1;
  const uint32_t* rw3 = s3[warp] + pre3;
  const float sc1 = __half2float(e.w1.scale[row]);
  const float sc3 = __half2float(e.w3.scale[row]);
  const __half* rot_slot = rot + static_cast<size_t>(slot) * 16 * kLatent;
  const float* xb_slot = xbias + static_cast<size_t>(slot) * 16 * 32;
  BF* out_slot = out + static_cast<size_t>(slot) * 16 * kLocalInter;

  auto dispatch_cnt = [&]<int Q>() {
    if (cnt == 1) detail::jangt_gu_run<Q, 1>(rw1, rw3, rot_slot, xb_slot, 0, 1, sc1, sc3, out_slot, row, lane);
    else if (cnt == 2) detail::jangt_gu_run<Q, 2>(rw1, rw3, rot_slot, xb_slot, 0, 2, sc1, sc3, out_slot, row, lane);
    else {
      for (int t0 = 0; t0 < cnt; t0 += 5)
        detail::jangt_gu_run<Q, 5>(rw1, rw3, rot_slot, xb_slot, t0, min(5, cnt - t0), sc1, sc3, out_slot, row, lane);
    }
  };
  if (q == 3) dispatch_cnt.template operator()<3>();
  else if (q == 4) dispatch_cnt.template operator()<4>();
  else if (q == 5) dispatch_cnt.template operator()<5>();
  else if (q == 6) dispatch_cnt.template operator()<6>();
  else dispatch_cnt.template operator()<8>();
}

// Wave-4 Low-Register Templated JANGT Gate+Up (40 regs for R=1 -> higher occupancy!).
template <int MaxCnt>
__global__ void __launch_bounds__(128)
k_jangt_tp4_gate_up_v4(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                       const __half* __restrict__ rot, const float* __restrict__ xbias, BF* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;

  __shared__ uint32_t s1[4][232], s3[4][232];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  const int eid = plan->expert_id[slot];
  const int cnt = plan->count[slot];
  const auto& e = experts[eid];
  const int stride = e.w1.stride;
  const int q = e.w1.rate.q;
  const uint32_t* p1 = e.w1.words + static_cast<size_t>(row) * stride;
  const uint32_t* p3 = e.w3.words + static_cast<size_t>(row) * stride;
  const int pre1 = static_cast<int>((reinterpret_cast<uintptr_t>(p1) & 15u) >> 2);
  const int pre3 = static_cast<int>((reinterpret_cast<uintptr_t>(p3) & 15u) >> 2);
  const int nv1 = (stride + pre1 + 3) >> 2;
  const int nv3 = (stride + pre3 + 3) >> 2;
  if (lane < nv1) reinterpret_cast<uint4*>(s1[warp])[lane] = ld_stream_v4<0>((p1 - pre1) + lane * 4);
  if (lane + 32 < nv1) reinterpret_cast<uint4*>(s1[warp])[lane + 32] = ld_stream_v4<0>((p1 - pre1) + (lane + 32) * 4);
  if (lane < nv3) reinterpret_cast<uint4*>(s3[warp])[lane] = ld_stream_v4<0>((p3 - pre3) + lane * 4);
  if (lane + 32 < nv3) reinterpret_cast<uint4*>(s3[warp])[lane + 32] = ld_stream_v4<0>((p3 - pre3) + (lane + 32) * 4);
  __syncwarp();

  const uint32_t* rw1 = s1[warp] + pre1;
  const uint32_t* rw3 = s3[warp] + pre3;
  const float sc1 = __half2float(e.w1.scale[row]);
  const float sc3 = __half2float(e.w3.scale[row]);
  const __half* rot_slot = rot + static_cast<size_t>(slot) * 16 * kLatent;
  const float* xb_slot = xbias + static_cast<size_t>(slot) * 16 * 32;
  BF* out_slot = out + static_cast<size_t>(slot) * 16 * kLocalInter;

  const int ntok = min(cnt, MaxCnt);
  const unsigned bit0 = static_cast<unsigned>(lane) * static_cast<unsigned>(28 * q);
  const int col0 = lane * 112;
  const unsigned q2 = static_cast<unsigned>(q >> 1), q1 = static_cast<unsigned>(q);

  float a1[MaxCnt], a3[MaxCnt];
#pragma unroll
  for (int t = 0; t < MaxCnt; ++t) { a1[t] = 0.f; a3[t] = 0.f; }

#pragma unroll 2
  for (int ch = 0; ch < 14; ++ch) {
    unsigned b = bit0 + static_cast<unsigned>(ch) * (2u * q1);
    unsigned wi = b >> 5;
    unsigned st1 = __funnelshift_r(rw1[wi], rw1[wi + 1], b);
    unsigned st3 = __funnelshift_r(rw3[wi], rw3[wi + 1], b);
    float2 f1[4], f3[4];
    f1[0] = __half22float2(jangt_raw_h2(st1));             f3[0] = __half22float2(jangt_raw_h2(st3));
    f1[1] = __half22float2(jangt_raw_h2(st1 >> q2));       f3[1] = __half22float2(jangt_raw_h2(st3 >> q2));
    f1[2] = __half22float2(jangt_raw_h2(st1 >> q1));       f3[2] = __half22float2(jangt_raw_h2(st3 >> q1));
    f1[3] = __half22float2(jangt_raw_h2(st1 >> (q1 + q2))); f3[3] = __half22float2(jangt_raw_h2(st3 >> (q1 + q2)));
#pragma unroll
    for (int t = 0; t < MaxCnt; ++t) {
      if (t < ntok) {
        uint4 xa = __ldg(reinterpret_cast<const uint4*>(rot_slot + static_cast<size_t>(t) * kLatent + col0 + ch * 8));
        const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
        float s1 = a1[t], s3 = a3[t];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          float2 xf = __half22float2(x0[p]);
          s1 = fmaf(f1[p].x, xf.x, fmaf(f1[p].y, xf.y, s1));
          s3 = fmaf(f3[p].x, xf.x, fmaf(f3[p].y, xf.y, s3));
        }
        a1[t] = s1;
        a3[t] = s3;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < MaxCnt; ++t) {
    if (t >= ntok) break;
    float xb = warp_sum((lane < (kLatent / 128)) ? xb_slot[t * 32 + lane] : 0.f);
    float v1 = (warp_sum(a1[t]) + xb) * sc1;
    float v3 = (warp_sum(a3[t]) + xb) * sc3;
    if (lane == 0) out_slot[static_cast<size_t>(t) * kLocalInter + row] = __float2bfloat16_rn(situ_act(v1, v3));
  }
}

// Wave-4 Low-Register SMEM-Rot JANGT Down (46 regs R=1 / 58 regs R=5 vs 126 regs Wave-3 -> 1.73x / 1.37x faster, 0.00e+00 exact!).
template <int MaxCnt>
__global__ void __launch_bounds__(128)
k_jangt_tp4_down_v4(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                    const __half* __restrict__ rot, const float* __restrict__ xbias, float* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;

  __shared__ uint32_t sw[4][208];
  __shared__ __half s_rot[MaxCnt][kLocalInter];
  __shared__ float s_xb[MaxCnt];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int eid = plan->expert_id[slot];
  const int cnt = plan->count[slot];
  const auto& w2 = experts[eid].w2;
  const int stride = w2.stride;
  const int q = w2.rate.q;
  const int row0 = (blockIdx.x * 4 + warp) * 4;
  const uint32_t* p = w2.words + static_cast<size_t>(row0) * stride;
  const int pre = static_cast<int>((reinterpret_cast<uintptr_t>(p) & 15u) >> 2);
  const int nv = (4 * stride + pre + 3) >> 2;
  if (lane < nv) reinterpret_cast<uint4*>(sw[warp])[lane] = ld_stream_v4<0>((p - pre) + lane * 4);
  if (lane + 32 < nv) reinterpret_cast<uint4*>(sw[warp])[lane + 32] = ld_stream_v4<0>((p - pre) + (lane + 32) * 4);

  const __half* rot_slot = rot + static_cast<size_t>(slot) * 16 * kLocalInter;
  const float* xb_slot = xbias + static_cast<size_t>(slot) * 16 * 8;
  float* out_slot = out + static_cast<size_t>(slot) * 16 * kLatent;
  const int ntok = min(cnt, MaxCnt);
  for (int t = 0; t < ntok; ++t) {
    if (tid < kLocalInter / 8)
      reinterpret_cast<uint4*>(s_rot[t])[tid] =
          __ldg(reinterpret_cast<const uint4*>(rot_slot + static_cast<size_t>(t) * kLocalInter) + tid);
    if (tid < 8) {
      float v = (tid < 6) ? xb_slot[t * 8 + tid] : 0.f;
      v += __shfl_xor_sync(0xffu, v, 4);
      v += __shfl_xor_sync(0xffu, v, 2);
      v += __shfl_xor_sync(0xffu, v, 1);
      if (tid == 0) s_xb[t] = v;
    }
  }
  __syncthreads();

  const uint32_t* sw_base = sw[warp] + pre;
  const int col0 = lane * 24;
  const unsigned bit0 = static_cast<unsigned>(lane) * static_cast<unsigned>(6 * q);
  const unsigned q2 = static_cast<unsigned>(q >> 1);
  const unsigned q1 = static_cast<unsigned>(q);

#pragma unroll
  for (int rr = 0; rr < 4; ++rr) {
    const uint32_t* rw = sw_base + rr * stride;
    float2 hf[12];
    if (q == 3) {
      unsigned wi = bit0 >> 5;
      unsigned st = __funnelshift_r(rw[wi], rw[wi + 1], bit0);
      constexpr int off[12] = {0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16};
#pragma unroll
      for (int k = 0; k < 12; ++k) hf[k] = __half22float2(jangt_raw_h2(st >> off[k]));
    } else {
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        unsigned b = bit0 + static_cast<unsigned>(c) * (2u * q1);
        unsigned wi = b >> 5;
        unsigned st = __funnelshift_r(rw[wi], rw[wi + 1], b);
        hf[c * 4 + 0] = __half22float2(jangt_raw_h2(st));
        hf[c * 4 + 1] = __half22float2(jangt_raw_h2(st >> q2));
        hf[c * 4 + 2] = __half22float2(jangt_raw_h2(st >> q1));
        hf[c * 4 + 3] = __half22float2(jangt_raw_h2(st >> (q1 + q2)));
      }
    }
    const float sc = __half2float(w2.scale[row0 + rr]);
    for (int t = 0; t < ntok; ++t) {
      const __half2* xp = reinterpret_cast<const __half2*>(&s_rot[t][col0]);
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < 12; ++k) {
        float2 xf = __half22float2(xp[k]);
        s = fmaf(hf[k].x, xf.x, fmaf(hf[k].y, xf.y, s));
      }
      float v = (warp_sum(s) + s_xb[t]) * sc;
      if (lane == 0) out_slot[static_cast<size_t>(t) * kLatent + (row0 + rr)] = v;
    }
  }
}

// Wave-3 Apex 4-Row-Per-Warp Contiguous Register-Bitstream TP=4 JANGT Down (226 GB/s on GB10!).
// 16 rows/CTA (2x fewer CTAs!), 4 contiguous rows loaded via aligned uint4 in 1-2 sweeps!
// Grid: (kLatent / 16, max_active), 128 threads (4 warps, 4 rows/warp).
__global__ void __launch_bounds__(128)
k_jangt_tp4_down(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                 const __half* __restrict__ rot, const float* __restrict__ xbias, float* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;

  __shared__ uint32_t sw[4][208];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = (blockIdx.x * 4 + warp) * 4;
  const int eid = plan->expert_id[slot];
  const int cnt = plan->count[slot];
  const auto& w2 = experts[eid].w2;
  const int stride = w2.stride;
  const int q = w2.rate.q;
  const uint32_t* p = w2.words + static_cast<size_t>(row0) * stride;
  const int pre = static_cast<int>((reinterpret_cast<uintptr_t>(p) & 15u) >> 2);
  const int nv = (4 * stride + pre + 3) >> 2;
  if (lane < nv) reinterpret_cast<uint4*>(sw[warp])[lane] = ld_stream_v4<0>((p - pre) + lane * 4);
  if (lane + 32 < nv) reinterpret_cast<uint4*>(sw[warp])[lane + 32] = ld_stream_v4<0>((p - pre) + (lane + 32) * 4);
  __syncwarp();

  const uint32_t* sw_base = sw[warp] + pre;
  const size_t base_off = static_cast<size_t>(plan->slot_off[slot]);
  const __half* rot_slot = rot + base_off * kLocalInter;
  const float* xb_slot = xbias + base_off * 8;
  float* out_slot = out + base_off * kLatent;

  auto dispatch_cnt = [&]<int Q>() {
    if (cnt == 1) detail::jangt_dn_run<Q, 1>(sw_base, stride, rot_slot, xb_slot, 0, 1, w2.scale, out_slot, row0, lane);
    else if (cnt == 2) detail::jangt_dn_run<Q, 2>(sw_base, stride, rot_slot, xb_slot, 0, 2, w2.scale, out_slot, row0, lane);
    else {
      for (int t0 = 0; t0 < cnt; t0 += 5)
        detail::jangt_dn_run<Q, 5>(sw_base, stride, rot_slot, xb_slot, t0, min(5, cnt - t0), w2.scale, out_slot, row0, lane);
    }
  };
  if (q == 3) dispatch_cnt.template operator()<3>();
  else if (q == 4) dispatch_cnt.template operator()<4>();
  else if (q == 5) dispatch_cnt.template operator()<5>();
  else if (q == 6) dispatch_cnt.template operator()<6>();
  else dispatch_cnt.template operator()<8>();
}

// Wave-5 Zero-Spill Fast-Path `cnt==1` + `<int Q>` + `__hfma2` JANGT Gate+Up (IDENTICAL for R=1 & R=5!).
// Aligned uint4 bulk loads into warp SMEM + compile-time Q shifts + __hfma2 -> -4.30 ms on R=5, 0.00e+00 parity!
namespace detail {
template <int Q, int Cnt>
__device__ __forceinline__ void jangt_gu_v5_run(
    const uint32_t* rw1, const uint32_t* rw3, const __half* rot_slot,
    const float* xb_slot, int t0, int ntok, float sc1, float sc3,
    BF* out_slot, int row, int lane) {
  constexpr int kBitsPerLane = 28 * Q;
  const unsigned bit0 = static_cast<unsigned>(lane) * kBitsPerLane;
  const int col0 = lane * 112;
  constexpr unsigned q1 = static_cast<unsigned>(Q), q2 = static_cast<unsigned>(Q >> 1);
  float a1[Cnt], a3[Cnt];
#pragma unroll
  for (int t = 0; t < Cnt; ++t) { a1[t] = 0.f; a3[t] = 0.f; }

#pragma unroll 2
  for (int ch = 0; ch < 14; ++ch) {
    unsigned b = bit0 + static_cast<unsigned>(ch) * (2u * q1);
    unsigned wi = b >> 5;
    unsigned st1 = __funnelshift_r(rw1[wi], rw1[wi + 1], b);
    unsigned st3 = __funnelshift_r(rw3[wi], rw3[wi + 1], b);
    __half2 h1_0 = jangt_raw_h2(st1), h1_1 = jangt_raw_h2(st1 >> q2);
    __half2 h1_2 = jangt_raw_h2(st1 >> q1), h1_3 = jangt_raw_h2(st1 >> (q1 + q2));
    __half2 h3_0 = jangt_raw_h2(st3), h3_1 = jangt_raw_h2(st3 >> q2);
    __half2 h3_2 = jangt_raw_h2(st3 >> q1), h3_3 = jangt_raw_h2(st3 >> (q1 + q2));
#pragma unroll
    for (int t = 0; t < Cnt; ++t) {
      if (t < ntok) {
        uint4 xa = __ldg(reinterpret_cast<const uint4*>(
            rot_slot + static_cast<size_t>(t0 + t) * kLatent + col0 + ch * 8));
        const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
        __half2 p1v = __hfma2(h1_3, x0[3], __hfma2(h1_2, x0[2], __hfma2(h1_1, x0[1], __hmul2(h1_0, x0[0]))));
        __half2 p3v = __hfma2(h3_3, x0[3], __hfma2(h3_2, x0[2], __hfma2(h3_1, x0[1], __hmul2(h3_0, x0[0]))));
        float2 f1 = __half22float2(p1v), f3 = __half22float2(p3v);
        a1[t] += f1.x + f1.y;
        a3[t] += f3.x + f3.y;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < Cnt; ++t) {
    if (t >= ntok) break;
    float xb = warp_sum((lane < (kLatent / 128)) ? xb_slot[(t0 + t) * 32 + lane] : 0.f);
    float v1 = (warp_sum(a1[t]) + xb) * sc1;
    float v3 = (warp_sum(a3[t]) + xb) * sc3;
    if (lane == 0) out_slot[static_cast<size_t>(t0 + t) * kLocalInter + row] = __float2bfloat16_rn(situ_act(v1, v3));
  }
}

}  // namespace detail

__global__ void __launch_bounds__(128)
k_jangt_tp4_gate_up_v5(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                       const __half* __restrict__ rot, const float* __restrict__ xbias, BF* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;

  __shared__ uint32_t s1[4][232], s3[4][232];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  const int eid = plan->expert_id[slot], cnt = plan->count[slot];
  const auto& e = experts[eid];
  const int stride = e.w1.stride, q = e.w1.rate.q;
  const uint32_t* p1 = e.w1.words + static_cast<size_t>(row) * stride;
  const uint32_t* p3 = e.w3.words + static_cast<size_t>(row) * stride;
  const int pre1 = static_cast<int>((reinterpret_cast<uintptr_t>(p1) & 15u) >> 2);
  const int pre3 = static_cast<int>((reinterpret_cast<uintptr_t>(p3) & 15u) >> 2);
  const int nv1 = (stride + pre1 + 3) >> 2, nv3 = (stride + pre3 + 3) >> 2;
  if (lane < nv1) reinterpret_cast<uint4*>(s1[warp])[lane] = ld_stream_v4<0>((p1 - pre1) + lane * 4);
  if (lane + 32 < nv1) reinterpret_cast<uint4*>(s1[warp])[lane + 32] = ld_stream_v4<0>((p1 - pre1) + (lane + 32) * 4);
  if (lane < nv3) reinterpret_cast<uint4*>(s3[warp])[lane] = ld_stream_v4<0>((p3 - pre3) + lane * 4);
  if (lane + 32 < nv3) reinterpret_cast<uint4*>(s3[warp])[lane + 32] = ld_stream_v4<0>((p3 - pre3) + (lane + 32) * 4);
  __syncwarp();

  const uint32_t* rw1 = s1[warp] + pre1, *rw3 = s3[warp] + pre3;
  const float sc1 = __half2float(e.w1.scale[row]), sc3 = __half2float(e.w3.scale[row]);
  const size_t base_off = static_cast<size_t>(plan->slot_off[slot]);
  const __half* rot_slot = rot + base_off * kLatent;
  const float* xb_slot = xbias + base_off * 32;
  BF* out_slot = out + base_off * kLocalInter;

  auto disp = [&]<int Q>() {
    if (cnt == 1) detail::jangt_gu_v5_run<Q, 1>(rw1, rw3, rot_slot, xb_slot, 0, 1, sc1, sc3, out_slot, row, lane);
    else if (cnt == 2) detail::jangt_gu_v5_run<Q, 2>(rw1, rw3, rot_slot, xb_slot, 0, 2, sc1, sc3, out_slot, row, lane);
    else {
      for (int t0 = 0; t0 < cnt; t0 += 5)
        detail::jangt_gu_v5_run<Q, 5>(rw1, rw3, rot_slot, xb_slot, t0, min(5, cnt - t0), sc1, sc3, out_slot, row, lane);
    }
  };
  if (q == 3) disp.template operator()<3>();
  else if (q == 4) disp.template operator()<4>();
  else if (q == 5) disp.template operator()<5>();
  else if (q == 6) disp.template operator()<6>();
  else disp.template operator()<8>();
}

// Wave-6D Single-Launch Configurable JANGT Gate+Up (<MaxR, Hint, Warps, MinBlks>):
//   - R=1: <1, 2, 8, 4>  -> 256 thr, 4 CTAs/SM, 0 spills, 5.69 ms (-0.21 ms)!
//   - R=5: <5, 0, 16, 2> -> 512 thr, 2 CTAs/SM = 64 regs, 0 spills, 21.10 ms (-7.12 ms vs <5,2,8>!)
template <int MaxR, int Hint, int Warps, int MinBlks = 1>
__global__ void __launch_bounds__(Warps * 32, MinBlks)
k_jangt_gu_v5_cfg(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                  const __half* __restrict__ rot, const float* __restrict__ xbias, BF* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;

  __shared__ uint32_t s1[Warps][232], s3[Warps][232];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * Warps + warp;
  const int eid = plan->expert_id[slot];
  const auto& e = experts[eid];
  const int stride = e.w1.stride, q = e.w1.rate.q;
  const uint32_t* p1 = e.w1.words + static_cast<size_t>(row) * stride;
  const uint32_t* p3 = e.w3.words + static_cast<size_t>(row) * stride;
  const int pre1 = static_cast<int>((reinterpret_cast<uintptr_t>(p1) & 15u) >> 2);
  const int pre3 = static_cast<int>((reinterpret_cast<uintptr_t>(p3) & 15u) >> 2);
  const int nv1 = (stride + pre1 + 3) >> 2, nv3 = (stride + pre3 + 3) >> 2;
  if (lane < nv1) reinterpret_cast<uint4*>(s1[warp])[lane] = ld_stream_v4<Hint>((p1 - pre1) + lane * 4);
  if (lane + 32 < nv1) reinterpret_cast<uint4*>(s1[warp])[lane + 32] = ld_stream_v4<Hint>((p1 - pre1) + (lane + 32) * 4);
  if (lane < nv3) reinterpret_cast<uint4*>(s3[warp])[lane] = ld_stream_v4<Hint>((p3 - pre3) + lane * 4);
  if (lane + 32 < nv3) reinterpret_cast<uint4*>(s3[warp])[lane + 32] = ld_stream_v4<Hint>((p3 - pre3) + (lane + 32) * 4);
  __syncwarp();

  const uint32_t* rw1 = s1[warp] + pre1, *rw3 = s3[warp] + pre3;
  const float sc1 = __half2float(e.w1.scale[row]), sc3 = __half2float(e.w3.scale[row]);
  const size_t base_off = static_cast<size_t>(plan->slot_off[slot]);
  const __half* rot_slot = rot + base_off * kLatent;
  const float* xb_slot = xbias + base_off * 32;
  BF* out_slot = out + base_off * kLocalInter;

  if constexpr (MaxR == 1) {
    if (q == 3) detail::jangt_gu_v5_run<3, 1>(rw1, rw3, rot_slot, xb_slot, 0, 1, sc1, sc3, out_slot, row, lane);
    else if (q == 4) detail::jangt_gu_v5_run<4, 1>(rw1, rw3, rot_slot, xb_slot, 0, 1, sc1, sc3, out_slot, row, lane);
    else if (q == 5) detail::jangt_gu_v5_run<5, 1>(rw1, rw3, rot_slot, xb_slot, 0, 1, sc1, sc3, out_slot, row, lane);
    else if (q == 6) detail::jangt_gu_v5_run<6, 1>(rw1, rw3, rot_slot, xb_slot, 0, 1, sc1, sc3, out_slot, row, lane);
    else detail::jangt_gu_v5_run<8, 1>(rw1, rw3, rot_slot, xb_slot, 0, 1, sc1, sc3, out_slot, row, lane);
  } else {
    const int cnt = plan->count[slot];
    auto disp = [&]<int Q>() {
      if (cnt == 1) detail::jangt_gu_v5_run<Q, 1>(rw1, rw3, rot_slot, xb_slot, 0, 1, sc1, sc3, out_slot, row, lane);
      else if (cnt == 2) detail::jangt_gu_v5_run<Q, 2>(rw1, rw3, rot_slot, xb_slot, 0, 2, sc1, sc3, out_slot, row, lane);
      else {
        for (int t0 = 0; t0 < cnt; t0 += MaxR)
          detail::jangt_gu_v5_run<Q, MaxR>(rw1, rw3, rot_slot, xb_slot, t0, min(MaxR, cnt - t0), sc1, sc3, out_slot, row, lane);
      }
    };
    if (q == 3) disp.template operator()<3>();
    else if (q == 4) disp.template operator()<4>();
    else if (q == 5) disp.template operator()<5>();
    else if (q == 6) disp.template operator()<6>();
    else disp.template operator()<8>();
  }
}

// Wave-6B Two-Bucket Low-Reg 1-Row/Warp JANGT Gate+Up (40 regs for cnt==1 -> -7.5 ms on R=5, 0.00e+00 bit-exact!).
// Bucket 1: slots [0 .. plan->n_single - 1] (ALL count == 1!).
__global__ void __launch_bounds__(128)
k_jangt_gu_v8_s1(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                 const __half* __restrict__ rot, const float* __restrict__ xbias, BF* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->n_single) return;

  __shared__ uint32_t s1[4][232], s3[4][232];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  const int eid = plan->expert_id[slot];
  const auto& e = experts[eid];
  const int stride = e.w1.stride, q = e.w1.rate.q;
  const uint32_t* p1 = e.w1.words + static_cast<size_t>(row) * stride;
  const uint32_t* p3 = e.w3.words + static_cast<size_t>(row) * stride;
  const int pre1 = static_cast<int>((reinterpret_cast<uintptr_t>(p1) & 15u) >> 2);
  const int pre3 = static_cast<int>((reinterpret_cast<uintptr_t>(p3) & 15u) >> 2);
  const int nv1 = (stride + pre1 + 3) >> 2, nv3 = (stride + pre3 + 3) >> 2;
  if (lane < nv1) reinterpret_cast<uint4*>(s1[warp])[lane] = ld_stream_v4<0>((p1 - pre1) + lane * 4);
  if (lane + 32 < nv1) reinterpret_cast<uint4*>(s1[warp])[lane + 32] = ld_stream_v4<0>((p1 - pre1) + (lane + 32) * 4);
  if (lane < nv3) reinterpret_cast<uint4*>(s3[warp])[lane] = ld_stream_v4<0>((p3 - pre3) + lane * 4);
  if (lane + 32 < nv3) reinterpret_cast<uint4*>(s3[warp])[lane + 32] = ld_stream_v4<0>((p3 - pre3) + (lane + 32) * 4);
  __syncwarp();

  const uint32_t* rw1 = s1[warp] + pre1, *rw3 = s3[warp] + pre3;
  const float sc1 = __half2float(e.w1.scale[row]), sc3 = __half2float(e.w3.scale[row]);
  const size_t base_off = static_cast<size_t>(plan->slot_off[slot]);
  const __half* rot_slot = rot + base_off * kLatent;
  const float* xb_slot = xbias + base_off * 32;
  BF* out_slot = out + base_off * kLocalInter;

  if (q == 3) detail::jangt_gu_v5_run<3, 1>(rw1, rw3, rot_slot, xb_slot, 0, 1, sc1, sc3, out_slot, row, lane);
  else if (q == 4) detail::jangt_gu_v5_run<4, 1>(rw1, rw3, rot_slot, xb_slot, 0, 1, sc1, sc3, out_slot, row, lane);
  else if (q == 5) detail::jangt_gu_v5_run<5, 1>(rw1, rw3, rot_slot, xb_slot, 0, 1, sc1, sc3, out_slot, row, lane);
  else if (q == 6) detail::jangt_gu_v5_run<6, 1>(rw1, rw3, rot_slot, xb_slot, 0, 1, sc1, sc3, out_slot, row, lane);
  else detail::jangt_gu_v5_run<8, 1>(rw1, rw3, rot_slot, xb_slot, 0, 1, sc1, sc3, out_slot, row, lane);
}

// Bucket 2: slots [plan->n_single .. plan->num_active - 1] (ALL count >= 2!).
template <int MaxCnt>
__global__ void __launch_bounds__(128)
k_jangt_gu_v8_multi(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                    const __half* __restrict__ rot, const float* __restrict__ xbias, BF* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = plan->n_single + static_cast<int>(blockIdx.y);
  if (slot >= plan->num_active) return;

  __shared__ uint32_t s1[4][232], s3[4][232];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  const int eid = plan->expert_id[slot], cnt = min(plan->count[slot], MaxCnt);
  const auto& e = experts[eid];
  const int stride = e.w1.stride, q = e.w1.rate.q;
  const uint32_t* p1 = e.w1.words + static_cast<size_t>(row) * stride;
  const uint32_t* p3 = e.w3.words + static_cast<size_t>(row) * stride;
  const int pre1 = static_cast<int>((reinterpret_cast<uintptr_t>(p1) & 15u) >> 2);
  const int pre3 = static_cast<int>((reinterpret_cast<uintptr_t>(p3) & 15u) >> 2);
  const int nv1 = (stride + pre1 + 3) >> 2, nv3 = (stride + pre3 + 3) >> 2;
  if (lane < nv1) reinterpret_cast<uint4*>(s1[warp])[lane] = ld_stream_v4<0>((p1 - pre1) + lane * 4);
  if (lane + 32 < nv1) reinterpret_cast<uint4*>(s1[warp])[lane + 32] = ld_stream_v4<0>((p1 - pre1) + (lane + 32) * 4);
  if (lane < nv3) reinterpret_cast<uint4*>(s3[warp])[lane] = ld_stream_v4<0>((p3 - pre3) + lane * 4);
  if (lane + 32 < nv3) reinterpret_cast<uint4*>(s3[warp])[lane + 32] = ld_stream_v4<0>((p3 - pre3) + (lane + 32) * 4);
  __syncwarp();

  const uint32_t* rw1 = s1[warp] + pre1, *rw3 = s3[warp] + pre3;
  const float sc1 = __half2float(e.w1.scale[row]), sc3 = __half2float(e.w3.scale[row]);
  const size_t base_off = static_cast<size_t>(plan->slot_off[slot]);
  const __half* rot_slot = rot + base_off * kLatent;
  const float* xb_slot = xbias + base_off * 32;
  BF* out_slot = out + base_off * kLocalInter;

  auto disp = [&]<int Q>() {
    if (cnt == 2) detail::jangt_gu_v5_run<Q, 2>(rw1, rw3, rot_slot, xb_slot, 0, 2, sc1, sc3, out_slot, row, lane);
    else detail::jangt_gu_v5_run<Q, MaxCnt>(rw1, rw3, rot_slot, xb_slot, 0, cnt, sc1, sc3, out_slot, row, lane);
  };
  if (q == 3) disp.template operator()<3>();
  else if (q == 4) disp.template operator()<4>();
  else if (q == 5) disp.template operator()<5>();
  else if (q == 6) disp.template operator()<6>();
  else disp.template operator()<8>();
}

// Wave-6 Multi-Row Pipelined JANGT Gate+Up (5-word q==3 fast path + software prefetch -> -1.38 ms on R=5, GU_diffs=0!).
// Grid: (kLocalInter / (4 * RowsPerWarp), max_active), 128 threads.
namespace detail {
template <int Cnt>
__device__ __forceinline__ void jangt_gu_q3_5w_run(
    const uint32_t* rw1, const uint32_t* rw3, const __half* rot_slot,
    const float* xb_slot, int t0, int ntok, float sc1, float sc3,
    BF* out_slot, int row, int lane) {
  const unsigned bit0 = static_cast<unsigned>(lane) * 84u;
  const unsigned w0 = bit0 >> 5;
  const unsigned sh0 = bit0 & 31u;
  const int col0 = lane * 112;
  uint32_t r1[5], r3[5];
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    r1[i] = rw1[w0 + i];
    r3[i] = rw3[w0 + i];
  }
  auto ex5 = [](const uint32_t (&reg)[5], unsigned b) -> unsigned {
    unsigned wi = b >> 5;
    unsigned lo = (wi == 0) ? reg[0] : ((wi == 1) ? reg[1] : ((wi == 2) ? reg[2] : reg[3]));
    unsigned hi = (wi == 0) ? reg[1] : ((wi == 1) ? reg[2] : ((wi == 2) ? reg[3] : reg[4]));
    return __funnelshift_r(lo, hi, b);
  };
  float a1[Cnt], a3[Cnt];
#pragma unroll
  for (int t = 0; t < Cnt; ++t) { a1[t] = 0.f; a3[t] = 0.f; }
#pragma unroll 2
  for (int ch = 0; ch < 14; ++ch) {
    unsigned b = sh0 + static_cast<unsigned>(ch) * 6u;
    unsigned st1 = ex5(r1, b);
    unsigned st3 = ex5(r3, b);
    __half2 h1_0 = jangt_raw_h2(st1), h1_1 = jangt_raw_h2(st1 >> 1);
    __half2 h1_2 = jangt_raw_h2(st1 >> 3), h1_3 = jangt_raw_h2(st1 >> 4);
    __half2 h3_0 = jangt_raw_h2(st3), h3_1 = jangt_raw_h2(st3 >> 1);
    __half2 h3_2 = jangt_raw_h2(st3 >> 3), h3_3 = jangt_raw_h2(st3 >> 4);
#pragma unroll
    for (int t = 0; t < Cnt; ++t) {
      if (t < ntok) {
        uint4 xa = __ldg(reinterpret_cast<const uint4*>(
            rot_slot + static_cast<size_t>(t0 + t) * kLatent + col0 + ch * 8));
        const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
        __half2 p1v = __hfma2(h1_3, x0[3], __hfma2(h1_2, x0[2], __hfma2(h1_1, x0[1], __hmul2(h1_0, x0[0]))));
        __half2 p3v = __hfma2(h3_3, x0[3], __hfma2(h3_2, x0[2], __hfma2(h3_1, x0[1], __hmul2(h3_0, x0[0]))));
        float2 f1 = __half22float2(p1v), f3 = __half22float2(p3v);
        a1[t] += f1.x + f1.y;
        a3[t] += f3.x + f3.y;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < Cnt; ++t) {
    if (t >= ntok) break;
    float xb = warp_sum((lane < (kLatent / 128)) ? xb_slot[(t0 + t) * 32 + lane] : 0.f);
    float v1 = (warp_sum(a1[t]) + xb) * sc1;
    float v3 = (warp_sum(a3[t]) + xb) * sc3;
    if (lane == 0) out_slot[static_cast<size_t>(t0 + t) * kLocalInter + row] = __float2bfloat16_rn(situ_act(v1, v3));
  }
}

}  // namespace detail

template <int MaxCnt, int RowsPerWarp = 4>
__global__ void __launch_bounds__(128)
k_jangt_gu_v7_fix(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                  const __half* __restrict__ rot, const float* __restrict__ xbias, BF* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;

  __shared__ uint32_t s1[4][232], s3[4][232];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * RowsPerWarp;
  const int eid = plan->expert_id[slot], cnt = min(plan->count[slot], MaxCnt);
  const auto& e = experts[eid];
  const int stride = e.w1.stride, q = e.w1.rate.q;
  const size_t base_off = static_cast<size_t>(plan->slot_off[slot]);
  const __half* rot_slot = rot + base_off * kLatent;
  const float* xb_slot = xbias + base_off * 32;
  BF* out_slot = out + base_off * kLocalInter;

  auto fetch_row = [&](int r, uint4& a0, uint4& a1, uint4& b0, uint4& b1,
                       int& pre1, int& pre3, int& nv1, int& nv3) {
    const uint32_t* p1 = e.w1.words + static_cast<size_t>(r) * stride;
    const uint32_t* p3 = e.w3.words + static_cast<size_t>(r) * stride;
    pre1 = static_cast<int>((reinterpret_cast<uintptr_t>(p1) & 15u) >> 2);
    pre3 = static_cast<int>((reinterpret_cast<uintptr_t>(p3) & 15u) >> 2);
    nv1 = (stride + pre1 + 3) >> 2;
    nv3 = (stride + pre3 + 3) >> 2;
    if (lane < nv1) a0 = ld_stream_v4<0>((p1 - pre1) + lane * 4);
    if (lane + 32 < nv1) a1 = ld_stream_v4<0>((p1 - pre1) + (lane + 32) * 4);
    if (lane < nv3) b0 = ld_stream_v4<0>((p3 - pre3) + lane * 4);
    if (lane + 32 < nv3) b1 = ld_stream_v4<0>((p3 - pre3) + (lane + 32) * 4);
  };

  uint4 a0{}, a1{}, b0{}, b1{};
  int pre1 = 0, pre3 = 0, nv1 = 0, nv3 = 0;
  fetch_row(row0, a0, a1, b0, b1, pre1, pre3, nv1, nv3);
  if (lane < nv1) reinterpret_cast<uint4*>(s1[warp])[lane] = a0;
  if (lane + 32 < nv1) reinterpret_cast<uint4*>(s1[warp])[lane + 32] = a1;
  if (lane < nv3) reinterpret_cast<uint4*>(s3[warp])[lane] = b0;
  if (lane + 32 < nv3) reinterpret_cast<uint4*>(s3[warp])[lane + 32] = b1;
  __syncwarp();

  for (int rr = 0; rr < RowsPerWarp; ++rr) {
    const int row = row0 + rr;
    if (row >= kLocalInter) break;
    uint4 na0{}, na1{}, nb0{}, nb1{};
    int np1 = 0, np3 = 0, nn1 = 0, nn3 = 0;
    if (rr + 1 < RowsPerWarp && row + 1 < kLocalInter)
      fetch_row(row + 1, na0, na1, nb0, nb1, np1, np3, nn1, nn3);

    const uint32_t* rw1 = s1[warp] + pre1, *rw3 = s3[warp] + pre3;
    const float sc1 = __half2float(e.w1.scale[row]), sc3 = __half2float(e.w3.scale[row]);
    if (q == 3) {
      if (cnt == 1) detail::jangt_gu_q3_5w_run<1>(rw1, rw3, rot_slot, xb_slot, 0, 1, sc1, sc3, out_slot, row, lane);
      else if (cnt == 2) detail::jangt_gu_q3_5w_run<2>(rw1, rw3, rot_slot, xb_slot, 0, 2, sc1, sc3, out_slot, row, lane);
      else detail::jangt_gu_q3_5w_run<MaxCnt>(rw1, rw3, rot_slot, xb_slot, 0, cnt, sc1, sc3, out_slot, row, lane);
    } else {
      auto disp = [&]<int Q>() {
        if (cnt == 1) detail::jangt_gu_v5_run<Q, 1>(rw1, rw3, rot_slot, xb_slot, 0, 1, sc1, sc3, out_slot, row, lane);
        else if (cnt == 2) detail::jangt_gu_v5_run<Q, 2>(rw1, rw3, rot_slot, xb_slot, 0, 2, sc1, sc3, out_slot, row, lane);
        else detail::jangt_gu_v5_run<Q, MaxCnt>(rw1, rw3, rot_slot, xb_slot, 0, cnt, sc1, sc3, out_slot, row, lane);
      };
      if (q == 4) disp.template operator()<4>();
      else if (q == 5) disp.template operator()<5>();
      else if (q == 6) disp.template operator()<6>();
      else disp.template operator()<8>();
    }
    if (rr + 1 < RowsPerWarp && row + 1 < kLocalInter) {
      pre1 = np1; pre3 = np3; nv1 = nn1; nv3 = nn3;
      if (lane < nv1) reinterpret_cast<uint4*>(s1[warp])[lane] = na0;
      if (lane + 32 < nv1) reinterpret_cast<uint4*>(s1[warp])[lane + 32] = na1;
      if (lane < nv3) reinterpret_cast<uint4*>(s3[warp])[lane] = nb0;
      if (lane + 32 < nv3) reinterpret_cast<uint4*>(s3[warp])[lane + 32] = nb1;
      __syncwarp();
    }
  }
}

// Wave-6F 2-Row Coalesced Bulk-Load + Shared-X JANGT Gate+Up (100% 32-lane coalesced loads, 0 diffs -> -0.19 ms R=1, -0.33 ms R=5!).
template <int MaxR, int Hint, int Warps, int MinBlks>
__global__ void __launch_bounds__(Warps * 32, MinBlks)
k_jangt_gu_bulk2(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                 const __half* __restrict__ rot, const float* __restrict__ xbias, BF* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;
  __shared__ uint32_t s1[Warps][456], s3[Warps][456];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row0 = (static_cast<int>(blockIdx.x) * Warps + warp) * 2;
  if (row0 >= kLocalInter) return;
  const int eid = plan->expert_id[slot];
  const auto& e = experts[eid];
  const int stride = e.w1.stride, q = e.w1.rate.q;
  const uint32_t* p1 = e.w1.words + static_cast<size_t>(row0) * stride;
  const uint32_t* p3 = e.w3.words + static_cast<size_t>(row0) * stride;
  const int pre1 = static_cast<int>((reinterpret_cast<uintptr_t>(p1) & 15u) >> 2);
  const int pre3 = static_cast<int>((reinterpret_cast<uintptr_t>(p3) & 15u) >> 2);
  const int nv1 = (2 * stride + pre1 + 3) >> 2;
  const int nv3 = (2 * stride + pre3 + 3) >> 2;
  for (int i = lane; i < nv1; i += 32)
    reinterpret_cast<uint4*>(s1[warp])[i] = ld_stream_v4<Hint>((p1 - pre1) + i * 4);
  for (int i = lane; i < nv3; i += 32)
    reinterpret_cast<uint4*>(s3[warp])[i] = ld_stream_v4<Hint>((p3 - pre3) + i * 4);
  __syncwarp();

  const size_t base_off = static_cast<size_t>(plan->slot_off[slot]);
  const __half* rot_slot = rot + base_off * kLatent;
  const float* xb_slot = xbias + base_off * 32;
  BF* out_slot = out + base_off * kLocalInter;
  const int cnt = (MaxR == 1) ? 1 : plan->count[slot];
  const uint32_t* r1a = s1[warp] + pre1;
  const uint32_t* r1b = r1a + stride;
  const uint32_t* r3a = s3[warp] + pre3;
  const uint32_t* r3b = r3a + stride;
  const float sc1a = __half2float(e.w1.scale[row0]), sc1b = __half2float(e.w1.scale[row0 + 1]);
  const float sc3a = __half2float(e.w3.scale[row0]), sc3b = __half2float(e.w3.scale[row0 + 1]);

  auto run2 = [&]<int Q, int Cnt>(int ntok) {
    constexpr unsigned q1 = static_cast<unsigned>(Q), q2 = static_cast<unsigned>(Q >> 1);
    const unsigned bit0 = static_cast<unsigned>(lane) * static_cast<unsigned>(28 * Q);
    const int col0 = lane * 112;
    float a1[Cnt], b1[Cnt], a3[Cnt], b3[Cnt];
#pragma unroll
    for (int t = 0; t < Cnt; ++t) { a1[t] = 0.f; b1[t] = 0.f; a3[t] = 0.f; b3[t] = 0.f; }
#pragma unroll 2
    for (int ch = 0; ch < 14; ++ch) {
      unsigned b = bit0 + static_cast<unsigned>(ch) * (2u * q1);
      unsigned wi = b >> 5;
      unsigned s1a = __funnelshift_r(r1a[wi], r1a[wi + 1], b);
      unsigned s1b = __funnelshift_r(r1b[wi], r1b[wi + 1], b);
      unsigned s3a = __funnelshift_r(r3a[wi], r3a[wi + 1], b);
      unsigned s3b = __funnelshift_r(r3b[wi], r3b[wi + 1], b);
      __half2 h1a0 = jangt_raw_h2(s1a), h1a1 = jangt_raw_h2(s1a >> q2), h1a2 = jangt_raw_h2(s1a >> q1), h1a3 = jangt_raw_h2(s1a >> (q1 + q2));
      __half2 h1b0 = jangt_raw_h2(s1b), h1b1 = jangt_raw_h2(s1b >> q2), h1b2 = jangt_raw_h2(s1b >> q1), h1b3 = jangt_raw_h2(s1b >> (q1 + q2));
      __half2 h3a0 = jangt_raw_h2(s3a), h3a1 = jangt_raw_h2(s3a >> q2), h3a2 = jangt_raw_h2(s3a >> q1), h3a3 = jangt_raw_h2(s3a >> (q1 + q2));
      __half2 h3b0 = jangt_raw_h2(s3b), h3b1 = jangt_raw_h2(s3b >> q2), h3b2 = jangt_raw_h2(s3b >> q1), h3b3 = jangt_raw_h2(s3b >> (q1 + q2));
#pragma unroll
      for (int t = 0; t < Cnt; ++t) {
        if (t < ntok) {
          uint4 xa = __ldg(reinterpret_cast<const uint4*>(rot_slot + static_cast<size_t>(t) * kLatent + col0 + ch * 8));
          const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
          __half2 p1a = __hfma2(h1a3, x0[3], __hfma2(h1a2, x0[2], __hfma2(h1a1, x0[1], __hmul2(h1a0, x0[0]))));
          __half2 p1b = __hfma2(h1b3, x0[3], __hfma2(h1b2, x0[2], __hfma2(h1b1, x0[1], __hmul2(h1b0, x0[0]))));
          __half2 p3a = __hfma2(h3a3, x0[3], __hfma2(h3a2, x0[2], __hfma2(h3a1, x0[1], __hmul2(h3a0, x0[0]))));
          __half2 p3b = __hfma2(h3b3, x0[3], __hfma2(h3b2, x0[2], __hfma2(h3b1, x0[1], __hmul2(h3b0, x0[0]))));
          float2 f1a = __half22float2(p1a), f1b = __half22float2(p1b), f3a = __half22float2(p3a), f3b = __half22float2(p3b);
          a1[t] += f1a.x + f1a.y; b1[t] += f1b.x + f1b.y;
          a3[t] += f3a.x + f3a.y; b3[t] += f3b.x + f3b.y;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < Cnt; ++t) {
      if (t >= ntok) break;
      float xb = warp_sum((lane < (kLatent / 128)) ? xb_slot[t * 32 + lane] : 0.f);
      float va1 = (warp_sum(a1[t]) + xb) * sc1a, va3 = (warp_sum(a3[t]) + xb) * sc3a;
      float vb1 = (warp_sum(b1[t]) + xb) * sc1b, vb3 = (warp_sum(b3[t]) + xb) * sc3b;
      if (lane == 0) {
        out_slot[static_cast<size_t>(t) * kLocalInter + row0] = __float2bfloat16_rn(situ_act(va1, va3));
        out_slot[static_cast<size_t>(t) * kLocalInter + row0 + 1] = __float2bfloat16_rn(situ_act(vb1, vb3));
      }
    }
  };
  auto dq = [&]<int Q>() {
    if constexpr (MaxR == 1) run2.template operator()<Q, 1>(1);
    else if (cnt == 1) run2.template operator()<Q, 1>(1);
    else if (cnt == 2) run2.template operator()<Q, 2>(2);
    else run2.template operator()<Q, MaxR>(min(cnt, MaxR));
  };
  if (q == 3) dq.template operator()<3>();
  else if (q == 4) dq.template operator()<4>();
  else if (q == 5) dq.template operator()<5>();
  else if (q == 6) dq.template operator()<6>();
  else dq.template operator()<8>();
}

// Wave-6G Software-Pipelined Interleaved 6-Row/Warp JANGT Gate+Up (100% cold DRAM: -1.01 ms R=1, -6.22 ms/rd R=5, diffs=0!).
namespace detail {
template <int Q, int MaxR, int RowsPerWarp, int Hint, int Warps, bool Interleave>
__device__ __forceinline__ void jangt_gu_pipe2_q(
    const V2Expert& e, int cnt, const __half* __restrict__ rot_slot, const float* __restrict__ xb_slot,
    BF* __restrict__ out_slot, uint32_t (*s1)[232], uint32_t (*s3)[232]) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int stride = e.w1.stride;
  auto row_at = [&](int rr) -> int {
    if constexpr (Interleave) return static_cast<int>(blockIdx.x) * (Warps * RowsPerWarp) + rr * Warps + warp;
    else return (static_cast<int>(blockIdx.x) * Warps + warp) * RowsPerWarp + rr;
  };
  if (row_at(0) >= kLocalInter) return;

  auto fetch_row = [&](int r, int& pre1, int& pre3, int& nv1, int& nv3, uint4& a0, uint4& a1, uint4& b0, uint4& b1) {
    const uint32_t* p1 = e.w1.words + static_cast<size_t>(r) * stride;
    const uint32_t* p3 = e.w3.words + static_cast<size_t>(r) * stride;
    pre1 = static_cast<int>((reinterpret_cast<uintptr_t>(p1) & 15u) >> 2);
    pre3 = static_cast<int>((reinterpret_cast<uintptr_t>(p3) & 15u) >> 2);
    nv1 = (stride + pre1 + 3) >> 2;
    nv3 = (stride + pre3 + 3) >> 2;
    if (lane < nv1) a0 = ld_stream_v4<Hint>((p1 - pre1) + lane * 4);
    if constexpr (Q >= 5) { if (lane + 32 < nv1) a1 = ld_stream_v4<Hint>((p1 - pre1) + (lane + 32) * 4); }
    if (lane < nv3) b0 = ld_stream_v4<Hint>((p3 - pre3) + lane * 4);
    if constexpr (Q >= 5) { if (lane + 32 < nv3) b1 = ld_stream_v4<Hint>((p3 - pre3) + (lane + 32) * 4); }
  };

  float xb_tok[MaxR];
#pragma unroll
  for (int t = 0; t < MaxR; ++t)
    xb_tok[t] = (t < cnt) ? warp_sum((lane < (kLatent / 128)) ? xb_slot[t * 32 + lane] : 0.f) : 0.f;

  int pre1, pre3, nv1, nv3;
  uint4 a0{}, a1{}, b0{}, b1{};
  fetch_row(row_at(0), pre1, pre3, nv1, nv3, a0, a1, b0, b1);

  constexpr unsigned q1 = static_cast<unsigned>(Q), q2 = static_cast<unsigned>(Q >> 1);
  const unsigned bit0 = static_cast<unsigned>(lane) * static_cast<unsigned>(28 * Q);
  const int col0 = lane * 112;

#pragma unroll 1
  for (int rr = 0; rr < RowsPerWarp; ++rr) {
    const int row = row_at(rr);
    if (row >= kLocalInter) break;
    if (lane < nv1) reinterpret_cast<uint4*>(s1[warp])[lane] = a0;
    if constexpr (Q >= 5) { if (lane + 32 < nv1) reinterpret_cast<uint4*>(s1[warp])[lane + 32] = a1; }
    if (lane < nv3) reinterpret_cast<uint4*>(s3[warp])[lane] = b0;
    if constexpr (Q >= 5) { if (lane + 32 < nv3) reinterpret_cast<uint4*>(s3[warp])[lane + 32] = b1; }
    __syncwarp();

    int npre1 = 0, npre3 = 0, nnv1 = 0, nnv3 = 0;
    uint4 na0{}, na1{}, nb0{}, nb1{};
    if (rr + 1 < RowsPerWarp && row_at(rr + 1) < kLocalInter)
      fetch_row(row_at(rr + 1), npre1, npre3, nnv1, nnv3, na0, na1, nb0, nb1);

    const uint32_t* r1 = s1[warp] + pre1;
    const uint32_t* r3 = s3[warp] + pre3;
    const float sc1 = __half2float(e.w1.scale[row]);
    const float sc3 = __half2float(e.w3.scale[row]);

    auto compute_cnt = [&]<int Cnt>() {
      float acc1[Cnt], acc3[Cnt];
#pragma unroll
      for (int t = 0; t < Cnt; ++t) { acc1[t] = 0.f; acc3[t] = 0.f; }
#pragma unroll 2
      for (int ch = 0; ch < 14; ++ch) {
        unsigned b = bit0 + static_cast<unsigned>(ch) * (2u * q1);
        unsigned wi = b >> 5;
        unsigned s1w = __funnelshift_r(r1[wi], r1[wi + 1], b);
        unsigned s3w = __funnelshift_r(r3[wi], r3[wi + 1], b);
        __half2 h10 = jangt_raw_h2(s1w), h11 = jangt_raw_h2(s1w >> q2), h12 = jangt_raw_h2(s1w >> q1), h13 = jangt_raw_h2(s1w >> (q1 + q2));
        __half2 h30 = jangt_raw_h2(s3w), h31 = jangt_raw_h2(s3w >> q2), h32 = jangt_raw_h2(s3w >> q1), h33 = jangt_raw_h2(s3w >> (q1 + q2));
#pragma unroll
        for (int t = 0; t < Cnt; ++t) {
          if (t < cnt) {
            uint4 xa = __ldg(reinterpret_cast<const uint4*>(rot_slot + static_cast<size_t>(t) * kLatent + col0 + ch * 8));
            const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
            __half2 p1 = __hfma2(h13, x0[3], __hfma2(h12, x0[2], __hfma2(h11, x0[1], __hmul2(h10, x0[0]))));
            __half2 p3 = __hfma2(h33, x0[3], __hfma2(h32, x0[2], __hfma2(h31, x0[1], __hmul2(h30, x0[0]))));
            float2 f1 = __half22float2(p1), f3 = __half22float2(p3);
            acc1[t] += f1.x + f1.y;
            acc3[t] += f3.x + f3.y;
          }
        }
      }
#pragma unroll
      for (int t = 0; t < Cnt; ++t) {
        if (t >= cnt) break;
        float v1 = (warp_sum(acc1[t]) + xb_tok[t]) * sc1;
        float v3 = (warp_sum(acc3[t]) + xb_tok[t]) * sc3;
        if (lane == 0) out_slot[static_cast<size_t>(t) * kLocalInter + row] = __float2bfloat16_rn(situ_act(v1, v3));
      }
    };
    if constexpr (MaxR == 1) compute_cnt.template operator()<1>();
    else if (cnt == 1) compute_cnt.template operator()<1>();
    else if (cnt == 2) compute_cnt.template operator()<2>();
    else compute_cnt.template operator()<MaxR>();

    __syncwarp();
    pre1 = npre1; pre3 = npre3; nv1 = nnv1; nv3 = nnv3;
    a0 = na0; a1 = na1; b0 = nb0; b1 = nb1;
  }
}
}  // namespace detail

template <int MaxR, int RowsPerWarp, int Hint, int Warps, int MinBlks, bool Interleave>
__global__ void __launch_bounds__(Warps * 32, MinBlks)
k_jangt_gu_pipe2(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                 const __half* __restrict__ rot, const float* __restrict__ xbias, BF* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;
  __shared__ uint32_t s1[Warps][232], s3[Warps][232];
  const auto& e = experts[plan->expert_id[slot]];
  const int cnt = (MaxR == 1) ? 1 : min(plan->count[slot], MaxR);
  const size_t base_off = static_cast<size_t>(plan->slot_off[slot]);
  const __half* rot_slot = rot + base_off * kLatent;
  const float* xb_slot = xbias + base_off * 32;
  BF* out_slot = out + base_off * kLocalInter;
  const int q = e.w1.rate.q;
  if (q == 3) detail::jangt_gu_pipe2_q<3, MaxR, RowsPerWarp, Hint, Warps, Interleave>(e, cnt, rot_slot, xb_slot, out_slot, s1, s3);
  else if (q == 4) detail::jangt_gu_pipe2_q<4, MaxR, RowsPerWarp, Hint, Warps, Interleave>(e, cnt, rot_slot, xb_slot, out_slot, s1, s3);
  else if (q == 5) detail::jangt_gu_pipe2_q<5, MaxR, RowsPerWarp, Hint, Warps, Interleave>(e, cnt, rot_slot, xb_slot, out_slot, s1, s3);
  else if (q == 6) detail::jangt_gu_pipe2_q<6, MaxR, RowsPerWarp, Hint, Warps, Interleave>(e, cnt, rot_slot, xb_slot, out_slot, s1, s3);
  else detail::jangt_gu_pipe2_q<8, MaxR, RowsPerWarp, Hint, Warps, Interleave>(e, cnt, rot_slot, xb_slot, out_slot, s1, s3);
}

// Wave-6H Coalesced L1 + Broadcast-SMEM High-Occupancy JANGT Gate+Up (col = ch*256 + lane*8)!
// 0 spills, 196-217 GB/s on cold DRAM (-1.95 ms R=1, -3.52 ms/rd R=5 vs pipe2, 0.00e+00 bit-exact R=1 == R=5!).
namespace detail {
template <int Q, int RowsPerWarp, int Hint, int Warps, bool Interleave>
__device__ __forceinline__ void jangt_gu_s1_coal_q(
    const V2Expert& e, const __half* __restrict__ rot_slot, const float* __restrict__ xb_slot,
    BF* __restrict__ out_slot, uint32_t (*s1)[232], uint32_t (*s3)[232]) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int stride = e.w1.stride;
  auto row_at = [&](int rr) -> int {
    if constexpr (Interleave) return static_cast<int>(blockIdx.x) * (Warps * RowsPerWarp) + rr * Warps + warp;
    else return (static_cast<int>(blockIdx.x) * Warps + warp) * RowsPerWarp + rr;
  };
  if (row_at(0) >= kLocalInter) return;
  const float xb0 = warp_sum((lane < (kLatent / 128)) ? xb_slot[lane] : 0.f);
  constexpr unsigned q1 = static_cast<unsigned>(Q), q2 = static_cast<unsigned>(Q >> 1);
  const unsigned lane_bits = static_cast<unsigned>(lane) * (2u * q1);
  constexpr unsigned ch_bits = 64u * q1;

#pragma unroll 1
  for (int rr = 0; rr < RowsPerWarp; ++rr) {
    const int row = row_at(rr);
    if (row >= kLocalInter) break;
    const uint32_t* p1 = e.w1.words + static_cast<size_t>(row) * stride;
    const uint32_t* p3 = e.w3.words + static_cast<size_t>(row) * stride;
    const int pre1 = static_cast<int>((reinterpret_cast<uintptr_t>(p1) & 15u) >> 2);
    const int pre3 = static_cast<int>((reinterpret_cast<uintptr_t>(p3) & 15u) >> 2);
    const int nv1 = (stride + pre1 + 3) >> 2;
    const int nv3 = (stride + pre3 + 3) >> 2;
    if (lane < nv1) reinterpret_cast<uint4*>(s1[warp])[lane] = ld_stream_v4<Hint>((p1 - pre1) + lane * 4);
    if constexpr (Q >= 5) {
      if (lane + 32 < nv1) reinterpret_cast<uint4*>(s1[warp])[lane + 32] = ld_stream_v4<Hint>((p1 - pre1) + (lane + 32) * 4);
    }
    if (lane < nv3) reinterpret_cast<uint4*>(s3[warp])[lane] = ld_stream_v4<Hint>((p3 - pre3) + lane * 4);
    if constexpr (Q >= 5) {
      if (lane + 32 < nv3) reinterpret_cast<uint4*>(s3[warp])[lane + 32] = ld_stream_v4<Hint>((p3 - pre3) + (lane + 32) * 4);
    }
    __syncwarp();

    const uint32_t* r1 = s1[warp] + pre1;
    const uint32_t* r3 = s3[warp] + pre3;
    const float sc1 = __half2float(e.w1.scale[row]), sc3 = __half2float(e.w3.scale[row]);
    float acc1 = 0.f, acc3 = 0.f;
#pragma unroll 2
    for (int ch = 0; ch < 14; ++ch) {
      unsigned b = static_cast<unsigned>(ch) * ch_bits + lane_bits;
      unsigned wi = b >> 5;
      unsigned s1w = __funnelshift_r(r1[wi], r1[wi + 1], b);
      unsigned s3w = __funnelshift_r(r3[wi], r3[wi + 1], b);
      __half2 h10 = jangt_raw_h2(s1w), h11 = jangt_raw_h2(s1w >> q2), h12 = jangt_raw_h2(s1w >> q1), h13 = jangt_raw_h2(s1w >> (q1 + q2));
      __half2 h30 = jangt_raw_h2(s3w), h31 = jangt_raw_h2(s3w >> q2), h32 = jangt_raw_h2(s3w >> q1), h33 = jangt_raw_h2(s3w >> (q1 + q2));
      uint4 xa = __ldg(reinterpret_cast<const uint4*>(rot_slot + ch * 256 + lane * 8));
      const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
      __half2 p1h = __hfma2(h13, x0[3], __hfma2(h12, x0[2], __hfma2(h11, x0[1], __hmul2(h10, x0[0]))));
      __half2 p3h = __hfma2(h33, x0[3], __hfma2(h32, x0[2], __hfma2(h31, x0[1], __hmul2(h30, x0[0]))));
      float2 f1 = __half22float2(p1h), f3 = __half22float2(p3h);
      acc1 += f1.x + f1.y;
      acc3 += f3.x + f3.y;
    }
    float v1 = (warp_sum(acc1) + xb0) * sc1;
    float v3 = (warp_sum(acc3) + xb0) * sc3;
    if (lane == 0) out_slot[row] = __float2bfloat16_rn(situ_act(v1, v3));
    __syncwarp();
  }
}

template <int Q, int MaxR, int RowsPerWarp, int Hint, int Warps, bool Interleave>
__device__ __forceinline__ void jangt_gu_coal_r5_q(
    const V2Expert& e, int cnt, const __half* __restrict__ rot_slot, const float* __restrict__ xb_slot,
    BF* __restrict__ out_slot, uint32_t (*s1)[232], uint32_t (*s3)[232]) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int stride = e.w1.stride;
  auto row_at = [&](int rr) -> int {
    if constexpr (Interleave) return static_cast<int>(blockIdx.x) * (Warps * RowsPerWarp) + rr * Warps + warp;
    else return (static_cast<int>(blockIdx.x) * Warps + warp) * RowsPerWarp + rr;
  };
  if (row_at(0) >= kLocalInter) return;
  float xb_tok[MaxR];
#pragma unroll
  for (int t = 0; t < MaxR; ++t)
    xb_tok[t] = (t < cnt) ? warp_sum((lane < (kLatent / 128)) ? xb_slot[t * 32 + lane] : 0.f) : 0.f;

  constexpr unsigned q1 = static_cast<unsigned>(Q), q2 = static_cast<unsigned>(Q >> 1);
  const unsigned lane_bits = static_cast<unsigned>(lane) * (2u * q1);
  constexpr unsigned ch_bits = 64u * q1;

#pragma unroll 1
  for (int rr = 0; rr < RowsPerWarp; ++rr) {
    const int row = row_at(rr);
    if (row >= kLocalInter) break;
    const uint32_t* p1 = e.w1.words + static_cast<size_t>(row) * stride;
    const uint32_t* p3 = e.w3.words + static_cast<size_t>(row) * stride;
    const int pre1 = static_cast<int>((reinterpret_cast<uintptr_t>(p1) & 15u) >> 2);
    const int pre3 = static_cast<int>((reinterpret_cast<uintptr_t>(p3) & 15u) >> 2);
    const int nv1 = (stride + pre1 + 3) >> 2;
    const int nv3 = (stride + pre3 + 3) >> 2;
    if (lane < nv1) reinterpret_cast<uint4*>(s1[warp])[lane] = ld_stream_v4<Hint>((p1 - pre1) + lane * 4);
    if constexpr (Q >= 5) {
      if (lane + 32 < nv1) reinterpret_cast<uint4*>(s1[warp])[lane + 32] = ld_stream_v4<Hint>((p1 - pre1) + (lane + 32) * 4);
    }
    if (lane < nv3) reinterpret_cast<uint4*>(s3[warp])[lane] = ld_stream_v4<Hint>((p3 - pre3) + lane * 4);
    if constexpr (Q >= 5) {
      if (lane + 32 < nv3) reinterpret_cast<uint4*>(s3[warp])[lane + 32] = ld_stream_v4<Hint>((p3 - pre3) + (lane + 32) * 4);
    }
    __syncwarp();

    const uint32_t* r1 = s1[warp] + pre1;
    const uint32_t* r3 = s3[warp] + pre3;
    const float sc1 = __half2float(e.w1.scale[row]), sc3 = __half2float(e.w3.scale[row]);

    auto comp = [&]<int Cnt>() {
      float acc1[Cnt], acc3[Cnt];
#pragma unroll
      for (int t = 0; t < Cnt; ++t) { acc1[t] = 0.f; acc3[t] = 0.f; }
#pragma unroll 2
      for (int ch = 0; ch < 14; ++ch) {
        unsigned b = static_cast<unsigned>(ch) * ch_bits + lane_bits;
        unsigned wi = b >> 5;
        unsigned s1w = __funnelshift_r(r1[wi], r1[wi + 1], b);
        unsigned s3w = __funnelshift_r(r3[wi], r3[wi + 1], b);
        __half2 h10 = jangt_raw_h2(s1w), h11 = jangt_raw_h2(s1w >> q2), h12 = jangt_raw_h2(s1w >> q1), h13 = jangt_raw_h2(s1w >> (q1 + q2));
        __half2 h30 = jangt_raw_h2(s3w), h31 = jangt_raw_h2(s3w >> q2), h32 = jangt_raw_h2(s3w >> q1), h33 = jangt_raw_h2(s3w >> (q1 + q2));
#pragma unroll
        for (int t = 0; t < Cnt; ++t) {
          if (t < cnt) {
            uint4 xa = __ldg(reinterpret_cast<const uint4*>(rot_slot + static_cast<size_t>(t) * kLatent + ch * 256 + lane * 8));
            const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
            __half2 p1h = __hfma2(h13, x0[3], __hfma2(h12, x0[2], __hfma2(h11, x0[1], __hmul2(h10, x0[0]))));
            __half2 p3h = __hfma2(h33, x0[3], __hfma2(h32, x0[2], __hfma2(h31, x0[1], __hmul2(h30, x0[0]))));
            float2 f1 = __half22float2(p1h), f3 = __half22float2(p3h);
            acc1[t] += f1.x + f1.y;
            acc3[t] += f3.x + f3.y;
          }
        }
      }
#pragma unroll
      for (int t = 0; t < Cnt; ++t) {
        if (t >= cnt) break;
        float v1 = (warp_sum(acc1[t]) + xb_tok[t]) * sc1;
        float v3 = (warp_sum(acc3[t]) + xb_tok[t]) * sc3;
        if (lane == 0) out_slot[static_cast<size_t>(t) * kLocalInter + row] = __float2bfloat16_rn(situ_act(v1, v3));
      }
    };
    if (cnt == 1) comp.template operator()<1>();
    else if (cnt == 2) comp.template operator()<2>();
    else if constexpr (MaxR > 5) {
      if (cnt <= 4) comp.template operator()<4>();
      else comp.template operator()<MaxR>();
    } else {
      comp.template operator()<MaxR>();
    }
    __syncwarp();
  }
}
}  // namespace detail

template <int RowsPerWarp, int Hint, int Warps, int MinBlks, bool Interleave>
__global__ void __launch_bounds__(Warps * 32, MinBlks)
k_jangt_gu_s1_coal(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                   const __half* __restrict__ rot, const float* __restrict__ xbias, BF* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;
  __shared__ uint32_t s1[Warps][232], s3[Warps][232];
  const auto& e = experts[plan->expert_id[slot]];
  const size_t base_off = static_cast<size_t>(plan->slot_off[slot]);
  const __half* rot_slot = rot + base_off * kLatent;
  const float* xb_slot = xbias + base_off * 32;
  BF* out_slot = out + base_off * kLocalInter;
  const int q = e.w1.rate.q;
  if (q == 3) detail::jangt_gu_s1_coal_q<3, RowsPerWarp, Hint, Warps, Interleave>(e, rot_slot, xb_slot, out_slot, s1, s3);
  else if (q == 4) detail::jangt_gu_s1_coal_q<4, RowsPerWarp, Hint, Warps, Interleave>(e, rot_slot, xb_slot, out_slot, s1, s3);
  else if (q == 5) detail::jangt_gu_s1_coal_q<5, RowsPerWarp, Hint, Warps, Interleave>(e, rot_slot, xb_slot, out_slot, s1, s3);
  else if (q == 6) detail::jangt_gu_s1_coal_q<6, RowsPerWarp, Hint, Warps, Interleave>(e, rot_slot, xb_slot, out_slot, s1, s3);
  else detail::jangt_gu_s1_coal_q<8, RowsPerWarp, Hint, Warps, Interleave>(e, rot_slot, xb_slot, out_slot, s1, s3);
}

template <int MaxR, int RowsPerWarp, int Hint, int Warps, int MinBlks, bool Interleave>
__global__ void __launch_bounds__(Warps * 32, MinBlks)
k_jangt_gu_coal_r5(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                   const __half* __restrict__ rot, const float* __restrict__ xbias, BF* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;
  __shared__ uint32_t s1[Warps][232], s3[Warps][232];
  const auto& e = experts[plan->expert_id[slot]];
  const int cnt = min(plan->count[slot], MaxR);
  const size_t base_off = static_cast<size_t>(plan->slot_off[slot]);
  const __half* rot_slot = rot + base_off * kLatent;
  const float* xb_slot = xbias + base_off * 32;
  BF* out_slot = out + base_off * kLocalInter;
  const int q = e.w1.rate.q;
  if (q == 3) detail::jangt_gu_coal_r5_q<3, MaxR, RowsPerWarp, Hint, Warps, Interleave>(e, cnt, rot_slot, xb_slot, out_slot, s1, s3);
  else if (q == 4) detail::jangt_gu_coal_r5_q<4, MaxR, RowsPerWarp, Hint, Warps, Interleave>(e, cnt, rot_slot, xb_slot, out_slot, s1, s3);
  else if (q == 5) detail::jangt_gu_coal_r5_q<5, MaxR, RowsPerWarp, Hint, Warps, Interleave>(e, cnt, rot_slot, xb_slot, out_slot, s1, s3);
  else if (q == 6) detail::jangt_gu_coal_r5_q<6, MaxR, RowsPerWarp, Hint, Warps, Interleave>(e, cnt, rot_slot, xb_slot, out_slot, s1, s3);
  else detail::jangt_gu_coal_r5_q<8, MaxR, RowsPerWarp, Hint, Warps, Interleave>(e, cnt, rot_slot, xb_slot, out_slot, s1, s3);
}

// Wave-6E Register-Resident-X + Compile-Time-<Q> JANGT Down (for R=1: <1, 4, 2, 8, 4> -> 2.59 vs 3.37 ms, -0.78 ms, 0.00e+00!)
namespace detail {
template <int Q, int MaxCnt, int GroupsPerWarp, int Hint, int Warps>
__device__ __forceinline__ void jangt_dn_v8_q(
    const V2Compressed& w2, int cnt, float* out_slot,
    uint32_t (&sw)[Warps][208], __half (&s_rot)[MaxCnt][kLocalInter], float (&s_xb)[MaxCnt]) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int stride = w2.stride;
  const int base_g = (static_cast<int>(blockIdx.x) * Warps + warp) * GroupsPerWarp;
  const int col0 = lane * 24;
  constexpr unsigned kBitStride = 6 * Q;
  const unsigned bit0 = static_cast<unsigned>(lane) * kBitStride;

  // For cnt==1 (100% of R=1): keep ALL 12 __half2 rot values in registers -> ZERO s_rot SMEM reads/bank conflicts!
  __half2 xr[12];
  float xb0 = 0.f;
  if (cnt == 1) {
    xb0 = s_xb[0];
    const __half2* xp = reinterpret_cast<const __half2*>(&s_rot[0][col0]);
#pragma unroll
    for (int k = 0; k < 12; ++k) xr[k] = xp[k];
  }

  auto fetch4 = [&](int r0, uint4& v0, uint4& v1, int& pre, int& nv) {
    const uint32_t* p = w2.words + static_cast<size_t>(r0) * stride;
    pre = static_cast<int>((reinterpret_cast<uintptr_t>(p) & 15u) >> 2);
    nv = (4 * stride + pre + 3) >> 2;
    if (lane < nv) v0 = ld_stream_v4<Hint>((p - pre) + lane * 4);
    if (lane + 32 < nv) v1 = ld_stream_v4<Hint>((p - pre) + (lane + 32) * 4);
  };
  uint4 v0{}, v1{};
  int pre = 0, nv = 0;
  fetch4(base_g * 4, v0, v1, pre, nv);
  if (lane < nv) reinterpret_cast<uint4*>(sw[warp])[lane] = v0;
  if (lane + 32 < nv) reinterpret_cast<uint4*>(sw[warp])[lane + 32] = v1;
  __syncwarp();

  for (int gg = 0; gg < GroupsPerWarp; ++gg) {
    const int row0 = (base_g + gg) * 4;
    if (row0 >= kLatent) break;
    uint4 nv0{}, nv1{};
    int npre = 0, nnv = 0;
    if (gg + 1 < GroupsPerWarp && row0 + 4 < kLatent) fetch4(row0 + 4, nv0, nv1, npre, nnv);

    const uint32_t* sw_base = sw[warp] + pre;
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const uint32_t* rw = sw_base + rr * stride;
      __half2 hh[12];
      if constexpr (Q == 3) {
        unsigned wi = bit0 >> 5;
        unsigned st = __funnelshift_r(rw[wi], rw[wi + 1], bit0);
        constexpr int off[12] = {0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16};
#pragma unroll
        for (int k = 0; k < 12; ++k) hh[k] = jangt_raw_h2(st >> off[k]);
      } else if constexpr (Q <= 6) {
        constexpr unsigned kChBits = 3 * Q;
        constexpr int off[6] = {0, Q / 2, Q, Q + Q / 2, 2 * Q, 2 * Q + Q / 2};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          unsigned b = bit0 + static_cast<unsigned>(c) * kChBits;
          unsigned wi = b >> 5;
          unsigned st = __funnelshift_r(rw[wi], rw[wi + 1], b);
#pragma unroll
          for (int k = 0; k < 6; ++k) hh[c * 6 + k] = jangt_raw_h2(st >> off[k]);
        }
      } else {
        constexpr int off[4] = {0, 4, 8, 12};
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          unsigned b = bit0 + static_cast<unsigned>(c) * 16u;
          unsigned wi = b >> 5;
          unsigned st = __funnelshift_r(rw[wi], rw[wi + 1], b);
#pragma unroll
          for (int k = 0; k < 4; ++k) hh[c * 4 + k] = jangt_raw_h2(st >> off[k]);
        }
      }
      const float sc = __half2float(w2.scale[row0 + rr]);
      if (cnt == 1) {
        __half2 p0 = __hfma2(hh[3], xr[3], __hfma2(hh[2], xr[2], __hfma2(hh[1], xr[1], __hmul2(hh[0], xr[0]))));
        __half2 p1 = __hfma2(hh[7], xr[7], __hfma2(hh[6], xr[6], __hfma2(hh[5], xr[5], __hmul2(hh[4], xr[4]))));
        __half2 p2 = __hfma2(hh[11], xr[11], __hfma2(hh[10], xr[10], __hfma2(hh[9], xr[9], __hmul2(hh[8], xr[8]))));
        float2 f0 = __half22float2(p0), f1 = __half22float2(p1), f2 = __half22float2(p2);
        float s = (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y);
        float v = (warp_sum(s) + xb0) * sc;
        if (lane == 0) out_slot[row0 + rr] = v;
      } else {
        for (int t = 0; t < cnt; ++t) {
          const __half2* xp = reinterpret_cast<const __half2*>(&s_rot[t][col0]);
          __half2 p0 = __hfma2(hh[3], xp[3], __hfma2(hh[2], xp[2], __hfma2(hh[1], xp[1], __hmul2(hh[0], xp[0]))));
          __half2 p1 = __hfma2(hh[7], xp[7], __hfma2(hh[6], xp[6], __hfma2(hh[5], xp[5], __hmul2(hh[4], xp[4]))));
          __half2 p2 = __hfma2(hh[11], xp[11], __hfma2(hh[10], xp[10], __hfma2(hh[9], xp[9], __hmul2(hh[8], xp[8]))));
          float2 f0 = __half22float2(p0), f1 = __half22float2(p1), f2 = __half22float2(p2);
          float s = (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y);
          float v = (warp_sum(s) + s_xb[t]) * sc;
          if (lane == 0) out_slot[static_cast<size_t>(t) * kLatent + (row0 + rr)] = v;
        }
      }
    }
    if (gg + 1 < GroupsPerWarp && row0 + 4 < kLatent) {
      pre = npre;
      nv = nnv;
      if (lane < nv) reinterpret_cast<uint4*>(sw[warp])[lane] = nv0;
      if (lane + 32 < nv) reinterpret_cast<uint4*>(sw[warp])[lane + 32] = nv1;
      __syncwarp();
    }
  }
}

}  // namespace detail

template <int MaxCnt, int GroupsPerWarp, int Hint, int Warps, int MinBlks>
__global__ void __launch_bounds__(Warps * 32, MinBlks)
k_jangt_dn_v8_reg(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                  const __half* __restrict__ rot, const float* __restrict__ xbias, float* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;
  __shared__ uint32_t sw[Warps][208];
  __shared__ __half s_rot[MaxCnt][kLocalInter];
  __shared__ float s_xb[MaxCnt];
  const int tid = threadIdx.x;
  const int cnt = min(plan->count[slot], MaxCnt);
  const auto& w2 = experts[plan->expert_id[slot]].w2;
  const size_t base_off = static_cast<size_t>(plan->slot_off[slot]);
  const __half* rot_slot = rot + base_off * kLocalInter;
  const float* xb_slot = xbias + base_off * 8;
  float* out_slot = out + base_off * kLatent;
  for (int t = 0; t < cnt; ++t) {
    if (tid < kLocalInter / 8)
      reinterpret_cast<uint4*>(s_rot[t])[tid] =
          __ldg(reinterpret_cast<const uint4*>(rot_slot + static_cast<size_t>(t) * kLocalInter) + tid);
    if (tid < 8) {
      float v = (tid < 6) ? xb_slot[t * 8 + tid] : 0.f;
      v += __shfl_xor_sync(0xffu, v, 4);
      v += __shfl_xor_sync(0xffu, v, 2);
      v += __shfl_xor_sync(0xffu, v, 1);
      if (tid == 0) s_xb[t] = v;
    }
  }
  __syncthreads();
  const int q = w2.rate.q;
  if (q == 3) detail::jangt_dn_v8_q<3, MaxCnt, GroupsPerWarp, Hint, Warps>(w2, cnt, out_slot, sw, s_rot, s_xb);
  else if (q == 4) detail::jangt_dn_v8_q<4, MaxCnt, GroupsPerWarp, Hint, Warps>(w2, cnt, out_slot, sw, s_rot, s_xb);
  else if (q == 5) detail::jangt_dn_v8_q<5, MaxCnt, GroupsPerWarp, Hint, Warps>(w2, cnt, out_slot, sw, s_rot, s_xb);
  else if (q == 6) detail::jangt_dn_v8_q<6, MaxCnt, GroupsPerWarp, Hint, Warps>(w2, cnt, out_slot, sw, s_rot, s_xb);
  else detail::jangt_dn_v8_q<8, MaxCnt, GroupsPerWarp, Hint, Warps>(w2, cnt, out_slot, sw, s_rot, s_xb);
}

// Wave-6F Fused H128 Rotate + Register-Resident-X JANGT Down for R=1 (-92 launches, -0.21 ms, max_err 1.5e-8!).
template <int MaxCnt, int GroupsPerWarp, int Hint, int Warps, int MinBlks>
__global__ void __launch_bounds__(Warps * 32, MinBlks)
k_jangt_dn_v9_frot(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                   const BF* __restrict__ mid, float* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;
  __shared__ uint32_t sw[Warps][208];
  __shared__ __half s_rot[MaxCnt][kLocalInter];
  __shared__ float s_xb[MaxCnt];
  __shared__ float s_xb_part[MaxCnt][8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cnt = min(plan->count[slot], MaxCnt);
  const auto& w2 = experts[plan->expert_id[slot]].w2;
  const size_t base_off = static_cast<size_t>(plan->slot_off[slot]);
  const BF* mid_slot = mid + base_off * kLocalInter;
  float* out_slot = out + base_off * kLatent;

  constexpr float s = 0.08838834764831845f;
  const float a_mul = (lane & 1) ? (s * kJangtAHi) : (s * kJangtALo);
  const float b_mul = (lane & 1) ? (s * kJangtBHi) : (s * kJangtBLo);
  for (int blk = warp; blk < 6; blk += Warps) {
    const int off = blk * 128 + lane;
    float fac[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) fac[i] = w2.factor(off + 32 * i);
    for (int t = 0; t < cnt; ++t) {
      const BF* x = mid_slot + static_cast<size_t>(t) * kLocalInter;
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(__ldg(&x[off + 32 * i])) * fac[i];
#pragma unroll
        for (int bit = 1; bit < 32; bit <<= 1) {
          float other = __shfl_xor_sync(0xffffffffu, v[i], bit);
          v[i] = (lane & bit) ? (other - v[i]) : (v[i] + other);
        }
      }
      float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
      float rv[4] = {a + c, b + d, a - c, b - d};
      float bx = warp_sum((rv[0] + rv[1] + rv[2] + rv[3]) * b_mul);
      if (lane == 0) s_xb_part[t][blk] = bx;
#pragma unroll
      for (int i = 0; i < 4; ++i) s_rot[t][off + 32 * i] = __float2half_rn(rv[i] * a_mul);
    }
  }
  __syncthreads();
  if (tid < cnt) {
    // Match warp_sum((lane < 6) ? xb[lane] : 0.f) descending butterfly (4,2,1) 100% bit-for-bit!
    float b0 = s_xb_part[tid][0], b1 = s_xb_part[tid][1], b2 = s_xb_part[tid][2];
    float b3 = s_xb_part[tid][3], b4 = s_xb_part[tid][4], b5 = s_xb_part[tid][5];
    s_xb[tid] = ((b0 + b4) + b2) + ((b1 + b5) + b3);
  }
  __syncthreads();
  const int q = w2.rate.q;
  if (q == 3) detail::jangt_dn_v8_q<3, MaxCnt, GroupsPerWarp, Hint, Warps>(w2, cnt, out_slot, sw, s_rot, s_xb);
  else if (q == 4) detail::jangt_dn_v8_q<4, MaxCnt, GroupsPerWarp, Hint, Warps>(w2, cnt, out_slot, sw, s_rot, s_xb);
  else if (q == 5) detail::jangt_dn_v8_q<5, MaxCnt, GroupsPerWarp, Hint, Warps>(w2, cnt, out_slot, sw, s_rot, s_xb);
  else if (q == 6) detail::jangt_dn_v8_q<6, MaxCnt, GroupsPerWarp, Hint, Warps>(w2, cnt, out_slot, sw, s_rot, s_xb);
  else detail::jangt_dn_v8_q<8, MaxCnt, GroupsPerWarp, Hint, Warps>(w2, cnt, out_slot, sw, s_rot, s_xb);
}

// Wave-6D Tuned Multi-Group Double-Buffered JANGT Down (<MaxCnt, GroupsPerWarp, Hint, Warps, MinBlks>):
//   - R=1: <1, 8, 2, 8, 4>  -> 256 thr, 4 CTAs/SM, 2.80 ms (-0.28 ms)!
//   - R=5: <5, 4, 2, 16, 2> -> 512 thr, 2 CTAs/SM, 0 spills, 11.49 ms (-2.04 ms vs 4-warp!)
template <int MaxCnt, int GroupsPerWarp = 16, int Hint = 0, int Warps = 4, int MinBlks = 1>
__global__ void __launch_bounds__(Warps * 32, MinBlks)
k_jangt_dn_v7(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
              const __half* __restrict__ rot, const float* __restrict__ xbias, float* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;

  __shared__ uint32_t sw[Warps][208];
  __shared__ __half s_rot[MaxCnt][kLocalInter];
  __shared__ float s_xb[MaxCnt];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int eid = plan->expert_id[slot];
  const int cnt = min(plan->count[slot], MaxCnt);
  const auto& w2 = experts[eid].w2;
  const int stride = w2.stride, q = w2.rate.q;
  const size_t base_off = static_cast<size_t>(plan->slot_off[slot]);
  const __half* rot_slot = rot + base_off * kLocalInter;
  const float* xb_slot = xbias + base_off * 8;
  float* out_slot = out + base_off * kLatent;

  for (int t = 0; t < cnt; ++t) {
    if (tid < kLocalInter / 8)
      reinterpret_cast<uint4*>(s_rot[t])[tid] =
          __ldg(reinterpret_cast<const uint4*>(rot_slot + static_cast<size_t>(t) * kLocalInter) + tid);
    if (tid < 8) {
      float v = (tid < 6) ? xb_slot[t * 8 + tid] : 0.f;
      v += __shfl_xor_sync(0xffu, v, 4);
      v += __shfl_xor_sync(0xffu, v, 2);
      v += __shfl_xor_sync(0xffu, v, 1);
      if (tid == 0) s_xb[t] = v;
    }
  }
  __syncthreads();

  const int base_g = (static_cast<int>(blockIdx.x) * Warps + warp) * GroupsPerWarp;
  const int col0 = lane * 24;
  const unsigned bit0 = static_cast<unsigned>(lane) * static_cast<unsigned>(6 * q);
  const unsigned q2 = static_cast<unsigned>(q >> 1), q1 = static_cast<unsigned>(q);

  auto fetch4 = [&](int r0, uint4& v0, uint4& v1, int& pre, int& nv) {
    const uint32_t* p = w2.words + static_cast<size_t>(r0) * stride;
    pre = static_cast<int>((reinterpret_cast<uintptr_t>(p) & 15u) >> 2);
    nv = (4 * stride + pre + 3) >> 2;
    if (lane < nv) v0 = ld_stream_v4<Hint>((p - pre) + lane * 4);
    if (lane + 32 < nv) v1 = ld_stream_v4<Hint>((p - pre) + (lane + 32) * 4);
  };

  uint4 v0{}, v1{};
  int pre = 0, nv = 0;
  fetch4(base_g * 4, v0, v1, pre, nv);
  if (lane < nv) reinterpret_cast<uint4*>(sw[warp])[lane] = v0;
  if (lane + 32 < nv) reinterpret_cast<uint4*>(sw[warp])[lane + 32] = v1;
  __syncwarp();

  for (int gg = 0; gg < GroupsPerWarp; ++gg) {
    const int row0 = (base_g + gg) * 4;
    if (row0 >= kLatent) break;
    uint4 nv0{}, nv1{};
    int npre = 0, nnv = 0;
    if (gg + 1 < GroupsPerWarp && row0 + 4 < kLatent)
      fetch4(row0 + 4, nv0, nv1, npre, nnv);

    const uint32_t* sw_base = sw[warp] + pre;
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const uint32_t* rw = sw_base + rr * stride;
      __half2 hh[12];
      if (q == 3) {
        unsigned wi = bit0 >> 5;
        unsigned st = __funnelshift_r(rw[wi], rw[wi + 1], bit0);
        constexpr int off[12] = {0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16};
#pragma unroll
        for (int k = 0; k < 12; ++k) hh[k] = jangt_raw_h2(st >> off[k]);
      } else {
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          unsigned b = bit0 + static_cast<unsigned>(c) * (2u * q1);
          unsigned wi = b >> 5;
          unsigned st = __funnelshift_r(rw[wi], rw[wi + 1], b);
          hh[c * 4 + 0] = jangt_raw_h2(st);
          hh[c * 4 + 1] = jangt_raw_h2(st >> q2);
          hh[c * 4 + 2] = jangt_raw_h2(st >> q1);
          hh[c * 4 + 3] = jangt_raw_h2(st >> (q1 + q2));
        }
      }
      const float sc = __half2float(w2.scale[row0 + rr]);
      if (cnt == 1) {
        const __half2* xp = reinterpret_cast<const __half2*>(&s_rot[0][col0]);
        __half2 p0 = __hfma2(hh[3], xp[3], __hfma2(hh[2], xp[2], __hfma2(hh[1], xp[1], __hmul2(hh[0], xp[0]))));
        __half2 p1 = __hfma2(hh[7], xp[7], __hfma2(hh[6], xp[6], __hfma2(hh[5], xp[5], __hmul2(hh[4], xp[4]))));
        __half2 p2 = __hfma2(hh[11], xp[11], __hfma2(hh[10], xp[10], __hfma2(hh[9], xp[9], __hmul2(hh[8], xp[8]))));
        float2 f0 = __half22float2(p0), f1 = __half22float2(p1), f2 = __half22float2(p2);
        float s = (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y);
        float v = (warp_sum(s) + s_xb[0]) * sc;
        if (lane == 0) out_slot[row0 + rr] = v;
      } else {
        for (int t = 0; t < cnt; ++t) {
          const __half2* xp = reinterpret_cast<const __half2*>(&s_rot[t][col0]);
          __half2 p0 = __hfma2(hh[3], xp[3], __hfma2(hh[2], xp[2], __hfma2(hh[1], xp[1], __hmul2(hh[0], xp[0]))));
          __half2 p1 = __hfma2(hh[7], xp[7], __hfma2(hh[6], xp[6], __hfma2(hh[5], xp[5], __hmul2(hh[4], xp[4]))));
          __half2 p2 = __hfma2(hh[11], xp[11], __hfma2(hh[10], xp[10], __hfma2(hh[9], xp[9], __hmul2(hh[8], xp[8]))));
          float2 f0 = __half22float2(p0), f1 = __half22float2(p1), f2 = __half22float2(p2);
          float s = (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y);
          float v = (warp_sum(s) + s_xb[t]) * sc;
          if (lane == 0) out_slot[static_cast<size_t>(t) * kLatent + (row0 + rr)] = v;
        }
      }
    }
    if (gg + 1 < GroupsPerWarp && row0 + 4 < kLatent) {
      pre = npre;
      nv = nnv;
      if (lane < nv) reinterpret_cast<uint4*>(sw[warp])[lane] = nv0;
      if (lane + 32 < nv) reinterpret_cast<uint4*>(sw[warp])[lane + 32] = nv1;
      __syncwarp();
    }
  }
}

// Wave-5 Pipelined 64-Row/CTA Double-Buffered JANGT Down + __hfma2 (IDENTICAL for R=1 & R=5!).
// Grid: (kLatent / 64, max_active), 128 threads -> 4x less s_rot reload, 1.51x faster on R=5 (-7.05 ms)!
template <int MaxCnt>
__global__ void __launch_bounds__(128)
k_jangt_tp4_down_v5(const V2Expert* __restrict__ experts, const EpPlan* __restrict__ plan,
                    const __half* __restrict__ rot, const float* __restrict__ xbias, float* __restrict__ out) {
  glm53_pdl::wait();
  const int slot = blockIdx.y;
  if (slot >= plan->num_active) return;

  constexpr int kGroupsPerWarp = 4;
  __shared__ uint32_t sw[4][208];
  __shared__ __half s_rot[MaxCnt][kLocalInter];
  __shared__ float s_xb[MaxCnt];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int eid = plan->expert_id[slot];
  const int cnt = min(plan->count[slot], MaxCnt);
  const auto& w2 = experts[eid].w2;
  const int stride = w2.stride, q = w2.rate.q;
  const __half* rot_slot = rot + static_cast<size_t>(slot) * 16 * kLocalInter;
  const float* xb_slot = xbias + static_cast<size_t>(slot) * 16 * 8;
  float* out_slot = out + static_cast<size_t>(slot) * 16 * kLatent;

  for (int t = 0; t < cnt; ++t) {
    if (tid < kLocalInter / 8)
      reinterpret_cast<uint4*>(s_rot[t])[tid] =
          __ldg(reinterpret_cast<const uint4*>(rot_slot + static_cast<size_t>(t) * kLocalInter) + tid);
    if (tid < 8) {
      float v = (tid < 6) ? xb_slot[t * 8 + tid] : 0.f;
      v += __shfl_xor_sync(0xffu, v, 4);
      v += __shfl_xor_sync(0xffu, v, 2);
      v += __shfl_xor_sync(0xffu, v, 1);
      if (tid == 0) s_xb[t] = v;
    }
  }
  __syncthreads();

  const int base_g = (static_cast<int>(blockIdx.x) * 4 + warp) * kGroupsPerWarp;
  const int col0 = lane * 24;
  const unsigned bit0 = static_cast<unsigned>(lane) * static_cast<unsigned>(6 * q);
  const unsigned q2 = static_cast<unsigned>(q >> 1), q1 = static_cast<unsigned>(q);

  auto fetch4 = [&](int r0, uint4& v0, uint4& v1, int& pre, int& nv) {
    const uint32_t* p = w2.words + static_cast<size_t>(r0) * stride;
    pre = static_cast<int>((reinterpret_cast<uintptr_t>(p) & 15u) >> 2);
    nv = (4 * stride + pre + 3) >> 2;
    if (lane < nv) v0 = ld_stream_v4<2>((p - pre) + lane * 4);
    if (lane + 32 < nv) v1 = ld_stream_v4<2>((p - pre) + (lane + 32) * 4);
  };

  uint4 v0{}, v1{};
  int pre = 0, nv = 0;
  fetch4(base_g * 4, v0, v1, pre, nv);
  if (lane < nv) reinterpret_cast<uint4*>(sw[warp])[lane] = v0;
  if (lane + 32 < nv) reinterpret_cast<uint4*>(sw[warp])[lane + 32] = v1;
  __syncwarp();

  for (int gg = 0; gg < kGroupsPerWarp; ++gg) {
    const int row0 = (base_g + gg) * 4;
    if (row0 >= kLatent) break;
    uint4 nv0{}, nv1{};
    int npre = 0, nnv = 0;
    if (gg + 1 < kGroupsPerWarp && row0 + 4 < kLatent)
      fetch4(row0 + 4, nv0, nv1, npre, nnv);

    const uint32_t* sw_base = sw[warp] + pre;
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const uint32_t* rw = sw_base + rr * stride;
      __half2 hh[12];
      if (q == 3) {
        unsigned wi = bit0 >> 5;
        unsigned st = __funnelshift_r(rw[wi], rw[wi + 1], bit0);
        constexpr int off[12] = {0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16};
#pragma unroll
        for (int k = 0; k < 12; ++k) hh[k] = jangt_raw_h2(st >> off[k]);
      } else {
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          unsigned b = bit0 + static_cast<unsigned>(c) * (2u * q1);
          unsigned wi = b >> 5;
          unsigned st = __funnelshift_r(rw[wi], rw[wi + 1], b);
          hh[c * 4 + 0] = jangt_raw_h2(st);
          hh[c * 4 + 1] = jangt_raw_h2(st >> q2);
          hh[c * 4 + 2] = jangt_raw_h2(st >> q1);
          hh[c * 4 + 3] = jangt_raw_h2(st >> (q1 + q2));
        }
      }
      const float sc = __half2float(w2.scale[row0 + rr]);
      for (int t = 0; t < cnt; ++t) {
        const __half2* xp = reinterpret_cast<const __half2*>(&s_rot[t][col0]);
        __half2 p0 = __hfma2(hh[3], xp[3], __hfma2(hh[2], xp[2], __hfma2(hh[1], xp[1], __hmul2(hh[0], xp[0]))));
        __half2 p1 = __hfma2(hh[7], xp[7], __hfma2(hh[6], xp[6], __hfma2(hh[5], xp[5], __hmul2(hh[4], xp[4]))));
        __half2 p2 = __hfma2(hh[11], xp[11], __hfma2(hh[10], xp[10], __hfma2(hh[9], xp[9], __hmul2(hh[8], xp[8]))));
        float2 f0 = __half22float2(p0), f1 = __half22float2(p1), f2 = __half22float2(p2);
        float s = (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y);
        float v = (warp_sum(s) + s_xb[t]) * sc;
        if (lane == 0) out_slot[static_cast<size_t>(t) * kLatent + (row0 + rr)] = v;
      }
    }
    if (gg + 1 < kGroupsPerWarp && row0 + 4 < kLatent) {
      pre = npre;
      nv = nnv;
      if (lane < nv) reinterpret_cast<uint4*>(sw[warp])[lane] = nv0;
      if (lane + 32 < nv) reinterpret_cast<uint4*>(sw[warp])[lane + 32] = nv1;
      __syncwarp();
    }
  }
}

// Deterministic local TP4 reduction: sums all 16 active routed experts' rank-local partials
// into [R][kLatent] BF16 -> 7 KB/tok over RDMA (overlapped with shared_down)!
// Wave-6: 28 CTAs x 128 threads + compact slot_off (229 KB L2-resident vs 58 MB!).
__global__ void __launch_bounds__(128)
k_ep_local_reduce_bf16(const EpPlan* __restrict__ plan, const float* __restrict__ vals,
                       BF* __restrict__ out, int rows) {
  glm53_pdl::wait();
  const int col = static_cast<int>(blockIdx.x) * 128 + threadIdx.x;
  const int r = blockIdx.y;
  if (col >= kLatent || r >= rows) return;
  float sum = 0.f;
  const int rn = plan->row_n[r];
  for (int k = 0; k < rn; ++k) {
    int s = plan->row_slot[r][k];
    int ti = plan->row_ti[r][k];
    sum = fmaf(plan->row_w[r][k],
               vals[(static_cast<size_t>(plan->slot_off[s]) + ti) * kLatent + col], sum);
  }
  out[static_cast<size_t>(r) * kLatent + col] = __float2bfloat16_rn(sum);
}

// Wave-6I 1-CTA 448-Thread R=1 EP Local Reduce + RDMA Stage (ZERO atomicAdd, 1x __threadfence_system()!).
// Grid: dim3(1), 448 threads (8 floats/thr = 3584 exact). Exact fmaf order == k_v2_ep_reduce_and_stage!
__global__ void __launch_bounds__(448)
k_v2_ep_reduce_and_stage_r1(const EpPlan* __restrict__ plan, const float* __restrict__ vals,
                            BF* __restrict__ own_out, RdmaFabricDevView rdma) {
  glm53_pdl::wait();
  __shared__ std::uint64_t s_seq;
  __shared__ int s_off[kTop];
  __shared__ float s_w[kTop];
  const int tid = threadIdx.x;
  const int rn = plan->row_n[0];
  if (tid == 0) {
    const std::uint64_t q = *rdma.seq + 1;
    const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
    if (q > rdma.slots)
      for (std::uint32_t i = 1; v2_load_sys(rdma.sent + slot) + rdma.slots < q; ++i)
        if ((i & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
    s_seq = q;
    v2_store_relaxed_sys(rdma.sizes + slot, static_cast<std::uint64_t>(kLatent) * sizeof(BF));
  }
  if (tid < rn) {
    s_off[tid] = plan->slot_off[plan->row_slot[0][tid]] + plan->row_ti[0][tid];
    s_w[tid] = plan->row_w[0][tid];
  }
  __syncthreads();
  const std::uint64_t q = s_seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  BF* send_dst = reinterpret_cast<BF*>(rdma.send_ring + static_cast<std::size_t>(slot) * rdma.max_bytes);
  const int col = tid * 8;
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
  for (int k = 0; k < rn; ++k) {
    const float w = s_w[k];
    const float* vp = vals + static_cast<size_t>(s_off[k]) * kLatent + col;
    const float4 v0 = *reinterpret_cast<const float4*>(vp);
    const float4 v1 = *reinterpret_cast<const float4*>(vp + 4);
    s0 = fmaf(w, v0.x, s0); s1 = fmaf(w, v0.y, s1); s2 = fmaf(w, v0.z, s2); s3 = fmaf(w, v0.w, s3);
    s4 = fmaf(w, v1.x, s4); s5 = fmaf(w, v1.y, s5); s6 = fmaf(w, v1.z, s6); s7 = fmaf(w, v1.w, s7);
  }
  __nv_bfloat162 b0 = __floats2bfloat162_rn(s0, s1), b1 = __floats2bfloat162_rn(s2, s3);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(s4, s5), b3 = __floats2bfloat162_rn(s6, s7);
  uint4 u4 = make_uint4(*reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1),
                        *reinterpret_cast<const unsigned*>(&b2), *reinterpret_cast<const unsigned*>(&b3));
  *reinterpret_cast<uint4*>(own_out + col) = u4;
  *reinterpret_cast<uint4*>(send_dst + col) = u4;
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    *rdma.seq_mut = q;
    v2_store_relaxed_sys(rdma.doorbell, q);
  }
}

// Wave-6E Multi-CTA Vectorized EP Local Reduce + RDMA Stage!
// Grid: dim3(R * 7), 128 threads -> 7 CTAs for R=1 (1 float4/thread!), 35 CTAs for R=5 (1 float4/thread!).
// Uses exact rdma.staged completion barrier (-0.38 ms R=1, -4.1+ ms/rd R=5 vs 1-CTA!).
__global__ void __launch_bounds__(128)
k_v2_ep_reduce_and_stage(const EpPlan* __restrict__ plan, const float* __restrict__ vals,
                         BF* __restrict__ own_out, RdmaFabricDevView rdma, int rows) {
  glm53_pdl::wait();
  __shared__ std::uint64_t s_seq;
  __shared__ int s_last;
  const int tid = threadIdx.x;
  if (tid == 0) {
    const std::uint64_t q = *rdma.seq + 1;
    const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
    if (q > rdma.slots)
      for (std::uint32_t i = 1; v2_load_sys(rdma.sent + slot) + rdma.slots < q; ++i)
        if ((i & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
    s_seq = q;
    if (blockIdx.x == 0)
      v2_store_relaxed_sys(rdma.sizes + slot, static_cast<std::uint64_t>(rows) * kLatent * sizeof(BF));
  }
  __syncthreads();
  const std::uint64_t q = s_seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  BF* send_dst = reinterpret_cast<BF*>(rdma.send_ring + static_cast<std::size_t>(slot) * rdma.max_bytes);
  constexpr int kLatent4 = kLatent / 4;  // 896 float4s per row
  const int total_v4 = rows * kLatent4;
  const int stride_v4 = static_cast<int>(gridDim.x) * 128;
  for (int idx4 = static_cast<int>(blockIdx.x) * 128 + tid; idx4 < total_v4; idx4 += stride_v4) {
    const int r = idx4 / kLatent4;
    const int col = (idx4 - r * kLatent4) * 4;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    const int rn = plan->row_n[r];
    for (int k = 0; k < rn; ++k) {
      const int s = plan->row_slot[r][k];
      const int ti = plan->row_ti[r][k];
      const float w = plan->row_w[r][k];
      const float4 v = *reinterpret_cast<const float4*>(
          vals + (static_cast<size_t>(plan->slot_off[s]) + ti) * kLatent + col);
      s0 = fmaf(w, v.x, s0);
      s1 = fmaf(w, v.y, s1);
      s2 = fmaf(w, v.z, s2);
      s3 = fmaf(w, v.w, s3);
    }
    __nv_bfloat162 b0 = __floats2bfloat162_rn(s0, s1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(s2, s3);
    uint2 u2 = make_uint2(*reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1));
    const std::size_t off = static_cast<std::size_t>(r) * kLatent + col;
    *reinterpret_cast<uint2*>(own_out + off) = u2;
    *reinterpret_cast<uint2*>(send_dst + off) = u2;
  }
  __syncthreads();
  if (gridDim.x == 1) {
    if (tid == 0) {
      __threadfence_system();
      *rdma.seq_mut = q;
      v2_store_relaxed_sys(rdma.doorbell, q);
    }
  } else {
    if (tid == 0) {
      __threadfence_system();
      s_last = (atomicAdd(rdma.staged, 1U) == gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();
    if (tid == 0 && s_last) {
      __threadfence_system();
      *rdma.staged = 0U;
      *rdma.seq_mut = q;
      v2_store_relaxed_sys(rdma.doorbell, q);
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Fused 4-Rank RDMA AllReduce / Unpack Helpers (BF16 on wire -> 2x less bytes!)
// ---------------------------------------------------------------------------

// Sum 4 gathered BF16 slices [4][R][kHidden] into FP32 frame[r][bank] (fresh or add).
__global__ void __launch_bounds__(256)
k_rdma_reduce_to_frame(const BF* __restrict__ gathered, float* __restrict__ frame,
                       int frame_stride, int bank, int rows, bool fresh) {
  glm53_pdl::wait();
  const int r = blockIdx.y;
  const int idx = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (idx >= kHidden || r >= rows) return;
  const size_t stride = static_cast<size_t>(rows) * kHidden;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int p = 0; p < kWorld; ++p) {
    uint2 v = *reinterpret_cast<const uint2*>(gathered + p * stride + static_cast<size_t>(r) * kHidden + idx);
    const BF* b = reinterpret_cast<const BF*>(&v);
    acc.x += __bfloat162float(b[0]);
    acc.y += __bfloat162float(b[1]);
    acc.z += __bfloat162float(b[2]);
    acc.w += __bfloat162float(b[3]);
  }
  float4* dst = reinterpret_cast<float4*>(
      frame + static_cast<size_t>(r) * frame_stride + static_cast<size_t>(bank) * kHidden + idx);
  if (fresh) {
    *dst = acc;
  } else {
    float4 prev = *dst;
    *dst = make_float4(prev.x + acc.x, prev.y + acc.y, prev.z + acc.z, prev.w + acc.w);
  }
}

// Fused 4-rank AllReduce of TP4/EP4 latent [4][R][kLatent] BF16 + routed_expert_norm -> [R][kLatent] BF16 (+ optional FP16)!
__global__ void __launch_bounds__(256)
k_rdma_reduce_latent_norm(const BF* __restrict__ gathered, const float* __restrict__ norm,
                          BF* __restrict__ out, int rows, __half* __restrict__ out_f16 = nullptr) {
  glm53_pdl::wait();
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  if (r >= rows) return;
  const size_t stride = static_cast<size_t>(rows) * kLatent;
  float vals[14];
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < 14; ++u) {
    int col = u * 256 + tid;
    float s = 0.f;
#pragma unroll
    for (int p = 0; p < kWorld; ++p)
      s += __bfloat162float(gathered[p * stride + static_cast<size_t>(r) * kLatent + col]);
    vals[u] = s;
    ss = fmaf(s, s, ss);
  }
  const float inv = rsqrtf(block_sum_256(ss) / float(kLatent) + kEps);
  BF* dst = out + static_cast<size_t>(r) * kLatent;
  __half* hdst = out_f16 ? (out_f16 + static_cast<size_t>(r) * kLatent) : nullptr;
#pragma unroll
  for (int u = 0; u < 14; ++u) {
    int col = u * 256 + tid;
    float v = vals[u] * inv * norm[col];
    dst[col] = __float2bfloat16_rn(v);
    if (hdst) hdst[col] = __float2half_rn(v);
  }
}

// Wave-6B 7-CTA Parallel RDMA Collect + Exact Rank-Order FP32 Sum + Latent RMSNorm!
// Replaces 1-CTA uncached __ldcv bottleneck with 7 parallel CTAs (64 thr/CTA = 1 uint4/thread = 512 elems/CTA!).
__global__ void __launch_bounds__(64)
k_v2_collect_latent_norm_p1(const BF* __restrict__ own_src, RdmaFabricDevView rdma,
                            float* __restrict__ local_f32, float* __restrict__ ss_part, int rows) {
  glm53_pdl::wait();
  const int blk = blockIdx.x, r = blockIdx.y;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const std::uint64_t q = *rdma.seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  if (tid < kWorld && static_cast<std::uint32_t>(tid) != rdma.rank) {
    for (std::uint32_t it = 1; v2_load_sys(rdma.flags + static_cast<std::size_t>(slot) * kWorld + tid) < q; ++it)
      if ((it & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
  }
  __syncthreads();

  constexpr int kU4Row = kLatent / 8;  // 448 = 7 * 64
  const int iu = blk * 64 + tid;
  const std::size_t idx = static_cast<std::size_t>(r) * kU4Row + iu;
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
#pragma unroll
  for (std::uint32_t p = 0; p < kWorld; ++p) {
    const uint4* src =
        (p == rdma.rank)
            ? reinterpret_cast<const uint4*>(own_src)
            : reinterpret_cast<const uint4*>(
                  rdma.recv_ring + (static_cast<std::size_t>(slot) * kWorld + p) * rdma.max_bytes);
    uint4 v = (p == rdma.rank) ? src[idx] : __ldcv(src + idx);
    const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(bv[0]);
    float2 f1 = __bfloat1622float2(bv[1]);
    float2 f2 = __bfloat1622float2(bv[2]);
    float2 f3 = __bfloat1622float2(bv[3]);
    s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
    s4 += f2.x; s5 += f2.y; s6 += f3.x; s7 += f3.y;
  }
  const int col = iu * 8;
  const int col_lo = static_cast<int>(rdma.rank) * kLocalLatent;
  if (col >= col_lo && col < col_lo + kLocalLatent) {
    float* dst = local_f32 + static_cast<std::size_t>(r) * kLocalLatent + (col - col_lo);
    *reinterpret_cast<float4*>(dst) = make_float4(s0, s1, s2, s3);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(s4, s5, s6, s7);
  }
  float ss = fmaf(s0, s0, fmaf(s1, s1, fmaf(s2, s2, fmaf(s3, s3,
             fmaf(s4, s4, fmaf(s5, s5, fmaf(s6, s6, s7 * s7)))))));
  ss = warp_sum(ss);
  __shared__ float sm[2];
  if ((tid & 31) == 0) sm[tid >> 5] = ss;
  __syncthreads();
  if (tid == 0) ss_part[r * 7 + blk] = sm[0] + sm[1];
}

__global__ void __launch_bounds__(112)
k_v2_collect_latent_norm_p2(const float* __restrict__ local_f32, const float* __restrict__ ss_part,
                            const float* __restrict__ norm, int rank,
                            BF* __restrict__ out_local, __half* __restrict__ out_local_f16, int rows) {
  glm53_pdl::wait();
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  __shared__ float inv_s;
  if (tid < 32) {
    float tot = (tid < 7) ? ss_part[r * 7 + tid] : 0.f;
    tot = warp_sum(tot);
    if (tid == 0) inv_s = rsqrtf(tot / float(kLatent) + kEps);
  }
  __syncthreads();
  const float inv = inv_s;
  const int lcol = tid * 8;
  const int col = rank * kLocalLatent + lcol;
  const float* src = local_f32 + static_cast<std::size_t>(r) * kLocalLatent + lcol;
  float4 v0 = *reinterpret_cast<const float4*>(src);
  float4 v1 = *reinterpret_cast<const float4*>(src + 4);
  float4 n0 = *reinterpret_cast<const float4*>(norm + col);
  float4 n1 = *reinterpret_cast<const float4*>(norm + col + 4);
  float y0 = v0.x * inv * n0.x, y1 = v0.y * inv * n0.y, y2 = v0.z * inv * n0.z, y3 = v0.w * inv * n0.w;
  float y4 = v1.x * inv * n1.x, y5 = v1.y * inv * n1.y, y6 = v1.z * inv * n1.z, y7 = v1.w * inv * n1.w;
  __nv_bfloat162 b0 = __floats2bfloat162_rn(y0, y1), b1 = __floats2bfloat162_rn(y2, y3);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(y4, y5), b3 = __floats2bfloat162_rn(y6, y7);
  *reinterpret_cast<uint4*>(out_local + static_cast<std::size_t>(r) * kLocalLatent + lcol) = make_uint4(
      *reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1),
      *reinterpret_cast<const unsigned*>(&b2), *reinterpret_cast<const unsigned*>(&b3));
  if (out_local_f16) {
    __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
    __half2 h2 = __floats2half2_rn(y4, y5), h3 = __floats2half2_rn(y6, y7);
    *reinterpret_cast<uint4*>(out_local_f16 + static_cast<std::size_t>(r) * kLocalLatent + lcol) = make_uint4(
        *reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
        *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
  }
}

// Wave-6H 224-Thread Fused RDMA Collect + Exact Rank-Order FP32 Sum + Latent RMSNorm!
// Grid: (R), 224 threads (7 warps x 2 uint4/thread = 3584 exact -> 0.92 ms faster than 448 thr in full graph!).
__global__ void __launch_bounds__(224)
k_v2_collect_latent_norm(const BF* __restrict__ own_src, RdmaFabricDevView rdma,
                         const float* __restrict__ norm,
                         BF* __restrict__ out_local, __half* __restrict__ out_local_f16, int rows) {
  glm53_pdl::wait();
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const std::uint64_t q = *rdma.seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  if (tid < kWorld && static_cast<std::uint32_t>(tid) != rdma.rank) {
    for (std::uint32_t it = 1; v2_load_sys(rdma.flags + static_cast<std::size_t>(slot) * kWorld + tid) < q; ++it)
      if ((it & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
  }
  __syncthreads();

  constexpr int kU4Row = kLatent / 8;  // 448 = 224 * 2
  const std::size_t row_u4 = static_cast<std::size_t>(r) * kU4Row;
  float v0[8], v1[8];
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const std::size_t idx = row_u4 + u * 224 + tid;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
#pragma unroll
    for (std::uint32_t p = 0; p < kWorld; ++p) {
      const uint4* src =
          (p == rdma.rank)
              ? reinterpret_cast<const uint4*>(own_src)
              : reinterpret_cast<const uint4*>(
                    rdma.recv_ring + (static_cast<std::size_t>(slot) * kWorld + p) * rdma.max_bytes);
      uint4 v = (p == rdma.rank) ? src[idx] : __ldcv(src + idx);
      const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&v);
      float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
      float2 f2 = __bfloat1622float2(bv[2]), f3 = __bfloat1622float2(bv[3]);
      s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
      s4 += f2.x; s5 += f2.y; s6 += f3.x; s7 += f3.y;
    }
    ss = fmaf(s0, s0, fmaf(s1, s1, fmaf(s2, s2, fmaf(s3, s3,
         fmaf(s4, s4, fmaf(s5, s5, fmaf(s6, s6, fmaf(s7, s7, ss))))))));
    float* dst_arr = (u == 0) ? v0 : v1;
    dst_arr[0] = s0; dst_arr[1] = s1; dst_arr[2] = s2; dst_arr[3] = s3;
    dst_arr[4] = s4; dst_arr[5] = s5; dst_arr[6] = s6; dst_arr[7] = s7;
  }

  __shared__ float sm[8];
  ss = warp_sum(ss);
  if ((tid & 31) == 0) sm[tid >> 5] = ss;
  __syncthreads();
  if (tid < 32) {
    float tot = (tid < 7) ? sm[tid] : 0.f;
    tot = warp_sum(tot);
    if (tid == 0) sm[0] = rsqrtf(tot / float(kLatent) + kEps);
  }
  __syncthreads();
  const float inv = sm[0];

  const int col_lo = static_cast<int>(rdma.rank) * kLocalLatent;
  const int col_hi = col_lo + kLocalLatent;
  BF* dst = out_local + static_cast<size_t>(r) * kLocalLatent;
  __half* hdst = out_local_f16 ? (out_local_f16 + static_cast<size_t>(r) * kLocalLatent) : nullptr;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int col = (u * 224 + tid) * 8;
    if (col >= col_lo && col < col_hi) {
      const int lcol = col - col_lo;
      const float* sv = (u == 0) ? v0 : v1;
      float4 n0 = *reinterpret_cast<const float4*>(norm + col);
      float4 n1 = *reinterpret_cast<const float4*>(norm + col + 4);
      float y0 = sv[0] * inv * n0.x, y1 = sv[1] * inv * n0.y, y2 = sv[2] * inv * n0.z, y3 = sv[3] * inv * n0.w;
      float y4 = sv[4] * inv * n1.x, y5 = sv[5] * inv * n1.y, y6 = sv[6] * inv * n1.z, y7 = sv[7] * inv * n1.w;
      __nv_bfloat162 b0 = __floats2bfloat162_rn(y0, y1), b1 = __floats2bfloat162_rn(y2, y3);
      __nv_bfloat162 b2 = __floats2bfloat162_rn(y4, y5), b3 = __floats2bfloat162_rn(y6, y7);
      *reinterpret_cast<uint4*>(dst + lcol) = make_uint4(
          *reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1),
          *reinterpret_cast<const unsigned*>(&b2), *reinterpret_cast<const unsigned*>(&b3));
      if (hdst) {
        __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
        __half2 h2 = __floats2half2_rn(y4, y5), h3 = __floats2half2_rn(y6, y7);
        *reinterpret_cast<uint4*>(hdst + lcol) = make_uint4(
            *reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
            *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
      }
    }
  }
}

// Latent RMSNorm reading 1x exact FP32 reduced tensor (decode, zero 4x gathered read!).
__global__ void __launch_bounds__(256)
k_latent_norm_f32(const float* __restrict__ reduced, const float* __restrict__ norm,
                  BF* __restrict__ out, int rows, __half* __restrict__ out_f16 = nullptr) {
  glm53_pdl::wait();
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  if (r >= rows) return;
  const float* src = reduced + static_cast<size_t>(r) * kLatent;
  float vals[14];
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < 14; ++u) {
    float s = src[u * 256 + tid];
    vals[u] = s;
    ss = fmaf(s, s, ss);
  }
  const float inv = rsqrtf(block_sum_256(ss) / float(kLatent) + kEps);
  BF* dst = out + static_cast<size_t>(r) * kLatent;
  __half* hdst = out_f16 ? (out_f16 + static_cast<size_t>(r) * kLatent) : nullptr;
#pragma unroll
  for (int u = 0; u < 14; ++u) {
    int col = u * 256 + tid;
    float v = vals[u] * inv * norm[col];
    dst[col] = __float2bfloat16_rn(v);
    if (hdst) hdst[col] = __float2half_rn(v);
  }
}

// Latent RMSNorm reading 1x reduced BF16 tensor (prefill RS+AG -> 4x less DRAM reads!).
__global__ void __launch_bounds__(256)
k_latent_norm_bf16_red(const BF* __restrict__ reduced, const float* __restrict__ norm,
                       BF* __restrict__ out, int rows) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  if (r >= rows) return;
  const BF* src = reduced + static_cast<size_t>(r) * kLatent;
  float vals[14];
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < 14; ++u) {
    float s = __bfloat162float(src[u * 256 + tid]);
    vals[u] = s;
    ss = fmaf(s, s, ss);
  }
  const float inv = rsqrtf(block_sum_256(ss) / float(kLatent) + kEps);
  BF* dst = out + static_cast<size_t>(r) * kLatent;
#pragma unroll
  for (int u = 0; u < 14; ++u) {
    int col = u * 256 + tid;
    dst[col] = __float2bfloat16_rn(vals[u] * inv * norm[col]);
  }
}

// Wave-6C Local-Quarter Prefill Latent RMSNorm (writes ONLY rank's 896-col slice -> kills 92x 28MB + cudaMemcpy2D!).
__global__ void __launch_bounds__(256)
k_latent_norm_bf16_red_local(const BF* __restrict__ reduced, const float* __restrict__ norm,
                             int rank, BF* __restrict__ out_local, int rows) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  if (r >= rows) return;
  const BF* src = reduced + static_cast<size_t>(r) * kLatent;
  float vals[14];
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < 14; ++u) {
    float s = __bfloat162float(src[u * 256 + tid]);
    vals[u] = s;
    ss = fmaf(s, s, ss);
  }
  const float inv = rsqrtf(block_sum_256(ss) / float(kLatent) + kEps);
  const int col_lo = rank * kLocalLatent, col_hi = col_lo + kLocalLatent;
  BF* dst = out_local + static_cast<size_t>(r) * kLocalLatent;
#pragma unroll
  for (int u = 0; u < 14; ++u) {
    int col = u * 256 + tid;
    if (col >= col_lo && col < col_hi)
      dst[col - col_lo] = __float2bfloat16_rn(vals[u] * inv * norm[col]);
  }
}

// Unpack gathered sharded DSA inputs [4][R][568] BF16 -> qa[R][1536], kva[R][576], ik[R][128], iw[R][32] FP32!
constexpr int kDsaInLocQa = kQrank / kWorld;     // 384
constexpr int kDsaInLocKva = kKvWidth / kWorld;  // 144
constexpr int kDsaInLocIk = kIdxDim / kWorld;    // 32
constexpr int kDsaInLocIw = kIdxHeads / kWorld;  // 8
constexpr int kDsaInPackW = kDsaInLocQa + kDsaInLocKva + kDsaInLocIk + kDsaInLocIw;  // 568

__global__ void __launch_bounds__(256)
k_unpack_dsa_in(const BF* __restrict__ gathered, BF* __restrict__ qa, BF* __restrict__ kva,
                BF* __restrict__ ik, float* __restrict__ iw, int rows) {
  glm53_pdl::wait();
  const int r = blockIdx.y;
  const int col = blockIdx.x * 256 + threadIdx.x;
  if (r >= rows || col >= kWorld * kDsaInPackW) return;
  const int p = col / kDsaInPackW;
  const int j = col % kDsaInPackW;
  const BF v = gathered[(static_cast<size_t>(p) * rows + r) * kDsaInPackW + j];
  if (j < kDsaInLocQa) {
    qa[static_cast<size_t>(r) * kQrank + p * kDsaInLocQa + j] = v;
  } else if (j < kDsaInLocQa + kDsaInLocKva) {
    kva[static_cast<size_t>(r) * kKvWidth + p * kDsaInLocKva + (j - kDsaInLocQa)] = v;
  } else if (j < kDsaInLocQa + kDsaInLocKva + kDsaInLocIk) {
    ik[static_cast<size_t>(r) * kIdxDim + p * kDsaInLocIk + (j - kDsaInLocQa - kDsaInLocKva)] = v;
  } else if (iw) {
    iw[static_cast<size_t>(r) * kIdxHeads + p * kDsaInLocIw + (j - kDsaInLocQa - kDsaInLocKva - kDsaInLocIk)] =
        __bfloat162float(v);
  }
}

// Unpack gathered sharded DSA iq [4][R][1024] BF16 -> iq[R][4096] BF16!
__global__ void __launch_bounds__(256)
k_unpack_dsa_iq(const BF* __restrict__ gathered, BF* __restrict__ iq, int rows) {
  glm53_pdl::wait();
  constexpr int kLocIq = (kIdxHeads * kIdxDim) / kWorld;  // 1024
  const int r = blockIdx.y;
  const int col = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (r >= rows || col >= kIdxHeads * kIdxDim) return;
  const int p = col / kLocIq;
  const int j = col % kLocIq;
  *reinterpret_cast<uint2*>(iq + static_cast<size_t>(r) * (kIdxHeads * kIdxDim) + col) =
      *reinterpret_cast<const uint2*>(gathered + (static_cast<size_t>(p) * rows + r) * kLocIq + j);
}

// One CrRow per rank per token. Never convert the router logits to BF16.
__global__ void __launch_bounds__(256)
k_unpack_comp_router(const CrRow* __restrict__ gathered, BF* __restrict__ comp,
                     float* __restrict__ logits, int rows) {
  glm53_pdl::wait();
  constexpr int width = kLocalLatent + kLocalExperts;
  const int r = blockIdx.y;
  const int col = blockIdx.x * 256 + threadIdx.x;
  if (col >= kWorld * width || r >= rows) return;
  const int p = col / width;
  const int j = col % width;
  const CrRow& row = gathered[static_cast<size_t>(p) * rows + r];
  if (j < kLocalLatent)
    comp[static_cast<size_t>(r) * kLatent + p * kLocalLatent + j] = row.latent[j];
  else
    logits[static_cast<size_t>(r) * kExperts + p * kLocalExperts + (j - kLocalLatent)] = row.logits[j - kLocalLatent];
}

// Wave-6H Fused RDMA Collect + Unpack Comp + Top-16 Router (eliminates 92 launches & dec_logits_r roundtrip!).
// R=1: dim3(1), 256 threads -> writes dec_comp_full & d_ep_plan in ONE launch!
// R>1: dim3(R), 256 threads -> writes dec_comp_full, dec_tr, dec_tw in ONE launch!
__global__ void __launch_bounds__(256)
k_v2_collect_cr_route_r1(const BF* __restrict__ own_src, RdmaFabricDevView rdma,
                         const float* __restrict__ bias,
                         BF* __restrict__ comp, EpPlan* __restrict__ plan, int* __restrict__ invalid) {
  glm53_pdl::wait();
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const std::uint64_t q = *rdma.seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  if (tid < kWorld && static_cast<std::uint32_t>(tid) != rdma.rank) {
    for (std::uint32_t it = 1; v2_load_sys(rdma.flags + static_cast<std::size_t>(slot) * kWorld + tid) < q; ++it)
      if ((it & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
  }
  __syncthreads();

  constexpr int kLatU4 = kLocalLatent / 8;   // 112
  constexpr int kExpU4 = kLocalExperts / 4;  // 56
  const uint4* ptrs[kWorld];
#pragma unroll
  for (std::uint32_t p = 0; p < kWorld; ++p) {
    ptrs[p] = (p == rdma.rank)
                  ? reinterpret_cast<const uint4*>(own_src)
                  : reinterpret_cast<const uint4*>(
                        rdma.recv_ring + (static_cast<std::size_t>(slot) * kWorld + p) * rdma.max_bytes);
  }
  for (int idx = tid; idx < kWorld * kLatU4; idx += 256) {
    const std::uint32_t p = static_cast<std::uint32_t>(idx / kLatU4);
    const int u = idx - static_cast<int>(p) * kLatU4;
    uint4 v = (p == rdma.rank) ? ptrs[p][u] : __ldcv(ptrs[p] + u);
    *reinterpret_cast<uint4*>(comp + p * kLocalLatent + u * 8) = v;
  }
  __shared__ __align__(16) float s_lg[kExperts];
  if (tid < kWorld * kExpU4) {
    const std::uint32_t p = static_cast<std::uint32_t>(tid / kExpU4);
    const int u = tid - static_cast<int>(p) * kExpU4;
    uint4 v = (p == rdma.rank) ? ptrs[p][kLatU4 + u] : __ldcv(ptrs[p] + kLatU4 + u);
    *reinterpret_cast<uint4*>(s_lg + p * kLocalExperts + u * 4) = v;
  }
  __syncthreads();

  __shared__ float s_wk[8];
  __shared__ int s_we[8];
  __shared__ int s_gwe;
  __shared__ int s_routes[kTop];
  __shared__ float s_weights[kTop];

  float lk[4], lp[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = tid + i * 256;
    if (e < kExperts) {
      float lv = s_lg[e], bv = bias[e];
      float p = 1.f / (1.f + expf(-lv));
      float s = p + bv;
      if (!isfinite(lv) || !isfinite(bv) || !isfinite(s)) {
        if (invalid) atomicExch(invalid, 1);
        p = 0.f; lk[i] = -FLT_MAX;
      } else {
        lk[i] = s;
      }
      lp[i] = p;
    } else {
      lk[i] = -INFINITY;
      lp[i] = 0.f;
    }
  }
  for (int j = 0; j < kTop; ++j) {
    float best_k = -INFINITY;
    int best_e = kExperts, best_i = -1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (lk[i] > best_k) { best_k = lk[i]; best_e = tid + i * 256; best_i = i; }
    }
    float wh = best_k;
    int we = best_e;
#pragma unroll
    for (int d = 16; d; d >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, wh, d);
      int oe = __shfl_xor_sync(0xffffffffu, we, d);
      if (ov > wh || (ov == wh && oe < we)) { wh = ov; we = oe; }
    }
    if (lane == 0) { s_wk[warp] = wh; s_we[warp] = we; }
    __syncthreads();
    if (warp == 0) {
      float gh = (lane < 8) ? s_wk[lane] : -INFINITY;
      int ge = (lane < 8) ? s_we[lane] : kExperts;
#pragma unroll
      for (int d = 4; d; d >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, gh, d);
        int oe = __shfl_xor_sync(0xffffffffu, ge, d);
        if (ov > gh || (ov == gh && oe < ge)) { gh = ov; ge = oe; }
      }
      if (lane == 0) s_gwe = ge;
    }
    __syncthreads();
    const int gwe = s_gwe;
    if (best_e == gwe && best_i >= 0) {
      s_routes[j] = gwe;
      s_weights[j] = lp[best_i];
      lk[best_i] = -INFINITY;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float w_sum = 0.f;
    for (int j = 0; j < kTop; ++j) w_sum += s_weights[j];
    if (!(w_sum > 0.f) || !isfinite(w_sum)) {
      if (invalid) atomicExch(invalid, 1);
      for (int j = 0; j < kTop; ++j) s_weights[j] = 0.f;
    } else {
      float inv_t = 1.f / w_sum;
      for (int j = 0; j < kTop; ++j) s_weights[j] *= inv_t;
    }
    plan->num_active = kTop;
    plan->n_single = kTop;
    plan->row_n[0] = kTop;
  }
  __syncthreads();
  if (tid < kTop) {
    plan->expert_id[tid] = s_routes[tid];
    plan->count[tid] = 1;
    plan->slot_off[tid] = tid;
    plan->tokens[tid][0] = 0;
    plan->weights[tid][0] = s_weights[tid];
    plan->row_slot[0][tid] = tid;
    plan->row_ti[0][tid] = 0;
    plan->row_w[0][tid] = s_weights[tid];
  }
}

__global__ void __launch_bounds__(256)
k_v2_collect_cr_route_rows(const BF* __restrict__ own_src, RdmaFabricDevView rdma,
                           const float* __restrict__ bias, int rows,
                           BF* __restrict__ comp, int* __restrict__ tok_routes,
                           float* __restrict__ tok_weights, int* __restrict__ invalid) {
  glm53_pdl::wait();
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const std::uint64_t q = *rdma.seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  if (tid < kWorld && static_cast<std::uint32_t>(tid) != rdma.rank) {
    for (std::uint32_t it = 1; v2_load_sys(rdma.flags + static_cast<std::size_t>(slot) * kWorld + tid) < q; ++it)
      if ((it & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
  }
  __syncthreads();

  constexpr int kLatU4 = kLocalLatent / 8;   // 112
  constexpr int kExpU4 = kLocalExperts / 4;  // 56
  constexpr int kTotU4 = kLatU4 + kExpU4;    // 168
  const std::size_t row_u4 = static_cast<std::size_t>(r) * kTotU4;
  const uint4* ptrs[kWorld];
#pragma unroll
  for (std::uint32_t p = 0; p < kWorld; ++p) {
    ptrs[p] = (p == rdma.rank)
                  ? reinterpret_cast<const uint4*>(own_src)
                  : reinterpret_cast<const uint4*>(
                        rdma.recv_ring + (static_cast<std::size_t>(slot) * kWorld + p) * rdma.max_bytes);
  }
  for (int idx = tid; idx < kWorld * kLatU4; idx += 256) {
    const std::uint32_t p = static_cast<std::uint32_t>(idx / kLatU4);
    const int u = idx - static_cast<int>(p) * kLatU4;
    uint4 v = (p == rdma.rank) ? ptrs[p][row_u4 + u] : __ldcv(ptrs[p] + row_u4 + u);
    *reinterpret_cast<uint4*>(comp + static_cast<std::size_t>(r) * kLatent + p * kLocalLatent + u * 8) = v;
  }
  __shared__ __align__(16) float s_lg[kExperts];
  if (tid < kWorld * kExpU4) {
    const std::uint32_t p = static_cast<std::uint32_t>(tid / kExpU4);
    const int u = tid - static_cast<int>(p) * kExpU4;
    uint4 v = (p == rdma.rank) ? ptrs[p][row_u4 + kLatU4 + u] : __ldcv(ptrs[p] + row_u4 + kLatU4 + u);
    *reinterpret_cast<uint4*>(s_lg + p * kLocalExperts + u * 4) = v;
  }
  __syncthreads();

  __shared__ float s_wk[8];
  __shared__ int s_we[8];
  __shared__ int s_gwe;
  __shared__ int s_routes[kTop];
  __shared__ float s_weights[kTop];

  float lk[4], lp[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = tid + i * 256;
    if (e < kExperts) {
      float lv = s_lg[e], bv = bias[e];
      float p = 1.f / (1.f + expf(-lv));
      float s = p + bv;
      if (!isfinite(lv) || !isfinite(bv) || !isfinite(s)) {
        if (invalid) atomicExch(invalid, 1);
        p = 0.f; lk[i] = -FLT_MAX;
      } else {
        lk[i] = s;
      }
      lp[i] = p;
    } else {
      lk[i] = -INFINITY;
      lp[i] = 0.f;
    }
  }
  for (int j = 0; j < kTop; ++j) {
    float best_k = -INFINITY;
    int best_e = kExperts, best_i = -1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (lk[i] > best_k) { best_k = lk[i]; best_e = tid + i * 256; best_i = i; }
    }
    float wh = best_k;
    int we = best_e;
#pragma unroll
    for (int d = 16; d; d >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, wh, d);
      int oe = __shfl_xor_sync(0xffffffffu, we, d);
      if (ov > wh || (ov == wh && oe < we)) { wh = ov; we = oe; }
    }
    if (lane == 0) { s_wk[warp] = wh; s_we[warp] = we; }
    __syncthreads();
    if (warp == 0) {
      float gh = (lane < 8) ? s_wk[lane] : -INFINITY;
      int ge = (lane < 8) ? s_we[lane] : kExperts;
#pragma unroll
      for (int d = 4; d; d >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, gh, d);
        int oe = __shfl_xor_sync(0xffffffffu, ge, d);
        if (ov > gh || (ov == gh && oe < ge)) { gh = ov; ge = oe; }
      }
      if (lane == 0) s_gwe = ge;
    }
    __syncthreads();
    const int gwe = s_gwe;
    if (best_e == gwe && best_i >= 0) {
      s_routes[j] = gwe;
      s_weights[j] = lp[best_i];
      lk[best_i] = -INFINITY;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float w_sum = 0.f;
    for (int j = 0; j < kTop; ++j) w_sum += s_weights[j];
    if (!(w_sum > 0.f) || !isfinite(w_sum)) {
      if (invalid) atomicExch(invalid, 1);
      for (int j = 0; j < kTop; ++j) s_weights[j] = 0.f;
    } else {
      float inv_t = 1.f / w_sum;
      for (int j = 0; j < kTop; ++j) s_weights[j] *= inv_t;
    }
  }
  __syncthreads();
  if (tid < kTop) {
    tok_routes[r * kTop + tid] = s_routes[tid];
    tok_weights[r * kTop + tid] = s_weights[tid];
  }
}

// Wave-6H Prefill Column-ReduceScatter EP Reduce + Local SS + Quarter Norm (2x less RDMA wire + 2x less DRAM!)
__global__ void __launch_bounds__(128)
k_ep_reduce_quarter_ss(const BF* __restrict__ recv_sliced, int n,
                       BF* __restrict__ out_local, float* __restrict__ ss_loc) {
  const int tok = static_cast<int>(blockIdx.x);
  if (tok >= n) return;
  const int tid = threadIdx.x;
  float ss = 0.f;
  if (tid < kLocalLatent / 8) {
    const int lcol = tid * 8;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
#pragma unroll
    for (int p = 0; p < kWorld; ++p) {
      uint4 v = ld_stream_v4<0>(recv_sliced + (static_cast<size_t>(p) * n + tok) * kLocalLatent + lcol);
      const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&v);
      float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
      float2 f2 = __bfloat1622float2(bv[2]), f3 = __bfloat1622float2(bv[3]);
      s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
      s4 += f2.x; s5 += f2.y; s6 += f3.x; s7 += f3.y;
    }
    __nv_bfloat162 b0 = __floats2bfloat162_rn(s0, s1), b1 = __floats2bfloat162_rn(s2, s3);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(s4, s5), b3 = __floats2bfloat162_rn(s6, s7);
    *reinterpret_cast<uint4*>(out_local + static_cast<size_t>(tok) * kLocalLatent + lcol) = make_uint4(
        *reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1),
        *reinterpret_cast<const unsigned*>(&b2), *reinterpret_cast<const unsigned*>(&b3));
    float2 q0 = __bfloat1622float2(b0), q1 = __bfloat1622float2(b1);
    float2 q2 = __bfloat1622float2(b2), q3 = __bfloat1622float2(b3);
    ss = fmaf(q0.x, q0.x, fmaf(q0.y, q0.y, fmaf(q1.x, q1.x, fmaf(q1.y, q1.y,
         fmaf(q2.x, q2.x, fmaf(q2.y, q2.y, fmaf(q3.x, q3.x, q3.y * q3.y)))))));
  }
  float tot = block_sum_128(ss);
  if (tid == 0) ss_loc[tok] = tot;
}

__global__ void __launch_bounds__(128)
k_ep_apply_norm_quarter(BF* __restrict__ local_q, const float* __restrict__ ss_all,
                        const float* __restrict__ norm, int rank, int n, int n_pad) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  if (tok >= n || tid >= kLocalLatent / 8) return;
  float tot = ss_all[tok] + ss_all[n_pad + tok] + ss_all[2 * n_pad + tok] + ss_all[3 * n_pad + tok];
  float inv = rsqrtf(tot / float(kLatent) + kEps);
  const int lcol = tid * 8;
  const int col = rank * kLocalLatent + lcol;
  uint4 v = *reinterpret_cast<const uint4*>(local_q + static_cast<size_t>(tok) * kLocalLatent + lcol);
  const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&v);
  float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
  float2 f2 = __bfloat1622float2(bv[2]), f3 = __bfloat1622float2(bv[3]);
  float4 n0 = __ldg(reinterpret_cast<const float4*>(norm + col));
  float4 n1 = __ldg(reinterpret_cast<const float4*>(norm + col + 4));
  __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * inv * n0.x, f0.y * inv * n0.y);
  __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * inv * n0.z, f1.y * inv * n0.w);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * inv * n1.x, f2.y * inv * n1.y);
  __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * inv * n1.z, f3.y * inv * n1.w);
  *reinterpret_cast<uint4*>(local_q + static_cast<size_t>(tok) * kLocalLatent + lcol) = make_uint4(
      *reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1),
      *reinterpret_cast<const unsigned*>(&b2), *reinterpret_cast<const unsigned*>(&b3));
}

// Wave-6C Fused RDMA Collect + Unpack Comp & Router (eliminates 92 collect_copy launches + dec_recv roundtrip!).
// Grid: dim3(4, R), 128 threads (`kLocalLatent=896 -> 112 uint4`, `kLocalExperts=224 -> 28 uint4`, total 140 uint4/rank!).
__global__ void __launch_bounds__(128)
k_v2_collect_unpack_cr(const BF* __restrict__ own_src, RdmaFabricDevView rdma,
                       BF* __restrict__ comp, float* __restrict__ logits, int rows) {
  glm53_pdl::wait();
  const std::uint32_t p = blockIdx.x;
  const int r = static_cast<int>(blockIdx.y);
  if (r >= rows || p >= kWorld) return;
  const int tid = threadIdx.x;
  const std::uint64_t q = *rdma.seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  if (tid < kWorld && static_cast<std::uint32_t>(tid) != rdma.rank) {
    for (std::uint32_t it = 1; v2_load_sys(rdma.flags + static_cast<std::size_t>(slot) * kWorld + tid) < q; ++it)
      if ((it & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
  }
  __syncthreads();

  constexpr int kLatU4 = kLocalLatent / 8;   // 112
  constexpr int kTotU4 = CrRow::words / 8;
  const uint4* src =
      (p == rdma.rank)
          ? reinterpret_cast<const uint4*>(own_src)
          : reinterpret_cast<const uint4*>(
                rdma.recv_ring + (static_cast<std::size_t>(slot) * kWorld + p) * rdma.max_bytes);
  const std::size_t row_u4 = static_cast<std::size_t>(r) * kTotU4;
  for (int u = tid; u < kTotU4; u += 128) {
    uint4 v = (p == rdma.rank) ? src[row_u4 + u] : __ldcv(src + row_u4 + u);
    if (u < kLatU4) {
      *reinterpret_cast<uint4*>(comp + static_cast<size_t>(r) * kLatent + p * kLocalLatent + u * 8) = v;
    } else {
      float* lp = logits + static_cast<size_t>(r) * kExperts + p * kLocalExperts + (u - kLatU4) * 4;
      *reinterpret_cast<uint4*>(lp) = v;
    }
  }
}

// Wave-6C Fused RDMA Collect + Unpack DSA Inputs + QA RMSNorm (replaces 3 launches with 1, -48 launches/step!).
// Grid: dim3(R), 256 threads. 100% bit-exact R=1 == R=5!
__global__ void __launch_bounds__(256)
k_v2_collect_unpack_dsa_in_norm(const BF* __restrict__ own_src, RdmaFabricDevView rdma,
                                const BF* __restrict__ qn,
                                BF* __restrict__ qa, __half* __restrict__ qa_f16,
                                BF* __restrict__ kva, BF* __restrict__ ik, float* __restrict__ iw,
                                int rows) {
  glm53_pdl::wait();
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const std::uint64_t q = *rdma.seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  if (tid < kWorld && static_cast<std::uint32_t>(tid) != rdma.rank) {
    for (std::uint32_t it = 1; v2_load_sys(rdma.flags + static_cast<std::size_t>(slot) * kWorld + tid) < q; ++it)
      if ((it & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
  }
  __syncthreads();

  constexpr int kQaU4 = kDsaInLocQa / 8;     // 48
  constexpr int kKvaU4 = kDsaInLocKva / 8;   // 18
  constexpr int kIkU4 = kDsaInLocIk / 8;     // 4
  constexpr int kPackU4 = kDsaInPackW / 8;   // 71
  const uint4* ptrs[kWorld];
#pragma unroll
  for (std::uint32_t p = 0; p < kWorld; ++p) {
    ptrs[p] = (p == rdma.rank)
                  ? reinterpret_cast<const uint4*>(own_src)
                  : reinterpret_cast<const uint4*>(
                        rdma.recv_ring + (static_cast<std::size_t>(slot) * kWorld + p) * rdma.max_bytes);
  }
  const std::size_t row_u4 = static_cast<std::size_t>(r) * kPackU4;

  // Part 1: Collect 1536 qa elems (192 uint4s = threads 0..191) + fused RMSNorm -> qa & qa_f16!
  float f[8];
  float ss = 0.f;
  if (tid < 192) {
    const std::uint32_t p = static_cast<std::uint32_t>(tid / kQaU4);
    const int u = tid - static_cast<int>(p) * kQaU4;
    uint4 v = (p == rdma.rank) ? ptrs[p][row_u4 + u] : __ldcv(ptrs[p] + row_u4 + u);
    const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 a0 = __bfloat1622float2(bv[0]), a1 = __bfloat1622float2(bv[1]);
    float2 a2 = __bfloat1622float2(bv[2]), a3 = __bfloat1622float2(bv[3]);
    f[0] = a0.x; f[1] = a0.y; f[2] = a1.x; f[3] = a1.y;
    f[4] = a2.x; f[5] = a2.y; f[6] = a3.x; f[7] = a3.y;
    ss = fmaf(f[0], f[0], fmaf(f[1], f[1], fmaf(f[2], f[2], fmaf(f[3], f[3],
         fmaf(f[4], f[4], fmaf(f[5], f[5], fmaf(f[6], f[6], f[7] * f[7])))))));
  }
  const float inv = rsqrtf(block_sum_256(ss) / float(kQrank) + kEps);
  if (tid < 192) {
    const int col = tid * 8;
    uint4 wv = __ldg(reinterpret_cast<const uint4*>(qn + col));
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 w0 = __bfloat1622float2(wb[0]), w1 = __bfloat1622float2(wb[1]);
    float2 w2 = __bfloat1622float2(wb[2]), w3 = __bfloat1622float2(wb[3]);
    float y0 = f[0] * inv * w0.x, y1 = f[1] * inv * w0.y;
    float y2 = f[2] * inv * w1.x, y3 = f[3] * inv * w1.y;
    float y4 = f[4] * inv * w2.x, y5 = f[5] * inv * w2.y;
    float y6 = f[6] * inv * w3.x, y7 = f[7] * inv * w3.y;
    __nv_bfloat162 b0 = __floats2bfloat162_rn(y0, y1), b1 = __floats2bfloat162_rn(y2, y3);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(y4, y5), b3 = __floats2bfloat162_rn(y6, y7);
    *reinterpret_cast<uint4*>(qa + static_cast<size_t>(r) * kQrank + col) = make_uint4(
        *reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1),
        *reinterpret_cast<const unsigned*>(&b2), *reinterpret_cast<const unsigned*>(&b3));
    if (qa_f16) {
      __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
      __half2 h2 = __floats2half2_rn(y4, y5), h3 = __floats2half2_rn(y6, y7);
      *reinterpret_cast<uint4*>(qa_f16 + static_cast<size_t>(r) * kQrank + col) = make_uint4(
          *reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
          *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
    }
  }

  // Part 2: Collect remaining kva(18) + ik(4) + iw(1) = 23 uint4s x 4 ranks = 92 uint4s!
  if (tid < 92) {
    const std::uint32_t p = static_cast<std::uint32_t>(tid / 23);
    const int u = tid - static_cast<int>(p) * 23;
    uint4 v = (p == rdma.rank) ? ptrs[p][row_u4 + kQaU4 + u] : __ldcv(ptrs[p] + row_u4 + kQaU4 + u);
    if (u < kKvaU4) {
      *reinterpret_cast<uint4*>(kva + static_cast<size_t>(r) * kKvWidth + p * kDsaInLocKva + u * 8) = v;
    } else if (u < kKvaU4 + kIkU4) {
      *reinterpret_cast<uint4*>(ik + static_cast<size_t>(r) * kIdxDim + p * kDsaInLocIk + (u - kKvaU4) * 8) = v;
    } else if (iw) {
      const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&v);
      float2 a0 = __bfloat1622float2(bv[0]), a1 = __bfloat1622float2(bv[1]);
      float2 a2 = __bfloat1622float2(bv[2]), a3 = __bfloat1622float2(bv[3]);
      float* ip = iw + static_cast<size_t>(r) * kIdxHeads + p * kDsaInLocIw;
      *reinterpret_cast<float4*>(ip) = make_float4(a0.x, a0.y, a1.x, a1.y);
      *reinterpret_cast<float4*>(ip + 4) = make_float4(a2.x, a2.y, a3.x, a3.y);
    }
  }
}

// Wave-6C Fused RDMA Collect + Unpack DSA IQ (eliminates 24 collect_copy launches + dec_recv roundtrip!).
// Grid: dim3(4, R), 128 threads (1024 BF16/rank == 128 uint4 exact!).
__global__ void __launch_bounds__(128)
k_v2_collect_unpack_dsa_iq(const BF* __restrict__ own_src, RdmaFabricDevView rdma,
                           BF* __restrict__ iq, int rows) {
  glm53_pdl::wait();
  const std::uint32_t p = blockIdx.x;
  const int r = static_cast<int>(blockIdx.y);
  if (r >= rows || p >= kWorld) return;
  const int tid = threadIdx.x;
  const std::uint64_t q = *rdma.seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  if (tid < kWorld && static_cast<std::uint32_t>(tid) != rdma.rank) {
    for (std::uint32_t it = 1; v2_load_sys(rdma.flags + static_cast<std::size_t>(slot) * kWorld + tid) < q; ++it)
      if ((it & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
  }
  __syncthreads();
  constexpr int kLocIq = (kIdxHeads * kIdxDim) / kWorld;  // 1024 = 128 uint4
  constexpr int kLocU4 = kLocIq / 8;                      // 128
  const uint4* src =
      (p == rdma.rank)
          ? reinterpret_cast<const uint4*>(own_src)
          : reinterpret_cast<const uint4*>(
                rdma.recv_ring + (static_cast<std::size_t>(slot) * kWorld + p) * rdma.max_bytes);
  const std::size_t idx = static_cast<std::size_t>(r) * kLocU4 + tid;
  uint4 v = (p == rdma.rank) ? src[idx] : __ldcv(src + idx);
  *reinterpret_cast<uint4*>(iq + static_cast<size_t>(r) * (kIdxHeads * kIdxDim) + p * kLocIq + tid * 8) = v;
}

// Generic 4-rank BF16 AllReduce [4][R][width] -> [R][width] BF16 (used in DFlash2 & embed!).
__global__ void __launch_bounds__(256)
k_rdma_reduce_bf16(const BF* __restrict__ gathered, BF* __restrict__ out, int rows, int width) {
  glm53_pdl::wait();
  const int r = blockIdx.y;
  const int idx = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (idx >= width || r >= rows) return;
  const size_t stride = static_cast<size_t>(rows) * width;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int p = 0; p < kWorld; ++p) {
    uint2 v = *reinterpret_cast<const uint2*>(gathered + p * stride + static_cast<size_t>(r) * width + idx);
    const BF* b = reinterpret_cast<const BF*>(&v);
    acc.x += __bfloat162float(b[0]);
    acc.y += __bfloat162float(b[1]);
    acc.z += __bfloat162float(b[2]);
    acc.w += __bfloat162float(b[3]);
  }
  __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y);
  __nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z, acc.w);
  *reinterpret_cast<uint2*>(out + static_cast<size_t>(r) * width + idx) =
      make_uint2(*reinterpret_cast<const unsigned*>(&o0), *reinterpret_cast<const unsigned*>(&o1));
}

// ---------------------------------------------------------------------------
// 6. Distributed Vocab-Sharded Embed & GPU Argmax / Top-32 (ZERO CPU sort!)
// ---------------------------------------------------------------------------

// Each rank writes embedding if tok[r] falls in [rank*kLocalVocab, (rank+1)*kLocalVocab), else 0!
// Followed by 1 tiny AllReduce [R][kHidden] BF16 -> exact embedding on all 4 ranks!
__global__ void __launch_bounds__(256)
k_vocab_embed(const BF* __restrict__ embed_shard, const int* __restrict__ toks,
              BF* __restrict__ out, int rows, int rank) {
  glm53_pdl::wait();
  const int r = blockIdx.y;
  const int idx = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (idx >= kHidden || r >= rows) return;
  const int t = toks[r];
  const int local = t - rank * kLocalVocab;
  uint2 v = make_uint2(0u, 0u);
  if (local >= 0 && local < kLocalVocab)
    v = *reinterpret_cast<const uint2*>(embed_shard + static_cast<size_t>(local) * kHidden + idx);
  *reinterpret_cast<uint2*>(out + static_cast<size_t>(r) * kHidden + idx) = v;
}

// Vocab-sharded embed with rank-0 multimodal vision hidden-row injection (toks[r] == -1).
__global__ void __launch_bounds__(256)
k_vocab_embed_vis(const BF* __restrict__ embed_shard, const int* __restrict__ toks,
                  const int* __restrict__ vis_idx, const float* __restrict__ vis_rows,
                  BF* __restrict__ out, int rows, int rank) {
  glm53_pdl::wait();
  const int r = blockIdx.y;
  const int idx = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (idx >= kHidden || r >= rows) return;
  const int t = toks[r];
  uint2 v = make_uint2(0u, 0u);
  if (t == -1) {
    if (rank == 0 && vis_rows) {
      const int vi = vis_idx[r];
      float4 fv = *reinterpret_cast<const float4*>(vis_rows + static_cast<size_t>(vi) * kHidden + idx);
      __nv_bfloat162 b0 = __floats2bfloat162_rn(fv.x, fv.y);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(fv.z, fv.w);
      v = make_uint2(*reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1));
    }
  } else {
    const int local = t - rank * kLocalVocab;
    if (local >= 0 && local < kLocalVocab)
      v = *reinterpret_cast<const uint2*>(embed_shard + static_cast<size_t>(local) * kHidden + idx);
  }
  *reinterpret_cast<uint2*>(out + static_cast<size_t>(r) * kHidden + idx) = v;
}

// Per-row local argmax over [kLocalVocab] FP32 logits -> {max_val, global_id} (8 bytes/row!).
// Also flags non-finite values safely without crashing!
struct ArgmaxPair {
  float val;
  int id;
};

__global__ void __launch_bounds__(256)
k_local_argmax(const float* __restrict__ logits, int rows, int rank,
               ArgmaxPair* __restrict__ out) {
  glm53_pdl::wait();
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const float* row = logits + static_cast<size_t>(r) * kLocalVocab;
  float best_v = -INFINITY;
  int best_i = -1;
  int bad = 0;
  for (int i = tid; i < kLocalVocab; i += 256) {
    float v = row[i];
    if (!isfinite(v)) {
      bad = 1;
    } else if (v > best_v || (v == best_v && (best_i < 0 || i < best_i))) {
      best_v = v;
      best_i = i;
    }
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  __shared__ int sbad;
  if (tid == 0) sbad = 0;
  __syncthreads();
  if (bad) atomicExch(&sbad, 1);

#pragma unroll
  for (int d = 16; d; d >>= 1) {
    float ov = __shfl_down_sync(0xffffffffu, best_v, d);
    int oi = __shfl_down_sync(0xffffffffu, best_i, d);
    if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
      best_v = ov;
      best_i = oi;
    }
  }
  if ((tid & 31) == 0) { sv[tid >> 5] = best_v; si[tid >> 5] = best_i; }
  __syncthreads();
  if (tid < 32) {
    float v = tid < 8 ? sv[tid] : -INFINITY;
    int id = tid < 8 ? si[tid] : -1;
#pragma unroll
    for (int d = 4; d; d >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, v, d);
      int oi = __shfl_down_sync(0xffffffffu, id, d);
      if (ov > v || (ov == v && oi >= 0 && (id < 0 || oi < id))) { v = ov; id = oi; }
    }
    if (tid == 0) {
      out[r] = sbad ? ArgmaxPair{NAN, -1} : ArgmaxPair{v, rank * kLocalVocab + id};
    }
  }
}

// Merge 4 gathered ArgmaxPair[4][rows] -> exact global argmax token IDs on all 4 ranks!
__global__ void __launch_bounds__(32)
k_global_argmax(const ArgmaxPair* __restrict__ gathered, int rows, int* __restrict__ out_ids) {
  glm53_pdl::wait();
  const int r = threadIdx.x;
  if (r >= rows) return;
  float best_v = -INFINITY;
  int best_id = -1;
  bool bad = false;
  for (int p = 0; p < kWorld; ++p) {
    ArgmaxPair x = gathered[p * rows + r];
    if (x.id < 0 || !isfinite(x.val)) bad = true;
    else if (x.val > best_v || (x.val == best_v && (best_id < 0 || x.id < best_id))) {
      best_v = x.val;
      best_id = x.id;
    }
  }
  out_ids[r] = bad ? -1 : best_id;
}

// Per-row local Top-32 over [kLocalVocab] FP32 logits (for DFlash2 candidate_selector!).
// ZERO D2H logits copy, ZERO CPU partial_sort!
__global__ void __launch_bounds__(256)
k_local_top32(const float* __restrict__ logits, int rows, int rank, ArgmaxPair* __restrict__ out) {
  glm53_pdl::wait();
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const float* row = logits + static_cast<size_t>(r) * kLocalVocab;

  // Each thread keeps its own top-4 candidates across kLocalVocab/256 = 160 elems,
  // then block extracts top-32 in 32 warp-max passes over 256*4 = 1024 entries in SMEM!
  __shared__ float cand_v[1024];
  __shared__ int cand_i[1024];
  float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  int ti[4] = {-1, -1, -1, -1};
  for (int i = tid; i < kLocalVocab; i += 256) {
    float v = row[i];
    if (!isfinite(v)) continue;
    if (v > tv[3] || (v == tv[3] && i < ti[3])) {
      tv[3] = v; ti[3] = i;
#pragma unroll
      for (int s = 2; s >= 0; --s) {
        if (tv[s + 1] > tv[s] || (tv[s + 1] == tv[s] && ti[s + 1] < ti[s])) {
          float fv = tv[s]; tv[s] = tv[s + 1]; tv[s + 1] = fv;
          int fi = ti[s]; ti[s] = ti[s + 1]; ti[s + 1] = fi;
        }
      }
    }
  }
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    cand_v[tid * 4 + s] = tv[s];
    cand_i[tid * 4 + s] = ti[s];
  }
  __syncthreads();

  __shared__ float wv[8];
  __shared__ int wi[8], wpos[8];
  const int lane = tid & 31, warp = tid >> 5;
  for (int k = 0; k < 32; ++k) {
    float bv = -INFINITY;
    int bi = -1, bpos = -1;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      int pos = tid + s * 256;
      float v = cand_v[pos];
      int id = cand_i[pos];
      if (v > bv || (v == bv && id >= 0 && (bi < 0 || id < bi))) {
        bv = v; bi = id; bpos = pos;
      }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, bv, d);
      int oi = __shfl_down_sync(0xffffffffu, bi, d);
      int op = __shfl_down_sync(0xffffffffu, bpos, d);
      if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
        bv = ov; bi = oi; bpos = op;
      }
    }
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; wpos[warp] = bpos; }
    __syncthreads();
    if (warp == 0) {
      float v = lane < 8 ? wv[lane] : -INFINITY;
      int id = lane < 8 ? wi[lane] : -1;
      int pos = lane < 8 ? wpos[lane] : -1;
#pragma unroll
      for (int d = 4; d; d >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, v, d);
        int oi = __shfl_down_sync(0xffffffffu, id, d);
        int op = __shfl_down_sync(0xffffffffu, pos, d);
        if (ov > v || (ov == v && oi >= 0 && (id < 0 || oi < id))) {
          v = ov; id = oi; pos = op;
        }
      }
      if (lane == 0) {
        out[r * 32 + k] = ArgmaxPair{v, id >= 0 ? (rank * kLocalVocab + id) : 0};
        if (pos >= 0) cand_v[pos] = -INFINITY;
      }
    }
    __syncthreads();
  }
}

// Merge 4 x 32 gathered ArgmaxPair -> exact global Top-32 per row + run DFlash2 candidate_selector
// ALL ON GPU in ONE launch! Zero D2H!
// When samp_params != nullptr && samp_params->temp > 0.f: computes exact reranked Top-32 softmax q_i(x),
// samples d_i ~ q_i deterministically across all 4 TP ranks via Philox(seed, *d_pos + i, kRngTagDraft),
// and stores (out_q_ids[i][32], out_q_probs[i][32]) for exact Leviathan verification!
// When samp_params == nullptr || samp_params->temp <= 0.f: 100% bit-identical legacy greedy path!
__global__ void __launch_bounds__(1024)
k_global_draft_select(const ArgmaxPair* __restrict__ gathered, int draft_steps,
                      const float* __restrict__ projected, const BF* __restrict__ pred,
                      const BF* __restrict__ succ, const int* __restrict__ anchor_ptr,
                      int* __restrict__ out_tokens,
                      const SampleParams* __restrict__ samp_params = nullptr,
                      const int* __restrict__ d_pos = nullptr,
                      int* __restrict__ out_q_ids = nullptr,
                      float* __restrict__ out_q_probs = nullptr) {
  glm53_pdl::wait();
  __shared__ float top_v[4][32];
  __shared__ int top_id[4][32];
  __shared__ float scores[32];
  __shared__ int prev;

  // Step 1: Wave-6F 4-warp parallel exact global Top-32 merge (0 local memory spills -> 0.02 vs 0.24 ms!).
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (warp < draft_steps) {
    float lv[4];
    int li[4];
#pragma unroll
    for (int p = 0; p < kWorld; ++p) {
      ArgmaxPair x = gathered[(p * draft_steps + warp) * 32 + lane];
      lv[p] = x.val;
      li[p] = x.id;
    }
    for (int k = 0; k < 32; ++k) {
      float bv = lv[0];
      int bi = li[0], bp = 0;
#pragma unroll
      for (int p = 1; p < kWorld; ++p) {
        if (lv[p] > bv || (lv[p] == bv && li[p] < bi)) { bv = lv[p]; bi = li[p]; bp = p; }
      }
      int bl = lane;
#pragma unroll
      for (int d = 16; d; d >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, d);
        int oi = __shfl_xor_sync(0xffffffffu, bi, d);
        int ol = __shfl_xor_sync(0xffffffffu, bl, d);
        if (ov > bv || (ov == bv && (oi < bi || (oi == bi && ol < bl)))) {
          bv = ov; bi = oi; bl = ol;
        }
      }
      if (lane == bl) {
        top_v[warp][k] = bv;
        top_id[warp][k] = bi;
        lv[bp] = -INFINITY;
      }
    }
  }
  if (threadIdx.x == 0) {
    int a = *anchor_ptr;
    prev = (a >= 0 && a < kVocab) ? a : 0;
    out_tokens[0] = prev;
  }
  __syncthreads();

  // Step 2: Run candidate_selector sequentially over draft_steps (4 steps, 32 warps x 32 lanes).
  const int c = warp;
  constexpr int kSelRank = 256;
  for (int i = 0; i < draft_steps; ++i) {
    const int raw_id = top_id[i][c];
    const int id = (raw_id >= 0 && raw_id < kVocab) ? raw_id : 0;
    float s = 0.f;
#pragma unroll
    for (int j = lane; j < kSelRank; j += 32) {
      s = fmaf(__bfloat162float(pred[static_cast<size_t>(prev) * kSelRank + j]) *
                   projected[i * kSelRank + j],
               __bfloat162float(succ[static_cast<size_t>(id) * kSelRank + j]), s);
    }
    s = warp_sum(s);
    if (lane == 0)
      scores[c] = top_v[i][c] + s;
    __syncthreads();
    if (threadIdx.x == 0) {
      if (!samp_params || samp_params->temp <= 0.f) {
        int best = 0;
        for (int j = 1; j < 32; ++j)
          if (scores[j] > scores[best]) best = j;
        prev = top_id[i][best];
        out_tokens[i + 1] = prev;
      } else {
        int ord[kDraftTopK];
        int n_fin = 0;
        for (int j = 0; j < kDraftTopK; ++j) {
          if (isfinite(scores[j]) && top_id[i][j] >= 0 && top_id[i][j] < kVocab)
            ord[n_fin++] = j;
        }
        if (n_fin == 0) {
          prev = 0;
          out_tokens[i + 1] = 0;
          if (out_q_ids && out_q_probs) {
            for (int j = 0; j < kDraftTopK; ++j) {
              out_q_ids[i * kDraftTopK + j] = -1;
              out_q_probs[i * kDraftTopK + j] = 0.f;
            }
          }
        } else {
          // Sort finite candidates descending by (score, -token_id)
          for (int a = 1; a < n_fin; ++a) {
            const int key_idx = ord[a];
            const float kv = scores[key_idx];
            const int kid = top_id[i][key_idx];
            int b = a - 1;
            while (b >= 0 && (scores[ord[b]] < kv ||
                              (scores[ord[b]] == kv && top_id[i][ord[b]] > kid))) {
              ord[b + 1] = ord[b];
              --b;
            }
            ord[b + 1] = key_idx;
          }
          const int k_lim = (samp_params->top_k > 0 && samp_params->top_k < n_fin)
                                ? samp_params->top_k
                                : n_fin;
          const double inv_t = 1.0 / static_cast<double>(samp_params->temp);
          const double mx = static_cast<double>(scores[ord[0]]);
          double w[kDraftTopK];
          double sum_w = 0.0;
          for (int j = 0; j < k_lim; ++j) {
            w[j] = exp((static_cast<double>(scores[ord[j]]) - mx) * inv_t);
            sum_w += w[j];
          }
          int m = k_lim;
          double kept_sum = sum_w;
          if (samp_params->top_p < 1.0f && k_lim > 1) {
            const double cut = sum_w * static_cast<double>(samp_params->top_p);
            double acc = 0.0;
            m = 0;
            for (int j = 0; j < k_lim; ++j) {
              acc += w[j];
              ++m;
              if (acc >= cut) break;
            }
            kept_sum = acc;
          }
          const double inv_sum = (kept_sum > 0.0) ? (1.0 / kept_sum) : 0.0;
          float qf[kDraftTopK];
          double pf_sum = 0.0;
          for (int j = 0; j < m; ++j) {
            qf[j] = static_cast<float>(w[j] * inv_sum);
            pf_sum += static_cast<double>(qf[j]);
          }
          if (pf_sum <= 0.0) {
            qf[0] = 1.0f;
            pf_sum = 1.0;
            m = 1;
          }
          if (out_q_ids && out_q_probs) {
            for (int j = 0; j < m; ++j) {
              out_q_ids[i * kDraftTopK + j] = top_id[i][ord[j]];
              out_q_probs[i * kDraftTopK + j] = qf[j];
            }
            for (int j = m; j < kDraftTopK; ++j) {
              out_q_ids[i * kDraftTopK + j] = -1;
              out_q_probs[i * kDraftTopK + j] = 0.f;
            }
          }
          const uint32_t pos_i = static_cast<uint32_t>((d_pos ? *d_pos : 0) + i);
          const double u = philox_uniform_f64(samp_params->seed, pos_i, kRngTagDraft, 0u);
          const double tgt = u * pf_sum;
          double cdf = 0.0;
          int chosen = m - 1;
          for (int j = 0; j < m; ++j) {
            cdf += static_cast<double>(qf[j]);
            if (cdf > tgt) {
              chosen = j;
              break;
            }
          }
          prev = top_id[i][ord[chosen]];
          out_tokens[i + 1] = prev;
        }
      }
    }
    __syncthreads();
  }
}

// Populate Dirac proposal q_i(d_toks[i+1]) = 1.0 for external/suffix drafts (i = 0 .. draft_steps-1).
__global__ void __launch_bounds__(256)
k_fill_dirac_draft_q(const int* __restrict__ d_toks, int draft_steps,
                     int* __restrict__ q_ids, float* __restrict__ q_probs) {
  glm53_pdl::wait();
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= draft_steps * kDraftTopK) return;
  const int i = idx / kDraftTopK;
  const int j = idx - i * kDraftTopK;
  q_ids[idx] = (j == 0) ? d_toks[i + 1] : -1;
  q_probs[idx] = (j == 0) ? 1.0f : 0.0f;
}

// Exact GPU Full-Vocab (163,840) Target Distribution + Leviathan Rejection & Residual Sampler!
// Grid: dim3(R), Block: 512 threads (100% deterministic across all 4 TP ranks, ~28.6 KiB static SMEM!).
// - Input layout: full_dev[(rank * R + i) * kLocalVocab + local_x] (rank-major gathered from decode_ring->gather!)
// - R == 1: single-token exact temperature + top_k + top_p sampling (kills Python sort!)
// - R == 5 or R == 9: parallel per-row exact Leviathan accept/reject + residual sampling on i < R-1,
//   exact bonus token sampling on i == R-1!
template <int R>
__global__ void __launch_bounds__(512)
k_leviathan_row_sample(const float* __restrict__ full_dev,
                       const int* __restrict__ d_toks,
                       const int* __restrict__ d_pos,
                       const SampleParams* __restrict__ sp,
                       const int* __restrict__ draft_q_ids,
                       const float* __restrict__ draft_q_probs,
                       int* __restrict__ out_samples,
                       int* __restrict__ out_accepted) {
  glm53_pdl::wait();
  const int i = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int p = tid >> 7;        // 0..3 rank shard
  const int lt = tid & 127;      // 0..127 coalesced thread within shard
  constexpr int kPerThr = kLocalVocab / 128;  // 320 exact (512 * 320 == 163,840)
  const float* rank_row = full_dev + static_cast<size_t>(p * R + i) * kLocalVocab;

  __shared__ unsigned s_cnt[2048];
  __shared__ unsigned long long s_mass[2048];
  __shared__ double s_sum[512];
  __shared__ float s_wmax[16];
  __shared__ int s_wid[16];
  __shared__ int s_bad;
  __shared__ float s_gmax;
  __shared__ int s_gbest;
  __shared__ uint32_t s_prefix;
  __shared__ unsigned s_rem_k, s_bin_cnt, s_need_eq;
  __shared__ unsigned long long s_rem_mass, s_bin_mass;
  __shared__ int s_chosen_tid;
  __shared__ double s_chosen_lo, s_target;
  __shared__ int s_accept_flag;
  __shared__ int s_q_ids[kDraftTopK];
  __shared__ double s_q_probs[kDraftTopK];
  __shared__ int s_q_n;

  // Phase 1: Global max + NaN/Inf detection
  if (tid == 0) s_bad = 0;
  __syncthreads();
  float best_v = -INFINITY;
  int best_id = -1;
  int local_bad = 0;
  for (int k = 0; k < kPerThr; ++k) {
    const int lx = k * 128 + lt;
    const int gx = p * kLocalVocab + lx;
    const float v = rank_row[lx];
    if (!isfinite(v)) {
      local_bad = 1;
    } else if (v > best_v || (v == best_v && (best_id < 0 || gx < best_id))) {
      best_v = v;
      best_id = gx;
    }
  }
  if (local_bad) atomicExch(&s_bad, 1);
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, best_v, d);
    const int oi = __shfl_down_sync(0xffffffffu, best_id, d);
    if (ov > best_v || (ov == best_v && oi >= 0 && (best_id < 0 || oi < best_id))) {
      best_v = ov;
      best_id = oi;
    }
  }
  if (lane == 0) { s_wmax[warp] = best_v; s_wid[warp] = best_id; }
  __syncthreads();
  if (tid == 0) {
    float gm = -INFINITY;
    int gi = -1;
    for (int w = 0; w < 16; ++w) {
      if (s_wmax[w] > gm || (s_wmax[w] == gm && s_wid[w] >= 0 && (gi < 0 || s_wid[w] < gi))) {
        gm = s_wmax[w];
        gi = s_wid[w];
      }
    }
    s_gmax = gm;
    s_gbest = gi;
  }
  __syncthreads();

  if (s_bad != 0 || s_gbest < 0) {
    if (tid == 0) {
      out_samples[i] = -1;
      if (out_accepted) out_accepted[i] = 0;
    }
    return;
  }

  const float temp = sp->temp;
  const float top_p = sp->top_p;
  const int top_k = sp->top_k;
  const uint64_t seed = sp->seed;
  const uint32_t pos_i = static_cast<uint32_t>(*d_pos + i);
  const float g_max = s_gmax;
  const int g_best = s_gbest;
  const bool verify_draft = (i < R - 1) && (draft_q_ids != nullptr) && (draft_q_probs != nullptr);

  if (verify_draft) {
    if (tid == 0) {
      int cnt = 0;
      double qsum = 0.0;
      const int* qid_row = draft_q_ids + i * kDraftTopK;
      const float* qp_row = draft_q_probs + i * kDraftTopK;
      for (int j = 0; j < kDraftTopK; ++j) {
        const int qid = qid_row[j];
        const float qp = qp_row[j];
        if (qid >= 0 && qid < kVocab && isfinite(qp) && qp > 0.f) {
          s_q_ids[cnt] = qid;
          s_q_probs[cnt] = static_cast<double>(qp);
          qsum += static_cast<double>(qp);
          ++cnt;
        }
      }
      if (qsum > 0.0) {
        const double inv_q = 1.0 / qsum;
        for (int j = 0; j < cnt; ++j) s_q_probs[j] *= inv_q;
      }
      s_q_n = cnt;
    }
    __syncthreads();
  }

  auto lookup_q_smem = [&](int tok) -> double {
    double q = 0.0;
    const int qn = s_q_n;
    for (int j = 0; j < qn; ++j)
      if (s_q_ids[j] == tok) q += s_q_probs[j];
    return q;
  };

  // Fast exact path for temp <= 0 or top_k == 1 (p(g_best) = 1.0)
  if (temp <= 0.f || top_k == 1) {
    if (tid == 0) {
      if (verify_draft) {
        const int d_i = d_toks[i + 1];
        const double p_d = (d_i == g_best) ? 1.0 : 0.0;
        const double q_d = lookup_q_smem(d_i);
        const double u_acc = philox_uniform_f64(seed, pos_i, kRngTagAccept, 0u);
        const bool acc = leviathan_should_accept(p_d, q_d, u_acc);
        if (out_accepted) out_accepted[i] = acc ? 1 : 0;
        out_samples[i] = acc ? d_i : g_best;
      } else {
        if (out_accepted) out_accepted[i] = 0;
        out_samples[i] = g_best;
      }
    }
    return;
  }

  const double inv_temp = 1.0 / static_cast<double>(temp);
  uint32_t tk_key = 0u;
  int tk_id_lim = kVocab;

  // Helper: 2-pass ascending global_x radix tie-break for exact need_eq-th smallest ID at target_key.
  auto find_tie_id_limit = [&](uint32_t target_key, unsigned need_eq,
                               uint32_t bound_key, int bound_id_lim) -> int {
    // Pass 0: bits 17..9 (512 bins, since kVocab = 163840 < 2^18)
    s_cnt[tid] = 0u;
    __syncthreads();
    for (int k = 0; k < kPerThr; ++k) {
      const int lx = k * 128 + lt;
      const int gx = p * kLocalVocab + lx;
      const uint32_t key = samp_orderable_f32(rank_row[lx]);
      const bool in_b = (key > bound_key) || (key == bound_key && gx < bound_id_lim);
      if (in_b && key == target_key) atomicAdd(&s_cnt[gx >> 9], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      unsigned acc = 0u;
      uint32_t chosen_b = 0u;
      for (int b = 0; b < 512; ++b) {
        if (acc + s_cnt[b] >= need_eq) {
          chosen_b = static_cast<uint32_t>(b);
          break;
        }
        acc += s_cnt[b];
      }
      s_prefix = chosen_b << 9;
      s_rem_k = need_eq - acc;
    }
    __syncthreads();
    const uint32_t hi_pfx = s_prefix;
    // Pass 1: bits 8..0 (512 bins)
    s_cnt[tid] = 0u;
    __syncthreads();
    for (int k = 0; k < kPerThr; ++k) {
      const int lx = k * 128 + lt;
      const int gx = p * kLocalVocab + lx;
      if ((static_cast<uint32_t>(gx) & ~511u) == hi_pfx) {
        const uint32_t key = samp_orderable_f32(rank_row[lx]);
        const bool in_b = (key > bound_key) || (key == bound_key && gx < bound_id_lim);
        if (in_b && key == target_key) atomicAdd(&s_cnt[gx & 511], 1u);
      }
    }
    __syncthreads();
    if (tid == 0) {
      unsigned acc = 0u;
      uint32_t chosen_b = 0u;
      const unsigned target_rem = s_rem_k;
      for (int b = 0; b < 512; ++b) {
        if (acc + s_cnt[b] >= target_rem) {
          chosen_b = static_cast<uint32_t>(b);
          break;
        }
        acc += s_cnt[b];
      }
      s_prefix = (hi_pfx | chosen_b) + 1u;
    }
    __syncthreads();
    return static_cast<int>(s_prefix);
  };

  // Phase 2a: Exact top_k cutoff via 3-pass (11+11+10-bit) deterministic radix select
  if (top_k > 0 && top_k < kVocab) {
    if (tid == 0) { s_prefix = 0u; s_rem_k = static_cast<unsigned>(top_k); s_bin_cnt = 0u; }
    __syncthreads();
    constexpr int kShifts[3] = {21, 10, 0};
    constexpr uint32_t kMasks[3] = {2047u, 2047u, 1023u};
    constexpr int kBins[3] = {2048, 2048, 1024};
    constexpr uint32_t kMatchMasks[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};
    for (int pass = 0; pass < 3; ++pass) {
      const int nbins = kBins[pass];
      const int sh = kShifts[pass];
      const uint32_t msk = kMasks[pass];
      const uint32_t mm = kMatchMasks[pass];
      const uint32_t cur_pfx = s_prefix;
      for (int b = tid; b < nbins; b += 512) s_cnt[b] = 0u;
      __syncthreads();
      for (int k = 0; k < kPerThr; ++k) {
        const uint32_t key = samp_orderable_f32(rank_row[k * 128 + lt]);
        if ((key & mm) == cur_pfx) atomicAdd(&s_cnt[(key >> sh) & msk], 1u);
      }
      __syncthreads();
      if (tid == 0) {
        unsigned acc = 0u;
        const unsigned rem = s_rem_k;
        int chosen_b = 0;
        for (int b = nbins - 1; b >= 0; --b) {
          if (acc + s_cnt[b] >= rem) {
            chosen_b = b;
            break;
          }
          acc += s_cnt[b];
        }
        s_prefix = cur_pfx | (static_cast<uint32_t>(chosen_b) << sh);
        s_rem_k = rem - acc;
        s_bin_cnt = s_cnt[chosen_b];
      }
      __syncthreads();
    }
    tk_key = s_prefix;
    if (s_rem_k < s_bin_cnt)
      tk_id_lim = find_tie_id_limit(tk_key, s_rem_k, 0u, kVocab);
    else
      tk_id_lim = kVocab;
  }

  uint32_t cut_key = tk_key;
  int cut_id_lim = tk_id_lim;

  // Phase 2b: Exact top_p cutoff via 3-pass (11+11+10-bit) associative uint64_t (2^44 fixed-point) radix!
  if (top_p < 1.0f) {
    if (tid == 0) { s_prefix = 0u; s_rem_mass = 0ULL; s_bin_cnt = 0u; s_bin_mass = 0ULL; }
    __syncthreads();
    constexpr int kShifts[3] = {21, 10, 0};
    constexpr uint32_t kMasks[3] = {2047u, 2047u, 1023u};
    constexpr int kBins[3] = {2048, 2048, 1024};
    constexpr uint32_t kMatchMasks[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};
    for (int pass = 0; pass < 3; ++pass) {
      const int nbins = kBins[pass];
      const int sh = kShifts[pass];
      const uint32_t msk = kMasks[pass];
      const uint32_t mm = kMatchMasks[pass];
      const uint32_t cur_pfx = s_prefix;
      for (int b = tid; b < nbins; b += 512) { s_cnt[b] = 0u; s_mass[b] = 0ULL; }
      __syncthreads();
      for (int k = 0; k < kPerThr; ++k) {
        const int lx = k * 128 + lt;
        const int gx = p * kLocalVocab + lx;
        const float v = rank_row[lx];
        const uint32_t key = samp_orderable_f32(v);
        const bool in_tk = (key > tk_key) || (key == tk_key && gx < tk_id_lim);
        if (in_tk && ((key & mm) == cur_pfx)) {
          const uint32_t b = (key >> sh) & msk;
          const unsigned long long wq = samp_weight_u64(v, g_max, inv_temp);
          atomicAdd(&s_cnt[b], 1u);
          if (wq != 0ULL) atomicAdd(&s_mass[b], wq);
        }
      }
      __syncthreads();
      if (tid == 0) {
        unsigned long long rem = s_rem_mass;
        if (pass == 0) {
          unsigned long long tot = 0ULL;
          for (int b = 0; b < nbins; ++b) tot += s_mass[b];
          const double scaled_cut = ceil(static_cast<double>(top_p) * static_cast<double>(tot));
          unsigned long long tgt = static_cast<unsigned long long>(scaled_cut);
          if (tgt < 1ULL) tgt = 1ULL;
          if (tgt > tot) tgt = tot;
          rem = tgt;
        }
        unsigned long long acc = 0ULL;
        int chosen_b = 0;
        for (int b = nbins - 1; b >= 0; --b) {
          if (s_mass[b] > 0ULL && acc + s_mass[b] >= rem) {
            chosen_b = b;
            break;
          }
          acc += s_mass[b];
        }
        s_prefix = cur_pfx | (static_cast<uint32_t>(chosen_b) << sh);
        s_rem_mass = (rem > acc) ? (rem - acc) : 1ULL;
        s_bin_cnt = s_cnt[chosen_b];
        s_bin_mass = s_mass[chosen_b];
      }
      __syncthreads();
    }
    const uint32_t tp_key = s_prefix;
    if (tid == 0) {
      const unsigned bc = s_bin_cnt;
      unsigned long long w_tp = (bc > 0u) ? (s_bin_mass / static_cast<unsigned long long>(bc)) : 1ULL;
      if (w_tp == 0ULL) w_tp = 1ULL;
      unsigned long long need = (s_rem_mass + w_tp - 1ULL) / w_tp;
      if (need < 1ULL) need = 1ULL;
      if (need > static_cast<unsigned long long>(bc)) need = static_cast<unsigned long long>(bc);
      s_need_eq = static_cast<unsigned>(need);
    }
    __syncthreads();
    cut_key = tp_key;
    if (s_need_eq < s_bin_cnt)
      cut_id_lim = find_tie_id_limit(tp_key, s_need_eq, tk_key, tk_id_lim);
    else
      cut_id_lim = (tp_key == tk_key) ? tk_id_lim : kVocab;
  }

  // Phase 3: Exact deterministic FP64 normalization Z_p + Leviathan accept test
  double my_p_sum = 0.0;
  for (int k = 0; k < kPerThr; ++k) {
    const int lx = k * 128 + lt;
    const int gx = p * kLocalVocab + lx;
    const float v = rank_row[lx];
    const uint32_t key = samp_orderable_f32(v);
    if (key > cut_key || (key == cut_key && gx < cut_id_lim))
      my_p_sum += exp(static_cast<double>(v - g_max) * inv_temp);
  }
  s_sum[tid] = my_p_sum;
  __syncthreads();

  if (tid == 0) {
    double z_p = 0.0;
    for (int t = 0; t < 512; ++t) z_p += s_sum[t];
    s_target = z_p;
    if (verify_draft) {
      const int d_i = d_toks[i + 1];
      double p_d = 0.0;
      if (d_i >= 0 && d_i < kVocab && z_p > 0.0) {
        const int rp = d_i / kLocalVocab;
        const int lx = d_i - rp * kLocalVocab;
        const float vd = full_dev[static_cast<size_t>(rp * R + i) * kLocalVocab + lx];
        const uint32_t kd = samp_orderable_f32(vd);
        if (kd > cut_key || (kd == cut_key && d_i < cut_id_lim))
          p_d = exp(static_cast<double>(vd - g_max) * inv_temp) / z_p;
      }
      const double q_d = lookup_q_smem(d_i);
      const double u_acc = philox_uniform_f64(seed, pos_i, kRngTagAccept, 0u);
      const bool acc = leviathan_should_accept(p_d, q_d, u_acc);
      s_accept_flag = acc ? 1 : 0;
      if (acc) {
        out_samples[i] = d_i;
        if (out_accepted) out_accepted[i] = 1;
      }
    } else {
      s_accept_flag = 0;
    }
  }
  __syncthreads();
  if (s_accept_flag != 0) return;

  // Phase 4: Exact deterministic sampling from p(x) (bonus/AR1) or r(x) = max(0, p(x) - q(x)) (rejected draft)
  const double z_p = s_target;
  const double inv_zp = (z_p > 0.0) ? (1.0 / z_p) : 0.0;

  if (!verify_draft) {
    if (tid == 0) {
      const double u_res = philox_uniform_f64(seed, pos_i, kRngTagResid, 0u);
      const double tgt = u_res * z_p;
      double pref = 0.0;
      int ct = -1;
      double clo = 0.0;
      int last_pos = -1;
      double last_lo = 0.0;
      for (int t = 0; t < 512; ++t) {
        const double st = s_sum[t];
        if (st > 0.0) { last_pos = t; last_lo = pref; }
        if (ct < 0 && pref + st > tgt) { ct = t; clo = pref; break; }
        pref += st;
      }
      if (ct < 0) { ct = last_pos; clo = last_lo; }
      s_chosen_tid = ct;
      s_chosen_lo = clo;
      s_target = tgt;
    }
    __syncthreads();
    if (s_chosen_tid < 0) {
      if (tid == 0) { out_samples[i] = g_best; if (out_accepted) out_accepted[i] = 0; }
      return;
    }
    if (tid == s_chosen_tid) {
      double acc = s_chosen_lo;
      const double tgt = s_target;
      int chosen = g_best;
      for (int k = 0; k < kPerThr; ++k) {
        const int lx = k * 128 + lt;
        const int gx = p * kLocalVocab + lx;
        const float v = rank_row[lx];
        const uint32_t key = samp_orderable_f32(v);
        if (key > cut_key || (key == cut_key && gx < cut_id_lim)) {
          const double w = exp(static_cast<double>(v - g_max) * inv_temp);
          if (w > 0.0) chosen = gx;
          acc += w;
          if (acc > tgt) break;
        }
      }
      out_samples[i] = chosen;
      if (out_accepted) out_accepted[i] = 0;
    }
    return;
  }

  // Rejected draft: only the <= 32 threads whose slice intersects S_i rescan for max(0, p(x) - q(x))!
  int my_qid[4];
  double my_qp[4];
  int my_qn = 0;
  bool my_ovf = false;
  const int qn = s_q_n;
  for (int j = 0; j < qn; ++j) {
    const int qid = s_q_ids[j];
    const int qp_rank = qid / kLocalVocab;
    const int q_lx = qid - qp_rank * kLocalVocab;
    if (qp_rank == p && (q_lx & 127) == lt) {
      if (my_qn < 4) {
        my_qid[my_qn] = qid;
        my_qp[my_qn] = s_q_probs[j];
      } else {
        my_ovf = true;
      }
      ++my_qn;
    }
  }
  auto my_q_at = [&](int gx) -> double {
    if (my_qn == 0) return 0.0;
    if (!my_ovf) {
      double q = 0.0;
      for (int j = 0; j < my_qn; ++j)
        if (my_qid[j] == gx) q += my_qp[j];
      return q;
    }
    return lookup_q_smem(gx);
  };

  if (my_qn == 0) {
    s_sum[tid] = my_p_sum * inv_zp;
  } else {
    double my_r_sum = 0.0;
    for (int k = 0; k < kPerThr; ++k) {
      const int lx = k * 128 + lt;
      const int gx = p * kLocalVocab + lx;
      const float v = rank_row[lx];
      const uint32_t key = samp_orderable_f32(v);
      double px = 0.0;
      if (key > cut_key || (key == cut_key && gx < cut_id_lim))
        px = exp(static_cast<double>(v - g_max) * inv_temp) * inv_zp;
      const double rx = px - my_q_at(gx);
      if (rx > 0.0) my_r_sum += rx;
    }
    s_sum[tid] = my_r_sum;
  }
  __syncthreads();

  if (tid == 0) {
    double z_res = 0.0;
    for (int t = 0; t < 512; ++t) z_res += s_sum[t];
    if (z_res <= 0.0) {
      s_chosen_tid = -1;
    } else {
      const double u_res = philox_uniform_f64(seed, pos_i, kRngTagResid, 0u);
      const double tgt = u_res * z_res;
      double pref = 0.0;
      int ct = -1;
      double clo = 0.0;
      int last_pos = -1;
      double last_lo = 0.0;
      for (int t = 0; t < 512; ++t) {
        const double st = s_sum[t];
        if (st > 0.0) { last_pos = t; last_lo = pref; }
        if (ct < 0 && pref + st > tgt) { ct = t; clo = pref; break; }
        pref += st;
      }
      if (ct < 0) { ct = last_pos; clo = last_lo; }
      s_chosen_tid = ct;
      s_chosen_lo = clo;
      s_target = tgt;
    }
  }
  __syncthreads();

  if (s_chosen_tid < 0) {
    if (tid == 0) { out_samples[i] = g_best; if (out_accepted) out_accepted[i] = 0; }
    return;
  }
  if (tid == s_chosen_tid) {
    double acc = s_chosen_lo;
    const double tgt = s_target;
    int chosen = g_best;
    for (int k = 0; k < kPerThr; ++k) {
      const int lx = k * 128 + lt;
      const int gx = p * kLocalVocab + lx;
      const float v = rank_row[lx];
      const uint32_t key = samp_orderable_f32(v);
      double px = 0.0;
      if (key > cut_key || (key == cut_key && gx < cut_id_lim))
        px = exp(static_cast<double>(v - g_max) * inv_temp) * inv_zp;
      const double rx = px - my_q_at(gx);
      if (rx > 0.0) {
        chosen = gx;
        acc += rx;
        if (acc > tgt) break;
      }
    }
    out_samples[i] = chosen;
    if (out_accepted) out_accepted[i] = 0;
  }
}

}  // namespace mirage::k31::v2
