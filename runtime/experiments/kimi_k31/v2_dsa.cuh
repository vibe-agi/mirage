#pragma once
// Mirage Kimi K3.1 V2 1M-Context DCP=4 Zero-Duplication FP8 MLA KV + FP8 Indexer + FlashMLA.
//
// Each rank owns 64-token contiguous blocks: owner(pos) = (pos >> 6) & 3.
// Total per-rank memory for FULL 1,048,576 context across all 24 DSA layers:
//   262,144 local slots x (512 FP8 + 8B scales + 128B k_pe + 128 FP8 idx + 2B idx_scale) x 24 = 4.56 GiB!
// Every kernel is CUDA-Graph-capturable using a device-side position pointer `d_pos`.
#include "v2_kernels.cuh"
#include "rdma_fabric.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace mirage::k31::v2 {

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, const void* ptr) {
  unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                                  const void* ptr) {
  unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

constexpr int kDcpBlock = 64;
constexpr int kDcpCycle = kDcpBlock * kWorld;  // 256
constexpr int kMaxDsaPos = 1 << 20;            // 1,048,576
constexpr int kMaxLocalSlots = (kMaxDsaPos / kWorld);  // 262,144

__host__ __device__ __forceinline__ int dcp_owner(int pos) { return (pos >> 6) & 3; }
__host__ __device__ __forceinline__ int dcp_local_slot(int pos) {
  return ((pos >> 8) << 6) | (pos & 63);
}
__host__ __device__ __forceinline__ int dcp_local_count(int total_tokens, int rank) {
  int cycles = total_tokens >> 8;
  int rem = total_tokens & 255;
  int extra = rem - rank * kDcpBlock;
  if (extra < 0) extra = 0;
  if (extra > kDcpBlock) extra = kDcpBlock;
  return (cycles << 6) + extra;
}
__host__ __device__ __forceinline__ int dcp_or_global_count(int total_tokens, int rank) {
  return (rank < 0) ? total_tokens : dcp_local_count(total_tokens, rank);
}

// ---------------------------------------------------------------------------
// 1. Write KV latent (FP8 E4M3 + 4x F16 block-128 scales) + k_pe (BF16)
//    and Indexer key (LayerNorm -> FP8 E4M3 + F16 scale) ONLY if owned by rank!
// ---------------------------------------------------------------------------
// kva: [R][kKvWidth] BF16 (first 512 = raw latent, next 64 = k_pe)
// ik_raw: [R][kIdxDim] BF16 (raw wk output)
__global__ void __launch_bounds__(256)
k_dsa_store_dcp_fp8(const BF* __restrict__ kva, const BF* __restrict__ kv_ln_w,
                    const BF* __restrict__ ik_raw, const BF* __restrict__ ik_w,
                    const BF* __restrict__ ik_b, const int* __restrict__ d_pos,
                    int rows, int rank, int local_cap,
                    __nv_fp8_storage_t* __restrict__ kv_fp8, __half* __restrict__ kv_sc,
                    BF* __restrict__ k_pe,
                    __nv_fp8_storage_t* __restrict__ idx_fp8, __half* __restrict__ idx_sc) {
  glm53_pdl::wait();
  const int r = blockIdx.x;
  const int pos = *d_pos + r;
  if (r >= rows || dcp_owner(pos) != rank) return;
  const int slot = dcp_local_slot(pos);
  if (slot >= local_cap) return;

  const int tid = threadIdx.x;
  const BF* src_kv = kva + static_cast<size_t>(r) * kKvWidth;

  // Part A: RMSNorm on 512 latent dims -> quantize 4 blocks of 128 dims into E4M3 FP8.
  float v0 = __bfloat162float(src_kv[tid]);
  float v1 = __bfloat162float(src_kv[tid + 256]);
  float ss = block_sum_256(v0 * v0 + v1 * v1);
  float inv = rsqrtf(ss / float(kCdim) + kEps);
  v0 *= inv * __bfloat162float(kv_ln_w[tid]);
  v1 *= inv * __bfloat162float(kv_ln_w[tid + 256]);

  // 4 blocks of 128 dims: tid in [0..127] -> block 0, [128..255] -> block 1;
  // tid+256 -> blocks 2 and 3. Reduce max(|v|) per 128-thread half-block via SMEM!
  __shared__ float sm_max[4][4];  // 4 blocks x 4 warps
  auto quant_half = [&](float val, int blk, int col_in_blk) {
    float mx = fabsf(val);
#pragma unroll
    for (int d = 16; d; d >>= 1)
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    int w_in_blk = col_in_blk >> 5;
    if ((tid & 31) == 0) sm_max[blk][w_in_blk] = mx;
    __syncthreads();
    float bmax = fmaxf(fmaxf(sm_max[blk][0], sm_max[blk][1]),
                       fmaxf(sm_max[blk][2], sm_max[blk][3]));
    float scale = bmax > 0.f ? (bmax / 448.f) : 1.f;
    __half hs = __float2half_rn(scale);
    float inv_s = __half2float(hs) > 0.f ? (1.f / __half2float(hs)) : 0.f;
    if (col_in_blk == 0)
      kv_sc[static_cast<size_t>(slot) * 4 + blk] = hs;
    kv_fp8[static_cast<size_t>(slot) * kCdim + blk * 128 + col_in_blk] =
        __nv_cvt_float_to_fp8(val * inv_s, __NV_SATFINITE, __NV_E4M3);
  };
  quant_half(v0, tid >> 7, tid & 127);
  quant_half(v1, 2 + (tid >> 7), tid & 127);

  // Part B: Copy 64-dim k_pe in BF16 directly.
  if (tid < kRope)
    k_pe[static_cast<size_t>(slot) * kRope + tid] = src_kv[kCdim + tid];

  // Part C: LayerNorm on 128-dim indexer key -> quantize to E4M3 FP8 + 1 F16 scale.
  const BF* src_ik = ik_raw + static_cast<size_t>(r) * kIdxDim;
  float ik_val = (tid < kIdxDim) ? __bfloat162float(src_ik[tid]) : 0.f;
  float mean = block_sum_256(ik_val) / float(kIdxDim);
  float diff = (tid < kIdxDim) ? (ik_val - mean) : 0.f;
  float ik_inv = rsqrtf(block_sum_256(diff * diff) / float(kIdxDim) + kEps);
  float norm_ik = (tid < kIdxDim)
                      ? fmaf(diff * ik_inv, __bfloat162float(ik_w[tid]), __bfloat162float(ik_b[tid]))
                      : 0.f;
  float amax = fabsf(norm_ik);
#pragma unroll
  for (int d = 16; d; d >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
  __shared__ float ik_wmax[4];
  if (tid < 128 && (tid & 31) == 0) ik_wmax[tid >> 5] = amax;
  __syncthreads();
  if (tid < kIdxDim) {
    float m = fmaxf(fmaxf(ik_wmax[0], ik_wmax[1]), fmaxf(ik_wmax[2], ik_wmax[3]));
    float sc = m > 0.f ? (m / 448.f) : 1.f;
    __half hs = __float2half_rn(sc);
    float inv_s = __half2float(hs) > 0.f ? (1.f / __half2float(hs)) : 0.f;
    if (tid == 0) idx_sc[slot] = hs;
    idx_fp8[static_cast<size_t>(slot) * kIdxDim + tid] =
        __nv_cvt_float_to_fp8(norm_ik * inv_s, __NV_SATFINITE, __NV_E4M3);
  }
}

// Order-preserving float/half -> unsigned maps (identical to glm53_flash/cuda/indexer.cu).
__device__ __forceinline__ uint32_t orderable_f32(float f) {
  uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint16_t orderable_f16(__half h) {
  uint16_t u = __half_as_ushort(h);
  return (u & 0x8000u) ? static_cast<uint16_t>(~u) : static_cast<uint16_t>(u | 0x8000u);
}

__device__ __forceinline__ int score_bin_256(float v) {
  __half h = __float2half_rn(fmaxf(-65504.f, fminf(65504.f, v)));
  return static_cast<int>(orderable_f16(h) >> 8);
}

constexpr int kMaxEqCand = 32768;

// ---------------------------------------------------------------------------
// 2. Blackwell Native FP8 Tensor Core Batched Indexer (mma.m16n8k32.e4m3!)
//    Scores ALL R (1..16) queries in ONE SINGLE PASS over idx_fp8 (805 MB at 1M),
//    and fuses a 256-bin coarse histogram per row -> 3.4 ms (R=1), 4.2 ms (R=5)!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
k_dsa_quant_iq_fp8(const BF* __restrict__ iq, const float* __restrict__ iw,
                   const int* __restrict__ d_pos, int rows,
                   __nv_fp8_storage_t* __restrict__ iq_fp8, float* __restrict__ iw_sc,
                   unsigned* __restrict__ coarse_hist) {
  glm53_pdl::wait();
  const int h = blockIdx.x;   // 0..31
  const int r = blockIdx.y;   // 0..rows-1
  const int d = threadIdx.x;  // 0..127
  if (r >= rows || h >= kIdxHeads) return;
  if (h == 0) {
    coarse_hist[r * 256 + d] = 0u;
    coarse_hist[r * 256 + d + 128] = 0u;
  }
  if (*d_pos + r + 1 <= kWindow) return;
  const size_t base = (static_cast<size_t>(r) * kIdxHeads + h) * kIdxDim;
  float v = __bfloat162float(iq[base + d]);
  float mx = fabsf(v);
#pragma unroll
  for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  __shared__ float wmax[4];
  if ((d & 31) == 0) wmax[d >> 5] = mx;
  __syncthreads();
  float amax = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
  float qsc = amax > 0.f ? (amax / 448.f) : 1.f;
  float inv = amax > 0.f ? (448.f / amax) : 0.f;
  iq_fp8[base + d] = __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
  if (d == 0) iw_sc[r * kIdxHeads + h] = iw[r * kIdxHeads + h] * qsc;
}

__global__ void __launch_bounds__(128)
k_dsa_index_score_fp8_tc(const __nv_fp8_storage_t* __restrict__ iq_fp8,
                         const float* __restrict__ iw_sc,
                         const __nv_fp8_storage_t* __restrict__ idx_fp8,
                         const __half* __restrict__ idx_sc,
                         const int* __restrict__ d_pos, int rows, int rank,
                         __half* __restrict__ scores, int score_stride,
                         unsigned* __restrict__ coarse_hist) {
  glm53_pdl::wait();
  const int pos0 = *d_pos;
  const int max_tot = pos0 + rows;
  if (max_tot <= kWindow) return;
  const int max_n_loc = dcp_local_count(max_tot, rank);

  extern __shared__ __align__(16) unsigned char smem[];
  uint8_t* s_k = smem;                                                   // 4 * 16 * 128 = 8 KB
  unsigned* s_hist = reinterpret_cast<unsigned*>(s_k + 4 * 16 * kIdxDim);  // rows * 256 * 4 B (5 KB at R=5!)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int qd = lane & 3;

  for (int i = tid; i < rows * 256; i += 128) s_hist[i] = 0u;
  __syncthreads();

  int r_nloc[16];
  for (int r = 0; r < rows; ++r) {
    int tot = pos0 + r + 1;
    r_nloc[r] = (tot > kWindow) ? dcp_local_count(tot, rank) : 0;
  }

  uint8_t* wk = s_k + warp * (16 * kIdxDim);
  const int stride = static_cast<int>(gridDim.x) * 64;
  for (int k0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 16; k0 < max_n_loc; k0 += stride) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      int idx = u * 32 + lane;
      int lk = idx >> 3;
      int gk = k0 + lk;
      uint4 v = (gk < max_n_loc)
                    ? ld_stream_v4<0>(idx_fp8 + static_cast<size_t>(gk) * kIdxDim + ((idx & 7) << 4))
                    : make_uint4(0, 0, 0, 0);
      reinterpret_cast<uint4*>(wk)[idx] = v;
    }
    __syncwarp();

    const float sc_lo = (k0 + gr < max_n_loc) ? __half2float(__ldg(&idx_sc[k0 + gr])) : 0.f;
    const float sc_hi = (k0 + gr + 8 < max_n_loc) ? __half2float(__ldg(&idx_sc[k0 + gr + 8])) : 0.f;

    const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(wk + gr * kIdxDim);
    const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(wk + (gr + 8) * kIdxDim);
    unsigned a0[4], a1[4], a2[4], a3[4];
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      a0[kt] = kr0[kt * 8 + qd];
      a1[kt] = kr1[kt * 8 + qd];
      a2[kt] = kr0[kt * 8 + 4 + qd];
      a3[kt] = kr1[kt * 8 + 4 + qd];
    }

    for (int r = 0; r < rows; ++r) {
      const int nloc_r = r_nloc[r];
      if (k0 >= nloc_r) continue;
      float s_lo = 0.f, s_hi = 0.f;
      // Read iq_fp8 [rows][32][128] (<=20 KB at R=5) directly from GB10's 24 MiB L2 -> 13 KB SMEM = 100% 1 wave!
      const uint8_t* q_row = reinterpret_cast<const uint8_t*>(iq_fp8 + static_cast<size_t>(r) * kIdxHeads * kIdxDim);
      const float* w_row = iw_sc + static_cast<size_t>(r) * kIdxHeads;
#pragma unroll
      for (int hg = 0; hg < 4; ++hg) {
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t* qb = reinterpret_cast<const uint32_t*>(q_row + (hg * 8 + gr) * kIdxDim);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt)
          mma_e4m3(d, a0[kt], a1[kt], a2[kt], a3[kt], __ldg(&qb[kt * 8 + qd]), __ldg(&qb[kt * 8 + 4 + qd]));
        const float w0 = __ldg(&w_row[hg * 8 + 2 * qd]);
        const float w1 = __ldg(&w_row[hg * 8 + 2 * qd + 1]);
        s_lo = fmaf(fmaxf(d[0], 0.f), w0, fmaf(fmaxf(d[1], 0.f), w1, s_lo));
        s_hi = fmaf(fmaxf(d[2], 0.f), w0, fmaf(fmaxf(d[3], 0.f), w1, s_hi));
      }
      s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 1);
      s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 2);
      s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 1);
      s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 2);
      if (qd == 0) {
        __half* out = scores + static_cast<size_t>(r) * score_stride;
        if (k0 + gr < nloc_r) {
          float v = s_lo * sc_lo;
          __half h = __float2half_rn(fmaxf(-65504.f, fminf(65504.f, v)));
          out[k0 + gr] = h;
          atomicAdd(&s_hist[r * 256 + (orderable_f16(h) >> 8)], 1u);
        }
        if (k0 + gr + 8 < nloc_r) {
          float v = s_hi * sc_hi;
          __half h = __float2half_rn(fmaxf(-65504.f, fminf(65504.f, v)));
          out[k0 + gr + 8] = h;
          atomicAdd(&s_hist[r * 256 + (orderable_f16(h) >> 8)], 1u);
        }
      }
    }
  }

  __syncthreads();
  for (int i = tid; i < rows * 256; i += 128) {
    unsigned c = s_hist[i];
    if (c) atomicAdd(&coarse_hist[i], c);
  }
}

inline size_t dsa_idx_tc_smem(int rows) {
  return 4 * 16 * kIdxDim + static_cast<size_t>(rows) * 256 * sizeof(unsigned);
}

inline void ensure_dsa_idx_tc_smem(int rows) {
  static int max_cfg = 48 * 1024;
  int need = static_cast<int>(dsa_idx_tc_smem(rows));
  if (need > max_cfg) {
    ck(cudaFuncSetAttribute(k_dsa_index_score_fp8_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, need),
       "dsa_idx_tc smem");
    max_cfg = need;
  }
}

// High-batch Prefill FP8 TC Indexer (S up to 64 rows in ONE pass over idx_fp8!).
// Reads iq_fp8 [S][32][128] (<= 256 KB) directly from GB10's 24 MiB L2 cache -> 4x fewer idx_fp8 scans!
__global__ void __launch_bounds__(128)
k_dsa_index_score_fp8_tc_pf(const __nv_fp8_storage_t* __restrict__ iq_fp8,
                            const float* __restrict__ iw_sc,
                            const __nv_fp8_storage_t* __restrict__ idx_fp8,
                            const __half* __restrict__ idx_sc,
                            int pos0, int rows, int rank,
                            __half* __restrict__ scores, int score_stride,
                            unsigned* __restrict__ coarse_hist) {
  const int max_tot = pos0 + rows;
  if (max_tot <= kWindow) return;
  const int max_n_loc = dcp_local_count(max_tot, rank);

  extern __shared__ __align__(16) unsigned char smem[];
  uint8_t* s_k = smem;                                           // 4 * 16 * 128 = 8 KB
  unsigned* s_hist = reinterpret_cast<unsigned*>(s_k + 4 * 16 * kIdxDim);  // rows * 256 * 4 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int qd = lane & 3;

  for (int i = tid; i < rows * 256; i += 128) s_hist[i] = 0u;
  __syncthreads();

  uint8_t* wk = s_k + warp * (16 * kIdxDim);
  const int stride = static_cast<int>(gridDim.x) * 64;
  for (int k0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 16; k0 < max_n_loc; k0 += stride) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      int idx = u * 32 + lane;
      int lk = idx >> 3;
      int gk = k0 + lk;
      uint4 v = (gk < max_n_loc)
                    ? ld_stream_v4<2>(idx_fp8 + static_cast<size_t>(gk) * kIdxDim + ((idx & 7) << 4))
                    : make_uint4(0, 0, 0, 0);
      reinterpret_cast<uint4*>(wk)[idx] = v;
    }
    __syncwarp();

    const float sc_lo = (k0 + gr < max_n_loc) ? __half2float(__ldg(&idx_sc[k0 + gr])) : 0.f;
    const float sc_hi = (k0 + gr + 8 < max_n_loc) ? __half2float(__ldg(&idx_sc[k0 + gr + 8])) : 0.f;

    const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(wk + gr * kIdxDim);
    const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(wk + (gr + 8) * kIdxDim);
    unsigned a0[4], a1[4], a2[4], a3[4];
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      a0[kt] = kr0[kt * 8 + qd];
      a1[kt] = kr1[kt * 8 + qd];
      a2[kt] = kr0[kt * 8 + 4 + qd];
      a3[kt] = kr1[kt * 8 + 4 + qd];
    }

    for (int r = 0; r < rows; ++r) {
      const int tot_r = pos0 + r + 1;
      const int nloc_r = (tot_r > kWindow) ? dcp_local_count(tot_r, rank) : 0;
      if (k0 >= nloc_r) continue;
      float s_lo = 0.f, s_hi = 0.f;
      const uint8_t* q_row = reinterpret_cast<const uint8_t*>(iq_fp8 + static_cast<size_t>(r) * kIdxHeads * kIdxDim);
      const float* w_row = iw_sc + static_cast<size_t>(r) * kIdxHeads;
#pragma unroll
      for (int hg = 0; hg < 4; ++hg) {
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t* qb = reinterpret_cast<const uint32_t*>(q_row + (hg * 8 + gr) * kIdxDim);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt)
          mma_e4m3(d, a0[kt], a1[kt], a2[kt], a3[kt], __ldg(&qb[kt * 8 + qd]), __ldg(&qb[kt * 8 + 4 + qd]));
        const float w0 = __ldg(&w_row[hg * 8 + 2 * qd]);
        const float w1 = __ldg(&w_row[hg * 8 + 2 * qd + 1]);
        s_lo = fmaf(fmaxf(d[0], 0.f), w0, fmaf(fmaxf(d[1], 0.f), w1, s_lo));
        s_hi = fmaf(fmaxf(d[2], 0.f), w0, fmaf(fmaxf(d[3], 0.f), w1, s_hi));
      }
      s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 1);
      s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 2);
      s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 1);
      s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 2);
      if (qd == 0) {
        __half* out = scores + static_cast<size_t>(r) * score_stride;
        if (k0 + gr < nloc_r) {
          float v = s_lo * sc_lo;
          __half h = __float2half_rn(fmaxf(-65504.f, fminf(65504.f, v)));
          out[k0 + gr] = h;
          atomicAdd(&s_hist[r * 256 + (orderable_f16(h) >> 8)], 1u);
        }
        if (k0 + gr + 8 < nloc_r) {
          float v = s_hi * sc_hi;
          __half h = __float2half_rn(fmaxf(-65504.f, fminf(65504.f, v)));
          out[k0 + gr + 8] = h;
          atomicAdd(&s_hist[r * 256 + (orderable_f16(h) >> 8)], 1u);
        }
      }
    }
  }

  __syncthreads();
  for (int i = tid; i < rows * 256; i += 128) {
    unsigned c = s_hist[i];
    if (c) atomicAdd(&coarse_hist[i], c);
  }
}

inline size_t dsa_idx_pf_smem(int rows) {
  return 4 * 16 * kIdxDim + static_cast<size_t>(rows) * 256 * sizeof(unsigned);
}

inline void ensure_dsa_idx_pf_smem(int rows) {
  static int max_cfg = 48 * 1024;
  int need = static_cast<int>(dsa_idx_pf_smem(rows));
  if (need > max_cfg) {
    ck(cudaFuncSetAttribute(k_dsa_index_score_fp8_tc_pf, cudaFuncAttributeMaxDynamicSharedMemorySize, need),
       "dsa_idx_pf smem");
    max_cfg = need;
  }
}

// Wave-5 Register-Pinned-Q FP8 TC Indexer V6 (0.000000 bit-exact, 0 qb loads in 262K loop!):
//   - R=1 (`k_dsa_idx_v6_r1`, 192 CTAs, 128 thr, 9 KB SMEM): all 4 warps pin q[0] in 32 regs, 64 keys/tile!
//   - R=5 (`k_dsa_idx_v6<5>`, 192 CTAs, 160 thr, 9 KB SMEM): 1 warp/row pins q[r], 1.50x faster (-3.9 ms)!
//   - Prefill (`k_dsa_idx_v6_pf<8>`, 96 CTAs, 256 thr, 12 KB SMEM): 2.33x faster on 16K/21.8K!
__global__ void __launch_bounds__(128)
k_dsa_idx_v6_r1(const __nv_fp8_storage_t* __restrict__ iq_fp8, const float* __restrict__ iw_sc,
                const __nv_fp8_storage_t* __restrict__ idx_fp8, const __half* __restrict__ idx_sc,
                const int* __restrict__ d_pos, int rank,
                __half* __restrict__ scores, unsigned* __restrict__ coarse_hist) {
  glm53_pdl::wait();
  const int pos0 = *d_pos;
  const int tot = pos0 + 1;
  if (tot <= kWindow) return;
  const int nloc = dcp_local_count(tot, rank);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int gr = lane >> 2, qd = lane & 3;

  unsigned qb0[4][4], qb1[4][4];
  float w0[4], w1[4];
  const uint8_t* q_row = reinterpret_cast<const uint8_t*>(iq_fp8);
#pragma unroll
  for (int hg = 0; hg < 4; ++hg) {
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(q_row + (hg * 8 + gr) * kIdxDim);
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) { qb0[hg][kt] = qp[kt * 8 + qd]; qb1[hg][kt] = qp[kt * 8 + 4 + qd]; }
    w0[hg] = iw_sc[hg * 8 + 2 * qd];
    w1[hg] = iw_sc[hg * 8 + 2 * qd + 1];
  }

  __shared__ __align__(16) uint8_t s_k[64 * kIdxDim];
  __shared__ float s_sc[64];
  __shared__ unsigned s_hist[256];
  for (int i = tid; i < 256; i += 128) s_hist[i] = 0u;
  __syncthreads();

  constexpr int kTileKeys = 64, kTileV4 = (kTileKeys * kIdxDim) / 16;
  const int stride = static_cast<int>(gridDim.x) * kTileKeys;
  for (int k0 = static_cast<int>(blockIdx.x) * kTileKeys; k0 < nloc; k0 += stride) {
#pragma unroll
    for (int i = tid; i < kTileV4; i += 128) {
      int lk = i >> 3, gk = k0 + lk;
      reinterpret_cast<uint4*>(s_k)[i] = (gk < nloc)
          ? ld_stream_v4<2>(idx_fp8 + static_cast<size_t>(gk) * kIdxDim + ((i & 7) << 4))
          : make_uint4(0, 0, 0, 0);
    }
    if (tid < kTileKeys)
      s_sc[tid] = (k0 + tid < nloc) ? __half2float(__ldg(&idx_sc[k0 + tid])) : 0.f;
    __syncthreads();

    const int kb = k0 + warp * 16;
    if (kb < nloc) {
      const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(s_k + (warp * 16 + gr) * kIdxDim);
      const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(s_k + (warp * 16 + gr + 8) * kIdxDim);
      unsigned a0[4], a1[4], a2[4], a3[4];
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        a0[kt] = kr0[kt * 8 + qd];     a1[kt] = kr1[kt * 8 + qd];
        a2[kt] = kr0[kt * 8 + 4 + qd]; a3[kt] = kr1[kt * 8 + 4 + qd];
      }
      float s_lo = 0.f, s_hi = 0.f;
#pragma unroll
      for (int hg = 0; hg < 4; ++hg) {
        float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kt = 0; kt < 4; ++kt)
          mma_e4m3(d, a0[kt], a1[kt], a2[kt], a3[kt], qb0[hg][kt], qb1[hg][kt]);
        s_lo = fmaf(fmaxf(d[0], 0.f), w0[hg], fmaf(fmaxf(d[1], 0.f), w1[hg], s_lo));
        s_hi = fmaf(fmaxf(d[2], 0.f), w0[hg], fmaf(fmaxf(d[3], 0.f), w1[hg], s_hi));
      }
      s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 1); s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 2);
      s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 1); s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 2);
      int src_lane = (lane & 7) * 4;
      float v_lo = __shfl_sync(0xffffffffu, s_lo * s_sc[warp * 16 + gr], src_lane);
      float v_hi = __shfl_sync(0xffffffffu, s_hi * s_sc[warp * 16 + gr + 8], src_lane);
      float val = (lane < 8) ? v_lo : v_hi;
      if (lane < 16 && kb + lane < nloc) {
        __half h = __float2half_rn(fmaxf(-65504.f, fminf(65504.f, val)));
        asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(scores + kb + lane), "h"(__half_as_ushort(h)));
        int bin = static_cast<int>(orderable_f16(h) >> 8);
        unsigned peers = __match_any_sync(__activemask(), bin);
        if (lane == (__ffs(peers) - 1)) atomicAdd(&s_hist[bin], static_cast<unsigned>(__popc(peers)));
      }
    }
    __syncthreads();
  }
  for (int i = tid; i < 256; i += 128) if (s_hist[i]) atomicAdd(&coarse_hist[i], s_hist[i]);
}

template <int R>
__global__ void __launch_bounds__(R * 32)
k_dsa_idx_v6(const __nv_fp8_storage_t* __restrict__ iq_fp8, const float* __restrict__ iw_sc,
             const __nv_fp8_storage_t* __restrict__ idx_fp8, const __half* __restrict__ idx_sc,
             const int* __restrict__ d_pos, int rank,
             __half* __restrict__ scores, int score_stride, unsigned* __restrict__ coarse_hist) {
  glm53_pdl::wait();
  const int pos0 = *d_pos;
  const int max_tot = pos0 + R;
  if (max_tot <= kWindow) return;
  const int max_n_loc = dcp_local_count(max_tot, rank);
  const int tid = threadIdx.x, r = tid >> 5, lane = tid & 31;
  const int gr = lane >> 2, qd = lane & 3;
  const int tot_r = pos0 + r + 1;
  const int nloc_r = (tot_r > kWindow) ? dcp_local_count(tot_r, rank) : 0;

  unsigned qb0[4][4], qb1[4][4];
  float w0[4], w1[4];
  const uint8_t* q_row = reinterpret_cast<const uint8_t*>(iq_fp8 + static_cast<size_t>(r) * kIdxHeads * kIdxDim);
  const float* w_row = iw_sc + static_cast<size_t>(r) * kIdxHeads;
#pragma unroll
  for (int hg = 0; hg < 4; ++hg) {
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(q_row + (hg * 8 + gr) * kIdxDim);
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) { qb0[hg][kt] = qp[kt * 8 + qd]; qb1[hg][kt] = qp[kt * 8 + 4 + qd]; }
    w0[hg] = w_row[hg * 8 + 2 * qd];
    w1[hg] = w_row[hg * 8 + 2 * qd + 1];
  }

  __shared__ __align__(16) uint8_t s_k[32 * kIdxDim];
  __shared__ float s_sc[32];
  __shared__ unsigned s_hist[R][256];
  for (int i = tid; i < R * 256; i += R * 32) s_hist[i >> 8][i & 255] = 0u;
  __syncthreads();

  constexpr int kTileKeys = 32, kTileV4 = (kTileKeys * kIdxDim) / 16;
  const int stride = static_cast<int>(gridDim.x) * kTileKeys;
  for (int k0 = static_cast<int>(blockIdx.x) * kTileKeys; k0 < max_n_loc; k0 += stride) {
    for (int i = tid; i < kTileV4; i += R * 32) {
      int lk = i >> 3, gk = k0 + lk;
      reinterpret_cast<uint4*>(s_k)[i] = (gk < max_n_loc)
          ? ld_stream_v4<2>(idx_fp8 + static_cast<size_t>(gk) * kIdxDim + ((i & 7) << 4))
          : make_uint4(0, 0, 0, 0);
    }
    if (tid < kTileKeys)
      s_sc[tid] = (k0 + tid < max_n_loc) ? __half2float(__ldg(&idx_sc[k0 + tid])) : 0.f;
    __syncthreads();

    if (k0 < nloc_r) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int kb = k0 + half * 16;
        if (kb >= nloc_r) break;
        const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(s_k + (half * 16 + gr) * kIdxDim);
        const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(s_k + (half * 16 + gr + 8) * kIdxDim);
        unsigned a0[4], a1[4], a2[4], a3[4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          a0[kt] = kr0[kt * 8 + qd];     a1[kt] = kr1[kt * 8 + qd];
          a2[kt] = kr0[kt * 8 + 4 + qd]; a3[kt] = kr1[kt * 8 + 4 + qd];
        }
        float s_lo = 0.f, s_hi = 0.f;
#pragma unroll
        for (int hg = 0; hg < 4; ++hg) {
          float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int kt = 0; kt < 4; ++kt)
            mma_e4m3(d, a0[kt], a1[kt], a2[kt], a3[kt], qb0[hg][kt], qb1[hg][kt]);
          s_lo = fmaf(fmaxf(d[0], 0.f), w0[hg], fmaf(fmaxf(d[1], 0.f), w1[hg], s_lo));
          s_hi = fmaf(fmaxf(d[2], 0.f), w0[hg], fmaf(fmaxf(d[3], 0.f), w1[hg], s_hi));
        }
        s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 1); s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 2);
        s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 1); s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 2);
        int src_lane = (lane & 7) * 4;
        float v_lo = __shfl_sync(0xffffffffu, s_lo * s_sc[half * 16 + gr], src_lane);
        float v_hi = __shfl_sync(0xffffffffu, s_hi * s_sc[half * 16 + gr + 8], src_lane);
        float val = (lane < 8) ? v_lo : v_hi;
        if (lane < 16 && kb + lane < nloc_r) {
          __half h = __float2half_rn(fmaxf(-65504.f, fminf(65504.f, val)));
          asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(scores + static_cast<size_t>(r) * score_stride + kb + lane), "h"(__half_as_ushort(h)));
          int bin = static_cast<int>(orderable_f16(h) >> 8);
          unsigned peers = __match_any_sync(__activemask(), bin);
          if (lane == (__ffs(peers) - 1)) atomicAdd(&s_hist[r][bin], static_cast<unsigned>(__popc(peers)));
        }
      }
    }
    __syncthreads();
  }
  for (int i = tid; i < R * 256; i += R * 32) {
    unsigned c = s_hist[i >> 8][i & 255];
    if (c) atomicAdd(&coarse_hist[i], c);
  }
}

template <int SMax>
__global__ void __launch_bounds__(SMax * 32)
k_dsa_idx_v6_pf(const __nv_fp8_storage_t* __restrict__ iq_fp8, const float* __restrict__ iw_sc,
                const __nv_fp8_storage_t* __restrict__ idx_fp8, const __half* __restrict__ idx_sc,
                int pos0, int rows, int rank,
                __half* __restrict__ scores, int score_stride, unsigned* __restrict__ coarse_hist) {
  const int max_tot = pos0 + rows;
  if (max_tot <= kWindow) return;
  const int max_n_loc = dcp_or_global_count(max_tot, rank);
  const int tid = threadIdx.x, r = tid >> 5, lane = tid & 31;
  const int gr = lane >> 2, qd = lane & 3;
  const bool valid_r = (r < rows);
  const int tot_r = pos0 + r + 1;
  const int nloc_r = (valid_r && tot_r > kWindow) ? dcp_or_global_count(tot_r, rank) : 0;

  unsigned qb0[4][4], qb1[4][4];
  float w0[4], w1[4];
  if (valid_r) {
    const uint8_t* q_row = reinterpret_cast<const uint8_t*>(iq_fp8 + static_cast<size_t>(r) * kIdxHeads * kIdxDim);
    const float* w_row = iw_sc + static_cast<size_t>(r) * kIdxHeads;
#pragma unroll
    for (int hg = 0; hg < 4; ++hg) {
      const uint32_t* qp = reinterpret_cast<const uint32_t*>(q_row + (hg * 8 + gr) * kIdxDim);
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) { qb0[hg][kt] = qp[kt * 8 + qd]; qb1[hg][kt] = qp[kt * 8 + 4 + qd]; }
      w0[hg] = w_row[hg * 8 + 2 * qd];
      w1[hg] = w_row[hg * 8 + 2 * qd + 1];
    }
  }

  __shared__ __align__(16) uint8_t s_k[32 * kIdxDim];
  __shared__ float s_sc[32];
  __shared__ unsigned s_hist[SMax][256];
  for (int i = tid; i < rows * 256; i += SMax * 32) s_hist[i >> 8][i & 255] = 0u;
  __syncthreads();

  constexpr int kTileKeys = 32, kTileV4 = (kTileKeys * kIdxDim) / 16;
  const int stride = static_cast<int>(gridDim.x) * kTileKeys;
  for (int k0 = static_cast<int>(blockIdx.x) * kTileKeys; k0 < max_n_loc; k0 += stride) {
    for (int i = tid; i < kTileV4; i += SMax * 32) {
      int lk = i >> 3, gk = k0 + lk;
      reinterpret_cast<uint4*>(s_k)[i] = (gk < max_n_loc)
          ? ld_stream_v4<2>(idx_fp8 + static_cast<size_t>(gk) * kIdxDim + ((i & 7) << 4))
          : make_uint4(0, 0, 0, 0);
    }
    if (tid < kTileKeys)
      s_sc[tid] = (k0 + tid < max_n_loc) ? __half2float(__ldg(&idx_sc[k0 + tid])) : 0.f;
    __syncthreads();

    if (k0 < nloc_r) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int kb = k0 + half * 16;
        if (kb >= nloc_r) break;
        const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(s_k + (half * 16 + gr) * kIdxDim);
        const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(s_k + (half * 16 + gr + 8) * kIdxDim);
        unsigned a0[4], a1[4], a2[4], a3[4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          a0[kt] = kr0[kt * 8 + qd];     a1[kt] = kr1[kt * 8 + qd];
          a2[kt] = kr0[kt * 8 + 4 + qd]; a3[kt] = kr1[kt * 8 + 4 + qd];
        }
        float s_lo = 0.f, s_hi = 0.f;
#pragma unroll
        for (int hg = 0; hg < 4; ++hg) {
          float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int kt = 0; kt < 4; ++kt)
            mma_e4m3(d, a0[kt], a1[kt], a2[kt], a3[kt], qb0[hg][kt], qb1[hg][kt]);
          s_lo = fmaf(fmaxf(d[0], 0.f), w0[hg], fmaf(fmaxf(d[1], 0.f), w1[hg], s_lo));
          s_hi = fmaf(fmaxf(d[2], 0.f), w0[hg], fmaf(fmaxf(d[3], 0.f), w1[hg], s_hi));
        }
        s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 1); s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 2);
        s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 1); s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 2);
        int src_lane = (lane & 7) * 4;
        float v_lo = __shfl_sync(0xffffffffu, s_lo * s_sc[half * 16 + gr], src_lane);
        float v_hi = __shfl_sync(0xffffffffu, s_hi * s_sc[half * 16 + gr + 8], src_lane);
        float val = (lane < 8) ? v_lo : v_hi;
        if (lane < 16 && kb + lane < nloc_r) {
          __half h = __float2half_rn(fmaxf(-65504.f, fminf(65504.f, val)));
          asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(scores + static_cast<size_t>(r) * score_stride + kb + lane), "h"(__half_as_ushort(h)));
          int bin = static_cast<int>(orderable_f16(h) >> 8);
          unsigned peers = __match_any_sync(__activemask(), bin);
          if (lane == (__ffs(peers) - 1)) atomicAdd(&s_hist[r][bin], static_cast<unsigned>(__popc(peers)));
        }
      }
    }
    __syncthreads();
  }
  for (int i = tid; i < rows * 256; i += SMax * 32) {
    unsigned c = s_hist[i >> 8][i & 255];
    if (c) atomicAdd(&coarse_hist[i], c);
  }
}

// ---------------------------------------------------------------------------
// 3. 2-Stage 48-CTA Parallel Exact Local Top-2048 (~0.35 ms at 1M vs 16 ms!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
k_dsa_top2048_find_cut(const unsigned* __restrict__ coarse_hist, const int* __restrict__ d_pos,
                       int rows, int rank, int* __restrict__ cut_bin, int* __restrict__ gt_cnt,
                       int* __restrict__ cand_count, int* __restrict__ eq_cnt) {
  glm53_pdl::wait();
  const int r = blockIdx.x;
  if (r >= rows || threadIdx.x != 0) return;
  const int tot = *d_pos + r + 1;
  const int n_loc = dcp_or_global_count(tot, rank);
  cand_count[r] = 0;
  eq_cnt[r] = 0;
  if (tot <= kWindow || n_loc <= kWindow) {
    cut_bin[r] = -1;
    gt_cnt[r] = 0;
    return;
  }
  int acc = 0;
  int cb = 0;
  const unsigned* h = coarse_hist + r * 256;
  for (int b = 255; b >= 0; --b) {
    int c = static_cast<int>(h[b]);
    if (acc + c >= kWindow) {
      cb = b;
      break;
    }
    acc += c;
  }
  cut_bin[r] = cb;
  gt_cnt[r] = acc;
}

__global__ void __launch_bounds__(256)
k_dsa_top2048_compact(const __half* __restrict__ scores, int score_stride,
                      const int* __restrict__ d_pos, int rows, int rank,
                      const int* __restrict__ cut_bin,
                      __half* __restrict__ send_scores, int* __restrict__ cand_ids,
                      __half* __restrict__ cand_scores, int* __restrict__ cand_count,
                      int* __restrict__ eq_ids, __half* __restrict__ eq_scores,
                      int* __restrict__ eq_cnt) {
  glm53_pdl::wait();
  const int r = blockIdx.y;
  if (r >= rows) return;
  const int cb = cut_bin[r];
  if (cb < 0) return;
  const int n_loc = dcp_or_global_count(*d_pos + r + 1, rank);
  const __half* sc = scores + static_cast<size_t>(r) * score_stride;
  __half* s_out = send_scores + static_cast<size_t>(r) * kWindow;
  int* id_out = cand_ids + static_cast<size_t>(r) * kWindow;
  __half* sc_out = cand_scores + static_cast<size_t>(r) * kWindow;
  int* e_id = eq_ids + static_cast<size_t>(r) * kMaxEqCand;
  __half* e_sc = eq_scores + static_cast<size_t>(r) * kMaxEqCand;

  const int lane = threadIdx.x & 31;
  const unsigned lower_mask = (1u << lane) - 1u;
  const int n8 = n_loc >> 3;
  const int n8_pad = (n8 + 31) & ~31;
  const int stride = static_cast<int>(gridDim.x) * 256;

  auto emit_warp = [&](bool is_gt, bool is_eq, int p, __half hv) {
    unsigned gt_mask = __ballot_sync(0xffffffffu, is_gt);
    if (gt_mask) {
      int leader = __ffs(gt_mask) - 1;
      int base = 0;
      if (lane == leader) base = atomicAdd(&cand_count[r], __popc(gt_mask));
      base = __shfl_sync(0xffffffffu, base, leader);
      if (is_gt) {
        int pos = base + __popc(gt_mask & lower_mask);
        if (pos < kWindow) {
          id_out[pos] = p;
          sc_out[pos] = hv;
          s_out[pos] = hv;
        }
      }
    }
    unsigned eq_mask = __ballot_sync(0xffffffffu, is_eq);
    if (eq_mask) {
      int leader = __ffs(eq_mask) - 1;
      int base = 0;
      if (lane == leader) base = atomicAdd(&eq_cnt[r], __popc(eq_mask));
      base = __shfl_sync(0xffffffffu, base, leader);
      if (is_eq) {
        int ep = base + __popc(eq_mask & lower_mask);
        if (ep < kMaxEqCand) {
          e_id[ep] = p;
          e_sc[ep] = hv;
        }
      }
    }
  };

  for (int q = static_cast<int>(blockIdx.x) * 256 + threadIdx.x; q < n8_pad; q += stride) {
    const bool valid = (q < n8);
    uint4 hv = valid ? *reinterpret_cast<const uint4*>(sc + q * 8) : make_uint4(0, 0, 0, 0);
    const __half* vals = reinterpret_cast<const __half*>(&hv);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int b = valid ? static_cast<int>(orderable_f16(vals[k]) >> 8) : -2;
      emit_warp(valid && (b > cb), valid && (b == cb), q * 8 + k, vals[k]);
    }
  }
  if (blockIdx.x == 0 && threadIdx.x < (n_loc & 7)) {
    int p = (n8 << 3) + threadIdx.x;
    __half hv = sc[p];
    int b = static_cast<int>(orderable_f16(hv) >> 8);
    if (b > cb) {
      int pos = atomicAdd(&cand_count[r], 1);
      if (pos < kWindow) {
        id_out[pos] = p;
        sc_out[pos] = hv;
        s_out[pos] = hv;
      }
    } else if (b == cb) {
      int ep = atomicAdd(&eq_cnt[r], 1);
      if (ep < kMaxEqCand) {
        e_id[ep] = p;
        e_sc[ep] = hv;
      }
    }
  }
}

__global__ void __launch_bounds__(512)
k_dsa_top2048_finalize(const __half* __restrict__ scores, int score_stride,
                       const int* __restrict__ d_pos, int rows, int rank,
                       const int* __restrict__ cut_bin,
                       const int* __restrict__ eq_ids, const __half* __restrict__ eq_scores,
                       const int* __restrict__ eq_cnt,
                       __half* __restrict__ send_scores, int* __restrict__ cand_ids,
                       __half* __restrict__ cand_scores, int* __restrict__ cand_count) {
  glm53_pdl::wait();
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const int tot = *d_pos + r + 1;
  const int n_loc = dcp_or_global_count(tot, rank);
  __half* s_out = send_scores + static_cast<size_t>(r) * kWindow;
  int* id_out = cand_ids + static_cast<size_t>(r) * kWindow;
  __half* sc_out = cand_scores + static_cast<size_t>(r) * kWindow;

  if (tot <= kWindow) {
    for (int i = tid; i < kWindow; i += 512) {
      id_out[i] = (i < n_loc) ? i : -1;
      sc_out[i] = (i < n_loc) ? __float2half_rn(0.f) : __float2half_rn(-INFINITY);
      s_out[i] = __float2half_rn(-INFINITY);
    }
    if (tid == 0) cand_count[r] = n_loc;
    return;
  }
  if (n_loc <= kWindow) {
    const __half* sc = scores + static_cast<size_t>(r) * score_stride;
    for (int i = tid; i < kWindow; i += 512) {
      if (i < n_loc) {
        __half hv = sc[i];
        id_out[i] = i;
        sc_out[i] = hv;
        s_out[i] = hv;
      } else {
        id_out[i] = -1;
        sc_out[i] = __float2half_rn(-INFINITY);
        s_out[i] = __float2half_rn(-INFINITY);
      }
    }
    if (tid == 0) cand_count[r] = n_loc;
    return;
  }

  const int have = min(cand_count[r], kWindow);
  const int need = kWindow - have;
  const int raw_eq = eq_cnt[r];
  const bool overflow = (raw_eq > kMaxEqCand);
  const int n_eq = min(raw_eq, kMaxEqCand);
  const int cb = cut_bin[r];
  const __half* sc = scores + static_cast<size_t>(r) * score_stride;
  const int* e_id = eq_ids + static_cast<size_t>(r) * kMaxEqCand;
  const __half* e_sc = eq_scores + static_cast<size_t>(r) * kMaxEqCand;
  __shared__ int s_final_cnt;
  if (tid == 0) s_final_cnt = have;
  __syncthreads();

  if (need > 0 && raw_eq > 0) {
    if (!overflow && n_eq <= need) {
      for (int i = tid; i < n_eq; i += 512) {
        __half hv = e_sc[i];
        id_out[have + i] = e_id[i];
        sc_out[have + i] = hv;
        s_out[have + i] = hv;
      }
      if (tid == 0) s_final_cnt = have + n_eq;
    } else {
      __shared__ unsigned hist[256];
      __shared__ unsigned prefix;
      __shared__ unsigned id_prefix, id_mask;
      __shared__ int remaining, id_rem, written;
      if (tid == 0) { prefix = 0u; remaining = need; written = have; }
      if (tid < 256) hist[tid] = 0u;
      __syncthreads();
      const int scan_n = overflow ? n_loc : n_eq;
      // 1-pass 8-bit radix select over low 8 bits of orderable_f16 (top 8 bits already == cb)!
      for (int i = tid; i < scan_n; i += 512) {
        __half hv = overflow ? sc[i] : e_sc[i];
        uint16_t key = orderable_f16(hv);
        if (overflow && static_cast<int>(key >> 8) != cb) continue;
        atomicAdd(&hist[key & 0xffu], 1u);
      }
      __syncthreads();
      if (tid == 0) {
        int acc = 0, digit = 0;
        for (int b = 255; b >= 0; --b) {
          int c = static_cast<int>(hist[b]);
          if (acc + c >= need) {
            remaining = need - acc;
            digit = b;
            break;
          }
          acc += c;
        }
        prefix = static_cast<unsigned>((cb << 8) | digit);
      }
      __syncthreads();
      const uint16_t thresh = static_cast<uint16_t>(prefix);
      const int take_eq = remaining;
      int id_thresh = -1;
      if (take_eq > 0) {
        if (tid == 0) { id_prefix = 0u; id_mask = 0u; id_rem = take_eq; }
        __syncthreads();
        for (int shift = 16; shift >= 0; shift -= 8) {
          if (tid < 256) hist[tid] = 0u;
          __syncthreads();
          for (int i = tid; i < scan_n; i += 512) {
            __half hv = overflow ? sc[i] : e_sc[i];
            if (orderable_f16(hv) != thresh) continue;
            unsigned sid = static_cast<unsigned>(overflow ? i : e_id[i]);
            if ((sid & id_mask) == id_prefix) atomicAdd(&hist[(sid >> shift) & 0xffu], 1u);
          }
          __syncthreads();
          if (tid == 0) {
            int acc = 0;
            for (int b = 0; b < 256; ++b) {
              int c = static_cast<int>(hist[b]);
              if (acc + c >= id_rem) {
                id_rem -= acc;
                id_prefix |= (static_cast<unsigned>(b) << shift);
                id_mask |= (0xffu << shift);
                break;
              }
              acc += c;
            }
          }
          __syncthreads();
        }
        id_thresh = static_cast<int>(id_prefix);
      }
      for (int i = tid; i < scan_n; i += 512) {
        __half hv = overflow ? sc[i] : e_sc[i];
        uint16_t key = orderable_f16(hv);
        if (overflow && static_cast<int>(key >> 8) != cb) continue;
        int sid = overflow ? i : e_id[i];
        bool keep = (key > thresh) || (key == thresh && sid <= id_thresh);
        if (keep) {
          int pos = atomicAdd(&written, 1);
          if (pos < kWindow) {
            id_out[pos] = sid;
            sc_out[pos] = hv;
            s_out[pos] = hv;
          }
        }
      }
      __syncthreads();
      if (tid == 0) s_final_cnt = min(written, kWindow);
    }
  }
  __syncthreads();
  const int cnt = min(s_final_cnt, kWindow);
  if (rank < 0) {
    // Wave-6M: Deterministic ascending sort for local24 (<=64K) prefill so FlashMLA online softmax
    // is 100% invariant to 48-CTA atomicAdd order (fixes non-deterministic 21.8K NiH retrieval!).
    __shared__ int s_ids[kWindow];
    for (int i = tid; i < kWindow; i += 512) s_ids[i] = (i < cnt) ? id_out[i] : 0x7fffffff;
    __syncthreads();
    int m_pow = 1;
    while (m_pow < cnt) m_pow <<= 1;
    const int lane = tid & 31;
    for (int k_sz = 2; k_sz <= m_pow; k_sz <<= 1) {
      for (int j_sz = k_sz >> 1; j_sz >= 32; j_sz >>= 1) {
        for (int i = tid; i < m_pow; i += 512) {
          int ixj = i ^ j_sz;
          if (ixj > i) {
            int a = s_ids[i], b = s_ids[ixj];
            bool asc = ((i & k_sz) == 0);
            if ((asc && a > b) || (!asc && a < b)) {
              s_ids[i] = b;
              s_ids[ixj] = a;
            }
          }
        }
        __syncthreads();
      }
      const int j_top = min(k_sz >> 1, 16);
      for (int base = (tid & ~31); base < m_pow; base += 512) {
        int i = base + lane;
        int v = s_ids[i];
        bool asc = ((i & k_sz) == 0);
        for (int j_sz = j_top; j_sz > 0; j_sz >>= 1) {
          int o = __shfl_xor_sync(0xffffffffu, v, j_sz);
          bool keep_lo = ((lane & j_sz) == 0) ? asc : !asc;
          v = keep_lo ? min(v, o) : max(v, o);
        }
        s_ids[i] = v;
      }
      __syncthreads();
    }
    for (int i = tid; i < kWindow; i += 512) {
      id_out[i] = (i < cnt) ? s_ids[i] : -1;
      if (i >= cnt) {
        sc_out[i] = __float2half_rn(-INFINITY);
        s_out[i] = __float2half_rn(-INFINITY);
      }
    }
  } else {
    for (int i = cnt + tid; i < kWindow; i += 512) {
      id_out[i] = -1;
      sc_out[i] = __float2half_rn(-INFINITY);
      s_out[i] = __float2half_rn(-INFINITY);
    }
  }
  if (tid == 0) cand_count[r] = cnt;
}

// ---------------------------------------------------------------------------
// 4. 1-CTA Exact Global Top-2048 Merge across 4 ranks (4 x 2048 = 8192 F16 scores)
//    Filters this rank's `cand_ids` down to ONLY those in global Top-2048!
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(512)
k_dsa_global_top2048(const __half* __restrict__ gathered_scores,  // [4][R][2048] F16
                     const int* __restrict__ cand_ids,            // [R][2048]
                     const __half* __restrict__ cand_scores,      // [R][2048]
                     const int* __restrict__ cand_count,          // [R]
                     const int* __restrict__ d_pos, int rows, int rank,
                     int* __restrict__ final_ids,                 // [R][2048]
                     int* __restrict__ final_count) {             // [R]
  glm53_pdl::wait();
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const int total_toks = *d_pos + r + 1;
  const int* c_ids = cand_ids + static_cast<size_t>(r) * kWindow;
  int* out_ids = final_ids + static_cast<size_t>(r) * kWindow;

  if (total_toks <= kWindow) {
    int n_loc = cand_count[r];
    for (int i = tid; i < n_loc; i += 512) out_ids[i] = c_ids[i];
    if (tid == 0) final_count[r] = n_loc;
    return;
  }

  // Stage all 4 x 2048 = 8192 orderable uint16 keys into SMEM (16 KiB!).
  __shared__ uint16_t keys[kWorld * kWindow];
  __shared__ unsigned hist[256];
  __shared__ unsigned prefix, prefix_mask;
  __shared__ int remaining, my_eq_quota, written;

  const size_t rank_stride = static_cast<size_t>(rows) * kWindow;
  for (int i = tid; i < (kWorld * kWindow) / 8; i += 512) {
    int p = i >> 8;
    int j8 = (i & 255) << 3;
    uint4 hv = *reinterpret_cast<const uint4*>(
        gathered_scores + p * rank_stride + static_cast<size_t>(r) * kWindow + j8);
    const __half* hp = reinterpret_cast<const __half*>(&hv);
    uint16_t* kp = keys + p * kWindow + j8;
#pragma unroll
    for (int u = 0; u < 8; ++u) kp[u] = orderable_f16(hp[u]);
  }
  if (tid == 0) { prefix = 0; prefix_mask = 0; remaining = kWindow; written = 0; my_eq_quota = 0; }
  __syncthreads();

  // 2-pass 8-bit Radix Select over 8192 uint16 keys in SMEM (~2 microseconds!).
  for (int shift = 8; shift >= 0; shift -= 8) {
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < kWorld * kWindow; i += 512) {
      unsigned k = keys[i];
      if ((k & prefix_mask) == prefix)
        atomicAdd(&hist[(k >> shift) & 0xffu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      int need = remaining;
      int digit = 255;
      for (; digit > 0; --digit) {
        if (static_cast<int>(hist[digit]) >= need) break;
        need -= static_cast<int>(hist[digit]);
      }
      remaining = need;
      prefix |= static_cast<unsigned>(digit) << shift;
      prefix_mask |= 0xffu << shift;
    }
    __syncthreads();
  }

  const uint16_t kstar = static_cast<uint16_t>(prefix);
  // Deterministic tie-break on == kstar across ranks 0..3: lower rank takes first up to `remaining`.
  __shared__ int eq_per_rank[kWorld];
  if (tid < kWorld) eq_per_rank[tid] = 0;
  __syncthreads();
  for (int i = tid; i < kWorld * kWindow; i += 512) {
    if (keys[i] == kstar) atomicAdd(&eq_per_rank[i >> 11], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int rem = remaining;
    for (int p = 0; p < rank; ++p)
      rem = max(0, rem - eq_per_rank[p]);
    my_eq_quota = min(rem, eq_per_rank[rank]);
  }
  __syncthreads();

  // Compact this rank's surviving local slot IDs into SMEM, breaking FP16 score ties
  // deterministically by smallest `c_ids[i]` (3-pass 24-bit radix select -> 0 atomic race!),
  // then sort ascending for 100% deterministic AR==SPEC parity + sequential DRAM KV locality!
  const int my_cnt = cand_count[r];
  const uint16_t* my_keys = keys + rank * kWindow;
  __shared__ int s_ids[kWindow];
  __shared__ unsigned id_prefix, id_mask;
  __shared__ int id_rem;
  int id_thresh = -1;
  if (my_eq_quota > 0) {
    if (my_eq_quota >= eq_per_rank[rank]) {
      id_thresh = 0x7fffffff;
    } else {
      if (tid == 0) { id_prefix = 0u; id_mask = 0u; id_rem = my_eq_quota; }
      __syncthreads();
      for (int shift = 16; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < my_cnt; i += 512) {
          if (my_keys[i] != kstar) continue;
          unsigned sid = static_cast<unsigned>(c_ids[i]);
          if ((sid & id_mask) == id_prefix) atomicAdd(&hist[(sid >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
          int acc = 0;
          for (int b = 0; b < 256; ++b) {
            int c = static_cast<int>(hist[b]);
            if (acc + c >= id_rem) {
              id_rem -= acc;
              id_prefix |= (static_cast<unsigned>(b) << shift);
              id_mask |= (0xffu << shift);
              break;
            }
            acc += c;
          }
        }
        __syncthreads();
      }
      id_thresh = static_cast<int>(id_prefix);
    }
  }
  for (int i = tid; i < kWindow; i += 512) s_ids[i] = 0x7fffffff;
  __syncthreads();
  for (int i = tid; i < my_cnt; i += 512) {
    uint16_t k = my_keys[i];
    bool keep = (k > kstar) || (k == kstar && c_ids[i] <= id_thresh);
    if (keep) {
      int dst = atomicAdd(&written, 1);
      if (dst < kWindow) s_ids[dst] = c_ids[i];
    }
  }
  __syncthreads();
  const int n_final = min(written, kWindow);
  // Wave-6B Warp-Shuffle Bitonic Sort over next power-of-two `m_pow <= 2048` (eliminates 45/66 barriers!).
  int m_pow = 1;
  while (m_pow < n_final) m_pow <<= 1;
  const int lane = tid & 31;
  for (int k_sz = 2; k_sz <= m_pow; k_sz <<= 1) {
    for (int j_sz = k_sz >> 1; j_sz >= 32; j_sz >>= 1) {
      for (int i = tid; i < m_pow; i += 512) {
        int ixj = i ^ j_sz;
        if (ixj > i) {
          int a = s_ids[i], b = s_ids[ixj];
          bool asc = ((i & k_sz) == 0);
          if ((asc && a > b) || (!asc && a < b)) {
            s_ids[i] = b;
            s_ids[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
    const int j_top = min(k_sz >> 1, 16);
    for (int base = (tid & ~31); base < m_pow; base += 512) {
      int i = base + lane;
      int v = s_ids[i];
      bool asc = ((i & k_sz) == 0);
      for (int j_sz = j_top; j_sz > 0; j_sz >>= 1) {
        int o = __shfl_xor_sync(0xffffffffu, v, j_sz);
        bool keep_lo = ((lane & j_sz) == 0) ? asc : !asc;
        v = keep_lo ? min(v, o) : max(v, o);
      }
      s_ids[i] = v;
    }
    __syncthreads();
  }
  for (int i = tid; i < n_final; i += 512) out_ids[i] = s_ids[i];
  if (tid == 0) final_count[r] = n_final;
}

// Wave-6C Fused RDMA Collect + Global Top-2048 Merge (kills 24 collect_copy launches + recv_scores roundtrip!).
__global__ void __launch_bounds__(512)
k_dsa_global_top2048_rdma(const __half* __restrict__ own_scores,  // [R][2048] F16
                          RdmaFabricDevView rdma,
                          const int* __restrict__ cand_ids,       // [R][2048]
                          const int* __restrict__ cand_count,     // [R]
                          const int* __restrict__ d_pos, int rows,
                          int* __restrict__ final_ids,            // [R][2048]
                          int* __restrict__ final_count) {        // [R]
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

  const int total_toks = *d_pos + r + 1;
  const int* c_ids = cand_ids + static_cast<size_t>(r) * kWindow;
  int* out_ids = final_ids + static_cast<size_t>(r) * kWindow;
  if (total_toks <= kWindow) {
    int n_loc = cand_count[r];
    for (int i = tid; i < n_loc; i += 512) out_ids[i] = c_ids[i];
    if (tid == 0) final_count[r] = n_loc;
    return;
  }

  __shared__ uint16_t keys[kWorld * kWindow];
  __shared__ unsigned hist[256];
  __shared__ unsigned prefix, prefix_mask;
  __shared__ int remaining, my_eq_quota, written;

  const uint4* ptrs[kWorld];
#pragma unroll
  for (std::uint32_t p = 0; p < kWorld; ++p) {
    ptrs[p] = (p == rdma.rank)
                  ? reinterpret_cast<const uint4*>(own_scores)
                  : reinterpret_cast<const uint4*>(
                        rdma.recv_ring + (static_cast<std::size_t>(slot) * kWorld + p) * rdma.max_bytes);
  }
  const std::size_t row_u4 = static_cast<std::size_t>(r) * (kWindow / 8);
  for (int i = tid; i < (kWorld * kWindow) / 8; i += 512) {
    std::uint32_t p = static_cast<std::uint32_t>(i >> 8);
    int u = i & 255;
    uint4 hv = (p == rdma.rank) ? ptrs[p][row_u4 + u] : __ldcv(ptrs[p] + row_u4 + u);
    const __half* hp = reinterpret_cast<const __half*>(&hv);
    uint16_t* kp = keys + p * kWindow + (u << 3);
#pragma unroll
    for (int k = 0; k < 8; ++k) kp[k] = orderable_f16(hp[k]);
  }
  if (tid == 0) { prefix = 0; prefix_mask = 0; remaining = kWindow; written = 0; my_eq_quota = 0; }
  __syncthreads();

  for (int shift = 8; shift >= 0; shift -= 8) {
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < kWorld * kWindow; i += 512) {
      unsigned k = keys[i];
      if ((k & prefix_mask) == prefix) atomicAdd(&hist[(k >> shift) & 0xffu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      int need = remaining;
      int digit = 255;
      for (; digit > 0; --digit) {
        if (static_cast<int>(hist[digit]) >= need) break;
        need -= static_cast<int>(hist[digit]);
      }
      remaining = need;
      prefix |= static_cast<unsigned>(digit) << shift;
      prefix_mask |= 0xffu << shift;
    }
    __syncthreads();
  }

  const uint16_t kstar = static_cast<uint16_t>(prefix);
  const int rank = static_cast<int>(rdma.rank);
  __shared__ int eq_per_rank[kWorld];
  if (tid < kWorld) eq_per_rank[tid] = 0;
  __syncthreads();
  for (int i = tid; i < kWorld * kWindow; i += 512)
    if (keys[i] == kstar) atomicAdd(&eq_per_rank[i >> 11], 1);
  __syncthreads();
  if (tid == 0) {
    int rem = remaining;
    for (int p = 0; p < rank; ++p) rem = max(0, rem - eq_per_rank[p]);
    my_eq_quota = min(rem, eq_per_rank[rank]);
  }
  __syncthreads();

  const int my_cnt = cand_count[r];
  const uint16_t* my_keys = keys + rank * kWindow;
  __shared__ int s_ids[kWindow];
  __shared__ unsigned id_prefix, id_mask;
  __shared__ int id_rem;
  int id_thresh = -1;
  if (my_eq_quota > 0) {
    if (my_eq_quota >= eq_per_rank[rank]) {
      id_thresh = 0x7fffffff;
    } else {
      if (tid == 0) { id_prefix = 0u; id_mask = 0u; id_rem = my_eq_quota; }
      __syncthreads();
      for (int shift = 16; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < my_cnt; i += 512) {
          if (my_keys[i] != kstar) continue;
          unsigned sid = static_cast<unsigned>(c_ids[i]);
          if ((sid & id_mask) == id_prefix) atomicAdd(&hist[(sid >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
          int acc = 0;
          for (int b = 0; b < 256; ++b) {
            int c = static_cast<int>(hist[b]);
            if (acc + c >= id_rem) {
              id_rem -= acc;
              id_prefix |= (static_cast<unsigned>(b) << shift);
              id_mask |= (0xffu << shift);
              break;
            }
            acc += c;
          }
        }
        __syncthreads();
      }
      id_thresh = static_cast<int>(id_prefix);
    }
  }
  for (int i = tid; i < kWindow; i += 512) s_ids[i] = 0x7fffffff;
  __syncthreads();
  for (int i = tid; i < my_cnt; i += 512) {
    uint16_t k = my_keys[i];
    bool keep = (k > kstar) || (k == kstar && c_ids[i] <= id_thresh);
    if (keep) {
      int dst = atomicAdd(&written, 1);
      if (dst < kWindow) s_ids[dst] = c_ids[i];
    }
  }
  __syncthreads();
  const int n_final = min(written, kWindow);
  int m_pow = 1;
  while (m_pow < n_final) m_pow <<= 1;
  const int lane = tid & 31;
  for (int k_sz = 2; k_sz <= m_pow; k_sz <<= 1) {
    for (int j_sz = k_sz >> 1; j_sz >= 32; j_sz >>= 1) {
      for (int i = tid; i < m_pow; i += 512) {
        int ixj = i ^ j_sz;
        if (ixj > i) {
          int a = s_ids[i], b = s_ids[ixj];
          bool asc = ((i & k_sz) == 0);
          if ((asc && a > b) || (!asc && a < b)) { s_ids[i] = b; s_ids[ixj] = a; }
        }
      }
      __syncthreads();
    }
    const int j_top = min(k_sz >> 1, 16);
    for (int base = (tid & ~31); base < m_pow; base += 512) {
      int i = base + lane;
      int v = s_ids[i];
      bool asc = ((i & k_sz) == 0);
      for (int j_sz = j_top; j_sz > 0; j_sz >>= 1) {
        int o = __shfl_xor_sync(0xffffffffu, v, j_sz);
        bool keep_lo = ((lane & j_sz) == 0) ? asc : !asc;
        v = keep_lo ? min(v, o) : max(v, o);
      }
      s_ids[i] = v;
    }
    __syncthreads();
  }
  for (int i = tid; i < n_final; i += 512) out_ids[i] = s_ids[i];
  if (tid == 0) final_count[r] = n_final;
}

// ---------------------------------------------------------------------------
// 5. Q-Absorb (Q8 kv_b_K) & Pack [q_latent(512), q_pe(64)] BF16 for Q-AllGather
// ---------------------------------------------------------------------------
// qb: [R][kLocalHeads][192] BF16 -> q_abs_local: [R][kLocalHeads][576] BF16
// Grid: (kCdim / 64, kLocalHeads, R), 256 threads (64 cols x 4 d-groups)
__global__ void __launch_bounds__(256)
k_dsa_q_absorb_q8(const BF* __restrict__ qb, const int8_t* __restrict__ kvb_w,
                  const __half* __restrict__ kvb_sc, int rows,
                  BF* __restrict__ q_abs_local) {
  glm53_pdl::wait();
  const int r = blockIdx.z;
  if (r >= rows) return;
  const int h = blockIdx.y;
  const int c = blockIdx.x * 64 + (threadIdx.x & 63);
  const int g = threadIdx.x >> 6;  // 0..3 -> 32 d-rows each (4*32 = 128)
  const BF* q_head = qb + (static_cast<size_t>(r) * kLocalHeads + h) * (kDim + kRope);
  const int row_base = h * 2 * kDim;
  float acc = 0.f;
  const int d0 = g * 32;
#pragma unroll 8
  for (int d = d0; d < d0 + 32; ++d) {
    float qv = __bfloat162float(q_head[d]) * __half2float(kvb_sc[row_base + d]);
    acc = fmaf(qv, float(kvb_w[static_cast<size_t>(row_base + d) * kCdim + c]), acc);
  }
  __shared__ float part[4][64];
  part[g][threadIdx.x & 63] = acc;
  __syncthreads();
  if (g == 0) {
    int i = threadIdx.x;
    float tot = (part[0][i] + part[1][i]) + (part[2][i] + part[3][i]);
    BF* dst = q_abs_local + (static_cast<size_t>(r) * kLocalHeads + h) * kKvWidth;
    dst[c] = __float2bfloat16_rn(tot);
    // Block 0 also copies the 64-dim q_pe right after the 512-dim latent!
    if (blockIdx.x == 0)
      dst[kCdim + i] = q_head[kDim + i];
  }
}

// Wave-6L Vectorized char4 Q-Absorb + Direct Own Write + Coalesced uint4 RDMA Stage + Doorbell!
// Grid: dim3(2, kLocalHeads, R) = 48 CTAs (R=1, 1 exact wave on 48 SMs!), 256 threads (4 d-groups x 64 char4 = 256 cols).
// Bit-exact 0.00e+00 vs k_dsa_q_absorb_q8 (identical d=g*32..g*32+31 order & (p0+p1)+(p2+p3) reduction!).
// Eliminates 24 k_v2_stage_gather launches + 24 q_abs_local HBM roundtrips + 4x redundant q_head/kvb_sc reads!
__global__ void __launch_bounds__(256, 2)
k_dsa_q_absorb_q8_stage(const BF* __restrict__ qb, const int8_t* __restrict__ kvb_w,
                        const __half* __restrict__ kvb_sc, int rows,
                        BF* __restrict__ q_abs_all, RdmaFabricDevView rdma) {
  glm53_pdl::wait();
  const int r = blockIdx.z;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int g = tid >> 6;   // 0..3 -> 32 d-rows each
  const int lc = tid & 63;  // 0..63 -> 4 contiguous cols = 256 cols/CTA!
  const int col4 = blockIdx.x * 256 + lc * 4;
  __shared__ std::uint64_t s_seq;
  __shared__ float s_q[kDim];
  __shared__ float part[4][256];
  __shared__ __align__(16) BF s_out[256];
  const BF* q_head = qb + (static_cast<size_t>(r) * kLocalHeads + h) * (kDim + kRope);
  const int row_base = h * 2 * kDim;
  if (tid == 0) {
    const std::uint64_t q = *rdma.seq + 1;
    const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
    if (q > rdma.slots)
      for (std::uint32_t i = 1; v2_load_sys(rdma.sent + slot) + rdma.slots < q; ++i)
        if ((i & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
    s_seq = q;
    if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)
      v2_store_relaxed_sys(rdma.sizes + slot,
                           static_cast<std::uint64_t>(rows) * kLocalHeads * kKvWidth * sizeof(BF));
  }
  if (tid < kDim)
    s_q[tid] = __bfloat162float(q_head[tid]) * __half2float(kvb_sc[row_base + tid]);
  __syncthreads();

  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  const int d0 = g * 32;
#pragma unroll 8
  for (int d = d0; d < d0 + 32; ++d) {
    const float qv = s_q[d];
    const char4 wv = __ldg(reinterpret_cast<const char4*>(kvb_w + static_cast<size_t>(row_base + d) * kCdim + col4));
    a0 = fmaf(qv, float(wv.x), a0);
    a1 = fmaf(qv, float(wv.y), a1);
    a2 = fmaf(qv, float(wv.z), a2);
    a3 = fmaf(qv, float(wv.w), a3);
  }
  part[g][lc * 4 + 0] = a0;
  part[g][lc * 4 + 1] = a1;
  part[g][lc * 4 + 2] = a2;
  part[g][lc * 4 + 3] = a3;
  __syncthreads();

  {
    float tot = (part[0][tid] + part[1][tid]) + (part[2][tid] + part[3][tid]);
    s_out[tid] = __float2bfloat16_rn(tot);
  }
  __syncthreads();

  const std::uint64_t q = s_seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  const size_t q_rank_elems = static_cast<size_t>(rows) * kLocalHeads * kKvWidth;
  BF* own_dst = q_abs_all + static_cast<size_t>(rdma.rank) * q_rank_elems +
                (static_cast<size_t>(r) * kLocalHeads + h) * kKvWidth;
  BF* send_dst = reinterpret_cast<BF*>(rdma.send_ring + static_cast<std::size_t>(slot) * rdma.max_bytes) +
                 (static_cast<size_t>(r) * kLocalHeads + h) * kKvWidth;
  if (tid < 32) {
    uint4 v = reinterpret_cast<const uint4*>(s_out)[tid];
    const int c_off = blockIdx.x * 256 + tid * 8;
    *reinterpret_cast<uint4*>(own_dst + c_off) = v;
    *reinterpret_cast<uint4*>(send_dst + c_off) = v;
  } else if (blockIdx.x == 0 && tid < 40) {
    const int u = tid - 32;
    uint4 v = *reinterpret_cast<const uint4*>(q_head + kDim + u * 8);
    *reinterpret_cast<uint4*>(own_dst + kCdim + u * 8) = v;
    *reinterpret_cast<uint4*>(send_dst + kCdim + u * 8) = v;
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    const unsigned total_ctas = gridDim.x * gridDim.y * gridDim.z;
    if (v2_atom_add_acq_rel_u32(rdma.staged, 1U) == total_ctas - 1) {
      __threadfence_system();
      *rdma.staged = 0U;
      *rdma.seq_mut = q;
      v2_store_relaxed_sys(rdma.doorbell, q);
    }
  }
}

// ---------------------------------------------------------------------------
// 6. FlashMLA Tensor Core Attention over Rank's M_r Local FP8 KV Tokens!
//    Uses mma.sync.aligned.m16n8k16 over 6 head-groups (6 x 16 = 96 heads)
//    x split-K chunks (online softmax) -> outputs local (O_r[R,96,512] BF16, lse_r[R,96] FP32)!
// ---------------------------------------------------------------------------
// q_all_gathered: [4][R][24][576] BF16 (directly from RdmaGather recv buffer!)
// Helper: head h = (h / 24) * R * 24 + r * 24 + (h % 24)
constexpr int kMlaSplit = 4;      // Wave-6C optimal split count (2.06x faster R=5 -> -1.43 ms, unified R1==R5 exact!)
constexpr int kMlaMaxSplit = 16;  // Max splits allocated (R=1 -> 16*3*1 = 48 CTAs = 100% GB10 SMs!)
constexpr int kMlaSub = 16;       // 16 tokens per tile in SMEM
// All-to-All slice layout: each rank owns 24 heads -> 24*512*2 + 24*4 = 24,672 B (exact multiple of 16B!).
constexpr size_t kDcpSliceRowBytes = kLocalHeads * kCdim * sizeof(BF) + kLocalHeads * sizeof(float);  // 24,672 B
constexpr size_t kMlaSplit2Smem =
    sizeof(__half) * (2 * 16 * (kKvWidth + 8) + kMlaSub * (kKvWidth + 8) + 2 * 16 * 24) +
    sizeof(float) * (2 * 4 * 16 * 16 + 2 * 3 * 16) + sizeof(int) * kMlaSub;

// Wave-5 Register-Resident-Q + ldmatrix.x4.trans + Warp-Parallel Softmax FlashMLA FP8!
// Shrinks SMEM from 65.8 KB -> 28.5 KB (2 CTAs/SM!), 1.49x faster decode R=5, 2.47x faster prefill, 0.000000 exact!
constexpr size_t kMlaV5Smem =
    sizeof(__half) * (kMlaSub * (kKvWidth + 8) + 2 * 16 * 24) +
    sizeof(float) * (2 * 4 * 16 * 16 + 2 * 3 * 16) + sizeof(int) * kMlaSub;

__global__ void __launch_bounds__(256, 2)
k_dsa_flash_mla_fp8_split2_v5(
    const BF* __restrict__ q_gathered,
    int rows, int n_splits,
    const __nv_fp8_storage_t* __restrict__ kv_fp8,
    const __half* __restrict__ kv_sc,
    const BF* __restrict__ k_pe,
    const int* __restrict__ final_ids,
    const int* __restrict__ final_count,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o) {
  glm53_pdl::wait();
  const int r = blockIdx.z;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const int g_idx = tid >> 7;
  const int ltid = tid & 127;
  const int lw = ltid >> 5;
  const int lane = ltid & 31, gr = lane >> 2, qd = lane & 3;
  const int hg = static_cast<int>(blockIdx.y) * 2 + g_idx;
  const int sp = blockIdx.x;
  const int m_tot = final_count[r];
  const int chunk = (m_tot + n_splits - 1) / n_splits;
  const int t_begin = sp * chunk;
  const int t_end = min(m_tot, t_begin + chunk);

  if (t_begin >= t_end) {
    if (ltid < 16) {
      int h = hg * 16 + ltid;
      part_m[(r * n_splits + sp) * kHeads + h] = -INFINITY;
      part_l[(r * n_splits + sp) * kHeads + h] = 0.f;
    }
    return;
  }

  constexpr int kPadQ = kKvWidth + 8;  // 584
  extern __shared__ __align__(16) unsigned char smem[];
  __half* kv = reinterpret_cast<__half*>(smem);
  __half* pb_all = kv + kMlaSub * kPadQ;
  float* sp_red_all = reinterpret_cast<float*>(pb_all + 2 * 16 * 24);
  float* m_all = sp_red_all + 2 * 4 * 16 * 16;
  float* l_all = m_all + 2 * 16;
  float* al_all = l_all + 2 * 16;
  int* tok = reinterpret_cast<int*>(al_all + 2 * 16);

  __half* pb = pb_all + g_idx * 16 * 24;
  float* sp_red = sp_red_all + g_idx * 4 * 16 * 16;
  float* m_s = m_all + g_idx * 16;
  float* l_s = l_all + g_idx * 16;
  float* al_s = al_all + g_idx * 16;

  unsigned q_reg[9][4];
  const int k_start = lw * 144;
  {
    const size_t q_rank_stride = static_cast<size_t>(rows) * kLocalHeads * kKvWidth;
    const int h0 = hg * 16 + gr, h1 = h0 + 8;
    const BF* qsrc0 = q_gathered + (h0 / kLocalHeads) * q_rank_stride +
                      (static_cast<size_t>(r) * kLocalHeads + (h0 % kLocalHeads)) * kKvWidth;
    const BF* qsrc1 = q_gathered + (h1 / kLocalHeads) * q_rank_stride +
                      (static_cast<size_t>(r) * kLocalHeads + (h1 % kLocalHeads)) * kKvWidth;
#pragma unroll
    for (int ki = 0; ki < 9; ++ki) {
      int k = k_start + ki * 16;
      q_reg[ki][0] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc0 + k + 2 * qd));
      q_reg[ki][1] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc1 + k + 2 * qd));
      q_reg[ki][2] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc0 + k + 8 + 2 * qd));
      q_reg[ki][3] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc1 + k + 8 + 2 * qd));
    }
  }
  if (ltid < 16) { m_s[ltid] = -INFINITY; l_s[ltid] = 0.f; }

  float o[16][4];
#pragma unroll
  for (int t = 0; t < 16; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.f;
  const int* r_ids = final_ids + static_cast<size_t>(r) * kWindow;
  const float q_scale = rsqrtf(float(kDim + kRope));

  for (int base = t_begin; base < t_end; base += kMlaSub) {
    __syncthreads();
    if (tid < kMlaSub) tok[tid] = (base + tid < t_end) ? r_ids[base + tid] : -1;
    __syncthreads();

    for (int i = tid; i < kMlaSub * (kCdim / 8); i += 256) {
      int t = i / (kCdim / 8), c8 = (i % (kCdim / 8)) * 8, slot = tok[t];
      if (slot >= 0) {
        uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(kv_fp8 + static_cast<size_t>(slot) * kCdim + c8));
        __half bsc_h = __ldg(&kv_sc[static_cast<size_t>(slot) * 4 + (c8 >> 7)]);
        __half2 bsc2 = __halves2half2(bsc_h, bsc_h);
        __half2_raw r0v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x & 0xffffu), __NV_E4M3);
        __half2_raw r1v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x >> 16), __NV_E4M3);
        __half2_raw r2v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y & 0xffffu), __NV_E4M3);
        __half2_raw r3v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y >> 16), __NV_E4M3);
        __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&r0v), bsc2);
        __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&r1v), bsc2);
        __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&r2v), bsc2);
        __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&r3v), bsc2);
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(
            *reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
            *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    if (tid < 128) {
      int t = tid >> 3, c8 = (tid & 7) * 8, slot = tok[t];
      if (slot >= 0) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(k_pe + static_cast<size_t>(slot) * kRope + c8));
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(
            bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ki = 0; ki < 9; ++ki) {
      int k = k_start + ki * 16;
      unsigned b0, b1, b2, b3;
      ldmatrix_x2(b0, b1, &kv[(lane & 7) * kPadQ + k + ((lane >> 3) & 1) * 8]);
      ldmatrix_x2(b2, b3, &kv[(8 + (lane & 7)) * kPadQ + k + ((lane >> 3) & 1) * 8]);
      mma_f16(s0, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b0, b1);
      mma_f16(s1, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b2, b3);
    }
    sp_red[(lw * 16 + gr) * 16 + 2 * qd]         = s0[0];
    sp_red[(lw * 16 + gr) * 16 + 2 * qd + 1]     = s0[1];
    sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd]     = s0[2];
    sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd + 1] = s0[3];
    sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd]     = s1[0];
    sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd + 1] = s1[1];
    sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd] = s1[2];
    sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd + 1] = s1[3];
    __syncthreads();

    {
      const int lh = ltid >> 3, tp = (ltid & 7) * 2;
      float v0 = (tok[tp] >= 0) ? ((sp_red[(0 * 16 + lh) * 16 + tp] + sp_red[(1 * 16 + lh) * 16 + tp]) +
                                   (sp_red[(2 * 16 + lh) * 16 + tp] + sp_red[(3 * 16 + lh) * 16 + tp])) * q_scale : -INFINITY;
      float v1 = (tok[tp + 1] >= 0) ? ((sp_red[(0 * 16 + lh) * 16 + tp + 1] + sp_red[(1 * 16 + lh) * 16 + tp + 1]) +
                                       (sp_red[(2 * 16 + lh) * 16 + tp + 1] + sp_red[(3 * 16 + lh) * 16 + tp + 1])) * q_scale : -INFINITY;
      float mx = fmaxf(v0, v1);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      float m_old = m_s[lh];
      mx = fmaxf(m_old, mx);
      float p0 = (tok[tp] >= 0) ? expf(v0 - mx) : 0.f;
      float p1 = (tok[tp + 1] >= 0) ? expf(v1 - mx) : 0.f;
      *reinterpret_cast<__half2*>(&pb[lh * 24 + tp]) = __floats2half2_rn(p0, p1);
      float lp = p0 + p1;
      lp += __shfl_xor_sync(0xffffffffu, lp, 1);
      lp += __shfl_xor_sync(0xffffffffu, lp, 2);
      lp += __shfl_xor_sync(0xffffffffu, lp, 4);
      if ((ltid & 7) == 0) {
        float alpha = (m_old == -INFINITY) ? 0.f : expf(m_old - mx);
        al_s[lh] = alpha;
        m_s[lh] = mx;
        l_s[lh] = l_s[lh] * alpha + lp;
      }
    }
    __syncthreads();

    const float a0 = al_s[gr], a1 = al_s[gr + 8];
#pragma unroll
    for (int t = 0; t < 16; ++t) { o[t][0] *= a0; o[t][1] *= a0; o[t][2] *= a1; o[t][3] *= a1; }
    unsigned pa0 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 2 * qd]);
    unsigned pa1 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 2 * qd]);
    unsigned pa2 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 8 + 2 * qd]);
    unsigned pa3 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 8 + 2 * qd]);
    const int col_base = lw * 128;
    const int ld_row = lane & 15, ld_c8 = (lane >> 4) * 8;
#pragma unroll
    for (int t = 0; t < 16; t += 2) {
      unsigned vb0, vb1, vb2, vb3;
      ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &kv[ld_row * kPadQ + col_base + t * 8 + ld_c8]);
      mma_f16(o[t],     pa0, pa1, pa2, pa3, vb0, vb1);
      mma_f16(o[t + 1], pa0, pa1, pa2, pa3, vb2, vb3);
    }
  }

  if (ltid < 16) {
    int h = hg * 16 + ltid;
    part_m[(r * n_splits + sp) * kHeads + h] = m_s[ltid];
    part_l[(r * n_splits + sp) * kHeads + h] = l_s[ltid];
  }
  const int col_base = lw * 128;
  float* obase = part_o + (static_cast<size_t>(r) * n_splits + sp) * kHeads * kCdim;
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    int c = col_base + t * 8 + 2 * qd;
    obase[(hg * 16 + gr) * kCdim + c]         = o[t][0];
    obase[(hg * 16 + gr) * kCdim + c + 1]     = o[t][1];
    obase[(hg * 16 + gr + 8) * kCdim + c]     = o[t][2];
    obase[(hg * 16 + gr + 8) * kCdim + c + 1] = o[t][3];
  }
}

// Wave-4 2-Head-Group (32 Heads) Shared-KV Split-K Decode FlashMLA FP8!
// Grid: (n_splits, 3, R), 256 threads -> 2x less KV HBM & 2x less FP8 dequant!
__global__ void __launch_bounds__(256)
k_dsa_flash_mla_fp8_split2(
    const BF* __restrict__ q_gathered,  // [4][R][24][576] BF16
    int rows, int n_splits,
    const __nv_fp8_storage_t* __restrict__ kv_fp8,
    const __half* __restrict__ kv_sc,
    const BF* __restrict__ k_pe,
    const int* __restrict__ final_ids,    // [R][2048]
    const int* __restrict__ final_count,  // [R]
    float* __restrict__ part_m,           // [R][n_splits][96]
    float* __restrict__ part_l,           // [R][n_splits][96]
    float* __restrict__ part_o) {         // [R][n_splits][96][512]
  glm53_pdl::wait();
  const int r = blockIdx.z;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const int g_idx = tid >> 7;         // 0 or 1
  const int ltid = tid & 127;         // 0..127
  const int lw = ltid >> 5;           // 0..3
  const int lane = ltid & 31;
  const int gr = lane >> 2;
  const int qd = lane & 3;
  const int hg = static_cast<int>(blockIdx.y) * 2 + g_idx;  // 0..5
  const int sp = blockIdx.x;
  const int m_tot = final_count[r];
  const int chunk = (m_tot + n_splits - 1) / n_splits;
  const int t_begin = sp * chunk;
  const int t_end = min(m_tot, t_begin + chunk);

  if (t_begin >= t_end) {
    if (ltid < 16) {
      int h = hg * 16 + ltid;
      part_m[(r * n_splits + sp) * kHeads + h] = -INFINITY;
      part_l[(r * n_splits + sp) * kHeads + h] = 0.f;
    }
    return;
  }

  constexpr int kPadQ = kKvWidth + 8;  // 584
  extern __shared__ __align__(16) unsigned char smem[];
  __half* ql_all = reinterpret_cast<__half*>(smem);
  __half* kv = ql_all + 2 * 16 * kPadQ;
  __half* pb_all = kv + kMlaSub * kPadQ;
  float* sp_red_all = reinterpret_cast<float*>(pb_all + 2 * 16 * 24);
  float* m_all = sp_red_all + 2 * 4 * 16 * 16;
  float* l_all = m_all + 2 * 16;
  float* al_all = l_all + 2 * 16;
  int* tok = reinterpret_cast<int*>(al_all + 2 * 16);

  __half* ql = ql_all + g_idx * 16 * kPadQ;
  __half* pb = pb_all + g_idx * 16 * 24;
  float* sp_red = sp_red_all + g_idx * 4 * 16 * 16;
  float* m_s = m_all + g_idx * 16;
  float* l_s = l_all + g_idx * 16;
  float* al_s = al_all + g_idx * 16;

  const size_t q_rank_stride = static_cast<size_t>(rows) * kLocalHeads * kKvWidth;
  for (int i = ltid; i < 16 * (kKvWidth / 8); i += 128) {
    int lh = i / (kKvWidth / 8);
    int c8 = (i % (kKvWidth / 8)) * 8;
    int h = hg * 16 + lh;
    int p = h / kLocalHeads;
    int hl = h % kLocalHeads;
    const BF* qsrc = q_gathered + p * q_rank_stride +
                     (static_cast<size_t>(r) * kLocalHeads + hl) * kKvWidth + c8;
    uint4 v = *reinterpret_cast<const uint4*>(qsrc);
    *reinterpret_cast<uint4*>(&ql[lh * kPadQ + c8]) = make_uint4(
        bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
  }
  if (ltid < 16) { m_s[ltid] = -INFINITY; l_s[ltid] = 0.f; }

  float o[16][4];
#pragma unroll
  for (int t = 0; t < 16; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.f;

  const int* r_ids = final_ids + static_cast<size_t>(r) * kWindow;
  const float q_scale = rsqrtf(float(kDim + kRope));

  for (int base = t_begin; base < t_end; base += kMlaSub) {
    __syncthreads();
    if (tid < kMlaSub) tok[tid] = (base + tid < t_end) ? r_ids[base + tid] : -1;
    __syncthreads();

    for (int i = tid; i < kMlaSub * (kCdim / 8); i += 256) {
      int t = i / (kCdim / 8);
      int c8 = (i % (kCdim / 8)) * 8;
      int slot = tok[t];
      if (slot >= 0) {
        uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(kv_fp8 + static_cast<size_t>(slot) * kCdim + c8));
        __half bsc_h = __ldg(&kv_sc[static_cast<size_t>(slot) * 4 + (c8 >> 7)]);
        __half2 bsc2 = __halves2half2(bsc_h, bsc_h);
        __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x & 0xffffu), __NV_E4M3);
        __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x >> 16), __NV_E4M3);
        __half2_raw r2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y & 0xffffu), __NV_E4M3);
        __half2_raw r3 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y >> 16), __NV_E4M3);
        __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&r0), bsc2);
        __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&r1), bsc2);
        __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&r2), bsc2);
        __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&r3), bsc2);
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(
            *reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
            *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    if (tid < 128) {
      int t = tid >> 3;
      int c8 = (tid & 7) * 8;
      int slot = tok[t];
      if (slot >= 0) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(k_pe + static_cast<size_t>(slot) * kRope + c8));
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(
            bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    float s0[4] = {0.f, 0.f, 0.f, 0.f};
    float s1[4] = {0.f, 0.f, 0.f, 0.f};
    const int k_start = lw * 144;
    for (int k = k_start; k < k_start + 144; k += 16) {
      unsigned a0 = *reinterpret_cast<const unsigned*>(&ql[gr * kPadQ + k + 2 * qd]);
      unsigned a1 = *reinterpret_cast<const unsigned*>(&ql[(gr + 8) * kPadQ + k + 2 * qd]);
      unsigned a2 = *reinterpret_cast<const unsigned*>(&ql[gr * kPadQ + k + 8 + 2 * qd]);
      unsigned a3 = *reinterpret_cast<const unsigned*>(&ql[(gr + 8) * kPadQ + k + 8 + 2 * qd]);
      unsigned b0 = *reinterpret_cast<const unsigned*>(&kv[gr * kPadQ + k + 2 * qd]);
      unsigned b1 = *reinterpret_cast<const unsigned*>(&kv[gr * kPadQ + k + 8 + 2 * qd]);
      mma_f16(s0, a0, a1, a2, a3, b0, b1);
      unsigned b2 = *reinterpret_cast<const unsigned*>(&kv[(gr + 8) * kPadQ + k + 2 * qd]);
      unsigned b3 = *reinterpret_cast<const unsigned*>(&kv[(gr + 8) * kPadQ + k + 8 + 2 * qd]);
      mma_f16(s1, a0, a1, a2, a3, b2, b3);
    }
    sp_red[(lw * 16 + gr) * 16 + 2 * qd] = s0[0];
    sp_red[(lw * 16 + gr) * 16 + 2 * qd + 1] = s0[1];
    sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd] = s0[2];
    sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd + 1] = s0[3];
    sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd] = s1[0];
    sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd + 1] = s1[1];
    sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd] = s1[2];
    sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd + 1] = s1[3];
    __syncthreads();

    if (ltid < 16) {
      const int lh = ltid;
      float row_s[16];
      float mx = m_s[lh];
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        if (tok[t] >= 0) {
          float v = ((sp_red[(0 * 16 + lh) * 16 + t] + sp_red[(1 * 16 + lh) * 16 + t]) +
                     (sp_red[(2 * 16 + lh) * 16 + t] + sp_red[(3 * 16 + lh) * 16 + t])) * q_scale;
          row_s[t] = v;
          mx = fmaxf(mx, v);
        } else {
          row_s[t] = -INFINITY;
        }
      }
      float alpha = (m_s[lh] == -INFINITY) ? 0.f : expf(m_s[lh] - mx);
      al_s[lh] = alpha;
      float l_new = l_s[lh] * alpha;
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        float p = (tok[t] >= 0) ? expf(row_s[t] - mx) : 0.f;
        pb[lh * 24 + t] = __float2half_rn(p);
        l_new += p;
      }
      m_s[lh] = mx;
      l_s[lh] = l_new;
    }
    __syncthreads();

    const float a0 = al_s[gr], a1 = al_s[gr + 8];
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      o[t][0] *= a0; o[t][1] *= a0;
      o[t][2] *= a1; o[t][3] *= a1;
    }
    unsigned pa0 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 2 * qd]);
    unsigned pa1 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 2 * qd]);
    unsigned pa2 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 8 + 2 * qd]);
    unsigned pa3 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 8 + 2 * qd]);
    const int col_base = lw * 128;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      int col = col_base + t * 8 + gr;
      __half k00 = kv[(2 * qd) * kPadQ + col];
      __half k01 = kv[(2 * qd + 1) * kPadQ + col];
      __half k10 = kv[(8 + 2 * qd) * kPadQ + col];
      __half k11 = kv[(9 + 2 * qd) * kPadQ + col];
      unsigned vb0 = static_cast<unsigned>(__half_as_ushort(k00)) |
                     (static_cast<unsigned>(__half_as_ushort(k01)) << 16);
      unsigned vb1 = static_cast<unsigned>(__half_as_ushort(k10)) |
                     (static_cast<unsigned>(__half_as_ushort(k11)) << 16);
      mma_f16(o[t], pa0, pa1, pa2, pa3, vb0, vb1);
    }
  }

  if (ltid < 16) {
    int h = hg * 16 + ltid;
    part_m[(r * n_splits + sp) * kHeads + h] = m_s[ltid];
    part_l[(r * n_splits + sp) * kHeads + h] = l_s[ltid];
  }
  const int col_base = lw * 128;
  float* obase = part_o + (static_cast<size_t>(r) * n_splits + sp) * kHeads * kCdim;
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    int c = col_base + t * 8 + 2 * qd;
    obase[(hg * 16 + gr) * kCdim + c] = o[t][0];
    obase[(hg * 16 + gr) * kCdim + c + 1] = o[t][1];
    obase[(hg * 16 + gr + 8) * kCdim + c] = o[t][2];
    obase[(hg * 16 + gr + 8) * kCdim + c + 1] = o[t][3];
  }
}

__global__ void __launch_bounds__(128)
k_dsa_flash_mla_fp8_split(
    const BF* __restrict__ q_gathered,  // [4][R][24][576] BF16
    int rows,
    const __nv_fp8_storage_t* __restrict__ kv_fp8,
    const __half* __restrict__ kv_sc,
    const BF* __restrict__ k_pe,
    const int* __restrict__ final_ids,    // [R][2048]
    const int* __restrict__ final_count,  // [R]
    float* __restrict__ part_m,           // [R][kMlaSplit][96]
    float* __restrict__ part_l,           // [R][kMlaSplit][96]
    float* __restrict__ part_o) {         // [R][kMlaSplit][96][512]
  glm53_pdl::wait();
  const int r = blockIdx.z;
  if (r >= rows) return;
  const int hg = blockIdx.y;        // 0..5 -> 16 heads [hg*16 .. hg*16+15]
  const int sp = blockIdx.x;        // 0..kMlaSplit-1
  const int m_tot = final_count[r];
  const int chunk = (m_tot + kMlaSplit - 1) / kMlaSplit;
  const int t_begin = sp * chunk;
  const int t_end = min(m_tot, t_begin + chunk);

  if (t_begin >= t_end) {
    if (threadIdx.x < 16) {
      int h = hg * 16 + threadIdx.x;
      part_m[(r * kMlaSplit + sp) * kHeads + h] = -INFINITY;
      part_l[(r * kMlaSplit + sp) * kHeads + h] = 0.f;
    }
    return;
  }

  // Shared memory layout:
  //   ql[16][584] BF16  (~18.7 KB)  — 16 heads x (512 + 64) padded by 8
  //   kv[16][584] BF16  (~18.7 KB)  — 16 tokens x (512 + 64) dequantized from FP8
  //   pb[16][24]  BF16  (768 B)     — 16 heads x 16 probs padded
  //   sc[16][16]  FP32  (1 KB)      — 16 heads x 16 scores
  //   tok[16]     int   (64 B)
  //   m_s[16], l_s[16], al_s[16] FP32
  // Total SMEM = ~39.5 KB (fits easily with 4+ blocks/SM on GB10!).
  constexpr int kPadQ = kKvWidth + 8;  // 584
  extern __shared__ __align__(16) unsigned char smem[];
  __half* ql = reinterpret_cast<__half*>(smem);
  __half* kv = ql + 16 * kPadQ;
  __half* pb = kv + kMlaSub * kPadQ;
  float* sc = reinterpret_cast<float*>(pb + 16 * 24);
  float* m_s = sc + 16 * 16;
  float* l_s = m_s + 16;
  float* al_s = l_s + 16;
  int* tok = reinterpret_cast<int*>(al_s + 16);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int qd = lane & 3;

  // Stage 16 heads of Q from gathered [4][R][24][576] BF16 -> FP16 ONCE!
  const size_t q_rank_stride = static_cast<size_t>(rows) * kLocalHeads * kKvWidth;
  for (int i = tid; i < 16 * (kKvWidth / 8); i += 128) {
    int lh = i / (kKvWidth / 8);
    int c8 = (i % (kKvWidth / 8)) * 8;
    int h = hg * 16 + lh;
    int p = h / kLocalHeads;
    int hl = h % kLocalHeads;
    const BF* qsrc = q_gathered + p * q_rank_stride +
                     (static_cast<size_t>(r) * kLocalHeads + hl) * kKvWidth + c8;
    uint4 v = *reinterpret_cast<const uint4*>(qsrc);
    *reinterpret_cast<uint4*>(&ql[lh * kPadQ + c8]) = make_uint4(
        bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
  }
  if (tid < 16) { m_s[tid] = -INFINITY; l_s[tid] = 0.f; }

  float o[16][4];
#pragma unroll
  for (int t = 0; t < 16; ++t)
    o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.f;

  const int* r_ids = final_ids + static_cast<size_t>(r) * kWindow;
  const float q_scale = rsqrtf(float(kDim + kRope));  // 1 / sqrt(192)

  for (int base = t_begin; base < t_end; base += kMlaSub) {
    __syncthreads();
    if (tid < kMlaSub)
      tok[tid] = (base + tid < t_end) ? r_ids[base + tid] : -1;
    __syncthreads();

    // Load & 1-op dequantize 16 tokens x 512 FP8 -> FP16 via __hmul2(__nv_cvt_fp8x2_to_halfraw2, bsc2)!
    for (int i = tid; i < kMlaSub * (kCdim / 8); i += 128) {
      int t = i / (kCdim / 8);
      int c8 = (i % (kCdim / 8)) * 8;
      int slot = tok[t];
      if (slot >= 0) {
        uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(
            kv_fp8 + static_cast<size_t>(slot) * kCdim + c8));
        __half bsc_h = __ldg(&kv_sc[static_cast<size_t>(slot) * 4 + (c8 >> 7)]);
        __half2 bsc2 = __halves2half2(bsc_h, bsc_h);
        __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x & 0xffffu), __NV_E4M3);
        __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x >> 16), __NV_E4M3);
        __half2_raw r2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y & 0xffffu), __NV_E4M3);
        __half2_raw r3 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y >> 16), __NV_E4M3);
        __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&r0), bsc2);
        __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&r1), bsc2);
        __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&r2), bsc2);
        __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&r3), bsc2);
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(
            *reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
            *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    {
      int t = tid >> 3;
      int c8 = (tid & 7) * 8;
      int slot = tok[t];
      if (slot >= 0) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(k_pe + static_cast<size_t>(slot) * kRope + c8));
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(
            bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    float s0[4] = {0.f, 0.f, 0.f, 0.f};
    float s1[4] = {0.f, 0.f, 0.f, 0.f};
    const int k_start = warp * 144;
    const int k_end = k_start + 144;
    for (int k = k_start; k < k_end; k += 16) {
      unsigned a0 = *reinterpret_cast<const unsigned*>(&ql[gr * kPadQ + k + 2 * qd]);
      unsigned a1 = *reinterpret_cast<const unsigned*>(&ql[(gr + 8) * kPadQ + k + 2 * qd]);
      unsigned a2 = *reinterpret_cast<const unsigned*>(&ql[gr * kPadQ + k + 8 + 2 * qd]);
      unsigned a3 = *reinterpret_cast<const unsigned*>(&ql[(gr + 8) * kPadQ + k + 8 + 2 * qd]);
      unsigned b0 = *reinterpret_cast<const unsigned*>(&kv[gr * kPadQ + k + 2 * qd]);
      unsigned b1 = *reinterpret_cast<const unsigned*>(&kv[gr * kPadQ + k + 8 + 2 * qd]);
      mma_f16(s0, a0, a1, a2, a3, b0, b1);
      unsigned b2 = *reinterpret_cast<const unsigned*>(&kv[(gr + 8) * kPadQ + k + 2 * qd]);
      unsigned b3 = *reinterpret_cast<const unsigned*>(&kv[(gr + 8) * kPadQ + k + 8 + 2 * qd]);
      mma_f16(s1, a0, a1, a2, a3, b2, b3);
    }
    __shared__ float sp_red[4][16][16];
    sp_red[warp][gr][2 * qd] = s0[0];
    sp_red[warp][gr][2 * qd + 1] = s0[1];
    sp_red[warp][gr + 8][2 * qd] = s0[2];
    sp_red[warp][gr + 8][2 * qd + 1] = s0[3];
    sp_red[warp][gr][8 + 2 * qd] = s1[0];
    sp_red[warp][gr][8 + 2 * qd + 1] = s1[1];
    sp_red[warp][gr + 8][8 + 2 * qd] = s1[2];
    sp_red[warp][gr + 8][8 + 2 * qd + 1] = s1[3];
    __syncthreads();

    if (tid < 16) {
      const int lh = tid;
      float row_s[16];
      float mx = m_s[lh];
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        if (tok[t] >= 0) {
          float v = ((sp_red[0][lh][t] + sp_red[1][lh][t]) + (sp_red[2][lh][t] + sp_red[3][lh][t])) * q_scale;
          row_s[t] = v;
          mx = fmaxf(mx, v);
        } else {
          row_s[t] = -INFINITY;
        }
      }
      float alpha = (m_s[lh] == -INFINITY) ? 0.f : expf(m_s[lh] - mx);
      al_s[lh] = alpha;
      float l_new = l_s[lh] * alpha;
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        float p = (tok[t] >= 0) ? expf(row_s[t] - mx) : 0.f;
        pb[lh * 24 + t] = __float2half_rn(p);
        l_new += p;
      }
      m_s[lh] = mx;
      l_s[lh] = l_new;
    }
    __syncthreads();

    const float a0 = al_s[gr], a1 = al_s[gr + 8];
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      o[t][0] *= a0; o[t][1] *= a0;
      o[t][2] *= a1; o[t][3] *= a1;
    }

    unsigned pa0 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 2 * qd]);
    unsigned pa1 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 2 * qd]);
    unsigned pa2 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 8 + 2 * qd]);
    unsigned pa3 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 8 + 2 * qd]);

    const int col_base = warp * 128;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      int col = col_base + t * 8 + gr;
      __half k00 = kv[(2 * qd) * kPadQ + col];
      __half k01 = kv[(2 * qd + 1) * kPadQ + col];
      __half k10 = kv[(8 + 2 * qd) * kPadQ + col];
      __half k11 = kv[(9 + 2 * qd) * kPadQ + col];
      unsigned vb0 = static_cast<unsigned>(__half_as_ushort(k00)) |
                     (static_cast<unsigned>(__half_as_ushort(k01)) << 16);
      unsigned vb1 = static_cast<unsigned>(__half_as_ushort(k10)) |
                     (static_cast<unsigned>(__half_as_ushort(k11)) << 16);
      mma_f16(o[t], pa0, pa1, pa2, pa3, vb0, vb1);
    }
  }

  // Write split-K partial (m, l, unnormalized o) to part_m / part_l / part_o!
  if (tid < 16) {
    int h = hg * 16 + tid;
    part_m[(r * kMlaSplit + sp) * kHeads + h] = m_s[tid];
    part_l[(r * kMlaSplit + sp) * kHeads + h] = l_s[tid];
  }
  const int col_base = warp * 128;
  float* obase = part_o + (static_cast<size_t>(r) * kMlaSplit + sp) * kHeads * kCdim;
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    int c = col_base + t * 8 + 2 * qd;
    obase[(hg * 16 + gr) * kCdim + c] = o[t][0];
    obase[(hg * 16 + gr) * kCdim + c + 1] = o[t][1];
    obase[(hg * 16 + gr + 8) * kCdim + c] = o[t][2];
    obase[(hg * 16 + gr + 8) * kCdim + c + 1] = o[t][3];
  }
}

// Merge local kMlaSplit splits into packed RDMA send buffer:
//   Each row r: O_local[96][512] BF16 followed by lse_local[96] FP32!
//   Size per row = 96*512*2 + 96*4 = 98,688 bytes (rounded to 98,704 B, 16-byte aligned).
constexpr size_t kDcpRowBytes = kHeads * kCdim * sizeof(BF) + kHeads * sizeof(float);  // 98,688 B

// Wave-6L Fused Local Split Merge + Direct Coalesced uint4 A2A RDMA Stage + Doorbell!
// Eliminates 24 k_v2_stage_a2a launches + 3/4 of dcp_send HBM traffic (0.00e+00 bit-exact!).
__global__ void __launch_bounds__(256)
k_dsa_merge_local_splits_a2a_stage(const float* __restrict__ part_m, const float* __restrict__ part_l,
                                   const float* __restrict__ part_o, int rows, int n_splits,
                                   uint8_t* __restrict__ own_send_buf, RdmaFabricDevView rdma) {
  glm53_pdl::wait();
  const int h = blockIdx.x;
  const int r = blockIdx.y;
  const int tid = threadIdx.x;
  __shared__ std::uint64_t s_seq;
  __shared__ __align__(16) BF s_o[kCdim];
  const std::size_t slice_bytes = static_cast<std::size_t>(rows) * kDcpSliceRowBytes;
  if (tid == 0) {
    const std::uint64_t q = *rdma.seq + 1;
    const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
    if (q > rdma.slots)
      for (std::uint32_t i = 1; v2_load_sys(rdma.sent + slot) + rdma.slots < q; ++i)
        if ((i & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
    s_seq = q;
    if (blockIdx.x == 0 && blockIdx.y == 0)
      v2_store_relaxed_sys(rdma.sizes + slot, static_cast<std::uint64_t>(slice_bytes) | (std::uint64_t{1} << 63));
  }
  __syncthreads();

  float ms[kMlaMaxSplit], ls[kMlaMaxSplit];
  float mx = -INFINITY;
  for (int sp = 0; sp < n_splits; ++sp) {
    ms[sp] = part_m[(r * n_splits + sp) * kHeads + h];
    ls[sp] = part_l[(r * n_splits + sp) * kHeads + h];
    mx = fmaxf(mx, ms[sp]);
  }
  float lsum = 0.f;
  float w[kMlaMaxSplit];
  for (int sp = 0; sp < n_splits; ++sp) {
    w[sp] = (ms[sp] == -INFINITY) ? 0.f : expf(ms[sp] - mx);
    lsum += ls[sp] * w[sp];
  }
  const float inv_l = (lsum > 0.f) ? (1.f / lsum) : 0.f;
  const float lse = (lsum > 0.f) ? (mx + logf(lsum)) : -INFINITY;

  for (int c = tid; c < kCdim; c += 256) {
    float acc = 0.f;
    for (int sp = 0; sp < n_splits; ++sp) {
      if (w[sp] > 0.f)
        acc = fmaf(w[sp],
                   part_o[((static_cast<size_t>(r) * n_splits + sp) * kHeads + h) * kCdim + c],
                   acc);
    }
    s_o[c] = __float2bfloat16_rn(acc * inv_l);
  }
  __syncthreads();

  const std::uint64_t q = s_seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  const std::uint32_t dst_r = static_cast<std::uint32_t>(h / kLocalHeads);
  const int hl = h % kLocalHeads;
  uint8_t* row_ptr =
      (dst_r == rdma.rank)
          ? (own_send_buf + (static_cast<size_t>(dst_r) * rows + r) * kDcpSliceRowBytes)
          : (reinterpret_cast<uint8_t*>(rdma.send_ring + static_cast<std::size_t>(slot) * rdma.max_bytes) +
             static_cast<std::size_t>(dst_r) * slice_bytes + static_cast<std::size_t>(r) * kDcpSliceRowBytes);
  BF* o_out = reinterpret_cast<BF*>(row_ptr) + hl * kCdim;
  float* lse_out = reinterpret_cast<float*>(row_ptr + kLocalHeads * kCdim * sizeof(BF));
  if (tid < 64)
    reinterpret_cast<uint4*>(o_out)[tid] = reinterpret_cast<const uint4*>(s_o)[tid];
  if (tid == 0) lse_out[hl] = lse;
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    const unsigned total_ctas = gridDim.x * gridDim.y;
    if (v2_atom_add_acq_rel_u32(rdma.staged, 1U) == total_ctas - 1) {
      __threadfence_system();
      *rdma.staged = 0U;
      *rdma.seq_mut = q;
      v2_store_relaxed_sys(rdma.doorbell, q);
    }
  }
}

__global__ void __launch_bounds__(256)
k_dsa_merge_local_splits_a2a(const float* __restrict__ part_m, const float* __restrict__ part_l,
                             const float* __restrict__ part_o, int rows, int n_splits,
                             uint8_t* __restrict__ send_buf) {
  glm53_pdl::wait();
  const int h = blockIdx.x;
  const int r = blockIdx.y;
  if (r >= rows || h >= kHeads) return;
  const int tid = threadIdx.x;

  float ms[kMlaMaxSplit], ls[kMlaMaxSplit];
  float mx = -INFINITY;
  for (int sp = 0; sp < n_splits; ++sp) {
    ms[sp] = part_m[(r * n_splits + sp) * kHeads + h];
    ls[sp] = part_l[(r * n_splits + sp) * kHeads + h];
    mx = fmaxf(mx, ms[sp]);
  }
  float lsum = 0.f;
  float w[kMlaMaxSplit];
  for (int sp = 0; sp < n_splits; ++sp) {
    w[sp] = (ms[sp] == -INFINITY) ? 0.f : expf(ms[sp] - mx);
    lsum += ls[sp] * w[sp];
  }
  const float inv_l = (lsum > 0.f) ? (1.f / lsum) : 0.f;
  const float lse = (lsum > 0.f) ? (mx + logf(lsum)) : -INFINITY;

  const int dst_r = h / kLocalHeads;
  const int hl = h % kLocalHeads;
  uint8_t* row_ptr = send_buf + (static_cast<size_t>(dst_r) * rows + r) * kDcpSliceRowBytes;
  BF* o_out = reinterpret_cast<BF*>(row_ptr) + hl * kCdim;
  float* lse_out = reinterpret_cast<float*>(row_ptr + kLocalHeads * kCdim * sizeof(BF));
  if (tid == 0) lse_out[hl] = lse;

  for (int c = tid; c < kCdim; c += 256) {
    float acc = 0.f;
    for (int sp = 0; sp < n_splits; ++sp) {
      if (w[sp] > 0.f)
        acc = fmaf(w[sp],
                   part_o[((static_cast<size_t>(r) * n_splits + sp) * kHeads + h) * kCdim + c],
                   acc);
    }
    o_out[c] = __float2bfloat16_rn(acc * inv_l);
  }
}

__global__ void __launch_bounds__(256)
k_dsa_merge_local_splits(const float* __restrict__ part_m, const float* __restrict__ part_l,
                         const float* __restrict__ part_o, int rows,
                         uint8_t* __restrict__ send_buf) {
  glm53_pdl::wait();
  const int h = blockIdx.x;
  const int r = blockIdx.y;
  if (r >= rows || h >= kHeads) return;
  const int tid = threadIdx.x;

  float ms[kMlaSplit], ls[kMlaSplit];
  float mx = -INFINITY;
#pragma unroll
  for (int sp = 0; sp < kMlaSplit; ++sp) {
    ms[sp] = part_m[(r * kMlaSplit + sp) * kHeads + h];
    ls[sp] = part_l[(r * kMlaSplit + sp) * kHeads + h];
    mx = fmaxf(mx, ms[sp]);
  }
  float lsum = 0.f;
  float w[kMlaSplit];
#pragma unroll
  for (int sp = 0; sp < kMlaSplit; ++sp) {
    w[sp] = (ms[sp] == -INFINITY) ? 0.f : expf(ms[sp] - mx);
    lsum += ls[sp] * w[sp];
  }
  const float inv_l = (lsum > 0.f) ? (1.f / lsum) : 0.f;
  const float lse = (lsum > 0.f) ? (mx + logf(lsum)) : -INFINITY;

  uint8_t* row_ptr = send_buf + static_cast<size_t>(r) * kDcpRowBytes;
  BF* o_out = reinterpret_cast<BF*>(row_ptr) + h * kCdim;
  float* lse_out = reinterpret_cast<float*>(row_ptr + kHeads * kCdim * sizeof(BF));
  if (tid == 0) lse_out[h] = lse;

  for (int c = tid; c < kCdim; c += 256) {
    float acc = 0.f;
#pragma unroll
    for (int sp = 0; sp < kMlaSplit; ++sp) {
      if (w[sp] > 0.f)
        acc = fmaf(w[sp],
                   part_o[((static_cast<size_t>(r) * kMlaSplit + sp) * kHeads + h) * kCdim + c],
                   acc);
    }
    o_out[c] = __float2bfloat16_rn(acc * inv_l);
  }
}

// Single-split Prefill FlashMLA FP8: processes ALL S rows (e.g. 256) in ONE launch!
// Reads directly from full-chunk q_gathered [4][n_tot][24][576] at row offset t0,
// writes packed (O_local[96][512] BF16, lse[96] FP32) directly into dcp_send [S][kDcpRowBytes]!
// When final_ids == nullptr (pos <= kWindow), attends directly to local slots [0..dcp_local_count-1]!
__global__ void __launch_bounds__(128)
k_dsa_flash_mla_fp8_prefill(
    const BF* __restrict__ q_gathered,    // [4][n_tot][24][576] BF16
    int n_tot, int t0, int S, int pos0, int rank,
    const __nv_fp8_storage_t* __restrict__ kv_fp8,
    const __half* __restrict__ kv_sc,
    const BF* __restrict__ k_pe,
    const int* __restrict__ final_ids,    // [S][2048] or nullptr for direct dense <= 2048
    const int* __restrict__ final_count,  // [S] or nullptr
    uint8_t* __restrict__ dcp_send) {     // [S * kDcpRowBytes]
  const int r = blockIdx.y;  // 0..S-1
  const int hg = blockIdx.x; // 0..5
  if (r >= S) return;
  const int m_tot = final_count ? final_count[r] : dcp_local_count(pos0 + t0 + r + 1, rank);
  const int tid = threadIdx.x;
  uint8_t* row_ptr = dcp_send + static_cast<size_t>(r) * kDcpRowBytes;
  BF* o_row_base = reinterpret_cast<BF*>(row_ptr);
  float* lse_out = reinterpret_cast<float*>(row_ptr + kHeads * kCdim * sizeof(BF));

  if (m_tot <= 0) {
    if (tid < 16) lse_out[hg * 16 + tid] = -INFINITY;
    for (int i = tid; i < 16 * kCdim; i += 128)
      o_row_base[(hg * 16 + i / kCdim) * kCdim + (i % kCdim)] = __float2bfloat16_rn(0.f);
    return;
  }

  constexpr int kPadQ = kKvWidth + 8;  // 584
  extern __shared__ __align__(16) unsigned char smem[];
  __half* ql = reinterpret_cast<__half*>(smem);
  __half* kv = ql + 16 * kPadQ;
  __half* pb = kv + kMlaSub * kPadQ;
  float* sc = reinterpret_cast<float*>(pb + 16 * 24);
  float* m_s = sc + 16 * 16;
  float* l_s = m_s + 16;
  float* al_s = l_s + 16;
  int* tok = reinterpret_cast<int*>(al_s + 16);

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int qd = lane & 3;

  const size_t q_rank_stride = static_cast<size_t>(n_tot) * kLocalHeads * kKvWidth;
  for (int i = tid; i < 16 * (kKvWidth / 8); i += 128) {
    int lh = i / (kKvWidth / 8);
    int c8 = (i % (kKvWidth / 8)) * 8;
    int h = hg * 16 + lh;
    int p = h / kLocalHeads;
    int hl = h % kLocalHeads;
    const BF* qsrc = q_gathered + p * q_rank_stride +
                     (static_cast<size_t>(t0 + r) * kLocalHeads + hl) * kKvWidth + c8;
    uint4 v = *reinterpret_cast<const uint4*>(qsrc);
    *reinterpret_cast<uint4*>(&ql[lh * kPadQ + c8]) = make_uint4(
        bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
  }
  if (tid < 16) { m_s[tid] = -INFINITY; l_s[tid] = 0.f; }

  float o[16][4];
#pragma unroll
  for (int t = 0; t < 16; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.f;

  const int* r_ids = final_ids ? (final_ids + static_cast<size_t>(r) * kWindow) : nullptr;
  const float q_scale = rsqrtf(float(kDim + kRope));

  for (int base = 0; base < m_tot; base += kMlaSub) {
    __syncthreads();
    if (tid < kMlaSub)
      tok[tid] = (base + tid < m_tot) ? (r_ids ? r_ids[base + tid] : (base + tid)) : -1;
    __syncthreads();

    for (int i = tid; i < kMlaSub * (kCdim / 8); i += 128) {
      int t = i / (kCdim / 8);
      int c8 = (i % (kCdim / 8)) * 8;
      int slot = tok[t];
      if (slot >= 0) {
        uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(kv_fp8 + static_cast<size_t>(slot) * kCdim + c8));
        __half bsc_h = __ldg(&kv_sc[static_cast<size_t>(slot) * 4 + (c8 >> 7)]);
        __half2 bsc2 = __halves2half2(bsc_h, bsc_h);
        __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x & 0xffffu), __NV_E4M3);
        __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x >> 16), __NV_E4M3);
        __half2_raw r2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y & 0xffffu), __NV_E4M3);
        __half2_raw r3 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y >> 16), __NV_E4M3);
        __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&r0), bsc2);
        __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&r1), bsc2);
        __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&r2), bsc2);
        __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&r3), bsc2);
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(
            *reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
            *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    {
      int t = tid >> 3;
      int c8 = (tid & 7) * 8;
      int slot = tok[t];
      if (slot >= 0) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(k_pe + static_cast<size_t>(slot) * kRope + c8));
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(
            bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    float s0[4] = {0.f, 0.f, 0.f, 0.f};
    float s1[4] = {0.f, 0.f, 0.f, 0.f};
    const int k_start = warp * 144;
    for (int k = k_start; k < k_start + 144; k += 16) {
      unsigned a0 = *reinterpret_cast<const unsigned*>(&ql[gr * kPadQ + k + 2 * qd]);
      unsigned a1 = *reinterpret_cast<const unsigned*>(&ql[(gr + 8) * kPadQ + k + 2 * qd]);
      unsigned a2 = *reinterpret_cast<const unsigned*>(&ql[gr * kPadQ + k + 8 + 2 * qd]);
      unsigned a3 = *reinterpret_cast<const unsigned*>(&ql[(gr + 8) * kPadQ + k + 8 + 2 * qd]);
      unsigned b0 = *reinterpret_cast<const unsigned*>(&kv[gr * kPadQ + k + 2 * qd]);
      unsigned b1 = *reinterpret_cast<const unsigned*>(&kv[gr * kPadQ + k + 8 + 2 * qd]);
      mma_f16(s0, a0, a1, a2, a3, b0, b1);
      unsigned b2 = *reinterpret_cast<const unsigned*>(&kv[(gr + 8) * kPadQ + k + 2 * qd]);
      unsigned b3 = *reinterpret_cast<const unsigned*>(&kv[(gr + 8) * kPadQ + k + 8 + 2 * qd]);
      mma_f16(s1, a0, a1, a2, a3, b2, b3);
    }
    __shared__ float sp_red[4][16][16];
    sp_red[warp][gr][2 * qd] = s0[0];
    sp_red[warp][gr][2 * qd + 1] = s0[1];
    sp_red[warp][gr + 8][2 * qd] = s0[2];
    sp_red[warp][gr + 8][2 * qd + 1] = s0[3];
    sp_red[warp][gr][8 + 2 * qd] = s1[0];
    sp_red[warp][gr][8 + 2 * qd + 1] = s1[1];
    sp_red[warp][gr + 8][8 + 2 * qd] = s1[2];
    sp_red[warp][gr + 8][8 + 2 * qd + 1] = s1[3];
    __syncthreads();

    if (tid < 16) {
      const int lh = tid;
      float row_s[16];
      float mx = m_s[lh];
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        if (tok[t] >= 0) {
          float v = ((sp_red[0][lh][t] + sp_red[1][lh][t]) + (sp_red[2][lh][t] + sp_red[3][lh][t])) * q_scale;
          row_s[t] = v;
          mx = fmaxf(mx, v);
        } else {
          row_s[t] = -INFINITY;
        }
      }
      float alpha = (m_s[lh] == -INFINITY) ? 0.f : expf(m_s[lh] - mx);
      al_s[lh] = alpha;
      float l_new = l_s[lh] * alpha;
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        float p = (tok[t] >= 0) ? expf(row_s[t] - mx) : 0.f;
        pb[lh * 24 + t] = __float2half_rn(p);
        l_new += p;
      }
      m_s[lh] = mx;
      l_s[lh] = l_new;
    }
    __syncthreads();

    const float a0 = al_s[gr], a1 = al_s[gr + 8];
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      o[t][0] *= a0; o[t][1] *= a0;
      o[t][2] *= a1; o[t][3] *= a1;
    }
    unsigned pa0 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 2 * qd]);
    unsigned pa1 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 2 * qd]);
    unsigned pa2 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 8 + 2 * qd]);
    unsigned pa3 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 8 + 2 * qd]);
    const int col_base = warp * 128;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      int col = col_base + t * 8 + gr;
      __half k00 = kv[(2 * qd) * kPadQ + col];
      __half k01 = kv[(2 * qd + 1) * kPadQ + col];
      __half k10 = kv[(8 + 2 * qd) * kPadQ + col];
      __half k11 = kv[(9 + 2 * qd) * kPadQ + col];
      unsigned vb0 = static_cast<unsigned>(__half_as_ushort(k00)) |
                     (static_cast<unsigned>(__half_as_ushort(k01)) << 16);
      unsigned vb1 = static_cast<unsigned>(__half_as_ushort(k10)) |
                     (static_cast<unsigned>(__half_as_ushort(k11)) << 16);
      mma_f16(o[t], pa0, pa1, pa2, pa3, vb0, vb1);
    }
  }

  if (tid < 16) {
    float l = l_s[tid];
    lse_out[hg * 16 + tid] = (l > 0.f) ? (m_s[tid] + logf(l)) : -INFINITY;
    al_s[tid] = (l > 0.f) ? (1.f / l) : 0.f;
  }
  __syncthreads();
  const float inv0 = al_s[gr], inv1 = al_s[gr + 8];
  const int col_base = warp * 128;
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    int c = col_base + t * 8 + 2 * qd;
    o_row_base[(hg * 16 + gr) * kCdim + c] = __float2bfloat16_rn(o[t][0] * inv0);
    o_row_base[(hg * 16 + gr) * kCdim + c + 1] = __float2bfloat16_rn(o[t][1] * inv0);
    o_row_base[(hg * 16 + gr + 8) * kCdim + c] = __float2bfloat16_rn(o[t][2] * inv1);
    o_row_base[(hg * 16 + gr + 8) * kCdim + c + 1] = __float2bfloat16_rn(o[t][3] * inv1);
  }
}

// 2-Query-Row Shared-KV Dense FlashMLA Prefill (for pos0 + n <= kWindow):
// 256 threads (2 groups of 4 warps) share ONE FP8-dequantized kv[16][584] tile -> 2x less KV HBM & FP8 dequant!
constexpr size_t kMlaDense2Smem =
    sizeof(__half) * (2 * 16 * (kKvWidth + 8) + kMlaSub * (kKvWidth + 8) + 2 * 16 * 24) +
    sizeof(float) * (2 * 4 * 16 * 16 + 2 * 3 * 16);

__global__ void __launch_bounds__(256)
k_dsa_flash_mla_fp8_prefill_dense2(
    const BF* __restrict__ q_gathered,
    int n_tot, int t0, int S, int pos0, int rank,
    const __nv_fp8_storage_t* __restrict__ kv_fp8,
    const __half* __restrict__ kv_sc,
    const BF* __restrict__ k_pe,
    uint8_t* __restrict__ dcp_send) {
  const int r0 = static_cast<int>(blockIdx.y) * 2;
  const int hg = blockIdx.x;
  if (r0 >= S) return;
  const int tid = threadIdx.x;
  const int q_idx = tid >> 7;      // 0 or 1
  const int ltid = tid & 127;      // 0..127
  const int lw = ltid >> 5;        // 0..3
  const int lane = ltid & 31;
  const int gr = lane >> 2;
  const int qd = lane & 3;
  const int r = r0 + q_idx;
  const bool valid_r = (r < S);
  const int m0 = dcp_local_count(pos0 + t0 + r0 + 1, rank);
  const int m1 = (r0 + 1 < S) ? dcp_local_count(pos0 + t0 + r0 + 2, rank) : 0;
  const int m_max = max(m0, m1);
  const int m_my = (q_idx == 0) ? m0 : m1;

  if (m_max <= 0) {
    if (valid_r) {
      if (ltid < 16) {
        int h = hg * 16 + ltid;
        uint8_t* rp = dcp_send + (static_cast<size_t>(h / kLocalHeads) * S + r) * kDcpSliceRowBytes;
        reinterpret_cast<float*>(rp + kLocalHeads * kCdim * sizeof(BF))[h % kLocalHeads] = -INFINITY;
      }
      for (int i = ltid; i < 16 * kCdim; i += 128) {
        int h = hg * 16 + i / kCdim;
        uint8_t* rp = dcp_send + (static_cast<size_t>(h / kLocalHeads) * S + r) * kDcpSliceRowBytes;
        reinterpret_cast<BF*>(rp)[(h % kLocalHeads) * kCdim + (i % kCdim)] = __float2bfloat16_rn(0.f);
      }
    }
    return;
  }

  constexpr int kPadQ = kKvWidth + 8;  // 584
  extern __shared__ __align__(16) unsigned char smem[];
  __half* ql_all = reinterpret_cast<__half*>(smem);
  __half* kv = ql_all + 2 * 16 * kPadQ;
  __half* pb_all = kv + kMlaSub * kPadQ;
  float* sp_red_all = reinterpret_cast<float*>(pb_all + 2 * 16 * 24);
  float* m_all = sp_red_all + 2 * 4 * 16 * 16;
  float* l_all = m_all + 2 * 16;
  float* al_all = l_all + 2 * 16;

  __half* ql = ql_all + q_idx * 16 * kPadQ;
  __half* pb = pb_all + q_idx * 16 * 24;
  float* sp_red = sp_red_all + q_idx * 4 * 16 * 16;
  float* m_s = m_all + q_idx * 16;
  float* l_s = l_all + q_idx * 16;
  float* al_s = al_all + q_idx * 16;

  const size_t q_rank_stride = static_cast<size_t>(n_tot) * kLocalHeads * kKvWidth;
  if (valid_r) {
    for (int i = ltid; i < 16 * (kKvWidth / 8); i += 128) {
      int lh = i / (kKvWidth / 8);
      int c8 = (i % (kKvWidth / 8)) * 8;
      int h = hg * 16 + lh;
      int p = h / kLocalHeads;
      int hl = h % kLocalHeads;
      const BF* qsrc = q_gathered + p * q_rank_stride +
                       (static_cast<size_t>(t0 + r) * kLocalHeads + hl) * kKvWidth + c8;
      uint4 v = *reinterpret_cast<const uint4*>(qsrc);
      *reinterpret_cast<uint4*>(&ql[lh * kPadQ + c8]) = make_uint4(
          bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
    }
  }
  if (ltid < 16) { m_s[ltid] = -INFINITY; l_s[ltid] = 0.f; }

  float o[16][4];
#pragma unroll
  for (int t = 0; t < 16; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.f;

  const float q_scale = rsqrtf(float(kDim + kRope));

  for (int base = 0; base < m_max; base += kMlaSub) {
    __syncthreads();
    // All 256 threads cooperate to load & FP8-dequantize ONE shared kv[16][584] tile!
    for (int i = tid; i < kMlaSub * (kCdim / 8); i += 256) {
      int t = i / (kCdim / 8);
      int c8 = (i % (kCdim / 8)) * 8;
      int slot = base + t;
      if (slot < m_max) {
        uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(kv_fp8 + static_cast<size_t>(slot) * kCdim + c8));
        __half bsc_h = __ldg(&kv_sc[static_cast<size_t>(slot) * 4 + (c8 >> 7)]);
        __half2 bsc2 = __halves2half2(bsc_h, bsc_h);
        __half2_raw r0v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x & 0xffffu), __NV_E4M3);
        __half2_raw r1v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x >> 16), __NV_E4M3);
        __half2_raw r2v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y & 0xffffu), __NV_E4M3);
        __half2_raw r3v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y >> 16), __NV_E4M3);
        __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&r0v), bsc2);
        __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&r1v), bsc2);
        __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&r2v), bsc2);
        __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&r3v), bsc2);
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(
            *reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
            *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    if (tid < 128) {
      int t = tid >> 3;
      int c8 = (tid & 7) * 8;
      int slot = base + t;
      if (slot < m_max) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(k_pe + static_cast<size_t>(slot) * kRope + c8));
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(
            bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    if (valid_r && base < m_my) {
      float s0[4] = {0.f, 0.f, 0.f, 0.f};
      float s1[4] = {0.f, 0.f, 0.f, 0.f};
      const int k_start = lw * 144;
      for (int k = k_start; k < k_start + 144; k += 16) {
        unsigned a0 = *reinterpret_cast<const unsigned*>(&ql[gr * kPadQ + k + 2 * qd]);
        unsigned a1 = *reinterpret_cast<const unsigned*>(&ql[(gr + 8) * kPadQ + k + 2 * qd]);
        unsigned a2 = *reinterpret_cast<const unsigned*>(&ql[gr * kPadQ + k + 8 + 2 * qd]);
        unsigned a3 = *reinterpret_cast<const unsigned*>(&ql[(gr + 8) * kPadQ + k + 8 + 2 * qd]);
        unsigned b0 = *reinterpret_cast<const unsigned*>(&kv[gr * kPadQ + k + 2 * qd]);
        unsigned b1 = *reinterpret_cast<const unsigned*>(&kv[gr * kPadQ + k + 8 + 2 * qd]);
        mma_f16(s0, a0, a1, a2, a3, b0, b1);
        unsigned b2 = *reinterpret_cast<const unsigned*>(&kv[(gr + 8) * kPadQ + k + 2 * qd]);
        unsigned b3 = *reinterpret_cast<const unsigned*>(&kv[(gr + 8) * kPadQ + k + 8 + 2 * qd]);
        mma_f16(s1, a0, a1, a2, a3, b2, b3);
      }
      sp_red[(lw * 16 + gr) * 16 + 2 * qd] = s0[0];
      sp_red[(lw * 16 + gr) * 16 + 2 * qd + 1] = s0[1];
      sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd] = s0[2];
      sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd + 1] = s0[3];
      sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd] = s1[0];
      sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd + 1] = s1[1];
      sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd] = s1[2];
      sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd + 1] = s1[3];
    }
    __syncthreads();

    if (valid_r && base < m_my && ltid < 16) {
      const int lh = ltid;
      float row_s[16];
      float mx = m_s[lh];
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        if (base + t < m_my) {
          float v = ((sp_red[(0 * 16 + lh) * 16 + t] + sp_red[(1 * 16 + lh) * 16 + t]) +
                     (sp_red[(2 * 16 + lh) * 16 + t] + sp_red[(3 * 16 + lh) * 16 + t])) * q_scale;
          row_s[t] = v;
          mx = fmaxf(mx, v);
        } else {
          row_s[t] = -INFINITY;
        }
      }
      float alpha = (m_s[lh] == -INFINITY) ? 0.f : expf(m_s[lh] - mx);
      al_s[lh] = alpha;
      float l_new = l_s[lh] * alpha;
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        float p = (base + t < m_my) ? expf(row_s[t] - mx) : 0.f;
        pb[lh * 24 + t] = __float2half_rn(p);
        l_new += p;
      }
      m_s[lh] = mx;
      l_s[lh] = l_new;
    }
    __syncthreads();

    if (valid_r && base < m_my) {
      const float a0 = al_s[gr], a1 = al_s[gr + 8];
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        o[t][0] *= a0; o[t][1] *= a0;
        o[t][2] *= a1; o[t][3] *= a1;
      }
      unsigned pa0 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 2 * qd]);
      unsigned pa1 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 2 * qd]);
      unsigned pa2 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 8 + 2 * qd]);
      unsigned pa3 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 8 + 2 * qd]);
      const int col_base = lw * 128;
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        int col = col_base + t * 8 + gr;
        __half k00 = kv[(2 * qd) * kPadQ + col];
        __half k01 = kv[(2 * qd + 1) * kPadQ + col];
        __half k10 = kv[(8 + 2 * qd) * kPadQ + col];
        __half k11 = kv[(9 + 2 * qd) * kPadQ + col];
        unsigned vb0 = static_cast<unsigned>(__half_as_ushort(k00)) |
                       (static_cast<unsigned>(__half_as_ushort(k01)) << 16);
        unsigned vb1 = static_cast<unsigned>(__half_as_ushort(k10)) |
                       (static_cast<unsigned>(__half_as_ushort(k11)) << 16);
        mma_f16(o[t], pa0, pa1, pa2, pa3, vb0, vb1);
      }
    }
  }

  if (valid_r) {
    if (ltid < 16) {
      float l = l_s[ltid];
      int h = hg * 16 + ltid;
      uint8_t* rp = dcp_send + (static_cast<size_t>(h / kLocalHeads) * S + r) * kDcpSliceRowBytes;
      reinterpret_cast<float*>(rp + kLocalHeads * kCdim * sizeof(BF))[h % kLocalHeads] =
          (l > 0.f) ? (m_s[ltid] + logf(l)) : -INFINITY;
      al_s[ltid] = (l > 0.f) ? (1.f / l) : 0.f;
    }
  }
  __syncthreads();
  if (valid_r) {
    const int h0 = hg * 16 + gr, h1 = h0 + 8;
    BF* ob0 = reinterpret_cast<BF*>(dcp_send + (static_cast<size_t>(h0 / kLocalHeads) * S + r) * kDcpSliceRowBytes) +
              (h0 % kLocalHeads) * kCdim;
    BF* ob1 = reinterpret_cast<BF*>(dcp_send + (static_cast<size_t>(h1 / kLocalHeads) * S + r) * kDcpSliceRowBytes) +
              (h1 % kLocalHeads) * kCdim;
    const float inv0 = al_s[gr], inv1 = al_s[gr + 8];
    const int col_base = lw * 128;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      int c = col_base + t * 8 + 2 * qd;
      ob0[c] = __float2bfloat16_rn(o[t][0] * inv0);
      ob0[c + 1] = __float2bfloat16_rn(o[t][1] * inv0);
      ob1[c] = __float2bfloat16_rn(o[t][2] * inv1);
      ob1[c + 1] = __float2bfloat16_rn(o[t][3] * inv1);
    }
  }
}

// Wave-4 2-Head-Group (32 Heads) Shared-KV Sparse Prefill FlashMLA FP8 -> A2A Slice Layout!
// Grid: (3, S), 256 threads -> 2x less KV HBM & 2x less FP8 dequant on 21.8K+ sparse prefill!
__global__ void __launch_bounds__(256)
k_dsa_flash_mla_fp8_prefill_sparse2(
    const BF* __restrict__ q_gathered,
    int n_tot, int t0, int S, int pos0, int rank,
    const __nv_fp8_storage_t* __restrict__ kv_fp8,
    const __half* __restrict__ kv_sc,
    const BF* __restrict__ k_pe,
    const int* __restrict__ final_ids,
    const int* __restrict__ final_count,
    uint8_t* __restrict__ dcp_send) {
  const int r = blockIdx.y;
  if (r >= S) return;
  const int tid = threadIdx.x;
  const int g_idx = tid >> 7;
  const int ltid = tid & 127;
  const int lw = ltid >> 5;
  const int lane = ltid & 31;
  const int gr = lane >> 2;
  const int qd = lane & 3;
  const int hg = static_cast<int>(blockIdx.x) * 2 + g_idx;  // 0..5
  const int m_tot = final_count ? final_count[r] : dcp_local_count(pos0 + t0 + r + 1, rank);

  if (m_tot <= 0) {
    if (ltid < 16) {
      int h = hg * 16 + ltid;
      uint8_t* rp = dcp_send + (static_cast<size_t>(h / kLocalHeads) * S + r) * kDcpSliceRowBytes;
      reinterpret_cast<float*>(rp + kLocalHeads * kCdim * sizeof(BF))[h % kLocalHeads] = -INFINITY;
    }
    for (int i = ltid; i < 16 * kCdim; i += 128) {
      int h = hg * 16 + i / kCdim;
      uint8_t* rp = dcp_send + (static_cast<size_t>(h / kLocalHeads) * S + r) * kDcpSliceRowBytes;
      reinterpret_cast<BF*>(rp)[(h % kLocalHeads) * kCdim + (i % kCdim)] = __float2bfloat16_rn(0.f);
    }
    return;
  }

  constexpr int kPadQ = kKvWidth + 8;  // 584
  extern __shared__ __align__(16) unsigned char smem[];
  __half* ql_all = reinterpret_cast<__half*>(smem);
  __half* kv = ql_all + 2 * 16 * kPadQ;
  __half* pb_all = kv + kMlaSub * kPadQ;
  float* sp_red_all = reinterpret_cast<float*>(pb_all + 2 * 16 * 24);
  float* m_all = sp_red_all + 2 * 4 * 16 * 16;
  float* l_all = m_all + 2 * 16;
  float* al_all = l_all + 2 * 16;
  int* tok = reinterpret_cast<int*>(al_all + 2 * 16);

  __half* ql = ql_all + g_idx * 16 * kPadQ;
  __half* pb = pb_all + g_idx * 16 * 24;
  float* sp_red = sp_red_all + g_idx * 4 * 16 * 16;
  float* m_s = m_all + g_idx * 16;
  float* l_s = l_all + g_idx * 16;
  float* al_s = al_all + g_idx * 16;

  const size_t q_rank_stride = static_cast<size_t>(n_tot) * kLocalHeads * kKvWidth;
  for (int i = ltid; i < 16 * (kKvWidth / 8); i += 128) {
    int lh = i / (kKvWidth / 8);
    int c8 = (i % (kKvWidth / 8)) * 8;
    int h = hg * 16 + lh;
    int p = h / kLocalHeads;
    int hl = h % kLocalHeads;
    const BF* qsrc = q_gathered + p * q_rank_stride +
                     (static_cast<size_t>(t0 + r) * kLocalHeads + hl) * kKvWidth + c8;
    uint4 v = *reinterpret_cast<const uint4*>(qsrc);
    *reinterpret_cast<uint4*>(&ql[lh * kPadQ + c8]) = make_uint4(
        bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
  }
  if (ltid < 16) { m_s[ltid] = -INFINITY; l_s[ltid] = 0.f; }

  float o[16][4];
#pragma unroll
  for (int t = 0; t < 16; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.f;

  const int* r_ids = final_ids ? (final_ids + static_cast<size_t>(r) * kWindow) : nullptr;
  const float q_scale = rsqrtf(float(kDim + kRope));

  for (int base = 0; base < m_tot; base += kMlaSub) {
    __syncthreads();
    if (tid < kMlaSub)
      tok[tid] = (base + tid < m_tot) ? (r_ids ? r_ids[base + tid] : (base + tid)) : -1;
    __syncthreads();

    for (int i = tid; i < kMlaSub * (kCdim / 8); i += 256) {
      int t = i / (kCdim / 8);
      int c8 = (i % (kCdim / 8)) * 8;
      int slot = tok[t];
      if (slot >= 0) {
        uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(kv_fp8 + static_cast<size_t>(slot) * kCdim + c8));
        __half bsc_h = __ldg(&kv_sc[static_cast<size_t>(slot) * 4 + (c8 >> 7)]);
        __half2 bsc2 = __halves2half2(bsc_h, bsc_h);
        __half2_raw r0v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x & 0xffffu), __NV_E4M3);
        __half2_raw r1v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x >> 16), __NV_E4M3);
        __half2_raw r2v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y & 0xffffu), __NV_E4M3);
        __half2_raw r3v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y >> 16), __NV_E4M3);
        __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&r0v), bsc2);
        __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&r1v), bsc2);
        __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&r2v), bsc2);
        __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&r3v), bsc2);
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(
            *reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
            *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    if (tid < 128) {
      int t = tid >> 3;
      int c8 = (tid & 7) * 8;
      int slot = tok[t];
      if (slot >= 0) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(k_pe + static_cast<size_t>(slot) * kRope + c8));
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(
            bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    float s0[4] = {0.f, 0.f, 0.f, 0.f};
    float s1[4] = {0.f, 0.f, 0.f, 0.f};
    const int k_start = lw * 144;
    for (int k = k_start; k < k_start + 144; k += 16) {
      unsigned a0 = *reinterpret_cast<const unsigned*>(&ql[gr * kPadQ + k + 2 * qd]);
      unsigned a1 = *reinterpret_cast<const unsigned*>(&ql[(gr + 8) * kPadQ + k + 2 * qd]);
      unsigned a2 = *reinterpret_cast<const unsigned*>(&ql[gr * kPadQ + k + 8 + 2 * qd]);
      unsigned a3 = *reinterpret_cast<const unsigned*>(&ql[(gr + 8) * kPadQ + k + 8 + 2 * qd]);
      unsigned b0 = *reinterpret_cast<const unsigned*>(&kv[gr * kPadQ + k + 2 * qd]);
      unsigned b1 = *reinterpret_cast<const unsigned*>(&kv[gr * kPadQ + k + 8 + 2 * qd]);
      mma_f16(s0, a0, a1, a2, a3, b0, b1);
      unsigned b2 = *reinterpret_cast<const unsigned*>(&kv[(gr + 8) * kPadQ + k + 2 * qd]);
      unsigned b3 = *reinterpret_cast<const unsigned*>(&kv[(gr + 8) * kPadQ + k + 8 + 2 * qd]);
      mma_f16(s1, a0, a1, a2, a3, b2, b3);
    }
    sp_red[(lw * 16 + gr) * 16 + 2 * qd] = s0[0];
    sp_red[(lw * 16 + gr) * 16 + 2 * qd + 1] = s0[1];
    sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd] = s0[2];
    sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd + 1] = s0[3];
    sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd] = s1[0];
    sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd + 1] = s1[1];
    sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd] = s1[2];
    sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd + 1] = s1[3];
    __syncthreads();

    if (ltid < 16) {
      const int lh = ltid;
      float row_s[16];
      float mx = m_s[lh];
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        if (tok[t] >= 0) {
          float v = ((sp_red[(0 * 16 + lh) * 16 + t] + sp_red[(1 * 16 + lh) * 16 + t]) +
                     (sp_red[(2 * 16 + lh) * 16 + t] + sp_red[(3 * 16 + lh) * 16 + t])) * q_scale;
          row_s[t] = v;
          mx = fmaxf(mx, v);
        } else {
          row_s[t] = -INFINITY;
        }
      }
      float alpha = (m_s[lh] == -INFINITY) ? 0.f : expf(m_s[lh] - mx);
      al_s[lh] = alpha;
      float l_new = l_s[lh] * alpha;
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        float p = (tok[t] >= 0) ? expf(row_s[t] - mx) : 0.f;
        pb[lh * 24 + t] = __float2half_rn(p);
        l_new += p;
      }
      m_s[lh] = mx;
      l_s[lh] = l_new;
    }
    __syncthreads();

    const float a0 = al_s[gr], a1 = al_s[gr + 8];
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      o[t][0] *= a0; o[t][1] *= a0;
      o[t][2] *= a1; o[t][3] *= a1;
    }
    unsigned pa0 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 2 * qd]);
    unsigned pa1 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 2 * qd]);
    unsigned pa2 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 8 + 2 * qd]);
    unsigned pa3 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 8 + 2 * qd]);
    const int col_base = lw * 128;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      int col = col_base + t * 8 + gr;
      __half k00 = kv[(2 * qd) * kPadQ + col];
      __half k01 = kv[(2 * qd + 1) * kPadQ + col];
      __half k10 = kv[(8 + 2 * qd) * kPadQ + col];
      __half k11 = kv[(9 + 2 * qd) * kPadQ + col];
      unsigned vb0 = static_cast<unsigned>(__half_as_ushort(k00)) |
                     (static_cast<unsigned>(__half_as_ushort(k01)) << 16);
      unsigned vb1 = static_cast<unsigned>(__half_as_ushort(k10)) |
                     (static_cast<unsigned>(__half_as_ushort(k11)) << 16);
      mma_f16(o[t], pa0, pa1, pa2, pa3, vb0, vb1);
    }
  }

  if (ltid < 16) {
    float l = l_s[ltid];
    int h = hg * 16 + ltid;
    uint8_t* rp = dcp_send + (static_cast<size_t>(h / kLocalHeads) * S + r) * kDcpSliceRowBytes;
    reinterpret_cast<float*>(rp + kLocalHeads * kCdim * sizeof(BF))[h % kLocalHeads] =
        (l > 0.f) ? (m_s[ltid] + logf(l)) : -INFINITY;
    al_s[ltid] = (l > 0.f) ? (1.f / l) : 0.f;
  }
  __syncthreads();
  const int h0 = hg * 16 + gr, h1 = h0 + 8;
  BF* ob0 = reinterpret_cast<BF*>(dcp_send + (static_cast<size_t>(h0 / kLocalHeads) * S + r) * kDcpSliceRowBytes) +
            (h0 % kLocalHeads) * kCdim;
  BF* ob1 = reinterpret_cast<BF*>(dcp_send + (static_cast<size_t>(h1 / kLocalHeads) * S + r) * kDcpSliceRowBytes) +
            (h1 % kLocalHeads) * kCdim;
  const float inv0 = al_s[gr], inv1 = al_s[gr + 8];
  const int col_base = lw * 128;
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    int c = col_base + t * 8 + 2 * qd;
    ob0[c] = __float2bfloat16_rn(o[t][0] * inv0);
    ob0[c + 1] = __float2bfloat16_rn(o[t][1] * inv0);
    ob1[c] = __float2bfloat16_rn(o[t][2] * inv1);
    ob1[c + 1] = __float2bfloat16_rn(o[t][3] * inv1);
  }
}

// Wave-5 Prefill FlashMLA Dense2 V5 & Sparse2 V5 (2.47x faster, 28.5 KB SMEM -> 2 CTAs/SM, 0.000000 exact!)
__global__ void __launch_bounds__(256, 2)
k_dsa_flash_mla_fp8_prefill_dense2_v5(
    const BF* __restrict__ q_gathered,
    int n_tot, int t0, int S, int pos0, int rank,
    const __nv_fp8_storage_t* __restrict__ kv_fp8,
    const __half* __restrict__ kv_sc,
    const BF* __restrict__ k_pe,
    uint8_t* __restrict__ dcp_send) {
  const int r0 = static_cast<int>(blockIdx.y) * 2;
  const int hg = blockIdx.x;
  if (r0 >= S) return;
  const int tid = threadIdx.x;
  const int q_idx = tid >> 7;
  const int ltid = tid & 127;
  const int lw = ltid >> 5;
  const int lane = ltid & 31, gr = lane >> 2, qd = lane & 3;
  const int r = r0 + q_idx;
  const bool valid_r = (r < S);
  const int m0 = dcp_local_count(pos0 + t0 + r0 + 1, rank);
  const int m1 = (r0 + 1 < S) ? dcp_local_count(pos0 + t0 + r0 + 2, rank) : 0;
  const int m_max = max(m0, m1);
  const int m_my = (q_idx == 0) ? m0 : m1;

  if (m_max <= 0) {
    if (valid_r) {
      if (ltid < 16) {
        int h = hg * 16 + ltid;
        uint8_t* rp = dcp_send + (static_cast<size_t>(h / kLocalHeads) * S + r) * kDcpSliceRowBytes;
        reinterpret_cast<float*>(rp + kLocalHeads * kCdim * sizeof(BF))[h % kLocalHeads] = -INFINITY;
      }
      for (int i = ltid; i < 16 * kCdim; i += 128) {
        int h = hg * 16 + i / kCdim;
        uint8_t* rp = dcp_send + (static_cast<size_t>(h / kLocalHeads) * S + r) * kDcpSliceRowBytes;
        reinterpret_cast<BF*>(rp)[(h % kLocalHeads) * kCdim + (i % kCdim)] = __float2bfloat16_rn(0.f);
      }
    }
    return;
  }

  constexpr int kPadQ = kKvWidth + 8;  // 584
  extern __shared__ __align__(16) unsigned char smem[];
  __half* kv = reinterpret_cast<__half*>(smem);
  __half* pb_all = kv + kMlaSub * kPadQ;
  float* sp_red_all = reinterpret_cast<float*>(pb_all + 2 * 16 * 24);
  float* m_all = sp_red_all + 2 * 4 * 16 * 16;
  float* l_all = m_all + 2 * 16;
  float* al_all = l_all + 2 * 16;

  __half* pb = pb_all + q_idx * 16 * 24;
  float* sp_red = sp_red_all + q_idx * 4 * 16 * 16;
  float* m_s = m_all + q_idx * 16;
  float* l_s = l_all + q_idx * 16;
  float* al_s = al_all + q_idx * 16;

  unsigned q_reg[9][4] = {};
  const int k_start = lw * 144;
  if (valid_r) {
    const size_t q_rank_stride = static_cast<size_t>(n_tot) * kLocalHeads * kKvWidth;
    const int h0 = hg * 16 + gr, h1 = h0 + 8;
    const BF* qsrc0 = q_gathered + (h0 / kLocalHeads) * q_rank_stride +
                      (static_cast<size_t>(t0 + r) * kLocalHeads + (h0 % kLocalHeads)) * kKvWidth;
    const BF* qsrc1 = q_gathered + (h1 / kLocalHeads) * q_rank_stride +
                      (static_cast<size_t>(t0 + r) * kLocalHeads + (h1 % kLocalHeads)) * kKvWidth;
#pragma unroll
    for (int ki = 0; ki < 9; ++ki) {
      int k = k_start + ki * 16;
      q_reg[ki][0] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc0 + k + 2 * qd));
      q_reg[ki][1] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc1 + k + 2 * qd));
      q_reg[ki][2] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc0 + k + 8 + 2 * qd));
      q_reg[ki][3] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc1 + k + 8 + 2 * qd));
    }
  }
  if (ltid < 16) { m_s[ltid] = -INFINITY; l_s[ltid] = 0.f; }

  float o[16][4];
#pragma unroll
  for (int t = 0; t < 16; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.f;
  const float q_scale = rsqrtf(float(kDim + kRope));

  for (int base = 0; base < m_max; base += kMlaSub) {
    __syncthreads();
    for (int i = tid; i < kMlaSub * (kCdim / 8); i += 256) {
      int t = i / (kCdim / 8), c8 = (i % (kCdim / 8)) * 8, slot = base + t;
      if (slot < m_max) {
        uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(kv_fp8 + static_cast<size_t>(slot) * kCdim + c8));
        __half bsc_h = __ldg(&kv_sc[static_cast<size_t>(slot) * 4 + (c8 >> 7)]);
        __half2 bsc2 = __halves2half2(bsc_h, bsc_h);
        __half2_raw r0v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x & 0xffffu), __NV_E4M3);
        __half2_raw r1v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x >> 16), __NV_E4M3);
        __half2_raw r2v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y & 0xffffu), __NV_E4M3);
        __half2_raw r3v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y >> 16), __NV_E4M3);
        __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&r0v), bsc2);
        __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&r1v), bsc2);
        __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&r2v), bsc2);
        __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&r3v), bsc2);
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(
            *reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
            *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    if (tid < 128) {
      int t = tid >> 3, c8 = (tid & 7) * 8, slot = base + t;
      if (slot < m_max) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(k_pe + static_cast<size_t>(slot) * kRope + c8));
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(
            bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    if (valid_r && base < m_my) {
      float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ki = 0; ki < 9; ++ki) {
        int k = k_start + ki * 16;
        unsigned b0, b1, b2, b3;
        ldmatrix_x2(b0, b1, &kv[(lane & 7) * kPadQ + k + ((lane >> 3) & 1) * 8]);
        ldmatrix_x2(b2, b3, &kv[(8 + (lane & 7)) * kPadQ + k + ((lane >> 3) & 1) * 8]);
        mma_f16(s0, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b0, b1);
        mma_f16(s1, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b2, b3);
      }
      sp_red[(lw * 16 + gr) * 16 + 2 * qd]         = s0[0];
      sp_red[(lw * 16 + gr) * 16 + 2 * qd + 1]     = s0[1];
      sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd]     = s0[2];
      sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd + 1] = s0[3];
      sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd]     = s1[0];
      sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd + 1] = s1[1];
      sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd] = s1[2];
      sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd + 1] = s1[3];
    }
    __syncthreads();

    if (valid_r && base < m_my) {
      const int lh = ltid >> 3, tp = (ltid & 7) * 2;
      float v0 = (base + tp < m_my) ? ((sp_red[(0 * 16 + lh) * 16 + tp] + sp_red[(1 * 16 + lh) * 16 + tp]) +
                                       (sp_red[(2 * 16 + lh) * 16 + tp] + sp_red[(3 * 16 + lh) * 16 + tp])) * q_scale : -INFINITY;
      float v1 = (base + tp + 1 < m_my) ? ((sp_red[(0 * 16 + lh) * 16 + tp + 1] + sp_red[(1 * 16 + lh) * 16 + tp + 1]) +
                                           (sp_red[(2 * 16 + lh) * 16 + tp + 1] + sp_red[(3 * 16 + lh) * 16 + tp + 1])) * q_scale : -INFINITY;
      float mx = fmaxf(v0, v1);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      float m_old = m_s[lh];
      mx = fmaxf(m_old, mx);
      float p0 = (base + tp < m_my) ? expf(v0 - mx) : 0.f;
      float p1 = (base + tp + 1 < m_my) ? expf(v1 - mx) : 0.f;
      *reinterpret_cast<__half2*>(&pb[lh * 24 + tp]) = __floats2half2_rn(p0, p1);
      float lp = p0 + p1;
      lp += __shfl_xor_sync(0xffffffffu, lp, 1);
      lp += __shfl_xor_sync(0xffffffffu, lp, 2);
      lp += __shfl_xor_sync(0xffffffffu, lp, 4);
      if ((ltid & 7) == 0) {
        float alpha = (m_old == -INFINITY) ? 0.f : expf(m_old - mx);
        al_s[lh] = alpha;
        m_s[lh] = mx;
        l_s[lh] = l_s[lh] * alpha + lp;
      }
    }
    __syncthreads();

    if (valid_r && base < m_my) {
      const float a0 = al_s[gr], a1 = al_s[gr + 8];
#pragma unroll
      for (int t = 0; t < 16; ++t) { o[t][0] *= a0; o[t][1] *= a0; o[t][2] *= a1; o[t][3] *= a1; }
      unsigned pa0 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 2 * qd]);
      unsigned pa1 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 2 * qd]);
      unsigned pa2 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 8 + 2 * qd]);
      unsigned pa3 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 8 + 2 * qd]);
      const int col_base = lw * 128;
      const int ld_row = lane & 15, ld_c8 = (lane >> 4) * 8;
#pragma unroll
      for (int t = 0; t < 16; t += 2) {
        unsigned vb0, vb1, vb2, vb3;
        ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &kv[ld_row * kPadQ + col_base + t * 8 + ld_c8]);
        mma_f16(o[t],     pa0, pa1, pa2, pa3, vb0, vb1);
        mma_f16(o[t + 1], pa0, pa1, pa2, pa3, vb2, vb3);
      }
    }
  }

  if (valid_r && ltid < 16) {
    float l = l_s[ltid];
    int h = hg * 16 + ltid;
    uint8_t* rp = dcp_send + (static_cast<size_t>(h / kLocalHeads) * S + r) * kDcpSliceRowBytes;
    reinterpret_cast<float*>(rp + kLocalHeads * kCdim * sizeof(BF))[h % kLocalHeads] =
        (l > 0.f) ? (m_s[ltid] + logf(l)) : -INFINITY;
    al_s[ltid] = (l > 0.f) ? (1.f / l) : 0.f;
  }
  __syncthreads();
  if (valid_r) {
    const int h0 = hg * 16 + gr, h1 = h0 + 8;
    BF* ob0 = reinterpret_cast<BF*>(dcp_send + (static_cast<size_t>(h0 / kLocalHeads) * S + r) * kDcpSliceRowBytes) + (h0 % kLocalHeads) * kCdim;
    BF* ob1 = reinterpret_cast<BF*>(dcp_send + (static_cast<size_t>(h1 / kLocalHeads) * S + r) * kDcpSliceRowBytes) + (h1 % kLocalHeads) * kCdim;
    const float inv0 = al_s[gr], inv1 = al_s[gr + 8];
    const int col_base = lw * 128;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      int c = col_base + t * 8 + 2 * qd;
      ob0[c] = __float2bfloat16_rn(o[t][0] * inv0); ob0[c + 1] = __float2bfloat16_rn(o[t][1] * inv0);
      ob1[c] = __float2bfloat16_rn(o[t][2] * inv1); ob1[c + 1] = __float2bfloat16_rn(o[t][3] * inv1);
    }
  }
}

__global__ void __launch_bounds__(256, 2)
k_dsa_flash_mla_fp8_prefill_sparse2_v5(
    const BF* __restrict__ q_gathered,
    int n_tot, int t0, int S, int pos0, int rank,
    const __nv_fp8_storage_t* __restrict__ kv_fp8,
    const __half* __restrict__ kv_sc,
    const BF* __restrict__ k_pe,
    const int* __restrict__ final_ids,
    const int* __restrict__ final_count,
    uint8_t* __restrict__ dcp_send) {
  const int r = blockIdx.y;
  if (r >= S) return;
  const int tid = threadIdx.x;
  const int g_idx = tid >> 7;
  const int ltid = tid & 127;
  const int lw = ltid >> 5;
  const int lane = ltid & 31, gr = lane >> 2, qd = lane & 3;
  const int hg = static_cast<int>(blockIdx.x) * 2 + g_idx;
  const int m_tot = final_count ? final_count[r] : dcp_local_count(pos0 + t0 + r + 1, rank);

  if (m_tot <= 0) {
    if (ltid < 16) {
      int h = hg * 16 + ltid;
      uint8_t* rp = dcp_send + (static_cast<size_t>(h / kLocalHeads) * S + r) * kDcpSliceRowBytes;
      reinterpret_cast<float*>(rp + kLocalHeads * kCdim * sizeof(BF))[h % kLocalHeads] = -INFINITY;
    }
    for (int i = ltid; i < 16 * kCdim; i += 128) {
      int h = hg * 16 + i / kCdim;
      uint8_t* rp = dcp_send + (static_cast<size_t>(h / kLocalHeads) * S + r) * kDcpSliceRowBytes;
      reinterpret_cast<BF*>(rp)[(h % kLocalHeads) * kCdim + (i % kCdim)] = __float2bfloat16_rn(0.f);
    }
    return;
  }

  constexpr int kPadQ = kKvWidth + 8;  // 584
  extern __shared__ __align__(16) unsigned char smem[];
  __half* kv = reinterpret_cast<__half*>(smem);
  __half* pb_all = kv + kMlaSub * kPadQ;
  float* sp_red_all = reinterpret_cast<float*>(pb_all + 2 * 16 * 24);
  float* m_all = sp_red_all + 2 * 4 * 16 * 16;
  float* l_all = m_all + 2 * 16;
  float* al_all = l_all + 2 * 16;
  int* tok = reinterpret_cast<int*>(al_all + 2 * 16);

  __half* pb = pb_all + g_idx * 16 * 24;
  float* sp_red = sp_red_all + g_idx * 4 * 16 * 16;
  float* m_s = m_all + g_idx * 16;
  float* l_s = l_all + g_idx * 16;
  float* al_s = al_all + g_idx * 16;

  unsigned q_reg[9][4];
  const int k_start = lw * 144;
  {
    const size_t q_rank_stride = static_cast<size_t>(n_tot) * kLocalHeads * kKvWidth;
    const int h0 = hg * 16 + gr, h1 = h0 + 8;
    const BF* qsrc0 = q_gathered + (h0 / kLocalHeads) * q_rank_stride +
                      (static_cast<size_t>(t0 + r) * kLocalHeads + (h0 % kLocalHeads)) * kKvWidth;
    const BF* qsrc1 = q_gathered + (h1 / kLocalHeads) * q_rank_stride +
                      (static_cast<size_t>(t0 + r) * kLocalHeads + (h1 % kLocalHeads)) * kKvWidth;
#pragma unroll
    for (int ki = 0; ki < 9; ++ki) {
      int k = k_start + ki * 16;
      q_reg[ki][0] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc0 + k + 2 * qd));
      q_reg[ki][1] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc1 + k + 2 * qd));
      q_reg[ki][2] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc0 + k + 8 + 2 * qd));
      q_reg[ki][3] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc1 + k + 8 + 2 * qd));
    }
  }
  if (ltid < 16) { m_s[ltid] = -INFINITY; l_s[ltid] = 0.f; }

  float o[16][4];
#pragma unroll
  for (int t = 0; t < 16; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.f;
  const int* r_ids = final_ids ? (final_ids + static_cast<size_t>(r) * kWindow) : nullptr;
  const float q_scale = rsqrtf(float(kDim + kRope));

  for (int base = 0; base < m_tot; base += kMlaSub) {
    __syncthreads();
    if (tid < kMlaSub) tok[tid] = (base + tid < m_tot) ? (r_ids ? r_ids[base + tid] : (base + tid)) : -1;
    __syncthreads();

    for (int i = tid; i < kMlaSub * (kCdim / 8); i += 256) {
      int t = i / (kCdim / 8), c8 = (i % (kCdim / 8)) * 8, slot = tok[t];
      if (slot >= 0) {
        uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(kv_fp8 + static_cast<size_t>(slot) * kCdim + c8));
        __half bsc_h = __ldg(&kv_sc[static_cast<size_t>(slot) * 4 + (c8 >> 7)]);
        __half2 bsc2 = __halves2half2(bsc_h, bsc_h);
        __half2_raw r0v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x & 0xffffu), __NV_E4M3);
        __half2_raw r1v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x >> 16), __NV_E4M3);
        __half2_raw r2v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y & 0xffffu), __NV_E4M3);
        __half2_raw r3v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y >> 16), __NV_E4M3);
        __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&r0v), bsc2);
        __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&r1v), bsc2);
        __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&r2v), bsc2);
        __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&r3v), bsc2);
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(
            *reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
            *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    if (tid < 128) {
      int t = tid >> 3, c8 = (tid & 7) * 8, slot = tok[t];
      if (slot >= 0) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(k_pe + static_cast<size_t>(slot) * kRope + c8));
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(
            bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ki = 0; ki < 9; ++ki) {
      int k = k_start + ki * 16;
      unsigned b0, b1, b2, b3;
      ldmatrix_x2(b0, b1, &kv[(lane & 7) * kPadQ + k + ((lane >> 3) & 1) * 8]);
      ldmatrix_x2(b2, b3, &kv[(8 + (lane & 7)) * kPadQ + k + ((lane >> 3) & 1) * 8]);
      mma_f16(s0, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b0, b1);
      mma_f16(s1, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b2, b3);
    }
    sp_red[(lw * 16 + gr) * 16 + 2 * qd]         = s0[0];
    sp_red[(lw * 16 + gr) * 16 + 2 * qd + 1]     = s0[1];
    sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd]     = s0[2];
    sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd + 1] = s0[3];
    sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd]     = s1[0];
    sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd + 1] = s1[1];
    sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd] = s1[2];
    sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd + 1] = s1[3];
    __syncthreads();

    {
      const int lh = ltid >> 3, tp = (ltid & 7) * 2;
      float v0 = (tok[tp] >= 0) ? ((sp_red[(0 * 16 + lh) * 16 + tp] + sp_red[(1 * 16 + lh) * 16 + tp]) +
                                   (sp_red[(2 * 16 + lh) * 16 + tp] + sp_red[(3 * 16 + lh) * 16 + tp])) * q_scale : -INFINITY;
      float v1 = (tok[tp + 1] >= 0) ? ((sp_red[(0 * 16 + lh) * 16 + tp + 1] + sp_red[(1 * 16 + lh) * 16 + tp + 1]) +
                                       (sp_red[(2 * 16 + lh) * 16 + tp + 1] + sp_red[(3 * 16 + lh) * 16 + tp + 1])) * q_scale : -INFINITY;
      float mx = fmaxf(v0, v1);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      float m_old = m_s[lh];
      mx = fmaxf(m_old, mx);
      float p0 = (tok[tp] >= 0) ? expf(v0 - mx) : 0.f;
      float p1 = (tok[tp + 1] >= 0) ? expf(v1 - mx) : 0.f;
      *reinterpret_cast<__half2*>(&pb[lh * 24 + tp]) = __floats2half2_rn(p0, p1);
      float lp = p0 + p1;
      lp += __shfl_xor_sync(0xffffffffu, lp, 1);
      lp += __shfl_xor_sync(0xffffffffu, lp, 2);
      lp += __shfl_xor_sync(0xffffffffu, lp, 4);
      if ((ltid & 7) == 0) {
        float alpha = (m_old == -INFINITY) ? 0.f : expf(m_old - mx);
        al_s[lh] = alpha;
        m_s[lh] = mx;
        l_s[lh] = l_s[lh] * alpha + lp;
      }
    }
    __syncthreads();

    const float a0 = al_s[gr], a1 = al_s[gr + 8];
#pragma unroll
    for (int t = 0; t < 16; ++t) { o[t][0] *= a0; o[t][1] *= a0; o[t][2] *= a1; o[t][3] *= a1; }
    unsigned pa0 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 2 * qd]);
    unsigned pa1 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 2 * qd]);
    unsigned pa2 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 8 + 2 * qd]);
    unsigned pa3 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 8 + 2 * qd]);
    const int col_base = lw * 128;
    const int ld_row = lane & 15, ld_c8 = (lane >> 4) * 8;
#pragma unroll
    for (int t = 0; t < 16; t += 2) {
      unsigned vb0, vb1, vb2, vb3;
      ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &kv[ld_row * kPadQ + col_base + t * 8 + ld_c8]);
      mma_f16(o[t],     pa0, pa1, pa2, pa3, vb0, vb1);
      mma_f16(o[t + 1], pa0, pa1, pa2, pa3, vb2, vb3);
    }
  }

  if (ltid < 16) {
    float l = l_s[ltid];
    int h = hg * 16 + ltid;
    uint8_t* rp = dcp_send + (static_cast<size_t>(h / kLocalHeads) * S + r) * kDcpSliceRowBytes;
    reinterpret_cast<float*>(rp + kLocalHeads * kCdim * sizeof(BF))[h % kLocalHeads] =
        (l > 0.f) ? (m_s[ltid] + logf(l)) : -INFINITY;
    al_s[ltid] = (l > 0.f) ? (1.f / l) : 0.f;
  }
  __syncthreads();
  const int h0 = hg * 16 + gr, h1 = h0 + 8;
  BF* ob0 = reinterpret_cast<BF*>(dcp_send + (static_cast<size_t>(h0 / kLocalHeads) * S + r) * kDcpSliceRowBytes) + (h0 % kLocalHeads) * kCdim;
  BF* ob1 = reinterpret_cast<BF*>(dcp_send + (static_cast<size_t>(h1 / kLocalHeads) * S + r) * kDcpSliceRowBytes) + (h1 % kLocalHeads) * kCdim;
  const float inv0 = al_s[gr], inv1 = al_s[gr + 8];
  const int col_base = lw * 128;
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    int c = col_base + t * 8 + 2 * qd;
    ob0[c] = __float2bfloat16_rn(o[t][0] * inv0); ob0[c + 1] = __float2bfloat16_rn(o[t][1] * inv0);
    ob1[c] = __float2bfloat16_rn(o[t][2] * inv1); ob1[c + 1] = __float2bfloat16_rn(o[t][3] * inv1);
  }
}

// Wave-5B Replicated-KV Local-24-Head Prefill (<=64K): eliminates 56-113 MB q_abs gather + 50-101 MB dcp_a2a!
struct alignas(16) DsaPackedSlot {
  __nv_fp8_storage_t kv_fp8[kCdim];     // offset   0 (512 B, 16B aligned)
  BF k_pe[kRope];                       // offset 512 (128 B, 16B aligned)
  __nv_fp8_storage_t idx_fp8[kIdxDim];  // offset 640 (128 B, 16B aligned)
  __half kv_sc[4];                      // offset 768 (8 B, 16B aligned)
  __half idx_sc;                        // offset 776 (2 B)
  uint8_t pad[6];                       // offset 778 (6 B -> total 784 B = 49 * 16B)
};
static_assert(sizeof(DsaPackedSlot) == 784);

__global__ void __launch_bounds__(256)
k_dsa_pack_dcp_slots(const __nv_fp8_storage_t* __restrict__ kv_fp8, const __half* __restrict__ kv_sc,
                     const BF* __restrict__ k_pe, const __nv_fp8_storage_t* __restrict__ idx_fp8,
                     const __half* __restrict__ idx_sc, int m_mine, DsaPackedSlot* __restrict__ out) {
  const int slot = blockIdx.x;
  const int tid = threadIdx.x;
  if (slot >= m_mine) return;
  DsaPackedSlot& dst = out[slot];
  if (tid < 32)
    reinterpret_cast<uint4*>(dst.kv_fp8)[tid] =
        reinterpret_cast<const uint4*>(kv_fp8 + static_cast<size_t>(slot) * kCdim)[tid];
  if (tid < 4) dst.kv_sc[tid] = kv_sc[static_cast<size_t>(slot) * 4 + tid];
  if (tid < 8)
    reinterpret_cast<uint4*>(dst.k_pe)[tid] =
        reinterpret_cast<const uint4*>(k_pe + static_cast<size_t>(slot) * kRope)[tid];
  if (tid < 8)
    reinterpret_cast<uint4*>(dst.idx_fp8)[tid] =
        reinterpret_cast<const uint4*>(idx_fp8 + static_cast<size_t>(slot) * kIdxDim)[tid];
  if (tid == 0) dst.idx_sc = idx_sc[slot];
}

__global__ void __launch_bounds__(256)
k_dsa_unpack_global_slots(const DsaPackedSlot* __restrict__ gathered, int m_max, int n_past,
                          __nv_fp8_storage_t* __restrict__ kv_fp8, __half* __restrict__ kv_sc,
                          BF* __restrict__ k_pe, __nv_fp8_storage_t* __restrict__ idx_fp8,
                          __half* __restrict__ idx_sc) {
  const int pos = blockIdx.x;
  const int tid = threadIdx.x;
  if (pos >= n_past) return;
  const int owner = dcp_owner(pos);
  const int slot = dcp_local_slot(pos);
  const DsaPackedSlot& src = gathered[static_cast<size_t>(owner) * m_max + slot];
  if (tid < 32)
    reinterpret_cast<uint4*>(kv_fp8 + static_cast<size_t>(pos) * kCdim)[tid] =
        reinterpret_cast<const uint4*>(src.kv_fp8)[tid];
  if (tid < 4) kv_sc[static_cast<size_t>(pos) * 4 + tid] = src.kv_sc[tid];
  if (tid < 8)
    reinterpret_cast<uint4*>(k_pe + static_cast<size_t>(pos) * kRope)[tid] =
        reinterpret_cast<const uint4*>(src.k_pe)[tid];
  if (idx_fp8 && tid < 8)
    reinterpret_cast<uint4*>(idx_fp8 + static_cast<size_t>(pos) * kIdxDim)[tid] =
        reinterpret_cast<const uint4*>(src.idx_fp8)[tid];
  if (idx_sc && tid == 0) idx_sc[pos] = src.idx_sc;
}

// Quantize all `n` new rows into BOTH global temp buffers `[host_pos..host_pos+n)` AND rank's DCP cache!
__global__ void __launch_bounds__(256)
k_dsa_quant_store_global_and_dcp(
    const BF* __restrict__ kva, const BF* __restrict__ kv_ln_w,
    const BF* __restrict__ ik_raw, const BF* __restrict__ ik_w, const BF* __restrict__ ik_b,
    int host_pos, int rows, int rank, int local_cap,
    __nv_fp8_storage_t* __restrict__ g_kv_fp8, __half* __restrict__ g_kv_sc, BF* __restrict__ g_k_pe,
    __nv_fp8_storage_t* __restrict__ g_idx_fp8, __half* __restrict__ g_idx_sc,
    __nv_fp8_storage_t* __restrict__ d_kv_fp8, __half* __restrict__ d_kv_sc, BF* __restrict__ d_k_pe,
    __nv_fp8_storage_t* __restrict__ d_idx_fp8, __half* __restrict__ d_idx_sc) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int pos = host_pos + r;
  const bool own = (dcp_owner(pos) == rank);
  const int dslot = own ? dcp_local_slot(pos) : -1;
  const bool store_dcp = own && (dslot >= 0 && dslot < local_cap);
  const int tid = threadIdx.x;
  const BF* src_kv = kva + static_cast<size_t>(r) * kKvWidth;

  float v0 = __bfloat162float(src_kv[tid]);
  float v1 = __bfloat162float(src_kv[tid + 256]);
  float ss = block_sum_256(v0 * v0 + v1 * v1);
  float inv = rsqrtf(ss / float(kCdim) + kEps);
  v0 *= inv * __bfloat162float(kv_ln_w[tid]);
  v1 *= inv * __bfloat162float(kv_ln_w[tid + 256]);

  __shared__ float sm_max[4][4];
  auto quant_half = [&](float val, int blk, int col_in_blk) {
    float mx = fabsf(val);
#pragma unroll
    for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    if ((tid & 31) == 0) sm_max[blk][col_in_blk >> 5] = mx;
    __syncthreads();
    float bmax = fmaxf(fmaxf(sm_max[blk][0], sm_max[blk][1]), fmaxf(sm_max[blk][2], sm_max[blk][3]));
    __half hs = __float2half_rn(bmax > 0.f ? (bmax / 448.f) : 1.f);
    float inv_s = __half2float(hs) > 0.f ? (1.f / __half2float(hs)) : 0.f;
    __nv_fp8_storage_t qv = __nv_cvt_float_to_fp8(val * inv_s, __NV_SATFINITE, __NV_E4M3);
    if (col_in_blk == 0) {
      g_kv_sc[static_cast<size_t>(pos) * 4 + blk] = hs;
      if (store_dcp) d_kv_sc[static_cast<size_t>(dslot) * 4 + blk] = hs;
    }
    g_kv_fp8[static_cast<size_t>(pos) * kCdim + blk * 128 + col_in_blk] = qv;
    if (store_dcp) d_kv_fp8[static_cast<size_t>(dslot) * kCdim + blk * 128 + col_in_blk] = qv;
  };
  quant_half(v0, tid >> 7, tid & 127);
  quant_half(v1, 2 + (tid >> 7), tid & 127);

  if (tid < kRope) {
    BF pv = src_kv[kCdim + tid];
    g_k_pe[static_cast<size_t>(pos) * kRope + tid] = pv;
    if (store_dcp) d_k_pe[static_cast<size_t>(dslot) * kRope + tid] = pv;
  }

  if (g_idx_fp8 || store_dcp) {
    const BF* src_ik = ik_raw + static_cast<size_t>(r) * kIdxDim;
    float ik_val = (tid < kIdxDim) ? __bfloat162float(src_ik[tid]) : 0.f;
    float mean = block_sum_256(ik_val) / float(kIdxDim);
    float diff = (tid < kIdxDim) ? (ik_val - mean) : 0.f;
    float ik_inv = rsqrtf(block_sum_256(diff * diff) / float(kIdxDim) + kEps);
    float norm_ik = (tid < kIdxDim)
                        ? fmaf(diff * ik_inv, __bfloat162float(ik_w[tid]), __bfloat162float(ik_b[tid]))
                        : 0.f;
    float amax = fabsf(norm_ik);
#pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    __shared__ float ik_wmax[4];
    if (tid < 128 && (tid & 31) == 0) ik_wmax[tid >> 5] = amax;
    __syncthreads();
    if (tid < kIdxDim) {
      float m = fmaxf(fmaxf(ik_wmax[0], ik_wmax[1]), fmaxf(ik_wmax[2], ik_wmax[3]));
      __half hs = __float2half_rn(m > 0.f ? (m / 448.f) : 1.f);
      float inv_s = __half2float(hs) > 0.f ? (1.f / __half2float(hs)) : 0.f;
      __nv_fp8_storage_t qv = __nv_cvt_float_to_fp8(norm_ik * inv_s, __NV_SATFINITE, __NV_E4M3);
      if (g_idx_fp8) {
        if (tid == 0) g_idx_sc[pos] = hs;
        g_idx_fp8[static_cast<size_t>(pos) * kIdxDim + tid] = qv;
      }
      if (store_dcp) {
        if (tid == 0) d_idx_sc[dslot] = hs;
        d_idx_fp8[static_cast<size_t>(dslot) * kIdxDim + tid] = qv;
      }
    }
  }
}

// Local 24-Head Causal Dense FlashMLA V5 (reads q_abs_loc [n][24][576], writes o_merged [n][24][512], ZERO RDMA!).
// Grid: (2, (n + 1) / 2), 256 thr, kMlaV5Smem.
__global__ void __launch_bounds__(256, 2)
k_dsa_flash_mla_fp8_prefill_local24_dense_v5(
    const BF* __restrict__ q_loc, int n, int pos0,
    const __nv_fp8_storage_t* __restrict__ kv_fp8, const __half* __restrict__ kv_sc,
    const BF* __restrict__ k_pe, BF* __restrict__ o_merged) {
  const int r0 = static_cast<int>(blockIdx.y) * 2;
  const int hg = blockIdx.x;  // 0 -> heads 0..15, 1 -> heads 16..23
  if (r0 >= n) return;
  const int tid = threadIdx.x;
  const int q_idx = tid >> 7;
  const int ltid = tid & 127;
  const int lw = ltid >> 5;
  const int lane = ltid & 31, gr = lane >> 2, qd = lane & 3;
  const int r = r0 + q_idx;
  const bool valid_r = (r < n);
  const int m0 = pos0 + r0 + 1;
  const int m1 = (r0 + 1 < n) ? (pos0 + r0 + 2) : 0;
  const int m_max = max(m0, m1);
  const int m_my = (q_idx == 0) ? m0 : m1;

  constexpr int kPadQ = kKvWidth + 8;
  extern __shared__ __align__(16) unsigned char smem[];
  __half* kv = reinterpret_cast<__half*>(smem);
  __half* pb_all = kv + kMlaSub * kPadQ;
  float* sp_red_all = reinterpret_cast<float*>(pb_all + 2 * 16 * 24);
  float* m_all = sp_red_all + 2 * 4 * 16 * 16;
  float* l_all = m_all + 2 * 16;
  float* al_all = l_all + 2 * 16;

  __half* pb = pb_all + q_idx * 16 * 24;
  float* sp_red = sp_red_all + q_idx * 4 * 16 * 16;
  float* m_s = m_all + q_idx * 16;
  float* l_s = l_all + q_idx * 16;
  float* al_s = al_all + q_idx * 16;

  unsigned q_reg[9][4] = {};
  const int k_start = lw * 144;
  const int h0 = hg * 16 + gr, h1 = h0 + 8;
  if (valid_r) {
    const BF* qsrc0 = (h0 < kLocalHeads) ? (q_loc + (static_cast<size_t>(r) * kLocalHeads + h0) * kKvWidth) : nullptr;
    const BF* qsrc1 = (h1 < kLocalHeads) ? (q_loc + (static_cast<size_t>(r) * kLocalHeads + h1) * kKvWidth) : nullptr;
#pragma unroll
    for (int ki = 0; ki < 9; ++ki) {
      int k = k_start + ki * 16;
      if (qsrc0) {
        q_reg[ki][0] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc0 + k + 2 * qd));
        q_reg[ki][2] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc0 + k + 8 + 2 * qd));
      }
      if (qsrc1) {
        q_reg[ki][1] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc1 + k + 2 * qd));
        q_reg[ki][3] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc1 + k + 8 + 2 * qd));
      }
    }
  }
  if (ltid < 16) { m_s[ltid] = -INFINITY; l_s[ltid] = 0.f; }

  float o[16][4];
#pragma unroll
  for (int t = 0; t < 16; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.f;
  const float q_scale = rsqrtf(float(kDim + kRope));

  for (int base = 0; base < m_max; base += kMlaSub) {
    __syncthreads();
    for (int i = tid; i < kMlaSub * (kCdim / 8); i += 256) {
      int t = i / (kCdim / 8), c8 = (i % (kCdim / 8)) * 8, slot = base + t;
      if (slot < m_max) {
        uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(kv_fp8 + static_cast<size_t>(slot) * kCdim + c8));
        __half bsc_h = __ldg(&kv_sc[static_cast<size_t>(slot) * 4 + (c8 >> 7)]);
        __half2 bsc2 = __halves2half2(bsc_h, bsc_h);
        __half2_raw r0v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x & 0xffffu), __NV_E4M3);
        __half2_raw r1v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x >> 16), __NV_E4M3);
        __half2_raw r2v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y & 0xffffu), __NV_E4M3);
        __half2_raw r3v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y >> 16), __NV_E4M3);
        __half2 hv0 = __hmul2(*reinterpret_cast<const __half2*>(&r0v), bsc2);
        __half2 hv1 = __hmul2(*reinterpret_cast<const __half2*>(&r1v), bsc2);
        __half2 hv2 = __hmul2(*reinterpret_cast<const __half2*>(&r2v), bsc2);
        __half2 hv3 = __hmul2(*reinterpret_cast<const __half2*>(&r3v), bsc2);
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(
            *reinterpret_cast<const unsigned*>(&hv0), *reinterpret_cast<const unsigned*>(&hv1),
            *reinterpret_cast<const unsigned*>(&hv2), *reinterpret_cast<const unsigned*>(&hv3));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    if (tid < 128) {
      int t = tid >> 3, c8 = (tid & 7) * 8, slot = base + t;
      if (slot < m_max) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(k_pe + static_cast<size_t>(slot) * kRope + c8));
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(
            bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    if (valid_r && base < m_my) {
      float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ki = 0; ki < 9; ++ki) {
        int k = k_start + ki * 16;
        unsigned b0, b1, b2, b3;
        ldmatrix_x2(b0, b1, &kv[(lane & 7) * kPadQ + k + ((lane >> 3) & 1) * 8]);
        ldmatrix_x2(b2, b3, &kv[(8 + (lane & 7)) * kPadQ + k + ((lane >> 3) & 1) * 8]);
        mma_f16(s0, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b0, b1);
        mma_f16(s1, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b2, b3);
      }
      sp_red[(lw * 16 + gr) * 16 + 2 * qd]         = s0[0];
      sp_red[(lw * 16 + gr) * 16 + 2 * qd + 1]     = s0[1];
      sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd]     = s0[2];
      sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd + 1] = s0[3];
      sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd]     = s1[0];
      sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd + 1] = s1[1];
      sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd] = s1[2];
      sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd + 1] = s1[3];
    }
    __syncthreads();

    if (valid_r && base < m_my) {
      const int lh = ltid >> 3, tp = (ltid & 7) * 2;
      float v0 = (base + tp < m_my) ? ((sp_red[(0 * 16 + lh) * 16 + tp] + sp_red[(1 * 16 + lh) * 16 + tp]) +
                                       (sp_red[(2 * 16 + lh) * 16 + tp] + sp_red[(3 * 16 + lh) * 16 + tp])) * q_scale : -INFINITY;
      float v1 = (base + tp + 1 < m_my) ? ((sp_red[(0 * 16 + lh) * 16 + tp + 1] + sp_red[(1 * 16 + lh) * 16 + tp + 1]) +
                                           (sp_red[(2 * 16 + lh) * 16 + tp + 1] + sp_red[(3 * 16 + lh) * 16 + tp + 1])) * q_scale : -INFINITY;
      float mx = fmaxf(v0, v1);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      float m_old = m_s[lh];
      mx = fmaxf(m_old, mx);
      float p0 = (base + tp < m_my) ? expf(v0 - mx) : 0.f;
      float p1 = (base + tp + 1 < m_my) ? expf(v1 - mx) : 0.f;
      *reinterpret_cast<__half2*>(&pb[lh * 24 + tp]) = __floats2half2_rn(p0, p1);
      float lp = p0 + p1;
      lp += __shfl_xor_sync(0xffffffffu, lp, 1);
      lp += __shfl_xor_sync(0xffffffffu, lp, 2);
      lp += __shfl_xor_sync(0xffffffffu, lp, 4);
      if ((ltid & 7) == 0) {
        float alpha = (m_old == -INFINITY) ? 0.f : expf(m_old - mx);
        al_s[lh] = alpha; m_s[lh] = mx; l_s[lh] = l_s[lh] * alpha + lp;
      }
    }
    __syncthreads();

    if (valid_r && base < m_my) {
      const float a0 = al_s[gr], a1 = al_s[gr + 8];
#pragma unroll
      for (int t = 0; t < 16; ++t) { o[t][0] *= a0; o[t][1] *= a0; o[t][2] *= a1; o[t][3] *= a1; }
      unsigned pa0 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 2 * qd]);
      unsigned pa1 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 2 * qd]);
      unsigned pa2 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 8 + 2 * qd]);
      unsigned pa3 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 8 + 2 * qd]);
      const int col_base = lw * 128;
      const int ld_row = lane & 15, ld_c8 = (lane >> 4) * 8;
#pragma unroll
      for (int t = 0; t < 16; t += 2) {
        unsigned vb0, vb1, vb2, vb3;
        ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &kv[ld_row * kPadQ + col_base + t * 8 + ld_c8]);
        mma_f16(o[t],     pa0, pa1, pa2, pa3, vb0, vb1);
        mma_f16(o[t + 1], pa0, pa1, pa2, pa3, vb2, vb3);
      }
    }
  }

  if (!valid_r) return;
  const float inv0 = (l_s[gr] > 0.f) ? (1.f / l_s[gr]) : 0.f;
  const float inv1 = (l_s[gr + 8] > 0.f) ? (1.f / l_s[gr + 8]) : 0.f;
  const int col_base = lw * 128;
  BF* ob0 = (h0 < kLocalHeads) ? (o_merged + (static_cast<size_t>(r) * kLocalHeads + h0) * kCdim) : nullptr;
  BF* ob1 = (h1 < kLocalHeads) ? (o_merged + (static_cast<size_t>(r) * kLocalHeads + h1) * kCdim) : nullptr;
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    int c = col_base + t * 8 + 2 * qd;
    if (ob0) { ob0[c] = __float2bfloat16_rn(o[t][0] * inv0); ob0[c + 1] = __float2bfloat16_rn(o[t][1] * inv0); }
    if (ob1) { ob1[c] = __float2bfloat16_rn(o[t][2] * inv1); ob1[c + 1] = __float2bfloat16_rn(o[t][3] * inv1); }
  }
}

// Local 24-Head Sparse FlashMLA V5 (1 CTA/token handles ALL 24 heads sharing 1 KV load! Writes o_merged directly!).
// Grid: (1, n), 256 thr, kMlaV5Smem.
__global__ void __launch_bounds__(256, 2)
k_dsa_flash_mla_fp8_prefill_local24_sparse_v5(
    const BF* __restrict__ q_loc, int n, int pos0,
    const __nv_fp8_storage_t* __restrict__ kv_fp8, const __half* __restrict__ kv_sc,
    const BF* __restrict__ k_pe, const int* __restrict__ final_ids, BF* __restrict__ o_merged) {
  const int r = blockIdx.y;
  if (r >= n) return;
  const int tid = threadIdx.x;
  const int g_idx = tid >> 7;  // 0 -> heads 0..15, 1 -> heads 16..23
  const int ltid = tid & 127;
  const int lw = ltid >> 5;
  const int lane = ltid & 31, gr = lane >> 2, qd = lane & 3;
  const int m_tot = min(pos0 + r + 1, kWindow);

  constexpr int kPadQ = kKvWidth + 8;
  extern __shared__ __align__(16) unsigned char smem[];
  __half* kv = reinterpret_cast<__half*>(smem);
  __half* pb_all = kv + kMlaSub * kPadQ;
  float* sp_red_all = reinterpret_cast<float*>(pb_all + 2 * 16 * 24);
  float* m_all = sp_red_all + 2 * 4 * 16 * 16;
  float* l_all = m_all + 2 * 16;
  float* al_all = l_all + 2 * 16;
  int* tok = reinterpret_cast<int*>(al_all + 2 * 16);

  __half* pb = pb_all + g_idx * 16 * 24;
  float* sp_red = sp_red_all + g_idx * 4 * 16 * 16;
  float* m_s = m_all + g_idx * 16;
  float* l_s = l_all + g_idx * 16;
  float* al_s = al_all + g_idx * 16;

  unsigned q_reg[9][4] = {};
  const int k_start = lw * 144;
  const int h0 = g_idx * 16 + gr, h1 = h0 + 8;
  {
    const BF* qsrc0 = (h0 < kLocalHeads) ? (q_loc + (static_cast<size_t>(r) * kLocalHeads + h0) * kKvWidth) : nullptr;
    const BF* qsrc1 = (h1 < kLocalHeads) ? (q_loc + (static_cast<size_t>(r) * kLocalHeads + h1) * kKvWidth) : nullptr;
#pragma unroll
    for (int ki = 0; ki < 9; ++ki) {
      int k = k_start + ki * 16;
      if (qsrc0) {
        q_reg[ki][0] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc0 + k + 2 * qd));
        q_reg[ki][2] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc0 + k + 8 + 2 * qd));
      }
      if (qsrc1) {
        q_reg[ki][1] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc1 + k + 2 * qd));
        q_reg[ki][3] = bf16x2_to_f16x2(*reinterpret_cast<const unsigned*>(qsrc1 + k + 8 + 2 * qd));
      }
    }
  }
  if (ltid < 16) { m_s[ltid] = -INFINITY; l_s[ltid] = 0.f; }

  float o[16][4];
#pragma unroll
  for (int t = 0; t < 16; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.f;
  const int* r_ids = final_ids + static_cast<size_t>(r) * kWindow;
  const float q_scale = rsqrtf(float(kDim + kRope));

  for (int base = 0; base < m_tot; base += kMlaSub) {
    __syncthreads();
    if (tid < kMlaSub) tok[tid] = (base + tid < m_tot) ? r_ids[base + tid] : -1;
    __syncthreads();

    for (int i = tid; i < kMlaSub * (kCdim / 8); i += 256) {
      int t = i / (kCdim / 8), c8 = (i % (kCdim / 8)) * 8, slot = tok[t];
      if (slot >= 0) {
        uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(kv_fp8 + static_cast<size_t>(slot) * kCdim + c8));
        __half bsc_h = __ldg(&kv_sc[static_cast<size_t>(slot) * 4 + (c8 >> 7)]);
        __half2 bsc2 = __halves2half2(bsc_h, bsc_h);
        __half2_raw r0v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x & 0xffffu), __NV_E4M3);
        __half2_raw r1v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.x >> 16), __NV_E4M3);
        __half2_raw r2v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y & 0xffffu), __NV_E4M3);
        __half2_raw r3v = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw8.y >> 16), __NV_E4M3);
        __half2 hv0 = __hmul2(*reinterpret_cast<const __half2*>(&r0v), bsc2);
        __half2 hv1 = __hmul2(*reinterpret_cast<const __half2*>(&r1v), bsc2);
        __half2 hv2 = __hmul2(*reinterpret_cast<const __half2*>(&r2v), bsc2);
        __half2 hv3 = __hmul2(*reinterpret_cast<const __half2*>(&r3v), bsc2);
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(
            *reinterpret_cast<const unsigned*>(&hv0), *reinterpret_cast<const unsigned*>(&hv1),
            *reinterpret_cast<const unsigned*>(&hv2), *reinterpret_cast<const unsigned*>(&hv3));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    if (tid < 128) {
      int t = tid >> 3, c8 = (tid & 7) * 8, slot = tok[t];
      if (slot >= 0) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(k_pe + static_cast<size_t>(slot) * kRope + c8));
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(
            bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
      } else {
        *reinterpret_cast<uint4*>(&kv[t * kPadQ + kCdim + c8]) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ki = 0; ki < 9; ++ki) {
      int k = k_start + ki * 16;
      unsigned b0, b1, b2, b3;
      ldmatrix_x2(b0, b1, &kv[(lane & 7) * kPadQ + k + ((lane >> 3) & 1) * 8]);
      ldmatrix_x2(b2, b3, &kv[(8 + (lane & 7)) * kPadQ + k + ((lane >> 3) & 1) * 8]);
      mma_f16(s0, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b0, b1);
      mma_f16(s1, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b2, b3);
    }
    sp_red[(lw * 16 + gr) * 16 + 2 * qd]         = s0[0];
    sp_red[(lw * 16 + gr) * 16 + 2 * qd + 1]     = s0[1];
    sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd]     = s0[2];
    sp_red[(lw * 16 + gr + 8) * 16 + 2 * qd + 1] = s0[3];
    sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd]     = s1[0];
    sp_red[(lw * 16 + gr) * 16 + 8 + 2 * qd + 1] = s1[1];
    sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd] = s1[2];
    sp_red[(lw * 16 + gr + 8) * 16 + 8 + 2 * qd + 1] = s1[3];
    __syncthreads();

    {
      const int lh = ltid >> 3, tp = (ltid & 7) * 2;
      float v0 = (tok[tp] >= 0) ? ((sp_red[(0 * 16 + lh) * 16 + tp] + sp_red[(1 * 16 + lh) * 16 + tp]) +
                                   (sp_red[(2 * 16 + lh) * 16 + tp] + sp_red[(3 * 16 + lh) * 16 + tp])) * q_scale : -INFINITY;
      float v1 = (tok[tp + 1] >= 0) ? ((sp_red[(0 * 16 + lh) * 16 + tp + 1] + sp_red[(1 * 16 + lh) * 16 + tp + 1]) +
                                       (sp_red[(2 * 16 + lh) * 16 + tp + 1] + sp_red[(3 * 16 + lh) * 16 + tp + 1])) * q_scale : -INFINITY;
      float mx = fmaxf(v0, v1);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      float m_old = m_s[lh];
      mx = fmaxf(m_old, mx);
      float p0 = (tok[tp] >= 0) ? expf(v0 - mx) : 0.f;
      float p1 = (tok[tp + 1] >= 0) ? expf(v1 - mx) : 0.f;
      *reinterpret_cast<__half2*>(&pb[lh * 24 + tp]) = __floats2half2_rn(p0, p1);
      float lp = p0 + p1;
      lp += __shfl_xor_sync(0xffffffffu, lp, 1);
      lp += __shfl_xor_sync(0xffffffffu, lp, 2);
      lp += __shfl_xor_sync(0xffffffffu, lp, 4);
      if ((ltid & 7) == 0) {
        float alpha = (m_old == -INFINITY) ? 0.f : expf(m_old - mx);
        al_s[lh] = alpha; m_s[lh] = mx; l_s[lh] = l_s[lh] * alpha + lp;
      }
    }
    __syncthreads();

    const float a0 = al_s[gr], a1 = al_s[gr + 8];
#pragma unroll
    for (int t = 0; t < 16; ++t) { o[t][0] *= a0; o[t][1] *= a0; o[t][2] *= a1; o[t][3] *= a1; }
    unsigned pa0 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 2 * qd]);
    unsigned pa1 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 2 * qd]);
    unsigned pa2 = *reinterpret_cast<const unsigned*>(&pb[gr * 24 + 8 + 2 * qd]);
    unsigned pa3 = *reinterpret_cast<const unsigned*>(&pb[(gr + 8) * 24 + 8 + 2 * qd]);
    const int col_base = lw * 128;
    const int ld_row = lane & 15, ld_c8 = (lane >> 4) * 8;
#pragma unroll
    for (int t = 0; t < 16; t += 2) {
      unsigned vb0, vb1, vb2, vb3;
      ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &kv[ld_row * kPadQ + col_base + t * 8 + ld_c8]);
      mma_f16(o[t],     pa0, pa1, pa2, pa3, vb0, vb1);
      mma_f16(o[t + 1], pa0, pa1, pa2, pa3, vb2, vb3);
    }
  }

  const float inv0 = (l_s[gr] > 0.f) ? (1.f / l_s[gr]) : 0.f;
  const float inv1 = (l_s[gr + 8] > 0.f) ? (1.f / l_s[gr + 8]) : 0.f;
  const int col_base = lw * 128;
  BF* ob0 = (h0 < kLocalHeads) ? (o_merged + (static_cast<size_t>(r) * kLocalHeads + h0) * kCdim) : nullptr;
  BF* ob1 = (h1 < kLocalHeads) ? (o_merged + (static_cast<size_t>(r) * kLocalHeads + h1) * kCdim) : nullptr;
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    int c = col_base + t * 8 + 2 * qd;
    if (ob0) { ob0[c] = __float2bfloat16_rn(o[t][0] * inv0); ob0[c + 1] = __float2bfloat16_rn(o[t][1] * inv0); }
    if (ob1) { ob1[c] = __float2bfloat16_rn(o[t][2] * inv1); ob1[c + 1] = __float2bfloat16_rn(o[t][3] * inv1); }
  }
}

inline void ensure_dsa_mla_dense2_smem() {
  ck(cudaFuncSetAttribute(k_dsa_flash_mla_fp8_prefill_dense2,
                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                          static_cast<int>(kMlaDense2Smem)),
     "dsa_mla_dense2 smem");
  ck(cudaFuncSetAttribute(k_dsa_flash_mla_fp8_prefill_sparse2,
                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                          static_cast<int>(kMlaSplit2Smem)),
     "dsa_mla_sparse2 smem");
  ck(cudaFuncSetAttribute(k_dsa_flash_mla_fp8_split2,
                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                          static_cast<int>(kMlaSplit2Smem)),
     "dsa_mla_split2 smem");
}

// Merge 4 All-to-All received slices [4][rows][kDcpSliceRowBytes] -> o_merged [rows][24][512] BF16!
__global__ void __launch_bounds__(256)
k_dsa_dcp_merge_ranks_a2a(const uint8_t* __restrict__ recv_a2a, int rows,
                          BF* __restrict__ o_merged) {
  glm53_pdl::wait();
  const int hl = blockIdx.x;  // 0..23
  const int r = blockIdx.y;
  if (r >= rows || hl >= kLocalHeads) return;
  const int tid = threadIdx.x;
  const size_t rank_stride = static_cast<size_t>(rows) * kDcpSliceRowBytes;

  float lse[kWorld];
  float mx = -INFINITY;
#pragma unroll
  for (int p = 0; p < kWorld; ++p) {
    const uint8_t* rp = recv_a2a + p * rank_stride + static_cast<size_t>(r) * kDcpSliceRowBytes;
    const float* lse_p = reinterpret_cast<const float*>(rp + kLocalHeads * kCdim * sizeof(BF));
    lse[p] = lse_p[hl];
    mx = fmaxf(mx, lse[p]);
  }
  float w[kWorld];
  float denom = 0.f;
#pragma unroll
  for (int p = 0; p < kWorld; ++p) {
    w[p] = (lse[p] == -INFINITY) ? 0.f : expf(lse[p] - mx);
    denom += w[p];
  }
  const float inv = (denom > 0.f) ? (1.f / denom) : 0.f;
  BF* dst = o_merged + (static_cast<size_t>(r) * kLocalHeads + hl) * kCdim;
  for (int c = tid; c < kCdim; c += 256) {
    float acc = 0.f;
#pragma unroll
    for (int p = 0; p < kWorld; ++p) {
      if (w[p] > 0.f) {
        const BF* op = reinterpret_cast<const BF*>(
            recv_a2a + p * rank_stride + static_cast<size_t>(r) * kDcpSliceRowBytes) + hl * kCdim;
        acc = fmaf(w[p], __bfloat162float(op[c]), acc);
      }
    }
    dst[c] = __float2bfloat16_rn(acc * inv);
  }
}

// Wave-6C Fused RDMA Collect + DCP A2A Merge (eliminates 24 collect_copy launches + 3 MB dcp_recv roundtrip!).
// Grid: dim3(kLocalHeads, R), 256 threads (each thread merges 2 BF16 cols -> 512 cols in 1 vectorized pass!).
__global__ void __launch_bounds__(256)
k_dsa_dcp_merge_ranks_a2a_rdma(const uint8_t* __restrict__ own_a2a, RdmaFabricDevView rdma, int rows,
                               BF* __restrict__ o_merged) {
  glm53_pdl::wait();
  const int hl = blockIdx.x;  // 0..23
  const int r = blockIdx.y;
  if (r >= rows || hl >= kLocalHeads) return;
  const int tid = threadIdx.x;
  const std::uint64_t q = *rdma.seq;
  const auto slot = static_cast<std::uint32_t>(q % rdma.slots);
  if (tid < kWorld && static_cast<std::uint32_t>(tid) != rdma.rank) {
    for (std::uint32_t it = 1; v2_load_sys(rdma.flags + static_cast<std::size_t>(slot) * kWorld + tid) < q; ++it)
      if ((it & 1023U) == 0 && v2_load_sys(rdma.abort_word)) break;
  }
  __syncthreads();

  const uint8_t* rptrs[kWorld];
  float lse[kWorld];
  float mx = -INFINITY;
#pragma unroll
  for (std::uint32_t p = 0; p < kWorld; ++p) {
    const uint8_t* rp =
        (p == rdma.rank)
            ? (own_a2a + (static_cast<size_t>(rdma.rank) * rows + r) * kDcpSliceRowBytes)
            : (reinterpret_cast<const uint8_t*>(
                   rdma.recv_ring + (static_cast<std::size_t>(slot) * kWorld + p) * rdma.max_bytes) +
               static_cast<size_t>(r) * kDcpSliceRowBytes);
    rptrs[p] = rp;
    const float* lse_p = reinterpret_cast<const float*>(rp + kLocalHeads * kCdim * sizeof(BF));
    lse[p] = (p == rdma.rank) ? lse_p[hl] : __ldcv(lse_p + hl);
    mx = fmaxf(mx, lse[p]);
  }
  float w[kWorld];
  float denom = 0.f;
#pragma unroll
  for (int p = 0; p < kWorld; ++p) {
    w[p] = (lse[p] == -INFINITY) ? 0.f : expf(lse[p] - mx);
    denom += w[p];
  }
  const float inv = (denom > 0.f) ? (1.f / denom) : 0.f;
  float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
  for (std::uint32_t p = 0; p < kWorld; ++p) {
    if (w[p] > 0.f) {
      const unsigned* op = reinterpret_cast<const unsigned*>(
          reinterpret_cast<const BF*>(rptrs[p]) + hl * kCdim);
      unsigned raw = (p == rdma.rank) ? op[tid] : __ldcv(op + tid);
      float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
      acc0 = fmaf(w[p], fv.x, acc0);
      acc1 = fmaf(w[p], fv.y, acc1);
    }
  }
  __nv_bfloat162 out2 = __floats2bfloat162_rn(acc0 * inv, acc1 * inv);
  reinterpret_cast<unsigned*>(o_merged + (static_cast<size_t>(r) * kLocalHeads + hl) * kCdim)[tid] =
      *reinterpret_cast<const unsigned*>(&out2);
}

// Merge 4 gathered ranks' (O_p, lse_p) for THIS rank's 24 owned heads -> o_merged [R][24][512] BF16!
__global__ void __launch_bounds__(256)
k_dsa_dcp_merge_ranks(const uint8_t* __restrict__ gathered, int rows, int rank,
                      BF* __restrict__ o_merged) {
  glm53_pdl::wait();
  const int hl = blockIdx.x;  // 0..23
  const int r = blockIdx.y;
  if (r >= rows || hl >= kLocalHeads) return;
  const int h = rank * kLocalHeads + hl;
  const int tid = threadIdx.x;
  const size_t rank_stride = static_cast<size_t>(rows) * kDcpRowBytes;

  float lse[kWorld];
  float mx = -INFINITY;
#pragma unroll
  for (int p = 0; p < kWorld; ++p) {
    const uint8_t* rp = gathered + p * rank_stride + static_cast<size_t>(r) * kDcpRowBytes;
    const float* lse_p = reinterpret_cast<const float*>(rp + kHeads * kCdim * sizeof(BF));
    lse[p] = lse_p[h];
    mx = fmaxf(mx, lse[p]);
  }
  float w[kWorld];
  float denom = 0.f;
#pragma unroll
  for (int p = 0; p < kWorld; ++p) {
    w[p] = (lse[p] == -INFINITY) ? 0.f : expf(lse[p] - mx);
    denom += w[p];
  }
  const float inv = (denom > 0.f) ? (1.f / denom) : 0.f;
  BF* dst = o_merged + (static_cast<size_t>(r) * kLocalHeads + hl) * kCdim;
  for (int c = tid; c < kCdim; c += 256) {
    float acc = 0.f;
#pragma unroll
    for (int p = 0; p < kWorld; ++p) {
      if (w[p] > 0.f) {
        const BF* op = reinterpret_cast<const BF*>(
            gathered + p * rank_stride + static_cast<size_t>(r) * kDcpRowBytes) + h * kCdim;
        acc = fmaf(w[p], __bfloat162float(op[c]), acc);
      }
    }
    dst[c] = __float2bfloat16_rn(acc * inv);
  }
}

// Fused expand_value (Q8 kv_b_V) + sigmoid(gate) -> [R][kLocalWide] BF16 (+ optional FP16 dual!).
// Grid: (kLocalWide / 8, R), 256 threads (1 warp per output elem).
__global__ void __launch_bounds__(256)
k_dsa_expand_gate_q8(const BF* __restrict__ o_merged, const int8_t* __restrict__ kvb_w,
                     const __half* __restrict__ kvb_sc, const BF* __restrict__ gate,
                     int rows, BF* __restrict__ out, __half* __restrict__ out_f16) {
  glm53_pdl::wait();
  const int r = blockIdx.y;
  const int idx = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= rows || idx >= kLocalWide) return;
  const int hl = idx / kDim;
  const int d = idx % kDim;
  const int wrow = hl * 2 * kDim + kDim + d;
  const BF* oval = o_merged + (static_cast<size_t>(r) * kLocalHeads + hl) * kCdim;
  const int8_t* wr = kvb_w + static_cast<size_t>(wrow) * kCdim;
  uint4 wv = ld_stream_v4<2>(wr + lane * 16);
  uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(oval + lane * 16));
  uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(oval + lane * 16 + 8));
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
  const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
  const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
  float2 x0 = __bfloat1622float2(xb0[0]), x1 = __bfloat1622float2(xb0[1]);
  float2 x2 = __bfloat1622float2(xb0[2]), x3 = __bfloat1622float2(xb0[3]);
  float2 x4 = __bfloat1622float2(xb1[0]), x5 = __bfloat1622float2(xb1[1]);
  float2 x6 = __bfloat1622float2(xb1[2]), x7 = __bfloat1622float2(xb1[3]);
  float dot = 0.f;
  dot = fmaf(w0.x, x0.x, dot); dot = fmaf(w0.y, x0.y, dot);
  dot = fmaf(w1.x, x1.x, dot); dot = fmaf(w1.y, x1.y, dot);
  dot = fmaf(w2.x, x2.x, dot); dot = fmaf(w2.y, x2.y, dot);
  dot = fmaf(w3.x, x3.x, dot); dot = fmaf(w3.y, x3.y, dot);
  dot = fmaf(w4.x, x4.x, dot); dot = fmaf(w4.y, x4.y, dot);
  dot = fmaf(w5.x, x5.x, dot); dot = fmaf(w5.y, x5.y, dot);
  dot = fmaf(w6.x, x6.x, dot); dot = fmaf(w6.y, x6.y, dot);
  dot = fmaf(w7.x, x7.x, dot); dot = fmaf(w7.y, x7.y, dot);
  dot = warp_sum(dot);
  if (lane == 0) {
    float g = __bfloat162float(gate[static_cast<size_t>(r) * kLocalWide + idx]);
    float v = dot * __half2float(kvb_sc[wrow]) / (1.f + expf(-g));
    out[static_cast<size_t>(r) * kLocalWide + idx] = __float2bfloat16_rn(v);
    if (out_f16) out_f16[static_cast<size_t>(r) * kLocalWide + idx] = __float2half_rn(v);
  }
}

// ---------------------------------------------------------------------------
// 7. Per-Layer DCP=4 FP8 KV Storage & Shared Scratch
// ---------------------------------------------------------------------------
struct DsaCacheV2 {
  __nv_fp8_storage_t* kv_fp8 = nullptr;   // [local_cap][512]
  __half* kv_sc = nullptr;                // [local_cap][4]
  BF* k_pe = nullptr;                     // [local_cap][64]
  __nv_fp8_storage_t* idx_fp8 = nullptr;  // [local_cap][128]
  __half* idx_sc = nullptr;               // [local_cap]
  int local_cap = 0;

  void alloc(int max_global_ctx) {
    local_cap = (max_global_ctx + kWorld - 1) / kWorld + kDcpBlock;
    ck(cudaMalloc(&kv_fp8, static_cast<size_t>(local_cap) * kCdim), "dsa kv_fp8");
    ck(cudaMalloc(&kv_sc, static_cast<size_t>(local_cap) * 4 * sizeof(__half)), "dsa kv_sc");
    ck(cudaMalloc(&k_pe, static_cast<size_t>(local_cap) * kRope * sizeof(BF)), "dsa k_pe");
    ck(cudaMalloc(&idx_fp8, static_cast<size_t>(local_cap) * kIdxDim), "dsa idx_fp8");
    ck(cudaMalloc(&idx_sc, static_cast<size_t>(local_cap) * sizeof(__half)), "dsa idx_sc");
  }
  void free_all() {
    cudaFree(kv_fp8); cudaFree(kv_sc); cudaFree(k_pe);
    cudaFree(idx_fp8); cudaFree(idx_sc);
    kv_fp8 = nullptr; kv_sc = nullptr; k_pe = nullptr; idx_fp8 = nullptr; idx_sc = nullptr;
  }
};

struct DsaScratchV2 {
  int max_rows = 16;
  int score_stride = 0;
  __half* scores = nullptr;             // [max_rows][score_stride]
  __nv_fp8_storage_t* iq_fp8 = nullptr; // [max_rows][32][128]
  float* iw_sc = nullptr;               // [max_rows][32]
  unsigned* coarse_hist = nullptr;      // [max_rows][256]
  int* cut_bin = nullptr;               // [max_rows]
  int* gt_cnt = nullptr;                // [max_rows]
  int* eq_cnt = nullptr;                // [max_rows]
  int* eq_ids = nullptr;                // [max_rows][kMaxEqCand]
  __half* eq_scores = nullptr;          // [max_rows][kMaxEqCand]
  __half* send_scores = nullptr;        // [max_rows][2048]
  __half* recv_scores = nullptr;        // [4][max_rows][2048]
  int* cand_ids = nullptr;              // [max_rows][2048]
  __half* cand_scores = nullptr;        // [max_rows][2048]
  int* cand_count = nullptr;            // [max_rows]
  int* final_ids = nullptr;             // [max_rows][2048]
  int* final_count = nullptr;           // [max_rows]
  BF* q_abs_local = nullptr;            // [max_rows][24][576]
  BF* q_abs_all = nullptr;              // [4][max_rows][24][576]
  float* part_m = nullptr;              // [max_rows][kMlaSplit][96]
  float* part_l = nullptr;              // [max_rows][kMlaSplit][96]
  float* part_o = nullptr;              // [max_rows][kMlaSplit][96][512]
  uint8_t* dcp_send = nullptr;          // [max_rows * kDcpRowBytes]
  uint8_t* dcp_recv = nullptr;          // [4 * max_rows * kDcpRowBytes]
  BF* o_merged = nullptr;               // [max_rows][24][512]

  void alloc(int max_global_ctx, int max_r = 16) {
    max_rows = max_r;
    score_stride = (((max_global_ctx + kWorld - 1) / kWorld + kDcpBlock) + 63) & ~63;
    ck(cudaMalloc(&scores, static_cast<size_t>(max_r) * score_stride * sizeof(__half)), "dsa scores");
    ck(cudaMalloc(&iq_fp8, static_cast<size_t>(max_r) * kIdxHeads * kIdxDim), "dsa iq_fp8");
    ck(cudaMalloc(&iw_sc, static_cast<size_t>(max_r) * kIdxHeads * sizeof(float)), "dsa iw_sc");
    ck(cudaMalloc(&coarse_hist, static_cast<size_t>(max_r) * 256 * sizeof(unsigned)), "dsa chist");
    ck(cudaMalloc(&cut_bin, max_r * sizeof(int)), "dsa cbin");
    ck(cudaMalloc(&gt_cnt, max_r * sizeof(int)), "dsa gtc");
    ck(cudaMalloc(&eq_cnt, max_r * sizeof(int)), "dsa eqc");
    ck(cudaMalloc(&eq_ids, static_cast<size_t>(max_r) * kMaxEqCand * sizeof(int)), "dsa eqi");
    ck(cudaMalloc(&eq_scores, static_cast<size_t>(max_r) * kMaxEqCand * sizeof(__half)), "dsa eqs");
    ck(cudaMalloc(&send_scores, static_cast<size_t>(max_r) * kWindow * sizeof(__half)), "dsa s_sc");
    ck(cudaMalloc(&recv_scores, static_cast<size_t>(kWorld) * max_r * kWindow * sizeof(__half)), "dsa r_sc");
    ck(cudaMalloc(&cand_ids, static_cast<size_t>(max_r) * kWindow * sizeof(int)), "dsa cid");
    ck(cudaMalloc(&cand_scores, static_cast<size_t>(max_r) * kWindow * sizeof(__half)), "dsa csc");
    ck(cudaMalloc(&cand_count, max_r * sizeof(int)), "dsa ccnt");
    ck(cudaMalloc(&final_ids, static_cast<size_t>(max_r) * kWindow * sizeof(int)), "dsa fid");
    ck(cudaMalloc(&final_count, max_r * sizeof(int)), "dsa fcnt");
    ck(cudaMalloc(&q_abs_local, static_cast<size_t>(max_r) * kLocalHeads * kKvWidth * sizeof(BF)), "dsa ql");
    ck(cudaMalloc(&q_abs_all, static_cast<size_t>(kWorld) * max_r * kLocalHeads * kKvWidth * sizeof(BF)), "dsa qa");
    ck(cudaMalloc(&part_m, static_cast<size_t>(max_r) * kMlaMaxSplit * kHeads * sizeof(float)), "dsa pm");
    ck(cudaMalloc(&part_l, static_cast<size_t>(max_r) * kMlaMaxSplit * kHeads * sizeof(float)), "dsa pl");
    ck(cudaMalloc(&part_o, static_cast<size_t>(max_r) * kMlaMaxSplit * kHeads * kCdim * sizeof(float)), "dsa po");
    ck(cudaMalloc(&dcp_send, static_cast<size_t>(kWorld) * max_r * kDcpSliceRowBytes), "dsa ds");
    ck(cudaMalloc(&dcp_recv, static_cast<size_t>(kWorld) * max_r * kDcpSliceRowBytes), "dsa dr");
    ck(cudaMalloc(&o_merged, static_cast<size_t>(max_r) * kLocalHeads * kCdim * sizeof(BF)), "dsa om");
  }
  void free_all() {
    cudaFree(scores); cudaFree(iq_fp8); cudaFree(iw_sc); cudaFree(coarse_hist);
    cudaFree(cut_bin); cudaFree(gt_cnt); cudaFree(eq_cnt); cudaFree(eq_ids); cudaFree(eq_scores);
    cudaFree(send_scores); cudaFree(recv_scores);
    cudaFree(cand_ids); cudaFree(cand_scores); cudaFree(cand_count);
    cudaFree(final_ids); cudaFree(final_count);
    cudaFree(q_abs_local); cudaFree(q_abs_all);
    cudaFree(part_m); cudaFree(part_l); cudaFree(part_o);
    cudaFree(dcp_send); cudaFree(dcp_recv); cudaFree(o_merged);
  }
};

}  // namespace mirage::k31::v2
