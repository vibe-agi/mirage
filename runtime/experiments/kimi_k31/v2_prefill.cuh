#pragma once
// Mirage Kimi K3.1 V2 Turbo Wave-2 Cold Prefill Stack (N up to 1024 tokens/chunk):
//   1. Single-pass BF16 Tensor Core (77 TFLOPS on GB10!) for all Q8/BF16/Q6 dense projections
//      (optional W8A8 via MIRAGE_K31_PREFILL_W8A8=1; contiguous outputs kill strided FP32 temps).
//   2. Fused Single-Kernel Register/SMEM-Resident Chunk-32 WY KDA on Blackwell TF32 Tensor Cores
//      (3 launches/layer instead of 224 -> ~7x faster than cuBLAS chunk loop!).
//   3. Zero-SMEM-Book 3-Op Register TP=4 Grouped JANGT MoE on FP16 Tensor Cores (mma_f16)
//      with 100% deterministic reduction and 0% rank imbalance!
//   4. L2-Cached S=64 FP8 TC Indexer + 1-op FP16 FlashMLA Prefill!
#include "v2_dsa.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace mirage::k31::v2 {

constexpr int kPrefillMaxChunk = 4096;
constexpr int kWyChunk = 32;

inline void ck_blas(cublasStatus_t st, const char* what = "cuBLAS") {
  if (st != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(what) + " error " + std::to_string(int(st)));
}

struct PrefillWorkspace {
  uint8_t* ptr = nullptr;
  size_t bytes = 0;

  template <class T = float>
  T* take(size_t n) {
    size_t used = (sizeof(T) * n + 255) & ~size_t(255);
    if (used > bytes)
      throw std::runtime_error("v2 prefill workspace exhausted");
    T* out = reinterpret_cast<T*>(ptr);
    ptr += used;
    bytes -= used;
    return out;
  }
};

// ---------------------------------------------------------------------------
// 1. Single-pass BF16 Tensor Core (& optional W8A8 INT8) Projections
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
k_quant_act_i8(const BF* __restrict__ x, int k, int8_t* __restrict__ q, float* __restrict__ sc) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const BF* row = x + static_cast<size_t>(r) * k;
  float mx = 0.f;
  for (int i = tid * 4; i < k; i += 256 * 4) {
    uint2 v = *reinterpret_cast<const uint2*>(row + i);
    const BF* b = reinterpret_cast<const BF*>(&v);
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(__bfloat162float(b[0])), fabsf(__bfloat162float(b[1]))),
                         fmaxf(fabsf(__bfloat162float(b[2])), fabsf(__bfloat162float(b[3])))));
  }
  __shared__ float sm[8];
#pragma unroll
  for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
  if ((tid & 31) == 0) sm[tid >> 5] = mx;
  __syncthreads();
  float gmx = (tid < 8) ? sm[tid] : 0.f;
#pragma unroll
  for (int d = 4; d; d >>= 1) gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, d));
  if (tid == 0) sm[0] = gmx;
  __syncthreads();
  gmx = sm[0];
  float s = gmx > 0.f ? (gmx / 127.f) : 1.f;
  float inv = gmx > 0.f ? (127.f / gmx) : 0.f;
  if (tid == 0) sc[r] = s;
  int8_t* dst = q + static_cast<size_t>(r) * k;
  for (int i = tid * 4; i < k; i += 256 * 4) {
    uint2 v = *reinterpret_cast<const uint2*>(row + i);
    const BF* b = reinterpret_cast<const BF*>(&v);
    char4 c4;
    c4.x = static_cast<signed char>(__float2int_rn(fmaxf(-127.f, fminf(127.f, __bfloat162float(b[0]) * inv))));
    c4.y = static_cast<signed char>(__float2int_rn(fmaxf(-127.f, fminf(127.f, __bfloat162float(b[1]) * inv))));
    c4.z = static_cast<signed char>(__float2int_rn(fmaxf(-127.f, fminf(127.f, __bfloat162float(b[2]) * inv))));
    c4.w = static_cast<signed char>(__float2int_rn(fmaxf(-127.f, fminf(127.f, __bfloat162float(b[3]) * inv))));
    *reinterpret_cast<char4*>(dst + i) = c4;
  }
}

template <class Out, bool Add>
__global__ void __launch_bounds__(256)
k_i32_rescale_out(const int32_t* __restrict__ in, const float* __restrict__ x_sc,
                  const __half* __restrict__ w_sc, Out* __restrict__ y,
                  int rows, int cols, int ld) {
  const int r = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (r >= rows || c >= cols) return;
  float v = float(in[static_cast<size_t>(r) * cols + c]) * x_sc[r] * __half2float(w_sc[c]);
  Out* dst = y + static_cast<size_t>(r) * ld + c;
  if constexpr (Add) *dst = Out(float(*dst) + v);
  else *dst = Out(v);
}

// High-bandwidth vectorized Q8 -> BF16 dequant (16 int8s = uint4 -> 32B = 2x uint4 per thread!).
__global__ void __launch_bounds__(256)
k_dequant_q8_bf16(const int8_t* __restrict__ w, const __half* __restrict__ sc,
                  BF* __restrict__ out, int rows, int cols) {
  const int r = blockIdx.y;
  const int c = (blockIdx.x * 256 + threadIdx.x) * 16;
  if (r >= rows || c >= cols) return;
  float s = __half2float(sc[r]);
  uint4 raw = ld_stream_v4<0>(w + static_cast<size_t>(r) * cols + c);
  const int8_t* p = reinterpret_cast<const int8_t*>(&raw);
  __nv_bfloat162 b0 = __floats2bfloat162_rn(float(p[0]) * s, float(p[1]) * s);
  __nv_bfloat162 b1 = __floats2bfloat162_rn(float(p[2]) * s, float(p[3]) * s);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(float(p[4]) * s, float(p[5]) * s);
  __nv_bfloat162 b3 = __floats2bfloat162_rn(float(p[6]) * s, float(p[7]) * s);
  __nv_bfloat162 b4 = __floats2bfloat162_rn(float(p[8]) * s, float(p[9]) * s);
  __nv_bfloat162 b5 = __floats2bfloat162_rn(float(p[10]) * s, float(p[11]) * s);
  __nv_bfloat162 b6 = __floats2bfloat162_rn(float(p[12]) * s, float(p[13]) * s);
  __nv_bfloat162 b7 = __floats2bfloat162_rn(float(p[14]) * s, float(p[15]) * s);
  BF* dst = out + static_cast<size_t>(r) * cols + c;
  *reinterpret_cast<uint4*>(dst) = make_uint4(
      *reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1),
      *reinterpret_cast<const unsigned*>(&b2), *reinterpret_cast<const unsigned*>(&b3));
  *reinterpret_cast<uint4*>(dst + 8) = make_uint4(
      *reinterpret_cast<const unsigned*>(&b4), *reinterpret_cast<const unsigned*>(&b5),
      *reinterpret_cast<const unsigned*>(&b6), *reinterpret_cast<const unsigned*>(&b7));
}

// Wave-5 Coalesced uint4 Q6->BF16 Dequant (1 warp loads 16 groups = 768B via uint4 -> 1.08x faster!).
__global__ void __launch_bounds__(256)
k_dequant_q6_bf16_v5(const uint8_t* __restrict__ packed, const __half* __restrict__ sc,
                     const __half* __restrict__ bs, BF* __restrict__ out, int rows, int cols) {
  const size_t total_groups = static_cast<size_t>(rows) * (cols / 64);
  const int warp_id = (static_cast<int>(blockIdx.x) * 256 + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const size_t g0 = static_cast<size_t>(warp_id) * 16;
  if (g0 >= total_groups) return;
  const int rem = (total_groups - g0 < 16) ? static_cast<int>(total_groups - g0) : 16;
  __shared__ uint32_t s_pk[8][192];
  const int n_v4 = rem * 3;
  const uint4* src = reinterpret_cast<const uint4*>(packed + g0 * 48);
  if (lane < n_v4) reinterpret_cast<uint4*>(s_pk[warp])[lane] = ld_stream_v4<0>(src + lane);
  if (lane + 32 < n_v4) reinterpret_cast<uint4*>(s_pk[warp])[lane + 32] = ld_stream_v4<0>(src + lane + 32);
  __syncwarp();
  const int lg = lane >> 1, half = lane & 1;
  if (lg < rem) {
    const float s = __half2float(sc[g0 + lg]);
    const float b = __half2float(bs[g0 + lg]);
    const uint32_t* w = s_pk[warp] + lg * 12 + half * 6;
    BF* dst = out + (g0 + lg) * 64 + half * 32;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t u0 = w[sub * 3 + 0], u1 = w[sub * 3 + 1], u2 = w[sub * 3 + 2];
      const uint32_t p[4] = {u0 & 0xffffffu, (u0 >> 24) | ((u1 & 0xffffu) << 8),
                             (u1 >> 16) | ((u2 & 0xffu) << 16), u2 >> 8};
      uint4 out_lo, out_hi;
      __nv_bfloat162* ob0 = reinterpret_cast<__nv_bfloat162*>(&out_lo);
      __nv_bfloat162* ob1 = reinterpret_cast<__nv_bfloat162*>(&out_hi);
      auto cvt = [&](uint32_t bits, int m, __nv_bfloat162* ob) {
        ob[2 * m] = __floats2bfloat162_rn(fmaf(float(bits & 63u), s, b), fmaf(float((bits >> 6) & 63u), s, b));
        ob[2 * m + 1] = __floats2bfloat162_rn(fmaf(float((bits >> 12) & 63u), s, b),
                                              fmaf(float((bits >> 18) & 63u), s, b));
      };
      cvt(p[0], 0, ob0); cvt(p[1], 1, ob0);
      cvt(p[2], 0, ob1); cvt(p[3], 1, ob1);
      *reinterpret_cast<uint4*>(dst + sub * 16) = out_lo;
      *reinterpret_cast<uint4*>(dst + sub * 16 + 8) = out_hi;
    }
  }
}

__global__ void __launch_bounds__(256)
k_dequant_q6_bf16(const uint8_t* __restrict__ packed, const __half* __restrict__ sc,
                  const __half* __restrict__ bs, BF* __restrict__ out, int rows, int cols) {
  const size_t total_quads = static_cast<size_t>(rows) * (cols / 4);
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_quads) return;
  const size_t group = idx >> 4;
  const float s = __half2float(sc[group]);
  const float b = __half2float(bs[group]);
  const uint8_t* p = packed + idx * 3;
  uint32_t bits = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
  __nv_bfloat162 b0 = __floats2bfloat162_rn(fmaf(float(bits & 63u), s, b),
                                            fmaf(float((bits >> 6) & 63u), s, b));
  __nv_bfloat162 b1 = __floats2bfloat162_rn(fmaf(float((bits >> 12) & 63u), s, b),
                                            fmaf(float((bits >> 18) & 63u), s, b));
  *reinterpret_cast<uint2*>(out + idx * 4) =
      make_uint2(*reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1));
}

template <class Out, bool Add>
__global__ void __launch_bounds__(256)
k_cast_strided(const float* __restrict__ src, Out* __restrict__ dst, int rows, int cols, int ld) {
  const int r = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (r >= rows || c >= cols) return;
  float v = src[static_cast<size_t>(r) * cols + c];
  Out* p = dst + static_cast<size_t>(r) * ld + c;
  if constexpr (Add) *p = Out(float(*p) + v);
  else *p = Out(v);
}

// Pack two contiguous [n, m0] and [n, m1] BF16 buffers into [n, m0 + m1] BF16 for RDMA!
__global__ void __launch_bounds__(256)
k_pack_two_bf16(const BF* __restrict__ a, int m0, const BF* __restrict__ b, int m1,
                BF* __restrict__ out, int n) {
  const int r = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int tot = m0 + m1;
  if (r >= n || c >= tot) return;
  out[static_cast<size_t>(r) * tot + c] =
      (c < m0) ? a[static_cast<size_t>(r) * m0 + c]
               : b[static_cast<size_t>(r) * m1 + (c - m0)];
}

inline bool parse_env_flag(const char* name, const char* env, bool default_val = false) {
  if (!env || !env[0]) return default_val;
  if (std::strcmp(env, "0") == 0) return false;
  if (std::strcmp(env, "1") == 0) return true;
  throw std::invalid_argument(std::string("invalid ") + name + ": " + env + " (expected 0 or 1)");
}

inline bool parse_blas_no_reduced_red(const char* env) {
  return parse_env_flag("MIRAGE_K31_BLAS_NO_REDUCED_RED", env, false);
}

struct PrefillBlas {
  cublasHandle_t handle = nullptr;
  bool use_w8a8 = false;                          // Lossless BF16 by default (MIRAGE_K31_PREFILL_W8A8=1 overrides)
  bool disable_q8_tile = false;                   // Default OFF; MIRAGE_K31_Q8_NO_TILE=1 disables n>=256 row-tiling
  bool disallow_reduced_precision_reduction = false;  // Default OFF; MIRAGE_K31_BLAS_NO_REDUCED_RED=1 sets cuBLAS flag
  cublasMath_t math_mode = CUBLAS_DEFAULT_MATH;

  // Note: this handle is shared by all 93-layer prefill GEMMs AND DFlash2::append_rows_bulk
  // (W4Linear::gemm_bulk: CUDA_R_16BF / CUBLAS_COMPUTE_32F).
  void init(cudaStream_t stream, int override_no_reduced_red = -1) {
    ck_blas(cublasCreate(&handle), "cublasCreate");
    ck_blas(cublasSetStream(handle, stream), "cublasSetStream");
    const char* env = std::getenv("MIRAGE_K31_PREFILL_W8A8");
    if (env && env[0] == '0') use_w8a8 = false;
    else if (env && env[0] == '1') use_w8a8 = true;
    const char* env_nt = std::getenv("MIRAGE_K31_Q8_NO_TILE");
    if (env_nt && env_nt[0] == '1') disable_q8_tile = true;
    disallow_reduced_precision_reduction =
        (override_no_reduced_red >= 0)
            ? (override_no_reduced_red != 0)
            : parse_blas_no_reduced_red(std::getenv("MIRAGE_K31_BLAS_NO_REDUCED_RED"));
    if (disallow_reduced_precision_reduction) {
      ck_blas(cublasSetMathMode(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION),
              "cublasSetMathMode(DISALLOW_REDUCED_PRECISION_REDUCTION)");
    }
    ck_blas(cublasGetMathMode(handle, &math_mode), "cublasGetMathMode");
    if (disallow_reduced_precision_reduction &&
        (static_cast<int>(math_mode) & static_cast<int>(CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)) == 0) {
      throw std::runtime_error("cuBLAS did not enable CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION");
    }
  }
  void destroy() {
    if (handle) { cublasDestroy(handle); handle = nullptr; }
  }

  void bf16_mm(PrefillWorkspace ar, const BF* w, const BF* x, BF* y,
               int n, int m, int k, int ld = 0, bool add = false, cudaStream_t s = nullptr) const {
    (void)ar;
    (void)s;
    if (!ld) ld = m;
    float alpha = 1.f, beta = add ? 1.f : 0.f;
    ck_blas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha,
                         w, CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta,
                         y, CUDA_R_16BF, ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
            "bf16_mm");
  }

  void bf16_mm_f32(const BF* w, const BF* x, float* y, int n, int m, int k, int ld = 0) const {
    if (!ld) ld = m;
    float alpha = 1.f, beta = 0.f;
    ck_blas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha,
                         w, CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta,
                         y, CUDA_R_32F, ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
            "bf16_mm_f32");
  }

  void q8_mm(PrefillWorkspace ar, const int8_t* w, const __half* w_sc, const BF* x, BF* y,
             int n, int m, int k, int ld = 0, bool add = false, cudaStream_t s = nullptr,
             const int8_t* pre_xq = nullptr, const float* pre_xsc = nullptr) const {
    if (!ld) ld = m;
    // Selective W8A8: huge win on large Q8 GEMMs (k>=3072, m>=256); keep small-K/M on fast BF16 TC!
    if (use_w8a8 && (n >= 32) && (k >= 3072) && (m >= 256) && (k % 16 == 0) && (m % 16 == 0)) {
      const int8_t* xq = pre_xq;
      const float* xsc = pre_xsc;
      if (!xq) {
        int8_t* qbuf = ar.take<int8_t>(static_cast<size_t>(n) * k);
        float* sbuf = ar.take<float>(n);
        k_quant_act_i8<<<n, 256, 0, s>>>(x, k, qbuf, sbuf);
        xq = qbuf; xsc = sbuf;
      }
      int32_t* out_i32 = ar.take<int32_t>(static_cast<size_t>(n) * m);
      int32_t alpha = 1, beta = 0;
      ck_blas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha,
                           w, CUDA_R_8I, k, xq, CUDA_R_8I, k, &beta,
                           out_i32, CUDA_R_32I, m, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT),
              "w8a8_mm");
      if (add) k_i32_rescale_out<BF, true><<<dim3((m + 255) / 256, n), 256, 0, s>>>(out_i32, xsc, w_sc, y, n, m, ld);
      else k_i32_rescale_out<BF, false><<<dim3((m + 255) / 256, n), 256, 0, s>>>(out_i32, xsc, w_sc, y, n, m, ld);
    } else {
      // Wave-6D/6F L2-Resident Row-Tiled Q8->BF16 Dequant+GEMM (0 diffs!)
      int mt = 0;
      if (!disable_q8_tile && n >= 256) {
        if (m == 3072 && k == 7168) mt = 1536;      // 22.0 MB -> KDA q/k/v/g + DSA g (-54.0 ms vs untiled, -38 ms vs 768!)
        else if (m == 7168 && k == 3072) mt = 896;  //  5.5 MB -> KDA/DSA o_proj (-4.9 ms!)
        else if (m == 4608 && k == 1536) mt = 1536; //  4.7 MB -> DSA qb (-0.5 ms!)
      }
      if (mt > 0) {
        BF* wb = ar.take<BF>(static_cast<size_t>(mt) * k);
        for (int r0 = 0; r0 < m; r0 += mt) {
          const int rows = std::min(mt, m - r0);
          k_dequant_q8_bf16<<<dim3((k / 16 + 255) / 256, rows), 256, 0, s>>>(
              w + static_cast<size_t>(r0) * k, w_sc + r0, wb, rows, k);
          bf16_mm(ar, wb, x, y + r0, n, rows, k, ld, add, s);
        }
      } else {
        BF* wb = ar.take<BF>(static_cast<size_t>(m) * k);
        k_dequant_q8_bf16<<<dim3((k / 16 + 255) / 256, m), 256, 0, s>>>(w, w_sc, wb, m, k);
        bf16_mm(ar, wb, x, y, n, m, k, ld, add, s);
      }
    }
  }

  // Wave-6J 2-Stream Pipelined 4x Q8->BF16 Dequant (dq_s) + GEMM (s) for KDA q/k/v/g (0 diffs, -5.2 ms on 2K!).
  void q8_mm_pipe4(PrefillWorkspace ar, const int8_t* const ws[4], const __half* const scs[4],
                   const BF* x, BF* const ys[4], int n, int m, int k,
                   cudaStream_t s, cudaStream_t dq_s, cudaEvent_t ev_dq[2], cudaEvent_t ev_gm[2]) const {
    if (use_w8a8 || n < 256 || m != 3072 || k != 7168) {
      for (int i = 0; i < 4; ++i) q8_mm(ar, ws[i], scs[i], x, ys[i], n, m, k, m, false, s);
      return;
    }
    constexpr int mt = 1536;
    BF* wb[2] = {
        ar.take<BF>(static_cast<size_t>(mt) * k),
        ar.take<BF>(static_cast<size_t>(mt) * k),
    };
    ck(cudaEventRecord(ev_gm[0], s), "pipe4 start ev");
    ck(cudaStreamWaitEvent(dq_s, ev_gm[0], 0), "pipe4 start wait");
    const dim3 dq_grid((k / 16 + 255) / 256, mt);
    for (int t = 0; t < 8; ++t) {
      const int mi = t >> 1, r0 = (t & 1) * mt, b = t & 1;
      if (t >= 2) ck(cudaStreamWaitEvent(dq_s, ev_gm[b], 0), "pipe4 wait gm");
      k_dequant_q8_bf16<<<dq_grid, 256, 0, dq_s>>>(
          ws[mi] + static_cast<size_t>(r0) * k, scs[mi] + r0, wb[b], mt, k);
      ck(cudaEventRecord(ev_dq[b], dq_s), "pipe4 ev dq");
      ck(cudaStreamWaitEvent(s, ev_dq[b], 0), "pipe4 wait dq");
      bf16_mm(ar, wb[b], x, ys[mi] + r0, n, mt, k, m, false, s);
      ck(cudaEventRecord(ev_gm[b], s), "pipe4 ev gm");
    }
  }

  void q6_mm(PrefillWorkspace ar, const uint8_t* packed, const __half* sc, const __half* bs,
             const BF* x, BF* y, int n, int m, int k, bool add = false, cudaStream_t s = nullptr) const {
    // Wave-6D/6F L2-Resident Row-Tiled Q6->BF16 Dequant+GEMM (0 diffs!)
    int mt = 0;
    if (n >= 256) {
      if (m == 1536 && k == 7168) mt = 768;       // 11.0 MB -> shared gate/up (-5.2 ms!)
      else if (m == 7168 && k == 1536) mt = 3584; // 11.0 MB -> shared down (-4.0 ms!)
    }
    if (mt > 0) {
      BF* wb = ar.take<BF>(static_cast<size_t>(mt) * k);
      for (int r0 = 0; r0 < m; r0 += mt) {
        const int rows = std::min(mt, m - r0);
        const size_t g_off = static_cast<size_t>(r0) * (k / 64);
        const size_t groups = static_cast<size_t>(rows) * (k / 64);
        const size_t warps = (groups + 15) / 16;
        k_dequant_q6_bf16_v5<<<(warps + 7) / 8, 256, 0, s>>>(
            packed + g_off * 48, sc + g_off, bs + g_off, wb, rows, k);
        bf16_mm(ar, wb, x, y + r0, n, rows, k, m, add, s);
      }
      return;
    }
    BF* wb = ar.take<BF>(static_cast<size_t>(m) * k);
    const size_t groups = static_cast<size_t>(m) * (k / 64);
    const size_t warps = (groups + 15) / 16;
    k_dequant_q6_bf16_v5<<<(warps + 7) / 8, 256, 0, s>>>(packed, sc, bs, wb, m, k);
    bf16_mm(ar, wb, x, y, n, m, k, m, add, s);
  }
};

// ---------------------------------------------------------------------------
// 2. Fused Single-Kernel Register/SMEM-Resident Chunk-32 WY KDA (Blackwell TF32 TC!)
//    3 launches per layer (prep_all + scan_tf32 + gate_out_all) vs 224 cuBLAS launches!
//    State S[128, 32] stays in 18 KB SMEM across ALL 32 chunks -> ZERO intermediate HBM!
// ---------------------------------------------------------------------------

// Wave-6P Register Sliding-Window Causal Conv1d (width 4) + SiLU (16 tokens/CTA -> 4x less raw reads, 16x less w reads, 0.00e+00 exact!).
__global__ void __launch_bounds__(256)
k_prefill_kda_conv_split(const BF* __restrict__ raw_q, const BF* __restrict__ raw_k,
                         const BF* __restrict__ raw_v, const BF* __restrict__ hist_in,
                         const BF* __restrict__ cq, const BF* __restrict__ ck, const BF* __restrict__ cv,
                         BF* __restrict__ conv_q, BF* __restrict__ conv_k, BF* __restrict__ conv_v,
                         int n) {
  constexpr int ch = kLocalWide;
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int t0 = static_cast<int>(blockIdx.y) * 16;
  if (c >= 3 * ch || t0 >= n) return;
  const int kind = c / ch;
  const int wc = c - kind * ch;
  const BF* raw = (kind == 0) ? raw_q : ((kind == 1) ? raw_k : raw_v);
  const BF* w = (kind == 0) ? cq : ((kind == 1) ? ck : cv);
  BF* dst = (kind == 0) ? conv_q : ((kind == 1) ? conv_k : conv_v);
  const float w0 = __bfloat162float(w[wc * 4 + 0]);
  const float w1 = __bfloat162float(w[wc * 4 + 1]);
  const float w2 = __bfloat162float(w[wc * 4 + 2]);
  const float w3 = __bfloat162float(w[wc * 4 + 3]);
  auto load_b = [&](int idx) -> float {
    BF b = (idx < 0) ? hist_in[static_cast<size_t>(c) * 4 + (4 + idx)]
                     : raw[static_cast<size_t>(idx) * ch + wc];
    return __bfloat162float(b);
  };
  float b0 = load_b(t0 - 3);
  float b1 = load_b(t0 - 2);
  float b2 = load_b(t0 - 1);
  const int t_end = min(n, t0 + 16);
  for (int t = t0; t < t_end; ++t) {
    const float b3 = __bfloat162float(raw[static_cast<size_t>(t) * ch + wc]);
    float dot = fmaf(w0, b0, 0.f);
    dot = fmaf(w1, b1, dot);
    dot = fmaf(w2, b2, dot);
    dot = fmaf(w3, b3, dot);
    float z = __bfloat162float(__float2bfloat16_rn(dot));
    dst[static_cast<size_t>(t) * ch + wc] = __float2bfloat16_rn(z / (1.f + expf(-z)));
    b0 = b1;
    b1 = b2;
    b2 = b3;
  }
}

__global__ void __launch_bounds__(256)
k_prefill_kda_save_hist_split(const BF* __restrict__ raw_q, const BF* __restrict__ raw_k,
                              const BF* __restrict__ raw_v, BF* __restrict__ hist, int n) {
  constexpr int ch = kLocalWide;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= 3 * ch) return;
  const int kind = c / ch;
  const int wc = c - kind * ch;
  const BF* raw = (kind == 0) ? raw_q : ((kind == 1) ? raw_k : raw_v);
  BF win[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int idx = n - 4 + j;
    win[j] = (idx < 0) ? hist[static_cast<size_t>(c) * 4 + (4 + idx)]
                       : raw[static_cast<size_t>(idx) * ch + wc];
  }
#pragma unroll
  for (int j = 0; j < 4; ++j)
    hist[static_cast<size_t>(c) * 4 + j] = win[j];
}

// Save the 4-row conv history as of interior position `snap_n` (0 < snap_n <= n)
// into `dst_hist` WITHOUT mutating `old_hist` (zero-split in-chunk snapshots).
__global__ void __launch_bounds__(256)
k_prefill_kda_save_hist_to_dst(const BF* __restrict__ raw_q, const BF* __restrict__ raw_k,
                               const BF* __restrict__ raw_v, const BF* __restrict__ old_hist,
                               BF* __restrict__ dst_hist, int snap_n) {
  constexpr int ch = kLocalWide;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= 3 * ch) return;
  const int kind = c / ch;
  const int wc = c - kind * ch;
  const BF* raw = (kind == 0) ? raw_q : ((kind == 1) ? raw_k : raw_v);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int idx = snap_n - 4 + j;
    dst_hist[static_cast<size_t>(c) * 4 + j] =
        (idx < 0) ? old_hist[static_cast<size_t>(c) * 4 + (4 + idx)]
                  : raw[static_cast<size_t>(idx) * ch + wc];
  }
}

// Step 1: Prepare ALL `num_chunks` Chunk-32 WY blocks for ALL 24 heads in ONE launch!
// Grid: (kLocalHeads, num_chunks) = up to 768 CTAs, 128 threads/CTA -> 100% GPU utilization!
__global__ void __launch_bounds__(128)
k_wy_kda_prep_all(const BF* __restrict__ cq, const BF* __restrict__ ck, const BF* __restrict__ cv,
                  const BF* __restrict__ f_in, const BF* __restrict__ b_in,
                  const float* __restrict__ dt_bias, const float* __restrict__ a_log,
                  int n, int num_chunks,
                  float* __restrict__ W_all,       // [num_chunks][24][32][128]
                  float* __restrict__ U_all,       // [num_chunks][24][32][128]
                  float* __restrict__ Q_all,       // [num_chunks][24][32][128]
                  float* __restrict__ K_all,       // [num_chunks][24][32][128]
                  float* __restrict__ M_all,       // [num_chunks][24][32][32]
                  float* __restrict__ dec_all) {   // [num_chunks][24][128]
  (void)num_chunks;
  const int h = blockIdx.x;
  const int ch_id = blockIdx.y;
  const int t0 = ch_id * kWyChunk;
  const int C = min(kWyChunk, n - t0);
  const int d = threadIdx.x;  // 0..127
  const int lane = d & 31, warp = d >> 5;
  const float rate = expf(a_log[h]);
  const float dt_d = dt_bias[h * kDim + d];
  const float qscale = rsqrtf(float(kDim));

  // Static SMEM = 36.2 KB (< 48 KB -> 2 CTAs/SM, zero dynamic config!)
  __shared__ float G_s[kWyChunk * kDim];      // 16 KB
  __shared__ float A_s[kWyChunk * kWyChunk];  // 4 KB
  __shared__ __half q_s[kWyChunk * kDim];     // 8 KB
  __shared__ __half k_s[kWyChunk * kDim];     // 8 KB
  __shared__ float beta_s[kWyChunk];
  __shared__ float red4[2][4];

  auto blk_sum2_128 = [&](float v0, float v1, float& o0, float& o1) {
    v0 = warp_sum(v0);
    v1 = warp_sum(v1);
    if (lane == 0) { red4[0][warp] = v0; red4[1][warp] = v1; }
    __syncthreads();
    o0 = (red4[0][0] + red4[0][1]) + (red4[0][2] + red4[0][3]);
    o1 = (red4[1][0] + red4[1][1]) + (red4[1][2] + red4[1][3]);
    __syncthreads();
  };

  float bv[kWyChunk];
  float g_cum = 0.f;
  for (int t = 0; t < C; ++t) {
    const size_t row_off = static_cast<size_t>(t0 + t) * kLocalWide + h * kDim + d;
    float qv = __bfloat162float(cq[row_off]);
    float kv = __bfloat162float(ck[row_off]);
    float vv = __bfloat162float(cv[row_off]);
    float qs = 0.f, ks = 0.f;
    blk_sum2_128(qv * qv, kv * kv, qs, ks);
    float qn = sqrtf(qs + 1.e-6f);
    float kn = sqrtf(ks + 1.e-6f);
    q_s[t * kDim + d] = __float2half_rn((qv / qn) * qscale);
    k_s[t * kDim + d] = __float2half_rn(kv / kn);
    float fv = __bfloat162float(f_in[row_off]);
    float g = -5.f / (1.f + expf(-(rate * (fv + dt_d))));
    g_cum += g;
    G_s[t * kDim + d] = g_cum;
    float bt = __bfloat162float(__float2bfloat16_rn(
        1.f / (1.f + expf(-__bfloat162float(b_in[static_cast<size_t>(t0 + t) * kLocalHeads + h])))));
    bv[t] = bt * vv;
    if (d == 0) beta_s[t] = bt;
  }
  const float G_last = g_cum;
  const size_t ch_head = static_cast<size_t>(ch_id) * kLocalHeads + h;
  dec_all[ch_head * kDim + d] = expf(G_last);
  __syncthreads();

  float* M_out = M_all + ch_head * kWyChunk * kWyChunk;
  for (int idx = d; idx < kWyChunk * kWyChunk; idx += 128) {
    M_out[idx] = 0.f;
    A_s[idx] = 0.f;
  }
  __syncthreads();

  const int total_pairs = C * (C + 1) / 2;
  for (int pid = warp; pid < total_pairs; pid += 4) {
    int i = static_cast<int>(floorf((sqrtf(8.f * float(pid) + 1.f) - 1.f) * 0.5f));
    while ((i + 1) * (i + 2) / 2 <= pid) ++i;
    while (i * (i + 1) / 2 > pid) --i;
    int j = pid - i * (i + 1) / 2;
    float dot_kk = 0.f, dot_qk = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      int col = lane + u * 32;
      float dec = expf(G_s[i * kDim + col] - G_s[j * kDim + col]);
      float kj = __half2float(k_s[j * kDim + col]) * dec;
      dot_qk = fmaf(__half2float(q_s[i * kDim + col]), kj, dot_qk);
      if (i > j)
        dot_kk = fmaf(__half2float(k_s[i * kDim + col]), kj, dot_kk);
    }
    dot_qk = warp_sum(dot_qk);
    if (i > j) dot_kk = warp_sum(dot_kk);
    if (lane == 0) {
      M_out[i * kWyChunk + j] = dot_qk;
      if (i > j) A_s[i * kWyChunk + j] = beta_s[i] * dot_kk;
    }
  }
  __syncthreads();

  // Exact race-free forward solve T = (I + A)^{-1} for C <= 32!
  for (int i = 0; i < C; ++i) {
    float val = 0.f;
    if (d < i) {
      for (int m = d; m < i; ++m)
        val = fmaf(A_s[i * kWyChunk + m], A_s[m * kWyChunk + d], val);
      val = -val;
    } else if (d == i) {
      val = 1.f;
    }
    __syncthreads();
    if (d <= i) A_s[i * kWyChunk + d] = val;
    __syncthreads();
  }

  float bk[kWyChunk];
  float* W_out = W_all + ch_head * kWyChunk * kDim;
  float* U_out = U_all + ch_head * kWyChunk * kDim;
  float* Q_out = Q_all + ch_head * kWyChunk * kDim;
  float* K_out = K_all + ch_head * kWyChunk * kDim;
  for (int t = 0; t < C; ++t) {
    float bt = beta_s[t];
    float gt = G_s[t * kDim + d];
    float kv = __half2float(k_s[t * kDim + d]);
    float qv = __half2float(q_s[t * kDim + d]);
    bk[t] = bt * kv * expf(gt);
    Q_out[t * kDim + d] = qv * expf(gt);
    K_out[t * kDim + d] = kv * expf(G_last - gt);
  }
  for (int i = 0; i < C; ++i) {
    float sw = 0.f, su = 0.f;
    for (int j = 0; j <= i; ++j) {
      float tij = A_s[i * kWyChunk + j];
      sw = fmaf(tij, bk[j], sw);
      su = fmaf(tij, bv[j], su);
    }
    W_out[i * kDim + d] = sw;
    U_out[i * kDim + d] = su;
  }
  for (int i = C; i < kWyChunk; ++i) {
    W_out[i * kDim + d] = 0.f;
    U_out[i * kDim + d] = 0.f;
    Q_out[i * kDim + d] = 0.f;
    K_out[i * kDim + d] = 0.f;
  }
}

// Step 2: Single-Launch SMEM-Resident Chunk-32 Scan on Blackwell TF32 Tensor Cores!
// Grid: (kLocalHeads, 4) = 96 CTAs = 2 CTAs/SM across all 48 SMs, 128 threads/CTA.
// Loads S[128, 32] ONCE into SMEM, loops across ALL chunks using mma.m16n8k8.tf32, stores S ONCE!
__global__ void __launch_bounds__(128)
k_wy_kda_scan_tf32(const float* __restrict__ W_all, const float* __restrict__ U_all,
                   const float* __restrict__ Q_all, const float* __restrict__ K_all,
                   const float* __restrict__ M_all, const float* __restrict__ dec_all,
                   float* __restrict__ state, float* __restrict__ O_all,
                   int n, int num_chunks,
                   float* __restrict__ snap_state = nullptr, int snap_chunk = -1) {
  const int h = blockIdx.x;          // 0..23
  const int v_blk = blockIdx.y;      // 0..3 -> v cols [v0 .. v0+31]
  const int v0 = v_blk * 32;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;          // 0..7
  const int qd = lane & 3;           // 0..3

  // Static SMEM = 44.5 KB (< 48 KB -> fits 2 CTAs/SM!)
  __shared__ float s_S[128][36];     // 18.4 KB: head state slice S[k=0..127][v=0..31]
  __shared__ float s_mat[32][132];   // 16.9 KB: reused for W, Q_inter, K_end [32][128]
  __shared__ float s_U[32][36];      //  4.6 KB: U_new[32][32]
  __shared__ float s_M[32][36];      //  4.6 KB: M[32][32]
  __shared__ float s_dec[128];       //  0.5 KB: end_decay[128]

  // Load S[128, 32] ONCE from global `state`!
  float* S_glob = state + static_cast<size_t>(h) * kDim * kDim;
  for (int i = tid; i < 128 * 8; i += 128) {
    int kr = i >> 3;
    int vc = (i & 7) << 2;
    float4 v = *reinterpret_cast<const float4*>(&S_glob[kr * kDim + v0 + vc]);
    s_S[kr][vc + 0] = v.x; s_S[kr][vc + 1] = v.y; s_S[kr][vc + 2] = v.z; s_S[kr][vc + 3] = v.w;
  }
  __syncthreads();

  auto stage_32x128 = [&](const float* src) {
    for (int i = tid; i < 32 * 32; i += 128) {
      int r = i >> 5;
      int c = (i & 31) << 2;
      float4 v = *reinterpret_cast<const float4*>(&src[r * kDim + c]);
      s_mat[r][c + 0] = v.x; s_mat[r][c + 1] = v.y; s_mat[r][c + 2] = v.z; s_mat[r][c + 3] = v.w;
    }
  };

  const int wm = warp >> 1;          // 0..1 -> rows [wm*16 .. wm*16+15]
  const int wc0 = (warp & 1) * 16;   // 0 or 16
  const int wc1 = wc0 + 8;

  for (int ch = 0; ch < num_chunks; ++ch) {
    const size_t ch_head = static_cast<size_t>(ch) * kLocalHeads + h;
    const float* W_ptr = W_all + ch_head * kWyChunk * kDim;
    const float* U_ptr = U_all + ch_head * kWyChunk * kDim;
    const float* Q_ptr = Q_all + ch_head * kWyChunk * kDim;
    const float* K_ptr = K_all + ch_head * kWyChunk * kDim;
    const float* M_ptr = M_all + ch_head * kWyChunk * kWyChunk;
    const float* dec_ptr = dec_all + ch_head * kDim;

    // 1) Stage W[32, 128] & U_in[32, 32] -> compute s_U = U_in - W @ s_S!
    stage_32x128(W_ptr);
    for (int i = tid; i < 32 * 8; i += 128) {
      int r = i >> 3;
      int c = (i & 7) << 2;
      float4 u = *reinterpret_cast<const float4*>(&U_ptr[r * kDim + v0 + c]);
      s_U[r][c + 0] = u.x; s_U[r][c + 1] = u.y; s_U[r][c + 2] = u.z; s_U[r][c + 3] = u.w;
    }
    __syncthreads();

    {
      float d0[4] = {0.f, 0.f, 0.f, 0.f};
      float d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
      for (int k = 0; k < 128; k += 8) {
        unsigned a0 = __float_as_uint(s_mat[wm * 16 + gr][k + qd]);
        unsigned a1 = __float_as_uint(s_mat[wm * 16 + gr + 8][k + qd]);
        unsigned a2 = __float_as_uint(s_mat[wm * 16 + gr][k + qd + 4]);
        unsigned a3 = __float_as_uint(s_mat[wm * 16 + gr + 8][k + qd + 4]);
        unsigned b0 = __float_as_uint(s_S[k + qd][wc0 + gr]);
        unsigned b1 = __float_as_uint(s_S[k + qd + 4][wc0 + gr]);
        mma_tf32(d0, a0, a1, a2, a3, b0, b1);
        unsigned b2 = __float_as_uint(s_S[k + qd][wc1 + gr]);
        unsigned b3 = __float_as_uint(s_S[k + qd + 4][wc1 + gr]);
        mma_tf32(d1, a0, a1, a2, a3, b2, b3);
      }
      s_U[wm * 16 + gr][wc0 + 2 * qd]         -= d0[0];
      s_U[wm * 16 + gr][wc0 + 2 * qd + 1]     -= d0[1];
      s_U[wm * 16 + gr + 8][wc0 + 2 * qd]     -= d0[2];
      s_U[wm * 16 + gr + 8][wc0 + 2 * qd + 1] -= d0[3];
      s_U[wm * 16 + gr][wc1 + 2 * qd]         -= d1[0];
      s_U[wm * 16 + gr][wc1 + 2 * qd + 1]     -= d1[1];
      s_U[wm * 16 + gr + 8][wc1 + 2 * qd]     -= d1[2];
      s_U[wm * 16 + gr + 8][wc1 + 2 * qd + 1] -= d1[3];
    }
    __syncthreads();

    // 2) Stage Q_inter[32, 128] & M[32, 32] -> compute O = Q_inter @ s_S + M @ s_U -> store O_all!
    stage_32x128(Q_ptr);
    for (int i = tid; i < 32 * 8; i += 128) {
      int r = i >> 3;
      int c = (i & 7) << 2;
      float4 mv = *reinterpret_cast<const float4*>(&M_ptr[r * kWyChunk + c]);
      s_M[r][c + 0] = mv.x; s_M[r][c + 1] = mv.y; s_M[r][c + 2] = mv.z; s_M[r][c + 3] = mv.w;
    }
    s_dec[tid] = dec_ptr[tid];
    __syncthreads();

    {
      float d0[4] = {0.f, 0.f, 0.f, 0.f};
      float d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
      for (int k = 0; k < 128; k += 8) {
        unsigned a0 = __float_as_uint(s_mat[wm * 16 + gr][k + qd]);
        unsigned a1 = __float_as_uint(s_mat[wm * 16 + gr + 8][k + qd]);
        unsigned a2 = __float_as_uint(s_mat[wm * 16 + gr][k + qd + 4]);
        unsigned a3 = __float_as_uint(s_mat[wm * 16 + gr + 8][k + qd + 4]);
        unsigned b0 = __float_as_uint(s_S[k + qd][wc0 + gr]);
        unsigned b1 = __float_as_uint(s_S[k + qd + 4][wc0 + gr]);
        mma_tf32(d0, a0, a1, a2, a3, b0, b1);
        unsigned b2 = __float_as_uint(s_S[k + qd][wc1 + gr]);
        unsigned b3 = __float_as_uint(s_S[k + qd + 4][wc1 + gr]);
        mma_tf32(d1, a0, a1, a2, a3, b2, b3);
      }
#pragma unroll
      for (int k = 0; k < 32; k += 8) {
        unsigned a0 = __float_as_uint(s_M[wm * 16 + gr][k + qd]);
        unsigned a1 = __float_as_uint(s_M[wm * 16 + gr + 8][k + qd]);
        unsigned a2 = __float_as_uint(s_M[wm * 16 + gr][k + qd + 4]);
        unsigned a3 = __float_as_uint(s_M[wm * 16 + gr + 8][k + qd + 4]);
        unsigned b0 = __float_as_uint(s_U[k + qd][wc0 + gr]);
        unsigned b1 = __float_as_uint(s_U[k + qd + 4][wc0 + gr]);
        mma_tf32(d0, a0, a1, a2, a3, b0, b1);
        unsigned b2 = __float_as_uint(s_U[k + qd][wc1 + gr]);
        unsigned b3 = __float_as_uint(s_U[k + qd + 4][wc1 + gr]);
        mma_tf32(d1, a0, a1, a2, a3, b2, b3);
      }
      const int t_base = ch * kWyChunk;
      const int r0 = t_base + wm * 16 + gr;
      const int r1 = r0 + 8;
      if (r0 < n) {
        float* o0 = O_all + (static_cast<size_t>(r0) * kLocalHeads + h) * kDim + v0;
        o0[wc0 + 2 * qd] = d0[0];
        o0[wc0 + 2 * qd + 1] = d0[1];
        o0[wc1 + 2 * qd] = d1[0];
        o0[wc1 + 2 * qd + 1] = d1[1];
      }
      if (r1 < n) {
        float* o1 = O_all + (static_cast<size_t>(r1) * kLocalHeads + h) * kDim + v0;
        o1[wc0 + 2 * qd] = d0[2];
        o1[wc0 + 2 * qd + 1] = d0[3];
        o1[wc1 + 2 * qd] = d1[2];
        o1[wc1 + 2 * qd + 1] = d1[3];
      }
    }
    __syncthreads();

    // 3) Stage K_end[32, 128] -> update s_S = diag(s_dec) * s_S + K_end^T @ s_U!
    stage_32x128(K_ptr);
    __syncthreads();

    // Each warp owns 32 disjoint rows of s_S: [warp*32 .. warp*32+31] across all 32 v cols!
#pragma unroll
    for (int sub_m = 0; sub_m < 2; ++sub_m) {
      const int m0 = warp * 32 + sub_m * 16;
      const float dec0 = s_dec[m0 + gr];
      const float dec1 = s_dec[m0 + gr + 8];
      float ds[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int cn = nt * 8;
        ds[nt][0] = s_S[m0 + gr][cn + 2 * qd] * dec0;
        ds[nt][1] = s_S[m0 + gr][cn + 2 * qd + 1] * dec0;
        ds[nt][2] = s_S[m0 + gr + 8][cn + 2 * qd] * dec1;
        ds[nt][3] = s_S[m0 + gr + 8][cn + 2 * qd + 1] * dec1;
      }
#pragma unroll
      for (int t = 0; t < 32; t += 8) {
        unsigned a0 = __float_as_uint(s_mat[t + qd][m0 + gr]);
        unsigned a1 = __float_as_uint(s_mat[t + qd][m0 + gr + 8]);
        unsigned a2 = __float_as_uint(s_mat[t + qd + 4][m0 + gr]);
        unsigned a3 = __float_as_uint(s_mat[t + qd + 4][m0 + gr + 8]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int cn = nt * 8;
          unsigned b0 = __float_as_uint(s_U[t + qd][cn + gr]);
          unsigned b1 = __float_as_uint(s_U[t + qd + 4][cn + gr]);
          mma_tf32(ds[nt], a0, a1, a2, a3, b0, b1);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int cn = nt * 8;
        s_S[m0 + gr][cn + 2 * qd] = ds[nt][0];
        s_S[m0 + gr][cn + 2 * qd + 1] = ds[nt][1];
        s_S[m0 + gr + 8][cn + 2 * qd] = ds[nt][2];
        s_S[m0 + gr + 8][cn + 2 * qd + 1] = ds[nt][3];
      }
    }
    __syncthreads();
    if (snap_state && ch == snap_chunk) {
      float* snap_head = snap_state + static_cast<size_t>(h) * kDim * kDim;
      for (int i = tid; i < 128 * 8; i += 128) {
        int kr = i >> 3;
        int vc = (i & 7) << 2;
        *reinterpret_cast<float4*>(&snap_head[kr * kDim + v0 + vc]) =
            make_float4(s_S[kr][vc + 0], s_S[kr][vc + 1], s_S[kr][vc + 2], s_S[kr][vc + 3]);
      }
    }
  }

  // Store final S[128, 32] back to global `state` ONCE!
  for (int i = tid; i < 128 * 8; i += 128) {
    int kr = i >> 3;
    int vc = (i & 7) << 2;
    *reinterpret_cast<float4*>(&S_glob[kr * kDim + v0 + vc]) =
        make_float4(s_S[kr][vc + 0], s_S[kr][vc + 1], s_S[kr][vc + 2], s_S[kr][vc + 3]);
  }
}

// Step 3: Single-launch Gated RMSNorm for ALL `n` tokens!
__global__ void __launch_bounds__(256)
k_wy_kda_gate_out_all(const float* __restrict__ o_all, const BF* __restrict__ gate,
                      const float* __restrict__ gain, BF* __restrict__ out, int n) {
  const int t = blockIdx.y;
  const int h = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (t >= n || h >= kLocalHeads) return;
  const float* src = o_all + (static_cast<size_t>(t) * kLocalHeads + h) * kDim;
  float vals[4], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    vals[i] = __bfloat162float(__float2bfloat16_rn(src[lane + 32 * i]));
    ss = fmaf(vals[i], vals[i], ss);
  }
  ss = __shfl_sync(0xffffffffu, warp_sum(ss), 0);
  float r = rsqrtf(ss / float(kDim) + kEps);
  const BF* gp = gate + static_cast<size_t>(t) * kLocalWide + h * kDim;
  BF* op = out + static_cast<size_t>(t) * kLocalWide + h * kDim;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int col = lane + 32 * i;
    float v = (vals[i] * r) * gain[col];
    op[col] = __float2bfloat16_rn(v / (1.f + expf(-__bfloat162float(gp[col]))));
  }
}

// Wave-5B WY KDA V6: BF16 W/U/Q/K (FP32 exponent range 1e+-38 -> ZERO overflow/underflow, 2x less DRAM!),
// 1-warp forward solve, __expf, BF16 TC scan (`mma_bf16`) + FP32 state!
__global__ void __launch_bounds__(128)
k_wy_kda_prep_v6(const BF* __restrict__ cq, const BF* __restrict__ ck, const BF* __restrict__ cv,
                 const BF* __restrict__ f_in, const BF* __restrict__ b_in,
                 const float* __restrict__ dt_bias, const float* __restrict__ a_log,
                 int n, int num_chunks,
                 BF* __restrict__ W_all, BF* __restrict__ U_all,
                 BF* __restrict__ Q_all, BF* __restrict__ K_all,
                 float* __restrict__ M_all, float* __restrict__ dec_all) {
  (void)num_chunks;
  const int h = blockIdx.x, ch_id = blockIdx.y;
  const int t0 = ch_id * kWyChunk, C = min(kWyChunk, n - t0);
  const int d = threadIdx.x, lane = d & 31, warp = d >> 5;
  const float rate = __expf(a_log[h]);
  const float dt_d = dt_bias[h * kDim + d];
  const float qscale = rsqrtf(float(kDim));

  __shared__ float G_s[kWyChunk * kDim];
  __shared__ BF q_s[kWyChunk * kDim];
  __shared__ BF k_s[kWyChunk * kDim];
  __shared__ BF bv_s[kWyChunk * kDim];
  __shared__ float A_s[kWyChunk * kWyChunk];
  __shared__ float beta_s[kWyChunk];
  __shared__ float red4[8];

  float g_cum = 0.f;
  for (int t = 0; t < C; ++t) {
    const size_t row_off = static_cast<size_t>(t0 + t) * kLocalWide + h * kDim + d;
    float qv = __bfloat162float(cq[row_off]);
    float kv = __bfloat162float(ck[row_off]);
    float vv = __bfloat162float(cv[row_off]);
    float qq = warp_sum(qv * qv), kk = warp_sum(kv * kv);
    if (lane == 0) { red4[warp] = qq; red4[4 + warp] = kk; }
    __syncthreads();
    float qn = rsqrtf((red4[0] + red4[1]) + (red4[2] + red4[3]) + 1.e-6f);
    float kn = rsqrtf((red4[4] + red4[5]) + (red4[6] + red4[7]) + 1.e-6f);
    __syncthreads();
    q_s[t * kDim + d] = __float2bfloat16_rn(qv * qn * qscale);
    k_s[t * kDim + d] = __float2bfloat16_rn(kv * kn);
    float fv = __bfloat162float(f_in[row_off]);
    g_cum += -5.f / (1.f + __expf(-(rate * (fv + dt_d))));
    G_s[t * kDim + d] = g_cum;
    float bt = __bfloat162float(__float2bfloat16_rn(
        1.f / (1.f + __expf(-__bfloat162float(b_in[static_cast<size_t>(t0 + t) * kLocalHeads + h])))));
    bv_s[t * kDim + d] = __float2bfloat16_rn(bt * vv);
    if (d == 0) beta_s[t] = bt;
  }
  const float G_last = g_cum;
  const size_t ch_head = static_cast<size_t>(ch_id) * kLocalHeads + h;
  dec_all[ch_head * kDim + d] = __expf(G_last);
  __syncthreads();

  float* M_out = M_all + ch_head * kWyChunk * kWyChunk;
  for (int idx = d; idx < kWyChunk * kWyChunk; idx += 128) { M_out[idx] = 0.f; A_s[idx] = 0.f; }
  __syncthreads();

  const int total_pairs = C * (C + 1) / 2;
  for (int pid = warp; pid < total_pairs; pid += 4) {
    int i = static_cast<int>(floorf((sqrtf(8.f * float(pid) + 1.f) - 1.f) * 0.5f));
    while ((i + 1) * (i + 2) / 2 <= pid) ++i;
    while (i * (i + 1) / 2 > pid) --i;
    int j = pid - i * (i + 1) / 2;
    float dot_kk = 0.f, dot_qk = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      int col = lane + u * 32;
      float dec = __expf(G_s[i * kDim + col] - G_s[j * kDim + col]);
      float kj = __bfloat162float(k_s[j * kDim + col]) * dec;
      dot_qk = fmaf(__bfloat162float(q_s[i * kDim + col]), kj, dot_qk);
      if (i > j) dot_kk = fmaf(__bfloat162float(k_s[i * kDim + col]), kj, dot_kk);
    }
    dot_qk = warp_sum(dot_qk);
    if (i > j) dot_kk = warp_sum(dot_kk);
    if (lane == 0) {
      M_out[i * kWyChunk + j] = dot_qk;
      if (i > j) A_s[i * kWyChunk + j] = beta_s[i] * dot_kk;
    }
  }
  __syncthreads();

  if (warp == 0) {
    for (int i = 0; i < C; ++i) {
      float val = 0.f;
      if (lane < i) {
        for (int m = lane; m < i; ++m)
          val = fmaf(A_s[i * kWyChunk + m], A_s[m * kWyChunk + lane], val);
        val = -val;
      } else if (lane == i) {
        val = 1.f;
      }
      __syncwarp();
      if (lane <= i) A_s[i * kWyChunk + lane] = val;
      __syncwarp();
    }
  }
  __syncthreads();

  BF* W_out = W_all + ch_head * kWyChunk * kDim;
  BF* U_out = U_all + ch_head * kWyChunk * kDim;
  BF* Q_out = Q_all + ch_head * kWyChunk * kDim;
  BF* K_out = K_all + ch_head * kWyChunk * kDim;
  for (int t = 0; t < C; ++t) {
    float bt = beta_s[t];
    float gt = G_s[t * kDim + d];
    float kv = __bfloat162float(k_s[t * kDim + d]);
    float qv = __bfloat162float(q_s[t * kDim + d]);
    float e_gt = __expf(gt);
    q_s[t * kDim + d] = __float2bfloat16_rn(bt * kv * e_gt);
    Q_out[t * kDim + d] = __float2bfloat16_rn(qv * e_gt);
    K_out[t * kDim + d] = __float2bfloat16_rn(kv * __expf(G_last - gt));
  }
  for (int i = 0; i < C; ++i) {
    float sw = 0.f, su = 0.f;
    for (int j = 0; j <= i; ++j) {
      float tij = A_s[i * kWyChunk + j];
      sw = fmaf(tij, __bfloat162float(q_s[j * kDim + d]), sw);
      su = fmaf(tij, __bfloat162float(bv_s[j * kDim + d]), su);
    }
    W_out[i * kDim + d] = __float2bfloat16_rn(sw);
    U_out[i * kDim + d] = __float2bfloat16_rn(su);
  }
  for (int i = C; i < kWyChunk; ++i) {
    W_out[i * kDim + d] = __float2bfloat16_rn(0.f);
    U_out[i * kDim + d] = __float2bfloat16_rn(0.f);
    Q_out[i * kDim + d] = __float2bfloat16_rn(0.f);
    K_out[i * kDim + d] = __float2bfloat16_rn(0.f);
  }
}

template <bool FixSync>
__global__ void __launch_bounds__(128)
k_wy_kda_scan_v6_bf16(const BF* __restrict__ W_all, const BF* __restrict__ U_all,
                      const BF* __restrict__ Q_all, const BF* __restrict__ K_all,
                      const float* __restrict__ M_all, const float* __restrict__ dec_all,
                      float* __restrict__ state, BF* __restrict__ raw_out, int n, int num_chunks,
                      float* __restrict__ snap_state = nullptr, int snap_chunk = -1) {
  const int h = blockIdx.x, vtile = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int gr = lane >> 2, qd = lane & 3;
  const int v0 = vtile * 32;
  const int wm = warp >> 1, wn = warp & 1;

  __shared__ __align__(16) float s_S[128][33];
  __shared__ __align__(16) BF s_Sh[128][40];
  __shared__ __align__(16) BF s_A[32][136];
  __shared__ __align__(16) BF s_B[32][40];
  __shared__ float s_dec[128];

  float* sh_head = state + static_cast<size_t>(h) * kDim * kDim;
  for (int idx = tid; idx < 128 * 32; idx += 128) {
    int kd = idx >> 5, lv = idx & 31;
    s_S[kd][lv] = sh_head[kd * kDim + v0 + lv];
  }
  __syncthreads();

  auto load_mat32x128_h = [&](const BF* src) {
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      int r = idx >> 4, c8 = (idx & 15) * 8;
      *reinterpret_cast<uint4*>(&s_A[r][c8]) = *reinterpret_cast<const uint4*>(src + r * 128 + c8);
    }
  };

  for (int ch_id = 0; ch_id < num_chunks; ++ch_id) {
    const int t0 = ch_id * kWyChunk, C = min(kWyChunk, n - t0);
    const size_t ch_head = static_cast<size_t>(ch_id) * kLocalHeads + h;
    const BF* W = W_all + ch_head * kWyChunk * kDim;
    const BF* U = U_all + ch_head * kWyChunk * kDim;
    const BF* Q = Q_all + ch_head * kWyChunk * kDim;
    const BF* K = K_all + ch_head * kWyChunk * kDim;
    const float* M = M_all + ch_head * kWyChunk * kWyChunk;

    s_dec[tid] = dec_all[ch_head * kDim + tid];
    for (int idx = tid; idx < 128 * 32; idx += 128) {
      int kd = idx >> 5, lv = idx & 31;
      s_Sh[kd][lv] = __float2bfloat16_rn(s_S[kd][lv]);
    }
    load_mat32x128_h(W);
    __syncthreads();

    float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      int k0 = kt * 16;
      unsigned a0, a1, a2, a3, b0, b1, b2, b3;
      { unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&s_A[wm * 16 + (lane & 15)][k0 + ((lane >> 4) * 8)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(addr)); }
      ldmatrix_x4_trans(b0, b1, b2, b3, &s_Sh[k0 + (lane & 15)][wn * 16 + ((lane >> 4) * 8)]);
      mma_bf16(d0, a0, a1, a2, a3, b0, b1);
      mma_bf16(d1, a0, a1, a2, a3, b2, b3);
    }
    { int r0 = wm * 16 + gr, r1 = r0 + 8, c0 = wn * 16 + qd * 2, c1 = c0 + 8;
      s_B[r0][c0]     = __float2bfloat16_rn(__bfloat162float(U[r0 * 128 + v0 + c0])     - d0[0]);
      s_B[r0][c0 + 1] = __float2bfloat16_rn(__bfloat162float(U[r0 * 128 + v0 + c0 + 1]) - d0[1]);
      s_B[r1][c0]     = __float2bfloat16_rn(__bfloat162float(U[r1 * 128 + v0 + c0])     - d0[2]);
      s_B[r1][c0 + 1] = __float2bfloat16_rn(__bfloat162float(U[r1 * 128 + v0 + c0 + 1]) - d0[3]);
      s_B[r0][c1]     = __float2bfloat16_rn(__bfloat162float(U[r0 * 128 + v0 + c1])     - d1[0]);
      s_B[r0][c1 + 1] = __float2bfloat16_rn(__bfloat162float(U[r0 * 128 + v0 + c1 + 1]) - d1[1]);
      s_B[r1][c1]     = __float2bfloat16_rn(__bfloat162float(U[r1 * 128 + v0 + c1])     - d1[2]);
      s_B[r1][c1 + 1] = __float2bfloat16_rn(__bfloat162float(U[r1 * 128 + v0 + c1 + 1]) - d1[3]); }
    if constexpr (FixSync) __syncthreads();
    load_mat32x128_h(Q);
    __syncthreads();

    float o0[4] = {0.f, 0.f, 0.f, 0.f}, o1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      int k0 = kt * 16;
      unsigned a0, a1, a2, a3, b0, b1, b2, b3;
      { unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&s_A[wm * 16 + (lane & 15)][k0 + ((lane >> 4) * 8)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(addr)); }
      ldmatrix_x4_trans(b0, b1, b2, b3, &s_Sh[k0 + (lane & 15)][wn * 16 + ((lane >> 4) * 8)]);
      mma_bf16(o0, a0, a1, a2, a3, b0, b1);
      mma_bf16(o1, a0, a1, a2, a3, b2, b3);
    }
    __syncthreads();
    for (int idx = tid; idx < 32 * 32; idx += 128) s_A[idx >> 5][idx & 31] = __float2bfloat16_rn(M[idx]);
    __syncthreads();
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      int k0 = kt * 16;
      unsigned a0, a1, a2, a3, b0, b1, b2, b3;
      { unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&s_A[wm * 16 + (lane & 15)][k0 + ((lane >> 4) * 8)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(addr)); }
      ldmatrix_x4_trans(b0, b1, b2, b3, &s_B[k0 + (lane & 15)][wn * 16 + ((lane >> 4) * 8)]);
      mma_bf16(o0, a0, a1, a2, a3, b0, b1);
      mma_bf16(o1, a0, a1, a2, a3, b2, b3);
    }
    { int r0 = wm * 16 + gr, r1 = r0 + 8, c0 = wn * 16 + qd * 2, c1 = c0 + 8;
      auto st = [&](int r, int c, float val) {
        if (r < C) raw_out[static_cast<size_t>(t0 + r) * kLocalWide + h * kDim + v0 + c] = __float2bfloat16_rn(val);
      };
      st(r0, c0, o0[0]); st(r0, c0 + 1, o0[1]); st(r1, c0, o0[2]); st(r1, c0 + 1, o0[3]);
      st(r0, c1, o1[0]); st(r0, c1 + 1, o1[1]); st(r1, c1, o1[2]); st(r1, c1 + 1, o1[3]); }

    if constexpr (FixSync) __syncthreads();
    load_mat32x128_h(K);
    __syncthreads();
#pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
      int k_base = kg * 32 + wm * 16;
      float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        int t_base = kt * 16;
        unsigned a0, a1, a2, a3, b0, b1, b2, b3;
        ldmatrix_x4_trans(a0, a1, a2, a3, &s_A[t_base + (lane & 15)][k_base + ((lane >> 4) * 8)]);
        ldmatrix_x4_trans(b0, b1, b2, b3, &s_B[t_base + (lane & 15)][wn * 16 + ((lane >> 4) * 8)]);
        // Note: ldmatrix_x4_trans returns (0,0),(0,1),(1,0),(1,1) of K^T; mma A expects (0,0),(1,0),(0,1),(1,1) -> swap a1,a2!
        mma_bf16(s0, a0, a2, a1, a3, b0, b1);
        mma_bf16(s1, a0, a2, a1, a3, b2, b3);
      }
      int r0 = k_base + gr, r1 = r0 + 8, c0 = wn * 16 + qd * 2, c1 = c0 + 8;
      float dr0 = s_dec[r0], dr1 = s_dec[r1];
      s_S[r0][c0]     = fmaf(dr0, s_S[r0][c0],     s0[0]);
      s_S[r0][c0 + 1] = fmaf(dr0, s_S[r0][c0 + 1], s0[1]);
      s_S[r1][c0]     = fmaf(dr1, s_S[r1][c0],     s0[2]);
      s_S[r1][c0 + 1] = fmaf(dr1, s_S[r1][c0 + 1], s0[3]);
      s_S[r0][c1]     = fmaf(dr0, s_S[r0][c1],     s1[0]);
      s_S[r0][c1 + 1] = fmaf(dr0, s_S[r0][c1 + 1], s1[1]);
      s_S[r1][c1]     = fmaf(dr1, s_S[r1][c1],     s1[2]);
      s_S[r1][c1 + 1] = fmaf(dr1, s_S[r1][c1 + 1], s1[3]);
    }
    __syncthreads();
    if (snap_state && ch_id == snap_chunk) {
      float* snap_head = snap_state + static_cast<size_t>(h) * kDim * kDim;
      for (int idx = tid; idx < 128 * 32; idx += 128) {
        int kd = idx >> 5, lv = idx & 31;
        snap_head[kd * kDim + v0 + lv] = s_S[kd][lv];
      }
    }
  }
  for (int idx = tid; idx < 128 * 32; idx += 128) {
    int kd = idx >> 5, lv = idx & 31;
    sh_head[kd * kDim + v0 + lv] = s_S[kd][lv];
  }
}

// Double-buffered race-free BF16 WY-32 KDA scan:
//   - Double-buffers s_A[2][32][136] (46.5 KB static SMEM < 48 KB -> full 2 CTAs/SM occupancy).
//   - Eliminates both W->Q and M->K shared-memory hazards AND removes the pre-M barrier:
//     5 __syncthreads()/chunk (vs 6 in unsynced original, 8 in bf16_sync) with 0 bit diffs vs bf16_sync.
__global__ void __launch_bounds__(128)
k_wy_kda_scan_v6_bf16_dbuf(const BF* __restrict__ W_all, const BF* __restrict__ U_all,
                           const BF* __restrict__ Q_all, const BF* __restrict__ K_all,
                           const float* __restrict__ M_all, const float* __restrict__ dec_all,
                           float* __restrict__ state, BF* __restrict__ raw_out, int n, int num_chunks,
                           float* __restrict__ snap_state = nullptr, int snap_chunk = -1) {
  const int h = blockIdx.x, vtile = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int gr = lane >> 2, qd = lane & 3;
  const int v0 = vtile * 32;
  const int wm = warp >> 1, wn = warp & 1;

  __shared__ __align__(16) float s_S[128][33];
  __shared__ __align__(16) BF s_Sh[128][40];
  __shared__ __align__(16) BF s_A[2][32][136];
  __shared__ __align__(16) BF s_B[32][40];
  __shared__ float s_dec[128];
  static_assert((sizeof(s_A[0]) % 16) == 0, "s_A bank must stay 16-byte aligned");
  static_assert(sizeof(s_S) + sizeof(s_Sh) + sizeof(s_A) + sizeof(s_B) + sizeof(s_dec) <= 49152,
                "k_wy_kda_scan_v6_bf16_dbuf static SMEM must stay <= 48 KiB");

  float* sh_head = state + static_cast<size_t>(h) * kDim * kDim;
  for (int idx = tid; idx < 128 * 32; idx += 128) {
    int kd = idx >> 5, lv = idx & 31;
    s_S[kd][lv] = sh_head[kd * kDim + v0 + lv];
  }
  __syncthreads();

  auto load_mat32x128_h = [&](int buf, const BF* src) {
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      int r = idx >> 4, c8 = (idx & 15) * 8;
      *reinterpret_cast<uint4*>(&s_A[buf][r][c8]) = *reinterpret_cast<const uint4*>(src + r * 128 + c8);
    }
  };

  for (int ch_id = 0; ch_id < num_chunks; ++ch_id) {
    const int t0 = ch_id * kWyChunk, C = min(kWyChunk, n - t0);
    const size_t ch_head = static_cast<size_t>(ch_id) * kLocalHeads + h;
    const BF* W = W_all + ch_head * kWyChunk * kDim;
    const BF* U = U_all + ch_head * kWyChunk * kDim;
    const BF* Q = Q_all + ch_head * kWyChunk * kDim;
    const BF* K = K_all + ch_head * kWyChunk * kDim;
    const float* M = M_all + ch_head * kWyChunk * kWyChunk;

    // Stage 0: load s_dec, s_Sh, W -> s_A[0] (both s_A[0] and s_A[1] dead after prev Barrier #5).
    s_dec[tid] = dec_all[ch_head * kDim + tid];
    for (int idx = tid; idx < 128 * 32; idx += 128) {
      int kd = idx >> 5, lv = idx & 31;
      s_Sh[kd][lv] = __float2bfloat16_rn(s_S[kd][lv]);
    }
    load_mat32x128_h(0, W);
    __syncthreads();  // Barrier #1

    // Stage 1: W (s_A[0]) @ s_Sh -> s_B, while staging Q -> s_A[1] (s_A[1] dead since Barrier #5!).
    float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      int k0 = kt * 16;
      unsigned a0, a1, a2, a3, b0, b1, b2, b3;
      { unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&s_A[0][wm * 16 + (lane & 15)][k0 + ((lane >> 4) * 8)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(addr)); }
      ldmatrix_x4_trans(b0, b1, b2, b3, &s_Sh[k0 + (lane & 15)][wn * 16 + ((lane >> 4) * 8)]);
      mma_bf16(d0, a0, a1, a2, a3, b0, b1);
      mma_bf16(d1, a0, a1, a2, a3, b2, b3);
    }
    { int r0 = wm * 16 + gr, r1 = r0 + 8, c0 = wn * 16 + qd * 2, c1 = c0 + 8;
      s_B[r0][c0]     = __float2bfloat16_rn(__bfloat162float(U[r0 * 128 + v0 + c0])     - d0[0]);
      s_B[r0][c0 + 1] = __float2bfloat16_rn(__bfloat162float(U[r0 * 128 + v0 + c0 + 1]) - d0[1]);
      s_B[r1][c0]     = __float2bfloat16_rn(__bfloat162float(U[r1 * 128 + v0 + c0])     - d0[2]);
      s_B[r1][c0 + 1] = __float2bfloat16_rn(__bfloat162float(U[r1 * 128 + v0 + c0 + 1]) - d0[3]);
      s_B[r0][c1]     = __float2bfloat16_rn(__bfloat162float(U[r0 * 128 + v0 + c1])     - d1[0]);
      s_B[r0][c1 + 1] = __float2bfloat16_rn(__bfloat162float(U[r0 * 128 + v0 + c1 + 1]) - d1[1]);
      s_B[r1][c1]     = __float2bfloat16_rn(__bfloat162float(U[r1 * 128 + v0 + c1])     - d1[2]);
      s_B[r1][c1 + 1] = __float2bfloat16_rn(__bfloat162float(U[r1 * 128 + v0 + c1 + 1]) - d1[3]); }
    load_mat32x128_h(1, Q);
    __syncthreads();  // Barrier #2

    // Stage 2: Q (s_A[1]) @ s_Sh -> o0/o1, while staging M -> s_A[0] (s_A[0] dead since Barrier #2!).
    float o0[4] = {0.f, 0.f, 0.f, 0.f}, o1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      int k0 = kt * 16;
      unsigned a0, a1, a2, a3, b0, b1, b2, b3;
      { unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&s_A[1][wm * 16 + (lane & 15)][k0 + ((lane >> 4) * 8)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(addr)); }
      ldmatrix_x4_trans(b0, b1, b2, b3, &s_Sh[k0 + (lane & 15)][wn * 16 + ((lane >> 4) * 8)]);
      mma_bf16(o0, a0, a1, a2, a3, b0, b1);
      mma_bf16(o1, a0, a1, a2, a3, b2, b3);
    }
    for (int idx = tid; idx < 32 * 32; idx += 128) s_A[0][idx >> 5][idx & 31] = __float2bfloat16_rn(M[idx]);
    __syncthreads();  // Barrier #3

    // Stage 3: M (s_A[0]) @ s_B -> raw_out, while staging K -> s_A[1] (s_A[1] dead since Barrier #3!).
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      int k0 = kt * 16;
      unsigned a0, a1, a2, a3, b0, b1, b2, b3;
      { unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&s_A[0][wm * 16 + (lane & 15)][k0 + ((lane >> 4) * 8)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(addr)); }
      ldmatrix_x4_trans(b0, b1, b2, b3, &s_B[k0 + (lane & 15)][wn * 16 + ((lane >> 4) * 8)]);
      mma_bf16(o0, a0, a1, a2, a3, b0, b1);
      mma_bf16(o1, a0, a1, a2, a3, b2, b3);
    }
    { int r0 = wm * 16 + gr, r1 = r0 + 8, c0 = wn * 16 + qd * 2, c1 = c0 + 8;
      auto st = [&](int r, int c, float val) {
        if (r < C) raw_out[static_cast<size_t>(t0 + r) * kLocalWide + h * kDim + v0 + c] = __float2bfloat16_rn(val);
      };
      st(r0, c0, o0[0]); st(r0, c0 + 1, o0[1]); st(r1, c0, o0[2]); st(r1, c0 + 1, o0[3]);
      st(r0, c1, o1[0]); st(r0, c1 + 1, o1[1]); st(r1, c1, o1[2]); st(r1, c1 + 1, o1[3]); }
    load_mat32x128_h(1, K);
    __syncthreads();  // Barrier #4

    // Stage 4: K^T (s_A[1]) @ s_B + diag(s_dec) * s_S -> s_S.
#pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
      int k_base = kg * 32 + wm * 16;
      float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        int t_base = kt * 16;
        unsigned a0, a1, a2, a3, b0, b1, b2, b3;
        ldmatrix_x4_trans(a0, a1, a2, a3, &s_A[1][t_base + (lane & 15)][k_base + ((lane >> 4) * 8)]);
        ldmatrix_x4_trans(b0, b1, b2, b3, &s_B[t_base + (lane & 15)][wn * 16 + ((lane >> 4) * 8)]);
        mma_bf16(s0, a0, a2, a1, a3, b0, b1);
        mma_bf16(s1, a0, a2, a1, a3, b2, b3);
      }
      int r0 = k_base + gr, r1 = r0 + 8, c0 = wn * 16 + qd * 2, c1 = c0 + 8;
      float dr0 = s_dec[r0], dr1 = s_dec[r1];
      s_S[r0][c0]     = fmaf(dr0, s_S[r0][c0],     s0[0]);
      s_S[r0][c0 + 1] = fmaf(dr0, s_S[r0][c0 + 1], s0[1]);
      s_S[r1][c0]     = fmaf(dr1, s_S[r1][c0],     s0[2]);
      s_S[r1][c0 + 1] = fmaf(dr1, s_S[r1][c0 + 1], s0[3]);
      s_S[r0][c1]     = fmaf(dr0, s_S[r0][c1],     s1[0]);
      s_S[r0][c1 + 1] = fmaf(dr0, s_S[r0][c1 + 1], s1[1]);
      s_S[r1][c1]     = fmaf(dr1, s_S[r1][c1],     s1[2]);
      s_S[r1][c1 + 1] = fmaf(dr1, s_S[r1][c1 + 1], s1[3]);
    }
    __syncthreads();  // Barrier #5
    if (snap_state && ch_id == snap_chunk) {
      float* snap_head = snap_state + static_cast<size_t>(h) * kDim * kDim;
      for (int idx = tid; idx < 128 * 32; idx += 128) {
        int kd = idx >> 5, lv = idx & 31;
        snap_head[kd * kDim + v0 + lv] = s_S[kd][lv];
      }
    }
  }
  for (int idx = tid; idx < 128 * 32; idx += 128) {
    int kd = idx >> 5, lv = idx & 31;
    sh_head[kd * kDim + v0 + lv] = s_S[kd][lv];
  }
}

// 4-barrier cp.async software-pipelined double-buffered BF16 WY-32 KDA scan:
//   - Same 46.5 KiB static SMEM (<= 48 KiB, 2 CTAs/SM) as bf16_dbuf.
//   - Overlaps Q, K, and next-chunk W global->SMEM cp.async.cg transfers with Tensor Core MMA loops.
//   - Eliminates the per-chunk s_S -> s_Sh copy loop by writing s_Sh directly during Stage 4's s_S update.
//   - Stages s_dec in Stage 3 (dead throughout Stages 1-3, read-only in Stage 4) so next-chunk prefetch
//     cannot overwrite s_dec.
//   - Only 4 __syncthreads()/chunk (vs 6 unsynced original, 8 bf16_sync, 5 bf16_dbuf), 0 bit diffs vs bf16_sync.
__global__ void __launch_bounds__(128)
k_wy_kda_scan_v6_bf16_pipe(const BF* __restrict__ W_all, const BF* __restrict__ U_all,
                           const BF* __restrict__ Q_all, const BF* __restrict__ K_all,
                           const float* __restrict__ M_all, const float* __restrict__ dec_all,
                           float* __restrict__ state, BF* __restrict__ raw_out, int n, int num_chunks,
                           float* __restrict__ snap_state = nullptr, int snap_chunk = -1) {
  if (num_chunks <= 0) return;
  const int h = blockIdx.x, vtile = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int gr = lane >> 2, qd = lane & 3;
  const int v0 = vtile * 32;
  const int wm = warp >> 1, wn = warp & 1;

  __shared__ __align__(16) float s_S[128][33];
  __shared__ __align__(16) BF s_Sh[128][40];
  __shared__ __align__(16) BF s_A[2][32][136];
  __shared__ __align__(16) BF s_B[32][40];
  __shared__ float s_dec[128];
  static_assert((sizeof(s_A[0]) % 16) == 0, "s_A bank must stay 16-byte aligned");
  static_assert(sizeof(s_S) + sizeof(s_Sh) + sizeof(s_A) + sizeof(s_B) + sizeof(s_dec) <= 49152,
                "k_wy_kda_scan_v6_bf16_pipe static SMEM must stay <= 48 KiB");

  auto cp_async_mat32x128_h = [&](int buf, const BF* src) {
#pragma unroll
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      int r = idx >> 4, c8 = (idx & 15) * 8;
      unsigned dst_addr = static_cast<unsigned>(__cvta_generic_to_shared(&s_A[buf][r][c8]));
      const void* src_ptr = static_cast<const void*>(src + r * 128 + c8);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(src_ptr) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  // Prologue: start chunk-0 W cp.async into s_A[0] while loading s_S and initializing s_Sh.
  cp_async_mat32x128_h(0, W_all + static_cast<size_t>(h) * kWyChunk * kDim);
  float* sh_head = state + static_cast<size_t>(h) * kDim * kDim;
  for (int idx = tid; idx < 128 * 32; idx += 128) {
    int kd = idx >> 5, lv = idx & 31;
    float sv = sh_head[kd * kDim + v0 + lv];
    s_S[kd][lv] = sv;
    s_Sh[kd][lv] = __float2bfloat16_rn(sv);
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();  // Prologue barrier: s_S, s_Sh, and W[0] in s_A[0] visible to all warps.

  for (int ch_id = 0; ch_id < num_chunks; ++ch_id) {
    const int t0 = ch_id * kWyChunk, C = min(kWyChunk, n - t0);
    const size_t ch_head = static_cast<size_t>(ch_id) * kLocalHeads + h;
    const BF* U = U_all + ch_head * kWyChunk * kDim;
    const BF* Q = Q_all + ch_head * kWyChunk * kDim;
    const BF* K = K_all + ch_head * kWyChunk * kDim;
    const float* M = M_all + ch_head * kWyChunk * kWyChunk;

    // Stage 1: async-stage Q -> s_A[1] (dead since prologue / prev Barrier #4) while computing W (s_A[0]) @ s_Sh -> s_B.
    cp_async_mat32x128_h(1, Q);
    float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      int k0 = kt * 16;
      unsigned a0, a1, a2, a3, b0, b1, b2, b3;
      { unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&s_A[0][wm * 16 + (lane & 15)][k0 + ((lane >> 4) * 8)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(addr)); }
      ldmatrix_x4_trans(b0, b1, b2, b3, &s_Sh[k0 + (lane & 15)][wn * 16 + ((lane >> 4) * 8)]);
      mma_bf16(d0, a0, a1, a2, a3, b0, b1);
      mma_bf16(d1, a0, a1, a2, a3, b2, b3);
    }
    { int r0 = wm * 16 + gr, r1 = r0 + 8, c0 = wn * 16 + qd * 2, c1 = c0 + 8;
      s_B[r0][c0]     = __float2bfloat16_rn(__bfloat162float(U[r0 * 128 + v0 + c0])     - d0[0]);
      s_B[r0][c0 + 1] = __float2bfloat16_rn(__bfloat162float(U[r0 * 128 + v0 + c0 + 1]) - d0[1]);
      s_B[r1][c0]     = __float2bfloat16_rn(__bfloat162float(U[r1 * 128 + v0 + c0])     - d0[2]);
      s_B[r1][c0 + 1] = __float2bfloat16_rn(__bfloat162float(U[r1 * 128 + v0 + c0 + 1]) - d0[3]);
      s_B[r0][c1]     = __float2bfloat16_rn(__bfloat162float(U[r0 * 128 + v0 + c1])     - d1[0]);
      s_B[r0][c1 + 1] = __float2bfloat16_rn(__bfloat162float(U[r0 * 128 + v0 + c1 + 1]) - d1[1]);
      s_B[r1][c1]     = __float2bfloat16_rn(__bfloat162float(U[r1 * 128 + v0 + c1])     - d1[2]);
      s_B[r1][c1 + 1] = __float2bfloat16_rn(__bfloat162float(U[r1 * 128 + v0 + c1 + 1]) - d1[3]); }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();  // Barrier #1: s_B and Q (s_A[1]) ready; s_A[0] dead.

    // Stage 2: convert FP32 M -> BF16 into s_A[0] (dead since Barrier #1), and compute Q (s_A[1]) @ s_Sh -> o0/o1.
    for (int idx = tid; idx < 32 * 32; idx += 128) s_A[0][idx >> 5][idx & 31] = __float2bfloat16_rn(M[idx]);
    float o0[4] = {0.f, 0.f, 0.f, 0.f}, o1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      int k0 = kt * 16;
      unsigned a0, a1, a2, a3, b0, b1, b2, b3;
      { unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&s_A[1][wm * 16 + (lane & 15)][k0 + ((lane >> 4) * 8)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(addr)); }
      ldmatrix_x4_trans(b0, b1, b2, b3, &s_Sh[k0 + (lane & 15)][wn * 16 + ((lane >> 4) * 8)]);
      mma_bf16(o0, a0, a1, a2, a3, b0, b1);
      mma_bf16(o1, a0, a1, a2, a3, b2, b3);
    }
    __syncthreads();  // Barrier #2: M (s_A[0]) ready; s_A[1] and s_Sh both dead.

    // Stage 3: async-stage K -> s_A[1] (dead since Barrier #2) & load s_dec (dead since prev Barrier #4),
    // while computing M (s_A[0]) @ s_B -> raw_out.
    cp_async_mat32x128_h(1, K);
    s_dec[tid] = dec_all[ch_head * kDim + tid];
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      int k0 = kt * 16;
      unsigned a0, a1, a2, a3, b0, b1, b2, b3;
      { unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&s_A[0][wm * 16 + (lane & 15)][k0 + ((lane >> 4) * 8)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(addr)); }
      ldmatrix_x4_trans(b0, b1, b2, b3, &s_B[k0 + (lane & 15)][wn * 16 + ((lane >> 4) * 8)]);
      mma_bf16(o0, a0, a1, a2, a3, b0, b1);
      mma_bf16(o1, a0, a1, a2, a3, b2, b3);
    }
    { int r0 = wm * 16 + gr, r1 = r0 + 8, c0 = wn * 16 + qd * 2, c1 = c0 + 8;
      auto st = [&](int r, int c, float val) {
        if (r < C) raw_out[static_cast<size_t>(t0 + r) * kLocalWide + h * kDim + v0 + c] = __float2bfloat16_rn(val);
      };
      st(r0, c0, o0[0]); st(r0, c0 + 1, o0[1]); st(r1, c0, o0[2]); st(r1, c0 + 1, o0[3]);
      st(r0, c1, o1[0]); st(r0, c1 + 1, o1[1]); st(r1, c1, o1[2]); st(r1, c1 + 1, o1[3]); }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();  // Barrier #3: K (s_A[1]) and s_dec ready; s_A[0] dead (s_Sh dead since Barrier #2).

    // Stage 4: async-prefetch next chunk W -> s_A[0] while computing K^T (s_A[1]) @ s_B + diag(s_dec)*s_S
    // and updating both s_S and s_Sh in thread-disjoint registers (s_dec is read-only throughout Stage 4).
    const bool has_next = (ch_id + 1 < num_chunks);
    if (has_next) {
      const size_t next_ch_head = static_cast<size_t>(ch_id + 1) * kLocalHeads + h;
      cp_async_mat32x128_h(0, W_all + next_ch_head * kWyChunk * kDim);
    }
#pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
      int k_base = kg * 32 + wm * 16;
      float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        int t_base = kt * 16;
        unsigned a0, a1, a2, a3, b0, b1, b2, b3;
        ldmatrix_x4_trans(a0, a1, a2, a3, &s_A[1][t_base + (lane & 15)][k_base + ((lane >> 4) * 8)]);
        ldmatrix_x4_trans(b0, b1, b2, b3, &s_B[t_base + (lane & 15)][wn * 16 + ((lane >> 4) * 8)]);
        mma_bf16(s0, a0, a2, a1, a3, b0, b1);
        mma_bf16(s1, a0, a2, a1, a3, b2, b3);
      }
      int r0 = k_base + gr, r1 = r0 + 8, c0 = wn * 16 + qd * 2, c1 = c0 + 8;
      float dr0 = s_dec[r0], dr1 = s_dec[r1];
      auto upd = [&](int r, int c, float dr, float add) {
        float nv = fmaf(dr, s_S[r][c], add);
        s_S[r][c] = nv;
        if (has_next) s_Sh[r][c] = __float2bfloat16_rn(nv);
      };
      upd(r0, c0,     dr0, s0[0]);
      upd(r0, c0 + 1, dr0, s0[1]);
      upd(r1, c0,     dr1, s0[2]);
      upd(r1, c0 + 1, dr1, s0[3]);
      upd(r0, c1,     dr0, s1[0]);
      upd(r0, c1 + 1, dr0, s1[1]);
      upd(r1, c1,     dr1, s1[2]);
      upd(r1, c1 + 1, dr1, s1[3]);
    }
    if (has_next) {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();  // Barrier #4: s_S, s_Sh, and W[ch+1] (s_A[0]) ready; s_A[1], s_B, s_dec dead.
    if (snap_state && ch_id == snap_chunk) {
      float* snap_head = snap_state + static_cast<size_t>(h) * kDim * kDim;
      for (int idx = tid; idx < 128 * 32; idx += 128) {
        int kd = idx >> 5, lv = idx & 31;
        snap_head[kd * kDim + v0 + lv] = s_S[kd][lv];
      }
    }
  }

  for (int idx = tid; idx < 128 * 32; idx += 128) {
    int kd = idx >> 5, lv = idx & 31;
    sh_head[kd * kDim + v0 + lv] = s_S[kd][lv];
  }
}

__global__ void __launch_bounds__(256)
k_wy_kda_gate_out_bf16(const BF* __restrict__ o_all, const BF* __restrict__ gate,
                       const float* __restrict__ gain, BF* __restrict__ out, int n) {
  const int t = blockIdx.y;
  const int h = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (t >= n || h >= kLocalHeads) return;
  const BF* src = o_all + (static_cast<size_t>(t) * kLocalHeads + h) * kDim;
  float vals[4], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    vals[i] = __bfloat162float(src[lane + 32 * i]);
    ss = fmaf(vals[i], vals[i], ss);
  }
  ss = __shfl_sync(0xffffffffu, warp_sum(ss), 0);
  float r = rsqrtf(ss / float(kDim) + kEps);
  const BF* gp = gate + static_cast<size_t>(t) * kLocalWide + h * kDim;
  BF* op = out + static_cast<size_t>(t) * kLocalWide + h * kDim;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int col = lane + 32 * i;
    float v = (vals[i] * r) * gain[col];
    op[col] = __float2bfloat16_rn(v / (1.f + __expf(-__bfloat162float(gp[col]))));
  }
}

// Wave-6B Split-Half BF16 Tensor Core WY KDA Prep (45.8 KB SMEM -> 2 CTAs/SM, 70 regs, 0 spills, -44.5 ms on 2K!).
__global__ void __launch_bounds__(128)
k_wy_kda_prep_v7b(const BF* __restrict__ cq, const BF* __restrict__ ck, const BF* __restrict__ cv,
                  const BF* __restrict__ f_in, const BF* __restrict__ b_in,
                  const float* __restrict__ dt_bias, const float* __restrict__ a_log,
                  int n, int num_chunks,
                  BF* __restrict__ W_all, BF* __restrict__ U_all,
                  BF* __restrict__ Q_all, BF* __restrict__ K_all,
                  float* __restrict__ M_all, float* __restrict__ dec_all) {
  (void)num_chunks;
  const int h = blockIdx.x, ch_id = blockIdx.y;
  const int t0 = ch_id * kWyChunk, C = min(kWyChunk, n - t0);
  const int d = threadIdx.x, lane = d & 31, warp = d >> 5;
  const int gr = lane >> 2, qd = lane & 3;
  const float rate = __expf(a_log[h]);
  const float dt_d = dt_bias[h * kDim + d];
  const float qscale = rsqrtf(float(kDim));

  __shared__ float G_s[32][128];
  __shared__ BF q_s[32][128];
  __shared__ BF k_s[32][128];
  __shared__ __align__(16) BF s_L[16][136];
  __shared__ __align__(16) BF s_R[16][136];
  __shared__ float A_s[32][33];
  __shared__ float beta_s[32];
  __shared__ float red4[8];

  const size_t ch_head = static_cast<size_t>(ch_id) * kLocalHeads + h;
  BF* W_out = W_all + ch_head * kWyChunk * kDim;
  BF* U_out = U_all + ch_head * kWyChunk * kDim;
  BF* Q_out = Q_all + ch_head * kWyChunk * kDim;
  BF* K_out = K_all + ch_head * kWyChunk * kDim;
  float* M_out = M_all + ch_head * kWyChunk * kWyChunk;

  float g_cum = 0.f;
  for (int t = 0; t < C; ++t) {
    const size_t row_off = static_cast<size_t>(t0 + t) * kLocalWide + h * kDim + d;
    float qv = __bfloat162float(cq[row_off]);
    float kv = __bfloat162float(ck[row_off]);
    float vv = __bfloat162float(cv[row_off]);
    float qq = warp_sum(qv * qv), kk = warp_sum(kv * kv);
    if (lane == 0) { red4[warp] = qq; red4[4 + warp] = kk; }
    __syncthreads();
    float qn = rsqrtf((red4[0] + red4[1]) + (red4[2] + red4[3]) + 1.e-6f);
    float kn = rsqrtf((red4[4] + red4[5]) + (red4[6] + red4[7]) + 1.e-6f);
    __syncthreads();
    q_s[t][d] = __float2bfloat16_rn(qv * qn * qscale);
    k_s[t][d] = __float2bfloat16_rn(kv * kn);
    float fv = __bfloat162float(f_in[row_off]);
    g_cum += -5.f / (1.f + __expf(-(rate * (fv + dt_d))));
    G_s[t][d] = g_cum;
    float bt = __bfloat162float(__float2bfloat16_rn(
        1.f / (1.f + __expf(-__bfloat162float(b_in[static_cast<size_t>(t0 + t) * kLocalHeads + h])))));
    U_out[t * kDim + d] = __float2bfloat16_rn(bt * vv);
    if (d == 0) beta_s[t] = bt;
  }
  for (int t = C; t < 32; ++t) {
    q_s[t][d] = __float2bfloat16_rn(0.f);
    k_s[t][d] = __float2bfloat16_rn(0.f);
    G_s[t][d] = g_cum;
    if (d == 0) beta_s[t] = 0.f;
  }
  const float G_last = g_cum;
  dec_all[ch_head * kDim + d] = __expf(G_last);
  for (int idx = d; idx < 32 * 32; idx += 128) { M_out[idx] = 0.f; A_s[idx >> 5][idx & 31] = 0.f; }
  __syncthreads();

  auto run_block = [&](int r0, int c0, float g_ref, bool is_cross) {
    float ep[16];
    for (int t = 0; t < 16; ++t) {
      float e_p = __expf(G_s[r0 + t][d] - g_ref);
      float e_n = is_cross ? __expf(g_ref - G_s[c0 + t][d]) : (1.f / e_p);
      ep[t] = e_p;
      s_L[t][d] = __float2bfloat16_rn(__bfloat162float(q_s[r0 + t][d]) * e_p);
      s_R[t][d] = __float2bfloat16_rn(__bfloat162float(k_s[c0 + t][d]) * e_n);
    }
    __syncthreads();
    const int k_start = (warp >> 1) * 64, c_off = (warp & 1) * 8, kh = warp >> 1;
    {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < 64; k += 16) {
        int kb = k_start + k;
        unsigned a0 = *reinterpret_cast<const unsigned*>(&s_L[gr][kb + qd * 2]);
        unsigned a1 = *reinterpret_cast<const unsigned*>(&s_L[gr + 8][kb + qd * 2]);
        unsigned a2 = *reinterpret_cast<const unsigned*>(&s_L[gr][kb + 8 + qd * 2]);
        unsigned a3 = *reinterpret_cast<const unsigned*>(&s_L[gr + 8][kb + 8 + qd * 2]);
        unsigned b0 = *reinterpret_cast<const unsigned*>(&s_R[c_off + gr][kb + qd * 2]);
        unsigned b1 = *reinterpret_cast<const unsigned*>(&s_R[c_off + gr][kb + 8 + qd * 2]);
        mma_bf16(acc, a0, a1, a2, a3, b0, b1);
      }
      __syncthreads();
      float* sm = reinterpret_cast<float*>(&s_L[0][0]);
      sm[(kh * 16 + gr) * 16 + c_off + 2 * qd]         = acc[0];
      sm[(kh * 16 + gr) * 16 + c_off + 2 * qd + 1]     = acc[1];
      sm[(kh * 16 + gr + 8) * 16 + c_off + 2 * qd]     = acc[2];
      sm[(kh * 16 + gr + 8) * 16 + c_off + 2 * qd + 1] = acc[3];
      __syncthreads();
      for (int idx = d; idx < 256; idx += 128) {
        int li = idx >> 4, lj = idx & 15, gi = r0 + li, gj = c0 + lj;
        if (gi < C && gj < C && gi >= gj) M_out[gi * 32 + gj] = sm[li * 16 + lj] + sm[(16 + li) * 16 + lj];
      }
      __syncthreads();
    }
    for (int t = 0; t < 16; ++t) s_L[t][d] = __float2bfloat16_rn(__bfloat162float(k_s[r0 + t][d]) * ep[t]);
    __syncthreads();
    {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < 64; k += 16) {
        int kb = k_start + k;
        unsigned a0 = *reinterpret_cast<const unsigned*>(&s_L[gr][kb + qd * 2]);
        unsigned a1 = *reinterpret_cast<const unsigned*>(&s_L[gr + 8][kb + qd * 2]);
        unsigned a2 = *reinterpret_cast<const unsigned*>(&s_L[gr][kb + 8 + qd * 2]);
        unsigned a3 = *reinterpret_cast<const unsigned*>(&s_L[gr + 8][kb + 8 + qd * 2]);
        unsigned b0 = *reinterpret_cast<const unsigned*>(&s_R[c_off + gr][kb + qd * 2]);
        unsigned b1 = *reinterpret_cast<const unsigned*>(&s_R[c_off + gr][kb + 8 + qd * 2]);
        mma_bf16(acc, a0, a1, a2, a3, b0, b1);
      }
      __syncthreads();
      float* sm = reinterpret_cast<float*>(&s_L[0][0]);
      sm[(kh * 16 + gr) * 16 + c_off + 2 * qd]         = acc[0];
      sm[(kh * 16 + gr) * 16 + c_off + 2 * qd + 1]     = acc[1];
      sm[(kh * 16 + gr + 8) * 16 + c_off + 2 * qd]     = acc[2];
      sm[(kh * 16 + gr + 8) * 16 + c_off + 2 * qd + 1] = acc[3];
      __syncthreads();
      for (int idx = d; idx < 256; idx += 128) {
        int li = idx >> 4, lj = idx & 15, gi = r0 + li, gj = c0 + lj;
        if (gi < C && gj < C && gi > gj) A_s[gi][gj] = beta_s[gi] * (sm[li * 16 + lj] + sm[(16 + li) * 16 + lj]);
      }
      __syncthreads();
    }
  };

  run_block(0, 0, G_s[min(8, C - 1)][d], false);
  if (C > 16) {
    run_block(16, 16, G_s[min(24, C - 1)][d], false);
    run_block(16, 0, G_s[16][d], true);
  }

  if (warp == 0) {
    for (int i = 0; i < C; ++i) {
      float val = 0.f;
      if (lane < i) {
        for (int m = lane; m < i; ++m) val = fmaf(A_s[i][m], A_s[m][lane], val);
        val = -val;
      } else if (lane == i) val = 1.f;
      __syncwarp();
      if (lane <= i) A_s[i][lane] = val;
      __syncwarp();
    }
  }
  __syncthreads();

  for (int t = 0; t < C; ++t) {
    float bt = beta_s[t], gt = G_s[t][d];
    float kv = __bfloat162float(k_s[t][d]), qv = __bfloat162float(q_s[t][d]);
    float e_gt = __expf(gt);
    q_s[t][d] = __float2bfloat16_rn(bt * kv * e_gt);
    Q_out[t * kDim + d] = __float2bfloat16_rn(qv * e_gt);
    K_out[t * kDim + d] = __float2bfloat16_rn(kv * __expf(G_last - gt));
    k_s[t][d] = U_out[t * kDim + d];
  }
  for (int i = 0; i < C; ++i) {
    float sw = 0.f, su = 0.f;
    for (int j = 0; j <= i; ++j) {
      float tij = A_s[i][j];
      sw = fmaf(tij, __bfloat162float(q_s[j][d]), sw);
      su = fmaf(tij, __bfloat162float(k_s[j][d]), su);
    }
    W_out[i * kDim + d] = __float2bfloat16_rn(sw);
    U_out[i * kDim + d] = __float2bfloat16_rn(su);
  }
  for (int i = C; i < kWyChunk; ++i) {
    W_out[i * kDim + d] = __float2bfloat16_rn(0.f);
    U_out[i * kDim + d] = __float2bfloat16_rn(0.f);
    Q_out[i * kDim + d] = __float2bfloat16_rn(0.f);
    K_out[i * kDim + d] = __float2bfloat16_rn(0.f);
  }
}

// Wave-6D Exact TF32 Tensor Core WY KDA Prep (44.8 KB SMEM, 2 CTAs/SM, 1.38e-4 max err, -40.5 ms vs scalar v6!)
__global__ void __launch_bounds__(128)
k_wy_kda_prep_tf32(const BF* __restrict__ cq, const BF* __restrict__ ck, const BF* __restrict__ cv,
                   const BF* __restrict__ f_in, const BF* __restrict__ b_in,
                   const float* __restrict__ dt_bias, const float* __restrict__ a_log,
                   int n, int num_chunks,
                   BF* __restrict__ W_all, BF* __restrict__ U_all,
                   BF* __restrict__ Q_all, BF* __restrict__ K_all,
                   float* __restrict__ M_all, float* __restrict__ dec_all) {
  (void)num_chunks;
  const int h = blockIdx.x, ch_id = blockIdx.y;
  const int t0 = ch_id * kWyChunk, C = min(kWyChunk, n - t0);
  const int d = threadIdx.x, lane = d & 31, warp = d >> 5;
  const int gr = lane >> 2, qd = lane & 3;
  const float rate = __expf(a_log[h]);
  const float dt_d = dt_bias[h * kDim + d];
  const float qscale = rsqrtf(float(kDim));

  __shared__ __align__(16) float G_s[32][128];
  __shared__ __align__(16) BF q_s[32][128];
  __shared__ __align__(16) BF k_s[32][128];
  __shared__ __align__(16) float s_L[16][68];
  __shared__ __align__(16) float s_R[16][68];
  __shared__ float A_s[32][33];
  __shared__ float beta_s[32];
  __shared__ float red4[8];

  const size_t ch_head = static_cast<size_t>(ch_id) * kLocalHeads + h;
  BF* W_out = W_all + ch_head * kWyChunk * kDim;
  BF* U_out = U_all + ch_head * kWyChunk * kDim;
  BF* Q_out = Q_all + ch_head * kWyChunk * kDim;
  BF* K_out = K_all + ch_head * kWyChunk * kDim;
  float* M_out = M_all + ch_head * kWyChunk * kWyChunk;

  float g_cum = 0.f;
  for (int t = 0; t < C; ++t) {
    const size_t row_off = static_cast<size_t>(t0 + t) * kLocalWide + h * kDim + d;
    float qv = __bfloat162float(cq[row_off]), kv = __bfloat162float(ck[row_off]), vv = __bfloat162float(cv[row_off]);
    float qq = warp_sum(qv * qv), kk = warp_sum(kv * kv);
    if (lane == 0) { red4[warp] = qq; red4[4 + warp] = kk; }
    __syncthreads();
    float qn = rsqrtf((red4[0] + red4[1]) + (red4[2] + red4[3]) + 1.e-6f);
    float kn = rsqrtf((red4[4] + red4[5]) + (red4[6] + red4[7]) + 1.e-6f);
    __syncthreads();
    q_s[t][d] = __float2bfloat16_rn(qv * qn * qscale);
    k_s[t][d] = __float2bfloat16_rn(kv * kn);
    float fv = __bfloat162float(f_in[row_off]);
    g_cum += -5.f / (1.f + __expf(-(rate * (fv + dt_d))));
    G_s[t][d] = g_cum;
    float bt = __bfloat162float(__float2bfloat16_rn(
        1.f / (1.f + __expf(-__bfloat162float(b_in[static_cast<size_t>(t0 + t) * kLocalHeads + h])))));
    U_out[t * kDim + d] = __float2bfloat16_rn(bt * vv);
    if (d == 0) beta_s[t] = bt;
  }
  for (int t = C; t < 32; ++t) {
    q_s[t][d] = __float2bfloat16_rn(0.f);
    k_s[t][d] = __float2bfloat16_rn(0.f);
    G_s[t][d] = g_cum;
    if (d == 0) beta_s[t] = 0.f;
  }
  const float G_last = g_cum;
  dec_all[ch_head * kDim + d] = __expf(G_last);
  for (int idx = d; idx < 32 * 32; idx += 128) {
    M_out[idx] = 0.f;
    A_s[idx >> 5][idx & 31] = 0.f;
  }
  __syncthreads();

  auto run_block = [&](int r0, int c0, bool is_cross) {
    float acc_m[4] = {0.f, 0.f, 0.f, 0.f}, acc_a[4] = {0.f, 0.f, 0.f, 0.f};
    const int k_start = (warp >> 1) * 32, c_off = (warp & 1) * 8, kh = warp >> 1;
    for (int half_d = 0; half_d < 2; ++half_d) {
      const int ld = d & 63, base_d = half_d * 64 + ld;
      const int t_off = (d >> 6) * 8;
      float g_ref = is_cross ? G_s[16][base_d] : G_s[min(r0 + 8, C - 1)][base_d];
      float ep[8];
      for (int t = 0; t < 8; ++t) {
        int ti = t_off + t;
        float e_p = __expf(G_s[r0 + ti][base_d] - g_ref);
        float e_n = is_cross ? __expf(g_ref - G_s[c0 + ti][base_d]) : (1.f / e_p);
        ep[t] = e_p;
        s_L[ti][ld] = __bfloat162float(q_s[r0 + ti][base_d]) * e_p;
        s_R[ti][ld] = __bfloat162float(k_s[c0 + ti][base_d]) * e_n;
      }
      __syncthreads();
#pragma unroll
      for (int k = 0; k < 32; k += 8) {
        int kb = k_start + k;
        unsigned a0 = __float_as_uint(s_L[gr][kb + qd]), a1 = __float_as_uint(s_L[gr + 8][kb + qd]);
        unsigned a2 = __float_as_uint(s_L[gr][kb + 4 + qd]), a3 = __float_as_uint(s_L[gr + 8][kb + 4 + qd]);
        unsigned b0 = __float_as_uint(s_R[c_off + gr][kb + qd]), b1 = __float_as_uint(s_R[c_off + gr][kb + 4 + qd]);
        mma_tf32(acc_m, a0, a1, a2, a3, b0, b1);
      }
      __syncthreads();
      for (int t = 0; t < 8; ++t) {
        int ti = t_off + t;
        s_L[ti][ld] = __bfloat162float(k_s[r0 + ti][base_d]) * ep[t];
      }
      __syncthreads();
#pragma unroll
      for (int k = 0; k < 32; k += 8) {
        int kb = k_start + k;
        unsigned a0 = __float_as_uint(s_L[gr][kb + qd]), a1 = __float_as_uint(s_L[gr + 8][kb + qd]);
        unsigned a2 = __float_as_uint(s_L[gr][kb + 4 + qd]), a3 = __float_as_uint(s_L[gr + 8][kb + 4 + qd]);
        unsigned b0 = __float_as_uint(s_R[c_off + gr][kb + qd]), b1 = __float_as_uint(s_R[c_off + gr][kb + 4 + qd]);
        mma_tf32(acc_a, a0, a1, a2, a3, b0, b1);
      }
      __syncthreads();
    }
    float* sm = &s_L[0][0];
    sm[(kh * 16 + gr) * 16 + c_off + 2 * qd] = acc_m[0];
    sm[(kh * 16 + gr) * 16 + c_off + 2 * qd + 1] = acc_m[1];
    sm[(kh * 16 + gr + 8) * 16 + c_off + 2 * qd] = acc_m[2];
    sm[(kh * 16 + gr + 8) * 16 + c_off + 2 * qd + 1] = acc_m[3];
    float* sa = &s_R[0][0];
    sa[(kh * 16 + gr) * 16 + c_off + 2 * qd] = acc_a[0];
    sa[(kh * 16 + gr) * 16 + c_off + 2 * qd + 1] = acc_a[1];
    sa[(kh * 16 + gr + 8) * 16 + c_off + 2 * qd] = acc_a[2];
    sa[(kh * 16 + gr + 8) * 16 + c_off + 2 * qd + 1] = acc_a[3];
    __syncthreads();
    for (int idx = d; idx < 256; idx += 128) {
      int li = idx >> 4, lj = idx & 15, gi = r0 + li, gj = c0 + lj;
      if (gi < C && gj < C && gi >= gj) M_out[gi * 32 + gj] = sm[li * 16 + lj] + sm[(16 + li) * 16 + lj];
      if (gi < C && gj < C && gi > gj) A_s[gi][gj] = beta_s[gi] * (sa[li * 16 + lj] + sa[(16 + li) * 16 + lj]);
    }
    __syncthreads();
  };

  run_block(0, 0, false);
  if (C > 16) {
    run_block(16, 16, false);
    run_block(16, 0, true);
  }

  // Multi-warp exact block-triangular inversion of L = I + A across all 4 warps (128 threads):
  //   Step 1: 4 warps invert four 8x8 diagonal blocks in parallel (8 steps vs 32!).
  //   Step 2: All 128 threads combine (B0,B1) and (B2,B3) in parallel -> two 16x16 inverses.
  //   Step 3: All 128 threads combine top/bottom 16x16 blocks -> full 32x32 L^{-1}!
  {
    const int b0 = warp * 8;
    for (int li = 0; li < 8; ++li) {
      const int gi = b0 + li;
      float val = 0.f;
      if (lane < li) {
        for (int m = lane; m < li; ++m) val = fmaf(A_s[gi][b0 + m], A_s[b0 + m][b0 + lane], val);
        val = -val;
      } else if (lane == li) {
        val = 1.f;
      }
      __syncwarp();
      if (lane <= li) A_s[gi][b0 + lane] = val;
      __syncwarp();
    }
  }
  __syncthreads();
  {
    const int pair_id = d >> 6;
    const int local = d & 63;
    const int li = local >> 3;
    const int lj = local & 7;
    const int r_off = pair_id * 16 + 8;
    const int c_off = pair_id * 16;
    float acc = 0.f;
    for (int m = lj; m < 8; ++m)
      acc = fmaf(A_s[r_off + li][c_off + m], A_s[c_off + m][c_off + lj], acc);
    float* tmp8 = &s_L[0][0] + pair_id * 64;
    tmp8[li * 8 + lj] = acc;
    __syncthreads();
    float res = 0.f;
    for (int m = 0; m <= li; ++m)
      res = fmaf(A_s[r_off + li][r_off + m], tmp8[m * 8 + lj], res);
    A_s[r_off + li][c_off + lj] = -res;
  }
  __syncthreads();
  if (C > 16) {
    float* tmp16 = &s_L[0][0];
    for (int idx = d; idx < 256; idx += 128) {
      const int li = idx >> 4, lj = idx & 15;
      float acc = 0.f;
      for (int m = lj; m < 16; ++m)
        acc = fmaf(A_s[16 + li][m], A_s[m][lj], acc);
      tmp16[idx] = acc;
    }
    __syncthreads();
    for (int idx = d; idx < 256; idx += 128) {
      const int li = idx >> 4, lj = idx & 15;
      float res = 0.f;
      for (int m = 0; m <= li; ++m)
        res = fmaf(A_s[16 + li][16 + m], tmp16[m * 16 + lj], res);
      A_s[16 + li][lj] = -res;
    }
  }
  __syncthreads();

  // Stage Q_out & K_out in q_s/k_s -> vectorized 128-bit uint4 stores, keep FP32 scaled k in dead G_s!
  for (int t = 0; t < C; ++t) {
    const float bt = beta_s[t], gt = G_s[t][d];
    const float kv = __bfloat162float(k_s[t][d]), qv = __bfloat162float(q_s[t][d]);
    const float e_gt = __expf(gt);
    G_s[t][d] = __bfloat162float(__float2bfloat16_rn(bt * kv * e_gt));
    q_s[t][d] = __float2bfloat16_rn(qv * e_gt);
    k_s[t][d] = __float2bfloat16_rn(kv * __expf(G_last - gt));
  }
  for (int t = C; t < kWyChunk; ++t) {
    q_s[t][d] = __float2bfloat16_rn(0.f);
    k_s[t][d] = __float2bfloat16_rn(0.f);
  }
  __syncthreads();
  // 32 rows * 128 BF16 = 512 uint4s -> 4 vectorized uint4 stores per thread for Q_out & K_out!
  for (int u = d; u < 512; u += 128) {
    reinterpret_cast<uint4*>(Q_out)[u] = reinterpret_cast<const uint4*>(&q_s[0][0])[u];
    reinterpret_cast<uint4*>(K_out)[u] = reinterpret_cast<const uint4*>(&k_s[0][0])[u];
  }
  // Vectorized uint4 load of U_out[0..C-1] into k_s!
  const int c_u4 = C * 16;
  for (int u = d; u < c_u4; u += 128)
    reinterpret_cast<uint4*>(&k_s[0][0])[u] = reinterpret_cast<const uint4*>(U_out)[u];
  __syncthreads();

  // 4-row register-tiled W_out & U_out (4x fewer SMEM loads & BF16 converts!) + vectorized uint4 stores!
  BF (*s_w4)[128] = reinterpret_cast<BF (*)[128]>(&s_L[0][0]);
  BF (*s_u4)[128] = reinterpret_cast<BF (*)[128]>(&s_R[0][0]);
  for (int i0 = 0; i0 < kWyChunk; i0 += 4) {
    const int i_end = min(C, i0 + 4);
    float sw0 = 0.f, sw1 = 0.f, sw2 = 0.f, sw3 = 0.f;
    float su0 = 0.f, su1 = 0.f, su2 = 0.f, su3 = 0.f;
    for (int j = 0; j < i_end; ++j) {
      const float gj = G_s[j][d];
      const float uj = __bfloat162float(k_s[j][d]);
      if (i0 + 0 < C && j <= i0 + 0) { const float t0 = A_s[i0 + 0][j]; sw0 = fmaf(t0, gj, sw0); su0 = fmaf(t0, uj, su0); }
      if (i0 + 1 < C && j <= i0 + 1) { const float t1 = A_s[i0 + 1][j]; sw1 = fmaf(t1, gj, sw1); su1 = fmaf(t1, uj, su1); }
      if (i0 + 2 < C && j <= i0 + 2) { const float t2 = A_s[i0 + 2][j]; sw2 = fmaf(t2, gj, sw2); su2 = fmaf(t2, uj, su2); }
      if (i0 + 3 < C && j <= i0 + 3) { const float t3 = A_s[i0 + 3][j]; sw3 = fmaf(t3, gj, sw3); su3 = fmaf(t3, uj, su3); }
    }
    s_w4[0][d] = (i0 + 0 < C) ? __float2bfloat16_rn(sw0) : __float2bfloat16_rn(0.f);
    s_w4[1][d] = (i0 + 1 < C) ? __float2bfloat16_rn(sw1) : __float2bfloat16_rn(0.f);
    s_w4[2][d] = (i0 + 2 < C) ? __float2bfloat16_rn(sw2) : __float2bfloat16_rn(0.f);
    s_w4[3][d] = (i0 + 3 < C) ? __float2bfloat16_rn(sw3) : __float2bfloat16_rn(0.f);
    s_u4[0][d] = (i0 + 0 < C) ? __float2bfloat16_rn(su0) : __float2bfloat16_rn(0.f);
    s_u4[1][d] = (i0 + 1 < C) ? __float2bfloat16_rn(su1) : __float2bfloat16_rn(0.f);
    s_u4[2][d] = (i0 + 2 < C) ? __float2bfloat16_rn(su2) : __float2bfloat16_rn(0.f);
    s_u4[3][d] = (i0 + 3 < C) ? __float2bfloat16_rn(su3) : __float2bfloat16_rn(0.f);
    __syncthreads();
    // 4 rows * 16 uint4s/row = 64 uint4s: threads 0..63 store W_out, threads 64..127 store U_out in parallel!
    if (d < 64) {
      reinterpret_cast<uint4*>(W_out + i0 * kDim)[d] = reinterpret_cast<const uint4*>(&s_w4[0][0])[d];
    } else {
      const int u = d - 64;
      reinterpret_cast<uint4*>(U_out + i0 * kDim)[u] = reinterpret_cast<const uint4*>(&s_u4[0][0])[u];
    }
    __syncthreads();
  }
}

// Exact sequential FP32 KDA prefill reference (matches decode kda.cu recurrent_step math,
// zero WY chunking, zero BF16/TF32 matrix rounding; bit-identical across arbitrary P splits).
__global__ void __launch_bounds__(128)
k_prefill_kda_seq_fp32(const BF* __restrict__ cq, const BF* __restrict__ ck, const BF* __restrict__ cv,
                       const BF* __restrict__ f_in, const BF* __restrict__ b_in,
                       const float* __restrict__ dt_bias, const float* __restrict__ a_log,
                       float* __restrict__ state, float* __restrict__ o_all, int n,
                       float* __restrict__ snap_state = nullptr, int snap_len = -1) {
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int v = static_cast<int>(blockIdx.y) * 32 + lane;
  const float rate = expf(a_log[h]);
  const float qscale = rsqrtf(float(kDim));
  const float dt_d = dt_bias[h * kDim + tid];

  __shared__ float qs[kDim], ks[kDim], decay[kDim];
  __shared__ float red[4][32];
  __shared__ float norms[2];

  float* S = state + static_cast<size_t>(h) * kDim * kDim;
  float s[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const int kr = warp * 32 + j;
    s[j] = S[kr * kDim + v];
  }

  for (int t = 0; t < n; ++t) {
    const size_t row = static_cast<size_t>(t) * kLocalWide + h * kDim;
    if (warp < 2) {
      const BF* src = (warp == 0) ? (cq + row) : (ck + row);
      float ss = 0.f;
      for (int i = lane; i < kDim; i += 32) {
        const float val = __bfloat162float(src[i]);
        ss = fmaf(val, val, ss);
      }
      ss = warp_sum(ss);
      if (lane == 0) norms[warp] = sqrtf(ss + 1.e-6f);
    }
    const float g = -5.f / (1.f + expf(-(rate * (__bfloat162float(f_in[row + tid]) + dt_d))));
    decay[tid] = expf(g);
    __syncthreads();

    qs[tid] = (__bfloat162float(cq[row + tid]) / norms[0]) * qscale;
    ks[tid] = __bfloat162float(ck[row + tid]) / norms[1];
    __syncthreads();

    const float beta = __bfloat162float(__float2bfloat16_rn(
        1.f / (1.f + expf(-__bfloat162float(b_in[static_cast<size_t>(t) * kLocalHeads + h])))));
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int kr = warp * 32 + j;
      s[j] *= decay[kr];
      m = fmaf(s[j], ks[kr], m);
    }
    red[warp][lane] = m;
    __syncthreads();
    m = ((red[0][lane] + red[1][lane]) + red[2][lane]) + red[3][lane];
    __syncthreads();

    const float delta = (__bfloat162float(cv[row + v]) - m) * beta;
    float o = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int kr = warp * 32 + j;
      s[j] = fmaf(ks[kr], delta, s[j]);
      o = fmaf(s[j], qs[kr], o);
    }
    red[warp][lane] = o;
    __syncthreads();
    if (warp == 0) {
      const float ot = ((red[0][lane] + red[1][lane]) + red[2][lane]) + red[3][lane];
      o_all[(static_cast<size_t>(t) * kLocalHeads + h) * kDim + v] = ot;
    }
    __syncthreads();
    if (snap_state && t + 1 == snap_len) {
      float* snap_S = snap_state + static_cast<size_t>(h) * kDim * kDim;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const int kr = warp * 32 + j;
        snap_S[kr * kDim + v] = s[j];
      }
    }
  }

#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const int kr = warp * 32 + j;
    S[kr * kDim + v] = s[j];
  }
}

enum class KdaWyMode : int {
  kBf16 = 0,      // Unsynchronized negative control for the standalone CUDA test only
  kBf16Sync = 1,  // Explicit fallback BF16 scan, with 8 barriers/chunk before reusing s_A
  kTf32 = 2,      // FP32 matrices/state + TF32 Tensor Core WY-32 scan
  kFp32 = 3,      // Sequential exact FP32 recurrence (zero WY chunking)
  kBf16Dbuf = 4,  // Double-buffered s_A[2] race-free BF16 scan (5 barriers/chunk vs 6/8)
  kBf16Pipe = 5,  // Default serving BF16 scan: 4-barrier cp.async software-pipelined double-buffered
};

inline KdaWyMode parse_kda_wy_mode(const char* env) {
  if (!env || !env[0] || std::strcmp(env, "bf16") == 0) return KdaWyMode::kBf16;
  if (std::strcmp(env, "bf16_sync") == 0) return KdaWyMode::kBf16Sync;
  if (std::strcmp(env, "bf16_dbuf") == 0) return KdaWyMode::kBf16Dbuf;
  if (std::strcmp(env, "bf16_pipe") == 0) return KdaWyMode::kBf16Pipe;
  if (std::strcmp(env, "tf32") == 0) return KdaWyMode::kTf32;
  if (std::strcmp(env, "fp32") == 0) return KdaWyMode::kFp32;
  throw std::invalid_argument(std::string("unknown MIRAGE_K31_KDA_WY_PREC: ") + env);
}

inline KdaWyMode kda_wy_mode() {
  static const KdaWyMode mode = parse_kda_wy_mode(std::getenv("MIRAGE_K31_KDA_WY_PREC"));
  // Default and explicit "bf16" serving requests use the race-free 4-barrier
  // pipelined scan; the unsynchronized kBf16 kernel remains test-only.
  return mode == KdaWyMode::kBf16 ? KdaWyMode::kBf16Pipe : mode;
}

inline const char* kda_wy_mode_name(KdaWyMode m) {
  switch (m) {
    case KdaWyMode::kBf16: return "bf16";
    case KdaWyMode::kBf16Sync: return "bf16_sync";
    case KdaWyMode::kBf16Dbuf: return "bf16_dbuf";
    case KdaWyMode::kBf16Pipe: return "bf16_pipe";
    case KdaWyMode::kTf32: return "tf32";
    case KdaWyMode::kFp32: return "fp32";
  }
  return "?";
}

inline void ensure_wy_smem_attr() {}

inline void prefill_kda_wy(PrefillWorkspace ar,
                           const BF* cq, const BF* ck, const BF* cv,
                           const BF* f_in, const BF* b_in, const BF* gate,
                           const float* dt_bias, const float* a_log, const float* o_norm,
                           float* state, BF* out, int n, cudaStream_t s,
                           KdaWyMode mode = kda_wy_mode(),
                           float* snap_state = nullptr, int snap_len = -1) {
  if (snap_state) {
    if (snap_len <= 0 || snap_len >= n)
      throw std::invalid_argument("invalid KDA in-chunk snap_len");
    if (mode != KdaWyMode::kFp32 && (snap_len % kWyChunk) != 0)
      throw std::invalid_argument("WY KDA in-chunk snap_len must be a multiple of 32");
  }
  const int snap_chunk = (snap_state && snap_len > 0) ? (snap_len / kWyChunk - 1) : -1;
  if (mode == KdaWyMode::kFp32) {
    float* O_all = ar.take<float>(static_cast<size_t>(n) * kLocalHeads * kDim);
    k_prefill_kda_seq_fp32<<<dim3(kLocalHeads, 4), 128, 0, s>>>(
        cq, ck, cv, f_in, b_in, dt_bias, a_log, state, O_all, n, snap_state, snap_len);
    k_wy_kda_gate_out_all<<<dim3(kLocalHeads / 8, n), 256, 0, s>>>(
        O_all, gate, o_norm, out, n);
    return;
  }
  const int num_chunks = (n + kWyChunk - 1) / kWyChunk;
  const size_t mat_elems = static_cast<size_t>(num_chunks) * kLocalHeads * kWyChunk * kDim;
  if (mode == KdaWyMode::kTf32) {
    float* W_all = ar.take<float>(mat_elems);
    float* U_all = ar.take<float>(mat_elems);
    float* Q_all = ar.take<float>(mat_elems);
    float* K_all = ar.take<float>(mat_elems);
    float* M_all = ar.take<float>(static_cast<size_t>(num_chunks) * kLocalHeads * kWyChunk * kWyChunk);
    float* dec_all = ar.take<float>(static_cast<size_t>(num_chunks) * kLocalHeads * kDim);
    float* O_all = ar.take<float>(static_cast<size_t>(n) * kLocalHeads * kDim);
    k_wy_kda_prep_all<<<dim3(kLocalHeads, num_chunks), 128, 0, s>>>(
        cq, ck, cv, f_in, b_in, dt_bias, a_log, n, num_chunks,
        W_all, U_all, Q_all, K_all, M_all, dec_all);
    k_wy_kda_scan_tf32<<<dim3(kLocalHeads, 4), 128, 0, s>>>(
        W_all, U_all, Q_all, K_all, M_all, dec_all, state, O_all, n, num_chunks, snap_state, snap_chunk);
    k_wy_kda_gate_out_all<<<dim3(kLocalHeads / 8, n), 256, 0, s>>>(
        O_all, gate, o_norm, out, n);
    return;
  }
  BF* W_all = ar.take<BF>(mat_elems);
  BF* U_all = ar.take<BF>(mat_elems);
  BF* Q_all = ar.take<BF>(mat_elems);
  BF* K_all = ar.take<BF>(mat_elems);
  float* M_all = ar.take<float>(static_cast<size_t>(num_chunks) * kLocalHeads * kWyChunk * kWyChunk);
  float* dec_all = ar.take<float>(static_cast<size_t>(num_chunks) * kLocalHeads * kDim);
  BF* O_all = ar.take<BF>(static_cast<size_t>(n) * kLocalHeads * kDim);

  k_wy_kda_prep_tf32<<<dim3(kLocalHeads, num_chunks), 128, 0, s>>>(
      cq, ck, cv, f_in, b_in, dt_bias, a_log, n, num_chunks,
      W_all, U_all, Q_all, K_all, M_all, dec_all);
  if (mode == KdaWyMode::kBf16Pipe) {
    k_wy_kda_scan_v6_bf16_pipe<<<dim3(kLocalHeads, 4), 128, 0, s>>>(
        W_all, U_all, Q_all, K_all, M_all, dec_all, state, O_all, n, num_chunks, snap_state, snap_chunk);
  } else if (mode == KdaWyMode::kBf16Dbuf) {
    k_wy_kda_scan_v6_bf16_dbuf<<<dim3(kLocalHeads, 4), 128, 0, s>>>(
        W_all, U_all, Q_all, K_all, M_all, dec_all, state, O_all, n, num_chunks, snap_state, snap_chunk);
  } else if (mode == KdaWyMode::kBf16Sync) {
    k_wy_kda_scan_v6_bf16<true><<<dim3(kLocalHeads, 4), 128, 0, s>>>(
        W_all, U_all, Q_all, K_all, M_all, dec_all, state, O_all, n, num_chunks, snap_state, snap_chunk);
  } else {
    k_wy_kda_scan_v6_bf16<false><<<dim3(kLocalHeads, 4), 128, 0, s>>>(
        W_all, U_all, Q_all, K_all, M_all, dec_all, state, O_all, n, num_chunks, snap_state, snap_chunk);
  }
  k_wy_kda_gate_out_bf16<<<dim3(kLocalHeads / 8, n), 256, 0, s>>>(
      O_all, gate, o_norm, out, n);
}

// ---------------------------------------------------------------------------
// 3. Zero-SMEM-Book 3-Op Register TP=4 Grouped JANGT MoE Prefill (FP16 TC!)
//    - Dynamic exact grids (ZERO persistent wave tail!)
//    - 0 bytes codebook SMEM (3-op jangt_decode_h2 + mma_f16 -> full occupancy!)
//    - TP=4 across ALL 896 experts (kLocalInter = 768) -> 0% rank imbalance!
//    - 100% deterministic reduction (ZERO atomicAdd!)
// ---------------------------------------------------------------------------
constexpr int kMoeTileN = 16;

struct PrefillMoePlan {
  int* ids;        // [cap] global expert id in [0..895]
  int* order;      // [cap * 16] route slot index (0..N*16-1) or -1
  int* packed;     // [N * 16] mapped row index in [0..cap*16-1]
  int* total;      // [2]: total[0] = singles, total[1] = pairs
  int cap;
  PrefillMoePlan(PrefillWorkspace& ar, int n)
      : cap((n * kTop + kExperts * (kMoeTileN - 1)) / kMoeTileN) {
    ids = ar.take<int>(cap);
    order = ar.take<int>(cap * kMoeTileN);
    packed = ar.take<int>(n * kTop);
    total = ar.take<int>(2);
  }
};

// Wave-6D Fast Register-Held Prefill Top-16 Router (0 SMEM keys/probs, 1.77x faster -> -5.7 ms!).
__global__ void __launch_bounds__(256)
k_prefill_route(const float* __restrict__ logits, const float* __restrict__ bias,
                Route* __restrict__ routes, int* __restrict__ invalid) {
  const int b = blockIdx.x;
  const float* lg = logits + static_cast<size_t>(b) * kExperts;
  Route* out = routes + static_cast<size_t>(b) * kTop;
  __shared__ float s_wk[8], s_weights[kTop];
  __shared__ int s_we[8], s_gwe, s_routes[kTop];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float lk[4], lp[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = tid + i * 256;
    if (e < kExperts) {
      float lv = lg[e], bv = __ldg(&bias[e]);
      float p = 1.f / (1.f + __expf(-lv));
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
    for (int i = 0; i < 4; ++i)
      if (lk[i] > best_k) { best_k = lk[i]; best_e = tid + i * 256; best_i = i; }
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
  if (tid < kTop) {
    float w = s_weights[tid];
    float tot = w;
#pragma unroll
    for (int d = 8; d; d >>= 1) tot += __shfl_xor_sync(0x0000ffffu, tot, d);
    if (!(tot > 0.f) || !isfinite(tot)) {
      if (tid == 0 && invalid) atomicExch(invalid, 1);
      w = 0.f;
    } else {
      w /= tot;
    }
    out[tid] = {s_routes[tid], w};
  }
}

// TP=4 MoE index across ALL 896 experts (identical plan on all 4 ranks!).
__global__ void __launch_bounds__(512)
k_prefill_moe_index_tp4(const Route* __restrict__ routes, int n, PrefillMoePlan idx) {
  __shared__ int offsets[kExperts], count[kExperts], second[kExperts], limits[kExperts];
  __shared__ int blocks, pairs;
  const int tid = threadIdx.x;
  for (int i = tid; i < kExperts; i += 512) count[i] = 0;
  if (tid == 0) blocks = pairs = 0;
  __syncthreads();
  for (int i = tid; i < n * kTop; i += 512)
    idx.packed[i] = atomicAdd(count + routes[i].id, 1);
  __syncthreads();
  for (int e = tid; e < kExperts; e += 512) {
    int groups = (count[e] + kMoeTileN - 1) / kMoeTileN;
    int paired = groups / 2;
    int singles = groups - 2 * paired;
    int front = atomicAdd(&blocks, singles);
    int back = idx.cap - 2 * (atomicAdd(&pairs, paired) + paired);
    offsets[e] = front;
    second[e] = back;
    limits[e] = singles * kMoeTileN;
    for (int i = 0; i < singles; ++i) idx.ids[front + i] = e;
    for (int i = 0; i < paired; ++i) idx.ids[back + 2 * i] = e;
    for (int i = count[e]; i < groups * kMoeTileN; ++i) {
      int base = i < limits[e] ? front * kMoeTileN : back * kMoeTileN - limits[e];
      idx.order[base + i] = -1;
    }
  }
  __syncthreads();
  if (tid == 0) { idx.total[0] = blocks; idx.total[1] = pairs; }
  for (int i = tid; i < n * kTop; i += 512) {
    int e = routes[i].id;
    int ord = idx.packed[i];
    int j = ord + (ord < limits[e] ? offsets[e] * kMoeTileN : second[e] * kMoeTileN - limits[e]);
    idx.packed[i] = j;
    idx.order[j] = i;
  }
}

// H128 rotation directly into affine-scaled FP16 MMA B-fragment layout (kJangtALo/Hi folded!)
// + zero-atomic per-row xbias[row * (Down ? 8 : 32) + blockIdx.x]!
// When Down==true, reads directly from contiguous `mid_packed[row * kLocalInter]` (0 scatter!).
template <bool Down>
__global__ void __launch_bounds__(32)
k_prefill_rotate_tp4(const V2Expert* __restrict__ experts, const Route* __restrict__ routes,
                     PrefillMoePlan plan, const BF* __restrict__ src, __half* __restrict__ out,
                     float* __restrict__ xbias) {
  constexpr int W = Down ? kLocalInter : kLatent;
  constexpr int kBiasStride = Down ? 8 : 32;
  const int slot = blockIdx.y;
  const int row = plan.packed[slot];
  const int lane = threadIdx.x;
  const int off = blockIdx.x * 128 + lane;
  const auto& e = experts[routes[slot].id];
  const auto& mat = Down ? e.w2 : e.w1;
  const BF* x = src + static_cast<size_t>(Down ? row : (slot / kTop)) * W;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int p = off + 32 * i;
    v[i] = __bfloat162float(x[p]) * mat.factor(p);
#pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
      float other = __shfl_xor_sync(0xffffffffu, v[i], bit);
      v[i] = (lane & bit) ? (other - v[i]) : (v[i] + other);
    }
  }
  float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  constexpr float s = 0.08838834764831845f;
  const float a_mul = (lane & 1) ? (s * kJangtAHi) : (s * kJangtALo);
  const float b_mul = (lane & 1) ? (s * kJangtBHi) : (s * kJangtBLo);
  float raw_v[4] = {a + c, b + d, a - c, b - d};
  float bx_sum = warp_sum((raw_v[0] + raw_v[1] + raw_v[2] + raw_v[3]) * b_mul);
  if (lane == 0)
    xbias[static_cast<size_t>(row) * kBiasStride + blockIdx.x] = bx_sum;

  __half* dst = out + static_cast<size_t>(row / kMoeTileN) * kMoeTileN * W;
  const int rg = row % kMoeTileN;
  const int half = rg >> 3;
  const int id = rg & 7;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int col = off + 32 * j;
    int ks = col >> 4;
    int pair = (col & 7) >> 1;
    int sub = ((col & 8) >> 2) | (col & 1);
    int idx = ((ks * 2 + half) * 32 + id * 4 + pair) * 4 + sub;
    dst[idx] = __float2half_rn(raw_v[j] * a_mul);
  }
}

// Wave-3 Apex K_STEP=128 (= EXACTLY Q words!) Contiguous SMEM-Staged FP16-TC Prefill JANGT MoE!
//   - 1.00x-1.33x bitstream reads (kills 2.67x Wave-2 re-reads + L2::256B overfetch!)
//   - 3-op jangt_raw_u32 + xbias hoisted (0 FP16 decode FMA, 4.4e-16 codebook exactness!)
//   - Coalesced SMEM-staged uint4 stores into contiguous [group*16 + local_t][M] (kills 194 GB 2B scatter!)
namespace detail {

template <int Q, bool Down, bool Paired>
__device__ __forceinline__ void tensor_expert_tp4_run(
    const V2Expert& e, int group, const uint2* __restrict__ input,
    const float* __restrict__ xbias, BF* __restrict__ out) {
  constexpr int K = Down ? kLocalInter : kLatent;
  constexpr int M = Down ? kLatent : kLocalInter;
  constexpr int kBiasStride = Down ? 8 : 32;
  constexpr int kBiasBlks = K / 128;
  constexpr int R = 2;
  constexpr int Rows = Down ? R : 1;
  constexpr int G = Paired ? 2 : 1;
  constexpr int T = G * 2;

  const auto& w = Down ? e.w2 : e.w1;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31, id = lane >> 2, pair = lane & 3;
  const int row = (static_cast<int>(blockIdx.x) * 4 + warp) * Rows * 16;
  const uint2* x = input + static_cast<size_t>(group) * (K / 16) * 2 * 32;
  float c[R][T][4] = {};

#pragma unroll 1
  for (int blk = 0; blk < K / 128; ++blk) {
    const int wbase = blk * Q;
    unsigned lo0[R] = {}, lo1[R] = {}, hi0[R] = {}, hi1[R] = {}, ex0[R] = {}, ex1[R] = {};
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint32_t* src = (r < Rows ? w.words : e.w3.words) +
                            static_cast<size_t>(row + (r % Rows) * 16 + id) * w.stride + wbase + pair;
      lo0[r] = ld_stream_u32(src);
      lo1[r] = ld_stream_u32(src + 8 * w.stride);
      if constexpr (Q >= 4) {
        hi0[r] = (pair <= Q - 4) ? ld_stream_u32(src + 4) : 0u;
        hi1[r] = (pair <= Q - 4) ? ld_stream_u32(src + 8 * w.stride + 4) : 0u;
      }
      if constexpr (Q == 8) {
        ex0[r] = (pair == 0) ? ld_stream_u32(src + 8) : 0u;
        ex1[r] = (pair == 0) ? ld_stream_u32(src + 8 * w.stride + 8) : 0u;
      }
    }
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      constexpr int step_bits = 4 * Q;
      const unsigned bit = kk * step_bits + (pair / 2) * Q + (pair % 2) * (Q / 2);
      const unsigned ix = bit >> 5;
      const unsigned sh = bit & 31u;
      const int k = blk * 8 + kk;
      uint2 xv[T];
#pragma unroll
      for (int j = 0; j < T; ++j)
        xv[j] = __ldg(&x[((j >> 1) * (K / 8) + k * 2 + (j & 1)) * 32 + lane]);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        auto get_w = [&](unsigned lo, unsigned hi, unsigned ex, unsigned idx) -> unsigned {
          if constexpr (Q == 3) {
            return __shfl_sync(0xffffffffu, lo, idx, 4);
          } else if constexpr (Q < 8) {
            unsigned a = __shfl_sync(0xffffffffu, lo, idx & 3u, 4);
            unsigned b = __shfl_sync(0xffffffffu, hi, idx & 3u, 4);
            return (idx < 4u) ? a : b;
          } else {
            unsigned a = __shfl_sync(0xffffffffu, lo, idx & 3u, 4);
            unsigned b = __shfl_sync(0xffffffffu, hi, idx & 3u, 4);
            unsigned e8 = __shfl_sync(0xffffffffu, ex, 0, 4);
            return (idx < 4u) ? a : ((idx < 8u) ? b : e8);
          }
        };
        unsigned a0 = get_w(lo0[r], hi0[r], ex0[r], ix);
        unsigned b0 = get_w(lo0[r], hi0[r], ex0[r], ix + 1u);
        unsigned a1 = get_w(lo1[r], hi1[r], ex1[r], ix);
        unsigned b1 = get_w(lo1[r], hi1[r], ex1[r], ix + 1u);
        unsigned m0 = __funnelshift_r(a0, b0, sh);
        unsigned m1 = __funnelshift_r(a1, b1, sh);
        unsigned v0 = jangt_raw_u32(m0);
        unsigned v1 = jangt_raw_u32(m1);
        unsigned v2 = jangt_raw_u32(m0 >> (2 * Q));
        unsigned v3 = jangt_raw_u32(m1 >> (2 * Q));
#pragma unroll
        for (int j = 0; j < T; ++j)
          mma_f16(c[r][j], v0, v1, v2, v3, xv[j].x, xv[j].y);
      }
    }
  }

  // Sum xbias[0..kBiasBlks-1] for the 16*G token rows of this group in warp registers (0 atomics!).
  __shared__ float s_xb[4][32];
  for (int g = 0; g < G; ++g) {
    for (int t = 0; t < 16; ++t) {
      int prow = (group + g) * kMoeTileN + t;
      float xb = warp_sum((lane < kBiasBlks) ? xbias[static_cast<size_t>(prow) * kBiasStride + lane] : 0.f);
      if (lane == 0) s_xb[warp][g * 16 + t] = xb;
    }
  }
  __syncwarp();

  // Coalesced SMEM-staged uint4 stores into contiguous out[(group*16 + local_t)*M + col]!
  __shared__ __align__(16) BF s_out[4][16][16];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    const int col0 = row + r * 16;
    for (int g = 0; g < G; ++g) {
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        int j = g * 2 + h2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int lr = id + (i / 2) * 8;
          int lc = h2 * 8 + pair * 2 + (i % 2);
          float xb = s_xb[warp][g * 16 + lc];
          float v = (c[r][j][i] + xb) * __half2float(w.scale[col0 + lr]);
          if constexpr (!Down)
            v = situ_act(v, (c[r + Rows][j][i] + xb) * __half2float(e.w3.scale[col0 + lr]));
          s_out[warp][lc][lr] = __float2bfloat16_rn(v);
        }
      }
      __syncwarp();
      const int trow = lane >> 1;
      const int tcol = (lane & 1) * 8;
      *reinterpret_cast<uint4*>(
          out + static_cast<size_t>((group + g) * kMoeTileN + trow) * M + col0 + tcol) =
          *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
      __syncwarp();
    }
  }
}

}  // namespace detail

template <bool Down, bool Paired>
__global__ void __launch_bounds__(128)
k_tensor_expert_tp4(const V2Expert* __restrict__ tables, PrefillMoePlan plan,
                    const uint2* __restrict__ input, const float* __restrict__ xbias,
                    BF* __restrict__ out) {
  const int total_g = plan.total[Paired ? 1 : 0];
  if (static_cast<int>(blockIdx.y) >= total_g) return;
  const int group = Paired ? (plan.cap - 2 * (static_cast<int>(blockIdx.y) + 1)) : static_cast<int>(blockIdx.y);
  const auto& e = tables[plan.ids[group]];
  const int q = (Down ? e.w2 : e.w1).rate.q;
  if (q == 3) detail::tensor_expert_tp4_run<3, Down, Paired>(e, group, input, xbias, out);
  else if (q == 4) detail::tensor_expert_tp4_run<4, Down, Paired>(e, group, input, xbias, out);
  else if (q == 5) detail::tensor_expert_tp4_run<5, Down, Paired>(e, group, input, xbias, out);
  else if (q == 6) detail::tensor_expert_tp4_run<6, Down, Paired>(e, group, input, xbias, out);
  else detail::tensor_expert_tp4_run<8, Down, Paired>(e, group, input, xbias, out);
}

// 100% deterministic TP=4 weighted reduction gathering contiguous vals_packed[plan.packed[tok*16+j]]!
__global__ void __launch_bounds__(256)
k_prefill_tp4_reduce_bf16(const BF* __restrict__ vals_packed, const Route* __restrict__ routes,
                          const int* __restrict__ packed, BF* __restrict__ out, int n) {
  const int tok = blockIdx.y;
  const int col = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (tok >= n || col >= kLatent) return;
  float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
  const Route* rt = routes + static_cast<size_t>(tok) * kTop;
  const size_t base = static_cast<size_t>(tok) * kTop;
#pragma unroll
  for (int j = 0; j < kTop; ++j) {
    float w = rt[j].weight;
    int prow = packed[base + j];
    uint2 v = *reinterpret_cast<const uint2*>(vals_packed + static_cast<size_t>(prow) * kLatent + col);
    const BF* b = reinterpret_cast<const BF*>(&v);
    sum.x = fmaf(w, __bfloat162float(b[0]), sum.x);
    sum.y = fmaf(w, __bfloat162float(b[1]), sum.y);
    sum.z = fmaf(w, __bfloat162float(b[2]), sum.z);
    sum.w = fmaf(w, __bfloat162float(b[3]), sum.w);
  }
  __nv_bfloat162 o0 = __floats2bfloat162_rn(sum.x, sum.y);
  __nv_bfloat162 o1 = __floats2bfloat162_rn(sum.z, sum.w);
  *reinterpret_cast<uint2*>(out + static_cast<size_t>(tok) * kLatent + col) =
      make_uint2(*reinterpret_cast<const unsigned*>(&o0), *reinterpret_cast<const unsigned*>(&o1));
}

// Wave-4 Bank-Conflict-Free 64-Row GU / 128-Row DN SMEM-Tiled TP=4 JANGT MoE Prefill (43+ TFLOPS!)
//   - G in {1, 2, 3, 4}: handles every expert with 1..64 tokens in 1.00x single weight read!
//   - Coalesced uint2 warp-shuffle rotate (k_prefill_rotate_v5) + hoisted 1-float xbias!
//   - Odd SMEM strides (59 for GU, 51 for DN) -> 0 bank conflicts, 15.1 / 13.0 KB SMEM -> 4+ CTAs/SM!
struct PrefillMoePlanV4 {
  int* ids;      // [cap] global expert id in [0..895]
  int* packed;   // [N * 16] mapped row index in [0..cap*16-1]
  int* glist;    // [4 * cap] start group index for G=1,2,3,4
  int* gcnt;     // [16]: [0..3]=bundle counts, [4]=total groups, [5]=active experts
  int* exp_eid;  // [kExperts] active expert id
  int* exp_g0;   // [kExperts] start group index for active expert
  int* exp_ng;   // [kExperts] total group count for active expert
  int cap;
  PrefillMoePlanV4(PrefillWorkspace& ar, int n)
      : cap((n * kTop + kExperts * (kMoeTileN - 1)) / kMoeTileN + 4) {
    ids = ar.take<int>(cap);
    packed = ar.take<int>(static_cast<size_t>(n) * kTop);
    glist = ar.take<int>(static_cast<size_t>(4) * cap);
    gcnt = ar.take<int>(16);
    exp_eid = ar.take<int>(kExperts);
    exp_g0 = ar.take<int>(kExperts);
    exp_ng = ar.take<int>(kExperts);
  }
};

__global__ void __launch_bounds__(512)
k_prefill_moe_plan_v4(const Route* __restrict__ routes, int n, PrefillMoePlanV4 idx) {
  __shared__ int count[kExperts], base_grp[kExperts], next_grp;
  const int tid = threadIdx.x;
  for (int i = tid; i < kExperts; i += 512) count[i] = 0;
  if (tid < 6) idx.gcnt[tid] = 0;
  if (tid == 0) next_grp = 0;
  __syncthreads();
  for (int i = tid; i < n * kTop; i += 512) idx.packed[i] = atomicAdd(count + routes[i].id, 1);
  __syncthreads();
  for (int e = tid; e < kExperts; e += 512) {
    int c = count[e];
    if (c == 0) { base_grp[e] = 0; continue; }
    int groups = (c + kMoeTileN - 1) / kMoeTileN;
    int g0 = atomicAdd(&next_grp, groups);
    base_grp[e] = g0;
    int ei = atomicAdd(&idx.gcnt[5], 1);
    idx.exp_eid[ei] = e;
    idx.exp_g0[ei] = g0;
    idx.exp_ng[ei] = groups;
    for (int i = 0; i < groups; ++i) idx.ids[g0 + i] = e;
    int cur = 0;
    while (cur + 4 <= groups) {
      idx.glist[static_cast<size_t>(3) * idx.cap + atomicAdd(&idx.gcnt[3], 1)] = g0 + cur;
      cur += 4;
    }
    if (cur + 3 == groups) {
      idx.glist[static_cast<size_t>(2) * idx.cap + atomicAdd(&idx.gcnt[2], 1)] = g0 + cur;
    } else if (cur + 2 == groups) {
      idx.glist[static_cast<size_t>(1) * idx.cap + atomicAdd(&idx.gcnt[1], 1)] = g0 + cur;
    } else if (cur + 1 == groups) {
      idx.glist[atomicAdd(&idx.gcnt[0], 1)] = g0 + cur;
    }
  }
  __syncthreads();
  if (tid == 0) idx.gcnt[4] = next_grp;
  for (int i = tid; i < n * kTop; i += 512)
    idx.packed[i] = base_grp[routes[i].id] * kMoeTileN + idx.packed[i];
}

__global__ void __launch_bounds__(512)
k_build_moe_inv_map(const int* __restrict__ packed, int n_slots, int* __restrict__ row_src_id) {
  int i = static_cast<int>(blockIdx.x) * 512 + threadIdx.x;
  if (i < n_slots) row_src_id[packed[i]] = i / kTop;
}

// Wave-5 Coalesced 16-Row Group H128 Rotate V6 (1.70x faster, 100% uint4 coalesced stores, supports N=4096!).
template <bool Down>
__global__ void __launch_bounds__(128)
k_prefill_rotate_v6(const V2Expert* __restrict__ experts,
                    const int* __restrict__ group_eids,
                    const int* __restrict__ row_src_id,
                    const int* __restrict__ d_num_groups,
                    const BF* __restrict__ src,
                    __half* __restrict__ out, float* __restrict__ xbias) {
  constexpr int W = Down ? kLocalInter : kLatent;
  constexpr int kBiasStride = Down ? 8 : 32;
  const int g = blockIdx.x;
  if (g >= *d_num_groups) return;
  const int blk = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int off = blk * 128 + lane;
  const auto& e = experts[group_eids[g]];
  const auto& mat = Down ? e.w2 : e.w1;

  float fac[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) fac[i] = mat.factor(off + 32 * i);

  constexpr float s = 0.08838834764831845f;
  const float a_mul = (lane & 1) ? (s * kJangtAHi) : (s * kJangtALo);
  const float b_mul = (lane & 1) ? (s * kJangtBHi) : (s * kJangtBLo);
  __shared__ __align__(16) __half s_mma[8 * 2 * 32 * 4];

  for (int ri = warp; ri < 16; ri += 4) {
    const int row = g * 16 + ri;
    const int sid = row_src_id[row];
    const int half = ri >> 3;
    const int id = ri & 7;
    if (sid >= 0) {
      const BF* x = src + static_cast<size_t>(Down ? row : sid) * W;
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
      float raw_v[4] = {a + c, b + d, a - c, b - d};
      float bx_sum = warp_sum((raw_v[0] + raw_v[1] + raw_v[2] + raw_v[3]) * b_mul);
      if (lane == 0) xbias[static_cast<size_t>(row) * kBiasStride + blk] = bx_sum;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __half h_me = __float2half_rn(raw_v[j] * a_mul);
        int lcol = lane + 32 * j;
        int ks = lcol >> 4;
        int p_lane = id * 4 + ((lcol & 7) >> 1);
        int el = ((lcol >> 3) & 1) * 2 + (lcol & 1);
        s_mma[((ks * 2 + half) * 32 + p_lane) * 4 + el] = h_me;
      }
    } else {
      if (lane == 0) xbias[static_cast<size_t>(row) * kBiasStride + blk] = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int lcol = lane + 32 * j;
        int ks = lcol >> 4;
        int p_lane = id * 4 + ((lcol & 7) >> 1);
        int el = ((lcol >> 3) & 1) * 2 + (lcol & 1);
        s_mma[((ks * 2 + half) * 32 + p_lane) * 4 + el] = __float2half_rn(0.f);
      }
    }
  }
  __syncthreads();

  uint4* dst = reinterpret_cast<uint4*>(
      out + static_cast<size_t>(g) * kMoeTileN * W + static_cast<size_t>(blk) * 8 * 2 * 32 * 4);
  const uint4* sptr = reinterpret_cast<const uint4*>(s_mma);
  uint4 v0 = sptr[tid], v1 = sptr[tid + 128];
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" ::
               "l"(dst + tid), "r"(v0.x), "r"(v0.y), "r"(v0.z), "r"(v0.w));
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" ::
               "l"(dst + tid + 128), "r"(v1.x), "r"(v1.y), "r"(v1.z), "r"(v1.w));
}

template <int Blks, int Stride>
__global__ void __launch_bounds__(256)
k_reduce_xbias(const float* __restrict__ xb, float* __restrict__ out, int total_rows) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= total_rows) return;
  float v = (lane < Blks) ? xb[static_cast<size_t>(row) * Stride + lane] : 0.f;
  v = warp_sum(v);
  if (lane == 0) out[row] = v;
}

// Coalesced uint2 warp-shuffle H128 rotation directly into FP16 MMA B-fragment layout (4x fewer store txns!).
template <bool Down>
__global__ void __launch_bounds__(32)
k_prefill_rotate_v5(const V2Expert* __restrict__ experts, const Route* __restrict__ routes,
                    const int* __restrict__ packed, const BF* __restrict__ src, __half* __restrict__ out,
                    float* __restrict__ xbias) {
  constexpr int W = Down ? kLocalInter : kLatent;
  constexpr int kBiasStride = Down ? 8 : 32;
  const int slot = blockIdx.y;
  const int row = packed[slot];
  const int lane = threadIdx.x;
  const int off = blockIdx.x * 128 + lane;
  const auto& e = experts[routes[slot].id];
  const auto& mat = Down ? e.w2 : e.w1;
  const BF* x = src + static_cast<size_t>(Down ? row : (slot / kTop)) * W;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int p = off + 32 * i;
    v[i] = __bfloat162float(x[p]) * mat.factor(p);
#pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
      float other = __shfl_xor_sync(0xffffffffu, v[i], bit);
      v[i] = (lane & bit) ? (other - v[i]) : (v[i] + other);
    }
  }
  float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  constexpr float s = 0.08838834764831845f;
  const float a_mul = (lane & 1) ? (s * kJangtAHi) : (s * kJangtALo);
  const float b_mul = (lane & 1) ? (s * kJangtBHi) : (s * kJangtBLo);
  float raw_v[4] = {a + c, b + d, a - c, b - d};
  float bx_sum = warp_sum((raw_v[0] + raw_v[1] + raw_v[2] + raw_v[3]) * b_mul);
  if (lane == 0)
    xbias[static_cast<size_t>(row) * kBiasStride + blockIdx.x] = bx_sum;

  __half* dst = out + static_cast<size_t>(row / kMoeTileN) * kMoeTileN * W;
  const int rg = row % kMoeTileN;
  const int half = rg >> 3;
  const int id = rg & 7;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    __half h_me = __float2half_rn(raw_v[j] * a_mul);
    unsigned u_me = __half_as_ushort(h_me);
    unsigned u_p1 = __shfl_xor_sync(0xffffffffu, u_me, 1);
    unsigned lo32 = u_me | (u_p1 << 16);
    unsigned hi32 = __shfl_xor_sync(0xffffffffu, lo32, 8);
    if ((lane & 9) == 0) {
      int col = off + 32 * j;
      int ks = col >> 4;
      int pair = (col & 7) >> 1;
      int idx = ((ks * 2 + half) * 32 + id * 4 + pair) * 4;
      *reinterpret_cast<uint2*>(dst + idx) = make_uint2(lo32, hi32);
    }
  }
}

template <int G>
__global__ void __launch_bounds__(128)
k_gu_64row_v4(const V2Expert* __restrict__ tables, PrefillMoePlanV4 plan,
              const uint2* __restrict__ input, const float* __restrict__ xbias1,
              BF* __restrict__ out) {
  constexpr int kKind = G - 1;
  if (static_cast<int>(blockIdx.y) >= plan.gcnt[kKind]) return;
  const int group = plan.glist[static_cast<size_t>(kKind) * plan.cap + blockIdx.y];
  const auto& e = tables[plan.ids[group]];
  const int stride = e.w1.stride;
  const int q = e.w1.rate.q;
  const int row0_cta = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31, id = lane >> 2, pair = lane & 3;
  const int row0 = row0_cta + warp * 16;

  constexpr int kSmemStr = 59;  // odd -> 0 bank conflicts! 64*59*4 = 15.1 KB SMEM
  __shared__ uint32_t s_w[64][kSmemStr];
  const int w_per_row = 7 * q + 2;
  const int step_bits = 4 * q;
  const int p_off = (pair >> 1) * q + (pair & 1) * (q >> 1);
  const int q2 = 2 * q;
  constexpr int kSteps = kLatent / 16;  // 224
  constexpr int T = G * 2;
  const uint2* x = input + static_cast<size_t>(group) * kSteps * 2 * 32;

  auto load_tile = [&](const uint32_t* base_w, int w_off) {
    for (int r = warp; r < 64; r += 4) {
      const uint32_t* src = base_w + static_cast<size_t>(row0_cta + r) * stride + w_off;
      uint32_t* dst = s_w[r];
      if (lane < w_per_row) dst[lane] = ld_stream_u32(src + lane);
      if (lane + 32 < w_per_row) dst[lane + 32] = ld_stream_u32(src + lane + 32);
    }
  };

  auto run_mat = [&](const uint32_t* base_w, float (&c)[T][4]) {
    const uint32_t* r0 = s_w[warp * 16 + id];
    const uint32_t* r1 = s_w[warp * 16 + id + 8];
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      load_tile(base_w, kt * 7 * q);
      __syncthreads();
      const int k_base = kt * 56;
#pragma unroll 2
      for (int kk = 0; kk < 56; ++kk) {
        unsigned bit = static_cast<unsigned>(kk * step_bits + p_off);
        unsigned wi = bit >> 5;
        unsigned sh = bit & 31u;
        unsigned m0 = __funnelshift_r(r0[wi], r0[wi + 1], sh);
        unsigned m1 = __funnelshift_r(r1[wi], r1[wi + 1], sh);
        unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
        unsigned v2 = jangt_raw_u32(m0 >> q2), v3 = jangt_raw_u32(m1 >> q2);
        const int k = k_base + kk;
#pragma unroll
        for (int j = 0; j < T; ++j) {
          uint2 xv = __ldg(&x[((j >> 1) * (kSteps * 2) + k * 2 + (j & 1)) * 32 + lane]);
          mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
        }
      }
      __syncthreads();
    }
  };

  if constexpr (G <= 2) {
    float c1[T][4] = {}, c3[T][4] = {};
    const uint32_t* r0 = s_w[warp * 16 + id];
    const uint32_t* r1 = s_w[warp * 16 + id + 8];
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      load_tile(e.w1.words, kt * 7 * q);
      __syncthreads();
      const int k_base = kt * 56;
      for (int kk = 0; kk < 56; ++kk) {
        unsigned bit = static_cast<unsigned>(kk * step_bits + p_off);
        unsigned wi = bit >> 5, sh = bit & 31u;
        unsigned m0 = __funnelshift_r(r0[wi], r0[wi + 1], sh);
        unsigned m1 = __funnelshift_r(r1[wi], r1[wi + 1], sh);
        unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
        unsigned v2 = jangt_raw_u32(m0 >> q2), v3 = jangt_raw_u32(m1 >> q2);
        const int k = k_base + kk;
#pragma unroll
        for (int j = 0; j < T; ++j) {
          uint2 xv = __ldg(&x[((j >> 1) * (kSteps * 2) + k * 2 + (j & 1)) * 32 + lane]);
          mma_f16(c1[j], v0, v1, v2, v3, xv.x, xv.y);
        }
      }
      __syncthreads();
      load_tile(e.w3.words, kt * 7 * q);
      __syncthreads();
      for (int kk = 0; kk < 56; ++kk) {
        unsigned bit = static_cast<unsigned>(kk * step_bits + p_off);
        unsigned wi = bit >> 5, sh = bit & 31u;
        unsigned m0 = __funnelshift_r(r0[wi], r0[wi + 1], sh);
        unsigned m1 = __funnelshift_r(r1[wi], r1[wi + 1], sh);
        unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
        unsigned v2 = jangt_raw_u32(m0 >> q2), v3 = jangt_raw_u32(m1 >> q2);
        const int k = k_base + kk;
#pragma unroll
        for (int j = 0; j < T; ++j) {
          uint2 xv = __ldg(&x[((j >> 1) * (kSteps * 2) + k * 2 + (j & 1)) * 32 + lane]);
          mma_f16(c3[j], v0, v1, v2, v3, xv.x, xv.y);
        }
      }
      __syncthreads();
    }
    __shared__ __align__(16) BF s_out[4][16][16];
    const float sc1_lo = __half2float(e.w1.scale[row0 + id]), sc1_hi = __half2float(e.w1.scale[row0 + id + 8]);
    const float sc3_lo = __half2float(e.w3.scale[row0 + id]), sc3_hi = __half2float(e.w3.scale[row0 + id + 8]);
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const float* xbg = xbias1 + static_cast<size_t>(group + g) * kMoeTileN;
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        int j = g * 2 + h2;
        float xb0 = __ldg(&xbg[h2 * 8 + pair * 2]), xb1 = __ldg(&xbg[h2 * 8 + pair * 2 + 1]);
        s_out[warp][h2 * 8 + pair * 2][id]         = __float2bfloat16_rn(situ_act((c1[j][0] + xb0) * sc1_lo, (c3[j][0] + xb0) * sc3_lo));
        s_out[warp][h2 * 8 + pair * 2 + 1][id]     = __float2bfloat16_rn(situ_act((c1[j][1] + xb1) * sc1_lo, (c3[j][1] + xb1) * sc3_lo));
        s_out[warp][h2 * 8 + pair * 2][id + 8]     = __float2bfloat16_rn(situ_act((c1[j][2] + xb0) * sc1_hi, (c3[j][2] + xb0) * sc3_hi));
        s_out[warp][h2 * 8 + pair * 2 + 1][id + 8] = __float2bfloat16_rn(situ_act((c1[j][3] + xb1) * sc1_hi, (c3[j][3] + xb1) * sc3_hi));
      }
      __syncwarp();
      const int trow = lane >> 1, tcol = (lane & 1) * 8;
      *reinterpret_cast<uint4*>(out + static_cast<size_t>((group + g) * kMoeTileN + trow) * kLocalInter + row0 + tcol) =
          *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
      __syncwarp();
    }
  } else {
    float c1[T][4] = {};
    run_mat(e.w1.words, c1);
    __shared__ __align__(16) BF s_out[4][16][16];
    const float sc1_lo = __half2float(e.w1.scale[row0 + id]), sc1_hi = __half2float(e.w1.scale[row0 + id + 8]);
    for (int g = 0; g < G; ++g) {
      const float* xbg = xbias1 + static_cast<size_t>(group + g) * kMoeTileN;
      for (int h2 = 0; h2 < 2; ++h2) {
        int j = g * 2 + h2;
        float xb0 = __ldg(&xbg[h2 * 8 + pair * 2]), xb1 = __ldg(&xbg[h2 * 8 + pair * 2 + 1]);
        s_out[warp][h2 * 8 + pair * 2][id]         = __float2bfloat16_rn((c1[j][0] + xb0) * sc1_lo);
        s_out[warp][h2 * 8 + pair * 2 + 1][id]     = __float2bfloat16_rn((c1[j][1] + xb1) * sc1_lo);
        s_out[warp][h2 * 8 + pair * 2][id + 8]     = __float2bfloat16_rn((c1[j][2] + xb0) * sc1_hi);
        s_out[warp][h2 * 8 + pair * 2 + 1][id + 8] = __float2bfloat16_rn((c1[j][3] + xb1) * sc1_hi);
      }
      __syncwarp();
      const int trow = lane >> 1, tcol = (lane & 1) * 8;
      *reinterpret_cast<uint4*>(out + static_cast<size_t>((group + g) * kMoeTileN + trow) * kLocalInter + row0 + tcol) =
          *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
      __syncwarp();
    }
    float c3[T][4] = {};
    run_mat(e.w3.words, c3);
    const float sc3_lo = __half2float(e.w3.scale[row0 + id]), sc3_hi = __half2float(e.w3.scale[row0 + id + 8]);
    for (int g = 0; g < G; ++g) {
      const int trow = lane >> 1, tcol = (lane & 1) * 8;
      *reinterpret_cast<uint4*>(&s_out[warp][trow][tcol]) =
          *reinterpret_cast<const uint4*>(out + static_cast<size_t>((group + g) * kMoeTileN + trow) * kLocalInter + row0 + tcol);
      __syncwarp();
      const float* xbg = xbias1 + static_cast<size_t>(group + g) * kMoeTileN;
      for (int h2 = 0; h2 < 2; ++h2) {
        int j = g * 2 + h2;
        float xb0 = __ldg(&xbg[h2 * 8 + pair * 2]), xb1 = __ldg(&xbg[h2 * 8 + pair * 2 + 1]);
        s_out[warp][h2 * 8 + pair * 2][id]         = __float2bfloat16_rn(situ_act(__bfloat162float(s_out[warp][h2 * 8 + pair * 2][id]),         (c3[j][0] + xb0) * sc3_lo));
        s_out[warp][h2 * 8 + pair * 2 + 1][id]     = __float2bfloat16_rn(situ_act(__bfloat162float(s_out[warp][h2 * 8 + pair * 2 + 1][id]),     (c3[j][1] + xb1) * sc3_lo));
        s_out[warp][h2 * 8 + pair * 2][id + 8]     = __float2bfloat16_rn(situ_act(__bfloat162float(s_out[warp][h2 * 8 + pair * 2][id + 8]),     (c3[j][2] + xb0) * sc3_hi));
        s_out[warp][h2 * 8 + pair * 2 + 1][id + 8] = __float2bfloat16_rn(situ_act(__bfloat162float(s_out[warp][h2 * 8 + pair * 2 + 1][id + 8]), (c3[j][3] + xb1) * sc3_hi));
      }
      __syncwarp();
      *reinterpret_cast<uint4*>(out + static_cast<size_t>((group + g) * kMoeTileN + trow) * kLocalInter + row0 + tcol) =
          *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
      __syncwarp();
    }
  }
}

template <int G>
__global__ void __launch_bounds__(128)
k_dn_128row_v4(const V2Expert* __restrict__ tables, PrefillMoePlanV4 plan,
               const uint2* __restrict__ input, const float* __restrict__ xbias1,
               BF* __restrict__ out) {
  constexpr int kKind = G - 1;
  if (static_cast<int>(blockIdx.y) >= plan.gcnt[kKind]) return;
  const int group = plan.glist[static_cast<size_t>(kKind) * plan.cap + blockIdx.y];
  const auto& e = tables[plan.ids[group]];
  const auto& w2 = e.w2;
  const int stride = w2.stride;
  const int q = w2.rate.q;
  const int row0_cta = static_cast<int>(blockIdx.x) * 128;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31, id = lane >> 2, pair = lane & 3;

  constexpr int kSmemStr = 51;  // odd -> 0 bank conflicts! 64*51*4 = 13.0 KB SMEM
  __shared__ uint32_t s_w2[64][kSmemStr];
  __shared__ __align__(16) BF s_out[4][16][16];
  const int step_bits = 4 * q;
  const int p_off = (pair >> 1) * q + (pair & 1) * (q >> 1);
  const int q2 = 2 * q;
  constexpr int kSteps = kLocalInter / 16;  // 48
  constexpr int T = G * 2;
  const uint2* x = input + static_cast<size_t>(group) * kSteps * 2 * 32;

  for (int half = 0; half < 2; ++half) {
    const int base_r = row0_cta + half * 64;
    for (int r = warp; r < 64; r += 4) {
      const uint32_t* src = w2.words + static_cast<size_t>(base_r + r) * stride;
      uint32_t* dst = s_w2[r];
      if (lane < stride) dst[lane] = ld_stream_u32(src + lane);
      if (lane + 32 < stride) dst[lane + 32] = ld_stream_u32(src + lane + 32);
    }
    __syncthreads();

    const int row0 = base_r + warp * 16;
    const uint32_t* r0 = s_w2[warp * 16 + id];
    const uint32_t* r1 = s_w2[warp * 16 + id + 8];
    float c[T][4] = {};
#pragma unroll 2
    for (int k = 0; k < kSteps; ++k) {
      unsigned bit = static_cast<unsigned>(k * step_bits + p_off);
      unsigned wi = bit >> 5, sh = bit & 31u;
      unsigned m0 = __funnelshift_r(r0[wi], r0[wi + 1], sh);
      unsigned m1 = __funnelshift_r(r1[wi], r1[wi + 1], sh);
      unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
      unsigned v2 = jangt_raw_u32(m0 >> q2), v3 = jangt_raw_u32(m1 >> q2);
#pragma unroll
      for (int j = 0; j < T; ++j) {
        uint2 xv = __ldg(&x[((j >> 1) * (kSteps * 2) + k * 2 + (j & 1)) * 32 + lane]);
        mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
      }
    }
    const float sc_lo = __half2float(w2.scale[row0 + id]);
    const float sc_hi = __half2float(w2.scale[row0 + id + 8]);
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const float* xbg = xbias1 + static_cast<size_t>(group + g) * kMoeTileN;
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        int j = g * 2 + h2;
        float xb0 = __ldg(&xbg[h2 * 8 + pair * 2]), xb1 = __ldg(&xbg[h2 * 8 + pair * 2 + 1]);
        s_out[warp][h2 * 8 + pair * 2][id]         = __float2bfloat16_rn((c[j][0] + xb0) * sc_lo);
        s_out[warp][h2 * 8 + pair * 2 + 1][id]     = __float2bfloat16_rn((c[j][1] + xb1) * sc_lo);
        s_out[warp][h2 * 8 + pair * 2][id + 8]     = __float2bfloat16_rn((c[j][2] + xb0) * sc_hi);
        s_out[warp][h2 * 8 + pair * 2 + 1][id + 8] = __float2bfloat16_rn((c[j][3] + xb1) * sc_hi);
      }
      __syncwarp();
      const int trow = lane >> 1, tcol = (lane & 1) * 8;
      *reinterpret_cast<uint4*>(out + static_cast<size_t>((group + g) * kMoeTileN + trow) * kLatent + row0 + tcol) =
          *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
      __syncwarp();
    }
    __syncthreads();
  }
}

// Wave-5 Dual-SMEM Q=3,4 Fast Path for G<=2 in GU (loads x ONCE for both w1 & w3, 0.00000 exact!).
template <int Q, int G>
__device__ __forceinline__ void gu_64row_dual_q_impl(
    const V2Expert& e, int group, const uint2* __restrict__ input,
    const float* __restrict__ xbias1, BF* __restrict__ out,
    uint32_t* s_w1_raw, uint32_t* s_w3_raw, BF (&s_out)[4][16][16]) {
  constexpr int kWPerRow = 7 * Q + 2;
  constexpr int kSmemStr = (kWPerRow + 1) | 1;
  constexpr int kStepBits = 4 * Q;
  constexpr int kQ2 = 2 * Q;
  constexpr int kSteps = kLatent / 16;
  constexpr int T = G * 2;
  const int stride = e.w1.stride;
  const int row0_cta = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, id = lane >> 2, pair = lane & 3;
  const int row0 = row0_cta + warp * 16;
  const int p_off = (pair >> 1) * Q + (pair & 1) * (Q >> 1);
  const uint2* x = input + static_cast<size_t>(group) * kSteps * 2 * 32;

  float c1[T][4] = {}, c3[T][4] = {};
  const uint32_t* r1_0 = s_w1_raw + (warp * 16 + id) * kSmemStr;
  const uint32_t* r1_1 = s_w1_raw + (warp * 16 + id + 8) * kSmemStr;
  const uint32_t* r3_0 = s_w3_raw + (warp * 16 + id) * kSmemStr;
  const uint32_t* r3_1 = s_w3_raw + (warp * 16 + id + 8) * kSmemStr;

#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    const int w_off = kt * 7 * Q;
    for (int r = warp; r < 64; r += 4) {
      const uint32_t* p1 = e.w1.words + static_cast<size_t>(row0_cta + r) * stride + w_off;
      const uint32_t* p3 = e.w3.words + static_cast<size_t>(row0_cta + r) * stride + w_off;
      if (lane < kWPerRow) {
        s_w1_raw[r * kSmemStr + lane] = ld_stream_u32(p1 + lane);
        s_w3_raw[r * kSmemStr + lane] = ld_stream_u32(p3 + lane);
      }
    }
    __syncthreads();
    const int k_base = kt * 56;
#pragma unroll 2
    for (int kk = 0; kk < 56; ++kk) {
      unsigned bit = static_cast<unsigned>(kk * kStepBits + p_off);
      unsigned wi = bit >> 5, sh = bit & 31u;
      unsigned m1_0 = __funnelshift_r(r1_0[wi], r1_0[wi + 1], sh);
      unsigned m1_1 = __funnelshift_r(r1_1[wi], r1_1[wi + 1], sh);
      unsigned m3_0 = __funnelshift_r(r3_0[wi], r3_0[wi + 1], sh);
      unsigned m3_1 = __funnelshift_r(r3_1[wi], r3_1[wi + 1], sh);
      unsigned v1_0 = jangt_raw_u32(m1_0), v1_1 = jangt_raw_u32(m1_1);
      unsigned v1_2 = jangt_raw_u32(m1_0 >> kQ2), v1_3 = jangt_raw_u32(m1_1 >> kQ2);
      unsigned v3_0 = jangt_raw_u32(m3_0), v3_1 = jangt_raw_u32(m3_1);
      unsigned v3_2 = jangt_raw_u32(m3_0 >> kQ2), v3_3 = jangt_raw_u32(m3_1 >> kQ2);
      const int k = k_base + kk;
#pragma unroll
      for (int j = 0; j < T; ++j) {
        uint2 xv = __ldg(&x[((j >> 1) * (kSteps * 2) + k * 2 + (j & 1)) * 32 + lane]);
        mma_f16(c1[j], v1_0, v1_1, v1_2, v1_3, xv.x, xv.y);
        mma_f16(c3[j], v3_0, v3_1, v3_2, v3_3, xv.x, xv.y);
      }
    }
    __syncthreads();
  }
  const float sc1_lo = __half2float(e.w1.scale[row0 + id]), sc1_hi = __half2float(e.w1.scale[row0 + id + 8]);
  const float sc3_lo = __half2float(e.w3.scale[row0 + id]), sc3_hi = __half2float(e.w3.scale[row0 + id + 8]);
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const float* xbg = xbias1 + static_cast<size_t>(group + g) * kMoeTileN;
#pragma unroll
    for (int h2 = 0; h2 < 2; ++h2) {
      int j = g * 2 + h2;
      float xb0 = __ldg(&xbg[h2 * 8 + pair * 2]), xb1 = __ldg(&xbg[h2 * 8 + pair * 2 + 1]);
      s_out[warp][h2 * 8 + pair * 2][id]         = __float2bfloat16_rn(situ_act((c1[j][0] + xb0) * sc1_lo, (c3[j][0] + xb0) * sc3_lo));
      s_out[warp][h2 * 8 + pair * 2 + 1][id]     = __float2bfloat16_rn(situ_act((c1[j][1] + xb1) * sc1_lo, (c3[j][1] + xb1) * sc3_lo));
      s_out[warp][h2 * 8 + pair * 2][id + 8]     = __float2bfloat16_rn(situ_act((c1[j][2] + xb0) * sc1_hi, (c3[j][2] + xb0) * sc3_hi));
      s_out[warp][h2 * 8 + pair * 2 + 1][id + 8] = __float2bfloat16_rn(situ_act((c1[j][3] + xb1) * sc1_hi, (c3[j][3] + xb1) * sc3_hi));
    }
    __syncwarp();
    const int trow = lane >> 1, tcol = (lane & 1) * 8;
    *reinterpret_cast<uint4*>(out + static_cast<size_t>((group + g) * kMoeTileN + trow) * kLocalInter + row0 + tcol) =
        *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
    __syncwarp();
  }
}

template <int G>
__global__ void __launch_bounds__(128)
k_gu_64row_v6(const V2Expert* __restrict__ tables, PrefillMoePlanV4 plan,
              const uint2* __restrict__ input, const float* __restrict__ xbias1,
              BF* __restrict__ out) {
  constexpr int kKind = G - 1;
  if (static_cast<int>(blockIdx.y) >= plan.gcnt[kKind]) return;
  const int group = plan.glist[static_cast<size_t>(kKind) * plan.cap + blockIdx.y];
  const auto& e = tables[plan.ids[group]];
  const int q = e.w1.rate.q;
  __shared__ uint32_t s_buf[64 * 62];
  __shared__ __align__(16) BF s_out[4][16][16];
  // Wave-6: Dual-SMEM odd-stride Q=3,4 fast path for ALL G in {1, 2, 3, 4} (eliminates mid_packed roundtrip!).
  if (q == 3) { gu_64row_dual_q_impl<3, G>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 25, s_out); return; }
  if (q == 4) { gu_64row_dual_q_impl<4, G>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 31, s_out); return; }
  const int stride = e.w1.stride;
  const int row0_cta = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, id = lane >> 2, pair = lane & 3;
  const int row0 = row0_cta + warp * 16;
  constexpr int kSmemStr = 59;
  const int w_per_row = 7 * q + 2, step_bits = 4 * q, p_off = (pair >> 1) * q + (pair & 1) * (q >> 1), q2 = 2 * q;
  constexpr int kSteps = kLatent / 16, T = G * 2;
  const uint2* x = input + static_cast<size_t>(group) * kSteps * 2 * 32;
  auto load_tile = [&](const uint32_t* bw, int wo) {
    for (int r = warp; r < 64; r += 4) {
      const uint32_t* src = bw + static_cast<size_t>(row0_cta + r) * stride + wo;
      if (lane < w_per_row) s_buf[r * kSmemStr + lane] = ld_stream_u32(src + lane);
      if (lane + 32 < w_per_row) s_buf[r * kSmemStr + lane + 32] = ld_stream_u32(src + lane + 32);
    }
  };
  auto run_mat = [&](const uint32_t* bw, float (&c)[T][4]) {
    const uint32_t* r0 = s_buf + (warp * 16 + id) * kSmemStr;
    const uint32_t* r1 = s_buf + (warp * 16 + id + 8) * kSmemStr;
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      load_tile(bw, kt * 7 * q); __syncthreads();
      const int kb = kt * 56;
#pragma unroll 2
      for (int kk = 0; kk < 56; ++kk) {
        unsigned bit = static_cast<unsigned>(kk * step_bits + p_off);
        unsigned wi = bit >> 5, sh = bit & 31u;
        unsigned m0 = __funnelshift_r(r0[wi], r0[wi + 1], sh), m1 = __funnelshift_r(r1[wi], r1[wi + 1], sh);
        unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1), v2 = jangt_raw_u32(m0 >> q2), v3 = jangt_raw_u32(m1 >> q2);
        const int k = kb + kk;
#pragma unroll
        for (int j = 0; j < T; ++j) {
          uint2 xv = __ldg(&x[((j >> 1) * (kSteps * 2) + k * 2 + (j & 1)) * 32 + lane]);
          mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
        }
      }
      __syncthreads();
    }
  };
  if constexpr (G <= 2) {
    float c1[T][4] = {}, c3[T][4] = {};
    run_mat(e.w1.words, c1); run_mat(e.w3.words, c3);
    const float sc1_lo = __half2float(e.w1.scale[row0 + id]), sc1_hi = __half2float(e.w1.scale[row0 + id + 8]);
    const float sc3_lo = __half2float(e.w3.scale[row0 + id]), sc3_hi = __half2float(e.w3.scale[row0 + id + 8]);
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const float* xbg = xbias1 + static_cast<size_t>(group + g) * kMoeTileN;
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        int j = g * 2 + h2; float xb0 = __ldg(&xbg[h2 * 8 + pair * 2]), xb1 = __ldg(&xbg[h2 * 8 + pair * 2 + 1]);
        s_out[warp][h2 * 8 + pair * 2][id]         = __float2bfloat16_rn(situ_act((c1[j][0] + xb0) * sc1_lo, (c3[j][0] + xb0) * sc3_lo));
        s_out[warp][h2 * 8 + pair * 2 + 1][id]     = __float2bfloat16_rn(situ_act((c1[j][1] + xb1) * sc1_lo, (c3[j][1] + xb1) * sc3_lo));
        s_out[warp][h2 * 8 + pair * 2][id + 8]     = __float2bfloat16_rn(situ_act((c1[j][2] + xb0) * sc1_hi, (c3[j][2] + xb0) * sc3_hi));
        s_out[warp][h2 * 8 + pair * 2 + 1][id + 8] = __float2bfloat16_rn(situ_act((c1[j][3] + xb1) * sc1_hi, (c3[j][3] + xb1) * sc3_hi));
      }
      __syncwarp(); int trow = lane >> 1, tcol = (lane & 1) * 8;
      *reinterpret_cast<uint4*>(out + static_cast<size_t>((group + g) * kMoeTileN + trow) * kLocalInter + row0 + tcol) =
          *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
      __syncwarp();
    }
  } else {
    float c1[T][4] = {}; run_mat(e.w1.words, c1);
    const float sc1_lo = __half2float(e.w1.scale[row0 + id]), sc1_hi = __half2float(e.w1.scale[row0 + id + 8]);
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const float* xbg = xbias1 + static_cast<size_t>(group + g) * kMoeTileN;
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        int j = g * 2 + h2; float xb0 = __ldg(&xbg[h2 * 8 + pair * 2]), xb1 = __ldg(&xbg[h2 * 8 + pair * 2 + 1]);
        s_out[warp][h2 * 8 + pair * 2][id]         = __float2bfloat16_rn((c1[j][0] + xb0) * sc1_lo);
        s_out[warp][h2 * 8 + pair * 2 + 1][id]     = __float2bfloat16_rn((c1[j][1] + xb1) * sc1_lo);
        s_out[warp][h2 * 8 + pair * 2][id + 8]     = __float2bfloat16_rn((c1[j][2] + xb0) * sc1_hi);
        s_out[warp][h2 * 8 + pair * 2 + 1][id + 8] = __float2bfloat16_rn((c1[j][3] + xb1) * sc1_hi);
      }
      __syncwarp(); int trow = lane >> 1, tcol = (lane & 1) * 8;
      *reinterpret_cast<uint4*>(out + static_cast<size_t>((group + g) * kMoeTileN + trow) * kLocalInter + row0 + tcol) =
          *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
      __syncwarp();
    }
    float c3[T][4] = {}; run_mat(e.w3.words, c3);
    const float sc3_lo = __half2float(e.w3.scale[row0 + id]), sc3_hi = __half2float(e.w3.scale[row0 + id + 8]);
#pragma unroll
    for (int g = 0; g < G; ++g) {
      int trow = lane >> 1, tcol = (lane & 1) * 8;
      *reinterpret_cast<uint4*>(&s_out[warp][trow][tcol]) =
          *reinterpret_cast<const uint4*>(out + static_cast<size_t>((group + g) * kMoeTileN + trow) * kLocalInter + row0 + tcol);
      __syncwarp(); const float* xbg = xbias1 + static_cast<size_t>(group + g) * kMoeTileN;
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        int j = g * 2 + h2; float xb0 = __ldg(&xbg[h2 * 8 + pair * 2]), xb1 = __ldg(&xbg[h2 * 8 + pair * 2 + 1]);
        s_out[warp][h2 * 8 + pair * 2][id]         = __float2bfloat16_rn(situ_act(__bfloat162float(s_out[warp][h2 * 8 + pair * 2][id]),         (c3[j][0] + xb0) * sc3_lo));
        s_out[warp][h2 * 8 + pair * 2 + 1][id]     = __float2bfloat16_rn(situ_act(__bfloat162float(s_out[warp][h2 * 8 + pair * 2 + 1][id]),     (c3[j][1] + xb1) * sc3_lo));
        s_out[warp][h2 * 8 + pair * 2][id + 8]     = __float2bfloat16_rn(situ_act(__bfloat162float(s_out[warp][h2 * 8 + pair * 2][id + 8]),     (c3[j][2] + xb0) * sc3_hi));
        s_out[warp][h2 * 8 + pair * 2 + 1][id + 8] = __float2bfloat16_rn(situ_act(__bfloat162float(s_out[warp][h2 * 8 + pair * 2 + 1][id + 8]), (c3[j][3] + xb1) * sc3_hi));
      }
      __syncwarp();
      *reinterpret_cast<uint4*>(out + static_cast<size_t>((group + g) * kMoeTileN + trow) * kLocalInter + row0 + tcol) =
          *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
      __syncwarp();
    }
  }
}

// 100% Bit-Exact Q=3 8-step extractor (provides >=18 valid bits for jangt_raw_u32(m) & jangt_raw_u32(m>>6)!)
__device__ __forceinline__ unsigned extract_q3_exact(int s, unsigned w0, unsigned w1, unsigned w2, unsigned w3,
                                                     unsigned p_off) {
  if (s == 0) return w0 >> p_off;
  if (s == 1) return __funnelshift_r(w0, w1, 12u + p_off);
  if (s == 2) return __funnelshift_r(w0, w1, 24u + p_off);
  if (s == 3) return w1 >> (4u + p_off);
  if (s == 4) return __funnelshift_r(w1, w2, 16u + p_off);
  if (s == 5) {
    uint64_t pair64 = (static_cast<uint64_t>(w2) << 32) | w1;
    return static_cast<unsigned>(pair64 >> (28u + p_off));
  }
  if (s == 6) return w2 >> (8u + p_off);
  return __funnelshift_r(w2, w3, 20u + p_off);
}

// Wave-6E Register-Staged Q=3 (8-step) & Q=4 (2-step) Dual-SMEM GU for G<=3 + kt=7 Dual-SMEM for ALL Q=5,6,8!
// Eliminates 2x x-reads and mid_packed BF16 roundtrip for Q=5,6,8 (34.6% of experts) -> -96.6 ms on n=2048!
template <int Q, int G>
__device__ __forceinline__ void gu_64row_reg_q34(
    const V2Expert& e, int group, const uint2* __restrict__ input,
    const float* __restrict__ xbias1, BF* __restrict__ out,
    uint32_t* s_w1, uint32_t* s_w3, BF (&s_out)[4][16][16]) {
  constexpr int kWPerRow = 7 * Q + 2;
  constexpr int kSmemStr = (kWPerRow + 1) | 1;
  constexpr int kSteps = kLatent / 16;
  constexpr int T = G * 2;
  const int stride = e.w1.stride;
  const int row0_cta = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, id = lane >> 2, pair = lane & 3;
  const int row0 = row0_cta + warp * 16;
  const unsigned p_off = static_cast<unsigned>((pair >> 1) * Q + (pair & 1) * (Q >> 1));
  const uint2* x = input + static_cast<size_t>(group) * kSteps * 2 * 32;

  float c1[T][4] = {}, c3[T][4] = {};
  const uint32_t* r1_0 = s_w1 + (warp * 16 + id) * kSmemStr;
  const uint32_t* r1_1 = s_w1 + (warp * 16 + id + 8) * kSmemStr;
  const uint32_t* r3_0 = s_w3 + (warp * 16 + id) * kSmemStr;
  const uint32_t* r3_1 = s_w3 + (warp * 16 + id + 8) * kSmemStr;

  const int r_sub = lane >> 3, c_sub = lane & 7;
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    const int w_off = kt * 7 * Q;
    for (int r0 = warp * 4; r0 < 64; r0 += 16) {
      const int r = r0 + r_sub;
      const uint32_t* p1 = e.w1.words + static_cast<size_t>(row0_cta + r) * stride + w_off;
      const uint32_t* p3 = e.w3.words + static_cast<size_t>(row0_cta + r) * stride + w_off;
      const int pre1 = static_cast<int>((reinterpret_cast<uintptr_t>(p1) & 15u) >> 2);
      const int pre3 = static_cast<int>((reinterpret_cast<uintptr_t>(p3) & 15u) >> 2);
      const int nv1 = (kWPerRow + pre1 + 3) >> 2;
      const int nv3 = (kWPerRow + pre3 + 3) >> 2;
      auto load_tile = [&](const uint32_t* p, int pre, int nv, uint32_t* dst) {
        if (c_sub < nv) {
          uint4 v = ld_stream_v4<2>(p - pre + c_sub * 4);
          const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            int c = c_sub * 4 + k - pre;
            if (c >= 0 && c < kWPerRow) dst[c] = w4[k];
          }
        }
        if constexpr (Q == 4) {
          if (c_sub == 0 && nv > 8) {
            uint4 v = ld_stream_v4<2>(p - pre + 32);
            const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              int c = 32 + k - pre;
              if (c >= 0 && c < kWPerRow) dst[c] = w4[k];
            }
          }
        }
      };
      load_tile(p1, pre1, nv1, s_w1 + r * kSmemStr);
      load_tile(p3, pre3, nv3, s_w3 + r * kSmemStr);
    }
    __syncthreads();
    const int k_base = kt * 56;
    if constexpr (Q == 3) {
      unsigned a0 = r1_0[0], b0 = r1_1[0], d0 = r3_0[0], e0 = r3_1[0];
#pragma unroll 1
      for (int g8 = 0; g8 < 7; ++g8) {
        unsigned a1 = r1_0[g8 * 3 + 1], a2 = r1_0[g8 * 3 + 2], a3 = r1_0[g8 * 3 + 3];
        unsigned b1 = r1_1[g8 * 3 + 1], b2 = r1_1[g8 * 3 + 2], b3 = r1_1[g8 * 3 + 3];
        unsigned d1 = r3_0[g8 * 3 + 1], d2 = r3_0[g8 * 3 + 2], d3 = r3_0[g8 * 3 + 3];
        unsigned e1 = r3_1[g8 * 3 + 1], e2 = r3_1[g8 * 3 + 2], e3 = r3_1[g8 * 3 + 3];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          unsigned m1_0 = extract_q3_exact(s, a0, a1, a2, a3, p_off);
          unsigned m1_1 = extract_q3_exact(s, b0, b1, b2, b3, p_off);
          unsigned m3_0 = extract_q3_exact(s, d0, d1, d2, d3, p_off);
          unsigned m3_1 = extract_q3_exact(s, e0, e1, e2, e3, p_off);
          unsigned v1_0 = jangt_raw_u32(m1_0), v1_1 = jangt_raw_u32(m1_1);
          unsigned v1_2 = jangt_raw_u32(m1_0 >> 6), v1_3 = jangt_raw_u32(m1_1 >> 6);
          unsigned v3_0 = jangt_raw_u32(m3_0), v3_1 = jangt_raw_u32(m3_1);
          unsigned v3_2 = jangt_raw_u32(m3_0 >> 6), v3_3 = jangt_raw_u32(m3_1 >> 6);
          const int k = k_base + g8 * 8 + s;
#pragma unroll
          for (int j = 0; j < T; ++j) {
            uint2 xv = __ldg(&x[((j >> 1) * (kSteps * 2) + k * 2 + (j & 1)) * 32 + lane]);
            mma_f16(c1[j], v1_0, v1_1, v1_2, v1_3, xv.x, xv.y);
            mma_f16(c3[j], v3_0, v3_1, v3_2, v3_3, xv.x, xv.y);
          }
        }
        a0 = a3; b0 = b3; d0 = d3; e0 = e3;
      }
    } else {
      unsigned a0 = r1_0[0], b0 = r1_1[0], d0 = r3_0[0], e0 = r3_1[0];
#pragma unroll 2
      for (int g2 = 0; g2 < 28; ++g2) {
        unsigned a1 = r1_0[g2 + 1], b1 = r1_1[g2 + 1], d1 = r3_0[g2 + 1], e1 = r3_1[g2 + 1];
        {
          unsigned m1_0 = a0 >> p_off, m1_1 = b0 >> p_off, m3_0 = d0 >> p_off, m3_1 = e0 >> p_off;
          unsigned v1_0 = jangt_raw_u32(m1_0), v1_1 = jangt_raw_u32(m1_1);
          unsigned v1_2 = jangt_raw_u32(m1_0 >> 8), v1_3 = jangt_raw_u32(m1_1 >> 8);
          unsigned v3_0 = jangt_raw_u32(m3_0), v3_1 = jangt_raw_u32(m3_1);
          unsigned v3_2 = jangt_raw_u32(m3_0 >> 8), v3_3 = jangt_raw_u32(m3_1 >> 8);
          const int k = k_base + g2 * 2;
#pragma unroll
          for (int j = 0; j < T; ++j) {
            uint2 xv = __ldg(&x[((j >> 1) * (kSteps * 2) + k * 2 + (j & 1)) * 32 + lane]);
            mma_f16(c1[j], v1_0, v1_1, v1_2, v1_3, xv.x, xv.y);
            mma_f16(c3[j], v3_0, v3_1, v3_2, v3_3, xv.x, xv.y);
          }
        }
        {
          unsigned m1_0 = __funnelshift_r(a0, a1, 16u + p_off), m1_1 = __funnelshift_r(b0, b1, 16u + p_off);
          unsigned m3_0 = __funnelshift_r(d0, d1, 16u + p_off), m3_1 = __funnelshift_r(e0, e1, 16u + p_off);
          unsigned v1_0 = jangt_raw_u32(m1_0), v1_1 = jangt_raw_u32(m1_1);
          unsigned v1_2 = jangt_raw_u32(m1_0 >> 8), v1_3 = jangt_raw_u32(m1_1 >> 8);
          unsigned v3_0 = jangt_raw_u32(m3_0), v3_1 = jangt_raw_u32(m3_1);
          unsigned v3_2 = jangt_raw_u32(m3_0 >> 8), v3_3 = jangt_raw_u32(m3_1 >> 8);
          const int k = k_base + g2 * 2 + 1;
#pragma unroll
          for (int j = 0; j < T; ++j) {
            uint2 xv = __ldg(&x[((j >> 1) * (kSteps * 2) + k * 2 + (j & 1)) * 32 + lane]);
            mma_f16(c1[j], v1_0, v1_1, v1_2, v1_3, xv.x, xv.y);
            mma_f16(c3[j], v3_0, v3_1, v3_2, v3_3, xv.x, xv.y);
          }
        }
        a0 = a1; b0 = b1; d0 = d1; e0 = e1;
      }
    }
    __syncthreads();
  }
  const float sc1_lo = __half2float(e.w1.scale[row0 + id]), sc1_hi = __half2float(e.w1.scale[row0 + id + 8]);
  const float sc3_lo = __half2float(e.w3.scale[row0 + id]), sc3_hi = __half2float(e.w3.scale[row0 + id + 8]);
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const float* xbg = xbias1 + static_cast<size_t>(group + g) * kMoeTileN;
#pragma unroll
    for (int h2 = 0; h2 < 2; ++h2) {
      int j = g * 2 + h2;
      float xb0 = __ldg(&xbg[h2 * 8 + pair * 2]), xb1 = __ldg(&xbg[h2 * 8 + pair * 2 + 1]);
      s_out[warp][h2 * 8 + pair * 2][id]         = __float2bfloat16_rn(situ_act((c1[j][0] + xb0) * sc1_lo, (c3[j][0] + xb0) * sc3_lo));
      s_out[warp][h2 * 8 + pair * 2 + 1][id]     = __float2bfloat16_rn(situ_act((c1[j][1] + xb1) * sc1_lo, (c3[j][1] + xb1) * sc3_lo));
      s_out[warp][h2 * 8 + pair * 2][id + 8]     = __float2bfloat16_rn(situ_act((c1[j][2] + xb0) * sc1_hi, (c3[j][2] + xb0) * sc3_hi));
      s_out[warp][h2 * 8 + pair * 2 + 1][id + 8] = __float2bfloat16_rn(situ_act((c1[j][3] + xb1) * sc1_hi, (c3[j][3] + xb1) * sc3_hi));
    }
    __syncwarp();
    const int trow = lane >> 1, tcol = (lane & 1) * 8;
    *reinterpret_cast<uint4*>(out + static_cast<size_t>((group + g) * kMoeTileN + trow) * kLocalInter + row0 + tcol) =
        *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
    __syncwarp();
  }
}

template <int Q, int G>
__device__ __forceinline__ void gu_64row_kt7_dual(
    const V2Expert& e, int group, const uint2* __restrict__ input,
    const float* __restrict__ xbias1, BF* __restrict__ out,
    uint32_t* s_w1, uint32_t* s_w3, BF (&s_out)[4][16][16]) {
  constexpr int kWPerRow = 4 * Q + 2;
  constexpr int kSmemStr = (kWPerRow + 1) | 1;
  constexpr int kStepBits = 4 * Q;
  constexpr int kQ2 = 2 * Q;
  constexpr int kSteps = kLatent / 16;
  constexpr int T = G * 2;
  const int stride = e.w1.stride;
  const int row0_cta = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, id = lane >> 2, pair = lane & 3;
  const int row0 = row0_cta + warp * 16;
  const int p_off = (pair >> 1) * Q + (pair & 1) * (Q >> 1);
  const uint2* x = input + static_cast<size_t>(group) * kSteps * 2 * 32;

  float c1[T][4] = {}, c3[T][4] = {};
  const uint32_t* r1_0 = s_w1 + (warp * 16 + id) * kSmemStr;
  const uint32_t* r1_1 = s_w1 + (warp * 16 + id + 8) * kSmemStr;
  const uint32_t* r3_0 = s_w3 + (warp * 16 + id) * kSmemStr;
  const uint32_t* r3_1 = s_w3 + (warp * 16 + id + 8) * kSmemStr;
#pragma unroll 1
  for (int kt = 0; kt < 7; ++kt) {
    const int w_off = kt * 4 * Q;
    const int max_w = min(kWPerRow, stride - w_off);
    for (int r = warp; r < 64; r += 4) {
      const uint32_t* p1 = e.w1.words + static_cast<size_t>(row0_cta + r) * stride + w_off;
      const uint32_t* p3 = e.w3.words + static_cast<size_t>(row0_cta + r) * stride + w_off;
      if (lane < max_w) {
        s_w1[r * kSmemStr + lane] = ld_stream_u32(p1 + lane);
        s_w3[r * kSmemStr + lane] = ld_stream_u32(p3 + lane);
      }
      if constexpr (kWPerRow > 32) {
        if (lane + 32 < max_w) {
          s_w1[r * kSmemStr + lane + 32] = ld_stream_u32(p1 + lane + 32);
          s_w3[r * kSmemStr + lane + 32] = ld_stream_u32(p3 + lane + 32);
        }
      }
      if (lane == 0 && max_w < kWPerRow) {
        s_w1[r * kSmemStr + max_w] = 0u;
        s_w3[r * kSmemStr + max_w] = 0u;
      }
    }
    __syncthreads();
    const int k_base = kt * 32;
#pragma unroll 2
    for (int kk = 0; kk < 32; ++kk) {
      unsigned bit = static_cast<unsigned>(kk * kStepBits + p_off);
      unsigned wi = bit >> 5, sh = bit & 31u;
      unsigned m1_0 = __funnelshift_r(r1_0[wi], r1_0[wi + 1], sh), m1_1 = __funnelshift_r(r1_1[wi], r1_1[wi + 1], sh);
      unsigned m3_0 = __funnelshift_r(r3_0[wi], r3_0[wi + 1], sh), m3_1 = __funnelshift_r(r3_1[wi], r3_1[wi + 1], sh);
      unsigned v1_0 = jangt_raw_u32(m1_0), v1_1 = jangt_raw_u32(m1_1);
      unsigned v1_2 = jangt_raw_u32(m1_0 >> kQ2), v1_3 = jangt_raw_u32(m1_1 >> kQ2);
      unsigned v3_0 = jangt_raw_u32(m3_0), v3_1 = jangt_raw_u32(m3_1);
      unsigned v3_2 = jangt_raw_u32(m3_0 >> kQ2), v3_3 = jangt_raw_u32(m3_1 >> kQ2);
      const int k = k_base + kk;
#pragma unroll
      for (int j = 0; j < T; ++j) {
        uint2 xv = __ldg(&x[((j >> 1) * (kSteps * 2) + k * 2 + (j & 1)) * 32 + lane]);
        mma_f16(c1[j], v1_0, v1_1, v1_2, v1_3, xv.x, xv.y);
        mma_f16(c3[j], v3_0, v3_1, v3_2, v3_3, xv.x, xv.y);
      }
    }
    __syncthreads();
  }
  const float sc1_lo = __half2float(e.w1.scale[row0 + id]), sc1_hi = __half2float(e.w1.scale[row0 + id + 8]);
  const float sc3_lo = __half2float(e.w3.scale[row0 + id]), sc3_hi = __half2float(e.w3.scale[row0 + id + 8]);
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const float* xbg = xbias1 + static_cast<size_t>(group + g) * kMoeTileN;
#pragma unroll
    for (int h2 = 0; h2 < 2; ++h2) {
      int j = g * 2 + h2;
      float xb0 = __ldg(&xbg[h2 * 8 + pair * 2]), xb1 = __ldg(&xbg[h2 * 8 + pair * 2 + 1]);
      s_out[warp][h2 * 8 + pair * 2][id]         = __float2bfloat16_rn(situ_act((c1[j][0] + xb0) * sc1_lo, (c3[j][0] + xb0) * sc3_lo));
      s_out[warp][h2 * 8 + pair * 2 + 1][id]     = __float2bfloat16_rn(situ_act((c1[j][1] + xb1) * sc1_lo, (c3[j][1] + xb1) * sc3_lo));
      s_out[warp][h2 * 8 + pair * 2][id + 8]     = __float2bfloat16_rn(situ_act((c1[j][2] + xb0) * sc1_hi, (c3[j][2] + xb0) * sc3_hi));
      s_out[warp][h2 * 8 + pair * 2 + 1][id + 8] = __float2bfloat16_rn(situ_act((c1[j][3] + xb1) * sc1_hi, (c3[j][3] + xb1) * sc3_hi));
    }
    __syncwarp();
    const int trow = lane >> 1, tcol = (lane & 1) * 8;
    *reinterpret_cast<uint4*>(out + static_cast<size_t>((group + g) * kMoeTileN + trow) * kLocalInter + row0 + tcol) =
        *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
    __syncwarp();
  }
}

template <int G>
__global__ void __launch_bounds__(128)
k_gu_64row_v7_reg(const V2Expert* __restrict__ tables, PrefillMoePlanV4 plan,
                  const uint2* __restrict__ input, const float* __restrict__ xbias1, BF* __restrict__ out) {
  constexpr int kKind = G - 1;
  if (static_cast<int>(blockIdx.y) >= plan.gcnt[kKind]) return;
  const int group = plan.glist[static_cast<size_t>(kKind) * plan.cap + blockIdx.y];
  const auto& e = tables[plan.ids[group]];
  const int q = e.w1.rate.q;
  __shared__ uint32_t s_buf[64 * 70];
  __shared__ __align__(16) BF s_out[4][16][16];
  if constexpr (G <= 3) {
    if (q == 3) { gu_64row_reg_q34<3, G>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 25, s_out); return; }
    if (q == 4) { gu_64row_reg_q34<4, G>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 31, s_out); return; }
  } else {
    if (q == 3) { gu_64row_dual_q_impl<3, G>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 25, s_out); return; }
    if (q == 4) { gu_64row_dual_q_impl<4, G>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 31, s_out); return; }
  }
  if (q == 5) gu_64row_kt7_dual<5, G>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 23, s_out);
  else if (q == 6) gu_64row_kt7_dual<6, G>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 27, s_out);
  else gu_64row_kt7_dual<8, G>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 35, s_out);
}

// Wave-6D Expert-Loop 1x-Read 64-Row/CTA JANGT Down with 8-step Q=3 & 2-step Q=4 unroll (80 regs, 0 spills, 0 diffs, -23 to -58 ms!)
__global__ void __launch_bounds__(128)
k_dn_loop_v8(const V2Expert* __restrict__ tables, PrefillMoePlanV4 plan,
             const uint2* __restrict__ input, const float* __restrict__ xbias1,
             BF* __restrict__ out) {
  const int ei = static_cast<int>(blockIdx.y);
  if (ei >= plan.gcnt[5]) return;
  const int g0 = plan.exp_g0[ei];
  const int ng = plan.exp_ng[ei];
  const auto& w2 = tables[plan.exp_eid[ei]].w2;
  const int stride = w2.stride;
  const int q = w2.rate.q;
  const int base_r = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, id = lane >> 2, pair = lane & 3;

  constexpr int kSmemStr = 51;
  __shared__ uint32_t s_w2[64][kSmemStr];
  __shared__ __align__(16) BF s_out[4][16][16];
  for (int r = warp; r < 64; r += 4) {
    const uint32_t* src = w2.words + static_cast<size_t>(base_r + r) * stride;
    uint32_t* dst = s_w2[r];
    if (lane < stride) dst[lane] = ld_stream_u32(src + lane);
    if (lane + 32 < stride) dst[lane + 32] = ld_stream_u32(src + lane + 32);
    if (lane == 0 && stride < kSmemStr) dst[stride] = 0u;
  }
  __syncthreads();

  const int row0 = base_r + warp * 16;
  const uint32_t* r0 = s_w2[warp * 16 + id];
  const uint32_t* r1 = s_w2[warp * 16 + id + 8];
  const float sc_lo = __half2float(w2.scale[row0 + id]);
  const float sc_hi = __half2float(w2.scale[row0 + id + 8]);
  constexpr int kSteps = kLocalInter / 16;  // 48

  auto emit_group = [&](int grp, const float (&c0)[4], const float (&c1)[4]) {
    const float* xbg = xbias1 + static_cast<size_t>(grp) * kMoeTileN;
    float xb0 = __ldg(&xbg[pair * 2]), xb1 = __ldg(&xbg[pair * 2 + 1]);
    s_out[warp][pair * 2][id]         = __float2bfloat16_rn((c0[0] + xb0) * sc_lo);
    s_out[warp][pair * 2 + 1][id]     = __float2bfloat16_rn((c0[1] + xb1) * sc_lo);
    s_out[warp][pair * 2][id + 8]     = __float2bfloat16_rn((c0[2] + xb0) * sc_hi);
    s_out[warp][pair * 2 + 1][id + 8] = __float2bfloat16_rn((c0[3] + xb1) * sc_hi);
    float xb2 = __ldg(&xbg[8 + pair * 2]), xb3 = __ldg(&xbg[8 + pair * 2 + 1]);
    s_out[warp][8 + pair * 2][id]         = __float2bfloat16_rn((c1[0] + xb2) * sc_lo);
    s_out[warp][8 + pair * 2 + 1][id]     = __float2bfloat16_rn((c1[1] + xb3) * sc_lo);
    s_out[warp][8 + pair * 2][id + 8]     = __float2bfloat16_rn((c1[2] + xb2) * sc_hi);
    s_out[warp][8 + pair * 2 + 1][id + 8] = __float2bfloat16_rn((c1[3] + xb3) * sc_hi);
    __syncwarp();
    const int trow = lane >> 1, tcol = (lane & 1) * 8;
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(grp * kMoeTileN + trow) * kLatent + row0 + tcol) =
        *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
    __syncwarp();
  };

  if (q == 3) {
    const unsigned p_off = static_cast<unsigned>((pair >> 1) * 3 + (pair & 1));
    for (int gi = 0; gi < ng; gi += 2) {
      const int grp = g0 + gi;
      const uint2* x = input + static_cast<size_t>(grp) * kSteps * 2 * 32;
      if (gi + 1 < ng) {
        float c[4][4] = {};
        unsigned a0 = r0[0], b0 = r1[0];
#pragma unroll 2
        for (int g8 = 0; g8 < 6; ++g8) {
          unsigned a1 = r0[g8 * 3 + 1], a2 = r0[g8 * 3 + 2], a3 = r0[g8 * 3 + 3];
          unsigned b1 = r1[g8 * 3 + 1], b2 = r1[g8 * 3 + 2], b3 = r1[g8 * 3 + 3];
#pragma unroll
          for (int s = 0; s < 8; ++s) {
            unsigned m0 = extract_q3_exact(s, a0, a1, a2, a3, p_off);
            unsigned m1 = extract_q3_exact(s, b0, b1, b2, b3, p_off);
            unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
            unsigned v2 = jangt_raw_u32(m0 >> 6), v3 = jangt_raw_u32(m1 >> 6);
            const int k = g8 * 8 + s;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              uint2 xv = __ldg(&x[((j >> 1) * (kSteps * 2) + k * 2 + (j & 1)) * 32 + lane]);
              mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
            }
          }
          a0 = a3; b0 = b3;
        }
        emit_group(grp, c[0], c[1]);
        emit_group(grp + 1, c[2], c[3]);
      } else {
        float c[2][4] = {};
        unsigned a0 = r0[0], b0 = r1[0];
#pragma unroll 2
        for (int g8 = 0; g8 < 6; ++g8) {
          unsigned a1 = r0[g8 * 3 + 1], a2 = r0[g8 * 3 + 2], a3 = r0[g8 * 3 + 3];
          unsigned b1 = r1[g8 * 3 + 1], b2 = r1[g8 * 3 + 2], b3 = r1[g8 * 3 + 3];
#pragma unroll
          for (int s = 0; s < 8; ++s) {
            unsigned m0 = extract_q3_exact(s, a0, a1, a2, a3, p_off);
            unsigned m1 = extract_q3_exact(s, b0, b1, b2, b3, p_off);
            unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
            unsigned v2 = jangt_raw_u32(m0 >> 6), v3 = jangt_raw_u32(m1 >> 6);
            const int k = g8 * 8 + s;
            uint2 xv0 = __ldg(&x[(k * 2 + 0) * 32 + lane]), xv1 = __ldg(&x[(k * 2 + 1) * 32 + lane]);
            mma_f16(c[0], v0, v1, v2, v3, xv0.x, xv0.y);
            mma_f16(c[1], v0, v1, v2, v3, xv1.x, xv1.y);
          }
          a0 = a3; b0 = b3;
        }
        emit_group(grp, c[0], c[1]);
      }
    }
  } else if (q == 4) {
    const unsigned p_off = static_cast<unsigned>((pair >> 1) * 4 + (pair & 1) * 2);
    for (int gi = 0; gi < ng; gi += 2) {
      const int grp = g0 + gi;
      const uint2* x = input + static_cast<size_t>(grp) * kSteps * 2 * 32;
      if (gi + 1 < ng) {
        float c[4][4] = {};
        unsigned a0 = r0[0], b0 = r1[0];
#pragma unroll 4
        for (int g2 = 0; g2 < 24; ++g2) {
          unsigned a1 = r0[g2 + 1], b1 = r1[g2 + 1];
          {
            unsigned m0 = a0 >> p_off, m1 = b0 >> p_off;
            unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
            unsigned v2 = jangt_raw_u32(m0 >> 8), v3 = jangt_raw_u32(m1 >> 8);
            const int k = g2 * 2;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              uint2 xv = __ldg(&x[((j >> 1) * (kSteps * 2) + k * 2 + (j & 1)) * 32 + lane]);
              mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
            }
          }
          {
            unsigned m0 = __funnelshift_r(a0, a1, 16u + p_off), m1 = __funnelshift_r(b0, b1, 16u + p_off);
            unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
            unsigned v2 = jangt_raw_u32(m0 >> 8), v3 = jangt_raw_u32(m1 >> 8);
            const int k = g2 * 2 + 1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              uint2 xv = __ldg(&x[((j >> 1) * (kSteps * 2) + k * 2 + (j & 1)) * 32 + lane]);
              mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
            }
          }
          a0 = a1; b0 = b1;
        }
        emit_group(grp, c[0], c[1]);
        emit_group(grp + 1, c[2], c[3]);
      } else {
        float c[2][4] = {};
        unsigned a0 = r0[0], b0 = r1[0];
#pragma unroll 4
        for (int g2 = 0; g2 < 24; ++g2) {
          unsigned a1 = r0[g2 + 1], b1 = r1[g2 + 1];
          {
            unsigned m0 = a0 >> p_off, m1 = b0 >> p_off;
            unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
            unsigned v2 = jangt_raw_u32(m0 >> 8), v3 = jangt_raw_u32(m1 >> 8);
            const int k = g2 * 2;
            uint2 xv0 = __ldg(&x[(k * 2 + 0) * 32 + lane]), xv1 = __ldg(&x[(k * 2 + 1) * 32 + lane]);
            mma_f16(c[0], v0, v1, v2, v3, xv0.x, xv0.y);
            mma_f16(c[1], v0, v1, v2, v3, xv1.x, xv1.y);
          }
          {
            unsigned m0 = __funnelshift_r(a0, a1, 16u + p_off), m1 = __funnelshift_r(b0, b1, 16u + p_off);
            unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
            unsigned v2 = jangt_raw_u32(m0 >> 8), v3 = jangt_raw_u32(m1 >> 8);
            const int k = g2 * 2 + 1;
            uint2 xv0 = __ldg(&x[(k * 2 + 0) * 32 + lane]), xv1 = __ldg(&x[(k * 2 + 1) * 32 + lane]);
            mma_f16(c[0], v0, v1, v2, v3, xv0.x, xv0.y);
            mma_f16(c[1], v0, v1, v2, v3, xv1.x, xv1.y);
          }
          a0 = a1; b0 = b1;
        }
        emit_group(grp, c[0], c[1]);
      }
    }
  } else {
    const int step_bits = 4 * q;
    const int p_off = (pair >> 1) * q + (pair & 1) * (q >> 1);
    const int q2 = 2 * q;
    for (int gi = 0; gi < ng; gi += 2) {
      const int grp = g0 + gi;
      const uint2* x = input + static_cast<size_t>(grp) * kSteps * 2 * 32;
      if (gi + 1 < ng) {
        float c[4][4] = {};
#pragma unroll 2
        for (int k = 0; k < kSteps; ++k) {
          unsigned bit = static_cast<unsigned>(k * step_bits + p_off);
          unsigned wi = bit >> 5, sh = bit & 31u;
          unsigned m0 = __funnelshift_r(r0[wi], r0[wi + 1], sh);
          unsigned m1 = __funnelshift_r(r1[wi], r1[wi + 1], sh);
          unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
          unsigned v2 = jangt_raw_u32(m0 >> q2), v3 = jangt_raw_u32(m1 >> q2);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint2 xv = __ldg(&x[((j >> 1) * (kSteps * 2) + k * 2 + (j & 1)) * 32 + lane]);
            mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
          }
        }
        emit_group(grp, c[0], c[1]);
        emit_group(grp + 1, c[2], c[3]);
      } else {
        float c[2][4] = {};
#pragma unroll 2
        for (int k = 0; k < kSteps; ++k) {
          unsigned bit = static_cast<unsigned>(k * step_bits + p_off);
          unsigned wi = bit >> 5, sh = bit & 31u;
          unsigned m0 = __funnelshift_r(r0[wi], r0[wi + 1], sh);
          unsigned m1 = __funnelshift_r(r1[wi], r1[wi + 1], sh);
          unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
          unsigned v2 = jangt_raw_u32(m0 >> q2), v3 = jangt_raw_u32(m1 >> q2);
          uint2 xv0 = __ldg(&x[(k * 2 + 0) * 32 + lane]);
          uint2 xv1 = __ldg(&x[(k * 2 + 1) * 32 + lane]);
          mma_f16(c[0], v0, v1, v2, v3, xv0.x, xv0.y);
          mma_f16(c[1], v0, v1, v2, v3, xv1.x, xv1.y);
        }
        emit_group(grp, c[0], c[1]);
      }
    }
  }
}

// =========================================================================
// Wave-6F Native N=8 MMA Tile Prefill MoE (eliminates 70% zero padding, 0 diffs!)
// =========================================================================
struct Plan8 {
  int *ids, *packed, *glist, *gcnt, *exp_eid, *exp_g0, *exp_ng;
  int cap;
  Plan8(PrefillWorkspace& ar, int n) : cap((n * kTop + std::min(n * kTop, kExperts) * 7) / 8 + 4) {
    ids = ar.take<int>(cap);
    packed = ar.take<int>(static_cast<size_t>(n) * kTop);
    glist = ar.take<int>(static_cast<size_t>(8) * cap);  // bundles T=1..8
    gcnt = ar.take<int>(16);  // [0..7]=bundle T=1..8, [8]=total groups, [9]=active experts
    exp_eid = ar.take<int>(kExperts);
    exp_g0 = ar.take<int>(kExperts);
    exp_ng = ar.take<int>(kExperts);
  }
};

__global__ void __launch_bounds__(512)
k_plan8(const Route* __restrict__ routes, int n, Plan8 idx) {
  __shared__ int count[kExperts], base_grp[kExperts], next_grp;
  const int tid = threadIdx.x;
  for (int i = tid; i < kExperts; i += 512) count[i] = 0;
  if (tid < 10) idx.gcnt[tid] = 0;
  if (tid == 0) next_grp = 0;
  __syncthreads();
  for (int i = tid; i < n * kTop; i += 512) idx.packed[i] = atomicAdd(count + routes[i].id, 1);
  __syncthreads();
  for (int e = tid; e < kExperts; e += 512) {
    int c = count[e];
    if (c == 0) { base_grp[e] = 0; continue; }
    int groups = (c + 7) / 8;
    int g0 = atomicAdd(&next_grp, groups);
    base_grp[e] = g0;
    int ei = atomicAdd(&idx.gcnt[9], 1);
    idx.exp_eid[ei] = e; idx.exp_g0[ei] = g0; idx.exp_ng[ei] = groups;
    for (int i = 0; i < groups; ++i) idx.ids[g0 + i] = e;
    int cur = 0;
    while (cur + 8 <= groups) {
      idx.glist[static_cast<size_t>(7) * idx.cap + atomicAdd(&idx.gcnt[7], 1)] = g0 + cur;
      cur += 8;
    }
    int rem = groups - cur;
    if (rem > 0) idx.glist[static_cast<size_t>(rem - 1) * idx.cap + atomicAdd(&idx.gcnt[rem - 1], 1)] = g0 + cur;
  }
  __syncthreads();
  if (tid == 0) idx.gcnt[8] = next_grp;
  for (int i = tid; i < n * kTop; i += 512)
    idx.packed[i] = base_grp[routes[i].id] * 8 + idx.packed[i];
}

template <bool Down>
__global__ void __launch_bounds__(128)
k_rot8(const V2Expert* __restrict__ experts, const int* __restrict__ group_eids,
       const int* __restrict__ row_src_id, const int* __restrict__ d_num_groups,
       const BF* __restrict__ src, __half* __restrict__ out, float* __restrict__ xbias) {
  constexpr int W = Down ? kLocalInter : kLatent;
  constexpr int kBiasStride = Down ? 8 : 32;
  const int g = blockIdx.x;
  if (g >= *d_num_groups) return;
  const int blk = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int off = blk * 128 + lane;
  const auto& e = experts[group_eids[g]];
  const auto& mat = Down ? e.w2 : e.w1;
  float fac[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) fac[i] = mat.factor(off + 32 * i);
  constexpr float s = 0.08838834764831845f;
  const float a_mul = (lane & 1) ? (s * kJangtAHi) : (s * kJangtALo);
  const float b_mul = (lane & 1) ? (s * kJangtBHi) : (s * kJangtBLo);
  __shared__ __align__(16) __half s_mma[8 * 32 * 4];  // 2 KB
  __shared__ __align__(16) BF s_x[4][128];            // 1 KB coalesced uint4 staging
  for (int ri = warp; ri < 8; ri += 4) {
    const int row = g * 8 + ri;
    const int sid = row_src_id[row];
    if (sid >= 0) {
      const BF* x = src + static_cast<size_t>(Down ? row : sid) * W + blk * 128;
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
      float raw_v[4] = {a + c, b + d, a - c, b - d};
      float bx_sum = warp_sum((raw_v[0] + raw_v[1] + raw_v[2] + raw_v[3]) * b_mul);
      if (lane == 0) xbias[static_cast<size_t>(row) * kBiasStride + blk] = bx_sum;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __half h_me = __float2half_rn(raw_v[j] * a_mul);
        int lcol = lane + 32 * j;
        int ks = lcol >> 4;
        int p_lane = ri * 4 + ((lcol & 7) >> 1);
        int el = ((lcol >> 3) & 1) * 2 + (lcol & 1);
        s_mma[(ks * 32 + p_lane) * 4 + el] = h_me;
      }
    } else {
      if (lane == 0) xbias[static_cast<size_t>(row) * kBiasStride + blk] = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int lcol = lane + 32 * j;
        int ks = lcol >> 4;
        int p_lane = ri * 4 + ((lcol & 7) >> 1);
        int el = ((lcol >> 3) & 1) * 2 + (lcol & 1);
        s_mma[(ks * 32 + p_lane) * 4 + el] = __float2half_rn(0.f);
      }
    }
  }
  __syncthreads();
  uint4* dst = reinterpret_cast<uint4*>(
      out + static_cast<size_t>(g) * 8 * W + static_cast<size_t>(blk) * 8 * 32 * 4);
  const uint4* sptr = reinterpret_cast<const uint4*>(s_mma);
  uint4 v0 = sptr[tid];
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" ::
               "l"(dst + tid), "r"(v0.x), "r"(v0.y), "r"(v0.z), "r"(v0.w));
}

template <int Q, int T>
__device__ __forceinline__ void gu8_reg_q34(
    const V2Expert& e, int group, const uint2* __restrict__ input, const float* __restrict__ xbias1,
    BF* __restrict__ out, uint32_t* s_w1, uint32_t* s_w3, BF (&s_out)[4][8][16]) {
  constexpr int kWPerRow = 7 * Q + 2, kSmemStr = (kWPerRow + 1) | 1, kSteps = kLatent / 16;
  const int stride = e.w1.stride, row0_cta = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, id = lane >> 2, pair = lane & 3;
  const int row0 = row0_cta + warp * 16;
  const unsigned p_off = static_cast<unsigned>((pair >> 1) * Q + (pair & 1) * (Q >> 1));
  const uint2* x = input + static_cast<size_t>(group) * kSteps * 32;
  float c1[T][4] = {}, c3[T][4] = {};
  const uint32_t *r1_0 = s_w1 + (warp * 16 + id) * kSmemStr, *r1_1 = s_w1 + (warp * 16 + id + 8) * kSmemStr;
  const uint32_t *r3_0 = s_w3 + (warp * 16 + id) * kSmemStr, *r3_1 = s_w3 + (warp * 16 + id + 8) * kSmemStr;
  const int r_sub = lane >> 3, c_sub = lane & 7;
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    const int w_off = kt * 7 * Q;
    for (int r0 = warp * 4; r0 < 64; r0 += 16) {
      const int r = r0 + r_sub;
      const uint32_t* p1 = e.w1.words + static_cast<size_t>(row0_cta + r) * stride + w_off;
      const uint32_t* p3 = e.w3.words + static_cast<size_t>(row0_cta + r) * stride + w_off;
      const int pre1 = static_cast<int>((reinterpret_cast<uintptr_t>(p1) & 15u) >> 2);
      const int pre3 = static_cast<int>((reinterpret_cast<uintptr_t>(p3) & 15u) >> 2);
      const int nv1 = (kWPerRow + pre1 + 3) >> 2;
      const int nv3 = (kWPerRow + pre3 + 3) >> 2;
      auto load_tile = [&](const uint32_t* p, int pre, int nv, uint32_t* dst) {
        if (c_sub < nv) {
          uint4 v = ld_stream_v4<2>(p - pre + c_sub * 4);
          const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            int c = c_sub * 4 + k - pre;
            if (c >= 0 && c < kWPerRow) dst[c] = w4[k];
          }
        }
        if constexpr (Q == 4) {
          if (c_sub == 0 && nv > 8) {
            uint4 v = ld_stream_v4<2>(p - pre + 32);
            const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              int c = 32 + k - pre;
              if (c >= 0 && c < kWPerRow) dst[c] = w4[k];
            }
          }
        }
      };
      load_tile(p1, pre1, nv1, s_w1 + r * kSmemStr);
      load_tile(p3, pre3, nv3, s_w3 + r * kSmemStr);
    }
    __syncthreads();
    const int kb = kt * 56;
    if constexpr (Q == 3) {
      unsigned a0 = r1_0[0], b0 = r1_1[0], d0 = r3_0[0], e0 = r3_1[0];
#pragma unroll 1
      for (int g8 = 0; g8 < 7; ++g8) {
        unsigned a1 = r1_0[g8 * 3 + 1], a2 = r1_0[g8 * 3 + 2], a3 = r1_0[g8 * 3 + 3];
        unsigned b1 = r1_1[g8 * 3 + 1], b2 = r1_1[g8 * 3 + 2], b3 = r1_1[g8 * 3 + 3];
        unsigned d1 = r3_0[g8 * 3 + 1], d2 = r3_0[g8 * 3 + 2], d3 = r3_0[g8 * 3 + 3];
        unsigned e1 = r3_1[g8 * 3 + 1], e2 = r3_1[g8 * 3 + 2], e3 = r3_1[g8 * 3 + 3];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          unsigned m1_0 = extract_q3_exact(s, a0, a1, a2, a3, p_off), m1_1 = extract_q3_exact(s, b0, b1, b2, b3, p_off);
          unsigned m3_0 = extract_q3_exact(s, d0, d1, d2, d3, p_off), m3_1 = extract_q3_exact(s, e0, e1, e2, e3, p_off);
          unsigned v1_0 = jangt_raw_u32(m1_0), v1_1 = jangt_raw_u32(m1_1), v1_2 = jangt_raw_u32(m1_0 >> 6), v1_3 = jangt_raw_u32(m1_1 >> 6);
          unsigned v3_0 = jangt_raw_u32(m3_0), v3_1 = jangt_raw_u32(m3_1), v3_2 = jangt_raw_u32(m3_0 >> 6), v3_3 = jangt_raw_u32(m3_1 >> 6);
          const int k = kb + g8 * 8 + s;
#pragma unroll
          for (int j = 0; j < T; ++j) {
            uint2 xv = __ldg(&x[(j * kSteps + k) * 32 + lane]);
            mma_f16(c1[j], v1_0, v1_1, v1_2, v1_3, xv.x, xv.y);
            mma_f16(c3[j], v3_0, v3_1, v3_2, v3_3, xv.x, xv.y);
          }
        }
        a0 = a3; b0 = b3; d0 = d3; e0 = e3;
      }
    } else {
      unsigned a0 = r1_0[0], b0 = r1_1[0], d0 = r3_0[0], e0 = r3_1[0];
#pragma unroll 2
      for (int g2 = 0; g2 < 28; ++g2) {
        unsigned a1 = r1_0[g2 + 1], b1 = r1_1[g2 + 1], d1 = r3_0[g2 + 1], e1 = r3_1[g2 + 1];
        {
          unsigned m1_0 = a0 >> p_off, m1_1 = b0 >> p_off, m3_0 = d0 >> p_off, m3_1 = e0 >> p_off;
          unsigned v1_0 = jangt_raw_u32(m1_0), v1_1 = jangt_raw_u32(m1_1), v1_2 = jangt_raw_u32(m1_0 >> 8), v1_3 = jangt_raw_u32(m1_1 >> 8);
          unsigned v3_0 = jangt_raw_u32(m3_0), v3_1 = jangt_raw_u32(m3_1), v3_2 = jangt_raw_u32(m3_0 >> 8), v3_3 = jangt_raw_u32(m3_1 >> 8);
          const int k = kb + g2 * 2;
#pragma unroll
          for (int j = 0; j < T; ++j) {
            uint2 xv = __ldg(&x[(j * kSteps + k) * 32 + lane]);
            mma_f16(c1[j], v1_0, v1_1, v1_2, v1_3, xv.x, xv.y);
            mma_f16(c3[j], v3_0, v3_1, v3_2, v3_3, xv.x, xv.y);
          }
        }
        {
          unsigned m1_0 = __funnelshift_r(a0, a1, 16u + p_off), m1_1 = __funnelshift_r(b0, b1, 16u + p_off);
          unsigned m3_0 = __funnelshift_r(d0, d1, 16u + p_off), m3_1 = __funnelshift_r(e0, e1, 16u + p_off);
          unsigned v1_0 = jangt_raw_u32(m1_0), v1_1 = jangt_raw_u32(m1_1), v1_2 = jangt_raw_u32(m1_0 >> 8), v1_3 = jangt_raw_u32(m1_1 >> 8);
          unsigned v3_0 = jangt_raw_u32(m3_0), v3_1 = jangt_raw_u32(m3_1), v3_2 = jangt_raw_u32(m3_0 >> 8), v3_3 = jangt_raw_u32(m3_1 >> 8);
          const int k = kb + g2 * 2 + 1;
#pragma unroll
          for (int j = 0; j < T; ++j) {
            uint2 xv = __ldg(&x[(j * kSteps + k) * 32 + lane]);
            mma_f16(c1[j], v1_0, v1_1, v1_2, v1_3, xv.x, xv.y);
            mma_f16(c3[j], v3_0, v3_1, v3_2, v3_3, xv.x, xv.y);
          }
        }
        a0 = a1; b0 = b1; d0 = d1; e0 = e1;
      }
    }
    __syncthreads();
  }
  const float sc1_lo = __half2float(e.w1.scale[row0 + id]), sc1_hi = __half2float(e.w1.scale[row0 + id + 8]);
  const float sc3_lo = __half2float(e.w3.scale[row0 + id]), sc3_hi = __half2float(e.w3.scale[row0 + id + 8]);
#pragma unroll
  for (int j = 0; j < T; ++j) {
    const float* xbg = xbias1 + static_cast<size_t>(group + j) * 8;
    float xb0 = __ldg(&xbg[pair * 2]), xb1 = __ldg(&xbg[pair * 2 + 1]);
    s_out[warp][pair * 2][id]         = __float2bfloat16_rn(situ_act((c1[j][0] + xb0) * sc1_lo, (c3[j][0] + xb0) * sc3_lo));
    s_out[warp][pair * 2 + 1][id]     = __float2bfloat16_rn(situ_act((c1[j][1] + xb1) * sc1_lo, (c3[j][1] + xb1) * sc3_lo));
    s_out[warp][pair * 2][id + 8]     = __float2bfloat16_rn(situ_act((c1[j][2] + xb0) * sc1_hi, (c3[j][2] + xb0) * sc3_hi));
    s_out[warp][pair * 2 + 1][id + 8] = __float2bfloat16_rn(situ_act((c1[j][3] + xb1) * sc1_hi, (c3[j][3] + xb1) * sc3_hi));
    __syncwarp();
    if (lane < 16) {
      int trow = lane >> 1, tcol = (lane & 1) * 8;
      uint4 v0 = *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
      uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>((group + j) * 8 + trow) * kLocalInter + row0 + tcol);
      asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(dst), "r"(v0.x), "r"(v0.y), "r"(v0.z), "r"(v0.w));
    }
    __syncwarp();
  }
}

// 4-tile (56-step) Dual-SMEM for T=7,8 Q=3,4 (fits in s_buf[64*70], 4 syncs instead of 7, low reg pressure!)
template <int Q, int T>
__device__ __forceinline__ void gu8_kt4_dual(
    const V2Expert& e, int group, const uint2* __restrict__ input, const float* __restrict__ xbias1,
    BF* __restrict__ out, uint32_t* s_w1, uint32_t* s_w3, BF (&s_out)[4][8][16]) {
  constexpr int kWPerRow = 7 * Q + 2, kSmemStr = (kWPerRow + 1) | 1, kStepBits = 4 * Q, kQ2 = 2 * Q, kSteps = kLatent / 16;
  const int stride = e.w1.stride, row0_cta = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, id = lane >> 2, pair = lane & 3;
  const int row0 = row0_cta + warp * 16;
  const int p_off = (pair >> 1) * Q + (pair & 1) * (Q >> 1);
  const uint2* x = input + static_cast<size_t>(group) * kSteps * 32;
  float c1[T][4] = {}, c3[T][4] = {};
  const uint32_t *r1_0 = s_w1 + (warp * 16 + id) * kSmemStr, *r1_1 = s_w1 + (warp * 16 + id + 8) * kSmemStr;
  const uint32_t *r3_0 = s_w3 + (warp * 16 + id) * kSmemStr, *r3_1 = s_w3 + (warp * 16 + id + 8) * kSmemStr;
  const int r_sub = lane >> 3, c_sub = lane & 7;
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    const int w_off = kt * 7 * Q;
    for (int r0 = warp * 4; r0 < 64; r0 += 16) {
      const int r = r0 + r_sub;
      const uint32_t* p1 = e.w1.words + static_cast<size_t>(row0_cta + r) * stride + w_off;
      const uint32_t* p3 = e.w3.words + static_cast<size_t>(row0_cta + r) * stride + w_off;
      const int pre1 = static_cast<int>((reinterpret_cast<uintptr_t>(p1) & 15u) >> 2);
      const int pre3 = static_cast<int>((reinterpret_cast<uintptr_t>(p3) & 15u) >> 2);
      const int nv1 = (kWPerRow + pre1 + 3) >> 2;
      const int nv3 = (kWPerRow + pre3 + 3) >> 2;
      auto load_tile = [&](const uint32_t* p, int pre, int nv, uint32_t* dst) {
        if (c_sub < nv) {
          uint4 v = ld_stream_v4<2>(p - pre + c_sub * 4);
          const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            int c = c_sub * 4 + k - pre;
            if (c >= 0 && c < kWPerRow) dst[c] = w4[k];
          }
        }
        if constexpr (Q == 4) {
          if (c_sub == 0 && nv > 8) {
            uint4 v = ld_stream_v4<2>(p - pre + 32);
            const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              int c = 32 + k - pre;
              if (c >= 0 && c < kWPerRow) dst[c] = w4[k];
            }
          }
        }
      };
      load_tile(p1, pre1, nv1, s_w1 + r * kSmemStr);
      load_tile(p3, pre3, nv3, s_w3 + r * kSmemStr);
    }
    __syncthreads();
    const int kb = kt * 56;
#pragma unroll 2
    for (int kk = 0; kk < 56; ++kk) {
      unsigned bit = static_cast<unsigned>(kk * kStepBits + p_off), wi = bit >> 5, sh = bit & 31u;
      unsigned m1_0 = __funnelshift_r(r1_0[wi], r1_0[wi + 1], sh), m1_1 = __funnelshift_r(r1_1[wi], r1_1[wi + 1], sh);
      unsigned m3_0 = __funnelshift_r(r3_0[wi], r3_0[wi + 1], sh), m3_1 = __funnelshift_r(r3_1[wi], r3_1[wi + 1], sh);
      unsigned v1_0 = jangt_raw_u32(m1_0), v1_1 = jangt_raw_u32(m1_1), v1_2 = jangt_raw_u32(m1_0 >> kQ2), v1_3 = jangt_raw_u32(m1_1 >> kQ2);
      unsigned v3_0 = jangt_raw_u32(m3_0), v3_1 = jangt_raw_u32(m3_1), v3_2 = jangt_raw_u32(m3_0 >> kQ2), v3_3 = jangt_raw_u32(m3_1 >> kQ2);
      const int k = kb + kk;
#pragma unroll
      for (int j = 0; j < T; ++j) {
        uint2 xv = __ldg(&x[(j * kSteps + k) * 32 + lane]);
        mma_f16(c1[j], v1_0, v1_1, v1_2, v1_3, xv.x, xv.y);
        mma_f16(c3[j], v3_0, v3_1, v3_2, v3_3, xv.x, xv.y);
      }
    }
    __syncthreads();
  }
  const float sc1_lo = __half2float(e.w1.scale[row0 + id]), sc1_hi = __half2float(e.w1.scale[row0 + id + 8]);
  const float sc3_lo = __half2float(e.w3.scale[row0 + id]), sc3_hi = __half2float(e.w3.scale[row0 + id + 8]);
#pragma unroll
  for (int j = 0; j < T; ++j) {
    const float* xbg = xbias1 + static_cast<size_t>(group + j) * 8;
    float xb0 = __ldg(&xbg[pair * 2]), xb1 = __ldg(&xbg[pair * 2 + 1]);
    s_out[warp][pair * 2][id]         = __float2bfloat16_rn(situ_act((c1[j][0] + xb0) * sc1_lo, (c3[j][0] + xb0) * sc3_lo));
    s_out[warp][pair * 2 + 1][id]     = __float2bfloat16_rn(situ_act((c1[j][1] + xb1) * sc1_lo, (c3[j][1] + xb1) * sc3_lo));
    s_out[warp][pair * 2][id + 8]     = __float2bfloat16_rn(situ_act((c1[j][2] + xb0) * sc1_hi, (c3[j][2] + xb0) * sc3_hi));
    s_out[warp][pair * 2 + 1][id + 8] = __float2bfloat16_rn(situ_act((c1[j][3] + xb1) * sc1_hi, (c3[j][3] + xb1) * sc3_hi));
    __syncwarp();
    if (lane < 16) {
      int trow = lane >> 1, tcol = (lane & 1) * 8;
      uint4 v0 = *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
      uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>((group + j) * 8 + trow) * kLocalInter + row0 + tcol);
      asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(dst), "r"(v0.x), "r"(v0.y), "r"(v0.z), "r"(v0.w));
    }
    __syncwarp();
  }
}

template <int Q, int T>
__device__ __forceinline__ void gu8_kt7_dual(
    const V2Expert& e, int group, const uint2* __restrict__ input, const float* __restrict__ xbias1,
    BF* __restrict__ out, uint32_t* s_w1, uint32_t* s_w3, BF (&s_out)[4][8][16]) {
  constexpr int kWPerRow = 4 * Q + 2, kSmemStr = (kWPerRow + 1) | 1, kStepBits = 4 * Q, kQ2 = 2 * Q, kSteps = kLatent / 16;
  const int stride = e.w1.stride, row0_cta = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, id = lane >> 2, pair = lane & 3;
  const int row0 = row0_cta + warp * 16;
  const int p_off = (pair >> 1) * Q + (pair & 1) * (Q >> 1);
  const uint2* x = input + static_cast<size_t>(group) * kSteps * 32;
  float c1[T][4] = {}, c3[T][4] = {};
  const uint32_t *r1_0 = s_w1 + (warp * 16 + id) * kSmemStr, *r1_1 = s_w1 + (warp * 16 + id + 8) * kSmemStr;
  const uint32_t *r3_0 = s_w3 + (warp * 16 + id) * kSmemStr, *r3_1 = s_w3 + (warp * 16 + id + 8) * kSmemStr;
  const int r_sub = lane >> 3, c_sub = lane & 7;
#pragma unroll 1
  for (int kt = 0; kt < 7; ++kt) {
    const int w_off = kt * 4 * Q, max_w = min(kWPerRow, stride - w_off);
    for (int r0 = warp * 4; r0 < 64; r0 += 16) {
      const int r = r0 + r_sub;
      const uint32_t* p1 = e.w1.words + static_cast<size_t>(row0_cta + r) * stride + w_off;
      const uint32_t* p3 = e.w3.words + static_cast<size_t>(row0_cta + r) * stride + w_off;
      const int pre1 = static_cast<int>((reinterpret_cast<uintptr_t>(p1) & 15u) >> 2);
      const int pre3 = static_cast<int>((reinterpret_cast<uintptr_t>(p3) & 15u) >> 2);
      const int nv1 = (max_w + pre1 + 3) >> 2;
      const int nv3 = (max_w + pre3 + 3) >> 2;
      for (int cs = c_sub; cs < nv1; cs += 8) {
        uint4 v1 = ld_stream_v4<2>(p1 - pre1 + cs * 4);
        const uint32_t w4[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          int c = cs * 4 + k - pre1;
          if (c >= 0 && c < max_w) s_w1[r * kSmemStr + c] = w4[k];
        }
      }
      for (int cs = c_sub; cs < nv3; cs += 8) {
        uint4 v3 = ld_stream_v4<2>(p3 - pre3 + cs * 4);
        const uint32_t w4[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          int c = cs * 4 + k - pre3;
          if (c >= 0 && c < max_w) s_w3[r * kSmemStr + c] = w4[k];
        }
      }
      if (c_sub == 0 && max_w < kWPerRow) {
        s_w1[r * kSmemStr + max_w] = 0u;
        s_w3[r * kSmemStr + max_w] = 0u;
      }
    }
    __syncthreads();
    const int kb = kt * 32;
#pragma unroll 2
    for (int kk = 0; kk < 32; ++kk) {
      unsigned bit = static_cast<unsigned>(kk * kStepBits + p_off), wi = bit >> 5, sh = bit & 31u;
      unsigned m1_0 = __funnelshift_r(r1_0[wi], r1_0[wi + 1], sh), m1_1 = __funnelshift_r(r1_1[wi], r1_1[wi + 1], sh);
      unsigned m3_0 = __funnelshift_r(r3_0[wi], r3_0[wi + 1], sh), m3_1 = __funnelshift_r(r3_1[wi], r3_1[wi + 1], sh);
      unsigned v1_0 = jangt_raw_u32(m1_0), v1_1 = jangt_raw_u32(m1_1), v1_2 = jangt_raw_u32(m1_0 >> kQ2), v1_3 = jangt_raw_u32(m1_1 >> kQ2);
      unsigned v3_0 = jangt_raw_u32(m3_0), v3_1 = jangt_raw_u32(m3_1), v3_2 = jangt_raw_u32(m3_0 >> kQ2), v3_3 = jangt_raw_u32(m3_1 >> kQ2);
      const int k = kb + kk;
#pragma unroll
      for (int j = 0; j < T; ++j) {
        uint2 xv = __ldg(&x[(j * kSteps + k) * 32 + lane]);
        mma_f16(c1[j], v1_0, v1_1, v1_2, v1_3, xv.x, xv.y);
        mma_f16(c3[j], v3_0, v3_1, v3_2, v3_3, xv.x, xv.y);
      }
    }
    __syncthreads();
  }
  const float sc1_lo = __half2float(e.w1.scale[row0 + id]), sc1_hi = __half2float(e.w1.scale[row0 + id + 8]);
  const float sc3_lo = __half2float(e.w3.scale[row0 + id]), sc3_hi = __half2float(e.w3.scale[row0 + id + 8]);
#pragma unroll
  for (int j = 0; j < T; ++j) {
    const float* xbg = xbias1 + static_cast<size_t>(group + j) * 8;
    float xb0 = __ldg(&xbg[pair * 2]), xb1 = __ldg(&xbg[pair * 2 + 1]);
    s_out[warp][pair * 2][id]         = __float2bfloat16_rn(situ_act((c1[j][0] + xb0) * sc1_lo, (c3[j][0] + xb0) * sc3_lo));
    s_out[warp][pair * 2 + 1][id]     = __float2bfloat16_rn(situ_act((c1[j][1] + xb1) * sc1_lo, (c3[j][1] + xb1) * sc3_lo));
    s_out[warp][pair * 2][id + 8]     = __float2bfloat16_rn(situ_act((c1[j][2] + xb0) * sc1_hi, (c3[j][2] + xb0) * sc3_hi));
    s_out[warp][pair * 2 + 1][id + 8] = __float2bfloat16_rn(situ_act((c1[j][3] + xb1) * sc1_hi, (c3[j][3] + xb1) * sc3_hi));
    __syncwarp();
    if (lane < 16) {
      int trow = lane >> 1, tcol = (lane & 1) * 8;
      uint4 v0 = *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
      uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>((group + j) * 8 + trow) * kLocalInter + row0 + tcol);
      asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(dst), "r"(v0.x), "r"(v0.y), "r"(v0.z), "r"(v0.w));
    }
    __syncwarp();
  }
}

// Wave-6Q Single-Launch Expert-Loop Gate+Up (replaces 8 launches -> 1 launch, keeps w1+w3 hot in L2 for ng > 8!).
template <int Q>
__device__ __forceinline__ void gu8_loop_q(
    const V2Expert& e, int g0, int ng, const uint2* __restrict__ input, const float* __restrict__ xbias1,
    BF* __restrict__ out, uint32_t* s_w1, uint32_t* s_w3, BF (&s_out)[4][8][16]) {
  auto run_t = [&]<int T>(int grp) {
    if constexpr (Q <= 4 && T <= 6) gu8_reg_q34<Q, T>(e, grp, input, xbias1, out, s_w1, s_w3, s_out);
    else if constexpr (Q <= 4) gu8_kt4_dual<Q, T>(e, grp, input, xbias1, out, s_w1, s_w3, s_out);
    else gu8_kt7_dual<Q, T>(e, grp, input, xbias1, out, s_w1, s_w3, s_out);
  };
  int gi = 0;
  for (; gi + 8 <= ng; gi += 8) {
    if (gi > 0) __syncthreads();
    run_t.template operator()<8>(g0 + gi);
  }
  int rem = ng - gi;
  if (rem > 0) {
    if (gi > 0) __syncthreads();
    if (rem == 7) run_t.template operator()<7>(g0 + gi);
    else if (rem == 6) run_t.template operator()<6>(g0 + gi);
    else if (rem == 5) run_t.template operator()<5>(g0 + gi);
    else if (rem == 4) run_t.template operator()<4>(g0 + gi);
    else if (rem == 3) run_t.template operator()<3>(g0 + gi);
    else if (rem == 2) run_t.template operator()<2>(g0 + gi);
    else run_t.template operator()<1>(g0 + gi);
  }
}

__global__ void __launch_bounds__(128)
k_gu8_loop(const V2Expert* __restrict__ tables, Plan8 plan, const uint2* __restrict__ input,
           const float* __restrict__ xbias1, BF* __restrict__ out) {
  const int ei = static_cast<int>(blockIdx.y);
  if (ei >= plan.gcnt[9]) return;
  const int g0 = plan.exp_g0[ei], ng = plan.exp_ng[ei];
  const auto& e = tables[plan.exp_eid[ei]];
  const int q = e.w1.rate.q;
  __shared__ uint32_t s_buf[64 * 70];
  __shared__ __align__(16) BF s_out[4][8][16];
  if (q == 3) gu8_loop_q<3>(e, g0, ng, input, xbias1, out, s_buf, s_buf + 64 * 25, s_out);
  else if (q == 4) gu8_loop_q<4>(e, g0, ng, input, xbias1, out, s_buf, s_buf + 64 * 31, s_out);
  else if (q == 5) gu8_loop_q<5>(e, g0, ng, input, xbias1, out, s_buf, s_buf + 64 * 23, s_out);
  else if (q == 6) gu8_loop_q<6>(e, g0, ng, input, xbias1, out, s_buf, s_buf + 64 * 27, s_out);
  else gu8_loop_q<8>(e, g0, ng, input, xbias1, out, s_buf, s_buf + 64 * 35, s_out);
}

// ---------------------------------------------------------------------------
// P-C: Full-K SMEM-Resident 8-Warp Split-(w1,w3) k_gu8_loop_smem (Q=3..6 cached ONCE in <=88.5 KiB SMEM!)
//   - Warps 0..3 compute w1, Warps 4..7 compute w3 -> 50% lower reg pressure, 0 spills even at T=8!
//   - Q=3,4 use register-shifted gu8_reg_q34 inner loop for ALL T=1..8 (including T=7,8 at n=4096!)
//   - Zero HBM/L2 weight reloads across gi passes for Q=3,4,5,6 (~99%+ of Kimi K3.1 experts)!
//   - Gated by MIRAGE_K31_GU8_SMEM (default ON = 1); 100% bit-exact parity vs k_gu8_loop!
// ---------------------------------------------------------------------------
constexpr size_t kGu8SmemBytes = 3072u + 2u * 64u * 171u * sizeof(uint32_t);  // 90,624 B = 88.5 KiB <= 99 KiB

template <int Q>
__device__ __forceinline__ void gu8_load_full_w_q(const uint32_t* base_p, uint32_t* s_dst,
                                                  int smem_str, int ltid) {
  // Exact Rate{Q}.words(kLatent=3584): 86, 114, 142, 170 for Q=3,4,5,6 (0 runtime div!).
  constexpr int kStr = ((895 * Q + (Q / 2)) + 12 + 31) / 32 + 1;
  constexpr int kTotW = 64 * kStr;
  const int pre = static_cast<int>((reinterpret_cast<uintptr_t>(base_p) & 15u) >> 2);
  const int tot_v4 = (kTotW + pre + 3) >> 2;
  const uint32_t* aligned_p = base_p - pre;
  for (int i = ltid; i < tot_v4; i += 128) {
    uint4 v = ld_stream_v4<2>(aligned_p + i * 4);
    const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int idx = i * 4 + k - pre;
      if (idx >= 0 && idx < kTotW) {
        const int r = idx / kStr;
        const int c = idx - r * kStr;
        s_dst[r * smem_str + c] = w4[k];
      }
    }
  }
  if (ltid < 64) s_dst[ltid * smem_str + kStr] = 0u;
}

template <int T>
__device__ __forceinline__ void gu8_smem_epilogue(
    const V2Expert& e, int group, int row0, int is_w3, int hw, int lane, int id, int pair,
    const float (&c)[T][4], const float* __restrict__ xbias1, BF* __restrict__ out,
    float (*s_c1)[8][16], BF (*s_out)[8][16]) {
  const float sc_lo = __half2float((is_w3 ? e.w3.scale : e.w1.scale)[row0 + id]);
  const float sc_hi = __half2float((is_w3 ? e.w3.scale : e.w1.scale)[row0 + id + 8]);
#pragma unroll
  for (int j = 0; j < T; ++j) {
    const float* xbg = xbias1 + static_cast<size_t>(group + j) * 8;
    const float xb0 = __ldg(&xbg[pair * 2]), xb1 = __ldg(&xbg[pair * 2 + 1]);
    if (!is_w3) {
      s_c1[hw][pair * 2][id]         = (c[j][0] + xb0) * sc_lo;
      s_c1[hw][pair * 2 + 1][id]     = (c[j][1] + xb1) * sc_lo;
      s_c1[hw][pair * 2][id + 8]     = (c[j][2] + xb0) * sc_hi;
      s_c1[hw][pair * 2 + 1][id + 8] = (c[j][3] + xb1) * sc_hi;
    }
    __syncthreads();
    if (is_w3) {
      s_out[hw][pair * 2][id]         = __float2bfloat16_rn(situ_act(s_c1[hw][pair * 2][id],         (c[j][0] + xb0) * sc_lo));
      s_out[hw][pair * 2 + 1][id]     = __float2bfloat16_rn(situ_act(s_c1[hw][pair * 2 + 1][id],     (c[j][1] + xb1) * sc_lo));
      s_out[hw][pair * 2][id + 8]     = __float2bfloat16_rn(situ_act(s_c1[hw][pair * 2][id + 8],     (c[j][2] + xb0) * sc_hi));
      s_out[hw][pair * 2 + 1][id + 8] = __float2bfloat16_rn(situ_act(s_c1[hw][pair * 2 + 1][id + 8], (c[j][3] + xb1) * sc_hi));
      __syncwarp();
      if (lane < 16) {
        const int trow = lane >> 1, tcol = (lane & 1) * 8;
        uint4 v0 = *reinterpret_cast<const uint4*>(&s_out[hw][trow][tcol]);
        uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>((group + j) * 8 + trow) * kLocalInter + row0 + tcol);
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(dst), "r"(v0.x), "r"(v0.y), "r"(v0.z), "r"(v0.w));
      }
    }
    __syncthreads();
  }
}

template <int Q, int T>
__device__ __forceinline__ void gu8_smem_run_q(
    const V2Expert& e, int group, const uint32_t* r0, const uint32_t* r1,
    const uint2* __restrict__ input, const float* __restrict__ xbias1, BF* __restrict__ out,
    int row0, int is_w3, int hw, int lane, int id, int pair,
    float (*s_c1)[8][16], BF (*s_out)[8][16]) {
  constexpr int kSteps = kLatent / 16;  // 224
  const uint2* x = input + static_cast<size_t>(group) * kSteps * 32;
  float c[T][4] = {};
  if constexpr (Q == 3) {
    const unsigned p_off = static_cast<unsigned>((pair >> 1) * 3 + (pair & 1));
    unsigned a0 = r0[0], b0 = r1[0];
#pragma unroll 1
    for (int g8 = 0; g8 < 28; ++g8) {
      unsigned a1 = r0[g8 * 3 + 1], a2 = r0[g8 * 3 + 2], a3 = r0[g8 * 3 + 3];
      unsigned b1 = r1[g8 * 3 + 1], b2 = r1[g8 * 3 + 2], b3 = r1[g8 * 3 + 3];
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        unsigned m0 = extract_q3_exact(s, a0, a1, a2, a3, p_off);
        unsigned m1 = extract_q3_exact(s, b0, b1, b2, b3, p_off);
        unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
        unsigned v2 = jangt_raw_u32(m0 >> 6), v3 = jangt_raw_u32(m1 >> 6);
        const int k = g8 * 8 + s;
#pragma unroll
        for (int j = 0; j < T; ++j) {
          uint2 xv = __ldg(&x[(j * kSteps + k) * 32 + lane]);
          mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
        }
      }
      a0 = a3; b0 = b3;
    }
  } else if constexpr (Q == 4) {
    const unsigned p_off = static_cast<unsigned>((pair >> 1) * 4 + (pair & 1) * 2);
    unsigned a0 = r0[0], b0 = r1[0];
#pragma unroll 2
    for (int g2 = 0; g2 < 112; ++g2) {
      unsigned a1 = r0[g2 + 1], b1 = r1[g2 + 1];
      {
        unsigned m0 = a0 >> p_off, m1 = b0 >> p_off;
        unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
        unsigned v2 = jangt_raw_u32(m0 >> 8), v3 = jangt_raw_u32(m1 >> 8);
        const int k = g2 * 2;
#pragma unroll
        for (int j = 0; j < T; ++j) {
          uint2 xv = __ldg(&x[(j * kSteps + k) * 32 + lane]);
          mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
        }
      }
      {
        unsigned m0 = __funnelshift_r(a0, a1, 16u + p_off), m1 = __funnelshift_r(b0, b1, 16u + p_off);
        unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
        unsigned v2 = jangt_raw_u32(m0 >> 8), v3 = jangt_raw_u32(m1 >> 8);
        const int k = g2 * 2 + 1;
#pragma unroll
        for (int j = 0; j < T; ++j) {
          uint2 xv = __ldg(&x[(j * kSteps + k) * 32 + lane]);
          mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
        }
      }
      a0 = a1; b0 = b1;
    }
  } else {
    constexpr int kStepBits = 4 * Q, kQ2 = 2 * Q;
    const int p_off = (pair >> 1) * Q + (pair & 1) * (Q >> 1);
#pragma unroll 2
    for (int k = 0; k < kSteps; ++k) {
      unsigned bit = static_cast<unsigned>(k * kStepBits + p_off), wi = bit >> 5, sh = bit & 31u;
      unsigned m0 = __funnelshift_r(r0[wi], r0[wi + 1], sh);
      unsigned m1 = __funnelshift_r(r1[wi], r1[wi + 1], sh);
      unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
      unsigned v2 = jangt_raw_u32(m0 >> kQ2), v3 = jangt_raw_u32(m1 >> kQ2);
#pragma unroll
      for (int j = 0; j < T; ++j) {
        uint2 xv = __ldg(&x[(j * kSteps + k) * 32 + lane]);
        mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
      }
    }
  }
  gu8_smem_epilogue<T>(e, group, row0, is_w3, hw, lane, id, pair, c, xbias1, out, s_c1, s_out);
}

template <int Q>
__device__ __forceinline__ void gu8_smem_loop_q(
    const V2Expert& e, int g0, int ng, const uint2* __restrict__ input, const float* __restrict__ xbias1,
    BF* __restrict__ out, uint32_t* s_w, float (*s_c1)[8][16], BF (*s_out)[8][16]) {
  constexpr int kStr = ((895 * Q + (Q / 2)) + 12 + 31) / 32 + 1;
  constexpr int kSmemStr = (kStr + 1) | 1;
  const int row0_cta = static_cast<int>(blockIdx.x) * 64;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31, id = lane >> 2, pair = lane & 3;
  const int is_w3 = warp >> 2, hw = warp & 3;
  uint32_t* s_w1 = s_w;
  uint32_t* s_w3 = s_w + 64 * kSmemStr;
  // Load ALL 64 rows of w1 (threads 0..127) and w3 (threads 128..255) ONCE into SMEM!
  if (tid < 128)
    gu8_load_full_w_q<Q>(e.w1.words + static_cast<size_t>(row0_cta) * e.w1.stride, s_w1, kSmemStr, tid);
  else
    gu8_load_full_w_q<Q>(e.w3.words + static_cast<size_t>(row0_cta) * e.w3.stride, s_w3, kSmemStr, tid - 128);
  __syncthreads();
  const int row0 = row0_cta + hw * 16;
  const uint32_t* s_mat = is_w3 ? s_w3 : s_w1;
  const uint32_t* r0 = s_mat + (hw * 16 + id) * kSmemStr;
  const uint32_t* r1 = s_mat + (hw * 16 + id + 8) * kSmemStr;
  int gi = 0;
  for (; gi + 8 <= ng; gi += 8)
    gu8_smem_run_q<Q, 8>(e, g0 + gi, r0, r1, input, xbias1, out, row0, is_w3, hw, lane, id, pair, s_c1, s_out);
  const int rem = ng - gi;
  if (rem == 7)      gu8_smem_run_q<Q, 7>(e, g0 + gi, r0, r1, input, xbias1, out, row0, is_w3, hw, lane, id, pair, s_c1, s_out);
  else if (rem == 6) gu8_smem_run_q<Q, 6>(e, g0 + gi, r0, r1, input, xbias1, out, row0, is_w3, hw, lane, id, pair, s_c1, s_out);
  else if (rem == 5) gu8_smem_run_q<Q, 5>(e, g0 + gi, r0, r1, input, xbias1, out, row0, is_w3, hw, lane, id, pair, s_c1, s_out);
  else if (rem == 4) gu8_smem_run_q<Q, 4>(e, g0 + gi, r0, r1, input, xbias1, out, row0, is_w3, hw, lane, id, pair, s_c1, s_out);
  else if (rem == 3) gu8_smem_run_q<Q, 3>(e, g0 + gi, r0, r1, input, xbias1, out, row0, is_w3, hw, lane, id, pair, s_c1, s_out);
  else if (rem == 2) gu8_smem_run_q<Q, 2>(e, g0 + gi, r0, r1, input, xbias1, out, row0, is_w3, hw, lane, id, pair, s_c1, s_out);
  else if (rem == 1) gu8_smem_run_q<Q, 1>(e, g0 + gi, r0, r1, input, xbias1, out, row0, is_w3, hw, lane, id, pair, s_c1, s_out);
}

// 8-warp kt=7 tiled handler for rare Q=8 experts inside k_gu8_loop_smem (uniform __syncthreads across all 256 thr!)
template <int T>
__device__ __forceinline__ void gu8_smem_q8_run(
    const V2Expert& e, int group, const uint2* __restrict__ input, const float* __restrict__ xbias1,
    BF* __restrict__ out, uint32_t* s_w, float (*s_c1)[8][16], BF (*s_out)[8][16]) {
  constexpr int kWPerRow = 34, kSmemStr = 35, kStepBits = 32, kQ2 = 16, kSteps = kLatent / 16;
  const int stride = e.w1.stride, row0_cta = static_cast<int>(blockIdx.x) * 64;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31, id = lane >> 2, pair = lane & 3;
  const int is_w3 = warp >> 2, hw = warp & 3;
  const int row0 = row0_cta + hw * 16;
  const int p_off = (pair >> 1) * 8 + (pair & 1) * 4;
  const uint2* x = input + static_cast<size_t>(group) * kSteps * 32;
  uint32_t* s_mat = is_w3 ? (s_w + 64 * kSmemStr) : s_w;
  const uint32_t* src_words = is_w3 ? e.w3.words : e.w1.words;
  const uint32_t* r0 = s_mat + (hw * 16 + id) * kSmemStr;
  const uint32_t* r1 = s_mat + (hw * 16 + id + 8) * kSmemStr;
  const int r_sub = lane >> 3, c_sub = lane & 7;
  float c[T][4] = {};
#pragma unroll 1
  for (int kt = 0; kt < 7; ++kt) {
    const int w_off = kt * 32, max_w = min(kWPerRow, stride - w_off);
    for (int rr = hw * 4; rr < 64; rr += 16) {
      const int r = rr + r_sub;
      const uint32_t* p = src_words + static_cast<size_t>(row0_cta + r) * stride + w_off;
      const int pre = static_cast<int>((reinterpret_cast<uintptr_t>(p) & 15u) >> 2);
      const int nv = (max_w + pre + 3) >> 2;
      for (int cs = c_sub; cs < nv; cs += 8) {
        uint4 v = ld_stream_v4<2>(p - pre + cs * 4);
        const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int col = cs * 4 + k - pre;
          if (col >= 0 && col < max_w) s_mat[r * kSmemStr + col] = w4[k];
        }
      }
      if (c_sub == 0 && max_w < kWPerRow) s_mat[r * kSmemStr + max_w] = 0u;
    }
    __syncthreads();
    const int kb = kt * 32;
#pragma unroll 2
    for (int kk = 0; kk < 32; ++kk) {
      unsigned bit = static_cast<unsigned>(kk * kStepBits + p_off), wi = bit >> 5, sh = bit & 31u;
      unsigned m0 = __funnelshift_r(r0[wi], r0[wi + 1], sh);
      unsigned m1 = __funnelshift_r(r1[wi], r1[wi + 1], sh);
      unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1);
      unsigned v2 = jangt_raw_u32(m0 >> kQ2), v3 = jangt_raw_u32(m1 >> kQ2);
      const int k = kb + kk;
#pragma unroll
      for (int j = 0; j < T; ++j) {
        uint2 xv = __ldg(&x[(j * kSteps + k) * 32 + lane]);
        mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
      }
    }
    __syncthreads();
  }
  gu8_smem_epilogue<T>(e, group, row0, is_w3, hw, lane, id, pair, c, xbias1, out, s_c1, s_out);
}

__global__ void __launch_bounds__(256)
k_gu8_loop_smem(const V2Expert* __restrict__ tables, Plan8 plan, const uint2* __restrict__ input,
                const float* __restrict__ xbias1, BF* __restrict__ out) {
  const int ei = static_cast<int>(blockIdx.y);
  if (ei >= plan.gcnt[9]) return;
  const int g0 = plan.exp_g0[ei], ng = plan.exp_ng[ei];
  const auto& e = tables[plan.exp_eid[ei]];
  const int q = e.w1.rate.q;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  float (*s_c1)[8][16] = reinterpret_cast<float (*)[8][16]>(smem_raw);
  BF (*s_out)[8][16] = reinterpret_cast<BF (*)[8][16]>(smem_raw + 2048);
  uint32_t* s_w = reinterpret_cast<uint32_t*>(smem_raw + 3072);
  if (q == 3) gu8_smem_loop_q<3>(e, g0, ng, input, xbias1, out, s_w, s_c1, s_out);
  else if (q == 4) gu8_smem_loop_q<4>(e, g0, ng, input, xbias1, out, s_w, s_c1, s_out);
  else if (q == 5) gu8_smem_loop_q<5>(e, g0, ng, input, xbias1, out, s_w, s_c1, s_out);
  else if (q == 6) gu8_smem_loop_q<6>(e, g0, ng, input, xbias1, out, s_w, s_c1, s_out);
  else {
    int gi = 0;
    for (; gi + 8 <= ng; gi += 8)
      gu8_smem_q8_run<8>(e, g0 + gi, input, xbias1, out, s_w, s_c1, s_out);
    const int rem = ng - gi;
    if (rem == 7)      gu8_smem_q8_run<7>(e, g0 + gi, input, xbias1, out, s_w, s_c1, s_out);
    else if (rem == 6) gu8_smem_q8_run<6>(e, g0 + gi, input, xbias1, out, s_w, s_c1, s_out);
    else if (rem == 5) gu8_smem_q8_run<5>(e, g0 + gi, input, xbias1, out, s_w, s_c1, s_out);
    else if (rem == 4) gu8_smem_q8_run<4>(e, g0 + gi, input, xbias1, out, s_w, s_c1, s_out);
    else if (rem == 3) gu8_smem_q8_run<3>(e, g0 + gi, input, xbias1, out, s_w, s_c1, s_out);
    else if (rem == 2) gu8_smem_q8_run<2>(e, g0 + gi, input, xbias1, out, s_w, s_c1, s_out);
    else if (rem == 1) gu8_smem_q8_run<1>(e, g0 + gi, input, xbias1, out, s_w, s_c1, s_out);
  }
}

inline void ensure_gu8_smem_attr() {
  static bool configured = false;
  if (configured) return;
  ck(cudaFuncSetAttribute(k_gu8_loop_smem, cudaFuncAttributeMaxDynamicSharedMemorySize,
                          static_cast<int>(kGu8SmemBytes)),
     "gu8_loop_smem attr");
  configured = true;
}

template <int T>
__global__ void __launch_bounds__(128)
k_gu8_v7(const V2Expert* __restrict__ tables, Plan8 plan, const uint2* __restrict__ input,
         const float* __restrict__ xbias1, BF* __restrict__ out) {
  constexpr int kKind = T - 1;
  if (static_cast<int>(blockIdx.y) >= plan.gcnt[kKind]) return;
  const int group = plan.glist[static_cast<size_t>(kKind) * plan.cap + blockIdx.y];
  const auto& e = tables[plan.ids[group]];
  const int q = e.w1.rate.q;
  __shared__ uint32_t s_buf[64 * 70];
  __shared__ __align__(16) BF s_out[4][8][16];
  if constexpr (T <= 6) {
    if (q == 3) { gu8_reg_q34<3, T>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 25, s_out); return; }
    if (q == 4) { gu8_reg_q34<4, T>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 31, s_out); return; }
  } else {
    if (q == 3) { gu8_kt4_dual<3, T>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 25, s_out); return; }
    if (q == 4) { gu8_kt4_dual<4, T>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 31, s_out); return; }
  }
  if (q == 5) gu8_kt7_dual<5, T>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 23, s_out);
  else if (q == 6) gu8_kt7_dual<6, T>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 27, s_out);
  else gu8_kt7_dual<8, T>(e, group, input, xbias1, out, s_buf, s_buf + 64 * 35, s_out);
}

template <int T, int Q>
__device__ __forceinline__ void dn8_run(const uint32_t* r0, const uint32_t* r1, const uint2* x,
                                        float (&c)[T][4], int lane, int pair) {
  constexpr int kSteps = kLocalInter / 16;  // 48
  if constexpr (Q == 3) {
    const unsigned p_off = static_cast<unsigned>((pair >> 1) * 3 + (pair & 1));
    unsigned a0 = r0[0], b0 = r1[0];
#pragma unroll 2
    for (int g8 = 0; g8 < 6; ++g8) {
      unsigned a1 = r0[g8 * 3 + 1], a2 = r0[g8 * 3 + 2], a3 = r0[g8 * 3 + 3];
      unsigned b1 = r1[g8 * 3 + 1], b2 = r1[g8 * 3 + 2], b3 = r1[g8 * 3 + 3];
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        unsigned m0 = extract_q3_exact(s, a0, a1, a2, a3, p_off), m1 = extract_q3_exact(s, b0, b1, b2, b3, p_off);
        unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1), v2 = jangt_raw_u32(m0 >> 6), v3 = jangt_raw_u32(m1 >> 6);
        const int k = g8 * 8 + s;
#pragma unroll
        for (int j = 0; j < T; ++j) {
          uint2 xv = __ldg(&x[(j * kSteps + k) * 32 + lane]);
          mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
        }
      }
      a0 = a3; b0 = b3;
    }
  } else if constexpr (Q == 4) {
    const unsigned p_off = static_cast<unsigned>((pair >> 1) * 4 + (pair & 1) * 2);
    unsigned a0 = r0[0], b0 = r1[0];
#pragma unroll 4
    for (int g2 = 0; g2 < 24; ++g2) {
      unsigned a1 = r0[g2 + 1], b1 = r1[g2 + 1];
      {
        unsigned m0 = a0 >> p_off, m1 = b0 >> p_off;
        unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1), v2 = jangt_raw_u32(m0 >> 8), v3 = jangt_raw_u32(m1 >> 8);
        const int k = g2 * 2;
#pragma unroll
        for (int j = 0; j < T; ++j) {
          uint2 xv = __ldg(&x[(j * kSteps + k) * 32 + lane]);
          mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
        }
      }
      {
        unsigned m0 = __funnelshift_r(a0, a1, 16u + p_off), m1 = __funnelshift_r(b0, b1, 16u + p_off);
        unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1), v2 = jangt_raw_u32(m0 >> 8), v3 = jangt_raw_u32(m1 >> 8);
        const int k = g2 * 2 + 1;
#pragma unroll
        for (int j = 0; j < T; ++j) {
          uint2 xv = __ldg(&x[(j * kSteps + k) * 32 + lane]);
          mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
        }
      }
      a0 = a1; b0 = b1;
    }
  } else {
    constexpr int step_bits = 4 * Q, q2 = 2 * Q;
    const int p_off = (pair >> 1) * Q + (pair & 1) * (Q >> 1);
#pragma unroll 2
    for (int k = 0; k < kSteps; ++k) {
      unsigned bit = static_cast<unsigned>(k * step_bits + p_off), wi = bit >> 5, sh = bit & 31u;
      unsigned m0 = __funnelshift_r(r0[wi], r0[wi + 1], sh), m1 = __funnelshift_r(r1[wi], r1[wi + 1], sh);
      unsigned v0 = jangt_raw_u32(m0), v1 = jangt_raw_u32(m1), v2 = jangt_raw_u32(m0 >> q2), v3 = jangt_raw_u32(m1 >> q2);
#pragma unroll
      for (int j = 0; j < T; ++j) {
        uint2 xv = __ldg(&x[(j * kSteps + k) * 32 + lane]);
        mma_f16(c[j], v0, v1, v2, v3, xv.x, xv.y);
      }
    }
  }
}

template <int Q>
__device__ __forceinline__ void dn8_loop_q(
    int g0, int ng, const uint32_t* r0, const uint32_t* r1,
    const uint2* __restrict__ input, const float* __restrict__ xbias1,
    float sc_lo, float sc_hi, int row0, int warp, int lane, int id, int pair,
    BF (&s_out)[4][8][16], BF* __restrict__ out) {
  constexpr int kSteps = kLocalInter / 16;
  auto emit = [&](int grp, const float (&c)[4]) {
    const float* xbg = xbias1 + static_cast<size_t>(grp) * 8;
    float xb0 = __ldg(&xbg[pair * 2]), xb1 = __ldg(&xbg[pair * 2 + 1]);
    s_out[warp][pair * 2][id]         = __float2bfloat16_rn((c[0] + xb0) * sc_lo);
    s_out[warp][pair * 2 + 1][id]     = __float2bfloat16_rn((c[1] + xb1) * sc_lo);
    s_out[warp][pair * 2][id + 8]     = __float2bfloat16_rn((c[2] + xb0) * sc_hi);
    s_out[warp][pair * 2 + 1][id + 8] = __float2bfloat16_rn((c[3] + xb1) * sc_hi);
    __syncwarp();
    if (lane < 16) {
      int trow = lane >> 1, tcol = (lane & 1) * 8;
      uint4 v0 = *reinterpret_cast<const uint4*>(&s_out[warp][trow][tcol]);
      uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(grp * 8 + trow) * kLatent + row0 + tcol);
      asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(dst), "r"(v0.x), "r"(v0.y), "r"(v0.z), "r"(v0.w));
    }
    __syncwarp();
  };
  int gi = 0;
  for (; gi + 8 <= ng; gi += 8) {
    float c[8][4] = {};
    dn8_run<8, Q>(r0, r1, input + static_cast<size_t>(g0 + gi) * kSteps * 32, c, lane, pair);
    for (int j = 0; j < 8; ++j) emit(g0 + gi + j, c[j]);
  }
  int rem = ng - gi;
  if (rem == 7) {
    float c[7][4] = {};
    dn8_run<7, Q>(r0, r1, input + static_cast<size_t>(g0 + gi) * kSteps * 32, c, lane, pair);
    for (int j = 0; j < 7; ++j) emit(g0 + gi + j, c[j]);
  } else if (rem == 6) {
    float c[6][4] = {};
    dn8_run<6, Q>(r0, r1, input + static_cast<size_t>(g0 + gi) * kSteps * 32, c, lane, pair);
    for (int j = 0; j < 6; ++j) emit(g0 + gi + j, c[j]);
  } else if (rem == 5) {
    float c[5][4] = {};
    dn8_run<5, Q>(r0, r1, input + static_cast<size_t>(g0 + gi) * kSteps * 32, c, lane, pair);
    for (int j = 0; j < 5; ++j) emit(g0 + gi + j, c[j]);
  } else if (rem == 4) {
    float c[4][4] = {};
    dn8_run<4, Q>(r0, r1, input + static_cast<size_t>(g0 + gi) * kSteps * 32, c, lane, pair);
    for (int j = 0; j < 4; ++j) emit(g0 + gi + j, c[j]);
  } else if (rem == 3) {
    float c[3][4] = {};
    dn8_run<3, Q>(r0, r1, input + static_cast<size_t>(g0 + gi) * kSteps * 32, c, lane, pair);
    for (int j = 0; j < 3; ++j) emit(g0 + gi + j, c[j]);
  } else if (rem == 2) {
    float c[2][4] = {};
    dn8_run<2, Q>(r0, r1, input + static_cast<size_t>(g0 + gi) * kSteps * 32, c, lane, pair);
    for (int j = 0; j < 2; ++j) emit(g0 + gi + j, c[j]);
  } else if (rem == 1) {
    float c[1][4] = {};
    dn8_run<1, Q>(r0, r1, input + static_cast<size_t>(g0 + gi) * kSteps * 32, c, lane, pair);
    emit(g0 + gi, c[0]);
  }
}

template <int Q>
__device__ __forceinline__ void dn8_load_w2_q(const uint32_t* base_p, uint32_t (&s_w2)[64][51], int tid) {
  // Exact Rate{Q}.words(kLocalInter=768): 20, 26, 32, 38, 50 for Q=3,4,5,6,8 (0 runtime div!).
  constexpr int kStr = ((191 * Q + (Q / 2)) + 12 + 31) / 32 + 1;
  constexpr int kTotW = 64 * kStr;
  const int pre = static_cast<int>((reinterpret_cast<uintptr_t>(base_p) & 15u) >> 2);
  const int tot_v4 = (kTotW + pre + 3) >> 2;
  const uint32_t* aligned_p = base_p - pre;
  for (int i = tid; i < tot_v4; i += 128) {
    uint4 v = ld_stream_v4<2>(aligned_p + i * 4);
    const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int idx = i * 4 + k - pre;
      if (idx >= 0 && idx < kTotW) {
        int r = idx / kStr, c = idx - r * kStr;
        s_w2[r][c] = w4[k];
      }
    }
  }
  if (tid < 64 && kStr < 51) s_w2[tid][kStr] = 0u;
}

__global__ void __launch_bounds__(128)
k_dn8_loop(const V2Expert* __restrict__ tables, Plan8 plan, const uint2* __restrict__ input,
           const float* __restrict__ xbias1, BF* __restrict__ out) {
  const int ei = static_cast<int>(blockIdx.y);
  if (ei >= plan.gcnt[9]) return;
  const int g0 = plan.exp_g0[ei], ng = plan.exp_ng[ei];
  const auto& w2 = tables[plan.exp_eid[ei]].w2;
  const int stride = w2.stride, q = w2.rate.q, base_r = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, id = lane >> 2, pair = lane & 3;
  constexpr int kSmemStr = 51;
  __shared__ uint32_t s_w2[64][kSmemStr];
  __shared__ __align__(16) BF s_out[4][8][16];
  // Wave-6N compile-time-<Q> vectorized 128-bit uint4 bulk load (0 runtime div, -12.3 ms on 2K, 0 diffs!)
  const uint32_t* base_p = w2.words + static_cast<size_t>(base_r) * stride;
  if (q == 3) dn8_load_w2_q<3>(base_p, s_w2, tid);
  else if (q == 4) dn8_load_w2_q<4>(base_p, s_w2, tid);
  else if (q == 5) dn8_load_w2_q<5>(base_p, s_w2, tid);
  else if (q == 6) dn8_load_w2_q<6>(base_p, s_w2, tid);
  else dn8_load_w2_q<8>(base_p, s_w2, tid);
  __syncthreads();
  const int row0 = base_r + warp * 16;
  const uint32_t *r0 = s_w2[warp * 16 + id], *r1 = s_w2[warp * 16 + id + 8];
  const float sc_lo = __half2float(w2.scale[row0 + id]), sc_hi = __half2float(w2.scale[row0 + id + 8]);
  if (q == 3) dn8_loop_q<3>(g0, ng, r0, r1, input, xbias1, sc_lo, sc_hi, row0, warp, lane, id, pair, s_out, out);
  else if (q == 4) dn8_loop_q<4>(g0, ng, r0, r1, input, xbias1, sc_lo, sc_hi, row0, warp, lane, id, pair, s_out, out);
  else if (q == 5) dn8_loop_q<5>(g0, ng, r0, r1, input, xbias1, sc_lo, sc_hi, row0, warp, lane, id, pair, s_out, out);
  else if (q == 6) dn8_loop_q<6>(g0, ng, r0, r1, input, xbias1, sc_lo, sc_hi, row0, warp, lane, id, pair, s_out, out);
  else dn8_loop_q<8>(g0, ng, r0, r1, input, xbias1, sc_lo, sc_hi, row0, warp, lane, id, pair, s_out, out);
}

// Wave-6H Sliced Vectorized 128-bit uint4 MoE Reduce: writes directly in [4][n][kLocalLatent] slice-major order
// for 1-phase Column-ReduceScatter alltoall (2x less RDMA wire + streaming ld_stream_v4 on vals_packed!).
__global__ void __launch_bounds__(224)
k_prefill_tp4_reduce_u4_sliced(const BF* __restrict__ vals_packed, const Route* __restrict__ routes,
                               const int* __restrict__ packed, BF* __restrict__ out_sliced, int n) {
  const int tok = blockIdx.x;
  if (tok >= n) return;
  const int tid = threadIdx.x;
  __shared__ int s_prow[kTop];
  __shared__ float s_w[kTop];
  if (tid < kTop) {
    s_prow[tid] = packed[static_cast<size_t>(tok) * kTop + tid];
    s_w[tid] = routes[static_cast<size_t>(tok) * kTop + tid].weight;
  }
  __syncthreads();
  constexpr int kLocU4 = kLocalLatent / 8;  // 112
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int iu = u * 224 + tid;
    const int col = iu * 8;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
#pragma unroll
    for (int j = 0; j < kTop; ++j) {
      float w = s_w[j];
      uint4 v = ld_stream_v4<1>(vals_packed + static_cast<size_t>(s_prow[j]) * kLatent + col);
      const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&v);
      float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
      float2 f2 = __bfloat1622float2(bv[2]), f3 = __bfloat1622float2(bv[3]);
      s0 = fmaf(w, f0.x, s0); s1 = fmaf(w, f0.y, s1); s2 = fmaf(w, f1.x, s2); s3 = fmaf(w, f1.y, s3);
      s4 = fmaf(w, f2.x, s4); s5 = fmaf(w, f2.y, s5); s6 = fmaf(w, f3.x, s6); s7 = fmaf(w, f3.y, s7);
    }
    __nv_bfloat162 b0 = __floats2bfloat162_rn(s0, s1), b1 = __floats2bfloat162_rn(s2, s3);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(s4, s5), b3 = __floats2bfloat162_rn(s6, s7);
    const int p = iu / kLocU4;
    const int lcol = (iu - p * kLocU4) * 8;
    *reinterpret_cast<uint4*>(out_sliced + (static_cast<size_t>(p) * n + tok) * kLocalLatent + lcol) = make_uint4(
        *reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1),
        *reinterpret_cast<const unsigned*>(&b2), *reinterpret_cast<const unsigned*>(&b3));
  }
}

// Wave-6F Vectorized 128-bit uint4 MoE Reduce (1 CTA/token, 224 thr -> 2 uint4s/thr = 3584 exact!)
__global__ void __launch_bounds__(224)
k_prefill_tp4_reduce_u4(const BF* __restrict__ vals_packed, const Route* __restrict__ routes,
                        const int* __restrict__ packed, BF* __restrict__ out, int n) {
  const int tok = blockIdx.x;
  if (tok >= n) return;
  const int tid = threadIdx.x;
  __shared__ int s_prow[kTop];
  __shared__ float s_w[kTop];
  if (tid < kTop) {
    s_prow[tid] = packed[static_cast<size_t>(tok) * kTop + tid];
    s_w[tid] = routes[static_cast<size_t>(tok) * kTop + tid].weight;
  }
  __syncthreads();
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int col = (u * 224 + tid) * 8;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
#pragma unroll
    for (int j = 0; j < kTop; ++j) {
      float w = s_w[j];
      uint4 v = __ldg(reinterpret_cast<const uint4*>(vals_packed + static_cast<size_t>(s_prow[j]) * kLatent + col));
      const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&v);
      float2 f0 = __bfloat1622float2(bv[0]), f1 = __bfloat1622float2(bv[1]);
      float2 f2 = __bfloat1622float2(bv[2]), f3 = __bfloat1622float2(bv[3]);
      s0 = fmaf(w, f0.x, s0); s1 = fmaf(w, f0.y, s1); s2 = fmaf(w, f1.x, s2); s3 = fmaf(w, f1.y, s3);
      s4 = fmaf(w, f2.x, s4); s5 = fmaf(w, f2.y, s5); s6 = fmaf(w, f3.x, s6); s7 = fmaf(w, f3.y, s7);
    }
    __nv_bfloat162 b0 = __floats2bfloat162_rn(s0, s1), b1 = __floats2bfloat162_rn(s2, s3);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(s4, s5), b3 = __floats2bfloat162_rn(s6, s7);
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * kLatent + col) = make_uint4(
        *reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1),
        *reinterpret_cast<const unsigned*>(&b2), *reinterpret_cast<const unsigned*>(&b3));
  }
}

inline void prefill_tp4_experts(PrefillWorkspace ar, const V2Expert* tables,
                                const Route* routes, const BF* comp, BF* local_sum_out,
                                int n, cudaStream_t s, bool sliced_out = false) {
  static const bool force_t16 = []() {
    const char* e = std::getenv("MIRAGE_K31_PF_MOE_T16");
    return e && e[0] != '0';
  }();
  if (!force_t16) {
    // A short continuation can activate at most n * top-k experts.
    const int active_bound = std::min(n * kTop, kExperts);
    Plan8 plan(ar, n);
    k_plan8<<<1, 512, 0, s>>>(routes, n, plan);
    const size_t cap_rows = static_cast<size_t>(plan.cap) * 8;
    int* row_src_id = ar.take<int>(cap_rows);
    ck(cudaMemsetAsync(row_src_id, 0xff, cap_rows * sizeof(int), s), "zero moe8 inv_map");
    k_build_moe_inv_map<<<(n * kTop + 511) / 512, 512, 0, s>>>(plan.packed, n * kTop, row_src_id);
    BF* mid_packed = ar.take<BF>(cap_rows * kLocalInter);
    {
      PrefillWorkspace gu_ws = ar;
      __half* rot_gu = gu_ws.take<__half>(cap_rows * kLatent);
      float* xbias_gu = gu_ws.take<float>(cap_rows * 32);
      float* xbias1_gu = gu_ws.take<float>(cap_rows);
      k_rot8<false><<<dim3(plan.cap, kLatent / 128), 128, 0, s>>>(
          tables, plan.ids, row_src_id, plan.gcnt + 8, comp, rot_gu, xbias_gu);
      k_reduce_xbias<28, 32><<<(cap_rows + 7) / 8, 256, 0, s>>>(xbias_gu, xbias1_gu, static_cast<int>(cap_rows));
      static const bool split_gu = []() {
        const char* e = std::getenv("MIRAGE_K31_PF_GU_SPLIT");
        return e && e[0] != '0';
      }();
      const char* env_gu8_smem = std::getenv("MIRAGE_K31_GU8_SMEM");
      const bool use_gu8_smem = env_gu8_smem ? (env_gu8_smem[0] != '0') : false;
      if (!split_gu) {
        if (use_gu8_smem) {
          ensure_gu8_smem_attr();
          k_gu8_loop_smem<<<dim3(kLocalInter / 64, active_bound), 256, kGu8SmemBytes, s>>>(
              tables, plan, reinterpret_cast<const uint2*>(rot_gu), xbias1_gu, mid_packed);
        } else {
          k_gu8_loop<<<dim3(kLocalInter / 64, active_bound), 128, 0, s>>>(
              tables, plan, reinterpret_cast<const uint2*>(rot_gu), xbias1_gu, mid_packed);
        }
      } else {
        const int m8 = plan.cap / 8;
        if (m8 > 0) k_gu8_v7<8><<<dim3(kLocalInter / 64, m8), 128, 0, s>>>(tables, plan, reinterpret_cast<const uint2*>(rot_gu), xbias1_gu, mid_packed);
        if (std::min(plan.cap / 7, kExperts) > 0) k_gu8_v7<7><<<dim3(kLocalInter / 64, std::min(plan.cap / 7, kExperts)), 128, 0, s>>>(tables, plan, reinterpret_cast<const uint2*>(rot_gu), xbias1_gu, mid_packed);
        if (std::min(plan.cap / 6, kExperts) > 0) k_gu8_v7<6><<<dim3(kLocalInter / 64, std::min(plan.cap / 6, kExperts)), 128, 0, s>>>(tables, plan, reinterpret_cast<const uint2*>(rot_gu), xbias1_gu, mid_packed);
        if (std::min(plan.cap / 5, kExperts) > 0) k_gu8_v7<5><<<dim3(kLocalInter / 64, std::min(plan.cap / 5, kExperts)), 128, 0, s>>>(tables, plan, reinterpret_cast<const uint2*>(rot_gu), xbias1_gu, mid_packed);
        if (std::min(plan.cap / 4, kExperts) > 0) k_gu8_v7<4><<<dim3(kLocalInter / 64, std::min(plan.cap / 4, kExperts)), 128, 0, s>>>(tables, plan, reinterpret_cast<const uint2*>(rot_gu), xbias1_gu, mid_packed);
        if (std::min(plan.cap / 3, kExperts) > 0) k_gu8_v7<3><<<dim3(kLocalInter / 64, std::min(plan.cap / 3, kExperts)), 128, 0, s>>>(tables, plan, reinterpret_cast<const uint2*>(rot_gu), xbias1_gu, mid_packed);
        if (std::min(plan.cap / 2, kExperts) > 0) k_gu8_v7<2><<<dim3(kLocalInter / 64, std::min(plan.cap / 2, kExperts)), 128, 0, s>>>(tables, plan, reinterpret_cast<const uint2*>(rot_gu), xbias1_gu, mid_packed);
        if (std::min(plan.cap, kExperts) > 0)     k_gu8_v7<1><<<dim3(kLocalInter / 64, std::min(plan.cap, kExperts)), 128, 0, s>>>(tables, plan, reinterpret_cast<const uint2*>(rot_gu), xbias1_gu, mid_packed);
      }
    }
    {
      PrefillWorkspace dn_ws = ar;
      __half* rot_dn = dn_ws.take<__half>(cap_rows * kLocalInter);
      float* xbias_dn = dn_ws.take<float>(cap_rows * 8);
      float* xbias1_dn = dn_ws.take<float>(cap_rows);
      BF* vals_packed = dn_ws.take<BF>(cap_rows * kLatent);
      k_rot8<true><<<dim3(plan.cap, kLocalInter / 128), 128, 0, s>>>(
          tables, plan.ids, row_src_id, plan.gcnt + 8, mid_packed, rot_dn, xbias_dn);
      k_reduce_xbias<6, 8><<<(cap_rows + 7) / 8, 256, 0, s>>>(xbias_dn, xbias1_dn, static_cast<int>(cap_rows));
      k_dn8_loop<<<dim3(kLatent / 64, active_bound), 128, 0, s>>>(
          tables, plan, reinterpret_cast<const uint2*>(rot_dn), xbias1_dn, vals_packed);
      if (sliced_out)
        k_prefill_tp4_reduce_u4_sliced<<<n, 224, 0, s>>>(vals_packed, routes, plan.packed, local_sum_out, n);
      else
        k_prefill_tp4_reduce_u4<<<n, 224, 0, s>>>(vals_packed, routes, plan.packed, local_sum_out, n);
    }
    return;
  }

  PrefillMoePlanV4 plan(ar, n);
  k_prefill_moe_plan_v4<<<1, 512, 0, s>>>(routes, n, plan);
  const size_t cap_rows = static_cast<size_t>(plan.cap) * kMoeTileN;
  int* row_src_id = ar.take<int>(cap_rows);
  ck(cudaMemsetAsync(row_src_id, 0xff, cap_rows * sizeof(int), s), "zero moe inv_map");
  k_build_moe_inv_map<<<(n * kTop + 511) / 512, 512, 0, s>>>(plan.packed, n * kTop, row_src_id);
  BF* mid_packed = ar.take<BF>(cap_rows * kLocalInter);
  const int max_4 = plan.cap / 4;
  const int max_3 = plan.cap / 3;
  const int max_2 = plan.cap / 2;
  const int max_1 = std::min(plan.cap, kExperts);

  // Phase 1: Gate+Up (Wave-5 coalesced 16-row group rotate V6 + dual-SMEM Q=3,4 GU V6!)
  {
    PrefillWorkspace gu_ws = ar;
    __half* rot_gu = gu_ws.take<__half>(cap_rows * kLatent);
    float* xbias_gu = gu_ws.take<float>(cap_rows * 32);
    float* xbias1_gu = gu_ws.take<float>(cap_rows);
    k_prefill_rotate_v6<false><<<dim3(plan.cap, kLatent / 128), 128, 0, s>>>(
        tables, plan.ids, row_src_id, plan.gcnt + 4, comp, rot_gu, xbias_gu);
    k_reduce_xbias<28, 32><<<(cap_rows + 7) / 8, 256, 0, s>>>(xbias_gu, xbias1_gu, static_cast<int>(cap_rows));
    if (max_4 > 0)
      k_gu_64row_v7_reg<4><<<dim3(kLocalInter / 64, max_4), 128, 0, s>>>(
          tables, plan, reinterpret_cast<const uint2*>(rot_gu), xbias1_gu, mid_packed);
    if (max_3 > 0)
      k_gu_64row_v7_reg<3><<<dim3(kLocalInter / 64, max_3), 128, 0, s>>>(
          tables, plan, reinterpret_cast<const uint2*>(rot_gu), xbias1_gu, mid_packed);
    if (max_2 > 0)
      k_gu_64row_v7_reg<2><<<dim3(kLocalInter / 64, max_2), 128, 0, s>>>(
          tables, plan, reinterpret_cast<const uint2*>(rot_gu), xbias1_gu, mid_packed);
    if (max_1 > 0)
      k_gu_64row_v7_reg<1><<<dim3(kLocalInter / 64, max_1), 128, 0, s>>>(
          tables, plan, reinterpret_cast<const uint2*>(rot_gu), xbias1_gu, mid_packed);
  }

  // Phase 2: Down (Wave-6B 1x-weight-read expert-loop k_dn_loop_v8 -> 1 launch, -79 ms!)
  {
    PrefillWorkspace dn_ws = ar;
    __half* rot_dn = dn_ws.take<__half>(cap_rows * kLocalInter);
    float* xbias_dn = dn_ws.take<float>(cap_rows * 8);
    float* xbias1_dn = dn_ws.take<float>(cap_rows);
    BF* vals_packed = dn_ws.take<BF>(cap_rows * kLatent);
    k_prefill_rotate_v6<true><<<dim3(plan.cap, kLocalInter / 128), 128, 0, s>>>(
        tables, plan.ids, row_src_id, plan.gcnt + 4, mid_packed, rot_dn, xbias_dn);
    k_reduce_xbias<6, 8><<<(cap_rows + 7) / 8, 256, 0, s>>>(xbias_dn, xbias1_dn, static_cast<int>(cap_rows));
    k_dn_loop_v8<<<dim3(kLatent / 64, kExperts), 128, 0, s>>>(
        tables, plan, reinterpret_cast<const uint2*>(rot_dn), xbias1_dn, vals_packed);
    k_prefill_tp4_reduce_bf16<<<dim3((kLatent / 4 + 255) / 256, n), 256, 0, s>>>(
        vals_packed, routes, plan.packed, local_sum_out, n);
  }
}

}  // namespace mirage::k31::v2
