// GLM-5.3-Flash vision tower kernels and the rank-0 tower (see vision.h). Fragment layouts of mma.sync m16n8k16
// (row.col, BF16 -> FP32) loaded with 32-bit shared-memory reads, as sparse_mla.cu's validated attend_mma:
//   A (16 x 16, row-major): a0 = A[gr][2qd..+1], a1 = A[gr+8][2qd..], a2 = A[gr][8+2qd..], a3 = A[gr+8][8+2qd..]
//   B (k 16 x n 8), stored [n][k]: b0 = B[n = gr][k = 2qd..+1], b1 = B[gr][8+2qd..]
//   C (16 x 8 FP32): c0 = C[gr][2qd], c1 = C[gr][2qd+1], c2 = C[gr+8][2qd], c3 = C[gr+8][2qd+1]
// with gr = lane / 4, qd = lane % 4. Shared rows are padded (+8 BF16) so these reads are bank-conflict free.
#include "mirage/backends/glm53_flash/vision.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
using bf16 = __nv_bfloat16;
using glm53_vision::kHidden;
using glm53_vision::kInDim;

__constant__ float c_inv_freq[16];

__device__ __forceinline__ void mma16816(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned ld32(const bf16* p) { return *reinterpret_cast<const unsigned*>(p); }
__device__ __forceinline__ unsigned pack2f(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);  // .x = lo (low half), .y = hi
  return *reinterpret_cast<const unsigned*>(&v);
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, int src_bytes) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ float swiglu(float g, float u) {
  g = fminf(g, 10.0f);
  u = fminf(fmaxf(u, -10.0f), 10.0f);
  return g / (1.0f + expf(-g)) * u;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// ------------------------------------------------------------------------------------------------ GEMM epilogue
// Two adjacent outputs (row r, columns c, c + 1) of the plain modes.
template <int MODE>
__device__ __forceinline__ void store2(void* C, int N, int r, int c, float v0, float v1) {
  const long long i = static_cast<long long>(r) * N + c;
  if constexpr (MODE == kVisF32) {
    *reinterpret_cast<float2*>(static_cast<float*>(C) + i) = make_float2(v0, v1);
  } else if constexpr (MODE == kVisBF16) {
    *reinterpret_cast<unsigned*>(static_cast<bf16*>(C) + i) = pack2f(v0, v1);
  } else {  // kVisResid
    float2* p = reinterpret_cast<float2*>(static_cast<float*>(C) + i);
    const float2 o = *p;
    *p = make_float2(o.x + v0, o.y + v1);
  }
}

// ------------------------------------------------------------------------------------------------ tensor-core GEMM
constexpr int kBM = 128, kBN = 128, kBK = 32, kPitch = kBK + 8, kStages = 3;
constexpr int kGemmSmem = kStages * (kBM + kBN) * kPitch * 2;  // 61,440 B

template <int MODE>
__global__ void __launch_bounds__(256) gemm_tc(const bf16* __restrict__ A, int M, int K, const bf16* __restrict__ B,
                                               int N, const bf16* __restrict__ bias, void* __restrict__ C) {
  extern __shared__ __align__(16) unsigned char smem[];
  bf16* As = reinterpret_cast<bf16*>(smem);   // [kStages][kBM][kPitch]
  bf16* Bs = As + kStages * kBM * kPitch;      // [kStages][kBN][kPitch]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, qd = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;    // 2 x 4 warps, warp tile 64 x 32
  const int m0 = blockIdx.y * kBM, n0 = blockIdx.x * kBN;
  const int ktiles = (K + kBK - 1) / kBK;
  auto load = [&](int stage, int kt) {
    const int k0 = kt * kBK;
    bf16* as = As + stage * kBM * kPitch;
    bf16* bs = Bs + stage * kBN * kPitch;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int c = tid + i * 256, row = c >> 2, col = (c & 3) * 8, gk = k0 + col;
      const bool oka = m0 + row < M && gk < K, okb = n0 + row < N && gk < K;
      cp_async16(as + row * kPitch + col, oka ? A + static_cast<long long>(m0 + row) * K + gk : A, oka ? 16 : 0);
      cp_async16(bs + row * kPitch + col, okb ? B + static_cast<long long>(n0 + row) * K + gk : B, okb ? 16 : 0);
    }
  };
  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < ktiles) load(s, s);
    cp_async_commit();
  }
  for (int kt = 0; kt < ktiles; ++kt) {
    cp_async_wait<kStages - 2>();
    __syncthreads();  // stage kt landed for every thread; every warp is done with stage kt - 1's buffer
    if (kt + kStages - 1 < ktiles) load((kt + kStages - 1) % kStages, kt + kStages - 1);
    cp_async_commit();
    const bf16* as = As + (kt % kStages) * kBM * kPitch;
    const bf16* bs = Bs + (kt % kStages) * kBN * kPitch;
#pragma unroll
    for (int ks = 0; ks < kBK / 16; ++ks) {
      unsigned a[4][4], b[4][2];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const bf16* r0 = as + (wm * 64 + mi * 16 + gr) * kPitch + ks * 16 + 2 * qd;
        a[mi][0] = ld32(r0);
        a[mi][1] = ld32(r0 + 8 * kPitch);
        a[mi][2] = ld32(r0 + 8);
        a[mi][3] = ld32(r0 + 8 * kPitch + 8);
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const bf16* r = bs + (wn * 32 + ni * 8 + gr) * kPitch + ks * 16 + 2 * qd;
        b[ni][0] = ld32(r);
        b[ni][1] = ld32(r + 8);
      }
#pragma unroll
      for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
          mma16816(acc[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1]);
    }
  }
  cp_async_wait<0>();
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = m0 + wm * 64 + mi * 16 + gr, r1 = r0 + 8;
    if constexpr (MODE == kVisSwiglu) {
#pragma unroll
      for (int ni = 0; ni < 4; ni += 2) {  // tile ni: gate features F + 2qd.., tile ni + 1: their up values
        const int cg = n0 + wn * 32 + ni * 8 + 2 * qd;  // the gate column; its up column is cg + 8
        if (n0 + wn * 32 + ni * 8 + 16 > N) continue;  // the whole 16-column group (8 gate | 8 up) is in range
        float bg0 = 0, bg1 = 0, bu0 = 0, bu1 = 0;
        if (bias) {
          bg0 = __bfloat162float(bias[cg]);
          bg1 = __bfloat162float(bias[cg + 1]);
          bu0 = __bfloat162float(bias[cg + 8]);
          bu1 = __bfloat162float(bias[cg + 9]);
        }
        const int f = ((n0 + wn * 32 + ni * 8) >> 4) * 8 + 2 * qd, NO = N >> 1;
        bf16* out = static_cast<bf16*>(C);
        if (r0 < M)
          *reinterpret_cast<unsigned*>(out + static_cast<long long>(r0) * NO + f) =
              pack2f(swiglu(acc[mi][ni][0] + bg0, acc[mi][ni + 1][0] + bu0),
                     swiglu(acc[mi][ni][1] + bg1, acc[mi][ni + 1][1] + bu1));
        if (r1 < M)
          *reinterpret_cast<unsigned*>(out + static_cast<long long>(r1) * NO + f) =
              pack2f(swiglu(acc[mi][ni][2] + bg0, acc[mi][ni + 1][2] + bu0),
                     swiglu(acc[mi][ni][3] + bg1, acc[mi][ni + 1][3] + bu1));
      }
    } else {
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int c = n0 + wn * 32 + ni * 8 + 2 * qd;
        if (c >= N) continue;
        const float b0 = bias ? __bfloat162float(bias[c]) : 0.0f, b1 = bias ? __bfloat162float(bias[c + 1]) : 0.0f;
        if (r0 < M) store2<MODE>(C, N, r0, c, acc[mi][ni][0] + b0, acc[mi][ni][1] + b1);
        if (r1 < M) store2<MODE>(C, N, r1, c, acc[mi][ni][2] + b0, acc[mi][ni][3] + b1);
      }
    }
  }
}

// CUDA-core reference: one output (row, column) per thread, FP32 sequential over k (plain, slow, the G2 baseline).
template <int MODE>
__global__ void gemm_ref(const bf16* __restrict__ A, int M, int K, const bf16* __restrict__ B, int N,
                         const bf16* __restrict__ bias, void* __restrict__ C) {
  const int NO = MODE == kVisSwiglu ? N / 2 : N;
  const int col = blockIdx.x * 32 + threadIdx.x, row = blockIdx.y * 8 + threadIdx.y;
  if (row >= M || col >= NO) return;
  const bf16* a = A + static_cast<long long>(row) * K;
  if constexpr (MODE == kVisSwiglu) {
    const int cg = (col / 8) * 16 + col % 8, cu = cg + 8;
    const bf16 *bg = B + static_cast<long long>(cg) * K, *bu = B + static_cast<long long>(cu) * K;
    float g = 0.0f, u = 0.0f;
    for (int k = 0; k < K; ++k) {
      const float x = __bfloat162float(a[k]);
      g = fmaf(x, __bfloat162float(bg[k]), g);
      u = fmaf(x, __bfloat162float(bu[k]), u);
    }
    if (bias) {
      g += __bfloat162float(bias[cg]);
      u += __bfloat162float(bias[cu]);
    }
    static_cast<bf16*>(C)[static_cast<long long>(row) * NO + col] = __float2bfloat16_rn(swiglu(g, u));
  } else {
    const bf16* b = B + static_cast<long long>(col) * K;
    float s = 0.0f;
    for (int k = 0; k < K; ++k) s = fmaf(__bfloat162float(a[k]), __bfloat162float(b[k]), s);
    if (bias) s += __bfloat162float(bias[col]);
    const long long i = static_cast<long long>(row) * N + col;
    if constexpr (MODE == kVisF32) static_cast<float*>(C)[i] = s;
    else if constexpr (MODE == kVisBF16) static_cast<bf16*>(C)[i] = __float2bfloat16_rn(s);
    else static_cast<float*>(C)[i] += s;
  }
}

// ------------------------------------------------------------------------------------------------ small ops
__global__ void patchify_k(const std::uint8_t* __restrict__ canvas, int width, int gw, int P, bf16* __restrict__ out) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<long long>(P) * kInDim) return;
  const int p = static_cast<int>(i / kInDim), e = static_cast<int>(i % kInDim);
  const int m = p >> 2, s = p & 3, bh = m / (gw >> 1), bw = m % (gw >> 1);
  const int h = 2 * bh + (s >> 1), w = 2 * bw + (s & 1);
  const int c = e / 392, ph = (e % 196) / 14, pw = e % 14;
  // vision_host.h's normalize(): compile-time constants, then an explicitly rounded subtract and divide (nvcc's
  // --fmad=true cannot fuse them): bit-equal to glm_media.pixel_values
  constexpr float m0 = glm53_vision::kClipMean[0] * 255.0f, m1 = glm53_vision::kClipMean[1] * 255.0f,
                  m2 = glm53_vision::kClipMean[2] * 255.0f;
  constexpr float s0 = glm53_vision::kClipStd[0] * 255.0f, s1 = glm53_vision::kClipStd[1] * 255.0f,
                  s2 = glm53_vision::kClipStd[2] * 255.0f;
  const float mean = c == 0 ? m0 : c == 1 ? m1 : m2;
  const float std_ = c == 0 ? s0 : c == 1 ? s1 : s2;
  const std::uint8_t u = canvas[(static_cast<long long>(h * 14 + ph) * width + (w * 14 + pw)) * 3 + c];
  out[i] = __float2bfloat16_rn(__fdiv_rn(__fsub_rn(static_cast<float>(u), mean), std_));
}

__global__ void rmsnorm_k(const float* __restrict__ x, int M, const bf16* __restrict__ w, bf16* __restrict__ out) {
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= M) return;
  const float* r = x + static_cast<long long>(row) * kHidden;
  float v[32], ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    v[i] = r[lane + 32 * i];
    ss = fmaf(v[i], v[i], ss);
  }
  ss = warp_sum(ss);
  const float inv = 1.0f / sqrtf(ss / kHidden + 1e-5f);
  bf16* o = out + static_cast<long long>(row) * kHidden;
#pragma unroll
  for (int i = 0; i < 32; ++i) o[lane + 32 * i] = __float2bfloat16_rn(v[i] * inv * __bfloat162float(w[lane + 32 * i]));
}

// grid (Pp / 64, 16 heads), 256 threads: warps take patches; V goes through shared memory to Vt[h][d][p] rows
__global__ void __launch_bounds__(256) qk_rope_k(const float* __restrict__ qkv, int P, int Pp, int gw,
                                                 const bf16* __restrict__ qn, const bf16* __restrict__ kn,
                                                 bf16* __restrict__ Q, bf16* __restrict__ K, bf16* __restrict__ Vt) {
  __shared__ bf16 vs[64][66];
  const int p0 = blockIdx.x * 64, h = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int pp = warp; pp < 64; pp += 8) {
    const int p = p0 + pp;
    bf16* qd = Q + (static_cast<long long>(h) * Pp + p) * 64;
    bf16* kd = K + (static_cast<long long>(h) * Pp + p) * 64;
    if (p >= P) {
      qd[lane] = qd[lane + 32] = kd[lane] = kd[lane + 32] = __float2bfloat16_rn(0.0f);
      vs[pp][lane] = vs[pp][lane + 32] = __float2bfloat16_rn(0.0f);
      continue;
    }
    const float* row = qkv + static_cast<long long>(p) * (3 * kHidden);
    const int m = p >> 2, s = p & 3, bh = m / (gw >> 1), bw = m % (gw >> 1);
    const int hh = 2 * bh + (s >> 1), ww = 2 * bw + (s & 1);
    const float ang = lane < 16 ? static_cast<float>(hh) * c_inv_freq[lane] : static_cast<float>(ww) * c_inv_freq[lane - 16];
    const float cs = cosf(ang), sn = sinf(ang);
#pragma unroll
    for (int which = 0; which < 2; ++which) {
      const float a = row[which * kHidden + h * 64 + lane], b = row[which * kHidden + h * 64 + lane + 32];
      const float ss = warp_sum(a * a + b * b);
      const float inv = 1.0f / sqrtf(ss / 64.0f + 1e-5f);
      const bf16* nw = which ? kn : qn;
      const float ta = a * inv * __bfloat162float(nw[lane]), tb = b * inv * __bfloat162float(nw[lane + 32]);
      bf16* d = which ? kd : qd;
      d[lane] = __float2bfloat16_rn(ta * cs - tb * sn);
      d[lane + 32] = __float2bfloat16_rn(tb * cs + ta * sn);
    }
    vs[pp][lane] = __float2bfloat16_rn(row[2 * kHidden + h * 64 + lane]);
    vs[pp][lane + 32] = __float2bfloat16_rn(row[2 * kHidden + h * 64 + lane + 32]);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 64 * 64; i += 256) {
    const int d = i >> 6, pp = i & 63;
    Vt[(static_cast<long long>(h) * 64 + d) * Pp + p0 + pp] = vs[pp][d];
  }
}

// one block (256 threads) per row of 4096
__global__ void __launch_bounds__(256) layernorm_gelu_k(const float* __restrict__ x, int M, const bf16* __restrict__ w,
                                                        const bf16* __restrict__ b, bf16* __restrict__ out) {
  __shared__ float red[8];
  const int row = blockIdx.x;
  if (row >= M) return;
  const float* r = x + static_cast<long long>(row) * 4096;
  float v[16], s = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] = r[threadIdx.x + 256 * i];
    s += v[i];
  }
  auto block_sum = [&](float t) {
    t = warp_sum(t);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = t;
    __syncthreads();
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) a += red[i];
    return a;
  };
  const float mean = block_sum(s) / 4096.0f;
  float q = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) q = fmaf(v[i] - mean, v[i] - mean, q);
  const float inv = 1.0f / sqrtf(block_sum(q) / 4096.0f + 1e-5f);
  bf16* o = out + static_cast<long long>(row) * 4096;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = threadIdx.x + 256 * i;
    const float y = (v[i] - mean) * inv * __bfloat162float(w[c]) + __bfloat162float(b[c]);
    o[c] = __float2bfloat16_rn(0.5f * y * (1.0f + erff(y * 0.70710678118654752f)));
  }
}

// ------------------------------------------------------------------------------------------------ attention
// FlashAttention-2 style: grid (Pp / 128, 16 heads), 8 warps x 16 query rows; K tiles [key][d] and Vt tiles [d][key]
// of 64 keys, double-buffered with cp.async; S = Q K^T and O += P V as BF16 MMAs, the online softmax in FP32 (exp2).
constexpr int kAttnPitch = 72;
__global__ void __launch_bounds__(256) attn_tc(const bf16* __restrict__ Q, const bf16* __restrict__ K,
                                               const bf16* __restrict__ Vt, int P, int Pp, bf16* __restrict__ O) {
  __shared__ __align__(16) bf16 Ks[2][64 * kAttnPitch];
  __shared__ __align__(16) bf16 Vs[2][64 * kAttnPitch];
  const int h = blockIdx.y, q0 = blockIdx.x * 128, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int gr = lane >> 2, qd = lane & 3;
  const bf16* Qh = Q + static_cast<long long>(h) * Pp * 64;
  const bf16* Kh = K + static_cast<long long>(h) * Pp * 64;
  const bf16* Vh = Vt + static_cast<long long>(h) * 64 * Pp;
  unsigned qa[4][4];
  {
    const bf16* r0 = Qh + static_cast<long long>(q0 + warp * 16 + gr) * 64 + 2 * qd;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      qa[ks][0] = ld32(r0 + ks * 16);
      qa[ks][1] = ld32(r0 + 8 * 64 + ks * 16);
      qa[ks][2] = ld32(r0 + ks * 16 + 8);
      qa[ks][3] = ld32(r0 + 8 * 64 + ks * 16 + 8);
    }
  }
  float o[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
  float mrow0 = -INFINITY, mrow1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
  const int ntiles = (P + 63) / 64;
  auto load = [&](int buf, int t) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int c = tid + i * 256, r = c >> 3, col = (c & 7) * 8;
      cp_async16(&Ks[buf][r * kAttnPitch + col], Kh + static_cast<long long>(t * 64 + r) * 64 + col, 16);
      cp_async16(&Vs[buf][r * kAttnPitch + col], Vh + static_cast<long long>(r) * Pp + t * 64 + col, 16);
    }
  };
  load(0, 0);
  cp_async_commit();
  constexpr float kScale = 0.125f * 1.4426950408889634f;  // 1 / sqrt(64), in log2 units
  for (int t = 0; t < ntiles; ++t) {
    if (t + 1 < ntiles) load((t + 1) & 1, t + 1);
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();
    const bf16* ks_ = Ks[t & 1];
    const bf16* vs_ = Vs[t & 1];
    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
      const bf16* br = ks_ + (nt * 8 + gr) * kAttnPitch + 2 * qd;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        mma16816(s[nt], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], ld32(br + ks * 16), ld32(br + ks * 16 + 8));
    }
    float mx0 = mrow0, mx1 = mrow1;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int key = t * 64 + nt * 8 + 2 * qd;
#pragma unroll
      for (int e = 0; e < 4; ++e) s[nt][e] = key + (e & 1) < P ? s[nt][e] * kScale : -INFINITY;
      mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
      mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float al0 = exp2f(mrow0 - mx0), al1 = exp2f(mrow1 - mx1);  // 0 on the first tile (mrow = -inf)
    mrow0 = mx0;
    mrow1 = mx1;
    l0 *= al0;
    l1 *= al1;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      o[dt][0] *= al0;
      o[dt][1] *= al0;
      o[dt][2] *= al1;
      o[dt][3] *= al1;
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s[nt][0] = exp2f(s[nt][0] - mx0);
      s[nt][1] = exp2f(s[nt][1] - mx0);
      s[nt][2] = exp2f(s[nt][2] - mx1);
      s[nt][3] = exp2f(s[nt][3] - mx1);
      l0 += s[nt][0] + s[nt][1];
      l1 += s[nt][2] + s[nt][3];
    }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const unsigned a0 = pack2f(s[2 * kk][0], s[2 * kk][1]), a1 = pack2f(s[2 * kk][2], s[2 * kk][3]);
      const unsigned a2 = pack2f(s[2 * kk + 1][0], s[2 * kk + 1][1]), a3 = pack2f(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        const bf16* br = vs_ + (dt * 8 + gr) * kAttnPitch + kk * 16 + 2 * qd;
        mma16816(o[dt], a0, a1, a2, a3, ld32(br), ld32(br + 8));
      }
    }
    __syncthreads();  // every warp is done with buffer t & 1 before the next iteration refills it
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float i0 = 1.0f / l0, i1 = 1.0f / l1;
  const int r0 = q0 + warp * 16 + gr, r1 = r0 + 8;
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    const int col = h * 64 + dt * 8 + 2 * qd;
    if (r0 < P) *reinterpret_cast<unsigned*>(O + static_cast<long long>(r0) * kHidden + col) = pack2f(o[dt][0] * i0, o[dt][1] * i0);
    if (r1 < P) *reinterpret_cast<unsigned*>(O + static_cast<long long>(r1) * kHidden + col) = pack2f(o[dt][2] * i1, o[dt][3] * i1);
  }
}

// CUDA-core reference: one warp per (query, head), FP32, two passes (max, then exp-sum and P V), no P rounding.
__global__ void __launch_bounds__(256) attn_ref(const bf16* __restrict__ Q, const bf16* __restrict__ K,
                                                const bf16* __restrict__ Vt, int P, int Pp, bf16* __restrict__ O) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = blockIdx.x * 8 + warp, h = blockIdx.y;
  if (q >= P) return;
  float qv[64];
  const bf16* qr = Q + (static_cast<long long>(h) * Pp + q) * 64;
#pragma unroll
  for (int d = 0; d < 64; ++d) qv[d] = __bfloat162float(qr[d]);
  const bf16* Kh = K + static_cast<long long>(h) * Pp * 64;
  auto score = [&](int j) {
    const bf16* kr = Kh + static_cast<long long>(j) * 64;
    float s = 0.0f;
#pragma unroll
    for (int d = 0; d < 64; ++d) s = fmaf(qv[d], __bfloat162float(kr[d]), s);
    return s * 0.125f;
  };
  float mx = -INFINITY;
  for (int j = lane; j < P; j += 32) mx = fmaxf(mx, score(j));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  float l = 0.0f, ov[64];
#pragma unroll
  for (int d = 0; d < 64; ++d) ov[d] = 0.0f;
  const bf16* Vh = Vt + static_cast<long long>(h) * 64 * Pp;
  for (int j = lane; j < P; j += 32) {
    const float p = expf(score(j) - mx);
    l += p;
#pragma unroll
    for (int d = 0; d < 64; ++d) ov[d] = fmaf(p, __bfloat162float(Vh[static_cast<long long>(d) * Pp + j]), ov[d]);
  }
  l = warp_sum(l);
#pragma unroll
  for (int d = 0; d < 64; ++d) ov[d] = warp_sum(ov[d]);
  if (lane < 32) {
    const int d = 2 * lane;
    *reinterpret_cast<unsigned*>(O + static_cast<long long>(q) * kHidden + h * 64 + d) = pack2f(ov[d] / l, ov[d + 1] / l);
  }
}

template <int MODE>
cudaError_t launch_gemm(const bf16* A, int M, int K, const bf16* B, int N, const bf16* bias, void* C, int ref,
                        cudaStream_t s) {
  if (ref) {
    const int NO = MODE == kVisSwiglu ? N / 2 : N;
    gemm_ref<MODE><<<dim3((NO + 31) / 32, (M + 7) / 8), dim3(32, 8), 0, s>>>(A, M, K, B, N, bias, C);
    return cudaGetLastError();
  }
  static bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(gemm_tc<MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, kGemmSmem);
    if (e != cudaSuccess) return e;
    attr = true;
  }
  gemm_tc<MODE><<<dim3((N + kBN - 1) / kBN, (M + kBM - 1) / kBM), 256, kGemmSmem, s>>>(A, M, K, B, N, bias, C);
  return cudaGetLastError();
}
}  // namespace

extern "C" cudaError_t mirage_glm53_vision_gemm(int mode, const void* A, int M, int K, const void* B, int N,
                                                const void* bias, void* C, int ref, cudaStream_t s) {
  if (M <= 0 || N <= 0 || K <= 0 || K % 8 != 0 || N % 2 != 0 || (mode == kVisSwiglu && N % 16 != 0))
    return cudaErrorInvalidValue;
  const auto* a = static_cast<const bf16*>(A);
  const auto* b = static_cast<const bf16*>(B);
  const auto* bb = static_cast<const bf16*>(bias);
  switch (mode) {
    case kVisF32: return launch_gemm<kVisF32>(a, M, K, b, N, bb, C, ref, s);
    case kVisBF16: return launch_gemm<kVisBF16>(a, M, K, b, N, bb, C, ref, s);
    case kVisResid: return launch_gemm<kVisResid>(a, M, K, b, N, bb, C, ref, s);
    case kVisSwiglu: return launch_gemm<kVisSwiglu>(a, M, K, b, N, bb, C, ref, s);
    default: return cudaErrorInvalidValue;
  }
}

extern "C" cudaError_t mirage_glm53_vision_patchify(const std::uint8_t* canvas, int height, int width, void* out,
                                                    cudaStream_t s) {
  if (height <= 0 || width <= 0 || height % 28 || width % 28) return cudaErrorInvalidValue;
  const int gw = width / 14, P = (height / 14) * gw;
  const long long n = static_cast<long long>(P) * kInDim;
  patchify_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(canvas, width, gw, P, static_cast<bf16*>(out));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_vision_rmsnorm(const float* x, int M, const void* w, void* out, cudaStream_t s) {
  if (M <= 0) return cudaErrorInvalidValue;
  rmsnorm_k<<<(M + 7) / 8, 256, 0, s>>>(x, M, static_cast<const bf16*>(w), static_cast<bf16*>(out));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_vision_qk_rope(const float* qkv, int P, int Pp, int gw, const void* qn,
                                                   const void* kn, void* Q, void* K, void* Vt, cudaStream_t s) {
  if (P <= 0 || Pp < P || Pp % 64 != 0 || gw <= 0 || gw % 2 != 0) return cudaErrorInvalidValue;
  static bool table = false;
  if (!table) {  // inv_freq exactly as vision_host.h computes it (host FP32)
    const auto f = glm53_vision::inv_freq();
    const cudaError_t e = cudaMemcpyToSymbol(c_inv_freq, f.data(), sizeof(float) * 16);
    if (e != cudaSuccess) return e;
    table = true;
  }
  qk_rope_k<<<dim3(Pp / 64, 16), 256, 0, s>>>(qkv, P, Pp, gw, static_cast<const bf16*>(qn),
                                               static_cast<const bf16*>(kn), static_cast<bf16*>(Q),
                                               static_cast<bf16*>(K), static_cast<bf16*>(Vt));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_vision_attention(const void* Q, const void* K, const void* Vt, int P, int Pp,
                                                     void* out, int ref, cudaStream_t s) {
  if (P <= 0 || Pp < P || Pp % 128 != 0) return cudaErrorInvalidValue;
  const auto *q = static_cast<const bf16*>(Q), *k = static_cast<const bf16*>(K), *v = static_cast<const bf16*>(Vt);
  if (ref) attn_ref<<<dim3((P + 7) / 8, 16), 256, 0, s>>>(q, k, v, P, Pp, static_cast<bf16*>(out));
  else attn_tc<<<dim3(Pp / 128, 16), 256, 0, s>>>(q, k, v, P, Pp, static_cast<bf16*>(out));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_glm53_vision_layernorm_gelu(const float* x, int M, const void* w, const void* b, void* out,
                                                          cudaStream_t s) {
  if (M <= 0) return cudaErrorInvalidValue;
  layernorm_gelu_k<<<M, 256, 0, s>>>(x, M, static_cast<const bf16*>(w), static_cast<const bf16*>(b),
                                     static_cast<bf16*>(out));
  return cudaGetLastError();
}

// ------------------------------------------------------------------------------------------------ the tower
namespace glm53_vision {

std::vector<std::uint16_t> interleave8(const std::vector<std::uint16_t>& gu, int features, int cols) {
  if (gu.size() != static_cast<size_t>(2) * features * cols || features % 8 != 0)
    throw std::runtime_error("interleave8: size");
  std::vector<std::uint16_t> out(gu.size());
  for (int r = 0; r < 2 * features; ++r) {
    const int group = r / 16, within = r % 16;
    const int src = within < 8 ? group * 8 + within : features + group * 8 + within - 8;
    std::copy(gu.begin() + static_cast<long long>(src) * cols, gu.begin() + static_cast<long long>(src + 1) * cols,
              out.begin() + static_cast<long long>(r) * cols);
  }
  return out;
}

#define VCK(x)                                                                         \
  do {                                                                                 \
    const cudaError_t e_ = (x);                                                        \
    if (e_ != cudaSuccess) throw std::runtime_error(std::string("vision tower: ") + #x + ": " + cudaGetErrorString(e_)); \
  } while (0)

void* GpuTower::up(const std::vector<std::uint16_t>& v) {
  void* p = nullptr;
  VCK(cudaMalloc(&p, v.size() * 2));
  allocs_.push_back(p);
  VCK(cudaMemcpy(p, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
  bytes_ += v.size() * 2;
  return p;
}

GpuTower::GpuTower(const TowerWeights& w, int max_tokens, bool ref, int mlp_rows, int merger_rows)
    : max_tokens_(max_tokens), ref_(ref) {
  if (max_tokens < 16 || max_tokens > 16384 || w.blocks.size() != static_cast<size_t>(kDepth))
    throw std::runtime_error("vision tower: bad max_tokens or weights");
  try {
    patch_w_ = up(w.patch_w);
    patch_b_ = up(w.patch_b);
    for (const Block& b : w.blocks) {
      Blk k;
      k.norm1 = up(b.norm1);
      k.norm2 = up(b.norm2);
      k.qkv_w = up(b.qkv_w);
      k.qkv_b = up(b.qkv_b);
      k.q_norm = up(b.q_norm);
      k.k_norm = up(b.k_norm);
      k.proj_w = up(b.proj_w);
      k.proj_b = up(b.proj_b);
      k.gu_w = up(interleave8(b.gu_w, kInter, kHidden));
      k.gu_b = up(interleave8(b.gu_b, kInter, 1));
      k.down_w = up(b.down_w);
      k.down_b = up(b.down_b);
      blk_.push_back(k);
    }
    post_norm_ = up(w.post_norm);
    ds_w_ = up(w.ds_w);
    ds_b_ = up(w.ds_b);
    m_proj_ = up(w.m_proj);
    m_ln_w_ = up(w.m_ln_w);
    m_ln_b_ = up(w.m_ln_b);
    m_gu_ = up(interleave8(w.m_gu, kProjInter, kOut));
    m_down_ = up(w.m_down);
    // scratch (aliases: the patch rows and the merger's FP32 rows live in the qkv region, the merger's BF16 rows in
    // the Q / K regions: each is dead when the other is used)
    const long long pmax = 4LL * max_tokens;
    pp_max_ = static_cast<int>((pmax + 127) / 128 * 128);
    mlp_rows_ = std::min<int>(pp_max_, mlp_rows > 0 ? mlp_rows : 8192);
    merger_rows_ = std::min<int>(max_tokens, merger_rows > 0 ? merger_rows : 2048);
    auto alloc = [&](size_t n) {
      void* p = nullptr;
      VCK(cudaMalloc(&p, n));
      allocs_.push_back(p);
      bytes_ += n;
      return p;
    };
    canvas_ = static_cast<std::uint8_t*>(alloc(static_cast<size_t>(max_tokens) * 28 * 28 * 3));
    x_ = static_cast<float*>(alloc(static_cast<size_t>(pp_max_) * kHidden * 4));
    h_ = alloc(static_cast<size_t>(pp_max_) * kHidden * 2);
    qkv_ = static_cast<float*>(alloc(static_cast<size_t>(pp_max_) * 3 * kHidden * 4));
    q_ = alloc(static_cast<size_t>(pp_max_) * kHidden * 2);
    k_ = alloc(static_cast<size_t>(pp_max_) * kHidden * 2);
    vt_ = alloc(static_cast<size_t>(pp_max_) * kHidden * 2);
    attn_ = alloc(static_cast<size_t>(pp_max_) * kHidden * 2);
    act_ = alloc(static_cast<size_t>(mlp_rows_) * kInter * 2);
    act2_ = alloc(static_cast<size_t>(merger_rows_) * kProjInter * 2);
  } catch (...) {
    for (void* p : allocs_) cudaFree(p);
    allocs_.clear();
    throw;
  }
}

GpuTower::~GpuTower() {
  for (void* p : allocs_) cudaFree(p);
}

#define VRET(x)                          \
  do {                                   \
    const cudaError_t e_ = (x);          \
    if (e_ != cudaSuccess) return e_;    \
  } while (0)

cudaError_t GpuTower::encode(const std::uint8_t* canvas, int height, int width, void* rows, cudaStream_t s) {
  if (height <= 0 || width <= 0 || height % 28 || width % 28) return cudaErrorInvalidValue;
  const int gw = width / kPatch, P = (height / kPatch) * gw, T = P / 4;
  if (T > max_tokens_) return cudaErrorInvalidValue;
  const int Pp = (P + 127) / 128 * 128, rf = ref_ ? 1 : 0;
  VRET(cudaMemcpyAsync(canvas_, canvas, static_cast<size_t>(height) * width * 3, cudaMemcpyHostToDevice, s));
  void* X0 = qkv_;  // BF16 [P][1176], dead before the first qkv
  VRET(mirage_glm53_vision_patchify(canvas_, height, width, X0, s));
  VRET(mirage_glm53_vision_gemm(kVisF32, X0, P, kInDim, patch_w_, kHidden, patch_b_, x_, rf, s));
  for (const Blk& b : blk_) {
    VRET(mirage_glm53_vision_rmsnorm(x_, P, b.norm1, h_, s));
    VRET(mirage_glm53_vision_gemm(kVisF32, h_, P, kHidden, b.qkv_w, 3 * kHidden, b.qkv_b, qkv_, rf, s));
    VRET(mirage_glm53_vision_qk_rope(qkv_, P, Pp, gw, b.q_norm, b.k_norm, q_, k_, vt_, s));
    VRET(mirage_glm53_vision_attention(q_, k_, vt_, P, Pp, attn_, rf, s));
    VRET(mirage_glm53_vision_gemm(kVisResid, attn_, P, kHidden, b.proj_w, kHidden, b.proj_b, x_, rf, s));
    VRET(mirage_glm53_vision_rmsnorm(x_, P, b.norm2, h_, s));
    for (int r0 = 0; r0 < P; r0 += mlp_rows_) {
      const int n = std::min(mlp_rows_, P - r0);
      const auto* hr = static_cast<const std::uint16_t*>(h_) + static_cast<long long>(r0) * kHidden;
      VRET(mirage_glm53_vision_gemm(kVisSwiglu, hr, n, kHidden, b.gu_w, 2 * kInter, b.gu_b, act_, rf, s));
      VRET(mirage_glm53_vision_gemm(kVisResid, act_, n, kInter, b.down_w, kHidden, b.down_b,
                                    x_ + static_cast<long long>(r0) * kHidden, rf, s));
    }
  }
  VRET(mirage_glm53_vision_rmsnorm(x_, P, post_norm_, h_, s));
  // downsample: the post-norm rows viewed as [T][4096] (4 consecutive patches = one merge window, ds_w [o][kh][kw][c])
  void* y = q_;       // BF16 [T][4096] (T * 8192 B = P * 2048 B = the Q region)
  float* z = qkv_;    // FP32 [T][4096]
  void* y2 = k_;      // BF16 [T][4096]
  VRET(mirage_glm53_vision_gemm(kVisBF16, h_, T, 4 * kHidden, ds_w_, kOut, ds_b_, y, rf, s));
  VRET(mirage_glm53_vision_gemm(kVisF32, y, T, kOut, m_proj_, kOut, nullptr, z, rf, s));
  VRET(mirage_glm53_vision_layernorm_gelu(z, T, m_ln_w_, m_ln_b_, y2, s));
  for (int r0 = 0; r0 < T; r0 += merger_rows_) {
    const int n = std::min(merger_rows_, T - r0);
    const auto* yr = static_cast<const std::uint16_t*>(y2) + static_cast<long long>(r0) * kOut;
    VRET(mirage_glm53_vision_gemm(kVisSwiglu, yr, n, kOut, m_gu_, 2 * kProjInter, nullptr, act2_, rf, s));
    VRET(mirage_glm53_vision_gemm(kVisBF16, act2_, n, kProjInter, m_down_, kOut, nullptr,
                                  static_cast<std::uint16_t*>(rows) + static_cast<long long>(r0) * kOut, rf, s));
  }
  return cudaSuccess;
}

}  // namespace glm53_vision
