// M = 1 decode twins of cuBLAS 13.1.1 internal::gemvx::kernel on narrower weight storage (V3, S5
// storage pair, 2026-10-01). The order is the one the prefill module pinned on GB10 with
// absorption-structured operands (cuda/prefill_gemvx_v41.cu, PROVENANCE.md): per output, Tx
// chains; element j belongs to chain (j / V) % Tx; each chain accumulates
// acc = fma(W[o][j], x[j], acc) in ascending j from +0; the Tx chain sums meet in the halving
// tree s[t] += s[t + w], w = Tx / 2 .. 1; y = fma(1, s[0], +0) + (+0), stored as FP32 or rounded
// to BF16. Only the weight storage differs from the call each twin replaces, and its widening is
// exact, so every FMA sees the same operands:
//   * Bf16W: BF16 storage of FP32 weights that are BF16 values widened (the ParallelHead's
//     FP32 promotion of the checkpoint BF16 lm_head): w = float(bf16).
//   * Fp8W<E>: E4M3 storage with UE8M0 scales of 32 x 32 blocks (the checkpoint's wo_a), dequantized
//     as the package's official fold did: w = float(BF16_RN(float(q) * float(s))) with
//     float(UE8M0 e) = 2^(e - 127) (e = 0: 2^-127, a subnormal; e = 255: NaN).
// x is BF16 (the LM head's FP32 input is the exact widening of the BF16 final norm).
//
// Schedule (M = 1, weight-bandwidth bound): a thread owns CPT = E / V consecutive chains of one
// output and reads E consecutive weight elements per round of Tx * V elements with one vector load,
// so TPR = Tx / CPT adjacent lanes cover one output row; U loads per thread stay in flight. The
// constant Resident weights are prefetched before griddepcontrol.wait (programmatic dependent
// launch: nothing written by the predecessor is read before the wait); x is read after it.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mirage_v41_gemvx {
// Internal linkage: each including translation unit (Plugin, prefill, tests) gets its own kernel
// instantiations, registered with its own fatbin (no cross-TU merging of __global__ templates).
namespace {

__device__ __forceinline__ float add_rn(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float fma_rn(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
__device__ __forceinline__ float bf_lo(unsigned word) { return __uint_as_float(word << 16); }
__device__ __forceinline__ float bf_hi(unsigned word) { return __uint_as_float(word & 0xffff0000U); }

// float(UE8M0 e) as torch converts float8_e8m0fnu.
__device__ __forceinline__ float e8m0_to_float(unsigned e) {
  return e == 0U ? __uint_as_float(0x00400000U)
                 : e == 255U ? __uint_as_float(0x7fc00000U) : __uint_as_float(e << 23);
}

// float(BF16_RN(float(E4M3 pair) * s)) for the two E4M3 bytes in the low 16 bits of `pair`.
__device__ __forceinline__ void fp8x2_dequant(unsigned pair, float s, float& lo, float& hi) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair & 0xffffU),
                                                   __NV_E4M3);
  __half_raw a, b;
  a.x = h.x;
  b.x = h.y;
  lo = __bfloat162float(__float2bfloat16_rn(mul_rn(__half2float(__half(a)), s)));
  hi = __bfloat162float(__float2bfloat16_rn(mul_rn(__half2float(__half(b)), s)));
}

// BF16 weights, 8 per 16-byte load.
struct Bf16W {
  using Elem = __nv_bfloat16;
  using Load = uint4;
  static constexpr int E = 8;
  static constexpr bool kScaled = false;
  __device__ static __forceinline__ void decode(const Load& v, float s, float (&w)[E]) {
    (void)s;
    w[0] = bf_lo(v.x); w[1] = bf_hi(v.x); w[2] = bf_lo(v.y); w[3] = bf_hi(v.y);
    w[4] = bf_lo(v.z); w[5] = bf_hi(v.z); w[6] = bf_lo(v.w); w[7] = bf_hi(v.w);
  }
};

// E4M3 weights with a UE8M0 scale per 32 x 32 block, E per load (8: uint2, 16: uint4).
template <int E_>
struct Fp8W;
template <>
struct Fp8W<8> {
  using Elem = std::uint8_t;
  using Load = uint2;
  static constexpr int E = 8;
  static constexpr bool kScaled = true;
  __device__ static __forceinline__ void decode(const Load& v, float s, float (&w)[E]) {
    fp8x2_dequant(v.x, s, w[0], w[1]); fp8x2_dequant(v.x >> 16, s, w[2], w[3]);
    fp8x2_dequant(v.y, s, w[4], w[5]); fp8x2_dequant(v.y >> 16, s, w[6], w[7]);
  }
};
template <>
struct Fp8W<16> {
  using Elem = std::uint8_t;
  using Load = uint4;
  static constexpr int E = 16;
  static constexpr bool kScaled = true;
  __device__ static __forceinline__ void decode(const Load& v, float s, float (&w)[E]) {
    fp8x2_dequant(v.x, s, w[0], w[1]); fp8x2_dequant(v.x >> 16, s, w[2], w[3]);
    fp8x2_dequant(v.y, s, w[4], w[5]); fp8x2_dequant(v.y >> 16, s, w[6], w[7]);
    fp8x2_dequant(v.z, s, w[8], w[9]); fp8x2_dequant(v.z >> 16, s, w[10], w[11]);
    fp8x2_dequant(v.w, s, w[12], w[13]); fp8x2_dequant(v.w >> 16, s, w[14], w[15]);
  }
};

// The halving tree over the Tx chain sums, s[t] += s[t + WIDTH] for t < WIDTH, WIDTH = Tx / 2 .. 1,
// where lane h of a row's TPR lanes holds chains [h * CPT, h * CPT + CPT) in acc. Afterwards
// lane 0's acc[0] is s[0].
template <int WIDTH, int CPT, int TPR>
__device__ __forceinline__ void halving_tree(float (&acc)[CPT], int h) {
  if constexpr (WIDTH >= 1) {
    if constexpr (WIDTH >= CPT) {  // partner chains live WIDTH / CPT lanes up
      constexpr int offset = WIDTH / CPT;
#pragma unroll
      for (int c = 0; c < CPT; ++c) {
        const float other = __shfl_down_sync(0xffffffffU, acc[c], offset, TPR);
        if (h < offset) acc[c] = add_rn(acc[c], other);
      }
    } else {  // WIDTH <= CPT / 2: both chains are this lane's (only lane 0's are used)
#pragma unroll
      for (int c = 0; c < WIDTH; ++c) acc[c] = add_rn(acc[c], acc[c + WIDTH]);
    }
    halving_tree<WIDTH / 2, CPT, TPR>(acc, h);
  }
}

template <int TX, int V, class W>
struct Shape {
  static constexpr int E = W::E;
  static_assert(E % V == 0, "a load holds whole chain runs");
  static constexpr int CPT = E / V;  // chains per thread
  static_assert(TX % CPT == 0, "a row's chains split evenly over its lanes");
  static constexpr int TPR = TX / CPT;  // lanes per output row
  static_assert(TPR >= 1 && TPR <= 32 && 32 % TPR == 0, "a row's lanes fit one warp");
  static constexpr int RPW = 32 / TPR;  // rows per warp
  static constexpr int ROUND = TX * V;  // elements per round (every chain once)
};

// y[g * y_stride + r] for r in [0, rows), g = blockIdx.y:
//   gemvx(W[g * w_stride + r * k + j], x[g * x_stride + j]) over j in [0, k).
// k % (Tx * V * U) == 0; rows % (RPW * warps per block) == 0 (the launcher checks).
// scale (Fp8W only): UE8M0 [scale_rows][k / 32] with row (g * rows + r) / 32 — the groups are
// consecutive row blocks of one matrix, as the rank's wo_a.
template <int TX, int V, class W, int U, bool YBf16>
__global__ void __launch_bounds__(256) gemv_m1(const __nv_bfloat16* __restrict__ x, long long x_stride,
                                               const typename W::Elem* __restrict__ w, long long w_stride,
                                               const std::uint8_t* __restrict__ scale, void* __restrict__ y,
                                               long long y_stride, int rows, int k) {
  using S = Shape<TX, V, W>;
  using Load = typename W::Load;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int lane = static_cast<int>(threadIdx.x & 31U);
  const int warp = static_cast<int>(threadIdx.x >> 5U);
  const int warps = static_cast<int>(blockDim.x >> 5U);
  const int h = lane % S::TPR;
  const int row = (static_cast<int>(blockIdx.x) * warps + warp) * S::RPW + lane / S::TPR;
  const int group = static_cast<int>(blockIdx.y);
  const int rounds = k / S::ROUND;
  const auto* wrow = w + static_cast<std::size_t>(group) * static_cast<std::size_t>(w_stride) +
                     static_cast<std::size_t>(row) * static_cast<std::size_t>(k) + h * S::E;
  const auto load_w = [&](int n) {
    return __ldg(reinterpret_cast<const Load*>(wrow + static_cast<std::size_t>(n) * S::ROUND));
  };
  Load buffer[U];
#pragma unroll
  for (int u = 0; u < U; ++u) buffer[u] = load_w(u);  // constant Resident weights only
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const __nv_bfloat16* xg = x + static_cast<std::size_t>(group) * static_cast<std::size_t>(x_stride) + h * S::E;
  const std::uint8_t* srow = nullptr;
  if constexpr (W::kScaled)
    srow = scale + static_cast<std::size_t>((group * rows + row) / 32) * static_cast<std::size_t>(k / 32);
  float acc[S::CPT];
#pragma unroll
  for (int c = 0; c < S::CPT; ++c) acc[c] = 0.0F;
  for (int n0 = 0; n0 < rounds; n0 += U) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int n = n0 + u;
      const Load current = buffer[u];
      if (n + U < rounds) buffer[u] = load_w(n + U);
      float s = 1.0F;
      if constexpr (W::kScaled) s = e8m0_to_float(__ldg(srow + (n * S::ROUND + h * S::E) / 32));
      float wv[S::E];
      W::decode(current, s, wv);
      float xv[S::E];
#pragma unroll
      for (int q = 0; q < S::E; q += 8) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(xg + static_cast<std::size_t>(n) * S::ROUND + q));
        xv[q + 0] = bf_lo(v.x); xv[q + 1] = bf_hi(v.x); xv[q + 2] = bf_lo(v.y); xv[q + 3] = bf_hi(v.y);
        xv[q + 4] = bf_lo(v.z); xv[q + 5] = bf_hi(v.z); xv[q + 6] = bf_lo(v.w); xv[q + 7] = bf_hi(v.w);
      }
#pragma unroll
      for (int e = 0; e < S::E; ++e) acc[e / V] = fma_rn(wv[e], xv[e], acc[e / V]);
    }
  }
  halving_tree<TX / 2, S::CPT, S::TPR>(acc, h);
  if (h == 0) {
    const float result = add_rn(fma_rn(1.0F, acc[0], 0.0F), 0.0F);
    const std::size_t at = static_cast<std::size_t>(group) * static_cast<std::size_t>(y_stride) + row;
    if constexpr (YBf16) static_cast<__nv_bfloat16*>(y)[at] = __float2bfloat16_rn(result);
    else static_cast<float*>(y)[at] = result;
  }
}

// ---- Shared-memory staged schedule (production) -----------------------------------------------
// Same per-output arithmetic as gemv_m1 (V = 1): chain t of Tx accumulates elements j = p Tx + t
// in ascending p from +0, then the halving tree and fma(1, s, 0) + 0. A CTA of 256 threads owns
// 32 consecutive output rows; KC-element chunks of those rows are copied global -> shared with
// coalesced 16-byte cp.async (consecutive threads along a row), STAGES chunks in flight. Lane
// group of 8 lanes = one row; lane l keeps chains [l CPT, l CPT + CPT) (CPT = Tx / 8). The
// constant weights' first chunks are issued before griddepcontrol.wait; x (BF16, the whole k of
// the CTA's group) is copied to shared memory after it.
__device__ __forceinline__ void cp_async16(void* shared, const void* global) {
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(address), "l"(global) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

template <int TX, bool Fp8, int KC, int STAGES>
struct Staged {
  static constexpr int kRows = 32, kThreads = 256, kLanesPerRow = 8;
  static constexpr int CPT = TX / kLanesPerRow;
  static_assert(CPT == 2 || CPT == 4, "chains per lane");
  static constexpr int kElem = Fp8 ? 1 : 2;
  static constexpr int kRowBytes = KC * kElem;
  static constexpr int kStride = kRowBytes + 32;  // 8-bank shift per row: 4 rows per warp hit distinct banks
  static constexpr int kVecPerRow = kRowBytes / 16;
  static constexpr int kVecPerChunk = kRows * kVecPerRow;
  static_assert(kVecPerChunk % kThreads == 0 && KC % TX == 0, "chunk shape");
  static constexpr int kStageBytes = kRows * kStride;
  static constexpr int kPeriods = KC / TX;
  // Dynamic shared memory for k elements of x.
  static constexpr std::size_t smem_bytes(int k) {
    return static_cast<std::size_t>(STAGES) * kStageBytes + static_cast<std::size_t>(k) * 2;
  }
};

// y[g * y_stride + r] for r in [0, rows), g = blockIdx.y; W row r of group g at
// w + g * w_stride + r * k (elements). Fp8: scale UE8M0 [.][k / 32], row (g * rows + r) / 32.
// rows % 32 == 0, k % KC == 0 (the launcher checks).
template <int TX, bool Fp8, int KC, int STAGES, bool YBf16>
__global__ void __launch_bounds__(256) gemv_staged(const __nv_bfloat16* __restrict__ x, long long x_stride,
                                                   const void* __restrict__ w_raw, long long w_stride,
                                                   const std::uint8_t* __restrict__ scale, void* __restrict__ y,
                                                   long long y_stride, int rows, int k) {
  using P = Staged<TX, Fp8, KC, STAGES>;
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* stages = smem;
  auto* xs = reinterpret_cast<__nv_bfloat16*>(smem + STAGES * P::kStageBytes);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = static_cast<int>(threadIdx.x);
  const int group = static_cast<int>(blockIdx.y);
  const int row0 = static_cast<int>(blockIdx.x) * P::kRows;
  const auto* wbase = static_cast<const unsigned char*>(w_raw) +
                      (static_cast<std::size_t>(group) * static_cast<std::size_t>(w_stride) +
                       static_cast<std::size_t>(row0) * static_cast<std::size_t>(k)) * P::kElem;
  const std::size_t row_bytes = static_cast<std::size_t>(k) * P::kElem;
  const int chunks = k / KC;
  const auto issue = [&](int chunk) {
    if (chunk < chunks) {
      unsigned char* dst = stages + (chunk % STAGES) * P::kStageBytes;
#pragma unroll
      for (int n = 0; n < P::kVecPerChunk / P::kThreads; ++n) {
        const int v = tid + P::kThreads * n;
        const int r = v / P::kVecPerRow, c = v % P::kVecPerRow;
        cp_async16(dst + r * P::kStride + c * 16,
                   wbase + static_cast<std::size_t>(r) * row_bytes + static_cast<std::size_t>(chunk) * P::kRowBytes +
                       c * 16);
      }
    }
    cp_async_commit();  // possibly empty: keeps the group count uniform
  };
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) issue(s);  // constant Resident weights only
  asm volatile("griddepcontrol.wait;" ::: "memory");
  {
    const auto* xg = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(group) * static_cast<std::size_t>(x_stride));
    for (int v = tid; v < k / 8; v += P::kThreads) reinterpret_cast<uint4*>(xs)[v] = __ldg(xg + v);
  }
  const int lane = tid & 31, warp = tid >> 5;
  const int l = lane % P::kLanesPerRow;
  const int r = warp * (32 / P::kLanesPerRow) + lane / P::kLanesPerRow;
  const std::uint8_t* srow = nullptr;
  if constexpr (Fp8)
    srow = scale + static_cast<std::size_t>((group * rows + row0 + r) / 32) * static_cast<std::size_t>(k / 32);
  float acc[P::CPT];
#pragma unroll
  for (int c = 0; c < P::CPT; ++c) acc[c] = 0.0F;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    issue(chunk + STAGES - 1);
    cp_async_wait<STAGES - 1>();
    __syncthreads();
    const unsigned char* row = stages + (chunk % STAGES) * P::kStageBytes + r * P::kStride;
#pragma unroll
    for (int p = 0; p < P::kPeriods; ++p) {
      const int e = p * TX + l * P::CPT;  // first element of this lane's chains in the chunk
      const int j = chunk * KC + e;       // ... in the row
      float wv[P::CPT], xv[P::CPT];
      if constexpr (Fp8) {
        const unsigned q = *reinterpret_cast<const unsigned*>(row + e);
        const float s = e8m0_to_float(__ldg(srow + j / 32));
        fp8x2_dequant(q, s, wv[0], wv[1]);
        fp8x2_dequant(q >> 16, s, wv[2], wv[3]);
        const uint2 xx = *reinterpret_cast<const uint2*>(xs + j);
        xv[0] = bf_lo(xx.x); xv[1] = bf_hi(xx.x); xv[2] = bf_lo(xx.y); xv[3] = bf_hi(xx.y);
      } else {
        const unsigned ww = *reinterpret_cast<const unsigned*>(row + e * 2);
        wv[0] = bf_lo(ww); wv[1] = bf_hi(ww);
        const unsigned xx = *reinterpret_cast<const unsigned*>(xs + j);
        xv[0] = bf_lo(xx); xv[1] = bf_hi(xx);
      }
#pragma unroll
      for (int c = 0; c < P::CPT; ++c) acc[c] = fma_rn(wv[c], xv[c], acc[c]);
    }
    __syncthreads();  // the stage is refilled next
  }
  cp_async_wait<0>();
  halving_tree<TX / 2, P::CPT, P::kLanesPerRow>(acc, l);
  if (l == 0) {
    const float result = add_rn(fma_rn(1.0F, acc[0], 0.0F), 0.0F);
    const std::size_t at = static_cast<std::size_t>(group) * static_cast<std::size_t>(y_stride) + row0 + r;
    if constexpr (YBf16) static_cast<__nv_bfloat16*>(y)[at] = __float2bfloat16_rn(result);
    else static_cast<float*>(y)[at] = result;
  }
}

// Host launcher of gemv_staged. `configured` is the caller's per-instantiation state (0: not yet, 1: the
// 64 KiB dynamic shared memory limit is set); the caller serializes launches of one instantiation. No
// function-local static here: in this internal-linkage header its mangled name would embed nvcc's
// per-run temporary file name and make builds of identical sources differ byte-wise across hosts.
template <int TX, bool Fp8, int KC, int STAGES, bool YBf16>
cudaError_t launch_staged(int& configured, dim3 grid, cudaStream_t stream, bool pdl, const __nv_bfloat16* x,
                          long long x_stride, const void* w, long long w_stride, const std::uint8_t* scale, void* y,
                          long long y_stride, int rows, int k) {
  using P = Staged<TX, Fp8, KC, STAGES>;
  const auto kernel = gemv_staged<TX, Fp8, KC, STAGES, YBf16>;
  const std::size_t bytes = P::smem_bytes(k);
  if (configured == 0) {
    const cudaError_t status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
    if (status != cudaSuccess) return status;
    configured = 1;
  }
  if (bytes > 64 * 1024 || rows % P::kRows != 0 || k % KC != 0) return cudaErrorInvalidValue;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = dim3(P::kThreads, 1, 1);
  config.dynamicSmemBytes = bytes;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = pdl ? 1U : 0U;
  return cudaLaunchKernelEx(&config, kernel, x, x_stride, w, w_stride, scale, y, y_stride, rows, k);
}

// ---- T token rows over one weight read (speculative verify, design §8.1 (B)) ------------------
// BF16 weights only (the LM head). Per (token, output) the arithmetic of gemv_staged<TX, false, ...>:
// chain t of Tx accumulates j = p Tx + t in ascending p from +0, then the halving tree and
// fma(1, s, 0) + 0. The weight chunk staged in shared memory is consumed by all T tokens; a token's
// x is read from global (2 BF16 per lane per period, L1/L2-resident: T x k x 2 bytes in all).
// y[t * y_ld + r] for t < T (FP32).
template <int TX, int KC, int STAGES, int T>
__global__ void __launch_bounds__(256) gemv_staged_rows(const __nv_bfloat16* __restrict__ x, long long x_ld,
                                                        const void* __restrict__ w_raw, float* __restrict__ y,
                                                        long long y_ld, int k) {
  using P = Staged<TX, false, KC, STAGES>;
  static_assert(P::CPT == 2, "BF16 rows: two chains per lane (one 32-bit word)");
  extern __shared__ __align__(16) unsigned char smem[];
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = static_cast<int>(threadIdx.x);
  const int row0 = static_cast<int>(blockIdx.x) * P::kRows;
  const auto* wbase = static_cast<const unsigned char*>(w_raw) +
                      static_cast<std::size_t>(row0) * static_cast<std::size_t>(k) * P::kElem;
  const std::size_t row_bytes = static_cast<std::size_t>(k) * P::kElem;
  const int chunks = k / KC;
  const auto issue = [&](int chunk) {
    if (chunk < chunks) {
      unsigned char* dst = smem + (chunk % STAGES) * P::kStageBytes;
#pragma unroll
      for (int n = 0; n < P::kVecPerChunk / P::kThreads; ++n) {
        const int v = tid + P::kThreads * n;
        const int r = v / P::kVecPerRow, c = v % P::kVecPerRow;
        cp_async16(dst + r * P::kStride + c * 16,
                   wbase + static_cast<std::size_t>(r) * row_bytes + static_cast<std::size_t>(chunk) * P::kRowBytes +
                       c * 16);
      }
    }
    cp_async_commit();
  };
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) issue(s);  // constant Resident weights only
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int lane = tid & 31, warp = tid >> 5;
  const int l = lane % P::kLanesPerRow;
  const int r = warp * (32 / P::kLanesPerRow) + lane / P::kLanesPerRow;
  float acc[T][2];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t][0] = acc[t][1] = 0.0F;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    issue(chunk + STAGES - 1);
    cp_async_wait<STAGES - 1>();
    __syncthreads();
    const unsigned char* row = smem + (chunk % STAGES) * P::kStageBytes + r * P::kStride;
#pragma unroll
    for (int p = 0; p < P::kPeriods; ++p) {
      const int e = p * TX + l * 2;
      const int j = chunk * KC + e;
      const unsigned ww = *reinterpret_cast<const unsigned*>(row + e * 2);
      const float w0 = bf_lo(ww), w1 = bf_hi(ww);
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const unsigned xx = __ldg(reinterpret_cast<const unsigned*>(x + static_cast<std::size_t>(t) * x_ld + j));
        acc[t][0] = fma_rn(w0, bf_lo(xx), acc[t][0]);
        acc[t][1] = fma_rn(w1, bf_hi(xx), acc[t][1]);
      }
    }
    __syncthreads();
  }
  cp_async_wait<0>();
#pragma unroll
  for (int t = 0; t < T; ++t) {
    halving_tree<TX / 2, 2, P::kLanesPerRow>(acc[t], l);
    if (l == 0) y[static_cast<std::size_t>(t) * y_ld + row0 + r] = add_rn(fma_rn(1.0F, acc[t][0], 0.0F), 0.0F);
  }
}

template <int TX, int KC, int STAGES, int T>
cudaError_t launch_staged_rows(int& configured, int rows, cudaStream_t stream, bool pdl, const __nv_bfloat16* x,
                               long long x_ld, const void* w, float* y, long long y_ld, int k) {
  using P = Staged<TX, false, KC, STAGES>;
  const auto kernel = gemv_staged_rows<TX, KC, STAGES, T>;
  const std::size_t bytes = static_cast<std::size_t>(STAGES) * P::kStageBytes;
  if (configured == 0) {
    const cudaError_t status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
    if (status != cudaSuccess) return status;
    configured = 1;
  }
  if (bytes > 64 * 1024 || rows % P::kRows != 0 || k % KC != 0) return cudaErrorInvalidValue;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(rows / P::kRows), 1, 1);
  config.blockDim = dim3(P::kThreads, 1, 1);
  config.dynamicSmemBytes = bytes;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = pdl ? 1U : 0U;
  return cudaLaunchKernelEx(&config, kernel, x, x_ld, w, y, y_ld, k);
}

// ---- T token rows, FP8 wo_a (chunk-major x [groups / 2][T][8192], y [T][groups * 1024]) ----
// Per (token, group, output) the arithmetic of gemv_staged<TX, true, ...>; one weight stage
// serves all T tokens. grid (out_tiles, groups).
template <int TX, int KC, int STAGES, int T>
__global__ void __launch_bounds__(256) gemv_staged_fp8_rows(const __nv_bfloat16* __restrict__ x, int tokens,
                                                            const void* __restrict__ w_raw, long long w_stride,
                                                            const std::uint8_t* __restrict__ scale,
                                                            __nv_bfloat16* __restrict__ y, int rows, int k) {
  using P = Staged<TX, true, KC, STAGES>;
  static_assert(P::CPT == 4, "FP8 rows: four chains per lane");
  extern __shared__ __align__(16) unsigned char smem[];
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = static_cast<int>(threadIdx.x);
  const int group = static_cast<int>(blockIdx.y);
  const int row0 = static_cast<int>(blockIdx.x) * P::kRows;
  const auto* wbase = static_cast<const unsigned char*>(w_raw) +
                      (static_cast<std::size_t>(group) * static_cast<std::size_t>(w_stride) +
                       static_cast<std::size_t>(row0) * static_cast<std::size_t>(k)) *
                          P::kElem;
  const std::size_t row_bytes = static_cast<std::size_t>(k) * P::kElem;
  const int chunks = k / KC;
  const auto issue = [&](int chunk) {
    if (chunk < chunks) {
      unsigned char* dst = smem + (chunk % STAGES) * P::kStageBytes;
#pragma unroll
      for (int n = 0; n < P::kVecPerChunk / P::kThreads; ++n) {
        const int v = tid + P::kThreads * n;
        const int r = v / P::kVecPerRow, c = v % P::kVecPerRow;
        cp_async16(dst + r * P::kStride + c * 16,
                   wbase + static_cast<std::size_t>(r) * row_bytes + static_cast<std::size_t>(chunk) * P::kRowBytes +
                       c * 16);
      }
    }
    cp_async_commit();
  };
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) issue(s);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int lane = tid & 31, warp = tid >> 5;
  const int l = lane % P::kLanesPerRow;
  const int r = warp * (32 / P::kLanesPerRow) + lane / P::kLanesPerRow;
  const std::uint8_t* srow =
      scale + static_cast<std::size_t>((group * rows + row0 + r) / 32) * static_cast<std::size_t>(k / 32);
  float acc[T][4];
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[t][c] = 0.0F;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    issue(chunk + STAGES - 1);
    cp_async_wait<STAGES - 1>();
    __syncthreads();
    const unsigned char* row = smem + (chunk % STAGES) * P::kStageBytes + r * P::kStride;
#pragma unroll
    for (int p = 0; p < P::kPeriods; ++p) {
      const int e = p * TX + l * P::CPT;
      const int j = chunk * KC + e;
      const unsigned q = *reinterpret_cast<const unsigned*>(row + e);
      const float s = e8m0_to_float(__ldg(srow + j / 32));
      float wv[4];
      fp8x2_dequant(q, s, wv[0], wv[1]);
      fp8x2_dequant(q >> 16, s, wv[2], wv[3]);
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const auto* xt = x + (static_cast<std::size_t>(group / 2) * tokens + t) * 8192 +
                         static_cast<std::size_t>(group % 2) * 4096;
        const uint2 xx = __ldg(reinterpret_cast<const uint2*>(xt + j));
        acc[t][0] = fma_rn(wv[0], bf_lo(xx.x), acc[t][0]);
        acc[t][1] = fma_rn(wv[1], bf_hi(xx.x), acc[t][1]);
        acc[t][2] = fma_rn(wv[2], bf_lo(xx.y), acc[t][2]);
        acc[t][3] = fma_rn(wv[3], bf_hi(xx.y), acc[t][3]);
      }
    }
    __syncthreads();
  }
  cp_async_wait<0>();
#pragma unroll
  for (int t = 0; t < T; ++t) {
    halving_tree<TX / 2, P::CPT, P::kLanesPerRow>(acc[t], l);
    if (l == 0)
      // y [T][groups * rows]: 4 groups (TP2) or 2 (TP4) of 1,024 rows.
      y[(static_cast<std::size_t>(t) * gridDim.y + static_cast<std::size_t>(group)) * rows + row0 + r] =
          __float2bfloat16_rn(add_rn(fma_rn(1.0F, acc[t][0], 0.0F), 0.0F));
  }
}

template <int TX, int KC, int STAGES, int T>
cudaError_t launch_staged_fp8_rows(int& configured, int rows, int tokens, int groups, cudaStream_t stream, bool pdl,
                                   const __nv_bfloat16* x, const void* w, long long w_stride,
                                   const std::uint8_t* scale, __nv_bfloat16* y, int k) {
  using P = Staged<TX, true, KC, STAGES>;
  const auto kernel = gemv_staged_fp8_rows<TX, KC, STAGES, T>;
  const std::size_t bytes = static_cast<std::size_t>(STAGES) * P::kStageBytes;
  if (configured == 0) {
    const cudaError_t status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
    if (status != cudaSuccess) return status;
    configured = 1;
  }
  if (bytes > 64 * 1024 || rows % P::kRows != 0 || k % KC != 0 || tokens != T || groups < 1)
    return cudaErrorInvalidValue;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(rows / P::kRows), static_cast<unsigned>(groups), 1);
  config.blockDim = dim3(P::kThreads, 1, 1);
  config.dynamicSmemBytes = bytes;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = pdl ? 1U : 0U;
  return cudaLaunchKernelEx(&config, kernel, x, tokens, w, w_stride, scale, y, rows, k);
}

// ---- T token rows, FP8 weights, FP32 outputs (D4 H8: the drafter's FP8 LM head) ----------
// x BF16 [T][x_ld], W E4M3 [rows][k] with UE8M0 32 x 32 block scales [rows / 32][k / 32],
// y FP32 [T][y_ld]. Per (token, output) the arithmetic of gemv_staged<TX, true, KC, STAGES, false>
// on that token's row (chain c of lane l accumulates the elements p * TX + 4 l + c in ascending
// p from +0, then the halving tree and fma(1, s, 0) + 0); one weight stage serves all T tokens.
template <int TX, int KC, int STAGES, int T>
__global__ void __launch_bounds__(256) gemv_staged_fp8_rows_f32(const __nv_bfloat16* __restrict__ x, long long x_ld,
                                                                const void* __restrict__ w_raw,
                                                                const std::uint8_t* __restrict__ scale,
                                                                float* __restrict__ y, long long y_ld, int k) {
  using P = Staged<TX, true, KC, STAGES>;
  static_assert(P::CPT == 4, "FP8 rows: four chains per lane");
  extern __shared__ __align__(16) unsigned char smem[];
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = static_cast<int>(threadIdx.x);
  const int row0 = static_cast<int>(blockIdx.x) * P::kRows;
  const auto* wbase = static_cast<const unsigned char*>(w_raw) +
                      static_cast<std::size_t>(row0) * static_cast<std::size_t>(k) * P::kElem;
  const std::size_t row_bytes = static_cast<std::size_t>(k) * P::kElem;
  const int chunks = k / KC;
  const auto issue = [&](int chunk) {
    if (chunk < chunks) {
      unsigned char* dst = smem + (chunk % STAGES) * P::kStageBytes;
#pragma unroll
      for (int n = 0; n < P::kVecPerChunk / P::kThreads; ++n) {
        const int v = tid + P::kThreads * n;
        const int r = v / P::kVecPerRow, c = v % P::kVecPerRow;
        cp_async16(dst + r * P::kStride + c * 16,
                   wbase + static_cast<std::size_t>(r) * row_bytes + static_cast<std::size_t>(chunk) * P::kRowBytes +
                       c * 16);
      }
    }
    cp_async_commit();
  };
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) issue(s);  // constant Resident weights only
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int lane = tid & 31, warp = tid >> 5;
  const int l = lane % P::kLanesPerRow;
  const int r = warp * (32 / P::kLanesPerRow) + lane / P::kLanesPerRow;
  const std::uint8_t* srow = scale + static_cast<std::size_t>((row0 + r) / 32) * static_cast<std::size_t>(k / 32);
  float acc[T][4];
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[t][c] = 0.0F;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    issue(chunk + STAGES - 1);
    cp_async_wait<STAGES - 1>();
    __syncthreads();
    const unsigned char* row = smem + (chunk % STAGES) * P::kStageBytes + r * P::kStride;
#pragma unroll
    for (int p = 0; p < P::kPeriods; ++p) {
      const int e = p * TX + l * P::CPT;
      const int j = chunk * KC + e;
      const unsigned q = *reinterpret_cast<const unsigned*>(row + e);
      const float s = e8m0_to_float(__ldg(srow + j / 32));
      float wv[4];
      fp8x2_dequant(q, s, wv[0], wv[1]);
      fp8x2_dequant(q >> 16, s, wv[2], wv[3]);
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const uint2 xx = __ldg(reinterpret_cast<const uint2*>(x + static_cast<std::size_t>(t) * x_ld + j));
        acc[t][0] = fma_rn(wv[0], bf_lo(xx.x), acc[t][0]);
        acc[t][1] = fma_rn(wv[1], bf_hi(xx.x), acc[t][1]);
        acc[t][2] = fma_rn(wv[2], bf_lo(xx.y), acc[t][2]);
        acc[t][3] = fma_rn(wv[3], bf_hi(xx.y), acc[t][3]);
      }
    }
    __syncthreads();
  }
  cp_async_wait<0>();
#pragma unroll
  for (int t = 0; t < T; ++t) {
    halving_tree<TX / 2, P::CPT, P::kLanesPerRow>(acc[t], l);
    if (l == 0) y[static_cast<std::size_t>(t) * y_ld + row0 + r] = add_rn(fma_rn(1.0F, acc[t][0], 0.0F), 0.0F);
  }
}

template <int TX, int KC, int STAGES, int T>
cudaError_t launch_staged_fp8_rows_f32(int& configured, int rows, cudaStream_t stream, bool pdl,
                                       const __nv_bfloat16* x, long long x_ld, const void* w,
                                       const std::uint8_t* scale, float* y, long long y_ld, int k) {
  using P = Staged<TX, true, KC, STAGES>;
  const auto kernel = gemv_staged_fp8_rows_f32<TX, KC, STAGES, T>;
  const std::size_t bytes = static_cast<std::size_t>(STAGES) * P::kStageBytes;
  if (configured == 0) {
    const cudaError_t status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
    if (status != cudaSuccess) return status;
    configured = 1;
  }
  if (bytes > 64 * 1024 || rows % P::kRows != 0 || k % KC != 0) return cudaErrorInvalidValue;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(rows / P::kRows), 1, 1);
  config.blockDim = dim3(P::kThreads, 1, 1);
  config.dynamicSmemBytes = bytes;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = pdl ? 1U : 0U;
  return cudaLaunchKernelEx(&config, kernel, x, x_ld, w, scale, y, y_ld, k);
}

}  // namespace
}  // namespace mirage_v41_gemvx
