// M10-3: wo_a at 2..8 verify-span rows with every token's x chunk staged in
// shared memory next to the weight chunk (prefill side only; the decode's and
// the drafter's mirage_v41_wo_a_fp8_rows_groups in cuda/decode_gemvx_v41.cuh
// stay as they are).
//
// Per (token, group, output) the arithmetic is gemv_staged<32, true, ...>'s
// (and gemv_staged_fp8_rows'): chain t of Tx = 32 accumulates the dequantized
// weight times x[j] for j = p * 32 + t in ascending p from +0
// (w = float(BF16_RN(float(E4M3) * 2^(s - 127)))), then the halving tree and
// bf16(fma(1, s, 0) + 0). Only where x comes from differs: the rows kernel
// reads it per period from global memory (T loads per period, L1 latency on
// the FMA chain's critical path); here a chunk of KC elements of all T tokens
// rides the weight chunk's cp.async ring, so every period reads x from shared
// memory as the M = 1 kernel does. KC and the stage count only partition the
// ascending j loop: the chains are unchanged.
//
// Layout contract (gemv_staged_fp8_rows'): x chunk-major [groups / 2][T][8192]
// BF16 (group g reads row (g / 2, t) at column (g % 2) * 4096), W E4M3
// [groups][1024][4096] at w + g * 1024 * 4096, scales UE8M0 [32 groups][128],
// y BF16 [T][groups * 1024].
#pragma once

#include "decode_gemvx_v41.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mirage_v41_gemvx {
namespace {

template <int KC, int STAGES, int T>
struct WoARowsStaged {
  using P = Staged<32, true, KC, STAGES>;
  static_assert(P::CPT == 4, "four chains per lane");
  static_assert(STAGES == 3 || STAGES == 4, "the cp.async accounting below covers 3 or 4 stages");
  static constexpr int kXStageBytes = T * KC * 2;            // BF16 [T][KC]
  static constexpr int kXVec = kXStageBytes / 16;            // 16-byte copies per stage
  static_assert(kXStageBytes % 16 == 0 && KC % 8 == 0, "x chunk shape");
  static constexpr std::size_t kSmem = static_cast<std::size_t>(STAGES) * (P::kStageBytes + kXStageBytes);
};

template <int KC, int STAGES, int T>
__global__ void __launch_bounds__(256) wo_a_rows_staged(const __nv_bfloat16* __restrict__ x, int tokens,
                                                        const void* __restrict__ w_raw, long long w_stride,
                                                        const std::uint8_t* __restrict__ scale,
                                                        __nv_bfloat16* __restrict__ y, int rows, int k) {
  using L = WoARowsStaged<KC, STAGES, T>;
  using P = typename L::P;
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* wstages = smem;
  unsigned char* xstages = smem + STAGES * P::kStageBytes;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = static_cast<int>(threadIdx.x);
  const int group = static_cast<int>(blockIdx.y);
  const int row0 = static_cast<int>(blockIdx.x) * P::kRows;
  const auto* wbase = static_cast<const unsigned char*>(w_raw) +
                      (static_cast<std::size_t>(group) * static_cast<std::size_t>(w_stride) +
                       static_cast<std::size_t>(row0) * static_cast<std::size_t>(k));
  const std::size_t row_bytes = static_cast<std::size_t>(k);
  const int chunks = k / KC;
  // Token t's x row of this group (chunk-major, as gemv_staged_fp8_rows reads it).
  const auto* xg = reinterpret_cast<const unsigned char*>(x + static_cast<std::size_t>(group / 2) * tokens * 8192 +
                                                          static_cast<std::size_t>(group % 2) * 4096);
  const auto issue_w = [&](int chunk) {
    if (chunk < chunks) {
      unsigned char* dst = wstages + (chunk % STAGES) * P::kStageBytes;
#pragma unroll
      for (int n = 0; n < P::kVecPerChunk / P::kThreads; ++n) {
        const int v = tid + P::kThreads * n;
        const int r = v / P::kVecPerRow, c = v % P::kVecPerRow;
        cp_async16(dst + r * P::kStride + c * 16,
                   wbase + static_cast<std::size_t>(r) * row_bytes + static_cast<std::size_t>(chunk) * P::kRowBytes +
                       c * 16);
      }
    }
  };
  const auto issue_x = [&](int chunk) {
    if (chunk < chunks) {
      unsigned char* dst = xstages + (chunk % STAGES) * L::kXStageBytes;
      constexpr int per_token = KC * 2 / 16;
      for (int v = tid; v < L::kXVec; v += P::kThreads) {
        const int t = v / per_token, c = v % per_token;
        cp_async16(dst + t * KC * 2 + c * 16,
                   xg + static_cast<std::size_t>(t) * 8192 * 2 + static_cast<std::size_t>(chunk) * KC * 2 + c * 16);
      }
    }
  };
  // Groups: W0 .. W(S-2) (constant Resident weights, before the wait), then
  // X(0..S-2) as one group, then one group (W + X) per later chunk.
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    issue_w(s);
    cp_async_commit();
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) issue_x(s);
  cp_async_commit();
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
    issue_w(chunk + STAGES - 1);
    issue_x(chunk + STAGES - 1);
    cp_async_commit();  // possibly empty: keeps the group count uniform
    // Chunk c's weights and x are complete once at most min(c + 1, S - 1)
    // newer groups are pending (the shared X group sits after W(S-2)).
    if (chunk == 0) cp_async_wait<1>();
    else if (STAGES == 4 && chunk == 1) cp_async_wait<2>();
    else cp_async_wait<STAGES - 1>();
    __syncthreads();
    const unsigned char* row = wstages + (chunk % STAGES) * P::kStageBytes + r * P::kStride;
    const auto* xs = reinterpret_cast<const __nv_bfloat16*>(xstages + (chunk % STAGES) * L::kXStageBytes);
#pragma unroll
    for (int p = 0; p < P::kPeriods; ++p) {
      const int e = p * 32 + l * P::CPT;  // first element of this lane's chains in the chunk
      const int j = chunk * KC + e;
      const unsigned q = *reinterpret_cast<const unsigned*>(row + e);
      const float s = e8m0_to_float(__ldg(srow + j / 32));
      float wv[4];
      fp8x2_dequant(q, s, wv[0], wv[1]);
      fp8x2_dequant(q >> 16, s, wv[2], wv[3]);
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const uint2 xx = *reinterpret_cast<const uint2*>(xs + t * KC + e);
        acc[t][0] = fma_rn(wv[0], bf_lo(xx.x), acc[t][0]);
        acc[t][1] = fma_rn(wv[1], bf_hi(xx.x), acc[t][1]);
        acc[t][2] = fma_rn(wv[2], bf_lo(xx.y), acc[t][2]);
        acc[t][3] = fma_rn(wv[3], bf_hi(xx.y), acc[t][3]);
      }
    }
    __syncthreads();  // the stage is refilled next
  }
  cp_async_wait<0>();
#pragma unroll
  for (int t = 0; t < T; ++t) {
    halving_tree<16, P::CPT, P::kLanesPerRow>(acc[t], l);
    if (l == 0)
      y[(static_cast<std::size_t>(t) * gridDim.y + static_cast<std::size_t>(group)) * rows + row0 + r] =
          __float2bfloat16_rn(add_rn(fma_rn(1.0F, acc[t][0], 0.0F), 0.0F));
  }
}

// `configured`: the caller's per-instantiation state (0: the dynamic shared
// memory limit is not yet raised); the caller serializes launches.
template <int KC, int STAGES, int T>
cudaError_t launch_wo_a_rows_staged(int& configured, int rows, int tokens, int groups, cudaStream_t stream, bool pdl,
                                    const __nv_bfloat16* x, const void* w, long long w_stride,
                                    const std::uint8_t* scale, __nv_bfloat16* y, int k) {
  using L = WoARowsStaged<KC, STAGES, T>;
  using P = typename L::P;
  const auto kernel = wo_a_rows_staged<KC, STAGES, T>;
  if (L::kSmem > 99 * 1024 || rows % P::kRows != 0 || k % KC != 0 || k > 8192 || tokens != T || groups < 1 ||
      groups > 4)
    return cudaErrorInvalidValue;
  if (configured == 0) {
    const cudaError_t status =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(L::kSmem));
    if (status != cudaSuccess) return status;
    configured = 1;
  }
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(rows / P::kRows), static_cast<unsigned>(groups), 1);
  config.blockDim = dim3(P::kThreads, 1, 1);
  config.dynamicSmemBytes = L::kSmem;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = pdl ? 1U : 0U;
  return cudaLaunchKernelEx(&config, kernel, x, tokens, w, w_stride, scale, y, rows, k);
}

}  // namespace
}  // namespace mirage_v41_gemvx
