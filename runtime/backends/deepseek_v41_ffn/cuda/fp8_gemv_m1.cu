// Single-row (M=1) twin of the admitted DeepSeek-V4.1 TileLang
// fp8_gemm_kernel__kernel cubins (shared_up, shared_down, q_a, q_b, kv, wo_b,
// index_q, engram_wkv): block 32x128x32, 2 cp.async stages, 4 warps, FP8
// E4M3 x E4M3 -> FP32 MMA, UE8M0 scales per 32 (1x32 on A, 32x32 on B), BF16
// output. The eight cubins run the same SASS up to shape constants and
// register allocation; per output column n their arithmetic is
//   acc = +0.0f
//   for every 32-wide K block kb, ascending:
//     C   = QMMA.16832.F32.E4M3.E4M3(A[0, kb], B[n, kb], RZ)  (zero accumulator)
//     t   = FMUL(sa[kb], C)                                    (rn, no ftz)
//     acc = FFMA(sb[n / 32][kb], t, acc)                       (rn, no ftz)
//   C[0, n] = F2F.BF16.F32(acc)                                 (rn)
// where FP32(ue8m0 e) is cuda_fp8.hpp's conversion through BF16 bits, as the
// cubins inline it: 0x00 -> 2^-127 (0x00400000), 0xff -> 0x7fff0000 (NaN),
// otherwise e << 23. This file computes exactly that, with the same MMA
// instruction and the same fragment slots: A row 0 in lanes 0-3 (a0 holds
// k 4q..4q+3, a2 holds k 16+4q..16+4q+3; the cubin's swizzled ldmatrix yields
// this standard layout), B column g in lanes 4g..4g+3 (b0 k 4q.., b1
// k 16+4q..), rows 1-15 zero (zero-filled padding rows in the cubin). An MMA
// output element depends only on its own A row, B column and accumulator, so
// the tiling may differ. What changes is the schedule: one warp streams one
// 8-column tile through a cp.async ring (optionally with the K range split
// over several warps whose promoted terms t are then chained in ascending K
// order by one thread per column), so every shape keeps enough bytes in
// flight instead of 4-200 latency-bound 128-column CTAs.
#include <cuda_runtime.h>
#include "pdl_launch_v41.hpp"
#include "pdl_v41.cuh"

#include <cstddef>
#include <cstdint>

namespace mirage_v41_fp8_gemv_m1 {

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;

__device__ __forceinline__ float ue8m0_to_float(unsigned bits) {
  const unsigned value =
      bits == 0U ? 0x00400000U : bits == 0xffU ? 0x7fff0000U : bits << 23;
  return __uint_as_float(value);
}

// FMUL / FFMA / F2F.BF16.F32 as explicit PTX: IEEE round-to-nearest with
// denormals whatever -ftz / -fmad / -use_fast_math the including build uses.
__device__ __forceinline__ float mul_rn(float a, float b) {
  float d;
  asm("mul.rn.f32 %0, %1, %2;\n" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
__device__ __forceinline__ float fma_rn(float a, float b, float c) {
  float d;
  asm("fma.rn.f32 %0, %1, %2, %3;\n" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}
// cutlass::bfloat16_t(float) as the cubins' epilogue uses it. ptxas emits
// F2F.BF16.F32 (as the cubins) or, for a lone value, F2FP.BF16.F32.PACK_AB
// with RZ; the gate compares NaN, Inf and subnormal outputs of both.
__device__ __forceinline__ unsigned bf16_rn(float value) {
  unsigned short bits;
  asm("cvt.rn.bf16.f32 %0, %1;\n" : "=h"(bits) : "f"(value));
  return bits;
}

template <int Prefetch>
__device__ __forceinline__ void copy16(void* shared, const void* global) {
  const auto address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  if constexpr (Prefetch == 256)
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(address), "l"(global) : "memory");
  else if constexpr (Prefetch == 128)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                 :: "r"(address), "l"(global) : "memory");
  else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(address), "l"(global) : "memory");
}
__device__ __forceinline__ void copy4(void* shared, const void* global) {
  const auto address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
               :: "r"(address), "l"(global) : "memory");
}
__device__ __forceinline__ void commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int Pending> __device__ __forceinline__ void wait_pending() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(Pending) : "memory");
}

// cute::SM89_16x8x32_F32E4M3E4M3F32_TN with a zero accumulator (the cubin's
// QMMA ..., RZ). Rows 8-15 of A are zero; d0/d1 of lanes 0-3 are row 0,
// columns 2q and 2q+1 of the tile.
__device__ __forceinline__ void mma_row0(float& d0, float& d1, unsigned a0,
                                         unsigned a2, unsigned b0, unsigned b1) {
  [[maybe_unused]] float d2, d3;
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(0U), "r"(a2), "r"(0U), "r"(b0), "r"(b1), "f"(0.0F));
}

// grid = n / (8 * kWarps / Split). Warp w of CTA x owns the 8-column tile
// x * (kWarps / Split) + w / Split and K slice w % Split; a CTA covers at most
// 32 columns inside one 32-column scale group. Stages ring slots of Chunk
// bytes per B row (Chunk / 32 K blocks); Prefetch is the cp.async L2
// prefetch size hint (0, 128 or 256 bytes).
template <int K, int Split, int Stages, int Chunk, int Prefetch>
__global__ void __launch_bounds__(kThreads) fp8_gemv_m1(
    const std::uint8_t* __restrict__ a, const std::uint8_t* __restrict__ b,
    std::uint16_t* __restrict__ c, const std::uint8_t* __restrict__ scales_a,
    const std::uint8_t* __restrict__ scales_b) {
  MIRAGE_V41_PDL_ENTRY();
  constexpr int blocks = K / 32;               // scale groups along K
  constexpr int slice_blocks = blocks / Split;  // K blocks per warp
  constexpr int stage_blocks = Chunk / 32;      // K blocks per ring slot
  constexpr int steps = slice_blocks / stage_blocks;
  constexpr int tiles = kWarps / Split;         // 8-column tiles per CTA
  // Chunk payload bytes + 16 pad per B row: fragment words 4g + 8i + q
  // (mod 32) hit 32 distinct banks.
  constexpr int row_bytes = Chunk + 16;
  constexpr int slot_bytes = 8 * row_bytes;
  constexpr int row_chunks = Chunk / 16;
  constexpr int slot_chunks = 8 * row_chunks;
  static_assert(K % 128 == 0 && kWarps % Split == 0 && blocks % Split == 0);
  static_assert(Chunk % 32 == 0 && slice_blocks % stage_blocks == 0);
  static_assert(slot_chunks % 32 == 0 && Stages >= 2 && steps >= Stages - 1);
  static_assert(blocks / 4 * 2 <= kThreads);
  __shared__ __align__(16) std::uint8_t a_shared[K];
  __shared__ __align__(16) std::uint8_t ring[kWarps][Stages][slot_bytes];
  __shared__ __align__(16) std::uint8_t sa_bytes[blocks];
  __shared__ __align__(16) std::uint8_t sb_bytes[blocks];
  __shared__ float sa_shared[blocks];
  __shared__ float sb_shared[blocks];
  __shared__ __align__(16) float t_shared[Split > 1 ? blocks : 1][tiles * 8];

  const int thread = static_cast<int>(threadIdx.x);
  const int warp = thread >> 5, lane = thread & 31;
  const int group = lane >> 2, quad = lane & 3;
  const int tile = warp / Split, slice = warp % Split;
  const int cta_column0 = static_cast<int>(blockIdx.x) * tiles * 8;
  const int column0 = cta_column0 + tile * 8;
  const int block0 = slice * slice_blocks;
  const std::uint8_t* rows =
      b + static_cast<std::size_t>(column0) * K + block0 * 32;
  std::uint8_t* slots = &ring[warp][0][0];
  auto issue = [&](int step) {
    std::uint8_t* slot = slots + (step % Stages) * slot_bytes;
    const std::uint8_t* source = rows + step * Chunk;
#pragma unroll
    for (int i = 0; i < slot_chunks / 32; ++i) {
      const int chunk = lane + 32 * i;
      const int row = chunk / row_chunks, part = chunk % row_chunks;
      copy16<Prefetch>(slot + row * row_bytes + part * 16,
                       source + static_cast<std::size_t>(row) * K + part * 16);
    }
  };
  // Group 0 = this warp's first slot + (all threads) the activation row and
  // the raw UE8M0 bytes of scales_a and of this CTA's scales_b row (decoded to
  // FP32 once, after the group lands).
  issue(0);
  for (int chunk = thread; chunk < K / 16; chunk += kThreads)
    copy16<0>(a_shared + chunk * 16, a + chunk * 16);
  if (thread < blocks / 4) {
    copy4(sa_bytes + thread * 4, scales_a + thread * 4);
  } else if (thread < blocks / 2) {
    const int word = thread - blocks / 4;
    copy4(sb_bytes + word * 4,
          scales_b + static_cast<std::size_t>(cta_column0 / 32) * blocks + word * 4);
  }
  commit();
#pragma unroll
  for (int step = 1; step < Stages - 1; ++step) {
    issue(step);
    commit();
  }
  wait_pending<Stages - 2>();
  __syncthreads();  // activation row and scale bytes copied by every thread
  for (int i = thread; i < blocks; i += kThreads) {
    sa_shared[i] = ue8m0_to_float(sa_bytes[i]);
    sb_shared[i] = ue8m0_to_float(sb_bytes[i]);
  }
  __syncthreads();

  float accum0 = 0.0F, accum1 = 0.0F;
  for (int step = 0; step < steps; ++step) {
    __syncwarp();  // every lane is done with the slot refilled below
    if (step + Stages - 1 < steps) issue(step + Stages - 1);
    commit();
    wait_pending<Stages - 1>();
    __syncwarp();
    const auto* row = reinterpret_cast<const unsigned*>(
        slots + (step % Stages) * slot_bytes + group * row_bytes);
#pragma unroll
    for (int i = 0; i < stage_blocks; ++i) {
      const int kb = block0 + step * stage_blocks + i;
      const auto* a_words = reinterpret_cast<const unsigned*>(a_shared + kb * 32);
      const unsigned a0 = group == 0 ? a_words[quad] : 0U;
      const unsigned a2 = group == 0 ? a_words[4 + quad] : 0U;
      float d0, d1;
      mma_row0(d0, d1, a0, a2, row[i * 8 + quad], row[i * 8 + 4 + quad]);
      const float sa = sa_shared[kb];
      if constexpr (Split == 1) {
        const float sb = sb_shared[kb];
        accum0 = fma_rn(sb, mul_rn(sa, d0), accum0);
        accum1 = fma_rn(sb, mul_rn(sa, d1), accum1);
      } else if (group == 0) {
        *reinterpret_cast<float2*>(&t_shared[kb][tile * 8 + 2 * quad]) =
            make_float2(mul_rn(sa, d0), mul_rn(sa, d1));
      }
    }
  }
  if constexpr (Split == 1) {
    if (group == 0)
      reinterpret_cast<unsigned*>(c + column0)[quad] =
          bf16_rn(accum0) | bf16_rn(accum1) << 16;
  } else {
    __syncthreads();  // every slice's promoted terms
    if (thread < tiles * 8) {
      float accum = 0.0F;
#pragma unroll 8
      for (int kb = 0; kb < blocks; ++kb)
        accum = fma_rn(sb_shared[kb], t_shared[kb][thread], accum);
      c[cta_column0 + thread] = static_cast<std::uint16_t>(bf16_rn(accum));
    }
  }
}

template <int K, int Split, int Stages, int Chunk, int Prefetch>
cudaError_t launch(const void* a, const void* b, void* c, const void* scales_a,
                   const void* scales_b, int n, cudaStream_t stream) {
  constexpr int columns_per_cta = 8 * kWarps / Split;
  if (n <= 0 || n % columns_per_cta != 0) return cudaErrorInvalidValue;
  const auto* a8 = static_cast<const std::uint8_t*>(a);
  const auto* b8 = static_cast<const std::uint8_t*>(b);
  auto* c16 = static_cast<std::uint16_t*>(c);
  const auto* sa8 = static_cast<const std::uint8_t*>(scales_a);
  const auto* sb8 = static_cast<const std::uint8_t*>(scales_b);
  void* arguments[] = {&a8, &b8, &c16, &sa8, &sb8};
  // Programmatic dependent launch (the kernel waits at entry, cuda/pdl_v41.cuh);
  // the call reports this launch's status (no stale cudaGetLastError).
  return mirage_v41_pdl_launch_c(
      reinterpret_cast<const void*>(&fp8_gemv_m1<K, Split, Stages, Chunk, Prefetch>),
      dim3(static_cast<unsigned>(n / columns_per_cta)), dim3(kThreads), 0, stream, arguments);
}

}  // namespace mirage_v41_fp8_gemv_m1

// C[1, n] = A[1, k] * B[n, k]^T with UE8M0 scales (A: [1, k/32], B:
// [n/32, k/32]), exactly as the admitted V4.1 fp8_gemm_kernel__kernel computes
// row 0 with tokens == 1. Argument order follows the AOT kernel (A, B, C,
// scales_a, scales_b). Only the (n, k) pairs the V4.1 Plugin launches, and
// that tests/v41_fp8_gemv_test.cu gates against their cubins, are accepted; A
// and B must be 16-byte aligned, C and both scale arrays 4-byte aligned.
// Anything else returns cudaErrorInvalidValue before launching, so callers
// keep the AOT kernel. Schedules: fastest bit-exact variant of an L2-cold
// sweep on GB10 (Split / Stages / Chunk / L2 prefetch).
extern "C" cudaError_t mirage_deepseek_v41_fp8_gemv_m1(
    const void* a, const void* b, void* c, const void* scales_a,
    const void* scales_b, int n, int k, cudaStream_t stream) {
  namespace x = mirage_v41_fp8_gemv_m1;
  const auto misaligned = [](const void* pointer, std::uintptr_t alignment) {
    return reinterpret_cast<std::uintptr_t>(pointer) % alignment != 0;
  };
  if (misaligned(a, 16) || misaligned(b, 16) || misaligned(c, 4) ||
      misaligned(scales_a, 4) || misaligned(scales_b, 4))
    return cudaErrorInvalidValue;
  if (k == 5120 && (n == 2304 || n == 1280 || n == 512))  // shared_up, q_a, kv
    return x::launch<5120, 1, 3, 256, 256>(a, b, c, scales_a, scales_b, n, stream);
  if (k == 5120 && n == 1152)  // shared_up, one TP2 rank's column half
    return x::launch<5120, 1, 3, 256, 256>(a, b, c, scales_a, scales_b, n, stream);
  if (k == 5120 && n == 576)  // shared_up, one TP4 rank's column quarter
    return x::launch<5120, 1, 3, 256, 256>(a, b, c, scales_a, scales_b, n, stream);
  if (k == 2304 && n == 2560)  // shared_down, one TP2 rank's column half
    return x::launch<2304, 1, 3, 256, 256>(a, b, c, scales_a, scales_b, n, stream);
  if (k == 2304 && n == 1280)  // shared_down, one TP4 rank's column quarter
    return x::launch<2304, 1, 3, 256, 256>(a, b, c, scales_a, scales_b, n, stream);
  if (k == 2304 && n == 5120)  // shared_down
    return x::launch<2304, 1, 3, 256, 256>(a, b, c, scales_a, scales_b, n, stream);
  if (k == 4096 && n == 5120)  // wo_b
    return x::launch<4096, 4, 3, 256, 256>(a, b, c, scales_a, scales_b, n, stream);
  if (k == 1280 && n == 16384)  // q_b
    return x::launch<1280, 1, 4, 256, 256>(a, b, c, scales_a, scales_b, n, stream);
  if (k == 1280 && n == 2048)  // index_q
    return x::launch<1280, 1, 4, 128, 256>(a, b, c, scales_a, scales_b, n, stream);
  // TP4 attention (one rank of world 4): q_b's 16 heads, index_q's 8 index heads
  // (N only: the same per-column chain over the same K) and wo_b's K quarter
  // (the cubin chain over 64 K blocks instead of 128).
  if (k == 1280 && n == 8192)  // q_b, TP4
    return x::launch<1280, 1, 4, 256, 256>(a, b, c, scales_a, scales_b, n, stream);
  if (k == 1280 && n == 1024)  // index_q, TP4
    return x::launch<1280, 1, 4, 128, 256>(a, b, c, scales_a, scales_b, n, stream);
  if (k == 2048 && n == 5120)  // wo_b, TP4
    return x::launch<2048, 4, 3, 256, 256>(a, b, c, scales_a, scales_b, n, stream);
  if (k == 6144 && n == 25600)  // engram_wkv
    return x::launch<6144, 4, 3, 256, 256>(a, b, c, scales_a, scales_b, n, stream);
  return cudaErrorInvalidValue;
}
