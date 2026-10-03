// Single-row (M=1) twin of the admitted TileLang fp8_gemm_kernel
// (block 32x128x128, FP8 E4M3 x E4M3 -> FP32 MMA, per-128 UE8M0 scales on both
// operands, BF16 output). For every output column the arithmetic is the AOT
// kernel's, operation for operation:
//   for each 128-wide K block: C = 0; four chained
//     mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32 steps (k 0-31, ..., 96-127)
//     with row 0 of A and the column's B values in the same fragment slots;
//   accum = fma(C, float(scale_a) * float(scale_b), accum)  (TileLang fma2);
//   out = bf16_rn(accum).
// An MMA output element depends only on its own A row, B column and C input,
// so rows 1-15 (zero here, zero-filled padding in the AOT kernel) and the warp
// tiling do not matter. What changes is the schedule: one warp per 8 columns
// streams its whole K range through a 4-stage cp.async ring, so N=1536 uses 48
// CTAs instead of 12 and every GEMM keeps enough bytes in flight.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int warps_per_cta = 4;
constexpr int columns_per_warp = 8;  // one m16n8 tile
constexpr int stages = 4;
// 128 payload bytes + 16 pad per B row: fragment reads (word 36*g + 8*ki + t)
// hit 32 distinct banks.
constexpr int row_bytes = 144;
constexpr int stage_bytes = columns_per_warp * row_bytes;

__device__ __forceinline__ float e8m0(std::uint8_t bits) {
  __nv_fp8_e8m0 value;
  value.__x = bits;
  return static_cast<float>(value);
}

__device__ __forceinline__ void copy16(void* shared, const void* global) {
  const auto address =
      static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(address), "l"(global));
}
__device__ __forceinline__ void commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}
template <int Pending> __device__ __forceinline__ void wait_pending() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(Pending));
}

// cute::SM89_16x8x32_F32E4M3E4M3F32_TN, the atom TileLang's mma_sync emits.
__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4],
                                    unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

// grid = n / 32; warp w of CTA x owns columns 8 * (4x + w) .. +7.
template <int K>
__global__ void __launch_bounds__(warps_per_cta * 32) fp8_gemv_m1(
    const std::uint8_t* __restrict__ a, const std::uint8_t* __restrict__ b,
    __nv_bfloat16* __restrict__ c, const std::uint8_t* __restrict__ scales_a,
    const std::uint8_t* __restrict__ scales_b) {
  constexpr int blocks = K / 128;
  static_assert(K % 128 == 0 && blocks >= stages);
  __shared__ __align__(16) std::uint8_t a_shared[K];
  __shared__ __align__(16) std::uint8_t b_shared[warps_per_cta][stages][stage_bytes];
  const int warp = static_cast<int>(threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int group = lane >> 2, quad = lane & 3;
  const int column0 =
      (static_cast<int>(blockIdx.x) * warps_per_cta + warp) * columns_per_warp;
  const std::uint8_t* rows = b + static_cast<std::size_t>(column0) * K;
  const std::uint8_t* column_scales = scales_b + (column0 / 128) * blocks;
  auto issue = [&](int block, int stage) {
    // 8 rows x 128 B = 64 chunks; lanes 8r..8r+7 read row r (r + 4 next pass).
    for (int chunk = lane; chunk < 64; chunk += 32) {
      const int row = chunk >> 3, part = chunk & 7;
      copy16(&b_shared[warp][stage][row * row_bytes + part * 16],
             rows + static_cast<std::size_t>(row) * K + block * 128 + part * 16);
    }
  };
  // Group 0 holds the activation row and K block 0.
  for (int chunk = static_cast<int>(threadIdx.x); chunk < K / 16;
       chunk += warps_per_cta * 32)
    copy16(a_shared + chunk * 16, a + chunk * 16);
  issue(0, 0);
  commit();
#pragma unroll
  for (int stage = 1; stage < stages - 1; ++stage) {
    issue(stage, stage);
    commit();
  }
  float accum0 = 0.0F, accum1 = 0.0F;
  for (int block = 0; block < blocks; ++block) {
    // Every lane finished reading the ring slot refilled below.
    __syncwarp();
    const int next = block + stages - 1;
    if (next < blocks) issue(next, next % stages);
    commit();
    wait_pending<stages - 1>();
    if (block == 0) __syncthreads();  // a_shared was filled by all warps
    else __syncwarp();
    const auto* row = reinterpret_cast<const unsigned*>(
        &b_shared[warp][block % stages][group * row_bytes]);
    const auto* a_row = reinterpret_cast<const unsigned*>(a_shared + block * 128);
    float d[4]{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      // Row 0 of A lives in lanes 0-3 (a0: k 4t..4t+3, a2: k 16+4t..); rows
      // 1-15 are zero. B column `group`: b0 k 4t..4t+3, b1 k 16+4t..
      unsigned fragment[4]{0U, 0U, 0U, 0U};
      if (group == 0) {
        fragment[0] = a_row[step * 8 + quad];
        fragment[2] = a_row[step * 8 + 4 + quad];
      }
      mma(d, fragment, row[step * 8 + quad], row[step * 8 + 4 + quad]);
    }
    const float scale = e8m0(scales_a[block]) * e8m0(column_scales[block]);
    accum0 = __fmaf_rn(d[0], scale, accum0);
    accum1 = __fmaf_rn(d[1], scale, accum1);
  }
  if (group == 0)
    reinterpret_cast<__nv_bfloat162*>(c + column0)[quad] =
        __halves2bfloat162(__float2bfloat16_rn(accum0),
                           __float2bfloat16_rn(accum1));
}

// Persistent variant: at most `persistent_ctas` CTAs; warp w handles column
// groups w, w + warps, ... and its cp.async ring runs straight across group
// boundaries, so short-K shapes (K=1024, many groups) keep streaming instead of
// paying a pipeline prologue and a partial last wave per 8 columns. Every
// group's arithmetic is exactly that of fp8_gemv_m1 above.
constexpr int persistent_ctas = 192;  // 48 SMs x 4 resident CTAs
template <int K>
__global__ void __launch_bounds__(warps_per_cta * 32) fp8_gemv_m1_persistent(
    const std::uint8_t* __restrict__ a, const std::uint8_t* __restrict__ b,
    __nv_bfloat16* __restrict__ c, const std::uint8_t* __restrict__ scales_a,
    const std::uint8_t* __restrict__ scales_b, int groups) {
  constexpr int blocks = K / 128;
  static_assert(K % 128 == 0 && blocks >= 1);
  __shared__ __align__(16) std::uint8_t a_shared[K];
  __shared__ __align__(16) std::uint8_t b_shared[warps_per_cta][stages][stage_bytes];
  const int warp = static_cast<int>(threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int group = lane >> 2, quad = lane & 3;
  const int first_group = static_cast<int>(blockIdx.x) * warps_per_cta + warp;
  const int group_stride = static_cast<int>(gridDim.x) * warps_per_cta;
  const int owned = first_group < groups ? (groups - 1 - first_group) / group_stride + 1 : 0;
  const int steps = owned * blocks;
  auto issue = [&](int step, int slot) {
    const int column0 = (first_group + step / blocks * group_stride) * columns_per_warp;
    const std::uint8_t* rows = b + static_cast<std::size_t>(column0) * K;
    const int block = step % blocks;
    for (int chunk = lane; chunk < 64; chunk += 32) {
      const int row = chunk >> 3, part = chunk & 7;
      copy16(&b_shared[warp][slot][row * row_bytes + part * 16],
             rows + static_cast<std::size_t>(row) * K + block * 128 + part * 16);
    }
  };
  for (int chunk = static_cast<int>(threadIdx.x); chunk < K / 16;
       chunk += warps_per_cta * 32)
    copy16(a_shared + chunk * 16, a + chunk * 16);
  if (steps > 0) issue(0, 0);
  commit();
#pragma unroll
  for (int stage = 1; stage < stages - 1; ++stage) {
    if (stage < steps) issue(stage, stage);
    commit();
  }
  // Group 0 (activation row + step 0) complete in every thread, then visible
  // to all warps; warps without work still take part in this one barrier.
  wait_pending<stages - 2>();
  __syncthreads();
  float accum0 = 0.0F, accum1 = 0.0F;
  for (int step = 0; step < steps; ++step) {
    __syncwarp();
    const int next = step + stages - 1;
    if (next < steps) issue(next, next % stages);
    commit();
    wait_pending<stages - 1>();
    __syncwarp();
    const int block = step % blocks;
    const int column0 = (first_group + step / blocks * group_stride) * columns_per_warp;
    if (block == 0) accum0 = accum1 = 0.0F;
    const auto* row = reinterpret_cast<const unsigned*>(
        &b_shared[warp][step % stages][group * row_bytes]);
    const auto* a_row = reinterpret_cast<const unsigned*>(a_shared + block * 128);
    float d[4]{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int kstep = 0; kstep < 4; ++kstep) {
      unsigned fragment[4]{0U, 0U, 0U, 0U};
      if (group == 0) {
        fragment[0] = a_row[kstep * 8 + quad];
        fragment[2] = a_row[kstep * 8 + 4 + quad];
      }
      mma(d, fragment, row[kstep * 8 + quad], row[kstep * 8 + 4 + quad]);
    }
    const float scale = e8m0(scales_a[block]) *
                        e8m0(scales_b[(column0 / 128) * blocks + block]);
    accum0 = __fmaf_rn(d[0], scale, accum0);
    accum1 = __fmaf_rn(d[1], scale, accum1);
    if (block == blocks - 1 && group == 0)
      reinterpret_cast<__nv_bfloat162*>(c + column0)[quad] =
          __halves2bfloat162(__float2bfloat16_rn(accum0),
                             __float2bfloat16_rn(accum1));
  }
}

}  // namespace

// Persistent launch of the same M=1 twin (see fp8_gemv_m1_persistent).
extern "C" cudaError_t mirage_deepseek_v4_fp8_gemv_m1_persistent(
    const void* a, const void* b, void* c, const void* scales_a,
    const void* scales_b, int n, int k, cudaStream_t stream) {
  if (n <= 0 || n % (warps_per_cta * columns_per_warp) != 0)
    return cudaErrorInvalidValue;
  const int groups = n / columns_per_warp;
  const int ctas = std::min(groups / warps_per_cta, persistent_ctas);
  const auto* a8 = static_cast<const std::uint8_t*>(a);
  const auto* b8 = static_cast<const std::uint8_t*>(b);
  auto* out = static_cast<__nv_bfloat16*>(c);
  const auto* sa = static_cast<const std::uint8_t*>(scales_a);
  const auto* sb = static_cast<const std::uint8_t*>(scales_b);
  switch (k) {
    case 1024:
      fp8_gemv_m1_persistent<1024><<<ctas, warps_per_cta * 32, 0, stream>>>(
          a8, b8, out, sa, sb, groups);
      break;
    case 4096:
      fp8_gemv_m1_persistent<4096><<<ctas, warps_per_cta * 32, 0, stream>>>(
          a8, b8, out, sa, sb, groups);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

// C[1, n] = A[1, k] * B[n, k]^T with per-128 UE8M0 block scales, exactly as
// the admitted fp8_gemm_kernel computes row 0. Argument order follows the AOT
// kernel (A, B, C, scales_a, scales_b). n must be a multiple of 32.
extern "C" cudaError_t mirage_deepseek_v4_fp8_gemv_m1(
    const void* a, const void* b, void* c, const void* scales_a,
    const void* scales_b, int n, int k, cudaStream_t stream) {
  if (n <= 0 || n % (warps_per_cta * columns_per_warp) != 0)
    return cudaErrorInvalidValue;
  const dim3 grid(static_cast<unsigned>(n / (warps_per_cta * columns_per_warp)));
  const auto* a8 = static_cast<const std::uint8_t*>(a);
  const auto* b8 = static_cast<const std::uint8_t*>(b);
  auto* out = static_cast<__nv_bfloat16*>(c);
  const auto* sa = static_cast<const std::uint8_t*>(scales_a);
  const auto* sb = static_cast<const std::uint8_t*>(scales_b);
  switch (k) {
    case 1024:
      fp8_gemv_m1<1024><<<grid, warps_per_cta * 32, 0, stream>>>(a8, b8, out, sa, sb);
      break;
    case 4096:
      fp8_gemv_m1<4096><<<grid, warps_per_cta * 32, 0, stream>>>(a8, b8, out, sa, sb);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}
