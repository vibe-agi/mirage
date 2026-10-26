// Few-row (rows <= 8; A1b: 16 where it fits) twin of the admitted V4.1 fp8_gemm_kernel__kernel
// cubins for the verify spans: the decode's M = 1 twin (cuda/fp8_gemv_m1.cu, the
// kernel the one-token attention runs at world 4) with the span's rows in the
// MMA's row slots. Per output element (row r, column n) the arithmetic is the
// cubin's (and fp8_gemv_m1's):
//   acc = +0
//   for every 32-wide K block kb, ascending:
//     C   = QMMA.16832.F32.E4M3.E4M3(A[r, kb], B[n, kb], RZ)  (zero accumulator)
//     t   = FMUL(sa[r][kb], C)                                (rn)
//     acc = FFMA(sb[n / 32][kb], t, acc)                      (rn)
//   out[r][n] = bf16_rn(acc)
// An MMA output element depends only on its own A row, B column and the zero
// accumulator, so carrying A rows 0..rows-1 in lane groups 0..rows-1 (the M = 1
// kernel leaves rows 1-15 zero) gives every row the M = 1 bits, and B (the
// weight stream that bounds the time) is read once for all rows. The schedule
// (one warp per 8-column tile, a cp.async ring per warp, optional K split with
// the promoted terms chained in ascending K by one thread per element) and the
// per-shape (Split, Stages, Chunk, Prefetch) choice are fp8_gemv_m1's.
#include "prefill_common_v41.cuh"
#include "prefill_internal_v41.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace mirage_v41_prefill {
namespace {

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kMaxRows = 8;
constexpr int kMaxSmem = 101376;  // GB10 / SM121 opt-in dynamic shared memory per block

__device__ __forceinline__ float ue8m0_to_float(unsigned bits) {
  return __uint_as_float(bits == 0U ? 0x00400000U : bits == 0xffU ? 0x7fff0000U : bits << 23);
}
__device__ __forceinline__ unsigned bf16_bits_rn(float value) {
  unsigned short bits;
  asm("cvt.rn.bf16.f32 %0, %1;\n" : "=h"(bits) : "f"(value));
  return bits;
}
template <int Prefetch>
__device__ __forceinline__ void copy16(void* shared, const void* global) {
  const auto address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  if constexpr (Prefetch == 256)
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" ::"r"(address), "l"(global) : "memory");
  else if constexpr (Prefetch == 128)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(address), "l"(global) : "memory");
  else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(address), "l"(global) : "memory");
}
__device__ __forceinline__ void copy4(void* shared, const void* global) {
  const auto address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(address), "l"(global) : "memory");
}
__device__ __forceinline__ void commit_group() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int Pending>
__device__ __forceinline__ void wait_pending() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(Pending) : "memory");
}
// m16n8k32 E4M3 with a zero accumulator; A rows 8-15 zero. d0 / d1 of lane
// (group g, quad q) are row g, columns 2q and 2q + 1 of the 8-column tile.
__device__ __forceinline__ void mma_rows(float& d0, float& d1, unsigned a0, unsigned a2, unsigned b0, unsigned b1) {
  [[maybe_unused]] float d2, d3;
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(0U), "r"(a2), "r"(0U), "r"(b0), "r"(b1), "f"(0.0F));
}
// The same MMA with A rows 8-15 live (a1 / a3): d2 / d3 of lane (g, q) are row
// g + 8, columns 2q and 2q + 1.
__device__ __forceinline__ void mma_rows16(float& d0, float& d1, float& d2, float& d3, unsigned a0, unsigned a1,
                                           unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.0F));
}

// A1c: MIRAGE_V41_PREFILL_GEMV_EARLY (unset or 1 = on, 0 = off): the weight
// slots are issued before the PDL wait. Every caller's B is a constant weight.
bool gemv_early() {
  static const bool enabled = [] {
    const char* value = std::getenv("MIRAGE_V41_PREFILL_GEMV_EARLY");
    return value == nullptr || value[0] != '0';
  }();
  return enabled;
}

// Dynamic shared memory: A [Rows][K] bytes (Rows = the span rows rounded up to
// 2, 4 or 8), then the B ring, the raw and decoded scales and (Split > 1) the
// promoted terms.
template <int K, int Split, int Stages, int Chunk, int Rows>
struct Smem {
  static constexpr int blocks = K / 32;
  static constexpr int tiles = kWarps / Split;
  static constexpr int row_bytes = Chunk + 16;
  static constexpr int slot_bytes = 8 * row_bytes;
  static constexpr int a = 0;
  static constexpr int ring = a + Rows * K;
  static constexpr int sa_raw = ring + kWarps * Stages * slot_bytes;
  static constexpr int sb_raw = sa_raw + Rows * blocks;
  static constexpr int sa = (sb_raw + blocks + 15) / 16 * 16;
  static constexpr int sb = sa + Rows * blocks * 4;
  static constexpr int t = sb + blocks * 4;
  static constexpr int bytes = t + (Split > 1 ? Rows * blocks * tiles * 8 * 4 : 0);
};

template <int K, int Split, int Stages, int Chunk, int Prefetch, int Rows>
__global__ void __launch_bounds__(kThreads) fp8_gemv_rows(const std::uint8_t* __restrict__ a,
                                                          const std::uint8_t* __restrict__ b,
                                                          __nv_bfloat16* __restrict__ c, long long ldc, int split,
                                                          long long split_stride,
                                                          const std::uint8_t* __restrict__ scales_a,
                                                          const std::uint8_t* __restrict__ scales_b, int rows,
                                                          int early) {
  // A1c (early != 0): the weight stream's first Stages - 1 slots and the
  // weight scales are issued before griddepcontrol.wait (B / scales_b are the
  // constant Resident weights, never written by a predecessor), A and its
  // scales after it; early == 0: everything after the wait (the PDL entry).
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (!early) asm volatile("griddepcontrol.wait;" ::: "memory");
  using L = Smem<K, Split, Stages, Chunk, Rows>;
  constexpr int blocks = L::blocks;
  constexpr int slice_blocks = blocks / Split;
  constexpr int stage_blocks = Chunk / 32;
  constexpr int steps = slice_blocks / stage_blocks;
  constexpr int tiles = L::tiles;
  constexpr int row_chunks = Chunk / 16;
  constexpr int slot_chunks = 8 * row_chunks;
  static_assert(K % 128 == 0 && kWarps % Split == 0 && blocks % Split == 0);
  static_assert(Chunk % 32 == 0 && slice_blocks % stage_blocks == 0);
  static_assert(slot_chunks % 32 == 0 && Stages >= 2 && steps >= Stages - 1);
  static_assert(blocks % 4 == 0 && blocks / 4 <= kThreads);
  extern __shared__ __align__(16) std::uint8_t smem[];
  std::uint8_t* const a_shared = smem + L::a;
  std::uint8_t* const ring = smem + L::ring;
  std::uint8_t* const sa_bytes = smem + L::sa_raw;
  std::uint8_t* const sb_bytes = smem + L::sb_raw;
  float* const sa_shared = reinterpret_cast<float*>(smem + L::sa);
  float* const sb_shared = reinterpret_cast<float*>(smem + L::sb);
  float* const t_shared = reinterpret_cast<float*>(smem + L::t);  // [row][kb][tiles * 8]

  const int thread = static_cast<int>(threadIdx.x);
  const int warp = thread >> 5, lane = thread & 31;
  const int group = lane >> 2, quad = lane & 3;
  const int tile = warp / Split, slice = warp % Split;
  const int cta_column0 = static_cast<int>(blockIdx.x) * tiles * 8;
  const int column0 = cta_column0 + tile * 8;
  const int block0 = slice * slice_blocks;
  const std::uint8_t* b_rows = b + static_cast<std::size_t>(column0) * K + block0 * 32;
  std::uint8_t* slots = ring + warp * Stages * L::slot_bytes;
  auto issue = [&](int step) {
    std::uint8_t* slot = slots + (step % Stages) * L::slot_bytes;
    const std::uint8_t* source = b_rows + step * Chunk;
#pragma unroll
    for (int i = 0; i < slot_chunks / 32; ++i) {
      const int chunk = lane + 32 * i;
      const int row = chunk / row_chunks, part = chunk % row_chunks;
      copy16<Prefetch>(slot + row * L::row_bytes + part * 16, source + static_cast<std::size_t>(row) * K + part * 16);
    }
  };
  if (early) {
    // Groups 0 .. Stages - 2: the weight slots (scales_b with slot 0), then the
    // wait, then one group with A and its scales; all of them land before the
    // loop (whose waits then count as in the late order).
    issue(0);
    if (thread < blocks / 4)
      copy4(sb_bytes + thread * 4, scales_b + static_cast<std::size_t>(cta_column0 / 32) * blocks + thread * 4);
    commit_group();
#pragma unroll
    for (int step = 1; step < Stages - 1; ++step) {
      issue(step);
      commit_group();
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int chunk = thread; chunk < rows * (K / 16); chunk += kThreads)
      copy16<0>(a_shared + chunk * 16, a + static_cast<std::size_t>(chunk) * 16);
    for (int word = thread; word < rows * (blocks / 4); word += kThreads)
      copy4(sa_bytes + word * 4, scales_a + static_cast<std::size_t>(word) * 4);
    commit_group();
    wait_pending<0>();
  } else {
    // Group 0: this warp's first slot, the activation rows, their UE8M0 scale
    // bytes and this CTA's scales_b row (decoded once the group lands).
    issue(0);
    for (int chunk = thread; chunk < rows * (K / 16); chunk += kThreads)
      copy16<0>(a_shared + chunk * 16, a + static_cast<std::size_t>(chunk) * 16);
    for (int word = thread; word < rows * (blocks / 4); word += kThreads)
      copy4(sa_bytes + word * 4, scales_a + static_cast<std::size_t>(word) * 4);
    if (thread < blocks / 4)
      copy4(sb_bytes + thread * 4, scales_b + static_cast<std::size_t>(cta_column0 / 32) * blocks + thread * 4);
    commit_group();
#pragma unroll
    for (int step = 1; step < Stages - 1; ++step) {
      issue(step);
      commit_group();
    }
    wait_pending<Stages - 2>();
  }
  __syncthreads();
  for (int i = thread; i < rows * blocks; i += kThreads) sa_shared[i] = ue8m0_to_float(sa_bytes[i]);
  for (int i = thread; i < blocks; i += kThreads) sb_shared[i] = ue8m0_to_float(sb_bytes[i]);
  __syncthreads();

  const bool live = group < rows;
  const std::uint8_t* a_row = a_shared + (live ? group : 0) * K;
  const float* sa_row = sa_shared + (live ? group : 0) * blocks;
  // A1b (Rows == 16): span rows 8..15 ride the MMA's upper row slots (a1 / a3
  // in, d2 / d3 out), row group + 8 of lane group `group`.
  constexpr bool kHigh = Rows > 8;
  const bool live_high = kHigh && group + 8 < rows;
  const std::uint8_t* a_row_high = a_shared + (live_high ? group + 8 : 0) * K;
  const float* sa_row_high = sa_shared + (live_high ? group + 8 : 0) * blocks;
  float accum0 = 0.0F, accum1 = 0.0F, accum2 = 0.0F, accum3 = 0.0F;
  for (int step = 0; step < steps; ++step) {
    __syncwarp();
    if (step + Stages - 1 < steps) issue(step + Stages - 1);
    commit_group();
    wait_pending<Stages - 1>();
    __syncwarp();
    const auto* row = reinterpret_cast<const unsigned*>(slots + (step % Stages) * L::slot_bytes + group * L::row_bytes);
#pragma unroll
    for (int i = 0; i < stage_blocks; ++i) {
      const int kb = block0 + step * stage_blocks + i;
      const auto* a_words = reinterpret_cast<const unsigned*>(a_row + kb * 32);
      const unsigned a0 = live ? a_words[quad] : 0U;
      const unsigned a2 = live ? a_words[4 + quad] : 0U;
      float d0, d1, d2 = 0.0F, d3 = 0.0F;
      if constexpr (kHigh) {
        const auto* high_words = reinterpret_cast<const unsigned*>(a_row_high + kb * 32);
        const unsigned a1 = live_high ? high_words[quad] : 0U;
        const unsigned a3 = live_high ? high_words[4 + quad] : 0U;
        mma_rows16(d0, d1, d2, d3, a0, a1, a2, a3, row[i * 8 + quad], row[i * 8 + 4 + quad]);
      } else {
        mma_rows(d0, d1, a0, a2, row[i * 8 + quad], row[i * 8 + 4 + quad]);
      }
      const float sa = sa_row[kb];
      if constexpr (Split == 1) {
        const float sb = sb_shared[kb];
        accum0 = fma_rn(sb, mul_rn(sa, d0), accum0);
        accum1 = fma_rn(sb, mul_rn(sa, d1), accum1);
        if constexpr (kHigh) {
          const float sa_high = sa_row_high[kb];
          accum2 = fma_rn(sb, mul_rn(sa_high, d2), accum2);
          accum3 = fma_rn(sb, mul_rn(sa_high, d3), accum3);
        }
      } else {
        if (live)
          *reinterpret_cast<float2*>(&t_shared[(static_cast<std::size_t>(group) * blocks + kb) * (tiles * 8) +
                                               tile * 8 + 2 * quad]) = make_float2(mul_rn(sa, d0), mul_rn(sa, d1));
        if constexpr (kHigh) {
          const float sa_high = sa_row_high[kb];
          if (live_high)
            *reinterpret_cast<float2*>(&t_shared[(static_cast<std::size_t>(group + 8) * blocks + kb) * (tiles * 8) +
                                                 tile * 8 + 2 * quad]) =
                make_float2(mul_rn(sa_high, d2), mul_rn(sa_high, d3));
        }
      }
    }
  }
  auto out_index = [&](int r, int column) {
    return static_cast<std::size_t>(column / split) * split_stride + static_cast<std::size_t>(r) * ldc + column % split;
  };
  if constexpr (Split == 1) {
    const int column = column0 + 2 * quad;
    if (live)
      *reinterpret_cast<unsigned*>(c + out_index(group, column)) = bf16_bits_rn(accum0) | bf16_bits_rn(accum1) << 16;
    if (live_high)
      *reinterpret_cast<unsigned*>(c + out_index(group + 8, column)) =
          bf16_bits_rn(accum2) | bf16_bits_rn(accum3) << 16;
  } else {
    __syncthreads();  // every slice's promoted terms
    for (int e = thread; e < rows * tiles * 8; e += kThreads) {
      const int r = e / (tiles * 8), col = e % (tiles * 8);
      float accum = 0.0F;
#pragma unroll 8
      for (int kb = 0; kb < blocks; ++kb)
        accum = fma_rn(sb_shared[kb], t_shared[(static_cast<std::size_t>(r) * blocks + kb) * (tiles * 8) + col], accum);
      reinterpret_cast<unsigned short*>(c)[out_index(r, cta_column0 + col)] =
          static_cast<unsigned short>(bf16_bits_rn(accum));
    }
  }
}

// A1b: 9..16 rows of the K = 5120 shapes (q_a, kv; A1c: also the TP4 wo_b), where 16 rows of A (80 KB)
// do not fit next to the ring: each warp's ring slot carries the stage's A
// chunk of all 16 rows next to its 8 weight rows (A is re-read per warp from
// L2; the weights, which bound the time, are still read once). Split 1 only;
// per element the MMA, FMUL and FFMA chain of fp8_gemv_rows<..., 16> above.
// A1d: Warps per CTA is a parameter (1 for the TP4 column-split q_a / kv,
// whose per-rank slices are 320 / 128 columns), and a second matrix over the
// same A may follow in the same launch (CTAs from second.cta0 on).
struct StreamSecond {
  const std::uint8_t* b;
  const std::uint8_t* scales_b;
  __nv_bfloat16* c;
  long long ldc;
  int split;
  int cta0;  // 0x7fffffff: none
};
constexpr StreamSecond kNoStreamSecond{nullptr, nullptr, nullptr, 0, 1, 0x7fffffff};

template <int K, int Stages, int Chunk, int Warps = kWarps>
struct SmemStream {
  static constexpr int blocks = K / 32;
  static constexpr int row_bytes = Chunk + 16;
  static constexpr int b_bytes = 8 * row_bytes;
  static constexpr int slot_bytes = b_bytes + 16 * row_bytes;
  static constexpr int ring = 0;
  static constexpr int sa_raw = ring + Warps * Stages * slot_bytes;
  static constexpr int sb_raw = sa_raw + 16 * blocks;
  static constexpr int sa = (sb_raw + blocks + 15) / 16 * 16;
  static constexpr int sb = sa + 16 * blocks * 4;
  static constexpr int bytes = sb + blocks * 4;
};

template <int K, int Stages, int Chunk, int Prefetch, int Warps = kWarps>
__global__ void __launch_bounds__(Warps * 32) fp8_gemv_rows16_stream(const std::uint8_t* __restrict__ a,
                                                                     const std::uint8_t* __restrict__ b,
                                                                     __nv_bfloat16* __restrict__ c, long long ldc,
                                                                     int split, long long split_stride,
                                                                     const std::uint8_t* __restrict__ scales_a,
                                                                     const std::uint8_t* __restrict__ scales_b,
                                                                     int rows, StreamSecond second) {
  MIRAGE_V41_PDL_ENTRY();
  using L = SmemStream<K, Stages, Chunk, Warps>;
  constexpr int threads = Warps * 32;
  constexpr int blocks = L::blocks;
  constexpr int stage_blocks = Chunk / 32;
  constexpr int steps = blocks / stage_blocks;
  constexpr int row_chunks = Chunk / 16;
  static_assert(K % 128 == 0 && Chunk % 32 == 0 && blocks % stage_blocks == 0);
  static_assert((8 * row_chunks) % 32 == 0 && Stages >= 2 && steps >= Stages - 1);
  static_assert(blocks % 4 == 0);
  int cta = static_cast<int>(blockIdx.x);
  if (cta >= second.cta0) {  // the second matrix's CTAs run the same code on it
    b = second.b;
    scales_b = second.scales_b;
    c = second.c;
    ldc = second.ldc;
    split = second.split;
    split_stride = 0;
    cta -= second.cta0;
  }
  extern __shared__ __align__(16) std::uint8_t smem[];
  std::uint8_t* const ring = smem + L::ring;
  std::uint8_t* const sa_bytes = smem + L::sa_raw;
  std::uint8_t* const sb_bytes = smem + L::sb_raw;
  float* const sa_shared = reinterpret_cast<float*>(smem + L::sa);
  float* const sb_shared = reinterpret_cast<float*>(smem + L::sb);

  const int thread = static_cast<int>(threadIdx.x);
  const int warp = thread >> 5, lane = thread & 31;
  const int group = lane >> 2, quad = lane & 3;
  const int cta_column0 = cta * Warps * 8;
  const int column0 = cta_column0 + warp * 8;
  const std::uint8_t* b_rows = b + static_cast<std::size_t>(column0) * K;
  std::uint8_t* slots = ring + warp * Stages * L::slot_bytes;
  auto issue = [&](int step) {
    std::uint8_t* slot = slots + (step % Stages) * L::slot_bytes;
#pragma unroll
    for (int i = 0; i < 8 * row_chunks / 32; ++i) {
      const int chunk = lane + 32 * i;
      const int row = chunk / row_chunks, part = chunk % row_chunks;
      copy16<Prefetch>(slot + row * L::row_bytes + part * 16,
                       b_rows + static_cast<std::size_t>(row) * K + step * Chunk + part * 16);
    }
    // The A rows of the span (rows past `rows` stay unread: their lanes are masked).
#pragma unroll
    for (int i = 0; i < 16 * row_chunks / 32; ++i) {
      const int chunk = lane + 32 * i;
      const int row = chunk / row_chunks, part = chunk % row_chunks;
      if (row < rows)
        copy16<0>(slot + L::b_bytes + row * L::row_bytes + part * 16,
                  a + static_cast<std::size_t>(row) * K + step * Chunk + part * 16);
    }
  };
  issue(0);
  for (int word = thread; word < rows * (blocks / 4); word += threads)
    copy4(sa_bytes + word * 4, scales_a + static_cast<std::size_t>(word) * 4);
  for (int word = thread; word < blocks / 4; word += threads)
    copy4(sb_bytes + word * 4, scales_b + static_cast<std::size_t>(cta_column0 / 32) * blocks + word * 4);
  commit_group();
#pragma unroll
  for (int step = 1; step < Stages - 1; ++step) {
    issue(step);
    commit_group();
  }
  wait_pending<Stages - 2>();
  __syncthreads();
  for (int i = thread; i < rows * blocks; i += threads) sa_shared[i] = ue8m0_to_float(sa_bytes[i]);
  for (int i = thread; i < blocks; i += threads) sb_shared[i] = ue8m0_to_float(sb_bytes[i]);
  __syncthreads();

  const bool live = group < rows, live_high = group + 8 < rows;
  const float* sa_row = sa_shared + (live ? group : 0) * blocks;
  const float* sa_row_high = sa_shared + (live_high ? group + 8 : 0) * blocks;
  float accum0 = 0.0F, accum1 = 0.0F, accum2 = 0.0F, accum3 = 0.0F;
  for (int step = 0; step < steps; ++step) {
    __syncwarp();
    if (step + Stages - 1 < steps) issue(step + Stages - 1);
    commit_group();
    wait_pending<Stages - 1>();
    __syncwarp();
    const std::uint8_t* slot = slots + (step % Stages) * L::slot_bytes;
    const auto* row = reinterpret_cast<const unsigned*>(slot + group * L::row_bytes);
    const auto* a_low = reinterpret_cast<const unsigned*>(slot + L::b_bytes + group * L::row_bytes);
    const auto* a_high = reinterpret_cast<const unsigned*>(slot + L::b_bytes + (group + 8) * L::row_bytes);
#pragma unroll
    for (int i = 0; i < stage_blocks; ++i) {
      const int kb = step * stage_blocks + i;
      const unsigned a0 = live ? a_low[i * 8 + quad] : 0U;
      const unsigned a2 = live ? a_low[i * 8 + 4 + quad] : 0U;
      const unsigned a1 = live_high ? a_high[i * 8 + quad] : 0U;
      const unsigned a3 = live_high ? a_high[i * 8 + 4 + quad] : 0U;
      float d0, d1, d2, d3;
      mma_rows16(d0, d1, d2, d3, a0, a1, a2, a3, row[i * 8 + quad], row[i * 8 + 4 + quad]);
      const float sb = sb_shared[kb];
      accum0 = fma_rn(sb, mul_rn(sa_row[kb], d0), accum0);
      accum1 = fma_rn(sb, mul_rn(sa_row[kb], d1), accum1);
      accum2 = fma_rn(sb, mul_rn(sa_row_high[kb], d2), accum2);
      accum3 = fma_rn(sb, mul_rn(sa_row_high[kb], d3), accum3);
    }
  }
  auto out_index = [&](int r, int column) {
    return static_cast<std::size_t>(column / split) * split_stride + static_cast<std::size_t>(r) * ldc + column % split;
  };
  const int column = column0 + 2 * quad;
  if (live)
    *reinterpret_cast<unsigned*>(c + out_index(group, column)) = bf16_bits_rn(accum0) | bf16_bits_rn(accum1) << 16;
  if (live_high)
    *reinterpret_cast<unsigned*>(c + out_index(group + 8, column)) = bf16_bits_rn(accum2) | bf16_bits_rn(accum3) << 16;
}

template <int K, int Stages, int Chunk, int Prefetch>
cudaError_t launch_rows16_stream(const void* a, const void* a_scale, const void* b, const void* b_scale, void* c,
                                 long long ldc, int split, long long split_stride, int rows, int n,
                                 cudaStream_t stream) {
  constexpr int columns_per_cta = 8 * kWarps;
  constexpr int smem = SmemStream<K, Stages, Chunk>::bytes;
  static_assert(smem <= kMaxSmem, "shared memory");
  if (n % columns_per_cta != 0 || rows <= kMaxRows || rows > kSpanTwinMaxRows) return cudaErrorInvalidValue;
  static const cudaError_t configured = cudaFuncSetAttribute(
      fp8_gemv_rows16_stream<K, Stages, Chunk, Prefetch>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (configured != cudaSuccess) return configured;
  pdl_launch(fp8_gemv_rows16_stream<K, Stages, Chunk, Prefetch>, dim3(static_cast<unsigned>(n / columns_per_cta)),
             dim3(kThreads), smem, stream, static_cast<const std::uint8_t*>(a), static_cast<const std::uint8_t*>(b),
             static_cast<__nv_bfloat16*>(c), ldc, split, split_stride, static_cast<const std::uint8_t*>(a_scale),
             static_cast<const std::uint8_t*>(b_scale), rows, kNoStreamSecond);
  return cudaGetLastError();
}

// A1d: one TP4 rank's column slices of two K = 5120 matrices (q_a [n0 columns],
// kv [n1 columns]) over the same A rows in one launch of 1-warp CTAs (8 columns
// each: 40 + 16 CTAs at the TP4 slices), 5 stages of 256-byte chunks (two CTAs per SM).
cudaError_t launch_split_pair(const void* a, const void* a_scale, const void* b0, const void* b0_scale, void* c0,
                              long long ldc0, int n0, const void* b1, const void* b1_scale, void* c1, long long ldc1,
                              int n1, int rows, cudaStream_t stream) {
  constexpr int K = 5120, Stages = 5, Chunk = 256, Prefetch = 256, Warps = 1;
  constexpr int smem = SmemStream<K, Stages, Chunk, Warps>::bytes;
  static_assert(smem <= kMaxSmem / 2, "two CTAs per SM");
  if (n0 % 8 != 0 || n1 % 8 != 0 || rows < 1 || rows > kSpanTwinMaxRows) return cudaErrorInvalidValue;
  static const cudaError_t configured = cudaFuncSetAttribute(
      fp8_gemv_rows16_stream<K, Stages, Chunk, Prefetch, Warps>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (configured != cudaSuccess) return configured;
  const StreamSecond second{static_cast<const std::uint8_t*>(b1), static_cast<const std::uint8_t*>(b1_scale),
                            static_cast<__nv_bfloat16*>(c1), ldc1, n1, n0 / 8};
  pdl_launch(fp8_gemv_rows16_stream<K, Stages, Chunk, Prefetch, Warps>, dim3(static_cast<unsigned>((n0 + n1) / 8)),
             dim3(Warps * 32), smem, stream, static_cast<const std::uint8_t*>(a), static_cast<const std::uint8_t*>(b0),
             static_cast<__nv_bfloat16*>(c0), ldc0, n0, 0LL, static_cast<const std::uint8_t*>(a_scale),
             static_cast<const std::uint8_t*>(b0_scale), rows, second);
  return cudaGetLastError();
}

template <int K, int Split, int Stages, int Chunk, int Prefetch, int Rows>
cudaError_t launch_rows(const void* a, const void* a_scale, const void* b, const void* b_scale, void* c, long long ldc,
                        int split, long long split_stride, int rows, int n, cudaStream_t stream) {
  constexpr int columns_per_cta = 8 * kWarps / Split;
  constexpr int smem = Smem<K, Split, Stages, Chunk, Rows>::bytes;
  if (n % columns_per_cta != 0) return cudaErrorInvalidValue;
  // One attribute call per instantiation (the first launch of the shape).
  static const cudaError_t configured = cudaFuncSetAttribute(
      fp8_gemv_rows<K, Split, Stages, Chunk, Prefetch, Rows>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (configured != cudaSuccess) return configured;
  pdl_launch(fp8_gemv_rows<K, Split, Stages, Chunk, Prefetch, Rows>, dim3(static_cast<unsigned>(n / columns_per_cta)),
             dim3(kThreads), smem, stream, static_cast<const std::uint8_t*>(a), static_cast<const std::uint8_t*>(b),
             static_cast<__nv_bfloat16*>(c), ldc, split, split_stride, static_cast<const std::uint8_t*>(a_scale),
             static_cast<const std::uint8_t*>(b_scale), rows, gemv_early() ? 1 : 0);
  return cudaGetLastError();
}
template <int K, int Split, int Stages, int Chunk, int Prefetch>
cudaError_t launch(const void* a, const void* a_scale, const void* b, const void* b_scale, void* c, long long ldc,
                   int split, long long split_stride, int rows, int n, cudaStream_t stream) {
  if (rows <= 2)
    return launch_rows<K, Split, Stages, Chunk, Prefetch, 2>(a, a_scale, b, b_scale, c, ldc, split, split_stride, rows,
                                                             n, stream);
  if (rows <= 4)
    return launch_rows<K, Split, Stages, Chunk, Prefetch, 4>(a, a_scale, b, b_scale, c, ldc, split, split_stride, rows,
                                                             n, stream);
  if (rows <= kMaxRows)
    return launch_rows<K, Split, Stages, Chunk, Prefetch, 8>(a, a_scale, b, b_scale, c, ldc, split, split_stride, rows,
                                                             n, stream);
  // A1b: 9..16 rows where 16 rows of A (and the promoted terms) fit next to the
  // ring (q_b, index_q, TP4 wo_b); the other shapes take the caller's fallback.
  if constexpr (Smem<K, Split, Stages, Chunk, 16>::bytes <= kMaxSmem)
    if (rows <= kSpanTwinMaxRows)
      return launch_rows<K, Split, Stages, Chunk, Prefetch, 16>(a, a_scale, b, b_scale, c, ldc, split, split_stride,
                                                                rows, n, stream);
  return cudaErrorInvalidValue;
}

bool misaligned(const void* pointer, std::uintptr_t alignment) {
  return reinterpret_cast<std::uintptr_t>(pointer) % alignment != 0;
}

}  // namespace

cudaError_t fp8_gemv_rows(const void* a, const void* a_scale, const void* b, const void* b_scale, void* c,
                          long long ldc, int split, long long split_stride, int rows, int n, int k,
                          cudaStream_t stream) {
  static const bool enabled = [] {
    const char* value = std::getenv("MIRAGE_V41_PREFILL_GEMV_ROWS");
    return value == nullptr || value[0] != '0';
  }();
  // The output pairs (Split 1) need column pairs inside one chunk and 4-byte
  // stores; A rows, B rows and both scale rows are 16 / 4-byte copies.
  if (!enabled || rows < 1 || rows > span_twin_rows() || split <= 0 || split % 8 != 0 || ldc % 2 != 0 ||
      split_stride % 2 != 0 || misaligned(a, 16) || misaligned(b, 16) || misaligned(c, 4) ||
      misaligned(a_scale, 4) || misaligned(b_scale, 4))
    return cudaErrorInvalidValue;
  // fp8_gemv_m1's schedule per (n, k) (the shapes the attention side runs).
  if (k == 5120 && (n == 1280 || n == 512) && rows > kMaxRows)  // q_a, kv at 9..16 rows (A1b)
    return launch_rows16_stream<5120, 3, 256, 256>(a, a_scale, b, b_scale, c, ldc, split, split_stride, rows, n,
                                                   stream);
  if (k == 5120 && (n == 1280 || n == 512))  // q_a, kv
    return launch<5120, 1, 3, 256, 256>(a, a_scale, b, b_scale, c, ldc, split, split_stride, rows, n, stream);
  if (k == 1280 && (n == 16384 || n == 8192))  // q_b (world 2 / 4)
    return launch<1280, 1, 4, 256, 256>(a, a_scale, b, b_scale, c, ldc, split, split_stride, rows, n, stream);
  if (k == 1280 && (n == 2048 || n == 1024 || n == 4096))  // index_q (world 2 / 4 share; L1: all four TP4 shares)
    return launch<1280, 1, 4, 128, 256>(a, a_scale, b, b_scale, c, ldc, split, split_stride, rows, n, stream);
  if (k == 4096 && n == 5120)  // wo_b (world 2)
    return launch<4096, 4, 3, 256, 256>(a, a_scale, b, b_scale, c, ldc, split, split_stride, rows, n, stream);
  // A1c: TP4 wo_b at 9..16 rows with A streamed through the ring (4 stages of
  // 128-byte chunks: two CTAs per SM, 69 -> 52 us at 16 rows); the 16-row
  // in-shared-memory kernel with MIRAGE_V41_PREFILL_WO_B_STREAM=0.
  if (k == 2048 && n == 5120 && rows > kMaxRows) {
    static const bool stream_rows = [] {
      const char* value = std::getenv("MIRAGE_V41_PREFILL_WO_B_STREAM");
      return value == nullptr || value[0] != '0';
    }();
    if (stream_rows)
      return launch_rows16_stream<2048, 4, 128, 256>(a, a_scale, b, b_scale, c, ldc, split, split_stride, rows, n,
                                                     stream);
  }
  if (k == 2048 && n == 5120)  // wo_b (world 4)
    return launch<2048, 4, 3, 256, 256>(a, a_scale, b, b_scale, c, ldc, split, split_stride, rows, n, stream);
  // Engram wkv (V1: the verify span's layers 1 / 14; V3: also one rank's
  // column part [n0, n0 + n) of the 25,600 columns, b / b_scale / c offset by the
  // caller: every output element's chain is its column's, so a part is the
  // corresponding columns of the whole call, bit for bit).
  if (k == 6144 && n >= 32 && n <= 25600 && n % 32 == 0) {
    // fp8_gemv_m1's schedule up to 4 rows; 5..8 rows without the K split (its
    // promoted terms would need 133 KB of shared memory; Split only moves the
    // ascending FFMA chain to one thread per element, the arithmetic is equal).
    if (rows <= 2)
      return launch_rows<6144, 4, 3, 256, 256, 2>(a, a_scale, b, b_scale, c, ldc, split, split_stride, rows, n,
                                                  stream);
    if (rows <= 4)
      return launch_rows<6144, 4, 3, 256, 256, 4>(a, a_scale, b, b_scale, c, ldc, split, split_stride, rows, n,
                                                  stream);
    // A1d: 9..16 rows (16-row spans) with A streamed through the ring (16 rows
    // of A do not fit next to it); same chains. Before, the Engram span split
    // fell back to the replicated GEMM above 8 rows.
    if (rows > kMaxRows)
      return launch_rows16_stream<6144, 3, 256, 256>(a, a_scale, b, b_scale, c, ldc, split, split_stride, rows, n,
                                                     stream);
    return launch_rows<6144, 1, 3, 256, 256, 8>(a, a_scale, b, b_scale, c, ldc, split, split_stride, rows, n, stream);
  }
  return cudaErrorInvalidValue;
}

// ---- A1d: TP4 column split of the span's q_a / kv projections -----------------
std::size_t qkv_split_slot_bytes(int rows) {
  return static_cast<std::size_t>(rows) * (kQaSlice + kKvSlice) * 2;
}

cudaError_t qkv_split_rows(const void* a, const void* a_scale, const void* wq_a, const void* wq_a_scale,
                           const void* wkv, const void* wkv_scale, int rank, int rows, void* staging,
                           cudaStream_t stream) {
  if (a == nullptr || a_scale == nullptr || wq_a == nullptr || wq_a_scale == nullptr || wkv == nullptr ||
      wkv_scale == nullptr || staging == nullptr || rank < 0 || rank >= 4 || rows < 1 || rows > kSpanTwinMaxRows ||
      misaligned(a, 16) || misaligned(wq_a, 16) || misaligned(wkv, 16) || misaligned(staging, 16) ||
      misaligned(a_scale, 4) || misaligned(wq_a_scale, 4) || misaligned(wkv_scale, 4))
    return cudaErrorInvalidValue;
  constexpr int K = 5120;
  auto* slot = static_cast<__nv_bfloat16*>(staging) + static_cast<std::size_t>(rank) * qkv_split_slot_bytes(rows) / 2;
  // Rank r: wq_a rows (output columns) [320 r, +320), scale rows [10 r, +10);
  // wkv rows [128 r, +128), scale rows [4 r, +4) (32-row scale blocks).
  return launch_split_pair(
      a, a_scale, static_cast<const std::uint8_t*>(wq_a) + static_cast<std::size_t>(rank) * kQaSlice * K,
      static_cast<const std::uint8_t*>(wq_a_scale) + static_cast<std::size_t>(rank) * (kQaSlice / 32) * (K / 32),
      slot, kQaSlice, kQaSlice, static_cast<const std::uint8_t*>(wkv) + static_cast<std::size_t>(rank) * kKvSlice * K,
      static_cast<const std::uint8_t*>(wkv_scale) + static_cast<std::size_t>(rank) * (kKvSlice / 32) * (K / 32),
      slot + static_cast<std::size_t>(rows) * kQaSlice, kKvSlice, kKvSlice, rows, stream);
}

namespace {
// The gathered rank slots [4][q: rows x 320 | kv: rows x 128] (bf16) back to
// q_a [rows][1280] and the window-KV rows [rows][ld_kv] (512 columns).
__global__ void qkv_unpack(const uint4* __restrict__ staging, int rows, uint4* __restrict__ q_a,
                           uint4* __restrict__ kv, long long ld_kv_vectors) {
  MIRAGE_V41_PDL_ENTRY();
  constexpr int q_vectors = kQaSlice * 2 / 16, kv_vectors = kKvSlice * 2 / 16;  // 40, 16 per row
  const int s = static_cast<int>(blockIdx.x) / rows, r = static_cast<int>(blockIdx.x) % rows;
  const int v = static_cast<int>(threadIdx.x);
  const uint4* slot = staging + static_cast<std::size_t>(s) * rows * (q_vectors + kv_vectors);
  if (v < q_vectors)
    q_a[static_cast<std::size_t>(r) * (4 * q_vectors) + s * q_vectors + v] =
        slot[static_cast<std::size_t>(r) * q_vectors + v];
  else if (v < q_vectors + kv_vectors)
    kv[static_cast<std::size_t>(r) * ld_kv_vectors + s * kv_vectors + (v - q_vectors)] =
        slot[static_cast<std::size_t>(rows) * q_vectors + static_cast<std::size_t>(r) * kv_vectors + (v - q_vectors)];
}
}  // namespace

cudaError_t qkv_split_unpack(const void* staging, int rows, void* q_a, void* kv, long long ld_kv,
                             cudaStream_t stream) {
  if (staging == nullptr || q_a == nullptr || kv == nullptr || rows < 1 || misaligned(staging, 16) ||
      misaligned(q_a, 16) || misaligned(kv, 16) || ld_kv % 8 != 0)
    return cudaErrorInvalidValue;
  pdl_launch(qkv_unpack, dim3(static_cast<unsigned>(4 * rows)), dim3(64), 0, stream,
             static_cast<const uint4*>(staging), rows, static_cast<uint4*>(q_a), static_cast<uint4*>(kv), ld_kv / 8);
  return cudaGetLastError();
}

namespace {
// 16-byte copies: (part, row) per block; bf16 [world][rows][part] -> [rows][world * part].
__global__ void kv_parts_to_rows(const uint4* __restrict__ staging, int rows, int part_vectors,
                                 uint4* __restrict__ kv) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x);
  const int p = index / rows, r = index % rows;
  const int world = static_cast<int>(gridDim.x) / rows;
  const uint4* source = staging + static_cast<std::size_t>(index) * part_vectors;
  uint4* target = kv + (static_cast<std::size_t>(r) * world + p) * part_vectors;
  for (int v = static_cast<int>(threadIdx.x); v < part_vectors; v += static_cast<int>(blockDim.x)) target[v] = source[v];
}
}  // namespace

cudaError_t engram_kv_parts(const void* staging, int rows, int world, void* kv, cudaStream_t stream) {
  constexpr int columns = 25600;
  if (staging == nullptr || kv == nullptr || rows < 1 || rows > kSpanTwinMaxRows || world < 1 ||
      columns % (32 * world) != 0 || misaligned(staging, 16) || misaligned(kv, 16))
    return cudaErrorInvalidValue;
  const int part_vectors = columns / world * 2 / 16;
  pdl_launch(kv_parts_to_rows, dim3(static_cast<unsigned>(world * rows)), dim3(256), 0, stream,
             static_cast<const uint4*>(staging), rows, part_vectors, static_cast<uint4*>(kv));
  return cudaGetLastError();
}

}  // namespace mirage_v41_prefill
