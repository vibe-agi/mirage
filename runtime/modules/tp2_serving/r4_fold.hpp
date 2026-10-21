// R4, the TP-N reduction (docs/plans/deepseek-v41-tp4-dspark.md §1): for the
// partials x_0 .. x_{N-1} of ranks 0 .. N-1, fl(..fl(fl(x_0 + x_1) + x_2)..
// + x_{N-1}) in the reduced dtype. BF16 sums add in FP32 and round to BF16
// after every add (round to nearest even, canonical NaN 0x7fff), as NCCL
// does; that equals a correctly rounded BF16 add (24 >= 2 * 8 + 2 bits). At
// world 2 R4 is x_0 + x_1, today's NCCL all-reduce arithmetic.
//
// One definition for the host (LoopbackCollective, tests) and the CUDA fold
// kernel (r4_fold.cu, compiled with this header): the element functions are
// __host__ __device__ under nvcc. FP32 adds are IEEE round-to-nearest without
// contraction (__fadd_rn on the device); NaN payloads of FP32 results are the
// platform's (CUDA: canonical 0x7fffffff), NaN-ness is defined.
//
// The world > 2 all-reduces of SpmdCollective gather every rank's partial
// into a staging buffer laid out [world][count] (rank r's partial at
// r * count, NCCL's all-gather order) and fold it with these functions.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>

#if defined(__CUDACC__)
#define MIRAGE_TP2_HD __host__ __device__
#else
#define MIRAGE_TP2_HD
#endif

namespace mirage::tp2_serving {

[[nodiscard]] MIRAGE_TP2_HD inline float bf16_to_float(std::uint16_t value) noexcept {
  const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
#if defined(__CUDA_ARCH__)
  return __uint_as_float(bits);
#else
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
#endif
}

// Round to nearest even, as __float2bfloat16_rn (canonical 0x7fff for NaN).
[[nodiscard]] MIRAGE_TP2_HD inline std::uint16_t float_to_bf16_rn(float value) noexcept {
#if defined(__CUDA_ARCH__)
  std::uint32_t bits = __float_as_uint(value);
#else
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
#endif
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fffU;
  bits += 0x7fffU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}

// One IEEE FP32 add, round to nearest even, never fused.
[[nodiscard]] MIRAGE_TP2_HD inline float add_rn(float left, float right) noexcept {
#if defined(__CUDA_ARCH__)
  return __fadd_rn(left, right);
#else
  return left + right;
#endif
}

// NCCL's two-rank BF16 sum: one rounding of the exact sum. The FP32
// intermediate is exact enough (24 >= 2 * 8 + 2 bits), so this equals both
// a native BF16 add and the FP32-then-BF16 path.
[[nodiscard]] MIRAGE_TP2_HD inline std::uint16_t bf16_sum(std::uint16_t left,
                                                          std::uint16_t right) noexcept {
  return float_to_bf16_rn(add_rn(bf16_to_float(left), bf16_to_float(right)));
}

// R4 of element `parts[0]`, `parts[stride]`, .. `parts[(world - 1) * stride]`.
[[nodiscard]] MIRAGE_TP2_HD inline float r4_element_fp32(const float* parts, std::size_t stride,
                                                         std::uint32_t world) noexcept {
  float acc = parts[0];
  for (std::uint32_t rank = 1; rank < world; ++rank) acc = add_rn(acc, parts[rank * stride]);
  return acc;
}
[[nodiscard]] MIRAGE_TP2_HD inline std::uint16_t r4_element_bf16(const std::uint16_t* parts,
                                                                 std::size_t stride,
                                                                 std::uint32_t world) noexcept {
  std::uint16_t acc = parts[0];
  for (std::uint32_t rank = 1; rank < world; ++rank) acc = bf16_sum(acc, parts[rank * stride]);
  return acc;
}

// Host folds of a [world][count] staging buffer into `output` (may not alias
// the staging; may be any rank's partial elsewhere).
inline void r4_fold_fp32(const float* staging, float* output, std::size_t count,
                         std::uint32_t world) noexcept {
  for (std::size_t index = 0; index < count; ++index)
    output[index] = r4_element_fp32(staging + index, count, world);
}
inline void r4_fold_bf16(const std::uint16_t* staging, std::uint16_t* output, std::size_t count,
                         std::uint32_t world) noexcept {
  for (std::size_t index = 0; index < count; ++index)
    output[index] = r4_element_bf16(staging + index, count, world);
}

// The device side of SpmdCollective's world > 2 reductions. One staging
// buffer per communicator, created once at construction (activation; Rule H:
// nothing is allocated afterwards). Calls may come on different streams, so
// acquire() orders the caller's stream after the previous fold that read the
// staging; the fold then records that point again. Function pointers keep the
// header-only collective free of CUDA headers.
struct ReductionDevice final {
  // An opaque staging of `bytes` device bytes (nullptr on failure); the
  // owning context must be current.
  void* (*create)(std::size_t bytes) noexcept{};
  void (*destroy)(void* staging) noexcept{};
  // The staging memory, after `stream` waits for the last fold (nullptr on failure).
  void* (*acquire)(void* staging, void* stream) noexcept{};
  // output[i] = R4(memory[r * count + i], r = 0 .. world - 1), on `stream`;
  // afterwards the staging may be reused once `stream` passed this point.
  bool (*fold_fp32)(void* staging, void* output, std::size_t count, std::uint32_t world,
                    void* stream) noexcept{};
  bool (*fold_bf16)(void* staging, void* output, std::size_t count, std::uint32_t world,
                    void* stream) noexcept{};
  [[nodiscard]] bool complete() const noexcept {
    return create && destroy && acquire && fold_fp32 && fold_bf16;
  }
};

// The CUDA implementation (r4_fold.cu, library mirage_tp2_r4_cuda):
// cudaMalloc staging, an ordering event and the fold kernels.
[[nodiscard]] const ReductionDevice& cuda_reduction_device() noexcept;

// Host memory and the synchronous host fold (`stream` is ignored): host
// tests and emulation with host-addressable buffers.
[[nodiscard]] inline const ReductionDevice& host_reduction_device() noexcept {
  static const ReductionDevice device{
      [](std::size_t bytes) noexcept -> void* { return ::operator new(bytes, std::nothrow); },
      [](void* staging) noexcept { ::operator delete(staging); },
      [](void* staging, void*) noexcept { return staging; },
      [](void* staging, void* output, std::size_t count, std::uint32_t world, void*) noexcept {
        r4_fold_fp32(static_cast<const float*>(staging), static_cast<float*>(output), count, world);
        return true;
      },
      [](void* staging, void* output, std::size_t count, std::uint32_t world, void*) noexcept {
        r4_fold_bf16(static_cast<const std::uint16_t*>(staging), static_cast<std::uint16_t*>(output),
                     count, world);
        return true;
      }};
  return device;
}

}  // namespace mirage::tp2_serving
