// Single-GPU emulation of the two-rank collectives (development while the
// second host is unavailable). Both ranks run as threads of ONE process on one
// CUDA context; every collective drains the caller's stream, meets the peer
// rank, and reduces on the host with NCCL's two-rank arithmetic: FP32 a + b
// and BF16 rn(a + b) (commutative, so identical on both ranks). Slow (host
// round trips per call) but exact; the NCCL SpmdCollective is the production
// path.
#pragma once

#include <cuda.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace mirage::tp2_serving {

[[nodiscard]] inline float bf16_to_float(std::uint16_t value) noexcept {
  const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

// Round to nearest even, as __float2bfloat16_rn (canonical 0x7fff for NaN).
[[nodiscard]] inline std::uint16_t float_to_bf16_rn(float value) noexcept {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fffU;
  bits += 0x7fffU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}

// NCCL's two-rank BF16 sum: one rounding of the exact sum. The FP32
// intermediate is exact enough (24 >= 2 * 8 + 2 bits), so this equals both
// a native BF16 add and the FP32-then-BF16 path.
[[nodiscard]] inline std::uint16_t bf16_sum(std::uint16_t left, std::uint16_t right) noexcept {
  return float_to_bf16_rn(bf16_to_float(left) + bf16_to_float(right));
}

class LoopbackCollective final {
 public:
  // Largest element count of one collective, for every kind (the staging
  // holds that many 4-byte words per rank; the FP32 LM-head all-gather half
  // is 64,640 floats). Sized for 1M context (S5): the decode's layer-20
  // Indexer score all-reduce is up to 2^20 BF16 elements and a prefill top-k
  // list gather part up to 2,048 rows x 512 words = 2^20 words. Larger
  // all-reduces are split by the caller.
  static constexpr std::size_t capacity_words = 1U << 21;

  // Needs the shared CUDA context current (pinned staging).
  // `world` from MIRAGE_V41_TP_WORLD; staging is still pair-sized until R1.
  explicit LoopbackCollective(std::uint32_t world = 2) : world_(world) {
    if (world_ != 2)
      throw std::runtime_error(
          "LoopbackCollective admits world=2 until multi-Spark R1 (got " +
          std::to_string(world_) + ")");
    for (auto* buffer : {&staging_[0], &staging_[1], &results_[0], &results_[1]}) {
      void* host{};
      if (cuMemHostAlloc(&host, 2 * capacity_words * 4, 0) != CUDA_SUCCESS)
        throw std::runtime_error("TP2 loopback staging allocation failed");
      *buffer = static_cast<std::uint32_t*>(host);
    }
  }
  ~LoopbackCollective() {
    // Rank threads have drained their streams before the owner destroys this.
    for (auto* buffer : {staging_[0], staging_[1], results_[0], results_[1]})
      if (buffer) static_cast<void>(cuMemFreeHost(buffer));
  }
  LoopbackCollective(const LoopbackCollective&) = delete;
  LoopbackCollective& operator=(const LoopbackCollective&) = delete;

  // Per-rank C hook handle: pass `&handle(rank)` as the Plugin's opaque.
  struct Handle final {
    LoopbackCollective* shared{};
    std::uint32_t rank{};
  };
  [[nodiscard]] Handle& handle(std::uint32_t rank) noexcept { return handles_[rank & 1U]; }
  [[nodiscard]] std::uint32_t world() const noexcept { return world_; }

  static bool all_reduce_fp32(void* opaque, const void* input, void* output,
                              std::size_t count, void* stream) noexcept {
    return run(opaque, Kind::sum_fp32, input, output, count, stream);
  }
  static bool all_reduce_bf16(void* opaque, const void* input, void* output,
                              std::size_t count, void* stream) noexcept {
    return run(opaque, Kind::sum_bf16, input, output, count, stream);
  }
  static bool all_gather_fp32(void* opaque, const void* input, void* output,
                              std::size_t count, void* stream) noexcept {
    return run(opaque, Kind::gather_fp32, input, output, count, stream);
  }

  // Fails every current and later call (a rank thread failed).
  void abort() noexcept {
    {
      const std::lock_guard lock(mutex_);
      aborted_ = true;
    }
    changed_.notify_all();
  }
  [[nodiscard]] std::uint64_t calls() const noexcept { return calls_.load(); }

 private:
  enum class Kind : std::uint32_t { sum_fp32, sum_bf16, gather_fp32 };

  static bool run(void* opaque, Kind kind, const void* input, void* output,
                  std::size_t count, void* stream) noexcept {
    auto* handle = static_cast<Handle*>(opaque);
    if (!handle || !handle->shared || !input || !output || !count || !stream) return false;
    return handle->shared->exchange(handle->rank, kind, input, output, count,
                                    static_cast<CUstream>(stream));
  }

  bool exchange(std::uint32_t rank, Kind kind, const void* input, void* output,
                std::size_t count, CUstream stream) noexcept {
    const std::size_t element = kind == Kind::sum_bf16 ? 2 : 4;
    if (count > capacity_words || rank >= world_) return fail();
    // The stream drain also retires this rank's previous result upload.
    if (cuMemcpyDtoHAsync(staging_[rank], reinterpret_cast<CUdeviceptr>(input),
                          count * element, stream) != CUDA_SUCCESS ||
        cuStreamSynchronize(stream) != CUDA_SUCCESS)
      return fail();
    std::unique_lock lock(mutex_);
    shape_[rank] = {static_cast<std::uint64_t>(kind), count};
    if (!barrier(lock)) return false;
    if (shape_[0] != shape_[1]) {
      aborted_ = true;
      changed_.notify_all();
      return false;
    }
    lock.unlock();
    // Both ranks read both staging buffers (read only) and fill their own
    // result; the second barrier keeps the staging alive until both finished.
    auto* result = results_[rank];
    const auto* left = staging_[0];
    const auto* right = staging_[1];
    std::size_t result_bytes = count * element;
    if (kind == Kind::sum_fp32) {
      for (std::size_t index = 0; index < count; ++index) {
        float a, b;
        std::memcpy(&a, left + index, 4);
        std::memcpy(&b, right + index, 4);
        const float sum = a + b;
        std::memcpy(result + index, &sum, 4);
      }
    } else if (kind == Kind::sum_bf16) {
      const auto* a = reinterpret_cast<const std::uint16_t*>(left);
      const auto* b = reinterpret_cast<const std::uint16_t*>(right);
      auto* out = reinterpret_cast<std::uint16_t*>(result);
      for (std::size_t index = 0; index < count; ++index) out[index] = bf16_sum(a[index], b[index]);
    } else {
      std::memcpy(result, left, count * 4);
      std::memcpy(result + count, right, count * 4);
      result_bytes = 2 * count * 4;
    }
    lock.lock();
    if (!barrier(lock)) return false;
    lock.unlock();
    ++calls_;
    // Stream-ordered: the kernels this rank enqueues next read the result.
    return cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(output), result, result_bytes,
                             stream) == CUDA_SUCCESS;
  }

  // Both rank threads meet; false after abort or a 10-minute absent peer.
  bool barrier(std::unique_lock<std::mutex>& lock) noexcept {
    if (aborted_) return false;
    const auto round = rounds_;
    if (++arrived_ == world_) {
      arrived_ = 0;
      ++rounds_;
      changed_.notify_all();
      return true;
    }
    const bool met = changed_.wait_for(lock, std::chrono::minutes(10), [&] {
      return aborted_ || rounds_ != round;
    });
    if (!met || aborted_) {
      aborted_ = true;
      changed_.notify_all();
      return false;
    }
    return true;
  }

  bool fail() noexcept {
    abort();
    return false;
  }

  std::mutex mutex_;
  std::condition_variable changed_;
  std::uint32_t world_{2};
  std::array<Handle, 2> handles_{Handle{this, 0}, Handle{this, 1}};
  std::array<std::uint32_t*, 2> staging_{}, results_{};
  std::array<std::array<std::uint64_t, 2>, 2> shape_{};
  std::uint32_t arrived_{};
  std::uint64_t rounds_{};
  bool aborted_{};
  std::atomic<std::uint64_t> calls_{};
};

}  // namespace mirage::tp2_serving
