// Single-process emulation of the N-rank collectives (world 2 or 4): the
// ranks run as threads of ONE process (one CUDA context for the single-GPU
// development path, plain host memory for host tests). Every collective
// drains the caller's stream into this rank's staging, meets every rank, and
// computes on the host: all-reduces with R4 (r4_fold.hpp: ((x0 + x1) + x2) +
// x3 in rank order; at world 2 NCCL's a + b and rn(a + b)), all-gathers in
// rank order, broadcasts of the root's bytes. All ranks see identical bits.
// Slow (host round trips per call) but exact; the NCCL SpmdCollective is the
// production path.
#pragma once

#include "r4_fold.hpp"
#include "tp_world.hpp"

#if __has_include(<cuda.h>)
#include <cuda.h>
#define MIRAGE_TP2_LOOPBACK_CUDA 1
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace mirage::tp2_serving {

// Host-addressable buffers ("device" pointers are host pointers): host tests.
struct HostLoopbackMemory final {
  static void* allocate(std::size_t bytes) { return ::operator new(bytes); }
  static void release(void* memory) noexcept { ::operator delete(memory); }
  static bool download(void* host, const void* device, std::size_t bytes, void*) noexcept {
    std::memcpy(host, device, bytes);
    return true;
  }
  static bool upload(void* device, const void* host, std::size_t bytes, void*) noexcept {
    std::memcpy(device, host, bytes);
    return true;
  }
};

#if defined(MIRAGE_TP2_LOOPBACK_CUDA)
// Pinned staging on the shared CUDA context (it must be current at
// construction); device buffers and CUstreams of the rank threads.
struct CudaLoopbackMemory final {
  static void* allocate(std::size_t bytes) {
    void* host{};
    if (cuMemHostAlloc(&host, bytes, 0) != CUDA_SUCCESS)
      throw std::runtime_error("TP loopback staging allocation failed");
    return host;
  }
  static void release(void* memory) noexcept { static_cast<void>(cuMemFreeHost(memory)); }
  // The stream drain also retires this rank's previous result upload.
  static bool download(void* host, const void* device, std::size_t bytes, void* stream) noexcept {
    return cuMemcpyDtoHAsync(host, reinterpret_cast<CUdeviceptr>(device), bytes,
                             static_cast<CUstream>(stream)) == CUDA_SUCCESS &&
           cuStreamSynchronize(static_cast<CUstream>(stream)) == CUDA_SUCCESS;
  }
  // Stream-ordered: the kernels this rank enqueues next read the result.
  static bool upload(void* device, const void* host, std::size_t bytes, void* stream) noexcept {
    return cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(device), host, bytes,
                             static_cast<CUstream>(stream)) == CUDA_SUCCESS;
  }
};
#endif

template <class Memory>
class BasicLoopbackCollective final {
 public:
  // Largest element count of one collective, for every kind (the staging
  // holds that many 4-byte words per rank; the FP32 LM-head all-gather half
  // is 64,640 floats). Sized for 1M context (S5): the decode's layer-20
  // Indexer score all-reduce is up to 2^20 BF16 elements and a prefill top-k
  // list gather part up to 2,048 rows x 512 words = 2^20 words. Larger
  // all-reduces are split by the caller. A broadcast moves up to
  // 4 * capacity_words bytes.
  static constexpr std::size_t capacity_words = 1U << 21;

  // Staging: world x capacity_words words (rank r's input at r *
  // capacity_words) plus one world x capacity_words result per rank, all
  // allocated here (pinned on CUDA: 8 MiB x world x (world + 1)).
  explicit BasicLoopbackCollective(std::uint32_t world = 2) : world_(world) {
    if (!admitted_tp_world(world_))
      throw std::runtime_error("LoopbackCollective admits world 2 or 4 (got " +
                               std::to_string(world_) + ")");
    staging_ = Buffer(static_cast<std::uint32_t*>(Memory::allocate(world_ * capacity_words * 4)));
    for (std::uint32_t rank = 0; rank < world_; ++rank) {
      results_.emplace_back(static_cast<std::uint32_t*>(Memory::allocate(world_ * capacity_words * 4)));
      handles_.push_back(Handle{this, rank});
    }
    shape_.resize(world_);
  }
  BasicLoopbackCollective(const BasicLoopbackCollective&) = delete;
  BasicLoopbackCollective& operator=(const BasicLoopbackCollective&) = delete;

  // Per-rank C hook handle: pass `&handle(rank)` as the Plugin's opaque.
  struct Handle final {
    BasicLoopbackCollective* shared{};
    std::uint32_t rank{};
  };
  [[nodiscard]] Handle& handle(std::uint32_t rank) {
    if (rank >= world_) throw std::out_of_range("TP loopback rank differs");
    return handles_[rank];
  }
  [[nodiscard]] std::uint32_t world() const noexcept { return world_; }

  // R4 sums (in place when input == output).
  static bool all_reduce_fp32(void* opaque, const void* input, void* output,
                              std::size_t count, void* stream) noexcept {
    return run(opaque, Kind::sum_fp32, input, output, count, 0, stream);
  }
  static bool all_reduce_bf16(void* opaque, const void* input, void* output,
                              std::size_t count, void* stream) noexcept {
    return run(opaque, Kind::sum_bf16, input, output, count, 0, stream);
  }
  // output receives world * count floats, rank r's count at r * count.
  static bool all_gather_fp32(void* opaque, const void* input, void* output,
                              std::size_t count, void* stream) noexcept {
    return run(opaque, Kind::gather_fp32, input, output, count, 0, stream);
  }
  // Every rank's output receives the root's `bytes` input bytes (the input of
  // the other ranks is not read; it may be null).
  static bool broadcast(void* opaque, const void* input, void* output, std::size_t bytes,
                        std::uint32_t root, void* stream) noexcept {
    return run(opaque, Kind::broadcast, input, output, bytes, root, stream);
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
  enum class Kind : std::uint32_t { sum_fp32, sum_bf16, gather_fp32, broadcast };
  struct Release final {
    void operator()(std::uint32_t* memory) const noexcept { if (memory) Memory::release(memory); }
  };
  using Buffer = std::unique_ptr<std::uint32_t, Release>;
  struct Shape final {
    std::uint64_t kind{}, count{}, root{};
    bool operator==(const Shape&) const = default;
  };

  static bool run(void* opaque, Kind kind, const void* input, void* output, std::size_t count,
                  std::uint32_t root, void* stream) noexcept {
    auto* handle = static_cast<Handle*>(opaque);
    if (!handle || !handle->shared || !output || !count || !stream ||
        (!input && !(kind == Kind::broadcast && handle->rank != root)))
      return false;
    return handle->shared->exchange(handle->rank, kind, input, output, count, root, stream);
  }

  bool exchange(std::uint32_t rank, Kind kind, const void* input, void* output, std::size_t count,
                std::uint32_t root, void* stream) noexcept {
    const std::size_t element = kind == Kind::sum_bf16 ? 2 : kind == Kind::broadcast ? 1 : 4;
    const std::size_t limit = kind == Kind::broadcast ? capacity_words * 4 : capacity_words;
    if (count > limit || rank >= world_ || root >= world_) return fail();
    auto* own = staging_.get() + rank * capacity_words;
    const bool contributes = kind != Kind::broadcast || rank == root;
    if (contributes && !Memory::download(own, input, count * element, stream)) return fail();
    std::unique_lock lock(mutex_);
    shape_[rank] = {static_cast<std::uint64_t>(kind), count, root};
    if (!barrier(lock)) return false;
    for (const auto& shape : shape_)
      if (!(shape == shape_[0])) {
        aborted_ = true;
        changed_.notify_all();
        return false;
      }
    lock.unlock();
    // Every rank reads the whole staging (read only) and fills its own
    // result; the second barrier keeps the staging alive until all finished.
    auto* result = results_[rank].get();
    const auto* staging = staging_.get();
    std::size_t result_bytes = count * element;
    if (kind == Kind::sum_fp32) {
      const auto* parts = reinterpret_cast<const float*>(staging);
      auto* out = reinterpret_cast<float*>(result);
      for (std::size_t index = 0; index < count; ++index)
        out[index] = r4_element_fp32(parts + index, capacity_words, world_);
    } else if (kind == Kind::sum_bf16) {
      const auto* parts = reinterpret_cast<const std::uint16_t*>(staging);
      auto* out = reinterpret_cast<std::uint16_t*>(result);
      for (std::size_t index = 0; index < count; ++index)
        out[index] = r4_element_bf16(parts + index, 2 * capacity_words, world_);
    } else if (kind == Kind::gather_fp32) {
      for (std::uint32_t part = 0; part < world_; ++part)
        std::memcpy(result + part * count, staging + part * capacity_words, count * 4);
      result_bytes = world_ * count * 4;
    } else {
      std::memcpy(result, staging + root * capacity_words, count);
    }
    lock.lock();
    if (!barrier(lock)) return false;
    lock.unlock();
    ++calls_;
    return Memory::upload(output, result, result_bytes, stream);
  }

  // Every rank thread meets; false after abort or a 10-minute absent rank.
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
  std::deque<Handle> handles_;
  Buffer staging_;
  std::vector<Buffer> results_;
  std::vector<Shape> shape_;
  std::uint32_t arrived_{};
  std::uint64_t rounds_{};
  bool aborted_{};
  std::atomic<std::uint64_t> calls_{};
};

#if defined(MIRAGE_TP2_LOOPBACK_CUDA)
using LoopbackCollective = BasicLoopbackCollective<CudaLoopbackMemory>;
#endif
using HostLoopbackCollective = BasicLoopbackCollective<HostLoopbackMemory>;

}  // namespace mirage::tp2_serving
