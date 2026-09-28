#include "io_engine.hpp"

#include <linux/io_uring.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

namespace mirage::detail {
namespace {

class IoUringDirectEngine final : public IoEngine {
 public:
  IoUringDirectEngine(const ActivationSettings& settings,
                      const std::vector<BoundPackage>& packages,
                      void* arena, const std::size_t arena_bytes)
      : queue_depth_(settings.queue_depth) {
    try {
      std::memset(&parameters_, 0, sizeof(parameters_));
      parameters_.flags = IORING_SETUP_SUBMIT_ALL;
      ring_descriptor_ = static_cast<int>(::syscall(
          __NR_io_uring_setup, static_cast<unsigned>(queue_depth_),
          &parameters_));
      if (ring_descriptor_ < 0) fail_errno("io_uring_setup");
      map_rings();

      std::vector<int> descriptors;
      descriptors.reserve(packages.size());
      for (const auto& package : packages) {
        descriptors.push_back(package.descriptor.get());
      }
      register_resource(IORING_REGISTER_FILES, descriptors.data(),
                        static_cast<unsigned>(descriptors.size()),
                        "IORING_REGISTER_FILES");
      fixed_files_ = true;

      if (settings.register_buffers != BufferRegistration::disabled) {
        const iovec buffer{arena, arena_bytes};
        const auto result = ::syscall(__NR_io_uring_register, ring_descriptor_,
                                      IORING_REGISTER_BUFFERS, &buffer, 1);
        if (result == 0) {
          fixed_buffers_ = true;
        } else if (settings.register_buffers == BufferRegistration::required) {
          fail_errno("IORING_REGISTER_BUFFERS");
        }
      }
    } catch (...) {
      cleanup();
      throw;
    }
  }

  ~IoUringDirectEngine() override { cleanup(); }

  IoBatchResult read_batch(
      const std::span<const ReadRequest> requests,
      const std::span<ReadCompletion> completions) override {
    return read_batch_progressive(requests, completions, {});
  }

  IoBatchResult read_batch_progressive(
      const std::span<const ReadRequest> requests,
      const std::span<ReadCompletion> completions, ReadProgress progress) override {
    if (poisoned_) {
      throw RuntimeError(RuntimeErrorCode::io_failure,
                         "io_uring has unrecoverable completion state");
    }
    if (requests.size() != completions.size() ||
        requests.size() > queue_depth_) {
      throw RuntimeError(RuntimeErrorCode::io_failure,
                         "io_uring batch size is invalid");
    }
    if (requests.empty()) return IoBatchResult{0, 0, 0};
    const auto completion_head_before =
        __atomic_load_n(completion_head_, __ATOMIC_ACQUIRE);
    const auto completion_tail_before =
        __atomic_load_n(completion_tail_, __ATOMIC_ACQUIRE);
    if (completion_head_before != completion_tail_before) {
      poisoned_ = true;
      throw RuntimeError(RuntimeErrorCode::stale_completion,
                         "io_uring contained a completion before submission");
    }
    const auto submission_head =
        __atomic_load_n(submission_head_, __ATOMIC_ACQUIRE);
    const auto submission_tail = *submission_tail_;
    if (submission_tail - submission_head + requests.size() >
        *submission_entries_) {
      throw RuntimeError(RuntimeErrorCode::io_failure,
                         "io_uring submission queue has insufficient space");
    }
    const auto overflow_before =
        __atomic_load_n(completion_overflow_, __ATOMIC_ACQUIRE);
    const auto batch_start = std::chrono::steady_clock::now();
    for (std::size_t index = 0; index < requests.size(); ++index) {
      const auto& request = requests[index];
      if (request.file_index > static_cast<std::size_t>(INT_MAX) ||
          request.bytes > static_cast<std::size_t>(INT_MAX)) {
        throw RuntimeError(RuntimeErrorCode::io_failure,
                           "io_uring request field exceeds kernel ABI");
      }
      auto& completion = completions[index];
      completion = ReadCompletion{request.identity,
                                  std::numeric_limits<std::int64_t>::min(), 0,
                                  0};
      const auto tail = submission_tail + index;
      const auto sqe_index = static_cast<std::uint32_t>(
          tail & static_cast<std::size_t>(*submission_mask_));
      auto& sqe = submission_entries_storage_[sqe_index];
      std::memset(&sqe, 0, sizeof(sqe));
      sqe.opcode = fixed_buffers_ ? IORING_OP_READ_FIXED : IORING_OP_READ;
      sqe.flags = IOSQE_FIXED_FILE;
      sqe.fd = static_cast<int>(request.file_index);
      sqe.off = request.offset;
      sqe.addr = reinterpret_cast<std::uint64_t>(request.destination);
      sqe.len = static_cast<std::uint32_t>(request.bytes);
      sqe.buf_index = 0;
      sqe.user_data = index + 1;
      submission_array_[sqe_index] = sqe_index;
    }
    __atomic_store_n(submission_tail_, submission_tail + requests.size(),
                     __ATOMIC_RELEASE);

    std::size_t submitted = 0;
    std::size_t completed = 0;
    auto completion_cursor = completion_head_before;
    try {
      while (submitted < requests.size()) {
        const auto before = submitted;
        const auto result = ::syscall(
            __NR_io_uring_enter, ring_descriptor_,
            static_cast<unsigned>(requests.size() - submitted), 0, 0, nullptr,
            0);
        // With no SQPOLL, SQ head is the consumed prefix even when enter was
        // interrupted or failed after consuming entries. Its return value is
        // not sufficient to establish which Arena destinations remain live.
        submitted = static_cast<std::uint32_t>(
            __atomic_load_n(submission_head_, __ATOMIC_ACQUIRE) - submission_tail);
        if (submitted > requests.size()) std::terminate();
        if (result < 0) {
          if (errno == EINTR) continue;
          fail_errno("io_uring_enter submit", RuntimeErrorCode::io_failure);
        }
        if (submitted == before) {
          throw RuntimeError(RuntimeErrorCode::io_failure,
                             "io_uring submitted zero requests");
        }
      }

      while (completed < requests.size()) {
        auto head = completion_cursor;
        const auto tail = __atomic_load_n(completion_tail_, __ATOMIC_ACQUIRE);
        if (head == tail) {
          const auto result = ::syscall(
              __NR_io_uring_enter, ring_descriptor_, 0,
              progress.completed ? 1U : static_cast<unsigned>(requests.size() - completed),
              IORING_ENTER_GETEVENTS, nullptr, 0);
          if (result < 0 && errno != EINTR) {
            fail_errno("io_uring_enter wait", RuntimeErrorCode::io_failure);
          }
          continue;
        }
        while (head != tail && completed < requests.size()) {
          const auto& cqe =
              completion_entries_storage_[head & *completion_mask_];
          if (cqe.user_data == 0 || cqe.user_data > requests.size()) {
            poisoned_ = true;
            throw RuntimeError(RuntimeErrorCode::stale_completion,
                               "io_uring completion identity is invalid");
          }
          auto& completion = completions[cqe.user_data - 1];
          if (completion.result_bytes !=
              std::numeric_limits<std::int64_t>::min()) {
            poisoned_ = true;
            throw RuntimeError(RuntimeErrorCode::stale_completion,
                               "io_uring completion was duplicated");
          }
          completion.latency_ns = static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - batch_start)
                  .count());
          if (cqe.res < 0) {
            completion.result_bytes = -1;
            completion.error_number = -cqe.res;
          } else {
            completion.result_bytes = cqe.res;
          }
          ++head;
          completion_cursor = head;
          ++completed;
          // Commit CQ ownership before invoking code that may throw; recovery
          // must not reap this CQE again or release any outstanding destination.
          const auto index = static_cast<std::size_t>(cqe.user_data - 1);
          __atomic_store_n(completion_head_, completion_cursor, __ATOMIC_RELEASE);
          if (progress.completed) progress.completed(progress.context, index);
        }
        __atomic_store_n(completion_head_, completion_cursor,
                         __ATOMIC_RELEASE);
      }
    } catch (...) {
      __atomic_store_n(completion_head_, completion_cursor, __ATOMIC_RELEASE);
      recover_after_failure(submission_tail, completed, completions,
                            overflow_before);
      throw;
    }
    if (__atomic_load_n(completion_overflow_, __ATOMIC_ACQUIRE) !=
        overflow_before) {
      poisoned_ = true;
      throw RuntimeError(RuntimeErrorCode::io_failure,
                         "io_uring completion queue overflowed");
    }
    if (completion_cursor !=
        __atomic_load_n(completion_tail_, __ATOMIC_ACQUIRE)) {
      poisoned_ = true;
      throw RuntimeError(RuntimeErrorCode::stale_completion,
                         "io_uring produced excess completions");
    }
    const auto batch_stop = std::chrono::steady_clock::now();
    return IoBatchResult{
        static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(batch_stop -
                                                                 batch_start)
                .count()),
        submitted, completed};
  }

  [[nodiscard]] bool fixed_files() const noexcept override {
    return fixed_files_;
  }
  [[nodiscard]] bool fixed_buffers() const noexcept override {
    return fixed_buffers_;
  }

 private:
  template <typename Value>
  static Value* offset_pointer(void* base, const std::uint32_t offset) {
    return reinterpret_cast<Value*>(static_cast<std::byte*>(base) + offset);
  }

  [[noreturn]] static void fail_errno(
      const char* operation,
      const RuntimeErrorCode code = RuntimeErrorCode::unsupported_io) {
    throw RuntimeError(code,
                       std::string(operation) + ": " +
                           std::string(std::strerror(errno)));
  }

  void register_resource(const unsigned operation, const void* value,
                         const unsigned count, const char* name) const {
    if (::syscall(__NR_io_uring_register, ring_descriptor_, operation, value,
                  count) < 0) {
      fail_errno(name);
    }
  }

  void* map(const std::size_t bytes, const std::uint64_t offset) const {
    auto* result = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_POPULATE, ring_descriptor_,
                          static_cast<off_t>(offset));
    if (result == MAP_FAILED) fail_errno("io_uring mmap");
    return result;
  }

  void map_rings() {
    submission_ring_bytes_ = parameters_.sq_off.array +
                             parameters_.sq_entries * sizeof(std::uint32_t);
    completion_ring_bytes_ = parameters_.cq_off.cqes +
                             parameters_.cq_entries * sizeof(io_uring_cqe);
    if ((parameters_.features & IORING_FEAT_SINGLE_MMAP) != 0U) {
      const auto bytes =
          std::max(submission_ring_bytes_, completion_ring_bytes_);
      submission_ring_ = map(bytes, IORING_OFF_SQ_RING);
      completion_ring_ = submission_ring_;
      submission_ring_bytes_ = bytes;
      completion_ring_bytes_ = bytes;
      shared_ring_mapping_ = true;
    } else {
      submission_ring_ = map(submission_ring_bytes_, IORING_OFF_SQ_RING);
      completion_ring_ = map(completion_ring_bytes_, IORING_OFF_CQ_RING);
    }
    submission_entries_bytes_ =
        parameters_.sq_entries * sizeof(io_uring_sqe);
    submission_entries_storage_ = static_cast<io_uring_sqe*>(
        map(submission_entries_bytes_, IORING_OFF_SQES));
    submission_head_ = offset_pointer<std::uint32_t>(
        submission_ring_, parameters_.sq_off.head);
    submission_tail_ = offset_pointer<std::uint32_t>(
        submission_ring_, parameters_.sq_off.tail);
    submission_mask_ = offset_pointer<std::uint32_t>(
        submission_ring_, parameters_.sq_off.ring_mask);
    submission_entries_ = offset_pointer<std::uint32_t>(
        submission_ring_, parameters_.sq_off.ring_entries);
    submission_array_ = offset_pointer<std::uint32_t>(
        submission_ring_, parameters_.sq_off.array);
    completion_head_ = offset_pointer<std::uint32_t>(
        completion_ring_, parameters_.cq_off.head);
    completion_tail_ = offset_pointer<std::uint32_t>(
        completion_ring_, parameters_.cq_off.tail);
    completion_mask_ = offset_pointer<std::uint32_t>(
        completion_ring_, parameters_.cq_off.ring_mask);
    completion_overflow_ = offset_pointer<std::uint32_t>(
        completion_ring_, parameters_.cq_off.overflow);
    completion_entries_storage_ = offset_pointer<io_uring_cqe>(
        completion_ring_, parameters_.cq_off.cqes);
  }

  void cleanup() noexcept {
    if (submission_entries_storage_ != MAP_FAILED &&
        submission_entries_storage_ != nullptr) {
      ::munmap(submission_entries_storage_, submission_entries_bytes_);
      submission_entries_storage_ = nullptr;
    }
    if (completion_ring_ != MAP_FAILED && completion_ring_ != nullptr &&
        !shared_ring_mapping_) {
      ::munmap(completion_ring_, completion_ring_bytes_);
      completion_ring_ = nullptr;
    }
    if (submission_ring_ != MAP_FAILED && submission_ring_ != nullptr) {
      ::munmap(submission_ring_, submission_ring_bytes_);
      submission_ring_ = nullptr;
    }
    if (ring_descriptor_ >= 0) {
      ::close(ring_descriptor_);
      ring_descriptor_ = -1;
    }
  }

  void recover_after_failure(
      const std::uint32_t batch_submission_begin, std::size_t completed,
      const std::span<ReadCompletion> completions,
      const std::uint32_t overflow_before) noexcept {
    const auto consumed_submission_head =
        __atomic_load_n(submission_head_, __ATOMIC_ACQUIRE);
    const auto consumed = static_cast<std::uint32_t>(
        consumed_submission_head - batch_submission_begin);
    if (consumed > completions.size() || completed > consumed) std::terminate();
    // No SQPOLL/other submitter: discard only SQEs the kernel never consumed.
    __atomic_store_n(submission_tail_, consumed_submission_head,
                     __ATOMIC_RELEASE);
    while (completed != consumed) {
      // An unknown completion or failed drain cannot return to PackageRuntime's
      // rollback: poisoning the ring does not stop outstanding writes to Arena.
      if (poisoned_ ||
          __atomic_load_n(completion_overflow_, __ATOMIC_ACQUIRE) !=
              overflow_before) {
        std::terminate();
      }
      auto head = *completion_head_;
      const auto tail = __atomic_load_n(completion_tail_, __ATOMIC_ACQUIRE);
      while (head != tail && completed != consumed) {
        const auto& cqe = completion_entries_storage_[head & *completion_mask_];
        if (cqe.user_data == 0 || cqe.user_data > consumed) std::terminate();
        auto& completion = completions[cqe.user_data - 1];
        if (completion.result_bytes !=
            std::numeric_limits<std::int64_t>::min()) {
          std::terminate();
        }
        completion.result_bytes = cqe.res < 0 ? -1 : cqe.res;
        completion.error_number = cqe.res < 0 ? -cqe.res : 0;
        ++head;
        ++completed;
      }
      __atomic_store_n(completion_head_, head, __ATOMIC_RELEASE);
      if (completed == consumed) break;
      const auto result = ::syscall(__NR_io_uring_enter, ring_descriptor_, 0, 1,
                                    IORING_ENTER_GETEVENTS, nullptr, 0);
      if (result < 0 && errno != EINTR) std::terminate();
      // Successful waits submit nothing and normally return zero. Reap CQEs,
      // rather than interpreting the syscall result as a completion count.
    }
    if (*completion_head_ !=
            __atomic_load_n(completion_tail_, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(completion_overflow_, __ATOMIC_ACQUIRE) !=
            overflow_before) {
      poisoned_ = true;
    }
  }

  std::size_t queue_depth_;
  int ring_descriptor_{-1};
  io_uring_params parameters_{};
  void* submission_ring_{MAP_FAILED};
  void* completion_ring_{MAP_FAILED};
  io_uring_sqe* submission_entries_storage_{
      reinterpret_cast<io_uring_sqe*>(MAP_FAILED)};
  io_uring_cqe* completion_entries_storage_{nullptr};
  std::size_t submission_ring_bytes_{0};
  std::size_t completion_ring_bytes_{0};
  std::size_t submission_entries_bytes_{0};
  bool shared_ring_mapping_{false};
  bool fixed_files_{false};
  bool fixed_buffers_{false};
  bool poisoned_{false};
  std::uint32_t* submission_head_{nullptr};
  std::uint32_t* submission_tail_{nullptr};
  std::uint32_t* submission_mask_{nullptr};
  std::uint32_t* submission_entries_{nullptr};
  std::uint32_t* submission_array_{nullptr};
  std::uint32_t* completion_head_{nullptr};
  std::uint32_t* completion_tail_{nullptr};
  std::uint32_t* completion_mask_{nullptr};
  std::uint32_t* completion_overflow_{nullptr};
};

}  // namespace

std::unique_ptr<IoEngine> make_io_uring_direct_engine(
    const ActivationSettings& settings,
    const std::vector<BoundPackage>& packages,
    void* arena,
    const std::size_t arena_bytes) {
  return std::make_unique<IoUringDirectEngine>(settings, packages, arena,
                                               arena_bytes);
}

}  // namespace mirage::detail
