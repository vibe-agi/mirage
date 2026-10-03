#include "io_engine.hpp"

#include <linux/io_uring.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

#ifndef IORING_SETUP_SUBMIT_ALL
#define IORING_SETUP_SUBMIT_ALL (1U << 7U)  // Linux 5.18
#endif

namespace mirage::detail {
namespace {

// One io_uring owned by the Expert store's I/O thread: O_DIRECT reads of whole
// Expert Blocks from registered (fixed) pack files straight into Arena slots.
// Completions also signal an eventfd, so the I/O thread can sleep until either
// a completion or new work (wake) arrives. The queue depth covers every Arena
// slot, so a submission always finds SQ space and the CQ (twice as deep)
// never overflows.
class IoUringDirectEngine final : public IoEngine {
 public:
  IoUringDirectEngine(const ActivationSettings& settings,
                      const std::vector<BoundPackage>& packages, void* arena,
                      const std::size_t arena_bytes,
                      const std::size_t max_identity)
      : max_identity_(max_identity),
        busy_(max_identity + 1, false),
        failures_(max_identity) {
    try {
      if (max_identity == 0 || settings.queue_depth < max_identity ||
          settings.queue_depth > (1U << 15U)) {
        throw RuntimeError(RuntimeErrorCode::unsupported_io,
                           "io_uring queue depth cannot cover every Arena slot");
      }
      std::memset(&parameters_, 0, sizeof(parameters_));
      parameters_.flags = IORING_SETUP_SUBMIT_ALL;
      ring_descriptor_ = static_cast<int>(::syscall(
          __NR_io_uring_setup, static_cast<unsigned>(settings.queue_depth),
          &parameters_));
      if (ring_descriptor_ < 0) fail_errno("io_uring_setup");
      map_rings();
      if (*submission_entries_ < max_identity ||
          *completion_entries_ < max_identity) {
        throw RuntimeError(RuntimeErrorCode::unsupported_io,
                           "io_uring rings are smaller than the Arena");
      }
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
          buffer_base_ = reinterpret_cast<std::uintptr_t>(arena);
          buffer_bytes_ = arena_bytes;
        } else if (settings.register_buffers == BufferRegistration::required) {
          fail_errno("IORING_REGISTER_BUFFERS");
        }
      }
      event_descriptor_ = ::eventfd(0, EFD_CLOEXEC);
      if (event_descriptor_ < 0) fail_errno("eventfd");
      register_resource(IORING_REGISTER_EVENTFD, &event_descriptor_, 1,
                        "IORING_REGISTER_EVENTFD");
      overflow_before_ = __atomic_load_n(completion_overflow_, __ATOMIC_ACQUIRE);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  ~IoUringDirectEngine() override {
    // The store drains before destruction; never unmap under an active read.
    std::array<ReadCompletion, 64> sink{};
    while (inflight_ != 0) static_cast<void>(reap(sink, true));
    cleanup();
  }

  void submit(const std::span<const ReadRequest> requests) override {
    if (requests.empty()) return;
    const auto head = __atomic_load_n(submission_head_, __ATOMIC_ACQUIRE);
    const auto start = *submission_tail_;
    if (requests.size() > *submission_entries_ - (start - head)) {
      std::terminate();  // Store invariant: one outstanding read per slot.
    }
    std::uint32_t filled = 0;
    for (const auto& request : requests) {
      if (request.identity == 0 || request.identity > max_identity_ ||
          busy_[request.identity]) {
        std::terminate();  // Store invariant: identities are live slots.
      }
      busy_[request.identity] = true;
      ++inflight_;
      const auto address = reinterpret_cast<std::uintptr_t>(request.destination);
      if (request.file_index > static_cast<std::size_t>(INT_MAX) ||
          request.bytes > static_cast<std::size_t>(UINT32_MAX) ||
          (fixed_buffers_ &&
           (address < buffer_base_ || request.bytes > buffer_bytes_ ||
            address - buffer_base_ > buffer_bytes_ - request.bytes))) {
        fail_later(request.identity, EINVAL);
        continue;
      }
      const auto index = static_cast<std::uint32_t>(
          (start + filled) & *submission_mask_);
      auto& sqe = submission_entries_storage_[index];
      std::memset(&sqe, 0, sizeof(sqe));
      sqe.opcode = fixed_buffers_ ? IORING_OP_READ_FIXED : IORING_OP_READ;
      sqe.flags = IOSQE_FIXED_FILE;
      sqe.fd = static_cast<int>(request.file_index);
      sqe.off = request.offset;
      sqe.addr = address;
      sqe.len = static_cast<std::uint32_t>(request.bytes);
      sqe.buf_index = 0;
      sqe.user_data = request.identity;
      submission_array_[index] = index;
      ++filled;
    }
    if (filled == 0) return;
    __atomic_store_n(submission_tail_, start + filled, __ATOMIC_RELEASE);
    std::uint32_t consumed = 0;
    int error_number = 0;
    while (consumed < filled) {
      const auto result = ::syscall(__NR_io_uring_enter, ring_descriptor_,
                                    static_cast<unsigned>(filled - consumed), 0,
                                    0, nullptr, 0);
      const auto saved = errno;
      // Without SQPOLL the SQ head is the consumed prefix even when enter was
      // interrupted or failed after consuming entries.
      const auto now = static_cast<std::uint32_t>(
          __atomic_load_n(submission_head_, __ATOMIC_ACQUIRE) - start);
      if (now > filled || now < consumed) std::terminate();
      const bool progressed = now != consumed;
      consumed = now;
      if (result < 0) {
        if (saved == EINTR) continue;
        error_number = saved;
        break;
      }
      if (!progressed && consumed < filled) {
        error_number = EIO;
        break;
      }
    }
    if (consumed == filled) return;
    // Nobody else submits: retract the SQEs the kernel never consumed and
    // report each of them as a failed read.
    for (auto offset = consumed; offset < filled; ++offset) {
      const auto& sqe =
          submission_entries_storage_[(start + offset) & *submission_mask_];
      fail_later(sqe.user_data, error_number == 0 ? EIO : error_number);
    }
    __atomic_store_n(submission_tail_, start + consumed, __ATOMIC_RELEASE);
  }

  std::size_t reap(const std::span<ReadCompletion> out, const bool block) override {
    auto count = take_failures(out);
    count += drain(out.subspan(count));
    if (count != 0 || !block || inflight_ == 0) return count;
    std::uint64_t value = 0;
    for (;;) {
      if (::read(event_descriptor_, &value, sizeof(value)) ==
          static_cast<ssize_t>(sizeof(value))) {
        break;
      }
      if (errno != EINTR) std::terminate();  // cannot wait for live reads
    }
    return drain(out);
  }

  void wake() noexcept override {
    const std::uint64_t one = 1;
    // Cannot fail short of a closed descriptor; a lost wake only delays.
    [[maybe_unused]] const auto written = ::write(event_descriptor_, &one, sizeof(one));
  }

  [[nodiscard]] std::size_t in_flight() const noexcept override { return inflight_; }
  [[nodiscard]] bool fixed_files() const noexcept override { return fixed_files_; }
  [[nodiscard]] bool fixed_buffers() const noexcept override { return fixed_buffers_; }

 private:
  template <typename Value>
  static Value* offset_pointer(void* base, const std::uint32_t offset) {
    return reinterpret_cast<Value*>(static_cast<std::byte*>(base) + offset);
  }

  [[noreturn]] static void fail_errno(const char* operation) {
    throw RuntimeError(RuntimeErrorCode::unsupported_io,
                       std::string(operation) + ": " + std::strerror(errno));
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
      const auto bytes = std::max(submission_ring_bytes_, completion_ring_bytes_);
      submission_ring_ = map(bytes, IORING_OFF_SQ_RING);
      completion_ring_ = submission_ring_;
      submission_ring_bytes_ = bytes;
      completion_ring_bytes_ = bytes;
      shared_ring_mapping_ = true;
    } else {
      submission_ring_ = map(submission_ring_bytes_, IORING_OFF_SQ_RING);
      completion_ring_ = map(completion_ring_bytes_, IORING_OFF_CQ_RING);
    }
    submission_entries_bytes_ = parameters_.sq_entries * sizeof(io_uring_sqe);
    submission_entries_storage_ = static_cast<io_uring_sqe*>(
        map(submission_entries_bytes_, IORING_OFF_SQES));
    submission_head_ = offset_pointer<std::uint32_t>(submission_ring_,
                                                     parameters_.sq_off.head);
    submission_tail_ = offset_pointer<std::uint32_t>(submission_ring_,
                                                     parameters_.sq_off.tail);
    submission_mask_ = offset_pointer<std::uint32_t>(
        submission_ring_, parameters_.sq_off.ring_mask);
    submission_entries_ = offset_pointer<std::uint32_t>(
        submission_ring_, parameters_.sq_off.ring_entries);
    submission_array_ = offset_pointer<std::uint32_t>(submission_ring_,
                                                      parameters_.sq_off.array);
    completion_head_ = offset_pointer<std::uint32_t>(completion_ring_,
                                                     parameters_.cq_off.head);
    completion_tail_ = offset_pointer<std::uint32_t>(completion_ring_,
                                                     parameters_.cq_off.tail);
    completion_mask_ = offset_pointer<std::uint32_t>(
        completion_ring_, parameters_.cq_off.ring_mask);
    completion_entries_ = offset_pointer<std::uint32_t>(
        completion_ring_, parameters_.cq_off.ring_entries);
    completion_overflow_ = offset_pointer<std::uint32_t>(
        completion_ring_, parameters_.cq_off.overflow);
    completion_entries_storage_ = offset_pointer<io_uring_cqe>(
        completion_ring_, parameters_.cq_off.cqes);
  }

  void cleanup() noexcept {
    if (event_descriptor_ >= 0) {
      ::close(event_descriptor_);
      event_descriptor_ = -1;
    }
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

  void fail_later(const std::uint64_t identity, const int error_number) noexcept {
    failures_[(failure_head_ + failure_count_) % failures_.size()] =
        ReadCompletion{identity, -1, error_number};
    ++failure_count_;
  }

  std::size_t take_failures(const std::span<ReadCompletion> out) noexcept {
    std::size_t count = 0;
    while (failure_count_ != 0 && count < out.size()) {
      const auto failure = failures_[failure_head_];
      failure_head_ = (failure_head_ + 1) % failures_.size();
      --failure_count_;
      busy_[failure.identity] = false;
      --inflight_;
      out[count++] = failure;
    }
    return count;
  }

  std::size_t drain(const std::span<ReadCompletion> out) noexcept {
    std::size_t count = 0;
    auto head = *completion_head_;
    const auto tail = __atomic_load_n(completion_tail_, __ATOMIC_ACQUIRE);
    while (head != tail && count < out.size()) {
      const auto& cqe = completion_entries_storage_[head & *completion_mask_];
      // An unknown or duplicate identity means some read's destination can
      // no longer be accounted for: the Arena must never be reused.
      if (cqe.user_data == 0 || cqe.user_data > max_identity_ ||
          !busy_[cqe.user_data]) {
        std::terminate();
      }
      busy_[cqe.user_data] = false;
      --inflight_;
      out[count++] = ReadCompletion{cqe.user_data, cqe.res < 0 ? -1 : cqe.res,
                                    cqe.res < 0 ? -cqe.res : 0};
      ++head;
    }
    __atomic_store_n(completion_head_, head, __ATOMIC_RELEASE);
    if (__atomic_load_n(completion_overflow_, __ATOMIC_ACQUIRE) != overflow_before_) {
      std::terminate();  // a completion was dropped
    }
    return count;
  }

  std::size_t max_identity_;
  std::vector<bool> busy_;
  std::vector<ReadCompletion> failures_;
  std::size_t failure_head_{0};
  std::size_t failure_count_{0};
  std::size_t inflight_{0};
  int ring_descriptor_{-1};
  int event_descriptor_{-1};
  io_uring_params parameters_{};
  void* submission_ring_{MAP_FAILED};
  void* completion_ring_{MAP_FAILED};
  io_uring_sqe* submission_entries_storage_{
      reinterpret_cast<io_uring_sqe*>(MAP_FAILED)};
  io_uring_cqe* completion_entries_storage_{nullptr};
  std::size_t submission_ring_bytes_{0};
  std::size_t completion_ring_bytes_{0};
  std::size_t submission_entries_bytes_{0};
  std::uintptr_t buffer_base_{0};
  std::size_t buffer_bytes_{0};
  std::uint32_t overflow_before_{0};
  bool shared_ring_mapping_{false};
  bool fixed_files_{false};
  bool fixed_buffers_{false};
  std::uint32_t* submission_head_{nullptr};
  std::uint32_t* submission_tail_{nullptr};
  std::uint32_t* submission_mask_{nullptr};
  std::uint32_t* submission_entries_{nullptr};
  std::uint32_t* submission_array_{nullptr};
  std::uint32_t* completion_head_{nullptr};
  std::uint32_t* completion_tail_{nullptr};
  std::uint32_t* completion_mask_{nullptr};
  std::uint32_t* completion_entries_{nullptr};
  std::uint32_t* completion_overflow_{nullptr};
};

}  // namespace

std::unique_ptr<IoEngine> make_io_uring_direct_engine(
    const ActivationSettings& settings,
    const std::vector<BoundPackage>& packages, void* arena,
    const std::size_t arena_bytes, const std::size_t max_identity) {
  return std::make_unique<IoUringDirectEngine>(settings, packages, arena,
                                               arena_bytes, max_identity);
}

}  // namespace mirage::detail
