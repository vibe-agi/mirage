#include "io_engine.hpp"

#include <cerrno>
#include <exception>
#include <limits>
#include <unistd.h>
#include <vector>

namespace mirage::detail {
namespace {

// Synchronous positional reads executed by the Expert store's I/O thread, one
// read per reap() so new demand is picked up between blocks. For hosts or
// containers without io_uring; io-uring-direct is the Expert store default.
class DirectPreadEngine final : public IoEngine {
 public:
  DirectPreadEngine(const std::vector<BoundPackage>& packages,
                    const std::size_t max_identity)
      : queue_(max_identity), busy_(max_identity + 1, false) {
    if (max_identity == 0) {
      throw RuntimeError(RuntimeErrorCode::unsupported_io,
                         "pread engine needs at least one identity");
    }
    descriptors_.reserve(packages.size());
    for (const auto& package : packages) {
      descriptors_.push_back(package.descriptor.get());
    }
  }

  void submit(const std::span<const ReadRequest> requests) override {
    for (const auto& request : requests) {
      // The store owns one identity per Arena slot: overflow or reuse of a
      // live identity is a store invariant violation, never an I/O error.
      if (count_ == queue_.size() || request.identity == 0 ||
          request.identity >= busy_.size() || busy_[request.identity]) {
        std::terminate();
      }
      busy_[request.identity] = true;
      queue_[(head_ + count_) % queue_.size()] = request;
      ++count_;
    }
  }

  std::size_t reap(const std::span<ReadCompletion> out, bool) override {
    if (count_ == 0 || out.empty()) return 0;
    const auto request = queue_[head_];
    head_ = (head_ + 1) % queue_.size();
    --count_;
    busy_[request.identity] = false;
    auto& completion = out[0];
    completion = ReadCompletion{request.identity, -1, 0};
    if (request.file_index >= descriptors_.size() ||
        request.bytes >
            static_cast<std::size_t>(std::numeric_limits<ssize_t>::max())) {
      completion.error_number = EINVAL;
      return 1;
    }
    ssize_t result = -1;
    do {
      result = ::pread(descriptors_[request.file_index], request.destination,
                       request.bytes, static_cast<off_t>(request.offset));
    } while (result < 0 && errno == EINTR);
    if (result < 0) {
      completion.error_number = errno;
    } else {
      completion.result_bytes = result;
    }
    return 1;
  }

  void wake() noexcept override {}
  [[nodiscard]] std::size_t in_flight() const noexcept override { return count_; }
  [[nodiscard]] bool fixed_files() const noexcept override { return false; }
  [[nodiscard]] bool fixed_buffers() const noexcept override { return false; }

 private:
  std::vector<int> descriptors_;
  std::vector<ReadRequest> queue_;
  std::vector<bool> busy_;
  std::size_t head_{0};
  std::size_t count_{0};
};

}  // namespace

std::unique_ptr<IoEngine> make_direct_pread_engine(
    const ActivationSettings&, const std::vector<BoundPackage>& packages,
    const std::size_t max_identity) {
  return std::make_unique<DirectPreadEngine>(packages, max_identity);
}

}  // namespace mirage::detail
