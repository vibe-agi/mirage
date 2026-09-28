#include "io_engine.hpp"

#include <cerrno>
#include <chrono>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

namespace mirage::detail {
namespace {

class DirectPreadEngine final : public IoEngine {
 public:
  explicit DirectPreadEngine(const std::vector<BoundPackage>& packages) {
    descriptors_.reserve(packages.size());
    for (const auto& package : packages) {
      descriptors_.push_back(package.descriptor.get());
    }
  }

  IoBatchResult read_batch(
      const std::span<const ReadRequest> requests,
      const std::span<ReadCompletion> completions) override {
    return read_batch_progressive(requests, completions, {});
  }

  IoBatchResult read_batch_progressive(
      const std::span<const ReadRequest> requests,
      const std::span<ReadCompletion> completions, ReadProgress progress) override {
    if (requests.size() != completions.size()) {
      throw RuntimeError(RuntimeErrorCode::io_failure,
                         "I/O request/completion counts differ");
    }
    const auto batch_start = std::chrono::steady_clock::now();
    for (std::size_t index = 0; index < requests.size(); ++index) {
      const auto& request = requests[index];
      auto& completion = completions[index];
      completion = ReadCompletion{request.identity, -1, 0, 0};
      if (request.file_index >= descriptors_.size() ||
          request.bytes >
              static_cast<std::size_t>(std::numeric_limits<ssize_t>::max())) {
        completion.error_number = EINVAL;
        if (progress.completed) progress.completed(progress.context, index);
        continue;
      }
      ssize_t result = -1;
      do {
        result = ::pread(descriptors_[request.file_index], request.destination,
                         request.bytes, static_cast<off_t>(request.offset));
      } while (result < 0 && errno == EINTR);
      const auto completed = std::chrono::steady_clock::now();
      completion.latency_ns = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(completed -
                                                               batch_start)
              .count());
      if (result < 0) {
        completion.error_number = errno;
      } else {
        completion.result_bytes = result;
      }
      if (progress.completed) progress.completed(progress.context, index);
    }
    const auto batch_stop = std::chrono::steady_clock::now();
    return IoBatchResult{
        static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(batch_stop -
                                                                 batch_start)
                .count()),
        requests.size(), requests.size()};
  }

  [[nodiscard]] bool fixed_files() const noexcept override { return false; }
  [[nodiscard]] bool fixed_buffers() const noexcept override { return false; }

 private:
  std::vector<int> descriptors_;
};

}  // namespace

std::unique_ptr<IoEngine> make_direct_pread_engine(
    const std::vector<BoundPackage>& packages) {
  return std::make_unique<DirectPreadEngine>(packages);
}

}  // namespace mirage::detail
