#pragma once

#include "package_catalog.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace mirage::detail {

struct ReadRequest {
  std::size_t file_index;
  std::uint64_t offset;
  std::size_t bytes;
  void* destination;
  std::uint64_t identity;
};

struct ReadCompletion {
  std::uint64_t identity;
  std::int64_t result_bytes;
  int error_number;
  std::uint64_t latency_ns;
};

struct IoBatchResult {
  std::uint64_t elapsed_ns;
  std::size_t submitted;
  std::size_t completed;
};

struct ReadProgress {
  void* context{nullptr};
  void (*completed)(void*, std::size_t){nullptr};
};

class IoEngine {
 public:
  virtual ~IoEngine() = default;
  IoEngine(const IoEngine&) = delete;
  IoEngine& operator=(const IoEngine&) = delete;

  // On return or exception, no submitted read may still write a destination.
  // Callers immediately roll back/free Arena slots on failure. If quiescence
  // cannot be proved, an asynchronous engine must fail closed without returning.
  // Runtime serializes batch ownership with its semaphore, including prefetch.
  // Callbacks run synchronously without a held Runtime/Arena/ring mutex and
  // must not reenter the engine. An exception still drains all submitted reads.
  [[nodiscard]] virtual IoBatchResult read_batch(
      std::span<const ReadRequest> requests,
      std::span<ReadCompletion> completions) = 0;
  [[nodiscard]] virtual IoBatchResult read_batch_progressive(
      std::span<const ReadRequest> requests,
      std::span<ReadCompletion> completions, ReadProgress progress) {
    const auto result = read_batch(requests, completions);
    if (progress.completed != nullptr) {
      for (std::size_t i = 0; i < completions.size(); ++i)
        progress.completed(progress.context, i);
    }
    return result;
  }
  [[nodiscard]] virtual bool fixed_files() const noexcept = 0;
  [[nodiscard]] virtual bool fixed_buffers() const noexcept = 0;

 protected:
  IoEngine() = default;
};

[[nodiscard]] std::unique_ptr<IoEngine> create_io_engine(
    const ActivationSettings& settings,
    const std::vector<BoundPackage>& packages,
    void* arena,
    std::size_t arena_bytes);

}  // namespace mirage::detail
