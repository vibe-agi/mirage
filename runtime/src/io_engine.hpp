#pragma once

#include "package_catalog.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace mirage::detail {

// One Expert Block read into its Arena slot. identity is nonzero, at most the
// engine's max_identity, and unique among reads that have not completed.
struct ReadRequest {
  std::size_t file_index;
  std::uint64_t offset;
  std::size_t bytes;
  void* destination;
  std::uint64_t identity;
};

struct ReadCompletion {
  std::uint64_t identity;
  std::int64_t result_bytes;  // -1 on failure
  int error_number;           // 0 on success
};

// Asynchronous Expert I/O. Exactly one thread (the Expert store's I/O thread)
// calls submit/reap/in_flight; wake may be called from any thread.
//
// Fail-closed contract: an engine never loses a read. A submission the kernel
// did not consume is reported as a failed completion by a later reap. A state
// in which the engine cannot prove which destinations are still being
// written (an unknown or duplicate completion, a lost completion) terminates
// the process: returning would let the caller reuse Arena slots under DMA.
class IoEngine {
 public:
  virtual ~IoEngine() = default;
  IoEngine(const IoEngine&) = delete;
  IoEngine& operator=(const IoEngine&) = delete;

  // Accepts every request (capacity: the queue depth; the store never has
  // more outstanding reads than Arena slots). Does not wait for completion.
  virtual void submit(std::span<const ReadRequest> requests) = 0;
  // Writes up to out.size() completions. With block set and nothing
  // available, waits for a completion or a wake(); may then return 0.
  [[nodiscard]] virtual std::size_t reap(std::span<ReadCompletion> out,
                                         bool block) = 0;
  virtual void wake() noexcept = 0;
  // Submitted reads that have not been reaped.
  [[nodiscard]] virtual std::size_t in_flight() const noexcept = 0;
  [[nodiscard]] virtual bool fixed_files() const noexcept = 0;
  [[nodiscard]] virtual bool fixed_buffers() const noexcept = 0;

 protected:
  IoEngine() = default;
};

// max_identity bounds ReadRequest::identity; the Expert store uses slot + 1.
[[nodiscard]] std::unique_ptr<IoEngine> create_io_engine(
    const ActivationSettings& settings,
    const std::vector<BoundPackage>& packages,
    void* arena,
    std::size_t arena_bytes,
    std::size_t max_identity);

}  // namespace mirage::detail
