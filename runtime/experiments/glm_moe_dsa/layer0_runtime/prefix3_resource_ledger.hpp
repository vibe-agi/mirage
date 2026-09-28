#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace mirage::experiments::prefix3_resources {

enum class ResourceKind { posix_host, host_registration, managed, device };

struct ResourceRecord {
  ResourceKind kind{};
  std::uintptr_t pointer{};
  std::size_t bytes{};
  std::uint64_t allocation_order{}, release_attempt_order{}, released_order{};
  int allocation_status{}, release_status{};
  bool live{};
};

// Single-writer, borrowed storage which must outlive this observer and must not
// be mutated by the caller while in use. No allocation/free is performed here.
// A true return describes this observation, not recovery of sticky health.
class DirectResources {
 public:
  explicit DirectResources(std::span<ResourceRecord> storage) noexcept : storage_(storage) {}

  bool observe_allocation(ResourceKind kind, std::uintptr_t pointer, std::size_t bytes,
                          int result, std::uint64_t order) noexcept {
    if (used_ == storage_.size()) return fail();
    if (result != 0) {
      // Never use the failed output value. The caller must also avoid reading
      // an uninitialized allocator output while constructing this argument.
      storage_[used_++] = {kind, 0, bytes, order, 0, 0, result, 0, false};
      return fail();
    }
    if (pointer == 0 || bytes == 0 || order == 0 ||
        bytes > std::numeric_limits<std::uintptr_t>::max() - pointer) return fail();
    for (const auto& record : records())
      if (record.live && record.kind == kind && record.pointer == pointer) return fail();
    storage_[used_++] = {kind, pointer, bytes, order, 0, 0, result, 0, true};
    return true;
  }

  bool observe_release(ResourceKind kind, std::uintptr_t pointer, int result,
                       std::uint64_t order) noexcept {
    if (pointer == 0) return result == 0 ? true : fail();
    bool previously_observed = false;
    for (std::size_t i = used_; i != 0; --i) {
      auto& record = storage_[i - 1];
      if (record.kind != kind || record.pointer != pointer) continue;
      previously_observed = true;
      if (!record.live) continue;
      record.release_attempt_order = order;
      record.release_status = result;
      if (result != 0 || order == 0) return fail();
      record.released_order = order;
      record.live = false;
      return true;
    }
    // An unknown/null successful release proves nothing about this ledger.
    // Preserve the first successful retirement when a double release is seen.
    return previously_observed || result != 0 ? fail() : true;
  }

  bool healthy() const noexcept { return healthy_; }

  // This describes only observed direct calls, never all process allocations.
  bool retired() const noexcept {
    if (!healthy_) return false;
    for (const auto& record : records())
      if (record.live) return false;
    return true;
  }

  std::span<const ResourceRecord> records() const noexcept { return storage_.first(used_); }

 private:
  bool fail() noexcept {
    healthy_ = false;
    return false;
  }
  std::span<ResourceRecord> storage_;
  std::size_t used_{};
  bool healthy_{true};
};

}  // namespace mirage::experiments::prefix3_resources
