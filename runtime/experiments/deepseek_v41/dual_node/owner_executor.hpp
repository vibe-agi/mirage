#pragma once

#include "route_wire.hpp"

#include "mirage/package_runtime.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace mirage::experiments::deepseek_v41::dual_node {

struct OwnerLeaseEvidence final {
  Route route;
  std::uint32_t layer{};
  std::uint64_t page{}, generation{}, device_block{}, block_bytes{};
};

// Borrowed until the next serialized execute call. A failed call can record an
// attempted launch/completion, but never publishes its partial to the caller.
struct OwnerExecutionEvidence final {
  std::array<OwnerLeaseEvidence, maximum_routes> leases{};
  std::size_t count{};
  OwnerMetrics metrics{};
  std::uint32_t layer{}, tokens{}, owner{};
  bool launched{}, completed{}, retired{};
};

// Model-specific static-owner executor. Construction owns all CUDA and host
// scratch; execute performs no allocation. The adopted-pool form is for Head,
// while Worker activates a standalone PackageRuntime manifest.
class OwnerExecutor final {
 public:
  OwnerExecutor(std::unique_ptr<PackageRuntime> admitted_pool,
                std::span<const std::uint32_t> allowed_layers,
                std::uint32_t immutable_owner);
  OwnerExecutor(const std::filesystem::path& activation,
                std::span<const std::uint32_t> allowed_layers,
                std::uint32_t immutable_owner);
  ~OwnerExecutor();
  OwnerExecutor(const OwnerExecutor&) = delete;
  OwnerExecutor& operator=(const OwnerExecutor&) = delete;

  // Routes are globally increasing token*6+slot records for this owner.
  // hidden is exactly tokens*10,240 bytes and partial tokens*20,480 bytes.
  // Empty routes are valid and still execute the native zero-partial seam.
  // Every path after submission drains before releasing an actual Lease.
  [[nodiscard]] OwnerMetrics execute(
      std::uint32_t layer, std::uint32_t tokens, std::uint32_t owner,
      std::span<const Route> routes, std::span<const std::byte> hidden,
      std::span<std::byte> partial, const std::atomic_bool& cancelled);

  [[nodiscard]] const OwnerExecutionEvidence& last_execution() const noexcept;
  [[nodiscard]] ExpertPoolRuntimeContractV1 contract() const noexcept;
  [[nodiscard]] std::array<std::byte, 16> device_uuid() const noexcept;
  void validate_routed_node(const ResidentNodeDescriptorV1&,
                            const RoutedDomainDescriptorV1&) const;
  void shutdown() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mirage::experiments::deepseek_v41::dual_node
