#pragma once
#include "route_wire.hpp"
#include "mirage/package_runtime.hpp"
#include <array>
#include <atomic>
#include <filesystem>
#include <memory>

namespace mirage::experiments::qwen3_moe::dual_node {
// Bounded experiment composition, not a Generic Runtime or public Plugin seam.
// One serialized caller; actual Package Leases remain held through CUDA drain.
class OwnerExecutor final {
 public:
  OwnerExecutor(std::unique_ptr<PackageRuntime>, std::span<const std::uint32_t> layers,
                std::uint32_t owner, std::uint32_t owners);
  OwnerExecutor(const std::filesystem::path& activation, std::span<const std::uint32_t> layers,
                std::uint32_t owner, std::uint32_t owners);
  ~OwnerExecutor();
  OwnerExecutor(const OwnerExecutor&) = delete;
  OwnerExecutor& operator=(const OwnerExecutor&) = delete;
  // hidden=tokens*4096 bytes, outputs=routes.size()*4096, no weighted Owner sum.
  // Across-token duplicate Experts use one actual acquire, not duplicate I/O.
  [[nodiscard]] OwnerMetrics execute(std::uint32_t layer, std::uint32_t tokens,
      std::span<const Route>, std::span<const std::byte> hidden,
      std::span<std::byte> outputs, const std::atomic_bool& cancelled);
  void validate_routed_node(const ResidentNodeDescriptorV1&, const RoutedDomainDescriptorV1&) const;
  [[nodiscard]] ExpertPoolRuntimeContractV1 contract() const noexcept;
  [[nodiscard]] std::array<std::byte,16> device_uuid() const noexcept;
  // Head's gathered device rows preserve original token-major Top8 order.
  // Caller owns stream/buffers and drains before reusing or destroying them.
  [[nodiscard]] KernelStatusV1 reduce(const void* rows, const void* weights,
      void* output, std::uint32_t tokens, void* stream) noexcept;
  void shutdown() noexcept;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace mirage::experiments::qwen3_moe::dual_node
