#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace mirage {
class PackageRuntime;
struct ExpertPoolRuntimeContractV1;
struct ResidentNodeDescriptorV1;
struct RoutedDomainDescriptorV1;
}

namespace mirage::experiments::glm_moe_dsa::dual_node {

// Private GLM FP8 data plane, not a Generic ModelRuntime or Plugin ABI type.
// Placement is admitted by the deployment. Modulo placement passes the actual
// owner index/count; a replicated full-domain owner is represented as 0/1.
struct Route {
  std::uint32_t ordinal{};
  std::uint32_t expert_id{};
  friend bool operator==(const Route&, const Route&) = default;
};

struct OwnerMetrics {
  std::uint64_t filesystem_reads{};
  std::uint64_t filesystem_bytes{};
  std::uint64_t hit_experts{};
  std::uint64_t acquire_ns{};
  std::uint64_t compute_readback_ns{};
};

// Owner-local evidence only; never sent as a remote CUDA capability. The
// caller joins these actual Lease facts with its authenticated request ID.
struct OwnerLeaseEvidence {
  Route route;
  std::uint32_t layer{};
  std::uint64_t page{}, generation{}, device_block{}, block_bytes{};
};
struct OwnerExecutionEvidence {
  std::array<OwnerLeaseEvidence, 8> leases{};
  std::size_t count{};
  // launched records a subset-launch attempt. On an error it is not proof
  // that every announced lease reached a successful CUDA enqueue/completion.
  bool launched{}, completed{}, retired{};
};

// One serialized caller, one bounded local Arena/stream/scratch. Construct
// before any requests; all allowed layer descriptors are validated up front.
// CUDA primary context is retained locally and made current for each call.
// Network messages never contain the resulting local Block pointers.
class OwnerExecutor final {
 public:
  OwnerExecutor(const std::filesystem::path& activation,
                const std::filesystem::path& routed_bundle,
                std::span<const std::uint32_t> allowed_layers,
                std::uint32_t owner_index, std::uint32_t owner_count);
  // Head-only activation seam: consumes the already-admitted local pool.
  // Never reopens its catalog, registers another Plugin, or allocates an Arena.
  OwnerExecutor(std::unique_ptr<PackageRuntime> admitted_pool,
                const std::filesystem::path& routed_bundle,
                std::span<const std::uint32_t> allowed_layers,
                std::uint32_t owner_index, std::uint32_t owner_count);
  ~OwnerExecutor();
  OwnerExecutor(const OwnerExecutor&) = delete;
  OwnerExecutor& operator=(const OwnerExecutor&) = delete;

  // M=1, 1..8 unique authorized routes, original ordinal in [0,8).
  // hidden is exactly 12,288 B; outputs is routes.size()*12,288 B in the
  // provided local-list order (not a sum). Caller discards it on any failure.
  // Buffers remain live until return; no heap/device allocation or repack.
  // Cancellation is checked before/after acquisition and at ready callbacks;
  // it does not cancel already submitted reads. All queued CUDA retires before release,
  // including exception paths. No request state survives a failed call.
  [[nodiscard]] OwnerMetrics execute(
      std::uint32_t layer, std::span<const Route> routes,
      std::span<const std::byte> hidden, std::span<std::byte> outputs,
      const std::atomic_bool& cancelled);

  [[nodiscard]] std::array<std::byte, 16> device_uuid() const noexcept;
  // Borrowed until the next execute; one serialized caller, no allocation.
  [[nodiscard]] const OwnerExecutionEvidence& last_execution() const noexcept;
  [[nodiscard]] ExpertPoolRuntimeContractV1 contract() const noexcept;
  // All full-Plan descriptors are admitted before the first acquire seals the
  // actual PackageRuntime node set, just as for the local Store adapter.
  void validate_routed_node(const ResidentNodeDescriptorV1& node,
                            const RoutedDomainDescriptorV1& domain) const;
  void shutdown() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mirage::experiments::glm_moe_dsa::dual_node
