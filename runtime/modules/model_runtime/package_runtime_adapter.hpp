#pragma once

#include "runtime_ports.hpp"

#include <memory>
#include <string>
#include <vector>

namespace mirage::model_runtime_candidate {

// Internal Store seam: keep local and owner-local Package failures identical.
[[nodiscard]] ExpertStoreError translate_package_runtime_error(const RuntimeError&);

// Candidate adapter proving how ModelRuntime composes the immutable
// PackageRuntime contract and route-order ExpertLeaseSet batch launch.
class PackageRuntimeExpertStore final : public ExpertStorePort {
 public:
  PackageRuntimeExpertStore(std::unique_ptr<PackageRuntime> runtime,
                            std::size_t session_capacity);
  ~PackageRuntimeExpertStore() override;

  PackageRuntimeExpertStore(const PackageRuntimeExpertStore&) = delete;
  PackageRuntimeExpertStore& operator=(const PackageRuntimeExpertStore&) = delete;

  [[nodiscard]] ExpertStoreContract contract() const noexcept override;
  void validate_routed_node(
      const ResidentNodeDescriptorV1& node,
      const RoutedDomainDescriptorV1& domain) const override;
  void dispatch_routed(std::size_t session_slot, const RoutedDispatch& request,
                       const std::atomic_bool& cancelled) override;
  // Local-only operations, also used by the shared local dispatch helper.
  void acquire(std::size_t session_slot, std::span<const ExpertKey> demand,
               const std::atomic_bool& cancelled);
  // Speculative verify: demand[0, required) as acquire, demand[required, size)
  // resident-only (PackageRuntime::acquire_set(keys, required)): an absent one
  // has a nullptr device_block in experts().
  void acquire(std::size_t session_slot, std::span<const ExpertKey> demand,
               std::size_t required, const std::atomic_bool& cancelled);
  [[nodiscard]] std::span<const LeasedExpert> experts(
      std::size_t session_slot) const noexcept;
  void launch_routed(std::size_t session_slot,
                     const RoutedExpertLaunchV1& launch);
  void release(std::size_t session_slot) noexcept override;
  void shutdown() noexcept override;

 private:
  std::unique_ptr<PackageRuntime> runtime_;
  std::string kernel_id_;
  std::string target_sm_;
  std::string quantization_id_;
  std::size_t block_alignment_{0};
  std::size_t block_bytes_{0};
  std::size_t workspace_bytes_per_token_{0};
  std::size_t workspace_max_tokens_{0};
  bool supports_routed_launch_{false};
  std::vector<ExpertLeaseSet> leases_;
};

}  // namespace mirage::model_runtime_candidate
