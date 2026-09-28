#pragma once
#include "model_package_loader.hpp"
#include <filesystem>
#include <memory>
#include <string>

namespace mirage::experiments::qwen3_moe::dual_node {
// Same ModelSession/Plan, private fixed-owner experiment. N=1 traverses the
// identical Owner path without sockets; N=2 overlaps remote work with local.
class ClusterStore final : public model_runtime_candidate::ExpertStorePort {
 public:
#if defined(MIRAGE_QWEN3_RDMA_CONTROL)
  // Two HOST registrations are 67,240,352 B (>64MiB); reserve a rounded 65MiB
  // in addition to the existing Owner buffers, never steal Expert Arena slots.
  static constexpr std::size_t additional_allocation_reserve = (384ULL+65)*1024*1024;
#else
  static constexpr std::size_t additional_allocation_reserve = 384ULL*1024*1024;
#endif
  ClusterStore(std::unique_ptr<PackageRuntime>, const model_runtime_candidate::PlanSpec&,
      const std::filesystem::path& activation, const std::filesystem::path& deployment,
      const std::filesystem::path& key);
  ~ClusterStore() override;
  model_runtime_candidate::ExpertStoreContract contract() const noexcept override;
  void validate_routed_node(const ResidentNodeDescriptorV1&, const RoutedDomainDescriptorV1&) const override;
  void dispatch_routed(std::size_t, const model_runtime_candidate::RoutedDispatch&,
                       const std::atomic_bool&) override;
  void release(std::size_t) noexcept override;
  void shutdown() noexcept override;
  void finish();
  // Cumulative counters; callers subtract snapshots at Prefill/reset boundaries.
  // Observe only between completed forwards; no JSON in the dispatch hot path.
  [[nodiscard]] std::string statistics() const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
int run_owner_worker(const std::filesystem::path& activation,
                     const std::filesystem::path& deployment,
                     const std::filesystem::path& key);
} // namespace mirage::experiments::qwen3_moe::dual_node
