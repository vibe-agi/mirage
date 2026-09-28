#pragma once

#include "model_package_loader.hpp"

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>

namespace mirage::experiments::deepseek_v41::dual_node {

// Private two-node exact routed store. The Head adopts the already admitted
// pool; the Worker activates its independently pinned owner-only package. Its
// single authenticated sequence intentionally admits one ModelSession.
class ClusterStore final : public model_runtime_candidate::ExpertStorePort {
 public:
  static constexpr std::size_t additional_allocation_reserve =
      64ULL * 1024 * 1024;

  ClusterStore(std::unique_ptr<PackageRuntime>,
               const model_runtime_candidate::PlanSpec&,
               const std::filesystem::path& head_activation,
               const std::filesystem::path& deployment,
               const std::filesystem::path& key);
  ~ClusterStore() override;

  [[nodiscard]] model_runtime_candidate::ExpertStoreContract contract()
      const noexcept override;
  void validate_routed_node(const ResidentNodeDescriptorV1&,
                            const RoutedDomainDescriptorV1&) const override;
  void dispatch_routed(
      std::size_t, const model_runtime_candidate::RoutedDispatch&,
      const std::atomic_bool&) override;
  void release(std::size_t) noexcept override;
  void shutdown() noexcept override;

  // Successful close is allowed only between complete ordered layer cycles.
  void finish();
  // Cumulative successful owner requests, including explicit R=0 completions.
  [[nodiscard]] std::string statistics() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

int run_owner_worker(const std::filesystem::path& activation,
                     const std::filesystem::path& deployment,
                     const std::filesystem::path& key);

}  // namespace mirage::experiments::deepseek_v41::dual_node
