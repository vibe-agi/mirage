#pragma once
#include "local_owner_tail.hpp"
#include "transport.hpp"
#include "model_package_loader.hpp"
#include <filesystem>
#include <memory>
#include <string>

namespace mirage::experiments::glm_moe_dsa::dual_node {
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
class RemoteSharedCoordinator;
#endif
// Experiment-private exact owner dispatch. It adopts the Loader's already
// admitted pool; neither this seam nor its network enters Generic Runtime.
class ClusterStore final : public model_runtime_candidate::ExpertStorePort {
 public:
  static constexpr std::size_t additional_allocation_reserve = 64 * 1024 * 1024
#if defined(MIRAGE_GLM53_RDMA_CONTROL)
      // Up to 15 remote endpoints: registered payloads plus page/provider
      // headroom. The independent 96 GiB process gate remains authoritative.
      + 8 * 1024 * 1024
#endif
      ;
  // CPU-only admission of the entire caller workload before CUDA/peer startup.
  // Complete observations must fit; bounded observations retain a disclosed
  // tail independently of successful execution count. Neither resets sequences.
  static void validate_execution_capacity(const std::filesystem::path& deployment,
                                          std::size_t max_forwards);
  ClusterStore(std::unique_ptr<PackageRuntime>, const model_runtime_candidate::PlanSpec&,
               const std::filesystem::path& activation, const std::filesystem::path& bundle,
               const std::filesystem::path& deployment, const std::filesystem::path& key,
               std::shared_ptr<LocalOwnerTailHook> local_owner_tail = {}
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
               , std::shared_ptr<RemoteSharedCoordinator> remote_shared = {}
#endif
               );
  ~ClusterStore() override;
  model_runtime_candidate::ExpertStoreContract contract() const noexcept override;
  void validate_routed_node(const ResidentNodeDescriptorV1&, const RoutedDomainDescriptorV1&) const override;
  void dispatch_routed(std::size_t, const model_runtime_candidate::RoutedDispatch&,
                       const std::atomic_bool&) override;
  void release(std::size_t) noexcept override;
  void shutdown() noexcept override;
  // Call after all sessions finish, before destroying ModelRuntime. This is
  // the only successful network close; destruction after error quarantines.
  void finish();
  // Serialized idle observation, before or after finish. Cumulative successful
  // dispatch totals survive record-ring overwrite and ModelSession reset.
  // Pending work and poisoned stores reject the snapshot; no counters reset.
  [[nodiscard]] std::string counters() const;
  // Offline observation after finish only, never inside a CUDA dispatch.
  [[nodiscard]] std::string report() const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
// Uses only its own immutable Expert activation + AOT and fixed deployment.
int run_owner_worker(const std::filesystem::path& activation,
                     const std::filesystem::path& bundle,
                     const std::filesystem::path& deployment,
                     const std::filesystem::path& key, std::uint32_t rank);
#if defined(MIRAGE_GLM53_REMOTE_SHARED)
int run_owner_worker_shared(
    const std::filesystem::path& activation,
    const std::filesystem::path& bundle,
    const std::filesystem::path& deployment,
    const std::filesystem::path& key, std::uint32_t rank,
    const std::filesystem::path& shared_package,
    const expert_transport::Digest& shared_receipt_sha256,
    const std::filesystem::path& shared_w13_bundle,
    const std::filesystem::path& shared_w2_bundle);
#endif
}  // namespace mirage::experiments::glm_moe_dsa::dual_node
