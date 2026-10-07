#pragma once

#include "model_package_loader.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

namespace mirage::experiments::deepseek_v41::dual_node {

// The NVFP4 owner contract is admitted only with the native quantization
// tuple.  Keep this predicate next to ClusterStore's public contract seam so
// host-only admission fixtures exercise the same gate used by cluster_store.cpp.
inline constexpr std::string_view nvfp4_quantization_id =
    "nvfp4-e2m1-e4m3-group16-w4a4-v1";

[[nodiscard]] constexpr bool nvfp4_owner_quantization_matches(
    const std::string_view quantization_id) noexcept {
  return quantization_id == nvfp4_quantization_id;
}

// Diagnostic copy of one successful ordered-layer dispatch. Owner 0 is the
// Head's local subset, owner 1 is what the Worker reported on the wire; the
// remaining fields are Head-side wall times of the same dispatch.
struct OwnerDispatchMetrics final {
  std::uint64_t routes{};
  std::uint64_t unique_faults{};
  std::uint64_t fault_bytes{};
  std::uint64_t unique_hits{};
  std::uint64_t acquire_ns{};
  std::uint64_t compute_readback_ns{};
};

struct ClusterDispatchRecord final {
  std::uint32_t layer{};
  std::uint32_t tokens{};
  std::array<OwnerDispatchMetrics, 2> owners{};
  std::uint64_t input_readback_ns{};
  std::uint64_t send_ns{};
  std::uint64_t receive_wait_ns{};
  std::uint64_t partial_upload_add_completion_ns{};
  std::uint64_t dispatch_ns{};
};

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
  // The most recent successful dispatch. Read it on the dispatching thread
  // after dispatch_routed returns (the store admits one serialized caller).
  [[nodiscard]] ClusterDispatchRecord last_dispatch() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

int run_owner_worker(const std::filesystem::path& activation,
                     const std::filesystem::path& deployment,
                     const std::filesystem::path& key);

}  // namespace mirage::experiments::deepseek_v41::dual_node
