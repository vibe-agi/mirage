#pragma once

#include "mirage/kernel_plugin.hpp"
#include <nlohmann/json_fwd.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace mirage::experiments::full_target_runtime::observation {
// Private, single sequential caller, M=1 observation; not a Runtime or Oracle.
// The caller authenticates the complete compiler Plan before constructing this
// owned specification. No checkpoint, reference, or JSON is consumed at launch.
using CopyAsync = bool (*)(void*, const void*, std::size_t, void*) noexcept;
struct Role {
  std::int64_t layer{};
  std::string name, buffer_id;
  std::size_t offset{}, bytes{};
  ScalarType dtype{};
  std::uint32_t rank{};
  std::array<std::int64_t, 4> shape{}, element_strides{};
};
struct Specification;
class ObservationSpec {
 public:
  [[nodiscard]] std::span<const Role> roles() const noexcept;
  [[nodiscard]] std::size_t frame_bytes() const noexcept;
  [[nodiscard]] std::size_t node_count() const noexcept;
 private:
  explicit ObservationSpec(std::shared_ptr<const Specification>);
  std::shared_ptr<const Specification> value_;
  friend ObservationSpec make_observation_spec(const nlohmann::json&);
  friend class Probe;
};
[[nodiscard]] ObservationSpec make_observation_spec(const nlohmann::json&);
struct Endpoint {
  std::uintptr_t pointer{}, stream{};
  std::size_t bytes{}, node{};
  std::uint64_t epoch{}, position{}, session_id{};
};
struct IndexerEdge {
  std::size_t producer_node{}, consumer_node{};
  Endpoint producer{}, consumer{};
  bool observed{};
};
struct RouteUse {
  std::size_t node{}, route_index{};
  std::uint32_t layer_id{}, expert_id{};
  std::size_t page_index{};
  std::uint64_t expected_generation{};
  std::uintptr_t device_block{};
  std::size_t block_bytes{};
};
// Owner-local leases are recorded by each owner, never represented as remote
// device pointers in this Head-only logical dispatch observation.
struct LogicalRouteUse {
  std::size_t node{}, route_index{};
  std::uint32_t layer_id{}, expert_id{};
};
enum class RoutedObservation { local_plugin, owner_dispatch };
struct Evidence {
  std::size_t total_launches{}, resident_launches{}, routed_launches{}, copies{}, consumed_routes{};
  std::size_t logical_dispatches{};
  std::uint64_t epoch{}, position{}, session_id{};
  std::uintptr_t stream{};
  // complete means this capture contract finished after the caller's drain,
  // not numerical qualification, actual lease release, or a resource ledger.
  bool failed{}, complete{};
  // Sized once before launches. Only observed/consumed entries are evidence.
  std::vector<IndexerEdge> indexer_edges;
  std::vector<RouteUse> routed;
  std::vector<LogicalRouteUse> logical_routes;
};
struct Access;
class Probe {
 public:
  // The caller owns the actual pinned frame (not an alias of any live launch
  // range) and Context until ALL streams are drained and Plugin owners retire.
  // finish() and frame reads/reuse require an externally completed drain;
  // this host interface cannot independently prove a CUDA drain happened.
  Probe(ObservationSpec, std::span<std::byte>, CopyAsync,
        RoutedObservation = RoutedObservation::local_plugin);
  ~Probe();
  Probe(const Probe&) = delete;
  Probe& operator=(const Probe&) = delete;
  [[nodiscard]] bool begin(std::uint64_t position = 0) noexcept;
  [[nodiscard]] bool finish() noexcept;
  void poison() noexcept;
  [[nodiscard]] bool before_dispatch(const ResidentLaunchV1*, const RoutedDomainDescriptorV1*,
      std::span<const std::uint32_t>, std::size_t workspace_bytes) noexcept;
  [[nodiscard]] bool after_dispatch(const ResidentLaunchV1*, const RoutedDomainDescriptorV1*,
      std::span<const std::uint32_t>, std::size_t workspace_bytes) noexcept;
  [[nodiscard]] const Evidence& evidence() const noexcept;
  [[nodiscard]] std::span<const Role> roles() const noexcept;
 private:
  struct State;
  std::unique_ptr<State> state_;
  friend struct Access;
};
[[nodiscard]] ResidentKernelBinding observe(const ResidentKernelPluginV1&,
    std::shared_ptr<const void> native_owner, std::shared_ptr<Probe>);
[[nodiscard]] RoutedExpertKernelBinding observe_routed(const RoutedExpertKernelPluginV1&,
    std::shared_ptr<const void> native_owner, std::shared_ptr<Probe>);
} // namespace mirage::experiments::full_target_runtime::observation
