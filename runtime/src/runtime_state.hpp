#pragma once

#include "mirage/arena.hpp"
#include "mirage/device_page_table.hpp"
#include "mirage/package_runtime.hpp"
#include "io_engine.hpp"
#include "package_catalog.hpp"

#include <atomic>
#include <array>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <semaphore>
#include <string>
#include <vector>

namespace mirage::detail {

struct OwnedRuntimeTensorDescriptorV1 {
  std::string buffer_id;
  std::size_t bytes{0};
  ScalarType dtype{ScalarType::unknown};
  std::uint32_t rank{0};
  std::array<std::int64_t, 4> shape{};
  std::array<std::int64_t, 4> element_strides{};
};

struct OwnedResidentOperandDescriptorV1 {
  std::string view_id;
  std::size_t offset{0};
  std::size_t bytes{0};
  ScalarType dtype{ScalarType::unknown};
  std::uint32_t rank{0};
  std::array<std::int64_t, 4> shape{};
  std::array<std::int64_t, 4> element_strides{};
};

// This is the activation-time receipt for one Plugin node validation.  The
// Runtime owns a deep copy so launch never calls a potentially allocating/JIT
// validator and a caller cannot mutate a previously accepted descriptor.
struct ValidatedRoutedNodeV1 {
  std::string operation_id;
  std::string kernel_id;
  std::string target_sm;
  std::size_t workspace_bytes{0};
  std::size_t workspace_alignment{0};
  std::vector<OwnedRuntimeTensorDescriptorV1> inputs;
  std::vector<OwnedRuntimeTensorDescriptorV1> outputs;
  std::vector<OwnedRuntimeTensorDescriptorV1> mutable_state;
  std::vector<OwnedResidentOperandDescriptorV1> resident_operands;
  RoutedDomainDescriptorV1 domain{};
};

struct DemandContext {
  bool in_use{false};
  std::size_t count{0};
  std::vector<LeasedExpert> entries;
  // Page index -> one entry in this Demand's generation-bearing Lease Set.
  // Allocated once at activation so routed launch validation is O(routes)
  // without heap work on the online path.
  std::vector<std::size_t> entry_by_page;
  // Scratch page index -> LeaseToken index used only while completing acquire.
  // It removes the former O(original demand * unique leases) scan.
  std::vector<std::size_t> lease_by_page;
  // Scratch epochs for linear same-token duplicate detection at launch.
  std::vector<std::uint64_t> route_seen_epoch;
  std::uint64_t route_epoch{0};
  std::vector<LeaseToken> leases;
  std::vector<LoadingReservation> reservations;
  std::vector<std::size_t> pages;
  std::vector<std::size_t> original_pages;
  std::vector<FaultTicket> faults;
  std::vector<ReadRequest> reads;
  std::vector<ReadCompletion> completions;
  std::vector<FaultReadMetric> read_metrics;
  std::size_t lease_count{0};
  std::size_t read_count{0};
  std::uint64_t io_elapsed_ns{0};
};

struct RuntimeState {
  explicit RuntimeState(PackageCatalog input_catalog);
  ~RuntimeState();

  RuntimeState(const RuntimeState&) = delete;
  RuntimeState& operator=(const RuntimeState&) = delete;

  PackageCatalog catalog;
  std::unique_ptr<ExpertArena> arena_metadata;
  void* arena{nullptr};
  void* device_arena{nullptr};
  void* device_arena_allocation{nullptr};
  DevicePageEntry* device_pages{nullptr};
  void* workspaces{nullptr};
  void* routed_kernel_context{nullptr};
  std::unique_ptr<IoEngine> io_engine;
  std::vector<DemandContext> demands;
  std::vector<ValidatedRoutedNodeV1> validated_routed_nodes;
  bool routed_validation_sealed{false};
  mutable std::mutex routed_validation_mutex;
  mutable std::mutex demand_mutex;
  // Exclusive batch ownership, not a mutex held while a ready callback runs.
  std::binary_semaphore io_batch{1};
  std::condition_variable page_changed;
  bool shutting_down{false};
  bool arena_registered{false};
  bool fixed_files{false};
  bool fixed_buffers{false};
  std::size_t activation_prewarm_reads{0};
  std::uint64_t activation_prewarm_ns{0};
  std::atomic<std::uint64_t> acquisitions{0};
  std::atomic<std::uint64_t> coalesced_faults{0};
  std::atomic<std::uint64_t> filesystem_reads{0};
  std::atomic<std::uint64_t> filesystem_bytes{0};
  std::atomic<std::uint64_t> last_io_elapsed_ns{0};
};

}  // namespace mirage::detail
