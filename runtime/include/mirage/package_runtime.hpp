#pragma once

#include "mirage/kernel_plugin.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace mirage {

struct ExpertKey {
  std::uint32_t layer_id;
  std::uint32_t expert_id;

  friend bool operator==(const ExpertKey&, const ExpertKey&) = default;
  friend auto operator<=>(const ExpertKey&, const ExpertKey&) = default;
};

enum class RuntimeErrorCode : std::uint8_t {
  invalid_manifest,
  invalid_package,
  stale_binding,
  incompatible_package,
  unsupported_kernel,
  unsupported_io,
  resource_exhausted,
  unavailable_expert,
  io_failure,
  kernel_launch_failure,
  stale_completion,
  shutting_down,
};

class RuntimeError final : public std::runtime_error {
 public:
  RuntimeError(RuntimeErrorCode code, std::string message);

  [[nodiscard]] RuntimeErrorCode code() const noexcept { return code_; }

 private:
  RuntimeErrorCode code_;
};

struct LeasedExpert {
  ExpertKey key;
  std::size_t page_index;
  std::uint64_t generation;
  const void* device_block{nullptr};
  std::size_t block_bytes{0};
};

struct ExpertPoolRuntimeContractV1 {
  std::string_view kernel_id;
  std::string_view target_sm;
  std::string_view quantization_id;
  std::size_t block_alignment;
  std::size_t block_bytes;
  std::size_t workspace_bytes_per_token;
  std::size_t workspace_max_tokens;
  bool supports_routed_launch;
};

struct FaultReadMetric {
  ExpertKey key;
  std::size_t bytes;
  std::uint64_t latency_ns;
};

struct DemandMetrics {
  std::size_t filesystem_reads;
  std::uint64_t useful_bytes;
  std::uint64_t io_elapsed_ns;
};

struct RuntimeSnapshot {
  std::size_t packages;
  std::size_t expert_pages;
  std::size_t open_files;
  std::size_t arena_slots;
  std::size_t arena_slot_bytes;
  std::size_t demand_slots;
  std::size_t queue_depth;
  std::size_t activation_prewarm_reads;
  std::uint64_t activation_prewarm_ns;
  std::size_t ready_pages;
  std::size_t pinned_pages;
  std::size_t loading_pages;
  std::uint64_t acquisitions;
  std::uint64_t faults;
  std::uint64_t coalesced_faults;
  std::uint64_t filesystem_reads;
  std::uint64_t filesystem_bytes;
  std::uint64_t last_io_elapsed_ns;
  std::string_view io_mode;
  bool fixed_files;
  bool fixed_buffers;
};

namespace detail {
struct RuntimeState;
struct RuntimeTestAccess;
struct PackageRuntimeActivation;
struct ResidentWindowState;
}

class ResidentExpertWindow final {
 public:
  ResidentExpertWindow() noexcept;
  ~ResidentExpertWindow();
  ResidentExpertWindow(ResidentExpertWindow&&) noexcept;
  ResidentExpertWindow& operator=(ResidentExpertWindow&&) noexcept;
  ResidentExpertWindow(const ResidentExpertWindow&) = delete;
  ResidentExpertWindow& operator=(const ResidentExpertWindow&) = delete;
  // Caller owns stream, argument buffers and status through completion. Drain
  // before destruction; the Window retains its own private Lease and parent
  // Kernel instance even after the originating PackageRuntime is destroyed.
  void launch(const ResidentLaunchV1&, void* device_status) const;
  [[nodiscard]] bool empty() const noexcept;
 private:
  friend class PackageRuntime;
  explicit ResidentExpertWindow(std::unique_ptr<detail::ResidentWindowState>) noexcept;
  std::unique_ptr<detail::ResidentWindowState> state_;
};

class ExpertLeaseSet {
 public:
  ExpertLeaseSet() noexcept = default;
  ~ExpertLeaseSet() noexcept;

  ExpertLeaseSet(const ExpertLeaseSet&) = delete;
  ExpertLeaseSet& operator=(const ExpertLeaseSet&) = delete;
  ExpertLeaseSet(ExpertLeaseSet&& other) noexcept;
  ExpertLeaseSet& operator=(ExpertLeaseSet&& other) noexcept;

  [[nodiscard]] std::span<const LeasedExpert> experts() const noexcept;
  [[nodiscard]] const void* device_page_table() const noexcept;
  void launch_routed(const RoutedExpertLaunchV1& launch) const;
  void launch(std::size_t demand_index, const void* input, void* output,
              std::size_t tokens, void* stream) const;
  [[nodiscard]] DemandMetrics metrics() const noexcept;
  [[nodiscard]] std::span<const FaultReadMetric> read_metrics() const noexcept;
  [[nodiscard]] bool empty() const noexcept;
  void release();

 private:
  friend class PackageRuntime;
  ExpertLeaseSet(std::shared_ptr<detail::RuntimeState> state,
                 std::size_t demand_slot) noexcept;

  std::shared_ptr<detail::RuntimeState> state_;
  std::size_t demand_slot_{0};
};

struct PrefetchReceipt {
  std::size_t accepted;
  std::size_t rejected;
  std::size_t coalesced;
};

struct DeviceArenaCopyReceipt {
  std::size_t copied_bytes;
  std::size_t allocation_bytes;
  bool byte_verified;
};

// Optional progressive acquisition. ready receives only actual pinned pages;
// its span/metadata are borrowed for the call, while the weights stay pinned
// through the returned Lease Set. It may enqueue work, but must not block on
// future pages, allocate, or reenter this Runtime. A successful return still
// supplies the complete original Demand order; no partial result is returned.
// On any exception, all submitted I/O drains first, then quiesce runs before
// rollback releases a pin. quiesce must not return while queued work can use
// these weights (terminate if completion cannot be established).
struct ExpertReadyObserver {
  void* context{nullptr};
  void (*ready)(void*, std::span<const LeasedExpert>){nullptr};
  void (*quiesce)(void*) noexcept {nullptr};
};

class PackageRuntime final {
 public:
  static std::unique_ptr<PackageRuntime> activate(
      const std::filesystem::path& activation_manifest,
      KernelRegistry& kernels);

  ~PackageRuntime();
  PackageRuntime(const PackageRuntime&) = delete;
  PackageRuntime& operator=(const PackageRuntime&) = delete;
  PackageRuntime(PackageRuntime&&) = delete;
  PackageRuntime& operator=(PackageRuntime&&) = delete;

  [[nodiscard]] ExpertLeaseSet acquire(std::span<const ExpertKey> demand);
  [[nodiscard]] ExpertLeaseSet acquire(std::span<const ExpertKey> demand,
                                      ExpertReadyObserver observer);
  [[nodiscard]] ExpertPoolRuntimeContractV1 contract() const noexcept;
  void validate_routed_node(const ResidentNodeDescriptorV1& node,
                            const RoutedDomainDescriptorV1& domain) const;
  [[nodiscard]] PrefetchReceipt prefetch(std::span<const ExpertKey> hints);
  [[nodiscard]] RuntimeSnapshot snapshot() const;
  // Activation-only, opt-in fully resident placement. Caller reserves this
  // extra bound before activation and keeps the owning CUDA context current.
  // Rejects any prior acquire, active demand, incomplete cache or repeat copy.
  // Retains original host storage; exact device bytes are verified before
  // publishing addresses. Leases retain both allocations past Runtime shutdown.
  [[nodiscard]] DeviceArenaCopyReceipt copy_resident_arena_to_device(
      std::size_t max_additional_bytes);
  // Preparation, not online demand. Never reads a missing Expert: the entire
  // domain must be ready and one bounded demand slot is held for this Window.
  // An existing validation receipt is required. Validate all intended nodes
  // before the first Window seals node admission; no descriptor copy is charged
  // implicitly to this Window's additional-allocation bound.
  [[nodiscard]] ResidentExpertWindow prepare_resident_window(
      const ResidentNodeDescriptorV1&, const RoutedDomainDescriptorV1&,
      std::size_t max_additional_bytes);
  void shutdown() noexcept;

 private:
  friend struct detail::RuntimeTestAccess;
  friend struct detail::PackageRuntimeActivation;
  explicit PackageRuntime(std::shared_ptr<detail::RuntimeState> state) noexcept;
  std::shared_ptr<detail::RuntimeState> state_;
};

}  // namespace mirage
