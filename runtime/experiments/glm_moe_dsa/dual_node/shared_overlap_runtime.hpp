#pragma once

#include "local_owner_tail.hpp"
#include "mirage/backends/glm_moe_dsa_resident/driver_shared_bundle.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace mirage::experiments::glm_moe_dsa::dual_node {

struct SharedOverlapTicket final {
  std::uint64_t session_id{};
  std::uint64_t position{};
  std::uint32_t layer{};
  const void* hidden{};
  void* stream{};

  friend bool operator==(const SharedOverlapTicket&,
                         const SharedOverlapTicket&) = default;
};

namespace detail {

enum class SharedBeginAction : std::uint8_t { cold_noop, compute, reject };
enum class SharedLaunchAction : std::uint8_t { baseline, join, reject };

// Pure protocol core so ordering and sticky-error behavior can be tested
// without substituting CUDA. The owning coordinator serializes every call.
class SharedOverlapProtocol final {
 public:
  using Weights = std::array<const void*, 4>;

  explicit SharedOverlapProtocol(std::size_t layer_count);

  [[nodiscard]] SharedBeginAction begin(SharedOverlapTicket) noexcept;
  [[nodiscard]] bool complete_begin() noexcept;
  [[nodiscard]] SharedLaunchAction launch(SharedOverlapTicket,
                                           const Weights&) noexcept;
  [[nodiscard]] bool complete_baseline(const Weights&) noexcept;
  [[nodiscard]] bool complete_join() noexcept;
  void poison() noexcept;
  void finish() noexcept;

  [[nodiscard]] const Weights& weights(std::uint32_t layer) const noexcept;
  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] bool poisoned() const noexcept;
  [[nodiscard]] bool finished() const noexcept;

 private:
  enum class Phase : std::uint8_t {
    idle,
    cold_pending,
    baseline,
    beginning,
    pending,
    joining,
    poisoned,
    finished,
  };

  [[nodiscard]] bool valid(const SharedOverlapTicket&) const noexcept;
  [[nodiscard]] bool same_stream(const SharedOverlapTicket&) const noexcept;
  [[nodiscard]] SharedBeginAction reject_begin() noexcept;
  [[nodiscard]] SharedLaunchAction reject_launch() noexcept;

  Phase phase_{Phase::idle};
  std::vector<std::optional<Weights>> weights_;
  SharedOverlapTicket ticket_{};
  void* stream_{};
};

}  // namespace detail

// Experiment-private fork/join coordinator. It deliberately supports one
// execution stream and one in-flight ticket. The current ClusterStore already
// rejects concurrent dispatch; ponytail: add per-slot state only when that
// upstream constraint is removed.
class SharedOverlapCoordinator final : public LocalOwnerTailHook {
 public:
  // Narrow bridge used only by the replacement Plugin callbacks.
  struct PluginAccess;

  [[nodiscard]] static std::shared_ptr<SharedOverlapCoordinator> activate(
      const backends::glm_moe_dsa_resident::SharedExpertBundlePaths&,
      void* expected_context, std::shared_ptr<const void> context_owner,
      std::size_t layer_count);

  ~SharedOverlapCoordinator();
  SharedOverlapCoordinator(const SharedOverlapCoordinator&) = delete;
  SharedOverlapCoordinator& operator=(const SharedOverlapCoordinator&) = delete;

  // Called at the experiment's selected fork point. A layer's first call is
  // an intentional no-op because its verified Resident pointers are learned
  // only by the following shared Plugin launch.
  [[nodiscard]] KernelStatusV1 begin(
      std::uint32_t layer, const ResidentLaunchV1&) noexcept override;

  // Drains both the Runtime stream and the auxiliary stream before releasing
  // native resources. Safe to repeat.
  void finish() noexcept;

 private:
  struct Impl;
  explicit SharedOverlapCoordinator(std::unique_ptr<Impl>);

  std::unique_ptr<Impl> impl_;
  friend struct PluginAccess;
};

struct SharedOverlapActivationInput final {
  std::shared_ptr<SharedOverlapCoordinator> coordinator;
  backends::glm_moe_dsa_resident::SharedExpertOutputObserver observe_shared{};
  std::shared_ptr<const void> observer_owner{};
};

// Replacement for the ordinary shared Plugin. It advertises the unchanged
// Package kernel ID and accepts the unchanged full shared-node descriptor.
[[nodiscard]] const ResidentKernelPluginV1& shared_overlap_plugin() noexcept;

}  // namespace mirage::experiments::glm_moe_dsa::dual_node
