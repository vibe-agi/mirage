#pragma once

#include "mirage/backends/glm_moe_dsa_resident/driver_shared_bundle.hpp"

#include <cstdint>
#include <memory>
#include <span>

namespace mirage::experiments::glm_moe_dsa::dual_node {

struct RemoteSharedTicket final {
  std::uint64_t session_id{};
  std::uint64_t position{};
  std::uint32_t layer{};
  const void* hidden{};
  void* stream{};

  friend bool operator==(const RemoteSharedTicket&,
                         const RemoteSharedTicket&) = default;
};

namespace detail {

enum class RemoteSharedAction : std::uint8_t { remote, fallback, reject };

// Pure single-flight protocol. ClusterStore is already serialized; add
// per-session state only if that upstream constraint is removed.
class RemoteSharedProtocol final {
 public:
  [[nodiscard]] bool stage(RemoteSharedTicket, bool remote) noexcept;
  [[nodiscard]] RemoteSharedAction consume(RemoteSharedTicket) noexcept;
  [[nodiscard]] bool complete() noexcept;
  void poison() noexcept;
  void finish() noexcept;
  [[nodiscard]] bool usable() const noexcept;
  [[nodiscard]] bool poisoned() const noexcept;

 private:
  enum class Phase : std::uint8_t {
    ready,
    remote,
    fallback,
    joining,
    poisoned,
    finished,
  };
  Phase phase_{Phase::ready};
  RemoteSharedTicket ticket_{};
};

}  // namespace detail

class RemoteSharedCoordinator final {
 public:
  struct PluginAccess;

  [[nodiscard]] static std::shared_ptr<RemoteSharedCoordinator> activate(
      const backends::glm_moe_dsa_resident::SharedExpertBundlePaths&,
      void* expected_context, std::shared_ptr<const void> context_owner);
  ~RemoteSharedCoordinator();
  RemoteSharedCoordinator(const RemoteSharedCoordinator&) = delete;
  RemoteSharedCoordinator& operator=(const RemoteSharedCoordinator&) = delete;

  // shared is either one exact BF16 hidden vector or empty for local fallback.
  [[nodiscard]] KernelStatusV1 stage(
      std::uint32_t layer, const ResidentLaunchV1& routed,
      std::span<const std::byte> shared) noexcept;
  void finish() noexcept;

 private:
  struct Impl;
  explicit RemoteSharedCoordinator(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
  friend struct PluginAccess;
};

struct RemoteSharedActivationInput final {
  std::shared_ptr<RemoteSharedCoordinator> coordinator;
  backends::glm_moe_dsa_resident::SharedExpertOutputObserver observe_shared{};
  std::shared_ptr<const void> observer_owner{};
};

[[nodiscard]] const ResidentKernelPluginV1& remote_shared_plugin() noexcept;

}  // namespace mirage::experiments::glm_moe_dsa::dual_node
