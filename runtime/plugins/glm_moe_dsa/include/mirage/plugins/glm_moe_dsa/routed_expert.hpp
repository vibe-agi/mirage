#pragma once

#include "mirage/kernel_plugin.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>

namespace mirage::plugins::glm_moe_dsa {

inline constexpr char routed_expert_kernel_id[] =
    "glm_moe_dsa.fp8_routed_expert.v1";
inline constexpr char routed_expert_quantization_id[] =
    "glm-moe-dsa-fp8-block128-e8m0-v1";
inline constexpr char routed_expert_target_sm[] = "sm_121";
inline constexpr const char* routed_expert_kernel_ids[] = {
    routed_expert_kernel_id};

inline constexpr std::size_t expert_block_bytes = 38'043'648;
inline constexpr std::size_t expert_block_alignment = 4'096;
inline constexpr std::size_t package_workspace_bytes_per_token = 20'480;
inline constexpr std::size_t decode_workspace_bytes = 12'582'912;
inline constexpr std::size_t hidden_size = 6'144;
inline constexpr std::size_t intermediate_size = 2'048;
inline constexpr std::size_t routed_expert_count = 256;
inline constexpr std::size_t routed_top_k = 8;

// One instance belongs to one PackageRuntime activation. A production backend
// can own loaded cubins and immutable launch recipes here. launch() must only
// enqueue work on launch.stream: it may not allocate, JIT, or retain pointers
// beyond the Runtime-owned completion event.
class RoutedExpertBackendV1 {
 public:
  virtual ~RoutedExpertBackendV1() = default;

  RoutedExpertBackendV1(const RoutedExpertBackendV1&) = delete;
  RoutedExpertBackendV1& operator=(const RoutedExpertBackendV1&) = delete;

  [[nodiscard]] virtual bool validate_node(
      const ResidentNodeDescriptorV1& descriptor,
      const RoutedDomainDescriptorV1& domain,
      const char** reason) const noexcept;

  [[nodiscard]] virtual KernelStatusV1 launch(
      const RoutedExpertLaunchV1& launch) noexcept = 0;

 protected:
  RoutedExpertBackendV1() = default;
};

// Model-specific validation and complete routed-operation dispatch live behind
// this deep module. Generic Runtime only supplies a validated Plan node, the
// route-ordered generation-bearing capabilities, buffers and workspace.
class RoutedExpertPluginV1 final {
 public:
  [[nodiscard]] static bool validate_package(
      const PackageKernelDescriptor* descriptor,
      const char** reason) noexcept;

  [[nodiscard]] static bool validate_node(
      const ResidentNodeDescriptorV1* descriptor,
      const RoutedDomainDescriptorV1* domain,
      const char** reason) noexcept;

  [[nodiscard]] static KernelStatusV1 launch(
      RoutedExpertBackendV1& backend,
      const RoutedExpertLaunchV1* launch) noexcept;
};

// Concrete backends provide two activation-only functions:
//
//   static bool supports_package(const PackageKernelDescriptor&,
//                                const char**) noexcept;
//   static Backend* create(const void*, const PackageKernelDescriptor&,
//                          const char**) noexcept;
//
// The adapter turns them into the frozen public function-pointer interface.
// There is no mutable process-global backend or active-Package selector.
template <typename Backend>
concept RoutedExpertActivationBackendV1 =
    std::derived_from<Backend, RoutedExpertBackendV1> &&
    requires(const void* input, const PackageKernelDescriptor& descriptor,
             const char** reason) {
      {
        Backend::supports_package(descriptor, reason)
      } noexcept -> std::same_as<bool>;
      { Backend::create(input, descriptor, reason) } noexcept -> std::same_as<Backend*>;
    };

template <RoutedExpertActivationBackendV1 Backend>
class RoutedExpertActivationAdapterV1 final {
 public:
  [[nodiscard]] static RoutedExpertKernelPluginV1 descriptor(
      const char* plugin_id) noexcept {
    return RoutedExpertKernelPluginV1{
        kernel_plugin_abi_v1,
        plugin_id,
        routed_expert_kernel_ids,
        1,
        &validate_package,
        &create,
        &destroy,
        &validate_node,
        &launch,
    };
  }

 private:
  static void clear_reason(const char** reason) noexcept {
    if (reason != nullptr) *reason = nullptr;
  }

  static void set_default_reason(const char** reason,
                                 const char* value) noexcept {
    if (reason != nullptr && *reason == nullptr) *reason = value;
  }

  [[nodiscard]] static bool validate_package(
      const PackageKernelDescriptor* descriptor,
      const char** reason) noexcept {
    clear_reason(reason);
    if (!RoutedExpertPluginV1::validate_package(descriptor, reason)) {
      return false;
    }
    if (!Backend::supports_package(*descriptor, reason)) {
      set_default_reason(reason, "routed backend does not support Package");
      return false;
    }
    clear_reason(reason);
    return true;
  }

  [[nodiscard]] static void* create(
      const void* activation_input,
      const PackageKernelDescriptor* descriptor,
      const char** reason) noexcept {
    clear_reason(reason);
    if (!validate_package(descriptor, reason)) return nullptr;
    Backend* backend = Backend::create(activation_input, *descriptor, reason);
    if (backend == nullptr) {
      set_default_reason(reason, "routed backend activation failed");
      return nullptr;
    }
    clear_reason(reason);
    return backend;
  }

  static void destroy(void* opaque) noexcept {
    delete static_cast<Backend*>(opaque);
  }

  [[nodiscard]] static bool validate_node(
      void* opaque, const ResidentNodeDescriptorV1* descriptor,
      const RoutedDomainDescriptorV1* domain,
      const char** reason) noexcept {
    clear_reason(reason);
    if (opaque == nullptr) {
      set_default_reason(reason, "missing routed activation context");
      return false;
    }
    if (!RoutedExpertPluginV1::validate_node(descriptor, domain, reason)) {
      return false;
    }
    if (!static_cast<const Backend*>(opaque)->validate_node(*descriptor,
                                                            *domain, reason)) {
      set_default_reason(reason, "routed backend rejected Plan node");
      return false;
    }
    clear_reason(reason);
    return true;
  }

  [[nodiscard]] static std::int32_t launch(
      void* opaque, const RoutedExpertLaunchV1* launch) noexcept {
    if (opaque == nullptr) {
      return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
    }
    return static_cast<std::int32_t>(RoutedExpertPluginV1::launch(
        *static_cast<Backend*>(opaque), launch));
  }
};

}  // namespace mirage::plugins::glm_moe_dsa
