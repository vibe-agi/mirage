#pragma once

#include "mirage/plugins/glm_moe_dsa/routed_expert.hpp"

namespace mirage::experiments::glm_moe_dsa_native {

// Slow, direct-layout correctness backend. It exists to close the Plugin and
// CUDA-ready Block contracts before the DeepGEMM AOT bundle is available. It
// is deliberately not a production-performance implementation.
class ReferenceRoutedExpertBackend final
    : public plugins::glm_moe_dsa::RoutedExpertBackendV1 {
 public:
  ReferenceRoutedExpertBackend() = default;

  [[nodiscard]] static bool supports_package(
      const PackageKernelDescriptor& descriptor,
      const char** reason) noexcept;

  [[nodiscard]] static ReferenceRoutedExpertBackend* create(
      const void* activation_input, const PackageKernelDescriptor& descriptor,
      const char** reason) noexcept;

  [[nodiscard]] bool validate_node(
      const ResidentNodeDescriptorV1& descriptor,
      const RoutedDomainDescriptorV1& domain,
      const char** reason) const noexcept override;

  [[nodiscard]] KernelStatusV1 launch(
      const RoutedExpertLaunchV1& launch) noexcept override;
};

// The returned function table is immutable. create/destroy own one stateless
// ReferenceRoutedExpertBackend object per PackageRuntime activation.
[[nodiscard]] RoutedExpertKernelPluginV1
reference_routed_expert_plugin_v1() noexcept;

}  // namespace mirage::experiments::glm_moe_dsa_native
