#include "mirage/backends/deepgemm_aot/routed/routed_backend.hpp"

#include "mirage/backends/deepgemm_aot/routed/routed_contract.hpp"

#include <utility>

namespace mirage::backends::deepgemm_aot::routed {

RoutedM1Backend::RoutedM1Backend(
    std::unique_ptr<RoutedM1PrimitiveLauncher> primitives)
    : primitives_(std::move(primitives)) {}

bool RoutedM1Backend::supports_package(
    const PackageKernelDescriptor& package, const char** reason) noexcept {
  return plugins::glm_moe_dsa::RoutedExpertPluginV1::validate_package(
      &package, reason);
}

bool RoutedM1Backend::validate_node(
    const ResidentNodeDescriptorV1& descriptor,
    const RoutedDomainDescriptorV1& domain,
    const char** reason) const noexcept {
  if (primitives_ == nullptr) {
    if (reason != nullptr) *reason = "missing routed AOT primitive launcher";
    return false;
  }
  return validate_node_contract(descriptor, domain, reason);
}

KernelStatusV1 RoutedM1Backend::launch(
    const RoutedExpertLaunchV1& launch) noexcept {
  if (primitives_ == nullptr) return KernelStatusV1::launch_failure;
  return launch_routed_m1(*primitives_, launch);
}

}  // namespace mirage::backends::deepgemm_aot::routed
