#pragma once

#include "mirage/backends/deepgemm_aot/routed/routed_executor.hpp"
#include "mirage/plugins/glm_moe_dsa/routed_expert.hpp"

#include <filesystem>
#include <memory>

namespace mirage::backends::deepgemm_aot::routed {

// Backend-private immutable input for Registry::register_routed_expert_plugin.
// cuda_context is a CUcontext; context_owner must keep it alive and its deleter
// must not throw. No CUDA SDK types or ownership policy enter the public ABI.
struct RoutedM1ActivationInput final {
  const std::filesystem::path bundle_root;
  void* const cuda_context{};
  const std::shared_ptr<const void> context_owner;
};

// Activation-scoped model Plugin backend. The owned primitive launcher may be
// a DriverRoutedM1Bundle in production or a recording implementation in host
// contract tests. No process-global bundle path or active-Package selector is
// used.
class RoutedM1Backend final
    : public plugins::glm_moe_dsa::RoutedExpertBackendV1 {
 public:
  explicit RoutedM1Backend(
      std::unique_ptr<RoutedM1PrimitiveLauncher> primitives);

  RoutedM1Backend(const RoutedM1Backend&) = delete;
  RoutedM1Backend& operator=(const RoutedM1Backend&) = delete;
  RoutedM1Backend(RoutedM1Backend&&) = delete;
  RoutedM1Backend& operator=(RoutedM1Backend&&) = delete;

  [[nodiscard]] static bool supports_package(
      const PackageKernelDescriptor& package, const char** reason) noexcept;

  [[nodiscard]] static RoutedM1Backend* create(
      const void* activation_input, const PackageKernelDescriptor& package,
      const char** reason) noexcept;

  [[nodiscard]] bool validate_node(
      const ResidentNodeDescriptorV1& descriptor,
      const RoutedDomainDescriptorV1& domain,
      const char** reason) const noexcept override;

  [[nodiscard]] KernelStatusV1 launch(
      const RoutedExpertLaunchV1& launch) noexcept override;

 private:
  friend const RoutedExpertKernelPluginV1& routed_m1_plugin() noexcept;
  [[nodiscard]] static std::int32_t launch_driver(
      void* instance, const RoutedExpertLaunchV1* launch) noexcept;

  // Set once by the production factory; host-only recording backends do not
  // use the Driver descriptor or require a CUDA context.
  void* cuda_context_{};
  // Members die in reverse declaration order: unload all primitives before
  // releasing the caller's context ownership. Runtime drains launches first.
  std::shared_ptr<const void> context_owner_;
  std::unique_ptr<RoutedM1PrimitiveLauncher> primitives_;
};

// Production descriptor uses RoutedExpertActivationAdapterV1<RoutedM1Backend>.
// create temporarily enters input.cuda_context; launch requires Runtime to have
// made that context current. Its production launch entry rejects a missing,
// foreign or unqueryable context before dispatch, without entering/retaining it.
[[nodiscard]] const RoutedExpertKernelPluginV1& routed_m1_plugin() noexcept;

// Performs all filesystem validation, receipt verification, CUDA module load,
// symbol resolution and device compatibility checks before returning the
// activation context. launch() on the returned backend is allocation- and
// file-free.
[[nodiscard]] std::unique_ptr<RoutedM1Backend> activate_driver_backend(
    const std::filesystem::path& bundle_root,
    const PackageKernelDescriptor& package);

}  // namespace mirage::backends::deepgemm_aot::routed
