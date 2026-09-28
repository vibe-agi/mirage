#include "mirage/backends/deepgemm_aot/routed/routed_backend.hpp"

#include "mirage/backends/deepgemm_aot/routed/driver_routed_bundle.hpp"

#include <cuda.h>

#include <new>
#include <stdexcept>
#include <string>

namespace mirage::backends::deepgemm_aot::routed {
namespace {

struct RestoreContext final {
  bool pending{true};

  bool restore() noexcept {
    CUcontext popped{};
    if (pending && cuCtxPopCurrent(&popped) != CUDA_SUCCESS) return false;
    pending = false;
    return true;
  }

  ~RestoreContext() noexcept { static_cast<void>(restore()); }
};

RoutedM1Backend* reject(const char** reason, const char* message) noexcept {
  if (reason != nullptr) *reason = message;
  return nullptr;
}

}  // namespace

const RoutedExpertKernelPluginV1& routed_m1_plugin() noexcept {
  static const auto plugin = [] {
    auto result = plugins::glm_moe_dsa::RoutedExpertActivationAdapterV1<
        RoutedM1Backend>::descriptor("mirage.glm_moe_dsa.routed.deepgemm_aot.m1.v1");
    result.launch = &RoutedM1Backend::launch_driver;
    return result;
  }();
  return plugin;
}

std::int32_t RoutedM1Backend::launch_driver(
    void* instance, const RoutedExpertLaunchV1* launch) noexcept {
  if (instance == nullptr || launch == nullptr) {
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  }
  auto& backend = *static_cast<RoutedM1Backend*>(instance);
  CUcontext current{};
  if (backend.cuda_context_ == nullptr || cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != static_cast<CUcontext>(backend.cuda_context_)) {
    return static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  }
  return static_cast<std::int32_t>(
      plugins::glm_moe_dsa::RoutedExpertPluginV1::launch(backend, launch));
}

RoutedM1Backend* RoutedM1Backend::create(
    const void* activation_input, const PackageKernelDescriptor& package,
    const char** reason) noexcept {
  if (!supports_package(package, reason)) return nullptr;
  if (activation_input == nullptr) {
    return reject(reason, "missing routed AOT activation input");
  }
  const auto& input = *static_cast<const RoutedM1ActivationInput*>(activation_input);
  if (input.bundle_root.empty()) {
    return reject(reason, "missing routed AOT bundle root");
  }
  if (input.cuda_context == nullptr || input.context_owner.use_count() == 0) {
    return reject(reason, "missing routed AOT CUDA context ownership");
  }
  if (cuCtxPushCurrent(static_cast<CUcontext>(input.cuda_context)) != CUDA_SUCCESS) {
    return reject(reason, "cannot enter routed AOT CUDA context");
  }
  RestoreContext context;
  try {
    auto backend = activate_driver_backend(input.bundle_root, package);
    backend->cuda_context_ = input.cuda_context;
    backend->context_owner_ = input.context_owner;
    if (!context.restore()) {
      return reject(reason, "cannot restore routed AOT CUDA context");
    }
    return backend.release();
  } catch (const std::bad_alloc&) {
    return reject(reason, "routed AOT activation allocation failed");
  } catch (...) {
    return reject(reason, "routed AOT Driver activation failed");
  }
}

std::unique_ptr<RoutedM1Backend> activate_driver_backend(
    const std::filesystem::path& bundle_root,
    const PackageKernelDescriptor& package) {
  const char* reason = nullptr;
  if (!plugins::glm_moe_dsa::RoutedExpertPluginV1::validate_package(
          &package, &reason)) {
    throw RoutedReceiptError(
        reason == nullptr ? "routed AOT backend rejected Expert Package"
                          : std::string(reason));
  }
  std::unique_ptr<RoutedM1PrimitiveLauncher> primitives =
      DriverRoutedM1Bundle::activate(bundle_root);
  return std::make_unique<RoutedM1Backend>(std::move(primitives));
}

}  // namespace mirage::backends::deepgemm_aot::routed
