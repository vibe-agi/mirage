#include "mirage/backends/glm_moe_dsa_resident/shared_plugin.hpp"

#include <cuda.h>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {

constexpr const char* kKernelIds[]{shared_expert_kernel_id};

struct SharedActivation final {
  // Members retire in reverse order: native modules before their context.
  std::shared_ptr<const void> context_owner;
  std::shared_ptr<const void> observer_owner;
  SharedExpertOutputObserver observe_shared;
  CUcontext context;
  std::unique_ptr<DriverSharedExpertM1Bundle> driver;
};

bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr) {
    if (reason != nullptr) *reason = "missing Shared Expert descriptor";
    return false;
  }
  return validate_shared_expert_node(*node, reason);
}

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             const std::size_t count, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* input = static_cast<const SharedExpertActivationInput*>(opaque);
  if (input == nullptr || input->expected_context == nullptr ||
      input->context_owner.use_count() == 0 || nodes == nullptr || count == 0) {
    if (reason != nullptr) *reason = "Shared Expert requires activation input and selected nodes";
    return nullptr;
  }
  const bool observing = input->observe_shared != nullptr;
  if (observing != (input->observer_owner != nullptr) ||
      observing != (input->observer_owner.use_count() != 0)) {
    if (reason != nullptr) *reason = "Shared observer requires both callback and owner";
    return nullptr;
  }
  for (std::size_t index = 0; index < count; ++index) {
    if (!validate(nodes[index], reason)) return nullptr;
  }
  CUcontext context{};
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS ||
      context != static_cast<CUcontext>(input->expected_context)) {
    if (reason != nullptr) *reason = "Shared Expert activation CUDA context differs";
    return nullptr;
  }
  try {
    return new SharedActivation{input->context_owner, input->observer_owner,
        input->observe_shared, context,
        DriverSharedExpertM1Bundle::activate(input->bundle_paths)};
  } catch (...) {
    // A stable ABI diagnostic, never a dangling exception::what() pointer.
    if (reason != nullptr) *reason = "Shared Expert native activation failed";
    return nullptr;
  }
}

void destroy(void* opaque) noexcept {
  delete static_cast<SharedActivation*>(opaque);
}

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  const auto* instance = static_cast<const SharedActivation*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr) {
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  }
  if (!validate(request->descriptor, nullptr)) {
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  }
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != instance->context) {
    return static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  }
  return static_cast<std::int32_t>(instance->driver->launch(
      *request, instance->observe_shared, instance->observer_owner.get()));
}

}  // namespace

const ResidentKernelPluginV1& shared_expert_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "mirage.glm_moe_dsa.resident_shared.aot.v1",
      kKernelIds, 1, &validate, &create, &destroy, &launch};
  return plugin;
}

}  // namespace mirage::backends::glm_moe_dsa_resident
