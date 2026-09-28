#include "mirage/backends/glm_moe_dsa_resident/plugin.hpp"

#include "cuda_dispatch.hpp"
#include "mirage/backends/glm_moe_dsa_resident/contract.hpp"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <new>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {

constexpr const char* kKernelIds[]{router_gate_kernel_id,
                                   router_topk_kernel_id};

bool validate(const ResidentNodeDescriptorV1* descriptor,
              const char** reason) noexcept {
  if (descriptor == nullptr) {
    if (reason != nullptr) *reason = "missing Resident Router descriptor";
    return false;
  }
  return validate_router_node(*descriptor, reason);
}

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             const std::size_t count, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* input = static_cast<const RouterActivationInput*>(opaque);
  if (input == nullptr || input->expected_context == nullptr ||
      input->context_owner.use_count() == 0 || nodes == nullptr || count == 0) {
    if (reason != nullptr) *reason = "Router activation requires an owned context and selected nodes";
    return nullptr;
  }
  for (std::size_t index = 0; index < count; ++index) {
    if (!validate(nodes[index], reason)) return nullptr;
  }
  if (current_router_cuda_context() != input->expected_context) {
    if (reason != nullptr) *reason = "Router activation CUDA context differs";
    return nullptr;
  }
  if (prepare_router_gate_m1_cuda() != KernelStatusV1::success ||
      prepare_router_topk_m1_cuda() != KernelStatusV1::success) {
    if (reason != nullptr) *reason = "Router native kernel preparation failed";
    return nullptr;
  }
  auto* instance = new (std::nothrow) RouterActivationInput(*input);
  if (instance == nullptr && reason != nullptr) {
    *reason = "Router activation allocation failed";
  }
  return instance;
}

void destroy(void* instance) noexcept {
  delete static_cast<RouterActivationInput*>(instance);
}

std::int32_t launch(void* instance, const ResidentLaunchV1* request) noexcept {
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr) {
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  }
  if (!validate_router_node(*request->descriptor, nullptr)) {
    return static_cast<std::int32_t>(
        KernelStatusV1::incompatible_descriptor);
  }
  if (!validate_router_launch(*request, nullptr)) {
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  }
  if (current_router_cuda_context() !=
      static_cast<const RouterActivationInput*>(instance)->expected_context) {
    return static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  }
  KernelStatusV1 status = KernelStatusV1::incompatible_descriptor;
  switch (operation_of(*request->descriptor)) {
    case ResidentOperation::router_gate:
      status = launch_router_gate_m1_cuda(*request);
      break;
    case ResidentOperation::router_topk:
      status = launch_router_topk_m1_cuda(*request);
      break;
    case ResidentOperation::shared_expert:
    case ResidentOperation::unsupported:
      break;
  }
  return static_cast<std::int32_t>(status);
}

}  // namespace

const ResidentKernelPluginV1& resident_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1,
      "mirage.glm_moe_dsa.resident_router.aot.v1",
      kKernelIds,
      std::size(kKernelIds),
      &validate,
      &create,
      &destroy,
      &launch,
  };
  return plugin;
}

}  // namespace mirage::backends::glm_moe_dsa_resident
