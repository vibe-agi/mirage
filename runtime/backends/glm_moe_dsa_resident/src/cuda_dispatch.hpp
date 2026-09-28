#pragma once

#include "mirage/kernel_plugin.hpp"

namespace mirage::backends::glm_moe_dsa_resident {

// A null result includes a failed Driver query; no context is created here.
[[nodiscard]] void* current_router_cuda_context() noexcept;

// Force runtime-managed kernel loading during Plugin activation, never launch.
[[nodiscard]] KernelStatusV1 prepare_router_gate_m1_cuda() noexcept;
[[nodiscard]] KernelStatusV1 prepare_router_topk_m1_cuda() noexcept;

[[nodiscard]] KernelStatusV1 launch_router_gate_m1_cuda(
    const ResidentLaunchV1& launch) noexcept;

[[nodiscard]] KernelStatusV1 launch_router_topk_m1_cuda(
    const ResidentLaunchV1& launch) noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident
