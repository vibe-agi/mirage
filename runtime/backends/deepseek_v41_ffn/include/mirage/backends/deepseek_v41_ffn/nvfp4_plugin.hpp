#pragma once

#include "mirage/kernel_plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"

namespace mirage::backends::deepseek_v41_ffn {

// Native NVFP4 routed-expert registration.  The descriptor is separate from
// the legacy MXFP4 plugin so a package with the native identity can never
// silently fall through to the old arithmetic path.
[[nodiscard]] const RoutedExpertKernelPluginV1& nvfp4_routed_plugin() noexcept;

// Model-private owner entry used by TP2 and the dual-node executor.  It has
// the same lease/fence contract as the legacy owner entry but dispatches the
// native NVFP4 projection path.
[[nodiscard]] KernelStatusV1 launch_nvfp4_owner_subset(
    void* instance, const RoutedOwnerSubsetLaunch&) noexcept;
[[nodiscard]] KernelStatusV1 add_nvfp4_owner_partial(
    const RoutedOwnerAddLaunch&) noexcept;

}  // namespace mirage::backends::deepseek_v41_ffn
