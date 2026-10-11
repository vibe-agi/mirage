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
// Deferred finite check (default; MIRAGE_V41_NVFP4_SYNC_FINITE=1 keeps the
// per-layer synchronous rejection): true if an owner launch of this instance
// produced a nonfinite partial since the previous call, then cleared. Call
// only after stream completion (ModelRuntime complete_step).
[[nodiscard]] bool nvfp4_owner_nonfinite(void* instance) noexcept;

}  // namespace mirage::backends::deepseek_v41_ffn
