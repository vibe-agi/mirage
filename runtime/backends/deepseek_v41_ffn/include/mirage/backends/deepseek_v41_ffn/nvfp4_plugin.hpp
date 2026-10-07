#pragma once

#include "mirage/kernel_plugin.hpp"

namespace mirage::backends::deepseek_v41_ffn {

// Native NVFP4 routed-expert registration.  The descriptor is separate from
// the legacy MXFP4 plugin so a package with the native identity can never
// silently fall through to the old arithmetic path.
[[nodiscard]] const RoutedExpertKernelPluginV1& nvfp4_routed_plugin() noexcept;

}  // namespace mirage::backends::deepseek_v41_ffn
