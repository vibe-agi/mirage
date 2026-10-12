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

// ---- Column split (colsplit2, nvfp4_colsplit.hpp) ----------------------------
// Registration of the colsplit2 kernel id. create() takes the rank's
// ActivationInput: TP2 (world 2) with all_gather_fp32, which the launch uses
// between the up and down phases; nvfp4_owner_nonfinite() applies unchanged.
[[nodiscard]] const RoutedExpertKernelPluginV1& nvfp4_colsplit_routed_plugin() noexcept;

// The 12 colsplit2 operand views (N halved, same roles/dtypes as the full
// layout) for a package of `workspace_max_tokens` (1, 2 or 16); the
// descriptor's storage is static, as nvfp4_package_descriptor's.
[[nodiscard]] PackageKernelDescriptor nvfp4_colsplit_package_descriptor(
    std::size_t workspace_max_tokens) noexcept;

// TP2 serve entry: every route of `tokens` tokens (bindings and ordinals in
// any order; ordinals index the [tokens, 6] route matrix). Writes this rank's
// column half of each token's partial row, partial[t * 5120 + 2560 rank, +2560);
// the caller all-gathers the halves. Each token runs the two-phase batch with
// its own in-place activation all-gather, so all tokens' gathers are issued in
// token order on `stream`.
struct RoutedColsplitLaunch final {
  const ResidentNodeDescriptorV1* descriptor{};
  const RoutedDomainDescriptorV1* domain{};
  const RoutedExpertBindingV1* routes{};
  const std::uint32_t* ordinals{};  // host [route_count]
  std::size_t route_count{};        // tokens * 6
  std::size_t tokens{};
  const void* hidden{};          // device BF16[capacity,5120]
  const void* route_weights{};   // device FP32[capacity,6]
  void* partial{};               // device FP32[capacity,5120]
  void* workspace{};
  std::size_t workspace_bytes{};
  void* stream{};
};
[[nodiscard]] KernelStatusV1 launch_nvfp4_colsplit(void* instance,
                                                   const RoutedColsplitLaunch&) noexcept;

}  // namespace mirage::backends::deepseek_v41_ffn
