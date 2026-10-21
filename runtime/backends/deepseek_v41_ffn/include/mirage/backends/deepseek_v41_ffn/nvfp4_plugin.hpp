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

// ---- Column split, TP4 (colsplit4, nvfp4_colsplit.hpp) -----------------------
// Registration of the colsplit4 kernel id: create() takes the rank's
// ActivationInput with tensor_parallel_world = 4 and all_gather_fp32 (optional
// side_gather_fp32 groups multi-token gathers); the package is the rank's.
[[nodiscard]] const RoutedExpertKernelPluginV1& nvfp4_colsplit4_routed_plugin() noexcept;
// The 12 colsplit4 operand views of TP4 rank `rank` (ranks 0/1: W1/W3 640
// rows; 2/3: 512), as nvfp4_colsplit_package_descriptor.
[[nodiscard]] PackageKernelDescriptor nvfp4_colsplit4_package_descriptor(
    std::uint32_t rank, std::size_t workspace_max_tokens) noexcept;

// The shared Expert fused into a colsplit4 launch (decode): its FP8 resident
// operands in the shared node's order and its BF16 output [capacity, 5120].
// Rank r computes W1/W3 rows [576 r, +576) and W2 rows [1280 r, +1280) with
// the M=1 FP8 twins; its SwiGLU part rides the routed activation all-gather
// (a seventh staging row) and its output columns the routed output
// all-gather. The bits equal the replicated shared node's.
struct RoutedColsplitShared final {
  const void* w1{};        // FP8 E4M3 [2304, 5120]
  const void* w1_scale{};  // UE8M0 [72, 160]
  const void* w2{};        // FP8 E4M3 [5120, 2304]
  const void* w2_scale{};  // UE8M0 [160, 72]
  const void* w3{};        // FP8 E4M3 [2304, 5120]
  const void* w3_scale{};  // UE8M0 [72, 160]
  void* output{};          // device BF16[capacity, 5120]
};

// Serve entry: every route of `tokens` tokens (bindings and ordinals in any
// order; ordinals index the [tokens, 6] route matrix). Each token runs the
// two-phase batch with its own in-place activation all-gather, so all tokens'
// gathers are issued in token order on `stream`.
// - colsplit2 (world 2): writes this rank's column half of each token's
//   partial row, partial[t * 5120 + 2560 rank, +2560); the caller all-gathers
//   the halves (shared must be null).
// - colsplit4 (world 4): partial[t] is complete on return (stream order): the
//   launch all-gathers the 1280-column parts itself, one gather per token
//   (one group with side_gather_fp32), with the shared Expert's columns
//   fused in when `shared` is set (then shared->output[t] is complete too and
//   the shared node must not run).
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
  const RoutedColsplitShared* shared{};  // colsplit4 only (optional)
};
[[nodiscard]] KernelStatusV1 launch_nvfp4_colsplit(void* instance,
                                                   const RoutedColsplitLaunch&) noexcept;

}  // namespace mirage::backends::deepseek_v41_ffn
