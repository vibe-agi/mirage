#pragma once
#include "mirage/kernel_plugin.hpp"
#include <memory>

namespace mirage::backends::qwen3_moe_resident {
struct RoutedActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};
// Register directly with KernelRegistry::register_routed_expert_plugin. Its
// validate_package is also the real PackageRuntime catalog admission callback;
// do not register a duplicate legacy expert kernel or a GLM stand-in.
// create preloads native modules. Caller retains streams/Leases/workspace and
// drains even a partially failed launch before destroy or Lease release.
[[nodiscard]] const RoutedExpertKernelPluginV1& routed_plugin() noexcept;
[[nodiscard]] std::size_t routed_workspace_bytes() noexcept;
// Capacity1024 Package: bytes_per_token = total/1024, max_tokens=1024.
// The unchanged no-argument query above remains the capacity1 contract.
[[nodiscard]] std::size_t routed_batch_workspace_bytes() noexcept;

// Backend-private M=1 Owner entry, not a change to KernelPluginV1. Uses the
// admitted C1024 Instance and original grouped GEMMs; physical scratch/TMA
// extents remain unchanged. Routes are 1..8 distinct, locally ordered actual
// Leases. Input IDs follow that local order; the eight-element GPU buffers
// are complete and weights must be finite/nonnegative (one is sufficient for
// unweighted Owner execution). The caller owns these buffers and must drain
// even a failed enqueue before releasing any Lease or reusing scratch.
struct RoutedOwnerSubsetLaunch {
  const ResidentNodeDescriptorV1* descriptor{};
  const RoutedDomainDescriptorV1* domain{};
  const RoutedExpertBindingV1* routes{};
  std::size_t route_count{};
  const void* hidden{};                 // BF16[1,2048], 4096 bytes
  const void* local_ids{};              // I32[8], 32 bytes
  const void* validation_weights{};     // FP32[8], 32 bytes
  void* workspace{};                   // complete admitted C1024 workspace
  std::size_t workspace_bytes{};
  void* stream{};
};
struct RoutedOwnerRows {
  const void* data{};
  std::size_t count{}, row_bytes{}, row_stride_bytes{};
};
// No allocation, repack, JIT, or owner-local weighted reduction. On success,
// rows borrow workspace and preserve local Route order. On failure the output
// view is unchanged; CUDA may already be queued and requires caller drain.
[[nodiscard]] KernelStatusV1 launch_routed_owner_subset(
    void* instance, const RoutedOwnerSubsetLaunch&, RoutedOwnerRows&) noexcept;
// Batch Owner execution retains the public C1024 quantize/grouped-GEMM path.
// Routes preserve ascending original token*8+ordinal; repeated Experts across
// tokens must reference the same held Lease. Full input IDs remain token-major.
// Returned BF16 rows are compact in this selected-route order, not weighted.
struct RoutedOwnerBatchLaunch {
  const ResidentNodeDescriptorV1* descriptor{};
  const RoutedDomainDescriptorV1* domain{};
  const RoutedExpertBindingV1* routes{};
  const std::uint32_t* ordinals{};
  std::size_t route_count{}, tokens{};   // 1..tokens*8 selected; tokens=2..1024
  const void* hidden{};                // complete BF16[1024,2048]
  const void* ids{};                   // complete I32[1024,8]
  void* workspace{};
  std::size_t workspace_bytes{};
  void* stream{};
};
[[nodiscard]] KernelStatusV1 launch_routed_owner_batch(
    void* instance, const RoutedOwnerBatchLaunch&, RoutedOwnerRows&) noexcept;
// Head gathers the eight unweighted rows in original global ordinal order.
// This calls the existing fixed-order reduction, not a sum of Owner sums.
[[nodiscard]] KernelStatusV1 reduce_routed_owner_rows(
    void* instance, const void* rows, std::size_t rows_bytes,
    const void* weights, std::size_t weights_bytes,
    void* output, std::size_t output_bytes, void* stream,
    std::size_t tokens = 1) noexcept;
}  // namespace mirage::backends::qwen3_moe_resident
