#pragma once

#include "mirage/kernel_plugin.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace mirage::backends::deepseek_v4_ffn {

struct FusedOwnerLayer final {
  const void* w13{};
  const void* w13_scale{};
  const void* w2{};
  const void* w2_scale{};
};

struct PackedTpLayer final {
  const void* w13{};
  const void* w13_scale{};
  const void* w13_global_scale{};
  const void* w2{};
  const void* w2_scale{};
  const void* w2_global_scale{};
};

struct ActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
  // Optional experiment-only device traces. Null in online activation.
  void* layer0_ffn_input_trace{};
  void* layer0_shared_trace{};
  void* layer0_ffn_branch_trace{};
  void* layer0_ffn_residual_trace{};
  void* layer0_ffn_post_trace{};
  void* layer0_ffn_comb_trace{};
  void* layer_attention_output_trace{};
  void* layer_sparse_output_trace{};
  void* layer_sparse_q_trace{};
  void* layer_sparse_kv_trace{};
  void* layer_sparse_indices_trace{};
  void* compressor_kv_state_trace{};
  void* compressor_score_state_trace{};
  void* indexer_kv_state_trace{};
  void* indexer_score_state_trace{};
  void* compressed_kv_trace{};
  void* indexer_kv_trace{};
  void* prefix_layer_output_traces[3]{};
  // Optional V4 baseline: CUDA-ready, owner-local B12X operands. The caller
  // owns the device allocations until Plugin destruction.
  const FusedOwnerLayer* fused_owner_layers{};
  std::size_t fused_owner_layer_count{};
  std::uint32_t fused_owner{};
  // Optional full-resident TP shard. Every rank holds all Expert IDs and one
  // intermediate-dimension shard; operands are already in B12X packed layout.
  const PackedTpLayer* packed_tp_layers{};
  std::size_t packed_tp_layer_count{};
  // Optional model-private TP2 hook. Generic ModelRuntime never interprets it.
  void* tensor_parallel_opaque{};
  bool (*all_reduce_fp32)(void*, const void*, void*, std::size_t,
                          void*) noexcept{};
  bool (*all_reduce_bf16)(void*, const void*, void*, std::size_t,
                          void*) noexcept{};
  std::uint32_t tensor_parallel_rank{};
  std::uint32_t tensor_parallel_world{1};
};

// Model-private static-owner entry. Generic ModelRuntime retains the actual
// PackageRuntime Leases and never interprets model-specific Expert geometry.
struct OwnerSubsetLaunch final {
  const ResidentNodeDescriptorV1* descriptor{};
  const RoutedDomainDescriptorV1* domain{};
  const RoutedExpertBindingV1* routes{};
  const std::uint32_t* ordinals{};
  const std::uint32_t* expected_expert_ids{};
  std::size_t route_count{};
  std::uint32_t owner{};  // 0: [0,128), 1: [128,256)
  const void* hidden{};         // device BF16[1,4096]
  const void* route_ids{};      // device I32[1,6]
  const void* route_weights{};  // device FP32[1,6]
  void* partial{};              // device FP32[1,4096]
  void* workspace{};
  std::size_t workspace_bytes{};
  void* stream{};
};

struct TpShardLaunch final {
  const ResidentNodeDescriptorV1* descriptor{};
  const RoutedDomainDescriptorV1* domain{};
  const std::uint32_t* expected_expert_ids{};  // host I32[6]
  std::size_t route_count{};
  const void* hidden{};         // device BF16[1,4096]
  const void* route_ids{};      // device I32[1,6]
  const void* route_weights{};  // device FP32[1,6]
  void* partial{};              // device FP32[1,4096]
  void* workspace{};
  std::size_t workspace_bytes{};
  void* stream{};
  // Exactly one of host expected IDs and a sticky device error word is required.
  // Device routing sanitizes IDs before B12X; the caller rejects the step on error.
  void* device_status{};
};

[[nodiscard]] const RoutedExpertKernelPluginV1& routed_plugin() noexcept;
[[nodiscard]] const ResidentKernelPluginV1& router_plugin() noexcept;
[[nodiscard]] const ResidentKernelPluginV1& shared_ffn_plugin() noexcept;
[[nodiscard]] const ResidentKernelPluginV1& layer_shell_plugin() noexcept;
[[nodiscard]] KernelStatusV1 launch_owner_subset(
    void* instance, const OwnerSubsetLaunch&) noexcept;
[[nodiscard]] KernelStatusV1 launch_tp_shard(
    void* instance, const TpShardLaunch&) noexcept;
[[nodiscard]] KernelStatusV1 add_owner_partial(
    void* instance, const void* rank1, void* rank0, void* stream) noexcept;

}  // namespace mirage::backends::deepseek_v4_ffn
