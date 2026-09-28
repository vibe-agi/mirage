#pragma once

#include "mirage/kernel_plugin.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace mirage::backends::deepseek_v41_ffn {

// Current full-target attention implementation limit, not the model's context
// capacity. The service must not advertise the larger Package allocation as
// executable context before the sparse-selection path is qualified.
inline constexpr std::uint64_t full_target_position_limit = 512;

// This private profile retains the union of every query's causal window. The
// 127 historical rows must be copied BEFORE a new chunk overwrites ring slots.
struct Prefill16Window final {
  int history_start{};
  int history_rows{};
  int rows{};
  int indices{};
};
inline constexpr std::size_t prefill16_max_kv_rows = 127 + 16 + 512;
inline constexpr std::size_t prefill16_max_topk = 128 + 512;

[[nodiscard]] constexpr Prefill16Window prefill16_window(
    std::uint64_t position) noexcept {
  if (position % 16 != 0 || position > full_target_position_limit - 16)
    return {};
  const auto start = static_cast<int>(position);
  const int history = start < 127 ? start : 127;
  const int rows = history + 16;
  return {start - history, history, rows, rows < 128 ? rows : 128};
}

struct EngramIoStats final {
  std::atomic<std::uint64_t> read_calls{};
  std::atomic<std::uint64_t> read_bytes{};
  std::atomic<std::uint64_t> demand_hits{};
};

struct EngramTableInput final {
  int weight_fd{-1};
  std::uint64_t weight_offset{};
  int scale_fd{-1};
  std::uint64_t scale_offset{};
  std::uint64_t rows{};
  std::shared_ptr<const void> owner;
  std::shared_ptr<EngramIoStats> stats;
};

struct ActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
  std::array<EngramTableInput, 2> engram_tables{};
  // Optional pinned-host diagnostic storage for [active_tokens,2,24] I64.
  void* engram_hash_trace{};
  std::array<void*, 2> engram_gate_trace{};
  std::array<void*, 2> engram_kv_trace{};
  void* layer_input_trace{};
  void* layer_attention_trace{};
  void* layer_attention_output_trace{};
  // Packed BF16 [layer_trace_count, active_tokens, hidden], for T=1/2/16.
  // Caller reserves capacity-sized pinned storage; only active rows are written.
  void* layer_attention_norm_trace{};
  std::array<void*, 2> layer_attention_q_trace{};
  std::array<void*, 2> layer_attention_sparse_trace{};
  void* layer_attention_kv_trace{};
  // Per-layer row stride/capacity of the optional KV capture. Keep legacy
  // receipts at 641; aligned chunks need up to 655. Not an online allocation.
  std::size_t layer_attention_kv_trace_rows{641};
  void* layer_attention_topk_trace{};
  std::array<void*, 2> layer_attention_o_lora_trace{};
  std::array<void*, 2> layer_attention_partial_trace{};
  void* layer_attention_compressor_pre_norm_trace{};
  void* layer_attention_compressor_norm_trace{};
  void* layer_attention_raw_mixes_trace{};
  void* layer_attention_mixes_trace{};
  void* layer_attention_pre_trace{};
  void* layer_ffn_pre_norm_trace{};
  void* layer_ffn_input_trace{};
  void* layer_ffn_raw_mixes_trace{};
  void* layer_ffn_mixes_trace{};
  void* layer_ffn_post_trace{};
  void* layer_ffn_comb_trace{};
  void* layer_routed_trace{};
  void* layer_shared_trace{};
  void* layer_expert_trace{};
  void* layer_expert_gate_trace{};
  void* layer_expert_up_trace{};
  void* layer_expert_activation_trace{};
  void* layer_route_ids_trace{};
  void* layer_route_weights_trace{};
  void* layer_hidden_trace{};
  void* layer_pre_mix_trace{};
  std::size_t layer_trace_count{};
};

[[nodiscard]] const ResidentKernelPluginV1& resident_plugin() noexcept;
[[nodiscard]] const RoutedExpertKernelPluginV1& routed_plugin() noexcept;

// Backend-private static-owner entry. Generic ModelRuntime and KernelPluginV1
// stay unchanged: a model-specific ExpertStore holds the actual Leases and
// calls this only after validating its immutable owner manifest. Ordinals are
// host values in strictly increasing token*6+slot order; route weights remain
// the original device FP32[capacity,6] bits. Success enqueues one FP32 partial
// per token, including an all-zero partial when route_count is zero.
struct RoutedOwnerSubsetLaunch final {
  const ResidentNodeDescriptorV1* descriptor{};
  const RoutedDomainDescriptorV1* domain{};
  const RoutedExpertBindingV1* routes{};
  const std::uint32_t* ordinals{};
  const std::uint32_t* expected_expert_ids{};  // host [route_count]
  std::size_t route_count{};
  std::size_t tokens{};
  std::uint32_t owner{};  // 0 owns [0,192), 1 owns [192,384)
  const void* hidden{};          // device BF16[capacity,5120]
  const void* route_weights{};   // device FP32[capacity,6]
  void* partial{};               // device FP32[capacity,5120]
  void* workspace{};
  std::size_t workspace_bytes{};
  void* stream{};
};

[[nodiscard]] KernelStatusV1 launch_routed_owner_subset(
    void* instance, const RoutedOwnerSubsetLaunch&) noexcept;

struct RoutedOwnerAddLaunch final {
  const void* rank1{};  // device FP32[tokens,5120]
  void* rank0{};        // device FP32[tokens,5120]
  std::size_t tokens{};
  void* stream{};
};

// Preserves the admitted single-node arithmetic: exactly one rank0 += rank1
// launch per token, even when rank1 is the explicit zero no-work partial.
// Any failed launch may already have enqueued CUDA work; callers must drain the
// stream before releasing Leases or reusing buffers.
[[nodiscard]] KernelStatusV1 add_routed_owner_partial(
    void* instance, const RoutedOwnerAddLaunch&) noexcept;

}  // namespace mirage::backends::deepseek_v41_ffn
