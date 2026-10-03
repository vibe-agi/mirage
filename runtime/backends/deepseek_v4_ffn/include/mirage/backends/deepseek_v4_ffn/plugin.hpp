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

// Optional model-private chunked prefill (prefill contract R). While `rows` is
// nonzero the caller has staged prompt positions position .. position + rows - 1
// in the buffers below and executes the state-only Plan prefix once
// (ModelSession::run_state_only_chunk(rows)) at `position`; every V4 Plugin node
// of that step then processes all rows through these buffers instead of its
// one-token ports: the attention side as one M-row launch
// (mirage_deepseek_v4_prefill_attention_node), the FFN row by row with the M = 1
// decode kernels, the layer output with the M-row hc_post. Row r of every buffer
// is position position + r. The caller owns the buffers and clears `rows`
// after the step; Plugins only read this struct.
struct PrefillChunkV1 final {
  std::uint32_t rows{};         // 0: inactive
  std::uint32_t capacity{};     // rows every buffer below holds
  std::uint64_t position{};     // first position of the chunk
  void* token_ids{};            // int64 [capacity]
  void* hidden{};               // bf16 [capacity][4][4096]: layer input, then output
  void* ffn_input{};            // bf16 [capacity][4096]
  void* residual{};             // bf16 [capacity][4][4096]
  void* post{};                 // fp32 [capacity][4]
  void* comb{};                 // fp32 [capacity][4][4]
  void* shared{};               // bf16 [capacity][4096]
  void* route_ids{};            // int32 [capacity][6]
  void* route_weights{};        // fp32 [capacity][6]
  void* routed{};               // [capacity][4096] in the Plan's routed dtype
  void* branch{};               // bf16 [capacity][4096]
  void* attention_workspace{};  // mirage_deepseek_v4_prefill_attention_workspace bytes
  std::size_t attention_workspace_bytes{};
  // bf16 [capacity][64][compressed rows]: per-query cuBLAS logits of the
  // pre-R-idx p16/p256 ratio-4 lists only (null otherwise).
  void* index_logits{};
  std::size_t index_logits_bytes{};
  // Scratch of the FFN seams' M-row twins (Router, routed, shared):
  // mirage_deepseek_v4_prefill_ffn_workspace(capacity) bytes (src/prefill_ffn.hpp).
  void* ffn_workspace{};
  std::size_t ffn_workspace_bytes{};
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
  // Optional TP2 exchange on a side stream: for each g < count an in-place
  // all-gather of fp32 buffer outputs[g] whose rank-r chunk is
  // [r * counts[g], (r + 1) * counts[g]); it uses a communicator of its own, so
  // it may run beside the all-reduces above.
  bool (*side_all_gather_fp32)(void*, void* const*, const std::size_t*,
                               std::size_t, void*) noexcept{};
  std::uint32_t tensor_parallel_rank{};
  std::uint32_t tensor_parallel_world{1};
  // Optional model-private shared-FFN overlap. shared_fork orders a side stream
  // after the main stream's current work and returns it; shared_join makes the
  // main stream wait for that side work. Joins are idempotent and no-ops
  // without a preceding fork. Generic ModelRuntime never interprets these.
  void* shared_overlap_opaque{};
  bool (*shared_fork)(void*, void* main_stream, void** side_stream) noexcept{};
  bool (*shared_join)(void*, void* main_stream) noexcept{};
  // Optional chunked prefill (see PrefillChunkV1). Generic ModelRuntime never
  // interprets it.
  const PrefillChunkV1* prefill_chunk{};
};

// True when the caller has a chunked-prefill step in flight.
[[nodiscard]] inline bool prefill_chunk_active(const ActivationInput& activation) noexcept {
  return activation.prefill_chunk != nullptr && activation.prefill_chunk->rows != 0;
}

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
  void* partial{};              // device [1,4096] in the descriptor's output dtype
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
// Chunked prefill (PrefillChunkV1): `rows` consecutive tokens, row r reading
// hidden / route_ids / route_weights and writing partial at r times their
// one-token sizes (device routes). Every row equals launch_tp_shard (B12X
// M = 1) of that row: the body is M4's decode-equivalent M-row routed FFN
// (src/prefill_ffn.hpp) on the staged chunk's ffn_workspace.
[[nodiscard]] KernelStatusV1 launch_tp_shard_rows(
    void* instance, const TpShardLaunch& first_row, std::size_t rows) noexcept;
[[nodiscard]] KernelStatusV1 add_owner_partial(
    void* instance, const void* rank1, void* rank0, void* stream) noexcept;

}  // namespace mirage::backends::deepseek_v4_ffn
