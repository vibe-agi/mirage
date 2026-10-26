#pragma once
#include <optional>

#include "mirage/kernel_plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/attention_profile.hpp"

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

class EngramRowService;  // engram_rows.hpp (module V9)

// V2 coupled drafts (MIRAGE_V41_DSPARK_COUPLED=1; docs/plans/deepseek-v41-dspark-
// drafter.md §5.7): the sampling of the DSpark draft step being run. The serve's
// drafter bridge writes it on the serve thread right before DsparkDrafter::
// draft_step and resets it to greedy right after (draft steps are strictly
// serialized with every other launch of the rank); the drafter's markov.i
// launches read it on that thread. mode 0: the greedy argmax chain (unchanged);
// 1: each Markov step draws with the target's sampler definition (temperature,
// top-p, top-k, Philox keyed by `seed` at the draft's absolute position).
struct DsparkSampling final {
  std::uint32_t mode{0};
  float temperature{0.0F};
  float top_p{1.0F};
  std::uint32_t top_k{0};
  std::uint64_t seed{0};
};

// D2 shared head (world 4, MIRAGE_V41_HEAD_SHARED, default 1): this rank's vocab
// quarter of the checkpoint's BF16 head (bf16 [32320][5120], device memory: the
// DSpark drafter's M12 view, kept alive by `owner`). Set by the serve after the
// drafter is bound, before the first step. When set, the target's one-row decode
// head runs mirage_v41_lm_head_bf16 over it (the in-house gemvx order, FP32
// accumulation of the official products) instead of cuBLAS on the FP32 widening,
// and the verify span head runs the same kernel per row, so every span row's
// logits equal the decode step's by construction. Null quarter: cuBLAS (unchanged).
struct SharedHead final {
  const void* bf16_quarter{};
  std::shared_ptr<const void> owner;
};

struct ActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
  std::array<EngramTableInput, 2> engram_tables{};
  // TP2 rank 0: the Engram row service over engram_tables (required there).
  // The engram.hash node submits each step's tokens (CPU hashes; the reads
  // overlap layer 0) and writes state.engram.token_cache (the look-back
  // store); the Engram nodes fill() their staging from it. No GPU hash runs
  // in TP2. Owned by the caller, which may share it (prefill).
  std::shared_ptr<EngramRowService> engram_rows{};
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
  // Rank-local TP execution (tensor_parallel_world == 2 or 4, design D1 and
  // docs/plans/deepseek-v41-tp4-dspark.md section 3): this process is rank
  // `tensor_parallel_rank` of the official world_size layout and runs only its
  // column/row shards; the hooks below are the official collectives, enqueued
  // on the launch stream (every rank calls them in the same order). At world 4
  // the reductions are R4 (rank-ordered fold, one rounding per add in the
  // reduced dtype; at world 2 that is today's a + b). Generic ModelRuntime
  // never interprets them. Rank-local execution admits one token per launch and
  // no diagnostic traces.
  // all_gather_fp32(opaque, input, output, count, stream): output receives
  // world*count floats, rank r's `count` at r*count; in place when
  // input == output + rank*count.
  void* tensor_parallel_opaque{};
  bool (*all_reduce_bf16)(void*, const void*, void*, std::size_t,
                          void*) noexcept{};
  bool (*all_reduce_fp32)(void*, const void*, void*, std::size_t,
                          void*) noexcept{};
  bool (*all_gather_fp32)(void*, const void*, void*, std::size_t,
                          void*) noexcept{};
  std::uint32_t tensor_parallel_rank{};
  std::uint32_t tensor_parallel_world{1};
  // Optional (MIRAGE_V41_SHARED_SPLIT=1): in-place all-gathers on a side
  // communicator, outputs[i] receiving 2*counts[i] floats with this rank's
  // half at rank*counts[i], as one group on the launch stream. When present,
  // a one-token shared Expert computes only this rank's column halves of
  // gate/up and down and gathers the rest (same bits as the replicated one).
  bool (*side_gather_fp32)(void*, void* const*, const std::size_t*, std::size_t,
                           void*) noexcept{};
  // Host policy only; unset keeps the legacy environment selection.
  std::optional<bool> lookahead_enabled;
  bool use_lookahead(bool legacy_environment) const noexcept {
    return lookahead_enabled.value_or(legacy_environment);
  }
  V41AttentionProfile attention_profile{V41AttentionProfile::september_v1};
  // V2 coupled drafts (DsparkSampling above): shared with the serve (null: every
  // Markov step is greedy). The coupled exchange's scratch exists only in an
  // instance created with MIRAGE_V41_DSPARK_COUPLED=1; a sampled draw without it
  // fails the launch (fail closed).
  std::shared_ptr<DsparkSampling> dspark_sampling;
  // D2 shared head (above); null or an empty quarter: the cuBLAS decode head.
  std::shared_ptr<SharedHead> shared_head;
};

// Official ParallelEmbedding / ParallelHead vocabulary part per TP rank
// (129,280 / world: 64,640 at world 2, 32,320 at world 4) and the EP2
// routed-Expert ownership [192 * rank, 192 * rank + 192).
inline constexpr std::uint64_t vocab_size = 129'280;
[[nodiscard]] constexpr std::uint64_t tp_vocab_part(std::uint32_t world) noexcept {
  return vocab_size / world;
}
inline constexpr std::uint64_t tp2_vocab_half = tp_vocab_part(2);
inline constexpr std::uint32_t ep2_experts_per_rank = 192;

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

// Decode lookahead Router (MIRAGE_V41_LOOKAHEAD=1 at activation; otherwise
// always false). After a one-token Router launch of layer L at (session_id,
// position), the Routers of layers L+1 and L+2 rank L's Router input on a side
// stream: speculative only, the real Router's outputs are unchanged.
// out[0..5]: layer L+1's top-6 ids in selection order; out[6..11]: L+2's; -1
// where not computed (past the last layer, or before a layer's first Router
// launch). Polls the side stream for at most wait_us; false when off, for
// another launch, or not ready in time. Valid after the stream sync that
// precedes L's routed node.
[[nodiscard]] bool lookahead_ids(const ActivationInput* activation, std::uint64_t session_id,
                                 std::uint64_t position, std::uint32_t layer,
                                 std::int32_t* out, std::uint32_t wait_us) noexcept;

}  // namespace mirage::backends::deepseek_v41_ffn
