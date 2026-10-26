// DSpark drafter resident kernels, node contracts (module M3b: the window append
// and block attention of M3b-attn, the five glue nodes of M3b-glue). Included by
// plugin.cpp inside its anonymous namespace, before validate_resident; the
// launches are in plugin_dspark_launch_v41.inc. Contracts:
// src/mirage/adapters/deepseek_v41_dspark_plan.py (kernel_contracts), design
// docs/plans/deepseek-v41-dspark-drafter.md sections 1-2 and 8 (M3a).
//
// The drafter rank Plan runs one draft step per launch: ResidentLaunchV1::
// position is the anchor P (the last committed position) and ::tokens is E, the
// valid rows of the window input (1..128); every other node takes its row
// count (B = 5) from its buffer shapes. Neither node is gated by the target's
// supported_capacity / one-token rules, so validate_resident, create_resident
// and launch_resident dispatch them before those checks.

constexpr char dspark_window_append_id[] = "deepseek_v41.dspark_window_append.v1";
constexpr char dspark_attention_id[] = "deepseek_v41.dspark_attention.tp4_local.v1";
constexpr std::size_t dspark_window = MIRAGE_V41_DSPARK_WINDOW;   // ring slots per layer
constexpr std::size_t dspark_block = MIRAGE_V41_DSPARK_BLOCK;     // draft rows per step
constexpr std::size_t dspark_head_dim = MIRAGE_V41_DSPARK_HEAD_DIM;
constexpr std::size_t dspark_stages = 3;                          // drafter layers 40..42
constexpr int dspark_first_layer = 40;
// The Plan's explicit workspace (deepseek_v41_dspark_workspace_bytes): the window
// update's act_quant rows + FP32 kv rows formula (used here for the E4M3 rows,
// their scales and one BF16 kv row buffer), and the target's rank-local attention
// workspace for the block attention (4 MiB cuBLAS + the 5-row buffers below).
constexpr std::size_t dspark_window_append_workspace =
    small_blas_workspace + dspark_window * (hidden + hidden / 32 * 4) +
    dspark_stages * dspark_window * dspark_head_dim * 4;
constexpr std::size_t dspark_attention_workspace = local_attention_workspace;
static_assert(dspark_window_append_workspace == 5'718'016);
static_assert(dspark_attention_workspace == 8U * 1024U * 1024U);

// M3b-glue (cuda/dspark_glue_v41.cu, include/.../dspark_glue_v41.h): the five small
// drafter nodes; their contracts follow below (validate_dspark_glue).
constexpr char dspark_embedding_id[] = MIRAGE_V41_DSPARK_EMBEDDING_KERNEL_ID;
constexpr char dspark_main_proj_id[] = MIRAGE_V41_DSPARK_MAIN_PROJ_KERNEL_ID;
constexpr char dspark_router_id[] = MIRAGE_V41_DSPARK_ROUTER_KERNEL_ID;
constexpr char dspark_markov_id[] = MIRAGE_V41_DSPARK_MARKOV_KERNEL_ID;
constexpr char dspark_confidence_id[] = MIRAGE_V41_DSPARK_CONFIDENCE_KERNEL_ID;
constexpr char dspark_lm_head_id[] = MIRAGE_V41_DSPARK_LM_HEAD_KERNEL_ID;  // M12
constexpr char dspark_lm_head_fp8_id[] = MIRAGE_V41_DSPARK_LM_HEAD_FP8_KERNEL_ID;  // D4 (H8)

enum class DsparkKind : unsigned {
  none, window_append, attention, embedding, main_proj, router, markov, confidence, lm_head, lm_head_fp8
};
DsparkKind dspark_kind(const char* kernel) noexcept {
  if (same(kernel, dspark_window_append_id)) return DsparkKind::window_append;
  if (same(kernel, dspark_attention_id)) return DsparkKind::attention;
  if (same(kernel, dspark_embedding_id)) return DsparkKind::embedding;
  if (same(kernel, dspark_main_proj_id)) return DsparkKind::main_proj;
  if (same(kernel, dspark_router_id)) return DsparkKind::router;
  if (same(kernel, dspark_markov_id)) return DsparkKind::markov;
  if (same(kernel, dspark_confidence_id)) return DsparkKind::confidence;
  if (same(kernel, dspark_lm_head_id)) return DsparkKind::lm_head;
  if (same(kernel, dspark_lm_head_fp8_id)) return DsparkKind::lm_head_fp8;
  return DsparkKind::none;
}
bool dspark_glue(DsparkKind kind) noexcept {
  return kind == DsparkKind::embedding || kind == DsparkKind::main_proj || kind == DsparkKind::router ||
         kind == DsparkKind::markov || kind == DsparkKind::confidence || kind == DsparkKind::lm_head ||
         kind == DsparkKind::lm_head_fp8;
}
// The number of this rank's split views per node kind (create_resident's rank_views):
// attention 7 (the target's TP4 shards), embedding 1 (the vocab quarter), main_proj 2
// (output rows + their scales), markov 1 (the head's vocab quarter), lm_head 1 (M12: the
// drafter's BF16 vocab quarter), lm_head_fp8 3 (D4: that BF16 quarter, held for the target's
// shared head, + the FP8 values and UE8M0 scales the drafter's head reads); the rest replicated.
std::size_t dspark_split_views(DsparkKind kind) noexcept {
  switch (kind) {
    case DsparkKind::attention: return 7;
    case DsparkKind::main_proj: return 2;
    case DsparkKind::lm_head_fp8: return 3;
    case DsparkKind::embedding: case DsparkKind::markov: case DsparkKind::lm_head: return 1;
    default: return 0;
  }
}

// ---- M3b-glue node contracts -------------------------------------------------------------
constexpr std::int64_t dspark_vocab = MIRAGE_V41_DSPARK_VOCAB;            // 129,280
constexpr std::int64_t dspark_vocab_part = MIRAGE_V41_DSPARK_VOCAB_PART;  // 32,320
constexpr std::int64_t dspark_main_width = MIRAGE_V41_DSPARK_MAIN_WIDTH;  // 15,360
constexpr std::int64_t dspark_main_rows = static_cast<std::int64_t>(hidden) / 4;  // 1,280 output rows per rank
constexpr std::int64_t dspark_experts = MIRAGE_V41_DSPARK_EXPERTS;        // 128
constexpr std::int64_t dspark_topk = MIRAGE_V41_DSPARK_TOPK;              // 3
constexpr std::int64_t dspark_markov_rank = MIRAGE_V41_DSPARK_MARKOV_RANK;  // 256
constexpr std::size_t dspark_embedding_workspace = MIRAGE_V41_DSPARK_EMBEDDING_WORKSPACE_BYTES;
constexpr std::size_t dspark_main_proj_workspace = MIRAGE_V41_DSPARK_MAIN_PROJ_WORKSPACE_BYTES;
constexpr std::size_t dspark_router_workspace = MIRAGE_V41_DSPARK_ROUTER_WORKSPACE_BYTES;
constexpr std::size_t dspark_markov_workspace = MIRAGE_V41_DSPARK_MARKOV_WORKSPACE_BYTES;
constexpr std::size_t dspark_confidence_workspace = MIRAGE_V41_DSPARK_CONFIDENCE_WORKSPACE_BYTES;
constexpr std::size_t dspark_lm_head_workspace = MIRAGE_V41_DSPARK_LM_HEAD_WORKSPACE_BYTES;
constexpr std::size_t dspark_lm_head_fp8_workspace = MIRAGE_V41_DSPARK_LM_HEAD_FP8_WORKSPACE_BYTES;
// main_proj workspace layout (256-byte regions): FP8 rows, UE8M0 scale bytes, the gather.
constexpr std::size_t dspark_main_fp8_bytes = dspark_window * static_cast<std::size_t>(dspark_main_width);
constexpr std::size_t dspark_main_scale_bytes = dspark_window * static_cast<std::size_t>(dspark_main_width / 32);
constexpr std::size_t dspark_main_gather_offset = dspark_main_fp8_bytes + dspark_main_scale_bytes;
static_assert(dspark_main_fp8_bytes % 256 == 0 && dspark_main_gather_offset % 256 == 0);
static_assert(dspark_main_gather_offset + 4U * dspark_window * static_cast<std::size_t>(dspark_main_rows) * 2U ==
              dspark_main_proj_workspace);
static_assert(dspark_main_proj_workspace == 3'338'240U);
// Markov workspace: the block partials at 0, the 4 x 8 B gather slots at 4,096.
constexpr std::size_t dspark_markov_pairs_offset = MIRAGE_V41_DSPARK_MARKOV_PAIRS_OFFSET;
static_assert(MIRAGE_V41_DSPARK_MARKOV_BLOCKS * 8U <= dspark_markov_pairs_offset);
static_assert(dspark_markov_pairs_offset + 4U * 8U <= dspark_markov_workspace && dspark_markov_workspace == 4'352U);

// V2 coupled drafts (MIRAGE_V41_DSPARK_COUPLED=1): one instance-owned scratch for the
// M7b candidate exchange of a sampled Markov step (the Plan's 4,352-byte workspace is
// pinned, so it is not used for this). 256-byte regions: the M7b logits buffer (the
// 2 x 4-float local-argmax header at 0, this rank's biased quarter at float 64), the
// five steps' device SamplerParams, the SamplerDecision, the owner-scan slots (4 x 8 B,
// in-place gather), the exchange blocks (4 x tp_block_bytes, in-place gather) and the
// sampler's TP workspace. One per instance is enough: draft steps are serialized on the
// serve thread and a step's markov.0..4 run in stream order.
bool dspark_coupled_enabled() noexcept {
  const char* value = std::getenv("MIRAGE_V41_DSPARK_COUPLED");
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}
constexpr int dspark_coupled_shard_offset = 64;  // floats; >= the 8-float header
struct DsparkCoupledLayout final {
  std::size_t params{}, decision{}, slots{}, blocks{}, workspace{}, total{};
  std::size_t block_bytes{};
};
constexpr std::size_t dspark_align256(std::size_t value) noexcept { return (value + 255U) & ~std::size_t{255}; }
DsparkCoupledLayout dspark_coupled_layout() noexcept {
  DsparkCoupledLayout layout;
  layout.block_bytes = mirage_deepseek_v4_sampler_tp_block_bytes(4);
  std::size_t at = dspark_align256((dspark_coupled_shard_offset + static_cast<std::size_t>(dspark_vocab_part)) * 4U);
  layout.params = at;
  at += dspark_align256(dspark_block * sizeof(mirage::backends::deepseek_v4_ffn::SamplerParams));
  layout.decision = at;
  at += dspark_align256(sizeof(mirage::backends::deepseek_v4_ffn::SamplerDecision));
  layout.slots = at;
  at += dspark_align256(4U * 8U);
  layout.blocks = at;
  at += dspark_align256(4U * layout.block_bytes);
  layout.workspace = at;
  at += dspark_align256(mirage_deepseek_v4_sampler_tp_workspace_bytes(static_cast<int>(dspark_vocab_part)));
  layout.total = at;
  return layout;
}

// markov.{i} -> i in [0, 5), else -1 (the step selects the logits row).
int dspark_markov_step(const char* operation_id) noexcept {
  if (operation_id == nullptr) return -1;
  const std::string_view value(operation_id);
  constexpr std::string_view prefix = "markov.";
  if (!value.starts_with(prefix) || value.size() != prefix.size() + 1) return -1;
  int result{-1};
  const auto digits = value.substr(prefix.size());
  const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), result);
  return parsed.ec == std::errc{} && result >= 0 && result < static_cast<int>(dspark_block) ? result : -1;
}

// The five glue nodes against kernel_contracts(): exact dtypes / shapes, no mutable
// state, pinned workspace; every operand 4 KiB aligned.
bool validate_dspark_glue(const ResidentNodeDescriptorV1* node, DsparkKind kind,
                          const char** reason) noexcept {
  if (node == nullptr || node->operation_id == nullptr || *node->operation_id == '\0' ||
      !same(node->target_sm, "sm_121") || node->workspace_alignment != 256 || node->inputs == nullptr ||
      node->outputs == nullptr || node->mutable_state_count != 0)
    return reject(reason, "DeepSeek dspark glue resident identity differs");
  const auto counts = [&](std::size_t inputs, std::size_t outputs, std::size_t operands, std::size_t workspace) {
    return node->input_count == inputs && node->output_count == outputs &&
           node->resident_operand_count == operands && (operands == 0 || node->resident_operands != nullptr) &&
           node->workspace_bytes == workspace;
  };
  const auto sz = [](std::int64_t value) { return static_cast<std::size_t>(value); };
  const auto* in = node->inputs;
  const auto* out = node->outputs;
  const auto* op = node->resident_operands;
  const auto h = static_cast<std::int64_t>(hidden);
  const auto rows = static_cast<std::int64_t>(dspark_block);
  const auto w = static_cast<std::int64_t>(dspark_window);
  switch (kind) {
    case DsparkKind::embedding:
      if (!counts(1, 2, 1, dspark_embedding_workspace) || !vector(in[0], ScalarType::int64, 8, 1) ||
          !tensor3(out[0], ScalarType::bf16, sz(rows * 4 * h * 2), rows, 4, h) ||
          !matrix(out[1], ScalarType::fp32, sz(rows * 4 * 4), rows, 4) ||
          !matrix(op[0], ScalarType::bf16, sz(dspark_vocab_part * h * 2), dspark_vocab_part, h))
        return reject(reason, "DeepSeek dspark embedding contract differs");
      break;
    case DsparkKind::main_proj:
      if (!counts(1, 1, 3, dspark_main_proj_workspace) ||
          !matrix(in[0], ScalarType::bf16, sz(w * dspark_main_width * 2), w, dspark_main_width) ||
          !matrix(out[0], ScalarType::bf16, sz(w * h * 2), w, h) ||
          !matrix(op[0], ScalarType::fp8_e4m3, sz(dspark_main_rows * dspark_main_width), dspark_main_rows,
                  dspark_main_width) ||
          !matrix(op[1], ScalarType::uint8, sz(dspark_main_rows / 32 * (dspark_main_width / 32)),
                  dspark_main_rows / 32, dspark_main_width / 32) ||
          !vector(op[2], ScalarType::bf16, sz(h * 2), h))
        return reject(reason, "DeepSeek dspark main_proj contract differs");
      break;
    case DsparkKind::router:
      if (!counts(1, 2, 2, dspark_router_workspace) || !matrix(in[0], ScalarType::bf16, sz(rows * h * 2), rows, h) ||
          !matrix(out[0], ScalarType::int32, sz(rows * dspark_topk * 4), rows, dspark_topk) ||
          !matrix(out[1], ScalarType::fp32, sz(rows * dspark_topk * 4), rows, dspark_topk) ||
          !matrix(op[0], ScalarType::bf16, sz(dspark_experts * h * 2), dspark_experts, h) ||
          !vector(op[1], ScalarType::fp32, sz(dspark_experts * 4), dspark_experts))
        return reject(reason, "DeepSeek dspark router top-3 contract differs");
      break;
    case DsparkKind::markov:
      if (dspark_markov_step(node->operation_id) < 0 || !counts(2, 2, 2, dspark_markov_workspace) ||
          !matrix(in[0], ScalarType::fp32, sz(rows * dspark_vocab * 4), rows, dspark_vocab) ||
          !vector(in[1], ScalarType::int64, 8, 1) || !vector(out[0], ScalarType::int64, 8, 1) ||
          !matrix(out[1], ScalarType::bf16, sz(dspark_markov_rank * 2), 1, dspark_markov_rank) ||
          !matrix(op[0], ScalarType::bf16, sz(dspark_vocab * dspark_markov_rank * 2), dspark_vocab,
                  dspark_markov_rank) ||
          !matrix(op[1], ScalarType::bf16, sz(dspark_vocab_part * dspark_markov_rank * 2), dspark_vocab_part,
                  dspark_markov_rank))
        return reject(reason, "DeepSeek dspark markov step contract differs");
      break;
    case DsparkKind::lm_head:
      // M12: BF16 head input rows [5, 5120] -> FP32 logits [5, 129280] (this rank's quarter of
      // each row written), the drafter's own BF16 vocab quarter [32320, 5120].
      if (!same(node->operation_id, "lm_head") || !counts(1, 1, 1, dspark_lm_head_workspace) ||
          !matrix(in[0], ScalarType::bf16, sz(rows * h * 2), rows, h) ||
          !matrix(out[0], ScalarType::fp32, sz(rows * dspark_vocab * 4), rows, dspark_vocab) ||
          !matrix(op[0], ScalarType::bf16, sz(dspark_vocab_part * h * 2), dspark_vocab_part, h))
        return reject(reason, "DeepSeek dspark lm_head contract differs");
      break;
    case DsparkKind::lm_head_fp8:
      // D4 (H8): the same rows and logits from the drafter's FP8 vocab quarter: op[1] E4M3
      // [32320, 5120], op[2] UE8M0 32 x 32 block scales [1010, 160]. op[0] is the BF16 quarter
      // [32320, 5120] the target's decode/span heads read (D2 shared head): the drafter runtime
      // holds it as this node's operand and exports it; this kernel never reads it.
      if (!same(node->operation_id, "lm_head") || !counts(1, 1, 3, dspark_lm_head_fp8_workspace) ||
          !matrix(in[0], ScalarType::bf16, sz(rows * h * 2), rows, h) ||
          !matrix(out[0], ScalarType::fp32, sz(rows * dspark_vocab * 4), rows, dspark_vocab) ||
          !matrix(op[0], ScalarType::bf16, sz(dspark_vocab_part * h * 2), dspark_vocab_part, h) ||
          !matrix(op[1], ScalarType::fp8_e4m3, sz(dspark_vocab_part * h), dspark_vocab_part, h) ||
          !matrix(op[2], ScalarType::uint8, sz(dspark_vocab_part / 32 * (h / 32)), dspark_vocab_part / 32, h / 32))
        return reject(reason, "DeepSeek dspark lm_head_fp8 contract differs");
      break;
    case DsparkKind::confidence: {
      bool ok = counts(2 + 2 * dspark_block, 2, 1, dspark_confidence_workspace) &&
                tensor3(in[0], ScalarType::bf16, sz(rows * 4 * h * 2), rows, 4, h) &&
                matrix(in[1], ScalarType::fp32, sz(rows * 4 * 4), rows, 4) &&
                vector(out[0], ScalarType::int64, sz(rows * 8), rows) &&
                vector(out[1], ScalarType::fp32, sz(rows * 4), rows) &&
                matrix(op[0], ScalarType::bf16, sz((h + dspark_markov_rank) * 2), 1, h + dspark_markov_rank);
      for (std::size_t i = 0; ok && i < dspark_block; ++i)
        ok = matrix(in[2 + i], ScalarType::bf16, sz(dspark_markov_rank * 2), 1, dspark_markov_rank) &&
             vector(in[2 + dspark_block + i], ScalarType::int64, 8, 1);
      if (!ok) return reject(reason, "DeepSeek dspark confidence contract differs");
      break;
    }
    default:
      return reject(reason, "DeepSeek dspark kernel id differs");
  }
  for (std::size_t index = 0; index < node->resident_operand_count; ++index)
    if (!aligned_operand(node->resident_operands[index]))
      return reject(reason, "DeepSeek dspark resident extent differs");
  return true;
}

// The drafter layer id of "layer.{40..42}.attention" (0-based stage + 40), or -1.
int dspark_attention_layer(const ResidentNodeDescriptorV1& node) noexcept {
  if (node.operation_id == nullptr) return -1;
  const std::string_view value(node.operation_id);
  constexpr std::string_view prefix = "layer.";
  constexpr std::string_view suffix = ".attention";
  if (!value.starts_with(prefix) || !value.ends_with(suffix)) return -1;
  const auto digits = value.substr(prefix.size(), value.size() - prefix.size() - suffix.size());
  int result{-1};
  const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), result);
  return parsed.ec == std::errc{} && parsed.ptr == digits.data() + digits.size() &&
                 result >= dspark_first_layer &&
                 result < dspark_first_layer + static_cast<int>(dspark_stages)
             ? result
             : -1;
}

bool dspark_ring(const RuntimeTensorDescriptorV1& view) noexcept {
  return matrix(view, ScalarType::bf16, dspark_window * dspark_head_dim * 2,
                static_cast<std::int64_t>(dspark_window), static_cast<std::int64_t>(dspark_head_dim));
}
bool dspark_slot_map(const RuntimeTensorDescriptorV1& view) noexcept {
  return vector(view, ScalarType::int64, dspark_window * 8, static_cast<std::int64_t>(dspark_window));
}

bool validate_dspark(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node != nullptr && dspark_glue(dspark_kind(node->kernel_id)))
    return validate_dspark_glue(node, dspark_kind(node->kernel_id), reason);
  if (node == nullptr || node->operation_id == nullptr || *node->operation_id == '\0' ||
      !same(node->target_sm, "sm_121") || node->workspace_alignment != 256 ||
      node->inputs == nullptr || node->mutable_state == nullptr ||
      node->resident_operands == nullptr) {
    return reject(reason, "DeepSeek dspark resident identity differs");
  }
  const auto kind = dspark_kind(node->kernel_id);
  const auto* value = node->resident_operands;
  if (kind == DsparkKind::window_append) {
    // main_x [128, 5120] -> the three rings + the slot map; no outputs; per stage
    // wkv (+ scale) and kv_norm, replicated.
    if (!same(node->operation_id, "window.append") ||
        node->workspace_bytes != dspark_window_append_workspace || node->input_count != 1 ||
        node->output_count != 0 || node->mutable_state_count != dspark_stages + 1 ||
        node->resident_operand_count != 3 * dspark_stages ||
        !matrix(node->inputs[0], ScalarType::bf16, dspark_window * hidden * 2,
                static_cast<std::int64_t>(dspark_window), static_cast<std::int64_t>(hidden)) ||
        !dspark_slot_map(node->mutable_state[dspark_stages])) {
      return reject(reason, "DeepSeek dspark window append ports differ");
    }
    for (std::size_t stage = 0; stage < dspark_stages; ++stage) {
      if (!dspark_ring(node->mutable_state[stage]) ||
          !matrix(value[3 * stage], ScalarType::fp8_e4m3, 512 * hidden, 512,
                  static_cast<std::int64_t>(hidden)) ||
          !matrix(value[3 * stage + 1], ScalarType::uint8, 16 * 160, 16, 160) ||
          !vector(value[3 * stage + 2], ScalarType::bf16, 512 * 2, 512)) {
        return reject(reason, "DeepSeek dspark window append operands differ");
      }
    }
    return true;
  }
  if (kind == DsparkKind::attention) {
    // The target's TP4 window-attention node (17 operands, same order, this rank's
    // 16 heads / 2 o-groups / wo_b K slice) over 5 block rows, reading one ring and
    // the slot map.
    const auto rows = static_cast<std::int64_t>(dspark_block);
    if (dspark_attention_layer(*node) < 0 || node->workspace_bytes != dspark_attention_workspace ||
        node->input_count != 2 || node->output_count != 2 || node->outputs == nullptr ||
        node->mutable_state_count != 2 || node->resident_operand_count != 17 ||
        !tensor3(node->inputs[0], ScalarType::bf16, dspark_block * 4 * hidden * 2, rows, 4,
                 static_cast<std::int64_t>(hidden)) ||
        !matrix(node->inputs[1], ScalarType::fp32, dspark_block * 4 * 4, rows, 4) ||
        !tensor3(node->outputs[0], ScalarType::bf16, dspark_block * 4 * hidden * 2, rows, 4,
                 static_cast<std::int64_t>(hidden)) ||
        !matrix(node->outputs[1], ScalarType::fp32, dspark_block * 4 * 4, rows, 4) ||
        !dspark_ring(node->mutable_state[0]) || !dspark_slot_map(node->mutable_state[1])) {
      return reject(reason, "DeepSeek dspark attention ports differ");
    }
    if (!matrix(value[0], ScalarType::fp32, 24 * 20480 * 4, 24, 20480) ||
        !vector(value[1], ScalarType::fp32, 3 * 4, 3) ||
        !vector(value[2], ScalarType::fp32, 24 * 4, 24) ||
        !vector(value[3], ScalarType::bf16, hidden * 2, hidden) ||
        !matrix(value[4], ScalarType::fp8_e4m3, 1280 * hidden, 1280, hidden) ||
        !matrix(value[5], ScalarType::uint8, 40 * 160, 40, 160) ||
        !vector(value[6], ScalarType::bf16, 1280 * 2, 1280) ||
        !local_attention_operands(value, false, false, false, false, 0, tp_shard(4))) {
      return reject(reason, "DeepSeek dspark attention operands differ");
    }
    return true;
  }
  return reject(reason, "DeepSeek dspark kernel id differs");
}
