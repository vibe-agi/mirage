// DSpark drafter resident kernels, node contracts (module M3b). Included by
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

enum class DsparkKind : unsigned { none, window_append, attention };
DsparkKind dspark_kind(const char* kernel) noexcept {
  if (same(kernel, dspark_window_append_id)) return DsparkKind::window_append;
  if (same(kernel, dspark_attention_id)) return DsparkKind::attention;
  return DsparkKind::none;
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
