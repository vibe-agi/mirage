#include "layer3_bridge_runtime.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mirage::experiments::glm_moe_dsa::bridge_runtime {
namespace {

constexpr std::uint32_t layer_id = 3;
constexpr std::int64_t token_capacity = 1;
constexpr std::int64_t hidden_size = 6144;
constexpr std::int64_t routed_expert_count = 256;
constexpr std::int64_t routed_top_k = 8;
constexpr std::int64_t expert_intermediate_size = 2048;
constexpr std::size_t tensor_alignment = 256;
constexpr std::size_t routed_workspace_bytes = 12'582'912;
constexpr std::size_t shared_workspace_bytes = 16'896;

static_assert(sizeof(std::uint16_t) == 2);
static_assert(sizeof(std::int32_t) == 4);
static_assert(sizeof(float) == 4);

constexpr auto target_sm = "sm_121";
constexpr auto routed_quantization = "glm-moe-dsa-fp8-block128-e8m0-v1";
constexpr auto router_gate_kernel = "glm_moe_dsa.router_gate_fp32.v1";
constexpr auto router_topk_kernel =
    "glm_moe_dsa.router_sigmoid_noaux_topk.v1";
constexpr auto routed_expert_kernel = "glm_moe_dsa.fp8_routed_expert.v1";
constexpr auto shared_expert_kernel = "glm_moe_dsa.fp8_shared_expert.v1";

constexpr auto input_buffer = 0U;
constexpr auto router_logits_buffer = 1U;
constexpr auto route_ids_buffer = 2U;
constexpr auto route_weights_buffer = 3U;
constexpr auto routed_output_buffer = 4U;
constexpr auto final_output_buffer = 5U;

[[nodiscard]] candidate::BufferSpec matrix_buffer(
    std::string id, const candidate::BufferStorage storage,
    const ScalarType dtype, const std::int64_t rows, const std::int64_t columns,
    const std::size_t scalar_bytes, const std::size_t live_from,
    const std::size_t live_through) {
  return candidate::BufferSpec{
      std::move(id),
      storage,
      dtype,
      2,
      {rows, columns, 0, 0},
      {columns, 1, 0, 0},
      static_cast<std::size_t>(rows * columns) * scalar_bytes,
      tensor_alignment,
      live_from,
      live_through,
  };
}

[[nodiscard]] candidate::ResidentOperandSpec matrix_operand(
    std::string id, const std::size_t offset, const std::size_t bytes,
    const ScalarType dtype, const std::int64_t rows,
    const std::int64_t columns,
    const std::array<std::int64_t, 4>& strides) {
  return candidate::ResidentOperandSpec{
      std::move(id), offset, bytes, dtype, 2, {rows, columns, 0, 0}, strides};
}

[[nodiscard]] candidate::ResidentOperandSpec vector_operand(
    std::string id, const std::size_t offset, const std::size_t bytes,
    const ScalarType dtype, const std::int64_t extent) {
  return candidate::ResidentOperandSpec{
      std::move(id), offset, bytes, dtype, 1, {extent, 0, 0, 0},
      {1, 0, 0, 0}};
}

[[nodiscard]] candidate::NodeSpec node(
    std::string node_id, const candidate::NodeKind kind,
    std::string kernel_id, std::vector<std::size_t> dependencies,
    std::vector<std::size_t> inputs, std::vector<std::size_t> outputs,
    std::vector<std::size_t> resident_operands,
    const std::size_t workspace_bytes = 0) {
  const auto operation_id = node_id;
  return candidate::NodeSpec{
      std::move(node_id),
      kind,
      operation_id,
      std::move(kernel_id),
      std::move(dependencies),
      std::move(inputs),
      std::move(outputs),
      {},
      std::move(resident_operands),
      workspace_bytes,
      tensor_alignment,
  };
}

void require_bf16_vector(const candidate::BufferView& view,
                         const std::size_t payload_bytes,
                         const char* direction) {
  constexpr auto expected_bytes =
      static_cast<std::size_t>(token_capacity * hidden_size) * sizeof(std::uint16_t);
  if (payload_bytes != expected_bytes || view.device == nullptr ||
      view.bytes != expected_bytes || view.dtype != ScalarType::bf16 ||
      view.rank != 2 || view.shape[0] != token_capacity ||
      view.shape[1] != hidden_size || view.element_strides[0] != hidden_size ||
      view.element_strides[1] != 1) {
    throw std::invalid_argument(std::string("layer-3 Bridge ") + direction +
                                " differs from BF16 [1,6144]");
  }
}

void require_sha256(const std::string_view value) {
  if (value.size() != 64) {
    throw std::invalid_argument(
        "layer-3 Bridge fixture SHA-256 is malformed");
  }
  for (const auto character : value) {
    if (!((character >= '0' && character <= '9') ||
          (character >= 'a' && character <= 'f'))) {
      throw std::invalid_argument(
          "layer-3 Bridge fixture SHA-256 is malformed");
    }
  }
}

}  // namespace

candidate::ActivatedModel make_synthetic_layer3_bridge_model(
    candidate::ResidentImage resident, const ResidentOffsetsV1 offsets,
    const std::size_t max_sessions, const std::uint64_t max_positions) {
  candidate::PlanSpec plan;
  plan.target_sm = target_sm;
  plan.max_sessions = max_sessions;
  plan.max_positions = max_positions;
  plan.buffers = {
      matrix_buffer("activation.layer.3.ffn_input",
                    candidate::BufferStorage::input, ScalarType::bf16,
                    token_capacity, hidden_size, sizeof(std::uint16_t), 0, 3),
      matrix_buffer("activation.layer.3.router_logits",
                    candidate::BufferStorage::scratch, ScalarType::fp32,
                    token_capacity, routed_expert_count, sizeof(float), 0, 1),
      matrix_buffer("activation.layer.3.route_ids",
                    candidate::BufferStorage::scratch, ScalarType::int32,
                    token_capacity, routed_top_k, sizeof(std::int32_t), 1, 2),
      matrix_buffer("activation.layer.3.route_weights",
                    candidate::BufferStorage::scratch, ScalarType::fp32,
                    token_capacity, routed_top_k, sizeof(float), 1, 2),
      matrix_buffer("activation.layer.3.routed_output",
                    candidate::BufferStorage::scratch, ScalarType::bf16,
                    token_capacity, hidden_size, sizeof(std::uint16_t), 2, 3),
      matrix_buffer("activation.layer.3.ffn_output",
                    candidate::BufferStorage::output, ScalarType::bf16,
                    token_capacity, hidden_size, sizeof(std::uint16_t), 3, 4),
  };

  constexpr auto router_weight_bytes =
      static_cast<std::size_t>(routed_expert_count * hidden_size) *
      sizeof(std::uint16_t);
  constexpr auto correction_bias_bytes =
      static_cast<std::size_t>(routed_expert_count) * sizeof(float);
  constexpr auto gate_up_rows = expert_intermediate_size * 2;
  constexpr auto gate_up_weight_bytes =
      static_cast<std::size_t>(gate_up_rows * hidden_size);
  constexpr auto gate_up_scale_columns = (hidden_size + 511) / 512;
  constexpr auto gate_up_scale_bytes =
      static_cast<std::size_t>(gate_up_rows * gate_up_scale_columns) *
      sizeof(std::int32_t);
  constexpr auto down_weight_bytes =
      static_cast<std::size_t>(hidden_size * expert_intermediate_size);
  constexpr auto down_scale_columns =
      (expert_intermediate_size + 511) / 512;
  constexpr auto down_scale_bytes =
      static_cast<std::size_t>(hidden_size * down_scale_columns) *
      sizeof(std::int32_t);

  plan.resident_operands = {
      matrix_operand("resident.layer.3.router.weight", offsets.router_weight,
                     router_weight_bytes, ScalarType::bf16,
                     routed_expert_count, hidden_size,
                     {hidden_size, 1, 0, 0}),
      vector_operand("resident.layer.3.router.correction_bias",
                     offsets.router_correction_bias, correction_bias_bytes,
                     ScalarType::fp32, routed_expert_count),
      matrix_operand("resident.layer.3.shared.gate_up.weight",
                     offsets.shared_gate_up_weight, gate_up_weight_bytes,
                     ScalarType::fp8_e4m3, gate_up_rows, hidden_size,
                     {hidden_size, 1, 0, 0}),
      matrix_operand("resident.layer.3.shared.gate_up.inverse_scale",
                     offsets.shared_gate_up_inverse_scale, gate_up_scale_bytes,
                     ScalarType::int32, gate_up_rows, gate_up_scale_columns,
                     {1, gate_up_rows, 0, 0}),
      matrix_operand("resident.layer.3.shared.down.weight",
                     offsets.shared_down_weight, down_weight_bytes,
                     ScalarType::fp8_e4m3, hidden_size,
                     expert_intermediate_size,
                     {expert_intermediate_size, 1, 0, 0}),
      matrix_operand("resident.layer.3.shared.down.inverse_scale",
                     offsets.shared_down_inverse_scale, down_scale_bytes,
                     ScalarType::int32, hidden_size, down_scale_columns,
                     {1, hidden_size, 0, 0}),
  };

  plan.nodes = {
      node("layer.3.router_gate", candidate::NodeKind::resident,
           router_gate_kernel, {}, {input_buffer}, {router_logits_buffer}, {0}),
      node("layer.3.router_topk", candidate::NodeKind::router,
           router_topk_kernel, {0}, {router_logits_buffer},
           {route_ids_buffer, route_weights_buffer}, {1}),
      node("layer.3.routed_expert", candidate::NodeKind::routed_expert,
           routed_expert_kernel, {1},
           {input_buffer, route_ids_buffer, route_weights_buffer},
           {routed_output_buffer}, {}, routed_workspace_bytes),
      node("layer.3.shared_expert", candidate::NodeKind::resident,
           shared_expert_kernel, {2}, {input_buffer, routed_output_buffer},
           {final_output_buffer}, {2, 3, 4, 5}, shared_workspace_bytes),
  };
  plan.routed_domains = {candidate::RoutedDomainSpec{
      "layer.3.routed",
      layer_id,
      1,
      2,
      route_ids_buffer,
      route_weights_buffer,
      0,
      static_cast<std::uint32_t>(routed_expert_count),
      static_cast<std::size_t>(routed_top_k),
      routed_expert_kernel,
      routed_quantization,
      0,
  }};
  plan.output_buffers.push_back(final_output_buffer);
  return candidate::ActivatedModel{std::move(plan), std::move(resident)};
}

std::unique_ptr<candidate::ModelRuntime> activate_synthetic_layer3_bridge(
    SyntheticActivationV1 activation, KernelRegistry& kernels) {
  std::vector<std::shared_ptr<candidate::ExpertStorePort>> stores;
  stores.push_back(std::move(activation.expert_store));
  auto model = make_synthetic_layer3_bridge_model(
      std::move(activation.resident), activation.resident_offsets,
      activation.max_sessions, activation.max_positions);
  return candidate::ModelRuntime::activate(
      std::move(model), kernels, std::move(activation.platform),
      std::move(stores));
}

void inject_ffn_input(candidate::ModelSession& session,
                      const ContentAddressedFfnInputV1 fixture,
                      FixtureTransferPort& transfer) {
  if (session.input_count() != 1) {
    throw std::invalid_argument("layer-3 Bridge input count differs");
  }
  const auto view = session.input(0);
  require_bf16_vector(view, fixture.bf16_payload.size(), "input");
  require_sha256(fixture.sha256);
  transfer.upload_verified(view, fixture.bf16_payload, fixture.sha256);
}

void read_ffn_output(candidate::ModelSession& session,
                     const std::span<std::byte> bf16_payload,
                     FixtureTransferPort& transfer) {
  if (session.output_count() != 1) {
    throw std::invalid_argument("layer-3 Bridge output count differs");
  }
  const auto view = session.output(0);
  require_bf16_vector(view, bf16_payload.size(), "output");
  transfer.download(view, bf16_payload);
}

}  // namespace mirage::experiments::glm_moe_dsa::bridge_runtime
