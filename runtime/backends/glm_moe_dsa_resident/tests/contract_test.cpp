#include "mirage/backends/glm_moe_dsa_resident/contract.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace backend = mirage::backends::glm_moe_dsa_resident;
using mirage::ResidentLaunchV1;
using mirage::ResidentNodeDescriptorV1;
using mirage::ResidentOperandDescriptorV1;
using mirage::RuntimeTensorDescriptorV1;
using mirage::ScalarType;

namespace {

void require(const bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

RuntimeTensorDescriptorV1 tensor(const char* id, const ScalarType dtype,
                                 const std::int64_t columns,
                                 const std::size_t element_bytes) {
  return {id,
          static_cast<std::size_t>(columns) * element_bytes,
          dtype,
          2,
          {1, columns, 0, 0},
          {columns, 1, 0, 0}};
}

ResidentOperandDescriptorV1 operand(
    const char* id, const std::size_t offset, const ScalarType dtype,
    const std::int64_t rows, const std::int64_t columns,
    const std::int64_t row_stride, const std::int64_t column_stride,
    const std::size_t bytes) {
  return {id,
          offset,
          bytes,
          dtype,
          2,
          {rows, columns, 0, 0},
          {row_stride, column_stride, 0, 0}};
}

template <typename T = void>
T* address(const std::uintptr_t value) {
  return reinterpret_cast<T*>(value);
}

ResidentNodeDescriptorV1 gate_node(RuntimeTensorDescriptorV1* inputs,
                                   RuntimeTensorDescriptorV1* outputs,
                                   ResidentOperandDescriptorV1* operands) {
  inputs[0] = tensor("ffn-input", ScalarType::bf16, backend::hidden_size, 2);
  outputs[0] =
      tensor("router-logits", ScalarType::fp32, backend::routed_expert_count, 4);
  operands[0] = operand(
      "router-weight", 0, ScalarType::bf16, backend::routed_expert_count,
      backend::hidden_size, backend::hidden_size, 1,
      backend::routed_expert_count * backend::hidden_size * 2);
  return {"layer.any.router-gate",
          backend::router_gate_kernel_id,
          backend::target_sm,
          0,
          256,
          inputs,
          1,
          outputs,
          1,
          nullptr,
          0,
          operands,
          1};
}

ResidentNodeDescriptorV1 topk_node(RuntimeTensorDescriptorV1* inputs,
                                   RuntimeTensorDescriptorV1* outputs,
                                   ResidentOperandDescriptorV1* operands) {
  inputs[0] =
      tensor("router-logits", ScalarType::fp32, backend::routed_expert_count, 4);
  outputs[0] =
      tensor("route-ids", ScalarType::int32, backend::routed_top_k, 4);
  outputs[1] =
      tensor("route-weights", ScalarType::fp32, backend::routed_top_k, 4);
  operands[0] = {"correction-bias", 0, backend::routed_expert_count * 4,
                 ScalarType::fp32, 1,
                 {static_cast<std::int64_t>(backend::routed_expert_count), 0, 0, 0},
                 {1, 0, 0, 0}};
  return {"layer.any.router-topk",
          backend::router_topk_kernel_id,
          backend::target_sm,
          0,
          256,
          inputs,
          1,
          outputs,
          2,
          nullptr,
          0,
          operands,
          1};
}

ResidentNodeDescriptorV1 shared_node(RuntimeTensorDescriptorV1* inputs,
                                     RuntimeTensorDescriptorV1* outputs,
                                     ResidentOperandDescriptorV1* operands) {
  inputs[0] = tensor("ffn-input", ScalarType::bf16, backend::hidden_size, 2);
  inputs[1] =
      tensor("routed-output", ScalarType::bf16, backend::hidden_size, 2);
  outputs[0] = tensor("ffn-output", ScalarType::bf16, backend::hidden_size, 2);
  operands[0] = operand("w13", 0, ScalarType::fp8_e4m3,
                        2 * backend::expert_intermediate_size,
                        backend::hidden_size, backend::hidden_size, 1,
                        2 * backend::expert_intermediate_size *
                            backend::hidden_size);
  operands[1] = operand("w13-scale", 25'165'824, ScalarType::int32,
                        2 * backend::expert_intermediate_size, 12, 1,
                        2 * backend::expert_intermediate_size,
                        2 * backend::expert_intermediate_size * 12 * 4);
  operands[2] = operand("w2", 25'362'432, ScalarType::fp8_e4m3,
                        backend::hidden_size,
                        backend::expert_intermediate_size,
                        backend::expert_intermediate_size, 1,
                        backend::hidden_size *
                            backend::expert_intermediate_size);
  operands[3] = operand("w2-scale", 37'945'344, ScalarType::int32,
                        backend::hidden_size, 4, 1, backend::hidden_size,
                        backend::hidden_size * 4 * 4);
  constexpr auto layout = backend::SharedExpertWorkspaceLayout::frozen();
  return {"layer.any.shared-expert",
          backend::shared_expert_kernel_id,
          backend::target_sm,
          layout.bytes,
          layout.alignment,
          inputs,
          2,
          outputs,
          1,
          nullptr,
          0,
          operands,
          4};
}

void test_gate_contract() {
  RuntimeTensorDescriptorV1 inputs[1];
  RuntimeTensorDescriptorV1 outputs[1];
  ResidentOperandDescriptorV1 operands[1];
  auto node = gate_node(inputs, outputs, operands);
  const char* reason = "not-cleared";
  require(backend::validate_router_node(node, &reason),
          "exact Gate node must validate");
  require(reason == nullptr, "successful validation must clear reason");

  const void* launch_inputs[]{address(0x0010'0000)};
  void* launch_outputs[]{address(0x0050'0000)};
  const void* launch_operands[]{address(0x0100'0000)};
  ResidentLaunchV1 launch{&node,
                          launch_inputs,
                          launch_outputs,
                          nullptr,
                          launch_operands,
                          nullptr,
                          1,
                          7,
                          11,
                          address(0x7000)};
  require(backend::validate_router_launch(launch, &reason),
          "exact Gate launch must validate");

  inputs[0].element_strides[0] = backend::hidden_size + 1;
  require(!backend::validate_router_node(node, &reason),
          "Gate must reject a non-contiguous hidden tensor");
  inputs[0].element_strides[0] = backend::hidden_size;
  launch.tokens = 2;
  require(!backend::validate_router_launch(launch, &reason),
          "M=1 Gate must reject two tokens");
  launch.tokens = 1;
  launch_outputs[0] = const_cast<void*>(launch_inputs[0]);
  require(!backend::validate_router_launch(launch, &reason),
          "Gate must reject output/input aliasing");
}

void test_topk_contract_and_output_order() {
  RuntimeTensorDescriptorV1 inputs[1];
  RuntimeTensorDescriptorV1 outputs[2];
  ResidentOperandDescriptorV1 operands[1];
  auto node = topk_node(inputs, outputs, operands);
  require(backend::validate_router_node(node, nullptr),
          "exact Top-K node must validate");
  const auto bias = operands[0];
  operands[0] = operand("legacy-rank2-bias", 0, ScalarType::fp32, 1,
                         backend::routed_expert_count,
                         backend::routed_expert_count, 1,
                         backend::routed_expert_count * 4);
  require(!backend::validate_router_node(node, nullptr),
          "Top-K must reject fabricated rank-2 correction bias");
  operands[0] = bias;
  operands[0].element_strides[0] = 2;
  require(!backend::validate_router_node(node, nullptr),
          "Top-K must reject noncontiguous rank-1 correction bias");
  operands[0] = bias;

  const void* launch_inputs[]{address(0x0010'0000)};
  void* launch_outputs[]{address(0x0020'0000), address(0x0030'0000)};
  const void* launch_operands[]{address(0x0040'0000)};
  ResidentLaunchV1 launch{&node,
                          launch_inputs,
                          launch_outputs,
                          nullptr,
                          launch_operands,
                          nullptr,
                          1,
                          0,
                          0,
                          address(0x8000)};
  require(backend::validate_router_launch(launch, nullptr),
          "exact Top-K launch must validate");

  const auto ids = outputs[0];
  outputs[0] = outputs[1];
  outputs[1] = ids;
  require(!backend::validate_router_node(node, nullptr),
          "Top-K must retain IDs-before-weights descriptor order");
  outputs[0] = ids;
  outputs[1] =
      tensor("route-weights", ScalarType::fp32, backend::routed_top_k, 4);
  launch_outputs[1] = launch_outputs[0];
  require(!backend::validate_router_launch(launch, nullptr),
          "Top-K must reject aliased IDs and weights");
}

void test_shared_contract_closes_workspace_and_layout() {
  RuntimeTensorDescriptorV1 inputs[2];
  RuntimeTensorDescriptorV1 outputs[1];
  ResidentOperandDescriptorV1 operands[4];
  auto node = shared_node(inputs, outputs, operands);
  constexpr auto layout = backend::SharedExpertWorkspaceLayout::frozen();
  static_assert(layout.valid());
  require(backend::validate_shared_expert_node(node, nullptr),
          "bounded shared-Expert descriptor must validate");

  node.workspace_bytes = 0;
  require(!backend::validate_shared_expert_node(node, nullptr),
          "current zero-workspace Plan must fail closed");
  node.workspace_bytes = layout.bytes;
  operands[1].element_strides[0] = 12;
  require(!backend::validate_shared_expert_node(node, nullptr),
          "DeepGEMM packed scale stride must be final physical stride");
}

}  // namespace

int main() {
  test_gate_contract();
  test_topk_contract_and_output_order();
  test_shared_contract_closes_workspace_and_layout();
  std::cout << "glm_moe_dsa resident contract tests passed\n";
  return 0;
}
