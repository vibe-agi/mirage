#pragma once
#include "mirage/backends/qwen3_moe_resident/basic_plugin.hpp"
#include <array>
#include <cstdint>

namespace qwen_basic_test {
using namespace mirage;
enum class Kind { embedding, initialize, input, post_attention, final_norm,
                  router_gate, top8, lm_head, greedy };
inline constexpr std::array<const char*, 9> ids{
    "qwen3_moe.embedding.v1", "qwen3_moe.initialize_residual_rmsnorm.v1",
    "qwen3_moe.input_residual_rmsnorm.v1", "qwen3_moe.post_attention_residual_rmsnorm.v1",
    "qwen3_moe.final_rmsnorm.v1", "qwen3_moe.router_gate.v1",
    "qwen3_moe.router_softmax_top8.v1", "qwen3_moe.lm_head.v1", "qwen3_moe.greedy_argmax.v1"};

inline RuntimeTensorDescriptorV1 row(const char* name, std::int64_t width,
                                     ScalarType type = ScalarType::bf16,
                                     std::int64_t capacity = 1) {
  const auto scalar = type == ScalarType::bf16 ? 2U : 4U;
  return {name, static_cast<std::size_t>(capacity * width) * scalar,
          type, 2, {capacity, width}, {width, 1}};
}
inline RuntimeTensorDescriptorV1 token(const char* name, std::int64_t capacity = 1) {
  return {name, static_cast<std::size_t>(capacity) * 8, ScalarType::int64, 1, {capacity}, {1}};
}
struct Node final {
  std::array<RuntimeTensorDescriptorV1, 2> inputs{}, outputs{};
  RuntimeTensorDescriptorV1 state{};
  ResidentOperandDescriptorV1 weight{};
  ResidentNodeDescriptorV1 value{};
  explicit Node(Kind kind, std::int64_t capacity = 1) {
    // Readout storage stays single-row even in a C=1024 activation.
    if (kind == Kind::lm_head || kind == Kind::greedy) capacity = 1;
    inputs[0] = row("input", 2048, ScalarType::bf16, capacity);
    outputs[0] = row("output", 2048, ScalarType::bf16, capacity);
    state = row("residual", 2048, ScalarType::bf16, capacity);
    weight = {"gamma", 256, 4096, ScalarType::bf16, 1, {2048}, {1}};
    value = {"opaque.node", ids[static_cast<std::size_t>(kind)], "sm_121", 0, 256,
             inputs.data(), 1, outputs.data(), 1, &state, 1, &weight, 1};
    switch (kind) {
      case Kind::initialize: case Kind::input: case Kind::post_attention: break;
      case Kind::final_norm:
        inputs[1] = row("readonly.residual", 2048, ScalarType::bf16, capacity);
        outputs[0] = row("last.hidden", 2048);
        value.input_count = 2; value.mutable_state_count = 0; value.mutable_state = nullptr;
        break;
      case Kind::embedding:
        inputs[0] = token("token", capacity);
        weight = {"embedding.weight", 256, 151936ULL * 2048 * 2, ScalarType::bf16,
                  2, {151936, 2048}, {2048, 1}};
        value.mutable_state_count = 0; value.mutable_state = nullptr;
        value.workspace_bytes = capacity == 1 ? 0 : 256;
        break;
      case Kind::greedy:
        inputs[0] = row("logits", 151936); outputs[0] = token("greedy");
        value.mutable_state_count = value.resident_operand_count = 0;
        value.mutable_state = nullptr; value.resident_operands = nullptr;
        break;
      case Kind::top8:
        inputs[0] = row("router.logits", 128, ScalarType::bf16, capacity);
        outputs[0] = row("route.ids", 8, ScalarType::int32, capacity);
        outputs[1] = row("route.weights", 8, ScalarType::fp32, capacity);
        value.output_count = 2; value.mutable_state_count = value.resident_operand_count = 0;
        value.mutable_state = nullptr; value.resident_operands = nullptr;
        break;
      case Kind::router_gate: case Kind::lm_head: {
        const std::int64_t width = kind == Kind::router_gate ? 128 : 151936;
        outputs[0] = row("linear.output", width, ScalarType::bf16, capacity);
        weight = {"linear.weight", 256, static_cast<std::size_t>(width) * 2048 * 2,
                  ScalarType::bf16, 2, {width, 2048}, {2048, 1}};
        value.mutable_state_count = 0; value.mutable_state = nullptr;
        value.workspace_bytes = 33554432;
        break;
      }
    }
  }
  Node(const Node&) = delete;
  Node& operator=(const Node&) = delete;
};
inline void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }
struct Request final {
  std::array<const void*, 2> inputs{address(0x10000000), address(0x20000000)};
  std::array<void*, 2> outputs{address(0x30000000), address(0x40000000)};
  std::array<void*, 1> state{address(0x50000000)};
  std::array<const void*, 1> weights{address(0x100000000ULL)};
  ResidentLaunchV1 value;
  explicit Request(const Node& node)
      : value{&node.value, inputs.data(), outputs.data(), state.data(), weights.data(),
              address(0x200000000ULL), 1, 7, 19, address(0x8000)} {}
};
} // namespace qwen_basic_test
