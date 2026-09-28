#pragma once
#include "mirage/backends/qwen3_moe_resident/qk_rope_plugin.hpp"
#include <array>
#include <cstdint>

namespace qwen_qk_test {
using namespace mirage;
struct Node final {
  std::array<RuntimeTensorDescriptorV1, 1> inputs{{
      {"qkv", 10240, ScalarType::bf16, 2, {1, 5120}, {5120, 1}}}};
  std::array<RuntimeTensorDescriptorV1, 3> outputs{{
      {"query", 8192, ScalarType::bf16, 3, {1, 32, 128}, {4096, 128, 1}},
      {"key", 1024, ScalarType::bf16, 3, {1, 4, 128}, {512, 128, 1}},
      {"value", 1024, ScalarType::bf16, 3, {1, 4, 128}, {512, 128, 1}}}};
  std::array<ResidentOperandDescriptorV1, 3> weights{};
  ResidentNodeDescriptorV1 value;
  explicit Node(std::int64_t positions = 8192, std::int64_t rows = 1)
      : weights{{{"q.gamma", 16, 256, ScalarType::bf16, 1, {128}, {1}},
                  {"k.gamma", 272, 256, ScalarType::bf16, 1, {128}, {1}},
                  {"rope.cache", 528, static_cast<std::size_t>(positions) * 256,
                   ScalarType::bf16, 2, {positions, 128}, {128, 1}}}},
        value{"opaque.qk.node", "qwen3_moe.qk_norm_rope.v1", "sm_121", 256, 256,
              inputs.data(), 1, outputs.data(), 3, nullptr, 0, weights.data(), 3} {
    inputs[0].bytes *= rows; inputs[0].shape[0] = rows;
    for (auto& output : outputs) { output.bytes *= rows; output.shape[0] = rows; }
    value.workspace_bytes = (static_cast<std::size_t>(rows) * 8 + 255) / 256 * 256;
  }
  Node(const Node&) = delete;
  Node& operator=(const Node&) = delete;
};
inline void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }
struct Request final {
  std::array<const void*, 1> inputs{address(0x100000)};
  std::array<void*, 3> outputs{address(0x200000), address(0x300000), address(0x400000)};
  std::array<const void*, 3> weights{address(0x500000), address(0x600000), address(0x10000000)};
  ResidentLaunchV1 value;
  explicit Request(const Node& node)
      : value{&node.value, inputs.data(), outputs.data(), nullptr, weights.data(),
              address(0x700000), 1, 7, 63, address(0x8000)} {}
};
} // namespace qwen_qk_test
