#include "mirage/backends/deepgemm_aot/routed/routed_contract.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {

using mirage::RoutedExpertBindingV1;
using mirage::RoutedExpertLaunchV1;
using mirage::RuntimeTensorDescriptorV1;
using mirage::ScalarType;
using mirage::backends::deepgemm_aot::routed::RoutedM1WorkspaceLayout;
using mirage::backends::deepgemm_aot::routed::validate_launch_contract;
using mirage::plugins::glm_moe_dsa::expert_block_bytes;
using mirage::plugins::glm_moe_dsa::routed_top_k;

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void expect_rejected(RoutedExpertLaunchV1 launch,
                     const std::string_view expected) {
  const char* reason = nullptr;
  if (validate_launch_contract(launch, &reason)) {
    throw std::runtime_error("invalid routed launch was accepted");
  }
  if (reason == nullptr || std::string_view(reason).find(expected) ==
                               std::string_view::npos) {
    throw std::runtime_error("routed launch failed for an unexpected reason");
  }
}

void run_tests() {
  const auto layout = RoutedM1WorkspaceLayout::frozen();
  require(layout.input_fp8.offset == 0 && layout.input_fp8.bytes == 6'144,
          "hidden quant region differs");
  require(layout.input_scale_i32.offset == 6'144 &&
              layout.input_scale_i32.bytes == 192,
          "hidden scale region differs");
  require(layout.gate_up_bf16.offset == 6'336 &&
              layout.gate_up_bf16.bytes == 8'192,
          "w13 output region differs");
  require(layout.activation_fp8.offset == 14'528 &&
              layout.activation_fp8.bytes == 2'048,
          "SwiGLU quant region differs");
  require(layout.activation_scale_i32.offset == 16'576 &&
              layout.activation_scale_i32.bytes == 64,
          "SwiGLU scale region differs");
  require(layout.route_outputs_bf16.offset == 16'896 &&
              layout.route_outputs_bf16.bytes == 98'304 &&
              layout.bytes == 115'200 && layout.alignment == 256,
          "route output/workspace layout differs");
  require(layout.valid(), "frozen workspace layout is internally invalid");

  std::array<RoutedExpertBindingV1, routed_top_k> routes{};
  for (std::size_t index = 0; index < routes.size(); ++index) {
    routes[index].layer_id = 3;
    routes[index].expert_id = static_cast<std::uint32_t>(index);
    routes[index].page_index = index;
    routes[index].expected_generation = 1;
    routes[index].device_block = reinterpret_cast<void*>(
        static_cast<std::uintptr_t>(0x10000000 + index * 0x4000000));
    routes[index].block_bytes = expert_block_bytes;
  }
  const std::array<const void*, 3> inputs{
      reinterpret_cast<void*>(0x200000), reinterpret_cast<void*>(0x210000),
      reinterpret_cast<void*>(0x220000)};
  const std::array<void*, 1> outputs{reinterpret_cast<void*>(0x230000)};
  const std::array<RuntimeTensorDescriptorV1, 3> input_descriptors{
      RuntimeTensorDescriptorV1{"hidden", 12'288, ScalarType::bf16, 2,
                                {1, 6'144, 0, 0}, {6'144, 1, 0, 0}},
      RuntimeTensorDescriptorV1{"route_ids", 32, ScalarType::int32, 2,
                                {1, 8, 0, 0}, {8, 1, 0, 0}},
      RuntimeTensorDescriptorV1{"route_weights", 32, ScalarType::fp32, 2,
                                {1, 8, 0, 0}, {8, 1, 0, 0}},
  };
  const std::array<RuntimeTensorDescriptorV1, 1> output_descriptors{
      RuntimeTensorDescriptorV1{"output", 12'288, ScalarType::bf16, 2,
                                {1, 6'144, 0, 0}, {6'144, 1, 0, 0}},
  };
  const mirage::ResidentNodeDescriptorV1 node{
      "routed_expert", "glm_moe_dsa.fp8_routed_expert.v1", "sm_121",
      12'582'912, 256, input_descriptors.data(), input_descriptors.size(),
      output_descriptors.data(), output_descriptors.size(), nullptr, 0,
      nullptr, 0};
  const mirage::RoutedDomainDescriptorV1 domain{3, 0, 256, 8};
  RoutedExpertLaunchV1 launch{};
  launch.descriptor = &node;
  launch.domain = &domain;
  launch.routes = routes.data();
  launch.route_count = routes.size();
  launch.inputs = inputs.data();
  launch.outputs = outputs.data();
  launch.workspace = reinterpret_cast<void*>(0x300000);
  launch.workspace_bytes = layout.bytes;
  launch.tokens = 1;
  launch.stream = reinterpret_cast<void*>(0x400000);

  const char* reason = nullptr;
  require(validate_launch_contract(launch, &reason),
          reason == nullptr ? "valid routed launch was rejected" : reason);
  require(reason == nullptr, "successful validation left a reason");

  auto invalid = launch;
  invalid.workspace = const_cast<void*>(routes[0].device_block);
  expect_rejected(invalid, "overlap");
  invalid = launch;
  invalid.workspace = reinterpret_cast<void*>(
      std::numeric_limits<std::uintptr_t>::max() - 255);
  expect_rejected(invalid, "overflow");
  invalid = launch;
  invalid.descriptor = nullptr;
  expect_rejected(invalid, "descriptor");
  invalid = launch;
  invalid.domain = nullptr;
  expect_rejected(invalid, "descriptor");
  invalid = launch;
  invalid.tokens = 2;
  expect_rejected(invalid, "one token");
  invalid = launch;
  invalid.route_count = routed_top_k - 1;
  expect_rejected(invalid, "eight route");
  invalid = launch;
  invalid.workspace_bytes = layout.bytes - 1;
  expect_rejected(invalid, "workspace");
  invalid = launch;
  invalid.workspace = reinterpret_cast<void*>(0x300001);
  expect_rejected(invalid, "alignment");
  invalid = launch;
  invalid.routes = nullptr;
  expect_rejected(invalid, "route bindings");
  invalid = launch;
  invalid.inputs = nullptr;
  expect_rejected(invalid, "input/output");
  invalid = launch;
  invalid.stream = nullptr;
  expect_rejected(invalid, "stream");
  invalid = launch;
  routes[4].block_bytes -= 1;
  expect_rejected(invalid, "Expert Block");
  routes[4].block_bytes = expert_block_bytes;
  routes[4].device_block = reinterpret_cast<void*>(0x104001);
  expect_rejected(invalid, "Expert Block alignment");
}

}  // namespace

int main() {
  try {
    run_tests();
    std::cout << "DeepGEMM AOT routed contract tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "DeepGEMM AOT routed contract test failed: " << error.what()
              << '\n';
    return 1;
  }
}
