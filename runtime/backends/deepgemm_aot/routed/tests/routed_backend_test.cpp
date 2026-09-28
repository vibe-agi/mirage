#include "mirage/backends/deepgemm_aot/routed/routed_backend.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace {

using mirage::KernelStatusV1;
using mirage::ResidentNodeDescriptorV1;
using mirage::RoutedDomainDescriptorV1;
using mirage::RoutedExpertBindingV1;
using mirage::RoutedExpertLaunchV1;
using mirage::RuntimeTensorDescriptorV1;
using mirage::ScalarType;
using mirage::backends::deepgemm_aot::routed::GlueQuantizeLaunch;
using mirage::backends::deepgemm_aot::routed::GlueReductionLaunch;
using mirage::backends::deepgemm_aot::routed::M1ProjectionDispatch;
using mirage::backends::deepgemm_aot::routed::RoutedM1Backend;
using mirage::backends::deepgemm_aot::routed::RoutedM1PrimitiveLauncher;
using mirage::plugins::glm_moe_dsa::RoutedExpertPluginV1;

class RecordingLauncher final : public RoutedM1PrimitiveLauncher {
 public:
  KernelStatusV1 quantize_hidden(
      const GlueQuantizeLaunch&) noexcept override {
    ++calls;
    return status;
  }

  KernelStatusV1 project(const M1ProjectionDispatch&) noexcept override {
    ++calls;
    return status;
  }

  KernelStatusV1 swiglu_quantize(
      const GlueQuantizeLaunch&) noexcept override {
    ++calls;
    return status;
  }

  KernelStatusV1 weighted_reduce(
      const GlueReductionLaunch&) noexcept override {
    ++calls;
    return status;
  }

  std::size_t calls{};
  KernelStatusV1 status{KernelStatusV1::success};
};

struct Fixture final {
  std::array<RuntimeTensorDescriptorV1, 3> input_descriptors{
      RuntimeTensorDescriptorV1{"hidden", 12'288, ScalarType::bf16, 2,
                                {1, 6'144, 0, 0}, {6'144, 1, 0, 0}},
      RuntimeTensorDescriptorV1{"route_ids", 32, ScalarType::int32, 2,
                                {1, 8, 0, 0}, {8, 1, 0, 0}},
      RuntimeTensorDescriptorV1{"route_weights", 32, ScalarType::fp32, 2,
                                {1, 8, 0, 0}, {8, 1, 0, 0}},
  };
  std::array<RuntimeTensorDescriptorV1, 1> output_descriptors{
      RuntimeTensorDescriptorV1{"output", 12'288, ScalarType::bf16, 2,
                                {1, 6'144, 0, 0}, {6'144, 1, 0, 0}},
  };
  ResidentNodeDescriptorV1 node{
      "fixed.routed", "glm_moe_dsa.fp8_routed_expert.v1", "sm_121",
      12'582'912, 256, input_descriptors.data(), input_descriptors.size(),
      output_descriptors.data(), output_descriptors.size(), nullptr, 0,
      nullptr, 0};
  RoutedDomainDescriptorV1 domain{3, 0, 256, 8};
  std::array<RoutedExpertBindingV1, 8> routes{};
  std::array<const void*, 3> inputs{
      reinterpret_cast<void*>(0x200000), reinterpret_cast<void*>(0x210000),
      reinterpret_cast<void*>(0x220000)};
  std::array<void*, 1> outputs{reinterpret_cast<void*>(0x230000)};
  RoutedExpertLaunchV1 launch{};

  Fixture() {
    for (std::size_t route = 0; route < routes.size(); ++route) {
      routes[route] = RoutedExpertBindingV1{
          3,
          static_cast<std::uint32_t>(route),
          route,
          1,
          reinterpret_cast<void*>(0x10000000 + route * 0x4000000),
          38'043'648,
      };
    }
    launch = RoutedExpertLaunchV1{
        &node,
        &domain,
        routes.data(),
        routes.size(),
        inputs.data(),
        outputs.data(),
        nullptr,
        nullptr,
        reinterpret_cast<void*>(0x300000),
        12'582'912,
        1,
        11,
        29,
        reinterpret_cast<void*>(0x400000),
    };
  }
};

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

bool launch_matches(Fixture& fixture, const bool accepted,
                    const char* scenario) {
  auto recording = std::make_unique<RecordingLauncher>();
  auto* observed = recording.get();
  RoutedM1Backend backend(std::move(recording));
  const auto status = RoutedExpertPluginV1::launch(backend, &fixture.launch);
  const auto expected = accepted ? KernelStatusV1::success
                                 : KernelStatusV1::invalid_launch;
  const std::size_t expected_calls = accepted ? 26 : 0;
  if (status == expected && observed->calls == expected_calls) return true;
  std::cerr << scenario << ": status=" << static_cast<std::int32_t>(status)
            << ", primitive submissions=" << observed->calls << '\n';
  return false;
}

void rejects_writable_expert_block_aliases_before_submission() {
  bool rejected = true;
  for (const bool workspace_alias : {false, true}) {
    Fixture fixture;
    auto* block = const_cast<void*>(fixture.routes[0].device_block);
    if (workspace_alias) {
      fixture.launch.workspace = block;
    } else {
      fixture.outputs[0] = block;
    }
    if (!launch_matches(fixture, false,
                        workspace_alias ? "workspace aliases Expert Block"
                                        : "output aliases Expert Block")) {
      rejected = false;
    }
  }
  require(rejected, "Expert Block alias was not rejected before submission");
}

void checks_complete_expert_block_boundaries() {
  for (std::size_t route = 0; route < 8; ++route) {
    for (const bool workspace : {false, true}) {
      for (const bool alias : {false, true}) {
        for (const bool before : {false, true}) {
          Fixture fixture;
          const auto& block = fixture.routes[route];
          const auto begin = reinterpret_cast<std::uintptr_t>(block.device_block);
          const auto bytes = workspace ? fixture.launch.workspace_bytes
                                       : fixture.output_descriptors[0].bytes;
          const auto intrusion = alias ? (workspace ? 256 : 2) : 0;
          auto* pointer = reinterpret_cast<void*>(
              before ? begin - bytes + intrusion
                     : begin + block.block_bytes - intrusion);
          if (workspace) {
            fixture.launch.workspace = pointer;
          } else {
            fixture.outputs[0] = pointer;
          }
          require(launch_matches(fixture, !alias, "Expert Block boundary"),
                  "complete Expert Block boundary validation differs");
        }
      }
    }
  }
}

void rejects_writable_input_and_workspace_aliases_before_submission() {
  bool rejected = true;
  for (std::size_t input = 0; input < 3; ++input) {
    for (const bool workspace_alias : {false, true}) {
      Fixture fixture;
      auto* pointer = const_cast<void*>(fixture.inputs[input]);
      if (workspace_alias) {
        fixture.launch.workspace = pointer;
      } else {
        fixture.outputs[0] = pointer;
      }
      if (!launch_matches(fixture, false,
                          workspace_alias ? "workspace aliases input"
                                          : "output aliases input")) {
        rejected = false;
      }
    }
  }
  {
    Fixture fixture;
    fixture.outputs[0] = fixture.launch.workspace;
    if (!launch_matches(fixture, false, "output aliases workspace")) {
      rejected = false;
    }
  }
  require(rejected, "writable alias was not rejected before submission");
}

void checks_complete_input_and_writable_boundaries() {
  for (std::size_t input = 0; input < 3; ++input) {
    for (const bool workspace : {false, true}) {
      for (const bool alias : {false, true}) {
        for (const bool before : {false, true}) {
          Fixture fixture;
          constexpr std::uintptr_t begin = 0x80000000;
          const auto bytes = workspace ? fixture.launch.workspace_bytes
                                       : fixture.output_descriptors[0].bytes;
          const auto intrusion = alias ? (input == 0 ? 2 : 4) : 0;
          fixture.inputs[input] = reinterpret_cast<void*>(
              before ? begin - fixture.input_descriptors[input].bytes + intrusion
                     : begin + bytes - intrusion);
          if (workspace) {
            fixture.launch.workspace = reinterpret_cast<void*>(begin);
          } else {
            fixture.outputs[0] = reinterpret_cast<void*>(begin);
          }
          require(launch_matches(fixture, !alias, "input/writable boundary"),
                  "complete input/writable boundary validation differs");
        }
      }
    }
  }
  for (const bool alias : {false, true}) {
    for (const bool before : {false, true}) {
      Fixture fixture;
      const auto begin = reinterpret_cast<std::uintptr_t>(fixture.launch.workspace);
      const auto intrusion = alias ? 2 : 0;
      fixture.outputs[0] = reinterpret_cast<void*>(
          before ? begin - fixture.output_descriptors[0].bytes + intrusion
                 : begin + fixture.launch.workspace_bytes - intrusion);
      require(launch_matches(fixture, !alias, "output/workspace boundary"),
              "complete writable boundary validation differs");
    }
  }
}

void checks_address_overflow_and_readonly_sharing() {
  constexpr auto maximum = std::numeric_limits<std::uintptr_t>::max();
  for (std::size_t operand = 0; operand < 6; ++operand) {
    Fixture fixture;
    if (operand < 3) {
      fixture.inputs[operand] = reinterpret_cast<void*>(
          maximum - (operand == 0 ? 1 : 3));
    } else if (operand == 3) {
      fixture.outputs[0] = reinterpret_cast<void*>(maximum - 1);
    } else if (operand == 4) {
      fixture.launch.workspace = reinterpret_cast<void*>(maximum - 255);
    } else {
      fixture.routes.back().device_block = reinterpret_cast<void*>(maximum - 4095);
    }
    require(launch_matches(fixture, false, "operand address overflow"),
            "overflowing operand reached primitive submission");
  }
  {
    Fixture fixture;
    fixture.launch.workspace_bytes = std::numeric_limits<std::size_t>::max();
    require(launch_matches(fixture, false, "full workspace address overflow"),
            "overflow beyond the AOT prefix was accepted");
  }
  {
    Fixture fixture;
    fixture.launch.workspace = reinterpret_cast<void*>(
        maximum - 255 - fixture.launch.workspace_bytes);
    require(launch_matches(fixture, true, "valid range near uintptr limit"),
            "representable high-address workspace was rejected");
  }
  {
    Fixture fixture;
    fixture.inputs.fill(fixture.routes[0].device_block);
    fixture.routes[1].device_block = fixture.routes[0].device_block;
    require(launch_matches(fixture, true, "shared readonly ranges"),
            "readonly inputs and Expert Blocks may share storage");
  }
}

void run_tests() {
  rejects_writable_expert_block_aliases_before_submission();
  rejects_writable_input_and_workspace_aliases_before_submission();
  checks_complete_expert_block_boundaries();
  checks_complete_input_and_writable_boundaries();
  checks_address_overflow_and_readonly_sharing();
  {
    Fixture fixture;
    auto recording = std::make_unique<RecordingLauncher>();
    auto* observed = recording.get();
    RoutedM1Backend backend(std::move(recording));
    const char* reason = nullptr;
    require(backend.validate_node(fixture.node, fixture.domain, &reason),
            "fixed backend rejected valid node");
    require(reason == nullptr, "successful backend validation retained reason");
    require(RoutedExpertPluginV1::launch(backend, &fixture.launch) ==
                KernelStatusV1::success,
            "formal routed Plugin launch failed");
    require(observed->calls == 26,
            "formal routed Plugin did not dispatch 26 fixed primitives");
  }
  {
    Fixture fixture;
    fixture.node.workspace_bytes = 12'582'656;
    auto recording = std::make_unique<RecordingLauncher>();
    auto* observed = recording.get();
    RoutedM1Backend backend(std::move(recording));
    const char* reason = nullptr;
    require(!backend.validate_node(fixture.node, fixture.domain, &reason),
            "backend accepted a non-frozen workspace descriptor");
    require(reason != nullptr &&
                std::string_view(reason).find("descriptor") !=
                    std::string_view::npos,
            "backend rejection omitted a stable reason");
    require(RoutedExpertPluginV1::launch(backend, &fixture.launch) ==
                KernelStatusV1::incompatible_descriptor,
            "formal Plugin did not fail closed on backend node mismatch");
    require(observed->calls == 0,
            "incompatible descriptor reached routed primitives");
  }
  {
    Fixture fixture;
    RoutedM1Backend backend(nullptr);
    const char* reason = nullptr;
    require(!backend.validate_node(fixture.node, fixture.domain, &reason),
            "backend without activation state validated a node");
    require(reason != nullptr &&
                std::string_view(reason).find("primitive") !=
                    std::string_view::npos,
            "missing activation state omitted a stable reason");
    require(RoutedExpertPluginV1::launch(backend, &fixture.launch) ==
                KernelStatusV1::incompatible_descriptor,
            "formal Plugin did not fail closed without activation state");
  }
  {
    Fixture fixture;
    auto recording = std::make_unique<RecordingLauncher>();
    auto* observed = recording.get();
    observed->status = KernelStatusV1::launch_failure;
    RoutedM1Backend backend(std::move(recording));
    require(RoutedExpertPluginV1::launch(backend, &fixture.launch) ==
                KernelStatusV1::launch_failure,
            "primitive failure was not propagated by formal Plugin path");
    require(observed->calls == 1,
            "formal Plugin continued after first primitive failure");
  }
}

}  // namespace

int main() {
  try {
    run_tests();
    std::cout << "DeepGEMM AOT routed backend tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "DeepGEMM AOT routed backend test failed: " << error.what()
              << '\n';
    return 1;
  }
}
