#include "mirage/backends/deepgemm_aot/routed/routed_executor.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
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
using mirage::backends::deepgemm_aot::ProjectionKind;
using mirage::backends::deepgemm_aot::routed::GlueQuantizeLaunch;
using mirage::backends::deepgemm_aot::routed::GlueReductionLaunch;
using mirage::backends::deepgemm_aot::routed::M1ProjectionDispatch;
using mirage::backends::deepgemm_aot::routed::RoutedM1PrimitiveLauncher;
using mirage::backends::deepgemm_aot::routed::RoutedM1SubsetLaunch;
using mirage::backends::deepgemm_aot::routed::RoutedM1WorkspaceLayout;
using mirage::backends::deepgemm_aot::routed::launch_routed_m1;
using mirage::backends::deepgemm_aot::routed::launch_routed_m1_subset;
using mirage::backends::deepgemm_aot::routed::validate_subset_launch_contract;

enum class CallKind : std::uint8_t { input_quant, w13, swiglu, w2, reduce };

// Deliberately non-monotonic: Runtime derives route_ids and route bindings from
// one route-order source. The backend consumes the bindings in that exact order
// and must not sort them by Expert ID or page index.
constexpr std::array<std::uint32_t, 8> kRouteExpertOrder{
    7, 2, 199, 4, 88, 1, 255, 32};

struct RecordedCall final {
  CallKind kind{};
  std::uintptr_t block{};
  std::uintptr_t input{};
  std::uintptr_t scale{};
  std::uintptr_t output{};
  std::size_t input_bytes{};
  std::size_t scale_bytes{};
  std::size_t output_bytes{};
  void* stream{};
  std::size_t block_bytes{};

  bool operator==(const RecordedCall&) const = default;
};

class RecordingLauncher final : public RoutedM1PrimitiveLauncher {
 public:
  KernelStatusV1 quantize_hidden(
      const GlueQuantizeLaunch& launch) noexcept override {
    record({CallKind::input_quant, 0, launch.input_bf16,
            launch.output_scale_i32, launch.output_fp8,
            launch.input_bf16_bytes, launch.output_scale_i32_bytes,
            launch.output_fp8_bytes, launch.stream});
    return result();
  }

  KernelStatusV1 project(
      const M1ProjectionDispatch& launch) noexcept override {
    record({launch.projection == ProjectionKind::w13 ? CallKind::w13
                                                      : CallKind::w2,
            launch.expert_block, launch.input_fp8, launch.input_scale_i32,
            launch.output_bf16, launch.input_fp8_bytes,
            launch.input_scale_i32_bytes, launch.output_bf16_bytes,
            launch.stream, launch.expert_block_bytes});
    return result();
  }

  KernelStatusV1 swiglu_quantize(
      const GlueQuantizeLaunch& launch) noexcept override {
    record({CallKind::swiglu, 0, launch.input_bf16, launch.output_scale_i32,
            launch.output_fp8, launch.input_bf16_bytes,
            launch.output_scale_i32_bytes, launch.output_fp8_bytes,
            launch.stream});
    return result();
  }

  KernelStatusV1 weighted_reduce(
      const GlueReductionLaunch& launch) noexcept override {
    record({CallKind::reduce, 0, launch.route_outputs_bf16,
            launch.route_weights_f32, launch.output_bf16,
            launch.route_outputs_bf16_bytes, launch.route_weights_f32_bytes,
            launch.output_bf16_bytes, launch.stream});
    return result();
  }

  std::array<RecordedCall, 32> calls{};
  std::size_t count{};
  std::size_t fail_at = static_cast<std::size_t>(-1);
  KernelStatusV1 failure{KernelStatusV1::launch_failure};

 private:
  void record(const RecordedCall call) noexcept {
    if (count < calls.size()) calls[count] = call;
    ++count;
  }

  [[nodiscard]] KernelStatusV1 result() const noexcept {
    return count == fail_at ? failure : KernelStatusV1::success;
  }
};

struct Fixture final {
  std::array<RuntimeTensorDescriptorV1, 3> inputs{
      RuntimeTensorDescriptorV1{"hidden", 12'288, ScalarType::bf16, 2,
                                {1, 6'144, 0, 0}, {6'144, 1, 0, 0}},
      RuntimeTensorDescriptorV1{"route_ids", 32, ScalarType::int32, 2,
                                {1, 8, 0, 0}, {8, 1, 0, 0}},
      RuntimeTensorDescriptorV1{"route_weights", 32, ScalarType::fp32, 2,
                                {1, 8, 0, 0}, {8, 1, 0, 0}},
  };
  std::array<RuntimeTensorDescriptorV1, 1> outputs{
      RuntimeTensorDescriptorV1{"output", 12'288, ScalarType::bf16, 2,
                                {1, 6'144, 0, 0}, {6'144, 1, 0, 0}},
  };
  ResidentNodeDescriptorV1 node{
      "routed_expert", "glm_moe_dsa.fp8_routed_expert.v1", "sm_121",
      12'582'912, 256, inputs.data(), inputs.size(), outputs.data(),
      outputs.size(), nullptr, 0, nullptr, 0};
  RoutedDomainDescriptorV1 domain{3, 0, 256, 8};
  std::array<RoutedExpertBindingV1, 8> routes{};
  std::array<const void*, 3> input_pointers{
      reinterpret_cast<void*>(0x200000), reinterpret_cast<void*>(0x210000),
      reinterpret_cast<void*>(0x220000)};
  std::array<void*, 1> output_pointers{reinterpret_cast<void*>(0x230000)};
  RoutedExpertLaunchV1 launch{};

  Fixture() {
    for (std::size_t index = 0; index < routes.size(); ++index) {
      routes[index] = RoutedExpertBindingV1{
          3,
          kRouteExpertOrder[index],
          100 + index,
          1,
          reinterpret_cast<void*>(
              static_cast<std::uintptr_t>(
                  0x10000000ULL + kRouteExpertOrder[index] * 0x4000000ULL)),
          38'043'648,
      };
    }
    launch = RoutedExpertLaunchV1{
        &node,
        &domain,
        routes.data(),
        routes.size(),
        input_pointers.data(),
        output_pointers.data(),
        nullptr,
        nullptr,
        reinterpret_cast<void*>(0x300000),
        115'200,
        1,
        7,
        19,
        reinterpret_cast<void*>(0x400000),
    };
  }
};

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct SubsetFixture final {
  Fixture full;
  std::array<RoutedExpertBindingV1, 8> bindings{};
  std::array<std::uint32_t, 8> ordinals{};
  RoutedM1SubsetLaunch launch{};

  explicit SubsetFixture(std::initializer_list<std::uint32_t> selected) {
    require(selected.size() <= bindings.size(), "test subset is too large");
    std::size_t index = 0;
    for (const auto ordinal : selected) {
      require(ordinal < full.routes.size(), "test ordinal is outside Top-K");
      ordinals[index] = ordinal;
      bindings[index++] = full.routes[ordinal];
    }
    launch = RoutedM1SubsetLaunch{
        &full.node, &full.domain, bindings.data(), ordinals.data(),
        selected.size(), full.input_pointers[0], full.inputs[0].bytes,
        full.launch.workspace, full.launch.workspace_bytes, full.launch.stream};
  }
};

void expect_subset_rejected(const RoutedM1SubsetLaunch& launch,
                            const std::string_view expected) {
  const char* reason = nullptr;
  require(!validate_subset_launch_contract(launch, &reason),
          "invalid subset passed its private contract");
  require(reason != nullptr && std::string_view(reason).find(expected) !=
                                   std::string_view::npos,
          "subset failed for an unexpected reason");
  RecordingLauncher launcher;
  require(launch_routed_m1_subset(launcher, launch) ==
              KernelStatusV1::invalid_launch && launcher.count == 0,
          "invalid subset submitted a primitive");
}

void verify_subset(std::initializer_list<std::uint32_t> selected) {
  SubsetFixture fixture(selected);
  RecordingLauncher complete;
  require(launch_routed_m1(complete, fixture.full.launch) ==
              KernelStatusV1::success && complete.count == 26,
          "full baseline must remain a complete 26-launch operation");
  if (selected.size() == 0) {
    // Empty owners have no Lease, storage or stream; none may be inspected.
    fixture.launch.bindings = nullptr;
    fixture.launch.route_ordinals = nullptr;
    fixture.launch.hidden_bf16 = nullptr;
    fixture.launch.hidden_bf16_bytes = 0;
    fixture.launch.workspace = nullptr;
    fixture.launch.workspace_bytes = 0;
    fixture.launch.stream = nullptr;
  }
  const char* reason = "must be cleared";
  require(validate_subset_launch_contract(fixture.launch, &reason) &&
              reason == nullptr, "valid subset was rejected");
  RecordingLauncher subset;
  require(launch_routed_m1_subset(subset, fixture.launch) ==
              KernelStatusV1::success, "valid subset execution failed");
  const auto expected_calls = selected.size() == 0 ? 0 : 1 + 3 * selected.size();
  require(subset.count == expected_calls,
          "subset primitive count differs or performed a reduction");
  if (selected.size() == 0) return;
  require(subset.calls[0] == complete.calls[0] &&
              subset.calls[0].scale_bytes == 192,
          "subset hidden quantization or padded scale capacity differs");
  std::size_t local = 0;
  for (const auto ordinal : selected) {
    for (std::size_t stage = 0; stage < 3; ++stage) {
      require(subset.calls[1 + local * 3 + stage] ==
                  complete.calls[1 + ordinal * 3 + stage],
              "subset changed a single-Expert body, capacity, stream or ordinal");
    }
    require(subset.calls[1 + local * 3].scale_bytes == 192 &&
                subset.calls[2 + local * 3].scale_bytes == 64 &&
                subset.calls[3 + local * 3].scale_bytes == 64,
            "subset must preserve complete 192/64-byte TMA scale footprints");
    ++local;
  }
}

void run_subset_tests() {
  // Empty/full, 1/7 and interleaved 4/4 owners; then arbitrary execution order.
  verify_subset({});
  verify_subset({0, 1, 2, 3, 4, 5, 6, 7});
  verify_subset({7});
  verify_subset({0, 1, 2, 3, 4, 5, 6});
  verify_subset({0, 2, 4, 6});
  verify_subset({7, 5, 3, 1});
  verify_subset({6, 1});
  verify_subset({7, 1, 5});
  verify_subset({6, 1, 4, 0, 7});
  verify_subset({6, 1, 4, 0, 7, 3});
  verify_subset({1, 7, 3, 0, 6, 4, 2, 5});

  const auto rejects = [](auto change, std::string_view reason) {
    SubsetFixture fixture({7, 1});
    change(fixture);
    expect_subset_rejected(fixture.launch, reason);
  };
  rejects([](auto& f) { f.launch.descriptor = nullptr; }, "descriptor");
  rejects([](auto& f) { f.launch.domain = nullptr; }, "domain");
  rejects([](auto& f) { f.full.node.kernel_id = "foreign"; }, "descriptor");
  rejects([](auto& f) { f.full.inputs[0].shape[0] = 2; }, "descriptor");
  rejects([](auto& f) { f.full.domain.top_k = 4; }, "domain");
  rejects([](auto& f) { f.launch.route_count = 0; f.full.domain.top_k = 0; },
          "domain");
  rejects([](auto& f) { f.launch.route_count = 9; }, "Top-K");
  rejects([](auto& f) { f.launch.route_count = std::numeric_limits<std::size_t>::max(); },
          "Top-K");
  rejects([](auto& f) { f.launch.bindings = nullptr; }, "bindings");
  rejects([](auto& f) { f.launch.route_ordinals = nullptr; }, "ordinals");
  rejects([](auto& f) { f.launch.hidden_bf16 = nullptr; }, "hidden");
  rejects([](auto& f) { f.launch.hidden_bf16 = reinterpret_cast<void*>(0x200002); },
          "hidden");
  rejects([](auto& f) { --f.launch.hidden_bf16_bytes; }, "hidden");
  rejects([](auto& f) { f.launch.workspace = nullptr; }, "workspace");
  rejects([](auto& f) { f.launch.workspace = reinterpret_cast<void*>(0x300001); },
          "workspace");
  rejects([](auto& f) { --f.launch.workspace_bytes; }, "workspace");
  rejects([](auto& f) { f.launch.stream = nullptr; }, "stream");
  rejects([](auto& f) { f.ordinals[1] = 8; }, "ordinal");
  rejects([](auto& f) { f.ordinals[1] = std::numeric_limits<std::uint32_t>::max(); },
          "ordinal");
  rejects([](auto& f) { f.ordinals[1] = f.ordinals[0]; }, "duplicates");
  rejects([](auto& f) { f.bindings[1].expert_id = f.bindings[0].expert_id; },
          "duplicates");
  rejects([](auto& f) { ++f.bindings[1].layer_id; }, "Expert Block");
  rejects([](auto& f) { f.bindings[1].expert_id = 256; }, "Expert Block");
  rejects([](auto& f) { f.bindings[1].device_block = nullptr; }, "Expert Block");
  rejects([](auto& f) { --f.bindings[1].block_bytes; }, "Expert Block");
  rejects([](auto& f) { ++f.bindings[1].block_bytes; }, "Expert Block");
  rejects([](auto& f) { f.bindings[1].device_block = reinterpret_cast<void*>(0x10000010); },
          "alignment");
  rejects([](auto& f) { f.launch.hidden_bf16 = f.launch.workspace; }, "overlap");
  rejects([](auto& f) { f.launch.hidden_bf16_bytes = 0x100001; }, "overlap");
  rejects([](auto& f) { f.bindings[1].device_block = f.launch.workspace; },
          "overlap");
  rejects([](auto& f) {
    f.bindings[1].device_block = reinterpret_cast<void*>(0x320000);
    f.launch.workspace_bytes = 0x20001;
  }, "overlap");  // Only the caller-reserved workspace tail aliases the Block.
  rejects([](auto& f) {
    f.launch.hidden_bf16 = reinterpret_cast<void*>(
        std::numeric_limits<std::uintptr_t>::max() - 15);
  }, "overflow");
  rejects([](auto& f) {
    f.launch.workspace = reinterpret_cast<void*>(
        std::numeric_limits<std::uintptr_t>::max() - 255);
  }, "overflow");
  rejects([](auto& f) {
    f.launch.workspace_bytes = std::numeric_limits<std::size_t>::max();
  }, "overflow");
  rejects([](auto& f) {
    f.bindings[1].device_block = reinterpret_cast<void*>(
        std::numeric_limits<std::uintptr_t>::max() - 4095);
  }, "overflow");

  // Half-open endpoints remain valid; unused route rows need no zero-fill.
  SubsetFixture adjacent({7});
  adjacent.launch.hidden_bf16 = reinterpret_cast<void*>(
      reinterpret_cast<std::uintptr_t>(adjacent.launch.workspace) - 12'288);
  RecordingLauncher launcher;
  require(launch_routed_m1_subset(launcher, adjacent.launch) ==
              KernelStatusV1::success, "adjacent non-overlapping input rejected");

  for (const auto status : {KernelStatusV1::invalid_launch,
                            KernelStatusV1::incompatible_descriptor,
                            KernelStatusV1::launch_failure}) {
    for (std::size_t failure = 1; failure <= 10; ++failure) {
      SubsetFixture fixture({7, 1, 5});
      RecordingLauncher failing;
      failing.fail_at = failure;
      failing.failure = status;
      require(launch_routed_m1_subset(failing, fixture.launch) == status &&
                  failing.count == failure,
              "subset continued after failure or changed its status");
    }
  }
  Fixture incomplete;
  incomplete.launch.route_count = 4;
  RecordingLauncher forbidden;
  require(launch_routed_m1(forbidden, incomplete.launch) ==
              KernelStatusV1::invalid_launch && forbidden.count == 0,
          "subset support weakened the complete Top-8 entry");
}

void run_tests() {
  constexpr auto layout = RoutedM1WorkspaceLayout::frozen();
  {
    Fixture fixture;
    RecordingLauncher launcher;
    require(launch_routed_m1(launcher, fixture.launch) ==
                KernelStatusV1::success,
            "valid launch failed");
    require(launcher.count == 26, "routed primitive count differs");
    require(launcher.calls[0].kind == CallKind::input_quant &&
                launcher.calls[0].input == 0x200000 &&
                launcher.calls[0].output ==
                    0x300000 + layout.input_fp8.offset,
            "input quant dispatch differs");
    for (std::size_t route = 0; route < 8; ++route) {
      const auto base = 1 + route * 3;
      const auto block =
          0x10000000ULL + kRouteExpertOrder[route] * 0x4000000ULL;
      const auto route_output =
          0x300000 + layout.route_outputs_bf16.offset + route * 12'288;
      require(launcher.calls[base].kind == CallKind::w13 &&
                  launcher.calls[base].block == block &&
                  launcher.calls[base].input ==
                      0x300000 + layout.input_fp8.offset &&
                  launcher.calls[base].output ==
                      0x300000 + layout.gate_up_bf16.offset,
              "w13 dispatch did not preserve Runtime route order");
      require(launcher.calls[base + 1].kind == CallKind::swiglu &&
                  launcher.calls[base + 1].input ==
                      0x300000 + layout.gate_up_bf16.offset &&
                  launcher.calls[base + 1].output ==
                      0x300000 + layout.activation_fp8.offset,
              "SwiGLU dispatch differs");
      require(launcher.calls[base + 2].kind == CallKind::w2 &&
                  launcher.calls[base + 2].block == block &&
                  launcher.calls[base + 2].output == route_output,
              "w2 dispatch did not preserve Runtime route order");
    }
    require(launcher.calls[25].kind == CallKind::reduce &&
                launcher.calls[25].input ==
                    0x300000 + layout.route_outputs_bf16.offset &&
                launcher.calls[25].scale == 0x220000 &&
                launcher.calls[25].output == 0x230000,
            "route-order reduction differs");
  }
  {
    Fixture fixture;
    RecordingLauncher launcher;
    launcher.fail_at = 12;
    require(launch_routed_m1(launcher, fixture.launch) ==
                KernelStatusV1::launch_failure,
            "primitive failure was not propagated");
    require(launcher.count == 12,
            "routed execution continued after primitive failure");
  }
  {
    Fixture fixture;
    fixture.launch.workspace_bytes = 115'199;
    RecordingLauncher launcher;
    require(launch_routed_m1(launcher, fixture.launch) ==
                KernelStatusV1::invalid_launch,
            "invalid launch was not rejected");
    require(launcher.count == 0,
            "invalid launch reached the primitive launcher");
  }
  for (const bool workspace_alias : {false, true}) {
    Fixture fixture;
    auto* block = const_cast<void*>(fixture.routes.back().device_block);
    if (workspace_alias) {
      fixture.launch.workspace = block;
    } else {
      fixture.output_pointers[0] = block;
    }
    RecordingLauncher launcher;
    require(launch_routed_m1(launcher, fixture.launch) ==
                KernelStatusV1::invalid_launch && launcher.count == 0,
            "direct executor submitted primitives for an Expert Block alias");
  }
}

}  // namespace

int main() {
  try {
    run_tests();
    run_subset_tests();
    std::cout << "DeepGEMM AOT routed executor tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "DeepGEMM AOT routed executor test failed: " << error.what()
              << '\n';
    return 1;
  }
}
