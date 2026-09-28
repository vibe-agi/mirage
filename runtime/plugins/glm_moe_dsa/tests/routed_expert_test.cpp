#include "mirage/plugins/glm_moe_dsa/routed_expert.hpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string_view>

namespace {

using mirage::KernelStatusV1;
using mirage::PackageKernelDescriptor;
using mirage::ResidentNodeDescriptorV1;
using mirage::RoutedDomainDescriptorV1;
using mirage::RoutedExpertBindingV1;
using mirage::RoutedExpertLaunchV1;
using mirage::RuntimeTensorDescriptorV1;
using mirage::ScalarType;
using mirage::TensorViewDescriptor;
using mirage::plugins::glm_moe_dsa::RoutedExpertActivationAdapterV1;
using mirage::plugins::glm_moe_dsa::RoutedExpertBackendV1;
using mirage::plugins::glm_moe_dsa::RoutedExpertPluginV1;

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

class RecordingBackend final : public RoutedExpertBackendV1 {
 public:
  static bool supports_package(const PackageKernelDescriptor& descriptor,
                               const char** reason) noexcept {
    if (reason != nullptr) *reason = nullptr;
    if (descriptor.workspace_max_tokens != 2) {
      if (reason != nullptr) *reason = "recording backend requires two tokens";
      return false;
    }
    return true;
  }

  static RecordingBackend* create(const void*, const PackageKernelDescriptor&,
                                  const char** reason) noexcept {
    if (reason != nullptr) *reason = nullptr;
    auto* result = new (std::nothrow) RecordingBackend;
    if (result == nullptr && reason != nullptr) {
      *reason = "recording backend allocation failed";
    }
    return result;
  }

  [[nodiscard]] bool validate_node(
      const ResidentNodeDescriptorV1& descriptor,
      const RoutedDomainDescriptorV1&, const char** reason) const noexcept
      override {
    if (reason != nullptr) *reason = nullptr;
    if (descriptor.inputs[0].shape[0] != 2) {
      if (reason != nullptr) *reason = "recording backend requires two rows";
      return false;
    }
    return true;
  }

  [[nodiscard]] KernelStatusV1 launch(
      const RoutedExpertLaunchV1& launch) noexcept override {
    ++launches;
    observed_routes = launch.route_count;
    for (std::size_t index = 0; index < launch.route_count; ++index) {
      observed_experts[index] = launch.routes[index].expert_id;
    }
    return result;
  }

  KernelStatusV1 result{KernelStatusV1::success};
  std::size_t launches{0};
  std::size_t observed_routes{0};
  std::array<std::uint32_t, 16> observed_experts{};
};

using RecordingAdapter = RoutedExpertActivationAdapterV1<RecordingBackend>;

constexpr std::array<TensorViewDescriptor, 4> kViews{{
    {"w13_weight", 0, 25'165'824, ScalarType::fp8_e4m3, 2,
     {4'096, 6'144, 0, 0}, {6'144, 1, 0, 0}},
    {"w13_weight_scale_inv", 25'165'824, 196'608, ScalarType::int32,
     2, {4'096, 12, 0, 0}, {1, 4'096, 0, 0}},
    {"w2_weight", 25'362'432, 12'582'912, ScalarType::fp8_e4m3, 2,
     {6'144, 2'048, 0, 0}, {2'048, 1, 0, 0}},
    {"w2_weight_scale_inv", 37'945'344, 98'304, ScalarType::int32, 2,
     {6'144, 4, 0, 0}, {1, 6'144, 0, 0}},
}};

constexpr PackageKernelDescriptor kPackage{
    "glm_moe_dsa.fp8_routed_expert.v1",
    "sm_121",
    "glm-moe-dsa-fp8-block128-e8m0-v1",
    38'043'648,
    20'480,
    kViews.data(),
    kViews.size(),
    4'096,
    2,
};

constexpr std::array<RuntimeTensorDescriptorV1, 3> kInputs{{
    {"hidden", 24'576, ScalarType::bf16, 2, {2, 6'144, 0, 0},
     {6'144, 1, 0, 0}},
    {"route_ids", 64, ScalarType::int32, 2, {2, 8, 0, 0},
     {8, 1, 0, 0}},
    {"route_weights", 64, ScalarType::fp32, 2, {2, 8, 0, 0},
     {8, 1, 0, 0}},
}};
constexpr std::array<RuntimeTensorDescriptorV1, 1> kOutputs{{
    {"routed_output", 24'576, ScalarType::bf16, 2,
     {2, 6'144, 0, 0}, {6'144, 1, 0, 0}},
}};
constexpr ResidentNodeDescriptorV1 kNode{
    "layer.3.routed_expert",
    "glm_moe_dsa.fp8_routed_expert.v1",
    "sm_121",
    12'582'912,
    256,
    kInputs.data(),
    kInputs.size(),
    kOutputs.data(),
    kOutputs.size(),
    nullptr,
    0,
    nullptr,
    0,
};
constexpr RoutedDomainDescriptorV1 kDomain{3, 0, 256, 8};

}  // namespace

int main() {
  try {
    const auto api = RecordingAdapter::descriptor(
        "mirage.glm_moe_dsa.recording_routed_expert.v1");
    require(api.abi_version == mirage::kernel_plugin_abi_v1 &&
                api.kernel_count == 1 && api.kernel_ids != nullptr &&
                std::string_view(api.kernel_ids[0]) ==
                    "glm_moe_dsa.fp8_routed_expert.v1" &&
                api.validate_package != nullptr && api.create != nullptr &&
                api.destroy != nullptr && api.validate_node != nullptr &&
                api.launch != nullptr,
            "formal routed Plugin descriptor differs");

    const char* reason = "stale";
    require(api.validate_package(&kPackage, &reason),
            "official Package descriptor was rejected");
    require(reason == nullptr, "successful Package validation kept stale reason");

    auto bad_view = kViews;
    bad_view[1].element_strides[0] = 12;
    auto bad_package = kPackage;
    bad_package.views = bad_view.data();
    require(!api.validate_package(&bad_package, &reason),
            "row-major scale impostor was accepted");
    require(reason != nullptr, "rejected Package omitted its diagnostic");

    bad_package = kPackage;
    bad_package.block_alignment = 256;
    require(!api.validate_package(&bad_package, &reason),
            "under-aligned Expert Block was accepted");

    bad_package = kPackage;
    bad_package.workspace_max_tokens = 0;
    require(!api.validate_package(&bad_package, &reason),
            "zero Package token bound was accepted");

    auto unsupported_package = kPackage;
    unsupported_package.workspace_max_tokens = 1;
    require(!api.validate_package(&unsupported_package, &reason),
            "backend-specific Package envelope was ignored");

    void* first_context = api.create(nullptr, &kPackage, &reason);
    void* second_context = api.create(nullptr, &kPackage, &reason);
    require(first_context != nullptr && second_context != nullptr &&
                first_context != second_context && reason == nullptr,
            "activation did not create isolated contexts");
    auto* first_backend = static_cast<RecordingBackend*>(first_context);
    auto* second_backend = static_cast<RecordingBackend*>(second_context);

    require(api.validate_node(first_context, &kNode, &kDomain, &reason),
            "official routed node was rejected");
    require(reason == nullptr, "successful node validation kept stale reason");
    require(!api.validate_node(nullptr, &kNode, &kDomain, &reason),
            "missing activation context was accepted");

    auto bad_inputs = kInputs;
    bad_inputs[1].element_strides[0] = 1;
    auto bad_node = kNode;
    bad_node.inputs = bad_inputs.data();
    require(!api.validate_node(first_context, &bad_node, &kDomain, &reason),
            "non-contiguous route-ID tensor was accepted");

    bad_node = kNode;
    bad_node.workspace_bytes = 20'480;
    require(!api.validate_node(first_context, &bad_node, &kDomain, &reason),
            "per-Expert workspace was confused with routed-node workspace");

    std::array<RoutedExpertBindingV1, 16> routes{};
    alignas(4'096) std::array<std::byte, 8 * 4'096> blocks{};
    for (std::size_t index = 0; index < routes.size(); ++index) {
      const auto expert = static_cast<std::uint32_t>(index % 8);
      routes[index] = RoutedExpertBindingV1{
          3, expert, expert + 4, 17, blocks.data() + expert * 4'096,
          38'043'648};
    }
    alignas(4) std::array<std::byte, 2> input{};
    alignas(4) std::array<std::byte, 1> route_ids{};
    alignas(4) std::array<std::byte, 1> route_weights{};
    alignas(4) std::array<std::byte, 2> output{};
    alignas(256) std::array<std::byte, 256> workspace{};
    std::array<const void*, 3> inputs{input.data(), route_ids.data(),
                                      route_weights.data()};
    std::array<void*, 1> outputs{output.data()};
    int stream_marker = 0;
    RoutedExpertLaunchV1 launch{
        &kNode,
        &kDomain,
        routes.data(),
        routes.size(),
        inputs.data(),
        outputs.data(),
        nullptr,
        nullptr,
        workspace.data(),
        12'582'912,
        2,
        11,
        23,
        &stream_marker,
    };
    require(api.launch(first_context, &launch) ==
                static_cast<std::int32_t>(KernelStatusV1::success),
            "valid two-token routed launch was rejected");
    require(first_backend->launches == 1 &&
                first_backend->observed_routes == 16 &&
                second_backend->launches == 0,
            "activation context state leaked between Package instances");
    for (std::size_t index = 0; index < routes.size(); ++index) {
      require(first_backend->observed_experts[index] == index % 8,
              "route order changed before the backend seam");
    }

    launch.route_count = 15;
    require(api.launch(first_context, &launch) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
            "partial second Top-8 row was accepted");
    require(first_backend->launches == 1,
            "invalid launch crossed the Plugin/backend seam");

    launch.route_count = routes.size();
    const auto original_second_expert = routes[1].expert_id;
    routes[1].expert_id = routes[0].expert_id;
    require(api.launch(first_context, &launch) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
            "duplicate Expert within one token was accepted");
    require(first_backend->launches == 1,
            "duplicate route crossed the Plugin/backend seam");
    routes[1].expert_id = original_second_expert;

    routes[15].layer_id = 4;
    require(api.launch(first_context, &launch) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
            "cross-layer Expert binding was accepted");

    routes[15].layer_id = 3;
    routes[15].device_block = nullptr;
    require(api.launch(first_context, &launch) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
            "route without a direct device Block was accepted");

    routes[15].device_block = blocks.data() + 7 * 4'096;
    routes[15].block_bytes = 37'757'952;
    require(api.launch(first_context, &launch) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
            "route with a source-layout Block size was accepted");

    routes[15].block_bytes = 38'043'648;
    routes[15].device_block = blocks.data() + 7 * 4'096 + 1;
    require(api.launch(first_context, &launch) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
            "misaligned direct device Block was accepted");

    routes[15].device_block = blocks.data() + 7 * 4'096;
    launch.workspace = workspace.data() + 1;
    require(api.launch(first_context, &launch) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
            "misaligned routed workspace was accepted");

    launch.workspace = workspace.data();
    launch.workspace_bytes = 20'480;
    require(api.launch(first_context, &launch) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
            "undersized routed workspace was accepted");

    require(api.launch(nullptr, &launch) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
            "launch without activation context was accepted");

    api.destroy(second_context);
    api.destroy(first_context);
    std::cout << "mirage_glm_moe_dsa_routed_expert_test: PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "mirage_glm_moe_dsa_routed_expert_test: FAIL: "
              << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
