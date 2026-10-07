// CUDA-independent admission test for the native routed Expert descriptor.
// The node output is the owner partial consumed by the TP2 FP32 all-reduce;
// ffn_finish performs the BF16 shared/residual cast only after that reduce.
#include "mirage/backends/deepseek_v41_ffn/nvfp4_plugin.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>

namespace {

using mirage::PackageKernelDescriptor;
using mirage::ResidentNodeDescriptorV1;
using mirage::RuntimeTensorDescriptorV1;
using mirage::ScalarType;
using mirage::RoutedDomainDescriptorV1;

constexpr std::size_t kProjectionSpan = 6'635'528;
constexpr std::size_t kWeightBytes = 5'898'240;
constexpr std::size_t kScaleBytes = 737'280;
constexpr std::size_t kSlotBytes = 19'910'656;
constexpr std::size_t kWorkspaceBytes = 11'149'568;
constexpr std::size_t kHidden = 5'120;
constexpr std::size_t kTopK = 6;

struct Fixture final {
  std::array<mirage::TensorViewDescriptor, 12> views{};
  PackageKernelDescriptor package{};
  std::array<RuntimeTensorDescriptorV1, 3> inputs{};
  RuntimeTensorDescriptorV1 output{};
  ResidentNodeDescriptorV1 node{};
  RoutedDomainDescriptorV1 domain{0, 0, 384, kTopK};
};

Fixture fixture() {
  Fixture f{};
  constexpr const char* roles[] = {
      "w1_weight_fp4", "w1_scale_e4m3", "w1_weight_scale_2", "w1_input_scale",
      "w2_weight_fp4", "w2_scale_e4m3", "w2_weight_scale_2", "w2_input_scale",
      "w3_weight_fp4", "w3_scale_e4m3", "w3_weight_scale_2", "w3_input_scale"};
  for (std::size_t i = 0; i < f.views.size(); ++i) {
    const auto kind = i % 4;
    const auto base = (i / 4) * kProjectionSpan;
    const auto offset = base + (kind == 0 ? 0 : kind == 1 ? kWeightBytes :
                                             kind == 2 ? 6'635'520 : 6'635'524);
    const bool w2 = i / 4 == 1;
    auto& view = f.views[i];
    view.role = roles[i];
    view.offset = offset;
    view.bytes = kind == 0 ? kWeightBytes : kind == 1 ? kScaleBytes : 4;
    view.dtype = kind == 0 ? ScalarType::nvfp4_packed :
                 kind == 1 ? ScalarType::uint8 : ScalarType::fp32;
    view.rank = kind < 2 ? 2U : 1U;
    view.shape[0] = kind < 2 ? (w2 ? 5120 : 2304) : 1;
    view.shape[1] = kind == 0 ? (w2 ? 1152 : 5120) :
                    kind == 1 ? (w2 ? 144 : 320) : 0;
    view.element_strides[0] = kind == 0 ? (w2 ? 1152 : 5120) :
                              kind == 1 ? (w2 ? 144 : 320) : 1;
    view.element_strides[1] = kind < 2 ? 1 : 0;
  }
  f.package = {"deepseek_v41.nvfp4_routed_expert.v1", "sm_121",
               "nvfp4-e2m1-e4m3-group16-w4a4-v1", kSlotBytes, kWorkspaceBytes,
               f.views.data(), f.views.size(), 4096, 2};
  f.inputs = {
      RuntimeTensorDescriptorV1{"hidden", 2 * kHidden * sizeof(std::uint16_t),
                                ScalarType::bf16, 2, {2, static_cast<std::int64_t>(kHidden), 0, 0},
                                {static_cast<std::int64_t>(kHidden), 1, 0, 0}},
      RuntimeTensorDescriptorV1{"route_ids", 2 * kTopK * sizeof(std::int32_t),
                                ScalarType::int32, 2, {2, static_cast<std::int64_t>(kTopK), 0, 0},
                                {static_cast<std::int64_t>(kTopK), 1, 0, 0}},
      RuntimeTensorDescriptorV1{"route_weights", 2 * kTopK * sizeof(float),
                                ScalarType::fp32, 2, {2, static_cast<std::int64_t>(kTopK), 0, 0},
                                {static_cast<std::int64_t>(kTopK), 1, 0, 0}},
  };
  // This is deliberately FP32: Plan routed buffers are [tokens, 5120] FP32
  // and ffn_finish reads the all-reduced partial before BF16 rounding.
  f.output = {"routed_partial", 2 * kHidden * sizeof(float), ScalarType::fp32,
              2, {2, static_cast<std::int64_t>(kHidden), 0, 0},
              {static_cast<std::int64_t>(kHidden), 1, 0, 0}};
  f.node = {"layer.0.experts", "deepseek_v41.nvfp4_routed_expert.v1", "sm_121",
            2 * kWorkspaceBytes, 256, f.inputs.data(), f.inputs.size(), &f.output, 1,
            nullptr, 0, nullptr, 0};
  return f;
}

bool admitted(const mirage::RoutedExpertKernelPluginV1& plugin, void* instance,
              ResidentNodeDescriptorV1& node, RoutedDomainDescriptorV1& domain) {
  return plugin.validate_node(instance, &node, &domain, nullptr);
}

}  // namespace

int main() {
  const auto& plugin = mirage::backends::deepseek_v41_ffn::nvfp4_routed_plugin();
  auto f = fixture();
  if (!plugin.validate_package(&f.package, nullptr)) return 1;
  void* instance = plugin.create(nullptr, &f.package, nullptr);
  if (instance == nullptr) return 2;
  if (!admitted(plugin, instance, f.node, f.domain)) return 3;

  // A BF16 output would truncate each owner's partial before the collective;
  // exact byte accounting must reject it rather than reinterpret the buffer.
  const auto saved_dtype = f.output.dtype;
  const auto saved_bytes = f.output.bytes;
  f.output.dtype = ScalarType::bf16;
  if (admitted(plugin, instance, f.node, f.domain)) return 4;
  f.output.dtype = saved_dtype;
  f.output.bytes = 2 * kHidden * sizeof(std::uint16_t);
  if (admitted(plugin, instance, f.node, f.domain)) return 5;
  f.output.bytes = saved_bytes;
  if (!admitted(plugin, instance, f.node, f.domain)) return 6;

  plugin.destroy(instance);
  std::cout << "mirage_deepseek_v41_nvfp4_descriptor_contract_test: PASS\n";
  return 0;
}
