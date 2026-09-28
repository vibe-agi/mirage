#include "mirage/backends/glm_moe_dsa_resident/contract.hpp"
#include "mirage/backends/glm_moe_dsa_resident/plugin.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string_view>

namespace backend = mirage::backends::glm_moe_dsa_resident;
using mirage::KernelStatusV1;
using mirage::ResidentLaunchV1;
using mirage::ResidentNodeDescriptorV1;
using mirage::ResidentOperandDescriptorV1;
using mirage::RuntimeTensorDescriptorV1;
using mirage::ScalarType;

namespace mirage::backends::glm_moe_dsa_resident::test_support {
extern int gate_launches;
extern int topk_launches;
extern int gate_preparations;
extern int topk_preparations;
extern bool fail_preparation;
extern void* current_context;
}  // namespace mirage::backends::glm_moe_dsa_resident::test_support

namespace {

void require(const bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

template <typename T = void>
T* address(const std::uintptr_t value) {
  return reinterpret_cast<T*>(value);
}

void test_plugin_advertises_only_complete_operations() {
  const auto& plugin = backend::resident_plugin();
  require(plugin.abi_version == mirage::kernel_plugin_abi_v1,
          "plugin ABI must remain v1");
  require(plugin.kernel_count == 2,
          "plugin must not advertise incomplete shared Expert");
  require(plugin.create != nullptr && plugin.destroy != nullptr &&
              plugin.launch != nullptr,
          "plugin must expose the complete Resident activation lifecycle");
  const char* reason = nullptr;
  require(plugin.create(nullptr, nullptr, 0, &reason) == nullptr &&
              reason != nullptr,
          "empty Router activation must fail closed");
  plugin.destroy(nullptr);
  require(std::string_view(plugin.kernel_ids[0]) ==
                  backend::router_gate_kernel_id &&
              std::string_view(plugin.kernel_ids[1]) ==
                  backend::router_topk_kernel_id,
          "plugin Router kernel order differs");
}

void test_plugin_validates_and_dispatches_gate() {
  RuntimeTensorDescriptorV1 input{
      "hidden",
      backend::hidden_size * 2,
      ScalarType::bf16,
      2,
      {1, static_cast<std::int64_t>(backend::hidden_size), 0, 0},
      {static_cast<std::int64_t>(backend::hidden_size), 1, 0, 0}};
  RuntimeTensorDescriptorV1 output{
      "logits",
      backend::routed_expert_count * 4,
      ScalarType::fp32,
      2,
      {1, static_cast<std::int64_t>(backend::routed_expert_count), 0, 0},
      {static_cast<std::int64_t>(backend::routed_expert_count), 1, 0, 0}};
  ResidentOperandDescriptorV1 weight{
      "weight",
      0,
      backend::routed_expert_count * backend::hidden_size * 2,
      ScalarType::bf16,
      2,
      {static_cast<std::int64_t>(backend::routed_expert_count),
       static_cast<std::int64_t>(backend::hidden_size), 0, 0},
      {static_cast<std::int64_t>(backend::hidden_size), 1, 0, 0}};
  ResidentNodeDescriptorV1 node{"layer.any.router-gate",
                                backend::router_gate_kernel_id,
                                backend::target_sm,
                                0,
                                256,
                                &input,
                                1,
                                &output,
                                1,
                                nullptr,
                                0,
                                &weight,
                                1};
  const void* inputs[]{address(0x0010'0000)};
  void* outputs[]{address(0x0050'0000)};
  const void* operands[]{address(0x0100'0000)};
  ResidentLaunchV1 launch{&node, inputs, outputs, nullptr, operands, nullptr,
                          1,     0,      0,       address(0x9000)};
  const auto& plugin = backend::resident_plugin();
  require(plugin.validate(&node, nullptr),
          "plugin must accept exact Gate descriptor");
  const ResidentNodeDescriptorV1* selected[]{&node, &node};
  const char* reason = "stale reason";
  auto context_owner = std::make_shared<int>(1);
  std::weak_ptr<int> retained_context = context_owner;
  backend::RouterActivationInput activation_input{
      address(0x1000), std::shared_ptr<const void>(context_owner, address(0x1000))};
  require(plugin.create(nullptr, selected, 2, &reason) == nullptr && reason != nullptr,
          "Router activation must require an explicit owned context");
  for (const auto& unowned : {
           std::shared_ptr<const void>{},
           std::shared_ptr<const void>(std::shared_ptr<const void>{}, address(0x1000))}) {
    const backend::RouterActivationInput invalid{address(0x1000), unowned};
    std::unique_ptr<void, mirage::DestroyResidentKernelV1> rejected(
        plugin.create(&invalid, selected, 2, &reason), plugin.destroy);
    require(rejected == nullptr && reason != nullptr &&
                backend::test_support::gate_preparations == 0 &&
                backend::test_support::topk_preparations == 0,
            "Router context owner must retain a control block before native preparation");
  }
  backend::test_support::current_context = address(0x7000);
  require(plugin.create(&activation_input, selected, 2, &reason) == nullptr &&
              reason != nullptr && backend::test_support::gate_preparations == 0 &&
              backend::test_support::topk_preparations == 0,
          "foreign activation context must fail before kernel preparation");
  backend::test_support::current_context = activation_input.expected_context;
  std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance(
      plugin.create(&activation_input, selected, 2, &reason), plugin.destroy);
  activation_input.context_owner = std::shared_ptr<const void>(context_owner, nullptr);
  std::unique_ptr<void, mirage::DestroyResidentKernelV1> second(
      plugin.create(&activation_input, selected, 1, &reason), plugin.destroy);
  require(instance != nullptr && second != nullptr &&
              instance.get() != second.get() && reason == nullptr,
          "each Router activation must own an independent instance");
  require(backend::test_support::gate_preparations == 2 &&
              backend::test_support::topk_preparations == 2 &&
              backend::test_support::gate_launches == 0 &&
              backend::test_support::topk_launches == 0,
          "each activation must prepare Router kernels once without launching");
  backend::test_support::fail_preparation = true;
  require(plugin.create(&activation_input, selected, 2, &reason) == nullptr &&
              reason != nullptr,
          "failed native preparation must not publish a Router instance");
  backend::test_support::fail_preparation = false;
  backend::test_support::current_context = address(0x7000);
  require(plugin.launch(instance.get(), &launch) ==
              static_cast<std::int32_t>(KernelStatusV1::launch_failure) &&
              backend::test_support::gate_launches == 0 &&
              backend::test_support::topk_launches == 0,
          "foreign launch context must fail before submitting Router work");
  backend::test_support::current_context = activation_input.expected_context;
  require(plugin.launch(nullptr, &launch) ==
              static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
          "launch without a Router activation must fail closed");
  require(plugin.launch(instance.get(), &launch) ==
              static_cast<std::int32_t>(KernelStatusV1::success) &&
              backend::test_support::gate_launches == 1 &&
              backend::test_support::topk_launches == 0,
          "plugin must dispatch Gate exactly once");

  node.kernel_id = backend::shared_expert_kernel_id;
  require(!plugin.validate(&node, nullptr),
          "plugin must reject unadvertised shared Expert");
  require(plugin.create(&activation_input, selected, 1, &reason) == nullptr &&
              reason != nullptr,
          "Router activation must reject an unadvertised node");
  require(plugin.launch(instance.get(), &launch) ==
              static_cast<std::int32_t>(
                  KernelStatusV1::incompatible_descriptor),
          "incompatible descriptor must fail before CUDA dispatch");
  context_owner.reset(); activation_input.context_owner.reset();
  require(!retained_context.expired(), "Router instance borrowed its context owner");
  instance.reset();
  require(!retained_context.expired(), "another Router instance lost its context owner");
  second.reset();
  require(retained_context.expired(), "Router instance leaked its context owner");
}

}  // namespace

int main() {
  test_plugin_advertises_only_complete_operations();
  test_plugin_validates_and_dispatches_gate();
  std::cout << "glm_moe_dsa resident Plugin contract tests passed\n";
  return 0;
}
