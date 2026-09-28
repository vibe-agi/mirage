#include "mirage/backends/glm_moe_dsa_resident/norm_plugin.hpp"
#include "cuda_dispatch.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <limits>
#include <new>
#include <string_view>

std::atomic_bool forbid_norm_heap{false};

void* operator new(const std::size_t bytes) {
  if (forbid_norm_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  if (void* value = std::malloc(bytes == 0 ? 1 : bytes)) return value;
  throw std::bad_alloc();
}
void* operator new[](const std::size_t bytes) { return ::operator new(bytes); }
void* operator new(const std::size_t bytes, const std::align_val_t alignment) {
  if (forbid_norm_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  void* value = nullptr;
  if (::posix_memalign(&value, static_cast<std::size_t>(alignment), bytes == 0 ? 1 : bytes) == 0) {
    return value;
  }
  throw std::bad_alloc();
}
void* operator new[](const std::size_t bytes, const std::align_val_t alignment) {
  return ::operator new(bytes, alignment);
}
void operator delete(void* value) noexcept { std::free(value); }
void operator delete[](void* value) noexcept { std::free(value); }
void operator delete(void* value, std::size_t) noexcept { std::free(value); }
void operator delete[](void* value, std::size_t) noexcept { std::free(value); }
void operator delete(void* value, std::align_val_t) noexcept { std::free(value); }
void operator delete[](void* value, std::align_val_t) noexcept { std::free(value); }
void operator delete(void* value, std::size_t, std::align_val_t) noexcept { std::free(value); }
void operator delete[](void* value, std::size_t, std::align_val_t) noexcept { std::free(value); }

namespace backend = mirage::backends::glm_moe_dsa_resident;
namespace native = backend::norm_detail;
using mirage::KernelStatusV1;
using mirage::ResidentLaunchV1;
using mirage::ResidentNodeDescriptorV1;
using mirage::ResidentOperandDescriptorV1;
using mirage::RuntimeTensorDescriptorV1;
using mirage::ScalarType;

namespace {

void require(const bool condition, const char* reason) {
  if (!condition) {
    std::cerr << "FAIL: " << reason << '\n';
    std::exit(EXIT_FAILURE);
  }
}

void* address(const std::uintptr_t value) {
  return reinterpret_cast<void*>(value);
}

void* current = address(0x1000);
int preparations = 0;
int launches = 0;
bool fail_preparation = false;
KernelStatusV1 launch_result = KernelStatusV1::success;
native::Operation last_operation = native::Operation::unsupported;
ResidentLaunchV1 last_launch{};

constexpr std::array ids{
    "glm_moe_dsa.initialize_residual_rmsnorm.v1",
    "glm_moe_dsa.input_residual_rmsnorm.v1",
    "glm_moe_dsa.post_attention_residual_rmsnorm.v1",
    "glm_moe_dsa.final_rmsnorm.v1"};

RuntimeTensorDescriptorV1 tensor(const char* id, std::int64_t rows = 1) {
  return {id, static_cast<std::size_t>(rows) * 12288, ScalarType::bf16, 2,
          {rows, 6144, 0, 0}, {6144, 1, 0, 0}};
}

struct Node final {
  std::array<RuntimeTensorDescriptorV1, 2> inputs{tensor("hidden"), tensor("residual")};
  RuntimeTensorDescriptorV1 output = tensor("normalized");
  RuntimeTensorDescriptorV1 residual = tensor("residual");
  ResidentOperandDescriptorV1 gamma{
      "gamma", 0, 12288, ScalarType::bf16, 1, {6144, 0, 0, 0}, {1, 0, 0, 0}};
  ResidentNodeDescriptorV1 descriptor;

  explicit Node(const std::size_t index, const std::int64_t rows = 1)
      : inputs{tensor("hidden", rows), tensor("residual", rows)},
        output(tensor("normalized", rows)), residual(tensor("residual", rows)),
        descriptor{"layer.norm", ids[index], "sm_121", 0, 256,
                   inputs.data(), index == 3 ? 2U : 1U, &output, 1,
                   index == 3 ? nullptr : &residual, index == 3 ? 0U : 1U,
                   &gamma, 1} {}
};

struct Request final {
  const void* inputs[2]{address(0x10000), address(0x30000)};
  void* outputs[1]{address(0x20000)};
  void* state[1]{address(0x30000)};
  const void* operands[1]{address(0x40000)};
  ResidentLaunchV1 value;
  explicit Request(Node& node)
      : value{&node.descriptor, inputs, outputs,
              node.descriptor.mutable_state_count == 0 ? nullptr : state,
              operands, nullptr, 1, 7, 19, address(0x9000)} {}
};

void test_capacity_five_accepts_bounded_launches() {
  const auto& plugin = backend::norm_plugin();
  backend::NormActivationInput input{current, std::make_shared<int>(1)};
  for (std::size_t kind = 0; kind < ids.size(); ++kind) {
    Node m2(kind, 2);
    require(m2.inputs[0].bytes == 24576 && m2.inputs[0].shape[0] == 2 &&
                m2.inputs[1].bytes == 24576 && m2.output.bytes == 24576 &&
                m2.output.shape[0] == 2 && m2.residual.bytes == 24576 &&
                plugin.validate(&m2.descriptor, nullptr),
            "exact M2 RMSNorm descriptor was rejected or has the wrong extent");
    const ResidentNodeDescriptorV1* selected_m2[]{&m2.descriptor};
    std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance_m2(
        plugin.create(&input, selected_m2, 1, nullptr), plugin.destroy);
    require(instance_m2 != nullptr, "M2 RMSNorm activation failed");
    Request request_m2(m2);
    request_m2.value.tokens = 2;
    require(plugin.launch(instance_m2.get(), &request_m2.value) == 0 &&
                last_launch.tokens == 2,
            "exact M2 RMSNorm launch was rejected or changed");
    request_m2.value.tokens = 3;
    require(plugin.launch(instance_m2.get(), &request_m2.value) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
            "M2 RMSNorm launch exceeded its descriptor capacity");
    Node node(kind, 5);
    require(plugin.validate(&node.descriptor, nullptr), "M5 RMSNorm descriptor was rejected");
    const ResidentNodeDescriptorV1* selected[]{&node.descriptor};
    std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance(
        plugin.create(&input, selected, 1, nullptr), plugin.destroy);
    require(instance != nullptr, "M5 RMSNorm activation failed");
    Request request(node);
    for (const std::size_t tokens : {2U, 5U}) {
      request.value.tokens = tokens;
      require(plugin.launch(instance.get(), &request.value) == 0 && last_launch.tokens == tokens,
              "bounded RMSNorm launch was rejected or changed");
    }
    request.value.tokens = 6;
    require(plugin.launch(instance.get(), &request.value) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
            "RMSNorm launch exceeded descriptor capacity");
  }
}

void test_plan_bindings_share_an_owned_prepared_activation() {
  const auto& plugin = backend::norm_plugin();
  require(plugin.abi_version == 1 && plugin.kernel_count == ids.size(),
          "RMSNorm must expose exactly the four existing v1 kernel IDs");
  std::array nodes{Node(0), Node(1), Node(2), Node(3)};
  std::array<const ResidentNodeDescriptorV1*, 4> selected{};
  for (std::size_t index = 0; index < nodes.size(); ++index) {
    selected[index] = &nodes[index].descriptor;
    require(std::string_view(plugin.kernel_ids[index]) == ids[index] &&
                plugin.validate(selected[index], nullptr),
            "Plugin rejected an exact Adapter RMSNorm binding");
  }
  auto owner = std::make_shared<int>(1);
  std::weak_ptr<int> lifetime = owner;
  backend::NormActivationInput input{current, owner};
  const char* reason = "stale reason";
  std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance(
      plugin.create(&input, selected.data(), selected.size(), &reason), plugin.destroy);
  require(instance != nullptr && reason == nullptr && preparations == 1 && launches == 0,
          "one activation must prepare all selected norms before launch");
  owner.reset();
  input.context_owner.reset();
  require(!lifetime.expired(), "norm activation borrowed its context owner");
  const void* inputs[]{address(0x10000), address(0x30000)};
  void* outputs[]{address(0x20000)};
  void* state[]{address(0x30000)};
  const void* operands[]{address(0x40000)};
  for (std::size_t index = 0; index < nodes.size(); ++index) {
    ResidentLaunchV1 request{selected[index], inputs, outputs,
                            index == 3 ? nullptr : state, operands, nullptr,
                            1, index + 5, index + 11, address(0x9000 + index)};
    require(plugin.launch(instance.get(), &request) == 0 &&
                last_operation == static_cast<native::Operation>(index) &&
                last_launch.inputs == inputs && last_launch.outputs == outputs &&
                last_launch.mutable_state == request.mutable_state &&
                last_launch.session_id == request.session_id &&
                last_launch.position == request.position &&
                last_launch.stream == request.stream,
            "RMSNorm dispatch changed Plan pointer order/session/position/stream");
  }
  require(preparations == 1 && launches == 4, "launch repeated native preparation");
  instance.reset();
  require(lifetime.expired(), "norm activation leaked context ownership");
  plugin.destroy(nullptr);
}

void test_invalid_bindings_never_prepare_native_code() {
  const auto& plugin = backend::norm_plugin();
  auto owner = std::make_shared<int>(1);
  backend::NormActivationInput input{current, owner};
  using Change = void (*)(Node&);
  const std::array<Change, 22> changes{
      [](Node& node) { node.descriptor.kernel_id = "unknown.norm.v1"; },
      [](Node& node) { node.descriptor.operation_id = ""; },
      [](Node& node) { node.descriptor.target_sm = "sm_120"; },
      [](Node& node) { node.descriptor.workspace_bytes = 1; },
      [](Node& node) { node.descriptor.workspace_alignment = 16; },
      [](Node& node) { node.descriptor.inputs = nullptr; },
      [](Node& node) { ++node.descriptor.input_count; },
      [](Node& node) { node.inputs[0].shape[0] = 2; },
      [](Node& node) { node.inputs[0].shape[1] = 4096; },
      [](Node& node) { node.inputs[0].element_strides[1] = 2; },
      [](Node& node) { node.inputs[0].dtype = ScalarType::fp32; },
      [](Node& node) { node.inputs[0].bytes = 0; },
      [](Node& node) { node.descriptor.outputs = nullptr; },
      [](Node& node) { node.descriptor.output_count = 2; },
      [](Node& node) { node.output.dtype = ScalarType::fp16; },
      [](Node& node) { node.gamma.rank = 2; },
      [](Node& node) { node.gamma.offset = 2; },
      [](Node& node) { node.gamma.bytes = 6144; },
      [](Node& node) { node.gamma.element_strides[0] = 2; },
      [](Node& node) { node.descriptor.resident_operand_count = 0; },
      [](Node& node) {
        node.descriptor.mutable_state_count = node.descriptor.input_count == 2 ? 1 : 0;
      },
      [](Node& node) {
        if (node.descriptor.input_count == 2) node.inputs[1].dtype = ScalarType::fp32;
        else node.residual.dtype = ScalarType::fp32;
      }};
  const int before = preparations;
  for (std::size_t kind = 0; kind < 4; ++kind) {
    for (const auto change : changes) {
      Node node(kind);
      change(node);
      const char* reason = nullptr;
      require(!plugin.validate(&node.descriptor, &reason) && reason != nullptr,
              "unsupported RMSNorm descriptor was accepted");
      const ResidentNodeDescriptorV1* selected[]{&node.descriptor};
      require(plugin.create(&input, selected, 1, &reason) == nullptr && reason != nullptr,
              "unsupported RMSNorm activation was published");
    }
  }
  require(preparations == before, "bad descriptors reached native preparation");
}

void test_invalid_launch_ranges_never_submit_work() {
  const auto& plugin = backend::norm_plugin();
  backend::NormActivationInput input{current, std::make_shared<int>(1)};
  using Change = void (*)(Request&);
  const std::array<Change, 12> changes{
      [](Request& request) { request.inputs[0] = nullptr; },
      [](Request& request) { request.outputs[0] = nullptr; },
      [](Request& request) { request.operands[0] = nullptr; },
      [](Request& request) { request.inputs[0] = address(0x10002); },
      [](Request& request) { request.outputs[0] = address(0x20002); },
      [](Request& request) { request.operands[0] = address(0x40002); },
      [](Request& request) { request.outputs[0] = address(0x10010); },
      [](Request& request) { request.outputs[0] = address(0x30010); },
      [](Request& request) { request.outputs[0] = address(0x40010); },
      [](Request& request) {
        request.inputs[0] = address(std::numeric_limits<std::uintptr_t>::max() - 15);
      },
      [](Request& request) { request.value.tokens = 2; },
      [](Request& request) { request.value.stream = nullptr; }};
  for (std::size_t kind = 0; kind < 4; ++kind) {
    Node node(kind);
    const ResidentNodeDescriptorV1* selected[]{&node.descriptor};
    std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance(
        plugin.create(&input, selected, 1, nullptr), plugin.destroy);
    require(instance != nullptr, "launch negative test could not activate");
    const int before = launches;
    for (const auto change : changes) {
      Request request(node);
      change(request);
      require(plugin.launch(instance.get(), &request.value) ==
                  static_cast<std::int32_t>(KernelStatusV1::invalid_launch) &&
                  launches == before,
              "invalid RMSNorm pointer range/extent reached CUDA dispatch");
    }
    Request request(node);
    if (kind == 3) request.inputs[1] = nullptr;
    else request.state[0] = nullptr;
    require(plugin.launch(instance.get(), &request.value) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch) &&
                launches == before,
            "missing residual pointer reached CUDA dispatch");
    request.value.descriptor = nullptr;
    require(plugin.launch(instance.get(), &request.value) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
            "missing launch descriptor used the wrong error");
  }
}

void test_context_failure_lifetime_and_allocation_free_launches() {
  const auto& plugin = backend::norm_plugin();
  Node node(0);
  const ResidentNodeDescriptorV1* selected[]{&node.descriptor};
  auto owner = std::make_shared<int>(1);
  std::weak_ptr<int> lifetime = owner;
  backend::NormActivationInput input{current, owner};
  const char* reason = nullptr;
  const int before = preparations;
  require(plugin.create(nullptr, selected, 1, &reason) == nullptr && reason != nullptr,
          "missing activation input was accepted");
  for (const auto& unowned : {
           std::shared_ptr<const void>{},
           std::shared_ptr<const void>(std::shared_ptr<const void>{}, address(0x1000))}) {
    backend::NormActivationInput invalid{current, unowned};
    require(plugin.create(&invalid, selected, 1, &reason) == nullptr && reason != nullptr,
            "context without a retaining control block was accepted");
  }
  input.expected_context = nullptr;
  require(plugin.create(&input, selected, 1, &reason) == nullptr,
          "missing expected context was accepted");
  input.expected_context = address(0x2000);
  require(plugin.create(&input, selected, 1, &reason) == nullptr,
          "foreign activation context was accepted");
  input.expected_context = current;
  require(plugin.create(&input, nullptr, 1, &reason) == nullptr &&
              plugin.create(&input, selected, 0, &reason) == nullptr && preparations == before,
          "invalid activation reached native preparation");
  fail_preparation = true;
  require(plugin.create(&input, selected, 1, &reason) == nullptr && reason != nullptr,
          "failed preparation published an instance");
  fail_preparation = false;
  forbid_norm_heap.store(true);
  void* rejected = plugin.create(&input, selected, 1, &reason);
  forbid_norm_heap.store(false);
  require(rejected == nullptr && reason != nullptr,
          "factory allocation failure escaped its noexcept boundary");
  input.context_owner = std::shared_ptr<const void>(owner, nullptr);
  std::unique_ptr<void, mirage::DestroyResidentKernelV1> first(
      plugin.create(&input, selected, 1, &reason), plugin.destroy);
  input.context_owner = std::shared_ptr<const void>(owner, current);
  std::unique_ptr<void, mirage::DestroyResidentKernelV1> second(
      plugin.create(&input, selected, 1, &reason), plugin.destroy);
  require(first != nullptr && second != nullptr && first.get() != second.get(),
          "owning aliases must produce independent activation instances");
  Request request(node);
  const int launched_before = launches;
  current = address(0x2000);
  require(plugin.launch(first.get(), &request.value) ==
              static_cast<std::int32_t>(KernelStatusV1::launch_failure) &&
              launches == launched_before,
          "foreign launch context submitted work");
  current = input.expected_context;
  launch_result = KernelStatusV1::launch_failure;
  require(plugin.launch(first.get(), &request.value) ==
              static_cast<std::int32_t>(KernelStatusV1::launch_failure),
          "native launch failure was swallowed");
  launch_result = KernelStatusV1::success;
  const int prepared = preparations;
  forbid_norm_heap.store(true);
  for (std::uint64_t position = 0; position < 1000; ++position) {
    request.value.position = position;
    request.value.session_id = position % 2;
    require(plugin.launch(position % 2 == 0 ? first.get() : second.get(), &request.value) == 0 &&
                last_operation == native::Operation::initialize &&
                last_launch.position == position && last_launch.session_id == position % 2,
            "initial norm skipped a token or retained per-session state");
  }
  forbid_norm_heap.store(false);
  require(preparations == prepared, "online norm re-prepared CUDA kernels");
  owner.reset(); input.context_owner.reset();
  first.reset();
  require(!lifetime.expired(), "one instance destroyed a sibling's context owner");
  second.reset();
  require(lifetime.expired(), "failed/successful activations leaked context ownership");
}

}  // namespace

namespace mirage::backends::glm_moe_dsa_resident::norm_detail {
void* current_context() noexcept { return current; }
KernelStatusV1 prepare() noexcept {
  ++preparations;
  return fail_preparation ? KernelStatusV1::launch_failure : KernelStatusV1::success;
}
KernelStatusV1 launch(const Operation operation, const ResidentLaunchV1& request) noexcept {
  ++launches;
  last_operation = operation;
  last_launch = request;
  return launch_result;
}
}  // namespace mirage::backends::glm_moe_dsa_resident::norm_detail

int main() {
  test_plan_bindings_share_an_owned_prepared_activation();
  test_invalid_bindings_never_prepare_native_code();
  test_invalid_launch_ranges_never_submit_work();
  test_context_failure_lifetime_and_allocation_free_launches();
  test_capacity_five_accepts_bounded_launches();
  std::cout << "glm_moe_dsa norm Plugin contract tests passed\n";
  return 0;
}
