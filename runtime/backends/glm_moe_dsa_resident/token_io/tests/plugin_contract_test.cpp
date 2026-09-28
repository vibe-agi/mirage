#include "mirage/backends/glm_moe_dsa_resident/token_io_plugin.hpp"
#include "cuda_dispatch.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <string_view>

std::atomic_bool forbid_token_io_heap{false};
void* operator new(std::size_t bytes) {
  if (forbid_token_io_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  if (void* value = std::malloc(bytes == 0 ? 1 : bytes)) return value;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_token_io_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  void* value = nullptr;
  if (::posix_memalign(&value, static_cast<std::size_t>(alignment), bytes == 0 ? 1 : bytes) == 0) return value;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) { return ::operator new(bytes, alignment); }
void operator delete(void* value) noexcept { std::free(value); }
void operator delete[](void* value) noexcept { std::free(value); }
void operator delete(void* value, std::size_t) noexcept { std::free(value); }
void operator delete[](void* value, std::size_t) noexcept { std::free(value); }
void operator delete(void* value, std::align_val_t) noexcept { std::free(value); }
void operator delete[](void* value, std::align_val_t) noexcept { std::free(value); }
void operator delete(void* value, std::size_t, std::align_val_t) noexcept { std::free(value); }
void operator delete[](void* value, std::size_t, std::align_val_t) noexcept { std::free(value); }

namespace backend = mirage::backends::glm_moe_dsa_resident;
namespace native = backend::token_io_detail;
using mirage::KernelStatusV1;
using mirage::ResidentLaunchV1;
using mirage::ResidentNodeDescriptorV1;
using mirage::ResidentOperandDescriptorV1;
using mirage::RuntimeTensorDescriptorV1;
using mirage::ScalarType;

namespace {
void require(bool value, const char* reason) {
  if (!value) { std::cerr << "FAIL: " << reason << '\n'; std::exit(EXIT_FAILURE); }
}
void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }
void* current = address(0x1000);
int preparations = 0;
int launches = 0;
bool fail_prepare = false;
KernelStatusV1 launch_status = KernelStatusV1::success;
native::Operation last_operation = native::Operation::unsupported;
ResidentLaunchV1 last_request{};

RuntimeTensorDescriptorV1 token(const char* id, std::int64_t rows = 1) {
  return {id, static_cast<std::size_t>(rows) * 8, ScalarType::int64, 1,
          {rows, 0, 0, 0}, {1, 0, 0, 0}};
}
RuntimeTensorDescriptorV1 row(const char* id, std::int64_t width, std::int64_t rows = 1) {
  return {id, static_cast<std::size_t>(rows * width) * 2, ScalarType::bf16, 2,
          {rows, width, 0, 0}, {width, 1, 0, 0}};
}
struct Node {
  RuntimeTensorDescriptorV1 input, output;
  ResidentOperandDescriptorV1 weight{
      "resident.embedding.weight", 256, 1903165440, ScalarType::bf16, 2,
      {154880, 6144, 0, 0}, {6144, 1, 0, 0}};
  ResidentNodeDescriptorV1 descriptor;
  explicit Node(bool embedding, std::int64_t rows = 1)
      : input(embedding ? token("input.token_ids", rows) : row("output.logits", 154880, rows)),
        output(embedding ? row("activation.embedding", 6144, rows) : token("output.greedy_token", rows)),
        descriptor{embedding ? "model.embedding" : "model.greedy_argmax",
                   embedding ? "glm_moe_dsa.embedding.v1" : "glm_moe_dsa.greedy_argmax.v1",
                   "sm_121", 0, 256, &input, 1, &output, 1, nullptr, 0,
                   embedding ? &weight : nullptr, embedding ? 1U : 0U} {}
};

struct Request {
  const void* inputs[1]{address(0x10000)};
  void* outputs[1]{address(0x90000000)};
  const void* operands[1]{address(0x1000000)};
  ResidentLaunchV1 value;
  explicit Request(Node& node)
      : value{&node.descriptor, inputs, outputs, nullptr,
              node.descriptor.resident_operand_count ? operands : nullptr,
              nullptr, 1, 7, 19, address(0x9000)} {}
};

void test_embedding_accepts_capacity_five_and_bounded_launches() {
  const auto& plugin = backend::token_io_plugin();
  Node m2(true, 2);
  require(m2.input.bytes == 16 && m2.input.shape[0] == 2 &&
              m2.output.bytes == 24576 && m2.output.shape[0] == 2 &&
              plugin.validate(&m2.descriptor, nullptr),
          "exact M2 embedding descriptor was rejected or has the wrong extent");
  backend::TokenIoActivationInput input{current, std::make_shared<int>(1)};
  const ResidentNodeDescriptorV1* selected_m2[]{&m2.descriptor};
  std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance_m2(
      plugin.create(&input, selected_m2, 1, nullptr), plugin.destroy);
  require(instance_m2 != nullptr, "M2 embedding activation failed");
  Request request_m2(m2);
  request_m2.value.tokens = 2;
  require(plugin.launch(instance_m2.get(), &request_m2.value) == 0 &&
              last_request.tokens == 2,
          "exact M2 embedding launch was rejected or changed");
  request_m2.value.tokens = 3;
  require(plugin.launch(instance_m2.get(), &request_m2.value) ==
              static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
          "M2 embedding launch exceeded its descriptor capacity");
  Node node(true, 5);
  require(plugin.validate(&node.descriptor, nullptr), "M5 embedding descriptor was rejected");
  const ResidentNodeDescriptorV1* selected[]{&node.descriptor};
  std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance(
      plugin.create(&input, selected, 1, nullptr), plugin.destroy);
  require(instance != nullptr, "M5 embedding activation failed");
  Request request(node);
  for (const std::size_t tokens : {2U, 5U}) {
    request.value.tokens = tokens;
    require(plugin.launch(instance.get(), &request.value) == 0 && last_request.tokens == tokens,
            "bounded embedding launch was rejected or changed");
  }
  request.value.tokens = 6;
  require(plugin.launch(instance.get(), &request.value) ==
              static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
          "embedding launch exceeded its descriptor capacity");
  Node greedy(false, 2);
  require(!plugin.validate(&greedy.descriptor, nullptr), "batched greedy descriptor was accepted");
}

void test_actual_plan_descriptors_activate_with_retained_context() {
  const auto& plugin = backend::token_io_plugin();
  require(plugin.abi_version == 1 && plugin.kernel_count == 2,
          "Token I/O must expose exactly its two v1 operations");
  Node embedding(true), greedy(false);
  const ResidentNodeDescriptorV1* selected[]{&embedding.descriptor, &greedy.descriptor};
  for (std::size_t index = 0; index < 2; ++index) {
    const char* reason = "stale";
    require(std::string_view(plugin.kernel_ids[index]) == selected[index]->kernel_id &&
                plugin.validate(selected[index], &reason) && reason == nullptr,
            "exact Adapter token I/O descriptor was rejected");
  }
  auto owner = std::make_shared<int>(1);
  std::weak_ptr<int> lifetime = owner;
  backend::TokenIoActivationInput input{current, owner};
  const char* reason = "stale";
  std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance(
      plugin.create(&input, selected, 2, &reason), plugin.destroy);
  require(instance != nullptr && reason == nullptr && preparations == 1 && launches == 0,
          "token I/O activation did not prepare its AOT kernels");
  owner.reset(); input.context_owner.reset();
  require(!lifetime.expired(), "activation borrowed its context owner");
  instance.reset();
  require(lifetime.expired(), "activation did not release the context owner");
  plugin.destroy(nullptr);
}

void test_only_complete_contiguous_plan_descriptors_prepare() {
  const auto& plugin = backend::token_io_plugin();
  backend::TokenIoActivationInput input{current, std::make_shared<int>(1)};
  using Change = void (*)(Node&);
  const std::array<Change, 16> changes{
      [](Node& n) { n.descriptor.kernel_id = "unknown"; },
      [](Node& n) { n.descriptor.operation_id = ""; },
      [](Node& n) { n.descriptor.target_sm = "sm_120"; },
      [](Node& n) { n.descriptor.workspace_bytes = 1; },
      [](Node& n) { n.descriptor.workspace_alignment = 1; },
      [](Node& n) { n.descriptor.input_count = 2; },
      [](Node& n) { n.descriptor.inputs = nullptr; },
      [](Node& n) { n.descriptor.output_count = 0; },
      [](Node& n) { n.descriptor.outputs = nullptr; },
      [](Node& n) { n.descriptor.mutable_state_count = 1; },
      [](Node& n) { n.input.dtype = ScalarType::int32; },
      [](Node& n) { n.input.shape[0] = 2; },
      [](Node& n) { n.input.element_strides[0] = 0; },
      [](Node& n) { n.output.bytes += 2; },
      [](Node& n) { n.output.shape[3] = 1; },
      [](Node& n) { n.output.element_strides[3] = 1; }};
  const auto reject = [&](Node& node) {
    const int before = preparations;
    const char* reason = nullptr;
    require(!plugin.validate(&node.descriptor, &reason) && reason != nullptr,
            "invalid token I/O descriptor was accepted");
    const ResidentNodeDescriptorV1* selected[]{&node.descriptor};
    require(plugin.create(&input, selected, 1, &reason) == nullptr && reason != nullptr &&
                preparations == before, "invalid metadata reached native preparation");
  };
  for (bool embedding : {true, false}) {
    for (auto change : changes) { Node node(embedding); change(node); reject(node); }
  }
  const std::array<Change, 9> weight_changes{
      [](Node& n) { n.descriptor.resident_operands = nullptr; },
      [](Node& n) { n.descriptor.resident_operand_count = 0; },
      [](Node& n) { n.weight.offset = 1; },
      [](Node& n) { n.weight.offset = std::numeric_limits<std::size_t>::max() - 1; },
      [](Node& n) { n.weight.shape[0] = 0; },
      [](Node& n) { n.weight.shape[0] = std::numeric_limits<std::int64_t>::max(); },
      [](Node& n) { n.weight.element_strides[0] = 6143; },
      [](Node& n) { n.weight.bytes -= 2; },
      [](Node& n) { n.output = row("different-width", 3072); }};
  for (auto change : weight_changes) { Node node(true); change(node); reject(node); }
  Node greedy(false);
  greedy.descriptor.resident_operand_count = 1; reject(greedy);
  greedy.descriptor.resident_operand_count = 0;
  greedy.input.shape[1] = -1; reject(greedy);
  Node tiny(true);
  tiny.weight.shape[0] = 3; tiny.weight.shape[1] = 5;
  tiny.weight.element_strides[0] = 5; tiny.weight.bytes = 30;
  tiny.output = row("tiny-hidden", 5);
  require(plugin.validate(&tiny.descriptor, nullptr), "compatible dimensions were hardcoded to the first Target");
  greedy.input = row("tiny-logits", 7);
  require(plugin.validate(&greedy.descriptor, nullptr), "compatible vocabulary size was hardcoded");
}

void test_launch_rejects_bad_ranges_before_submission_and_accepts_adjacency() {
  const auto& plugin = backend::token_io_plugin();
  backend::TokenIoActivationInput input{current, std::make_shared<int>(1)};
  for (bool embedding : {true, false}) {
    Node node(embedding);
    const ResidentNodeDescriptorV1* selected[]{&node.descriptor};
    std::unique_ptr<void, mirage::DestroyResidentKernelV1> instance(
        plugin.create(&input, selected, 1, nullptr), plugin.destroy);
    require(instance != nullptr, "range test could not activate");
    Request request(node);
    require(plugin.launch(instance.get(), &request.value) == 0 &&
                last_operation == (embedding ? native::Operation::embedding : native::Operation::greedy_argmax) &&
                last_request.inputs == request.inputs && last_request.outputs == request.outputs &&
                last_request.resident_operands == request.value.resident_operands &&
                last_request.stream == request.value.stream,
            "valid token I/O launch was rejected or changed its bindings");
    using Change = void (*)(Request&);
    const std::array<Change, 12> changes{
        [](Request& r) { r.value.inputs = nullptr; },
        [](Request& r) { r.inputs[0] = nullptr; },
        [](Request& r) { r.value.outputs = nullptr; },
        [](Request& r) { r.outputs[0] = nullptr; },
        [](Request& r) { r.inputs[0] = address(0x10001); },
        [](Request& r) { r.outputs[0] = address(0x90000001); },
        [](Request& r) { r.inputs[0] = address(std::numeric_limits<std::uintptr_t>::max() - 7); },
        [](Request& r) { r.outputs[0] = address(std::numeric_limits<std::uintptr_t>::max() - 7); },
        [](Request& r) { r.outputs[0] = const_cast<void*>(r.inputs[0]); },
        [](Request& r) { r.value.tokens = 0; },
        [](Request& r) { r.value.tokens = 2; },
        [](Request& r) { r.value.stream = nullptr; }};
    const auto rejects = [&](Request& invalid) {
      const int before = launches;
      require(plugin.launch(instance.get(), &invalid.value) ==
                  static_cast<std::int32_t>(KernelStatusV1::invalid_launch) && launches == before,
              "invalid token I/O range reached CUDA submission");
    };
    for (auto change : changes) { Request invalid(node); change(invalid); rejects(invalid); }
    if (embedding) {
      const std::array<Change, 6> weight_changes{
          [](Request& r) { r.value.resident_operands = nullptr; },
          [](Request& r) { r.operands[0] = nullptr; },
          [](Request& r) { r.operands[0] = address(0x1000001); },
          [](Request& r) { r.operands[0] = address(std::numeric_limits<std::uintptr_t>::max() - 1); },
          [](Request& r) { r.outputs[0] = const_cast<void*>(r.operands[0]); },
          [](Request& r) { r.outputs[0] = address(0x1000000 + 1903165440 - 2); }};
      for (auto change : weight_changes) { Request invalid(node); change(invalid); rejects(invalid); }
      request.inputs[0] = request.operands[0];  // Read/read overlap is legal.
      require(plugin.launch(instance.get(), &request.value) == 0, "read-only overlap was rejected");
      request.outputs[0] = address(0x1000000 + 1903165440);
      require(plugin.launch(instance.get(), &request.value) == 0, "adjacent Resident/output ranges were rejected");
    }
    Request adjacent(node);
    adjacent.outputs[0] = address(0x10000 + node.input.bytes);
    require(plugin.launch(instance.get(), &adjacent.value) == 0, "adjacent input/output ranges were rejected");
    adjacent.inputs[0] = address(0x90000000 + node.output.bytes);
    adjacent.outputs[0] = address(0x90000000);
    require(plugin.launch(instance.get(), &adjacent.value) == 0, "reverse adjacent input/output ranges were rejected");
    // The shared Session workspace/pointer arrays can be nonnull even when this node does not use them.
    adjacent.value.workspace = address(1);
    adjacent.value.mutable_state = reinterpret_cast<void* const*>(address(1));
    if (!embedding) adjacent.value.resident_operands = reinterpret_cast<const void* const*>(address(1));
    require(plugin.launch(instance.get(), &adjacent.value) == 0, "unused Runtime scratch pointers were consumed");
    adjacent.value.descriptor = nullptr;
    rejects(adjacent);
    require(plugin.launch(nullptr, &request.value) == 1 && plugin.launch(instance.get(), nullptr) == 1,
            "missing launch/instance was accepted");
    node.output.bytes = 0;
    const int before = launches;
    require(plugin.launch(instance.get(), &request.value) == 2 && launches == before,
            "mutated descriptor was not rejected before launch");
  }
}

void test_context_failures_independent_owners_and_allocation_free_launch() {
  const auto& plugin = backend::token_io_plugin();
  Node embedding(true), greedy(false);
  const ResidentNodeDescriptorV1* selected[]{&embedding.descriptor, &greedy.descriptor};
  auto owner = std::make_shared<int>(1);
  std::weak_ptr<int> lifetime = owner;
  backend::TokenIoActivationInput input{current, owner};
  const char* reason = nullptr;
  const int before = preparations;
  require(plugin.create(nullptr, selected, 2, &reason) == nullptr && reason != nullptr,
          "missing activation input was accepted");
  for (const auto& unowned : {std::shared_ptr<const void>{},
       std::shared_ptr<const void>(std::shared_ptr<const void>{}, address(0x1000))}) {
    backend::TokenIoActivationInput invalid{current, unowned};
    require(plugin.create(&invalid, selected, 2, &reason) == nullptr && reason != nullptr,
            "a non-owning context alias was accepted");
  }
  input.expected_context = nullptr;
  require(plugin.create(&input, selected, 2, &reason) == nullptr, "missing expected context was accepted");
  input.expected_context = address(0x2000);
  require(plugin.create(&input, selected, 2, &reason) == nullptr, "wrong activation context was accepted");
  input.expected_context = current;
  require(plugin.create(&input, nullptr, 2, &reason) == nullptr &&
              plugin.create(&input, selected, 0, &reason) == nullptr && preparations == before,
          "invalid activation prepared CUDA code");
  fail_prepare = true;
  require(plugin.create(&input, selected, 2, &reason) == nullptr && reason != nullptr,
          "failed native preparation published an instance");
  fail_prepare = false;
  forbid_token_io_heap.store(true);
  void* failed = plugin.create(&input, selected, 2, &reason);
  forbid_token_io_heap.store(false);
  require(failed == nullptr && reason != nullptr, "factory bad_alloc escaped the ABI");
  input.context_owner = std::shared_ptr<const void>(owner, nullptr);
  std::unique_ptr<void, mirage::DestroyResidentKernelV1> first(
      plugin.create(&input, selected, 2, nullptr), plugin.destroy);
  current = address(0x2000); input.expected_context = current;
  std::unique_ptr<void, mirage::DestroyResidentKernelV1> second(
      plugin.create(&input, selected, 2, nullptr), plugin.destroy);
  require(first && second && first.get() != second.get(), "independent activations were not created");
  Request request(embedding), argmax(greedy);
  const int launched = launches;
  require(plugin.launch(first.get(), &request.value) == 3 && launches == launched,
          "wrong current context reached CUDA");
  current = nullptr;
  require(plugin.launch(second.get(), &request.value) == 3 && launches == launched,
          "missing current context reached CUDA");
  current = address(0x1000);
  launch_status = KernelStatusV1::launch_failure;
  require(plugin.launch(first.get(), &request.value) == 3, "CUDA enqueue failure was hidden");
  launch_status = KernelStatusV1::success;
  const int prepared = preparations;
  forbid_token_io_heap.store(true);
  for (std::uint64_t position = 0; position < 1000; ++position) {
    auto& value = position % 2 ? argmax.value : request.value;
    current = position % 2 ? address(0x2000) : address(0x1000);
    value.position = position; value.session_id = position % 3;
    require(plugin.launch(position % 2 ? second.get() : first.get(), &value) == 0 &&
                last_request.position == position && last_request.session_id == position % 3,
            "online token I/O allocated or retained request state");
  }
  forbid_token_io_heap.store(false);
  require(preparations == prepared, "online launch repeated native preparation");
  owner.reset(); input.context_owner.reset();
  first.reset();
  require(!lifetime.expired(), "retiring one instance released a sibling context owner");
  second.reset();
  require(lifetime.expired(), "activation paths leaked context ownership");
  current = address(0x1000);
}
}  // namespace

// The agreed host seam replaces CUDA calls only; device pointers are never read.
namespace mirage::backends::glm_moe_dsa_resident::token_io_detail {
void* current_context() noexcept { return current; }
KernelStatusV1 prepare() noexcept {
  ++preparations;
  return fail_prepare ? KernelStatusV1::launch_failure : KernelStatusV1::success;
}
KernelStatusV1 launch(Operation operation, const ResidentLaunchV1& request) noexcept {
  ++launches; last_operation = operation; last_request = request;
  return launch_status;
}
}  // namespace mirage::backends::glm_moe_dsa_resident::token_io_detail

int main() {
  test_actual_plan_descriptors_activate_with_retained_context();
  test_only_complete_contiguous_plan_descriptors_prepare();
  test_launch_rejects_bad_ranges_before_submission_and_accepts_adjacency();
  test_context_failures_independent_owners_and_allocation_free_launch();
  test_embedding_accepts_capacity_five_and_bounded_launches();
  std::cout << "glm_moe_dsa token I/O Plugin contract tests passed\n";
}
