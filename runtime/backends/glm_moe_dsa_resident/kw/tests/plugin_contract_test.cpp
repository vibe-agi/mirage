#include "mirage/backends/glm_moe_dsa_resident/kw_plugin.hpp"

#include <cublas_v2.h>
#include <cuda.h>

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <new>
#include <thread>

#include <sys/wait.h>
#include <unistd.h>

std::atomic_bool forbid_kw_heap{false};
void* operator new(std::size_t bytes) {
  if (forbid_kw_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  if (void* pointer = std::malloc(bytes == 0 ? 1 : bytes)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_kw_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  void* pointer{};
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment), bytes == 0 ? 1 : bytes) == 0)
    return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) { return ::operator new(bytes, alignment); }
void* operator new(std::size_t bytes, const std::nothrow_t&) noexcept {
  try { return ::operator new(bytes); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t bytes, const std::nothrow_t& tag) noexcept { return ::operator new(bytes, tag); }
void* operator new(std::size_t bytes, std::align_val_t alignment, const std::nothrow_t&) noexcept {
  try { return ::operator new(bytes, alignment); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t bytes, std::align_val_t alignment, const std::nothrow_t& tag) noexcept {
  return ::operator new(bytes, alignment, tag);
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, const std::nothrow_t&) noexcept { std::free(pointer); }
void operator delete[](void* pointer, const std::nothrow_t&) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::align_val_t, const std::nothrow_t&) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t, const std::nothrow_t&) noexcept { std::free(pointer); }

struct cublasContext {
  std::atomic<void*> stream{}, workspace{};
  std::atomic<std::size_t> workspace_bytes{};
  std::atomic_bool transaction{};
  bool math{}, host_scalars{}, alive{};
};

namespace {
using namespace mirage;
using mirage::backends::glm_moe_dsa_resident::KwActivationInput;
using mirage::backends::glm_moe_dsa_resident::kw_plugin;

void require(bool condition, const char* message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }

// Only installed-library/Driver entry points are replaced. Tests call the real
// ResidentKernelPluginV1 callbacks; no fake arithmetic or numerical Oracle.
enum Operation {
  init, get_current, get_device, attribute, push, pop, stream_create, synchronize,
  stream_destroy, allocate, release, zero, create_handle, destroy_handle, math_mode,
  pointer_mode, bind_stream, bind_workspace, gemm, clear_bindings, copy, op_count
};
struct Driver {
  CUcontext context{address(0xc000)}, previous{};
  int major{12}, minor{1}, sms{48};
  std::array<int, op_count> calls{};
  Operation fail{op_count};
  int fail_at{1};
  bool wrong_popped{}, pending{}, launch_pending{}, memory_live{}, stream_live{};
  int handles{};
  std::size_t allocated_bytes{};
  const void* gemm_weight{}, *gemm_input{};
  void* gemm_output{}, *gemm_workspace{};
  CUstream gemm_stream{};
  std::array<int, 2> gemm_tokens{};
  struct Copy {
    CUdeviceptr to{}, from{};
    std::size_t source_pitch{}, destination_pitch{}, width{}, height{};
    CUstream stream{};
    bool two_dimensional{};
  };
  std::array<Copy, 2> copies{};

  bool succeeds(Operation op) { return ++calls[op] != fail_at || fail != op; }
};
thread_local Driver driver;
cublasContext handles[8];
constexpr std::uintptr_t warm_memory = 0x80000000;
constexpr std::uintptr_t warm_stream = 0x6000;

void reset_driver() {
  driver = {};
  for (auto& handle : handles) {
    require(!handle.alive, "a previous test leaked its native handle");
    handle.stream = nullptr;
    handle.workspace = nullptr;
    handle.workspace_bytes = 0;
    handle.transaction = false;
    handle.math = handle.host_scalars = false;
  }
}

struct Node final {
  RuntimeTensorDescriptorV1 input{
      "normalized", 12288, ScalarType::bf16, 2, {1, 6144}, {6144, 1}};
  RuntimeTensorDescriptorV1 outputs[2]{
      {"key", 256, ScalarType::bf16, 2, {1, 128}, {128, 1}},
      {"weights", 64, ScalarType::bf16, 2, {1, 32}, {32, 1}}};
  ResidentOperandDescriptorV1 weight{
      "kw", 4096, 1966080, ScalarType::bf16, 2, {160, 6144}, {6144, 1}};
  ResidentNodeDescriptorV1 descriptor{
      "opaque_operation", "glm_moe_dsa.full_indexer_kw.v1", "sm_121", 33554944, 256,
      &input, 1, outputs, 2, nullptr, 0, &weight, 1};
};

void set_capacity(Node& node, std::int64_t capacity) {
  const std::int64_t widths[]{6144, 128, 32};
  RuntimeTensorDescriptorV1* tensors[]{&node.input, &node.outputs[0], &node.outputs[1]};
  for (std::size_t index = 0; index < 3; ++index) {
    tensors[index]->bytes = static_cast<std::size_t>(capacity * widths[index]) * 2;
    tensors[index]->shape[0] = capacity;
  }
  const auto combined = static_cast<std::size_t>(capacity) * 160 * 2;
  node.descriptor.workspace_bytes = 33554432 + ((combined + 255) & ~std::size_t{255});
}

struct Request final {
  const void* inputs[1]{address(0x100000)};
  void* outputs[2]{address(0x200000), address(0x300000)};
  const void* operands[1]{address(0x10000000)};
  ResidentLaunchV1 request;
  explicit Request(const Node& node, std::size_t tokens = 1)
      : request{&node.descriptor, inputs, outputs, nullptr, operands,
                address(0x30000000), tokens, 7, 42, address(0x50000000)} {}
};

void descriptor_admission() {
  const auto& plugin = kw_plugin();
  require(plugin.abi_version == kernel_plugin_abi_v1 && plugin.kernel_count == 1 &&
              std::strcmp(plugin.kernel_ids[0], "glm_moe_dsa.full_indexer_kw.v1") == 0,
          "KW must expose the frozen v1 kernel");
  Node node;
  const char* reason = "not cleared";
  require(plugin.validate(&node.descriptor, &reason) && reason == nullptr,
          "the exact KW BF16 descriptor must be admitted");
  auto reject = [&](auto mutate) {
    Node bad;
    mutate(bad);
    require(!plugin.validate(&bad.descriptor, &reason) && reason != nullptr,
            "a descriptor outside the fixed KW physical contract was admitted");
  };
  reject([](auto& n) { n.descriptor.operation_id = ""; });
  reject([](auto& n) { n.descriptor.kernel_id = "other"; });
  reject([](auto& n) { n.descriptor.target_sm = "sm_120"; });
  reject([](auto& n) { n.descriptor.workspace_bytes = 33554432; });
  reject([](auto& n) { n.descriptor.workspace_alignment = 16; });
  reject([](auto& n) { n.descriptor.input_count = 0; });
  reject([](auto& n) { n.descriptor.inputs = nullptr; });
  reject([](auto& n) { n.descriptor.output_count = 1; });
  reject([](auto& n) { n.descriptor.outputs = nullptr; });
  reject([](auto& n) { n.descriptor.mutable_state_count = 1; });
  reject([](auto& n) { n.descriptor.resident_operand_count = 2; });
  reject([](auto& n) { n.descriptor.resident_operands = nullptr; });
  reject([](auto& n) { n.input.dtype = ScalarType::fp32; });
  reject([](auto& n) { n.input.shape[0] = 2; });
  reject([](auto& n) { n.input.rank = 1; });
  reject([](auto& n) { n.input.shape[2] = 1; });
  reject([](auto& n) { n.input.element_strides[3] = 1; });
  reject([](auto& n) { n.input.bytes -= 2; });
  reject([](auto& n) { n.outputs[0].shape[1] = 32; });
  reject([](auto& n) { n.outputs[1].element_strides[1] = 2; });
  reject([](auto& n) { n.outputs[1].buffer_id = nullptr; });
  reject([](auto& n) { n.weight.dtype = ScalarType::fp8_e4m3; });
  reject([](auto& n) { n.weight.shape[0] = 6144; });
  reject([](auto& n) { n.weight.element_strides[0] = 160; });
  reject([](auto& n) { n.weight.rank = 3; });
  reject([](auto& n) { n.weight.bytes += 2; });
  reject([](auto& n) { n.weight.offset += 1; });
  reject([](auto& n) { n.weight.offset = std::numeric_limits<std::size_t>::max() - 15; });
  require(!plugin.validate(nullptr, nullptr), "null descriptor must fail closed");
  node.weight.offset = 0x200000;
  node.descriptor.mutable_state = &node.input;
  require(plugin.validate(&node.descriptor, nullptr),
          "relocation and a zero-count mutable pointer must remain legal");

  Node m2;
  set_capacity(m2, 2);
  require(plugin.validate(&m2.descriptor, &reason) && reason == nullptr &&
              m2.descriptor.workspace_bytes == 33555200,
          "the exact C=2 KW descriptor and padded workspace must be admitted");
  m2.outputs[0].shape[0] = 1;
  require(!plugin.validate(&m2.descriptor, nullptr),
          "mixed KW tensor capacities must fail closed");
  set_capacity(m2, 3);
  require(!plugin.validate(&m2.descriptor, nullptr),
          "KW must not guess a C=3 vendor contract");
}

void owned_prepared_activation() {
  reset_driver();
  const auto& plugin = kw_plugin();
  require(plugin.create != nullptr && plugin.destroy != nullptr && plugin.launch != nullptr,
          "KW v1 activation callbacks must be implemented");
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor, &node.descriptor};
  auto owner = std::make_shared<int>(7);
  std::weak_ptr<int> weak = owner;
  KwActivationInput input{driver.context, owner};
  const char* reason = "not cleared";
  auto* instance = plugin.create(&input, nodes, 2, &reason);
  require(instance != nullptr && reason == nullptr, "owned KW activation must succeed");
  require(driver.calls[create_handle] == 1 && driver.calls[gemm] == 1 &&
              driver.calls[synchronize] == 1 && driver.calls[release] == 1 &&
              driver.calls[stream_destroy] == 1 && driver.allocated_bytes == 35533312 &&
              !driver.pending && !driver.memory_live && !driver.stream_live,
          "create must prepare once, drain the warmup, and retire all temporary resources");
  require(driver.gemm_workspace == address(warm_memory) &&
              driver.gemm_output == address(warm_memory + 33554432) &&
              driver.gemm_input == address(warm_memory + 33554944) &&
              driver.gemm_weight == address(warm_memory + 33567232),
          "warmup must use the fixed shape and disjoint temporary zero operands");
  input.context_owner.reset();
  owner.reset();
  require(!weak.expired(), "activation must retain the real context owner");
  driver.context = address(0xd000);
  plugin.destroy(instance);
  require(weak.expired() && driver.calls[destroy_handle] == 1 && driver.calls[push] == 1 &&
              driver.calls[pop] == 1 && driver.context == address(0xd000),
          "destroy must reclaim the handle in its context, restore current, then release owner");
}

void m2_prepared_activation() {
  reset_driver();
  const auto& plugin = kw_plugin();
  Node node;
  set_capacity(node, 2);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor, &node.descriptor};
  KwActivationInput input{driver.context, std::make_shared<int>(7)};
  const char* reason = "not cleared";
  auto* instance = plugin.create(&input, nodes, 2, &reason);
  require(instance != nullptr && reason == nullptr,
          "owned C=2 KW activation must succeed");
  require(driver.calls[create_handle] == 1 && driver.calls[gemm] == 2 &&
              driver.gemm_tokens == std::array<int, 2>{1, 2} &&
              driver.calls[synchronize] == 1 && driver.calls[release] == 1 &&
              driver.calls[stream_destroy] == 1 &&
              driver.allocated_bytes == 35545856 && !driver.pending &&
              !driver.memory_live && !driver.stream_live,
          "C=2 create must prewarm T=1/T=2 once and retire one maximum-size allocation");
  require(driver.gemm_workspace == address(warm_memory) &&
              driver.gemm_output == address(warm_memory + 33554432) &&
              driver.gemm_input == address(warm_memory + 33555200) &&
              driver.gemm_weight == address(warm_memory + 33579776),
          "C=2 warmup must use padded workspace and disjoint full-capacity operands");
  plugin.destroy(instance);
}

void native_submission_without_allocation() {
  reset_driver();
  const auto& plugin = kw_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  KwActivationInput input{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&input, nodes, 1, nullptr);
  require(instance != nullptr, "submission activation failed");
  Request fixture(node);
  driver.calls = {};
  forbid_kw_heap = true;
  const auto result = plugin.launch(instance, &fixture.request);
  forbid_kw_heap = false;
  require(result == 0, "the exact KW native submission must succeed without C++ allocation");
  require(driver.calls[bind_stream] == 1 && driver.calls[bind_workspace] == 1 &&
              driver.calls[gemm] == 1 && driver.calls[clear_bindings] == 1 &&
              driver.calls[copy] == 2 && driver.calls[allocate] == 0 &&
              driver.calls[synchronize] == 0 && driver.calls[create_handle] == 0,
          "launch must submit one Ex and two copies, with no setup/allocation/drain");
  require(driver.gemm_input == fixture.inputs[0] && driver.gemm_weight == fixture.operands[0] &&
              driver.gemm_workspace == fixture.request.workspace &&
              driver.gemm_output == address(0x32000000) && driver.gemm_stream == fixture.request.stream,
          "GemmEx must receive the real input/Resident and the combined-output slice");
  require(driver.copies[0].to == 0x200000 && driver.copies[0].from == 0x32000000 &&
              driver.copies[0].width == 256 && driver.copies[0].height == 1 &&
              driver.copies[1].to == 0x300000 &&
              driver.copies[1].from == 0x32000100 && driver.copies[1].width == 64 &&
              driver.copies[1].height == 1 &&
              !driver.copies[0].two_dimensional && !driver.copies[1].two_dimensional &&
              driver.copies[0].stream == fixture.request.stream &&
              driver.copies[1].stream == fixture.request.stream,
          "the two independent outputs must be copied on the original stream in Plan order");
  require(!handles[0].stream.load() && !handles[0].workspace.load() && !handles[0].transaction.load(),
          "successful launch must not retain borrowed stream/workspace");
  require(cuStreamSynchronize(fixture.request.stream) == CUDA_SUCCESS, "caller drain failed");
  plugin.destroy(instance);
}

void m2_native_submission_without_allocation() {
  reset_driver();
  const auto& plugin = kw_plugin();
  Node node;
  set_capacity(node, 2);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  KwActivationInput input{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&input, nodes, 1, nullptr);
  require(instance != nullptr, "C=2 submission activation failed");

  Request fixture(node, 2);
  driver.calls = {};
  driver.gemm_tokens = {};
  forbid_kw_heap = true;
  const auto result = plugin.launch(instance, &fixture.request);
  forbid_kw_heap = false;
  require(result == 0, "the exact C=2/T=2 KW submission must not allocate");
  require(driver.calls[gemm] == 1 && driver.gemm_tokens[0] == 2 &&
              driver.calls[copy] == 2 && driver.calls[allocate] == 0 &&
              driver.calls[synchronize] == 0,
          "C=2 launch must submit one N=2 GEMM and two copies only");
  require(driver.copies[0].to == 0x200000 && driver.copies[0].from == 0x32000000 &&
              driver.copies[0].source_pitch == 320 &&
              driver.copies[0].destination_pitch == 256 &&
              driver.copies[0].width == 256 && driver.copies[0].height == 2 &&
              driver.copies[1].to == 0x300000 && driver.copies[1].from == 0x32000100 &&
              driver.copies[1].source_pitch == 320 &&
              driver.copies[1].destination_pitch == 64 &&
              driver.copies[1].width == 64 && driver.copies[1].height == 2 &&
              driver.copies[0].two_dimensional && driver.copies[1].two_dimensional,
          "C=2 combined token-major rows must split through exact pitched DtoD copies");
  require(cuStreamSynchronize(fixture.request.stream) == CUDA_SUCCESS,
          "C=2 caller drain failed");

  Request partial(node, 1);
  driver.calls = {};
  driver.gemm_tokens = {};
  require(plugin.launch(instance, &partial.request) == 0 &&
              driver.calls[gemm] == 1 && driver.gemm_tokens[0] == 1 &&
              driver.calls[copy] == 2 && !driver.copies[0].two_dimensional &&
              !driver.copies[1].two_dimensional,
          "C=2 must admit bounded T=1 while preserving the M1 copy protocol");
  require(cuStreamSynchronize(partial.request.stream) == CUDA_SUCCESS,
          "bounded T=1 caller drain failed");
  plugin.destroy(instance);
}

void activation_rejects_missing_ownership_and_rolls_back() {
  const auto& plugin = kw_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor, &node.descriptor};
  reset_driver();
  KwActivationInput input{driver.context, std::make_shared<int>(7)};
  const char* reason{};
  auto rejected = [&](const void* value, const ResidentNodeDescriptorV1* const* selected,
                      std::size_t count) {
    require(plugin.create(value, selected, count, &reason) == nullptr && reason != nullptr &&
                driver.calls[create_handle] == 0,
            "invalid activation must be rejected before native allocation");
  };
  rejected(nullptr, nodes, 1);
  rejected(&input, nullptr, 1);
  rejected(&input, nodes, 0);
  nodes[1] = nullptr;
  rejected(&input, nodes, 2);
  nodes[1] = &node.descriptor;
  const auto real_owner = input.context_owner;
  input.context_owner.reset();
  rejected(&input, nodes, 1);
  input.context_owner = std::shared_ptr<const void>(std::shared_ptr<int>{}, address(0xc000));
  rejected(&input, nodes, 1);
  input.context_owner = real_owner;
  input.expected_context = nullptr;
  rejected(&input, nodes, 1);
  input.expected_context = address(0xd000);
  rejected(&input, nodes, 1);
  input.expected_context = driver.context;
  for (int dimension = 0; dimension < 3; ++dimension) {
    driver.major = dimension == 0 ? 11 : 12;
    driver.minor = dimension == 1 ? 0 : 1;
    driver.sms = dimension == 2 ? 49 : 48;
    rejected(&input, nodes, 1);
  }
  reset_driver();
  input.context_owner = std::shared_ptr<const void>(real_owner, nullptr);
  auto* instance = plugin.create(&input, nodes, 1, &reason);
  require(instance != nullptr && reason == nullptr,
          "a real owning alias may have a null stored pointer; the owner is never dereferenced");
  plugin.destroy(instance);

  constexpr Operation failures[]{init, get_current, get_device, attribute, create_handle,
      math_mode, pointer_mode, stream_create, allocate, zero, bind_stream, bind_workspace, gemm};
  for (const auto failure : failures) {
    reset_driver();
    driver.fail = failure;
    const auto count = input.context_owner.use_count();
    require(plugin.create(&input, nodes, 1, &reason) == nullptr && reason != nullptr,
            "native preparation failure must not publish an instance");
    require(driver.handles == 0 && !driver.pending && !driver.memory_live && !driver.stream_live &&
                input.context_owner.use_count() == count,
            "failed create must drain and reclaim its partial resources before releasing ownership");
  }
  Node m2;
  set_capacity(m2, 2);
  const ResidentNodeDescriptorV1* m2_nodes[]{&m2.descriptor};
  for (const auto failure : {bind_stream, bind_workspace, gemm}) {
    reset_driver();
    driver.fail = failure;
    driver.fail_at = 2;
    require(plugin.create(&input, m2_nodes, 1, &reason) == nullptr && reason != nullptr &&
                driver.handles == 0 && !driver.pending && !driver.memory_live &&
                !driver.stream_live,
            "a failed T=2 warmup must drain and reclaim the C=2 activation");
  }
  reset_driver();
  forbid_kw_heap = true;
  instance = plugin.create(&input, nodes, 1, &reason);
  forbid_kw_heap = false;
  require(instance == nullptr && reason != nullptr && driver.calls[create_handle] == 0,
          "host allocation failure must reject without leaking a native handle");
  plugin.destroy(nullptr);
}

void launch_rejection_and_submission_failures() {
  reset_driver();
  const auto& plugin = kw_plugin();
  Node node, node_m2;
  set_capacity(node_m2, 2);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor, &node_m2.descriptor};
  KwActivationInput input{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&input, nodes, 2, nullptr);
  require(instance != nullptr, "negative launch activation failed");
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto rejected = [&](auto mutate, std::int32_t expected =
                      static_cast<std::int32_t>(KernelStatusV1::invalid_launch)) {
    Request fixture(node);
    mutate(fixture);
    driver.calls = {};
    require(plugin.launch(instance, &fixture.request) == expected &&
                driver.calls[bind_stream] == 0 && driver.calls[copy] == 0,
            "invalid KW launch must fail before any submission or handle mutation");
  };
  require(plugin.launch(nullptr, nullptr) == invalid && plugin.launch(instance, nullptr) == invalid,
          "null activation/request must fail closed");
  rejected([](auto& f) { f.request.descriptor = nullptr; });
  rejected([](auto& f) { f.request.tokens = 2; });
  rejected([](auto& f) { f.request.stream = nullptr; });
  rejected([](auto& f) { f.request.inputs = nullptr; });
  rejected([](auto& f) { f.request.outputs = nullptr; });
  rejected([](auto& f) { f.request.resident_operands = nullptr; });
  rejected([](auto& f) { f.request.workspace = nullptr; });
  rejected([](auto& f) { f.inputs[0] = nullptr; });
  rejected([](auto& f) { f.outputs[0] = nullptr; });
  rejected([](auto& f) { f.outputs[1] = nullptr; });
  rejected([](auto& f) { f.operands[0] = nullptr; });
  rejected([](auto& f) { f.inputs[0] = address(0x100001); });
  rejected([](auto& f) { f.outputs[0] = address(0x200002); });
  rejected([](auto& f) { f.operands[0] = address(0x10000004); });
  rejected([](auto& f) { f.request.workspace = address(0x30000010); });
  rejected([](auto& f) { f.outputs[1] = address(std::numeric_limits<std::uintptr_t>::max() - 15); });
  rejected([](auto& f) { f.request.workspace = address(std::numeric_limits<std::uintptr_t>::max() - 255); });
  // Every pair includes full extents, including the 192-byte unused output tail.
  for (std::size_t left = 0; left < 5; ++left) {
    for (std::size_t right = left + 1; right < 5; ++right) {
      rejected([&](auto& f) {
        const void* pointers[]{f.inputs[0], f.outputs[0], f.outputs[1], f.operands[0], f.request.workspace};
        auto* overlap = const_cast<void*>(pointers[left]);
        if (right == 1) f.outputs[0] = overlap;
        if (right == 2) f.outputs[1] = overlap;
        if (right == 3) f.operands[0] = overlap;
        if (right == 4) f.request.workspace = overlap;
      });
    }
  }
  rejected([](auto& f) { f.outputs[0] = address(0x32000140); });

  const auto reject_m2 = [&](Request& fixture) {
    driver.calls = {};
    require(plugin.launch(instance, &fixture.request) == invalid &&
                driver.calls[bind_stream] == 0 && driver.calls[copy] == 0,
            "invalid C=2 KW launch must fail before native submission");
  };
  Request zero(node_m2, 0);
  reject_m2(zero);
  Request too_many(node_m2, 3);
  reject_m2(too_many);
  const auto set_pointer = [](Request& fixture, std::size_t index, void* pointer) {
    if (index == 0) fixture.inputs[0] = pointer;
    else if (index == 1) fixture.outputs[0] = pointer;
    else if (index == 2) fixture.outputs[1] = pointer;
    else if (index == 3) fixture.operands[0] = pointer;
    else fixture.request.workspace = pointer;
  };
  constexpr std::uintptr_t bases[]{0x100000, 0x200000, 0x300000,
                                    0x10000000, 0x30000000};
  constexpr std::size_t capacity_bytes[]{24576, 512, 128, 1966080, 33555200};
  for (std::size_t left = 0; left < 5; ++left) {
    for (std::size_t right = left + 1; right < 5; ++right) {
      Request exact(node_m2, 1);
      set_pointer(exact, left, address(bases[right]));
      reject_m2(exact);
      Request partial(node_m2, 1);
      const auto alignment = left == 4 ? 256 : 16;
      set_pointer(partial, left,
                  address(bases[right] + capacity_bytes[right] - alignment));
      reject_m2(partial);
    }
  }
  Request capacity_overflow(node_m2, 1);
  capacity_overflow.inputs[0] =
      address(std::numeric_limits<std::uintptr_t>::max() - 16383);
  reject_m2(capacity_overflow);
  node.descriptor.workspace_bytes = 0;
  rejected([](auto&) {}, static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor));
  node.descriptor.workspace_bytes = 33554944;
  driver.context = address(0xd000);
  rejected([](auto&) {}, failure);
  driver.context = input.expected_context;
  driver.fail = get_current;
  rejected([](auto&) {}, failure);

  for (const auto operation : {bind_stream, bind_workspace, gemm, copy}) {
    for (int occurrence = 1; occurrence <= (operation == copy ? 2 : 1); ++occurrence) {
      Request fixture(node);
      driver.calls = {};
      driver.fail = operation;
      driver.fail_at = occurrence;
      require(plugin.launch(instance, &fixture.request) == failure,
              "native submission failure must propagate as launch_failure");
      require(!handles[0].stream.load() && !handles[0].workspace.load() &&
                  !handles[0].transaction.load() && driver.calls[clear_bindings] == 1 &&
                  driver.calls[copy] == (operation == copy ? occurrence : 0) &&
                  driver.calls[allocate] == 0 && driver.calls[synchronize] == 0,
              "every submission failure must stop later work and clear borrowed state without draining");
      require(cuStreamSynchronize(fixture.request.stream) == CUDA_SUCCESS, "failure caller drain failed");
      driver.fail = op_count;
      driver.calls = {};
      require(plugin.launch(instance, &fixture.request) == 0, "a drained failure must not corrupt the shared handle");
      require(cuStreamSynchronize(fixture.request.stream) == CUDA_SUCCESS, "reuse caller drain failed");
    }
  }
  for (int occurrence = 1; occurrence <= 2; ++occurrence) {
    Request fixture(node_m2, 2);
    driver.calls = {};
    driver.fail = copy;
    driver.fail_at = occurrence;
    require(plugin.launch(instance, &fixture.request) == failure &&
                driver.calls[copy] == occurrence && driver.calls[clear_bindings] == 1,
            "pitched C=2 copy failure must stop later submissions and propagate");
    require(cuStreamSynchronize(fixture.request.stream) == CUDA_SUCCESS,
            "pitched-copy failure caller drain failed");
  }
  // A failed query during destruction can still establish/restore the owned context.
  driver.calls = {};
  driver.fail = get_current;
  driver.fail_at = 1;
  plugin.destroy(instance);
  require(driver.calls[push] == 1 && driver.calls[pop] == 1 && driver.context == input.expected_context,
          "cleanup may recover from GetCurrent failure by pushing the owned context");
}

void unselected_capacity_fails_closed() {
  const auto& plugin = kw_plugin();
  reset_driver();
  Node m1, m2;
  set_capacity(m2, 2);
  KwActivationInput input{driver.context, std::make_shared<int>(7)};
  constexpr auto incompatible =
      static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  const ResidentNodeDescriptorV1* m1_nodes[]{&m1.descriptor};
  auto* instance = plugin.create(&input, m1_nodes, 1, nullptr);
  require(instance != nullptr, "C=1-only activation failed");
  Request unselected_m2(m2, 1);
  driver.calls = {};
  require(plugin.launch(instance, &unselected_m2.request) == incompatible &&
              driver.calls[bind_stream] == 0,
          "C=2 descriptor bypassed C=1 activation preparation");
  plugin.destroy(instance);

  reset_driver();
  const ResidentNodeDescriptorV1* m2_nodes[]{&m2.descriptor};
  instance = plugin.create(&input, m2_nodes, 1, nullptr);
  require(instance != nullptr, "C=2-only activation failed");
  Request unselected_m1(m1);
  driver.calls = {};
  require(plugin.launch(instance, &unselected_m1.request) == incompatible &&
              driver.calls[bind_stream] == 0,
          "C=1 descriptor bypassed C=2 activation preparation");
  plugin.destroy(instance);
}

void cleanup_failures_terminate() {
  // The public noexcept destroy/create contract cannot return ownership when
  // cleanup or context restoration is unproven. Each case runs in isolation.
  for (int scenario = 0; scenario < 9; ++scenario) {
    const pid_t child = ::fork();
    require(child >= 0, "fork failed");
    if (child == 0) {
      std::set_terminate([] { ::_exit(86); });
      reset_driver();
      const auto& plugin = kw_plugin();
      Node node;
      const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
      KwActivationInput input{driver.context, std::make_shared<int>(7)};
      if (scenario < 4) {
        const Operation faults[]{synchronize, release, stream_destroy, clear_bindings};
        driver.fail = faults[scenario];
        plugin.create(&input, nodes, 1, nullptr);
      } else {
        auto* instance = plugin.create(&input, nodes, 1, nullptr);
        require(instance != nullptr, "death test preparation failed");
        driver.calls = {};
        if (scenario == 4) {
          driver.fail = clear_bindings;
          Request fixture(node);
          plugin.launch(instance, &fixture.request);
        } else {
          driver.context = address(0xd000);
          if (scenario == 5) driver.fail = destroy_handle;
          if (scenario == 6) driver.fail = push;
          if (scenario == 7) driver.fail = pop;
          if (scenario == 8) driver.wrong_popped = true;
          plugin.destroy(instance);
        }
      }
      ::_exit(0);
    }
    int status{};
    require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
            "unrecoverable KW cleanup returned instead of terminating fail closed");
  }
}

void shared_handle_configuration_isolation() {
  reset_driver();
  const auto& plugin = kw_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  KwActivationInput input{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&input, nodes, 1, nullptr);
  require(instance != nullptr, "concurrent activation failed");
  std::atomic<int> ready{}, finished{};
  std::atomic_bool start{}, retire{};
  auto worker = [&](std::uintptr_t id) {
    Request fixture(node);
    fixture.outputs[0] = address(0x200000 + id * 0x1000000);
    fixture.outputs[1] = address(0x300000 + id * 0x1000000);
    fixture.request.workspace = address(0x30000000 + id * 0x10000000);
    fixture.request.stream = address(0x50000000 + id * 0x1000);
    fixture.request.session_id = id;
    ++ready;
    while (!start.load()) std::this_thread::yield();
    for (int iteration = 0; iteration < 1000; ++iteration) {
      driver.calls = {};
      require(plugin.launch(instance, &fixture.request) == 0 &&
                  driver.gemm_stream == fixture.request.stream &&
                  driver.gemm_workspace == fixture.request.workspace &&
                  driver.copies[0].to == reinterpret_cast<CUdeviceptr>(fixture.outputs[0]) &&
                  driver.copies[1].to == reinterpret_cast<CUdeviceptr>(fixture.outputs[1]) &&
                  driver.copies[0].stream == fixture.request.stream &&
                  driver.copies[1].stream == fixture.request.stream,
              "interleaved callers observed another Session's stream/workspace");
    }
    require(cuStreamSynchronize(fixture.request.stream) == CUDA_SUCCESS, "concurrent caller drain failed");
    ++finished;
    while (!retire.load()) std::this_thread::yield();
  };
  std::thread first(worker, 0), second(worker, 1);
  while (ready.load() != 2) std::this_thread::yield();
  forbid_kw_heap = true;
  start = true;
  while (finished.load() != 2) std::this_thread::yield();
  forbid_kw_heap = false;
  retire = true;
  first.join(); second.join();
  require(!handles[0].stream.load() && !handles[0].workspace.load() && !handles[0].transaction.load(),
          "concurrent launch completion retained a Session binding");
  plugin.destroy(instance);
}
}  // namespace

extern "C" {
CUresult cuInit(unsigned flags) { require(flags == 0, "cuInit flags differ"); return driver.succeeds(init) ? 0 : 1; }
CUresult cuCtxGetCurrent(CUcontext* out) {
  if (!driver.succeeds(get_current)) return 1;
  *out = driver.context; return 0;
}
CUresult cuCtxGetDevice(CUdevice* out) { *out = 0; return driver.succeeds(get_device) ? 0 : 1; }
CUresult cuDeviceGetAttribute(int* out, CUdevice_attribute attr, CUdevice) {
  *out = attr == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ? driver.major :
      attr == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR ? driver.minor : driver.sms;
  return driver.succeeds(attribute) ? 0 : 1;
}
CUresult cuCtxPushCurrent(CUcontext context) {
  if (!driver.succeeds(push)) return 1;
  driver.previous = driver.context; driver.context = context; return 0;
}
CUresult cuCtxPopCurrent(CUcontext* out) {
  if (!driver.succeeds(pop)) return 1;
  *out = driver.wrong_popped ? address(0xbad) : driver.context;
  driver.context = driver.previous; return 0;
}
CUresult cuStreamCreate(CUstream* out, unsigned flags) {
  require(flags == CU_STREAM_NON_BLOCKING, "warmup stream must be nonblocking");
  if (!driver.succeeds(stream_create)) return 1;
  driver.stream_live = true; *out = address(warm_stream); return 0;
}
CUresult cuStreamSynchronize(CUstream stream) {
  if (!driver.succeeds(synchronize)) return 1;
  if (stream == address(warm_stream)) {
    require(driver.stream_live, "invalid warmup drain");
    driver.pending = false;
  } else {
    require(stream != nullptr, "caller drain must use its own stream");
    driver.launch_pending = false;
  }
  return 0;
}
CUresult cuStreamDestroy(CUstream stream) {
  require(stream == address(warm_stream) && driver.stream_live && !driver.pending,
          "warmup stream retired before completion");
  if (!driver.succeeds(stream_destroy)) return 1;
  driver.stream_live = false; return 0;
}
CUresult cuMemAlloc(CUdeviceptr* out, std::size_t bytes) {
  if (!driver.succeeds(allocate)) return 1;
  require(!driver.memory_live, "unexpected extra warmup allocation");
  driver.allocated_bytes = bytes; driver.memory_live = true; *out = warm_memory; return 0;
}
CUresult cuMemFree(CUdeviceptr value) {
  require(value == warm_memory && driver.memory_live && !driver.pending,
          "warmup allocation freed before completion");
  if (!driver.succeeds(release)) return 1;
  driver.memory_live = false; return 0;
}
CUresult cuMemsetD8Async(CUdeviceptr value, unsigned char byte, std::size_t bytes, CUstream stream) {
  const bool m1 = driver.allocated_bytes == 35533312;
  const bool m2 = driver.allocated_bytes == 35545856;
  const auto workspace = m1 ? 33554944U : 33555200U;
  const auto operand_bytes = m1 ? 1978368U : 1990656U;
  require(driver.memory_live && driver.stream_live && stream == address(warm_stream) &&
              (m1 || m2) && value == warm_memory + workspace &&
              bytes == operand_bytes && byte == 0,
          "warmup must initialize the selected full-capacity operands only");
  driver.pending = true;
  return driver.succeeds(zero) ? 0 : 1;
}
CUresult cuMemcpyDtoDAsync(CUdeviceptr to, CUdeviceptr from, std::size_t bytes, CUstream stream) {
  driver.launch_pending = true;
  const bool ok = driver.succeeds(copy);
  require(driver.calls[copy] <= 2, "unexpected KW output copy count");
  driver.copies[driver.calls[copy] - 1] = {to, from, 0, 0, bytes, 1, stream, false};
  return ok ? 0 : 1;
}
CUresult cuMemcpy2DAsync(const CUDA_MEMCPY2D* copy, CUstream stream) {
  require(copy != nullptr && copy->srcXInBytes == 0 && copy->srcY == 0 &&
              copy->srcMemoryType == CU_MEMORYTYPE_DEVICE && copy->srcHost == nullptr &&
              copy->srcArray == nullptr && copy->dstXInBytes == 0 && copy->dstY == 0 &&
              copy->dstMemoryType == CU_MEMORYTYPE_DEVICE && copy->dstHost == nullptr &&
              copy->dstArray == nullptr,
          "pitched KW split must be an explicit device-to-device transfer");
  driver.launch_pending = true;
  const bool ok = driver.succeeds(Operation::copy);
  require(driver.calls[Operation::copy] <= 2, "unexpected pitched KW output copy count");
  driver.copies[driver.calls[Operation::copy] - 1] = {
      copy->dstDevice, copy->srcDevice, copy->srcPitch, copy->dstPitch,
      copy->WidthInBytes, copy->Height, stream, true};
  return ok ? 0 : 1;
}
cublasStatus_t cublasCreate(cublasHandle_t* out) {
  if (!driver.succeeds(create_handle)) return CUBLAS_STATUS_INTERNAL_ERROR;
  for (auto& handle : handles) {
    if (!handle.alive) { handle.alive = true; ++driver.handles; *out = &handle; return CUBLAS_STATUS_SUCCESS; }
  }
  require(false, "unexpected native handle count"); return CUBLAS_STATUS_INTERNAL_ERROR;
}
cublasStatus_t cublasDestroy(cublasHandle_t handle) {
  require(handle->alive && !handle->stream.load() && !handle->workspace.load() &&
              !handle->transaction.load() && !driver.pending && !driver.launch_pending &&
              driver.context == address(0xc000),
          "handle destroy retained a borrowed resource or used the wrong context");
  if (!driver.succeeds(destroy_handle)) return CUBLAS_STATUS_INTERNAL_ERROR;
  handle->alive = false; --driver.handles; return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t value) {
  require(value == CUBLAS_DEFAULT_MATH, "KW must preserve upstream DEFAULT_MATH");
  handle->math = true;
  return driver.succeeds(math_mode) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INTERNAL_ERROR;
}
cublasStatus_t cublasSetPointerMode(cublasHandle_t handle, cublasPointerMode_t value) {
  require(value == CUBLAS_POINTER_MODE_HOST, "KW scalar lifetime requires host pointer mode");
  handle->host_scalars = true;
  return driver.succeeds(pointer_mode) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INTERNAL_ERROR;
}
cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t stream) {
  if (stream != nullptr)
    require(!handle->transaction.exchange(true), "shared handle bindings overlapped across callers");
  if (!driver.succeeds(stream == nullptr ? clear_bindings : bind_stream)) return CUBLAS_STATUS_INTERNAL_ERROR;
  handle->stream = stream;
  // Documented cuBLAS behavior: SetStream always resets to the internal pool.
  handle->workspace = nullptr; handle->workspace_bytes = 0;
  if (stream == nullptr) handle->transaction = false;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetWorkspace(cublasHandle_t handle, void* pointer, std::size_t bytes) {
  require(handle->transaction.load() && pointer != nullptr && bytes == 33554432 &&
              reinterpret_cast<std::uintptr_t>(pointer) % 256 == 0,
          "KW must bind the full aligned 32-MiB workspace after the stream");
  if (!driver.succeeds(bind_workspace)) return CUBLAS_STATUS_INTERNAL_ERROR;
  handle->workspace = pointer; handle->workspace_bytes = bytes;
  std::this_thread::yield();
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                          int m, int n, int k, const void* alpha, const void* a, cudaDataType at,
                          int lda, const void* b, cudaDataType bt, int ldb, const void* beta,
                          void* c, cudaDataType ct, int ldc, cublasComputeType_t compute,
                          cublasGemmAlgo_t algo) {
  require(handle->math && handle->host_scalars && handle->transaction.load() &&
              handle->workspace_bytes.load() == 33554432 &&
              transa == CUBLAS_OP_T && transb == CUBLAS_OP_N && m == 160 &&
              (n == 1 || n == 2) && k == 6144 &&
              at == CUDA_R_16BF && bt == CUDA_R_16BF && ct == CUDA_R_16BF &&
              lda == 6144 && ldb == 6144 && ldc == 160 &&
              compute == CUBLAS_COMPUTE_32F && algo == CUBLAS_GEMM_DEFAULT_TENSOR_OP &&
              *static_cast<const float*>(alpha) == 1 && *static_cast<const float*>(beta) == 0,
          "KW must preserve every measured public GemmEx argument");
  driver.gemm_weight = a; driver.gemm_input = b; driver.gemm_output = c;
  driver.gemm_workspace = handle->workspace; driver.gemm_stream = handle->stream;
  if (driver.gemm_stream == address(warm_stream)) driver.pending = true;
  else driver.launch_pending = true;
  const bool ok = driver.succeeds(gemm);
  require(driver.calls[gemm] <= static_cast<int>(driver.gemm_tokens.size()),
          "unexpected KW GEMM count");
  driver.gemm_tokens[driver.calls[gemm] - 1] = n;
  return ok ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INTERNAL_ERROR;
}
}  // extern "C"

int main() {
  descriptor_admission();
  owned_prepared_activation();
  m2_prepared_activation();
  native_submission_without_allocation();
  m2_native_submission_without_allocation();
  activation_rejects_missing_ownership_and_rolls_back();
  launch_rejection_and_submission_failures();
  unselected_capacity_fails_closed();
  cleanup_failures_terminate();
  shared_handle_configuration_isolation();
  std::cout << "KW Plugin host contract tests passed\n";
}
