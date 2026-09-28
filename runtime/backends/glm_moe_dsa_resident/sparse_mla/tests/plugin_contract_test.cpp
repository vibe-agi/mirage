// Host contract tests only: no synthetic numerical result is a CUDA Oracle.
#include "mirage/backends/glm_moe_dsa_resident/sparse_mla_plugin.hpp"

#include <cuda.h>

#include <array>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <thread>

#include <sys/wait.h>
#include <unistd.h>

thread_local bool forbid_sparse_mla_heap = false;
void* operator new(std::size_t bytes) {
  if (forbid_sparse_mla_heap) throw std::bad_alloc();
  if (void* pointer = std::malloc(bytes == 0 ? 1 : bytes)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_sparse_mla_heap) throw std::bad_alloc();
  void* pointer{};
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment), bytes == 0 ? 1 : bytes) == 0)
    return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) {
  return ::operator new(bytes, alignment);
}
void* operator new(std::size_t bytes, const std::nothrow_t&) noexcept {
  try { return ::operator new(bytes); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t bytes, const std::nothrow_t& tag) noexcept {
  return ::operator new(bytes, tag);
}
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

namespace {
using namespace mirage;
using mirage::backends::glm_moe_dsa_resident::SparseMlaActivationInput;
using mirage::backends::glm_moe_dsa_resident::sparse_mla_plugin;

void require(bool condition, const char* message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }

// The only replacement is the external CUDA Driver, not a Mirage collaborator.
struct Driver final {
  struct Kernel {
    CUfunction function{};
    std::array<unsigned, 3> grid{}, block{};
    unsigned smem{};
    CUstream stream{};
    std::array<CUdeviceptr, 6> pointers{};
    std::array<int, 3> integers{};
    float scale{};
    std::size_t kv_stride{};
  };
  CUcontext context{address(0xc000)}, previous{};
  int major{12}, minor{1}, sms{48};
  int preparation_calls{}, fail_preparation{};
  int loads{}, functions{}, preloads{}, attributes{}, unloads{}, pushes{}, pops{};
  std::array<CUmodule, 8> unloaded{};
  const std::weak_ptr<int>* owner_probe{};
  bool fail_current{}, fail_push{}, fail_pop{}, wrong_popped{};
  bool handle_on_failed_load{};
  int fail_unload{};
  std::array<Kernel, 3> kernels{};
  int kernel_calls{}, fail_submission{};

  void clear_launch() { kernels = {}; kernel_calls = 0; fail_submission = 0; }

  CUresult prepare() {
    return ++preparation_calls == fail_preparation ? 1 : CUDA_SUCCESS;
  }
};
thread_local Driver driver;

struct Node final {
  RuntimeTensorDescriptorV1 inputs[3]{
      {"query", 73728, ScalarType::bf16, 3, {1, 64, 576}, {36864, 576, 1}},
      {"cache", 83968, ScalarType::uint8, 3, {2, 64, 656}, {41984, 656, 1}},
      {"selected", 8192, ScalarType::int32, 2, {1, 2048}, {2048, 1}}};
  RuntimeTensorDescriptorV1 output{
      "attention", 65536, ScalarType::bf16, 3, {1, 64, 512}, {32768, 512, 1}};
  ResidentNodeDescriptorV1 descriptor{
      "opaque.operation", "glm_moe_dsa.sparse_mla_attention.v1", "sm_121",
      2105856, 256, inputs, 3, &output, 1, nullptr, 0, nullptr, 0};

  explicit Node(bool c2 = false) {
    if (!c2) return;
    descriptor.workspace_bytes = 4211456;
    inputs[0].bytes = 147456;
    inputs[0].shape[0] = 2;
    inputs[1].bytes = 1385472;
    inputs[1].shape[0] = 33;
    inputs[2].bytes = 16384;
    inputs[2].shape[0] = 2;
    output.bytes = 131072;
    output.shape[0] = 2;
  }
};

struct Request final {
  const void* inputs[3]{address(0x1000000), address(0x2000000), address(0x3000000)};
  void* outputs[1]{address(0x4000000)};
  ResidentLaunchV1 launch;
  explicit Request(const Node& node)
      : launch{&node.descriptor, inputs, outputs, nullptr, nullptr,
               address(0x10000000), 1, 7, 0, address(0x50000000)} {}
};

void set_pointer(Request& request, std::size_t index, void* pointer) {
  if (index < 3) request.inputs[index] = pointer;
  else if (index == 3) request.outputs[0] = pointer;
  else request.launch.workspace = pointer;
}

std::int32_t run_without_heap(void* instance, const ResidentLaunchV1* request) {
  forbid_sparse_mla_heap = true;
  const auto status = sparse_mla_plugin().launch(instance, request);
  forbid_sparse_mla_heap = false;
  return status;
}

void exact_descriptor_admission() {
  const auto& plugin = sparse_mla_plugin();
  require(plugin.abi_version == kernel_plugin_abi_v1 && plugin.kernel_count == 1 &&
              plugin.kernel_ids != nullptr && plugin.validate != nullptr &&
              std::strcmp(plugin.kernel_ids[0], "glm_moe_dsa.sparse_mla_attention.v1") == 0,
          "SparseMLA must expose the frozen v1 Kernel ID");
  const char* reason = "not cleared";
  require(!plugin.validate(nullptr, &reason) && reason != nullptr,
          "a missing descriptor must be rejected");
  for (const bool c2 : {false, true}) {
    Node valid(c2);
    reason = "not cleared";
    require(plugin.validate(&valid.descriptor, &reason) && reason == nullptr,
            "each exact C1/C2 typed physical descriptor must be admitted");
    for (int field = 0; field < 11; ++field) {
      Node node(c2);
      switch (field) {
        case 0: node.descriptor.operation_id = ""; break;
        case 1: node.descriptor.kernel_id = "other"; break;
        case 2: node.descriptor.target_sm = "sm_120"; break;
        case 3: --node.descriptor.workspace_bytes; break;
        case 4: node.descriptor.workspace_alignment = 128; break;
        case 5: node.descriptor.inputs = nullptr; break;
        case 6: node.descriptor.input_count = 2; break;
        case 7: node.descriptor.outputs = nullptr; break;
        case 8: node.descriptor.output_count = 2; break;
        case 9: node.descriptor.mutable_state_count = 1; break;
        case 10: node.descriptor.resident_operand_count = 1; break;
      }
      reason = nullptr;
      require(!plugin.validate(&node.descriptor, &reason) && reason != nullptr,
              "a changed kernel/target/count/workspace must be rejected");
    }
    for (int tensor = 0; tensor < 4; ++tensor) {
      for (int field = 0; field < 6; ++field) {
        Node node(c2);
        auto& view = tensor == 3 ? node.output : node.inputs[tensor];
        switch (field) {
          case 0: view.buffer_id = nullptr; break;
          case 1: --view.bytes; break;
          case 2: view.dtype = ScalarType::fp32; break;
          case 3: ++view.rank; break;
          case 4: ++view.shape[0]; break;
          case 5: ++view.element_strides[0]; break;
        }
        require(!plugin.validate(&node.descriptor, nullptr),
                "every C1/C2 physical tensor field must remain frozen");
      }
      for (int axis = 0; axis < 4; ++axis) {
        Node shape(c2), stride(c2);
        ++(tensor == 3 ? shape.output : shape.inputs[tensor]).shape[axis];
        ++(tensor == 3 ? stride.output : stride.inputs[tensor]).element_strides[axis];
        require(!plugin.validate(&shape.descriptor, nullptr) &&
                    !plugin.validate(&stride.descriptor, nullptr),
                "all C1/C2 axes and trailing zero dimensions must be checked");
      }
    }
  }
}

void owned_preloaded_activation() {
  driver = {};
  const auto& plugin = sparse_mla_plugin();
  require(plugin.create != nullptr && plugin.destroy != nullptr,
          "SparseMLA activation callbacks must exist");
  Node node;
  const ResidentNodeDescriptorV1* selected[]{&node.descriptor, &node.descriptor};
  auto owner = std::make_shared<int>(42);
  std::weak_ptr<int> weak = owner;
  driver.owner_probe = &weak;
  SparseMlaActivationInput activation{driver.context, owner};
  const char* reason = "not cleared";
  void* instance = plugin.create(&activation, selected, 2, &reason);
  require(instance != nullptr && reason == nullptr && driver.loads == 2 &&
              driver.functions == 3 && driver.preloads == 3 && driver.attributes == 1,
          "activation must preload the two native modules/three entries once");
  activation.context_owner.reset();
  owner.reset();
  require(!weak.expired(), "the actual context owner must be retained");
  driver.context = address(0xd000);
  plugin.destroy(instance);
  require(driver.unloads == 2 && driver.unloaded[0] == address(2) &&
              driver.unloaded[1] == address(1) && driver.pushes == 1 &&
              driver.pops == 1 && driver.context == address(0xd000) && weak.expired(),
          "destroy must unwind modules in their context, restore it, then release owner");
  plugin.destroy(nullptr);
}

void activation_limits_launches_to_selected_profiles() {
  const auto& plugin = sparse_mla_plugin();
  constexpr auto incompatible =
      static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  for (const int selection : {1, 2, 3}) {
    driver = {};
    Node c1, c2(true);
    const ResidentNodeDescriptorV1* nodes[2]{};
    std::size_t count{};
    if ((selection & 1) != 0) nodes[count++] = &c1.descriptor;
    if ((selection & 2) != 0) nodes[count++] = &c2.descriptor;
    SparseMlaActivationInput activation{driver.context, std::make_shared<int>(42)};
    auto* instance = plugin.create(&activation, nodes, count, nullptr);
    require(instance != nullptr, "selected-profile fixture activation failed");
    for (const bool full : {false, true}) {
      Node node(full);
      Request request(node);
      driver.clear_launch();
      const auto status = run_without_heap(instance, &request.launch);
      const bool admitted = (selection & (full ? 2 : 1)) != 0;
      require(status == (admitted ? 0 : incompatible) &&
                  driver.kernel_calls == (admitted ? 3 : 0),
              "an instance must launch exactly the C1/C2 profiles selected at create");
    }
    plugin.destroy(instance);
  }
}

void measured_profile_launch_without_heap(bool c2, std::size_t active_tokens,
                                          std::uint64_t position, int expected_first_length) {
  driver = {};
  const auto& plugin = sparse_mla_plugin();
  require(plugin.launch != nullptr, "SparseMLA must implement its real launch callback");
  Node node(c2);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  SparseMlaActivationInput activation{driver.context, std::make_shared<int>(42)};
  auto* instance = plugin.create(&activation, nodes, 1, nullptr);
  require(instance != nullptr, "launch fixture activation failed");
  Request request(node);
  request.launch.tokens = active_tokens;
  request.launch.position = position;
  forbid_sparse_mla_heap = true;
  const auto status = plugin.launch(instance, &request.launch);
  forbid_sparse_mla_heap = false;
  require(status == 0 && driver.kernel_calls == 3,
          "one launch must submit metadata/decode/merge without heap allocation");
  const auto& metadata = driver.kernels[0];
  const auto capacity = c2 ? 2U : 1U;
  const auto mid_lse = CUdeviceptr{0x10000000} + capacity * 2097152;
  const auto out_lse = mid_lse + capacity * 8192;
  const auto lengths = out_lse + capacity * 256;
  require(metadata.function == address(0x201) &&
              metadata.grid == std::array<unsigned, 3>{static_cast<unsigned>(active_tokens), 1, 1} &&
              metadata.block == std::array<unsigned, 3>{1, 1, 1} && metadata.smem == 0 &&
              metadata.integers[0] == expected_first_length &&
              metadata.integers[1] == static_cast<int>(active_tokens) &&
              metadata.pointers[0] == lengths,
          "metadata must write active causal lengths at the exact capacity-derived location");
  const auto& decode = driver.kernels[1];
  require(decode.function == address(0x101) &&
              decode.grid == std::array<unsigned, 3>{static_cast<unsigned>(active_tokens), 4, 32} &&
              decode.block == std::array<unsigned, 3>{288, 1, 1} && decode.smem == 98608 &&
              decode.pointers == std::array<CUdeviceptr, 6>{0x1000000, 0x2000000, 0x3000000,
                                                          0x10000000, mid_lse, lengths} &&
              decode.integers == std::array<int, 3>{static_cast<int>(active_tokens), 32,
                                                    static_cast<int>(active_tokens * 3)} &&
              decode.scale == 0.0625F && decode.kv_stride == 41984,
          "decode must preserve all eleven measured ABI arguments and 3D geometry");
  const auto& merge = driver.kernels[2];
  require(merge.function == address(0x102) &&
              merge.grid == std::array<unsigned, 3>{static_cast<unsigned>(active_tokens), 64, 1} &&
              merge.block == std::array<unsigned, 3>{64, 1, 1} && merge.smem == 128 &&
              merge.pointers == std::array<CUdeviceptr, 6>{0x10000000, mid_lse,
                                                         0x4000000, out_lse, 0, 0} &&
              merge.integers == std::array<int, 3>{static_cast<int>(active_tokens), 32, 0},
          "merge must use exact intermediate/output/LSE ranges and a null attention sink");
  for (const auto& kernel : driver.kernels)
    require(kernel.stream == request.launch.stream, "all work must use the caller's stream");
  require(driver.loads == 2 && driver.preloads == 3 && driver.attributes == 1 &&
              driver.pushes == 0 && driver.pops == 0,
          "launch must not load modules, prepare functions, or change the current context");
  plugin.destroy(instance);
}

void measured_launch_without_heap(std::uint64_t position = 0, int expected_valid_count = 1) {
  measured_profile_launch_without_heap(false, 1, position, expected_valid_count);
}

void launch_ranges_and_fixed_scope_are_fail_closed() {
  driver = {};
  const auto& plugin = sparse_mla_plugin();
  Node c1, c2(true);
  const ResidentNodeDescriptorV1* nodes[]{&c1.descriptor, &c2.descriptor};
  SparseMlaActivationInput activation{driver.context, std::make_shared<int>(42)};
  auto* instance = plugin.create(&activation, nodes, 2, nullptr);
  require(instance != nullptr, "range fixture activation failed");
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  const auto reject = [&](const ResidentLaunchV1* launch) {
    driver.clear_launch();
    require(run_without_heap(instance, launch) == invalid && driver.kernel_calls == 0,
            "invalid borrowed range/scope must fail before the first CUDA submission");
  };
  constexpr std::uintptr_t starts[]{0x1000000, 0x2000000, 0x3000000, 0x4000000, 0x10000000};
  for (const bool full : {false, true}) {
    Node node(full);
    const std::size_t bytes[]{node.inputs[0].bytes, node.inputs[1].bytes, node.inputs[2].bytes,
                              node.output.bytes, node.descriptor.workspace_bytes};
    for (std::size_t pointer = 0; pointer < 5; ++pointer) {
      for (int fault = 0; fault < 3; ++fault) {
        Request request(node);
        const auto alignment = pointer == 4 ? 256U : 16U;
        const auto bad = fault == 0 ? 0 : fault == 1 ? starts[pointer] + 1 :
            std::numeric_limits<std::uintptr_t>::max() & ~std::uintptr_t{alignment - 1};
        set_pointer(request, pointer, address(bad));
        reject(&request.launch);
      }
    }
    for (std::size_t left = 0; left < 5; ++left) {
      for (std::size_t right = left + 1; right < 5; ++right) {
        for (int layout = 0; layout < 3; ++layout) {
          Request request(node);
          set_pointer(request, left, address(0x70000000));
          set_pointer(request, right, address(0x70000000));
          if (layout == 1) set_pointer(request, right, address(0x70000000 + bytes[left] - 256));
          if (layout == 2) set_pointer(request, left, address(0x70000000 + bytes[right] - 256));
          reject(&request.launch);
        }
        Request adjacent(node);
        set_pointer(adjacent, left, address(0x70000000));
        set_pointer(adjacent, right, address(0x70000000 + bytes[left]));
        driver.clear_launch();
        require(run_without_heap(instance, &adjacent.launch) == 0 && driver.kernel_calls == 3,
                "exactly adjacent complete C1/C2 ranges must remain legal");
      }
    }
    for (int fault = 0; fault < 11; ++fault) {
      Request request(node);
      switch (fault) {
        case 0: request.launch.tokens = 0; break;
        case 1: request.launch.tokens = full ? 3 : 2; break;
        case 2: request.launch.position = full ? 2112 : 128; break;
        case 3: request.launch.position = std::numeric_limits<std::uint64_t>::max(); break;
        case 4: request.launch.stream = nullptr; break;
        case 5: request.launch.stream = address(1); break;
        case 6: request.launch.stream = address(2); break;
        case 7: request.launch.inputs = nullptr; break;
        case 8: request.launch.outputs = nullptr; break;
        case 9: request.launch.descriptor = nullptr; break;
        case 10: request.launch.tokens = 2; request.launch.position = full ? 2111 : 127; break;
      }
      reject(&request.launch);
    }
  }
  reject(nullptr);
  Request request(c1);
  driver.clear_launch();
  require(run_without_heap(nullptr, &request.launch) == invalid && driver.kernel_calls == 0,
          "missing instance must fail before submission");
  c1.output.dtype = ScalarType::fp32;
  require(run_without_heap(instance, &request.launch) ==
              static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor) && driver.kernel_calls == 0,
          "launch must not trust a descriptor changed after activation");
  plugin.destroy(instance);
}

void launch_errors_stop_at_the_failed_native_boundary() {
  const auto& plugin = sparse_mla_plugin();
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  for (const bool c2 : {false, true}) {
    driver = {};
    Node node(c2);
    const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
    SparseMlaActivationInput activation{driver.context, std::make_shared<int>(42)};
    auto* instance = plugin.create(&activation, nodes, 1, nullptr);
    require(instance != nullptr, "C1/C2 launch failure fixture activation failed");
    Request request(node);
    request.launch.tokens = c2 ? 2 : 1;
    for (int boundary = 1; boundary <= 3; ++boundary) {
      driver.clear_launch();
      driver.fail_submission = boundary;
      require(run_without_heap(instance, &request.launch) == failure && driver.kernel_calls == boundary &&
                  driver.unloads == 0 && driver.pushes == 0 && driver.pops == 0,
              "partial C1/C2 submission must stop without retiring borrowed/native resources");
    }
    driver.clear_launch();
    driver.context = address(0xd000);
    require(run_without_heap(instance, &request.launch) == failure && driver.kernel_calls == 0 &&
                driver.pushes == 0 && driver.pops == 0,
            "launch cannot switch a foreign context to make itself succeed");
    driver.context = activation.expected_context;
    driver.fail_preparation = driver.preparation_calls + 1;
    require(run_without_heap(instance, &request.launch) == failure && driver.kernel_calls == 0,
            "unobservable current context must fail closed");
    driver.fail_preparation = 0;
    plugin.destroy(instance);
  }
}

void activation_rejects_unowned_contexts_and_unadmitted_nodes() {
  const auto& plugin = sparse_mla_plugin();
  auto owner = std::make_shared<int>(42);
  for (int fault = 0; fault < 8; ++fault) {
    driver = {};
    Node node, bad;
    bad.output.bytes = 1;
    const ResidentNodeDescriptorV1* selected[]{&node.descriptor, &node.descriptor};
    const ResidentNodeDescriptorV1* const* nodes = selected;
    std::size_t count = 2;
    SparseMlaActivationInput activation{driver.context, owner};
    const void* opaque = &activation;
    switch (fault) {
      case 0: opaque = nullptr; break;
      case 1: activation.expected_context = nullptr; break;
      case 2: activation.context_owner.reset(); break;
      case 3: activation.context_owner = std::shared_ptr<const void>(
                  std::shared_ptr<const void>{}, address(0xabcd)); break;
      case 4: nodes = nullptr; break;
      case 5: count = 0; break;
      case 6: selected[0] = nullptr; break;
      case 7: selected[1] = &bad.descriptor; break;
    }
    const char* reason = nullptr;
    require(plugin.create(opaque, nodes, count, &reason) == nullptr && reason != nullptr &&
                driver.preparation_calls == 0,
            "unowned or unadmitted activation must fail before touching CUDA");
  }
  for (int mismatch = 0; mismatch < 5; ++mismatch) {
    driver = {};
    Node node;
    const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
    SparseMlaActivationInput activation{driver.context, owner};
    switch (mismatch) {
      case 0: driver.major = 13; break;
      case 1: driver.minor = 0; break;
      case 2: driver.sms = 47; break;
      case 3: driver.context = address(0xd000); break;
      case 4: driver.context = nullptr; break;
    }
    require(plugin.create(&activation, nodes, 1, nullptr) == nullptr && driver.loads == 0,
            "actual device/context mismatch must fail before loading native code");
  }
  for (void* alias : {static_cast<void*>(nullptr), address(0xabcd)}) {
    driver = {};
    Node node;
    const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
    SparseMlaActivationInput activation{driver.context, std::shared_ptr<const void>(owner, alias)};
    auto* instance = plugin.create(&activation, nodes, 1, nullptr);
    require(instance != nullptr, "owning aliases, including stored-null, retain a real lifetime");
    plugin.destroy(instance);
  }
}

void activation_failures_retire_every_acquired_module() {
  const auto& plugin = sparse_mla_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  auto owner = std::make_shared<int>(42);
  std::weak_ptr<int> weak = owner;
  SparseMlaActivationInput activation{address(0xc000), owner};
  const auto ownership = owner.use_count();
  // Six context/device calls, two module loads, three lookups/preloads,
  // one maximum-shared-memory attribute: all 15 external preparation points.
  for (int boundary = 1; boundary <= 15; ++boundary) {
    driver = {};
    driver.fail_preparation = boundary;
    driver.owner_probe = &weak;
    const char* reason = nullptr;
    require(plugin.create(&activation, nodes, 1, &reason) == nullptr && reason != nullptr &&
                driver.loads == driver.unloads && owner.use_count() == ownership &&
                driver.context == activation.expected_context,
            "each failed preparation must unwind all modules without leaking its owner");
  }
  // Do not lose a handle if the external load writes one before reporting failure.
  for (int boundary : {7, 12}) {
    driver = {};
    driver.fail_preparation = boundary;
    driver.handle_on_failed_load = true;
    require(plugin.create(&activation, nodes, 1, nullptr) == nullptr &&
                driver.loads == driver.unloads && driver.loads != 0,
            "a handle returned alongside failed load still needs cleanup");
  }
  driver = {};
  const char* reason = nullptr;
  forbid_sparse_mla_heap = true;
  auto* instance = plugin.create(&activation, nodes, 1, &reason);
  forbid_sparse_mla_heap = false;
  require(instance == nullptr && reason != nullptr && driver.loads == 0 &&
              owner.use_count() == ownership,
          "activation allocation failure must return a reason without touching native modules");

  driver = {};
  instance = plugin.create(&activation, nodes, 1, nullptr);
  require(instance != nullptr, "cleanup context-query fixture failed");
  driver.fail_current = true;
  plugin.destroy(instance);
  require(driver.unloads == 2 && driver.pushes == 1 && driver.pops == 1 &&
              driver.context == activation.expected_context,
          "destroy must establish its context even when the current-context query fails");
}

void cleanup_failure_terminates_instead_of_returning() {
  for (int fault = 0; fault < 7; ++fault) {
    const auto child = ::fork();
    require(child >= 0, "cannot isolate a fatal-cleanup test");
    if (child == 0) {
      std::set_terminate([] { std::_Exit(86); });
      driver = {};
      Node node;
      const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
      SparseMlaActivationInput activation{driver.context, std::make_shared<int>(42)};
      const auto& plugin = sparse_mla_plugin();
      if (fault == 6) {
        driver.fail_preparation = 15;
        driver.fail_unload = 1;
        static_cast<void>(plugin.create(&activation, nodes, 1, nullptr));
        std::_Exit(87);
      }
      auto* instance = plugin.create(&activation, nodes, 1, nullptr);
      if (instance == nullptr) std::_Exit(88);
      driver.context = address(0xd000);
      switch (fault) {
        case 0: driver.fail_push = true; break;
        case 1: driver.fail_unload = 1; break;
        case 2: driver.fail_unload = 2; break;
        case 3: driver.fail_pop = true; break;
        case 4: driver.wrong_popped = true; break;
        case 5: driver.fail_current = driver.fail_push = true; break;
      }
      plugin.destroy(instance);
      std::_Exit(87);
    }
    int status{};
    require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
            "uncertain cleanup must terminate rather than publish successful resource retirement");
  }
}

void shared_instance_does_not_retain_launch_state() {
  driver = {};
  const auto& plugin = sparse_mla_plugin();
  auto owner = std::make_shared<int>(42);
  std::weak_ptr<int> weak = owner;
  void* instance{};
  {
    Node temporary;
    const ResidentNodeDescriptorV1* nodes[]{&temporary.descriptor};
    SparseMlaActivationInput activation{driver.context, owner};
    instance = plugin.create(&activation, nodes, 1, nullptr);
  }
  require(instance != nullptr, "shared activation fixture failed");
  owner.reset();
  require(!weak.expired(), "instance must outlive its activation descriptors and input object");
  const auto worker = [instance](std::uintptr_t ordinal) {
    driver = {};
    Node node;
    node.descriptor.operation_id = "another.opaque.operation";
    Request request(node);
    request.launch.stream = address(0x50000000 + ordinal * 4096);
    request.launch.workspace = address(0x70000000 + ordinal * 0x1000000);
    request.outputs[0] = address(0x4000000 + ordinal * 0x1000000);
    request.launch.position = ordinal == 1 ? 63 : 127;
    const int expected_valid_count = ordinal == 1 ? 64 : 128;
    for (int iteration = 0; iteration < 1000; ++iteration) {
      driver.clear_launch();
      request.launch.session_id = ordinal * 1000 + static_cast<unsigned>(iteration);
      require(run_without_heap(instance, &request.launch) == 0 && driver.kernel_calls == 3 &&
                  driver.kernels[0].integers[0] == expected_valid_count &&
                  driver.kernels[0].pointers[0] == 0x70202100 + ordinal * 0x1000000 &&
                  driver.kernels[2].pointers[2] == 0x4000000 + ordinal * 0x1000000 &&
                  driver.kernels[2].stream == request.launch.stream,
              "shared activation must use each caller's current buffers and stream");
    }
    require(driver.loads == 0 && driver.preloads == 0 && driver.attributes == 0 &&
                driver.pushes == 0 && driver.pops == 0,
            "concurrent launch must not prepare code or change context");
  };
  std::thread first(worker, 1), second(worker, 2);
  first.join(); second.join();
  driver.owner_probe = &weak;
  plugin.destroy(instance);
  require(driver.unloads == 2 && weak.expired(), "the final owner must retire only after native destruction");
}
}  // namespace

extern "C" {
CUresult cuInit(unsigned int flags) {
  require(flags == 0, "cuInit flags differ");
  return driver.prepare();
}
CUresult cuCtxGetCurrent(CUcontext* context) {
  if (driver.prepare() != CUDA_SUCCESS || driver.fail_current) return 1;
  *context = driver.context;
  return CUDA_SUCCESS;
}
CUresult cuCtxGetDevice(CUdevice* device) {
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  *device = 0;
  return CUDA_SUCCESS;
}
CUresult cuDeviceGetAttribute(int* value, CUdevice_attribute attribute, CUdevice device) {
  require(device == 0, "query must concern the owned current device");
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  switch (attribute) {
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *value = driver.major; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *value = driver.minor; break;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *value = driver.sms; break;
    default: require(false, "unmeasured device attribute");
  }
  return CUDA_SUCCESS;
}
CUresult cuCtxPushCurrent(CUcontext context) {
  require(context == address(0xc000), "cleanup must enter the retained context");
  ++driver.pushes;
  if (driver.fail_push) return 1;
  driver.previous = driver.context;
  driver.context = context;
  return CUDA_SUCCESS;
}
CUresult cuCtxPopCurrent(CUcontext* context) {
  ++driver.pops;
  if (driver.fail_pop) return 1;
  *context = driver.wrong_popped ? address(0xffff) : driver.context;
  driver.context = driver.previous;
  return CUDA_SUCCESS;
}
CUresult cuModuleLoadData(CUmodule* module, const void* image) {
  const auto status = driver.prepare();
  if (status != CUDA_SUCCESS && !driver.handle_on_failed_load) return status;
  require(image != nullptr, "embedded image is absent");
  const auto marker = *static_cast<const unsigned char*>(image);
  require(marker == 1 || marker == 2, "unrecognized test image");
  *module = address(marker);
  ++driver.loads;
  return status;
}
CUresult cuModuleUnload(CUmodule module) {
  require(driver.context == address(0xc000), "module unloaded in the wrong context");
  require(driver.owner_probe == nullptr || !driver.owner_probe->expired(),
          "context owner must survive native module destruction");
  require(driver.unloads < static_cast<int>(driver.unloaded.size()), "unexpected unload count");
  driver.unloaded[driver.unloads++] = module;
  return driver.unloads == driver.fail_unload ? 1 : CUDA_SUCCESS;
}
CUresult cuModuleGetFunction(CUfunction* function, CUmodule module, const char* name) {
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  constexpr const char* decode = "_ZN10flashinfer16sparse_mla_sm12031sparse_mla_decode_dsv3_2_kernelIL9ModelType2ELi64ELi2048ELi64EEEvPK13__nv_bfloat16PKhPKiPS3_PfS9_iiifm";
  constexpr const char* merge = "_ZN10flashinfer16sparse_mla_sm12035sparse_mla_decode_dsv4_merge_kernelILi64ELi512ELi64ELi8EEEvPK13__nv_bfloat16PKfPS2_PfS6_ii";
  require(name != nullptr, "entry name is absent");
  if (std::strcmp(name, decode) == 0 && module == address(1)) *function = address(0x101);
  else if (std::strcmp(name, merge) == 0 && module == address(1)) *function = address(0x102);
  else if (std::strcmp(name, "mirage_sparse_mla_lengths") == 0 && module == address(2))
    *function = address(0x201);
  else require(false, "entry must be the measured mangled name in the correct module");
  ++driver.functions;
  return CUDA_SUCCESS;
}
CUresult cuFuncLoad(CUfunction function) {
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  require(function == address(0x101) || function == address(0x102) || function == address(0x201),
          "unrecognized function preload");
  ++driver.preloads;
  return CUDA_SUCCESS;
}
CUresult cuFuncSetAttribute(CUfunction function, CUfunction_attribute attribute, int value) {
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  require(function == address(0x101) &&
              attribute == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES && value == 98608,
          "only decode's measured maximum dynamic shared memory may be prepared");
  ++driver.attributes;
  return CUDA_SUCCESS;
}
CUresult cuLaunchKernel(CUfunction function, unsigned gx, unsigned gy, unsigned gz,
                        unsigned bx, unsigned by, unsigned bz, unsigned smem,
                        CUstream stream, void** arguments, void** extra) {
  require(driver.kernel_calls < 3 && arguments != nullptr && extra == nullptr,
          "unexpected launch protocol");
  auto& call = driver.kernels[driver.kernel_calls++];
  call.function = function;
  call.grid = {gx, gy, gz}; call.block = {bx, by, bz}; call.smem = smem; call.stream = stream;
  if (function == address(0x201)) {
    call.integers[0] = *static_cast<int*>(arguments[0]);
    call.integers[1] = *static_cast<int*>(arguments[1]);
    call.pointers[0] = *static_cast<CUdeviceptr*>(arguments[2]);
  } else if (function == address(0x101)) {
    for (int index = 0; index < 6; ++index)
      call.pointers[index] = *static_cast<CUdeviceptr*>(arguments[index]);
    for (int index = 0; index < 3; ++index)
      call.integers[index] = *static_cast<int*>(arguments[6 + index]);
    call.scale = *static_cast<float*>(arguments[9]);
    call.kv_stride = *static_cast<std::size_t*>(arguments[10]);
  } else if (function == address(0x102)) {
    for (int index = 0; index < 5; ++index)
      call.pointers[index] = *static_cast<CUdeviceptr*>(arguments[index]);
    call.integers[0] = *static_cast<int*>(arguments[5]);
    call.integers[1] = *static_cast<int*>(arguments[6]);
  } else require(false, "unprepared function reached launch");
  return driver.kernel_calls == driver.fail_submission ? 1 : CUDA_SUCCESS;
}
}

int main() {
  exact_descriptor_admission();
  owned_preloaded_activation();
  activation_limits_launches_to_selected_profiles();
  measured_launch_without_heap();
  // Literal valid counts at both page edges; decode/merge still have one query.
  measured_launch_without_heap(1, 2);
  measured_launch_without_heap(63, 64);
  measured_launch_without_heap(64, 65);
  measured_launch_without_heap(127, 128);
  // Capacity two with one active row must retain M1 launch geometry; the
  // measured M2 path uses two rows/chunks=6 and clamps lengths on-device.
  measured_profile_launch_without_heap(true, 1, 0, 1);
  measured_profile_launch_without_heap(true, 1, 2111, 2112);
  measured_profile_launch_without_heap(true, 2, 2048, 2049);
  measured_profile_launch_without_heap(true, 2, 2110, 2111);
  launch_ranges_and_fixed_scope_are_fail_closed();
  launch_errors_stop_at_the_failed_native_boundary();
  activation_rejects_unowned_contexts_and_unadmitted_nodes();
  activation_failures_retire_every_acquired_module();
  cleanup_failure_terminates_instead_of_returning();
  shared_instance_does_not_retain_launch_state();
  std::cout << "SparseMLA host contract: pass\n";
}
