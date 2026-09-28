#include "mirage/backends/glm_moe_dsa_resident/attention_output_plugin.hpp"

#include <cuda.h>
#include <array>
#include <atomic>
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

std::atomic_bool forbid_attention_output_heap{false};

void* operator new(std::size_t bytes) {
  if (forbid_attention_output_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  if (void* value = std::malloc(bytes == 0 ? 1 : bytes)) return value;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_attention_output_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  void* value = nullptr;
  if (::posix_memalign(&value, static_cast<std::size_t>(alignment), bytes == 0 ? 1 : bytes) == 0)
    return value;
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
void operator delete(void* value) noexcept { std::free(value); }
void operator delete[](void* value) noexcept { std::free(value); }
void operator delete(void* value, std::size_t) noexcept { std::free(value); }
void operator delete[](void* value, std::size_t) noexcept { std::free(value); }
void operator delete(void* value, std::align_val_t) noexcept { std::free(value); }
void operator delete[](void* value, std::align_val_t) noexcept { std::free(value); }
void operator delete(void* value, std::size_t, std::align_val_t) noexcept { std::free(value); }
void operator delete[](void* value, std::size_t, std::align_val_t) noexcept { std::free(value); }
void operator delete(void* value, const std::nothrow_t&) noexcept { std::free(value); }
void operator delete[](void* value, const std::nothrow_t&) noexcept { std::free(value); }
void operator delete(void* value, std::align_val_t, const std::nothrow_t&) noexcept { std::free(value); }
void operator delete[](void* value, std::align_val_t, const std::nothrow_t&) noexcept { std::free(value); }

namespace {
using namespace mirage;
using mirage::backends::glm_moe_dsa_resident::attention_output_plugin;
using mirage::backends::glm_moe_dsa_resident::AttentionOutputActivationInput;

void require(bool condition, const char* message) {
  if (!condition) {
    forbid_attention_output_heap = false;
    std::cerr << message << '\n';
    std::exit(1);
  }
}

void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }

// Only the external CUDA Driver boundary is replaced. No GPU math is faked.
struct Driver final {
  struct Map {
    CUtensorMapDataType dtype{};
    void* base{};
    std::array<cuuint64_t, 2> shape{};
    cuuint64_t stride{};
    std::array<cuuint32_t, 2> box{};
    CUtensorMapSwizzle swizzle{};
    bool operator==(const Map&) const = default;
  };
  struct Kernel {
    CUfunction function{};
    unsigned grid{}, block{}, smem{};
    CUstream stream{};
    std::array<CUdeviceptr, 7> pointers{};
    std::array<std::uint32_t, 6> integers{};
    std::array<std::uint64_t, 5> maps{};
  };
  CUcontext context{address(0xc000)}, previous{};
  int major{12}, minor{1}, sms{48};
  int preparations{}, fail_preparation{};
  int loads{}, lookups{}, preloads{}, attributes{}, unloads{}, pushes{}, pops{};
  bool failed_load_leaves_handle{true};
  bool fail_current{}, fail_push{}, fail_pop{}, wrong_popped{};
  int fail_unload{};
  std::array<int, 16> roles{};
  std::array<CUmodule, 16> unloaded{};
  int map_count{}, kernel_count{}, fail_map{}, fail_kernel{};
  std::array<Map, 5> maps{};
  std::array<Kernel, 2> kernels{};
  CUresult prepare() { return ++preparations == fail_preparation ? 1 : CUDA_SUCCESS; }
  void clear_launch() {
    map_count = kernel_count = fail_map = fail_kernel = 0;
    maps = {};
    kernels = {};
  }
};
thread_local Driver driver;

std::size_t module_index(CUmodule module) {
  const auto value = reinterpret_cast<std::uintptr_t>(module);
  require(value > 0x100 && value < 0x110, "external fake received an unknown module");
  return value - 0x100;
}

struct Node final {
  RuntimeTensorDescriptorV1 input{
      "attention_value", 32768, ScalarType::bf16, 3,
      {1, 64, 256}, {16384, 256, 1}};
  RuntimeTensorDescriptorV1 output{
      "attention_output", 12288, ScalarType::bf16, 2,
      {1, 6144}, {6144, 1}};
  ResidentOperandDescriptorV1 operands[2]{
      {"weight", 0, 100663296, ScalarType::fp8_e4m3, 2,
       {6144, 16384}, {16384, 1}},
      {"scale", 100663296, 786432, ScalarType::int32, 2,
       {6144, 32}, {1, 6144}}};
  ResidentNodeDescriptorV1 descriptor{
      "layer.0.attention_output", "glm_moe_dsa.fp8_attention_output.v1",
      "sm_121", 16896, 256, &input, 1, &output, 1, nullptr, 0, operands, 2};
};

struct Request final {
  const void* inputs[1]{address(0x100000)};
  void* outputs[1]{address(0x200000)};
  const void* operands[2]{address(0x10000000), address(0x20000000)};
  ResidentLaunchV1 request;
  explicit Request(const Node& node)
      : request{&node.descriptor, inputs, outputs, nullptr, operands, address(0x30000000),
                1, 7, 42, address(0x50000000)} {}
};

void descriptor_admission() {
  const auto& plugin = attention_output_plugin();
  require(plugin.abi_version == kernel_plugin_abi_v1 && plugin.kernel_count == 1 &&
              std::strcmp(plugin.kernel_ids[0], "glm_moe_dsa.fp8_attention_output.v1") == 0 &&
              plugin.validate != nullptr,
          "attention output must expose its exact v1 kernel ID");
  Node node;
  const char* reason = "not cleared";
  require(plugin.validate(&node.descriptor, &reason) && reason == nullptr,
          "the measured o-proj physical descriptor must be accepted");
  node.descriptor.workspace_bytes = 16884;
  require(!plugin.validate(&node.descriptor, &reason) && reason != nullptr,
          "the Oracle's 500-byte span cannot replace full 512-byte TMA scales");
  node.descriptor.workspace_bytes = 16896;
  node.descriptor.kernel_id = "glm_moe_dsa.fp8_q_b.v1";
  require(!plugin.validate(&node.descriptor, nullptr), "an unrelated kernel ID must fail closed");
}

void owned_activation() {
  driver = {};
  const auto& plugin = attention_output_plugin();
  require(plugin.create != nullptr && plugin.destroy != nullptr,
          "owned native activation callbacks must exist");
  Node first, second;
  second.descriptor.operation_id = "another.opaque.node";
  const ResidentNodeDescriptorV1* nodes[]{&first.descriptor, &second.descriptor};
  auto owner = std::make_shared<int>(7);
  std::weak_ptr<int> weak = owner;
  AttentionOutputActivationInput activation{driver.context, owner};
  const char* reason = "not cleared";
  auto* instance = plugin.create(&activation, nodes, 2, &reason);
  require(instance != nullptr && reason == nullptr && driver.loads == 2 &&
              driver.lookups == 2 && driver.preloads == 2 && driver.attributes == 1,
          "two selected nodes must share two fully preloaded modules/functions");
  activation.context_owner.reset();
  owner.reset();
  require(!weak.expired(), "Plugin instance must retain the actual context owner");
  driver.context = address(0xd000);
  plugin.destroy(instance);
  require(driver.unloads == 2 && driver.unloaded[0] == address(0x102) &&
              driver.unloaded[1] == address(0x101) && driver.pushes == 1 && driver.pops == 1 &&
              driver.context == address(0xd000) && weak.expired(),
          "destroy must reverse-unload under its owner and restore the caller context");
  plugin.destroy(nullptr);
}

void measured_launch_chain() {
  driver = {};
  const auto& plugin = attention_output_plugin();
  require(plugin.launch != nullptr, "attention output must provide its native launch callback");
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  AttentionOutputActivationInput activation{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&activation, nodes, 1, nullptr);
  require(instance != nullptr, "launch fixture activation failed");
  Request request(node);
  require(plugin.launch(instance, &request.request) == 0 && driver.map_count == 5 && driver.kernel_count == 2,
          "o-proj must submit only quant and F1 GEMM");
  // Transcribed from actual receipt fields plus source-defined byte strides.
  const std::array<Driver::Map, 5> expected{{
      {CU_TENSOR_MAP_DATA_TYPE_UINT8, address(0x10000000), {16384, 6144}, 16384, {64, 128}, CU_TENSOR_MAP_SWIZZLE_64B},
      {CU_TENSOR_MAP_DATA_TYPE_UINT8, address(0x30000000), {16384, 1}, 16384, {64, 16}, CU_TENSOR_MAP_SWIZZLE_64B},
      {CU_TENSOR_MAP_DATA_TYPE_INT32, address(0x20000000), {6144, 32}, 24576, {128, 1}, CU_TENSOR_MAP_SWIZZLE_NONE},
      {CU_TENSOR_MAP_DATA_TYPE_INT32, address(0x30004000), {4, 32}, 16, {16, 1}, CU_TENSOR_MAP_SWIZZLE_NONE},
      {CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, address(0x200000), {6144, 6144}, 12288, {16, 128}, CU_TENSOR_MAP_SWIZZLE_NONE}}};
  require(driver.maps == expected, "all five o-proj TMA descriptors must retain actual physical layout");
  const auto& quant = driver.kernels[0];
  require(quant.function == address(0x102) && quant.grid == 8 && quant.block == 256 && quant.smem == 0 &&
              quant.pointers == std::array<CUdeviceptr, 7>{0x100000, 0x30000000, 0x30004000, 0, 0, 0, 0},
          "eight existing hidden-quant CTAs must cover 16384 inputs and full 512-byte scales");
  const auto& gemm = driver.kernels[1];
  require(gemm.function == address(0x101) && gemm.grid == 48 && gemm.block == 384 && gemm.smem == 98816 &&
              gemm.pointers == std::array<CUdeviceptr, 7>{0x200000, 0, 0, 0, 0, 0, 0} &&
              gemm.integers == std::array<std::uint32_t, 6>{6144, 1, 16384, 1, 6144, 0} &&
              gemm.maps == std::array<std::uint64_t, 5>{1, 2, 3, 4, 5} &&
              quant.stream == request.request.stream && gemm.stream == request.request.stream,
          "the measured eighteen-argument F1 launch must receive seven pointers, six scalars and five by-value maps");
  require(driver.loads == 2 && driver.preloads == 2 && driver.attributes == 1 &&
              driver.pushes == 0 && driver.pops == 0,
          "launch must not reload, reconfigure or change the current context");
  plugin.destroy(instance);
}

void malformed_descriptors_are_rejected_before_cuda() {
  const auto& plugin = attention_output_plugin();
  AttentionOutputActivationInput activation{address(0xc000), std::make_shared<int>(7)};
  using Mutation = void (*)(Node&);
  const Mutation mutations[]{
      [](Node& n) { n.descriptor.operation_id = nullptr; },
      [](Node& n) { n.descriptor.operation_id = ""; },
      [](Node& n) { n.descriptor.kernel_id = nullptr; },
      [](Node& n) { n.descriptor.kernel_id = "glm_moe_dsa.fp8_dense_swiglu.v1"; },
      [](Node& n) { n.descriptor.target_sm = "sm_120"; },
      [](Node& n) { n.descriptor.workspace_bytes = 0; },
      [](Node& n) { n.descriptor.workspace_bytes = 16884; },
      [](Node& n) { n.descriptor.workspace_bytes = 17152; },
      [](Node& n) { n.descriptor.workspace_alignment = 128; },
      [](Node& n) { n.descriptor.input_count = 0; },
      [](Node& n) { n.descriptor.input_count = 2; },
      [](Node& n) { n.descriptor.inputs = nullptr; },
      [](Node& n) { n.descriptor.output_count = 0; },
      [](Node& n) { n.descriptor.output_count = 2; },
      [](Node& n) { n.descriptor.outputs = nullptr; },
      [](Node& n) { n.descriptor.mutable_state_count = 1; },
      [](Node& n) { n.descriptor.resident_operand_count = 1; },
      [](Node& n) { n.descriptor.resident_operand_count = 3; },
      [](Node& n) { n.descriptor.resident_operands = nullptr; },
      [](Node& n) { n.input.buffer_id = nullptr; },
      [](Node& n) { n.input.dtype = ScalarType::fp16; },
      [](Node& n) { n.input.bytes = 32766; },
      [](Node& n) { n.input.rank = 2; },
      [](Node& n) { n.input.shape[0] = 2; },
      [](Node& n) { n.input.shape[1] = 32; },
      [](Node& n) { n.input.shape[2] = 512; },
      [](Node& n) { n.input.shape[3] = 1; },
      [](Node& n) { n.input.element_strides[0] = 32768; },
      [](Node& n) { n.input.element_strides[1] = 512; },
      [](Node& n) { n.input.element_strides[2] = 2; },
      [](Node& n) { n.input.element_strides[3] = 1; },
      [](Node& n) { n.output.buffer_id = ""; },
      [](Node& n) { n.output.dtype = ScalarType::fp32; },
      [](Node& n) { n.output.bytes = 24576; },
      [](Node& n) { n.output.rank = 3; },
      [](Node& n) { n.output.shape[0] = 2; },
      [](Node& n) { n.output.shape[1] = 6143; },
      [](Node& n) { n.output.shape[2] = 1; },
      [](Node& n) { n.output.element_strides[0] = 6145; },
      [](Node& n) { n.output.element_strides[1] = 2; },
      [](Node& n) { n.output.element_strides[3] = 1; },
      [](Node& n) { n.operands[0].view_id = ""; },
      [](Node& n) { n.operands[0].dtype = ScalarType::fp8_e5m2; },
      [](Node& n) { n.operands[0].bytes -= 1; },
      [](Node& n) { n.operands[0].rank = 3; },
      [](Node& n) { n.operands[0].shape[0] = 16384; },
      [](Node& n) { n.operands[0].shape[1] = 6144; },
      [](Node& n) { n.operands[0].shape[3] = 1; },
      [](Node& n) { n.operands[0].element_strides[0] = 1; },
      [](Node& n) { n.operands[0].element_strides[1] = 6144; },
      [](Node& n) { n.operands[0].offset = 1; },
      [](Node& n) { n.operands[0].offset = std::numeric_limits<std::size_t>::max() - 15; },
      [](Node& n) { n.operands[1].view_id = nullptr; },
      [](Node& n) { n.operands[1].dtype = ScalarType::fp32; },
      [](Node& n) { n.operands[1].bytes = 6144 * 128 * 4; },
      [](Node& n) { n.operands[1].shape[1] = 128; },
      [](Node& n) { n.operands[1].element_strides[0] = 32; },
      [](Node& n) { n.operands[1].element_strides[1] = 1; },
      [](Node& n) { n.operands[1].element_strides[2] = 1; },
      [](Node& n) { n.operands[1].offset = 0; },
      [](Node& n) { n.operands[1].offset -= 16; },
      [](Node& n) { n.operands[1].offset = std::numeric_limits<std::size_t>::max() - 15; }};
  for (const auto mutate : mutations) {
    driver = {};
    Node node;
    mutate(node);
    const char* reason = nullptr;
    const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
    require(!plugin.validate(&node.descriptor, &reason) && reason != nullptr,
            "a malformed physical descriptor must fail validation");
    require(plugin.create(&activation, nodes, 1, &reason) == nullptr && reason != nullptr &&
                driver.preparations == 0 && driver.loads == 0,
            "descriptor rejection must precede every native preparation call");
  }
  require(!plugin.validate(nullptr, nullptr), "null descriptor must fail closed");
}

void create_preparation_failure_cleanup() {
  const auto& plugin = attention_output_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  auto owner = std::make_shared<int>(7);
  AttentionOutputActivationInput activation{address(0xc000), owner};
  for (int failure = 1; failure <= 13; ++failure) {
    for (bool sticky : {false, true}) {
      driver = {};
      driver.fail_preparation = failure;
      driver.failed_load_leaves_handle = sticky;
      const char* reason = nullptr;
      require(plugin.create(&activation, nodes, 1, &reason) == nullptr && reason != nullptr,
              "every native preparation failure must reject activation");
      const int acquired = failure < 7 ? 0 : (failure < 10 ? 1 : 2);
      const int expected = acquired - (!sticky && (failure == 7 || failure == 10) ? 1 : 0);
      require(driver.unloads == expected && owner.use_count() == 2,
              "failed activation must unload every nonnull acquired handle and release its owner reference");
      if (expected == 2)
        require(driver.unloaded[0] == address(0x102) && driver.unloaded[1] == address(0x101),
                "partial-load cleanup must use reverse module order");
    }
  }
  driver = {};
  forbid_attention_output_heap = true;
  const char* reason = nullptr;
  auto* instance = plugin.create(&activation, nodes, 1, &reason);
  forbid_attention_output_heap = false;
  require(instance == nullptr && reason != nullptr && driver.loads == 0 && owner.use_count() == 2,
          "host activation allocation failure must not acquire native handles");
}

void activation_ownership_and_device_are_required() {
  const auto& plugin = attention_output_plugin();
  Node node, bad;
  bad.descriptor.kernel_id = "unknown";
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  const ResidentNodeDescriptorV1* mixed[]{&node.descriptor, &bad.descriptor};
  const ResidentNodeDescriptorV1* null_node[]{nullptr};
  AttentionOutputActivationInput activation{address(0xc000), std::make_shared<int>(7)};
  driver = {};
  require(plugin.create(nullptr, nodes, 1, nullptr) == nullptr &&
              plugin.create(&activation, nullptr, 1, nullptr) == nullptr &&
              plugin.create(&activation, nodes, 0, nullptr) == nullptr &&
              plugin.create(&activation, mixed, 2, nullptr) == nullptr &&
              plugin.create(&activation, null_node, 1, nullptr) == nullptr && driver.preparations == 0,
          "all selected nodes and activation arguments must be validated before CUDA");
  auto invalid = activation;
  invalid.expected_context = nullptr;
  require(plugin.create(&invalid, nodes, 1, nullptr) == nullptr, "null owned context must fail");
  invalid = activation;
  invalid.context_owner = std::shared_ptr<const void>(std::shared_ptr<const void>{}, address(0xc000));
  require(invalid.context_owner.get() != nullptr && invalid.context_owner.use_count() == 0 &&
              plugin.create(&invalid, nodes, 1, nullptr) == nullptr && driver.preparations == 0,
          "a non-owning shared_ptr alias is not context ownership");
  for (int index = 0; index < 4; ++index) {
    driver = {};
    if (index == 0) driver.major = 10;
    if (index == 1) driver.minor = 0;
    if (index == 2) driver.sms = 47;
    if (index == 3) driver.context = address(0xd000);
    require(plugin.create(&activation, nodes, 1, nullptr) == nullptr && driver.loads == 0 &&
                driver.pushes == 0 && driver.pops == 0,
            "activation may not change context or admit an unmeasured device");
  }
}

void* request_pointer(const Request& request, std::size_t index) {
  if (index == 0) return const_cast<void*>(request.inputs[0]);
  if (index == 1) return request.outputs[0];
  if (index < 4) return const_cast<void*>(request.operands[index - 2]);
  return request.request.workspace;
}
void set_request_pointer(Request& request, std::size_t index, void* value) {
  if (index == 0) request.inputs[0] = value;
  else if (index == 1) request.outputs[0] = value;
  else if (index < 4) request.operands[index - 2] = value;
  else request.request.workspace = value;
}

void all_borrowed_ranges_are_checked_before_submission() {
  driver = {};
  const auto& plugin = attention_output_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  AttentionOutputActivationInput activation{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&activation, nodes, 1, nullptr);
  require(instance != nullptr, "range fixture activation failed");
  constexpr std::size_t bytes[]{32768, 12288, 100663296, 786432, 16896};
  auto reject_request = [&](Request& request) {
    driver.clear_launch();
    const int preparations = driver.preparations;
    require(plugin.launch(instance, &request.request) == static_cast<int>(KernelStatusV1::invalid_launch) &&
                driver.preparations == preparations && driver.map_count == 0 && driver.kernel_count == 0,
            "invalid borrowed memory must fail before any CUDA call");
  };
  for (std::size_t index = 0; index < 5; ++index) {
    for (int mutation = 0; mutation < 3; ++mutation) {
      Request request(node);
      const auto base = reinterpret_cast<std::uintptr_t>(request_pointer(request, index));
      set_request_pointer(request, index, mutation == 0 ? nullptr :
          address(mutation == 1 ? base + 1 : std::numeric_limits<std::uintptr_t>::max() - bytes[index] + 1));
      reject_request(request);
    }
    for (std::size_t other = index + 1; other < 5; ++other) {
      for (bool partial : {false, true}) {
        Request request(node);
        const auto base = reinterpret_cast<std::uintptr_t>(request_pointer(request, index));
        const auto overlap = partial ? bytes[index] - (other == 4 ? 256U : 16U) : 0;
        set_request_pointer(request, other, address(base + overlap));
        reject_request(request);
      }
    }
  }
  Request tail(node);
  tail.outputs[0] = address(0x30000000 + 16880);
  reject_request(tail);
  Request adjacent(node);
  std::uintptr_t cursor = 0x100000;
  for (std::size_t index = 0; index < 5; ++index) {
    set_request_pointer(adjacent, index, address(cursor));
    cursor += bytes[index];
  }
  driver.clear_launch();
  require(plugin.launch(instance, &adjacent.request) == 0,
          "touching half-open ranges must remain valid without reserving the large CD descriptor extent");
  plugin.destroy(instance);
}

void launch_rejections_and_partial_failures() {
  driver = {};
  const auto& plugin = attention_output_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  AttentionOutputActivationInput activation{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&activation, nodes, 1, nullptr);
  require(instance != nullptr, "failure fixture activation failed");
  Request request(node);
  require(plugin.launch(nullptr, &request.request) == 1 && plugin.launch(instance, nullptr) == 1,
          "null launch arguments must fail closed");
  for (int mutation = 0; mutation < 9; ++mutation) {
    Request bad(node);
    if (mutation < 3) bad.request.stream = address(static_cast<std::uintptr_t>(mutation));
    if (mutation == 3) bad.request.tokens = 0;
    if (mutation == 4) bad.request.tokens = 2;
    if (mutation == 5) bad.request.inputs = nullptr;
    if (mutation == 6) bad.request.outputs = nullptr;
    if (mutation == 7) bad.request.resident_operands = nullptr;
    if (mutation == 8) bad.request.descriptor = nullptr;
    driver.clear_launch();
    const int before = driver.preparations;
    require(plugin.launch(instance, &bad.request) == 1 && driver.preparations == before && driver.map_count == 0,
            "default streams, bad token count and absent pointer arrays must fail before CUDA");
  }
  node.descriptor.kernel_id = "unknown";
  require(plugin.launch(instance, &request.request) == 2, "unrecognized launch descriptor must be incompatible");
  node.descriptor.kernel_id = "glm_moe_dsa.fp8_attention_output.v1";
  for (int fail = 1; fail <= 5; ++fail) {
    driver.clear_launch();
    driver.fail_map = fail;
    require(plugin.launch(instance, &request.request) == 3 && driver.map_count == fail && driver.kernel_count == 0,
            "TMA failure must submit no kernel");
  }
  for (int fail = 1; fail <= 2; ++fail) {
    driver.clear_launch();
    driver.fail_kernel = fail;
    require(plugin.launch(instance, &request.request) == 3 && driver.map_count == 5 && driver.kernel_count == fail &&
                driver.unloads == 0, "partial submission must report failure without releasing resources");
  }
  driver.clear_launch();
  driver.context = address(0xd000);
  require(plugin.launch(instance, &request.request) == 3 && driver.map_count == 0 &&
              driver.pushes == 0 && driver.pops == 0 && driver.context == address(0xd000),
          "launch on the wrong context must fail without switching it");
  driver.context = activation.expected_context;
  driver.fail_current = true;
  require(plugin.launch(instance, &request.request) == 3 && driver.map_count == 0,
          "an unproven current context must submit nothing");
  driver.fail_current = false;
  driver.clear_launch();
  request.request.position = std::numeric_limits<std::uint64_t>::max();
  request.request.session_id = 999;
  forbid_attention_output_heap = true;
  const auto status = plugin.launch(instance, &request.request);
  forbid_attention_output_heap = false;
  require(status == 0 && driver.loads == 2 && driver.preloads == 2 && driver.attributes == 1 &&
              driver.pushes == 0 && driver.pops == 0,
          "position-independent M1 launch must allocate no heap and not repeat preparation");
  plugin.destroy(instance);
}

void cleanup_failures_cannot_release_ownership() {
  for (int failure = 0; failure < 5; ++failure) {
    const auto child = ::fork();
    require(child >= 0, "host cleanup death-test fork failed");
    if (child == 0) {
      std::set_terminate([] { ::_exit(77); });
      driver = {};
      Node node;
      const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
      AttentionOutputActivationInput activation{driver.context, std::make_shared<int>(7)};
      const auto& plugin = attention_output_plugin();
      auto* instance = plugin.create(&activation, nodes, 1, nullptr);
      if (instance == nullptr) ::_exit(3);
      driver.context = address(0xd000);
      if (failure == 0) driver.fail_push = true;
      if (failure == 1) driver.fail_unload = 1;
      if (failure == 2) driver.fail_unload = 2;
      if (failure == 3) driver.fail_pop = true;
      if (failure == 4) driver.wrong_popped = true;
      plugin.destroy(instance);
      ::_exit(4);
    }
    int status{};
    require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 77,
            "uncertain unload/context restoration must terminate before returning ownership");
  }
}

void separate_instances_and_interleaved_sessions() {
  driver = {};
  const auto& plugin = attention_output_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  auto owner = std::make_shared<int>(7);
  std::weak_ptr<int> weak = owner;
  AttentionOutputActivationInput activation{driver.context, owner};
  auto* first = plugin.create(&activation, nodes, 1, nullptr);
  auto* second = plugin.create(&activation, nodes, 1, nullptr);
  require(first != nullptr && second != nullptr && first != second && driver.loads == 4 &&
              driver.preloads == 4 && driver.attributes == 2,
          "two activations must independently retain/preload their native handles");
  Request a(node), b(node);
  b.inputs[0] = address(0x1100000);
  b.outputs[0] = address(0x1200000);
  b.request.workspace = address(0x31000000);
  b.request.stream = address(0x60000000);
  b.request.session_id = 23;
  for (int index = 0; index < 6; ++index) {
    driver.clear_launch();
    auto& request = index % 2 == 0 ? a : b;
    auto* instance = index % 2 == 0 ? first : second;
    require(plugin.launch(instance, &request.request) == 0 &&
                driver.kernels[1].pointers[0] == reinterpret_cast<std::uintptr_t>(request.outputs[0]) &&
                driver.kernels[0].pointers[1] == reinterpret_cast<std::uintptr_t>(request.request.workspace) &&
                driver.kernels[1].stream == request.request.stream &&
                driver.kernels[1].function == address(index % 2 == 0 ? 0x101 : 0x103),
            "intervening instance/session launches must not leave borrowed state behind");
  }
  activation.context_owner.reset();
  owner.reset();
  plugin.destroy(first);
  require(!weak.expired(), "destroying one instance must not release the other instance's owner");
  driver.clear_launch();
  require(plugin.launch(second, &b.request) == 0 && driver.kernels[1].function == address(0x103),
          "the second instance must remain independently usable");
  plugin.destroy(second);
  require(weak.expired() && driver.unloads == 4, "all instance resources must release after both drains");
}

void concurrent_launches_use_only_local_submission_state() {
  driver = {};
  const auto& plugin = attention_output_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  AttentionOutputActivationInput activation{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&activation, nodes, 1, nullptr);
  require(instance != nullptr, "concurrency fixture activation failed");
  const auto prepared = driver;
  std::atomic_int ready{0};
  std::atomic_bool go{false};
  std::array<bool, 2> okay{true, true};
  auto run = [&](std::size_t index) {
    driver = prepared;  // Independent external Driver observations per thread.
    Request request(node);
    const auto offset = (index + 1) * 0x1000000;
    request.inputs[0] = address(0x100000 + offset);
    request.outputs[0] = address(0x200000 + offset);
    request.request.workspace = address(0x30000000 + offset);
    request.request.stream = address(0x70000000 + offset);
    ready.fetch_add(1, std::memory_order_release);
    while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
    for (int iteration = 0; iteration < 64; ++iteration) {
      driver.clear_launch();
      okay[index] = okay[index] && plugin.launch(instance, &request.request) == 0 &&
          driver.map_count == 5 && driver.kernel_count == 2 &&
          driver.kernels[0].pointers[0] == reinterpret_cast<std::uintptr_t>(request.inputs[0]) &&
          driver.kernels[0].pointers[2] == reinterpret_cast<std::uintptr_t>(request.request.workspace) + 16384 &&
          driver.kernels[1].pointers[0] == reinterpret_cast<std::uintptr_t>(request.outputs[0]) &&
          driver.kernels[0].stream == request.request.stream && driver.kernels[1].stream == request.request.stream &&
          driver.kernels[1].maps == std::array<std::uint64_t, 5>{1, 2, 3, 4, 5} &&
          driver.loads == 2 && driver.preloads == 2 && driver.attributes == 1 && driver.pushes == 0 && driver.pops == 0;
    }
  };
  std::thread first(run, 0), second(run, 1);
  while (ready.load(std::memory_order_acquire) != 2) std::this_thread::yield();
  forbid_attention_output_heap = true;
  go.store(true, std::memory_order_release);
  first.join();
  second.join();
  forbid_attention_output_heap = false;
  require(okay[0] && okay[1], "concurrent launch composition must be heap-free and not cross-wire sessions");
  plugin.destroy(instance);
}

void destroy_recovers_an_unproven_current_context() {
  driver = {};
  const auto& plugin = attention_output_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  AttentionOutputActivationInput activation{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&activation, nodes, 1, nullptr);
  require(instance != nullptr, "context recovery fixture activation failed");
  driver.context = address(0xd000);
  driver.fail_current = true;
  plugin.destroy(instance);
  require(driver.unloads == 2 && driver.pushes == 1 && driver.pops == 1 && driver.context == address(0xd000),
          "cleanup must recover the owned context and restore the previous stack after a failed current query");
}
}  // namespace

extern "C" CUresult cuInit(unsigned int flags) {
  require(flags == 0, "cuInit flags must be zero");
  return driver.prepare();
}
extern "C" CUresult cuCtxGetCurrent(CUcontext* context) {
  if (driver.fail_current) return 1;
  *context = driver.context;
  return driver.prepare();
}
extern "C" CUresult cuCtxGetDevice(CUdevice* device) {
  *device = 0;
  return driver.prepare();
}
extern "C" CUresult cuDeviceGetAttribute(int* value, CUdevice_attribute attribute, CUdevice device) {
  require(device == 0, "attributes must target the current device");
  if (attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR) *value = driver.major;
  else if (attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR) *value = driver.minor;
  else if (attribute == CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT) *value = driver.sms;
  else require(false, "unexpected device attribute");
  return driver.prepare();
}
extern "C" CUresult cuModuleLoadData(CUmodule* module, const void* image) {
  const int role = *static_cast<const unsigned char*>(image);
  require(role == 1 || role == 2, "only the two embedded native images may load");
  const auto status = driver.prepare();
  const int index = ++driver.loads;
  driver.roles[index] = role;
  if (status == CUDA_SUCCESS || driver.failed_load_leaves_handle) *module = address(0x100 + index);
  return status;
}
extern "C" CUresult cuModuleGetFunction(CUfunction* function, CUmodule module, const char* name) {
  const auto index = module_index(module);
  const char* expected = driver.roles[index] == 1
      ? "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj1ELj16384ELj128ELj128ELj1ELj128ELj16ELj64ELj64ELj64ELj0ELj10ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj128ELj1EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_"
      : "mirage_glm_shared_quantize_hidden_m1";
  require(name != nullptr && std::strcmp(name, expected) == 0, "native entry must match the measured o-proj or reused quantizer");
  ++driver.lookups;
  *function = module;
  return driver.prepare();
}
extern "C" CUresult cuFuncLoad(CUfunction function) {
  module_index(function);
  ++driver.preloads;
  return driver.prepare();
}
extern "C" CUresult cuFuncSetAttribute(CUfunction function, CUfunction_attribute attribute, int value) {
  require(driver.roles[module_index(function)] == 1 &&
              attribute == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES && value == 98816,
          "only the measured GEMM dynamic shared-memory limit may be configured");
  ++driver.attributes;
  return driver.prepare();
}
extern "C" CUresult cuModuleUnload(CUmodule module) {
  module_index(module);
  driver.unloaded[driver.unloads++] = module;
  return driver.unloads == driver.fail_unload ? 1 : CUDA_SUCCESS;
}
extern "C" CUresult cuCtxPushCurrent(CUcontext context) {
  ++driver.pushes;
  if (driver.fail_push) return 1;
  driver.previous = driver.context;
  driver.context = context;
  return CUDA_SUCCESS;
}
extern "C" CUresult cuCtxPopCurrent(CUcontext* context) {
  ++driver.pops;
  if (driver.fail_pop) return 1;
  *context = driver.wrong_popped ? address(0xbad) : driver.context;
  driver.context = driver.previous;
  return CUDA_SUCCESS;
}
extern "C" CUresult cuTensorMapEncodeTiled(
    CUtensorMap* map, CUtensorMapDataType dtype, cuuint32_t rank, void* base,
    const cuuint64_t* shape, const cuuint64_t* strides, const cuuint32_t* box,
    const cuuint32_t* element_strides, CUtensorMapInterleave interleave,
    CUtensorMapSwizzle swizzle, CUtensorMapL2promotion promotion, CUtensorMapFloatOOBfill oob) {
  require(rank == 2 && interleave == CU_TENSOR_MAP_INTERLEAVE_NONE &&
              promotion == CU_TENSOR_MAP_L2_PROMOTION_L2_256B && oob == CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE &&
              element_strides[0] == 1 && element_strides[1] == 1 &&
              reinterpret_cast<std::uintptr_t>(map) % 128 == 0 && driver.map_count < 5,
          "TMA must use the exact source-defined policies and 128-byte aligned object");
  const int index = driver.map_count++;
  driver.maps[index] = {dtype, base, {shape[0], shape[1]}, strides[0], {box[0], box[1]}, swizzle};
  map->opaque[0] = static_cast<std::uint64_t>(index + 1);
  return driver.map_count == driver.fail_map ? 1 : CUDA_SUCCESS;
}
extern "C" CUresult cuLaunchKernel(CUfunction function, unsigned gx, unsigned gy, unsigned gz,
                                    unsigned bx, unsigned by, unsigned bz, unsigned smem,
                                    CUstream stream, void** arguments, void** extra) {
  require(gy == 1 && gz == 1 && by == 1 && bz == 1 && extra == nullptr && arguments != nullptr &&
              driver.kernel_count < 2, "launch dimensions and normal parameter-array ABI must remain exact");
  auto& kernel = driver.kernels[driver.kernel_count++];
  kernel.function = function;
  kernel.grid = gx;
  kernel.block = bx;
  kernel.smem = smem;
  kernel.stream = stream;
  const bool gemm = driver.roles[module_index(function)] == 1;
  for (std::size_t index = 0; index < (gemm ? 7U : 3U); ++index)
    std::memcpy(&kernel.pointers[index], arguments[index], sizeof(CUdeviceptr));
  if (gemm) {
    for (std::size_t index = 0; index < 6; ++index)
      std::memcpy(&kernel.integers[index], arguments[7 + index], sizeof(std::uint32_t));
    for (std::size_t index = 0; index < 5; ++index) {
      require(reinterpret_cast<std::uintptr_t>(arguments[13 + index]) % 128 == 0,
              "GEMM maps must be by-value aligned objects, not pointers to map pointers");
      std::memcpy(&kernel.maps[index], arguments[13 + index], sizeof(std::uint64_t));
    }
  }
  return driver.kernel_count == driver.fail_kernel ? 1 : CUDA_SUCCESS;
}

int main() {
  descriptor_admission();
  owned_activation();
  measured_launch_chain();
  malformed_descriptors_are_rejected_before_cuda();
  create_preparation_failure_cleanup();
  activation_ownership_and_device_are_required();
  all_borrowed_ranges_are_checked_before_submission();
  launch_rejections_and_partial_failures();
  cleanup_failures_cannot_release_ownership();
  separate_instances_and_interleaved_sessions();
  concurrent_launches_use_only_local_submission_state();
  destroy_recovers_an_unproven_current_context();
  std::cout << "attention-output host contracts passed\n";
}
