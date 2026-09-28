#include "mirage/backends/glm_moe_dsa_resident/dense_ffn_plugin.hpp"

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
#include <sys/wait.h>
#include <unistd.h>

std::atomic_bool forbid_dense_heap{false};
void* operator new(std::size_t bytes) {
  if (forbid_dense_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  if (void* value = std::malloc(bytes == 0 ? 1 : bytes)) return value;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_dense_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  void* value = nullptr;
  if (::posix_memalign(&value, static_cast<std::size_t>(alignment), bytes == 0 ? 1 : bytes) == 0) return value;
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
using mirage::backends::glm_moe_dsa_resident::dense_ffn_plugin;
using mirage::backends::glm_moe_dsa_resident::DenseFfnActivationInput;

void require(bool condition, const char* message) {
  if (!condition) {
    forbid_dense_heap = false;
    std::cerr << message << '\n';
    std::exit(1);
  }
}
void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }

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
  int preparations{}, fail_preparation{}, loads{}, lookups{}, preloads{}, attributes{};
  int unloads{}, pushes{}, pops{}, fail_unload{};
  bool failed_load_leaves_handle{true}, null_load{}, null_function{};
  bool fail_current{}, fail_push{}, fail_pop{}, wrong_popped{};
  std::array<int, 16> roles{};
  std::array<CUmodule, 16> unloaded{};
  int map_count{}, kernel_count{}, fail_map{}, fail_kernel{};
  std::array<Map, 10> maps{};
  std::array<Kernel, 5> kernels{};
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
  require(value > 0x100 && value < 0x110, "unknown external fake module");
  return value - 0x100;
}

struct Node final {
  RuntimeTensorDescriptorV1 input{"arbitrary.input", 12288, ScalarType::bf16, 2,
                                 {1, 6144}, {6144, 1}};
  RuntimeTensorDescriptorV1 output{"arbitrary.output", 12288, ScalarType::bf16, 2,
                                  {1, 6144}, {6144, 1}};
  ResidentOperandDescriptorV1 operands[4]{
      {"gate-up.W", 0, 150994944, ScalarType::fp8_e4m3, 2, {24576, 6144}, {6144, 1}},
      {"gate-up.SF", 150994944, 1179648, ScalarType::int32, 2, {24576, 12}, {1, 24576}},
      {"down.W", 152174592, 75497472, ScalarType::fp8_e4m3, 2, {6144, 12288}, {12288, 1}},
      {"down.SF", 227672064, 589824, ScalarType::int32, 2, {6144, 24}, {1, 6144}}};
  ResidentNodeDescriptorV1 descriptor{
      "opaque.dense.operation", "glm_moe_dsa.fp8_dense_swiglu.v1", "sm_121",
      92928, 256, &input, 1, &output, 1, nullptr, 0, operands, 4};
};

struct Request final {
  const void* inputs[1]{address(0x100000)};
  void* outputs[1]{address(0x200000)};
  const void* operands[4]{address(0x10000000), address(0x20000000), address(0x30000000), address(0x40000000)};
  ResidentLaunchV1 request;
  explicit Request(const Node& node)
      : request{&node.descriptor, inputs, outputs, nullptr, operands, address(0x50000000),
                1, 7, 42, address(0x60000000)} {}
};

void exact_descriptor_admission() {
  const auto& plugin = dense_ffn_plugin();
  require(plugin.abi_version == kernel_plugin_abi_v1 && plugin.kernel_count == 1 &&
              std::strcmp(plugin.kernel_ids[0], "glm_moe_dsa.fp8_dense_swiglu.v1") == 0 &&
              plugin.validate != nullptr, "dense must expose its exact public v1 callback");
  Node node;
  const char* reason = "not cleared";
  require(plugin.validate(&node.descriptor, &reason) && reason == nullptr,
          "measured M1 operands and complete reserved workspace must be accepted");
  node.descriptor.operation_id = "another.layer.and.session";
  require(plugin.validate(&node.descriptor, nullptr), "operation and view IDs are opaque");
  for (std::size_t bytes : {std::size_t{0}, std::size_t{92800}, std::size_t{92916}, std::size_t{93184}}) {
    node.descriptor.workspace_bytes = bytes;
    require(!plugin.validate(&node.descriptor, &reason) && reason != nullptr,
            "shortened spans or unmeasured workspace sizes must fail closed");
  }
  node.descriptor.workspace_bytes = 92928;
  node.descriptor.kernel_id = "glm_moe_dsa.fp8_shared_swiglu.v1";
  require(!plugin.validate(&node.descriptor, nullptr), "shared/routed math is not dense FFN");
  require(!plugin.validate(nullptr, nullptr), "null descriptor must be rejected");
}

void owned_activation() {
  driver = {};
  const auto& plugin = dense_ffn_plugin();
  require(plugin.create != nullptr && plugin.destroy != nullptr,
          "dense must provide owned create/destroy callbacks");
  Node first, second;
  second.descriptor.operation_id = "opaque.second.dense.node";
  const ResidentNodeDescriptorV1* nodes[]{&first.descriptor, &second.descriptor};
  auto owner = std::make_shared<int>(7);
  std::weak_ptr<int> weak = owner;
  DenseFfnActivationInput activation{driver.context, owner};
  const char* reason = "not cleared";
  auto* instance = plugin.create(&activation, nodes, 2, &reason);
  require(instance != nullptr && reason == nullptr && driver.loads == 4 && driver.lookups == 4 &&
              driver.preloads == 4 && driver.attributes == 2,
          "all four independent modules/functions and both GEMM limits must be preloaded");
  activation.context_owner.reset();
  owner.reset();
  require(!weak.expired(), "instance must retain the owning context capability");
  driver.context = address(0xd000);
  plugin.destroy(instance);
  require(weak.expired() && driver.unloads == 4 && driver.pushes == 1 && driver.pops == 1 &&
              driver.context == address(0xd000) && driver.unloaded[0] == address(0x104) &&
              driver.unloaded[3] == address(0x101),
          "retirement must reverse-unload and restore the caller context before ownership release");
  plugin.destroy(nullptr);
}

void five_launch_contract() {
  driver = {};
  const auto& plugin = dense_ffn_plugin();
  require(plugin.launch != nullptr, "dense must expose its five-launch callback");
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  DenseFfnActivationInput activation{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&activation, nodes, 1, nullptr);
  require(instance != nullptr, "launch fixture activation failed");
  Request request(node);
  require(plugin.launch(instance, &request.request) == 0 && driver.map_count == 10 && driver.kernel_count == 5,
          "dense must submit quant, gate/up, BF16 activation, quant, down exactly once");
  // Independent expected addresses/layouts from receipt 9c52c225 and the
  // private scratch proposal. No fake writes or computes device values.
  const std::array<Driver::Map, 10> expected{{
      {CU_TENSOR_MAP_DATA_TYPE_UINT8, address(0x10000000), {6144, 24576}, 6144, {64, 128}, CU_TENSOR_MAP_SWIZZLE_64B},
      {CU_TENSOR_MAP_DATA_TYPE_UINT8, address(0x50000000), {6144, 1}, 6144, {64, 16}, CU_TENSOR_MAP_SWIZZLE_64B},
      {CU_TENSOR_MAP_DATA_TYPE_INT32, address(0x20000000), {24576, 12}, 98304, {128, 1}, CU_TENSOR_MAP_SWIZZLE_NONE},
      {CU_TENSOR_MAP_DATA_TYPE_INT32, address(0x50001800), {4, 12}, 16, {16, 1}, CU_TENSOR_MAP_SWIZZLE_NONE},
      {CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, address(0x50001900), {24576, 24576}, 49152, {16, 128}, CU_TENSOR_MAP_SWIZZLE_NONE},
      {CU_TENSOR_MAP_DATA_TYPE_UINT8, address(0x30000000), {12288, 6144}, 12288, {64, 128}, CU_TENSOR_MAP_SWIZZLE_64B},
      {CU_TENSOR_MAP_DATA_TYPE_UINT8, address(0x50013900), {12288, 1}, 12288, {64, 16}, CU_TENSOR_MAP_SWIZZLE_64B},
      {CU_TENSOR_MAP_DATA_TYPE_INT32, address(0x40000000), {6144, 24}, 24576, {128, 1}, CU_TENSOR_MAP_SWIZZLE_NONE},
      {CU_TENSOR_MAP_DATA_TYPE_INT32, address(0x50016900), {4, 24}, 16, {16, 1}, CU_TENSOR_MAP_SWIZZLE_NONE},
      {CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, address(0x200000), {6144, 6144}, 12288, {16, 128}, CU_TENSOR_MAP_SWIZZLE_NONE}}};
  require(driver.maps == expected, "all ten actual GEMM TMA physical contracts must remain exact");
  const unsigned roles[]{3, 1, 4, 3, 2}, grids[]{3, 48, 48, 6, 48};
  for (std::size_t index = 0; index < 5; ++index) {
    const auto& call = driver.kernels[index];
    const bool gemm = index == 1 || index == 4;
    require(call.function == address(0x100 + roles[index]) && call.grid == grids[index] &&
                call.block == (gemm ? 384U : 256U) && call.smem == (gemm ? 98816U : 0U) &&
                call.stream == request.request.stream,
            "five ordered submissions must use the caller stream and exact native geometry");
  }
  require(driver.kernels[0].pointers == std::array<CUdeviceptr, 7>{0x100000, 0x50000000, 0x50001800},
          "first quant must address only BF16 input, FP8 scratch and full 192-byte scale");
  require(driver.kernels[1].pointers == std::array<CUdeviceptr, 7>{0x50001900} &&
              driver.kernels[1].integers == std::array<std::uint32_t, 6>{24576, 1, 6144, 1, 24576, 0} &&
              driver.kernels[1].maps == std::array<std::uint64_t, 5>{1, 2, 3, 4, 5},
          "gate/up F1 must receive exactly seven pointers, six scalars, five aligned by-value maps");
  require(driver.kernels[2].pointers == std::array<CUdeviceptr, 7>{0x50001900, 0x5000d900},
          "activation must consume the whole gate/up pair and emit its separate BF16 activation");
  require(driver.kernels[3].pointers == std::array<CUdeviceptr, 7>{0x5000d900, 0x50013900, 0x50016900},
          "second quant must consume rounded BF16 activation and use full 384-byte scale");
  require(driver.kernels[4].pointers == std::array<CUdeviceptr, 7>{0x200000} &&
              driver.kernels[4].integers == std::array<std::uint32_t, 6>{6144, 1, 12288, 1, 6144, 0} &&
              driver.kernels[4].maps == std::array<std::uint64_t, 5>{6, 7, 8, 9, 10},
          "down F1 must target the caller BF16 output with its own measured maps");
  require(driver.loads == 4 && driver.preloads == 4 && driver.attributes == 2 && driver.pushes == 0 && driver.pops == 0,
          "launch cannot repeat preparation or change context");
  plugin.destroy(instance);
}

void descriptors_fail_before_cuda() {
  driver = {};
  const auto& plugin = dense_ffn_plugin();
  DenseFfnActivationInput activation{driver.context, std::make_shared<int>(7)};
  auto rejected = [&](Node& node) {
    const char* reason = nullptr;
    const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
    require(!plugin.validate(&node.descriptor, &reason) && reason != nullptr &&
                plugin.create(&activation, nodes, 1, nullptr) == nullptr && driver.preparations == 0,
            "malformed descriptor must be rejected before native preparation");
  };
  for (int mutation = 0; mutation < 15; ++mutation) {
    Node node;
    if (mutation == 0) node.descriptor.operation_id = nullptr;
    if (mutation == 1) node.descriptor.operation_id = "";
    if (mutation == 2) node.descriptor.kernel_id = nullptr;
    if (mutation == 3) node.descriptor.target_sm = "sm_120";
    if (mutation == 4) node.descriptor.target_sm = nullptr;
    if (mutation == 5) node.descriptor.workspace_alignment = 128;
    if (mutation == 6) node.descriptor.inputs = nullptr;
    if (mutation == 7) node.descriptor.input_count = 0;
    if (mutation == 8) node.descriptor.input_count = 2;
    if (mutation == 9) node.descriptor.outputs = nullptr;
    if (mutation == 10) node.descriptor.output_count = 2;
    if (mutation == 11) node.descriptor.mutable_state_count = 1;
    if (mutation == 12) node.descriptor.resident_operands = nullptr;
    if (mutation == 13) node.descriptor.resident_operand_count = 3;
    if (mutation == 14) node.descriptor.resident_operand_count = 5;
    rejected(node);
  }
  for (int tensor = 0; tensor < 6; ++tensor) {
    for (int mutation = 0; mutation < 14; ++mutation) {
      Node node;
      auto change = [&](auto& value) {
        if (mutation == 0) --value.bytes;
        if (mutation == 1) value.dtype = ScalarType::fp32;
        if (mutation == 2) value.rank = 3;
        if (mutation >= 3 && mutation <= 6) ++value.shape[mutation - 3];
        if (mutation >= 7 && mutation <= 10) ++value.element_strides[mutation - 7];
      };
      if (tensor < 2) {
        auto& value = tensor == 0 ? node.input : node.output;
        change(value);
        if (mutation == 11) value.buffer_id = nullptr;
        if (mutation >= 12) value.buffer_id = "";
      } else {
        auto& value = node.operands[tensor - 2];
        change(value);
        if (mutation == 11) value.view_id = "";
        if (mutation == 12) ++value.offset;
        if (mutation == 13) value.offset = std::numeric_limits<std::size_t>::max() - value.bytes + 1;
      }
      rejected(node);
    }
  }
  for (int left = 0; left < 4; ++left) {
    for (int right = left + 1; right < 4; ++right) {
      Node node;
      node.operands[right].offset = node.operands[left].offset + node.operands[left].bytes - 16;
      rejected(node);
    }
  }
}

void activation_failures_release_only_proven_resources() {
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  const auto& plugin = dense_ffn_plugin();
  auto owner = std::make_shared<int>(7);
  DenseFfnActivationInput activation{address(0xc000), owner};
  for (int fail = 1; fail <= 20; ++fail) {
    for (bool leave_handle : {false, true}) {
      driver = {};
      driver.fail_preparation = fail;
      driver.failed_load_leaves_handle = leave_handle;
      const char* reason = nullptr;
      require(plugin.create(&activation, nodes, 1, &reason) == nullptr && reason != nullptr,
              "every preparation failure must fail activation closed");
      int expected = driver.loads;
      if (!leave_handle && fail >= 7 && fail <= 16 && (fail - 7) % 3 == 0) --expected;
      require(driver.unloads == expected && activation.context_owner.use_count() == 2,
              "failed preparation must unload every returned handle and release its owner copy");
    }
  }
  for (int mutation = 0; mutation < 8; ++mutation) {
    driver = {};
    DenseFfnActivationInput input{driver.context, owner};
    if (mutation == 0) input.expected_context = nullptr;
    if (mutation == 1) input.context_owner.reset();
    if (mutation == 2) input.context_owner = std::shared_ptr<const void>(std::shared_ptr<const void>{}, owner.get());
    if (mutation == 3) driver.context = address(0xd000);
    if (mutation == 4) driver.major = 10;
    if (mutation == 5) driver.minor = 0;
    if (mutation == 6) driver.sms = 47;
    if (mutation == 7) driver.fail_current = true;
    require(plugin.create(&input, nodes, 1, nullptr) == nullptr && driver.loads == 0 && driver.pushes == 0,
            "unowned/wrong context or device must not load or switch native context");
  }
  for (bool module : {false, true}) {
    driver = {};
    driver.null_load = module;
    driver.null_function = !module;
    require(plugin.create(&activation, nodes, 1, nullptr) == nullptr && driver.unloads == (module ? 0 : 1),
            "a successful Driver status with a null handle is not activation success");
  }
  driver = {};
  const ResidentNodeDescriptorV1* absent[]{nullptr};
  require(plugin.create(nullptr, nodes, 1, nullptr) == nullptr &&
              plugin.create(&activation, nullptr, 1, nullptr) == nullptr &&
              plugin.create(&activation, nodes, 0, nullptr) == nullptr &&
              plugin.create(&activation, absent, 1, nullptr) == nullptr && driver.preparations == 0,
          "missing activation inputs/nodes must fail before CUDA");
}

void all_borrowed_ranges_and_submission_failures() {
  driver = {};
  const auto& plugin = dense_ffn_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  DenseFfnActivationInput activation{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&activation, nodes, 1, nullptr);
  require(instance != nullptr, "range fixture activation failed");
  constexpr std::size_t bytes[]{12288, 12288, 150994944, 1179648, 75497472, 589824, 92928};
  auto set = [](Request& r, int index, void* value) {
    if (index == 0) r.inputs[0] = value;
    else if (index == 1) r.outputs[0] = value;
    else if (index < 6) r.operands[index - 2] = value;
    else r.request.workspace = value;
  };
  auto get = [](const Request& r, int index) {
    return reinterpret_cast<std::uintptr_t>(index == 0 ? r.inputs[0] : index == 1 ? r.outputs[0] :
        index < 6 ? r.operands[index - 2] : r.request.workspace);
  };
  auto rejected = [&](Request& request) {
    driver.clear_launch();
    const int before = driver.preparations;
    require(plugin.launch(instance, &request.request) == 1 && driver.preparations == before &&
                driver.map_count == 0 && driver.kernel_count == 0,
            "invalid borrowed ranges/streams/tokens must be rejected before any CUDA call");
  };
  for (int left = 0; left < 7; ++left) {
    for (int mutation = 0; mutation < 3; ++mutation) {
      Request request(node);
      set(request, left, mutation == 0 ? nullptr : address(mutation == 1 ? get(request, left) + 1 :
          std::numeric_limits<std::uintptr_t>::max() - bytes[left] + 1));
      rejected(request);
    }
    for (int right = left + 1; right < 7; ++right) {
      for (bool partial : {false, true}) {
        Request request(node);
        set(request, right, address(get(request, left) + (partial ? bytes[left] - (right == 6 ? 256 : 16) : 0)));
        rejected(request);
      }
    }
  }
  Request tail(node);
  tail.outputs[0] = address(0x50000000 + 92800);
  rejected(tail);
  for (int mutation = 0; mutation < 9; ++mutation) {
    Request request(node);
    if (mutation < 3) request.request.stream = address(mutation);
    if (mutation == 3) request.request.tokens = 0;
    if (mutation == 4) request.request.tokens = 2;
    if (mutation == 5) request.request.inputs = nullptr;
    if (mutation == 6) request.request.outputs = nullptr;
    if (mutation == 7) request.request.resident_operands = nullptr;
    if (mutation == 8) request.request.descriptor = nullptr;
    rejected(request);
  }
  Request request(node);
  require(plugin.launch(nullptr, &request.request) == 1 && plugin.launch(instance, nullptr) == 1,
          "missing launch instance/request is invalid");
  node.descriptor.kernel_id = "unknown";
  require(plugin.launch(instance, &request.request) == 2, "unknown launch kernel must be incompatible");
  node.descriptor.kernel_id = "glm_moe_dsa.fp8_dense_swiglu.v1";
  for (int fail = 1; fail <= 10; ++fail) {
    driver.clear_launch();
    driver.fail_map = fail;
    require(plugin.launch(instance, &request.request) == 3 && driver.map_count == fail && driver.kernel_count == 0,
            "either GEMM's TMA failure must submit no kernels");
  }
  for (int fail = 1; fail <= 5; ++fail) {
    driver.clear_launch();
    driver.fail_kernel = fail;
    require(plugin.launch(instance, &request.request) == 3 && driver.kernel_count == fail && driver.unloads == 0,
            "a failed submission must stop the remaining chain without prematurely freeing resources");
  }
  driver.clear_launch();
  driver.context = address(0xd000);
  require(plugin.launch(instance, &request.request) == 3 && driver.map_count == 0 && driver.pushes == 0,
          "launch cannot switch a wrong current context");
  driver.context = activation.expected_context;
  driver.fail_current = true;
  require(plugin.launch(instance, &request.request) == 3 && driver.map_count == 0,
          "an unproven current context cannot submit");
  driver.fail_current = false;
  driver.clear_launch();
  std::uintptr_t cursor = 0x100000;
  for (int index = 0; index < 7; ++index) {
    set(request, index, address(cursor));
    cursor += bytes[index];
  }
  request.request.position = std::numeric_limits<std::uint64_t>::max();
  require(plugin.launch(instance, &request.request) == 0,
          "touching half-open ranges and nonzero positions are valid; CD extents are not buffer capacities");
  plugin.destroy(instance);
}

void instances_sessions_and_no_hot_path_allocation() {
  driver = {};
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  const auto& plugin = dense_ffn_plugin();
  auto owner = std::make_shared<int>(7);
  std::weak_ptr<int> weak = owner;
  DenseFfnActivationInput activation{driver.context, owner};
  forbid_dense_heap = true;
  auto* failed = plugin.create(&activation, nodes, 1, nullptr);
  forbid_dense_heap = false;
  require(failed == nullptr && driver.loads == 0, "activation allocation failure must be caught before native loading");
  driver = {};
  auto* first = plugin.create(&activation, nodes, 1, nullptr);
  auto* second = plugin.create(&activation, nodes, 1, nullptr);
  require(first != nullptr && second != nullptr && first != second && driver.loads == 8 &&
              driver.preloads == 8 && driver.attributes == 4, "instances must own independent native handles");
  Request a(node), b(node);
  b.inputs[0] = address(0x1100000);
  b.outputs[0] = address(0x1200000);
  b.request.workspace = address(0x51000000);
  b.request.stream = address(0x61000000);
  b.request.session_id = 999;
  b.request.position = std::numeric_limits<std::uint64_t>::max();
  for (int iteration = 0; iteration < 12; ++iteration) {
    auto& request = iteration % 2 == 0 ? a : b;
    auto* instance = iteration % 3 == 0 ? first : second;
    const auto workspace = reinterpret_cast<std::uintptr_t>(request.request.workspace);
    driver.clear_launch();
    forbid_dense_heap = true;
    const auto status = plugin.launch(instance, &request.request);
    forbid_dense_heap = false;
    require(status == 0 && driver.kernels[0].pointers[0] == reinterpret_cast<std::uintptr_t>(request.inputs[0]) &&
                driver.kernels[2].pointers[1] == workspace + 55552 &&
                driver.kernels[3].pointers[1] == workspace + 80128 &&
                driver.kernels[4].pointers[0] == reinterpret_cast<std::uintptr_t>(request.outputs[0]) &&
                driver.kernels[4].function == address(instance == first ? 0x102 : 0x106) &&
                driver.kernels[4].stream == request.request.stream && driver.loads == 8 && driver.preloads == 8 &&
                driver.attributes == 4 && driver.pushes == 0 && driver.pops == 0,
            "interleaved instances/sessions must remain heap-free and retain no borrowed launch state");
  }
  activation.context_owner.reset();
  owner.reset();
  plugin.destroy(first);
  require(!weak.expired() && driver.unloads == 4, "one retired instance must not release another's context owner");
  driver.clear_launch();
  require(plugin.launch(second, &b.request) == 0, "surviving instance must remain launchable");
  driver.context = address(0xd000);
  driver.fail_current = true;
  plugin.destroy(second);
  require(weak.expired() && driver.unloads == 8 && driver.pushes == 1 && driver.pops == 1 &&
              driver.context == address(0xd000), "cleanup must recover an unproven context and restore the caller");
}

void uncertain_cleanup_terminates_before_returning_ownership() {
  for (int failure = 0; failure < 7; ++failure) {
    const auto child = ::fork();
    require(child >= 0, "host cleanup death-test fork failed");
    if (child == 0) {
      std::set_terminate([] { ::_exit(77); });
      driver = {};
      Node node;
      const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
      DenseFfnActivationInput activation{driver.context, std::make_shared<int>(7)};
      const auto& plugin = dense_ffn_plugin();
      auto* instance = plugin.create(&activation, nodes, 1, nullptr);
      if (instance == nullptr) ::_exit(3);
      driver.context = address(0xd000);
      if (failure == 0) driver.fail_push = true;
      if (failure >= 1 && failure <= 4) driver.fail_unload = failure;
      if (failure == 5) driver.fail_pop = true;
      if (failure == 6) driver.wrong_popped = true;
      plugin.destroy(instance);
      ::_exit(4);
    }
    int status{};
    require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 77,
            "uncertain cleanup must not return to release the context capability");
  }
}
}  // namespace

extern "C" CUresult cuInit(unsigned int flags) {
  require(flags == 0, "cuInit flags");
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
  require(device == 0, "current device attributes");
  if (attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR) *value = driver.major;
  else if (attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR) *value = driver.minor;
  else if (attribute == CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT) *value = driver.sms;
  else require(false, "unknown device attribute");
  return driver.prepare();
}
extern "C" CUresult cuModuleLoadData(CUmodule* module, const void* image) {
  const int role = *static_cast<const unsigned char*>(image);
  require(role >= 1 && role <= 4, "only four embedded native images may load");
  const auto status = driver.prepare();
  const int index = ++driver.loads;
  driver.roles[index] = role;
  if (!driver.null_load && (status == CUDA_SUCCESS || driver.failed_load_leaves_handle))
    *module = address(0x100 + index);
  return status;
}
extern "C" CUresult cuModuleGetFunction(CUfunction* function, CUmodule module, const char* name) {
  const char* symbols[]{
      "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj1ELj6144ELj128ELj128ELj1ELj128ELj16ELj64ELj64ELj64ELj0ELj10ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj128ELj1EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_",
      "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj1ELj12288ELj128ELj128ELj1ELj128ELj16ELj64ELj64ELj64ELj0ELj10ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj128ELj1EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_",
      "mirage_glm_shared_quantize_hidden_m1", "mirage_glm_dense_silu_mul_m1"};
  require(name != nullptr && std::strcmp(name, symbols[driver.roles[module_index(module)] - 1]) == 0,
          "each lookup must match its exact measured GEMM or private glue entry");
  ++driver.lookups;
  if (!driver.null_function) *function = module;
  return driver.prepare();
}
extern "C" CUresult cuFuncLoad(CUfunction function) {
  module_index(function);
  ++driver.preloads;
  return driver.prepare();
}
extern "C" CUresult cuFuncSetAttribute(CUfunction function, CUfunction_attribute attribute, int value) {
  require(driver.roles[module_index(function)] <= 2 &&
              attribute == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES && value == 98816,
          "only actual GEMM shared-memory limits may be set");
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
              reinterpret_cast<std::uintptr_t>(map) % 128 == 0 && driver.map_count < 10,
          "maps require source-defined policies, rank and aligned by-value storage");
  const int index = driver.map_count++;
  driver.maps[index] = {dtype, base, {shape[0], shape[1]}, strides[0], {box[0], box[1]}, swizzle};
  map->opaque[0] = static_cast<std::uint64_t>(index + 1);
  return driver.map_count == driver.fail_map ? 1 : CUDA_SUCCESS;
}
extern "C" CUresult cuLaunchKernel(CUfunction function, unsigned gx, unsigned gy, unsigned gz,
                                    unsigned bx, unsigned by, unsigned bz, unsigned smem,
                                    CUstream stream, void** arguments, void** extra) {
  require(gy == 1 && gz == 1 && by == 1 && bz == 1 && extra == nullptr && arguments != nullptr &&
              driver.kernel_count < 5, "normal parameter-array launch geometry");
  auto& call = driver.kernels[driver.kernel_count++];
  call.function = function;
  call.grid = gx;
  call.block = bx;
  call.smem = smem;
  call.stream = stream;
  const auto role = driver.roles[module_index(function)];
  const bool gemm = role <= 2;
  const unsigned pointers = gemm ? 7U : role == 3 ? 3U : 2U;
  for (std::size_t index = 0; index < pointers; ++index)
    std::memcpy(&call.pointers[index], arguments[index], sizeof(CUdeviceptr));
  if (gemm) {
    for (std::size_t index = 0; index < 6; ++index)
      std::memcpy(&call.integers[index], arguments[7 + index], sizeof(std::uint32_t));
    for (std::size_t index = 0; index < 5; ++index) {
      require(reinterpret_cast<std::uintptr_t>(arguments[13 + index]) % 128 == 0,
              "maps must be values, not pointers to map pointers");
      std::memcpy(&call.maps[index], arguments[13 + index], sizeof(std::uint64_t));
    }
  }
  return driver.kernel_count == driver.fail_kernel ? 1 : CUDA_SUCCESS;
}

int main() {
  exact_descriptor_admission();
  owned_activation();
  five_launch_contract();
  descriptors_fail_before_cuda();
  activation_failures_release_only_proven_resources();
  all_borrowed_ranges_and_submission_failures();
  instances_sessions_and_no_hot_path_allocation();
  uncertain_cleanup_terminates_before_returning_ownership();
  std::cout << "dense FFN host contracts passed\n";
}
