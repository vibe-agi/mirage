#include "mirage/backends/glm_moe_dsa_resident/qkv_a_plugin.hpp"

#include <cuda.h>

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <limits>
#include <new>
#include <thread>

#include <sys/wait.h>
#include <unistd.h>

std::atomic_bool forbid_qkv_heap{false};

void* operator new(std::size_t bytes) {
  if (forbid_qkv_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  if (void* value = std::malloc(bytes == 0 ? 1 : bytes)) return value;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_qkv_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  void* value = nullptr;
  if (::posix_memalign(&value, static_cast<std::size_t>(alignment), bytes == 0 ? 1 : bytes) == 0)
    return value;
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
using mirage::backends::glm_moe_dsa_resident::QkvAActivationInput;
using mirage::backends::glm_moe_dsa_resident::qkv_a_plugin;

void require(bool condition, const char* message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }

// Only the external Driver boundary is replaced; all Plugin callbacks are real.
struct Driver final {
  struct Map {
    CUtensorMapDataType dtype{};
    void* base{};
    std::array<cuuint64_t, 2> shape{};
    cuuint64_t stride{};
    std::array<cuuint32_t, 2> box{};
    CUtensorMapSwizzle swizzle{};
  };
  struct Kernel {
    CUfunction function{};
    unsigned grid_x{}, grid_y{}, block{}, smem{};
    CUstream stream{};
    std::array<CUdeviceptr, 7> pointers{};
    std::array<std::uint32_t, 6> integers{};
    std::array<std::uint64_t, 5> maps{};
  };
  struct Copy {
    CUdeviceptr destination{}, source{};
    std::size_t source_pitch{}, destination_pitch{}, width{}, height{};
    CUstream stream{};
    bool two_dimensional{};
  };
  CUcontext context{address(0xc000)};
  CUcontext previous{};
  int major{12}, minor{1}, sms{48};
  int preparation_calls{}, fail_preparation{};
  int loads{}, functions{}, preloads{}, attributes{}, unloads{}, pushes{}, pops{};
  std::array<CUmodule, 10> loaded{}, unloaded{};
  bool fail_push{}, fail_pop{}, wrong_popped{};
  int fail_unload{};
  int map_calls{}, fail_map{}, kernel_calls{}, copy_calls{}, copy_1d_calls{},
      copy_2d_calls{}, submission_calls{}, fail_submission{};
  std::array<Map, 5> maps{};
  std::array<Kernel, 3> kernels{};
  std::array<Copy, 3> copies{};

  void clear_launch() {
    map_calls = kernel_calls = copy_calls = copy_1d_calls = copy_2d_calls =
        submission_calls = 0;
    fail_map = fail_submission = 0;
    maps = {}; kernels = {}; copies = {};
  }

  CUresult prepare() {
    ++preparation_calls;
    return preparation_calls == fail_preparation ? 1 : CUDA_SUCCESS;
  }
};
thread_local Driver driver;

struct Node final {
  RuntimeTensorDescriptorV1 input{
      "normalized", 12288, ScalarType::bf16, 2, {1, 6144}, {6144, 1}};
  RuntimeTensorDescriptorV1 outputs[3]{
      {"q", 4096, ScalarType::bf16, 2, {1, 2048}, {2048, 1}},
      {"kv", 1024, ScalarType::bf16, 2, {1, 512}, {512, 1}},
      {"kpe", 128, ScalarType::bf16, 2, {1, 64}, {64, 1}}};
  ResidentOperandDescriptorV1 operands[2]{
      {"weight", 0, 16121856, ScalarType::fp8_e4m3, 2,
       {2624, 6144}, {6144, 1}},
      {"scales", 16121856, 125952, ScalarType::int32, 2,
       {2624, 12}, {1, 2624}}};
  ResidentNodeDescriptorV1 descriptor{
      "opaque_operation", "glm_moe_dsa.fp8_qkv_a.v1", "sm_121", 32768, 256,
      &input, 1, outputs, 3, nullptr, 0, operands, 2};
};

void set_capacity(Node& node, std::int64_t tokens) {
  const std::int64_t widths[]{6144, 2048, 512, 64};
  RuntimeTensorDescriptorV1* tensors[]{&node.input, &node.outputs[0],
                                       &node.outputs[1], &node.outputs[2]};
  for (std::size_t index = 0; index < 4; ++index) {
    tensors[index]->bytes = static_cast<std::size_t>(tokens * widths[index] * 2);
    tensors[index]->shape[0] = tokens;
  }
  node.descriptor.workspace_bytes = tokens == 1 ? 32768 : 65024;
}

struct Request final {
  const void* input[1]{address(0x100000)};
  void* outputs[3]{address(0x200000), address(0x300000), address(0x400000)};
  const void* operands[2]{address(0x10000000), address(0x20000000)};
  ResidentLaunchV1 request;
  explicit Request(const Node& node, std::uint32_t tokens = 1)
      : request{&node.descriptor, input, outputs, nullptr, operands,
                address(0x30000000), tokens, 7, 42, address(0x50000000)} {}
};

void descriptor_admission() {
  const auto& plugin = qkv_a_plugin();
  require(plugin.abi_version == kernel_plugin_abi_v1 && plugin.kernel_count == 1 &&
              std::strcmp(plugin.kernel_ids[0], "glm_moe_dsa.fp8_qkv_a.v1") == 0,
          "QKV must expose the frozen v1 kernel");
  Node node;
  const char* reason = "not cleared";
  require(plugin.validate(&node.descriptor, &reason) && reason == nullptr,
          "the exact published QKV physical descriptor must be admitted");
  node.descriptor.workspace_bytes = 0;
  require(!plugin.validate(&node.descriptor, &reason) && reason != nullptr,
          "QKV must reject missing combined output and split-K workspace");
  set_capacity(node, 2);
  require(plugin.validate(&node.descriptor, &reason) && reason == nullptr,
          "the measured C=2 QKV descriptor and 65024-byte workspace must be admitted");
  node.descriptor.workspace_bytes = 32768;
  require(!plugin.validate(&node.descriptor, &reason) && reason != nullptr,
          "C=2 must not reuse the smaller C=1 workspace contract");
}

void owned_preloaded_activation() {
  driver = {};
  const auto& plugin = qkv_a_plugin();
  require(plugin.create != nullptr && plugin.destroy != nullptr && plugin.launch != nullptr,
          "QKV v1 activation callbacks must be implemented");
  Node node, node_m2;
  set_capacity(node_m2, 2);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor, &node_m2.descriptor};
  auto owner = std::make_shared<int>(7);
  std::weak_ptr<int> weak = owner;
  QkvAActivationInput input{driver.context, owner};
  const char* reason = "not cleared";
  auto* instance = plugin.create(&input, nodes, 2, &reason);
  require(instance != nullptr && reason == nullptr, "valid owned activation must succeed");
  require(driver.loads == 5 && driver.functions == 5 && driver.preloads == 5 &&
              driver.attributes == 2 &&
              driver.loaded == std::array<CUmodule, 10>{address(1), address(2), address(3),
                                                        address(4), address(5)},
          "activation must preload the five ordered M1/M2 functions once per activation");
  input.context_owner.reset();
  owner.reset();
  require(!weak.expired(), "activation must retain the actual context owner");
  driver.context = address(0xd000);
  plugin.destroy(instance);
  require(driver.unloads == 5 && driver.pushes == 1 && driver.pops == 1 &&
              driver.context == address(0xd000) && weak.expired(),
          "destroy must unload in the owned context, restore current, then release owner");
  require(driver.unloaded[0] == address(5) && driver.unloaded[1] == address(4) &&
              driver.unloaded[2] == address(3) && driver.unloaded[3] == address(2) &&
              driver.unloaded[4] == address(1), "modules must unwind in reverse load order");
}

void measured_driver_call_chain() {
  driver = {};
  const auto& plugin = qkv_a_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  QkvAActivationInput input{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&input, nodes, 1, nullptr);
  require(instance != nullptr, "call-chain test activation failed");
  Request fixture(node);
  require(plugin.launch(instance, &fixture.request) == 0, "the measured launch must succeed");
  require(driver.map_calls == 5 && driver.kernel_calls == 3 && driver.copy_calls == 3 &&
              driver.copy_1d_calls == 3 && driver.copy_2d_calls == 0 &&
              driver.submission_calls == 6,
          "M1 QKV must preserve its five TMA, three kernels, and three contiguous copies");
  const Driver::Map expected_maps[]{
      {CU_TENSOR_MAP_DATA_TYPE_UINT8, address(0x10000000), {6144, 2624}, 6144,
       {128, 128}, CU_TENSOR_MAP_SWIZZLE_128B},
      {CU_TENSOR_MAP_DATA_TYPE_UINT8, address(0x30000000), {6144, 1}, 6144,
       {128, 16}, CU_TENSOR_MAP_SWIZZLE_128B},
      {CU_TENSOR_MAP_DATA_TYPE_INT32, address(0x20000000), {2624, 12}, 10496,
       {128, 1}, CU_TENSOR_MAP_SWIZZLE_NONE},
      {CU_TENSOR_MAP_DATA_TYPE_INT32, address(0x30001800), {4, 12}, 16,
       {16, 1}, CU_TENSOR_MAP_SWIZZLE_NONE},
      // This descriptor is prefetched, not used for a CD TMA payload access.
      // Its declared extent is deliberately larger than the 5248-byte output.
      {CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, address(0x30001900), {2624, 2624}, 5248,
       {16, 128}, CU_TENSOR_MAP_SWIZZLE_NONE}};
  for (std::size_t index = 0; index < 5; ++index) {
    const auto& actual = driver.maps[index];
    const auto& expected = expected_maps[index];
    require(actual.dtype == expected.dtype && actual.base == expected.base &&
                actual.shape == expected.shape && actual.stride == expected.stride &&
                actual.box == expected.box && actual.swizzle == expected.swizzle,
            "TMA recipe must match actual QKV measurement, including full 192-byte SFB");
  }
  const auto& quant = driver.kernels[0];
  require(quant.function == address(3) && quant.grid_x == 3 && quant.grid_y == 1 &&
              quant.block == 256 &&
              quant.smem == 0 && quant.pointers[0] == 0x100000 &&
              quant.pointers[1] == 0x30000000 && quant.pointers[2] == 0x30001800,
          "quantization must use the existing hidden-M1 kernel and exact workspace offsets");
  const auto& gemm = driver.kernels[1];
  require(gemm.function == address(1) && gemm.grid_x == 48 && gemm.grid_y == 1 &&
              gemm.block == 384 &&
              gemm.smem == 95616 && gemm.pointers[0] == 0x30001900 &&
              gemm.pointers[6] == 0x30002e00 &&
              gemm.integers == std::array<std::uint32_t, 6>{2624, 1, 6144, 1, 2624, 0} &&
              gemm.maps == std::array<std::uint64_t, 5>{1, 2, 3, 4, 5},
          "GEMM must preserve all eighteen measured arguments and nonzero stride_cd_n");
  for (std::size_t index = 1; index <= 5; ++index) {
    require(gemm.pointers[index] == 0, "unused GEMM pointer parameters must be null");
  }
  const auto& reduce = driver.kernels[2];
  require(reduce.function == address(2) && reduce.grid_x == 11 && reduce.grid_y == 1 &&
              reduce.block == 256 &&
              reduce.smem == 0 && reduce.pointers[0] == 0x30001900 &&
              reduce.pointers[1] == 0x30002e00 &&
              reduce.integers == std::array<std::uint32_t, 6>{2624, 1, 1, 2624, 0, 0},
          "F=2 reduction must use the same combined output and full 20992-byte scratch");
  const CUdeviceptr sources[]{0x30001900, 0x30002900, 0x30002d00};
  const std::size_t sizes[]{4096, 1024, 128};
  for (std::size_t index = 0; index < 3; ++index) {
    require(driver.kernels[index].stream == fixture.request.stream &&
                driver.copies[index].stream == fixture.request.stream &&
                driver.copies[index].destination ==
                    reinterpret_cast<std::uintptr_t>(fixture.outputs[index]) &&
                driver.copies[index].source == sources[index] &&
                driver.copies[index].width == sizes[index] &&
                driver.copies[index].height == 1 &&
                !driver.copies[index].two_dimensional,
            "independent outputs must be split by ordered DtoD copies on the caller stream");
  }
  plugin.destroy(instance);
}

void measured_m2_driver_call_chain() {
  driver = {};
  const auto& plugin = qkv_a_plugin();
  Node node;
  set_capacity(node, 2);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  QkvAActivationInput input{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&input, nodes, 1, nullptr);
  require(instance != nullptr, "M2 call-chain activation failed");

  Request fixture(node, 2);
  require(plugin.launch(instance, &fixture.request) == 0, "the measured M2 launch must succeed");
  require(driver.map_calls == 5 && driver.kernel_calls == 3 && driver.copy_calls == 3 &&
              driver.copy_1d_calls == 0 && driver.copy_2d_calls == 3 &&
              driver.submission_calls == 6,
          "M2 QKV must enqueue three kernels and exactly three pitched copies");
  const Driver::Map expected_maps[]{
      {CU_TENSOR_MAP_DATA_TYPE_UINT8, address(0x10000000), {6144, 2624}, 6144,
       {128, 128}, CU_TENSOR_MAP_SWIZZLE_128B},
      {CU_TENSOR_MAP_DATA_TYPE_UINT8, address(0x30000000), {6144, 2}, 6144,
       {128, 16}, CU_TENSOR_MAP_SWIZZLE_128B},
      {CU_TENSOR_MAP_DATA_TYPE_INT32, address(0x20000000), {2624, 12}, 10496,
       {128, 1}, CU_TENSOR_MAP_SWIZZLE_NONE},
      {CU_TENSOR_MAP_DATA_TYPE_INT32, address(0x30003000), {4, 12}, 16,
       {16, 1}, CU_TENSOR_MAP_SWIZZLE_NONE},
      {CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, address(0x30003100), {2624, 2624}, 5248,
       {16, 128}, CU_TENSOR_MAP_SWIZZLE_NONE}};
  for (std::size_t index = 0; index < 5; ++index) {
    const auto& actual = driver.maps[index];
    const auto& expected = expected_maps[index];
    require(actual.dtype == expected.dtype && actual.base == expected.base &&
                actual.shape == expected.shape && actual.stride == expected.stride &&
                actual.box == expected.box && actual.swizzle == expected.swizzle,
            "M2 TMA recipe must preserve the measured two-token physical layout");
  }
  const auto& quant = driver.kernels[0];
  require(quant.function == address(5) && quant.grid_x == 3 && quant.grid_y == 4 &&
              quant.block == 256 && quant.smem == 0 && quant.pointers[0] == 0x100000 &&
              quant.pointers[1] == 0x30000000 && quant.pointers[2] == 0x30003000,
          "M2 quantization must fill two rows and both physical scale-padding rows");
  const auto& gemm = driver.kernels[1];
  require(gemm.function == address(4) && gemm.grid_x == 48 && gemm.grid_y == 1 &&
              gemm.block == 384 && gemm.smem == 95616 &&
              gemm.pointers[0] == 0x30003100 && gemm.pointers[6] == 0x30005a00 &&
              gemm.integers == std::array<std::uint32_t, 6>{2624, 2, 6144, 1, 2624, 0} &&
              gemm.maps == std::array<std::uint64_t, 5>{1, 2, 3, 4, 5},
          "M2 GEMM must use the measured N=2 specialization and 41984-byte scratch");
  for (std::size_t index = 1; index <= 5; ++index) {
    require(gemm.pointers[index] == 0, "unused M2 GEMM pointer parameters must be null");
  }
  const auto& reduce = driver.kernels[2];
  require(reduce.function == address(2) && reduce.grid_x == 21 && reduce.grid_y == 1 &&
              reduce.block == 256 && reduce.smem == 0 &&
              reduce.pointers[0] == 0x30003100 && reduce.pointers[1] == 0x30005a00 &&
              reduce.integers == std::array<std::uint32_t, 6>{2624, 2, 1, 2624, 0, 0},
          "M2 must reuse the F=2 reduction with the measured 21-block grid");
  const CUdeviceptr sources[]{0x30003100, 0x30004100, 0x30004500};
  const std::size_t pitches[]{4096, 1024, 128};
  for (std::size_t index = 0; index < 3; ++index) {
    const auto& copy = driver.copies[index];
    require(copy.stream == fixture.request.stream && copy.destination ==
                reinterpret_cast<std::uintptr_t>(fixture.outputs[index]) &&
                copy.source == sources[index] && copy.source_pitch == 5248 &&
                copy.destination_pitch == pitches[index] && copy.width == pitches[index] &&
                copy.height == 2 && copy.two_dimensional,
            "M2 outputs must use three measured 5248-byte-pitch Driver copies");
  }

  driver.clear_launch();
  fixture.request.tokens = 1;
  require(plugin.launch(instance, &fixture.request) == 0 &&
              driver.kernels[0].function == address(3) &&
              driver.kernels[1].function == address(1) &&
              driver.kernels[2].function == address(2) &&
              driver.kernels[0].pointers[2] == 0x30001800 &&
              driver.kernels[1].pointers[0] == 0x30001900 &&
              driver.kernels[1].pointers[6] == 0x30002e00 &&
              driver.copy_1d_calls == 3 && driver.copy_2d_calls == 0,
          "a C=2 descriptor must retain the exact M1 launch path for actual T=1");

  fixture.request.tokens = 2;
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  for (int fault = 4; fault <= 6; ++fault) {
    driver.clear_launch();
    driver.fail_submission = fault;
    require(plugin.launch(instance, &fixture.request) == failure &&
                driver.submission_calls == fault && driver.copy_1d_calls == 0 &&
                driver.copy_2d_calls == fault - 3,
            "M2 pitched-copy failure must stop the remaining submissions");
  }
  plugin.destroy(instance);
}

void descriptor_rejections() {
  const auto& plugin = qkv_a_plugin();
  QkvAActivationInput activation{address(0xc000), std::make_shared<int>(7)};
  const auto rejects = [&](Node& node) {
    driver = {};
    const char* reason = nullptr;
    require(!plugin.validate(&node.descriptor, &reason) && reason != nullptr,
            "invalid descriptor must be rejected with a stable reason");
    const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
    require(plugin.create(&activation, nodes, 1, &reason) == nullptr && reason != nullptr &&
                driver.preparation_calls == 0,
            "invalid descriptor must fail before native preparation");
  };
  using Mutation = void (*)(Node&);
  const Mutation mutations[]{
      [](Node& n) { n.descriptor.operation_id = nullptr; },
      [](Node& n) { n.descriptor.operation_id = ""; },
      [](Node& n) { n.descriptor.kernel_id = nullptr; },
      [](Node& n) { n.descriptor.kernel_id = "glm_moe_dsa.fp8_qkv_a.v2"; },
      [](Node& n) { n.descriptor.target_sm = "sm_120"; },
      [](Node& n) { n.descriptor.workspace_bytes = 32767; },
      [](Node& n) { n.descriptor.workspace_bytes = 32769; },
      [](Node& n) { n.descriptor.workspace_alignment = 128; },
      [](Node& n) { n.descriptor.workspace_alignment = 512; },
      [](Node& n) { n.descriptor.input_count = 0; },
      [](Node& n) { n.descriptor.input_count = 2; },
      [](Node& n) { n.descriptor.inputs = nullptr; },
      [](Node& n) { n.descriptor.output_count = 2; },
      [](Node& n) { n.descriptor.output_count = 4; },
      [](Node& n) { n.descriptor.outputs = nullptr; },
      [](Node& n) { n.descriptor.mutable_state_count = 1; },
      [](Node& n) { n.descriptor.resident_operand_count = 1; },
      [](Node& n) { n.descriptor.resident_operand_count = 3; },
      [](Node& n) { n.descriptor.resident_operands = nullptr; },
      [](Node& n) { n.input.buffer_id = ""; },
      [](Node& n) { n.input.bytes -= 2; },
      [](Node& n) { n.input.dtype = ScalarType::fp16; },
      [](Node& n) { n.input.rank = 3; },
      [](Node& n) { n.input.shape[0] = 2; },
      [](Node& n) { n.input.shape[1] = -6144; },
      [](Node& n) { n.input.shape[2] = 1; },
      [](Node& n) { n.input.element_strides[0] = 1; },
      [](Node& n) { n.input.element_strides[1] = 2; },
      [](Node& n) { n.input.element_strides[3] = 1; },
      [](Node& n) { n.outputs[0].dtype = ScalarType::fp32; },
      [](Node& n) { n.outputs[1].shape[1] = 64; },
      [](Node& n) { n.outputs[2].bytes = 256; },
      [](Node& n) { n.operands[0].view_id = nullptr; },
      [](Node& n) { n.operands[0].dtype = ScalarType::fp8_e5m2; },
      [](Node& n) { n.operands[0].bytes += 16; },
      [](Node& n) { n.operands[0].rank = 3; },
      [](Node& n) { n.operands[0].shape[1] = 2624; },
      [](Node& n) { n.operands[0].shape[3] = 1; },
      [](Node& n) { n.operands[0].element_strides[0] = 1; },
      [](Node& n) { n.operands[0].element_strides[2] = 1; },
      [](Node& n) { n.operands[0].offset = 1; },
      [](Node& n) { n.operands[0].offset = std::numeric_limits<std::size_t>::max() - 15; },
      [](Node& n) { n.operands[1].dtype = ScalarType::uint8; },
      [](Node& n) { n.operands[1].shape[1] = 48; },
      [](Node& n) { n.operands[1].element_strides[0] = 12; },
      [](Node& n) { n.operands[1].element_strides[1] = 1; },
      [](Node& n) { n.operands[1].offset -= 16; },
      [](Node& n) { n.operands[1].offset = std::numeric_limits<std::size_t>::max() - 15; },
  };
  for (auto mutation : mutations) { Node node; mutation(node); rejects(node); }
  Node mismatched_capacity;
  set_capacity(mismatched_capacity, 2);
  mismatched_capacity.outputs[2].shape[0] = 1;
  rejects(mismatched_capacity);
  Node unsupported_capacity;
  set_capacity(unsupported_capacity, 3);
  rejects(unsupported_capacity);
  require(!plugin.validate(nullptr, nullptr), "null descriptor must fail closed");
  // IDs and finalized placement are not model-layer selectors. Separated ranges
  // with arbitrary opaque names and a nonzero base offset remain valid.
  Node relocated;
  relocated.input.buffer_id = "opaque.external";
  relocated.operands[0].offset += 256;
  relocated.operands[1].offset += 512;
  require(plugin.validate(&relocated.descriptor, nullptr), "valid finalized relocation must be admitted");
}

void activation_rejections_and_cleanup() {
  const auto& plugin = qkv_a_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  auto owner = std::make_shared<int>(7);
  QkvAActivationInput input{address(0xc000), owner};
  const auto reject_input = [&](const QkvAActivationInput* value,
                                const ResidentNodeDescriptorV1* const* selected,
                                std::size_t count) {
    driver = {};
    const char* reason = nullptr;
    require(plugin.create(value, selected, count, &reason) == nullptr && reason != nullptr &&
                driver.loads == 0, "invalid activation input must not load native modules");
  };
  reject_input(nullptr, nodes, 1);
  reject_input(&input, nullptr, 1);
  reject_input(&input, nodes, 0);
  const ResidentNodeDescriptorV1* missing_node[]{nullptr};
  reject_input(&input, missing_node, 1);
  Node invalid_node;
  invalid_node.descriptor.workspace_bytes = 0;
  const ResidentNodeDescriptorV1* mixed_nodes[]{&node.descriptor, &invalid_node.descriptor};
  reject_input(&input, mixed_nodes, 2);
  input.expected_context = nullptr;
  reject_input(&input, nodes, 1);
  input.expected_context = address(0xc000);
  input.context_owner.reset();
  reject_input(&input, nodes, 1);
  std::shared_ptr<const void> empty;
  input.context_owner = std::shared_ptr<const void>(empty, address(0xc000));
  reject_input(&input, nodes, 1);
  input.context_owner = owner;
  driver = {};
  driver.context = address(0xd000);
  require(plugin.create(&input, nodes, 1, nullptr) == nullptr && driver.loads == 0,
          "create must reject a different current context");
  for (int field = 0; field < 3; ++field) {
    driver = {};
    if (field == 0) driver.major = 11;
    if (field == 1) driver.minor = 0;
    if (field == 2) driver.sms = 49;
    require(plugin.create(&input, nodes, 1, nullptr) == nullptr && driver.loads == 0,
            "only the measured SM121/48-SM device is supported");
  }
  driver = {};
  forbid_qkv_heap = true;
  const char* reason = nullptr;
  auto* failed = plugin.create(&input, nodes, 1, &reason);
  forbid_qkv_heap = false;
  require(failed == nullptr && reason != nullptr && driver.loads == 0,
          "activation allocation failure must not throw or load modules");

  driver = {};
  auto* instance = plugin.create(&input, nodes, 1, nullptr);
  require(instance != nullptr, "baseline activation failed");
  const int preparation_count = driver.preparation_calls;
  plugin.destroy(instance);
  for (int fault = 1; fault <= preparation_count; ++fault) {
    driver = {};
    driver.fail_preparation = fault;
    reason = nullptr;
    require(plugin.create(&input, nodes, 1, &reason) == nullptr && reason != nullptr &&
                driver.loads == driver.unloads && owner.use_count() == 2,
            "every failed Driver preparation step must unwind loaded modules and copied owner");
  }
  // An owning alias may store nullptr: context ownership needs a control block,
  // unlike an observer's nonnull callback state pointer.
  for (const void* alias : {static_cast<const void*>(nullptr), static_cast<const void*>(owner.get())}) {
    driver = {};
    input.context_owner = std::shared_ptr<const void>(owner, alias);
    instance = plugin.create(&input, nodes, 1, nullptr);
    require(instance != nullptr, "a real owning alias must keep the context alive");
    plugin.destroy(instance);
  }
  driver = {};
  instance = plugin.create(&input, nodes, 1, nullptr);
  require(instance != nullptr, "context-query failure test activation failed");
  driver.fail_preparation = driver.preparation_calls + 1;
  plugin.destroy(instance);
  require(driver.pushes == 1 && driver.unloads == 5 && driver.pops == 1 &&
              driver.context == input.expected_context,
          "failed current-context query must establish the owned context before unloading");
  const char* cleanup_faults[]{"context push", "first module unload", "second module unload",
                               "third module unload", "fourth module unload",
                               "fifth module unload", "context pop", "wrong popped context"};
  int returned_after_failure = 0;
  for (int fault = 0; fault < 8; ++fault) {
    const auto child = ::fork();
    require(child >= 0, "fork failed for QKV cleanup death test");
    if (child == 0) {
      std::set_terminate([] { ::_exit(86); });
      driver = {};
      auto* owned = plugin.create(&input, nodes, 1, nullptr);
      require(owned != nullptr, "cleanup death test activation failed");
      driver.context = address(0xd000);
      driver.fail_push = fault == 0;
      driver.fail_unload = fault >= 1 && fault <= 5 ? fault : 0;
      driver.fail_pop = fault == 6;
      driver.wrong_popped = fault == 7;
      plugin.destroy(owned);
      ::_exit(EXIT_SUCCESS);
    }
    int status = 0;
    require(::waitpid(child, &status, 0) == child, "waitpid failed for QKV cleanup death test");
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 86) {
      std::cerr << "QKV cleanup did not terminate on " << cleanup_faults[fault] << '\n';
      ++returned_after_failure;
    }
  }
  require(returned_after_failure == 0, "unsafe QKV cleanup must never return to its caller");
  plugin.destroy(nullptr);
}

void launch_rejections_and_failures() {
  driver = {};
  const auto& plugin = qkv_a_plugin();
  Node node, node_m2;
  set_capacity(node_m2, 2);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor, &node_m2.descriptor};
  QkvAActivationInput activation{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&activation, nodes, 2, nullptr);
  require(instance != nullptr, "negative launch test activation failed");
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto incompatible = static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  Request fixture(node);
  require(plugin.launch(nullptr, &fixture.request) == invalid &&
              plugin.launch(instance, nullptr) == invalid, "null launch instance/request must reject");
  const auto rejects = [&](Request& value, std::int32_t status =
                              static_cast<std::int32_t>(KernelStatusV1::invalid_launch)) {
    driver.clear_launch();
    require(plugin.launch(instance, &value.request) == status && driver.map_calls == 0 &&
                driver.submission_calls == 0, "invalid launch must reject before TMA or GPU work");
  };
  using Mutation = void (*)(Request&);
  const Mutation mutations[]{
      [](Request& r) { r.request.descriptor = nullptr; },
      [](Request& r) { r.request.tokens = 0; },
      [](Request& r) { r.request.tokens = 2; },
      [](Request& r) { r.request.stream = nullptr; },
      [](Request& r) { r.request.inputs = nullptr; },
      [](Request& r) { r.request.outputs = nullptr; },
      [](Request& r) { r.request.resident_operands = nullptr; },
  };
  for (auto mutation : mutations) { Request request(node); mutation(request); rejects(request); }
  const auto set_pointer = [](Request& value, std::size_t index, void* pointer) {
    if (index == 0) value.input[0] = pointer;
    else if (index < 4) value.outputs[index - 1] = pointer;
    else if (index < 6) value.operands[index - 4] = pointer;
    else value.request.workspace = pointer;
  };
  const std::uintptr_t bases[]{0x100000, 0x200000, 0x300000, 0x400000,
                               0x10000000, 0x20000000, 0x30000000};
  const std::size_t sizes[]{12288, 4096, 1024, 128, 16121856, 125952, 32768};
  for (std::size_t index = 0; index < 7; ++index) {
    for (auto bad : {std::uintptr_t{0}, bases[index] + 1,
                    std::numeric_limits<std::uintptr_t>::max() - (index == 6 ? 255 : 15)}) {
      Request request(node); set_pointer(request, index, address(bad)); rejects(request);
    }
  }
  Request misaligned_workspace(node);
  misaligned_workspace.request.workspace = address(0x30000010);
  rejects(misaligned_workspace);
  for (std::size_t left = 0; left < 7; ++left) {
    for (std::size_t right = left + 1; right < 7; ++right) {
      Request exact(node); set_pointer(exact, left, address(bases[right])); rejects(exact);
      Request partial(node);
      set_pointer(partial, left, address(bases[right] + sizes[right] - (left == 6 ? 256 : 16)));
      rejects(partial);
    }
  }
  Request none(node_m2, 0);
  rejects(none);
  Request too_many(node_m2, 3);
  rejects(too_many);
  Request capacity_alias(node_m2, 1);
  capacity_alias.outputs[0] = address(0x103000);
  rejects(capacity_alias);
  Request capacity_input_overflow(node_m2, 1);
  capacity_input_overflow.input[0] = address(
      std::numeric_limits<std::uintptr_t>::max() - 16383);
  rejects(capacity_input_overflow);
  Request capacity_workspace_overflow(node_m2, 1);
  capacity_workspace_overflow.request.workspace = address(
      std::numeric_limits<std::uintptr_t>::max() - 33023);
  rejects(capacity_workspace_overflow);
  const std::size_t capacity_sizes[]{24576, 8192, 2048, 256, 16121856, 125952, 65024};
  for (std::size_t left = 0; left < 7; ++left) {
    for (std::size_t right = left + 1; right < 7; ++right) {
      Request exact(node_m2, 1);
      set_pointer(exact, left, address(bases[right]));
      rejects(exact);
      Request partial(node_m2, 1);
      set_pointer(partial, left,
                  address(bases[right] + capacity_sizes[right] - (left == 6 ? 256 : 16)));
      rejects(partial);
    }
  }
  node.descriptor.workspace_bytes = 0;
  rejects(fixture, incompatible);
  node.descriptor.workspace_bytes = 32768;
  driver.context = address(0xd000);
  rejects(fixture, failure);
  driver.context = activation.expected_context;
  driver.fail_preparation = driver.preparation_calls + 1;
  rejects(fixture, failure);
  driver.fail_preparation = 0;
  for (int fault = 1; fault <= 5; ++fault) {
    driver.clear_launch(); driver.fail_map = fault;
    require(plugin.launch(instance, &fixture.request) == failure &&
                driver.map_calls == fault && driver.submission_calls == 0,
            "every TMA encode failure must precede all GPU submissions");
  }
  for (int fault = 1; fault <= 6; ++fault) {
    driver.clear_launch(); driver.fail_submission = fault;
    require(plugin.launch(instance, &fixture.request) == failure &&
                driver.submission_calls == fault && driver.unloads == 0,
            "a failed submission must stop later stages without releasing borrowed resources");
  }
  // The caller is responsible for draining partially enqueued work before this
  // retry/destroy. The host fake proves ordering/status, not CUDA completion.
  driver.clear_launch();
  require(plugin.launch(instance, &fixture.request) == 0 && driver.loads == 5,
          "launch failure must not mutate shared activation state or reload modules");
  plugin.destroy(instance);
}

void no_heap_or_shared_launch_state() {
  driver = {};
  const auto& plugin = qkv_a_plugin();
  Node node, node_m2;
  set_capacity(node_m2, 2);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor, &node_m2.descriptor};
  QkvAActivationInput activation{driver.context, std::make_shared<int>(7)};
  auto* first = plugin.create(&activation, nodes, 2, nullptr);
  auto* second = plugin.create(&activation, nodes, 2, nullptr);
  require(first != nullptr && second != nullptr && first != second, "activations must be independently owned");
  std::atomic<int> ready{}, finished{};
  std::atomic_bool start{};
  const auto run = [&](const Node& selected, std::uint32_t tokens,
                       std::uintptr_t workspace, CUstream stream, std::uint64_t session) {
    driver = {};
    Request request(selected, tokens);
    request.request.workspace = address(workspace);
    request.request.stream = stream;
    request.request.session_id = session;
    request.input[0] = address(0x100000 + session * 0x10000);
    for (std::size_t index = 0; index < 3; ++index)
      request.outputs[index] = address((index + 2) * 0x100000 + session * 0x10000);
    ++ready;
    while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
    for (std::uint64_t position = 0; position < 1000; ++position) {
      driver.clear_launch();
      request.request.position = position;
      require(plugin.launch(position % 2 == 0 ? first : second, &request.request) == 0 &&
                  driver.kernels[0].pointers[1] == workspace &&
                  driver.kernels[0].pointers[0] == 0x100000 + session * 0x10000 &&
                  driver.kernels[1].pointers[6] == workspace +
                      (tokens == 1 ? 11776 : 23040) &&
                  driver.kernels[2].stream == stream && driver.loads == 0 &&
                  driver.copies[0].destination == 0x200000 + session * 0x10000 &&
                  driver.copies[0].two_dimensional == (tokens == 2),
              "concurrent launches must neither allocate/reload nor retain another launch's bindings");
    }
    ++finished;
  };
  std::thread left(run, std::cref(node), 1, 0x30000000, address(0x50000000), 7);
  std::thread right(run, std::cref(node_m2), 2, 0x40000000, address(0x60000000), 8);
  while (ready.load(std::memory_order_acquire) != 2) std::this_thread::yield();
  forbid_qkv_heap = true;
  start.store(true, std::memory_order_release);
  while (finished.load(std::memory_order_acquire) != 2) std::this_thread::yield();
  forbid_qkv_heap = false;
  left.join(); right.join();
  require(driver.loads == 10, "two activations must each load five modules, not per node/launch");
  plugin.destroy(first);
  plugin.destroy(second);
  require(driver.unloads == 10, "both independent activations must be destroyed");
}

}  // namespace

extern "C" CUresult cuInit(unsigned int flags) {
  require(flags == 0, "unexpected cuInit flags");
  return driver.prepare();
}
extern "C" CUresult cuCtxGetCurrent(CUcontext* result) {
  *result = driver.context;
  return driver.prepare();
}
extern "C" CUresult cuCtxPushCurrent(CUcontext context) {
  ++driver.pushes;
  if (driver.fail_push) return 1;
  driver.previous = driver.context;
  driver.context = context;
  return CUDA_SUCCESS;
}
extern "C" CUresult cuCtxPopCurrent(CUcontext* result) {
  ++driver.pops;
  if (driver.fail_pop) return 1;
  *result = driver.wrong_popped ? address(0xe000) : driver.context;
  driver.context = driver.previous;
  return CUDA_SUCCESS;
}
extern "C" CUresult cuCtxGetDevice(CUdevice* result) {
  *result = 0;
  return driver.prepare();
}
extern "C" CUresult cuDeviceGetAttribute(int* result, CUdevice_attribute attribute,
                                        CUdevice device) {
  require(device == 0, "unexpected CUDA device");
  switch (attribute) {
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *result = driver.major; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *result = driver.minor; break;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *result = driver.sms; break;
  }
  return driver.prepare();
}
extern "C" CUresult cuModuleLoadData(CUmodule* module, const void* image) {
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  require(driver.loads < 10, "unexpected duplicate QKV module load");
  *module = address(*static_cast<const unsigned char*>(image));
  driver.loaded[driver.loads++] = *module;
  return CUDA_SUCCESS;
}
extern "C" CUresult cuModuleUnload(CUmodule module) {
  require(driver.context == address(0xc000), "module unload used the wrong CUDA context");
  require(driver.unloads < 10, "unexpected duplicate module unload");
  driver.unloaded[driver.unloads++] = module;
  return driver.unloads == driver.fail_unload ? 1 : CUDA_SUCCESS;
}
extern "C" CUresult cuModuleGetFunction(CUfunction* function, CUmodule module,
                                       const char* name) {
  const char* expected = nullptr;
  if (module == address(1)) {
    expected = "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj1ELj6144ELj128ELj128ELj1ELj128ELj16ELj128ELj128ELj128ELj0ELj5ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj128ELj2EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_";
  } else if (module == address(2)) {
    expected = "_ZN9deep_gemm25sm120_split_k_reduce_implIN7cutlass10bfloat16_tELj2EEEvPT_PKfjjii";
  } else if (module == address(3)) {
    expected = "mirage_glm_shared_quantize_hidden_m1";
  } else if (module == address(4)) {
    expected = "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj2ELj6144ELj128ELj128ELj1ELj128ELj16ELj128ELj128ELj128ELj0ELj5ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj128ELj2EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_";
  } else if (module == address(5)) {
    expected = "mirage_glm_shared_quantize_hidden_m2";
  }
  require(expected != nullptr && std::strcmp(name, expected) == 0,
          "function symbol must exactly match the measured native entry");
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  ++driver.functions;
  *function = module;
  return CUDA_SUCCESS;
}
extern "C" CUresult cuFuncLoad(CUfunction) {
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  ++driver.preloads;
  return CUDA_SUCCESS;
}
extern "C" CUresult cuFuncSetAttribute(CUfunction function, CUfunction_attribute attribute,
                                      int value) {
  require((function == address(1) || function == address(4)) &&
              attribute == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES &&
              value == 95616, "only the measured GEMM dynamic smem may be configured");
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  ++driver.attributes;
  return CUDA_SUCCESS;
}
extern "C" CUresult cuTensorMapEncodeTiled(
    CUtensorMap* map, CUtensorMapDataType dtype, cuuint32_t rank, void* base,
    const cuuint64_t* shape, const cuuint64_t* strides, const cuuint32_t* box,
    const cuuint32_t* element_strides, CUtensorMapInterleave interleave,
    CUtensorMapSwizzle swizzle, CUtensorMapL2promotion promotion,
    CUtensorMapFloatOOBfill oob) {
  require(driver.submission_calls == 0 && driver.map_calls < 5 && rank == 2 &&
              reinterpret_cast<std::uintptr_t>(map) % alignof(CUtensorMap) == 0 &&
              element_strides[0] == 1 && element_strides[1] == 1 &&
              interleave == CU_TENSOR_MAP_INTERLEAVE_NONE &&
              promotion == CU_TENSOR_MAP_L2_PROMOTION_L2_256B &&
              oob == CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
          "all rank-2 TMA must be fully prepared before submitting GPU work");
  driver.maps[driver.map_calls] = {dtype, base, {shape[0], shape[1]}, strides[0],
                                  {box[0], box[1]}, swizzle};
  ++driver.map_calls;
  *map = {};
  map->opaque[0] = static_cast<std::uint64_t>(driver.map_calls);
  return driver.map_calls == driver.fail_map ? 1 : CUDA_SUCCESS;
}
extern "C" CUresult cuLaunchKernel(CUfunction function, unsigned grid_x, unsigned grid_y,
                                   unsigned grid_z, unsigned block_x, unsigned block_y,
                                   unsigned block_z, unsigned smem, CUstream stream,
                                   void** arguments, void** extra) {
  require(driver.map_calls == 5 && driver.kernel_calls < 3 && driver.copy_calls == 0 &&
              grid_y >= 1 && grid_z == 1 && block_y == 1 && block_z == 1 &&
              extra == nullptr, "unexpected launch geometry or submission order");
  auto& record = driver.kernels[driver.kernel_calls++];
  record.function = function; record.grid_x = grid_x; record.grid_y = grid_y;
  record.block = block_x;
  record.smem = smem; record.stream = stream;
  if (function == address(1) || function == address(4)) {
    for (std::size_t index = 0; index < 7; ++index)
      record.pointers[index] = *static_cast<CUdeviceptr*>(arguments[index]);
    for (std::size_t index = 0; index < 6; ++index)
      record.integers[index] = *static_cast<std::uint32_t*>(arguments[7 + index]);
    for (std::size_t index = 0; index < 5; ++index)
      record.maps[index] = static_cast<CUtensorMap*>(arguments[13 + index])->opaque[0];
  } else if (function == address(2)) {
    record.pointers[0] = *static_cast<CUdeviceptr*>(arguments[0]);
    record.pointers[1] = *static_cast<CUdeviceptr*>(arguments[1]);
    for (std::size_t index = 0; index < 2; ++index)
      record.integers[index] = *static_cast<std::uint32_t*>(arguments[2 + index]);
    for (std::size_t index = 0; index < 2; ++index)
      record.integers[2 + index] = static_cast<std::uint32_t>(
          *static_cast<std::int32_t*>(arguments[4 + index]));
  } else {
    require(function == address(3) || function == address(5), "unexpected native function");
    for (std::size_t index = 0; index < 3; ++index)
      record.pointers[index] = *static_cast<CUdeviceptr*>(arguments[index]);
  }
  ++driver.submission_calls;
  return driver.submission_calls == driver.fail_submission ? 1 : CUDA_SUCCESS;
}
extern "C" CUresult cuMemcpyDtoDAsync(CUdeviceptr destination, CUdeviceptr source,
                                      std::size_t bytes, CUstream stream) {
  require(driver.kernel_calls == 3 && driver.copy_calls < 3,
          "output copies must follow successful quant, GEMM, and reduction");
  driver.copies[driver.copy_calls++] = {destination, source, 0, 0, bytes, 1, stream, false};
  ++driver.copy_1d_calls;
  ++driver.submission_calls;
  return driver.submission_calls == driver.fail_submission ? 1 : CUDA_SUCCESS;
}
extern "C" CUresult cuMemcpy2DAsync(const CUDA_MEMCPY2D* copy, CUstream stream) {
  require(copy != nullptr && driver.kernel_calls == 3 && driver.copy_calls < 3 &&
              copy->srcXInBytes == 0 && copy->srcY == 0 &&
              copy->srcMemoryType == CU_MEMORYTYPE_DEVICE && copy->srcHost == nullptr &&
              copy->srcArray == nullptr && copy->dstXInBytes == 0 && copy->dstY == 0 &&
              copy->dstMemoryType == CU_MEMORYTYPE_DEVICE && copy->dstHost == nullptr &&
              copy->dstArray == nullptr,
          "pitched QKV output copies must be explicit device-to-device transfers");
  driver.copies[driver.copy_calls++] = {
      copy->dstDevice, copy->srcDevice, copy->srcPitch, copy->dstPitch,
      copy->WidthInBytes, copy->Height, stream, true};
  ++driver.copy_2d_calls;
  ++driver.submission_calls;
  return driver.submission_calls == driver.fail_submission ? 1 : CUDA_SUCCESS;
}

int main() {
  descriptor_admission();
  owned_preloaded_activation();
  measured_driver_call_chain();
  measured_m2_driver_call_chain();
  descriptor_rejections();
  activation_rejections_and_cleanup();
  launch_rejections_and_failures();
  no_heap_or_shared_launch_state();
  std::cout << "QKV host contract tests passed\n";
}
