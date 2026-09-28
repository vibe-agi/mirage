#include "mirage/backends/glm_moe_dsa_resident/q_b_plugin.hpp"

#include <cuda.h>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <exception>
#include <limits>
#include <new>
#include <thread>
#include <sys/wait.h>
#include <unistd.h>

std::atomic_bool forbid_q_b_heap{false};

void* operator new(std::size_t bytes) {
  if (forbid_q_b_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  if (void* value = std::malloc(bytes == 0 ? 1 : bytes)) return value;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_q_b_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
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
using mirage::backends::glm_moe_dsa_resident::q_b_plugin;
using mirage::backends::glm_moe_dsa_resident::QbActivationInput;
void require(bool condition, const char* message) {
  if (!condition) { std::cerr << message << '\n'; std::exit(1); }
}
void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }
// Only the external CUDA Driver is replaced; all public Plugin callbacks are real.
struct Driver final {
  struct Map {
    CUtensorMapDataType dtype{};
    void* base{};
    std::array<cuuint64_t,2> shape{};
    cuuint64_t stride{};
    std::array<cuuint32_t,2> box{};
    CUtensorMapSwizzle swizzle{};
    bool operator==(const Map&) const = default;
  };
  struct Kernel {
    CUfunction function{};
    unsigned grid{}, grid_y{}, block{}, smem{};
    CUstream stream{};
    std::array<CUdeviceptr,7> pointers{};
    std::array<std::uint32_t,6> integers{};
    std::array<std::uint64_t,5> maps{};
  };
  CUcontext context{address(0xc000)}, previous{};
  int major{12}, minor{1}, sms{48};
  int preparations{}, fail_preparation{}, loads{}, preloads{}, attributes{}, unloads{};
  int pushes{}, pops{}, fail_unload{};
  bool fail_push{}, fail_pop{}, wrong_popped{};
  std::array<CUmodule,8> unloaded{};
  int map_count{}, kernel_count{}, fail_map{}, fail_kernel{};
  std::array<Map,5> maps{};
  std::array<Kernel,2> kernels{};
  CUresult prepare() { return ++preparations == fail_preparation ? 1 : CUDA_SUCCESS; }
  void clear_launch() { map_count = kernel_count = fail_map = fail_kernel = 0; maps = {}; kernels = {}; }
};
thread_local Driver driver;
struct Node final {
  RuntimeTensorDescriptorV1 input{
      "normalized",4096,ScalarType::bf16,2,{1,2048},{2048,1}};
  RuntimeTensorDescriptorV1 output{
      "q",32768,ScalarType::bf16,3,{1,64,256},{16384,256,1}};
  ResidentOperandDescriptorV1 operands[2]{
      {"weight",0,33554432,ScalarType::fp8_e4m3,2,{16384,2048},{2048,1}},
      {"scale",33554432,262144,ScalarType::int32,2,{16384,4},{1,16384}}};
  ResidentNodeDescriptorV1 descriptor{
      "opaque.node", "glm_moe_dsa.fp8_q_b.v1", "sm_121",2112,256,
      &input,1,&output,1,nullptr,0,operands,2};
  explicit Node(bool indexer = false, std::int64_t capacity = 1) {
    if (indexer) {
      output = {"index_q",8192,ScalarType::bf16,3,{1,32,128},{4096,128,1}};
      operands[0] = {"weight",0,8388608,ScalarType::fp8_e4m3,2,{4096,2048},{2048,1}};
      operands[1] = {"scale",8388608,65536,ScalarType::int32,2,{4096,4},{1,4096}};
      descriptor.kernel_id = "glm_moe_dsa.fp8_indexer_q_b.v1";
    }
    input.bytes *= static_cast<std::size_t>(capacity); input.shape[0] = capacity;
    output.bytes *= static_cast<std::size_t>(capacity); output.shape[0] = capacity;
    descriptor.workspace_bytes = static_cast<std::size_t>(capacity) * 2048 + 64;
  }
};
struct Request final {
  const void* inputs[1]{address(0x100000)};
  void* outputs[1]{address(0x200000)};
  const void* operands[2]{address(0x10000000),address(0x20000000)};
  ResidentLaunchV1 request;
  explicit Request(const Node& node, std::size_t tokens = 1)
      : request{&node.descriptor,inputs,outputs,nullptr,operands,address(0x30000000),
                tokens,7,42,address(0x50000000)} {}
};
void descriptor_admission() {
  const auto& plugin = q_b_plugin();
  Node indexer(true);
  const char* indexer_reason = "not cleared";
  require(plugin.validate(&indexer.descriptor,&indexer_reason) && indexer_reason == nullptr,
          "the actual indexer M1/N4096/K2048 physical descriptor must be admitted");
  require(plugin.abi_version == kernel_plugin_abi_v1 && plugin.kernel_count == 2 &&
              std::strcmp(plugin.kernel_ids[0], "glm_moe_dsa.fp8_q_b.v1") == 0 &&
              std::strcmp(plugin.kernel_ids[1], "glm_moe_dsa.fp8_indexer_q_b.v1") == 0 &&
              plugin.validate != nullptr, "q_b must expose the exact existing v1 seam");
  Node node;
  const char* reason = "not cleared";
  require(plugin.validate(&node.descriptor,&reason) && reason == nullptr,
          "the final M1 q_b physical descriptor must be admitted");
  for (const bool is_indexer : {false,true}) {
    Node m2(is_indexer,2);
    require(plugin.validate(&m2.descriptor,&reason) && reason == nullptr &&
                m2.descriptor.workspace_bytes == 4160,
            "the measured capacity-two q_b/indexer descriptor must be admitted");
  }
  node.descriptor.workspace_bytes = 2100;
  require(!plugin.validate(&node.descriptor,&reason) && reason != nullptr,
          "52-byte Oracle scale span cannot replace the full 64-byte TMA storage");
  node.descriptor.workspace_bytes = 2112;
  node.output.rank = 2;
  require(!plugin.validate(&node.descriptor,nullptr),
          "q_b must preserve the Plan's [1,64,256] output descriptor");
}
void owned_activation_and_measured_chain() {
  driver = {};
  const auto& plugin = q_b_plugin();
  require(plugin.create != nullptr && plugin.destroy != nullptr && plugin.launch != nullptr,
          "q_b owned/preloaded activation and launch callbacks are required");
  Node node, indexer(true);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor,&indexer.descriptor};
  auto owner = std::make_shared<int>(7);
  std::weak_ptr<int> weak = owner;
  QbActivationInput activation{driver.context,owner};
  const char* reason = "not cleared";
  auto* instance = plugin.create(&activation,nodes,2,&reason);
  require(instance != nullptr && reason == nullptr && driver.loads == 2 &&
              driver.preloads == 2 && driver.attributes == 1,
          "all selected q_b nodes must share two once-preloaded native functions");
  Request request(node);
  require(plugin.launch(instance,&request.request) == 0 && driver.map_count == 5 &&
              driver.kernel_count == 2, "q_b must submit only quant and F1 GEMM");
  const std::array<Driver::Map,5> expected{{
      {CU_TENSOR_MAP_DATA_TYPE_UINT8,address(0x10000000),{2048,16384},2048,{64,128},CU_TENSOR_MAP_SWIZZLE_64B},
      {CU_TENSOR_MAP_DATA_TYPE_UINT8,address(0x30000000),{2048,1},2048,{64,16},CU_TENSOR_MAP_SWIZZLE_64B},
      {CU_TENSOR_MAP_DATA_TYPE_INT32,address(0x20000000),{16384,4},65536,{128,1},CU_TENSOR_MAP_SWIZZLE_NONE},
      {CU_TENSOR_MAP_DATA_TYPE_INT32,address(0x30000800),{4,4},16,{16,1},CU_TENSOR_MAP_SWIZZLE_NONE},
      {CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,address(0x200000),{16384,16384},32768,{16,128},CU_TENSOR_MAP_SWIZZLE_NONE}}};
  require(driver.maps == expected, "all five TMA recipes must match actual q_b, including 64-byte SF storage");
  const auto& quant = driver.kernels[0];
  require(quant.function == address(2) && quant.grid == 1 && quant.grid_y == 1 &&
              quant.block == 256 && quant.smem == 0 &&
              quant.pointers[0] == 0x100000 && quant.pointers[1] == 0x30000000 &&
              quant.pointers[2] == 0x30000800, "one existing hidden-quant CTA must cover exactly 2048 inputs");
  const auto& gemm = driver.kernels[1];
  require(gemm.function == address(1) && gemm.grid == 48 && gemm.block == 384 && gemm.smem == 98816 &&
              gemm.pointers == std::array<CUdeviceptr,7>{0x200000,0,0,0,0,0,0} &&
              gemm.integers == std::array<std::uint32_t,6>{16384,1,2048,1,16384,0} &&
              gemm.maps == std::array<std::uint64_t,5>{1,2,3,4,5} &&
              gemm.stream == request.request.stream && quant.stream == gemm.stream,
          "the measured eighteen-argument F1 kernel must write the independent Plan output directly");
  driver.clear_launch();
  Request indexer_request(indexer);
  forbid_q_b_heap = true;
  const auto indexer_status = plugin.launch(instance,&indexer_request.request);
  forbid_q_b_heap = false;
  require(indexer_status == 0 && driver.map_count == 5 && driver.kernel_count == 2 && driver.loads == 2,
          "the same activation must submit indexer quant and F1 GEMM without allocation/reload");
  // Literals from indexer-q-b-measurement.json, not q_b's N16384 recipe.
  const std::array<Driver::Map,5> indexer_expected{{
      {CU_TENSOR_MAP_DATA_TYPE_UINT8,address(0x10000000),{2048,4096},2048,{64,128},CU_TENSOR_MAP_SWIZZLE_64B},
      {CU_TENSOR_MAP_DATA_TYPE_UINT8,address(0x30000000),{2048,1},2048,{64,16},CU_TENSOR_MAP_SWIZZLE_64B},
      {CU_TENSOR_MAP_DATA_TYPE_INT32,address(0x20000000),{4096,4},16384,{128,1},CU_TENSOR_MAP_SWIZZLE_NONE},
      {CU_TENSOR_MAP_DATA_TYPE_INT32,address(0x30000800),{4,4},16,{16,1},CU_TENSOR_MAP_SWIZZLE_NONE},
      {CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,address(0x200000),{4096,4096},8192,{16,128},CU_TENSOR_MAP_SWIZZLE_NONE}}};
  require(driver.maps == indexer_expected,
          "indexer must use its measured five TMA descriptors, not q_b's larger extents");
  require(driver.kernels[1].function == address(1) && driver.kernels[1].grid == 48 &&
              driver.kernels[1].block == 384 && driver.kernels[1].smem == 98816 &&
              driver.kernels[1].pointers == std::array<CUdeviceptr,7>{0x200000,0,0,0,0,0,0} &&
              driver.kernels[1].integers == std::array<std::uint32_t,6>{4096,1,2048,1,4096,0} &&
              driver.kernels[1].maps == std::array<std::uint64_t,5>{1,2,3,4,5} &&
              driver.kernels[0].pointers[2] == 0x30000800 &&
              driver.kernels[0].stream == indexer_request.request.stream &&
              driver.kernels[1].stream == indexer_request.request.stream,
          "indexer must reuse the frozen F1 kernel/quantizer with only measured M/output stride changed");
  driver.clear_launch();
  require(plugin.launch(instance,&request.request) == 0 && driver.maps == expected &&
              driver.kernels[1].integers == std::array<std::uint32_t,6>{16384,1,2048,1,16384,0},
          "an intervening indexer launch must leave the original q_b geometry unchanged");
  activation.context_owner.reset(); owner.reset();
  require(!weak.expired(), "activation must retain the real context owner");
  driver.context = address(0xd000);
  plugin.destroy(instance);
  require(driver.unloads == 2 && driver.unloaded[0] == address(2) && driver.unloaded[1] == address(1) &&
              driver.pushes == 1 && driver.pops == 1 && driver.context == address(0xd000) && weak.expired(),
          "destroy must reverse-unload under its owner, restore current, then release the owner");
}
void capacity_two_measured_chain() {
  driver = {};
  const auto& plugin = q_b_plugin();
  Node node(false,2), indexer(true,2);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor,&indexer.descriptor};
  QbActivationInput activation{driver.context,std::make_shared<int>(7)};
  const char* reason = "not cleared";
  auto* instance = plugin.create(&activation,nodes,2,&reason);
  require(instance != nullptr && reason == nullptr && driver.loads == 4 &&
              driver.preloads == 4 && driver.attributes == 2,
          "capacity-two activation must preload the four frozen M1/M2 functions once");
  for (const bool is_indexer : {false,true}) {
    const Node& selected = is_indexer ? indexer : node;
    const std::uint32_t rows = is_indexer ? 4096 : 16384;
    driver.clear_launch();
    Request request(selected,2);
    require(plugin.launch(instance,&request.request) == 0 && driver.map_count == 5 &&
                driver.kernel_count == 2,
            "capacity-two q_b/indexer must submit one measured M2 quant/GEMM chain");
    require(driver.maps[1].base == address(0x30000000) &&
                driver.maps[1].shape == std::array<cuuint64_t,2>{2048,2} &&
                driver.maps[3].base == address(0x30001000),
            "M2 TMA must use two FP8 rows and the capacity-relative 64-byte scale footprint");
    const auto& quant = driver.kernels[0];
    require(quant.function == address(4) && quant.grid == 1 && quant.grid_y == 4 &&
                quant.block == 256 && quant.smem == 0 &&
                quant.pointers == std::array<CUdeviceptr,7>{0x100000,0x30000000,0x30001000,0,0,0,0},
            "M2 must launch its measured four-CTA quantizer against the complete workspace");
    const auto& gemm = driver.kernels[1];
    require(gemm.function == address(3) && gemm.grid == 48 && gemm.grid_y == 1 &&
                gemm.block == 384 && gemm.smem == 98816 &&
                gemm.integers == std::array<std::uint32_t,6>{rows,2,2048,1,rows,0} &&
                gemm.stream == request.request.stream,
            "M2 must use the measured N=2 DeepGEMM entry for both projections");
  }
  driver.clear_launch();
  Request one(node,1);
  require(plugin.launch(instance,&one.request) == 0 &&
              driver.maps[1].shape == std::array<cuuint64_t,2>{2048,1} &&
              driver.maps[3].base == address(0x30001000) &&
              driver.kernels[0].function == address(2) && driver.kernels[0].grid_y == 1 &&
              driver.kernels[1].function == address(1) && driver.kernels[1].integers[1] == 1,
          "capacity-two storage with one live token must preserve row two and use only M1 functions");
  plugin.destroy(instance);
  require(driver.unloads == 4 && driver.unloaded[0] == address(4) &&
              driver.unloaded[1] == address(3) && driver.unloaded[2] == address(2) &&
              driver.unloaded[3] == address(1),
          "capacity-two destroy must reverse-unload all four modules");
  driver = {};
  Node m1;
  const ResidentNodeDescriptorV1* m1_nodes[]{&m1.descriptor};
  auto* m1_instance = plugin.create(&activation,m1_nodes,1,nullptr);
  require(m1_instance != nullptr && driver.loads == 2,"M1 rejection setup failed");
  driver.clear_launch();
  require(plugin.launch(m1_instance,&one.request) == static_cast<std::int32_t>(KernelStatusV1::invalid_launch) &&
              driver.map_count == 0 && driver.kernel_count == 0,
          "an M1 instance must reject a capacity-two descriptor even for one live token");
  plugin.destroy(m1_instance);
  require(driver.unloads == 2,"M1 rejection instance must retire its two modules");
}
void invalid_descriptors_fail_before_preparation(bool indexer = false) {
  const auto& plugin = q_b_plugin();
  QbActivationInput activation{address(0xc000),std::make_shared<int>(7)};
  using Mutation = void (*)(Node&);
  const Mutation mutations[]{
      [](Node& n) { n.descriptor.operation_id = nullptr; },
      [](Node& n) { n.descriptor.kernel_id = nullptr; },
      [](Node& n) { n.descriptor.kernel_id = "glm_moe_dsa.fp8_qkv_a.v1"; },
      [](Node& n) { n.descriptor.kernel_id = "glm_moe_dsa.fp8_indexer_q_b.v1.extra"; },
      [](Node& n) { n.descriptor.target_sm = "sm_120"; },
      [](Node& n) { n.descriptor.workspace_bytes = 0; },
      [](Node& n) { n.descriptor.workspace_bytes = 2113; },
      [](Node& n) { n.descriptor.workspace_alignment = 128; },
      [](Node& n) { n.descriptor.inputs = nullptr; },
      [](Node& n) { n.descriptor.input_count = 2; },
      [](Node& n) { n.descriptor.outputs = nullptr; },
      [](Node& n) { n.descriptor.output_count = 3; },
      [](Node& n) { n.descriptor.mutable_state_count = 1; },
      [](Node& n) { n.descriptor.resident_operands = nullptr; },
      [](Node& n) { n.descriptor.resident_operand_count = 1; },
      [](Node& n) { n.input.buffer_id = ""; },
      [](Node& n) { n.input.dtype = ScalarType::fp16; },
      [](Node& n) { n.input.bytes -= 2; },
      [](Node& n) { n.input.rank = 3; },
      [](Node& n) { n.input.shape[0] = 2; },
      [](Node& n) { n.input.shape[1] = -2048; },
      [](Node& n) { n.input.shape[2] = 1; },
      [](Node& n) { n.input.element_strides[0] = 1; },
      [](Node& n) { n.input.element_strides[1] = 2; },
      [](Node& n) { n.input.element_strides[3] = 1; },
      [](Node& n) { n.output.bytes += 2; },
      [](Node& n) { n.output.bytes -= 2; },
      [](Node& n) { n.output.dtype = ScalarType::fp32; },
      [](Node& n) { n.output.shape[1] = 128; },
      [](Node& n) { n.output.shape[2] = 192; },
      [](Node& n) { n.output.shape[3] = 1; },
      [](Node& n) { n.output.element_strides[0] = 64; },
      [](Node& n) { n.output.element_strides[2] = 2; },
      [](Node& n) { n.operands[0].view_id = nullptr; },
      [](Node& n) { n.operands[0].dtype = ScalarType::fp8_e5m2; },
      [](Node& n) { n.operands[0].shape[0] = 2048; },
      [](Node& n) { n.operands[0].shape[1] = 16384; },
      [](Node& n) { n.operands[0].bytes += 16; },
      [](Node& n) { n.operands[0].bytes -= 16; },
      [](Node& n) { n.operands[0].rank = 1; },
      [](Node& n) { n.operands[0].element_strides[0] = 1; },
      [](Node& n) { n.operands[0].element_strides[3] = 1; },
      [](Node& n) { n.operands[0].offset = 1; },
      [](Node& n) { n.operands[0].offset = std::numeric_limits<std::size_t>::max()-15; },
      [](Node& n) { n.operands[1].dtype = ScalarType::fp32; },
      [](Node& n) { n.operands[1].bytes += 4; },
      [](Node& n) { n.operands[1].bytes -= 4; },
      [](Node& n) { n.operands[1].shape[0] = 128; },
      [](Node& n) { n.operands[1].shape[1] = 16; },
      [](Node& n) { n.operands[1].shape[2] = 1; },
      [](Node& n) { n.operands[1].element_strides[1] = 1; },
      [](Node& n) { n.operands[1].offset -= 16; },
      [](Node& n) { n.operands[1].offset = std::numeric_limits<std::size_t>::max()-15; }};
  for (auto mutate : mutations) {
    driver = {}; Node node(indexer); mutate(node);
    const char* reason = nullptr;
    const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
    require(!plugin.validate(&node.descriptor,&reason) && reason != nullptr &&
                plugin.create(&activation,nodes,1,&reason) == nullptr && driver.preparations == 0,
            "invalid physical descriptors must fail before any native preparation");
  }
  for (int field = 0; field < 4; ++field) {
    driver = {}; Node node(indexer), other(!indexer);
    if (field == 0) node.descriptor.kernel_id = other.descriptor.kernel_id;
    if (field == 1) node.output = other.output;
    if (field == 2) node.operands[0] = other.operands[0];
    if (field == 3) node.operands[1] = other.operands[1];
    const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
    const char* reason = nullptr;
    require(!plugin.validate(&node.descriptor,&reason) && reason != nullptr &&
                plugin.create(&activation,nodes,1,&reason) == nullptr && driver.preparations == 0,
            "q_b/indexer IDs, outputs and individual Resident operands must never be cross-bound");
  }
  require(!plugin.validate(nullptr,nullptr),"null descriptor must fail closed");
  Node relocated(indexer);
  relocated.operands[0].offset = 256; relocated.operands[1].offset += 512;
  relocated.descriptor.operation_id = "unparsed.other.node";
  require(plugin.validate(&relocated.descriptor,nullptr),"valid opaque IDs/finalized nonzero placement must work");
}

void activation_failures_and_cleanup(bool indexer = false, std::int64_t capacity = 1) {
  const auto& plugin = q_b_plugin();
  Node node(indexer,capacity);
  const auto module_count = static_cast<int>(capacity * 2);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  auto owner = std::make_shared<int>(7);
  QbActivationInput input{address(0xc000),owner};
  const auto rejects = [&](const QbActivationInput* value, const ResidentNodeDescriptorV1* const* selected, std::size_t count) {
    driver = {}; const char* reason = nullptr;
    require(plugin.create(value,selected,count,&reason) == nullptr && reason != nullptr && driver.loads == 0,
            "invalid activation must not load native modules");
  };
  rejects(nullptr,nodes,1); rejects(&input,nullptr,1); rejects(&input,nodes,0);
  const ResidentNodeDescriptorV1* absent[]{nullptr}; rejects(&input,absent,1);
  Node bad(indexer,capacity); bad.descriptor.workspace_bytes = 0;
  const ResidentNodeDescriptorV1* mixed[]{&node.descriptor,&bad.descriptor}; rejects(&input,mixed,2);
  input.expected_context = nullptr; rejects(&input,nodes,1); input.expected_context = address(0xc000);
  input.context_owner.reset(); rejects(&input,nodes,1);
  input.context_owner = std::shared_ptr<const void>(std::shared_ptr<const void>{},address(0xc000));
  rejects(&input,nodes,1); input.context_owner = owner;
  for (int fault = 0; fault < 4; ++fault) {
    driver = {};
    if (fault == 0) driver.context = address(0xd000);
    if (fault == 1) driver.major = 11;
    if (fault == 2) driver.minor = 0;
    if (fault == 3) driver.sms = 49;
    require(plugin.create(&input,nodes,1,nullptr) == nullptr && driver.loads == 0,
            "create must enforce the owned current SM121/48 context");
  }
  driver = {}; forbid_q_b_heap = true;
  auto* failed = plugin.create(&input,nodes,1,nullptr);
  forbid_q_b_heap = false;
  require(failed == nullptr && driver.loads == 0,"create allocation failure must roll back without throwing");
  driver = {};
  auto* instance = plugin.create(&input,nodes,1,nullptr);
  require(instance != nullptr,"activation baseline failed");
  const auto preparations = driver.preparations;
  plugin.destroy(instance);
  for (int fault = 1; fault <= preparations; ++fault) {
    driver = {}; driver.fail_preparation = fault;
    const char* reason = nullptr;
    require(plugin.create(&input,nodes,1,&reason) == nullptr && reason != nullptr &&
                driver.loads == driver.unloads && owner.use_count() == 2,
            "each native preload failure must unwind every acquired module and owner");
  }
  for (const void* alias : {static_cast<const void*>(nullptr),static_cast<const void*>(owner.get())}) {
    driver = {}; input.context_owner = std::shared_ptr<const void>(owner,alias);
    instance = plugin.create(&input,nodes,1,nullptr);
    require(instance != nullptr,"real owning aliases, including stored-null, keep the context alive");
    plugin.destroy(instance);
  }
  driver = {}; instance = plugin.create(&input,nodes,1,nullptr);
  require(instance != nullptr,"context query failure setup failed");
  driver.fail_preparation = driver.preparations + 1;
  plugin.destroy(instance);
  require(driver.pushes == 1 && driver.pops == 1 && driver.unloads == module_count,
          "destroy must establish its owned context even when the query fails");
  for (int fault = 0; fault < 5; ++fault) {
    const auto child = ::fork(); require(child >= 0,"fork failed");
    if (child == 0) {
      std::set_terminate([] { ::_exit(86); }); driver = {};
      auto* owned = plugin.create(&input,nodes,1,nullptr);
      require(owned != nullptr,"cleanup death test setup failed");
      driver.context = address(0xd000);
      driver.fail_push = fault == 0;
      driver.fail_unload = fault == 1 || fault == 2 ? fault : 0;
      driver.fail_pop = fault == 3; driver.wrong_popped = fault == 4;
      plugin.destroy(owned); ::_exit(0);
    }
    int status{};
    require(::waitpid(child,&status,0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
            "uncertain module cleanup/context restoration must never return");
  }
  plugin.destroy(nullptr);
}

void launch_failures_and_no_shared_state(bool indexer = false, std::int64_t capacity = 1) {
  driver = {}; Node node(indexer,capacity), other(!indexer,capacity);
  const auto live = static_cast<std::size_t>(capacity);
  const auto& plugin = q_b_plugin();
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor,&other.descriptor};
  const ResidentNodeDescriptorV1* reversed[]{&other.descriptor,&node.descriptor};
  QbActivationInput input{driver.context,std::make_shared<int>(7)};
  auto* first = plugin.create(&input,nodes,2,nullptr);
  auto* second = plugin.create(&input,reversed,2,nullptr);
  require(first != nullptr && second != nullptr && first != second,"independent activation ownership required");
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  Request good(node,live);
  require(plugin.launch(nullptr,&good.request) == invalid && plugin.launch(first,nullptr) == invalid,
          "null launch boundaries must reject");
  const auto rejects = [&](Request& request, std::int32_t status = static_cast<std::int32_t>(KernelStatusV1::invalid_launch)) {
    driver.clear_launch();
    require(plugin.launch(first,&request.request) == status && driver.map_count == 0 && driver.kernel_count == 0,
            "invalid bindings/context must fail before all TMA/GPU work");
  };
  using Mutation = void (*)(Request&);
  const Mutation mutations[]{
      [](Request& r) { r.request.descriptor = nullptr; }, [](Request& r) { r.request.tokens = 0; },
      [](Request& r) { r.request.stream = nullptr; }, [](Request& r) { r.request.inputs = nullptr; },
      [](Request& r) { r.request.outputs = nullptr; },
      [](Request& r) { r.request.resident_operands = nullptr; }};
  for (auto mutate : mutations) { Request bad(node,live); mutate(bad); rejects(bad); }
  Request too_many(node,live); too_many.request.tokens = live + 1; rejects(too_many);
  const auto set_pointer = [](Request& r, std::size_t i, std::uintptr_t value) {
    if (i == 0) r.inputs[0] = address(value);
    else if (i == 1) r.outputs[0] = address(value);
    else if (i < 4) r.operands[i-2] = address(value);
    else r.request.workspace = address(value);
  };
  constexpr std::uintptr_t bases[]{0x100000,0x200000,0x10000000,0x20000000,0x30000000};
  const std::size_t sizes[]{live * 4096,(indexer ? 8192U : 32768U) * live,
                           indexer ? 8388608U : 33554432U,indexer ? 65536U : 262144U,
                           live * 2048 + 64};
  for (std::size_t i = 0; i < 5; ++i) {
    for (auto pointer : {std::uintptr_t{0},bases[i]+1,std::numeric_limits<std::uintptr_t>::max()-(i == 4 ? 255 : 15)}) {
      Request bad(node,live); set_pointer(bad,i,pointer); rejects(bad);
    }
    for (std::size_t right = i+1; right < 5; ++right) {
      Request exact(node,live); set_pointer(exact,i,bases[right]); rejects(exact);
      Request partial(node,live); set_pointer(partial,i,bases[right]+sizes[right]-16); rejects(partial);
    }
  }
  driver.clear_launch();
  Request adjacent(node,live);
  adjacent.inputs[0] = address(bases[1]+sizes[1]);
  adjacent.operands[1] = address(bases[2]+sizes[2]);
  adjacent.request.workspace = address(bases[2]+sizes[2]+sizes[3]);
  require(plugin.launch(first,&adjacent.request) == 0,
          "exact output/input and W/SF/workspace adjacency must use this ID's actual capacities");
  Request misaligned(node,live); misaligned.request.workspace = address(bases[4]+16); rejects(misaligned);
  node.descriptor.workspace_bytes = live * 2048 + 52;
  rejects(good,static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor));
  node.descriptor.workspace_bytes = live * 2048 + 64;
  driver.context = address(0xd000); rejects(good,failure); driver.context = input.expected_context;
  driver.fail_preparation = driver.preparations+1; rejects(good,failure); driver.fail_preparation = 0;
  for (int fault = 1; fault <= 5; ++fault) {
    driver.clear_launch(); driver.fail_map = fault;
    require(plugin.launch(first,&good.request) == failure && driver.map_count == fault && driver.kernel_count == 0,
            "each TMA failure must precede all GPU submissions");
  }
  for (int fault = 1; fault <= 2; ++fault) {
    driver.clear_launch(); driver.fail_kernel = fault;
    require(plugin.launch(first,&good.request) == failure && driver.kernel_count == fault && driver.unloads == 0,
            "partial submission must stop later work without releasing caller buffers or instance");
  }
  // Runtime must drain partial GPU work before any retry/destroy. This host
  // fake validates call ordering and ownership, not asynchronous completion.
  std::atomic<int> ready{}, finished{}; std::atomic_bool start{};
  const auto run = [&](std::uintptr_t workspace, CUstream stream, std::uint64_t session) {
    driver = {}; Request request(node,live);
    request.request.workspace = address(workspace); request.request.stream = stream;
    request.request.session_id = session;
    request.inputs[0] = address(0x100000+session*0x10000);
    request.outputs[0] = address(0x200000+session*0x10000);
    ++ready; while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
    for (std::uint64_t position = 0; position < 1000; ++position) {
      driver.clear_launch(); request.request.position = position;
      const bool alternate = (position/2+session)%2 != 0;
      request.request.descriptor = alternate ? &other.descriptor : &node.descriptor;
      const std::uint32_t rows = (alternate ? !indexer : indexer) ? 4096 : 16384;
      require(plugin.launch(position%2 ? second : first,&request.request) == 0 &&
                  driver.loads == 0 && driver.kernels[0].pointers[1] == workspace &&
                  driver.kernels[0].pointers[0] == 0x100000+session*0x10000 &&
                  driver.kernels[1].pointers[0] == 0x200000+session*0x10000 &&
                  driver.kernels[1].integers == std::array<std::uint32_t,6>{rows,static_cast<std::uint32_t>(live),2048,1,rows,0} &&
                  driver.maps[0].shape[1] == rows && driver.maps[2].shape[0] == rows &&
                  driver.maps[4].shape == std::array<cuuint64_t,2>{rows,rows} &&
                  driver.kernels[1].stream == stream,
              "concurrent mixed-ID calls must neither allocate/reload nor share geometry or request state");
    }
    ++finished;
  };
  std::thread left(run,0x30000000,address(0x50000000),7);
  std::thread right(run,0x40000000,address(0x60000000),8);
  while (ready.load(std::memory_order_acquire) != 2) std::this_thread::yield();
  forbid_q_b_heap = true; start.store(true,std::memory_order_release);
  while (finished.load(std::memory_order_acquire) != 2) std::this_thread::yield();
  forbid_q_b_heap = false; left.join(); right.join();
  require(driver.loads == 4 * capacity,"two activations must preload only the capacity-selected modules");
  plugin.destroy(first); plugin.destroy(second);
  require(driver.unloads == 4 * capacity,"both activation owners must retire");
}
}  // namespace

extern "C" CUresult cuInit(unsigned int flags) { require(flags == 0,"unexpected init flags"); return driver.prepare(); }
extern "C" CUresult cuCtxGetCurrent(CUcontext* value) { *value = driver.context; return driver.prepare(); }
extern "C" CUresult cuCtxGetDevice(CUdevice* value) { *value = 0; return driver.prepare(); }
extern "C" CUresult cuCtxPushCurrent(CUcontext value) {
  ++driver.pushes; if (driver.fail_push) return 1;
  driver.previous = driver.context; driver.context = value; return CUDA_SUCCESS;
}
extern "C" CUresult cuCtxPopCurrent(CUcontext* value) {
  ++driver.pops; if (driver.fail_pop) return 1;
  *value = driver.wrong_popped ? address(0xe000) : driver.context;
  driver.context = driver.previous; return CUDA_SUCCESS;
}
extern "C" CUresult cuDeviceGetAttribute(int* value, CUdevice_attribute attribute, CUdevice device) {
  require(device == 0,"unexpected CUDA device");
  switch (attribute) {
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *value = driver.major; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *value = driver.minor; break;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *value = driver.sms; break;
  }
  return driver.prepare();
}
extern "C" CUresult cuModuleLoadData(CUmodule* module, const void* image) {
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  ++driver.loads; *module = address(*static_cast<const unsigned char*>(image)); return CUDA_SUCCESS;
}
extern "C" CUresult cuModuleUnload(CUmodule module) {
  require(driver.context == address(0xc000) && driver.unloads < 8,"unsafe module unload");
  driver.unloaded[driver.unloads++] = module;
  return driver.unloads == driver.fail_unload ? 1 : CUDA_SUCCESS;
}
extern "C" CUresult cuModuleGetFunction(CUfunction* function, CUmodule module, const char* symbol) {
  const char* expected{};
  if (module == address(1))
    expected = "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj1ELj2048ELj128ELj128ELj1ELj128ELj16ELj64ELj64ELj64ELj0ELj10ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj128ELj1EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_";
  if (module == address(2)) expected = "mirage_glm_shared_quantize_hidden_m1";
  if (module == address(3))
    expected = "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj2ELj2048ELj128ELj128ELj1ELj128ELj16ELj64ELj64ELj64ELj0ELj10ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj128ELj1EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_";
  if (module == address(4)) expected = "mirage_glm_q_b_quantize_hidden_m2";
  require(expected != nullptr && std::strcmp(symbol,expected) == 0,
          "native entry must equal the captured symbol");
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  *function = module; return CUDA_SUCCESS;
}
extern "C" CUresult cuFuncLoad(CUfunction) {
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  ++driver.preloads; return CUDA_SUCCESS;
}
extern "C" CUresult cuFuncSetAttribute(CUfunction function, CUfunction_attribute attribute, int value) {
  require((function == address(1) || function == address(3)) &&
              attribute == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES &&
              value == 98816,"only the measured GEMM smem is allowed");
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  ++driver.attributes; return CUDA_SUCCESS;
}
extern "C" CUresult cuTensorMapEncodeTiled(
    CUtensorMap* map, CUtensorMapDataType dtype, cuuint32_t rank, void* base,
    const cuuint64_t* shape, const cuuint64_t* strides, const cuuint32_t* box,
    const cuuint32_t* element_strides, CUtensorMapInterleave interleave,
    CUtensorMapSwizzle swizzle, CUtensorMapL2promotion promotion, CUtensorMapFloatOOBfill oob) {
  require(driver.kernel_count == 0 && driver.map_count < 5 && rank == 2 &&
              reinterpret_cast<std::uintptr_t>(map) % 128 == 0 && alignof(CUtensorMap) == 128 &&
              element_strides[0] == 1 && element_strides[1] == 1 &&
              interleave == CU_TENSOR_MAP_INTERLEAVE_NONE && promotion == CU_TENSOR_MAP_L2_PROMOTION_L2_256B &&
              oob == CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,"TMA must be stack-aligned and encoded before all submissions");
  driver.maps[driver.map_count] = {dtype,base,{shape[0],shape[1]},strides[0],{box[0],box[1]},swizzle};
  *map = {}; map->opaque[0] = static_cast<std::uint64_t>(++driver.map_count);
  return driver.map_count == driver.fail_map ? 1 : CUDA_SUCCESS;
}
extern "C" CUresult cuLaunchKernel(CUfunction function, unsigned gx, unsigned gy, unsigned gz,
                                    unsigned bx, unsigned by, unsigned bz, unsigned smem,
                                    CUstream stream, void** arguments, void** extra) {
  require(driver.map_count == 5 && driver.kernel_count < 2 && gz == 1 && by == 1 && bz == 1 &&
              extra == nullptr,"unexpected q_b kernel count/geometry");
  auto& record = driver.kernels[driver.kernel_count++];
  record.function = function; record.grid = gx; record.grid_y = gy;
  record.block = bx; record.smem = smem; record.stream = stream;
  if (function == address(1) || function == address(3)) {
    require(gy == 1,"GEMM grid Y must remain one");
    for (std::size_t i = 0; i < 7; ++i) record.pointers[i] = *static_cast<CUdeviceptr*>(arguments[i]);
    for (std::size_t i = 0; i < 6; ++i) record.integers[i] = *static_cast<std::uint32_t*>(arguments[7+i]);
    for (std::size_t i = 0; i < 5; ++i) record.maps[i] = static_cast<CUtensorMap*>(arguments[13+i])->opaque[0];
  } else {
    require((function == address(2) && gy == 1) || (function == address(4) && gy == 4),
            "unexpected native quant function/geometry");
    for (std::size_t i = 0; i < 3; ++i) record.pointers[i] = *static_cast<CUdeviceptr*>(arguments[i]);
  }
  return driver.kernel_count == driver.fail_kernel ? 1 : CUDA_SUCCESS;
}

int main() {
  descriptor_admission();
  owned_activation_and_measured_chain();
  capacity_two_measured_chain();
  invalid_descriptors_fail_before_preparation();
  invalid_descriptors_fail_before_preparation(true);
  activation_failures_and_cleanup();
  activation_failures_and_cleanup(true);
  activation_failures_and_cleanup(false,2);
  launch_failures_and_no_shared_state();
  launch_failures_and_no_shared_state(true);
  launch_failures_and_no_shared_state(false,2);
  launch_failures_and_no_shared_state(true,2);
  std::cout << "q_b host contract tests passed\n";
}
