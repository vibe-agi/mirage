#include "mirage/backends/glm_moe_dsa_resident/query_rope_plugin.hpp"

#include <cuda.h>

#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <new>
#include <thread>

#include <sys/wait.h>
#include <unistd.h>

std::atomic_bool forbid_query_rope_heap{false};

// Match every replaceable allocation/deallocation family, including nothrow
// and aligned forms, so ASan observes the same malloc/free boundary throughout.
void* operator new(std::size_t bytes) {
  if (forbid_query_rope_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  if (void* value = std::malloc(bytes == 0 ? 1 : bytes)) return value;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_query_rope_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  void* value = nullptr;
  if (::posix_memalign(&value,static_cast<std::size_t>(alignment),bytes == 0 ? 1 : bytes) == 0) return value;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) { return ::operator new(bytes,alignment); }
void* operator new(std::size_t bytes, const std::nothrow_t&) noexcept {
  try { return ::operator new(bytes); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t bytes, const std::nothrow_t& tag) noexcept { return ::operator new(bytes,tag); }
void* operator new(std::size_t bytes, std::align_val_t alignment, const std::nothrow_t&) noexcept {
  try { return ::operator new(bytes,alignment); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t bytes, std::align_val_t alignment, const std::nothrow_t& tag) noexcept {
  return ::operator new(bytes,alignment,tag);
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
using mirage::backends::glm_moe_dsa_resident::QueryRopeActivationInput;
using mirage::backends::glm_moe_dsa_resident::query_rope_plugin;

void require(bool condition, const char* message) {
  if (!condition) { std::cerr << message << '\n'; std::exit(1); }
}
void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }

// Only the external CUDA Driver is replaced. All Plugin callbacks are real;
// fixed/TLS observations avoid imposing shared mutable state on launch tests.
struct Driver final {
  CUcontext context{address(0xc000)}, previous{};
  int major{12}, minor{1}, sms{48};
  int preparation_calls{}, fail_preparation{};
  int loads{}, functions{}, preloads{}, unloads{}, pushes{}, pops{};
  bool fail_push{}, fail_pop{}, wrong_popped{}, fail_unload{};
  std::array<CUcontext,8> module_contexts{};
  std::array<unsigned char,8> module_images{};
  int copy_calls{}, launch_calls{}, last_submit{};
  bool fail_copy{}, fail_launch{};
  CUDA_MEMCPY2D copy{};
  CUfunction function{};
  CUstream copy_stream{}, launch_stream{};
  unsigned gx{},gy{},gz{},bx{},by{},bz{},smem{};
  std::array<std::uint64_t,32> arguments{};
  std::size_t argument_count{};
  std::atomic<int>* copy_barrier{};
  CUresult prepare() { return ++preparation_calls == fail_preparation ? 1 : CUDA_SUCCESS; }
};
thread_local Driver driver;

struct Node {
  RuntimeTensorDescriptorV1 inputs[5]{
      {"q",32768,ScalarType::bf16,3,{1,64,256},{16384,256,1}},
      {"ql_nope",65536,ScalarType::bf16,3,{1,64,512},{32768,512,1}},
      {"positions",8,ScalarType::int64,1,{1},{1}},
      {"index_q",8192,ScalarType::bf16,3,{1,32,128},{4096,128,1}},
      {"index_weights",64,ScalarType::bf16,2,{1,32},{32,1}}};
  RuntimeTensorDescriptorV1 outputs[3]{
      {"query",73728,ScalarType::bf16,3,{1,64,576},{36864,576,1}},
      {"index_fp8",4096,ScalarType::fp8_e4m3,3,{1,32,128},{4096,128,1}},
      {"adjusted",128,ScalarType::fp32,2,{1,32},{32,1}}};
  ResidentOperandDescriptorV1 rope{
      "opaque_rope",1903165440,16384,ScalarType::bf16,2,{128,64},{64,1}};
  ResidentNodeDescriptorV1 descriptor{
      "opaque_operation","glm_moe_dsa.fused_query_rope_quant.v1","sm_121",0,256,
      inputs,5,outputs,3,nullptr,0,&rope,1};
  explicit Node(std::int64_t capacity=1, std::int64_t rope_rows=128) {
    for (auto& view : inputs) { view.shape[0] = capacity; view.bytes *= capacity; }
    for (auto& view : outputs) { view.shape[0] = capacity; view.bytes *= capacity; }
    rope.shape[0] = rope_rows;
    rope.bytes = static_cast<std::size_t>(rope_rows)*128;
  }
};
struct C2Node final : Node { C2Node() : Node(2,2112) {} };

struct Request final {
  const void* inputs[5]{address(0x100000),address(0x200000),address(0x300000),
                        address(0x400000),address(0x500000)};
  void* outputs[3]{address(0x600000),address(0x700000),address(0x800000)};
  const void* operands[1]{address(0x10000000)};
  ResidentLaunchV1 request;
  explicit Request(const Node& node)
      : request{&node.descriptor,inputs,outputs,nullptr,operands,nullptr,1,7,0,address(0x50000000)} {}
};

struct SharedNode final {
  RuntimeTensorDescriptorV1 inputs[3]{
      {"q",32768,ScalarType::bf16,3,{1,64,256},{16384,256,1}},
      {"ql_nope",65536,ScalarType::bf16,3,{1,64,512},{32768,512,1}},
      {"positions",8,ScalarType::int64,1,{1},{1}}};
  RuntimeTensorDescriptorV1 outputs[1]{
      {"query",73728,ScalarType::bf16,3,{1,64,576},{36864,576,1}}};
  ResidentOperandDescriptorV1 rope{
      "opaque_rope",1903165440,16384,ScalarType::bf16,2,{128,64},{64,1}};
  ResidentNodeDescriptorV1 descriptor{
      "opaque_operation","glm_moe_dsa.fused_query_rope_quant.v1","sm_121",0,256,
      inputs,3,outputs,1,nullptr,0,&rope,1};
};

struct SharedRequest final {
  // No full-only bindings are provided by this shared fixture.
  const void* inputs[3]{address(0x100000),address(0x200000),address(0x300000)};
  void* outputs[1]{address(0x600000)};
  const void* operands[1]{address(0x10000000)};
  ResidentLaunchV1 request;
  explicit SharedRequest(const SharedNode& node)
      : request{&node.descriptor,inputs,outputs,nullptr,operands,nullptr,1,7,0,address(0x50000000)} {}
};

void descriptor_admission() {
  const auto& plugin = query_rope_plugin();
  require(plugin.abi_version == kernel_plugin_abi_v1 && plugin.kernel_count == 1 &&
              std::strcmp(plugin.kernel_ids[0],"glm_moe_dsa.fused_query_rope_quant.v1") == 0,
          "Query/RoPE must expose only its existing v1 kernel ID");
  Node node;
  const char* reason = "not cleared";
  require(plugin.validate(&node.descriptor,&reason) && reason == nullptr,
          "the exact full-indexer contiguous Plan descriptor must be admitted");
  node.descriptor.input_count = 3;
  require(!plugin.validate(&node.descriptor,&reason) && reason != nullptr,
          "a shared-input/full-output hybrid descriptor must not be admitted");
  node.descriptor.input_count = 5;
  node.inputs[1].element_strides[0] = 512;
  require(!plugin.validate(&node.descriptor,&reason),
          "upstream's strided ql_nope descriptor is not the contiguous Plan binding");
}

void capacity_descriptor_admission() {
  Node node(2,2112);
  const auto& plugin = query_rope_plugin();
  const char* reason = "not cleared";
  require(plugin.validate(&node.descriptor,&reason) && reason == nullptr,
          "the exact full C2/2112 Query/RoPE descriptor must be admitted");
  for (auto capacity : {1,2}) {
    for (auto rows : {128,2112}) {
      Node full(capacity,rows);
      reason = "not cleared";
      require(plugin.validate(&full.descriptor,&reason) && reason == nullptr,
              "full C1/C2 must admit exactly the 128/2112-row contiguous Plan tables");
    }
  }
  const auto rejects = [&](const ResidentNodeDescriptorV1& descriptor) {
    driver = {};
    QueryRopeActivationInput input{driver.context,std::make_shared<int>(7)};
    const ResidentNodeDescriptorV1* selected[]{&descriptor};
    reason = nullptr;
    require(!plugin.validate(&descriptor,&reason) && reason != nullptr &&
                plugin.create(&input,selected,1,&reason) == nullptr && reason != nullptr &&
                driver.preparation_calls == 0,
            "unqualified capacity, table, or storage must reject before Driver preparation");
  };
  for (auto capacity : {0,3}) { Node invalid(capacity,128); rejects(invalid.descriptor); }
  for (auto rows : {127,129,2111,2113,1048576}) {
    Node invalid(2,rows);
    rejects(invalid.descriptor);
  }
  for (std::size_t index=0; index<8; ++index) {
    Node invalid(2,2112);
    auto& view = index < 5 ? invalid.inputs[index] : invalid.outputs[index-5];
    view.bytes /= 2;
    rejects(invalid.descriptor);
    view.bytes *= 2;
    view.shape[0] = 1;
    rejects(invalid.descriptor);
  }
  node.inputs[1].element_strides[0] = 512;
  rejects(node.descriptor);
  node.inputs[1].element_strides[0] = 32768;
  node.inputs[4].element_strides[0] = 160;
  rejects(node.descriptor);
  node.inputs[4].element_strides[0] = 32;
  node.outputs[2].element_strides[0] = 160;
  rejects(node.descriptor);
  SharedNode shared_capacity;
  for (auto& view : shared_capacity.inputs) { view.shape[0] = 2; view.bytes *= 2; }
  shared_capacity.outputs[0].shape[0] = 2;
  shared_capacity.outputs[0].bytes *= 2;
  rejects(shared_capacity.descriptor);
  SharedNode shared_table;
  shared_table.rope.shape[0] = 2112;
  shared_table.rope.bytes = 270336;
  rejects(shared_table.descriptor);
}

void exact_shared_plan_driver_launch() {
  driver = {};
  const auto& plugin = query_rope_plugin();
  SharedNode node;
  const char* reason = "not cleared";
  require(plugin.validate(&node.descriptor,&reason) && reason == nullptr,
          "the exact shared-indexer 3/1 Plan descriptor must be admitted");
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor,&node.descriptor};
  QueryRopeActivationInput input{driver.context,std::make_shared<int>(7)};
  auto* instance = plugin.create(&input,nodes,2,&reason);
  require(instance != nullptr && reason == nullptr && driver.loads == 1 &&
              driver.module_images[0] == 2 && driver.functions == 1 && driver.preloads == 1,
          "shared-only activation must preload its genuine HAS_INDEXER=False cubin exactly once");
  // Independent literals from the frozen False PTX ABI, not the Plugin's arguments.
  // 24 non-constexpr parameters plus two scratch pointers; trailing six are not read.
  constexpr std::array<std::uint64_t,32> expected{
      0x300000,0x100180,16384,256,0x10000000,64,0,0,64,0,0,512,512,
      0,4096,64,0,0x600400,36864,576,0,0,0,0,0,0};
  SharedRequest fixture(node);
  // Separate local allocations give ASan redzones, unlike adjacent struct
  // members which could hide an accidental read of full-only pointer slots.
  const void* inputs[3]{address(0x100000),address(0x200000),address(0x300000)};
  void* outputs[1]{address(0x600000)};
  fixture.request.inputs = inputs;
  fixture.request.outputs = outputs;
  forbid_query_rope_heap = true;
  for (std::uint64_t position : {0,1,63,64,127}) {
    fixture.request.position = position;
    fixture.request.workspace = position%2 == 0 ? nullptr : address(0x100000);
    driver.copy_calls = driver.launch_calls = 0;
    require(plugin.launch(instance,&fixture.request) == 0 && driver.copy_calls == 1 &&
                driver.launch_calls == 1 && driver.last_submit == 2 &&
                driver.function == address(0x200) && driver.argument_count == 26 &&
                driver.arguments == expected && driver.gx == 3 && driver.gy == 1 &&
                driver.gz == 32 && driver.bx == 32 && driver.by == 1 && driver.bz == 1 &&
                driver.smem == 0 && driver.copy_stream == fixture.request.stream &&
                driver.launch_stream == fixture.request.stream,
            "shared Plan must copy the prefix then launch the real 26-parameter False specialization");
    const auto& copy = driver.copy;
    require(copy.srcMemoryType == CU_MEMORYTYPE_DEVICE && copy.dstMemoryType == CU_MEMORYTYPE_DEVICE &&
                copy.srcDevice == 0x200000 && copy.dstDevice == 0x600000 &&
                copy.srcPitch == 1024 && copy.dstPitch == 1152 && copy.WidthInBytes == 1024 &&
                copy.Height == 64 && copy.srcXInBytes == 0 && copy.srcY == 0 &&
                copy.dstXInBytes == 0 && copy.dstY == 0 && copy.srcHost == nullptr &&
                copy.dstHost == nullptr && copy.srcArray == nullptr && copy.dstArray == nullptr,
            "shared prefix must cover the whole contiguous ql_nope into the 73728-byte Plan output");
    require(driver.loads == 1 && driver.functions == 1 && driver.preloads == 1,
            "shared launch must not reload or lazily prepare the False specialization");
  }
  forbid_query_rope_heap = false;
  plugin.destroy(instance);
  require(driver.unloads == 1,"shared activation must release its own cubin");
}

void mixed_variants_preload_and_cleanup() {
  driver = {};
  const auto& plugin = query_rope_plugin();
  Node full;
  SharedNode shared;
  // Identical operation/buffer IDs: dispatch can only use the complete descriptor.
  const ResidentNodeDescriptorV1* selected[]{
      &shared.descriptor,&full.descriptor,&shared.descriptor,&full.descriptor};
  auto owner = std::make_shared<int>(7);
  QueryRopeActivationInput input{driver.context,owner};
  auto* instance = plugin.create(&input,selected,4,nullptr);
  require(instance != nullptr && driver.loads == 2 && driver.functions == 2 && driver.preloads == 2 &&
              driver.module_images[0] == 1 && driver.module_images[1] == 2,
          "mixed activation must find both descriptors and preload each captured cubin once");
  const int preparation_count = driver.preparation_calls;
  Request full_request(full);
  SharedRequest shared_request(shared);
  forbid_query_rope_heap = true;
  for (int turn=0; turn<8; ++turn) {
    require(plugin.launch(instance,&full_request.request) == 0 && driver.function == address(0x100) &&
                driver.argument_count == 32 && driver.arguments[24] == 0x500000,
            "mixed full node must keep its original full cubin and weights");
    require(plugin.launch(instance,&shared_request.request) == 0 && driver.function == address(0x201) &&
                driver.argument_count == 26 && driver.arguments[17] == 0x600400,
            "mixed shared node must select the preloaded False cubin");
  }
  forbid_query_rope_heap = false;
  require(driver.loads == 2 && driver.functions == 2 && driver.preloads == 2,
          "alternating variants must never reload at launch");
  driver.context = address(0xd000);
  plugin.destroy(instance);
  require(driver.unloads == 2 && driver.pushes == 1 && driver.pops == 1 &&
              driver.context == address(0xd000) && owner.use_count() == 2,
          "mixed destroy must retire both modules in one owned-context scope and restore the caller");

  // Invalid later nodes must reject before any Driver call or earlier-node load.
  shared.outputs[0].element_strides[1] = 512;
  const ResidentNodeDescriptorV1* late_invalid[]{&full.descriptor,&full.descriptor,&shared.descriptor};
  driver = {};
  const char* reason = nullptr;
  require(plugin.create(&input,late_invalid,3,&reason) == nullptr && reason != nullptr &&
              driver.preparation_calls == 0 && driver.loads == 0,
          "all selected descriptors must be validated before preparing either variant");
  shared.outputs[0].element_strides[1] = 576;
  for (int fault=1; fault<=preparation_count; ++fault) {
    driver = {};
    driver.fail_preparation = fault;
    reason = nullptr;
    require(plugin.create(&input,selected,4,&reason) == nullptr && reason != nullptr &&
                driver.loads == driver.unloads && owner.use_count() == 2,
            "a failed mixed preload must unwind every successfully owned module and context owner");
    for (auto context : driver.module_contexts)
      require(context == nullptr,"failed mixed preload left a module live");
    if (fault == 10)
      require(driver.loads == 1 && driver.unloads == 1,
              "second-module load failure must clean the successfully preloaded first module");
    if (fault > 10)
      require(driver.loads == 2 && driver.unloads == 2,
              "second-function preparation failure must clean both owned modules");
  }

  constexpr auto incompatible = static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  for (bool only_full : {true,false}) {
    driver = {};
    const ResidentNodeDescriptorV1* only[]{only_full ? &full.descriptor : &shared.descriptor};
    instance = plugin.create(&input,only,1,nullptr);
    require(instance != nullptr,"single-variant isolation activation failed");
    const int calls_before = driver.preparation_calls;
    forbid_query_rope_heap = true;
    const auto* unselected = only_full ? &shared_request.request : &full_request.request;
    require(plugin.launch(instance,unselected) == incompatible && driver.copy_calls == 0 &&
                driver.launch_calls == 0 && driver.preparation_calls == calls_before && driver.loads == 1,
            "a descriptor whose variant was not preloaded must reject before any Driver operation");
    forbid_query_rope_heap = false;
    plugin.destroy(instance);
    require(driver.unloads == 1,"unselected launch rejection must not leak the actual variant");
  }
}

void owned_preloaded_activation() {
  driver = {};
  const auto& plugin = query_rope_plugin();
  require(plugin.create != nullptr && plugin.destroy != nullptr,
          "Query/RoPE must implement owned activation callbacks");
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor,&node.descriptor};
  auto owner = std::make_shared<int>(7);
  std::weak_ptr<const void> weak = owner;
  QueryRopeActivationInput input{driver.context,owner};
  const char* reason = "not cleared";
  auto* instance = plugin.create(&input,nodes,2,&reason);
  require(instance != nullptr && reason == nullptr && driver.loads == 1 &&
              driver.functions == 1 && driver.preloads == 1,
          "one activation must preload the captured function once, not once per node");
  input.context_owner.reset();
  owner.reset();
  require(!weak.expired(),"the activation must retain the CUDA context owner");
  driver.context = address(0xd000);
  plugin.destroy(instance);
  require(weak.expired() && driver.unloads == 1 && driver.pushes == 1 && driver.pops == 1 &&
              driver.context == address(0xd000),
          "destroy must unload in the owned context and restore the caller context");
  plugin.destroy(nullptr);
}

void exact_plan_driver_launch(std::uint64_t position=0, std::int64_t capacity=1,
                              std::int64_t rope_rows=128, std::uint64_t tokens=1) {
  driver = {};
  const auto& plugin = query_rope_plugin();
  require(plugin.launch != nullptr,"Query/RoPE must implement the native launch callback");
  Node node(capacity,rope_rows);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  QueryRopeActivationInput input{driver.context,std::make_shared<int>(7)};
  auto* instance = plugin.create(&input,nodes,1,nullptr);
  require(instance != nullptr,"launch test activation failed");
  // Independent literals from the captured 32-parameter ABI and frozen Plan
  // projection: direct suffix, independent weights, and all DCE pointers NULL.
  constexpr std::array<std::uint64_t,32> expected{
      0x300000,0x100180,16384,256,0x10000000,64,0x400000,4096,128,
      0x10000000,64,0x700000,4096,128,0,512,512,0,4096,64,0,
      0x600400,36864,576,0x500000,32,0x3db504f3,0x3e3504f3,0x800000,32,0,0};
  Request fixture(node);
  fixture.request.position = position;
  fixture.request.tokens = tokens;
  forbid_query_rope_heap = true;
  for (void* workspace : {static_cast<void*>(nullptr),address(0x100000)}) {
    fixture.request.workspace = workspace;
    driver.copy_calls = driver.launch_calls = 0;
    require(plugin.launch(instance,&fixture.request) == 0 && driver.copy_calls == 1 &&
                driver.launch_calls == 1 && driver.last_submit == 2 &&
                driver.function == address(0x100) && driver.gx == 3 && driver.gy == tokens &&
                driver.gz == 32 && driver.bx == 32 && driver.by == 1 && driver.bz == 1 &&
                driver.smem == 0 && driver.copy_stream == fixture.request.stream &&
                driver.launch_stream == fixture.request.stream && driver.argument_count == 32 &&
                driver.arguments == expected,
            "Plan bindings must reach prefix copy then the exact captured Driver launch");
    const auto& copy = driver.copy;
    require(copy.srcMemoryType == CU_MEMORYTYPE_DEVICE && copy.dstMemoryType == CU_MEMORYTYPE_DEVICE &&
                copy.srcDevice == 0x200000 && copy.dstDevice == 0x600000 &&
                copy.srcPitch == 1024 && copy.dstPitch == 1152 && copy.WidthInBytes == 1024 &&
                copy.Height == (tokens == 2 ? 128U : 64U) && copy.srcXInBytes == 0 && copy.srcY == 0 &&
                copy.dstXInBytes == 0 && copy.dstY == 0 && copy.srcHost == nullptr &&
                copy.dstHost == nullptr && copy.srcArray == nullptr && copy.dstArray == nullptr,
            "prefix copy must use the complete Plan ql_nope, not the upstream batch stride");
    require(driver.loads == 1 && driver.functions == 1 && driver.preloads == 1,
            "launch must not reload or lazily prepare a function");
  }
  // Fake addresses are not readable host pointers: position-tensor consistency
  // is a caller contract, not a Plugin CPU readback. GPU validation is separate.
  forbid_query_rope_heap = false;
  plugin.destroy(instance);
}

void prepared_bounds_never_expand() {
  const auto& plugin = query_rope_plugin();
  constexpr auto incompatible = static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  for (auto selected_capacity : {1,2}) {
    for (auto selected_rows : {128,2112}) {
      driver = {};
      QueryRopeActivationInput input{driver.context,std::make_shared<int>(7)};
      void* instance{};
      {
        Node selected_node(selected_capacity,selected_rows);
        const ResidentNodeDescriptorV1* selected[]{&selected_node.descriptor};
        instance = plugin.create(&input,selected,1,nullptr);
      }  // Activation must copy bounds, not retain this descriptor or its arrays.
      require(instance != nullptr && driver.loads == 1 && driver.preloads == 1,
              "full bounded activation must preload only the existing full cubin");
      forbid_query_rope_heap = true;
      for (auto capacity : {1,2}) {
        for (auto rows : {128,2112}) {
          Node candidate(capacity,rows);
          Request fixture(candidate);
          for (std::uint64_t tokens=1; tokens<=static_cast<std::uint64_t>(capacity); ++tokens) {
            fixture.request.tokens = tokens;
            driver.copy_calls = driver.launch_calls = 0;
            const auto calls_before = driver.preparation_calls;
            const auto result = plugin.launch(instance,&fixture.request);
            if (capacity <= selected_capacity && rows <= selected_rows) {
              require(result == 0 && driver.copy_calls == 1 && driver.launch_calls == 1,
                      "prepared full maxima must accept smaller legal capacity/table descriptors");
              fixture.request.position = static_cast<std::uint64_t>(rows)-tokens+1;
              driver.copy_calls = driver.launch_calls = 0;
              require(plugin.launch(instance,&fixture.request) ==
                          static_cast<std::int32_t>(KernelStatusV1::invalid_launch) &&
                          driver.copy_calls == 0 && driver.launch_calls == 0,
                      "T1/T2 must reject the first position crossing either 128/2112-row table");
              fixture.request.position = 0;
            } else {
              require(result == incompatible && driver.copy_calls == 0 && driver.launch_calls == 0 &&
                          driver.preparation_calls == calls_before,
                      "activation must reject larger descriptor storage even at position0/T1 before Driver calls");
            }
            require(driver.loads == 1 && driver.functions == 1 && driver.preloads == 1,
                    "capacity/table admission must not load or prepare another kernel at launch");
          }
        }
      }
      forbid_query_rope_heap = false;
      plugin.destroy(instance);
      require(driver.unloads == 1,"bounded full activation must retire its only module");
    }
  }
  driver = {};
  QueryRopeActivationInput input{driver.context,std::make_shared<int>(7)};
  void* instance{};
  {
    Node small, capacity(2,128), table(1,2112);
    SharedNode shared;
    const ResidentNodeDescriptorV1* selected[]{
        &small.descriptor,&capacity.descriptor,&table.descriptor,&shared.descriptor,&small.descriptor};
    instance = plugin.create(&input,selected,5,nullptr);
  }
  require(instance != nullptr && driver.loads == 2 && driver.functions == 2 && driver.preloads == 2,
          "mixed selected nodes must collect both interior maxima and preload each variant only once");
  Node full(2,2112);
  Request full_request(full);
  full_request.request.tokens = 2;
  full_request.request.position = 2110;
  SharedNode shared;
  SharedRequest shared_request(shared);
  forbid_query_rope_heap = true;
  require(plugin.launch(instance,&full_request.request) == 0 && driver.function == address(0x100) &&
              driver.argument_count == 32 && driver.gy == 2 && driver.copy.Height == 128,
          "full capacity and RoPE maxima must survive selected-node lifetime and mixed-node ordering");
  require(plugin.launch(instance,&shared_request.request) == 0 && driver.function == address(0x201) &&
              driver.argument_count == 26 && driver.gy == 1 && driver.copy.Height == 64,
          "full C2 preparation must leave the genuine shared C1/128 launch unchanged");
  forbid_query_rope_heap = false;
  plugin.destroy(instance);
  require(driver.unloads == 2,"mixed bounded activation must retire both existing modules");
}

template<class NodeFixture, class RequestFixture, std::size_t N>
void invalid_launch_never_submits(const std::array<std::uintptr_t,N>& bases,
                                 const std::array<std::size_t,N>& bytes) {
  driver = {};
  const auto& plugin = query_rope_plugin();
  NodeFixture node;
  const auto input_count = node.descriptor.input_count;
  const auto output_count = node.descriptor.output_count;
  require(N == input_count+output_count+1,"negative pointer table must cover all fixture bindings");
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  QueryRopeActivationInput input{driver.context,std::make_shared<int>(7)};
  auto* instance = plugin.create(&input,nodes,1,nullptr);
  require(instance != nullptr,"negative launch activation failed");
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto incompatible = static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  RequestFixture valid(node);
  forbid_query_rope_heap = true;
  require(plugin.launch(nullptr,&valid.request) == invalid && plugin.launch(instance,nullptr) == invalid &&
              driver.copy_calls == 0 && driver.launch_calls == 0,"null request/instance must not submit");
  const auto rejects = [&](RequestFixture& value,
                           std::int32_t expected = static_cast<std::int32_t>(KernelStatusV1::invalid_launch)) {
    driver.copy_calls = driver.launch_calls = 0;
    require(plugin.launch(instance,&value.request) == expected && driver.copy_calls == 0 &&
                driver.launch_calls == 0,"invalid metadata/address/context must reject before prefix copy");
  };
  using Mutation = void (*)(RequestFixture&);
  const Mutation mutations[]{
      [](RequestFixture& r) { r.request.tokens = 0; },
      [](RequestFixture& r) {
        r.request.tokens = static_cast<std::uint64_t>(r.request.descriptor->inputs[0].shape[0])+1;
      },
      [](RequestFixture& r) {
        r.request.position = static_cast<std::uint64_t>(r.request.descriptor->resident_operands[0].shape[0]);
      },
      [](RequestFixture& r) { r.request.position = std::numeric_limits<std::uint64_t>::max(); },
      [](RequestFixture& r) { r.request.descriptor = nullptr; },
      [](RequestFixture& r) { r.request.stream = nullptr; },
      [](RequestFixture& r) { r.request.inputs = nullptr; },
      [](RequestFixture& r) { r.request.outputs = nullptr; },
      [](RequestFixture& r) { r.request.resident_operands = nullptr; }};
  for (auto mutation : mutations) { RequestFixture value(node); mutation(value); rejects(value); }
  if (node.inputs[0].shape[0] == 2) {
    RequestFixture crossing(node);
    crossing.request.tokens = 2;
    crossing.request.position = static_cast<std::uint64_t>(node.rope.shape[0])-1;
    rejects(crossing);
  }
  const auto set_pointer = [&](RequestFixture& value, std::size_t index, void* pointer) {
    if (index < input_count) value.inputs[index] = pointer;
    else if (index < input_count+output_count) value.outputs[index-input_count] = pointer;
    else value.operands[0] = pointer;
  };
  for (std::size_t index=0; index<N; ++index) {
    for (auto bad : {std::uintptr_t{0},bases[index]+1}) {
      RequestFixture value(node); set_pointer(value,index,address(bad)); rejects(value);
    }
    if (bytes[index] >= 16) {
      RequestFixture value(node);
      set_pointer(value,index,address(std::numeric_limits<std::uintptr_t>::max()-15));
      rejects(value);
    }
  }
  // Admission excludes every pair of complete read/write ranges, not only the
  // selected q_pe lanes, copied query prefix, or position0's rope row.
  for (std::size_t left=0; left<N; ++left) {
    for (std::size_t right=left+1; right<N; ++right) {
      RequestFixture exact(node); set_pointer(exact,left,address(bases[right])); rejects(exact);
      RequestFixture tail(node);
      set_pointer(tail,left,address(bases[right]+(bytes[right]-1)/16*16));
      rejects(tail);
      RequestFixture reverse(node);
      set_pointer(reverse,right,address(bases[left]+(bytes[left]-1)/16*16));
      rejects(reverse);
    }
  }
  RequestFixture adjacent(node);
  adjacent.outputs[0] = address(bases[0]+bytes[0]);
  require(plugin.launch(instance,&adjacent.request) == 0,"read then write adjacency must be allowed");
  adjacent.outputs[0] = address(bases[0]-bytes[input_count]);
  require(plugin.launch(instance,&adjacent.request) == 0,"write then read adjacency must be allowed");
  node.descriptor.workspace_bytes = 16;
  rejects(valid,incompatible);
  node.descriptor.workspace_bytes = 0;
  for (void* wrong : {static_cast<void*>(nullptr),address(0xd000)}) {
    driver.context = wrong;
    rejects(valid,failure);
  }
  driver.context = input.expected_context;
  driver.fail_preparation = driver.preparation_calls+1;
  rejects(valid,failure);
  driver.fail_preparation = 0;
  for (int fault=0; fault<2; ++fault) {
    driver.copy_calls = driver.launch_calls = 0;
    driver.fail_copy = fault == 0;
    driver.fail_launch = fault == 1;
    require(plugin.launch(instance,&valid.request) == failure && driver.copy_calls == 1 &&
                driver.launch_calls == fault && driver.unloads == 0 && driver.loads == 1,
            "partial-submit failures must report failure without releasing borrowed resources");
  }
  // The host fake proves submission/ownership only, not completion. Runtime
  // must drain even a failed copy/kernel before reusing buffers or destroy.
  driver.fail_copy = driver.fail_launch = false;
  require(plugin.launch(instance,&valid.request) == 0 && driver.loads == 1 && driver.preloads == 1,
          "after caller drain, a failed submission must not poison immutable activation state");
  forbid_query_rope_heap = false;
  plugin.destroy(instance);
}

template<class Fixture>
void physical_descriptor_rejections() {
  const auto& plugin = query_rope_plugin();
  QueryRopeActivationInput input{address(0xc000),std::make_shared<int>(7)};
  const auto rejects = [&](const ResidentNodeDescriptorV1* descriptor) {
    driver = {};
    const char* reason = nullptr;
    const ResidentNodeDescriptorV1* nodes[]{descriptor};
    require(!plugin.validate(descriptor,&reason) && reason != nullptr &&
                plugin.create(&input,nodes,1,&reason) == nullptr && reason != nullptr &&
                driver.preparation_calls == 0,"bad descriptors must fail before CUDA preparation");
  };
  rejects(nullptr);
  using Mutation = void (*)(Fixture&);
  const Mutation mutations[]{
      [](Fixture& n) { n.descriptor.operation_id = nullptr; },
      [](Fixture& n) { n.descriptor.operation_id = ""; },
      [](Fixture& n) { n.descriptor.kernel_id = nullptr; },
      [](Fixture& n) { n.descriptor.kernel_id = "glm_moe_dsa.fused_norm_rope_cache.v1"; },
      [](Fixture& n) { n.descriptor.target_sm = nullptr; },
      [](Fixture& n) { n.descriptor.target_sm = "sm_120"; },
      [](Fixture& n) { n.descriptor.target_sm = "sm_121a"; },
      [](Fixture& n) { n.descriptor.workspace_bytes = 256; },
      [](Fixture& n) { n.descriptor.workspace_alignment = 16; },
      [](Fixture& n) { n.descriptor.inputs = nullptr; },
      [](Fixture& n) { n.descriptor.input_count = 4; },
      [](Fixture& n) { n.descriptor.input_count = 6; },
      [](Fixture& n) { n.descriptor.input_count = n.descriptor.input_count == 5 ? 3 : 5; },
      [](Fixture& n) { n.descriptor.outputs = nullptr; },
      [](Fixture& n) { n.descriptor.output_count = 2; },
      [](Fixture& n) { n.descriptor.output_count = 4; },
      [](Fixture& n) { n.descriptor.output_count = n.descriptor.output_count == 3 ? 1 : 3; },
      [](Fixture& n) { n.descriptor.mutable_state_count = 1; },
      [](Fixture& n) { n.descriptor.resident_operands = nullptr; },
      [](Fixture& n) { n.descriptor.resident_operand_count = 0; },
      [](Fixture& n) { n.descriptor.resident_operand_count = 2; }};
  for (auto mutation : mutations) { Fixture node; mutation(node); rejects(&node.descriptor); }
  const Fixture geometry;
  const auto input_count = geometry.descriptor.input_count;
  const auto output_count = geometry.descriptor.output_count;
  for (std::size_t index=0; index<input_count+output_count; ++index) {
    for (int field=0; field<13; ++field) {
      Fixture node;
      auto& view = index < input_count ? node.inputs[index] : node.outputs[index-input_count];
      if (field == 0) view.buffer_id = nullptr;
      else if (field == 1) view.buffer_id = "";
      else if (field == 2) ++view.bytes;
      else if (field == 3) view.dtype = ScalarType::unknown;
      else if (field == 4) ++view.rank;
      else if (field < 9) ++view.shape[field-5];
      else ++view.element_strides[field-9];
      rejects(&node.descriptor);
    }
  }
  for (int field=0; field<15; ++field) {
    Fixture node;
    auto& view = node.rope;
    if (field == 0) view.view_id = nullptr;
    else if (field == 1) view.view_id = "";
    else if (field == 2) ++view.bytes;
    else if (field == 3) view.dtype = ScalarType::fp32;
    else if (field == 4) ++view.rank;
    else if (field < 9) ++view.shape[field-5];
    else if (field < 13) ++view.element_strides[field-9];
    else if (field == 13) ++view.offset;
    else view.offset = std::numeric_limits<std::size_t>::max()-15;
    rejects(&node.descriptor);
  }
  Fixture shifted;
  shifted.rope.offset = 16;
  require(plugin.validate(&shifted.descriptor,nullptr),"a legal physical rope offset must remain opaque");
}

template<class Fixture>
void activation_failures_and_cleanup() {
  const auto& plugin = query_rope_plugin();
  Fixture node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  auto owner = std::make_shared<int>(7);
  QueryRopeActivationInput input{address(0xc000),owner};
  const auto rejects = [&](const QueryRopeActivationInput* activation,
                           const ResidentNodeDescriptorV1* const* selected, std::size_t count) {
    driver = {};
    const char* reason = nullptr;
    require(plugin.create(activation,selected,count,&reason) == nullptr && reason != nullptr &&
                driver.preparation_calls == 0,"invalid activation must not reach the Driver");
  };
  rejects(nullptr,nodes,1);
  rejects(&input,nullptr,1);
  rejects(&input,nodes,0);
  const ResidentNodeDescriptorV1* mixed[]{&node.descriptor,nullptr};
  rejects(&input,mixed,2);
  input.expected_context = nullptr;
  rejects(&input,nodes,1);
  input.expected_context = address(0xc000);
  input.context_owner.reset();
  rejects(&input,nodes,1);
  std::shared_ptr<const void> empty;
  input.context_owner = std::shared_ptr<const void>(empty,address(0xc000));
  rejects(&input,nodes,1);
  input.context_owner = owner;
  for (int field=0; field<5; ++field) {
    driver = {};
    if (field == 0) driver.context = nullptr;
    if (field == 1) driver.context = address(0xd000);
    if (field == 2) driver.major = 11;
    if (field == 3) driver.minor = 0;
    if (field == 4) driver.sms = 49;
    const char* reason = nullptr;
    require(plugin.create(&input,nodes,1,&reason) == nullptr && reason != nullptr && driver.loads == 0,
            "wrong context or device must reject before loading the native cubin");
  }
  driver = {};
  forbid_query_rope_heap = true;
  const char* reason = nullptr;
  auto* failed = plugin.create(&input,nodes,1,&reason);
  forbid_query_rope_heap = false;
  require(failed == nullptr && reason != nullptr && driver.loads == 0,
          "activation allocation failure must return a stable error without throwing");
  driver = {};
  auto* instance = plugin.create(&input,nodes,1,nullptr);
  require(instance != nullptr,"baseline activation failed");
  const int preparation_count = driver.preparation_calls;
  plugin.destroy(instance);
  for (int fault=1; fault<=preparation_count; ++fault) {
    driver = {};
    driver.fail_preparation = fault;
    reason = nullptr;
    require(plugin.create(&input,nodes,1,&reason) == nullptr && reason != nullptr &&
                driver.loads == driver.unloads && owner.use_count() == 2,
            "every failed Driver preparation must unwind the real instance and owner");
  }
  // Ownership comes from the control block, not get(): a real owning alias
  // storing nullptr is valid, whereas the alias-of-empty above was rejected.
  input.context_owner = std::shared_ptr<const void>(owner,nullptr);
  driver = {};
  instance = plugin.create(&input,nodes,1,nullptr);
  require(instance != nullptr,"owning null alias must retain the context");
  driver.fail_preparation = driver.preparation_calls+1;
  plugin.destroy(instance);
  require(driver.pushes == 1 && driver.unloads == 1 && driver.pops == 1 &&
              driver.context == input.expected_context,
          "failed context query must push the owned context before unloading");
  for (int fault=0; fault<5; ++fault) {
    const auto child = ::fork();
    require(child >= 0,"fork failed for cleanup death test");
    if (child == 0) {
      std::set_terminate([] { ::_exit(86); });
      driver = {};
      if (fault == 4) {
        driver.fail_preparation = preparation_count;
        driver.fail_unload = true;
        plugin.create(&input,nodes,1,nullptr);
      } else {
        auto* owned = plugin.create(&input,nodes,1,nullptr);
        require(owned != nullptr,"cleanup death test activation failed");
        driver.context = address(0xd000);
        driver.fail_push = fault == 0;
        driver.fail_unload = fault == 1;
        driver.fail_pop = fault == 2;
        driver.wrong_popped = fault == 3;
        plugin.destroy(owned);
      }
      ::_exit(0);
    }
    int status = 0;
    require(::waitpid(child,&status,0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
            "uncertain cleanup must terminate rather than lose a module or context and return");
  }
}

template<class NodeFixture, class RequestFixture>
void independent_no_heap_launches(unsigned native_variant) {
  driver = {};
  const auto& plugin = query_rope_plugin();
  NodeFixture node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  QueryRopeActivationInput first_input{driver.context,std::make_shared<int>(7)};
  auto* first = plugin.create(&first_input,nodes,1,nullptr);
  driver.context = address(0xd000);
  QueryRopeActivationInput second_input{driver.context,std::make_shared<int>(8)};
  auto* second = plugin.create(&second_input,nodes,1,nullptr);
  require(first != nullptr && second != nullptr && first != second && driver.loads == 2,
          "independent activations must retain distinct context/module ownership");
  RequestFixture fixture(node);
  require(plugin.launch(first,&fixture.request) == static_cast<std::int32_t>(KernelStatusV1::launch_failure) &&
              driver.copy_calls == 0,"a later activation must not replace the first context identity");
  std::atomic<int> ready{},finished{},copy_barrier{};
  std::atomic_bool start{};
  const auto run = [&](std::uint64_t session, CUstream stream) {
    driver = {};
    driver.copy_barrier = &copy_barrier;
    RequestFixture value(node);
    value.request.session_id = session;
    value.request.stream = stream;
    for (auto& pointer : value.inputs)
      pointer = address(reinterpret_cast<std::uintptr_t>(pointer)+session*0x20000);
    for (auto& pointer : value.outputs)
      pointer = address(reinterpret_cast<std::uintptr_t>(pointer)+session*0x20000);
    ++ready;
    while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
    for (std::uint64_t iteration=0; iteration<256; ++iteration) {
      const bool use_first = iteration%2 == 0;
      value.request.tokens = node.inputs[0].shape[0] == 2 ? 1+(iteration+session)%2 : 1;
      value.request.position = node.rope.shape[0] == 2112 ? 2048 : 0;
      driver.context = use_first ? first_input.expected_context : second_input.expected_context;
      driver.copy_calls = driver.launch_calls = 0;
      require(plugin.launch(use_first ? first : second,&value.request) == 0 &&
                  driver.copy_calls == 1 && driver.launch_calls == 1 && driver.loads == 0 &&
                  driver.preloads == 0 &&
                  driver.function == address(native_variant*0x100+(use_first ? 0 : 1)) &&
                  driver.copy_stream == stream && driver.launch_stream == stream &&
                  driver.gx == 3 && driver.gy == value.request.tokens && driver.gz == 32 &&
                  driver.bx == 32 && driver.by == 1 && driver.bz == 1 && driver.smem == 0 &&
                  driver.copy.Height == (value.request.tokens == 2 ? 128U : 64U) &&
                  driver.copy.srcDevice == 0x200000+session*0x20000 &&
                  driver.copy.dstDevice == 0x600000+session*0x20000 &&
                  driver.arguments[1] == 0x100180+session*0x20000 &&
                  ((native_variant == 1 && driver.argument_count == 32 &&
                    driver.arguments[21] == 0x600400+session*0x20000 &&
                    driver.arguments[24] == 0x500000+session*0x20000 &&
                    driver.arguments[28] == 0x800000+session*0x20000) ||
                   (native_variant == 2 && driver.argument_count == 26 &&
                    driver.arguments[17] == 0x600400+session*0x20000 &&
                    driver.arguments[6] == 0 && driver.arguments[20] == 0)),
              "concurrent calls must not allocate/reload or retain another launch's pointers/stream");
    }
    ++finished;
  };
  std::thread left(run,1,address(0x50000000));
  std::thread right(run,2,address(0x60000000));
  while (ready.load(std::memory_order_acquire) != 2) std::this_thread::yield();
  forbid_query_rope_heap = true;
  start.store(true,std::memory_order_release);
  while (finished.load(std::memory_order_acquire) != 2) std::this_thread::yield();
  forbid_query_rope_heap = false;
  left.join(); right.join();
  require(copy_barrier == 2,"both callers must enter the shared instance before either kernel submit");
  plugin.destroy(first);
  plugin.destroy(second);
  require(driver.unloads == 2 && driver.context == second_input.expected_context,
          "both independent instances must unload while restoring the caller context");
}
}  // namespace

extern "C" CUresult cuInit(unsigned flags) {
  require(flags == 0,"unexpected cuInit flags");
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
extern "C" CUresult cuDeviceGetAttribute(int* result, CUdevice_attribute attribute, CUdevice device) {
  require(device == 0,"unexpected CUDA device");
  switch (attribute) {
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *result = driver.major; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *result = driver.minor; break;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *result = driver.sms; break;
  }
  return driver.prepare();
}
extern "C" CUresult cuModuleLoadData(CUmodule* module, const void* image) {
  require(image != nullptr,"load needs an embedded cubin");
  const auto variant = *static_cast<const unsigned char*>(image);
  require(variant == 1 || variant == 2,"load must use an embedded original Query/RoPE cubin");
  if (driver.prepare() != CUDA_SUCCESS) return 1;
  require(driver.loads < 8,"unexpected repeated module load");
  driver.module_contexts[driver.loads] = driver.context;
  driver.module_images[driver.loads] = variant;
  // Encode the external binary identity in the opaque handle. Other threads can
  // observe the actual loaded variant without mutable process-global fake state.
  *module = address(0x100*variant+static_cast<std::uintptr_t>(driver.loads++));
  return CUDA_SUCCESS;
}
extern "C" CUresult cuModuleUnload(CUmodule module) {
  const auto handle = reinterpret_cast<std::uintptr_t>(module);
  const auto index = handle & 0xff;
  require(index < static_cast<std::size_t>(driver.loads) && driver.module_contexts[index] == driver.context &&
              driver.module_images[index] == handle/0x100,
          "module unload must use its activation context");
  driver.module_contexts[index] = nullptr;
  ++driver.unloads;
  return driver.fail_unload ? 1 : CUDA_SUCCESS;
}
extern "C" CUresult cuModuleGetFunction(CUfunction* function, CUmodule module, const char* name) {
  require(std::strcmp(name,"_fused_q_kernel") == 0,"only the captured Query/RoPE entry is allowed");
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
extern "C" CUresult cuMemcpy2DAsync(const CUDA_MEMCPY2D* copy, CUstream stream) {
  require(copy != nullptr,"prefix copy needs explicit parameters");
  ++driver.copy_calls;
  driver.last_submit = 1;
  driver.copy = *copy;
  driver.copy_stream = stream;
  if (driver.copy_barrier != nullptr) {
    auto* barrier = driver.copy_barrier;
    driver.copy_barrier = nullptr;
    ++*barrier;
    while (barrier->load(std::memory_order_acquire) != 2) std::this_thread::yield();
  }
  return driver.fail_copy ? 1 : CUDA_SUCCESS;
}
extern "C" CUresult cuLaunchKernel(CUfunction function, unsigned gx, unsigned gy, unsigned gz,
                                  unsigned bx, unsigned by, unsigned bz, unsigned smem,
                                  CUstream stream, void** args, void** extra) {
  require(driver.last_submit == 1 && driver.copy_stream == stream,
          "the kernel must follow its prefix copy on the same stream");
  require(args != nullptr && extra == nullptr,"launch must use explicit kernel parameters");
  ++driver.launch_calls;
  driver.last_submit = 2;
  driver.function = function;
  driver.gx = gx; driver.gy = gy; driver.gz = gz;
  driver.bx = bx; driver.by = by; driver.bz = bz; driver.smem = smem;
  driver.launch_stream = stream;
  const auto variant = reinterpret_cast<std::uintptr_t>(function)/0x100;
  require(variant == 1 || variant == 2,"launch needs a genuine preloaded module handle");
  driver.argument_count = variant == 2 ? 26 : 32;
  driver.arguments = {};
  for (std::size_t index=0; index<driver.argument_count; ++index) {
    require(args[index] != nullptr,"all ABI parameters need stack storage");
    if (variant == 2) {
      switch (index) {
        case 21: case 22:
          driver.arguments[index] = std::bit_cast<std::uint32_t>(*static_cast<float*>(args[index]));
          break;
        case 2: case 3: case 5: case 8: case 11: case 12: case 14: case 15: case 18: case 19:
          driver.arguments[index] = static_cast<std::uint32_t>(*static_cast<std::int32_t*>(args[index]));
          break;
        default: driver.arguments[index] = *static_cast<CUdeviceptr*>(args[index]); break;
      }
      continue;
    }
    switch (index) {
      case 26: case 27:
        driver.arguments[index] = std::bit_cast<std::uint32_t>(*static_cast<float*>(args[index]));
        break;
      case 2: case 3: case 5: case 7: case 8: case 10: case 12: case 13:
      case 15: case 16: case 18: case 19: case 22: case 23: case 25: case 29:
        driver.arguments[index] = static_cast<std::uint32_t>(*static_cast<std::int32_t*>(args[index]));
        break;
      default: driver.arguments[index] = *static_cast<CUdeviceptr*>(args[index]); break;
    }
  }
  return driver.fail_launch ? 1 : CUDA_SUCCESS;
}

int main() {
  descriptor_admission();
  capacity_descriptor_admission();
  exact_shared_plan_driver_launch();
  mixed_variants_preload_and_cleanup();
  owned_preloaded_activation();
  exact_plan_driver_launch();
  // Same original 32-parameter ABI and full M1 geometry at both page edges.
  // The device position value remains a caller contract, not fake CUDA math.
  for (std::uint64_t position : {1,63,64,127}) exact_plan_driver_launch(position);
  for (auto capacity : {1,2}) {
    for (auto rows : {128,2112}) {
      for (std::uint64_t tokens=1; tokens<=static_cast<std::uint64_t>(capacity); ++tokens) {
        for (std::uint64_t position : {0,126,127,2048,2049,2110,2111}) {
          if (position+tokens <= static_cast<std::uint64_t>(rows))
            exact_plan_driver_launch(position,capacity,rows,tokens);
        }
      }
    }
  }
  prepared_bounds_never_expand();
  invalid_launch_never_submits<Node,Request>(
      std::array<std::uintptr_t,9>{0x100000,0x200000,0x300000,0x400000,0x500000,
                                 0x600000,0x700000,0x800000,0x10000000},
      std::array<std::size_t,9>{32768,65536,8,8192,64,73728,4096,128,16384});
  invalid_launch_never_submits<SharedNode,SharedRequest>(
      std::array<std::uintptr_t,5>{0x100000,0x200000,0x300000,0x600000,0x10000000},
      std::array<std::size_t,5>{32768,65536,8,73728,16384});
  // Default Request is T1: inactive second-row storage still belongs to this
  // C2 descriptor and must participate in every overlap/overflow check.
  invalid_launch_never_submits<C2Node,Request>(
      std::array<std::uintptr_t,9>{0x100000,0x200000,0x300000,0x400000,0x500000,
                                 0x600000,0x700000,0x800000,0x10000000},
      std::array<std::size_t,9>{65536,131072,16,16384,128,147456,8192,256,270336});
  physical_descriptor_rejections<Node>();
  physical_descriptor_rejections<SharedNode>();
  physical_descriptor_rejections<C2Node>();
  activation_failures_and_cleanup<Node>();
  activation_failures_and_cleanup<SharedNode>();
  activation_failures_and_cleanup<C2Node>();
  independent_no_heap_launches<Node,Request>(1);
  independent_no_heap_launches<SharedNode,SharedRequest>(2);
  independent_no_heap_launches<C2Node,Request>(1);
  std::cout << "Query/RoPE Plugin host contracts passed\n";
}
