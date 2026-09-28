// Public Plugin contract test. No CUDA numerical execution is claimed.
#include "mirage/backends/qwen3_moe_resident/linear_plugin.hpp"
#include <cuda.h>

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>

using namespace mirage;
using mirage::backends::qwen3_moe_resident::linear_plugin;
using mirage::backends::qwen3_moe_resident::LinearActivationInput;

std::atomic_bool forbid_heap{false};
void* operator new(std::size_t size) {
  if (forbid_heap) throw std::bad_alloc();
  if (auto* p = std::malloc(size ? size : 1)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void* operator new(std::size_t size, std::align_val_t align) {
  if (forbid_heap) throw std::bad_alloc();
  void* p{};
  if (posix_memalign(&p, static_cast<std::size_t>(align), size ? size : 1) == 0) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t align) { return ::operator new(size, align); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

namespace {
struct Driver {
  CUcontext context{reinterpret_cast<void*>(0xc000)}, previous{};
  int loads{}, unloads{}, functions{}, preloads{}, attributes{}, pushes{}, pops{};
  int maps{}, kernels{}, fail_prepare{}, preparations{}, fail_map{}, fail_kernel{};
  std::array<CUmodule, 5> unloaded{};
  std::array<unsigned, 2> launch_grid{}, launch_threads{};
  std::array<unsigned, 2> launch_y{};
  std::array<CUstream, 2> launch_stream{};
  std::array<const char*, 8> entries{};
  const char* gemm_entry{};
  std::array<std::uint32_t, 6> gemm_dimensions{};
  std::array<std::array<std::uint64_t, 2>, 5> tma_dimensions{};
  std::array<std::uint64_t, 5> tma_strides{};
  std::array<void*, 5> tma_bases{};
  int prepare() { return ++preparations == fail_prepare ? 1 : 0; }
};
Driver driver;
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

struct Node {
  RuntimeTensorDescriptorV1 input{"in", 4096, ScalarType::bf16, 2, {1, 2048}, {2048, 1}};
  RuntimeTensorDescriptorV1 output{"out", 10240, ScalarType::bf16, 2, {1, 5120}, {5120, 1}};
  std::array<ResidentOperandDescriptorV1, 2> operands{{
      {"W", 0, 10485760, ScalarType::fp8_e4m3, 2, {5120, 2048}, {2048, 1}},
      {"SF", 10485760, 81920, ScalarType::int32, 2, {5120, 4}, {1, 5120}},
  }};
  ResidentNodeDescriptorV1 descriptor{
      "opaque.node", "qwen3_moe.fp8_qkv.v1", "sm_121", 2112, 256,
      &input, 1, &output, 1, nullptr, 0, operands.data(), 2};
  explicit Node(bool attention_output = false, std::int64_t capacity = 1) {
    if (attention_output) {
    input = {"in", 8192, ScalarType::bf16, 2, {1, 4096}, {4096, 1}};
    output = {"out", 4096, ScalarType::bf16, 2, {1, 2048}, {2048, 1}};
    operands = {{{"W", 0, 8388608, ScalarType::fp8_e4m3, 2, {2048, 4096}, {4096, 1}},
                 {"SF", 8388608, 65536, ScalarType::int32, 2, {2048, 8}, {1, 2048}}}};
    descriptor.kernel_id = "qwen3_moe.fp8_attention_output.v1";
    descriptor.workspace_bytes = 4224;
    }
    input.bytes *= capacity; input.shape[0] = capacity;
    output.bytes *= capacity; output.shape[0] = capacity;
    if (capacity == 1024) descriptor.workspace_bytes = attention_output ? 4227072 : 2113536;
  }
};

void* address(std::uintptr_t v) { return reinterpret_cast<void*>(v); }
struct Request {
  const void* inputs[1]{address(0x10000)};
  void* outputs[1]{address(0x20000)};
  const void* operands[2]{address(0x1000000), address(0x2000000)};
  ResidentLaunchV1 request;
  explicit Request(Node& node) : request{&node.descriptor, inputs, outputs, nullptr, operands,
      address(0x3000000), 1, 8, 123, address(0x8000000)} {}
};

void descriptor_admission() {
  const auto& plugin = linear_plugin();
  require(plugin.abi_version == kernel_plugin_abi_v1 && plugin.kernel_count == 2,
          "Qwen linear Plugin must expose the two existing v1 operations");
  Node node;
  const char* reason = "not cleared";
  require(plugin.validate(&node.descriptor, &reason) && reason == nullptr,
          "complete QKV physical descriptor must be admitted");
  node.descriptor.workspace_bytes = 2100;
  require(!plugin.validate(&node.descriptor, &reason) && reason != nullptr,
          "a 52-byte logical scale span cannot replace the full 64-byte footprint");
  node.descriptor.workspace_bytes = 2112;
  node.descriptor.kernel_id = "glm_moe_dsa.fp8_qkv_a.v1";
  require(!plugin.validate(&node.descriptor, nullptr), "GLM descriptor is not Qwen");
  Node output(true);
  require(plugin.validate(&output.descriptor, nullptr), "O physical descriptor must be admitted");
  output.descriptor.workspace_bytes = 4212;
  require(!plugin.validate(&output.descriptor, nullptr), "O needs all 128 scale bytes, not its 116-byte span");
}

void ownership_and_launch() {
  driver = {};
  Node qkv, output(true);
  const ResidentNodeDescriptorV1* nodes[]{&qkv.descriptor, &output.descriptor};
  auto owner = std::make_shared<int>(1);
  std::weak_ptr<int> weak = owner;
  LinearActivationInput input{driver.context, owner};
  const auto& plugin = linear_plugin();
  auto* instance = plugin.create(&input, nodes, 2, nullptr);
  require(instance && driver.loads == 3 && driver.preloads == 4 && driver.attributes == 2,
          "both operations must preload all three modules and four functions");
  input.context_owner.reset(); owner.reset();
  require(!weak.expired(), "active Plugin must retain its actual context owner");
  for (auto* node : {&qkv, &output}) {
    driver.kernels = driver.maps = 0;
    Request request(*node);
    forbid_heap = true;
    const auto accepted = plugin.validate(&node->descriptor, nullptr);
    const auto status = plugin.launch(instance, &request.request);
    forbid_heap = false;
    require(accepted && status == 0 && driver.maps == 5 && driver.kernels == 2,
            "valid launch must enqueue only input quantization and one F1 GEMM without heap");
    require(driver.launch_grid[0] == (node == &qkv ? 4U : 8U) && driver.launch_threads[0] == 128 &&
            driver.launch_grid[1] == 48 && driver.launch_threads[1] == 384 &&
            driver.launch_stream[0] == request.request.stream && driver.launch_stream[1] == request.request.stream,
            "all enqueues must retain their borrowed stream and bounded geometry");
  }
  require(driver.loads == 3 && driver.attributes == 2 && driver.unloads == 0,
          "launch must not load or retire resources");
  driver.context = address(0xe000);
  plugin.destroy(instance);
  require(driver.unloads == 3 && weak.expired() && driver.context == address(0xe000) &&
          driver.pushes == 1 && driver.pops == 1,
          "destroy after caller drain must unload under owner context and restore caller context");
  plugin.destroy(nullptr);
}

void fail_closed() {
  const auto& plugin = linear_plugin();
  using Mutation = void (*)(Node&);
  const Mutation bad[]{
      [](Node& n) { n.descriptor.kernel_id = nullptr; },
      [](Node& n) { n.descriptor.operation_id = ""; },
      [](Node& n) { n.descriptor.target_sm = "sm_120"; },
      [](Node& n) { n.descriptor.inputs = nullptr; },
      [](Node& n) { n.descriptor.input_count = 2; },
      [](Node& n) { n.descriptor.output_count = 0; },
      [](Node& n) { n.descriptor.mutable_state_count = 1; },
      [](Node& n) { n.descriptor.resident_operand_count = 1; },
      [](Node& n) { n.descriptor.workspace_alignment = 16; },
      [](Node& n) { n.input.dtype = ScalarType::fp32; },
      [](Node& n) { n.input.bytes -= 1; },
      [](Node& n) { n.output.shape[0] = 2; },
      [](Node& n) { n.output.shape[3] = 1; },
      [](Node& n) { n.output.element_strides[1] = 2; },
      [](Node& n) { n.operands[0].view_id = nullptr; },
      [](Node& n) { n.operands[1].dtype = ScalarType::fp32; },
      [](Node& n) { n.operands[1].element_strides[0] = 4; },
      [](Node& n) { n.operands[1].bytes -= 4; },
      [](Node& n) { n.operands[1].offset = 0; },
      [](Node& n) { n.operands[0].offset = 1; },
      [](Node& n) { n.operands[1].offset = std::numeric_limits<std::size_t>::max() - 15; },
  };
  LinearActivationInput input{address(0xc000), std::make_shared<int>(1)};
  for (auto mutate : bad) {
    driver = {}; Node n; mutate(n); const ResidentNodeDescriptorV1* nodes[]{&n.descriptor};
    const char* reason{};
    require(!plugin.validate(&n.descriptor, &reason) && reason && !plugin.create(&input, nodes, 1, nullptr) &&
            driver.preparations == 0, "malformed descriptor must fail before CUDA setup");
  }
  for (int fault = 1; fault <= 12; ++fault) {
    driver = {}; driver.fail_prepare = fault;
    Node n; const ResidentNodeDescriptorV1* nodes[]{&n.descriptor};
    require(!plugin.create(&input, nodes, 1, nullptr), "CUDA preparation error must reject activation");
    require(driver.unloads == driver.loads, "failed activation must reclaim every retained module");
  }
  driver = {}; Node n; const ResidentNodeDescriptorV1* nodes[]{&n.descriptor};
  auto* instance = plugin.create(&input, nodes, 1, nullptr);
  require(instance != nullptr, "failure fixture must activate");
  Request request(n);
  Node other(true); Request wrong_operation(other);
  require(plugin.launch(instance, &wrong_operation.request) == static_cast<int>(KernelStatusV1::incompatible_descriptor),
          "an instance cannot launch an operation not selected at its activation");
  request.request.workspace = address(0x3000001);
  require(plugin.launch(instance, &request.request) == 1 && driver.kernels == 0, "misaligned workspace must not launch");
  request.request.workspace = address(0x10000);
  require(plugin.launch(instance, &request.request) == 1 && driver.kernels == 0, "workspace alias must not launch");
  request.request.workspace = address(0x3000000);
  request.outputs[0] = nullptr;
  require(plugin.launch(instance, &request.request) == 1 && driver.kernels == 0, "null output must not launch");
  request.outputs[0] = address(0x20000);
  for (int i = 1; i <= 5; ++i) {
    driver.maps = driver.kernels = 0; driver.fail_map = i;
    require(plugin.launch(instance, &request.request) == 3 && driver.kernels == 0,
            "TMA failure must precede any queued GPU work");
  }
  driver.fail_map = 0;
  for (int i = 1; i <= 2; ++i) {
    driver.maps = driver.kernels = 0; driver.fail_kernel = i;
    require(plugin.launch(instance, &request.request) == 3 && driver.kernels == i && driver.unloads == 0,
            "partial enqueue failure must not unload resources before caller drain");
  }
  driver.fail_kernel = 0;
  // Host system-boundary fixture assumes the caller has now drained. Real
  // stream completion and mathematical output are covered by native_probe.
  plugin.destroy(instance);
}
void bounded_batch_then_tail_then_original_decode() {
  const auto& plugin = linear_plugin();
  for (const bool output : {false, true}) {
    driver = {}; Node node(output, 1024);
    require(plugin.validate(&node.descriptor, nullptr), "C1024 multirow descriptor must be admitted");
    const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
    LinearActivationInput input{driver.context, std::make_shared<int>(7)};
    auto* instance = plugin.create(&input, nodes, 1, nullptr);
    require(instance && driver.loads == 3 && driver.preloads == 4,
            "batch activation must preload one quant module plus original decode and multirow GEMMs");
    for (const auto rows : {1024U, 3U, 1U}) {
      driver.maps = driver.kernels = 0;
      Request request(node);
      request.inputs[0] = address(0x10000000); request.outputs[0] = address(0x20000000);
      request.request.tokens = rows;
      forbid_heap = true;
      const auto result = plugin.launch(instance, &request.request);
      forbid_heap = false;
      require(result == 0 && driver.maps == 5 && driver.kernels == 2,
              "actual batch must enqueue one multirow quantizer and one GEMM, never T M1 calls");
      const auto n = output ? 2048U : 5120U;
      require(driver.gemm_dimensions == (rows == 1 ? std::array<std::uint32_t, 6>{n, 1, output ? 4096U : 2048U, 1, n, 0} :
              std::array<std::uint32_t, 6>{rows, n, output ? 4096U : 2048U, n, 1, 0}),
              "batch and original swap GEMM scalar argument mapping differs");
      require(std::strcmp(driver.gemm_entry, rows == 1 ? (output ? "output_fixture" : "qkv_fixture") :
              (output ? "output_batch_fixture" : "qkv_batch_fixture")) == 0, "T1 must retain original swap artifact");
      if (rows > 1) {
        const auto aligned = rows == 3 ? 4U : 1024U;
        require(driver.launch_y[0] == aligned && driver.tma_dimensions[0][1] == rows &&
                driver.tma_dimensions[2][0] == aligned && driver.tma_strides[2] == aligned * 4 &&
                driver.tma_dimensions[4][1] == rows && driver.tma_bases[0] == request.request.workspace &&
                driver.tma_bases[1] == request.operands[0], "dynamic quant/TMA footprint must follow true T, not C");
      }
    }
    for (const auto rows : {0U, 1025U}) {
      driver.maps = driver.kernels = 0; Request request(node); request.request.tokens = rows;
      require(plugin.launch(instance, &request.request) != 0 && driver.maps == 0 && driver.kernels == 0,
              "invalid actual token span must fail before CUDA work");
    }
    plugin.destroy(instance);
    for (int fault = 13; fault <= 18; ++fault) {
      driver = {}; driver.fail_prepare = fault;
      require(!plugin.create(&input, nodes, 1, nullptr) && driver.loads == driver.unloads,
              "failed prefill preload must retire original and new modules");
    }
  }
}
}  // namespace

// Fake only the external CUDA Driver boundary. No GPU execution in this test.
extern "C" {
CUresult cuInit(unsigned) { return driver.prepare(); }
CUresult cuCtxGetCurrent(CUcontext* out) { *out = driver.context; return 0; }
CUresult cuCtxGetDevice(CUdevice* out) { *out = 0; return driver.prepare(); }
CUresult cuDeviceGetAttribute(int* out, CUdevice_attribute attribute, CUdevice) {
  *out = attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ? 12 :
         attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR ? 1 : 48;
  return driver.prepare();
}
CUresult cuCtxPushCurrent(CUcontext context) {
  ++driver.pushes; driver.previous = driver.context; driver.context = context; return 0;
}
CUresult cuCtxPopCurrent(CUcontext* out) {
  ++driver.pops; *out = driver.context; driver.context = driver.previous; return 0;
}
CUresult cuModuleLoadData(CUmodule* out, const void*) {
  *out = reinterpret_cast<void*>(0x1000 + ++driver.loads); return driver.prepare();
}
CUresult cuModuleUnload(CUmodule module) {
  driver.unloaded.at(driver.unloads++) = module; return 0;
}
CUresult cuModuleGetFunction(CUfunction* out, CUmodule, const char* name) {
  driver.entries.at(driver.functions) = name;
  *out = reinterpret_cast<void*>(0x2000 + ++driver.functions); return driver.prepare();
}
CUresult cuFuncLoad(CUfunction) { ++driver.preloads; return driver.prepare(); }
CUresult cuFuncSetAttribute(CUfunction, CUfunction_attribute, int) {
  ++driver.attributes; return driver.prepare();
}
CUresult cuTensorMapEncodeTiled(CUtensorMap* out, CUtensorMapDataType, cuuint32_t,
    void* base, const cuuint64_t* dimensions, const cuuint64_t* strides, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill) {
  driver.tma_dimensions.at(driver.maps) = {dimensions[0], dimensions[1]};
  driver.tma_strides.at(driver.maps) = strides[0]; driver.tma_bases.at(driver.maps) = base;
  out->opaque[0] = ++driver.maps; return driver.maps == driver.fail_map ? 1 : 0;
}
CUresult cuLaunchKernel(CUfunction function, unsigned x, unsigned y, unsigned, unsigned threads,
    unsigned, unsigned, unsigned, CUstream stream, void** args, void**) {
  const auto i = driver.kernels++;
  driver.launch_grid.at(i) = x; driver.launch_threads.at(i) = threads; driver.launch_stream.at(i) = stream;
  driver.launch_y.at(i) = y;
  if (i == 1) {
    driver.gemm_entry = driver.entries.at(reinterpret_cast<std::uintptr_t>(function) - 0x2001);
    for (std::size_t j = 0; j < 6; ++j) driver.gemm_dimensions[j] = *static_cast<std::uint32_t*>(args[7 + j]);
  }
  return driver.kernels == driver.fail_kernel ? 1 : 0;
}
}

int main() {
  try { descriptor_admission(); ownership_and_launch(); fail_closed(); bounded_batch_then_tail_then_original_decode(); }
  catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
  std::cout << "Qwen linear Plugin host contract PASS\n";
}
