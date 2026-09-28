#include "mirage/backends/glm_moe_dsa_resident/lm_head_plugin.hpp"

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

std::atomic_bool forbid_head_heap{false};
void* operator new(std::size_t bytes) {
  if (forbid_head_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  if (void* pointer = std::malloc(bytes == 0 ? 1 : bytes)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_head_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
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
using mirage::backends::glm_moe_dsa_resident::lm_head_plugin;
using mirage::backends::glm_moe_dsa_resident::LmHeadActivationInput;

void require(bool condition, const char* message) {
  if (!condition) { std::cerr << message << '\n'; std::exit(1); }
}

void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }
// External Driver/cuBLAS calls only. No fake arithmetic or 1.9-GB host allocation.
enum Operation {
  init, get_current, get_device, attribute, push, pop, stream_create, synchronize,
  stream_destroy, allocate, release, zero, create_handle, destroy_handle, math_mode,
  pointer_mode, bind_stream, bind_workspace, gemm, clear_bindings, op_count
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
  bool succeeds(Operation op) { return ++calls[op] != fail_at || fail != op; }
};
thread_local Driver driver;
cublasContext handles[8];
constexpr std::uintptr_t warm_memory = 0x400000000ULL, warm_stream = 0x6000;

void reset_driver() {
  driver = {};
  for (auto& handle : handles) {
    require(!handle.alive, "previous test leaked a handle");
    handle.stream = handle.workspace = nullptr;
    handle.workspace_bytes = 0;
    handle.transaction = false;
    handle.math = handle.host_scalars = false;
  }
}

struct Node final {
  RuntimeTensorDescriptorV1 input{
      "normalized", 12288, ScalarType::bf16, 2, {1, 6144}, {6144, 1}};
  RuntimeTensorDescriptorV1 output{
      "logits", 309760, ScalarType::bf16, 2, {1, 154880}, {154880, 1}};
  ResidentOperandDescriptorV1 weight{
      "head_weight", 4096, 1903165440, ScalarType::bf16, 2,
      {154880, 6144}, {6144, 1}};
  ResidentNodeDescriptorV1 descriptor{
      "opaque_operation", "glm_moe_dsa.lm_head_logits.v1", "sm_121", 33554432, 256,
      &input, 1, &output, 1, nullptr, 0, &weight, 1};
};

struct Request final {
  const void* inputs[1]{address(0x100000)};
  void* outputs[1]{address(0x200000)};
  const void* operands[1]{address(0x100000000ULL)};
  ResidentLaunchV1 request;
  explicit Request(const Node& node)
      : request{&node.descriptor, inputs, outputs, nullptr, operands,
                address(0x200000000ULL), 1, 7, 0, address(0x50000000)} {}
};

void descriptor_admission() {
  const auto& plugin = lm_head_plugin();
  require(plugin.abi_version == kernel_plugin_abi_v1 && plugin.kernel_count == 1 &&
              std::strcmp(plugin.kernel_ids[0], "glm_moe_dsa.lm_head_logits.v1") == 0,
          "LM head must expose the frozen v1 ID");
  Node node;
  const char* reason = "not cleared";
  require(plugin.validate(&node.descriptor, &reason) && reason == nullptr,
          "exact BF16 head descriptor was rejected");
  auto rejected = [&](auto change) {
    Node invalid;
    change(invalid);
    require(!plugin.validate(&invalid.descriptor, &reason) && reason != nullptr,
            "unsupported head descriptor was admitted");
  };
  rejected([](auto& n) { n.descriptor.kernel_id = "other"; });
  rejected([](auto& n) { n.descriptor.operation_id = ""; });
  rejected([](auto& n) { n.descriptor.target_sm = "sm_120"; });
  rejected([](auto& n) { n.descriptor.workspace_bytes = 0; });
  rejected([](auto& n) { n.descriptor.workspace_alignment = 16; });
  rejected([](auto& n) { n.descriptor.input_count = 2; });
  rejected([](auto& n) { n.descriptor.inputs = nullptr; });
  rejected([](auto& n) { n.descriptor.output_count = 0; });
  rejected([](auto& n) { n.descriptor.outputs = nullptr; });
  rejected([](auto& n) { n.descriptor.mutable_state_count = 1; });
  rejected([](auto& n) { n.descriptor.resident_operand_count = 2; });
  rejected([](auto& n) { n.descriptor.resident_operands = nullptr; });
  rejected([](auto& n) { n.input.dtype = ScalarType::fp32; });
  rejected([](auto& n) { n.input.rank = 1; });
  rejected([](auto& n) { n.input.shape[0] = 2; });
  rejected([](auto& n) { n.input.element_strides[2] = 1; });
  rejected([](auto& n) { n.output.dtype = ScalarType::fp32; });
  rejected([](auto& n) { n.output.bytes -= 2; });
  rejected([](auto& n) { n.output.shape[1] = 154881; });
  rejected([](auto& n) { n.output.shape[3] = 1; });
  rejected([](auto& n) { n.weight.dtype = ScalarType::fp8_e4m3; });
  rejected([](auto& n) { n.weight.shape[0] = 6144; });
  rejected([](auto& n) { n.weight.element_strides[0] = 154880; });
  rejected([](auto& n) { n.weight.bytes += 2; });
  rejected([](auto& n) { n.weight.offset += 1; });
  rejected([](auto& n) { n.weight.offset = std::numeric_limits<std::size_t>::max() - 15; });
  require(!plugin.validate(nullptr, nullptr), "null descriptor must be rejected");
}

void owned_prepared_activation() {
  reset_driver();
  const auto& plugin = lm_head_plugin();
  require(plugin.create && plugin.destroy && plugin.launch, "head lifecycle callbacks are absent");
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor, &node.descriptor};
  auto owner = std::make_shared<int>(7);
  std::weak_ptr<int> weak = owner;
  LmHeadActivationInput input{driver.context, owner};
  const char* reason = "not cleared";
  auto* instance = plugin.create(&input, nodes, 2, &reason);
  require(instance && reason == nullptr, "owned head activation must succeed");
  require(driver.calls[create_handle] == 1 && driver.calls[gemm] == 1 &&
              driver.calls[synchronize] == 1 && driver.calls[release] == 1 &&
              driver.calls[stream_destroy] == 1 && driver.allocated_bytes == 1937041920 &&
              !driver.pending && !driver.memory_live && !driver.stream_live,
          "fixed-shape activation must prewarm once and drain/free all temporary memory");
  require(driver.gemm_workspace == address(warm_memory) &&
              driver.gemm_input == address(warm_memory + 33554432) &&
              driver.gemm_weight == address(warm_memory + 33566720) &&
              driver.gemm_output == address(warm_memory + 1936732160),
          "warmup must use full-size disjoint input/weight/output/workspace");
  input.context_owner.reset(); owner.reset();
  require(!weak.expired(), "activation must retain the context owner");
  driver.context = address(0xd000);
  plugin.destroy(instance);
  require(weak.expired() && driver.handles == 0 && driver.calls[push] == 1 &&
              driver.calls[pop] == 1 && driver.context == address(0xd000),
          "destroy must restore context and release the last real owner");
}

void direct_submission_without_allocation() {
  reset_driver();
  const auto& plugin = lm_head_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  LmHeadActivationInput input{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&input, nodes, 1, nullptr);
  require(instance, "submission preparation failed");
  Request fixture(node);
  driver.calls = {};
  forbid_head_heap = true;
  const auto status = plugin.launch(instance, &fixture.request);
  forbid_head_heap = false;
  require(status == 0, "head must submit without C++ allocation");
  require(driver.calls[bind_stream] == 1 && driver.calls[bind_workspace] == 1 &&
              driver.calls[gemm] == 1 && driver.calls[clear_bindings] == 1 &&
              driver.calls[allocate] == 0 && driver.calls[release] == 0 &&
              driver.calls[zero] == 0 && driver.calls[synchronize] == 0 &&
              driver.calls[create_handle] == 0,
          "launch must only bind, submit one direct GemmEx, and clear borrowed state");
  require(driver.gemm_input == fixture.inputs[0] && driver.gemm_weight == fixture.operands[0] &&
              driver.gemm_output == fixture.outputs[0] && driver.gemm_workspace == fixture.request.workspace &&
              driver.gemm_stream == fixture.request.stream,
          "head must consume readonly original pointers and write directly to the complete output");
  require(!handles[0].stream.load() && !handles[0].workspace.load() && !handles[0].transaction.load(),
          "head retained a Session stream/workspace after submission");
  require(driver.launch_pending, "mock must keep work pending until the real caller drain seam");
  require(cuStreamSynchronize(fixture.request.stream) == CUDA_SUCCESS, "caller drain failed");
  plugin.destroy(instance);
}

void activation_rejection_and_rollback() {
  reset_driver();
  const auto& plugin = lm_head_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor, &node.descriptor};
  LmHeadActivationInput input{driver.context, std::make_shared<int>(7)};
  const auto owner = input.context_owner;
  const char* reason{};
  auto rejected = [&](const void* value, const ResidentNodeDescriptorV1* const* selected, std::size_t count) {
    require(plugin.create(value, selected, count, &reason) == nullptr && reason != nullptr &&
                driver.calls[create_handle] == 0 && driver.calls[allocate] == 0,
            "invalid activation reached native allocation");
  };
  rejected(nullptr, nodes, 1);
  rejected(&input, nullptr, 1);
  rejected(&input, nodes, 0);
  nodes[1] = nullptr; rejected(&input, nodes, 2); nodes[1] = &node.descriptor;
  input.context_owner.reset(); rejected(&input, nodes, 1);
  input.context_owner = std::shared_ptr<const void>(std::shared_ptr<int>{}, address(0xc000));
  rejected(&input, nodes, 1);
  input.context_owner = owner;
  input.expected_context = nullptr; rejected(&input, nodes, 1);
  input.expected_context = address(0xd000); rejected(&input, nodes, 1);
  input.expected_context = driver.context;
  for (int field = 0; field < 3; ++field) {
    driver.major = field == 0 ? 11 : 12;
    driver.minor = field == 1 ? 0 : 1;
    driver.sms = field == 2 ? 49 : 48;
    rejected(&input, nodes, 1);
  }
  reset_driver();
  input.context_owner = std::shared_ptr<const void>(owner, nullptr);
  auto* instance = plugin.create(&input, nodes, 2, &reason);
  require(instance && reason == nullptr, "a genuinely owned null alias must stay legal");
  plugin.destroy(instance);

  for (const auto operation : {init, get_current, get_device, attribute, create_handle,
                               math_mode, pointer_mode, stream_create, allocate, zero,
                               bind_stream, bind_workspace, gemm}) {
    reset_driver();
    driver.fail = operation;
    const auto owners = input.context_owner.use_count();
    require(plugin.create(&input, nodes, 1, &reason) == nullptr && reason != nullptr,
            "partial native preparation published an instance");
    require(driver.handles == 0 && !driver.pending && !driver.memory_live && !driver.stream_live &&
                input.context_owner.use_count() == owners,
            "partial activation released ownership before reclaiming/draining its resources");
  }
  reset_driver();
  forbid_head_heap = true;
  instance = plugin.create(&input, nodes, 1, &reason);
  forbid_head_heap = false;
  require(instance == nullptr && reason != nullptr && driver.calls[create_handle] == 0,
          "C++ allocation failure leaked or started native preparation");
  plugin.destroy(nullptr);
}

void launch_admission_and_failed_submissions() {
  reset_driver();
  const auto& plugin = lm_head_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  LmHeadActivationInput input{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&input, nodes, 1, nullptr);
  require(instance, "negative launch setup failed");
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto rejected = [&](auto change, std::int32_t expected =
      static_cast<std::int32_t>(KernelStatusV1::invalid_launch)) {
    Request fixture(node);
    change(fixture);
    driver.calls = {};
    require(plugin.launch(instance, &fixture.request) == expected && driver.calls[gemm] == 0 &&
                driver.calls[bind_stream] == 0 && driver.calls[bind_workspace] == 0 &&
                driver.calls[allocate] == 0 && driver.calls[zero] == 0,
            "malformed launch reached native submission or mutated handle bindings");
  };
  require(plugin.launch(nullptr, nullptr) == invalid && plugin.launch(instance, nullptr) == invalid,
          "null launch must be rejected");
  rejected([](auto& r) { r.request.descriptor = nullptr; });
  rejected([](auto& r) { r.request.tokens = 0; });
  rejected([](auto& r) { r.request.tokens = 2; });
  for (std::uintptr_t stream = 0; stream <= 2; ++stream)
    rejected([&](auto& r) { r.request.stream = address(stream); });
  rejected([](auto& r) { r.request.inputs = nullptr; });
  rejected([](auto& r) { r.request.outputs = nullptr; });
  rejected([](auto& r) { r.request.resident_operands = nullptr; });
  auto assign = [](auto& r, std::size_t index, void* pointer) {
    if (index == 0) r.inputs[0] = pointer;
    if (index == 1) r.outputs[0] = pointer;
    if (index == 2) r.operands[0] = pointer;
    if (index == 3) r.request.workspace = pointer;
  };
  constexpr std::size_t sizes[]{12288, 309760, 1903165440, 33554432};
  for (std::size_t index = 0; index < 4; ++index) {
    rejected([&](auto& r) { assign(r, index, nullptr); });
    rejected([&](auto& r) { assign(r, index, address(0x100001)); });
    rejected([&](auto& r) { assign(r, index, address(std::numeric_limits<std::uintptr_t>::max() - (index == 3 ? 255 : 15))); });
  }
  for (std::size_t left = 0; left < 4; ++left) {
    for (std::size_t right = left + 1; right < 4; ++right) {
      rejected([&](auto& r) {
        const void* pointers[]{r.inputs[0], r.outputs[0], r.operands[0], r.request.workspace};
        assign(r, right, const_cast<void*>(pointers[left]));
      });
      // All frozen extents are 256-aligned; overlap only the final 256 B.
      rejected([&](auto& r) {
        const void* pointers[]{r.inputs[0], r.outputs[0], r.operands[0], r.request.workspace};
        assign(r, right, address(reinterpret_cast<std::uintptr_t>(pointers[left]) + sizes[left] - 256));
      });
    }
  }
  node.descriptor.workspace_bytes = 0;
  rejected([](auto&) {}, static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor));
  node.descriptor.workspace_bytes = 33554432;
  driver.context = address(0xd000); rejected([](auto&) {}, failure);
  driver.context = input.expected_context;
  driver.fail = get_current; rejected([](auto&) {}, failure);
  for (const auto operation : {bind_stream, bind_workspace, gemm}) {
    Request fixture(node);
    driver.calls = {}; driver.fail = operation;
    require(plugin.launch(instance, &fixture.request) == failure,
            "failed native submission did not propagate failure");
    require(!handles[0].stream.load() && !handles[0].workspace.load() && !handles[0].transaction.load() &&
                driver.calls[clear_bindings] == 1 && driver.calls[synchronize] == 0 && driver.calls[release] == 0,
            "failed launch did not clear borrowed state or tried retiring caller resources");
    require(cuStreamSynchronize(fixture.request.stream) == CUDA_SUCCESS, "failed-submission caller drain failed");
    driver.fail = op_count; driver.calls = {};
    require(plugin.launch(instance, &fixture.request) == 0, "drained failure poisoned later submissions");
    require(cuStreamSynchronize(fixture.request.stream) == CUDA_SUCCESS, "retry caller drain failed");
  }
  // Full extents may be exactly adjacent; do not falsely reject disjoint slices.
  Request adjacent(node);
  adjacent.outputs[0] = address(0x100000000ULL + 1903165440);
  require(plugin.launch(instance, &adjacent.request) == 0, "adjacent disjoint W/output was rejected");
  require(cuStreamSynchronize(adjacent.request.stream) == CUDA_SUCCESS, "adjacent caller drain failed");
  driver.calls = {}; driver.fail = get_current;
  plugin.destroy(instance);
  require(driver.calls[push] == 1 && driver.calls[pop] == 1,
          "destruction must establish its owned context even after a failed query");
}

void cleanup_failures_terminate() {
  for (int scenario = 0; scenario < 9; ++scenario) {
    const pid_t child = ::fork();
    require(child >= 0, "fork failed");
    if (child == 0) {
      std::set_terminate([] { ::_exit(86); });
      reset_driver();
      const auto& plugin = lm_head_plugin();
      Node node;
      const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
      LmHeadActivationInput input{driver.context, std::make_shared<int>(7)};
      if (scenario < 4) {
        constexpr Operation faults[]{synchronize, release, stream_destroy, clear_bindings};
        driver.fail = faults[scenario];
        plugin.create(&input, nodes, 1, nullptr);
      } else {
        auto* instance = plugin.create(&input, nodes, 1, nullptr);
        require(instance, "fatal cleanup setup failed");
        driver.calls = {};
        if (scenario == 4) {
          driver.fail = clear_bindings;
          Request fixture(node); plugin.launch(instance, &fixture.request);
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
            "unproven cleanup returned instead of terminating fail closed");
  }
}

void shared_instance_isolates_sessions() {
  reset_driver();
  const auto& plugin = lm_head_plugin();
  Node node;
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  LmHeadActivationInput input{driver.context, std::make_shared<int>(7)};
  auto* instance = plugin.create(&input, nodes, 1, nullptr);
  require(instance, "concurrent setup failed");
  std::atomic<int> ready{}, finished{};
  std::atomic_bool start{}, retire{};
  auto worker = [&](std::uintptr_t id) {
    Request fixture(node);
    fixture.outputs[0] = address(0x200000 + id * 0x1000000);
    fixture.request.workspace = address(0x200000000ULL + id * 0x10000000);
    fixture.request.stream = address(0x50000000 + id * 0x1000);
    fixture.request.session_id = id;
    ++ready;
    while (!start.load()) std::this_thread::yield();
    for (int step = 0; step < 1000; ++step) {
      driver.calls = {};
      require(plugin.launch(instance, &fixture.request) == 0 &&
                  driver.gemm_stream == fixture.request.stream &&
                  driver.gemm_workspace == fixture.request.workspace &&
                  driver.gemm_output == fixture.outputs[0],
              "interleaved Session submissions consumed another Session's bindings");
    }
    require(cuStreamSynchronize(fixture.request.stream) == CUDA_SUCCESS, "concurrent caller drain failed");
    ++finished;
    while (!retire.load()) std::this_thread::yield();
  };
  std::thread first(worker, 0), second(worker, 1);
  while (ready.load() != 2) std::this_thread::yield();
  forbid_head_heap = true; start = true;
  while (finished.load() != 2) std::this_thread::yield();
  forbid_head_heap = false; retire = true;
  first.join(); second.join();
  require(!handles[0].stream.load() && !handles[0].workspace.load() && !handles[0].transaction.load(),
          "shared handle retained a Session resource");
  plugin.destroy(instance);
}
}  // namespace

extern "C" {
CUresult cuInit(unsigned flags) { require(flags == 0, "cuInit flags"); return driver.succeeds(init) ? 0 : 1; }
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
    require(driver.stream_live, "invalid warmup stream"); driver.pending = false;
  } else {
    require(reinterpret_cast<std::uintptr_t>(stream) > 2, "invalid caller stream");
    driver.launch_pending = false;
  }
  return 0;
}
CUresult cuStreamDestroy(CUstream stream) {
  require(stream == address(warm_stream) && driver.stream_live && !driver.pending,
          "warmup stream retired before drain");
  if (!driver.succeeds(stream_destroy)) return 1;
  driver.stream_live = false; return 0;
}
CUresult cuMemAlloc(CUdeviceptr* out, std::size_t bytes) {
  if (!driver.succeeds(allocate)) return 1;
  require(!driver.memory_live, "unexpected extra allocation");
  driver.allocated_bytes = bytes; driver.memory_live = true; *out = warm_memory; return 0;
}
CUresult cuMemFree(CUdeviceptr value) {
  require(value == warm_memory && driver.memory_live && !driver.pending,
          "warmup memory freed before drain");
  if (!driver.succeeds(release)) return 1;
  driver.memory_live = false; return 0;
}
CUresult cuMemsetD8Async(CUdeviceptr value, unsigned char byte, std::size_t bytes, CUstream stream) {
  require(driver.memory_live && driver.stream_live && stream == address(warm_stream) &&
              value == warm_memory + 33554432 && bytes == 1903487488 && byte == 0,
          "prewarm must initialize the full owned input/W/output range");
  driver.pending = true; return driver.succeeds(zero) ? 0 : 1;
}
cublasStatus_t cublasCreate(cublasHandle_t* out) {
  if (!driver.succeeds(create_handle)) return CUBLAS_STATUS_INTERNAL_ERROR;
  for (auto& handle : handles) {
    if (!handle.alive) { handle.alive = true; ++driver.handles; *out = &handle; return CUBLAS_STATUS_SUCCESS; }
  }
  require(false, "unexpected handle count"); return CUBLAS_STATUS_INTERNAL_ERROR;
}
cublasStatus_t cublasDestroy(cublasHandle_t handle) {
  require(handle->alive && !handle->stream.load() && !handle->workspace.load() &&
              !handle->transaction.load() && !driver.pending && !driver.launch_pending &&
              driver.context == address(0xc000), "unsafe handle retirement");
  if (!driver.succeeds(destroy_handle)) return CUBLAS_STATUS_INTERNAL_ERROR;
  handle->alive = false; --driver.handles; return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t value) {
  require(value == CUBLAS_DEFAULT_MATH, "head must preserve observed DEFAULT_MATH");
  handle->math = true; return driver.succeeds(math_mode) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INTERNAL_ERROR;
}
cublasStatus_t cublasSetPointerMode(cublasHandle_t handle, cublasPointerMode_t value) {
  require(value == CUBLAS_POINTER_MODE_HOST, "head scalar pointer mode differs");
  handle->host_scalars = true; return driver.succeeds(pointer_mode) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INTERNAL_ERROR;
}
cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t stream) {
  if (stream != nullptr) require(!handle->transaction.exchange(true), "shared handle submissions overlapped");
  if (!driver.succeeds(stream == nullptr ? clear_bindings : bind_stream)) return CUBLAS_STATUS_INTERNAL_ERROR;
  handle->stream = stream;
  handle->workspace = nullptr; handle->workspace_bytes = 0;
  if (stream == nullptr) handle->transaction = false;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetWorkspace(cublasHandle_t handle, void* pointer, std::size_t bytes) {
  require(handle->transaction.load() && pointer != nullptr && bytes == 33554432 &&
              reinterpret_cast<std::uintptr_t>(pointer) % 256 == 0,
          "head workspace must follow stream binding and retain its full observed budget");
  if (!driver.succeeds(bind_workspace)) return CUBLAS_STATUS_INTERNAL_ERROR;
  handle->workspace = pointer; handle->workspace_bytes = bytes;
  std::this_thread::yield(); return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t ta, cublasOperation_t tb,
                          int m, int n, int k, const void* alpha, const void* a, cudaDataType at,
                          int lda, const void* b, cudaDataType bt, int ldb, const void* beta,
                          void* c, cudaDataType ct, int ldc, cublasComputeType_t compute,
                          cublasGemmAlgo_t algorithm) {
  require(handle->math && handle->host_scalars && handle->transaction.load() &&
              handle->workspace_bytes.load() == 33554432 && ta == CUBLAS_OP_T && tb == CUBLAS_OP_N &&
              m == 154880 && n == 1 && k == 6144 && at == CUDA_R_16BF && bt == CUDA_R_16BF &&
              ct == CUDA_R_16BF && lda == 6144 && ldb == 6144 && ldc == 154880 &&
              compute == CUBLAS_COMPUTE_32F && algorithm == CUBLAS_GEMM_DEFAULT_TENSOR_OP &&
              *static_cast<const float*>(alpha) == 1 && *static_cast<const float*>(beta) == 0,
          "head GemmEx must preserve every measured argument and candidate scalar");
  driver.gemm_weight = a; driver.gemm_input = b; driver.gemm_output = c;
  driver.gemm_workspace = handle->workspace; driver.gemm_stream = handle->stream;
  if (driver.gemm_stream == address(warm_stream)) driver.pending = true;
  else driver.launch_pending = true;
  return driver.succeeds(gemm) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INTERNAL_ERROR;
}
}  // extern "C"

int main() {
  descriptor_admission();
  owned_prepared_activation();
  direct_submission_without_allocation();
  activation_rejection_and_rollback();
  launch_admission_and_failed_submissions();
  cleanup_failures_terminate();
  shared_instance_isolates_sessions();
  std::cout << "LM-head Plugin host contract tests passed\n";
}
