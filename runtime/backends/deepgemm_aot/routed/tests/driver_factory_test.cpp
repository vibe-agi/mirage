#include "mirage/backends/deepgemm_aot/routed/routed_backend.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_receipt.hpp"

#include <cuda.h>

#include <array>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string_view>

namespace dg = mirage::backends::deepgemm_aot;
namespace routed = dg::routed;
namespace glm = mirage::plugins::glm_moe_dsa;

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

void* handle(std::size_t index) { return reinterpret_cast<void*>(index + 1); }
std::size_t index_of(void* value) {
  return reinterpret_cast<std::uintptr_t>(value) - 1;
}
const auto activation_context = handle(100);
const auto other_context = handle(200);

struct State {
  struct Module { CUcontext context{}; bool live{}; };
  struct Function { CUmodule module{}; bool loaded{}; };
  CUcontext current{other_context};
  std::array<CUcontext, 8> stack{};
  std::size_t stack_size{}, context_releases{};
  std::array<Module, 16> modules{};
  std::array<Function, 32> functions{};
  std::size_t module_count{}, function_count{}, function_loads{}, launches{};
  std::size_t unloads{}, file_reads{};
  std::size_t fail_function_load_at{}, pop_failures{};
  int file_failure{};
  bool fail_push{}, fail_context_get{};
  std::filesystem::path loaded_root;
} state;

struct ContextOwner {
  CUcontext context;
  ~ContextOwner() noexcept {
    for (const auto& module : state.modules) {
      require(!module.live || module.context != context,
              "the external context owner must outlive every loaded module");
    }
    ++state.context_releases;
  }
};

struct Fixture {
  std::array<mirage::TensorViewDescriptor, 4> views{{
      {"w13_weight", 0, 25'165'824, mirage::ScalarType::fp8_e4m3, 2,
       {4096, 6144, 0, 0}, {6144, 1, 0, 0}},
      {"w13_weight_scale_inv", 25'165'824, 196'608, mirage::ScalarType::int32, 2,
       {4096, 12, 0, 0}, {1, 4096, 0, 0}},
      {"w2_weight", 25'362'432, 12'582'912, mirage::ScalarType::fp8_e4m3, 2,
       {6144, 2048, 0, 0}, {2048, 1, 0, 0}},
      {"w2_weight_scale_inv", 37'945'344, 98'304, mirage::ScalarType::int32, 2,
       {6144, 4, 0, 0}, {1, 6144, 0, 0}}}};
  mirage::PackageKernelDescriptor package{
      glm::routed_expert_kernel_id, glm::routed_expert_target_sm,
      glm::routed_expert_quantization_id, 38'043'648, 20'480,
      views.data(), views.size(), 4096, 128};
  std::array<mirage::RuntimeTensorDescriptorV1, 3> inputs{{
      {"hidden", 12'288, mirage::ScalarType::bf16, 2,
       {1, 6144, 0, 0}, {6144, 1, 0, 0}},
      {"ids", 32, mirage::ScalarType::int32, 2, {1, 8, 0, 0}, {8, 1, 0, 0}},
      {"weights", 32, mirage::ScalarType::fp32, 2, {1, 8, 0, 0}, {8, 1, 0, 0}}}};
  mirage::RuntimeTensorDescriptorV1 output{
      "output", 12'288, mirage::ScalarType::bf16, 2,
      {1, 6144, 0, 0}, {6144, 1, 0, 0}};
  mirage::ResidentNodeDescriptorV1 node{
      "layer.77.routed", glm::routed_expert_kernel_id, "sm_121", 12'582'912, 256,
      inputs.data(), inputs.size(), &output, 1, nullptr, 0, nullptr, 0};
  mirage::RoutedDomainDescriptorV1 domain{77, 0, 256, 8};
  std::array<mirage::RoutedExpertBindingV1, 8> routes{};
  const void* input_pointers[3]{reinterpret_cast<void*>(0x100000),
                               reinterpret_cast<void*>(0x110000),
                               reinterpret_cast<void*>(0x110100)};
  void* output_pointers[1]{reinterpret_cast<void*>(0x120000)};
  mirage::RoutedExpertLaunchV1 launch{
      &node, &domain, routes.data(), routes.size(), input_pointers,
      output_pointers, nullptr, nullptr, reinterpret_cast<void*>(0x200000),
      12'582'912, 1, 1, 64, handle(300)};

  Fixture() {
    constexpr std::array<std::uint32_t, 8> ids{1, 7, 31, 64, 127, 200, 254, 255};
    for (std::size_t index = 0; index < ids.size(); ++index) {
      routes[index] = {
          77, ids[index], index, 1,
          reinterpret_cast<void*>(0x10000000UL + index * 0x4000000UL), 38'043'648};
    }
  }
};

void factory_owns_one_reusable_activation() {
  state = {};
  Fixture fixture;
  const auto& plugin = routed::routed_m1_plugin();
  auto owner = std::make_shared<ContextOwner>(activation_context);
  const std::weak_ptr<ContextOwner> lifetime = owner;
  auto input = std::make_shared<const routed::RoutedM1ActivationInput>(
      routed::RoutedM1ActivationInput{"/fixture/routed-a", activation_context, owner});
  const char* reason = "stale reason";
  require(plugin.validate_package(&fixture.package, &reason) && reason == nullptr,
          "production descriptor must accept the native Package contract");
  auto* instance = plugin.create(input.get(), &fixture.package, &reason);
  require(instance != nullptr && reason == nullptr,
          "production descriptor must activate the real Driver backend");
  require(state.loaded_root == "/fixture/routed-a" && state.module_count == 3 &&
              state.function_loads == 5 && state.current == other_context &&
              state.stack_size == 0,
          "activation must consume its explicit bundle and restore caller context");
  input.reset();
  owner.reset();
  require(!lifetime.expired(), "backend must retain its external context owner");
  require(plugin.validate_node(instance, &fixture.node, &fixture.domain, &reason),
          "the frozen Oracle layer must not restrict production layer/domain IDs");
  const auto reads = state.file_reads;
  state.current = activation_context;
  for (int run = 1; run <= 2; ++run) {
    require(plugin.launch(instance, &fixture.launch) ==
                static_cast<std::int32_t>(mirage::KernelStatusV1::success),
            "real factory instance must launch arbitrary valid route-ordered Blocks");
    require(state.launches == static_cast<std::size_t>(26 * run) &&
                state.file_reads == reads && state.module_count == 3 &&
                state.function_loads == 5,
            "cold/warm launch must reuse the single activation without loading");
  }
  state.current = other_context;
  plugin.destroy(instance);
  require(lifetime.expired() && state.context_releases == 1 &&
              state.unloads == 3 && state.current == other_context &&
              state.stack_size == 0,
          "destroy must release modules before the context and restore the caller");
}

void factory_rejects_missing_inputs_and_invalid_packages_before_loading() {
  state = {};
  Fixture fixture;
  const auto& plugin = routed::routed_m1_plugin();
  auto owner = std::make_shared<ContextOwner>(activation_context);
  const routed::RoutedM1ActivationInput valid{
      "/fixture/routed", activation_context, owner};
  const routed::RoutedM1ActivationInput no_path{"", activation_context, owner};
  const routed::RoutedM1ActivationInput no_context{"/fixture/routed", nullptr, owner};
  const routed::RoutedM1ActivationInput no_owner{
      "/fixture/routed", activation_context, {}};
  // A non-null alias of an empty shared_ptr does not retain a CUDA context.
  const routed::RoutedM1ActivationInput borrowed_only{
      "/fixture/routed", activation_context,
      std::shared_ptr<const void>(std::shared_ptr<const void>{}, activation_context)};
  const char* reason = nullptr;
  for (const auto* input : {&valid, &no_path, &no_context, &no_owner, &borrowed_only}) {
    auto package = fixture.package;
    package.slot_bytes -= 4096;
    require(!plugin.validate_package(&package, &reason) && reason != nullptr &&
                plugin.create(input, &package, &reason) == nullptr,
            "an incompatible Package must fail before activation input is consumed");
  }
  require(plugin.create(&valid, nullptr, &reason) == nullptr && reason != nullptr,
          "missing Package descriptor must fail closed");
  require(plugin.create(nullptr, &fixture.package, &reason) == nullptr &&
              std::string_view(reason) == "missing routed AOT activation input",
          "missing private activation input needs a stable reason");
  for (const auto* input : {&no_path, &no_context, &no_owner, &borrowed_only}) {
    require(plugin.create(input, &fixture.package, &reason) == nullptr && reason != nullptr,
            "incomplete activation input must be rejected");
    require(plugin.create(input, &fixture.package, nullptr) == nullptr,
            "reason output is optional on failed activation");
  }
  plugin.destroy(nullptr);
  require(state.module_count == 0 && state.file_reads == 0 && state.stack_size == 0 &&
              state.current == other_context,
          "descriptor/input rejection must not open files or enter CUDA");
}

void factory_contains_external_failures_and_cleans_partial_activation() {
  Fixture fixture;
  const auto& plugin = routed::routed_m1_plugin();
  for (int failure = 1; failure <= 3; ++failure) {
    state = {};
    auto owner = std::make_shared<ContextOwner>(activation_context);
    const routed::RoutedM1ActivationInput input{
        "/fixture/routed", activation_context, owner};
    state.file_failure = failure;
    const char* reason = nullptr;
    require(plugin.create(&input, &fixture.package, &reason) == nullptr && reason != nullptr,
            "file errors, bad_alloc and non-standard exceptions must not cross the ABI");
    const auto* saved_reason = reason;
    require(std::string_view(reason) == (failure == 3 ?
                "routed AOT activation allocation failed" :
                "routed AOT Driver activation failed"),
            "activation failure reason must be stable and independent of exception storage");
    state.file_failure = 0;
    auto* instance = plugin.create(&input, &fixture.package, &reason);
    require(instance != nullptr && reason == nullptr,
            "a failed instance must not poison the next explicit activation");
    plugin.destroy(instance);
    require(std::string_view(saved_reason).starts_with("routed AOT ") &&
                state.unloads == state.module_count && state.current == other_context &&
                state.stack_size == 0,
            "saved failure reasons and caller context must survive another activation");
  }
  for (std::size_t failure = 1; failure <= 5; ++failure) {
    state = {};
    auto owner = std::make_shared<ContextOwner>(activation_context);
    const routed::RoutedM1ActivationInput input{
        "/fixture/routed", activation_context, owner};
    state.fail_function_load_at = failure;
    const char* reason = nullptr;
    require(plugin.create(&input, &fixture.package, &reason) == nullptr && reason != nullptr,
            "any projection/glue function-load failure must reject activation");
    require(state.unloads == state.module_count && state.current == other_context &&
                state.stack_size == 0,
            "failed activation must release real partial Driver owners before restoring context");
  }
}

void context_entry_and_restore_fail_closed() {
  state = {};
  Fixture fixture;
  const auto& plugin = routed::routed_m1_plugin();
  auto owner = std::make_shared<ContextOwner>(activation_context);
  const routed::RoutedM1ActivationInput input{
      "/fixture/routed", activation_context, owner};
  const char* reason = nullptr;
  state.fail_push = true;
  require(plugin.create(&input, &fixture.package, &reason) == nullptr &&
              std::string_view(reason) == "cannot enter routed AOT CUDA context" &&
              state.module_count == 0 && state.file_reads == 0 &&
              state.current == other_context && state.stack_size == 0,
          "failed context entry must not activate under the caller's context");
  state.fail_push = false;
  state.pop_failures = 1;
  require(plugin.create(&input, &fixture.package, &reason) == nullptr &&
              std::string_view(reason) == "cannot restore routed AOT CUDA context" &&
              state.unloads == state.module_count && state.current == other_context &&
              state.stack_size == 0,
          "failed context restore must reject the backend and unwind its modules");
}

void activations_do_not_share_a_bundle_or_context_selector() {
  state = {};
  Fixture fixture;
  const auto& plugin = routed::routed_m1_plugin();
  const auto second_context = handle(400);
  auto owner_a = std::make_shared<ContextOwner>(activation_context);
  auto owner_b = std::make_shared<ContextOwner>(second_context);
  const std::weak_ptr<ContextOwner> lifetime_a = owner_a, lifetime_b = owner_b;
  auto input_a = std::make_shared<const routed::RoutedM1ActivationInput>(
      routed::RoutedM1ActivationInput{"/fixture/a", activation_context, owner_a});
  auto input_b = std::make_shared<const routed::RoutedM1ActivationInput>(
      routed::RoutedM1ActivationInput{"/fixture/b", second_context, owner_b});
  auto* a = plugin.create(input_a.get(), &fixture.package, nullptr);
  require(a != nullptr && state.loaded_root == "/fixture/a", "first explicit bundle must activate");
  auto* b = plugin.create(input_b.get(), &fixture.package, nullptr);
  require(b != nullptr && state.loaded_root == "/fixture/b", "second explicit bundle must activate");
  input_a.reset();
  input_b.reset();
  owner_a.reset();
  owner_b.reset();
  const auto reads = state.file_reads;
  state.current = activation_context;
  require(plugin.launch(a, &fixture.launch) ==
              static_cast<std::int32_t>(mirage::KernelStatusV1::success),
          "a later activation must not replace the first instance's context or functions");
  require(plugin.launch(b, &fixture.launch) ==
              static_cast<std::int32_t>(mirage::KernelStatusV1::launch_failure) &&
              state.current == activation_context && state.stack_size == 0,
          "launch must reject a foreign context without entering or retaining it");
  state.current = other_context;
  plugin.destroy(a);
  require(lifetime_a.expired() && !lifetime_b.expired() && state.unloads == 3,
          "destroying one activation must not release another context owner");
  state.current = second_context;
  require(plugin.launch(b, &fixture.launch) ==
              static_cast<std::int32_t>(mirage::KernelStatusV1::success) &&
              state.file_reads == reads && state.launches == 52 &&
              state.module_count == 6 && state.function_loads == 10,
          "second activation must remain reusable after the first is destroyed");
  state.current = other_context;
  plugin.destroy(b);
  require(lifetime_b.expired() && state.unloads == 6 && state.context_releases == 2 &&
              state.current == other_context && state.stack_size == 0,
          "independent backend destruction must close all resource lifetimes");
}

void production_launch_rejects_context_before_dispatch() {
  state = {};
  Fixture fixture;
  const auto& plugin = routed::routed_m1_plugin();
  auto owner = std::make_shared<ContextOwner>(activation_context);
  const routed::RoutedM1ActivationInput input{
      "/fixture/routed", activation_context, owner};
  auto* instance = plugin.create(&input, &fixture.package, nullptr);
  require(instance != nullptr, "context gate test must activate the real backend");
  const auto reads = state.file_reads;
  auto invalid_launch = fixture.launch;
  invalid_launch.workspace_bytes = 0;
  for (const auto current : {CUcontext{}, other_context, activation_context}) {
    for (const bool query_fails : {false, true}) {
      state.current = current;
      state.fail_context_get = query_fails;
      const bool valid_context = current == activation_context && !query_fails;
      // The production boundary checks context before dispatching even an
      // invalid payload; it must not rely on the first numerical primitive.
      const auto expected = valid_context ? mirage::KernelStatusV1::invalid_launch
                                         : mirage::KernelStatusV1::launch_failure;
      require(plugin.launch(instance, &invalid_launch) == static_cast<std::int32_t>(expected),
              "production context rejection must precede launch payload dispatch");
      if (!valid_context) {
        require(plugin.launch(instance, &fixture.launch) ==
                    static_cast<std::int32_t>(mirage::KernelStatusV1::launch_failure),
                "missing/foreign/unqueryable context must reject valid native work");
      }
      require(state.launches == 0 && state.current == current && state.stack_size == 0 &&
                  state.file_reads == reads && state.function_loads == 5 && state.module_count == 3,
              "rejected launch must not enqueue, load, or migrate contexts");
    }
  }
  state.current = activation_context;
  state.fail_context_get = false;
  require(plugin.launch(nullptr, &fixture.launch) ==
              static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch) &&
              plugin.launch(instance, nullptr) ==
              static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch),
          "empty launch/activation pointers must fail without dereferencing");
  require(plugin.launch(instance, &fixture.launch) ==
              static_cast<std::int32_t>(mirage::KernelStatusV1::success) && state.launches == 26,
          "a context rejection must not poison the activation or change its 26-launch math");
  state.current = other_context;
  plugin.destroy(instance);
  require(state.unloads == 3 && state.current == other_context && state.stack_size == 0,
          "context-rejected activation must still destroy safely");
}

}  // namespace

// Only external CUDA and receipt file-I/O are faked. The production Plugin
// adapter, Package/node validation, factory, backend, executor and Driver owners
// (including both projection children) are all linked unchanged.
CUresult cuInit(unsigned) { return CUDA_SUCCESS; }
CUresult cuGetErrorName(CUresult, const char** output) {
  *output = "FAKE_FAILURE";
  return CUDA_SUCCESS;
}
CUresult cuGetErrorString(CUresult result, const char** output) {
  return cuGetErrorName(result, output);
}
CUresult cuCtxGetCurrent(CUcontext* output) {
  if (state.fail_context_get) return 1;
  *output = state.current;
  return CUDA_SUCCESS;
}
CUresult cuCtxPushCurrent(CUcontext context) {
  if (state.fail_push) return 1;
  state.stack[state.stack_size++] = state.current;
  state.current = context;
  return CUDA_SUCCESS;
}
CUresult cuCtxPopCurrent(CUcontext* output) {
  if (state.pop_failures != 0) {
    --state.pop_failures;
    return 1;
  }
  require(state.stack_size != 0, "CUDA context stack underflow");
  *output = state.current;
  state.current = state.stack[--state.stack_size];
  return CUDA_SUCCESS;
}
CUresult cuCtxGetDevice(CUdevice* output) { *output = 0; return CUDA_SUCCESS; }
CUresult cuDeviceGetAttribute(int* output, int attribute, CUdevice) {
  *output = attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ? 12 :
      attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR ? 1 : 48;
  return CUDA_SUCCESS;
}
CUresult cuDriverGetVersion(int* output) { *output = 13000; return CUDA_SUCCESS; }
CUresult cuModuleLoadData(CUmodule* output, const void*) {
  *output = handle(state.module_count);
  state.modules[state.module_count++] = {state.current, true};
  return CUDA_SUCCESS;
}
CUresult cuModuleUnload(CUmodule module) {
  auto& entry = state.modules[index_of(module)];
  require(entry.live && entry.context == state.current,
          "modules must unload once in their activation context");
  entry.live = false;
  ++state.unloads;
  return CUDA_SUCCESS;
}
CUresult cuModuleGetFunction(CUfunction* output, CUmodule module, const char*) {
  *output = handle(state.function_count);
  state.functions[state.function_count++] = {module, false};
  return CUDA_SUCCESS;
}
CUresult cuFuncLoad(CUfunction function) {
  if (++state.function_loads == state.fail_function_load_at) return 1;
  state.functions[index_of(function)].loaded = true;
  return CUDA_SUCCESS;
}
CUresult cuFuncSetAttribute(CUfunction, int, int) { return CUDA_SUCCESS; }
CUresult cuTensorMapEncodeTiled(CUtensorMap*, CUtensorMapDataType, unsigned,
                               void*, const std::uint64_t*, const std::uint64_t*,
                               const std::uint32_t*, const std::uint32_t*, int,
                               CUtensorMapSwizzle, int, int) {
  return CUDA_SUCCESS;
}
CUresult cuLaunchKernelEx(const CUlaunchConfig*, CUfunction function,
                         void**, void**) {
  const auto& entry = state.functions[index_of(function)];
  const auto& module = state.modules[index_of(entry.module)];
  if (!entry.loaded || !module.live || module.context != state.current) return 1;
  ++state.launches;
  return CUDA_SUCCESS;
}
CUresult cuLaunchKernel(CUfunction function, unsigned, unsigned, unsigned,
                        unsigned, unsigned, unsigned, unsigned, CUstream,
                        void** args, void** extra) {
  return cuLaunchKernelEx(nullptr, function, args, extra);
}

namespace mirage::backends::deepgemm_aot {

// Execution-only file seam. No offline validator is linked into this fixture.
BundleReceipt load_and_validate_execution_bundle(const std::filesystem::path& root) {
  ++state.file_reads;
  const bool w13 = root.filename() == "w13";
  BundleReceipt receipt;
  receipt.bundle_root = root;
  receipt.operation = {w13 ? ProjectionKind::w13 : ProjectionKind::w2,
                       1, w13 ? 4096U : 6144U, w13 ? 6144U : 2048U,
                       w13 ? 4096U : 6144U, 1, w13 ? 6144U : 2048U, 128, 128};
  receipt.target = {"sm_120f", "sm_120", false, 12, 1, 48, 100};
  receipt.toolchain.online_minimum_driver_version = 13000;
  receipt.kernel.symbol = root.filename().string();
  receipt.kernel.launch_recipe_sha256 = receipt.kernel.symbol;
  receipt.kernel.launch = {1, 1, 1, 128, 1, 1, 0, 1, 1, 1, false};
  receipt.expert_block.bytes = 38'043'648;
  receipt.expert_block.weight.offset = w13 ? 0 : 25'362'432;
  receipt.expert_block.weight.bytes = w13 ? 25'165'824 : 12'582'912;
  receipt.expert_block.scale.offset = w13 ? 25'165'824 : 37'945'344;
  receipt.expert_block.scale.bytes = w13 ? 196'608 : 98'304;
  receipt.tma.resize(5);
  for (auto& recipe : receipt.tma) {
    recipe.dtype = "UINT8";
    recipe.swizzle = "none";
  }
  return receipt;
}
std::vector<std::byte> read_verified_artifact(const BundleReceipt&,
                                            std::string_view) {
  ++state.file_reads;
  return {std::byte{0}};
}

namespace routed {

RoutedM1Receipt load_and_validate_routed_execution_receipt(const std::filesystem::path& root) {
  ++state.file_reads;
  if (state.file_failure == 1) throw RoutedReceiptError("simulated file failure");
  if (state.file_failure == 2) throw 7;
  if (state.file_failure == 3) throw std::bad_alloc();
  state.loaded_root = root;
  RoutedM1Receipt receipt;
  receipt.bundle_root = root;
  receipt.w13 = {root / "w13", "", "w13"};
  receipt.w2 = {root / "w2", "", "w2"};
  receipt.target = {"sm_120f", "sm_120", false, 12, 1, 48};
  receipt.toolchain.online_minimum_driver_version = 13000;
  receipt.oracle.layer_id = 3;
  for (std::uint32_t index = 0; index < 8; ++index) receipt.oracle.expert_ids[index] = index;
  for (const auto* symbol : {"quantize", "swiglu", "reduce"}) {
    receipt.glue_kernels.push_back({symbol, symbol, {1, 1, 1}, {256, 1, 1}, 0});
  }
  return receipt;
}
std::vector<std::byte> read_verified_routed_artifact(const RoutedM1Receipt&,
                                                   std::string_view) {
  ++state.file_reads;
  return {std::byte{0}};
}

}  // namespace routed
}  // namespace mirage::backends::deepgemm_aot

int main() {
  factory_owns_one_reusable_activation();
  factory_rejects_missing_inputs_and_invalid_packages_before_loading();
  factory_contains_external_failures_and_cleans_partial_activation();
  context_entry_and_restore_fail_closed();
  activations_do_not_share_a_bundle_or_context_selector();
  production_launch_rejects_context_before_dispatch();
  std::cout << "DeepGEMM routed Driver factory tests passed\n";
}
