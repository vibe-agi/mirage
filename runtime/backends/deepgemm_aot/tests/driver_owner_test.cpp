#include "mirage/backends/deepgemm_aot/driver_bundle.hpp"
#include "mirage/backends/deepgemm_aot/routed/driver_routed_bundle.hpp"

#include <cuda.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <type_traits>

namespace dg = mirage::backends::deepgemm_aot;
namespace routed = dg::routed;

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
  CUcontext current{activation_context};
  std::array<CUcontext, 8> stack{};
  std::size_t stack_size{};
  std::array<Module, 16> modules{};
  std::array<Function, 32> functions{};
  std::size_t module_count{}, function_count{}, loaded_functions{};
  std::size_t unloads{}, wrong_context_unloads{}, launches{}, file_reads{};
  std::size_t function_load_attempts{}, fail_function_load_at{};
  bool fail_context_get{}, fail_context_push{}, fail_launch{};
} state;

void require_clean() {
  require(state.unloads == state.module_count && state.wrong_context_unloads == 0,
          "each module must unload once in its activation context");
  require(state.stack_size == 0, "cleanup must balance the CUDA context stack");
}

void activation_loads_every_function() {
  state = {};
  auto bundle = routed::DriverRoutedM1Bundle::activate("/fixture/routed");
  require(state.loaded_functions == 5,
          "activation must load both projections and all three glue functions");
  const auto file_reads = state.file_reads;
  const auto module_count = state.module_count;
  require(bundle->quantize_hidden({0x1000, 12288, 0x10000, 6144,
                                   0x20000, 192, handle(300)}) ==
              mirage::KernelStatusV1::success,
          "the first glue launch must use an already-loaded function");
  require(state.loaded_functions == 5 && state.module_count == module_count &&
              state.file_reads == file_reads,
          "launch must not load functions/modules or read bundle files");
  bundle.reset();
  require_clean();
}

void projection_restores_callers_context() {
  state = {};
  auto bundle = dg::DriverKernelBundle::activate("/fixture/w13");
  state.current = other_context;
  bundle.reset();
  require_clean();
  require(state.current == other_context,
          "projection teardown must restore the caller's CUDA context");
}

void routed_restores_callers_context() {
  state = {};
  auto bundle = routed::DriverRoutedM1Bundle::activate("/fixture/routed");
  state.current = other_context;
  bundle.reset();
  require_clean();
  require(state.current == other_context,
          "routed teardown must restore context after unloading its children");
}

void failed_projection_activation_cleans_in_its_context() {
  state = {};
  state.fail_function_load_at = 1;
  bool rejected = false;
  try {
    static_cast<void>(dg::DriverKernelBundle::activate("/fixture/w13"));
  } catch (const dg::ReceiptError&) {
    rejected = true;
  }
  require(rejected, "function-load failure must reject projection activation");
  require_clean();
  require(state.current == other_context,
          "failed projection activation must restore the context at cleanup");
}

void failed_routed_activation_cleans_loaded_children() {
  for (std::size_t failure = 1; failure <= 5; ++failure) {
    state = {};
    state.fail_function_load_at = failure;
    bool rejected = false;
    try {
      static_cast<void>(routed::DriverRoutedM1Bundle::activate("/fixture/routed"));
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    require(rejected, "any function-load failure must reject routed activation");
    require_clean();
    require(state.current == other_context,
            "partial routed activation must restore the context at cleanup");
  }
}

void cleanup_handles_missing_or_unavailable_context() {
  for (const auto current : {activation_context, other_context, CUcontext{}}) {
    for (const bool get_fails : {false, true}) {
      for (const bool push_fails : {false, true}) {
        state = {};
        auto projection = dg::DriverKernelBundle::activate("/fixture/w2");
        auto bundle = routed::DriverRoutedM1Bundle::activate("/fixture/routed");
        state.current = current;
        state.fail_context_get = get_fails;
        state.fail_context_push = push_fails;
        projection.reset();
        bundle.reset();
        const bool cleanup_deferred =
            push_fails && (get_fails || current != activation_context);
        require(state.unloads == (cleanup_deferred ? 0U : 4U),
                "failed context push must defer unsafe module cleanup");
        require(state.wrong_context_unloads == 0 && state.current == current &&
                    state.stack_size == 0,
                "cleanup must not touch an unrelated context or unbalance it");
      }
    }
  }
}

void cold_and_warm_routed_launches_need_no_activation_work() {
  using namespace mirage;
  state = {};
  auto bundle = routed::DriverRoutedM1Bundle::activate("/fixture/routed");
  const auto file_reads = state.file_reads;
  const std::array<RuntimeTensorDescriptorV1, 3> inputs{{
      {"hidden", 12'288, ScalarType::bf16, 2, {1, 6144, 0, 0}, {6144, 1, 0, 0}},
      {"ids", 32, ScalarType::int32, 2, {1, 8, 0, 0}, {8, 1, 0, 0}},
      {"weights", 32, ScalarType::fp32, 2, {1, 8, 0, 0}, {8, 1, 0, 0}}}};
  const RuntimeTensorDescriptorV1 output{
      "output", 12'288, ScalarType::bf16, 2, {1, 6144, 0, 0}, {6144, 1, 0, 0}};
  const ResidentNodeDescriptorV1 node{
      "routed", "glm_moe_dsa.fp8_routed_expert.v1", "sm_121", 12'582'912, 256,
      inputs.data(), inputs.size(), &output, 1, nullptr, 0, nullptr, 0};
  const RoutedDomainDescriptorV1 domain{3, 0, 256, 8};
  std::array<RoutedExpertBindingV1, 8> routes{};
  for (std::uint32_t index = 0; index < routes.size(); ++index) {
    routes[index] = {3, index, index, 1,
                    reinterpret_cast<void*>(0x10000000UL + index * 0x4000000UL),
                    38'043'648};
  }
  const void* input_pointers[]{reinterpret_cast<void*>(0x100000),
                                reinterpret_cast<void*>(0x110000),
                                reinterpret_cast<void*>(0x110100)};
  void* output_pointers[]{reinterpret_cast<void*>(0x120000)};
  const RoutedExpertLaunchV1 launch{
      &node, &domain, routes.data(), routes.size(), input_pointers,
      output_pointers, nullptr, nullptr, reinterpret_cast<void*>(0x200000),
      115'200, 1, 1, 0, handle(300)};
  for (int repeat = 1; repeat <= 2; ++repeat) {
    require(bundle->launch(launch) == KernelStatusV1::success,
            "cold/warm routed launch must use the frozen functions");
    require(state.launches == static_cast<std::size_t>(26 * repeat) &&
                state.function_load_attempts == 5 && state.module_count == 3 &&
                state.file_reads == file_reads,
            "26-launch execution must not repeat any activation work");
  }
  state.fail_launch = true;
  require(bundle->launch(launch) == KernelStatusV1::launch_failure,
          "Driver failure must return a status from the routed callback");
  require(bundle->project({dg::ProjectionKind::w13, 0x10000000, 38'043'648,
                           0x100000, 6144, 0x110000, 192, 0x120000, 8192,
                           handle(300)}) == KernelStatusV1::launch_failure,
          "a throwing projection Driver failure must not escape the callback");
  state.fail_launch = false;
  state.current = other_context;
  require(bundle->launch(launch) == KernelStatusV1::launch_failure &&
              state.launches == 52,
          "launch must reject an unrelated context without switching it");
  bundle.reset();
  require_clean();
}

}  // namespace

// Only the external Driver and receipt file-I/O seams are faked. Both real
// Driver owners, their real child owners, executor and launch contract link in.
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
  if (state.fail_context_push) return 1;
  state.stack[state.stack_size++] = state.current;
  state.current = context;
  return CUDA_SUCCESS;
}
CUresult cuCtxPopCurrent(CUcontext* output) {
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
  if (entry.context != state.current || !entry.live) {
    ++state.wrong_context_unloads;
    return 1;
  }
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
  if (++state.function_load_attempts == state.fail_function_load_at) {
    state.current = other_context;
    return 1;
  }
  auto& entry = state.functions[index_of(function)];
  if (!entry.loaded) ++state.loaded_functions;
  entry.loaded = true;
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
  if (state.fail_launch || !entry.loaded || !module.live ||
      module.context != state.current) return 1;
  ++state.launches;
  return CUDA_SUCCESS;
}
CUresult cuLaunchKernel(CUfunction function, unsigned, unsigned, unsigned,
                        unsigned, unsigned, unsigned, unsigned, CUstream,
                        void** args, void** extra) {
  return cuLaunchKernelEx(nullptr, function, args, extra);
}

namespace mirage::backends::deepgemm_aot {

// Deliberately provide execution admission only: accidentally using the full
// offline validator in a Driver must fail this test's link, not read witnesses.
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
  RoutedM1Receipt receipt;
  receipt.bundle_root = root;
  receipt.w13 = {"/fixture/w13", "", "w13"};
  receipt.w2 = {"/fixture/w2", "", "w2"};
  receipt.target = {"sm_120f", "sm_120", false, 12, 1, 48};
  receipt.toolchain.online_minimum_driver_version = 13000;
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
  static_assert(std::is_nothrow_destructible_v<dg::DriverKernelBundle>);
  static_assert(std::is_nothrow_destructible_v<routed::DriverRoutedM1Bundle>);
  activation_loads_every_function();
  projection_restores_callers_context();
  routed_restores_callers_context();
  failed_projection_activation_cleans_in_its_context();
  failed_routed_activation_cleans_loaded_children();
  cleanup_handles_missing_or_unavailable_context();
  cold_and_warm_routed_launches_need_no_activation_work();
  std::cout << "DeepGEMM Driver owner tests passed\n";
}
