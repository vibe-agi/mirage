#include "mirage/backends/deepseek_v4_ffn/plugin.hpp"
#include "prefill_ffn.hpp"

#include "deepseek_v4_quant_hidden.hpp"
#include "deepseek_v4_gemm_up.hpp"
#include "deepseek_v4_quant_swiglu.hpp"
#include "deepseek_v4_gemm_down.hpp"
#include "deepseek_v4_glue.hpp"

#ifdef MIRAGE_V4_B12X_OWNER
#include "deepseek_v4_w4a16_m1_e128.h"
#include <cuda_runtime_api.h>
#endif
#ifdef MIRAGE_V4_B12X_TP
#include "deepseek_v4_w4a16_m1_e256_i1024_fused.h"
#include "deepseek_v4_w4a16_m1_e256_i1024_sum.h"
#include <cuda_runtime_api.h>
#endif

#include <cuda.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <string_view>
#include <vector>

extern "C" int mirage_deepseek_v4_variant_override();

#if defined(MIRAGE_V4_B12X_OWNER) || defined(MIRAGE_V4_B12X_TP)
extern "C" cudaError_t mirage_deepseek_v4_launch_owner_routes(
    const void*, const void*, std::uint32_t, void*, void*, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_launch_bf16_to_fp32(
    const void*, void*, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_launch_checked_routes(
    const void*, const void*, void*, void*, void*, cudaStream_t);
#endif

namespace mirage::backends::deepseek_v4_ffn {
namespace {
namespace e = embedded;

constexpr char kernel_id[] = "deepseek_v4.fp4_routed_expert.v1";
constexpr char quantization_id[] = "fp4-e2m1-ue8m0-a128-w32-v1";
constexpr std::size_t hidden = 4096, intermediate = 2048;
constexpr std::size_t experts = 256, top_k = 6;
constexpr std::size_t block_bytes = 13'369'344;
constexpr std::size_t workspace_bytes = 65'536;
constexpr std::array<std::size_t, 6> offsets{
    0, 4'194'304, 4'456'448, 8'650'752, 8'912'896, 13'107'200};
constexpr std::array<std::size_t, 6> lengths{
    4'194'304, 262'144, 4'194'304, 262'144, 4'194'304, 262'144};
static_assert(offsets.back() + lengths.back() == block_bytes);

bool reject(const char** reason, const char* text) noexcept {
  if (reason) *reason = text;
  return false;
}
bool same(const char* left, const char* right) noexcept {
  return left && right && std::strcmp(left, right) == 0;
}
bool tail(const std::int64_t* shape, const std::int64_t* strides,
          std::size_t first) noexcept {
  for (std::size_t i = first; i < 4; ++i)
    if (shape[i] || strides[i]) return false;
  return true;
}
template <class View>
bool matrix(const View& value, ScalarType dtype, std::size_t bytes,
            std::int64_t rows, std::int64_t columns) noexcept {
  return value.dtype == dtype && value.bytes == bytes && value.rank == 2 &&
         value.shape[0] == rows && value.shape[1] == columns &&
         value.element_strides[0] == columns && value.element_strides[1] == 1 &&
         tail(value.shape, value.element_strides, 2);
}
bool range(const void* pointer, std::size_t bytes,
           std::size_t alignment) noexcept {
  const auto address = reinterpret_cast<std::uintptr_t>(pointer);
  return address && bytes && alignment && address % alignment == 0 &&
         address <= std::numeric_limits<std::uintptr_t>::max() - bytes;
}
bool overlaps(const void* a, std::size_t a_bytes,
              const void* b, std::size_t b_bytes) noexcept {
  const auto left = reinterpret_cast<std::uintptr_t>(a);
  const auto right = reinterpret_cast<std::uintptr_t>(b);
  return left < right + b_bytes && right < left + a_bytes;
}
bool current_sm121(void* expected) noexcept {
  CUcontext context{};
  CUdevice device{};
  int major{}, minor{}, sms{};
  return expected && cuInit(0) == CUDA_SUCCESS &&
         cuCtxGetCurrent(&context) == CUDA_SUCCESS && context == expected &&
         cuCtxGetDevice(&device) == CUDA_SUCCESS &&
         cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                              device) == CUDA_SUCCESS &&
         cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                              device) == CUDA_SUCCESS &&
         cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                              device) == CUDA_SUCCESS &&
         major == 12 && minor == 1 && sms == 48;
}
// Launch-time check. The device attributes were pinned at create(); only the
// current context identity can change between launches, and the full
// cuInit/attribute probe cost ~1 ms per token in serial (non-graph) mode.
bool context_current(void* expected) noexcept {
  CUcontext context{};
  return expected && cuCtxGetCurrent(&context) == CUDA_SUCCESS &&
         context == expected;
}
struct CurrentContext final {
  CUcontext expected{};
  bool pushed{};
  explicit CurrentContext(void* opaque) noexcept
      : expected(static_cast<CUcontext>(opaque)) {
    CUcontext current{};
    pushed = cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected;
    if (pushed && cuCtxPushCurrent(expected) != CUDA_SUCCESS) std::terminate();
  }
  ~CurrentContext() noexcept {
    CUcontext popped{};
    if (pushed && (cuCtxPopCurrent(&popped) != CUDA_SUCCESS ||
                   popped != expected)) std::terminate();
  }
};

struct Workspace final {
  CUdeviceptr input_fp8{}, input_scale{}, gate{}, up{}, activation{};
  CUdeviceptr activation_fp8{}, activation_scale{}, expert_output{}, rank1{};
  explicit Workspace(void* raw) noexcept {
    const auto base = reinterpret_cast<CUdeviceptr>(raw);
    input_fp8 = base;
    input_scale = base + 4096;
    gate = base + 4352;
    up = base + 8448;
    activation = base + 12544;
    activation_fp8 = base + 16640;
    activation_scale = base + 18688;
    expert_output = base + 18944;
    rank1 = base + 27136;
  }
};
static_assert(27136 + hidden * sizeof(float) <= workspace_bytes);

#ifdef MIRAGE_V4_B12X_OWNER
struct FusedWorkspace final {
  void* ids{};
  void* weights{};
  void* intermediate{};
  void* output{};
  void* barrier_count{};
  void* barrier_epoch{};
  explicit FusedWorkspace(void* raw) noexcept {
    auto* base = static_cast<std::byte*>(raw);
    ids = base;
    weights = base + 32;
    intermediate = base + 256;
    output = base + 24'832;
    barrier_count = base + 33'024;
    barrier_epoch = base + 33'028;
  }
};
static_assert(33'032 <= workspace_bytes);
#endif

#ifdef MIRAGE_V4_B12X_TP
constexpr std::size_t tp_workspace_bytes = 2'430'008;
struct TpWorkspace final {
  void* fc{};
  void* activation{};
  void* output{};
  void* fc1_scratch{};
  void* fc2_scratch{};
  void* locks{};
  void* ids{};
  void* weights{};
  explicit TpWorkspace(CUdeviceptr raw) noexcept {
    auto* base = reinterpret_cast<std::byte*>(raw);
    fc = base;
    activation = base + 49'152;
    output = base + 61'440;
    fc1_scratch = base + 69'632;
    fc2_scratch = base + 856'064;
    locks = base + 2'428'928;
    ids = base + 2'429'952;
    weights = base + 2'429'984;
  }
};
static_assert(2'428'928 + 194 * sizeof(std::int32_t) <= 2'429'952);
static_assert(2'429'984 + 6 * sizeof(float) == tp_workspace_bytes);
#endif

bool load(CUmodule& module, CUfunction& function, const void* image,
          const char* symbol, int shared) noexcept {
  return cuModuleLoadData(&module, image) == CUDA_SUCCESS && module &&
         cuModuleGetFunction(&function, module, symbol) == CUDA_SUCCESS &&
         cuFuncSetAttribute(function,
                            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            shared) == CUDA_SUCCESS &&
         cuFuncLoad(function) == CUDA_SUCCESS;
}

struct Instance final {
  ActivationInput activation;
  // Let a forked shared FFN keep running beside the routed Experts; the FFN
  // combine joins it instead of every routed launch.
  bool shared_expert_overlap{
      std::getenv("MIRAGE_V4_SHARED_EXPERT_OVERLAP") != nullptr};
  std::array<CUmodule, 5> modules{};
  CUfunction quant{}, up{}, quant_activation{}, down{};
  CUfunction weighted{}, accumulate{}, add_fp32{};
#ifdef MIRAGE_V4_B12X_OWNER
  std::vector<FusedOwnerLayer> fused_layers;
  CUdeviceptr fused_unit_scales{};
  mirage_deepseek_v4_w4a16_m1_e128_Kernel_Module_t fused_module{};
#endif
#ifdef MIRAGE_V4_B12X_TP
  std::vector<PackedTpLayer> packed_tp_layers;
  CUdeviceptr packed_tp_workspace{};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Kernel_Module_t tp_fused_module{};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_Kernel_Module_t tp_sum_module{};
#endif
  explicit Instance(const ActivationInput& value) : activation(value) {}
  ~Instance() noexcept {
    const CurrentContext context(activation.expected_context);
#ifdef MIRAGE_V4_B12X_OWNER
    if (fused_module.module)
      mirage_deepseek_v4_w4a16_m1_e128_Kernel_Module_Unload(&fused_module);
    if (fused_unit_scales && cuMemFree(fused_unit_scales) != CUDA_SUCCESS)
      std::terminate();
#endif
#ifdef MIRAGE_V4_B12X_TP
    if (tp_sum_module.module)
      mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_Kernel_Module_Unload(
          &tp_sum_module);
    if (tp_fused_module.module)
      mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Kernel_Module_Unload(
          &tp_fused_module);
    if (packed_tp_workspace &&
        cuMemFree(packed_tp_workspace) != CUDA_SUCCESS)
      std::terminate();
#endif
    for (std::size_t i = modules.size(); i-- > 0;)
      if (modules[i] && cuModuleUnload(modules[i]) != CUDA_SUCCESS)
        std::terminate();
  }
#ifdef MIRAGE_V4_B12X_OWNER
  bool activate_fused() {
    if (!activation.fused_owner_layer_count) return true;
    if (!activation.fused_owner_layers || activation.fused_owner > 1 ||
        activation.fused_owner_layer_count > 43) return false;
    fused_layers.assign(activation.fused_owner_layers,
                        activation.fused_owner_layers +
                            activation.fused_owner_layer_count);
    for (const auto& layer : fused_layers)
      if (!range(layer.w13, 1'073'741'824, 16) ||
          !range(layer.w13_scale, 67'108'864, 16) ||
          !range(layer.w2, 536'870'912, 16) ||
          !range(layer.w2_scale, 33'554'432, 16)) return false;
    std::array<float, 128> unit{};
    unit.fill(1.0F);
    if (cuMemAlloc(&fused_unit_scales, sizeof(unit)) != CUDA_SUCCESS ||
        cuMemcpyHtoD(fused_unit_scales, unit.data(), sizeof(unit)) != CUDA_SUCCESS)
      return false;
    static_cast<void>(cudaGetLastError());
    mirage_deepseek_v4_w4a16_m1_e128_Kernel_Module_Load(&fused_module);
    return fused_module.module && cudaGetLastError() == cudaSuccess;
  }
  bool fused() const noexcept { return !fused_layers.empty(); }
#else
  bool activate_fused() const noexcept {
    return !activation.fused_owner_layers &&
           activation.fused_owner_layer_count == 0;
  }
  bool fused() const noexcept { return false; }
#endif
#ifdef MIRAGE_V4_B12X_TP
  bool activate_tp() {
    if (!activation.packed_tp_layer_count) return true;
    if (!activation.packed_tp_layers ||
        activation.packed_tp_layer_count > 43 ||
        activation.tensor_parallel_world != 2 ||
        activation.tensor_parallel_rank > 1)
      return false;
    packed_tp_layers.assign(
        activation.packed_tp_layers,
        activation.packed_tp_layers + activation.packed_tp_layer_count);
    for (const auto& layer : packed_tp_layers)
      if (!range(layer.w13, 1'073'741'824, 16) ||
          !range(layer.w13_scale, 67'108'864, 16) ||
          !range(layer.w13_global_scale, 1'024, 16) ||
          !range(layer.w2, 536'870'912, 16) ||
          !range(layer.w2_scale, 33'554'432, 16) ||
          !range(layer.w2_global_scale, 1'024, 16))
        return false;
    if (cuMemAlloc(&packed_tp_workspace, tp_workspace_bytes) != CUDA_SUCCESS ||
        cuMemsetD8(packed_tp_workspace, 0, tp_workspace_bytes) != CUDA_SUCCESS)
      return false;
    static_cast<void>(cudaGetLastError());
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Kernel_Module_Load(
        &tp_fused_module);
    mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_Kernel_Module_Load(
        &tp_sum_module);
    return tp_fused_module.module && tp_sum_module.module &&
           cudaGetLastError() == cudaSuccess;
  }
  bool tp_fused() const noexcept { return !packed_tp_layers.empty(); }
#else
  bool activate_tp() const noexcept {
    return !activation.packed_tp_layers && !activation.packed_tp_layer_count;
  }
  bool tp_fused() const noexcept { return false; }
#endif
};

// The shared FFN may still be running on its side stream; every routed launch
// joins it first so B12X never overlaps the shared kernels, unless
// MIRAGE_V4_SHARED_EXPERT_OVERLAP defers the join to the FFN combine. Both
// read the same FFN input and write disjoint buffers and scratch.
bool join_shared(const Instance& instance, void* stream) noexcept {
  const auto& hooks = instance.activation;
  const int variant = mirage_deepseek_v4_variant_override();
  const bool beside = variant < 0 ? instance.shared_expert_overlap
                                  : (variant & 4) != 0;
  return beside || !hooks.shared_join ||
         !hooks.shared_overlap_opaque ||
         hooks.shared_join(hooks.shared_overlap_opaque, stream);
}

bool validate_package(const PackageKernelDescriptor* package,
                      const char** reason) noexcept {
  if (reason) *reason = nullptr;
  if (!package || !same(package->kernel_id, kernel_id) ||
      !same(package->target_sm, "sm_121") ||
      !same(package->quantization_id, quantization_id) ||
      package->slot_bytes != block_bytes || package->block_alignment != 4096 ||
      package->workspace_bytes_per_token != workspace_bytes ||
      package->workspace_max_tokens != 1 || package->view_count != 6 ||
      !package->views)
    return reject(reason, "V4 FP4 Package contract differs");
  constexpr std::array<const char*, 6> roles{
      "w1_weight_fp4", "w1_scale_e8m0", "w2_weight_fp4",
      "w2_scale_e8m0", "w3_weight_fp4", "w3_scale_e8m0"};
  constexpr std::array<std::int64_t, 6> rows{
      2048, 2048, 4096, 4096, 2048, 2048};
  constexpr std::array<std::int64_t, 6> columns{
      4096, 128, 2048, 64, 4096, 128};
  for (std::size_t i = 0; i < roles.size(); ++i) {
    const auto& view = package->views[i];
    if (!same(view.role, roles[i]) || view.offset != offsets[i] ||
        !matrix(view, i % 2 ? ScalarType::uint8 : ScalarType::nvfp4_packed,
                lengths[i], rows[i], columns[i]))
      return reject(reason, "V4 FP4 Package view differs");
  }
  return true;
}

int layer_id(const ResidentNodeDescriptorV1& node) noexcept {
  if (!node.operation_id) return -1;
  const std::string_view value(node.operation_id);
  constexpr std::string_view prefix = "layer.", suffix = ".experts";
  if (!value.starts_with(prefix) || !value.ends_with(suffix)) return -1;
  const auto digits = value.substr(prefix.size(),
                                   value.size() - prefix.size() - suffix.size());
  int result{-1};
  const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), result);
  return parsed.ec == std::errc{} && parsed.ptr == digits.data() + digits.size() &&
                 result >= 0 && result < 43 ? result : -1;
}

bool validate_node(void*, const ResidentNodeDescriptorV1* node,
                   const RoutedDomainDescriptorV1* domain,
                   const char** reason) noexcept {
  if (reason) *reason = nullptr;
  if (!node || !domain || layer_id(*node) != static_cast<int>(domain->layer_id) ||
      !same(node->kernel_id, kernel_id) || !same(node->target_sm, "sm_121") ||
      node->workspace_bytes != workspace_bytes ||
      node->workspace_alignment != 256 || node->input_count != 3 ||
      !node->inputs || node->output_count != 1 || !node->outputs ||
      node->mutable_state_count || node->resident_operand_count ||
      domain->expert_id_start || domain->expert_count != experts ||
      domain->top_k != top_k ||
      !matrix(node->inputs[0], ScalarType::bf16, hidden * 2, 1, hidden) ||
      !matrix(node->inputs[1], ScalarType::int32, top_k * 4, 1, top_k) ||
      !matrix(node->inputs[2], ScalarType::fp32, top_k * 4, 1, top_k) ||
      !(matrix(node->outputs[0], ScalarType::fp32, hidden * 4, 1, hidden) ||
        matrix(node->outputs[0], ScalarType::bf16, hidden * 2, 1, hidden)))
    return reject(reason, "V4 routed node/domain differs");
  return true;
}
// Only the packed TP shard emits its partial in BF16; every FP32-accumulating
// path keeps the FP32 output contract.
bool bf16_partial(const ResidentNodeDescriptorV1& node) noexcept {
  return node.outputs[0].dtype == ScalarType::bf16;
}

void* create(const void* opaque, const PackageKernelDescriptor* package,
             const char** reason) noexcept {
  if (reason) *reason = nullptr;
  const auto* activation = static_cast<const ActivationInput*>(opaque);
  if (!activation || !activation->expected_context ||
      !activation->context_owner || !validate_package(package, reason) ||
      !current_sm121(activation->expected_context)) {
    if (reason && !*reason) *reason = "V4 activation context differs";
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(*activation);
    if (!load(instance->modules[0], instance->quant, e::quant_hidden_cubin,
              "act_quant_kernel__kernel", 8192) ||
        !load(instance->modules[1], instance->up, e::gemm_up_cubin,
              "fp4_gemm_kernel__kernel", 17360) ||
        !load(instance->modules[2], instance->quant_activation,
              e::quant_swiglu_cubin, "act_quant_kernel__kernel", 8192) ||
        !load(instance->modules[3], instance->down, e::gemm_down_cubin,
              "fp4_gemm_kernel__kernel", 17360) ||
        cuModuleLoadData(&instance->modules[4], e::glue_cubin) != CUDA_SUCCESS ||
        !instance->modules[4] ||
        cuModuleGetFunction(&instance->weighted, instance->modules[4],
                            "deepseek_v4_weighted_swiglu_device") != CUDA_SUCCESS ||
        cuModuleGetFunction(&instance->accumulate, instance->modules[4],
                            "deepseek_v4_accumulate_route") != CUDA_SUCCESS ||
        cuModuleGetFunction(&instance->add_fp32, instance->modules[4],
                            "deepseek_v4_add_fp32_partial") != CUDA_SUCCESS ||
        cuFuncLoad(instance->weighted) != CUDA_SUCCESS ||
        cuFuncLoad(instance->accumulate) != CUDA_SUCCESS ||
        cuFuncLoad(instance->add_fp32) != CUDA_SUCCESS ||
        !instance->activate_fused() || !instance->activate_tp()) {
      reject(reason, "V4 AOT routed function preload failed");
      return nullptr;
    }
    return instance.release();
  } catch (...) {
    reject(reason, "V4 routed activation exception");
    return nullptr;
  }
}
void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }

bool quantize(Instance& instance, Workspace& work, CUdeviceptr hidden_input,
              CUstream stream) noexcept {
  int rows = 1;
  std::array<void*, 4> args{&work.input_scale, &hidden_input,
                            &work.input_fp8, &rows};
  return cuLaunchKernel(instance.quant, 1, 32, 1, 128, 1, 1, 8192,
                        stream, args.data(), nullptr) == CUDA_SUCCESS;
}

bool route(Instance& instance, Workspace& work, CUdeviceptr block,
           CUdeviceptr weights, int slot, CUdeviceptr accumulator,
           CUstream stream) noexcept {
  CUdeviceptr w1 = block + offsets[0], s1 = block + offsets[1];
  CUdeviceptr w2 = block + offsets[2], s2 = block + offsets[3];
  CUdeviceptr w3 = block + offsets[4], s3 = block + offsets[5];
  int rows = 1;
  std::array<void*, 6> gate_args{&work.input_fp8, &w1, &work.gate,
                                 &work.input_scale, &s1, &rows};
  std::array<void*, 6> up_args{&work.input_fp8, &w3, &work.up,
                               &work.input_scale, &s3, &rows};
  std::array<void*, 5> weighted_args{&work.gate, &work.up, &weights,
                                     &slot, &work.activation};
  std::array<void*, 4> quant_args{&work.activation_scale, &work.activation,
                                  &work.activation_fp8, &rows};
  std::array<void*, 6> down_args{&work.activation_fp8, &w2,
                                 &work.expert_output,
                                 &work.activation_scale, &s2, &rows};
  std::array<void*, 2> add_args{&work.expert_output, &accumulator};
  return cuLaunchKernel(instance.up, 16, 1, 1, 128, 1, 1, 17360,
                        stream, gate_args.data(), nullptr) == CUDA_SUCCESS &&
         cuLaunchKernel(instance.up, 16, 1, 1, 128, 1, 1, 17360,
                        stream, up_args.data(), nullptr) == CUDA_SUCCESS &&
         cuLaunchKernel(instance.weighted, 8, 1, 1, 256, 1, 1, 0,
                        stream, weighted_args.data(), nullptr) == CUDA_SUCCESS &&
         cuLaunchKernel(instance.quant_activation, 1, 16, 1, 128, 1, 1, 8192,
                        stream, quant_args.data(), nullptr) == CUDA_SUCCESS &&
         cuLaunchKernel(instance.down, 32, 1, 1, 128, 1, 1, 17360,
                        stream, down_args.data(), nullptr) == CUDA_SUCCESS &&
         cuLaunchKernel(instance.accumulate, 16, 1, 1, 256, 1, 1, 0,
                        stream, add_args.data(), nullptr) == CUDA_SUCCESS;
}

bool valid_binding(const RoutedExpertBindingV1& binding,
                   std::uint32_t layer) noexcept {
  return binding.layer_id == layer && binding.expert_id < experts &&
         binding.expected_generation && binding.device_block &&
         binding.block_bytes == block_bytes &&
         range(binding.device_block, binding.block_bytes, 4096);
}

std::int32_t launch(void* opaque, const RoutedExpertLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto incompatible = static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto* instance = static_cast<Instance*>(opaque);
  if (!instance || !request || !request->descriptor || !request->domain ||
      !request->routes || !request->inputs || !request->outputs ||
      request->route_count != top_k || request->tokens != 1 ||
      request->workspace_bytes != workspace_bytes ||
      !range(request->workspace, workspace_bytes, 256) ||
      reinterpret_cast<std::uintptr_t>(request->stream) <= 2)
    return invalid;
  if (!validate_node(instance, request->descriptor, request->domain, nullptr) ||
      bf16_partial(*request->descriptor))
    return incompatible;
  const std::array<const void*, 5> fixed{
      request->inputs[0], request->inputs[1], request->inputs[2],
      request->outputs[0], request->workspace};
  const std::array<std::size_t, 5> sizes{
      hidden * 2, top_k * 4, top_k * 4, hidden * 4, workspace_bytes};
  const std::array<std::size_t, 5> alignments{16, 4, 4, 16, 256};
  for (std::size_t i = 0; i < fixed.size(); ++i) {
    if (!range(fixed[i], sizes[i], alignments[i])) return invalid;
    for (std::size_t prior = 0; prior < i; ++prior)
      if (overlaps(fixed[i], sizes[i], fixed[prior], sizes[prior]))
        return invalid;
  }
  for (std::size_t i = 0; i < top_k; ++i) {
    const auto& binding = request->routes[i];
    if (!valid_binding(binding, request->domain->layer_id)) return invalid;
    for (std::size_t prior = 0; prior < i; ++prior) {
      const auto& previous = request->routes[prior];
      if (binding.expert_id == previous.expert_id ||
          binding.page_index == previous.page_index ||
          overlaps(binding.device_block, binding.block_bytes,
                   previous.device_block, previous.block_bytes)) return invalid;
    }
    for (std::size_t item = 0; item < fixed.size(); ++item)
      if (overlaps(binding.device_block, binding.block_bytes,
                   fixed[item], sizes[item])) return invalid;
  }
  if (!context_current(instance->activation.expected_context)) return failure;
  const auto stream = static_cast<CUstream>(request->stream);
  Workspace work(request->workspace);
  auto output = reinterpret_cast<CUdeviceptr>(request->outputs[0]);
  if (!join_shared(*instance, request->stream)) return failure;
  if (cuMemsetD8Async(output, 0, hidden * 4, stream) != CUDA_SUCCESS ||
      cuMemsetD8Async(work.rank1, 0, hidden * 4, stream) != CUDA_SUCCESS ||
      !quantize(*instance, work,
                reinterpret_cast<CUdeviceptr>(request->inputs[0]), stream))
    return failure;
  std::array<std::size_t, top_k> order{0, 1, 2, 3, 4, 5};
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return request->routes[a].expert_id < request->routes[b].expert_id;
  });
  const auto weights = reinterpret_cast<CUdeviceptr>(request->inputs[2]);
  for (auto ordinal : order) {
    const auto& binding = request->routes[ordinal];
    auto partial = binding.expert_id < 128 ? output : work.rank1;
    if (!route(*instance, work,
               reinterpret_cast<CUdeviceptr>(binding.device_block), weights,
               static_cast<int>(ordinal), partial, stream))
      return failure;
  }
  std::array<void*, 2> add_args{&work.rank1, &output};
  return cuLaunchKernel(instance->add_fp32, 16, 1, 1, 256, 1, 1, 0,
                        stream, add_args.data(), nullptr) == CUDA_SUCCESS
             ? 0 : failure;
}

#ifdef MIRAGE_V4_B12X_OWNER
KernelStatusV1 launch_fused_owner(Instance& instance,
                                  const OwnerSubsetLaunch& request) noexcept {
  const auto stream = reinterpret_cast<cudaStream_t>(request.stream);
  auto partial = reinterpret_cast<CUdeviceptr>(request.partial);
  if (cuMemsetD8Async(partial, 0, hidden * sizeof(float),
                      reinterpret_cast<CUstream>(request.stream)) != CUDA_SUCCESS)
    return KernelStatusV1::launch_failure;
  if (!request.route_count) return KernelStatusV1::success;

  FusedWorkspace workspace(request.workspace);
  if (mirage_deepseek_v4_launch_owner_routes(
          request.route_ids, request.route_weights, request.owner,
          workspace.ids, workspace.weights, stream) != cudaSuccess ||
      cudaMemsetAsync(workspace.barrier_count, 0, sizeof(std::int32_t), stream) !=
          cudaSuccess ||
      cudaMemsetAsync(workspace.barrier_epoch, 0, sizeof(std::int32_t), stream) !=
          cudaSuccess)
    return KernelStatusV1::launch_failure;

  const auto layer = request.domain->layer_id;
  if (layer >= instance.fused_layers.size())
    return KernelStatusV1::incompatible_descriptor;
  const auto& weights = instance.fused_layers[layer];
  mirage_deepseek_v4_w4a16_m1_e128_Tensor_barrier_count_t barrier_count{
      workspace.barrier_count};
  mirage_deepseek_v4_w4a16_m1_e128_Tensor_barrier_epoch_t barrier_epoch{
      workspace.barrier_epoch};
  const auto unit = reinterpret_cast<void*>(instance.fused_unit_scales);
  if (cute_dsl_mirage_deepseek_v4_w4a16_m1_e128_wrapper(
          &instance.fused_module, const_cast<void*>(request.hidden),
          const_cast<void*>(weights.w13), const_cast<void*>(weights.w13_scale),
          unit, unit, unit, workspace.intermediate,
          const_cast<void*>(weights.w2), const_cast<void*>(weights.w2_scale),
          unit, workspace.ids, workspace.weights, workspace.output,
          &barrier_count, &barrier_epoch, 1, 48, stream) != 0 ||
      mirage_deepseek_v4_launch_bf16_to_fp32(
          workspace.output, request.partial, stream) != cudaSuccess)
    return KernelStatusV1::launch_failure;
  return KernelStatusV1::success;
}
#endif
}  // namespace

KernelStatusV1 launch_owner_subset(void* opaque,
                                    const OwnerSubsetLaunch& request) noexcept {
  auto* instance = static_cast<Instance*>(opaque);
  const bool fused = instance && instance->fused();
  if (!instance || !request.descriptor || !request.domain ||
      !validate_node(instance, request.descriptor, request.domain, nullptr) ||
      bf16_partial(*request.descriptor) ||
      request.owner > 1 || request.route_count > top_k ||
      (fused && request.owner != instance->activation.fused_owner) ||
      (request.route_count && ((!fused && !request.routes) || !request.ordinals ||
                               !request.expected_expert_ids)) ||
      request.workspace_bytes != workspace_bytes ||
      !range(request.hidden, hidden * 2, 16) ||
      (fused && !range(request.route_ids, top_k * 4, 4)) ||
      !range(request.route_weights, top_k * 4, 4) ||
      !range(request.partial, hidden * 4, 16) ||
      !range(request.workspace, workspace_bytes, 256) ||
      reinterpret_cast<std::uintptr_t>(request.stream) <= 2)
    return KernelStatusV1::invalid_launch;
  const std::array<const void*, 4> fixed{
      request.hidden, request.route_weights, request.partial, request.workspace};
  const std::array<std::size_t, 4> sizes{
      hidden * 2, top_k * 4, hidden * 4, workspace_bytes};
  for (std::size_t i = 0; i < fixed.size(); ++i)
    for (std::size_t prior = 0; prior < i; ++prior)
      if (overlaps(fixed[i], sizes[i], fixed[prior], sizes[prior]))
        return KernelStatusV1::invalid_launch;
  for (std::size_t i = 0; i < request.route_count; ++i) {
    const auto ordinal = request.ordinals[i];
    if (ordinal >= top_k || (i && ordinal <= request.ordinals[i - 1]) ||
        request.expected_expert_ids[i] >= experts ||
        request.expected_expert_ids[i] / 128 != request.owner)
      return KernelStatusV1::invalid_launch;
    if (fused) continue;
    const auto& binding = request.routes[i];
    if (!valid_binding(binding, request.domain->layer_id) ||
        binding.expert_id != request.expected_expert_ids[i])
      return KernelStatusV1::invalid_launch;
    for (std::size_t prior = 0; prior < i; ++prior)
      if (binding.expert_id == request.routes[prior].expert_id ||
          binding.page_index == request.routes[prior].page_index ||
          overlaps(binding.device_block, binding.block_bytes,
                   request.routes[prior].device_block,
                   request.routes[prior].block_bytes))
        return KernelStatusV1::invalid_launch;
    for (std::size_t index = 0; index < fixed.size(); ++index)
      if (overlaps(binding.device_block, binding.block_bytes,
                   fixed[index], sizes[index]))
        return KernelStatusV1::invalid_launch;
  }
  if (!context_current(instance->activation.expected_context) ||
      !join_shared(*instance, request.stream))
    return KernelStatusV1::launch_failure;
#ifdef MIRAGE_V4_B12X_OWNER
  if (fused) return launch_fused_owner(*instance, request);
#endif
  auto stream = static_cast<CUstream>(request.stream);
  auto partial = reinterpret_cast<CUdeviceptr>(request.partial);
  if (cuMemsetD8Async(partial, 0, hidden * 4, stream) != CUDA_SUCCESS)
    return KernelStatusV1::launch_failure;
  if (!request.route_count) return KernelStatusV1::success;
  Workspace work(request.workspace);
  if (!quantize(*instance, work,
                reinterpret_cast<CUdeviceptr>(request.hidden), stream))
    return KernelStatusV1::launch_failure;
  std::array<std::size_t, top_k> order{};
  for (std::size_t i = 0; i < request.route_count; ++i) order[i] = i;
  for (std::size_t i = 1; i < request.route_count; ++i) {
    const auto value = order[i];
    std::size_t position = i;
    while (position && request.routes[value].expert_id <
                           request.routes[order[position - 1]].expert_id) {
      order[position] = order[position - 1];
      --position;
    }
    order[position] = value;
  }
  auto weights = reinterpret_cast<CUdeviceptr>(request.route_weights);
  for (std::size_t i = 0; i < request.route_count; ++i) {
    const auto ordinal = order[i];
    if (!route(*instance, work,
               reinterpret_cast<CUdeviceptr>(request.routes[ordinal].device_block),
               weights, static_cast<int>(request.ordinals[ordinal]),
               partial, stream))
      return KernelStatusV1::launch_failure;
  }
  return KernelStatusV1::success;
}

KernelStatusV1 launch_tp_shard(void* opaque,
                               const TpShardLaunch& request) noexcept {
#ifndef MIRAGE_V4_B12X_TP
  static_cast<void>(opaque);
  static_cast<void>(request);
  return KernelStatusV1::incompatible_descriptor;
#else
  auto* instance = static_cast<Instance*>(opaque);
  if (!instance || !instance->tp_fused() || !request.descriptor ||
      !request.domain ||
      !validate_node(instance, request.descriptor, request.domain, nullptr))
    return KernelStatusV1::invalid_launch;
  const bool narrow_partial = bf16_partial(*request.descriptor);
  const std::size_t partial_bytes = hidden * (narrow_partial ? 2 : 4);
  if ((bool(request.expected_expert_ids) == bool(request.device_status)) ||
      (request.device_status && !range(request.device_status, 4, 4)) ||
      request.route_count != top_k ||
      request.workspace_bytes != workspace_bytes ||
      !range(request.hidden, hidden * 2, 16) ||
      !range(request.route_ids, top_k * 4, 4) ||
      !range(request.route_weights, top_k * 4, 4) ||
      !range(request.partial, partial_bytes, 16) ||
      !range(request.workspace, workspace_bytes, 256) ||
      reinterpret_cast<std::uintptr_t>(request.stream) <= 2)
    return KernelStatusV1::invalid_launch;
  for (std::size_t index = 0; request.expected_expert_ids && index < top_k; ++index) {
    if (request.expected_expert_ids[index] >= experts)
      return KernelStatusV1::invalid_launch;
    for (std::size_t prior = 0; prior < index; ++prior)
      if (request.expected_expert_ids[index] ==
          request.expected_expert_ids[prior])
        return KernelStatusV1::invalid_launch;
  }
  const std::array<const void*, 5> fixed{
      request.hidden, request.route_ids, request.route_weights,
      request.partial, request.workspace};
  const std::array<std::size_t, 5> sizes{
      hidden * 2, top_k * 4, top_k * 4, partial_bytes, workspace_bytes};
  for (std::size_t index = 0; index < fixed.size(); ++index)
    if (request.device_status &&
        overlaps(fixed[index], sizes[index], request.device_status, 4))
      return KernelStatusV1::invalid_launch;
  for (std::size_t index = 0; index < fixed.size(); ++index)
    for (std::size_t prior = 0; prior < index; ++prior)
      if (overlaps(fixed[index], sizes[index], fixed[prior], sizes[prior]))
        return KernelStatusV1::invalid_launch;
  if (!context_current(instance->activation.expected_context) ||
      request.domain->layer_id >= instance->packed_tp_layers.size() ||
      !join_shared(*instance, request.stream))
    return KernelStatusV1::launch_failure;

  const auto& layer = instance->packed_tp_layers[request.domain->layer_id];
  TpWorkspace workspace(instance->packed_tp_workspace);
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w13_i32_flat_t w13{
      const_cast<void*>(layer.w13)};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w2_i32_flat_t w2{
      const_cast<void*>(layer.w2)};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc1_bf16_flat_t fc1{
      workspace.fc};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_activated_bf16_flat_t
      activated{workspace.activation};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc2_bf16_flat_t fc2{
      workspace.fc};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w13_scales_i32_flat_t
      w13_scale{const_cast<void*>(layer.w13_scale)};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w2_scales_i32_flat_t
      w2_scale{const_cast<void*>(layer.w2_scale)};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w13_global_scale_t
      w13_global{const_cast<void*>(layer.w13_global_scale)};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w2_global_scale_t
      w2_global{const_cast<void*>(layer.w2_global_scale)};
  auto* ids = const_cast<void*>(request.route_ids);
  auto* weights = const_cast<void*>(request.route_weights);
  const auto stream = reinterpret_cast<cudaStream_t>(request.stream);
  if (request.device_status) {
    if (mirage_deepseek_v4_launch_checked_routes(
            ids, weights, workspace.ids, workspace.weights,
            request.device_status, stream) != cudaSuccess)
      return KernelStatusV1::launch_failure;
    ids = workspace.ids;
    weights = workspace.weights;
  }
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_packed_route_indices_t
      routes{ids};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_block_expert_ids_t
      block_experts{ids};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_packed_route_count_t
      route_count{ids};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc1_c_tmp_f32_flat_t
      fc1_scratch{workspace.fc1_scratch};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc2_c_tmp_f32_flat_t
      fc2_scratch{workspace.fc2_scratch};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_locks_i32_flat_t locks{
      workspace.locks};
  // A BF16 partial descriptor takes the Top-K sum directly; the FP32 contract
  // keeps the admitted widen step after the same BF16 sum.
  void* const summed = narrow_partial ? request.partial : workspace.output;
  if (cute_dsl_mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_wrapper(
          &instance->tp_fused_module, const_cast<void*>(request.hidden), &w13,
          &w2, &fc1, &activated, &fc2, &w13_scale, &w2_scale, &w13_global,
          &w2_global, &routes, &block_experts, &route_count,
          weights, &fc1_scratch, &fc2_scratch,
          &locks, 1, 144, stream) != 0 ||
      cute_dsl_mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_wrapper(
          &instance->tp_sum_module, workspace.fc, summed, 1, stream) != 0 ||
      (!narrow_partial &&
       mirage_deepseek_v4_launch_bf16_to_fp32(
           workspace.output, request.partial, stream) != cudaSuccess))
    return KernelStatusV1::launch_failure;
  return KernelStatusV1::success;
#endif
}

KernelStatusV1 launch_tp_shard_rows(void* opaque, const TpShardLaunch& first_row,
                                    std::size_t rows) noexcept {
#ifndef MIRAGE_V4_B12X_TP
  static_cast<void>(opaque);
  static_cast<void>(first_row);
  static_cast<void>(rows);
  return KernelStatusV1::incompatible_descriptor;
#else
  // All rows at once through the decode-equivalent M-row routed FFN
  // (prefill_ffn.hpp): per row exactly launch_tp_shard with device routes
  // (checked_routes against the status word, the frozen B12X W4A16 M = 1
  // arithmetic, the Top-K sum and the BF16 -> FP32 widening of FP32 partials).
  auto* instance = static_cast<Instance*>(opaque);
  const auto* chunk = instance ? instance->activation.prefill_chunk : nullptr;
  if (!instance || !instance->tp_fused() || !first_row.descriptor || !first_row.domain ||
      !validate_node(instance, first_row.descriptor, first_row.domain, nullptr) ||
      rows == 0 || rows > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      first_row.route_count != top_k || first_row.expected_expert_ids ||
      !range(first_row.device_status, 4, 4) || !chunk || !chunk->ffn_workspace ||
      reinterpret_cast<std::uintptr_t>(first_row.stream) <= 2)
    return KernelStatusV1::invalid_launch;
  const bool narrow_partial = bf16_partial(*first_row.descriptor);
  const std::size_t partial_bytes = hidden * (narrow_partial ? 2 : 4);
  if (!range(first_row.hidden, rows * hidden * 2, 16) ||
      !range(first_row.route_ids, rows * top_k * 4, 4) ||
      !range(first_row.route_weights, rows * top_k * 4, 4) ||
      !range(first_row.partial, rows * partial_bytes, 16) ||
      overlaps(first_row.partial, rows * partial_bytes, first_row.hidden, rows * hidden * 2) ||
      overlaps(first_row.partial, rows * partial_bytes, first_row.device_status, 4))
    return KernelStatusV1::invalid_launch;
  if (!context_current(instance->activation.expected_context) ||
      first_row.domain->layer_id >= instance->packed_tp_layers.size() ||
      !join_shared(*instance, first_row.stream))
    return KernelStatusV1::launch_failure;
  const auto& layer = instance->packed_tp_layers[first_row.domain->layer_id];
  const MirageV4RoutedShardV1 shard{
      layer.w13, layer.w13_scale, static_cast<const float*>(layer.w13_global_scale),
      layer.w2,  layer.w2_scale,  static_cast<const float*>(layer.w2_global_scale)};
  return mirage_deepseek_v4_prefill_routed_rows(
             &shard, first_row.hidden, static_cast<const int*>(first_row.route_ids),
             static_cast<const float*>(first_row.route_weights), static_cast<int>(rows),
             static_cast<unsigned*>(first_row.device_status), nullptr, first_row.partial,
             narrow_partial ? 0 : 1, chunk->ffn_workspace, chunk->ffn_workspace_bytes,
             reinterpret_cast<cudaStream_t>(first_row.stream)) == cudaSuccess
             ? KernelStatusV1::success
             : KernelStatusV1::launch_failure;
#endif
}

KernelStatusV1 add_owner_partial(void* opaque, const void* rank1, void* rank0,
                                  void* raw_stream) noexcept {
  auto* instance = static_cast<Instance*>(opaque);
  if (!instance || !range(rank0, hidden * 4, 16) ||
      !range(rank1, hidden * 4, 16) ||
      overlaps(rank0, hidden * 4, rank1, hidden * 4) ||
      reinterpret_cast<std::uintptr_t>(raw_stream) <= 2)
    return KernelStatusV1::invalid_launch;
  if (!context_current(instance->activation.expected_context))
    return KernelStatusV1::launch_failure;
  auto source = reinterpret_cast<CUdeviceptr>(rank1);
  auto destination = reinterpret_cast<CUdeviceptr>(rank0);
  std::array<void*, 2> args{&source, &destination};
  return cuLaunchKernel(instance->add_fp32, 16, 1, 1, 256, 1, 1, 0,
                        static_cast<CUstream>(raw_stream), args.data(), nullptr) ==
                 CUDA_SUCCESS ? KernelStatusV1::success
                              : KernelStatusV1::launch_failure;
}

const RoutedExpertKernelPluginV1& routed_plugin() noexcept {
  static const char* ids[]{kernel_id};
  static const RoutedExpertKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "mirage.deepseek_v4.fp4.sm121", ids, std::size(ids),
      &validate_package, &create, &destroy, &validate_node, &launch, {}};
  return plugin;
}
}  // namespace mirage::backends::deepseek_v4_ffn
