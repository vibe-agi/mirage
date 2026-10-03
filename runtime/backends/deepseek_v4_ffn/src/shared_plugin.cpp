#include "mirage/backends/deepseek_v4_ffn/plugin.hpp"
#include "prefill_ffn.hpp"

#include "deepseek_v4_quant_hidden.hpp"
#include "deepseek_v4_shared_up.hpp"
#include "deepseek_v4_glue.hpp"
#include "deepseek_v4_quant_swiglu.hpp"
#include "deepseek_v4_shared_down.hpp"
#include "deepseek_v4_shared_quant_swiglu_tp2.hpp"
#include "deepseek_v4_shared_down_tp2.hpp"
#include "deepseek_v4_combine.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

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

extern "C" cudaError_t mirage_deepseek_v4_act_quant_row(
    const void*, void*, void*, int, cudaStream_t);
extern "C" int mirage_deepseek_v4_variant_override();
extern "C" cudaError_t mirage_deepseek_v4_fp8_gemv_m1(
    const void*, const void*, void*, const void*, const void*, int, int,
    cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_ffn_add_shared_bf16(
    const void*, const void*, void*, cudaStream_t);

namespace mirage::backends::deepseek_v4_ffn {
namespace {
namespace e = embedded;
constexpr char shared_id[] = "deepseek_v4.fp8_shared_expert.v1";
constexpr char shared_tp2_id[] = "deepseek_v4.fp8_shared_expert_tp2.v1";
// Same math as shared_tp2_id; gate/up are one rank-major [w1_r; w3_r] operand.
constexpr char shared_tp2_w13_id[] = "deepseek_v4.fp8_shared_expert_tp2_w13.v1";
constexpr char combine_id[] = "deepseek_v4.ffn_combine.v1";
constexpr char combine_tp2_id[] = "deepseek_v4.ffn_combine_tp2.v1";
// Same local FFN reduction; the routed partial arrives as BF16 (exact widen).
constexpr char combine_tp2_bf16_id[] = "deepseek_v4.ffn_combine_tp2_bf16.v1";
constexpr const char* ids[]{shared_id, shared_tp2_id, shared_tp2_w13_id, combine_id,
                            combine_tp2_id, combine_tp2_bf16_id};
constexpr std::size_t hidden = 4096;
constexpr std::size_t workspace_bytes = 18'944;

bool reject(const char** reason, const char* text) noexcept {
  if (reason) *reason = text;
  return false;
}
bool named(const char* text) noexcept { return text && *text; }
bool same(const char* a, const char* b) noexcept {
  return a && b && std::strcmp(a, b) == 0;
}
bool tail(const std::int64_t* shape, const std::int64_t* strides) noexcept {
  return shape[2] == 0 && shape[3] == 0 &&
         strides[2] == 0 && strides[3] == 0;
}
template <class View>
bool matrix(const View& value, ScalarType dtype, std::int64_t rows,
            std::int64_t columns, std::size_t bytes) noexcept {
  return named(value.view_id) && value.dtype == dtype &&
         value.rank == 2 && value.bytes == bytes &&
         value.offset <= std::numeric_limits<std::size_t>::max() - bytes &&
         value.shape[0] == rows && value.shape[1] == columns &&
         value.element_strides[0] == columns &&
         value.element_strides[1] == 1 &&
         tail(value.shape, value.element_strides);
}
template <class View>
bool rank3(const View& value, ScalarType dtype, std::int64_t planes,
           std::int64_t rows, std::int64_t columns,
           std::size_t bytes) noexcept {
  return named(value.view_id) && value.dtype == dtype &&
         value.rank == 3 && value.bytes == bytes &&
         value.offset <= std::numeric_limits<std::size_t>::max() - bytes &&
         value.shape[0] == planes && value.shape[1] == rows &&
         value.shape[2] == columns && value.shape[3] == 0 &&
         value.element_strides[0] == rows * columns &&
         value.element_strides[1] == columns &&
         value.element_strides[2] == 1 && value.element_strides[3] == 0;
}
bool buffer(const RuntimeTensorDescriptorV1& value, ScalarType dtype,
            std::int64_t columns, std::size_t bytes) noexcept {
  return named(value.buffer_id) && value.dtype == dtype &&
         value.rank == 2 && value.bytes == bytes &&
         value.shape[0] == 1 && value.shape[1] == columns &&
         value.element_strides[0] == columns &&
         value.element_strides[1] == 1 &&
         tail(value.shape, value.element_strides);
}
int layer(const char* operation, std::string_view suffix) noexcept {
  if (!operation) return -1;
  const std::string_view value(operation);
  constexpr std::string_view prefix = "layer.";
  if (!value.starts_with(prefix) || !value.ends_with(suffix)) return -1;
  const auto digits = value.substr(prefix.size(),
                                   value.size() - prefix.size() - suffix.size());
  int result{-1};
  const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), result);
  return parsed.ec == std::errc{} &&
                 parsed.ptr == digits.data() + digits.size() &&
                 result >= 0 && result < 43 ? result : -1;
}
bool legacy_shared(const ResidentNodeDescriptorV1& node) noexcept {
  return layer(node.operation_id, ".shared") >= 0 && same(node.kernel_id, shared_id);
}
bool tp2_shared(const ResidentNodeDescriptorV1& node) noexcept {
  return layer(node.operation_id, ".shared") >= 0 &&
         same(node.kernel_id, shared_tp2_id);
}
bool tp2_w13_shared(const ResidentNodeDescriptorV1& node) noexcept {
  return layer(node.operation_id, ".shared") >= 0 &&
         same(node.kernel_id, shared_tp2_w13_id);
}
bool shared(const ResidentNodeDescriptorV1& node) noexcept {
  return legacy_shared(node) || tp2_shared(node) || tp2_w13_shared(node);
}
bool bf16_combine(const ResidentNodeDescriptorV1& node) noexcept {
  return layer(node.operation_id, ".ffn_combine") >= 0 &&
         same(node.kernel_id, combine_tp2_bf16_id);
}
bool combine(const ResidentNodeDescriptorV1& node) noexcept {
  return layer(node.operation_id, ".ffn_combine") >= 0 &&
         (same(node.kernel_id, combine_id) || same(node.kernel_id, combine_tp2_id) ||
          bf16_combine(node));
}
bool tp2_combine(const ResidentNodeDescriptorV1& node) noexcept {
  return layer(node.operation_id, ".ffn_combine") >= 0 &&
         (same(node.kernel_id, combine_tp2_id) || bf16_combine(node));
}
bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason) *reason = nullptr;
  if (!node || !same(node->target_sm, "sm_121") ||
      node->workspace_alignment != 256 || !node->inputs || !node->outputs ||
      node->output_count != 1 || node->mutable_state_count)
    return reject(reason, "V4 shared/finish Plan header differs");
  if (shared(*node)) {
    const bool w13 = tp2_w13_shared(*node);
    if (node->workspace_bytes != workspace_bytes || node->input_count != 1 ||
        node->resident_operand_count != (w13 ? 4U : 6U) || !node->resident_operands ||
        !buffer(node->inputs[0], ScalarType::bf16, hidden, hidden * 2) ||
        !buffer(node->outputs[0], ScalarType::bf16, hidden, hidden * 2))
      return reject(reason, "V4 shared ports/workspace differ");
    if (w13) {
      constexpr std::array<const char*, 4> suffixes{
          "w13.weight_tp2", "w13.scale_tp2", "w2.weight", "w2.scale"};
      constexpr std::array<std::int64_t, 4> rows{2048, 16, 4096, 32};
      constexpr std::array<std::int64_t, 4> columns{4096, 32, 1024, 8};
      constexpr std::array<std::size_t, 4> bytes{16'777'216, 1'024, 8'388'608, 512};
      for (std::size_t i = 0; i < suffixes.size(); ++i) {
        const auto& view = node->resident_operands[i];
        const std::string_view name(view.view_id ? view.view_id : "");
        if (!name.ends_with(suffixes[i]) || view.offset % 256 ||
            !rank3(view, i % 2 ? ScalarType::uint8 : ScalarType::fp8_e4m3, 2,
                   rows[i], columns[i], bytes[i]))
          return reject(reason, "V4 shared physical operand differs");
      }
      return true;
    }
    constexpr std::array<const char*, 6> suffixes{
        "w1.weight", "w1.scale", "w2.weight", "w2.scale",
        "w3.weight", "w3.scale"};
    constexpr std::array<std::int64_t, 6> rows{2048, 16, 4096, 32, 2048, 16};
    constexpr std::array<std::int64_t, 6> columns{4096, 32, 2048, 16, 4096, 32};
    constexpr std::array<std::int64_t, 6> tp2_rows{1024, 8, 4096, 32, 1024, 8};
    constexpr std::array<std::int64_t, 6> tp2_columns{4096, 32, 1024, 8, 4096, 32};
    for (std::size_t i = 0; i < 6; ++i) {
      const auto& view = node->resident_operands[i];
      const std::string_view name(view.view_id ? view.view_id : "");
      if (!name.ends_with(suffixes[i]) || view.offset % 256 ||
          !(tp2_shared(*node)
                ? rank3(view, i % 2 ? ScalarType::uint8 : ScalarType::fp8_e4m3,
                        2, tp2_rows[i], tp2_columns[i],
                        i % 2 ? 512 : 8'388'608)
                : matrix(view, i % 2 ? ScalarType::uint8 : ScalarType::fp8_e4m3,
                         rows[i], columns[i], i % 2 ? 512 : 8'388'608)))
        return reject(reason, "V4 shared physical operand differs");
    }
    return true;
  }
  if (combine(*node)) {
    const bool narrow = bf16_combine(*node);
    return node->workspace_bytes == 0 && node->input_count == 2 &&
                   node->resident_operand_count == 0 &&
                   (narrow ? buffer(node->inputs[0], ScalarType::bf16, hidden, hidden * 2)
                           : buffer(node->inputs[0], ScalarType::fp32, hidden, hidden * 4)) &&
                   buffer(node->inputs[1], ScalarType::bf16, hidden, hidden * 2) &&
                   buffer(node->outputs[0], ScalarType::bf16, hidden, hidden * 2)
               ? true : reject(reason, "V4 FFN combine ports differ");
  }
  return reject(reason, "V4 shared/finish operation is unsupported");
}
bool current_sm121(void* opaque) noexcept {
  CUcontext current{};
  CUdevice device{};
  int major{}, minor{}, sms{};
  return opaque && cuInit(0) == CUDA_SUCCESS &&
         cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == opaque &&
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
bool preload(CUmodule& module, CUfunction& function, const void* image,
             const char* symbol, int shared_bytes) noexcept {
  if (cuModuleLoadData(&module, image) != CUDA_SUCCESS || !module ||
      cuModuleGetFunction(&function, module, symbol) != CUDA_SUCCESS)
    return false;
  return (shared_bytes == 0 ||
          cuFuncSetAttribute(function,
              CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
              shared_bytes) == CUDA_SUCCESS) &&
         cuFuncLoad(function) == CUDA_SUCCESS;
}
struct Instance final {
  ActivationInput activation;
  bool defer_ffn_reduce{};
  std::array<CUmodule, 8> modules{};
  CUfunction quant{}, up{}, swiglu{}, quant_activation{}, down{};
  CUfunction quant_activation_tp2{}, down_tp2{}, add{};
  // Keep the admitted TileLang act_quant cubins (see layer0_plugin.cpp).
  bool aot_act_quant{std::getenv("MIRAGE_V4_AOT_ACT_QUANT") != nullptr};
  bool aot_fp8_gemm{std::getenv("MIRAGE_V4_AOT_FP8_GEMM") != nullptr};
  // Activation-time scratch for the side-stream shared FFN. The session
  // workspace is shared with the Router's cuBLAS scratch, so an overlapped
  // shared FFN must not touch it.
  CUdeviceptr side_scratch{};
  explicit Instance(const ActivationInput& value, bool defer)
      : activation(value), defer_ffn_reduce(defer) {}
  ~Instance() noexcept {
    const CurrentContext context(activation.expected_context);
    if (side_scratch && cuMemFree(side_scratch) != CUDA_SUCCESS) std::terminate();
    for (std::size_t i = modules.size(); i-- > 0;)
      if (modules[i] && cuModuleUnload(modules[i]) != CUDA_SUCCESS)
        std::terminate();
  }
  bool overlap() const noexcept {
    const int variant = mirage_deepseek_v4_variant_override();
    return side_scratch != 0 && defer_ffn_reduce && activation.shared_fork &&
           activation.shared_join && activation.shared_overlap_opaque &&
           (variant < 0 || (variant & 16) == 0);
  }
};
void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (reason) *reason = nullptr;
  const auto* activation = static_cast<const ActivationInput*>(opaque);
  const bool standalone = activation &&
                          activation->tensor_parallel_world == 1 &&
                          activation->tensor_parallel_rank == 0 &&
                          !activation->tensor_parallel_opaque &&
                          !activation->all_reduce_fp32 &&
                          !activation->all_reduce_bf16;
  const bool tensor_parallel = activation &&
                               activation->tensor_parallel_world == 2 &&
                               activation->tensor_parallel_rank < 2 &&
                               activation->tensor_parallel_opaque &&
                               activation->all_reduce_fp32 &&
                               activation->all_reduce_bf16;
  if (!activation || !activation->context_owner ||
      !current_sm121(activation->expected_context) || !nodes ||
      count == 0 || count > 86 || (!standalone && !tensor_parallel)) {
    reject(reason, "V4 shared/finish activation differs");
    return nullptr;
  }
  std::array<bool, 86> seen{};
  bool needs_tp2{};
  std::size_t tp2_shared_count{}, tp2_combine_count{};
  for (std::size_t i = 0; i < count; ++i) {
    if (!validate(nodes[i], reason)) return nullptr;
    const bool local_shared = tp2_shared(*nodes[i]) || tp2_w13_shared(*nodes[i]);
    tp2_shared_count += local_shared;
    tp2_combine_count += tp2_combine(*nodes[i]);
    needs_tp2 = needs_tp2 || local_shared || tp2_combine(*nodes[i]);
    const bool shared_node = shared(*nodes[i]);
    const auto index = 2 * layer(nodes[i]->operation_id,
                                 shared_node ? ".shared" : ".ffn_combine") +
                       static_cast<int>(!shared_node);
    if (seen[index]) {
      reject(reason, "V4 shared/finish node duplicated");
      return nullptr;
    }
    seen[index] = true;
  }
  if (needs_tp2 && !tensor_parallel) {
    reject(reason, "V4 TP2 shared Plan requires a two-rank activation");
    return nullptr;
  }
  if (tp2_combine_count && tp2_combine_count != tp2_shared_count) {
    reject(reason, "V4 TP2 local FFN reduction closure differs");
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(*activation,
                                               tp2_combine_count != 0);
    if (!preload(instance->modules[0], instance->quant, e::quant_hidden_cubin,
                 "act_quant_kernel__kernel", 8192) ||
        !preload(instance->modules[1], instance->up, e::shared_up_cubin,
                 "fp8_gemm_kernel__kernel", 20608) ||
        !preload(instance->modules[2], instance->swiglu, e::glue_cubin,
                 "deepseek_v4_swiglu", 0) ||
        !preload(instance->modules[3], instance->quant_activation,
                 e::quant_swiglu_cubin, "act_quant_kernel__kernel", 8192) ||
        !preload(instance->modules[4], instance->down, e::shared_down_cubin,
                 "fp8_gemm_kernel__kernel", 20608) ||
        !preload(instance->modules[5], instance->quant_activation_tp2,
                 e::shared_quant_swiglu_tp2_cubin,
                 "act_quant_kernel__kernel", 8192) ||
        !preload(instance->modules[6], instance->down_tp2,
                 e::shared_down_tp2_cubin,
                 "fp8_gemm_kernel__kernel", 20608) ||
        !preload(instance->modules[7], instance->add, e::combine_cubin,
                 "deepseek_v4_ffn_add_shared", 0)) {
      reject(reason, "V4 shared/finish AOT preload failed");
      return nullptr;
    }
    if (activation->shared_fork && activation->shared_join &&
        activation->shared_overlap_opaque && tp2_combine_count != 0 &&
        cuMemAlloc(&instance->side_scratch, workspace_bytes) != CUDA_SUCCESS) {
      reject(reason, "V4 shared side-stream scratch allocation failed");
      return nullptr;
    }
    return instance.release();
  } catch (...) {
    reject(reason, "V4 shared/finish activation exception");
    return nullptr;
  }
}
void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }
bool range(const void* pointer, std::size_t bytes, std::size_t alignment) noexcept {
  const auto address = reinterpret_cast<std::uintptr_t>(pointer);
  return address && bytes && address % alignment == 0 &&
         address <= std::numeric_limits<std::uintptr_t>::max() - bytes;
}
bool overlaps(const void* a, std::size_t a_bytes,
              const void* b, std::size_t b_bytes) noexcept {
  const auto x = reinterpret_cast<std::uintptr_t>(a);
  const auto y = reinterpret_cast<std::uintptr_t>(b);
  return x < y + b_bytes && y < x + a_bytes;
}
// Environment choices, unless the in-process A/B override (graph_glue.cu) is set.
bool aot_act_quant(const Instance& instance) noexcept {
  const int variant = mirage_deepseek_v4_variant_override();
  return variant < 0 ? instance.aot_act_quant : (variant & 1) != 0;
}
// Twin only for the K=4096 shapes (see layer0_plugin.cpp); bit 7 forces it.
bool aot_fp8_gemm(const Instance& instance, int k) noexcept {
  const int variant = mirage_deepseek_v4_variant_override();
  if (variant < 0 ? instance.aot_fp8_gemm : (variant & 2) != 0) return true;
  return k != 4096 && (variant < 0 || (variant & 128) == 0);
}
// act_quant for one row: the admitted cubin, or by default its bit-exact twin.
bool launch_quant_row(const Instance& instance, CUfunction aot,
                      CUdeviceptr scale, CUdeviceptr input, CUdeviceptr output,
                      int columns, CUstream stream) noexcept {
  if (!aot_act_quant(instance))
    return mirage_deepseek_v4_act_quant_row(
               reinterpret_cast<const void*>(input),
               reinterpret_cast<void*>(output), reinterpret_cast<void*>(scale),
               columns, reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess;
  int rows = 1;
  std::array<void*, 4> args{&scale, &input, &output, &rows};
  return cuLaunchKernel(aot, 1, static_cast<unsigned>(columns / 128), 1, 128,
                        1, 1, 8192, stream, args.data(), nullptr) == CUDA_SUCCESS;
}
// fp8_gemm_kernel at M=1 over the first n columns: the admitted cubin
// (grid n/128), or by default its bit-exact twin in fp8_gemv.cu.
bool launch_fp8_gemm(const Instance& instance, CUfunction aot, CUdeviceptr a,
                     CUdeviceptr b, CUdeviceptr c, CUdeviceptr scale_a,
                     CUdeviceptr scale_b, int n, int k, CUstream stream) noexcept {
  if (!aot_fp8_gemm(instance, k))
    return mirage_deepseek_v4_fp8_gemv_m1(
               reinterpret_cast<const void*>(a), reinterpret_cast<const void*>(b),
               reinterpret_cast<void*>(c), reinterpret_cast<const void*>(scale_a),
               reinterpret_cast<const void*>(scale_b), n, k,
               reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess;
  int rows = 1;
  std::array<void*, 6> args{&a, &b, &c, &scale_a, &scale_b, &rows};
  return cuLaunchKernel(aot, static_cast<unsigned>(n / 128), 1, 1, 128, 1, 1,
                        20608, stream, args.data(), nullptr) == CUDA_SUCCESS;
}
// The shared FFN proper. base/stream are either the session workspace on the
// main stream or the private scratch on the forked side stream.
bool launch_shared(Instance& instance_ref, const ResidentNodeDescriptorV1& node,
                   const ResidentLaunchV1* request, CUdeviceptr base,
                   CUstream stream) noexcept {
  auto* instance = &instance_ref;
  const bool w13 = tp2_w13_shared(node);
  CUdeviceptr input = reinterpret_cast<CUdeviceptr>(request->inputs[0]);
  CUdeviceptr output = reinterpret_cast<CUdeviceptr>(request->outputs[0]);
  CUdeviceptr fp8_input = base, input_scale = base + 4096;
  CUdeviceptr gate = base + 4352, up_value = base + 8448;
  CUdeviceptr activation = base + 12544, fp8_activation = base + 16640;
  CUdeviceptr activation_scale = base + 18688;
  int rows = 1;
  if (!launch_quant_row(*instance, instance->quant, input_scale, input,
                        fp8_input, 4096, stream)) return false;
  // Both physical layouts keep W2 and its scale in operand slots 2 and 3.
  CUdeviceptr w1 = reinterpret_cast<CUdeviceptr>(request->resident_operands[0]);
  CUdeviceptr s1 = reinterpret_cast<CUdeviceptr>(request->resident_operands[1]);
  CUdeviceptr w2 = reinterpret_cast<CUdeviceptr>(request->resident_operands[2]);
  CUdeviceptr s2 = reinterpret_cast<CUdeviceptr>(request->resident_operands[3]);
  CUdeviceptr w3 = w13 ? 0 : reinterpret_cast<CUdeviceptr>(request->resident_operands[4]);
  CUdeviceptr s3 = w13 ? 0 : reinterpret_cast<CUdeviceptr>(request->resident_operands[5]);
  const auto world = static_cast<int>(instance->activation.tensor_parallel_world);
  const auto rank = static_cast<int>(instance->activation.tensor_parallel_rank);
  if (tp2_shared(node) || w13) {
    constexpr std::size_t local_intermediate = 1024;
    CUdeviceptr local_gate = gate;
    CUdeviceptr local_up = base + 6400;
    CUdeviceptr local_activation = base + 8448;
    CUdeviceptr local_fp8_activation = base + 10496;
    CUdeviceptr local_activation_scale = base + 11520;
    if (w13) {
      // One N=2048 launch of the same cubin over [w1_r; w3_r]: CTAs 0-7 are
      // the former gate launch, CTAs 8-15 the former up launch, and their
      // output columns land exactly on local_gate/local_up.
      static_assert(std::size_t{6400 - 4352} == local_intermediate * 2);
      CUdeviceptr local_w13 = w1 + static_cast<std::size_t>(rank) * 2 *
                                       local_intermediate * hidden;
      CUdeviceptr local_s13 = s1 + static_cast<std::size_t>(rank) * 16 * 32;
      if (!launch_fp8_gemm(*instance, instance->up, fp8_input, local_w13,
                           local_gate, input_scale, local_s13, 2048, 4096,
                           stream))
        return false;
    } else {
      CUdeviceptr local_w1 = w1 + static_cast<std::size_t>(rank) *
                                     local_intermediate * hidden;
      CUdeviceptr local_s1 = s1 + static_cast<std::size_t>(rank) * 8 * 32;
      CUdeviceptr local_w3 = w3 + static_cast<std::size_t>(rank) *
                                     local_intermediate * hidden;
      CUdeviceptr local_s3 = s3 + static_cast<std::size_t>(rank) * 8 * 32;
      if (!launch_fp8_gemm(*instance, instance->up, fp8_input, local_w1,
                           local_gate, input_scale, local_s1, 1024, 4096,
                           stream) ||
          !launch_fp8_gemm(*instance, instance->up, fp8_input, local_w3,
                           local_up, input_scale, local_s3, 1024, 4096,
                           stream))
        return false;
    }
    std::array<void*, 3> swiglu_args{
        &local_gate, &local_up, &local_activation};
    if (cuLaunchKernel(instance->swiglu, 4, 1, 1, 256, 1, 1, 0,
                       stream, swiglu_args.data(), nullptr) != CUDA_SUCCESS)
      return false;
    if (!launch_quant_row(*instance, instance->quant_activation_tp2,
                          local_activation_scale, local_activation,
                          local_fp8_activation, 1024, stream))
      return false;
    CUdeviceptr local_w2 = w2 + static_cast<std::size_t>(rank) *
                                   hidden * local_intermediate;
    CUdeviceptr local_s2 = s2 + static_cast<std::size_t>(rank) * 32 * 8;
    const bool ok =
        launch_fp8_gemm(*instance, instance->down_tp2, local_fp8_activation,
                        local_w2, output, local_activation_scale, local_s2,
                        4096, 1024, stream) &&
        (instance->defer_ffn_reduce ||
         instance->activation.all_reduce_bf16(
             instance->activation.tensor_parallel_opaque,
             reinterpret_cast<const void*>(output),
             reinterpret_cast<void*>(output), hidden, stream)) &&
        (!instance->activation.layer0_shared_trace ||
         cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(
                               instance->activation.layer0_shared_trace),
                           output, hidden * 2, stream) == CUDA_SUCCESS);
    return ok;
  }
  const int local_intermediate = 2048 / world;
  const auto up_offset = static_cast<std::size_t>(rank) * local_intermediate;
  CUdeviceptr local_w1 = w1 + up_offset * hidden;
  CUdeviceptr local_s1 = s1 +
                         static_cast<std::size_t>(rank) * (16 / world) * 32;
  CUdeviceptr local_w3 = w3 + up_offset * hidden;
  CUdeviceptr local_s3 = s3 +
                         static_cast<std::size_t>(rank) * (16 / world) * 32;
  CUdeviceptr local_gate = gate + up_offset * 2;
  CUdeviceptr local_up = up_value + up_offset * 2;
  std::array<void*, 6> gate_args{&fp8_input, &local_w1, &local_gate,
                                  &input_scale, &local_s1, &rows};
  std::array<void*, 6> up_args{&fp8_input, &local_w3, &local_up,
                               &input_scale, &local_s3, &rows};
  if ((world != 1 &&
       cuMemsetD8Async(gate, 0, 2 * 2048 * 2, stream) != CUDA_SUCCESS) ||
      cuLaunchKernel(instance->up, 16 / world, 1, 1, 128, 1, 1, 20608,
                     stream, gate_args.data(), nullptr) != CUDA_SUCCESS ||
      cuLaunchKernel(instance->up, 16 / world, 1, 1, 128, 1, 1, 20608,
                     stream, up_args.data(), nullptr) != CUDA_SUCCESS ||
      (world != 1 && !instance->activation.all_reduce_bf16(
                         instance->activation.tensor_parallel_opaque,
                         reinterpret_cast<const void*>(gate),
                         reinterpret_cast<void*>(gate), 2 * 2048, stream)))
    return false;
  std::array<void*, 3> swiglu_args{&gate, &up_value, &activation};
  if (cuLaunchKernel(instance->swiglu, 8, 1, 1, 256, 1, 1, 0,
                     stream, swiglu_args.data(), nullptr) != CUDA_SUCCESS) return false;
  if (!launch_quant_row(*instance, instance->quant_activation, activation_scale,
                        activation, fp8_activation, 2048, stream)) return false;
  const int local_hidden = static_cast<int>(hidden) / world;
  const auto down_offset = static_cast<std::size_t>(rank) * local_hidden;
  CUdeviceptr local_w2 = w2 + down_offset * 2048;
  CUdeviceptr local_s2 = s2 +
                         static_cast<std::size_t>(rank) * (32 / world) * 16;
  CUdeviceptr local_output = output + down_offset * 2;
  std::array<void*, 6> down_args{&fp8_activation, &local_w2, &local_output,
                                 &activation_scale, &local_s2, &rows};
  const bool ok =
                  (world == 1 ||
                   cuMemsetD8Async(output, 0, hidden * 2, stream) ==
                       CUDA_SUCCESS) &&
                  cuLaunchKernel(instance->down, 32 / world, 1, 1,
                                 128, 1, 1, 20608,
                                 stream, down_args.data(), nullptr) == CUDA_SUCCESS &&
                  (world == 1 || instance->activation.all_reduce_bf16(
                                     instance->activation.tensor_parallel_opaque,
                                     reinterpret_cast<const void*>(output),
                                     reinterpret_cast<void*>(output), hidden,
                                     stream)) &&
                  (!instance->activation.layer0_shared_trace ||
                   cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(
                                         instance->activation.layer0_shared_trace),
                                     output, hidden * 2, stream) == CUDA_SUCCESS);
  return ok;
}
std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failed = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto* instance = static_cast<Instance*>(opaque);
  if (!instance || !request || !validate(request->descriptor, nullptr) ||
      !context_current(instance->activation.expected_context) ||
      request->tokens != 1 || !request->inputs || !request->outputs ||
      reinterpret_cast<std::uintptr_t>(request->stream) <= 2) return invalid;
  const auto& node = *request->descriptor;
  const auto stream = static_cast<CUstream>(request->stream);
  if (combine(node)) {
    const bool narrow = bf16_combine(node);
    const std::size_t routed_bytes = hidden * (narrow ? 2 : 4);
    if (!range(request->inputs[0], routed_bytes, 16) ||
        !range(request->inputs[1], hidden * 2, 16) ||
        !range(request->outputs[0], hidden * 2, 16) ||
        overlaps(request->inputs[0], routed_bytes,
                 request->inputs[1], hidden * 2) ||
        overlaps(request->inputs[0], routed_bytes,
                 request->outputs[0], hidden * 2) ||
        overlaps(request->inputs[1], hidden * 2,
                 request->outputs[0], hidden * 2)) return invalid;
    // One token's combine (and TP2 BF16 reduction).
    const auto combine_row = [&](const void* routed_row, const void* shared_row, void* output_row) {
      CUdeviceptr routed = reinterpret_cast<CUdeviceptr>(routed_row);
      CUdeviceptr shared_value = reinterpret_cast<CUdeviceptr>(shared_row);
      CUdeviceptr output = reinterpret_cast<CUdeviceptr>(output_row);
      std::array<void*, 3> args{&routed, &shared_value, &output};
      return (narrow
                  ? mirage_deepseek_v4_ffn_add_shared_bf16(
                        routed_row, shared_row, output_row,
                        reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess
                  : cuLaunchKernel(instance->add, 16, 1, 1, 256, 1, 1, 0,
                                   stream, args.data(), nullptr) == CUDA_SUCCESS) &&
             (!tp2_combine(node) ||
              instance->activation.all_reduce_bf16(
                  instance->activation.tensor_parallel_opaque, output_row, output_row, hidden,
                  stream));
    };
    // Idempotent: the routed launch already joined the shared side stream.
    if (instance->overlap() &&
        !instance->activation.shared_join(instance->activation.shared_overlap_opaque,
                                          request->stream)) return failed;
    if (prefill_chunk_active(instance->activation)) {
      const auto& chunk = *instance->activation.prefill_chunk;
      bool ok = chunk.routed && chunk.shared && chunk.branch &&
                request->position == chunk.position;
      if (ok && narrow) {
        // Chunked prefill, BF16 partials: all staged rows at once, the M-row
        // ffn_add_shared_bf16 (prefill_ffn.hpp) and one BF16 reduction of the
        // rows (elementwise, so every row equals its one-token combine).
        ok = mirage_deepseek_v4_prefill_combine_rows(
                 chunk.routed, chunk.shared, static_cast<int>(chunk.rows), chunk.branch,
                 reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess &&
             (!tp2_combine(node) ||
              instance->activation.all_reduce_bf16(
                  instance->activation.tensor_parallel_opaque, chunk.branch, chunk.branch,
                  chunk.rows * hidden, stream));
      } else {
        // FP32 partials: the admitted add kernel, every staged row in order.
        for (std::size_t row = 0; ok && row < chunk.rows; ++row)
          ok = combine_row(static_cast<const std::byte*>(chunk.routed) + row * routed_bytes,
                           static_cast<const std::byte*>(chunk.shared) + row * hidden * 2,
                           static_cast<std::byte*>(chunk.branch) + row * hidden * 2);
      }
      return ok ? static_cast<std::int32_t>(KernelStatusV1::success) : failed;
    }
    CUdeviceptr output = reinterpret_cast<CUdeviceptr>(request->outputs[0]);
    const bool ok = combine_row(request->inputs[0], request->inputs[1], request->outputs[0]) &&
                    (!instance->activation.layer0_ffn_branch_trace ||
                     cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(
                                           instance->activation.layer0_ffn_branch_trace),
                                       output, hidden * 2, stream) == CUDA_SUCCESS);
    return ok ? static_cast<std::int32_t>(KernelStatusV1::success) : failed;
  }
  if (!request->resident_operands ||
      !range(request->inputs[0], hidden * 2, 16) ||
      !range(request->outputs[0], hidden * 2, 16) ||
      !range(request->workspace, workspace_bytes, 256)) return invalid;
  const bool w13 = tp2_w13_shared(node);
  constexpr std::array<std::size_t, 6> lengths{
      8'388'608, 512, 8'388'608, 512, 8'388'608, 512};
  constexpr std::array<std::size_t, 4> w13_lengths{
      16'777'216, 1'024, 8'388'608, 512};
  const std::size_t operand_count = w13 ? w13_lengths.size() : lengths.size();
  std::array<const void*, 9> pointers{
      request->inputs[0], request->outputs[0], request->workspace};
  std::array<std::size_t, 9> sizes{hidden * 2, hidden * 2, workspace_bytes};
  for (std::size_t i = 0; i < operand_count; ++i) {
    pointers[3 + i] = request->resident_operands[i];
    sizes[3 + i] = w13 ? w13_lengths[i] : lengths[i];
  }
  for (std::size_t i = 0; i < 3 + operand_count; ++i) {
    if (!range(pointers[i], sizes[i], i == 2 ? 256 : 16)) return invalid;
    for (std::size_t prior = 0; prior < i; ++prior)
      if (overlaps(pointers[i], sizes[i], pointers[prior], sizes[prior]))
        return invalid;
  }
  if (prefill_chunk_active(instance->activation)) {
    // Chunked prefill on the main stream (no side-stream fork, so the
    // routed/combine joins are no-ops).
    const auto& chunk = *instance->activation.prefill_chunk;
    if (!chunk.ffn_input || !chunk.shared || request->position != chunk.position) return invalid;
    if (tp2_shared(node) || w13) {
      // TP2 halves: all staged rows at once through the M-row twin of
      // launch_shared's TP2 branch (prefill_ffn.hpp: the admitted act_quant /
      // fp8_gemm / glue SwiGLU per row), its BF16 reduction unless the combine
      // does it, and the layer-0 trace of the last row as the row loop leaves it.
      const MirageV4SharedHalfV1 half{
          request->resident_operands[0], request->resident_operands[1],
          w13 ? nullptr : request->resident_operands[4],
          w13 ? nullptr : request->resident_operands[5], request->resident_operands[2],
          request->resident_operands[3],
          static_cast<int>(instance->activation.tensor_parallel_rank)};
      const std::size_t rows = chunk.rows;
      const bool ok =
          mirage_deepseek_v4_prefill_shared_rows(
              &half, chunk.ffn_input, nullptr, nullptr, static_cast<int>(rows), chunk.shared,
              chunk.ffn_workspace, chunk.ffn_workspace_bytes,
              reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess &&
          (instance->defer_ffn_reduce ||
           instance->activation.all_reduce_bf16(instance->activation.tensor_parallel_opaque,
                                                chunk.shared, chunk.shared, rows * hidden,
                                                stream)) &&
          (!instance->activation.layer0_shared_trace ||
           cuMemcpyDtoDAsync(
               reinterpret_cast<CUdeviceptr>(instance->activation.layer0_shared_trace),
               reinterpret_cast<CUdeviceptr>(chunk.shared) + (rows - 1) * hidden * 2,
               hidden * 2, stream) == CUDA_SUCCESS);
      return ok ? static_cast<std::int32_t>(KernelStatusV1::success) : failed;
    }
    // Other layouts: every staged row, in order, through the one-token shared FFN.
    const CUdeviceptr base = reinterpret_cast<CUdeviceptr>(request->workspace);
    for (std::size_t row = 0; row < chunk.rows; ++row) {
      const void* input = static_cast<const std::byte*>(chunk.ffn_input) + row * hidden * 2;
      void* output = static_cast<std::byte*>(chunk.shared) + row * hidden * 2;
      ResidentLaunchV1 row_request = *request;
      row_request.inputs = &input;
      row_request.outputs = &output;
      if (!launch_shared(*instance, node, &row_request, base, stream)) return failed;
    }
    return static_cast<std::int32_t>(KernelStatusV1::success);
  }
  const bool overlap = instance->overlap();
  CUstream launch_stream = stream;
  CUdeviceptr base = reinterpret_cast<CUdeviceptr>(request->workspace);
  if (overlap) {
    void* side{};
    if (!instance->activation.shared_fork(instance->activation.shared_overlap_opaque,
                                          request->stream, &side) ||
        reinterpret_cast<std::uintptr_t>(side) <= 2) return failed;
    launch_stream = static_cast<CUstream>(side);
    base = instance->side_scratch;
  }
  const bool ok = launch_shared(*instance, node, request, base, launch_stream);
  // A failed launch joins here so the side stream never outlives the step. A
  // successful fork stays open: the routed launch joins it (join_shared) or,
  // with the shared FFN beside the routed Experts, the FFN combine does.
  const bool joined = !overlap || ok ||
      instance->activation.shared_join(instance->activation.shared_overlap_opaque,
                                       request->stream);
  return ok && joined ? static_cast<std::int32_t>(KernelStatusV1::success) : failed;
}
}  // namespace

const ResidentKernelPluginV1& shared_ffn_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "deepseek-v4-shared-ffn", ids, std::size(ids),
      validate, create, destroy, launch, true};
  return plugin;
}
}  // namespace mirage::backends::deepseek_v4_ffn
