#include "mirage/backends/deepseek_v4_ffn/plugin.hpp"

#include "deepseek_v4_quant_hidden.hpp"
#include "deepseek_v4_shared_up.hpp"
#include "deepseek_v4_glue.hpp"
#include "deepseek_v4_quant_swiglu.hpp"
#include "deepseek_v4_shared_down.hpp"
#include "deepseek_v4_shared_quant_swiglu_tp2.hpp"
#include "deepseek_v4_shared_down_tp2.hpp"
#include "deepseek_v4_combine.hpp"

#include <cuda.h>

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <string_view>

namespace mirage::backends::deepseek_v4_ffn {
namespace {
namespace e = embedded;
constexpr char shared_id[] = "deepseek_v4.fp8_shared_expert.v1";
constexpr char shared_tp2_id[] = "deepseek_v4.fp8_shared_expert_tp2.v1";
constexpr char combine_id[] = "deepseek_v4.ffn_combine.v1";
constexpr char combine_tp2_id[] = "deepseek_v4.ffn_combine_tp2.v1";
constexpr const char* ids[]{shared_id, shared_tp2_id, combine_id, combine_tp2_id};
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
bool shared(const ResidentNodeDescriptorV1& node) noexcept {
  return legacy_shared(node) || tp2_shared(node);
}
bool combine(const ResidentNodeDescriptorV1& node) noexcept {
  return layer(node.operation_id, ".ffn_combine") >= 0 &&
         (same(node.kernel_id, combine_id) || same(node.kernel_id, combine_tp2_id));
}
bool tp2_combine(const ResidentNodeDescriptorV1& node) noexcept {
  return layer(node.operation_id, ".ffn_combine") >= 0 &&
         same(node.kernel_id, combine_tp2_id);
}
bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason) *reason = nullptr;
  if (!node || !same(node->target_sm, "sm_121") ||
      node->workspace_alignment != 256 || !node->inputs || !node->outputs ||
      node->output_count != 1 || node->mutable_state_count)
    return reject(reason, "V4 shared/finish Plan header differs");
  if (shared(*node)) {
    if (node->workspace_bytes != workspace_bytes || node->input_count != 1 ||
        node->resident_operand_count != 6 || !node->resident_operands ||
        !buffer(node->inputs[0], ScalarType::bf16, hidden, hidden * 2) ||
        !buffer(node->outputs[0], ScalarType::bf16, hidden, hidden * 2))
      return reject(reason, "V4 shared ports/workspace differ");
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
    return node->workspace_bytes == 0 && node->input_count == 2 &&
                   node->resident_operand_count == 0 &&
                   buffer(node->inputs[0], ScalarType::fp32, hidden, hidden * 4) &&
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
  explicit Instance(const ActivationInput& value, bool defer)
      : activation(value), defer_ffn_reduce(defer) {}
  ~Instance() noexcept {
    const CurrentContext context(activation.expected_context);
    for (std::size_t i = modules.size(); i-- > 0;)
      if (modules[i] && cuModuleUnload(modules[i]) != CUDA_SUCCESS)
        std::terminate();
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
    tp2_shared_count += tp2_shared(*nodes[i]);
    tp2_combine_count += tp2_combine(*nodes[i]);
    needs_tp2 = needs_tp2 || tp2_shared(*nodes[i]) || tp2_combine(*nodes[i]);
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
std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failed = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto* instance = static_cast<Instance*>(opaque);
  if (!instance || !request || !validate(request->descriptor, nullptr) ||
      !current_sm121(instance->activation.expected_context) ||
      request->tokens != 1 || !request->inputs || !request->outputs ||
      reinterpret_cast<std::uintptr_t>(request->stream) <= 2) return invalid;
  const auto& node = *request->descriptor;
  const auto stream = static_cast<CUstream>(request->stream);
  if (combine(node)) {
    if (!range(request->inputs[0], hidden * 4, 16) ||
        !range(request->inputs[1], hidden * 2, 16) ||
        !range(request->outputs[0], hidden * 2, 16) ||
        overlaps(request->inputs[0], hidden * 4,
                 request->inputs[1], hidden * 2) ||
        overlaps(request->inputs[0], hidden * 4,
                 request->outputs[0], hidden * 2) ||
        overlaps(request->inputs[1], hidden * 2,
                 request->outputs[0], hidden * 2)) return invalid;
    CUdeviceptr routed = reinterpret_cast<CUdeviceptr>(request->inputs[0]);
    CUdeviceptr shared_value = reinterpret_cast<CUdeviceptr>(request->inputs[1]);
    CUdeviceptr output = reinterpret_cast<CUdeviceptr>(request->outputs[0]);
    std::array<void*, 3> args{&routed, &shared_value, &output};
    const bool ok = cuLaunchKernel(instance->add, 16, 1, 1, 256, 1, 1, 0,
                                   stream, args.data(), nullptr) == CUDA_SUCCESS &&
                    (!tp2_combine(node) ||
                     instance->activation.all_reduce_bf16(
                         instance->activation.tensor_parallel_opaque,
                         reinterpret_cast<const void*>(output),
                         reinterpret_cast<void*>(output), hidden, stream)) &&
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
  constexpr std::array<std::size_t, 6> lengths{
      8'388'608, 512, 8'388'608, 512, 8'388'608, 512};
  std::array<const void*, 9> pointers{
      request->inputs[0], request->outputs[0], request->workspace,
      request->resident_operands[0], request->resident_operands[1],
      request->resident_operands[2], request->resident_operands[3],
      request->resident_operands[4], request->resident_operands[5]};
  std::array<std::size_t, 9> sizes{
      hidden * 2, hidden * 2, workspace_bytes,
      lengths[0], lengths[1], lengths[2], lengths[3], lengths[4], lengths[5]};
  for (std::size_t i = 0; i < pointers.size(); ++i) {
    if (!range(pointers[i], sizes[i], i == 2 ? 256 : 16)) return invalid;
    for (std::size_t prior = 0; prior < i; ++prior)
      if (overlaps(pointers[i], sizes[i], pointers[prior], sizes[prior]))
        return invalid;
  }
  const auto base = reinterpret_cast<CUdeviceptr>(request->workspace);
  CUdeviceptr input = reinterpret_cast<CUdeviceptr>(request->inputs[0]);
  CUdeviceptr output = reinterpret_cast<CUdeviceptr>(request->outputs[0]);
  CUdeviceptr fp8_input = base, input_scale = base + 4096;
  CUdeviceptr gate = base + 4352, up_value = base + 8448;
  CUdeviceptr activation = base + 12544, fp8_activation = base + 16640;
  CUdeviceptr activation_scale = base + 18688;
  int rows = 1;
  std::array<void*, 4> quant_args{&input_scale, &input, &fp8_input, &rows};
  if (cuLaunchKernel(instance->quant, 1, 32, 1, 128, 1, 1, 8192,
                     stream, quant_args.data(), nullptr) != CUDA_SUCCESS) return failed;
  CUdeviceptr w1 = reinterpret_cast<CUdeviceptr>(request->resident_operands[0]);
  CUdeviceptr s1 = reinterpret_cast<CUdeviceptr>(request->resident_operands[1]);
  CUdeviceptr w2 = reinterpret_cast<CUdeviceptr>(request->resident_operands[2]);
  CUdeviceptr s2 = reinterpret_cast<CUdeviceptr>(request->resident_operands[3]);
  CUdeviceptr w3 = reinterpret_cast<CUdeviceptr>(request->resident_operands[4]);
  CUdeviceptr s3 = reinterpret_cast<CUdeviceptr>(request->resident_operands[5]);
  const auto world = static_cast<int>(instance->activation.tensor_parallel_world);
  const auto rank = static_cast<int>(instance->activation.tensor_parallel_rank);
  if (tp2_shared(node)) {
    constexpr std::size_t local_intermediate = 1024;
    CUdeviceptr local_w1 = w1 + static_cast<std::size_t>(rank) *
                                   local_intermediate * hidden;
    CUdeviceptr local_s1 = s1 + static_cast<std::size_t>(rank) * 8 * 32;
    CUdeviceptr local_w3 = w3 + static_cast<std::size_t>(rank) *
                                   local_intermediate * hidden;
    CUdeviceptr local_s3 = s3 + static_cast<std::size_t>(rank) * 8 * 32;
    CUdeviceptr local_gate = gate;
    CUdeviceptr local_up = base + 6400;
    CUdeviceptr local_activation = base + 8448;
    CUdeviceptr local_fp8_activation = base + 10496;
    CUdeviceptr local_activation_scale = base + 11520;
    std::array<void*, 6> gate_args{&fp8_input, &local_w1, &local_gate,
                                   &input_scale, &local_s1, &rows};
    std::array<void*, 6> up_args{&fp8_input, &local_w3, &local_up,
                                 &input_scale, &local_s3, &rows};
    if (cuLaunchKernel(instance->up, 8, 1, 1, 128, 1, 1, 20608,
                       stream, gate_args.data(), nullptr) != CUDA_SUCCESS ||
        cuLaunchKernel(instance->up, 8, 1, 1, 128, 1, 1, 20608,
                       stream, up_args.data(), nullptr) != CUDA_SUCCESS)
      return failed;
    std::array<void*, 3> swiglu_args{
        &local_gate, &local_up, &local_activation};
    if (cuLaunchKernel(instance->swiglu, 4, 1, 1, 256, 1, 1, 0,
                       stream, swiglu_args.data(), nullptr) != CUDA_SUCCESS)
      return failed;
    std::array<void*, 4> q2args{&local_activation_scale, &local_activation,
                                &local_fp8_activation, &rows};
    if (cuLaunchKernel(instance->quant_activation_tp2, 1, 8, 1,
                       128, 1, 1, 8192, stream,
                       q2args.data(), nullptr) != CUDA_SUCCESS)
      return failed;
    CUdeviceptr local_w2 = w2 + static_cast<std::size_t>(rank) *
                                   hidden * local_intermediate;
    CUdeviceptr local_s2 = s2 + static_cast<std::size_t>(rank) * 32 * 8;
    std::array<void*, 6> down_args{
        &local_fp8_activation, &local_w2, &output,
        &local_activation_scale, &local_s2, &rows};
    const bool ok =
        cuLaunchKernel(instance->down_tp2, 32, 1, 1, 128, 1, 1, 20608,
                       stream, down_args.data(), nullptr) == CUDA_SUCCESS &&
        (instance->defer_ffn_reduce ||
         instance->activation.all_reduce_bf16(
             instance->activation.tensor_parallel_opaque,
             reinterpret_cast<const void*>(output),
             reinterpret_cast<void*>(output), hidden, stream)) &&
        (!instance->activation.layer0_shared_trace ||
         cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(
                               instance->activation.layer0_shared_trace),
                           output, hidden * 2, stream) == CUDA_SUCCESS);
    return ok ? static_cast<std::int32_t>(KernelStatusV1::success) : failed;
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
    return failed;
  std::array<void*, 3> swiglu_args{&gate, &up_value, &activation};
  if (cuLaunchKernel(instance->swiglu, 8, 1, 1, 256, 1, 1, 0,
                     stream, swiglu_args.data(), nullptr) != CUDA_SUCCESS) return failed;
  std::array<void*, 4> q2args{&activation_scale, &activation, &fp8_activation, &rows};
  if (cuLaunchKernel(instance->quant_activation, 1, 16, 1, 128, 1, 1, 8192,
                     stream, q2args.data(), nullptr) != CUDA_SUCCESS) return failed;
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
  return ok ? static_cast<std::int32_t>(KernelStatusV1::success) : failed;
}
}  // namespace

const ResidentKernelPluginV1& shared_ffn_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "deepseek-v4-shared-ffn", ids, 4,
      validate, create, destroy, launch, true};
  return plugin;
}
}  // namespace mirage::backends::deepseek_v4_ffn
