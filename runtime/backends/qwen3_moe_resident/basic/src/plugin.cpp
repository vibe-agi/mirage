#include "mirage/backends/qwen3_moe_resident/basic_plugin.hpp"
#include "basic_cubin.hpp"
#include <cuda.h>
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>

namespace mirage::backends::qwen3_moe_resident {
namespace {
enum class Operation { embedding, initialize, input, post_attention, final_norm,
                       router_gate, top8, lm_head, greedy, unsupported };
constexpr const char* ids[]{
    "qwen3_moe.embedding.v1", "qwen3_moe.initialize_residual_rmsnorm.v1",
    "qwen3_moe.input_residual_rmsnorm.v1", "qwen3_moe.post_attention_residual_rmsnorm.v1",
    "qwen3_moe.final_rmsnorm.v1", "qwen3_moe.router_gate.v1",
    "qwen3_moe.router_softmax_top8.v1", "qwen3_moe.lm_head.v1", "qwen3_moe.greedy_argmax.v1"};
bool reject(const char** reason, const char* text) noexcept {
  if (reason) *reason = text;
  return false;
}
bool named(const char* value) noexcept { return value && *value; }
bool same(const char* value, const char* expected) noexcept {
  return value && std::strcmp(value, expected) == 0;
}
Operation operation(const ResidentNodeDescriptorV1& node) noexcept {
  for (std::size_t i = 0; i < std::size(ids); ++i)
    if (same(node.kernel_id, ids[i])) return static_cast<Operation>(i);
  return Operation::unsupported;
}
constexpr bool norm(Operation op) noexcept {
  return op == Operation::initialize || op == Operation::input ||
         op == Operation::post_attention || op == Operation::final_norm;
}
bool linear(Operation op) noexcept { return op == Operation::router_gate || op == Operation::lm_head; }
bool tail(const std::int64_t* shape, const std::int64_t* strides, std::size_t rank) noexcept {
  for (std::size_t i = rank; i < 4; ++i) if (shape[i] || strides[i]) return false;
  return true;
}
bool row(const RuntimeTensorDescriptorV1& t, std::int64_t width,
         ScalarType dtype = ScalarType::bf16, std::size_t capacity = 1) noexcept {
  const auto scalar = dtype == ScalarType::bf16 ? 2U : 4U;
  return named(t.buffer_id) && t.dtype == dtype && t.rank == 2 &&
      t.bytes == capacity * static_cast<std::size_t>(width) * scalar &&
      t.shape[0] == static_cast<std::int64_t>(capacity) &&
      t.shape[1] == width && t.element_strides[0] == width && t.element_strides[1] == 1 &&
      tail(t.shape, t.element_strides, 2);
}
bool token(const RuntimeTensorDescriptorV1& t, std::size_t capacity = 1) noexcept {
  return named(t.buffer_id) && t.dtype == ScalarType::int64 && t.rank == 1 && t.bytes == capacity * 8 &&
      t.shape[0] == static_cast<std::int64_t>(capacity) &&
      t.element_strides[0] == 1 && tail(t.shape, t.element_strides, 1);
}
// Called only after checking the input pointer/count. The descriptor owns
// capacity; actual T remains per launch and does not alter any weight view.
std::size_t capacity(const ResidentNodeDescriptorV1& node) noexcept {
  return static_cast<std::size_t>(node.inputs[0].shape[0]);
}
unsigned capacity_bit(std::size_t value) noexcept {
  return value == 1 ? 1U : value == basic_batch_capacity ? 2U : 0U;
}
bool weight(const ResidentOperandDescriptorV1& t, bool gamma, std::int64_t rows) noexcept {
  const auto bytes = static_cast<std::size_t>(gamma ? 1 : rows) * basic_hidden_size * 2;
  return named(t.view_id) && t.dtype == ScalarType::bf16 && t.bytes == bytes &&
      t.offset % 16 == 0 && t.offset <= std::numeric_limits<std::size_t>::max() - bytes &&
      (gamma ? (t.rank == 1 && t.shape[0] == 2048 && t.element_strides[0] == 1 &&
                tail(t.shape, t.element_strides, 1))
             : (t.rank == 2 && t.shape[0] == rows && t.shape[1] == 2048 &&
                t.element_strides[0] == 2048 && t.element_strides[1] == 1 &&
                tail(t.shape, t.element_strides, 2)));
}
bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason) *reason = nullptr;
  if (!node || !named(node->operation_id) || !same(node->target_sm, "sm_121") ||
      operation(*node) == Operation::unsupported || node->workspace_alignment != 256)
    return reject(reason, "Qwen basic kernel/target/alignment differs");
  const auto op = operation(*node);
  const bool final = op == Operation::final_norm;
  const bool has_weight = op != Operation::greedy && op != Operation::top8;
  const bool has_state = norm(op) && !final;
  if (!node->inputs || node->input_count != (final ? 2U : 1U) ||
      !node->outputs || node->output_count != (op == Operation::top8 ? 2U : 1U) ||
      node->mutable_state_count != (has_state ? 1U : 0U) ||
      (has_state && !node->mutable_state) ||
      node->resident_operand_count != (has_weight ? 1U : 0U) ||
      (has_weight && !node->resident_operands))
    return reject(reason, "Qwen basic logical ports/workspace differ");
  const auto rows = capacity(*node);
  const auto workspace = linear(op) ? basic_linear_workspace_bytes :
      op == Operation::embedding && rows == basic_batch_capacity ? basic_embedding_batch_workspace_bytes : 0;
  if (!capacity_bit(rows) || node->workspace_bytes != workspace)
    return reject(reason, "Qwen basic capacity/workspace differs");
  bool accepted{};
  if (norm(op)) {
    accepted = row(node->inputs[0], 2048, ScalarType::bf16, rows) &&
        row(node->outputs[0], 2048, ScalarType::bf16, final ? 1 : rows) &&
        row(final ? node->inputs[1] : node->mutable_state[0], 2048, ScalarType::bf16, rows) &&
        weight(node->resident_operands[0], true, 1);
  } else if (op == Operation::embedding) {
    accepted = token(node->inputs[0], rows) && row(node->outputs[0], 2048, ScalarType::bf16, rows) &&
        weight(node->resident_operands[0], false, 151936);
  } else if (op == Operation::greedy) {
    accepted = row(node->inputs[0], 151936) && token(node->outputs[0]);
  } else if (op == Operation::top8) {
    accepted = row(node->inputs[0], 128, ScalarType::bf16, rows) &&
        row(node->outputs[0], 8, ScalarType::int32, rows) &&
        row(node->outputs[1], 8, ScalarType::fp32, rows);
  } else if (linear(op)) {
    const auto width = op == Operation::router_gate ? 128 : 151936;
    const auto linear_rows = op == Operation::lm_head ? 1 : rows;
    accepted = row(node->inputs[0], 2048, ScalarType::bf16, linear_rows) &&
        row(node->outputs[0], width, ScalarType::bf16, linear_rows) &&
        weight(node->resident_operands[0], false, width);
  }
  return accepted || reject(reason, "Qwen basic exact dtype/shape/stride/bytes differ");
}

constexpr std::size_t function_index(Operation op) noexcept {
  if (op == Operation::embedding) return 0;
  if (norm(op)) return 1;
  if (op == Operation::greedy) return 2;
  return 3;
}
struct CurrentContext final {
  CUcontext expected;
  bool pushed;
  explicit CurrentContext(void* value) noexcept : expected(static_cast<CUcontext>(value)) {
    CUcontext current{};
    pushed = cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected;
    if (pushed && cuCtxPushCurrent(expected) != CUDA_SUCCESS) std::terminate();
  }
  ~CurrentContext() noexcept {
    CUcontext popped{};
    if (pushed && (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != expected)) std::terminate();
  }
};
struct Instance final {
  const BasicActivationInput activation;
  std::array<unsigned, std::size(ids)> admitted_capacity{};
  std::size_t max_capacity{1}, gate_capacity{1};
  CUmodule module{};
  std::array<CUfunction, 6> functions{};
  cublasHandle_t handle{};
  std::mutex submission;
  explicit Instance(const BasicActivationInput& input) : activation(input) {}
  ~Instance() noexcept {
    if (!module && !handle) return;
    const CurrentContext context(activation.expected_context);
    // Runtime has drained every borrowed stream before destroy is called.
    if (handle && cublasDestroy(handle) != CUBLAS_STATUS_SUCCESS) std::terminate();
    if (module && cuModuleUnload(module) != CUDA_SUCCESS) std::terminate();
  }
};

// create owns the unpublished handle; launch holds Instance::submission. This
// is a native BF16 candidate, not a claim that cuBLAS matches the captured
// normal provider until Main compares the complete outputs.
bool gemm(Instance& instance, int width, int tokens, CUstream stream, void* workspace,
          const void* weight_pointer, const void* input, void* output) noexcept {
  const float alpha = 1.0F, beta = 0.0F;
  const bool ok = cublasSetStream(instance.handle, stream) == CUBLAS_STATUS_SUCCESS &&
      cublasSetWorkspace(instance.handle, workspace, basic_linear_workspace_bytes) == CUBLAS_STATUS_SUCCESS &&
      cublasGemmEx(instance.handle, CUBLAS_OP_T, CUBLAS_OP_N, width, tokens, 2048,
          &alpha, weight_pointer, CUDA_R_16BF, 2048, input, CUDA_R_16BF, 2048,
          &beta, output, CUDA_R_16BF, width, CUBLAS_COMPUTE_32F,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
  // Do not retain any Session stream/workspace. This is not GPU completion;
  // queued work still borrows them until Runtime observes its real event.
  if (cublasSetStream(instance.handle, nullptr) != CUBLAS_STATUS_SUCCESS ||
      cublasSetWorkspace(instance.handle, nullptr, 0) != CUBLAS_STATUS_SUCCESS) std::terminate();
  return ok;
}
struct Warmup final {
  void* expected_context;
  CUstream stream{};
  CUdeviceptr memory{};
  ~Warmup() noexcept {
    if (!stream && !memory) return;
    const CurrentContext context(expected_context);
    if (stream && cuStreamSynchronize(stream) != CUDA_SUCCESS) std::terminate();
    if (memory && cuMemFree(memory) != CUDA_SUCCESS) std::terminate();
    if (stream && cuStreamDestroy(stream) != CUDA_SUCCESS) std::terminate();
  }
};
bool prepare_blas(Instance& instance) noexcept {
  const auto selected = [&](Operation op) { return instance.admitted_capacity[static_cast<unsigned>(op)] != 0; };
  if (!selected(Operation::router_gate) && !selected(Operation::lm_head)) return true;
  if (cublasCreate(&instance.handle) != CUBLAS_STATUS_SUCCESS ||
      cublasSetMathMode(instance.handle, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS ||
      cublasSetPointerMode(instance.handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS) return false;
  const std::size_t width = selected(Operation::lm_head) ? 151936 : 128;
  const std::size_t input_bytes = instance.gate_capacity * 2048 * 2;
  const std::size_t weight_bytes = width * 2048 * 2;
  const std::size_t output_bytes = std::max(width, instance.gate_capacity * 128) * 2;
  const auto operand_bytes = input_bytes + weight_bytes + output_bytes;
  Warmup warm{instance.activation.expected_context};
  if (cuStreamCreate(&warm.stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
      cuMemAlloc(&warm.memory, basic_linear_workspace_bytes + operand_bytes) != CUDA_SUCCESS ||
      cuMemsetD8Async(warm.memory + basic_linear_workspace_bytes, 0, operand_bytes, warm.stream) != CUDA_SUCCESS)
    return false;
  for (const auto op : {Operation::router_gate, Operation::lm_head}) {
    if (!selected(op)) continue;
    const auto count = op == Operation::router_gate ? instance.gate_capacity : 1;
    // Every actual gate T is prepared before activation publication. Reuse
    // one temporary allocation and one explicit stream; there is no launch-
    // time shape cache, JIT, allocation or host loop over token GEMMs.
    for (std::size_t tokens = 1; tokens <= count; ++tokens) {
      if (!gemm(instance, op == Operation::router_gate ? 128 : 151936,
          static_cast<int>(tokens), warm.stream, reinterpret_cast<void*>(warm.memory),
          reinterpret_cast<void*>(warm.memory + basic_linear_workspace_bytes + input_bytes),
          reinterpret_cast<void*>(warm.memory + basic_linear_workspace_bytes),
          reinterpret_cast<void*>(warm.memory + basic_linear_workspace_bytes + input_bytes + weight_bytes))) return false;
    }
  }
  return true; // Warmup guard drains before it frees any temporary region.
}
void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (reason) *reason = nullptr;
  const auto* input = static_cast<const BasicActivationInput*>(opaque);
  if (!input || !input->expected_context || !input->context_owner.use_count() || !nodes || !count)
    return reject(reason, "Qwen basic activation requires owned context and selected nodes"), nullptr;
  std::array<unsigned, std::size(ids)> admitted_capacity{};
  unsigned selected_functions{};
  std::size_t max_capacity = 1, gate_capacity = 1;
  for (std::size_t i = 0; i < count; ++i) {
    if (!validate(nodes[i], reason)) return nullptr;
    const auto op = operation(*nodes[i]);
    const auto rows = capacity(*nodes[i]);
    admitted_capacity[static_cast<unsigned>(op)] |= capacity_bit(rows);
    max_capacity = std::max(max_capacity, rows);
    if (op == Operation::router_gate) gate_capacity = std::max(gate_capacity, rows);
    if (!linear(op)) selected_functions |= 1U << function_index(op);
    if (op == Operation::embedding && rows == basic_batch_capacity)
      selected_functions |= (1U << 4) | (1U << 5);
  }
  CUcontext current{};
  CUdevice device{};
  int major{}, minor{}, sms{};
  if (cuInit(0) != CUDA_SUCCESS || cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != input->expected_context || cuCtxGetDevice(&device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device) != CUDA_SUCCESS ||
      major != 12 || minor != 1 || sms != 48)
    return reject(reason, "Qwen basic activation requires current owned SM121/48-SM context"), nullptr;
  try {
    auto instance = std::make_unique<Instance>(*input);
    instance->admitted_capacity = admitted_capacity;
    instance->max_capacity = max_capacity;
    instance->gate_capacity = gate_capacity;
    constexpr const char* names[]{"qwen3_basic_embedding", "qwen3_basic_norm",
                                  "qwen3_basic_greedy", "qwen3_basic_top8",
                                  "qwen3_basic_embedding_validate", "qwen3_basic_embedding_rows"};
    for (std::size_t index = 0; index < std::size(names); ++index) {
      if (!(selected_functions & (1U << index))) continue;
      if (!instance->module && cuModuleLoadData(&instance->module, embedded::basic_cubin) != CUDA_SUCCESS)
        return reject(reason, "Qwen basic cubin load failed"), nullptr;
      if (cuModuleGetFunction(&instance->functions[index], instance->module, names[index]) != CUDA_SUCCESS ||
          cuFuncLoad(instance->functions[index]) != CUDA_SUCCESS)
        return reject(reason, "Qwen basic function preload failed"), nullptr;
    }
    if (!prepare_blas(*instance)) return reject(reason, "Qwen basic BLAS preparation/warmup failed"), nullptr;
    return instance.release();
  } catch (...) {
    reject(reason, "Qwen basic native activation exception");
    return nullptr;
  }
}
void destroy(void* value) noexcept { delete static_cast<Instance*>(value); }

bool launch_ranges(const ResidentLaunchV1& request, Operation op, std::size_t token_limit) noexcept {
  const auto& node = *request.descriptor;
  if (!request.tokens || request.tokens > token_limit || reinterpret_cast<std::uintptr_t>(request.stream) <= 2 ||
      !request.inputs || !request.outputs ||
      (node.mutable_state_count && !request.mutable_state) ||
      (node.resident_operand_count && !request.resident_operands)) return false;
  struct Range { std::uintptr_t begin; std::size_t bytes; bool writable; };
  std::array<Range, 7> ranges{};
  std::size_t count{};
  const auto append = [&](const void* p, std::size_t bytes, std::size_t alignment, bool writable) {
    const auto address = reinterpret_cast<std::uintptr_t>(p);
    if (!p || !bytes || address % alignment || address > std::numeric_limits<std::uintptr_t>::max() - bytes)
      return false;
    ranges[count++] = {address, bytes, writable};
    return true;
  };
  const auto alignment = [&](ScalarType type) -> std::size_t {
    if (linear(op)) return 16;
    return type == ScalarType::int64 ? 8 : type == ScalarType::bf16 ? 2 : 4;
  };
  for (std::size_t i = 0; i < node.input_count; ++i)
    if (!append(request.inputs[i], node.inputs[i].bytes, alignment(node.inputs[i].dtype), false)) return false;
  for (std::size_t i = 0; i < node.resident_operand_count; ++i)
    if (!append(request.resident_operands[i], node.resident_operands[i].bytes, alignment(ScalarType::bf16), false)) return false;
  for (std::size_t i = 0; i < node.output_count; ++i)
    if (!append(request.outputs[i], node.outputs[i].bytes, alignment(node.outputs[i].dtype), true)) return false;
  for (std::size_t i = 0; i < node.mutable_state_count; ++i)
    if (!append(request.mutable_state[i], node.mutable_state[i].bytes, 2, true)) return false;
  if (node.workspace_bytes && !append(request.workspace, node.workspace_bytes, 256, true)) return false;
  for (std::size_t a = 0; a < count; ++a) for (std::size_t b = a + 1; b < count; ++b) {
    if (!ranges[a].writable && !ranges[b].writable) continue;
    if (ranges[a].begin < ranges[b].begin + ranges[b].bytes &&
        ranges[b].begin < ranges[a].begin + ranges[a].bytes) return false;
  }
  return true;
}
std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto incompatible = static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto* instance = static_cast<Instance*>(opaque);
  if (!instance || !request || !request->descriptor) return invalid;
  if (!validate(request->descriptor, nullptr)) return incompatible;
  const auto op = operation(*request->descriptor);
  const auto rows = capacity(*request->descriptor);
  if (!(instance->admitted_capacity[static_cast<unsigned>(op)] & capacity_bit(rows))) return incompatible;
  const auto token_limit = op == Operation::lm_head || op == Operation::greedy ? instance->max_capacity : rows;
  if (!launch_ranges(*request, op, token_limit)) return invalid;
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != instance->activation.expected_context) return failure;
  if (linear(op)) {
    try {
      const std::lock_guard lock(instance->submission);
      return gemm(*instance, op == Operation::router_gate ? 128 : 151936,
          op == Operation::router_gate ? static_cast<int>(request->tokens) : 1,
          static_cast<CUstream>(request->stream), request->workspace, request->resident_operands[0],
          request->inputs[0], request->outputs[0]) ? static_cast<std::int32_t>(KernelStatusV1::success) : failure;
    } catch (...) { return failure; }
  }
  CUdeviceptr input = reinterpret_cast<std::uintptr_t>(request->inputs[0]);
  CUdeviceptr output = reinterpret_cast<std::uintptr_t>(request->outputs[0]);
  CUdeviceptr weight_pointer{}, residual{};
  auto function = instance->functions[function_index(op)];
  auto tokens = static_cast<unsigned>(request->tokens);
  unsigned mode{};
  std::array<void*, 5> arguments{};
  if (op == Operation::embedding) {
    weight_pointer = reinterpret_cast<std::uintptr_t>(request->resident_operands[0]);
    arguments = {&input, &weight_pointer, &output};
    if (tokens > 1) {
      residual = reinterpret_cast<std::uintptr_t>(request->workspace);
      arguments = {&input, &residual, &tokens};
      if (cuLaunchKernel(instance->functions[4], 1, 1, 1, 256, 1, 1, 0,
          static_cast<CUstream>(request->stream), arguments.data(), nullptr) != CUDA_SUCCESS) return failure;
      arguments = {&input, &weight_pointer, &output, &residual};
      function = instance->functions[5];
    }
  } else if (op == Operation::greedy) {
    arguments = {&input, &output};
  } else if (op == Operation::top8) {
    weight_pointer = reinterpret_cast<std::uintptr_t>(request->outputs[1]);
    arguments = {&input, &output, &weight_pointer};
  } else if (norm(op)) {
    mode = op == Operation::initialize ? 0U : op == Operation::final_norm ? 2U : 1U;
    residual = reinterpret_cast<std::uintptr_t>(mode == 2 ? request->inputs[1] : request->mutable_state[0]);
    if (mode == 2) {
      const auto offset = (request->tokens - 1) * basic_hidden_size * 2;
      input += offset; residual += offset;
    }
    weight_pointer = reinterpret_cast<std::uintptr_t>(request->resident_operands[0]);
    arguments = {&input, &residual, &weight_pointer, &output, &mode};
  } else return incompatible;
  return cuLaunchKernel(function, op == Operation::final_norm || op == Operation::greedy ? 1 : tokens, 1, 1,
                        op == Operation::top8 ? 32 : 256, 1, 1, 0,
                        static_cast<CUstream>(request->stream), arguments.data(), nullptr) == CUDA_SUCCESS
      ? static_cast<std::int32_t>(KernelStatusV1::success) : failure;
}
}
const ResidentKernelPluginV1& basic_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{kernel_plugin_abi_v1,
      "mirage.qwen3_moe.basic.native.v1", ids, std::size(ids), &validate, &create, &destroy, &launch, true};
  return plugin;
}
}
