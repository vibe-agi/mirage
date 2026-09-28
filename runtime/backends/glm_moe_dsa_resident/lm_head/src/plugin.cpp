#include "mirage/backends/glm_moe_dsa_resident/lm_head_plugin.hpp"

#include <cublas_v2.h>
#include <cuda.h>

#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <new>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {
constexpr const char* kKernelIds[]{"glm_moe_dsa.lm_head_logits.v1"};
constexpr std::size_t kWorkspace = 33554432;
constexpr std::size_t kInputBytes = 12288, kOutputBytes = 309760, kWeightBytes = 1903165440;

bool reject(const char** reason, const char* message) noexcept {
  if (reason != nullptr) *reason = message;
  return false;
}
bool named(const char* value) noexcept { return value != nullptr && value[0] != '\0'; }
bool same(const char* value, const char* expected) noexcept {
  return value != nullptr && std::strcmp(value, expected) == 0;
}
bool tensor(const RuntimeTensorDescriptorV1& value, std::int64_t width) noexcept {
  return named(value.buffer_id) && value.bytes == static_cast<std::size_t>(width) * 2 &&
         value.dtype == ScalarType::bf16 && value.rank == 2 &&
         value.shape[0] == 1 && value.shape[1] == width &&
         value.shape[2] == 0 && value.shape[3] == 0 &&
         value.element_strides[0] == width && value.element_strides[1] == 1 &&
         value.element_strides[2] == 0 && value.element_strides[3] == 0;
}
bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr || !named(node->operation_id) ||
      !same(node->kernel_id, kKernelIds[0]) || !same(node->target_sm, "sm_121") ||
      node->workspace_bytes != kWorkspace || node->workspace_alignment != 256)
    return reject(reason, "LM-head kernel/target/workspace descriptor differs");
  if (node->inputs == nullptr || node->input_count != 1 || node->outputs == nullptr ||
      node->output_count != 1 || node->mutable_state_count != 0 ||
      node->resident_operands == nullptr || node->resident_operand_count != 1 ||
      !tensor(node->inputs[0], 6144) || !tensor(node->outputs[0], 154880))
    return reject(reason, "LM-head requires the exact BF16 M1 input and complete logits");
  const auto& weight = node->resident_operands[0];
  if (!named(weight.view_id) || weight.bytes != kWeightBytes ||
      weight.dtype != ScalarType::bf16 || weight.rank != 2 ||
      weight.shape[0] != 154880 || weight.shape[1] != 6144 ||
      weight.shape[2] != 0 || weight.shape[3] != 0 ||
      weight.element_strides[0] != 6144 || weight.element_strides[1] != 1 ||
      weight.element_strides[2] != 0 || weight.element_strides[3] != 0 ||
      weight.offset % 16 != 0 ||
      weight.offset > std::numeric_limits<std::size_t>::max() - weight.bytes)
    return reject(reason, "LM-head requires contiguous BF16[154880,6144] Resident weight");
  return true;
}

// Same private context/rollback pattern as the reviewed KW backend. No Runtime
// or model-family routing is added to the public Plugin ABI.
struct OwnedContext final {
  CUcontext expected;
  bool pushed;
  explicit OwnedContext(void* value) noexcept : expected(static_cast<CUcontext>(value)) {
    CUcontext current{};
    pushed = cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected;
    if (pushed && cuCtxPushCurrent(expected) != CUDA_SUCCESS) std::terminate();
  }
  ~OwnedContext() noexcept {
    CUcontext popped{};
    if (pushed && (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != expected))
      std::terminate();
  }
};

struct Instance final {
  const LmHeadActivationInput activation;
  cublasHandle_t handle{};
  std::mutex mutex;
  explicit Instance(const LmHeadActivationInput& input) : activation(input) {}
  ~Instance() noexcept {
    if (handle == nullptr) return;
    const OwnedContext context(activation.expected_context);
    // The Runtime drains all borrowed streams before destroying the instance.
    if (cublasDestroy(handle) != CUBLAS_STATUS_SUCCESS) std::terminate();
  }
};

// Caller holds the submission lock, or create has not yet published the instance.
bool gemm(cublasHandle_t handle, CUstream stream, void* workspace,
          const void* weight, const void* input, void* output) noexcept {
  // Candidate scalar values; the vendor log records addresses, so the separate
  // native numerical gate must validate these against the full BF16 logits.
  const float alpha = 1, beta = 0;
  const bool ok =
      cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS &&
      cublasSetWorkspace(handle, workspace, kWorkspace) == CUBLAS_STATUS_SUCCESS &&
      cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 154880, 1, 6144,
                   &alpha, weight, CUDA_R_16BF, 6144, input, CUDA_R_16BF, 6144,
                   &beta, output, CUDA_R_16BF, 154880, CUBLAS_COMPUTE_32F,
                   CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
  // Pinned cuBLAS 13.1 SetStream resets workspace to its internal pool. Clear
  // both borrowed bindings even after a failed submission; this does NOT drain
  // queued work or release the Runtime-owned buffers it still references.
  if (cublasSetStream(handle, nullptr) != CUBLAS_STATUS_SUCCESS) std::terminate();
  return ok;
}

struct Warmup final {
  void* expected_context;
  CUstream stream{};
  CUdeviceptr memory{};
  ~Warmup() noexcept {
    if (stream == nullptr && memory == 0) return;
    const OwnedContext context(expected_context);
    // An error can follow a partial enqueue. No temporary memory or owner may
    // retire until the actual warmup stream has been proven quiescent.
    if (stream != nullptr && cuStreamSynchronize(stream) != CUDA_SUCCESS) std::terminate();
    if (memory != 0 && cuMemFree(memory) != CUDA_SUCCESS) std::terminate();
    if (stream != nullptr && cuStreamDestroy(stream) != CUDA_SUCCESS) std::terminate();
  }
};

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* input = static_cast<const LmHeadActivationInput*>(opaque);
  if (input == nullptr || input->expected_context == nullptr ||
      input->context_owner.use_count() == 0 || nodes == nullptr || count == 0) {
    reject(reason, "LM-head activation requires an owned context and selected nodes");
    return nullptr;
  }
  for (std::size_t index = 0; index < count; ++index) {
    if (!validate(nodes[index], reason)) return nullptr;
  }
  CUcontext current{};
  CUdevice device{};
  int major{}, minor{}, sms{};
  if (cuInit(0) != CUDA_SUCCESS || cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != input->expected_context || cuCtxGetDevice(&device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device) != CUDA_SUCCESS ||
      major != 12 || minor != 1 || sms != 48) {
    reject(reason, "LM-head activation requires the current owned SM121/48-SM context");
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(*input);
    if (cublasCreate(&instance->handle) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(instance->handle, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS ||
        cublasSetPointerMode(instance->handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS) {
      reject(reason, "LM-head native handle preparation failed");
      return nullptr;
    }
    {
      Warmup warm{input->expected_context};
      constexpr auto operand_bytes = kInputBytes + kWeightBytes + kOutputBytes;
      if (cuStreamCreate(&warm.stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
          cuMemAlloc(&warm.memory, kWorkspace + operand_bytes) != CUDA_SUCCESS ||
          cuMemsetD8Async(warm.memory + kWorkspace, 0, operand_bytes, warm.stream) != CUDA_SUCCESS ||
          !gemm(instance->handle, warm.stream, reinterpret_cast<void*>(warm.memory),
                reinterpret_cast<void*>(warm.memory + kWorkspace + kInputBytes),
                reinterpret_cast<void*>(warm.memory + kWorkspace),
                reinterpret_cast<void*>(warm.memory + kWorkspace + kInputBytes + kWeightBytes))) {
        reject(reason, "LM-head fixed-shape native warmup failed");
        return nullptr;
      }
    }
    return instance.release();
  } catch (const std::bad_alloc&) {
    reject(reason, "LM-head activation allocation failed");
    return nullptr;
  }
}

void destroy(void* instance) noexcept { delete static_cast<Instance*>(instance); }

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto* instance = static_cast<Instance*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr) return invalid;
  if (!validate(request->descriptor, nullptr))
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  // 0/1/2 are null/legacy/per-thread special streams, not the Runtime's owned
  // nonblocking Session stream. Reject before any submission or handle binding.
  if (request->tokens != 1 || reinterpret_cast<std::uintptr_t>(request->stream) <= 2 ||
      request->inputs == nullptr || request->outputs == nullptr ||
      request->resident_operands == nullptr) return invalid;
  const void* pointers[]{request->inputs[0], request->outputs[0],
                        request->resident_operands[0], request->workspace};
  constexpr std::size_t bytes[]{kInputBytes, kOutputBytes, kWeightBytes, kWorkspace};
  for (std::size_t index = 0; index < 4; ++index) {
    const auto begin = reinterpret_cast<std::uintptr_t>(pointers[index]);
    const std::size_t alignment = index == 3 ? 256 : 16;
    if (pointers[index] == nullptr || begin % alignment != 0 ||
        begin > std::numeric_limits<std::uintptr_t>::max() - bytes[index]) return invalid;
  }
  for (std::size_t left = 0; left < 4; ++left) {
    for (std::size_t right = left + 1; right < 4; ++right) {
      const auto a = reinterpret_cast<std::uintptr_t>(pointers[left]);
      const auto b = reinterpret_cast<std::uintptr_t>(pointers[right]);
      if (a < b + bytes[right] && b < a + bytes[left]) return invalid;
    }
  }
  const std::lock_guard lock(instance->mutex);
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != instance->activation.expected_context) return failure;
  return gemm(instance->handle, static_cast<CUstream>(request->stream), request->workspace,
              request->resident_operands[0], request->inputs[0], request->outputs[0])
      ? static_cast<std::int32_t>(KernelStatusV1::success) : failure;
}
}  // namespace

const ResidentKernelPluginV1& lm_head_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "mirage.glm_moe_dsa.resident_lm_head.cublas.v1",
      kKernelIds, 1, &validate, &create, &destroy, &launch};
  return plugin;
}
}  // namespace mirage::backends::glm_moe_dsa_resident
