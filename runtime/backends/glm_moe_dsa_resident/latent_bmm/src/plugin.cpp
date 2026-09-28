#include "mirage/backends/glm_moe_dsa_resident/latent_bmm_plugin.hpp"

#include <cublas_v2.h>
#include <cuda.h>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <new>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {
constexpr const char* kIds[]{"glm_moe_dsa.q_latent_bmm.v1", "glm_moe_dsa.value_latent_bmm.v1"};
constexpr std::size_t kWorkspace = 33554432;
bool reject(const char** reason, const char* message) noexcept {
  if (reason != nullptr) *reason = message;
  return false;
}
bool named(const char* value) noexcept { return value != nullptr && value[0] != '\0'; }
bool same(const char* value, const char* expected) noexcept {
  return value != nullptr && std::strcmp(value,expected) == 0;
}
int kind(const char* id) noexcept { return same(id,kIds[0]) ? 0 : same(id,kIds[1]) ? 1 : -1; }
bool tensor(const RuntimeTensorDescriptorV1& value, std::int64_t width, std::int64_t capacity) noexcept {
  return (capacity == 1 || capacity == 2) && named(value.buffer_id) &&
         value.bytes == static_cast<std::size_t>(capacity*128*width) &&
         value.dtype == ScalarType::bf16 && value.rank == 3 &&
         value.shape[0] == capacity && value.shape[1] == 64 && value.shape[2] == width && value.shape[3] == 0 &&
         value.element_strides[0] == 64*width && value.element_strides[1] == width &&
         value.element_strides[2] == 1 && value.element_strides[3] == 0;
}
bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr || !named(node->operation_id) || kind(node->kernel_id) < 0 ||
      !same(node->target_sm,"sm_121") || node->workspace_bytes != kWorkspace || node->workspace_alignment != 256)
    return reject(reason,"BMM kernel/target/workspace descriptor differs");
  const bool value = kind(node->kernel_id) == 1;
  if (node->inputs == nullptr || node->input_count != 1 || node->outputs == nullptr || node->output_count != 1 ||
      node->mutable_state_count != 0 || node->resident_operands == nullptr || node->resident_operand_count != 1 ||
      !tensor(node->inputs[0],value ? 512 : 256,node->inputs[0].shape[0]) ||
      !tensor(node->outputs[0],value ? 256 : 512,node->inputs[0].shape[0]))
    return reject(reason,"BMM requires exact BF16 capacity-1/2 runtime tensors");
  const auto& weight = node->resident_operands[0];
  const std::int64_t k = value ? 512 : 192, m = value ? 256 : 512;
  if (!named(weight.view_id) || weight.dtype != ScalarType::bf16 || weight.rank != 3 ||
      weight.bytes != static_cast<std::size_t>(128*k*m) ||
      weight.shape[0] != 64 || weight.shape[1] != k || weight.shape[2] != m || weight.shape[3] != 0 ||
      weight.element_strides[0] != k*m || weight.element_strides[1] != m ||
      weight.element_strides[2] != 1 || weight.element_strides[3] != 0 || weight.offset%16 != 0 ||
      weight.offset > std::numeric_limits<std::size_t>::max()-weight.bytes)
    return reject(reason,"BMM requires the finalized contiguous BF16 Resident operand");
  return true;
}

// Same owned-context cleanup rule as KW: never return ownership after an
// unproven native cleanup or context restoration failure.
struct OwnedContext {
  CUcontext expected;
  bool pushed;
  explicit OwnedContext(void* context) noexcept : expected(static_cast<CUcontext>(context)) {
    CUcontext current{};
    pushed = cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected;
    if (pushed && cuCtxPushCurrent(expected) != CUDA_SUCCESS) std::terminate();
  }
  ~OwnedContext() noexcept {
    CUcontext popped{};
    if (pushed && (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != expected)) std::terminate();
  }
};
struct Instance {
  const LatentBmmActivationInput activation;
  const int prepared_capacity;
  cublasHandle_t handle{};
  // ponytail: one prepared handle/short submission lock; no speculative pool.
  std::mutex mutex;
  Instance(const LatentBmmActivationInput& input, int capacity)
      : activation(input), prepared_capacity(capacity) {}
  ~Instance() noexcept {
    if (handle == nullptr) return;
    const OwnedContext context(activation.expected_context);
    if (cublasDestroy(handle) != CUBLAS_STATUS_SUCCESS) std::terminate();
  }
};

// Caller owns the lock, or is still preparing the unpublished instance.
bool gemm(cublasHandle_t handle, bool value, int tokens, CUstream stream, void* workspace,
          const void* weight, const void* input, void* output) noexcept {
  const int m = value ? 256 : 512, k = value ? 512 : 192;
  // Actual M2 inputs are token-major; write Plan's token-major output directly.
  // Keep the qualified M1 leading dimensions when the second column is absent.
  const int ldb = tokens == 1 ? k : (value ? 32768 : 16384);
  const int ldc = tokens == 1 ? m : 64*m;
  const float alpha = 1, beta = 0;
  const bool ok =
      cublasSetStream(handle,stream) == CUBLAS_STATUS_SUCCESS &&
      cublasSetWorkspace(handle,workspace,kWorkspace) == CUBLAS_STATUS_SUCCESS &&
      cublasGemmStridedBatchedEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,m,tokens,k,&alpha,
          weight,CUDA_R_16BF,m,static_cast<long long>(m)*k,
          input,CUDA_R_16BF,ldb,value ? 512 : 256,&beta,output,CUDA_R_16BF,ldc,m,
          64,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
  // cuBLAS SetStream resets its workspace, including when stream is nullptr.
  // Remove borrowed bindings on every return path; queued work still belongs
  // to Runtime's original stream/completion fence and keeps its buffers alive.
  if (cublasSetStream(handle,nullptr) != CUBLAS_STATUS_SUCCESS) std::terminate();
  return ok;
}
struct Warmup {
  void* expected_context;
  CUstream stream{};
  CUdeviceptr memory{};
  ~Warmup() noexcept {
    if (stream == nullptr && memory == 0) return;
    const OwnedContext context(expected_context);
    if (stream != nullptr && cuStreamSynchronize(stream) != CUDA_SUCCESS) std::terminate();
    if (memory != 0 && cuMemFree(memory) != CUDA_SUCCESS) std::terminate();
    if (stream != nullptr && cuStreamDestroy(stream) != CUDA_SUCCESS) std::terminate();
  }
};
void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* input = static_cast<const LatentBmmActivationInput*>(opaque);
  if (input == nullptr || input->expected_context == nullptr || input->context_owner.use_count() == 0 ||
      nodes == nullptr || count == 0) {
    reject(reason,"BMM activation requires an owned context and selected nodes"); return nullptr;
  }
  int capacity = 1;
  for (std::size_t i = 0; i < count; ++i) {
    if (!validate(nodes[i],reason)) return nullptr;
    if (nodes[i]->inputs[0].shape[0] == 2) capacity = 2;
  }
  CUcontext current{};
  CUdevice device{};
  int major{}, minor{}, sms{};
  if (cuInit(0) != CUDA_SUCCESS || cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != input->expected_context || cuCtxGetDevice(&device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,device) != CUDA_SUCCESS ||
      major != 12 || minor != 1 || sms != 48) {
    reject(reason,"BMM activation requires the current owned SM121/48-SM context"); return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(*input,capacity);
    if (cublasCreate(&instance->handle) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(instance->handle,CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS ||
        cublasSetPointerMode(instance->handle,CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS) {
      reject(reason,"BMM native handle preparation failed"); return nullptr;
    }
    {
      Warmup warm{input->expected_context};
      const std::size_t input_bytes = capacity*65536, output_bytes = input_bytes;
      constexpr std::size_t weight_bytes = 16777216;
      if (cuStreamCreate(&warm.stream,CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
          cuMemAlloc(&warm.memory,kWorkspace+input_bytes+weight_bytes+output_bytes) != CUDA_SUCCESS ||
          cuMemsetD8Async(warm.memory+kWorkspace,0,input_bytes+weight_bytes,warm.stream) != CUDA_SUCCESS) {
        reject(reason,"BMM warmup allocation/initialization failed"); return nullptr;
      }
      // Prepare every allowed actual token count before publishing the instance.
      for (int tokens = 1; tokens <= capacity; ++tokens) {
        for (bool value : {false,true}) {
          if (!gemm(instance->handle,value,tokens,warm.stream,reinterpret_cast<void*>(warm.memory),
                  reinterpret_cast<void*>(warm.memory+kWorkspace+input_bytes),
                  reinterpret_cast<void*>(warm.memory+kWorkspace),
                  reinterpret_cast<void*>(warm.memory+kWorkspace+input_bytes+weight_bytes))) {
            reject(reason,"BMM fixed-shape native warmup failed"); return nullptr;
          }
        }
      }
    }
    return instance.release();
  } catch (const std::bad_alloc&) {
    reject(reason,"BMM activation allocation failed"); return nullptr;
  }
}
void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }
std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto* instance = static_cast<Instance*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr) return invalid;
  if (!validate(request->descriptor,nullptr)) return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  if (request->descriptor->inputs[0].shape[0] > instance->prepared_capacity)
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  if (request->tokens < 1 || request->tokens > static_cast<std::uint64_t>(request->descriptor->inputs[0].shape[0]) ||
      request->stream == nullptr || request->inputs == nullptr ||
      request->outputs == nullptr || request->resident_operands == nullptr) return invalid;
  const auto& node = *request->descriptor;
  const void* pointers[]{request->inputs[0],request->resident_operands[0],request->outputs[0],request->workspace};
  const std::size_t bytes[]{node.inputs[0].bytes,node.resident_operands[0].bytes,node.outputs[0].bytes,kWorkspace};
  for (std::size_t i = 0; i < 4; ++i) {
    const auto begin = reinterpret_cast<std::uintptr_t>(pointers[i]);
    if (pointers[i] == nullptr || begin%(i == 3 ? 256 : 16) != 0 ||
        begin > std::numeric_limits<std::uintptr_t>::max()-bytes[i]) return invalid;
  }
  for (std::size_t left = 0; left < 4; ++left) {
    for (std::size_t right = left+1; right < 4; ++right) {
      if (left < 2 && right < 2) continue;  // immutable read/read sharing is legal
      const auto a = reinterpret_cast<std::uintptr_t>(pointers[left]);
      const auto b = reinterpret_cast<std::uintptr_t>(pointers[right]);
      if (a < b+bytes[right] && b < a+bytes[left]) return invalid;
    }
  }
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != instance->activation.expected_context) return failure;
  const std::lock_guard lock(instance->mutex);
  return gemm(instance->handle,kind(node.kernel_id) == 1,static_cast<int>(request->tokens),static_cast<CUstream>(request->stream),
              request->workspace,request->resident_operands[0],request->inputs[0],request->outputs[0])
             ? static_cast<std::int32_t>(KernelStatusV1::success) : failure;
}
}  // namespace

const ResidentKernelPluginV1& latent_bmm_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1,"mirage.glm_moe_dsa.resident_latent_bmm.cublas.v1",
      kIds,2,&validate,&create,&destroy,&launch};
  return plugin;
}
}  // namespace mirage::backends::glm_moe_dsa_resident
