#include "mirage/backends/glm_moe_dsa_resident/kw_plugin.hpp"

#include <cublas_v2.h>
#include <cuda.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <new>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {
constexpr const char* kKernelIds[]{"glm_moe_dsa.full_indexer_kw.v1"};
constexpr std::size_t kVendorWorkspace = 33554432;
constexpr std::size_t kCombinedRowBytes = 160 * 2;

constexpr std::size_t align256(std::size_t bytes) noexcept {
  return (bytes + 255) & ~std::size_t{255};
}
constexpr std::size_t workspace_bytes(std::size_t capacity) noexcept {
  return kVendorWorkspace + align256(capacity * kCombinedRowBytes);
}
constexpr unsigned capacity_bit(std::size_t capacity) noexcept {
  return capacity == 1 ? 1U : capacity == 2 ? 2U : 0U;
}
static_assert(workspace_bytes(1) == 33554944);
static_assert(workspace_bytes(2) == 33555200);

bool reject(const char** reason, const char* message) noexcept {
  if (reason != nullptr) *reason = message;
  return false;
}
bool named(const char* value) noexcept { return value != nullptr && value[0] != '\0'; }
bool same(const char* value, const char* expected) noexcept {
  return value != nullptr && std::strcmp(value, expected) == 0;
}
bool tensor(const RuntimeTensorDescriptorV1& value, std::int64_t width,
            std::int64_t capacity) noexcept {
  return named(value.buffer_id) &&
         value.bytes == static_cast<std::size_t>(capacity * width) * 2 &&
         value.dtype == ScalarType::bf16 && value.rank == 2 &&
         value.shape[0] == capacity && value.shape[1] == width &&
         value.shape[2] == 0 && value.shape[3] == 0 &&
         value.element_strides[0] == width && value.element_strides[1] == 1 &&
         value.element_strides[2] == 0 && value.element_strides[3] == 0;
}
bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr || !named(node->operation_id) ||
      !same(node->kernel_id, kKernelIds[0]) || !same(node->target_sm, "sm_121") ||
      node->workspace_alignment != 256) {
    return reject(reason, "KW kernel/target/workspace descriptor differs");
  }
  if (node->inputs == nullptr || node->input_count != 1 ||
      node->outputs == nullptr || node->output_count != 2 ||
      node->mutable_state_count != 0 || node->resident_operands == nullptr ||
      node->resident_operand_count != 1) {
    return reject(reason, "KW requires one input, two outputs, and one operand");
  }
  const auto capacity = node->inputs[0].shape[0];
  if ((capacity != 1 && capacity != 2) ||
      node->workspace_bytes != workspace_bytes(static_cast<std::size_t>(capacity)) ||
      !tensor(node->inputs[0], 6144, capacity) ||
      !tensor(node->outputs[0], 128, capacity) ||
      !tensor(node->outputs[1], 32, capacity)) {
    return reject(reason, "KW requires the exact BF16 C=1/C=2 runtime tensors");
  }
  const auto& weight = node->resident_operands[0];
  if (!named(weight.view_id) || weight.bytes != 1966080 ||
      weight.dtype != ScalarType::bf16 || weight.rank != 2 ||
      weight.shape[0] != 160 || weight.shape[1] != 6144 ||
      weight.shape[2] != 0 || weight.shape[3] != 0 ||
      weight.element_strides[0] != 6144 || weight.element_strides[1] != 1 ||
      weight.element_strides[2] != 0 || weight.element_strides[3] != 0 ||
      weight.offset % 16 != 0 ||
      weight.offset > std::numeric_limits<std::size_t>::max() - weight.bytes) {
    return reject(reason, "KW requires the finalized contiguous BF16[160,6144] weight");
  }
  return true;
}

struct OwnedContext final {
  CUcontext expected;
  bool pushed;

  explicit OwnedContext(void* context) noexcept : expected(static_cast<CUcontext>(context)) {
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
  const KwActivationInput activation;
  unsigned admitted_capacities{};
  cublasHandle_t handle{};
  // ponytail: one handle/short submission lock; multiple prewarmed handles only
  // if measured CPU submission contention justifies their native memory cost.
  std::mutex mutex;

  explicit Instance(const KwActivationInput& input) : activation(input) {}
  ~Instance() noexcept {
    if (handle == nullptr) return;
    const OwnedContext context(activation.expected_context);
    // Runtime has already drained every submitted stream. Do not lose a handle
    // or release its context owner after an unverified native cleanup failure.
    if (cublasDestroy(handle) != CUBLAS_STATUS_SUCCESS) std::terminate();
  }
};

// Caller owns the instance lock, or is still in create before publication.
bool gemm(cublasHandle_t handle, CUstream stream, CUdeviceptr workspace,
          const void* weight, const void* input, std::size_t tokens) noexcept {
  const float alpha = 1, beta = 0;
  const bool ok =
      cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS &&
      cublasSetWorkspace(handle, reinterpret_cast<void*>(workspace), kVendorWorkspace) == CUBLAS_STATUS_SUCCESS &&
      cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 160,
                   static_cast<int>(tokens), 6144,
                   &alpha, weight, CUDA_R_16BF, 6144, input, CUDA_R_16BF, 6144,
                   &beta, reinterpret_cast<void*>(workspace + kVendorWorkspace),
                   CUDA_R_16BF, 160, CUBLAS_COMPUTE_32F,
                   CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
  // cuBLAS 13.1 SetStream resets workspace unconditionally to its internal pool.
  // Thus no Session stream/workspace remains in the handle after submission,
  // including on error. Queued work still uses the original Runtime-owned
  // buffers; clearing handle state neither drains nor releases those buffers.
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
    // Even a failed vendor submission may have enqueued work. Never free its
    // operands/workspace or let activation rollback after an unproven drain.
    if (stream != nullptr && cuStreamSynchronize(stream) != CUDA_SUCCESS) std::terminate();
    if (memory != 0 && cuMemFree(memory) != CUDA_SUCCESS) std::terminate();
    if (stream != nullptr && cuStreamDestroy(stream) != CUDA_SUCCESS) std::terminate();
  }
};

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* input = static_cast<const KwActivationInput*>(opaque);
  if (input == nullptr || input->expected_context == nullptr ||
      input->context_owner.use_count() == 0 || nodes == nullptr || count == 0) {
    reject(reason, "KW activation requires an owned context and selected nodes");
    return nullptr;
  }
  for (std::size_t index = 0; index < count; ++index) {
    if (!validate(nodes[index], reason)) return nullptr;
  }
  unsigned admitted_capacities{};
  std::size_t max_capacity{};
  for (std::size_t index = 0; index < count; ++index) {
    const auto capacity = static_cast<std::size_t>(nodes[index]->inputs[0].shape[0]);
    admitted_capacities |= capacity_bit(capacity);
    max_capacity = std::max(max_capacity, capacity);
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
    reject(reason, "KW activation requires the current owned SM121/48-SM context");
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(*input);
    instance->admitted_capacities = admitted_capacities;
    if (cublasCreate(&instance->handle) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(instance->handle, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS ||
        cublasSetPointerMode(instance->handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS) {
      reject(reason, "KW native handle preparation failed");
      return nullptr;
    }
    {
      Warmup warm{input->expected_context};
      const auto warm_workspace = workspace_bytes(max_capacity);
      const auto input_bytes = max_capacity * 6144 * 2;
      const auto operand_bytes = input_bytes + 1966080;
      if (cuStreamCreate(&warm.stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
          cuMemAlloc(&warm.memory, warm_workspace + operand_bytes) != CUDA_SUCCESS ||
          cuMemsetD8Async(warm.memory + warm_workspace, 0, operand_bytes,
                          warm.stream) != CUDA_SUCCESS) {
        reject(reason, "KW fixed-shape native warmup failed");
        return nullptr;
      }
      // A C=2 node may launch T=1 or T=2. Prepare every admitted runtime
      // shape before publication so launch never discovers a new vendor path.
      for (std::size_t tokens = 1; tokens <= max_capacity; ++tokens) {
        if (!gemm(instance->handle, warm.stream, warm.memory,
                  reinterpret_cast<void*>(warm.memory + warm_workspace + input_bytes),
                  reinterpret_cast<void*>(warm.memory + warm_workspace), tokens)) {
          reject(reason, "KW fixed-shape native warmup failed");
          return nullptr;
        }
      }
    }
    return instance.release();
  } catch (const std::bad_alloc&) {
    reject(reason, "KW activation allocation failed");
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
  const auto capacity = static_cast<std::size_t>(request->descriptor->inputs[0].shape[0]);
  if (!(instance->admitted_capacities & capacity_bit(capacity)))
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  if (request->tokens == 0 || request->tokens > capacity ||
      request->stream == nullptr || request->inputs == nullptr ||
      request->outputs == nullptr || request->resident_operands == nullptr) return invalid;
  const void* pointers[]{request->inputs[0], request->outputs[0], request->outputs[1],
                        request->resident_operands[0], request->workspace};
  const std::size_t bytes[]{capacity * 12288, capacity * 256, capacity * 64,
                            1966080, request->descriptor->workspace_bytes};
  for (std::size_t index = 0; index < 5; ++index) {
    const auto begin = reinterpret_cast<std::uintptr_t>(pointers[index]);
    const std::size_t alignment = index == 4 ? 256 : 16;
    if (pointers[index] == nullptr || begin % alignment != 0 ||
        begin > std::numeric_limits<std::uintptr_t>::max() - bytes[index]) return invalid;
  }
  for (std::size_t left = 0; left < 5; ++left) {
    for (std::size_t right = left + 1; right < 5; ++right) {
      const auto first = reinterpret_cast<std::uintptr_t>(pointers[left]);
      const auto second = reinterpret_cast<std::uintptr_t>(pointers[right]);
      if (first < second + bytes[right] && second < first + bytes[left]) return invalid;
    }
  }
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != instance->activation.expected_context) return failure;

  const auto workspace = reinterpret_cast<CUdeviceptr>(request->workspace);
  const auto stream = static_cast<CUstream>(request->stream);
  const std::lock_guard lock(instance->mutex);
  if (!gemm(instance->handle, stream, workspace, request->resident_operands[0],
            request->inputs[0], request->tokens)) return failure;
  constexpr std::size_t offsets[]{0, 256};
  constexpr std::size_t row_bytes[]{256, 64};
  for (std::size_t index = 0; index < 2; ++index) {
    if (request->tokens == 1) {
      if (cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(request->outputs[index]),
                           workspace + kVendorWorkspace + offsets[index],
                           row_bytes[index], stream) != CUDA_SUCCESS) return failure;
      continue;
    }
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcDevice = workspace + kVendorWorkspace + offsets[index];
    copy.srcPitch = kCombinedRowBytes;
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstDevice = reinterpret_cast<CUdeviceptr>(request->outputs[index]);
    copy.dstPitch = row_bytes[index];
    copy.WidthInBytes = row_bytes[index];
    copy.Height = request->tokens;
    if (cuMemcpy2DAsync(&copy, stream) != CUDA_SUCCESS) return failure;
  }
  return static_cast<std::int32_t>(KernelStatusV1::success);
}
}  // namespace

const ResidentKernelPluginV1& kw_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "mirage.glm_moe_dsa.resident_kw.cublas.v1",
      kKernelIds, 1, &validate, &create, &destroy, &launch};
  return plugin;
}
}  // namespace mirage::backends::glm_moe_dsa_resident
