#include "mirage/backends/deepseek_v4_ffn/plugin.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cublas_v2.h>

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <string_view>
#include <utility>

namespace mirage::backends::deepseek_v4_ffn {
namespace {
constexpr int hidden = 4096, experts = 256, top_k = 6, vocab = 129280;
constexpr float route_scale = 1.5F;
constexpr std::size_t blas_bytes = 4 * 1024 * 1024;
constexpr std::size_t workspace_bytes = blas_bytes + hidden * sizeof(float) +
                                         2 * experts * sizeof(float);
constexpr std::size_t learned_workspace_bytes =
    workspace_bytes + experts * sizeof(float);
constexpr char hash_id[] = "deepseek_v4.hash_router.v1";
constexpr char learned_id[] = "deepseek_v4.learned_router.v1";
constexpr const char* kernel_ids[] = {hash_id, learned_id};

bool reject(const char** reason, const char* text) noexcept {
  if (reason) *reason = text;
  return false;
}
bool same(const char* a, const char* b) noexcept {
  return a && b && std::strcmp(a, b) == 0;
}
bool tail(const std::int64_t* shape, const std::int64_t* strides,
          std::size_t start) noexcept {
  for (std::size_t i = start; i < 4; ++i)
    if (shape[i] || strides[i]) return false;
  return true;
}
template <typename View>
bool matrix(const View& value, ScalarType dtype, int rows, int columns) noexcept {
  return value.dtype == dtype && value.rank == 2 &&
         value.bytes == std::size_t(rows) * columns *
                            (dtype == ScalarType::bf16 ? 2U :
                             dtype == ScalarType::int64 ? 8U : 4U) &&
         value.shape[0] == rows && value.shape[1] == columns &&
         value.element_strides[0] == columns && value.element_strides[1] == 1 &&
         tail(value.shape, value.element_strides, 2);
}
template <typename View>
bool vector(const View& value, ScalarType dtype, int elements) noexcept {
  return value.dtype == dtype && value.rank == 1 &&
         value.bytes == std::size_t(elements) * 4 &&
         value.shape[0] == elements && value.element_strides[0] == 1 &&
         tail(value.shape, value.element_strides, 1);
}
int layer_id(const char* operation) noexcept {
  if (!operation) return -1;
  const std::string_view value(operation);
  constexpr std::string_view prefix = "layer.", suffix = ".router";
  if (!value.starts_with(prefix) || !value.ends_with(suffix)) return -1;
  const auto digits = value.substr(prefix.size(),
                                   value.size() - prefix.size() - suffix.size());
  int layer{-1};
  const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), layer);
  return parsed.ec == std::errc{} &&
                 parsed.ptr == digits.data() + digits.size() &&
                 layer >= 0 && layer < 43 ? layer : -1;
}
bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason) *reason = nullptr;
  const auto layer = node ? layer_id(node->operation_id) : -1;
  const bool learned = node && same(node->kernel_id, learned_id);
  const bool hash = node && same(node->kernel_id, hash_id);
  if (!node || layer < 0 || (!hash && !learned) ||
      hash != (layer < 3) || !same(node->target_sm, "sm_121") ||
      node->workspace_bytes != (learned ? learned_workspace_bytes
                                        : workspace_bytes) ||
      node->workspace_alignment != 256 ||
      !node->inputs || node->input_count != 2 ||
      !node->outputs || node->output_count != 2 ||
      node->mutable_state_count || node->resident_operand_count != 2 ||
      !node->resident_operands ||
      !matrix(node->inputs[0], ScalarType::bf16, 1, hidden) ||
      node->inputs[1].dtype != ScalarType::int64 ||
      node->inputs[1].rank != 1 || node->inputs[1].bytes != sizeof(std::int64_t) ||
      node->inputs[1].shape[0] != 1 || node->inputs[1].element_strides[0] != 1 ||
      !tail(node->inputs[1].shape, node->inputs[1].element_strides, 1) ||
      !matrix(node->outputs[0], ScalarType::int32, 1, top_k) ||
      !matrix(node->outputs[1], ScalarType::fp32, 1, top_k) ||
      !matrix(node->resident_operands[0], ScalarType::fp32, experts, hidden) ||
      !(hash ? matrix(node->resident_operands[1], ScalarType::int64,
                      vocab, top_k)
              : vector(node->resident_operands[1], ScalarType::fp32,
                       experts)) ||
      node->resident_operands[0].offset % 256 ||
      node->resident_operands[1].offset % 256)
    return reject(reason, "V4 Router Plan descriptor differs");
  return true;
}

__global__ void input_fp32(const __nv_bfloat16* input, float* output) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < hidden) output[i] = __bfloat162float(input[i]);
}
__global__ void sqrtsoftplus(const float* logits, float* scores) {
  const int i = threadIdx.x;
  const float x = logits[i];
  scores[i] = sqrtf(x > 20.0F ? x : log1pf(expf(x)));
}
__global__ void hash_route(const float* scores, const std::int64_t* table,
                           const std::int64_t* token, std::int32_t* ids,
                           float* weights) {
  if (threadIdx.x != 0) return;
  const auto t = token[0];
  if (t < 0 || t >= vocab) {
    asm("trap;");  // Invalid caller input poisons this CUDA context; fail closed.
    return;
  }
  float selected[top_k];
  for (int i = 0; i < top_k; ++i) {
    const auto id = table[t * top_k + i];
    if (id < 0 || id >= experts) {
      asm("trap;");
      return;
    }
    for (int previous = 0; previous < i; ++previous) {
      if (ids[previous] == id) {
        asm("trap;");
        return;
      }
    }
    ids[i] = static_cast<std::int32_t>(id);
    selected[i] = scores[id];
    if (!isfinite(selected[i])) {
      asm("trap;");
      return;
    }
  }
  const float sum = ((selected[0] + selected[4]) + selected[2]) +
                    ((selected[1] + selected[5]) + selected[3]);
  if (!(sum > 0.0F) || !isfinite(sum)) {
    asm("trap;");
    return;
  }
  for (int i = 0; i < top_k; ++i)
    weights[i] = selected[i] / sum * route_scale;
}
__global__ void learned_route(const float* logits, const float* bias,
                              float* scores, float* selection_scores,
                              std::int32_t* ids, float* weights) {
  __shared__ int selected_ids[top_k];
  if (threadIdx.x == 0) {
    float best[top_k] = {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F,
                         -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F};
    int best_ids[top_k] = {-1, -1, -1, -1, -1, -1};
    for (int expert = 0; expert < experts; ++expert) {
      const float x = logits[expert];
      const float score = sqrtf(x > 20.0F ? x : log1pf(expf(x)));
      const float selected = score + bias[expert];
      scores[expert] = score;
      selection_scores[expert] = selected;
      for (int slot = 0; slot < top_k; ++slot) {
        if (selected > best[slot]) {
          for (int move = top_k - 1; move > slot; --move) {
            best[move] = best[move - 1];
            best_ids[move] = best_ids[move - 1];
          }
          best[slot] = selected;
          best_ids[slot] = expert;
          break;
        }
      }
    }
    for (int slot = 0; slot < top_k; ++slot) {
      selected_ids[slot] = best_ids[slot];
      ids[slot] = best_ids[slot];
    }
  }
  __syncthreads();
  const int lane = static_cast<int>(threadIdx.x);
  float total = lane < top_k ? scores[selected_ids[lane]] : 0.0F;
  for (int offset = 16; offset > 0; offset >>= 1)
    total += __shfl_down_sync(0xffffffffU, total, offset);
  if (lane == 0)
    for (int slot = 0; slot < top_k; ++slot)
      weights[slot] = scores[selected_ids[slot]] /
                      (total + 1.0e-20F) * route_scale;
}

struct Instance final {
  ActivationInput activation;
  cublasHandle_t blas{};
  std::mutex submission;
  explicit Instance(const ActivationInput& input) : activation(input) {}
  ~Instance() noexcept {
    CUcontext current{}, popped{};
    const auto expected = static_cast<CUcontext>(activation.expected_context);
    const bool pushed = cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
                        current != expected;
    if (pushed && cuCtxPushCurrent(expected) != CUDA_SUCCESS) std::terminate();
    if (blas && cublasDestroy(blas) != CUBLAS_STATUS_SUCCESS) std::terminate();
    if (pushed && (cuCtxPopCurrent(&popped) != CUDA_SUCCESS ||
                   popped != expected)) std::terminate();
  }
};
bool current_device(void* expected) noexcept {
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
void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (reason) *reason = nullptr;
  const auto* activation = static_cast<const ActivationInput*>(opaque);
  if (!activation || !activation->context_owner ||
      !current_device(activation->expected_context) || !nodes ||
      count == 0 || count > 43) {
    reject(reason, "V4 Router activation differs");
    return nullptr;
  }
  std::array<bool, 43> seen{};
  for (std::size_t i = 0; i < count; ++i) {
    if (!validate(nodes[i], reason)) return nullptr;
    const auto layer = layer_id(nodes[i]->operation_id);
    if (seen[layer]) {
      reject(reason, "V4 Router layer is duplicated");
      return nullptr;
    }
    seen[layer] = true;
  }
  try {
    auto instance = std::make_unique<Instance>(*activation);
    cudaFuncAttributes attributes{};
    if (cudaFuncGetAttributes(&attributes, input_fp32) != cudaSuccess ||
        cudaFuncGetAttributes(&attributes, sqrtsoftplus) != cudaSuccess ||
        cudaFuncGetAttributes(&attributes, hash_route) != cudaSuccess ||
        cudaFuncGetAttributes(&attributes, learned_route) != cudaSuccess ||
        cublasCreate(&instance->blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(instance->blas, CUBLAS_PEDANTIC_MATH) !=
            CUBLAS_STATUS_SUCCESS) {
      reject(reason, "V4 Router native preload failed");
      return nullptr;
    }
    return instance.release();
  } catch (...) {
    reject(reason, "V4 Router activation exception");
    return nullptr;
  }
}
void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }

bool range(const void* pointer, std::size_t bytes,
           std::size_t alignment) noexcept {
  const auto address = reinterpret_cast<std::uintptr_t>(pointer);
  return address && bytes && address % alignment == 0 &&
         address <= std::numeric_limits<std::uintptr_t>::max() - bytes;
}
bool overlap(const void* a, std::size_t a_bytes,
             const void* b, std::size_t b_bytes) noexcept {
  const auto left = reinterpret_cast<std::uintptr_t>(a);
  const auto right = reinterpret_cast<std::uintptr_t>(b);
  return left < right + b_bytes && right < left + a_bytes;
}
std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto* instance = static_cast<Instance*>(opaque);
  const bool learned = request && request->descriptor &&
                       same(request->descriptor->kernel_id, learned_id);
  const auto actual_workspace = learned ? learned_workspace_bytes
                                        : workspace_bytes;
  if (!instance || !request || !validate(request->descriptor, nullptr) ||
      !current_device(instance->activation.expected_context) ||
      request->tokens != 1 || !request->inputs || !request->outputs ||
      !request->resident_operands || !request->stream ||
      !range(request->inputs[0], hidden * 2, 2) ||
      !range(request->inputs[1], 8, 8) ||
      !range(request->outputs[0], top_k * 4, 4) ||
      !range(request->outputs[1], top_k * 4, 4) ||
      !range(request->resident_operands[0], std::size_t(experts) * hidden * 4, 256) ||
      !range(request->resident_operands[1], learned ? experts * 4U
                                                   : std::size_t(vocab) * top_k * 8,
             256) ||
      !range(request->workspace, actual_workspace, 256))
    return invalid;
  const std::array<std::pair<const void*, std::size_t>, 7> spans{{
      {request->inputs[0], hidden * 2}, {request->inputs[1], 8},
      {request->outputs[0], top_k * 4}, {request->outputs[1], top_k * 4},
      {request->resident_operands[0], std::size_t(experts) * hidden * 4},
      {request->resident_operands[1], learned ? experts * 4U
                                             : std::size_t(vocab) * top_k * 8},
      {request->workspace, actual_workspace},
  }};
  for (std::size_t i = 0; i < spans.size(); ++i)
    for (std::size_t j = i + 1; j < spans.size(); ++j)
      if (overlap(spans[i].first, spans[i].second,
                  spans[j].first, spans[j].second)) return invalid;

  auto* work = static_cast<std::byte*>(request->workspace);
  auto* converted = reinterpret_cast<float*>(work + blas_bytes);
  auto* logits = reinterpret_cast<float*>(work + blas_bytes + hidden * sizeof(float));
  auto* scores = logits + experts;
  auto* selection = scores + experts;
  const auto stream = static_cast<cudaStream_t>(request->stream);
  const std::lock_guard lock(instance->submission);
  if (cublasSetStream(instance->blas, stream) != CUBLAS_STATUS_SUCCESS ||
      cublasSetWorkspace(instance->blas, work, blas_bytes) != CUBLAS_STATUS_SUCCESS)
    return failure;
  input_fp32<<<(hidden + 255) / 256, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(request->inputs[0]), converted);
  bool ok = cudaPeekAtLastError() == cudaSuccess;
  constexpr float alpha = 1.0F, beta = 0.0F;
  ok = ok && cublasSgemm(instance->blas, CUBLAS_OP_T, CUBLAS_OP_N,
                         experts, 1, hidden, &alpha,
                         static_cast<const float*>(request->resident_operands[0]),
                         hidden, converted, hidden, &beta, logits, experts) ==
                 CUBLAS_STATUS_SUCCESS;
  if (ok && !learned) {
    sqrtsoftplus<<<1, experts, 0, stream>>>(logits, scores);
    ok = cudaPeekAtLastError() == cudaSuccess;
  }
  if (ok && !learned) {
    hash_route<<<1, 1, 0, stream>>>(
        scores, static_cast<const std::int64_t*>(request->resident_operands[1]),
        static_cast<const std::int64_t*>(request->inputs[1]),
        static_cast<std::int32_t*>(request->outputs[0]),
        static_cast<float*>(request->outputs[1]));
    ok = cudaPeekAtLastError() == cudaSuccess;
  }
  if (ok && learned) {
    learned_route<<<1, 32, 0, stream>>>(
        logits, static_cast<const float*>(request->resident_operands[1]),
        scores, selection, static_cast<std::int32_t*>(request->outputs[0]),
        static_cast<float*>(request->outputs[1]));
    ok = cudaPeekAtLastError() == cudaSuccess;
  }
  const bool released = cublasSetWorkspace(instance->blas, nullptr, 0) ==
                            CUBLAS_STATUS_SUCCESS &&
                        cublasSetStream(instance->blas, nullptr) == CUBLAS_STATUS_SUCCESS;
  return ok && released ? static_cast<std::int32_t>(KernelStatusV1::success)
                        : failure;
}
}  // namespace

const ResidentKernelPluginV1& router_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "deepseek-v4-router", kernel_ids, 2,
      validate, create, destroy, launch, true};
  return plugin;
}
}  // namespace mirage::backends::deepseek_v4_ffn
