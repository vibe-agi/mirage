// Mirage-owned implementation, not copied from ATen/vLLM. The numerical
// reference is pinned vLLM 487ecf187d3dfe74d2cf6119a92881dba403c219 and ATen;
// see PROVENANCE.md for the supported finite-logit, TP=1 qualification scope.

#include "cuda_dispatch.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace mirage::backends::glm_moe_dsa_resident::token_io_detail {
namespace {
constexpr int kThreads = 256;

__global__ void embedding(const std::int64_t* token_id,
                          const std::uint16_t* weight, std::uint16_t* output,
                          std::uint64_t vocab, std::uint64_t hidden) {
  __shared__ std::int64_t token;
  const auto row = static_cast<std::uint64_t>(blockIdx.x);
  if (threadIdx.x == 0) token = token_id[row];
  __syncthreads();
  if (token < 0 || static_cast<std::uint64_t>(token) >= vocab) {
    // No output has been touched. This is context-fatal, not a recoverable
    // Session error; completion must fail and the caller must rebuild context.
    if (threadIdx.x == 0) __trap();
    return;
  }
  const auto base = static_cast<std::uint64_t>(token) * hidden;
  for (std::uint64_t column = threadIdx.x; column < hidden; column += blockDim.x) {
    output[row * hidden + column] = weight[base + column];  // Preserve every BF16 bit.
  }
}

__global__ void greedy_argmax_m1(const std::uint16_t* logits,
                                std::int64_t* output, std::uint64_t vocab) {
  __shared__ float values[kThreads];
  __shared__ std::int64_t indices[kThreads];
  __shared__ unsigned invalid[kThreads];
  float best = 0.0F;
  std::int64_t best_index = -1;
  unsigned nonfinite = 0;
  for (std::uint64_t index = threadIdx.x; index < vocab; index += blockDim.x) {
    const auto bits = logits[index];
    if ((bits & 0x7f80U) == 0x7f80U) {
      nonfinite = 1;  // Reject either infinity and every NaN payload.
      continue;
    }
    const float value = __bfloat162float(__ushort_as_bfloat16(bits));
    const auto candidate = static_cast<std::int64_t>(index);
    if (best_index < 0 || value > best || (value == best && candidate < best_index)) {
      best = value;
      best_index = candidate;
    }
  }
  values[threadIdx.x] = best;
  indices[threadIdx.x] = best_index;
  invalid[threadIdx.x] = nonfinite;
  __syncthreads();
  for (unsigned width = kThreads / 2; width != 0; width /= 2) {
    if (threadIdx.x < width) {
      const auto other = threadIdx.x + width;
      invalid[threadIdx.x] |= invalid[other];
      const auto candidate = indices[other];
      if (candidate >= 0 && (indices[threadIdx.x] < 0 || values[other] > values[threadIdx.x] ||
          (values[other] == values[threadIdx.x] && candidate < indices[threadIdx.x]))) {
        values[threadIdx.x] = values[other];
        indices[threadIdx.x] = candidate;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (invalid[0] != 0) {
      __trap();  // All logit validity is known before the sole output store.
      return;
    }
    output[0] = indices[0];
  }
}
}  // namespace

void* current_context() noexcept {
  CUcontext context{};
  return cuCtxGetCurrent(&context) == CUDA_SUCCESS ? context : nullptr;
}

KernelStatusV1 prepare() noexcept {
  CUdevice device{};
  int major = 0, minor = 0;
  cudaFuncAttributes attributes{};
  if (cuCtxGetDevice(&device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) != CUDA_SUCCESS ||
      major != 12 || minor != 1 ||
      cudaFuncGetAttributes(&attributes, embedding) != cudaSuccess ||
      cudaFuncGetAttributes(&attributes, greedy_argmax_m1) != cudaSuccess) {
    return KernelStatusV1::launch_failure;
  }
  return KernelStatusV1::success;
}

KernelStatusV1 launch(Operation operation, const ResidentLaunchV1& request) noexcept {
  const auto stream = static_cast<cudaStream_t>(request.stream);
  const auto& node = *request.descriptor;
  switch (operation) {
    case Operation::embedding:
      embedding<<<static_cast<unsigned>(request.tokens), kThreads, 0, stream>>>(
          static_cast<const std::int64_t*>(request.inputs[0]),
          static_cast<const std::uint16_t*>(request.resident_operands[0]),
          static_cast<std::uint16_t*>(request.outputs[0]),
          static_cast<std::uint64_t>(node.resident_operands[0].shape[0]),
          static_cast<std::uint64_t>(node.resident_operands[0].shape[1]));
      break;
    case Operation::greedy_argmax:
      greedy_argmax_m1<<<1, kThreads, 0, stream>>>(
          static_cast<const std::uint16_t*>(request.inputs[0]),
          static_cast<std::int64_t*>(request.outputs[0]),
          static_cast<std::uint64_t>(node.inputs[0].shape[1]));
      break;
    case Operation::unsupported:
      return KernelStatusV1::incompatible_descriptor;
  }
  return cudaGetLastError() == cudaSuccess ? KernelStatusV1::success
                                         : KernelStatusV1::launch_failure;
}

}  // namespace mirage::backends::glm_moe_dsa_resident::token_io_detail
