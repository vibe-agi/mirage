// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Modified for Mirage: fixed BF16 H=6144 and bounded M=1..5, explicit Plan output/state
// bindings, no Torch dispatch, and activation-time CUDA preparation. Arithmetic
// is adapted from vLLM 487ecf187d3dfe74d2cf6119a92881dba403c219; see PROVENANCE.md.

#include "cuda_dispatch.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstddef>
#if CUB_VERSION >= 200800
#include <cuda/std/functional>
#endif

namespace mirage::backends::glm_moe_dsa_resident::norm_detail {
namespace {

constexpr int kHidden = 6144;
constexpr int kWidth = 8;
constexpr float kEpsilon = 1e-5F;
#if CUB_VERSION >= 200800
using Add = cuda::std::plus<>;
#else
using Add = cub::Sum;
#endif

// Narrow port of type_convert.cuh::_f16Vec<BFloat16, 8>. In particular the
// addition rounds to BF16 *before* paired FP32 sum_squares and normalization.
struct alignas(16) Bf16x8 {
  __nv_bfloat16 data[kWidth];

  __device__ Bf16x8& operator+=(const Bf16x8& other) {
#pragma unroll
    for (int index = 0; index < kWidth; index += 2) {
      __nv_bfloat162 value{data[index], data[index + 1]};
      value += __nv_bfloat162{other.data[index], other.data[index + 1]};
      data[index] = value.x;
      data[index + 1] = value.y;
    }
    return *this;
  }

  __device__ float sum_squares() const {
    float result = 0.0F;
#pragma unroll
    for (int index = 0; index < kWidth; index += 2) {
      const float2 value = __bfloat1622float2(
          __nv_bfloat162{data[index], data[index + 1]});
      result += value.x * value.x + value.y * value.y;
    }
    return result;
  }
};
static_assert(sizeof(Bf16x8) == 16);

// Pinned rms_norm_kernel's aligned vec8 path: block=min(6144/8,1024)=768.
// Residual initialization is an unconditional copy on *every* token launch.
__global__ void initialize_residual_norm(
    __nv_bfloat16* __restrict__ output,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    const float epsilon, const int hidden_size) {
  __shared__ float scale;
  const auto row = static_cast<std::size_t>(blockIdx.x) * hidden_size;
  output += row;
  residual += row;
  input += row;
  float variance = 0.0F;
  const auto* input_v = reinterpret_cast<const Bf16x8*>(input);
  const auto* weight_v = reinterpret_cast<const Bf16x8*>(weight);
  auto* residual_v = reinterpret_cast<Bf16x8*>(residual);
  auto* output_v = reinterpret_cast<Bf16x8*>(output);
  for (int index = threadIdx.x; index < hidden_size / kWidth; index += blockDim.x) {
    const Bf16x8 value = input_v[index];
#pragma unroll
    for (int lane = 0; lane < kWidth; ++lane) {
      const float x = __bfloat162float(value.data[lane]);
      variance += x * x;
    }
    residual_v[index] = value;
  }
  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduce_store;
  variance = BlockReduce(reduce_store).Reduce(variance, Add{}, blockDim.x);
  if (threadIdx.x == 0) scale = rsqrtf(variance / hidden_size + epsilon);
  __syncthreads();

  for (int index = threadIdx.x; index < hidden_size / kWidth; index += blockDim.x) {
    const Bf16x8 value = input_v[index];
    const Bf16x8 gamma = weight_v[index];
    Bf16x8 out;
#pragma unroll
    for (int lane = 0; lane < kWidth; ++lane) {
      const float x = __bfloat162float(value.data[lane]);
      const float w = __bfloat162float(gamma.data[lane]);
      out.data[lane] = __float2bfloat16(x * scale * w);
    }
    output_v[index] = out;
  }
}

// Pinned fused_add_rms_norm_kernel<BFloat16,8,true>, block=1024. For the final
// node the Plan has only readonly inputs: stage the same rounded BF16 sum in
// output, not in either input. No extra kernel, allocation, or scratch is needed.
template <bool WriteResidual>
__global__ void fused_residual_norm(
    __nv_bfloat16* __restrict__ output,
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    const float epsilon, const int hidden_size) {
  __shared__ float scale;
  const auto row = static_cast<std::size_t>(blockIdx.x) * hidden_size;
  output += row;
  input += row;
  residual += row;
  float variance = 0.0F;
  const auto* input_v = reinterpret_cast<const Bf16x8*>(input);
  const auto* residual_v = reinterpret_cast<const Bf16x8*>(residual);
  const auto* weight_v = reinterpret_cast<const Bf16x8*>(weight);
  auto* output_v = reinterpret_cast<Bf16x8*>(output);
  for (int index = threadIdx.x; index < hidden_size / kWidth; index += blockDim.x) {
    Bf16x8 value = input_v[index];
    value += residual_v[index];
    variance += value.sum_squares();
    if constexpr (WriteResidual) const_cast<Bf16x8*>(residual_v)[index] = value;
    else output_v[index] = value;
  }
  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduce_store;
  variance = BlockReduce(reduce_store).Reduce(variance, Add{}, blockDim.x);
  if (threadIdx.x == 0) scale = rsqrtf(variance / hidden_size + epsilon);
  __syncthreads();

  for (int index = threadIdx.x; index < hidden_size / kWidth; index += blockDim.x) {
    Bf16x8 value;
    if constexpr (WriteResidual) value = residual_v[index];
    else value = output_v[index];
    const Bf16x8 gamma = weight_v[index];
    Bf16x8 out;
#pragma unroll
    for (int lane = 0; lane < kWidth; ++lane) {
      const float x = __bfloat162float(value.data[lane]);
      const float w = __bfloat162float(gamma.data[lane]);
      out.data[lane] = __float2bfloat16(x * scale * w);
    }
    output_v[index] = out;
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
      cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                           device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                           device) != CUDA_SUCCESS || major != 12 || minor != 1 ||
      cudaFuncGetAttributes(&attributes, initialize_residual_norm) != cudaSuccess ||
      cudaFuncGetAttributes(&attributes, fused_residual_norm<true>) != cudaSuccess ||
      cudaFuncGetAttributes(&attributes, fused_residual_norm<false>) != cudaSuccess) {
    return KernelStatusV1::launch_failure;
  }
  return KernelStatusV1::success;
}

KernelStatusV1 launch(const Operation operation, const ResidentLaunchV1& request) noexcept {
  auto* output = static_cast<__nv_bfloat16*>(request.outputs[0]);
  const auto* input = static_cast<const __nv_bfloat16*>(request.inputs[0]);
  const auto* weight = static_cast<const __nv_bfloat16*>(request.resident_operands[0]);
  const auto stream = static_cast<cudaStream_t>(request.stream);
  switch (operation) {
    case Operation::initialize:
      initialize_residual_norm<<<static_cast<unsigned>(request.tokens), 768, 0, stream>>>(
          output, static_cast<__nv_bfloat16*>(request.mutable_state[0]),
          input, weight, kEpsilon, kHidden);
      break;
    case Operation::input:
    case Operation::post_attention:
      fused_residual_norm<true><<<static_cast<unsigned>(request.tokens), 1024, 0, stream>>>(
          output, input, static_cast<const __nv_bfloat16*>(request.mutable_state[0]),
          weight, kEpsilon, kHidden);
      break;
    case Operation::final:
      fused_residual_norm<false><<<static_cast<unsigned>(request.tokens), 1024, 0, stream>>>(
          output, input, static_cast<const __nv_bfloat16*>(request.inputs[1]),
          weight, kEpsilon, kHidden);
      break;
    case Operation::unsupported:
      return KernelStatusV1::incompatible_descriptor;
  }
  return cudaGetLastError() == cudaSuccess ? KernelStatusV1::success
                                           : KernelStatusV1::launch_failure;
}

}  // namespace mirage::backends::glm_moe_dsa_resident::norm_detail
