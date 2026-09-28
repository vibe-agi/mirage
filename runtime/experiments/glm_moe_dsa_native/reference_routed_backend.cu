#include "reference_routed_backend.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>

namespace mirage::experiments::glm_moe_dsa_native {
namespace {

using plugins::glm_moe_dsa::hidden_size;
using plugins::glm_moe_dsa::intermediate_size;

constexpr std::size_t kGroupSize = 128;
constexpr std::size_t kGroupsPerPack = 4;
constexpr std::size_t kAlignedScaleRows = 4;
constexpr int kReductionThreads = 256;
constexpr int kQuantThreads = 512;
constexpr float kFp8Maximum = 448.0F;

constexpr std::size_t kW13WeightOffset = 0;
constexpr std::size_t kW13ScaleOffset = 25'165'824;
constexpr std::size_t kW2WeightOffset = 25'362'432;
constexpr std::size_t kW2ScaleOffset = 37'945'344;

constexpr std::size_t kInputQOffset = 0;
constexpr std::size_t kInputQBytes = hidden_size;
constexpr std::size_t kInputScaleOffset = kInputQOffset + kInputQBytes;
constexpr std::size_t kInputScaleBytes = 192;
constexpr std::size_t kGateUpOffset = kInputScaleOffset + kInputScaleBytes;
constexpr std::size_t kGateUpBytes = 2 * intermediate_size * sizeof(__nv_bfloat16);
constexpr std::size_t kActivationQOffset = kGateUpOffset + kGateUpBytes;
constexpr std::size_t kActivationQBytes = intermediate_size;
constexpr std::size_t kActivationScaleOffset =
    kActivationQOffset + kActivationQBytes;
constexpr std::size_t kActivationScaleBytes = 64;
constexpr std::size_t kAccumulatorOffset = 16'896;
constexpr std::size_t kAccumulatorBytes = hidden_size * sizeof(float);
constexpr std::size_t kReferenceWorkspaceBytes =
    kAccumulatorOffset + kAccumulatorBytes;

static_assert(kActivationScaleOffset + kActivationScaleBytes == 16'640);
static_assert(kReferenceWorkspaceBytes <=
              plugins::glm_moe_dsa::decode_workspace_bytes);

bool launch_succeeded() noexcept {
  return cudaPeekAtLastError() == cudaSuccess;
}

__device__ float decode_scale(const std::uint32_t* packed,
                              const std::size_t row,
                              const std::size_t rows,
                              const std::size_t group) {
  const auto word = packed[(group / kGroupsPerPack) * rows + row];
  const auto exponent = static_cast<std::uint8_t>(
      word >> ((group % kGroupsPerPack) * 8U));
  return __uint_as_float(static_cast<std::uint32_t>(exponent) << 23U);
}

__device__ std::uint8_t encode_scale(const float maximum) {
  const auto raw = fmaxf(maximum / kFp8Maximum, 1.0e-10F);
  const auto bits = __float_as_uint(raw);
  const auto exponent = (bits >> 23U) & 0xffU;
  const auto mantissa = bits & 0x7fffffU;
  const auto rounded = exponent + (mantissa != 0U ? 1U : 0U);
  return static_cast<std::uint8_t>(rounded > 255U ? 255U : rounded);
}

__device__ float encoded_scale_value(const std::uint8_t exponent) {
  return __uint_as_float(static_cast<std::uint32_t>(exponent) << 23U);
}

__device__ float warp_group_max(float value, float* shared,
                                const unsigned local_thread) {
  shared[threadIdx.x] = value;
  __syncthreads();
  for (unsigned stride = kGroupSize / 2; stride > 0; stride /= 2) {
    if (local_thread < stride) {
      shared[threadIdx.x] =
          fmaxf(shared[threadIdx.x], shared[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  return shared[threadIdx.x - local_thread];
}

__global__ void quantize_hidden(const __nv_bfloat16* input,
                                __nv_fp8_e4m3* output,
                                std::uint32_t* output_scales) {
  const auto local = static_cast<unsigned>(threadIdx.x % kGroupSize);
  const auto group_in_pack = static_cast<unsigned>(threadIdx.x / kGroupSize);
  const auto group = static_cast<std::size_t>(blockIdx.x) * kGroupsPerPack +
                     group_in_pack;
  const auto index = group * kGroupSize + local;
  __shared__ float maxima[kQuantThreads];
  __shared__ std::uint8_t exponents[kGroupsPerPack];
  const auto value = __bfloat162float(input[index]);
  const auto maximum = warp_group_max(fabsf(value), maxima, local);
  if (local == 0) exponents[group_in_pack] = encode_scale(maximum);
  __syncthreads();
  const auto scale = encoded_scale_value(exponents[group_in_pack]);
  const auto reciprocal = 1.0F / scale;
  const auto normalized = fminf(fmaxf(value * reciprocal, -kFp8Maximum),
                                kFp8Maximum);
  output[index] = __nv_fp8_e4m3(normalized);
  __syncthreads();
  if (threadIdx.x == 0) {
    output_scales[blockIdx.x * kAlignedScaleRows] =
        static_cast<std::uint32_t>(exponents[0]) |
        (static_cast<std::uint32_t>(exponents[1]) << 8U) |
        (static_cast<std::uint32_t>(exponents[2]) << 16U) |
        (static_cast<std::uint32_t>(exponents[3]) << 24U);
  }
}

__global__ void gate_up_gemm(const std::uint8_t* block,
                             const __nv_fp8_e4m3* input,
                             const std::uint32_t* input_scales,
                             __nv_bfloat16* gate_up) {
  const auto row = static_cast<std::size_t>(blockIdx.x);
  const auto* weight = reinterpret_cast<const __nv_fp8_e4m3*>(
      block + kW13WeightOffset);
  const auto* weight_scales = reinterpret_cast<const std::uint32_t*>(
      block + kW13ScaleOffset);
  float sum = 0.0F;
  for (std::size_t column = threadIdx.x; column < hidden_size;
       column += blockDim.x) {
    const auto group = column / kGroupSize;
    const auto activation_scale = decode_scale(input_scales, 0,
                                                kAlignedScaleRows, group);
    const auto weight_scale =
        decode_scale(weight_scales, row, 2 * intermediate_size, group);
    sum += static_cast<float>(input[column]) * activation_scale *
           static_cast<float>(weight[row * hidden_size + column]) *
           weight_scale;
  }
  __shared__ float partial[kReductionThreads];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = kReductionThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) gate_up[row] = __float2bfloat16_rn(partial[0]);
}

__global__ void swiglu_quantize(const __nv_bfloat16* gate_up,
                                __nv_fp8_e4m3* output,
                                std::uint32_t* output_scales) {
  const auto local = static_cast<unsigned>(threadIdx.x % kGroupSize);
  const auto group_in_pack = static_cast<unsigned>(threadIdx.x / kGroupSize);
  const auto group = static_cast<std::size_t>(blockIdx.x) * kGroupsPerPack +
                     group_in_pack;
  const auto index = group * kGroupSize + local;
  __shared__ float values[kQuantThreads];
  __shared__ float maxima[kQuantThreads];
  __shared__ std::uint8_t exponents[kGroupsPerPack];
  const auto gate = __bfloat162float(gate_up[index]);
  const auto up = __bfloat162float(gate_up[intermediate_size + index]);
  const auto activated = __bfloat162float(
      __float2bfloat16_rn((gate / (1.0F + expf(-gate))) * up));
  values[threadIdx.x] = activated;
  const auto maximum = warp_group_max(fabsf(activated), maxima, local);
  if (local == 0) exponents[group_in_pack] = encode_scale(maximum);
  __syncthreads();
  const auto scale = encoded_scale_value(exponents[group_in_pack]);
  const auto normalized = fminf(
      fmaxf(values[threadIdx.x] / scale, -kFp8Maximum), kFp8Maximum);
  output[index] = __nv_fp8_e4m3(normalized);
  __syncthreads();
  if (threadIdx.x == 0) {
    output_scales[blockIdx.x * kAlignedScaleRows] =
        static_cast<std::uint32_t>(exponents[0]) |
        (static_cast<std::uint32_t>(exponents[1]) << 8U) |
        (static_cast<std::uint32_t>(exponents[2]) << 16U) |
        (static_cast<std::uint32_t>(exponents[3]) << 24U);
  }
}

__global__ void down_gemm_accumulate(const std::uint8_t* block,
                                     const __nv_fp8_e4m3* input,
                                     const std::uint32_t* input_scales,
                                     const float* route_weight,
                                     float* accumulator) {
  const auto row = static_cast<std::size_t>(blockIdx.x);
  const auto* weight = reinterpret_cast<const __nv_fp8_e4m3*>(
      block + kW2WeightOffset);
  const auto* weight_scales = reinterpret_cast<const std::uint32_t*>(
      block + kW2ScaleOffset);
  float sum = 0.0F;
  for (std::size_t column = threadIdx.x; column < intermediate_size;
       column += blockDim.x) {
    const auto group = column / kGroupSize;
    const auto activation_scale = decode_scale(input_scales, 0,
                                                kAlignedScaleRows, group);
    const auto weight_scale =
        decode_scale(weight_scales, row, hidden_size, group);
    sum += static_cast<float>(input[column]) * activation_scale *
           static_cast<float>(weight[row * intermediate_size + column]) *
           weight_scale;
  }
  __shared__ float partial[kReductionThreads];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = kReductionThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const auto rounded = __bfloat162float(__float2bfloat16_rn(partial[0]));
    accumulator[row] += rounded * route_weight[0];
  }
}

__global__ void finish_reduction(const float* accumulator,
                                 __nv_bfloat16* output) {
  const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (index < hidden_size) output[index] = __float2bfloat16_rn(accumulator[index]);
}

}  // namespace

bool ReferenceRoutedExpertBackend::supports_package(
    const PackageKernelDescriptor& descriptor, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (descriptor.workspace_max_tokens != 1) {
    if (reason != nullptr) {
      *reason = "reference backend supports exactly one decode token";
    }
    return false;
  }
  return true;
}

ReferenceRoutedExpertBackend* ReferenceRoutedExpertBackend::create(
    const void*, const PackageKernelDescriptor&, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  auto* result = new (std::nothrow) ReferenceRoutedExpertBackend;
  if (result == nullptr && reason != nullptr) {
    *reason = "reference backend activation allocation failed";
  }
  return result;
}

bool ReferenceRoutedExpertBackend::validate_node(
    const ResidentNodeDescriptorV1& descriptor,
    const RoutedDomainDescriptorV1&, const char** reason) const noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (descriptor.inputs == nullptr || descriptor.inputs[0].shape[0] != 1) {
    if (reason != nullptr) {
      *reason = "reference backend supports one-token decode nodes only";
    }
    return false;
  }
  return true;
}

KernelStatusV1 ReferenceRoutedExpertBackend::launch(
    const RoutedExpertLaunchV1& launch) noexcept {
  if (launch.tokens != 1 ||
      launch.route_count != plugins::glm_moe_dsa::routed_top_k ||
      launch.workspace_bytes < kReferenceWorkspaceBytes) {
    return KernelStatusV1::invalid_launch;
  }
  for (std::size_t route = 0; route < launch.route_count; ++route) {
    const auto& binding = launch.routes[route];
    if (binding.device_block == nullptr ||
        binding.block_bytes != plugins::glm_moe_dsa::expert_block_bytes) {
      return KernelStatusV1::invalid_launch;
    }
  }

  auto* bytes = static_cast<std::byte*>(launch.workspace);
  auto* input_q =
      reinterpret_cast<__nv_fp8_e4m3*>(bytes + kInputQOffset);
  auto* input_scales =
      reinterpret_cast<std::uint32_t*>(bytes + kInputScaleOffset);
  auto* gate_up =
      reinterpret_cast<__nv_bfloat16*>(bytes + kGateUpOffset);
  auto* activation_q =
      reinterpret_cast<__nv_fp8_e4m3*>(bytes + kActivationQOffset);
  auto* activation_scales =
      reinterpret_cast<std::uint32_t*>(bytes + kActivationScaleOffset);
  auto* accumulator = reinterpret_cast<float*>(bytes + kAccumulatorOffset);
  const auto* hidden = static_cast<const __nv_bfloat16*>(launch.inputs[0]);
  const auto* route_weights = static_cast<const float*>(launch.inputs[2]);
  auto* output = static_cast<__nv_bfloat16*>(launch.outputs[0]);
  const auto stream = static_cast<cudaStream_t>(launch.stream);

  if (cudaMemsetAsync(accumulator, 0, kAccumulatorBytes, stream) !=
      cudaSuccess) {
    return KernelStatusV1::launch_failure;
  }
  quantize_hidden<<<hidden_size / kQuantThreads, kQuantThreads, 0, stream>>>(
      hidden, input_q, input_scales);
  if (!launch_succeeded()) return KernelStatusV1::launch_failure;
  for (std::size_t route = 0; route < launch.route_count; ++route) {
    const auto* block = reinterpret_cast<const std::uint8_t*>(
        launch.routes[route].device_block);
    gate_up_gemm<<<2 * intermediate_size, kReductionThreads, 0, stream>>>(
        block, input_q, input_scales, gate_up);
    if (!launch_succeeded()) return KernelStatusV1::launch_failure;
    swiglu_quantize<<<intermediate_size / kQuantThreads, kQuantThreads, 0,
                      stream>>>(gate_up, activation_q, activation_scales);
    if (!launch_succeeded()) return KernelStatusV1::launch_failure;
    down_gemm_accumulate<<<hidden_size, kReductionThreads, 0, stream>>>(
        block, activation_q, activation_scales, route_weights + route,
        accumulator);
    if (!launch_succeeded()) return KernelStatusV1::launch_failure;
  }
  constexpr auto blocks =
      static_cast<unsigned>((hidden_size + kReductionThreads - 1) /
                            kReductionThreads);
  finish_reduction<<<blocks, kReductionThreads, 0, stream>>>(accumulator,
                                                             output);
  return launch_succeeded() ? KernelStatusV1::success
                            : KernelStatusV1::launch_failure;
}

RoutedExpertKernelPluginV1 reference_routed_expert_plugin_v1() noexcept {
  using Adapter = plugins::glm_moe_dsa::RoutedExpertActivationAdapterV1<
      ReferenceRoutedExpertBackend>;
  return Adapter::descriptor(
      "mirage.glm_moe_dsa.reference_routed_expert.v1");
}

}  // namespace mirage::experiments::glm_moe_dsa_native
