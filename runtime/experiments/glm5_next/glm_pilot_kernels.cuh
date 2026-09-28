#pragma once

#include "mirage/device_page_table.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mirage::experiments::glm5_next {

inline constexpr std::size_t hidden = 4096;
inline constexpr std::size_t intermediate = 2048;
inline constexpr std::size_t experts = 288;
inline constexpr std::size_t top_k = 8;
inline constexpr std::size_t quant_block = 128;
inline constexpr std::size_t w13_offset = 0;
inline constexpr std::size_t w2_offset = 16'777'216;
inline constexpr std::size_t w13_scale_offset = 25'165'824;
inline constexpr std::size_t w2_scale_offset = 25'169'920;
inline constexpr std::size_t expert_useful_bytes = 25'171'968;
inline constexpr std::size_t expert_stored_bytes = 25'174'016;
inline constexpr std::size_t router_weight_bytes = 2'359'296;
inline constexpr std::size_t router_bias_offset = router_weight_bytes;
inline constexpr std::size_t router_stored_bytes = 2'363'392;
inline constexpr std::size_t w8a8_workspace_bytes = 16'384;
inline constexpr std::size_t input_q_offset = 0;
inline constexpr std::size_t input_scale_offset = 4'096;
inline constexpr std::size_t activated_offset = 4'224;
inline constexpr std::size_t activated_q_offset = 12'416;
inline constexpr std::size_t activated_scale_offset = 14'464;
inline constexpr int threads = 256;
inline constexpr float routed_scaling_factor = 2.5F;

static __global__ void dynamic_quantize_128_kernel(
    const float* input, const std::size_t elements, __nv_fp8_e4m3* quantized,
    float* scales) {
  const auto group = static_cast<std::size_t>(blockIdx.x);
  const auto index = group * quant_block + threadIdx.x;
  float absolute = index < elements ? fabsf(input[index]) : 0.0F;
  __shared__ float partial[quant_block];
  partial[threadIdx.x] = absolute;
  __syncthreads();
  for (int stride = quant_block / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] =
          fmaxf(partial[threadIdx.x], partial[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const auto scale = fmaxf(partial[0], 1e-10F) / 448.0F;
  if (threadIdx.x == 0) {
    scales[group] = scale;
  }
  if (index < elements) {
    const auto normalized = fminf(fmaxf(input[index] / scale, -448.0F), 448.0F);
    quantized[index] = __nv_fp8_e4m3(normalized);
  }
}

static __global__ void router_kernel(const __nv_bfloat16* weight,
                                     const float* bias, const float* input,
                                     float* logits, float* scores,
                                     float* adjusted_scores) {
  const auto expert = static_cast<std::size_t>(blockIdx.x);
  float sum = 0.0F;
  for (std::size_t index = threadIdx.x; index < hidden;
       index += blockDim.x) {
    sum += input[index] * __bfloat162float(weight[expert * hidden + index]);
  }
  __shared__ float partial[threads];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = threads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const auto logit = partial[0];
    const auto score = 1.0F / (1.0F + expf(-logit));
    logits[expert] = logit;
    scores[expert] = score;
    adjusted_scores[expert] = score + bias[expert];
  }
}

static __global__ void gate_up_swiglu_kernel(
    const DevicePageEntry* page, const std::uint64_t generation,
    const float* input, float* activated) {
  if (page->ready == 0 || page->generation != generation) {
    return;
  }
  const auto* base = reinterpret_cast<const std::uint8_t*>(page->address);
  const auto* w13 = reinterpret_cast<const __nv_fp8_e4m3*>(base + w13_offset);
  const auto* scales =
      reinterpret_cast<const float*>(base + w13_scale_offset);
  const auto output = static_cast<std::size_t>(blockIdx.x);
  const auto gate_row = output;
  const auto up_row = output + intermediate;
  float gate = 0.0F;
  float up = 0.0F;
  for (std::size_t input_index = threadIdx.x; input_index < hidden;
       input_index += blockDim.x) {
    const auto scale_column = input_index / quant_block;
    const auto gate_scale =
        scales[(gate_row / quant_block) * 32 + scale_column];
    const auto up_scale = scales[(up_row / quant_block) * 32 + scale_column];
    gate += input[input_index] *
            static_cast<float>(w13[gate_row * hidden + input_index]) *
            gate_scale;
    up += input[input_index] *
          static_cast<float>(w13[up_row * hidden + input_index]) * up_scale;
  }
  __shared__ float gate_partial[threads];
  __shared__ float up_partial[threads];
  gate_partial[threadIdx.x] = gate;
  up_partial[threadIdx.x] = up;
  __syncthreads();
  for (int stride = threads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      gate_partial[threadIdx.x] += gate_partial[threadIdx.x + stride];
      up_partial[threadIdx.x] += up_partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const auto gate_value = gate_partial[0];
    activated[output] =
        (gate_value / (1.0F + expf(-gate_value))) * up_partial[0];
  }
}

static __global__ void down_projection_kernel(
    const DevicePageEntry* page, const std::uint64_t generation,
    const float* activated, float* output) {
  if (page->ready == 0 || page->generation != generation) {
    return;
  }
  const auto* base = reinterpret_cast<const std::uint8_t*>(page->address);
  const auto* w2 = reinterpret_cast<const __nv_fp8_e4m3*>(base + w2_offset);
  const auto* scales =
      reinterpret_cast<const float*>(base + w2_scale_offset);
  const auto output_index = static_cast<std::size_t>(blockIdx.x);
  float sum = 0.0F;
  for (std::size_t index = threadIdx.x; index < intermediate;
       index += blockDim.x) {
    const auto scale =
        scales[(output_index / quant_block) * 16 + index / quant_block];
    sum += activated[index] *
           static_cast<float>(w2[output_index * intermediate + index]) * scale;
  }
  __shared__ float partial[threads];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = threads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    output[output_index] = partial[0];
  }
}

static __global__ void gate_up_swiglu_w8a8_kernel(
    const DevicePageEntry* page, const std::uint64_t generation,
    const __nv_fp8_e4m3* input, const float* input_scales,
    float* activated) {
  if (page->ready == 0 || page->generation != generation) {
    return;
  }
  const auto* base = reinterpret_cast<const std::uint8_t*>(page->address);
  const auto* w13 = reinterpret_cast<const __nv_fp8_e4m3*>(base + w13_offset);
  const auto* weight_scales =
      reinterpret_cast<const float*>(base + w13_scale_offset);
  const auto output = static_cast<std::size_t>(blockIdx.x);
  const auto gate_row = output;
  const auto up_row = output + intermediate;
  float gate = 0.0F;
  float up = 0.0F;
  for (std::size_t input_index = threadIdx.x; input_index < hidden;
       input_index += blockDim.x) {
    const auto scale_column = input_index / quant_block;
    const auto activation_scale = input_scales[scale_column];
    const auto input_value =
        static_cast<float>(input[input_index]) * activation_scale;
    gate += input_value *
            static_cast<float>(w13[gate_row * hidden + input_index]) *
            weight_scales[(gate_row / quant_block) * 32 + scale_column];
    up += input_value *
          static_cast<float>(w13[up_row * hidden + input_index]) *
          weight_scales[(up_row / quant_block) * 32 + scale_column];
  }
  __shared__ float gate_partial[threads];
  __shared__ float up_partial[threads];
  gate_partial[threadIdx.x] = gate;
  up_partial[threadIdx.x] = up;
  __syncthreads();
  for (int stride = threads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      gate_partial[threadIdx.x] += gate_partial[threadIdx.x + stride];
      up_partial[threadIdx.x] += up_partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const auto gate_value = gate_partial[0];
    activated[output] =
        (gate_value / (1.0F + expf(-gate_value))) * up_partial[0];
  }
}

static __global__ void down_projection_w8a8_kernel(
    const DevicePageEntry* page, const std::uint64_t generation,
    const __nv_fp8_e4m3* activated, const float* activation_scales,
    float* output) {
  if (page->ready == 0 || page->generation != generation) {
    return;
  }
  const auto* base = reinterpret_cast<const std::uint8_t*>(page->address);
  const auto* w2 = reinterpret_cast<const __nv_fp8_e4m3*>(base + w2_offset);
  const auto* weight_scales =
      reinterpret_cast<const float*>(base + w2_scale_offset);
  const auto output_index = static_cast<std::size_t>(blockIdx.x);
  float sum = 0.0F;
  for (std::size_t index = threadIdx.x; index < intermediate;
       index += blockDim.x) {
    const auto scale_column = index / quant_block;
    const auto activation_value =
        static_cast<float>(activated[index]) * activation_scales[scale_column];
    sum += activation_value *
           static_cast<float>(w2[output_index * intermediate + index]) *
           weight_scales[(output_index / quant_block) * 16 + scale_column];
  }
  __shared__ float partial[threads];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = threads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    output[output_index] = partial[0];
  }
}

static __global__ void weighted_accumulate_kernel(const float* expert_output,
                                                  const float weight,
                                                  float* combined) {
  const auto index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < hidden) {
    combined[index] += weight * expert_output[index];
  }
}

inline void launch_router(const void* router_image, const float* input,
                          float* logits, float* scores, float* adjusted,
                          cudaStream_t stream = nullptr) {
  const auto* bytes = static_cast<const std::uint8_t*>(router_image);
  router_kernel<<<experts, threads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(bytes),
      reinterpret_cast<const float*>(bytes + router_bias_offset), input, logits,
      scores, adjusted);
}

inline void launch_dynamic_quantize_128(
    const float* input, const std::size_t elements, void* quantized,
    float* scales, cudaStream_t stream = nullptr) {
  const auto groups = static_cast<unsigned>((elements + quant_block - 1) /
                                             quant_block);
  dynamic_quantize_128_kernel<<<groups, quant_block, 0, stream>>>(
      input, elements, static_cast<__nv_fp8_e4m3*>(quantized), scales);
}

inline void launch_expert(const DevicePageEntry* page,
                          const std::uint64_t generation, const float* input,
                          float* activated, float* output,
                          cudaStream_t stream = nullptr) {
  gate_up_swiglu_kernel<<<intermediate, threads, 0, stream>>>(
      page, generation, input, activated);
  down_projection_kernel<<<hidden, threads, 0, stream>>>(
      page, generation, activated, output);
}

inline void launch_expert_w8a8(const DevicePageEntry* page,
                               const std::uint64_t generation,
                               const float* input, void* workspace, float* output,
                               cudaStream_t stream = nullptr) {
  auto* bytes = static_cast<std::uint8_t*>(workspace);
  auto* input_q =
      reinterpret_cast<__nv_fp8_e4m3*>(bytes + input_q_offset);
  auto* input_scales =
      reinterpret_cast<float*>(bytes + input_scale_offset);
  auto* activated = reinterpret_cast<float*>(bytes + activated_offset);
  auto* activated_q =
      reinterpret_cast<__nv_fp8_e4m3*>(bytes + activated_q_offset);
  auto* activated_scales =
      reinterpret_cast<float*>(bytes + activated_scale_offset);
  dynamic_quantize_128_kernel<<<hidden / quant_block, quant_block, 0, stream>>>(
      input, hidden, input_q, input_scales);
  gate_up_swiglu_w8a8_kernel<<<intermediate, threads, 0, stream>>>(
      page, generation, input_q, input_scales, activated);
  dynamic_quantize_128_kernel<<<intermediate / quant_block, quant_block, 0,
                                stream>>>(activated, intermediate, activated_q,
                                          activated_scales);
  down_projection_w8a8_kernel<<<hidden, threads, 0, stream>>>(
      page, generation, activated_q, activated_scales, output);
}

inline void launch_weighted_accumulate(const float* output, const float weight,
                                       float* combined,
                                       cudaStream_t stream = nullptr) {
  constexpr auto blocks = static_cast<int>((hidden + threads - 1) / threads);
  weighted_accumulate_kernel<<<blocks, threads, 0, stream>>>(output, weight,
                                                              combined);
}

}  // namespace mirage::experiments::glm5_next
