// SPDX-License-Identifier: Apache-2.0
// Token I/O and RMSNorm are Mirage-owned implementations of pinned semantics.
// Top8 is a narrow adaptation of vLLM's topkGating arithmetic at revision
// 487ecf187d3dfe74d2cf6119a92881dba403c219 (itself adapted from TensorRT-LLM):
// Copyright (c) 2024, The vLLM team.
// SPDX-FileCopyrightText: Copyright (c) 1993-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Modified for Mirage: BF16/E128/K8 per-row math, C=1/1024 active-prefix
// dispatch, explicit outputs, no bias/padding/EP/
// source-row tensor/Torch dispatch, masked 16-lane group, and finite-input trap.
// No Torch/vLLM runtime code is linked. See PROVENANCE.md and LICENSES.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr unsigned hidden = 2048, vocabulary = 151936, threads = 256;
__device__ float bf16(std::uint16_t value) { return __bfloat162float(__ushort_as_bfloat16(value)); }
__device__ std::uint16_t narrow(float value) { return __bfloat16_as_ushort(__float2bfloat16_rn(value)); }
}

extern "C" __global__ void qwen3_basic_embedding(const std::int64_t* input,
    const std::uint16_t* weight, std::uint16_t* output) {
  __shared__ std::int64_t token;
  if (threadIdx.x == 0) token = *input;
  __syncthreads();
  if (token < 0 || token >= vocabulary) {
    if (threadIdx.x == 0) __trap();
    return;
  }
  const auto base = static_cast<std::uint64_t>(token) * hidden;
  for (unsigned i = threadIdx.x; i < hidden; i += blockDim.x) output[i] = weight[base + i];
}

// A single prevalidation CTA precedes the batch gather on the same caller
// stream. It touches only active token IDs and caller-provided scratch. A bad
// token therefore cannot race another row's output store. T=1 keeps the old
// single-kernel embedding path instead of adding this launch.
extern "C" __global__ void qwen3_basic_embedding_validate(const std::int64_t* input,
    unsigned* valid, unsigned tokens) {
  bool bad = false;
  for (unsigned row = threadIdx.x; row < tokens; row += blockDim.x)
    bad |= input[row] < 0 || input[row] >= vocabulary;
  const int any_bad = __syncthreads_or(bad);
  if (threadIdx.x == 0) {
    *valid = any_bad ? 0U : 1U;
    if (any_bad) __trap();
  }
}
extern "C" __global__ void qwen3_basic_embedding_rows(const std::int64_t* input,
    const std::uint16_t* weight, std::uint16_t* output, const unsigned* valid) {
  if (*valid != 1U) return;
  const auto source = static_cast<std::uint64_t>(input[blockIdx.x]) * hidden;
  output += blockIdx.x * hidden;
  for (unsigned i = threadIdx.x; i < hidden; i += blockDim.x) output[i] = weight[source + i];
}

// Mode 0 initializes the residual on every token, 1 adds/stores residual, and
// 2 consumes two read-only inputs for final norm. Crucially, variance and the
// normalized numerator use the unrounded FP32 sum, NOT the stored BF16 sum.
extern "C" __global__ void qwen3_basic_norm(const std::uint16_t* input,
    std::uint16_t* residual, const std::uint16_t* gamma, std::uint16_t* output,
    unsigned mode) {
  input += blockIdx.x * hidden;
  residual += blockIdx.x * hidden;
  output += blockIdx.x * hidden;
  float values[hidden / threads];
  float partial = 0.0F;
  for (unsigned lane = 0; lane < hidden / threads; ++lane) {
    const unsigned i = threadIdx.x + lane * threads;
    const float x = bf16(input[i]);
    const float value = mode == 0 ? x : __fadd_rn(x, bf16(residual[i]));
    values[lane] = value;
    partial = __fadd_rn(partial, __fmul_rn(value, value));
  }
  __shared__ float sums[threads];
  sums[threadIdx.x] = partial;
  __syncthreads();
  static_assert(threads == 256);
  if (threadIdx.x < 32) {
    const unsigned j = threadIdx.x;
    // Reproduce the original 128 -> 64 -> 32 tree with the same ordered
    // __fadd_rn operands. This is not a sequential sum or XOR reduction.
    const float a = __fadd_rn(sums[j], sums[j + 128]);
    const float b = __fadd_rn(sums[j + 64], sums[j + 192]);
    const float c = __fadd_rn(sums[j + 32], sums[j + 160]);
    const float d = __fadd_rn(sums[j + 96], sums[j + 224]);
    float sum = __fadd_rn(__fadd_rn(a, b), __fadd_rn(c, d));
#pragma unroll
    for (unsigned width = 16; width; width >>= 1) {
      const float other = __shfl_down_sync(0xffffffffU, sum, width);
      if (j < width) sum = __fadd_rn(sum, other);
    }
    if (j == 0) sums[0] = sum;
  }
  __syncthreads();
  const float inverse = rsqrtf(__fadd_rn(__fmul_rn(sums[0], 1.0F / hidden), 1.0e-6F));
  for (unsigned lane = 0; lane < hidden / threads; ++lane) {
    const unsigned i = threadIdx.x + lane * threads;
    // IR native: (FP32 normalized).to(BF16) * BF16 gamma, then BF16 output.
    const float normalized = bf16(narrow(__fmul_rn(values[lane], inverse)));
    output[i] = narrow(__fmul_rn(normalized, bf16(gamma[i])));
    if (mode == 0) residual[i] = input[i];
    else if (mode == 1) residual[i] = narrow(values[lane]);
  }
}

extern "C" __global__ void qwen3_basic_greedy(const std::uint16_t* input, std::int64_t* output) {
  __shared__ float best_values[threads];
  __shared__ std::int64_t best_ids[threads];
  __shared__ unsigned invalid[threads];
  float best = 0.0F;
  std::int64_t id = -1;
  unsigned bad{};
  for (unsigned i = threadIdx.x; i < vocabulary; i += threads) {
    const auto bits = input[i];
    if ((bits & 0x7f80U) == 0x7f80U) { bad = 1; continue; }
    const float value = bf16(bits);
    if (id < 0 || value > best || (value == best && i < id)) { best = value; id = i; }
  }
  best_values[threadIdx.x] = best; best_ids[threadIdx.x] = id; invalid[threadIdx.x] = bad;
  __syncthreads();
  for (unsigned width = threads / 2; width; width >>= 1) {
    if (threadIdx.x < width) {
      const auto other = threadIdx.x + width;
      invalid[threadIdx.x] |= invalid[other];
      if (best_ids[other] >= 0 && (best_ids[threadIdx.x] < 0 ||
          best_values[other] > best_values[threadIdx.x] ||
          (best_values[other] == best_values[threadIdx.x] && best_ids[other] < best_ids[threadIdx.x]))) {
        best_values[threadIdx.x] = best_values[other]; best_ids[threadIdx.x] = best_ids[other];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (invalid[0]) { __trap(); return; }
    *output = best_ids[0];
  }
}

// The pinned BF16/E128 specialization has 16 lanes per row, eight contiguous
// values per lane, and XOR reductions in 8/4/2/1 order. Preserve its FP32
// softmax before ranking, smaller-ID ties and selected-order renormalization.
extern "C" __global__ void qwen3_basic_top8(const std::uint16_t* input,
    std::int32_t* output_ids, float* output_weights) {
  if (threadIdx.x >= 16) return;
  input += blockIdx.x * 128;
  output_ids += blockIdx.x * 8;
  output_weights += blockIdx.x * 8;
  constexpr unsigned active = 0x0000ffffU;
  float values[8];
  unsigned bad{};
  for (unsigned i = 0; i < 8; ++i) {
    const auto bits = input[threadIdx.x * 8 + i];
    bad |= (bits & 0x7f80U) == 0x7f80U;
    values[i] = bf16(bits);
  }
  // Unlike upstream graph-padding sanitization, this real-token contract fails
  // closed on nonfinite input. No output has been touched before the trap.
  if (__any_sync(active, bad)) { if (threadIdx.x == 0) __trap(); return; }
  float maximum = values[0];
  for (unsigned i = 1; i < 8; ++i) maximum = fmaxf(maximum, values[i]);
  for (unsigned mask = 8; mask; mask >>= 1)
    maximum = fmaxf(maximum, __shfl_xor_sync(active, maximum, mask, 16));
  float sum = 0.0F;
  for (unsigned i = 0; i < 8; ++i) {
    values[i] = expf(__fsub_rn(values[i], maximum));
    sum = __fadd_rn(sum, values[i]);
  }
  for (unsigned mask = 8; mask; mask >>= 1)
    sum = __fadd_rn(sum, __shfl_xor_sync(active, sum, mask, 16));
  const float reciprocal = 1.0F / sum;
  for (unsigned i = 0; i < 8; ++i) values[i] = __fmul_rn(values[i], reciprocal);

  float chosen[8];
  int chosen_ids[8];
  float selected_sum = 0.0F;
  for (unsigned ordinal = 0; ordinal < 8; ++ordinal) {
    float best = values[0];
    int expert = static_cast<int>(threadIdx.x * 8);
    for (unsigned i = 1; i < 8; ++i) {
      if (values[i] > best) { best = values[i]; expert = static_cast<int>(threadIdx.x * 8 + i); }
    }
    for (unsigned mask = 8; mask; mask >>= 1) {
      const float other = __shfl_xor_sync(active, best, mask, 16);
      const int other_id = __shfl_xor_sync(active, expert, mask, 16);
      if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
    }
    if (threadIdx.x == 0) {
      chosen[ordinal] = best; chosen_ids[ordinal] = expert;
      selected_sum = __fadd_rn(selected_sum, best);
    }
    if (static_cast<unsigned>(expert) / 8 == threadIdx.x) values[expert % 8] = -10000.0F;
  }
  if (threadIdx.x == 0) {
    const float scale = 1.0F / (selected_sum > 0.0F ? selected_sum : 1.0F);
    for (unsigned i = 0; i < 8; ++i) {
      output_ids[i] = chosen_ids[i]; output_weights[i] = __fmul_rn(chosen[i], scale);
    }
  }
}
