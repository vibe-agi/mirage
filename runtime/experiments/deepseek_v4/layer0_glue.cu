// Mirage-owned hash-layer Attention scheduling/state glue.
#include <cuda_bf16.h>

extern "C" __global__ void deepseek_v4_embedding_expand(
    const long long* token, const __nv_bfloat16* weight,
    __nv_bfloat16* hidden) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index < 4 * 4096) {
    hidden[index] = weight[token[0] * 4096 + index % 4096];
  }
}

extern "C" __global__ void deepseek_v4_hc_head_coeff(
    const float* flat, const float* mixes, const float* scale,
    const float* base, float* pre) {
  const int thread = static_cast<int>(threadIdx.x);
  const auto* vectors = reinterpret_cast<const float4*>(flat);
  float square_sum = 0.0F;
  for (int index = thread; index < 4 * 4096 / 4;
       index += static_cast<int>(blockDim.x)) {
    const float4 value = vectors[index];
    square_sum = __fadd_rn(square_sum, __fmul_rn(value.x, value.x));
    square_sum = __fadd_rn(square_sum, __fmul_rn(value.y, value.y));
    square_sum = __fadd_rn(square_sum, __fmul_rn(value.z, value.z));
    square_sum = __fadd_rn(square_sum, __fmul_rn(value.w, value.w));
  }
  __shared__ float partial[256];
  partial[thread] = square_sum;
  for (int offset = 128; offset >= 32; offset /= 2) {
    __syncthreads();
    if (thread < offset) {
      square_sum = __fadd_rn(square_sum, partial[thread + offset]);
      partial[thread] = square_sum;
    }
  }
  __syncthreads();
  if (thread < 32) {
    for (int offset = 16; offset != 0; offset /= 2) {
      square_sum = __fadd_rn(
          square_sum, __shfl_down_sync(0xffffffffU, square_sum, offset));
    }
  }
  __shared__ float inverse_rms;
  if (thread == 0) {
    inverse_rms = rsqrtf(
        __fadd_rn(__fmul_rn(square_sum, 0x1p-14F), 1.0e-6F));
  }
  __syncthreads();
  if (thread < 4) {
    const float projected = __fmul_rn(mixes[thread], inverse_rms);
    const float shifted = __fadd_rn(
        __fmul_rn(projected, scale[0]), base[thread]);
    pre[thread] = __fdividef(1.0F, __fadd_rn(1.0F, expf(-shifted))) + 1.0e-6F;
  }
}

extern "C" __global__ void deepseek_v4_greedy_argmax(
    const float* logits, long long* output) {
  __shared__ float values[256];
  __shared__ int indices[256];
  const int lane = static_cast<int>(threadIdx.x);
  float best = -__int_as_float(0x7f800000);
  int best_index = 0;
  for (int index = lane; index < 129280; index += 256) {
    const float value = logits[index];
    if (value > best || (value == best && index < best_index)) {
      best = value;
      best_index = index;
    }
  }
  values[lane] = best;
  indices[lane] = best_index;
  __syncthreads();
  for (int width = 128; width != 0; width /= 2) {
    if (lane < width &&
        (values[lane + width] > values[lane] ||
         (values[lane + width] == values[lane] &&
          indices[lane + width] < indices[lane]))) {
      values[lane] = values[lane + width];
      indices[lane] = indices[lane + width];
    }
    __syncthreads();
  }
  if (lane == 0) output[0] = indices[0];
}

extern "C" __global__ void deepseek_v4_window_indices(
    int* output, int position) {
  const int index = static_cast<int>(threadIdx.x);
  if (index < 128) output[index] = index <= position ? index : -1;
}

extern "C" __global__ void deepseek_v4_bf16_to_fp32_4096(
    const __nv_bfloat16* input, float* output) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index < 4096) output[index] = __bfloat162float(input[index]);
}

extern "C" __global__ void deepseek_v4_ratio4_store_tail(
    const float* kv, const float* score, const float* ape,
    float* kv_state, float* score_state, int position, int dimension) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= dimension) return;
  const int slot = 4 + position % 4;
  kv_state[slot * dimension + index] = kv[index];
  score_state[slot * dimension + index] =
      score[index] + ape[(position % 4) * dimension + index];
}

extern "C" __global__ void deepseek_v4_ratio128_store_tail(
    const float* kv, const float* score, const float* ape,
    float* kv_state, float* score_state, int position) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= 512) return;
  const int offset = (position % 128) * 512 + index;
  kv_state[offset] = kv[index];
  score_state[offset] = score[index] + ape[offset];
}

extern "C" __global__ void deepseek_v4_table_rope(
    __nv_bfloat16* values, const float* frequencies, int position,
    int heads, int inverse) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= heads * 32) return;
  const int head = index / 32;
  const int pair = index % 32;
  const int offset = head * 512 + 448 + pair * 2;
  const float real = __bfloat162float(values[offset]);
  const float imag = __bfloat162float(values[offset + 1]);
  const float cosine = frequencies[(position * 32 + pair) * 2];
  float sine = frequencies[(position * 32 + pair) * 2 + 1];
  if (inverse != 0) sine = -sine;
  values[offset] = __float2bfloat16_rn(
      fmaf(real, cosine, __fmul_rn(-imag, sine)));
  values[offset + 1] = __float2bfloat16_rn(
      fmaf(imag, cosine, __fmul_rn(real, sine)));
}

extern "C" __global__ void deepseek_v4_index_table_rope(
    __nv_bfloat16* values, const float* frequencies, int position) {
  values += static_cast<int>(blockIdx.x) * 128;
  const int pair = static_cast<int>(threadIdx.x);
  if (pair >= 32) return;
  const int offset = 64 + pair * 2;
  const float real = __bfloat162float(values[offset]);
  const float imag = __bfloat162float(values[offset + 1]);
  const float cosine = frequencies[(position * 32 + pair) * 2];
  const float sine = frequencies[(position * 32 + pair) * 2 + 1];
  values[offset] = __float2bfloat16_rn(
      fmaf(real, cosine, __fmul_rn(-imag, sine)));
  values[offset + 1] = __float2bfloat16_rn(
      fmaf(imag, cosine, __fmul_rn(real, sine)));
}

extern "C" __global__ void deepseek_v4_ratio4_pool_norm(
    const float* kv_state, const float* score_state,
    const __nv_bfloat16* weight, __nv_bfloat16* output, int dimension) {
  __shared__ __nv_bfloat16 pooled[512];
  __shared__ float reduction[256];
  for (int index = static_cast<int>(threadIdx.x); index < dimension;
       index += static_cast<int>(blockDim.x)) {
    float maximum = -__int_as_float(0x7f800000);
    for (int slot = 0; slot < 8; ++slot) {
      const int source = slot * (2 * dimension) +
                         (slot < 4 ? index : dimension + index);
      maximum = fmaxf(maximum, score_state[source]);
    }
    float numerator = 0.0F, denominator = 0.0F;
    for (int slot = 0; slot < 8; ++slot) {
      const int source = slot * (2 * dimension) +
                         (slot < 4 ? index : dimension + index);
      const float factor = expf(score_state[source] - maximum);
      numerator = fmaf(kv_state[source], factor, numerator);
      denominator += factor;
    }
    pooled[index] = __float2bfloat16_rn(numerator / denominator);
  }
  __syncthreads();
  float square_sum = 0.0F;
  for (int index = static_cast<int>(threadIdx.x); index < dimension;
       index += static_cast<int>(blockDim.x)) {
    const float value = __bfloat162float(pooled[index]);
    square_sum = fmaf(value, value, square_sum);
  }
  reduction[threadIdx.x] = square_sum;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (threadIdx.x < stride)
      reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(reduction[0] / static_cast<float>(dimension) +
                             1.0e-6F);
  for (int index = static_cast<int>(threadIdx.x); index < dimension;
       index += static_cast<int>(blockDim.x)) {
    output[index] = __float2bfloat16_rn(
        __bfloat162float(weight[index]) *
        (__bfloat162float(pooled[index]) * scale));
  }
}

extern "C" __global__ void deepseek_v4_ratio128_pool_norm(
    const float* kv_state, const float* score_state,
    const __nv_bfloat16* weight, __nv_bfloat16* output) {
  __shared__ __nv_bfloat16 pooled[512];
  __shared__ float reduction[256];
  for (int index = static_cast<int>(threadIdx.x); index < 512;
       index += static_cast<int>(blockDim.x)) {
    float maximum = -__int_as_float(0x7f800000);
    for (int slot = 0; slot < 128; ++slot)
      maximum = fmaxf(maximum, score_state[slot * 512 + index]);
    float numerator = 0.0F, denominator = 0.0F;
    for (int slot = 0; slot < 128; ++slot) {
      const float factor = expf(score_state[slot * 512 + index] - maximum);
      numerator = fmaf(kv_state[slot * 512 + index], factor, numerator);
      denominator += factor;
    }
    pooled[index] = __float2bfloat16_rn(numerator / denominator);
  }
  __syncthreads();
  float square_sum = 0.0F;
  for (int index = static_cast<int>(threadIdx.x); index < 512;
       index += static_cast<int>(blockDim.x)) {
    const float value = __bfloat162float(pooled[index]);
    square_sum = fmaf(value, value, square_sum);
  }
  reduction[threadIdx.x] = square_sum;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (threadIdx.x < stride)
      reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(reduction[0] / 512.0F + 1.0e-6F);
  for (int index = static_cast<int>(threadIdx.x); index < 512;
       index += static_cast<int>(blockDim.x))
    output[index] = __float2bfloat16_rn(
        __bfloat162float(weight[index]) *
        (__bfloat162float(pooled[index]) * scale));
}

extern "C" __global__ void deepseek_v4_hadamard128(__nv_bfloat16* values) {
  values += static_cast<int>(blockIdx.x) * 128;
  __shared__ float data[128];
  const int index = static_cast<int>(threadIdx.x);
  if (index < 128) data[index] = __bfloat162float(values[index]);
  __syncthreads();
  for (int stride = 1; stride < 128; stride <<= 1) {
    if (index < 64) {
      const int group = index / stride;
      const int lane = index % stride;
      const int left = group * (2 * stride) + lane;
      const int right = left + stride;
      const float a = data[left], b = data[right];
      data[left] = a + b;
      data[right] = a - b;
    }
    __syncthreads();
  }
  if (index < 128)
    values[index] = __float2bfloat16_rn(data[index] * 0x1.6a09e6p-4F);
}

extern "C" __global__ void deepseek_v4_ratio4_indices(
    int* output, int position, int compressed_count) {
  const int index = static_cast<int>(threadIdx.x);
  if (index < 128) output[index] = index <= position ? index : -1;
  if (index < compressed_count) output[128 + index] = 128 + index;
}

extern "C" __global__ void deepseek_v4_ratio4_scored_indices(
    const __nv_bfloat16* logits, const __nv_bfloat16* weights,
    int* output, int position, int compressed_count) {
  __shared__ float scores[512];
  __shared__ int ids[512];
  const int index = static_cast<int>(threadIdx.x);
  if (index < 128) output[index] = index <= position ? index : -1;
  if (index < compressed_count) {
    const float scale = 0x1.6a09e6p-7F;  // 1 / sqrt(128 * 64)
    float sum = 0.0F;
    for (int head = 0; head < 64; ++head) {
      const float logit = fmaxf(
          __bfloat162float(logits[head * compressed_count + index]), 0.0F);
      const __nv_bfloat16 scaled_weight = __float2bfloat16_rn(
          __bfloat162float(weights[head]) * scale);
      const __nv_bfloat16 product = __float2bfloat16_rn(
          logit * __bfloat162float(scaled_weight));
      sum += __bfloat162float(product);
    }
    scores[index] = __bfloat162float(__float2bfloat16_rn(sum));
    ids[index] = index;
  }
  __syncthreads();
  if (index != 0) return;
  // ponytail: O(n^2) is bounded to 512 candidates; replace with radix Top-K
  // only when profiling shows Indexer selection matters at long context.
  for (int destination = 0; destination < compressed_count; ++destination) {
    int best = destination;
    for (int candidate = destination + 1; candidate < compressed_count;
         ++candidate) {
      if (scores[candidate] > scores[best] ||
          (scores[candidate] == scores[best] && ids[candidate] > ids[best])) {
        best = candidate;
      }
    }
    const float score = scores[destination];
    scores[destination] = scores[best];
    scores[best] = score;
    const int id = ids[destination];
    ids[destination] = ids[best];
    ids[best] = id;
    output[128 + destination] = 128 + ids[destination];
  }
}
