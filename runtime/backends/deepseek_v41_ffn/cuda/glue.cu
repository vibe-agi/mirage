#include <cuda_bf16.h>
#include "pdl_v41.cuh"
#include <cuda_fp8.h>
#include <math_constants.h>

extern "C" __global__ void deepseek_v41_embedding_expand(
    const long long* token, const __nv_bfloat16* weight,
    __nv_bfloat16* hidden, float* pre_mix) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int token_index = static_cast<int>(blockIdx.y);
  if (index < 4 * 5120) {
    hidden[token_index * 4 * 5120 + index] =
        weight[token[token_index] * 5120 + index % 5120];
  }
  if (index < 4) {
    pre_mix[token_index * 4 + index] = index == 0 ? 1.0F : 0.0F;
  }
}

__device__ __forceinline__ float block_sum(float value) {
  __shared__ float warps[32];
  for (int offset = 16; offset != 0; offset /= 2) {
    value = __fadd_rn(value, __shfl_down_sync(0xffffffffU, value, offset));
  }
  if ((threadIdx.x & 31) == 0) warps[threadIdx.x >> 5] = value;
  __syncthreads();
  value = threadIdx.x < (blockDim.x + 31) / 32 ? warps[threadIdx.x] : 0.0F;
  if (threadIdx.x < 32) {
    for (int offset = 16; offset != 0; offset /= 2) {
      value = __fadd_rn(value, __shfl_down_sync(0xffffffffU, value, offset));
    }
  }
  return value;
}

extern "C" __global__ void deepseek_v41_bf16_to_fp32(
    const __nv_bfloat16* input, float* output, int elements) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index < elements) output[index] = __bfloat162float(input[index]);
}

extern "C" __global__ void deepseek_v41_scale_mhc(
    const float* flat, float* mixes, int elements) {
  MIRAGE_V41_PDL_ENTRY();
  flat += static_cast<int>(blockIdx.x) * elements;
  mixes += static_cast<int>(blockIdx.x) * 24;
  float sums[4]{};
  const auto* vectors = reinterpret_cast<const float4*>(flat);
  const int thread = static_cast<int>(threadIdx.x + threadIdx.y * blockDim.x);
  const int threads = static_cast<int>(blockDim.x * blockDim.y);
  for (int index = thread; index < elements / 4; index += threads) {
    const float4 values = vectors[index];
    sums[0] = __fadd_rn(sums[0], __fmul_rn(values.x, values.x));
    sums[1] = __fadd_rn(sums[1], __fmul_rn(values.y, values.y));
    sums[2] = __fadd_rn(sums[2], __fmul_rn(values.z, values.z));
    sums[3] = __fadd_rn(sums[3], __fmul_rn(values.w, values.w));
  }
  float square_sum = __fadd_rn(__fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]),
                               sums[3]);
  __shared__ float partial[512];
  const int shared_index =
      static_cast<int>(threadIdx.x + threadIdx.y * blockDim.x);
  partial[shared_index] = square_sum;
  for (int offset = static_cast<int>(blockDim.x) / 2; offset >= 32;
       offset /= 2) {
    __syncthreads();
    if (threadIdx.x < offset) {
      square_sum = __fadd_rn(square_sum, partial[shared_index + offset]);
      partial[shared_index] = square_sum;
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    for (int offset = 16; offset != 0; offset /= 2) {
      square_sum = __fadd_rn(
          square_sum, __shfl_down_sync(0xffffffffU, square_sum, offset));
    }
  }
  partial[shared_index] = square_sum;
  __syncthreads();
  if (threadIdx.y == 0 && blockDim.y == 2) {
    square_sum = __fadd_rn(square_sum, partial[shared_index + blockDim.x]);
  }
  __shared__ float scale;
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    scale = rsqrtf(__fadd_rn(__fmul_rn(square_sum, 0x1.99999ap-15F),
                              1e-20F));
  }
  __syncthreads();
  if (threadIdx.x < 24 && threadIdx.y == 0) {
    mixes[threadIdx.x] = __fmul_rn(mixes[threadIdx.x], scale);
  }
}

extern "C" __global__ void deepseek_v41_hc_pre(
    const __nv_bfloat16* input, const float* pre, __nv_bfloat16* output) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int token = static_cast<int>(blockIdx.y);
  if (index >= 5120) return;
  input += token * 4 * 5120;
  pre += token * 4;
  output += token * 5120;
  float sum = 0.0F;
#pragma unroll
  for (int copy = 0; copy < 4; ++copy) {
    const float product = __fmul_rn(pre[copy], __bfloat162float(input[copy * 5120 + index]));
    sum = __fadd_rn(sum, product);
  }
  output[index] = __float2bfloat16_rn(sum);
}

extern "C" __global__ void deepseek_v41_rmsnorm(
    const __nv_bfloat16* input, const __nv_bfloat16* weight,
    __nv_bfloat16* output, int elements) {
  MIRAGE_V41_PDL_ENTRY();
  const int token =
      static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
  input += token * elements;
  output += token * elements;
  float sums[4]{};
  for (int index = static_cast<int>(threadIdx.x); index < elements / 4;
       index += static_cast<int>(blockDim.x)) {
    const int base = index * 4;
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      const float value = __bfloat162float(input[base + lane]);
      sums[lane] = __fadd_rn(sums[lane], __fmul_rn(value, value));
    }
  }
  float square_sum = __fadd_rn(__fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]),
                               sums[3]);
  __shared__ float partial[512];
  const int shared_index =
      static_cast<int>(threadIdx.x + threadIdx.y * blockDim.x);
  partial[shared_index] = square_sum;
  for (int offset = static_cast<int>(blockDim.x) / 2; offset >= 32;
       offset /= 2) {
    __syncthreads();
    if (threadIdx.x < offset) {
      square_sum = __fadd_rn(square_sum, partial[shared_index + offset]);
      partial[shared_index] = square_sum;
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    for (int offset = 16; offset != 0; offset /= 2) {
      square_sum = __fadd_rn(
          square_sum, __shfl_down_sync(0xffffffffU, square_sum, offset));
    }
  }
  __shared__ float scale[2];
  if (threadIdx.x == 0) {
    const float inverse_elements =
        elements == 5120 ? 0x1.99999ap-13F
        : elements == 1280 ? 0x1.99999ap-11F
        : elements == 512 ? 0x1p-9F
        : elements == 128 ? 0x1p-7F
                          : 1.0F / static_cast<float>(elements);
    scale[threadIdx.y] = rsqrtf(__fadd_rn(
        __fmul_rn(square_sum, inverse_elements), 1e-20F));
  }
  __syncthreads();
  for (int index = static_cast<int>(threadIdx.x); index < elements;
       index += static_cast<int>(blockDim.x)) {
    const float normalized =
        __fmul_rn(__bfloat162float(input[index]), scale[threadIdx.y]);
    output[index] = __float2bfloat16_rn(
        __fmul_rn(__bfloat162float(weight[index]), normalized));
  }
}

extern "C" __global__ void deepseek_v41_sum_bf16_pair(
    const __nv_bfloat16* left, const __nv_bfloat16* right,
    __nv_bfloat16* output) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int token = static_cast<int>(blockIdx.y);
  if (index < 5120) {
    left += token * 5120;
    right += token * 5120;
    output += token * 5120;
    output[index] = __float2bfloat16_rn(__fadd_rn(
        __bfloat162float(left[index]), __bfloat162float(right[index])));
  }
}

extern "C" __global__ void deepseek_v41_engram_dequantize_rows(
    const unsigned char* weight, const unsigned char* scale,
    __nv_bfloat16* output) {
  MIRAGE_V41_PDL_ENTRY();
  const int row = static_cast<int>(blockIdx.x);
  const int token = static_cast<int>(blockIdx.y);
  const int column = static_cast<int>(threadIdx.x);
  __nv_fp8_e4m3 value;
  __nv_fp8_e8m0 factor;
  value.__x = weight[(token * 24 + row) * 256 + column];
  factor.__x = scale[(token * 24 + row) * 8 + column / 32];
  output[(token * 24 + row) * 256 + column] =
      __float2bfloat16_rn(static_cast<float>(value) * static_cast<float>(factor));
}

extern "C" __global__ void deepseek_v41_engram_gate(
    const __nv_bfloat16* x, const __nv_bfloat16* kv,
    const __nv_bfloat16* q_weight, const __nv_bfloat16* k_weight,
    float* gates, __nv_bfloat16* output) {
  MIRAGE_V41_PDL_ENTRY();
  __shared__ float h2[128];
  __shared__ float k2[128];
  __shared__ float dot[128];
  __shared__ float gate;
  const int token = static_cast<int>(blockIdx.x) / 4;
  const int copy = static_cast<int>(blockIdx.x) % 4;
  x += token * 4 * 5120;
  kv += token * 5 * 5120;
  output += token * 4 * 5120;
  gates += token * 4;
  float local_h2[4]{}, local_k2[4]{}, local_dot[4]{};
  for (int vector = static_cast<int>(threadIdx.x); vector < 5120 / 4;
       vector += static_cast<int>(blockDim.x)) {
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      const int index = vector * 4 + lane;
      const float h = __bfloat162float(x[copy * 5120 + index]);
      const float key = __bfloat162float(kv[copy * 5120 + index]);
      const float hq = __fmul_rn(
          h, __bfloat162float(q_weight[copy * 5120 + index]));
      const float hqk = __fmul_rn(
          hq, __bfloat162float(k_weight[copy * 5120 + index]));
      local_h2[lane] = __fadd_rn(
          local_h2[lane], __fmul_rn(h, h));
      local_k2[lane] = __fadd_rn(
          local_k2[lane], __fmul_rn(key, key));
      local_dot[lane] = __fadd_rn(
          local_dot[lane], __fmul_rn(hqk, key));
    }
  }
  float h2_value = __fadd_rn(
      __fadd_rn(__fadd_rn(local_h2[0], local_h2[1]), local_h2[2]),
      local_h2[3]);
  float k2_value = __fadd_rn(
      __fadd_rn(__fadd_rn(local_k2[0], local_k2[1]), local_k2[2]),
      local_k2[3]);
  float dot_value = __fadd_rn(
      __fadd_rn(__fadd_rn(local_dot[0], local_dot[1]), local_dot[2]),
      local_dot[3]);
  // C1/C2 and C16 have different frozen reduction geometries. Keep the
  // 128-thread shared tree for scalar/two-row execution; a single-warp sum
  // changes rounded gates and can change later Expert routes.
  if (blockDim.x == 128) {
    h2[threadIdx.x] = h2_value;
    k2[threadIdx.x] = k2_value;
    dot[threadIdx.x] = dot_value;
    __syncthreads();
    for (int width = 64; width >= 32; width >>= 1) {
      if (threadIdx.x < width) {
        h2_value = __fadd_rn(h2_value, h2[threadIdx.x + width]);
        k2_value = __fadd_rn(k2_value, k2[threadIdx.x + width]);
        dot_value = __fadd_rn(dot_value, dot[threadIdx.x + width]);
        h2[threadIdx.x] = h2_value;
        k2[threadIdx.x] = k2_value;
        dot[threadIdx.x] = dot_value;
      }
      __syncthreads();
    }
  }
  for (int width = 16; width != 0; width >>= 1) {
    h2_value = __fadd_rn(
        h2_value, __shfl_down_sync(0xffffffffU, h2_value, width));
    k2_value = __fadd_rn(
        k2_value, __shfl_down_sync(0xffffffffU, k2_value, width));
    dot_value = __fadd_rn(
        dot_value, __shfl_down_sync(0xffffffffU, dot_value, width));
  }
  if (threadIdx.x == 0) {
    const float h_mean = __fmul_rn(h2_value, 0x1.99999ap-13F);
    const float k_mean = __fmul_rn(k2_value, 0x1.99999ap-13F);
    const float rstd = __fmul_rn(
        rsqrtf(__fadd_rn(h_mean, 1e-20F)),
        rsqrtf(__fadd_rn(k_mean, 1e-20F)));
    const float scaled_dot = __fmul_rn(dot_value, rstd);
    const float score = __fmul_rn(scaled_dot, 0x1.c9f25cp-7F);
    const float signed_root = copysignf(sqrtf(fmaxf(fabsf(score), 1e-6F)), score);
    gate = 1.0F / (1.0F + expf(-signed_root));
    gates[copy] = gate;
  }
  __syncthreads();
  const __nv_bfloat16* value = kv + 4 * 5120;
  for (int index = static_cast<int>(threadIdx.x); index < 5120;
       index += static_cast<int>(blockDim.x)) {
    const float h = __bfloat162float(x[copy * 5120 + index]);
    const float update = __fmul_rn(gate, __bfloat162float(value[index]));
    output[copy * 5120 + index] = __float2bfloat16_rn(
        __fadd_rn(h, update));
  }
}

extern "C" __global__ void deepseek_v41_rope(
    __nv_bfloat16* values, const float* frequencies, int position,
    int heads, int inverse) {
  MIRAGE_V41_PDL_ENTRY();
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

extern "C" __global__ void deepseek_v41_base_rope(
    __nv_bfloat16* values, int position, int heads, int inverse) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= heads * 32) return;
  const int head = index / 32;
  const int pair = index % 32;
  const int offset = head * 512 + 448 + pair * 2;
  // The provider rounds positive pow -> reciprocal -> outer product to FP32.
  // Negative pow is algebraically equal, but can change a BF16 rounding tie.
  const float frequency = 1.0F / powf(10000.0F, static_cast<float>(pair) / 32.0F);
  const float phase = __fmul_rn(static_cast<float>(position), frequency);
  float sine, cosine;
  sincosf(phase, &sine, &cosine);
  if (inverse != 0) sine = -sine;
  const float real = __bfloat162float(values[offset]);
  const float imag = __bfloat162float(values[offset + 1]);
  values[offset] = __float2bfloat16_rn(
      fmaf(real, cosine, __fmul_rn(-imag, sine)));
  values[offset + 1] = __float2bfloat16_rn(
      fmaf(imag, cosine, __fmul_rn(real, sine)));
}

extern "C" __global__ void deepseek_v41_index_rope(
    __nv_bfloat16* values, const float* frequencies, int position, int heads) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= heads * 32) return;
  const int head = index / 32;
  const int pair = index % 32;
  const int offset = head * 128 + 64 + pair * 2;
  const float real = __bfloat162float(values[offset]);
  const float imag = __bfloat162float(values[offset + 1]);
  const float cosine = frequencies[(position * 32 + pair) * 2];
  const float sine = frequencies[(position * 32 + pair) * 2 + 1];
  values[offset] = __float2bfloat16_rn(
      fmaf(real, cosine, __fmul_rn(-imag, sine)));
  values[offset + 1] = __float2bfloat16_rn(
      fmaf(imag, cosine, __fmul_rn(real, sine)));
}

extern "C" __global__ void deepseek_v41_compressor_pool_norm(
    const float* kv, const float* score, const __nv_bfloat16* weight,
    __nv_bfloat16* output) {
  MIRAGE_V41_PDL_ENTRY();
  __shared__ __nv_bfloat16 pooled[512];
  for (int index = static_cast<int>(threadIdx.x); index < 512;
       index += static_cast<int>(blockDim.x)) {
    const float maximum = fmaxf(score[index], score[512 + index]);
    const float left = expf(__fsub_rn(score[index], maximum));
    const float right = expf(__fsub_rn(score[512 + index], maximum));
    const float numerator = __fadd_rn(__fmul_rn(kv[index], left),
                                      __fmul_rn(kv[512 + index], right));
    pooled[index] = __float2bfloat16_rn(numerator / __fadd_rn(left, right));
  }
  __syncthreads();
  float square_sum = 0.0F;
  for (int index = static_cast<int>(threadIdx.x); index < 512;
       index += static_cast<int>(blockDim.x)) {
    const float value = __bfloat162float(pooled[index]);
    square_sum = __fadd_rn(square_sum, __fmul_rn(value, value));
  }
  square_sum = block_sum(square_sum);
  __shared__ float scale;
  if (threadIdx.x == 0) {
    scale = rsqrtf(__fadd_rn(square_sum / 512.0F, 1e-20F));
  }
  __syncthreads();
  for (int index = static_cast<int>(threadIdx.x); index < 512;
       index += static_cast<int>(blockDim.x)) {
    output[index] = __float2bfloat16_rn(__fmul_rn(
        __bfloat162float(weight[index]),
        __fmul_rn(__bfloat162float(pooled[index]), scale)));
  }
}

extern "C" __global__ void deepseek_v41_full_topk(
    int position, int compressed_count, int* output) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int window_tokens = position == 0 ? 1 : 128;
  if (index < window_tokens) {
    if (position == 0) {
      output[0] = 0;
    } else {
      const int slot = (position % 128 + 1 + index) % 128;
      output[index] = slot <= position ? slot : -1;
    }
  }
  if (index < compressed_count) {
    output[window_tokens + index] = window_tokens + index;
  }
}

extern "C" __global__ void deepseek_v41_prefill2_topk(
    int compressed_count, int* output) {
  MIRAGE_V41_PDL_ENTRY();
  const int query = static_cast<int>(blockIdx.x);
  const int width = 2 + compressed_count;
  const int index = static_cast<int>(threadIdx.x);
  if (query >= 2 || index >= width) return;
  int value = -1;
  if (index <= query) value = index;
  if (index >= 2 && index - 2 <= query - (compressed_count == 1 ? 1 : 0)) {
    value = index;
  }
  output[query * width + index] = value;
}

extern "C" __global__ void deepseek_v41_hc_post(
    const __nv_bfloat16* value, const __nv_bfloat16* residual,
    const float* post, const float* comb, __nv_bfloat16* output) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int token = static_cast<int>(blockIdx.y);
  if (index >= 4 * 5120) return;
  value += token * 5120;
  residual += token * 4 * 5120;
  post += token * 4;
  comb += token * 16;
  output += token * 4 * 5120;
  const int destination = index / 5120;
  const int column = index % 5120;
  float residual_sum = 0.0F;
#pragma unroll
  for (int source = 0; source < 4; ++source) {
    const float product = __fmul_rn(
        comb[source * 4 + destination],
        __bfloat162float(residual[source * 5120 + column]));
    residual_sum = __fadd_rn(residual_sum, product);
  }
  const float branch = __fmul_rn(post[destination], __bfloat162float(value[column]));
  output[index] = __float2bfloat16_rn(__fadd_rn(branch, residual_sum));
}

extern "C" __global__ void deepseek_v41_ffn_finish(
    const float* routed, const __nv_bfloat16* shared,
    const __nv_bfloat16* residual, const float* post, const float* comb,
    __nv_bfloat16* output) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int token = static_cast<int>(blockIdx.y);
  if (index >= 4 * 5120) return;
  routed += token * 5120;
  shared += token * 5120;
  residual += token * 4 * 5120;
  post += token * 4;
  comb += token * 16;
  output += token * 4 * 5120;
  const int destination = index / 5120;
  const int column = index % 5120;
  const __nv_bfloat16 branch_bf16 = __float2bfloat16_rn(__fadd_rn(
      routed[column], __bfloat162float(shared[column])));
  float residual_sum = 0.0F;
#pragma unroll
  for (int source = 0; source < 4; ++source) {
    const float product = __fmul_rn(
        comb[source * 4 + destination],
        __bfloat162float(residual[source * 5120 + column]));
    residual_sum = __fadd_rn(residual_sum, product);
  }
  const float branch = __fmul_rn(post[destination], __bfloat162float(branch_bf16));
  output[index] = __float2bfloat16_rn(__fadd_rn(branch, residual_sum));
}

extern "C" __global__ void deepseek_v41_router_top6(
    const float* logits, const float* bias, float* scores,
    float* selection_scores, int* route_ids, float* route_weights) {
  MIRAGE_V41_PDL_ENTRY();
  const int token = static_cast<int>(blockIdx.x);
  logits += token * 384;
  scores += token * 384;
  selection_scores += token * 384;
  route_ids += token * 6;
  route_weights += token * 6;
  __shared__ int selected_ids[6];
  if (threadIdx.x == 0) {
    float best_scores[6] = {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F,
                            -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F};
    int best_ids[6] = {-1, -1, -1, -1, -1, -1};
    for (int expert = 0; expert < 384; ++expert) {
      const float score = sqrtf(log1pf(expf(logits[expert])));
      const float selected = score + bias[expert];
      scores[expert] = score;
      selection_scores[expert] = selected;
      for (int slot = 0; slot < 6; ++slot) {
        if (selected > best_scores[slot]) {
          for (int move = 5; move > slot; --move) {
            best_scores[move] = best_scores[move - 1];
            best_ids[move] = best_ids[move - 1];
          }
          best_scores[slot] = selected;
          best_ids[slot] = expert;
          break;
        }
      }
    }
    for (int slot = 0; slot < 6; ++slot) {
      selected_ids[slot] = best_ids[slot];
      route_ids[slot] = best_ids[slot];
    }
  }
  __syncthreads();
  const int lane = static_cast<int>(threadIdx.x);
  float total = lane < 6 ? scores[selected_ids[lane]] : 0.0F;
  for (int offset = 16; offset > 0; offset /= 2) {
    total += __shfl_down_sync(0xffffffffU, total, offset);
  }
  if (lane == 0) {
    for (int slot = 0; slot < 6; ++slot) {
      route_weights[slot] =
          scores[selected_ids[slot]] / (total + 1e-20F) * 1.5F;
    }
  }
}

extern "C" __global__ void deepseek_v41_weighted_swiglu(
    const __nv_bfloat16* gate, const __nv_bfloat16* up,
    const float* route_weights, int route_slot, __nv_bfloat16* output) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= 2304) return;
  const float gate_value = fminf(__bfloat162float(gate[index]), 10.0F);
  const float up_value = fminf(fmaxf(__bfloat162float(up[index]), -10.0F), 10.0F);
  const float activation = __fmul_rn(
      gate_value / (1.0F + expf(-gate_value)), up_value);
  output[index] = __float2bfloat16_rn(
      __fmul_rn(route_weights[route_slot], activation));
}

__device__ __forceinline__ int grouped_ordinal(
    int row, unsigned long long first, unsigned long long second) {
  return static_cast<int>(((row < 8 ? first : second) >>
                           ((row & 7) * 8)) & 0xffU);
}

extern "C" __global__ void deepseek_v41_group_pack_fp8(
    const unsigned char* input, const unsigned char* input_scale,
    unsigned char* packed, unsigned char* packed_scale,
    unsigned long long first, unsigned long long second) {
  MIRAGE_V41_PDL_ENTRY();
  const int row = static_cast<int>(blockIdx.y);
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int token = grouped_ordinal(row, first, second) / 6;
  if (index < 5120)
    packed[row * 5120 + index] = input[token * 5120 + index];
  if (index < 160)
    packed_scale[row * 160 + index] = input_scale[token * 160 + index];
}

extern "C" __global__ void deepseek_v41_group_weighted_swiglu(
    const __nv_bfloat16* gate, const __nv_bfloat16* up,
    const float* route_weights, __nv_bfloat16* output,
    unsigned long long first, unsigned long long second) {
  MIRAGE_V41_PDL_ENTRY();
  const int row = static_cast<int>(blockIdx.y);
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= 2304) return;
  const int ordinal = grouped_ordinal(row, first, second);
  const float gate_value =
      fminf(__bfloat162float(gate[row * 2304 + index]), 10.0F);
  const float up_value = fminf(
      fmaxf(__bfloat162float(up[row * 2304 + index]), -10.0F), 10.0F);
  const float activation = __fmul_rn(
      gate_value / (1.0F + expf(-gate_value)), up_value);
  output[row * 2304 + index] = __float2bfloat16_rn(
      __fmul_rn(route_weights[ordinal], activation));
}

extern "C" __global__ void deepseek_v41_group_add_bf16_to_fp32(
    const __nv_bfloat16* input, float* accumulator,
    unsigned long long first, unsigned long long second) {
  MIRAGE_V41_PDL_ENTRY();
  const int row = static_cast<int>(blockIdx.y);
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= 5120) return;
  const int token = grouped_ordinal(row, first, second) / 6;
  accumulator[token * 5120 + index] +=
      __bfloat162float(input[row * 5120 + index]);
}

extern "C" __global__ void deepseek_v41_swiglu(
    const __nv_bfloat16* gate, const __nv_bfloat16* up,
    __nv_bfloat16* output) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int token = static_cast<int>(blockIdx.y);
  if (index >= 2304) return;
  gate += token * 2304;
  up += token * 2304;
  output += token * 2304;
  const float gate_value = fminf(__bfloat162float(gate[index]), 10.0F);
  const float up_value = fminf(fmaxf(__bfloat162float(up[index]), -10.0F), 10.0F);
  output[index] = __float2bfloat16_rn(
      (gate_value / (1.0F + expf(-gate_value))) * up_value);
}

extern "C" __global__ void deepseek_v41_add_bf16_to_fp32(
    const __nv_bfloat16* input, float* accumulator) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index < 5120) accumulator[index] += __bfloat162float(input[index]);
}

extern "C" __global__ void deepseek_v41_add_fp32(
    const float* input, float* accumulator) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index < 5120) accumulator[index] += input[index];
}

extern "C" __global__ void deepseek_v41_combine(
    const float* routed, const __nv_bfloat16* shared,
    __nv_bfloat16* output) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int token = static_cast<int>(blockIdx.y);
  if (index < 5120) {
    routed += token * 5120;
    shared += token * 5120;
    output += token * 5120;
    output[index] = __float2bfloat16_rn(
        routed[index] + __bfloat162float(shared[index]));
  }
}

extern "C" __global__ void deepseek_v41_greedy_argmax(
    const float* logits, long long* output) {
  MIRAGE_V41_PDL_ENTRY();
  __shared__ float values[256];
  __shared__ int indices[256];
  const int lane = static_cast<int>(threadIdx.x);
  const int token = static_cast<int>(blockIdx.x);
  logits += token * 129280;
  float best = -CUDART_INF_F;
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
  if (lane == 0) output[token] = indices[0];
}
