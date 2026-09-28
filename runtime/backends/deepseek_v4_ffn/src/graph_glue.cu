#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

__device__ int position(const std::uint64_t* cursor) {
  return static_cast<int>(*cursor);
}

__global__ void set_position(std::uint32_t* output,
                             const std::uint64_t* cursor) {
  if (threadIdx.x == 0) {
    output[0] = static_cast<std::uint32_t>(*cursor);
    output[1] = 0;
  }
}

__global__ void rope(__nv_bfloat16* values, const float* frequencies,
                     const std::uint64_t* cursor, int heads, int inverse,
                     int period) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= heads * 32) return;
  const int head = index / 32, pair = index % 32;
  const int offset = head * 512 + 448 + pair * 2;
  const int current = position(cursor);
  const int rope_position = period == 1 ? current : current / period * period;
  float sine, cosine;
  if (frequencies) {
    cosine = frequencies[(rope_position * 32 + pair) * 2];
    sine = frequencies[(rope_position * 32 + pair) * 2 + 1];
  } else {
    const float frequency =
        1.0F / powf(10000.0F, static_cast<float>(pair) / 32.0F);
    sincosf(__fmul_rn(static_cast<float>(rope_position), frequency),
            &sine, &cosine);
  }
  if (inverse) sine = -sine;
  const float real = __bfloat162float(values[offset]);
  const float imag = __bfloat162float(values[offset + 1]);
  values[offset] = __float2bfloat16_rn(
      fmaf(real, cosine, __fmul_rn(-imag, sine)));
  values[offset + 1] = __float2bfloat16_rn(
      fmaf(imag, cosine, __fmul_rn(real, sine)));
}

__global__ void index_rope(__nv_bfloat16* values, const float* frequencies,
                           const std::uint64_t* cursor, int heads,
                           int period) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= heads * 32) return;
  const int head = index / 32, pair = index % 32;
  values += head * 128;
  const int offset = 64 + pair * 2;
  const int current = position(cursor);
  const int rope_position = period == 1 ? current : current / period * period;
  const float cosine = frequencies[(rope_position * 32 + pair) * 2];
  const float sine = frequencies[(rope_position * 32 + pair) * 2 + 1];
  const float real = __bfloat162float(values[offset]);
  const float imag = __bfloat162float(values[offset + 1]);
  values[offset] = __float2bfloat16_rn(
      fmaf(real, cosine, __fmul_rn(-imag, sine)));
  values[offset + 1] = __float2bfloat16_rn(
      fmaf(imag, cosine, __fmul_rn(real, sine)));
}

__global__ void commit_kv(__nv_bfloat16* state,
                          const __nv_bfloat16* kv,
                          const __nv_bfloat16* fake_quantized,
                          const std::uint64_t* cursor) {
  const int index = static_cast<int>(threadIdx.x);
  if (index >= 512) return;
  auto* row = state + (position(cursor) % 128) * 512;
  row[index] = index < 448 ? fake_quantized[index] : kv[index];
}

__global__ void indices(int* output, const std::uint64_t* cursor,
                        int compressed_period, int compressed_capacity) {
  const int index = static_cast<int>(threadIdx.x);
  const int current = position(cursor);
  if (index < 128) output[index] = index <= current ? index : -1;
  if (index < compressed_capacity) {
    const int count = (current + 1) / compressed_period;
    output[128 + index] = index < count ? 128 + index : -1;
  }
}

__global__ void ratio4_store(const float* kv, const float* score,
                             const float* ape, float* kv_state,
                             float* score_state,
                             const std::uint64_t* cursor, int dimension) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= dimension) return;
  const int current = position(cursor);
  if (current == 0) {
#pragma unroll
    for (int slot = 0; slot < 8; ++slot)
      score_state[slot * dimension + index] =
          -__int_as_float(0x7f800000);
  }
  const int slot = 4 + current % 4;
  kv_state[slot * dimension + index] = kv[index];
  score_state[slot * dimension + index] =
      score[index] + ape[(current % 4) * dimension + index];
}

__global__ void ratio128_store(const float* kv, const float* score,
                               const float* ape, float* kv_state,
                               float* score_state,
                               const std::uint64_t* cursor) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= 512) return;
  const int current = position(cursor);
  if (current == 0) {
#pragma unroll 4
    for (int slot = 0; slot < 128; ++slot)
      score_state[slot * 512 + index] = -__int_as_float(0x7f800000);
  }
  const int offset = (current % 128) * 512 + index;
  kv_state[offset] = kv[index];
  score_state[offset] = score[index] + ape[offset];
}

__global__ void ratio4_commit(
    float* main_kv_state, float* main_score_state,
    float* index_kv_state, float* index_score_state,
    __nv_bfloat16* compressed, __nv_bfloat16* index_cache,
    const __nv_bfloat16* main_candidate,
    const __nv_bfloat16* main_fake_quantized,
    const __nv_bfloat16* index_candidate,
    const std::uint64_t* cursor) {
  const int current = position(cursor);
  if (current % 4 != 3) return;
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index < 4 * 1024) {
    main_kv_state[index] = main_kv_state[4 * 1024 + index];
    main_score_state[index] = main_score_state[4 * 1024 + index];
  }
  if (index < 4 * 256) {
    index_kv_state[index] = index_kv_state[4 * 256 + index];
    index_score_state[index] = index_score_state[4 * 256 + index];
  }
  const int row = current / 4;
  if (index < 512)
    compressed[row * 512 + index] =
        index < 448 ? main_fake_quantized[index] : main_candidate[index];
  if (index < 128)
    index_cache[row * 128 + index] = index_candidate[index];
}

__global__ void ratio128_pool(
    const float* kv_state, const float* score_state,
    const __nv_bfloat16* weight, __nv_bfloat16* output,
    const std::uint64_t* cursor) {
  if (position(cursor) != 127) return;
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

__global__ void ratio128_commit(__nv_bfloat16* compressed,
                                const __nv_bfloat16* candidate,
                                const __nv_bfloat16* fake_quantized,
                                const std::uint64_t* cursor) {
  const int index = static_cast<int>(threadIdx.x);
  if (position(cursor) == 127 && index < 512)
    compressed[index] = index < 448 ? fake_quantized[index] : candidate[index];
}

__global__ void ratio4_scored_indices(
    const __nv_bfloat16* logits, const __nv_bfloat16* weights, int* output,
    const std::uint64_t* cursor) {
  __shared__ float scores[4];
  __shared__ int ids[4];
  const int index = static_cast<int>(threadIdx.x);
  const int current = position(cursor);
  const int count = (current + 1) / 4;
  if (index < 128) output[index] = index <= current ? index : -1;
  if (index < 4) {
    output[128 + index] = -1;
    if (index < count) {
      const float scale = 0x1.6a09e6p-7F;
      float sum = 0.0F;
      for (int head = 0; head < 64; ++head) {
        const float logit = fmaxf(__bfloat162float(logits[head * 4 + index]),
                                  0.0F);
        const __nv_bfloat16 scaled_weight = __float2bfloat16_rn(
            __bfloat162float(weights[head]) * scale);
        const __nv_bfloat16 product = __float2bfloat16_rn(
            logit * __bfloat162float(scaled_weight));
        sum += __bfloat162float(product);
      }
      scores[index] = __bfloat162float(__float2bfloat16_rn(sum));
      ids[index] = index;
    }
  }
  __syncthreads();
  if (index != 0) return;
  for (int destination = 0; destination < count; ++destination) {
    int best = destination;
    for (int candidate = destination + 1; candidate < count; ++candidate)
      if (scores[candidate] > scores[best] ||
          (scores[candidate] == scores[best] && ids[candidate] > ids[best]))
        best = candidate;
    const float score = scores[destination];
    scores[destination] = scores[best];
    scores[best] = score;
    const int id = ids[destination];
    ids[destination] = ids[best];
    ids[best] = id;
    output[128 + destination] = 128 + ids[destination];
  }
}

}  // namespace

extern "C" cudaError_t mirage_deepseek_v4_graph_set_position(
    void* output, const void* cursor, cudaStream_t stream) {
  set_position<<<1, 1, 0, stream>>>(static_cast<std::uint32_t*>(output),
                                   static_cast<const std::uint64_t*>(cursor));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_graph_rope(
    void* values, const void* frequencies, const void* cursor, int heads,
    int inverse, int period, cudaStream_t stream) {
  rope<<<(heads * 32 + 255) / 256, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(values), static_cast<const float*>(frequencies),
      static_cast<const std::uint64_t*>(cursor), heads, inverse, period);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_graph_index_rope(
    void* values, const void* frequencies, const void* cursor, int heads,
    int period, cudaStream_t stream) {
  index_rope<<<(heads * 32 + 255) / 256, 256, 0, stream>>>(
      static_cast<__nv_bfloat16*>(values), static_cast<const float*>(frequencies),
      static_cast<const std::uint64_t*>(cursor), heads, period);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_graph_commit_kv(
    void* state, const void* kv, const void* fake_quantized,
    const void* cursor, cudaStream_t stream) {
  commit_kv<<<1, 512, 0, stream>>>(
      static_cast<__nv_bfloat16*>(state),
      static_cast<const __nv_bfloat16*>(kv),
      static_cast<const __nv_bfloat16*>(fake_quantized),
      static_cast<const std::uint64_t*>(cursor));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_graph_indices(
    void* output, const void* cursor, int compressed_period,
    int compressed_capacity, cudaStream_t stream) {
  indices<<<1, 256, 0, stream>>>(static_cast<int*>(output),
      static_cast<const std::uint64_t*>(cursor), compressed_period,
      compressed_capacity);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_graph_ratio4_store(
    const void* kv, const void* score, const void* ape, void* kv_state,
    void* score_state, const void* cursor, int dimension,
    cudaStream_t stream) {
  ratio4_store<<<(dimension + 255) / 256, 256, 0, stream>>>(
      static_cast<const float*>(kv), static_cast<const float*>(score),
      static_cast<const float*>(ape), static_cast<float*>(kv_state),
      static_cast<float*>(score_state),
      static_cast<const std::uint64_t*>(cursor), dimension);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_graph_ratio128_store(
    const void* kv, const void* score, const void* ape, void* kv_state,
    void* score_state, const void* cursor, cudaStream_t stream) {
  ratio128_store<<<2, 256, 0, stream>>>(
      static_cast<const float*>(kv), static_cast<const float*>(score),
      static_cast<const float*>(ape), static_cast<float*>(kv_state),
      static_cast<float*>(score_state),
      static_cast<const std::uint64_t*>(cursor));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_graph_ratio4_commit(
    void* main_kv_state, void* main_score_state, void* index_kv_state,
    void* index_score_state, void* compressed, void* index_cache,
    const void* main_candidate, const void* main_fake_quantized,
    const void* index_candidate, const void* cursor, cudaStream_t stream) {
  ratio4_commit<<<16, 256, 0, stream>>>(
      static_cast<float*>(main_kv_state),
      static_cast<float*>(main_score_state),
      static_cast<float*>(index_kv_state),
      static_cast<float*>(index_score_state),
      static_cast<__nv_bfloat16*>(compressed),
      static_cast<__nv_bfloat16*>(index_cache),
      static_cast<const __nv_bfloat16*>(main_candidate),
      static_cast<const __nv_bfloat16*>(main_fake_quantized),
      static_cast<const __nv_bfloat16*>(index_candidate),
      static_cast<const std::uint64_t*>(cursor));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_graph_ratio128_pool(
    const void* kv_state, const void* score_state, const void* weight,
    void* output, const void* cursor, cudaStream_t stream) {
  ratio128_pool<<<1, 256, 0, stream>>>(
      static_cast<const float*>(kv_state),
      static_cast<const float*>(score_state),
      static_cast<const __nv_bfloat16*>(weight),
      static_cast<__nv_bfloat16*>(output),
      static_cast<const std::uint64_t*>(cursor));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_graph_ratio128_commit(
    void* compressed, const void* candidate, const void* fake_quantized,
    const void* cursor, cudaStream_t stream) {
  ratio128_commit<<<1, 512, 0, stream>>>(
      static_cast<__nv_bfloat16*>(compressed),
      static_cast<const __nv_bfloat16*>(candidate),
      static_cast<const __nv_bfloat16*>(fake_quantized),
      static_cast<const std::uint64_t*>(cursor));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_graph_ratio4_scored_indices(
    const void* logits, const void* weights, void* output,
    const void* cursor, cudaStream_t stream) {
  ratio4_scored_indices<<<1, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(logits),
      static_cast<const __nv_bfloat16*>(weights), static_cast<int*>(output),
      static_cast<const std::uint64_t*>(cursor));
  return cudaGetLastError();
}
