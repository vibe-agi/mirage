#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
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
  // One pooled row per 128 positions: p127 writes row 0, p255 row 1 (commit
  // places it); the legacy p128 Package only ever reaches p127.
  if ((position(cursor) + 1) % 128 != 0) return;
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
  const int current = position(cursor);
  if ((current + 1) % 128 == 0 && index < 512)
    compressed[(current / 128) * 512 + index] =
        index < 448 ? fake_quantized[index] : candidate[index];
}

// capacity = compressed rows of the Package (4 for p16, 64 for p256); the
// index logits are [64 heads, capacity] and count <= capacity always holds.
constexpr int scored_capacity_limit = 64;
__global__ void ratio4_scored_indices(
    const __nv_bfloat16* logits, const __nv_bfloat16* weights, int* output,
    const std::uint64_t* cursor, int capacity) {
  __shared__ float scores[scored_capacity_limit];
  __shared__ int ids[scored_capacity_limit];
  __shared__ int unordered;
  const int index = static_cast<int>(threadIdx.x);
  const int current = position(cursor);
  const int count = (current + 1) / 4;
  // count <= capacity for every position the Package admits; the clamp only
  // keeps shared-memory and output indices in range.
  const int rows = min(count, capacity);
  if (index == 0) unordered = 0;
  if (index < 128) output[index] = index <= current ? index : -1;
  // Rows [count, capacity) stay -1; rows [0, count) are all written below.
  if (index < capacity && index >= rows) output[128 + index] = -1;
  if (index < rows) {
    const float scale = 0x1.6a09e6p-7F;
    float sum = 0.0F;
#pragma unroll 16
    for (int head = 0; head < 64; ++head) {
      const float logit = fmaxf(
          __bfloat162float(logits[head * capacity + index]), 0.0F);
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
  if (index < rows && isnan(scores[index])) atomicOr(&unordered, 1);
  __syncthreads();
  if (!unordered) {
    // Without NaN, (score descending, row descending on equal scores) is a
    // strict total order, so the former one-lane selection sort places row i
    // exactly at its rank; every lane computes its own rank in parallel.
    if (index < rows) {
      const float score = scores[index];
      int rank = 0;
      for (int other = 0; other < rows; ++other) {
        const float value = scores[other];
        rank += value > score || (value == score && other > index);
      }
      output[128 + rank] = 128 + index;
    }
    return;
  }
  // NaN scores: keep the former selection sort, whose placement of NaN rows
  // depends on the comparison sequence.
  if (index != 0) return;
  for (int destination = 0; destination < rows; ++destination) {
    int best = destination;
    for (int candidate = destination + 1; candidate < rows; ++candidate)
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
    const void* cursor, int capacity, cudaStream_t stream) {
  if (capacity <= 0 || capacity > scored_capacity_limit) return cudaErrorInvalidValue;
  ratio4_scored_indices<<<1, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(logits),
      static_cast<const __nv_bfloat16*>(weights), static_cast<int*>(output),
      static_cast<const std::uint64_t*>(cursor), capacity);
  return cudaGetLastError();
}

namespace {

// Bit-exact fusions of the admitted HC AOT (hc-aot-connected glue.cubin and
// the TileLang hc_split_sinkhorn cubin). Every rounding is spelled out so nvcc
// FMA contraction cannot drift from the frozen SASS.
__device__ __forceinline__ float hc_ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// CUDA 13.0 expf exactly as emitted in the frozen sinkhorn: e^x = 2^j * ex2(r).
// Callers apply the final multiply themselves because nvcc fused it with the
// following "+ 1" in the pre/post path but not in the comb path.
struct HcExp {
  float scale, mantissa;
};
__device__ __forceinline__ HcExp hc_exp(float x) {
  const float t = __saturatef(__fmaf_rn(x, __uint_as_float(0x3bbb989dU), 0.5F));
  const float j = __fmaf_rd(t, 252.0F, 12582913.0F);
  float r = __fadd_rn(j, -12583039.0F);
  r = __fmaf_rn(x, __uint_as_float(0x3fb8aa3bU), -r);
  r = __fmaf_rn(x, __uint_as_float(0x32a57060U), r);
  return {__uint_as_float(__float_as_uint(j) << 23), hc_ex2(r)};
}

// 1 / (1 + exp(-(mix * scale + base))), rounded as in the frozen sinkhorn.
__device__ __forceinline__ float hc_sigmoid(float mix, float scale, float base) {
  const HcExp e = hc_exp(__fsub_rn(0.0F, __fmaf_rn(mix, scale, base)));
  return __frcp_rn(__fmaf_rn(e.scale, e.mantissa, 1.0F));
}

__device__ __forceinline__ float hc_row_sum(float value) {
  value = __fadd_rn(0.0F, value);
  value = __fadd_rn(value, __shfl_xor_sync(0xffffffffU, value, 2));
  return __fadd_rn(value, __shfl_xor_sync(0xffffffffU, value, 1));
}

__device__ __forceinline__ float hc_column_sum(float value) {
  value = __fadd_rn(0.0F, value);
  value = __fadd_rn(value, __shfl_xor_sync(0xffffffffU, value, 8));
  return __fadd_rn(value, __shfl_xor_sync(0xffffffffU, value, 4));
}

// deepseek_v4_hc_scale_mixes + hc_split_sinkhorn_kernel(4, 20, 1e-6), one CTA
// of 256 threads. `values` are this thread's 16 float4 of the flat fp32 state
// (float4 index thread + 256 step); `mixes_in` are the 24 raw mixes. Writes the
// same mixes/rsqrt scratch the unfused pair left behind.
__device__ __forceinline__ void hc_scale_sinkhorn_body(
    const float4 (&values)[16], const float* mixes_in, float* mixes, float* rsqrt_output,
    const float* hc_scale, const float* hc_base, float* pre, float* post, float* comb) {
  __shared__ float partial[256];
  __shared__ float scaled[24];
  __shared__ float scale;
  const int thread = static_cast<int>(threadIdx.x);
  float sums[4]{};
#pragma unroll
  for (int step = 0; step < 16; ++step) {
    sums[0] = __fadd_rn(sums[0], __fmul_rn(values[step].x, values[step].x));
    sums[1] = __fadd_rn(sums[1], __fmul_rn(values[step].y, values[step].y));
    sums[2] = __fadd_rn(sums[2], __fmul_rn(values[step].z, values[step].z));
    sums[3] = __fadd_rn(sums[3], __fmul_rn(values[step].w, values[step].w));
  }
  float square_sum = __fadd_rn(__fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]),
                               sums[3]);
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
    for (int offset = 16; offset != 0; offset /= 2)
      square_sum = __fadd_rn(
          square_sum, __shfl_down_sync(0xffffffffU, square_sum, offset));
  }
  if (thread == 0) {
    scale = rsqrtf(__fadd_rn(__fmul_rn(square_sum, 0x1p-14F), 1e-6F));
    rsqrt_output[0] = scale;
  }
  __syncthreads();
  if (thread < 24) {
    scaled[thread] = __fmul_rn(mixes_in[thread], scale);
    mixes[thread] = scaled[thread];
  }
  __syncthreads();
  if (thread >= 32) return;
  if (thread < 4) {
    const float gate = hc_sigmoid(scaled[thread], hc_scale[0], hc_base[thread]);
    pre[thread] = __fadd_rn(gate, 1.0e-6F);
    const float out = hc_sigmoid(scaled[thread + 4], hc_scale[1],
                                 hc_base[thread + 4]);
    post[thread] = __fadd_rn(out, out);
  }
  const int cell = thread & 15;
  const float logit = __fmaf_rn(scaled[cell + 8], hc_scale[2], hc_base[cell + 8]);
  float maximum = fmaxf(logit, -__int_as_float(0x7f800000));
  maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, 2));
  maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, 1));
  const HcExp e = hc_exp(__fsub_rn(logit, maximum));
  float value = __fmul_rn(e.scale, e.mantissa);
  value = __fadd_rn(__fdiv_rn(value, hc_row_sum(value)), 1.0e-6F);
  value = __fdiv_rn(value, __fadd_rn(hc_column_sum(value), 1.0e-6F));
  for (int iteration = 1; iteration < 20; ++iteration) {
    value = __fdiv_rn(value, __fadd_rn(hc_row_sum(value), 1.0e-6F));
    value = __fdiv_rn(value, __fadd_rn(hc_column_sum(value), 1.0e-6F));
  }
  if (thread < 16) comb[cell] = value;
}

__global__ void __launch_bounds__(256) hc_scale_sinkhorn(
    const float* flat, float* mixes, float* rsqrt_output,
    const float* hc_scale, const float* hc_base, float* pre, float* post,
    float* comb) {
  const int thread = static_cast<int>(threadIdx.x);
  const auto* vectors = reinterpret_cast<const float4*>(flat);
  float4 values[16];
#pragma unroll
  for (int step = 0; step < 16; ++step) values[step] = vectors[thread + step * 256];
  hc_scale_sinkhorn_body(values, mixes, mixes, rsqrt_output, hc_scale, hc_base, pre, post,
                         comb);
}

// cublasSgemm(T, N, 24, 1, 16384) as cuBLAS 13.1.1 runs it on GB10:
// dot_kernel<float, 128, 0> over grid (18, 1, 24) (thread g of row z keeps
// acc0/acc1 over e = 2g + 4608 i and e + 1, block tree 64..2, then s0 + s1)
// and reduce_1Block_kernel<float, 128, 7> over the 18 partials, here with the
// fp32 state widened from its bf16 source in place (the former convert kernel
// is exactly that widening).
constexpr int hc_dot_blocks = 18;
__global__ void __launch_bounds__(128) hc_dot_bf16(
    const float* __restrict__ fn, const __nv_bfloat16* __restrict__ state,
    float* __restrict__ partial) {
  __shared__ float red[128];
  const unsigned t = threadIdx.x;
  const float* a = fn + static_cast<size_t>(blockIdx.z) * 16384;
  const auto* x = reinterpret_cast<const unsigned short*>(state);
  const unsigned g = blockIdx.x * 128U + t;
  constexpr unsigned step = hc_dot_blocks * 256U;
  float acc0 = 0.0F, acc1 = 0.0F;
  for (unsigned e = 2 * g; e < 16384U; e += step) {
    acc0 = __fmaf_rn(a[e], __uint_as_float(static_cast<unsigned>(x[e]) << 16), acc0);
    acc1 = __fmaf_rn(a[e + 1], __uint_as_float(static_cast<unsigned>(x[e + 1]) << 16), acc1);
  }
  red[t] = __fadd_rn(__fadd_rn(0.0F, acc0), acc1);
  __syncthreads();
  for (unsigned h = 64; h >= 2; h >>= 1) {
    if (t < h) red[t] = __fadd_rn(red[t], red[t + h]);
    __syncthreads();
  }
  if (t == 0) partial[blockIdx.z * hc_dot_blocks + blockIdx.x] = __fadd_rn(red[0], red[1]);
}

// reduce_1Block (n = 18 < 33: four lanes sum slots j, j + 4, .. j + 28 from +0,
// then ((((0 + r0) + r1) + r2) + r3), y = fma(r, 1, 0) + 0) for all 24 rows,
// then the scale/sinkhorn body on the widened state.
__global__ void __launch_bounds__(256) hc_reduce_scale_sinkhorn(
    const float* __restrict__ partial, const __nv_bfloat16* __restrict__ state,
    float* mixes, float* rsqrt_output, const float* hc_scale, const float* hc_base,
    float* pre, float* post, float* comb) {
  __shared__ float raw[24];
  const int thread = static_cast<int>(threadIdx.x);
  if (thread < 96) {
    const int row = thread >> 2, lane = thread & 3;
    const float* p = partial + row * hc_dot_blocks;
    float r = 0.0F;
    for (int j = lane;; j += 4) {
      r = __fadd_rn(j < hc_dot_blocks ? p[j] : 0.0F, r);
      if (j >= 28) break;
    }
    const float r1 = __shfl_down_sync(0xffffffffU, r, 1, 4);
    const float r2 = __shfl_down_sync(0xffffffffU, r, 2, 4);
    const float r3 = __shfl_down_sync(0xffffffffU, r, 3, 4);
    if (lane == 0) {
      float sum = __fadd_rn(0.0F, r);
      sum = __fadd_rn(sum, r1);
      sum = __fadd_rn(sum, r2);
      sum = __fadd_rn(sum, r3);
      raw[row] = __fadd_rn(__fmaf_rn(sum, 1.0F, 0.0F), 0.0F);
    }
  }
  const auto* pairs = reinterpret_cast<const uint2*>(state);
  float4 values[16];
#pragma unroll
  for (int step = 0; step < 16; ++step) {
    const uint2 v = pairs[thread + step * 256];
    values[step] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000U),
                               __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000U));
  }
  __syncthreads();
  hc_scale_sinkhorn_body(values, raw, mixes, rsqrt_output, hc_scale, hc_base, pre, post, comb);
}

__device__ __forceinline__ float hc_bf16(unsigned bits, int half) {
  return __uint_as_float((half ? bits & 0xffff0000U : bits << 16));
}

// The admitted TileLang act_quant_kernel, per block of 128 (quant_kv: 64)
// columns: amax = max|x| clamped to 1e-4, scale = UE8M0 round-up of
// amax * fl(1/448), y = E4M3 satfinite of clamp(x / scale, -448, 448). max is
// order-independent and x / 2^k is exact, so one warp per block with any lane
// assignment reproduces the AOT bytes; the literals are the AOT source's.
__device__ __forceinline__ float act_quant_scale(float amax) {
  const float v =
      fmaxf(amax, 0x1.a36e2eb1c432dp-14f) * 0x1.2492492492492p-9f;
  const unsigned bits = __float_as_uint(v);
  const int biased = static_cast<int>(((bits >> 23) & 255U) - 127U +
                                      ((bits & 0x7fffffU) != 0U ? 1U : 0U)) +
                     127;
  return __int_as_float(biased << 23);
}

__device__ __forceinline__ float act_quant_warp_amax(float amax) {
#pragma unroll
  for (int distance = 16; distance != 0; distance /= 2)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, distance));
  return amax;
}

// Two E4M3 bytes, the first value in the low byte.
__device__ __forceinline__ unsigned act_quant_pair(float a, float b,
                                                   float scale) {
  const float2 clamped =
      make_float2(fminf(fmaxf(__fdiv_rn(a, scale), -448.0F), 448.0F),
                  fminf(fmaxf(__fdiv_rn(b, scale), -448.0F), 448.0F));
  return __nv_cvt_float2_to_fp8x2(clamped, __NV_SATFINITE, __NV_E4M3);
}

// quant_kv's dequantized BF16 pair: the E4M3 value times the scale is exact.
__device__ __forceinline__ unsigned act_fake_quant_pair(float a, float b,
                                                        float scale) {
  const __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(act_quant_pair(a, b, scale)),
      __NV_E4M3);
  const float2 value = __half22float2(__half2(raw));
  const auto low = __bfloat16_as_ushort(
      __float2bfloat16_rn(__fmul_rn(value.x, scale)));
  const auto high = __bfloat16_as_ushort(
      __float2bfloat16_rn(__fmul_rn(value.y, scale)));
  return static_cast<unsigned>(low) | (static_cast<unsigned>(high) << 16);
}

// The AOT's (fp8_e8_t)scale, i.e. the __nv_fp8_e8m0(float) conversion: the
// biased exponent for a power of two, saturated for Inf, 0xff for NaN.
__device__ __forceinline__ std::uint8_t act_quant_exponent(float scale) {
  return __nv_cvt_float_to_e8m0(scale, __NV_SATFINITE, cudaRoundPosInf);
}

// Quantizes the four BF16 values a lane holds (columns 4c..4c+3 of chunk c);
// the 32 lanes of the warp hold exactly one 128-column block.
__device__ __forceinline__ void act_quant_chunk(const float (&value)[4],
                                                int chunk, std::uint8_t* fp8,
                                                std::uint8_t* scales) {
  float amax = 0.0F;
#pragma unroll
  for (int lane = 0; lane < 4; ++lane) amax = fmaxf(amax, fabsf(value[lane]));
  const float scale = act_quant_scale(act_quant_warp_amax(amax));
  reinterpret_cast<unsigned*>(fp8)[chunk] =
      act_quant_pair(value[0], value[1], scale) |
      (act_quant_pair(value[2], value[3], scale) << 16);
  if ((threadIdx.x & 31U) == 0) scales[chunk / 32] = act_quant_exponent(scale);
}

__device__ __forceinline__ unsigned hc_pack(float low, float high) {
  const auto a = __bfloat16_as_ushort(__float2bfloat16_rn(low));
  const auto b = __bfloat16_as_ushort(__float2bfloat16_rn(high));
  return static_cast<unsigned>(a) | (static_cast<unsigned>(b) << 16);
}

// deepseek_v4_hc_pre + deepseek_v4_hc_rmsnorm4096 in one CTA. Thread t keeps
// the 16 values rmsnorm assigned to it (index t + 256j in 4-element units), so
// the BF16-rounded pre_hidden never leaves registers. With Quant, warp w also
// quantizes 128-column block w + 8j of the BF16 output (act_quant, M=1).
template <bool Quant>
__global__ void __launch_bounds__(256) hc_pre_norm(
    const __nv_bfloat16* input, const float* pre, const __nv_bfloat16* gamma,
    __nv_bfloat16* output, std::uint8_t* fp8, std::uint8_t* scales) {
  __shared__ float partial[256];
  __shared__ float scale;
  const int thread = static_cast<int>(threadIdx.x);
  const auto* state = reinterpret_cast<const uint2*>(input);
  const auto* weight = reinterpret_cast<const uint2*>(gamma);
  const float mix[4]{pre[0], pre[1], pre[2], pre[3]};
  uint2 raw[4][4], gain[4];
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int chunk = thread + step * 256;
#pragma unroll
    for (int copy = 0; copy < 4; ++copy) raw[copy][step] = state[copy * 1024 + chunk];
    gain[step] = weight[chunk];
  }
  float value[16];
#pragma unroll
  for (int step = 0; step < 4; ++step) {
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      float sum = 0.0F;
#pragma unroll
      for (int copy = 0; copy < 4; ++copy) {
        const unsigned bits = lane < 2 ? raw[copy][step].x : raw[copy][step].y;
        sum = __fadd_rn(sum, __fmul_rn(mix[copy], hc_bf16(bits, lane & 1)));
      }
      value[step * 4 + lane] = __bfloat162float(__float2bfloat16_rn(sum));
    }
  }
  float sums[4]{};
#pragma unroll
  for (int step = 0; step < 4; ++step)
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      const float item = value[step * 4 + lane];
      sums[lane] = __fadd_rn(sums[lane], __fmul_rn(item, item));
    }
  float square_sum = __fadd_rn(__fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]),
                               sums[3]);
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
    for (int offset = 16; offset != 0; offset /= 2)
      square_sum = __fadd_rn(
          square_sum, __shfl_down_sync(0xffffffffU, square_sum, offset));
  }
  if (thread == 0)
    scale = rsqrtf(__fadd_rn(__fmul_rn(square_sum, 0x1p-12F), 1e-6F));
  __syncthreads();
  auto* result = reinterpret_cast<uint2*>(output);
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    float normed[4];
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      const unsigned bits = lane < 2 ? gain[step].x : gain[step].y;
      normed[lane] = __fmul_rn(hc_bf16(bits, lane & 1),
                               __fmul_rn(value[step * 4 + lane], scale));
    }
    result[thread + step * 256] = make_uint2(hc_pack(normed[0], normed[1]),
                                             hc_pack(normed[2], normed[3]));
    if constexpr (Quant) {
      float stored[4];
#pragma unroll
      for (int lane = 0; lane < 4; ++lane)
        stored[lane] = __bfloat162float(__float2bfloat16_rn(normed[lane]));
      act_quant_chunk(stored, thread + step * 256, fp8, scales);
    }
  }
}

}  // namespace

extern "C" cudaError_t mirage_deepseek_v4_hc_scale_sinkhorn(
    const void* flat, void* mixes, void* rsqrt_output, const void* hc_scale,
    const void* hc_base, void* pre, void* post, void* comb,
    cudaStream_t stream) {
  hc_scale_sinkhorn<<<1, 256, 0, stream>>>(
      static_cast<const float*>(flat), static_cast<float*>(mixes),
      static_cast<float*>(rsqrt_output), static_cast<const float*>(hc_scale),
      static_cast<const float*>(hc_base), static_cast<float*>(pre),
      static_cast<float*>(post), static_cast<float*>(comb));
  return cudaGetLastError();
}

// The HC coefficient chain in two launches: the bf16 state is widened inside
// the dot kernel (partial scratch: 24 x 18 floats), then one CTA reduces the
// partials and runs scale/sinkhorn. Same outputs as convert + cublasSgemm +
// hc_scale_sinkhorn.
extern "C" cudaError_t mirage_deepseek_v4_hc_coeff_fused(
    const void* state, const void* fn, void* partial, void* mixes, void* rsqrt_output,
    const void* hc_scale, const void* hc_base, void* pre, void* post, void* comb,
    cudaStream_t stream) {
  hc_dot_bf16<<<dim3(hc_dot_blocks, 1, 24), 128, 0, stream>>>(
      static_cast<const float*>(fn), static_cast<const __nv_bfloat16*>(state),
      static_cast<float*>(partial));
  hc_reduce_scale_sinkhorn<<<1, 256, 0, stream>>>(
      static_cast<const float*>(partial), static_cast<const __nv_bfloat16*>(state),
      static_cast<float*>(mixes), static_cast<float*>(rsqrt_output),
      static_cast<const float*>(hc_scale), static_cast<const float*>(hc_base),
      static_cast<float*>(pre), static_cast<float*>(post), static_cast<float*>(comb));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_hc_pre_norm(
    const void* input, const void* pre, const void* gamma, void* output,
    cudaStream_t stream) {
  hc_pre_norm<false><<<1, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input), static_cast<const float*>(pre),
      static_cast<const __nv_bfloat16*>(gamma),
      static_cast<__nv_bfloat16*>(output), nullptr, nullptr);
  return cudaGetLastError();
}

// hc_pre_norm followed by act_quant(4096, M=1) of its BF16 output.
extern "C" cudaError_t mirage_deepseek_v4_hc_pre_norm_quant(
    const void* input, const void* pre, const void* gamma, void* output,
    void* fp8, void* scales, cudaStream_t stream) {
  hc_pre_norm<true><<<1, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input), static_cast<const float*>(pre),
      static_cast<const __nv_bfloat16*>(gamma),
      static_cast<__nv_bfloat16*>(output), static_cast<std::uint8_t*>(fp8),
      static_cast<std::uint8_t*>(scales));
  return cudaGetLastError();
}

namespace {

// ffn_combine for a BF16 routed partial. Widening BF16 is exact, so the sum
// and its final rounding match the admitted FP32-input combine bit for bit.
__global__ void ffn_add_shared_bf16(const __nv_bfloat16* routed,
                                    const __nv_bfloat16* shared,
                                    __nv_bfloat16* output) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= 4096) return;
  output[index] = __float2bfloat16_rn(__fadd_rn(
      __bfloat162float(routed[index]), __bfloat162float(shared[index])));
}

// Local-shard argmax with the greedy kernel's exact order: larger value wins,
// equal values keep the smaller global index, NaN is never selected. The
// header is written only after every thread has finished reading the shard,
// so it may alias the shard's first elements. The peer's two slots are zeroed
// so a sum all-reduce carries both candidates unchanged.
__global__ void local_argmax(const float* logits, int count, int base_index,
                             float* header, int rank) {
  __shared__ float values[256];
  __shared__ int indices[256];
  const int lane = static_cast<int>(threadIdx.x);
  float best = -__int_as_float(0x7f800000);
  int best_index = base_index;
  for (int index = lane; index < count; index += 256) {
    const float value = logits[index];
    const int global = base_index + index;
    if (value > best || (value == best && global < best_index)) {
      best = value;
      best_index = global;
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
  if (lane == 0) {
    header[2 * rank] = values[0];
    header[2 * rank + 1] = static_cast<float>(indices[0]);
    header[2 * (1 - rank)] = 0.0F;
    header[2 * (1 - rank) + 1] = 0.0F;
  }
}

__global__ void greedy_from_local(const float* header, long long* output) {
  if (threadIdx.x != 0) return;
  const float v0 = header[0], v1 = header[2];
  const int i0 = static_cast<int>(header[1]), i1 = static_cast<int>(header[3]);
  const bool second = v1 > v0 || (v1 == v0 && i1 < i0);
  output[0] = second ? i1 : i0;
}

}  // namespace

extern "C" cudaError_t mirage_deepseek_v4_ffn_add_shared_bf16(
    const void* routed, const void* shared, void* output, cudaStream_t stream) {
  ffn_add_shared_bf16<<<16, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(routed),
      static_cast<const __nv_bfloat16*>(shared),
      static_cast<__nv_bfloat16*>(output));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_local_argmax(
    const void* logits, int count, int base_index, void* header, int rank,
    cudaStream_t stream) {
  local_argmax<<<1, 256, 0, stream>>>(static_cast<const float*>(logits), count,
                                      base_index, static_cast<float*>(header),
                                      rank);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_greedy_from_local(
    const void* header, void* output, cudaStream_t stream) {
  greedy_from_local<<<1, 32, 0, stream>>>(static_cast<const float*>(header),
                                          static_cast<long long*>(output));
  return cudaGetLastError();
}

namespace {

// Bit-exact fusions of the admitted attention glue (attention-aot-connected
// glue.cubin: head/weighted rmsnorm) with the RoPE tail above. The norm output
// is rounded to BF16 exactly where the unfused kernels stored it, and the
// rotation reads those BF16 values back, so the arithmetic is unchanged.
__device__ float fused_norm_scale(const __nv_bfloat16* input, int elements,
                                  float* partial, bool bf16_intermediate) {
  float sums[4]{};
  for (int index = static_cast<int>(threadIdx.x); index < elements / 4;
       index += static_cast<int>(blockDim.x)) {
    const int base = index * 4;
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      const float value = __bfloat162float(input[base + lane]);
      const float square = __fmul_rn(value, value);
      sums[lane] = __fadd_rn(sums[lane],
          bf16_intermediate ? __bfloat162float(__float2bfloat16_rn(square)) : square);
    }
  }
  float square_sum = __fadd_rn(__fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]),
                               sums[3]);
  const int tid = static_cast<int>(threadIdx.x);
  partial[tid] = square_sum;
  for (int offset = static_cast<int>(blockDim.x) / 2; offset >= 32;
       offset /= 2) {
    __syncthreads();
    if (tid < offset) {
      square_sum = __fadd_rn(square_sum, partial[tid + offset]);
      partial[tid] = square_sum;
    }
  }
  __syncthreads();
  if (tid < 32) {
    for (int offset = 16; offset != 0; offset /= 2)
      square_sum = __fadd_rn(
          square_sum, __shfl_down_sync(0xffffffffU, square_sum, offset));
  }
  if (tid == 0) {
    const float inverse = elements == 1024 ? 0x1p-10F : 0x1p-9F;
    float mean = __fmul_rn(square_sum, inverse);
    if (bf16_intermediate)
      mean = __bfloat162float(__float2bfloat16_rn(mean));
    float shifted = __fadd_rn(mean, 1e-6F);
    if (bf16_intermediate)
      shifted = __bfloat162float(__float2bfloat16_rn(shifted));
    float result = rsqrtf(shifted);
    if (bf16_intermediate)
      result = __bfloat162float(__float2bfloat16_rn(result));
    partial[0] = result;
  }
  __syncthreads();
  return partial[0];
}

// The period-1 RoPE of `rope` above on the BF16 tail kept in shared memory.
__device__ __forceinline__ void fused_rope_tail(
    __nv_bfloat16* output, const __nv_bfloat16* tail, const float* frequencies,
    const std::uint64_t* cursor, int position, int inverse) {
  const int pair = static_cast<int>(threadIdx.x);
  const int offset = 448 + pair * 2;
  const int rope_position = cursor ? static_cast<int>(*cursor) : position;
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
  const float real = __bfloat162float(tail[pair * 2]);
  const float imag = __bfloat162float(tail[pair * 2 + 1]);
  output[offset] = __float2bfloat16_rn(
      fmaf(real, cosine, __fmul_rn(-imag, sine)));
  output[offset + 1] = __float2bfloat16_rn(
      fmaf(imag, cosine, __fmul_rn(real, sine)));
}

// deepseek_v4_head_rmsnorm + rope, one head of 512 per CTA of 256 threads.
__global__ void __launch_bounds__(256) head_norm_rope(
    const __nv_bfloat16* input, __nv_bfloat16* output,
    __nv_bfloat16* scale_output, const float* frequencies,
    const std::uint64_t* cursor, int position, int inverse) {
  const int head = static_cast<int>(blockIdx.x);
  input += head * 512;
  output += head * 512;
  __shared__ float partial[256];
  __shared__ __nv_bfloat16 tail[64];
  const float scale = fused_norm_scale(input, 512, partial, true);
  if (threadIdx.x == 0) scale_output[head] = __float2bfloat16_rn(scale);
  for (int index = static_cast<int>(threadIdx.x); index < 512;
       index += static_cast<int>(blockDim.x)) {
    const __nv_bfloat16 value = __float2bfloat16_rn(
        __fmul_rn(__bfloat162float(input[index]), scale));
    output[index] = value;
    if (index >= 448) tail[index - 448] = value;
  }
  __syncthreads();
  if (threadIdx.x < 32)
    fused_rope_tail(output, tail, frequencies, cursor, position, inverse);
}

// deepseek_v4_weighted_rmsnorm(512) + rope, one CTA of 256 threads. With
// Quant, warps 0-6 then apply quant_kv (M=1) to the 448 no-RoPE columns,
// which the RoPE tail never touches.
template <bool Quant>
__global__ void __launch_bounds__(256) kv_norm_rope(
    const __nv_bfloat16* input, const __nv_bfloat16* weight,
    __nv_bfloat16* output, const float* frequencies,
    const std::uint64_t* cursor, int position, int inverse,
    __nv_bfloat16* nope, std::uint8_t* scales) {
  __shared__ float partial[256];
  __shared__ __nv_bfloat16 tail[64];
  [[maybe_unused]] __shared__ unsigned head[Quant ? 224 : 1];
  const float scale = fused_norm_scale(input, 512, partial, false);
  for (int index = static_cast<int>(threadIdx.x); index < 512;
       index += static_cast<int>(blockDim.x)) {
    const float normalized = __fmul_rn(__bfloat162float(input[index]), scale);
    const __nv_bfloat16 value = __float2bfloat16_rn(
        __fmul_rn(__bfloat162float(weight[index]), normalized));
    output[index] = value;
    if (index >= 448) tail[index - 448] = value;
    else if constexpr (Quant) reinterpret_cast<__nv_bfloat16*>(head)[index] = value;
  }
  __syncthreads();
  if (threadIdx.x < 32)
    fused_rope_tail(output, tail, frequencies, cursor, position, inverse);
  if constexpr (Quant) {
    if (threadIdx.x < 224) {
      // Warp b holds block b (64 columns), two columns per lane.
      const unsigned pair = head[threadIdx.x];
      const float a = hc_bf16(pair, 0), b = hc_bf16(pair, 1);
      const float block_scale = act_quant_scale(
          act_quant_warp_amax(fmaxf(fmaxf(0.0F, fabsf(a)), fabsf(b))));
      reinterpret_cast<unsigned*>(nope)[threadIdx.x] =
          act_fake_quant_pair(a, b, block_scale);
      if ((threadIdx.x & 31U) == 0)
        scales[threadIdx.x / 32] = act_quant_exponent(block_scale);
    }
  }
}

// deepseek_v4_weighted_rmsnorm(1024) + act_quant(1024, M=1): thread t owns
// columns 4t..4t+3, so warp w quantizes block w.
__global__ void __launch_bounds__(256) q_norm_quant(
    const __nv_bfloat16* input, const __nv_bfloat16* weight,
    __nv_bfloat16* output, std::uint8_t* fp8, std::uint8_t* scales) {
  __shared__ float partial[256];
  const float scale = fused_norm_scale(input, 1024, partial, false);
  const int chunk = static_cast<int>(threadIdx.x);
  const uint2 raw = reinterpret_cast<const uint2*>(input)[chunk];
  const uint2 gain = reinterpret_cast<const uint2*>(weight)[chunk];
  float value[4];
#pragma unroll
  for (int lane = 0; lane < 4; ++lane) {
    const float normalized =
        __fmul_rn(hc_bf16(lane < 2 ? raw.x : raw.y, lane & 1), scale);
    value[lane] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(
        hc_bf16(lane < 2 ? gain.x : gain.y, lane & 1), normalized)));
  }
  reinterpret_cast<uint2*>(output)[chunk] =
      make_uint2(hc_pack(value[0], value[1]), hc_pack(value[2], value[3]));
  act_quant_chunk(value, chunk, fp8, scales);
}

// act_quant(M=1) over `columns` (a multiple of 512): four warps per CTA, one
// 128-column block per warp.
__global__ void __launch_bounds__(128) act_quant_row(
    const __nv_bfloat16* input, std::uint8_t* fp8, std::uint8_t* scales) {
  const int chunk = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const uint2 raw = reinterpret_cast<const uint2*>(input)[chunk];
  const float value[4]{hc_bf16(raw.x, 0), hc_bf16(raw.x, 1),
                       hc_bf16(raw.y, 0), hc_bf16(raw.y, 1)};
  act_quant_chunk(value, chunk, fp8, scales);
}

// quant_kv (M=1): 448 columns in seven 64-column blocks, dequantized to BF16.
__global__ void __launch_bounds__(224) act_fake_quant_kv(
    const __nv_bfloat16* input, __nv_bfloat16* output, std::uint8_t* scales) {
  const unsigned pair = reinterpret_cast<const unsigned*>(input)[threadIdx.x];
  const float a = hc_bf16(pair, 0), b = hc_bf16(pair, 1);
  const float scale = act_quant_scale(
      act_quant_warp_amax(fmaxf(fmaxf(0.0F, fabsf(a)), fabsf(b))));
  reinterpret_cast<unsigned*>(output)[threadIdx.x] =
      act_fake_quant_pair(a, b, scale);
  if ((threadIdx.x & 31U) == 0)
    scales[threadIdx.x / 32] = act_quant_exponent(scale);
}

}  // namespace

extern "C" cudaError_t mirage_deepseek_v4_head_norm_rope(
    const void* input, void* output, void* scale_output, const void* frequencies,
    const void* cursor, int position, int heads, int inverse,
    cudaStream_t stream) {
  head_norm_rope<<<heads, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input),
      static_cast<__nv_bfloat16*>(output),
      static_cast<__nv_bfloat16*>(scale_output),
      static_cast<const float*>(frequencies),
      static_cast<const std::uint64_t*>(cursor), position, inverse);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_kv_norm_rope(
    const void* input, const void* weight, void* output, const void* frequencies,
    const void* cursor, int position, int inverse, cudaStream_t stream) {
  kv_norm_rope<false><<<1, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input),
      static_cast<const __nv_bfloat16*>(weight),
      static_cast<__nv_bfloat16*>(output),
      static_cast<const float*>(frequencies),
      static_cast<const std::uint64_t*>(cursor), position, inverse, nullptr,
      nullptr);
  return cudaGetLastError();
}

// kv_norm_rope followed by quant_kv (M=1) of its first 448 columns.
extern "C" cudaError_t mirage_deepseek_v4_kv_norm_rope_quant(
    const void* input, const void* weight, void* output, const void* frequencies,
    const void* cursor, int position, int inverse, void* nope, void* scales,
    cudaStream_t stream) {
  kv_norm_rope<true><<<1, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input),
      static_cast<const __nv_bfloat16*>(weight),
      static_cast<__nv_bfloat16*>(output),
      static_cast<const float*>(frequencies),
      static_cast<const std::uint64_t*>(cursor), position, inverse,
      static_cast<__nv_bfloat16*>(nope), static_cast<std::uint8_t*>(scales));
  return cudaGetLastError();
}

// deepseek_v4_weighted_rmsnorm(1024) followed by act_quant(1024, M=1).
extern "C" cudaError_t mirage_deepseek_v4_q_norm_quant(
    const void* input, const void* weight, void* output, void* fp8,
    void* scales, cudaStream_t stream) {
  q_norm_quant<<<1, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input),
      static_cast<const __nv_bfloat16*>(weight),
      static_cast<__nv_bfloat16*>(output), static_cast<std::uint8_t*>(fp8),
      static_cast<std::uint8_t*>(scales));
  return cudaGetLastError();
}

// act_quant for one row of `columns` BF16 values (a multiple of 512).
extern "C" cudaError_t mirage_deepseek_v4_act_quant_row(
    const void* input, void* fp8, void* scales, int columns,
    cudaStream_t stream) {
  if (columns <= 0 || columns % 512 != 0) return cudaErrorInvalidValue;
  act_quant_row<<<columns / 512, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input), static_cast<std::uint8_t*>(fp8),
      static_cast<std::uint8_t*>(scales));
  return cudaGetLastError();
}

// quant_kv for one row: 448 BF16 values -> dequantized BF16 + 7 UE8M0 scales.
extern "C" cudaError_t mirage_deepseek_v4_act_fake_quant_kv(
    const void* input, void* output, void* scales, cudaStream_t stream) {
  act_fake_quant_kv<<<1, 224, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input),
      static_cast<__nv_bfloat16*>(output), static_cast<std::uint8_t*>(scales));
  return cudaGetLastError();
}

namespace {
// L2 prefetch of a weight range ahead of its consumer (no data is read into
// registers or shared memory): 4 CTAs x 64 lanes, one 64 KiB
// cp.async.bulk.prefetch.L2 per lane step. It fills the DRAM-idle time of
// latency-bound phases and leaves their SMs nearly untouched.
__global__ void __launch_bounds__(64) l2_prefetch(const char* base, unsigned long long bytes) {
  constexpr unsigned long long chunk = 65536;
  for (unsigned long long offset =
           (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) * chunk;
       offset < bytes; offset += static_cast<unsigned long long>(gridDim.x) * blockDim.x * chunk) {
    const auto size = static_cast<unsigned>(bytes - offset < chunk ? bytes - offset : chunk);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(base + offset), "r"(size)
                 : "memory");
  }
}
}  // namespace

// Requires 16-byte aligned `base` and a byte count that is a multiple of 16.
extern "C" cudaError_t mirage_deepseek_v4_l2_prefetch(const void* base, unsigned long long bytes,
                                                      cudaStream_t stream) {
  if (!base || bytes == 0 || bytes % 16 || reinterpret_cast<std::uintptr_t>(base) % 16)
    return cudaErrorInvalidValue;
  l2_prefetch<<<4, 64, 0, stream>>>(static_cast<const char*>(base), bytes);
  return cudaGetLastError();
}

#include <atomic>

namespace {
std::atomic<int> variant_override{-1};
}  // namespace

// In-process A/B knob for bit-exact execution variants. -1 (default) keeps
// every Plugin's environment choice; otherwise the mask selects: bit 0 AOT
// act_quant cubins, bit 1 AOT fp8_gemm cubins, bit 2 shared FFN beside the
// routed Experts, bit 3 attention overlap off, bit 4 shared overlap off,
// bit 5 no programmatic dependent launch for WO-A/WO-B, bit 7 the M=1 fp8
// GEMM twin also for the K=1024 shapes, bit 8 cuBLAS LM head, bit 9 cuBLAS
// compressor GEMVs, bit 10 Indexer query after the compressor join, bit 11
// greatest-priority ratio4 compressor stream, bit 12 no TP split of the
// compressor rows, bit 13 the admitted local-head sparse Attention cubin
// instead of its twin, bits 14/15/16 L2 prefetch of WQ-A|WKV during HC(attn), of
// WO-A before sparse attention, of WO-B during WO-A, bit 17 the unfused HC
// coefficient chain, bit 18 the legacy p16/p256 Indexer/window lists
// (MIRAGE_V4_LEGACY_INDEX_LISTS) (the harness uses bit 6: no graph).
// Plugins read it when they launch, i.e. once per captured graph.
extern "C" void mirage_deepseek_v4_set_variant_override(int value) {
  variant_override.store(value, std::memory_order_relaxed);
}
extern "C" int mirage_deepseek_v4_variant_override() {
  return variant_override.load(std::memory_order_relaxed);
}
