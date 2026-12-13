#pragma once
#include "moe.hpp"
#include <cuda_runtime.h>
#include <cfloat>
namespace mirage::k31 {
namespace {
void checked(cudaError_t err) {
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));
}

struct Arena {
  std::vector<void*> blocks;
  Arena() = default;
  Arena(const Arena&) = delete;
  ~Arena() {
    for (void* p : blocks)
      cudaFree(p);
  }

  template <class T = float> T* alloc(size_t n) {
    blocks.push_back(nullptr);
    checked(cudaMalloc(&blocks.back(), n * sizeof(T)));
    return static_cast<T*>(blocks.back());
  }

  template <class Container> auto upload(const Container& host) {
    using T = typename Container::value_type;
    T* dst = alloc<T>(host.size());
    checked(cudaMemcpy(dst, host.data(), sizeof(T) * host.size(), cudaMemcpyHostToDevice));
    return dst;
  }
};

struct Packed {
  Rate rate;
  int stride;
  const uint32_t* words;
  const float* scale;
  const float* pre;
  __device__ float factor(int p) const { return pre[p]; }
};
struct Triplet {
  Packed w1, w2, w3;
};

inline Packed upload(Arena& arena, const Matrix& m, const float* pre = nullptr) {
  return {m.rate, m.words, arena.upload(m.packed), arena.upload(m.scale), pre ? pre : arena.upload(m.pre)};
}

__device__ float reduce(float x) {
  for (int delta = 16; delta; delta /= 2)
    x += __shfl_down_sync(0xffffffffu, x, delta);
  return x;
}

__device__ float activate(float g, float u) {
  return 4.f * tanhf(g * .25f) / (1.f + expf(-g)) * (25.f * tanhf(u / 25.f));
}

constexpr int warps = 8;
constexpr int threads = 32 * warps;

template <class T>
__global__ void linear(const T* weights, const float* scale, const float* x, float* y, int cols) {
  const int row = blockIdx.x * warps + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  float sum = 0;
  for (int j = lane; j < cols; j += 32)
    sum = fmaf(float(weights[row * cols + j]), x[j], sum);
  sum = reduce(sum);
  if (lane == 0)
    y[row] = scale ? sum * scale[row] : sum;
}

// Each lane keeps a short list. Repeated warp maxima select the same
// 16 IDs as a stable descending sort. Bias only affects rank.
__global__ void select_top(const float* logits, const float* bias, Route* out, int* invalid = nullptr) {
  logits += blockIdx.x * experts;
  out += blockIdx.x * top;
  static_assert(experts >= threads);
  __shared__ float keys[experts], probs[experts], winners[warps];
  __shared__ int ids[warps];
  int t = threadIdx.x, lane = t % 32;
  for (int e = t; e < experts; e += threads) {
    float p = 1.f / (1.f + expf(-logits[e]));
    if (!isfinite(logits[e]) || !isfinite(bias[e]) || !isfinite(p + bias[e])) {
      if (invalid)
        atomicExch(invalid, 1);
      p = 0;
      keys[e] = -FLT_MAX;
    } else
      keys[e] = p + bias[e];
    probs[e] = p;
  }
  __syncthreads();
  for (int j = 0; j < top; j++) {
    int id = t;
    float high = keys[t];
    for (int e = t + threads; e < experts; e += threads) {
      float v = keys[e];
      if (v > high) {
        high = v;
        id = e;
      }
    }
    for (int level = 0; level < 2; level++) {
      for (int d = 16; d; d /= 2) {
        float v = __shfl_down_sync(0xffffffffu, high, d);
        int e = __shfl_down_sync(0xffffffffu, id, d);
        if (v > high || (v == high && e < id)) {
          high = v;
          id = e;
        }
      }
      if (!level) {
        if (!lane) {
          winners[t / 32] = high;
          ids[t / 32] = id;
        }
        __syncthreads();
        high = lane < warps ? winners[lane] : -INFINITY;
        id = lane < warps ? ids[lane] : experts;
      }
    }
    if (!t) {
      out[j] = {id, probs[id]};
      keys[id] = -INFINITY;
    }
    __syncthreads();
  }
  if (!t) {
    float total = 0;
    for (int j = 0; j < top; j++)
      total += out[j].weight;
    if (!(total > 0.f) || !isfinite(total)) {
      if (invalid)
        atomicExch(invalid, 1);
      for (int j = 0; j < top; j++)
        out[j].weight = 0;
    } else {
      for (int j = 0; j < top; j++)
        out[j].weight /= total;
    }
  }
}

// One warp owns a complete H128 block. Each lane handles indices
// lane + 32*k. Five butterfly stages cross lanes and two are local.
template <bool Down, bool Partitioned = false, typename Table>
__global__ void rotate_rows(const Table* tables, const float* in, float* out) {
  constexpr int width = Down ? intermediate : latent;
  const int e = blockIdx.y;
  const int lane = threadIdx.x;
  const int offset = blockIdx.x * 128 + lane;
  const auto& matrix = Down ? tables[e].w2 : tables[e].w1;
  if constexpr (Partitioned)
    if (!matrix.words)
      return;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int p = offset + 32 * i;
    v[i] = in[(Down ? e * width : 0) + p] * matrix.factor(p);
    for (int bit = 1; bit < 32; bit *= 2) {
      float other = __shfl_xor_sync(0xffffffffu, v[i], bit);
      v[i] = (lane & bit) ? other - v[i] : v[i] + other;
    }
  }
  float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  out += e * width + offset;
  constexpr float s = 0.08838834764831845f;
  out[0] = (a + c) * s;
  out[32] = (b + d) * s;
  out[64] = (a - c) * s;
  out[96] = (b - d) * s;
}

// A warp produces one row. The W1 and W3 streams use the same bit
// offsets, preconditioner and input. All rates can share the same grid.
template <bool Down, bool Partitioned = false, typename Table>
__global__ void expert_rows(const Table* tables, const Pair* book, const float* rot, float* out) {
  constexpr int cols = Down ? intermediate : latent;
  constexpr int rows = Down ? latent : intermediate;
  const int e = blockIdx.y;
  const int row = blockIdx.x * warps + threadIdx.x / 32, lane = threadIdx.x & 31;
  const auto& first = Down ? tables[e].w2 : tables[e].w1;
  if constexpr (Partitioned)
    if (!first.words)
      return;
  const auto& second = tables[e].w3;
  const auto* packed = first.words + row * first.stride;
  const auto* x = rot + e * cols;
  float a = 0, b = 0;
  // The four states at t, t+32, ... have a fixed bit increment
  // even for quarter-bit rates. Pair loads are naturally 64-bit aligned.
  unsigned start = first.rate.offset(lane), stride = first.rate.q * 16;
#pragma unroll 4
  for (int t = lane; t < cols / 2; t += 32, start += stride) {
    auto pair = [&](const uint32_t* ptr) {
      unsigned j = start >> 5;
      return book[__funnelshift_r(ptr[j], ptr[j + 1], start) & 4095u];
    };
    auto v = reinterpret_cast<const float2*>(x)[t];
    const Pair p = pair(packed);
    a = fmaf(p.lo, v.x, a);
    a = fmaf(p.hi, v.y, a);
    if constexpr (!Down) {
      const Pair q = pair(second.words + row * first.stride);
      b = fmaf(q.lo, v.x, b);
      b = fmaf(q.hi, v.y, b);
    }
  }
  a = reduce(a);
  if constexpr (!Down)
    b = reduce(b);
  if (lane == 0) {
    float result = a * float(first.scale[row]);
    if constexpr (!Down)
      result = activate(result, b * float(second.scale[row]));
    out[e * rows + row] = result;
  }
}

__global__ void weighted_sum(const Route* routes, const float* values, int rank, float* out) {
  for (int i = threadIdx.x; i < latent; i += threads) {
    float y = 0;
    int local = 0;
    for (int j = 0; j < top; ++j) {
      if (rank >= 0 && routes[j].id / (experts / 4) != rank)
        continue;
      y = fmaf(routes[j].weight, values[local++ * latent + i], y);
    }
    out[i] = y;
  }
}

__global__ void normalize(const float* norm, float* out) {
  __shared__ float sums[warps];
  __shared__ float inv;
  float total = 0.f;
  for (int i = threadIdx.x; i < latent; i += threads)
    total = fmaf(out[i], out[i], total);
  total = reduce(total);
  if (threadIdx.x % 32 == 0)
    sums[threadIdx.x / 32] = total;
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0;
    for (float v : sums)
      sum += v;
    inv = rsqrtf(sum / latent + 1.e-5f);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < latent; i += threads)
    out[i] *= inv * norm[i];
}

template <class Coef>
__global__ void q6_rows(const uint8_t* bytes, const Coef* scale, const Coef* bias, const float* x, int cols,
                        float* out, bool add) {
  const int row = blockIdx.x * warps + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  float sum = 0;
  for (int j = lane * 4; j < cols; j += 128) {
    const int group = (row * cols + j) / 64;
    const auto* data = bytes + (row * cols + j) / 4 * 3;
    unsigned word = data[0] | (data[1] << 8) | (data[2] << 16);
#pragma unroll
    for (int i = 0; i < 4; ++i, word >>= 6)
      sum = fmaf(fmaf(float(word & 63), float(scale[group]), float(bias[group])), x[j + i], sum);
  }
  sum = reduce(sum);
  if (lane == 0)
    out[row] = add ? out[row] + sum : sum;
}

__global__ void shared_activation(float* gate, const float* up) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  gate[i] = activate(gate[i], up[i]);
}

} // namespace
} // namespace mirage::k31
