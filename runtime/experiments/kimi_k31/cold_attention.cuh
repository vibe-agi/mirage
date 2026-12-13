#pragma once
#include "cold_tensor.cuh"
#include <cub/device/device_segmented_radix_sort.cuh>

namespace mirage::k31 {
namespace {
template <int HeadCount>
__global__ void cold_conv(const BF* raw, const BF* state, const BF* q, const BF* k, const BF* v, BF* y) {
  int c = blockIdx.x * threads + threadIdx.x, t = blockIdx.y;
  const BF* weight = c < (HeadCount * dim) ? q : (c < 2 * (HeadCount * dim) ? k : v);
  float dot = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int index = t + j - 3;
    BF b = index < 0 ? state[c * 4 + 4 + index] : raw[index * 3 * (HeadCount * dim) + c];
    dot = fmaf(float(weight[(c % (HeadCount * dim)) * 4 + j]), float(b), dot);
  }
  float z = float(BF(dot));
  y[t * 3 * (HeadCount * dim) + c] = BF(z * (1.f / (1.f + expf(-z))));
}
template <int HeadCount> __global__ void cold_history(const BF* raw, BF* state) {
  int c = blockIdx.x * threads + threadIdx.x;
#pragma unroll
  for (int i = 0; i < 4; i++)
    state[c * 4 + i] = raw[i * (3 * (HeadCount * dim)) + c];
}

__global__ void cold_norm(float* data, const BF* gain, int cols, int ld) {
  auto* p = data + blockIdx.x * ld;
  float ss = 0;
  for (int i = threadIdx.x; i < cols; i += threads)
    ss = fmaf(p[i], p[i], ss);
  float inv = rsqrtf(block_sum(ss) / cols + epsilon);
  for (int i = threadIdx.x; i < cols; i += threads)
    p[i] = p[i] * inv * float(gain[i]);
}
__global__ void cold_index_norm(const float* x, const BF* gain, const BF* bias, BF* out) {
  int b = blockIdx.x * index_dim, i = threadIdx.x;
  float v = i < index_dim ? x[b + i] : 0.f;
  float m = block_sum(v) / index_dim;
  v = i < index_dim ? v - m : 0.f;
  float inv = rsqrtf(block_sum(v * v) / index_dim + epsilon);
  if (i < index_dim)
    out[b + i] = BF(fmaf(v * inv, float(gain[i]), float(bias[i])));
}
template <int HeadCount>
__global__ void cold_absorb(const float* q, const int8_t* kvb, const __half* sc, float* dest) {
  int h = blockIdx.y, c = blockIdx.x * threads + threadIdx.x;
  int b = blockIdx.z * 4;
  float vals[4] = {};
#pragma unroll 4
  for (int k = 0; k < dim; k++) {
    int r = h * 2 * dim + k;
    float w = float(kvb[r * cdim + c]), scale = float(sc[r]);
#pragma unroll
    for (int i = 0; i < 4; i++)
      vals[i] = fmaf(q[((b + i) * HeadCount + h) * (dim + rope) + k] * scale, w, vals[i]);
  }
  for (int i = 0; i < 4; i++)
    dest[((b + i) * HeadCount + h) * cdim + c] = vals[i];
}
constexpr int slice = 16;
// Use per-query segments so ties retain ascending sequence position.
__global__ void index_batch(const float* query, const BF* keys, const float* weight, int pos, int stride,
                            float* scores, int* ids, int* offsets) {
  // Four 8-lane groups score different keys. Each lane owns four of the
  // original 32 partial sums and folds offsets 16 and 8 locally before
  // the final three shuffles. Keep key order and FP32 reductions unchanged.
  constexpr int G = 8, J = 4, T = 2, W = 4, D = 32 / G;
  int base = (blockIdx.x * W + threadIdx.x / 32) * J * D;
  int lane = threadIdx.x % G, k = base + threadIdx.x % 32 / G, t = blockIdx.y * T;
  if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x <= slice)
    offsets[threadIdx.x] = threadIdx.x * stride;
  if (base >= stride)
    return;
  float key[J][4][D];
#pragma unroll
  for (int j = 0; j < J; j++)
    for (int f = 0; f < 4; f++)
      for (int d = 0; d < D; d++)
        key[j][f][d] = float(keys[min(k + j * D, stride - 1) * index_dim + lane + d * G + f * 32]);
  float sum[T][J] = {};
#pragma unroll 1
  for (int h = 0; h < index_heads; h++) {
#pragma unroll
    for (int b = 0; b < T; b++) {
      const float* q = query + ((t + b) * index_heads + h) * index_dim + lane;
      float dot[J][D] = {};
#pragma unroll
      for (int f = 0; f < 4; f++)
        for (int d = 0; d < D; d++) {
          float a = q[d * G + f * 32];
#pragma unroll
          for (int j = 0; j < J; j++)
            dot[j][d] = fmaf(a, key[j][f][d], dot[j][d]);
        }
#pragma unroll
      for (int j = 0; j < J; j++) {
#pragma unroll
        for (int gap = D / 2; gap; gap /= 2)
#pragma unroll
          for (int z = 0; z < gap; z++)
            dot[j][z] += dot[j][z + gap];
        float x = dot[j][0];
#pragma unroll
        for (int gap = G / 2; gap; gap /= 2)
          x += __shfl_down_sync(0xffffffffu, x, gap, G);
        if (!lane)
          sum[b][j] = fmaf(fmaxf(x, 0.f), weight[(t + b) * index_heads + h], sum[b][j]);
      }
    }
  }
  if (!lane)
    for (int b = 0; b < T; b++)
      for (int j = 0; j < J; j++) {
        int r = k + j * D;
        if (r >= stride)
          continue;
        int i = (t + b) * stride + r;
        scores[i] = r <= pos + t + b ? sum[b][j] : -INFINITY;
        ids[i] = r;
      }
}
struct ColdIndex {
  float *raw, *sorted;
  int *ids, *picked, *offsets;
  uint8_t* scratch;
  size_t size = 0;
  ColdIndex(Workspace ar, int maxlen) {
    size_t n = size_t(slice) * maxlen;
    raw = ar.take(n);
    sorted = ar.take(n);
    ids = ar.take<int>(n);
    picked = ar.take<int>(n);
    offsets = ar.take<int>(slice + 1);
    checked(cub::DeviceSegmentedRadixSort::SortPairsDescending(nullptr, size, raw, sorted, ids, picked,
                                                               int(n), slice, offsets, offsets + 1));
    scratch = ar.take<uint8_t>(size);
  }
  void select(const float* q, const BF* keys, const float* w, int pos, int* order) {
    int width = pos + slice;
    index_batch<<<dim3((width + 63) / 64, slice / 2), 128>>>(q, keys, w, pos, width, raw, ids, offsets);
    size_t bytes = size;
    checked(cub::DeviceSegmentedRadixSort::SortPairsDescending(scratch, bytes, raw, sorted, ids, picked,
                                                               width * slice, slice, offsets, offsets + 1));
    checked(cudaMemcpy2DAsync(order, window * sizeof(int), picked, width * sizeof(int), window * sizeof(int),
                              slice, cudaMemcpyDeviceToDevice));
  }
};
template <int HeadCount>
__global__ void cold_attention(const float* q, const float* aq, const BF* kv, const int* order, int pos,
                               float* out) {
  constexpr int H = 8, K = 8;
  int row = blockIdx.z, j = (blockIdx.x * 4 + threadIdx.x / 32) * K, h = blockIdx.y * H,
      lane = threadIdx.x % 32;
  int len = min(pos + row + 1, window);
  if (j >= len)
    return;
  int off[K];
#pragma unroll
  for (int b = 0; b < K; b++) {
    int ix = min(j + b, len - 1);
    off[b] = (pos + row >= window ? order[row * window + ix] : ix) * kv_width;
  }
  float acc[H][K] = {};
#pragma unroll 3
  for (int k = lane; k < cdim + rope; k += 32) {
    float v[H];
#pragma unroll
    for (int a = 0; a < H; a++) {
      int r = row * HeadCount + h + a;
      v[a] = k < cdim ? aq[r * cdim + k] : q[r * (dim + rope) + dim + k - cdim];
    }
#pragma unroll
    for (int b = 0; b < K; b++) {
      float key = float(kv[off[b] + k]);
#pragma unroll
      for (int a = 0; a < H; a++)
        acc[a][b] = fmaf(key, v[a], acc[a][b]);
    }
  }
#pragma unroll
  for (int a = 0; a < H; a++) {
    for (int b = 0; b < K; b++) {
      float dot = reduce(acc[a][b]);
      if (lane == 0 && j + b < len)
        out[(row * HeadCount + h + a) * window + j + b] = dot * rsqrtf(float(dim + rope));
    }
  }
}
template <int HeadCount>
__global__ void cold_accum(const float* prob, const BF* kv, const int* order, int pos, float* vals) {
  constexpr int H = 8, C = 4;
  int row = blockIdx.z, c = (blockIdx.x * blockDim.x + threadIdx.x) * C, h = blockIdx.y * H;
  int len = min(pos + row + 1, window);
  float acc[H][C] = {};
#pragma unroll 8
  for (int j = 0; j < len; ++j) {
    int k = pos + row >= window ? order[row * window + j] : j;
    const BF* p = kv + size_t(k) * kv_width + c;
    auto raw = *reinterpret_cast<const uint2*>(p);
    const auto* v = reinterpret_cast<const BF*>(&raw);
#pragma unroll
    for (int a = 0; a < H; a++) {
      float weight = prob[((row * HeadCount + h + a) * window) + j];
#pragma unroll
      for (int b = 0; b < C; b++)
        acc[a][b] = fmaf(weight, float(v[b]), acc[a][b]);
    }
  }
  for (int a = 0; a < H; a++)
    for (int b = 0; b < C; b++)
      vals[(row * HeadCount + h + a) * cdim + c + b] = acc[a][b];
}
template <int HeadCount>
__global__ void cold_expand(const float* vals, const int8_t* w, const __half* scale, const float* g,
                            float* y) {
  int i = blockIdx.x * warps + threadIdx.x / 32, h = i / dim, lane = threadIdx.x % 32;
  int r = h * 2 * dim + dim + i % dim;
  float acc[4] = {};
#pragma unroll 4
  for (int k = lane; k < cdim; k += 32) {
    float a = float(w[r * cdim + k]);
    for (int t = 0; t < 4; t++)
      acc[t] = fmaf(a, vals[((blockIdx.y * 4 + t) * HeadCount + h) * cdim + k], acc[t]);
  }
  for (int t = 0; t < 4; t++) {
    float dot = reduce(acc[t]);
    int j = (blockIdx.y * 4 + t) * (HeadCount * dim) + i;
    if (lane == 0)
      y[j] = dot * float(scale[r]) / (1.f + expf(-g[j]));
  }
}
struct LocalContext {
  const float* operator()(const float* input) const { return input; }
};
struct ColdAttention {
  int n;
  Workspace ar;
  template <int HeadCount = heads, class Join = LocalContext>
  void recurrent(const Kda& a, const float* input, float* output, int valid, Join join = {}) {
    constexpr int channels = HeadCount * dim;
    BF* raw = ar.take<BF>(n * 3 * channels);
    BF* conv = ar.take<BF>(n * 3 * channels);
    BF* f = ar.take<BF>(n * channels);
    BF* beta = ar.take<BF>(n * HeadCount);
    BF* gate = ar.take<BF>(n * channels);
    BF* att = ar.take<BF>(n * channels);
    float* tmp = ar.take(n * channels);
    ColdProjection mm{n, ar};
    mm(a.q, input, raw, 3 * channels);
    mm(a.k, input, raw + channels, 3 * channels);
    mm(a.v, input, raw + 2 * channels, 3 * channels);
    cold_conv<HeadCount>
        <<<dim3(3 * channels / threads, n), threads>>>(raw, a.history, a.cq, a.ck, a.cv, conv);
    cold_history<HeadCount><<<3 * channels / threads, threads>>>(raw + (valid - 4) * 3 * channels, a.history);
    mm(a.b, input, beta);
    mm(a.fa, input, tmp);
    mm(a.fb, tmp, f);
    mm(a.g, input, gate);
    // Only the real prefix advances the recurrence and convolution history.
    // Zero the remaining outputs so the padded FFN never sees stale data.
    if (valid < n)
      checked(cudaMemsetAsync(att + valid * channels, 0, (n - valid) * channels * sizeof(BF)));
    for (int t = 0; t < valid; t += 16)
      checked(mirage_glm53_kda_recurrent_span(
          conv + t * 3 * channels, 3 * channels, HeadCount, nullptr, f + t * channels, channels, nullptr,
          beta + t * HeadCount, HeadCount, a.dt, a.alog, -5.f, a.state, att + t * channels, channels, nullptr,
          std::min(valid - t, 16), 1, nullptr, nullptr));
    kda_gate<<<n * HeadCount / warps, threads>>>(att, gate, a.norm, tmp);
#ifdef K31_TENSOR
    // kda_gate already rounds every activation to BF16. The correction
    // product would accumulate an entirely zero operand.
    mm(a.o, join(tmp), output, 0, true);
#else
    mm(a.o, join(tmp), output);
#endif
  }

  template <int HeadCount = heads, class Join = LocalContext>
  void sparse(const Dsa& a, SparseScratch&, const float* input, float* output, int pos, Join join = {}) {
    constexpr int channels = HeadCount * dim;
    if (pos + n > a.capacity)
      throw std::out_of_range("DSA context exhausted");
    auto* qa = ar.take(n * qrank);
    auto* qb = ar.take(n * (HeadCount * (dim + rope)));
    auto* kva = ar.take(n * kv_width);
    auto* key = ar.take(n * index_dim);
    auto* iq = ar.take(n * index_heads * index_dim);
    auto* iw = ar.take(n * index_heads);
    auto* gate = ar.take(n * channels);
    auto* context = ar.take(n * channels);
    ColdProjection mm{n, ar};
    mm(a.qa, input, qa);
    cold_norm<<<n, threads>>>(qa, a.qn, qrank, qrank);
    mm(a.qb, qa, qb);
    mm(a.kva, input, kva);
    cold_norm<<<n, threads>>>(kva, a.kvn, cdim, kv_width);
    cast(kva, a.kv + size_t(pos) * kv_width, n * kv_width);
    mm(a.ik, input, key);
    cold_index_norm<<<n, threads>>>(key, a.ikn, a.ikb, a.index + size_t(pos) * index_dim);
    if (pos + n > window) {
      mm(a.iq, qa, iq);
      mm(a.iw, input, iw);
    }
    mm(a.g, input, gate);
    auto* order = ar.take<int>(slice * window);
    auto* latent_q = ar.take(slice * HeadCount * cdim);
    auto* prob = ar.take(slice * HeadCount * window);
    ColdIndex idx(ar, pos + n);
    for (int t = 0; t < n; t += slice) {
      if (pos + t + slice > window)
        idx.select(iq + t * index_dim * index_heads, a.index, iw + t * index_heads, pos + t, order);
      auto* q = qb + t * (HeadCount * (dim + rope));
      cold_absorb<HeadCount>
          <<<dim3(cdim / threads, HeadCount, slice / 4), threads>>>(q, a.kvb.w, a.kvb.sc, latent_q);
      int hi = std::min(pos + t + slice, window);
      cold_attention<HeadCount>
          <<<dim3((hi + 31) / 32, HeadCount / 8, slice), 128>>>(q, latent_q, a.kv, order, pos + t, prob);
      softmax_heads<HeadCount><<<HeadCount * slice, threads>>>(prob, hi, pos + t);
      cold_accum<HeadCount><<<dim3(1, HeadCount / 8, slice), 128>>>(prob, a.kv, order, pos + t, latent_q);
      cold_expand<HeadCount><<<dim3(channels / warps, slice / 4), threads>>>(
          latent_q, a.kvb.w, a.kvb.sc, gate + t * channels, context + t * channels);
    }
    mm(a.o, join(context), output);
  }
};
} // namespace
} // namespace mirage::k31
