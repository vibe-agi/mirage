#pragma once
#include "cold_tensor.cuh"

namespace mirage::k31 {
namespace {
#ifdef K31_TENSOR
constexpr int reuse = 16;
#else
constexpr int reuse = 8;
#endif
struct GroupIndex {
  int* ids;
  int* order;
  int* packed;
  int* total;
  int capacity;
  GroupIndex(Workspace& ar, int n, int owned = experts) : capacity((n * top + owned * (reuse - 1)) / reuse) {
    ids = ar.take<int>(capacity);
    order = ar.take<int>(capacity * reuse);
    packed = ar.take<int>(n * top);
    total = ar.take<int>(2);
  }
};

// Permutation only. Output slots keep the original top-k order. Padding
// never contributes to the sum or the recurrent state.
template <int Owned>
__global__ void cold_group_index(const Route* routes, int n, GroupIndex index, int first) {
  __shared__ int offsets[experts], count[experts], blocks, pairs;
  __shared__ int second[experts], limits[experts];
  int lane = threadIdx.x;
  for (int i = lane; i < Owned; i += blockDim.x)
    count[i] = 0;
  if (!lane)
    blocks = pairs = 0;
  __syncthreads();
  for (int i = lane; i < n * top; i += blockDim.x) {
    int id = routes[i].id - first;
    index.packed[i] = id >= 0 && id < Owned ? atomicAdd(count + id, 1) : -1;
  }
  __syncthreads();
  for (int e = lane; e < Owned; e += blockDim.x) {
    int groups = (count[e] + reuse - 1) / reuse;
    // Preserve the 16-row allocation and combine adjacent groups of
    // one expert. Grow singles from the front and pairs from the back.
#ifdef K31_TENSOR
    int paired = groups / 2;
#else
    int paired = 0;
#endif
    int singles = groups - 2 * paired;
    int front = atomicAdd(&blocks, singles);
    int back = index.capacity - 2 * (atomicAdd(&pairs, paired) + paired);
    offsets[e] = front;
    second[e] = back;
    limits[e] = singles * reuse;
    for (int i = 0; i < singles; i++)
      index.ids[front + i] = e;
    for (int i = 0; i < paired; i++)
      index.ids[back + 2 * i] = e;
    for (int i = count[e]; i < groups * reuse; i++) {
      int base = i < limits[e] ? front * reuse : back * reuse - limits[e];
      index.order[base + i] = -1;
    }
  }
  __syncthreads();
  if (!lane) {
    index.total[0] = blocks;
    index.total[1] = pairs;
  }
  for (int i = lane; i < n * top; i += blockDim.x) {
    int e = routes[i].id - first, ordinal = index.packed[i];
    if (ordinal < 0)
      continue;
    int j = ordinal + (ordinal < limits[e] ? offsets[e] * reuse : second[e] * reuse - limits[e]);
    index.packed[i] = j;
    index.order[j] = i;
  }
}

// Rotate first, then put each adjacent pair into the warp-contiguous
// tile shared by all output rows of that expert.
template <bool Down>
__global__ void rotate_group(const ResidentExpert* all, const Route* routes, GroupIndex index,
                             const float* src, float* out, int first) {
  constexpr int width = Down ? intermediate : latent;
  int slot = blockIdx.y, row = index.packed[slot];
  int lane = threadIdx.x, off = blockIdx.x * 128 + lane;
  if (row < 0)
    return;
  const auto& e = all[routes[slot].id - first];
  const auto& matrix = Down ? e.w2 : e.w1;
  const float* x = src + (Down ? slot : slot / top) * width;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int p = off + 32 * i;
    v[i] = x[p] * matrix.factor(p);
    for (int bit = 1; bit < 32; bit *= 2) {
      float other = __shfl_xor_sync(0xffffffffu, v[i], bit);
      v[i] = (lane & bit) ? other - v[i] : v[i] + other;
    }
  }
  float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  constexpr float s = .08838834764831845f;
#ifdef K31_TENSOR
  // One aligned load per MMA lane supplies both BF16 parts for
  // columns (2p, 2p+1, 2p+8, 2p+9) in one 16-column slice.
  auto* dst = reinterpret_cast<BF*>(out) + (row / reuse) * 2 * width * reuse;
  float vals[4] = {(a + c) * s, (b + d) * s, (a - c) * s, (b - d) * s};
  for (int j = 0; j < 4; j++) {
    int col = off + 32 * j;
    int i = ((col / 16) * reuse + row % reuse) * 32 + (col % 8 / 2) * 8 + (col % 16 / 8) * 2 + col % 2;
    BF hi = BF(vals[j]);
    dst[i] = hi;
    dst[i + 4] = BF(vals[j] - float(hi));
  }
#else
  auto* dst = out + (row / reuse) * reuse * width + blockIdx.x * 128 * reuse + (row % reuse) * 64 + lane;
  dst[0] = (a + c) * s;
  dst[32] = (b + d) * s;
  dst[64 * reuse] = (a - c) * s;
  dst[64 * reuse + 32] = (b - d) * s;
#endif
}
#include "tensor_expert.cuh"

template <bool Down>
__global__ void cold_expert(const ResidentExpert* tables, const Pair* book, GroupIndex groups,
                            const float2* data, float* out) {
  constexpr int R = Down ? 8 : 4;
  constexpr int k = Down ? intermediate : latent;
  constexpr int m = Down ? latent : intermediate;
  int g = blockIdx.y;
  if (g >= *groups.total)
    return;
  int lane = threadIdx.x % 32;
  int row = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
  const auto& e = tables[groups.ids[g]];
  const auto& first = Down ? e.w2 : e.w1;
  auto* x = data + size_t(g) * k * reuse / 2;
  unsigned start = first.rate.offset(lane), step = first.rate.q * 16;
  float acc[8][reuse] = {};
#pragma unroll 1
  for (int i = 0; i < k / 64; i++) {
    float2 v[reuse];
#pragma unroll
    for (int j = 0; j < reuse; j++)
      v[j] = x[(i * reuse + j) * 32 + lane];
    unsigned bit = start + i * step;
#pragma unroll
    for (int r = 0; r < 8; r++) {
      const auto* words = (r < R ? first.words : e.w3.words) + (row + r % R) * first.stride;
      unsigned ix = bit >> 5;
      unsigned a = words[ix], b = words[ix + 1];
      auto pair = book[__funnelshift_r(a, b, bit) & 4095u];
#pragma unroll
      for (int t = 0; t < reuse; t++) {
        acc[r][t] = fmaf(pair.lo, v[t].x, acc[r][t]);
        acc[r][t] = fmaf(pair.hi, v[t].y, acc[r][t]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
#pragma unroll
    for (int j = 0; j < reuse; j++) {
      float value = reduce(acc[r][j]) * float(first.scale[row + r]);
      if constexpr (!Down)
        value = activate(value, reduce(acc[r + R][j]) * float(e.w3.scale[row + r]));
      if (!lane) {
        int target = groups.order[g * reuse + j];
        if (target >= 0)
          out[target * m + row + r] = value;
      }
    }
  }
}

__global__ void cold_combine(const Route* routes, const float* values, const float* norm, float* out) {
  int b = blockIdx.x;
  auto* row = out + b * latent;
  float ss = 0;
  for (int i = threadIdx.x; i < latent; i += threads) {
    float v = 0;
    for (int j = 0; j < top; j++)
      v = fmaf(routes[b * top + j].weight, values[(b * top + j) * latent + i], v);
    row[i] = v;
    ss = fmaf(v, v, ss);
  }
  __shared__ float sums[warps], inv;
  ss = reduce(ss);
  if (threadIdx.x % 32 == 0)
    sums[threadIdx.x / 32] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0;
    for (float a : sums)
      sum += a;
    inv = rsqrtf(sum / latent + 1.e-5f);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < latent; i += threads)
    row[i] *= inv * norm[i];
}

struct ColdMoe {
  int n;
  Workspace scratch;
  template <int Owned>
  float* project_experts(Workspace ar, const Routed& moe, const Pair* book, const Route* routes,
                         const float* comp, int first) const {
    GroupIndex plan(ar, n, Owned);
    cold_group_index<Owned><<<1, 512>>>(routes, n, plan, first);
    float* rot = ar.take(size_t(plan.capacity) * reuse * latent);
    float* vals = ar.take(size_t(n) * top * latent);
    rotate_group<false><<<dim3(latent / 128, n * top), 32>>>(moe.tables, routes, plan, comp, rot, first);
#ifdef K31_TENSOR
    auto* lut = ar.take<uint2>(4096);
    make_tensor_book<<<4096 / threads, threads>>>(book, lut);
    tensor_expert<false, false><<<dim3(intermediate / 32, Owned), 64>>>(
        moe.tables, lut, plan, reinterpret_cast<const unsigned*>(rot), vals);
    tensor_expert<false, true><<<dim3(intermediate / 64, plan.capacity / 2), 128>>>(
        moe.tables, lut, plan, reinterpret_cast<const unsigned*>(rot), vals);
#else
    cold_expert<false><<<dim3(intermediate / 16, plan.capacity), 128>>>(moe.tables, book, plan,
                                                                        reinterpret_cast<float2*>(rot), vals);
#endif
    rotate_group<true><<<dim3(intermediate / 128, n * top), 32>>>(moe.tables, routes, plan, vals, rot, first);
#ifdef K31_TENSOR
    tensor_expert<true, false><<<dim3(latent / 256, Owned), 256>>>(
        moe.tables, lut, plan, reinterpret_cast<const unsigned*>(rot), vals);
    tensor_expert<true, true><<<dim3(latent / 128, plan.capacity / 2), 128>>>(
        moe.tables, lut, plan, reinterpret_cast<const unsigned*>(rot), vals);
#else
    cold_expert<true><<<dim3(latent / 32, plan.capacity), 128>>>(moe.tables, book, plan,
                                                                 reinterpret_cast<float2*>(rot), vals);
#endif
    return vals;
  }
  void run(const Routed& moe, const Pair* book, const float* input, float* output, int* invalid) {
    auto ar = scratch;
    float *logits = ar.take(n * experts), *comp = ar.take(n * latent);
    auto* routes = ar.take<Route>(n * top);
    ColdProjection proj{n, ar};
    proj(moe.router, input, logits);
    proj(moe.compress, input, comp);
    select_top<<<n, threads>>>(logits, moe.bias, routes, invalid);
    auto* vals = project_experts<experts>(ar, moe, book, routes, comp, 0);
    cold_combine<<<n, threads>>>(routes, vals, moe.norm, comp);
    proj(moe.expand, comp, output);
    ar = scratch;
    float *gate = ar.take(n * shared), *up = ar.take(n * shared);
    ColdProjection sh{n, ar};
    sh(moe.gate, input, gate);
    sh(moe.up, input, up);
    shared_activation<<<n * shared / threads, threads>>>(gate, up);
    if (moe.down)
      sh(*moe.down, gate, output, true);
    else {
      float* temp = ar.take(n * hidden);
      ColdProjection{n, ar}(moe.down_full, gate, temp);
      residual_add<<<n * hidden / threads, threads>>>(output, temp, false);
    }
  }
};
} // namespace
} // namespace mirage::k31
