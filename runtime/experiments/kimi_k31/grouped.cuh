#pragma once
#include "block.cuh"

namespace mirage::k31 {
namespace {
// Group at most four uses of one routed expert. Every result lands at its
// original (token, top-k rank), so the final weighted reduction is unchanged.
struct ExpertGroup {
  int count;
  int slot[4];
};

template <int Rows> __global__ void plan_groups(const Route* routes, ExpertGroup* groups) {
  constexpr int slots = Rows * top;
  static_assert(slots <= 1024);
  __shared__ int names[slots];
  int t = threadIdx.x;
  int id = names[t] = routes[t].id;
  __syncthreads();
  int prior = 0;
  for (int i = 0; i < t; i++)
    prior += names[i] == id;
  int n = 0;
  if ((prior % 4) == 0) {
    for (int i = t; i < slots && n < 4; i++)
      if (names[i] == id)
        groups[t].slot[n++] = i;
  }
  groups[t].count = n;
}

template <bool Down, int N>
__device__ __forceinline__ void group_dot(const ResidentExpert& matrix, const Pair* book,
                                          const ExpertGroup& group, const Scratch* rows) {
  constexpr int cols = Down ? intermediate : latent;
  constexpr int height = Down ? latent : intermediate;
  int row = blockIdx.x * warps + threadIdx.x / 32, lane = threadIdx.x % 32;
  const auto& first = Down ? matrix.w2 : matrix.w1;
  const auto& second = matrix.w3;
  const uint32_t* packed = first.words + row * first.stride;
  const float2* x[N];
#pragma unroll
  for (int i = 0; i < N; i++) {
    int t = group.slot[i];
    x[i] = reinterpret_cast<const float2*>(rows[t / top].b + (t % top) * cols);
  }
  float gate[N] = {}, up[N] = {};
  // Four consecutive warp iterations occupy at most 17 packed words.
  // Cooperatively read them once and exchange overlapping 12-bit states.
  unsigned start = first.rate.offset(lane), step = first.rate.q * 16;
  constexpr int unroll = 4;
  static_assert(cols % (64 * unroll) == 0);
  for (int base = 0; base < cols / 64; base += unroll) {
    int idx = base * step / 32 + lane;
    uint32_t w0 = idx < first.stride ? packed[idx] : 0;
    uint32_t w1 = 0;
    if constexpr (!Down)
      w1 = idx < second.stride ? second.words[row * second.stride + idx] : 0;
#pragma unroll
    for (int t = 0; t < unroll; t++) {
      int j = (base + t) * 32 + lane;
      unsigned bit = start + t * step;
      auto lookup = [&](uint32_t word) {
        unsigned index = bit >> 5;
        unsigned lo = __shfl_sync(0xffffffff, word, index);
        unsigned hi = __shfl_sync(0xffffffff, word, index + 1);
        return book[__funnelshift_r(lo, hi, bit) & 4095u];
      };
      auto a = lookup(w0);
      Pair b{};
      if constexpr (!Down)
        b = lookup(w1);
#pragma unroll
      for (int i = 0; i < N; i++) {
        float2 v = x[i][j];
        gate[i] = fmaf(a.lo, v.x, gate[i]);
        gate[i] = fmaf(a.hi, v.y, gate[i]);
        if constexpr (!Down) {
          up[i] = fmaf(b.lo, v.x, up[i]);
          up[i] = fmaf(b.hi, v.y, up[i]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < N; i++) {
    float a = reduce(gate[i]);
    float b = 0;
    if constexpr (!Down)
      b = reduce(up[i]);
    if (!lane && i < group.count) {
      float value = a * float(first.scale[row]);
      if constexpr (!Down)
        value = activate(value, b * float(second.scale[row]));
      int t = group.slot[i];
      const auto& s = rows[t / top];
      (Down ? s.d : s.c)[(t % top) * height + row] = value;
    }
  }
}

template <bool Down, bool Partitioned = false>
__global__ void grouped_experts(const ResidentExpert* live, const Pair* book, const ExpertGroup* groups,
                                const Scratch* rows) {
  const auto& g = groups[blockIdx.y];
  const auto& m = live[blockIdx.y];
  if constexpr (Partitioned)
    if (!m.w1.words)
      return;
  switch (g.count) {
  case 1:
    group_dot<Down, 1>(m, book, g, rows);
    break;
  case 2:
    group_dot<Down, 2>(m, book, g, rows);
    break;
  case 3:
    group_dot<Down, 3>(m, book, g, rows);
    break;
  case 4:
    group_dot<Down, 4>(m, book, g, rows);
    break;
  }
}

template <int Rows> struct Grouped {
  Route* routes;
  ResidentExpert* live;
  ExpertGroup* groups;
  Scratch* device;
  explicit Grouped(Arena& ar)
      : routes(ar.alloc<Route>(Rows * top)), live(ar.alloc<ResidentExpert>(Rows * top)),
        groups(ar.alloc<ExpertGroup>(Rows * top)), device(ar.alloc<Scratch>(Rows)) {}
  void run(const Routed& moe, Work& work, Scratch* w) const {
    for (int i = 0; i < Rows; i++) {
      select_top<<<1, threads>>>(w[i].b, moe.bias, routes + i * top, work.invalid);
      choose_experts<<<1, top>>>(moe.tables, routes + i * top, live + i * top);
      rotate_rows<false><<<dim3(latent / 128, top), 32>>>(live + i * top, w[i].a, w[i].b);
    }
    plan_groups<Rows><<<1, Rows * top>>>(routes, groups);
    grouped_experts<false>
        <<<dim3(intermediate / warps, Rows * top), threads>>>(live, work.book, groups, device);
    for (int i = 0; i < Rows; i++)
      rotate_rows<true><<<dim3(intermediate / 128, top), 32>>>(live + i * top, w[i].c, w[i].b);
    grouped_experts<true><<<dim3(latent / warps, Rows * top), threads>>>(live, work.book, groups, device);
    for (int i = 0; i < Rows; i++) {
      weighted_sum<<<1, threads>>>(routes + i * top, w[i].d, -1, w[i].a);
      normalize<<<1, threads>>>(moe.norm, w[i].a);
    }
  }
};
} // namespace
} // namespace mirage::k31
