// Single-token GB10 path. All projections operate on the checkpoint's
// original packed words. No expanded routed-expert matrices are allocated.
#include "moe.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <utility>
#ifdef K31_RING
#include "rdma_gather.hpp"
#endif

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
};
struct Triplet {
  Packed w1, w2, w3;
};

Packed upload(Arena& arena, const Matrix& m, const float* pre = nullptr) {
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

// A single short sorted list is sufficient for one token. Keep the bias
// out of the weights and break ties in ascending expert order.
__global__ void select_top(const float* logits, const float* bias, Route* out) {
  float ranked[top];
  for (int e = 0; e < experts; ++e) {
    float p = 1.f / (1.f + expf(-logits[e]));
    float key = p + bias[e];
    int j = e < top ? e : top;
    while (j > 0 && key > ranked[j - 1]) {
      if (j < top) {
        ranked[j] = ranked[j - 1];
        out[j] = out[j - 1];
      }
      --j;
    }
    if (j < top) {
      ranked[j] = key;
      out[j] = {e, p};
    }
  }
  float total = 0;
  for (int j = 0; j < top; ++j)
    total += out[j].weight;
  for (int j = 0; j < top; ++j)
    out[j].weight /= total;
}

// One warp owns a complete H128 block. Each lane handles indices
// lane + 32*k. Five butterfly stages cross lanes and two are local.
template <bool Down> __global__ void rotate_rows(const Triplet* tables, const float* in, float* out) {
  constexpr int width = Down ? intermediate : latent;
  const int e = blockIdx.y;
  const int lane = threadIdx.x;
  const int offset = blockIdx.x * 128 + lane;
  const auto* factor = Down ? tables[e].w2.pre : tables[e].w1.pre;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int p = offset + 32 * i;
    v[i] = in[(Down ? e * width : 0) + p] * factor[p];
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
template <bool Down>
__global__ void expert_rows(const Triplet* tables, const Pair* book, const float* rot, float* out) {
  constexpr int cols = Down ? intermediate : latent;
  constexpr int rows = Down ? latent : intermediate;
  const int e = blockIdx.y;
  const int row = blockIdx.x * warps + threadIdx.x / 32, lane = threadIdx.x & 31;
  const auto& first = Down ? tables[e].w2 : tables[e].w1;
  const auto& second = tables[e].w3;
  const auto* packed = first.words + row * first.stride;
  const auto* x = rot + e * cols;
  float a = 0, b = 0;
  for (int t = lane; t < cols / 2; t += 32) {
    const Pair p = book[first.rate.state(packed, t)];
    a = fmaf(p.lo, x[2 * t], a);
    a = fmaf(p.hi, x[2 * t + 1], a);
    if constexpr (!Down) {
      const Pair q = book[first.rate.state(second.words + row * first.stride, t)];
      b = fmaf(q.lo, x[2 * t], b);
      b = fmaf(q.hi, x[2 * t + 1], b);
    }
  }
  a = reduce(a);
  if constexpr (!Down)
    b = reduce(b);
  if (lane == 0) {
    float result = a * first.scale[row];
    if constexpr (!Down)
      result = activate(result, b * second.scale[row]);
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

__global__ void q6_rows(const uint8_t* bytes, const float* scale, const float* bias, const float* x, int cols,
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
      sum = fmaf(fmaf(float(word & 63), scale[group], bias[group]), x[j + i], sum);
  }
  sum = reduce(sum);
  if (lane == 0)
    out[row] = add ? out[row] + sum : sum;
}

__global__ void shared_activation(float* gate, const float* up) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  gate[i] = activate(gate[i], up[i]);
}

double relative(const Vec& ref, const float* data) {
  double sum = 0, delta = 0;
  for (size_t j = 0; j < ref.size(); ++j) {
    double diff = double(data[j]) - ref[j];
    sum += double(ref[j]) * ref[j];
    delta += diff * diff;
  }
  double err = std::sqrt(delta / std::max(sum, 1.e-24));
  if (!std::isfinite(err) || err > 2.e-5)
    throw std::runtime_error("GPU relative L2 error " + std::to_string(err));
  return err;
}

#ifdef K31_RING
// Only bootstrap metadata and barriers travel on the launcher's SSH pipes.
// The actual FP32 latent rows never leave the Mirage RDMA data path.
using Blob = std::vector<std::byte>;
std::vector<Blob> exchange(const Blob& local) {
  std::printf("@exchange %zu\n", local.size());
  if (!local.empty())
    std::fwrite(local.data(), 1, local.size(), stdout);
  std::fflush(stdout);
  std::vector<Blob> all(4);
  for (auto& b : all) {
    uint32_t size = 0;
    if (std::fread(&size, sizeof(size), 1, stdin) != 1 || size > (1u << 20))
      throw std::runtime_error("invalid ring bootstrap size");
    b.resize(size);
    if (size && std::fread(b.data(), 1, size, stdin) != size)
      throw std::runtime_error("incomplete ring bootstrap");
  }
  return all;
}

__global__ void fold_four(const float* gathered, float* sum) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float value = gathered[i];
  for (int r = 1; r < 4; ++r)
    value += gathered[r * latent + i];
  sum[i] = value;
}

void gather_and_reduce(int rank, float* h, float* gathered) {
  namespace tp = mirage::tp2_serving;
  tp::RdmaGatherConfig cfg;
  cfg.world = 4;
  cfg.rank = rank;
  cfg.max_bytes = 16384;
  cfg.progress_timeout = std::chrono::seconds(15);
  auto ring = tp::create_rdma_gather(cfg);
  std::vector<std::vector<tp::RdmaAddress>> addresses;
  for (const auto& b : exchange(tp::encode_addresses(ring->addresses())))
    addresses.push_back(tp::decode_addresses(b));
  auto plan = tp::plan_ring(addresses, cfg.devices_per_link);
  ring->connect(exchange(ring->open(plan, addresses)));
  exchange({});
  ring->start();
  cudaStream_t stream = cudaStreamPerThread;
  if (!ring->gather(h, gathered, latent * sizeof(float), stream))
    throw std::runtime_error("ring gather failed: " + ring->failure());
  fold_four<<<latent / threads, threads, 0, stream>>>(gathered, h);
  checked(cudaGetLastError());
  checked(cudaStreamSynchronize(stream));
  if (!ring->failure().empty())
    throw std::runtime_error(ring->failure());
  exchange({}); // wait for the final relay before tearing down the QPs
}
#endif
} // namespace
} // namespace mirage::k31

using namespace mirage::k31;
Vec check_gpu(const Moe& m, const Vec& x, const std::array<Route, top>& expected,
              const std::vector<Expert>& weights, const std::vector<Vec>& reference, const Vec& cpu, int rank,
              const Output* tail) {
  Arena a;
  const int n = static_cast<int>(weights.size());
  auto* input = a.upload(x);
  auto* logits = a.alloc(experts);
  auto* routes = a.alloc<Route>(top);
  auto* gate = a.upload(m.gate);
  auto* bias = a.upload(m.bias);
  linear<<<experts / warps, threads>>>(gate, nullptr, input, logits, hidden);
  select_top<<<1, 1>>>(logits, bias, routes);
  checked(cudaGetLastError());
  std::array<Route, top> actual{};
  checked(cudaMemcpy(actual.data(), routes, sizeof(Route) * top, cudaMemcpyDeviceToHost));
  for (int j = 0; j < top; ++j)
    if (actual[j].id != expected[j].id || !std::isfinite(actual[j].weight) ||
        std::abs(actual[j].weight - expected[j].weight) > 1.e-5f)
      throw std::runtime_error("GPU route mismatch at " + std::to_string(j));

  std::vector<Triplet> tables;
  for (const auto& e : weights) {
    auto first = upload(a, e.w1);
    tables.push_back({first, upload(a, e.w2), upload(a, e.w3, first.pre)});
  }
  auto* triplets = n ? a.upload(tables) : nullptr;
  auto* book = a.upload(make_book());
  auto* h = a.alloc(latent);
  auto* rot = a.alloc(std::max(1, n) * latent);
  auto* mid = a.alloc(std::max(1, n) * intermediate);
  auto* values = a.alloc(std::max(1, n) * latent);
  auto* y = a.alloc(hidden);
  auto* g = a.alloc(shared);
  auto* u = a.alloc(shared);
  auto* norm = tail ? a.upload(tail->norm) : nullptr;
  auto q8 = [&](const Q8& p, const float* src, float* dst) {
    const auto* data = a.upload(p.data);
    const auto* scale = a.upload(p.scale);
    linear<<<p.rows / warps, threads>>>(data, scale, src, dst, p.cols);
  };
  auto q6 = [&](const Q6& p, const float* src, float* dst, bool add) {
    const auto* data = a.upload(p.packed);
    const auto* scale = a.upload(p.scale);
    const auto* zero = a.upload(p.bias);
    q6_rows<<<p.rows / warps, threads>>>(data, scale, zero, src, p.cols, dst, add);
  };
  if (n) {
    q8(m.compress, input, h);
    rotate_rows<false><<<dim3(latent / 128, n), 32>>>(triplets, h, rot);
    expert_rows<false><<<dim3(intermediate / warps, n), threads>>>(triplets, book, rot, mid);
    rotate_rows<true><<<dim3(intermediate / 128, n), 32>>>(triplets, mid, rot);
    expert_rows<true><<<dim3(latent / warps, n), threads>>>(triplets, book, rot, values);
  }
  weighted_sum<<<1, threads>>>(routes, values, rank, h);
  checked(cudaGetLastError());
  Vec results(n * latent);
  if (n)
    checked(cudaMemcpy(results.data(), values, results.size() * sizeof(float), cudaMemcpyDeviceToHost));
  double max_error = 0;
  for (int i = 0; i < n; ++i)
    max_error = std::max(max_error, relative(reference[i], results.data() + i * latent));
#ifdef K31_RING
  Vec merged(latent);
  checked(cudaMemcpy(merged.data(), h, latent * sizeof(float), cudaMemcpyDeviceToHost));
  std::printf("rank %d local_rel=%.3g\n", rank, relative(cpu, merged.data()));
  gather_and_reduce(rank, h, a.alloc(4 * latent));
  checked(cudaMemcpy(merged.data(), h, latent * sizeof(float), cudaMemcpyDeviceToHost));
  if (!tail) {
    // ring.py compares the reduced buffers across ranks, and verify.py
    // compares them with an independently decoded reference.
    std::printf("CUDA PASS top16 match, worst_expert_rel=%.3g\n", max_error);
    return merged;
  }
  Vec target = tail->combine(merged, x);
#else
  const Vec& target = cpu;
#endif
  if (tail) {
    normalize<<<1, threads>>>(norm, h);
    q8(tail->expand, h, y);
    q6(tail->gate_proj, input, g, false);
    q6(tail->up_proj, input, u, false);
    shared_activation<<<shared / threads, threads>>>(g, u);
    q6(tail->down_proj, g, y, true);
  }
  checked(cudaGetLastError());
  Vec out(target.size());
  checked(cudaMemcpy(out.data(), tail ? y : h, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
  std::printf("CUDA PASS top16 match, worst_expert_rel=%.3g output_rel=%.3g\n", max_error,
              relative(target, out.data()));
  return out;
}
