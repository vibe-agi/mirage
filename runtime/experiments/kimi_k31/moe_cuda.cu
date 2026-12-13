// Single-token GB10 path. All projections operate on the checkpoint's
// original packed words. No expanded routed-expert matrices are allocated.
#include "moe_gpu.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <utility>
#ifdef K31_RING
#include "rdma_gather.hpp"
#endif

namespace mirage::k31 {
namespace {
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
  select_top<<<1, threads>>>(logits, bias, routes);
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
