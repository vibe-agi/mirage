// Four-host latency and exactness probe of SpmdCollective's gathers on the
// Spark ring: NCCL against the RDMA ring (tp2_serving/rdma_gather.hpp), the
// production collective and bootstrap (star links, NCCL handshake, the ring's
// three rounds), eager and inside a CUDA graph.
//   rank r: mirage_tp4_rdma_gather_probe --world 4 --rank r
//             --cluster LOCALS PEERS PORTS KEY DEPLOYMENT CONNECTION
//             [--sizes B1,B2,..] [--ops gather,reduce_fp32,reduce_bf16]
//             [--rounds N] [--warmups W] [--graph-calls G]
// MIRAGE_V41_RDMA_GATHER=1 (every rank) selects the ring, otherwise NCCL;
// --cluster is the serve's (tp2_link.hpp cluster_endpoints: rank 0 lists one
// entry per follower). Sizes are per-rank payload bytes. Per (op, size) one
// JSON line: host-synchronized single-call p50/p99/max us, the back-to-back
// mean us (events over N calls), and an FNV digest of the output. With
// --graph-calls G also G calls captured in one graph, per-call us over
// replays. The inputs are a deterministic hash of (rank, index), so the
// digests of the NCCL and RDMA runs must agree with each other and across the
// ranks; finish() carries the digest of every digest as the close proof, so a
// rank whose bytes differ fails the run.
#include "peer_connection.hpp"
#include "r4_fold.hpp"
#include "rdma_gather.hpp"
#include "spmd_collective.hpp"
#include "tp2_link.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tp2 = mirage::tp2_serving;
using Peer = mirage::expert_transport::PeerConnection;

namespace {

void cuda(cudaError_t s, const char* what) {
  if (s != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(s));
}
void require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}
std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) out.push_back(item);
  return out;
}

// Deterministic per-rank fill: values that make FP32 sums order-sensitive.
__device__ __forceinline__ unsigned hash32(std::size_t i, int rank, unsigned seed) {
  unsigned h = static_cast<unsigned>(i) * 2654435761u ^ (static_cast<unsigned>(rank) * 40503u + seed * 97u);
  h ^= h >> 13;
  h *= 0x5bd1e995u;
  h ^= h >> 15;
  return h;
}
__global__ void fill_fp32(float* x, std::size_t n, int rank, unsigned seed) {
  const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const unsigned h = hash32(i, rank, seed);
  const float m = static_cast<float>(h & 0xffffff) / 16777216.0f - 0.5f;
  const int e = static_cast<int>((h >> 24) % 24) - 12;
  x[i] = ldexpf(m, e);
}
// BF16 bits: the top half of the FP32 fill's bits (finite values only).
__global__ void fill_bf16(std::uint16_t* x, std::size_t n, int rank, unsigned seed) {
  const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const unsigned h = hash32(i, rank, seed);
  const float m = static_cast<float>(h & 0xffffff) / 16777216.0f - 0.5f;
  const int e = static_cast<int>((h >> 24) % 24) - 12;
  x[i] = static_cast<std::uint16_t>(__float_as_uint(ldexpf(m, e)) >> 16);
}

// A stand-in for one of a layer's small kernels: one block busy for `ns` on the
// global timer (the GPU is occupied, nothing is read or written).
__global__ void busy_kernel(unsigned long long ns, float* sink) {
  unsigned long long t0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  unsigned long long t = t0;
  while (t - t0 < ns) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  if (threadIdx.x == 0 && sink != nullptr && t == 0) *sink = 1.0f;   // never true: keeps the loop alive
}

std::uint64_t fnv(const void* data, std::size_t bytes) {
  const auto* p = static_cast<const unsigned char*>(data);
  std::uint64_t h = 1469598103934665603ull;
  for (std::size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

struct Timing final {
  double p50{}, p99{}, max{}, mean{};
};

}  // namespace

int main(int argc, char** argv) try {
  int world = 0, rank = -1, rounds = 500, warmups = 50, graph_calls = 32;
  int layer_kernels = 12, layer_layers = 40, layer_gathers = 1;
  unsigned long long layer_kernel_ns = 4000;
  std::string sizes = "10240,20480,81920,122880,327680,1048576", ops = "gather,reduce_fp32,reduce_bf16";
  std::vector<std::string> cluster;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--cluster") {
      require(i + 6 < argc, "--cluster takes 6 arguments");
      for (int j = 1; j <= 6; ++j) cluster.emplace_back(argv[i + j]);
      i += 6;
      continue;
    }
    require(i + 1 < argc, "an option needs a value");
    const std::string v = argv[++i];
    if (k == "--world") world = std::stoi(v);
    else if (k == "--rank") rank = std::stoi(v);
    else if (k == "--sizes") sizes = v;
    else if (k == "--ops") ops = v;
    else if (k == "--rounds") rounds = std::stoi(v);
    else if (k == "--warmups") warmups = std::stoi(v);
    else if (k == "--graph-calls") graph_calls = std::stoi(v);
    else if (k == "--layer-kernels") layer_kernels = std::stoi(v);
    else if (k == "--layer-layers") layer_layers = std::stoi(v);
    else if (k == "--layer-gathers") layer_gathers = std::stoi(v);
    else if (k == "--layer-kernel-ns") layer_kernel_ns = std::stoull(v);
    else throw std::runtime_error("unknown option " + k);
  }
  require(world >= 2 && rank >= 0 && rank < world && cluster.size() == 6 && rounds > 0,
          "need --world N --rank r --cluster LOCALS PEERS PORTS KEY DEPLOYMENT CONNECTION");
  const auto urank = static_cast<std::uint32_t>(rank), uworld = static_cast<std::uint32_t>(world);
  auto endpoints = tp2::cluster_endpoints(cluster[0].c_str(), cluster[1].c_str(), cluster[2].c_str(),
                                          cluster[3].c_str(), cluster[4].c_str(), cluster[5].c_str());
  const auto links = tp2::star_links(std::move(endpoints), uworld, urank);
  cuda(cudaSetDevice(0), "cudaSetDevice");
  cuda(cudaFree(nullptr), "cuda context");
  std::unique_ptr<tp2::RdmaGather> rdma;
  if (const auto config = tp2::rdma_gather_config_from_env(urank, uworld)) rdma = tp2::create_rdma_gather(*config);
  // P1a: MIRAGE_V41_PREFILL_RDMA_GATHER=1 adds the bulk ring (payloads above MAX_KB).
  std::unique_ptr<tp2::RdmaGather> bulk;
  if (const auto config = tp2::rdma_bulk_config_from_env(urank, uworld)) bulk = tp2::create_rdma_gather(*config);
  const std::string mode = rdma ? (bulk ? "rdma+bulk" : "rdma") : "nccl";
  const auto t0 = std::chrono::steady_clock::now();
  tp2::SpmdCollective<Peer> collective(links, urank, uworld, false, &tp2::cuda_reduction_device(),
                                       tp2::spmd_bootstrap_limits, tp2::ConnectRetry::until_deadline,
                                       std::move(rdma), std::move(bulk));
  const double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("{\"rank\":%d,\"mode\":\"%s\",\"event\":\"init\",\"seconds\":%.3f,\"ring\":\"%s\",\"bulk\":\"%s\"}\n",
              rank, mode.c_str(), init_s,
              collective.rdma_gather() ? collective.rdma_gather()->describe().c_str() : "",
              collective.rdma_bulk_gather() ? collective.rdma_bulk_gather()->describe().c_str() : "");
  std::fflush(stdout);

  cudaStream_t stream{};
  cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  std::size_t max_bytes = 0;
  for (const auto& s : split(sizes)) max_bytes = std::max<std::size_t>(max_bytes, std::stoull(s));
  float *send{}, *recv{}, *gathered{};
  std::uint16_t *send16{}, *recv16{};
  cuda(cudaMalloc(&send, max_bytes), "cudaMalloc");
  cuda(cudaMalloc(&recv, max_bytes), "cudaMalloc");
  cuda(cudaMalloc(&gathered, max_bytes * uworld), "cudaMalloc");
  cuda(cudaMalloc(&send16, max_bytes), "cudaMalloc");
  cuda(cudaMalloc(&recv16, max_bytes), "cudaMalloc");
  cudaEvent_t a{}, b{};
  cuda(cudaEventCreate(&a), "event");
  cuda(cudaEventCreate(&b), "event");
  std::vector<unsigned char> host(max_bytes * uworld);
  std::uint64_t proof = 1469598103934665603ull;
  const auto fold_proof = [&](std::uint64_t digest) { proof = (proof ^ digest) * 1099511628211ull; };

  // One decode layer's FFN side as launches: `layer_kernels` busy kernels of
  // `layer_kernel_ns` each, an R4 all-reduce of `bytes` after the first half
  // (WO-B), `layer_gathers` 10 KB all-gathers after the second half (the
  // routed Window's rows). Eager: `layer_layers` layers back to back; graph:
  // one layer captured once, replayed `layer_layers` times. The difference per
  // layer is the host launch idle a per-layer graph recovers; "layer_nocoll"
  // is the same without collectives (launch overhead alone).
  const auto layer_bench = [&](const std::string& op, std::size_t bytes, bool collectives) {
    const std::size_t n = bytes / sizeof(float);
    float* sink = recv;
    const auto one_layer = [&]() -> bool {
      for (int k = 0; k < layer_kernels; ++k) {
        busy_kernel<<<1, 256, 0, stream>>>(layer_kernel_ns, sink);
        if (collectives && k == layer_kernels / 2 - 1 && !collective.all_reduce_fp32(send, recv, n, stream))
          return false;
      }
      if (collectives)
        for (int g = 0; g < layer_gathers; ++g)
          if (!collective.all_gather_fp32(send, gathered, 2560, stream)) return false;
      return cudaGetLastError() == cudaSuccess;
    };
    for (int i = 0; i < 3; ++i) require(one_layer(), "layer warm-up failed");
    cuda(cudaStreamSynchronize(stream), "layer warm");
    float ms_eager = 0, ms_graph = 0;
    cuda(cudaEventRecord(a, stream), "record");
    for (int l = 0; l < layer_layers; ++l) require(one_layer(), "layer failed");
    cuda(cudaEventRecord(b, stream), "record");
    cuda(cudaEventSynchronize(b), "sync");
    cuda(cudaEventElapsedTime(&ms_eager, a, b), "elapsed");
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    bool captured = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess && one_layer();
    const auto end = cudaStreamEndCapture(stream, &graph);
    captured = captured && end == cudaSuccess && graph != nullptr &&
               cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess;
    if (!captured) {
      const auto why = cudaGetLastError();
      std::printf("{\"rank\":%d,\"mode\":\"%s\",\"op\":\"%s\",\"bytes\":%zu,\"eager_layer_us\":%.2f,\"error\":\"%s\"}\n",
                  rank, mode.c_str(), op.c_str(), bytes, 1000.0 * ms_eager / layer_layers, cudaGetErrorString(why));
      std::fflush(stdout);
      if (graph) static_cast<void>(cudaGraphDestroy(graph));
      return;
    }
    for (int i = 0; i < 3; ++i) cuda(cudaGraphLaunch(exec, stream), "graph warm");
    cuda(cudaStreamSynchronize(stream), "graph warm sync");
    cuda(cudaEventRecord(a, stream), "record");
    for (int l = 0; l < layer_layers; ++l) cuda(cudaGraphLaunch(exec, stream), "graph replay");
    cuda(cudaEventRecord(b, stream), "record");
    cuda(cudaEventSynchronize(b), "sync");
    cuda(cudaEventElapsedTime(&ms_graph, a, b), "elapsed");
    std::printf("{\"rank\":%d,\"mode\":\"%s\",\"op\":\"%s\",\"bytes\":%zu,\"kernels\":%d,\"kernel_ns\":%llu,"
                "\"gathers\":%d,\"layers\":%d,\"eager_layer_us\":%.2f,\"graph_layer_us\":%.2f}\n",
                rank, mode.c_str(), op.c_str(), bytes, layer_kernels, layer_kernel_ns, collectives ? layer_gathers : 0,
                layer_layers, 1000.0 * ms_eager / layer_layers, 1000.0 * ms_graph / layer_layers);
    std::fflush(stdout);
    static_cast<void>(cudaGraphExecDestroy(exec));
    static_cast<void>(cudaGraphDestroy(graph));
  };

  for (const auto& op : split(ops)) {
    for (const auto& s : split(sizes)) {
      const std::size_t bytes = std::stoull(s);
      require(bytes % 16 == 0 && bytes <= max_bytes, "sizes are multiples of 16 bytes");
      const std::size_t n = bytes / sizeof(float), n16 = bytes / 2;
      fill_fp32<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(send, n, rank, 7);
      fill_bf16<<<static_cast<unsigned>((n16 + 255) / 256), 256, 0, stream>>>(send16, n16, rank, 7);
      cuda(cudaStreamSynchronize(stream), "fill");
      if (op == "layer" || op == "layer_nocoll") {
        layer_bench(op, bytes, op == "layer");
        if (op == "layer_nocoll") break;   // size-independent
        continue;
      }
      const void* out = gathered;
      std::size_t out_bytes = bytes * uworld;
      std::function<bool()> call;
      if (op == "gather") {
        call = [&] { return collective.all_gather_fp32(send, gathered, n, stream); };
      } else if (op == "gather_inplace") {
        // P1a: the prefill's form (this rank's part already at its slot of the
        // output, as HookCollective::all_gather_on passes it). The part is
        // refilled first so the digest is the out-of-place gather's.
        cuda(cudaMemcpyAsync(gathered + static_cast<std::size_t>(rank) * n, send, bytes, cudaMemcpyDeviceToDevice,
                             stream),
             "in-place part");
        call = [&] { return collective.all_gather_fp32(gathered + static_cast<std::size_t>(rank) * n, gathered, n, stream); };
      } else if (op == "reduce_fp32") {
        call = [&] { return collective.all_reduce_fp32(send, recv, n, stream); };
        out = recv;
        out_bytes = bytes;
      } else if (op == "reduce_bf16") {
        call = [&] { return collective.all_reduce_bf16(send16, recv16, n16, stream); };
        out = recv16;
        out_bytes = bytes;
      } else {
        throw std::runtime_error("unknown op " + op);
      }
      for (int i = 0; i < warmups; ++i) require(call(), "collective failed (warm-up)");
      cuda(cudaStreamSynchronize(stream), "warm");
      cuda(cudaEventRecord(a, stream), "record");
      for (int i = 0; i < rounds; ++i) require(call(), "collective failed");
      cuda(cudaEventRecord(b, stream), "record");
      cuda(cudaEventSynchronize(b), "sync");
      float ms = 0;
      cuda(cudaEventElapsedTime(&ms, a, b), "elapsed");
      std::vector<double> lat;
      lat.reserve(static_cast<std::size_t>(rounds));
      for (int i = 0; i < rounds; ++i) {
        const auto s0 = std::chrono::steady_clock::now();
        require(call(), "collective failed (timed)");
        cuda(cudaStreamSynchronize(stream), "sync");
        lat.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - s0).count());
      }
      std::sort(lat.begin(), lat.end());
      Timing t{lat[lat.size() / 2], lat[static_cast<std::size_t>(static_cast<double>(lat.size()) * 0.99)],
               lat.back(), 1000.0 * ms / rounds};
      cuda(cudaMemcpy(host.data(), out, out_bytes, cudaMemcpyDeviceToHost), "d2h");
      const auto digest = fnv(host.data(), out_bytes);
      fold_proof(digest);
      // out_gbs: gathered output bytes (world x bytes) per back-to-back mean,
      // the unit of the M0 trace's gather_*_mb / gather_*_ms (~15 GB/s NCCL).
      std::printf("{\"rank\":%d,\"mode\":\"%s\",\"op\":\"%s\",\"bytes\":%zu,\"p50_us\":%.2f,\"p99_us\":%.2f,"
                  "\"max_us\":%.2f,\"mean_us\":%.2f,\"out_gbs\":%.2f,\"digest\":\"%016llx\"}\n",
                  rank, mode.c_str(), op.c_str(), bytes, t.p50, t.p99, t.max, t.mean,
                  static_cast<double>(bytes) * uworld / (t.mean * 1e3), static_cast<unsigned long long>(digest));
      std::fflush(stdout);
      if (graph_calls <= 0) continue;
      // The same calls captured into one graph: NCCL's graph path against the
      // ring's kernel pair (the reduce's staging acquire may refuse capture;
      // that is reported, not fatal).
      cudaGraph_t graph{};
      cudaGraphExec_t exec{};
      bool captured = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
      for (int i = 0; captured && i < graph_calls; ++i) captured = call();
      const auto end = cudaStreamEndCapture(stream, &graph);
      captured = captured && end == cudaSuccess && graph != nullptr;
      if (captured) captured = cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess;
      if (!captured) {
        const auto why = cudaGetLastError();
        std::printf("{\"rank\":%d,\"mode\":\"%s\",\"op\":\"%s_graph\",\"bytes\":%zu,\"error\":\"%s\"}\n", rank,
                    mode.c_str(), op.c_str(), bytes, cudaGetErrorString(why));
        std::fflush(stdout);
        if (graph) static_cast<void>(cudaGraphDestroy(graph));
        continue;
      }
      for (int i = 0; i < 3; ++i) cuda(cudaGraphLaunch(exec, stream), "graph warm");
      cuda(cudaStreamSynchronize(stream), "graph warm sync");
      const int replays = std::max(1, rounds / graph_calls);
      cuda(cudaEventRecord(a, stream), "record");
      for (int i = 0; i < replays; ++i) cuda(cudaGraphLaunch(exec, stream), "graph replay");
      cuda(cudaEventRecord(b, stream), "record");
      cuda(cudaEventSynchronize(b), "sync");
      cuda(cudaEventElapsedTime(&ms, a, b), "elapsed");
      cuda(cudaMemcpy(host.data(), out, out_bytes, cudaMemcpyDeviceToHost), "d2h");
      const auto graph_digest = fnv(host.data(), out_bytes);
      fold_proof(graph_digest);
      std::printf("{\"rank\":%d,\"mode\":\"%s\",\"op\":\"%s_graph\",\"bytes\":%zu,\"graph_calls\":%d,"
                  "\"per_call_us\":%.2f,\"digest\":\"%016llx\"}\n",
                  rank, mode.c_str(), op.c_str(), bytes, graph_calls, 1000.0 * ms / (replays * graph_calls),
                  static_cast<unsigned long long>(graph_digest));
      std::fflush(stdout);
      static_cast<void>(cudaGraphExecDestroy(exec));
      static_cast<void>(cudaGraphDestroy(graph));
    }
  }
  cuda(cudaStreamSynchronize(stream), "final sync");
  // Every rank closes with the digest of its digests: differing bytes fail here.
  collective.finish(proof);
  std::printf("{\"rank\":%d,\"mode\":\"%s\",\"event\":\"finish\",\"proof\":\"%016llx\"}\n", rank, mode.c_str(),
              static_cast<unsigned long long>(proof));
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "rdma_gather_probe: %s\n", e.what());
  return 1;
}
