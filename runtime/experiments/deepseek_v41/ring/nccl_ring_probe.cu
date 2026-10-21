// N-rank NCCL latency/exactness probe for the four-Spark switchless ring.
//   rank 0:  nccl_ring_probe --world N --rank 0 --id-out FILE [options]
//   rank r:  nccl_ring_probe --world N --rank r --id HEX       [options]
// options: --sizes B1,B2,...  --warmups W  --rounds R  --ops allreduce,allreduce_bf16,allgather,ordered
// Each (op, size) prints one JSON line: mean (events over R back-to-back calls) and the
// p50/p99/max of host-synchronized single calls, plus an FNV digest of the result so
// the ranks (and runs) can be compared for bitwise identity.
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <nccl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void cuda(cudaError_t s, const char* what) {
  if (s != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(s));
}
void nccl(ncclResult_t s, const char* what) {
  if (s != ncclSuccess) throw std::runtime_error(std::string(what) + ": " + ncclGetErrorString(s));
}
std::string hex(const ncclUniqueId& id) {
  static const char* d = "0123456789abcdef";
  std::string out;
  for (char c : id.internal) {
    auto v = static_cast<unsigned char>(c);
    out += d[v >> 4];
    out += d[v & 15];
  }
  return out;
}
ncclUniqueId unhex(const std::string& s) {
  ncclUniqueId id{};
  if (s.size() != sizeof(id.internal) * 2) throw std::runtime_error("bad id length");
  auto nib = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    throw std::runtime_error("bad id hex");
  };
  for (size_t i = 0; i < sizeof(id.internal); ++i)
    id.internal[i] = static_cast<char>((nib(s[2 * i]) << 4) | nib(s[2 * i + 1]));
  return id;
}
std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) out.push_back(item);
  return out;
}

// Deterministic per-rank fill: values that make FP32 sums order-sensitive.
__global__ void fill(float* x, size_t n, int rank, unsigned seed) {
  size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  unsigned h = static_cast<unsigned>(i) * 2654435761u ^ (rank * 40503u + seed * 97u);
  h ^= h >> 13;
  h *= 0x5bd1e995u;
  h ^= h >> 15;
  float m = static_cast<float>(h & 0xffffff) / 16777216.0f - 0.5f;
  int e = static_cast<int>((h >> 24) % 24) - 12;
  x[i] = ldexpf(m, e);
}
__global__ void to_bf16(const float* x, __nv_bfloat16* y, size_t n) {
  size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) y[i] = __float2bfloat16(x[i]);
}
// Ordered reduction of an all-gathered [world][n] buffer: ((p0 + p1) + p2) + p3 ...
__global__ void ordered_sum(const float* parts, float* out, size_t n, int world) {
  size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  float acc = parts[i];
  for (int r = 1; r < world; ++r) acc += parts[static_cast<size_t>(r) * n + i];
  out[i] = acc;
}

uint64_t fnv(const void* data, size_t bytes) {
  const auto* p = static_cast<const unsigned char*>(data);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}
}  // namespace

int main(int argc, char** argv) try {
  int world = 0, rank = -1, warmups = 20, rounds = 500;
  std::string id_out, id_in, sizes = "4096,20480,40960,61440,122880,262144,1048576",
                             ops = "allreduce,allreduce_bf16,allgather,ordered";
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string k = argv[i], v = argv[i + 1];
    if (k == "--world") world = std::stoi(v);
    else if (k == "--rank") rank = std::stoi(v);
    else if (k == "--id-out") id_out = v;
    else if (k == "--id") id_in = v;
    else if (k == "--sizes") sizes = v;
    else if (k == "--ops") ops = v;
    else if (k == "--warmups") warmups = std::stoi(v);
    else if (k == "--rounds") rounds = std::stoi(v);
    else throw std::runtime_error("unknown option " + k);
  }
  if (world < 2 || rank < 0 || rank >= world) throw std::runtime_error("need --world N --rank r");
  ncclUniqueId id{};
  if (rank == 0) {
    nccl(ncclGetUniqueId(&id), "ncclGetUniqueId");
    std::ofstream(id_out) << hex(id) << "\n";
  } else {
    id = unhex(id_in);
  }
  cuda(cudaSetDevice(0), "cudaSetDevice");
  cudaStream_t stream{};
  cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  ncclComm_t comm{};
  auto t0 = std::chrono::steady_clock::now();
  nccl(ncclCommInitRank(&comm, world, id, rank), "ncclCommInitRank");
  double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("{\"rank\":%d,\"event\":\"init\",\"seconds\":%.3f}\n", rank, init_s);
  std::fflush(stdout);

  size_t max_bytes = 0;
  for (auto& s : split(sizes)) max_bytes = std::max<size_t>(max_bytes, std::stoull(s));
  float *send{}, *recv{}, *gather{};
  __nv_bfloat16 *send16{}, *recv16{};
  cuda(cudaMalloc(&send, max_bytes), "malloc");
  cuda(cudaMalloc(&recv, max_bytes), "malloc");
  cuda(cudaMalloc(&gather, max_bytes * world), "malloc");
  cuda(cudaMalloc(&send16, max_bytes / 2 + 16), "malloc");
  cuda(cudaMalloc(&recv16, max_bytes / 2 + 16), "malloc");
  cudaEvent_t a{}, b{};
  cuda(cudaEventCreate(&a), "event");
  cuda(cudaEventCreate(&b), "event");
  std::vector<unsigned char> host(max_bytes);

  for (auto& op : split(ops)) {
    for (auto& s : split(sizes)) {
      const size_t bytes = std::stoull(s);
      const size_t n = bytes / sizeof(float);
      const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
      fill<<<blocks, 256, 0, stream>>>(send, n, rank, 7);
      to_bf16<<<blocks, 256, 0, stream>>>(send, send16, n);
      cuda(cudaStreamSynchronize(stream), "fill");
      auto call = [&]() {
        if (op == "allreduce") {
          nccl(ncclAllReduce(send, recv, n, ncclFloat32, ncclSum, comm, stream), "allreduce");
        } else if (op == "allreduce_bf16") {
          nccl(ncclAllReduce(send16, recv16, n, ncclBfloat16, ncclSum, comm, stream), "allreduce16");
        } else if (op == "allgather") {
          nccl(ncclAllGather(send, gather, n, ncclFloat32, comm, stream), "allgather");
        } else if (op == "ordered") {
          nccl(ncclAllGather(send, gather, n, ncclFloat32, comm, stream), "allgather");
          ordered_sum<<<blocks, 256, 0, stream>>>(gather, recv, n, world);
        } else {
          throw std::runtime_error("unknown op " + op);
        }
      };
      for (int i = 0; i < warmups; ++i) call();
      cuda(cudaStreamSynchronize(stream), "warm");
      cuda(cudaEventRecord(a, stream), "rec");
      for (int i = 0; i < rounds; ++i) call();
      cuda(cudaEventRecord(b, stream), "rec");
      cuda(cudaEventSynchronize(b), "sync");
      float ms = 0;
      cuda(cudaEventElapsedTime(&ms, a, b), "elapsed");
      std::vector<double> lat;
      lat.reserve(rounds);
      for (int i = 0; i < rounds; ++i) {
        auto s0 = std::chrono::steady_clock::now();
        call();
        cuda(cudaStreamSynchronize(stream), "sync1");
        lat.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - s0).count());
      }
      std::sort(lat.begin(), lat.end());
      const void* out = op == "allreduce_bf16" ? static_cast<const void*>(recv16)
                        : op == "allgather"    ? static_cast<const void*>(gather)
                                               : static_cast<const void*>(recv);
      const size_t out_bytes = op == "allreduce_bf16" ? n * 2 : op == "allgather" ? bytes * world : bytes;
      if (host.size() < out_bytes) host.resize(out_bytes);
      cuda(cudaMemcpy(host.data(), out, out_bytes, cudaMemcpyDeviceToHost), "d2h");
      std::printf(
          "{\"rank\":%d,\"op\":\"%s\",\"bytes\":%zu,\"mean_us\":%.2f,\"p50_us\":%.2f,\"p99_us\":%.2f,"
          "\"max_us\":%.2f,\"digest\":\"%016llx\"}\n",
          rank, op.c_str(), bytes, 1000.0 * ms / rounds, lat[lat.size() / 2],
          lat[static_cast<size_t>(lat.size() * 0.99)], lat.back(),
          static_cast<unsigned long long>(fnv(host.data(), out_bytes)));
      std::fflush(stdout);
    }
  }
  nccl(ncclCommDestroy(comm), "destroy");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "nccl_ring_probe: %s\n", e.what());
  return 1;
}
