// Bit-exact gate for the position-capacity kernels in graph_glue.cu across the
// whole p256 range. References are the admitted layer-shell glue cubin exactly
// as the plugin loads it (deepseek_v4_ratio4_indices / ratio4_scored_indices /
// ratio128_pool_norm) driven by host positions, versus the device-cursor graph
// kernels with the p256 compressed capacity (64 / 2 rows). Positions 0..255 are
// all covered; the p16 capacity (4 rows) is checked on the same inputs.
#include "deepseek_v4_layer0_glue.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v4_graph_indices(
    void*, const void*, int, int, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_graph_ratio4_scored_indices(
    const void*, const void*, void*, const void*, int, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_graph_ratio128_pool(
    const void*, const void*, const void*, void*, const void*, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_graph_ratio128_commit(
    void*, const void*, const void*, const void*, cudaStream_t);

namespace {
namespace e = mirage::backends::deepseek_v4_ffn::embedded;

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(what);
}

struct Buffer {
  void* data{};
  std::size_t bytes{};
  explicit Buffer(std::size_t size) : bytes(size) {
    check(cudaMalloc(&data, size), "cudaMalloc");
    check(cudaMemset(data, 0, size), "cudaMemset");
    check(cudaDeviceSynchronize(), "memset completion");
  }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  template <class T> void upload(const std::vector<T>& host) {
    check(cudaMemcpy(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
          "upload");
    // Pageable H2D copies may still be in flight on the legacy stream while the
    // test stream is non-blocking.
    check(cudaDeviceSynchronize(), "upload completion");
  }
  template <class T> std::vector<T> download(std::size_t count) const {
    std::vector<T> host(count);
    check(cudaDeviceSynchronize(), "download order");
    check(cudaMemcpy(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return host;
  }
};
CUdeviceptr ptr(const Buffer& buffer) { return reinterpret_cast<CUdeviceptr>(buffer.data); }

struct Rng {
  std::uint64_t state;
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform() { return (next() >> 11) * 0x1.0p-53; }
  double normal() {
    const double u = uniform() + 0x1.0p-60, v = uniform();
    return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
  }
};
std::uint16_t bf16_bits(float value) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(value));
}

struct Frozen {
  CUmodule shell{};
  CUfunction ratio4_indices{}, ratio4_scored{}, ratio128_pool{};
  Frozen() {
    check(cuModuleLoadData(&shell, e::layer0_glue_cubin), "load layer-shell glue cubin");
    check(cuModuleGetFunction(&ratio4_indices, shell, "deepseek_v4_ratio4_indices"),
          "ratio4_indices");
    check(cuModuleGetFunction(&ratio4_scored, shell, "deepseek_v4_ratio4_scored_indices"),
          "ratio4_scored_indices");
    check(cuModuleGetFunction(&ratio128_pool, shell, "deepseek_v4_ratio128_pool_norm"),
          "ratio128_pool_norm");
  }
  ~Frozen() { cuModuleUnload(shell); }
};

template <class T>
std::size_t mismatches(const std::vector<T>& a, const std::vector<T>& b) {
  std::size_t count = 0;
  for (std::size_t i = 0; i < a.size(); ++i) count += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
  return count;
}

// ratio4: window + compressed index list. The serial path uses the frozen
// deepseek_v4_ratio4_indices (no compressed rows yet) or the frozen scored
// selection over count = (position+1)/4 rows with logits laid out [64, count];
// graph replay uses the cursor kernel with logits laid out [64, capacity].
std::size_t ratio4_cases(const Frozen& frozen, int capacity, cudaStream_t stream) {
  Rng rng{0x5eed7001ULL + static_cast<std::uint64_t>(capacity)};
  Buffer cursor(8), out_a(640 * 4), out_b(640 * 4), weights(64 * 2);
  Buffer logits_serial(64 * 64 * 2), logits_graph(64 * 64 * 2);
  std::size_t bad = 0;
  const auto stream_driver = reinterpret_cast<CUstream>(stream);
  const int positions = capacity * 4;
  for (int position = 0; position < positions; ++position) {
    const int count = (position + 1) / 4;
    std::vector<std::uint16_t> host_weights(64), serial(64 * std::max(count, 1)),
        graph(64 * capacity);
    for (auto& w : host_weights) w = bf16_bits(static_cast<float>(rng.normal() * 0.5));
    // Same logit per (head, row) in both layouts; ties are deliberately common.
    std::vector<float> values(64 * capacity);
    for (auto& v : values) v = static_cast<float>(std::round(rng.normal() * 4.0) / 2.0);
    if (position % 7 == 6) for (auto& v : values) v = 1.0F;  // all-equal rows
    for (int head = 0; head < 64; ++head)
      for (int row = 0; row < capacity; ++row) {
        const auto bits = bf16_bits(values[head * capacity + row]);
        graph[head * capacity + row] = bits;
        if (row < count) serial[head * count + row] = bits;
      }
    weights.upload(host_weights);
    logits_graph.upload(graph);
    logits_serial.upload(serial);
    std::vector<std::uint64_t> host_cursor{static_cast<std::uint64_t>(position)};
    cursor.upload(host_cursor);
    std::vector<int> poison(640, 0x7eadbeef);
    out_a.upload(poison);
    out_b.upload(poison);
    if (count == 0) {
      int p = position, c = 0;
      CUdeviceptr o = ptr(out_a);
      std::array<void*, 3> args{&o, &p, &c};
      check(cuLaunchKernel(frozen.ratio4_indices, 1, 1, 1, 128, 1, 1, 0, stream_driver,
                           args.data(), nullptr), "frozen ratio4_indices");
    } else {
      int p = position, c = count;
      CUdeviceptr lg = ptr(logits_serial), wt = ptr(weights), o = ptr(out_a);
      std::array<void*, 5> args{&lg, &wt, &o, &p, &c};
      check(cuLaunchKernel(frozen.ratio4_scored, 1, 1, 1, 512, 1, 1, 0, stream_driver,
                           args.data(), nullptr), "frozen ratio4_scored_indices");
    }
    check(mirage_deepseek_v4_graph_ratio4_scored_indices(
              logits_graph.data, weights.data, out_b.data, cursor.data, capacity, stream),
          "graph ratio4_scored_indices");
    check(cudaStreamSynchronize(stream), "ratio4 case");
    // Compare the 128 window entries and the `capacity` compressed entries the
    // graph kernel defines (the serial kernels write only `count` of them).
    auto a = out_a.download<int>(128 + capacity);
    auto b = out_b.download<int>(128 + capacity);
    for (int i = 128 + count; i < 128 + capacity; ++i) a[i] = -1;
    const auto wrong = mismatches(a, b);
    if (wrong) {
      std::printf("ratio4 capacity=%d position=%d mismatched=%zu\n", capacity, position, wrong);
      bad += wrong;
    }
  }
  return bad;
}

// ratio128: the graph kernels pool at every 128th position and place the
// pooled row by position / 128; the frozen pool kernel is driven by the host
// at exactly those positions and writes into the same row offset.
std::size_t ratio128_cases(const Frozen& frozen, int rows, cudaStream_t stream) {
  Rng rng{0x5eed8001ULL + static_cast<std::uint64_t>(rows)};
  Buffer kv_state(128 * 512 * 4), score_state(128 * 512 * 4), weight(512 * 2);
  Buffer pooled_a(512 * 2), pooled_b(512 * 2), cursor(8), candidate(512 * 2), fake(512 * 2);
  Buffer compressed_a(rows * 512 * 2), compressed_b(rows * 512 * 2), indices_b(640 * 4);
  std::size_t bad = 0;
  const auto stream_driver = reinterpret_cast<CUstream>(stream);
  std::vector<std::uint16_t> host_weight(512);
  for (auto& w : host_weight) w = bf16_bits(static_cast<float>(1.0 + 0.2 * rng.normal()));
  weight.upload(host_weight);
  for (int position = 0; position < rows * 128; ++position) {
    std::vector<float> kv(128 * 512), score(128 * 512);
    for (auto& v : kv) v = static_cast<float>(rng.normal());
    for (auto& v : score) v = static_cast<float>(rng.normal() * 3.0);
    kv_state.upload(kv);
    score_state.upload(score);
    std::vector<std::uint16_t> cand(512), fq(512);
    for (auto& v : cand) v = bf16_bits(static_cast<float>(rng.normal()));
    for (auto& v : fq) v = bf16_bits(static_cast<float>(rng.normal()));
    candidate.upload(cand);
    fake.upload(fq);
    std::vector<std::uint64_t> host_cursor{static_cast<std::uint64_t>(position)};
    cursor.upload(host_cursor);
    std::vector<std::uint16_t> zero(512, 0);
    pooled_a.upload(zero);
    pooled_b.upload(zero);
    // Serial reference: pool only when the block completes.
    if ((position + 1) % 128 == 0) {
      CUdeviceptr k = ptr(kv_state), s = ptr(score_state), w = ptr(weight), o = ptr(pooled_a);
      std::array<void*, 4> args{&k, &s, &w, &o};
      check(cuLaunchKernel(frozen.ratio128_pool, 1, 1, 1, 256, 1, 1, 0, stream_driver,
                           args.data(), nullptr), "frozen ratio128_pool_norm");
      std::vector<std::uint16_t> row(512);
      for (int i = 0; i < 512; ++i) row[i] = i < 448 ? fq[i] : cand[i];
      check(cudaMemcpyAsync(static_cast<std::uint16_t*>(compressed_a.data) +
                                static_cast<std::size_t>(position / 128) * 512,
                            row.data(), 1024, cudaMemcpyHostToDevice, stream),
            "serial commit");
    }
    check(mirage_deepseek_v4_graph_ratio128_pool(kv_state.data, score_state.data, weight.data,
                                                 pooled_b.data, cursor.data, stream),
          "graph ratio128_pool");
    check(mirage_deepseek_v4_graph_ratio128_commit(compressed_b.data, candidate.data,
                                                   fake.data, cursor.data, stream),
          "graph ratio128_commit");
    check(mirage_deepseek_v4_graph_indices(indices_b.data, cursor.data, 128, rows, stream),
          "graph indices");
    check(cudaStreamSynchronize(stream), "ratio128 case");
    bad += mismatches(pooled_a.download<std::uint16_t>(512), pooled_b.download<std::uint16_t>(512));
    bad += mismatches(compressed_a.download<std::uint16_t>(rows * 512),
                      compressed_b.download<std::uint16_t>(rows * 512));
    const auto idx = indices_b.download<int>(128 + rows);
    for (int i = 0; i < 128; ++i) bad += idx[i] != (i <= position ? i : -1);
    for (int i = 0; i < rows; ++i) bad += idx[128 + i] != (i < (position + 1) / 128 ? 128 + i : -1);
  }
  return bad;
}
}  // namespace

int main() try {
  check(cuInit(0), "cuInit");
  check(cudaFree(nullptr), "runtime context");
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  Frozen frozen;
  std::size_t bad = 0;
  for (const int capacity : {4, 64}) {
    const auto wrong = ratio4_cases(frozen, capacity, stream);
    std::printf("ratio4 scored indices capacity=%d positions=%d mismatched=%zu\n", capacity,
                capacity * 4, wrong);
    bad += wrong;
  }
  for (const int rows : {1, 2}) {
    const auto wrong = ratio128_cases(frozen, rows, stream);
    std::printf("ratio128 pool/commit/indices rows=%d positions=%d mismatched=%zu\n", rows,
                rows * 128, wrong);
    bad += wrong;
  }
  check(cudaStreamDestroy(stream), "stream destroy");
  std::printf("V4 position kernels bit-exact gate %s\n", bad ? "FAILED" : "passed");
  return bad ? 1 : 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "V4 position kernels test error: %s\n", error.what());
  return 2;
}
