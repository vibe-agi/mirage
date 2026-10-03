// Bit-exact gate for mirage_deepseek_v4_fp8_gemv_m1 (src/fp8_gemv.cu) against
// the admitted TileLang fp8_gemm_kernel cubins at M=1, with the grids the V4
// Plugins launch: fused WQ-A|WKV (shared_up prefix N=1536), WQ-A, WKV, the
// local half of WQ-B, the Indexer WQ-B, shared W1|W3 (N=2048) and TP2 shared
// down. Every BF16 output bit must match; --bench adds per-launch timings.
#include "deepseek_v4_attention_wkv.hpp"
#include "deepseek_v4_attention_wq_a.hpp"
#include "deepseek_v4_attention_wq_b.hpp"
#include "deepseek_v4_index_wq_b.hpp"
#include "deepseek_v4_shared_down_tp2.hpp"
#include "deepseek_v4_shared_up.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v4_fp8_gemv_m1(
    const void*, const void*, void*, const void*, const void*, int, int,
    cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_fp8_gemv_m1_persistent(
    const void*, const void*, void*, const void*, const void*, int, int,
    cudaStream_t);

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
  explicit Buffer(std::size_t size) : bytes(size) { check(cudaMalloc(&data, size), "cudaMalloc"); }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  template <class T> void upload(const std::vector<T>& host) {
    check(cudaMemcpy(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    // Pageable copies may still be in flight when cudaMemcpy returns and the
    // test stream is non-blocking.
    check(cudaDeviceSynchronize(), "upload completion");
  }
  template <class T> std::vector<T> download(std::size_t count) const {
    std::vector<T> host(count);
    check(cudaMemcpy(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return host;
  }
  CUdeviceptr ptr() const { return reinterpret_cast<CUdeviceptr>(data); }
};

struct Rng {
  std::uint64_t state;
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
};

struct Shape {
  const char* name;
  const unsigned char* cubin;
  int n;  // columns the Plugin computes (grid = n / 128 of the AOT kernel)
  int k;
};

struct Tally {
  std::string name;
  std::size_t cases{}, failed_cases{}, values{}, mismatched{};
  void print() const {
    std::printf("%-34s cases=%zu failed_cases=%zu values=%zu mismatched=%zu\n", name.c_str(),
                cases, failed_cases, values, mismatched);
  }
};

// E4M3 bytes: mostly finite activations/weights, optionally with the edge
// encodings (zeros, +-448, subnormals, NaN 0x7f/0xff).
std::uint8_t fp8(Rng& rng, bool special) {
  if (special) {
    constexpr std::array<std::uint8_t, 8> edge{0x00, 0x80, 0x7e, 0xfe, 0x01, 0x81, 0x7f, 0xff};
    if (rng.next() % 64 == 0) return edge[rng.next() % edge.size()];
  }
  for (;;) {
    const auto value = static_cast<std::uint8_t>(rng.next());
    if ((value & 0x7f) != 0x7f) return value;
  }
}

void run_case(const Shape& shape, CUfunction frozen, Rng& rng, bool special, cudaStream_t stream,
              Buffer& a, Buffer& b, Buffer& sa, Buffer& sb, Buffer& ref, Buffer& got,
              Tally& tally, Tally& persistent) {
  const std::size_t n = static_cast<std::size_t>(shape.n), k = static_cast<std::size_t>(shape.k);
  std::vector<std::uint8_t> host_a(k), host_b(n * k), host_sa(k / 128), host_sb(n / 128 * (k / 128));
  for (auto& value : host_a) value = fp8(rng, special);
  for (auto& value : host_b) value = fp8(rng, special);
  // UE8M0 scales around 1 (2^-24 .. 2^8), a few extreme ones with `special`.
  for (auto& value : host_sa) value = static_cast<std::uint8_t>(103 + rng.next() % 33);
  for (auto& value : host_sb) value = static_cast<std::uint8_t>(103 + rng.next() % 33);
  if (special) {
    host_sa[rng.next() % host_sa.size()] = static_cast<std::uint8_t>(rng.next() % 2 ? 254 : 1);
    host_sb[rng.next() % host_sb.size()] = static_cast<std::uint8_t>(rng.next() % 2 ? 250 : 3);
  }
  a.upload(host_a);
  b.upload(host_b);
  sa.upload(host_sa);
  sb.upload(host_sb);
  check(cudaMemsetAsync(ref.data, 0xa5, n * 2, stream), "memset");
  check(cudaMemsetAsync(got.data, 0x5a, n * 2, stream), "memset");
  CUdeviceptr pa = a.ptr(), pb = b.ptr(), pc = ref.ptr(), psa = sa.ptr(), psb = sb.ptr();
  int rows = 1;
  std::array<void*, 6> args{&pa, &pb, &pc, &psa, &psb, &rows};
  check(cuLaunchKernel(frozen, static_cast<unsigned>(n / 128), 1, 1, 128, 1, 1, 20608,
                       reinterpret_cast<CUstream>(stream), args.data(), nullptr),
        "frozen fp8_gemm");
  check(mirage_deepseek_v4_fp8_gemv_m1(a.data, b.data, got.data, sa.data, sb.data, shape.n,
                                       shape.k, stream),
        "fp8_gemv_m1");
  check(cudaStreamSynchronize(stream), "case");
  const auto expected = ref.download<std::uint16_t>(n), actual = got.download<std::uint16_t>(n);
  std::size_t bad = 0;
  for (std::size_t i = 0; i < n; ++i) bad += expected[i] != actual[i];
  tally.values += n;
  tally.mismatched += bad;
  ++tally.cases;
  tally.failed_cases += bad != 0;
  check(cudaMemsetAsync(got.data, 0x5a, n * 2, stream), "memset");
  check(mirage_deepseek_v4_fp8_gemv_m1_persistent(a.data, b.data, got.data, sa.data, sb.data,
                                                  shape.n, shape.k, stream),
        "fp8_gemv_m1_persistent");
  check(cudaStreamSynchronize(stream), "persistent case");
  const auto again = got.download<std::uint16_t>(n);
  std::size_t bad_persistent = 0;
  for (std::size_t i = 0; i < n; ++i) bad_persistent += expected[i] != again[i];
  persistent.values += n;
  persistent.mismatched += bad_persistent;
  ++persistent.cases;
  persistent.failed_cases += bad_persistent != 0;
}

// mode 0 = AOT cubin, 1 = twin, 2 = persistent twin. `pool` rotates the B
// operand through `copies` distinct weight images (cold, DRAM-bound) or
// reuses one (copies == 1, L2-warm).
double bench(const Shape& shape, CUfunction frozen, int mode, cudaStream_t stream, Buffer& a,
             const Buffer& pool, std::size_t copies, Buffer& sa, Buffer& sb, Buffer& c) {
  const std::size_t stride = static_cast<std::size_t>(shape.n) * shape.k;
  std::size_t index = 0;
  CUdeviceptr pa = a.ptr(), pb = pool.ptr(), pc = c.ptr(), psa = sa.ptr(), psb = sb.ptr();
  int rows = 1;
  std::array<void*, 6> args{&pa, &pb, &pc, &psa, &psb, &rows};
  const auto launch = [&] {
    pb = pool.ptr() + (index++ % copies) * stride;
    const void* weights = reinterpret_cast<const void*>(pb);
    if (mode == 1)
      check(mirage_deepseek_v4_fp8_gemv_m1(a.data, weights, c.data, sa.data, sb.data, shape.n,
                                           shape.k, stream), "twin");
    else if (mode == 2)
      check(mirage_deepseek_v4_fp8_gemv_m1_persistent(a.data, weights, c.data, sa.data, sb.data,
                                                      shape.n, shape.k, stream), "persistent");
    else
      check(cuLaunchKernel(frozen, static_cast<unsigned>(shape.n / 128), 1, 1, 128, 1, 1, 20608,
                           reinterpret_cast<CUstream>(stream), args.data(), nullptr), "frozen");
  };
  for (int i = 0; i < 20; ++i) launch();
  check(cudaStreamSynchronize(stream), "warmup");
  constexpr int launches = 200;
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < launches; ++i) launch();
  check(cudaStreamSynchronize(stream), "bench");
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
             .count() / launches;
}

}  // namespace

int main(int argc, char** argv) try {
  std::size_t cases = 60;
  bool timing = false;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (argument.rfind("--cases=", 0) == 0) cases = std::stoul(argument.substr(8));
    else if (argument == "--bench") timing = true;
    else throw std::runtime_error("usage: fp8_gemv_test [--cases=N] [--bench]");
  }
  check(cuInit(0), "cuInit");
  check(cudaSetDevice(0), "device");
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  const std::array<Shape, 7> shapes{{
      {"fused wq_a|wkv (shared_up, N=1536)", e::shared_up_cubin, 1536, 4096},
      {"wq_a (N=1024)", e::attention_wq_a_cubin, 1024, 4096},
      {"wkv (N=512)", e::attention_wkv_cubin, 512, 4096},
      {"wq_b local half (N=16384)", e::attention_wq_b_cubin, 16384, 1024},
      {"indexer wq_b (N=8192)", e::index_wq_b_cubin, 8192, 1024},
      {"shared w1|w3 (N=2048)", e::shared_up_cubin, 2048, 4096},
      {"shared down TP2 (N=4096)", e::shared_down_tp2_cubin, 4096, 1024},
  }};
  bool ok = true;
  {
    constexpr std::size_t max_n = 16384, max_k = 4096;
    Buffer a(max_k), b(max_n * max_k), sa(max_k / 128), sb(max_n / 128 * (max_k / 128));
    Buffer ref(max_n * 2), got(max_n * 2);
    Rng rng{0x5eedf8f8ULL};
    for (const auto& shape : shapes) {
      CUmodule module{};
      CUfunction frozen{};
      check(cuModuleLoadData(&module, shape.cubin), "load fp8_gemm cubin");
      check(cuModuleGetFunction(&frozen, module, "fp8_gemm_kernel__kernel"), "fp8_gemm entry");
      check(cuFuncSetAttribute(frozen, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 20608),
            "smem attribute");
      Tally finite{std::string(shape.name)}, special{std::string(shape.name) + " edge"};
      Tally persistent{std::string(shape.name) + " persistent"};
      for (std::size_t item = 0; item < cases; ++item)
        run_case(shape, frozen, rng, false, stream, a, b, sa, sb, ref, got, finite, persistent);
      for (std::size_t item = 0; item < cases / 4 + 1; ++item)
        run_case(shape, frozen, rng, true, stream, a, b, sa, sb, ref, got, special, persistent);
      finite.print();
      special.print();
      persistent.print();
      ok = ok && finite.mismatched == 0 && special.mismatched == 0 && persistent.mismatched == 0;
      if (timing) {
        const std::size_t bytes = static_cast<std::size_t>(shape.n) * shape.k;
        const std::size_t copies = std::max<std::size_t>(1, (256ULL << 20) / bytes);
        Buffer pool(bytes * copies);
        check(cudaMemsetAsync(pool.data, 0x11, pool.bytes, stream), "pool");
        std::printf("  bench us/launch warm(L2): AOT %.2f twin %.2f persistent %.2f | cold(%zu images): "
                    "AOT %.2f twin %.2f persistent %.2f\n",
                    bench(shape, frozen, 0, stream, a, b, 1, sa, sb, ref),
                    bench(shape, frozen, 1, stream, a, b, 1, sa, sb, got),
                    bench(shape, frozen, 2, stream, a, b, 1, sa, sb, got), copies,
                    bench(shape, frozen, 0, stream, a, pool, copies, sa, sb, ref),
                    bench(shape, frozen, 1, stream, a, pool, copies, sa, sb, got),
                    bench(shape, frozen, 2, stream, a, pool, copies, sa, sb, got));
      }
      check(cuModuleUnload(module), "unload");
    }
  }
  check(cudaStreamDestroy(stream), "stream");
  std::printf("V4 fp8_gemv_m1 bit-exact gate %s\n", ok ? "passed" : "FAILED");
  std::fflush(stdout);
  return ok ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "fp8_gemv_test: %s\n", error.what());
  return 2;
}
