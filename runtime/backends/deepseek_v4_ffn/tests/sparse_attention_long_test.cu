// Zero-tolerance gate for the device-length sparse Attention launch
// (mirage_deepseek_v4_sparse_attention_tp2_dynamic, src/sparse_attention.cu)
// against the admitted local-head TileLang cubin (sparse_attn_kernel__kernel,
// 128 threads, 51696 B shared memory, which loops over any topk in 16-index
// chunks). Lists up to 8320 entries: official long-context decode lists
// (window ring order + scored ratio-4 rows / consecutive ratio-128 rows),
// early-position lists with -1 window slots, random masks, masked chunk runs,
// duplicates and out-of-range indices, over the value mixes of
// sparse_attention_test (ordinary, wide, large, tiny, signed zeros, inf/NaN,
// peaky). Lists of <= 256 entries exercise the short twin reading its exact
// length from device memory. --bench prints the median
// microseconds per launch at 640 and 8320 entries (graph of 40 launches).
#ifndef MIRAGE_SPARSE_TEST_STANDALONE
#include "deepseek_v4_attention_sparse_tp2.hpp"
#endif

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v4_sparse_attention_tp2_long_prepare();
extern "C" unsigned long long mirage_deepseek_v4_sparse_attention_tp2_long_scratch(int);
extern "C" cudaError_t mirage_deepseek_v4_sparse_attention_tp2_dynamic(
    const void*, const void*, void*, const void*, const void*, int, const void*, int, void*,
    unsigned long long, cudaStream_t);

namespace {

constexpr int kHeads = 32, kDim = 512, kMaxTopk = 8320, kAotShared = 51696;
constexpr int kMaxKeys = 128 + 262144;  // ratio-4 rows of a p1048576 Package

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) {
    const char* text = nullptr;
    cuGetErrorString(status, &text);
    throw std::runtime_error(std::string(what) + ": " + (text ? text : "?"));
  }
}

struct Rng {
  std::uint64_t state;
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform() { return (next() >> 11) * 0x1.0p-53; }
  int below(int n) { return static_cast<int>(next() % static_cast<std::uint64_t>(n)); }
  double normal() {
    const double u = std::max(uniform(), 1e-300), v = uniform();
    return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
  }
};

std::uint16_t to_bf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<std::uint16_t>(bits >> 16);
}

enum Mix { ordinary, wide, large, tiny, zeros, specials, peaky, mix_count };
const char* mix_name(int mix) {
  static const char* names[] = {"ordinary", "wide", "large", "tiny", "zeros", "specials", "peaky"};
  return names[mix];
}
std::uint16_t sample(Rng& rng, int mix, double sigma) {
  switch (mix) {
    case wide: return to_bf16(static_cast<float>(rng.normal() * sigma * std::exp2(rng.below(9) - 4)));
    case large:
      if (rng.below(8) == 0) return to_bf16(static_cast<float>(rng.normal() * 1e30));
      if (rng.below(64) == 0) return to_bf16(static_cast<float>(rng.normal() * 3e38));
      return to_bf16(static_cast<float>(rng.normal() * sigma));
    case tiny: {
      const int r = rng.below(4);
      if (r == 0) return static_cast<std::uint16_t>(rng.below(0x80) | (rng.below(2) << 15));
      if (r == 1) return to_bf16(static_cast<float>(rng.normal() * 1e-37));
      return to_bf16(static_cast<float>(rng.normal() * sigma * 1e-3));
    }
    case zeros: {
      const int r = rng.below(4);
      if (r == 0) return 0x0000;
      if (r == 1) return 0x8000;
      return to_bf16(static_cast<float>(rng.normal() * sigma));
    }
    case specials: {
      const int r = rng.below(4096);
      if (r == 0) return 0x7f80;
      if (r == 1) return 0xff80;
      if (r == 2) return 0x7fc0;
      if (r == 3) return 0xffc1;
      return to_bf16(static_cast<float>(rng.normal() * sigma));
    }
    case peaky: return to_bf16(static_cast<float>(rng.normal() * sigma * (rng.below(16) == 0 ? 12.0 : 1.0)));
    default: return to_bf16(static_cast<float>(rng.normal() * sigma));
  }
}

int window_entry(int position, int i) {
  if (position == 0) return i == 0 ? 0 : -1;
  if (position < 127) return i <= position ? i : -1;
  const int start = position % 128;
  return i < 127 - start ? start + 1 + i : i - (127 - start);
}

enum Pattern {
  ratio4_decode, ratio128_decode, early_window, random_mask, masked_runs, duplicates,
  out_of_range, single_valid, pattern_count
};
const char* pattern_name(int pattern) {
  static const char* names[] = {"ratio4", "ratio128", "early_window", "random_mask",
                                "masked_runs", "duplicates", "out_of_range", "single_valid"};
  return names[pattern];
}

// Returns the list (its size is the topk) for a given n (KV rows).
std::vector<int> make_list(Rng& rng, int pattern, int n, int length) {
  std::vector<int> idx;
  const auto any_row = [&] { return rng.below(n); };
  switch (pattern) {
    case ratio4_decode: {
      // p with (p + 1) / 4 = count; k = min(512, count); length ignored.
      const int count = 129 + rng.below(std::min(262144, n - 128) - 128);
      const int position = 4 * count + rng.below(3);
      const int k = std::min(512, count);
      for (int i = 0; i < 128; ++i) idx.push_back(window_entry(position, i));
      std::vector<int> rows(static_cast<std::size_t>(count));
      std::iota(rows.begin(), rows.end(), 0);
      for (int i = 0; i < k; ++i) std::swap(rows[static_cast<std::size_t>(i)], rows[static_cast<std::size_t>(i + rng.below(count - i))]);
      for (int i = 0; i < k; ++i) idx.push_back(128 + rows[static_cast<std::size_t>(i)]);
      break;
    }
    case ratio128_decode: {
      const int count = 129 + rng.below(std::min(8192, n - 128) - 128);
      const int position = 128 * count + rng.below(128);
      for (int i = 0; i < 128; ++i) idx.push_back(window_entry(position, i));
      for (int i = 0; i < count; ++i) idx.push_back(128 + i);
      break;
    }
    case early_window: {
      const int position = rng.below(127);
      for (int i = 0; i < 128; ++i) idx.push_back(window_entry(position, i));
      while (static_cast<int>(idx.size()) < length) idx.push_back(128 + rng.below(n - 128));
      break;
    }
    case random_mask: {
      const double p = rng.uniform();
      for (int i = 0; i < length; ++i) idx.push_back(rng.uniform() < p ? -1 : any_row());
      break;
    }
    case masked_runs: {
      for (int i = 0; i < length; ++i) idx.push_back(any_row());
      const int chunks = (length + 15) / 16;
      for (int t = 0; t < chunks; ++t) {
        const int r = rng.below(5);
        const bool whole = r == 0 || (t == 0 && rng.below(3) == 0) ||
                           (t == chunks - 1 && rng.below(2) == 0);
        for (int j = 0; j < 16 && t * 16 + j < length; ++j)
          if (whole || (r == 1 && j < 8) || (r == 2 && j >= 8)) idx[static_cast<std::size_t>(t * 16 + j)] = -1;
      }
      break;
    }
    case duplicates: {
      const int row = any_row();
      for (int i = 0; i < length; ++i) idx.push_back(rng.below(3) ? row : (rng.below(2) ? -1 : any_row()));
      break;
    }
    case out_of_range: {
      const int bad[] = {n, n + 1, kMaxKeys + 7, -2, -100, -2147483647 - 1, 2147483647};
      for (int i = 0; i < length; ++i) {
        const int r = rng.below(6);
        idx.push_back(r == 0 ? bad[rng.below(7)] : r == 1 ? -1 : any_row());
      }
      break;
    }
    case single_valid: {
      idx.assign(static_cast<std::size_t>(length), -1);
      const int where = rng.below(3) == 0 ? length - 1 : rng.below(3) == 0 ? 0 : rng.below(length);
      idx[static_cast<std::size_t>(where)] = any_row();
      break;
    }
    default: break;
  }
  return idx;
}

struct Device {
  void *q{}, *kv{}, *sink{}, *idx{}, *ref{}, *got{}, *length{}, *scratch{};
  std::size_t scratch_bytes{};
  Device() {
    check(cudaMalloc(&q, kHeads * kDim * 2), "q");
    check(cudaMalloc(&kv, static_cast<std::size_t>(kMaxKeys) * kDim * 2), "kv");
    check(cudaMalloc(&sink, kHeads * 4), "sink");
    check(cudaMalloc(&idx, (kMaxTopk + 512) * 4), "idx");
    check(cudaMalloc(&ref, kHeads * kDim * 2), "ref");
    check(cudaMalloc(&got, kHeads * kDim * 2), "got");
    check(cudaMalloc(&length, 4), "length");
    scratch_bytes = mirage_deepseek_v4_sparse_attention_tp2_long_scratch(kMaxTopk);
    check(cudaMalloc(&scratch, scratch_bytes), "scratch");
  }
  ~Device() {
    for (void* p : {q, kv, sink, idx, ref, got, length, scratch}) cudaFree(p);
  }
};

struct Frozen {
  CUmodule module{};
  CUfunction function{};
  explicit Frozen(const std::vector<unsigned char>& image) {
    check(cuModuleLoadData(&module, image.data()), "load sparse_tp2 cubin");
    check(cuModuleGetFunction(&function, module, "sparse_attn_kernel__kernel"), "entry");
    check(cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kAotShared),
          "smem attribute");
  }
  ~Frozen() { cuModuleUnload(module); }
  void launch(const Device& d, void* out, int n, int topk, cudaStream_t stream) const {
    CUdeviceptr sink = reinterpret_cast<CUdeviceptr>(d.sink), kv = reinterpret_cast<CUdeviceptr>(d.kv),
                o = reinterpret_cast<CUdeviceptr>(out), q = reinterpret_cast<CUdeviceptr>(d.q),
                idx = reinterpret_cast<CUdeviceptr>(d.idx);
    int b = 1, m = 1;
    std::array<void*, 9> args{&sink, &kv, &o, &q, &idx, &b, &m, &n, &topk};
    check(cuLaunchKernel(function, 1, 1, 1, 128, 1, 1, kAotShared,
                         reinterpret_cast<CUstream>(stream), args.data(), nullptr),
          "frozen sparse launch");
  }
};

template <class T> void upload(void* dst, const std::vector<T>& host) {
  if (host.empty()) return;
  check(cudaMemcpy(dst, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  check(cudaDeviceSynchronize(), "upload sync");
}

struct Tally {
  std::size_t cases{}, failed{}, mismatched{};
};

bool run_case(const Frozen& frozen, const Device& d, std::vector<int> list, int n,
              cudaStream_t stream, Tally& tally, const char* label) {
  const int length = static_cast<int>(list.size());
  // Entries past the list length are junk that must never be read.
  list.resize(kMaxTopk + 512, 0x5a5a5a5a);
  upload(d.idx, list);
  upload(d.length, std::vector<int>{length});
  check(cudaMemsetAsync(d.ref, 0xa5, kHeads * kDim * 2, stream), "memset ref");
  check(cudaMemsetAsync(d.got, 0x5a, kHeads * kDim * 2, stream), "memset got");
  frozen.launch(d, d.ref, n, length, stream);
  check(mirage_deepseek_v4_sparse_attention_tp2_dynamic(d.sink, d.kv, d.got, d.q, d.idx, n,
                                                        d.length, kMaxTopk, d.scratch,
                                                        d.scratch_bytes, stream),
        "dynamic launch");
  check(cudaStreamSynchronize(stream), "case");
  std::vector<std::uint8_t> ref(kHeads * kDim * 2), got(kHeads * kDim * 2);
  check(cudaMemcpy(ref.data(), d.ref, ref.size(), cudaMemcpyDeviceToHost), "download ref");
  check(cudaMemcpy(got.data(), d.got, got.size(), cudaMemcpyDeviceToHost), "download got");
  std::size_t bad = 0, first = ref.size();
  for (std::size_t i = 0; i < ref.size(); ++i)
    if (ref[i] != got[i]) {
      ++bad;
      first = std::min(first, i);
    }
  ++tally.cases;
  tally.mismatched += bad;
  if (bad) {
    ++tally.failed;
    if (tally.failed <= 12) {
      const std::size_t e = first / 2;
      std::uint16_t r16, g16;
      std::memcpy(&r16, &ref[e * 2], 2);
      std::memcpy(&g16, &got[e * 2], 2);
      std::printf("  MISMATCH %s n=%d topk=%d: %zu bytes, first head %zu dim %zu ref=0x%04x got=0x%04x\n",
                  label, n, length, bad, e / kDim, e % kDim, r16, g16);
    }
  }
  return bad == 0;
}

std::vector<unsigned char> read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open " + path);
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

template <class Launch>
double bench(Launch launch, cudaStream_t stream, int launches) {
  constexpr int repeats = 15;
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
  for (int i = 0; i < launches; ++i) launch();
  check(cudaStreamEndCapture(stream, &graph), "end capture");
  check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  for (int i = 0; i < 2; ++i) check(cudaGraphLaunch(exec, stream), "warmup");
  std::vector<double> samples;
  for (int r = 0; r < repeats; ++r) {
    check(cudaEventRecord(start, stream), "record");
    check(cudaGraphLaunch(exec, stream), "graph");
    check(cudaEventRecord(stop, stream), "record");
    check(cudaEventSynchronize(stop), "sync");
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
    samples.push_back(ms * 1000.0 / launches);
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

}  // namespace

int main(int argc, char** argv) try {
  std::size_t rounds = 3;
  bool timing = false, only_bench = false;
  std::string cubin_path;
  if (const char* env = std::getenv("MIRAGE_V4_SPARSE_TP2_CUBIN")) cubin_path = env;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (argument.rfind("--rounds=", 0) == 0) rounds = std::stoul(argument.substr(9));
    else if (argument.rfind("--cubin=", 0) == 0) cubin_path = argument.substr(8);
    else if (argument == "--bench") timing = true;
    else if (argument == "--bench-only") timing = only_bench = true;
    else throw std::runtime_error("usage: sparse_attention_long_test [--rounds=N] [--bench | --bench-only] [--cubin=PATH]");
  }
  std::vector<unsigned char> image;
  if (!cubin_path.empty()) {
    image = read_file(cubin_path);
  } else {
#ifdef MIRAGE_SPARSE_TEST_STANDALONE
    throw std::runtime_error("standalone build needs --cubin=PATH");
#else
    namespace e = mirage::backends::deepseek_v4_ffn::embedded;
    image.assign(std::begin(e::attention_sparse_tp2_cubin), std::end(e::attention_sparse_tp2_cubin));
    std::printf("embedded admitted cubin sha256 %s\n", e::attention_sparse_tp2_cubin_sha256);
#endif
  }
  check(cuInit(0), "cuInit");
  check(cudaSetDevice(0), "device");
  check(cudaFree(nullptr), "context");
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  check(mirage_deepseek_v4_sparse_attention_tp2_long_prepare(), "prepare");
  Frozen frozen(image);
  Device d;
  bool ok = true;
  Rng rng{0x1095a7eULL};
  // KV rows: one random fill per value mix (the whole 256 MiB table only once).
  std::vector<std::uint16_t> kv(static_cast<std::size_t>(kMaxKeys) * kDim);
  if (!only_bench) {
    std::array<std::array<Tally, pattern_count>, mix_count> tallies{};
    for (std::size_t round = 0; round < rounds; ++round) {
      for (int mix = 0; mix < mix_count; ++mix) {
        const double sigma = mix == peaky ? 2.0 : 0.25 + rng.uniform() * 3.0;
        // Rows actually referenced: all of ratio-128's 8320, and a 1/16 slice
        // of ratio-4's (the rest keep the previous mix: still valid data).
        const std::size_t rows = round == 0 && mix == 0 ? kMaxKeys : 128 + 8192 + 16384;
        for (std::size_t i = 0; i < rows * kDim; ++i) kv[i] = sample(rng, mix, sigma);
        upload(d.kv, std::vector<std::uint16_t>(kv.begin(), kv.begin() + static_cast<std::ptrdiff_t>(rows * kDim)));
        std::vector<std::uint16_t> q(kHeads * kDim);
        for (auto& v : q) v = sample(rng, mix, sigma);
        upload(d.q, q);
        std::vector<float> sink(kHeads);
        for (auto& s : sink) s = static_cast<float>(rng.normal() * (mix == wide ? 30.0 : 2.0));
        if (mix == specials) {
          const float edge[] = {INFINITY, -INFINITY, NAN, 0.0F, -0.0F, 1e30F, -1e30F, 88.0F, -104.0F};
          for (int i = 0; i < 6; ++i) sink[static_cast<std::size_t>(rng.below(kHeads))] = edge[rng.below(9)];
        }
        upload(d.sink, sink);
        for (int pattern = 0; pattern < pattern_count; ++pattern) {
          for (int rep = 0; rep < 2; ++rep) {
            const bool short_list = rep == 1 && pattern >= early_window;
            const int length = short_list ? 1 + rng.below(256)
                                          : 257 + rng.below(rng.below(4) ? 640 - 256 : kMaxTopk - 256);
            const int n = pattern == ratio128_decode ? 128 + 8192 :
                          pattern == ratio4_decode ? 128 + 16384 :
                          rng.below(2) ? 128 + 8192 : 1152;
            const auto list = make_list(rng, pattern, n, length);
            char label[96];
            std::snprintf(label, sizeof(label), "%s/%s", mix_name(mix), pattern_name(pattern));
            ok = run_case(frozen, d, list, n, stream, tallies[static_cast<std::size_t>(mix)][static_cast<std::size_t>(pattern)], label) && ok;
          }
        }
      }
    }
    std::size_t cases = 0, failed = 0, mismatched = 0;
    for (int mix = 0; mix < mix_count; ++mix)
      for (int pattern = 0; pattern < pattern_count; ++pattern) {
        const Tally& t = tallies[static_cast<std::size_t>(mix)][static_cast<std::size_t>(pattern)];
        cases += t.cases;
        failed += t.failed;
        mismatched += t.mismatched;
        if (t.failed)
          std::printf("%-9s %-13s cases=%zu failed=%zu mismatched_bytes=%zu\n", mix_name(mix),
                      pattern_name(pattern), t.cases, t.failed, t.mismatched);
      }
    std::printf("dynamic launch: cases=%zu failed=%zu mismatched_bytes=%zu\n", cases, failed, mismatched);
  }
  if (timing) {
    struct Shape {
      const char* name;
      int pattern, length, n, position;
    };
    const Shape shapes[] = {
        {"ratio4 1M topk 640", ratio4_decode, 640, 128 + 262144, 1048575},
        {"ratio4 128K topk 640", ratio4_decode, 640, 128 + 32768, 131071},
        {"ratio128 1M topk 8320", ratio128_decode, 8320, 128 + 8192, 1048575},
        {"ratio128 128K topk 1152", ratio128_decode, 1152, 128 + 1024, 131071},
        {"ratio128 32K topk 384", ratio128_decode, 384, 128 + 256, 32767},
        {"short topk 192 (guarded twin)", early_window, 192, 1152, 100},
    };
    std::vector<std::uint16_t> fill(static_cast<std::size_t>(kMaxKeys) * kDim);
    for (auto& v : fill) v = sample(rng, ordinary, 1.0);
    upload(d.kv, fill);
    std::printf("%-32s %10s %10s\n", "bench (median us/launch, graph)", "AOT", "dynamic");
    for (const Shape& s : shapes) {
      std::vector<int> list;
      for (int i = 0; i < 128; ++i) list.push_back(window_entry(s.position, i));
      if (s.pattern == ratio128_decode) {
        for (int i = 0; i < s.length - 128; ++i) list.push_back(128 + i);
      } else if (s.pattern == ratio4_decode) {
        const int count = (s.position + 1) / 4;
        for (int i = 0; i < s.length - 128; ++i) list.push_back(128 + static_cast<int>((static_cast<long long>(i) * 2654435761LL) % count));
      } else {
        while (static_cast<int>(list.size()) < s.length) list.push_back(128 + rng.below(1024));
      }
      Tally scratch;
      const bool pass = run_case(frozen, d, list, s.n, stream, scratch, s.name);
      ok = ok && pass;
      const int launches = s.length > 4096 ? 8 : 40;
      const double aot = bench([&] { frozen.launch(d, d.ref, s.n, s.length, stream); }, stream, launches);
      const double dyn = bench([&] {
        check(mirage_deepseek_v4_sparse_attention_tp2_dynamic(d.sink, d.kv, d.got, d.q, d.idx, s.n,
                                                              d.length, kMaxTopk, d.scratch,
                                                              d.scratch_bytes, stream), "dynamic");
      }, stream, launches);
      std::printf("%-32s %10.2f %10.2f%s\n", s.name, aot, dyn, pass ? "" : "  MISMATCH");
    }
  }
  check(cudaStreamDestroy(stream), "stream");
  std::printf("V4 sparse_tp2 dynamic/long bit-exact gate %s\n", ok ? "passed" : "FAILED");
  std::fflush(stdout);
  return ok ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "sparse_attention_long_test: %s\n", error.what());
  return 2;
}
