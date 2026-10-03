// Zero-tolerance gate for mirage_deepseek_v4_sparse_attention_tp2
// (src/sparse_attention.cu) against the admitted local-head TileLang sparse
// Attention cubin (sparse_attn_kernel__kernel, 128 threads, 51696 B shared
// memory, grid 1 for b = m = 1). Every output byte must match over random
// index sets (window/compressed masks of all 256 positions, random masks,
// masked chunk runs at the start, middle and end, all masked, single valid
// index, duplicates, out-of-range indices) and value mixes (ordinary, large,
// tiny, signed zeros, inf/NaN). --bench prints median microseconds per launch
// for the realistic shapes; --cubin=PATH (or MIRAGE_V4_SPARSE_TP2_CUBIN)
// replaces the embedded admitted image.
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
#include <stdexcept>
#include <string>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v4_sparse_attention_tp2(const void*, const void*, void*,
                                                               const void*, const void*, int, int,
                                                               cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_sparse_attention_tp2_prepare();
extern "C" cudaError_t mirage_deepseek_v4_sparse_attention_tp2_c4(const void*, const void*,
                                                                  void*, const void*, const void*,
                                                                  int, int, cudaStream_t);

namespace {

constexpr int kHeads = 32, kDim = 512, kMaxKeys = 1152, kMaxTopk = 256;
constexpr int kAotShared = 51696;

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

// Value mixes for q / kv / sink.
enum Mix { ordinary, wide, large, tiny, zeros, specials, peaky, mix_count };
const char* mix_name(int mix) {
  static const char* names[] = {"ordinary", "wide", "large", "tiny", "zeros", "specials", "peaky"};
  return names[mix];
}
std::uint16_t sample(Rng& rng, int mix, double sigma) {
  switch (mix) {
    case wide: return to_bf16(static_cast<float>(rng.normal() * sigma * std::exp2(rng.below(9) - 4)));
    case large: {
      if (rng.below(8) == 0) return to_bf16(static_cast<float>(rng.normal() * 1e30));
      if (rng.below(64) == 0) return to_bf16(static_cast<float>(rng.normal() * 3e38));
      return to_bf16(static_cast<float>(rng.normal() * sigma));
    }
    case tiny: {
      const int r = rng.below(4);
      if (r == 0) return static_cast<std::uint16_t>(rng.below(0x80) | (rng.below(2) << 15));  // subnormal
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
      const int r = rng.below(512);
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

struct Device {
  void* q{};
  void* kv{};
  void* sink{};
  void* idx{};
  void* ref{};
  void* got{};
  Device() {
    check(cudaMalloc(&q, kHeads * kDim * 2), "q");
    check(cudaMalloc(&kv, static_cast<std::size_t>(kMaxKeys) * kDim * 2), "kv");
    check(cudaMalloc(&sink, kHeads * 4), "sink");
    check(cudaMalloc(&idx, 4096 * 4), "idx");
    check(cudaMalloc(&ref, kHeads * kDim * 2), "ref");
    check(cudaMalloc(&got, kHeads * kDim * 2), "got");
  }
  ~Device() {
    for (void* p : {q, kv, sink, idx, ref, got}) cudaFree(p);
  }
};

struct Data {
  std::vector<std::uint16_t> q, kv;
  std::vector<float> sink;
  int mix{};
};

Data make_data(Rng& rng, int mix) {
  Data data;
  data.mix = mix;
  const double sigma = mix == peaky ? 2.0 : 0.25 + rng.uniform() * 3.0;
  data.q.resize(kHeads * kDim);
  data.kv.resize(static_cast<std::size_t>(kMaxKeys) * kDim);
  for (auto& v : data.q) v = sample(rng, mix, sigma);
  for (auto& v : data.kv) v = sample(rng, mix == specials && rng.below(2) ? ordinary : mix, sigma);
  data.sink.resize(kHeads);
  for (auto& s : data.sink) s = static_cast<float>(rng.normal() * (mix == wide ? 30.0 : 2.0));
  if (mix == specials) {
    const float edge[] = {INFINITY, -INFINITY, NAN, 0.0F, -0.0F, 1e30F, -1e30F, 88.0F, -104.0F};
    for (int i = 0; i < 6; ++i) data.sink[rng.below(kHeads)] = edge[rng.below(9)];
  }
  if (mix == large) data.sink[rng.below(kHeads)] = 1e30F;
  return data;
}

// Index sets. Window part: 128 slots, slot i valid (value i) iff i <= position;
// compressed part: rows 128.. valid for the first count entries, else -1.
enum Pattern {
  window_positions, scored_positions, all_valid, random_mask, all_masked, single_valid,
  duplicates, out_of_range, masked_runs, pattern_count
};
const char* pattern_name(int pattern) {
  static const char* names[] = {"window", "scored", "all_valid", "random_mask", "all_masked",
                                "single_valid", "duplicates", "out_of_range", "masked_runs"};
  return names[pattern];
}

std::vector<int> make_indices(Rng& rng, int pattern, int topk, int n) {
  std::vector<int> idx(static_cast<std::size_t>(std::max(topk, 0)), -1);
  const auto any_row = [&] { return n > 0 ? rng.below(n) : -1; };
  switch (pattern) {
    case window_positions:
    case scored_positions: {
      const int position = rng.below(256);
      for (int i = 0; i < topk; ++i) {
        if (i < 128) idx[i] = i <= position ? i : -1;
      }
      const int compressed = std::max(0, topk - 128);
      const int ratio = compressed > 8 ? 4 : 128;
      const int count = std::min(compressed, (position + 1) / ratio);
      for (int c = 0; c < compressed; ++c) {
        if (c >= count) continue;
        if (pattern == window_positions) idx[128 + c] = std::min(128 + c, std::max(n - 1, 0));
        else idx[128 + c] = std::max(0, std::min(n - 1, 128 + rng.below(std::max(count, 1))));
      }
      break;
    }
    case all_valid:
      for (auto& v : idx) v = any_row();
      break;
    case random_mask: {
      const double p = rng.uniform();
      for (auto& v : idx) v = rng.uniform() < p ? -1 : any_row();
      break;
    }
    case all_masked:
      break;
    case single_valid: {
      if (topk > 0) {
        const int where = rng.below(3) == 0 ? topk - 1 : rng.below(3) == 0 ? 0 : rng.below(topk);
        idx[where] = any_row();
      }
      break;
    }
    case duplicates: {
      const int row = any_row();
      for (auto& v : idx) v = rng.below(3) ? row : (rng.below(2) ? -1 : any_row());
      break;
    }
    case out_of_range: {
      const int bad[] = {n, n + 1, kMaxKeys + 7, -2, -100, -2147483647 - 1, 2147483647};
      for (auto& v : idx) {
        const int r = rng.below(4);
        v = r == 0 ? bad[rng.below(7)] : r == 1 ? -1 : any_row();
      }
      break;
    }
    case masked_runs: {
      for (auto& v : idx) v = any_row();
      const int chunks = (topk + 15) / 16;
      for (int t = 0; t < chunks; ++t) {
        const int r = rng.below(4);
        const bool whole = r == 0 || (t == 0 && rng.below(3) == 0) ||
                           (t == chunks - 1 && rng.below(2) == 0);
        for (int j = 0; j < 16 && t * 16 + j < topk; ++j)
          if (whole || (r == 1 && j < 8) || (r == 2 && j >= 8)) idx[t * 16 + j] = -1;
      }
      break;
    }
    default: break;
  }
  return idx;
}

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

using Twin = cudaError_t (*)(const void*, const void*, void*, const void*, const void*, int, int,
                             cudaStream_t);

struct Tally {
  std::size_t cases{}, failed{}, bytes{}, mismatched{};
};

// Uploads with a device sync: pageable copies may still be in flight when
// cudaMemcpy returns and the test stream is non-blocking.
template <class T> void upload(void* dst, const std::vector<T>& host) {
  if (host.empty()) return;
  check(cudaMemcpy(dst, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  check(cudaDeviceSynchronize(), "upload sync");
}

bool run_case(const Frozen& frozen, Twin twin, const Device& d, const std::vector<int>& idx,
              int n, int topk, cudaStream_t stream, Tally& tally, const char* label) {
  std::vector<int> padded = idx;
  padded.resize(4096, 0x5a5a5a5a);  // bytes past topk must never be read as indices
  upload(d.idx, padded);
  check(cudaMemsetAsync(d.ref, 0xa5, kHeads * kDim * 2, stream), "memset ref");
  check(cudaMemsetAsync(d.got, 0x5a, kHeads * kDim * 2, stream), "memset got");
  frozen.launch(d, d.ref, n, topk, stream);
  check(twin(d.sink, d.kv, d.got, d.q, d.idx, n, topk, stream), "twin launch");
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
  tally.bytes += ref.size();
  tally.mismatched += bad;
  if (bad) {
    ++tally.failed;
    if (tally.failed <= 12) {
      const std::size_t e = first / 2;
      std::uint16_t r16, g16;
      std::memcpy(&r16, &ref[e * 2], 2);
      std::memcpy(&g16, &got[e * 2], 2);
      std::printf("  MISMATCH %s n=%d topk=%d: %zu bytes, first head %zu dim %zu ref=0x%04x twin=0x%04x\n",
                  label, n, topk, bad, e / kDim, e % kDim, r16, g16);
    }
  }
  return bad == 0;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Median over repeats of the mean per-launch time of a captured graph of
// `launches` back-to-back launches.
template <class Launch>
double bench(Launch launch, cudaStream_t stream) {
  constexpr int launches = 40, repeats = 25;
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
  for (int i = 0; i < launches; ++i) launch();
  check(cudaStreamEndCapture(stream, &graph), "end capture");
  check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  for (int i = 0; i < 3; ++i) check(cudaGraphLaunch(exec, stream), "warmup");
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
  return median(samples);
}

std::vector<unsigned char> read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open " + path);
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

}  // namespace

int main(int argc, char** argv) try {
  std::size_t rounds = 24;
  bool timing = false, only_bench = false;
  std::string cubin_path;
  if (const char* env = std::getenv("MIRAGE_V4_SPARSE_TP2_CUBIN")) cubin_path = env;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (argument.rfind("--rounds=", 0) == 0) rounds = std::stoul(argument.substr(9));
    else if (argument.rfind("--cubin=", 0) == 0) cubin_path = argument.substr(8);
    else if (argument == "--bench") timing = true;
    else if (argument == "--bench-only") timing = only_bench = true;
    else throw std::runtime_error("usage: sparse_attention_test [--rounds=N] [--bench | --bench-only] [--cubin=PATH]");
  }
  std::vector<unsigned char> image;
  if (!cubin_path.empty()) {
    image = read_file(cubin_path);
    std::printf("cubin %s (%zu bytes)\n", cubin_path.c_str(), image.size());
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
  check(mirage_deepseek_v4_sparse_attention_tp2_prepare(), "twin prepare");
  Frozen frozen(image);
  Device d;
  const std::array<std::pair<const char*, Twin>, 2> twins{
      {{"cluster8", mirage_deepseek_v4_sparse_attention_tp2},
       {"cluster4", mirage_deepseek_v4_sparse_attention_tp2_c4}}};
  bool ok = true;

  // topk above the twin's limit must be refused (the caller keeps the cubin).
  if (mirage_deepseek_v4_sparse_attention_tp2(d.sink, d.kv, d.got, d.q, d.idx, 1152, kMaxTopk + 1,
                                              stream) != cudaErrorInvalidValue) {
    std::printf("topk %d was not refused\n", kMaxTopk + 1);
    ok = false;
  }
  cudaGetLastError();

  if (!only_bench) {
    const int topks[] = {0, 1, 2, 7, 15, 16, 17, 31, 32, 48, 64, 100, 127, 128, 129, 130, 131,
                         132, 144, 160, 176, 191, 192, 193, 200, 224, 240, 255, 256};
    const int ns[] = {1, 16, 128, 160, 1152};
    Rng rng{0x5eed5a7eULL};
    std::array<std::array<Tally, pattern_count>, mix_count> tallies{};
    std::array<Tally, 2> per_twin{};
    for (std::size_t round = 0; round < rounds; ++round) {
      for (int mix = 0; mix < mix_count; ++mix) {
        Data data = make_data(rng, mix);
        upload(d.q, data.q);
        upload(d.kv, data.kv);
        upload(d.sink, data.sink);
        for (int pattern = 0; pattern < pattern_count; ++pattern) {
          for (int rep = 0; rep < 2; ++rep) {
            // Realistic shapes first, then random ones.
            int n, topk;
            const int pick = rng.below(8);
            if (pick == 0) n = 128, topk = 128;
            else if (pick == 1) n = 160, topk = 128 + 1 + rng.below(2);
            else if (pick == 2) n = 1152, topk = 128 + 4 * (1 + rng.below(16));
            else if (pick == 3) n = 1152, topk = 192;
            else n = ns[rng.below(5)], topk = topks[rng.below(static_cast<int>(std::size(topks)))];
            const auto idx = make_indices(rng, pattern, topk, n);
            char label[96];
            std::snprintf(label, sizeof(label), "%s/%s", mix_name(mix), pattern_name(pattern));
            for (int which = 0; which < 2; ++which) {
              Tally scratch;
              const bool pass = run_case(frozen, twins[which].second, d, idx, n, topk, stream,
                                         which == 0 ? tallies[mix][pattern] : scratch,
                                         label);
              per_twin[which].cases++;
              per_twin[which].failed += !pass;
              ok = ok && pass;
            }
          }
        }
      }
    }
    std::size_t cases = 0, failed = 0, mismatched = 0;
    for (int mix = 0; mix < mix_count; ++mix)
      for (int pattern = 0; pattern < pattern_count; ++pattern) {
        const Tally& t = tallies[mix][pattern];
        cases += t.cases;
        failed += t.failed;
        mismatched += t.mismatched;
        if (t.failed)
          std::printf("%-9s %-13s cases=%zu failed=%zu mismatched_bytes=%zu\n", mix_name(mix),
                      pattern_name(pattern), t.cases, t.failed, t.mismatched);
      }
    std::printf("cluster8: cases=%zu failed=%zu mismatched_bytes=%zu (%zu bytes compared)\n", cases,
                failed, mismatched, cases * kHeads * kDim * 2);
    std::printf("cluster4: cases=%zu failed=%zu\n", per_twin[1].cases, per_twin[1].failed);
  }

  if (timing) {
    struct Shape {
      const char* name;
      int n, topk, position, compressed_ratio;
    };
    const Shape shapes[] = {
        {"ratio4 p256 topk192 all valid (p255)", 1152, 192, 255, 4},
        {"ratio4 p256 topk192 position 130", 1152, 192, 130, 4},
        {"ratio4 p256 topk192 position 5", 1152, 192, 5, 4},
        {"ratio4 p16 topk132 position 15", 1152, 132, 15, 4},
        {"ratio128 p256 topk130 all valid (p255)", 160, 130, 255, 128},
        {"ratio128 p256 topk130 position 5", 160, 130, 5, 128},
        {"window topk128 all valid", 128, 128, 255, 0},
        {"window topk128 position 5", 128, 128, 5, 0},
    };
    Rng rng{0xbe7cULL};
    Data data = make_data(rng, ordinary);
    upload(d.q, data.q);
    upload(d.kv, data.kv);
    upload(d.sink, data.sink);
    std::printf("%-42s %10s %10s %10s\n", "bench (median us/launch, graph)", "AOT", "cluster8",
                "cluster4");
    for (const Shape& s : shapes) {
      std::vector<int> idx(s.topk, -1);
      for (int i = 0; i < 128 && i < s.topk; ++i) idx[i] = i <= s.position ? i : -1;
      const int compressed = s.topk - 128;
      const int count = s.compressed_ratio ? std::min(compressed, (s.position + 1) / s.compressed_ratio) : 0;
      for (int c = 0; c < count; ++c) idx[128 + c] = 128 + (c * 7) % std::max(1, s.n - 128);
      upload(d.idx, idx);
      Tally scratch;
      const bool pass8 = run_case(frozen, twins[0].second, d, idx, s.n, s.topk, stream, scratch, s.name);
      const bool pass4 = run_case(frozen, twins[1].second, d, idx, s.n, s.topk, stream, scratch, s.name);
      ok = ok && pass8 && pass4;
      const double aot = bench([&] { frozen.launch(d, d.ref, s.n, s.topk, stream); }, stream);
      const double c8 = bench([&] {
        check(mirage_deepseek_v4_sparse_attention_tp2(d.sink, d.kv, d.got, d.q, d.idx, s.n, s.topk, stream), "twin");
      }, stream);
      const double c4 = bench([&] {
        check(mirage_deepseek_v4_sparse_attention_tp2_c4(d.sink, d.kv, d.got, d.q, d.idx, s.n, s.topk, stream), "twin4");
      }, stream);
      std::printf("%-42s %10.2f %10.2f %10.2f%s\n", s.name, aot, c8, c4, pass8 && pass4 ? "" : "  MISMATCH");
    }
  }
  check(cudaStreamDestroy(stream), "stream");
  std::printf("V4 sparse_tp2 twin bit-exact gate %s\n", ok ? "passed" : "FAILED");
  std::fflush(stdout);
  return ok ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "sparse_attention_test: %s\n", error.what());
  return 2;
}
