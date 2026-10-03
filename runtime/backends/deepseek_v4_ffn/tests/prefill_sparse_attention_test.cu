// Zero-tolerance gate for the M-query sparse Attention twin
// (src/prefill_sparse_attention.cu) against the admitted local-head TileLang
// sparse Attention cubin (sparse_attn_kernel__kernel, 128 threads, 51696 B
// shared memory) launched at grid (M, 1): every output byte of every query
// must match, over index lists (all valid, leading valid then -1, holes,
// masked chunk runs at the start/middle/end, all masked, out-of-range and
// other negative indices, duplicates, prefill window/compressed shapes) and
// value mixes (ordinary, wide, large, tiny, signed zeros, inf/NaN), for all
// four schedules (v1, v2, v3, v4). Ragged cases give every query its own list
// length (query_topk) and compare each query with the cubin launched alone on
// that query at grid (1, 1) with its own topk - the decode launch. The
// three-base prefill addressing is checked against the flat addressing on the
// same rows split into ring / chunk / compressed buffers. --bench (after the
// gate; --bench-only skips it) prints microseconds per launch of v3 (the old
// default) and v4 for realistic prefill lists: M = 2048/4096/8192, L = 128,
// 640 (ratio 4, 8K- and 32K-row compressed pools) and 1152 (ratio 128).
//
// Standalone: nvcc -O3 -std=c++20 -arch=sm_121 -I../src prefill_sparse_attention_test.cu
//   ../src/prefill_sparse_attention.cu -lcuda; run with the cubin path as the
//   first argument (or MIRAGE_V4_SPARSE_TP2_CUBIN).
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

extern "C" cudaError_t mirage_deepseek_v4_prefill_sparse_attention(
    const void* sink, const void* kv_ring, const void* kv_chunk, const void* kv_compressed,
    int chunk_rows, void* out, const void* q, const void* idxs, int width, int topk,
    const int* query_topk, int rows, cudaStream_t stream);
extern "C" cudaError_t mirage_deepseek_v4_prefill_sparse_attention_flat(
    const void* sink, const void* kv, int n, void* out, const void* q, const void* idxs, int topk,
    const int* query_topk, int rows, cudaStream_t stream);
extern "C" cudaError_t mirage_deepseek_v4_prefill_sparse_attention_prepare();
extern "C" void mirage_deepseek_v4_prefill_sparse_attention_variant(int value);

namespace {

constexpr int kHeads = 32, kDim = 512;
constexpr int kAotShared = 51696;
constexpr int kVariants = 4;  // v1 .. v4
constexpr std::size_t kQueryElems = static_cast<std::size_t>(kHeads) * kDim;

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
    case large: {
      if (rng.below(8) == 0) return to_bf16(static_cast<float>(rng.normal() * 1e30));
      if (rng.below(64) == 0) return to_bf16(static_cast<float>(rng.normal() * 3e38));
      return to_bf16(static_cast<float>(rng.normal() * sigma));
    }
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

// Index lists of one query.
enum Pattern {
  prefill_window, prefill_ratio4, all_valid, leading_valid, holes, masked_runs, trailing_masked,
  middle_masked, leading_masked, all_masked, out_of_range, duplicates, pattern_count
};
const char* pattern_name(int p) {
  static const char* names[] = {"prefill_window", "prefill_ratio4", "all_valid", "leading_valid",
                                "holes", "masked_runs", "trailing_masked", "middle_masked",
                                "leading_masked", "all_masked", "out_of_range", "duplicates"};
  return names[p];
}

std::vector<int> make_list(Rng& rng, int pattern, int topk, int n) {
  std::vector<int> idx(static_cast<std::size_t>(topk), -1);
  const auto any_row = [&] { return rng.below(n); };
  const int chunks = (topk + 15) / 16;
  switch (pattern) {
    case prefill_window:
    case prefill_ratio4: {
      // Window part (128 entries, chronological, -1 past the query position),
      // then compressed rows (score order for ratio 4, else in order), -1 tail.
      const int position = rng.below(4096);
      const int window = std::min(topk, 128);
      const int first = position > 127 ? position - 127 : 0;
      for (int i = 0; i < window; ++i)
        idx[i] = first + i <= position ? (first + i) % std::min(n, 128) : -1;
      const int compressed = topk - window;
      const int visible = std::min(compressed, (position + 1) / (pattern == prefill_ratio4 ? 4 : 128));
      for (int c = 0; c < visible; ++c)
        idx[window + c] = pattern == prefill_ratio4 ? 128 + rng.below(std::max(n - 128, 1)) :
                                                      std::min(128 + c, n - 1);
      break;
    }
    case all_valid:
      for (auto& v : idx) v = any_row();
      break;
    case leading_valid: {
      const int count = 1 + rng.below(topk);
      for (int i = 0; i < count; ++i) idx[i] = any_row();
      break;
    }
    case holes: {
      const double p = 0.1 + 0.8 * rng.uniform();
      for (auto& v : idx) v = rng.uniform() < p ? -1 : any_row();
      idx[0] = any_row();
      break;
    }
    case masked_runs: {
      for (auto& v : idx) v = any_row();
      for (int t = 0; t < chunks; ++t) {
        const int r = rng.below(4);
        const bool whole = r == 0 || (t == 0 && rng.below(3) == 0) ||
                           (t == chunks - 1 && rng.below(2) == 0);
        for (int j = 0; j < 16 && t * 16 + j < topk; ++j)
          if (whole || (r == 1 && j < 8) || (r == 2 && j >= 8)) idx[t * 16 + j] = -1;
      }
      break;
    }
    case trailing_masked: {
      const int live_chunks = 1 + rng.below(chunks);
      for (int i = 0; i < std::min(topk, live_chunks * 16); ++i) idx[i] = any_row();
      break;
    }
    case middle_masked: {
      for (auto& v : idx) v = any_row();
      for (int t = 1; t < chunks; ++t)
        if (rng.below(2))
          for (int j = 0; j < 16 && t * 16 + j < topk; ++j) idx[t * 16 + j] = -1;
      break;
    }
    case leading_masked: {
      for (auto& v : idx) v = any_row();
      const int dead = 1 + rng.below(std::max(chunks, 1));
      for (int i = 0; i < std::min(topk, dead * 16); ++i) idx[i] = -1;
      break;
    }
    case all_masked:
      break;
    case out_of_range: {
      const int bad[] = {n, n + 1, n + 12345, -2, -100, -2147483647 - 1, 2147483647};
      for (auto& v : idx) {
        const int r = rng.below(4);
        v = r == 0 ? bad[rng.below(7)] : r == 1 ? -1 : any_row();
      }
      break;
    }
    case duplicates: {
      const int row = any_row();
      for (auto& v : idx) v = rng.below(3) ? row : (rng.below(2) ? -1 : any_row());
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
  void launch(const void* sink_p, const void* kv_p, void* out_p, const void* q_p,
              const void* idx_p, int m, int n, int topk, cudaStream_t stream) const {
    CUdeviceptr sink = reinterpret_cast<CUdeviceptr>(sink_p), kv = reinterpret_cast<CUdeviceptr>(kv_p),
                o = reinterpret_cast<CUdeviceptr>(out_p), q = reinterpret_cast<CUdeviceptr>(q_p),
                idx = reinterpret_cast<CUdeviceptr>(idx_p);
    int b = 1;
    std::array<void*, 9> args{&sink, &kv, &o, &q, &idx, &b, &m, &n, &topk};
    check(cuLaunchKernel(function, static_cast<unsigned>(m), 1, 1, 128, 1, 1, kAotShared,
                         reinterpret_cast<CUstream>(stream), args.data(), nullptr),
          "frozen sparse launch");
  }
};

struct Buffer {
  void* p{};
  std::size_t bytes{};
  explicit Buffer(std::size_t n) : bytes(n) { check(cudaMalloc(&p, std::max<std::size_t>(n, 16)), "malloc"); }
  ~Buffer() { cudaFree(p); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

template <class T> void upload(void* dst, const std::vector<T>& host) {
  if (host.empty()) return;
  check(cudaMemcpy(dst, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  check(cudaDeviceSynchronize(), "upload sync");
}
std::vector<std::uint8_t> download(const void* src, std::size_t bytes) {
  std::vector<std::uint8_t> host(bytes);
  check(cudaMemcpy(host.data(), src, bytes, cudaMemcpyDeviceToHost), "download");
  return host;
}

struct Tally {
  std::size_t cases{}, failed{}, bytes{}, mismatched{};
};

std::size_t compare(const std::vector<std::uint8_t>& ref, const std::vector<std::uint8_t>& got,
                    const char* label, int m, int topk, Tally& tally,
                    const std::vector<int>* patterns) {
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
    if (tally.failed <= 16) {
      const std::size_t e = first / 2;
      const std::size_t query = e / kQueryElems, within = e % kQueryElems;
      std::uint16_t r16, g16;
      std::memcpy(&r16, &ref[e * 2], 2);
      std::memcpy(&g16, &got[e * 2], 2);
      std::printf("  MISMATCH %s M=%d topk=%d: %zu bytes, first query %zu (%s) head %zu dim %zu "
                  "ref=0x%04x got=0x%04x\n",
                  label, m, topk, bad, query,
                  patterns ? pattern_name((*patterns)[query]) : "-", within / kDim, within % kDim,
                  r16, g16);
    }
  }
  return bad;
}

// One gate case: M queries, their own lists, one value mix.
void run_case(const Frozen& frozen, Rng& rng, int m, int topk, int mix, bool ragged,
              cudaStream_t stream, Tally (&flat_tally)[kVariants], Tally (&split_tally)[kVariants]) {
  const int n = 4096;
  const double sigma = mix == peaky ? 2.0 : 0.25 + rng.uniform() * 3.0;
  std::vector<std::uint16_t> q(static_cast<std::size_t>(m) * kQueryElems), kv(static_cast<std::size_t>(n) * kDim);
  for (auto& v : q) v = sample(rng, mix, sigma);
  for (auto& v : kv) v = sample(rng, mix == specials && rng.below(2) ? ordinary : mix, sigma);
  std::vector<float> sink(kHeads);
  for (auto& s : sink) s = static_cast<float>(rng.normal() * (mix == wide ? 30.0 : 2.0));
  if (mix == specials) {
    const float edge[] = {INFINITY, -INFINITY, NAN, 0.0F, -0.0F, 1e30F, -1e30F, 88.0F, -104.0F};
    for (int i = 0; i < 6; ++i) sink[rng.below(kHeads)] = edge[rng.below(9)];
  }
  if (mix == large) sink[rng.below(kHeads)] = 1e30F;
  std::vector<int> idx(static_cast<std::size_t>(m) * topk), patterns(m);
  std::vector<int> split_idx(idx.size());
  for (int r = 0; r < m; ++r) {
    patterns[r] = (r + rng.below(pattern_count)) % pattern_count;
    const auto list = make_list(rng, patterns[r], topk, n);
    std::copy(list.begin(), list.end(), idx.begin() + static_cast<std::ptrdiff_t>(r) * topk);
  }
  // Split layout: ring = rows 0..127, chunk = rows 128..128+C-1, compressed =
  // the rest; indices >= n have no split equivalent, so they become -2 in both
  // runs of the split comparison (a zero row with a 0 seed either way).
  const int chunk_rows = 1000;
  for (std::size_t i = 0; i < idx.size(); ++i)
    split_idx[i] = idx[i] >= n ? -2 : idx[i];

  Buffer d_q(q.size() * 2), d_kv(kv.size() * 2), d_sink(kHeads * 4), d_idx(idx.size() * 4 + 64),
      d_split_idx(split_idx.size() * 4 + 64), d_ref(q.size() * 2), d_got(q.size() * 2),
      d_split_ref(q.size() * 2), d_split_got(q.size() * 2);
  Buffer d_ring(128 * kDim * 2), d_chunk(static_cast<std::size_t>(chunk_rows) * kDim * 2),
      d_comp(static_cast<std::size_t>(n - 128 - chunk_rows) * kDim * 2);
  upload(d_q.p, q);
  upload(d_kv.p, kv);
  upload(d_sink.p, sink);
  std::vector<int> padded = idx;
  padded.resize(idx.size() + 16, 0x5a5a5a5a);  // bytes past topk must never be read
  upload(d_idx.p, padded);
  std::vector<int> split_padded = split_idx;
  split_padded.resize(split_idx.size() + 16, 0x5a5a5a5a);
  upload(d_split_idx.p, split_padded);
  check(cudaMemcpy(d_ring.p, kv.data(), 128 * kDim * 2, cudaMemcpyHostToDevice), "ring");
  check(cudaMemcpy(d_chunk.p, kv.data() + 128 * kDim, static_cast<std::size_t>(chunk_rows) * kDim * 2,
                   cudaMemcpyHostToDevice), "chunk");
  check(cudaMemcpy(d_comp.p, kv.data() + static_cast<std::size_t>(128 + chunk_rows) * kDim,
                   static_cast<std::size_t>(n - 128 - chunk_rows) * kDim * 2, cudaMemcpyHostToDevice),
        "compressed");
  check(cudaDeviceSynchronize(), "uploads");
  const std::size_t out_bytes = q.size() * 2;
  check(cudaMemsetAsync(d_ref.p, 0xa5, out_bytes, stream), "memset");
  check(cudaMemsetAsync(d_got.p, 0x5a, out_bytes, stream), "memset");
  check(cudaMemsetAsync(d_split_ref.p, 0xa5, out_bytes, stream), "memset");
  check(cudaMemsetAsync(d_split_got.p, 0x3c, out_bytes, stream), "memset");
  // Ragged: query r processes the first lengths[r] entries (0 .. topk, biased
  // to decode-like 128 + count and chunk-boundary values).
  std::vector<int> lengths(m, topk);
  Buffer d_lengths(static_cast<std::size_t>(m) * 4);
  const int* qtopk = nullptr;
  if (ragged) {
    for (auto& l : lengths) {
      const int r = rng.below(8);
      l = r == 0 ? 0 : r == 1 ? topk : r == 2 ? 16 * rng.below(topk / 16 + 1) :
          r == 3 ? std::min(topk, 128 + rng.below(std::max(topk - 127, 1))) : rng.below(topk + 1);
    }
    upload(d_lengths.p, lengths);
    qtopk = static_cast<const int*>(d_lengths.p);
    for (int r = 0; r < m; ++r) {
      const std::size_t q_off = static_cast<std::size_t>(r) * kQueryElems * 2;
      frozen.launch(d_sink.p, d_kv.p, static_cast<char*>(d_ref.p) + q_off,
                    static_cast<const char*>(d_q.p) + q_off,
                    static_cast<const char*>(d_idx.p) + static_cast<std::size_t>(r) * topk * 4, 1, n,
                    lengths[r], stream);
    }
  } else {
    frozen.launch(d_sink.p, d_kv.p, d_ref.p, d_q.p, d_idx.p, m, n, topk, stream);
  }
  check(cudaStreamSynchronize(stream), "reference");
  const auto ref = download(d_ref.p, out_bytes);
  for (int v = 0; v < kVariants; ++v) {
    mirage_deepseek_v4_prefill_sparse_attention_variant(v + 1);
    check(cudaMemsetAsync(d_got.p, 0x5a, out_bytes, stream), "memset");
    check(cudaMemsetAsync(d_split_got.p, 0x3c, out_bytes, stream), "memset");
    check(mirage_deepseek_v4_prefill_sparse_attention_flat(d_sink.p, d_kv.p, n, d_got.p, d_q.p,
                                                            d_idx.p, topk, qtopk, m, stream),
          "flat twin");
    // Split comparison: the flat twin on the split indices vs the three-base twin.
    check(mirage_deepseek_v4_prefill_sparse_attention_flat(d_sink.p, d_kv.p, n, d_split_ref.p,
                                                            d_q.p, d_split_idx.p, topk, qtopk, m,
                                                            stream),
          "flat twin (split indices)");
    check(mirage_deepseek_v4_prefill_sparse_attention(d_sink.p, d_ring.p, d_chunk.p, d_comp.p,
                                                       chunk_rows, d_split_got.p, d_q.p,
                                                       d_split_idx.p, topk, topk, qtopk, m,
                                                       stream),
          "split twin");
    check(cudaStreamSynchronize(stream), "case");
    char label[64];
    std::snprintf(label, sizeof(label), "v%d %s%s", v + 1, mix_name(mix), ragged ? " ragged" : "");
    compare(ref, download(d_got.p, out_bytes), label, m, topk, flat_tally[v], &patterns);
    std::snprintf(label, sizeof(label), "v%d %s split%s", v + 1, mix_name(mix),
                  ragged ? " ragged" : "");
    compare(download(d_split_ref.p, out_bytes), download(d_split_got.p, out_bytes), label, m, topk,
            split_tally[v], &patterns);
  }
  mirage_deepseek_v4_prefill_sparse_attention_variant(0);
}

template <class Launch>
double time_us(Launch launch, cudaStream_t stream, int repeats) {
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  for (int i = 0; i < 2; ++i) launch();
  check(cudaStreamSynchronize(stream), "warmup");
  std::vector<float> samples;
  for (int r = 0; r < repeats; ++r) {
    check(cudaEventRecord(start, stream), "record");
    launch();
    check(cudaEventRecord(stop, stream), "record");
    check(cudaEventSynchronize(stop), "sync");
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
    samples.push_back(ms * 1000.0F);
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

// Realistic prefill lists, three-base addressing as in the prefill layer: M
// queries at positions p0 .. p0 + M - 1, window part (positions p - 127 .. p,
// oldest first: ring slot p % 128 before p0, chunk row after) and L - 128
// compressed rows: ratio 4 (L = 640) a top-512 subset of the (p + 1) / 4
// visible rows in score order (random here), ratio 128 (L = 1152) rows 0 ..
// 1023 in order. Every query gets length L (pool sizes of p0 = 32K / 128K).
void bench(const Frozen& frozen, cudaStream_t stream) {
  (void)frozen;
  Rng rng{0x5eed0bec5ULL};
  std::printf("bench (realistic lists, us per launch, median of 9; v3 = old default, v4 = new):\n");
  std::printf("  %6s %6s %8s %10s %10s %10s %8s %10s\n", "M", "L", "pool", "twin_v3", "twin_v4", "TFLOPS_v4",
              "speedup", "bytes_ok");
  struct Shape {
    int m, length, p0;
  };
  const Shape shapes[] = {{2048, 128, 0},     {2048, 640, 32768}, {2048, 1152, 131072}, {2048, 640, 131072},
                          {4096, 640, 32768}, {8192, 640, 32768}, {8192, 1152, 131072}};
  for (const Shape& shape : shapes) {
    const int m = shape.m, length = shape.length, p0 = shape.p0;
    const int ratio = length == 640 ? 4 : length == 1152 ? 128 : 0;
    const int pool = ratio ? (p0 + m) / ratio + 1 : 1;
    const int width = length;
    std::vector<std::uint16_t> q(static_cast<std::size_t>(m) * kQueryElems);
    for (auto& v : q) v = to_bf16(static_cast<float>(rng.normal()));
    std::vector<std::uint16_t> ring(128ULL * kDim), chunk(static_cast<std::size_t>(m) * kDim),
        comp(static_cast<std::size_t>(pool) * kDim);
    for (auto* rows : {&ring, &chunk, &comp})
      for (auto& v : *rows) v = to_bf16(static_cast<float>(rng.normal()));
    std::vector<float> sink(kHeads);
    for (auto& v : sink) v = static_cast<float>(rng.normal());
    std::vector<int> idx(static_cast<std::size_t>(m) * width, -1);
    for (int r = 0; r < m; ++r) {
      const int p = p0 + r;
      int* list = idx.data() + static_cast<std::size_t>(r) * width;
      for (int i = 0; i < 128; ++i) {
        const int position = p - 127 + i;
        list[i] = position < 0 ? -1 : position < p0 ? position % 128 : 128 + position - p0;
      }
      for (int c = 0; c < length - 128; ++c)
        list[128 + c] = 128 + m + (ratio == 128 ? c : rng.below(std::max((p + 1) / 4, 1)));
    }
    Buffer d_q(q.size() * 2), d_ring(ring.size() * 2), d_chunk(chunk.size() * 2), d_comp(comp.size() * 2),
        d_sink(kHeads * 4), d_idx(idx.size() * 4), d_a(q.size() * 2), d_b(q.size() * 2);
    upload(d_q.p, q);
    upload(d_ring.p, ring);
    upload(d_chunk.p, chunk);
    upload(d_comp.p, comp);
    upload(d_sink.p, sink);
    upload(d_idx.p, idx);
    double t[2]{};
    for (int v = 0; v < 2; ++v) {
      mirage_deepseek_v4_prefill_sparse_attention_variant(3 + v);
      void* out = v == 0 ? d_a.p : d_b.p;
      t[v] = time_us([&] {
        check(mirage_deepseek_v4_prefill_sparse_attention(d_sink.p, d_ring.p, d_chunk.p, d_comp.p, m, out, d_q.p,
                                                           d_idx.p, width, length, nullptr, m, stream),
              "twin");
      }, stream, 9);
    }
    mirage_deepseek_v4_prefill_sparse_attention_variant(0);
    check(cudaStreamSynchronize(stream), "bench");
    const bool same = download(d_a.p, d_a.bytes) == download(d_b.p, d_b.bytes);
    const double flops = static_cast<double>(m) * length * kHeads * kDim * 4.0;
    std::printf("  %6d %6d %8d %10.1f %10.1f %10.1f %7.2fx %10s\n", m, length, pool, t[0], t[1],
                flops / (t[1] * 1e-6) / 1e12, t[0] / t[1], same ? "yes" : "NO");
    std::fflush(stdout);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string path;
    bool run_bench = false, quick = false, bench_only = false;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--bench") run_bench = true;
      else if (arg == "--quick") quick = true;
      else if (arg == "--bench-only") run_bench = bench_only = true;
      else path = arg;
    }
    if (path.empty() && std::getenv("MIRAGE_V4_SPARSE_TP2_CUBIN"))
      path = std::getenv("MIRAGE_V4_SPARSE_TP2_CUBIN");
    if (path.empty()) {
      std::fprintf(stderr, "usage: %s SPARSE_TP2_CUBIN [--bench] [--quick]\n", argv[0]);
      return 2;
    }
    std::ifstream file(path, std::ios::binary);
    const std::vector<unsigned char> image((std::istreambuf_iterator<char>(file)),
                                           std::istreambuf_iterator<char>());
    if (image.empty()) throw std::runtime_error("cannot read " + path);
    check(cudaSetDevice(0), "device");
    check(cudaFree(nullptr), "context");
    check(mirage_deepseek_v4_prefill_sparse_attention_prepare(), "prepare");
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const Frozen frozen(image);
    Rng rng{0x20260929ULL};
    Tally flat[kVariants], split[kVariants];
    const int ms[] = {1, 7, 128, 512};
    const int topks[] = {16, 100, 128, 144, 640, 2176};
    for (int m : ms)
      for (int topk : topks) {
        if (bench_only || (quick && (m > 128 || topk > 640))) continue;
        for (int mix = 0; mix < mix_count; ++mix) {
          if (m >= 512 && topk >= 2176 && mix != ordinary && mix != specials) continue;
          run_case(frozen, rng, m, topk, mix, false, stream, flat, split);
          if (m <= 128 || mix == ordinary || mix == specials)
            run_case(frozen, rng, m, topk, mix, true, stream, flat, split);
        }
        std::printf("M=%d topk=%d: failed/cases v1 %zu/%zu split %zu/%zu; v2 %zu/%zu split "
                    "%zu/%zu; v3 %zu/%zu split %zu/%zu; v4 %zu/%zu split %zu/%zu\n",
                    m, topk, flat[0].failed, flat[0].cases, split[0].failed, split[0].cases,
                    flat[1].failed, flat[1].cases, split[1].failed, split[1].cases,
                    flat[2].failed, flat[2].cases, split[2].failed, split[2].cases,
                    flat[3].failed, flat[3].cases, split[3].failed, split[3].cases);
        std::fflush(stdout);
      }
    for (int v = 0; v < kVariants; ++v)
      std::printf("gate v%d: flat %zu cases, %zu failed, %zu of %zu bytes mismatched; split %zu "
                  "cases, %zu failed, %zu bytes mismatched\n",
                  v + 1, flat[v].cases, flat[v].failed, flat[v].mismatched, flat[v].bytes,
                  split[v].cases, split[v].failed, split[v].mismatched);
    if (run_bench) bench(frozen, stream);
    cudaStreamDestroy(stream);
    bool pass = true;
    for (int v = 0; v < kVariants; ++v) pass = pass && flat[v].failed == 0 && split[v].failed == 0;
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
}
