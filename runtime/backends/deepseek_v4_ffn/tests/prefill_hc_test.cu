// Gate + benchmark of src/prefill_hc.cu (the HC passes of the prefill attention
// side) against the kernel sequences they replace in prefill_layer.cu:
//   attn: hc_linear_decode(state, attn_fn) + hc_coeff_pre_norm_quant(state, ...)
//   ffn:  hc_post(branch, state, post, comb) + hc_linear_decode(residual, ffn_fn)
//         + hc_coeff_pre_norm_quant(residual, ...)
// Gate (zero tolerance): every output byte (linear, pre, post, comb, BF16 norm
// output, FP8, UE8M0 scales, residual) at M = 1, 5, 32, 33, 2048, 8192 with
// realistic and special inputs (large / small / BF16-subnormal / signed-zero /
// mixed-magnitude / outlier rows, a Sinkhorn-saturating parameter set, tied
// Sinkhorn logits) and several pipeline shapes.
// Bench: old vs new sequence, L2 flushed before each run, median of 9.
// Usage: prefill_hc_test [--reports DIR] [--gate] [--bench] [--rows 512,2048,..]
//        [--sweep] [--trace] [--sweep-rows M] [--iterations N]
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/prefill_hc.cuh"

extern "C" {
cudaError_t mirage_deepseek_v4_prefill_hc_linear_decode(const void*, const void*, void*, void*, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_hc_coeff_pre_norm_quant(const void*, const void*, const void*, const void*,
                                                               void*, void*, void*, const void*, void*, void*, void*,
                                                               int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_hc_post(const void*, const void*, const void*, const void*, void*, int,
                                               cudaStream_t);
}

namespace {

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

struct Buffer {
  void* data{};
  std::size_t bytes{};
  explicit Buffer(std::size_t size) : bytes(size) {
    check(cudaMalloc(&data, size ? size : 16), "cudaMalloc");
    check(cudaMemset(data, 0, size ? size : 16), "memset");
  }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  template <class T> T* as() const { return static_cast<T*>(data); }
  void* at(std::size_t byte_offset) const { return static_cast<unsigned char*>(data) + byte_offset; }
  std::vector<unsigned char> download() const {
    std::vector<unsigned char> host(bytes);
    check(cudaDeviceSynchronize(), "download fence");
    check(cudaMemcpy(host.data(), data, bytes, cudaMemcpyDeviceToHost), "download");
    return host;
  }
  void poison() {
    check(cudaMemset(data, 0xa5, bytes), "poison");
    check(cudaDeviceSynchronize(), "poison fence");  // ordered before any stream's next work
  }
};

// ------------------------------------------------------------ inputs
__device__ std::uint64_t mix64(std::uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
__device__ float gauss(std::uint64_t seed, std::uint64_t i) {
  const std::uint64_t z0 = mix64(seed * 0x9e3779b97f4a7c15ULL + i * 2 + 1), z1 = mix64(z0 + 0x632be59bd9b4e019ULL);
  const float u = static_cast<float>((z0 >> 40) & 0xffffff) * 0x1p-24F + static_cast<float>((z0 >> 16) & 0xffffff) * 0x1p-24F +
                  static_cast<float>((z1 >> 40) & 0xffffff) * 0x1p-24F + static_cast<float>((z1 >> 16) & 0xffffff) * 0x1p-24F;
  return (u - 2.0F) * 1.7320508F;
}
// Row kinds (row + offset) % 8: 0/1 normal, 2 large (x 2^12), 3 small (x 2^-60),
// 4 BF16-subnormal (x 2^-128), 5 signed zeros, 6 mixed magnitudes (x 2^[-40, 20]),
// 7 outliers (1% x 2^16) and exact repeats.
__global__ void fill_rows(__nv_bfloat16* p, long long rows, int width, std::uint64_t seed, int offset, int kinds) {
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= rows * width) return;
  const long long row = index / width;
  const int column = static_cast<int>(index % width);
  const int kind = kinds ? static_cast<int>((row + offset) % 8) : 0;
  const std::uint64_t z = mix64(seed + static_cast<std::uint64_t>(index) * 0x2545f4914f6cdd1dULL);
  float v = gauss(seed, static_cast<std::uint64_t>(index));
  switch (kind) {
    case 2: v = ldexpf(v, 12); break;
    case 3: v = ldexpf(v, -60); break;
    case 4: v = ldexpf(v, -128); break;
    case 5: v = (z & 1) ? -0.0F : 0.0F; break;
    case 6: v = ldexpf(v, static_cast<int>(z % 61) - 40); break;
    case 7:
      if (z % 100 == 0) v = ldexpf(v, 16);
      else if (column % 7 == 3) v = 0.375F;
      break;
    default: break;
  }
  p[index] = __float2bfloat16_rn(v);
}
__global__ void fill_f32(float* p, long long n, std::uint64_t seed, float scale, int repeat_from, int repeat_width) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  // repeat_width > 0: rows >= repeat_from of width repeat_width copy row repeat_from (ties).
  long long source = i;
  if (repeat_width > 0 && i / repeat_width >= repeat_from) source = repeat_from * static_cast<long long>(repeat_width) + i % repeat_width;
  p[i] = gauss(seed, static_cast<std::uint64_t>(source)) * scale;
}
__global__ void flush_kernel(uint4* p, long long n, unsigned salt) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<long long>(gridDim.x) * blockDim.x)
    p[i] = make_uint4(salt, static_cast<unsigned>(i), 0U, 1U);
}

void fill_bf16(Buffer& b, long long rows, int width, std::uint64_t seed, int offset, int kinds) {
  const long long n = rows * width;
  fill_rows<<<static_cast<unsigned>((n + 255) / 256), 256>>>(b.as<__nv_bfloat16>(), rows, width, seed, offset, kinds);
  check(cudaGetLastError(), "fill bf16");
}
void fill_float(Buffer& b, long long n, std::uint64_t seed, float scale, int repeat_from = 0, int repeat_width = 0) {
  fill_f32<<<static_cast<unsigned>((n + 255) / 256), 256>>>(b.as<float>(), n, seed, scale, repeat_from, repeat_width);
  check(cudaGetLastError(), "fill f32");
}

// ------------------------------------------------------------ tallies
struct Tally {
  std::string name;
  std::size_t compared{}, mismatched{};
};
std::vector<Tally> tallies;
void compare(const std::string& name, const Buffer& expected, const Buffer& actual, std::size_t bytes, std::size_t unit) {
  const auto e = expected.download(), a = actual.download();
  Tally t{name, bytes / unit, 0};
  std::size_t first = t.compared;
  for (std::size_t i = 0; i < t.compared; ++i)
    if (std::memcmp(e.data() + i * unit, a.data() + i * unit, unit) != 0) {
      ++t.mismatched;
      if (first == t.compared) first = i;
    }
  std::printf("%-64s %11zu values %9zu mismatched", name.c_str(), t.compared, t.mismatched);
  if (t.mismatched) std::printf("  first @%zu", first);
  std::printf("\n");
  tallies.push_back(t);
}

// ------------------------------------------------------------ problem
struct Params {
  float fn_scale;
  float scale[3];
  float base_scale;
  bool ties;
  const char* name;
};

struct Problem {
  int m;
  Buffer state, branch, fn_attn, fn_ffn, hc_scale, base_attn, base_ffn, gamma_attn, gamma_ffn;
  explicit Problem(int rows)
      : m(rows), state(static_cast<std::size_t>(rows) * 32768), branch(static_cast<std::size_t>(rows) * 8192),
        fn_attn(24 * 16384 * 4), fn_ffn(24 * 16384 * 4), hc_scale(12), base_attn(96), base_ffn(96),
        gamma_attn(8192), gamma_ffn(8192) {}
  void fill(const Params& p, std::uint64_t seed, bool kinds) {
    fill_bf16(state, m, 16384, seed + 1, 0, kinds);
    fill_bf16(branch, m, 4096, seed + 2, 3, kinds);
    // ties: fn rows 8..23 (the Sinkhorn logits) identical, bases 8..23 identical.
    fill_float(fn_attn, 24LL * 16384, seed + 3, p.fn_scale, p.ties ? 8 : 0, p.ties ? 16384 : 0);
    fill_float(fn_ffn, 24LL * 16384, seed + 4, p.fn_scale, p.ties ? 8 : 0, p.ties ? 16384 : 0);
    fill_float(base_attn, 24, seed + 5, p.base_scale, p.ties ? 8 : 0, p.ties ? 1 : 0);
    fill_float(base_ffn, 24, seed + 6, p.base_scale, p.ties ? 8 : 0, p.ties ? 1 : 0);
    fill_bf16(gamma_attn, 1, 4096, seed + 7, 0, 0);
    fill_bf16(gamma_ffn, 1, 4096, seed + 8, 0, 0);
    check(cudaMemcpy(hc_scale.data, p.scale, 12, cudaMemcpyHostToDevice), "scale");
  }
};

struct Outputs {
  Buffer linear, pre, post, comb, x, fp8, scales;
  explicit Outputs(int m)
      : linear(m * 96ULL), pre(m * 16ULL), post(m * 16ULL), comb(m * 64ULL), x(m * 8192ULL), fp8(m * 4096ULL),
        scales(m * 32ULL) {}
  void poison() {
    for (Buffer* b : {&linear, &pre, &post, &comb, &x, &fp8, &scales}) b->poison();
  }
};

void old_attn(const Problem& p, Outputs& o, Buffer& partial, cudaStream_t s) {
  check(mirage_deepseek_v4_prefill_hc_linear_decode(p.state.data, p.fn_attn.data, partial.data, o.linear.data, p.m, s),
        "old hc linear");
  check(mirage_deepseek_v4_prefill_hc_coeff_pre_norm_quant(p.state.data, o.linear.data, p.hc_scale.data,
                                                           p.base_attn.data, o.pre.data, o.post.data, o.comb.data,
                                                           p.gamma_attn.data, o.x.data, o.fp8.data, o.scales.data, p.m,
                                                           s),
        "old hc coeff");
}
// Rows [t0, t0 + n) through row-offset pointers, as prefill_layer.cu calls it.
void new_attn_rows(const Problem& p, Outputs& o, Buffer& ws, std::size_t t0, int n, cudaStream_t s,
                   int max_ctas = 0) {
  check(mirage_deepseek_v4_prefill_hc_attn(p.state.at(t0 * 32768), p.fn_attn.data, p.hc_scale.data, p.base_attn.data,
                                           p.gamma_attn.data, o.linear.at(t0 * 96), o.pre.at(t0 * 16),
                                           o.post.at(t0 * 16), o.comb.at(t0 * 64), o.x.at(t0 * 8192),
                                           o.fp8.at(t0 * 4096), o.scales.at(t0 * 32), ws.data, n, max_ctas, s),
        "new hc attn");
}
void new_attn(const Problem& p, Outputs& o, Buffer& ws, cudaStream_t s) { new_attn_rows(p, o, ws, 0, p.m, s); }
void old_ffn(const Problem& p, const Outputs& attn, Buffer& residual, Outputs& o, Buffer& partial, cudaStream_t s) {
  check(mirage_deepseek_v4_prefill_hc_post(p.branch.data, p.state.data, attn.post.data, attn.comb.data, residual.data,
                                           p.m, s),
        "old hc post");
  check(mirage_deepseek_v4_prefill_hc_linear_decode(residual.data, p.fn_ffn.data, partial.data, o.linear.data, p.m, s),
        "old hc linear ffn");
  check(mirage_deepseek_v4_prefill_hc_coeff_pre_norm_quant(residual.data, o.linear.data, p.hc_scale.data,
                                                           p.base_ffn.data, o.pre.data, o.post.data, o.comb.data,
                                                           p.gamma_ffn.data, o.x.data, o.fp8.data, o.scales.data, p.m,
                                                           s),
        "old hc coeff ffn");
}
void new_ffn_rows(const Problem& p, const Outputs& attn, Buffer& residual, Outputs& o, Buffer& ws, std::size_t t0,
                  int n, cudaStream_t s, int max_ctas = 0) {
  check(mirage_deepseek_v4_prefill_hc_post_ffn(p.branch.at(t0 * 8192), p.state.at(t0 * 32768), attn.post.at(t0 * 16),
                                               attn.comb.at(t0 * 64), p.fn_ffn.data, p.hc_scale.data, p.base_ffn.data,
                                               p.gamma_ffn.data, residual.at(t0 * 32768), o.linear.at(t0 * 96),
                                               o.pre.at(t0 * 16), o.post.at(t0 * 16), o.comb.at(t0 * 64),
                                               o.x.at(t0 * 8192), o.fp8.at(t0 * 4096), o.scales.at(t0 * 32), ws.data, n,
                                               max_ctas, s),
        "new hc post ffn");
}
void new_ffn(const Problem& p, const Outputs& attn, Buffer& residual, Outputs& o, Buffer& ws, cudaStream_t s) {
  new_ffn_rows(p, attn, residual, o, ws, 0, p.m, s);
}
// Slices of `rows` rows over [0, m) (the layer's 512-row FFN-side slices).
void new_ffn_sliced(const Problem& p, const Outputs& attn, Buffer& residual, Outputs& o, Buffer& ws, int rows,
                    cudaStream_t s) {
  for (int t0 = 0; t0 < p.m; t0 += rows)
    new_ffn_rows(p, attn, residual, o, ws, static_cast<std::size_t>(t0), std::min(rows, p.m - t0), s);
}

void compare_outputs(const std::string& tag, const Outputs& e, const Outputs& a, int m) {
  const std::size_t r = static_cast<std::size_t>(m);
  compare(tag + " linear", e.linear, a.linear, r * 96, 4);
  compare(tag + " pre", e.pre, a.pre, r * 16, 4);
  compare(tag + " post", e.post, a.post, r * 16, 4);
  compare(tag + " comb", e.comb, a.comb, r * 64, 4);
  compare(tag + " norm BF16", e.x, a.x, r * 8192, 2);
  compare(tag + " FP8", e.fp8, a.fp8, r * 4096, 1);
  compare(tag + " UE8M0 scales", e.scales, a.scales, r * 32, 1);
}

// ------------------------------------------------------------ gate
void gate() {
  const Params sets[] = {
      {0.02F, {0.9F, 1.1F, 0.7F}, 0.5F, false, "realistic"},
      {0.5F, {8.0F, 8.0F, 40.0F}, 4.0F, false, "saturating"},
      {0.02F, {1.0F, 1.0F, 1.0F}, 0.5F, true, "tied logits"},
  };
  struct Shape { int block_rows, lag_d, lag_c, grid; };
  struct Range { int t0, n; };
  std::uint64_t seed = 1000;
  for (int m : {1, 5, 32, 33, 2048, 8192}) {
    Problem p(m);
    Buffer partial(m * 1728ULL), ws(mirage_deepseek_v4_prefill_hc_workspace(m));
    Buffer res_old(m * 32768ULL), res_new(m * 32768ULL);
    Outputs attn_old(m), attn_new(m), ffn_old(m), ffn_new(m);
    for (const Params& set : sets) {
      if (set.ties && m > 33) continue;
      for (int kinds = 0; kinds < 2; ++kinds) {
        if (!kinds && m > 33) continue;  // large M: special rows are always mixed in
        p.fill(set, seed += 16, kinds != 0);
        old_attn(p, attn_old, partial, nullptr);
        old_ffn(p, attn_old, res_old, ffn_old, partial, nullptr);
        // Default shape and (M = 33, 2048) odd pipeline shapes down to a single CTA
        // (every dependency then runs in ticket order).
        std::vector<Shape> shapes{{0, 0, 0, 0}};
        if (m == 2048 && kinds)
          shapes = {{0, 0, 0, 0}, {16, 1, 2, 0}, {32, 2, 5, 0}, {64, 1, 2, 7}, {24, 3, 4, 1}, {128, 1, 3, 0},
                    {64, 1, 1, 0}, {32, 4, 8, 0}, {32, 1, 16, 5}};
        if (m == 33) shapes = {{0, 0, 0, 0}, {16, 1, 2, 1}, {16, 2, 5, 2}, {8, 2, 3, 3}};
        for (const Shape& shape : shapes) {
          mirage_deepseek_v4_prefill_hc_tune(shape.block_rows, shape.lag_d, shape.lag_c, shape.grid);
          attn_new.poison();
          ffn_new.poison();
          res_new.poison();
          new_attn(p, attn_new, ws, nullptr);
          new_ffn(p, attn_old, res_new, ffn_new, ws, nullptr);
          check(cudaDeviceSynchronize(), "gate run");
          char tag[160];
          std::snprintf(tag, sizeof tag, "M=%d %s%s shape(%d,%d,%d,%d)", m, set.name, kinds ? " +special" : "",
                        shape.block_rows, shape.lag_d, shape.lag_c, shape.grid);
          compare_outputs(std::string(tag) + " attn", attn_old, attn_new, m);
          compare(std::string(tag) + " ffn residual", res_old, res_new, m * 32768ULL, 2);
          compare_outputs(std::string(tag) + " ffn", ffn_old, ffn_new, m);
        }
        mirage_deepseek_v4_prefill_hc_tune(0, 0, 0, 0);
        // The layer's call pattern: HC(attn) on row ranges (TP2 token split: rank 0
        // rows [0, h), rank 1 [h - 4, M)) and odd ranges; the FFN-side HC in 512-row
        // slices and odd slices; row-offset pointers, one scratch reused in order.
        if (kinds && (m == 33 || m == 2048 || m == 8192)) {
          const int h = m / 2;
          std::vector<std::vector<Range>> attn_ranges{{{0, h}, {h - 4, m - h + 4}}};
          std::vector<std::vector<Range>> ffn_slices{{}};
          for (int t0 = 0; t0 < m; t0 += 512) ffn_slices[0].push_back({t0, std::min(512, m - t0)});
          if (m == 33) {
            attn_ranges.push_back({{0, 1}, {1, 5}, {6, 27}});
            ffn_slices = {{{0, 16}, {16, 17}}, {{0, 5}, {5, 28}}};
          }
          if (m == 2048) {
            attn_ranges.push_back({{0, 300}, {300, 701}, {1001, 1047}});
            ffn_slices.push_back({{0, 300}, {300, 700}, {1000, 1048}});
          }
          for (std::size_t v = 0; v < attn_ranges.size(); ++v) {
            attn_new.poison();
            for (const Range& range : attn_ranges[v])
              new_attn_rows(p, attn_new, ws, static_cast<std::size_t>(range.t0), range.n, nullptr);
            compare_outputs("M=" + std::to_string(m) + " " + set.name + " attn row ranges #" + std::to_string(v),
                            attn_old, attn_new, m);
          }
          for (std::size_t v = 0; v < ffn_slices.size(); ++v) {
            ffn_new.poison();
            res_new.poison();
            for (const Range& range : ffn_slices[v])
              new_ffn_rows(p, attn_old, res_new, ffn_new, ws, static_cast<std::size_t>(range.t0), range.n, nullptr);
            const std::string tag = "M=" + std::to_string(m) + " " + set.name + " ffn slices #" + std::to_string(v);
            compare(tag + " residual", res_old, res_new, m * 32768ULL, 2);
            compare_outputs(tag, ffn_old, ffn_new, m);
          }
        }
        // Graph capture: attn then ffn (on the new attn's post/comb, as the layer
        // chains them; attn outputs equal the old ones, gated above), replayed twice.
        if (kinds && (m == 33 || m == 2048) && !set.ties) {
          cudaStream_t stream{};
          check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
          cudaGraph_t graph{};
          cudaGraphExec_t exec{};
          check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture");
          new_attn(p, attn_new, ws, stream);
          new_ffn(p, attn_new, res_new, ffn_new, ws, stream);
          check(cudaStreamEndCapture(stream, &graph), "end capture");
          check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
          for (int replay = 0; replay < 2; ++replay) {
            attn_new.poison();
            ffn_new.poison();
            res_new.poison();
            check(cudaGraphLaunch(exec, stream), "graph launch");
            check(cudaStreamSynchronize(stream), "graph sync");
            const std::string tag = "M=" + std::to_string(m) + " " + set.name + " graph replay " + std::to_string(replay);
            compare_outputs(tag + " attn", attn_old, attn_new, m);
            compare(tag + " ffn residual", res_old, res_new, m * 32768ULL, 2);
            compare_outputs(tag + " ffn", ffn_old, ffn_new, m);
          }
          cudaGraphExecDestroy(exec);
          cudaGraphDestroy(graph);
          cudaStreamDestroy(stream);
        }
      }
    }
  }
}

// ------------------------------------------------------------ bench
struct Timer {
  cudaEvent_t start{}, stop{};
  Buffer flush{96ULL << 20};
  Timer() {
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
  }
  ~Timer() {
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }
  // Median / min over `iterations` runs, L2 flushed before each run.
  std::pair<float, float> run(const std::function<void()>& body, int iterations) {
    std::vector<float> t;
    for (int i = 0; i < iterations + 1; ++i) {
      flush_kernel<<<384, 256>>>(flush.as<uint4>(), static_cast<long long>(flush.bytes / 16), static_cast<unsigned>(i));
      check(cudaEventRecord(start), "record");
      body();
      check(cudaEventRecord(stop), "record");
      check(cudaEventSynchronize(stop), "sync");
      float ms = 0.0F;
      check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
      if (i) t.push_back(ms * 1000.0F);
    }
    std::sort(t.begin(), t.end());
    return {t[t.size() / 2], t.front()};
  }
};

void bench(const std::vector<int>& rows_list, int iterations) {
  Timer timer;
  const Params set{0.02F, {0.9F, 1.1F, 0.7F}, 0.5F, false, "realistic"};
  for (int m : rows_list) {
    Problem p(m);
    p.fill(set, 77, false);
    Buffer partial(m * 1728ULL), ws(mirage_deepseek_v4_prefill_hc_workspace(m));
    Buffer res_old(m * 32768ULL), res_new(m * 32768ULL);
    Outputs attn_old(m), attn_new(m), ffn_old(m), ffn_new(m);
    old_attn(p, attn_old, partial, nullptr);
    check(cudaDeviceSynchronize(), "setup");
    const double r = m;
    const double attn_bytes = r * (32768 + 8192 + 4096 + 32 + 96 + 16 + 16 + 64);
    const double ffn_bytes = r * (8192 + 32768 + 80 + 32768 + 8192 + 4096 + 32 + 96 + 16 + 16 + 64);
    auto report = [&](const char* what, std::pair<float, float> t, double bytes) {
      std::printf("  %-44s %9.1f us (min %9.1f)  %6.1f GB/s effective\n", what, t.first, t.second,
                  bytes / (t.first * 1e-6) / 1e9);
    };
    std::printf("\n== M %d (L2 flushed before each run; median of %d)\n", m, iterations);
    const auto dot = timer.run([&] {
      check(mirage_deepseek_v4_prefill_hc_linear_decode(p.state.data, p.fn_attn.data, partial.data,
                                                        attn_old.linear.data, m, nullptr), "dot");
    }, iterations);
    report("old hc linear (dot + reduce)", dot, r * 32768);
    const auto coeff = timer.run([&] {
      check(mirage_deepseek_v4_prefill_hc_coeff_pre_norm_quant(
                p.state.data, attn_old.linear.data, p.hc_scale.data, p.base_attn.data, attn_old.pre.data,
                attn_old.post.data, attn_old.comb.data, p.gamma_attn.data, attn_old.x.data, attn_old.fp8.data,
                attn_old.scales.data, m, nullptr), "coeff");
    }, iterations);
    report("old fused coeff/pre/norm/quant", coeff, attn_bytes);
    const auto post = timer.run([&] {
      check(mirage_deepseek_v4_prefill_hc_post(p.branch.data, p.state.data, attn_old.post.data, attn_old.comb.data,
                                               res_old.data, m, nullptr), "post");
    }, iterations);
    report("old hc_post", post, r * (8192 + 32768 + 32768 + 80));
    const auto oa = timer.run([&] { old_attn(p, attn_old, partial, nullptr); }, iterations);
    report("OLD attn (linear + coeff)", oa, attn_bytes);
    const auto na = timer.run([&] { new_attn(p, attn_new, ws, nullptr); }, iterations);
    report("NEW attn (mirage_deepseek_v4_prefill_hc_attn)", na, attn_bytes);
    const auto of = timer.run([&] { old_ffn(p, attn_old, res_old, ffn_old, partial, nullptr); }, iterations);
    report("OLD ffn (hc_post + linear + coeff)", of, ffn_bytes);
    const auto nf = timer.run([&] { new_ffn(p, attn_old, res_new, ffn_new, ws, nullptr); }, iterations);
    report("NEW ffn (mirage_deepseek_v4_prefill_hc_post_ffn)", nf, ffn_bytes);
    if (m > 512) {
      const auto sliced = timer.run([&] { new_ffn_sliced(p, attn_old, res_new, ffn_new, ws, 512, nullptr); }, iterations);
      report("NEW ffn in 512-row slices (layer overlap mode)", sliced, ffn_bytes);
    }
    std::printf("  total OLD %.1f us  NEW %.1f us  saved %.1f us per layer (%.2f -> %.2f us/token)\n",
                oa.first + of.first, na.first + nf.first, oa.first + of.first - na.first - nf.first,
                (oa.first + of.first) / m, (na.first + nf.first) / m);
  }
}

void sweep(int m, int iterations) {
  Timer timer;
  const Params set{0.02F, {0.9F, 1.1F, 0.7F}, 0.5F, false, "realistic"};
  Problem p(m);
  p.fill(set, 77, false);
  Buffer partial(m * 1728ULL), ws(mirage_deepseek_v4_prefill_hc_workspace(m));
  Buffer res(m * 32768ULL);
  Outputs attn(m), ffn(m);
  old_attn(p, attn, partial, nullptr);
  // Row-block size R and lags in pipeline steps (attn uses lag_c only: D(s), C(s -
  // lag_c)); rows between a row's first and last touch ~ lag_c * R (L2: 24 MiB).
  struct Shape { int block_rows, lag_d, lag_c; };
  std::vector<Shape> shapes;
  for (int r : {32, 64})
    for (int lag_c : {1, 2, 3, 4, 6, 8, 12, 16}) {
      if (lag_c * r > 512 || lag_c * r > m) continue;
      shapes.push_back({r, std::max(1, lag_c / 2), lag_c});
      if (lag_c >= 3) shapes.push_back({r, 1, lag_c});
    }
  for (const Shape s : shapes) {
    mirage_deepseek_v4_prefill_hc_tune(s.block_rows, s.lag_d, s.lag_c, 0);
    const auto na = timer.run([&] { new_attn(p, attn, ws, nullptr); }, iterations);
    const auto nf = timer.run([&] { new_ffn(p, attn, res, ffn, ws, nullptr); }, iterations);
    std::printf("  sweep M %d block_rows %3d lag_d %2d lag_c %2d: attn %8.1f us  ffn %8.1f us\n", m, s.block_rows,
                s.lag_d, s.lag_c, na.first, nf.first);
  }
  mirage_deepseek_v4_prefill_hc_tune(0, 0, 0, 0);
}

// Timeline of one launch per stage (test hook mirage_deepseek_v4_prefill_hc_trace):
// per item kind the mean dependency wait and run time, average concurrency in
// 8 time slices, and the span.
void trace(int m) {
  Timer timer;
  const Params set{0.02F, {0.9F, 1.1F, 0.7F}, 0.5F, false, "realistic"};
  Problem p(m);
  p.fill(set, 77, false);
  Buffer partial(m * 1728ULL), ws(mirage_deepseek_v4_prefill_hc_workspace(m));
  Buffer res(m * 32768ULL);
  Outputs attn(m), ffn(m);
  old_attn(p, attn, partial, nullptr);
  const long long records = 1 << 20;
  Buffer buffer(static_cast<std::size_t>(records) * 32);
  for (int stage = 0; stage < 2; ++stage) {
    check(cudaMemset(buffer.data, 0, buffer.bytes), "trace clear");
    mirage_deepseek_v4_prefill_hc_trace(buffer.data, records);
    timer.run([&] {
      if (stage == 0) new_attn(p, attn, ws, nullptr);
      else new_ffn(p, attn, res, ffn, ws, nullptr);
    }, 1);  // the second (timed) run leaves the trace
    mirage_deepseek_v4_prefill_hc_trace(nullptr, 0);
    const auto raw = buffer.download();
    std::vector<unsigned long long> r(raw.size() / 8);
    std::memcpy(r.data(), raw.data(), raw.size());
    unsigned long long t0 = ~0ULL, t1 = 0;
    for (long long i = 0; i < records; ++i)
      if (r[i * 4]) {
        t0 = std::min(t0, r[i * 4]);
        t1 = std::max(t1, r[i * 4 + 2]);
      }
    const double span = static_cast<double>(t1 - t0);
    double wait[3]{}, run[3]{}, count[3]{}, first[3]{1e30, 1e30, 1e30}, last[3]{};
    constexpr int kSlices = 8;
    double active[3][kSlices]{};
    for (long long i = 0; i < records; ++i) {
      if (!r[i * 4]) continue;
      const int kind = static_cast<int>(r[i * 4 + 3] & 0xff);
      const double s = static_cast<double>(r[i * 4] - t0), q = static_cast<double>(r[i * 4 + 1] - t0),
                   e = static_cast<double>(r[i * 4 + 2] - t0);
      wait[kind] += q - s;
      run[kind] += e - q;
      count[kind] += 1;
      first[kind] = std::min(first[kind], s);
      last[kind] = std::max(last[kind], e);
      for (int k = 0; k < kSlices; ++k) {
        const double lo = span * k / kSlices, hi = span * (k + 1) / kSlices;
        active[kind][k] += std::max(0.0, std::min(e, hi) - std::max(s, lo)) / (hi - lo);
      }
    }
    std::printf("\n== trace M %d %s: span %.1f us\n", m, stage ? "ffn" : "attn", span * 1e-3);
    const char* names[3]{"P (hc_post rows)", "D (dot block)", "C (coeff rows)"};
    for (int k = 0; k < 3; ++k) {
      if (!count[k]) continue;
      std::printf("  %-18s items %6.0f  wait %8.2f us  run %8.2f us  first %8.1f last %8.1f us  concurrency:",
                  names[k], count[k], wait[k] / count[k] * 1e-3, run[k] / count[k] * 1e-3, first[k] * 1e-3,
                  last[k] * 1e-3);
      for (int s = 0; s < kSlices; ++s) std::printf(" %5.1f", active[k][s]);
      std::printf("\n");
    }
  }
}

std::vector<int> parse_list(const std::string& text) {
  std::vector<int> v;
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, ',')) v.push_back(std::stoi(item));
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  bool do_gate = false, do_bench = false, do_sweep = false, do_trace = false;
  std::vector<int> rows{512, 1024, 2048, 4096, 8192};
  int iterations = 9, sweep_rows = 2048;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--gate") do_gate = true;
    else if (arg == "--bench") do_bench = true;
    else if (arg == "--sweep") do_sweep = true;
    else if (arg == "--trace") do_trace = true;
    else if (arg == "--rows" && i + 1 < argc) rows = parse_list(argv[++i]);
    else if (arg == "--sweep-rows" && i + 1 < argc) sweep_rows = std::stoi(argv[++i]);
    else if (arg == "--iterations" && i + 1 < argc) iterations = std::max(1, std::stoi(argv[++i]));
    else if (arg == "--reports" && i + 1 < argc) ++i;  // accepted for uniformity (unused)
  }
  if (!do_gate && !do_bench && !do_sweep && !do_trace) do_gate = do_bench = true;
  try {
    check(cudaFree(nullptr), "context");
    if (do_gate) gate();
    if (do_bench) bench(rows, iterations);
    if (do_sweep) sweep(sweep_rows, iterations);
    if (do_trace) trace(sweep_rows);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAILED: %s\n", error.what());
    return 1;
  }
  if (!do_gate) return 0;
  std::size_t failed = 0, values = 0;
  for (const auto& t : tallies) {
    failed += t.mismatched ? 1 : 0;
    values += t.compared;
  }
  std::printf("%s: %zu/%zu gated comparisons exact (%zu values compared)\n", failed ? "FAIL" : "PASS",
              tallies.size() - failed, tallies.size(), values);
  return failed ? 1 : 0;
}
