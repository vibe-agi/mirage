// Bit-exact gate for the single-row act_quant twins in graph_glue.cu and the
// producer fusions built on them. References are the admitted TileLang
// act_quant cubins exactly as the plugins load them (M=1 launch geometry):
//   quant_hidden (4096), shared_quant_swiglu_tp2 (1024), quant_swiglu (2048),
//   attention quant_q (1024), quant_wo (8192) and quant_kv (448, block 64,
//   dequantized BF16 output),
// and, for the fusions, the unfused producer followed by that cubin:
//   hc_pre_norm -> quant_hidden, weighted_rmsnorm(1024) cubin -> quant_q,
//   kv_norm_rope -> quant_kv.
// Every output byte (FP8/BF16 values and UE8M0 scales) must match.
#include "deepseek_v4_attention_glue.hpp"
#include "deepseek_v4_attention_quant_kv.hpp"
#include "deepseek_v4_attention_quant_q.hpp"
#include "deepseek_v4_attention_quant_wo.hpp"
#include "deepseek_v4_quant_hidden.hpp"
#include "deepseek_v4_quant_swiglu.hpp"
#include "deepseek_v4_shared_quant_swiglu_tp2.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v4_hc_pre_norm(
    const void*, const void*, const void*, void*, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_hc_pre_norm_quant(
    const void*, const void*, const void*, void*, void*, void*, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_kv_norm_rope(
    const void*, const void*, void*, const void*, const void*, int, int,
    cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_kv_norm_rope_quant(
    const void*, const void*, void*, const void*, const void*, int, int, void*,
    void*, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_q_norm_quant(
    const void*, const void*, void*, void*, void*, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_act_quant_row(
    const void*, void*, void*, int, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_act_fake_quant_kv(
    const void*, void*, void*, cudaStream_t);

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
    // Pageable H2D copies may still be in flight when cudaMemcpy returns, and the
    // test stream is non-blocking, so the first consumer kernel could race the DMA.
    check(cudaDeviceSynchronize(), "upload completion");
  }
  template <class T> std::vector<T> download(std::size_t count) const {
    std::vector<T> host(count);
    check(cudaMemcpy(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return host;
  }
  void fill(int byte, cudaStream_t stream) {
    check(cudaMemsetAsync(data, byte, bytes, stream), "memset");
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
  double uniform() { return (next() >> 11) * 0x1.0p-53; }
  double normal() {
    const double u = uniform() + 0x1.0p-60, v = uniform();
    return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
  }
};

std::uint16_t bf16_bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
  bits += 0x7fffU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}

// BF16 rows whose 64-column groups cycle through magnitude regimes, with
// quantizer edge cases: all-zero groups, groups at the 1e-4 amax floor,
// amax exactly 448 * 2^k (scale needs no round-up), BF16 subnormals, signed
// zeros, lone outliers, and (with `special`) Inf/NaN, which must match too.
std::vector<std::uint16_t> quant_input(Rng& rng, std::size_t count, bool special) {
  constexpr std::array<double, 9> sigma{1e-7, 1e-5, 1e-3, 0.02, 0.3, 1.0, 17.0, 448.0, 9e4};
  std::vector<std::uint16_t> host(count);
  for (std::size_t group = 0; group * 64 < count; ++group) {
    const auto kind = rng.next() % 12;
    const double sf = sigma[rng.next() % sigma.size()];
    const int exponent = static_cast<int>(rng.next() % 40) - 20;
    const std::size_t outlier = group * 64 + rng.next() % 64;
    const std::size_t end = std::min(count, group * 64 + 64);
    for (std::size_t i = group * 64; i < end; ++i) {
      float value = static_cast<float>(rng.normal() * sf);
      switch (kind) {
        case 0: value = 0.0F; break;
        case 1: value = (rng.next() & 1) ? -0.0F : 0.0F; break;
        case 2: value = static_cast<float>(rng.uniform() * 1e-4); break;
        case 3: {  // BF16 subnormals and tiny normals.
          const std::uint32_t bits = static_cast<std::uint32_t>(rng.next() % 0x00ffU + 1U) << 16;
          std::memcpy(&value, &bits, sizeof(value));
          if (rng.next() & 1) value = -value;
          break;
        }
        case 4:  // exact power-of-two scale: amax = 448 * 2^k.
          value = std::ldexp(static_cast<float>(rng.uniform() * 448.0), exponent);
          if (i == outlier) value = std::ldexp(448.0F, exponent);
          break;
        case 5:
          if (i == outlier) value = static_cast<float>(sf * 1e3);
          break;
        default: break;
      }
      host[i] = bf16_bits(value);
    }
  }
  if (special) {
    constexpr std::array<std::uint16_t, 4> bits{0x7f80, 0xff80, 0x7fc0, 0x7f7f};
    host[rng.next() % count] = bits[rng.next() % bits.size()];
  }
  return host;
}

template <class T>
std::size_t mismatches(const std::vector<T>& a, const std::vector<T>& b) {
  std::size_t count = 0;
  for (std::size_t i = 0; i < a.size(); ++i) count += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
  return count;
}

struct Tally {
  std::string name;
  std::size_t cases{}, failed_cases{}, values{}, mismatched{};
  void add(std::size_t count, std::size_t bad) {
    values += count;
    mismatched += bad;
    ++cases;
    failed_cases += bad != 0;
  }
  void print() const {
    std::printf("%-46s cases=%zu failed_cases=%zu values=%zu mismatched=%zu\n", name.c_str(),
                cases, failed_cases, values, mismatched);
  }
};

struct Aot {
  CUmodule module{};
  CUfunction function{};
  int columns{}, block{}, shared{};
  Aot(const void* cubin, int width, int group, int smem) : columns(width), block(group), shared(smem) {
    check(cuModuleLoadData(&module, cubin), "load act_quant cubin");
    check(cuModuleGetFunction(&function, module, "act_quant_kernel__kernel"), "act_quant_kernel");
  }
  ~Aot() { cuModuleUnload(module); }
  Aot(const Aot&) = delete;
  Aot& operator=(const Aot&) = delete;
  // The plugins' launch: grid (1, columns / block), 128 threads, M = 1.
  void launch(CUdeviceptr scale, CUdeviceptr input, CUdeviceptr output, CUstream stream) const {
    int rows = 1;
    std::array<void*, 4> args{&scale, &input, &output, &rows};
    check(cuLaunchKernel(function, 1, static_cast<unsigned>(columns / block), 1, 128, 1, 1,
                         static_cast<unsigned>(shared), stream, args.data(), nullptr),
          "AOT act_quant");
  }
};

struct Frozen {
  CUmodule glue{};
  CUfunction weighted_norm{};
  Frozen() {
    check(cuModuleLoadData(&glue, e::attention_glue_cubin), "load attention glue cubin");
    check(cuModuleGetFunction(&weighted_norm, glue, "deepseek_v4_weighted_rmsnorm"),
          "weighted_rmsnorm");
  }
  ~Frozen() { cuModuleUnload(glue); }
};

// act_quant(M=1) twins against each admitted cubin.
void row_cases(std::size_t count, cudaStream_t stream, std::vector<Tally>& out) {
  const auto driver = reinterpret_cast<CUstream>(stream);
  const Aot hidden(e::quant_hidden_cubin, 4096, 128, 8192);
  const Aot tp2(e::shared_quant_swiglu_tp2_cubin, 1024, 128, 8192);
  const Aot swiglu(e::quant_swiglu_cubin, 2048, 128, 8192);
  const Aot q(e::attention_quant_q_cubin, 1024, 128, 8192);
  const Aot wo(e::attention_quant_wo_cubin, 8192, 128, 8192);
  const Aot kv(e::attention_quant_kv_cubin, 448, 64, 4096);
  struct Case { const Aot* aot; const char* name; };
  const std::array<Case, 6> kinds{{{&hidden, "act_quant_row(4096) vs quant_hidden"},
                                   {&tp2, "act_quant_row(1024) vs quant_swiglu_tp2"},
                                   {&swiglu, "act_quant_row(2048) vs quant_swiglu"},
                                   {&q, "act_quant_row(1024) vs attention quant_q"},
                                   {&wo, "act_quant_row(8192) vs attention quant_wo"},
                                   {&kv, "act_fake_quant_kv vs attention quant_kv"}}};
  Rng rng{0x5eed0a11ULL};
  Buffer input(8192 * 2), ref(8192 * 2), got(8192 * 2), ref_scale(64), got_scale(64);
  for (std::size_t k = 0; k < kinds.size(); ++k) {
    const Aot& aot = *kinds[k].aot;
    const bool fake = aot.block == 64;
    const std::size_t width = static_cast<std::size_t>(aot.columns);
    const std::size_t out_bytes = fake ? width * 2 : width;
    const std::size_t scales = width / static_cast<std::size_t>(aot.block);
    Tally values{std::string(kinds[k].name) + " values"};
    Tally scale_tally{std::string(kinds[k].name) + " scales"};
    Tally special{std::string(kinds[k].name) + " Inf/NaN"};
    for (std::size_t item = 0; item < count; ++item) {
      const bool with_special = item % 17 == 16;
      // quant_kv reads a 512-wide KV row; only its first 448 columns count.
      auto host = quant_input(rng, fake ? 512 : width, with_special);
      input.upload(host);
      for (auto* buffer : {&ref, &got}) buffer->fill(0xa5, stream);
      for (auto* buffer : {&ref_scale, &got_scale}) buffer->fill(0x5a, stream);
      aot.launch(ref_scale.ptr(), input.ptr(), ref.ptr(), driver);
      check(fake ? mirage_deepseek_v4_act_fake_quant_kv(input.data, got.data, got_scale.data, stream)
                 : mirage_deepseek_v4_act_quant_row(input.data, got.data, got_scale.data,
                                                     aot.columns, stream),
            "twin act_quant");
      check(cudaStreamSynchronize(stream), "row case");
      const auto bad_values = mismatches(ref.download<std::uint8_t>(out_bytes),
                                         got.download<std::uint8_t>(out_bytes));
      const auto bad_scales = mismatches(ref_scale.download<std::uint8_t>(scales),
                                         got_scale.download<std::uint8_t>(scales));
      if (with_special) {
        special.add(out_bytes + scales, bad_values + bad_scales);
      } else {
        values.add(out_bytes, bad_values);
        scale_tally.add(scales, bad_scales);
      }
    }
    out.push_back(values);
    out.push_back(scale_tally);
    out.push_back(special);
  }
}

// hc_pre_norm_quant against hc_pre_norm followed by the quant_hidden cubin.
void hc_cases(std::size_t count, cudaStream_t stream, std::vector<Tally>& out) {
  const auto driver = reinterpret_cast<CUstream>(stream);
  const Aot quant(e::quant_hidden_cubin, 4096, 128, 8192);
  Rng rng{0x5eed0a12ULL};
  Buffer state(4 * 4096 * 2), pre(16), gamma(4096 * 2);
  Buffer ref(4096 * 2), got(4096 * 2), ref_fp8(4096), got_fp8(4096), ref_scale(32), got_scale(32);
  Tally hidden{"hc_pre_norm_quant BF16 vs hc_pre_norm"};
  Tally fp8{"hc_pre_norm_quant FP8 vs quant_hidden cubin"};
  Tally scales{"hc_pre_norm_quant scales vs quant_hidden cubin"};
  constexpr std::array<double, 6> sigma{1e-3, 0.05, 1.0, 12.0, 300.0, 2e4};
  for (std::size_t item = 0; item < count; ++item) {
    std::vector<std::uint16_t> host(4 * 4096);
    const double sf = sigma[item % sigma.size()];
    for (auto& value : host) value = bf16_bits(static_cast<float>(rng.normal() * sf));
    if (item % 7 == 6)  // a few large outlier channels, as in real residuals
      for (int i = 0; i < 8; ++i) host[rng.next() % host.size()] = bf16_bits(static_cast<float>(sf * 3e3));
    std::vector<float> mix(4);
    for (auto& value : mix) value = static_cast<float>(rng.uniform() * 2.0);
    std::vector<std::uint16_t> gain(4096);
    for (auto& value : gain) value = bf16_bits(static_cast<float>(0.5 + rng.uniform() * 2.0));
    state.upload(host);
    pre.upload(mix);
    gamma.upload(gain);
    check(mirage_deepseek_v4_hc_pre_norm(state.data, pre.data, gamma.data, ref.data, stream),
          "hc_pre_norm");
    quant.launch(ref_scale.ptr(), ref.ptr(), ref_fp8.ptr(), driver);
    check(mirage_deepseek_v4_hc_pre_norm_quant(state.data, pre.data, gamma.data, got.data,
                                               got_fp8.data, got_scale.data, stream),
          "hc_pre_norm_quant");
    check(cudaStreamSynchronize(stream), "hc case");
    hidden.add(4096, mismatches(ref.download<std::uint16_t>(4096), got.download<std::uint16_t>(4096)));
    fp8.add(4096, mismatches(ref_fp8.download<std::uint8_t>(4096), got_fp8.download<std::uint8_t>(4096)));
    scales.add(32, mismatches(ref_scale.download<std::uint8_t>(32), got_scale.download<std::uint8_t>(32)));
  }
  out.push_back(hidden);
  out.push_back(fp8);
  out.push_back(scales);
}

// q_norm_quant against the admitted weighted_rmsnorm(1024) cubin + quant_q
// cubin, both out of place and in place (the unfused-projection path).
void q_cases(const Frozen& frozen, std::size_t count, cudaStream_t stream,
             std::vector<Tally>& out) {
  const auto driver = reinterpret_cast<CUstream>(stream);
  const Aot quant(e::attention_quant_q_cubin, 1024, 128, 8192);
  Rng rng{0x5eed0a13ULL};
  Buffer input(1024 * 2), gamma(1024 * 2), ref(1024 * 2), got(1024 * 2);
  Buffer ref_fp8(1024), got_fp8(1024), ref_scale(8), got_scale(8);
  Tally normed{"q_norm_quant BF16 vs weighted_rmsnorm cubin"};
  Tally fp8{"q_norm_quant FP8 vs quant_q cubin"};
  Tally scales{"q_norm_quant scales vs quant_q cubin"};
  constexpr std::array<double, 6> sigma{1e-4, 0.02, 0.5, 4.0, 90.0, 3e4};
  for (std::size_t item = 0; item < count; ++item) {
    const bool in_place = item % 2 == 1;
    std::vector<std::uint16_t> host(1024), gain(1024);
    const double sf = sigma[item % sigma.size()];
    for (auto& value : host) value = bf16_bits(static_cast<float>(rng.normal() * sf));
    for (auto& value : gain) value = bf16_bits(static_cast<float>(rng.normal() * 1.5));
    input.upload(host);
    gamma.upload(gain);
    check(cudaMemcpyAsync(ref.data, input.data, 1024 * 2, cudaMemcpyDeviceToDevice, stream), "copy");
    check(cudaMemcpyAsync(got.data, input.data, 1024 * 2, cudaMemcpyDeviceToDevice, stream), "copy");
    CUdeviceptr ref_in = in_place ? ref.ptr() : input.ptr(), ref_out = ref.ptr();
    CUdeviceptr gain_ptr = gamma.ptr();
    int elements = 1024;
    std::array<void*, 4> args{&ref_in, &gain_ptr, &ref_out, &elements};
    check(cuLaunchKernel(frozen.weighted_norm, 1, 1, 1, 256, 1, 1, 0, driver, args.data(), nullptr),
          "frozen weighted_rmsnorm");
    quant.launch(ref_scale.ptr(), ref.ptr(), ref_fp8.ptr(), driver);
    check(mirage_deepseek_v4_q_norm_quant(in_place ? got.data : input.data, gamma.data, got.data,
                                          got_fp8.data, got_scale.data, stream),
          "q_norm_quant");
    check(cudaStreamSynchronize(stream), "q case");
    normed.add(1024, mismatches(ref.download<std::uint16_t>(1024), got.download<std::uint16_t>(1024)));
    fp8.add(1024, mismatches(ref_fp8.download<std::uint8_t>(1024), got_fp8.download<std::uint8_t>(1024)));
    scales.add(8, mismatches(ref_scale.download<std::uint8_t>(8), got_scale.download<std::uint8_t>(8)));
  }
  out.push_back(normed);
  out.push_back(fp8);
  out.push_back(scales);
}

// kv_norm_rope_quant against kv_norm_rope + the quant_kv cubin, with the RoPE
// table/cursor and host-position variants, in place and out of place.
void kv_cases(std::size_t count, cudaStream_t stream, std::vector<Tally>& out) {
  const auto driver = reinterpret_cast<CUstream>(stream);
  const Aot quant(e::attention_quant_kv_cubin, 448, 64, 4096);
  Rng rng{0x5eed0a14ULL};
  constexpr int positions = 128;
  Buffer input(512 * 2), gamma(512 * 2), table(positions * 32 * 2 * 4), cursor(8);
  Buffer ref(512 * 2), got(512 * 2), ref_nope(448 * 2), got_nope(448 * 2), ref_scale(7), got_scale(7);
  std::vector<float> cos_sin(positions * 32 * 2);
  for (auto& value : cos_sin) value = static_cast<float>(rng.uniform() * 2.0 - 1.0);
  table.upload(cos_sin);
  Tally kv{"kv_norm_rope_quant BF16 vs kv_norm_rope"};
  Tally nope{"kv_norm_rope_quant nope vs quant_kv cubin"};
  Tally scales{"kv_norm_rope_quant scales vs quant_kv cubin"};
  constexpr std::array<double, 6> sigma{1e-4, 0.03, 0.7, 6.0, 120.0, 5e4};
  for (std::size_t item = 0; item < count; ++item) {
    const bool in_place = item % 2 == 1, with_table = item % 3 != 0, with_cursor = item % 4 < 2;
    const int position = static_cast<int>(rng.next() % positions);
    std::vector<std::uint16_t> host(512), gain(512);
    const double sf = sigma[item % sigma.size()];
    for (auto& value : host) value = bf16_bits(static_cast<float>(rng.normal() * sf));
    for (auto& value : gain) value = bf16_bits(static_cast<float>(rng.normal() * 1.5));
    input.upload(host);
    gamma.upload(gain);
    cursor.upload(std::vector<std::uint64_t>{static_cast<std::uint64_t>(position)});
    check(cudaMemcpyAsync(ref.data, input.data, 512 * 2, cudaMemcpyDeviceToDevice, stream), "copy");
    check(cudaMemcpyAsync(got.data, input.data, 512 * 2, cudaMemcpyDeviceToDevice, stream), "copy");
    const void* frequencies = with_table ? table.data : nullptr;
    const void* device_cursor = with_cursor ? cursor.data : nullptr;
    check(mirage_deepseek_v4_kv_norm_rope(in_place ? ref.data : input.data, gamma.data, ref.data,
                                          frequencies, device_cursor, position, 0, stream),
          "kv_norm_rope");
    quant.launch(ref_scale.ptr(), ref.ptr(), ref_nope.ptr(), driver);
    check(mirage_deepseek_v4_kv_norm_rope_quant(in_place ? got.data : input.data, gamma.data,
                                                got.data, frequencies, device_cursor, position, 0,
                                                got_nope.data, got_scale.data, stream),
          "kv_norm_rope_quant");
    check(cudaStreamSynchronize(stream), "kv case");
    kv.add(512, mismatches(ref.download<std::uint16_t>(512), got.download<std::uint16_t>(512)));
    nope.add(448, mismatches(ref_nope.download<std::uint16_t>(448), got_nope.download<std::uint16_t>(448)));
    scales.add(7, mismatches(ref_scale.download<std::uint8_t>(7), got_scale.download<std::uint8_t>(7)));
  }
  out.push_back(kv);
  out.push_back(nope);
  out.push_back(scales);
}

// Per-launch cost of the cubin and the twin, back to back on one stream.
void benchmark(cudaStream_t stream) {
  const auto driver = reinterpret_cast<CUstream>(stream);
  const Aot hidden(e::quant_hidden_cubin, 4096, 128, 8192);
  const Aot kv(e::attention_quant_kv_cubin, 448, 64, 4096);
  Buffer input(8192 * 2), output(8192 * 2), scale(64);
  check(cudaMemsetAsync(input.data, 0x3c, input.bytes, stream), "memset");
  constexpr int launches = 2000;
  const auto time = [&](auto&& body) {
    for (int i = 0; i < 100; ++i) body();
    check(cudaStreamSynchronize(stream), "warmup");
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < launches; ++i) body();
    check(cudaStreamSynchronize(stream), "bench");
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
               .count() / launches;
  };
  const double aot_hidden = time([&] { hidden.launch(scale.ptr(), input.ptr(), output.ptr(), driver); });
  const double twin_hidden = time([&] {
    check(mirage_deepseek_v4_act_quant_row(input.data, output.data, scale.data, 4096, stream), "twin");
  });
  const double aot_kv = time([&] { kv.launch(scale.ptr(), input.ptr(), output.ptr(), driver); });
  const double twin_kv = time([&] {
    check(mirage_deepseek_v4_act_fake_quant_kv(input.data, output.data, scale.data, stream), "twin");
  });
  std::printf("bench us/launch (stream, back to back): quant_hidden cubin %.2f twin %.2f; "
              "quant_kv cubin %.2f twin %.2f\n", aot_hidden, twin_hidden, aot_kv, twin_kv);
}

}  // namespace

int main(int argc, char** argv) try {
  std::size_t cases = 1500;
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (argument.rfind("--cases=", 0) == 0) cases = std::stoul(argument.substr(8));
    else if (argument == "--bench") bench = true;
    else throw std::runtime_error("usage: act_quant_test [--cases=N] [--bench]");
  }
  check(cuInit(0), "cuInit");
  check(cudaSetDevice(0), "device");
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  bool ok = true;
  {
    const Frozen frozen;
    std::vector<Tally> tallies;
    row_cases(cases, stream, tallies);
    hc_cases(cases / 3, stream, tallies);
    q_cases(frozen, cases / 3, stream, tallies);
    kv_cases(cases / 3, stream, tallies);
    for (const auto& tally : tallies) {
      tally.print();
      ok = ok && tally.mismatched == 0;
    }
    if (bench) benchmark(stream);
  }
  check(cudaStreamDestroy(stream), "stream");
  std::printf("V4 act_quant twin/fusion bit-exact gate %s\n", ok ? "passed" : "FAILED");
  std::fflush(stdout);
  return ok ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "act_quant_test: %s\n", error.what());
  return 2;
}
