// Bit-exact gate for the fused V4 HC glue in graph_glue.cu. The reference is
// the admitted hc-aot-connected AOT exactly as the plugin loads it (embedded
// glue/sinkhorn cubins), plus hc_glue.cu recompiled from source. Defining
// MIRAGE_HC_TEST_TILELANG_SOURCE="path/sinkhorn.cu" (with TileLang includes)
// also recompiles the generated sinkhorn source as a third witness.
#include "deepseek_v4_hc_glue.hpp"
#include "deepseek_v4_hc_sinkhorn.hpp"

#include "../../../experiments/deepseek_v4/hc_glue.cu"
#ifdef MIRAGE_HC_TEST_TILELANG_SOURCE
#include MIRAGE_HC_TEST_TILELANG_SOURCE
#endif

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v4_hc_scale_sinkhorn(
    const void*, void*, void*, const void*, const void*, void*, void*, void*,
    cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_hc_pre_norm(
    const void*, const void*, const void*, void*, cudaStream_t);

namespace {
namespace e = mirage::backends::deepseek_v4_ffn::embedded;
constexpr int hidden = 4096;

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
  float special() {
    constexpr std::array<std::uint32_t, 10> bits{
        0x00000000U, 0x80000000U, 0x7f800000U, 0xff800000U, 0x7fc00000U,
        0x00000001U, 0x807fffffU, 0x7f7f0000U, 0x5f000000U, 0x1f800000U};
    float value;
    const auto pick = bits[next() % bits.size()];
    std::memcpy(&value, &pick, sizeof(value));
    return value;
  }
};

std::uint16_t bf16_bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
  bits += 0x7fffU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}
float from_bf16(std::uint16_t value) {
  const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

struct Frozen {
  CUmodule glue{}, sinkhorn_module{};
  CUfunction scale_mixes{}, sinkhorn{}, pre{}, rmsnorm{};
  Frozen() {
    check(cuModuleLoadData(&glue, e::hc_glue_cubin), "load glue cubin");
    check(cuModuleLoadData(&sinkhorn_module, e::hc_sinkhorn_cubin), "load sinkhorn cubin");
    check(cuModuleGetFunction(&scale_mixes, glue, "deepseek_v4_hc_scale_mixes"), "scale_mixes");
    check(cuModuleGetFunction(&pre, glue, "deepseek_v4_hc_pre"), "hc_pre");
    check(cuModuleGetFunction(&rmsnorm, glue, "deepseek_v4_hc_rmsnorm4096"), "rmsnorm");
    check(cuModuleGetFunction(&sinkhorn, sinkhorn_module,
                              "hc_split_sinkhorn_kernel__kernel"), "sinkhorn");
    check(cuFuncSetAttribute(sinkhorn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 96),
          "sinkhorn smem");
  }
  ~Frozen() {
    cuModuleUnload(sinkhorn_module);
    cuModuleUnload(glue);
  }
};

// Exactly the plugin's launch geometry for the unfused admitted kernels.
void frozen_coeff(const Frozen& f, CUdeviceptr flat, CUdeviceptr mixes, CUdeviceptr rsqrt,
                  CUdeviceptr scale, CUdeviceptr base, CUdeviceptr pre, CUdeviceptr post,
                  CUdeviceptr comb, CUstream stream) {
  std::array<void*, 3> scale_args{&flat, &mixes, &rsqrt};
  check(cuLaunchKernel(f.scale_mixes, 1, 1, 1, 256, 1, 1, 0, stream, scale_args.data(), nullptr),
        "frozen scale_mixes");
  int rows = 1;
  std::array<void*, 7> sinkhorn_args{&comb, &base, &scale, &mixes, &post, &pre, &rows};
  check(cuLaunchKernel(f.sinkhorn, 1, 1, 1, 64, 1, 1, 96, stream, sinkhorn_args.data(), nullptr),
        "frozen sinkhorn");
}
void frozen_pre_norm(const Frozen& f, CUdeviceptr state, CUdeviceptr pre, CUdeviceptr scratch,
                     CUdeviceptr gamma, CUdeviceptr output, CUstream stream) {
  std::array<void*, 3> pre_args{&state, &pre, &scratch};
  std::array<void*, 3> norm_args{&scratch, &gamma, &output};
  check(cuLaunchKernel(f.pre, 16, 1, 1, 256, 1, 1, 0, stream, pre_args.data(), nullptr),
        "frozen hc_pre");
  check(cuLaunchKernel(f.rmsnorm, 1, 1, 1, 256, 1, 1, 0, stream, norm_args.data(), nullptr),
        "frozen rmsnorm");
}

CUdeviceptr ptr(const Buffer& buffer) { return reinterpret_cast<CUdeviceptr>(buffer.data); }

template <class T>
std::size_t mismatches(const std::vector<T>& a, const std::vector<T>& b) {
  std::size_t count = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    count += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
  return count;
}

struct Tally {
  std::size_t cases{}, failed_cases{}, values{}, mismatched{};
  void add(std::size_t count, std::size_t bad) {
    values += count;
    mismatched += bad;
  }
};

// One HC-coefficient case: scale_mixes + sinkhorn outputs and scratch.
Tally coefficient_cases(const Frozen& frozen, std::size_t count, cudaStream_t stream,
                        Tally* source) {
  Rng rng{0x5eed0001ULL};
  Buffer flat(16384 * 4), mixes_in(24 * 4), scale(3 * 4), base(24 * 4);
  Buffer mixes_a(24 * 4), rsqrt_a(4), pre_a(16), post_a(16), comb_a(64);
  Buffer mixes_b(24 * 4), rsqrt_b(4), pre_b(16), post_b(16), comb_b(64);
  Buffer mixes_c(24 * 4), rsqrt_c(4), pre_c(16), post_c(16), comb_c(64);
  constexpr std::array<double, 7> flat_sigma{1e-4, 0.02, 0.3, 1.0, 7.0, 90.0, 3e4};
  constexpr std::array<double, 7> mix_sigma{1e-3, 0.1, 1.0, 5.0, 40.0, 400.0, 1e5};
  Tally tally;
  const auto stream_driver = reinterpret_cast<CUstream>(stream);
  for (std::size_t item = 0; item < count; ++item) {
    const bool extreme = item % 11 == 10;
    std::vector<float> host_flat(16384), host_mixes(24), host_scale(3), host_base(24);
    const double sf = flat_sigma[item % flat_sigma.size()];
    for (auto& value : host_flat) {
      value = from_bf16(bf16_bits(static_cast<float>(rng.normal() * sf)));
      if (extreme && rng.next() % 997 == 0) value = from_bf16(bf16_bits(rng.special()));
    }
    // Real mixes are dot products of the same flat state (they scale with it).
    const double sm = mix_sigma[(item / 7) % mix_sigma.size()] * std::max(sf, 1e-3);
    for (auto& value : host_mixes) value = static_cast<float>(rng.normal() * sm);
    for (auto& value : host_scale) value = static_cast<float>(rng.uniform() * 4.0 + 1e-3);
    for (auto& value : host_base) value = static_cast<float>(rng.normal() * 2.0);
    if (extreme) {
      host_mixes[rng.next() % 24] = rng.special();
      host_scale[rng.next() % 3] = static_cast<float>(rng.normal() * 50.0);
      host_base[rng.next() % 24] = rng.special();
    }
    flat.upload(host_flat);
    scale.upload(host_scale);
    base.upload(host_base);
    for (auto* target : {&mixes_a, &mixes_b, &mixes_c}) target->upload(host_mixes);
    frozen_coeff(frozen, ptr(flat), ptr(mixes_a), ptr(rsqrt_a), ptr(scale), ptr(base),
                 ptr(pre_a), ptr(post_a), ptr(comb_a), stream_driver);
    check(mirage_deepseek_v4_hc_scale_sinkhorn(
              flat.data, mixes_b.data, rsqrt_b.data, scale.data, base.data, pre_b.data,
              post_b.data, comb_b.data, stream), "fused scale/sinkhorn");
    deepseek_v4_hc_scale_mixes<<<1, 256, 0, stream>>>(
        static_cast<const float*>(flat.data), static_cast<float*>(mixes_c.data),
        static_cast<float*>(rsqrt_c.data));
#ifdef MIRAGE_HC_TEST_TILELANG_SOURCE
    hc_split_sinkhorn_kernel__kernel<<<1, 64, 96, stream>>>(
        static_cast<float*>(comb_c.data), static_cast<const float*>(base.data),
        static_cast<const float*>(scale.data), static_cast<const float*>(mixes_c.data),
        static_cast<float*>(post_c.data), static_cast<float*>(pre_c.data), 1);
#endif
    check(cudaGetLastError(), "source launches");
    check(cudaStreamSynchronize(stream), "coefficient case");
    const std::array<std::pair<const Buffer*, const Buffer*>, 5> pairs{{
        {&mixes_a, &mixes_b}, {&rsqrt_a, &rsqrt_b}, {&pre_a, &pre_b},
        {&post_a, &post_b}, {&comb_a, &comb_b}}};
    constexpr std::array<std::size_t, 5> counts{24, 1, 4, 4, 16};
    std::size_t case_bad = 0;
    for (std::size_t i = 0; i < pairs.size(); ++i) {
      const auto bad = mismatches(pairs[i].first->download<std::uint32_t>(counts[i]),
                                  pairs[i].second->download<std::uint32_t>(counts[i]));
      tally.add(counts[i], bad);
      case_bad += bad;
    }
    ++tally.cases;
    tally.failed_cases += case_bad != 0;
    if (source) {
      std::size_t source_bad = 0, source_values = 0;
#ifdef MIRAGE_HC_TEST_TILELANG_SOURCE
      const std::array<std::pair<const Buffer*, const Buffer*>, 5> witness{{
          {&mixes_a, &mixes_c}, {&rsqrt_a, &rsqrt_c}, {&pre_a, &pre_c},
          {&post_a, &post_c}, {&comb_a, &comb_c}}};
      for (std::size_t i = 0; i < witness.size(); ++i) {
        source_bad += mismatches(witness[i].first->download<std::uint32_t>(counts[i]),
                                 witness[i].second->download<std::uint32_t>(counts[i]));
        source_values += counts[i];
      }
#else
      source_bad += mismatches(mixes_a.download<std::uint32_t>(24),
                               mixes_c.download<std::uint32_t>(24)) +
                    mismatches(rsqrt_a.download<std::uint32_t>(1),
                               rsqrt_c.download<std::uint32_t>(1));
      source_values += 25;
#endif
      source->add(source_values, source_bad);
      ++source->cases;
      source->failed_cases += source_bad != 0;
    }
  }
  return tally;
}

Tally pre_norm_cases(const Frozen& frozen, std::size_t count, cudaStream_t stream,
                     Tally* source) {
  Rng rng{0x5eed0002ULL};
  Buffer state(4 * hidden * 2), pre(16), gamma(hidden * 2), scratch(hidden * 2);
  Buffer out_a(hidden * 2), out_b(hidden * 2), out_c(hidden * 2), scratch_c(hidden * 2);
  constexpr std::array<double, 8> sigma{1e-5, 1e-3, 0.05, 0.5, 1.0, 12.0, 300.0, 1e18};
  Tally tally;
  const auto stream_driver = reinterpret_cast<CUstream>(stream);
  for (std::size_t item = 0; item < count; ++item) {
    const bool extreme = item % 13 == 12;
    std::vector<std::uint16_t> host_state(4 * hidden), host_gamma(hidden);
    std::vector<float> host_pre(4);
    const double s = sigma[item % sigma.size()];
    for (auto& value : host_state) {
      value = bf16_bits(static_cast<float>(rng.normal() * s));
      if (extreme && rng.next() % 1499 == 0) value = bf16_bits(rng.special());
    }
    for (auto& value : host_gamma) {
      value = bf16_bits(static_cast<float>(1.0 + 0.3 * rng.normal()));
      if (extreme && rng.next() % 1499 == 0) value = bf16_bits(rng.special());
    }
    for (auto& value : host_pre) {
      // Production pre = sigmoid(...) + 1e-6; cover the full range as well.
      const double z = rng.normal() * 3.0;
      value = item % 5 == 4 ? static_cast<float>(rng.normal() * 4.0)
                            : static_cast<float>(1.0 / (1.0 + std::exp(-z)) + 1e-6);
    }
    if (extreme) host_pre[rng.next() % 4] = rng.special();
    state.upload(host_state);
    gamma.upload(host_gamma);
    pre.upload(host_pre);
    frozen_pre_norm(frozen, ptr(state), ptr(pre), ptr(scratch), ptr(gamma), ptr(out_a),
                    stream_driver);
    check(mirage_deepseek_v4_hc_pre_norm(state.data, pre.data, gamma.data, out_b.data, stream),
          "fused pre/norm");
    deepseek_v4_hc_pre<<<16, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(state.data), static_cast<const float*>(pre.data),
        static_cast<__nv_bfloat16*>(scratch_c.data));
    deepseek_v4_hc_rmsnorm4096<<<1, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(scratch_c.data),
        static_cast<const __nv_bfloat16*>(gamma.data), static_cast<__nv_bfloat16*>(out_c.data));
    check(cudaGetLastError(), "source launches");
    check(cudaStreamSynchronize(stream), "pre/norm case");
    const auto reference = out_a.download<std::uint16_t>(hidden);
    const auto bad = mismatches(reference, out_b.download<std::uint16_t>(hidden));
    tally.add(hidden, bad);
    ++tally.cases;
    tally.failed_cases += bad != 0;
    if (source) {
      const auto source_bad = mismatches(reference, out_c.download<std::uint16_t>(hidden));
      source->add(hidden, source_bad);
      ++source->cases;
      source->failed_cases += source_bad != 0;
    }
  }
  return tally;
}

template <class Launch>
float per_iteration_us(cudaStream_t stream, int iterations, Launch launch, bool graph) {
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  float milliseconds = 0.0F;
  if (graph) {
    cudaGraph_t captured{};
    cudaGraphExec_t executable{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    for (int i = 0; i < iterations; ++i) launch();
    check(cudaStreamEndCapture(stream, &captured), "end capture");
    check(cudaGraphInstantiate(&executable, captured, 0), "instantiate");
    check(cudaGraphLaunch(executable, stream), "warm graph");
    check(cudaStreamSynchronize(stream), "warm sync");
    check(cudaEventRecord(start, stream), "record");
    for (int repeat = 0; repeat < 5; ++repeat) check(cudaGraphLaunch(executable, stream), "graph");
    check(cudaEventRecord(stop, stream), "record");
    check(cudaEventSynchronize(stop), "sync");
    check(cudaEventElapsedTime(&milliseconds, start, stop), "elapsed");
    milliseconds /= 5.0F;
    cudaGraphExecDestroy(executable);
    cudaGraphDestroy(captured);
  } else {
    for (int i = 0; i < 50; ++i) launch();
    check(cudaEventRecord(start, stream), "record");
    for (int i = 0; i < iterations; ++i) launch();
    check(cudaEventRecord(stop, stream), "record");
    check(cudaEventSynchronize(stop), "sync");
    check(cudaEventElapsedTime(&milliseconds, start, stop), "elapsed");
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return milliseconds * 1000.0F / static_cast<float>(iterations);
}

void benchmark(const Frozen& frozen, cudaStream_t stream) {
  Buffer flat(16384 * 4), mixes(24 * 4), rsqrt(4), scale(3 * 4), base(24 * 4);
  Buffer pre(16), post(16), comb(64), state(4 * hidden * 2), gamma(hidden * 2);
  Buffer scratch(hidden * 2), output(hidden * 2);
  check(cudaMemset(flat.data, 0x3c, flat.bytes), "memset");
  check(cudaMemset(mixes.data, 0x3c, mixes.bytes), "memset");
  check(cudaMemset(scale.data, 0x3c, scale.bytes), "memset");
  check(cudaMemset(base.data, 0x3c, base.bytes), "memset");
  check(cudaMemset(pre.data, 0x3c, pre.bytes), "memset");
  check(cudaMemset(state.data, 0x3c, state.bytes), "memset");
  check(cudaMemset(gamma.data, 0x3c, gamma.bytes), "memset");
  const auto s = reinterpret_cast<CUstream>(stream);
  const auto old_coeff = [&] {
    frozen_coeff(frozen, ptr(flat), ptr(mixes), ptr(rsqrt), ptr(scale), ptr(base), ptr(pre),
                 ptr(post), ptr(comb), s);
  };
  const auto new_coeff = [&] {
    check(mirage_deepseek_v4_hc_scale_sinkhorn(flat.data, mixes.data, rsqrt.data, scale.data,
                                               base.data, pre.data, post.data, comb.data, stream),
          "fused");
  };
  const auto old_norm = [&] {
    frozen_pre_norm(frozen, ptr(state), ptr(pre), ptr(scratch), ptr(gamma), ptr(output), s);
  };
  const auto new_norm = [&] {
    check(mirage_deepseek_v4_hc_pre_norm(state.data, pre.data, gamma.data, output.data, stream),
          "fused");
  };
  for (const bool graph : {false, true}) {
    const int n = graph ? 200 : 2000;
    std::printf("bench %-6s scale_mixes+sinkhorn old=%.2fus new=%.2fus | "
                "hc_pre+rmsnorm old=%.2fus new=%.2fus\n",
                graph ? "graph" : "stream", per_iteration_us(stream, n, old_coeff, graph),
                per_iteration_us(stream, n, new_coeff, graph),
                per_iteration_us(stream, n, old_norm, graph),
                per_iteration_us(stream, n, new_norm, graph));
  }
  // Production operands arrive from DRAM, not a warm L2: flush before each sample.
  Buffer flush(128ULL << 20);
  const auto cold_us = [&](const auto& launch) {
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
    float total = 0.0F;
    constexpr int samples = 200;
    for (int i = 0; i < samples; ++i) {
      check(cudaMemsetAsync(flush.data, i & 0xff, flush.bytes, stream), "flush");
      check(cudaEventRecord(start, stream), "record");
      launch();
      check(cudaEventRecord(stop, stream), "record");
      check(cudaEventSynchronize(stop), "sync");
      float milliseconds = 0.0F;
      check(cudaEventElapsedTime(&milliseconds, start, stop), "elapsed");
      total += milliseconds;
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return total * 1000.0F / samples;
  };
  std::printf("bench cold   scale_mixes+sinkhorn old=%.2fus new=%.2fus | "
              "hc_pre+rmsnorm old=%.2fus new=%.2fus\n",
              cold_us(old_coeff), cold_us(new_coeff), cold_us(old_norm), cold_us(new_norm));
}

}  // namespace

int main(int argc, char** argv) try {
  bool bench = false;
  std::size_t cases = 3000;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--bench") bench = true;
    else if (arg.starts_with("--cases=")) cases = std::stoul(std::string(arg.substr(8)));
    else throw std::runtime_error("usage: hc_fusion_test [--cases=N] [--bench]");
  }
  check(cudaFree(nullptr), "context");
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  bool ok = true;
  {
    const Frozen frozen;
    Tally coefficient_source, norm_source;
    const auto coefficient = coefficient_cases(frozen, cases, stream, &coefficient_source);
    const auto norm = pre_norm_cases(frozen, cases, stream, &norm_source);
    const auto report = [&](const char* name, const Tally& value) {
      std::printf("%-34s cases=%zu failed_cases=%zu values=%zu mismatched=%zu\n", name,
                  value.cases, value.failed_cases, value.values, value.mismatched);
      ok = ok && value.cases != 0 && value.failed_cases == 0 && value.mismatched == 0;
    };
    report("fused scale_mixes+sinkhorn vs AOT", coefficient);
    report("fused hc_pre+rmsnorm vs AOT", norm);
#ifdef MIRAGE_HC_TEST_TILELANG_SOURCE
    report("source scale_mixes+sinkhorn vs AOT", coefficient_source);
#else
    report("source scale_mixes vs AOT", coefficient_source);
#endif
    report("source hc_pre+rmsnorm vs AOT", norm_source);
    if (bench) benchmark(frozen, stream);
  }
  check(cudaStreamDestroy(stream), "stream destroy");
  std::puts(ok ? "V4 HC fusion bit-exact gate passed" : "V4 HC fusion bit-exact gate FAILED");
  return ok ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "hc_fusion_test: %s\n", error.what());
  return 1;
}
