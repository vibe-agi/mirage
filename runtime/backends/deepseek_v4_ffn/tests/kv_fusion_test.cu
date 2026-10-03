// Bit-exact gate for the fused V4 attention glue in graph_glue.cu:
// head_norm_rope (= admitted deepseek_v4_head_rmsnorm + RoPE tail) and
// kv_norm_rope (= admitted deepseek_v4_weighted_rmsnorm(512) + RoPE tail).
// References are the frozen attention-aot-connected / layer-shell glue cubins
// exactly as the plugin loads them, followed by the RoPE the plugin used on
// each path: the graph_glue `rope` (device cursor) or the frozen
// deepseek_v4_base_rope / deepseek_v4_table_rope (host position). The glue
// sources recompiled in this TU serve as a further witness.
#include "deepseek_v4_attention_glue.hpp"
#include "deepseek_v4_layer0_glue.hpp"

#include "../../../experiments/deepseek_v4/attention_glue.cu"
#include "../../../experiments/deepseek_v4/layer0_glue.cu"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v4_graph_rope(
    void*, const void*, const void*, int, int, int, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_head_norm_rope(
    const void*, void*, void*, const void*, const void*, int, int, int,
    cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_kv_norm_rope(
    const void*, const void*, void*, const void*, const void*, int, int,
    cudaStream_t);

namespace {
namespace e = mirage::backends::deepseek_v4_ffn::embedded;
constexpr int head_dim = 512;
constexpr int table_positions = 128;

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

struct Frozen {
  CUmodule attention{}, shell{};
  CUfunction head_norm{}, weighted_norm{}, base_rope{}, table_rope{};
  Frozen() {
    check(cuModuleLoadData(&attention, e::attention_glue_cubin), "load attention glue cubin");
    check(cuModuleLoadData(&shell, e::layer0_glue_cubin), "load layer-shell glue cubin");
    check(cuModuleGetFunction(&head_norm, attention, "deepseek_v4_head_rmsnorm"), "head_rmsnorm");
    check(cuModuleGetFunction(&weighted_norm, attention, "deepseek_v4_weighted_rmsnorm"),
          "weighted_rmsnorm");
    check(cuModuleGetFunction(&base_rope, attention, "deepseek_v4_base_rope"), "base_rope");
    check(cuModuleGetFunction(&table_rope, shell, "deepseek_v4_table_rope"), "table_rope");
  }
  ~Frozen() {
    cuModuleUnload(shell);
    cuModuleUnload(attention);
  }
};

// Exactly the plugin's former launch geometry for the unfused admitted kernels.
void frozen_head_norm(const Frozen& f, CUdeviceptr values, CUdeviceptr scale, int heads,
                      CUstream stream) {
  std::array<void*, 3> args{&values, &values, &scale};
  check(cuLaunchKernel(f.head_norm, heads, 1, 1, 256, 1, 1, 0, stream, args.data(), nullptr),
        "frozen head_rmsnorm");
}
void frozen_weighted_norm(const Frozen& f, CUdeviceptr input, CUdeviceptr gamma,
                          CUdeviceptr output, CUstream stream) {
  int elements = head_dim;
  std::array<void*, 4> args{&input, &gamma, &output, &elements};
  check(cuLaunchKernel(f.weighted_norm, 1, 1, 1, 256, 1, 1, 0, stream, args.data(), nullptr),
        "frozen weighted_rmsnorm");
}
// Host-position RoPE of the serial path: frozen table_rope (compressed layers)
// or frozen base_rope (window layers), on ceil(heads*32/256) blocks.
void frozen_rope(const Frozen& f, CUdeviceptr values, CUdeviceptr table, int position, int heads,
                 int inverse, CUstream stream) {
  const unsigned blocks = static_cast<unsigned>((heads * 32 + 255) / 256);
  if (table) {
    std::array<void*, 5> args{&values, &table, &position, &heads, &inverse};
    check(cuLaunchKernel(f.table_rope, blocks, 1, 1, 256, 1, 1, 0, stream, args.data(), nullptr),
          "frozen table_rope");
  } else {
    std::array<void*, 4> args{&values, &position, &heads, &inverse};
    check(cuLaunchKernel(f.base_rope, blocks, 1, 1, 256, 1, 1, 0, stream, args.data(), nullptr),
          "frozen base_rope");
  }
}

template <class T>
std::size_t mismatches(const std::vector<T>& a, const std::vector<T>& b) {
  std::size_t count = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    count += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
  return count;
}

struct Tally {
  const char* name;
  std::size_t cases{}, failed_cases{}, values{}, mismatched{};
  void add(std::size_t count, std::size_t bad) {
    values += count;
    mismatched += bad;
    ++cases;
    failed_cases += bad != 0;
  }
  void print() const {
    std::printf("%-44s cases=%zu failed_cases=%zu values=%zu mismatched=%zu\n", name, cases,
                failed_cases, values, mismatched);
  }
};

std::vector<float> rope_table(Rng& rng) {
  // cos/sin of arbitrary phases: both sides only read the same table entries.
  std::vector<float> table(table_positions * 32 * 2);
  for (int position = 0; position < table_positions; ++position)
    for (int pair = 0; pair < 32; ++pair) {
      const double phase = rng.uniform() * 6.283185307179586;
      table[(position * 32 + pair) * 2] = static_cast<float>(std::cos(phase));
      table[(position * 32 + pair) * 2 + 1] = static_cast<float>(std::sin(phase));
    }
  return table;
}

struct Results {
  Tally head_graph{"fused head_norm+rope vs AOT+graph rope"};
  Tally head_serial{"fused head_norm+rope vs AOT+AOT rope"};
  Tally head_scale{"fused head scale vs AOT"};
  Tally head_source{"source head_rmsnorm+rope vs AOT"};
  Tally kv_graph{"fused kv_norm+rope vs AOT+graph rope"};
  Tally kv_serial{"fused kv_norm+rope vs AOT+AOT rope"};
  Tally kv_source{"source weighted_rmsnorm+rope vs AOT"};
};

void head_cases(const Frozen& frozen, std::size_t count, cudaStream_t stream, Results& out) {
  Rng rng{0x5eed0011ULL};
  const auto stream_driver = reinterpret_cast<CUstream>(stream);
  constexpr int max_heads = 64;
  Buffer input(max_heads * head_dim * 2), table(table_positions * 32 * 2 * 4), cursor(8);
  Buffer a(max_heads * head_dim * 2), b(max_heads * head_dim * 2), c(max_heads * head_dim * 2);
  Buffer d(max_heads * head_dim * 2), s(max_heads * head_dim * 2);
  Buffer scale_a(max_heads * 2), scale_c(max_heads * 2), scale_d(max_heads * 2);
  constexpr std::array<double, 7> sigma{1e-4, 0.02, 0.3, 1.0, 7.0, 90.0, 3e4};
  table.upload(rope_table(rng));
  for (std::size_t item = 0; item < count; ++item) {
    const bool extreme = item % 11 == 10;
    const int heads = item % 3 == 2 ? 64 : 32;
    const bool with_table = item % 2 == 0;
    const int position = static_cast<int>(rng.next() % table_positions);
    const std::size_t values = static_cast<std::size_t>(heads) * head_dim;
    std::vector<std::uint16_t> host(values);
    const double sf = sigma[item % sigma.size()];
    for (auto& value : host) {
      value = bf16_bits(static_cast<float>(rng.normal() * sf));
      if (extreme && rng.next() % 997 == 0) value = bf16_bits(rng.special());
    }
    input.upload(host);
    cursor.upload(std::vector<std::uint64_t>{static_cast<std::uint64_t>(position)});
    const CUdeviceptr table_ptr = with_table ? table.ptr() : 0;
    for (auto* target : {&a, &b, &c, &d, &s})
      check(cudaMemcpyAsync(target->data, input.data, values * 2, cudaMemcpyDeviceToDevice,
                            stream), "copy");
    // A: frozen head_rmsnorm + graph rope (graph path).
    frozen_head_norm(frozen, a.ptr(), scale_a.ptr(), heads, stream_driver);
    check(mirage_deepseek_v4_graph_rope(a.data, with_table ? table.data : nullptr, cursor.data,
                                        heads, 0, 1, stream), "graph rope");
    // B: frozen head_rmsnorm + frozen rope (serial path).
    frozen_head_norm(frozen, b.ptr(), scale_a.ptr(), heads, stream_driver);
    frozen_rope(frozen, b.ptr(), table_ptr, position, heads, 0, stream_driver);
    // C/D: fused, device cursor / host position.
    check(mirage_deepseek_v4_head_norm_rope(c.data, c.data, scale_c.data,
                                            with_table ? table.data : nullptr, cursor.data, -1,
                                            heads, 0, stream), "fused head cursor");
    check(mirage_deepseek_v4_head_norm_rope(d.data, d.data, scale_d.data,
                                            with_table ? table.data : nullptr, nullptr,
                                            position, heads, 0, stream), "fused head position");
    // S: glue sources recompiled in this TU.
    deepseek_v4_head_rmsnorm<<<heads, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(s.data), static_cast<__nv_bfloat16*>(s.data),
        static_cast<__nv_bfloat16*>(scale_d.data));
    if (with_table)
      deepseek_v4_table_rope<<<(heads * 32 + 255) / 256, 256, 0, stream>>>(
          static_cast<__nv_bfloat16*>(s.data), static_cast<const float*>(table.data), position,
          heads, 0);
    else
      deepseek_v4_base_rope<<<(heads * 32 + 255) / 256, 256, 0, stream>>>(
          static_cast<__nv_bfloat16*>(s.data), position, heads, 0);
    check(cudaGetLastError(), "source launches");
    check(cudaStreamSynchronize(stream), "head case");
    const auto ref_a = a.download<std::uint16_t>(values);
    const auto ref_b = b.download<std::uint16_t>(values);
    out.head_graph.add(values, mismatches(ref_a, c.download<std::uint16_t>(values)));
    out.head_serial.add(values, mismatches(ref_b, d.download<std::uint16_t>(values)));
    out.head_source.add(values, mismatches(ref_a, s.download<std::uint16_t>(values)) +
                                    mismatches(ref_a, ref_b));
    const auto scale_ref = scale_a.download<std::uint16_t>(static_cast<std::size_t>(heads));
    out.head_scale.add(static_cast<std::size_t>(heads) * 2,
                       mismatches(scale_ref, scale_c.download<std::uint16_t>(heads)) +
                           mismatches(scale_ref, scale_d.download<std::uint16_t>(heads)));
  }
}

void kv_cases(const Frozen& frozen, std::size_t count, cudaStream_t stream, Results& out) {
  Rng rng{0x5eed0012ULL};
  const auto stream_driver = reinterpret_cast<CUstream>(stream);
  Buffer input(head_dim * 2), gamma(head_dim * 2), table(table_positions * 32 * 2 * 4), cursor(8);
  Buffer a(head_dim * 2), b(head_dim * 2), c(head_dim * 2), d(head_dim * 2), s(head_dim * 2);
  Buffer inplace(head_dim * 2);
  constexpr std::array<double, 8> sigma{1e-5, 1e-3, 0.05, 0.5, 1.0, 12.0, 300.0, 1e18};
  table.upload(rope_table(rng));
  for (std::size_t item = 0; item < count; ++item) {
    const bool extreme = item % 13 == 12;
    const bool with_table = item % 2 == 1;
    const bool in_place = item % 5 == 4;
    const int position = static_cast<int>(rng.next() % table_positions);
    std::vector<std::uint16_t> host_input(head_dim), host_gamma(head_dim);
    const double sf = sigma[item % sigma.size()];
    for (auto& value : host_input) {
      value = bf16_bits(static_cast<float>(rng.normal() * sf));
      if (extreme && rng.next() % 499 == 0) value = bf16_bits(rng.special());
    }
    for (auto& value : host_gamma) {
      value = bf16_bits(static_cast<float>(1.0 + 0.3 * rng.normal()));
      if (extreme && rng.next() % 499 == 0) value = bf16_bits(rng.special());
    }
    input.upload(host_input);
    gamma.upload(host_gamma);
    cursor.upload(std::vector<std::uint64_t>{static_cast<std::uint64_t>(position)});
    const CUdeviceptr table_ptr = with_table ? table.ptr() : 0;
    // A: frozen weighted_rmsnorm + graph rope (graph path).
    frozen_weighted_norm(frozen, input.ptr(), gamma.ptr(), a.ptr(), stream_driver);
    check(mirage_deepseek_v4_graph_rope(a.data, with_table ? table.data : nullptr, cursor.data,
                                        1, 0, 1, stream), "graph rope");
    // B: frozen weighted_rmsnorm + frozen rope (serial path).
    frozen_weighted_norm(frozen, input.ptr(), gamma.ptr(), b.ptr(), stream_driver);
    frozen_rope(frozen, b.ptr(), table_ptr, position, 1, 0, stream_driver);
    // C/D: fused, device cursor / host position; D optionally in place.
    check(mirage_deepseek_v4_kv_norm_rope(input.data, gamma.data, c.data,
                                          with_table ? table.data : nullptr, cursor.data, -1, 0,
                                          stream), "fused kv cursor");
    void* d_source = input.data;
    void* d_target = d.data;
    if (in_place) {
      check(cudaMemcpyAsync(inplace.data, input.data, head_dim * 2, cudaMemcpyDeviceToDevice,
                            stream), "copy");
      d_source = d_target = inplace.data;
    }
    check(mirage_deepseek_v4_kv_norm_rope(d_source, gamma.data, d_target,
                                          with_table ? table.data : nullptr, nullptr, position,
                                          0, stream), "fused kv position");
    // S: glue sources recompiled in this TU.
    deepseek_v4_weighted_rmsnorm<<<1, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input.data),
        static_cast<const __nv_bfloat16*>(gamma.data), static_cast<__nv_bfloat16*>(s.data),
        head_dim);
    if (with_table)
      deepseek_v4_table_rope<<<1, 256, 0, stream>>>(
          static_cast<__nv_bfloat16*>(s.data), static_cast<const float*>(table.data), position,
          1, 0);
    else
      deepseek_v4_base_rope<<<1, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(s.data), position,
                                                  1, 0);
    check(cudaGetLastError(), "source launches");
    check(cudaStreamSynchronize(stream), "kv case");
    const auto ref_a = a.download<std::uint16_t>(head_dim);
    const auto ref_b = b.download<std::uint16_t>(head_dim);
    const Buffer& d_result = in_place ? inplace : d;
    out.kv_graph.add(head_dim, mismatches(ref_a, c.download<std::uint16_t>(head_dim)));
    out.kv_serial.add(head_dim, mismatches(ref_b, d_result.download<std::uint16_t>(head_dim)));
    out.kv_source.add(head_dim, mismatches(ref_a, s.download<std::uint16_t>(head_dim)) +
                                    mismatches(ref_a, ref_b));
  }
}

template <class Launch>
float per_launch_us(cudaStream_t stream, int iterations, Launch launch) {
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  for (int i = 0; i < 20; ++i) launch();
  check(cudaEventRecord(start, stream), "record");
  for (int i = 0; i < iterations; ++i) launch();
  check(cudaEventRecord(stop, stream), "record");
  check(cudaEventSynchronize(stop), "sync");
  float milliseconds = 0.0F;
  check(cudaEventElapsedTime(&milliseconds, start, stop), "elapsed");
  check(cudaEventDestroy(start), "event");
  check(cudaEventDestroy(stop), "event");
  return milliseconds * 1000.0F / static_cast<float>(iterations);
}

void benchmark(const Frozen& frozen, cudaStream_t stream) {
  const auto stream_driver = reinterpret_cast<CUstream>(stream);
  Buffer values(32 * head_dim * 2), scale(64), gamma(head_dim * 2), kv(head_dim * 2), cursor(8);
  Buffer table(table_positions * 32 * 2 * 4);
  check(cudaMemset(values.data, 0, values.bytes), "memset");
  check(cudaMemset(gamma.data, 0, gamma.bytes), "memset");
  check(cudaMemset(kv.data, 0, kv.bytes), "memset");
  check(cudaMemset(table.data, 0, table.bytes), "memset");
  check(cudaMemset(cursor.data, 0, cursor.bytes), "memset");
  constexpr int iterations = 400;
  const float old_head = per_launch_us(stream, iterations, [&] {
    frozen_head_norm(frozen, values.ptr(), scale.ptr(), 32, stream_driver);
    check(mirage_deepseek_v4_graph_rope(values.data, table.data, cursor.data, 32, 0, 1, stream),
          "graph rope");
  });
  const float new_head = per_launch_us(stream, iterations, [&] {
    check(mirage_deepseek_v4_head_norm_rope(values.data, values.data, scale.data, table.data,
                                            cursor.data, -1, 32, 0, stream), "fused");
  });
  const float old_kv = per_launch_us(stream, iterations, [&] {
    frozen_weighted_norm(frozen, kv.ptr(), gamma.ptr(), kv.ptr(), stream_driver);
    check(mirage_deepseek_v4_graph_rope(kv.data, table.data, cursor.data, 1, 0, 1, stream),
          "graph rope");
  });
  const float new_kv = per_launch_us(stream, iterations, [&] {
    check(mirage_deepseek_v4_kv_norm_rope(kv.data, gamma.data, kv.data, table.data, cursor.data,
                                          -1, 0, stream), "fused");
  });
  std::printf("stream-issued pair vs fused: head %.2f -> %.2f us, kv %.2f -> %.2f us\n",
              old_head, new_head, old_kv, new_kv);
}
}  // namespace

int main(int argc, char** argv) try {
  std::size_t cases = 2000;
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (argument.rfind("--cases=", 0) == 0) cases = std::stoul(argument.substr(8));
    else if (argument == "--bench") bench = true;
    else throw std::runtime_error("usage: kv_fusion_test [--cases=N] [--bench]");
  }
  check(cuInit(0), "cuInit");
  check(cudaSetDevice(0), "device");
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  Frozen frozen;
  Results results;
  head_cases(frozen, cases, stream, results);
  kv_cases(frozen, cases, stream, results);
  bool ok = true;
  for (const Tally* tally : {&results.head_graph, &results.head_serial, &results.head_scale,
                             &results.head_source, &results.kv_graph, &results.kv_serial,
                             &results.kv_source}) {
    tally->print();
    ok = ok && tally->mismatched == 0;
  }
  if (bench) benchmark(frozen, stream);
  check(cudaStreamDestroy(stream), "stream");
  std::printf("V4 attention glue fusion bit-exact gate %s\n", ok ? "passed" : "FAILED");
  std::fflush(stdout);
  return ok ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "kv_fusion_test: %s\n", error.what());
  return 2;
}
