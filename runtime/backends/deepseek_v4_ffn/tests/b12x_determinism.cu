// Run-to-run determinism stress for the frozen B12X packed-TP2 W4A16 MoE
// kernels (fused + Top-K sum) exactly as launch_tp_shard drives them: one
// shared workspace (fc/activated/fc1/fc2 scratch, locks) reused by every
// launch. Two different (hidden, routes, weights) inputs alternate, so a launch
// that consumes stale scratch left by the other input produces a visibly
// different output. Every output is compared bit for bit on the device with
// its input's first result.
//
// usage: b12x_determinism LAYER_DIR ITERATIONS [SEED]
//   LAYER_DIR holds w13.i32, w13_scale.u8, w13_global_scale.f32, w2.i32,
//   w2_scale.u8, w2_global_scale.f32 of one layer and one TP rank.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "deepseek_v4_w4a16_m1_e256_i1024_fused.h"
#include "deepseek_v4_w4a16_m1_e256_i1024_sum.h"

namespace {
constexpr std::size_t hidden = 4096, top_k = 6, experts = 256;

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

struct Device {
  void* value{};
  explicit Device(std::size_t bytes) { check(cudaMalloc(&value, bytes), "cudaMalloc"); }
  Device(const std::filesystem::path& path, std::size_t bytes) : Device(bytes) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream || static_cast<std::size_t>(stream.tellg()) != bytes)
      throw std::runtime_error("artifact size differs: " + path.string());
    std::vector<char> host(bytes);
    stream.seekg(0);
    if (!stream.read(host.data(), static_cast<std::streamsize>(bytes)))
      throw std::runtime_error("artifact read failed: " + path.string());
    check(cudaMemcpy(value, host.data(), bytes, cudaMemcpyHostToDevice), "upload");
  }
  ~Device() { cudaFree(value); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  template <class T> T* as() const { return static_cast<T*>(value); }
};

struct Rng {
  std::uint64_t state;
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
};

std::uint16_t bf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fffU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}

// Differing elements of launch `slot` (one CTA per 1024 elements).
__global__ void compare(const std::uint16_t* output, const std::uint16_t* reference,
                        unsigned* differing, unsigned slot) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < hidden && output[index] != reference[index]) atomicAdd(&differing[slot], 1U);
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc < 3 || argc > 4)
    throw std::runtime_error("usage: b12x_determinism LAYER_DIR ITERATIONS [SEED]");
  const std::filesystem::path layer(argv[1]);
  const unsigned iterations = static_cast<unsigned>(std::stoul(argv[2]));
  Rng rng{argc == 4 ? std::stoull(argv[3]) : 0x5eedb12bULL};
  constexpr std::size_t w13_bytes = 1'073'741'824, w13_scale_bytes = 67'108'864;
  constexpr std::size_t w2_bytes = 536'870'912, w2_scale_bytes = 33'554'432;
  Device w13(layer / "w13.i32", w13_bytes), w13_scale(layer / "w13_scale.u8", w13_scale_bytes);
  Device w13_global(layer / "w13_global_scale.f32", 1024);
  Device w2(layer / "w2.i32", w2_bytes), w2_scale(layer / "w2_scale.u8", w2_scale_bytes);
  Device w2_global(layer / "w2_global_scale.f32", 1024);
  // The Plugin's TpWorkspace footprint; one set shared by every launch.
  Device fc(top_k * hidden * 2), activated(top_k * 1024 * 2);
  Device fc1_scratch(196'608 * 4), fc2_scratch(393'216 * 4), locks(194 * 4);
  check(cudaMemset(locks.value, 0, 194 * 4), "clear locks");
  // Two inputs: hidden (BF16, N(0, 1) scaled), six distinct routes, weights.
  std::array<std::unique_ptr<Device>, 2> input, routes, weights, output, reference;
  for (int which = 0; which < 2; ++which) {
    std::vector<std::uint16_t> host(hidden);
    for (auto& value : host) value = bf16(static_cast<float>((rng.uniform() * 2.0 - 1.0) * 3.0));
    std::array<std::int32_t, top_k> ids{};
    for (std::size_t k = 0; k < top_k; ++k) {
      for (bool fresh = false; !fresh;) {
        ids[k] = static_cast<std::int32_t>(rng.next() % experts);
        fresh = true;
        for (std::size_t prior = 0; prior < k; ++prior) fresh = fresh && ids[prior] != ids[k];
      }
    }
    std::array<float, top_k> route_weights{};
    for (auto& value : route_weights) value = static_cast<float>(0.05 + rng.uniform() * 0.3);
    input[which] = std::make_unique<Device>(hidden * 2);
    routes[which] = std::make_unique<Device>(sizeof(ids));
    weights[which] = std::make_unique<Device>(sizeof(route_weights));
    output[which] = std::make_unique<Device>(hidden * 2);
    reference[which] = std::make_unique<Device>(hidden * 2);
    check(cudaMemcpy(input[which]->value, host.data(), hidden * 2, cudaMemcpyHostToDevice), "hidden");
    check(cudaMemcpy(routes[which]->value, ids.data(), sizeof(ids), cudaMemcpyHostToDevice), "routes");
    check(cudaMemcpy(weights[which]->value, route_weights.data(), sizeof(route_weights),
                     cudaMemcpyHostToDevice), "weights");
  }
  Device differing(static_cast<std::size_t>(iterations) * 4);
  check(cudaMemset(differing.value, 0, static_cast<std::size_t>(iterations) * 4), "clear counts");

  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Kernel_Module_t fused{};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_Kernel_Module_t sum{};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Kernel_Module_Load(&fused);
  mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_Kernel_Module_Load(&sum);
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w13_i32_flat_t w13_arg{w13.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w2_i32_flat_t w2_arg{w2.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc1_bf16_flat_t fc1_arg{fc.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_activated_bf16_flat_t activated_arg{activated.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc2_bf16_flat_t fc2_arg{fc.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w13_scales_i32_flat_t w13_scale_arg{w13_scale.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w2_scales_i32_flat_t w2_scale_arg{w2_scale.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w13_global_scale_t w13_global_arg{w13_global.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w2_global_scale_t w2_global_arg{w2_global.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc1_c_tmp_f32_flat_t fc1_scratch_arg{fc1_scratch.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc2_c_tmp_f32_flat_t fc2_scratch_arg{fc2_scratch.value};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_locks_i32_flat_t locks_arg{locks.value};
  const auto launch = [&](int which, void* out) {
    void* ids = routes[which]->value;
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_packed_route_indices_t route_arg{ids};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_block_expert_ids_t expert_arg{ids};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_packed_route_count_t count_arg{ids};
    if (cute_dsl_mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_wrapper(
            &fused, input[which]->value, &w13_arg, &w2_arg, &fc1_arg, &activated_arg, &fc2_arg,
            &w13_scale_arg, &w2_scale_arg, &w13_global_arg, &w2_global_arg, &route_arg,
            &expert_arg, &count_arg, weights[which]->value, &fc1_scratch_arg, &fc2_scratch_arg,
            &locks_arg, 1, 144, stream) != 0 ||
        cute_dsl_mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_wrapper(&sum, fc.value, out, 1,
                                                                    stream) != 0)
      throw std::runtime_error("B12X launch failed");
  };
  for (int which = 0; which < 2; ++which) launch(which, reference[which]->value);
  check(cudaStreamSynchronize(stream), "reference");
  for (unsigned iteration = 0; iteration < iterations; ++iteration) {
    const int which = static_cast<int>(iteration & 1U);
    launch(which, output[which]->value);
    compare<<<hidden / 1024, 1024, 0, stream>>>(output[which]->as<std::uint16_t>(),
                                                 reference[which]->as<std::uint16_t>(),
                                                 differing.as<unsigned>(), iteration);
    if (iteration % 4096 == 4095) check(cudaStreamSynchronize(stream), "progress");
  }
  check(cudaStreamSynchronize(stream), "stress");
  std::vector<unsigned> counts(iterations);
  check(cudaMemcpy(counts.data(), differing.value, counts.size() * 4, cudaMemcpyDeviceToHost),
        "counts");
  unsigned bad = 0, worst = 0, first = iterations;
  for (unsigned iteration = 0; iteration < iterations; ++iteration)
    if (counts[iteration]) {
      ++bad;
      worst = std::max(worst, counts[iteration]);
      first = std::min(first, iteration);
    }
  std::printf("b12x_determinism layer=%s iterations=%u bad_launches=%u worst_differing_elements=%u "
              "first_bad=%d\n", layer.filename().c_str(), iterations, bad, worst,
              bad ? static_cast<int>(first) : -1);
  mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_Kernel_Module_Unload(&sum);
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Kernel_Module_Unload(&fused);
  check(cudaStreamDestroy(stream), "stream");
  return bad ? 3 : 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "b12x_determinism: %s\n", error.what());
  return 2;
}
