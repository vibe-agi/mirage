// Microbenchmark of the device-routed colsplit4 decode layer (one rank, one
// token, random blocks): the GPU time of prepare_route, act_quant, the routed
// up GEMVs, the SwiGLU, the shared up, rebuild+quant, the down fold, the
// shared down and unpack, with the effective weight bandwidth of the GEMVs.
// No collectives (the gathers are skipped: the staging/pack hold this rank's
// part only, which is all the kernels read on one rank). Random data: the
// arithmetic is not checked here (the colsplit4 test is the gate); only time.
//
//   mirage_deepseek_v41_colsplit4_bench [rank=0] [iterations=200]
#include "mxfp4_colsplit_v41.cuh"
#include "mirage/backends/deepseek_v41_ffn/mxfp4_colsplit.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace k = mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4;
namespace mx = mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4;

#define CHECK(call)                                                                              \
  do {                                                                                           \
    const cudaError_t status_ = (call);                                                          \
    if (status_ != cudaSuccess) {                                                                \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(status_)); \
      std::exit(1);                                                                              \
    }                                                                                            \
  } while (false)

namespace {
void* device_random(std::size_t bytes, std::mt19937_64& rng, bool scales = false) {
  std::vector<std::uint8_t> host(bytes);
  for (auto& byte : host) byte = scales ? static_cast<std::uint8_t>(120 + (rng() % 16)) : static_cast<std::uint8_t>(rng());
  void* device{};
  CHECK(cudaMalloc(&device, bytes));
  CHECK(cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice));
  return device;
}
double median(std::vector<float> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}
}  // namespace

int main(int argc, char** argv) {
  const unsigned rank = argc > 1 ? static_cast<unsigned>(std::atoi(argv[1])) : 0U;
  const int iterations = argc > 2 ? std::atoi(argv[2]) : 200;
  std::mt19937_64 rng(1017);
  constexpr std::size_t kExperts = 384, kTopK = 6;
  // 64 distinct blocks (320 MB, well past L2) in a 384-entry table; every
  // iteration routes to a different sextet (scales in a sane UE8M0 range so
  // the sums stay finite), so the weights stream from DRAM as in serving.
  constexpr std::size_t kBlocks = 64, kSets = kExperts / kTopK;
  std::vector<void*> blocks(kBlocks);
  for (auto& block : blocks) {
    block = device_random(mx::slot_bytes, rng);
    for (std::size_t view = 1; view < 6; view += 2) {
      std::vector<std::uint8_t> scale(mx::view_bytes(view, rank));
      for (auto& byte : scale) byte = static_cast<std::uint8_t>(120 + (rng() % 16));
      CHECK(cudaMemcpy(static_cast<std::uint8_t*>(block) + mx::view_offset(view, rank), scale.data(), scale.size(),
                       cudaMemcpyHostToDevice));
    }
  }
  std::vector<const void*> table(kExperts);
  for (std::size_t expert = 0; expert < kExperts; ++expert) table[expert] = blocks[expert % kBlocks];
  const void** device_table{};
  CHECK(cudaMalloc(&device_table, kExperts * sizeof(void*)));
  CHECK(cudaMemcpy(device_table, table.data(), kExperts * sizeof(void*), cudaMemcpyHostToDevice));
  std::vector<std::int32_t> ids(kSets * kTopK);
  for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<std::int32_t>((i * 7) % kExperts);
  for (std::size_t set = 0; set < kSets; ++set)  // keep every sextet's ids distinct
    for (std::size_t a = 0; a < kTopK; ++a)
      for (std::size_t b = 0; b < a; ++b)
        if (ids[set * kTopK + a] == ids[set * kTopK + b]) ids[set * kTopK + a] = static_cast<std::int32_t>((ids[set * kTopK + a] + 1) % kExperts);
  std::int32_t* route_ids{};
  CHECK(cudaMalloc(&route_ids, ids.size() * sizeof(std::int32_t)));
  CHECK(cudaMemcpy(route_ids, ids.data(), ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
  std::array<float, kTopK> weights_host{0.3F, 0.2F, 0.15F, 0.15F, 0.1F, 0.1F};
  float* route_weights{};
  CHECK(cudaMalloc(&route_weights, sizeof(weights_host)));
  CHECK(cudaMemcpy(route_weights, weights_host.data(), sizeof(weights_host), cudaMemcpyHostToDevice));
  std::vector<std::uint16_t> hidden_host(5120);
  for (auto& value : hidden_host) value = static_cast<std::uint16_t>(0x3c00 + (rng() % 0x400));  // ~1..2
  __nv_bfloat16* hidden{};
  CHECK(cudaMalloc(&hidden, 5120 * 2));
  CHECK(cudaMemcpy(hidden, hidden_host.data(), 5120 * 2, cudaMemcpyHostToDevice));
  // The shared Expert's six operands (FP8 weights, UE8M0 scales).
  // Eight shared-Expert operand sets (8 x 24 MB), rotated per iteration.
  const std::array<std::size_t, 6> operand_bytes{2304UL * 5120, 72UL * 160, 5120UL * 2304, 160UL * 72, 2304UL * 5120,
                                                 72UL * 160};
  constexpr std::size_t kShared = 8;
  std::vector<k::SharedWeights> shared_sets(kShared);
  for (auto& set : shared_sets) {
    std::array<void*, 6> operands{};
    for (std::size_t i = 0; i < 6; ++i) operands[i] = device_random(operand_bytes[i], rng, i % 2 == 1);
    set = k::SharedWeights{operands[0], operands[1], operands[2], operands[3], operands[4], operands[5]};
  }
  void* workspace{};
  CHECK(cudaMalloc(&workspace, 91'392));
  unsigned* status{};
  CHECK(cudaMalloc(&status, sizeof(unsigned)));
  CHECK(cudaMemset(status, 0, sizeof(unsigned)));
  float* partial{};
  CHECK(cudaMalloc(&partial, 5120 * 4));
  __nv_bfloat16* shared_output{};
  CHECK(cudaMalloc(&shared_output, 5120 * 2));
  cudaStream_t stream{};
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::array<cudaEvent_t, 10> events{};
  for (auto& event : events) CHECK(cudaEventCreate(&event));
  // Event order: 0 start, 1 prepare_route, 2 act_quant, 3 up gemv, 4 swiglu, 5 shared_up,
  //              6 rebuild+quant, 7 down fold, 8 shared down, 9 unpack.
  const char* names[9]{"prepare_route", "act_quant", "up_gemv", "swiglu", "shared_up", "rebuild_quant",
                       "down_fold", "shared_down", "unpack"};
  std::array<std::vector<float>, 9> samples{};
  float* target = k::pack(workspace) + rank * k::output_words(true);
  for (int iteration = -20; iteration < iterations; ++iteration) {
    const auto set = static_cast<std::size_t>(iteration + 20);
    const k::SharedWeights& shared = shared_sets[set % kShared];
    const std::int32_t* step_ids = route_ids + (set % kSets) * kTopK;
    CHECK(cudaEventRecord(events[0], stream));
    CHECK(k::prepare_route(step_ids, device_table, rank, workspace, status, stream));
    CHECK(cudaEventRecord(events[1], stream));
    CHECK(k::up_routed(hidden, route_weights, rank, &shared, workspace, stream, events.data() + 2));
    CHECK(cudaEventRecord(events[5], stream));
    CHECK(k::down_routed(rank, &shared, workspace, target, status, stream, events.data() + 6));
    CHECK(cudaEventRecord(events[8], stream));
    CHECK(k::unpack(k::pack(workspace), partial, shared_output, stream));
    CHECK(cudaEventRecord(events[9], stream));
    CHECK(cudaStreamSynchronize(stream));
    if (iteration < 0) continue;
    for (std::size_t phase = 0; phase < 9; ++phase) {
      float ms{};
      CHECK(cudaEventElapsedTime(&ms, events[phase], events[phase + 1]));
      samples[phase].push_back(ms * 1000.0F);
    }
  }
  unsigned observed{};
  CHECK(cudaMemcpy(&observed, status, sizeof(observed), cudaMemcpyDeviceToHost));
  const double up_bytes = 2.0 * kTopK * (mx::view_bytes(0, rank) + mx::view_bytes(1, rank)) / 2.0 * 2.0;
  const double down_bytes = static_cast<double>(kTopK) * (mx::view_bytes(2, rank) + mx::view_bytes(3, rank));
  double total = 0;
  std::printf("rank %u, %d iterations, status=%u, MIRAGE_V41_ROUTED_PREFETCH=%s\n", rank, iterations, observed,
              std::getenv("MIRAGE_V41_ROUTED_PREFETCH") ? std::getenv("MIRAGE_V41_ROUTED_PREFETCH") : "(default 2,2)");
  for (std::size_t phase = 0; phase < 9; ++phase) {
    const auto us = median(samples[phase]);
    total += us;
    std::printf("  %-14s %8.1f us", names[phase], us);
    if (phase == 2) std::printf("  (%.1f MB, %.0f GB/s)", up_bytes / 1e6, up_bytes / us / 1e3);
    if (phase == 6) std::printf("  (%.1f MB, %.0f GB/s)", down_bytes / 1e6, down_bytes / us / 1e3);
    if (phase == 4) std::printf("  (%.1f MB)", 2.0 * 576 * 5120 / 1e6);
    if (phase == 7) std::printf("  (%.1f MB)", 1280.0 * 2304 / 1e6);
    std::printf("\n");
  }
  std::printf("  total          %8.1f us (per layer, no gathers)\n", total);
  return 0;
}
