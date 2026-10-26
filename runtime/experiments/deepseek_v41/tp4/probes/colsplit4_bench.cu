// Microbenchmark of the device-routed colsplit4 decode layer (one rank, random
// blocks): the GPU time of every kernel phase of the one-token Window (rows =
// 1, k = 6: act_quant + the shared GEMVs, the routed up GEMVs, the SwiGLU,
// rebuild+quant, the down fold, the shared down, unpack) or of the multi-row
// Window (rows 1..8, k 3 or 6: + prepare / images, union GEMVs, fold), with
// the effective weight bandwidth of the GEMVs. No collectives (the gathers are
// skipped: the staging/pack hold this rank's part only, which is all the
// kernels read on one rank). Random data: the arithmetic is not checked here
// (the colsplit4 test is the gate); only time.
//
//   mirage_deepseek_v41_colsplit4_bench [rank=0] [iterations=200] [rows=1] [k=6] [share=-1] [low=576]
// share: experts each row repeats from the previous row (-1: every other slot,
// about k / 2; 0: independent rows, the union near rows x k as in verify spans).
// low: the multi-row path's shared up split (mxfp4_colsplit_v41.cuh,
// shared_up_count: ranks 0 / 1 take low W1 / W3 rows, ranks 2 / 3 1152 - low).
#include "mxfp4_colsplit_v41.cuh"
#include "mirage/backends/deepseek_v41_ffn/mxfp4_colsplit.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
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
  const unsigned rows = argc > 3 ? static_cast<unsigned>(std::atoi(argv[3])) : 1U;
  const unsigned top_k = argc > 4 ? static_cast<unsigned>(std::atoi(argv[4])) : 6U;
  const int share = argc > 5 ? std::atoi(argv[5]) : -1;
  const unsigned low = argc > 6 ? static_cast<unsigned>(std::atoi(argv[6])) : k::shared_up_quarter;
  if (rank >= 4 || rows < 1 || rows > k::max_rows || (top_k != 3 && top_k != 6) || !k::shared_split_valid(low)) {
    std::fputs("usage: mirage_deepseek_v41_colsplit4_bench [rank=0] [iterations=200] [rows=1..8] [k=3|6] [share=-1] "
               "[low=576: a multiple of 32 in [0, 576]]\n",
               stderr);
    return 2;
  }
  // The production path (up_routed / down_routed) for one target row, unless
  // COLSPLIT4_BENCH_ROWS=1 forces the multi-row kernels at rows = 1.
  const bool one_token = rows == 1 && top_k == 6 && std::getenv("COLSPLIT4_BENCH_ROWS") == nullptr;
  std::mt19937_64 rng(1017);
  const std::size_t kExperts = top_k == 6 ? 384 : 128;
  // 64 distinct blocks (320 MB, well past L2) in the expert table; every
  // iteration routes to different experts (scales in a sane UE8M0 range so the
  // sums stay finite), so the weights stream from DRAM as in serving.
  constexpr std::size_t kBlocks = 64, kSets = 64;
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
  // Routes of every set: [rows][k] ids, distinct within a row; consecutive
  // rows share about half their experts (as consecutive tokens do), so the
  // union is between k and rows * k.
  const std::size_t per_set = static_cast<std::size_t>(rows) * top_k;
  std::vector<std::int32_t> ids(kSets * per_set);
  double union_sum = 0;
  for (std::size_t set = 0; set < kSets; ++set) {
    std::set<std::int32_t> all;
    for (unsigned row = 0; row < rows; ++row) {
      std::set<std::int32_t> chosen;
      for (unsigned j = 0; j < top_k; ++j) {
        std::int32_t id;
        const bool repeat = share < 0 ? j % 2 == 0 : static_cast<int>(j) < share;
        if (row > 0 && repeat) id = ids[set * per_set + (row - 1) * top_k + j];
        else if (share == 0) id = static_cast<std::int32_t>(rng() % kExperts);
        else id = static_cast<std::int32_t>((set * 37 + row * 11 + j * 7 + rng() % 5) % kExperts);
        while (!chosen.insert(id).second) id = static_cast<std::int32_t>((id + 1) % kExperts);
        ids[set * per_set + row * top_k + j] = id;
        all.insert(id);
      }
    }
    union_sum += static_cast<double>(all.size());
  }
  const double union_mean = union_sum / static_cast<double>(kSets);
  std::int32_t* route_ids{};
  CHECK(cudaMalloc(&route_ids, ids.size() * sizeof(std::int32_t)));
  CHECK(cudaMemcpy(route_ids, ids.data(), ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
  std::vector<float> weights_host(per_set);
  for (std::size_t i = 0; i < per_set; ++i) weights_host[i] = 0.1F + 0.05F * static_cast<float>(i % top_k);
  float* route_weights{};
  CHECK(cudaMalloc(&route_weights, weights_host.size() * sizeof(float)));
  CHECK(cudaMemcpy(route_weights, weights_host.data(), weights_host.size() * sizeof(float), cudaMemcpyHostToDevice));
  std::vector<std::uint16_t> hidden_host(static_cast<std::size_t>(rows) * 5120);
  for (auto& value : hidden_host) value = static_cast<std::uint16_t>(0x3c00 + (rng() % 0x400));  // ~1..2
  __nv_bfloat16* hidden{};
  CHECK(cudaMalloc(&hidden, hidden_host.size() * 2));
  CHECK(cudaMemcpy(hidden, hidden_host.data(), hidden_host.size() * 2, cudaMemcpyHostToDevice));
  // Eight shared-Expert operand sets (8 x 24 MB: FP8 weights, UE8M0 scales), rotated per iteration.
  const std::array<std::size_t, 6> operand_bytes{2304UL * 5120, 72UL * 160, 5120UL * 2304, 160UL * 72, 2304UL * 5120,
                                                 72UL * 160};
  constexpr std::size_t kShared = 8;
  std::vector<k::SharedWeights> shared_sets(kShared), quarter_sets(kShared);
  const std::size_t up_first = k::shared_up_begin(low, rank);
  const std::array<std::size_t, 6> quarter_offsets{up_first * 5120, up_first / 32 * 160, 1280UL * 2304 * rank,
                                                   40UL * 72 * rank, up_first * 5120, up_first / 32 * 160};
  for (std::size_t s = 0; s < kShared; ++s) {
    std::array<void*, 6> operands{};
    std::array<const void*, 6> quarters{};
    for (std::size_t i = 0; i < 6; ++i) {
      operands[i] = device_random(operand_bytes[i], rng, i % 2 == 1);
      quarters[i] = static_cast<const std::uint8_t*>(operands[i]) + quarter_offsets[i];
    }
    shared_sets[s] = k::SharedWeights{operands[0], operands[1], operands[2], operands[3], operands[4], operands[5]};
    quarter_sets[s] = k::SharedWeights{quarters[0], quarters[1], quarters[2], quarters[3], quarters[4], quarters[5]};
  }
  const std::size_t workspace_bytes = one_token ? 91'392 : k::rows_workspace_bytes(rows, top_k);
  void* workspace{};
  CHECK(cudaMalloc(&workspace, workspace_bytes));
  unsigned* status{};
  CHECK(cudaMalloc(&status, sizeof(unsigned)));
  CHECK(cudaMemset(status, 0, sizeof(unsigned)));
  float* partial{};
  CHECK(cudaMalloc(&partial, static_cast<std::size_t>(rows) * 5120 * 4));
  __nv_bfloat16* shared_output{};
  CHECK(cudaMalloc(&shared_output, static_cast<std::size_t>(rows) * 5120 * 2));
  cudaStream_t stream{};
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::array<cudaEvent_t, 10> events{};
  for (auto& event : events) CHECK(cudaEventCreate(&event));
  // One token: event 0 start, 1 (= 0), 2 act_quant + shared GEMVs, 3 up GEMV, 4 SwiGLU, 5 (= 4),
  //            6 rebuild+quant, 7 down fold, 8 shared down, 9 unpack.
  // Rows:      event 0 start, 1 quant + prepare + images, 2 shared GEMVs, 3 up GEMV, 4 SwiGLU,
  //            5 rebuild + quant + images, 6 down GEMV, 7 fold, 8 shared down, 9 unpack.
  const char* one_token_names[9]{"(pre)", "quant+shared_gemvs", "up_gemv", "swiglu_fused", "(post)",
                                 "rebuild_quant", "down_fold", "shared_down", "unpack"};
  const char* rows_names[9]{"quant+prep+images", "shared_gemvs", "up_gemv", "swiglu", "rebuild+quant+img",
                            "down_gemv", "fold", "shared_down", "unpack"};
  const char* const* names = one_token ? one_token_names : rows_names;
  std::array<std::vector<float>, 9> samples{};
  float* target = k::pack(workspace) + rank * k::output_words(true);
  const auto tag_value = static_cast<std::uint16_t>(low);
  for (int iteration = -20; iteration < iterations; ++iteration) {
    const auto set = static_cast<std::size_t>(iteration + 20);
    const std::int32_t* step_ids = route_ids + (set % kSets) * per_set;
    // One rank only: the peers' staging parts are never gathered, so zero them
    // (the multi-row layout overlays later regions on the staging, and stale
    // bytes there would turn into NaN rows and status bit 2). Not timed.
    if (!one_token) {
      CHECK(cudaMemsetAsync(workspace, 0, workspace_bytes, stream));
      // Every rank's staging tag (rows_rebuild checks them; the peers' parts are never gathered here).
      const std::size_t part = k::rows_staging_words(rows, top_k, low) * 2;  // BF16 elements per rank
      const std::size_t tag = static_cast<std::size_t>(top_k) * 640 + k::shared_lines(low) * 640 - 1;
      for (std::size_t r = 0; r < 4; ++r)
        CHECK(cudaMemcpyAsync(static_cast<std::uint16_t*>(k::rows_staging(workspace, rows, top_k)) + r * part + tag,
                              &tag_value, 2, cudaMemcpyHostToDevice, stream));
    }
    CHECK(cudaEventRecord(events[0], stream));
    if (one_token) {
      const k::SharedWeights& shared = shared_sets[set % kShared];
      const k::RoutedIds route{step_ids, device_table, status};
      CHECK(cudaEventRecord(events[1], stream));
      CHECK(k::up_routed(hidden, route_weights, rank, &shared, workspace, route, stream, events.data() + 2));
      CHECK(cudaEventRecord(events[5], stream));
      CHECK(k::down_routed(rank, &shared, workspace, target, route, stream, events.data() + 6));
      CHECK(cudaEventRecord(events[8], stream));
      CHECK(k::unpack(k::pack(workspace), partial, shared_output, stream));
    } else {
      const k::SharedWeights& quarter = quarter_sets[set % kShared];
      const k::RowsRoute route{step_ids, device_table, status, static_cast<unsigned>(kExperts), top_k};
      // A1E_BENCH_UNMARKED=1: no phase events inside (launch overlap kept); only the total.
      static const bool unmarked = std::getenv("A1E_BENCH_UNMARKED") != nullptr;
      CHECK(k::rows_up(hidden, route_weights, rank, rows, quarter, low, workspace, route, stream,
                       unmarked ? nullptr : events.data() + 1));
      CHECK(k::rows_down(rank, rows, quarter, low, workspace, route, stream, unmarked ? nullptr : events.data() + 5));
      CHECK(k::rows_unpack(k::rows_pack(workspace, rows, top_k), rows, partial, shared_output, stream));
    }
    CHECK(cudaEventRecord(events[9], stream));
    CHECK(cudaStreamSynchronize(stream));
    if (iteration < 0) continue;
    if (!one_token && std::getenv("A1E_BENCH_UNMARKED") != nullptr) {
      float ms{};
      CHECK(cudaEventElapsedTime(&ms, events[0], events[9]));
      samples[0].push_back(ms * 1000.0F);
      continue;
    }
    for (std::size_t phase = 0; phase < 9; ++phase) {
      float ms{};
      CHECK(cudaEventElapsedTime(&ms, events[phase], events[phase + 1]));
      samples[phase].push_back(ms * 1000.0F);
    }
  }
  unsigned observed{};
  CHECK(cudaMemcpy(&observed, status, sizeof(observed), cudaMemcpyDeviceToHost));
  const double blocks_read = one_token ? 6.0 : union_mean;
  const double up_bytes = blocks_read * static_cast<double>(mx::view_bytes(0, rank) + mx::view_bytes(1, rank) +
                                                            mx::view_bytes(4, rank) + mx::view_bytes(5, rank));
  const double down_bytes = blocks_read * static_cast<double>(mx::view_bytes(2, rank) + mx::view_bytes(3, rank));
  const std::size_t down_phase = one_token ? 6 : 5;
  if (!one_token && std::getenv("A1E_BENCH_UNMARKED") != nullptr) {
    std::printf("rank %u rows %u k %u low %u: unmarked total %.1f us (per layer, no gathers)\n", rank, rows, top_k,
                low, median(samples[0]));
    return 0;
  }
  double total = 0;
  std::printf("rank %u, %d iterations, rows %u, k %u, low %u (shared up rows %u), status=%u, "
              "MIRAGE_V41_ROUTED_PREFETCH=%s, %s path, %.1f blocks per step\n",
              rank, iterations, rows, top_k, low, one_token ? 576U : k::shared_up_count(low, rank), observed,
              std::getenv("MIRAGE_V41_ROUTED_PREFETCH") ? std::getenv("MIRAGE_V41_ROUTED_PREFETCH") : "(default 4,3)",
              one_token ? "one-token" : "multi-row", blocks_read);
  for (std::size_t phase = 0; phase < 9; ++phase) {
    const auto us = median(samples[phase]);
    total += us;
    std::printf("  %-18s %8.1f us", names[phase], us);
    if (phase == 2) std::printf("  (%.1f MB, %.0f GB/s)", up_bytes / 1e6, up_bytes / us / 1e3);
    if (phase == down_phase) std::printf("  (%.1f MB, %.0f GB/s)", down_bytes / 1e6, down_bytes / us / 1e3);
    if (phase == 1) std::printf("  (%.1f MB shared)", 2.0 * (one_token ? 576 : k::shared_up_count(low, rank)) * 5120 / 1e6);
    if (phase == 7) std::printf("  (%.1f MB)", 1280.0 * 2304 / 1e6);
    std::printf("\n");
  }
  std::printf("  total              %8.1f us (per layer, no gathers)\n", total);
  return 0;
}
