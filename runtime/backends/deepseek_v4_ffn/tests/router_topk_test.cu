// Bit-exactness gate for the parallel V4 learned Router against the former
// single-lane kernel, which is kept verbatim below as the reference.
#include "../src/learned_route.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace reference {
constexpr int experts = 256, top_k = 6;
constexpr float route_scale = 1.5F;
// Verbatim former router_plugin.cu kernel; launch <<<1, 32>>>.
__global__ void learned_route(const float* logits, const float* bias,
                              float* scores, float* selection_scores,
                              std::int32_t* ids, float* weights) {
  __shared__ int selected_ids[top_k];
  if (threadIdx.x == 0) {
    float best[top_k] = {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F,
                         -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F};
    int best_ids[top_k] = {-1, -1, -1, -1, -1, -1};
    for (int expert = 0; expert < experts; ++expert) {
      const float x = logits[expert];
      const float score = sqrtf(x > 20.0F ? x : log1pf(expf(x)));
      const float selected = score + bias[expert];
      scores[expert] = score;
      selection_scores[expert] = selected;
      for (int slot = 0; slot < top_k; ++slot) {
        if (selected > best[slot]) {
          for (int move = top_k - 1; move > slot; --move) {
            best[move] = best[move - 1];
            best_ids[move] = best_ids[move - 1];
          }
          best[slot] = selected;
          best_ids[slot] = expert;
          break;
        }
      }
    }
    for (int slot = 0; slot < top_k; ++slot) {
      selected_ids[slot] = best_ids[slot];
      ids[slot] = best_ids[slot];
    }
  }
  __syncthreads();
  const int lane = static_cast<int>(threadIdx.x);
  float total = lane < top_k ? scores[selected_ids[lane]] : 0.0F;
  for (int offset = 16; offset > 0; offset >>= 1)
    total += __shfl_down_sync(0xffffffffU, total, offset);
  if (lane == 0)
    for (int slot = 0; slot < top_k; ++slot)
      weights[slot] = scores[selected_ids[slot]] /
                      (total + 1.0e-20F) * route_scale;
}
}  // namespace reference

namespace {
namespace candidate = mirage::backends::deepseek_v4_ffn;
constexpr int experts = candidate::learned_route_experts;
constexpr int top_k = candidate::learned_route_top_k;
static_assert(experts == reference::experts && top_k == reference::top_k &&
              candidate::learned_route_scale == reference::route_scale);
// Plugin workspace order: logits, scores, selection. The reference kernel's
// scores[-1] read for a missing ID therefore stays inside the row, as online.
constexpr int row_floats = 3 * experts;

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
    std::exit(2);
  }
}

struct Random {
  std::uint64_t state;
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  float uniform(float low, float high) {
    const float unit = static_cast<float>(next() >> 40) * 0x1p-24F;
    return low + (high - low) * unit;
  }
  float normal(float sigma) {
    const double u = (static_cast<double>(next() >> 11) + 0.5) * 0x1p-53;
    const double v = static_cast<double>(next() >> 11) * 0x1p-53;
    return static_cast<float>(sigma * std::sqrt(-2.0 * std::log(u)) *
                              std::cos(6.283185307179586 * v));
  }
  int below(int bound) { return static_cast<int>(next() % static_cast<std::uint64_t>(bound)); }
};

struct Case {
  std::array<float, experts> logits{};
  std::array<float, experts> bias{};
};

constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float nan = std::numeric_limits<float>::quiet_NaN();

// Adversarial families; each generator fills one row deterministically.
Case make(int family, Random& random) {
  Case row;
  auto& x = row.logits;
  auto& b = row.bias;
  switch (family) {
    case 0:  // realistic router scale
      for (int e = 0; e < experts; ++e) x[e] = random.normal(2.0F), b[e] = random.normal(0.05F);
      break;
    case 1:  // both sqrt-softplus branches and very negative logits
      for (int e = 0; e < experts; ++e) x[e] = random.uniform(-40.0F, 40.0F), b[e] = random.uniform(-1.0F, 1.0F);
      break;
    case 2:
      for (int e = 0; e < experts; ++e) x[e] = random.normal(8.0F), b[e] = random.normal(1.0F);
      break;
    case 3:  // quantized inputs: many exactly equal selection scores
      for (int e = 0; e < experts; ++e)
        x[e] = static_cast<float>(random.below(65) - 32) * 0.125F,
        b[e] = static_cast<float>(random.below(3) - 1) * 0.125F;
      break;
    case 4: {  // every Expert identical
      constexpr std::array<float, 10> values{-30.0F, -1.0F, -0.0F, 0.0F, 1.0F,
          19.999998F, 20.0F, 20.000002F, 25.0F, 1.0e30F};
      constexpr std::array<float, 4> offsets{0.0F, -0.0F, 0.5F, -2.0F};
      const float xv = values[random.below(static_cast<int>(values.size()))];
      const float bv = offsets[random.below(static_cast<int>(offsets.size()))];
      x.fill(xv);
      b.fill(bv);
      break;
    }
    case 5:  // tiny alphabet: large equal groups straddling the Top-6 cut
      for (int e = 0; e < experts; ++e)
        x[e] = static_cast<float>(random.below(5) - 2), b[e] = random.below(2) ? 1.0F : 0.0F;
      break;
    case 6: {  // x > 20 branch boundary and huge/infinite logits
      constexpr std::array<float, 8> values{19.999998F, 20.0F, 20.000002F, 21.0F,
          100.0F, 1.0e38F, inf, 3.4e38F};
      for (int e = 0; e < experts; ++e)
        x[e] = random.below(4) ? values[random.below(static_cast<int>(values.size()))] : random.normal(3.0F),
        b[e] = random.normal(0.01F);
      break;
    }
    case 7: {  // +/-inf bias, including +inf ties and inf-inf = NaN
      for (int e = 0; e < experts; ++e) x[e] = random.normal(2.0F), b[e] = random.normal(0.1F);
      const int positive = random.below(11), negative = random.below(256);
      for (int k = 0; k < positive; ++k) b[random.below(experts)] = inf;
      for (int k = 0; k < negative; ++k) b[random.below(experts)] = -inf;
      if (random.below(4) == 0) x[random.below(experts)] = inf, b[random.below(experts)] = -inf;
      break;
    }
    case 8: {  // NaN logits, from none to all Experts
      for (int e = 0; e < experts; ++e) x[e] = random.normal(2.0F), b[e] = random.normal(0.1F);
      const int count = random.below(3) == 0 ? experts : random.below(experts);
      for (int k = 0; k < count; ++k) x[random.below(experts)] = nan;
      if (count == experts) x.fill(nan);
      break;
    }
    case 9:  // zero scores: +0 and -0 bias must tie by Expert ID
      for (int e = 0; e < experts; ++e)
        x[e] = random.below(2) ? -inf : random.uniform(-200.0F, -100.0F),
        b[e] = random.below(2) ? -0.0F : 0.0F;
      break;
    case 10: {  // fewer than six eligible Experts
      for (int e = 0; e < experts; ++e) x[e] = random.normal(2.0F), b[e] = -inf;
      const int eligible = random.below(top_k);
      for (int k = 0; k < eligible; ++k) b[random.below(experts)] = random.normal(0.1F);
      break;
    }
    default:  // denormal and near-underflow values
      for (int e = 0; e < experts; ++e)
        x[e] = random.uniform(-104.0F, -87.0F),
        b[e] = static_cast<float>(random.below(2001) - 1000) * 1.0e-42F;
      break;
  }
  return row;
}
constexpr int families = 12;
constexpr std::array<const char*, families> family_names{
    "normal", "wide_uniform", "wide_normal", "quantized_ties", "all_equal",
    "small_alphabet", "branch_boundary", "inf_bias", "nan_logits",
    "signed_zero", "under_six", "denormal"};

struct Batch {
  float* reference_rows{};
  float* candidate_rows{};
  float* bias{};
  std::int32_t* reference_ids{};
  std::int32_t* candidate_ids{};
  float* reference_weights{};
  float* candidate_weights{};
  explicit Batch(std::size_t rows) {
    check(cudaMalloc(&reference_rows, rows * row_floats * sizeof(float)), "alloc");
    check(cudaMalloc(&candidate_rows, rows * row_floats * sizeof(float)), "alloc");
    check(cudaMalloc(&bias, rows * experts * sizeof(float)), "alloc");
    check(cudaMalloc(&reference_ids, rows * top_k * sizeof(std::int32_t)), "alloc");
    check(cudaMalloc(&candidate_ids, rows * top_k * sizeof(std::int32_t)), "alloc");
    check(cudaMalloc(&reference_weights, rows * top_k * sizeof(float)), "alloc");
    check(cudaMalloc(&candidate_weights, rows * top_k * sizeof(float)), "alloc");
  }
  ~Batch() {
    for (void* pointer : {static_cast<void*>(reference_rows), static_cast<void*>(candidate_rows),
                          static_cast<void*>(bias), static_cast<void*>(reference_ids),
                          static_cast<void*>(candidate_ids),
                          static_cast<void*>(reference_weights),
                          static_cast<void*>(candidate_weights)})
      check(cudaFree(pointer), "free");
  }
};

void launch_reference(float* row, const float* bias, std::int32_t* ids, float* weights,
                      cudaStream_t stream) {
  reference::learned_route<<<1, 32, 0, stream>>>(row, bias, row + experts,
                                                  row + 2 * experts, ids, weights);
}
void launch_candidate(float* row, const float* bias, std::int32_t* ids, float* weights,
                      cudaStream_t stream) {
  candidate::learned_route<<<1, experts, 0, stream>>>(row, bias, row + experts,
                                                       row + 2 * experts, ids, weights);
}

struct Tally {
  std::size_t rows{}, missing_rows{}, ids{}, scores{}, selection{}, weights{};
};

bool same_bits(float a, float b) { return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b); }

float benchmark(bool graph, bool use_candidate, float* row, const float* bias,
                std::int32_t* ids, float* weights, cudaStream_t stream) {
  constexpr int launches = 2000;
  const auto issue = [&] {
    for (int i = 0; i < launches; ++i)
      use_candidate ? launch_candidate(row, bias, ids, weights, stream)
                    : launch_reference(row, bias, ids, weights, stream);
  };
  cudaGraphExec_t exec{};
  if (graph) {
    cudaGraph_t captured{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "capture");
    issue();
    check(cudaStreamEndCapture(stream, &captured), "end capture");
    check(cudaGraphInstantiate(&exec, captured, 0), "instantiate");
    check(cudaGraphDestroy(captured), "graph destroy");
    check(cudaGraphLaunch(exec, stream), "warm graph");
  } else {
    issue();
  }
  cudaEvent_t start{}, stop{};
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  check(cudaEventRecord(start, stream), "record");
  if (graph) check(cudaGraphLaunch(exec, stream), "graph launch");
  else issue();
  check(cudaEventRecord(stop, stream), "record");
  check(cudaEventSynchronize(stop), "sync");
  float milliseconds{};
  check(cudaEventElapsedTime(&milliseconds, start, stop), "elapsed");
  check(cudaEventDestroy(start), "event");
  check(cudaEventDestroy(stop), "event");
  if (exec) check(cudaGraphExecDestroy(exec), "exec destroy");
  return milliseconds * 1000.0F / launches;
}
}  // namespace

int main(int argc, char** argv) {
  std::size_t random_rows = 100'000, adversarial_rows = 2'000;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string_view flag(argv[i]);
    if (flag == "--random-rows") random_rows = std::strtoull(argv[i + 1], nullptr, 10);
    else if (flag == "--adversarial-rows") adversarial_rows = std::strtoull(argv[i + 1], nullptr, 10);
  }
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  constexpr std::size_t batch_rows = 8192;
  Batch batch(batch_rows);
  std::array<Tally, families> tallies{};
  Random random{0x6d69726167652d76ULL};
  std::vector<float> rows(batch_rows * row_floats), bias(batch_rows * experts);
  std::vector<float> reference_rows(rows.size()), candidate_rows(rows.size());
  std::vector<std::int32_t> reference_ids(batch_rows * top_k), candidate_ids(batch_rows * top_k);
  std::vector<float> reference_weights(batch_rows * top_k), candidate_weights(batch_rows * top_k);
  std::vector<int> row_family(batch_rows);
  // Random families 0-3 cover the bulk; every adversarial family gets its own rows.
  std::vector<int> schedule;
  for (std::size_t i = 0; i < random_rows; ++i) schedule.push_back(static_cast<int>(i % 4));
  for (int family = 4; family < families; ++family)
    for (std::size_t i = 0; i < adversarial_rows; ++i) schedule.push_back(family);
  for (std::size_t first = 0; first < schedule.size(); first += batch_rows) {
    const std::size_t count = std::min(batch_rows, schedule.size() - first);
    std::fill(rows.begin(), rows.end(), 0.0F);
    for (std::size_t r = 0; r < count; ++r) {
      row_family[r] = schedule[first + r];
      const Case row = make(row_family[r], random);
      std::copy(row.logits.begin(), row.logits.end(), rows.begin() + r * row_floats);
      std::copy(row.bias.begin(), row.bias.end(), bias.begin() + r * experts);
    }
    const auto row_bytes = count * row_floats * sizeof(float);
    check(cudaMemcpyAsync(batch.reference_rows, rows.data(), row_bytes, cudaMemcpyHostToDevice, stream), "h2d");
    check(cudaMemcpyAsync(batch.candidate_rows, rows.data(), row_bytes, cudaMemcpyHostToDevice, stream), "h2d");
    check(cudaMemcpyAsync(batch.bias, bias.data(), count * experts * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d");
    check(cudaMemsetAsync(batch.reference_ids, 0x7f, count * top_k * sizeof(std::int32_t), stream), "memset");
    check(cudaMemsetAsync(batch.candidate_ids, 0x7f, count * top_k * sizeof(std::int32_t), stream), "memset");
    for (std::size_t r = 0; r < count; ++r) {
      launch_reference(batch.reference_rows + r * row_floats, batch.bias + r * experts,
                       batch.reference_ids + r * top_k, batch.reference_weights + r * top_k, stream);
      launch_candidate(batch.candidate_rows + r * row_floats, batch.bias + r * experts,
                       batch.candidate_ids + r * top_k, batch.candidate_weights + r * top_k, stream);
    }
    check(cudaGetLastError(), "launch");
    check(cudaMemcpyAsync(reference_rows.data(), batch.reference_rows, row_bytes, cudaMemcpyDeviceToHost, stream), "d2h");
    check(cudaMemcpyAsync(candidate_rows.data(), batch.candidate_rows, row_bytes, cudaMemcpyDeviceToHost, stream), "d2h");
    check(cudaMemcpyAsync(reference_ids.data(), batch.reference_ids, count * top_k * 4, cudaMemcpyDeviceToHost, stream), "d2h");
    check(cudaMemcpyAsync(candidate_ids.data(), batch.candidate_ids, count * top_k * 4, cudaMemcpyDeviceToHost, stream), "d2h");
    check(cudaMemcpyAsync(reference_weights.data(), batch.reference_weights, count * top_k * 4, cudaMemcpyDeviceToHost, stream), "d2h");
    check(cudaMemcpyAsync(candidate_weights.data(), batch.candidate_weights, count * top_k * 4, cudaMemcpyDeviceToHost, stream), "d2h");
    check(cudaStreamSynchronize(stream), "sync");
    for (std::size_t r = 0; r < count; ++r) {
      auto& tally = tallies[row_family[r]];
      ++tally.rows;
      const float* a = reference_rows.data() + r * row_floats;
      const float* b = candidate_rows.data() + r * row_floats;
      for (int e = experts; e < 2 * experts; ++e) tally.scores += !same_bits(a[e], b[e]);
      for (int e = 2 * experts; e < 3 * experts; ++e) tally.selection += !same_bits(a[e], b[e]);
      bool missing = false, ids_differ = false;
      for (int k = 0; k < top_k; ++k) {
        missing = missing || reference_ids[r * top_k + k] < 0;
        ids_differ = ids_differ || reference_ids[r * top_k + k] != candidate_ids[r * top_k + k];
      }
      tally.ids += ids_differ;
      tally.missing_rows += missing;
      // A missing ID is a rejected step; the reference weights then read logits[255].
      if (!missing)
        for (int k = 0; k < top_k; ++k)
          tally.weights += !same_bits(reference_weights[r * top_k + k],
                                      candidate_weights[r * top_k + k]);
    }
  }
  Tally total;
  std::printf("%-16s %8s %8s %6s %8s %8s %8s\n", "family", "rows", "missing",
              "ids", "scores", "select", "weights");
  for (int family = 0; family < families; ++family) {
    const auto& t = tallies[family];
    std::printf("%-16s %8zu %8zu %6zu %8zu %8zu %8zu\n", family_names[family], t.rows,
                t.missing_rows, t.ids, t.scores, t.selection, t.weights);
    total.rows += t.rows, total.missing_rows += t.missing_rows, total.ids += t.ids;
    total.scores += t.scores, total.selection += t.selection, total.weights += t.weights;
  }
  std::printf("%-16s %8zu %8zu %6zu %8zu %8zu %8zu\n", "total", total.rows,
              total.missing_rows, total.ids, total.scores, total.selection, total.weights);
  const float reference_stream = benchmark(false, false, batch.reference_rows, batch.bias,
                                           batch.reference_ids, batch.reference_weights, stream);
  const float candidate_stream = benchmark(false, true, batch.candidate_rows, batch.bias,
                                           batch.candidate_ids, batch.candidate_weights, stream);
  const float reference_graph = benchmark(true, false, batch.reference_rows, batch.bias,
                                          batch.reference_ids, batch.reference_weights, stream);
  const float candidate_graph = benchmark(true, true, batch.candidate_rows, batch.bias,
                                          batch.candidate_ids, batch.candidate_weights, stream);
  std::printf("us_per_launch stream reference=%.2f candidate=%.2f graph reference=%.2f candidate=%.2f\n",
              reference_stream, candidate_stream, reference_graph, candidate_graph);
  check(cudaStreamDestroy(stream), "stream destroy");
  const bool exact = total.ids == 0 && total.scores == 0 && total.selection == 0 &&
                     total.weights == 0;
  std::printf("%s\n", exact ? "router top-k bit-exact" : "router top-k MISMATCH");
  return exact ? 0 : 1;
}
