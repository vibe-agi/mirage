// Zero-tolerance gate for the V4.1 Router top-6 (cuda/router_top6.cuh):
//  * against torch: a CPU model of CUDA torch.topk(6, sorted=True) on the
//    kernel's own selection scores (V1's rule, official_reference/
//    indexer_order.py router_order: radix-key selection, strictly greater in
//    ascending id then ties in ascending id, SortUtils bitonicSort<32> with
//    GTOp<float, true>) and the weight normalisation in that slot order
//    (((s0 + s4) + s2) + ((s1 + s5) + s3)): ids and weights bitwise, every row;
//  * against the admitted single-lane `deepseek_v41_router_top6` (glue cubin):
//    scores and selection scores bitwise, and the selected id SET wherever the
//    admitted kernel finds six Experts above -inf (it orders ties lower id
//    first, torch does not; it never selects -inf, torch does).
// The candidate is the embedded router_top6 cubin the Plugin loads; the kernel
// compiled in this TU guards against compile-flag drift. Categories include
// tie stress: all-equal rows, 2..7-way ties at the cut, twin Experts (equal
// logits and bias), two-value alphabets, +0 selection ties, -inf / NaN.
#include "deepseek_v41_ffn_glue.hpp"
#include "deepseek_v41_ffn_router_top6.hpp"
#include "router_top6.cuh"

#include <cuda.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <functional>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace e = mirage::backends::deepseek_v41_ffn::embedded;

namespace reference {
// Verbatim copy of glue.cu's admitted kernel (source witness).
__global__ void deepseek_v41_router_top6(
    const float* logits, const float* bias, float* scores,
    float* selection_scores, int* route_ids, float* route_weights) {
  const int token = static_cast<int>(blockIdx.x);
  logits += token * 384;
  scores += token * 384;
  selection_scores += token * 384;
  route_ids += token * 6;
  route_weights += token * 6;
  __shared__ int selected_ids[6];
  if (threadIdx.x == 0) {
    float best_scores[6] = {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F,
                            -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F};
    int best_ids[6] = {-1, -1, -1, -1, -1, -1};
    for (int expert = 0; expert < 384; ++expert) {
      const float score = sqrtf(log1pf(expf(logits[expert])));
      const float selected = score + bias[expert];
      scores[expert] = score;
      selection_scores[expert] = selected;
      for (int slot = 0; slot < 6; ++slot) {
        if (selected > best_scores[slot]) {
          for (int move = 5; move > slot; --move) {
            best_scores[move] = best_scores[move - 1];
            best_ids[move] = best_ids[move - 1];
          }
          best_scores[slot] = selected;
          best_ids[slot] = expert;
          break;
        }
      }
    }
    for (int slot = 0; slot < 6; ++slot) {
      selected_ids[slot] = best_ids[slot];
      route_ids[slot] = best_ids[slot];
    }
  }
  __syncthreads();
  const int lane = static_cast<int>(threadIdx.x);
  float total = lane < 6 ? scores[selected_ids[lane]] : 0.0F;
  for (int offset = 16; offset > 0; offset /= 2) {
    total += __shfl_down_sync(0xffffffffU, total, offset);
  }
  if (lane == 0) {
    for (int slot = 0; slot < 6; ++slot) {
      route_weights[slot] =
          scores[selected_ids[slot]] / (total + 1e-20F) * 1.5F;
    }
  }
}
}  // namespace reference

namespace {
constexpr int experts = 384, top_k = 6, batch = 256, pad = 64;

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
    std::exit(2);
  }
}
void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) {
    std::fprintf(stderr, "%s: CUresult %d\n", what, static_cast<int>(status));
    std::exit(2);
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
  double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
  double normal() {
    const double u = uniform() + 0x1.0p-60, v = uniform();
    return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
  }
};

// One set of outputs; scores keep a front pad so scores[-1] is a legal read.
struct Outputs {
  float* score_base{};
  float* scores{};
  float* selection{};
  int* ids{};
  float* weights{};
  Outputs() {
    check(cudaMalloc(&score_base, (pad + batch * experts) * sizeof(float)), "alloc scores");
    scores = score_base + pad;
    check(cudaMalloc(&selection, batch * experts * sizeof(float)), "alloc selection");
    check(cudaMalloc(&ids, batch * top_k * sizeof(int)), "alloc ids");
    check(cudaMalloc(&weights, batch * top_k * sizeof(float)), "alloc weights");
  }
  ~Outputs() {
    cudaFree(score_base);
    cudaFree(selection);
    cudaFree(ids);
    cudaFree(weights);
  }
  void clear() {
    check(cudaMemset(score_base, 0, (pad + batch * experts) * sizeof(float)), "clear");
    check(cudaMemset(selection, 0, batch * experts * sizeof(float)), "clear");
    check(cudaMemset(ids, 0xff, batch * top_k * sizeof(int)), "clear");
    check(cudaMemset(weights, 0, batch * top_k * sizeof(float)), "clear");
  }
};

struct Host {
  std::vector<float> scores = std::vector<float>(batch * experts);
  std::vector<float> selection = std::vector<float>(batch * experts);
  std::vector<int> ids = std::vector<int>(batch * top_k);
  std::vector<float> weights = std::vector<float>(batch * top_k);
  void fetch(const Outputs& device, int rows) {
    check(cudaMemcpy(scores.data(), device.scores, rows * experts * sizeof(float),
                     cudaMemcpyDeviceToHost), "d2h");
    check(cudaMemcpy(selection.data(), device.selection, rows * experts * sizeof(float),
                     cudaMemcpyDeviceToHost), "d2h");
    check(cudaMemcpy(ids.data(), device.ids, rows * top_k * sizeof(int),
                     cudaMemcpyDeviceToHost), "d2h");
    check(cudaMemcpy(weights.data(), device.weights, rows * top_k * sizeof(float),
                     cudaMemcpyDeviceToHost), "d2h");
  }
};

void launch_driver(CUfunction function, int threads, int rows, const float* logits,
                   const float* bias, Outputs& out, CUstream stream) {
  CUdeviceptr a = reinterpret_cast<CUdeviceptr>(logits);
  CUdeviceptr b = reinterpret_cast<CUdeviceptr>(bias);
  CUdeviceptr c = reinterpret_cast<CUdeviceptr>(out.scores);
  CUdeviceptr d = reinterpret_cast<CUdeviceptr>(out.selection);
  CUdeviceptr f = reinterpret_cast<CUdeviceptr>(out.ids);
  CUdeviceptr g = reinterpret_cast<CUdeviceptr>(out.weights);
  std::array<void*, 6> args{&a, &b, &c, &d, &f, &g};
  check(cuLaunchKernel(function, rows, 1, 1, threads, 1, 1, 0, stream, args.data(),
                       nullptr), "launch");
}

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

struct Tally {
  long rows{}, id_bad{}, score_bad{}, selection_bad{}, weight_bad{}, short_rows{}, tie_rows{};
};

// Scores and selection scores bitwise; the selected id SET where the admitted
// kernel found six Experts (all above -inf).
void compare_admitted(const Host& ref, const Host& got, int rows, Tally& tally) {
  for (int row = 0; row < rows; ++row) {
    ++tally.rows;
    bool full = true;
    std::array<int, top_k> a{}, b{};
    for (int slot = 0; slot < top_k; ++slot) {
      a[slot] = ref.ids[row * top_k + slot];
      b[slot] = got.ids[row * top_k + slot];
      full = full && a[slot] >= 0;
    }
    tally.short_rows += !full;
    if (full) {
      std::sort(a.begin(), a.end());
      std::sort(b.begin(), b.end());
      tally.id_bad += a != b;
    }
    for (int expert = 0; expert < experts; ++expert) {
      const int index = row * experts + expert;
      tally.score_bad += !same_bits(ref.scores[index], got.scores[index]);
      tally.selection_bad += !same_bits(ref.selection[index], got.selection[index]);
    }
  }
}

// Weights bitwise (NaN payloads included) where both kernels return the same
// six ids in the same order (no tie reordering).
void compare_admitted_weights(const Host& ref, const Host& got, int rows, Tally& tally) {
  for (int row = 0; row < rows; ++row) {
    bool same_order = true;
    for (int slot = 0; slot < top_k; ++slot) {
      const int index = row * top_k + slot;
      same_order = same_order && ref.ids[index] >= 0 && ref.ids[index] == got.ids[index];
    }
    if (!same_order) continue;
    ++tally.rows;
    for (int slot = 0; slot < top_k; ++slot) {
      const int index = row * top_k + slot;
      tally.weight_bad += !same_bits(ref.weights[index], got.weights[index]);
    }
  }
}

// ---- CPU model of CUDA torch.topk(6, sorted=True) (indexer_order.py) -------
std::uint32_t radix_key(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits ^ ((bits & 0x80000000U) != 0U ? 0xffffffffU : 0x80000000U);
}

// Selection scores of one row -> ids in torch's order (NaN never selected).
std::vector<int> torch_topk6(const float* selection, bool& ties) {
  std::vector<int> eligible;
  for (int i = 0; i < experts; ++i)
    if (!std::isnan(selection[i])) eligible.push_back(i);
  const int k = std::min<int>(top_k, static_cast<int>(eligible.size()));
  ties = false;
  if (k == 0) return {};
  std::vector<std::uint32_t> keys;
  for (int i : eligible) keys.push_back(radix_key(selection[i]));
  std::vector<std::uint32_t> sorted_keys = keys;
  std::sort(sorted_keys.begin(), sorted_keys.end(), std::greater<>());
  const std::uint32_t kth = sorted_keys[k - 1];
  std::vector<int> gathered;
  for (std::size_t j = 0; j < eligible.size(); ++j)
    if (keys[j] > kth) gathered.push_back(eligible[j]);
  int equal = 0;
  for (std::size_t j = 0; j < eligible.size(); ++j)
    if (keys[j] == kth) {
      ++equal;
      if (static_cast<int>(gathered.size()) < k) gathered.push_back(eligible[j]);
    }
  // bitonicSort<32> with GTOp<float, true>, invalid slots last.
  std::array<float, 32> key{};
  std::array<int, 32> value{};
  std::array<bool, 32> valid{};
  for (int i = 0; i < 32; ++i) {
    valid[i] = i < k;
    key[i] = valid[i] ? selection[gathered[i]] : 0.0F;
    value[i] = valid[i] ? gathered[i] : -1;
  }
  const auto swap = [&](int a, int b, bool direction) {
    const bool greater = (key[a] > key[b] && valid[a]) || !valid[b];
    if (greater == direction) {
      std::swap(key[a], key[b]);
      std::swap(value[a], value[b]);
      std::swap(valid[a], valid[b]);
    }
  };
  for (int size = 2; size < 32; size *= 2)
    for (int stride = size / 2; stride > 0; stride /= 2)
      for (int tid = 0; tid < 16; ++tid) {
        const bool flag = (tid & (size / 2)) != 0;
        const int pos = 2 * tid - (tid & (stride - 1));
        swap(pos, pos + stride, flag);
      }
  for (int stride = 16; stride > 0; stride /= 2)
    for (int tid = 0; tid < 16; ++tid) {
      const int pos = 2 * tid - (tid & (stride - 1));
      swap(pos, pos + stride, false);
    }
  std::vector<int> ids(value.begin(), value.begin() + k);
  // A tie changes the order vs lower-id-first only if equal selection scores
  // are selected together (or straddle the cut).
  for (int a = 0; a < k; ++a)
    for (int b = a + 1; b < k; ++b) ties |= selection[ids[a]] == selection[ids[b]];
  ties |= equal > 1;
  return ids;
}

void compare_model(const Host& got, int rows, Tally& tally) {
  for (int row = 0; row < rows; ++row) {
    ++tally.rows;
    bool ties = false;
    const std::vector<int> ids = torch_topk6(&got.selection[row * experts], ties);
    tally.tie_rows += ties;
    float s[top_k]{};
    std::array<int, top_k> expect{};
    for (int slot = 0; slot < top_k; ++slot) {
      expect[slot] = slot < static_cast<int>(ids.size()) ? ids[slot] : -1;
      s[slot] = expect[slot] >= 0 ? got.scores[row * experts + expect[slot]] : 0.0F;
    }
    tally.short_rows += ids.size() < top_k;
    const float total = ((s[0] + s[4]) + s[2]) + ((s[1] + s[5]) + s[3]);
    bool id_equal = true;
    for (int slot = 0; slot < top_k; ++slot) {
      const int index = row * top_k + slot;
      id_equal = id_equal && got.ids[index] == expect[slot];
      const float weight = expect[slot] >= 0 ? s[slot] / (total + 1e-20F) * 1.5F : 0.0F;
      // The host's NaN encoding differs from the GPU's; NaN payloads are
      // compared GPU to GPU (compare_admitted_weights).
      const bool equal = same_bits(weight, got.weights[index]) ||
                         (std::isnan(weight) && std::isnan(got.weights[index]));
      if (!equal && tally.weight_bad < 4)
        std::printf("  weight mismatch row %d slot %d id %d: model %a gpu %a\n", row, slot, expect[slot], weight,
                    got.weights[index]);
      tally.weight_bad += !equal;
    }
    tally.id_bad += !id_equal;
  }
}

float from_bits(std::uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// Fills logits [rows x 384] and one bias [384] for a case category.
void generate(int category, Rng& rng, std::vector<float>& logits, std::vector<float>& bias) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  for (auto& value : bias) value = static_cast<float>(rng.normal() * 0.5);
  for (auto& value : logits) value = static_cast<float>(rng.normal() * 2.0);
  switch (category) {
    case 0: break;  // normal
    case 1:         // wide, including expf overflow to +inf
      for (auto& value : logits) value = static_cast<float>(rng.normal() * 40.0);
      for (auto& value : bias) value = static_cast<float>(rng.normal() * 6.0);
      break;
    case 2: {       // quantized, many exact ties
      constexpr std::array<float, 5> alphabet{-1.0F, 0.0F, 0.5F, 1.0F, 2.0F};
      for (auto& value : logits) value = alphabet[rng.next() % alphabet.size()];
      for (auto& value : bias) value = (rng.next() & 1) ? 0.25F : 0.0F;
      break;
    }
    case 3:         // bias-dominated with small logits
      for (auto& value : logits) value = static_cast<float>(rng.normal() * 0.01);
      for (auto& value : bias) value = static_cast<float>(rng.normal() * 3.0);
      break;
    case 4:         // all equal
      for (auto& value : logits) value = 0.75F;
      for (auto& value : bias) value = 0.0F;
      break;
    case 5:         // NaN logits
      for (auto& value : logits) if (rng.next() % 10 == 0) value = nan;
      break;
    case 6:         // +/-inf and NaN bias
      for (auto& value : bias) {
        const auto pick = rng.next() % 20;
        if (pick == 0) value = inf;
        else if (pick == 1) value = -inf;
        else if (pick == 2) value = nan;
      }
      break;
    case 7:         // +0.0 / -0.0 selection ties (score underflows to zero)
      for (auto& value : logits) value = -120.0F - static_cast<float>(rng.uniform() * 10.0);
      for (auto& value : bias) value = (rng.next() & 1) ? 0.0F : -0.0F;
      break;
    case 8: {       // fewer than six selectable Experts
      const int keep = static_cast<int>(rng.next() % top_k);
      for (auto& value : bias) value = -inf;
      for (int i = 0; i < keep; ++i) bias[rng.next() % experts] = 0.0F;
      break;
    }
    case 9:         // denormal and near-underflow scores
      for (auto& value : logits) value = -80.0F - static_cast<float>(rng.uniform() * 25.0);
      for (auto& value : bias) value = from_bits(static_cast<std::uint32_t>(rng.next() % 64));
      break;
    case 10: {      // 2..7-way ties at the cut (per row), distinct values above it
      for (auto& value : bias) value = 0.0F;
      const int rows = static_cast<int>(logits.size()) / experts;
      for (int row = 0; row < rows; ++row) {
        float* x = &logits[row * experts];
        for (int i = 0; i < experts; ++i) x[i] = -4.0F - static_cast<float>(rng.uniform());
        const int above = static_cast<int>(rng.next() % top_k);         // 0..5 strictly above
        const int tied = 2 + static_cast<int>(rng.next() % 6);          // 2..7 equal at the cut
        for (int i = 0; i < above; ++i) x[rng.next() % experts] = 3.0F + 0.25F * static_cast<float>(i);
        for (int i = 0; i < tied; ++i) x[rng.next() % experts] = 1.0F;
      }
      break;
    }
    case 11: {      // all equal, a random value per row (six-way ties everywhere)
      for (auto& value : bias) value = 0.125F;
      const int rows = static_cast<int>(logits.size()) / experts;
      for (int row = 0; row < rows; ++row) {
        const float v = static_cast<float>(rng.normal() * 3.0);
        for (int i = 0; i < experts; ++i) logits[row * experts + i] = v;
      }
      break;
    }
    case 12: {      // two-value alphabets, equal biases: heavy ties in every row
      for (auto& value : bias) value = (rng.next() % 3 == 0) ? -0.5F : 0.5F;
      for (auto& value : logits) value = (rng.next() & 1) ? 0.75F : -0.25F;
      break;
    }
    case 13: {      // twin Experts: pairs with equal logits and equal bias
      for (int e = 0; e + 1 < experts; e += 2) bias[e + 1] = bias[e];
      const int rows = static_cast<int>(logits.size()) / experts;
      for (int row = 0; row < rows; ++row)
        for (int e = 0; e + 1 < experts; e += 2) logits[row * experts + e + 1] = logits[row * experts + e];
      break;
    }
    case 14:        // -inf biases: fewer than six finite selection scores (torch selects -inf)
      for (auto& value : bias) value = (rng.next() % 96 == 0) ? 0.0F : -std::numeric_limits<float>::infinity();
      break;
  }
}
}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  std::FILE* dump = nullptr;  // --dump=PATH: tie-stress rows for official_reference/indexer_order.py
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--bench") bench = true;
    else if (arg.rfind("--dump=", 0) == 0) dump = std::fopen(arg.c_str() + 7, "wb");
  }
  check(cuInit(0), "cuInit");
  check(cudaFree(nullptr), "runtime context");
  CUmodule glue{}, router{};
  CUfunction old_fn{}, new_fn{};
  check(cuModuleLoadData(&glue, e::glue_cubin), "load glue");
  check(cuModuleLoadData(&router, e::router_top6_cubin), "load router");
  check(cuModuleGetFunction(&old_fn, glue, "deepseek_v41_router_top6"), "old fn");
  check(cuModuleGetFunction(&new_fn, router, "deepseek_v41_router_top6_parallel"), "new fn");

  float* logits{};
  float* bias{};
  check(cudaMalloc(&logits, batch * experts * sizeof(float)), "alloc logits");
  check(cudaMalloc(&bias, experts * sizeof(float)), "alloc bias");
  Outputs old_out, new_out, old_src, new_src;
  Host old_host, new_host, old_src_host, new_src_host;
  Tally aot, witness_old, witness_new, torch_cubin, torch_source, aot_weights;
  std::vector<float> host_logits(batch * experts), host_bias(experts);

  struct Plan { int category, batches; };
  // 4 random categories x 100 batches x 256 rows = 102,400 rows, six
  // adversarial categories x 8 batches, five tie-stress categories x 24 batches.
  const std::array<Plan, 15> plans{{{0, 100}, {1, 100}, {2, 100}, {3, 100},
                                    {4, 8}, {5, 8}, {6, 8}, {7, 8}, {8, 8}, {9, 8},
                                    {10, 24}, {11, 24}, {12, 24}, {13, 24}, {14, 24}}};
  Rng rng{0x41c0ffeeULL};
  for (const auto& plan : plans) {
    for (int b = 0; b < plan.batches; ++b) {
      generate(plan.category, rng, host_logits, host_bias);
      check(cudaMemcpy(logits, host_logits.data(), host_logits.size() * sizeof(float),
                       cudaMemcpyHostToDevice), "h2d logits");
      check(cudaMemcpy(bias, host_bias.data(), host_bias.size() * sizeof(float),
                       cudaMemcpyHostToDevice), "h2d bias");
      check(cudaDeviceSynchronize(), "upload completion");
      for (auto* out : {&old_out, &new_out, &old_src, &new_src}) out->clear();
      launch_driver(old_fn, 32, batch, logits, bias, old_out, nullptr);
      launch_driver(new_fn, 384, batch, logits, bias, new_out, nullptr);
      reference::deepseek_v41_router_top6<<<batch, 32>>>(
          logits, bias, old_src.scores, old_src.selection, old_src.ids, old_src.weights);
      deepseek_v41_router_top6_parallel<<<batch, 384>>>(
          logits, bias, new_src.scores, new_src.selection, new_src.ids, new_src.weights);
      check(cudaGetLastError(), "source launches");
      check(cudaDeviceSynchronize(), "batch");
      old_host.fetch(old_out, batch);
      new_host.fetch(new_out, batch);
      old_src_host.fetch(old_src, batch);
      new_src_host.fetch(new_src, batch);
      compare_admitted(old_host, new_host, batch, aot);
      compare_admitted(old_host, old_src_host, batch, witness_old);
      compare_admitted(old_host, new_src_host, batch, witness_new);
      compare_model(new_host, batch, torch_cubin);
      // Rows: 384 FP32 selection scores + 6 int32 ids (the first two batches of
      // the tie-heavy categories).
      if (dump != nullptr && (plan.category == 2 || plan.category == 4 || plan.category >= 10) && b < 2)
        for (int row = 0; row < batch; ++row) {
          std::fwrite(&new_host.selection[row * experts], sizeof(float), experts, dump);
          std::fwrite(&new_host.ids[row * top_k], sizeof(int), top_k, dump);
        }
      compare_model(new_src_host, batch, torch_source);
      compare_admitted_weights(old_host, new_host, batch, aot_weights);
    }
  }
  const auto report = [](const char* name, const Tally& t) {
    std::printf("%-40s rows=%ld short_rows=%ld tie_rows=%ld id_bad=%ld score_bad=%ld selection_bad=%ld "
                "weight_bad=%ld\n", name, t.rows, t.short_rows, t.tie_rows, t.id_bad, t.score_bad,
                t.selection_bad, t.weight_bad);
    return t.id_bad == 0 && t.score_bad == 0 && t.selection_bad == 0 && t.weight_bad == 0;
  };
  bool ok = report("parallel cubin vs torch topk model", torch_cubin);
  ok = report("source parallel kernel vs torch model", torch_source) && ok;
  ok = report("parallel cubin vs admitted glue (set)", aot) && ok;
  ok = report("source old kernel vs admitted glue (set)", witness_old) && ok;
  ok = report("source parallel vs admitted glue (set)", witness_new) && ok;
  ok = report("parallel cubin vs admitted (same order)", aot_weights) && ok;
  ok = torch_cubin.tie_rows > 1000 && ok;  // the tie-stress categories must bite

  if (bench) {
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const auto per_launch_us = [&](CUfunction function, int threads) {
      for (int i = 0; i < 20; ++i)
        launch_driver(function, threads, 1, logits, bias, old_out,
                      reinterpret_cast<CUstream>(stream));
      check(cudaStreamSynchronize(stream), "warm");
      cudaEvent_t start{}, stop{};
      check(cudaEventCreate(&start), "event");
      check(cudaEventCreate(&stop), "event");
      check(cudaEventRecord(start, stream), "record");
      for (int i = 0; i < 2000; ++i)
        launch_driver(function, threads, 1, logits, bias, old_out,
                      reinterpret_cast<CUstream>(stream));
      check(cudaEventRecord(stop, stream), "record");
      check(cudaEventSynchronize(stop), "sync");
      float ms{};
      check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
      return ms * 1000.0F / 2000.0F;
    };
    std::printf("per-launch us (1 token): admitted=%.2f parallel=%.2f\n",
                per_launch_us(old_fn, 32), per_launch_us(new_fn, 384));
    cudaStreamDestroy(stream);
  }
  if (dump != nullptr) std::fclose(dump);
  cudaFree(logits);
  cudaFree(bias);
  cuModuleUnload(router);
  cuModuleUnload(glue);
  std::printf("V4.1 Router top-6 bit-exact gate %s\n", ok ? "passed" : "FAILED");
  return ok ? 0 : 1;
}
