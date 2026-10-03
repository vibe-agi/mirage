// V4 token sampler gates (src/sampler.cu, definition in
// include/mirage/backends/deepseek_v4_ffn/sampler.hpp):
//   1. Philox4x32-10 known-answer vectors and agreement with cuRAND's
//      curand_Philox4x32_10 on random counters/keys;
//   2. sampler_exp: device bits == host bits over (-28, 0];
//   3. exactness: token and every trace field (P, Q, Z, tau, N, u, boundary,
//      nucleus size) equal a CPU reference that implements the definition
//      literally (full sort), over random and adversarial logits (ties, flat,
//      near-flat, -inf, NaN, +inf, huge values), temperatures, top-p, top-k;
//   4. TP2 rank agreement through mirage_deepseek_v4_sample_lm_head: the two
//      local-shard layouts (rank 0 shard 64 floats in, 4-float header at the
//      start) all-gathered by an emulated NCCL all-gather give both ranks the
//      token of the full logits;
//   4b. TP candidate exchange (M7b): both ranks' local stages (header from the
//      real local-argmax kernel, emulated sum all-reduce), emulated block
//      all-gather and merges give identical decisions; resolved draws equal
//      the reference in every field, owner scans give the reference token
//      with the whole positive set as nucleus, fallbacks go to the full path;
//      adversarial budgets (a rank listing nothing, exactly 2048 tokens),
//      ties across shards, -0.0 maxima, NaN/+-inf; all three paths covered;
//      at V = 129280 and at V = 77834 (odd shard length);
//   4c. the harness TokenSampler (experiments/deepseek_v4/v4_sampler.hpp:
//      pinned params, captured graphs replayed per draw, eager mode,
//      MIRAGE_V4_SAMPLER_TP=0, the V4 lm_head layout record, and explicit
//      layout sources at another vocab: TP shards and replicated full logits)
//      on both emulated ranks and on full logits: reference tokens, identical
//      path counts, per-draw host cost;
//   5. statistics: GPU draw frequencies over consecutive positions against
//      q_i / N and against the renormalized fp64 softmax of the nucleus;
//   6. greedy unchanged: mode 0 / T = 0 equals the local-argmax +
//      greedy_from_local kernels, and a 64-float shift of the LM-head shard
//      leaves the GEMV twin and local-argmax bits unchanged;
//   --bench: graph-replayed params upload + draw at V = 129280, and the TP
//      candidate / owner-scan / fallback sequences of one rank (NCCL replaced
//      by device copies of the same bytes).
// The host reference must be compiled with -ffp-contract=off (CMake).
#include "mirage/backends/deepseek_v4_ffn/sampler.hpp"
#include "../src/sampler_math.cuh"
#include "v4_sampler.hpp"

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

extern "C" void mirage_deepseek_v4_record_lm_head_layout(int, int, int);
extern "C" cudaError_t mirage_deepseek_v4_local_argmax(const void*, int, int, void*, int,
                                                       cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_greedy_from_local(const void*, void*, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_bf16_gemv_fp32(const void*, int, const void*, void*,
                                                         int, int, int, cudaStream_t);

namespace {
namespace v4 = mirage::backends::deepseek_v4_ffn;
namespace math = v4::sampler_math;
using u64 = std::uint64_t;
constexpr int full_vocab = 129280;
constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float nan_value = std::numeric_limits<float>::quiet_NaN();

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
    std::exit(2);
  }
}
void check(int status, const char* what) { check(static_cast<cudaError_t>(status), what); }

// ---- CPU reference: the definition, literally. ----
struct Reference {
  std::int64_t token{}, greedy{};
  float max_logit{};
  std::uint32_t positive{};
  u64 total_mass{}, kept_mass{}, threshold{}, nucleus_mass{}, draw{};
  std::uint32_t boundary_key{}, boundary_id{}, nucleus_count{};
  bool sampled{}, degenerate{};
};

Reference reference(const std::vector<float>& x, const v4::SamplerParams& p) {
  Reference r;
  const int vocab = static_cast<int>(x.size());
  float best = -inf;
  int best_index = vocab;
  for (int i = 0; i < vocab; ++i)
    if (x[i] > best || (x[i] == best && i < best_index)) {
      best = x[i];
      best_index = i;
    }
  r.greedy = best_index < vocab ? best_index : 0;
  r.max_logit = best;
  r.token = r.greedy;
  if (!(p.mode == 1 && p.temperature > 0.0F)) return r;
  if (!(best > -inf)) {
    r.degenerate = true;
    return r;
  }
  r.sampled = true;
  const float inv = math::inverse_temperature(p.temperature);
  std::vector<std::uint32_t> key(x.size());
  std::vector<int> order;
  for (int i = 0; i < vocab; ++i) {
    key[i] = math::weight_key(x[i], best, inv);
    if (key[i] != 0) order.push_back(i);
  }
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return key[a] != key[b] ? key[a] > key[b] : a < b;
  });
  std::vector<u64> prefix(order.size() + 1, 0);
  for (std::size_t j = 0; j < order.size(); ++j)
    prefix[j + 1] = prefix[j] + math::key_mass(key[order[j]]);
  const auto positive = order.size();
  r.positive = static_cast<std::uint32_t>(positive);
  r.total_mass = prefix[positive];
  const std::size_t kept = p.top_k != 0 && p.top_k < positive ? p.top_k : positive;
  r.kept_mass = prefix[kept];
  r.threshold = math::nucleus_threshold(math::top_p_24(p.top_p), r.kept_mass);
  std::size_t n = 1;
  while (prefix[n] < r.threshold) ++n;
  r.nucleus_count = static_cast<std::uint32_t>(n);
  r.nucleus_mass = prefix[n];
  r.boundary_id = static_cast<std::uint32_t>(order[n - 1]);
  r.boundary_key = key[order[n - 1]];
  r.draw = math::draw(p.seed, p.position, r.nucleus_mass);
  std::vector<char> member(x.size(), 0);
  for (std::size_t j = 0; j < n; ++j) member[order[j]] = 1;
  u64 acc = 0;
  for (int i = 0; i < vocab; ++i) {
    if (!member[i]) continue;
    acc += math::key_mass(key[i]);
    if (acc > r.draw) {
      r.token = i;
      break;
    }
  }
  return r;
}

// ---- device helpers ----
struct Device {
  float* logits{};
  v4::SamplerParams* params{};
  void* workspace{};
  long long* token{};
  v4::SamplerTrace* trace{};
  int capacity{};
  explicit Device(int vocab) : capacity(vocab) {
    check(cudaMalloc(&logits, sizeof(float) * vocab), "malloc logits");
    check(cudaMalloc(&params, sizeof(v4::SamplerParams)), "malloc params");
    check(cudaMalloc(&workspace, mirage_deepseek_v4_sampler_workspace_bytes(vocab)), "malloc ws");
    check(cudaMalloc(&token, sizeof(long long)), "malloc token");
    check(cudaMalloc(&trace, sizeof(v4::SamplerTrace)), "malloc trace");
  }
  ~Device() {
    cudaFree(logits);
    cudaFree(params);
    cudaFree(workspace);
    cudaFree(token);
    cudaFree(trace);
  }
  v4::SamplerTrace run(const std::vector<float>& x, const v4::SamplerParams& p, bool upload = true) {
    if (upload)
      check(cudaMemcpy(logits, x.data(), sizeof(float) * x.size(), cudaMemcpyHostToDevice), "up");
    check(cudaMemcpy(params, &p, sizeof(p), cudaMemcpyHostToDevice), "params");
    check(cudaMemset(trace, 0xff, sizeof(v4::SamplerTrace)), "trace clear");
    check(mirage_deepseek_v4_sample(logits, static_cast<int>(x.size()), params, workspace, token,
                                    trace, nullptr),
          "sample");
    check(cudaDeviceSynchronize(), "sample sync");
    v4::SamplerTrace t{};
    long long value{};
    check(cudaMemcpy(&t, trace, sizeof(t), cudaMemcpyDeviceToHost), "trace down");
    check(cudaMemcpy(&value, token, sizeof(value), cudaMemcpyDeviceToHost), "token down");
    if (value != t.token) {
      std::fprintf(stderr, "token port %lld differs from trace %lld\n", value,
                   static_cast<long long>(t.token));
      std::exit(1);
    }
    return t;
  }
};

bool same_float(float a, float b) { return math::float_bits(a) == math::float_bits(b); }

bool matches(const Reference& r, const v4::SamplerTrace& t) {
  if (t.token != r.token || t.greedy != r.greedy || !same_float(t.max_logit, r.max_logit))
    return false;
  if (!r.sampled) return (t.flags & 1U) == 0 && ((t.flags & 2U) != 0) == r.degenerate;
  return (t.flags & 1U) != 0 && t.positive == r.positive && t.total_mass == r.total_mass &&
         t.kept_mass == r.kept_mass && t.threshold == r.threshold &&
         t.nucleus_mass == r.nucleus_mass && t.draw == r.draw &&
         t.boundary_key == r.boundary_key && t.boundary_id == r.boundary_id &&
         t.nucleus_count == r.nucleus_count;
}

void report_mismatch(const char* name, const Reference& r, const v4::SamplerTrace& t) {
  std::fprintf(stderr,
               "MISMATCH %s\n  ref token=%lld greedy=%lld P=%u Q=%llu Z=%llu tau=%llu N=%llu u=%llu "
               "bkey=%08x bid=%u n=%u\n  gpu token=%lld greedy=%lld P=%u Q=%llu Z=%llu tau=%llu "
               "N=%llu u=%llu bkey=%08x bid=%u n=%u flags=%u\n",
               name, static_cast<long long>(r.token), static_cast<long long>(r.greedy), r.positive,
               static_cast<unsigned long long>(r.total_mass),
               static_cast<unsigned long long>(r.kept_mass),
               static_cast<unsigned long long>(r.threshold),
               static_cast<unsigned long long>(r.nucleus_mass),
               static_cast<unsigned long long>(r.draw), r.boundary_key, r.boundary_id,
               r.nucleus_count, static_cast<long long>(t.token), static_cast<long long>(t.greedy),
               t.positive, static_cast<unsigned long long>(t.total_mass),
               static_cast<unsigned long long>(t.kept_mass),
               static_cast<unsigned long long>(t.threshold),
               static_cast<unsigned long long>(t.nucleus_mass),
               static_cast<unsigned long long>(t.draw), t.boundary_key, t.boundary_id,
               t.nucleus_count, t.flags);
}

// ---- 1. Philox ----
__global__ void philox_kernel(const std::uint32_t* in, std::uint32_t* mine, std::uint32_t* curand_out,
                              int count) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= count) return;
  const std::uint32_t* c = in + 6 * i;
  std::uint32_t out[4];
  math::philox4x32_10(c, c + 4, out);
  for (int j = 0; j < 4; ++j) mine[4 * i + j] = out[j];
  const uint4 r = curand_Philox4x32_10(make_uint4(c[0], c[1], c[2], c[3]), make_uint2(c[4], c[5]));
  curand_out[4 * i + 0] = r.x;
  curand_out[4 * i + 1] = r.y;
  curand_out[4 * i + 2] = r.z;
  curand_out[4 * i + 3] = r.w;
}

int test_philox() {
  // Random123 kat_vectors (philox4x32 10): counter, key -> output.
  struct Kat {
    std::array<std::uint32_t, 6> in;
    std::array<std::uint32_t, 4> out;
  };
  const Kat kats[]{
      {{0, 0, 0, 0, 0, 0}, {0x6627e8d5U, 0xe169c58dU, 0xbc57ac4cU, 0x9b00dbd8U}},
      {{0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU},
       {0x408f276dU, 0x41c83b0eU, 0xa20bc7c6U, 0x6d5451fdU}},
      {{0x243f6a88U, 0x85a308d3U, 0x13198a2eU, 0x03707344U, 0xa4093822U, 0x299f31d0U},
       {0xd16cfe09U, 0x94fdccebU, 0x5001e420U, 0x24126ea1U}}};
  int failures = 0;
  std::mt19937_64 rng(7);
  constexpr int count = 4096;
  std::vector<std::uint32_t> in(6 * count);
  for (int k = 0; k < 3; ++k)
    std::copy(kats[k].in.begin(), kats[k].in.end(), in.begin() + 6 * k);
  for (int i = 3 * 6; i < 6 * count; ++i) in[i] = static_cast<std::uint32_t>(rng());
  for (const auto& kat : kats) {
    std::uint32_t out[4];
    math::philox4x32_10(kat.in.data(), kat.in.data() + 4, out);
    for (int j = 0; j < 4; ++j) failures += out[j] != kat.out[j];
  }
  std::uint32_t *din{}, *dmine{}, *dcurand{};
  check(cudaMalloc(&din, in.size() * 4), "malloc");
  check(cudaMalloc(&dmine, 4 * count * 4), "malloc");
  check(cudaMalloc(&dcurand, 4 * count * 4), "malloc");
  check(cudaMemcpy(din, in.data(), in.size() * 4, cudaMemcpyHostToDevice), "up");
  philox_kernel<<<(count + 127) / 128, 128>>>(din, dmine, dcurand, count);
  check(cudaDeviceSynchronize(), "philox kernel");
  std::vector<std::uint32_t> mine(4 * count), curand(4 * count);
  check(cudaMemcpy(mine.data(), dmine, mine.size() * 4, cudaMemcpyDeviceToHost), "down");
  check(cudaMemcpy(curand.data(), dcurand, curand.size() * 4, cudaMemcpyDeviceToHost), "down");
  int device_mismatch = 0, curand_mismatch = 0;
  for (int i = 0; i < count; ++i) {
    std::uint32_t host[4];
    math::philox4x32_10(&in[6 * i], &in[6 * i + 4], host);
    for (int j = 0; j < 4; ++j) {
      device_mismatch += host[j] != mine[4 * i + j];
      curand_mismatch += host[j] != curand[4 * i + j];
    }
  }
  cudaFree(din);
  cudaFree(dmine);
  cudaFree(dcurand);
  std::printf("philox: kat_failures=%d device_mismatches=%d curand_mismatches=%d (%d blocks)\n",
              failures, device_mismatch, curand_mismatch, count);
  return failures + device_mismatch + curand_mismatch;
}

// ---- 2. sampler_exp bits ----
__global__ void exp_kernel(const float* s, std::uint32_t* out, int count) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < count) out[i] = math::float_bits(math::sampler_exp(s[i]));
}

int test_exp() {
  std::vector<float> s;
  // Every float in [-28, 0] with a stride over the bit patterns, plus specials.
  for (std::uint32_t bits = 0x80000000U; bits <= 0xC1E00000U; bits += 997)
    s.push_back(math::bits_float(bits));
  for (float v : {0.0F, -0.0F, -28.0F, -27.999998F, -1e-38F, -1e-45F, -inf, nan_value, -0.3465736F,
                  -0.34657362F, -1.0397208F})
    s.push_back(v);
  const int count = static_cast<int>(s.size());
  float* ds{};
  std::uint32_t* dout{};
  check(cudaMalloc(&ds, count * 4), "malloc");
  check(cudaMalloc(&dout, count * 4), "malloc");
  check(cudaMemcpy(ds, s.data(), count * 4, cudaMemcpyHostToDevice), "up");
  exp_kernel<<<(count + 255) / 256, 256>>>(ds, dout, count);
  check(cudaDeviceSynchronize(), "exp kernel");
  std::vector<std::uint32_t> out(count);
  check(cudaMemcpy(out.data(), dout, count * 4, cudaMemcpyDeviceToHost), "down");
  cudaFree(ds);
  cudaFree(dout);
  int mismatches = 0;
  double worst = 0.0;
  for (int i = 0; i < count; ++i) {
    const float host = math::sampler_exp(s[i]);
    mismatches += math::float_bits(host) != out[i];
    if (s[i] > -27.0F && s[i] <= 0.0F) {
      const double exact = std::exp(static_cast<double>(s[i]));
      worst = std::max(worst, std::fabs(host - exact) / exact);
    }
  }
  const bool one = math::sampler_exp(0.0F) == 1.0F && math::sampler_exp(-0.0F) == 1.0F;
  std::printf("sampler_exp: values=%d device_mismatches=%d max_rel_error=%.3g exp(0)==1:%d\n",
              count, mismatches, worst, one ? 1 : 0);
  return mismatches + (worst < 5e-7 ? 0 : 1) + (one ? 0 : 1);
}

// ---- 3. exactness ----
struct Case {
  std::string name;
  std::vector<float> logits;
  v4::SamplerParams params;
};

std::vector<float> llm_logits(std::mt19937_64& rng, int vocab, float sigma, int spikes) {
  std::normal_distribution<float> normal(0.0F, sigma);
  std::vector<float> x(vocab);
  for (auto& v : x) v = normal(rng);
  std::uniform_int_distribution<int> pick(0, vocab - 1);
  std::uniform_real_distribution<float> lift(3.0F, 16.0F);
  for (int i = 0; i < spikes; ++i) x[pick(rng)] += lift(rng);
  return x;
}

int test_exactness(Device& device, int random_cases, std::array<int, 6>& coverage) {
  std::mt19937_64 rng(0x5eed);
  const float temperatures[]{1e-9F, 1e-5F, 0.01F, 0.3F, 0.7F, 1.0F, 1.0F, 1.5F, 2.0F, 7.0F, 100.0F, 1e30F};
  const float top_ps[]{1.0F, 0.95F, 0.95F, 0.9F, 0.8F, 0.5F, 0.1F, 1e-9F, 0.999999F, 0.0F, -1.0F,
                       1.5F, nan_value};
  const std::uint32_t top_ks[]{0, 0, 0, 1, 2, 5, 20, 40, 50, 100, 1000, 4000, 129279, 129280,
                               0xffffffffU};
  std::vector<Case> cases;
  auto params = [&](float t, float p, std::uint32_t k) {
    v4::SamplerParams value;
    value.mode = 1;
    value.temperature = t;
    value.top_p = p;
    value.top_k = k;
    value.seed = rng();
    value.position = rng() >> (rng() % 64);
    return value;
  };
  auto pick = [&](const auto& array) {
    return array[std::uniform_int_distribution<std::size_t>(0, std::size(array) - 1)(rng)];
  };
  // Adversarial full-vocab cases.
  {
    std::vector<float> flat(full_vocab, 0.25F);
    cases.push_back({"flat-topp0.5", flat, params(1.0F, 0.5F, 0)});
    cases.push_back({"flat-topk100", flat, params(1.0F, 1.0F, 100)});
    cases.push_back({"flat-topk5000-topp0.3", flat, params(0.7F, 0.3F, 5000)});
    cases.push_back({"flat-full", flat, params(1.0F, 1.0F, 0)});
    std::vector<float> near(full_vocab);
    std::normal_distribution<float> tiny(0.0F, 1e-4F);
    for (auto& v : near) v = tiny(rng);
    cases.push_back({"nearflat-topp0.5", near, params(1.0F, 0.5F, 0)});
    cases.push_back({"nearflat-topk3000-topp0.9", near, params(1.0F, 0.9F, 3000)});
    cases.push_back({"nearflat-hot", near, params(1e4F, 0.95F, 0)});
    std::vector<float> few(full_vocab);
    const float levels[]{0.0F, -0.5F, -1.0F, -3.0F, -30.0F};
    for (auto& v : few) v = pick(levels);
    cases.push_back({"few-levels-topp0.95", few, params(1.0F, 0.95F, 0)});
    cases.push_back({"few-levels-topk7000", few, params(1.0F, 1.0F, 7000)});
    cases.push_back({"few-levels-topk3-topp0.2", few, params(0.5F, 0.2F, 3)});
    auto specials = llm_logits(rng, full_vocab, 2.5F, 12);
    for (int i = 0; i < 400; ++i) specials[rng() % full_vocab] = -inf;
    for (int i = 0; i < 400; ++i) specials[rng() % full_vocab] = nan_value;
    cases.push_back({"neg-inf-nan", specials, params(1.0F, 0.95F, 0)});
    cases.push_back({"neg-inf-nan-topk", specials, params(0.8F, 0.9F, 30)});
    auto plus = specials;
    plus[77] = inf;
    cases.push_back({"one-pos-inf", plus, params(1.0F, 0.95F, 0)});
    plus[129279] = inf;
    plus[5000] = inf;
    cases.push_back({"three-pos-inf", plus, params(1.0F, 1.0F, 0)});
    cases.push_back({"three-pos-inf-topk2", plus, params(1.0F, 1.0F, 2)});
    cases.push_back({"three-pos-inf-topp0.4", plus, params(1.0F, 0.4F, 0)});
    std::vector<float> all_neg(full_vocab, -inf);
    cases.push_back({"all-neg-inf", all_neg, params(1.0F, 0.95F, 0)});
    std::vector<float> all_nan(full_vocab, nan_value);
    cases.push_back({"all-nan", all_nan, params(1.0F, 0.95F, 0)});
    auto huge = llm_logits(rng, full_vocab, 1e37F, 0);
    huge[3] = 3.0e38F;
    huge[4] = -3.0e38F;
    cases.push_back({"huge", huge, params(1.0F, 0.95F, 0)});
    cases.push_back({"huge-tinyT", huge, params(1e-9F, 0.95F, 0)});
    auto ties = llm_logits(rng, full_vocab, 2.0F, 0);
    for (int i = 0; i < 50; ++i) ties[rng() % full_vocab] = 12.0F;
    cases.push_back({"top-ties", ties, params(1.0F, 0.95F, 0)});
    cases.push_back({"top-ties-topk10", ties, params(1.0F, 1.0F, 10)});
    cases.push_back({"top-ties-tinyT", ties, params(1e-9F, 1.0F, 0)});
    auto pos_inf_T = llm_logits(rng, full_vocab, 2.0F, 5);
    cases.push_back({"infinite-T", pos_inf_T, params(inf, 0.95F, 0)});
    cases.push_back({"greedy-T0", pos_inf_T, params(0.0F, 0.95F, 0)});
    cases.push_back({"greedy-Tnan", pos_inf_T, params(nan_value, 0.95F, 0)});
    auto mode0 = params(1.0F, 0.95F, 0);
    mode0.mode = 0;
    cases.push_back({"greedy-mode0", pos_inf_T, mode0});
  }
  // Small-vocabulary adversarial cases.
  for (int vocab : {1, 2, 3, 31, 32, 33, 1023, 1024, 1025, 2047, 2049, 4099}) {
    std::vector<float> x(vocab, 1.0F);
    cases.push_back({"small-flat-" + std::to_string(vocab), x, params(1.0F, 0.7F, 0)});
    auto y = llm_logits(rng, vocab, 3.0F, vocab > 8 ? 3 : 0);
    cases.push_back({"small-llm-" + std::to_string(vocab), y, params(1.0F, 0.95F, vocab / 3)});
  }
  // Random cases: realistic logits across the parameter grid.
  for (int c = 0; c < random_cases; ++c) {
    const bool small = c % 5 == 4;
    const int vocab = small ? 1 + static_cast<int>(rng() % 20000) : full_vocab;
    const float sigma = pick(std::array<float, 5>{0.5F, 1.5F, 2.5F, 4.0F, 8.0F});
    auto x = llm_logits(rng, vocab, sigma, static_cast<int>(rng() % 40));
    if (c % 7 == 0)  // quantized logits: many exact ties
      for (auto& v : x) v = std::round(v * 4.0F) / 4.0F;
    if (c % 11 == 0)
      for (int i = 0; i < 20; ++i) x[rng() % vocab] = (i % 2) ? -inf : nan_value;
    cases.push_back({"random-" + std::to_string(c), std::move(x),
                     params(pick(temperatures), pick(top_ps), pick(top_ks))});
  }
  int failures = 0;
  for (const auto& test : cases) {
    const auto r = reference(test.logits, test.params);
    const auto t = device.run(test.logits, test.params);
    if (!matches(r, t)) {
      if (++failures <= 8) report_mismatch(test.name.c_str(), r, t);
      continue;
    }
    if (t.flags & 1U) ++coverage[0];
    if (t.flags & 2U) ++coverage[1];
    if (t.flags & 4U) ++coverage[2];
    if (t.flags & 8U) ++coverage[3];
    if (t.flags & 16U) ++coverage[4];
    if (t.flags & 32U) ++coverage[5];
  }
  std::printf("exactness: cases=%zu mismatches=%d sampled=%d degenerate=%d topk=%d "
              "topk_refined=%d topp_refined=%d id_ranked=%d\n",
              cases.size(), failures, coverage[0], coverage[1], coverage[2], coverage[3],
              coverage[4], coverage[5]);
  return failures;
}

// ---- 4. TP2 rank agreement ----
struct FakePeer {
  const float* peer_shard;  // the other rank's shard in its own buffer
  int rank;
};

bool fake_all_gather(void* opaque, const void* send, void* recv, std::size_t count, void* stream) {
  const auto* peer = static_cast<const FakePeer*>(opaque);
  auto* out = static_cast<float*>(recv);
  const auto s = static_cast<cudaStream_t>(stream);
  return cudaMemcpyAsync(out + peer->rank * count, send, count * 4, cudaMemcpyDeviceToDevice,
                         s) == cudaSuccess &&
         cudaMemcpyAsync(out + (1 - peer->rank) * count, peer->peer_shard, count * 4,
                         cudaMemcpyDeviceToDevice, s) == cudaSuccess;
}

int test_rank_agreement(Device& device, int trials) {
  std::mt19937_64 rng(0x7a2);
  constexpr int local = full_vocab / 2;
  float *buffer[2]{}, *gathered[2]{};
  for (int r = 0; r < 2; ++r) {
    check(cudaMalloc(&buffer[r], full_vocab * 4), "malloc");
    check(cudaMalloc(&gathered[r], full_vocab * 4), "malloc");
  }
  const int offset[2]{64, local};
  int failures = 0;
  for (int trial = 0; trial < trials; ++trial) {
    auto x = llm_logits(rng, full_vocab, 2.5F, 20);
    if (trial % 3 == 0) x[1] = 40.0F;  // EOS-like id inside rank 0's former header span
    v4::SamplerParams p;
    p.mode = 1;
    p.temperature = trial % 2 ? 1.0F : 0.6F;
    p.top_p = 0.95F;
    p.top_k = trial % 4 == 0 ? 20 : 0;
    p.seed = rng();
    p.position = rng() % 1000000;
    for (int r = 0; r < 2; ++r) {
      // Unrelated garbage in the other half and a header at [0, 4).
      std::vector<float> host(full_vocab, -123.0F);
      std::copy(x.begin() + r * local, x.begin() + (r + 1) * local, host.begin() + offset[r]);
      host[0] = 7.0F;
      host[1] = 1.0F;
      host[2] = 9.0F;
      host[3] = 64641.0F;
      check(cudaMemcpy(buffer[r], host.data(), full_vocab * 4, cudaMemcpyHostToDevice), "up");
    }
    check(cudaMemcpy(device.params, &p, sizeof(p), cudaMemcpyHostToDevice), "params");
    long long tokens[2]{};
    for (int r = 0; r < 2; ++r) {
      FakePeer peer{buffer[1 - r] + offset[1 - r], r};
      mirage_deepseek_v4_record_lm_head_layout(2, offset[r], local);
      check(mirage_deepseek_v4_sample_lm_head(buffer[r], full_vocab, gathered[r], fake_all_gather,
                                              &peer, device.params, device.workspace,
                                              device.token, nullptr, nullptr),
            "sample_lm_head");
      check(cudaDeviceSynchronize(), "sync");
      check(cudaMemcpy(&tokens[r], device.token, 8, cudaMemcpyDeviceToHost), "down");
    }
    const auto r = reference(x, p);
    if (tokens[0] != tokens[1] || tokens[0] != r.token) {
      if (++failures <= 4)
        std::fprintf(stderr, "rank disagreement trial %d: rank0=%lld rank1=%lld ref=%lld\n", trial,
                     tokens[0], tokens[1], static_cast<long long>(r.token));
    }
  }
  // Full (replicated) layout samples the buffer in place.
  {
    auto x = llm_logits(rng, full_vocab, 2.5F, 20);
    v4::SamplerParams p;
    p.mode = 1;
    p.temperature = 1.0F;
    p.top_p = 0.95F;
    p.seed = 99;
    p.position = 12345;
    check(cudaMemcpy(buffer[0], x.data(), full_vocab * 4, cudaMemcpyHostToDevice), "up");
    check(cudaMemcpy(device.params, &p, sizeof(p), cudaMemcpyHostToDevice), "params");
    mirage_deepseek_v4_record_lm_head_layout(1, 0, full_vocab);
    check(mirage_deepseek_v4_sample_lm_head(buffer[0], full_vocab, nullptr, nullptr, nullptr,
                                            device.params, device.workspace, device.token, nullptr,
                                            nullptr),
          "sample_lm_head full");
    check(cudaDeviceSynchronize(), "sync");
    long long token{};
    check(cudaMemcpy(&token, device.token, 8, cudaMemcpyDeviceToHost), "down");
    if (token != reference(x, p).token) ++failures;
    // A shard layout without a gather is refused.
    mirage_deepseek_v4_record_lm_head_layout(2, 64, local);
    if (mirage_deepseek_v4_sample_lm_head(buffer[0], full_vocab, nullptr, nullptr, nullptr,
                                          device.params, device.workspace, device.token, nullptr,
                                          nullptr) == 0)
      ++failures;
    mirage_deepseek_v4_record_lm_head_layout(0, 0, 0);
  }
  for (int r = 0; r < 2; ++r) {
    cudaFree(buffer[r]);
    cudaFree(gathered[r]);
  }
  std::printf("rank_agreement: trials=%d failures=%d\n", trials, failures);
  return failures;
}

// ---- 4b. TP candidate exchange (M7b), two ranks emulated on one GPU ----
// A TP2 vocab split as the V4 lm_head node lays it out, for any vocab: rank
// r owns global ids [r * local, (r + 1) * local), rank 0's shard 64 floats
// into its logits buffer and rank 1's at `local`.
struct Shape {
  int vocab;
  int local;
  int offset[2];
};
constexpr Shape make_shape(int vocab) { return {vocab, vocab / 2, {64, vocab / 2}}; }
constexpr Shape v4_shape = make_shape(full_vocab);
constexpr Shape alt_shape = make_shape(2 * 38917);  // another vocab (odd shard length)

// Rank r's LM-head buffer as the lm_head node leaves it: garbage, its shard
// at its offset, and the local-argmax header at the start written by the real
// local-argmax kernel and then sum all-reduced (emulated; the peer's slots are
// 0.0, so a -0.0 maximum arrives as +0.0).
void upload_rank_buffers(const std::vector<float>& x, float* const buffer[2], const Shape& shape) {
  std::array<float, 8> parts{};
  for (int r = 0; r < 2; ++r) {
    std::vector<float> host(shape.vocab, -77.0F);
    std::copy(x.begin() + r * shape.local, x.begin() + (r + 1) * shape.local,
              host.begin() + shape.offset[r]);
    check(cudaMemcpy(buffer[r], host.data(), shape.vocab * 4, cudaMemcpyHostToDevice), "up");
    check(mirage_deepseek_v4_local_argmax(buffer[r] + shape.offset[r], shape.local,
                                          r * shape.local, buffer[r], r, nullptr),
          "local argmax");
    check(cudaMemcpy(parts.data() + 4 * r, buffer[r], 16, cudaMemcpyDeviceToHost), "header");
  }
  std::array<float, 4> reduced{};
  for (int i = 0; i < 4; ++i) reduced[i] = parts[i] + parts[4 + i];
  for (int r = 0; r < 2; ++r)
    check(cudaMemcpy(buffer[r], reduced.data(), 16, cudaMemcpyHostToDevice), "header");
}

struct TpRanks {
  Shape shape;
  float* buffer[2]{};
  void* workspace[2]{};
  void* send[2]{};
  unsigned char* recv[2]{};
  v4::SamplerDecision* decision[2]{};
  long long* slot[2]{};
  long long* slots[2]{};
  v4::SamplerParams* params{};
  std::size_t block{};
  explicit TpRanks(const Shape& value) : shape(value) {
    block = mirage_deepseek_v4_sampler_tp_block_bytes(2);
    for (int r = 0; r < 2; ++r) {
      check(cudaMalloc(&buffer[r], shape.vocab * 4), "malloc");
      check(cudaMalloc(&workspace[r], mirage_deepseek_v4_sampler_tp_workspace_bytes(shape.local)),
            "malloc");
      check(cudaMalloc(&send[r], block), "malloc");
      check(cudaMalloc(&recv[r], 2 * block), "malloc");
      check(cudaMalloc(&decision[r], sizeof(v4::SamplerDecision)), "malloc");
      check(cudaMalloc(&slot[r], 8), "malloc");
      check(cudaMalloc(&slots[r], 16), "malloc");
    }
    check(cudaMalloc(&params, sizeof(v4::SamplerParams)), "malloc");
  }
  ~TpRanks() {
    for (int r = 0; r < 2; ++r) {
      cudaFree(buffer[r]);
      cudaFree(workspace[r]);
      cudaFree(send[r]);
      cudaFree(recv[r]);
      cudaFree(decision[r]);
      cudaFree(slot[r]);
      cudaFree(slots[r]);
    }
    cudaFree(params);
  }
  TpRanks(const TpRanks&) = delete;
  TpRanks& operator=(const TpRanks&) = delete;
  int local(int r, cudaStream_t stream = nullptr) {
    return mirage_deepseek_v4_sample_tp_local(buffer[r], shape.offset[r], shape.local, r, 2, params,
                                              workspace[r], send[r], stream);
  }
  int merge(int r, cudaStream_t stream = nullptr) {
    return mirage_deepseek_v4_sample_tp_merge(recv[r], 2, params, decision[r], stream);
  }
  int scan(int r, cudaStream_t stream = nullptr) {
    return mirage_deepseek_v4_sample_tp_scan(decision[r], shape.offset[r], shape.local, r,
                                             workspace[r], slot[r], stream);
  }
  // Both ranks' local stages, the emulated all-gather and both merges.
  std::array<v4::SamplerDecision, 2> run(const v4::SamplerParams& p) {
    check(cudaMemcpy(params, &p, sizeof(p), cudaMemcpyHostToDevice), "params");
    for (int r = 0; r < 2; ++r) {
      check(cudaMemset(decision[r], 0xa5, sizeof(v4::SamplerDecision)), "decision clear");
      check(local(r), "tp_local");
    }
    for (int r = 0; r < 2; ++r)
      for (int from = 0; from < 2; ++from)
        check(cudaMemcpy(recv[r] + from * block, send[from], block, cudaMemcpyDeviceToDevice),
              "exchange");
    for (int r = 0; r < 2; ++r) check(merge(r), "tp_merge");
    check(cudaDeviceSynchronize(), "tp sync");
    std::array<v4::SamplerDecision, 2> out{};
    for (int r = 0; r < 2; ++r)
      check(cudaMemcpy(&out[r], decision[r], sizeof(out[r]), cudaMemcpyDeviceToHost), "decision");
    return out;
  }
  // Owner scan on both ranks, the emulated 8-byte all-gather and both finishes.
  std::array<long long, 2> scan_all() {
    for (int r = 0; r < 2; ++r) check(scan(r), "tp_scan");
    for (int r = 0; r < 2; ++r)
      for (int from = 0; from < 2; ++from)
        check(cudaMemcpy(slots[r] + from, slot[from], 8, cudaMemcpyDeviceToDevice), "slots");
    for (int r = 0; r < 2; ++r)
      check(mirage_deepseek_v4_sample_tp_finish(slots[r], decision[r], nullptr), "tp_finish");
    check(cudaDeviceSynchronize(), "scan sync");
    std::array<long long, 2> tokens{};
    for (int r = 0; r < 2; ++r) {
      v4::SamplerDecision d{};
      check(cudaMemcpy(&d, decision[r], sizeof(d), cudaMemcpyDeviceToHost), "decision");
      tokens[r] = d.token;
    }
    return tokens;
  }
};

int test_tp_candidates(Device& device, const Shape& shape, int random_cases, bool adversarial,
                       std::array<int, 3>& paths) {
  std::mt19937_64 rng(0x7b7b + static_cast<unsigned>(shape.vocab));
  TpRanks ranks(shape);
  const int vocab = shape.vocab, local = shape.local;
  const float temperatures[]{1e-9F, 0.2F, 0.6F, 0.7F, 1.0F, 1.0F, 1.0F, 1.3F, 2.0F, 50.0F};
  const float top_ps[]{0.95F, 0.95F, 0.95F, 0.9F, 0.8F, 0.5F, 0.99F, 1.0F, 1.0F, 1e-9F, nan_value};
  const std::uint32_t top_ks[]{0, 0, 0, 0, 1, 5, 40, 100, 1000, 3000, 5000, 129280};
  auto pick = [&](const auto& array) {
    return array[std::uniform_int_distribution<std::size_t>(0, std::size(array) - 1)(rng)];
  };
  auto params = [&](float t, float top_p, std::uint32_t top_k) {
    v4::SamplerParams value;
    value.mode = 1;
    value.temperature = t;
    value.top_p = top_p;
    value.top_k = top_k;
    value.seed = rng();
    value.position = rng() >> (rng() % 64);
    return value;
  };
  std::vector<Case> cases;
  if (adversarial) {
    auto llm = llm_logits(rng, vocab, 2.5F, 20);
    cases.push_back({"llm-agent", llm, params(1.0F, 0.95F, 0)});
    cases.push_back({"llm-top_p1", llm, params(1.0F, 1.0F, 0)});
    cases.push_back({"llm-topk40", llm, params(0.7F, 0.95F, 40)});
    cases.push_back({"llm-topk5000", llm, params(1.0F, 0.95F, 5000)});
    cases.push_back({"llm-tinyT-top_p1", llm, params(1e-9F, 1.0F, 0)});
    auto peaked = llm_logits(rng, vocab, 2.0F, 0);
    for (int j = 0; j < 10; ++j) peaked[rng() % vocab] = 22.0F - static_cast<float>(j);
    cases.push_back({"peaked-agent", peaked, params(1.0F, 0.95F, 0)});
    cases.push_back({"peaked-top_p1", peaked, params(1.0F, 1.0F, 0)});
    std::vector<float> flat(vocab, 0.25F);
    cases.push_back({"flat", flat, params(1.0F, 0.95F, 0)});
    cases.push_back({"flat-top_p1", flat, params(1.0F, 1.0F, 0)});
    cases.push_back({"flat-topk3", flat, params(1.0F, 0.95F, 3)});
    std::vector<float> few(vocab);
    const float levels[]{0.0F, -0.5F, -1.0F, -3.0F, -30.0F};
    for (auto& v : few) v = pick(levels);
    cases.push_back({"few-levels", few, params(1.0F, 0.95F, 0)});
    cases.push_back({"few-levels-top_p1", few, params(1.0F, 1.0F, 0)});
    auto ties = llm_logits(rng, vocab, 2.0F, 0);
    for (int i = 0; i < 50; ++i) ties[rng() % vocab] = 12.0F;
    ties[3] = ties[local + 3] = 12.0F;  // the maximum tied across the shards
    cases.push_back({"top-ties", ties, params(1.0F, 0.95F, 0)});
    cases.push_back({"top-ties-topk10", ties, params(1.0F, 1.0F, 10)});
    cases.push_back({"top-ties-tinyT", ties, params(1e-9F, 0.5F, 0)});
    // Rank 1's top bucket alone exceeds its candidate budget: it lists no
    // token and its theta bounds the merged prefix (rank 0's 100 tokens).
    std::vector<float> asym(vocab, -50.0F);
    for (int i = 0; i < 3000; ++i) asym[local + static_cast<int>(rng() % local)] = 10.0F;
    for (int i = 0; i < 100; ++i) asym[i * 97] = 11.0F;
    cases.push_back({"asym-top_p0.05", asym, params(1.0F, 0.05F, 0)});
    cases.push_back({"asym-top_p0.3", asym, params(1.0F, 0.3F, 0)});
    cases.push_back({"asym-topk100", asym, params(1.0F, 1.0F, 100)});
    cases.push_back({"asym-topk101", asym, params(1.0F, 1.0F, 101)});
    cases.push_back({"asym-top_p1", asym, params(1.0F, 1.0F, 0)});
    // Exactly the budget on rank 0 (all listed), one more on rank 1 (none).
    std::vector<float> budget(vocab, -50.0F);
    const int limit = mirage_deepseek_v4_sampler_tp_candidates(2);
    for (int i = 0; i < limit; ++i) budget[i * (local / limit)] = 5.0F;
    for (int i = 0; i <= limit; ++i) budget[local + i * (local / (limit + 1))] = 4.0F;
    cases.push_back({"budget-top_p0.5", budget, params(1.0F, 0.5F, 0)});
    cases.push_back({"budget-top_p1", budget, params(1.0F, 1.0F, 0)});
    cases.push_back({"budget-topk2048", budget, params(1.0F, 1.0F, 2048)});
    cases.push_back({"budget-topk2049", budget, params(1.0F, 1.0F, 2049)});
    auto specials = llm_logits(rng, vocab, 2.5F, 12);
    for (int i = 0; i < 400; ++i) specials[rng() % vocab] = -inf;
    for (int i = 0; i < 400; ++i) specials[rng() % vocab] = nan_value;
    cases.push_back({"neg-inf-nan", specials, params(1.0F, 0.95F, 0)});
    cases.push_back({"neg-inf-nan-topk30", specials, params(0.8F, 0.9F, 30)});
    auto plus = specials;
    plus[77] = inf;
    plus[local + 5] = inf;
    cases.push_back({"pos-inf-both-shards", plus, params(1.0F, 0.95F, 0)});
    cases.push_back({"pos-inf-top_p1", plus, params(1.0F, 1.0F, 0)});
    std::vector<float> all_nan(vocab, nan_value);
    cases.push_back({"all-nan", all_nan, params(1.0F, 0.95F, 0)});
    std::vector<float> all_neg(vocab, -inf);
    cases.push_back({"all-neg-inf", all_neg, params(1.0F, 1.0F, 0)});
    auto half_nan = llm;
    std::fill(half_nan.begin(), half_nan.begin() + local, nan_value);
    cases.push_back({"rank0-all-nan", half_nan, params(0.5F, 0.95F, 0)});
    cases.push_back({"rank0-all-nan-top_p1", half_nan, params(1.0F, 1.0F, 0)});
    // The greedy logit is -0.0 (smallest id); the all-reduced header carries +0.0.
    auto zero = llm_logits(rng, vocab, 2.0F, 0);
    for (auto& v : zero) v = -std::fabs(v) - 1.0F;
    zero[5] = -0.0F;
    zero[9] = 0.0F;
    zero[local + 1] = -0.0F;
    cases.push_back({"max-neg-zero", zero, params(0.05F, 0.95F, 0)});
    cases.push_back({"max-neg-zero-top_p1", zero, params(0.05F, 1.0F, 0)});
    auto huge = llm_logits(rng, vocab, 1e37F, 0);
    huge[3] = 3.0e38F;
    cases.push_back({"huge", huge, params(1.0F, 0.95F, 0)});
    auto greedy = params(1.0F, 0.95F, 0);
    greedy.mode = 0;
    cases.push_back({"mode0", llm, greedy});
    cases.push_back({"T0", llm, params(0.0F, 0.95F, 0)});
    cases.push_back({"Tnan", llm, params(nan_value, 0.95F, 0)});
    std::vector<float> sparse(vocab, -40.0F);
    for (int i = 0; i < 300; ++i) sparse[rng() % vocab] = static_cast<float>(rng() % 20);
    cases.push_back({"sparse-top_p1", sparse, params(1.0F, 1.0F, 0)});
    cases.push_back({"sparse-topk200", sparse, params(1.0F, 1.0F, 200)});
  }
  for (int c = 0; c < random_cases; ++c) {
    const float sigma = pick(std::array<float, 5>{0.5F, 1.5F, 2.5F, 4.0F, 8.0F});
    auto x = llm_logits(rng, vocab, sigma, static_cast<int>(rng() % 40));
    if (c % 7 == 0)  // quantized logits: many exact ties
      for (auto& v : x) v = std::round(v * 4.0F) / 4.0F;
    if (c % 11 == 0)
      for (int i = 0; i < 20; ++i) x[rng() % vocab] = (i % 2) ? -inf : nan_value;
    cases.push_back({"random-" + std::to_string(c), std::move(x),
                     params(pick(temperatures), pick(top_ps), pick(top_ks))});
  }
  int failures = 0;
  std::array<int, 3> counts{};
  const auto fail = [&](const Case& test, const char* what, long long got, long long want) {
    if (++failures <= 8)
      std::fprintf(stderr, "TP vocab %d %s: %s got=%lld want=%lld\n", vocab, test.name.c_str(),
                   what, got, want);
  };
  for (const auto& test : cases) {
    upload_rank_buffers(test.logits, ranks.buffer, shape);
    const auto d = ranks.run(test.params);
    const auto r = reference(test.logits, test.params);
    if (std::memcmp(&d[0], &d[1], sizeof(d[0])) != 0) {
      fail(test, "rank decisions differ", d[0].path, d[1].path);
      continue;
    }
    const auto& decision = d[0];
    if (decision.path > 2) {
      fail(test, "path", decision.path, 2);
      continue;
    }
    ++counts[decision.path];
    const auto field = [&](const char* what, u64 got, u64 want) {
      if (got != want) fail(test, what, static_cast<long long>(got), static_cast<long long>(want));
    };
    if (decision.path != 2) {
      if (!r.sampled) fail(test, "candidate path on a non-sampled draw", decision.path, 2);
      field("P", decision.positive, r.positive);
      field("Q", decision.total_mass, r.total_mass);
      field("Z", decision.kept_mass, r.kept_mass);
      field("tau", decision.threshold, r.threshold);
      field("N", decision.nucleus_mass, r.nucleus_mass);
      field("u", decision.draw, r.draw);
    }
    if (decision.path == 0) {
      field("boundary key", decision.boundary_key, r.boundary_key);
      field("boundary id", decision.boundary_id, r.boundary_id);
      field("n", decision.nucleus_count, r.nucleus_count);
      if (decision.token != r.token) fail(test, "resolved token", decision.token, r.token);
    } else if (decision.path == 1) {
      if (r.nucleus_count != r.positive ||
          (test.params.top_k != 0 && test.params.top_k < r.positive))
        fail(test, "owner scan with a partial nucleus", r.nucleus_count, r.positive);
      const auto tokens = ranks.scan_all();
      if (tokens[0] != r.token || tokens[1] != r.token)
        fail(test, "owner-scan token", tokens[0] != r.token ? tokens[0] : tokens[1], r.token);
    } else {
      const auto t = device.run(test.logits, test.params);
      if (t.token != r.token) fail(test, "full token", t.token, r.token);
    }
  }
  for (int path = 0; path < 3; ++path) paths[path] += counts[path];
  std::printf("tp_candidates: vocab=%d (shards %d, rank 0 at float 64) cases=%zu failures=%d "
              "resolved=%d owner_scan=%d full=%d (candidates per rank %d, block %zu bytes)\n",
              vocab, local, cases.size(), failures, counts[0], counts[1], counts[2],
              mirage_deepseek_v4_sampler_tp_candidates(2), ranks.block);
  return failures;
}

// ---- 4c. the harness TokenSampler on one GPU (both ranks emulated) ----
// The fake all-gather of rank `rank` also enqueues the peer's stages on the
// same stream (its local stage and merge for the candidate block, its owner
// scan for the 8-byte slots, its shard for the full exchange), so a single
// TokenSampler sees exactly the bytes NCCL would deliver.
struct FakeTpPeer {
  int rank;
  TpRanks* peers;  // peers->*[1 - rank]: the emulated peer's buffers
};

bool fake_tp_gather(void* opaque, const void* send, void* recv, std::size_t count, void* stream) {
  const auto* f = static_cast<const FakeTpPeer*>(opaque);
  auto& t = *f->peers;
  const auto s = static_cast<cudaStream_t>(stream);
  const std::size_t bytes = count * sizeof(float);
  const int peer = 1 - f->rank;
  auto* out = static_cast<unsigned char*>(recv);
  const auto copy = [&](void* to, const void* from) {
    return cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, s) == cudaSuccess;
  };
  if (bytes == t.block) {
    return t.local(peer, s) == 0 && copy(out + f->rank * bytes, send) &&
           copy(out + peer * bytes, t.send[peer]) && copy(t.recv[peer] + f->rank * bytes, send) &&
           copy(t.recv[peer] + peer * bytes, t.send[peer]) && t.merge(peer, s) == 0;
  }
  if (bytes == sizeof(long long))
    return t.scan(peer, s) == 0 && copy(out + f->rank * bytes, send) &&
           copy(out + peer * bytes, t.slot[peer]);
  return copy(out + f->rank * bytes, send) &&
         copy(out + peer * bytes, t.buffer[peer] + t.shape.offset[peer]);
}

// Explicit layouts (no V4 lm_head record): the TP2 split of alt_shape.
using HarnessLayout = mirage::experiments::deepseek_v4::LogitsLayout;
using PortView = mirage::model_runtime_candidate::BufferView;
HarnessLayout alt_rank0(const PortView&) {
  return {HarnessLayout::shard, alt_shape.offset[0], alt_shape.local, 0, true};
}
HarnessLayout alt_rank1(const PortView&) {
  return {HarnessLayout::shard, alt_shape.offset[1], alt_shape.local, 1, true};
}

int test_token_sampler(int draws, std::array<int, 3>& glue_paths) {
  namespace v4h = mirage::experiments::deepseek_v4;
  std::mt19937_64 rng(0x7a17);
  int failures = 0;
  double candidate_us = 0.0, full_only_us = 0.0;
  struct Mode {
    const char* name;
    bool eager, candidates, explicit_layout;
  };
  for (const Mode mode : {Mode{"graph", false, true, false}, Mode{"eager", true, true, false},
                          Mode{"graph, MIRAGE_V4_SAMPLER_TP=0", false, false, false},
                          Mode{"graph, explicit layouts, vocab 77834", false, true, true}}) {
    const Shape& shape = mode.explicit_layout ? alt_shape : v4_shape;
    TpRanks ranks(shape);  // buffer[r]: rank r's LM-head buffer; the rest emulates rank r as a peer
    float* full{};
    check(cudaMalloc(&full, shape.vocab * 4), "malloc");
    const auto view = [&](float* device) {
      mirage::model_runtime_candidate::BufferView v;
      v.device = device;
      v.bytes = static_cast<std::size_t>(shape.vocab) * sizeof(float);
      v.dtype = mirage::ScalarType::fp32;
      v.rank = 2;
      v.shape[0] = 1;
      v.shape[1] = shape.vocab;
      return v;
    };
    if (mode.eager) setenv("MIRAGE_V4_SAMPLER_EAGER", "1", 1);
    else unsetenv("MIRAGE_V4_SAMPLER_EAGER");
    if (mode.candidates) unsetenv("MIRAGE_V4_SAMPLER_TP");
    else setenv("MIRAGE_V4_SAMPLER_TP", "0", 1);
    FakeTpPeer fakes[2]{{0, &ranks}, {1, &ranks}};
    v4h::TokenSampler rank0(fake_tp_gather, &fakes[0],
                            mode.explicit_layout ? alt_rank0 : v4h::v4_lm_head_layout);
    v4h::TokenSampler rank1(fake_tp_gather, &fakes[1],
                            mode.explicit_layout ? alt_rank1 : v4h::v4_lm_head_layout);
    // Replicated logits: the V4 record (layout 1) or, model-agnostic, the
    // full_logits_layout source that ignores the record.
    v4h::TokenSampler single(nullptr, nullptr,
                             mode.explicit_layout ? v4h::full_logits_layout
                                                  : v4h::v4_lm_head_layout);
    for (int step = 0; step < draws; ++step) {
      std::vector<float> x;
      if (step % 7 == 3) {
        x.assign(shape.vocab, 0.5F);  // flat
      } else {
        x = llm_logits(rng, shape.vocab, 2.5F, 20);
        if (step % 2 == 0)  // peaked: a small nucleus
          for (int j = 0; j < 8; ++j) x[rng() % shape.vocab] = 24.0F - static_cast<float>(j);
      }
      if (step % 5 == 0) x[2] = 30.0F;  // an id inside rank 0's former header span
      upload_rank_buffers(x, ranks.buffer, shape);
      check(cudaMemcpy(full, x.data(), shape.vocab * 4, cudaMemcpyHostToDevice), "up");
      const v4h::SamplingSettings settings{step % 3 == 0 ? 0.7F : 1.0F,
                                           step % 4 == 1 ? 1.0F : 0.95F,
                                           step % 6 == 0 ? 40U : 0U, rng()};
      const std::uint64_t position = 1000 + static_cast<std::uint64_t>(step);
      v4::SamplerParams p;
      p.mode = 1;
      p.temperature = settings.temperature;
      p.top_p = settings.top_p;
      p.top_k = settings.top_k;
      p.seed = settings.seed;
      p.position = position;
      check(cudaMemcpy(ranks.params, &p, sizeof(p), cudaMemcpyHostToDevice), "peer params");
      // With explicit layouts the V4 record is deliberately wrong.
      if (mode.explicit_layout) mirage_deepseek_v4_record_lm_head_layout(0, 0, 0);
      else mirage_deepseek_v4_record_lm_head_layout(2, shape.offset[0], shape.local);
      const auto t0 = rank0.draw(view(ranks.buffer[0]), settings, position);
      if (!mode.explicit_layout)
        mirage_deepseek_v4_record_lm_head_layout(2, shape.offset[1], shape.local);
      const auto t1 = rank1.draw(view(ranks.buffer[1]), settings, position);
      if (!mode.explicit_layout) mirage_deepseek_v4_record_lm_head_layout(1, 0, shape.vocab);
      const auto t2 = single.draw(view(full), settings, position);
      const auto expected = reference(x, p).token;
      if (t0 != expected || t1 != expected || t2 != expected) {
        if (++failures <= 4)
          std::fprintf(stderr, "TokenSampler %s step %d: rank0=%lld rank1=%lld single=%lld ref=%lld\n",
                       mode.name, step, static_cast<long long>(t0), static_cast<long long>(t1),
                       static_cast<long long>(t2), static_cast<long long>(expected));
      }
    }
    if (rank0.paths() != rank1.paths()) {
      std::fprintf(stderr, "TokenSampler %s: rank paths differ %s vs %s\n", mode.name,
                   rank0.paths().c_str(), rank1.paths().c_str());
      ++failures;
    }
    int counts[3]{};
    std::sscanf(rank0.paths().c_str(), "%d/%d/%d", &counts[0], &counts[1], &counts[2]);
    if (counts[0] + counts[1] + counts[2] != draws || (!mode.candidates && counts[2] != draws)) {
      std::fprintf(stderr, "TokenSampler %s: path counts %s\n", mode.name, rank0.paths().c_str());
      ++failures;
    }
    if (mode.candidates && !mode.eager && !mode.explicit_layout) {
      candidate_us = rank0.mean_us();
      for (int path = 0; path < 3; ++path) glue_paths[path] = counts[path];
    }
    if (!mode.candidates) full_only_us = rank0.mean_us();
    // A shard layout without a gather is refused (V4 record).
    if (!mode.explicit_layout) {
      mirage_deepseek_v4_record_lm_head_layout(2, shape.offset[0], shape.local);
      bool refused = false;
      try {
        single.draw(view(ranks.buffer[0]), {1.0F, 1.0F, 0, 1}, 1);
      } catch (const std::exception&) {
        refused = true;
      }
      failures += refused ? 0 : 1;
    }
    std::printf("token_sampler(%s): draws=%d per rank, paths(resolved/owner/full) rank0=%s "
                "rank1=%s, host mean per draw rank0=%.1f us (includes the emulated peer's "
                "stages), single=%.1f us\n",
                mode.name, draws, rank0.paths().c_str(), rank1.paths().c_str(), rank0.mean_us(),
                single.mean_us());
    cudaFree(full);
  }
  unsetenv("MIRAGE_V4_SAMPLER_EAGER");
  unsetenv("MIRAGE_V4_SAMPLER_TP");
  mirage_deepseek_v4_record_lm_head_layout(0, 0, 0);
  std::printf("token_sampler: failures=%d graph mean us candidates=%.1f full-only=%.1f\n",
              failures, candidate_us, full_only_us);
  return failures;
}

// ---- 5. statistics ----
int test_statistics(Device& device, int draws) {
  // 24 logits with a long-ish tail; T = 0.8, top_p = 0.9 and T = 1.2, top_k = 6.
  const std::vector<float> x{4.0F, 3.5F, 3.5F, 3.0F, 2.2F, 2.0F, 1.7F, 1.1F, 0.9F, 0.5F, 0.0F,
                             -0.2F, -0.7F, -1.0F, -1.5F, -2.0F, -2.5F, -3.0F, -4.0F, -5.0F,
                             -6.0F, -8.0F, -12.0F, -30.0F};
  int failures = 0;
  struct Setting {
    float temperature, top_p;
    std::uint32_t top_k;
  };
  for (const Setting setting : {Setting{0.8F, 0.9F, 0}, Setting{1.2F, 1.0F, 6},
                                Setting{1.0F, 1.0F, 0}}) {
    v4::SamplerParams p;
    p.mode = 1;
    p.temperature = setting.temperature;
    p.top_p = setting.top_p;
    p.top_k = setting.top_k;
    p.seed = 0x1234abcdULL;
    const auto base = reference(x, p);
    // Exact nucleus probabilities (q_i / N) and fp64 softmax renormalized.
    const float inv = math::inverse_temperature(p.temperature);
    std::vector<double> expected(x.size(), 0.0), softmax(x.size(), 0.0);
    std::vector<int> order(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) order[i] = static_cast<int>(i);
    std::vector<std::uint32_t> key(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) key[i] = math::weight_key(x[i], x[0], inv);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      return key[a] != key[b] ? key[a] > key[b] : a < b;
    });
    double softmax_total = 0.0;
    for (std::uint32_t j = 0; j < base.nucleus_count; ++j) {
      const int i = order[j];
      expected[i] = static_cast<double>(math::key_mass(key[i])) /
                    static_cast<double>(base.nucleus_mass);
      softmax[i] = std::exp((static_cast<double>(x[i]) - x[0]) / setting.temperature);
      softmax_total += softmax[i];
    }
    for (auto& v : softmax) v /= softmax_total;
    check(cudaMemcpy(device.logits, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up");
    std::vector<int> counts(x.size(), 0);
    int exact_mismatch = 0;
    for (int d = 0; d < draws; ++d) {
      p.position = 1000 + static_cast<u64>(d);
      const auto t = device.run(x, p, false);
      if (d < 2000 && t.token != reference(x, p).token) ++exact_mismatch;
      ++counts[t.token];
    }
    double chi2 = 0.0, worst_softmax = 0.0;
    int dof = -1, outside = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (expected[i] == 0.0) {
        outside += counts[i];
        continue;
      }
      const double e = expected[i] * draws;
      chi2 += (counts[i] - e) * (counts[i] - e) / e;
      ++dof;
      worst_softmax = std::max(worst_softmax, std::fabs(expected[i] - softmax[i]));
    }
    // Chi-square upper tail p ~ 1e-6 bound: dof + 5.5 sqrt(2 dof) + 20.
    const double limit = dof + 5.5 * std::sqrt(2.0 * dof) + 20.0;
    const bool ok = outside == 0 && exact_mismatch == 0 && chi2 < limit && worst_softmax < 1e-6;
    std::printf("statistics: T=%.1f top_p=%.2f top_k=%u draws=%d nucleus=%u chi2=%.1f (dof %d, "
                "limit %.1f) outside=%d exact_mismatch=%d |q/N-softmax|max=%.2g %s\n",
                setting.temperature, setting.top_p, setting.top_k, draws, base.nucleus_count,
                chi2, dof, limit, outside, exact_mismatch, worst_softmax, ok ? "ok" : "FAIL");
    failures += ok ? 0 : 1;
  }
  return failures;
}

// ---- 6. greedy unchanged ----
int test_greedy(Device& device, int trials) {
  std::mt19937_64 rng(0x6ee);
  constexpr int local = full_vocab / 2;
  float* shards{};
  float* header{};
  long long* greedy{};
  check(cudaMalloc(&shards, full_vocab * 4), "malloc");
  check(cudaMalloc(&header, 2 * 16), "malloc");
  check(cudaMalloc(&greedy, 8), "malloc");
  int failures = 0;
  for (int trial = 0; trial < trials; ++trial) {
    auto x = llm_logits(rng, full_vocab, 3.0F, trial % 5);
    if (trial % 3 == 0)
      for (int i = 0; i < 30; ++i) x[rng() % full_vocab] = nan_value;
    if (trial % 4 == 0)  // exact ties across the shard boundary
      x[5] = x[64641] = x[100000] = 1e3F;
    if (trial == 1) std::fill(x.begin(), x.end(), nan_value);
    if (trial == 2) std::fill(x.begin(), x.end(), -inf);
    check(cudaMemcpy(shards, x.data(), full_vocab * 4, cudaMemcpyHostToDevice), "up");
    // Local argmax of each rank's shard into its header, emulated sum all-reduce.
    std::array<float, 8> parts{};
    for (int r = 0; r < 2; ++r) {
      check(mirage_deepseek_v4_local_argmax(shards + r * local, local, r * local, header + 4 * r, r,
                                            nullptr),
            "local argmax");
    }
    check(cudaMemcpy(parts.data(), header, 32, cudaMemcpyDeviceToHost), "down");
    const std::array<float, 4> reduced{parts[0] + parts[4], parts[1] + parts[5], parts[2] + parts[6],
                                       parts[3] + parts[7]};
    check(cudaMemcpy(header, reduced.data(), 16, cudaMemcpyHostToDevice), "up");
    check(mirage_deepseek_v4_greedy_from_local(header, greedy, nullptr), "greedy_from_local");
    long long expected{};
    check(cudaMemcpy(&expected, greedy, 8, cudaMemcpyDeviceToHost), "down");
    v4::SamplerParams p;
    p.mode = trial % 2;
    p.temperature = p.mode ? 0.0F : 1.0F;
    const auto t = device.run(x, p);
    const auto r = reference(x, p);
    // All-NaN: the local-argmax kernels yield their base index 0, as defined.
    if (t.token != expected || r.token != expected || (t.flags & 1U) != 0) {
      if (++failures <= 4)
        std::fprintf(stderr, "greedy trial %d: local=%lld sampler=%lld ref=%lld\n", trial, expected,
                     static_cast<long long>(t.token), static_cast<long long>(r.token));
    }
  }
  // Shifting rank 0's LM-head shard by 64 floats: identical GEMV twin bits
  // and local-argmax header.
  {
    constexpr int rows = 20000, k = 4096;
    std::vector<std::uint16_t> weight(static_cast<std::size_t>(rows) * k), hidden(k);
    std::uniform_int_distribution<int> bits(0, 0x7fff);
    for (auto& w : weight) w = static_cast<std::uint16_t>((bits(rng) & 0x3fff) | 0x3800 | ((rng() & 1) << 15));
    for (auto& h : hidden) h = static_cast<std::uint16_t>((bits(rng) & 0x1fff) | 0x3c00 | ((rng() & 1) << 15));
    void *dweight{}, *dhidden{};
    float* out{};
    check(cudaMalloc(&dweight, weight.size() * 2), "malloc");
    check(cudaMalloc(&dhidden, k * 2), "malloc");
    check(cudaMalloc(&out, (rows + 128) * 4), "malloc");
    check(cudaMemcpy(dweight, weight.data(), weight.size() * 2, cudaMemcpyHostToDevice), "up");
    check(cudaMemcpy(dhidden, hidden.data(), k * 2, cudaMemcpyHostToDevice), "up");
    std::vector<float> plain(rows), shifted(rows);
    check(mirage_deepseek_v4_bf16_gemv_fp32(dweight, k, dhidden, out, rows, k, 16, nullptr), "gemv");
    check(cudaMemcpy(plain.data(), out, rows * 4, cudaMemcpyDeviceToHost), "down");
    check(mirage_deepseek_v4_local_argmax(out, rows, 0, header, 0, nullptr), "argmax plain");
    std::array<float, 4> plain_header{}, shifted_header{};
    check(cudaMemcpy(plain_header.data(), header, 16, cudaMemcpyDeviceToHost), "down");
    check(mirage_deepseek_v4_bf16_gemv_fp32(dweight, k, dhidden, out + 64, rows, k, 16, nullptr),
          "gemv shifted");
    check(cudaMemcpy(shifted.data(), out + 64, rows * 4, cudaMemcpyDeviceToHost), "down");
    check(mirage_deepseek_v4_local_argmax(out + 64, rows, 0, out, 0, nullptr), "argmax shifted");
    check(cudaMemcpy(shifted_header.data(), out, 16, cudaMemcpyDeviceToHost), "down");
    std::vector<float> after(rows);
    check(cudaMemcpy(after.data(), out + 64, rows * 4, cudaMemcpyDeviceToHost), "down");
    const bool same = std::memcmp(plain.data(), shifted.data(), rows * 4) == 0 &&
                      std::memcmp(plain_header.data(), shifted_header.data(), 16) == 0 &&
                      std::memcmp(after.data(), shifted.data(), rows * 4) == 0;
    std::printf("greedy: shard shift gemv/header identical=%d, shard intact after header=%d\n",
                same ? 1 : 0, std::memcmp(after.data(), shifted.data(), rows * 4) == 0 ? 1 : 0);
    failures += same ? 0 : 1;
    cudaFree(dweight);
    cudaFree(dhidden);
    cudaFree(out);
  }
  cudaFree(shards);
  cudaFree(header);
  cudaFree(greedy);
  std::printf("greedy: trials=%d failures=%d\n", trials, failures);
  return failures;
}

// ---- bench ----
void bench(Device& device) {
  std::mt19937_64 rng(0xbe);
  auto x = llm_logits(rng, full_vocab, 2.5F, 30);
  check(cudaMemcpy(device.logits, x.data(), full_vocab * 4, cudaMemcpyHostToDevice), "up");
  v4::SamplerParams* pinned{};
  check(cudaMallocHost(&pinned, sizeof(v4::SamplerParams)), "pinned");
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  struct Setting {
    const char* name;
    std::uint32_t mode;
    float temperature, top_p;
    std::uint32_t top_k;
  };
  for (const Setting setting :
       {Setting{"greedy(mode0)", 0, 1.0F, 1.0F, 0}, Setting{"T1.0 top_p0.95", 1, 1.0F, 0.95F, 0},
        Setting{"T1.0 top_p1.0", 1, 1.0F, 1.0F, 0}, Setting{"T0.7 top_k50 top_p0.95", 1, 0.7F, 0.95F, 50},
        Setting{"T2.0 top_p0.95", 1, 2.0F, 0.95F, 0}}) {
    *pinned = v4::SamplerParams{setting.mode, setting.temperature, setting.top_p, setting.top_k, 7, 0};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    check(cudaMemcpyAsync(device.params, pinned, sizeof(*pinned), cudaMemcpyHostToDevice, stream),
          "params async");
    check(mirage_deepseek_v4_sample(device.logits, full_vocab, device.params, device.workspace,
                                    device.token, nullptr, stream),
          "sample capture");
    check(cudaStreamEndCapture(stream, &graph), "end capture");
    check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    for (int i = 0; i < 20; ++i) check(cudaGraphLaunch(exec, stream), "warm");
    check(cudaStreamSynchronize(stream), "sync");
    cudaEvent_t start{}, stop{};
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
    constexpr int launches = 500;
    check(cudaEventRecord(start, stream), "record");
    for (int i = 0; i < launches; ++i) check(cudaGraphLaunch(exec, stream), "launch");
    check(cudaEventRecord(stop, stream), "record");
    check(cudaEventSynchronize(stop), "sync");
    float ms{};
    check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
    std::printf("bench: %-24s vocab=%d graph(params upload + draw) %.2f us/launch\n", setting.name,
                full_vocab, 1000.0F * ms / launches);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
  }
  cudaStreamDestroy(stream);
  cudaFreeHost(pinned);
}

// ---- bench: the TP candidate exchange (one rank's sequence on one GPU) ----
struct GraphTiming {
  double gpu_us;   // back-to-back replays, per launch
  double host_us;  // launch + stream synchronize, median (the per-draw host cost)
};

GraphTiming time_graph(cudaStream_t stream, const std::function<void()>& enqueue) {
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
  enqueue();
  check(cudaStreamEndCapture(stream, &graph), "end capture");
  check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
  for (int i = 0; i < 20; ++i) check(cudaGraphLaunch(exec, stream), "warm");
  check(cudaStreamSynchronize(stream), "sync");
  cudaEvent_t start{}, stop{};
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  constexpr int launches = 500;
  check(cudaEventRecord(start, stream), "record");
  for (int i = 0; i < launches; ++i) check(cudaGraphLaunch(exec, stream), "launch");
  check(cudaEventRecord(stop, stream), "record");
  check(cudaEventSynchronize(stop), "sync");
  float ms{};
  check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
  std::vector<double> host;
  for (int i = 0; i < 300; ++i) {
    const auto begin = std::chrono::steady_clock::now();
    check(cudaGraphLaunch(exec, stream), "launch");
    check(cudaStreamSynchronize(stream), "sync");
    host.push_back(
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count());
  }
  std::sort(host.begin(), host.end());
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  return {1000.0 * ms / launches, host[host.size() / 2]};
}

// Rank 0's per-draw sequences as the TokenSampler captures them, with the
// NCCL all-gathers replaced by device copies of the same bytes (rank 1's
// block / slot come from an untimed two-rank run): the candidate graph
// (params upload, local stage, block exchange, merge, decision download), its
// stages alone, the owner-scan graph, and the full-exchange sampler on the
// gathered logits (params upload, draw, token download).
void bench_tp(Device& device) {
  std::mt19937_64 rng(0xbe7b);
  TpRanks ranks(v4_shape);
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  v4::SamplerParams* pinned{};
  v4::SamplerDecision* pinned_decision{};
  long long* pinned_token{};
  check(cudaMallocHost(&pinned, sizeof(v4::SamplerParams)), "pinned");
  check(cudaMallocHost(&pinned_decision, sizeof(v4::SamplerDecision)), "pinned");
  check(cudaMallocHost(&pinned_token, sizeof(long long)), "pinned");
  struct Setting {
    const char* name;
    int shape;  // 0 peaked (10 dominant tokens), 1 llm-like (sigma 2.5, 20 spikes), 2 flat
    float temperature, top_p;
    std::uint32_t top_k;
  };
  const char* path_names[]{"resolved", "owner_scan", "full"};
  for (const Setting setting :
       {Setting{"peaked T1.0 top_p0.95", 0, 1.0F, 0.95F, 0},
        Setting{"peaked T1.0 top_p1.0", 0, 1.0F, 1.0F, 0},
        Setting{"llm T0.7 top_k50 top_p0.95", 1, 0.7F, 0.95F, 50},
        Setting{"llm T1.0 top_p0.95", 1, 1.0F, 0.95F, 0},
        Setting{"llm T1.0 top_p1.0", 1, 1.0F, 1.0F, 0},
        Setting{"flat T1.0 top_p0.95", 2, 1.0F, 0.95F, 0}}) {
    std::vector<float> x;
    if (setting.shape == 2) {
      x.assign(full_vocab, 0.25F);
    } else {
      x = llm_logits(rng, full_vocab, setting.shape == 0 ? 2.0F : 2.5F, setting.shape == 0 ? 0 : 20);
      if (setting.shape == 0)
        for (int j = 0; j < 10; ++j) x[rng() % full_vocab] = 22.0F - static_cast<float>(j);
    }
    upload_rank_buffers(x, ranks.buffer, v4_shape);
    check(cudaMemcpy(device.logits, x.data(), full_vocab * 4, cudaMemcpyHostToDevice), "up");
    *pinned = v4::SamplerParams{1, setting.temperature, setting.top_p, setting.top_k, 7, 1000};
    const auto decision = ranks.run(*pinned)[0];
    const auto block = ranks.block;
    const auto candidates = time_graph(stream, [&] {
      check(cudaMemcpyAsync(ranks.params, pinned, sizeof(*pinned), cudaMemcpyHostToDevice, stream),
            "params");
      check(ranks.local(0, stream), "tp_local");
      check(cudaMemcpyAsync(ranks.recv[0], ranks.send[0], block, cudaMemcpyDeviceToDevice, stream),
            "exchange");
      check(cudaMemcpyAsync(ranks.recv[0] + block, ranks.send[1], block, cudaMemcpyDeviceToDevice,
                            stream),
            "exchange");
      check(ranks.merge(0, stream), "tp_merge");
      check(cudaMemcpyAsync(pinned_decision, ranks.decision[0], sizeof(v4::SamplerDecision),
                            cudaMemcpyDeviceToHost, stream),
            "decision");
    });
    const auto local = time_graph(stream, [&] { check(ranks.local(0, stream), "tp_local"); });
    const auto merge = time_graph(stream, [&] { check(ranks.merge(0, stream), "tp_merge"); });
    std::printf("bench_tp: %-28s path=%-10s listed=%u nucleus=%u | candidate graph %.2f us/launch, "
                "host launch+sync %.2f us | local %.2f merge %.2f us/launch\n",
                setting.name, path_names[std::min<std::uint32_t>(decision.path, 2)], decision.listed,
                decision.nucleus_count, candidates.gpu_us, candidates.host_us, local.gpu_us,
                merge.gpu_us);
    if (decision.path == 1) {
      // The owner's scan (the other rank only clears its slot).
      const int owner = static_cast<int>(decision.owner);
      const auto scan = time_graph(stream, [&] {
        check(ranks.scan(owner, stream), "tp_scan");
        check(cudaMemcpyAsync(ranks.slots[owner], ranks.slot[0], 8, cudaMemcpyDeviceToDevice, stream),
              "slots");
        check(cudaMemcpyAsync(ranks.slots[owner] + 1, ranks.slot[1], 8, cudaMemcpyDeviceToDevice,
                              stream),
              "slots");
        check(mirage_deepseek_v4_sample_tp_finish(ranks.slots[owner], ranks.decision[owner], stream),
              "tp_finish");
        check(cudaMemcpyAsync(pinned_decision, ranks.decision[owner], sizeof(v4::SamplerDecision),
                              cudaMemcpyDeviceToHost, stream),
              "decision");
      });
      std::printf("bench_tp: %-28s owner-scan graph %.2f us/launch, host launch+sync %.2f us\n",
                  setting.name, scan.gpu_us, scan.host_us);
    }
    if (decision.path == 2) {
      const auto full = time_graph(stream, [&] {
        check(cudaMemcpyAsync(device.params, pinned, sizeof(*pinned), cudaMemcpyHostToDevice, stream),
              "params");
        check(mirage_deepseek_v4_sample(device.logits, full_vocab, device.params, device.workspace,
                                        device.token, nullptr, stream),
              "sample");
        check(cudaMemcpyAsync(pinned_token, device.token, 8, cudaMemcpyDeviceToHost, stream), "token");
      });
      std::printf("bench_tp: %-28s full-exchange sampler graph %.2f us/launch, host launch+sync "
                  "%.2f us (plus the fp32 shard all-gather)\n",
                  setting.name, full.gpu_us, full.host_us);
    }
  }
  cudaFreeHost(pinned);
  cudaFreeHost(pinned_decision);
  cudaFreeHost(pinned_token);
  cudaStreamDestroy(stream);
}

}  // namespace

int main(int argc, char** argv) {
  bool run_bench = false;
  int random_cases = 1500, draws = 30000;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--bench") run_bench = true;
    if (arg == "--quick") {
      random_cases = 200;
      draws = 5000;
    }
  }
  Device device(full_vocab);
  int failures = 0;
  failures += test_philox();
  failures += test_exp();
  std::array<int, 6> coverage{};
  failures += test_exactness(device, random_cases, coverage);
  // Every selection path must have been exercised.
  for (int path = 0; path < 6; ++path)
    if (coverage[path] == 0) {
      std::fprintf(stderr, "coverage: selection path %d never taken\n", path);
      ++failures;
    }
  failures += test_rank_agreement(device, 40);
  std::array<int, 3> tp_paths{}, glue_paths{};
  failures += test_tp_candidates(device, v4_shape, random_cases / 3, true, tp_paths);
  failures += test_tp_candidates(device, alt_shape, random_cases / 10, true, tp_paths);
  failures += test_token_sampler(60, glue_paths);
  // Every TP path (resolved, owner scan, full fallback) must have been taken,
  // by the kernels and through the TokenSampler.
  for (int path = 0; path < 3; ++path)
    if (tp_paths[path] == 0 || glue_paths[path] == 0) {
      std::fprintf(stderr, "coverage: TP path %d never taken (kernels %d, TokenSampler %d)\n",
                   path, tp_paths[path], glue_paths[path]);
      ++failures;
    }
  failures += test_statistics(device, draws);
  failures += test_greedy(device, 60);
  if (run_bench) {
    bench(device);
    bench_tp(device);
  }
  std::printf("sampler gate: %s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
