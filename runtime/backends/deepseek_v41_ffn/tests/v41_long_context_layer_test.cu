// Layer-level gates of the DeepSeek-V4.1 long-context decode on one GPU (both
// TP2 ranks emulated) with the admitted CSA2 sparse_attn cubin:
//   order   slot-order (in)variance of the frozen cubin: which list orders give
//           the official bytes (the gate that decides that lists must follow
//           the official order: window oldest first, compressed ascending)
//   layers  kernel-level layer oracles at p in {0,1,2,3,126,127,128,1026,16392,
//           65540,131000,1048000} for layers 2, 3, 20, 21 and 24: Mirage (rank
//           partial scores -> all-reduce -> [candidates] -> top-k -> translated
//           list over the per-rank state layout -> cubin) equals the official
//           data flow (CPU top-k / candidate model from the all-reduced scores,
//           layer 24 from its dense scores masked by the CPU candidates, list =
//           window + 128 + positions over the concatenated [window; compressed]
//           KV) in top-k sets, lists and attention output bytes
//   twin    mirage_v41_sparse_attention (multi-CTA twin) == the cubin, byte for
//           byte, over a trap matrix: every list length 1..640, -1 runs, all -1,
//           out-of-range and negative indices (seed 0, zero row), duplicates,
//           +-0 / NaN / +-inf in q, kv and sink, huge score jumps, many queries;
//           and the two-base entry (mirage_v41_sparse_attention_split) on the
//           same cases with the rows split over two separate buffers
//   split   the S5 prefill query split (owner(p) = (p / 2048) % 2, fused scorer,
//           rank-local candidates, gathered lists) == the unsplit partial +
//           all-reduce path at spans up to p = 1,048,095, incl. CED suffixes
//           starting mid-block and a rank without rows
//   decode  mirage_v41_decode_layer_{scores,attend} on Plan-style separate
//           buffers, both ranks emulated, every layer kind (0, 2, 3, 20, 21, 24,
//           25) at p in {0,1,2,126,127,128,511,512,513,1023,1024,1025,1026,16392,
//           65540,131000,1048000,1048575}: scores == the raw entries, top-k /
//           candidate states == the CPU model, attention bytes == the cubin over
//           the official concatenation with the official list
//   bench   decode cost per token at 16K / 64K / 128K / 1M (L2-cold medians)
//   rows    sparse attention with 512 / 4096 queries x 640 (prefill spans): cubin,
//           twin and two-base twin (warm medians)
// The index path itself is gated against official torch by
// runtime/experiments/deepseek_v41/long_context/check_official.py.
// Usage: v41_long_context_layer_test [--cubin=csa2.cubin]
//        [--only=order|twin|layers|split|decode|decode4|bench|prefill|rows]
//        [--positions=a,b,..]
#include "mirage/backends/deepseek_v41_ffn/candidates_v41.h"
#include "mirage/backends/deepseek_v41_ffn/decode_layer_v41.h"
#include "mirage/backends/deepseek_v41_ffn/indexer_score_v41.h"
#include "mirage/backends/deepseek_v41_ffn/long_context_v41.h"
#include "mirage/backends/deepseek_v41_ffn/sparse_attention_v41.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <string>
#include <vector>

#ifdef MIRAGE_V41_LC_TEST_EMBEDDED
#include "deepseek_v41_ffn_csa2.hpp"
#endif

namespace {

int failures = 0;
long long checks = 0;

#define CUDA_OK(expr)                                                                   \
  do {                                                                                  \
    const cudaError_t status_ = (expr);                                                 \
    if (status_ != cudaSuccess) {                                                       \
      std::fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #expr,               \
                   cudaGetErrorString(status_));                                        \
      std::exit(2);                                                                     \
    }                                                                                   \
  } while (0)
#define CU_OK(expr)                                                                     \
  do {                                                                                  \
    const CUresult status_ = (expr);                                                    \
    if (status_ != CUDA_SUCCESS) {                                                      \
      std::fprintf(stderr, "%s:%d %s -> CUresult %d\n", __FILE__, __LINE__, #expr,      \
                   static_cast<int>(status_));                                          \
      std::exit(2);                                                                     \
    }                                                                                   \
  } while (0)

void expect(bool ok, const char* what, long long detail = 0) {
  ++checks;
  if (!ok) {
    if (failures < 40) std::printf("FAIL %s (%lld)\n", what, detail);
    ++failures;
  }
}

template <typename T>
struct Buffer {
  T* ptr = nullptr;
  std::size_t count = 0;
  explicit Buffer(std::size_t n = 0) {
    count = n;
    if (n) CUDA_OK(cudaMalloc(&ptr, n * sizeof(T)));
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() {
    if (ptr) cudaFree(ptr);
  }
  std::vector<T> download(std::size_t n, std::size_t offset = 0) const {
    std::vector<T> v(n);
    CUDA_OK(cudaMemcpy(v.data(), ptr + offset, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
};

// ----------------------------------------------------------------- data
__device__ __forceinline__ std::uint64_t mix(std::uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
// mode 0: attention-like bf16 (sum of uniforms, scale 2^scale_exp);
// mode 1: FP4 grid rows of 128 (E2M1 x 2^e per 32, e in [-3, -1]).
__global__ void fill_kernel(std::uint16_t* out, long long n, std::uint64_t seed, int mode,
                            int scale_exp) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<long long>(gridDim.x) * blockDim.x) {
    float v;
    if (mode == 0) {
      const std::uint64_t h = mix(seed * 0x9E3779B97F4A7C15ULL + static_cast<std::uint64_t>(i));
      const float u = static_cast<float>(h & 0xffff) + static_cast<float>((h >> 16) & 0xffff) +
                      static_cast<float>((h >> 32) & 0xffff) - 3.0F * 32767.5F;
      v = ldexpf(u / 32768.0F, scale_exp);
    } else {
      const long long row = i / 128, dim = i % 128;
      const std::uint64_t h = mix(seed * 0x9E3779B97F4A7C15ULL + static_cast<std::uint64_t>(i));
      const std::uint64_t hs =
          mix(seed * 0xD1B54A32D192ED03ULL + static_cast<std::uint64_t>(row * 4 + dim / 32));
      const float kE2m1[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
      v = kE2m1[h & 7] * ((h >> 3) & 1 ? -1.0F : 1.0F);
      v = ldexpf(v, -3 + static_cast<int>(hs % 3));
    }
    const unsigned u = __float_as_uint(v);
    out[i] = static_cast<std::uint16_t>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
  }
}
void fill(std::uint16_t* out, long long n, std::uint64_t seed, int mode, int scale_exp = 0) {
  fill_kernel<<<1024, 256>>>(out, n, seed, mode, scale_exp);
  CUDA_OK(cudaGetLastError());
}

// ----------------------------------------------------------------- CPU model
std::uint32_t topk_key(std::uint16_t b) {
  if ((b & 0x7f80) == 0x7f80 && (b & 0x7f) != 0) return 0xffff;
  const std::uint32_t mask = (b & 0x8000) ? 0xffffU : 0x8000U;
  return (b ^ mask) & 0xffffU;
}
std::vector<int> cpu_topk(const std::vector<std::uint32_t>& keys, int k) {
  std::vector<int> order(keys.size());
  std::iota(order.begin(), order.end(), 0);
  if (k < static_cast<int>(keys.size()))
    std::nth_element(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
      return keys[a] != keys[b] ? keys[a] > keys[b] : a < b;
    });
  order.resize(k);
  std::sort(order.begin(), order.end());
  return order;
}
std::vector<int> cpu_blocks(const std::vector<std::uint16_t>& s, int c) {
  const int nb = (c + 7) / 8;
  std::vector<std::uint32_t> keys(nb);
  for (int b = 0; b < nb; ++b) {
    std::uint32_t best = 0x007f;
    bool nan = false;
    for (int r = 0; r < 8 && 8 * b + r < c; ++r) {
      const std::uint32_t k = topk_key(s[8 * b + r]);
      nan = nan || k == 0xffff;
      best = std::max(best, k);
    }
    keys[b] = nan ? 0xffffU : best;
  }
  if (nb) keys[(c - 1) / 8] = 0xff80;
  std::vector<int> kept;
  for (int b : cpu_topk(keys, std::min(2048, nb)))
    if (keys[b] > 0x007f && keys[b] != 0xffff) kept.push_back(b);
  return kept;
}
std::vector<int> official_window(long long p) {
  std::vector<int> w;
  if (p == 0) return {0};
  const long long oldest = p % 128 + 1;
  for (long long i = oldest; i < 128; ++i) w.push_back(i > p ? -1 : static_cast<int>(i));
  for (long long i = 0; i < oldest; ++i) w.push_back(i > p ? -1 : static_cast<int>(i));
  return w;
}

// ----------------------------------------------------------------- CSA2
struct Csa2 {
  CUmodule module{};
  CUfunction fn{};
  void load(const std::string& path) {
    std::vector<unsigned char> bytes;
    if (!path.empty()) {
      std::ifstream in(path, std::ios::binary);
      bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
      if (bytes.empty()) {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        std::exit(2);
      }
    } else {
#ifdef MIRAGE_V41_LC_TEST_EMBEDDED
      namespace e = mirage::backends::deepseek_v41_ffn::embedded;
      bytes.assign(e::csa2_cubin, e::csa2_cubin + sizeof(e::csa2_cubin));
#else
      std::fprintf(stderr, "--cubin=PATH (the admitted csa2.cubin) is required\n");
      std::exit(2);
#endif
    }
    CUDA_OK(cudaFree(nullptr));
    CU_OK(cuModuleLoadData(&module, bytes.data()));
    CU_OK(cuModuleGetFunction(&fn, module, "sparse_attn_kernel__kernel"));
    CU_OK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 86016));
  }
  // One rank: 32 heads as two 16-head launches (the admitted TP2 contract), or
  // `chunks` launches (TP4: 16 heads, one launch).
  void rank(const float* sink, const std::uint16_t* kv, std::uint16_t* out, const std::uint16_t* q,
            const int* list, int n, int topk, cudaStream_t stream = nullptr, int chunks = 2) const {
    for (int chunk = 0; chunk < chunks; ++chunk) {
      CUdeviceptr s = reinterpret_cast<CUdeviceptr>(sink + 16 * chunk);
      CUdeviceptr k = reinterpret_cast<CUdeviceptr>(kv);
      CUdeviceptr o = reinterpret_cast<CUdeviceptr>(out + 16 * 512 * chunk);
      CUdeviceptr qq = reinterpret_cast<CUdeviceptr>(q + 16 * 512 * chunk);
      CUdeviceptr idx = reinterpret_cast<CUdeviceptr>(list);
      int b = 1, m = 1;
      void* args[] = {&s, &k, &o, &qq, &idx, &b, &m, &n, &topk};
      CU_OK(cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 86016, reinterpret_cast<CUstream>(stream), args,
                           nullptr));
    }
  }
};

// ----------------------------------------------------------------- order gate
void test_order(const Csa2& csa2) {
  const int rows = 4096;
  Buffer<std::uint16_t> kv(static_cast<std::size_t>(rows) * 512), q(32 * 512), out(32 * 512);
  Buffer<float> sink(32);
  Buffer<int> list(1024);
  fill(kv.ptr, kv.count, 11, 0, 0);
  fill(q.ptr, q.count, 12, 0, 2);
  std::vector<float> sinks(32);
  for (int h = 0; h < 32; ++h) sinks[h] = 0.25F * static_cast<float>(h % 7) - 0.5F;
  CUDA_OK(cudaMemcpy(sink.ptr, sinks.data(), 128, cudaMemcpyHostToDevice));
  const auto run = [&](const std::vector<int>& l, int topk) {
    CUDA_OK(cudaMemcpy(list.ptr, l.data(), l.size() * 4, cudaMemcpyHostToDevice));
    csa2.rank(sink.ptr, kv.ptr, out.ptr, q.ptr, list.ptr, rows, topk);
    CUDA_OK(cudaDeviceSynchronize());
    return out.download(out.count);
  };
  std::uint64_t seed = 99;
  const auto shuffled = [&](std::vector<int> v, int begin, int end) {
    for (int i = end - 1; i > begin; --i) {
      seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
      std::swap(v[i], v[begin + static_cast<int>((seed >> 33) % static_cast<std::uint64_t>(i - begin + 1))]);
    }
    return v;
  };
  struct Case {
    const char* name;
    int same = 0, total = 0;
  };
  Case cases[] = {{"compressed part reversed"},       {"shuffle inside 64-blocks"},
                  {"shuffle across all entries"},     {"window [0..127] (V4-0731 legacy order)"},
                  {"window -1 entries last (p<127)"}, {"-1 padding to 640 (exact length -> 640)"},
                  {"swap two equal-block entries"}};
  for (int trial = 0; trial < 12; ++trial) {
    const long long p = trial < 6 ? 128 + 97 * trial : 5 + 20 * (trial - 6);
    // official list: window (oldest first) + 512 ascending compressed rows (rows 128 + x)
    std::vector<int> base = official_window(p);
    std::vector<int> compressed;
    for (int i = 0; i < 512; ++i) compressed.push_back(128 + i * 7 + trial);
    std::vector<int> official = base;
    official.insert(official.end(), compressed.begin(), compressed.end());
    const auto ref = run(official, static_cast<int>(official.size()));
    const auto same = [&](const std::vector<int>& l, int topk) { return run(l, topk) == ref; };
    auto v = official;
    std::reverse(v.begin() + 128, v.end());
    cases[0].same += same(v, 640);
    ++cases[0].total;
    v = official;
    for (int b = 0; b < 640; b += 64) v = shuffled(v, b, b + 64);
    cases[1].same += same(v, 640);
    ++cases[1].total;
    cases[2].same += same(shuffled(official, 0, 640), 640);
    ++cases[2].total;
    if (p >= 127) {
      v = official;
      for (int i = 0; i < 128; ++i) v[i] = i;
      cases[3].same += same(v, 640);
      ++cases[3].total;
    } else {
      v = official;
      std::vector<int> w;
      for (int i = 0; i <= p; ++i) w.push_back(static_cast<int>(i));
      while (w.size() < 128) w.push_back(-1);
      std::copy(w.begin(), w.end(), v.begin());
      cases[4].same += same(v, 640);
      ++cases[4].total;
    }
    // shorter list (ratio 2 early: 128 + 300) padded with -1 to 640
    std::vector<int> short_list(official.begin(), official.begin() + 428);
    const auto ref_short = run(short_list, 428);
    std::vector<int> padded = short_list;
    padded.resize(640, -1);
    cases[5].same += run(padded, 640) == ref_short;
    ++cases[5].total;
    v = official;
    std::swap(v[200], v[201]);
    cases[6].same += same(v, 640);
    ++cases[6].total;
  }
  std::printf("CSA2 cubin slot-order gate (32 heads = 2 launches, 640 entries):\n");
  for (const auto& c : cases)
    if (c.total) std::printf("  %-42s identical in %d of %d\n", c.name, c.same, c.total);
  // The official order must be used: at least the shuffles must be visible.
  expect(cases[2].same < cases[2].total, "cubin is order-sensitive (shuffle detected)");
  expect(cases[5].same == cases[5].total, "-1 padding after the list is exact");
}

// ----------------------------------------------------------------- layers
struct Rank {
  Buffer<std::uint16_t> index_q{16 * 128}, weights{16};
};

void test_layers(const Csa2& csa2, const std::vector<long long>& positions) {
  const std::uint64_t n_max = 1048576;
  MirageV41StateLayout layout{};
  mirage_v41_state_layout(n_max, &layout);
  Buffer<unsigned char> state(layout.total_bytes);
  std::printf("state layout N=%llu: %.3f GB (checkpoint %llu B)\n",
              static_cast<unsigned long long>(n_max), layout.total_bytes / 1e9,
              static_cast<unsigned long long>(layout.checkpoint_bytes));
  CUDA_OK(mirage_v41_state_reset(state.ptr, &layout, nullptr));
  auto* base = state.ptr;
  const auto ring = [&](int layer) { return reinterpret_cast<std::uint16_t*>(base + layout.ring[layer]); };
  const auto kv_src = [&](int s) { return reinterpret_cast<std::uint16_t*>(base + layout.kv[s]); };
  const auto ik_src = [&](int s) { return reinterpret_cast<std::uint16_t*>(base + layout.index_k[s]); };
  Rank ranks[2][3];  // [rank][layer 2 / 20 / 24] (index q + weights) and attention inputs
  for (int r = 0; r < 2; ++r)
    for (int l = 0; l < 3; ++l) {
      fill(ranks[r][l].index_q.ptr, 16 * 128, 1000 + r * 10 + l, 1);
      fill(ranks[r][l].weights.ptr, 16, 2000 + r * 10 + l, 0, 3);
    }
  const int attn_layers[5] = {2, 3, 20, 21, 24};
  Buffer<std::uint16_t> q_attn(2 * 5 * 32 * 512);
  Buffer<float> sinks(2 * 5 * 32);
  fill(q_attn.ptr, q_attn.count, 3000, 0, 2);
  {
    std::vector<float> s(2 * 5 * 32);
    for (std::size_t i = 0; i < s.size(); ++i) s[i] = 0.125F * static_cast<float>(i % 11) - 0.6F;
    CUDA_OK(cudaMemcpy(sinks.ptr, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
  }
  for (int i = 0; i < 5; ++i) fill(ring(attn_layers[i]), 128 * 512, 4000 + i, 0, 0);
  const unsigned long long topk_scratch_bytes = mirage_v41_index_topk_scratch_bytes(1, n_max);
  const unsigned long long cand_scratch_bytes = mirage_v41_candidate_scratch_bytes(1, n_max);
  Buffer<unsigned char> topk_scratch(topk_scratch_bytes), cand_scratch(cand_scratch_bytes);
  Buffer<std::uint16_t> part0(n_max), part1(n_max), scores(n_max), scores24(n_max);
  Buffer<std::uint16_t> cpart0(2048 * 8), cpart1(2048 * 8), cscores(2048 * 8);
  Buffer<int> blocks(2048), block_count(1), topk(3 * 512), topk_count(3), list(640), length(1);
  Buffer<int> official_list(640);
  Buffer<std::uint16_t> out_m(2 * 32 * 512), out_o(2 * 32 * 512);
  Buffer<std::uint16_t> concat((n_max + 128) * 512);
  Buffer<unsigned char> twin_scratch(mirage_v41_sparse_attention_scratch_bytes(1, 640));

  const auto dense = [&](int which, int src, long long p, int ratio, int c, std::uint16_t* out) {
    for (int r = 0; r < 2; ++r)
      CUDA_OK(mirage_v41_indexer_partial_scores(ranks[r][which].index_q.ptr,
                                                ranks[r][which].weights.ptr, 1, ik_src(src), c,
                                                ratio, nullptr, p, 0, c, r ? part1.ptr : part0.ptr,
                                                0, nullptr));
    CUDA_OK(mirage_v41_indexer_add_partials(part0.ptr, part1.ptr, out, c, nullptr));
  };
  for (long long p : positions) {
    const int c2 = static_cast<int>((p + 1) / 2), c20 = static_cast<int>(p + 1);
    // Append-only arrays for this position (rows written by earlier steps).
    fill(kv_src(0), static_cast<long long>(c2) * 512, 5000 + p, 0, 0);
    fill(ik_src(0), static_cast<long long>(c2) * 128, 6000 + p, 1);
    fill(kv_src(3), static_cast<long long>(c20) * 512, 7000 + p, 0, 0);
    fill(ik_src(3), static_cast<long long>(c20) * 128, 8000 + p, 1);
    // ---- Mirage index path
    std::vector<int> pos2, pos20, pos24, blocks_m;
    if (c2 > 0) {
      dense(0, 0, p, 2, c2, scores.ptr);
      CUDA_OK(mirage_v41_index_topk(scores.ptr, 0, nullptr, 0, nullptr, 1, c2, 2, nullptr, p,
                                    topk_scratch.ptr, topk_scratch_bytes, topk.ptr, 512,
                                    topk_count.ptr, nullptr));
      const auto s2 = scores.download(c2);
      std::vector<std::uint32_t> keys(c2);
      for (int i = 0; i < c2; ++i) keys[i] = topk_key(s2[i]);
      const auto ref = cpu_topk(keys, std::min(512, c2));
      const int n = topk_count.download(1)[0];
      pos2 = topk.download(n);
      expect(pos2 == ref, "layer 2 top-k == CPU", p);
    }
    dense(1, 3, p, 1, c20, scores.ptr);
    CUDA_OK(mirage_v41_candidate_blocks(scores.ptr, 0, 1, c20, 1, nullptr, p, cand_scratch.ptr,
                                        cand_scratch_bytes, blocks.ptr, 2048, block_count.ptr,
                                        nullptr));
    CUDA_OK(mirage_v41_index_topk(scores.ptr, 0, nullptr, 0, nullptr, 1, c20, 1, nullptr, p,
                                  topk_scratch.ptr, topk_scratch_bytes, topk.ptr + 512, 512,
                                  topk_count.ptr + 1, nullptr));
    const auto s20 = scores.download(c20);
    const int nb = block_count.download(1)[0];
    blocks_m = blocks.download(nb);
    const auto ref_blocks = cpu_blocks(s20, c20);
    expect(blocks_m == ref_blocks, "layer 20 candidates == CPU", p);
    {
      std::vector<std::uint32_t> keys(c20);
      for (int i = 0; i < c20; ++i) keys[i] = topk_key(s20[i]);
      const auto ref = cpu_topk(keys, std::min(512, c20));
      const int n = topk_count.download(1, 1)[0];
      pos20 = topk.download(n, 512);
      expect(pos20 == ref, "layer 20 top-k == CPU", p);
    }
    // Layer 24: compact candidate scores; reference = dense scores masked by the CPU blocks.
    for (int r = 0; r < 2; ++r)
      CUDA_OK(mirage_v41_indexer_partial_scores_candidates(
          ranks[r][2].index_q.ptr, ranks[r][2].weights.ptr, 1, ik_src(3), c20, 1, nullptr, p,
          blocks.ptr, 2048, block_count.ptr, std::max(nb, 1), r ? cpart1.ptr : cpart0.ptr, 2048 * 8,
          nullptr));
    CUDA_OK(mirage_v41_indexer_add_partials(cpart0.ptr, cpart1.ptr, cscores.ptr, 2048 * 8, nullptr));
    CUDA_OK(mirage_v41_index_topk(cscores.ptr, 2048 * 8, blocks.ptr, 2048, block_count.ptr, 1,
                                  c20, 1, nullptr, p, topk_scratch.ptr, topk_scratch_bytes,
                                  topk.ptr + 1024, 512, topk_count.ptr + 2, nullptr));
    dense(2, 3, p, 1, c20, scores24.ptr);
    {
      const auto s24 = scores24.download(c20);
      std::vector<std::uint32_t> masked(c20, 0x007f);
      for (int b : ref_blocks)
        for (int r = 0; r < 8 && 8LL * b + r < c20; ++r) masked[8 * b + r] = topk_key(s24[8 * b + r]);
      const auto ref = cpu_topk(masked, std::min(512, c20));
      const int n = topk_count.download(1, 2)[0];
      pos24 = topk.download(n, 1024);
      expect(pos24 == ref, "layer 24 top-k == dense masked CPU", p);
      // compact scores equal the dense ones at the candidate positions
      const auto cs = cscores.download(static_cast<std::size_t>(nb) * 8);
      long long bad = 0;
      for (int j = 0; j < nb; ++j)
        for (int r = 0; r < 8; ++r) {
          const long long position = 8LL * blocks_m[j] + r;
          bad += position < c20 ? cs[j * 8 + r] != s24[position] : cs[j * 8 + r] != 0xff80;
        }
      expect(bad == 0, "layer 24 compact scores == dense", p);
    }
    // ---- attention: Mirage translated state vs the official concatenation
    for (int i = 0; i < 5; ++i) {
      const int layer = attn_layers[i];
      const bool ratio2 = layer < 20;
      const int c = ratio2 ? c2 : c20;
      const std::vector<int>& positions_used = layer == 24 ? pos24 : (ratio2 ? pos2 : pos20);
      const int* topk_dev = topk.ptr + (layer == 24 ? 1024 : (ratio2 ? 0 : 512));
      const int* count_dev = topk_count.ptr + (layer == 24 ? 2 : (ratio2 ? 0 : 1));
      const long long offset = mirage_v41_state_row_offset(&layout, layer);
      const bool has_compressed = c > 0;
      CUDA_OK(mirage_v41_attention_list(has_compressed ? topk_dev : nullptr, 512, count_dev, 1,
                                        nullptr, p, 0, offset, list.ptr, 640, length.ptr, 0,
                                        nullptr));
      const int len = length.download(1)[0];
      const int span_rows = static_cast<int>(offset + c + 1);
      // official: kv = [window rows (1 at p == 0, else the ring); compressed rows]
      const int window_rows = p == 0 ? 1 : 128;
      CUDA_OK(cudaMemcpy(concat.ptr, ring(layer), static_cast<std::size_t>(window_rows) * 1024,
                         cudaMemcpyDeviceToDevice));
      if (c > 0)
        CUDA_OK(cudaMemcpy(concat.ptr + static_cast<std::size_t>(window_rows) * 512,
                           kv_src(ratio2 ? 0 : 3), static_cast<std::size_t>(c) * 1024,
                           cudaMemcpyDeviceToDevice));
      std::vector<int> official = official_window(p);
      for (int x : positions_used) official.push_back(window_rows + x);
      expect(static_cast<int>(official.size()) == len, "list length", p * 100 + layer);
      CUDA_OK(cudaMemcpy(official_list.ptr, official.data(), official.size() * 4,
                         cudaMemcpyHostToDevice));
      // the Mirage list is the official one translated by the state offsets
      const auto mlist = list.download(len);
      bool translated = true;
      for (int e = 0; e < len; ++e) {
        const int o = official[e];
        const int expect_m = o < 0 ? -1 : (o < window_rows ? o : static_cast<int>(offset + o - window_rows));
        translated = translated && mlist[e] == expect_m;
      }
      expect(translated, "Mirage list == official list translated", p * 100 + layer);
      for (int r = 0; r < 2; ++r) {
        const std::uint16_t* q = q_attn.ptr + (static_cast<std::size_t>(r) * 5 + i) * 32 * 512;
        const float* sink = sinks.ptr + (r * 5 + i) * 32;
        csa2.rank(sink, ring(layer), out_m.ptr + r * 32 * 512, q, list.ptr, span_rows, len);
        csa2.rank(sink, concat.ptr, out_o.ptr + r * 32 * 512, q, official_list.ptr,
                  window_rows + c, len);
      }
      CUDA_OK(cudaDeviceSynchronize());
      const auto a = out_m.download(out_m.count), b = out_o.download(out_o.count);
      long long bad = 0;
      for (std::size_t e = 0; e < a.size(); ++e) bad += a[e] != b[e];
      expect(bad == 0, "attention output bytes == official concatenation", p * 100 + layer);
      // the multi-CTA twin on the Mirage list gives the cubin's bytes
      for (int r = 0; r < 2; ++r) {
        const std::uint16_t* q = q_attn.ptr + (static_cast<std::size_t>(r) * 5 + i) * 32 * 512;
        const float* sink = sinks.ptr + (r * 5 + i) * 32;
        CUDA_OK(mirage_v41_sparse_attention(sink, ring(layer), out_o.ptr + r * 32 * 512, q,
                                            list.ptr, span_rows, len, 1, twin_scratch.ptr,
                                            twin_scratch.count, nullptr));
      }
      CUDA_OK(cudaDeviceSynchronize());
      const auto t = out_o.download(out_o.count);
      bad = 0;
      for (std::size_t e = 0; e < a.size(); ++e) bad += a[e] != t[e];
      expect(bad == 0, "twin attention bytes == cubin", p * 100 + layer);
    }
    std::printf("p=%lld: c2=%d c20=%d blocks=%d lists 2/3/20/21/24 ok=%s\n", p, c2, c20, nb,
                failures ? "NO" : "yes");
  }
}

// ----------------------------------------------------------------- decode helper
// mirage_v41_decode_layer_{scores,attend} over Plan-style state: every array in
// its own buffer (the compressed KV allocated before the rings), both ranks
// emulated with separate top-k / candidate states and workspaces, in layer
// order 0, 2, 3, 20, 21, 24, 25 (window-only, ratio-2 source + reuse, candidate
// source + reuse, candidate user + reuse). References: the raw entry points for
// the scores, the CPU model for top-k and candidates, and the cubin over the
// official concatenation [window; compressed] with the official list. World 2:
// two ranks of 16 index heads / 32 attention heads, the two-rank BF16 sum;
// world 4 (--only=decode4): four ranks of 8 / 16, the R4 fold of the partials
// (mirage_v41_indexer_fold_partials) and one cubin launch per rank.
void test_decode(const Csa2& csa2, const std::vector<long long>& positions, int world = 2) {
  const int index_heads = 32 / world, attention_heads = 64 / world, chunks = attention_heads / 16;
  const long long n_max = 1048576;
  const int rows2 = static_cast<int>(n_max / 2), rows20 = static_cast<int>(n_max);
  Buffer<std::uint16_t> kv20(static_cast<std::size_t>(rows20) * 512);
  Buffer<std::uint16_t> kv2(static_cast<std::size_t>(rows2) * 512);
  Buffer<std::uint16_t> ik20(static_cast<std::size_t>(rows20) * 128);
  Buffer<std::uint16_t> ik2(static_cast<std::size_t>(rows2) * 128);
  constexpr int kLayers = 7;
  const int layers[kLayers] = {0, 2, 3, 20, 21, 24, 25};
  Buffer<std::uint16_t> ring0(128 * 512), ring2(128 * 512), ring3(128 * 512), ring20(128 * 512),
      ring21(128 * 512), ring24(128 * 512), ring25(128 * 512);
  std::uint16_t* ring[kLayers] = {ring0.ptr, ring2.ptr, ring3.ptr, ring20.ptr,
                                  ring21.ptr, ring24.ptr, ring25.ptr};
  // per rank: index q / weights of the index sources 2, 20, 24; attention q and
  // sinks of every layer; top-k states of 2, 20, 24; layer 20's candidates
  Rank index_in[4][3];
  Buffer<std::uint16_t> q_attn(4 * kLayers * 32 * 512);
  Buffer<float> sinks(4 * kLayers * 32);
  Buffer<int> topk_state(4 * 3 * 512);
  Buffer<unsigned char> candidates_a(65536), candidates_b(65536), candidates_c(65536),
      candidates_d(65536);
  unsigned char* candidates[4] = {candidates_a.ptr, candidates_b.ptr, candidates_c.ptr,
                                  candidates_d.ptr};
  const unsigned long long ws_bytes = mirage_v41_decode_layer_workspace_bytes(n_max);
  Buffer<unsigned char> ws_a(ws_bytes), ws_b(ws_bytes), ws_c(ws_bytes), ws_d(ws_bytes);
  unsigned char* ws[4] = {ws_a.ptr, ws_b.ptr, ws_c.ptr, ws_d.ptr};
  Buffer<std::uint16_t> out(4 * 32 * 512), out_ref(4 * 32 * 512);
  Buffer<std::uint16_t> part0(n_max), part1(n_max), part2(n_max), part3(n_max), dense(n_max);
  std::uint16_t* parts[4] = {part0.ptr, part1.ptr, part2.ptr, part3.ptr};
  Buffer<std::uint16_t> concat(static_cast<std::size_t>(n_max + 128) * 512);
  Buffer<int> official_list(640);
  for (int r = 0; r < world; ++r)
    for (int l = 0; l < 3; ++l) {
      fill(index_in[r][l].index_q.ptr, static_cast<long long>(index_heads) * 128,
           9100 + r * 10 + l + (world == 4 ? 1000 : 0), 1);
      fill(index_in[r][l].weights.ptr, index_heads, 9200 + r * 10 + l + (world == 4 ? 1000 : 0), 0,
           3);
    }
  fill(q_attn.ptr, q_attn.count, 9300, 0, 2);
  {
    std::vector<float> v(4 * kLayers * 32);
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = 0.0625F * static_cast<float>(i % 13) - 0.4F;
    CUDA_OK(cudaMemcpy(sinks.ptr, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
  }
  std::printf("decode helper (world %d): workspace %llu B per call (N = %lld)\n", world, ws_bytes,
              n_max);
  {  // argument checks
    MirageV41DecodeLayer bad{};
    bad.world = 3;
    bad.layer = 2;
    bad.position = 5;
    bad.max_positions = n_max;
    bad.window_kv = ring[1];
    bad.compressed_kv = kv2.ptr;
    bad.topk = topk_state.ptr;
    bad.q = q_attn.ptr;
    bad.sink = sinks.ptr;
    bad.out = out.ptr;
    bad.workspace = ws[0];
    bad.workspace_bytes = ws_bytes;
    expect(mirage_v41_decode_layer_attend(&bad, nullptr) == cudaErrorInvalidValue,
           "decode helper rejects world 3");
    bad.world = world;
    bad.layer = 2;
    bad.position = 5;
    bad.max_positions = n_max;
    bad.window_kv = ring[1];
    bad.compressed_kv = kv2.ptr;
    bad.topk = topk_state.ptr;
    bad.q = q_attn.ptr;
    bad.sink = sinks.ptr;
    bad.out = out.ptr;
    bad.workspace = ws[0];
    bad.workspace_bytes = ws_bytes - 256;
    void* buffer = nullptr;
    long long count = -1;
    expect(mirage_v41_decode_layer_scores(&bad, &buffer, &count, nullptr) == cudaErrorInvalidValue,
           "decode helper rejects a short workspace");
    bad.workspace_bytes = ws_bytes;
    bad.position = n_max;
    expect(mirage_v41_decode_layer_attend(&bad, nullptr) == cudaErrorInvalidValue,
           "decode helper rejects p >= N");
  }
  for (long long p : positions) {
    const int c2 = static_cast<int>((p + 1) / 2), c20 = static_cast<int>(p + 1);
    for (int i = 0; i < kLayers; ++i) fill(ring[i], 128 * 512, 9400 + 7 * p + i, 0, 0);
    fill(kv2.ptr, static_cast<long long>(c2) * 512, 9500 + p, 0, 0);
    fill(ik2.ptr, static_cast<long long>(c2) * 128, 9600 + p, 1);
    fill(kv20.ptr, static_cast<long long>(c20) * 512, 9700 + p, 0, 0);
    fill(ik20.ptr, static_cast<long long>(c20) * 128, 9800 + p, 1);
    CUDA_OK(cudaMemset(topk_state.ptr, 0xff, topk_state.count * 4));
    std::vector<int> selected[3];     // positions of the index sources 2, 20, 24
    std::vector<int> blocks20;        // CPU candidate blocks of this step
    for (int i = 0; i < kLayers; ++i) {
      const int layer = layers[i];
      MirageV41LayerKind kind{};
      mirage_v41_layer_kind(layer, &kind);
      const bool ratio2 = kind.ratio == 2;
      const int c = kind.ratio == 0 ? 0 : (ratio2 ? c2 : c20);
      const int source = kind.index_source == 2 ? 0 : kind.index_source == 20 ? 1 : 2;
      const bool index = kind.ratio != 0 && kind.index_source == layer;
      MirageV41DecodeLayer args[4]{};
      void* buffer[4] = {nullptr, nullptr, nullptr, nullptr};
      long long count[4] = {-1, -1, -1, -1};
      for (int r = 0; r < world; ++r) {
        MirageV41DecodeLayer& a = args[r];
        a.world = world;
        a.layer = layer;
        a.position = p;
        a.max_positions = n_max;
        a.window_kv = ring[i];
        a.compressed_kv = kind.ratio == 0 ? nullptr : (ratio2 ? kv2.ptr : kv20.ptr);
        a.index_k = index ? (ratio2 ? ik2.ptr : ik20.ptr) : nullptr;
        a.index_q = index ? index_in[r][source].index_q.ptr : nullptr;
        a.index_weights = index ? index_in[r][source].weights.ptr : nullptr;
        a.topk = kind.ratio == 0 ? nullptr : topk_state.ptr + (r * 3 + source) * 512;
        a.candidates = layer >= 20 && index ? candidates[r] : nullptr;
        a.q = q_attn.ptr + (static_cast<std::size_t>(r) * kLayers + i) * 32 * 512;
        a.sink = sinks.ptr + (r * kLayers + i) * 32;
        a.out = out.ptr + r * attention_heads * 512;
        a.workspace = ws[r];
        a.workspace_bytes = ws_bytes;
        CUDA_OK(mirage_v41_decode_layer_scores(&a, &buffer[r], &count[r], nullptr));
      }
      const bool select = index && c > 512;
      const long long expected_count =
          !select ? 0 : (kind.uses_candidates ? 8LL * std::min(2048, (c + 7) / 8) : c);
      for (int r = 0; r < world; ++r)
        expect(count[r] == expected_count, "decode helper count", p * 100 + layer);
      if (count[0] > 0) {  // the in-place all-reduce of the ranks (two: a + b; four: R4)
        if (!kind.uses_candidates) {  // rank partials == the raw entry point
          for (int r = 0; r < world; ++r)
            CUDA_OK(mirage_v41_indexer_partial_scores_heads(
                index_heads, index_in[r][source].index_q.ptr, index_in[r][source].weights.ptr, 1,
                ratio2 ? ik2.ptr : ik20.ptr, ratio2 ? rows2 : rows20, kind.ratio, nullptr, p, 0,
                c, parts[r], 0, nullptr));
          CUDA_OK(cudaDeviceSynchronize());
          bool equal = true;
          for (int r = 0; r < world; ++r) {
            std::vector<std::uint16_t> h(c);
            CUDA_OK(cudaMemcpy(h.data(), buffer[r], static_cast<std::size_t>(c) * 2,
                               cudaMemcpyDeviceToHost));
            std::vector<std::uint16_t> want(c);
            CUDA_OK(cudaMemcpy(want.data(), parts[r], static_cast<std::size_t>(c) * 2,
                               cudaMemcpyDeviceToHost));
            equal = equal && h == want;
          }
          expect(equal, "decode helper partial scores == raw entry", p * 100 + layer);
        }
        const void* folded[4] = {buffer[0], buffer[1], buffer[2], buffer[3]};
        CUDA_OK(mirage_v41_indexer_fold_partials(folded, world, buffer[0], count[0], nullptr));
        for (int r = 1; r < world; ++r)
          CUDA_OK(cudaMemcpy(buffer[r], buffer[0], static_cast<std::size_t>(count[0]) * 2,
                             cudaMemcpyDeviceToDevice));
      }
      for (int r = 0; r < world; ++r) CUDA_OK(mirage_v41_decode_layer_attend(&args[r], nullptr));
      CUDA_OK(cudaDeviceSynchronize());
      // the index source's positions: CPU model on the all-reduced scores
      if (index) {
        std::vector<int> ref;
        if (!select) {
          ref.resize(c);
          std::iota(ref.begin(), ref.end(), 0);
        } else if (!kind.uses_candidates) {
          std::vector<std::uint16_t> sc(c);
          CUDA_OK(cudaMemcpy(sc.data(), buffer[0], static_cast<std::size_t>(c) * 2, cudaMemcpyDeviceToHost));
          std::vector<std::uint32_t> keys(c);
          for (int t = 0; t < c; ++t) keys[t] = topk_key(sc[t]);
          ref = cpu_topk(keys, 512);
          if (kind.candidate_source) {
            blocks20 = cpu_blocks(sc, c);
            for (int r = 0; r < world; ++r) {
              std::vector<int> st(2049);
              CUDA_OK(cudaMemcpy(st.data(), candidates[r], st.size() * 4, cudaMemcpyDeviceToHost));
              const int nb = st[2048];
              expect(nb == static_cast<int>(blocks20.size()) &&
                         std::equal(blocks20.begin(), blocks20.end(), st.begin()),
                     "decode helper candidate state == CPU", p * 10 + r);
            }
          }
        } else {
          // dense layer-24 scores from the raw entries, masked by the CPU blocks
          for (int r = 0; r < world; ++r)
            CUDA_OK(mirage_v41_indexer_partial_scores_heads(
                index_heads, index_in[r][source].index_q.ptr, index_in[r][source].weights.ptr, 1,
                ik20.ptr, rows20, 1, nullptr, p, 0, c, parts[r], 0, nullptr));
          const void* folded[4] = {part0.ptr, part1.ptr, part2.ptr, part3.ptr};
          CUDA_OK(mirage_v41_indexer_fold_partials(folded, world, dense.ptr, c, nullptr));
          const auto s24 = dense.download(c);
          std::vector<std::uint32_t> masked(c, 0x007f);
          for (int b : blocks20)
            for (int t = 0; t < 8 && 8LL * b + t < c; ++t) masked[8 * b + t] = topk_key(s24[8 * b + t]);
          ref = cpu_topk(masked, 512);
          // the all-reduced compact scores equal the dense ones at the candidate positions
          std::vector<std::uint16_t> cs(blocks20.size() * 8);
          CUDA_OK(cudaMemcpy(cs.data(), buffer[0], cs.size() * 2, cudaMemcpyDeviceToHost));
          long long bad = 0;
          for (std::size_t j = 0; j < blocks20.size(); ++j)
            for (int t = 0; t < 8; ++t) {
              const long long at = 8LL * blocks20[j] + t;
              bad += at < c ? cs[j * 8 + t] != s24[at] : cs[j * 8 + t] != 0xff80;
            }
          expect(bad == 0, "decode helper compact scores == dense", p);
        }
        for (int r = 0; r < world; ++r) {
          const auto st = topk_state.download(ref.size(), (r * 3 + source) * 512);
          expect(st == ref, "decode helper top-k state == CPU", p * 100 + layer * 2 + r);
        }
        selected[source] = ref;
      }
      // official list and the cubin over the official concatenation
      const int window_rows = p == 0 ? 1 : 128;
      std::vector<int> official = official_window(p);
      if (kind.ratio != 0)
        for (int x : selected[source]) official.push_back(window_rows + x);
      const int len = static_cast<int>(official.size());
      CUDA_OK(cudaMemcpy(concat.ptr, ring[i], static_cast<std::size_t>(window_rows) * 1024,
                         cudaMemcpyDeviceToDevice));
      if (c > 0)
        CUDA_OK(cudaMemcpy(concat.ptr + static_cast<std::size_t>(window_rows) * 512,
                           ratio2 ? kv2.ptr : kv20.ptr, static_cast<std::size_t>(c) * 1024,
                           cudaMemcpyDeviceToDevice));
      CUDA_OK(cudaMemcpy(official_list.ptr, official.data(), official.size() * 4,
                         cudaMemcpyHostToDevice));
      for (int r = 0; r < world; ++r)
        csa2.rank(sinks.ptr + (r * kLayers + i) * 32, concat.ptr,
                  out_ref.ptr + r * attention_heads * 512,
                  q_attn.ptr + (static_cast<std::size_t>(r) * kLayers + i) * 32 * 512,
                  official_list.ptr, window_rows + c, len, nullptr, chunks);
      CUDA_OK(cudaDeviceSynchronize());
      const std::size_t compared = static_cast<std::size_t>(world) * attention_heads * 512;
      const auto a = out.download(compared), b = out_ref.download(compared);
      long long bad = 0;
      for (std::size_t e = 0; e < a.size(); ++e) bad += a[e] != b[e];
      expect(bad == 0, "decode helper attention bytes == cubin over the official concatenation",
             p * 100 + layer);
    }
    std::printf("p=%lld: decode helper (world %d) layers 0/2/3/20/21/24/25 (c2=%d c20=%d, %zu blocks) ok=%s\n",
                p, world, c2, c20, blocks20.size(), failures ? "NO" : "yes");
  }
}

// ----------------------------------------------------------------- query split (S5)
// The prefill query split of docs/plans/deepseek-v41-long-context.md section 10 on
// one GPU. A full row at absolute position p belongs to rank owner(p) = (p / 2048) % 2
// at every layer; that rank scores it with the fused two-rank scorer (both ranks'
// 16 index heads), computes its layer-20 candidate blocks and every top-k, and layer
// 24 reads the candidates of the same rank (the other rank's copies are poisoned).
// Reference: the unsplit decode path (both rank partials + the BF16 all-reduce on
// every full row). Cases: spans crossing two block boundaries (two runs on one
// rank), CED suffixes starting mid-block (unequal per-rank counts, a rank without
// rows), positions up to 1,048,095, c <= 512 rows.
int split_owner(long long p) { return static_cast<int>((p / 2048) % 2); }

void test_split() {
  const long long n_max = 1048576;
  const int cap[3] = {static_cast<int>(n_max / 2), static_cast<int>(n_max), static_cast<int>(n_max)};
  const int ratio[3] = {2, 1, 1};  // index sources 2, 20, 24
  constexpr int kRows = 4096, kT = 64, kStride = 1048576, kCompact = 2048 * 8;
  Buffer<std::uint16_t> keys2(static_cast<std::size_t>(cap[0]) * 128), keys20(static_cast<std::size_t>(cap[1]) * 128);
  fill(keys2.ptr, keys2.count, 7101, 1);
  fill(keys20.ptr, keys20.count, 7102, 1);
  const std::uint16_t* keys[3] = {keys2.ptr, keys20.ptr, keys20.ptr};  // layer 24 reads layer 20's keys
  // q [layer][rank][row][16][128] (FP4 grid), raw weights [layer][rank][row][16]
  Buffer<std::uint16_t> q(static_cast<std::size_t>(6) * kRows * 2048), w(static_cast<std::size_t>(6) * kRows * 16);
  fill(q.ptr, q.count, 7103, 1);
  fill(w.ptr, w.count, 7104, 0, 3);
  const auto qp = [&](int l, int r, int row) {
    return q.ptr + (static_cast<std::size_t>(l * 2 + r) * kRows + row) * 2048;
  };
  const auto wp = [&](int l, int r, int row) {
    return w.ptr + (static_cast<std::size_t>(l * 2 + r) * kRows + row) * 16;
  };
  Buffer<std::uint16_t> s0(static_cast<std::size_t>(kT) * kStride), s1(static_cast<std::size_t>(kT) * kStride),
      sum(static_cast<std::size_t>(kT) * kStride);
  const unsigned long long topk_bytes = mirage_v41_index_topk_scratch_bytes(kT, static_cast<int>(n_max));
  const unsigned long long cand_bytes = mirage_v41_candidate_scratch_bytes(kT, static_cast<int>(n_max));
  Buffer<unsigned char> topk_scratch(topk_bytes), cand_scratch(cand_bytes);
  // [path 0 = reference, 1 = rank 0, 2 = rank 1]: lists [3 layers][rows][512] + counts,
  // layer-20 candidates [rows][2048] + counts (a rank's own copy)
  Buffer<int> lists(static_cast<std::size_t>(3) * 3 * kRows * 512), counts(static_cast<std::size_t>(3) * 3 * kRows);
  Buffer<int> cand(static_cast<std::size_t>(3) * kRows * 2048), cand_count(static_cast<std::size_t>(3) * kRows);
  const auto list_at = [&](int path, int l, int row) {
    return lists.ptr + ((static_cast<std::size_t>(path) * 3 + l) * kRows + row) * 512;
  };
  const auto count_at = [&](int path, int l, int row) {
    return counts.ptr + (static_cast<std::size_t>(path) * 3 + l) * kRows + row;
  };
  const auto cand_at = [&](int path, int row) { return cand.ptr + (static_cast<std::size_t>(path) * kRows + row) * 2048; };
  const auto ccount_at = [&](int path, int row) { return cand_count.ptr + static_cast<std::size_t>(path) * kRows + row; };

  // One tile of n rows starting at span row t0 (positions p0 + t0 ..) of index layer l.
  // path 0: rank partials + all-reduce; path 1 + r: rank r, fused scorer.
  const auto tile = [&](int path, int l, long long p0, int t0, int n) {
    const long long first = p0 + t0;
    const int cols = static_cast<int>(std::min<long long>((first + n) / ratio[l], cap[l]));
    const int stride = std::max(8, (cols + 7) / 8 * 8);
    const int cand_path = path;  // layer 24 reads the candidates of its own path / rank
    if (l < 2) {
      if (path == 0) {
        CUDA_OK(mirage_v41_indexer_partial_scores(qp(l, 0, t0), wp(l, 0, t0), n, keys[l], cols, ratio[l], nullptr,
                                                  first, 0, cols, s0.ptr, stride, nullptr));
        CUDA_OK(mirage_v41_indexer_partial_scores(qp(l, 1, t0), wp(l, 1, t0), n, keys[l], cols, ratio[l], nullptr,
                                                  first, 0, cols, s1.ptr, stride, nullptr));
        CUDA_OK(mirage_v41_indexer_add_partials(s0.ptr, s1.ptr, sum.ptr, static_cast<long long>(n) * stride, nullptr));
      } else {
        CUDA_OK(mirage_v41_indexer_scores(qp(l, 0, t0), wp(l, 0, t0), qp(l, 1, t0), wp(l, 1, t0), n, keys[l], cols,
                                          ratio[l], nullptr, first, 0, cols, sum.ptr, stride, nullptr));
      }
      if (l == 1)
        CUDA_OK(mirage_v41_candidate_blocks(sum.ptr, stride, n, cols, 1, nullptr, first, cand_scratch.ptr, cand_bytes,
                                            cand_at(path, t0), 2048, ccount_at(path, t0), nullptr));
      CUDA_OK(mirage_v41_index_topk(sum.ptr, stride, nullptr, 0, nullptr, n, cols, ratio[l], nullptr, first,
                                    topk_scratch.ptr, topk_bytes, list_at(path, l, t0), 512, count_at(path, l, t0),
                                    nullptr));
      return;
    }
    const int* blocks = cand_at(cand_path, t0);
    const int* block_counts = ccount_at(cand_path, t0);
    if (path == 0) {
      CUDA_OK(mirage_v41_indexer_partial_scores_candidates(qp(l, 0, t0), wp(l, 0, t0), n, keys[l], cols, 1, nullptr,
                                                           first, blocks, 2048, block_counts, 2048, s0.ptr, kCompact,
                                                           nullptr));
      CUDA_OK(mirage_v41_indexer_partial_scores_candidates(qp(l, 1, t0), wp(l, 1, t0), n, keys[l], cols, 1, nullptr,
                                                           first, blocks, 2048, block_counts, 2048, s1.ptr, kCompact,
                                                           nullptr));
      CUDA_OK(mirage_v41_indexer_add_partials(s0.ptr, s1.ptr, sum.ptr, static_cast<long long>(n) * kCompact, nullptr));
    } else {
      CUDA_OK(mirage_v41_indexer_scores_candidates(qp(l, 0, t0), wp(l, 0, t0), qp(l, 1, t0), wp(l, 1, t0), n, keys[l],
                                                   cols, 1, nullptr, first, blocks, 2048, block_counts, 2048, sum.ptr,
                                                   kCompact, nullptr));
    }
    CUDA_OK(mirage_v41_index_topk(sum.ptr, kCompact, blocks, 2048, block_counts, n, cols, 1, nullptr, first,
                                  topk_scratch.ptr, topk_bytes, list_at(path, l, t0), 512, count_at(path, l, t0),
                                  nullptr));
  };

  struct Case {
    long long p0;
    int rows;
    int first_full[3];  // full rows [first_full, rows) of layers 2, 20, 24 (CED suffixes)
  };
  const Case cases[] = {
      {1044000, 4096, {0, 1000, 3000}},  // blocks 509/510/511: rank 1 two runs; layer 24 only rank 1
      {16000, 4096, {0, 500, 3500}},     // blocks 7/8/9: rank 1 two runs; layer 24 only rank 1
      {131000, 1024, {0, 100, 700}},     // blocks 63/64 crossing; CED suffixes mid-block
      {0, 2048, {0, 0, 1024}},           // block 0 only: rank 1 has no rows; c <= 512 rows
  };
  int poisoned = 0;
  for (const Case& cs : cases) {
    // A rank's candidates exist only for its own rows: poison every copy with a valid
    // but wrong set (count 1, block 0) so reading another rank's row is detected.
    {
      std::vector<int> poison(static_cast<std::size_t>(kRows) * 2048, -1), pcount(kRows, 1);
      for (int row = 0; row < kRows; ++row) poison[static_cast<std::size_t>(row) * 2048] = 0;
      for (int path = 0; path < 3; ++path) {
        CUDA_OK(cudaMemcpy(cand_at(path, 0), poison.data(), poison.size() * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(ccount_at(path, 0), pcount.data(), pcount.size() * 4, cudaMemcpyHostToDevice));
      }
      CUDA_OK(cudaMemset(counts.ptr, 0xff, counts.count * 4));
    }
    int run_count[2] = {0, 0}, owned[3][2] = {};
    for (int l = 0; l < 3; ++l) {
      // reference: every full row; split: each rank's runs of owned rows
      for (int t0 = cs.first_full[l]; t0 < cs.rows; t0 += kT) tile(0, l, cs.p0, t0, std::min(kT, cs.rows - t0));
      for (int r = 0; r < 2; ++r)
        for (int i = cs.first_full[l]; i < cs.rows;) {
          if (split_owner(cs.p0 + i) != r) {
            ++i;
            continue;
          }
          int j = i;
          while (j < cs.rows && split_owner(cs.p0 + j) == r) ++j;
          if (l == 0) ++run_count[r];
          owned[l][r] += j - i;
          for (int t0 = i; t0 < j; t0 += kT) tile(1 + r, l, cs.p0, t0, std::min(kT, j - t0));
          i = j;
        }
      CUDA_OK(cudaDeviceSynchronize());
      // each full row's owner holds exactly the reference count and positions (the gather)
      std::vector<std::vector<int>> hl(3), hc(3), cb(3), cc(3);
      for (int path = 0; path < 3; ++path) {
        hl[path].resize(static_cast<std::size_t>(kRows) * 512);
        hc[path].resize(kRows);
        CUDA_OK(cudaMemcpy(hl[path].data(), list_at(path, l, 0), hl[path].size() * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(hc[path].data(), count_at(path, l, 0), hc[path].size() * 4, cudaMemcpyDeviceToHost));
        if (l == 1) {
          cb[path].resize(static_cast<std::size_t>(kRows) * 2048);
          cc[path].resize(kRows);
          CUDA_OK(cudaMemcpy(cb[path].data(), cand_at(path, 0), cb[path].size() * 4, cudaMemcpyDeviceToHost));
          CUDA_OK(cudaMemcpy(cc[path].data(), ccount_at(path, 0), cc[path].size() * 4, cudaMemcpyDeviceToHost));
        }
      }
      long long bad = 0;
      for (int row = cs.first_full[l]; row < cs.rows; ++row) {
        const int o = 1 + split_owner(cs.p0 + row);
        const int n = hc[0][row];
        const auto at = static_cast<std::ptrdiff_t>(row) * 512;
        if (n != hc[o][row] || n < 0 || n > 512 ||
            !std::equal(hl[0].begin() + at, hl[0].begin() + at + n, hl[o].begin() + at)) {
          ++bad;
          continue;
        }
        if (l == 1) {  // the owner's own layer-20 candidates
          const int nb = cc[0][row];
          const auto bt = static_cast<std::ptrdiff_t>(row) * 2048;
          bad += nb != cc[o][row] || nb < 0 || nb > 2048 ||
                 !std::equal(cb[0].begin() + bt, cb[0].begin() + bt + std::max(nb, 0), cb[o].begin() + bt);
        }
      }
      expect(bad == 0, "query split == unsplit (lists, candidates)", cs.p0 * 10 + l);
    }
    // the poison is still in the non-owner's copies (nobody wrote another rank's rows)
    {
      std::vector<int> cc1(kRows), cc2(kRows);
      CUDA_OK(cudaMemcpy(cc1.data(), ccount_at(1, 0), kRows * 4, cudaMemcpyDeviceToHost));
      CUDA_OK(cudaMemcpy(cc2.data(), ccount_at(2, 0), kRows * 4, cudaMemcpyDeviceToHost));
      for (int row = cs.first_full[1]; row < cs.rows; ++row)
        poisoned += (split_owner(cs.p0 + row) == 0 ? cc2[row] : cc1[row]) == 1;
    }
    std::printf("split p0=%lld rows=%d: runs rank0=%d rank1=%d; owned rows L2 %d/%d, L20 %d/%d, L24 %d/%d; ok=%s\n",
                cs.p0, cs.rows, run_count[0], run_count[1], owned[0][0], owned[0][1], owned[1][0], owned[1][1],
                owned[2][0], owned[2][1], failures ? "NO" : "yes");
  }
  long long expected_poison = 0;
  for (const Case& cs : cases) expected_poison += cs.rows - cs.first_full[1];
  expect(poisoned == expected_poison, "non-owner candidate copies untouched", poisoned);
}

// ----------------------------------------------------------------- twin
std::uint16_t host_bf16(float x) {
  std::uint32_t u;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
  return static_cast<std::uint16_t>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}

void test_twin(const Csa2& csa2) {
  const int rows = 4096, max_queries = 5;
  std::uint64_t seed = 12345;
  const auto next = [&]() {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return seed >> 33;
  };
  const auto uniform = [&]() { return static_cast<float>(next() % 1000000) / 1000000.0F; };
  Buffer<std::uint16_t> kv(static_cast<std::size_t>(rows) * 512), q(max_queries * 32 * 512);
  Buffer<std::uint16_t> out_c(max_queries * 32 * 512), out_t(max_queries * 32 * 512);
  Buffer<float> sink(32);
  Buffer<int> list(max_queries * 640);
  Buffer<unsigned char> scratch(mirage_v41_sparse_attention_scratch_bytes(max_queries, 640));
  // Two-base copies: the compressed buffer is allocated first; rows outside a
  // buffer's part are NaN (0xffff), so any wrong base or offset is visible.
  Buffer<std::uint16_t> kv_c(static_cast<std::size_t>(rows) * 512), kv_w(static_cast<std::size_t>(rows) * 512);
  const int split_choices[5] = {128, 1, 64, 0, -1};  // -1: every row in the window buffer
  int split_cases = 0, split_same = 0;
  // data variants: 0 normal, 1 specials (+-0 rows, NaN, +-inf), 2 huge score jumps
  for (int data = 0; data < 3; ++data) {
    std::vector<std::uint16_t> kh(kv.count), qh(q.count);
    for (std::size_t i = 0; i < kh.size(); ++i) {
      float x = (uniform() - 0.5F) * 4.0F;
      if (data == 2 && (i / 512) % 97 == 5) x *= 256.0F;  // a few keys dominate
      kh[i] = host_bf16(x);
    }
    for (std::size_t i = 0; i < qh.size(); ++i) qh[i] = host_bf16((uniform() - 0.5F) * 2.0F);
    std::vector<float> sh(32);
    for (int h = 0; h < 32; ++h) sh[h] = (uniform() - 0.5F) * 8.0F;
    if (data == 1) {
      for (int d = 0; d < 512; ++d) {
        kh[7 * 512 + d] = 0x0000;     // +0 key row -> score +0
        kh[8 * 512 + d] = 0x8000;     // -0 key row
        qh[3 * 512 + d] = 0x8000;     // head 3: -0 query -> scores +-0
      }
      kh[11 * 512 + 5] = 0x7fc0;      // NaN in a key row
      kh[12 * 512 + 9] = 0x7f80;      // +inf
      kh[13 * 512 + 1] = 0xff80;      // -inf
      qh[20 * 512 + 100] = 0x7fc0;    // NaN query (head 20)
      sh[5] = -INFINITY;
      sh[6] = INFINITY;
      sh[7] = NAN;
    }
    CUDA_OK(cudaMemcpy(kv.ptr, kh.data(), kh.size() * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(q.ptr, qh.data(), qh.size() * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(sink.ptr, sh.data(), 128, cudaMemcpyHostToDevice));
    int cases = 0, same = 0;
    const auto compare = [&](const std::vector<int>& lists, int topk, int queries, int n) {
      CUDA_OK(cudaMemcpy(list.ptr, lists.data(), lists.size() * 4, cudaMemcpyHostToDevice));
      for (int s = 0; s < queries; ++s)
        csa2.rank(sink.ptr, kv.ptr, out_c.ptr + s * 32 * 512, q.ptr + s * 32 * 512,
                  list.ptr + s * topk, n, topk);
      CUDA_OK(cudaMemset(out_t.ptr, 0x77, out_t.count * 2));
      CUDA_OK(mirage_v41_sparse_attention(sink.ptr, kv.ptr, out_t.ptr, q.ptr, list.ptr, n, topk,
                                          queries, scratch.ptr, scratch.count, nullptr));
      CUDA_OK(cudaDeviceSynchronize());
      const auto a = out_c.download(static_cast<std::size_t>(queries) * 32 * 512);
      const auto b = out_t.download(static_cast<std::size_t>(queries) * 32 * 512);
      ++cases;
      same += a == b;
      if (a != b && failures < 40) {
        std::size_t e = 0;
        while (a[e] == b[e]) ++e;
        std::printf("  twin differs: data %d topk %d queries %d first element %zu (%04x vs %04x)\n",
                    data, topk, queries, e, a[e], b[e]);
      }
      // the same case with rows [0, split) and [split, n) in two buffers
      const int choice = split_choices[split_cases % 5];
      const int split = choice < 0 || choice > n ? n : choice;
      CUDA_OK(cudaMemset(kv_w.ptr, 0xff, kv_w.count * 2));
      CUDA_OK(cudaMemset(kv_c.ptr, 0xff, kv_c.count * 2));
      if (split > 0)
        CUDA_OK(cudaMemcpy(kv_w.ptr, kv.ptr, static_cast<std::size_t>(split) * 1024, cudaMemcpyDeviceToDevice));
      if (n > split)
        CUDA_OK(cudaMemcpy(kv_c.ptr, kv.ptr + static_cast<std::size_t>(split) * 512,
                           static_cast<std::size_t>(n - split) * 1024, cudaMemcpyDeviceToDevice));
      CUDA_OK(cudaMemset(out_t.ptr, 0x77, out_t.count * 2));
      CUDA_OK(mirage_v41_sparse_attention_split(sink.ptr, kv_w.ptr, split, kv_c.ptr, n - split,
                                                out_t.ptr, q.ptr, list.ptr, topk, queries,
                                                scratch.ptr, scratch.count, nullptr));
      CUDA_OK(cudaDeviceSynchronize());
      const auto c2 = out_t.download(static_cast<std::size_t>(queries) * 32 * 512);
      ++split_cases;
      split_same += a == c2;
      if (a != c2 && failures < 40)
        std::printf("  split twin differs: data %d topk %d queries %d split %d\n", data, topk,
                    queries, split);
    };
    // every length 1..640 of an official decode list (window oldest first + ascending rows)
    for (int topk = (data ? 1 : 0); topk <= 640; topk += (data ? 13 : 1)) {
      std::vector<int> l;
      const long long p = topk < 128 ? topk : 200 + topk;
      const auto w = official_window(p);
      for (int x : w) l.push_back(x);
      for (int i = 0; static_cast<int>(l.size()) < topk; ++i) l.push_back(128 + 3 * i + topk % 5);
      l.resize(topk);
      compare(l, topk, 1, rows);
    }
    // traps: all -1, out-of-range and negative indices, duplicates, random
    for (int trial = 0; trial < 40; ++trial) {
      const int topk = 1 + static_cast<int>(next() % 640);
      const int queries = 1 + static_cast<int>(next() % max_queries);
      std::vector<int> l(static_cast<std::size_t>(queries) * topk);
      for (auto& x : l) {
        const int kind = static_cast<int>(next() % 20);
        x = kind == 0 ? -1 : kind == 1 ? rows + static_cast<int>(next() % 100)
            : kind == 2 ? -5 - static_cast<int>(next() % 3) : kind == 3 ? 7
                        : static_cast<int>(next() % rows);
      }
      if (trial == 0) std::fill(l.begin(), l.end(), -1);
      if (trial == 1) std::fill(l.begin(), l.end(), rows + 3);
      compare(l, topk, queries, trial == 2 ? rows / 2 : rows);
    }
    compare(std::vector<int>(1, 0), 0, 1, rows);  // topk = 0
    std::printf("twin vs cubin, data %d: identical in %d of %d cases\n", data, same, cases);
    expect(same == cases, "twin == cubin", data);
  }
  std::printf("two-base twin vs cubin: identical in %d of %d cases\n", split_same, split_cases);
  expect(split_same == split_cases, "two-base twin == cubin");
}

// ----------------------------------------------------------------- bench
struct Timer {
  cudaEvent_t a{}, b{};
  Timer() {
    cudaEventCreate(&a);
    cudaEventCreate(&b);
  }
  ~Timer() {
    cudaEventDestroy(a);
    cudaEventDestroy(b);
  }
};
Buffer<unsigned char>* flush_buffer = nullptr;
void flush_l2() { CUDA_OK(cudaMemsetAsync(flush_buffer->ptr, 0, flush_buffer->count, nullptr)); }
template <typename F>
double median_us(F&& f, int reps = 15) {
  Timer t;
  std::vector<float> ms;
  for (int i = 0; i < reps; ++i) {
    flush_l2();
    CUDA_OK(cudaEventRecord(t.a));
    f();
    CUDA_OK(cudaEventRecord(t.b));
    CUDA_OK(cudaEventSynchronize(t.b));
    float x = 0;
    CUDA_OK(cudaEventElapsedTime(&x, t.a, t.b));
    ms.push_back(x);
  }
  std::sort(ms.begin(), ms.end());
  return 1000.0 * ms[ms.size() / 2];
}

void bench(const Csa2& csa2) {
  Buffer<unsigned char> flush(256ULL << 20);
  flush_buffer = &flush;
  const std::uint64_t n_max = 1048576;
  Buffer<std::uint16_t> keys(n_max * 128), kv(static_cast<std::size_t>(n_max + 128) * 512);
  fill(keys.ptr, keys.count, 1, 1);
  fill(kv.ptr, kv.count, 2, 0, 0);
  Buffer<std::uint16_t> q(16 * 128), w(16), part(n_max), part1(n_max), scores(n_max);
  fill(q.ptr, q.count, 3, 1);
  fill(w.ptr, w.count, 4, 0, 3);
  fill(part1.ptr, part1.count, 5, 0, 0);
  Buffer<std::uint16_t> qa(32 * 512), out(32 * 512), cparts(2048 * 8);
  fill(qa.ptr, qa.count, 6, 0, 2);
  Buffer<float> sink(32);
  CUDA_OK(cudaMemset(sink.ptr, 0, 128));
  const unsigned long long tb = mirage_v41_index_topk_scratch_bytes(1, n_max);
  const unsigned long long cb = mirage_v41_candidate_scratch_bytes(1, n_max);
  Buffer<unsigned char> ts(tb), cs(cb);
  Buffer<int> topk(512), counts(1), blocks(2048), bcount(1), list(640), length(1);
  Buffer<unsigned char> tws(mirage_v41_sparse_attention_scratch_bytes(1, 640));
  std::printf("\ndecode cost per token (one rank; L2-cold medians, us)\n");
  std::printf("%9s %9s %9s %9s %9s %9s %9s %9s %9s %11s %9s\n", "context", "score2", "topk2",
              "score20", "cand20", "topk20", "score24", "topk24", "list", "attn640", "total");
  for (long long context : {16384LL, 65536LL, 131072LL, 1048000LL}) {
    const long long p = context - 1;
    const int c2 = static_cast<int>((p + 1) / 2), c20 = static_cast<int>(p + 1);
    const double score2 = median_us([&] {
      mirage_v41_indexer_partial_scores(q.ptr, w.ptr, 1, keys.ptr, c2, 2, nullptr, p, 0, c2,
                                        part.ptr, 0, nullptr);
    });
    mirage_v41_indexer_add_partials(part.ptr, part1.ptr, scores.ptr, c2, nullptr);
    const double topk2 = median_us([&] {
      mirage_v41_index_topk(scores.ptr, 0, nullptr, 0, nullptr, 1, c2, 2, nullptr, p, ts.ptr, tb,
                            topk.ptr, 512, counts.ptr, nullptr);
    });
    const double score20 = median_us([&] {
      mirage_v41_indexer_partial_scores(q.ptr, w.ptr, 1, keys.ptr, c20, 1, nullptr, p, 0, c20,
                                        part.ptr, 0, nullptr);
    });
    const double add20 = median_us([&] {
      mirage_v41_indexer_add_partials(part.ptr, part1.ptr, scores.ptr, c20, nullptr);
    });
    const double cand20 = median_us([&] {
      mirage_v41_candidate_blocks(scores.ptr, 0, 1, c20, 1, nullptr, p, cs.ptr, cb, blocks.ptr,
                                  2048, bcount.ptr, nullptr);
    });
    const double topk20 = median_us([&] {
      mirage_v41_index_topk(scores.ptr, 0, nullptr, 0, nullptr, 1, c20, 1, nullptr, p, ts.ptr, tb,
                            topk.ptr, 512, counts.ptr, nullptr);
    });
    CUDA_OK(cudaDeviceSynchronize());
    const int nb = bcount.download(1)[0];
    const double score24 = median_us([&] {
      mirage_v41_indexer_partial_scores_candidates(q.ptr, w.ptr, 1, keys.ptr, c20, 1, nullptr, p,
                                                   blocks.ptr, 2048, bcount.ptr, std::max(nb, 1),
                                                   cparts.ptr, 2048 * 8, nullptr);
    });
    const double topk24 = median_us([&] {
      mirage_v41_index_topk(cparts.ptr, 2048 * 8, blocks.ptr, 2048, bcount.ptr, 1, c20, 1,
                            nullptr, p, ts.ptr, tb, topk.ptr, 512, counts.ptr, nullptr);
    });
    const double lst = median_us([&] {
      mirage_v41_attention_list(topk.ptr, 512, counts.ptr, 1, nullptr, p, 0, 128, list.ptr, 640,
                                length.ptr, 0, nullptr);
    });
    CUDA_OK(cudaDeviceSynchronize());
    const int len = length.download(1)[0];
    const double attn = median_us([&] {
      csa2.rank(sink.ptr, kv.ptr, out.ptr, qa.ptr, list.ptr, static_cast<int>(c20 + 128), len);
    });
    const double twin = median_us([&] {
      mirage_v41_sparse_attention(sink.ptr, kv.ptr, out.ptr, qa.ptr, list.ptr,
                                  static_cast<int>(c20 + 128), len, 1, tws.ptr, tws.count,
                                  nullptr);
    });
    // the two-base entry on the same rows (ring = rows 0..127, compressed = rows 128..)
    const double twin_split = median_us([&] {
      mirage_v41_sparse_attention_split(sink.ptr, kv.ptr, 128, kv.ptr + 128 * 512, c20, out.ptr,
                                        qa.ptr, list.ptr, len, 1, tws.ptr, tws.count, nullptr);
    });
    std::printf("          sparse attention per rank-layer: cubin %.1f us, twin %.1f us, two-base twin "
                "%.1f us (x38 layers: %.2f -> %.2f ms/token)\n",
                attn, twin, twin_split, 38 * attn / 1000.0, 38 * twin_split / 1000.0);
    // Per token: 3 ratio-2 sources, layer 20, 4 candidate layers, 38 lists,
    // 38 sparse layers (640 rows); window-only layers and the NCCL
    // all-reduces are reported separately (not measured here).
    const double total = 3 * (score2 + topk2) + score20 + cand20 + topk20 +
                         4 * (score24 + topk24) + 38 * lst + 38 * attn;
    std::printf("%9lld %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f %11.1f %9.1f\n", context,
                score2, topk2, score20, cand20, topk20, score24, topk24, lst, attn, total);
    std::printf("          long-context part (scores + selection + lists) = %.1f us; "
                "sparse attention (38 x 2 launches, len %d) = %.1f us; "
                "(all-reduce emulation, not in production: %.1f us)\n",
                total - 38 * attn, len, 38 * attn, add20);
  }
}

// Prefill shapes (V5): T queries at positions p0 .. p0 + T - 1 against rows =
// (p0 + T) / ratio columns, one rank's 16 heads and both ranks fused, plus the
// per-query selections. Warm L2 (the tile is streamed once per call).
void bench_prefill() {
  struct Shape {
    int T;
    long long rows;
  };
  const Shape shapes[] = {{4096, 8192}, {4096, 32768}, {1024, 131072}, {128, 1048576}};
  const long long max_rows = 1048576;
  Buffer<std::uint16_t> keys(static_cast<std::size_t>(max_rows) * 128);
  fill(keys.ptr, keys.count, 21, 1);
  Buffer<std::uint16_t> q(2 * 4096 * 16 * 128), w(2 * 4096 * 16);
  fill(q.ptr, q.count, 22, 1);
  fill(w.ptr, w.count, 23, 0, 3);
  const std::size_t tile_bytes = 256ULL << 20;
  Buffer<unsigned char> tile(tile_bytes), tile2(tile_bytes);
  std::printf("\nprefill Indexer tiles (T queries x rows; ratio 1; median of 5, warm)\n");
  std::printf("%6s %9s %12s %9s %12s %9s %12s %12s\n", "T", "rows", "1-rank ms", "TFLOPS",
              "fused ms", "TFLOPS", "top-k ms", "blocks ms");
  for (const auto& sh : shapes) {
    const long long p0 = sh.rows - sh.T;
    const int stride = static_cast<int>((sh.rows + 7) & ~7LL);
    if (static_cast<std::size_t>(sh.T) * stride * 2 > tile_bytes) continue;
    auto* out = reinterpret_cast<std::uint16_t*>(tile.ptr);
    const auto timed = [&](auto&& f) {
      Timer t;
      std::vector<float> ms;
      for (int i = 0; i < 5; ++i) {
        CUDA_OK(cudaEventRecord(t.a));
        f();
        CUDA_OK(cudaEventRecord(t.b));
        CUDA_OK(cudaEventSynchronize(t.b));
        float x = 0;
        CUDA_OK(cudaEventElapsedTime(&x, t.a, t.b));
        ms.push_back(x);
      }
      std::sort(ms.begin(), ms.end());
      return static_cast<double>(ms[2]);
    };
    const double one = timed([&] {
      mirage_v41_indexer_partial_scores(q.ptr, w.ptr, sh.T, keys.ptr, static_cast<int>(sh.rows), 1,
                                        nullptr, p0, 0, static_cast<int>(sh.rows), out, stride,
                                        nullptr);
    });
    const double fused = timed([&] {
      mirage_v41_indexer_scores(q.ptr, w.ptr, q.ptr + 4096 * 16 * 128, w.ptr + 4096 * 16, sh.T,
                                keys.ptr, static_cast<int>(sh.rows), 1, nullptr, p0, 0,
                                static_cast<int>(sh.rows), out, stride, nullptr);
    });
    // average visible columns: rows - T/2
    const double pairs = static_cast<double>(sh.T) * (static_cast<double>(sh.rows) - sh.T / 2.0);
    const double flop1 = 2.0 * pairs * 16 * 128;
    const unsigned long long tb = mirage_v41_index_topk_scratch_bytes(sh.T, static_cast<int>(sh.rows));
    const unsigned long long cb = mirage_v41_candidate_scratch_bytes(sh.T, static_cast<int>(sh.rows));
    double topk_ms = -1, blocks_ms = -1;
    if (tb <= tile_bytes && cb <= tile_bytes) {
      Buffer<int> topk(static_cast<std::size_t>(sh.T) * 512), counts(sh.T),
          blocks(static_cast<std::size_t>(sh.T) * 2048), bcounts(sh.T);
      topk_ms = timed([&] {
        mirage_v41_index_topk(out, stride, nullptr, 0, nullptr, sh.T, static_cast<int>(sh.rows), 1,
                              nullptr, p0, tile2.ptr, tb, topk.ptr, 512, counts.ptr, nullptr);
      });
      blocks_ms = timed([&] {
        mirage_v41_candidate_blocks(out, stride, sh.T, static_cast<int>(sh.rows), 1, nullptr, p0,
                                    tile2.ptr, cb, blocks.ptr, 2048, bcounts.ptr, nullptr);
      });
    }
    CUDA_OK(cudaGetLastError());
    std::printf("%6d %9lld %12.3f %9.1f %12.3f %9.1f %12.3f %12.3f\n", sh.T, sh.rows, one,
                flop1 / (one * 1e9), fused, 2 * flop1 / (fused * 1e9), topk_ms, blocks_ms);
  }
}

// Sparse attention with many queries (prefill spans, V5): Q queries x 640
// entries, window rows sliding over [ring; span] and 512 compressed rows per
// query, either shared by all queries or drawn independently. Warm medians.
void bench_rows(const Csa2& csa2) {
  const int c = 131072, topk = 640;
  for (int queries : {512, 4096}) {
    const int window_rows = 128 + queries;
    Buffer<std::uint16_t> kv(static_cast<std::size_t>(window_rows + c) * 512);
    Buffer<std::uint16_t> q(static_cast<std::size_t>(queries) * 32 * 512);
    Buffer<std::uint16_t> out(static_cast<std::size_t>(queries) * 32 * 512);
    Buffer<float> sink(32);
    Buffer<int> list(static_cast<std::size_t>(queries) * topk);
    Buffer<unsigned char> scratch(mirage_v41_sparse_attention_scratch_bytes(queries, topk));
    fill(kv.ptr, kv.count, 31, 0, 0);
    fill(q.ptr, q.count, 32, 0, 2);
    CUDA_OK(cudaMemset(sink.ptr, 0, 128));
    for (int shared = 1; shared >= 0; --shared) {
      std::vector<int> l(static_cast<std::size_t>(queries) * topk);
      std::uint64_t seed = 77;
      const auto next = [&]() {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<int>((seed >> 33) % static_cast<std::uint64_t>(c));
      };
      std::vector<int> common(512);
      for (auto& x : common) x = next();
      for (int s = 0; s < queries; ++s) {
        int* row = l.data() + static_cast<std::size_t>(s) * topk;
        for (int i = 0; i < 128; ++i) row[i] = s + 1 + i;
        std::vector<int> positions = common;
        if (!shared)
          for (auto& x : positions) x = next();
        std::sort(positions.begin(), positions.end());
        for (int i = 0; i < 512; ++i) row[128 + i] = window_rows + positions[i];
      }
      CUDA_OK(cudaMemcpy(list.ptr, l.data(), l.size() * 4, cudaMemcpyHostToDevice));
      const auto timed = [&](auto&& f) {
        Timer t;
        std::vector<float> ms;
        for (int i = 0; i < 5; ++i) {
          CUDA_OK(cudaEventRecord(t.a));
          f();
          CUDA_OK(cudaEventRecord(t.b));
          CUDA_OK(cudaEventSynchronize(t.b));
          float x = 0;
          CUDA_OK(cudaEventElapsedTime(&x, t.a, t.b));
          ms.push_back(x);
        }
        std::sort(ms.begin(), ms.end());
        return static_cast<double>(ms[2]);
      };
      const int n = window_rows + c;
      const double cubin = timed([&] {
        for (int chunk = 0; chunk < 2; ++chunk) {
          CUdeviceptr s = reinterpret_cast<CUdeviceptr>(sink.ptr + 16 * chunk);
          CUdeviceptr k = reinterpret_cast<CUdeviceptr>(kv.ptr);
          CUdeviceptr o = reinterpret_cast<CUdeviceptr>(out.ptr + 16 * 512 * chunk);
          CUdeviceptr qq = reinterpret_cast<CUdeviceptr>(q.ptr + 16 * 512 * chunk);
          CUdeviceptr idx = reinterpret_cast<CUdeviceptr>(list.ptr);
          int b = 1, m = queries, nn = n, kk = topk;
          // timing only: one CTA per query (the cubin's q/out query stride is 16 heads)
          void* args[] = {&s, &k, &o, &qq, &idx, &b, &m, &nn, &kk};
          CU_OK(cuLaunchKernel(csa2.fn, queries, 1, 1, 256, 1, 1, 86016, nullptr, args, nullptr));
        }
      });
      const double twin = timed([&] {
        mirage_v41_sparse_attention(sink.ptr, kv.ptr, out.ptr, q.ptr, list.ptr, n, topk, queries,
                                    scratch.ptr, scratch.count, nullptr);
      });
      const double split = timed([&] {
        mirage_v41_sparse_attention_split(sink.ptr, kv.ptr, window_rows,
                                          kv.ptr + static_cast<std::size_t>(window_rows) * 512, c,
                                          out.ptr, q.ptr, list.ptr, topk, queries, scratch.ptr,
                                          scratch.count, nullptr);
      });
      CUDA_OK(cudaGetLastError());
      std::printf("rows: %4d queries x %d (%s compressed rows): cubin %.2f ms, twin %.2f ms, "
                  "two-base twin %.2f ms (%.2f us per row-layer)\n",
                  queries, topk, shared ? "shared" : "independent", cubin, twin, split,
                  1000.0 * split / queries);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string cubin, only;
  bool custom_positions = false;
  std::vector<long long> positions = {0, 1, 2, 3, 126, 127, 128, 1026, 16392, 65540, 131000,
                                      1048000};
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg.rfind("--cubin=", 0) == 0) cubin = arg.substr(8);
    else if (arg.rfind("--only=", 0) == 0) only = arg.substr(7);
    else if (arg.rfind("--positions=", 0) == 0) {
      custom_positions = true;
      positions.clear();
      std::string list = arg.substr(12);
      std::size_t start = 0;
      while (start < list.size()) {
        const std::size_t end = list.find(',', start);
        positions.push_back(std::stoll(list.substr(start, end - start)));
        if (end == std::string::npos) break;
        start = end + 1;
      }
    }
  }
  Csa2 csa2;
  csa2.load(cubin);
  if (only.empty() || only == "order") test_order(csa2);
  if (only.empty() || only == "twin") test_twin(csa2);
  if (only.empty() || only == "layers") test_layers(csa2, positions);
  if (only.empty() || only == "split") test_split();
  const std::vector<long long> decode_positions =
      custom_positions ? positions
                       : std::vector<long long>{0, 1, 2, 126, 127, 128, 511, 512, 513, 1023, 1024,
                                                1025, 1026, 16392, 65540, 131000, 1048000, 1048575};
  if (only.empty() || only == "decode") test_decode(csa2, decode_positions, 2);
  // TP4 (four ranks of 8 index heads / 16 attention heads, R4 score fold).
  if (only.empty() || only == "decode4") test_decode(csa2, decode_positions, 4);
  if (only == "bench") bench(csa2);
  if (only == "prefill") bench_prefill();
  if (only == "rows") bench_rows(csa2);
  std::printf("%s: %lld checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
  return failures ? 1 : 0;
}
