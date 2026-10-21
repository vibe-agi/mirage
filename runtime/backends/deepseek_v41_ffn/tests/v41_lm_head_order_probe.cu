// Probe: which accumulation order does cuBLAS use for the TP4 LM head quarter?
//
// The official ParallelHead at world 4 is F.linear in FP32 on one rank's 32,320-row
// quarter: cublasGemmEx(T, N, 32320, 1, 5120, W FP32, x FP32, y FP32). At 64,640 rows
// (TP2) GB10 runs gemvx<float, 6> block (16, 4) = Tx 16 chains, V 1, no K split, which
// mirage_v41_lm_head_bf16 replays; at 32,320 rows the twin differs from cuBLAS in ~80% of
// the outputs (GPU gate, 2026-10-21), so cuBLAS picks another kernel there.
//
// This program (1) runs cuBLAS at both row counts under the handle settings that matter
// (PEDANTIC vs DEFAULT math, the Plugin's 4 MiB - 20 KiB workspace vs 32 MiB vs none) and
// reports whether they agree with each other and with the current twin, and (2) searches a
// family of candidate orders on the CPU, bit for bit against each cuBLAS output, on a row
// sample of Gaussian and absorption-structured data (x = 1, small integers plus +-2^24 at
// random positions: a row's FP32 sum reveals its grouping):
//   chain of element j = (j / V) % Tx (fma from +0 in ascending j), the halving tree
//   s[t] += s[t + w] (w = Tx / 2 .. 1) inside each of S K-slices, slices either contiguous
//   (K / S each) or round-interleaved, the S slice sums combined left to right or by a
//   halving tree, y = fma(1, s, 0) + 0.
// At 64,640 rows exactly (Tx 16, V 1, S 1) must match (sanity of the model). Prints every
// candidate with zero mismatches per configuration, and the best ones otherwise.
// --dump=DIR writes x (bf16), W (bf16 [32320][5120]) and the cuBLAS outputs, so
// tests/v41_lm_head_torch_check.py can confirm torch's F.linear equals one configuration.
// Run on GB10 only (main session): mirage_deepseek_v41_lm_head_order_probe [--dump=DIR]
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

void check(cudaError_t s, const char* what) {
  if (s != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(s));
    std::exit(2);
  }
}
void check(cublasStatus_t s, const char* what) {
  if (s != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "%s: cuBLAS %d\n", what, static_cast<int>(s));
    std::exit(2);
  }
}

constexpr int k = 5120;
std::uint16_t bf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}
float widen(std::uint16_t b) {
  const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

// kind 0: Gaussian weights / activations; kind 1: absorption (x = 1, W small integers with
// +2^24 and -2^24 at two random positions per row); kind 2: log-uniform magnitudes.
void data(int kind, int rows, std::vector<std::uint16_t>& w, std::vector<std::uint16_t>& x,
          std::mt19937_64& rng) {
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::uniform_real_distribution<float> unit(0.0F, 1.0F);
  w.assign(static_cast<std::size_t>(rows) * k, 0);
  x.assign(k, 0);
  if (kind == 0) {
    for (auto& v : w) v = bf16(0.02F * normal(rng));
    for (auto& v : x) v = bf16(normal(rng));
  } else if (kind == 1) {
    for (auto& v : x) v = bf16(1.0F);
    for (int r = 0; r < rows; ++r) {
      auto* row = w.data() + static_cast<std::size_t>(r) * k;
      for (int j = 0; j < k; ++j) row[j] = bf16(static_cast<float>(static_cast<int>(rng() % 7) - 3));
      const int a = static_cast<int>(rng() % k);
      int b = static_cast<int>(rng() % k);
      if (b == a) b = (a + 1) % k;
      row[a] = bf16(16777216.0F);
      row[b] = bf16(-16777216.0F);
    }
  } else {
    for (auto& v : w)
      v = bf16((rng() & 1 ? -1.0F : 1.0F) * std::ldexp(1.0F + unit(rng), -30 + static_cast<int>(rng() % 40)));
    for (auto& v : x)
      v = bf16((rng() & 1 ? -1.0F : 1.0F) * std::ldexp(1.0F + unit(rng), -10 + static_cast<int>(rng() % 20)));
  }
}

struct Candidate {
  int tx, v, slices;
  bool interleaved, tree_combine;
  std::string name() const {
    char buf[96];
    std::snprintf(buf, sizeof buf, "Tx%d V%d S%d%s%s", tx, v, slices, slices > 1 ? (interleaved ? " interleaved" : " contiguous") : "",
                  slices > 1 ? (tree_combine ? " tree" : " left") : "");
    return buf;
  }
};

float tree(std::vector<float> s) {
  for (std::size_t width = s.size() / 2; width >= 1; width /= 2)
    for (std::size_t t = 0; t < width; ++t) s[t] = s[t] + s[t + width];
  return s[0];
}

float model(const Candidate& c, const float* w, const float* x) {
  const int round = c.tx * c.v;
  const int rounds = k / round;
  std::vector<float> slice_sum(static_cast<std::size_t>(c.slices));
  for (int s = 0; s < c.slices; ++s) {
    std::vector<float> chain(static_cast<std::size_t>(c.tx), 0.0F);
    for (int n = 0; n < rounds; ++n) {
      const bool mine = c.interleaved ? n % c.slices == s : n / (rounds / c.slices) == s;
      if (!mine) continue;
      for (int e = 0; e < round; ++e) {
        const int j = n * round + e;
        float& a = chain[static_cast<std::size_t>(e / c.v)];
        a = std::fmaf(w[j], x[j], a);
      }
    }
    slice_sum[static_cast<std::size_t>(s)] = tree(chain);
  }
  float total;
  if (c.slices == 1) total = slice_sum[0];
  else if (c.tree_combine) total = tree(slice_sum);
  else {
    total = slice_sum[0];
    for (int s = 1; s < c.slices; ++s) total = total + slice_sum[static_cast<std::size_t>(s)];
  }
  return std::fmaf(1.0F, total, 0.0F) + 0.0F;
}

std::vector<Candidate> candidates() {
  std::vector<Candidate> out;
  for (int tx : {1, 2, 4, 8, 16, 32, 64, 128})
    for (int v : {1, 2, 4, 8}) {
      if (k % (tx * v) != 0) continue;
      const int rounds = k / (tx * v);
      for (int slices : {1, 2, 4, 5, 8, 10, 16}) {
        if (rounds % slices != 0) continue;
        for (int inter = 0; inter < (slices > 1 ? 2 : 1); ++inter)
          for (int treec = 0; treec < (slices > 1 ? 2 : 1); ++treec) {
            if (treec && (slices & (slices - 1)) != 0) continue;
            out.push_back({tx, v, slices, inter != 0, treec != 0});
          }
      }
    }
  return out;
}

struct Config {
  const char* name;
  cublasMath_t math;
  std::size_t workspace;
};

}  // namespace

int main(int argc, char** argv) {
  std::string dump;
  for (int i = 1; i < argc; ++i)
    if (std::strncmp(argv[i], "--dump=", 7) == 0) dump = argv[i] + 7;
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  cublasHandle_t blas{};
  check(cublasCreate(&blas), "create");
  check(cublasSetAtomicsMode(blas, CUBLAS_ATOMICS_NOT_ALLOWED), "atomics");
  check(cublasSetStream(blas, stream), "set stream");
  constexpr std::size_t plugin_ws = 4U * 1024U * 1024U - k * sizeof(float);
  const Config configs[] = {{"pedantic ws=4MiB-20KiB (Plugin)", CUBLAS_PEDANTIC_MATH, plugin_ws},
                            {"pedantic ws=32MiB", CUBLAS_PEDANTIC_MATH, 32U << 20},
                            {"pedantic ws=0", CUBLAS_PEDANTIC_MATH, 0},
                            {"default ws=32MiB (torch-like)", CUBLAS_DEFAULT_MATH, 32U << 20},
                            {"default ws=0", CUBLAS_DEFAULT_MATH, 0}};
  void* workspace{};
  check(cudaMalloc(&workspace, 32U << 20), "workspace");
  const auto all = candidates();
  std::printf("%zu candidate orders\n", all.size());
  std::mt19937_64 rng(0x1e4d0ULL);
  for (int rows : {64640, 32320}) {
    for (int kind = 0; kind < 3; ++kind) {
      std::vector<std::uint16_t> w16, x16;
      data(kind, rows, w16, x16, rng);
      std::vector<float> w32(w16.size()), x32(k);
      for (std::size_t i = 0; i < w16.size(); ++i) w32[i] = widen(w16[i]);
      for (int j = 0; j < k; ++j) x32[static_cast<std::size_t>(j)] = widen(x16[static_cast<std::size_t>(j)]);
      float *dw{}, *dx{}, *dy{};
      check(cudaMalloc(&dw, w32.size() * 4), "w");
      check(cudaMalloc(&dx, k * 4), "x");
      check(cudaMalloc(&dy, static_cast<std::size_t>(rows) * 4), "y");
      check(cudaMemcpy(dw, w32.data(), w32.size() * 4, cudaMemcpyHostToDevice), "w up");
      check(cudaMemcpy(dx, x32.data(), k * 4, cudaMemcpyHostToDevice), "x up");
      std::vector<std::vector<float>> outs;
      for (const auto& cfg : configs) {
        check(cublasSetMathMode(blas, cfg.math), "math");
        check(cublasSetWorkspace(blas, cfg.workspace ? workspace : nullptr, cfg.workspace), "ws");
        const float alpha = 1.0F, beta = 0.0F;
        check(cudaMemsetAsync(dy, 0xff, static_cast<std::size_t>(rows) * 4, stream), "memset");
        check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, 1, k, &alpha, dw, CUDA_R_32F, k, dx, CUDA_R_32F, k,
                           &beta, dy, CUDA_R_32F, rows,
                           cfg.math == CUBLAS_PEDANTIC_MATH ? CUBLAS_COMPUTE_32F_PEDANTIC : CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT),
              "gemm");
        check(cudaStreamSynchronize(stream), "sync");
        std::vector<float> y(static_cast<std::size_t>(rows));
        check(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "y down");
        outs.push_back(std::move(y));
      }
      if (!dump.empty() && rows == 32320) {
        const std::string base = dump + "/kind" + std::to_string(kind);
        std::ofstream(base + ".w.bf16", std::ios::binary).write(reinterpret_cast<const char*>(w16.data()), w16.size() * 2);
        std::ofstream(base + ".x.bf16", std::ios::binary).write(reinterpret_cast<const char*>(x16.data()), x16.size() * 2);
        for (std::size_t c = 0; c < outs.size(); ++c)
          std::ofstream(base + ".cublas" + std::to_string(c) + ".f32", std::ios::binary)
              .write(reinterpret_cast<const char*>(outs[c].data()), outs[c].size() * 4);
      }
      std::printf("rows %d kind %d:\n", rows, kind);
      for (std::size_t c = 1; c < outs.size(); ++c) {
        std::size_t differ = 0;
        for (int r = 0; r < rows; ++r) differ += std::memcmp(&outs[c][r], &outs[0][r], 4) != 0;
        std::printf("  config [%zu] %-32s vs [0]: %zu of %d differ\n", c, configs[c].name, differ, rows);
      }
      // Row sample: 384 rows spread over the matrix (kernel tiles at both ends included).
      std::vector<int> sample;
      for (int i = 0; i < 128; ++i) sample.push_back(i);
      for (int i = 0; i < 128; ++i) sample.push_back(rows / 2 - 64 + i);
      for (int i = 0; i < 128; ++i) sample.push_back(rows - 128 + i);
      std::vector<std::vector<float>> modeled(all.size(), std::vector<float>(sample.size()));
      for (std::size_t c = 0; c < all.size(); ++c)
        for (std::size_t i = 0; i < sample.size(); ++i)
          modeled[c][i] = model(all[c], w32.data() + static_cast<std::size_t>(sample[i]) * k, x32.data());
      for (std::size_t cfg = 0; cfg < outs.size(); ++cfg) {
        std::vector<std::pair<std::size_t, std::string>> score;
        for (std::size_t c = 0; c < all.size(); ++c) {
          std::size_t bad = 0;
          for (std::size_t i = 0; i < sample.size(); ++i)
            bad += std::memcmp(&modeled[c][i], &outs[cfg][static_cast<std::size_t>(sample[i])], 4) != 0;
          score.emplace_back(bad, all[c].name());
        }
        std::sort(score.begin(), score.end());
        std::printf("  config [%zu] %s, best of %zu (mismatches of %zu sampled rows):", cfg, configs[cfg].name,
                    score.size(), sample.size());
        for (std::size_t i = 0; i < std::min<std::size_t>(score.size(), 6); ++i)
          std::printf(" %s=%zu;", score[i].second.c_str(), score[i].first);
        std::printf("\n");
      }
      cudaFree(dw);
      cudaFree(dx);
      cudaFree(dy);
    }
  }
  cudaFree(workspace);
  cublasDestroy(blas);
  cudaStreamDestroy(stream);
  return 0;
}
