// Zero-tolerance gate of mirage_v41_mhc_dot_sn (cuda/decode_twins_v41.cu
// mhc_dot_sn) against the cuBLAS call it replaces in the DSpark drafter:
//   cublasGemmEx(T, N, 24, 5, 20480, 1, fn FP32 lda 20480, flat FP32 ldb 20480,
//                0, mixes FP32 ldc 24, COMPUTE_32F_PEDANTIC, GEMM_DEFAULT)
// with the Plugin's handle settings (pedantic math, no atomics, 4 MiB
// workspace; cuBLAS 13.0.2.14 runs gemmSN_TN_kernel<float, 128, 16, 2, 4, 6, 7,
// false>, grid (3, 1)) and against the CPU model of the order derived from that
// kernel's SASS (sn_model below, the `derived` SnOrder): per output (j, r) and
// lane l = k mod 16, each 256-wide K step is a 16-term fma chain from +0 over
// k = 256 s + 16 i + l (i ascending), added to the lane's running sum S_l (from
// +0); then S_0 + S_1 + .. + S_15 sequentially, + 0 (bias), beta = 0 (C never
// read). Three sides are compared bit for bit (NaNs canonical): cuBLAS vs
// model, twin vs cuBLAS; per case the count of differing outputs and the first
// differing (j, r) with its bits. The twin runs three times per case through
// the same counters (which must end at zero) and under programmatic dependent
// launches unless MIRAGE_V41_PDL=0.
//
// Inputs: realistic data (fn ~ N(0, 0.02); flat = exact BF16 widenings of
// N(0, 1) with outliers), signed zeros, wide magnitudes (subnormal products,
// overflow), NaN / Inf entries, random sparse powers of two (any reassociation
// shows), and designed cases that each decide one order ambiguity (lane
// grouping, per-step restart, step width, lane-sum shape, chain direction).
// The alternative orders (SnOrder variants) are also run against cuBLAS and
// the summary states which match on every case: only `derived` must.
//
// GPU session (from the runtime build directory, after building the plugin):
//   cmake --build . --target mirage_deepseek_v41_mhc_sn_test -j
//   ./backends/deepseek_v41_ffn/mirage_deepseek_v41_mhc_sn_test            # cases + timing
//   MIRAGE_V41_PDL=0 ./backends/deepseek_v41_ffn/mirage_deepseek_v41_mhc_sn_test
//   T=./backends/deepseek_v41_ffn/mirage_deepseek_v41_mhc_sn_test
//   CUBLASLT_LOG_LEVEL=5 $T --no-time 2>&1 | grep -o 'gemmSN[A-Za-z0-9_]*' | sort | uniq -c
//                                                            # the kernel cuBLAS chose
//   CUBLAS_LOGINFO_DBG=1 CUBLAS_LOGDEST_DBG=stderr $T --no-time 2>&1 | grep -i -m3 gemmSN
//   ctest -R mirage_deepseek_v41_mhc_sn_test --output-on-failure
// Expected on a pass: every case line ends in "bit-identical", the variants
// line reads "orders matching cuBLAS on every case: derived", the counters
// line reads "counters left at zero", "mhc sn: <n> cases, 0 failing", exit 0,
// then the timing lines (cuBLAS ~157 us L2-cold on GB10; the twin is expected
// at 10-20 us cold, a few us warm).
#include "mirage/backends/deepseek_v41_ffn/decode_twins_v41.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// The model's "mul+add" variant must not be contracted into an fma by the host compiler:
// CMakeLists.txt compiles this file with -ffp-contract=off.
namespace {

constexpr int K = 20480, M = 24, N = MIRAGE_V41_MHC_SN_ROWS;

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(what) + ": cuBLAS error " + std::to_string(static_cast<int>(status)));
}

template <class T>
struct Device {
  T* p{};
  std::size_t n{};
  explicit Device(std::size_t count) : n(count) { check(cudaMalloc(&p, count * sizeof(T) + 256), "cudaMalloc"); }
  ~Device() { cudaFree(p); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void put(const std::vector<T>& host) {
    check(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "put");
  }
  std::vector<T> get() const {
    std::vector<T> host(n);
    check(cudaMemcpy(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "get");
    return host;
  }
};

std::uint32_t bits(float value) {
  std::uint32_t b;
  std::memcpy(&b, &value, 4);
  return b;
}
float from_bits(std::uint32_t b) {
  float value;
  std::memcpy(&value, &b, 4);
  return value;
}
std::uint32_t canonical(std::uint32_t b) { return (b & 0x7fffffffU) > 0x7f800000U ? 0x7fffffffU : b; }
float bf16_round(float value) {  // widened BF16 (round to nearest even; finite inputs)
  const std::uint32_t b = bits(value);
  return from_bits(((b + 0x7fffU + ((b >> 16) & 1U)) >> 16) << 16);
}

// ---- CPU model ---------------------------------------------------------------------------
// The derived order and the alternatives the designed inputs rule out.
struct SnOrder {
  const char* name;
  int step;         // k per acc restart (K: one chain per lane, no S step)
  int lanes;        // lanes (k mod lanes), each with its own S chain
  bool transposed;  // lane = (k mod step) / (step / lanes): contiguous k per lane
  bool descending;  // chain order within a lane's step
  bool tree;        // lane sum as a pairwise tree instead of S_0 + S_1 + ..
  bool fused;       // fma; false: product rounded, then added
};
constexpr SnOrder derived{"derived", 256, 16, false, false, false, true};
constexpr SnOrder variants[] = {
    derived,
    {"continuous(step=K)", K, 16, false, false, false, true},
    {"step128", 128, 16, false, false, false, true},
    {"step512", 512, 16, false, false, false, true},
    {"lanes8", 256, 8, false, false, false, true},
    {"lanes32", 256, 32, false, false, false, true},
    {"transposed", 256, 16, true, false, false, true},
    {"descending", 256, 16, false, true, false, true},
    {"tree", 256, 16, false, false, true, true},
    {"mul+add", 256, 16, false, false, false, false},
};
constexpr int variant_count = static_cast<int>(sizeof(variants) / sizeof(variants[0]));

// One output: f = fn row j, x = flat row r (both K floats).
float sn_model(const float* f, const float* x, const SnOrder& o) {
  std::vector<float> S(static_cast<std::size_t>(o.lanes), 0.0F);
  std::vector<int> ks;
  const int per = o.step / o.lanes;
  for (int s0 = 0; s0 < K; s0 += o.step) {
    for (int l = 0; l < o.lanes; ++l) {
      ks.clear();
      if (!o.transposed) {
        for (int k = s0 + l; k < s0 + o.step; k += o.lanes) ks.push_back(k);
      } else {
        for (int i = 0; i < per; ++i) ks.push_back(s0 + l * per + i);
      }
      if (o.descending) std::reverse(ks.begin(), ks.end());
      float acc = 0.0F;
      for (const int k : ks) {
        if (o.fused) {
          acc = std::fmaf(f[k], x[k], acc);
        } else {
          const float product = f[k] * x[k];
          acc = acc + product;
        }
      }
      S[static_cast<std::size_t>(l)] = S[static_cast<std::size_t>(l)] + acc;  // cuBLAS: FADD smem, acc
    }
  }
  float sum;
  if (!o.tree) {
    sum = S[0];
    for (int l = 1; l < o.lanes; ++l) sum = sum + S[static_cast<std::size_t>(l)];
  } else {
    std::vector<float> v = S;
    while (v.size() > 1) {
      for (std::size_t i = 0; i < v.size() / 2; ++i) v[i] = v[2 * i] + v[2 * i + 1];
      v.resize(v.size() / 2);
    }
    sum = v[0];
  }
  const float bias = 0.0F;
  return sum + bias;  // the kernel's FADD with the (absent) bias register
}

// ---- cases -----------------------------------------------------------------------------
struct Case {
  std::string name;
  std::vector<float> fn;    // [24][K]
  std::vector<float> flat;  // [5][K]
};

// Designed patterns: products at a few k positions of one 256-wide K step, every other
// product zero. The same pattern for all (j, r): fn[j][k] = 2^-(j % 4), flat[r][k] = v 2^r
// (exact scalings), shifted by `d` lanes and placed in step s0.
struct Spot {
  int k;
  float v;
};
Case designed(const char* name, std::initializer_list<Spot> spots, int d, int s0) {
  Case c;
  c.name = std::string(name) + " shift " + std::to_string(d) + " step " + std::to_string(s0);
  c.fn.assign(static_cast<std::size_t>(M) * K, 0.0F);
  c.flat.assign(static_cast<std::size_t>(N) * K, 0.0F);
  for (const auto& spot : spots) {
    const int k = 256 * s0 + spot.k + d;
    for (int j = 0; j < M; ++j) c.fn[static_cast<std::size_t>(j) * K + k] = std::ldexp(1.0F, -(j % 4));
    for (int r = 0; r < N; ++r) c.flat[static_cast<std::size_t>(r) * K + k] = std::ldexp(spot.v, r);
  }
  return c;
}

std::vector<Case> make_cases(std::mt19937& rng) {
  std::vector<Case> cases;
  std::normal_distribution<float> normal(0.0F, 1.0F);
  auto fresh = [&](const char* name) {
    Case c;
    c.name = name;
    c.fn.resize(static_cast<std::size_t>(M) * K);
    c.flat.resize(static_cast<std::size_t>(N) * K);
    return c;
  };
  // 0..3: realistic.
  for (int seed = 0; seed < 4; ++seed) {
    Case c = fresh("realistic");
    c.name += " seed " + std::to_string(seed);
    for (auto& v : c.fn) v = normal(rng) * 0.02F;
    for (auto& v : c.flat) {
      float x = normal(rng);
      if (rng() % 400 == 0) x *= 50.0F + static_cast<float>(rng() % 950);  // outliers
      v = bf16_round(x);
    }
    cases.push_back(std::move(c));
  }
  {  // signed zeros: even fn rows all -0 (every product -0: the +0 starts make the output +0),
     // odd rows and flat with sprinkled +-0.
    Case c = fresh("signed zeros");
    for (int j = 0; j < M; ++j)
      for (int k = 0; k < K; ++k) {
        float v = normal(rng) * 0.02F;
        if (j % 2 == 0) v = -0.0F;
        else if (k % 3 == 0) v = -0.0F;
        else if (k % 7 == 0) v = 0.0F;
        c.fn[static_cast<std::size_t>(j) * K + k] = v;
      }
    for (int r = 0; r < N; ++r)
      for (int k = 0; k < K; ++k) {
        float v = bf16_round(normal(rng));
        if (k % 5 == 0) v = (k % 2) ? -0.0F : 0.0F;
        if (r == 4) v = -std::fabs(v);
        c.flat[static_cast<std::size_t>(r) * K + k] = v;
      }
    cases.push_back(std::move(c));
  }
  {  // wide magnitudes: subnormal products and partial overflow
    Case c = fresh("wide magnitudes");
    for (auto& v : c.fn) v = normal(rng) * std::ldexp(1.0F, static_cast<int>(rng() % 120) - 60);
    for (auto& v : c.flat) v = bf16_round(normal(rng) * std::ldexp(1.0F, static_cast<int>(rng() % 60) - 30));
    cases.push_back(std::move(c));
  }
  {  // NaN / Inf entries in flat (every output of that column follows)
    Case c = fresh("nan/inf");
    for (auto& v : c.fn) v = normal(rng) * 0.02F;
    for (auto& v : c.flat) v = bf16_round(normal(rng));
    c.flat[2 * static_cast<std::size_t>(K) + 1234] = INFINITY;
    c.flat[3 * static_cast<std::size_t>(K) + 777] = NAN;
    c.flat[4 * static_cast<std::size_t>(K) + 100] = INFINITY;
    c.flat[4 * static_cast<std::size_t>(K) + 200] = -INFINITY;
    c.fn[5 * static_cast<std::size_t>(K) + 4321] = -INFINITY;
    cases.push_back(std::move(c));
  }
  // sparse powers of two: a nonzero product about every 32nd k, magnitudes 2^-30 .. 2^30
  for (int seed = 0; seed < 3; ++seed) {
    Case c = fresh("sparse powers of two");
    c.name += " seed " + std::to_string(seed);
    for (auto& v : c.fn) v = rng() % 8 == 0 ? std::ldexp((rng() & 1) ? 1.0F : -1.0F, static_cast<int>(rng() % 31) - 15) : 0.0F;
    for (auto& v : c.flat) v = rng() % 4 == 0 ? std::ldexp((rng() & 1) ? 1.0F : -1.0F, static_cast<int>(rng() % 31) - 15) : 0.0F;
    cases.push_back(std::move(c));
  }
  // Designed (each line: the ambiguity it decides; values are products, lane = k mod 16):
  constexpr float big = 16777216.0F;  // 2^24: 2^24 + 1 rounds to 2^24, 2^24 + 2 is exact
  for (const int d : {0, 5, 12})
    for (const int s0 : {0, 37, 79}) {
      // lane grouping: lane 1 holds k = 1 and 17 (acc = 2, so 2^24 + 2) against the
      // transposed mapping (k = 0, 1 in one chain absorb the 1: 2^24).
      cases.push_back(designed("lane grouping", {{0, big}, {1, 1.0F}, {17, 1.0F}}, d, s0));
      // per-step restart: lane 0, step s0: 2^24 + 1 -> 2^24; step s0 + 1: 1 + 1 = 2; S = 2^24 + 2
      // (one continuous chain gives 2^24). Needs s0 + 1 < 80.
      if (s0 < 79) cases.push_back(designed("step restart", {{0, big}, {16, 1.0F}, {256, 1.0F}, {272, 1.0F}}, d, s0));
      // step width 256: k = 128 and 144 join the 2^24 chain (2^24); 128-wide steps would
      // give acc = 2 in their own step (2^24 + 2).
      cases.push_back(designed("step width", {{0, big}, {128, 1.0F}, {144, 1.0F}}, d, s0));
      // lane sum shape: S = (2^24, 1, 1, -2^24) over lanes 0..3: sequential 0, pairwise tree 1.
      cases.push_back(designed("lane sum shape", {{0, big}, {1, 1.0F}, {2, 1.0F}, {3, -big}}, d, s0));
      // chain direction: (1 + 2^24) - 2^24 = 0 ascending; descending (-2^24 + 2^24) + 1 = 1.
      cases.push_back(designed("chain direction", {{0, 1.0F}, {16, big}, {32, -big}}, d, s0));
      // sign: a negative result (no ReLU epilogue) and lanes 8..15 (lanes8 would fold them).
      cases.push_back(designed("negative, high lanes", {{8, -big}, {9, -1.0F}, {25, -1.0F}, {10, 1.0F}}, d, s0));
    }
  return cases;
}

struct Outcome {
  int model_mismatches;  // cuBLAS vs derived model
  int twin_mismatches;   // twin vs cuBLAS (worst of the three launches)
  std::array<bool, variant_count> variant_matches;
  unsigned counters_left;
};

Outcome run_case(const Case& c, cublasHandle_t blas, cudaStream_t stream, Device<float>& fn, Device<float>& flat,
                 Device<float>& out_a, Device<float>& out_b, Device<std::uint8_t>& scratch) {
  fn.put(c.fn);
  flat.put(c.flat);
  check(cudaMemset(out_a.p, 0xff, static_cast<std::size_t>(M) * N * 4), "fill a");  // beta = 0: C never read
  check(cudaDeviceSynchronize(), "setup");
  const float alpha = 1.0F, beta = 0.0F;
  check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, fn.p, CUDA_R_32F, K, flat.p, CUDA_R_32F, K,
                     &beta, out_a.p, CUDA_R_32F, M, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
        "cublasGemmEx");
  check(cudaStreamSynchronize(stream), "cuBLAS sync");
  const auto a = out_a.get();
  auto* partial = reinterpret_cast<float*>(scratch.p);
  auto* counters = reinterpret_cast<unsigned*>(scratch.p + MIRAGE_V41_MHC_SN_COUNTER_OFFSET);
  Outcome outcome{0, 0, {}, 0};
  for (int repeat = 0; repeat < 3; ++repeat) {
    check(cudaMemsetAsync(out_b.p, 0xff, static_cast<std::size_t>(M) * N * 4, stream), "fill b");
    check(mirage_v41_mhc_dot_sn(fn.p, flat.p, N, partial, out_b.p, counters, stream), "twin");
    check(cudaStreamSynchronize(stream), "twin sync");
    const auto b = out_b.get();
    int bad = 0, first = -1;
    for (int o = 0; o < M * N; ++o)
      if (bits(a[static_cast<std::size_t>(o)]) != bits(b[static_cast<std::size_t>(o)])) {
        if (first < 0) first = o;
        ++bad;
      }
    if (bad != 0 && repeat == 0)
      std::printf("    twin vs cuBLAS: %d of %d outputs differ; first (j %d, r %d): cuBLAS 0x%08x twin 0x%08x\n", bad,
                  M * N, first % M, first / M, bits(a[static_cast<std::size_t>(first)]),
                  bits(b[static_cast<std::size_t>(first)]));
    outcome.twin_mismatches = std::max(outcome.twin_mismatches, bad);
    std::array<unsigned, 3> left{};
    check(cudaMemcpy(left.data(), counters, sizeof(left), cudaMemcpyDeviceToHost), "counters");
    for (const unsigned v : left) outcome.counters_left += v;
  }
  for (int variant = 0; variant < variant_count; ++variant) {
    int bad = 0, first = -1;
    std::uint32_t expected = 0;
    for (int r = 0; r < N; ++r)
      for (int j = 0; j < M; ++j) {
        const float value = sn_model(c.fn.data() + static_cast<std::size_t>(j) * K,
                                     c.flat.data() + static_cast<std::size_t>(r) * K, variants[variant]);
        const int o = r * M + j;
        if (canonical(bits(value)) != bits(a[static_cast<std::size_t>(o)])) {
          if (first < 0) {
            first = o;
            expected = canonical(bits(value));
          }
          ++bad;
        }
      }
    outcome.variant_matches[static_cast<std::size_t>(variant)] = bad == 0;
    if (variant == 0) {
      outcome.model_mismatches = bad;
      if (bad != 0)
        std::printf("    cuBLAS vs model: %d of %d outputs differ; first (j %d, r %d): cuBLAS 0x%08x model 0x%08x\n",
                    bad, M * N, first % M, first / M, bits(a[static_cast<std::size_t>(first)]), expected);
    }
  }
  return outcome;
}

// ---- timing ------------------------------------------------------------------------------
void timing(cublasHandle_t blas, cudaStream_t stream, Device<float>& fn, Device<float>& flat, Device<float>& out_a,
            Device<float>& out_b, Device<std::uint8_t>& scratch) {
  constexpr std::size_t flush_bytes = 128U << 20;  // beyond GB10's L2
  Device<std::uint8_t> flush(flush_bytes);
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  const float alpha = 1.0F, beta = 0.0F;
  auto* partial = reinterpret_cast<float*>(scratch.p);
  auto* counters = reinterpret_cast<unsigned*>(scratch.p + MIRAGE_V41_MHC_SN_COUNTER_OFFSET);
  auto run = [&](bool twin) {
    if (twin)
      check(mirage_v41_mhc_dot_sn(fn.p, flat.p, N, partial, out_b.p, counters, stream), "twin");
    else
      check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, fn.p, CUDA_R_32F, K, flat.p, CUDA_R_32F, K,
                         &beta, out_a.p, CUDA_R_32F, M, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
            "cublasGemmEx");
  };
  auto measure = [&](bool twin, bool cold, int iterations) {
    float total = 0.0F;
    for (int i = 0; i < iterations + 2; ++i) {
      if (cold) check(cudaMemsetAsync(flush.p, static_cast<int>(i & 0xff), flush_bytes, stream), "flush");
      check(cudaEventRecord(start, stream), "record");
      run(twin);
      check(cudaEventRecord(stop, stream), "record");
      check(cudaEventSynchronize(stop), "event sync");
      float ms = 0.0F;
      check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
      if (i >= 2) total += ms;  // two warm-ups
    }
    return 1000.0F * total / static_cast<float>(iterations);
  };
  for (const bool twin : {false, true}) {
    const float cold = measure(twin, true, 20), warm = measure(twin, false, 200);
    std::printf("timing %-6s: %7.1f us L2-cold (20 runs, 128 MB flush between), %7.1f us warm (200 runs)\n",
                twin ? "twin" : "cuBLAS", cold, warm);
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
}

}  // namespace

int main(int argc, char** argv) {
  bool time = true;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--no-time") == 0) time = false;
  try {
    check(cudaFree(nullptr), "context");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    cublasHandle_t blas{};
    check(cublasCreate(&blas), "cublasCreate");
    // The order was derived from cuBLAS 13.0.2.14 (the serve's libcublasLt.so.13.0.2.14, sha256
    // 62bb7cc5..); another build may pick another kernel, which the comparison below would show.
    int major = 0, minor = 0, patch = 0;
    check(cublasGetProperty(MAJOR_VERSION, &major), "cuBLAS version");
    check(cublasGetProperty(MINOR_VERSION, &minor), "cuBLAS version");
    check(cublasGetProperty(PATCH_LEVEL, &patch), "cuBLAS version");
    std::printf("cuBLAS %d.%d.%d (derived against 13.0.2)\n", major, minor, patch);
    check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH), "math mode");
    check(cublasSetAtomicsMode(blas, CUBLAS_ATOMICS_NOT_ALLOWED), "atomics");
    void* workspace{};
    check(cudaMalloc(&workspace, 4U << 20), "workspace");
    check(cublasSetStream(blas, stream), "set stream");
    check(cublasSetWorkspace(blas, workspace, 4U << 20), "set workspace");
    Device<float> fn(static_cast<std::size_t>(M) * K), flat(static_cast<std::size_t>(N) * K);
    Device<float> out_a(static_cast<std::size_t>(M) * N), out_b(static_cast<std::size_t>(M) * N);
    Device<std::uint8_t> scratch(MIRAGE_V41_MHC_SN_SCRATCH_BYTES);
    check(cudaMemset(scratch.p, 0, MIRAGE_V41_MHC_SN_SCRATCH_BYTES), "scratch");
    // Rejections leave nothing launched.
    auto* partial = reinterpret_cast<float*>(scratch.p);
    auto* counters = reinterpret_cast<unsigned*>(scratch.p + MIRAGE_V41_MHC_SN_COUNTER_OFFSET);
    int failures = 0;
    if (mirage_v41_mhc_dot_sn(fn.p, flat.p, 4, partial, out_b.p, counters, stream) != cudaErrorInvalidValue) ++failures;
    if (mirage_v41_mhc_dot_sn(fn.p, flat.p, 6, partial, out_b.p, counters, stream) != cudaErrorInvalidValue) ++failures;
    if (mirage_v41_mhc_dot_sn(fn.p + 1, flat.p, N, partial, out_b.p, counters, stream) != cudaErrorInvalidValue) ++failures;
    if (mirage_v41_mhc_dot_sn(fn.p, flat.p, N, nullptr, out_b.p, counters, stream) != cudaErrorInvalidValue) ++failures;
    if (failures != 0) std::printf("    a rejected shape was accepted\n");

    std::mt19937 rng(20261104);
    const auto cases = make_cases(rng);
    std::array<int, variant_count> variant_hits{};
    unsigned counters_left = 0;
    for (std::size_t i = 0; i < cases.size(); ++i) {
      const Outcome o = run_case(cases[i], blas, stream, fn, flat, out_a, out_b, scratch);
      const bool ok = o.model_mismatches == 0 && o.twin_mismatches == 0 && o.counters_left == 0;
      std::printf("mhc sn case %2zu %-40s: cuBLAS=model %3d/%d, twin=cuBLAS %3d/%d -> %s\n", i, cases[i].name.c_str(),
                  M * N - o.model_mismatches, M * N, M * N - o.twin_mismatches, M * N,
                  ok ? "bit-identical" : "MISMATCH");
      failures += ok ? 0 : 1;
      counters_left += o.counters_left;
      for (int v = 0; v < variant_count; ++v) variant_hits[static_cast<std::size_t>(v)] += o.variant_matches[static_cast<std::size_t>(v)] ? 1 : 0;
    }
    std::printf("orders matching cuBLAS on every case:");
    for (int v = 0; v < variant_count; ++v)
      if (variant_hits[static_cast<std::size_t>(v)] == static_cast<int>(cases.size())) std::printf(" %s", variants[v].name);
    std::printf("\norders by cases matched:");
    for (int v = 0; v < variant_count; ++v)
      std::printf(" %s %d/%zu", variants[v].name, variant_hits[static_cast<std::size_t>(v)], cases.size());
    std::printf("\ncounters %s\n", counters_left == 0 ? "left at zero" : "NOT left at zero");
    std::printf("mhc sn: %zu cases, %d failing\n", cases.size(), failures);
    if (time) timing(blas, stream, fn, flat, out_a, out_b, scratch);
    cublasDestroy(blas);
    cudaFree(workspace);
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "v41_mhc_sn_test: %s\n", error.what());
    return 1;
  }
}
