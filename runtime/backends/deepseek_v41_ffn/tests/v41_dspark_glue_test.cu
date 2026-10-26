// GPU gate of the DSpark drafter glue kernels (cuda/dspark_glue_v41.cu) and
// their nodes in the resident Plugin (src/plugin_dspark_*_v41.inc), module M3b-glue.
// The four TP4 ranks run in one process: every rank's kernel pieces execute
// on this GPU and the official collective between them is emulated on the
// host (R4 BF16 fold, rank-ordered gather), as tests/v41_tp2_local_test.cu
// does. References follow the official formulas (model.py) on the host:
//   * embedding: rows [anchor, noise x 4] of the vocab quarters, R4 fold with
//     -0 -> +0, pre_mix one-hot: bitwise;
//   * main_proj: the act_quant emulation vs mirage_v41_act_quant bitwise, the
//     FP8 GEMM (double, from the device's FP8 bytes; BF16 outputs within 1 ulp
//     plus 2^-18 of the terms' magnitude for the FP32 accumulation) and the
//     RMSNorm over the gathered quarters (within 1 ulp);
//   * router: double-precision Gate; ids exact (ascending expert id) unless the
//     cut is within 1e-4 (reported), weights within 1e-4 relative; twin-expert
//     ties, NaN / -inf biases, a short row;
//   * Markov: double-precision bias, the argmax token exact unless the margin
//     is within 1e-3 (reported), the embed row bitwise, the fail-closed -1 of
//     an invalid token, the select kernel's tie / NaN / sentinel rules;
//   * confidence: hc_pre's FP32 fold + BF16 round, the FP32 dot within 1e-4
//     relative; drafts bitwise.
// Then the Plugin: validate() on the exact node descriptors (and rejections),
// create() per rank with fake hooks, and launch() of every node through a
// record / replay emulation of the collectives (node by node, so each node's
// inputs are final), whose outputs must be rank-identical and equal to the
// direct kernel + host-collective path bit for bit. --bench adds per-launch
// timings.
#include "mirage/backends/deepseek_v41_ffn/dspark_glue_v41.h"
#include "mirage/backends/deepseek_v41_ffn/decode_gemvx_v41.h"
#include "mirage/backends/deepseek_v41_ffn/decode_twins_v41.h"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"
#include "mirage/backends/deepseek_v4_ffn/sampler.hpp"  // V2 coupled drafts: the target's sampler

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace v41 = mirage::backends::deepseek_v41_ffn;
using mirage::ResidentLaunchV1;
using mirage::ResidentNodeDescriptorV1;
using mirage::ResidentOperandDescriptorV1;
using mirage::RuntimeTensorDescriptorV1;
using mirage::ScalarType;

namespace {

constexpr int kHidden = MIRAGE_V41_DSPARK_HIDDEN, kHc = MIRAGE_V41_DSPARK_HC, kBlock = MIRAGE_V41_DSPARK_BLOCK;
constexpr int kWindow = MIRAGE_V41_DSPARK_WINDOW, kMainWidth = MIRAGE_V41_DSPARK_MAIN_WIDTH;
constexpr int kVocab = MIRAGE_V41_DSPARK_VOCAB, kPart = MIRAGE_V41_DSPARK_VOCAB_PART;
constexpr int kExperts = MIRAGE_V41_DSPARK_EXPERTS, kTopK = MIRAGE_V41_DSPARK_TOPK;
constexpr int kRank = MIRAGE_V41_DSPARK_MARKOV_RANK, kNoise = MIRAGE_V41_DSPARK_NOISE_TOKEN;
constexpr int kWorld = MIRAGE_V41_DSPARK_WORLD, kMainRows = kHidden / kWorld, kScaleColumns = kMainWidth / 32;
constexpr std::size_t kMarkovPairs = MIRAGE_V41_DSPARK_MARKOV_PAIRS_OFFSET;  // the pair slots' workspace offset

int failures = 0;
bool bench = false;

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
void expect(bool ok, const char* what, double detail = 0.0) {
  std::printf("%s %s (%g)\n", ok ? "ok  " : "FAIL", what, detail);
  if (!ok) ++failures;
}

// ---- deterministic data (identical bits on host and device) ---------------
__host__ __device__ inline std::uint64_t splitmix(std::uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
// BF16 bits: random sign and mantissa, exponent in [exp_lo, exp_lo + exp_span).
__host__ __device__ inline std::uint16_t gen_bf16(std::uint64_t seed, std::uint64_t index, int exp_lo,
                                                  int exp_span) {
  const std::uint64_t h = splitmix(seed * 0x100000001b3ULL + index);
  const unsigned sign = static_cast<unsigned>(h & 1U);
  const unsigned exponent =
      static_cast<unsigned>(exp_lo) + static_cast<unsigned>((h >> 1) % static_cast<std::uint64_t>(exp_span));
  const unsigned mantissa = static_cast<unsigned>((h >> 8) & 0x7fU);
  return static_cast<std::uint16_t>((sign << 15) | (exponent << 7) | mantissa);
}
// E4M3 code without the NaN encodings.
__host__ __device__ inline std::uint8_t gen_e4m3(std::uint64_t seed, std::uint64_t index) {
  std::uint8_t code = static_cast<std::uint8_t>(splitmix(seed * 0x100000001b3ULL + index) & 0xffU);
  if ((code & 0x7fU) == 0x7fU) code = static_cast<std::uint8_t>(code & 0xf7U);
  return code;
}
// UE8M0 byte in [127 - 5, 127 + 5].
__host__ __device__ inline std::uint8_t gen_e8m0(std::uint64_t seed, std::uint64_t index) {
  return static_cast<std::uint8_t>(122U + static_cast<unsigned>(splitmix(seed * 0x100000001b3ULL + index) % 11U));
}
__global__ void fill_bf16_kernel(std::uint16_t* out, std::size_t count, std::uint64_t seed, int exp_lo,
                                 int exp_span) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < count;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    out[i] = gen_bf16(seed, i, exp_lo, exp_span);
}
__global__ void fill_e4m3_kernel(std::uint8_t* out, std::size_t count, std::uint64_t seed) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < count;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    out[i] = gen_e4m3(seed, i);
}
__global__ void fill_e8m0_kernel(std::uint8_t* out, std::size_t count, std::uint64_t seed) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < count;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    out[i] = gen_e8m0(seed, i);
}

template <class T>
struct Device {
  T* ptr{};
  std::size_t count{};
  explicit Device(std::size_t n) : count(n) {
    check(cudaMalloc(&ptr, std::max<std::size_t>(n, 1) * sizeof(T)), "cudaMalloc");
  }
  ~Device() { cudaFree(ptr); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void upload(const std::vector<T>& values) {
    check(cudaMemcpy(ptr, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  }
  std::vector<T> download() const {
    std::vector<T> out(count);
    check(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return out;
  }
  void zero() { check(cudaMemset(ptr, 0, count * sizeof(T)), "memset"); }
};
void fill_bf16(Device<std::uint16_t>& d, std::uint64_t seed, int exp_lo, int exp_span) {
  fill_bf16_kernel<<<1024, 256>>>(d.ptr, d.count, seed, exp_lo, exp_span);
  check(cudaDeviceSynchronize(), "fill_bf16");
}
void fill_e4m3(Device<std::uint8_t>& d, std::uint64_t seed) {
  fill_e4m3_kernel<<<1024, 256>>>(d.ptr, d.count, seed);
  check(cudaDeviceSynchronize(), "fill_e4m3");
}
void fill_e8m0(Device<std::uint8_t>& d, std::uint64_t seed) {
  fill_e8m0_kernel<<<1024, 256>>>(d.ptr, d.count, seed);
  check(cudaDeviceSynchronize(), "fill_e8m0");
}
std::vector<std::uint8_t> dump(const void* ptr, std::size_t bytes) {
  std::vector<std::uint8_t> out(bytes);
  check(cudaMemcpy(out.data(), ptr, bytes, cudaMemcpyDeviceToHost), "dump");
  return out;
}

// ---- host arithmetic -------------------------------------------------------
inline float bf16f(std::uint16_t bits) {
  const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline std::uint16_t bf16(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  if (std::isnan(f)) return 0x7fc0;
  const std::uint32_t lsb = (u >> 16) & 1U;
  u += 0x7fffU + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}
inline float e8m0f(std::uint8_t b) {
  if (b == 0) return std::ldexp(1.0F, -127);
  if (b == 255) return std::numeric_limits<float>::quiet_NaN();
  return std::ldexp(1.0F, static_cast<int>(b) - 127);
}
inline float e4m3f(std::uint8_t c) {
  const int sign = c >> 7, exponent = (c >> 3) & 15, mantissa = c & 7;
  if (exponent == 15 && mantissa == 7) return std::numeric_limits<float>::quiet_NaN();
  float value;
  if (exponent == 0) value = static_cast<float>(mantissa) * std::ldexp(1.0F, -9);
  else value = (1.0F + static_cast<float>(mantissa) / 8.0F) * std::ldexp(1.0F, exponent - 7);
  return sign ? -value : value;
}
// float -> E4M3, round to nearest even, satfinite (|x| <= 448 after the clamp).
inline std::uint8_t e4m3(float x) {
  if (std::isnan(x)) return 0x7f;
  const std::uint8_t sign = std::signbit(x) ? 0x80 : 0x00;
  double a = std::fabs(static_cast<double>(x));
  if (a > 448.0) a = 448.0;
  int exponent = 0;
  long long q = 0;
  if (a < std::ldexp(1.0, -6)) {
    q = std::llrint(a * std::ldexp(1.0, 9));  // subnormal steps of 2^-9, ties to even
    if (q == 8) {
      exponent = 1;
      q = 8;
    }
  } else {
    exponent = static_cast<int>(std::floor(std::log2(a))) + 7;  // biased
    double m = a / std::ldexp(1.0, exponent - 7);
    if (m >= 2.0) {
      ++exponent;
      m /= 2.0;
    }
    if (m < 1.0) {
      --exponent;
      m *= 2.0;
    }
    q = std::llrint(m * 8.0);  // 8..16, ties to even
    if (q == 16) {
      ++exponent;
      q = 8;
    }
  }
  if (exponent > 15 || (exponent == 15 && q - 8 >= 7)) return static_cast<std::uint8_t>(sign | 0x7e);  // 448
  const unsigned mantissa = exponent == 0 ? static_cast<unsigned>(q) : static_cast<unsigned>(q - 8);
  return static_cast<std::uint8_t>(sign | (static_cast<unsigned>(exponent) << 3) | mantissa);
}
// The admitted act_quant (cuda/decode_twins_v41.cu): 32-blocks of a BF16 row.
void host_act_quant(const std::uint16_t* row, int columns, std::uint8_t* fp8, std::uint8_t* scale) {
  for (int block = 0; block < columns / 32; ++block) {
    float amax = 0.0F;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(bf16f(row[block * 32 + j])));
    // The twin's literals as the floats they round to: 1e-4 (0x38d1b717) and 1/448 (0x3b124925).
    float epsilon, inverse;
    const std::uint32_t epsilon_bits = 0x38d1b717U, inverse_bits = 0x3b124925U;
    std::memcpy(&epsilon, &epsilon_bits, 4);
    std::memcpy(&inverse, &inverse_bits, 4);
    std::uint32_t bits;
    const volatile float v = std::max(amax, epsilon) * inverse;
    const float value = v;
    std::memcpy(&bits, &value, 4);
    const int biased =
        static_cast<int>(((bits >> 23) & 255U) - 127U + ((bits & 0x7fffffU) != 0U ? 1U : 0U)) + 127;
    const float s = std::ldexp(1.0F, biased - 127);
    scale[block] = static_cast<std::uint8_t>(biased);
    for (int j = 0; j < 32; ++j) {
      const float q = std::min(std::max(bf16f(row[block * 32 + j]) / s, -448.0F), 448.0F);
      fp8[block * 32 + j] = e4m3(q);
    }
  }
}
// BF16 sum as the device rounds it (FP32 add, round to nearest even).
inline std::uint16_t bf16_sum(std::uint16_t a, std::uint16_t b) { return bf16(bf16f(a) + bf16f(b)); }
// |a - b| in units of b's BF16 ulp.
double bf16_ulps(std::uint16_t a, std::uint16_t b) {
  const float fa = bf16f(a), fb = bf16f(b);
  if (fa == fb) return 0.0;
  if (std::isnan(fa) || std::isnan(fb)) return 1e9;
  int exponent;
  std::frexp(fb == 0.0F ? fa : fb, &exponent);
  const double ulp = std::ldexp(1.0, exponent - 8);
  return std::fabs(static_cast<double>(fa) - fb) / ulp;
}

struct Timer {
  cudaEvent_t begin{}, end{};
  Timer() {
    check(cudaEventCreate(&begin), "event");
    check(cudaEventCreate(&end), "event");
  }
  ~Timer() {
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
  }
  double us(const std::function<void()>& f, int repeats = 20) {
    f();
    check(cudaDeviceSynchronize(), "warm");
    check(cudaEventRecord(begin), "record");
    for (int i = 0; i < repeats; ++i) f();
    check(cudaEventRecord(end), "record");
    check(cudaEventSynchronize(end), "sync");
    float ms{};
    check(cudaEventElapsedTime(&ms, begin, end), "elapsed");
    return ms * 1000.0 / repeats;
  }
};

// ---- embedding ---------------------------------------------------------------
// Rank r's quarter is gen_bf16(1000 + r, row * 5120 + d, 119, 8) with -0 planted
// on the stripe d % 97 == 3 of the rows a step reads (the hash never yields 0).
std::uint16_t embed_value(int owner, long long local, int d) {
  return d % 97 == 3 ? static_cast<std::uint16_t>(0x8000)
                     : gen_bf16(1000 + owner, static_cast<std::uint64_t>(local) * kHidden + d, 119, 8);
}
void plant_row(Device<std::uint16_t>& quarter, int owner, long long local) {
  std::vector<std::uint16_t> row(kHidden);
  for (int d = 0; d < kHidden; ++d) row[d] = embed_value(owner, local, d);
  check(cudaMemcpy(quarter.ptr + local * kHidden, row.data(), row.size() * 2, cudaMemcpyHostToDevice), "plant");
}
void embedding_test() {
  std::printf("-- embedding\n");
  Device<std::uint16_t> quarter(static_cast<std::size_t>(kPart) * kHidden);
  Device<long long> anchor(1);
  Device<std::uint16_t> hidden(static_cast<std::size_t>(kBlock) * kHc * kHidden);
  Device<float> pre(static_cast<std::size_t>(kBlock) * kHc);
  const std::array<long long, 4> anchors{17, kPart + 5, 2LL * kPart + 32319, 3LL * kPart + 4096};
  Timer timer;
  bool timed = false;
  for (const long long token : anchors) {
    anchor.upload({token});
    std::vector<std::vector<std::uint16_t>> parts;
    bool pre_ok = true;
    for (int r = 0; r < kWorld; ++r) {
      fill_bf16(quarter, 1000 + r, 119, 8);
      if (token / kPart == r) plant_row(quarter, r, token % kPart);
      if (kNoise / kPart == r) plant_row(quarter, r, kNoise % kPart);
      hidden.zero();
      pre.zero();
      check(mirage_v41_dspark_embedding(anchor.ptr, kNoise, quarter.ptr, static_cast<long long>(r) * kPart, kPart,
                                        hidden.ptr, pre.ptr, kBlock, nullptr),
            "embedding launch");
      check(cudaDeviceSynchronize(), "embedding");
      parts.push_back(hidden.download());
      const auto pre_values = pre.download();
      for (int row = 0; row < kBlock; ++row)
        for (int c = 0; c < kHc; ++c) pre_ok = pre_ok && pre_values[row * kHc + c] == (c == 0 ? 1.0F : 0.0F);
      if (bench && !timed) {
        timed = true;
        const double us = timer.us([&] {
          check(mirage_v41_dspark_embedding(anchor.ptr, kNoise, quarter.ptr, 0, kPart, hidden.ptr, pre.ptr, kBlock,
                                            nullptr),
                "embedding bench");
        });
        std::printf("time embedding kernel: %.1f us\n", us);
      }
    }
    // Host reference: rows [anchor, noise x 4], each from its owner's quarter, -0 -> +0.
    std::size_t mismatches = 0, negative_zero = 0;
    for (int row = 0; row < kBlock; ++row) {
      const long long id = row == 0 ? token : kNoise;
      const int owner = static_cast<int>(id / kPart);
      for (int c = 0; c < kHc; ++c)
        for (int d = 0; d < kHidden; ++d) {
          const std::uint16_t value = embed_value(owner, id % kPart, d);
          const std::size_t index = (static_cast<std::size_t>(row) * kHc + c) * kHidden + d;
          std::uint16_t fold = parts[0][index];  // rank-ordered R4 fold (one non-zero part)
          for (int r = 1; r < kWorld; ++r) fold = bf16_sum(fold, parts[r][index]);
          const std::uint16_t official = value == 0x8000 ? 0 : value;
          negative_zero += value == 0x8000;
          mismatches += fold != official;
        }
    }
    expect(mismatches == 0 && negative_zero != 0 && pre_ok, "embedding quarters + R4 fold == official rows",
           static_cast<double>(mismatches));
  }
}

// ---- main_proj -----------------------------------------------------------------
void main_proj_test(int rows) {
  std::printf("-- main_proj E=%d\n", rows);
  // Inputs: BF16 with exponents 2^-4..2^3 plus outliers at 2^8 and zeros on stripes.
  std::vector<std::uint16_t> input(static_cast<std::size_t>(kWindow) * kMainWidth);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = gen_bf16(77, i, 123, 8);
    if (i % 1009 == 7) input[i] = gen_bf16(78, i, 135, 1);
    if (i % 2003 == 11) input[i] = 0;
  }
  Device<std::uint16_t> d_input(input.size());
  d_input.upload(input);
  Device<std::uint8_t> d_fp8(static_cast<std::size_t>(kWindow) * kMainWidth);
  Device<std::uint8_t> d_scale(static_cast<std::size_t>(kWindow) * kScaleColumns);
  check(mirage_v41_act_quant(d_input.ptr, d_fp8.ptr, d_scale.ptr, rows, kMainWidth, nullptr), "act_quant");
  check(cudaDeviceSynchronize(), "act_quant sync");
  const auto fp8 = d_fp8.download();
  const auto scale = d_scale.download();
  {
    std::vector<std::uint8_t> host_fp8(static_cast<std::size_t>(rows) * kMainWidth),
        host_scale(static_cast<std::size_t>(rows) * kScaleColumns);
    for (int e = 0; e < rows; ++e)
      host_act_quant(input.data() + static_cast<std::size_t>(e) * kMainWidth, kMainWidth,
                     host_fp8.data() + static_cast<std::size_t>(e) * kMainWidth,
                     host_scale.data() + static_cast<std::size_t>(e) * kScaleColumns);
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < host_fp8.size(); ++i) mismatches += host_fp8[i] != fp8[i];
    for (std::size_t i = 0; i < host_scale.size(); ++i) mismatches += host_scale[i] != scale[i];
    expect(mismatches == 0, "host act_quant emulation == mirage_v41_act_quant", static_cast<double>(mismatches));
  }
  // Activation values and scales as floats (from the device's bytes).
  std::vector<float> x_values(static_cast<std::size_t>(rows) * kMainWidth), x_scales(static_cast<std::size_t>(rows) * kScaleColumns);
  for (std::size_t i = 0; i < x_values.size(); ++i) x_values[i] = e4m3f(fp8[i]);
  for (std::size_t i = 0; i < x_scales.size(); ++i) x_scales[i] = e8m0f(scale[i]);
  Device<std::uint8_t> d_w(static_cast<std::size_t>(kMainRows) * kMainWidth);
  Device<std::uint8_t> d_ws(static_cast<std::size_t>(kMainRows / 32) * kScaleColumns);
  Device<std::uint16_t> d_quarter(static_cast<std::size_t>(rows) * kMainRows);
  std::vector<std::uint16_t> gathered(static_cast<std::size_t>(kWorld) * rows * kMainRows);
  double max_ulps = 0.0;
  std::size_t over = 0, checked = 0;
  const int n_stride = rows > 16 ? 7 : 1;  // the E = 128 reference samples output rows
  Timer timer;
  for (int r = 0; r < kWorld; ++r) {
    fill_e4m3(d_w, 500 + r);
    fill_e8m0(d_ws, 600 + r);
    check(mirage_v41_dspark_main_proj_rows(d_fp8.ptr, d_scale.ptr, d_w.ptr, d_ws.ptr, d_quarter.ptr, rows, nullptr),
          "main_proj launch");
    check(cudaDeviceSynchronize(), "main_proj");
    const auto quarter = d_quarter.download();
    std::copy(quarter.begin(), quarter.end(), gathered.begin() + static_cast<std::ptrdiff_t>(r) * rows * kMainRows);
    std::vector<float> w_values(static_cast<std::size_t>(kMainWidth)), w_scales(kScaleColumns);
    for (int n = 0; n < kMainRows; n += n_stride) {
      for (int k = 0; k < kMainWidth; ++k)
        w_values[k] = e4m3f(gen_e4m3(500 + r, static_cast<std::uint64_t>(n) * kMainWidth + k));
      for (int kb = 0; kb < kScaleColumns; ++kb)
        w_scales[kb] = e8m0f(gen_e8m0(600 + r, static_cast<std::uint64_t>(n / 32) * kScaleColumns + kb));
      for (int e = 0; e < rows; ++e) {
        const float* xr = x_values.data() + static_cast<std::size_t>(e) * kMainWidth;
        const float* xs = x_scales.data() + static_cast<std::size_t>(e) * kScaleColumns;
        double acc = 0.0, magnitude = 0.0;
        for (int kb = 0; kb < kScaleColumns; ++kb) {
          double dot = 0.0, absolute = 0.0;
          for (int j = 0; j < 32; ++j) {
            const double term = static_cast<double>(xr[kb * 32 + j]) * w_values[kb * 32 + j];
            dot += term;
            absolute += std::fabs(term);
          }
          acc += static_cast<double>(w_scales[kb]) * xs[kb] * dot;
          magnitude += static_cast<double>(w_scales[kb]) * xs[kb] * absolute;
        }
        const std::uint16_t expected = bf16(static_cast<float>(acc));
        const std::uint16_t got = quarter[static_cast<std::size_t>(e) * kMainRows + n];
        const double ulps = bf16_ulps(got, expected);
        max_ulps = std::max(max_ulps, ulps);
        // One BF16 rounding step plus the FP32 accumulation of ~500 terms (2^-18 of their magnitude).
        int exponent;
        std::frexp(bf16f(expected) == 0.0F ? bf16f(got) : bf16f(expected), &exponent);
        const double bound = std::ldexp(1.0, exponent - 8) + std::ldexp(magnitude, -18);
        over += std::fabs(static_cast<double>(bf16f(got)) - bf16f(expected)) > bound;
        ++checked;
      }
    }
    if (r == 0 && bench) {
      const double us = timer.us(
          [&] {
            check(mirage_v41_dspark_main_proj_rows(d_fp8.ptr, d_scale.ptr, d_w.ptr, d_ws.ptr, d_quarter.ptr, rows, nullptr),
                  "main_proj bench");
          },
          10);
      std::printf("time main_proj_rows E=%d: %.1f us (%.0f GB/s of weights)\n", rows, us,
                  static_cast<double>(kMainRows) * kMainWidth / us / 1e3);
    }
  }
  std::printf("main_proj: %zu outputs checked (row stride %d), max %.3g BF16 ulps\n", checked, n_stride, max_ulps);
  expect(over == 0, "main_proj quarters within 1 BF16 ulp + FP32 accumulation of the double reference",
         static_cast<double>(over));
  // main_norm over the gathered quarters (rank-major layout).
  Device<std::uint16_t> d_gathered(gathered.size());
  d_gathered.upload(gathered);
  Device<std::uint16_t> d_norm(kHidden);
  fill_bf16(d_norm, 700, 125, 4);  // weights 2^-2..2^1
  Device<std::uint16_t> d_main_x(static_cast<std::size_t>(kWindow) * kHidden);
  check(cudaMemset(d_main_x.ptr, 0xff, d_main_x.count * 2), "poison");
  check(mirage_v41_dspark_main_norm_gathered(d_gathered.ptr, d_norm.ptr, d_main_x.ptr, rows, nullptr), "norm launch");
  check(cudaDeviceSynchronize(), "norm");
  const auto main_x = d_main_x.download();
  double norm_ulps = 0.0;
  std::size_t norm_over = 0, untouched = 0;
  for (int e = 0; e < rows; ++e) {
    double sum = 0.0;
    std::vector<float> y(kHidden);
    for (int c = 0; c < kHidden; ++c) {
      y[c] = bf16f(gathered[(static_cast<std::size_t>(c / kMainRows) * rows + e) * kMainRows + c % kMainRows]);
      sum += static_cast<double>(y[c]) * y[c];
    }
    const double scale_value = 1.0 / std::sqrt(sum / kHidden + 1e-20);
    for (int c = 0; c < kHidden; ++c) {
      const double w = bf16f(gen_bf16(700, static_cast<std::uint64_t>(c), 125, 4));
      const std::uint16_t expected = bf16(static_cast<float>(w * (y[c] * scale_value)));
      const double ulps = bf16_ulps(main_x[static_cast<std::size_t>(e) * kHidden + c], expected);
      norm_ulps = std::max(norm_ulps, ulps);
      norm_over += ulps > 1.0;
    }
  }
  for (std::size_t i = static_cast<std::size_t>(rows) * kHidden; i < main_x.size(); ++i) untouched += main_x[i] == 0xffff;
  expect(norm_over == 0, "main_norm over the gathered quarters within 1 BF16 ulp", norm_ulps);
  expect(untouched == main_x.size() - static_cast<std::size_t>(rows) * kHidden, "main_norm leaves rows >= E alone");
  if (bench) {
    const double us = timer.us([&] {
      check(mirage_v41_dspark_main_norm_gathered(d_gathered.ptr, d_norm.ptr, d_main_x.ptr, rows, nullptr), "norm bench");
    });
    const double quant_us = timer.us([&] {
      check(mirage_v41_act_quant(d_input.ptr, d_fp8.ptr, d_scale.ptr, rows, kMainWidth, nullptr), "quant bench");
    });
    std::printf("time main_norm E=%d: %.1f us; act_quant E=%d: %.1f us\n", rows, us, rows, quant_us);
  }
}

// ---- router --------------------------------------------------------------------
void router_test() {
  std::printf("-- router top-3\n");
  constexpr int rows = 64;
  std::vector<std::uint16_t> x(static_cast<std::size_t>(rows) * kHidden), gate(static_cast<std::size_t>(kExperts) * kHidden);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = gen_bf16(31, i, 124, 6);
  for (std::size_t i = 0; i < gate.size(); ++i) gate[i] = gen_bf16(32, i, 118, 6);
  // Twin experts 40 and 41 (identical rows and biases): an exact selection tie.
  std::copy(gate.begin() + 40 * kHidden, gate.begin() + 41 * kHidden, gate.begin() + 41 * kHidden);
  std::vector<float> bias(kExperts);
  for (int e = 0; e < kExperts; ++e)
    bias[e] = static_cast<float>(static_cast<double>(splitmix(33 + static_cast<std::uint64_t>(e)) % 2001) / 1000.0 - 1.0);
  bias[7] = std::numeric_limits<float>::quiet_NaN();  // never selected
  bias[9] = -std::numeric_limits<float>::infinity();  // selected only when nothing else is left
  bias[40] = bias[41] = 10.0F;                          // the twins lead every row
  Device<std::uint16_t> d_x(x.size()), d_gate(gate.size());
  d_x.upload(x);
  d_gate.upload(gate);
  Device<float> d_bias(kExperts);
  d_bias.upload(bias);
  Device<int> d_ids(static_cast<std::size_t>(rows) * kTopK);
  Device<float> d_weights(static_cast<std::size_t>(rows) * kTopK);
  check(mirage_v41_dspark_router_top3(d_x.ptr, d_gate.ptr, d_bias.ptr, d_ids.ptr, d_weights.ptr, rows, nullptr), "router");
  check(cudaDeviceSynchronize(), "router sync");
  const auto ids = d_ids.download();
  const auto weights = d_weights.download();
  std::size_t id_mismatches = 0, near_ties = 0, weight_over = 0, nan_selected = 0, unsorted = 0, twin_rows = 0;
  double max_rel = 0.0;
  for (int row = 0; row < rows; ++row) {
    std::vector<double> score(kExperts), selection(kExperts);
    for (int e = 0; e < kExperts; ++e) {
      double logit = 0.0;
      for (int k = 0; k < kHidden; ++k)
        logit += static_cast<double>(bf16f(x[static_cast<std::size_t>(row) * kHidden + k])) *
                 bf16f(gate[static_cast<std::size_t>(e) * kHidden + k]);
      score[e] = std::sqrt(std::log1p(std::exp(logit)));
      selection[e] = score[e] + bias[e];
    }
    std::vector<int> order;
    for (int e = 0; e < kExperts; ++e)
      if (!std::isnan(selection[e])) order.push_back(e);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return selection[a] > selection[b]; });
    std::vector<int> expected(order.begin(), order.begin() + kTopK);
    std::sort(expected.begin(), expected.end());
    const bool ambiguous = std::fabs(selection[order[kTopK - 1]] - selection[order[kTopK]]) < 1e-4;
    std::array<int, kTopK> got{ids[row * kTopK], ids[row * kTopK + 1], ids[row * kTopK + 2]};
    for (int s = 0; s + 1 < kTopK; ++s) unsorted += got[s] >= got[s + 1];
    for (int s = 0; s < kTopK; ++s) nan_selected += got[s] == 7;
    bool same_set = true;
    for (int s = 0; s < kTopK; ++s) same_set = same_set && got[s] == expected[s];
    if (!same_set) {
      if (ambiguous) ++near_ties;
      else ++id_mismatches;
    } else {
      double total = 0.0;
      for (int s = 0; s < kTopK; ++s) total += score[got[s]];
      for (int s = 0; s < kTopK; ++s) {
        const double w = score[got[s]] / (total + 1e-20) * 1.5;
        const double rel = std::fabs(weights[row * kTopK + s] - w) / std::max(w, 1e-30);
        max_rel = std::max(max_rel, rel);
        weight_over += rel > 1e-4;
      }
    }
    // Both twins selected (the third id may sort before, between or after them).
    twin_rows += std::count(got.begin(), got.end(), 40) == 1 && std::count(got.begin(), got.end(), 41) == 1;
  }
  expect(id_mismatches == 0, "router top-3 ids == double Gate (ascending expert id)", static_cast<double>(id_mismatches));
  expect(unsorted == 0 && nan_selected == 0, "router ids ascending, NaN bias never selected");
  expect(weight_over == 0, "router weights within 1e-4 relative", max_rel);
  expect(twin_rows == rows, "twin experts (exact tie) both selected, ascending", static_cast<double>(twin_rows));
  std::printf("router: rows=%d near_ties=%zu\n", rows, near_ties);
  {
    // FNV-1a of the ids and weights bytes: equal across MIRAGE_V41_DSPARK_ROUTER_WIDE=0 / 1
    // runs (M11: the CTA width changes no expert's arithmetic).
    std::uint64_t digest = 0xcbf29ce484222325ULL;
    const auto mix = [&](const void* data, std::size_t bytes) {
      for (std::size_t i = 0; i < bytes; ++i) digest = (digest ^ static_cast<const std::uint8_t*>(data)[i]) * 0x100000001b3ULL;
    };
    mix(ids.data(), ids.size() * sizeof(int));
    mix(weights.data(), weights.size() * sizeof(float));
    std::printf("router digest %016llx\n", static_cast<unsigned long long>(digest));
  }
  // A row with fewer than three eligible experts: NaN everywhere but two -> a -1 slot.
  std::vector<float> nan_bias(kExperts, std::numeric_limits<float>::quiet_NaN());
  nan_bias[100] = 0.0F;
  nan_bias[3] = 0.0F;
  d_bias.upload(nan_bias);
  check(mirage_v41_dspark_router_top3(d_x.ptr, d_gate.ptr, d_bias.ptr, d_ids.ptr, d_weights.ptr, 1, nullptr), "router nan");
  check(cudaDeviceSynchronize(), "router nan sync");
  const auto nan_ids = d_ids.download();
  const auto nan_weights = d_weights.download();
  expect(nan_ids[0] == 3 && nan_ids[1] == 100 && nan_ids[2] == -1 && nan_weights[2] == 0.0F,
         "router short row: -1 id and 0 weight for the missing slot");
  if (bench) {
    Timer timer;
    const double us = timer.us([&] {
      check(mirage_v41_dspark_router_top3(d_x.ptr, d_gate.ptr, d_bias.ptr, d_ids.ptr, d_weights.ptr, kBlock, nullptr),
            "router bench");
    });
    std::printf("time router rows=5: %.1f us\n", us);
  }
}

// ---- Markov ---------------------------------------------------------------------
struct Pair {
  float value;
  std::int32_t index;
};
void markov_test() {
  std::printf("-- markov step\n");
  std::vector<float> logits(static_cast<std::size_t>(kBlock) * kVocab);
  for (std::size_t i = 0; i < logits.size(); ++i) {
    // FP32 magnitudes 2^0..2^4 with random sign; sparse spikes at 2^5..2^9.
    const std::uint64_t h = splitmix(90 + i);
    const std::uint32_t exponent = 127U + static_cast<std::uint32_t>(h % 5U) + ((h >> 40) % 2048U == 0U ? 5U : 0U);
    const std::uint32_t bits =
        ((h >> 3) & 0x80000000U) | (exponent << 23) | static_cast<std::uint32_t>((h >> 8) & 0x7fffffU);
    std::memcpy(&logits[i], &bits, 4);
  }
  Device<float> d_logits(logits.size());
  d_logits.upload(logits);
  Device<std::uint16_t> d_embed(static_cast<std::size_t>(kVocab) * kRank);
  fill_bf16(d_embed, 200, 120, 7);  // 2^-7..2^-1
  std::array<std::unique_ptr<Device<std::uint16_t>>, kWorld> heads;
  for (int r = 0; r < kWorld; ++r) {
    heads[r] = std::make_unique<Device<std::uint16_t>>(static_cast<std::size_t>(kPart) * kRank);
    fill_bf16(*heads[r], 300 + r, 120, 7);
  }
  Device<long long> d_token(1), d_next(1);
  Device<std::uint16_t> d_embed_out(kRank);
  Device<std::uint8_t> d_workspace(MIRAGE_V41_DSPARK_MARKOV_WORKSPACE_BYTES);
  Device<Pair> d_pairs(kWorld);
  Timer timer;
  long long token = 4242;
  std::size_t near = 0, wrong = 0, embed_mismatch = 0;
  for (int step = 0; step < kBlock; ++step) {
    d_token.upload({token});
    std::vector<Pair> pairs(kWorld);
    for (int r = 0; r < kWorld; ++r) {
      check(mirage_v41_dspark_markov_local(d_logits.ptr + static_cast<std::size_t>(step) * kVocab, d_token.ptr, d_embed.ptr,
                                           heads[r]->ptr, static_cast<long long>(r) * kPart, d_embed_out.ptr,
                                           d_workspace.ptr, d_workspace.ptr + kMarkovPairs, nullptr),
            "markov local");
      check(cudaDeviceSynchronize(), "markov local sync");
      check(cudaMemcpy(&pairs[r], d_workspace.ptr + kMarkovPairs, sizeof(Pair), cudaMemcpyDeviceToHost), "pair");
      if (step == 0 && r == 0 && bench) {
        const double us = timer.us([&] {
          check(mirage_v41_dspark_markov_local(d_logits.ptr, d_token.ptr, d_embed.ptr, heads[0]->ptr, 0, d_embed_out.ptr,
                                               d_workspace.ptr, d_workspace.ptr + kMarkovPairs, nullptr),
                "markov bench");
        });
        std::printf("time markov_local (GEMV + argmax, one rank): %.1f us (%.0f GB/s of head)\n", us,
                    static_cast<double>(kPart) * kRank * 2 / us / 1e3);
      }
    }
    const auto embed_out = d_embed_out.download();
    for (int j = 0; j < kRank; ++j)
      embed_mismatch += embed_out[j] != gen_bf16(200, static_cast<std::uint64_t>(token) * kRank + j, 120, 7);
    d_pairs.upload(pairs);
    check(mirage_v41_dspark_markov_select(d_pairs.ptr, kWorld, d_next.ptr, nullptr), "select");
    check(cudaDeviceSynchronize(), "select sync");
    const long long next = d_next.download()[0];
    // Reference: bias in double, the candidate as the device adds it.
    std::vector<float> emb(kRank);
    for (int j = 0; j < kRank; ++j) emb[j] = bf16f(gen_bf16(200, static_cast<std::uint64_t>(token) * kRank + j, 120, 7));
    double best = -std::numeric_limits<double>::infinity(), second = best;
    long long best_index = -1;
    std::vector<double> candidates(kVocab);
    for (int v = 0; v < kVocab; ++v) {
      const int r = v / kPart, local = v % kPart;
      double bias = 0.0;
      for (int j = 0; j < kRank; ++j)
        bias += static_cast<double>(emb[j]) * bf16f(gen_bf16(300 + r, static_cast<std::uint64_t>(local) * kRank + j, 120, 7));
      const double candidate = static_cast<double>(logits[static_cast<std::size_t>(step) * kVocab + v]) + bias;
      candidates[v] = candidate;
      if (candidate > best) {
        second = best;
        best = candidate;
        best_index = v;
      } else if (candidate > second) {
        second = candidate;
      }
    }
    if (next != best_index) {
      if (next >= 0 && next < kVocab && candidates[next] >= best - 1e-3) ++near;
      else ++wrong;
    }
    std::printf("markov step %d: token %lld -> %lld (reference %lld, margin %.3g)\n", step, token, next, best_index,
                best - second);
    token = next;
  }
  expect(wrong == 0, "markov argmax == double reference (near ties reported)", static_cast<double>(near));
  expect(embed_mismatch == 0, "markov embed row bitwise", static_cast<double>(embed_mismatch));
  // Invalid token: (-inf, INT_MAX) partial, zero embed, -1 after the select.
  d_token.upload({-5LL});
  check(mirage_v41_dspark_markov_local(d_logits.ptr, d_token.ptr, d_embed.ptr, heads[0]->ptr, 0, d_embed_out.ptr,
                                       d_workspace.ptr, d_workspace.ptr + kMarkovPairs, nullptr),
        "markov invalid");
  check(cudaDeviceSynchronize(), "markov invalid sync");
  Pair invalid{};
  check(cudaMemcpy(&invalid, d_workspace.ptr + kMarkovPairs, sizeof(Pair), cudaMemcpyDeviceToHost), "pair");
  const auto zero_embed = d_embed_out.download();
  const bool zero = std::all_of(zero_embed.begin(), zero_embed.end(), [](std::uint16_t v) { return v == 0; });
  d_pairs.upload({invalid, invalid, invalid, invalid});
  check(mirage_v41_dspark_markov_select(d_pairs.ptr, kWorld, d_next.ptr, nullptr), "select invalid");
  check(cudaDeviceSynchronize(), "select invalid sync");
  expect(std::isinf(invalid.value) && invalid.value < 0 && invalid.index == INT_MAX && zero && d_next.download()[0] == -1,
         "markov invalid token -> (-inf, INT_MAX), zero embed, token -1");
  // Select rules: ties -> lowest index; NaN never wins; -inf beats the sentinel.
  d_pairs.upload({Pair{1.5F, 90000}, Pair{1.5F, 40000}, Pair{std::numeric_limits<float>::quiet_NaN(), 5}, Pair{1.0F, 1}});
  check(mirage_v41_dspark_markov_select(d_pairs.ptr, kWorld, d_next.ptr, nullptr), "select ties");
  check(cudaDeviceSynchronize(), "select ties sync");
  const long long tie = d_next.download()[0];
  d_pairs.upload({Pair{-std::numeric_limits<float>::infinity(), 70000}, invalid, invalid, invalid});
  check(mirage_v41_dspark_markov_select(d_pairs.ptr, kWorld, d_next.ptr, nullptr), "select -inf");
  check(cudaDeviceSynchronize(), "select -inf sync");
  expect(tie == 40000 && d_next.download()[0] == 70000, "markov select: ties lowest index, NaN skipped, -inf valid");
}

// ---- confidence -------------------------------------------------------------------
void confidence_test() {
  std::printf("-- confidence\n");
  std::vector<std::uint16_t> hidden(static_cast<std::size_t>(kBlock) * kHc * kHidden), proj(kHidden + kRank);
  for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = gen_bf16(400, i, 122, 8);
  for (std::size_t i = 0; i < proj.size(); ++i) proj[i] = gen_bf16(401, i, 116, 8);
  std::vector<float> pre(static_cast<std::size_t>(kBlock) * kHc);
  for (std::size_t i = 0; i < pre.size(); ++i)
    pre[i] = static_cast<float>(static_cast<double>(splitmix(402 + i) % 4001) / 2000.0 - 1.0);
  std::array<std::vector<std::uint16_t>, kBlock> embeds;
  std::array<std::unique_ptr<Device<std::uint16_t>>, kBlock> d_embeds;
  std::array<std::unique_ptr<Device<long long>>, kBlock> d_tokens;
  const std::array<long long, kBlock> tokens{11, 22, 33, 44, 55};
  MirageV41DsparkConfidenceInputs inputs{};
  for (int i = 0; i < kBlock; ++i) {
    embeds[i].resize(kRank);
    for (int j = 0; j < kRank; ++j) embeds[i][j] = gen_bf16(410 + static_cast<std::uint64_t>(i), j, 120, 7);
    d_embeds[i] = std::make_unique<Device<std::uint16_t>>(kRank);
    d_embeds[i]->upload(embeds[i]);
    d_tokens[i] = std::make_unique<Device<long long>>(1);
    d_tokens[i]->upload({tokens[i]});
    inputs.embed_bf16[i] = d_embeds[i]->ptr;
    inputs.token[i] = d_tokens[i]->ptr;
  }
  Device<std::uint16_t> d_hidden(hidden.size()), d_proj(proj.size());
  d_hidden.upload(hidden);
  d_proj.upload(proj);
  Device<float> d_pre(pre.size()), d_confidence(kBlock);
  d_pre.upload(pre);
  Device<long long> d_drafts(kBlock);
  check(mirage_v41_dspark_confidence(d_hidden.ptr, d_pre.ptr, &inputs, d_proj.ptr, d_drafts.ptr, d_confidence.ptr, nullptr),
        "confidence");
  check(cudaDeviceSynchronize(), "confidence sync");
  const auto confidence = d_confidence.download();
  const auto drafts = d_drafts.download();
  double max_rel = 0.0;
  bool drafts_ok = true;
  for (int i = 0; i < kBlock; ++i) {
    double acc = 0.0;
    for (int d = 0; d < kHidden; ++d) {
      float sum = 0.0F;
      for (int c = 0; c < kHc; ++c) {
        // The glue's sequential FP32 fold (volatile stops the host from contracting into FMAs).
        const volatile float product = pre[i * kHc + c] * bf16f(hidden[(static_cast<std::size_t>(i) * kHc + c) * kHidden + d]);
        const volatile float next = sum + product;
        sum = next;
      }
      acc += static_cast<double>(bf16f(proj[d])) * bf16f(bf16(sum));
    }
    for (int j = 0; j < kRank; ++j) acc += static_cast<double>(bf16f(proj[kHidden + j])) * bf16f(embeds[i][j]);
    const double rel = std::fabs(confidence[i] - acc) / std::max(std::fabs(acc), 1e-3);
    max_rel = std::max(max_rel, rel);
    drafts_ok = drafts_ok && drafts[i] == tokens[i];
  }
  expect(max_rel <= 1e-4, "confidence within 1e-4 relative of the double reference", max_rel);
  expect(drafts_ok, "drafts == the five Markov tokens");
  if (bench) {
    Timer timer;
    const double us = timer.us([&] {
      check(mirage_v41_dspark_confidence(d_hidden.ptr, d_pre.ptr, &inputs, d_proj.ptr, d_drafts.ptr, d_confidence.ptr, nullptr),
            "confidence bench");
    });
    std::printf("time confidence: %.1f us\n", us);
  }
}

// ---- Plugin: descriptors, validate, create, launch through fake hooks --------------
RuntimeTensorDescriptorV1 tensor(const char* id, ScalarType dtype, std::vector<std::int64_t> shape) {
  RuntimeTensorDescriptorV1 t{};
  t.buffer_id = id;
  t.dtype = dtype;
  t.rank = static_cast<std::uint32_t>(shape.size());
  std::size_t bytes = dtype == ScalarType::fp32 || dtype == ScalarType::int32 ? 4
                      : dtype == ScalarType::bf16                              ? 2
                      : dtype == ScalarType::int64                             ? 8
                                                                               : 1;
  std::int64_t stride = 1;
  for (std::size_t i = shape.size(); i-- > 0;) {
    t.shape[i] = shape[i];
    t.element_strides[i] = stride;
    stride *= shape[i];
    bytes *= static_cast<std::size_t>(shape[i]);
  }
  t.bytes = bytes;
  return t;
}
ResidentOperandDescriptorV1 operand(const char* id, ScalarType dtype, std::vector<std::int64_t> shape) {
  const auto t = tensor(id, dtype, std::move(shape));
  ResidentOperandDescriptorV1 o{};
  o.view_id = id;
  o.offset = 0;
  o.bytes = t.bytes;
  o.dtype = t.dtype;
  o.rank = t.rank;
  std::copy(t.shape, t.shape + 4, o.shape);
  std::copy(t.element_strides, t.element_strides + 4, o.element_strides);
  return o;
}
struct NodeHolder {
  std::vector<std::string> names;
  std::vector<RuntimeTensorDescriptorV1> inputs, outputs;
  std::vector<ResidentOperandDescriptorV1> operands;
  std::string operation, kernel;
  ResidentNodeDescriptorV1 descriptor{};
  NodeHolder() { names.reserve(32); }
  const char* name(std::string value) {
    names.push_back(std::move(value));
    return names.back().c_str();
  }
  void finish(std::size_t workspace) {
    descriptor = ResidentNodeDescriptorV1{operation.c_str(), kernel.c_str(), "sm_121", workspace, 256,
                                          inputs.data(), inputs.size(), outputs.data(), outputs.size(), nullptr, 0,
                                          operands.data(), operands.size()};
  }
};
using Nodes = std::vector<std::unique_ptr<NodeHolder>>;
// The node descriptors of rank r, exactly as kernel_contracts() lists them:
// window.main_proj, embedding, layer.40.router, markov.0..4, finish.
Nodes plan_nodes(int rank) {
  Nodes nodes;
  const std::string suffix = ".rank" + std::to_string(rank);
  auto add = [&](std::string operation, const char* kernel) -> NodeHolder& {
    nodes.push_back(std::make_unique<NodeHolder>());
    nodes.back()->operation = std::move(operation);
    nodes.back()->kernel = kernel;
    return *nodes.back();
  };
  {
    auto& n = add("window.main_proj", MIRAGE_V41_DSPARK_MAIN_PROJ_KERNEL_ID);
    n.inputs = {tensor("input.main_hidden", ScalarType::bf16, {kWindow, kMainWidth})};
    n.outputs = {tensor("activation.window.main_x", ScalarType::bf16, {kWindow, kHidden})};
    n.operands = {operand(n.name("resident.mtp.0.main_proj.weight" + suffix), ScalarType::fp8_e4m3, {kMainRows, kMainWidth}),
                  operand(n.name("resident.mtp.0.main_proj.scale" + suffix), ScalarType::uint8, {kMainRows / 32, kScaleColumns}),
                  operand("resident.mtp.0.main_norm.weight", ScalarType::bf16, {kHidden})};
    n.finish(MIRAGE_V41_DSPARK_MAIN_PROJ_WORKSPACE_BYTES);
  }
  {
    auto& n = add("embedding", MIRAGE_V41_DSPARK_EMBEDDING_KERNEL_ID);
    n.inputs = {tensor("input.anchor_token", ScalarType::int64, {1})};
    n.outputs = {tensor("activation.embedding", ScalarType::bf16, {kBlock, kHc, kHidden}),
                 tensor("activation.pre_mix.initial", ScalarType::fp32, {kBlock, kHc})};
    n.operands = {operand(n.name("resident.embed.weight" + suffix), ScalarType::bf16, {kPart, kHidden})};
    n.finish(MIRAGE_V41_DSPARK_EMBEDDING_WORKSPACE_BYTES);
  }
  {
    auto& n = add("layer.40.router", MIRAGE_V41_DSPARK_ROUTER_KERNEL_ID);
    n.inputs = {tensor("activation.layer.40.ffn_input", ScalarType::bf16, {kBlock, kHidden})};
    n.outputs = {tensor("activation.layer.40.route_ids", ScalarType::int32, {kBlock, kTopK}),
                 tensor("activation.layer.40.route_weights", ScalarType::fp32, {kBlock, kTopK})};
    n.operands = {operand("resident.mtp.0.ffn.gate.weight", ScalarType::bf16, {kExperts, kHidden}),
                  operand("resident.mtp.0.ffn.gate.bias", ScalarType::fp32, {kExperts})};
    n.finish(MIRAGE_V41_DSPARK_ROUTER_WORKSPACE_BYTES);
  }
  for (int step = 0; step < kBlock; ++step) {
    auto& n = add("markov." + std::to_string(step), MIRAGE_V41_DSPARK_MARKOV_KERNEL_ID);
    n.inputs = {tensor("activation.logits", ScalarType::fp32, {kBlock, kVocab}),
                tensor(n.name(step == 0 ? std::string("input.anchor_token")
                                        : "activation.markov." + std::to_string(step) + ".token"),
                       ScalarType::int64, {1})};
    n.outputs = {tensor(n.name("activation.markov." + std::to_string(step + 1) + ".token"), ScalarType::int64, {1}),
                 tensor(n.name("activation.markov." + std::to_string(step) + ".embed"), ScalarType::bf16, {1, kRank})};
    n.operands = {operand("resident.mtp.2.markov_head.embed.weight", ScalarType::bf16, {kVocab, kRank}),
                  operand(n.name("resident.mtp.2.markov_head.head.weight" + suffix), ScalarType::bf16, {kPart, kRank})};
    n.finish(MIRAGE_V41_DSPARK_MARKOV_WORKSPACE_BYTES);
  }
  {
    auto& n = add("finish", MIRAGE_V41_DSPARK_CONFIDENCE_KERNEL_ID);
    n.inputs = {tensor("activation.layer.42.output", ScalarType::bf16, {kBlock, kHc, kHidden}),
                tensor("activation.layer.42.ffn_pre", ScalarType::fp32, {kBlock, kHc})};
    for (int i = 0; i < kBlock; ++i)
      n.inputs.push_back(tensor(n.name("activation.markov." + std::to_string(i) + ".embed"), ScalarType::bf16, {1, kRank}));
    for (int i = 0; i < kBlock; ++i)
      n.inputs.push_back(tensor(n.name("activation.markov." + std::to_string(i + 1) + ".token"), ScalarType::int64, {1}));
    n.outputs = {tensor("output.dspark.drafts", ScalarType::int64, {kBlock}),
                 tensor("output.dspark.confidence", ScalarType::fp32, {kBlock})};
    n.operands = {operand("resident.mtp.2.confidence_head.proj.weight", ScalarType::bf16, {1, kHidden + kRank})};
    n.finish(MIRAGE_V41_DSPARK_CONFIDENCE_WORKSPACE_BYTES);
  }
  return nodes;
}

// Record / replay emulation of the official collectives, one node at a time:
// pass 1 records every rank's contribution per call, pass 2 hands every rank
// the R4 fold / rank-ordered gather of the recordings (the pieces after a
// collective depend only on its result and on inputs final before the node).
struct FakeWorld {
  bool replay{};
  int rank{};
  std::size_t base{};                                           // first call index of the current node
  std::vector<std::vector<std::vector<std::uint8_t>>> stash;    // [call][rank] bytes
  std::array<std::size_t, kWorld> calls{};                      // per rank: next call index
  std::vector<std::uint8_t>& slot(std::size_t call, int r) {
    if (stash.size() <= call) stash.resize(call + 1, std::vector<std::vector<std::uint8_t>>(kWorld));
    return stash[call][r];
  }
  bool record(std::size_t call, const void* in, std::size_t bytes, cudaStream_t stream) {
    auto& mine = slot(call, rank);
    mine.resize(bytes);
    return cudaMemcpyAsync(mine.data(), in, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
           cudaStreamSynchronize(stream) == cudaSuccess;
  }
  static bool all_reduce_bf16(void* opaque, const void* in, void* out, std::size_t count, void* stream) noexcept {
    auto* self = static_cast<FakeWorld*>(opaque);
    auto cuda_stream = static_cast<cudaStream_t>(stream);
    const std::size_t call = self->calls[static_cast<std::size_t>(self->rank)]++;
    if (!self->record(call, in, count * 2, cuda_stream)) return false;
    if (!self->replay) return true;
    std::vector<std::uint16_t> fold(count);
    for (std::size_t i = 0; i < count; ++i) {
      std::uint16_t value;
      std::memcpy(&value, self->stash[call][0].data() + 2 * i, 2);
      for (int r = 1; r < kWorld; ++r) {
        std::uint16_t part;
        std::memcpy(&part, self->stash[call][r].data() + 2 * i, 2);
        value = bf16_sum(value, part);
      }
      fold[i] = value;
    }
    return cudaMemcpyAsync(out, fold.data(), count * 2, cudaMemcpyHostToDevice, cuda_stream) == cudaSuccess &&
           cudaStreamSynchronize(cuda_stream) == cudaSuccess;
  }
  static bool all_reduce_fp32(void*, const void*, void*, std::size_t, void*) noexcept { return false; }
  static bool all_gather_fp32(void* opaque, const void* in, void* out, std::size_t count, void* stream) noexcept {
    auto* self = static_cast<FakeWorld*>(opaque);
    auto cuda_stream = static_cast<cudaStream_t>(stream);
    // The documented in-place rule: this rank's part sits at out + rank * count.
    if (in != static_cast<const std::uint8_t*>(out) + static_cast<std::size_t>(self->rank) * count * 4) return false;
    const std::size_t call = self->calls[static_cast<std::size_t>(self->rank)]++;
    if (!self->record(call, in, count * 4, cuda_stream)) return false;
    if (!self->replay) return true;
    for (int r = 0; r < kWorld; ++r)
      if (cudaMemcpyAsync(static_cast<std::uint8_t*>(out) + static_cast<std::size_t>(r) * count * 4,
                          self->stash[call][r].data(), count * 4, cudaMemcpyHostToDevice, cuda_stream) != cudaSuccess)
        return false;
    return cudaStreamSynchronize(cuda_stream) == cudaSuccess;
  }
};

void plugin_test() {
  std::printf("-- plugin\n");
  const auto& plugin = v41::resident_plugin();
  {
    int advertised = 0;
    for (const char* id : {MIRAGE_V41_DSPARK_EMBEDDING_KERNEL_ID, MIRAGE_V41_DSPARK_MAIN_PROJ_KERNEL_ID,
                           MIRAGE_V41_DSPARK_ROUTER_KERNEL_ID, MIRAGE_V41_DSPARK_MARKOV_KERNEL_ID,
                           MIRAGE_V41_DSPARK_CONFIDENCE_KERNEL_ID, MIRAGE_V41_DSPARK_LM_HEAD_KERNEL_ID,
                           MIRAGE_V41_DSPARK_LM_HEAD_FP8_KERNEL_ID})
      for (std::size_t i = 0; i < plugin.kernel_count; ++i)
        advertised += std::strcmp(plugin.kernel_ids[i], id) == 0;
    expect(advertised == 7,
           "resident plugin advertises the six glue kernel ids (M12: + the BF16 head, D4: + the FP8 head)",
           advertised);
  }
  // validate: every contract node accepted; mutations rejected.
  {
    const auto nodes = plan_nodes(2);
    bool accepted = true;
    for (const auto& node : nodes) {
      const char* reason = nullptr;
      const bool ok = plugin.validate(&node->descriptor, &reason);
      if (!ok) std::printf("  rejected %s: %s\n", node->operation.c_str(), reason == nullptr ? "(null)" : reason);
      accepted = accepted && ok;
    }
    expect(accepted, "validate accepts the contract nodes");
    auto broken = plan_nodes(2);
    broken[0]->descriptor.workspace_bytes += 256;  // main_proj workspace
    broken[1]->outputs[0].shape[0] = 4;             // embedding rows
    broken[2]->outputs[0].shape[1] = 6;             // router top-6
    broken[3]->operation = "markov.5";              // step out of range
    broken[3]->finish(MIRAGE_V41_DSPARK_MARKOV_WORKSPACE_BYTES);
    broken[8]->descriptor.input_count = 11;         // confidence inputs
    int rejected = 0;
    for (const std::size_t index : {0U, 1U, 2U, 3U, 8U}) rejected += plugin.validate(&broken[index]->descriptor, nullptr) ? 0 : 1;
    ResidentNodeDescriptorV1 wrong_sm = nodes[2]->descriptor;
    wrong_sm.target_sm = "sm_90";
    rejected += plugin.validate(&wrong_sm, nullptr) ? 0 : 1;
    expect(rejected == 6, "validate rejects mutated nodes", rejected);
  }
  // Activation of rank r with the fake hooks.
  CUcontext context{};
  check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
  auto world = std::make_shared<FakeWorld>();
  const auto activation = [&](int rank) {
    v41::ActivationInput value{};
    value.expected_context = context;
    value.context_owner = std::shared_ptr<const void>(new int(0), [](const void* p) { delete static_cast<const int*>(p); });
    value.tensor_parallel_opaque = world.get();
    value.all_reduce_bf16 = &FakeWorld::all_reduce_bf16;
    value.all_reduce_fp32 = &FakeWorld::all_reduce_fp32;
    value.all_gather_fp32 = &FakeWorld::all_gather_fp32;
    value.tensor_parallel_rank = static_cast<std::uint32_t>(rank);
    value.tensor_parallel_world = kWorld;
    return value;
  };
  std::array<Nodes, kWorld> rank_nodes;
  std::array<std::vector<const ResidentNodeDescriptorV1*>, kWorld> descriptors;
  for (int rank = 0; rank < kWorld; ++rank) {
    rank_nodes[rank] = plan_nodes(rank);
    for (const auto& node : rank_nodes[rank]) descriptors[rank].push_back(&node->descriptor);
  }
  {
    // create rejects a foreign rank's views and a world != 4.
    const auto wrong_rank = activation(1);
    const char* reason = nullptr;
    void* instance = plugin.create(&wrong_rank, descriptors[2].data(), descriptors[2].size(), &reason);
    expect(instance == nullptr, "create rejects another rank's views");
    if (instance != nullptr) plugin.destroy(instance);
    auto world2 = activation(2);
    world2.tensor_parallel_world = 2;
    instance = plugin.create(&world2, descriptors[2].data(), descriptors[2].size(), &reason);
    expect(instance == nullptr, "create rejects world 2");
    if (instance != nullptr) plugin.destroy(instance);
  }
  // Data of one draft step (shared across ranks), E = 3 committed rows.
  constexpr int rows = 3;
  const long long anchor_token = 2LL * kPart + 77;
  Device<std::uint16_t> d_main_hidden(static_cast<std::size_t>(kWindow) * kMainWidth);
  fill_bf16(d_main_hidden, 900, 123, 8);
  Device<std::uint16_t> d_main_x(static_cast<std::size_t>(kWindow) * kHidden);
  d_main_x.zero();
  Device<long long> d_anchor(1);
  d_anchor.upload({anchor_token});
  Device<std::uint16_t> d_embedding(static_cast<std::size_t>(kBlock) * kHc * kHidden);
  Device<float> d_pre(static_cast<std::size_t>(kBlock) * kHc);
  Device<std::uint16_t> d_ffn_input(static_cast<std::size_t>(kBlock) * kHidden);
  fill_bf16(d_ffn_input, 901, 124, 6);
  Device<int> d_ids(static_cast<std::size_t>(kBlock) * kTopK);
  Device<float> d_weights(static_cast<std::size_t>(kBlock) * kTopK);
  Device<float> d_logits(static_cast<std::size_t>(kBlock) * kVocab);
  {
    std::vector<float> logits(d_logits.count);
    for (std::size_t i = 0; i < logits.size(); ++i)
      logits[i] = static_cast<float>(static_cast<double>(splitmix(902 + i) % 100000) / 1000.0);
    d_logits.upload(logits);
  }
  std::array<std::unique_ptr<Device<long long>>, kBlock + 1> d_tokens;
  std::array<std::unique_ptr<Device<std::uint16_t>>, kBlock> d_embeds;
  for (int i = 0; i <= kBlock; ++i) d_tokens[i] = std::make_unique<Device<long long>>(1);
  d_tokens[0]->upload({anchor_token});
  for (int i = 0; i < kBlock; ++i) d_embeds[i] = std::make_unique<Device<std::uint16_t>>(kRank);
  Device<long long> d_drafts(kBlock);
  Device<float> d_confidence(kBlock);
  // Operands (the split ones refilled per rank from rank-specific seeds).
  Device<std::uint8_t> d_w(static_cast<std::size_t>(kMainRows) * kMainWidth),
      d_ws(static_cast<std::size_t>(kMainRows / 32) * kScaleColumns);
  Device<std::uint16_t> d_norm(kHidden), d_embed_quarter(static_cast<std::size_t>(kPart) * kHidden);
  fill_bf16(d_norm, 903, 125, 4);
  Device<std::uint16_t> d_gate(static_cast<std::size_t>(kExperts) * kHidden);
  fill_bf16(d_gate, 904, 118, 6);
  Device<float> d_bias(kExperts);
  {
    std::vector<float> bias(kExperts);
    for (int e = 0; e < kExperts; ++e)
      bias[e] = static_cast<float>(static_cast<double>(splitmix(905 + static_cast<std::uint64_t>(e)) % 2001) / 1000.0 - 1.0);
    d_bias.upload(bias);
  }
  Device<std::uint16_t> d_markov_embed(static_cast<std::size_t>(kVocab) * kRank), d_head(static_cast<std::size_t>(kPart) * kRank);
  fill_bf16(d_markov_embed, 906, 120, 7);
  Device<std::uint16_t> d_hidden42(static_cast<std::size_t>(kBlock) * kHc * kHidden), d_proj(kHidden + kRank);
  fill_bf16(d_hidden42, 907, 122, 8);
  fill_bf16(d_proj, 908, 116, 8);
  Device<float> d_pre42(static_cast<std::size_t>(kBlock) * kHc);
  {
    std::vector<float> pre(d_pre42.count);
    for (std::size_t i = 0; i < pre.size(); ++i)
      pre[i] = static_cast<float>(static_cast<double>(splitmix(909 + i) % 4001) / 2000.0 - 1.0);
    d_pre42.upload(pre);
  }
  Device<std::uint8_t> d_workspace(MIRAGE_V41_DSPARK_MAIN_PROJ_WORKSPACE_BYTES);
  cudaStream_t stream{};
  check(cudaStreamCreate(&stream), "stream");
  const auto fill_rank = [&](int rank) {
    fill_e4m3(d_w, 910 + static_cast<std::uint64_t>(rank));
    fill_e8m0(d_ws, 920 + static_cast<std::uint64_t>(rank));
    fill_bf16(d_embed_quarter, 930 + static_cast<std::uint64_t>(rank), 119, 8);
    fill_bf16(d_head, 940 + static_cast<std::uint64_t>(rank), 120, 7);
  };
  std::array<void*, kWorld> instances{};
  for (int rank = 0; rank < kWorld; ++rank) {
    const auto input = activation(rank);
    const char* reason = nullptr;
    instances[rank] = plugin.create(&input, descriptors[rank].data(), descriptors[rank].size(), &reason);
    if (instances[rank] == nullptr) {
      expect(false, reason == nullptr ? "create failed" : reason);
      return;
    }
  }
  // Per node: the launch arguments (shared buffers) and the outputs to compare.
  struct Step {
    std::size_t node;
    std::vector<const void*> inputs;
    std::vector<void*> outputs;
    std::vector<const void*> operands;
    void* workspace;
  };
  std::vector<Step> steps;
  steps.push_back({0, {d_main_hidden.ptr}, {d_main_x.ptr}, {d_w.ptr, d_ws.ptr, d_norm.ptr}, d_workspace.ptr});
  steps.push_back({1, {d_anchor.ptr}, {d_embedding.ptr, d_pre.ptr}, {d_embed_quarter.ptr}, nullptr});
  steps.push_back({2, {d_ffn_input.ptr}, {d_ids.ptr, d_weights.ptr}, {d_gate.ptr, d_bias.ptr}, nullptr});
  for (int step = 0; step < kBlock; ++step)
    steps.push_back({static_cast<std::size_t>(3 + step), {d_logits.ptr, d_tokens[step]->ptr},
                     {d_tokens[step + 1]->ptr, d_embeds[step]->ptr}, {d_markov_embed.ptr, d_head.ptr}, d_workspace.ptr});
  {
    std::vector<const void*> finish_inputs{d_hidden42.ptr, d_pre42.ptr};
    for (int i = 0; i < kBlock; ++i) finish_inputs.push_back(d_embeds[i]->ptr);
    for (int i = 0; i < kBlock; ++i) finish_inputs.push_back(d_tokens[i + 1]->ptr);
    steps.push_back({static_cast<std::size_t>(3 + kBlock), finish_inputs, {d_drafts.ptr, d_confidence.ptr}, {d_proj.ptr}, nullptr});
  }
  bool launched = true, identical = true;
  std::vector<std::vector<std::vector<std::uint8_t>>> plugin_outputs(steps.size());  // [step][output] bytes (rank 0's replay)
  for (const auto& step : steps) {
    world->base = world->stash.size();
    for (int pass = 0; pass < 2 && launched; ++pass) {
      world->replay = pass == 1;
      for (int rank = 0; rank < kWorld && launched; ++rank) {
        world->rank = rank;
        world->calls[static_cast<std::size_t>(rank)] = world->base;
        fill_rank(rank);
        const auto& node = *rank_nodes[rank][step.node];
        ResidentLaunchV1 launch{};
        launch.descriptor = &node.descriptor;
        launch.inputs = step.inputs.data();
        launch.outputs = step.outputs.data();
        launch.resident_operands = step.operands.data();
        launch.workspace = step.workspace;
        launch.tokens = rows;
        launch.position = 1000;
        launch.stream = stream;
        const auto status = plugin.launch(instances[rank], &launch);
        if (status != 0) {
          std::printf("  launch %s on rank %d: status %d\n", node.operation.c_str(), rank, status);
          launched = false;
          break;
        }
        check(cudaStreamSynchronize(stream), "plugin stream");
        if (pass == 1) {
          std::vector<std::vector<std::uint8_t>> outputs;
          for (std::size_t o = 0; o < node.outputs.size(); ++o) {
            // main_x rows >= E are undefined: compare the E valid rows only.
            const std::size_t bytes = step.node == 0 ? static_cast<std::size_t>(rows) * kHidden * 2 : node.outputs[o].bytes;
            outputs.push_back(dump(step.outputs[o], bytes));
          }
          if (rank == 0) plugin_outputs[&step - steps.data()] = outputs;
          else identical = identical && outputs == plugin_outputs[&step - steps.data()];
        }
      }
    }
  }
  for (auto* instance : instances) plugin.destroy(instance);
  expect(launched, "plugin launches every node on every rank (record + replay)");
  expect(launched && identical, "plugin outputs rank-identical after the replayed collectives");
  if (!launched) return;
  const auto same = [](const std::vector<std::uint8_t>& a, const void* ptr) {
    return dump(ptr, a.size()) == a;
  };
  // The direct path (kernel pieces + host collective) must agree bit for bit.
  {
    // main_proj
    Device<std::uint8_t> fp8(static_cast<std::size_t>(rows) * kMainWidth), scales(static_cast<std::size_t>(rows) * kScaleColumns);
    check(mirage_v41_act_quant(d_main_hidden.ptr, fp8.ptr, scales.ptr, rows, kMainWidth, nullptr), "quant");
    std::vector<std::uint16_t> gathered(static_cast<std::size_t>(kWorld) * rows * kMainRows);
    Device<std::uint16_t> quarter(static_cast<std::size_t>(rows) * kMainRows);
    for (int rank = 0; rank < kWorld; ++rank) {
      fill_rank(rank);
      check(mirage_v41_dspark_main_proj_rows(fp8.ptr, scales.ptr, d_w.ptr, d_ws.ptr, quarter.ptr, rows, nullptr), "proj");
      check(cudaDeviceSynchronize(), "proj sync");
      const auto q = quarter.download();
      std::copy(q.begin(), q.end(), gathered.begin() + static_cast<std::ptrdiff_t>(rank) * rows * kMainRows);
    }
    Device<std::uint16_t> d_gathered(gathered.size());
    d_gathered.upload(gathered);
    check(mirage_v41_dspark_main_norm_gathered(d_gathered.ptr, d_norm.ptr, d_main_x.ptr, rows, nullptr), "norm");
    check(cudaDeviceSynchronize(), "norm sync");
    expect(same(plugin_outputs[0][0], d_main_x.ptr), "plugin main_proj == direct kernels + host gather");
    // embedding
    std::vector<std::vector<std::uint16_t>> parts;
    for (int rank = 0; rank < kWorld; ++rank) {
      fill_rank(rank);
      check(mirage_v41_dspark_embedding(d_anchor.ptr, kNoise, d_embed_quarter.ptr, static_cast<long long>(rank) * kPart, kPart,
                                        d_embedding.ptr, d_pre.ptr, kBlock, nullptr),
            "embedding");
      check(cudaDeviceSynchronize(), "embedding sync");
      parts.push_back(d_embedding.download());
    }
    std::vector<std::uint16_t> fold(parts[0].size());
    for (std::size_t i = 0; i < fold.size(); ++i) {
      std::uint16_t v = parts[0][i];
      for (int rank = 1; rank < kWorld; ++rank) v = bf16_sum(v, parts[rank][i]);
      fold[i] = v;
    }
    d_embedding.upload(fold);
    expect(same(plugin_outputs[1][0], d_embedding.ptr) && same(plugin_outputs[1][1], d_pre.ptr),
           "plugin embedding == direct kernels + R4 fold");
    // router
    check(mirage_v41_dspark_router_top3(d_ffn_input.ptr, d_gate.ptr, d_bias.ptr, d_ids.ptr, d_weights.ptr, kBlock, nullptr),
          "router");
    check(cudaDeviceSynchronize(), "router sync");
    expect(same(plugin_outputs[2][0], d_ids.ptr) && same(plugin_outputs[2][1], d_weights.ptr), "plugin router == direct kernel");
    // Markov chain
    Device<std::uint8_t> markov_ws(MIRAGE_V41_DSPARK_MARKOV_WORKSPACE_BYTES);
    Device<Pair> pairs(kWorld);
    Device<long long> token(1), next(1);
    Device<std::uint16_t> embed_out(kRank);
    token.upload({anchor_token});
    bool chain = true;
    for (int step = 0; step < kBlock; ++step) {
      std::vector<Pair> local(kWorld);
      for (int rank = 0; rank < kWorld; ++rank) {
        fill_rank(rank);
        check(mirage_v41_dspark_markov_local(d_logits.ptr + static_cast<std::size_t>(step) * kVocab, token.ptr, d_markov_embed.ptr,
                                             d_head.ptr, static_cast<long long>(rank) * kPart, embed_out.ptr, markov_ws.ptr,
                                             markov_ws.ptr + kMarkovPairs, nullptr),
              "markov");
        check(cudaDeviceSynchronize(), "markov sync");
        check(cudaMemcpy(&local[rank], markov_ws.ptr + kMarkovPairs, sizeof(Pair), cudaMemcpyDeviceToHost), "pair");
      }
      pairs.upload(local);
      check(mirage_v41_dspark_markov_select(pairs.ptr, kWorld, next.ptr, nullptr), "select");
      check(cudaDeviceSynchronize(), "select sync");
      chain = chain && same(plugin_outputs[3 + step][0], next.ptr) && same(plugin_outputs[3 + step][1], embed_out.ptr);
      token.upload({next.download()[0]});
    }
    expect(chain, "plugin markov chain == direct kernels + pair gather");
    // confidence (the plugin's tokens / embeds are still in d_tokens / d_embeds)
    MirageV41DsparkConfidenceInputs inputs{};
    for (int i = 0; i < kBlock; ++i) {
      inputs.embed_bf16[i] = d_embeds[i]->ptr;
      inputs.token[i] = d_tokens[i + 1]->ptr;
    }
    check(mirage_v41_dspark_confidence(d_hidden42.ptr, d_pre42.ptr, &inputs, d_proj.ptr, d_drafts.ptr, d_confidence.ptr, nullptr),
          "confidence");
    check(cudaDeviceSynchronize(), "confidence sync");
    expect(same(plugin_outputs[3 + kBlock][0], d_drafts.ptr) && same(plugin_outputs[3 + kBlock][1], d_confidence.ptr),
           "plugin confidence == direct kernel");
    const auto drafts = d_drafts.download();
    std::printf("plugin: drafts =");
    for (const auto t : drafts) std::printf(" %lld", t);
    std::printf("\n");
  }
  check(cudaStreamDestroy(stream), "stream destroy");
}

__global__ void fill_f32_kernel(float* out, std::size_t count, std::uint64_t seed) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < count;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    out[i] = static_cast<float>(static_cast<double>(splitmix(seed * 0x100000001b3ULL + i) % 20001) / 250000.0 - 0.04);
}
bool no_gather(void*, const void*, void*, std::size_t, void*) noexcept { return true; }  // leaves this rank's chunk

// M11: the drafter's TP4 head over the 5 block rows (deepseek_v41.lm_head.tp4_local.v2 at
// capacity 5, rank 2) writes this rank's vocab quarter of every row, the bytes of the
// gathered layout's own quarter (MIRAGE_V41_DSPARK_HEAD_GATHER=1, the pre-M11 path with a
// no-op gather), and leaves the other quarters unwritten.
void head_test() {
  std::printf("-- drafter head (5 rows, rank 2)\n");
  constexpr int rank = 2;
  constexpr std::size_t head_workspace = 32U * 1024U * 1024U + static_cast<std::size_t>(kBlock) * kHidden * 4U;
  NodeHolder n;
  n.operation = "lm_head";
  n.kernel = "deepseek_v41.lm_head.tp4_local.v2";
  n.inputs = {tensor("activation.head.input", ScalarType::bf16, {kBlock, kHidden})};
  n.outputs = {tensor("activation.logits", ScalarType::fp32, {kBlock, kVocab})};
  n.operands = {operand("resident.head.weight.rank2", ScalarType::fp32, {kPart, kHidden})};
  n.finish(head_workspace);
  const auto& plugin = v41::resident_plugin();
  const char* reason = nullptr;
  expect(plugin.validate(&n.descriptor, &reason), "validate admits the drafter head node");
  CUcontext context{};
  check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
  v41::ActivationInput input{};
  input.expected_context = context;
  input.context_owner = std::shared_ptr<const void>(new int(0), [](const void* p) { delete static_cast<const int*>(p); });
  input.tensor_parallel_opaque = &input;
  input.all_reduce_bf16 = &no_gather;
  input.all_reduce_fp32 = &no_gather;
  input.all_gather_fp32 = &no_gather;
  input.tensor_parallel_rank = rank;
  input.tensor_parallel_world = kWorld;
  Device<float> d_weight(static_cast<std::size_t>(kPart) * kHidden);
  fill_f32_kernel<<<1024, 256>>>(d_weight.ptr, d_weight.count, 907);
  Device<std::uint16_t> d_input(static_cast<std::size_t>(kBlock) * kHidden);
  fill_bf16(d_input, 908, 124, 6);
  Device<std::uint8_t> d_workspace(head_workspace);
  Device<float> d_quarter(static_cast<std::size_t>(kBlock) * kVocab), d_gather(static_cast<std::size_t>(kBlock) * kVocab);
  check(cudaMemset(d_quarter.ptr, 0x7f, d_quarter.count * 4), "sentinel");
  check(cudaMemset(d_gather.ptr, 0x7f, d_gather.count * 4), "sentinel");
  check(cudaDeviceSynchronize(), "fills");
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  const ResidentNodeDescriptorV1* descriptors[] = {&n.descriptor};
  auto run = [&](bool gather, Device<float>& out) {
    if (gather) check(setenv("MIRAGE_V41_DSPARK_HEAD_GATHER", "1", 1) == 0 ? cudaSuccess : cudaErrorUnknown, "setenv");
    void* instance = plugin.create(&input, descriptors, 1, &reason);
    if (gather) check(unsetenv("MIRAGE_V41_DSPARK_HEAD_GATHER") == 0 ? cudaSuccess : cudaErrorUnknown, "unsetenv");
    if (instance == nullptr) {
      expect(false, reason != nullptr ? reason : "head create");
      return 0.0F;
    }
    ResidentLaunchV1 launch{};
    launch.descriptor = &n.descriptor;
    const void* inputs[] = {d_input.ptr};
    void* outputs[] = {out.ptr};
    const void* operands[] = {d_weight.ptr};
    launch.inputs = inputs;
    launch.outputs = outputs;
    launch.resident_operands = operands;
    launch.workspace = d_workspace.ptr;
    launch.tokens = 3;  // E; the head runs its 5 block rows
    launch.stream = stream;
    const auto status = plugin.launch(instance, &launch);
    check(cudaStreamSynchronize(stream), "head sync");
    expect(status == 0, gather ? "head launch (gather path)" : "head launch (quarter rows)", status);
    float ms = 0.0F;
    if (bench) {
      cudaEvent_t a{}, b{};
      check(cudaEventCreate(&a), "event");
      check(cudaEventCreate(&b), "event");
      check(cudaEventRecord(a, stream), "record");
      for (int i = 0; i < 10; ++i) static_cast<void>(plugin.launch(instance, &launch));
      check(cudaEventRecord(b, stream), "record");
      check(cudaEventSynchronize(b), "sync");
      check(cudaEventElapsedTime(&ms, a, b), "elapsed");
      cudaEventDestroy(a);
      cudaEventDestroy(b);
      std::printf("time drafter head %s: %.1f us per launch (no collective)\n", gather ? "gather path" : "quarter rows",
                  ms * 100.0F);
    }
    plugin.destroy(instance);
    return ms;
  };
  run(false, d_quarter);
  run(true, d_gather);
  const auto quarter = d_quarter.download(), gathered = d_gather.download();
  std::size_t own_differ = 0, other_written = 0;
  std::uint32_t sentinel = 0x7f7f7f7fU;
  for (int r = 0; r < kBlock; ++r)
    for (int v = 0; v < kVocab; ++v) {
      const std::size_t i = static_cast<std::size_t>(r) * kVocab + static_cast<std::size_t>(v);
      if (v / kPart == rank) own_differ += std::memcmp(&quarter[i], &gathered[i], 4) != 0;
      else other_written += std::memcmp(&quarter[i], &sentinel, 4) != 0;
    }
  expect(own_differ == 0, "head quarter rows == the gathered layout's own quarter (bytes)", static_cast<double>(own_differ));
  expect(other_written == 0, "head quarter rows leave the other quarters unwritten", static_cast<double>(other_written));
  check(cudaStreamDestroy(stream), "stream destroy");
}

__global__ void widen_bf16_kernel(const std::uint16_t* in, float* out, std::size_t count) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < count;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    out[i] = __uint_as_float(static_cast<unsigned>(in[i]) << 16);
}

// M12: the drafter's own head (deepseek_v41.dspark_lm_head.tp4_local_bf16.v1, rank 2) on the
// BF16 vocab quarter: validate (exact contract, mutations rejected), this rank's quarter of
// every row == five one-row mirage_v41_lm_head_bf16 calls byte for byte (the decode's chain),
// the other quarters unwritten, and against the pre-M12 FP32 cuBLAS head over the widened
// rows (the same math; only the summation order differs): max relative error reported.
// D4 (H8): the drafter's FP8 head (deepseek_v41.dspark_lm_head.tp4_local_fp8.v1, rank 2) THROUGH
// the plugin: advertised, validate (exact contract, mutations rejected), create, launch; this rank's
// quarter of every row == one direct mirage_v41_lm_head_fp8_rows call (5 rows) byte for byte, the
// other quarters unwritten.
void head_fp8_test() {
  std::printf("-- drafter FP8 head (D4 H8; 5 rows, rank 2)\n");
  constexpr int rank = 2;
  const auto& plugin = v41::resident_plugin();
  bool advertised = false;
  for (std::size_t i = 0; i < plugin.kernel_count; ++i)
    advertised |= std::strcmp(plugin.kernel_ids[i], MIRAGE_V41_DSPARK_LM_HEAD_FP8_KERNEL_ID) == 0;
  expect(advertised, "resident plugin advertises the FP8 head kernel id");
  auto make = [](NodeHolder& n, ScalarType weight, ScalarType scale, std::int64_t scale_rows, std::size_t workspace,
                 const char* operation, bool two) {
    n.operation = operation;
    n.kernel = MIRAGE_V41_DSPARK_LM_HEAD_FP8_KERNEL_ID;
    n.inputs = {tensor("activation.head.input", ScalarType::bf16, {kBlock, kHidden})};
    n.outputs = {tensor("activation.logits", ScalarType::fp32, {kBlock, kVocab})};
    n.operands = {operand("resident.head.weight.rank2", ScalarType::bf16, {kPart, kHidden}),
                  operand("resident.head.fp8.rank2", weight, {kPart, kHidden})};
    if (two) n.operands.push_back(operand("resident.head.scale.rank2", scale, {scale_rows, kHidden / 32}));
    n.finish(workspace);
  };
  NodeHolder n;
  make(n, ScalarType::fp8_e4m3, ScalarType::uint8, kPart / 32, MIRAGE_V41_DSPARK_LM_HEAD_FP8_WORKSPACE_BYTES, "lm_head",
       true);
  const char* reason = nullptr;
  expect(plugin.validate(&n.descriptor, &reason), reason != nullptr ? reason : "validate admits the FP8 head node");
  {
    NodeHolder bf16, scales, rows, workspace, renamed, one;
    make(bf16, ScalarType::bf16, ScalarType::uint8, kPart / 32, 0, "lm_head", true);
    make(scales, ScalarType::fp8_e4m3, ScalarType::fp32, kPart / 32, 0, "lm_head", true);
    make(rows, ScalarType::fp8_e4m3, ScalarType::uint8, kPart / 32 + 1, 0, "lm_head", true);
    make(workspace, ScalarType::fp8_e4m3, ScalarType::uint8, kPart / 32, 256, "lm_head", true);
    make(renamed, ScalarType::fp8_e4m3, ScalarType::uint8, kPart / 32, 0, "head", true);
    make(one, ScalarType::fp8_e4m3, ScalarType::uint8, kPart / 32, 0, "lm_head", false);
    expect(!plugin.validate(&bf16.descriptor, &reason), "FP8 head rejects a BF16 quarter as its values");
    expect(!plugin.validate(&scales.descriptor, &reason), "FP8 head rejects FP32 scales");
    expect(!plugin.validate(&rows.descriptor, &reason), "FP8 head rejects a scale shape");
    expect(!plugin.validate(&workspace.descriptor, &reason), "FP8 head rejects a workspace");
    expect(!plugin.validate(&renamed.descriptor, &reason), "FP8 head rejects another operation id");
    expect(!plugin.validate(&one.descriptor, &reason), "FP8 head rejects a missing scale view");
  }
  CUcontext context{};
  check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
  v41::ActivationInput input{};
  input.expected_context = context;
  input.context_owner = std::shared_ptr<const void>(new int(0), [](const void* p) { delete static_cast<const int*>(p); });
  input.tensor_parallel_opaque = &input;
  input.all_reduce_bf16 = &no_gather;
  input.all_reduce_fp32 = &no_gather;
  input.all_gather_fp32 = &no_gather;
  input.tensor_parallel_rank = rank;
  input.tensor_parallel_world = kWorld;
  std::vector<std::uint8_t> weight(static_cast<std::size_t>(kPart) * kHidden), scale(static_cast<std::size_t>(kPart / 32) * (kHidden / 32));
  std::uint32_t seed = 20261027U;
  auto next = [&seed] { seed = seed * 1664525U + 1013904223U; return seed >> 8; };
  for (auto& w : weight) {
    auto code = static_cast<std::uint8_t>(next());
    if ((code & 0x7F) == 0x7F) code ^= 0x01;  // no NaN codes
    w = code;
  }
  for (auto& b : scale) b = static_cast<std::uint8_t>(110 + next() % 21);
  Device<std::uint8_t> d_weight(weight.size()), d_scale(scale.size());
  Device<std::uint16_t> d_held(static_cast<std::size_t>(kPart) * kHidden);  // the target's BF16 quarter
  check(cudaMemset(d_held.ptr, 0xff, d_held.count * 2), "held quarter (NaN bits: must not be read)");
  d_weight.upload(weight);
  d_scale.upload(scale);
  Device<std::uint16_t> d_input(static_cast<std::size_t>(kBlock) * kHidden);
  fill_bf16(d_input, 1909, 124, 6);
  Device<float> d_logits(static_cast<std::size_t>(kBlock) * kVocab), d_rows(static_cast<std::size_t>(kBlock) * kPart);
  check(cudaMemset(d_logits.ptr, 0x7f, d_logits.count * 4), "sentinel");
  check(cudaDeviceSynchronize(), "fills");
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  const ResidentNodeDescriptorV1* descriptors[] = {&n.descriptor};
  void* instance = plugin.create(&input, descriptors, 1, &reason);
  expect(instance != nullptr, reason != nullptr ? reason : "FP8 head create");
  if (instance == nullptr) return;
  ResidentLaunchV1 launch{};
  launch.descriptor = &n.descriptor;
  const void* inputs[] = {d_input.ptr};
  void* outputs[] = {d_logits.ptr};
  const void* operands[] = {d_held.ptr, d_weight.ptr, d_scale.ptr};
  launch.inputs = inputs;
  launch.outputs = outputs;
  launch.resident_operands = operands;
  launch.workspace = nullptr;
  launch.tokens = 3;  // E; the head runs its 5 block rows
  launch.stream = stream;
  const auto status = plugin.launch(instance, &launch);
  check(cudaStreamSynchronize(stream), "FP8 head sync");
  expect(status == 0, "FP8 head launch", status);
  if (bench) {
    cudaEvent_t a{}, b{};
    check(cudaEventCreate(&a), "event");
    check(cudaEventCreate(&b), "event");
    for (int i = 0; i < 3; ++i) static_cast<void>(plugin.launch(instance, &launch));
    check(cudaEventRecord(a, stream), "record");
    for (int i = 0; i < 20; ++i) static_cast<void>(plugin.launch(instance, &launch));
    check(cudaEventRecord(b, stream), "record");
    check(cudaEventSynchronize(b), "sync");
    float ms = 0.0F;
    check(cudaEventElapsedTime(&ms, a, b), "elapsed");
    std::printf("time drafter FP8 head: %.1f us per launch\n", ms * 1000.0 / 20.0);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
  }
  plugin.destroy(instance);
  check(mirage_v41_lm_head_fp8_rows(d_input.ptr, kHidden, d_weight.ptr, d_scale.ptr, d_rows.ptr, kPart, kPart, kBlock,
                                    kHidden, stream),
        "direct FP8 head");
  check(cudaStreamSynchronize(stream), "direct FP8 head sync");
  const auto logits = d_logits.download(), rows = d_rows.download();
  std::size_t own_differ = 0, other_written = 0;
  const std::uint32_t sentinel = 0x7f7f7f7fU;
  for (int r = 0; r < kBlock; ++r)
    for (int v = 0; v < kVocab; ++v) {
      const std::size_t i = static_cast<std::size_t>(r) * kVocab + static_cast<std::size_t>(v);
      if (v / kPart != rank) {
        other_written += std::memcmp(&logits[i], &sentinel, 4) != 0;
        continue;
      }
      const std::size_t local = static_cast<std::size_t>(r) * kPart + static_cast<std::size_t>(v - rank * kPart);
      own_differ += std::memcmp(&logits[i], &rows[local], 4) != 0;
    }
  expect(own_differ == 0, "FP8 head node rows == the direct FP8 rows kernel (bytes)", static_cast<double>(own_differ));
  expect(other_written == 0, "FP8 head leaves the other quarters unwritten", static_cast<double>(other_written));
  check(cudaStreamDestroy(stream), "stream destroy");
}

void head_bf16_test() {
  std::printf("-- drafter BF16 head (M12; 5 rows, rank 2)\n");
  constexpr int rank = 2;
  const auto& plugin = v41::resident_plugin();
  auto make = [](NodeHolder& n, ScalarType weight, std::size_t workspace, const char* operation) {
    n.operation = operation;
    n.kernel = MIRAGE_V41_DSPARK_LM_HEAD_KERNEL_ID;
    n.inputs = {tensor("activation.head.input", ScalarType::bf16, {kBlock, kHidden})};
    n.outputs = {tensor("activation.logits", ScalarType::fp32, {kBlock, kVocab})};
    n.operands = {operand("resident.head.weight.rank2", weight, {kPart, kHidden})};
    n.finish(workspace);
  };
  NodeHolder n;
  make(n, ScalarType::bf16, MIRAGE_V41_DSPARK_LM_HEAD_WORKSPACE_BYTES, "lm_head");
  const char* reason = nullptr;
  expect(plugin.validate(&n.descriptor, &reason), reason != nullptr ? reason : "validate admits the BF16 head node");
  {
    NodeHolder fp32, workspace, renamed;
    make(fp32, ScalarType::fp32, 0, "lm_head");
    make(workspace, ScalarType::bf16, 256, "lm_head");
    make(renamed, ScalarType::bf16, 0, "head");
    expect(!plugin.validate(&fp32.descriptor, &reason), "BF16 head rejects an FP32 quarter");
    expect(!plugin.validate(&workspace.descriptor, &reason), "BF16 head rejects a workspace");
    expect(!plugin.validate(&renamed.descriptor, &reason), "BF16 head rejects another operation id");
  }
  CUcontext context{};
  check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
  v41::ActivationInput input{};
  input.expected_context = context;
  input.context_owner = std::shared_ptr<const void>(new int(0), [](const void* p) { delete static_cast<const int*>(p); });
  input.tensor_parallel_opaque = &input;
  input.all_reduce_bf16 = &no_gather;
  input.all_reduce_fp32 = &no_gather;
  input.all_gather_fp32 = &no_gather;
  input.tensor_parallel_rank = rank;
  input.tensor_parallel_world = kWorld;
  Device<std::uint16_t> d_weight(static_cast<std::size_t>(kPart) * kHidden);
  fill_bf16(d_weight, 1907, 118, 6);
  Device<float> d_wide(d_weight.count);
  widen_bf16_kernel<<<1024, 256>>>(d_weight.ptr, d_wide.ptr, d_weight.count);
  Device<std::uint16_t> d_input(static_cast<std::size_t>(kBlock) * kHidden);
  fill_bf16(d_input, 1908, 124, 6);
  Device<float> d_logits(static_cast<std::size_t>(kBlock) * kVocab), d_rows(static_cast<std::size_t>(kBlock) * kPart),
      d_fp32(static_cast<std::size_t>(kBlock) * kVocab);
  check(cudaMemset(d_logits.ptr, 0x7f, d_logits.count * 4), "sentinel");
  check(cudaDeviceSynchronize(), "fills");
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  const ResidentNodeDescriptorV1* descriptors[] = {&n.descriptor};
  void* instance = plugin.create(&input, descriptors, 1, &reason);
  expect(instance != nullptr, reason != nullptr ? reason : "BF16 head create");
  if (instance == nullptr) return;
  ResidentLaunchV1 launch{};
  launch.descriptor = &n.descriptor;
  const void* inputs[] = {d_input.ptr};
  void* outputs[] = {d_logits.ptr};
  const void* operands[] = {d_weight.ptr};
  launch.inputs = inputs;
  launch.outputs = outputs;
  launch.resident_operands = operands;
  launch.workspace = nullptr;
  launch.tokens = 3;  // E; the head runs its 5 block rows
  launch.stream = stream;
  const auto status = plugin.launch(instance, &launch);
  check(cudaStreamSynchronize(stream), "BF16 head sync");
  expect(status == 0, "BF16 head launch", status);
  if (bench) {
    cudaEvent_t a{}, b{};
    check(cudaEventCreate(&a), "event");
    check(cudaEventCreate(&b), "event");
    for (int i = 0; i < 3; ++i) static_cast<void>(plugin.launch(instance, &launch));
    check(cudaEventRecord(a, stream), "record");
    for (int i = 0; i < 20; ++i) static_cast<void>(plugin.launch(instance, &launch));
    check(cudaEventRecord(b, stream), "record");
    check(cudaEventSynchronize(b), "sync");
    float ms = 0.0F;
    check(cudaEventElapsedTime(&ms, a, b), "elapsed");
    const double us = ms * 1000.0 / 20.0;
    std::printf("time drafter BF16 head: %.1f us per launch (%.0f GB/s of the %zu-byte quarter)\n", us,
                static_cast<double>(d_weight.count) * 2.0 / (us * 1e3), d_weight.count * 2);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
  }
  plugin.destroy(instance);
  // Five one-row calls of the decode's kernel: the per-row reference bits.
  for (int r = 0; r < kBlock; ++r)
    check(mirage_v41_lm_head_bf16(d_input.ptr + static_cast<std::size_t>(r) * kHidden, d_weight.ptr,
                                  d_rows.ptr + static_cast<std::size_t>(r) * kPart, kPart, kHidden, stream),
          "one-row head");
  // The pre-M12 FP32 head (deepseek_v41.lm_head.tp4_local.v2, quarter rows) over the widened rows.
  {
    constexpr std::size_t head_workspace = 32U * 1024U * 1024U + static_cast<std::size_t>(kBlock) * kHidden * 4U;
    NodeHolder old;
    old.operation = "lm_head";
    old.kernel = "deepseek_v41.lm_head.tp4_local.v2";
    old.inputs = {tensor("activation.head.input", ScalarType::bf16, {kBlock, kHidden})};
    old.outputs = {tensor("activation.logits", ScalarType::fp32, {kBlock, kVocab})};
    old.operands = {operand("resident.head.weight.rank2", ScalarType::fp32, {kPart, kHidden})};
    old.finish(head_workspace);
    const ResidentNodeDescriptorV1* old_descriptors[] = {&old.descriptor};
    void* old_instance = plugin.create(&input, old_descriptors, 1, &reason);
    expect(old_instance != nullptr, reason != nullptr ? reason : "FP32 head create");
    if (old_instance == nullptr) return;
    Device<std::uint8_t> d_workspace(head_workspace);
    ResidentLaunchV1 old_launch = launch;
    old_launch.descriptor = &old.descriptor;
    void* old_outputs[] = {d_fp32.ptr};
    const void* old_operands[] = {d_wide.ptr};
    old_launch.outputs = old_outputs;
    old_launch.resident_operands = old_operands;
    old_launch.workspace = d_workspace.ptr;
    expect(plugin.launch(old_instance, &old_launch) == 0, "FP32 head launch");
    check(cudaStreamSynchronize(stream), "FP32 head sync");
    if (bench) {
      cudaEvent_t a{}, b{};
      check(cudaEventCreate(&a), "event");
      check(cudaEventCreate(&b), "event");
      check(cudaEventRecord(a, stream), "record");
      for (int i = 0; i < 20; ++i) static_cast<void>(plugin.launch(old_instance, &old_launch));
      check(cudaEventRecord(b, stream), "record");
      check(cudaEventSynchronize(b), "sync");
      float ms = 0.0F;
      check(cudaEventElapsedTime(&ms, a, b), "elapsed");
      std::printf("time drafter FP32 head (pre-M12): %.1f us per launch\n", ms * 1000.0 / 20.0);
      cudaEventDestroy(a);
      cudaEventDestroy(b);
    }
    plugin.destroy(old_instance);
  }
  check(cudaStreamSynchronize(stream), "references");
  const auto logits = d_logits.download(), rows = d_rows.download(), fp32 = d_fp32.download();
  std::size_t own_differ = 0, other_written = 0;
  double max_rel = 0.0, max_abs = 0.0, scale = 0.0;
  const std::uint32_t sentinel = 0x7f7f7f7fU;
  for (int r = 0; r < kBlock; ++r)
    for (int v = 0; v < kVocab; ++v) {
      const std::size_t i = static_cast<std::size_t>(r) * kVocab + static_cast<std::size_t>(v);
      if (v / kPart != rank) {
        other_written += std::memcmp(&logits[i], &sentinel, 4) != 0;
        continue;
      }
      const std::size_t local = static_cast<std::size_t>(r) * kPart + static_cast<std::size_t>(v - rank * kPart);
      own_differ += std::memcmp(&logits[i], &rows[local], 4) != 0;
      const double diff = std::fabs(static_cast<double>(logits[i]) - static_cast<double>(fp32[i]));
      max_abs = std::max(max_abs, diff);
      scale = std::max(scale, std::fabs(static_cast<double>(fp32[i])));
      max_rel = std::max(max_rel, diff / std::max(1e-3, std::fabs(static_cast<double>(fp32[i]))));
    }
  expect(own_differ == 0, "BF16 head rows == five one-row decode-head calls (bytes)", static_cast<double>(own_differ));
  expect(other_written == 0, "BF16 head leaves the other quarters unwritten", static_cast<double>(other_written));
  std::printf("BF16 head vs the pre-M12 FP32 cuBLAS head (same math, other order): max abs %.3g, max rel %.3g\n",
              max_abs, max_rel);
  expect(max_abs <= 1e-4 * scale, "BF16 head agrees with the FP32 head within FP32 summation noise",
         max_abs / std::max(scale, 1e-30));
  check(cudaStreamDestroy(stream), "stream destroy");
}

// ---- V2 coupled drafts: the sampled Markov step ---------------------------------
// The claim of coupled drafts: a sampled Markov step draws EXACTLY the token the
// target's sampler (mirage_deepseek_v4_sample, the full-vocab definition the serve's
// verify rows use) draws from the same full logits at the same position and words,
// whenever the M7b exchange resolves (path 0) or scans (path 1); the full-exchange
// fallback (path 2) keeps the greedy token. Ranks are emulated in one process: every
// rank's block is written straight into its slot of the shared receive buffer (the
// in-place all-gather's layout), so the "gathers" are free.
using SamplerParamsV4 = mirage::backends::deepseek_v4_ffn::SamplerParams;
using SamplerDecisionV4 = mirage::backends::deepseek_v4_ffn::SamplerDecision;
struct CoupledDirect {
  long long token{-1}, reference{-1}, greedy{-1};
  std::uint32_t path{};
};
struct CoupledRig {
  std::size_t block_bytes{mirage_deepseek_v4_sampler_tp_block_bytes(kWorld)};
  Device<float> full{static_cast<std::size_t>(kVocab)};
  std::array<std::unique_ptr<Device<float>>, kWorld> m7b;               // [64 + part] per rank
  std::array<std::unique_ptr<Device<std::uint8_t>>, kWorld> tp_ws, markov_ws;
  Device<std::uint8_t> blocks{4 * block_bytes};
  Device<long long> slots{kWorld}, token{1}, out{1}, reference{1};
  Device<Pair> pairs{kWorld};
  Device<SamplerParamsV4> params{1};
  Device<SamplerDecisionV4> decision{1};
  Device<std::uint8_t> full_ws{mirage_deepseek_v4_sampler_workspace_bytes(kVocab) + 256};
  Device<std::uint16_t> embed_out{static_cast<std::size_t>(kRank)};
  CoupledRig() {
    for (int r = 0; r < kWorld; ++r) {
      m7b[r] = std::make_unique<Device<float>>(64 + static_cast<std::size_t>(kPart));
      tp_ws[r] = std::make_unique<Device<std::uint8_t>>(mirage_deepseek_v4_sampler_tp_workspace_bytes(kPart) + 256);
      markov_ws[r] = std::make_unique<Device<std::uint8_t>>(MIRAGE_V41_DSPARK_MARKOV_WORKSPACE_BYTES);
    }
  }
  // The biased full logits of one row for `token` (rank r's quarter at r * part) and the
  // gathered pairs; checks the values variant against the greedy kernel's bits.
  bool prepare(const float* logits_row, long long tok, const void* embed,
               const std::array<std::unique_ptr<Device<std::uint16_t>>, kWorld>& heads) {
    token.upload({tok});
    std::vector<Pair> host(kWorld);
    bool same = true;
    Device<std::uint8_t> greedy_ws(MIRAGE_V41_DSPARK_MARKOV_WORKSPACE_BYTES);
    Device<std::uint16_t> greedy_embed(kRank);
    for (int r = 0; r < kWorld; ++r) {
      auto& ws = *markov_ws[r];
      check(mirage_v41_dspark_markov_local_values(logits_row, token.ptr, embed, heads[r]->ptr,
                                                  static_cast<long long>(r) * kPart, embed_out.ptr, ws.ptr,
                                                  ws.ptr + kMarkovPairs, full.ptr + static_cast<std::size_t>(r) * kPart,
                                                  nullptr),
            "markov local values");
      check(mirage_v41_dspark_markov_local(logits_row, token.ptr, embed, heads[r]->ptr, static_cast<long long>(r) * kPart,
                                           greedy_embed.ptr, greedy_ws.ptr, greedy_ws.ptr + kMarkovPairs, nullptr),
            "markov local");
      check(cudaDeviceSynchronize(), "markov local sync");
      same = same && dump(ws.ptr + kMarkovPairs, 8) == dump(greedy_ws.ptr + kMarkovPairs, 8) &&
             dump(embed_out.ptr, kRank * 2) == dump(greedy_embed.ptr, kRank * 2);
      check(cudaMemcpy(&host[r], ws.ptr + kMarkovPairs, sizeof(Pair), cudaMemcpyDeviceToHost), "pair");
    }
    pairs.upload(host);
    // The pair is the max of the stored quarter (value bits and id).
    const auto values = full.download();
    for (int r = 0; r < kWorld && tok >= 0; ++r) {
      int best = -1;
      for (int v = 0; v < kPart; ++v) {
        const float x = values[static_cast<std::size_t>(r) * kPart + v];
        if (best < 0 || x > values[static_cast<std::size_t>(r) * kPart + best]) best = v;
      }
      const float top = values[static_cast<std::size_t>(r) * kPart + best];
      same = same && std::memcmp(&top, &host[r].value, 4) == 0 && host[r].index == r * kPart + best;
    }
    return same;
  }
  // One coupled draw over the prepared row (the plugin's sequence) and the reference.
  CoupledDirect draw(const MirageV41DsparkSampling& sampling, unsigned long long position) {
    CoupledDirect result;
    check(mirage_v41_dspark_markov_select(pairs.ptr, kWorld, out.ptr, nullptr), "select");
    check(cudaDeviceSynchronize(), "select sync");
    result.greedy = out.download()[0];
    for (int r = 0; r < kWorld; ++r) {
      check(mirage_v41_dspark_markov_sample_prepare(pairs.ptr, kWorld, m7b[r]->ptr, &sampling, position, params.ptr,
                                                    nullptr),
            "sample prepare");
      check(cudaMemcpy(m7b[r]->ptr + 64, full.ptr + static_cast<std::size_t>(r) * kPart, kPart * 4,
                       cudaMemcpyDeviceToDevice),
            "shard copy");
      check(static_cast<cudaError_t>(mirage_deepseek_v4_sample_tp_local(
                m7b[r]->ptr, 64, kPart, r, kWorld, params.ptr, tp_ws[r]->ptr,
                blocks.ptr + static_cast<std::size_t>(r) * block_bytes, nullptr)),
            "tp local");
    }
    check(static_cast<cudaError_t>(mirage_deepseek_v4_sample_tp_merge(blocks.ptr, kWorld, params.ptr, decision.ptr, nullptr)),
          "tp merge");
    if (!(sampling.top_p < 1.0F)) {
      for (int r = 0; r < kWorld; ++r)
        check(static_cast<cudaError_t>(mirage_deepseek_v4_sample_tp_scan(decision.ptr, 64, kPart, r, tp_ws[r]->ptr,
                                                                         slots.ptr + r, nullptr)),
              "tp scan");
      check(static_cast<cudaError_t>(mirage_deepseek_v4_sample_tp_finish(slots.ptr, decision.ptr, nullptr)), "tp finish");
    }
    check(mirage_v41_dspark_markov_sample_finish(decision.ptr, out.ptr, nullptr), "sample finish");
    // The target's full-vocab draw from the same logits, words and position.
    check(static_cast<cudaError_t>(mirage_deepseek_v4_sample(full.ptr, kVocab, params.ptr, full_ws.ptr, reference.ptr,
                                                             nullptr, nullptr)),
          "reference sample");
    check(cudaDeviceSynchronize(), "coupled sync");
    result.token = out.download()[0];
    result.reference = reference.download()[0];
    result.path = decision.download()[0].path;
    return result;
  }
};

void coupled_markov_test() {
  std::printf("-- coupled Markov step (V2)\n");
  std::vector<float> logits(static_cast<std::size_t>(kBlock) * kVocab);
  for (std::size_t i = 0; i < logits.size(); ++i) {
    const std::uint64_t h = splitmix(70 + i);  // as markov_test: 2^0..2^4, sparse spikes 2^5..2^9
    const std::uint32_t exponent = 127U + static_cast<std::uint32_t>(h % 5U) + ((h >> 40) % 2048U == 0U ? 5U : 0U);
    const std::uint32_t bits =
        ((h >> 3) & 0x80000000U) | (exponent << 23) | static_cast<std::uint32_t>((h >> 8) & 0x7fffffU);
    std::memcpy(&logits[i], &bits, 4);
  }
  // Row 1: mild logits (|x| < 4) so that the nucleus spans many tokens.
  for (int v = 0; v < kVocab; ++v)
    logits[static_cast<std::size_t>(kVocab) + v] =
        static_cast<float>(static_cast<double>(splitmix(5000 + static_cast<std::uint64_t>(v)) % 8001) / 2000.0 - 2.0);
  Device<float> d_logits(logits.size());
  d_logits.upload(logits);
  Device<std::uint16_t> d_embed(static_cast<std::size_t>(kVocab) * kRank);
  fill_bf16(d_embed, 201, 120, 7);
  std::array<std::unique_ptr<Device<std::uint16_t>>, kWorld> heads;
  for (int r = 0; r < kWorld; ++r) {
    heads[r] = std::make_unique<Device<std::uint16_t>>(static_cast<std::size_t>(kPart) * kRank);
    fill_bf16(*heads[r], 310 + r, 120, 7);
  }
  CoupledRig rig;
  const std::array<MirageV41DsparkSampling, 7> settings{{
      {1U, 1.0F, 0.95F, 0U, 7ULL},     // the DeepSeek recipe default (Claude CLI)
      {1U, 0.8F, 0.95F, 0U, 11ULL},
      {1U, 1.0F, 1.0F, 0U, 3ULL},      // no nucleus cut: resolved or owner scan
      {1U, 1.0F, 0.95F, 40U, 5ULL},    // top-k
      {1U, 0.6F, 0.5F, 0U, 1ULL << 40},
      {1U, 30.0F, 1.0F, 0U, 9ULL},     // flat: every token positive -> owner scan
      {1U, 30.0F, 0.95F, 0U, 13ULL},   // flat with a cut -> the full fallback (greedy)
  }};
  std::array<std::size_t, 3> paths{};
  std::size_t draws = 0, mismatched = 0, fallback_not_greedy = 0, distinct = 0;
  bool bits_ok = true;
  for (int row = 0; row < 2; ++row) {
    const long long tok = row == 0 ? 4242 : 3 * kPart + 17;
    bits_ok = rig.prepare(d_logits.ptr + static_cast<std::size_t>(row) * kVocab, tok, d_embed.ptr, heads) && bits_ok;
    for (const auto& sampling : settings)
      for (unsigned long long position : {2ULL, 77ULL, 1002ULL, 65537ULL, (1ULL << 33) + 5ULL}) {
        const auto result = rig.draw(sampling, position);
        ++draws;
        ++paths.at(std::min<std::uint32_t>(result.path, 2U));
        distinct += result.token != result.greedy;
        if (result.path <= 1U) mismatched += result.token != result.reference;
        else fallback_not_greedy += result.token != result.greedy;
      }
  }
  std::printf("coupled draws %zu: resolved %zu, owner scan %zu, full fallback %zu; not the greedy token %zu\n", draws,
              paths[0], paths[1], paths[2], distinct);
  expect(bits_ok, "values variant: pair + embed bits == the greedy kernel's; the pair is the stored quarter's max");
  expect(mismatched == 0, "coupled draw == the target sampler's full-vocab draw (same logits, words, position)",
         static_cast<double>(mismatched));
  expect(fallback_not_greedy == 0, "full-exchange fallback keeps the greedy token", static_cast<double>(fallback_not_greedy));
  expect(paths[0] > 0 && paths[1] > 0 && paths[2] > 0 && distinct > 0,
         "the cases cover resolved, owner-scan and fallback draws, and draws other than the argmax");
  // Invalid token: every pair (-inf, INT_MAX) -> degenerate -> the greedy -1 survives.
  {
    rig.prepare(d_logits.ptr, -3, d_embed.ptr, heads);
    const auto result = rig.draw(settings[0], 9);
    expect(result.token == -1 && result.greedy == -1, "coupled step with an invalid token emits -1 (fail closed)");
  }
  // Argument checks: greedy mode / no temperature are refused before any launch.
  {
    MirageV41DsparkSampling greedy{0U, 1.0F, 1.0F, 0U, 0ULL}, cold{1U, 0.0F, 1.0F, 0U, 0ULL};
    expect(mirage_v41_dspark_markov_sample_prepare(rig.pairs.ptr, kWorld, rig.m7b[0]->ptr, &greedy, 0, rig.params.ptr,
                                                   nullptr) == cudaErrorInvalidValue &&
               mirage_v41_dspark_markov_sample_prepare(rig.pairs.ptr, kWorld, rig.m7b[0]->ptr, &cold, 0,
                                                       rig.params.ptr, nullptr) == cudaErrorInvalidValue,
           "sample_prepare refuses mode 0 and temperature 0");
  }
  if (bench) {
    Timer timer;
    rig.prepare(d_logits.ptr, 4242, d_embed.ptr, heads);
    const double us = timer.us([&] {
      check(mirage_v41_dspark_markov_local_values(d_logits.ptr, rig.token.ptr, d_embed.ptr, heads[0]->ptr, 0,
                                                  rig.embed_out.ptr, rig.markov_ws[0]->ptr,
                                                  rig.markov_ws[0]->ptr + kMarkovPairs, rig.full.ptr, nullptr),
            "bench values");
      check(mirage_v41_dspark_markov_sample_prepare(rig.pairs.ptr, kWorld, rig.m7b[0]->ptr, &settings[0], 1002,
                                                    rig.params.ptr, nullptr),
            "bench prepare");
      check(static_cast<cudaError_t>(mirage_deepseek_v4_sample_tp_local(rig.m7b[0]->ptr, 64, kPart, 0, kWorld,
                                                                        rig.params.ptr, rig.tp_ws[0]->ptr,
                                                                        rig.blocks.ptr, nullptr)),
            "bench local");
      check(static_cast<cudaError_t>(mirage_deepseek_v4_sample_tp_merge(rig.blocks.ptr, kWorld, rig.params.ptr,
                                                                        rig.decision.ptr, nullptr)),
            "bench merge");
      check(mirage_v41_dspark_markov_sample_finish(rig.decision.ptr, rig.out.ptr, nullptr), "bench finish");
    });
    std::printf("time coupled Markov step kernels (one rank, no collectives): %.1f us\n", us);
  }
}

// The coupled Markov nodes through the Plugin: MIRAGE_V41_DSPARK_COUPLED=1 instances
// with a shared ActivationInput::dspark_sampling, the five markov.i launches through a
// multi-pass record / replay of the collectives (3-4 gathers per node), rank-identical
// outputs equal to the direct sequence at position launch.position + 2 + i, mode 0 ==
// the greedy chain bytes, and a sampled launch on an instance without the scratch fails.
void coupled_plugin_test() {
  std::printf("-- coupled Markov nodes through the Plugin (V2)\n");
  const auto& plugin = v41::resident_plugin();
  CUcontext context{};
  check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
  auto world = std::make_shared<FakeWorld>();
  auto channel = std::make_shared<v41::DsparkSampling>();
  const auto activation = [&](int rank) {
    v41::ActivationInput value{};
    value.expected_context = context;
    value.context_owner = std::shared_ptr<const void>(new int(0), [](const void* p) { delete static_cast<const int*>(p); });
    value.tensor_parallel_opaque = world.get();
    value.all_reduce_bf16 = &FakeWorld::all_reduce_bf16;
    value.all_reduce_fp32 = &FakeWorld::all_reduce_fp32;
    value.all_gather_fp32 = &FakeWorld::all_gather_fp32;
    value.tensor_parallel_rank = static_cast<std::uint32_t>(rank);
    value.tensor_parallel_world = kWorld;
    value.dspark_sampling = channel;
    return value;
  };
  std::array<Nodes, kWorld> rank_nodes;
  std::array<std::vector<const ResidentNodeDescriptorV1*>, kWorld> descriptors;
  for (int rank = 0; rank < kWorld; ++rank) {
    rank_nodes[rank] = plan_nodes(rank);
    for (const auto& node : rank_nodes[rank]) descriptors[rank].push_back(&node->descriptor);
  }
  std::array<void*, kWorld> instances{};
  setenv("MIRAGE_V41_DSPARK_COUPLED", "1", 1);
  bool created = true;
  for (int rank = 0; rank < kWorld; ++rank) {
    const auto input = activation(rank);
    const char* reason = nullptr;
    instances[rank] = plugin.create(&input, descriptors[rank].data(), descriptors[rank].size(), &reason);
    if (instances[rank] == nullptr) {
      std::printf("  create rank %d: %s\n", rank, reason == nullptr ? "(null)" : reason);
      created = false;
    }
  }
  unsetenv("MIRAGE_V41_DSPARK_COUPLED");
  void* plain = nullptr;  // created without the switch: no scratch
  {
    const auto input = activation(0);
    plain = plugin.create(&input, descriptors[0].data(), descriptors[0].size(), nullptr);
  }
  expect(created && plain != nullptr, "create with and without MIRAGE_V41_DSPARK_COUPLED");
  if (!created || plain == nullptr) return;
  // Data (rank-specific Markov head quarters refilled per rank, as plugin_test).
  Device<float> d_logits(static_cast<std::size_t>(kBlock) * kVocab);
  {
    // A flat floor plus ~130 spikes per row within ~3 logits of each other: the
    // nucleus is a few dozen spikes (the resolved path) and draws differ from the argmax.
    std::vector<float> logits(d_logits.count);
    for (std::size_t i = 0; i < logits.size(); ++i) {
      const std::uint64_t h = splitmix(1902 + i);
      logits[i] = static_cast<float>(static_cast<double>(h % 6001) / 1000.0 - 3.0) +
                  ((h >> 32) % 997U == 0U ? 14.0F + static_cast<float>((h >> 44) % 3001U) / 1000.0F : 0.0F);
    }
    d_logits.upload(logits);
  }
  Device<std::uint16_t> d_markov_embed(static_cast<std::size_t>(kVocab) * kRank), d_head(static_cast<std::size_t>(kPart) * kRank);
  fill_bf16(d_markov_embed, 1906, 120, 7);
  std::array<std::unique_ptr<Device<std::uint16_t>>, kWorld> heads;
  for (int r = 0; r < kWorld; ++r) {
    heads[r] = std::make_unique<Device<std::uint16_t>>(static_cast<std::size_t>(kPart) * kRank);
    fill_bf16(*heads[r], 1940 + static_cast<std::uint64_t>(r), 120, 7);
  }
  const auto fill_rank = [&](int rank) {
    check(cudaMemcpy(d_head.ptr, heads[rank]->ptr, d_head.count * 2, cudaMemcpyDeviceToDevice), "head copy");
  };
  std::array<std::unique_ptr<Device<long long>>, kBlock + 1> d_tokens;
  std::array<std::unique_ptr<Device<std::uint16_t>>, kBlock> d_embeds;
  for (int i = 0; i <= kBlock; ++i) d_tokens[i] = std::make_unique<Device<long long>>(1);
  for (int i = 0; i < kBlock; ++i) d_embeds[i] = std::make_unique<Device<std::uint16_t>>(kRank);
  Device<std::uint8_t> d_workspace(MIRAGE_V41_DSPARK_MARKOV_WORKSPACE_BYTES);
  cudaStream_t stream{};
  check(cudaStreamCreate(&stream), "stream");
  constexpr unsigned long long anchor = 1000;
  // Runs markov.0..4 on every rank; returns false on a launch failure.
  const auto run_chain = [&](long long first, std::array<long long, kBlock>& tokens) {
    d_tokens[0]->upload({first});
    bool identical = true;
    for (int step = 0; step < kBlock; ++step) {
      world->base = world->stash.size();
      std::vector<std::uint8_t> reference;
      std::vector<std::uint8_t> previous;
      constexpr int passes = 5;  // the node's 3-4 sequential gathers need as many replays
      for (int pass = 0; pass < passes; ++pass) {
        world->replay = pass > 0;
        for (int rank = 0; rank < kWorld; ++rank) {
          world->rank = rank;
          world->calls[static_cast<std::size_t>(rank)] = world->base;
          fill_rank(rank);
          const auto& node = *rank_nodes[rank][3 + static_cast<std::size_t>(step)];
          const std::array<const void*, 2> inputs{d_logits.ptr, d_tokens[step]->ptr};
          const std::array<void*, 2> outputs{d_tokens[step + 1]->ptr, d_embeds[step]->ptr};
          const std::array<const void*, 2> operands{d_markov_embed.ptr, d_head.ptr};
          ResidentLaunchV1 launch{};
          launch.descriptor = &node.descriptor;
          launch.inputs = inputs.data();
          launch.outputs = outputs.data();
          launch.resident_operands = operands.data();
          launch.workspace = d_workspace.ptr;
          launch.tokens = 1;
          launch.position = anchor;
          launch.stream = stream;
          if (plugin.launch(instances[rank], &launch) != 0) return false;
          check(cudaStreamSynchronize(stream), "plugin stream");
          if (pass >= passes - 2) {
            auto bytes = dump(d_tokens[step + 1]->ptr, 8);
            const auto embed = dump(d_embeds[step]->ptr, kRank * 2);
            bytes.insert(bytes.end(), embed.begin(), embed.end());
            if (pass == passes - 2) {
              if (rank == 0) previous = bytes;
              identical = identical && bytes == previous;
            } else {
              if (rank == 0) reference = bytes;
              identical = identical && bytes == reference && bytes == previous;  // stable and rank-identical
            }
          }
        }
      }
      std::memcpy(&tokens[step], reference.data(), 8);
      check(cudaMemcpy(d_tokens[step + 1]->ptr, reference.data(), 8, cudaMemcpyHostToDevice), "token");
    }
    return identical;
  };
  CoupledRig rig;
  const MirageV41DsparkSampling sampling{1U, 1.0F, 0.95F, 0U, 7ULL};
  *channel = v41::DsparkSampling{1U, sampling.temperature, sampling.top_p, sampling.top_k, sampling.seed};
  std::array<long long, kBlock> coupled{};
  const long long first = 2LL * kPart + 77;
  const bool coupled_ok = run_chain(first, coupled);
  expect(coupled_ok, "plugin coupled markov.0..4: rank-identical and stable over the replays");
  bool direct_ok = coupled_ok;
  long long previous = first;
  std::size_t resolved = 0, not_greedy = 0;
  for (int step = 0; step < kBlock && coupled_ok; ++step) {
    rig.prepare(d_logits.ptr + static_cast<std::size_t>(step) * kVocab, previous, d_markov_embed.ptr, heads);
    const auto direct = rig.draw(sampling, anchor + 2 + static_cast<unsigned long long>(step));
    std::printf("coupled step %d: token %lld (direct %lld, target sampler %lld, greedy %lld, path %u)\n", step,
                coupled[step], direct.token, direct.reference, direct.greedy, direct.path);
    direct_ok = direct_ok && coupled[step] == direct.token && (direct.path > 1U || direct.token == direct.reference);
    resolved += direct.path == 0U;
    not_greedy += direct.token != direct.greedy;
    previous = coupled[step];
  }
  expect(direct_ok, "plugin coupled chain == direct sequence == the target sampler at anchor + 2 + i");
  expect(resolved == kBlock && not_greedy > 0, "the plugin chain resolved every draw and drew other than the argmax",
         static_cast<double>(not_greedy));
  // Mode 0 on a coupled instance: the greedy chain, byte for byte.
  *channel = v41::DsparkSampling{};
  std::array<long long, kBlock> greedy{};
  const bool greedy_ok = run_chain(first, greedy);
  bool greedy_chain = greedy_ok;
  previous = first;
  for (int step = 0; step < kBlock && greedy_ok; ++step) {
    rig.prepare(d_logits.ptr + static_cast<std::size_t>(step) * kVocab, previous, d_markov_embed.ptr, heads);
    check(mirage_v41_dspark_markov_select(rig.pairs.ptr, kWorld, rig.out.ptr, nullptr), "select");
    check(cudaDeviceSynchronize(), "select sync");
    greedy_chain = greedy_chain && greedy[step] == rig.out.download()[0];
    previous = greedy[step];
  }
  expect(greedy_chain, "mode 0 on a coupled instance == the greedy argmax chain");
  // A sampled launch on an instance created without the switch fails closed.
  {
    *channel = v41::DsparkSampling{1U, 1.0F, 0.95F, 0U, 7ULL};
    fill_rank(0);
    d_tokens[0]->upload({first});
    const std::array<const void*, 2> inputs{d_logits.ptr, d_tokens[0]->ptr};
    const std::array<void*, 2> outputs{d_tokens[1]->ptr, d_embeds[0]->ptr};
    const std::array<const void*, 2> operands{d_markov_embed.ptr, d_head.ptr};
    ResidentLaunchV1 launch{};
    launch.descriptor = &rank_nodes[0][3]->descriptor;
    launch.inputs = inputs.data();
    launch.outputs = outputs.data();
    launch.resident_operands = operands.data();
    launch.workspace = d_workspace.ptr;
    launch.tokens = 1;
    launch.position = anchor;
    launch.stream = stream;
    expect(plugin.launch(plain, &launch) != 0, "a sampled Markov launch without the coupled scratch fails closed");
    *channel = v41::DsparkSampling{};
  }
  for (auto* instance : instances) plugin.destroy(instance);
  plugin.destroy(plain);
  check(cudaStreamDestroy(stream), "stream destroy");
}

}  // namespace

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;
  check(cudaSetDevice(0), "cudaSetDevice");
  check(cudaFree(nullptr), "context");
  int major{}, minor{};
  check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), "major");
  check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), "minor");
  std::printf("device sm_%d%d\n", major, minor);
  embedding_test();
  main_proj_test(1);
  main_proj_test(6);
  main_proj_test(kWindow);
  router_test();
  markov_test();
  confidence_test();
  plugin_test();
  head_test();
  head_bf16_test();
  head_fp8_test();
  coupled_markov_test();
  coupled_plugin_test();
  if (failures != 0) {
    std::printf("V4.1 dspark glue gate FAILED (%d)\n", failures);
    return 1;
  }
  std::printf("V4.1 dspark glue gate passed\n");
  return 0;
}
