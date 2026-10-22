// Host models of the DSpark drafter arithmetic for the M3b kernel tests
// (v41_dspark_window_append_test.cu, v41_dspark_attention_test.cu): the official
// inference/model.py and kernel.py formulas in double, with every quantization
// the official stack performs made explicit (BF16 round to nearest even, the
// act_quant E4M3 round trip with UE8M0 32-blocks, the FP8 weights' 32 x 32
// UE8M0 block scales, the BF16 fold of wo_a, the FP32 R4 fold of wo_b). Plus
// the CUDA / plugin plumbing the two tests share (buffers, descriptors, RNG).
#pragma once

#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"
#include "mirage/kernel_plugin.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace dspark_test {

constexpr int kHidden = 5120, kHeadDim = 512, kRopePairs = 32, kQRank = 1280, kORank = 1024;
constexpr int kHeads = 64, kGroups = 8, kWorld = 4, kWindow = 128, kBlock = 5, kHc = 4;
constexpr int kLocalHeads = kHeads / kWorld, kLocalGroups = kGroups / kWorld;
constexpr int kORows = kLocalGroups * kORank;  // 2,048: one rank's wo_b K slice

inline void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
inline void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS)
    throw std::runtime_error(std::string(what) + ": driver error " + std::to_string(static_cast<int>(status)));
}

// ---- numbers ---------------------------------------------------------------------------
inline float bf16_to_float(std::uint16_t bits) {
  const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &wide, 4);
  return value;
}
inline std::uint16_t float_to_bf16(float value) {  // round to nearest even (finite inputs)
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}
inline float bf16_round(double value) { return bf16_to_float(float_to_bf16(static_cast<float>(value))); }

// float(UE8M0 e) as torch does (0: 2^-127, 255: NaN).
inline float e8m0_to_float(std::uint8_t e) {
  if (e == 255) return std::nanf("");
  return std::ldexp(1.0F, static_cast<int>(e) - 127);
}
inline std::uint8_t e8m0_of_pow2(float s) {  // s = 2^k exactly
  int exponent = 0;
  const float mantissa = std::frexp(s, &exponent);  // s = mantissa * 2^exponent, mantissa = 0.5
  if (mantissa != 0.5F) throw std::runtime_error("e8m0_of_pow2: not a power of two");
  return static_cast<std::uint8_t>(exponent - 1 + 127);
}
// E4M3 (fn): bias 7, subnormal step 2^-9, max 448; round to nearest even, saturate.
inline float e4m3_round(float x) {
  if (std::isnan(x)) return x;
  const float magnitude = std::fabs(x);
  if (magnitude >= 448.0F) return std::copysign(448.0F, x);
  float step;
  if (magnitude < std::ldexp(1.0F, -6)) {
    step = std::ldexp(1.0F, -9);
  } else {
    int exponent = 0;
    std::frexp(magnitude, &exponent);  // magnitude in [2^(e-1), 2^e)
    step = std::ldexp(1.0F, exponent - 1 - 3);
  }
  const double units = static_cast<double>(magnitude) / step;
  double rounded = std::nearbyint(units);  // default rounding: nearest even
  float value = static_cast<float>(rounded * step);
  if (value > 448.0F) value = 448.0F;  // 464 would be the NaN code: saturate
  return std::copysign(value, x);
}
inline std::uint8_t e4m3_code(float value) {  // of an E4M3-representable value
  if (value == 0.0F) return std::signbit(value) ? 0x80 : 0x00;
  const std::uint8_t sign = std::signbit(value) ? 0x80 : 0x00;
  const float magnitude = std::fabs(value);
  if (magnitude < std::ldexp(1.0F, -6)) {
    const int mantissa = static_cast<int>(std::lround(magnitude / std::ldexp(1.0F, -9)));
    return static_cast<std::uint8_t>(sign | mantissa);
  }
  int exponent = 0;
  const float fraction = std::frexp(magnitude, &exponent);  // [0.5, 1)
  const int biased = exponent - 1 + 7;
  const int mantissa = static_cast<int>(std::lround((fraction * 2.0F - 1.0F) * 8.0F));
  if (biased < 1 || biased > 15 || mantissa < 0 || mantissa > 7) throw std::runtime_error("e4m3_code range");
  return static_cast<std::uint8_t>(sign | (biased << 3) | mantissa);
}
inline float e4m3_decode(std::uint8_t code) {
  const bool negative = (code & 0x80) != 0;
  const int biased = (code >> 3) & 15, mantissa = code & 7;
  float value;
  if (biased == 0) value = static_cast<float>(mantissa) * std::ldexp(1.0F, -9);
  else if (biased == 15 && mantissa == 7) value = std::nanf("");
  else value = std::ldexp(1.0F + static_cast<float>(mantissa) / 8.0F, biased - 7);
  return negative ? -value : value;
}

// The admitted act_quant's scale: 2^ceil(log2(max(amax, 1e-4) / 448)) with the
// kernel's float constants (cuda/decode_twins_v41.cu act_quant_scale).
inline float from_bits(std::uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, 4);
  return value;
}
inline float act_quant_scale(float amax) {
  const float v = std::fmax(amax, from_bits(0x38d1b717U)) * from_bits(0x3b124925U);
  std::uint32_t bits;
  std::memcpy(&bits, &v, 4);
  const int exponent = static_cast<int>((bits >> 23) & 255U) - 127 + (((bits & 0x7fffffU) != 0U) ? 1 : 0);
  return std::ldexp(1.0F, exponent);
}
// act_quant of one row of `columns` BF16 values (float), 32-blocks: E4M3 codes,
// UE8M0 scale bytes, and the dequantized values float(q) * s (`inplace` rounds
// them to BF16 as the official in-place form stores them).
inline void act_quant_row(const float* x, int columns, std::uint8_t* codes, std::uint8_t* scales,
                          float* dequant, bool inplace) {
  for (int block = 0; block < columns / 32; ++block) {
    float amax = 0.0F;
    for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[block * 32 + i]));
    const float s = act_quant_scale(amax);
    if (scales != nullptr) scales[block] = e8m0_of_pow2(s);
    for (int i = 0; i < 32; ++i) {
      const float scaled = std::fmin(std::fmax(x[block * 32 + i] / s, -448.0F), 448.0F);
      const float q = e4m3_round(scaled);
      if (codes != nullptr) codes[block * 32 + i] = e4m3_code(q);
      if (dequant != nullptr) {
        const float value = q * s;
        dequant[block * 32 + i] = inplace ? bf16_round(value) : value;
      }
    }
  }
}

// ---- random data -----------------------------------------------------------------------
struct Rng {
  std::uint64_t state;
  explicit Rng(std::uint64_t seed) : state(seed) {}
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
  double uniform(double low, double high) { return low + (high - low) * uniform(); }
  double normal() {
    const double u = uniform() + 0x1.0p-60, v = uniform();
    return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
  }
};

// FP8 E4M3 weights [rows][cols] with UE8M0 scales of 32 x 32 blocks ([rows/32][cols/32]),
// quantized from Gaussian values of standard deviation `sigma`; value(r, c) is the
// dequantized weight float(q) * s the GEMM cubins multiply.
inline const std::array<float, 256>& e4m3_table() {
  static const std::array<float, 256> table = [] {
    std::array<float, 256> t{};
    for (int code = 0; code < 256; ++code) t[static_cast<std::size_t>(code)] = e4m3_decode(static_cast<std::uint8_t>(code));
    return t;
  }();
  return table;
}
struct Fp8Matrix {
  int rows{}, cols{};
  std::vector<std::uint8_t> codes, scales;
  std::vector<float> block_scale;  // float(UE8M0) per 32 x 32 block
  float value(int r, int c) const {
    return e4m3_table()[codes[static_cast<std::size_t>(r) * cols + c]] *
           block_scale[static_cast<std::size_t>(r / 32) * (cols / 32) + c / 32];
  }
};
inline Fp8Matrix make_fp8_matrix(int rows, int cols, double sigma, Rng& rng) {
  if (rows % 32 != 0 || cols % 32 != 0) throw std::runtime_error("make_fp8_matrix: 32-blocks");
  Fp8Matrix m;
  m.rows = rows;
  m.cols = cols;
  m.codes.resize(static_cast<std::size_t>(rows) * cols);
  m.scales.resize(static_cast<std::size_t>(rows / 32) * (cols / 32));
  m.block_scale.resize(m.scales.size());
  std::vector<float> raw(1024);
  for (int rb = 0; rb < rows / 32; ++rb)
    for (int cb = 0; cb < cols / 32; ++cb) {
      float amax = 0.0F;
      for (int i = 0; i < 32; ++i)
        for (int j = 0; j < 32; ++j) {
          raw[i * 32 + j] = bf16_round(rng.normal() * sigma);
          amax = std::fmax(amax, std::fabs(raw[i * 32 + j]));
        }
      const float s = act_quant_scale(amax);
      const std::size_t block = static_cast<std::size_t>(rb) * (cols / 32) + cb;
      m.scales[block] = e8m0_of_pow2(s);
      m.block_scale[block] = s;
      for (int i = 0; i < 32; ++i)
        for (int j = 0; j < 32; ++j) {
          const float q = e4m3_round(std::fmin(std::fmax(raw[i * 32 + j] / s, -448.0F), 448.0F));
          m.codes[static_cast<std::size_t>(rb * 32 + i) * cols + (cb * 32 + j)] = e4m3_code(q);
        }
    }
  return m;
}
// The BF16 fold of wo_a (convert.py / the gemvx twin): bf16(float(q) * s) per element.
inline float folded_bf16(const Fp8Matrix& m, int r, int c) { return bf16_round(m.value(r, c)); }

inline std::vector<std::uint16_t> random_bf16(std::size_t count, double sigma, Rng& rng) {
  std::vector<std::uint16_t> out(count);
  for (auto& v : out) v = float_to_bf16(static_cast<float>(rng.normal() * sigma));
  return out;
}
inline std::vector<std::uint16_t> uniform_bf16(std::size_t count, double low, double high, Rng& rng) {
  std::vector<std::uint16_t> out(count);
  for (auto& v : out) v = float_to_bf16(static_cast<float>(rng.uniform(low, high)));
  return out;
}
inline std::vector<float> as_float(const std::vector<std::uint16_t>& bf16) {
  std::vector<float> out(bf16.size());
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_float(bf16[i]);
  return out;
}

// ---- official formulas (double) ------------------------------------------------------
// y[n] = bf16(sum_k x_deq[k] * W(n, k)) for one row (the fp8_gemm cubin's chain in double).
inline void fp8_gemm_row(const float* x_deq, const Fp8Matrix& w, float* y) {
  const auto& table = e4m3_table();
  for (int n = 0; n < w.rows; ++n) {
    const std::uint8_t* row = &w.codes[static_cast<std::size_t>(n) * w.cols];
    const float* scales = &w.block_scale[static_cast<std::size_t>(n / 32) * (w.cols / 32)];
    double acc = 0.0;
    for (int kb = 0; kb < w.cols / 32; ++kb) {
      double block = 0.0;
      for (int k = kb * 32; k < kb * 32 + 32; ++k) block += static_cast<double>(x_deq[k]) * table[row[k]];
      acc += block * scales[kb];
    }
    y[n] = bf16_round(acc);
  }
}
// RMSNorm (eps 1e-20): bf16(w[i] * x[i] * rsqrt(mean(x^2) + eps)).
inline void rmsnorm_row(const float* x, const float* weight, int n, float* out) {
  double sum = 0.0;
  for (int i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * x[i];
  const double scale = 1.0 / std::sqrt(sum / n + 1e-20);
  for (int i = 0; i < n; ++i) out[i] = bf16_round(static_cast<double>(weight[i]) * (x[i] * scale));
}
// The window layers' RoPE on dims 448..511 of one 512-wide head at `position`
// (base 10,000; the frequency and phase as glue base_rope computes them in float).
inline void rope_head(float* head, long long position, bool inverse) {
  for (int pair = 0; pair < kRopePairs; ++pair) {
    const float frequency = 1.0F / std::pow(10000.0F, static_cast<float>(pair) / 32.0F);
    const float phase = static_cast<float>(position) * frequency;
    double sine = std::sin(static_cast<double>(phase)), cosine = std::cos(static_cast<double>(phase));
    if (inverse) sine = -sine;
    const int offset = kHeadDim - 2 * kRopePairs + 2 * pair;
    const double real = head[offset], imag = head[offset + 1];
    head[offset] = bf16_round(real * cosine - imag * sine);
    head[offset + 1] = bf16_round(imag * cosine + real * sine);
  }
}
// The window KV of one position: act_quant(rope(kv_norm(wkv(x)), position)) in place
// values (BF16), from the act_quant'ed x_deq row [5120].
inline void window_kv_row(const float* x_deq, const Fp8Matrix& wkv, const float* kv_norm, long long position,
                          float* kv) {
  std::vector<float> projected(kHeadDim);
  fp8_gemm_row(x_deq, wkv, projected.data());
  rmsnorm_row(projected.data(), kv_norm, kHeadDim, kv);
  rope_head(kv, position, false);
  act_quant_row(kv, kHeadDim, nullptr, nullptr, kv, true);
}

// hc_mixes + hc_split_sinkhorn (kernel.py): pre[4], post[4], comb[4][4] of one row's
// hc stream [4][5120] (BF16 values).
struct Mixes {
  std::array<double, kHc> pre{}, post{};
  std::array<double, kHc * kHc> comb{};
};
inline Mixes hc_mixes(const float* hc, const float* fn, const float* scale, const float* base) {
  constexpr int n = kHc * kHidden, mix = (2 + kHc) * kHc;
  double sum = 0.0;
  for (int e = 0; e < n; ++e) sum += static_cast<double>(hc[e]) * hc[e];
  const double rsqrt = 1.0 / std::sqrt(sum / n + 1e-20);
  std::array<double, mix> mixes{};
  for (int j = 0; j < mix; ++j) {
    double acc = 0.0;
    const float* row = fn + static_cast<std::size_t>(j) * n;
    for (int e = 0; e < n; ++e) acc += static_cast<double>(row[e]) * hc[e];
    mixes[j] = acc * rsqrt;
  }
  const auto sigmoid = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
  constexpr double eps = 1e-6;
  Mixes out;
  for (int j = 0; j < kHc; ++j) {
    out.pre[j] = sigmoid(mixes[j] * scale[0] + base[j]) + eps;
    out.post[j] = 2.0 * sigmoid(mixes[j + kHc] * scale[1] + base[j + kHc]);
  }
  auto& c = out.comb;
  for (int j = 0; j < kHc; ++j)
    for (int k = 0; k < kHc; ++k) c[j * kHc + k] = mixes[2 * kHc + j * kHc + k] * scale[2] + base[2 * kHc + j * kHc + k];
  for (int j = 0; j < kHc; ++j) {  // softmax rows + eps
    double row_max = -INFINITY;
    for (int k = 0; k < kHc; ++k) row_max = std::max(row_max, c[j * kHc + k]);
    double row_sum = 0.0;
    for (int k = 0; k < kHc; ++k) {
      c[j * kHc + k] = std::exp(c[j * kHc + k] - row_max);
      row_sum += c[j * kHc + k];
    }
    for (int k = 0; k < kHc; ++k) c[j * kHc + k] = c[j * kHc + k] / row_sum + eps;
  }
  const auto normalize_columns = [&] {
    for (int k = 0; k < kHc; ++k) {
      double col = 0.0;
      for (int j = 0; j < kHc; ++j) col += c[j * kHc + k];
      for (int j = 0; j < kHc; ++j) c[j * kHc + k] /= (col + eps);
    }
  };
  const auto normalize_rows = [&] {
    for (int j = 0; j < kHc; ++j) {
      double row = 0.0;
      for (int k = 0; k < kHc; ++k) row += c[j * kHc + k];
      for (int k = 0; k < kHc; ++k) c[j * kHc + k] /= (row + eps);
    }
  };
  normalize_columns();
  for (int iteration = 0; iteration < 19; ++iteration) {  // sinkhorn_iters 20
    normalize_rows();
    normalize_columns();
  }
  return out;
}
// hc_pre: out[c] = bf16(sum_copy pre[copy] * hc[copy][c]).
inline void hc_pre(const float* hc, const float* pre, float* out) {
  for (int c = 0; c < kHidden; ++c) {
    double acc = 0.0;
    for (int copy = 0; copy < kHc; ++copy) acc += static_cast<double>(pre[copy]) * hc[copy * kHidden + c];
    out[c] = bf16_round(acc);
  }
}
// hc_post: out[d][c] = bf16(post[d] * value[c] + sum_s comb[s][d] * residual[s][c]).
inline void hc_post(const float* value, const float* residual, const double* post, const double* comb, float* out) {
  for (int d = 0; d < kHc; ++d)
    for (int c = 0; c < kHidden; ++c) {
      double acc = post[d] * value[c];
      for (int s = 0; s < kHc; ++s) acc += comb[s * kHc + d] * residual[s * kHidden + c];
      out[d * kHidden + c] = bf16_round(acc);
    }
}
// The R4 fold of four BF16 partials: fl(fl(fl(p0 + p1) + p2) + p3) in FP32, then BF16.
inline float r4_fold_bf16(const float* partials) {
  float sum = partials[0];
  for (int r = 1; r < kWorld; ++r) sum = static_cast<float>(sum + partials[r]);
  return bf16_round(sum);
}

// ---- comparison ----------------------------------------------------------------------
struct ErrorStats {
  double max_abs{}, rms_error{}, rms_reference{};
  std::size_t worst{};
  double relative_rms() const { return rms_reference > 0 ? rms_error / rms_reference : rms_error; }
};
inline ErrorStats compare(const std::vector<float>& actual, const std::vector<float>& reference) {
  if (actual.size() != reference.size()) throw std::runtime_error("compare: sizes differ");
  ErrorStats s;
  double sum_err = 0.0, sum_ref = 0.0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double err = std::fabs(static_cast<double>(actual[i]) - reference[i]);
    if (!(err <= s.max_abs)) {
      s.max_abs = err;
      s.worst = i;
    }
    sum_err += err * err;
    sum_ref += static_cast<double>(reference[i]) * reference[i];
  }
  s.rms_error = std::sqrt(sum_err / actual.size());
  s.rms_reference = std::sqrt(sum_ref / actual.size());
  return s;
}

// ---- CUDA plumbing -------------------------------------------------------------------
struct Device {
  void* p{};
  std::size_t bytes{};
  Device() = default;
  explicit Device(std::size_t count) : bytes(count) { check(cudaMalloc(&p, count + 256), "cudaMalloc"); }
  ~Device() {
    if (p != nullptr) cudaFree(p);
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  Device(Device&& other) noexcept : p(other.p), bytes(other.bytes) {
    other.p = nullptr;
    other.bytes = 0;
  }
  Device& operator=(Device&& other) noexcept {
    if (this != &other) {
      if (p != nullptr) cudaFree(p);
      p = other.p;
      bytes = other.bytes;
      other.p = nullptr;
      other.bytes = 0;
    }
    return *this;
  }
  template <class T>
  void put(const std::vector<T>& host) {
    if (host.size() * sizeof(T) > bytes) throw std::runtime_error("Device::put overflow");
    check(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "put");
  }
  template <class T>
  std::vector<T> get(std::size_t count) const {
    std::vector<T> host(count);
    check(cudaMemcpy(host.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost), "get");
    return host;
  }
  unsigned char* at(std::size_t offset) const { return static_cast<unsigned char*>(p) + offset; }
};
template <class T>
Device upload(const std::vector<T>& host) {
  Device d(host.size() * sizeof(T));
  d.put(host);
  return d;
}

using mirage::ResidentNodeDescriptorV1;
using mirage::ResidentOperandDescriptorV1;
using mirage::RuntimeTensorDescriptorV1;
using mirage::ScalarType;

inline RuntimeTensorDescriptorV1 tensor(const char* id, ScalarType dtype, std::size_t element,
                                        std::vector<std::int64_t> shape) {
  RuntimeTensorDescriptorV1 d{};
  d.buffer_id = id;
  d.dtype = dtype;
  d.rank = static_cast<std::uint32_t>(shape.size());
  std::size_t count = 1;
  for (std::size_t i = 0; i < shape.size(); ++i) count *= static_cast<std::size_t>(shape[i]);
  d.bytes = count * element;
  std::int64_t stride = 1;
  for (std::size_t i = shape.size(); i-- > 0;) {
    d.shape[i] = shape[i];
    d.element_strides[i] = stride;
    stride *= shape[i];
  }
  return d;
}
inline ResidentOperandDescriptorV1 operand(const char* id, ScalarType dtype, std::size_t element,
                                           std::vector<std::int64_t> shape) {
  const auto t = tensor(id, dtype, element, std::move(shape));
  ResidentOperandDescriptorV1 d{};
  d.view_id = id;
  d.offset = 0;
  d.bytes = t.bytes;
  d.dtype = t.dtype;
  d.rank = t.rank;
  for (int i = 0; i < 4; ++i) {
    d.shape[i] = t.shape[i];
    d.element_strides[i] = t.element_strides[i];
  }
  return d;
}

// One resident node: descriptor arrays plus the device pointers the launch passes.
struct Node {
  std::string op, kernel;
  std::vector<RuntimeTensorDescriptorV1> inputs, outputs, states;
  std::vector<ResidentOperandDescriptorV1> operands;
  std::vector<const void*> operand_ptrs;
  std::vector<void*> state_ptrs;
  ResidentNodeDescriptorV1 desc{};
  void finish(std::size_t workspace) {
    desc.operation_id = op.c_str();
    desc.kernel_id = kernel.c_str();
    desc.target_sm = "sm_121";
    desc.workspace_bytes = workspace;
    desc.workspace_alignment = 256;
    desc.inputs = inputs.data();
    desc.input_count = inputs.size();
    desc.outputs = outputs.data();
    desc.output_count = outputs.size();
    desc.mutable_state = states.data();
    desc.mutable_state_count = states.size();
    desc.resident_operands = operands.data();
    desc.resident_operand_count = operands.size();
  }
};

constexpr ScalarType F32 = ScalarType::fp32, B16 = ScalarType::bf16, F8 = ScalarType::fp8_e4m3,
                     U8 = ScalarType::uint8, I64 = ScalarType::int64;

struct Gates {
  int passed{}, failed{};
  void record(const std::string& name, bool ok, const std::string& detail = "") {
    (ok ? passed : failed)++;
    std::printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    std::fflush(stdout);
  }
  int summary(const char* what) const {
    std::printf("%s: %d passed, %d failed\n", what, passed, failed);
    return failed == 0 ? 0 : 1;
  }
};

inline std::string stats_text(const ErrorStats& s) {
  char buffer[160];
  std::snprintf(buffer, sizeof buffer, "max_abs=%.3g rel_rms=%.3g rms_ref=%.3g worst=%zu", s.max_abs,
                s.relative_rms(), s.rms_reference, s.worst);
  return buffer;
}

}  // namespace dspark_test
