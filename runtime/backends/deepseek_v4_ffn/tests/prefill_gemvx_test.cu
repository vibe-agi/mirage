// Zero-tolerance gate + benchmark of the fast M-row gemvx twin (src/prefill_gemvx.cu)
// under prefill contract R: every row of an M-row launch must equal, bit for bit,
//  (a) the decode twin mirage_deepseek_v4_bf16_gemv_fp32 run on that token alone
//      (sampled rows incl. first/last; weights_proj also vs pedantic cuBLAS GemmEx,
//      the decode's call), and an independent host (fmaf) reference;
//  (b) the current M-row kernel mirage_deepseek_v4_prefill_gemvx_rows (all rows),
// for the four serving shapes (ratio-4 Compressor N 1024 Tx 16, ratio-128 N 512 Tx 16,
// Indexer compressor N 256 Tx 32, weights_proj N 64 Tx 32 BF16) at M = 1, 7, 33, 2048,
// 8192, the paired entry, output sub-ranges with odd ldy, special operands (signed
// zeros, huge / tiny magnitudes, cancelling sums), Tx 1 and 8 (vs a naive device
// transcription of the definition + the host reference) and M = 16384.
//
// Usage: prefill_gemvx_test [--gate] [--gate-quick] [--bench [--m M1,M2,..] [--no-old]] [--iterations N]
//                            [--profile M]
//        (default: gate + bench; --gate-quick: all rows vs gemvx_rows only; --profile: one
//        launch of the old and the new kernel for a profiler)
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/prefill_gemvx.cuh"

extern "C" {
cudaError_t mirage_deepseek_v4_prefill_gemvx_rows(const void*, int, const void*, int, void*, int, int, int, int, int,
                                                  int, cudaStream_t);
cudaError_t mirage_deepseek_v4_bf16_gemv_fp32(const void*, int, const void*, void*, int, int, int, cudaStream_t);
}

namespace {

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + " (cublas)");
}

struct Buffer {
  void* data{};
  std::size_t bytes{};
  explicit Buffer(std::size_t size) : bytes(size) {
    check(cudaMalloc(&data, size ? size : 16), "cudaMalloc");
    check(cudaMemset(data, 0, size ? size : 16), "memset");
  }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  template <class T> void upload(const std::vector<T>& host) {
    check(cudaDeviceSynchronize(), "upload fence");
    check(cudaMemcpy(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  }
  template <class T> std::vector<T> download(std::size_t count, std::size_t offset = 0) const {
    std::vector<T> host(count);
    check(cudaDeviceSynchronize(), "download fence");
    check(cudaMemcpy(host.data(), static_cast<const T*>(data) + offset, count * sizeof(T), cudaMemcpyDeviceToHost),
          "download");
    return host;
  }
  template <class T = unsigned char> T* at(std::size_t byte_offset) const {
    return reinterpret_cast<T*>(static_cast<unsigned char*>(data) + byte_offset);
  }
};

constexpr int K = 4096;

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
    const double u = std::max(uniform(), 1e-300), v = uniform();
    return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
  }
};

std::uint32_t f2u(float x) {
  std::uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}
float u2f(std::uint32_t u) {
  float x;
  std::memcpy(&x, &u, 4);
  return x;
}
// Host RN-even BF16 rounding with the device's canonical NaN (cvt.rn.bf16.f32).
std::uint16_t bf16_bits(float x) {
  const std::uint32_t u = f2u(x);
  if ((u & 0x7fffffffU) > 0x7f800000U) return 0x7fff;
  return static_cast<std::uint16_t>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}
float bf(std::uint16_t bits) { return u2f(static_cast<std::uint32_t>(bits) << 16); }
// Roughly normal BF16 values (Irwin-Hall sum of four 16-bit uniforms: cheap
// enough for the 16384 x 4096 inputs).
std::vector<std::uint16_t> random_bf16(Rng& rng, std::size_t count, double scale) {
  std::vector<std::uint16_t> v(count);
  const float s = static_cast<float>(scale * 1.7320508 / 65536.0);
  for (auto& x : v) {
    const std::uint64_t z = rng.next();
    const int sum = static_cast<int>(z & 0xffff) + static_cast<int>((z >> 16) & 0xffff) +
                    static_cast<int>((z >> 32) & 0xffff) + static_cast<int>(z >> 48) - 131070;
    x = bf16_bits(static_cast<float>(sum) * s);
  }
  return v;
}

// Host reference: the definition (fmaf chains, halving tree, fma(1, s, 0) + 0),
// NaNs in the device's canonical encoding.
float host_gemvx(const std::uint16_t* xr, const std::uint16_t* wr, int k, int tx) {
  float s[32];
  for (int t = 0; t < tx; ++t) {
    float acc = 0.0F;
    for (int j = t; j < k; j += tx) acc = std::fma(bf(wr[j]), bf(xr[j]), acc);
    s[t] = acc;
  }
  for (int w = tx; w > 1; w >>= 1)
    for (int t = 0; t < w / 2; ++t) s[t] = s[t] + s[t + w / 2];
  volatile float one = 1.0F, zero = 0.0F;
  const float r = std::fma(one, s[0], zero) + zero;
  return std::isnan(r) ? u2f(0x7fffffffU) : r;
}

// Device transcription of the definition: thread = output n for RM rows; element
// j of the dot product goes to chain j % TX (ascending j), then the halving tree.
template <int TX, int RM>
__global__ void naive_gemvx(const std::uint16_t* x, int ldx, const std::uint16_t* w, int ldw, void* y, int ldy,
                            int rows, int outputs, int k, int bf16_out) {
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x), m0 = static_cast<int>(blockIdx.y) * RM;
  if (n >= outputs) return;
  float acc[RM][TX];
  for (int r = 0; r < RM; ++r)
    for (int t = 0; t < TX; ++t) acc[r][t] = 0.0F;
  const std::uint16_t* wr = w + static_cast<std::size_t>(n) * ldw;
  for (int j0 = 0; j0 < k; j0 += TX)
#pragma unroll
    for (int t = 0; t < TX; ++t) {
      const float wv = __uint_as_float(static_cast<unsigned>(wr[j0 + t]) << 16);
#pragma unroll
      for (int r = 0; r < RM; ++r) {
        const int m = min(m0 + r, rows - 1);
        acc[r][t] = __fmaf_rn(wv, __uint_as_float(static_cast<unsigned>(x[static_cast<std::size_t>(m) * ldx + j0 + t]) << 16),
                              acc[r][t]);
      }
    }
  for (int r = 0; r < RM && m0 + r < rows; ++r) {
    for (int width = TX; width > 1; width >>= 1)
      for (int t = 0; t < width / 2; ++t) acc[r][t] = __fadd_rn(acc[r][t], acc[r][t + width / 2]);
    const float v = __fadd_rn(__fmaf_rn(1.0F, acc[r][0], 0.0F), 0.0F);
    const std::size_t o = static_cast<std::size_t>(m0 + r) * ldy + n;
    if (bf16_out) static_cast<__nv_bfloat16*>(y)[o] = __float2bfloat16_rn(v);
    else static_cast<float*>(y)[o] = v;
  }
}
void naive(const void* x, const void* w, void* y, int ldy, int rows, int outputs, int tx, int bf16) {
  constexpr int RM = 4;
  const dim3 grid((outputs + 127) / 128, (rows + RM - 1) / RM);
  const auto* xs = static_cast<const std::uint16_t*>(x);
  const auto* ws = static_cast<const std::uint16_t*>(w);
  switch (tx) {
    case 1: naive_gemvx<1, RM><<<grid, 128>>>(xs, K, ws, K, y, ldy, rows, outputs, K, bf16); break;
    case 8: naive_gemvx<8, RM><<<grid, 128>>>(xs, K, ws, K, y, ldy, rows, outputs, K, bf16); break;
    case 16: naive_gemvx<16, RM><<<grid, 128>>>(xs, K, ws, K, y, ldy, rows, outputs, K, bf16); break;
    case 32: naive_gemvx<32, RM><<<grid, 128>>>(xs, K, ws, K, y, ldy, rows, outputs, K, bf16); break;
    default: throw std::runtime_error("naive tx");
  }
  check(cudaGetLastError(), "naive");
}

__global__ void flush_l2(unsigned* p, std::size_t n) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    p[i] = p[i] * 3U + 1U;
}

struct Tally {
  std::size_t compared{}, mismatched{}, gates{}, failed{};
};
Tally total;
void report(const std::string& name, std::size_t compared, std::size_t mismatched, std::size_t first) {
  ++total.gates;
  total.compared += compared;
  total.mismatched += mismatched;
  if (mismatched) ++total.failed;
  std::printf("%-86s %11zu values %8zu mismatched", name.c_str(), compared, mismatched);
  if (mismatched) std::printf("  first @%zu", first);
  std::printf("\n");
}
// Compares a rows x cols block (row strides lde / lda elements of `unit` bytes).
void compare_block(const std::string& name, const void* expected, std::size_t lde, const void* actual,
                   std::size_t lda, int rows, int cols, std::size_t unit) {
  std::size_t bad = 0, first = 0;
  const auto* e = static_cast<const unsigned char*>(expected);
  const auto* a = static_cast<const unsigned char*>(actual);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      if (std::memcmp(e + (r * lde + c) * unit, a + (r * lda + c) * unit, unit) != 0) {
        if (!bad) first = static_cast<std::size_t>(r) * cols + c;
        ++bad;
      }
  report(name, static_cast<std::size_t>(rows) * cols, bad, first);
}

std::vector<int> sample_rows(Rng& rng, int m) {
  std::vector<int> rows{0, m - 1};
  for (int i = 0; i < 6 && m > 2; ++i) rows.push_back(1 + static_cast<int>(rng.next() % static_cast<std::uint64_t>(m - 2)));
  std::sort(rows.begin(), rows.end());
  rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
  return rows;
}

struct Shape {
  const char* name;
  int outputs, tx, bf16;
  bool pair;  // two projections of this size (wkv + wgate)
};
const Shape kShapes[] = {{"ratio-4 compressor", 1024, 16, 0, true},
                         {"ratio-128 compressor", 512, 16, 0, true},
                         // M1b: the decode's 512-row Compressor runs the SGEMM gemvx Tx 32.
                         {"ratio-128 compressor Tx 32", 512, 32, 0, true},
                         {"indexer compressor", 256, 32, 0, true},
                         {"indexer weights_proj", 64, 32, 1, false}};

// ---------------------------------------------------------------- gates
// (a) + (b) for one shape and M; operands given.
void gate_case(const std::string& tag, Rng& rng, cublasHandle_t blas, const std::vector<std::uint16_t>& x,
               const std::vector<std::uint16_t>& w, int m, int n, int tx, int bf16, bool host_all = false) {
  const std::size_t unit = bf16 ? 2 : 4;
  Buffer dx(x.size() * 2), dw(w.size() * 2), y(static_cast<std::size_t>(m) * n * unit),
      old(static_cast<std::size_t>(m) * n * unit);
  dx.upload(x);
  dw.upload(w);
  check(cudaMemset(y.data, 0xa5, y.bytes), "canary");
  check(mirage_deepseek_v4_prefill_gemvx_fast(dx.data, K, dw.data, K, y.data, n, m, n, K, tx, bf16, nullptr), "fast");
  check(cudaGetLastError(), "fast launch");
  const auto got = y.download<unsigned char>(y.bytes);
  // (b) all rows vs the current M-row kernel (Tx 16/32) or the naive device definition.
  if (tx == 16 || tx == 32) {
    check(mirage_deepseek_v4_prefill_gemvx_rows(dx.data, K, dw.data, K, old.data, n, m, n, K, tx, bf16, nullptr),
          "gemvx_rows");
    compare_block(tag + ": all rows == gemvx_rows", old.download<unsigned char>(old.bytes).data(), n, got.data(), n,
                  m, n, unit);
  }
  if ((tx != 16 && tx != 32) || m <= 72) {
    naive(dx.data, dw.data, old.data, n, m, n, tx, bf16);
    compare_block(tag + ": all rows == naive definition", old.download<unsigned char>(old.bytes).data(), n,
                  got.data(), n, m, n, unit);
  }
  // (a) sampled rows (or all) vs the decode twin per token, cuBLAS (BF16 out) and host.
  std::vector<int> rows = host_all ? std::vector<int>() : sample_rows(rng, m);
  if (host_all)
    for (int r = 0; r < m; ++r) rows.push_back(r);
  std::vector<unsigned char> ref(rows.size() * n * unit), sub(rows.size() * n * unit);
  for (std::size_t i = 0; i < rows.size(); ++i)
    std::memcpy(sub.data() + i * n * unit, got.data() + static_cast<std::size_t>(rows[i]) * n * unit, n * unit);
  if (tx == 16 || tx == 32) {
    Buffer twin(static_cast<std::size_t>(n) * 4);
    for (std::size_t i = 0; i < rows.size(); ++i) {
      check(mirage_deepseek_v4_bf16_gemv_fp32(dw.data, K, dx.at(static_cast<std::size_t>(rows[i]) * K * 2), twin.data,
                                              n, K, tx, nullptr),
            "decode twin");
      const auto v = twin.download<float>(n);
      for (int c = 0; c < n; ++c) {
        if (bf16) {
          const std::uint16_t b = bf16_bits(v[c]);
          std::memcpy(ref.data() + (i * n + c) * 2, &b, 2);
        } else {
          std::memcpy(ref.data() + (i * n + c) * 4, &v[c], 4);
        }
      }
    }
    compare_block(tag + ": " + std::to_string(rows.size()) + " rows == decode twin (one token per call)", ref.data(),
                  n, sub.data(), n, static_cast<int>(rows.size()), n, unit);
    if (bf16) {
      const float alpha = 1.0F, beta = 0.0F;
      Buffer out(static_cast<std::size_t>(n) * 2);
      for (std::size_t i = 0; i < rows.size(); ++i) {
        check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, 1, K, &alpha, dw.data, CUDA_R_16BF, K,
                           dx.at(static_cast<std::size_t>(rows[i]) * K * 2), CUDA_R_16BF, K, &beta, out.data,
                           CUDA_R_16BF, n, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
              "cublas");
        const auto v = out.download<unsigned char>(static_cast<std::size_t>(n) * 2);
        std::memcpy(ref.data() + i * n * 2, v.data(), static_cast<std::size_t>(n) * 2);
      }
      compare_block(tag + ": " + std::to_string(rows.size()) + " rows == decode cuBLAS GemmEx (pedantic)", ref.data(),
                    n, sub.data(), n, static_cast<int>(rows.size()), n, unit);
    }
  }
  for (std::size_t i = 0; i < rows.size(); ++i)
    for (int c = 0; c < n; ++c) {
      const float v = host_gemvx(x.data() + static_cast<std::size_t>(rows[i]) * K,
                                 w.data() + static_cast<std::size_t>(c) * K, K, tx);
      if (bf16) {
        const std::uint16_t b = bf16_bits(v);
        std::memcpy(ref.data() + (i * n + c) * 2, &b, 2);
      } else {
        std::memcpy(ref.data() + (i * n + c) * 4, &v, 4);
      }
    }
  compare_block(tag + ": " + std::to_string(rows.size()) + " rows == host fmaf reference", ref.data(), n, sub.data(),
                n, static_cast<int>(rows.size()), n, unit);
}

// Operands exercising signed zeros, huge / tiny (subnormal-product) magnitudes and
// sums that cancel inside a chain and across chains.
void special_operands(Rng& rng, int m, int n, int tx, std::vector<std::uint16_t>& x, std::vector<std::uint16_t>& w) {
  x.assign(static_cast<std::size_t>(m) * K, 0);
  w.assign(static_cast<std::size_t>(n) * K, 0);
  auto pick = [&](int mode) -> std::uint16_t {
    const std::uint16_t sign = (rng.next() & 1) ? 0x8000 : 0;
    const std::uint16_t mant = static_cast<std::uint16_t>(rng.next() & 0x7f);
    switch (mode) {
      case 0: return bf16_bits(static_cast<float>(rng.normal()));
      case 1: return sign;                                                           // +-0
      case 2: return sign | static_cast<std::uint16_t>((200 + rng.next() % 54) << 7) | mant;  // 2^73 .. 2^126
      case 3: return sign | static_cast<std::uint16_t>((1 + rng.next() % 40) << 7) | mant;    // 2^-126 .. 2^-87
      case 4: return sign | mant;                                                    // subnormal
      default: return bf16_bits(static_cast<float>(rng.normal() * 1e-30));
    }
  };
  for (int r = 0; r < m; ++r) {
    const int kind = r % 6;
    for (int j = 0; j < K; ++j) {
      const int mode = kind == 5 ? static_cast<int>(rng.next() % 6) : kind == 0 ? 0 : (rng.next() % 3 ? kind : 0);
      x[static_cast<std::size_t>(r) * K + j] = pick(mode);
    }
  }
  for (int c = 0; c < n; ++c) {
    const int kind = c % 7;
    for (int j = 0; j < K; ++j) {
      std::uint16_t v;
      if (kind == 6) v = pick(static_cast<int>(rng.next() % 6));
      else if (kind >= 1 && kind <= 4) v = rng.next() % 3 ? pick(kind) : pick(0);
      else v = pick(0);
      w[static_cast<std::size_t>(c) * K + j] = v;
    }
    // Cancelling pairs. Outputs c % 14 == 5 negate element j + tx of element j (same
    // chain, consecutive steps); outputs c % 14 == 12 negate element j + 1 of each
    // even element j (neighbour chains t, t + 1).
    if (c % 14 == 5)
      for (int j = 0; j + tx < K; j += 2 * tx)
        for (int d = 0; d < tx; ++d)
          w[static_cast<std::size_t>(c) * K + j + tx + d] = w[static_cast<std::size_t>(c) * K + j + d] ^ 0x8000;
    if (c % 14 == 12)
      for (int j = 0; j + 1 < K; j += 2)
        w[static_cast<std::size_t>(c) * K + j + 1] = w[static_cast<std::size_t>(c) * K + j] ^ 0x8000;
  }
  // Rows 1 mod 12 repeat each element one chain step later (same-chain pairs cancel:
  // signed-zero and exactly cancelled chain sums); rows 7 mod 12 repeat each even
  // element in the next one (for Tx >= 2 chain t + 1 is then exactly -chain t, so
  // with outputs c % 14 == 12 the tree's T(odd) = -T(even) and y must be +0).
  for (int r = 1; r < m; r += 12)
    for (int j = 0; j + tx < K; j += 2 * tx)
      for (int d = 0; d < tx; ++d)
        x[static_cast<std::size_t>(r) * K + j + tx + d] = x[static_cast<std::size_t>(r) * K + j + d];
  for (int r = 7; r < m; r += 12)
    for (int j = 0; j + 1 < K; j += 2) x[static_cast<std::size_t>(r) * K + j + 1] = x[static_cast<std::size_t>(r) * K + j];
}

// Quick exactness check: all rows vs gemvx_rows, serving shapes through the pair
// entry at M = 33 and 2048.
void run_quick_gate() {
  Rng rng{77};
  for (const Shape& s : kShapes)
    for (int m : {33, 2048}) {
      const int n = s.outputs;
      const std::size_t unit = s.bf16 ? 2 : 4;
      const auto x = random_bf16(rng, static_cast<std::size_t>(m) * K, 1.0);
      const auto w0 = random_bf16(rng, static_cast<std::size_t>(n) * K, 0.02);
      const auto w1 = random_bf16(rng, static_cast<std::size_t>(n) * K, 0.02);
      Buffer dx(x.size() * 2), dw0(w0.size() * 2), dw1(w1.size() * 2), y0(static_cast<std::size_t>(m) * n * unit),
          y1(y0.bytes), r0(y0.bytes), r1(y0.bytes);
      dx.upload(x);
      dw0.upload(w0);
      dw1.upload(w1);
      check(mirage_deepseek_v4_prefill_gemvx_pair(dx.data, K, m, K, s.tx, s.bf16, dw0.data, K, y0.data, n, n,
                                                  dw1.data, K, y1.data, n, s.pair ? n : 0, nullptr),
            "pair");
      check(mirage_deepseek_v4_prefill_gemvx_rows(dx.data, K, dw0.data, K, r0.data, n, m, n, K, s.tx, s.bf16, nullptr),
            "rows0");
      check(mirage_deepseek_v4_prefill_gemvx_rows(dx.data, K, dw1.data, K, r1.data, n, m, n, K, s.tx, s.bf16, nullptr),
            "rows1");
      const std::string tag = std::string("quick ") + s.name + " M=" + std::to_string(m);
      compare_block(tag + ": projection 0 == gemvx_rows", r0.download<unsigned char>(r0.bytes).data(), n,
                    y0.download<unsigned char>(y0.bytes).data(), n, m, n, unit);
      if (s.pair)
        compare_block(tag + ": projection 1 == gemvx_rows", r1.download<unsigned char>(r1.bytes).data(), n,
                      y1.download<unsigned char>(y1.bytes).data(), n, m, n, unit);
    }
}

void run_gates(cublasHandle_t blas) {
  Rng rng{20260929};
  // 1. Serving shapes x M.
  for (const Shape& s : kShapes)
    for (int m : {1, 7, 33, 2048, 8192}) {
      const auto x = random_bf16(rng, static_cast<std::size_t>(m) * K, 1.0);
      const auto w = random_bf16(rng, static_cast<std::size_t>(s.outputs) * K, 0.02);
      gate_case(std::string(s.name) + " N=" + std::to_string(s.outputs) + " Tx=" + std::to_string(s.tx) +
                    (s.bf16 ? " BF16" : "") + " M=" + std::to_string(m),
                rng, blas, x, w, m, s.outputs, s.tx, s.bf16);
    }
  // 2. Paired entry == two single launches (all rows), incl. unequal sizes.
  for (const Shape& s : kShapes) {
    if (!s.pair) continue;
    for (int m : {33, 2048}) {
      const int n0 = s.outputs, n1 = s.outputs;
      const auto x = random_bf16(rng, static_cast<std::size_t>(m) * K, 1.0);
      const auto w0 = random_bf16(rng, static_cast<std::size_t>(n0) * K, 0.02);
      const auto w1 = random_bf16(rng, static_cast<std::size_t>(n1) * K, 0.02);
      Buffer dx(x.size() * 2), dw0(w0.size() * 2), dw1(w1.size() * 2), p0(static_cast<std::size_t>(m) * n0 * 4),
          p1(static_cast<std::size_t>(m) * n1 * 4), r0(p0.bytes), r1(p1.bytes);
      dx.upload(x);
      dw0.upload(w0);
      dw1.upload(w1);
      check(mirage_deepseek_v4_prefill_gemvx_pair(dx.data, K, m, K, s.tx, 0, dw0.data, K, p0.data, n0, n0, dw1.data, K,
                                                  p1.data, n1, n1, nullptr),
            "pair");
      check(mirage_deepseek_v4_prefill_gemvx_rows(dx.data, K, dw0.data, K, r0.data, n0, m, n0, K, s.tx, 0, nullptr),
            "rows0");
      check(mirage_deepseek_v4_prefill_gemvx_rows(dx.data, K, dw1.data, K, r1.data, n1, m, n1, K, s.tx, 0, nullptr),
            "rows1");
      const std::string tag = std::string("pair ") + s.name + " M=" + std::to_string(m);
      compare_block(tag + ": projection 0 == gemvx_rows", r0.download<float>(r0.bytes / 4).data(), n0,
                    p0.download<float>(p0.bytes / 4).data(), n0, m, n0, 4);
      compare_block(tag + ": projection 1 == gemvx_rows", r1.download<float>(r1.bytes / 4).data(), n1,
                    p1.download<float>(p1.bytes / 4).data(), n1, m, n1, 4);
    }
  }
  {  // unequal pair (Tx 16, 1024 + 520 outputs, odd ldy on the second), M = 77
    const int m = 77, n0 = 1024, n1 = 520, ld1 = 523;
    const auto x = random_bf16(rng, static_cast<std::size_t>(m) * K, 1.0);
    const auto w0 = random_bf16(rng, static_cast<std::size_t>(n0) * K, 0.02);
    const auto w1 = random_bf16(rng, static_cast<std::size_t>(n1) * K, 0.02);
    Buffer dx(x.size() * 2), dw0(w0.size() * 2), dw1(w1.size() * 2), p0(static_cast<std::size_t>(m) * n0 * 4),
        p1(static_cast<std::size_t>(m) * ld1 * 4), r0(p0.bytes), r1(p1.bytes);
    dx.upload(x);
    dw0.upload(w0);
    dw1.upload(w1);
    check(cudaMemset(p1.data, 0x5a, p1.bytes), "canary");
    check(cudaMemset(r1.data, 0x5a, r1.bytes), "canary");
    check(mirage_deepseek_v4_prefill_gemvx_pair(dx.data, K, m, K, 16, 0, dw0.data, K, p0.data, n0, n0, dw1.data, K,
                                                p1.data, ld1, n1, nullptr),
          "pair");
    check(mirage_deepseek_v4_prefill_gemvx_rows(dx.data, K, dw0.data, K, r0.data, n0, m, n0, K, 16, 0, nullptr), "r0");
    check(mirage_deepseek_v4_prefill_gemvx_rows(dx.data, K, dw1.data, K, r1.data, ld1, m, n1, K, 16, 0, nullptr), "r1");
    compare_block("pair unequal (1024 + 520, ldy 523) M=77: projection 0 == gemvx_rows",
                  r0.download<float>(r0.bytes / 4).data(), n0, p0.download<float>(p0.bytes / 4).data(), n0, m, n0, 4);
    compare_block("pair unequal (1024 + 520, ldy 523) M=77: projection 1 (+ untouched pad) == gemvx_rows",
                  r1.download<float>(r1.bytes / 4).data(), ld1, p1.download<float>(p1.bytes / 4).data(), ld1, m, ld1,
                  4);
  }
  // 3. Output sub-ranges (TP2 splits) with odd ldy and odd output offsets, x and W
  //    with padded row pitches, x starting at row x0 of its buffer (the TP2 token
  //    split's x + work rows); the bytes outside the sub-range must stay untouched.
  for (const Shape& s : kShapes) {
    const int x0 = 5, m = 45, full = s.outputs, o0 = full == 64 ? 13 : 37, count = full - o0 - 5, ldy = full + 3;
    const int ldx = K + 72, ldw = K + 8;
    const std::size_t unit = s.bf16 ? 2 : 4;
    const auto x = random_bf16(rng, static_cast<std::size_t>(x0 + m) * ldx, 1.0);
    const auto w = random_bf16(rng, static_cast<std::size_t>(full) * ldw, 0.02);
    Buffer dx(x.size() * 2), dw(w.size() * 2), y(static_cast<std::size_t>(m) * ldy * unit), ref(y.bytes);
    dx.upload(x);
    dw.upload(w);
    check(cudaMemset(y.data, 0x3c, y.bytes), "canary");
    check(cudaMemset(ref.data, 0x3c, ref.bytes), "canary");
    const auto* wsub = dw.at(static_cast<std::size_t>(o0) * ldw * 2);
    const auto* xsub = dx.at(static_cast<std::size_t>(x0) * ldx * 2);
    check(mirage_deepseek_v4_prefill_gemvx_fast(xsub, ldx, wsub, ldw, y.at(o0 * unit), ldy, m, count, K, s.tx, s.bf16,
                                                nullptr),
          "fast sub-range");
    check(mirage_deepseek_v4_prefill_gemvx_rows(xsub, ldx, wsub, ldw, ref.at(o0 * unit), ldy, m, count, K, s.tx,
                                                s.bf16, nullptr),
          "rows sub-range");
    compare_block(std::string("sub-range ") + s.name + " x rows [5, 50) outputs [" + std::to_string(o0) + ", " +
                      std::to_string(o0 + count) + ") ldy " + std::to_string(ldy) + " ldx/ldw " +
                      std::to_string(ldx) + "/" + std::to_string(ldw) + " (whole buffer)",
                  ref.download<unsigned char>(ref.bytes).data(), ldy, y.download<unsigned char>(y.bytes).data(), ldy,
                  m, ldy, unit);
  }
  // 4. Special operands, every row against the host definition.
  for (int tx : {1, 8, 16, 32})
    for (int bf16 : {0, 1}) {
      const int m = 72, n = tx == 16 ? 1024 : 256;
      std::vector<std::uint16_t> x, w;
      special_operands(rng, m, n, tx, x, w);
      gate_case("special operands Tx=" + std::to_string(tx) + (bf16 ? " BF16" : " FP32") + " N=" + std::to_string(n) +
                    " M=72",
                rng, blas, x, w, m, n, tx, bf16, true);
    }
  // 5. Tx 1 and 8 (policy coverage), random operands.
  for (int tx : {1, 8})
    for (int m : {1, 7, 33, 2048}) {
      const int n = 256;
      const auto x = random_bf16(rng, static_cast<std::size_t>(m) * K, 1.0);
      const auto w = random_bf16(rng, static_cast<std::size_t>(n) * K, 0.02);
      gate_case("Tx=" + std::to_string(tx) + " N=256 M=" + std::to_string(m), rng, blas, x, w, m, n, tx, m == 7);
    }
  // 6. rows = 16384.
  {
    const int m = 16384, n = 1024;
    const auto x = random_bf16(rng, static_cast<std::size_t>(m) * K, 1.0);
    const auto w = random_bf16(rng, static_cast<std::size_t>(n) * K, 0.02);
    gate_case("ratio-4 compressor N=1024 Tx=16 M=16384", rng, blas, x, w, m, n, 16, 0);
  }
}

// ---------------------------------------------------------------- bench
float median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Median time (us) of `reps` launches of `run`, each after an L2 flush.
float time_us(const std::function<void()>& run, int reps, Buffer& junk) {
  cudaEvent_t a, b;
  check(cudaEventCreate(&a), "event");
  check(cudaEventCreate(&b), "event");
  run();
  check(cudaDeviceSynchronize(), "warmup");
  std::vector<float> t;
  for (int i = 0; i < reps; ++i) {
    flush_l2<<<384, 256>>>(static_cast<unsigned*>(junk.data), junk.bytes / 4);
    check(cudaEventRecord(a), "record");
    run();
    check(cudaEventRecord(b), "record");
    check(cudaEventSynchronize(b), "sync");
    float ms = 0;
    check(cudaEventElapsedTime(&ms, a, b), "elapsed");
    t.push_back(ms * 1000.0F);
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return median(t);
}

void run_bench(int reps, const std::vector<int>& ms, bool old_kernel) {
  Rng rng{7};
  Buffer junk(128ULL << 20);
  std::printf("\nbench: median of %d launches, each after a 128 MiB L2 flush; K = 4096; TFLOPS = 2 M N K / t\n", reps);
  std::printf("%-22s %6s %6s | %10s %7s | %10s %7s | %10s %7s | %6s\n", "shape", "M", "N", "old us", "TFLOPS",
              "fast us", "TFLOPS", "pair us", "TFLOPS", "speedup");
  for (const Shape& s : kShapes) {
    const int n = s.outputs, projections = s.pair ? 2 : 1;
    const auto w0 = random_bf16(rng, static_cast<std::size_t>(n) * K, 0.02);
    const auto w1 = random_bf16(rng, static_cast<std::size_t>(n) * K, 0.02);
    Buffer dw0(w0.size() * 2), dw1(w1.size() * 2);
    dw0.upload(w0);
    dw1.upload(w1);
    for (int m : ms) {
      const auto x = random_bf16(rng, static_cast<std::size_t>(m) * K, 1.0);
      Buffer dx(x.size() * 2), y0(static_cast<std::size_t>(m) * n * 4), y1(y0.bytes);
      dx.upload(x);
      const double flop = 2.0 * m * n * projections * K;
      const float t_old = !old_kernel ? 0.0F : time_us(
          [&] {
            check(mirage_deepseek_v4_prefill_gemvx_rows(dx.data, K, dw0.data, K, y0.data, n, m, n, K, s.tx, s.bf16,
                                                        nullptr),
                  "old");
            if (s.pair)
              check(mirage_deepseek_v4_prefill_gemvx_rows(dx.data, K, dw1.data, K, y1.data, n, m, n, K, s.tx, s.bf16,
                                                          nullptr),
                    "old");
          },
          reps, junk);
      const float t_fast = time_us(
          [&] {
            check(mirage_deepseek_v4_prefill_gemvx_fast(dx.data, K, dw0.data, K, y0.data, n, m, n, K, s.tx, s.bf16,
                                                        nullptr),
                  "fast");
            if (s.pair)
              check(mirage_deepseek_v4_prefill_gemvx_fast(dx.data, K, dw1.data, K, y1.data, n, m, n, K, s.tx, s.bf16,
                                                          nullptr),
                    "fast");
          },
          reps, junk);
      float t_pair = 0.0F;
      if (s.pair)
        t_pair = time_us(
            [&] {
              check(mirage_deepseek_v4_prefill_gemvx_pair(dx.data, K, m, K, s.tx, s.bf16, dw0.data, K, y0.data, n, n,
                                                          dw1.data, K, y1.data, n, n, nullptr),
                    "pair");
            },
            reps, junk);
      const float best = s.pair ? std::min(t_fast, t_pair) : t_fast;
      std::printf("%-22s %6d %6d | %10.1f %7.2f | %10.1f %7.2f | %10.1f %7.2f | %5.2fx\n", s.name, m,
                  n * projections, t_old, old_kernel ? flop / t_old * 1e-6 : 0.0, t_fast, flop / t_fast * 1e-6,
                  t_pair, s.pair ? flop / t_pair * 1e-6 : 0.0, t_old / best);
    }
  }
}

// One launch of the new pair entry and of the old kernel for the ratio-4 shapes
// (N 2 x 1024, Tx 16) at M rows, for profilers (ncu --kernel-name regex:gemvx).
void run_profile(int m) {
  Rng rng{11};
  const int n = 1024;
  const auto x = random_bf16(rng, static_cast<std::size_t>(m) * K, 1.0);
  const auto w0 = random_bf16(rng, static_cast<std::size_t>(n) * K, 0.02);
  const auto w1 = random_bf16(rng, static_cast<std::size_t>(n) * K, 0.02);
  Buffer dx(x.size() * 2), dw0(w0.size() * 2), dw1(w1.size() * 2), y0(static_cast<std::size_t>(m) * n * 4),
      y1(y0.bytes);
  dx.upload(x);
  dw0.upload(w0);
  dw1.upload(w1);
  check(mirage_deepseek_v4_prefill_gemvx_pair(dx.data, K, m, K, 16, 0, dw0.data, K, y0.data, n, n, dw1.data, K,
                                              y1.data, n, n, nullptr),
        "pair");
  check(mirage_deepseek_v4_prefill_gemvx_rows(dx.data, K, dw0.data, K, y0.data, n, m, n, K, 16, 0, nullptr), "old");
  check(cudaDeviceSynchronize(), "profile");
  std::printf("profile M=%d done\n", m);
}

}  // namespace

int main(int argc, char** argv) {
  bool gate = false, bench = false, old_kernel = true, quick = false;
  int reps = 9, profile = 0;
  std::vector<int> ms{128, 512, 2048, 4096, 8192};
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--gate") gate = true;
    else if (arg == "--bench") bench = true;
    else if (arg == "--iterations" && i + 1 < argc) reps = std::max(7, std::atoi(argv[++i]));
    else if (arg == "--profile" && i + 1 < argc) profile = std::atoi(argv[++i]);
    else if (arg == "--no-old") old_kernel = false;
    else if (arg == "--gate-quick") quick = true;
    else if (arg == "--m" && i + 1 < argc) {
      ms.clear();
      for (const char* p = argv[++i]; *p;) {
        ms.push_back(std::atoi(p));
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
      }
    }
  }
  if (!gate && !bench && !profile && !quick) gate = bench = true;
  try {
    check(cudaFree(nullptr), "context");
    check(mirage_deepseek_v4_prefill_gemvx_prepare(), "prepare");
    cublasHandle_t blas{};
    check(cublasCreate(&blas), "cublasCreate");
    check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH), "pedantic");
    if (profile) run_profile(profile);
    if (quick) run_quick_gate();
    if (gate) run_gates(blas);
    if (bench) run_bench(reps, ms, old_kernel);
    cublasDestroy(blas);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAILED: %s\n", error.what());
    return 1;
  }
  if (gate || quick)
    std::printf("%s: %zu/%zu gates exact, %zu values compared, %zu mismatched\n", total.failed ? "FAIL" : "PASS",
                total.gates - total.failed, total.gates, total.compared, total.mismatched);
  return (gate || quick) && total.failed ? 1 : 0;
}
