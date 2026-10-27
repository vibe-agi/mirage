// Zero-tolerance gate of cuda/decode_gemvx_v41.cu (S5 storage pair) against the cuBLAS calls it
// replaces in the rank-local V4.1 decode, with the Plugin's handle settings (pedantic math, no
// atomics, the node's BLAS workspace):
//   1. LM head: cublasGemmEx(T, N, 64640, 1, 5120, W FP32, x FP32, y FP32 (ldc 129,280),
//      COMPUTE_32F_PEDANTIC) on W = widen(W_bf16), x = widen(x_bf16) (launch_lm_head_tp2, workspace
//      4 MiB - 20 KiB) vs mirage_v41_lm_head_bf16(x_bf16, W_bf16): every FP32 output bit.
//   2. wo_a: W_bf16 = BF16_RN(float(E4M3) * 2^(s - 127)) per 32 x 32 block (the package's official
//      fold, computed on the host), cublasGemmStridedBatchedEx(T, N, 1024, 1, 4096, W_bf16, x,
//      batch 4, COMPUTE_32F) (launch_bf16_grouped_gemv, tokens 1, workspace 4 MiB) vs
//      mirage_v41_wo_a_fp8(x, W_e4m3, S): every BF16 output bit.
// Data: Gaussian weights and activations at several scales, log-uniform magnitudes over 40
// binades, sparse +-0 activations, and absorption-structured rows (x = 1, small integers plus
// +2^24 and -2^24 at random positions, whose FP32 sum reveals the accumulation order); wo_a adds
// every finite E4M3 code and extreme block scales (UE8M0 0, 1, 200, 254 next to 2^16-scaled
// absorption blocks).
// --probe: also runs the generic twin template with other (Tx, V) on the LM head data and prints
// each variant's mismatches (only the production Tx 16, V 1 may match).
// --time: medians of 50 launches of cuBLAS and the twins (wo_a over 16 rotating weight copies, so
// the 24 MB L2 holds none of them).
// TP4 (world 4; the official world-4 shapes, whose cuBLAS kernel choice is not implied by the
// TP2 one): 3. the LM head quarter mirage_v41_lm_head_bf16(rows 32320): every rank offset equal to
// rank 0's bits, and within the FP32 summation bound of cublasGemmEx(T, N, 32320, 1, 5120, ...) (the
// shared decode/verify head is no longer a cuBLAS bit twin); 4. wo_a of 2 local groups,
// cublasGemmStridedBatchedEx(..., batch 2) vs mirage_v41_wo_a_fp8_groups(.., 2), and the
// 2..8-token form vs the single-token twin. --only-tp4 runs just these.
#include "mirage/backends/deepseek_v41_ffn/decode_gemvx_v41.h"

#include "decode_gemvx_v41.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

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
  void put(const std::vector<T>& host, cudaStream_t s) {
    check(cudaMemcpyAsync(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, s), "put");
    check(cudaStreamSynchronize(s), "put sync");
  }
  std::vector<T> get(cudaStream_t s) const {
    std::vector<T> host(n);
    check(cudaMemcpyAsync(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, s), "get");
    check(cudaStreamSynchronize(s), "get sync");
    return host;
  }
};

std::uint16_t bf16(float value) {  // round to nearest even (finite inputs)
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}
// E4M3 (FN) code -> float, exact; 0x7f / 0xff are NaN.
float e4m3(std::uint8_t code) {
  const int sign = code >> 7, exponent = (code >> 3) & 15, mantissa = code & 7;
  if (exponent == 15 && mantissa == 7) return std::nanf("");
  const float magnitude = exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -9)
                                        : std::ldexp(1.0F + static_cast<float>(mantissa) / 8.0F, exponent - 7);
  return sign ? -magnitude : magnitude;
}
float e8m0(std::uint8_t code) { return code == 255 ? std::nanf("") : std::ldexp(1.0F, static_cast<int>(code) - 127); }

__global__ void widen_kernel(const std::uint16_t* in, float* out, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __uint_as_float(static_cast<unsigned>(in[i]) << 16);
}

int failures = 0;
std::size_t compared = 0;

template <class T>
void compare(const std::string& name, const std::vector<T>& got, const std::vector<T>& want, std::size_t count) {
  std::size_t bad = 0, first = count;
  for (std::size_t i = 0; i < count; ++i)
    if (std::memcmp(&got[i], &want[i], sizeof(T)) != 0) {
      if (bad++ == 0) first = i;
    }
  compared += count;
  if (bad != 0) {
    ++failures;
    std::printf("FAIL %s: %zu of %zu differ (first at %zu)\n", name.c_str(), bad, count, first);
  } else {
    std::printf("ok   %s: %zu values\n", name.c_str(), count);
  }
}

cublasHandle_t make_handle(cudaStream_t stream) {
  cublasHandle_t handle{};
  check(cublasCreate(&handle), "cublasCreate");
  check(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH), "math mode");
  check(cublasSetAtomicsMode(handle, CUBLAS_ATOMICS_NOT_ALLOWED), "atomics");
  check(cublasSetStream(handle, stream), "stream");
  return handle;
}

// ---- LM head --------------------------------------------------------------------------------
constexpr int head_rows = 64640, head_k = 5120, vocab = 129280;
constexpr std::size_t small_blas_workspace = 4U * 1024U * 1024U;

// Row-major W [rows][k] and x [k] BF16 codes for case `kind`.
void head_data(int kind, std::vector<std::uint16_t>& w, std::vector<std::uint16_t>& x, std::mt19937_64& rng) {
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::uniform_real_distribution<float> unit(0.0F, 1.0F);
  if (kind == 0) {  // weights ~ N(0, 0.02), activations ~ N(0, 1)
    for (auto& v : w) v = bf16(0.02F * normal(rng));
    for (auto& v : x) v = bf16(normal(rng));
  } else if (kind == 1) {  // large activations (the final norm's outliers)
    for (auto& v : w) v = bf16(0.05F * normal(rng));
    for (auto& v : x) v = bf16(30.0F * normal(rng));
  } else if (kind == 2) {  // log-uniform magnitudes over 40 binades, random signs
    for (auto& v : w) v = bf16((rng() & 1 ? -1.0F : 1.0F) * std::ldexp(1.0F + unit(rng), -30 + static_cast<int>(rng() % 40)));
    for (auto& v : x) v = bf16((rng() & 1 ? -1.0F : 1.0F) * std::ldexp(1.0F + unit(rng), -10 + static_cast<int>(rng() % 20)));
  } else if (kind == 3) {  // sparse activations with +0 and -0
    for (auto& v : w) v = bf16(0.02F * normal(rng));
    for (auto& v : x) {
      const auto r = rng() % 10;
      v = r < 4 ? 0x0000 : r < 7 ? 0x8000 : bf16(normal(rng));
    }
  } else {  // absorption: x = 1, W = small integers with +2^24 / -2^24 at two random positions per row
    for (auto& v : x) v = bf16(1.0F);
    for (std::size_t r = 0; r < w.size() / head_k; ++r) {
      auto* row = w.data() + r * head_k;
      for (int j = 0; j < head_k; ++j) row[j] = bf16(static_cast<float>(static_cast<int>(rng() % 7) - 3));
      const int a = static_cast<int>(rng() % head_k);
      int b = static_cast<int>(rng() % head_k);
      if (b == a) b = (a + 1 + static_cast<int>(rng() % (head_k - 1))) % head_k;
      row[a] = bf16(16777216.0F);
      row[b] = bf16(-16777216.0F);
    }
  }
}

struct HeadBuffers {
  Device<std::uint16_t> w16{static_cast<std::size_t>(head_rows) * head_k};
  Device<float> w32{static_cast<std::size_t>(head_rows) * head_k};
  Device<std::uint16_t> x16{head_k};
  Device<float> x32{head_k};
  Device<float> y_ref{vocab};
  Device<float> y{vocab};
  Device<unsigned char> workspace{small_blas_workspace};
};

void head_reference(HeadBuffers& b, cublasHandle_t blas, cudaStream_t s) {
  const std::size_t n = b.w16.n;
  widen_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(b.w16.p, b.w32.p, n);
  widen_kernel<<<(head_k + 255) / 256, 256, 0, s>>>(b.x16.p, b.x32.p, head_k);
  check(cudaGetLastError(), "widen");
  const float alpha = 1.0F, beta = 0.0F;
  // launch_lm_head_tp2 (capacity 1): the node workspace minus the FP32 input copy.
  check(cublasSetWorkspace(blas, b.workspace.p, small_blas_workspace - head_k * sizeof(float)), "workspace");
  check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, head_rows, 1, head_k, &alpha, b.w32.p, CUDA_R_32F, head_k,
                     b.x32.p, CUDA_R_32F, head_k, &beta, b.y_ref.p, CUDA_R_32F, vocab,
                     CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
        "lm head cublasGemmEx");
}

template <int TX, int V>
void head_variant(HeadBuffers& b, cudaStream_t s) {
  namespace g = mirage_v41_gemvx;
  using S = g::Shape<TX, V, g::Bf16W>;
  constexpr int threads = 256, rows_per_block = S::RPW * (threads / 32);
  static_assert(head_rows % rows_per_block == 0 && head_k % (S::ROUND * 8) == 0);
  g::gemv_m1<TX, V, g::Bf16W, 8, false><<<head_rows / rows_per_block, threads, 0, s>>>(
      reinterpret_cast<const __nv_bfloat16*>(b.x16.p), 0LL, reinterpret_cast<const __nv_bfloat16*>(b.w16.p), 0LL,
      nullptr, b.y.p, 0LL, head_rows, head_k);
  check(cudaGetLastError(), "head variant");
}

void head_cases(cublasHandle_t blas, cudaStream_t s, bool probe) {
  HeadBuffers b;
  std::vector<std::uint16_t> w(b.w16.n), x(head_k);
  std::mt19937_64 rng(0x5eed1e5);
  const char* names[] = {"gaussian", "large x", "log-uniform", "sparse +-0 x", "absorption"};
  for (int kind = 0; kind < 5; ++kind) {
    head_data(kind, w, x, rng);
    b.w16.put(w, s);
    b.x16.put(x, s);
    head_reference(b, blas, s);
    for (int rank = 0; rank < 2; ++rank) {  // the rank's half of the output row
      check(cudaMemsetAsync(b.y.p, 0xff, vocab * sizeof(float), s), "memset");
      check(mirage_v41_lm_head_bf16(b.x16.p, b.w16.p, b.y.p + rank * head_rows, head_rows, head_k, s), "lm head twin");
      const auto got = b.y.get(s);
      auto want = b.y_ref.get(s);
      std::vector<float> got_half(got.begin() + rank * head_rows, got.begin() + (rank + 1) * head_rows);
      std::vector<float> want_half(want.begin(), want.begin() + head_rows);
      compare(std::string("lm head ") + names[kind] + " rank " + std::to_string(rank), got_half, want_half,
              head_rows);
    }
    if (probe) {
      const auto want = b.y_ref.get(s);
      const auto run = [&](const char* label, void (*variant)(HeadBuffers&, cudaStream_t)) {
        check(cudaMemsetAsync(b.y.p, 0xff, vocab * sizeof(float), s), "memset");
        variant(b, s);
        const auto got = b.y.get(s);
        std::size_t bad = 0;
        for (int i = 0; i < head_rows; ++i) bad += std::memcmp(&got[i], &want[i], 4) != 0;
        std::printf("     probe %-12s %-10s: %zu of %d differ\n", names[kind], label, bad, head_rows);
      };
      run("Tx16 V1", head_variant<16, 1>);
      run("Tx32 V1", head_variant<32, 1>);
      run("Tx16 V2", head_variant<16, 2>);
      run("Tx16 V4", head_variant<16, 4>);
      run("Tx32 V2", head_variant<32, 2>);
    }
  }
}

// LM head over T token rows (speculative verify): every row equals the single-row twin on that
// row's x (which the cases above tie to cuBLAS), for T = 2..8, x rows of mixed kinds.
void head_rows_cases(cudaStream_t s) {
  constexpr int max_tokens = 8;
  constexpr long long x_ld = head_k + 64;  // a padded row stride
  Device<std::uint16_t> w16(static_cast<std::size_t>(head_rows) * head_k);
  Device<std::uint16_t> xs(static_cast<std::size_t>(max_tokens) * x_ld);
  Device<float> rows_out(static_cast<std::size_t>(max_tokens) * vocab), single(vocab);
  std::mt19937_64 rng(0x7e57a11);
  std::vector<std::uint16_t> w(w16.n), x(head_k), xs_host(xs.n, 0);
  for (int kind = 0; kind < 3; ++kind) {
    head_data(kind, w, x, rng);
    w16.put(w, s);
    for (int token = 0; token < max_tokens; ++token) {  // a different x per row
      std::vector<std::uint16_t> wd(1), xr(head_k);  // wd: a throwaway weight row
      head_data(token % 4, wd, xr, rng);
      std::copy(xr.begin(), xr.end(), xs_host.begin() + static_cast<std::ptrdiff_t>(token) * x_ld);
    }
    xs.put(xs_host, s);
    for (int tokens = 2; tokens <= max_tokens; ++tokens) {
      check(cudaMemsetAsync(rows_out.p, 0xff, rows_out.n * sizeof(float), s), "memset");
      check(mirage_v41_lm_head_bf16_rows(xs.p, x_ld, w16.p, rows_out.p, vocab, head_rows, tokens, head_k, s),
            "lm head rows");
      const auto got = rows_out.get(s);
      std::size_t bad = 0;
      for (int token = 0; token < tokens; ++token) {
        check(cudaMemsetAsync(single.p, 0xff, single.n * sizeof(float), s), "memset");
        check(mirage_v41_lm_head_bf16(xs.p + static_cast<std::size_t>(token) * x_ld, w16.p, single.p, head_rows,
                                      head_k, s),
              "lm head single");
        const auto want = single.get(s);
        for (int r = 0; r < head_rows; ++r)
          bad += std::memcmp(&got[static_cast<std::size_t>(token) * vocab + r], &want[r], 4) != 0;
      }
      compared += static_cast<std::size_t>(tokens) * head_rows;
      if (bad != 0) {
        ++failures;
        std::printf("FAIL lm head rows kind %d tokens %d: %zu differ\n", kind, tokens, bad);
      }
    }
    std::printf("ok   lm head rows kind %d: tokens 2..%d equal the single-row twin\n", kind, max_tokens);
  }
}

// ---- wo_a -----------------------------------------------------------------------------------
constexpr int woa_groups = 4, woa_rows = 1024, woa_k = 4096, woa_matrix_rows = woa_groups * woa_rows;
constexpr int woa_scale_rows = woa_matrix_rows / 32, woa_scale_cols = woa_k / 32;

struct WoaCase {
  std::vector<std::uint8_t> q, scale;  // [4096][4096] E4M3, [128][128] UE8M0
  std::vector<std::uint16_t> x;        // [4][4096] BF16
};

// Finite E4M3 codes (not 0x7f / 0xff).
std::uint8_t finite_e4m3(std::mt19937_64& rng) {
  std::uint8_t code;
  do code = static_cast<std::uint8_t>(rng()); while ((code & 0x7f) == 0x7f);
  return code;
}
// The E4M3 code of a small integer in [-3, 3] (exact).
std::uint8_t e4m3_int(int v) {
  static const std::uint8_t codes[] = {0x00, 0x38, 0x40, 0x44};  // 0, 1, 2, 3
  const std::uint8_t code = codes[std::abs(v)];
  return v < 0 ? static_cast<std::uint8_t>(code | 0x80) : code;
}

WoaCase woa_data(int kind, std::mt19937_64& rng) {
  WoaCase c;
  c.q.resize(static_cast<std::size_t>(woa_matrix_rows) * woa_k);
  c.scale.resize(static_cast<std::size_t>(woa_scale_rows) * woa_scale_cols);
  c.x.resize(static_cast<std::size_t>(woa_groups) * woa_k);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  if (kind <= 2) {  // every finite code; realistic (0), wide (1) and extreme (2) block scales
    for (auto& v : c.q) v = finite_e4m3(rng);
    for (auto& v : c.scale) {
      if (kind == 0) v = static_cast<std::uint8_t>(127 - 12 + rng() % 10);
      else if (kind == 1) v = static_cast<std::uint8_t>(127 - 40 + rng() % 60);
      else {
        static const std::uint8_t extreme[] = {0, 1, 2, 60, 100, 127, 150, 200, 254};
        v = extreme[rng() % (sizeof(extreme))];
      }
    }
    const float xs = kind == 1 ? 30.0F : 1.0F;
    for (auto& v : c.x) v = bf16(xs * normal(rng));
    if (kind == 2)  // sparse +-0 activations next to the extreme scales
      for (auto& v : c.x)
        if (rng() % 3 == 0) v = rng() & 1 ? 0x0000 : 0x8000;
  } else {  // absorption: x = 1; integer blocks (scale 2^0) and, per row block, two 2^16-scaled
            // blocks holding +-2^24 (q = +-256) at random rows and columns, zeros elsewhere
    for (auto& v : c.x) v = bf16(1.0F);
    for (int rb = 0; rb < woa_scale_rows; ++rb) {
      const int big_a = static_cast<int>(rng() % woa_scale_cols);
      int big_b = static_cast<int>(rng() % woa_scale_cols);
      if (big_b == big_a) big_b = (big_a + 1) % woa_scale_cols;
      for (int cb = 0; cb < woa_scale_cols; ++cb) {
        const bool big = cb == big_a || cb == big_b;
        c.scale[static_cast<std::size_t>(rb) * woa_scale_cols + cb] = big ? 127 + 16 : 127;
        for (int r = 0; r < 32; ++r)
          for (int j = 0; j < 32; ++j)
            c.q[static_cast<std::size_t>(rb * 32 + r) * woa_k + cb * 32 + j] =
                big ? 0x00 : e4m3_int(static_cast<int>(rng() % 7) - 3);
      }
      for (int r = 0; r < 32; ++r) {  // +2^24 in block big_a, -2^24 in block big_b (q = 256: 0x78)
        c.q[static_cast<std::size_t>(rb * 32 + r) * woa_k + big_a * 32 + static_cast<int>(rng() % 32)] = 0x78;
        c.q[static_cast<std::size_t>(rb * 32 + r) * woa_k + big_b * 32 + static_cast<int>(rng() % 32)] = 0xf8;
      }
    }
  }
  return c;
}

// The package's official fold: BF16_RN(float(q) * float(s)) per 32 x 32 block.
std::vector<std::uint16_t> woa_fold(const WoaCase& c) {
  std::vector<std::uint16_t> w(c.q.size());
  for (int r = 0; r < woa_matrix_rows; ++r)
    for (int j = 0; j < woa_k; ++j) {
      const std::size_t i = static_cast<std::size_t>(r) * woa_k + j;
      w[i] = bf16(e4m3(c.q[i]) * e8m0(c.scale[static_cast<std::size_t>(r / 32) * woa_scale_cols + j / 32]));
    }
  return w;
}

void woa_reference(cublasHandle_t blas, void* workspace, const std::uint16_t* w, const std::uint16_t* x,
                   std::uint16_t* y) {
  const float alpha = 1.0F, beta = 0.0F;
  check(cublasSetWorkspace(blas, workspace, small_blas_workspace), "workspace");
  check(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, woa_rows, 1, woa_k, &alpha, w, CUDA_R_16BF,
                                   woa_k, static_cast<long long>(woa_rows) * woa_k, x, CUDA_R_16BF, woa_k, woa_k,
                                   &beta, y, CUDA_R_16BF, woa_rows, woa_rows, woa_groups, CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT),
        "wo_a cublasGemmStridedBatchedEx");
}

void woa_cases(cublasHandle_t blas, cudaStream_t s) {
  Device<std::uint8_t> q(static_cast<std::size_t>(woa_matrix_rows) * woa_k), scale(woa_scale_rows * woa_scale_cols);
  Device<std::uint16_t> w(static_cast<std::size_t>(woa_matrix_rows) * woa_k), x(woa_groups * woa_k);
  Device<std::uint16_t> y_ref(woa_groups * woa_rows), y(woa_groups * woa_rows);
  Device<unsigned char> workspace(small_blas_workspace);
  std::mt19937_64 rng(0x30a5eed);
  const char* names[] = {"every code, realistic scales", "every code, wide scales", "extreme scales, sparse x",
                         "absorption"};
  for (int kind = 0; kind < 4; ++kind) {
    for (int round = 0; round < (kind < 3 ? 3 : 4); ++round) {
      const auto c = woa_data(kind, rng);
      q.put(c.q, s);
      scale.put(c.scale, s);
      x.put(c.x, s);
      w.put(woa_fold(c), s);
      woa_reference(blas, workspace.p, w.p, x.p, y_ref.p);
      check(cudaMemsetAsync(y.p, 0xff, y.n * sizeof(std::uint16_t), s), "memset");
      check(mirage_v41_wo_a_fp8(x.p, q.p, scale.p, y.p, s), "wo_a twin");
      compare(std::string("wo_a ") + names[kind] + " #" + std::to_string(round), y.get(s), y_ref.get(s), y.n);
    }
  }
}

// ---- TP4 shapes -----------------------------------------------------------------------------
// The TP4 LM head is the in-house BF16 kernel shared by decode and verify (fixed FP32 order; the
// 2026-10-26 head decision), not a cuBLAS bit twin. Its gate: every rank computes the same bits,
// and each logit is within the FP32 summation bound k * eps * sum |w x| of cuBLAS's FP32 result.
float bf16_value(std::uint16_t code) {
  const std::uint32_t bits = static_cast<std::uint32_t>(code) << 16;
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

void head_error_bound(const std::string& name, const std::vector<float>& got, const std::vector<float>& want,
                      const std::vector<std::uint16_t>& w, const std::vector<std::uint16_t>& x, int rows) {
  std::vector<double> xd(head_k);
  for (int j = 0; j < head_k; ++j) xd[j] = std::fabs(static_cast<double>(bf16_value(x[j])));
  std::size_t bad = 0, first = static_cast<std::size_t>(rows);
  double worst = 0.0;
  for (int i = 0; i < rows; ++i) {
    double magnitude = 0.0;
    const std::uint16_t* row = w.data() + static_cast<std::size_t>(i) * head_k;
    for (int j = 0; j < head_k; ++j) magnitude += std::fabs(static_cast<double>(bf16_value(row[j]))) * xd[j];
    const double bound = head_k * static_cast<double>(FLT_EPSILON) * magnitude;
    const double error = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
    if (!(error <= bound)) {  // also catches NaN (the 0xff fill)
      if (bad++ == 0) first = static_cast<std::size_t>(i);
    } else if (bound > 0.0) {
      worst = std::max(worst, error / bound);
    }
  }
  compared += static_cast<std::size_t>(rows);
  if (bad != 0) {
    ++failures;
    std::printf("FAIL %s: %zu of %d outside the FP32 bound (first at %zu)\n", name.c_str(), bad, rows, first);
  } else {
    std::printf("ok   %s: %d values within the FP32 bound (worst %.3g of it)\n", name.c_str(), rows, worst);
  }
}

void head_cases_tp4(cublasHandle_t blas, cudaStream_t s) {
  constexpr int rows = vocab / 4;  // 32,320
  Device<std::uint16_t> w16(static_cast<std::size_t>(rows) * head_k), x16(head_k);
  Device<float> w32(static_cast<std::size_t>(rows) * head_k), x32(head_k), y_ref(vocab), y(vocab);
  Device<unsigned char> workspace(small_blas_workspace);
  std::vector<std::uint16_t> w(w16.n), x(head_k);
  std::mt19937_64 rng(0x7e4a11);
  const char* names[] = {"gaussian", "large x", "log-uniform", "sparse +-0 x", "absorption"};
  for (int kind = 0; kind < 5; ++kind) {
    head_data(kind, w, x, rng);
    w16.put(w, s);
    x16.put(x, s);
    widen_kernel<<<static_cast<unsigned>((w16.n + 255) / 256), 256, 0, s>>>(w16.p, w32.p, w16.n);
    widen_kernel<<<(head_k + 255) / 256, 256, 0, s>>>(x16.p, x32.p, head_k);
    check(cudaGetLastError(), "widen");
    const float alpha = 1.0F, beta = 0.0F;
    check(cublasSetWorkspace(blas, workspace.p, small_blas_workspace - head_k * sizeof(float)), "workspace");
    check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, 1, head_k, &alpha, w32.p, CUDA_R_32F, head_k, x32.p,
                       CUDA_R_32F, head_k, &beta, y_ref.p, CUDA_R_32F, vocab, CUBLAS_COMPUTE_32F_PEDANTIC,
                       CUBLAS_GEMM_DEFAULT),
          "TP4 lm head cublasGemmEx");
    const auto want = y_ref.get(s);
    std::vector<float> rank0;
    for (int rank = 0; rank < 4; ++rank) {
      check(cudaMemsetAsync(y.p, 0xff, vocab * sizeof(float), s), "memset");
      check(mirage_v41_lm_head_bf16(x16.p, w16.p, y.p + rank * rows, rows, head_k, s), "TP4 lm head twin");
      const auto got = y.get(s);
      std::vector<float> got_part(got.begin() + rank * rows, got.begin() + (rank + 1) * rows);
      const std::string name = std::string("TP4 lm head ") + names[kind] + " rank " + std::to_string(rank);
      if (rank == 0) {
        rank0 = got_part;
        head_error_bound(name + " vs cuBLAS FP32", got_part, want, w, x, rows);
      } else {
        compare(name + " vs rank 0", got_part, rank0, rows);
      }
    }
  }
}

void woa_cases_tp4(cublasHandle_t blas, cudaStream_t s) {
  constexpr int groups = 2, matrix_rows = groups * woa_rows;
  Device<std::uint8_t> q(static_cast<std::size_t>(matrix_rows) * woa_k), scale(matrix_rows / 32 * woa_scale_cols);
  Device<std::uint16_t> w(static_cast<std::size_t>(matrix_rows) * woa_k), x(groups * woa_k);
  Device<std::uint16_t> y_ref(groups * woa_rows), y(groups * woa_rows);
  Device<unsigned char> workspace(small_blas_workspace);
  std::mt19937_64 rng(0x30a5e4d);
  const char* names[] = {"every code, realistic scales", "every code, wide scales", "extreme scales, sparse x",
                         "absorption"};
  const float alpha = 1.0F, beta = 0.0F;
  for (int kind = 0; kind < 4; ++kind) {
    for (int round = 0; round < 3; ++round) {
      const auto c = woa_data(kind, rng);  // 4 groups; a TP4 rank holds two of them
      const int first = round % 2;          // groups {0, 1} or {2, 3} of the generated four
      std::vector<std::uint8_t> qq(c.q.begin() + static_cast<std::ptrdiff_t>(first) * matrix_rows * woa_k,
                                   c.q.begin() + static_cast<std::ptrdiff_t>(first + 1) * matrix_rows * woa_k);
      std::vector<std::uint8_t> ss(c.scale.begin() + static_cast<std::ptrdiff_t>(first) * (matrix_rows / 32) * woa_scale_cols,
                                   c.scale.begin() + static_cast<std::ptrdiff_t>(first + 1) * (matrix_rows / 32) * woa_scale_cols);
      std::vector<std::uint16_t> xx(c.x.begin() + static_cast<std::ptrdiff_t>(first) * groups * woa_k,
                                    c.x.begin() + static_cast<std::ptrdiff_t>(first + 1) * groups * woa_k);
      const auto folded = woa_fold(c);
      std::vector<std::uint16_t> ww(folded.begin() + static_cast<std::ptrdiff_t>(first) * matrix_rows * woa_k,
                                    folded.begin() + static_cast<std::ptrdiff_t>(first + 1) * matrix_rows * woa_k);
      q.put(qq, s);
      scale.put(ss, s);
      x.put(xx, s);
      w.put(ww, s);
      check(cublasSetWorkspace(blas, workspace.p, small_blas_workspace), "workspace");
      check(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, woa_rows, 1, woa_k, &alpha, w.p, CUDA_R_16BF,
                                       woa_k, static_cast<long long>(woa_rows) * woa_k, x.p, CUDA_R_16BF, woa_k, woa_k,
                                       &beta, y_ref.p, CUDA_R_16BF, woa_rows, woa_rows, groups, CUBLAS_COMPUTE_32F,
                                       CUBLAS_GEMM_DEFAULT),
            "TP4 wo_a cublasGemmStridedBatchedEx (batch 2)");
      check(cudaMemsetAsync(y.p, 0xff, y.n * sizeof(std::uint16_t), s), "memset");
      check(mirage_v41_wo_a_fp8_groups(x.p, q.p, scale.p, y.p, groups, s), "TP4 wo_a twin");
      compare(std::string("TP4 wo_a ") + names[kind] + " #" + std::to_string(round), y.get(s), y_ref.get(s), y.n);
    }
  }
  // 2..8 tokens (chunk-major x [1][T][8192]) == the single-token twin per token.
  constexpr int max_tokens = 8;
  Device<std::uint16_t> xs(static_cast<std::size_t>(max_tokens) * groups * woa_k);
  Device<std::uint16_t> rows_out(static_cast<std::size_t>(max_tokens) * groups * woa_rows), single(groups * woa_rows);
  std::vector<std::uint16_t> xs_host(xs.n);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  for (auto& v : xs_host) v = bf16(normal(rng));
  xs.put(xs_host, s);
  for (int tokens = 2; tokens <= max_tokens; ++tokens) {
    check(cudaMemsetAsync(rows_out.p, 0xff, rows_out.n * 2, s), "memset");
    check(mirage_v41_wo_a_fp8_rows_groups(xs.p, q.p, scale.p, rows_out.p, tokens, groups, s), "TP4 wo_a rows");
    const auto got = rows_out.get(s);
    std::size_t bad = 0;
    for (int t = 0; t < tokens; ++t) {
      check(mirage_v41_wo_a_fp8_groups(xs.p + static_cast<std::size_t>(t) * groups * woa_k, q.p, scale.p, single.p,
                                       groups, s),
            "TP4 wo_a single");
      const auto want = single.get(s);
      for (int i = 0; i < groups * woa_rows; ++i)
        bad += got[static_cast<std::size_t>(t) * groups * woa_rows + i] != want[i];
    }
    compared += static_cast<std::size_t>(tokens) * groups * woa_rows;
    if (bad != 0) {
      ++failures;
      std::printf("FAIL TP4 wo_a rows tokens %d: %zu differ\n", tokens, bad);
    }
  }
  std::printf("ok   TP4 wo_a rows: tokens 2..%d equal the single-token twin (if no FAIL above)\n", max_tokens);
}

// ---- timing ---------------------------------------------------------------------------------
// Median over 7 batches of the mean time of `launches` back-to-back launches (queued without host
// gaps, as in the decode stream).
template <class F>
float median_ms(cudaStream_t s, int launches, F&& launch) {
  cudaEvent_t a, b;
  check(cudaEventCreate(&a), "event");
  check(cudaEventCreate(&b), "event");
  for (int i = 0; i < 3; ++i) launch(i);  // warm-up
  std::vector<float> ms;
  for (int batch = 0; batch < 7; ++batch) {
    check(cudaEventRecord(a, s), "record");
    for (int i = 0; i < launches; ++i) launch(i);
    check(cudaEventRecord(b, s), "record");
    check(cudaEventSynchronize(b), "sync");
    float t = 0;
    check(cudaEventElapsedTime(&t, a, b), "elapsed");
    ms.push_back(t / static_cast<float>(launches));
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

void timing(cublasHandle_t blas, cudaStream_t s) {
  {
    HeadBuffers b;
    std::vector<std::uint16_t> w(b.w16.n), x(head_k);
    std::mt19937_64 rng(7);
    head_data(0, w, x, rng);
    b.w16.put(w, s);
    b.x16.put(x, s);
    head_reference(b, blas, s);
    const float alpha = 1.0F, beta = 0.0F;
    const float blas_ms = median_ms(s, 50, [&](int) {
      check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, head_rows, 1, head_k, &alpha, b.w32.p, CUDA_R_32F, head_k,
                         b.x32.p, CUDA_R_32F, head_k, &beta, b.y_ref.p, CUDA_R_32F, vocab,
                         CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
            "gemm");
    });
    const float twin_ms = median_ms(s, 50, [&](int) {
      check(mirage_v41_lm_head_bf16(b.x16.p, b.w16.p, b.y.p, head_rows, head_k, s), "twin");
    });
    const double bytes32 = 4.0 * head_rows * head_k, bytes16 = bytes32 / 2;
    std::printf("time lm head: cuBLAS FP32 %.3f ms (%.0f GB/s), twin BF16 %.3f ms (%.0f GB/s)\n", blas_ms,
                bytes32 / blas_ms / 1e6, twin_ms, bytes16 / twin_ms / 1e6);
    // Staged-schedule sweep (each variant also checked bit for bit).
    const auto want = b.y_ref.get(s);
    const auto sweep = [&](const char* label, auto launch) {
      check(cudaMemsetAsync(b.y.p, 0xff, vocab * sizeof(float), s), "memset");
      check(launch(), "variant");
      const auto got = b.y.get(s);
      std::size_t bad = 0;
      for (int i = 0; i < head_rows; ++i) bad += std::memcmp(&got[i], &want[i], 4) != 0;
      const float ms = median_ms(s, 50, [&](int) { check(launch(), "variant"); });
      std::printf("     sweep lm head %-14s %.3f ms (%.0f GB/s), %zu differ\n", label, ms, bytes16 / ms / 1e6, bad);
    };
    namespace g = mirage_v41_gemvx;
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(b.x16.p);
    const dim3 grid(head_rows / 32);
#define HEAD_VARIANT(KC, ST)                                                                              \
  sweep("KC" #KC " ST" #ST, [&] {                                                                         \
    static int configured = 0;                                                                            \
    return g::launch_staged<16, false, KC, ST, false>(configured, grid, s, true, xb, 0LL, b.w16.p, 0LL, nullptr, b.y.p, \
                                                      0LL, head_rows, head_k);                              \
  })
    HEAD_VARIANT(64, 4);
    HEAD_VARIANT(64, 8);
    HEAD_VARIANT(128, 3);
    HEAD_VARIANT(128, 4);
    HEAD_VARIANT(256, 2);
    HEAD_VARIANT(256, 3);
#undef HEAD_VARIANT
  }
  {
    constexpr int copies = 16;
    const std::size_t elements = static_cast<std::size_t>(woa_matrix_rows) * woa_k;
    Device<std::uint8_t> q(copies * elements), scale(copies * woa_scale_rows * woa_scale_cols);
    Device<std::uint16_t> w(copies * elements), x(woa_groups * woa_k), y(woa_groups * woa_rows);
    Device<unsigned char> workspace(small_blas_workspace);
    std::mt19937_64 rng(11);
    for (int i = 0; i < copies; ++i) {
      const auto c = woa_data(0, rng);
      check(cudaMemcpyAsync(q.p + i * elements, c.q.data(), elements, cudaMemcpyHostToDevice, s), "q");
      check(cudaMemcpyAsync(scale.p + i * c.scale.size(), c.scale.data(), c.scale.size(), cudaMemcpyHostToDevice, s),
            "scale");
      const auto folded = woa_fold(c);
      check(cudaMemcpyAsync(w.p + i * elements, folded.data(), elements * 2, cudaMemcpyHostToDevice, s), "w");
      if (i == 0) check(cudaMemcpyAsync(x.p, c.x.data(), c.x.size() * 2, cudaMemcpyHostToDevice, s), "x");
      check(cudaStreamSynchronize(s), "copy");
    }
    const float blas_ms = median_ms(s, 50, [&](int i) {
      woa_reference(blas, workspace.p, w.p + (i % copies) * elements, x.p, y.p);
    });
    const float twin_ms = median_ms(s, 50, [&](int i) {
      check(mirage_v41_wo_a_fp8(x.p, q.p + (i % copies) * elements,
                                scale.p + (i % copies) * woa_scale_rows * woa_scale_cols, y.p, s),
            "twin");
    });
    std::printf("time wo_a: cuBLAS BF16 %.1f us (%.0f GB/s), twin FP8 %.1f us (%.0f GB/s)\n", blas_ms * 1e3,
                2.0 * elements / blas_ms / 1e6, twin_ms * 1e3, 1.0 * elements / twin_ms / 1e6);
    Device<std::uint16_t> y_ref(woa_groups * woa_rows);
    woa_reference(blas, workspace.p, w.p, x.p, y_ref.p);
    const auto want = y_ref.get(s);
    namespace g = mirage_v41_gemvx;
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x.p);
    const dim3 grid(woa_rows / 32, woa_groups);
    const auto sweep = [&](const char* label, auto launch) {
      check(cudaMemsetAsync(y.p, 0xff, y.n * 2, s), "memset");
      check(launch(0), "variant");
      const auto got = y.get(s);
      std::size_t bad = 0;
      for (std::size_t i = 0; i < got.size(); ++i) bad += got[i] != want[i];
      const float ms = median_ms(s, 50, [&](int i) { check(launch(i % copies), "variant"); });
      std::printf("     sweep wo_a %-14s %.1f us (%.0f GB/s), %zu differ\n", label, ms * 1e3, 1.0 * elements / ms / 1e6,
                  bad);
    };
#define WOA_VARIANT(KC, ST)                                                                                   \
  sweep("KC" #KC " ST" #ST, [&](int i) {                                                                      \
    static int configured = 0;                                                                            \
    return g::launch_staged<32, true, KC, ST, true>(configured, grid, s, true, xb, static_cast<long long>(woa_k),           \
                                                    q.p + i * elements, static_cast<long long>(woa_rows) * woa_k, \
                                                    scale.p + i * woa_scale_rows * woa_scale_cols, y.p,         \
                                                    static_cast<long long>(woa_rows), woa_rows, woa_k);         \
  })
    WOA_VARIANT(128, 4);
    WOA_VARIANT(256, 3);
    WOA_VARIANT(256, 4);
    WOA_VARIANT(512, 2);
    WOA_VARIANT(512, 3);
#undef WOA_VARIANT
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool probe = false, time = false, only_tp4 = false;
  for (int i = 1; i < argc; ++i) {
    probe |= std::strcmp(argv[i], "--probe") == 0;
    time |= std::strcmp(argv[i], "--time") == 0;
    only_tp4 |= std::strcmp(argv[i], "--only-tp4") == 0;
  }
  try {
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    cublasHandle_t blas = make_handle(stream);
    check(cudaDeviceSynchronize(), "setup");
    if (!only_tp4) {
      head_cases(blas, stream, probe);
      head_rows_cases(stream);
      woa_cases(blas, stream);
    }
    head_cases_tp4(blas, stream);
    woa_cases_tp4(blas, stream);
    if (time) timing(blas, stream);
    cublasDestroy(blas);
    cudaStreamDestroy(stream);
  } catch (const std::exception& error) {
    std::printf("ERROR %s\n", error.what());
    return 2;
  }
  std::printf("%s: %d failing cases, %zu values compared\n", failures == 0 ? "PASS" : "FAIL", failures, compared);
  return failures == 0 ? 0 : 1;
}
