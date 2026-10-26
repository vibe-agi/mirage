// P1 gate: the prefill Engram broadcast's canonicalization
// (mirage_v41_bindings_r4_single_bf16) equals R4 (tp2_serving/r4_fold.hpp)
// of one rank's BF16 value and three +0 partials, for every BF16 bit pattern.
#include "r4_fold.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" cudaError_t mirage_v41_bindings_r4_single_bf16(void* data, long long n, cudaStream_t stream);

// V3 gate: the span Router twin (span_router_kernels.cu) == V6's
// mirage_v41_prefill_router_rows (the gemvx twin of the decode's cuBLAS order
// + the top-6 kernel), byte for byte: logits alone (vs mirage_v41_router_gemvx_fast
// at Tx 32) and the whole Router (scores in the logits slots, ids, weights), at
// w = 1..16 on random, wide-range and signed-zero inputs (D2: 9..16 run as
// 8-row launches); plus both times. And the joint head's finite check at 16 rows.
extern "C" cudaError_t mirage_v41_span_router_logits(const void* x, const void* weight, int rows, float* logits,
                                                     cudaStream_t stream);
extern "C" cudaError_t mirage_v41_span_router_rows(const void* x, const void* weight, const float* bias, int rows,
                                                   float* logits, std::int32_t* route_ids, float* route_weights,
                                                   cudaStream_t stream);
extern "C" cudaError_t mirage_v41_prefill_router_rows(const void* x, const void* weight, const float* bias, int rows,
                                                      float* logits, std::int32_t* route_ids, float* route_weights,
                                                      cudaStream_t stream);
extern "C" cudaError_t mirage_v41_bindings_finite_head(const float* logits, int rows, int columns, int stride,
                                                       unsigned* valid_rows, cudaStream_t stream);
extern "C" int mirage_v41_span_router_max_rows();
extern "C" int mirage_v41_bindings_finite_head_max_rows();
extern "C" cudaError_t mirage_v41_router_gemvx_fast(const void* x, int ldx, const void* w, int ldw, void* y, int ldy,
                                                    int rows, int outputs, int k, int tx, int bf16_out,
                                                    cudaStream_t stream);

namespace {

std::uint16_t bf16_bits(float value) {
  std::uint32_t bits{};
  std::memcpy(&bits, &value, 4);
  return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

// 0: random normal; 1: wide exponents (incl. subnormal BF16), 2: signed zeros
// and exact cancellations in x.
void fill(std::mt19937& rng, int mode, std::vector<std::uint16_t>& w, std::vector<std::uint16_t>& x,
          std::vector<float>& bias) {
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::uniform_int_distribution<int> exponent(-60, 20), coin(0, 7);
  for (auto& v : w) v = bf16_bits(0.02F * normal(rng));
  for (std::size_t i = 0; i < x.size(); ++i) {
    float value = normal(rng);
    if (mode == 1) value = std::ldexp(value, exponent(rng));
    if (mode == 2 && coin(rng) == 0) value = coin(rng) < 4 ? 0.0F : -0.0F;
    x[i] = bf16_bits(value);
  }
  if (mode == 2)
    for (std::size_t i = 0; i + 1 < x.size(); i += 64) x[i + 1] = static_cast<std::uint16_t>(x[i] ^ 0x8000U);
  for (auto& v : bias) v = 0.01F * normal(rng);
}

int router_test() {
  constexpr int hidden = 5120, experts = 384, max_rows = 16;
  std::vector<std::uint16_t> w(static_cast<std::size_t>(experts) * hidden), x(static_cast<std::size_t>(max_rows) * hidden);
  std::vector<float> bias(experts);
  void *dw{}, *dx{}, *dbias{}, *la{}, *lb{}, *ia{}, *ib{}, *wa{}, *wb{};
  const std::size_t logit_bytes = static_cast<std::size_t>(max_rows) * experts * 4;
  if (cudaMalloc(&dw, w.size() * 2) != cudaSuccess || cudaMalloc(&dx, x.size() * 2) != cudaSuccess ||
      cudaMalloc(&dbias, experts * 4) != cudaSuccess || cudaMalloc(&la, logit_bytes) != cudaSuccess ||
      cudaMalloc(&lb, logit_bytes) != cudaSuccess || cudaMalloc(&ia, max_rows * 6 * 4) != cudaSuccess ||
      cudaMalloc(&ib, max_rows * 6 * 4) != cudaSuccess || cudaMalloc(&wa, max_rows * 6 * 4) != cudaSuccess ||
      cudaMalloc(&wb, max_rows * 6 * 4) != cudaSuccess) {
    std::printf("prefill_bindings_kernels_test: router allocation failed\n");
    return 2;
  }
  std::mt19937 rng(1017);
  long long differ = 0;
  cudaEvent_t a{}, b{};
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  for (int mode = 0; mode < 3; ++mode) {
    fill(rng, mode, w, x, bias);
    cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbias, bias.data(), experts * 4, cudaMemcpyHostToDevice);
    for (int rows = 1; rows <= max_rows; ++rows) {
      const auto bytes = static_cast<std::size_t>(rows) * experts * 4;
      std::vector<std::uint8_t> ha(bytes), hb(bytes), ida(rows * 24), idb(rows * 24), wha(rows * 24), whb(rows * 24);
      cudaMemset(la, 0xA5, logit_bytes);
      cudaMemset(lb, 0x5A, logit_bytes);
      if (mirage_v41_span_router_logits(dx, dw, rows, static_cast<float*>(la), nullptr) != cudaSuccess ||
          mirage_v41_router_gemvx_fast(dx, hidden, dw, hidden, lb, experts, rows, experts, hidden, 32, 0, nullptr) !=
              cudaSuccess ||
          cudaMemcpy(ha.data(), la, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(hb.data(), lb, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("prefill_bindings_kernels_test: router logits launch failed\n");
        return 2;
      }
      const long long logits_differ = ha == hb ? 0 : 1;
      cudaMemset(la, 0xA5, logit_bytes);
      cudaMemset(lb, 0x5A, logit_bytes);
      if (mirage_v41_span_router_rows(dx, dw, static_cast<float*>(dbias), rows, static_cast<float*>(la),
                                      static_cast<std::int32_t*>(ia), static_cast<float*>(wa), nullptr) != cudaSuccess ||
          mirage_v41_prefill_router_rows(dx, dw, static_cast<float*>(dbias), rows, static_cast<float*>(lb),
                                         static_cast<std::int32_t*>(ib), static_cast<float*>(wb), nullptr) !=
              cudaSuccess ||
          cudaMemcpy(ha.data(), la, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(hb.data(), lb, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(ida.data(), ia, ida.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(idb.data(), ib, idb.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(wha.data(), wa, wha.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(whb.data(), wb, whb.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("prefill_bindings_kernels_test: router launch failed\n");
        return 2;
      }
      const long long router_differ = (ha == hb && ida == idb && wha == whb) ? 0 : 1;
      differ += logits_differ + router_differ;
      float ta = 0, tb = 0;
      if (mode == 0) {
        constexpr int reps = 200;
        cudaEventRecord(a);
        for (int i = 0; i < reps; ++i)
          mirage_v41_span_router_rows(dx, dw, static_cast<float*>(dbias), rows, static_cast<float*>(la),
                                      static_cast<std::int32_t*>(ia), static_cast<float*>(wa), nullptr);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        cudaEventElapsedTime(&ta, a, b);
        cudaEventRecord(a);
        for (int i = 0; i < reps; ++i)
          mirage_v41_prefill_router_rows(dx, dw, static_cast<float*>(dbias), rows, static_cast<float*>(lb),
                                         static_cast<std::int32_t*>(ib), static_cast<float*>(wb), nullptr);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        cudaEventElapsedTime(&tb, a, b);
        ta = ta * 1000 / reps;
        tb = tb * 1000 / reps;
      }
      // A1e: the span Router with its weight read from DRAM (24 rotated copies,
      // 94 MB, past the 24 MB L2), as in a span where the attention ran before it.
      float tc = 0;
      if (mode == 0) {
        static std::vector<void*> copies;
        if (copies.empty())
          for (int c = 0; c < 24; ++c) {
            void* p = nullptr;
            if (cudaMalloc(&p, w.size() * 2) != cudaSuccess) break;
            cudaMemcpy(p, dw, w.size() * 2, cudaMemcpyDeviceToDevice);
            copies.push_back(p);
          }
        constexpr int reps = 240;
        cudaEventRecord(a);
        for (int i = 0; i < reps; ++i)
          mirage_v41_span_router_rows(dx, copies[static_cast<std::size_t>(i) % copies.size()],
                                      static_cast<float*>(dbias), rows, static_cast<float*>(la),
                                      static_cast<std::int32_t*>(ia), static_cast<float*>(wa), nullptr);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        cudaEventElapsedTime(&tc, a, b);
        tc = tc * 1000 / reps;
      }
      std::printf("prefill_bindings_kernels_test: router mode=%d rows=%d logits=%s router=%s span_us=%.1f "
                  "span_dram_us=%.1f v6_us=%.1f\n",
                  mode, rows, logits_differ ? "DIFFER" : "equal", router_differ ? "DIFFER" : "equal", ta, tc, tb);
    }
  }
  if (cudaDeviceSynchronize() != cudaSuccess) {
    std::printf("prefill_bindings_kernels_test: router CUDA failure\n");
    return 2;
  }
  for (void* p : {dw, dx, dbias, la, lb, ia, ib, wa, wb}) cudaFree(p);
  std::printf("prefill_bindings_kernels_test: router %lld differing cases: %s\n", differ, differ == 0 ? "PASS" : "FAIL");
  return differ == 0 ? 0 : 1;
}

// D2: every row 0..15 checked: a non-finite value in any row clears the word,
// all-finite rows keep it; 17 rows are refused.
int finite_head_test() {
  constexpr int rows = 16, columns = 1000, stride = 1001;
  std::vector<float> host(static_cast<std::size_t>(rows) * stride, 1.0F);
  float* d{};
  unsigned* word{};
  if (cudaMalloc(&d, host.size() * 4) != cudaSuccess || cudaMalloc(&word, 4) != cudaSuccess) return 2;
  int failures = 0;
  for (int bad = -1; bad < rows; ++bad) {
    auto values = host;
    if (bad >= 0) values[static_cast<std::size_t>(bad) * stride + 999] = NAN;
    const unsigned start = 7;
    unsigned got = 0;
    if (cudaMemcpy(d, values.data(), values.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(word, &start, 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        mirage_v41_bindings_finite_head(d, rows, columns, stride, word, nullptr) != cudaSuccess ||
        cudaMemcpy(&got, word, 4, cudaMemcpyDeviceToHost) != cudaSuccess)
      return 2;
    if (got != (bad < 0 ? start : 0U)) {
      std::printf("prefill_bindings_kernels_test: finite head row %d: word %u\n", bad, got);
      ++failures;
    }
  }
  if (mirage_v41_bindings_finite_head(d, rows + 1, columns, stride, word, nullptr) != cudaErrorInvalidValue) ++failures;
  if (mirage_v41_span_router_max_rows() < rows || mirage_v41_bindings_finite_head_max_rows() < rows) ++failures;
  cudaFree(d);
  cudaFree(word);
  std::printf("prefill_bindings_kernels_test: finite head 16 rows: %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}

}  // namespace

int main() {
  constexpr long long n = 65536;
  std::vector<std::uint16_t> host(n), expected(n), actual(n);
  for (long long i = 0; i < n; ++i) {
    host[i] = static_cast<std::uint16_t>(i);
    const std::uint16_t parts[4]{host[i], 0, 0, 0};
    expected[i] = mirage::tp2_serving::r4_element_bf16(parts, 1, 4);
  }
  void* device{};
  if (cudaMalloc(&device, n * 2) != cudaSuccess ||
      cudaMemcpy(device, host.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
      mirage_v41_bindings_r4_single_bf16(device, n, nullptr) != cudaSuccess ||
      cudaMemcpy(actual.data(), device, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::printf("prefill_bindings_kernels_test: CUDA failure\n");
    return 2;
  }
  cudaFree(device);
  long long differ = 0;
  for (long long i = 0; i < n; ++i)
    if (actual[i] != expected[i]) {
      if (differ < 8) std::printf("x=0x%04llx kernel 0x%04x R4 0x%04x\n", i, actual[i], expected[i]);
      ++differ;
    }
  std::printf("prefill_bindings_kernels_test: r4_single_bf16 %lld / %lld differ: %s\n", differ, n,
              differ == 0 ? "PASS" : "FAIL");
  const int router = router_test();
  const int finite = finite_head_test();
  if (router == 2 || finite == 2) return 2;
  return differ == 0 && router == 0 && finite == 0 ? 0 : 1;
}
