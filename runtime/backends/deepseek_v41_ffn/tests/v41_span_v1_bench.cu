// V1 (verify span) measurements + checks on one GPU, synthetic weights at the
// TP4 shapes (not a model gate; the 4-rank gates are the serve's
// MIRAGE_V41_SPAN_HEAD_COMPARE trace and the harness output identity).
//
//   head:   rank-local LM head over w = 2..8 rows: today's batched FP32 cuBLAS
//           GEMM on the FP32 quarter (32,320 x 5,120, 662 MB; span_head.cpp's
//           exact call) vs mirage_v41_lm_head_bf16_rows on the BF16 quarter
//           (331 MB) whose widening is that FP32 quarter. Prints both times and
//           max |diff| / row max |logit|, and local argmax agreement, against the
//           batched GEMM and the per-row (decode-order) GEMM.
//   engram: mirage_v41_prefill_engram_gate at w = 1..8 rows (the wkv GEMM on
//           its few-row twin) == the first w rows of a 16-row call (the admitted
//           cubin; its rows are row-invariant), byte for byte (kv, gates, hc),
//           and both times.
// Exit status 0 = every bit-equality and bound check passed.
#include "mirage/backends/deepseek_v41_ffn/decode_gemvx_v41.h"
#include "mirage/backends/deepseek_v41_ffn/prefill_engram_v41.h"

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" cudaError_t mirage_v41_prefill_router_rows(const void* x, const void* weight, const float* bias, int rows,
                                                      float* logits, int32_t* route_ids, float* route_weights,
                                                      cudaStream_t stream);

namespace {

[[noreturn]] void die(const std::string& message) { throw std::runtime_error(message); }
void rt(cudaError_t status, const char* what) {
  if (status != cudaSuccess) die(std::string(what) + ": " + cudaGetErrorString(status));
}
void blas(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) die(std::string(what) + ": cuBLAS status " + std::to_string(status));
}

constexpr int hidden = 5120;
constexpr int local_vocab = 129280 / 4;
constexpr int stride = local_vocab + 1;  // span_head_layout.hpp
constexpr int max_rows = 8;

__global__ void widen(const __nv_bfloat16* in, float* out, long long n) {
  for (long long i = blockIdx.x * 1LL * blockDim.x + threadIdx.x; i < n; i += 1LL * gridDim.x * blockDim.x)
    out[i] = __bfloat162float(in[i]);
}
template <typename T>
T* device(std::size_t count) {
  void* p{};
  rt(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc");
  return static_cast<T*>(p);
}

struct Timer {
  cudaEvent_t a{}, b{};
  Timer() {
    rt(cudaEventCreate(&a), "event");
    rt(cudaEventCreate(&b), "event");
  }
  ~Timer() {
    cudaEventDestroy(a);
    cudaEventDestroy(b);
  }
  template <typename F>
  double ms(cudaStream_t s, F&& f, int reps) {
    f();  // warm (launch configuration)
    rt(cudaStreamSynchronize(s), "warm");
    rt(cudaEventRecord(a, s), "record");
    for (int i = 0; i < reps; ++i) f();
    rt(cudaEventRecord(b, s), "record");
    rt(cudaEventSynchronize(b), "sync");
    float t{};
    rt(cudaEventElapsedTime(&t, a, b), "elapsed");
    return t / reps;
  }
};

struct Diff {
  double max_abs{}, max_rel{};
  int argmax_differ{};
  int rows_differ{};
};
Diff diff(const std::vector<float>& a, int a_ld, const std::vector<float>& b, int b_ld, int rows) {
  Diff d;
  for (int r = 0; r < rows; ++r) {
    double row_abs = 0, scale = 0;
    int ia = 0, ib = 0;
    for (int i = 0; i < local_vocab; ++i) {
      const float x = a[static_cast<std::size_t>(r) * a_ld + i], y = b[static_cast<std::size_t>(r) * b_ld + i];
      row_abs = std::max(row_abs, static_cast<double>(std::fabs(x - y)));
      scale = std::max(scale, static_cast<double>(std::fabs(y)));
      if (x > a[static_cast<std::size_t>(r) * a_ld + ia]) ia = i;
      if (y > b[static_cast<std::size_t>(r) * b_ld + ib]) ib = i;
    }
    d.max_abs = std::max(d.max_abs, row_abs);
    if (scale > 0) d.max_rel = std::max(d.max_rel, row_abs / scale);
    d.argmax_differ += ia != ib;
    d.rows_differ += row_abs > 0;
  }
  return d;
}

int failures = 0;
void expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  }
}

void head_bench(cudaStream_t s) {
  std::mt19937 rng(1017);
  std::normal_distribution<float> wdist(0.0F, 0.02F), xdist(0.0F, 1.0F);
  const std::size_t wn = static_cast<std::size_t>(local_vocab) * hidden;
  std::vector<__nv_bfloat16> host_w(wn);
  for (auto& v : host_w) v = __float2bfloat16(wdist(rng));
  std::vector<__nv_bfloat16> host_x(static_cast<std::size_t>(max_rows) * hidden);
  for (auto& v : host_x) v = __float2bfloat16(xdist(rng));
  auto* w16 = device<__nv_bfloat16>(wn);
  auto* w32 = device<float>(wn);
  auto* x16 = device<__nv_bfloat16>(host_x.size());
  auto* x32 = device<float>(host_x.size());
  auto* out_a = device<float>(static_cast<std::size_t>(max_rows) * stride);
  auto* out_b = device<float>(static_cast<std::size_t>(max_rows) * stride);
  auto* out_c = device<float>(static_cast<std::size_t>(max_rows) * local_vocab);
  rt(cudaMemcpy(w16, host_w.data(), wn * 2, cudaMemcpyHostToDevice), "w upload");
  rt(cudaMemcpy(x16, host_x.data(), host_x.size() * 2, cudaMemcpyHostToDevice), "x upload");
  widen<<<1024, 256, 0, s>>>(w16, w32, static_cast<long long>(wn));
  widen<<<64, 256, 0, s>>>(x16, x32, static_cast<long long>(host_x.size()));
  rt(cudaStreamSynchronize(s), "widen");
  void* workspace{};
  rt(cudaMalloc(&workspace, 32U << 20), "blas workspace");
  cublasHandle_t handle{};
  blas(cublasCreate(&handle), "create");
  blas(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH), "math");
  blas(cublasSetAtomicsMode(handle, CUBLAS_ATOMICS_NOT_ALLOWED), "atomics");
  blas(cublasSetStream(handle, s), "stream");
  blas(cublasSetWorkspace(handle, workspace, 32U << 20), "workspace");
  const float alpha = 1.0F, beta = 0.0F;
  Timer timer;
  std::printf("head: w fp32_batched_ms bf16_rows_ms saved_ms | vs_batched max_abs max_rel argmax_differ | "
              "vs_per_row max_abs max_rel argmax_differ | batched_vs_per_row max_rel\n");
  for (int w = 2; w <= max_rows; ++w) {
    const auto gemm = [&] {
      blas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, local_vocab, w, hidden, &alpha, w32, CUDA_R_32F, hidden,
                        x32, CUDA_R_32F, hidden, &beta, out_a, CUDA_R_32F, stride, CUBLAS_COMPUTE_32F_PEDANTIC,
                        CUBLAS_GEMM_DEFAULT),
           "gemm");
    };
    const auto rows16 = [&] {
      rt(mirage_v41_lm_head_bf16_rows(x16, hidden, w16, out_b, stride, local_vocab, w, hidden, s), "bf16 rows");
    };
    const double t_gemm = timer.ms(s, gemm, 10), t_rows = timer.ms(s, rows16, 10);
    for (int r = 0; r < w; ++r)
      blas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, local_vocab, 1, hidden, &alpha, w32, CUDA_R_32F, hidden,
                        x32 + static_cast<std::size_t>(r) * hidden, CUDA_R_32F, hidden, &beta,
                        out_c + static_cast<std::size_t>(r) * local_vocab, CUDA_R_32F, local_vocab,
                        CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
           "per-row gemm");
    rt(cudaStreamSynchronize(s), "head sync");
    std::vector<float> a(static_cast<std::size_t>(w) * stride), b(a.size()),
        c(static_cast<std::size_t>(w) * local_vocab);
    rt(cudaMemcpy(a.data(), out_a, a.size() * 4, cudaMemcpyDeviceToHost), "a");
    rt(cudaMemcpy(b.data(), out_b, b.size() * 4, cudaMemcpyDeviceToHost), "b");
    rt(cudaMemcpy(c.data(), out_c, c.size() * 4, cudaMemcpyDeviceToHost), "c");
    const Diff vb = diff(b, stride, a, stride, w), vr = diff(b, stride, c, local_vocab, w),
               ar = diff(a, stride, c, local_vocab, w);
    std::printf("head: w=%d %.3f %.3f %.3f | %.3e %.3e %d | %.3e %.3e %d | %.3e\n", w, t_gemm, t_rows,
                t_gemm - t_rows, vb.max_abs, vb.max_rel, vb.argmax_differ, vr.max_abs, vr.max_rel,
                vr.argmax_differ, ar.max_rel);
    expect(vb.max_rel <= 1e-4 && vr.max_rel <= 1e-4, "head w=" + std::to_string(w) + " relative gap above 1e-4");
    expect(t_rows < t_gemm, "head w=" + std::to_string(w) + " BF16 rows not faster");
  }
  cublasDestroy(handle);
  for (void* p : {static_cast<void*>(w16), static_cast<void*>(w32), static_cast<void*>(x16),
                  static_cast<void*>(x32), static_cast<void*>(out_a), static_cast<void*>(out_b),
                  static_cast<void*>(out_c), workspace})
    cudaFree(p);
}

void engram_bench(cudaStream_t s) {
  const char* reason = nullptr;
  auto* engram = mirage_v41_prefill_engram_create(&reason);
  if (engram == nullptr) die(std::string("engram create: ") + (reason ? reason : "?"));
  std::mt19937 rng(14);
  std::uniform_int_distribution<int> byte(0, 255);
  const std::size_t wkv_bytes = 25600ULL * 6144, scale_bytes = 800ULL * 192;
  std::vector<std::uint8_t> host_wkv(wkv_bytes), host_scale(scale_bytes);
  for (auto& v : host_wkv) {
    v = static_cast<std::uint8_t>(byte(rng));
    if ((v & 0x7F) == 0x7F) v &= 0xFE;  // no e4m3 NaN
  }
  for (auto& v : host_scale) v = static_cast<std::uint8_t>(118 + byte(rng) % 8);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  constexpr int reference_rows = 16;  // > 8: the admitted cubin
  std::vector<__nv_bfloat16> host_q(4 * hidden), host_k(4 * hidden), host_rows(reference_rows * 6144ULL),
      host_hc(reference_rows * 4ULL * hidden);
  for (auto& v : host_q) v = __float2bfloat16(1.0F + 0.1F * dist(rng));
  for (auto& v : host_k) v = __float2bfloat16(1.0F + 0.1F * dist(rng));
  for (auto& v : host_rows) v = __float2bfloat16(0.05F * dist(rng));
  for (auto& v : host_hc) v = __float2bfloat16(dist(rng));
  auto* wkv = device<std::uint8_t>(wkv_bytes);
  auto* wkv_scale = device<std::uint8_t>(scale_bytes);
  auto* q = device<__nv_bfloat16>(host_q.size());
  auto* k = device<__nv_bfloat16>(host_k.size());
  auto* rows_d = device<__nv_bfloat16>(host_rows.size());
  auto* hc_a = device<__nv_bfloat16>(host_hc.size());
  auto* hc_b = device<__nv_bfloat16>(host_hc.size());
  const auto ws_bytes = mirage_v41_prefill_engram_workspace(reference_rows);
  auto* ws_a = device<std::uint8_t>(ws_bytes);
  auto* ws_b = device<std::uint8_t>(ws_bytes);
  rt(cudaMemcpy(wkv, host_wkv.data(), wkv_bytes, cudaMemcpyHostToDevice), "wkv");
  rt(cudaMemcpy(wkv_scale, host_scale.data(), scale_bytes, cudaMemcpyHostToDevice), "scale");
  rt(cudaMemcpy(q, host_q.data(), host_q.size() * 2, cudaMemcpyHostToDevice), "q");
  rt(cudaMemcpy(k, host_k.data(), host_k.size() * 2, cudaMemcpyHostToDevice), "k");
  rt(cudaMemcpy(rows_d, host_rows.data(), host_rows.size() * 2, cudaMemcpyHostToDevice), "rows");
  const auto args = [&](int w, void* hc, void* ws) {
    MirageV41PrefillEngramV1 a{};
    a.rows = w;
    a.table_rows = rows_d;
    a.hc = hc;
    a.wkv = wkv;
    a.wkv_scale = wkv_scale;
    a.q_weight = q;
    a.k_weight = k;
    a.workspace = ws;
    a.workspace_bytes = ws_bytes;
    return a;
  };
  Timer timer;
  // V3: the column-split gate (every rank's wkv part written into one staging,
  // as the all-gather leaves it) == the replicated twin, byte for byte.
  const auto split_ws_bytes = mirage_v41_prefill_engram_workspace(max_rows) + max_rows * 51200ULL;
  auto* ws_c = device<std::uint8_t>(split_ws_bytes);
  auto* hc_c = device<__nv_bfloat16>(host_hc.size());
  std::printf("engram_split: w world twin_gate_ms part_ms(rank 0 wkv_part + gate_parts) saved_ms equal(kv,gates,hc)\n");
  for (const int world : {2, 4}) {
    for (int w = 1; w <= 8; ++w) {
      rt(cudaMemcpy(hc_a, host_hc.data(), host_hc.size() * 2, cudaMemcpyHostToDevice), "hc");
      rt(cudaMemcpy(hc_c, host_hc.data(), host_hc.size() * 2, cudaMemcpyHostToDevice), "hc");
      rt(cudaMemset(ws_a, 0, ws_bytes), "ws");
      rt(cudaMemset(ws_c, 0x5A, split_ws_bytes), "ws");
      auto twin = args(w, hc_a, ws_a), split = args(w, hc_c, ws_c);
      split.workspace_bytes = split_ws_bytes;
      rt(mirage_v41_prefill_engram_gate(engram, &twin, s), "twin gate");
      for (int rank = 0; rank < world; ++rank)
        rt(mirage_v41_prefill_engram_wkv_part(engram, &split, rank, world, s), "wkv part");
      rt(mirage_v41_prefill_engram_gate_parts(engram, &split, world, s), "gate parts");
      rt(cudaStreamSynchronize(s), "split sync");
      const std::size_t hc_bytes = static_cast<std::size_t>(w) * 4 * hidden * 2;
      std::vector<std::uint8_t> ha(hc_bytes), hc(hc_bytes);
      rt(cudaMemcpy(ha.data(), hc_a, hc_bytes, cudaMemcpyDeviceToHost), "hc a");
      rt(cudaMemcpy(hc.data(), hc_c, hc_bytes, cudaMemcpyDeviceToHost), "hc c");
      void *kv_a{}, *kv_c{};
      float *g_a{}, *g_c{};
      mirage_v41_prefill_engram_views(ws_a, w, &kv_a, &g_a);
      mirage_v41_prefill_engram_views(ws_c, w, &kv_c, &g_c);
      std::vector<std::uint8_t> ka(static_cast<std::size_t>(w) * 25600 * 2), kc(ka.size()), ga(w * 16ULL), gc(ga.size());
      rt(cudaMemcpy(ka.data(), kv_a, ka.size(), cudaMemcpyDeviceToHost), "kv a");
      rt(cudaMemcpy(kc.data(), kv_c, kc.size(), cudaMemcpyDeviceToHost), "kv c");
      rt(cudaMemcpy(ga.data(), g_a, ga.size(), cudaMemcpyDeviceToHost), "g a");
      rt(cudaMemcpy(gc.data(), g_c, gc.size(), cudaMemcpyDeviceToHost), "g c");
      const bool equal = ka == kc && ga == gc && ha == hc;
      expect(equal, "engram split != twin at w=" + std::to_string(w) + " world=" + std::to_string(world));
      const double t_twin = timer.ms(s, [&] { rt(mirage_v41_prefill_engram_gate(engram, &twin, s), "gate"); }, 20);
      const double t_part = timer.ms(s, [&] {
        rt(mirage_v41_prefill_engram_wkv_part(engram, &split, 0, world, s), "part");
        rt(mirage_v41_prefill_engram_gate_parts(engram, &split, world, s), "parts");
      }, 20);
      std::printf("engram_split: w=%d world=%d %.3f %.3f %.3f %s\n", w, world, t_twin, t_part, t_twin - t_part,
                  equal ? "yes" : "NO");
    }
  }
  cudaFree(ws_c);
  cudaFree(hc_c);
  std::printf("engram: w twin_gate_ms cubin_gate_ms(16 rows) saved_ms equal(kv,gates,hc)\n");
  for (int w = 1; w <= 8; ++w) {
    rt(cudaMemcpy(hc_a, host_hc.data(), host_hc.size() * 2, cudaMemcpyHostToDevice), "hc");
    rt(cudaMemcpy(hc_b, host_hc.data(), host_hc.size() * 2, cudaMemcpyHostToDevice), "hc");
    rt(cudaMemset(ws_a, 0, ws_bytes), "ws");
    rt(cudaMemset(ws_b, 0xA5, ws_bytes), "ws");
    auto twin = args(w, hc_a, ws_a), cubin = args(reference_rows, hc_b, ws_b);
    rt(mirage_v41_prefill_engram_gate(engram, &twin, s), "twin gate");
    rt(mirage_v41_prefill_engram_gate(engram, &cubin, s), "cubin gate");
    rt(cudaStreamSynchronize(s), "engram sync");
    const std::size_t hc_bytes = static_cast<std::size_t>(w) * 4 * hidden * 2;
    std::vector<std::uint8_t> ha(hc_bytes), hb(hc_bytes);
    rt(cudaMemcpy(ha.data(), hc_a, hc_bytes, cudaMemcpyDeviceToHost), "hc a");
    rt(cudaMemcpy(hb.data(), hc_b, hc_bytes, cudaMemcpyDeviceToHost), "hc b");
    void *kv_a{}, *kv_b{};
    float *g_a{}, *g_b{};
    mirage_v41_prefill_engram_views(ws_a, w, &kv_a, &g_a);
    mirage_v41_prefill_engram_views(ws_b, reference_rows, &kv_b, &g_b);
    std::vector<std::uint8_t> ka(static_cast<std::size_t>(w) * 25600 * 2), kb(ka.size()), ga(w * 16ULL), gb(ga.size());
    rt(cudaMemcpy(ka.data(), kv_a, ka.size(), cudaMemcpyDeviceToHost), "kv a");
    rt(cudaMemcpy(kb.data(), kv_b, kb.size(), cudaMemcpyDeviceToHost), "kv b");
    rt(cudaMemcpy(ga.data(), g_a, ga.size(), cudaMemcpyDeviceToHost), "g a");
    rt(cudaMemcpy(gb.data(), g_b, gb.size(), cudaMemcpyDeviceToHost), "g b");
    std::size_t kv_differ = 0;
    for (std::size_t i = 0; i < ka.size(); i += 2) kv_differ += ka[i] != kb[i] || ka[i + 1] != kb[i + 1];
    const bool equal = kv_differ == 0 && ga == gb && ha == hb;
    expect(equal, "engram twin != cubin at w=" + std::to_string(w) + " (kv elements differ: " +
                      std::to_string(kv_differ) + ")");
    const double t_twin = timer.ms(s, [&] { rt(mirage_v41_prefill_engram_gate(engram, &twin, s), "gate"); }, 20);
    const double t_cubin = timer.ms(s, [&] { rt(mirage_v41_prefill_engram_gate(engram, &cubin, s), "gate"); }, 20);
    std::printf("engram: w=%d %.3f %.3f %.3f %s\n", w, t_twin, t_cubin, t_cubin - t_twin, equal ? "yes" : "NO");
    expect(t_twin < t_cubin, "engram twin not faster at w=" + std::to_string(w));
  }
  for (void* p : {static_cast<void*>(wkv), static_cast<void*>(wkv_scale), static_cast<void*>(q),
                  static_cast<void*>(k), static_cast<void*>(rows_d), static_cast<void*>(hc_a),
                  static_cast<void*>(hc_b), static_cast<void*>(ws_a), static_cast<void*>(ws_b)})
    cudaFree(p);
  mirage_v41_prefill_engram_destroy(engram);
}

// V3: the span's Router (route_device: gemvx + top-6, device only) per layer at
// w rows on synthetic weights; the time a trace-off span spends routing.
void router_bench(cudaStream_t s) {
  std::mt19937 rng(41);
  std::normal_distribution<float> dist(0.0F, 0.02F);
  std::vector<__nv_bfloat16> host_w(384ULL * hidden), host_x(static_cast<std::size_t>(max_rows) * hidden);
  for (auto& v : host_w) v = __float2bfloat16(dist(rng));
  for (auto& v : host_x) v = __float2bfloat16(50.0F * dist(rng));
  std::vector<float> host_bias(384);
  for (auto& v : host_bias) v = dist(rng);
  auto* w = device<__nv_bfloat16>(host_w.size());
  auto* x = device<__nv_bfloat16>(host_x.size());
  auto* bias = device<float>(384);
  auto* logits = device<float>(static_cast<std::size_t>(max_rows) * 384);
  auto* ids = device<std::int32_t>(max_rows * 6);
  auto* weights = device<float>(max_rows * 6);
  rt(cudaMemcpy(w, host_w.data(), host_w.size() * 2, cudaMemcpyHostToDevice), "w");
  rt(cudaMemcpy(x, host_x.data(), host_x.size() * 2, cudaMemcpyHostToDevice), "x");
  rt(cudaMemcpy(bias, host_bias.data(), 384 * 4, cudaMemcpyHostToDevice), "bias");
  Timer timer;
  std::printf("router: w route_ms(gemvx + top6, per layer) x40_ms\n");
  for (int rows = 1; rows <= max_rows; ++rows) {
    const double t = timer.ms(s, [&] {
      rt(mirage_v41_prefill_router_rows(x, w, bias, rows, logits, ids, weights, s), "router");
    }, 200);
    std::printf("router: w=%d %.4f %.3f\n", rows, t, 40 * t);
  }
  for (void* p : {static_cast<void*>(w), static_cast<void*>(x), static_cast<void*>(bias), static_cast<void*>(logits),
                  static_cast<void*>(ids), static_cast<void*>(weights)})
    cudaFree(p);
}

}  // namespace

int main(int argc, char** argv) try {
  bool head = true, engram = true, router = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--head") == 0) engram = router = false;
    else if (std::strcmp(argv[i], "--engram") == 0) head = router = false;
    else if (std::strcmp(argv[i], "--router") == 0) head = engram = false;
    else die(std::string("usage: v41_span_v1_bench [--head|--engram|--router]; unknown ") + argv[i]);
  }
  rt(cudaSetDevice(0), "device");
  rt(cudaFree(nullptr), "context");
  cudaStream_t s{};
  rt(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
  if (router) router_bench(s);
  if (engram) engram_bench(s);
  if (head) head_bench(s);
  cudaStreamDestroy(s);
  if (failures != 0) {
    std::fprintf(stderr, "mirage_deepseek_v41_span_v1_bench: %d failures\n", failures);
    return 1;
  }
  std::printf("mirage_deepseek_v41_span_v1_bench: PASS\n");
  return 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "mirage_deepseek_v41_span_v1_bench: %s\n", error.what());
  return 1;
}
