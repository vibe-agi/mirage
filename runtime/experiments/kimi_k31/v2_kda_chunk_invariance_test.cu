// Standalone CUDA test for Kimi V2 KDA precision & chunk-invariance ablation:
//   1. bf16      - current production BF16 WY-32 scan
//   2. bf16_sync - BF16 WY-32 scan with the 2 missing s_A __syncthreads() barriers added
//   3. tf32      - FP32 matrices/state + TF32 Tensor Core WY-32 scan
//   4. fp32      - sequential exact FP32 recurrence (bit-identical across arbitrary P splits)
//   5. bf16_dbuf - double-buffered scan
//   6. bf16_pipe - double-buffered scan with asynchronous prefetch
//
// Usage:
//   ./v2_kda_chunk_invariance_test [--mode=all|bf16|bf16_sync|bf16_dbuf|bf16_pipe|tf32|fp32] [--n=1176]
// Also suitable for `compute-sanitizer --tool racecheck ./v2_kda_chunk_invariance_test --mode=bf16_sync`.
#include "v2_prefill.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

using mirage::k31::v2::BF;
using mirage::k31::v2::KdaWyMode;
using mirage::k31::v2::PrefillWorkspace;
using mirage::k31::v2::kDim;
using mirage::k31::v2::kLocalHeads;
using mirage::k31::v2::kLocalWide;
using mirage::k31::v2::prefill_kda_wy;

struct ErrStats {
  double max_abs = 0.0;
  double rel_l2 = 0.0;
  size_t bit_diffs = 0;
};

static inline float bf16_to_f32(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

static inline BF f32_to_bf16(float x) { return __float2bfloat16_rn(x); }

ErrStats compare_bf16(const std::vector<BF>& a, const std::vector<BF>& b) {
  ErrStats st;
  double diff_sq = 0.0, ref_sq = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    uint16_t ba = 0, bb = 0;
    std::memcpy(&ba, &a[i], 2);
    std::memcpy(&bb, &b[i], 2);
    if (ba != bb) ++st.bit_diffs;
    double va = bf16_to_f32(ba);
    double vb = bf16_to_f32(bb);
    double d = std::fabs(va - vb);
    if (d > st.max_abs) st.max_abs = d;
    diff_sq += d * d;
    ref_sq += vb * vb;
  }
  st.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
  return st;
}

ErrStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
  ErrStats st;
  double diff_sq = 0.0, ref_sq = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], 4);
    std::memcpy(&ub, &b[i], 4);
    if (ua != ub) ++st.bit_diffs;
    double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (d > st.max_abs) st.max_abs = d;
    diff_sq += d * d;
    ref_sq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  st.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
  return st;
}

static uint32_t xorshift32(uint32_t& state) {
  uint32_t x = state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  state = x;
  return x;
}

static float rand_uniform(uint32_t& rng, float lo, float hi) {
  double u = static_cast<double>(xorshift32(rng)) / 4294967296.0;
  return static_cast<float>(lo + (hi - lo) * u);
}

struct RunOut {
  std::vector<BF> out;
  std::vector<float> state;
};

struct DevBuffers {
  BF* cq = nullptr;
  BF* ck = nullptr;
  BF* cv = nullptr;
  BF* f_in = nullptr;
  BF* b_in = nullptr;
  BF* gate = nullptr;
  float* dt_bias = nullptr;
  float* a_log = nullptr;
  float* o_norm = nullptr;
  float* state = nullptr;
  float* snap_state = nullptr;
  BF* out = nullptr;
  uint8_t* ws = nullptr;
  size_t ws_bytes = 0;

  void alloc(int n) {
    const size_t wide_n = static_cast<size_t>(n) * kLocalWide;
    const size_t head_n = static_cast<size_t>(n) * kLocalHeads;
    const size_t state_n = static_cast<size_t>(kLocalHeads) * kDim * kDim;
    ws_bytes = 256ull << 20;  // Includes the TF32 workspace for a 4096-token prefill.
    auto ck_alloc = [](auto** p, size_t elems) {
      cudaError_t e = cudaMalloc(p, elems * sizeof(**p));
      if (e != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed: %s\n", cudaGetErrorString(e));
        std::exit(2);
      }
    };
    ck_alloc(&cq, wide_n);
    ck_alloc(&ck, wide_n);
    ck_alloc(&cv, wide_n);
    ck_alloc(&f_in, wide_n);
    ck_alloc(&b_in, head_n);
    ck_alloc(&gate, wide_n);
    ck_alloc(&dt_bias, kLocalWide);
    ck_alloc(&a_log, kLocalHeads);
    ck_alloc(&o_norm, kDim);
    ck_alloc(&state, state_n);
    ck_alloc(&snap_state, state_n);
    ck_alloc(&out, wide_n);
    ck_alloc(&ws, ws_bytes);
  }

  void free_all() {
    cudaFree(cq);
    cudaFree(ck);
    cudaFree(cv);
    cudaFree(f_in);
    cudaFree(b_in);
    cudaFree(gate);
    cudaFree(dt_bias);
    cudaFree(a_log);
    cudaFree(o_norm);
    cudaFree(state);
    cudaFree(snap_state);
    cudaFree(out);
    cudaFree(ws);
  }
};

RunOut run_chunks(const DevBuffers& d, int n, const std::vector<int>& chunks, KdaWyMode mode, cudaStream_t stream) {
  const size_t state_n = static_cast<size_t>(kLocalHeads) * kDim * kDim;
  const size_t wide_n = static_cast<size_t>(n) * kLocalWide;
  cudaMemsetAsync(d.state, 0, state_n * sizeof(float), stream);
  cudaMemsetAsync(d.out, 0, wide_n * sizeof(BF), stream);

  int pos = 0;
  for (int cn : chunks) {
    PrefillWorkspace ar{d.ws, d.ws_bytes};
    prefill_kda_wy(ar,
                   d.cq + static_cast<size_t>(pos) * kLocalWide,
                   d.ck + static_cast<size_t>(pos) * kLocalWide,
                   d.cv + static_cast<size_t>(pos) * kLocalWide,
                   d.f_in + static_cast<size_t>(pos) * kLocalWide,
                   d.b_in + static_cast<size_t>(pos) * kLocalHeads,
                   d.gate + static_cast<size_t>(pos) * kLocalWide,
                   d.dt_bias, d.a_log, d.o_norm,
                   d.state,
                   d.out + static_cast<size_t>(pos) * kLocalWide,
                   cn, stream, mode);
    pos += cn;
  }
  if (pos != n) {
    std::fprintf(stderr, "chunk sum %d != n %d\n", pos, n);
    std::exit(2);
  }
  cudaError_t err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error in run_chunks: %s\n", cudaGetErrorString(err));
    std::exit(2);
  }
  RunOut res;
  res.out.resize(wide_n);
  res.state.resize(state_n);
  cudaMemcpy(res.out.data(), d.out, wide_n * sizeof(BF), cudaMemcpyDeviceToHost);
  cudaMemcpy(res.state.data(), d.state, state_n * sizeof(float), cudaMemcpyDeviceToHost);
  return res;
}

struct InChunkSnapOut {
  RunOut full;
  std::vector<float> mid_state;
  RunOut resumed_tail;
};

InChunkSnapOut run_inchunk_snap(const DevBuffers& d, int n, int snap_len, KdaWyMode mode, cudaStream_t stream) {
  const size_t state_n = static_cast<size_t>(kLocalHeads) * kDim * kDim;
  const size_t wide_n = static_cast<size_t>(n) * kLocalWide;
  const int tail_n = n - snap_len;
  const size_t tail_wide = static_cast<size_t>(tail_n) * kLocalWide;

  cudaMemsetAsync(d.state, 0, state_n * sizeof(float), stream);
  cudaMemsetAsync(d.snap_state, 0, state_n * sizeof(float), stream);
  cudaMemsetAsync(d.out, 0, wide_n * sizeof(BF), stream);
  {
    PrefillWorkspace ar{d.ws, d.ws_bytes};
    prefill_kda_wy(ar, d.cq, d.ck, d.cv, d.f_in, d.b_in, d.gate,
                   d.dt_bias, d.a_log, d.o_norm, d.state, d.out, n, stream, mode,
                   d.snap_state, snap_len);
  }
  cudaError_t err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error in run_inchunk_snap full: %s\n", cudaGetErrorString(err));
    std::exit(2);
  }

  InChunkSnapOut res;
  res.full.out.resize(wide_n);
  res.full.state.resize(state_n);
  res.mid_state.resize(state_n);
  cudaMemcpy(res.full.out.data(), d.out, wide_n * sizeof(BF), cudaMemcpyDeviceToHost);
  cudaMemcpy(res.full.state.data(), d.state, state_n * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(res.mid_state.data(), d.snap_state, state_n * sizeof(float), cudaMemcpyDeviceToHost);

  // Restore captured mid_state into d.state and execute ONLY the remaining tail [snap_len..n).
  cudaMemcpyAsync(d.state, d.snap_state, state_n * sizeof(float), cudaMemcpyDeviceToDevice, stream);
  cudaMemsetAsync(d.out, 0, tail_wide * sizeof(BF), stream);
  {
    PrefillWorkspace ar{d.ws, d.ws_bytes};
    prefill_kda_wy(ar,
                   d.cq + static_cast<size_t>(snap_len) * kLocalWide,
                   d.ck + static_cast<size_t>(snap_len) * kLocalWide,
                   d.cv + static_cast<size_t>(snap_len) * kLocalWide,
                   d.f_in + static_cast<size_t>(snap_len) * kLocalWide,
                   d.b_in + static_cast<size_t>(snap_len) * kLocalHeads,
                   d.gate + static_cast<size_t>(snap_len) * kLocalWide,
                   d.dt_bias, d.a_log, d.o_norm,
                   d.state, d.out, tail_n, stream, mode);
  }
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error in run_inchunk_snap resume: %s\n", cudaGetErrorString(err));
    std::exit(2);
  }
  res.resumed_tail.out.resize(tail_wide);
  res.resumed_tail.state.resize(state_n);
  cudaMemcpy(res.resumed_tail.out.data(), d.out, tail_wide * sizeof(BF), cudaMemcpyDeviceToHost);
  cudaMemcpy(res.resumed_tail.state.data(), d.state, state_n * sizeof(float), cudaMemcpyDeviceToHost);
  return res;
}

int verify_conv_hist_inchunk(const DevBuffers& d, int n, cudaStream_t stream) {
  const size_t hist_elems = static_cast<size_t>(3) * kLocalWide * 4;
  BF* d_init = nullptr;
  BF* d_work = nullptr;
  BF* d_dst = nullptr;
  BF* d_ref = nullptr;
  cudaMalloc(&d_init, hist_elems * sizeof(BF));
  cudaMalloc(&d_work, hist_elems * sizeof(BF));
  cudaMalloc(&d_dst, hist_elems * sizeof(BF));
  cudaMalloc(&d_ref, hist_elems * sizeof(BF));

  std::vector<BF> h_init(hist_elems);
  uint32_t rng = 0x55aa3311u;
  for (size_t i = 0; i < hist_elems; ++i) h_init[i] = f32_to_bf16(rand_uniform(rng, -2.0f, 2.0f));
  cudaMemcpyAsync(d_init, h_init.data(), hist_elems * sizeof(BF), cudaMemcpyHostToDevice, stream);

  int errs = 0;
  for (int snap_n : {1, 2, 3, 4, 32, std::min(192, n - 1)}) {
    if (snap_n <= 0 || snap_n >= n) continue;
    cudaMemcpyAsync(d_work, d_init, hist_elems * sizeof(BF), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(d_ref, d_init, hist_elems * sizeof(BF), cudaMemcpyDeviceToDevice, stream);
    cudaMemsetAsync(d_dst, 0, hist_elems * sizeof(BF), stream);

    mirage::k31::v2::k_prefill_kda_save_hist_to_dst<<<3 * kLocalWide / 256, 256, 0, stream>>>(
        d.cq, d.ck, d.cv, d_work, d_dst, snap_n);
    mirage::k31::v2::k_prefill_kda_save_hist_split<<<3 * kLocalWide / 256, 256, 0, stream>>>(
        d.cq, d.ck, d.cv, d_ref, snap_n);
    cudaStreamSynchronize(stream);

    std::vector<BF> h_work(hist_elems), h_dst(hist_elems), h_ref(hist_elems);
    cudaMemcpy(h_work.data(), d_work, hist_elems * sizeof(BF), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dst.data(), d_dst, hist_elems * sizeof(BF), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ref.data(), d_ref, hist_elems * sizeof(BF), cudaMemcpyDeviceToHost);

    if (compare_bf16(h_dst, h_ref).bit_diffs != 0 || compare_bf16(h_work, h_init).bit_diffs != 0) {
      std::fprintf(stderr, "FAIL: conv hist in-chunk snapshot mismatch at snap_n=%d\n", snap_n);
      ++errs;
    }
  }
  cudaFree(d_init);
  cudaFree(d_work);
  cudaFree(d_dst);
  cudaFree(d_ref);
  return errs;
}

const char* mode_name(KdaWyMode m) {
  switch (m) {
    case KdaWyMode::kBf16: return "bf16";
    case KdaWyMode::kBf16Sync: return "bf16_sync";
    case KdaWyMode::kBf16Dbuf: return "bf16_dbuf";
    case KdaWyMode::kBf16Pipe: return "bf16_pipe";
    case KdaWyMode::kTf32: return "tf32";
    case KdaWyMode::kFp32: return "fp32";
  }
  return "?";
}

float bench_scan_only_us(const DevBuffers& d, int n, KdaWyMode mode, int warmup, int iters, cudaStream_t stream) {
  const int num_chunks = (n + mirage::k31::v2::kWyChunk - 1) / mirage::k31::v2::kWyChunk;
  const size_t mat_elems = static_cast<size_t>(num_chunks) * kLocalHeads * mirage::k31::v2::kWyChunk * kDim;
  const size_t state_n = static_cast<size_t>(kLocalHeads) * kDim * kDim;
  PrefillWorkspace ar{d.ws, d.ws_bytes};
  BF* W_all = ar.take<BF>(mat_elems);
  BF* U_all = ar.take<BF>(mat_elems);
  BF* Q_all = ar.take<BF>(mat_elems);
  BF* K_all = ar.take<BF>(mat_elems);
  float* M_all = ar.take<float>(static_cast<size_t>(num_chunks) * kLocalHeads * mirage::k31::v2::kWyChunk * mirage::k31::v2::kWyChunk);
  float* dec_all = ar.take<float>(static_cast<size_t>(num_chunks) * kLocalHeads * kDim);
  BF* O_all = ar.take<BF>(static_cast<size_t>(n) * kLocalHeads * kDim);
  mirage::k31::v2::k_wy_kda_prep_tf32<<<dim3(kLocalHeads, num_chunks), 128, 0, stream>>>(
      d.cq, d.ck, d.cv, d.f_in, d.b_in, d.dt_bias, d.a_log, n, num_chunks,
      W_all, U_all, Q_all, K_all, M_all, dec_all);
  cudaMemsetAsync(d.state, 0, state_n * sizeof(float), stream);
  auto launch = [&]() {
    if (mode == KdaWyMode::kBf16Pipe) {
      mirage::k31::v2::k_wy_kda_scan_v6_bf16_pipe<<<dim3(kLocalHeads, 4), 128, 0, stream>>>(
          W_all, U_all, Q_all, K_all, M_all, dec_all, d.state, O_all, n, num_chunks);
    } else if (mode == KdaWyMode::kBf16Dbuf) {
      mirage::k31::v2::k_wy_kda_scan_v6_bf16_dbuf<<<dim3(kLocalHeads, 4), 128, 0, stream>>>(
          W_all, U_all, Q_all, K_all, M_all, dec_all, d.state, O_all, n, num_chunks);
    } else if (mode == KdaWyMode::kBf16Sync) {
      mirage::k31::v2::k_wy_kda_scan_v6_bf16<true><<<dim3(kLocalHeads, 4), 128, 0, stream>>>(
          W_all, U_all, Q_all, K_all, M_all, dec_all, d.state, O_all, n, num_chunks);
    } else {
      mirage::k31::v2::k_wy_kda_scan_v6_bf16<false><<<dim3(kLocalHeads, 4), 128, 0, stream>>>(
          W_all, U_all, Q_all, K_all, M_all, dec_all, d.state, O_all, n, num_chunks);
    }
  };
  for (int i = 0; i < warmup; ++i) launch();
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  cudaEventRecord(ev0, stream);
  for (int i = 0; i < iters; ++i) launch();
  cudaEventRecord(ev1, stream);
  cudaEventSynchronize(ev1);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, ev0, ev1);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  return (ms * 1000.f) / static_cast<float>(iters);
}

float bench_mode_ms(const DevBuffers& d, int n, KdaWyMode mode, int warmup, int iters, cudaStream_t stream) {
  const size_t state_n = static_cast<size_t>(kLocalHeads) * kDim * kDim;
  auto step = [&]() {
    cudaMemsetAsync(d.state, 0, state_n * sizeof(float), stream);
    PrefillWorkspace ar{d.ws, d.ws_bytes};
    prefill_kda_wy(ar, d.cq, d.ck, d.cv, d.f_in, d.b_in, d.gate,
                   d.dt_bias, d.a_log, d.o_norm, d.state, d.out, n, stream, mode);
  };
  for (int i = 0; i < warmup; ++i) step();
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  cudaEventRecord(ev0, stream);
  for (int i = 0; i < iters; ++i) step();
  cudaEventRecord(ev1, stream);
  cudaEventSynchronize(ev1);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, ev0, ev1);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  return ms / static_cast<float>(iters);
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode_arg = "all";
  int n = 1176;
  bool do_bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--mode=", 7) == 0) {
      mode_arg = argv[i] + 7;
    } else if (std::strncmp(argv[i], "--n=", 4) == 0) {
      n = std::atoi(argv[i] + 4);
    } else if (std::strcmp(argv[i], "--bench") == 0) {
      do_bench = true;
    }
  }
  // The edge suite reuses the same input buffers for up to 87 rows.
  if (n < 87 || n > 4096) {
    std::fprintf(stderr, "--n must be in [87, 4096]\n");
    return 2;
  }

  // Only an explicit test argument may run the unsynchronized negative control.
  if (mirage::k31::v2::kda_wy_mode() == KdaWyMode::kBf16 ||
      mirage::k31::v2::parse_kda_wy_mode(nullptr) != KdaWyMode::kBf16 ||
      mirage::k31::v2::parse_kda_wy_mode("bf16") != KdaWyMode::kBf16 ||
      mirage::k31::v2::parse_kda_wy_mode("bf16_sync") != KdaWyMode::kBf16Sync ||
      mirage::k31::v2::parse_kda_wy_mode("bf16_dbuf") != KdaWyMode::kBf16Dbuf ||
      mirage::k31::v2::parse_kda_wy_mode("bf16_pipe") != KdaWyMode::kBf16Pipe ||
      mirage::k31::v2::parse_kda_wy_mode("tf32") != KdaWyMode::kTf32 ||
      mirage::k31::v2::parse_kda_wy_mode("fp32") != KdaWyMode::kFp32) {
    std::fprintf(stderr, "parse_kda_wy_mode self-check failed\n");
    return 1;
  }

  const size_t wide_n = static_cast<size_t>(n) * kLocalWide;
  const size_t head_n = static_cast<size_t>(n) * kLocalHeads;
  std::vector<BF> h_cq(wide_n), h_ck(wide_n), h_cv(wide_n), h_f(wide_n), h_b(head_n), h_gate(wide_n);
  std::vector<float> h_dt(kLocalWide), h_alog(kLocalHeads), h_norm(kDim);

  uint32_t rng = 0x12345678u;
  for (size_t i = 0; i < wide_n; ++i) {
    h_cq[i] = f32_to_bf16(rand_uniform(rng, -1.0f, 1.0f));
    h_ck[i] = f32_to_bf16(rand_uniform(rng, -1.0f, 1.0f));
    h_cv[i] = f32_to_bf16(rand_uniform(rng, -1.0f, 1.0f));
    h_f[i] = f32_to_bf16(rand_uniform(rng, -3.0f, 1.0f));
    h_gate[i] = f32_to_bf16(rand_uniform(rng, -2.0f, 2.0f));
  }
  for (size_t i = 0; i < head_n; ++i) h_b[i] = f32_to_bf16(rand_uniform(rng, -1.5f, 1.5f));
  for (int i = 0; i < kLocalWide; ++i) h_dt[i] = rand_uniform(rng, -3.5f, -0.5f);
  // Mix slow-decay heads (a_log near -3.5) and faster-decay heads (a_log near 0.2).
  for (int h = 0; h < kLocalHeads; ++h) h_alog[h] = -3.5f + 3.7f * (static_cast<float>(h) / static_cast<float>(kLocalHeads - 1));
  for (int d = 0; d < kDim; ++d) h_norm[d] = 0.8f + 0.4f * (static_cast<float>(d) / static_cast<float>(kDim));

  DevBuffers dev;
  dev.alloc(n);
  cudaStream_t stream = nullptr;
  cudaStreamCreate(&stream);
  cudaMemcpyAsync(dev.cq, h_cq.data(), wide_n * sizeof(BF), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(dev.ck, h_ck.data(), wide_n * sizeof(BF), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(dev.cv, h_cv.data(), wide_n * sizeof(BF), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(dev.f_in, h_f.data(), wide_n * sizeof(BF), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(dev.b_in, h_b.data(), head_n * sizeof(BF), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(dev.gate, h_gate.data(), wide_n * sizeof(BF), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(dev.dt_bias, h_dt.data(), kLocalWide * sizeof(float), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(dev.a_log, h_alog.data(), kLocalHeads * sizeof(float), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(dev.o_norm, h_norm.data(), kDim * sizeof(float), cudaMemcpyHostToDevice, stream);

  const std::vector<int> c_unsplit = {n};
  // Short racecheck runs need a positive prefix even with a 56-row tail.
  const std::vector<int> c_marked = n > 228 ? std::vector<int>{87, 85, n - 172}
                                             : std::vector<int>{1, 32, n - 33};
  const std::vector<int> c_split_tail = n > 228 ? std::vector<int>{87, 85, n - 228, 56}
                                                 : std::vector<int>{n - 56, 56};

  std::vector<KdaWyMode> modes;
  if (mode_arg == "all") {
    modes = {KdaWyMode::kFp32, KdaWyMode::kTf32, KdaWyMode::kBf16Sync, KdaWyMode::kBf16Dbuf, KdaWyMode::kBf16Pipe, KdaWyMode::kBf16};
  } else {
    modes = {mirage::k31::v2::parse_kda_wy_mode(mode_arg.c_str())};
  }

  RunOut ref_fp32, ref_bf16_sync_un, ref_bf16_sync_mk, ref_bf16_sync_sp;
  bool have_ref = false;
  bool have_sync_ref = false;
  if (mode_arg == "all") {
    ref_fp32 = run_chunks(dev, n, c_unsplit, KdaWyMode::kFp32, stream);
    have_ref = true;
  }

  int failures = 0;
  for (KdaWyMode m : modes) {
    RunOut r_un = (m == KdaWyMode::kFp32 && have_ref) ? ref_fp32 : run_chunks(dev, n, c_unsplit, m, stream);
    RunOut r_mk = run_chunks(dev, n, c_marked, m, stream);
    RunOut r_sp = run_chunks(dev, n, c_split_tail, m, stream);
    RunOut r_rep = run_chunks(dev, n, c_marked, m, stream);

    ErrStats mk_out = compare_bf16(r_mk.out, r_un.out);
    ErrStats mk_st = compare_f32(r_mk.state, r_un.state);
    ErrStats sp_out = compare_bf16(r_sp.out, r_un.out);
    ErrStats sp_st = compare_f32(r_sp.state, r_un.state);
    ErrStats rep_out = compare_bf16(r_rep.out, r_mk.out);
    ErrStats rep_st = compare_f32(r_rep.state, r_mk.state);

    std::printf(
        "mode=%-9s | marked_vs_unsplit: out_rel=%.6f state_rel=%.6f | "
        "split56_vs_unsplit: out_rel=%.6f state_rel=%.6f | repeat_diffs: out=%zu state=%zu",
        mode_name(m), mk_out.rel_l2, mk_st.rel_l2, sp_out.rel_l2, sp_st.rel_l2,
        rep_out.bit_diffs, rep_st.bit_diffs);
    if (have_ref) {
      ErrStats ref_un_out = compare_bf16(r_un.out, ref_fp32.out);
      ErrStats ref_un_st = compare_f32(r_un.state, ref_fp32.state);
      ErrStats ref_mk_st = compare_f32(r_mk.state, ref_fp32.state);
      std::printf(" | vs_fp32: unsplit_out=%.6f unsplit_st=%.6f marked_st=%.6f",
                  ref_un_out.rel_l2, ref_un_st.rel_l2, ref_mk_st.rel_l2);
    }
    std::printf("\n");

    if (m == KdaWyMode::kFp32) {
      if (mk_out.bit_diffs != 0 || mk_st.bit_diffs != 0 || sp_out.bit_diffs != 0 || sp_st.bit_diffs != 0) {
        std::fprintf(stderr, "FAIL: fp32 sequential reference must be bit-identical across chunk splits!\n");
        ++failures;
      }
    }
    if (m == KdaWyMode::kTf32) {
      if (mk_st.rel_l2 > 5e-3 || sp_st.rel_l2 > 5e-3 || rep_out.bit_diffs != 0 || rep_st.bit_diffs != 0) {
        std::fprintf(stderr, "FAIL: tf32 chunk invariance or repeatability exceeded threshold!\n");
        ++failures;
      }
    }
    if (m == KdaWyMode::kBf16Sync || m == KdaWyMode::kBf16Dbuf || m == KdaWyMode::kBf16Pipe) {
      if (rep_out.bit_diffs != 0 || rep_st.bit_diffs != 0) {
        std::fprintf(stderr, "FAIL: %s was not repeatable!\n", mode_name(m));
        ++failures;
      }
    }

    // Zero-split in-chunk WY-32 snapshot parity: capturing mid-chunk state MUST leave Turn-1 output
    // and final state 100% bit-identical to unsplit, match prefix-only state bit-for-bit, and resume
    // bit-identically across the aligned tail [snap_len..n).
    const int snap_len = (n > 192) ? 192 : 32;
    if (snap_len < n) {
      InChunkSnapOut sc = run_inchunk_snap(dev, n, snap_len, m, stream);
      RunOut pref_only = run_chunks(dev, snap_len, {snap_len}, m, stream);
      std::vector<BF> ref_tail(r_un.out.begin() + static_cast<size_t>(snap_len) * kLocalWide, r_un.out.end());
      ErrStats f_out = compare_bf16(sc.full.out, r_un.out);
      ErrStats f_st = compare_f32(sc.full.state, r_un.state);
      ErrStats mid_st = compare_f32(sc.mid_state, pref_only.state);
      ErrStats res_out = compare_bf16(sc.resumed_tail.out, ref_tail);
      ErrStats res_st = compare_f32(sc.resumed_tail.state, r_un.state);
      std::printf(
          "mode=%-9s inchunk_snap(snap_len=%d/%d) diffs: full=(%zu,%zu) mid_vs_prefix=%zu resume=(%zu,%zu)\n",
          mode_name(m), snap_len, n, f_out.bit_diffs, f_st.bit_diffs, mid_st.bit_diffs,
          res_out.bit_diffs, res_st.bit_diffs);
      if (m != KdaWyMode::kBf16 &&
          (f_out.bit_diffs || f_st.bit_diffs || mid_st.bit_diffs || res_out.bit_diffs || res_st.bit_diffs)) {
        std::fprintf(stderr, "FAIL: %s in-chunk snapshot was not bit-identical!\n", mode_name(m));
        ++failures;
      }
    }
    if (m == KdaWyMode::kBf16Sync) {
      ref_bf16_sync_un = std::move(r_un);
      ref_bf16_sync_mk = std::move(r_mk);
      ref_bf16_sync_sp = std::move(r_sp);
      have_sync_ref = true;
    }
    if (m == KdaWyMode::kBf16Dbuf || m == KdaWyMode::kBf16Pipe) {
      if (!have_sync_ref) {
        ref_bf16_sync_un = run_chunks(dev, n, c_unsplit, KdaWyMode::kBf16Sync, stream);
        ref_bf16_sync_mk = run_chunks(dev, n, c_marked, KdaWyMode::kBf16Sync, stream);
        ref_bf16_sync_sp = run_chunks(dev, n, c_split_tail, KdaWyMode::kBf16Sync, stream);
        have_sync_ref = true;
      }
      ErrStats eq_un_out = compare_bf16(r_un.out, ref_bf16_sync_un.out);
      ErrStats eq_un_st = compare_f32(r_un.state, ref_bf16_sync_un.state);
      ErrStats eq_mk_out = compare_bf16(r_mk.out, ref_bf16_sync_mk.out);
      ErrStats eq_mk_st = compare_f32(r_mk.state, ref_bf16_sync_mk.state);
      ErrStats eq_sp_out = compare_bf16(r_sp.out, ref_bf16_sync_sp.out);
      ErrStats eq_sp_st = compare_f32(r_sp.state, ref_bf16_sync_sp.state);
      std::printf("mode=%s vs bf16_sync n=%d unsplit/marked/split56 output,state diffs=(%zu,%zu,%zu,%zu,%zu,%zu)\n",
                  mode_name(m), n, eq_un_out.bit_diffs, eq_un_st.bit_diffs, eq_mk_out.bit_diffs,
                  eq_mk_st.bit_diffs, eq_sp_out.bit_diffs, eq_sp_st.bit_diffs);
      if (eq_un_out.bit_diffs || eq_un_st.bit_diffs || eq_mk_out.bit_diffs ||
          eq_mk_st.bit_diffs || eq_sp_out.bit_diffs || eq_sp_st.bit_diffs) {
        std::fprintf(stderr, "FAIL: %s must be bit-identical to bf16_sync!\n", mode_name(m));
        ++failures;
      }
    }
  }

  // Edge-length parity checks for bf16_pipe: first/last/single chunk (1, 17, 32), two-chunk (33, 64), multi-chunk (87).
  if (mode_arg == "all" || mode_arg == "bf16_pipe") {
    for (int edge_n : {1, 17, 32, 33, 64, 87}) {
      RunOut e_sync = run_chunks(dev, edge_n, {edge_n}, KdaWyMode::kBf16Sync, stream);
      RunOut e_pipe = run_chunks(dev, edge_n, {edge_n}, KdaWyMode::kBf16Pipe, stream);
      ErrStats eo = compare_bf16(e_pipe.out, e_sync.out);
      ErrStats es = compare_f32(e_pipe.state, e_sync.state);
      if (eo.bit_diffs != 0 || es.bit_diffs != 0) {
        std::fprintf(stderr, "FAIL: bf16_pipe edge n=%d mismatch vs bf16_sync! out=%zu state=%zu\n",
                     edge_n, eo.bit_diffs, es.bit_diffs);
        ++failures;
      }
    }
    // Also verify chained multi-call split [1, 32, 33, 17] carrying non-zero state across calls.
    RunOut ch_sync = run_chunks(dev, 83, {1, 32, 33, 17}, KdaWyMode::kBf16Sync, stream);
    RunOut ch_pipe = run_chunks(dev, 83, {1, 32, 33, 17}, KdaWyMode::kBf16Pipe, stream);
    ErrStats co = compare_bf16(ch_pipe.out, ch_sync.out);
    ErrStats cs = compare_f32(ch_pipe.state, ch_sync.state);
    if (co.bit_diffs != 0 || cs.bit_diffs != 0) {
      std::fprintf(stderr, "FAIL: bf16_pipe chained [1,32,33,17] mismatch vs bf16_sync! out=%zu state=%zu\n",
                   co.bit_diffs, cs.bit_diffs);
      ++failures;
    }
  }

  failures += verify_conv_hist_inchunk(dev, n, stream);

  if (do_bench) {
    for (KdaWyMode m : modes) {
      float ms = bench_mode_ms(dev, n, m, 5, 25, stream);
      std::printf("bench mode=%-9s n=%d avg_ms=%.4f", mode_name(m), n, ms);
      if (m == KdaWyMode::kBf16 || m == KdaWyMode::kBf16Sync || m == KdaWyMode::kBf16Dbuf || m == KdaWyMode::kBf16Pipe) {
        float us = bench_scan_only_us(dev, n, m, 5, 30, stream);
        std::printf(" | scan_only_us=%.2f", us);
      }
      std::printf("\n");
    }
  }

  cudaStreamDestroy(stream);
  dev.free_all();
  return failures == 0 ? 0 : 1;
}
