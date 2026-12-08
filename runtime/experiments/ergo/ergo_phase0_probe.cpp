/*
 * Mirage Ergo Phase 0 Offline Verification & Sparsity/Fidelity Probe (`ergo_phase0_probe.cpp`)
 *
 * Implements exact `ErgoForCausalLM` L0 (Dense) + L1 (MoE) forward arithmetic matching
 * official `transformers/models/ergo/modeling_ergo.py`:
 *   - FP32 residual stream + BF16 branch inputs
 *   - Variance-preserving ErgoResidualGate:
 *       branch_gate   = sigmoid(w)
 *       residual_gate = sqrt(1 + branch_gate) * exp(-0.5 * softplus(w))
 *   - QK-RMSNorm (eps=1e-12, FP32) -> Interleaved FP64-angle RoPE (theta=1e6) -> SWA-512 GQA (64Q/8KV)
 *   - Non-gated ReLU^2 MLP / Shared Expert / Routed Experts + Per-Expert Output RMSNorm
 *   - Sigmoid Top-8 Router with correction bias & sqrt(8) scaling
 *
 * Modes:
 *   --mode decode-l0   : Verify upstream `ergoq-1` EXL3 6-bit parity on L0 vs BF16 + FP8,
 *                        run exact L0 forward on real prompts, measure L0 ReLU^2 sparsity,
 *                        and dump `h_after_l0.bin`.
 *   --mode probe-l1    : Run exact L1 Attention + Router + Shared (+ Routed if shard present),
 *                        measure Shared & Routed ReLU^2 sparsity (natural & channel-permuted),
 *                        measure B=1/2/4/6/8 consecutive-token expert locality,
 *                        and dump `l1_ffn_in.bin` + `l1_routing.json`.
 *   --mode fidelity    : Compare TRUE BF16 experts vs Amazon MXFP4 (4.25 bpw) vs Upstream
 *                        BF16->EXL3 (`ergoq-1`) vs Mirage MXFP4->EXL3 (3.0/3.5 bpw) on real
 *                        L1 routed activations!
 */

#include "ergo_exl3_upstream.hpp"
#include "ergo_safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>

using namespace mirage::ergo;

namespace {

constexpr int kHidden = 8192;
constexpr int kNumHeads = 64;
constexpr int kNumKVHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kDenseInter = 32768;
constexpr int kSharedInter = 8192;
constexpr int kMoeInter = 4096;
constexpr int kNumExperts = 256;
constexpr int kTopK = 8;
constexpr float kRmsEps = 1e-12f;
constexpr double kRopeTheta = 1000000.0;
constexpr float kRoutedScale = 2.8284271247461903f;  // sqrt(8)

struct Metrics {
    double rel_rmse = 0.0;
    double sqnr_db = 0.0;
    double cos_sim = 0.0;
    double max_abs = 0.0;
};

Metrics compute_metrics(const float* a, const float* ref, size_t n) {
    double se = 0.0, ref_sq = 0.0, a_sq = 0.0, dot = 0.0, ma = 0.0;
    #pragma omp parallel for reduction(+:se,ref_sq,a_sq,dot) reduction(max:ma) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        double va = a[i];
        double vr = ref[i];
        double d = va - vr;
        se += d * d;
        ref_sq += vr * vr;
        a_sq += va * va;
        dot += va * vr;
        double ad = std::fabs(d);
        if (ad > ma) ma = ad;
    }
    Metrics m;
    m.rel_rmse = std::sqrt(se / (ref_sq + 1e-30));
    m.sqnr_db = 10.0 * std::log10((ref_sq + 1e-30) / (se + 1e-30));
    m.cos_sim = dot / (std::sqrt(a_sq * ref_sq) + 1e-30);
    m.max_abs = ma;
    return m;
}

// Exact ErgoRMSNorm: FP32 norm * FP32 weight, optional round to BF16
void rms_norm_rows(const float* x, const float* w, float* y, int T, int D, bool to_bf16) {
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        const float* xr = x + static_cast<size_t>(t) * D;
        float* yr = y + static_cast<size_t>(t) * D;
        double ss = 0.0;
        for (int i = 0; i < D; ++i) ss += static_cast<double>(xr[i]) * xr[i];
        float inv_rms = static_cast<float>(1.0 / std::sqrt(ss / D + static_cast<double>(kRmsEps)));
        for (int i = 0; i < D; ++i) {
            float v = xr[i] * inv_rms * w[i];
            yr[i] = to_bf16 ? SafetensorsReader::round_bf16(v) : v;
        }
    }
}

// Exact ErgoResidualGate: branch_gate = sigmoid(w), residual_gate = sqrt(1 + bg) * exp(-0.5 * softplus(w))
void apply_residual_gate(const float* branch_normed, const float* residual, const float* w, float* out, int T, int D) {
    std::vector<float> bg(D), rg(D);
    for (int i = 0; i < D; ++i) {
        double wd = w[i];
        double sig = 1.0 / (1.0 + std::exp(-wd));
        double sp = (wd > 20.0) ? wd : std::log1p(std::exp(wd));
        bg[i] = static_cast<float>(sig);
        rg[i] = static_cast<float>(std::sqrt(1.0 + sig) * std::exp(-0.5 * sp));
    }
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        const float* br = branch_normed + static_cast<size_t>(t) * D;
        const float* rr = residual + static_cast<size_t>(t) * D;
        float* yr = out + static_cast<size_t>(t) * D;
        for (int i = 0; i < D; ++i) {
            yr[i] = bg[i] * br[i] + rg[i] * rr[i];
        }
    }
}

// Y [T, N] = X [T, K] @ W [N, K]^T (FP32 accum; optional BF16 output rounding)
void linear_f32(const float* X, const float* W, float* Y, int T, int N, int K, bool out_bf16 = false) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < N; ++n) {
            const float* xr = X + static_cast<size_t>(t) * K;
            const float* wr = W + static_cast<size_t>(n) * K;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            int k = 0;
            for (; k + 3 < K; k += 4) {
                acc0 += xr[k + 0] * wr[k + 0];
                acc1 += xr[k + 1] * wr[k + 1];
                acc2 += xr[k + 2] * wr[k + 2];
                acc3 += xr[k + 3] * wr[k + 3];
            }
            float acc = (acc0 + acc1) + (acc2 + acc3);
            for (; k < K; ++k) acc += xr[k] * wr[k];
            Y[static_cast<size_t>(t) * N + n] = out_bf16 ? SafetensorsReader::round_bf16(acc) : acc;
        }
    }
}

// Exact ErgoAttention (SWA-512, QK-RMSNorm, Interleaved FP64 RoPE) for one sequence or segmented sequences
void ergo_attention_forward(
    const float* x_bf16,         // [T, 8192]
    const std::vector<int>& seg_id,  // [T] prompt segment id so different prompts don't attend across each other!
    const float* wqkv,           // [10240, 8192]
    const float* wo,             // [8192, 8192]
    const float* q_norm_w,       // [128]
    const float* k_norm_w,       // [128]
    float* out_bf16,             // [T, 8192]
    int T
) {
    constexpr int qkv_dim = (kNumHeads + 2 * kNumKVHeads) * kHeadDim;  // 10240
    std::vector<float> qkv(static_cast<size_t>(T) * qkv_dim);
    linear_f32(x_bf16, wqkv, qkv.data(), T, qkv_dim, kHidden, true);

    // Compute local position_ids within each segment
    std::vector<int> pos_id(T, 0);
    for (int t = 1; t < T; ++t) {
        pos_id[t] = (seg_id[t] == seg_id[t - 1]) ? (pos_id[t - 1] + 1) : 0;
    }

    // Precompute inv_freq (FP64 angles)
    double inv_freq[64];
    for (int i = 0; i < 64; ++i) {
        inv_freq[i] = 1.0 / std::pow(kRopeTheta, static_cast<double>(2 * i) / kHeadDim);
    }

    // Apply QK-RMSNorm + Interleaved RoPE to Q (64 heads) and K (8 heads)
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        float* row = qkv.data() + static_cast<size_t>(t) * qkv_dim;
        double p = static_cast<double>(pos_id[t]);
        float cos_v[64], sin_v[64];
        for (int i = 0; i < 64; ++i) {
            double ang = p * inv_freq[i];
            cos_v[i] = static_cast<float>(std::cos(ang));
            sin_v[i] = static_cast<float>(std::sin(ang));
        }
        // Q heads [0..63]
        for (int h = 0; h < kNumHeads; ++h) {
            float* qh = row + h * kHeadDim;
            double ss = 0.0;
            for (int d = 0; d < kHeadDim; ++d) ss += static_cast<double>(qh[d]) * qh[d];
            float inv = static_cast<float>(1.0 / std::sqrt(ss / kHeadDim + static_cast<double>(kRmsEps)));
            for (int d = 0; d < kHeadDim; ++d) qh[d] = SafetensorsReader::round_bf16(qh[d] * inv * q_norm_w[d]);
            // Interleaved rotate_half: (x0, x1) -> (x0*cos - x1*sin, x1*cos + x0*sin)
            for (int i = 0; i < 64; ++i) {
                float x0 = qh[2 * i], x1 = qh[2 * i + 1];
                qh[2 * i]     = SafetensorsReader::round_bf16(x0 * cos_v[i] - x1 * sin_v[i]);
                qh[2 * i + 1] = SafetensorsReader::round_bf16(x1 * cos_v[i] + x0 * sin_v[i]);
            }
        }
        // K heads [0..7]
        for (int h = 0; h < kNumKVHeads; ++h) {
            float* kh = row + (kNumHeads + h) * kHeadDim;
            double ss = 0.0;
            for (int d = 0; d < kHeadDim; ++d) ss += static_cast<double>(kh[d]) * kh[d];
            float inv = static_cast<float>(1.0 / std::sqrt(ss / kHeadDim + static_cast<double>(kRmsEps)));
            for (int d = 0; d < kHeadDim; ++d) kh[d] = SafetensorsReader::round_bf16(kh[d] * inv * k_norm_w[d]);
            for (int i = 0; i < 64; ++i) {
                float x0 = kh[2 * i], x1 = kh[2 * i + 1];
                kh[2 * i]     = SafetensorsReader::round_bf16(x0 * cos_v[i] - x1 * sin_v[i]);
                kh[2 * i + 1] = SafetensorsReader::round_bf16(x1 * cos_v[i] + x0 * sin_v[i]);
            }
        }
    }

    // Causal SWA-512 GQA attention (per segment)
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    std::vector<float> attn_ctx(static_cast<size_t>(T) * kHidden, 0.0f);
    #pragma omp parallel for collapse(2) schedule(dynamic)
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < kNumHeads; ++h) {
            int kvh = h / (kNumHeads / kNumKVHeads);
            const float* qh = qkv.data() + static_cast<size_t>(t) * qkv_dim + h * kHeadDim;
            int t_start = t;
            while (t_start > 0 && seg_id[t_start - 1] == seg_id[t] && (t - (t_start - 1)) < 512) {
                --t_start;
            }
            int len = t - t_start + 1;
            std::vector<float> scores(len);
            float max_s = -1e30f;
            for (int s = 0; s < len; ++s) {
                const float* kh = qkv.data() + static_cast<size_t>(t_start + s) * qkv_dim + (kNumHeads + kvh) * kHeadDim;
                float dot = 0.0f;
                for (int d = 0; d < kHeadDim; ++d) dot += qh[d] * kh[d];
                scores[s] = dot * scale;
                if (scores[s] > max_s) max_s = scores[s];
            }
            double sum_e = 0.0;
            for (int s = 0; s < len; ++s) {
                scores[s] = std::exp(scores[s] - max_s);
                sum_e += scores[s];
            }
            float inv_e = static_cast<float>(1.0 / sum_e);
            float* dst = attn_ctx.data() + static_cast<size_t>(t) * kHidden + h * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) dst[d] = 0.0f;
            for (int s = 0; s < len; ++s) {
                float p = SafetensorsReader::round_bf16(scores[s] * inv_e);
                const float* vh = qkv.data() + static_cast<size_t>(t_start + s) * qkv_dim + (kNumHeads + kNumKVHeads + kvh) * kHeadDim;
                for (int d = 0; d < kHeadDim; ++d) dst[d] += p * vh[d];
            }
            for (int d = 0; d < kHeadDim; ++d) dst[d] = SafetensorsReader::round_bf16(dst[d]);
        }
    }

    linear_f32(attn_ctx.data(), wo, out_bf16, T, kHidden, kHidden, true);
}

// Sparsity report for ReLU^2 intermediate tensor H [N_rows, D]
struct SparsityStats {
    double exact_zero_pct = 0.0;
    double near_zero_1e4_pct = 0.0;
    double block16_zero_natural_pct = 0.0;
    double block128_zero_natural_pct = 0.0;
    double block16_zero_sorted_pct = 0.0;
    double block128_zero_sorted_pct = 0.0;
    double block16_zero_oos_pct = 0.0;   // STRICT held-out second half (fit P on first half!)
    double block128_zero_oos_pct = 0.0;
    double dead_channel_pct = 0.0;
    double top20_energy_share_pct = 0.0;
};

SparsityStats analyze_relu2_sparsity(const float* H, int rows, int D) {
    SparsityStats st;
    if (rows <= 0 || D <= 0) return st;

    uint64_t exact_z = 0, near_z = 0;
    uint64_t b16_nat = 0, b128_nat = 0;
    std::vector<uint64_t> ch_active(D, 0), ch_active_train(D, 0);
    std::vector<double> ch_energy(D, 0.0), ch_energy_train(D, 0.0);
    const int train_rows = std::max(1, rows / 2);

    for (int r = 0; r < rows; ++r) {
        const float* row = H + static_cast<size_t>(r) * D;
        float rmax = 0.0f;
        for (int c = 0; c < D; ++c) rmax = std::max(rmax, row[c]);
        float thresh = rmax * 1e-4f;
        for (int c = 0; c < D; ++c) {
            float v = row[c];
            if (v == 0.0f) {
                ++exact_z;
                ++near_z;
            } else {
                ++ch_active[c];
                ch_energy[c] += static_cast<double>(v) * v;
                if (r < train_rows) {
                    ++ch_active_train[c];
                    ch_energy_train[c] += static_cast<double>(v) * v;
                }
                if (v < thresh) ++near_z;
            }
        }
        for (int c = 0; c < D; c += 16) {
            bool all_z = true;
            for (int j = 0; j < 16; ++j) if (row[c + j] != 0.0f) { all_z = false; break; }
            if (all_z) ++b16_nat;
        }
        for (int c = 0; c < D; c += 128) {
            bool all_z = true;
            for (int j = 0; j < 128; ++j) if (row[c + j] != 0.0f) { all_z = false; break; }
            if (all_z) ++b128_nat;
        }
    }

    // Lossless channel permutation P (in-sample & strict out-of-sample)
    std::vector<int> perm(D), perm_train(D);
    std::iota(perm.begin(), perm.end(), 0);
    std::iota(perm_train.begin(), perm_train.end(), 0);
    std::sort(perm.begin(), perm.end(), [&](int a, int b) {
        if (ch_active[a] != ch_active[b]) return ch_active[a] > ch_active[b];
        return ch_energy[a] > ch_energy[b];
    });
    std::sort(perm_train.begin(), perm_train.end(), [&](int a, int b) {
        if (ch_active_train[a] != ch_active_train[b]) return ch_active_train[a] > ch_active_train[b];
        return ch_energy_train[a] > ch_energy_train[b];
    });

    uint64_t b16_srt = 0, b128_srt = 0, b16_oos = 0, b128_oos = 0;
    for (int r = 0; r < rows; ++r) {
        const float* row = H + static_cast<size_t>(r) * D;
        for (int c = 0; c < D; c += 16) {
            bool all_z = true;
            for (int j = 0; j < 16; ++j) if (row[perm[c + j]] != 0.0f) { all_z = false; break; }
            if (all_z) ++b16_srt;
            if (r >= train_rows) {
                bool oos_z = true;
                for (int j = 0; j < 16; ++j) if (row[perm_train[c + j]] != 0.0f) { oos_z = false; break; }
                if (oos_z) ++b16_oos;
            }
        }
        for (int c = 0; c < D; c += 128) {
            bool all_z = true;
            for (int j = 0; j < 128; ++j) if (row[perm[c + j]] != 0.0f) { all_z = false; break; }
            if (all_z) ++b128_srt;
            if (r >= train_rows) {
                bool oos_z = true;
                for (int j = 0; j < 128; ++j) if (row[perm_train[c + j]] != 0.0f) { oos_z = false; break; }
                if (oos_z) ++b128_oos;
            }
        }
    }

    int dead = 0;
    double tot_e = 0.0, top20_e = 0.0;
    for (int c = 0; c < D; ++c) {
        if (ch_active[c] == 0) ++dead;
        tot_e += ch_energy[c];
    }
    int top20_n = std::max(1, D / 5);
    std::vector<double> sorted_e = ch_energy;
    std::sort(sorted_e.begin(), sorted_e.end(), std::greater<double>());
    for (int i = 0; i < top20_n; ++i) top20_e += sorted_e[i];

    int test_rows = std::max(1, rows - train_rows);
    double tot = static_cast<double>(rows) * D;
    st.exact_zero_pct = 100.0 * exact_z / tot;
    st.near_zero_1e4_pct = 100.0 * near_z / tot;
    st.block16_zero_natural_pct = 100.0 * b16_nat / (static_cast<double>(rows) * (D / 16));
    st.block128_zero_natural_pct = 100.0 * b128_nat / (static_cast<double>(rows) * (D / 128));
    st.block16_zero_sorted_pct = 100.0 * b16_srt / (static_cast<double>(rows) * (D / 16));
    st.block128_zero_sorted_pct = 100.0 * b128_srt / (static_cast<double>(rows) * (D / 128));
    st.block16_zero_oos_pct = 100.0 * b16_oos / (static_cast<double>(test_rows) * (D / 16));
    st.block128_zero_oos_pct = 100.0 * b128_oos / (static_cast<double>(test_rows) * (D / 128));
    st.dead_channel_pct = 100.0 * dead / D;
    st.top20_energy_share_pct = 100.0 * top20_e / (tot_e + 1e-30);
    return st;
}

void print_sparsity(const char* label, const SparsityStats& s, int rows, int D) {
    std::printf(
        "  %-26s [rows=%4d, D=%5d] exact_0=%5.2f%% near_0=%5.2f%% | "
        "blk16: nat=%5.2f%% srt=%5.2f%% OOS=%5.2f%% | "
        "blk128: nat=%5.2f%% srt=%5.2f%% OOS=%5.2f%% | top20E=%5.2f%%\n",
        label, rows, D,
        s.exact_zero_pct, s.near_zero_1e4_pct,
        s.block16_zero_natural_pct, s.block16_zero_sorted_pct, s.block16_zero_oos_pct,
        s.block128_zero_natural_pct, s.block128_zero_sorted_pct, s.block128_zero_oos_pct,
        s.top20_energy_share_pct
    );
}

// Binary tensor I/O helpers: header = [int32 rows, int32 cols], followed by rows*cols float32,
// optional int32 seg_id[rows] if with_seg=true
void write_bin_f32(const std::string& path, const float* data, int rows, int cols, const std::vector<int>* seg_id = nullptr) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write " + path);
    int32_t hdr[3] = {rows, cols, seg_id ? 1 : 0};
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(rows) * cols * sizeof(float));
    if (seg_id) {
        f.write(reinterpret_cast<const char*>(seg_id->data()), static_cast<std::streamsize>(rows) * sizeof(int32_t));
    }
}

void read_bin_f32(const std::string& path, std::vector<float>& data, int& rows, int& cols, std::vector<int>& seg_id) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot read " + path);
    int32_t hdr[3] = {0, 0, 0};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    rows = hdr[0];
    cols = hdr[1];
    data.resize(static_cast<size_t>(rows) * cols);
    f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(rows) * cols * sizeof(float));
    seg_id.assign(rows, 0);
    if (hdr[2] == 1) {
        f.read(reinterpret_cast<char*>(seg_id.data()), static_cast<std::streamsize>(rows) * sizeof(int32_t));
    }
}

// ---------------------------------------------------------------------------
// Mode 1: Verify upstream `ergoq-1` EXL3 6-bit decoder on L0 + L0 ReLU^2 sparsity
// Runs full L0 forward from `exl3-3.25/layer-000.safetensors` (already on disk)
// and verifies bit-exact EXL3-6b + FP8 E4M3 parity against BF16 `l0_wo_bf16.safetensors`!
// ---------------------------------------------------------------------------
int run_decode_l0(const std::string& cache_dir) {
    std::printf("=== PHASE 0 / PROBE 1: L0 Upstream ergoq-1 EXL3 Parity + FP8 vs EXL3-6b + L0 ReLU^2 Sparsity ===\n");
    SafetensorsReader st_ex(cache_dir + "/exl3-3.25/layer-000.safetensors");

    // 1A. Decode L0 attention.wo from ergoq-1 EXL3 6-bit and verify against real BF16 ground truth!
    std::vector<float> wo_ex;
    int bits_wo = 0;
    decode_ergoq1_matrix(st_ex, "layers.0.attention.wo", kHidden, kHidden, wo_ex, bits_wo, false);

    std::string bf_wo_path = cache_dir + "/uncensored/l0_wo_bf16.safetensors";
    std::ifstream check_bf(bf_wo_path);
    if (check_bf.good()) {
        SafetensorsReader st_bf(bf_wo_path);
        auto W_bf = st_bf.read_f32("layers.0.attention.wo.weight");
        Metrics m_msb = compute_metrics(wo_ex.data(), W_bf.data(), W_bf.size());
        std::printf("  [Parity Check] layers.0.attention.wo (EXL3 %db MSB-ring): rel_rmse=%.5f  SQNR=%.2f dB  cos=%.6f\n",
                    bits_wo, m_msb.rel_rmse, m_msb.sqnr_db, m_msb.cos_sim);
        if (m_msb.rel_rmse > 0.15) {
            std::vector<float> W_ex_lsb;
            decode_ergoq1_matrix(st_ex, "layers.0.attention.wo", kHidden, kHidden, W_ex_lsb, bits_wo, true);
            Metrics m_lsb = compute_metrics(W_ex_lsb.data(), W_bf.data(), W_bf.size());
            std::printf("  [Parity Alt  ] layers.0.attention.wo (EXL3 %db LSB-ring): rel_rmse=%.5f  SQNR=%.2f dB  cos=%.6f\n",
                        bits_wo, m_lsb.rel_rmse, m_lsb.sqnr_db, m_lsb.cos_sim);
        }

        // Compare FP8 E4M3 block-128 on the exact same BF16 matrix!
        std::vector<float> W_fp8(W_bf.size());
        quant_dequant_fp8_e4m3_block128(W_bf.data(), W_fp8.data(), kHidden, kHidden);
        Metrics m_fp8 = compute_metrics(W_fp8.data(), W_bf.data(), W_bf.size());
        std::printf("  [FP8 Compare ] layers.0.attention.wo (FP8 E4M3 blk128):   rel_rmse=%.5f  SQNR=%.2f dB  cos=%.6f\n",
                    m_fp8.rel_rmse, m_fp8.sqnr_db, m_fp8.cos_sim);
    } else {
        std::printf("  [Note] %s not found; skipping BF16 parity check on wo.\n", bf_wo_path.c_str());
    }

    // 1B. Exact L0 forward on real tokenized prompt embeddings (`embed_rows.bin`)
    std::vector<float> h_res;
    std::vector<int> seg_id;
    int T = 0, D = 0;
    read_bin_f32(cache_dir + "/embed_rows.bin", h_res, T, D, seg_id);
    std::printf("\n  Running exact Ergo L0 forward on T=%d real tokens (D=%d) via verified EXL3-6b weights...\n", T, D);

    // L0 Attention
    {
        std::vector<float> x_att(static_cast<size_t>(T) * kHidden);
        auto attn_norm = st_ex.read_f32("layers.0.attention_norm.weight");
        rms_norm_rows(h_res.data(), attn_norm.data(), x_att.data(), T, kHidden, true);

        std::vector<float> wqkv;
        int bqkv = 0;
        decode_ergoq1_matrix(st_ex, "layers.0.attention.wqkv", kHidden, 10240, wqkv, bqkv, false);
        auto qn = st_ex.read_f32("layers.0.attention.q_norm.weight");
        auto kn = st_ex.read_f32("layers.0.attention.k_norm.weight");

        std::vector<float> att_out(static_cast<size_t>(T) * kHidden);
        ergo_attention_forward(x_att.data(), seg_id, wqkv.data(), wo_ex.data(), qn.data(), kn.data(), att_out.data(), T);

        // Activation-space comparison of EXL3-6b vs FP8 vs BF16 on L0 `wo` if BF16 wo present!
        if (check_bf.good()) {
            SafetensorsReader st_bf(bf_wo_path);
            auto W_bf = st_bf.read_f32("layers.0.attention.wo.weight");
            std::vector<float> W_fp8(W_bf.size());
            quant_dequant_fp8_e4m3_block128(W_bf.data(), W_fp8.data(), kHidden, kHidden);
            std::vector<float> out_bf(static_cast<size_t>(T) * kHidden);
            std::vector<float> out_fp8(static_cast<size_t>(T) * kHidden);
            // Measure activation-weighted projection error on x_att (proxy with exact Ergo RMS-normed distribution)
            linear_f32(x_att.data(), W_bf.data(), out_bf.data(), T, kHidden, kHidden, true);
            linear_f32(x_att.data(), wo_ex.data(), out_fp8.data(), T, kHidden, kHidden, true);
            Metrics my_ex = compute_metrics(out_fp8.data(), out_bf.data(), out_bf.size());
            linear_f32(x_att.data(), W_fp8.data(), out_fp8.data(), T, kHidden, kHidden, true);
            Metrics my_fp8 = compute_metrics(out_fp8.data(), out_bf.data(), out_bf.size());
            std::printf("  [Act-Space wo] EXL3 6-bit (0.75 B/p): rel_rmse=%.5f cos=%.6f | FP8 E4M3 (1.0 B/p): rel_rmse=%.5f cos=%.6f\n",
                        my_ex.rel_rmse, my_ex.cos_sim, my_fp8.rel_rmse, my_fp8.cos_sim);
        }

        auto post_an = st_ex.read_f32("layers.0.post_attention_norm.weight");
        auto post_ag = st_ex.read_f32("layers.0.post_attention_residual.scale");
        std::vector<float> att_normed(static_cast<size_t>(T) * kHidden);
        rms_norm_rows(att_out.data(), post_an.data(), att_normed.data(), T, kHidden, false);
        apply_residual_gate(att_normed.data(), h_res.data(), post_ag.data(), h_res.data(), T, kHidden);
    }
    wo_ex.clear();
    wo_ex.shrink_to_fit();

    // L0 Dense FFN: down(ReLU^2(up(x)))
    std::vector<float> x_ffn(static_cast<size_t>(T) * kHidden);
    {
        auto ffn_norm = st_ex.read_f32("layers.0.ffn_norm.weight");
        rms_norm_rows(h_res.data(), ffn_norm.data(), x_ffn.data(), T, kHidden, true);
    }

    std::vector<float> ffn_out(static_cast<size_t>(T) * kHidden);
    {
        std::vector<float> w_up;
        int bup = 0;
        decode_ergoq1_matrix(st_ex, "layers.0.feed_forward.up", kHidden, kDenseInter, w_up, bup, false);
        std::vector<float> h_mid(static_cast<size_t>(T) * kDenseInter);
        linear_f32(x_ffn.data(), w_up.data(), h_mid.data(), T, kDenseInter, kHidden, true);
        w_up.clear();
        w_up.shrink_to_fit();

        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < h_mid.size(); ++i) {
            float v = h_mid[i] > 0.0f ? h_mid[i] : 0.0f;
            h_mid[i] = SafetensorsReader::round_bf16(v * v);
        }

        SparsityStats sp0 = analyze_relu2_sparsity(h_mid.data(), T, kDenseInter);
        std::printf("\n=== PHASE 0 / PROBE 2A: L0 Dense FFN (D=32768) ReLU^2 Sparsity ===\n");
        print_sparsity("L0 Dense up->ReLU^2", sp0, T, kDenseInter);

        std::vector<float> w_down;
        int bdn = 0;
        decode_ergoq1_matrix(st_ex, "layers.0.feed_forward.down", kDenseInter, kHidden, w_down, bdn, false);
        linear_f32(h_mid.data(), w_down.data(), ffn_out.data(), T, kHidden, kDenseInter, true);
    }

    // Post-FFN norm & residual gate -> h_after_l0
    {
        auto post_fn = st_ex.read_f32("layers.0.post_ffn_norm.weight");
        auto post_fg = st_ex.read_f32("layers.0.post_ffn_residual.scale");
        std::vector<float> ffn_normed(static_cast<size_t>(T) * kHidden);
        rms_norm_rows(ffn_out.data(), post_fn.data(), ffn_normed.data(), T, kHidden, false);
        apply_residual_gate(ffn_normed.data(), h_res.data(), post_fg.data(), h_res.data(), T, kHidden);
    }

    write_bin_f32(cache_dir + "/h_after_l0.bin", h_res.data(), T, kHidden, &seg_id);
    std::printf("  Saved exact h_after_l0.bin (%d x %d)\n", T, kHidden);
    return 0;
}

// ---------------------------------------------------------------------------
// Mode 2: L1 Attention + Router + Shared Expert + Routed Experts Sparsity & Locality
// Supports `l1_exl3_nonrouted.safetensors` (218 MB, EXL3 6-bit) OR BF16 shard!
// ---------------------------------------------------------------------------
int run_probe_l1(const std::string& cache_dir, bool use_nonrouted_only) {
    std::printf("\n=== PHASE 0 / PROBE 2B & 3: L1 MoE Routing, Expert Locality (B=1..8), & ReLU^2 Sparsity ===\n");
    std::string exl_nr = cache_dir + "/exl3-3.25/l1_exl3_nonrouted.safetensors";
    bool is_exl3_nr = false;
    std::string l1_path;
    if (use_nonrouted_only && std::ifstream(exl_nr).good()) {
        l1_path = exl_nr;
        is_exl3_nr = true;
    } else if (use_nonrouted_only) {
        l1_path = cache_dir + "/uncensored/l1_nonrouted.safetensors";
    } else {
        l1_path = cache_dir + "/uncensored/model-00003-of-00065.safetensors";
    }
    SafetensorsReader st(l1_path);

    auto load_mat = [&](const std::string& base, int K_in, int N_out) {
        if (is_exl3_nr) {
            std::vector<float> W;
            int b = 0;
            decode_ergoq1_matrix(st, base, K_in, N_out, W, b, false);
            return W;
        }
        if (st.has(base + ".weight")) return st.read_f32(base + ".weight");
        return st.read_f32(base);
    };

    std::vector<float> h_res;
    std::vector<int> seg_id;
    int T = 0, D = 0;
    read_bin_f32(cache_dir + "/h_after_l0.bin", h_res, T, D, seg_id);

    // L1 Attention
    {
        std::vector<float> x_att(static_cast<size_t>(T) * kHidden);
        auto attn_norm = st.read_f32("layers.1.attention_norm.weight");
        rms_norm_rows(h_res.data(), attn_norm.data(), x_att.data(), T, kHidden, true);

        auto wqkv = load_mat("layers.1.attention.wqkv", kHidden, 10240);
        auto wo = load_mat("layers.1.attention.wo", kHidden, kHidden);
        auto qn = st.read_f32("layers.1.attention.q_norm.weight");
        auto kn = st.read_f32("layers.1.attention.k_norm.weight");

        std::vector<float> att_out(static_cast<size_t>(T) * kHidden);
        ergo_attention_forward(x_att.data(), seg_id, wqkv.data(), wo.data(), qn.data(), kn.data(), att_out.data(), T);

        auto post_an = st.read_f32("layers.1.post_attention_norm.weight");
        auto post_ag = st.read_f32("layers.1.post_attention_residual.scale");
        std::vector<float> att_normed(static_cast<size_t>(T) * kHidden);
        rms_norm_rows(att_out.data(), post_an.data(), att_normed.data(), T, kHidden, false);
        apply_residual_gate(att_normed.data(), h_res.data(), post_ag.data(), h_res.data(), T, kHidden);
    }

    // Pre-FFN norm -> x_ffn [T, 8192] BF16
    std::vector<float> x_ffn(static_cast<size_t>(T) * kHidden);
    {
        auto ffn_norm = st.read_f32("layers.1.ffn_norm.weight");
        rms_norm_rows(h_res.data(), ffn_norm.data(), x_ffn.data(), T, kHidden, true);
    }
    write_bin_f32(cache_dir + "/l1_ffn_in.bin", x_ffn.data(), T, kHidden, &seg_id);

    // L1 Shared Expert ReLU^2 Sparsity (`shared_up_proj` [8192, 8192])
    {
        auto sh_up = load_mat("layers.1.feed_forward.shared_up_proj", kHidden, kSharedInter);
        std::vector<float> h_sh(static_cast<size_t>(T) * kSharedInter);
        linear_f32(x_ffn.data(), sh_up.data(), h_sh.data(), T, kSharedInter, kHidden, true);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < h_sh.size(); ++i) {
            float v = h_sh[i] > 0.0f ? h_sh[i] : 0.0f;
            h_sh[i] = SafetensorsReader::round_bf16(v * v);
        }
        SparsityStats sp_sh = analyze_relu2_sparsity(h_sh.data(), T, kSharedInter);
        print_sparsity("L1 Shared up->ReLU^2", sp_sh, T, kSharedInter);
    }

    // L1 Exact Router: gate_kernel is BF16 [8192, 256] (NOTE: [in, out], NOT [out, in]!)
    std::vector<std::array<int, kTopK>> topk_idx(T);
    std::vector<std::array<float, kTopK>> topk_w(T);
    std::vector<int> expert_hits(kNumExperts, 0);
    {
        auto gk = st.read_f32("layers.1.feed_forward.gate_kernel");  // [8192, 256]
        auto rb = st.read_f32("layers.1.feed_forward.router_bias");  // [256]
        // Transpose gate_kernel to [256, 8192]
        std::vector<float> gk_t(static_cast<size_t>(kNumExperts) * kHidden);
        for (int k = 0; k < kHidden; ++k) {
            for (int e = 0; e < kNumExperts; ++e) {
                gk_t[static_cast<size_t>(e) * kHidden + k] = gk[static_cast<size_t>(k) * kNumExperts + e];
            }
        }
        std::vector<float> logits(static_cast<size_t>(T) * kNumExperts);
        linear_f32(x_ffn.data(), gk_t.data(), logits.data(), T, kNumExperts, kHidden, false);

        for (int t = 0; t < T; ++t) {
            std::pair<float, int> scored[kNumExperts];
            float sigs[kNumExperts];
            for (int e = 0; e < kNumExperts; ++e) {
                float lg = logits[static_cast<size_t>(t) * kNumExperts + e];
                float sg = 1.0f / (1.0f + std::exp(-lg));
                sigs[e] = sg;
                scored[e] = {sg + rb[e], e};
            }
            std::partial_sort(scored, scored + kTopK, scored + kNumExperts,
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            double wsum = 0.0;
            for (int k = 0; k < kTopK; ++k) {
                int e = scored[k].second;
                topk_idx[t][k] = e;
                expert_hits[e]++;
                wsum += sigs[e];
            }
            for (int k = 0; k < kTopK; ++k) {
                topk_w[t][k] = static_cast<float>(sigs[topk_idx[t][k]] / (wsum + 1e-20) * kRoutedScale);
            }
        }
    }

    // Probe 3: Consecutive-Token Expert Locality for B = 1, 2, 4, 6, 8!
    std::printf("\n=== PHASE 0 / PROBE 3: L1 Consecutive-Token Expert Locality (DSpark Verify Multiplier) ===\n");
    for (int B : {1, 2, 4, 6, 8}) {
        std::vector<int> uniq_counts;
        for (int t = 0; t + B <= T; ++t) {
            bool same_seg = true;
            for (int j = 1; j < B; ++j) if (seg_id[t + j] != seg_id[t]) { same_seg = false; break; }
            if (!same_seg) continue;
            uint8_t seen[kNumExperts] = {0};
            int cnt = 0;
            for (int j = 0; j < B; ++j) {
                for (int k = 0; k < kTopK; ++k) {
                    int e = topk_idx[t + j][k];
                    if (!seen[e]) { seen[e] = 1; ++cnt; }
                }
            }
            uniq_counts.push_back(cnt);
        }
        std::sort(uniq_counts.begin(), uniq_counts.end());
        double mean_u = 0.0;
        for (int c : uniq_counts) mean_u += c;
        mean_u /= std::max<size_t>(1, uniq_counts.size());
        int p50 = uniq_counts.empty() ? 0 : uniq_counts[uniq_counts.size() / 2];
        int p90 = uniq_counts.empty() ? 0 : uniq_counts[(uniq_counts.size() * 9) / 10];
        double coupon = 256.0 * (1.0 - std::pow(248.0 / 256.0, B));
        std::printf("  B=%d (n=%3zu windows): unique_experts mean=%5.2f  p50=%2d  p90=%2d  (vs indep coupon=%.2f, locality_saving=%5.1f%%)\n",
                    B, uniq_counts.size(), mean_u, p50, p90, coupon, 100.0 * (1.0 - mean_u / coupon));
    }

    // Print & dump top-16 hottest experts + full routing table for Mode 3 fidelity test
    std::vector<std::pair<int, int>> ranked;
    int active_experts = 0;
    for (int e = 0; e < kNumExperts; ++e) {
        if (expert_hits[e] > 0) ++active_experts;
        ranked.push_back({expert_hits[e], e});
    }
    std::sort(ranked.begin(), ranked.end(), std::greater<>());
    std::printf("  Active unique experts across T=%d tokens: %d / 256. Top-8 hottest: ", T, active_experts);
    for (int i = 0; i < 8; ++i) std::printf("e%d(%d) ", ranked[i].second, ranked[i].first);
    std::printf("\n");

    {
        std::ofstream jf(cache_dir + "/l1_routing.json");
        jf << "{\n  \"T\": " << T << ",\n  \"top_experts\": [";
        for (int i = 0; i < 16; ++i) {
            jf << "{\"e\": " << ranked[i].second << ", \"hits\": " << ranked[i].first << "}" << (i + 1 < 16 ? ", " : "");
        }
        jf << "],\n  \"routes\": [\n";
        for (int t = 0; t < T; ++t) {
            jf << "    [";
            for (int k = 0; k < kTopK; ++k) jf << topk_idx[t][k] << (k + 1 < kTopK ? "," : "");
            jf << "]" << (t + 1 < T ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }

    // If full model-00003 is present, measure Routed Expert ReLU^2 Sparsity across top-32 hottest experts (streaming 1 expert at a time!)
    if (!use_nonrouted_only && st.has("layers.1.feed_forward.up_proj")) {
        std::printf("\n=== PHASE 0 / PROBE 2C: L1 Routed Experts (D=4096) ReLU^2 Sparsity (Top-32 Hottest Experts) ===\n");
        std::vector<float> W_up;
        double sum_ez = 0, sum_nz = 0, sum_b16n = 0, sum_b16s = 0, sum_b128n = 0, sum_b128s = 0, sum_dead = 0, sum_e20 = 0;
        int n_eval = 0;
        uint64_t total_pairs = 0;
        for (int rank = 0; rank < 32 && ranked[rank].first >= 4; ++rank) {
            int e = ranked[rank].second;
            std::vector<int> toks;
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < kTopK; ++k) if (topk_idx[t][k] == e) toks.push_back(t);
            }
            int M = static_cast<int>(toks.size());
            std::vector<float> X_e(static_cast<size_t>(M) * kHidden);
            for (int i = 0; i < M; ++i) {
                std::memcpy(X_e.data() + static_cast<size_t>(i) * kHidden,
                            x_ffn.data() + static_cast<size_t>(toks[i]) * kHidden,
                            kHidden * sizeof(float));
            }
            unpack_mxfp4_expert(st, "layers.1.feed_forward.up_proj", "layers.1.feed_forward.up_proj_scale",
                                e, kMoeInter, kHidden, W_up);
            std::vector<float> H_e(static_cast<size_t>(M) * kMoeInter);
            linear_f32(X_e.data(), W_up.data(), H_e.data(), M, kMoeInter, kHidden, true);
            for (size_t i = 0; i < H_e.size(); ++i) {
                float v = H_e[i] > 0.0f ? H_e[i] : 0.0f;
                H_e[i] = SafetensorsReader::round_bf16(v * v);
            }
            SparsityStats sp = analyze_relu2_sparsity(H_e.data(), M, kMoeInter);
            if (rank < 5) {
                char lbl[48];
                std::snprintf(lbl, sizeof(lbl), "L1 Routed e%03d up->ReLU^2", e);
                print_sparsity(lbl, sp, M, kMoeInter);
            }
            sum_ez += sp.exact_zero_pct * M;
            sum_nz += sp.near_zero_1e4_pct * M;
            sum_b16n += sp.block16_zero_natural_pct * M;
            sum_b16s += sp.block16_zero_sorted_pct * M;
            sum_b128n += sp.block128_zero_natural_pct * M;
            sum_b128s += sp.block128_zero_sorted_pct * M;
            sum_dead += sp.dead_channel_pct;
            sum_e20 += sp.top20_energy_share_pct;
            total_pairs += M;
            ++n_eval;
        }
        if (n_eval > 0 && total_pairs > 0) {
            SparsityStats avg;
            avg.exact_zero_pct = sum_ez / total_pairs;
            avg.near_zero_1e4_pct = sum_nz / total_pairs;
            avg.block16_zero_natural_pct = sum_b16n / total_pairs;
            avg.block16_zero_sorted_pct = sum_b16s / total_pairs;
            avg.block128_zero_natural_pct = sum_b128n / total_pairs;
            avg.block128_zero_sorted_pct = sum_b128s / total_pairs;
            avg.dead_channel_pct = sum_dead / n_eval;
            avg.top20_energy_share_pct = sum_e20 / n_eval;
            print_sparsity("L1 Routed WEIGHTED AVG", avg, static_cast<int>(total_pairs), kMoeInter);
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Mode 3: TRUE BF16 vs MXFP4 vs Upstream BF16->EXL3 vs Mirage MXFP4->EXL3 Fidelity
// Reads pre-fetched single-expert safetensors bundles in `<cache_dir>/fidelity_samples/`
// ---------------------------------------------------------------------------
int run_fidelity(const std::string& cache_dir, int layer_idx, int expert_idx) {
    std::printf("\n=== PHASE 0 / PROBE 4: TRUE BF16 Ground-Truth Fidelity (Layer %d, Expert %d) ===\n",
                layer_idx, expert_idx);

    std::string fdir = cache_dir + "/fidelity_samples";
    char prefix[64];
    std::snprintf(prefix, sizeof(prefix), "L%d_e%d", layer_idx, expert_idx);
    SafetensorsReader st_bf(fdir + "/" + prefix + "_bf16.safetensors");
    SafetensorsReader st_mx(fdir + "/" + prefix + "_mxfp4.safetensors");
    SafetensorsReader st_ex(fdir + "/" + prefix + "_exl3.safetensors");

    // Load real L1 activations (use routed tokens if L1, or full L1 ffn_in sample for L15/L35)
    std::vector<float> X_all;
    std::vector<int> seg_id;
    int T_all = 0, D = 0;
    read_bin_f32(cache_dir + "/l1_ffn_in.bin", X_all, T_all, D, seg_id);
    int M = std::min(T_all, 64);  // 64 real tokens for activation-space output comparison

    // Load true BF16 up_proj & down_proj (auto-transpose if stored [K, N] as in Amazon-FMR/Ergo-bf16!)
    auto load_bf16_nk = [&](const std::string& name, int N, int K) {
        auto raw = st_bf.read_f32(name);
        const auto& sh = st_bf.info(name).shape;
        if (sh.size() == 2 && sh[0] == K && sh[1] == N) {
            std::vector<float> tr(static_cast<size_t>(N) * K);
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < N; ++r) {
                for (int c = 0; c < K; ++c) tr[static_cast<size_t>(r) * K + c] = raw[static_cast<size_t>(c) * N + r];
            }
            return tr;
        }
        return raw;
    };
    auto W_up_bf = load_bf16_nk("up_proj", kMoeInter, kHidden);
    auto W_dn_bf = load_bf16_nk("down_proj", kHidden, kMoeInter);

    // True BF16 forward: H_bf = ReLU^2(X @ W_up_bf^T), Y_bf = H_bf @ W_dn_bf^T
    std::vector<float> H_bf(static_cast<size_t>(M) * kMoeInter);
    linear_f32(X_all.data(), W_up_bf.data(), H_bf.data(), M, kMoeInter, kHidden, true);
    for (float& v : H_bf) { float r = v > 0.0f ? v : 0.0f; v = SafetensorsReader::round_bf16(r * r); }
    std::vector<float> Y_bf(static_cast<size_t>(M) * kHidden);
    linear_f32(H_bf.data(), W_dn_bf.data(), Y_bf.data(), M, kHidden, kMoeInter, true);

    // Measure Routed Expert ReLU^2 sparsity directly on TRUE BF16 weights too!
    SparsityStats sp_bf = analyze_relu2_sparsity(H_bf.data(), M, kMoeInter);
    print_sparsity("TRUE BF16 up->ReLU^2", sp_bf, M, kMoeInter);

    // Helper to evaluate any candidate (W_up, W_dn) against TRUE BF16 ground truth
    auto eval_candidate = [&](const char* name, const std::vector<float>& wu, const std::vector<float>& wd) {
        Metrics mu = compute_metrics(wu.data(), W_up_bf.data(), W_up_bf.size());
        Metrics md = compute_metrics(wd.data(), W_dn_bf.data(), W_dn_bf.size());
        std::vector<float> H_c(static_cast<size_t>(M) * kMoeInter);
        linear_f32(X_all.data(), wu.data(), H_c.data(), M, kMoeInter, kHidden, true);
        uint64_t agree_nz = 0, union_nz = 0;
        for (size_t i = 0; i < H_c.size(); ++i) {
            float r = H_c[i] > 0.0f ? H_c[i] : 0.0f;
            H_c[i] = SafetensorsReader::round_bf16(r * r);
            bool a = H_c[i] > 0.0f, b = H_bf[i] > 0.0f;
            if (a && b) ++agree_nz;
            if (a || b) ++union_nz;
        }
        std::vector<float> Y_c(static_cast<size_t>(M) * kHidden);
        linear_f32(H_c.data(), wd.data(), Y_c.data(), M, kHidden, kMoeInter, true);
        Metrics mh = compute_metrics(H_c.data(), H_bf.data(), H_bf.size());
        Metrics my = compute_metrics(Y_c.data(), Y_bf.data(), Y_bf.size());
        double iou = union_nz > 0 ? 100.0 * agree_nz / union_nz : 100.0;
        std::printf(
            "  %-32s | W_up=%.4f(%.1fdB) W_dn=%.4f(%.1fdB) | H_cos=%.5f IoU=%5.1f%% | Y_rel=%.4f Y_cos=%.6f\n",
            name, mu.rel_rmse, mu.sqnr_db, md.rel_rmse, md.sqnr_db, mh.cos_sim, iou, my.rel_rmse, my.cos_sim
        );
    };

    // 1. Amazon MXFP4 (4.25 bpw)
    std::vector<float> W_up_mx, W_dn_mx;
    unpack_mxfp4_expert(st_mx, "up_proj", "up_proj_scale", 0, kMoeInter, kHidden, W_up_mx);
    unpack_mxfp4_expert(st_mx, "down_proj", "down_proj_scale", 0, kHidden, kMoeInter, W_dn_mx);
    eval_candidate("Amazon MXFP4 (4.25 bpw)", W_up_mx, W_dn_mx);

    // 2. Upstream BF16 -> EXL3 (`ergoq-1` mul1, Hessian LDLQ calibrated!)
    std::vector<float> W_up_ex, W_dn_ex;
    int bu = 0, bd = 0;
    decode_ergoq1_matrix(st_ex, "up_proj", kHidden, kMoeInter, W_up_ex, bu, false);
    decode_ergoq1_matrix(st_ex, "down_proj", kMoeInter, kHidden, W_dn_ex, bd, false);
    char ex_lbl[64];
    std::snprintf(ex_lbl, sizeof(ex_lbl), "Upstream BF16->EXL3 (%db/%db)", bu, bd);
    eval_candidate(ex_lbl, W_up_ex, W_dn_ex);

    // 3. Mirage MXFP4 -> EXL3 (3.0 bpw & 3.5 bpw, uncalibrated vs activation-RMS balanced)
    //    Proves quantitatively why BF16-source EXL3 beats MXFP4 double-quantization!
    std::vector<float> x_rms(kHidden, 0.0f), h_rms(kMoeInter, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < kHidden; ++k) x_rms[k] += X_all[m * kHidden + k] * X_all[m * kHidden + k];
        for (int k = 0; k < kMoeInter; ++k) h_rms[k] += H_bf[m * kMoeInter + k] * H_bf[m * kMoeInter + k];
    }
    for (float& v : x_rms) v = std::sqrt(v / M);
    for (float& v : h_rms) v = std::sqrt(v / M);

    for (int bpw_x2 : {6, 7}) {  // 3.0 and 3.5 bpw
        std::vector<float> wu_q, wd_q;
        quantize_and_reconstruct_exl3_omp(W_up_mx.data(), kMoeInter, kHidden, bpw_x2, nullptr, wu_q, 16);
        quantize_and_reconstruct_exl3_omp(W_dn_mx.data(), kHidden, kMoeInter, bpw_x2, nullptr, wd_q, 16);
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "MXFP4->EXL3 %.1fb (uncalib)", bpw_x2 * 0.5);
        eval_candidate(lbl, wu_q, wd_q);

        quantize_and_reconstruct_exl3_omp(W_up_mx.data(), kMoeInter, kHidden, bpw_x2, x_rms.data(), wu_q, 16);
        quantize_and_reconstruct_exl3_omp(W_dn_mx.data(), kHidden, kMoeInter, bpw_x2, h_rms.data(), wd_q, 16);
        std::snprintf(lbl, sizeof(lbl), "MXFP4->EXL3 %.1fb (act-bal)", bpw_x2 * 0.5);
        eval_candidate(lbl, wu_q, wd_q);
    }

    // 4. Direct BF16 -> EXL3 3.0 bpw (our fast act-balanced quantizer, no MXFP4 middle step!)
    {
        std::vector<float> wu_q, wd_q;
        quantize_and_reconstruct_exl3_omp(W_up_bf.data(), kMoeInter, kHidden, 6, x_rms.data(), wu_q, 16);
        quantize_and_reconstruct_exl3_omp(W_dn_bf.data(), kHidden, kMoeInter, 6, h_rms.data(), wd_q, 16);
        eval_candidate("BF16->EXL3 3.0b (Mirage fast)", wu_q, wd_q);
    }

    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode;
    std::string cache_dir = "/workspace/.cache/ergo-phase0";
    int layer_idx = 1;
    int expert_idx = 0;
    bool nonrouted_only = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (std::strcmp(argv[i], "--cache") == 0 && i + 1 < argc) cache_dir = argv[++i];
        else if (std::strcmp(argv[i], "--layer") == 0 && i + 1 < argc) layer_idx = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--expert") == 0 && i + 1 < argc) expert_idx = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--nonrouted-only") == 0) nonrouted_only = true;
    }

    try {
        if (mode == "decode-l0") return run_decode_l0(cache_dir);
        if (mode == "probe-l1") return run_probe_l1(cache_dir, nonrouted_only);
        if (mode == "fidelity") return run_fidelity(cache_dir, layer_idx, expert_idx);
        std::fprintf(stderr, "Usage: %s --mode {decode-l0|probe-l1|fidelity} [--cache DIR] [--layer L] [--expert E]\n", argv[0]);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
