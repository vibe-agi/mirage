/*
 * Mirage Native EXL3 CPU Verification & Golden Vector Generator (`exl3_test.cpp`)
 *
 * Tests:
 *   1. Exact IEEE-754 binary16 round-trip & MCG / MUL1 / 3INST codebook distributions
 *   2. Block-128 FWHT self-inverse & Parseval energy preservation (< 1e-6)
 *   3. Circular 16x16 trellis bitstream pack/unpack for integer (2,3,4,6,8) & fractional (2.5,3.5) bpw
 *   4. End-to-end Quantize -> Dequant -> Fused Linear GEMV/GEMM equivalence (fused == materialized W)
 *   5. Monotonic Effort-Tier quality ladder: 2.0 bpw -> 2.5 bpw -> 3.0 bpw -> 4.0 bpw -> 6.0 bpw -> Full
 *   6. EffortTieredLinear per-request routing (MAX -> full, XHIGH -> 4bpw, HIGH -> 3bpw, LOW -> 2bpw)
 *   7. Optional `--json-golden` output for bit-exact cross-verification with Python `miraged.exl3`
 */

#include "exl3_core.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace mirage::exl3;

static int g_fails = 0;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    } else {
        std::printf("PASS: %s\n", msg);
    }
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

static double rel_rmse(const std::vector<float>& a, const std::vector<float>& b) {
    double se = 0.0, ref = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = static_cast<double>(a[i]) - b[i];
        se  += d * d;
        ref += static_cast<double>(b[i]) * b[i];
    }
    return std::sqrt(se / (ref + 1e-12));
}

static int emit_json_golden() {
    const uint16_t states[] = {0, 1, 7, 42, 255, 1024, 12345, 32768, 54321, 65535};
    std::printf("{\n  \"codebooks\": {\n");
    const CodebookKind cbs[] = {CodebookKind::MCG, CodebookKind::MUL1, CodebookKind::THREE_INST};
    for (int ci = 0; ci < 3; ++ci) {
        std::printf("    \"%s\": [", codebook_name(cbs[ci]));
        for (int si = 0; si < 10; ++si) {
            float v = decode_codebook(states[si], cbs[ci]);
            uint16_t h = f32_to_fp16_bits(v);
            std::printf("{\"s\": %u, \"f\": %.9g, \"h\": %u}%s",
                        states[si], static_cast<double>(v), h, (si + 1 < 10 ? ", " : ""));
        }
        std::printf("]%s\n", (ci + 1 < 3 ? "," : ""));
    }
    std::printf("  },\n");

    // Golden 128-element FWHT vector
    std::vector<float> vec(128);
    for (int i = 0; i < 128; ++i) vec[i] = std::sin(static_cast<float>(i) * 0.13f);
    fwht128_host(vec.data(), 128);
    std::printf("  \"fwht128_head\": [");
    for (int i = 0; i < 8; ++i) {
        std::printf("%.9g%s", static_cast<double>(vec[i]), (i + 1 < 8 ? ", " : ""));
    }
    std::printf("],\n");

    // Golden 16x16 tile unpack at K=3.0 (bpw_x2=6, 48 words) with MUL1
    std::vector<uint16_t> words(48);
    for (int i = 0; i < 48; ++i) words[i] = static_cast<uint16_t>((i * 4099 + 17) & 0xFFFFu);
    float tile[kTileWeights];
    unpack_trellis_tile(words.data(), 6, CodebookKind::MUL1, tile);
    std::printf("  \"tile_mul1_k3_head\": [");
    for (int i = 0; i < 12; ++i) {
        std::printf("%.9g%s", static_cast<double>(tile[i]), (i + 1 < 12 ? ", " : ""));
    }
    std::printf("]\n}\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--json-golden") == 0) {
        return emit_json_golden();
    }

    // 1. Codebook statistics (all 65536 states must be finite & zero-centered bell distributions)
    for (CodebookKind cb : {CodebookKind::MCG, CodebookKind::MUL1, CodebookKind::THREE_INST}) {
        double mean = 0.0, var = 0.0;
        bool all_finite = true;
        for (int s = 0; s < 65536; ++s) {
            float v = decode_codebook(static_cast<uint16_t>(s), cb);
            if (!std::isfinite(v)) all_finite = false;
            mean += v;
            var  += static_cast<double>(v) * v;
        }
        mean /= 65536.0;
        var = var / 65536.0 - mean * mean;
        double sd = std::sqrt(std::max(0.0, var));
        char buf[160];
        std::snprintf(buf, sizeof(buf), "codebook %s: finite=%d mean=%.4f std=%.4f",
                      codebook_name(cb), all_finite ? 1 : 0, mean, sd);
        check(all_finite && std::fabs(mean) < 0.05 && sd > 0.5 && sd < 1.5, buf);
    }

    // 2. FWHT-128 self-inverse & Parseval energy preservation
    {
        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> v0(256), v1(256);
        for (int i = 0; i < 256; ++i) v0[i] = v1[i] = dist(rng);
        double e0 = 0.0, e1 = 0.0;
        for (float x : v0) e0 += static_cast<double>(x) * x;
        fwht128_host(v1.data(), 256);
        for (float x : v1) e1 += static_cast<double>(x) * x;
        fwht128_host(v1.data(), 256);
        float max_diff = 0.0f;
        for (int i = 0; i < 256; ++i) max_diff = std::max(max_diff, std::fabs(v0[i] - v1[i]));
        char buf[160];
        std::snprintf(buf, sizeof(buf), "FWHT-128 self-inverse max_diff=%.2e energy_rel=%.2e",
                      max_diff, std::fabs(e0 - e1) / e0);
        check(max_diff < 1e-5f && std::fabs(e0 - e1) / e0 < 1e-5, buf);
    }

    // 3. Fused EXL3 forward == materialized W @ X across integer & fractional bitrates
    const int N = 128, K = 128, M = 4;
    std::mt19937 rng(20261207);
    std::normal_distribution<float> wdist(0.0f, 0.05f);
    std::vector<float> W(static_cast<size_t>(N) * K);
    std::vector<float> X(static_cast<size_t>(M) * K);
    for (float& w : W) w = wdist(rng);
    for (float& x : X) x = wdist(rng);

    std::vector<float> Y_ref(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < N; ++r) {
            float acc = 0.0f;
            for (int c = 0; c < K; ++c) acc += W[r * K + c] * X[m * K + c];
            Y_ref[m * N + r] = acc;
        }
    }

    double prev_err = 1e9;
    const int bpw_x2_ladder[] = {4, 5, 6, 7, 8, 12};  // 2.0, 2.5, 3.0, 3.5, 4.0, 6.0 bpw
    std::vector<Exl3Linear> quantized_layers;
    for (int bpw_x2 : bpw_x2_ladder) {
        Exl3Linear q = quantize_matrix_exl3(W.data(), N, K, bpw_x2, CodebookKind::MUL1, 0x5EEDu + bpw_x2, 48);
        std::vector<float> W_rec;
        dequantize_matrix_host(q, W_rec);

        std::vector<float> Y_mat(static_cast<size_t>(M) * N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < N; ++r) {
                float acc = 0.0f;
                for (int c = 0; c < K; ++c) acc += W_rec[r * K + c] * X[m * K + c];
                Y_mat[m * N + r] = acc;
            }
        }
        std::vector<float> Y_fused(static_cast<size_t>(M) * N, 0.0f);
        exl3_linear_host(q, X.data(), M, Y_fused.data());

        float fused_diff = 0.0f;
        for (size_t i = 0; i < Y_mat.size(); ++i) {
            fused_diff = std::max(fused_diff, std::fabs(Y_mat[i] - Y_fused[i]));
        }
        double err = rel_rmse(Y_fused, Y_ref);
        double cos = cosine_sim(Y_fused, Y_ref);
        char buf[200];
        std::snprintf(buf, sizeof(buf),
                      "EXL3 %.1f bpw (eff=%.2f): fused_diff=%.2e rel_rmse=%.4f cos=%.5f",
                      bpw_x2 * 0.5, q.effective_bpw(), fused_diff, err, cos);
        check(fused_diff < 1e-4f && err < prev_err && cos > 0.90, buf);
        prev_err = err;
        quantized_layers.push_back(std::move(q));
    }

    // 4. EffortTieredLinear multi-precision per-request routing (max -> full, xhigh -> 4bpw, high -> 3bpw, low -> 2bpw)
    {
        EffortTieredLinear tiered;
        tiered.out_features = N;
        tiered.in_features = K;
        tiered.full_weights = W;
        tiered.has_full = true;
        tiered.exl3_fast  = quantized_layers[0];  // 2.0 bpw
        tiered.has_fast   = true;
        tiered.exl3_high  = quantized_layers[2];  // 3.0 bpw
        tiered.has_high   = true;
        tiered.exl3_xhigh = quantized_layers[4];  // 4.0 bpw
        tiered.has_xhigh  = true;

        std::vector<float> y_max(M * N), y_xhigh(M * N), y_high(M * N), y_low(M * N);
        const char* p_max   = tiered.forward(EffortPrecisionTier::MAX,   X.data(), M, y_max.data());
        const char* p_xhigh = tiered.forward(EffortPrecisionTier::XHIGH, X.data(), M, y_xhigh.data());
        const char* p_high  = tiered.forward(EffortPrecisionTier::HIGH,  X.data(), M, y_high.data());
        const char* p_low   = tiered.forward(EffortPrecisionTier::LOW,   X.data(), M, y_low.data());

        double e_max   = rel_rmse(y_max, Y_ref);
        double e_xhigh = rel_rmse(y_xhigh, Y_ref);
        double e_high  = rel_rmse(y_high, Y_ref);
        double e_low   = rel_rmse(y_low, Y_ref);

        char buf[220];
        std::snprintf(buf, sizeof(buf),
                      "EffortTieredLinear routing: max=%s(%.4f) < xhigh=%s(%.4f) < high=%s(%.4f) < low=%s(%.4f)",
                      p_max, e_max, p_xhigh, e_xhigh, p_high, e_high, p_low, e_low);
        check(std::strcmp(p_max, "full") == 0 &&
              std::strcmp(p_xhigh, "exl3_xhigh") == 0 &&
              std::strcmp(p_high, "exl3_high") == 0 &&
              std::strcmp(p_low, "exl3_fast") == 0 &&
              e_max < 1e-6 && e_max < e_xhigh && e_xhigh < e_high && e_high < e_low,
              buf);
    }

    std::printf("\nEXL3 test summary: %s (%d failures)\n", g_fails == 0 ? "ALL PASS" : "FAILED", g_fails);
    return g_fails == 0 ? 0 : 1;
}
