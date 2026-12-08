#pragma once
/*
 * Exact Upstream ExLlamaV3 (`ergoq-1` / `mul1` & `mcg`) Decoder + Fast OpenMP EXL3 Quantizer
 *
 * Implements the exact upstream ExLlamaV3 tile format:
 *   - Tensor shapes: trellis I16[K/16, N/16, 16*bits], suh F16[K], svh F16[N], mul1 I32[]
 *   - 16x16 tile permutation (`tensor_core_perm`):
 *       position p = 8*t + j (t in 0..31, j in 0..7) -> (r, c):
 *         r = (t % 4) * 2 + {0, 1, 8, 9}[j % 4]   (along K)
 *         c = (t / 4)     + 8 * (j / 4)           (along N)
 *   - Tail-biting MSB-first bitstream over little-endian uint32 words:
 *       state(p) = bits [(p + 1)*bits - 16, (p + 1)*bits) mod (256*bits)
 *   - `mul1` codebook:
 *       x = (s * 0x83DCD12D) mod 2^32
 *       h = fp16(1024 + byte_sum(x))    (exact fp16 bits 0x6400 + byte_sum(x))
 *       v = hfma(fp16(0x1eee), h, fp16(0xc931))
 *   - Rotated basis:
 *       W[k, n] = suh[k] * (H_K * w_inner * H_N)[k, n] * svh[n]
 *       HF linear weight [N, K] is W^T!
 */

#include "../exl3/exl3_core.cuh"
#include "ergo_safetensors.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace mirage::ergo {

// Precompute the 256-entry MMA fragment permutation (pos p -> (r_k, c_n))
inline const std::array<std::pair<int, int>, 256>& exl3_tensor_core_perm() {
    static const std::array<std::pair<int, int>, 256> perm = []() {
        std::array<std::pair<int, int>, 256> a{};
        constexpr int r_off[4] = {0, 1, 8, 9};
        for (int t = 0; t < 32; ++t) {
            for (int j = 0; j < 8; ++j) {
                int p = 8 * t + j;
                int r = (t % 4) * 2 + r_off[j % 4];
                int c = (t / 4) + 8 * (j / 4);
                a[p] = {r, c};
            }
        }
        return a;
    }();
    return perm;
}

inline const std::array<float, 65536>& mul1_lut() {
    static const std::array<float, 65536> lut = []() {
        std::array<float, 65536> t{};
        for (int s = 0; s < 65536; ++s) {
            t[s] = mirage::exl3::decode_mul1_f32(static_cast<uint16_t>(s));
        }
        return t;
    }();
    return lut;
}

// Read 16-bit window [bit_lo, bit_lo + 16) from an MSB-first circular bitstream of
// `n_u32 = 8 * bits` little-endian uint32 words (`total_bits = 256 * bits`).
// Wait: we support BOTH MSB-first within u32 words AND LSB-first check via template/flag,
// defaulting to exact upstream ExLlamaV3 (MSB-first across the u32 stream, where bit 0 is
// bit 31 of word 0, bit 31 is bit 0 of word 0).
inline uint16_t read_upstream_ring_u16_msb(const uint32_t* words32, int n_u32, int bit_start) {
    const int total_bits = n_u32 * 32;
    int bp = bit_start % total_bits;
    if (bp < 0) bp += total_bits;
    int w0 = bp >> 5;
    int off = bp & 31;  // 0 = MSB (bit 31) of words32[w0]
    if (off <= 16) {
        return static_cast<uint16_t>((words32[w0] >> (16 - off)) & 0xFFFFu);
    }
    int w1 = (w0 + 1 < n_u32) ? (w0 + 1) : 0;
    int hi_bits = 32 - off;         // bits from LSB of w0
    int lo_bits = 16 - hi_bits;     // bits from MSB of w1
    uint32_t hi = words32[w0] & ((1u << hi_bits) - 1u);
    uint32_t lo = words32[w1] >> (32 - lo_bits);
    return static_cast<uint16_t>((hi << lo_bits) | lo);
}

// Alternative LSB-first reader (used ONLY in diagnostic self-check if needed)
inline uint16_t read_upstream_ring_u16_lsb(const uint16_t* words16, int n_u16, int bit_start) {
    const int total_bits = n_u16 * 16;
    int bp = bit_start % total_bits;
    if (bp < 0) bp += total_bits;
    int w0 = bp >> 4;
    int off = bp & 15;
    if (off == 0) return words16[w0];
    int w1 = (w0 + 1 < n_u16) ? (w0 + 1) : 0;
    return static_cast<uint16_t>((words16[w0] >> off) | (words16[w1] << (16 - off)));
}

// Reconstruct exact HF weight matrix W_hf [N, K] (row-major, N = out_features, K = in_features)
// from an upstream `ergoq-1` EXL3 safetensors quadruple `<prefix>.{trellis,suh,svh,mul1}`.
inline void decode_ergoq1_matrix(
    const SafetensorsReader& st,
    const std::string& prefix,
    int K,
    int N,
    std::vector<float>& W_hf_out,  // [N, K]
    int& bits_out,
    bool use_lsb_ring = false
) {
    const auto& tinfo = st.info(prefix + ".trellis");
    if (tinfo.shape.size() != 3 || tinfo.shape[0] != K / 16 || tinfo.shape[1] != N / 16) {
        throw std::runtime_error("Unexpected trellis shape for " + prefix);
    }
    const int n_u16 = static_cast<int>(tinfo.shape[2]);
    const int bits = n_u16 / 16;
    bits_out = bits;

    std::vector<uint16_t> trellis = st.read_u16(prefix + ".trellis");
    std::vector<float> suh = st.read_f32(prefix + ".suh");
    std::vector<float> svh = st.read_f32(prefix + ".svh");

    const auto& perm = exl3_tensor_core_perm();
    const auto& lut = mul1_lut();

    // W_kn [K, N] in rotated basis -> apply H_N along rows (N), then H_K along cols (K),
    // then multiply by suh[k] * svh[n] and store transposed as W_hf_out[n, k]
    std::vector<float> W_kn(static_cast<size_t>(K) * N, 0.0f);
    const int tiles_k = K / 16;
    const int tiles_n = N / 16;
    const int n_u32 = n_u16 / 2;

    #pragma omp parallel for schedule(static)
    for (int tk = 0; tk < tiles_k; ++tk) {
        for (int tn = 0; tn < tiles_n; ++tn) {
            const uint16_t* tile16 = trellis.data() + (static_cast<size_t>(tk) * tiles_n + tn) * n_u16;
            const uint32_t* tile32 = reinterpret_cast<const uint32_t*>(tile16);
            for (int p = 0; p < 256; ++p) {
                uint16_t state = 0;
                if (!use_lsb_ring) {
                    int bit_start = (p + 1) * bits - 16;
                    state = read_upstream_ring_u16_msb(tile32, n_u32, bit_start);
                } else {
                    int bit_start = p * bits;
                    state = read_upstream_ring_u16_lsb(tile16, n_u16, bit_start);
                }
                auto [r_k, c_n] = perm[p];
                int k_idx = tk * 16 + r_k;
                int n_idx = tn * 16 + c_n;
                W_kn[static_cast<size_t>(k_idx) * N + n_idx] = lut[state];
            }
        }
    }

    // Apply H_N along each row k (length N)
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < K; ++k) {
        mirage::exl3::fwht128_host(W_kn.data() + static_cast<size_t>(k) * N, N);
    }

    // Apply H_K along each col n (length K), scale by suh[k] * svh[n], write transposed W_hf[n, k]
    W_hf_out.resize(static_cast<size_t>(N) * K);
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        std::vector<float> col(K);
        for (int k = 0; k < K; ++k) col[k] = W_kn[static_cast<size_t>(k) * N + n];
        mirage::exl3::fwht128_host(col.data(), K);
        float sv = svh[n];
        float* dst = W_hf_out.data() + static_cast<size_t>(n) * K;
        for (int k = 0; k < K; ++k) {
            dst[k] = col[k] * suh[k] * sv;
        }
    }
}

// ---------------------------------------------------------------------------
// Fast OpenMP EXL3 Quantizer (with per-channel suh/svh + optional diagonal Hessian)
// Used in Phase 0 to compare MXFP4 -> EXL3 (3.0 / 3.5 bpw) vs BF16 -> EXL3 (ergoq-1)
// ---------------------------------------------------------------------------

inline void encode_trellis_tile_fast(
    const float target[256],
    const float weights_imp[256],  // per-entry importance (1.0 unweighted, or Hessian diag)
    int bpw_x2,
    const std::array<float, 65536>& lut,
    uint16_t* out_words,
    int beam_width = 32
) {
    using namespace mirage::exl3;
    const int n_words = words_per_tile_for_bpw_x2(bpw_x2);
    std::fill(out_words, out_words + n_words, static_cast<uint16_t>(0));

    struct Node {
        uint16_t state;
        uint16_t init_state;
        float cost;
        int prev;
        uint8_t sym;
    };

    const int B = std::max(8, beam_width);
    std::vector<std::vector<Node>> trace(256);

    std::vector<std::pair<float, uint16_t>> init_cands;
    init_cands.reserve(4096);
    float imp0 = weights_imp ? weights_imp[0] : 1.0f;
    for (int s = 0; s < 65536; s += 16) {
        float d = lut[s] - target[0];
        init_cands.push_back({imp0 * d * d, static_cast<uint16_t>(s)});
    }
    int k0 = std::min<int>(B, static_cast<int>(init_cands.size()));
    std::partial_sort(init_cands.begin(), init_cands.begin() + k0, init_cands.end());
    trace[0].reserve(k0);
    for (int i = 0; i < k0; ++i) {
        uint16_t s0 = init_cands[i].second;
        trace[0].push_back({s0, s0, init_cands[i].first, -1, 0});
    }

    const int total_bits = n_words * 16;
    std::vector<Node> next_cands;
    for (int i = 1; i < 256; ++i) {
        int bp_prev = ((i - 1) * bpw_x2) >> 1;
        int bp_curr = (i * bpw_x2) >> 1;
        int shift = bp_curr - bp_prev;
        int start_new_bit = bp_curr + 16 - shift;
        int free_bits = std::max(0, std::min(shift, total_bits - start_new_bit));
        int max_free = 1 << free_bits;
        next_cands.clear();
        next_cands.reserve(trace[i - 1].size() * static_cast<size_t>(max_free));

        const float tgt = target[i];
        const float imp = weights_imp ? weights_imp[i] : 1.0f;
        for (int p = 0; p < static_cast<int>(trace[i - 1].size()); ++p) {
            uint16_t prev_s = trace[i - 1][p].state;
            uint16_t init_s = trace[i - 1][p].init_state;
            float base_cost = trace[i - 1][p].cost;
            uint16_t shifted = static_cast<uint16_t>(prev_s >> shift);

            uint32_t fixed_hi = 0;
            for (int b = free_bits; b < shift; ++b) {
                int wrap_idx = (start_new_bit + b) - total_bits;
                fixed_hi |= (((init_s >> wrap_idx) & 1u) << b);
            }
            for (int sf = 0; sf < max_free; ++sf) {
                uint32_t sym = static_cast<uint32_t>(sf) | fixed_hi;
                uint16_t ns = static_cast<uint16_t>(shifted | (sym << (16 - shift)));
                float err = lut[ns] - tgt;
                next_cands.push_back({ns, init_s, base_cost + imp * err * err, p, static_cast<uint8_t>(sym)});
            }
        }
        int keep = std::min<int>(B, static_cast<int>(next_cands.size()));
        std::partial_sort(
            next_cands.begin(),
            next_cands.begin() + keep,
            next_cands.end(),
            [](const Node& a, const Node& b) { return a.cost < b.cost; }
        );
        trace[i].assign(next_cands.begin(), next_cands.begin() + keep);
    }

    int cur = 0;
    std::array<uint8_t, 256> syms{};
    for (int i = 255; i >= 1; --i) {
        syms[i] = trace[i][cur].sym;
        cur = trace[i][cur].prev;
    }
    uint16_t init_state = trace[0][cur].init_state;
    write_bits_circular(out_words, n_words, 0, init_state, 16);
    int write_cursor = 16;
    for (int i = 1; i < 256; ++i) {
        int bp_prev = ((i - 1) * bpw_x2) >> 1;
        int bp_curr = (i * bpw_x2) >> 1;
        int shift = bp_curr - bp_prev;
        int free_bits = std::max(0, std::min(shift, total_bits - write_cursor));
        if (free_bits > 0) {
            write_bits_circular(out_words, n_words, write_cursor, syms[i] & ((1u << free_bits) - 1u), free_bits);
        }
        write_cursor += shift;
    }
}

// Fast OpenMP quantize_and_reconstruct for Phase 0 quality sweeps (W_hf is [N, K])
// Supports optional per-input-channel activation RMS vector `act_rms` [K] for channel balancing!
inline void quantize_and_reconstruct_exl3_omp(
    const float* W_hf,  // [N, K]
    int N,
    int K,
    int bpw_x2,
    const float* act_rms,  // optional [K] activation RMS (nullptr = uniform)
    std::vector<float>& W_rec,
    int beam_width = 24
) {
    using namespace mirage::exl3;
    const auto& lut = mul1_lut();

    // Per-channel sign & scale balancing:
    // If act_rms is provided, scale input col c by suh[c] = sign * act_rms_norm^(-0.5) so
    // high-energy activation channels get finer quantization resolution!
    std::vector<float> suh(K, 1.0f);
    std::vector<float> svh(N, 1.0f);
    uint32_t seed = 0x5EED1234u ^ static_cast<uint32_t>(bpw_x2 * 7919);
    auto next_sign = [&seed]() -> float {
        seed = seed * 1664525u + 1013904223u;
        return (seed & 0x80000000u) ? 1.0f : -1.0f;
    };

    if (act_rms != nullptr) {
        double mean_r = 0.0;
        for (int c = 0; c < K; ++c) mean_r += std::max(1e-4f, act_rms[c]);
        mean_r /= K;
        for (int c = 0; c < K; ++c) {
            float r = std::max(1e-4f, act_rms[c]) / static_cast<float>(mean_r);
            // Smooth balancing exponent (0.5 avoids amplifying zero-act channels)
            float sc = std::pow(std::clamp(r, 0.1f, 10.0f), -0.35f);
            suh[c] = next_sign() * sc;
        }
    } else {
        for (int c = 0; c < K; ++c) suh[c] = next_sign();
    }

    // Per-row RMS balancing into svh (huge quality win over global scalar RMS!)
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) {
        double ss = 0.0;
        const float* wr = W_hf + static_cast<size_t>(r) * K;
        for (int c = 0; c < K; ++c) {
            float v = wr[c] / suh[c];
            ss += static_cast<double>(v) * v;
        }
        float rms = static_cast<float>(std::sqrt(ss / K));
        if (rms < 1e-8f) rms = 1.0f;
        svh[r] = rms;
    }
    for (int r = 0; r < N; ++r) svh[r] *= next_sign();

    // Transform W into normalized Hadamard space [N, K]
    std::vector<float> W_rot(static_cast<size_t>(N) * K);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) {
        float inv_sv = 1.0f / svh[r];
        const float* wr = W_hf + static_cast<size_t>(r) * K;
        float* dst = W_rot.data() + static_cast<size_t>(r) * K;
        for (int c = 0; c < K; ++c) dst[c] = wr[c] * inv_sv / suh[c];
        fwht128_host(dst, K);
    }
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < K; ++c) {
        std::vector<float> col(N);
        for (int r = 0; r < N; ++r) col[r] = W_rot[static_cast<size_t>(r) * K + c];
        fwht128_host(col.data(), N);
        for (int r = 0; r < N; ++r) W_rot[static_cast<size_t>(r) * K + c] = col[r];
    }

    // Encode & immediately unpack every 16x16 tile in parallel (zero extra matrix copy!)
    const int tiles_k = K / 16;
    const int tiles_n = N / 16;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int tk = 0; tk < tiles_k; ++tk) {
        for (int tn = 0; tn < tiles_n; ++tn) {
            float tile_tgt[256];
            float tile_out[256];
            uint16_t words[128];
            for (int r = 0; r < 16; ++r) {
                const float* src = W_rot.data() + static_cast<size_t>(tn * 16 + r) * K + tk * 16;
                for (int c = 0; c < 16; ++c) tile_tgt[r * 16 + c] = src[c];
            }
            encode_trellis_tile_fast(tile_tgt, nullptr, bpw_x2, lut, words, beam_width);
            unpack_trellis_tile(words, bpw_x2, CodebookKind::MUL1, tile_out);
            for (int r = 0; r < 16; ++r) {
                float* dst = W_rot.data() + static_cast<size_t>(tn * 16 + r) * K + tk * 16;
                for (int c = 0; c < 16; ++c) dst[c] = tile_out[r * 16 + c];
            }
        }
    }

    // Inverse Hadamard + rescale back to W_rec [N, K]
    W_rec.resize(static_cast<size_t>(N) * K);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) {
        float* row = W_rot.data() + static_cast<size_t>(r) * K;
        fwht128_host(row, K);
        for (int c = 0; c < K; ++c) row[c] *= suh[c];
    }
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < K; ++c) {
        std::vector<float> col(N);
        for (int r = 0; r < N; ++r) col[r] = W_rot[static_cast<size_t>(r) * K + c];
        fwht128_host(col.data(), N);
        for (int r = 0; r < N; ++r) W_rec[static_cast<size_t>(r) * K + c] = col[r] * svh[r];
    }
}

}  // namespace mirage::ergo
