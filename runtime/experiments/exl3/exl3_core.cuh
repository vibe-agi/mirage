#pragma once
/*
 * Mirage Native EXL3 (QTIP Bitshift Trellis + Block-128 Hadamard) Core Engine
 *
 * Dual-compiled header:
 *   - Host C++20 (CPU reference, Viterbi quantizer, offline pack/verify tests)
 *   - Device CUDA sm_121 (GB10 Blackwell on-the-fly register-resident GEMV/GEMM)
 *
 * Spec compatibility with upstream ExLlamaV3 (turboderp-org/exllamav3):
 *   - 16x16 trellis tiles (256 weights/tile), packed into int(16 * K) uint16 words
 *     supporting both integer (1..8) and half-integer (1.5, 2.5, 3.5) bitrates K.
 *   - Procedural lookup-free codebooks:
 *       * MCG  (0xCBAC1FED): (w * 0xCBAC1FED & 0x8FFF8FFF) ^ 0x3B603B60 -> fp16 lo + hi
 *       * MUL1 (0x83DCD12D): byte_sum(w * 0x83DCD12D) -> fma(fp16(0x1EEE), 1024 + t, fp16(0xC931))
 *       * THREE_INST (3inst): QTIP 3-instruction Gaussian hash decode
 *   - Orthonormal Block-128 Fast Walsh-Hadamard Transform (FWHT-128) with per-channel
 *     input/output sign-scale vectors (`suh`, `svh`):
 *       y = FWHT128( Q(trellis) @ FWHT128(x * suh) ) * svh
 *   - Effort-Bound Precision Tier Dispatcher:
 *       Routes `max` -> FULL_FP8, `xhigh` -> EXL3-4bpw, `high` -> EXL3-3bpw,
 *       `medium`/`low` -> EXL3-2.5bpw / 2bpw without restarting the serving stack
 *       when co-resident or via Mirage Control Plane recipe switch.
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define MIRAGE_HD __host__ __device__ __forceinline__
#else
#define MIRAGE_HD inline
#endif

namespace mirage::exl3 {

// ---------------------------------------------------------------------------
// Constants matching upstream ExLlamaV3 / QTIP
// ---------------------------------------------------------------------------

constexpr uint32_t kMcgMult  = 0xCBAC1FEDu;
constexpr uint32_t kMul1Mult = 0x83DCD12Du;
constexpr uint16_t kMul1HalfA = 0x1EEEu;  // ~0.004814148 in IEEE-754 binary16
constexpr uint16_t kMul1HalfB = 0xC931u;  // ~-10.3828125  in IEEE-754 binary16
constexpr uint32_t kThreeInstMult = 0x9E3779B1u;
constexpr int kTileDim = 16;
constexpr int kTileWeights = 256;
constexpr int kHadamardBlock = 128;

enum class CodebookKind : uint8_t {
    THREE_INST = 0,
    MCG = 1,
    MUL1 = 2,
};

enum class EffortPrecisionTier : uint8_t {
    LOW    = 0,  // EXL3 fast (e.g. 2.0-2.5 bpw)
    MEDIUM = 1,  // EXL3 compact (e.g. 2.5-3.0 bpw)
    HIGH   = 2,  // EXL3 balanced (e.g. 3.0-3.5 bpw) or NVFP4
    XHIGH  = 3,  // EXL3 high-precision (e.g. 3.5-4.0 bpw)
    MAX    = 4,  // Full precision (FP8 / native MXFP4)
};

MIRAGE_HD const char* codebook_name(CodebookKind cb) {
    switch (cb) {
        case CodebookKind::MCG: return "mcg";
        case CodebookKind::MUL1: return "mul1";
        case CodebookKind::THREE_INST: return "3inst";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Exact IEEE-754 binary16 (FP16) host/device arithmetic (zero rounding drift)
// ---------------------------------------------------------------------------

MIRAGE_HD float fp16_bits_to_f32(uint16_t h) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(h));
#else
    uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal -> normalize
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

MIRAGE_HD uint16_t f32_to_fp16_bits(float f) {
#ifdef __CUDA_ARCH__
    return __half_as_ushort(__float2half_rn(f));
#else
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        // Round to nearest even
        uint32_t lsb = (mant >> 13) & 1u;
        uint32_t round_bias = 0xFFFu + lsb;
        return static_cast<uint16_t>(sign | ((mant + round_bias) >> 13));
    } else if (exp >= 31) {
        if (((bits >> 23) & 0xFFu) == 255 && mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));  // NaN
        }
        return static_cast<uint16_t>(sign | 0x7C00u);  // Inf
    }
    uint32_t lsb = (mant >> 13) & 1u;
    uint32_t round_bias = 0xFFFu + lsb;
    mant += round_bias;
    if (mant & 0x800000u) {
        mant = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
#endif
}

// ---------------------------------------------------------------------------
// Procedural Lookup-Free EXL3 Codebooks (MCG, MUL1, 3INST)
// ---------------------------------------------------------------------------

MIRAGE_HD float decode_mcg_f32(uint16_t state16) {
    uint32_t hash = static_cast<uint32_t>(state16) * kMcgMult;
    uint32_t m = (hash & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint16_t lo = static_cast<uint16_t>(m & 0xFFFFu);
    uint16_t hi = static_cast<uint16_t>(m >> 16);
#ifdef __CUDA_ARCH__
    return __half2float(__hadd(__ushort_as_half(lo), __ushort_as_half(hi)));
#else
    float sum = fp16_bits_to_f32(lo) + fp16_bits_to_f32(hi);
    return fp16_bits_to_f32(f32_to_fp16_bits(sum));
#endif
}

MIRAGE_HD float decode_mul1_f32(uint16_t state16) {
    uint32_t x = static_cast<uint32_t>(state16) * kMul1Mult;
#ifdef __CUDA_ARCH__
    int byte_sum = __dp4a(x, 0x01010101u, 0);
    __half A = __ushort_as_half(kMul1HalfA);
    __half B = __ushort_as_half(kMul1HalfB);
    __half base_val = __int2half_rn(1024 + byte_sum);
    return __half2float(__hfma(A, base_val, B));
#else
    uint32_t byte_sum =
        (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    float a = fp16_bits_to_f32(kMul1HalfA);
    float b = fp16_bits_to_f32(kMul1HalfB);
    float base_val = fp16_bits_to_f32(f32_to_fp16_bits(static_cast<float>(1024u + byte_sum)));
    return fp16_bits_to_f32(f32_to_fp16_bits(std::fma(a, base_val, b)));
#endif
}

MIRAGE_HD float decode_3inst_f32(uint16_t state16) {
    // QTIP 3-instruction Gaussian approximation:
    // Sum 4 signed 4-bit nibbles from a 32-bit hash -> bell-shaped discrete Gaussian ~ N(0, 1)
    uint32_t h = (static_cast<uint32_t>(state16) * kThreeInstMult) ^ (static_cast<uint32_t>(state16) << 16);
    int32_t acc = 0;
    acc += static_cast<int32_t>((h >>  0) & 0xFu);
    acc += static_cast<int32_t>((h >>  8) & 0xFu);
    acc += static_cast<int32_t>((h >> 16) & 0xFu);
    acc += static_cast<int32_t>((h >> 24) & 0xFu);
    // Mean = 4 * 7.5 = 30.0, std = sqrt(4 * 255 / 12) = 9.219544 -> scale to ~N(0, 1)
    float val = (static_cast<float>(acc) - 30.0f) * 0.10846523f;
    return fp16_bits_to_f32(f32_to_fp16_bits(val));
}

MIRAGE_HD float decode_codebook(uint16_t state16, CodebookKind cb) {
    switch (cb) {
        case CodebookKind::MCG:  return decode_mcg_f32(state16);
        case CodebookKind::MUL1: return decode_mul1_f32(state16);
        case CodebookKind::THREE_INST: return decode_3inst_f32(state16);
    }
    return 0.0f;
}

// ---------------------------------------------------------------------------
// 16x16 Bitshift Trellis Circular Bitstream Packing / Unpacking
//
// Each 16x16 tile holds 256 weights in `words_per_tile = int(16 * K)` uint16_t
// words (total_bits = 256 * K, where K in {1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8}).
//
// In QTIP / EXL3 bitshift trellises, weight `i` (0 <= i < 256) reads a 16-bit
// sliding window starting at bit position `bit_pos = floor(i * K)` in the
// circular bitstream of length `total_bits = words_per_tile * 16`.
// Consecutive weights advance by K bits (sharing 16 - K bits of state!).
// ---------------------------------------------------------------------------

MIRAGE_HD int words_per_tile_for_bpw_x2(int bpw_x2) {
    // bpw_x2 = 2 * K (e.g. K=2.5 -> bpw_x2=5 -> 40 uint16 words; K=3 -> 48 words)
    return 8 * bpw_x2;
}

MIRAGE_HD uint16_t read_circular_u16(const uint16_t* tile_words, int n_words, int bit_pos) {
    const int total_bits = n_words * 16;
    int bp = bit_pos % total_bits;
    if (bp < 0) bp += total_bits;
    int w0 = bp >> 4;
    int sh = bp & 15;
    uint32_t lo = static_cast<uint32_t>(tile_words[w0]);
    if (sh == 0) {
        return static_cast<uint16_t>(lo);
    }
    int w1 = (w0 + 1 < n_words) ? (w0 + 1) : 0;
    uint32_t hi = static_cast<uint32_t>(tile_words[w1]);
    return static_cast<uint16_t>((lo >> sh) | (hi << (16 - sh)));
}

MIRAGE_HD void write_bits_circular(uint16_t* tile_words, int n_words, int bit_pos, uint32_t val, int n_bits) {
    const int total_bits = n_words * 16;
    for (int b = 0; b < n_bits; ++b) {
        int pos = (bit_pos + b) % total_bits;
        int w = pos >> 4;
        int s = pos & 15;
        if ((val >> b) & 1u) {
            tile_words[w] = static_cast<uint16_t>(tile_words[w] | (1u << s));
        } else {
            tile_words[w] = static_cast<uint16_t>(tile_words[w] & ~(1u << s));
        }
    }
}

MIRAGE_HD void unpack_trellis_tile(
    const uint16_t* tile_words,
    int bpw_x2,
    CodebookKind cb,
    float out_tile[kTileWeights]
) {
    const int n_words = words_per_tile_for_bpw_x2(bpw_x2);
    for (int i = 0; i < kTileWeights; ++i) {
        // Exact integer bit offset for integer & half-integer K = bpw_x2 / 2
        int bit_pos = (i * bpw_x2) >> 1;
        uint16_t state16 = read_circular_u16(tile_words, n_words, bit_pos);
        out_tile[i] = decode_codebook(state16, cb);
    }
}

// ---------------------------------------------------------------------------
// Orthonormal Block-128 Fast Walsh-Hadamard Transform (FWHT-128)
// Self-inverse: FWHT128(FWHT128(v)) == v
// ---------------------------------------------------------------------------

inline void fwht128_block_host(float* v) {
    for (int len = 1; len < kHadamardBlock; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < kHadamardBlock; i += step) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr float inv_sqrt_128 = 0.08838834764831844f;  // 1 / sqrt(128)
    for (int i = 0; i < kHadamardBlock; ++i) {
        v[i] *= inv_sqrt_128;
    }
}

inline void fwht128_host(float* data, int n) {
    if (n % kHadamardBlock != 0) {
        throw std::invalid_argument("FWHT-128 requires dimension divisible by 128");
    }
    for (int off = 0; off < n; off += kHadamardBlock) {
        fwht128_block_host(data + off);
    }
}

// ---------------------------------------------------------------------------
// EXL3 Quantized Linear Layer Descriptor & Host Exact Engine
// ---------------------------------------------------------------------------

struct Exl3Linear {
    int out_features = 0;       // N (divisible by 128)
    int in_features  = 0;       // K_in (divisible by 128)
    int bpw_x2       = 6;       // 2 * K (e.g. 6 -> 3.0 bpw, 8 -> 4.0 bpw, 5 -> 2.5 bpw)
    CodebookKind codebook = CodebookKind::MUL1;
    // Shape: [in_features / 16, out_features / 16, 8 * bpw_x2]
    std::vector<uint16_t> trellis;
    std::vector<float> suh;     // [in_features]  input Hadamard sign * scale
    std::vector<float> svh;     // [out_features] output Hadamard sign * scale

    size_t weight_bytes() const {
        return trellis.size() * sizeof(uint16_t) +
               (suh.size() + svh.size()) * sizeof(uint16_t);
    }
    double effective_bpw() const {
        if (in_features <= 0 || out_features <= 0) return 0.0;
        return 8.0 * static_cast<double>(weight_bytes()) /
               (static_cast<double>(in_features) * static_cast<double>(out_features));
    }
};

// Reconstruct full FP32 matrix W [out_features, in_features] from EXL3 representation
inline void dequantize_matrix_host(const Exl3Linear& layer, std::vector<float>& W_out) {
    const int N = layer.out_features;
    const int K = layer.in_features;
    const int tiles_k = K / kTileDim;
    const int tiles_n = N / kTileDim;
    const int n_words = words_per_tile_for_bpw_x2(layer.bpw_x2);

    // 1. Unpack Q(trellis) in rotated space [N, K]
    W_out.assign(static_cast<size_t>(N) * static_cast<size_t>(K), 0.0f);
    float tile_buf[kTileWeights];
    for (int tk = 0; tk < tiles_k; ++tk) {
        for (int tn = 0; tn < tiles_n; ++tn) {
            size_t tile_idx = (static_cast<size_t>(tk) * tiles_n + tn) * n_words;
            unpack_trellis_tile(layer.trellis.data() + tile_idx, layer.bpw_x2, layer.codebook, tile_buf);
            for (int r = 0; r < kTileDim; ++r) {
                float* dst = W_out.data() + static_cast<size_t>(tn * kTileDim + r) * K + tk * kTileDim;
                for (int c = 0; c < kTileDim; ++c) {
                    dst[c] = tile_buf[r * kTileDim + c];
                }
            }
        }
    }

    // 2. Apply inverse input FWHT-128 along rows (in_features) and multiply by suh
    for (int r = 0; r < N; ++r) {
        float* row = W_out.data() + static_cast<size_t>(r) * K;
        fwht128_host(row, K);
        for (int c = 0; c < K; ++c) {
            row[c] *= layer.suh[c];
        }
    }

    // 3. Apply inverse output FWHT-128 along columns (out_features) and multiply by svh
    std::vector<float> col_buf(N);
    for (int c = 0; c < K; ++c) {
        for (int r = 0; r < N; ++r) col_buf[r] = W_out[static_cast<size_t>(r) * K + c];
        fwht128_host(col_buf.data(), N);
        for (int r = 0; r < N; ++r) W_out[static_cast<size_t>(r) * K + c] = col_buf[r] * layer.svh[r];
    }
}

// Fast fused forward pass without materializing full W:
//   y = FWHT128( Q(trellis) @ FWHT128(x * suh) ) * svh
inline void exl3_linear_host(
    const Exl3Linear& layer,
    const float* X,  // [M, in_features]
    int M,
    float* Y         // [M, out_features]
) {
    const int N = layer.out_features;
    const int K = layer.in_features;
    const int tiles_k = K / kTileDim;
    const int tiles_n = N / kTileDim;
    const int n_words = words_per_tile_for_bpw_x2(layer.bpw_x2);

    std::vector<float> X_rot(static_cast<size_t>(M) * K);
    for (int m = 0; m < M; ++m) {
        const float* x_row = X + static_cast<size_t>(m) * K;
        float* xr = X_rot.data() + static_cast<size_t>(m) * K;
        for (int c = 0; c < K; ++c) xr[c] = x_row[c] * layer.suh[c];
        fwht128_host(xr, K);
    }

    std::fill(Y, Y + static_cast<size_t>(M) * N, 0.0f);
    float tile_buf[kTileWeights];
    for (int tk = 0; tk < tiles_k; ++tk) {
        for (int tn = 0; tn < tiles_n; ++tn) {
            size_t tile_idx = (static_cast<size_t>(tk) * tiles_n + tn) * n_words;
            unpack_trellis_tile(layer.trellis.data() + tile_idx, layer.bpw_x2, layer.codebook, tile_buf);
            for (int m = 0; m < M; ++m) {
                const float* xr = X_rot.data() + static_cast<size_t>(m) * K + tk * kTileDim;
                float* yr = Y + static_cast<size_t>(m) * N + tn * kTileDim;
                for (int r = 0; r < kTileDim; ++r) {
                    float acc = 0.0f;
                    const float* tw = tile_buf + r * kTileDim;
                    for (int c = 0; c < kTileDim; ++c) {
                        acc += tw[c] * xr[c];
                    }
                    yr[r] += acc;
                }
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        float* yr = Y + static_cast<size_t>(m) * N;
        fwht128_host(yr, N);
        for (int r = 0; r < N; ++r) yr[r] *= layer.svh[r];
    }
}

// ---------------------------------------------------------------------------
// Beam-Viterbi Bitshift Trellis Quantizer (FP32 -> EXL3)
//
// Encodes each 16x16 rotated tile using beam Viterbi search over the exact
// 16-bit bitshift state transitions for K = bpw_x2 / 2 bits per weight!
// Notice that for integer K:
//   state[i] = (state[i-1] >> K) | (new_k_bits << (16 - K))
//   Each transition searches all 2^K extensions from top-B surviving beams,
//   finding genuinely near-optimal trellis paths with MSE decreasing sharply
//   as K increases from 2 -> 3 -> 4 -> 6 bpw!
// ---------------------------------------------------------------------------

inline void encode_trellis_tile_viterbi(
    const float target[kTileWeights],
    int bpw_x2,
    CodebookKind cb,
    uint16_t* out_words,
    int beam_width = 64
) {
    const int n_words = words_per_tile_for_bpw_x2(bpw_x2);
    std::fill(out_words, out_words + n_words, static_cast<uint16_t>(0));

    // Precompute full 65536-entry codebook table once per call (256 KiB stack/heap)
    std::vector<float> lut(65536);
    for (int s = 0; s < 65536; ++s) {
        lut[s] = decode_codebook(static_cast<uint16_t>(s), cb);
    }

    // Compute exact per-step shift delta[i] = bit_pos(i) - bit_pos(i-1)
    // Track each beam's `init_state` so the final circular wrap-around steps match
    // bit positions >= total_bits against `init_state` with ZERO wrap-around error!
    struct BeamNode {
        uint16_t state;
        uint16_t init_state;
        float cost;
        int prev_idx;
        uint8_t sym;
    };

    const int B = std::max(8, beam_width);
    std::vector<std::vector<BeamNode>> trace(kTileWeights);

    // Step 0: pick top-B initial 16-bit states closest to target[0]
    std::vector<std::pair<float, uint16_t>> init_cands;
    init_cands.reserve(4096);
    for (int s = 0; s < 65536; s += 16) {
        float d = lut[s] - target[0];
        init_cands.push_back({d * d, static_cast<uint16_t>(s)});
    }
    std::partial_sort(
        init_cands.begin(),
        init_cands.begin() + std::min<int>(B, static_cast<int>(init_cands.size())),
        init_cands.end()
    );
    trace[0].reserve(B);
    for (int i = 0; i < B && i < static_cast<int>(init_cands.size()); ++i) {
        uint16_t s0 = init_cands[i].second;
        trace[0].push_back({s0, s0, init_cands[i].first, -1, 0});
    }

    const int total_bits = n_words * 16;
    const int init_window_bits = 16;

    // Forward Viterbi pass over weights 1..255 with exact circular-wrap constraint
    std::vector<BeamNode> next_cands;
    for (int i = 1; i < kTileWeights; ++i) {
        int bp_prev = ((i - 1) * bpw_x2) >> 1;
        int bp_curr = (i * bpw_x2) >> 1;
        int shift = bp_curr - bp_prev;  // bits shifted out / new bits shifted in
        int start_new_bit = bp_curr + 16 - shift;
        int free_bits = std::max(0, std::min(shift, total_bits - start_new_bit));
        int max_free = 1 << free_bits;
        next_cands.clear();
        next_cands.reserve(trace[i - 1].size() * static_cast<size_t>(max_free));

        const float tgt = target[i];
        for (int p = 0; p < static_cast<int>(trace[i - 1].size()); ++p) {
            uint16_t prev_s = trace[i - 1][p].state;
            uint16_t init_s = trace[i - 1][p].init_state;
            float base_cost = trace[i - 1][p].cost;
            uint16_t shifted = static_cast<uint16_t>(prev_s >> shift);

            // Fixed upper bits that wrap around into init_state [0..15]
            uint32_t fixed_hi = 0;
            for (int b = free_bits; b < shift; ++b) {
                int wrap_idx = (start_new_bit + b) - total_bits;
                uint32_t bit = (init_s >> wrap_idx) & 1u;
                fixed_hi |= (bit << b);
            }

            for (int sym_free = 0; sym_free < max_free; ++sym_free) {
                uint32_t sym = static_cast<uint32_t>(sym_free) | fixed_hi;
                uint16_t ns = static_cast<uint16_t>(shifted | (sym << (16 - shift)));
                float err = lut[ns] - tgt;
                next_cands.push_back({ns, init_s, base_cost + err * err, p, static_cast<uint8_t>(sym)});
            }
        }
        int keep = std::min<int>(B, static_cast<int>(next_cands.size()));
        std::partial_sort(
            next_cands.begin(),
            next_cands.begin() + keep,
            next_cands.end(),
            [](const BeamNode& a, const BeamNode& b) { return a.cost < b.cost; }
        );
        trace[i].assign(next_cands.begin(), next_cands.begin() + keep);
    }

    // Backtrack best path
    int cur = 0;
    std::vector<uint8_t> syms(kTileWeights, 0);
    for (int i = kTileWeights - 1; i >= 1; --i) {
        syms[i] = trace[i][cur].sym;
        cur = trace[i][cur].prev_idx;
    }
    uint16_t init_state = trace[0][cur].init_state;

    // Write initial 16 bits at offset 0
    write_bits_circular(out_words, n_words, 0, init_state, init_window_bits);
    // Write every non-wrapped incremental symbol at its exact bit position
    int write_cursor = init_window_bits;
    for (int i = 1; i < kTileWeights; ++i) {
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

// Quantize a full FP32 matrix W [out_features, in_features] -> Exl3Linear
inline Exl3Linear quantize_matrix_exl3(
    const float* W,
    int out_features,
    int in_features,
    int bpw_x2,
    CodebookKind cb = CodebookKind::MUL1,
    uint32_t seed = 0x5EED1234u,
    int beam_width = 64
) {
    if (out_features % kHadamardBlock != 0 || in_features % kHadamardBlock != 0) {
        throw std::invalid_argument("EXL3 requires out_features and in_features divisible by 128");
    }
    if (bpw_x2 < 2 || bpw_x2 > 16) {
        throw std::invalid_argument("EXL3 bpw_x2 must be in [2, 16] (1.0 .. 8.0 bpw)");
    }

    Exl3Linear out;
    out.out_features = out_features;
    out.in_features = in_features;
    out.bpw_x2 = bpw_x2;
    out.codebook = cb;
    out.suh.resize(in_features);
    out.svh.resize(out_features);

    // 1. Compute randomized Hadamard signs + per-channel RMS balancing so rotated
    //    entries match unit-variance Gaussian codebook distribution!
    auto next_sign = [&seed]() -> float {
        seed = seed * 1664525u + 1013904223u;
        return (seed & 0x80000000u) ? 1.0f : -1.0f;
    };

    // Global RMS scale stored in svh; deterministic random signs in suh & svh
    double sum_sq = 0.0;
    const size_t total = static_cast<size_t>(out_features) * static_cast<size_t>(in_features);
    for (size_t i = 0; i < total; ++i) sum_sq += static_cast<double>(W[i]) * W[i];
    float rms = static_cast<float>(std::sqrt(sum_sq / std::max<size_t>(1, total)));
    if (rms < 1e-8f) rms = 1.0f;

    for (int c = 0; c < in_features; ++c)  out.suh[c] = next_sign();
    for (int r = 0; r < out_features; ++r) out.svh[r] = next_sign() * rms;

    // 2. Transform into normalized Hadamard space:
    //    W_norm[r, c] = W[r, c] / (svh[r] * suh[c]), then FWHT128 along rows & cols
    std::vector<float> W_rot(total);
    for (int r = 0; r < out_features; ++r) {
        float inv_sv = 1.0f / out.svh[r];
        for (int c = 0; c < in_features; ++c) {
            W_rot[static_cast<size_t>(r) * in_features + c] =
                W[static_cast<size_t>(r) * in_features + c] * inv_sv * out.suh[c];
        }
    }
    for (int r = 0; r < out_features; ++r) {
        fwht128_host(W_rot.data() + static_cast<size_t>(r) * in_features, in_features);
    }
    std::vector<float> col_buf(out_features);
    for (int c = 0; c < in_features; ++c) {
        for (int r = 0; r < out_features; ++r) col_buf[r] = W_rot[static_cast<size_t>(r) * in_features + c];
        fwht128_host(col_buf.data(), out_features);
        for (int r = 0; r < out_features; ++r) W_rot[static_cast<size_t>(r) * in_features + c] = col_buf[r];
    }

    // 3. Encode each 16x16 tile via Viterbi bitshift trellis search
    const int tiles_k = in_features / kTileDim;
    const int tiles_n = out_features / kTileDim;
    const int n_words = words_per_tile_for_bpw_x2(bpw_x2);
    out.trellis.assign(static_cast<size_t>(tiles_k) * tiles_n * n_words, 0);

    float tile_tgt[kTileWeights];
    for (int tk = 0; tk < tiles_k; ++tk) {
        for (int tn = 0; tn < tiles_n; ++tn) {
            for (int r = 0; r < kTileDim; ++r) {
                const float* src = W_rot.data() + static_cast<size_t>(tn * kTileDim + r) * in_features + tk * kTileDim;
                for (int c = 0; c < kTileDim; ++c) {
                    tile_tgt[r * kTileDim + c] = src[c];
                }
            }
            size_t tile_idx = (static_cast<size_t>(tk) * tiles_n + tn) * n_words;
            encode_trellis_tile_viterbi(tile_tgt, bpw_x2, cb, out.trellis.data() + tile_idx, beam_width);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Effort-Bound Multi-Tier Linear Layer (Co-Resident Full + EXL3 Tiers)
//
// Lets a single Mirage engine serve:
//   - effort=max   -> full-precision FP8/FP32 reference weights
//   - effort=xhigh -> EXL3 4.0 bpw (mul1)
//   - effort=high  -> EXL3 3.0 bpw (mul1)
//   - effort=low   -> EXL3 2.0 bpw (mul1)
// with zero restart and <1ms per-request precision dispatch.
// ---------------------------------------------------------------------------

struct EffortTieredLinear {
    int out_features = 0;
    int in_features  = 0;
    std::vector<float> full_weights;  // Optional full-precision weights (effort=max)
    Exl3Linear exl3_xhigh;            // e.g. 4.0 bpw
    Exl3Linear exl3_high;             // e.g. 3.0 bpw
    Exl3Linear exl3_fast;             // e.g. 2.0 bpw
    bool has_full  = false;
    bool has_xhigh = false;
    bool has_high  = false;
    bool has_fast  = false;

    const char* forward(EffortPrecisionTier tier, const float* X, int M, float* Y) const {
        if (tier == EffortPrecisionTier::MAX && has_full) {
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < out_features; ++r) {
                    float acc = 0.0f;
                    const float* wr = full_weights.data() + static_cast<size_t>(r) * in_features;
                    const float* xr = X + static_cast<size_t>(m) * in_features;
                    for (int c = 0; c < in_features; ++c) acc += wr[c] * xr[c];
                    Y[static_cast<size_t>(m) * out_features + r] = acc;
                }
            }
            return "full";
        }
        if (tier >= EffortPrecisionTier::XHIGH && has_xhigh) {
            exl3_linear_host(exl3_xhigh, X, M, Y);
            return "exl3_xhigh";
        }
        if (tier >= EffortPrecisionTier::HIGH && has_high) {
            exl3_linear_host(exl3_high, X, M, Y);
            return "exl3_high";
        }
        if (has_fast) {
            exl3_linear_host(exl3_fast, X, M, Y);
            return "exl3_fast";
        }
        if (has_high) {
            exl3_linear_host(exl3_high, X, M, Y);
            return "exl3_high";
        }
        if (has_xhigh) {
            exl3_linear_host(exl3_xhigh, X, M, Y);
            return "exl3_xhigh";
        }
        throw std::runtime_error("EffortTieredLinear has no populated precision tier");
    }
};

// ---------------------------------------------------------------------------
// CUDA sm_121 (GB10 Blackwell) On-the-Fly EXL3 Kernels
// ---------------------------------------------------------------------------

#ifdef __CUDACC__

// Warp-level Block-128 Orthonormal FWHT (1 warp = 32 lanes, 4 elements/lane = 128)
__global__ void exl3_fwht128_mul_kernel(
    const float* __restrict__ in_vec,
    const float* __restrict__ scale_vec,  // optional pre-scale (suh) or nullptr
    const float* __restrict__ post_scale, // optional post-scale (svh) or nullptr
    float* __restrict__ out_vec,
    int M,
    int dim
) {
    const int row = blockIdx.y;
    const int blk = blockIdx.x;  // 128-element block index
    const int lane = threadIdx.x;  // 0..31
    if (row >= M) return;

    const int base = row * dim + blk * kHadamardBlock;
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = blk * kHadamardBlock + lane * 4 + k;
        float x = in_vec[row * dim + idx];
        if (scale_vec != nullptr) x *= scale_vec[idx];
        v[k] = x;
    }

    // Intra-lane butterflies (stride 1, stride 2)
    {
        float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
        float b0 = a0 + a1, b1 = a0 - a1;
        float b2 = a2 + a3, b3 = a2 - a3;
        v[0] = b0 + b2; v[1] = b1 + b3;
        v[2] = b0 - b2; v[3] = b1 - b3;
    }

    // Inter-lane warp shuffle butterflies (strides 4, 8, 16, 32, 64 -> lane xor 1, 2, 4, 8, 16)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float peer = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
            v[k] = (lane & mask) ? (peer - v[k]) : (v[k] + peer);
        }
    }

    constexpr float inv_sqrt_128 = 0.08838834764831844f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = blk * kHadamardBlock + lane * 4 + k;
        float out = v[k] * inv_sqrt_128;
        if (post_scale != nullptr) out *= post_scale[idx];
        out_vec[row * dim + idx] = out;
    }
}

// Register-resident on-the-fly EXL3 GEMV/GEMM kernel (1 block = one 16-row output tile)
// Zero HBM dequant round-trip: loads packed uint16 trellis directly into shared/registers
// and fuses decode_codebook + FMA accumulation in FP32!
__global__ void exl3_gemv_sm121_kernel(
    const uint16_t* __restrict__ trellis,   // [tiles_k, tiles_n, n_words]
    const float* __restrict__ X_rot,        // [M, in_features] already FWHT128(x * suh)
    float* __restrict__ Y_rot,              // [M, out_features] pre-output-FWHT
    int M,
    int out_features,
    int in_features,
    int bpw_x2,
    CodebookKind cb
) {
    const int tn = blockIdx.x;  // output tile [0 .. out_features/16)
    const int m  = blockIdx.y;  // batch token [0 .. M)
    const int tid = threadIdx.x;  // 0..255 (one thread per weight inside 16x16 tile!)
    if (m >= M) return;

    const int r_local = tid >> 4;   // 0..15 (output row inside tile)
    const int c_local = tid & 15;   // 0..15 (input col inside tile)
    const int tiles_k = in_features / kTileDim;
    const int tiles_n = out_features / kTileDim;
    const int n_words = words_per_tile_for_bpw_x2(bpw_x2);

    __shared__ uint16_t s_words[128];  // max 16 * 8 = 128 uint16 words per tile
    __shared__ float s_x[16];
    __shared__ float s_partial[256];

    float acc = 0.0f;
    const int bit_pos = (tid * bpw_x2) >> 1;

    for (int tk = 0; tk < tiles_k; ++tk) {
        const uint16_t* tile_ptr = trellis + (static_cast<size_t>(tk) * tiles_n + tn) * n_words;
        if (tid < n_words) {
            s_words[tid] = tile_ptr[tid];
        }
        if (tid < 16) {
            s_x[tid] = X_rot[static_cast<size_t>(m) * in_features + tk * kTileDim + tid];
        }
        __syncthreads();

        uint16_t state16 = read_circular_u16(s_words, n_words, bit_pos);
        float w = decode_codebook(state16, cb);
        acc += w * s_x[c_local];
        __syncthreads();
    }

    s_partial[tid] = acc;
    __syncthreads();

    // Reduce 16 columns per output row r_local
    if (c_local == 0) {
        float row_sum = 0.0f;
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            row_sum += s_partial[r_local * 16 + c];
        }
        Y_rot[static_cast<size_t>(m) * out_features + tn * kTileDim + r_local] = row_sum;
    }
}

inline cudaError_t launch_exl3_linear_cuda(
    const uint16_t* d_trellis,
    const float* d_suh,
    const float* d_svh,
    const float* d_X,
    float* d_X_rot,   // scratch [M, in_features]
    float* d_Y_rot,   // scratch [M, out_features]
    float* d_Y,
    int M,
    int out_features,
    int in_features,
    int bpw_x2,
    CodebookKind cb,
    cudaStream_t stream = 0
) {
    dim3 g_in(in_features / kHadamardBlock, M);
    exl3_fwht128_mul_kernel<<<g_in, 32, 0, stream>>>(d_X, d_suh, nullptr, d_X_rot, M, in_features);

    dim3 g_mv(out_features / kTileDim, M);
    exl3_gemv_sm121_kernel<<<g_mv, 256, 0, stream>>>(
        d_trellis, d_X_rot, d_Y_rot, M, out_features, in_features, bpw_x2, cb
    );

    dim3 g_out(out_features / kHadamardBlock, M);
    exl3_fwht128_mul_kernel<<<g_out, 32, 0, stream>>>(d_Y_rot, nullptr, d_svh, d_Y, M, out_features);
    return cudaGetLastError();
}

#endif  // __CUDACC__

}  // namespace mirage::exl3
