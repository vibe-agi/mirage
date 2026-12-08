#pragma once
/*
 * Streaming Zero-Dependency Safetensors Reader + Exact BF16 / FP16 / MXFP4 / FP8 Math
 * for Mirage Ergo Phase 0 Offline Verification.
 *
 * Uses POSIX pread() so 10+ GB MoE shards can be read expert-by-expert with < 256 MiB RAM.
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace mirage::ergo {

struct TensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_begin = 0;  // relative to tensor data base
    uint64_t data_end = 0;

    uint64_t nbytes() const { return data_end - data_begin; }
    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

// Minimal strict JSON parser for safetensors header only
class SafetensorsReader {
public:
    explicit SafetensorsReader(const std::string& path) : path_(path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open safetensors: " + path);
        }
        uint64_t hlen = 0;
        if (::pread(fd_, &hlen, 8, 0) != 8) {
            ::close(fd_);
            throw std::runtime_error("Failed to read safetensors header length: " + path);
        }
        data_offset_ = 8 + hlen;
        std::string hdr(hlen, '\0');
        uint64_t got = 0;
        while (got < hlen) {
            ssize_t r = ::pread(fd_, hdr.data() + got, hlen - got, 8 + got);
            if (r <= 0) {
                ::close(fd_);
                throw std::runtime_error("Truncated safetensors header: " + path);
            }
            got += static_cast<uint64_t>(r);
        }
        parse_header(hdr);
    }

    ~SafetensorsReader() {
        if (fd_ >= 0) ::close(fd_);
    }

    SafetensorsReader(const SafetensorsReader&) = delete;
    SafetensorsReader& operator=(const SafetensorsReader&) = delete;

    bool has(const std::string& name) const { return tensors_.count(name) > 0; }

    const TensorInfo& info(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error("Tensor not found in " + path_ + ": " + name);
        }
        return it->second;
    }

    void read_raw_slice(const std::string& name, uint64_t byte_off, uint64_t byte_len, void* dst) const {
        const auto& ti = info(name);
        if (byte_off + byte_len > ti.nbytes()) {
            throw std::runtime_error("Slice out of bounds for tensor: " + name);
        }
        uint64_t file_off = data_offset_ + ti.data_begin + byte_off;
        uint64_t done = 0;
        auto* out = static_cast<uint8_t*>(dst);
        while (done < byte_len) {
            ssize_t r = ::pread(fd_, out + done, byte_len - done, static_cast<off_t>(file_off + done));
            if (r <= 0) {
                throw std::runtime_error("pread failed on tensor: " + name);
            }
            done += static_cast<uint64_t>(r);
        }
    }

    void read_raw(const std::string& name, void* dst) const {
        const auto& ti = info(name);
        read_raw_slice(name, 0, ti.nbytes(), dst);
    }

    std::vector<float> read_f32(const std::string& name) const {
        const auto& ti = info(name);
        int64_t n = ti.numel();
        std::vector<float> out(static_cast<size_t>(n));
        if (ti.dtype == "F32") {
            read_raw(name, out.data());
        } else if (ti.dtype == "BF16") {
            std::vector<uint16_t> raw(static_cast<size_t>(n));
            read_raw(name, raw.data());
            for (int64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(raw[i]);
        } else if (ti.dtype == "F16") {
            std::vector<uint16_t> raw(static_cast<size_t>(n));
            read_raw(name, raw.data());
            for (int64_t i = 0; i < n; ++i) out[i] = f16_to_f32(raw[i]);
        } else {
            throw std::runtime_error("Unsupported dtype for read_f32 (" + ti.dtype + "): " + name);
        }
        return out;
    }

    std::vector<uint16_t> read_u16(const std::string& name) const {
        const auto& ti = info(name);
        std::vector<uint16_t> out(ti.nbytes() / 2);
        read_raw(name, out.data());
        return out;
    }

    static inline float bf16_to_f32(uint16_t b) {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }

    static inline uint16_t f32_to_bf16_rn(float f) {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return static_cast<uint16_t>(u >> 16);
    }

    static inline float round_bf16(float f) { return bf16_to_f32(f32_to_bf16_rn(f)); }

    static inline float f16_to_f32(uint16_t h) {
        uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x3FFu;
        uint32_t bits = 0;
        if (exp == 0) {
            if (mant == 0) {
                bits = sign;
            } else {
                exp = 1;
                while ((mant & 0x400u) == 0) {
                    mant <<= 1;
                    --exp;
                }
                mant &= 0x3FFu;
                bits = sign | ((exp + 112u) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            bits = sign | 0x7F800000u | (mant << 13);
        } else {
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float out;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    }

private:
    std::string path_;
    int fd_ = -1;
    uint64_t data_offset_ = 0;
    std::unordered_map<std::string, TensorInfo> tensors_;

    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }

    static std::string parse_string(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("Expected JSON string");
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                out.push_back(s[i++]);
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i < s.size() && s[i] == '"') ++i;
        return out;
    }

    static int64_t parse_int(const std::string& s, size_t& i) {
        skip_ws(s, i);
        bool neg = false;
        if (i < s.size() && s[i] == '-') {
            neg = true;
            ++i;
        }
        int64_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            v = v * 10 + (s[i++] - '0');
        }
        return neg ? -v : v;
    }

    static void skip_value(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size()) return;
        if (s[i] == '"') {
            (void)parse_string(s, i);
        } else if (s[i] == '{') {
            ++i;
            skip_ws(s, i);
            while (i < s.size() && s[i] != '}') {
                (void)parse_string(s, i);
                skip_ws(s, i);
                if (i < s.size() && s[i] == ':') ++i;
                skip_value(s, i);
                skip_ws(s, i);
                if (i < s.size() && s[i] == ',') ++i;
                skip_ws(s, i);
            }
            if (i < s.size() && s[i] == '}') ++i;
        } else if (s[i] == '[') {
            ++i;
            skip_ws(s, i);
            while (i < s.size() && s[i] != ']') {
                skip_value(s, i);
                skip_ws(s, i);
                if (i < s.size() && s[i] == ',') ++i;
                skip_ws(s, i);
            }
            if (i < s.size() && s[i] == ']') ++i;
        } else {
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
        }
    }

    void parse_header(const std::string& s) {
        size_t i = 0;
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '{') throw std::runtime_error("Bad safetensors header JSON");
        ++i;
        skip_ws(s, i);
        while (i < s.size() && s[i] != '}') {
            std::string key = parse_string(s, i);
            skip_ws(s, i);
            if (i < s.size() && s[i] == ':') ++i;
            if (key == "__metadata__") {
                skip_value(s, i);
            } else {
                TensorInfo ti;
                skip_ws(s, i);
                if (s[i] != '{') throw std::runtime_error("Expected tensor object");
                ++i;
                skip_ws(s, i);
                while (i < s.size() && s[i] != '}') {
                    std::string f = parse_string(s, i);
                    skip_ws(s, i);
                    if (s[i] == ':') ++i;
                    if (f == "dtype") {
                        ti.dtype = parse_string(s, i);
                    } else if (f == "shape") {
                        skip_ws(s, i);
                        if (s[i] == '[') ++i;
                        skip_ws(s, i);
                        while (i < s.size() && s[i] != ']') {
                            ti.shape.push_back(parse_int(s, i));
                            skip_ws(s, i);
                            if (i < s.size() && s[i] == ',') ++i;
                            skip_ws(s, i);
                        }
                        if (i < s.size() && s[i] == ']') ++i;
                    } else if (f == "data_offsets") {
                        skip_ws(s, i);
                        if (s[i] == '[') ++i;
                        ti.data_begin = static_cast<uint64_t>(parse_int(s, i));
                        skip_ws(s, i);
                        if (s[i] == ',') ++i;
                        ti.data_end = static_cast<uint64_t>(parse_int(s, i));
                        skip_ws(s, i);
                        if (s[i] == ']') ++i;
                    } else {
                        skip_value(s, i);
                    }
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == ',') ++i;
                    skip_ws(s, i);
                }
                if (i < s.size() && s[i] == '}') ++i;
                tensors_.emplace(std::move(key), std::move(ti));
            }
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
            skip_ws(s, i);
        }
    }
};

// ---------------------------------------------------------------------------
// Exact OCP MXFP4 (FP4 E2M1 + per-32 E8M0) Unpacker
// ---------------------------------------------------------------------------

constexpr float kFp4E2M1Lut[16] = {
    +0.0f, +0.5f, +1.0f, +1.5f, +2.0f, +3.0f, +4.0f, +6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float e8m0_to_f32(uint8_t e) {
    if (e == 255) return 0.0f;  // NaN sentinel -> treat safely
    if (e == 0) return std::ldexp(1.0f, -127);
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Unpack one MXFP4 expert matrix [N, K] where packed is U8[N, K/2] and scale is U8[N, K/32]
inline void unpack_mxfp4_expert(
    const SafetensorsReader& st,
    const std::string& weight_key,
    const std::string& scale_key,
    int expert_idx,
    int N,
    int K,
    std::vector<float>& W_out  // [N, K] row-major
) {
    const uint64_t packed_expert_bytes = static_cast<uint64_t>(N) * (K / 2);
    const uint64_t scale_expert_bytes = static_cast<uint64_t>(N) * (K / 32);
    std::vector<uint8_t> packed(packed_expert_bytes);
    std::vector<uint8_t> scales(scale_expert_bytes);
    st.read_raw_slice(weight_key, static_cast<uint64_t>(expert_idx) * packed_expert_bytes, packed_expert_bytes, packed.data());
    st.read_raw_slice(scale_key, static_cast<uint64_t>(expert_idx) * scale_expert_bytes, scale_expert_bytes, scales.data());

    W_out.resize(static_cast<size_t>(N) * K);
    const int blocks_per_row = K / 32;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) {
        const uint8_t* p_row = packed.data() + static_cast<size_t>(r) * (K / 2);
        const uint8_t* s_row = scales.data() + static_cast<size_t>(r) * blocks_per_row;
        float* dst = W_out.data() + static_cast<size_t>(r) * K;
        for (int b = 0; b < blocks_per_row; ++b) {
            float sc = e8m0_to_f32(s_row[b]);
            const uint8_t* pb = p_row + b * 16;
            float* db = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = pb[j];
                db[2 * j + 0] = kFp4E2M1Lut[byte & 0x0Fu] * sc;
                db[2 * j + 1] = kFp4E2M1Lut[(byte >> 4) & 0x0Fu] * sc;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Simulated FP8 E4M3 (per-128-channel or per-row dynamic scale) for Dense Comparison
// ---------------------------------------------------------------------------

inline float quant_dequant_fp8_e4m3_val(float x) {
    // IEEE-like FP8 E4M3FN: max normal = 448.0, bias = 7, 3 mantissa bits
    if (x == 0.0f) return 0.0f;
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float a = std::fabs(x);
    if (a >= 448.0f) return sign * 448.0f;
    if (a < 0.001953125f) return 0.0f;  // < 2^-9
    if (a < 0.015625f) {
        // subnormal: step = 2^-9
        float q = std::round(a * 512.0f) / 512.0f;
        return sign * q;
    }
    int exp;
    float mant = std::frexp(a, &exp);  // a = mant * 2^exp, mant in [0.5, 1.0)
    // 3 mantissa bits -> 8 steps in [0.5, 1.0), i.e. round(mant * 16) / 16
    float qmant = std::round(mant * 16.0f) / 16.0f;
    float q = std::ldexp(qmant, exp);
    if (q > 448.0f) q = 448.0f;
    return sign * q;
}

inline void quant_dequant_fp8_e4m3_block128(const float* src, float* dst, int N, int K) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) {
        const float* s = src + static_cast<size_t>(r) * K;
        float* d = dst + static_cast<size_t>(r) * K;
        for (int c = 0; c < K; c += 128) {
            int len = std::min(128, K - c);
            float amax = 0.0f;
            for (int j = 0; j < len; ++j) amax = std::max(amax, std::fabs(s[c + j]));
            float sc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
            float inv = 1.0f / sc;
            for (int j = 0; j < len; ++j) {
                d[c + j] = quant_dequant_fp8_e4m3_val(s[c + j] * inv) * sc;
            }
        }
    }
}

}  // namespace mirage::ergo
