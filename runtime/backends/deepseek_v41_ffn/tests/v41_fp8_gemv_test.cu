// Bit-exact gate for mirage_deepseek_v41_fp8_gemv_m1 (cuda/fp8_gemv_m1.cu)
// against the admitted V4.1 TileLang fp8_gemm_kernel__kernel cubins at
// tokens == 1, for every shape the V4.1 Plugin launches: shared_up (gate and
// up), shared_down, q_a, q_b, kv, wo_b, index_q and engram_wkv. The cubins are
// read from the admission evidence tree (--evidence=DIR or
// MIRAGE_V41_EVIDENCE_DIR) or from one flat directory of <name>.cubin files
// (--cubins=DIR or MIRAGE_V41_FP8_GEMM_CUBINS), and their SHA-256 must equal
// the legacy pins or source-mode hashes bound to the generated embeddings. Inputs are generated on the device:
// random, E4M3 edge encodings (NaN, +-448, +-0, subnormals), outliers,
// zero/subnormal-heavy operands, exact cancellation, and UE8M0 scales from
// ordinary through 0x00/0xff to fp32 underflow and overflow. Every BF16 output
// bit must match (zero tolerance) and nothing outside C[0, 0:n] may be
// written. A Plugin-level check then runs the V4.1 shared-expert Resident node
// (quant, gate/up, SwiGLU, quant, down) through resident_plugin() twice, once
// with the twin and once with MIRAGE_V41_AOT_FP8_GEMM=1, on identical inputs
// and weights: the BF16 outputs must be byte-identical. --bench adds L2-cold
// per-launch medians (B rotated over >= 128 MiB of weight copies) for the AOT
// cubin and the twin, and per-launch times of both shared-expert instances.
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"

#ifdef MIRAGE_V41_AOT_SOURCE_MODE
#include "deepseek_v41_ffn_shared_up.hpp"
#include "deepseek_v41_ffn_shared_down.hpp"
#include "deepseek_v41_ffn_q_a.hpp"
#include "deepseek_v41_ffn_q_b.hpp"
#include "deepseek_v41_ffn_kv.hpp"
#include "deepseek_v41_ffn_wo_b.hpp"
#include "deepseek_v41_ffn_index_q.hpp"
#include "deepseek_v41_ffn_engram_wkv.hpp"
#endif

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v41_fp8_gemv_m1(
    const void*, const void*, void*, const void*, const void*, int, int,
    cudaStream_t);

namespace {

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) {
    const char* name = nullptr;
    cuGetErrorName(status, &name);
    throw std::runtime_error(std::string(what) + ": " + (name ? name : "CUresult"));
  }
}

// ---- SHA-256 (FIPS 180-4), for pinning the cubin images -------------------
std::string sha256_hex(const std::vector<unsigned char>& data) {
  static constexpr std::array<std::uint32_t, 64> k{
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
      0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
      0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
      0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
      0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
      0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
      0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
      0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
      0xc67178f2};
  std::array<std::uint32_t, 8> h{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::vector<unsigned char> message(data);
  const std::uint64_t bits = static_cast<std::uint64_t>(data.size()) * 8;
  message.push_back(0x80);
  while (message.size() % 64 != 56) message.push_back(0);
  for (int shift = 56; shift >= 0; shift -= 8)
    message.push_back(static_cast<unsigned char>(bits >> shift));
  const auto rotr = [](std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
  for (std::size_t offset = 0; offset < message.size(); offset += 64) {
    std::array<std::uint32_t, 64> w{};
    for (int i = 0; i < 16; ++i)
      w[i] = static_cast<std::uint32_t>(message[offset + 4 * i]) << 24 |
             static_cast<std::uint32_t>(message[offset + 4 * i + 1]) << 16 |
             static_cast<std::uint32_t>(message[offset + 4 * i + 2]) << 8 |
             static_cast<std::uint32_t>(message[offset + 4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    auto v = h;
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t s1 = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
      const std::uint32_t choose = (v[4] & v[5]) ^ (~v[4] & v[6]);
      const std::uint32_t t1 = v[7] + s1 + choose + k[i] + w[i];
      const std::uint32_t s0 = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
      const std::uint32_t majority = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
      v = {t1 + s0 + majority, v[0], v[1], v[2], v[3] + t1, v[4], v[5], v[6]};
    }
    for (int i = 0; i < 8; ++i) h[i] += v[i];
  }
  std::string hex;
  for (const auto word : h) {
    char buffer[9];
    std::snprintf(buffer, sizeof(buffer), "%08x", word);
    hex += buffer;
  }
  return hex;
}

// ---- Shapes the V4.1 Plugin launches (tokens == 1) ---------------------------
struct Shape {
  const char* name;
  const char* evidence_path;  // relative to the admission evidence root
  const char* sha256;         // pinned in runtime/backends/deepseek_v41_ffn/CMakeLists.txt
  int n, k;
  int launches_per_token;     // decode launches per token (40 layers), for the report
};
constexpr std::array<Shape, 8> shapes{{
    {"shared_up", "native-layer0-ffn/cubins/shared_up.cubin",
     "613dc94612424bea44f6b2174be28ee54355c811bddab9febbad2846e656114b", 2304, 5120, 80},
    {"shared_down", "native-layer0-ffn/cubins/shared_down.cubin",
     "61b612ad5abb7439596bf0dded153b1804d5156b477ea3bbeb2de44fa553fd01", 5120, 2304, 40},
    {"q_a", "native-layer0-full/cubins/q_a.cubin",
     "8caaff82712735d27f815f18631e29d01b413ccd121ffa76edea22508aaa9953", 1280, 5120, 40},
    {"q_b", "native-layer0-full/cubins/q_b.cubin",
     "b982ea67650c86ac7598540a728863357c37a05782d65f6f6df3333543bd26de", 16384, 1280, 80},
    {"kv", "native-layer0-full/cubins/kv.cubin",
     "6e808a3233cac31691d3b94ce1082eae17c2cdff7c4771388eb49af10bb167cb", 512, 5120, 40},
    {"wo_b", "native-layer0-full/cubins/wo_b.cubin",
     "7d8a18a4d9fc541dd51566f6f1828daa29847696ccaebb6f6deaf2a187d6297f", 5120, 4096, 80},
    {"index_q", "native-layer24-reindex/aot/cubins/index_q.cubin",
     "619692bfc1887df9b5b7e6598e6bef117b0e51705dda746445798de431ac7835", 2048, 1280, 0},
    {"engram_wkv", "native-engram-gate/cubins/wkv.cubin",
     "01ef9c5d77b557cc2d0070178e6c94dea11ed2b6a58e111c11ecf9893b59f440", 25600, 6144, 0},
}};

const char* expected_cubin_sha256(std::size_t shape_index) {
#ifdef MIRAGE_V41_AOT_SOURCE_MODE
  namespace e = mirage::backends::deepseek_v41_ffn::embedded;
  static constexpr std::array<const char*, 8> hashes{{
      e::shared_up_cubin_sha256, e::shared_down_cubin_sha256,
      e::q_a_cubin_sha256, e::q_b_cubin_sha256, e::kv_cubin_sha256,
      e::wo_b_cubin_sha256, e::index_q_cubin_sha256, e::engram_wkv_cubin_sha256}};
  return hashes.at(shape_index);
#else
  return shapes.at(shape_index).sha256;
#endif
}

std::vector<unsigned char> read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open " + path);
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// ---- Device-side input generation -------------------------------------------
__device__ std::uint64_t mix(std::uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
__device__ unsigned finite_e4m3(std::uint64_t r) {
  const unsigned byte = static_cast<unsigned>(r & 0xff);
  return (byte & 0x7f) == 0x7f ? byte & 0xfe : byte;  // NaN -> +-448
}

enum Values : int {
  kRandom = 0,      // uniform finite E4M3
  kSpecial = 1,     // 1/32 edges (+-0, +-448, subnormals, 2^-6) + 1/65536 NaN 0x7f/0xff
  kSpecialFinite = 6,  // the same edges without NaN (a NaN in A poisons every column)
  kOutlier = 2,     // |x| < 2^-3 with 1/256 finite outliers (256 .. 448)
  kSparse = 3,      // 40% +-0, 40% subnormal, 20% finite
  kCancel = 4,      // A: second half of each 32-block = -(first half); B: repeated halves
  kNegativeZero = 5 // every byte 0x80
};
// `row_length` is K (per-row cancellation pattern), `count` total bytes.
__global__ void fill_values(std::uint8_t* out, std::size_t count, int row_length,
                            std::uint64_t seed, int mode, int is_activation) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    std::uint64_t r = mix(seed ^ (i * 0x100000001b3ULL));
    unsigned value = finite_e4m3(r);
    switch (mode) {
      case kSpecial:
      case kSpecialFinite: {
        // A NaN anywhere in a B row makes that column NaN, so NaNs stay rare
        // (a few percent of the columns); the finite edges are frequent.
        constexpr unsigned edge[10] = {0x00, 0x80, 0x7e, 0xfe, 0x01, 0x81, 0x08, 0x88, 0x07, 0x87};
        if ((r >> 40) % 32 == 0) value = edge[(r >> 48) % 10];
        if (mode == kSpecial && (r >> 32) % 65536 == 0) value = (r >> 56) % 2 ? 0x7f : 0xff;
        break;
      }
      case kOutlier: {
        const unsigned sign = static_cast<unsigned>(r >> 8) & 0x80;
        value = sign | (static_cast<unsigned>(r >> 16) % 4) << 3 | (static_cast<unsigned>(r >> 24) & 7);
        if ((r >> 40) % 256 == 0)
          value = (r >> 50) % 2 ? (sign | 0x7e) : (sign | 0x78 | static_cast<unsigned>(r >> 56) % 7);
        break;
      }
      case kSparse: {
        const unsigned pick = static_cast<unsigned>((r >> 40) % 10);
        const unsigned sign = static_cast<unsigned>(r >> 8) & 0x80;
        if (pick < 4) value = sign;
        else if (pick < 8) value = sign | (1 + static_cast<unsigned>(r >> 16) % 7);
        break;
      }
      case kCancel: {
        // Position inside the row and inside its 32-wide K block.
        const std::size_t column = i % static_cast<std::size_t>(row_length);
        const std::size_t within = column % 32;
        if (within >= 16) {
          const std::size_t twin = i - 16;
          const std::uint64_t r2 = mix(seed ^ (twin * 0x100000001b3ULL));
          value = finite_e4m3(r2);
          if (is_activation) value ^= 0x80;
        }
        break;
      }
      case kNegativeZero:
        value = 0x80;
        break;
      default:
        break;
    }
    out[i] = static_cast<std::uint8_t>(value);
  }
}

enum Scales : int {
  kNormal = 0,     // 2^-7 .. 2^7
  kWide = 1,       // 2^-27 .. 2^27
  kExtremeA = 2,   // ~8%: 0x00 (2^-127), 0x01, 0x02, 2^97, 2^113 (finite products)
  kExtremeB = 3,   // same plus ~0.2% 0xfd/0xfe (overflow) and ~0.1% 0xff (NaN)
  kTinyA = 4,      // 2^-126 .. 2^-115: t = C*sa small, sometimes FP32-subnormal
  kTinyB = 5,      // 2^-47 .. 2^-27: acc lands in the FP32/BF16 subnormal range
  kHuge = 6,       // ~0.4% 2^103 .. 2^127 (+-inf per column, inf - inf = NaN)
};
__global__ void fill_scales(std::uint8_t* out, std::size_t count, std::uint64_t seed,
                            int mode) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::uint64_t r = mix(seed ^ (i * 0x9e3779b97f4a7c15ULL));
    unsigned e = 120 + static_cast<unsigned>(r % 15);
    const unsigned pick = static_cast<unsigned>((r >> 32) % 1024);
    switch (mode) {
      case kWide: e = 100 + static_cast<unsigned>(r % 55); break;
      case kExtremeA:
      case kExtremeB: {
        constexpr unsigned edge[5] = {0x00, 0x01, 0x02, 0xe0, 0xf0};
        e = 118 + static_cast<unsigned>(r % 19);
        if (pick < 80) e = edge[(r >> 48) % 5];
        if (mode == kExtremeB && pick < 3) e = pick == 0 ? 0xff : 0xfc + pick;  // NaN, 0xfd, 0xfe
        break;
      }
      case kTinyA: e = 1 + static_cast<unsigned>(r % 12); break;
      case kTinyB: e = 80 + static_cast<unsigned>(r % 21); break;
      case kHuge: if (pick < 4) e = 230 + static_cast<unsigned>(r % 25); break;
      default: break;
    }
    out[i] = static_cast<std::uint8_t>(e);
  }
}

struct Buffer {
  void* data{};
  std::size_t bytes{};
  explicit Buffer(std::size_t size) : bytes(size) { check(cudaMalloc(&data, size), "cudaMalloc"); }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  std::uint8_t* bytes_ptr() const { return static_cast<std::uint8_t*>(data); }
  CUdeviceptr ptr() const { return reinterpret_cast<CUdeviceptr>(data); }
};

constexpr std::size_t guard_bytes = 256;
constexpr int aot_threads = 128;
constexpr unsigned aot_shared_bytes = 10240;

void launch_aot(CUfunction aot, const Shape& shape, CUdeviceptr a, CUdeviceptr b,
                CUdeviceptr c, CUdeviceptr sa, CUdeviceptr sb, cudaStream_t stream) {
  int tokens = 1;
  std::array<void*, 6> args{&a, &b, &c, &sa, &sb, &tokens};
  check(cuLaunchKernel(aot, static_cast<unsigned>(shape.n / 128), 1, 1, aot_threads, 1, 1,
                       aot_shared_bytes, reinterpret_cast<CUstream>(stream), args.data(),
                       nullptr),
        "AOT fp8_gemm_kernel__kernel");
}

struct Case {
  const char* label;
  int a_values, b_values, a_scales, b_scales;
};
constexpr std::array<Case, 12> cases{{
    {"random", kRandom, kRandom, kNormal, kNormal},
    {"random wide scales", kRandom, kRandom, kWide, kWide},
    {"edge encodings + extreme scales", kSpecialFinite, kSpecial, kExtremeA, kExtremeB},
    {"outliers", kOutlier, kOutlier, kNormal, kWide},
    {"zero/subnormal operands", kSparse, kSparse, kNormal, kNormal},
    {"subnormal operands + tiny scales", kSparse, kRandom, kTinyA, kTinyB},
    {"fp32 underflow scales", kRandom, kRandom, kTinyA, kTinyB},
    {"fp32 overflow scales", kRandom, kSpecial, kNormal, kHuge},
    {"exact cancellation", kCancel, kCancel, kWide, kNormal},
    {"negative-zero activation", kNegativeZero, kRandom, kNormal, kNormal},
    {"outliers + extreme scales", kOutlier, kSpecial, kExtremeA, kExtremeB},
    {"NaN/edge activation", kSpecial, kRandom, kNormal, kNormal},
}};

struct Tally {
  std::size_t cases{}, failed_cases{}, values{}, mismatched{}, guard_violations{};
  std::size_t nan_outputs{}, inf_outputs{}, zero_outputs{}, subnormal_outputs{};
};

void fill(const Buffer& buffer, std::size_t count, int row_length, std::uint64_t seed,
          int mode, bool activation, cudaStream_t stream) {
  fill_values<<<1024, 256, 0, stream>>>(buffer.bytes_ptr(), count, row_length, seed, mode,
                                        activation ? 1 : 0);
  check(cudaGetLastError(), "fill_values");
}
void fill_scale(const Buffer& buffer, std::size_t count, std::uint64_t seed, int mode,
                cudaStream_t stream) {
  fill_scales<<<64, 256, 0, stream>>>(buffer.bytes_ptr(), count, seed, mode);
  check(cudaGetLastError(), "fill_scales");
}

// TP4 shapes (one rank of world 4), on the case's data after the TP2 check:
//   q_b / index_q: N only. The twin at N / 2 (8,192 / 1,024 columns) over each
//     half of B equals the cubin's columns of that half (a column's chain does
//     not depend on N).
//   wo_b: K = 2,048. No cubin of that K is admitted (aot/tp4_shapes.md), so the
//     K = 4,096 cubin runs with A and B zero and both scales 1.0 on K blocks
//     64..127: its extra steps are acc = FFMA(1, FMUL(1, +0), acc) = acc + (+0),
//     so every column equals the K = 2,048 chain except that a -0 result becomes
//     +0. The twin at K = 2,048 on the first halves must match bit for bit, -0
//     versus the cubin's +0 counted separately (allowed).
void run_tp4(const Shape& shape, CUfunction aot, const Case& item, cudaStream_t stream, Buffer& a,
             Buffer& b, Buffer& sa, Buffer& sb, Buffer& ref, Buffer& got,
             const std::vector<std::uint8_t>& expected, Tally& tally) {
  const std::size_t n = static_cast<std::size_t>(shape.n), k = static_cast<std::size_t>(shape.k);
  const bool n_only = (shape.n == 16384 || shape.n == 2048) && shape.k == 1280;
  const bool wo_b = shape.n == 5120 && shape.k == 4096;
  if (!n_only && !wo_b) return;
  std::size_t bad = 0, signed_zero = 0;
  if (n_only) {
    const std::size_t half = n / 2;
    check(cudaMemsetAsync(got.data, 0x5a, n * 2, stream), "memset got");
    for (std::size_t r = 0; r < 2; ++r)
      check(mirage_deepseek_v41_fp8_gemv_m1(a.data, b.bytes_ptr() + r * half * k,
                                            got.bytes_ptr() + r * half * 2, sa.data,
                                            sb.bytes_ptr() + r * (half / 32) * (k / 32),
                                            static_cast<int>(half), shape.k, stream),
            "TP4 twin (N / 2)");
    check(cudaStreamSynchronize(stream), "TP4 N case");
    std::vector<std::uint8_t> actual(n * 2);
    check(cudaMemcpy(actual.data(), got.data, n * 2, cudaMemcpyDeviceToHost), "download");
    for (std::size_t i = 0; i < n * 2; i += 2)
      bad += std::memcmp(&actual[i], &expected[i], 2) != 0;
  } else {
    const std::size_t kh = k / 2, blocks = k / 32, blocks_h = kh / 32;
    // Mask K blocks 64..127: A and B zero, scales 1.0 (UE8M0 0x7f).
    check(cudaMemsetAsync(a.bytes_ptr() + kh, 0, kh, stream), "mask A");
    check(cudaMemset2DAsync(b.bytes_ptr() + kh, k, 0, kh, n, stream), "mask B");
    check(cudaMemsetAsync(sa.bytes_ptr() + blocks_h, 0x7f, blocks - blocks_h, stream), "mask sa");
    check(cudaMemset2DAsync(sb.bytes_ptr() + blocks_h, blocks, 0x7f, blocks - blocks_h, n / 32, stream),
          "mask sb");
    // The first halves as a K = 2,048 problem.
    Buffer b2(n * kh), sb2(n / 32 * blocks_h);
    check(cudaMemcpy2DAsync(b2.data, kh, b.data, k, kh, n, cudaMemcpyDeviceToDevice, stream), "B half");
    check(cudaMemcpy2DAsync(sb2.data, blocks_h, sb.data, blocks, blocks_h, n / 32, cudaMemcpyDeviceToDevice,
                            stream),
          "sb half");
    launch_aot(aot, shape, a.ptr(), b.ptr(), ref.ptr(), sa.ptr(), sb.ptr(), stream);
    check(cudaMemsetAsync(got.data, 0x5a, n * 2, stream), "memset got");
    check(mirage_deepseek_v41_fp8_gemv_m1(a.data, b2.data, got.data, sa.data, sb2.data, shape.n,
                                          static_cast<int>(kh), stream),
          "TP4 twin (K 2048)");
    check(cudaStreamSynchronize(stream), "TP4 K case");
    std::vector<std::uint16_t> want(n), have(n);
    check(cudaMemcpy(want.data(), ref.data, n * 2, cudaMemcpyDeviceToHost), "download");
    check(cudaMemcpy(have.data(), got.data, n * 2, cudaMemcpyDeviceToHost), "download");
    for (std::size_t i = 0; i < n; ++i) {
      if (have[i] == want[i]) continue;
      if (have[i] == 0x8000 && want[i] == 0x0000) ++signed_zero;
      else ++bad;
    }
  }
  if (bad != 0)
    std::printf("    TP4 MISMATCH %s [%s]: %zu columns%s\n", shape.name, item.label, bad,
                wo_b ? " (K 2048 vs masked K 4096 cubin)" : " (N / 2 twin vs cubin)");
  tally.values += n;
  tally.mismatched += bad;
  ++tally.cases;
  tally.failed_cases += bad != 0;
  if (signed_zero != 0)
    std::printf("    TP4 %s [%s]: %zu -0 columns (+0 in the masked cubin, allowed)\n", shape.name,
                item.label, signed_zero);
}

void run_case(const Shape& shape, CUfunction aot, const Case& item, std::uint64_t seed,
              cudaStream_t stream, Buffer& a, Buffer& b, Buffer& sa, Buffer& sb, Buffer& ref,
              Buffer& got, Tally& tally) {
  const std::size_t n = static_cast<std::size_t>(shape.n), k = static_cast<std::size_t>(shape.k);
  fill(a, k, shape.k, seed * 7 + 1, item.a_values, true, stream);
  fill(b, n * k, shape.k, seed * 7 + 2, item.b_values, false, stream);
  fill_scale(sa, k / 32, seed * 7 + 3, item.a_scales, stream);
  fill_scale(sb, n / 32 * (k / 32), seed * 7 + 4, item.b_scales, stream);
  const std::size_t out_bytes = n * 2 + guard_bytes;
  check(cudaMemsetAsync(ref.data, 0xa5, out_bytes, stream), "memset ref");
  check(cudaMemsetAsync(got.data, 0x5a, out_bytes, stream), "memset got");
  launch_aot(aot, shape, a.ptr(), b.ptr(), ref.ptr(), sa.ptr(), sb.ptr(), stream);
  // shared_up / shared_down also run as the two TP2 column halves the
  // MIRAGE_V41_COLSPLIT4_SHARED_SPLIT path launches (B rows and B scale rows offset,
  // C offset); their concatenation must equal the cubin's full output too.
  const bool split = (shape.k == 5120 && shape.n == 2304) || (shape.k == 2304 && shape.n == 5120);
  if (split && (seed & 1) != 0) {
    const std::size_t half = n / 2;
    for (std::size_t r = 0; r < 2; ++r)
      check(mirage_deepseek_v41_fp8_gemv_m1(
                a.data, b.bytes_ptr() + r * half * k, got.bytes_ptr() + r * half * 2, sa.data,
                sb.bytes_ptr() + r * (half / 32) * (k / 32), static_cast<int>(half),
                shape.k, stream),
            "twin half launch");
  } else {
    check(mirage_deepseek_v41_fp8_gemv_m1(a.data, b.data, got.data, sa.data, sb.data, shape.n,
                                          shape.k, stream),
          "twin launch");
  }
  check(cudaStreamSynchronize(stream), "case");
  std::vector<std::uint8_t> expected(out_bytes), actual(out_bytes);
  check(cudaMemcpy(expected.data(), ref.data, out_bytes, cudaMemcpyDeviceToHost), "download");
  check(cudaMemcpy(actual.data(), got.data, out_bytes, cudaMemcpyDeviceToHost), "download");
  std::size_t bad = 0, guard = 0;
  for (std::size_t i = 0; i < n; ++i) {
    std::uint16_t x, y;
    std::memcpy(&x, &expected[2 * i], 2);
    std::memcpy(&y, &actual[2 * i], 2);
    if (x != y) {
      if (bad < 4)
        std::printf("    MISMATCH %s [%s] column %zu: aot 0x%04x twin 0x%04x\n", shape.name,
                    item.label, i, x, y);
      ++bad;
    }
    const unsigned exponent = (x >> 7) & 0xff, mantissa = x & 0x7f;
    tally.nan_outputs += exponent == 0xff && mantissa != 0;
    tally.inf_outputs += exponent == 0xff && mantissa == 0;
    tally.zero_outputs += exponent == 0 && mantissa == 0;
    tally.subnormal_outputs += exponent == 0 && mantissa != 0;
  }
  for (std::size_t i = n * 2; i < out_bytes; ++i) {
    guard += actual[i] != 0x5a;
    guard += expected[i] != 0xa5;
  }
  tally.values += n;
  tally.mismatched += bad;
  tally.guard_violations += guard;
  ++tally.cases;
  tally.failed_cases += (bad != 0 || guard != 0);
  run_tp4(shape, aot, item, stream, a, b, sa, sb, ref, got, expected, tally);
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2;
  return values.size() % 2 ? values[middle] : 0.5 * (values[middle - 1] + values[middle]);
}

// L2-cold timing: B (and its scales) rotate over `copies` images totalling at
// least 128 MiB, so every launch streams its weights from DRAM. Each launch is
// bracketed by events and followed by a sync; AOT and twin alternate.
void bench(const Shape& shape, CUfunction aot, cudaStream_t stream, Buffer& a, Buffer& sa,
           Buffer& out, int launches) {
  const std::size_t weight = static_cast<std::size_t>(shape.n) * shape.k;
  const std::size_t scale = static_cast<std::size_t>(shape.n / 32) * (shape.k / 32);
  const std::size_t scale_stride = (scale + 255) / 256 * 256;
  const std::size_t copies = std::max<std::size_t>(3, ((128ULL << 20) + weight - 1) / weight + 1);
  Buffer pool(weight * copies), scales(scale_stride * copies);
  fill(pool, weight * copies, shape.k, 0xbe9c11ULL + shape.n, kRandom, false, stream);
  fill_scale(scales, scale_stride * copies, 0x5ca1eULL + shape.k, kNormal, stream);
  fill(a, static_cast<std::size_t>(shape.k), shape.k, 0xacULL, kRandom, true, stream);
  fill_scale(sa, static_cast<std::size_t>(shape.k / 32), 0x5aULL, kNormal, stream);
  check(cudaStreamSynchronize(stream), "bench fill");
  cudaEvent_t start{}, stop{};
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  std::size_t index = 0;
  const auto run = [&](bool twin) {
    const std::size_t image = index++ % copies;
    const CUdeviceptr b = pool.ptr() + image * weight;
    const CUdeviceptr sb = scales.ptr() + image * scale_stride;
    if (twin)
      check(mirage_deepseek_v41_fp8_gemv_m1(a.data, reinterpret_cast<const void*>(b), out.data,
                                            sa.data, reinterpret_cast<const void*>(sb),
                                            shape.n, shape.k, stream),
            "twin");
    else
      launch_aot(aot, shape, a.ptr(), b, out.ptr(), sa.ptr(), sb, stream);
  };
  for (int i = 0; i < 6; ++i) run(i % 2 == 1);
  check(cudaStreamSynchronize(stream), "bench warmup");
  std::vector<double> aot_us, twin_us;
  for (int i = 0; i < 2 * launches; ++i) {
    const bool twin = i % 2 == 1;
    check(cudaEventRecord(start, stream), "record");
    run(twin);
    check(cudaEventRecord(stop, stream), "record");
    check(cudaEventSynchronize(stop), "sync");
    float ms = 0.0F;
    check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
    (twin ? twin_us : aot_us).push_back(1000.0 * ms);
  }
  check(cudaEventDestroy(start), "event");
  check(cudaEventDestroy(stop), "event");
  const double aot_median = median(aot_us), twin_median = median(twin_us);
  std::printf(
      "BENCH %-11s n=%5d k=%4d weights=%6.2f MB copies=%zu | AOT (%3d CTAs) %8.2f us %6.1f GB/s | "
      "twin %8.2f us %6.1f GB/s | x%.2f | %d launches/token -> %+.3f ms/token\n",
      shape.name, shape.n, shape.k, weight / 1e6, copies, shape.n / 128, aot_median,
      weight / aot_median / 1e3, twin_median, weight / twin_median / 1e3,
      aot_median / twin_median, shape.launches_per_token,
      shape.launches_per_token * (twin_median - aot_median) / 1000.0);
}


// ---- Plugin-level A/B: the shared-expert node with and without the twin ----
struct SharedProbeResult {
  std::size_t cases{}, values{}, mismatched{};
  double twin_us{}, aot_us{};
};

SharedProbeResult shared_expert_probe(cudaStream_t stream, int cases_to_run, bool timing) {
  namespace native = mirage::backends::deepseek_v41_ffn;
  using mirage::ScalarType;
  constexpr std::int64_t hidden = 5120, intermediate = 2304;
  const auto& plugin = native::resident_plugin();
  const mirage::RuntimeTensorDescriptorV1 input{
      "shared.input", hidden * 2, ScalarType::bf16, 2, {1, hidden, 0, 0}, {hidden, 1, 0, 0}};
  const mirage::RuntimeTensorDescriptorV1 output{
      "shared.output", hidden * 2, ScalarType::bf16, 2, {1, hidden, 0, 0}, {hidden, 1, 0, 0}};
  // [gate W, gate S, down W, down S, up W, up S] as the Plugin validates them.
  constexpr std::array<std::int64_t, 6> rows{intermediate, 72, hidden, 160, intermediate, 72};
  constexpr std::array<std::int64_t, 6> columns{hidden, 160, intermediate, 72, hidden, 160};
  std::array<mirage::ResidentOperandDescriptorV1, 6> operands{};
  for (std::size_t i = 0; i < 6; ++i)
    operands[i] = {"shared.operand", 0, static_cast<std::size_t>(rows[i] * columns[i]),
                   i % 2 == 0 ? ScalarType::fp8_e4m3 : ScalarType::uint8, 2,
                   {rows[i], columns[i], 0, 0}, {columns[i], 1, 0, 0}};
  const mirage::ResidentNodeDescriptorV1 node{
      "shared", "deepseek_v41.fp8_shared_expert.v1", "sm_121", 32000, 256, &input, 1,
      &output, 1, nullptr, 0, operands.data(), operands.size()};
  const mirage::ResidentNodeDescriptorV1* nodes[] = {&node};
  CUcontext context{};
  check(cuCtxGetCurrent(&context), "current context");
  static const int anchor = 0;
  native::ActivationInput activation{};
  activation.expected_context = context;
  activation.context_owner = std::shared_ptr<const void>(&anchor, [](const void*) {});
  // The environment switch is read when an instance is created.
  const char* previous = std::getenv("MIRAGE_V41_AOT_FP8_GEMM");
  const std::string saved = previous ? previous : "";
  const char* reason = nullptr;
  unsetenv("MIRAGE_V41_AOT_FP8_GEMM");
  void* twin = plugin.create(&activation, nodes, 1, &reason);
  setenv("MIRAGE_V41_AOT_FP8_GEMM", "1", 1);
  void* aot = plugin.create(&activation, nodes, 1, &reason);
  if (previous) setenv("MIRAGE_V41_AOT_FP8_GEMM", saved.c_str(), 1);
  else unsetenv("MIRAGE_V41_AOT_FP8_GEMM");
  if (twin == nullptr || aot == nullptr)
    throw std::runtime_error(std::string("shared-expert Plugin instance: ") +
                             (reason ? reason : "create failed"));
  std::array<std::unique_ptr<Buffer>, 6> weights;
  for (std::size_t i = 0; i < 6; ++i)
    weights[i] = std::make_unique<Buffer>(static_cast<std::size_t>(rows[i] * columns[i]));
  Buffer x(hidden * 2), y_twin(hidden * 2), y_aot(hidden * 2), workspace(32000);
  SharedProbeResult result;
  std::vector<std::uint16_t> host_x(hidden);
  std::vector<std::uint16_t> host_twin(hidden), host_aot(hidden);
  const auto launch = [&](void* instance, Buffer& y) {
    const void* inputs[] = {x.data};
    void* outputs[] = {y.data};
    const void* resident[6];
    for (std::size_t i = 0; i < 6; ++i) resident[i] = weights[i]->data;
    const mirage::ResidentLaunchV1 request{&node, inputs, outputs, nullptr, resident,
                                           workspace.data, 1, 1, 0, stream};
    if (plugin.launch(instance, &request) != 0)
      throw std::runtime_error("shared-expert Plugin launch failed");
  };
  for (int item = 0; item < cases_to_run; ++item) {
    const std::uint64_t seed = 0x5a4ed0ULL + static_cast<std::uint64_t>(item) * 97;
    for (std::size_t i = 0; i < 6; ++i) {
      const auto count = static_cast<std::size_t>(rows[i] * columns[i]);
      if (i % 2 == 0) fill(*weights[i], count, static_cast<int>(columns[i]), seed + i,
                           item == 1 ? kSpecial : kRandom, false, stream);
      else fill_scale(*weights[i], count, seed + i, kNormal, stream);
    }
    // BF16 activations: sign, exponent 2^-8 .. 2^7, random mantissa.
    std::uint64_t state = seed;
    for (auto& value : host_x) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      const auto bits = static_cast<unsigned>(state >> 33);
      value = static_cast<std::uint16_t>((bits & 0x8000) | ((119 + (bits >> 7) % 16) << 7) |
                                         (bits & 0x7f));
    }
    check(cudaStreamSynchronize(stream), "probe fill");
    check(cudaMemcpy(x.data, host_x.data(), hidden * 2, cudaMemcpyHostToDevice), "probe upload");
    check(cudaMemsetAsync(y_twin.data, 0x5a, hidden * 2, stream), "memset");
    check(cudaMemsetAsync(y_aot.data, 0xa5, hidden * 2, stream), "memset");
    launch(twin, y_twin);
    launch(aot, y_aot);
    check(cudaStreamSynchronize(stream), "probe run");
    check(cudaMemcpy(host_twin.data(), y_twin.data, hidden * 2, cudaMemcpyDeviceToHost), "d2h");
    check(cudaMemcpy(host_aot.data(), y_aot.data, hidden * 2, cudaMemcpyDeviceToHost), "d2h");
    std::size_t bad = 0;
    for (std::int64_t i = 0; i < hidden; ++i) bad += host_twin[i] != host_aot[i];
    ++result.cases;
    result.values += hidden;
    result.mismatched += bad;
  }
  if (timing) {
    cudaEvent_t start{}, stop{};
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
    std::vector<double> twin_us, aot_us;
    for (int i = 0; i < 40; ++i) {
      const bool use_twin = i % 2 == 0;
      check(cudaEventRecord(start, stream), "record");
      launch(use_twin ? twin : aot, use_twin ? y_twin : y_aot);
      check(cudaEventRecord(stop, stream), "record");
      check(cudaEventSynchronize(stop), "sync");
      float ms = 0.0F;
      check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
      if (i >= 4) (use_twin ? twin_us : aot_us).push_back(1000.0 * ms);
    }
    check(cudaEventDestroy(start), "event");
    check(cudaEventDestroy(stop), "event");
    result.twin_us = median(twin_us);
    result.aot_us = median(aot_us);
  }
  plugin.destroy(twin);
  plugin.destroy(aot);
  return result;
}

}  // namespace

int main(int argc, char** argv) try {
  int repeats = 2, launches = 25, plugin_cases = 3;
  bool timing = false;
  std::string evidence, flat, only;
  if (const char* value = std::getenv("MIRAGE_V41_EVIDENCE_DIR")) evidence = value;
  if (const char* value = std::getenv("MIRAGE_V41_FP8_GEMM_CUBINS")) flat = value;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (argument.rfind("--evidence=", 0) == 0) evidence = argument.substr(11);
    else if (argument.rfind("--cubins=", 0) == 0) flat = argument.substr(9);
    else if (argument.rfind("--repeats=", 0) == 0) repeats = std::stoi(argument.substr(10));
    else if (argument.rfind("--launches=", 0) == 0) launches = std::stoi(argument.substr(11));
    else if (argument.rfind("--only=", 0) == 0) only = argument.substr(7);
    else if (argument.rfind("--plugin-cases=", 0) == 0)
      plugin_cases = std::stoi(argument.substr(15));
    else if (argument == "--bench") timing = true;
    else
      throw std::runtime_error(
          "usage: v41_fp8_gemv_test (--evidence=DIR | --cubins=DIR) [--repeats=N] "
          "[--only=NAME] [--plugin-cases=N] [--bench] [--launches=N]");
  }
  if (evidence.empty() && flat.empty())
    throw std::runtime_error(
        "no cubin source: pass --evidence=<deepseek-v41-flash-admission-20260919 dir> or "
        "--cubins=<dir of NAME.cubin>, or set MIRAGE_V41_EVIDENCE_DIR / "
        "MIRAGE_V41_FP8_GEMM_CUBINS");
  check(cuInit(0), "cuInit");
  check(cudaSetDevice(0), "device");
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  bool ok = true;
  std::size_t total_cases = 0, total_values = 0, total_mismatched = 0;
  {
    std::size_t max_nk = 0, max_n = 0, max_k = 0;
    for (const auto& shape : shapes) {
      max_nk = std::max(max_nk, static_cast<std::size_t>(shape.n) * shape.k);
      max_n = std::max(max_n, static_cast<std::size_t>(shape.n));
      max_k = std::max(max_k, static_cast<std::size_t>(shape.k));
    }
    Buffer a(max_k), b(max_nk), sa(max_k / 32), sb(max_nk / 1024);
    Buffer ref(max_n * 2 + guard_bytes), got(max_n * 2 + guard_bytes);
    for (std::size_t s = 0; s < shapes.size(); ++s) {
      const auto& shape = shapes[s];
      if (!only.empty() && only != shape.name) continue;
      const std::string path = flat.empty() ? evidence + "/" + shape.evidence_path
                                            : flat + "/" + shape.name + ".cubin";
      auto image = read_file(path);
      const std::string digest = sha256_hex(image);
      if (digest != expected_cubin_sha256(s))
        throw std::runtime_error(path + ": SHA-256 " + digest + " differs from the expected " +
                                 expected_cubin_sha256(s));
      CUmodule module{};
      CUfunction aot{};
      check(cuModuleLoadData(&module, image.data()), "load cubin");
      check(cuModuleGetFunction(&aot, module, "fp8_gemm_kernel__kernel"), "fp8_gemm entry");
      check(cuFuncSetAttribute(aot, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                               static_cast<int>(aot_shared_bytes)),
            "smem attribute");
      Tally tally;
      for (std::size_t c = 0; c < cases.size(); ++c)
        for (int r = 0; r < repeats; ++r)
          run_case(shape, aot, cases[c], 0x51f0000ULL + s * 0x10000 + c * 0x100 + r, stream,
                   a, b, sa, sb, ref, got, tally);
      std::printf(
          "%-11s n=%5d k=%4d sha256 ok | cases=%zu failed=%zu values=%zu mismatched=%zu "
          "guard_violations=%zu | outputs nan=%zu inf=%zu zero=%zu subnormal=%zu\n",
          shape.name, shape.n, shape.k, tally.cases, tally.failed_cases, tally.values,
          tally.mismatched, tally.guard_violations, tally.nan_outputs, tally.inf_outputs,
          tally.zero_outputs, tally.subnormal_outputs);
      std::fflush(stdout);
      ok = ok && tally.cases > 0 && tally.failed_cases == 0;
      total_cases += tally.cases;
      total_values += tally.values;
      total_mismatched += tally.mismatched;
      if (timing) bench(shape, aot, stream, a, sa, got, launches);
      check(cuModuleUnload(module), "unload");
    }
  }
  if (plugin_cases > 0 && only.empty()) {
    const auto probe = shared_expert_probe(stream, plugin_cases, timing);
    std::printf("plugin shared expert (twin vs MIRAGE_V41_AOT_FP8_GEMM=1): cases=%zu values=%zu "
                "mismatched=%zu\n", probe.cases, probe.values, probe.mismatched);
    if (timing)
      std::printf("BENCH plugin shared expert node per launch (quant, gate, up, SwiGLU, quant, "
                  "down; same 35 MB of weights each launch): AOT %.2f us, twin %.2f us\n",
                  probe.aot_us, probe.twin_us);
    ok = ok && probe.cases > 0 && probe.mismatched == 0;
  }
  check(cudaStreamDestroy(stream), "stream");
  std::printf("V4.1 fp8_gemv_m1 bit-exact gate %s (cases=%zu values=%zu mismatched=%zu)\n",
              ok ? "passed" : "FAILED", total_cases, total_values, total_mismatched);
  std::fflush(stdout);
  return ok ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "v41_fp8_gemv_test: %s\n", error.what());
  return 2;
}
