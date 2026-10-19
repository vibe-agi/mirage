// Bit-exact gate for the V4.1 routed-expert FP4 M=1 twin (cuda/fp4_gemv_m1.cu)
// against the admitted TileLang cubins (gemm_up, gemm_down, quant_hidden,
// quant_swiglu, glue; SHA-256 checked before use):
//   1. single GEMV, gemm_up (N=2304, K=5120) and gemm_down (N=5120, K=2304);
//   2. batched: all 12 gate/up GEMVs of a token in one launch, all 6 down
//      GEMVs (6 activations) in one launch, and the down+combine kernel
//      (per-route BF16 outputs and the ordered FP32 rank0/rank1 sum);
//   3. the whole single-token routed stage exactly as the Plugin runs it
//      (AOT sequence vs. twin sequence incl. in-place weighted SwiGLU and one
//      rows=6 quant_swiglu), final FP32 output compared bit for bit;
//   4. (CMake build) routed_plugin() instances with and without
//      MIRAGE_V41_AOT_FP4_GEMM: launch_routed (tokens=1) and the dual-node
//      launch_routed_owner_subset (both owners, 0-6 routes, random ordinals
//      and expert ids), FP32 output / partial bytes compared.
// Data categories: random, outlier, zero/subnormal input, underflow (outputs
// in the FP32/BF16 subnormal range), overflow (around FLT_MAX / BF16 inf),
// special UE8M0 scales (0 = 2^-127, 1, 2, 253, 254, 255 = NaN) and NaN
// activations; all 16 FP4 codes everywhere. The value classes of the AOT
// outputs are printed per category, and a negative control (one activation
// scale changed for the twin only) must be detected. Zero tolerance.
// Twin code paths: the runtime-API launchers compiled into this binary and,
// when available, the cubin the Plugin embeds (--twin-cubin=FILE or built-in).
// AOT cubins: built-in headers (CMake) or --cubins=DIR / MIRAGE_V41_AOT_CUBIN_DIR.
// --bench: L2-cold medians, per-route AOT (x6, Plugin grids) vs twin.
#include "fp4_gemv_m1.cuh"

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

#ifdef MIRAGE_V41_FP4_TEST_EMBEDDED
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"

#include "deepseek_v41_ffn_fp4_gemv.hpp"
#include "deepseek_v41_ffn_gemm_down.hpp"
#include "deepseek_v41_ffn_gemm_up.hpp"
#include "deepseek_v41_ffn_glue.hpp"
#include "deepseek_v41_ffn_quant_hidden.hpp"
#include "deepseek_v41_ffn_quant_swiglu.hpp"
#endif

extern "C" cudaError_t mirage_v41_fp4_gemv_m1(const void*, const void*, void*,
                                              const void*, const void*, int,
                                              int, cudaStream_t);
extern "C" cudaError_t mirage_v41_fp4_gemv_m1_batched(const MirageV41Fp4Batch*,
                                                      int, int, cudaStream_t);
extern "C" cudaError_t mirage_v41_fp4_down_combine(
    const MirageV41Fp4DownCombine*, cudaStream_t);

namespace {

constexpr int hidden = 5120, inter = 2304;
constexpr std::size_t block_bytes = 18'800'640;
constexpr std::array<std::size_t, 6> block_offsets{
    0, 5'898'240, 6'266'880, 12'165'120, 12'533'760, 18'432'000};

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) {
    const char* text = nullptr;
    cuGetErrorString(status, &text);
    throw std::runtime_error(std::string(what) + ": " + (text ? text : "?"));
  }
}

// ---- SHA-256 (admitted cubin identity) ----
std::string sha256(const std::vector<unsigned char>& data) {
  static constexpr std::uint32_t k[64]{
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
  std::uint32_t h[8]{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                     0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::vector<unsigned char> m(data);
  const std::uint64_t bits = static_cast<std::uint64_t>(data.size()) * 8;
  m.push_back(0x80);
  while (m.size() % 64 != 56) m.push_back(0);
  for (int i = 7; i >= 0; --i) m.push_back(static_cast<unsigned char>(bits >> (8 * i)));
  auto rotr = [](std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
  for (std::size_t off = 0; off < m.size(); off += 64) {
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (std::uint32_t{m[off + 4 * i]} << 24) | (std::uint32_t{m[off + 4 * i + 1]} << 16) |
             (std::uint32_t{m[off + 4 * i + 2]} << 8) | std::uint32_t{m[off + 4 * i + 3]};
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) +
                               ((e & f) ^ (~e & g)) + k[i] + w[i];
      const std::uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  char out[65];
  for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
  return std::string(out, 64);
}

struct Image {
  std::vector<unsigned char> bytes;
};

Image read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot read " + path);
  return {std::vector<unsigned char>(std::istreambuf_iterator<char>(file), {})};
}

struct AotCubins {
  Image quant_hidden, gemm_up, quant_swiglu, gemm_down, glue;
};

AotCubins load_aot(const std::string& directory) {
  AotCubins result;
#ifdef MIRAGE_V41_FP4_TEST_EMBEDDED
  namespace e = mirage::backends::deepseek_v41_ffn::embedded;
  if (directory.empty()) {
    auto copy = [](const unsigned char* data, std::size_t size) {
      return Image{std::vector<unsigned char>(data, data + size)};
    };
    result.quant_hidden = copy(e::quant_hidden_cubin, sizeof(e::quant_hidden_cubin));
    result.gemm_up = copy(e::gemm_up_cubin, sizeof(e::gemm_up_cubin));
    result.quant_swiglu = copy(e::quant_swiglu_cubin, sizeof(e::quant_swiglu_cubin));
    result.gemm_down = copy(e::gemm_down_cubin, sizeof(e::gemm_down_cubin));
    result.glue = copy(e::glue_cubin, sizeof(e::glue_cubin));
  }
#endif
  if (!directory.empty()) {
    result.quant_hidden = read_file(directory + "/quant_hidden.cubin");
    result.gemm_up = read_file(directory + "/gemm_up.cubin");
    result.quant_swiglu = read_file(directory + "/quant_swiglu.cubin");
    result.gemm_down = read_file(directory + "/gemm_down.cubin");
    result.glue = read_file(directory + "/glue.cubin");
  }
  const std::array<std::pair<const Image*, const char*>, 5> pins{{
#ifdef MIRAGE_V41_FP4_TEST_EMBEDDED
      // CMake admits the actual source-build artifacts before embedding them.
      // Their hashes can differ from the historical compiler's cubins below.
      {&result.quant_hidden, e::quant_hidden_cubin_sha256},
      {&result.gemm_up, e::gemm_up_cubin_sha256},
      {&result.quant_swiglu, e::quant_swiglu_cubin_sha256},
      {&result.gemm_down, e::gemm_down_cubin_sha256},
      {&result.glue, e::glue_cubin_sha256},
#else
      {&result.quant_hidden, "0226f36a130d6994569282245a27b891b106754f39e63019a8d682654ceb10f7"},
      {&result.gemm_up, "7c7d2e4bec02a47ba29d2ff0bc8d3f9e59e5259d5e6f69387ade8fbf8e079858"},
      {&result.quant_swiglu, "e2a9f4a1a7721367cdac964092e625f0a3e64a04098f2eff3a53ea40d7f9a9de"},
      {&result.gemm_down, "d4a8e2b263a76b934f6e343d9875cf259e5019815b9157462bfaca66314f9b85"},
      {&result.glue, "1ce80665aab623d5fd951ea018077b4c65820e8fe0f62b0c1e46a995d3b5fed0"},
#endif
  }};
  for (const auto& [image, digest] : pins) {
    if (image->bytes.empty()) throw std::runtime_error("admitted cubins not available (--cubins=DIR)");
    if (sha256(image->bytes) != digest)
      throw std::runtime_error(std::string("admitted cubin SHA-256 differs: expected ") + digest);
  }
  return result;
}

CUfunction function(CUmodule& module, const Image& image, const char* name) {
  if (module == nullptr) check(cuModuleLoadData(&module, image.bytes.data()), "cuModuleLoadData");
  CUfunction result{};
  check(cuModuleGetFunction(&result, module, name), name);
  return result;
}

struct Aot {
  CUmodule modules[5]{};
  CUfunction quant_hidden{}, up{}, quant_swiglu{}, down{};
  CUfunction weighted_swiglu{}, add{}, add_fp32{};
  explicit Aot(const AotCubins& cubins) {
    quant_hidden = function(modules[0], cubins.quant_hidden, "act_quant_kernel__kernel");
    up = function(modules[1], cubins.gemm_up, "fp4_gemm_kernel__kernel");
    quant_swiglu = function(modules[2], cubins.quant_swiglu, "act_quant_kernel__kernel");
    down = function(modules[3], cubins.gemm_down, "fp4_gemm_kernel__kernel");
    weighted_swiglu = function(modules[4], cubins.glue, "deepseek_v41_weighted_swiglu");
    add = function(modules[4], cubins.glue, "deepseek_v41_add_bf16_to_fp32");
    add_fp32 = function(modules[4], cubins.glue, "deepseek_v41_add_fp32");
  }
  ~Aot() {
    for (auto module : modules)
      if (module != nullptr) cuModuleUnload(module);
  }
  // The Plugin's launch_gemm / launch_quant.
  void gemm(CUfunction f, CUdeviceptr a, CUdeviceptr b, CUdeviceptr c, CUdeviceptr sa,
            CUdeviceptr sb, unsigned tiles, cudaStream_t stream) const {
    int rows = 1;
    std::array<void*, 6> args{&a, &b, &c, &sa, &sb, &rows};
    check(cuLaunchKernel(f, tiles, 1, 1, 128, 1, 1, 14336, reinterpret_cast<CUstream>(stream),
                         args.data(), nullptr), "AOT fp4_gemm");
  }
  void quant(CUfunction f, CUdeviceptr x, CUdeviceptr y, CUdeviceptr s, unsigned groups,
             int rows, cudaStream_t stream) const {
    std::array<void*, 4> args{&s, &x, &y, &rows};
    check(cuLaunchKernel(f, (rows + 31) / 32, groups, 1, 128, 1, 1, 2048,
                         reinterpret_cast<CUstream>(stream), args.data(), nullptr), "AOT quant");
  }
  void swiglu(CUdeviceptr gate, CUdeviceptr upv, CUdeviceptr weights, int slot, CUdeviceptr out,
              cudaStream_t stream) const {
    std::array<void*, 5> args{&gate, &upv, &weights, &slot, &out};
    check(cuLaunchKernel(weighted_swiglu, 9, 1, 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(stream),
                         args.data(), nullptr), "AOT weighted_swiglu");
  }
  void add_bf16(CUdeviceptr input, CUdeviceptr acc, cudaStream_t stream) const {
    std::array<void*, 2> args{&input, &acc};
    check(cuLaunchKernel(add, 20, 1, 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(stream),
                         args.data(), nullptr), "AOT add");
  }
  void add_f32(CUdeviceptr input, CUdeviceptr acc, cudaStream_t stream) const {
    std::array<void*, 2> args{&input, &acc};
    check(cuLaunchKernel(add_fp32, 20, 1, 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(stream),
                         args.data(), nullptr), "AOT add_fp32");
  }
};

// Twin entry points: runtime launchers (source) or the Plugin's cubin.
struct Twin {
  const char* name;
  CUmodule module{};
  CUfunction k5120{}, k2304{}, combine{};
  bool cubin{};
  Twin(const char* label, const Image* image) : name(label) {
    if (image == nullptr) return;
    cubin = true;
    check(cuModuleLoadData(&module, image->bytes.data()), "twin cubin");
    check(cuModuleGetFunction(&k5120, module, "mirage_v41_fp4_gemv_m1_k5120"), "k5120");
    check(cuModuleGetFunction(&k2304, module, "mirage_v41_fp4_gemv_m1_k2304"), "k2304");
    check(cuModuleGetFunction(&combine, module, "mirage_v41_fp4_down_combine_k2304"), "combine");
  }
  ~Twin() {
    if (module != nullptr) cuModuleUnload(module);
  }
  Twin(const Twin&) = delete;
  Twin& operator=(const Twin&) = delete;
  void batched(const MirageV41Fp4Batch& batch, int n, int k, cudaStream_t stream) const {
    if (!cubin) {
      check(mirage_v41_fp4_gemv_m1_batched(&batch, n, k, stream), "twin batched");
      return;
    }
    MirageV41Fp4Batch copy = batch;
    int width = n;
    std::array<void*, 2> args{&copy, &width};
    const unsigned grid = static_cast<unsigned>(batch.count * (n / 8) + 3) / 4;
    check(cuLaunchKernel(k == 5120 ? k5120 : k2304, grid, 1, 1, MIRAGE_V41_FP4_GEMV_THREADS, 1, 1,
                         0, reinterpret_cast<CUstream>(stream), args.data(), nullptr),
          "twin cubin batched");
  }
  void single(const void* a, const void* b, void* c, const void* sa, const void* sb, int n, int k,
              cudaStream_t stream) const {
    if (!cubin) {
      check(mirage_v41_fp4_gemv_m1(a, b, c, sa, sb, n, k, stream), "twin single");
      return;
    }
    MirageV41Fp4Batch batch{};
    batch.a[0] = static_cast<const std::uint8_t*>(a);
    batch.sa[0] = static_cast<const std::uint8_t*>(sa);
    batch.b[0] = static_cast<const std::uint8_t*>(b);
    batch.sb[0] = static_cast<const std::uint8_t*>(sb);
    batch.c[0] = static_cast<std::uint16_t*>(c);
    batch.count = 1;
    batched(batch, n, k, stream);
  }
  void down_combine(const MirageV41Fp4DownCombine& p, cudaStream_t stream) const {
    if (!cubin) {
      check(mirage_v41_fp4_down_combine(&p, stream), "twin combine");
      return;
    }
    MirageV41Fp4DownCombine copy = p;
    std::array<void*, 1> args{&copy};
    check(cuLaunchKernel(combine, MIRAGE_V41_FP4_COMBINE_GRID, 1, 1, MIRAGE_V41_FP4_COMBINE_THREADS,
                         1, 1, 0, reinterpret_cast<CUstream>(stream), args.data(), nullptr),
          "twin cubin combine");
  }
};

struct Buffer {
  void* data{};
  std::size_t bytes{};
  explicit Buffer(std::size_t size) : bytes(size) { check(cudaMalloc(&data, size), "cudaMalloc"); }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  CUdeviceptr ptr(std::size_t offset = 0) const {
    return reinterpret_cast<CUdeviceptr>(data) + offset;
  }
  std::uint8_t* u8(std::size_t offset = 0) const { return static_cast<std::uint8_t*>(data) + offset; }
};

// Pageable H2D copies may still be in flight when cudaMemcpy returns, and the
// test stream is non-blocking: wait for the device before any use.
void upload(void* target, const void* source, std::size_t bytes) {
  check(cudaMemcpy(target, source, bytes, cudaMemcpyHostToDevice), "upload");
  check(cudaDeviceSynchronize(), "upload completion");
}

template <class T>
std::vector<T> download(CUdeviceptr source, std::size_t count) {
  std::vector<T> host(count);
  check(cudaMemcpy(host.data(), reinterpret_cast<const void*>(source), count * sizeof(T),
                   cudaMemcpyDeviceToHost), "download");
  return host;
}

// ---- Device data generators (deterministic hash of index and seed) ----
enum class Fill : int {
  fp4_random,        // uniform bytes: every code in both nibbles
  fp4_sparse,        // ~5/8 of the codes +-0, rest random
  fp8_random,        // finite E4M3 (no NaN)
  fp8_special,       // 1/8 edge codes: +-0, subnormals, +-448, min normal (no NaN)
  fp8_nan,           // finite E4M3 with NaN (0x7f/0xff) at 1/8192
  fp8_outlier,       // mostly tiny, some +-448 / large codes
  e8m0_range,        // lo..hi
  e8m0_extreme,      // lo..hi plus 0, 1, 2, 253, 254, 255
  bf16_hidden,       // BF16 in about +-8 with occasional outliers
};

__device__ std::uint64_t mix(std::uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

__global__ void fill_kernel(std::uint8_t* out, std::size_t n, std::uint64_t seed, int mode, int lo,
                            int hi) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::uint64_t r = mix(seed * 0x100000001b3ULL + i);
    unsigned v = static_cast<unsigned>(r & 0xff);
    const unsigned pick = static_cast<unsigned>((r >> 8) & 0xffff);
    switch (static_cast<Fill>(mode)) {
      case Fill::fp4_random: break;
      case Fill::fp4_sparse: {
        unsigned low = v & 0xf, high = v >> 4;
        if ((pick & 7) < 5) low &= 0x8;
        if (((pick >> 3) & 7) < 5) high &= 0x8;
        v = low | (high << 4);
        break;
      }
      case Fill::fp8_random:
        if ((v & 0x7f) == 0x7f) v ^= 0x01;
        break;
      case Fill::fp8_special: {
        constexpr unsigned edge[10]{0x00, 0x80, 0x01, 0x81, 0x07, 0x87, 0x7e, 0xfe, 0x08, 0x88};
        if (pick % 8 == 0) v = edge[(pick >> 3) % 10];
        else if ((v & 0x7f) == 0x7f) v ^= 0x01;
        break;
      }
      case Fill::fp8_nan:
        if ((v & 0x7f) == 0x7f) v ^= 0x01;
        if (pick % 8192 == 0) v = (pick & 0x2000) ? 0xff : 0x7f;
        break;
      case Fill::fp8_outlier:
        if (pick % 64 == 0) v = (pick & 0x100) ? 0xfe : 0x7e;
        else if (pick % 8 == 0) v = (v & 0x80) | 0x70 | (v & 0x0e);
        else v = (v & 0x80) | (v & 0x1f);
        break;
      case Fill::e8m0_range: v = static_cast<unsigned>(lo) + static_cast<unsigned>(r % (hi - lo + 1)); break;
      case Fill::e8m0_extreme: {
        constexpr unsigned edge[6]{0, 1, 2, 253, 254, 255};
        v = pick % 1024 == 0 ? edge[(pick >> 10) % 6]
                          : static_cast<unsigned>(lo) + static_cast<unsigned>(r % (hi - lo + 1));
        break;
      }
      case Fill::bf16_hidden: break;  // handled below
    }
    if (static_cast<Fill>(mode) == Fill::bf16_hidden) {
      if (i % 2 == 0) {
        // Even byte = low half of a BF16: exponent 118..130 (+-2^-9..2^3), outliers 2^6..2^9.
        const unsigned exponent = pick % 97 == 0 ? 133 + (pick >> 7) % 4 : 118 + (pick >> 3) % 13;
        const unsigned bits = ((r >> 40) & 1) << 15 | exponent << 7 | ((r >> 24) & 0x7f);
        out[i] = static_cast<std::uint8_t>(bits & 0xff);
        if (i + 1 < n) out[i + 1] = static_cast<std::uint8_t>(bits >> 8);
      }
      continue;
    }
    out[i] = static_cast<std::uint8_t>(v);
  }
}

void fill(std::uint8_t* out, std::size_t n, std::uint64_t seed, Fill mode, cudaStream_t stream,
          int lo = 0, int hi = 255) {
  fill_kernel<<<256, 256, 0, stream>>>(out, n, seed, static_cast<int>(mode), lo, hi);
  check(cudaGetLastError(), "fill");
}

struct Category {
  const char* name;
  Fill weights, activation, weight_scale, activation_scale;
  int w_lo, w_hi, a_lo, a_hi;
};

// Weight scales around the checkpoint's range, activation scales around the
// quantizer's. underflow: products land in the FP32/BF16 subnormal range;
// overflow: around the FP32 limit; special scales: UE8M0 0 (2^-127), 1, 2,
// 253, 254, 255 (NaN) at 1/1024; NaN activations: rare 0x7f/0xff inputs.
constexpr std::array<Category, 7> categories{{
    {"random", Fill::fp4_random, Fill::fp8_random, Fill::e8m0_range, Fill::e8m0_range, 115, 127, 115, 135},
    {"outlier", Fill::fp4_random, Fill::fp8_outlier, Fill::e8m0_range, Fill::e8m0_range, 110, 135, 110, 140},
    {"zero/subnormal input", Fill::fp4_sparse, Fill::fp8_special, Fill::e8m0_range, Fill::e8m0_range, 115, 127, 115, 135},
    {"underflow", Fill::fp4_random, Fill::fp8_random, Fill::e8m0_range, Fill::e8m0_range, 45, 55, 45, 55},
    {"overflow", Fill::fp4_random, Fill::fp8_outlier, Fill::e8m0_range, Fill::e8m0_range, 205, 230, 127, 140},
    {"special scales", Fill::fp4_random, Fill::fp8_special, Fill::e8m0_extreme, Fill::e8m0_extreme, 115, 135, 115, 135},
    {"nan activation", Fill::fp4_random, Fill::fp8_nan, Fill::e8m0_range, Fill::e8m0_range, 115, 127, 115, 135},
}};

struct Tally {
  std::string name;
  std::size_t cases{}, failed{}, values{}, mismatched{};
  void add(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
    ++cases; failed += bad != 0; values += a.size(); mismatched += bad;
  }
  void add(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
    ++cases; failed += bad != 0; values += a.size(); mismatched += bad;
  }
  bool print() const {
    std::printf("%-58s cases=%zu failed_cases=%zu values=%zu mismatched=%zu\n", name.c_str(), cases,
                failed, values, mismatched);
    return mismatched == 0 && cases != 0;
  }
};

// Value classes of the reference outputs (shows what each category exercises).
struct Classes {
  std::size_t zero{}, subnormal{}, normal{}, inf{}, nan{};
  void add(const std::vector<std::uint32_t>& values) {
    for (const auto bits : values) {
      const unsigned exponent = (bits >> 23) & 0xff, mantissa = bits & 0x7fffff;
      if (exponent == 0xff) (mantissa ? nan : inf) += 1;
      else if (exponent == 0) (mantissa ? subnormal : zero) += 1;
      else ++normal;
    }
  }
  void add(const std::vector<std::uint16_t>& values) {
    std::vector<std::uint32_t> wide(values.begin(), values.end());
    for (auto& bits : wide) bits <<= 16;
    add(wide);
  }
  void print(const char* what) const {
    std::printf("    %s: zero=%zu subnormal=%zu normal=%zu inf=%zu nan=%zu\n", what, zero, subnormal,
                normal, inf, nan);
  }
};

// Six expert blocks (Plugin layout) + token inputs.
struct Token {
  Buffer blocks{6 * block_bytes};
  Buffer act{hidden + 256};        // FP8 activation for the up GEMVs + scales at +hidden
  Buffer act_down{6 * (inter + 128)};  // six down activations + scales
  Buffer hiddenv{hidden * 2};      // BF16 hidden (routed-stage test)
  std::array<int, 6> experts{};
  std::array<float, 6> weights{};
  CUdeviceptr block(int r, int part) const { return blocks.ptr(r * block_bytes + block_offsets[part]); }
};

void fill_token(Token& t, const Category& c, std::uint64_t seed, cudaStream_t stream) {
  for (int r = 0; r < 6; ++r) {
    auto* base = t.blocks.u8(r * block_bytes);
    for (int part : {0, 2, 4})
      fill(base + block_offsets[part], block_offsets[part + 1] - block_offsets[part], seed + 11 * r + part,
           c.weights, stream);
    for (int part : {1, 3, 5})
      fill(base + block_offsets[part], 368'640, seed + 11 * r + part, c.weight_scale, stream, c.w_lo, c.w_hi);
  }
  fill(t.act.u8(), hidden, seed + 101, c.activation, stream);
  fill(t.act.u8(hidden), 160, seed + 102, c.activation_scale, stream, c.a_lo, c.a_hi);
  for (int r = 0; r < 6; ++r) {
    fill(t.act_down.u8(r * (inter + 128)), inter, seed + 103 + r, c.activation, stream);
    fill(t.act_down.u8(r * (inter + 128) + inter), 72, seed + 110 + r, c.activation_scale, stream,
         c.a_lo, c.a_hi);
  }
  fill(t.hiddenv.u8(), hidden * 2, seed + 120, Fill::bf16_hidden, stream);
  std::uint64_t s = seed * 0x9e3779b97f4a7c15ULL + 7;
  auto next = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
  for (int r = 0; r < 6; ++r) {
    for (;;) {
      const int e = static_cast<int>(next() % 384);
      if (std::find(t.experts.begin(), t.experts.begin() + r, e) == t.experts.begin() + r) {
        t.experts[r] = e;
        break;
      }
    }
    t.weights[r] = static_cast<float>(next() % 1000 + 1) / 1000.0F * 0.5F;
  }
  check(cudaStreamSynchronize(stream), "fill sync");
}

// 1. single GEMV (gemm_up and gemm_down shapes) on the six blocks of a token.
void single_cases(const Aot& aot, const Twin& twin, Token& t, Tally& up_tally, Tally& down_tally,
                  cudaStream_t stream) {
  Buffer ref(hidden * 2), got(hidden * 2);
  for (int r = 0; r < 6; ++r) {
    for (int part : {0, 4}) {
      check(cudaMemsetAsync(ref.data, 0xa5, hidden * 2, stream), "memset");
      check(cudaMemsetAsync(got.data, 0x5a, hidden * 2, stream), "memset");
      aot.gemm(aot.up, t.act.ptr(), t.block(r, part), ref.ptr(), t.act.ptr(hidden), t.block(r, part + 1), 18,
               stream);
      twin.single(t.act.u8(), reinterpret_cast<void*>(t.block(r, part)), got.data, t.act.u8(hidden),
                  reinterpret_cast<void*>(t.block(r, part + 1)), inter, hidden, stream);
      check(cudaStreamSynchronize(stream), "single up");
      up_tally.add(download<std::uint16_t>(ref.ptr(), inter), download<std::uint16_t>(got.ptr(), inter));
    }
    const std::size_t a = r * (inter + 128);
    check(cudaMemsetAsync(ref.data, 0xa5, hidden * 2, stream), "memset");
    check(cudaMemsetAsync(got.data, 0x5a, hidden * 2, stream), "memset");
    aot.gemm(aot.down, t.act_down.ptr(a), t.block(r, 2), ref.ptr(), t.act_down.ptr(a + inter), t.block(r, 3), 40,
             stream);
    twin.single(t.act_down.u8(a), reinterpret_cast<void*>(t.block(r, 2)), got.data, t.act_down.u8(a + inter),
                reinterpret_cast<void*>(t.block(r, 3)), hidden, inter, stream);
    check(cudaStreamSynchronize(stream), "single down");
    down_tally.add(download<std::uint16_t>(ref.ptr(), hidden), download<std::uint16_t>(got.ptr(), hidden));
  }
}

// 2. batched gate/up (12), batched down (6) and down+combine vs per-route AOT.
void batched_cases(const Aot& aot, const Twin& twin, Token& t, Tally& up_tally, Tally& down_tally,
                   Tally& combine_tally, Tally& combine_sum, Classes& up_classes,
                   Classes& down_classes, cudaStream_t stream) {
  Buffer ref(12 * inter * 2), got(12 * inter * 2);
  check(cudaMemsetAsync(ref.data, 0xa5, ref.bytes, stream), "memset");
  check(cudaMemsetAsync(got.data, 0x5a, got.bytes, stream), "memset");
  MirageV41Fp4Batch batch{};
  batch.count = 12;
  for (int m = 0; m < 12; ++m) {
    const int r = m / 2, part = (m % 2) * 4;
    aot.gemm(aot.up, t.act.ptr(), t.block(r, part), ref.ptr(m * inter * 2), t.act.ptr(hidden),
             t.block(r, part + 1), 18, stream);
    batch.a[m] = t.act.u8();
    batch.sa[m] = t.act.u8(hidden);
    batch.b[m] = reinterpret_cast<const std::uint8_t*>(t.block(r, part));
    batch.sb[m] = reinterpret_cast<const std::uint8_t*>(t.block(r, part + 1));
    batch.c[m] = reinterpret_cast<std::uint16_t*>(got.u8(m * inter * 2));
  }
  twin.batched(batch, inter, hidden, stream);
  check(cudaStreamSynchronize(stream), "batched up");
  const auto up_expected = download<std::uint16_t>(ref.ptr(), 12 * inter);
  up_classes.add(up_expected);
  up_tally.add(up_expected, download<std::uint16_t>(got.ptr(), 12 * inter));

  // Down: expert order ascending, as the Plugin launches them.
  std::array<int, 6> order{0, 1, 2, 3, 4, 5};
  std::sort(order.begin(), order.end(), [&](int a, int b) { return t.experts[a] < t.experts[b]; });
  Buffer dref(6 * hidden * 2), dgot(6 * hidden * 2), dcomb(6 * hidden * 2);
  Buffer out_ref(hidden * 4), rank1(hidden * 4), out_got(hidden * 4);
  check(cudaMemsetAsync(dgot.data, 0x5a, dgot.bytes, stream), "memset");
  check(cudaMemsetAsync(dcomb.data, 0x3c, dcomb.bytes, stream), "memset");
  check(cudaMemsetAsync(out_got.data, 0x77, out_got.bytes, stream), "memset");
  check(cudaMemsetAsync(out_ref.data, 0, out_ref.bytes, stream), "memset");
  check(cudaMemsetAsync(rank1.data, 0, rank1.bytes, stream), "memset");
  MirageV41Fp4Batch down{};
  MirageV41Fp4DownCombine combine{};
  down.count = combine.count = 6;
  for (int i = 0; i < 6; ++i) {
    const int r = order[i];
    const std::size_t a = r * (inter + 128);
    aot.gemm(aot.down, t.act_down.ptr(a), t.block(r, 2), dref.ptr(i * hidden * 2), t.act_down.ptr(a + inter),
             t.block(r, 3), 40, stream);
    aot.add_bf16(dref.ptr(i * hidden * 2), t.experts[r] < 192 ? out_ref.ptr() : rank1.ptr(), stream);
    down.a[i] = combine.a[i] = t.act_down.u8(a);
    down.sa[i] = combine.sa[i] = t.act_down.u8(a + inter);
    down.b[i] = combine.b[i] = reinterpret_cast<const std::uint8_t*>(t.block(r, 2));
    down.sb[i] = combine.sb[i] = reinterpret_cast<const std::uint8_t*>(t.block(r, 3));
    down.c[i] = reinterpret_cast<std::uint16_t*>(dgot.u8(i * hidden * 2));
    combine.c[i] = reinterpret_cast<std::uint16_t*>(dcomb.u8(i * hidden * 2));
    if (t.experts[r] >= 192) combine.rank1_mask |= 1U << i;
  }
  aot.add_f32(rank1.ptr(), out_ref.ptr(), stream);
  combine.out = static_cast<float*>(out_got.data);
  twin.batched(down, hidden, inter, stream);
  twin.down_combine(combine, stream);
  check(cudaStreamSynchronize(stream), "batched down");
  const auto expected = download<std::uint16_t>(dref.ptr(), 6 * hidden);
  down_classes.add(expected);
  down_tally.add(expected, download<std::uint16_t>(dgot.ptr(), 6 * hidden));
  combine_tally.add(expected, download<std::uint16_t>(dcomb.ptr(), 6 * hidden));
  combine_sum.add(download<std::uint32_t>(out_ref.ptr(), hidden), download<std::uint32_t>(out_got.ptr(), hidden));
}

// 3. The Plugin's single-token routed stage: AOT sequence vs twin sequence.
constexpr std::size_t expert_workspace = 52'480;
struct StageBuffers {
  Buffer workspace{expert_workspace}, output{hidden * 4}, weights{64};
};

void aot_stage(const Aot& aot, const Token& t, StageBuffers& s, cudaStream_t stream) {
  const CUdeviceptr base = s.workspace.ptr();
  const CUdeviceptr input_fp8 = base, input_scale = base + 5120, gate = base + 5376, upv = base + 9984,
                    swiglu = base + 14592, swiglu_fp8 = base + 19200, swiglu_scale = base + 21504,
                    expert_output = base + 21760, rank1 = base + 32000;
  const CUdeviceptr output = s.output.ptr();
  check(cudaMemsetAsync(s.output.data, 0, hidden * 4, stream), "memset");
  check(cudaMemsetAsync(reinterpret_cast<void*>(rank1), 0, hidden * 4, stream), "memset");
  aot.quant(aot.quant_hidden, t.hiddenv.ptr(), input_fp8, input_scale, 160, 1, stream);
  std::array<int, 6> order{0, 1, 2, 3, 4, 5};
  std::sort(order.begin(), order.end(), [&](int a, int b) { return t.experts[a] < t.experts[b]; });
  for (const int slot : order) {
    aot.gemm(aot.up, input_fp8, t.block(slot, 0), gate, input_scale, t.block(slot, 1), 18, stream);
    aot.gemm(aot.up, input_fp8, t.block(slot, 4), upv, input_scale, t.block(slot, 5), 18, stream);
    aot.swiglu(gate, upv, s.weights.ptr(), slot, swiglu, stream);
    aot.quant(aot.quant_swiglu, swiglu, swiglu_fp8, swiglu_scale, 72, 1, stream);
    aot.gemm(aot.down, swiglu_fp8, t.block(slot, 2), expert_output, swiglu_scale, t.block(slot, 3), 40, stream);
    aot.add_bf16(expert_output, t.experts[slot] < 192 ? output : rank1, stream);
  }
  aot.add_f32(rank1, output, stream);
}

// Mirrors plugin.cpp launch_routed (tokens == 1, twin path) buffer for buffer.
void twin_stage(const Aot& aot, const Twin& twin, const Token& t, StageBuffers& s, cudaStream_t stream) {
  const CUdeviceptr base = s.workspace.ptr(), output = s.output.ptr();
  const CUdeviceptr gate = base, up_low = base + 27'648, input_fp8 = base + 46'080,
                    input_scale = base + 51'200, swiglu_fp8 = base + 27'648,
                    swiglu_scale = base + 41'472;
  aot.quant(aot.quant_hidden, t.hiddenv.ptr(), input_fp8, input_scale, 160, 1, stream);
  std::array<int, 6> order{0, 1, 2, 3, 4, 5};
  std::sort(order.begin(), order.end(), [&](int a, int b) { return t.experts[a] < t.experts[b]; });
  MirageV41Fp4Batch up{};
  up.count = 12;
  std::array<CUdeviceptr, 6> up_out{};
  for (int i = 0; i < 6; ++i) {
    const int r = order[i];
    up_out[i] = i < 4 ? up_low + i * 4608 : output + (i - 4) * 4608;
    for (int half = 0; half < 2; ++half) {
      const int m = 2 * i + half;
      up.a[m] = reinterpret_cast<const std::uint8_t*>(input_fp8);
      up.sa[m] = reinterpret_cast<const std::uint8_t*>(input_scale);
      up.b[m] = reinterpret_cast<const std::uint8_t*>(t.block(r, half ? 4 : 0));
      up.sb[m] = reinterpret_cast<const std::uint8_t*>(t.block(r, half ? 5 : 1));
      up.c[m] = reinterpret_cast<std::uint16_t*>(half ? up_out[i] : gate + i * 4608);
    }
  }
  twin.batched(up, inter, hidden, stream);
  for (int i = 0; i < 6; ++i)
    aot.swiglu(gate + i * 4608, up_out[i], s.weights.ptr(), order[i], gate + i * 4608, stream);
  aot.quant(aot.quant_swiglu, gate, swiglu_fp8, swiglu_scale, 72, 6, stream);
  MirageV41Fp4DownCombine down{};
  down.count = 6;
  for (int i = 0; i < 6; ++i) {
    const int r = order[i];
    down.a[i] = reinterpret_cast<const std::uint8_t*>(swiglu_fp8 + i * inter);
    down.sa[i] = reinterpret_cast<const std::uint8_t*>(swiglu_scale + i * 72);
    down.b[i] = reinterpret_cast<const std::uint8_t*>(t.block(r, 2));
    down.sb[i] = reinterpret_cast<const std::uint8_t*>(t.block(r, 3));
    if (t.experts[r] >= 192) down.rank1_mask |= 1U << i;
  }
  down.out = reinterpret_cast<float*>(output);
  twin.down_combine(down, stream);
}

void stage_case(const Aot& aot, const Twin& twin, const Token& t, Tally& tally, Classes& classes,
                cudaStream_t stream) {
  StageBuffers ref, got;
  for (auto* s : {&ref, &got}) {
    upload(s->weights.data, t.weights.data(), 24);
    check(cudaMemsetAsync(s->workspace.data, 0xcd, expert_workspace, stream), "memset");
    check(cudaMemsetAsync(s->output.data, 0xee, hidden * 4, stream), "memset");
  }
  aot_stage(aot, t, ref, stream);
  twin_stage(aot, twin, t, got, stream);
  check(cudaStreamSynchronize(stream), "stage");
  const auto expected = download<std::uint32_t>(ref.output.ptr(), hidden);
  classes.add(expected);
  tally.add(expected, download<std::uint32_t>(got.output.ptr(), hidden));
}

// The comparison must see a one-ulp change of one activation scale.
std::size_t negative_control(const Aot& aot, const Twin& twin, Token& t, cudaStream_t stream) {
  Buffer ref(inter * 2), got(inter * 2), scales(256);
  auto host = download<std::uint8_t>(t.act.ptr(hidden), 160);
  host[37] = static_cast<std::uint8_t>(host[37] == 254 ? 253 : host[37] + 1);
  upload(scales.data, host.data(), 160);
  aot.gemm(aot.up, t.act.ptr(), t.block(0, 0), ref.ptr(), t.act.ptr(hidden), t.block(0, 1), 18, stream);
  twin.single(t.act.u8(), reinterpret_cast<void*>(t.block(0, 0)), got.data, scales.data,
              reinterpret_cast<void*>(t.block(0, 1)), inter, hidden, stream);
  check(cudaStreamSynchronize(stream), "negative control");
  const auto a = download<std::uint16_t>(ref.ptr(), inter), b = download<std::uint16_t>(got.ptr(), inter);
  std::size_t bad = 0;
  for (std::size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
  return bad;
}

template <class F>
double median_us(F&& body, cudaStream_t stream, int iterations = 25);

#ifdef MIRAGE_V41_FP4_TEST_EMBEDDED
// ---- Plugin A/B: routed_plugin() launches with the twin vs. with
// MIRAGE_V41_AOT_FP4_GEMM=1 (read when an instance is created) on the same
// token, routes and workspace of a capacity-1 or capacity-16 routed node
// (tokens = 1); the FP32 outputs / partials must be equal. ----
class RoutedPluginAB {
 public:
  // `capacity` = Package workspace_max_tokens (1, 2 or 16); launches use tokens = 1.
  RoutedPluginAB(cudaStream_t stream, std::size_t capacity)
      : stream_(stream), workspace_bytes_(capacity * expert_workspace),
        workspace_{capacity * expert_workspace}, out_twin_{capacity * hidden * 4},
        out_aot_{capacity * hidden * 4} {
    const auto rows_c = static_cast<std::int64_t>(capacity);
    using mirage::ScalarType;
    constexpr std::array<const char*, 6> roles{"w1_weight_fp4", "w1_scale_e8m0", "w2_weight_fp4",
                                               "w2_scale_e8m0", "w3_weight_fp4", "w3_scale_e8m0"};
    constexpr std::array<std::int64_t, 6> rows{inter, inter, hidden, hidden, inter, inter};
    constexpr std::array<std::int64_t, 6> columns{hidden, 160, inter, 72, hidden, 160};
    for (std::size_t i = 0; i < 6; ++i) {
      const std::size_t bytes = i + 1 < 6 ? block_offsets[i + 1] - block_offsets[i] : 368'640;
      views_[i] = {roles[i], block_offsets[i], bytes,
                   i % 2 == 0 ? ScalarType::nvfp4_packed : ScalarType::uint8, 2,
                   {rows[i], columns[i], 0, 0}, {columns[i], 1, 0, 0}};
    }
    package_ = {"deepseek_v41.fp4_routed_expert.v1", "sm_121", "fp4-e2m1-ue8m0-group32-v1",
                block_bytes, expert_workspace, views_.data(), views_.size(), 4096, capacity};
    inputs_[0] = {"routed.hidden", capacity * hidden * 2, ScalarType::bf16, 2, {rows_c, hidden, 0, 0},
                  {hidden, 1, 0, 0}};
    inputs_[1] = {"routed.ids", capacity * 24, ScalarType::int32, 2, {rows_c, 6, 0, 0}, {6, 1, 0, 0}};
    inputs_[2] = {"routed.weights", capacity * 24, ScalarType::fp32, 2, {rows_c, 6, 0, 0}, {6, 1, 0, 0}};
    output_ = {"routed.output", capacity * hidden * 4, ScalarType::fp32, 2, {rows_c, hidden, 0, 0},
               {hidden, 1, 0, 0}};
    node_ = {"layer.3.ffn.experts", "deepseek_v41.fp4_routed_expert.v1", "sm_121", workspace_bytes_, 256,
             inputs_.data(), inputs_.size(), &output_, 1, nullptr, 0, nullptr, 0};
    domain_ = {3, 0, 384, 6};
    CUcontext context{};
    check(cuCtxGetCurrent(&context), "current context");
    static const int anchor = 0;
    activation_.expected_context = context;
    activation_.context_owner = std::shared_ptr<const void>(&anchor, [](const void*) {});
    const auto& plugin = mirage::backends::deepseek_v41_ffn::routed_plugin();
    const char* reason = nullptr;
    if (!plugin.validate_package(&package_, &reason) ||
        !plugin.validate_node(nullptr, &node_, &domain_, &reason))
      throw std::runtime_error(std::string("routed descriptors: ") + (reason ? reason : "?"));
    const char* previous = std::getenv("MIRAGE_V41_AOT_FP4_GEMM");
    const std::string saved = previous ? previous : "";
    unsetenv("MIRAGE_V41_AOT_FP4_GEMM");
    twin_ = plugin.create(&activation_, &package_, &reason);
    setenv("MIRAGE_V41_AOT_FP4_GEMM", "1", 1);
    aot_ = plugin.create(&activation_, &package_, &reason);
    if (previous) setenv("MIRAGE_V41_AOT_FP4_GEMM", saved.c_str(), 1);
    else unsetenv("MIRAGE_V41_AOT_FP4_GEMM");
    if (twin_ == nullptr || aot_ == nullptr)
      throw std::runtime_error(std::string("routed Plugin instance: ") + (reason ? reason : "create failed"));
  }
  ~RoutedPluginAB() {
    const auto& plugin = mirage::backends::deepseek_v41_ffn::routed_plugin();
    if (twin_ != nullptr) plugin.destroy(twin_);
    if (aot_ != nullptr) plugin.destroy(aot_);
  }
  RoutedPluginAB(const RoutedPluginAB&) = delete;
  RoutedPluginAB& operator=(const RoutedPluginAB&) = delete;

  void bind(const Token& t) {
    std::array<std::int32_t, 6> ids{};
    for (int r = 0; r < 6; ++r) {
      ids[r] = t.experts[r];
      routes_[r] = {domain_.layer_id, static_cast<std::uint32_t>(t.experts[r]), static_cast<std::size_t>(r), 1,
                    reinterpret_cast<const void*>(t.block(r, 0)), block_bytes};
      if (t.block(r, 0) % 4096 != 0) throw std::runtime_error("expert block not 4096-aligned");
    }
    upload(ids_.data, ids.data(), 24);
    upload(weights_.data, t.weights.data(), 24);
    hidden_input_ = t.hiddenv.data;
  }
  // One routed launch (token 0) on the twin or the AOT instance.
  std::int32_t launch(bool twin, void* output) {
    const void* inputs[] = {hidden_input_, ids_.data, weights_.data};
    void* outputs[] = {output};
    const mirage::RoutedExpertLaunchV1 request{&node_, &domain_, routes_.data(), routes_.size(), inputs,
                                               outputs, nullptr, nullptr, workspace_.data, workspace_bytes_,
                                               1, 0, 0, stream_};
    return mirage::backends::deepseek_v41_ffn::routed_plugin().launch(twin ? twin_ : aot_, &request);
  }
  void compare(const Token& t, Tally& tally) {
    bind(t);
    check(cudaMemsetAsync(out_twin_.data, 0x5a, hidden * 4, stream_), "memset");
    check(cudaMemsetAsync(out_aot_.data, 0xa5, hidden * 4, stream_), "memset");
    check(cudaMemsetAsync(workspace_.data, 0xcd, workspace_bytes_, stream_), "memset");
    if (launch(false, out_aot_.data) != 0) throw std::runtime_error("AOT Plugin launch failed");
    check(cudaMemsetAsync(workspace_.data, 0x3c, workspace_bytes_, stream_), "memset");
    if (launch(true, out_twin_.data) != 0) throw std::runtime_error("twin Plugin launch failed");
    check(cudaStreamSynchronize(stream_), "plugin A/B");
    tally.add(download<std::uint32_t>(out_aot_.ptr(), hidden), download<std::uint32_t>(out_twin_.ptr(), hidden));
  }
  void* scratch_output() { return out_twin_.data; }

  // ---- Dual-node owner subset: one owner's routes of one token ----
  struct OwnerCase {
    std::uint32_t owner{};
    std::size_t count{};
    std::array<mirage::RoutedExpertBindingV1, 6> routes{};
    std::array<std::uint32_t, 6> ordinals{}, expected{};
  };
  // `count` distinct slots (strictly increasing ordinals, token 0), distinct
  // expert ids of `owner` drawn independently of the slots (so ascending-id
  // order differs from ordinal order) and distinct expert blocks.
  OwnerCase owner_case(const Token& t, std::uint32_t owner, std::size_t count,
                       std::uint64_t& state) const {
    auto next = [&] {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      return state;
    };
    std::array<std::uint32_t, 6> slots{0, 1, 2, 3, 4, 5}, blocks{0, 1, 2, 3, 4, 5};
    for (std::size_t i = 5; i > 0; --i) {
      std::swap(slots[i], slots[next() % (i + 1)]);
      std::swap(blocks[i], blocks[next() % (i + 1)]);
    }
    // The first `count` shuffled slots, in increasing order.
    unsigned chosen = 0;
    for (std::size_t i = 0; i < count; ++i) chosen |= 1U << slots[i];
    for (std::uint32_t slot = 0, n = 0; slot < 6; ++slot)
      if ((chosen >> slot) & 1U) slots[n++] = slot;
    OwnerCase c;
    c.owner = owner;
    c.count = count;
    for (std::size_t i = 0; i < count; ++i) {
      std::uint32_t expert;
      do {
        expert = owner * 192U + static_cast<std::uint32_t>(next() % 192);
      } while (std::find(c.expected.begin(), c.expected.begin() + static_cast<std::ptrdiff_t>(i), expert) !=
               c.expected.begin() + static_cast<std::ptrdiff_t>(i));
      c.ordinals[i] = slots[i];
      c.expected[i] = expert;
      c.routes[i] = {domain_.layer_id, expert, blocks[i], 1,
                     reinterpret_cast<const void*>(t.block(static_cast<int>(blocks[i]), 0)), block_bytes};
    }
    return c;
  }
  mirage::KernelStatusV1 owner_launch(bool twin, const OwnerCase& c, void* partial) {
    mirage::backends::deepseek_v41_ffn::RoutedOwnerSubsetLaunch request{};
    request.descriptor = &node_;
    request.domain = &domain_;
    request.routes = c.routes.data();
    request.ordinals = c.ordinals.data();
    request.expected_expert_ids = c.expected.data();
    request.route_count = c.count;
    request.tokens = 1;
    request.owner = c.owner;
    request.hidden = hidden_input_;
    request.route_weights = weights_.data;
    request.partial = partial;
    request.workspace = workspace_.data;
    request.workspace_bytes = workspace_bytes_;
    request.stream = stream_;
    return mirage::backends::deepseek_v41_ffn::launch_routed_owner_subset(twin ? twin_ : aot_, request);
  }
  // Both owners x 0..6 routes; partial bytes of the twin vs the AOT loop.
  void owner_compare(const Token& t, std::uint64_t seed, Tally& tally, std::array<std::size_t, 7>& counts) {
    bind(t);
    std::uint64_t state = seed * 0x9e3779b97f4a7c15ULL | 1ULL;
    for (std::uint32_t owner = 0; owner < 2; ++owner) {
      for (std::size_t count = 0; count <= 6; ++count) {
        const OwnerCase c = owner_case(t, owner, count, state);
        check(cudaMemsetAsync(out_aot_.data, 0xa5, hidden * 4, stream_), "memset");
        check(cudaMemsetAsync(out_twin_.data, 0x5a, hidden * 4, stream_), "memset");
        check(cudaMemsetAsync(workspace_.data, 0xcd, workspace_bytes_, stream_), "memset");
        if (owner_launch(false, c, out_aot_.data) != mirage::KernelStatusV1::success)
          throw std::runtime_error("AOT owner-subset launch failed");
        check(cudaMemsetAsync(workspace_.data, 0x3c, workspace_bytes_, stream_), "memset");
        if (owner_launch(true, c, out_twin_.data) != mirage::KernelStatusV1::success)
          throw std::runtime_error("twin owner-subset launch failed");
        check(cudaStreamSynchronize(stream_), "owner subset A/B");
        tally.add(download<std::uint32_t>(out_aot_.ptr(), hidden), download<std::uint32_t>(out_twin_.ptr(), hidden));
        ++counts[count];
      }
    }
  }
  double owner_bench(const Token& t, bool twin, std::size_t count) {
    bind(t);
    std::uint64_t state = 0x0be7c4ULL;
    const OwnerCase first = owner_case(t, 0, count, state), second = owner_case(t, 1, count, state);
    return median_us([&](int i) {
      if (owner_launch(twin, i & 1 ? second : first, out_twin_.data) != mirage::KernelStatusV1::success)
        throw std::runtime_error("owner-subset launch failed");
    }, stream_);
  }

 private:
  cudaStream_t stream_;
  std::array<mirage::TensorViewDescriptor, 6> views_{};
  mirage::PackageKernelDescriptor package_{};
  std::array<mirage::RuntimeTensorDescriptorV1, 3> inputs_{};
  mirage::RuntimeTensorDescriptorV1 output_{};
  mirage::ResidentNodeDescriptorV1 node_{};
  mirage::RoutedDomainDescriptorV1 domain_{};
  mirage::backends::deepseek_v41_ffn::ActivationInput activation_{};
  void* twin_{};
  void* aot_{};
  std::array<mirage::RoutedExpertBindingV1, 6> routes_{};
  std::size_t workspace_bytes_;  // capacity x 52,480 B
  Buffer ids_{1024}, weights_{1024}, workspace_, out_twin_, out_aot_;
  const void* hidden_input_{};
};
#endif

// ---- Benchmark: L2-cold medians (two disjoint token images alternate) ----
template <class F>
double median_us(F&& body, cudaStream_t stream, int iterations) {
  cudaEvent_t start{}, stop{};
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  for (int i = 0; i < 3; ++i) body(i);
  std::vector<float> times;
  for (int i = 0; i < iterations; ++i) {
    check(cudaEventRecord(start, stream), "record");
    body(i);
    check(cudaEventRecord(stop, stream), "record");
    check(cudaEventSynchronize(stop), "sync");
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
    times.push_back(ms * 1000.0F);
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

void bench(const Aot& aot, const Twin& twin, std::array<Token*, 2> tokens, cudaStream_t stream) {
  StageBuffers s;
  Buffer scratch(12 * inter * 2 + 6 * hidden * 2);
  // Both bench tokens share the route weights of the first one (timing only).
  upload(s.weights.data, tokens[0]->weights.data(), 24);
  const double bytes = 6.0 * block_bytes;
  auto aot_gemms = [&](int i) {
    const Token& t = *tokens[i & 1];
    std::array<int, 6> order{0, 1, 2, 3, 4, 5};
    for (const int r : order) {
      aot.gemm(aot.up, t.act.ptr(), t.block(r, 0), scratch.ptr(), t.act.ptr(hidden), t.block(r, 1), 18, stream);
      aot.gemm(aot.up, t.act.ptr(), t.block(r, 4), scratch.ptr(4608), t.act.ptr(hidden), t.block(r, 5), 18, stream);
      aot.gemm(aot.down, t.act_down.ptr(r * (inter + 128)), t.block(r, 2), scratch.ptr(9216),
               t.act_down.ptr(r * (inter + 128) + inter), t.block(r, 3), 40, stream);
    }
  };
  auto twin_gemms = [&](int i, bool combine) {
    const Token& t = *tokens[i & 1];
    MirageV41Fp4Batch up{}, down{};
    MirageV41Fp4DownCombine comb{};
    up.count = 12;
    down.count = comb.count = 6;
    for (int m = 0; m < 12; ++m) {
      const int r = m / 2, part = (m % 2) * 4;
      up.a[m] = t.act.u8();
      up.sa[m] = t.act.u8(hidden);
      up.b[m] = reinterpret_cast<const std::uint8_t*>(t.block(r, part));
      up.sb[m] = reinterpret_cast<const std::uint8_t*>(t.block(r, part + 1));
      up.c[m] = reinterpret_cast<std::uint16_t*>(scratch.u8(m * inter * 2));
    }
    for (int r = 0; r < 6; ++r) {
      down.a[r] = comb.a[r] = t.act_down.u8(r * (inter + 128));
      down.sa[r] = comb.sa[r] = t.act_down.u8(r * (inter + 128) + inter);
      down.b[r] = comb.b[r] = reinterpret_cast<const std::uint8_t*>(t.block(r, 2));
      down.sb[r] = comb.sb[r] = reinterpret_cast<const std::uint8_t*>(t.block(r, 3));
      down.c[r] = reinterpret_cast<std::uint16_t*>(scratch.u8(12 * inter * 2 + r * hidden * 2));
    }
    comb.out = static_cast<float*>(s.output.data);
    twin.batched(up, inter, hidden, stream);
    if (combine) twin.down_combine(comb, stream);
    else twin.batched(down, hidden, inter, stream);
  };
  const double a = median_us(aot_gemms, stream);
  const double b = median_us([&](int i) { twin_gemms(i, false); }, stream);
  const double c = median_us([&](int i) { twin_gemms(i, true); }, stream);
  std::printf("  [%s] FP4 GEMMs of one token (6 routes, %.1f MB): AOT x18 %.1f us (%.1f GB/s) | twin 2 launches "
              "%.1f us (%.1f GB/s) | twin up+combine %.1f us (%.1f GB/s)\n",
              twin.name, bytes / 1e6, a, bytes / a / 1e3, b, bytes / b / 1e3, c, bytes / c / 1e3);
  // Up only / down only.
  auto aot_up = [&](int i) {
    const Token& t = *tokens[i & 1];
    for (int r = 0; r < 6; ++r) {
      aot.gemm(aot.up, t.act.ptr(), t.block(r, 0), scratch.ptr(), t.act.ptr(hidden), t.block(r, 1), 18, stream);
      aot.gemm(aot.up, t.act.ptr(), t.block(r, 4), scratch.ptr(4608), t.act.ptr(hidden), t.block(r, 5), 18, stream);
    }
  };
  auto twin_up = [&](int i) {
    const Token& t = *tokens[i & 1];
    MirageV41Fp4Batch up{};
    up.count = 12;
    for (int m = 0; m < 12; ++m) {
      const int r = m / 2, part = (m % 2) * 4;
      up.a[m] = t.act.u8();
      up.sa[m] = t.act.u8(hidden);
      up.b[m] = reinterpret_cast<const std::uint8_t*>(t.block(r, part));
      up.sb[m] = reinterpret_cast<const std::uint8_t*>(t.block(r, part + 1));
      up.c[m] = reinterpret_cast<std::uint16_t*>(scratch.u8(m * inter * 2));
    }
    twin.batched(up, inter, hidden, stream);
  };
  const double up_bytes = 12.0 * (5'898'240 + 368'640);
  const double au = median_us(aot_up, stream), tu = median_us(twin_up, stream);
  std::printf("  [%s] gate+up only (%.1f MB): AOT x12 %.1f us (%.1f GB/s) | twin 1 launch %.1f us (%.1f GB/s)\n",
              twin.name, up_bytes / 1e6, au, up_bytes / au / 1e3, tu, up_bytes / tu / 1e3);
  // Single GEMVs, one launch each, rotating over 12 matrices (75 MB > L2).
  auto single = [&](bool use_twin, bool is_down) {
    return median_us([&](int i) {
      const Token& t = *tokens[i & 1];
      const int r = (i >> 1) % 6;
      const std::size_t a = r * (inter + 128);
      if (is_down) {
        if (use_twin)
          twin.single(t.act_down.u8(a), reinterpret_cast<void*>(t.block(r, 2)), scratch.data,
                      t.act_down.u8(a + inter), reinterpret_cast<void*>(t.block(r, 3)), hidden, inter, stream);
        else
          aot.gemm(aot.down, t.act_down.ptr(a), t.block(r, 2), scratch.ptr(), t.act_down.ptr(a + inter),
                   t.block(r, 3), 40, stream);
      } else {
        if (use_twin)
          twin.single(t.act.u8(), reinterpret_cast<void*>(t.block(r, 0)), scratch.data, t.act.u8(hidden),
                      reinterpret_cast<void*>(t.block(r, 1)), inter, hidden, stream);
        else
          aot.gemm(aot.up, t.act.ptr(), t.block(r, 0), scratch.ptr(), t.act.ptr(hidden), t.block(r, 1), 18, stream);
      }
    }, stream, 49);
  };
  const double matrix_bytes = 5'898'240 + 368'640;
  const double su_a = single(false, false), su_t = single(true, false);
  const double sd_a = single(false, true), sd_t = single(true, true);
  std::printf("  [%s] single gemm_up (%.1f MB): AOT %.1f us (%.1f GB/s) | twin %.1f us (%.1f GB/s); single "
              "gemm_down: AOT %.1f us (%.1f GB/s) | twin %.1f us (%.1f GB/s)\n",
              twin.name, matrix_bytes / 1e6, su_a, matrix_bytes / su_a / 1e3, su_t, matrix_bytes / su_t / 1e3,
              sd_a, matrix_bytes / sd_a / 1e3, sd_t, matrix_bytes / sd_t / 1e3);
  const double st_a = median_us([&](int i) { aot_stage(aot, *tokens[i & 1], s, stream); }, stream);
  const double st_t = median_us([&](int i) { twin_stage(aot, twin, *tokens[i & 1], s, stream); }, stream);
  std::printf("  [%s] routed stage of one token (Plugin sequences): AOT %.1f us (2 memsets + 38 kernels) | "
              "twin %.1f us (10 kernels)\n", twin.name, st_a, st_t);
}

}  // namespace

int main(int argc, char** argv) try {
  std::string cubin_dir;
  std::string twin_cubin_path;
  if (const char* env = std::getenv("MIRAGE_V41_AOT_CUBIN_DIR")) cubin_dir = env;
  int rounds = 8;  // ~1.4 s on GB10 (CTest); --rounds=250 takes ~34 s
  bool timing = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg.rfind("--cubins=", 0) == 0) cubin_dir = arg.substr(9);
    else if (arg.rfind("--twin-cubin=", 0) == 0) twin_cubin_path = arg.substr(13);
    else if (arg.rfind("--rounds=", 0) == 0) rounds = std::stoi(arg.substr(9));
    else if (arg == "--bench") timing = true;
    else throw std::runtime_error("usage: v41_fp4_gemv_test [--cubins=DIR] [--twin-cubin=FILE] [--rounds=N] [--bench]");
  }
  check(cuInit(0), "cuInit");
  check(cudaSetDevice(0), "device");
  check(cudaFree(nullptr), "context");
  const AotCubins cubins = load_aot(cubin_dir);
  std::printf("admitted cubins: SHA-256 pins verified (%s)\n", cubin_dir.empty() ? "built-in" : cubin_dir.c_str());
  const Aot aot(cubins);
  Image twin_image;
#ifdef MIRAGE_V41_FP4_TEST_EMBEDDED
  if (twin_cubin_path.empty()) {
    namespace e = mirage::backends::deepseek_v41_ffn::embedded;
    twin_image.bytes.assign(e::fp4_gemv_cubin, e::fp4_gemv_cubin + sizeof(e::fp4_gemv_cubin));
  }
#endif
  if (!twin_cubin_path.empty()) twin_image = read_file(twin_cubin_path);
  std::vector<std::unique_ptr<Twin>> twins;
  twins.push_back(std::make_unique<Twin>("source", nullptr));
  if (!twin_image.bytes.empty()) {
    std::printf("twin cubin SHA-256 %s\n", sha256(twin_image.bytes).c_str());
    twins.push_back(std::make_unique<Twin>("cubin", &twin_image));
  }
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  bool ok = true;
  {
#ifdef MIRAGE_V41_FP4_TEST_EMBEDDED
    // The Plugin's own cubins are the embedded ones; this A/B exercises
    // launch_routed itself (workspace layout, in-place SwiGLU, output scratch).
    auto plugin = std::make_unique<RoutedPluginAB>(stream, 1);
    auto plugin16 = std::make_unique<RoutedPluginAB>(stream, 16);  // tokens = 1 on a C16 node
#endif
    Token token_a, token_b;
    if (rounds == 0) std::printf("--rounds=0: bit-exact cases skipped (benchmark only)\n");
    for (const auto& twin : twins) {
      if (rounds == 0) break;
      for (const auto& category : categories) {
        const std::string label = std::string("[") + twin->name + "] " + category.name;
        Tally up{label + " single gemm_up"}, down{label + " single gemm_down"};
        Tally bup{label + " batched gate/up x12"}, bdown{label + " batched down x6"};
        Tally comb{label + " down+combine per-route bf16"}, sum{label + " down+combine fp32 sum"};
        Tally stage{label + " routed stage fp32 output"};
        Tally plugin_ab{label + " Plugin launch_routed C1+C16 twin vs AOT"};
        Tally owner_ab{label + " Plugin owner subset C1+C16 (0-6 routes) twin vs AOT"};
        std::array<std::size_t, 7> owner_counts{};
        Classes classes, up_classes, down_classes;
        for (int round = 0; round < rounds; ++round) {
          const std::uint64_t seed = 0x5eed0000ULL + 977ULL * round +
                                     13ULL * static_cast<std::uint64_t>(&category - categories.data());
          fill_token(token_a, category, seed, stream);
          single_cases(aot, *twin, token_a, up, down, stream);
          batched_cases(aot, *twin, token_a, bup, bdown, comb, sum, up_classes, down_classes, stream);
          stage_case(aot, *twin, token_a, stage, classes, stream);
#ifdef MIRAGE_V41_FP4_TEST_EMBEDDED
          if (twin->cubin) {
            plugin->compare(token_a, plugin_ab);
            plugin->owner_compare(token_a, seed, owner_ab, owner_counts);
            plugin16->compare(token_a, plugin_ab);
            plugin16->owner_compare(token_a, seed ^ 0x16ULL, owner_ab, owner_counts);
          }
#endif
        }
        for (const Tally* tally : {&up, &down, &bup, &bdown, &comb, &sum, &stage}) ok = tally->print() && ok;
        if (plugin_ab.cases != 0) ok = plugin_ab.print() && ok;
        if (owner_ab.cases != 0) {
          ok = owner_ab.print() && ok;
          std::printf("    owner-subset cases by route count 0..6:");
          for (const auto n : owner_counts) std::printf(" %zu", n);
          std::printf(" (x2 owners, capacity 1 and 16)\n");
        }
        up_classes.print("AOT gate/up bf16 outputs");
        down_classes.print("AOT down bf16 outputs");
        classes.print("AOT routed stage fp32 outputs");
      }
      fill_token(token_a, categories[0], 0x0c0ffeeULL, stream);
      const std::size_t detected = negative_control(aot, *twin, token_a, stream);
      std::printf("[%s] negative control (one activation scale +1 ulp for the twin): mismatched=%zu (must be > 0)\n",
                  twin->name, detected);
      ok = ok && detected > 0;
    }
    if (timing) {
      fill_token(token_a, categories[0], 0xbe0c11ULL, stream);
      fill_token(token_b, categories[0], 0xbe0c22ULL, stream);
      for (const auto& twin : twins) bench(aot, *twin, {&token_a, &token_b}, stream);
#ifdef MIRAGE_V41_FP4_TEST_EMBEDDED
      // The routed Plugin itself (one token, six 18.8 MB experts per launch).
      plugin->bind(token_a);
      auto routed = [&](bool twin_path) {
        return median_us([&](int) {
          if (plugin->launch(twin_path, plugin->scratch_output()) != 0)
            throw std::runtime_error("Plugin launch failed");
        }, stream);
      };
      const double plugin_aot = routed(false), plugin_twin = routed(true);
      std::printf("  [plugin] launch_routed, tokens=1: AOT %.1f us | twin %.1f us | x%.2f\n", plugin_aot,
                  plugin_twin, plugin_aot / plugin_twin);
      for (const std::size_t count : {std::size_t{1}, std::size_t{3}, std::size_t{6}}) {
        const double owner_aot = plugin->owner_bench(token_a, false, count);
        const double owner_twin = plugin->owner_bench(token_a, true, count);
        std::printf("  [plugin] launch_routed_owner_subset, tokens=1, %zu routes: AOT %.1f us | twin %.1f us | "
                    "x%.2f\n", count, owner_aot, owner_twin, owner_aot / owner_twin);
      }
#endif
    }
  }
  check(cudaStreamDestroy(stream), "stream");
  if (rounds == 0) return 0;
  std::printf("V4.1 fp4_gemv_m1 bit-exact gate %s\n", ok ? "passed" : "FAILED");
  return ok ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "v41_fp4_gemv_test: %s\n", error.what());
  return 2;
}
