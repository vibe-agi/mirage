// Gates and benchmark of the prefill FP8 GEMM twins (M3c):
//   src/prefill_fp8_gemm.cu  TileLang fp8_gemm twin (QKV-A fused, WQ-B, Indexer WQ-B)
//   src/prefill_wo.cu        DeepGEMM block-scaled twin (WO-A, WO-B)
//
// Gates (zero tolerance, prefill contract R), M in {1, 31, 2048, 8192} (--rows):
//   fp8: every row == the admitted TileLang cubin launched for that row alone (the
//        decode launch), and == the cubin at grid.y = ceil(M/32) and == the frozen
//        pre-M3c kernel (old); every tile configuration of the new kernel is gated,
//        and a row subset [r0, r0 + n) with offset A / scale / C pointers (the
//        layer's per-rank and per-block calls).
//   wo:  every token == the admitted DeepGEMM woa.cubin / wob.cubin at n = 1 (the
//        decode launch), and == the frozen pre-M3c kernel (old); every tile
//        configuration, and a token slice [t0, M) with offset activation / scale /
//        output pointers (the layer's all-reduce slices).
// Bench: old vs new, M in {512, 2048, 4096, 8192}, median of --reps (>= 7) runs,
//   each after a clean L2 flush (cold operands), TFLOPS; --all-configs adds every
//   tile configuration.
// Peak: this GPU's mma.sync throughput (FP8 m16n8k32 e4m3 f32, kind::f8f6f4,
//   block-scaled kind::mxf8f6f4, BF16 m16n8k16), the TMA -> shared memory feed
//   rate and L2 / DRAM bandwidth.
// Build: sm_121a (the frozen WO kernel and the block-scaled peak use kind::mxf8f6f4).
// Usage: prefill_gemm_test --reports DIR [--only peak|fp8|wo|bench|bench_fp8|bench_wo]
//        [--rows 1,31,2048,8192] [--bench-rows 512,2048,4096,8192] [--reps 9]
//        [--all-configs]
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
cudaError_t mirage_deepseek_v4_prefill_fp8_gemm(const void*, const void*, void*, const void*,
                                                const void*, int, int, int, int, int, int, int,
                                                cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_fp8_gemm_prepare();
cudaError_t mirage_deepseek_v4_prefill_fp8_gemm_tuned(const void*, const void*, void*, const void*, const void*,
                                                      int, int, int, int, int, int, int, int, int, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_wo_gemm(const void*, long long, const void*, long long, int,
                                               const void*, long long, int, const void*, long long,
                                               int, void*, long long, int, int, int, int, int,
                                               cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_wo_prepare();
cudaError_t mirage_deepseek_v4_prefill_wo_gemm_tuned(const void*, long long, const void*, long long, int,
                                                     const void*, long long, int, const void*, long long, int,
                                                     void*, long long, int, int, int, int, int, int, int, int,
                                                     cudaStream_t);
}

namespace {

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(std::string(what) + " (driver)");
}

// ------------------------------------------------------------------ buffers
struct Buffer {
  void* data{};
  std::size_t bytes{};
  explicit Buffer(std::size_t size) : bytes(size) {
    check(cudaMalloc(&data, size ? size : 16), "cudaMalloc");
    check(cudaMemset(data, 0, size ? size : 16), "memset");
  }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  template <class T> void upload(const std::vector<T>& host) {
    check(cudaDeviceSynchronize(), "upload fence");
    check(cudaMemcpy(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  }
  template <class T> std::vector<T> download(std::size_t count) const {
    std::vector<T> host(count);
    check(cudaDeviceSynchronize(), "download fence");
    check(cudaMemcpy(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return host;
  }
  CUdeviceptr ptr() const { return reinterpret_cast<CUdeviceptr>(data); }
};

__device__ std::uint64_t mix(std::uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
// Random bytes: span == 0 -> any E4M3 but NaN; else low + [0, span).
__global__ void fill_u8(std::uint8_t* p, long long n, std::uint64_t seed, int low, int span) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<long long>(gridDim.x) * blockDim.x) {
    const std::uint64_t z = mix(seed + static_cast<std::uint64_t>(i) * 0x9e3779b97f4a7c15ULL);
    int b = static_cast<int>(z & 0xff);
    if (span) b = low + static_cast<int>((z >> 8) % static_cast<std::uint64_t>(span));
    else if ((b & 0x7f) == 0x7f) b ^= 1;
    p[i] = static_cast<std::uint8_t>(b);
  }
}
void fill(const Buffer& b, std::uint64_t seed, int low = 0, int span = 0) {
  fill_u8<<<1024, 256>>>(static_cast<std::uint8_t*>(b.data), static_cast<long long>(b.bytes), seed, low, span);
  check(cudaGetLastError(), "fill");
}

struct Tally {
  std::string name;
  std::size_t compared{}, mismatched{};
};
std::vector<Tally> tallies;
void compare_bytes(const std::string& name, const void* expected, const void* actual, std::size_t bytes,
                   std::size_t unit) {
  Tally t{name, bytes / unit, 0};
  std::size_t first = t.compared;
  const auto* e = static_cast<const unsigned char*>(expected);
  const auto* a = static_cast<const unsigned char*>(actual);
  if (std::memcmp(e, a, t.compared * unit) != 0)  // identical buffers: 0 mismatches
    for (std::size_t i = 0; i < t.compared; ++i)
      if (std::memcmp(e + i * unit, a + i * unit, unit) != 0) {
        ++t.mismatched;
        if (first == t.compared) first = i;
      }
  std::printf("%-84s %11zu values %9zu mismatched", name.c_str(), t.compared, t.mismatched);
  if (t.mismatched) std::printf("  first @%zu", first);
  std::printf("\n");
  std::fflush(stdout);
  tallies.push_back(t);
}
template <class T>
void compare(const std::string& name, const std::vector<T>& expected, const std::vector<T>& actual) {
  if (expected.size() != actual.size()) throw std::runtime_error(name + ": size differs");
  compare_bytes(name, expected.data(), actual.data(), expected.size() * sizeof(T), sizeof(T));
}

struct Module {
  CUmodule module{};
  CUfunction function{};
  Module(const std::string& path, const char* entry, int shared) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::vector<char> image((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    check(cuModuleLoadData(&module, image.data()), ("cuModuleLoadData " + path).c_str());
    check(cuModuleGetFunction(&function, module, entry), entry);
    if (shared > 48 * 1024)
      check(cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared),
            "shared attribute");
  }
  ~Module() { if (module) cuModuleUnload(module); }
  Module(const Module&) = delete;
  Module& operator=(const Module&) = delete;
};

void launch(CUfunction f, unsigned gx, unsigned gy, unsigned block, unsigned shared,
            std::initializer_list<void*> args, const char* what) {
  std::vector<void*> a(args);
  check(cuLaunchKernel(f, gx, gy, 1, block, 1, 1, shared, nullptr, a.data(), nullptr), what);
}

std::string admission;  // reports/deepseek-v4-flash-mirage-admission-20260925
std::string parity;     // reports/deepseek-v4-0731-vllm-parity-20260927

std::vector<int> parse_list(const std::string& text) {
  std::vector<int> v;
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, ',')) v.push_back(std::stoi(item));
  return v;
}

// ======================================================= frozen pre-M3c kernels
// Verbatim copies of src/prefill_fp8_gemm.cu and src/prefill_wo.cu at M3c start
// (the "old" kernels of the gate and the benchmark).
namespace old_kernels {

__device__ __forceinline__ unsigned smem_u32(const void* pointer) {
  return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int Pending> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(Pending) : "memory");
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}
__device__ __forceinline__ void mma_e4m3(float (&d)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float e8m0(std::uint8_t bits) {
  __nv_fp8_e8m0 value;
  value.__x = bits;
  return static_cast<float>(value);
}
__device__ __forceinline__ float fma_rn(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

constexpr int kThreads = 256;
constexpr int kBn = 128;
constexpr int kBk = 128;
constexpr int kSmemLimit = 101376;

template <int BM>
struct Plan {
  static constexpr int warp_rows = BM / 2;
  static constexpr int m_tiles = warp_rows / 16;
  static constexpr int n_tiles = 4;
  static constexpr int a_bytes = BM * kBk;
  static constexpr int b_bytes = kBn * kBk;
  static constexpr int stage_bytes = a_bytes + b_bytes;
  static constexpr int stages = kSmemLimit / stage_bytes >= 4 ? 4 : 3;
  static constexpr int smem = stages * stage_bytes;
};

template <int BM>
__global__ void __launch_bounds__(kThreads, 1)
fp8_gemm(const std::uint8_t* __restrict__ a, const std::uint8_t* __restrict__ b,
         __nv_bfloat16* __restrict__ c, const std::uint8_t* __restrict__ sa,
         const std::uint8_t* __restrict__ sb, int m, int k, int lda, int ldc, int sa_stride) {
  using P = Plan<BM>;
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int warp_m = warp & 1, warp_n = warp >> 1;
  const int col0 = static_cast<int>(blockIdx.y) * kBn;
  const int row0 = static_cast<int>(blockIdx.x) * BM;
  const int blocks = k / kBk;
  const unsigned base = smem_u32(smem);
  const std::uint8_t* col_scales = sb + static_cast<std::size_t>(blockIdx.y) * blocks;
  const int g = lane >> 2;
  const std::uint8_t* scale_rows[P::m_tiles][2];
#pragma unroll
  for (int i = 0; i < P::m_tiles; ++i)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = row0 + warp_m * P::warp_rows + i * 16 + g + 8 * h;
      scale_rows[i][h] = sa + static_cast<std::size_t>(r < m ? r : 0) * sa_stride;
    }
  auto issue = [&](int kb, int stage) {
    const unsigned a_s = base + stage * P::stage_bytes;
    const unsigned b_s = a_s + P::a_bytes;
    for (int i = tid; i < BM * 8; i += kThreads) {
      const int r = i >> 3, ch = i & 7;
      const bool valid = row0 + r < m;
      const std::uint8_t* src = a + static_cast<std::size_t>(valid ? row0 + r : 0) * lda +
                                kb * kBk + ch * 16;
      cp_async16(a_s + r * kBk + ((ch ^ (r & 7)) << 4), src, valid);
    }
    for (int i = tid; i < kBn * 8; i += kThreads) {
      const int r = i >> 3, ch = i & 7;
      const std::uint8_t* src = b + static_cast<std::size_t>(col0 + r) * k + kb * kBk + ch * 16;
      cp_async16(b_s + r * kBk + ((ch ^ (r & 7)) << 4), src, true);
    }
  };
#pragma unroll
  for (int s = 0; s < P::stages - 1; ++s) {
    if (s < blocks) issue(s, s);
    cp_commit();
  }
  float acc[P::m_tiles][P::n_tiles][4];
#pragma unroll
  for (int i = 0; i < P::m_tiles; ++i)
#pragma unroll
    for (int j = 0; j < P::n_tiles; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0F;
  for (int kb = 0; kb < blocks; ++kb) {
    cp_wait<P::stages - 2>();
    __syncthreads();
    const int next = kb + P::stages - 1;
    if (next < blocks) issue(next, next % P::stages);
    cp_commit();
    const int stage = kb % P::stages;
    const unsigned a_s = base + stage * P::stage_bytes;
    const unsigned b_s = a_s + P::a_bytes;
    float part[P::m_tiles][P::n_tiles][4];
#pragma unroll
    for (int i = 0; i < P::m_tiles; ++i)
#pragma unroll
      for (int j = 0; j < P::n_tiles; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) part[i][j][e] = 0.0F;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      unsigned af[P::m_tiles][4];
#pragma unroll
      for (int i = 0; i < P::m_tiles; ++i) {
        const int r = warp_m * P::warp_rows + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int ch = 2 * s + (lane >> 4);
        ldsm_x4(af[i], a_s + r * kBk + ((ch ^ (r & 7)) << 4));
      }
      unsigned bf[P::n_tiles][2];
#pragma unroll
      for (int j = 0; j < P::n_tiles; j += 2) {
        const int r = warp_n * 32 + j * 8 + (lane & 7) + (lane >> 4) * 8;
        const int ch = 2 * s + ((lane >> 3) & 1);
        unsigned x[4];
        ldsm_x4(x, b_s + r * kBk + ((ch ^ (r & 7)) << 4));
        bf[j][0] = x[0];
        bf[j][1] = x[1];
        bf[j + 1][0] = x[2];
        bf[j + 1][1] = x[3];
      }
#pragma unroll
      for (int i = 0; i < P::m_tiles; ++i)
#pragma unroll
        for (int j = 0; j < P::n_tiles; ++j) mma_e4m3(part[i][j], af[i], bf[j][0], bf[j][1]);
    }
    const float sb_value = e8m0(col_scales[kb]);
#pragma unroll
    for (int i = 0; i < P::m_tiles; ++i) {
      const float s_lo = mul_rn(e8m0(__ldg(scale_rows[i][0] + kb)), sb_value);
      const float s_hi = mul_rn(e8m0(__ldg(scale_rows[i][1] + kb)), sb_value);
#pragma unroll
      for (int j = 0; j < P::n_tiles; ++j) {
        acc[i][j][0] = fma_rn(part[i][j][0], s_lo, acc[i][j][0]);
        acc[i][j][1] = fma_rn(part[i][j][1], s_lo, acc[i][j][1]);
        acc[i][j][2] = fma_rn(part[i][j][2], s_hi, acc[i][j][2]);
        acc[i][j][3] = fma_rn(part[i][j][3], s_hi, acc[i][j][3]);
      }
    }
  }
  cp_wait<0>();
  const int t4 = lane & 3;
#pragma unroll
  for (int i = 0; i < P::m_tiles; ++i) {
    const int r = row0 + warp_m * P::warp_rows + i * 16 + g;
#pragma unroll
    for (int j = 0; j < P::n_tiles; ++j) {
      const int col = col0 + warp_n * 32 + j * 8 + 2 * t4;
      if (r < m)
        *reinterpret_cast<__nv_bfloat162*>(c + static_cast<std::size_t>(r) * ldc + col) =
            __halves2bfloat162(__float2bfloat16_rn(acc[i][j][0]),
                               __float2bfloat16_rn(acc[i][j][1]));
      if (r + 8 < m)
        *reinterpret_cast<__nv_bfloat162*>(c + static_cast<std::size_t>(r + 8) * ldc + col) =
            __halves2bfloat162(__float2bfloat16_rn(acc[i][j][2]),
                               __float2bfloat16_rn(acc[i][j][3]));
    }
  }
}

template <int BM>
void fp8_launch(const void* a, const void* b, void* c, const void* sa, const void* sb, int m, int n, int k,
                int lda, int ldc, int sa_stride, cudaStream_t stream) {
  using P = Plan<BM>;
  const dim3 grid(static_cast<unsigned>((m + BM - 1) / BM), static_cast<unsigned>(n / kBn));
  fp8_gemm<BM><<<grid, kThreads, P::smem, stream>>>(
      static_cast<const std::uint8_t*>(a), static_cast<const std::uint8_t*>(b),
      static_cast<__nv_bfloat16*>(c), static_cast<const std::uint8_t*>(sa),
      static_cast<const std::uint8_t*>(sb), m, k, lda, ldc, sa_stride);
}
void fp8_prepare() {
  check(cudaFuncSetAttribute(fp8_gemm<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, Plan<128>::smem),
        "old prepare");
  check(cudaFuncSetAttribute(fp8_gemm<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, Plan<64>::smem),
        "old prepare");
  check(cudaFuncSetAttribute(fp8_gemm<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, Plan<32>::smem),
        "old prepare");
}
// block_m 0 = the old size rule.
void fp8(const void* a, const void* b, void* c, const void* sa, const void* sb, int m, int n, int k, int lda,
         int ldc, int sa_stride, cudaStream_t stream) {
  const long long tiles128 = static_cast<long long>(n / kBn) * ((m + 127) / 128);
  const long long tiles64 = static_cast<long long>(n / kBn) * ((m + 63) / 64);
  const int block_m = tiles128 >= 96 ? 128 : tiles64 >= 96 ? 64 : 32;
  if (block_m == 128) fp8_launch<128>(a, b, c, sa, sb, m, n, k, lda, ldc, sa_stride, stream);
  else if (block_m == 64) fp8_launch<64>(a, b, c, sa, sb, m, n, k, lda, ldc, sa_stride, stream);
  else fp8_launch<32>(a, b, c, sa, sb, m, n, k, lda, ldc, sa_stride, stream);
  check(cudaGetLastError(), "old fp8 launch");
}

// ---- old WO GEMM (block-scaled)
__device__ __forceinline__ void mma_block_scaled(float (&d)[4], const unsigned (&a)[4], unsigned b0,
                                                 unsigned b1, std::uint8_t sfa, std::uint8_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
      "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "r"(static_cast<unsigned>(sfa)), "n"(0), "n"(0),
        "r"(static_cast<unsigned>(sfb)), "n"(0), "n"(0));
}
struct WoProblem {
  const std::uint8_t* a;
  const int* sfa;
  const std::uint8_t* b;
  const int* sfb;
  __nv_bfloat16* c;
  long long a_group, b_group, sfa_group, sfb_group, c_group;
  int k_total, b_token, sfa_word, sfb_word, c_token;
  int rows, tokens;
};
constexpr int kWoBm = 128, kWoBn = 64, kWoBk = 128, kWoStages = 3;
constexpr int kWoStageBytes = (kWoBm + kWoBn) * kWoBk;
__global__ void __launch_bounds__(256, 1) wo_gemm(const WoProblem p) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int warp_m = warp & 3, warp_n = warp >> 2;
  const int g = static_cast<int>(blockIdx.z);
  const int row0 = static_cast<int>(blockIdx.x) * kWoBm, tok0 = static_cast<int>(blockIdx.y) * kWoBn;
  const std::uint8_t* a = p.a + g * p.a_group;
  const std::uint8_t* b = p.b + g * p.b_group;
  const int* sfa = p.sfa + g * p.sfa_group;
  const int* sfb = p.sfb + g * p.sfb_group;
  const unsigned base = smem_u32(smem);
  const int blocks = p.k_total / kWoBk;
  auto issue = [&](int kb, int stage) {
    const unsigned a_s = base + stage * kWoStageBytes, b_s = a_s + kWoBm * kWoBk;
    for (int i = tid; i < kWoBm * 8; i += 256) {
      const int r = i >> 3, ch = i & 7;
      cp_async16(a_s + r * kWoBk + ((ch ^ (r & 7)) << 4),
                 a + static_cast<std::size_t>(row0 + r) * p.k_total + kb * kWoBk + ch * 16, true);
    }
    for (int i = tid; i < kWoBn * 8; i += 256) {
      const int r = i >> 3, ch = i & 7;
      const bool valid = tok0 + r < p.tokens;
      cp_async16(b_s + r * kWoBk + ((ch ^ (r & 7)) << 4),
                 b + static_cast<std::size_t>(valid ? tok0 + r : 0) * p.b_token + kb * kWoBk + ch * 16, valid);
    }
  };
#pragma unroll
  for (int s = 0; s < kWoStages - 1; ++s) {
    if (s < blocks) issue(s, s);
    cp_commit();
  }
  const int group_id = lane >> 2, thread_id = lane & 3;
  float acc[2][4][4] = {};
  int sfa_row[2], sfb_tok[4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) sfa_row[mt] = row0 + warp_m * 32 + mt * 16 + group_id + (thread_id & 1) * 8;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int t = tok0 + warp_n * 32 + nt * 8 + group_id;
    sfb_tok[nt] = t < p.tokens ? t : 0;
  }
  int words_a[2] = {0, 0}, words_b[4] = {0, 0, 0, 0};
  for (int kb = 0; kb < blocks; ++kb) {
    cp_wait<kWoStages - 2>();
    __syncthreads();
    const int next = kb + kWoStages - 1;
    if (next < blocks) issue(next, next % kWoStages);
    cp_commit();
    if ((kb & 3) == 0) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) words_a[mt] = __ldg(sfa + (kb >> 2) * p.sfa_word + sfa_row[mt]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) words_b[nt] = __ldg(sfb + (kb >> 2) * p.sfb_word + sfb_tok[nt]);
    }
    std::uint8_t sa[2], sb[4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) sa[mt] = static_cast<std::uint8_t>((words_a[mt] >> ((kb & 3) * 8)) & 0xff);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) sb[nt] = static_cast<std::uint8_t>((words_b[nt] >> ((kb & 3) * 8)) & 0xff);
    const unsigned a_s = base + (kb % kWoStages) * kWoStageBytes, b_s = a_s + kWoBm * kWoBk;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      unsigned af[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r = warp_m * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int ch = 2 * s + (lane >> 4);
        ldsm_x4(af[mt], a_s + r * kWoBk + ((ch ^ (r & 7)) << 4));
      }
      unsigned bfr[4][2];
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        const int r = warp_n * 32 + nt * 8 + (lane & 7) + (lane >> 4) * 8;
        const int ch = 2 * s + ((lane >> 3) & 1);
        unsigned x[4];
        ldsm_x4(x, b_s + r * kWoBk + ((ch ^ (r & 7)) << 4));
        bfr[nt][0] = x[0];
        bfr[nt][1] = x[1];
        bfr[nt + 1][0] = x[2];
        bfr[nt + 1][1] = x[3];
      }
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) mma_block_scaled(acc[mt][nt], af[mt], bfr[nt][0], bfr[nt][1], sa[mt], sb[nt]);
    }
  }
  cp_wait<0>();
  __nv_bfloat16* c = p.c + g * p.c_group;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int r = row0 + warp_m * 32 + mt * 16 + group_id;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int t = tok0 + warp_n * 32 + nt * 8 + 2 * thread_id;
      if (t < p.tokens) {
        c[static_cast<std::size_t>(t) * p.c_token + r] = __float2bfloat16_rn(acc[mt][nt][0]);
        c[static_cast<std::size_t>(t) * p.c_token + r + 8] = __float2bfloat16_rn(acc[mt][nt][2]);
      }
      if (t + 1 < p.tokens) {
        c[static_cast<std::size_t>(t + 1) * p.c_token + r] = __float2bfloat16_rn(acc[mt][nt][1]);
        c[static_cast<std::size_t>(t + 1) * p.c_token + r + 8] = __float2bfloat16_rn(acc[mt][nt][3]);
      }
    }
  }
}
void wo_prepare() {
  check(cudaFuncSetAttribute(wo_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, kWoStages * kWoStageBytes),
        "old wo prepare");
}
void wo(const void* weights, long long a_group, const void* weight_scales, long long sfa_group, int sfa_word,
        const void* act, long long b_group, int b_token, const void* act_scales, long long sfb_group,
        int sfb_word, void* out, long long c_group, int c_token, int groups, int rows, int tokens, int k,
        cudaStream_t stream) {
  WoProblem p{};
  p.a = static_cast<const std::uint8_t*>(weights);
  p.sfa = static_cast<const int*>(weight_scales);
  p.b = static_cast<const std::uint8_t*>(act);
  p.sfb = static_cast<const int*>(act_scales);
  p.c = static_cast<__nv_bfloat16*>(out);
  p.a_group = a_group;
  p.b_group = b_group;
  p.sfa_group = sfa_group;
  p.sfb_group = sfb_group;
  p.c_group = c_group;
  p.k_total = k;
  p.b_token = b_token;
  p.sfa_word = sfa_word;
  p.sfb_word = sfb_word;
  p.c_token = c_token;
  p.rows = rows;
  p.tokens = tokens;
  wo_gemm<<<dim3(static_cast<unsigned>(rows / kWoBm), static_cast<unsigned>((tokens + kWoBn - 1) / kWoBn),
                 static_cast<unsigned>(groups)), 256, kWoStages * kWoStageBytes, stream>>>(p);
  check(cudaGetLastError(), "old wo launch");
}

}  // namespace old_kernels

// ================================================================ peak
namespace peak {

// Kind: 0 BF16 m16n8k16, 1 FP8 e4m3 m16n8k32, 2 kind::f8f6f4 e4m3 m16n8k32,
// 3 kind::mxf8f6f4 block_scale scale_vec::1X e4m3 m16n8k32 (ue8m0).
template <int Kind>
__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1,
                                    unsigned sf) {
  if constexpr (Kind == 0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    (void)sf;
  } else if constexpr (Kind == 1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    (void)sf;
  } else if constexpr (Kind == 2) {
    asm volatile(
        "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    (void)sf;
  } else {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sf), "n"(0), "n"(0), "r"(sf),
          "n"(0), "n"(0));
  }
}

template <int Kind, int Chains>
__global__ void __launch_bounds__(256) throughput(float* out, int iters, unsigned seed) {
  float d[Chains][4];
#pragma unroll
  for (int c = 0; c < Chains; ++c)
#pragma unroll
    for (int e = 0; e < 4; ++e) d[c][e] = 0.0F;
  // Small finite operands (0x38 = 1.0 in E4M3, 0x3f80 = 1.0 in BF16 pairs).
  const unsigned v = Kind == 0 ? 0x3c003c00U ^ (seed & 0x00010001U) : 0x30303030U ^ (seed & 0x01010101U);
  const unsigned a[4] = {v, v ^ threadIdx.x % 2, v, v};
  const unsigned sf = 127U;
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int c = 0; c < Chains; ++c) mma<Kind>(d[c], a, v, v ^ (c & 1), sf);
  }
  float s = 0.0F;
#pragma unroll
  for (int c = 0; c < Chains; ++c) s += d[c][0] + d[c][1] + d[c][2] + d[c][3];
  if (s == 1.2345F) out[0] = s;
}

__global__ void read_bw(const float4* __restrict__ p, long long n, int passes, float* out) {
  float4 s = make_float4(0.F, 0.F, 0.F, 0.F);
  for (int pass = 0; pass < passes; ++pass)
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
      const float4 v = __ldcg(p + i);
      s.x += v.x;
      s.y += v.y;
      s.z += v.z;
      s.w += v.w;
    }
  if (s.x + s.y + s.z + s.w == 1.2345F) out[0] = s.x;
}
__global__ void write_bw(float4* __restrict__ p, long long n) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<long long>(gridDim.x) * blockDim.x)
    p[i] = make_float4(1.F, 2.F, 3.F, static_cast<float>(i));
}

// TMA -> shared memory feed rate, no compute: one CTA per SM keeps INFLIGHT
// boxes of ROWS x BYTES in flight (one issuing thread, mbarrier per slot) and
// walks a tensor of `rows` x 4096 bytes, CTA c starting at row band c.
__device__ __forceinline__ unsigned smem_addr(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
template <int ROWS, int BYTES, int INFLIGHT>
__global__ void __launch_bounds__(32) tma_feed(const __grid_constant__ CUtensorMap map, int iters, int rows) {
  extern __shared__ unsigned char smem_raw[];
  const unsigned base = (smem_addr(smem_raw) + 1023U) & ~1023U;
  constexpr int kBox = ROWS * BYTES;
  const unsigned bar0 = base + INFLIGHT * kBox;
  if (threadIdx.x != 0) return;
  for (int s = 0; s < INFLIGHT; ++s)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bar0 + 8 * s) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  const int bands = rows / ROWS, kx = 4096 / BYTES;
  int band = static_cast<int>(blockIdx.x) % bands, kk = 0;
  for (int i = 0; i < iters; ++i) {
    const int slot = i % INFLIGHT;
    const unsigned bar = bar0 + 8 * slot;
    if (i >= INFLIGHT) {
      const unsigned parity = static_cast<unsigned>((i / INFLIGHT - 1) & 1);
      asm volatile(
          "{\n.reg .pred done;\nWAIT:\nmbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n@!done bra WAIT;\n}\n"
          :: "r"(bar), "r"(parity) : "memory");
    }
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(kBox) : "memory");
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(base + slot * kBox), "l"(reinterpret_cast<std::uint64_t>(&map)), "r"(bar), "r"(kk * BYTES),
           "r"(band * ROWS) : "memory");
    if (++kk == kx) {
      kk = 0;
      band = (band + static_cast<int>(gridDim.x)) % bands;
    }
  }
  for (int i = iters; i < iters + INFLIGHT; ++i) {
    if (i < INFLIGHT) continue;
    const int slot = i % INFLIGHT;
    const unsigned parity = static_cast<unsigned>((i / INFLIGHT - 1) & 1);
    asm volatile(
        "{\n.reg .pred done;\nWAIT:\nmbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n@!done bra WAIT;\n}\n"
        :: "r"(bar0 + 8 * slot), "r"(parity) : "memory");
  }
}

float elapsed(const std::function<void()>& run) {
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  run();
  check(cudaEventRecord(start), "record");
  run();
  check(cudaEventRecord(stop), "record");
  check(cudaEventSynchronize(stop), "sync");
  float ms = 0.F;
  check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return ms;
}

template <int Kind>
void run_kind(const char* name, double flop_per_mma, int sms, float* out) {
  // Dependent-chain latency: one warp, one chain.
  const int latency_iters = 20000;
  const float lat_ms = elapsed([&] { throughput<Kind, 1><<<1, 32>>>(out, latency_iters, 1); });
  std::printf("%-44s chain latency %6.2f ns", name, lat_ms * 1e6 / latency_iters);
  for (int warps : {4, 8}) {
    const int iters = 4000;
    const float ms = elapsed([&] { throughput<Kind, 8><<<sms * 2, warps * 32>>>(out, iters, 1); });
    const double mmas = static_cast<double>(sms) * 2 * warps * 8 * iters;
    std::printf(" | %d warps x 2 CTA/SM: %7.1f TFLOPS", warps, mmas * flop_per_mma / (ms * 1e-3) / 1e12);
  }
  std::printf("\n");
  check(cudaGetLastError(), name);
}

void run(int sms) {
  cudaDeviceProp prop{};
  check(cudaGetDeviceProperties(&prop, 0), "props");
  int clock_khz = 0, mem_khz = 0, bus = 0;
  cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0);
  cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, 0);
  cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, 0);
  std::printf("device %s sm_%d%d, %d SMs, clock %d kHz, L2 %d KiB, smem/SM %zu, smem/block optin %zu, "
              "regs/SM %d, mem clock %d kHz, bus %d bit\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount, clock_khz, prop.l2CacheSize / 1024,
              prop.sharedMemPerMultiprocessor, prop.sharedMemPerBlockOptin, prop.regsPerMultiprocessor, mem_khz,
              bus);
  Buffer out(64);
  float* o = static_cast<float*>(out.data);
  run_kind<0>("BF16 m16n8k16 (f32 acc)", 4096.0, sms, o);
  run_kind<1>("FP8 e4m3 m16n8k32 (f32 acc)", 8192.0, sms, o);
  run_kind<2>("kind::f8f6f4 e4m3 m16n8k32", 8192.0, sms, o);
  run_kind<3>("kind::mxf8f6f4 block_scale 1X e4m3 m16n8k32", 8192.0, sms, o);
  // TMA feed rate for the GEMM operand boxes, from an L2-resident 8 MiB tensor
  // and from a 1 GiB (DRAM) tensor.
  {
    const long long l2_rows = 2048, dram_rows = 262144;
    Buffer l2_src(l2_rows * 4096), dram_src(dram_rows * 4096);
    auto feed = [&](auto kernel, int rows_box, int bytes_box, int inflight, const Buffer& src, long long rows,
                    const char* name) {
      CUtensorMap map{};
      const cuuint64_t dims[2] = {4096, static_cast<cuuint64_t>(rows)};
      const cuuint64_t strides[1] = {4096};
      const cuuint32_t box[2] = {static_cast<cuuint32_t>(bytes_box), static_cast<cuuint32_t>(rows_box)};
      const cuuint32_t elements[2] = {1, 1};
      check(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, src.data, dims, strides, box, elements,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE,
                                   bytes_box == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
            "feed map");
      const int shared = 1024 + inflight * rows_box * bytes_box + 8 * inflight;
      check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared), "feed attr");
      const int iters = 4000;
      const float ms = elapsed([&] { kernel<<<sms, 32, shared>>>(map, iters, static_cast<int>(rows)); });
      check(cudaGetLastError(), "feed");
      std::printf("TMA feed %-30s %d x %3d B boxes, %2d in flight (%5.1f KiB): %7.1f GB/s\n", name, rows_box,
                  bytes_box, inflight, inflight * rows_box * bytes_box / 1024.0,
                  static_cast<double>(sms) * iters * rows_box * bytes_box / (ms * 1e-3) / 1e9);
    };
    // Warm the L2-resident source.
    read_bw<<<sms * 8, 256>>>(static_cast<const float4*>(l2_src.data), l2_rows * 4096 / 16, 2, o);
    feed(tma_feed<128, 128, 6>, 128, 128, 6, l2_src, l2_rows, "L2 8 MiB");
    feed(tma_feed<128, 128, 3>, 128, 128, 3, l2_src, l2_rows, "L2 8 MiB");
    feed(tma_feed<128, 64, 12>, 128, 64, 12, l2_src, l2_rows, "L2 8 MiB");
    feed(tma_feed<128, 64, 6>, 128, 64, 6, l2_src, l2_rows, "L2 8 MiB");
    feed(tma_feed<256, 64, 6>, 256, 64, 6, l2_src, l2_rows, "L2 8 MiB");
    feed(tma_feed<128, 128, 6>, 128, 128, 6, dram_src, dram_rows, "DRAM 1 GiB");
    feed(tma_feed<128, 64, 12>, 128, 64, 12, dram_src, dram_rows, "DRAM 1 GiB");
  }
  // L2 / DRAM bandwidth.
  {
    const long long small = 8LL << 20, big = 1LL << 30;
    Buffer s(small), b(big);
    const float l2_ms = elapsed([&] {
      read_bw<<<sms * 8, 256>>>(static_cast<const float4*>(s.data), small / 16, 20, o);
    });
    std::printf("L2 read (8 MiB x 20 passes, ld.cg): %7.1f GB/s\n", small * 20.0 / (l2_ms * 1e-3) / 1e9);
    const float rd_ms = elapsed([&] { read_bw<<<sms * 8, 256>>>(static_cast<const float4*>(b.data), big / 16, 1, o); });
    std::printf("DRAM read (1 GiB): %7.1f GB/s\n", big / (rd_ms * 1e-3) / 1e9);
    const float wr_ms = elapsed([&] { write_bw<<<sms * 8, 256>>>(static_cast<float4*>(b.data), big / 16); });
    std::printf("DRAM write (1 GiB): %7.1f GB/s\n", big / (wr_ms * 1e-3) / 1e9);
    check(cudaGetLastError(), "bandwidth");
  }
}

}  // namespace peak

// ================================================================ timing
// Each timed launch starts with a clean, cold L2: a read of 64 MiB (> 24 MiB
// L2) evicts the operands and writes back dirty lines of earlier launches
// before the start event (a memset flush would leave the L2 full of dirty
// lines whose write-back the timed kernel would pay).
struct Timer {
  cudaEvent_t start{}, stop{};
  Buffer flush{64ULL << 20}, sink{64};
  Timer() {
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
  }
  ~Timer() {
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }
  // Median over reps of one launch after an L2 flush.
  float median_us(const std::function<void()>& run, int reps) {
    std::vector<float> t;
    run();  // warm-up (module load, attributes)
    check(cudaDeviceSynchronize(), "warm-up");
    for (int r = 0; r < reps; ++r) {
      peak::read_bw<<<384, 256>>>(static_cast<const float4*>(flush.data), static_cast<long long>(flush.bytes / 16),
                                  1, static_cast<float*>(sink.data));
      check(cudaGetLastError(), "flush");
      check(cudaEventRecord(start), "record");
      run();
      check(cudaEventRecord(stop), "record");
      check(cudaEventSynchronize(stop), "sync");
      float ms = 0.F;
      check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
      t.push_back(ms * 1000.F);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
  }
};

// ============================================================ fp8 gemm
struct Fp8Shape {
  const char* name;
  std::string cubin;
  int n, k, ldc;  // ldc: the cubin's compiled C row stride (its full N)
};
std::vector<Fp8Shape> fp8_shapes() {
  return {
      {"QKV-A fused (N1536,K4096)", admission + "/native-aot/cubins/shared_up.cubin", 1536, 4096, 2048},
      {"WQ-B (N16384,K1024)", admission + "/attention-aot-connected/cubins/wq_b.cubin", 16384, 1024, 32768},
      {"Indexer WQ-B (N8192,K1024)", admission + "/attention-aot-indexer/cubins/index_wq_b.cubin", 8192, 1024,
       8192},
  };
}

// Tile configurations of the new kernel exercised by the gate and the bench:
// {block_m, band, store} of mirage_deepseek_v4_prefill_fp8_gemm_tuned ({0, 0, 0}
// = the auto choice of mirage_deepseek_v4_prefill_fp8_gemm): 128 / 64 / 32-row
// tiles, raster band 1 (rows fastest) and 64 (clamped: all slabs, the band a
// large activation gets), 4-byte stores.
struct Fp8Config {
  int block_m, band, store;
};
const std::vector<Fp8Config> kFp8Configs = {{0, 0, 0},  {128, 0, 0}, {64, 0, 0}, {32, 0, 0},
                                            {128, 1, 0}, {128, 64, 0}, {128, 0, 1}};
std::string config_name(const Fp8Config& cfg) {
  if (cfg.block_m == 0) return "auto";
  return std::to_string(cfg.block_m) + "x128" + (cfg.band ? "/band" + std::to_string(cfg.band) : "") +
         (cfg.store == 1 ? "/st4" : "");
}
cudaError_t run_fp8(const Fp8Config& cfg, const void* a, const void* b, void* c, const void* sa, const void* sb,
                    int m, int n, int k, int lda, int ldc, int sa_stride) {
  if (cfg.block_m == 0)
    return mirage_deepseek_v4_prefill_fp8_gemm(a, b, c, sa, sb, m, n, k, lda, ldc, sa_stride, 0, nullptr);
  return mirage_deepseek_v4_prefill_fp8_gemm_tuned(a, b, c, sa, sb, m, n, k, lda, ldc, sa_stride, cfg.block_m, 0,
                                                   cfg.band, cfg.store, nullptr);
}

void test_fp8(const std::vector<int>& rows) {
  std::uint64_t seed = 1000;
  for (const auto& shape : fp8_shapes()) {
    Module aot(shape.cubin, "fp8_gemm_kernel__kernel", 20608);
    const int kb = shape.k / 128;
    Buffer b(static_cast<std::size_t>(shape.n) * shape.k), sb(static_cast<std::size_t>(shape.n / 128) * kb);
    fill(b, ++seed);
    fill(sb, ++seed, 118, 12);
    for (const int m : rows) {
      Buffer a(static_cast<std::size_t>(m) * shape.k), sa(static_cast<std::size_t>(m) * kb);
      fill(a, ++seed);
      fill(sa, ++seed, 118, 12);
      const std::size_t out = static_cast<std::size_t>(m) * shape.n;
      Buffer c_row(out * 2), c_grid(static_cast<std::size_t>(m) * shape.ldc * 2), c_old(out * 2), c_new(out * 2);
      CUdeviceptr pa = a.ptr(), pb = b.ptr(), pc = c_grid.ptr(), psa = sa.ptr(), psb = sb.ptr();
      int rows_arg = m;
      launch(aot.function, shape.n / 128, (m + 31) / 32, 128, 20608, {&pa, &pb, &pc, &psa, &psb, &rows_arg},
             "aot fp8 gemm");
      for (int r = 0; r < m; ++r) {  // the decode launch: the row alone
        CUdeviceptr ra = pa + static_cast<std::size_t>(r) * shape.k;
        CUdeviceptr rs = psa + static_cast<std::size_t>(r) * kb;
        CUdeviceptr rc = c_row.ptr() + static_cast<std::size_t>(r) * shape.n * 2;
        int one = 1;
        launch(aot.function, shape.n / 128, 1, 128, 20608, {&ra, &pb, &rc, &rs, &psb, &one}, "aot row");
      }
      old_kernels::fp8(a.data, b.data, c_old.data, sa.data, sb.data, m, shape.n, shape.k, shape.k, shape.n, kb,
                       nullptr);
      const auto row_alone = c_row.download<std::uint16_t>(out);
      const auto grid_y = c_grid.download<std::uint16_t>(static_cast<std::size_t>(m) * shape.ldc);
      std::vector<std::uint16_t> packed(out);
      for (int r = 0; r < m; ++r)
        std::copy(grid_y.begin() + static_cast<std::ptrdiff_t>(r) * shape.ldc,
                  grid_y.begin() + static_cast<std::ptrdiff_t>(r) * shape.ldc + shape.n,
                  packed.begin() + static_cast<std::ptrdiff_t>(r) * shape.n);
      const std::string tag = std::string("fp8 ") + shape.name + " M=" + std::to_string(m);
      compare(tag + ": cubin grid.y == cubin row alone", row_alone, packed);
      compare(tag + ": old == cubin row alone", row_alone, c_old.download<std::uint16_t>(out));
      for (const auto& cfg : kFp8Configs) {
        check(cudaMemset(c_new.data, 0xff, c_new.bytes), "poison");
        check(run_fp8(cfg, a.data, b.data, c_new.data, sa.data, sb.data, m, shape.n, shape.k, shape.k, shape.n, kb),
              "new fp8 gemm");
        compare(tag + ": new " + config_name(cfg) + " == cubin row alone", row_alone,
                c_new.download<std::uint16_t>(out));
      }
      if (m >= 31) {
        // Row subset [r0, r0 + n) through offset pointers (A, scales, C), as the
        // layer calls it on a rank's rows or a row block.
        const int r0 = m / 3 + 1, n = m - r0 - 1;
        check(cudaMemset(c_new.data, 0xff, c_new.bytes), "poison");
        check(mirage_deepseek_v4_prefill_fp8_gemm(static_cast<const std::uint8_t*>(a.data) + std::size_t(r0) * shape.k,
                                                  b.data,
                                                  static_cast<std::uint16_t*>(c_new.data) + std::size_t(r0) * shape.n,
                                                  static_cast<const std::uint8_t*>(sa.data) + std::size_t(r0) * kb,
                                                  sb.data, n, shape.n, shape.k, shape.k, shape.n, kb, 0, nullptr),
              "new fp8 gemm (rows)");
        const auto got = c_new.download<std::uint16_t>(out);
        const std::vector<std::uint16_t> want(row_alone.begin() + std::ptrdiff_t(r0) * shape.n,
                                              row_alone.begin() + std::ptrdiff_t(r0 + n) * shape.n);
        const std::vector<std::uint16_t> have(got.begin() + std::ptrdiff_t(r0) * shape.n,
                                              got.begin() + std::ptrdiff_t(r0 + n) * shape.n);
        compare(tag + ": new auto rows [" + std::to_string(r0) + ", " + std::to_string(r0 + n) +
                    ") via offset pointers == cubin row alone",
                want, have);
      }
    }
  }
}

// ============================================================== WO gemm
// WO-A: 4 groups x [1024 x 4096] weights, activations [M][4][4096], scale words
// [4][8][padded], out [M][4][1024]. WO-B: [4096 x 4096], [M][4096], [8][padded],
// out [M][4096]. The decode launches of the admitted cubins run per token (n = 1).
template <int Rank>
void tensor_map(CUtensorMap& map, CUtensorMapDataType type, CUdeviceptr pointer,
                std::array<cuuint64_t, Rank> dims, std::array<cuuint64_t, Rank - 1> strides,
                std::array<cuuint32_t, Rank> box, CUtensorMapSwizzle swizzle) {
  std::array<cuuint32_t, Rank> elements{};
  elements.fill(1);
  check(cuTensorMapEncodeTiled(&map, type, Rank, reinterpret_cast<void*>(pointer), dims.data(), strides.data(),
                               box.data(), elements.data(), CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
        "tensor map");
}

struct WoCubins {
  Module woa, wob;
  static std::string entry(const std::string& path) {
    std::ifstream file(path);
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const auto key = text.find("\"entry\"");
    const auto open = text.find('"', text.find(':', key) + 1);
    return text.substr(open + 1, text.find('"', open + 1) - open - 1);
  }
  WoCubins()
      : woa(parity + "/woa-native/aot/woa.cubin", entry(parity + "/woa-native/aot/receipt.json").c_str(), 95616),
        wob(parity + "/wob-native/aot/wob.cubin", entry(parity + "/wob-native/aot/receipt.json").c_str(), 98816) {}
  // One token (n = 1): act [4][4096], scale words [32][4] (word (g, w) at (g * 8 + w) * 4).
  void woa_token(CUdeviceptr weight, CUdeviceptr wscale, CUdeviceptr act, CUdeviceptr act_scale,
                 CUdeviceptr dst) const {
    std::array<CUtensorMap, 5> maps{};
    tensor_map<3>(maps[0], CU_TENSOR_MAP_DATA_TYPE_UINT8, weight, {4096, 1024, 4}, {4096, 4194304}, {128, 128, 1},
                  CU_TENSOR_MAP_SWIZZLE_128B);
    tensor_map<3>(maps[1], CU_TENSOR_MAP_DATA_TYPE_UINT8, act, {4096, 1, 4}, {4096, 4096}, {128, 16, 1},
                  CU_TENSOR_MAP_SWIZZLE_128B);
    tensor_map<2>(maps[2], CU_TENSOR_MAP_DATA_TYPE_INT32, wscale, {1024, 32}, {4096}, {128, 1},
                  CU_TENSOR_MAP_SWIZZLE_NONE);
    tensor_map<2>(maps[3], CU_TENSOR_MAP_DATA_TYPE_INT32, act_scale, {4, 32}, {16}, {16, 1},
                  CU_TENSOR_MAP_SWIZZLE_NONE);
    tensor_map<3>(maps[4], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dst, {1, 1024, 4}, {8192, 2048}, {16, 128, 1},
                  CU_TENSOR_MAP_SWIZZLE_NONE);
    CUdeviceptr c = dst, null{};
    std::uint32_t mm = 1024, nn = 1, k = 4096, stride_m = 1, stride_n = 4096, stride_batch = 1024;
    std::array<void*, 18> args{&c, &null, &null, &null, &null, &null, &null, &mm, &nn, &k, &stride_m, &stride_n,
                               &stride_batch, &maps[0], &maps[1], &maps[2], &maps[3], &maps[4]};
    check(cuLaunchKernel(woa.function, 48, 1, 1, 384, 1, 1, 95616, nullptr, args.data(), nullptr), "woa cubin");
  }
  // One token: act [4096], scale words [8][4] (word w at w * 4).
  void wob_token(CUdeviceptr weight, CUdeviceptr wscale, CUdeviceptr act, CUdeviceptr act_scale,
                 CUdeviceptr dst) const {
    std::array<CUtensorMap, 5> maps{};
    tensor_map<2>(maps[0], CU_TENSOR_MAP_DATA_TYPE_UINT8, weight, {4096, 4096}, {4096}, {64, 128},
                  CU_TENSOR_MAP_SWIZZLE_64B);
    tensor_map<2>(maps[1], CU_TENSOR_MAP_DATA_TYPE_UINT8, act, {4096, 1}, {4096}, {64, 16},
                  CU_TENSOR_MAP_SWIZZLE_64B);
    tensor_map<2>(maps[2], CU_TENSOR_MAP_DATA_TYPE_INT32, wscale, {4096, 8}, {16384}, {128, 1},
                  CU_TENSOR_MAP_SWIZZLE_NONE);
    tensor_map<2>(maps[3], CU_TENSOR_MAP_DATA_TYPE_INT32, act_scale, {4, 8}, {16}, {16, 1},
                  CU_TENSOR_MAP_SWIZZLE_NONE);
    tensor_map<2>(maps[4], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dst, {4096, 4096}, {8192}, {16, 128},
                  CU_TENSOR_MAP_SWIZZLE_NONE);
    CUdeviceptr c = dst, null{};
    std::uint32_t mm = 4096, nn = 1, k = 4096, stride_m = 1, stride_n = 4096, stride_batch = 0;
    std::array<void*, 18> args{&c, &null, &null, &null, &null, &null, &null, &mm, &nn, &k, &stride_m, &stride_n,
                               &stride_batch, &maps[0], &maps[1], &maps[2], &maps[3], &maps[4]};
    check(cuLaunchKernel(wob.function, 48, 1, 1, 384, 1, 1, 98816, nullptr, args.data(), nullptr), "wob cubin");
  }
};

struct WoCase {
  bool is_a;  // WO-A (4 groups) or WO-B
  int m, padded;
  const char* name() const { return is_a ? "WO-A (4 x 1024 x 4096)" : "WO-B (4096 x 4096)"; }
  int groups() const { return is_a ? 4 : 1; }
  std::size_t weight_bytes() const { return 4096ULL * 4096; }
  std::size_t wscale_words() const { return is_a ? 4ULL * 8 * 1024 : 8ULL * 4096; }
  std::size_t act_bytes() const { return static_cast<std::size_t>(m) * (is_a ? 16384 : 4096); }
  std::size_t ascale_words() const { return static_cast<std::size_t>(groups()) * 8 * padded; }
  std::size_t out_elems() const { return static_cast<std::size_t>(m) * 4096; }
  double flops() const { return 2.0 * m * 4096.0 * 4096.0; }
};

using WoFn = std::function<void(const void*, long long, const void*, long long, int, const void*, long long, int,
                                const void*, long long, int, void*, long long, int, int, int, int, int,
                                cudaStream_t)>;
void run_wo(const WoFn& fn, const WoCase& cs, const Buffer& w, const Buffer& ws, const Buffer& act,
            const Buffer& as, void* out) {
  if (cs.is_a)
    fn(w.data, 1024LL * 4096, ws.data, 8192, 1024, act.data, 4096, 16384, as.data, 8LL * cs.padded, cs.padded, out,
       1024, 4096, 4, 1024, cs.m, 4096, nullptr);
  else
    fn(w.data, 0, ws.data, 0, 4096, act.data, 0, 4096, as.data, 0, cs.padded, out, 0, 4096, 1, 4096, cs.m, 4096,
       nullptr);
}
const WoFn kNewWo = [](const void* a, long long ag, const void* sa, long long sag, int saw, const void* b,
                       long long bg, int bt, const void* sb, long long sbg, int sbw, void* c, long long cg, int ct,
                       int groups, int rows, int tokens, int k, cudaStream_t s) {
  check(mirage_deepseek_v4_prefill_wo_gemm(a, ag, sa, sag, saw, b, bg, bt, sb, sbg, sbw, c, cg, ct, groups, rows,
                                           tokens, k, s),
        "new wo gemm");
};
// WO tile configurations of mirage_deepseek_v4_prefill_wo_gemm_tuned gated and
// benchmarked besides the default entry: {config, band}.
struct WoConfig {
  int config, band;
};
const std::vector<WoConfig> kWoConfigs = {{1, 0}, {2, 0}, {3, 0}, {1, 1}, {1, 8}};
std::string wo_config_name(const WoConfig& cfg) {
  static const char* names[] = {"auto", "128x128", "256x128", "128x64"};
  return std::string(names[cfg.config]) + (cfg.band ? "/band" + std::to_string(cfg.band) : "");
}
WoFn tuned_wo(const WoConfig cfg) {
  return [cfg](const void* a, long long ag, const void* sa, long long sag, int saw, const void* b, long long bg,
               int bt, const void* sb, long long sbg, int sbw, void* c, long long cg, int ct, int groups, int rows,
               int tokens, int k, cudaStream_t s) {
    check(mirage_deepseek_v4_prefill_wo_gemm_tuned(a, ag, sa, sag, saw, b, bg, bt, sb, sbg, sbw, c, cg, ct, groups,
                                                   rows, tokens, k, cfg.config, 0, cfg.band, s),
          "new wo gemm (tuned)");
  };
}
const WoFn kOldWo = [](const void* a, long long ag, const void* sa, long long sag, int saw, const void* b,
                       long long bg, int bt, const void* sb, long long sbg, int sbw, void* c, long long cg, int ct,
                       int groups, int rows, int tokens, int k, cudaStream_t s) {
  old_kernels::wo(a, ag, sa, sag, saw, b, bg, bt, sb, sbg, sbw, c, cg, ct, groups, rows, tokens, k, s);
};

void test_wo(const std::vector<int>& rows) {
  WoCubins cubins;
  std::uint64_t seed = 5000;
  for (const bool is_a : {true, false}) {
    WoCase base{is_a, 1, 4};
    Buffer w(base.weight_bytes()), ws(base.wscale_words() * 4);
    fill(w, ++seed);
    fill(ws, ++seed, 118, 12);
    for (const int m : rows) {
      const WoCase cs{is_a, m, (m + 3) / 4 * 4};
      Buffer act(cs.act_bytes()), as(cs.ascale_words() * 4);
      fill(act, ++seed);
      fill(as, ++seed, 118, 12);
      // Per-token scale words in the decode layout (n_padded = 4).
      const auto words = as.download<std::int32_t>(cs.ascale_words());
      const int wpt = cs.groups() * 8;  // words per token
      std::vector<std::int32_t> token_words(static_cast<std::size_t>(m) * wpt * 4, 0);
      for (int t = 0; t < m; ++t)
        for (int g = 0; g < cs.groups(); ++g)
          for (int w8 = 0; w8 < 8; ++w8)
            token_words[(static_cast<std::size_t>(t) * wpt + g * 8 + w8) * 4] =
                words[static_cast<std::size_t>(g) * 8 * cs.padded + static_cast<std::size_t>(w8) * cs.padded + t];
      Buffer tw(token_words.size() * 4);
      tw.upload(token_words);
      Buffer ref(cs.out_elems() * 2), old(cs.out_elems() * 2), now(cs.out_elems() * 2);
      const std::size_t act_token = is_a ? 16384 : 4096;
      for (int t = 0; t < m; ++t) {
        const CUdeviceptr act_t = act.ptr() + t * act_token, sc_t = tw.ptr() + static_cast<std::size_t>(t) * wpt * 16,
                          dst = ref.ptr() + t * 8192ULL;
        if (is_a) cubins.woa_token(w.ptr(), ws.ptr(), act_t, sc_t, dst);
        else cubins.wob_token(w.ptr(), ws.ptr(), act_t, sc_t, dst);
      }
      run_wo(kOldWo, cs, w, ws, act, as, old.data);
      const auto want = ref.download<std::uint16_t>(cs.out_elems());
      const std::string tag = std::string(cs.name()) + " M=" + std::to_string(m);
      compare(tag + ": old == cubin n=1 per token", want, old.download<std::uint16_t>(cs.out_elems()));
      check(cudaMemset(now.data, 0xff, now.bytes), "poison");
      run_wo(kNewWo, cs, w, ws, act, as, now.data);
      compare(tag + ": new auto == cubin n=1 per token", want, now.download<std::uint16_t>(cs.out_elems()));
      for (const auto& cfg : kWoConfigs) {
        check(cudaMemset(now.data, 0xff, now.bytes), "poison");
        run_wo(tuned_wo(cfg), cs, w, ws, act, as, now.data);
        compare(tag + ": new " + wo_config_name(cfg) + " == cubin n=1 per token", want,
                now.download<std::uint16_t>(cs.out_elems()));
      }
      if (m >= 31) {
        // Token slice [t0, m) (t0 a multiple of 4) through offset activation,
        // scale-word and output pointers, as the layer's all-reduce slices.
        const int t0 = m / 8 * 4, n = m - t0;
        check(cudaMemset(now.data, 0xff, now.bytes), "poison");
        const auto* act_t = static_cast<const std::uint8_t*>(act.data) + std::size_t(t0) * act_token;
        const int* as_t = static_cast<const int*>(as.data) + t0;
        auto* out_t = static_cast<std::uint16_t*>(now.data) + std::size_t(t0) * 4096;
        if (is_a)
          check(mirage_deepseek_v4_prefill_wo_gemm(w.data, 1024LL * 4096, ws.data, 8192, 1024, act_t, 4096, 16384,
                                                   as_t, 8LL * cs.padded, cs.padded, out_t, 1024, 4096, 4, 1024, n,
                                                   4096, nullptr),
                "new wo gemm (slice)");
        else
          check(mirage_deepseek_v4_prefill_wo_gemm(w.data, 0, ws.data, 0, 4096, act_t, 0, 4096, as_t, 0, cs.padded,
                                                   out_t, 0, 4096, 1, 4096, n, 4096, nullptr),
                "new wo gemm (slice)");
        const auto got = now.download<std::uint16_t>(cs.out_elems());
        const std::vector<std::uint16_t> want_s(want.begin() + std::ptrdiff_t(t0) * 4096, want.end());
        const std::vector<std::uint16_t> have_s(got.begin() + std::ptrdiff_t(t0) * 4096, got.end());
        compare(tag + ": new auto tokens [" + std::to_string(t0) + ", " + std::to_string(m) +
                    ") via offset pointers == cubin n=1 per token",
                want_s, have_s);
      }
    }
  }
}

// ================================================================ bench
void bench_fp8(const std::vector<int>& rows, int reps, Timer& timer, bool all_configs) {
  std::printf("\nFP8 GEMM (TileLang twin), median of %d cold-L2 runs\n", reps);
  std::printf("%-28s %6s | %10s %8s | %10s %8s | %6s\n", "shape", "M", "old us", "TFLOPS", "new us", "TFLOPS",
              "speedup");
  for (const auto& shape : fp8_shapes()) {
    const int kb = shape.k / 128;
    Buffer b(static_cast<std::size_t>(shape.n) * shape.k), sb(static_cast<std::size_t>(shape.n / 128) * kb);
    fill(b, 11);
    fill(sb, 12, 118, 12);
    for (const int m : rows) {
      Buffer a(static_cast<std::size_t>(m) * shape.k), sa(static_cast<std::size_t>(m) * kb),
          c(static_cast<std::size_t>(m) * shape.n * 2);
      fill(a, 13);
      fill(sa, 14, 118, 12);
      const float old_us = timer.median_us(
          [&] {
            old_kernels::fp8(a.data, b.data, c.data, sa.data, sb.data, m, shape.n, shape.k, shape.k, shape.n, kb,
                             nullptr);
          },
          reps);
      const float new_us = timer.median_us(
          [&] {
            check(mirage_deepseek_v4_prefill_fp8_gemm(a.data, b.data, c.data, sa.data, sb.data, m, shape.n, shape.k,
                                                      shape.k, shape.n, kb, 0, nullptr),
                  "new fp8");
          },
          reps);
      const double flops = 2.0 * m * shape.n * static_cast<double>(shape.k);
      std::printf("%-28s %6d | %10.1f %8.1f | %10.1f %8.1f | %6.2fx", shape.name, m, old_us,
                  flops / old_us * 1e-6, new_us, flops / new_us * 1e-6, old_us / new_us);
      if (all_configs)
        for (const auto& cfg : kFp8Configs) {
          if (cfg.block_m == 0) continue;  // "new" above
          const float us = timer.median_us(
              [&] {
                check(run_fp8(cfg, a.data, b.data, c.data, sa.data, sb.data, m, shape.n, shape.k, shape.k, shape.n,
                              kb),
                      "new fp8 tuned");
              },
              reps);
          std::printf(" | %s %.1f", config_name(cfg).c_str(), us);
        }
      std::printf("\n");
      std::fflush(stdout);
    }
  }
}

void bench_wo(const std::vector<int>& rows, int reps, Timer& timer, bool all_configs) {
  std::printf("\nWO GEMM (DeepGEMM block-scaled twin), median of %d cold-L2 runs\n", reps);
  std::printf("%-28s %6s | %10s %8s | %10s %8s | %6s\n", "shape", "M", "old us", "TFLOPS", "new us", "TFLOPS",
              "speedup");
  for (const bool is_a : {true, false}) {
    WoCase base{is_a, 1, 4};
    Buffer w(base.weight_bytes()), ws(base.wscale_words() * 4);
    fill(w, 21);
    fill(ws, 22, 118, 12);
    for (const int m : rows) {
      const WoCase cs{is_a, m, (m + 3) / 4 * 4};
      Buffer act(cs.act_bytes()), as(cs.ascale_words() * 4), out(cs.out_elems() * 2);
      fill(act, 23);
      fill(as, 24, 118, 12);
      const float old_us = timer.median_us([&] { run_wo(kOldWo, cs, w, ws, act, as, out.data); }, reps);
      const float new_us = timer.median_us([&] { run_wo(kNewWo, cs, w, ws, act, as, out.data); }, reps);
      std::printf("%-28s %6d | %10.1f %8.1f | %10.1f %8.1f | %6.2fx", cs.name(), m, old_us,
                  cs.flops() / old_us * 1e-6, new_us, cs.flops() / new_us * 1e-6, old_us / new_us);
      if (all_configs)
        for (const auto& cfg : kWoConfigs) {
          const float us = timer.median_us([&] { run_wo(tuned_wo(cfg), cs, w, ws, act, as, out.data); }, reps);
          std::printf(" | %s %.1f", wo_config_name(cfg).c_str(), us);
        }
      std::printf("\n");
      std::fflush(stdout);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  std::string reports, only;
  std::vector<int> rows{1, 31, 2048, 8192}, bench_rows{512, 2048, 4096, 8192};
  int reps = 9;
  bool all_configs = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--reports" && i + 1 < argc) reports = argv[++i];
    else if (arg == "--only" && i + 1 < argc) only = argv[++i];
    else if (arg == "--rows" && i + 1 < argc) rows = parse_list(argv[++i]);
    else if (arg == "--bench-rows" && i + 1 < argc) bench_rows = parse_list(argv[++i]);
    else if (arg == "--reps" && i + 1 < argc) reps = std::max(7, std::stoi(argv[++i]));
    else if (arg == "--all-configs") all_configs = true;

  }
  if (reports.empty()) {
    std::fprintf(stderr, "usage: %s --reports DIR [--only peak|fp8|wo|bench|bench_fp8|bench_wo]\n", argv[0]);
    return 2;
  }
  admission = reports + "/deepseek-v4-flash-mirage-admission-20260925";
  parity = reports + "/deepseek-v4-0731-vllm-parity-20260927";
  try {
    check(cuInit(0), "cuInit");
    check(cudaFree(nullptr), "context");
    int sms = 0;
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "sms");
    check(mirage_deepseek_v4_prefill_fp8_gemm_prepare(), "prepare fp8");
    check(mirage_deepseek_v4_prefill_wo_prepare(), "prepare wo");
    old_kernels::fp8_prepare();
    old_kernels::wo_prepare();
    auto want = [&](const char* section) {
      if (only.empty()) return std::string(section) != "peak";
      if (only == section) return true;
      return only == "bench" && std::string(section).rfind("bench_", 0) == 0;
    };
    if (want("peak")) peak::run(sms);

    if (want("fp8")) test_fp8(rows);
    if (want("wo")) test_wo(rows);
    if (want("bench_fp8") || want("bench_wo")) {
      Timer timer;
      if (want("bench_fp8")) bench_fp8(bench_rows, reps, timer, all_configs);
      if (want("bench_wo")) bench_wo(bench_rows, reps, timer, all_configs);
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAILED: %s\n", error.what());
    return 1;
  }
  std::size_t failed = 0;
  for (const auto& t : tallies) failed += t.mismatched ? 1 : 0;
  if (!tallies.empty())
    std::printf("%s: %zu/%zu gated comparisons exact\n", failed ? "FAIL" : "PASS", tallies.size() - failed,
                tallies.size());
  return failed ? 1 : 0;
}
