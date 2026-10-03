// Zero-tolerance gate for the R-idx Indexer (src/indexer_score.cu) and the
// ratio-128 / window index lists (src/long_context.cu):
//
//  * pinned logits against an independent naive kernel issuing the contract's
//    m16n8k16 chain (k-blocks 0..7 from +0), and invariance of every element
//    under tile offset, row count, query batch and operand staging;
//  * scores (decode kernel and multi-query kernel) against a host reference of
//    the official formula on the pinned logits, with the head sum in torch's
//    gpu_reduce_kernel order for every count class, -inf masking, histograms;
//  * the prefill scorer entry against the built-in prefill scorer (M3);
//  * index lists against a host emulation of torch 2.11 CUDA topk (gather in
//    row order, SmallBitonicSort for k <= 32, stable sorts above) on scored and
//    tie-heavy sets, for single queries (cursor and host position) and batches,
//    including the p16/p256 Package geometry at every position;
//  * ratio-128 / window lists against get_window_topk_idxs /
//    get_compress_topk_idxs up to position 1,048,575;
//  * graph replay with a device cursor (one capture, many positions);
//  * empty problems (no rows before position 3, no queries) are no-ops that
//    accept the null pointers torch passes for empty tensors, in the linked
//    Plugin and, with --library=PATH, in the shared library the reference
//    loads (whose entry is also checked against the linked one).
// --bench: microseconds per decode scoring + list at 4K/128K/1M positions and
// the multi-query scorer throughput. --torch=DIR: the torch reference dump of
// runtime/experiments/deepseek_v4/indexer_topk_reference.py (head-sum order and
// top-k on torch's own tensors; pinned vs cuBLAS logits reported).
#include "mirage/backends/deepseek_v4_ffn/indexer_score.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v4_lc_indices(const void*, int, int, int, void*, void*, int,
                                                     cudaStream_t);
// The built-in prefill scorer (prefill_layer.cu), the M3 twin of the contract.
extern "C" cudaError_t mirage_deepseek_v4_prefill_index_scorer(void*, const void*, void*,
                                                               const void*, void*, int, int, int,
                                                               int, cudaStream_t);

namespace {

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(what) + ": cublas " + std::to_string(status));
}

struct Rng {
  std::uint64_t state;
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform() { return (next() >> 11) * 0x1.0p-53; }
  int below(int n) { return static_cast<int>(next() % static_cast<std::uint64_t>(n)); }
  double normal() {
    const double u = std::max(uniform(), 1e-300), v = uniform();
    return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
  }
};

float as_float(std::uint16_t bits) {
  const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
// Round to nearest even; NaN -> 0x7fc0 (c10::BFloat16).
std::uint16_t to_bf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
  bits += 0x7fffU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}
bool bf16_nan(std::uint16_t bits) { return (bits & 0x7f80U) == 0x7f80U && (bits & 0x7fU); }
unsigned topk_key(std::uint16_t bits) {
  if (bf16_nan(bits)) return 0xffffU;
  const unsigned mask = (bits & 0x8000U) ? 0xffffU : 0x8000U;
  return (static_cast<unsigned>(bits) ^ mask) & 0xffffU;
}
bool gt_op(std::uint16_t a, std::uint16_t b) {
  const bool na = bf16_nan(a), nb = bf16_nan(b);
  return (na && !nb) || (!na && !nb && as_float(a) > as_float(b));
}
float add(float a, float b) {
  volatile float r = a + b;
  return r;
}
constexpr std::uint16_t kNegInf = 0xff80;

// ------------------------------------------------ host references
int window_entry(int position, int i) {
  if (position == 0) return i == 0 ? 0 : -1;
  if (position < 127) return i <= position ? i : -1;
  const int start = position % 128;
  return i < 127 - start ? start + 1 + i : i - (127 - start);
}

// torch 2.11: products[1,1,64,count].sum(dim=2), bf16 in/out, float accumulate.
float torch_head_sum(const float* x, int count) {
  if (count == 1) {
    float s[64];
    for (int t = 0; t < 64; ++t) s[t] = add(0.0F, x[t]);
    for (int t = 0; t < 32; ++t) s[t] = add(s[t], s[t + 32]);
    for (int offset = 16; offset > 0; offset >>= 1)
      for (int t = 0; t < offset; ++t) s[t] = add(s[t], s[t + offset]);
    return s[0];
  }
  if (count % 4 == 0 && count >= 128) {
    float partial[4];
    for (int y = 0; y < 4; ++y) {
      float a[4];
      for (int i = 0; i < 4; ++i) {
        float s = 0.0F;
        for (int j = 0; j < 4; ++j) s = add(s, x[y + 4 * i + 16 * j]);
        a[i] = s;
      }
      partial[y] = add(add(add(a[0], a[1]), a[2]), a[3]);
    }
    return add(add(partial[0], partial[2]), add(partial[1], partial[3]));
  }
  float acc[4];
  for (int i = 0; i < 4; ++i) {
    float s = 0.0F;
    for (int j = 0; j < 16; ++j) s = add(s, x[i + 4 * j]);
    acc[i] = s;
  }
  return add(add(add(acc[0], acc[1]), acc[2]), acc[3]);
}

// logits: [64][stride] bf16 (einsum layout), scores of rows [0, count) with the
// head-sum order of `count`.
std::vector<std::uint16_t> reference_scores(const std::uint16_t* logits, std::size_t stride,
                                            const std::uint16_t* weights, int count) {
  float sw[64];
  for (int h = 0; h < 64; ++h) {
    const volatile float product = as_float(weights[h]) * 0x1.6a09e6p-7F;
    sw[h] = as_float(to_bf16(product));
  }
  std::vector<std::uint16_t> scores(static_cast<std::size_t>(count));
  float x[64];
  for (int row = 0; row < count; ++row) {
    for (int h = 0; h < 64; ++h) {
      const float logit = as_float(logits[static_cast<std::size_t>(h) * stride + row]);
      const float relu = logit > 0.0F ? logit : (std::isnan(logit) ? logit : 0.0F);
      const volatile float product = relu * sw[h];
      x[h] = as_float(to_bf16(product));
    }
    scores[static_cast<std::size_t>(row)] = to_bf16(torch_head_sum(x, count));
  }
  return scores;
}

// torch 2.11 CUDA topk(k, largest, sorted) of a 1-D bf16 tensor, indices.
std::vector<int> torch_topk(const std::uint16_t* v, int n, int k) {
  if (k == 0) return {};
  std::vector<unsigned> keys(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) keys[static_cast<std::size_t>(i)] = topk_key(v[i]);
  std::vector<unsigned> sorted = keys;
  std::nth_element(sorted.begin(), sorted.begin() + (k - 1), sorted.end(), std::greater<>());
  const unsigned kth = sorted[static_cast<std::size_t>(k - 1)];
  std::vector<std::pair<std::uint16_t, int>> items;
  for (int i = 0; i < n; ++i)
    if (keys[static_cast<std::size_t>(i)] > kth) items.emplace_back(v[i], i);
  for (int i = 0; i < n && static_cast<int>(items.size()) < k; ++i)
    if (keys[static_cast<std::size_t>(i)] == kth) items.emplace_back(v[i], i);
  if (k > 1 && k <= 32) {
    // SmallBitonicSort: bitonicSortKVInPlace<.., 16 threads, 2 items>, GTOp.
    std::uint16_t key[32]{};
    int val[32]{};
    bool valid[32]{};
    for (int i = 0; i < k; ++i) {
      key[i] = items[static_cast<std::size_t>(i)].first;
      val[i] = items[static_cast<std::size_t>(i)].second;
      valid[i] = true;
    }
    const auto swap_step = [&](unsigned a, unsigned b, bool direction) {
      const bool swap = (gt_op(key[a], key[b]) && valid[a]) || !valid[b];
      if (swap == direction) {
        std::swap(key[a], key[b]);
        std::swap(val[a], val[b]);
        std::swap(valid[a], valid[b]);
      }
    };
    for (unsigned size = 2; size < 32; size *= 2)
      for (unsigned stride = size / 2; stride > 0; stride /= 2)
        for (unsigned t = 0; t < 16; ++t)
          swap_step(2 * t - (t & (stride - 1)), 2 * t - (t & (stride - 1)) + stride,
                    (t & (size / 2)) != 0);
    for (unsigned stride = 16; stride > 0; stride /= 2)
      for (unsigned t = 0; t < 16; ++t)
        swap_step(2 * t - (t & (stride - 1)), 2 * t - (t & (stride - 1)) + stride, false);
    return std::vector<int>(val, val + k);
  }
  if (k > 32)
    std::stable_sort(items.begin(), items.end(),
                     [](const auto& a, const auto& b) { return gt_op(a.first, b.first); });
  std::vector<int> out;
  for (const auto& item : items) out.push_back(item.second);
  return out;
}

// Expected list entries [0, max(length, pad)) of one query.
std::vector<int> reference_list(const std::uint16_t* scores, int position, int rows, int pad,
                                int* length) {
  const int count = std::min((position + 1) / 4, rows);
  const int k = std::min(512, count);
  *length = (position == 0 ? 1 : 128) + k;
  std::vector<int> want(static_cast<std::size_t>(std::max(128 + k, pad)), -1);
  for (int i = 0; i < 128; ++i) want[static_cast<std::size_t>(i)] = window_entry(position, i);
  const auto top = torch_topk(scores, count, k);
  for (int r = 0; r < k; ++r) want[static_cast<std::size_t>(128 + r)] = 128 + top[static_cast<std::size_t>(r)];
  return want;
}

// ------------------------------------------------ independent contract kernel
__device__ __forceinline__ void mma16(float (&d)[4], const unsigned (&a)[4], unsigned b0,
                                      unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ std::uint16_t cvt_bf16(float x) {
  std::uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
// One warp per (query, 16-row m-tile, 8-head n-tile); fragments straight from
// global memory; logits [queries][64][rows].
__global__ void naive_logits(const std::uint16_t* keys, const std::uint16_t* q, int queries,
                             int rows, std::uint16_t* out) {
  const int lane = static_cast<int>(threadIdx.x & 31);
  const long long warp = (static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int mtiles = (rows + 15) / 16;
  if (warp >= static_cast<long long>(queries) * mtiles * 8) return;
  const int s = static_cast<int>(warp / (mtiles * 8));
  const int rem = static_cast<int>(warp % (mtiles * 8));
  const int mt = rem / 8, nt = rem % 8;
  const int g = lane >> 2, t4 = lane & 3;
  const int r0 = mt * 16 + g, r1 = r0 + 8, h = nt * 8 + g;
  const auto word = [&](const std::uint16_t* base, int row, int limit, int k) -> unsigned {
    if (row >= limit) return 0U;
    unsigned value;
    memcpy(&value, base + static_cast<std::size_t>(row) * 128 + k, 4);
    return value;
  };
  const std::uint16_t* qs = q + static_cast<std::size_t>(s) * 64 * 128;
  float d[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  for (int k = 0; k < 128; k += 16) {
    const unsigned a[4] = {word(keys, r0, rows, k + 2 * t4), word(keys, r1, rows, k + 2 * t4),
                           word(keys, r0, rows, k + 8 + 2 * t4),
                           word(keys, r1, rows, k + 8 + 2 * t4)};
    mma16(d, a, word(qs, h, 64, k + 2 * t4), word(qs, h, 64, k + 8 + 2 * t4));
  }
  const int col = nt * 8 + 2 * t4;
  const auto put = [&](int row, int head, float value) {
    if (row < rows) out[(static_cast<std::size_t>(s) * 64 + head) * rows + row] = cvt_bf16(value);
  };
  put(r0, col, d[0]);
  put(r0, col + 1, d[1]);
  put(r1, col, d[2]);
  put(r1, col + 1, d[3]);
}

// ------------------------------------------------ device helpers
struct Buffer {
  void* data{};
  explicit Buffer(std::size_t bytes) {
    check(cudaMalloc(&data, bytes), "cudaMalloc");
    check(cudaMemset(data, 0, bytes), "memset");
  }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  template <class T> T* as() const { return static_cast<T*>(data); }
};
template <class T> void upload(void* dst, const std::vector<T>& host) {
  check(cudaMemcpy(dst, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  check(cudaDeviceSynchronize(), "upload sync");
}
template <class T> std::vector<T> download(const void* src, std::size_t count) {
  std::vector<T> host(count);
  check(cudaDeviceSynchronize(), "download order");
  check(cudaMemcpy(host.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
  return host;
}
void set_position(void* cursor, std::uint64_t position) {
  upload(cursor, std::vector<std::uint64_t>{position});
}

// fp4 (e2m1) x power-of-two block values like the Indexer's fp4 simulation.
std::uint16_t fp4_like(Rng& rng, int exponent) {
  static const float grid[] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
  const float v = grid[rng.below(8)] * std::ldexp(1.0F, exponent) * (rng.below(2) ? -1.0F : 1.0F);
  return to_bf16(v);
}
// mix 0: fp4 grid (serving), 1: normal, 2: wide exponent range, 3: few levels (ties).
void fill_keys(Rng& rng, std::vector<std::uint16_t>& keys, int mix) {
  for (std::size_t i = 0; i < keys.size(); i += 32) {
    const int exponent = rng.below(8) - 6;
    for (std::size_t j = i; j < std::min(i + 32, keys.size()); ++j) {
      if (mix == 0) keys[j] = fp4_like(rng, exponent);
      else if (mix == 2) keys[j] = to_bf16(static_cast<float>(rng.normal() * std::ldexp(1.0, rng.below(40) - 20)));
      else if (mix == 3) keys[j] = to_bf16(static_cast<float>(rng.below(5) - 2) * 0.5F);
      else keys[j] = to_bf16(static_cast<float>(rng.normal()));
    }
  }
}
void fill_query(Rng& rng, std::vector<std::uint16_t>& query, std::vector<std::uint16_t>& weights,
                int mix) {
  for (auto& v : query)
    v = mix == 0 ? fp4_like(rng, rng.below(6) - 4) :
        mix == 3 ? to_bf16(static_cast<float>(rng.below(3) - 1)) :
                   to_bf16(static_cast<float>(rng.normal()));
  for (auto& v : weights)
    v = mix == 3 ? to_bf16(1.0F) : to_bf16(static_cast<float>(rng.normal()));
}

template <class T> std::vector<T> read_raw(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open " + path.string());
  std::vector<char> bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  if (bytes.size() % sizeof(T)) throw std::runtime_error("size of " + path.string());
  std::vector<T> values(bytes.size() / sizeof(T));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

// Cases dumped by runtime/experiments/deepseek_v4/indexer_topk_reference.py in
// the reference torch: the head-sum order on torch's own (pre-relu) logits,
// the top-k lists on torch's scores and tie sets; pinned and cuBLAS logits
// against torch's einsum are reported (the pinned score is a declared
// substitution of the einsum, contract R-idx).
bool torch_cases(const std::filesystem::path& root, cublasHandle_t blas, cudaStream_t stream) {
  constexpr int kMaxRows = 262144;
  Buffer keys(static_cast<std::size_t>(kMaxRows) * 128 * 2), query(64 * 128 * 2),
      scores(static_cast<std::size_t>(kMaxRows) * 2),
      logits(static_cast<std::size_t>(kMaxRows) * 64 * 2), list((128 + 512 + 256) * 4);
  bool ok = true;
  std::vector<std::filesystem::path> cases;
  for (const auto& entry : std::filesystem::directory_iterator(root))
    if (entry.is_directory()) cases.push_back(entry.path());
  std::sort(cases.begin(), cases.end());
  for (const auto& dir : cases) {
    const auto q = read_raw<std::uint16_t>(dir / "q.bf16");
    const auto kv = read_raw<std::uint16_t>(dir / "kv.bf16");
    const auto w = read_raw<std::uint16_t>(dir / "weights.bf16");
    const auto torch_logits = read_raw<std::uint16_t>(dir / "logits.bf16");
    const auto torch_scores = read_raw<std::uint16_t>(dir / "scores.bf16");
    const auto torch_topk_ids = read_raw<std::int64_t>(dir / "topk.i64");
    const auto ties = read_raw<std::uint16_t>(dir / "ties.bf16");
    const auto ties_topk = read_raw<std::int64_t>(dir / "ties_topk.i64");
    const int count = static_cast<int>(kv.size() / 128);
    const int k = std::min(512, count);
    const int position = 4 * count + (count % 3);  // (p + 1) / 4 == count
    upload(keys.data, kv);
    upload(query.data, q);
    // Pinned logits and cuBLAS (pedantic / tensor-op) against torch's einsum.
    std::size_t pinned_bad = 0, blas_bad[2] = {0, 0};
    check(mirage_v4_indexer_logits(query.data, 1, keys.data, count, logits.data, stream), "logits");
    {
      const auto mine = download<std::uint16_t>(logits.data, static_cast<std::size_t>(count) * 64);
      for (std::size_t i = 0; i < mine.size(); ++i) pinned_bad += mine[i] != torch_logits[i];
    }
    for (int mode = 0; mode < 2; ++mode) {
      const float alpha = 1.0F, beta = 0.0F;
      check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, count, 64, 128, &alpha, keys.data,
                         CUDA_R_16BF, 128, query.data, CUDA_R_16BF, 128, &beta, logits.data,
                         CUDA_R_16BF, count,
                         mode == 0 ? CUBLAS_COMPUTE_32F_PEDANTIC : CUBLAS_COMPUTE_32F,
                         mode == 0 ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "cublas logits");
      const auto host = download<std::uint16_t>(logits.data, static_cast<std::size_t>(count) * 64);
      for (std::size_t i = 0; i < host.size(); ++i) blas_bad[mode] += host[i] != torch_logits[i];
    }
    // The head-sum order model on torch's own logits must give torch's scores.
    const auto from_torch = reference_scores(torch_logits.data(), static_cast<std::size_t>(count),
                                             w.data(), count);
    std::size_t order_bad = 0;
    for (int i = 0; i < count; ++i)
      order_bad += from_torch[static_cast<std::size_t>(i)] != torch_scores[static_cast<std::size_t>(i)];
    const auto run_list = [&](const std::vector<std::uint16_t>& values,
                              const std::vector<std::int64_t>& want) {
      upload(scores.data, values);
      check(mirage_v4_indexer_list(scores.data, count, nullptr, 1, count, nullptr, position,
                                   list.data, 128 + 512 + 256, nullptr, 256, nullptr, stream),
            "list");
      const auto got = download<int>(list.data, static_cast<std::size_t>(128 + k));
      std::size_t bad = 0;
      for (int r = 0; r < k; ++r)
        bad += got[static_cast<std::size_t>(128 + r)] != 128 + static_cast<int>(want[static_cast<std::size_t>(r)]);
      return bad;
    };
    const std::size_t topk_bad = run_list(torch_scores, torch_topk_ids);
    const std::size_t ties_bad = run_list(ties, ties_topk);
    std::printf("torch %-8s T=%-7d head-sum order %zu, top-k %zu, ties top-k %zu | logits vs "
                "torch einsum: pinned %zu, cuBLAS pedantic %zu, tensor-op %zu\n",
                dir.filename().string().c_str(), count, order_bad, topk_bad, ties_bad, pinned_bad,
                blas_bad[0], blas_bad[1]);
    ok = ok && order_bad == 0 && topk_bad == 0 && ties_bad == 0;
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) try {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  bool bench = false;
  std::string torch_root, library;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (argument == "--bench") bench = true;
    else if (argument.rfind("--torch=", 0) == 0) torch_root = argument.substr(8);
    else if (argument.rfind("--library=", 0) == 0) library = argument.substr(10);
    else throw std::runtime_error(
        "usage: long_context_test [--bench] [--torch=DIR] [--library=libmirage_deepseek_v4_indexer_score.so]");
  }
  check(cudaSetDevice(0), "device");
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  cublasHandle_t blas{};
  check(cublasCreate(&blas), "cublas");
  check(cublasSetStream(blas, stream), "cublas stream");
  if (!torch_root.empty()) {
    const bool ok = torch_cases(torch_root, blas, stream);
    cublasDestroy(blas);
    std::printf("V4 R-idx torch reference gate %s\n", ok ? "passed" : "FAILED");
    return ok ? 0 : 1;
  }
  std::printf("%s\n", mirage_v4_indexer_contract());
  bool ok = true;

  // ------------------------------------------------ ratio-128 / window lists
  {
    constexpr int kCapacity = 1048576;
    const int ratios[] = {0, 128};
    Buffer cursor(8), list((128 + kCapacity / 128 + 256) * 4), length(4);
    Rng rng{0x11511e5ULL};
    std::vector<int> positions = {0, 1, 2, 3, 4, 5, 125, 126, 127, 128, 129, 130, 254, 255, 256,
                                  257, 383, 384, 16383, 16510, 16511, 16512, 131071, 1048575};
    for (int i = 0; i < 200; ++i) positions.push_back(rng.below(kCapacity));
    std::size_t bad = 0;
    for (const int ratio : ratios) {
      const int capacity_rows = ratio ? kCapacity / ratio : 0;
      for (const int position : positions) {
        for (const bool host : {false, true}) {
          set_position(cursor.data, static_cast<std::uint64_t>(position));
          check(cudaMemsetAsync(list.data, 0x5a, (128 + capacity_rows + 256) * 4, stream), "poison");
          const int pad = ratio ? 256 : 128;
          check(mirage_deepseek_v4_lc_indices(host ? nullptr : cursor.data, host ? position : 0,
                                              ratio, capacity_rows, list.data, length.data, pad,
                                              stream), "lc_indices");
          const int count = ratio ? (position + 1) / ratio : 0;
          const int expected_length = (position == 0 ? 1 : 128) + count;
          const auto got_length = download<int>(length.data, 1)[0];
          const int span = std::max(128 + count, pad);
          const auto got = download<int>(list.data, static_cast<std::size_t>(span));
          bad += got_length != expected_length;
          for (int i = 0; i < span; ++i) {
            const int want = i < 128 ? window_entry(position, i) : (i - 128 < count ? i : -1);
            bad += got[static_cast<std::size_t>(i)] != want;
          }
        }
      }
    }
    std::printf("ratio-128/window lists (%zu positions up to 1048575, cursor and host): "
                "mismatched=%zu\n", positions.size(), bad);
    ok = ok && bad == 0;
  }

  constexpr int kMaxRows = 262144;
  constexpr int kListStride = 128 + 512 + 256;
  Buffer keys(static_cast<std::size_t>(kMaxRows + 64) * 128 * 2), query(8 * 64 * 128 * 2),
      weights(8 * 64 * 2), weights_copy(8 * 64 * 2),
      scores(static_cast<std::size_t>(kMaxRows) * 8 * 2),
      other_scores(static_cast<std::size_t>(kMaxRows) * 8 * 2), histogram(8 * 256 * 4),
      logits(static_cast<std::size_t>(kMaxRows) * 64 * 2),
      naive(static_cast<std::size_t>(kMaxRows) * 64 * 2), cursor(8),
      list(static_cast<std::size_t>(kListStride) * 8 * 4), length(8 * 4),
      select(mirage_v4_indexer_list_scratch_bytes());
  Rng rng{0x5c0e5ULL};

  // ------------------------------------------------ empty problems
  // The official Indexer runs its einsum on zero rows at positions 0..2 and
  // torch hands over null data pointers for the empty tensors; every entry
  // must treat that as a no-op, while negative sizes stay errors.
  using ScoreEntry = int (*)(const void*, const void*, void*, int, int, int, void*);
  const auto empty_problems = [&](ScoreEntry score, const char* label) {
    std::size_t bad = 0;
    check(cudaMemsetAsync(logits.data, 0x5a, 64 * 64 * 2, stream), "poison");
    bad += score(query.data, keys.data, nullptr, 1, 64, 0, stream) != 0;  // rows == 0
    bad += score(nullptr, nullptr, nullptr, 1, 64, 0, stream) != 0;
    bad += score(nullptr, keys.data, nullptr, 0, 64, 7, stream) != 0;       // queries == 0
    bad += score(query.data, keys.data, logits.data, 1, 0, 7, stream) != 0;  // heads == 0
    bad += score(query.data, keys.data, logits.data, -1, 64, 7, stream) == 0;
    bad += score(query.data, keys.data, logits.data, 1, 64, -1, stream) == 0;
    bad += score(query.data, nullptr, logits.data, 1, 64, 7, stream) == 0;   // rows but no keys
    check(cudaStreamSynchronize(stream), "empty sync");
    const auto untouched = download<std::uint16_t>(logits.data, 64 * 64);
    for (const auto value : untouched) bad += value != 0x5a5a;
    std::printf("empty problems (%s): mismatched=%zu\n", label, bad);
    return bad;
  };
  {
    std::size_t bad = empty_problems(&mirage_v4_indexer_score, "linked");
    bad += mirage_v4_indexer_logits(query.data, 1, nullptr, 0, nullptr, stream) != cudaSuccess;
    bad += mirage_v4_indexer_logits(nullptr, 0, nullptr, 9, nullptr, stream) != cudaSuccess;
    bad += mirage_v4_indexer_scores(query.data, weights.data, 1, nullptr, 0, cursor.data, 0,
                                    nullptr, 0, 0, nullptr, stream) != cudaSuccess;
    bad += mirage_v4_indexer_scores(nullptr, nullptr, 0, keys.data, 64, nullptr, 0, nullptr, 64,
                                    64, nullptr, stream) != cudaSuccess;
    bad += mirage_v4_indexer_prefill_scorer(nullptr, query.data, weights.data, nullptr, nullptr,
                                            0, 0, 3, 2, stream) != cudaSuccess;
    bad += mirage_v4_indexer_prefill_scorer(nullptr, nullptr, nullptr, keys.data, nullptr, 64, 64,
                                            3, 0, stream) != cudaSuccess;
    bad += mirage_v4_indexer_list(nullptr, 0, nullptr, 0, 64, nullptr, 5, nullptr, 640, nullptr,
                                  256, nullptr, stream) != cudaSuccess;
    // No rows (a zero-capacity scorer at p = 2): window entries only.
    check(cudaMemsetAsync(list.data, 0x5a, 640 * 4, stream), "poison");
    bad += mirage_v4_indexer_list(nullptr, 0, nullptr, 1, 0, nullptr, 2, list.data, 640,
                                  length.data, 200, nullptr, stream) != cudaSuccess;
    const auto got = download<int>(list.data, 200);
    for (int i = 0; i < 200; ++i) bad += got[static_cast<std::size_t>(i)] != (i <= 2 ? i : -1);
    bad += download<int>(length.data, 1)[0] != 128;
    check(cudaGetLastError(), "empty problems");
    std::printf("empty problems (scores, lists, prefill scorer): mismatched=%zu\n", bad);
    ok = ok && bad == 0;
  }
  // The shared library the official reference loads: its entry, contract and
  // results must be the linked ones.
  if (!library.empty()) {
    void* handle = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) throw std::runtime_error(std::string("dlopen: ") + dlerror());
    const auto score = reinterpret_cast<ScoreEntry>(dlsym(handle, "mirage_v4_indexer_score"));
    const auto contract =
        reinterpret_cast<const char* (*)()>(dlsym(handle, "mirage_v4_indexer_contract"));
    if (!score || !contract) throw std::runtime_error("shared library entry points missing");
    std::size_t bad = std::strcmp(contract(), mirage_v4_indexer_contract()) != 0;
    bad += empty_problems(score, "shared library");
    for (const int rows : {1, 3, 64, 1000}) {
      std::vector<std::uint16_t> host_keys(static_cast<std::size_t>(rows) * 128),
          host_query(3 * 64 * 128), host_weights(3 * 64);
      fill_keys(rng, host_keys, 1);
      fill_query(rng, host_query, host_weights, 1);
      upload(keys.data, host_keys);
      upload(query.data, host_query);
      check(static_cast<cudaError_t>(score(query.data, keys.data, naive.data, 6, 32, rows, stream)),
            "shared library score");
      check(mirage_v4_indexer_logits(query.data, 3, keys.data, rows, logits.data, stream), "logits");
      check(cudaStreamSynchronize(stream), "library sync");
      const std::size_t n = static_cast<std::size_t>(3) * 64 * rows;
      bad += download<std::uint16_t>(naive.data, n) != download<std::uint16_t>(logits.data, n);
    }
    std::printf("shared library %s: mismatched=%zu\n", library.c_str(), bad);
    ok = ok && bad == 0;
  }

  // ------------------------------------------------ pinned logits
  {
    std::size_t bad = 0, invariance_bad = 0, cases = 0;
    const int counts[] = {1, 2, 3, 15, 16, 17, 63, 64, 65, 127, 128, 129, 351, 352, 512, 513,
                          1000, 1024, 2047, 2048, 4097, 20000, 65537, 262144};
    for (const int count : counts) {
      for (int mix = 0; mix < 4; ++mix) {
        std::vector<std::uint16_t> host_keys(static_cast<std::size_t>(count + 64) * 128),
            host_query(8 * 64 * 128), host_weights(8 * 64);
        fill_keys(rng, host_keys, mix);
        fill_query(rng, host_query, host_weights, mix);
        upload(keys.data, host_keys);
        upload(query.data, host_query);
        const int queries = count <= 4097 ? 8 : 1;
        const std::size_t elements = static_cast<std::size_t>(queries) * 64 * count;
        check(mirage_v4_indexer_logits(query.data, queries, keys.data, count, logits.data, stream),
              "logits");
        const long long warps = static_cast<long long>(queries) * ((count + 15) / 16) * 8;
        naive_logits<<<static_cast<unsigned>((warps * 32 + 255) / 256), 256, 0, stream>>>(
            keys.as<std::uint16_t>(), query.as<std::uint16_t>(), queries, count,
            naive.as<std::uint16_t>());
        check(cudaGetLastError(), "naive");
        const auto got = download<std::uint16_t>(logits.data, elements);
        const auto want = download<std::uint16_t>(naive.data, elements);
        for (std::size_t i = 0; i < elements; ++i) bad += got[i] != want[i];
        // Invariance: rows shifted by an odd offset (other tiles and tile
        // positions), a different row count, and each query alone.
        if (count <= 4097) {
          const int offset = 1 + rng.below(63);
          const int shifted = count + 64 - offset;
          check(mirage_v4_indexer_logits(query.data, queries,
                                         keys.as<std::uint16_t>() + static_cast<std::size_t>(offset) * 128,
                                         shifted, naive.data, stream), "logits shifted");
          const auto moved = download<std::uint16_t>(naive.data, static_cast<std::size_t>(queries) * 64 * shifted);
          for (int s = 0; s < queries; ++s)
            for (int h = 0; h < 64; ++h)
              for (int t = offset; t < count; ++t)
                invariance_bad += got[(static_cast<std::size_t>(s) * 64 + h) * count + t] !=
                                  moved[(static_cast<std::size_t>(s) * 64 + h) * shifted + t - offset];
          const int s = rng.below(queries);
          check(mirage_v4_indexer_logits(query.as<std::uint16_t>() + static_cast<std::size_t>(s) * 64 * 128,
                                         1, keys.data, count, naive.data, stream), "logits alone");
          const auto alone = download<std::uint16_t>(naive.data, static_cast<std::size_t>(64) * count);
          for (std::size_t i = 0; i < alone.size(); ++i)
            invariance_bad += alone[i] != got[static_cast<std::size_t>(s) * 64 * count + i];
          // The reference-hook entry with another head count: 5 queries x 32
          // heads are the first 160 rows of 128.
          check(static_cast<cudaError_t>(mirage_v4_indexer_score(query.data, keys.data, naive.data,
                                                                 5, 32, count, stream)),
                "score entry");
          const auto hook = download<std::uint16_t>(naive.data, static_cast<std::size_t>(160) * count);
          for (std::size_t i = 0; i < hook.size(); ++i) invariance_bad += hook[i] != got[i];
        }
        ++cases;
      }
    }
    std::printf("pinned logits: %zu cases vs the naive contract kernel: mismatched=%zu, "
                "tile/row/batch invariance mismatched=%zu\n", cases, bad, invariance_bad);
    ok = ok && bad == 0 && invariance_bad == 0;
    // Report only: the legacy p16/p256 Indexer GEMM (cuBLAS GemmEx, m = rows,
    // CUBLAS_COMPUTE_32F_PEDANTIC) and torch's default tensor-op call against
    // the pinned chain, on normal and wide-range data.
    for (const int m : {1, 2, 3, 4, 5, 8, 16, 63, 64, 100, 1024, 4097}) {
      std::size_t differ[2] = {0, 0}, total = 0;
      for (int mix = 1; mix <= 2; ++mix) {
        std::vector<std::uint16_t> host_keys(static_cast<std::size_t>(m) * 128),
            host_query(64 * 128), host_weights(64);
        fill_keys(rng, host_keys, mix);
        fill_query(rng, host_query, host_weights, mix);
        upload(keys.data, host_keys);
        upload(query.data, host_query);
        check(mirage_v4_indexer_logits(query.data, 1, keys.data, m, logits.data, stream), "logits");
        const auto pinned = download<std::uint16_t>(logits.data, static_cast<std::size_t>(m) * 64);
        total += pinned.size();
        for (int mode = 0; mode < 2; ++mode) {
          const float alpha = 1.0F, beta = 0.0F;
          check(cublasSetMathMode(blas, mode == 0 ? CUBLAS_PEDANTIC_MATH : CUBLAS_DEFAULT_MATH),
                "math mode");
          check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, 64, 128, &alpha, keys.data,
                             CUDA_R_16BF, 128, query.data, CUDA_R_16BF, 128, &beta, naive.data,
                             CUDA_R_16BF, m,
                             mode == 0 ? CUBLAS_COMPUTE_32F_PEDANTIC : CUBLAS_COMPUTE_32F,
                             mode == 0 ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "cublas logits");
          const auto other = download<std::uint16_t>(naive.data, pinned.size());
          for (std::size_t i = 0; i < pinned.size(); ++i) differ[mode] += other[i] != pinned[i];
        }
      }
      std::printf("  report m=%-5d pinned vs cuBLAS pedantic: %zu of %zu logits differ, vs "
                  "tensor-op: %zu\n", m, differ[0], total, differ[1]);
    }
  }

  // ------------------------------------------------ scores and lists
  {
    const int counts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 34, 63, 64, 65,
                          100, 124, 127, 128, 129, 130, 131, 132, 255, 256, 257, 400, 511, 512,
                          513, 516, 1000, 1024, 4096, 4097, 19999, 20000, 20001, 32768, 65535,
                          65536, 131072, 262143, 262144};
    std::size_t score_bad = 0, score_cases = 0, batch_bad = 0, hist_bad = 0, list_bad = 0,
                list_cases = 0;
    for (const int count : counts) {
      for (int mix = 0; mix < 4; ++mix) {
        if (count > 20000 && mix == 2) continue;  // keep the runtime bounded
        std::vector<std::uint16_t> host_keys(static_cast<std::size_t>(count) * 128),
            host_query(8 * 64 * 128), host_weights(8 * 64);
        fill_keys(rng, host_keys, mix);
        fill_query(rng, host_query, host_weights, mix);
        upload(keys.data, host_keys);
        upload(query.data, host_query);
        upload(weights.data, host_weights);
        check(mirage_v4_indexer_logits(query.data, 1, keys.data, count, logits.data, stream), "logits");
        const auto host_logits = download<std::uint16_t>(logits.data, static_cast<std::size_t>(count) * 64);
        const auto want = reference_scores(host_logits.data(), static_cast<std::size_t>(count),
                                           host_weights.data(), count);
        // Decode kernel: cursor position with (p + 1) / 4 == count, rows = the
        // capacity (larger than count), -inf masking up to count + 70.
        const int position = 4 * count + (count % 3);
        const int rows = std::min(kMaxRows, count + 37);
        const int mask_to = std::min(rows, count + 70);
        set_position(cursor.data, static_cast<std::uint64_t>(position));
        check(cudaMemsetAsync(histogram.data, 0, 256 * 4, stream), "hist zero");
        check(cudaMemsetAsync(scores.data, 0x5a, static_cast<std::size_t>(rows) * 2, stream), "poison");
        check(mirage_v4_indexer_scores(query.data, weights.data, 1, keys.data, rows, cursor.data, 0,
                                       scores.data, rows, mask_to, histogram.data, stream), "scores");
        const auto got = download<std::uint16_t>(scores.data, static_cast<std::size_t>(rows));
        std::size_t bad = 0;
        for (int i = 0; i < count; ++i) bad += got[static_cast<std::size_t>(i)] != want[static_cast<std::size_t>(i)];
        for (int i = count; i < mask_to; ++i) bad += got[static_cast<std::size_t>(i)] != kNegInf;
        for (int i = mask_to; i < rows; ++i) bad += got[static_cast<std::size_t>(i)] != 0x5a5a;
        {
          std::vector<unsigned> expect(256, 0);
          for (int i = 0; i < count; ++i) ++expect[topk_key(want[static_cast<std::size_t>(i)]) >> 8];
          hist_bad += download<unsigned>(histogram.data, 256) != expect;
        }
        ++score_cases;
        if (bad) {
          ++score_bad;
          std::printf("  decode scores count=%d mix=%d: %zu entries differ\n", count, mix, bad);
        }
        // Multi-query kernel: queries at positions p0 .. p0 + 7 (their own c),
        // query 0 at the host position whose c == count - 3 (or 1).
        if (count <= 32768) {  // 8 x 64 x count logits fit the check buffer
          const int queries = 8;
          const int base = 4 * std::max(1, count - 3);
          check(mirage_v4_indexer_logits(query.data, queries, keys.data, count, naive.data, stream), "logits batch");
          const auto batch_logits = download<std::uint16_t>(naive.data, static_cast<std::size_t>(queries) * 64 * count);
          check(mirage_v4_indexer_scores(query.data, weights.data, queries, keys.data, count, nullptr,
                                         base, other_scores.data, count, count, nullptr, stream),
                "batch scores");
          const auto batch = download<std::uint16_t>(other_scores.data, static_cast<std::size_t>(queries) * count);
          for (int s = 0; s < queries; ++s) {
            const int c = std::min((base + s + 1) / 4, count);
            const auto expect = reference_scores(batch_logits.data() + static_cast<std::size_t>(s) * 64 * count,
                                                 static_cast<std::size_t>(count),
                                                 host_weights.data() + s * 64, c);
            for (int t = 0; t < count; ++t) {
              const std::uint16_t value = batch[static_cast<std::size_t>(s) * count + t];
              batch_bad += t < c ? value != expect[static_cast<std::size_t>(t)] : value != kNegInf;
            }
          }
        }
        // Lists of the kernel's own scores (decode, with its histogram and the
        // multi-CTA select), and tie-heavy sets through the multi-CTA select
        // (host histogram) and the one-CTA path (no histogram, no scratch).
        const auto run_list = [&](const std::vector<std::uint16_t>& values, const void* hist,
                                  void* scratch, const char* label) {
          check(cudaMemsetAsync(list.data, 0x5a, kListStride * 4, stream), "poison");
          check(cudaMemsetAsync(select.data, 0x77, mirage_v4_indexer_list_scratch_bytes(), stream),
                "poison scratch");
          check(mirage_v4_indexer_list(scores.data, rows, hist, 1, rows, cursor.data, 0, list.data,
                                       kListStride, length.data, 256, scratch, stream), "list");
          int expect_length = 0;
          const auto expect = reference_list(values.data(), position, rows, 256, &expect_length);
          const auto got_list = download<int>(list.data, expect.size());
          std::size_t wrong = download<int>(length.data, 1)[0] != expect_length;
          for (std::size_t i = 0; i < expect.size(); ++i) wrong += got_list[i] != expect[i];
          ++list_cases;
          if (wrong) {
            ++list_bad;
            std::printf("  list %s count=%d mix=%d: %zu entries differ\n", label, count, mix, wrong);
          }
        };
        run_list(got, histogram.data, select.data, "scored");
        if (count > 512) run_list(got, nullptr, nullptr, "scored one-CTA");
        if (count <= 65536) {
          std::vector<std::uint16_t> ties(static_cast<std::size_t>(rows));
          const int levels = 1 + rng.below(mix == 3 ? 3 : 40);
          for (auto& v : ties) {
            v = to_bf16(static_cast<float>(rng.below(levels)) * 0.25F - 1.0F);
            if (rng.below(997) == 0) v = 0x7fc0;  // NaN is the largest key
          }
          std::vector<unsigned> hist(256, 0);
          for (int i = 0; i < count; ++i) ++hist[topk_key(ties[static_cast<std::size_t>(i)]) >> 8];
          upload(scores.data, ties);
          upload(histogram.data, hist);
          run_list(ties, histogram.data, select.data, "ties");
          run_list(ties, nullptr, nullptr, "ties one-CTA");
        }
      }
    }
    std::printf("scores: %zu decode cases, mismatching=%zu, histograms mismatching=%zu, "
                "multi-query mismatched entries=%zu\n", score_cases, score_bad, hist_bad, batch_bad);
    std::printf("lists: %zu cases, mismatching=%zu\n", list_cases, list_bad);
    ok = ok && score_bad == 0 && hist_bad == 0 && batch_bad == 0 && list_bad == 0;
  }

  // ------------------------------------------------ batched lists
  {
    std::size_t bad = 0;
    for (const int count : {5, 40, 700, 5000}) {
      const int queries = 8;
      std::vector<std::uint16_t> values(static_cast<std::size_t>(queries) * count);
      for (auto& v : values) v = to_bf16(static_cast<float>(rng.below(24)) * 0.125F);
      upload(scores.data, values);
      const int base = std::max(0, 4 * count - 13);
      check(mirage_v4_indexer_list(scores.data, count, nullptr, queries, count, nullptr, base,
                                   list.data, kListStride, length.data, 200, select.data, stream),
            "list batch");
      const auto got = download<int>(list.data, static_cast<std::size_t>(queries) * kListStride);
      const auto lengths = download<int>(length.data, queries);
      for (int s = 0; s < queries; ++s) {
        int expect_length = 0;
        const auto expect = reference_list(values.data() + static_cast<std::size_t>(s) * count,
                                           base + s, count, 200, &expect_length);
        bad += lengths[static_cast<std::size_t>(s)] != expect_length;
        for (std::size_t i = 0; i < expect.size(); ++i)
          bad += got[static_cast<std::size_t>(s) * kListStride + i] != expect[i];
      }
    }
    std::printf("batched lists: mismatched=%zu\n", bad);
    ok = ok && bad == 0;
  }

  // ------------------------------------------------ p16 / p256 geometry
  {
    std::size_t bad = 0, cases = 0;
    for (const int capacity_rows : {4, 64}) {
      for (int mix = 0; mix < 4; ++mix) {
        std::vector<std::uint16_t> host_keys(static_cast<std::size_t>(capacity_rows) * 128),
            host_query(64 * 128), host_weights(64);
        fill_keys(rng, host_keys, mix);
        fill_query(rng, host_query, host_weights, mix);
        upload(keys.data, host_keys);
        upload(query.data, host_query);
        upload(weights.data, host_weights);
        check(mirage_v4_indexer_logits(query.data, 1, keys.data, capacity_rows, logits.data, stream), "logits");
        const auto host_logits = download<std::uint16_t>(logits.data, static_cast<std::size_t>(capacity_rows) * 64);
        for (int position = 0; position < 4 * capacity_rows; ++position) {
          const int count = (position + 1) / 4;
          const auto want = reference_scores(host_logits.data(), static_cast<std::size_t>(capacity_rows),
                                             host_weights.data(), count);
          for (const bool graph : {true, false}) {
            const int pad = 128 + (graph ? capacity_rows : count);
            set_position(cursor.data, static_cast<std::uint64_t>(position));
            check(cudaMemsetAsync(list.data, 0x5a, 640 * 4, stream), "poison");
            check(mirage_v4_indexer_scores(query.data, weights.data, 1, keys.data, capacity_rows,
                                           graph ? cursor.data : nullptr, graph ? 0 : position,
                                           scores.data, capacity_rows, 0, nullptr, stream), "scores");
            check(mirage_v4_indexer_list(scores.data, capacity_rows, nullptr, 1, capacity_rows,
                                         graph ? cursor.data : nullptr, graph ? 0 : position,
                                         list.data, 640, nullptr, pad, nullptr, stream), "list");
            int expect_length = 0;
            const auto expect = reference_list(want.data(), position, capacity_rows, pad, &expect_length);
            const auto got = download<int>(list.data, static_cast<std::size_t>(pad));
            for (int i = 0; i < pad; ++i) bad += got[static_cast<std::size_t>(i)] != expect[static_cast<std::size_t>(i)];
            ++cases;
          }
        }
      }
    }
    std::printf("p16/p256 lists: %zu (position, mode) cases, mismatched=%zu\n", cases, bad);
    ok = ok && bad == 0;
  }

  // ------------------------------------------------ prefill scorer entry
  {
    std::size_t bad = 0, cases = 0;
    struct Shape { int columns, base, rows; };
    const Shape shapes[] = {{1, 3, 1}, {5, 0, 8}, {64, 100, 8}, {100, 300, 8}, {515, 2000, 8},
                            {2048, 8000, 8}, {4100, 16384, 8}};
    for (const auto& shape : shapes) {
      for (int mix = 0; mix < 4; ++mix) {
        std::vector<std::uint16_t> host_keys(static_cast<std::size_t>(shape.columns) * 128),
            host_query(8 * 64 * 128), host_weights(8 * 64);
        fill_keys(rng, host_keys, mix);
        fill_query(rng, host_query, host_weights, mix);
        upload(keys.data, host_keys);
        upload(query.data, host_query);
        upload(weights.data, host_weights);
        upload(weights_copy.data, host_weights);
        const std::size_t span = static_cast<std::size_t>(shape.rows) * shape.columns;
        check(cudaMemsetAsync(scores.data, 0x5a, span * 2, stream), "poison");
        check(cudaMemsetAsync(other_scores.data, 0x5a, span * 2, stream), "poison");
        check(mirage_v4_indexer_prefill_scorer(nullptr, query.data, weights.data, keys.data,
                                               scores.data, shape.columns, shape.columns,
                                               shape.base, shape.rows, stream), "R-idx scorer");
        check(mirage_deepseek_v4_prefill_index_scorer(nullptr, query.data, weights_copy.data,
                                                       keys.data, other_scores.data, shape.columns,
                                                       shape.columns, shape.base, shape.rows,
                                                       stream), "prefill scorer");
        const auto mine = download<std::uint16_t>(scores.data, span);
        const auto theirs = download<std::uint16_t>(other_scores.data, span);
        for (std::size_t i = 0; i < span; ++i) bad += mine[i] != theirs[i];
        bad += download<std::uint16_t>(weights.data, 8 * 64) != host_weights;  // not modified
        ++cases;
      }
    }
    std::printf("prefill scorer entry vs the built-in prefill scorer: %zu cases, mismatched=%zu\n",
                cases, bad);
    ok = ok && bad == 0;
  }

  // ------------------------------------------------ graph replay + timing
  {
    std::vector<std::uint16_t> host_keys(static_cast<std::size_t>(kMaxRows) * 128),
        host_query(64 * 128), host_weights(64);
    fill_keys(rng, host_keys, 0);
    fill_query(rng, host_query, host_weights, 0);
    upload(keys.data, host_keys);
    upload(query.data, host_query);
    upload(weights.data, host_weights);
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    check(cudaMemsetAsync(histogram.data, 0, 256 * 4, stream), "hist zero");
    check(mirage_v4_indexer_scores(query.data, weights.data, 1, keys.data, kMaxRows, cursor.data, 0,
                                   scores.data, kMaxRows, 0, histogram.data, stream), "scores");
    check(mirage_v4_indexer_list(scores.data, kMaxRows, histogram.data, 1, kMaxRows, cursor.data, 0,
                                 list.data, kListStride, length.data, 256, select.data, stream),
          "list");
    check(cudaStreamEndCapture(stream, &graph), "end capture");
    check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    std::size_t bad = 0;
    const int replay_positions[] = {0, 3, 7, 130, 515, 516, 4095, 131071, 1048575, 70000, 12};
    for (const int position : replay_positions) {
      set_position(cursor.data, static_cast<std::uint64_t>(position));
      check(cudaGraphLaunch(exec, stream), "replay");
      check(cudaStreamSynchronize(stream), "replay sync");
      const int count = std::min((position + 1) / 4, kMaxRows);
      const auto sc = download<std::uint16_t>(scores.data, static_cast<std::size_t>(std::max(count, 1)));
      int expect_length = 0;
      const auto expect = reference_list(sc.data(), position, kMaxRows, 256, &expect_length);
      const auto got = download<int>(list.data, expect.size());
      bad += download<int>(length.data, 1)[0] != expect_length;
      for (std::size_t i = 0; i < expect.size(); ++i) bad += got[i] != expect[i];
    }
    std::printf("graph replay over %zu positions: mismatched=%zu\n", std::size(replay_positions), bad);
    ok = ok && bad == 0;
    if (bench) {
      cudaEvent_t start, stop;
      check(cudaEventCreate(&start), "event");
      check(cudaEventCreate(&stop), "event");
      const auto median_us = [&](const auto& body) {
        for (int i = 0; i < 3; ++i) body();
        std::vector<float> samples;
        for (int r = 0; r < 20; ++r) {
          check(cudaEventRecord(start, stream), "record");
          body();
          check(cudaEventRecord(stop, stream), "record");
          check(cudaEventSynchronize(stop), "sync");
          float ms = 0;
          check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
          samples.push_back(ms * 1000.0F);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
      };
      for (const int position : {4095, 131071, 1048575}) {
        set_position(cursor.data, static_cast<std::uint64_t>(position));
        const float us = median_us([&] { check(cudaGraphLaunch(exec, stream), "replay"); });
        const float score_us = median_us([&] {
          check(cudaMemsetAsync(histogram.data, 0, 256 * 4, stream), "hist zero");
          check(mirage_v4_indexer_scores(query.data, weights.data, 1, keys.data, kMaxRows,
                                         cursor.data, 0, scores.data, kMaxRows, 0,
                                         histogram.data, stream), "scores");
        });
        const float list_us = median_us([&] {
          check(mirage_v4_indexer_list(scores.data, kMaxRows, histogram.data, 1, kMaxRows,
                                       cursor.data, 0, list.data, kListStride, length.data, 256,
                                       select.data, stream), "list");
        });
        const float one_cta_us = median_us([&] {
          check(mirage_v4_indexer_list(scores.data, kMaxRows, histogram.data, 1, kMaxRows,
                                       cursor.data, 0, list.data, kListStride, length.data, 256,
                                       nullptr, stream), "list");
        });
        std::printf("bench decode position %d (rows %d): scores+list graph %.1f us, scores %.1f "
                    "us, list %.1f us (one-CTA list %.1f us)\n", position, (position + 1) / 4, us,
                    score_us, list_us, one_cta_us);
      }
      // Multi-query scorer: 2048 queries against c = 8K / 32K rows.
      {
        const int queries = 2048;
        Buffer bq(static_cast<std::size_t>(queries) * 64 * 128 * 2), bw(static_cast<std::size_t>(queries) * 64 * 2),
            bs(static_cast<std::size_t>(queries) * 32768 * 2);
        for (const int columns : {8192, 32768}) {
          const int base = 4 * columns - queries;
          const float mine = median_us([&] {
            check(mirage_v4_indexer_prefill_scorer(nullptr, bq.data, bw.data, keys.data, bs.data,
                                                   columns, columns, base, queries, stream), "bench");
          });
          const float theirs = median_us([&] {
            check(mirage_deepseek_v4_prefill_index_scorer(nullptr, bq.data, bw.data, keys.data,
                                                          bs.data, columns, columns, base,
                                                          queries, stream), "bench");
          });
          const double flops = 2.0 * queries * 64.0 * 128.0 * columns;
          std::printf("bench multi-query scorer %d queries x %d rows: R-idx %.0f us (%.1f TFLOPS), "
                      "built-in prefill scorer %.0f us\n", queries, columns, mine,
                      flops / mine * 1e-6, theirs);
        }
      }
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
  }
  cublasDestroy(blas);
  check(cudaStreamDestroy(stream), "stream");
  std::printf("V4 R-idx Indexer and long-context lists gate %s\n", ok ? "passed" : "FAILED");
  std::fflush(stdout);
  return ok ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "long_context_test: %s\n", error.what());
  return 2;
}
