// Zero-tolerance unit gates of the DeepSeek-V4.1 long-context kernels
// (indexer_score_v41.cu, candidates_v41.cu, long_context_v41.cu):
//   logits     pinned chain == an independent naive MMA kernel (fragments from
//              global memory); == bf16(exact dot) on the FP4 grid; invariant
//              under row shift, batch and head count
//   partial    rank partial scores == CPU (relu, 2^-6 weights, 16-head torch
//              order) from the GPU logits, decode / batch / tile / candidate
//              kernels, cursor and host positions
//   fused      both ranks in one pass == add_partials(partial r0, partial r1)
//   reduce     the BF16 all-reduce emulation
//   topk       top-512 sets (dense multi-CTA, dense single-CTA, candidate
//              compact incl. the -inf deficit) == the torch model
//   blocks     layer-20 candidate blocks == select_candidate_blocks model
//   lists      attention lists == get_window_topk_idxs + translated rows
//   state      layout numbers, reset, checkpoint / restore
//   rope       table chunks are row-invariant (torch equality: the Python gate)
// Usage: v41_long_context_test [--only=NAME] [--quick] [--negative]
#include "mirage/backends/deepseek_v41_ffn/candidates_v41.h"
#include "mirage/backends/deepseek_v41_ffn/indexer_score_v41.h"
#include "mirage/backends/deepseek_v41_ffn/long_context_v41.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

int failures = 0;
long long checks = 0;
bool quick = false;
// --negative: perturb the reference rules (head-sum order, tie order, pinning);
// the partial/topk/blocks sections must then fail.
bool negative = false;

#define CUDA_OK(expr)                                                                   \
  do {                                                                                  \
    const cudaError_t status_ = (expr);                                                 \
    if (status_ != cudaSuccess) {                                                       \
      std::fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #expr,               \
                   cudaGetErrorString(status_));                                        \
      std::exit(2);                                                                     \
    }                                                                                   \
  } while (0)

void expect(bool ok, const char* what, long long detail = 0) {
  ++checks;
  if (!ok) {
    if (failures < 40) std::printf("FAIL %s (%lld)\n", what, detail);
    ++failures;
  }
}

// ----------------------------------------------------------------- host bf16
float bf(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
bool is_nan_bits(std::uint16_t b) { return (b & 0x7f80) == 0x7f80 && (b & 0x7f) != 0; }
// cvt.rn.bf16.f32: RNE; every NaN becomes the canonical 0x7fff.
std::uint16_t bf16_rn(float x) {
  std::uint32_t u;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7fffffffU) > 0x7f800000U) return 0x7fff;
  return static_cast<std::uint16_t>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}
bool same_bits(std::uint16_t a, std::uint16_t b) {
  return a == b || (is_nan_bits(a) && is_nan_bits(b));
}
std::uint32_t topk_key(std::uint16_t b) {
  if (is_nan_bits(b)) return 0xffff;
  const std::uint32_t mask = (b & 0x8000) ? 0xffffU : 0x8000U;
  return (b ^ mask) & 0xffffU;
}
float torch_relu(float x) { return x > 0.0F ? x : (x != x ? x : 0.0F); }

struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 1) {}
  std::uint64_t next() {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
  int below(int n) { return static_cast<int>(next() % static_cast<std::uint64_t>(n)); }
  double normal() {
    const double u = uniform() + 1e-300, v = uniform();
    return std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v);
  }
};

// Random bf16: normal values with a random binary exponent spread.
std::uint16_t random_bf16(Rng& r, int spread) {
  const double x = r.normal() * std::ldexp(1.0, spread ? r.below(2 * spread + 1) - spread : 0);
  return bf16_rn(static_cast<float>(x));
}

// FP4 (E2M1) grid values of one 128-vector with E8M0-like scales per 32:
// value = m * 2^(e - 1), m in {0,1,2,3,4,6,8,12} (half units), random sign.
struct Fp4Vector {
  std::uint16_t bits[128];
  int m[128];
  int e[4];
};
void fp4_vector(Rng& r, int e0, Fp4Vector* v) {
  static const int kM[8] = {0, 1, 2, 3, 4, 6, 8, 12};
  for (int g = 0; g < 4; ++g) v->e[g] = e0 + r.below(3);
  for (int i = 0; i < 128; ++i) {
    int m = kM[r.below(8)];
    if (r.below(2)) m = -m;
    v->m[i] = m;
    v->bits[i] = bf16_rn(static_cast<float>(std::ldexp(static_cast<double>(m), v->e[i / 32] - 1)));
  }
}
double exact_dot(const Fp4Vector& a, const Fp4Vector& b) {
  double total = 0;
  for (int g = 0; g < 4; ++g) {
    long long s = 0;
    for (int i = 32 * g; i < 32 * g + 32; ++i) s += static_cast<long long>(a.m[i]) * b.m[i];
    total += std::ldexp(static_cast<double>(s), a.e[g] + b.e[g] - 2);
  }
  return total;
}

// ----------------------------------------------------------------- device
template <typename T>
struct Buffer {
  T* ptr = nullptr;
  std::size_t count = 0;
  explicit Buffer(std::size_t n = 0) { resize(n); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void resize(std::size_t n) {
    if (ptr) CUDA_OK(cudaFree(ptr));
    ptr = nullptr;
    count = n;
    if (n) CUDA_OK(cudaMalloc(&ptr, n * sizeof(T)));
  }
  ~Buffer() {
    if (ptr) cudaFree(ptr);
  }
  void upload(const std::vector<T>& v) {
    CUDA_OK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> download(std::size_t n) const {
    std::vector<T> v(n);
    CUDA_OK(cudaMemcpy(v.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
};

// Independent naive chain: one warp per 16 key rows x 8 query rows, fragments
// straight from global memory (no ldmatrix, no swizzle).
__global__ void naive_logits_kernel(const std::uint16_t* keys, int rows, const std::uint16_t* q,
                                    int q_rows, std::uint16_t* out) {
  const int lane = static_cast<int>(threadIdx.x);
  const int g = lane >> 2, t4 = lane & 3;
  const int r0 = static_cast<int>(blockIdx.x) * 16, q0 = static_cast<int>(blockIdx.y) * 8;
  const auto pair = [](const std::uint16_t* base, long long row, int limit, int k) -> unsigned {
    if (row >= limit) return 0U;
    return static_cast<unsigned>(base[row * 128 + k]) |
           (static_cast<unsigned>(base[row * 128 + k + 1]) << 16);
  };
  float d[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  for (int ks = 0; ks < 8; ++ks) {
    const unsigned a0 = pair(keys, r0 + g, rows, 16 * ks + 2 * t4);
    const unsigned a1 = pair(keys, r0 + g + 8, rows, 16 * ks + 2 * t4);
    const unsigned a2 = pair(keys, r0 + g, rows, 16 * ks + 8 + 2 * t4);
    const unsigned a3 = pair(keys, r0 + g + 8, rows, 16 * ks + 8 + 2 * t4);
    const unsigned b0 = pair(q, q0 + g, q_rows, 16 * ks + 2 * t4);
    const unsigned b1 = pair(q, q0 + g, q_rows, 16 * ks + 8 + 2 * t4);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
        "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  for (int i = 0; i < 4; ++i) {
    const int row = r0 + g + (i >= 2 ? 8 : 0);
    const int qrow = q0 + 2 * t4 + (i & 1);
    if (row < rows && qrow < q_rows) {
      unsigned short v;
      asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(v) : "f"(d[i]));
      out[static_cast<long long>(qrow) * rows + row] = v;
    }
  }
}

std::vector<std::uint16_t> naive_logits(const Buffer<std::uint16_t>& keys, int rows,
                                        const Buffer<std::uint16_t>& q, int q_rows) {
  Buffer<std::uint16_t> out(static_cast<std::size_t>(q_rows) * rows);
  naive_logits_kernel<<<dim3((rows + 15) / 16, (q_rows + 7) / 8), 32>>>(keys.ptr, rows, q.ptr,
                                                                       q_rows, out.ptr);
  CUDA_OK(cudaGetLastError());
  CUDA_OK(cudaDeviceSynchronize());
  return out.download(out.count);
}
std::vector<std::uint16_t> pinned_logits(const Buffer<std::uint16_t>& keys, int rows,
                                         const Buffer<std::uint16_t>& q, int queries, int heads) {
  Buffer<std::uint16_t> out(static_cast<std::size_t>(queries) * heads * rows);
  const int status = mirage_v41_indexer_score(q.ptr, keys.ptr, out.ptr, queries, heads, rows,
                                              nullptr);
  if (status != 0) {
    std::fprintf(stderr, "mirage_v41_indexer_score -> %d\n", status);
    std::exit(2);
  }
  CUDA_OK(cudaDeviceSynchronize());
  return out.download(out.count);
}

// ----------------------------------------------------------------- CPU model
// Partial score of one row from its 16 BF16 logits (official order).
std::uint16_t cpu_partial(const std::uint16_t* logit /*[16], stride*/, long long stride,
                          const std::uint16_t* weights, int count) {
  float x[16];
  for (int h = 0; h < 16; ++h) {
    const float w = bf(bf16_rn(bf(weights[h]) * 0x1p-6F));
    x[h] = bf(bf16_rn(torch_relu(bf(logit[h * stride])) * w));
  }
  if (count == 1) {
    float s[16];
    for (int h = 0; h < 16; ++h) s[h] = 0.0F + x[h];
    for (int offset = 8; offset > 0; offset >>= 1)
      for (int h = 0; h < offset; ++h) s[h] = s[h] + s[h + offset];
    return bf16_rn(s[0]);
  }
  float acc[4];
  for (int i = 0; i < 4; ++i) acc[i] = (((0.0F + x[i]) + x[i + 4]) + x[i + 8]) + x[i + 12];
  if (negative) return bf16_rn(((acc[0] + acc[2]) + acc[1]) + acc[3]);
  return bf16_rn(((acc[0] + acc[1]) + acc[2]) + acc[3]);
}
std::uint16_t cpu_add(std::uint16_t a, std::uint16_t b) { return bf16_rn(bf(a) + bf(b)); }
// Partial score of one TP4 row from its 8 BF16 logits (torch's order at 8 heads:
// c == 1 lane tree 4, 2, 1; c >= 2 acc_i = (0 + x_i) + x_{i+4}, in-order combine).
std::uint16_t cpu_partial8(const std::uint16_t* logit /*[8], stride*/, long long stride,
                           const std::uint16_t* weights, int count) {
  float x[8];
  for (int h = 0; h < 8; ++h) {
    const float w = bf(bf16_rn(bf(weights[h]) * 0x1p-6F));
    x[h] = bf(bf16_rn(torch_relu(bf(logit[h * stride])) * w));
  }
  if (count == 1) {
    float s[8];
    for (int h = 0; h < 8; ++h) s[h] = 0.0F + x[h];
    if (negative) {  // the increasing-offset (ROCm) tree
      for (int offset = 1; offset < 8; offset <<= 1)
        for (int h = 0; h + offset < 8; h += 2 * offset) s[h] = s[h] + s[h + offset];
      return bf16_rn(s[0]);
    }
    for (int offset = 4; offset > 0; offset >>= 1)
      for (int h = 0; h < offset; ++h) s[h] = s[h] + s[h + offset];
    return bf16_rn(s[0]);
  }
  float acc[4];
  for (int i = 0; i < 4; ++i) acc[i] = (0.0F + x[i]) + x[i + 4];
  if (negative) return bf16_rn(((acc[0] + acc[2]) + acc[1]) + acc[3]);
  return bf16_rn(((acc[0] + acc[1]) + acc[2]) + acc[3]);
}
// The R4 BF16 fold of the ranks' partials: v = bf16(v + p_r) from p_0.
std::uint16_t cpu_fold(const std::uint16_t* parts, int ranks) {
  if (negative) {  // reversed rank order
    std::uint16_t v = parts[ranks - 1];
    for (int r = ranks - 2; r >= 0; --r) v = bf16_rn(bf(v) + bf(parts[r]));
    return v;
  }
  std::uint16_t v = parts[0];
  for (int r = 1; r < ranks; ++r) v = bf16_rn(bf(v) + bf(parts[r]));
  return v;
}

// torch top-k set: key desc, index asc; returned ascending.
std::vector<int> cpu_topk(const std::vector<std::uint32_t>& keys, int k) {
  std::vector<int> order(keys.size());
  std::iota(order.begin(), order.end(), 0);
  if (k < static_cast<int>(keys.size()))
    std::nth_element(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
      return keys[a] != keys[b] ? keys[a] > keys[b] : (negative ? a > b : a < b);
    });
  order.resize(k);
  std::sort(order.begin(), order.end());
  return order;
}
std::vector<std::uint32_t> keys_of(const std::uint16_t* scores, int n) {
  std::vector<std::uint32_t> keys(n);
  for (int i = 0; i < n; ++i) keys[i] = topk_key(scores[i]);
  return keys;
}
// select_candidate_blocks for one query: kept blocks ascending.
std::vector<int> cpu_blocks(const std::uint16_t* scores, int c) {
  const int nb = (c + 7) / 8;
  std::vector<std::uint32_t> keys(nb);
  for (int b = 0; b < nb; ++b) {
    std::uint32_t best = 0x007f;
    bool nan = false;
    for (int r = 0; r < 8 && 8 * b + r < c; ++r) {
      const std::uint32_t k = topk_key(scores[8 * b + r]);
      if (k == 0xffff) nan = true;
      best = std::max(best, k);
    }
    keys[b] = nan ? 0xffffU : best;
  }
  if (nb > 0 && !negative) keys[(c - 1) / 8] = 0xff80;  // +inf
  std::vector<int> top = cpu_topk(keys, std::min(2048, nb));
  std::vector<int> kept;
  for (int b : top)
    if (keys[b] > 0x007f && keys[b] != 0xffff) kept.push_back(b);
  return kept;
}

// ----------------------------------------------------------------- tests
void test_logits() {
  Rng r(1);
  for (int rows : {1, 7, 63, 64, 65, 130, 1000, 4099}) {
    for (int heads : {16, 32, 64}) {
      const int queries = rows % 3 == 0 ? 3 : 1;
      std::vector<std::uint16_t> kh(static_cast<std::size_t>(rows) * 128),
          qh(static_cast<std::size_t>(queries) * heads * 128);
      const int spread = rows % 2 ? 20 : 3;
      for (auto& v : kh) v = random_bf16(r, spread);
      for (auto& v : qh) v = random_bf16(r, spread);
      if (rows == 130) {  // specials
        kh[5] = 0x7f80;
        kh[300] = 0xff80;
        kh[900] = 0x7fc0;
        qh[7] = 0x8000;
      }
      Buffer<std::uint16_t> kd(kh.size()), qd(qh.size());
      kd.upload(kh);
      qd.upload(qh);
      const auto a = pinned_logits(kd, rows, qd, queries, heads);
      const auto b = naive_logits(kd, rows, qd, queries * heads);
      long long bad = 0;
      for (std::size_t i = 0; i < a.size(); ++i) bad += !same_bits(a[i], b[i]);
      expect(bad == 0, "logits == naive chain", bad);
    }
  }
  // Row shift / batch invariance: rows [r0, r0 + n) inside a longer key array.
  {
    const int rows = 3000, queries = 5, heads = 16;
    std::vector<std::uint16_t> kh(rows * 128), qh(queries * heads * 128);
    for (auto& v : kh) v = random_bf16(r, 6);
    for (auto& v : qh) v = random_bf16(r, 6);
    Buffer<std::uint16_t> kd(kh.size()), qd(qh.size());
    kd.upload(kh);
    qd.upload(qh);
    const auto full = pinned_logits(kd, rows, qd, queries, heads);
    for (int r0 : {1, 17, 64, 999}) {
      const int n = 700;
      Buffer<std::uint16_t> sub(static_cast<std::size_t>(n) * 128);
      CUDA_OK(cudaMemcpy(sub.ptr, kd.ptr + static_cast<std::size_t>(r0) * 128, n * 256,
                         cudaMemcpyDeviceToDevice));
      Buffer<std::uint16_t> q1(16 * 128);
      CUDA_OK(cudaMemcpy(q1.ptr, qd.ptr + 3 * 16 * 128, 16 * 256, cudaMemcpyDeviceToDevice));
      const auto part = pinned_logits(sub, n, q1, 1, 16);
      long long bad = 0;
      for (int h = 0; h < 16; ++h)
        for (int t = 0; t < n; ++t)
          bad += part[h * n + t] != full[(static_cast<std::size_t>(3) * 16 + h) * rows + r0 + t];
      expect(bad == 0, "logits row/batch invariance", bad);
    }
  }
  // FP4 grid: the chain is the exact dot rounded once.
  {
    const int rows = 2048;
    std::vector<Fp4Vector> ks(rows), qs(16);
    std::vector<std::uint16_t> kh(rows * 128), qh(16 * 128);
    for (int t = 0; t < rows; ++t) {
      fp4_vector(r, -3 + r.below(4), &ks[t]);
      std::memcpy(&kh[t * 128], ks[t].bits, 256);
    }
    for (int h = 0; h < 16; ++h) {
      fp4_vector(r, -2 + r.below(3), &qs[h]);
      std::memcpy(&qh[h * 128], qs[h].bits, 256);
    }
    Buffer<std::uint16_t> kd(kh.size()), qd(qh.size());
    kd.upload(kh);
    qd.upload(qh);
    const auto a = pinned_logits(kd, rows, qd, 1, 16);
    long long bad = 0;
    for (int h = 0; h < 16; ++h)
      for (int t = 0; t < rows; ++t)
        bad += a[h * rows + t] != bf16_rn(static_cast<float>(exact_dot(qs[h], ks[t])));
    expect(bad == 0, "FP4-grid logits == bf16(exact dot)", bad);
  }
}

struct IndexProblem {
  int rows;  // stored index-K rows
  int heads = 16;  // index heads per query row (TP2 16, TP4 8)
  std::vector<std::uint16_t> keys, q, w;
  Buffer<std::uint16_t> kd, qd, wd;
  void make(Rng& r, int n_rows, int queries, bool fp4, int heads_per_query = 16) {
    rows = n_rows;
    heads = heads_per_query;
    keys.assign(static_cast<std::size_t>(rows) * 128, 0);
    q.assign(static_cast<std::size_t>(queries) * heads * 128, 0);
    w.assign(static_cast<std::size_t>(queries) * heads, 0);
    Fp4Vector v;
    for (int t = 0; t < rows; ++t) {
      if (fp4) {
        fp4_vector(r, -3 + r.below(3), &v);
        std::memcpy(&keys[static_cast<std::size_t>(t) * 128], v.bits, 256);
      } else {  // wide exponents: the head-sum order changes the rounding
        for (int d = 0; d < 128; ++d) keys[static_cast<std::size_t>(t) * 128 + d] = random_bf16(r, 12);
      }
    }
    for (int i = 0; i < queries * heads; ++i) {
      if (fp4) {
        fp4_vector(r, -2, &v);
        std::memcpy(&q[static_cast<std::size_t>(i) * 128], v.bits, 256);
      } else {
        for (int d = 0; d < 128; ++d) q[static_cast<std::size_t>(i) * 128 + d] = random_bf16(r, 12);
      }
    }
    for (auto& x : w) x = random_bf16(r, fp4 ? 4 : 14);
    kd.resize(keys.size());
    qd.resize(q.size());
    wd.resize(w.size());
    kd.upload(keys);
    qd.upload(q);
    wd.upload(w);
  }
};

// CPU partial scores of query s over its visible rows, from GPU logits.
std::vector<std::uint16_t> cpu_partial_row(const IndexProblem& p, int s, int count) {
  const int h = p.heads;
  Buffer<std::uint16_t> qs(static_cast<std::size_t>(h) * 128);
  CUDA_OK(cudaMemcpy(qs.ptr, p.qd.ptr + static_cast<std::size_t>(s) * h * 128,
                     static_cast<std::size_t>(h) * 256, cudaMemcpyDeviceToDevice));
  std::vector<std::uint16_t> out(count);
  if (count == 0) return out;
  const auto logits = pinned_logits(p.kd, count, qs, 1, h);
  for (int t = 0; t < count; ++t)
    out[t] = h == 16 ? cpu_partial(&logits[t], count, &p.w[static_cast<std::size_t>(s) * 16], count)
                     : cpu_partial8(&logits[t], count, &p.w[static_cast<std::size_t>(s) * 8], count);
  return out;
}

void test_partial() {
  Rng r(2);
  const std::vector<long long> positions = quick
      ? std::vector<long long>{0, 1, 2, 3, 64, 1025, 16391}
      : std::vector<long long>{0, 1, 2, 3, 4, 62, 63, 64, 65, 126, 127, 128, 511, 512, 513,
                               1024, 1025, 1026, 4095, 16391, 16392, 65539, 131000};
  for (int variant = 0; variant < 4; ++variant) {
    const int ratio = 1 + (variant & 1);
    const bool fp4 = variant < 2;
    IndexProblem p;
    p.make(r, static_cast<int>((positions.back() + 1) / ratio), 1, fp4);
    Buffer<std::uint16_t> out(p.rows + 200);
    Buffer<unsigned long long> cursor(1);
    for (long long pos : positions) {
      const int count = static_cast<int>((pos + 1) / ratio);
      const auto ref = cpu_partial_row(p, 0, count);
      for (int use_cursor = 0; use_cursor < 2; ++use_cursor) {
        const unsigned long long cv = static_cast<unsigned long long>(pos);
        CUDA_OK(cudaMemcpy(cursor.ptr, &cv, 8, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(out.ptr, 0x55, out.count * 2));
        const int col_end = count + 100;
        CUDA_OK(mirage_v41_indexer_partial_scores(
            p.qd.ptr, p.wd.ptr, 1, p.kd.ptr, p.rows, ratio, use_cursor ? cursor.ptr : nullptr,
            use_cursor ? 0 : pos, 0, col_end, out.ptr, 0, nullptr));
        CUDA_OK(cudaDeviceSynchronize());
        const auto got = out.download(col_end + 50);
        long long bad = 0;
        for (int t = 0; t < count; ++t) bad += !same_bits(got[t], ref[t]);
        for (int t = count; t < col_end; ++t) bad += got[t] != 0xff80;
        for (int t = col_end; t < col_end + 50; ++t) bad += got[t] != 0x5555;
        expect(bad == 0, "decode partial scores == CPU", pos * 10 + ratio);
      }
      // Column tile [b, e) of the decode kernel.
      if (count > 70) {
        const int b = count / 3 + 5, e = count - 7;
        CUDA_OK(mirage_v41_indexer_partial_scores(p.qd.ptr, p.wd.ptr, 1, p.kd.ptr, p.rows, ratio,
                                                  nullptr, pos, b, e, out.ptr, 0, nullptr));
        CUDA_OK(cudaDeviceSynchronize());
        const auto got = out.download(e - b);
        long long bad = 0;
        for (int t = b; t < e; ++t) bad += !same_bits(got[t - b], ref[t]);
        expect(bad == 0, "decode tile == CPU", pos);
      }
    }
  }
  // Batch kernel: 11 consecutive queries (positions p0 .. p0 + 10), tiles.
  for (int ratio : {1, 2}) {
    for (long long p0 : {0LL, 3LL, 500LL, 2040LL}) {
      const int queries = 11;
      IndexProblem p;
      p.make(r, static_cast<int>((p0 + queries) / ratio) + 3, queries, p0 % 2 == 0);
      const int width = p.rows;
      for (int tile = 0; tile < 2; ++tile) {
        const int b = tile ? width / 2 - 3 : 0, e = tile ? width : width / 2 + 1;
        if (e <= b) continue;
        const int stride = e - b + 5;
        Buffer<std::uint16_t> out(static_cast<std::size_t>(queries) * stride);
        CUDA_OK(mirage_v41_indexer_partial_scores(p.qd.ptr, p.wd.ptr, queries, p.kd.ptr, p.rows,
                                                  ratio, nullptr, p0, b, e, out.ptr, stride,
                                                  nullptr));
        CUDA_OK(cudaDeviceSynchronize());
        const auto got = out.download(out.count);
        long long bad = 0;
        for (int s = 0; s < queries; ++s) {
          const int count = std::min(static_cast<int>((p0 + s + 1) / ratio), p.rows);
          const auto ref = cpu_partial_row(p, s, count);
          for (int t = b; t < e; ++t) {
            const std::uint16_t v = got[static_cast<std::size_t>(s) * stride + t - b];
            bad += t < count ? !same_bits(v, ref[t]) : v != 0xff80;
          }
        }
        expect(bad == 0, "batch partial scores == CPU", p0 * 10 + ratio);
      }
    }
  }
  // Candidate kernel == dense entries at the candidate positions.
  {
    const long long pos = 40000;
    const int count = static_cast<int>(pos + 1);
    IndexProblem p;
    p.make(r, count, 2, false);
    const auto ref0 = cpu_partial_row(p, 0, count);
    const auto ref1 = cpu_partial_row(p, 1, count + 1 <= p.rows ? count + 1 : p.rows);
    const int nb_total = (count + 7) / 8;
    std::vector<int> blocks(2 * 2048, 0), counts(2);
    for (int s = 0; s < 2; ++s) {
      std::vector<int> all(nb_total);
      std::iota(all.begin(), all.end(), 0);
      for (int i = nb_total - 1; i > 0; --i) std::swap(all[i], all[r.below(i + 1)]);
      const int n = s ? 2048 : 777;
      std::vector<int> pick(all.begin(), all.begin() + n);
      pick.push_back(nb_total - 1);  // the newest (partial) block
      std::sort(pick.begin(), pick.end());
      pick.erase(std::unique(pick.begin(), pick.end()), pick.end());
      if (static_cast<int>(pick.size()) > 2048) pick.erase(pick.begin());
      counts[s] = static_cast<int>(pick.size());
      std::copy(pick.begin(), pick.end(), blocks.begin() + s * 2048);
    }
    Buffer<int> bd(blocks.size()), cd(2);
    bd.upload(blocks);
    cd.upload(counts);
    Buffer<std::uint16_t> out(2 * 2048 * 8);
    CUDA_OK(cudaMemset(out.ptr, 0x33, out.count * 2));
    CUDA_OK(mirage_v41_indexer_partial_scores_candidates(p.qd.ptr, p.wd.ptr, 2, p.kd.ptr, p.rows,
                                                         1, nullptr, pos, bd.ptr, 2048, cd.ptr,
                                                         2048, out.ptr, 2048 * 8, nullptr));
    CUDA_OK(cudaDeviceSynchronize());
    const auto got = out.download(out.count);
    long long bad = 0;
    for (int s = 0; s < 2; ++s) {
      const auto& ref = s ? ref1 : ref0;
      const int c = s ? count + 1 : count;
      for (int j = 0; j < counts[s]; ++j)
        for (int rr = 0; rr < 8; ++rr) {
          const long long position = static_cast<long long>(blocks[s * 2048 + j]) * 8 + rr;
          const std::uint16_t v = got[static_cast<std::size_t>(s) * 2048 * 8 + j * 8 + rr];
          bad += position < c && position < static_cast<long long>(ref.size())
                     ? !same_bits(v, ref[position]) : v != 0xff80;
        }
      for (int e = counts[s] * 8; e < 2048 * 8; ++e)
        bad += got[static_cast<std::size_t>(s) * 2048 * 8 + e] != 0x3333;
    }
    expect(bad == 0, "candidate partial scores == dense", bad);
  }
}

// Both ranks fused (mirage_v41_indexer_scores*) == add_partials(partial r0, partial r1).
void test_fused() {
  Rng r(7);
  struct Case {
    int queries;
    long long p0;
  };
  const std::vector<Case> cases = quick ? std::vector<Case>{{1, 0}, {1, 1025}, {11, 0}, {37, 3000}}
                                        : std::vector<Case>{{1, 0},     {1, 1},    {1, 2},
                                                            {1, 513},   {1, 1025}, {1, 70000},
                                                            {11, 0},    {11, 3},   {37, 3000},
                                                            {64, 20000}};
  for (int variant = 0; variant < 4; ++variant) {
    const int ratio = 1 + (variant & 1);
    const bool fp4 = variant < 2;
    for (const auto& k : cases) {
      const int queries = k.queries;
      IndexProblem p;  // queries 0 .. n-1 = rank 0, n .. 2n-1 = rank 1 (same keys)
      p.make(r, static_cast<int>((k.p0 + queries) / ratio) + 2, 2 * queries, fp4);
      const std::uint16_t* q0 = p.qd.ptr;
      const std::uint16_t* q1 = p.qd.ptr + static_cast<std::size_t>(queries) * 16 * 128;
      const std::uint16_t* w0 = p.wd.ptr;
      const std::uint16_t* w1 = p.wd.ptr + static_cast<std::size_t>(queries) * 16;
      const int b = queries == 1 ? 0 : 1, e = p.rows;
      const int stride = e - b + 3;
      const std::size_t n = static_cast<std::size_t>(queries) * stride;
      Buffer<std::uint16_t> a(n), bb(n), sum(n), fused(n);
      CUDA_OK(cudaMemset(sum.ptr, 0x44, n * 2));
      CUDA_OK(cudaMemset(fused.ptr, 0x44, n * 2));
      CUDA_OK(mirage_v41_indexer_partial_scores(q0, w0, queries, p.kd.ptr, p.rows, ratio, nullptr,
                                                k.p0, b, e, a.ptr, stride, nullptr));
      CUDA_OK(mirage_v41_indexer_partial_scores(q1, w1, queries, p.kd.ptr, p.rows, ratio, nullptr,
                                                k.p0, b, e, bb.ptr, stride, nullptr));
      for (int s = 0; s < queries; ++s)
        CUDA_OK(mirage_v41_indexer_add_partials(a.ptr + static_cast<std::size_t>(s) * stride,
                                                bb.ptr + static_cast<std::size_t>(s) * stride,
                                                sum.ptr + static_cast<std::size_t>(s) * stride,
                                                e - b, nullptr));
      CUDA_OK(mirage_v41_indexer_scores(q0, w0, q1, w1, queries, p.kd.ptr, p.rows, ratio, nullptr,
                                        k.p0, b, e, fused.ptr, stride, nullptr));
      CUDA_OK(cudaDeviceSynchronize());
      expect(sum.download(n) == fused.download(n), "fused scores == partial + partial",
             k.p0 * 100 + queries * 4 + variant);
    }
  }
  // candidates, ratio 1
  {
    const long long pos = 30000;
    const int queries = 3;
    IndexProblem p;
    p.make(r, static_cast<int>(pos + queries), 2 * queries, false);
    std::vector<int> blocks(queries * 2048), counts(queries);
    for (int s = 0; s < queries; ++s) {
      const int c = static_cast<int>(pos + s + 1), nb = (c + 7) / 8;
      std::vector<int> pick;
      for (int j = 0; j < nb && static_cast<int>(pick.size()) < 2047; j += 1 + s) pick.push_back(j);
      if (pick.back() != nb - 1) pick.push_back(nb - 1);
      counts[s] = static_cast<int>(pick.size());
      std::copy(pick.begin(), pick.end(), blocks.begin() + s * 2048);
    }
    Buffer<int> bd(blocks.size()), cd(queries);
    bd.upload(blocks);
    cd.upload(counts);
    const std::size_t n = static_cast<std::size_t>(queries) * 2048 * 8;
    Buffer<std::uint16_t> a(n), bb(n), sum(n), fused(n);
    const std::uint16_t* q1 = p.qd.ptr + static_cast<std::size_t>(queries) * 16 * 128;
    const std::uint16_t* w1 = p.wd.ptr + static_cast<std::size_t>(queries) * 16;
    CUDA_OK(cudaMemset(a.ptr, 0, n * 2));
    CUDA_OK(cudaMemset(bb.ptr, 0, n * 2));
    CUDA_OK(cudaMemset(fused.ptr, 0, n * 2));
    CUDA_OK(mirage_v41_indexer_partial_scores_candidates(p.qd.ptr, p.wd.ptr, queries, p.kd.ptr,
                                                         p.rows, 1, nullptr, pos, bd.ptr, 2048,
                                                         cd.ptr, 2048, a.ptr, 2048 * 8, nullptr));
    CUDA_OK(mirage_v41_indexer_partial_scores_candidates(q1, w1, queries, p.kd.ptr, p.rows, 1,
                                                         nullptr, pos, bd.ptr, 2048, cd.ptr, 2048,
                                                         bb.ptr, 2048 * 8, nullptr));
    CUDA_OK(mirage_v41_indexer_add_partials(a.ptr, bb.ptr, sum.ptr, static_cast<long long>(n), nullptr));
    CUDA_OK(mirage_v41_indexer_scores_candidates(p.qd.ptr, p.wd.ptr, q1, w1, queries, p.kd.ptr,
                                                 p.rows, 1, nullptr, pos, bd.ptr, 2048, cd.ptr,
                                                 2048, fused.ptr, 2048 * 8, nullptr));
    CUDA_OK(cudaDeviceSynchronize());
    expect(sum.download(n) == fused.download(n), "fused candidate scores == partial + partial");
  }
}

// TP4: one rank's 8 index heads (decode, column tiles, batch and candidate
// kernels) against the CPU model of torch's 8-head order, wide-exponent and FP4
// data (the 8-head rule is derived, not yet probed against torch; --negative
// perturbs it), and the four ranks fused == the R4 fold of the four partials.
void test_partial8() {
  Rng r(12);
  const std::vector<long long> positions = quick
      ? std::vector<long long>{0, 1, 2, 64, 1025, 16391}
      : std::vector<long long>{0, 1, 2, 3, 62, 63, 64, 65, 127, 128, 511, 512, 513, 1025, 1026,
                               4095, 16391, 16392, 65539, 131000};
  for (int variant = 0; variant < 4; ++variant) {
    const int ratio = 1 + (variant & 1);
    const bool fp4 = variant < 2;
    IndexProblem p;
    p.make(r, static_cast<int>((positions.back() + 1) / ratio), 1, fp4, 8);
    Buffer<std::uint16_t> out(p.rows + 200);
    for (long long pos : positions) {
      const int count = static_cast<int>((pos + 1) / ratio);
      const auto ref = cpu_partial_row(p, 0, count);
      CUDA_OK(cudaMemset(out.ptr, 0x55, out.count * 2));
      const int col_end = count + 100;
      CUDA_OK(mirage_v41_indexer_partial_scores_heads(8, p.qd.ptr, p.wd.ptr, 1, p.kd.ptr, p.rows,
                                                      ratio, nullptr, pos, 0, col_end, out.ptr, 0,
                                                      nullptr));
      CUDA_OK(cudaDeviceSynchronize());
      const auto got = out.download(col_end + 50);
      long long bad = 0;
      for (int t = 0; t < count; ++t) bad += !same_bits(got[t], ref[t]);
      for (int t = count; t < col_end; ++t) bad += got[t] != 0xff80;
      for (int t = col_end; t < col_end + 50; ++t) bad += got[t] != 0x5555;
      expect(bad == 0, "TP4 decode partial scores (8 heads) == CPU", pos * 10 + ratio);
    }
  }
  for (int ratio : {1, 2}) {  // batch kernel, 11 and 40 consecutive queries
    for (long long p0 : {0LL, 3LL, 500LL, 2040LL}) {
      for (int queries : {11, 40}) {
        IndexProblem p;
        p.make(r, static_cast<int>((p0 + queries) / ratio) + 3, queries, p0 % 2 == 0, 8);
        const int b = 1, e = p.rows, stride = e - b + 5;
        Buffer<std::uint16_t> out(static_cast<std::size_t>(queries) * stride);
        CUDA_OK(mirage_v41_indexer_partial_scores_heads(8, p.qd.ptr, p.wd.ptr, queries, p.kd.ptr,
                                                        p.rows, ratio, nullptr, p0, b, e, out.ptr,
                                                        stride, nullptr));
        CUDA_OK(cudaDeviceSynchronize());
        const auto got = out.download(out.count);
        long long bad = 0;
        for (int s = 0; s < queries; ++s) {
          const int count = std::min(static_cast<int>((p0 + s + 1) / ratio), p.rows);
          const auto ref = cpu_partial_row(p, s, count);
          for (int t = b; t < e; ++t) {
            const std::uint16_t v = got[static_cast<std::size_t>(s) * stride + t - b];
            bad += t < count ? !same_bits(v, ref[t]) : v != 0xff80;
          }
        }
        expect(bad == 0, "TP4 batch partial scores (8 heads) == CPU", p0 * 100 + queries * 2 + ratio);
      }
    }
  }
  {  // candidate kernel == the dense CPU rows at the candidate positions
    const long long pos = 40000;
    const int count = static_cast<int>(pos + 1);
    IndexProblem p;
    p.make(r, count, 1, false, 8);
    const auto ref = cpu_partial_row(p, 0, count);
    const int nb = (count + 7) / 8;
    std::vector<int> blocks(2048, 0), counts(1);
    std::vector<int> pick;
    for (int j = 0; j < nb && static_cast<int>(pick.size()) < 2047; j += 2) pick.push_back(j);
    if (pick.back() != nb - 1) pick.push_back(nb - 1);
    counts[0] = static_cast<int>(pick.size());
    std::copy(pick.begin(), pick.end(), blocks.begin());
    Buffer<int> bd(blocks.size()), cd(1);
    bd.upload(blocks);
    cd.upload(counts);
    Buffer<std::uint16_t> out(2048 * 8);
    CUDA_OK(cudaMemset(out.ptr, 0x33, out.count * 2));
    CUDA_OK(mirage_v41_indexer_partial_scores_candidates_heads(8, p.qd.ptr, p.wd.ptr, 1, p.kd.ptr,
                                                               p.rows, 1, nullptr, pos, bd.ptr,
                                                               2048, cd.ptr, 2048, out.ptr,
                                                               2048 * 8, nullptr));
    CUDA_OK(cudaDeviceSynchronize());
    const auto got = out.download(out.count);
    long long bad = 0;
    for (int j = 0; j < counts[0]; ++j)
      for (int rr = 0; rr < 8; ++rr) {
        const long long position = static_cast<long long>(blocks[j]) * 8 + rr;
        const std::uint16_t v = got[static_cast<std::size_t>(j) * 8 + rr];
        bad += position < count ? !same_bits(v, ref[position]) : v != 0xff80;
      }
    for (int e = counts[0] * 8; e < 2048 * 8; ++e) bad += got[e] != 0x3333;
    expect(bad == 0, "TP4 candidate partial scores (8 heads) == dense CPU", bad);
  }
  // Four ranks fused == fold_partials(four 8-head partials) == the CPU R4 fold.
  for (int variant = 0; variant < 4; ++variant) {
    const int ratio = 1 + (variant & 1);
    const bool fp4 = variant < 2;
    for (int queries : {1, 11, 37}) {
      const long long p0 = queries == 1 ? 70000 : 3000;
      IndexProblem p;  // rows 0 .. 4n - 1: rank r's queries at r * n (same keys)
      p.make(r, static_cast<int>((p0 + queries) / ratio) + 2, 4 * queries, fp4, 8);
      const void* q[4];
      const void* w[4];
      for (int k = 0; k < 4; ++k) {
        q[k] = p.qd.ptr + static_cast<std::size_t>(k) * queries * 8 * 128;
        w[k] = p.wd.ptr + static_cast<std::size_t>(k) * queries * 8;
      }
      const int b = queries == 1 ? 0 : 1, e = p.rows, stride = e - b + 3;
      const std::size_t n = static_cast<std::size_t>(queries) * stride;
      Buffer<std::uint16_t> part0(n), part1(n), part2(n), part3(n), folded(n), fused(n);
      std::uint16_t* parts[4] = {part0.ptr, part1.ptr, part2.ptr, part3.ptr};
      CUDA_OK(cudaMemset(folded.ptr, 0x44, n * 2));
      CUDA_OK(cudaMemset(fused.ptr, 0x44, n * 2));
      for (int k = 0; k < 4; ++k)
        CUDA_OK(mirage_v41_indexer_partial_scores_heads(8, q[k], w[k], queries, p.kd.ptr, p.rows,
                                                        ratio, nullptr, p0, b, e, parts[k], stride,
                                                        nullptr));
      for (int s = 0; s < queries; ++s) {
        const void* rows[4];
        for (int k = 0; k < 4; ++k) rows[k] = parts[k] + static_cast<std::size_t>(s) * stride;
        CUDA_OK(mirage_v41_indexer_fold_partials(rows, 4, folded.ptr + static_cast<std::size_t>(s) * stride,
                                                 e - b, nullptr));
      }
      CUDA_OK(mirage_v41_indexer_scores_world(4, q, w, queries, p.kd.ptr, p.rows, ratio, nullptr,
                                              p0, b, e, fused.ptr, stride, nullptr));
      CUDA_OK(cudaDeviceSynchronize());
      const auto f = fused.download(n), fo = folded.download(n);
      expect(fo == f, "TP4 fused scores == fold of four partials", p0 * 100 + queries * 4 + variant);
      std::vector<std::vector<std::uint16_t>> host(4, std::vector<std::uint16_t>(n));
      for (int k = 0; k < 4; ++k)
        CUDA_OK(cudaMemcpy(host[k].data(), parts[k], n * 2, cudaMemcpyDeviceToHost));
      long long bad = 0;
      for (int s = 0; s < queries; ++s)
        for (int t = 0; t < e - b; ++t) {
          const std::size_t i = static_cast<std::size_t>(s) * stride + t;
          const std::uint16_t four[4] = {host[0][i], host[1][i], host[2][i], host[3][i]};
          bad += !same_bits(fo[i], cpu_fold(four, 4));
        }
      expect(bad == 0, "TP4 fold of four partials == CPU R4", bad);
    }
  }
  {  // fused candidates, ratio 1
    const long long pos = 30000;
    const int queries = 3;
    IndexProblem p;
    p.make(r, static_cast<int>(pos + queries), 4 * queries, false, 8);
    std::vector<int> blocks(queries * 2048), counts(queries);
    for (int s = 0; s < queries; ++s) {
      const int c = static_cast<int>(pos + s + 1), nb = (c + 7) / 8;
      std::vector<int> pick;
      for (int j = 0; j < nb && static_cast<int>(pick.size()) < 2047; j += 1 + s) pick.push_back(j);
      if (pick.back() != nb - 1) pick.push_back(nb - 1);
      counts[s] = static_cast<int>(pick.size());
      std::copy(pick.begin(), pick.end(), blocks.begin() + s * 2048);
    }
    Buffer<int> bd(blocks.size()), cd(queries);
    bd.upload(blocks);
    cd.upload(counts);
    const std::size_t n = static_cast<std::size_t>(queries) * 2048 * 8;
    Buffer<std::uint16_t> part0(n), part1(n), part2(n), part3(n), folded(n), fused(n);
    std::uint16_t* parts[4] = {part0.ptr, part1.ptr, part2.ptr, part3.ptr};
    const void* q[4];
    const void* w[4];
    for (int k = 0; k < 4; ++k) {
      q[k] = p.qd.ptr + static_cast<std::size_t>(k) * queries * 8 * 128;
      w[k] = p.wd.ptr + static_cast<std::size_t>(k) * queries * 8;
      CUDA_OK(cudaMemset(parts[k], 0, n * 2));
      CUDA_OK(mirage_v41_indexer_partial_scores_candidates_heads(
          8, q[k], w[k], queries, p.kd.ptr, p.rows, 1, nullptr, pos, bd.ptr, 2048, cd.ptr, 2048,
          parts[k], 2048 * 8, nullptr));
    }
    CUDA_OK(cudaMemset(fused.ptr, 0, n * 2));
    const void* folded_in[4] = {part0.ptr, part1.ptr, part2.ptr, part3.ptr};
    CUDA_OK(mirage_v41_indexer_fold_partials(folded_in, 4, folded.ptr, static_cast<long long>(n), nullptr));
    CUDA_OK(mirage_v41_indexer_scores_candidates_world(4, q, w, queries, p.kd.ptr, p.rows, 1, nullptr,
                                                       pos, bd.ptr, 2048, cd.ptr, 2048, fused.ptr,
                                                       2048 * 8, nullptr));
    CUDA_OK(cudaDeviceSynchronize());
    expect(folded.download(n) == fused.download(n), "TP4 fused candidate scores == fold of four partials");
  }
}

void test_reduce() {
  Rng r(3);
  const int n = 300001;
  std::vector<std::uint16_t> a(n), b(n);
  for (int i = 0; i < n; ++i) {
    a[i] = random_bf16(r, 30);
    b[i] = random_bf16(r, 30);
    if (i % 1000 == 7) b[i] = static_cast<std::uint16_t>(a[i] ^ 0x8000);  // x + (-x)
  }
  a[1] = 0x7f80;
  b[1] = 0xff80;
  Buffer<std::uint16_t> ad(n), bd(n), od(n);
  ad.upload(a);
  bd.upload(b);
  CUDA_OK(mirage_v41_indexer_add_partials(ad.ptr, bd.ptr, od.ptr, n, nullptr));
  CUDA_OK(cudaDeviceSynchronize());
  const auto got = od.download(n);
  long long bad = 0;
  for (int i = 0; i < n; ++i) bad += !same_bits(got[i], cpu_add(a[i], b[i]));
  expect(bad == 0, "all-reduce emulation", bad);
  // Four ranks (R4): v = bf16(v + p_r) in rank order.
  std::vector<std::uint16_t> c4(n), d4(n);
  for (int i = 0; i < n; ++i) {
    c4[i] = random_bf16(r, 30);
    d4[i] = i % 997 == 3 ? static_cast<std::uint16_t>(c4[i] ^ 0x8000) : random_bf16(r, 30);
  }
  Buffer<std::uint16_t> cd(n), dd(n);
  cd.upload(c4);
  dd.upload(d4);
  const void* parts[4] = {ad.ptr, bd.ptr, cd.ptr, dd.ptr};
  CUDA_OK(mirage_v41_indexer_fold_partials(parts, 4, od.ptr, n, nullptr));
  CUDA_OK(cudaDeviceSynchronize());
  const auto got4 = od.download(n);
  bad = 0;
  for (int i = 0; i < n; ++i) {
    const std::uint16_t four[4] = {a[i], b[i], c4[i], d4[i]};
    bad += !same_bits(got4[i], cpu_fold(four, 4));
  }
  expect(bad == 0, "R4 all-reduce emulation (four ranks)", bad);
}

// Score vectors for the selection tests.
std::vector<std::uint16_t> scores_of(Rng& r, int n, int kind) {
  std::vector<std::uint16_t> s(n);
  for (int i = 0; i < n; ++i) {
    switch (kind) {
      case 0: s[i] = random_bf16(r, 8); break;                              // random
      case 1: s[i] = 0x3f80; break;                                         // all equal
      case 2: s[i] = bf16_rn(static_cast<float>(r.below(3)) - 1.0F); break; // 3 values
      case 3: s[i] = bf16_rn(static_cast<float>(r.below(40)) * 0.125F); break;
      case 4: s[i] = r.below(5) ? 0xff80 : bf16_rn(static_cast<float>(r.below(4))); break;
      default: s[i] = r.below(97) == 0 ? 0x7fc0 : (r.below(89) == 0 ? 0x7f80
                                                      : bf16_rn(static_cast<float>(r.below(7))));
    }
  }
  return s;
}

void test_topk() {
  Rng r(4);
  const std::vector<int> counts_all = quick ? std::vector<int>{1, 2, 511, 512, 513, 16392, 1048001}
                                            : std::vector<int>{1, 2, 3, 100, 511, 512, 513, 514,
                                                               1000, 4096, 16392, 65540, 131000,
                                                               524288, 1048001};
  const int max_rows = 1048001;
  // Queries 1 and 2 (multi-CTA passes per query, L1: up to 8 queries) and 9
  // (one CTA per query, the prefill tiles' schedule).
  constexpr int kQueries = 9;
  Buffer<unsigned char> scratch(std::max(mirage_v41_index_topk_scratch_bytes(kQueries, max_rows),
                                         mirage_v41_index_topk_scratch_bytes(2, max_rows)));
  Buffer<int> topk(kQueries * 512), counts(kQueries);
  Buffer<std::uint16_t> sd(static_cast<std::size_t>(kQueries) * (max_rows + 1));
  for (int c : counts_all) {
    for (int kind = 0; kind < 6; ++kind) {
      if (c > 200000 && kind % 2) continue;
      // Query q at position c - 1 + q (ratio 1) sees min(c + q, c + 1) rows.
      auto s = scores_of(r, c + 1, kind);
      std::vector<std::uint16_t> both(static_cast<std::size_t>(kQueries) * (c + 1));
      for (int q = 0; q < kQueries; ++q)
        std::copy(s.begin(), s.end(), both.begin() + static_cast<std::ptrdiff_t>(q) * (c + 1));
      CUDA_OK(cudaMemcpy(sd.ptr, both.data(), both.size() * 2, cudaMemcpyHostToDevice));
      for (int queries : {1, 2, kQueries}) {
        if (queries == kQueries && c > 200000) continue;
        const unsigned long long bytes = mirage_v41_index_topk_scratch_bytes(queries, c + 1);
        CUDA_OK(mirage_v41_index_topk(sd.ptr, c + 1, nullptr, 0, nullptr, queries, c + 1, 1,
                                      nullptr, c - 1, scratch.ptr, bytes, topk.ptr, 512,
                                      counts.ptr, nullptr));
        CUDA_OK(cudaDeviceSynchronize());
        const auto got = topk.download(kQueries * 512);
        const auto got_counts = counts.download(kQueries);
        for (int q = 0; q < queries; ++q) {
          const int cq = std::min(c + q, c + 1);
          const auto ref = cpu_topk(keys_of(s.data(), cq), std::min(512, cq));
          bool ok = got_counts[q] == static_cast<int>(ref.size());
          for (std::size_t i = 0; ok && i < ref.size(); ++i) ok = got[q * 512 + i] == ref[i];
          expect(ok, queries == 1 ? "dense top-k (multi-CTA)"
                     : queries == 2 ? "dense top-k (batch, multi-CTA)" : "dense top-k (batch, one CTA)",
                 static_cast<long long>(cq) * 10 + kind);
        }
      }
    }
  }
  // Candidate-compact top-k (layers 24..36): random candidate sets, including
  // few blocks (the -inf deficit is filled by position) and NaN / -inf scores.
  for (int c : {513, 1000, 16392, 65540, 131000, 1048001}) {
    for (int variant = 0; variant < 5; ++variant) {
      if (quick && variant > 2) continue;
      const int nb = (c + 7) / 8;
      std::vector<int> pick;
      const int want = variant == 3 ? 7 : (variant == 4 ? 60 : std::min(2048, nb));
      std::vector<char> used(nb, 0);
      pick.push_back(nb - 1);
      used[nb - 1] = 1;
      while (static_cast<int>(pick.size()) < want) {
        const int b = r.below(nb);
        if (!used[b]) {
          used[b] = 1;
          pick.push_back(b);
        }
      }
      std::sort(pick.begin(), pick.end());
      std::vector<std::uint16_t> compact(2048 * 8, 0xff80);
      const auto full = scores_of(r, c, variant % 3 == 2 ? 5 : (variant == 1 ? 2 : 0));
      for (std::size_t j = 0; j < pick.size(); ++j)
        for (int rr = 0; rr < 8; ++rr) {
          const long long pos = static_cast<long long>(pick[j]) * 8 + rr;
          if (pos < c) compact[j * 8 + rr] = full[pos];
        }
      // Official masked vector: candidates keep their score, the rest -inf.
      std::vector<std::uint32_t> masked(c, 0x007f);
      for (std::size_t j = 0; j < pick.size(); ++j)
        for (int rr = 0; rr < 8; ++rr) {
          const long long pos = static_cast<long long>(pick[j]) * 8 + rr;
          if (pos < c) masked[pos] = topk_key(compact[j * 8 + rr]);
        }
      const auto ref = cpu_topk(masked, std::min(512, c));
      std::vector<int> blocks(2048, 0);
      std::copy(pick.begin(), pick.end(), blocks.begin());
      const int count = static_cast<int>(pick.size());
      Buffer<int> bd(2048), cd(1);
      bd.upload(blocks);
      cd.upload(std::vector<int>{count});
      Buffer<std::uint16_t> cs(compact.size());
      cs.upload(compact);
      const unsigned long long bytes = mirage_v41_index_topk_scratch_bytes(1, c);
      CUDA_OK(mirage_v41_index_topk(cs.ptr, 2048 * 8, bd.ptr, 2048, cd.ptr, 1, c, 1, nullptr,
                                    c - 1, scratch.ptr, bytes, topk.ptr, 512, counts.ptr,
                                    nullptr));
      CUDA_OK(cudaDeviceSynchronize());
      const auto got = topk.download(512);
      const auto got_count = counts.download(1);
      bool ok = got_count[0] == static_cast<int>(ref.size());
      for (std::size_t i = 0; ok && i < ref.size(); ++i) ok = got[i] == ref[i];
      expect(ok, "candidate top-k == masked torch model", static_cast<long long>(c) * 10 + variant);
    }
  }
}

void test_blocks() {
  Rng r(5);
  const std::vector<int> cs = quick ? std::vector<int>{1, 9, 16384, 16392, 1048001}
                                    : std::vector<int>{1, 2, 8, 9, 100, 16383, 16384, 16385,
                                                       16392, 20000, 65540, 131000, 524288,
                                                       1048000, 1048001};
  const int max_rows = 1048001;
  constexpr int kQueries = 9;  // as test_topk: 1, 2 (multi-CTA), 9 (one CTA per query)
  Buffer<unsigned char> scratch(std::max(mirage_v41_candidate_scratch_bytes(kQueries, max_rows),
                                         mirage_v41_candidate_scratch_bytes(2, max_rows)));
  Buffer<int> blocks(kQueries * 2048), counts(kQueries);
  Buffer<std::uint16_t> sd(static_cast<std::size_t>(kQueries) * (max_rows + 1));
  for (int c : cs) {
    for (int kind = 0; kind < 6; ++kind) {
      if (c > 200000 && kind % 2) continue;
      auto s = scores_of(r, c + 1, kind);
      if (kind == 4 && c > 64)  // whole -inf blocks, and a NaN block
        for (int i = 0; i < 64; ++i) s[i] = i < 32 ? 0xff80 : 0x7fc0;
      std::vector<std::uint16_t> both(static_cast<std::size_t>(kQueries) * (c + 1));
      for (int q = 0; q < kQueries; ++q)
        std::copy(s.begin(), s.end(), both.begin() + static_cast<std::ptrdiff_t>(q) * (c + 1));
      CUDA_OK(cudaMemcpy(sd.ptr, both.data(), both.size() * 2, cudaMemcpyHostToDevice));
      for (int queries : {1, 2, kQueries}) {
        if (queries == kQueries && c > 200000) continue;
        const unsigned long long bytes = mirage_v41_candidate_scratch_bytes(queries, c + 1);
        CUDA_OK(mirage_v41_candidate_blocks(sd.ptr, c + 1, queries, c + 1, 1, nullptr, c - 1,
                                            scratch.ptr, bytes, blocks.ptr, 2048, counts.ptr,
                                            nullptr));
        CUDA_OK(cudaDeviceSynchronize());
        const auto got = blocks.download(kQueries * 2048);
        const auto got_counts = counts.download(kQueries);
        for (int q = 0; q < queries; ++q) {
          const auto ref = cpu_blocks(s.data(), std::min(c + q, c + 1));
          bool ok = got_counts[q] == static_cast<int>(ref.size());
          for (std::size_t i = 0; ok && i < ref.size(); ++i) ok = got[q * 2048 + i] == ref[i];
          expect(ok, queries == 1 ? "candidate blocks (multi-CTA)"
                     : queries == 2 ? "candidate blocks (batch, multi-CTA)" : "candidate blocks (batch, one CTA)",
                 static_cast<long long>(c + q) * 10 + kind);
        }
      }
    }
  }
}

void test_lists() {
  Rng r(6);
  Buffer<int> topk(2 * 512), counts(2), list(2 * 700), lengths(2);
  for (long long p : {0LL, 1LL, 2LL, 5LL, 126LL, 127LL, 128LL, 129LL, 255LL, 256LL, 1000LL,
                      1048575LL}) {
    for (int window_only = 0; window_only < 2; ++window_only) {
      std::vector<int> t(2 * 512), cnt(2);
      for (int q = 0; q < 2; ++q) {
        cnt[q] = window_only ? 0 : r.below(513);
        std::vector<int> v(cnt[q]);
        for (auto& x : v) x = r.below(1 << 20);
        std::sort(v.begin(), v.end());
        std::copy(v.begin(), v.end(), t.begin() + q * 512);
      }
      topk.upload(t);
      counts.upload(cnt);
      const long long woff = 37, coff = 5000000;
      CUDA_OK(cudaMemset(list.ptr, 0x11, list.count * 4));
      CUDA_OK(mirage_v41_attention_list(window_only ? nullptr : topk.ptr, 512, counts.ptr, 2,
                                        nullptr, p, woff, coff, list.ptr, 700, lengths.ptr, 650,
                                        nullptr));
      CUDA_OK(cudaDeviceSynchronize());
      const auto got = list.download(2 * 700);
      const auto len = lengths.download(2);
      for (int q = 0; q < 2; ++q) {
        const long long pos = p + q;
        std::vector<int> ref;
        if (pos == 0) {
          ref.push_back(static_cast<int>(woff));
        } else {
          // get_window_topk_idxs(start_pos = pos): oldest first, > pos -> -1.
          const long long oldest = pos % 128 + 1;
          for (long long i = oldest; i < 128; ++i) ref.push_back(i > pos ? -1 : static_cast<int>(woff + i));
          for (long long i = 0; i < oldest; ++i) ref.push_back(i > pos ? -1 : static_cast<int>(woff + i));
        }
        for (int i = 0; i < cnt[q]; ++i) ref.push_back(static_cast<int>(coff + t[q * 512 + i]));
        bool ok = len[q] == static_cast<int>(ref.size());
        for (std::size_t i = 0; ok && i < ref.size(); ++i) ok = got[q * 700 + i] == ref[i];
        for (int i = static_cast<int>(ref.size()); ok && i < 650; ++i) ok = got[q * 700 + i] == -1;
        for (int i = std::max(650, static_cast<int>(ref.size())); ok && i < 700; ++i)
          ok = got[q * 700 + i] == 0x11111111;
        expect(ok, "attention list", pos * 2 + window_only);
      }
    }
  }
}

void test_state() {
  MirageV41StateLayout l{};
  expect(mirage_v41_state_layout(1048576, &l) == 0, "layout 1M");
  expect(l.checkpoint_bytes == 5267456ULL, "checkpoint bytes", static_cast<long long>(l.checkpoint_bytes));
  expect(l.total_bytes == 5267456ULL + 3ULL * 524288 * 1280 + 1048576ULL * 1280, "total bytes 1M",
         static_cast<long long>(l.total_bytes));
  expect(l.kv[0] == 5267456ULL && l.kv[3] == 5267456ULL + 3ULL * 524288 * 1024, "kv offsets");
  expect(l.index_k[0] == 5267456ULL + 3ULL * 524288 * 1024 + 1048576ULL * 1024, "index-K offsets");
  for (int i = 0; i < 4; ++i) expect(l.kv[i] % 4096 == 0 && l.index_k[i] % 4096 == 0, "alignment");
  expect(mirage_v41_state_row_offset(&l, 3) ==
             static_cast<long long>((l.kv[0] - l.ring[3]) / 1024), "row offset layer 3");
  expect(mirage_v41_state_row_offset(&l, 25) ==
             static_cast<long long>((l.kv[3] - l.ring[25]) / 1024), "row offset layer 25");
  expect(mirage_v41_state_row_offset(&l, 1) == -1, "window layer has no compressed rows");
  expect(mirage_v41_state_layout(1000, &l) != 0, "reject N % 64 != 0");
  MirageV41DecodeWorkspace ws{};
  expect(mirage_v41_decode_workspace(1048576, &ws) == 0 && ws.scores == 0 &&
             ws.compact == 2097152 && ws.total % 256 == 0 && ws.total < (4ULL << 20) &&
             ws.candidate_scratch >= ws.topk_scratch + mirage_v41_index_topk_scratch_bytes(1, 1048576),
         "decode workspace 1M", static_cast<long long>(ws.total));
  std::printf("decode workspace at 1M positions: %llu bytes\n", static_cast<unsigned long long>(ws.total));
  MirageV41LayerKind k{};
  int good = 0;
  for (int layer = 0; layer < 40; ++layer) {
    mirage_v41_layer_kind(layer, &k);
    const int ratio = layer < 2 ? 0 : (layer < 20 ? 2 : 1);
    const int src = layer < 2 ? -1 : (layer < 20 ? 2 + (layer - 2) / 6 * 6 : 20);
    const int idx = layer < 2 ? -1 : (layer < 20 ? src : 20 + (layer - 20) / 4 * 4);
    good += k.ratio == ratio && k.kv_source == src && k.index_source == idx &&
            k.candidate_source == (layer == 20) &&
            k.uses_candidates == (layer == 24 || layer == 28 || layer == 32 || layer == 36);
  }
  expect(good == 40, "layer kinds", good);
  // Reset / checkpoint / restore on a small layout.
  MirageV41StateLayout s{};
  mirage_v41_state_layout(4096, &s);
  Buffer<unsigned char> state(s.total_bytes), ckpt(s.checkpoint_bytes);
  CUDA_OK(cudaMemset(state.ptr, 0x5a, s.total_bytes));
  CUDA_OK(mirage_v41_state_reset(state.ptr, &s, nullptr));
  CUDA_OK(cudaDeviceSynchronize());
  auto host = state.download(s.total_bytes);
  bool ok = true;
  for (std::uint64_t i = 0; i < s.ring[39] + 131072; ++i) ok = ok && host[i] == 0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 4096; ++j) ok = ok && host[s.tail_kv[i] + j] == 0;
    for (int j = 0; j < 1024; ++j) {
      float f;
      std::memcpy(&f, &host[s.tail_score[i] + 4 * j], 4);
      ok = ok && std::isinf(f) && f < 0;
    }
  }
  ok = ok && host[s.kv[0]] == 0x5a;  // append-only arrays untouched
  expect(ok, "state reset");
  std::vector<unsigned char> pattern(s.checkpoint_bytes);
  for (std::size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<unsigned char>(i * 131 + 7);
  CUDA_OK(cudaMemcpy(state.ptr, pattern.data(), pattern.size(), cudaMemcpyHostToDevice));
  CUDA_OK(mirage_v41_state_checkpoint(state.ptr, ckpt.ptr, &s, nullptr));
  CUDA_OK(mirage_v41_state_reset(state.ptr, &s, nullptr));
  CUDA_OK(mirage_v41_state_restore(state.ptr, ckpt.ptr, &s, nullptr));
  CUDA_OK(cudaDeviceSynchronize());
  host = state.download(s.checkpoint_bytes);
  expect(std::memcmp(host.data(), pattern.data(), pattern.size()) == 0, "checkpoint / restore");
}

void test_rope() {
  for (int kind = 0; kind < 2; ++kind) {
    const long long n = 1 << 20;
    Buffer<float> full(static_cast<std::size_t>(n) * 64), part(100000 * 64);
    CUDA_OK(mirage_v41_rope_table(full.ptr, 0, n, kind, nullptr));
    CUDA_OK(mirage_v41_rope_table(part.ptr, 900000, 100000, kind, nullptr));
    CUDA_OK(cudaDeviceSynchronize());
    const auto a = full.download(full.count);
    const auto b = part.download(part.count);
    expect(std::memcmp(a.data() + 900000LL * 64, b.data(), b.size() * 4) == 0,
           "rope table row invariance", kind);
    // Row 0 is (1, 0); rows are unit vectors to float precision.
    bool ok = true;
    for (int i = 0; i < 32; ++i) ok = ok && a[2 * i] == 1.0F && a[2 * i + 1] == 0.0F;
    for (long long e = 0; e < n * 32; e += 4099) {
      const double c = a[2 * e], s = a[2 * e + 1];
      ok = ok && std::fabs(c * c + s * s - 1.0) < 1e-6;
    }
    expect(ok, "rope table sanity", kind);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string only;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg.rfind("--only=", 0) == 0) only = arg.substr(7);
    else if (arg == "--quick") quick = true;
    else if (arg == "--negative") negative = true;
  }
  struct Test {
    const char* name;
    void (*run)();
  } tests[] = {{"logits", test_logits}, {"partial", test_partial}, {"fused", test_fused},
               {"partial8", test_partial8},
               {"reduce", test_reduce},
               {"topk", test_topk},     {"blocks", test_blocks},   {"lists", test_lists},
               {"state", test_state},   {"rope", test_rope}};
  std::printf("%s\n", mirage_v41_indexer_contract());
  for (const auto& t : tests) {
    if (!only.empty() && only != t.name) continue;
    const int before = failures;
    const long long checks_before = checks;
    t.run();
    std::printf("[%s] %lld checks, %d failures\n", t.name, checks - checks_before,
                failures - before);
  }
  std::printf("%s: %lld checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
  return failures ? 1 : 0;
}
