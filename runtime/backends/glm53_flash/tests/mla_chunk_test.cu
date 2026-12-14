// GLM fast prefill phase 2e, gate K2e (one GPU): mirage_glm53_sparse_mla_chunk -- the sparse MLA with its absorb and
// output projections once over all rows -- equals mirage_glm53_sparse_mla_rows called per 16-row group, byte for
// byte over the whole output buffer (3 rows past the last untouched in both): the per-rank 16 heads of 64 (head0 16),
// the latent cache of 8,192 positions, 2,051 selected tokens per row with unused (-1) slots, rows on and off the
// 16-row boundary up to 512 (the engine's group). The attend kernel is the process's (MIRAGE_GLM53_MLA_FMA=1: the FMA
// one, else the MMA one): K runs this test once with each.
//   mla_chunk_test      last line "mla_chunk_test: PASS|FAIL"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "mirage/backends/glm53_flash/sparse_mla.h"

#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);       \
      std::exit(2);                                                                              \
    }                                                                                            \
  } while (0)

namespace {

uint16_t bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

template <class T>
T* dev(const std::vector<T>& h) {
  T* p = nullptr;
  CK(cudaMalloc(&p, h.size() * sizeof(T)));
  CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

}  // namespace

int main() {
  const int heads = 16, heads_total = 64, head0 = 16, lat = 512, nope = 256, vdim = 256, T = 8192, n = 2051;
  const int maxrows = 512;
  const char* fe = std::getenv("MIRAGE_GLM53_MLA_FMA");
  std::printf("mla_chunk_test: attend kernel %s\n", fe && fe[0] == '1' ? "FMA (MIRAGE_GLM53_MLA_FMA=1)" : "MMA (default)");
  std::mt19937 g(77);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<uint16_t> kvb(static_cast<size_t>(heads_total) * (nope + vdim) * lat);
  for (auto& v : kvb) v = bf16_bits(0.04f * nd(g));
  std::vector<uint16_t> latent(static_cast<size_t>(T) * lat);
  for (auto& v : latent) v = bf16_bits(nd(g));
  std::vector<uint16_t> q(static_cast<size_t>(maxrows) * heads * nope);
  for (auto& v : q) v = bf16_bits(nd(g));
  std::vector<int> tok(static_cast<size_t>(maxrows) * n);
  std::uniform_int_distribution<int> ut(0, T - 1);
  for (int r = 0; r < maxrows; ++r) {
    const int used = n - 3 * (r % 4);  // some rows leave unused (-1) slots at the end
    for (int i = 0; i < n; ++i) tok[static_cast<size_t>(r) * n + i] = i < used ? ut(g) : -1;
  }
  auto* dkvb = dev(kvb);
  auto* dlat = dev(latent);
  auto* dq = dev(q);
  auto* dtok = dev(tok);
  const size_t per = mirage_glm53_sparse_mla_scratch_bytes(heads, n);
  void* scratch = nullptr;
  CK(cudaMalloc(&scratch, 16 * per));
  float *qlc = nullptr, *olc = nullptr;
  CK(cudaMalloc(&qlc, static_cast<size_t>(maxrows) * heads * lat * 4));
  CK(cudaMalloc(&olc, static_cast<size_t>(maxrows) * heads * lat * 4));
  const size_t ob = static_cast<size_t>(maxrows + 3) * heads * vdim * 2;
  void *oref = nullptr, *ochk = nullptr;
  CK(cudaMalloc(&oref, ob));
  CK(cudaMalloc(&ochk, ob));
  int failures = 0;
  long long cases = 0;
  for (int rows : {1, 2, 15, 16, 17, 100, 512}) {
    CK(cudaMemset(oref, 0x5a, ob));
    CK(cudaMemset(ochk, 0x5a, ob));
    for (int off = 0; off < rows; off += 16) {  // the reference: one sparse_mla_rows per 16-row group
      const int R = rows - off < 16 ? rows - off : 16;
      CK(mirage_glm53_sparse_mla_rows(dq + static_cast<size_t>(off) * heads * nope, R, heads, dkvb, head0, dlat,
                                      dtok + static_cast<size_t>(off) * n, n, scratch,
                                      static_cast<uint16_t*>(oref) + static_cast<size_t>(off) * heads * vdim, nullptr,
                                      nullptr));
    }
    CK(mirage_glm53_sparse_mla_chunk(dq, rows, heads, dkvb, head0, dlat, dtok, n, scratch, qlc, olc, ochk, nullptr));
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> a(ob), b(ob);
    CK(cudaMemcpy(a.data(), oref, ob, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), ochk, ob, cudaMemcpyDeviceToHost));
    if (std::memcmp(a.data(), b.data(), ob) != 0) {
      size_t i = 0;
      while (a[i] == b[i]) ++i;
      std::printf("FAIL rows %d: byte %zu of %zu differs (row %zu)\n", rows, i, ob, i / (static_cast<size_t>(heads) * vdim * 2));
      ++failures;
    }
    // Also verify mirage_glm53_sparse_mla_chunk_owner with cyclically permuted c_lists [world=4][s4][16][n]
    const int world = 4, nsub = (rows + 15) / 16, s4 = (nsub + world - 1) / world;
    std::vector<int> clists(static_cast<size_t>(world) * s4 * 16 * n, -1);
    for (int ss = 0; ss < nsub; ++ss) {
      const int R = rows - 16 * ss < 16 ? rows - 16 * ss : 16;
      const size_t dst_row = static_cast<size_t>((ss % world) * s4 + ss / world) * 16;
      std::memcpy(clists.data() + dst_row * n, tok.data() + static_cast<size_t>(16 * ss) * n,
                  static_cast<size_t>(R) * n * sizeof(int));
    }
    auto* dclists = dev(clists);
    CK(cudaMemset(ochk, 0x5a, ob));
    CK(mirage_glm53_sparse_mla_chunk_owner(dq, rows, heads, dkvb, head0, dlat, dclists, n, 0, world, s4, scratch, qlc,
                                           olc, ochk, nullptr));
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(b.data(), ochk, ob, cudaMemcpyDeviceToHost));
    if (std::memcmp(a.data(), b.data(), ob) != 0) {
      size_t i = 0;
      while (a[i] == b[i]) ++i;
      std::printf("FAIL owner rows %d: byte %zu of %zu differs (row %zu)\n", rows, i, ob,
                  i / (static_cast<size_t>(heads) * vdim * 2));
      ++failures;
    }
    CK(cudaFree(dclists));
    ++cases;
  }
  if (mirage_glm53_sparse_mla_chunk(dq, 0, heads, dkvb, head0, dlat, dtok, n, scratch, qlc, olc, ochk, nullptr) !=
      cudaErrorInvalidValue) {
    std::printf("FAIL: rows 0 accepted\n");
    ++failures;
  }
  if (mirage_glm53_sparse_mla_chunk_owner(dq, 16, heads, dkvb, head0, dlat, dtok, n, 0, 0, 1, scratch, qlc, olc, ochk,
                                         nullptr) != cudaErrorInvalidValue) {
    std::printf("FAIL: owner world 0 accepted\n");
    ++failures;
  }
  (void)cudaGetLastError();
  std::printf("1 sparse_mla_chunk == sparse_mla_rows per 16-row group (whole buffers): %lld cases, %d failures\n", cases,
              failures);
  std::printf("mla_chunk_test: %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
