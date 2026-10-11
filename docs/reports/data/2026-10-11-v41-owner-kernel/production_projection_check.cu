// Calls the production nvfp4_project on arena-layout blocks and prints an output hash per case
// plus per-projection timing; run once with MIRAGE_V41_NVFP4_GROUPED_MMA=0 and once with =1.
#include "nvfp4_projection.cuh"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace mirage::backends::deepseek_v41_ffn;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("ERR %s line %d\n", cudaGetErrorString(e_), __LINE__); return 1; } } while (0)
constexpr size_t kProj = 6'635'528, kBlock = 19'910'656, kScale = 5'898'240;
int main() {
  const int blocks = 12;
  std::mt19937 rng(671);
  unsigned char* host; CK(cudaHostAlloc((void**)&host, blocks * kBlock, cudaHostAllocMapped | cudaHostAllocWriteCombined));
  std::vector<unsigned char> blk(kBlock);
  for (int e = 0; e < blocks; ++e) {
    for (int p = 0; p < 3; ++p) {
      unsigned char* b = blk.data() + p * kProj;
      for (size_t i = 0; i < kScale; ++i) b[i] = rng() & 0xff;
      for (size_t i = kScale; i < kProj - 8; ++i) b[i] = 0x28 + rng() % 0x20;
      float s2 = 0.002f + (rng() % 1000) * 1e-6f, in = 0.01f + (rng() % 1000) * 1e-5f;
      memcpy(b + kProj - 8, &s2, 4); memcpy(b + kProj - 4, &in, 4);
    }
    memcpy(host + e * kBlock, blk.data(), kBlock);
  }
  unsigned char* dev; CK(cudaHostGetDevicePointer((void**)&dev, host, 0));
  const int max_rows = 64;
  std::vector<__nv_bfloat16> x(max_rows * 5120);
  for (auto& v : x) v = __float2bfloat16((int(rng() % 2001) - 1000) / 250.0f);
  __nv_bfloat16 *in, *out; void* ws;
  CK(cudaMalloc(&in, x.size() * 2)); CK(cudaMemcpy(in, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&out, max_rows * 5120 * 2));
  size_t wsb = std::max(nvfp4_projection_workspace_bytes(max_rows, 2304, 5120), nvfp4_projection_workspace_bytes(max_rows, 5120, 2304));
  CK(cudaMalloc(&ws, wsb));
  auto view = [&](int e, int p) {
    const unsigned char* b = dev + e * kBlock + p * kProj;
    return Nvfp4ProjectionView{b, b + kScale, (const float*)(b + kProj - 8), (const float*)(b + kProj - 4),
                               p == 1 ? 5120 : 2304, p == 1 ? 2304 : 5120};
  };
  std::vector<unsigned char> h(max_rows * 5120 * 2);
  unsigned long long all = 1469598103934665603ull;
  int cases = 0;
  for (int rows : {1, 2, 4, 16, 17, 64})
    for (int e = 0; e < blocks; ++e)
      for (int p = 0; p < 3; ++p) {
        if (rows > 16 && p != 1) continue;  // >16 rows: only packed W2 takes the small path
        auto w = view(e, p);
        CK(cudaMemset(out, 0x7f, max_rows * 5120 * 2));
        CK(nvfp4_project(in, rows, w, out, ws, wsb, nullptr)); CK(cudaDeviceSynchronize());
        size_t bytes = size_t(rows) * w.n * 2;
        CK(cudaMemcpy(h.data(), out, bytes, cudaMemcpyDeviceToHost));
        unsigned long long f = 1469598103934665603ull;
        for (size_t i = 0; i < bytes; ++i) f = (f ^ h[i]) * 1099511628211ull;
        all = (all ^ f) * 1099511628211ull; ++cases;
        if (e == 0) printf("rows %2d proj %d hash %016llx\n", rows, p, f);
      }
  printf("cases %d combined %016llx\n", cases, all);
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  for (int rows : {1, 4}) {
    std::vector<float> ms;
    for (int it = 0; it < 3 * blocks; ++it) {
      int e = it % blocks;
      cudaEventRecord(a);
      for (int p : {0, 2, 1}) nvfp4_project(in, rows, view(e, p), out, ws, wsb, nullptr);
      cudaEventRecord(b); cudaEventSynchronize(b);
      float t; cudaEventElapsedTime(&t, a, b); if (it >= blocks) ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    printf("rows %d: one expert via nvfp4_project (quantize+projection x3) median %.3f ms\n", rows, ms[ms.size() / 2]);
  }
  CK(cudaGetLastError());
  return 0;
}
