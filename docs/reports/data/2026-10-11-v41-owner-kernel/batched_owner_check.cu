// Owner layer: per-route path (plugin's non-batched sequence) vs nvfp4_owner_batch_m1. FP32 partials must be
// byte-identical; prints timing for both. Run with MIRAGE_V41_NVFP4_GROUPED_MMA=0 and =1.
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
  const int blocks = 24;
  std::mt19937 rng(42);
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
  std::vector<__nv_bfloat16> x(5120);
  for (auto& v : x) v = __float2bfloat16((int(rng() % 2001) - 1000) / 250.0f);
  std::vector<float> wts(6); for (auto& w : wts) w = 0.05f + (rng() % 1000) * 1e-4f;
  __nv_bfloat16 *hid, *gate, *up, *act, *down; float *rw, *p_ref, *p_new; void *ws, *bws;
  CK(cudaMalloc(&hid, 5120 * 2)); CK(cudaMemcpy(hid, x.data(), 5120 * 2, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&rw, 24)); CK(cudaMemcpy(rw, wts.data(), 24, cudaMemcpyHostToDevice));
  for (auto** q : {&gate, &up, &act, &down}) CK(cudaMalloc(q, 5120 * 2));
  CK(cudaMalloc(&p_ref, 5120 * 4)); CK(cudaMalloc(&p_new, 5120 * 4));
  size_t wsb = std::max(nvfp4_projection_workspace_bytes(1, 2304, 5120), nvfp4_projection_workspace_bytes(1, 5120, 2304));
  CK(cudaMalloc(&ws, wsb)); CK(cudaMalloc(&bws, 6 << 20));
  auto view = [&](int e, int p) {
    const unsigned char* b = dev + e * kBlock + p * kProj;
    return Nvfp4ProjectionView{b, b + kScale, (const float*)(b + kProj - 8), (const float*)(b + kProj - 4),
                               p == 1 ? 5120 : 2304, p == 1 ? 2304 : 5120};
  };
  auto per_route = [&](const int* experts, int count) {
    cudaMemsetAsync(p_ref, 0, 5120 * 4);
    for (int r = 0; r < count; ++r) {
      int e = experts[r];
      nvfp4_project(hid, 1, view(e, 0), gate, ws, wsb, nullptr);
      nvfp4_project(hid, 1, view(e, 2), up, ws, wsb, nullptr);
      nvfp4_weighted_swiglu(gate, up, rw + r, act, 2304, nullptr);
      nvfp4_project(act, 1, view(e, 1), down, ws, wsb, nullptr);
      nvfp4_accumulate(down, p_ref, nullptr, 1, 5120, nullptr);
    }
  };
  auto batched = [&](const int* experts, int count) {
    Nvfp4OwnerBatchM1 b{};
    b.count = count;
    for (int r = 0; r < count; ++r) { b.blocks[r] = dev + experts[r] * kBlock; b.ordinals[r] = r; }
    return nvfp4_owner_batch_m1(hid, rw, b, p_new, bws, 6 << 20, nullptr);
  };
  std::vector<unsigned char> a(5120 * 4), c(5120 * 4);
  int cases = 0, bad = 0;
  for (int count = 1; count <= 6; ++count)
    for (int start = 0; start + count <= blocks; start += count) {
      int ex[6]; for (int r = 0; r < count; ++r) ex[r] = start + r;
      per_route(ex, count); CK(batched(ex, count)); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(a.data(), p_ref, 5120 * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(c.data(), p_new, 5120 * 4, cudaMemcpyDeviceToHost));
      ++cases; bad += memcmp(a.data(), c.data(), 5120 * 4) != 0;
    }
  printf("batched vs per-route partials: %d cases, %d mismatches\n", cases, bad);
  cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
  for (int mode = 0; mode < 2; ++mode) {
    std::vector<float> ms;
    for (int it = 0; it < 24; ++it) {
      int ex[3] = {(it * 3) % blocks, (it * 3 + 1) % blocks, (it * 3 + 2) % blocks};
      cudaEventRecord(t0); if (mode) batched(ex, 3); else per_route(ex, 3); cudaEventRecord(t1); cudaEventSynchronize(t1);
      float t; cudaEventElapsedTime(&t, t0, t1); if (it >= 8) ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    printf("%-10s 3-route owner layer median %.3f ms\n", mode ? "batched" : "per-route", ms[ms.size() / 2]);
  }
  CK(cudaGetLastError());
  return bad != 0;
}
