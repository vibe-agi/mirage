// Copy-pattern study on arena-like WC mapped memory: CTA copies R rows (stride 2560 B) in K-chunks of
// `run` bytes per row with a 2- or 3-deep cp.async pipeline, no compute. Isolates run length vs pipelining.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s\n", cudaGetErrorString(e_)); return 1; } } while (0)
__device__ __forceinline__ void cp16(void* s, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(s)), "l"(g));
}
template <int Stages>
__global__ void chunks(const unsigned char* p, int rows, int run, unsigned* out) {
  extern __shared__ __align__(16) unsigned char sm[];
  const unsigned char* base = p + size_t(blockIdx.x) * rows * 2560;
  const int n = 2560 / run, per = run / 16, stage = rows * run;
  auto load = [&](int c) { for (int i = threadIdx.x; i < rows * per; i += blockDim.x)
      cp16(sm + (c % Stages) * stage + i * 16, base + size_t(i / per) * 2560 + c * run + (i % per) * 16); };
  for (int c = 0; c < Stages - 1; ++c) { if (c < n) load(c); asm volatile("cp.async.commit_group;\n" ::); }
  unsigned acc = 0;
  for (int c = 0; c < n; ++c) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(Stages - 2)); __syncthreads();
    if (c + Stages - 1 < n) load(c + Stages - 1);
    asm volatile("cp.async.commit_group;\n" ::);
    acc ^= *reinterpret_cast<unsigned*>(sm + (c % Stages) * stage + threadIdx.x * 4);
    __syncthreads();
  }
  if (acc == 0x9e3779b9u) out[0] = 1;
}
int main() {
  const size_t bytes = size_t(2304) * 6 * 2560, total = bytes * 8;
  unsigned char *h, *d; unsigned* sink;
  CK(cudaHostAlloc((void**)&h, total, cudaHostAllocMapped | cudaHostAllocWriteCombined));
  for (size_t i = 0; i < total; i += 4096) h[i] = 1;
  CK(cudaHostGetDevicePointer((void**)&d, h, 0)); CK(cudaMalloc(&sink, 64));
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  for (int rows : {8, 32, 64})
    for (int run : {256, 640, 1280, 2560})
      for (int stages : {2, 3}) {
        int smem = stages * rows * run;
        if (smem > 96 * 1024) continue;
        auto k = stages == 2 ? chunks<2> : chunks<3>;
        CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        int threads = rows >= 32 ? 128 : 32, occ = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k, threads, smem));
        std::vector<float> ms;
        for (int it = 0; it < 24; ++it) {
          cudaEventRecord(a);
          k<<<bytes / (size_t(rows) * 2560), threads, smem>>>(d + (it % 8) * bytes, rows, run, sink);
          cudaEventRecord(b); cudaEventSynchronize(b);
          float t; cudaEventElapsedTime(&t, a, b); if (it >= 8) ms.push_back(t);
        }
        CK(cudaGetLastError());
        std::sort(ms.begin(), ms.end());
        printf("rows %2d run %4d B stages %d (occ %2d, %3d thr): %.0f GB/s\n", rows, run, stages, occ, threads,
               bytes / (ms[ms.size() / 2] * 1e-3) / 1e9);
      }
}
