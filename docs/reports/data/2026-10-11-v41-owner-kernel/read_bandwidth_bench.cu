// GPU read-bandwidth microbenchmark for GB10: how fast can the GPU stream
// weights from each memory placement, and how many CTAs does it take?
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                  \
  do {                                                                         \
    cudaError_t e_ = (x);                                                      \
    if (e_ != cudaSuccess) {                                                   \
      fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

__global__ void read_kernel(const uint4* __restrict__ p, size_t n, unsigned* out) {
  unsigned acc = 0;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  for (; i + 3 * stride < n; i += 4 * stride) {
    uint4 a = __ldg(p + i), b = __ldg(p + i + stride);
    uint4 c = __ldg(p + i + 2 * stride), d = __ldg(p + i + 3 * stride);
    acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w;
    acc ^= c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
  }
  for (; i < n; i += stride) {
    uint4 a = __ldg(p + i);
    acc ^= a.x ^ a.y ^ a.z ^ a.w;
  }
  if (acc == 0x9e3779b9u) out[0] = acc;  // keeps the loads alive
}

struct Buf {
  void* host = nullptr;
  void* dev = nullptr;
  std::string kind;
};

static Buf alloc(const std::string& kind, size_t bytes) {
  Buf b;
  b.kind = kind;
  if (kind == "device") {
    CK(cudaMalloc(&b.dev, bytes));
    CK(cudaMemset(b.dev, 0x5a, bytes));
  } else if (kind == "wc_pinned") {
    CK(cudaHostAlloc(&b.host, bytes, cudaHostAllocMapped | cudaHostAllocWriteCombined));
    memset(b.host, 0x5a, bytes);
    CK(cudaHostGetDevicePointer(&b.dev, b.host, 0));
  } else if (kind == "pinned") {
    CK(cudaHostAlloc(&b.host, bytes, cudaHostAllocMapped));
    memset(b.host, 0x5a, bytes);
    CK(cudaHostGetDevicePointer(&b.dev, b.host, 0));
  } else if (kind == "registered") {
    b.host = aligned_alloc(1 << 21, bytes);
    memset(b.host, 0x5a, bytes);
    CK(cudaHostRegister(b.host, bytes, cudaHostRegisterMapped));
    CK(cudaHostGetDevicePointer(&b.dev, b.host, 0));
  } else if (kind == "pageable") {
    b.host = aligned_alloc(1 << 21, bytes);
    memset(b.host, 0x5a, bytes);
    b.dev = b.host;  // ATS: GPU dereferences the host virtual address
  }
  CK(cudaDeviceSynchronize());
  return b;
}

static void release(Buf& b) {
  if (b.kind == "device") CK(cudaFree(b.dev));
  else if (b.kind == "wc_pinned" || b.kind == "pinned") CK(cudaFreeHost(b.host));
  else if (b.kind == "registered") { CK(cudaHostUnregister(b.host)); free(b.host); }
  else free(b.host);
}

// Median GB/s for reading `window` bytes per launch, rotating windows through
// the whole buffer so consecutive launches do not hit in L2.
static double measure(const Buf& b, size_t total, size_t window, int blocks, int threads,
                      unsigned* out, int iters) {
  size_t windows = total / window;
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  for (int w = 0; w < 3; ++w) {
    auto p = (const uint4*)((const char*)b.dev + (w % windows) * window);
    read_kernel<<<blocks, threads>>>(p, window / 16, out);
  }
  CK(cudaDeviceSynchronize());
  std::vector<float> ms;
  for (int it = 0; it < iters; ++it) {
    auto p = (const uint4*)((const char*)b.dev + ((it + 3) % windows) * window);
    CK(cudaEventRecord(e0));
    read_kernel<<<blocks, threads>>>(p, window / 16, out);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float t;
    CK(cudaEventElapsedTime(&t, e0, e1));
    ms.push_back(t);
  }
  CK(cudaGetLastError());
  std::sort(ms.begin(), ms.end());
  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));
  return window / (ms[ms.size() / 2] * 1e-3) / 1e9;
}

int main(int argc, char** argv) {
  size_t total = (argc > 1 ? atoll(argv[1]) : 1024) << 20;
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  int pma = 0, pmht = 0, dmh = 0;
  cudaDeviceGetAttribute(&pma, cudaDevAttrPageableMemoryAccess, 0);
  cudaDeviceGetAttribute(&pmht, cudaDevAttrPageableMemoryAccessUsesHostPageTables, 0);
  cudaDeviceGetAttribute(&dmh, cudaDevAttrDirectManagedMemAccessFromHost, 0);
  printf("device %s sm_%d%d SMs=%d L2=%d MB pageableAccess=%d usesHostPageTables=%d directManagedFromHost=%d\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize >> 20, pma, pmht, dmh);
  unsigned* out;
  CK(cudaMalloc(&out, 64));
  int sms = prop.multiProcessorCount;
  const char* kinds[] = {"device", "wc_pinned", "pinned", "registered", "pageable"};
  for (const char* k : kinds) {
    if (std::string(k) == "pageable" && !pma) { printf("%-11s skipped (no pageable access)\n", k); continue; }
    Buf b = alloc(k, total);
    // full-occupancy streaming at three window sizes
    double big = measure(b, total, 256u << 20, sms * 8, 512, out, 15);
    double mid = measure(b, total, 64u << 20, sms * 8, 512, out, 30);
    double small = measure(b, total, 6u << 20, sms * 8, 512, out, 60);
    printf("%-11s window256MB %6.1f GB/s | window64MB %6.1f GB/s | window6MB %6.1f GB/s\n", k, big, mid, small);
    // grid sweep on 64 MB windows (CTAs x 256 threads)
    printf("%-11s grid sweep (64MB, 256 thr):", k);
    for (int blocks : {8, 18, 36, 48, 96, 192, 384, 768}) {
      printf(" %d:%.0f", blocks, measure(b, total, 64u << 20, blocks, 256, out, 15));
    }
    printf(" GB/s\n");
    fflush(stdout);
    release(b);
  }
  CK(cudaFree(out));
  return 0;
}
