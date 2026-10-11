// Latency/throughput of the block-scaled SM120_16x8x64_TN_VS atom on GB10: dependent chains per warp.
#include <cuda_runtime.h>
#include "cute/tensor.hpp"
#include "cute/arch/mma_sm120.hpp"
#include <cstdio>
using Atom = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<cutlass::float_e2m1_t, cutlass::float_e2m1_t, float,
                                                             cutlass::float_ue4m3_t, 16>;
template <int Chains>
__global__ void chain(unsigned seed, int iters, float* out, long long* cycles) {
  float d[Chains][4] = {};
  unsigned a0 = seed ^ threadIdx.x, a1 = a0 * 3, a2 = a0 * 5, a3 = a0 * 7, b0 = a0 * 11, b1 = a0 * 13, sf = 0x38383838u;
  long long t0 = clock64();
  for (int i = 0; i < iters; ++i)
#pragma unroll
    for (int c = 0; c < Chains; ++c)
      Atom::fma(d[c][0], d[c][1], d[c][2], d[c][3], a0, a1, a2, a3, b0 + c, b1, d[c][0], d[c][1], d[c][2], d[c][3], sf, sf);
  long long t1 = clock64();
  float s = 0;
  for (int c = 0; c < Chains; ++c) s += d[c][0] + d[c][1] + d[c][2] + d[c][3];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
  if (threadIdx.x == 0) cycles[blockIdx.x] = t1 - t0;
}
int main() {
  float* out; long long* cyc; cudaMalloc(&out, 1 << 24); cudaMalloc(&cyc, 1 << 16);
  const int iters = 4096;
  auto run = [&](auto k, int chains, int warps_per_sm) {
    k<<<48, 32 * warps_per_sm>>>(1u, iters, out, cyc);
    cudaDeviceSynchronize();
    long long c; cudaMemcpy(&c, cyc, 8, cudaMemcpyDeviceToHost);
    double per = double(c) / (iters * chains);
    printf("chains/warp %d warps/SM %2d: %.1f cycles per MMA per warp-chain, SM issue every %.1f cycles\n",
           chains, warps_per_sm, double(c) / iters, per / warps_per_sm);
  };
  run(chain<1>, 1, 1); run(chain<2>, 2, 1); run(chain<4>, 4, 1); run(chain<8>, 8, 1);
  run(chain<1>, 1, 4); run(chain<1>, 1, 8); run(chain<1>, 1, 16); run(chain<4>, 4, 8);
  printf("%s\n", cudaGetErrorString(cudaGetLastError()));
}
