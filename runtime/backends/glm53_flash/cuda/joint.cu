// GLM-5.3-Flash 2-way joint verify (roadmap #3 phase 1): joint_plan2, the plan of one joint step (joint.h).
#include "mirage/backends/glm53_flash/joint.h"

#include "mirage/backends/glm53_flash/pdl.cuh"

namespace {

__device__ __forceinline__ int live_rows(const int* vlimit, int width) {
  return vlimit ? min(width, max(1, *vlimit)) : width;
}

__global__ void joint_plan2(const int* __restrict__ state0, const int* __restrict__ state1,
                            const int* __restrict__ vlimit0, const int* __restrict__ vlimit1, int width,
                            int* __restrict__ jtok, int* __restrict__ mask, int* __restrict__ jrows) {
  glm53_pdl::wait();
  const int t = threadIdx.x;
  if (t >= 2 * width) return;
  const int b = t / width, i = t % width;
  const int* st = b == 0 ? state0 : state1;
  jtok[t] = st[8 + i];
  mask[t] = i < live_rows(b == 0 ? vlimit0 : vlimit1, width) ? 1 : 0;
  if (t == 0) *jrows = width + live_rows(vlimit1, width);
}

}  // namespace

extern "C" cudaError_t mirage_glm53_joint_plan2(const int* state0, const int* state1, const int* vlimit0,
                                                const int* vlimit1, int width, int* jtok, int* mask, int* jrows,
                                                cudaStream_t stream) {
  if (!state0 || !state1 || !jtok || !mask || !jrows || width <= 0 || width > 16) return cudaErrorInvalidValue;
  glm53_pdl::launch(joint_plan2, 1, 32, 0, stream, state0, state1, vlimit0, vlimit1, width, jtok, mask, jrows);
  return cudaGetLastError();
}
