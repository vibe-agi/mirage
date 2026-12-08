// GLM-5.3-Flash 2-way joint verify (roadmap #3 phase 1, concurrency design §1.5): the per-step plan kernel.
#pragma once
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

// The joint step's rows from the two slots' verify blocks (bank b = rows [b * width, (b + 1) * width)):
//   jtok[b * width + i] = state_b[8 + i]                  (the bank's anchor and drafts, as its solo verify reads them)
//   mask[b * width + i] = i < clamp(*vlimit_b, 1, width)  (vlimit_b nullable: every row; the drafter's cutoff)
//   *jrows = width + clamp(*vlimit_1, 1, width)           (the rows up to bank 1's last live one: the TP gather's)
// One launch of 2 * width threads (width <= 16).
cudaError_t mirage_glm53_joint_plan2(const int* state0, const int* state1, const int* vlimit0, const int* vlimit1,
                                     int width, int* jtok, int* mask, int* jrows, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
