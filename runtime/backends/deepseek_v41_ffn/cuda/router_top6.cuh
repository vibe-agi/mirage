#pragma once
// DeepSeek-V4.1 learned Router selection: one block per token, one thread per
// Expert. The official Gate computes, per token,
//   scores = sqrt(softplus(logits)), indices = (scores + bias).topk(6)[1],
//   weights = scores.gather(indices), weights /= weights.sum(-1) + 1e-20,
//   weights *= 1.5;
// the ORDER of `indices` matters because the six weights are summed in that
// order. This kernel reproduces CUDA torch.topk(k = 6, sorted = True) (V1's
// derivation, runtime/experiments/deepseek_v41/official_reference/
// indexer_order.py router_order, validated on GB10 torch 2.13):
//   selection  radix keys (TopKTypeConfig<float>: -0 < +0, +-inf ordered as
//              numbers); the 6th-largest key; every key strictly greater,
//              then the keys equal to it in ascending Expert id until six;
//   order      those six, strictly greater ones first in ascending id, then
//              the equal ones in ascending id, sorted by SortUtils
//              bitonicSort<32> with GTOp<float, true> (descending, unstable;
//              26 invalid padding slots sort last): five equal values come out
//              as ids [1, 0, 2, 4, 3], not lower id first;
//   weights    score / (sum + 1e-20) * 1.5 with the six-element sum
//              ((s0 + s4) + s2) + ((s1 + s5) + s3) in that slot order (the
//              admitted kernel's warp tree);
//   scores     sqrtf(log1pf(expf(logit))) (no x > 20 branch), selection
//              score = score + bias, both written out as before.
// NaN selection scores are never selected (torch would rank a positive NaN
// above +inf; unreachable from finite inputs): a row with fewer than six
// non-NaN scores returns -1 ids and 0 weights for the missing slots and the
// route check rejects the step.
#include <cuda_runtime.h>
#include "pdl_v41.cuh"
#include <math_constants.h>

extern "C" __global__ void __launch_bounds__(384) deepseek_v41_router_top6_parallel(
    const float* logits, const float* bias, float* scores, float* selection_scores, int* route_ids,
    float* route_weights) {
  MIRAGE_V41_PDL_ENTRY();
  constexpr int experts = 384, top_k = 6;
  constexpr unsigned all = 0xffffffffU;
  const int token = static_cast<int>(blockIdx.x);
  logits += token * experts;
  scores += token * experts;
  selection_scores += token * experts;
  route_ids += token * top_k;
  route_weights += token * top_k;
  __shared__ unsigned keys[experts];
  __shared__ float values[experts];
  __shared__ int selected_ids[top_k];
  __shared__ int order_ids[top_k];
  const int expert = static_cast<int>(threadIdx.x);
  const float score = sqrtf(log1pf(expf(logits[expert])));
  const float selected = score + bias[expert];
  scores[expert] = score;
  selection_scores[expert] = selected;
  // TopKTypeConfig<float>::convert; NaN -> 0, below every non-NaN key (-inf's
  // key is 0x007fffff).
  const unsigned bits = __float_as_uint(selected);
  const bool eligible = !isnan(selected);
  const unsigned key = bits ^ ((bits >> 31) != 0U ? 0xffffffffU : 0x80000000U);
  keys[expert] = eligible ? key : 0U;
  values[expert] = score;
  if (expert < top_k) selected_ids[expert] = -1;
  __syncthreads();
  if (eligible) {
    // Rank under (key descending, Expert id ascending): the six smallest ranks
    // are torch's selected SET (strictly greater keys, then ties by id).
    int rank = 0;
#pragma unroll 16
    for (int other = 0; other < experts; ++other) {
      const unsigned other_key = keys[other];
      rank += other_key > key || (other_key == key && other < expert);
    }
    if (rank < top_k) selected_ids[rank] = expert;
  }
  __syncthreads();
  if (expert >= 32) return;
  const int lane = expert;
  // Lanes 0..n-1 hold the selected ids in rank order; kth = the smallest key.
  const int id = lane < top_k ? selected_ids[lane] : -1;
  const int n = __popc(__ballot_sync(all, id >= 0));
  const unsigned id_key = id >= 0 ? keys[id] : 0U;
  const unsigned kth = __shfl_sync(all, id_key, n > 0 ? n - 1 : 0);
  const bool greater = id >= 0 && id_key > kth;
  const unsigned greater_mask = __ballot_sync(all, greater);
  // Gathered position: strictly greater keys in ascending id, then the equal ones.
  int position = greater ? 0 : __popc(greater_mask);
#pragma unroll
  for (int j = 0; j < top_k; ++j) {
    const int other = __shfl_sync(all, id, j);
    position += j != lane && other >= 0 && id >= 0 && ((greater_mask >> j) & 1U) == (greater ? 1U : 0U) &&
                other < id;
  }
  if (id >= 0) order_ids[position] = id;
  __syncwarp();
  // Slot `lane` of SortUtils bitonicSort<32>: (selection score, id, valid);
  // the score is the key's inverse radix transform (exact).
  int sort_id = lane < n ? order_ids[lane] : -1;
  bool valid = lane < n;
  float sort_key = 0.0F;
  if (valid) {
    const unsigned k = keys[sort_id];
    sort_key = __uint_as_float((k >> 31) != 0U ? k ^ 0x80000000U : ~k);
  }
  const auto exchange = [&](int stride, bool final_merge, int size) {
    const float partner_key = __shfl_xor_sync(all, sort_key, stride);
    const int partner_id = __shfl_xor_sync(all, sort_id, stride);
    const bool partner_valid = __shfl_xor_sync(all, valid ? 1 : 0, stride) != 0;
    const bool lower = (lane & stride) == 0;
    const int position_a = lower ? lane : lane ^ stride;  // the comparator's first slot
    const int comparator = ((position_a >> 1) & ~(stride - 1)) | (position_a & (stride - 1));
    const bool direction = final_merge ? false : (comparator & (size / 2)) != 0;
    const float key_a = lower ? sort_key : partner_key, key_b = lower ? partner_key : sort_key;
    const bool valid_a = lower ? valid : partner_valid, valid_b = lower ? partner_valid : valid;
    // GTOp<float, true>: a before b when a > b; invalid slots sort last.
    const bool greater_first = (key_a > key_b && valid_a) || !valid_b;
    if (greater_first == direction) {
      sort_key = partner_key;
      sort_id = partner_id;
      valid = partner_valid;
    }
  };
#pragma unroll
  for (int size = 2; size < 32; size *= 2)
#pragma unroll
    for (int stride = size / 2; stride > 0; stride /= 2) exchange(stride, false, size);
#pragma unroll
  for (int stride = 16; stride > 0; stride /= 2) exchange(stride, true, 32);
  const int slot_id = lane < top_k && valid ? sort_id : -1;
  float total = slot_id >= 0 ? values[slot_id] : 0.0F;
  for (int offset = 16; offset > 0; offset /= 2) total += __shfl_down_sync(all, total, offset);
  total = __shfl_sync(all, total, 0);
  if (lane < top_k) {
    route_ids[lane] = slot_id;
    route_weights[lane] = slot_id >= 0 ? values[slot_id] / (total + 1e-20F) * 1.5F : 0.0F;
  }
}
