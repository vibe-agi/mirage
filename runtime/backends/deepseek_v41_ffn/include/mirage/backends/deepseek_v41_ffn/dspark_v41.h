/* Device kernels of the DeepSeek-V4.1-Flash-1017 DSpark drafter that the target's decode
 * kernels do not provide (module M3b; cuda/dspark_v41.cu). The drafter's window update
 * writes E rows at E consecutive positions and its block attends from 5 rows at 5
 * consecutive positions, so RoPE needs one position per row, the attention list is built
 * from the ring's slot -> position map and the window rows are scattered into ring slots.
 * Contracts: src/mirage/adapters/deepseek_v41_dspark_plan.py (kernel_contracts) and
 * docs/plans/deepseek-v41-dspark-drafter.md section 1-2. Every entry is asynchronous on
 * `stream`, capture-safe and allocation-free; the kernels start with MIRAGE_V41_PDL_ENTRY
 * and are launched as programmatic dependent launches (cuda/pdl_v41.cuh).
 */
#ifndef MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_DSPARK_V41_H_
#define MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_DSPARK_V41_H_

#include <cuda_runtime_api.h>

/* The drafter's geometry (config.json: window_size, dspark_block_size, head_dim). */
#define MIRAGE_V41_DSPARK_WINDOW 128
#define MIRAGE_V41_DSPARK_BLOCK 5
#define MIRAGE_V41_DSPARK_HEAD_DIM 512

#ifdef __cplusplus
extern "C" {
#endif

/* The window layers' RoPE (glue deepseek_v41_base_rope: base 10,000, no YaRN, dims
 * 448..511 of every 512-wide head, the same float ops) over `rows` rows of `heads` heads:
 * head h of row r lives at values + r * row_stride + h * 512 (BF16 elements) and row r is
 * rotated at position position0 + r (inverse != 0: conjugate rotation). In place.
 * 1 <= rows <= 65,536, 1 <= heads <= 64, position0 >= 0, position0 + rows < 2^31. */
cudaError_t mirage_v41_dspark_rope_rows(void* values, long long row_stride, int heads,
                                        long long position0, int rows, int inverse,
                                        cudaStream_t stream);

/* The official get_dspark_topk_idxs list at anchor P (the last appended position) with
 * the reference's -1 for ring slots whose entry is not position q_s + 1 for the unique
 * q_s in (P - 128, P] with q_s mod 128 == s: entries j < min(128, P + 1) are slot j or -1,
 * then 128 + i for the block rows i < block_rows. The list has
 * mirage_v41_dspark_window_list_length(P, block_rows) int32 entries, replicated for
 * `queries` query rows at list + q * length (the sparse-attention twin's [queries][topk]).
 * slot_position: int64 [128] (0 = empty). */
int mirage_v41_dspark_window_list_length(long long anchor, int block_rows);
cudaError_t mirage_v41_dspark_window_list(const long long* slot_position, long long anchor,
                                          int block_rows, int queries, int* list,
                                          cudaStream_t stream);

/* rows_bf16 [rows][512] -> ring_bf16 [128][512] at slot (position0 + r) mod 128 for every
 * row r, and (when slot_position is not null) slot_position[slot] = position0 + r + 1.
 * 1 <= rows <= 128 (so the slots are distinct), position0 >= 0. */
cudaError_t mirage_v41_dspark_window_scatter(const void* rows_bf16, int rows, long long position0,
                                             void* ring_bf16, long long* slot_position,
                                             cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_DSPARK_V41_H_
