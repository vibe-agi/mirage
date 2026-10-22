/* DSpark target export of the V4.1 decode and prefill (module M6,
 * docs/plans/deepseek-v41-dspark-drafter.md §1; cuda/main_hidden_v41.cu).
 *
 * The official target forward keeps, for each DSpark target layer L in
 * dspark_target_layer_ids = (37, 38, 39), `h.mean(dim=2)` of the hc stream h
 * ([rows, 4, 5120] BF16) at layer L's attention input, and hands the drafter
 * main_hidden = cat(...) ([rows, 15360] BF16). torch's BF16 mean on CUDA
 * accumulates in FP32 from the identity 0, in index order over the four
 * copies (one thread per output element, the reduced dim is not the fastest
 * one), multiplies by the exact factor 1/4 and rounds to BF16 once
 * (round-to-nearest-even):
 *   out[r][c] = bf16_rn(((((0 + a0) + a1) + a2) + a3) * 0.25f),  a_i = float(h[r][i][c]).
 * Here `third` selects which 5120-column third of main_hidden the layer fills
 * (0 for layer 37, 1 for 38, 2 for 39).
 *
 * Both callers hold the four copies of a row contiguous ([4][5120] BF16): the
 * decode's activation.layer.{L-1}.output buffers and the prefill's chunk hc
 * rows (ChunkLayout::hc, row_bytes apart). Asynchronous on `stream`,
 * capture-safe, allocation-free. rows 0 is a no-op whatever the pointers.
 */
#ifndef MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_MAIN_HIDDEN_V41_H_
#define MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_MAIN_HIDDEN_V41_H_

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Columns of one target layer's mean and of the whole main_hidden row. */
#define MIRAGE_V41_MAIN_HIDDEN_THIRD 5120
#define MIRAGE_V41_MAIN_HIDDEN_THIRDS 3
#define MIRAGE_V41_MAIN_HIDDEN_WIDTH (MIRAGE_V41_MAIN_HIDDEN_THIRD * MIRAGE_V41_MAIN_HIDDEN_THIRDS)

/* For row r in [0, rows): out + r * out_row_stride_bytes, columns
 * [third * 5120, +5120) <- mean over the 4 copies of the hc row at
 * hc + r * hc_row_stride_bytes. Strides are in bytes, both >= the row's own
 * bytes (40960 for hc, 30720 for out) and multiples of 2; hc and out must not
 * overlap. Invalid arguments: cudaErrorInvalidValue before any launch. */
cudaError_t mirage_v41_main_hidden_mean(const void* hc, long long hc_row_stride_bytes, int rows,
                                        void* out, long long out_row_stride_bytes, int third,
                                        cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  /* MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_MAIN_HIDDEN_V41_H_ */
