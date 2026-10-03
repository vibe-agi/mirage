// Fast M-row twin of the decode's cuBLAS gemvx order (prefill_gemvx.cu): the
// Compressor / Indexer projections of a prefill chunk, row i of every launch
// bit-identical to the M = 1 decode GEMV of token i (prefill contract R).
//
// y[m][n] = gemvx(W[n][0..k), x[m][0..k)) where, for the strided policy of Tx
// chains (decode twin bf16_gemv.cu == cuBLAS 13.1.1 gemvx): chain t = 0..Tx-1
// keeps acc = fma(W[n][j], x[m][j], acc) over j = t, t + Tx, ... ascending from
// +0; the Tx chain sums are added by the halving tree s[t] += s[t + w/2],
// w = Tx .. 2; y = (fma(1, s[0], +0) + +0) (FP32 out) or its BF16 RN rounding.
// Same bytes as prefill_decode_rows.cu mirage_deepseek_v4_prefill_gemvx_rows
// (Tx 16 / 32); Tx 1 and 8 are the same definition (policy coverage).
//
// Layouts: x BF16 [rows][ldx], W BF16 [outputs][ldw] (row-major; an output
// sub-range, e.g. a TP2 rank's rows, is W + o0 * ldw with y + o0), y FP32 or
// BF16 [rows][ldy] (any ldy, any alignment). Requirements (else
// cudaErrorInvalidValue): tx in {1, 8, 16, 32}; k % 64 == 0; ldx, ldw >= k and
// % 8 == 0; x and W 16-byte aligned; rows >= 1, outputs >= 1; rows * ldx and
// outputs * ldw < 2^32. Dynamic shared memory: up to 92,176 bytes per CTA (opt-in
// set by mirage_deepseek_v4_prefill_gemvx_prepare), 256 threads, one CTA per SM.
#pragma once

#include <cuda_runtime.h>

extern "C" {

// Drop-in for mirage_deepseek_v4_prefill_gemvx_rows (same arguments, same
// bytes): one projection.
cudaError_t mirage_deepseek_v4_prefill_gemvx_fast(const void* x, int ldx, const void* w, int ldw,
                                                  void* y, int ldy, int rows, int outputs, int k,
                                                  int tx, int bf16_out, cudaStream_t stream);

// Two projections of the same x and Tx (the Compressor's / Indexer's wkv +
// wgate) in one launch; each output identical to
// mirage_deepseek_v4_prefill_gemvx_fast of its own projection. outputs1 == 0
// (w1 / y1 unused) runs projection 0 alone.
cudaError_t mirage_deepseek_v4_prefill_gemvx_pair(const void* x, int ldx, int rows, int k, int tx,
                                                  int bf16_out, const void* w0, int ldw0, void* y0,
                                                  int ldy0, int outputs0, const void* w1, int ldw1,
                                                  void* y1, int ldy1, int outputs1,
                                                  cudaStream_t stream);

// Opts every kernel variant into its shared-memory plan; call once per device
// context before capturing launches (a launch does it lazily otherwise).
cudaError_t mirage_deepseek_v4_prefill_gemvx_prepare();

}  // extern "C"
