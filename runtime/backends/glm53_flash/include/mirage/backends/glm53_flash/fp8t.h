// ModelOpt per-tensor FP8 linears for RED-SNOW-5.3-FLASH-FP8 (cuda/fp8t.cu has the numeric contract).
#pragma once

#include <cuda_runtime.h>

extern "C" {
// y = x . bf16_rn(w8 * s)^T; s = row_scale[n] when row_scale != nullptr, else `scale`. rows <= 16, K % 64 == 0.
cudaError_t mirage_glm53_w8a16_gemv(const void* x, long long ldx, int rows, int k, const void* w,
                                    const float* row_scale, float scale, int n, void* y, long long ldy, int out_f32,
                                    cudaStream_t stream);
// Concurrent-stream-safe variant (Decode #1 draft_ctx overlap): forces splits = 1 so it never touches gemv.cu's
// global split-K workspace/counters while target GEMVs execute concurrently on the main stream.
cudaError_t mirage_glm53_w8a16_gemv_nosplit(const void* x, long long ldx, int rows, int k, const void* w,
                                            const float* row_scale, float scale, int n, void* y, long long ldy,
                                            int out_f32, cudaStream_t stream);
// q = e4m3_rn_satfinite(x * (1 / input_scale)) (the ModelOpt static activation quantization).
cudaError_t mirage_glm53_act_quant_static(const void* x, long long ldx, int rows, int k, float input_scale, void* q,
                                          long long ldq, cudaStream_t stream);
// y = (q . w8^T) * (input_scale * weight_scale). rows <= 16, K % 128 == 0, ldq % 16 == 0.
cudaError_t mirage_glm53_w8a8_gemv(const void* qa, long long ldq, int rows, int k, const void* w, float input_scale,
                                   float weight_scale, int n, void* y, long long ldy, int out_f32,
                                   cudaStream_t stream);
// Multi-row MoE (fp8t.cu). moe_prep: the union of idx[rows][top_k] (ascending) + the shared slot (with_shared)
// -> slot_expert[129] (-1 = shared), slot_w[129][16] (row weights, 0 = not routed), nslots (device int).
cudaError_t mirage_glm53_moe_prep(const int* idx, const float* wt, int rows, int top_k, int experts, int with_shared,
                                  int* slot_expert, float* slot_w, int* nslots, cudaStream_t stream);
// The multi-row MoE kernels' gate / up stage (fp8t.cu moe_rows and fp4moe.cu moe_rows_fp4): staged (1, the default,
// unless MIRAGE_GLM53_MOE_SMEM=0) quantizes / converts each 256-value block of the activations once per CTA into shared
// memory, unstaged (0) once per warp; the bytes out are the same. The setter (tests) overrides the environment.
void mirage_glm53_moe_set_staged(int on);
int mirage_glm53_moe_staged();
// out[rows][hidden] FP32 = sum over the slots < *nslots. scales [6][experts] (+ 2 collapsed maxima at [6 * experts]
// when collapse != 0); shared_scales 6 floats; hq_scratch max_slots * 16 * inter bytes.
cudaError_t mirage_glm53_moe_rows(const void* x, int rows, int max_slots, const int* slot_expert, const float* slot_w,
                                  const int* nslots, const void* gate_up, const void* down, const float* scales,
                                  int experts, int inter, int hidden, const void* shared_gate_up,
                                  const void* shared_down, const float* shared_scales, int collapse, float limit,
                                  void* hq_scratch, float* out, cudaStream_t stream);

// Phase B fused producer+RDMA-stage variants (cuda_core/sm121_ptx.cuh): write FP32 output directly to BOTH `y`/`out`
// (own rank partial) AND RdmaFabric `send_ring[slot]` (for active rows) and ring `doorbell` on the last tile,
// eliminating the standalone `k_fabric_stage_gather` launch & DRAM roundtrip while staying 100% bit-exact.
cudaError_t mirage_glm53_w8a16_gemv_rdma_stage(
    const void* x, long long ldx, int rows, int k, const void* w, const float* row_scale, float scale, int n, void* y,
    long long ldy, char* send_ring, unsigned long long* sizes, unsigned long long* doorbell,
    const unsigned long long* sent, unsigned long long* seq, const unsigned long long* abort_word, unsigned* staged,
    unsigned slots, unsigned long long max_bytes, const int* active, cudaStream_t stream);

cudaError_t mirage_glm53_moe_rows_rdma_stage(
    const void* x, int rows, int max_slots, const int* slot_expert, const float* slot_w, const int* nslots,
    const void* gate_up, const void* down, const float* scales, int experts, int inter, int hidden,
    const void* shared_gate_up, const void* shared_down, const float* shared_scales, int collapse, float limit,
    void* hq_scratch, float* out, char* send_ring, unsigned long long* sizes, unsigned long long* doorbell,
    const unsigned long long* sent, unsigned long long* seq, const unsigned long long* abort_word, unsigned* staged,
    unsigned slots, unsigned long long max_bytes, const int* active, cudaStream_t stream);

// Decode #2: 2-bank joint fused producer+RDMA-stage variants (matching RdmaFabric::gather_rows2 & mhc_post_rdma).
// When rows1 != nullptr (and active != nullptr), packs bank-0 rows [0, *active) and bank-1 rows [row1_at, row1_at + *rows1)
// contiguously into send_ring[slot]; when rows1 == nullptr, matches single-range active prefix staging.
cudaError_t mirage_glm53_w8a16_gemv_rdma_stage2(
    const void* x, long long ldx, int rows, int k, const void* w, const float* row_scale, float scale, int n, void* y,
    long long ldy, char* send_ring, unsigned long long* sizes, unsigned long long* doorbell,
    const unsigned long long* sent, unsigned long long* seq, const unsigned long long* abort_word, unsigned* staged,
    unsigned slots, unsigned long long max_bytes, const int* active, const int* rows1, int row1_at,
    cudaStream_t stream);

cudaError_t mirage_glm53_moe_rows_rdma_stage2(
    const void* x, int rows, int max_slots, const int* slot_expert, const float* slot_w, const int* nslots,
    const void* gate_up, const void* down, const float* scales, int experts, int inter, int hidden,
    const void* shared_gate_up, const void* shared_down, const float* shared_scales, int collapse, float limit,
    void* hq_scratch, float* out, char* send_ring, unsigned long long* sizes, unsigned long long* doorbell,
    const unsigned long long* sent, unsigned long long* seq, const unsigned long long* abort_word, unsigned* staged,
    unsigned slots, unsigned long long max_bytes, const int* active, const int* rows1, int row1_at,
    cudaStream_t stream);
}
