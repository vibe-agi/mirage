// DeepSeek-V4.1 prefill, Engram (layers 1 and 14): M-row twin of the C1 decode
// Engram node (module V9; design docs/plans/deepseek-v41-agent-design.md §3.4,
// §3.7 contract R). Row r of an M-row call equals, bit for bit, the C1 decode
// step of that row: the same admitted kernels in the same order, with row-
// invariant launch geometry:
//   rows:  glue deepseek_v41_engram_dequantize_rows (grid 24 x rows)
//   (caller) TP2 BF16 all-reduce of [rows][6144]: value + (+0), official
//            ParallelEngramEmbedding semantics (-0 -> +0); rank 1 writes +0
//   gate:  engram act_quant (1x32, UE8M0) -> engram wkv FP8 GEMM (admitted
//          cubin, grid 200 x ceil(rows / 32); up to 8 rows its few-row twin,
//          the same per-element chain: MIRAGE_V41_SPAN_ENGRAM_GEMV=0 keeps the
//          cubin) -> glue deepseek_v41_engram_gate
//          at the C1 geometry (128 threads per (row, copy)), hc updated in place.
// Gated by tests/prefill_engram_gate.cu against the C1 sequence (M=1 FP8 twin
// and admitted cubin) at M in {1, 17, 256, 4096} on real rows of both tables.
//
// Per span (V8 ModelPort::engram, rank 0): EngramRowService::fill into pinned
// staging -> H2D into device staging -> mirage_v41_prefill_engram_rows ->
// all-reduce -> mirage_v41_prefill_engram_gate. Rank 1: memset +0 ->
// all-reduce -> gate. Synchronize before refilling the host staging.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

extern "C" {

// Loaded modules (admitted glue, engram act_quant and engram wkv cubins) for
// the CUDA context current at creation. Create once at activation; the
// launches allocate nothing. On failure returns nullptr and sets *reason.
typedef struct MirageV41PrefillEngram MirageV41PrefillEngram;
MirageV41PrefillEngram* mirage_v41_prefill_engram_create(const char** reason);
void mirage_v41_prefill_engram_destroy(MirageV41PrefillEngram* engram);

// Dequantizes rank 0's raw rows: weight e4m3 [rows][24][256] and scale ue8m0
// [rows][24][8] (device-accessible) -> out bf16 [rows][24][256] (= [rows][6144]).
cudaError_t mirage_v41_prefill_engram_rows(const MirageV41PrefillEngram* engram, const void* weight,
                                           const void* scale, int rows, void* out,
                                           cudaStream_t stream);

typedef struct MirageV41PrefillEngramV1 {
  int rows;                // M >= 1
  const void* table_rows;  // bf16 [rows][6144], after the all-reduce
  void* hc;                // bf16 [rows][4][5120]: layer input in, Engram output out (in place)
  const void* wkv;         // e4m3 [25600][6144]  resident.layers.L.engram.wkv.weight
  const void* wkv_scale;   // ue8m0 [800][192]    resident.layers.L.engram.wkv.scale
  const void* q_weight;    // bf16 [4][5120]
  const void* k_weight;    // bf16 [4][5120]
  void* workspace;         // >= mirage_v41_prefill_engram_workspace(rows) bytes, 256-B aligned
  unsigned long long workspace_bytes;
} MirageV41PrefillEngramV1;

// Workspace of a call with <= max_rows rows: e4m3 [rows][6144], ue8m0
// [rows][192], bf16 kv [rows][25600], fp32 gates [rows][4], each 256-B aligned
// (235,732,992 B at 4,096 rows).
unsigned long long mirage_v41_prefill_engram_workspace(int max_rows);
cudaError_t mirage_v41_prefill_engram_gate(const MirageV41PrefillEngram* engram,
                                           const MirageV41PrefillEngramV1* args,
                                           cudaStream_t stream);

// V3 (verify spans, rows <= 8, world >= 2): the gate with the wkv GEMM split
// by output columns over the TP ranks; per element the same chain as
// mirage_v41_prefill_engram_gate (the few-row twin, a column's chain does not
// depend on the other columns), so kv, gates and hc are bit-identical:
//   wkv_part(rank, world)   act_quant + this rank's kv columns
//                           [rank * 25600 / world, +25600 / world) into the
//                           parts staging (mirage_v41_prefill_engram_parts)
//   (caller) rank-ordered in-place all-gather of the staging, part bytes
//            rows * (25600 / world) * 2 (a copy, no arithmetic)
//   gate_parts(world)       the parts -> kv [rows][25600], then the gate.
// The workspace needs mirage_v41_prefill_engram_workspace(rows) +
// rows * 51,200 bytes. cudaErrorInvalidValue = not admitted, nothing launched
// (MIRAGE_V41_SPAN_ENGRAM_SPLIT=0, the twin switched off, > 8 rows, a world not
// dividing 800, a short workspace): the caller runs the replicated gate.
cudaError_t mirage_v41_prefill_engram_wkv_part(const MirageV41PrefillEngram* engram,
                                               const MirageV41PrefillEngramV1* args, int rank, int world,
                                               cudaStream_t stream);
cudaError_t mirage_v41_prefill_engram_gate_parts(const MirageV41PrefillEngram* engram,
                                                 const MirageV41PrefillEngramV1* args, int world,
                                                 cudaStream_t stream);
// The parts staging of a call with `rows` rows inside its workspace.
void* mirage_v41_prefill_engram_parts(void* workspace, int rows);

// Diagnostics: where a call with `rows` rows left kv (bf16 [rows][25600]) and
// the gates (fp32 [rows][4]) in its workspace.
void mirage_v41_prefill_engram_views(void* workspace, int rows, void** kv, float** gates);

}  // extern "C"
