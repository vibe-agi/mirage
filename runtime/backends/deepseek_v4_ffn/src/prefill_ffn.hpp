// FFN side of V4 layers for a prefill chunk of M tokens on one TP2 rank (plain C
// ABI, the counterpart of prefill_layer.hpp's attention entry).
//
// Numerics: prefill contract R (docs/plans/deepseek-v4-0731-prefill-contract.md):
// every output row equals the serving M = 1 decode FFN of that token bit for
// bit: Router in the decode's cuBLAS M = 1 order + learned_route / hash_route,
// checked_routes, the per-row twin of the frozen B12X W4A16 M = 1 routed MoE on
// the rank's packed shard, the shared Expert's rank half on the official FP8
// kernels, bf16(routed + shared) and the BF16 sum all-reduce over the ranks.
// See docs/plans/deepseek-v4-0731-prefill-ffn.md.
#pragma once

#include "prefill_layer.hpp"  // MirageV4AllReduceBf16

#include <cuda_runtime.h>

extern "C" {

// One rank's packed routed shard of a layer (PackedTpLayer, rank-local).
struct MirageV4RoutedShardV1 {
  const void* w13;          // int32 [256][256][4096]
  const void* w13_scale;    // e8m0 [256][128][2048]
  const float* w13_global;  // fp32 [256]
  const void* w2;           // int32 [256][64][8192]
  const void* w2_scale;     // e8m0 [256][32][4096]
  const float* w2_global;   // fp32 [256]
};

// The TP2 shared node's operands with both rank planes (the rank offsets are
// applied here as shared_plugin.cpp does):
//   w3 != null: w1/w3 fp8 [2][1024][4096], s1/s3 ue8m0 [2][8][32];
//   w3 == null: w1 = rank-major [w1_r; w3_r] fp8 [2][2048][4096], s1 [2][16][32];
//   w2 fp8 [2][4096][1024], s2 ue8m0 [2][32][8].
struct MirageV4SharedHalfV1 {
  const void* w1;
  const void* s1;
  const void* w3;
  const void* s3;
  const void* w2;
  const void* s2;
  int rank;  // 0 or 1
};

// Bytes of the FFN workspace for up to `rows` rows (every entry below; 256-byte
// aligned base). 0 when rows is out of range (1 .. 65536).
unsigned long long mirage_deepseek_v4_prefill_ffn_workspace(int rows);
// Opts the kernels into their shared-memory plans; call once outside capture.
cudaError_t mirage_deepseek_v4_prefill_ffn_prepare();

// ---- One layer's FFN for M rows ------------------------------------------------
struct MirageV4PrefillFfnV1 {
  int rows;               // M (>= 1)
  const void* ffn_input;  // bf16 [M][4096] (the attention side's ffn_input)
  const void* ffn_fp8;    // fp8 [M][4096] = act_quant(ffn_input), or null (computed here)
  const void* ffn_scale;  // ue8m0 [M][32], or null
  const long long* tokens;  // int64 [M] token ids; required on hash layers
  void* y;  // bf16 [M][4096] output: the all-reduced FFN branch
  const float* router_weight;  // fp32 [256][4096]
  const float* router_bias;    // fp32 [256] (learned layers) or null
  const long long* tid2eid;    // int64 [129280][6] (hash layers) or null
  MirageV4RoutedShardV1 routed;
  MirageV4SharedHalfV1 shared;
  unsigned* status;  // device word; bit 0 = a route failed checked_routes (as decode)
  void* workspace;   // mirage_deepseek_v4_prefill_ffn_workspace(rows) bytes
  unsigned long long workspace_bytes;
  // TP2 BF16 sum all-reduce of y in place (count = M * 4096). Null (tests, one
  // rank alone): y is this rank's local partial bf16(routed_r + shared_r).
  MirageV4AllReduceBf16 all_reduce_bf16;
  void* tp_opaque;
};
// Stream-ordered and graph-capturable (no host synchronisation).
cudaError_t mirage_deepseek_v4_prefill_ffn(const MirageV4PrefillFfnV1* args,
                                           cudaStream_t stream);

// ---- Row entries of the Plugins' chunked-prefill seams (PrefillChunkV1) ---------
// Each replaces a per-row loop of the M = 1 decode kernels with the M-row twins;
// every row equals the loop's result for that row. `workspace` holds
// mirage_deepseek_v4_prefill_ffn_workspace(rows) bytes.

// The Router node: ids/weights [rows][6] exactly as learned_route (bias) or
// hash_route (tid2eid; traps on invalid input like the decode) write them.
cudaError_t mirage_deepseek_v4_prefill_router_rows(const float* router_weight,
                                                   const float* router_bias,
                                                   const long long* tid2eid,
                                                   const void* ffn_input,
                                                   const long long* tokens, int rows, int* ids,
                                                   float* weights, void* workspace,
                                                   unsigned long long workspace_bytes,
                                                   cudaStream_t stream);
// The routed node with device routes (launch_tp_shard): checked_routes against
// *status, the B12X W4A16 M = 1 twin and the Top-K sum into `partial` rows (BF16,
// or FP32 widened when fp32_partial); with `shared` non-null (BF16 only) the rows
// are bf16(sum + shared).
cudaError_t mirage_deepseek_v4_prefill_routed_rows(const MirageV4RoutedShardV1* shard,
                                                   const void* ffn_input, const int* ids,
                                                   const float* weights, int rows,
                                                   unsigned* status, const void* shared,
                                                   void* partial, int fp32_partial,
                                                   void* workspace,
                                                   unsigned long long workspace_bytes,
                                                   cudaStream_t stream);
// The shared node's TP2 half (launch_shared without its reduction): out [rows][4096].
cudaError_t mirage_deepseek_v4_prefill_shared_rows(const MirageV4SharedHalfV1* half,
                                                   const void* ffn_input, const void* ffn_fp8,
                                                   const void* ffn_scale, int rows, void* out,
                                                   void* workspace,
                                                   unsigned long long workspace_bytes,
                                                   cudaStream_t stream);
// The BF16 combine node (ffn_add_shared_bf16): out = bf16(routed + shared) per row.
cudaError_t mirage_deepseek_v4_prefill_combine_rows(const void* routed, const void* shared,
                                                    int rows, void* out, cudaStream_t stream);
}
