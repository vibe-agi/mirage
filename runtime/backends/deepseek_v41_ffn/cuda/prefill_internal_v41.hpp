// Internal interface of the V4.1 prefill objects (prefill_*_v41.cu): the loaded
// admitted modules and the M-row launchers the layer entry composes. Every
// launcher reproduces, row by row, the named C1 decode kernel or cuBLAS call.
#pragma once

#include "pdl_launch_v41.hpp"
#include "prefill_v41.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>

struct MirageV41Prefill {
  CUcontext context{};
  CUmodule glue{}, mhc{}, quant_hidden{}, quant_q_lora{}, quant_o_lora{}, quant_kv{};
  CUmodule quant_compressed{}, quant_index{}, q_a{}, q_b{}, kv{}, wo_b{}, index_q{}, csa2{};
  // glue.cu (admitted glue cubin): per-token kernels launched with M rows.
  CUfunction hc_pre{}, rmsnorm{};
  // TileLang cubins (row-invariant: row i of an M-row launch == the M = 1 launch).
  CUfunction mhc_split{};                      // hc_split_sinkhorn_kernel__kernel
  CUfunction act_hidden{}, act_q_lora{}, act_o_lora{}, act_kv_inplace{};  // act_quant_kernel__kernel
  CUfunction fp4_compressed{}, fp4_index{};    // fp4_quant_kernel__kernel (in place)
  CUfunction gemm_q_a{}, gemm_q_b{}, gemm_kv{}, gemm_wo_b{}, gemm_index_q{};  // fp8_gemm_kernel__kernel
  CUfunction sparse{};                         // sparse_attn_kernel__kernel (CSA2)
};

namespace mirage_v41_prefill {

// ---- admitted cubins at M rows -------------------------------------------
// act_quant (1 x 32 blocks, UE8M0) of `rows` rows of groups * 32 columns.
cudaError_t act_quant(CUfunction function, const void* input, void* output, void* scale, int groups, int rows,
                      cudaStream_t stream);
// fp8_gemm_kernel__kernel: C[rows][tiles * 128] (bf16) = A[rows][K] x B^T.
cudaError_t fp8_gemm(CUfunction function, const void* a, const void* b, void* c, const void* a_scale,
                     const void* b_scale, int tiles, int rows, cudaStream_t stream);
// M-row twin of the fp8_gemm_kernel__kernel cubins (prefill_fp8_gemm_v41.cu):
// C[r][n] = the cubin's per-element chain; column n goes to chunk n / split at
// c + chunk * split_stride + r * ldc + n % split (split = n: plain [rows][ldc]).
// scratch: fp8_gemm_scratch_bytes(rows, k) (transposed activation scales).
std::size_t fp8_gemm_scratch_bytes(int rows, int k);
cudaError_t fp8_gemm_rows(const void* a, const void* a_scale, const void* b, const void* b_scale, void* c,
                          long long ldc, int split, long long split_stride, int rows, int n, int k, void* scratch,
                          cudaStream_t stream);
// Verify-span rows (1 <= rows <= 8; A1b: up to 16 for q_b / index_q / TP4 wo_b,
// MIRAGE_V41_PREFILL_ROWS16) of the attention shapes and the Engram wkv (prefill_gemv_rows_v41.cu):
// the decode's M = 1 twin (fp8_gemv_m1) with the rows in the MMA row slots, same
// layout contract as fp8_gemm_rows. cudaErrorInvalidValue (nothing launched) for
// another shape / alignment or with MIRAGE_V41_PREFILL_GEMV_ROWS=0.
// A1d: TP4 column split of the span's replicated q_a / kv projections. Rank r
// computes wq_a output columns [320 r, +320) and wkv columns [128 r, +128) of
// rows [0, rows) (each column's chain is fp8_gemv_rows's, i.e. the decode's)
// into its slot of `staging` ([4][qkv_split_slot_bytes(rows)]: q [rows][320]
// then kv [rows][128], BF16); after the rank-ordered all-gather of the slots,
// qkv_split_unpack writes q_a [rows][1280] and kv rows [rows][ld_kv] (bytes only).
inline constexpr int kQaSlice = 320, kKvSlice = 128;
std::size_t qkv_split_slot_bytes(int rows);
cudaError_t qkv_split_rows(const void* a, const void* a_scale, const void* wq_a, const void* wq_a_scale,
                           const void* wkv, const void* wkv_scale, int rank, int rows, void* staging,
                           cudaStream_t stream);
cudaError_t qkv_split_unpack(const void* staging, int rows, void* q_a, void* kv, long long ld_kv,
                             cudaStream_t stream);
// A1c contract: b / b_scale are constant weights (never written by a kernel
// earlier in the stream): their first slots are read before the PDL wait
// (MIRAGE_V41_PREFILL_GEMV_EARLY=0: after it).
cudaError_t fp8_gemv_rows(const void* a, const void* a_scale, const void* b, const void* b_scale, void* c,
                          long long ldc, int split, long long split_stride, int rows, int n, int k,
                          cudaStream_t stream);
// V3: the Engram kv column parts of `world` ranks, bf16 [world][rows][25600 / world]
// (rank-ordered all-gather staging), into kv bf16 [rows][25600] (a copy).
cudaError_t engram_kv_parts(const void* staging, int rows, int world, void* kv, cudaStream_t stream);
// glue deepseek_v41_hc_pre over rows: out[r] = bf16(sum_c fmul(pre[r][c], x[r][c])).
cudaError_t hc_pre(const MirageV41Prefill& k, const void* hc, const float* pre, void* out, int rows,
                   cudaStream_t stream);
// glue deepseek_v41_rmsnorm (512 threads, eps 1e-20) over rows of `elements`.
cudaError_t rmsnorm(const MirageV41Prefill& k, const void* in, const void* weight, void* out, int elements,
                    int rows, cudaStream_t stream);

// ---- mHC (prefill_mhc_v41.cu) ----------------------------------------------
// Scratch floats for `rows` rows of the mixes launchers.
std::size_t mhc_scratch_floats(int rows);
// pre/post/comb of the decode's launch_mhc for rows of hc (bf16 [rows][4][5120]):
// cuBLAS dot/reduce_1Block twin, scale_mhc twin, admitted Sinkhorn cubin.
cudaError_t mhc_mixes(const MirageV41Prefill& k, const void* hc, const float* fn, const float* scale,
                      const float* base, float* scratch, float* pre, float* post, float* comb, int rows,
                      cudaStream_t stream);
// P2: glue hc_pre then rmsnorm (5120 elements) of rows of hc (bf16 [rows][4][5120],
// pre fp32 [rows][4], weight bf16 [5120]) into out (bf16 [rows][5120]) in one
// pass, bit for bit the two glue kernels; out must not overlap hc.
cudaError_t hc_pre_norm(const void* hc, const float* pre, const void* weight, void* out, int rows,
                        cudaStream_t stream);
// P2 pieces of mhc_mixes' fused path (MIRAGE_V41_PREFILL_MHC_FUSED, default
// on), so a caller can run the one-read mixes of rows [row0, row0 + count) of
// a span right after it writes or reads those rows (L2), then finish once:
// mhc_mix_part's hc is the span's row 0 (as mhc_mixes' hc), scratch the
// span's mhc_scratch_floats(rows); mhc_mix_finish = reduce x scale + Sinkhorn
// of all rows. mhc_mixes(rows) == mhc_mix_part(0, rows) + mhc_mix_finish.
bool mhc_fused_enabled();
cudaError_t mhc_mix_part(const void* hc, const float* fn, float* scratch, int rows, int row0, int count,
                         cudaStream_t stream);
cudaError_t mhc_mix_finish(const MirageV41Prefill& k, const float* scale, const float* base, float* scratch,
                           float* pre, float* post, float* comb, int rows, cudaStream_t stream);
cudaError_t mhc_split(const MirageV41Prefill& k, const float* scale, const float* base, const float* mixes,
                      float* pre, float* post, float* comb, int rows, cudaStream_t stream);
// glue hc_post, in place on hc (one thread per column holds the 4 copies).
cudaError_t hc_post_inplace(const void* branch, void* hc, const float* post, const float* comb, int rows,
                            cudaStream_t stream);

// ---- cuBLAS gemvx twins (prefill_gemvx_v41.cu) ------------------------------
// y[r][o] = the M = 1 cublasGemmEx(T, N, outputs, 1, k) of row r with the
// gemvx chain order: Tx chains t (k = t, t + Tx, .. ascending, fma(w, x, acc)
// from +0), halving tree over the Tx sums, y = fma(1, s, 0) + 0 (fp32 out or
// rounded to bf16). x bf16 [rows][ldx]; w bf16 or fp32 [outputs][k]; y [rows][ldy].
cudaError_t gemvx(const void* x, int ldx, const void* w, bool w_fp32, void* y, int ldy, bool y_bf16,
                  int rows, int outputs, int k, int tx, cudaStream_t stream);
// gemvx Tx 32 (bf16 out) on E4M3 W [outputs][k] with UE8M0 scales of 32 x 32
// blocks (scale of row r, k-block b at scale[(r / 32) * scale_ld + b]): every
// FMA sees float(BF16_RN(float(q) * 2^(e - 127))), the BF16 fold's value, so the
// result equals gemvx on the folded BF16 W bit for bit (W is read once, as E4M3).
// K1 (read per call): MIRAGE_V41_WO_A_TILE=2 runs gemvx_fp8 on tile 2 and
// MIRAGE_V41_COMPRESSOR_TILE=2 runs gemvx's fp32-W Tx 32 shape (the ratio-2
// compressor) on tile 2: the same chains, tree and operand values, another
// staging schedule (prefill_gemvx_v41.cu); unset = today's kernels.
cudaError_t gemvx_fp8(const void* x, int ldx, const void* w, const void* scale, int scale_ld, void* y, int ldy,
                      int rows, int outputs, int k, cudaStream_t stream);
// M10-3: gemvx of 1..8 rows (A1b: 16) (the verify span's compressor) on one or two W
// [outputs][k] that share x: (Tx 32, fp32 W, fp32 y) or (Tx 16, bf16 W, bf16
// y); the same chains and tree as gemvx (bits equal), a weight-streaming
// schedule of 4 / 8 outputs per CTA with the rows' x staged per chunk.
// w1 / y1 null: one matrix. cudaErrorInvalidValue (nothing launched) for
// another shape / alignment or with MIRAGE_V41_PREFILL_GEMVX_ROWS=0.
// L1: also (Tx 32, bf16 W, bf16 y), the Indexer weights_proj; split > 0 writes
// output o of row t at y0 + (o / split) * split_stride + t * ldy + o % split
// (split 0: y0 + t * ldy + o).
cudaError_t gemvx_rows(const void* x, int ldx, const void* w0, const void* w1, bool w_fp32, void* y0, void* y1,
                       int ldy, bool y_bf16, int rows, int outputs, int k, int tx, cudaStream_t stream,
                       int split = 0, long long split_stride = 0);
// The index wk kernel (Tx 32 chains of V = 16 contiguous elements, K = 512), bf16 out.
cudaError_t gemvx_v16(const void* x, int ldx, const void* w, void* y, int ldy, int rows, int outputs, int k,
                      cudaStream_t stream);

// ---- RoPE and small per-row twins (prefill_attention_v41.cu) ---------------
// glue deepseek_v41_rope / base_rope on dims 448..511 of `heads` heads of 512;
// row r at position p0 + r * step (table: fp32 [positions][32][2]; null: the
// base-10000 angle of the window layers). Head h of row r lives at
// base + (h / 16) * chunk + r * ld + (h % 16) * 512 for in and out. in == out
// (same strides) rotates in place; otherwise all 512 dims are copied.
cudaError_t rope_rows(const void* in, long long ld_in, long long chunk_in, void* out, long long ld_out,
                      long long chunk_out, int heads, const float* table, int p0, int step, int rows, bool inverse,
                      cudaStream_t stream);
// glue deepseek_v41_index_rope on dims 64..127 of `heads` heads of 128, row r at
// position p0 + (r % period) * step at values + (r / period) * period_stride +
// (r % period) * heads * 128 (period 0: rows; period_stride 0: period * heads *
// 128, contiguous; L1 rotates the TP4 index shares, share stride period_stride).
cudaError_t index_rope_rows(void* values, int heads, const float* table, int p0, int step, int rows,
                            cudaStream_t stream, int period = 0, long long period_stride = 0);

// ---- compressor (prefill_compressor_v41.cu) -----------------------------------
struct CompressorArgs {
  int ratio;             // 1 or 2
  int p0, rows;          // rows p0 .. p0 + rows - 1 (all of them get compressed KV)
  const void* x;         // bf16 [rows][5120] attention-norm output
  const void* wkv;       // ratio 2: fp32 [512][5120]; ratio 1: bf16 [512][5120]
  const void* wgate;     // ratio 2: fp32 [512][5120]
  const void* norm;      // bf16 [512]
  const void* wk;        // bf16 [128][512]
  const void* k_norm;    // bf16 [128]
  const float* rope;     // fp32 [positions][32][2]
  void* kv_cache;        // bf16 [capacity][512]
  void* index_cache;     // bf16 [capacity][128]
  float* kv_tail;        // fp32 [2][512] (ratio 2)
  float* score_tail;
  float* scratch;        // ratio 2: fp32 [2][rows][512]
  unsigned char* scales; // quant scale scratch, >= 32 bytes per compressed row
  float* journal_projections;  // ratio 2, optional: out fp32 [2][rows][512] (kv rows, score rows)
};
cudaError_t compressor(const MirageV41Prefill& k, const CompressorArgs& a, cudaStream_t stream);
// J2: the compressor of several banks' rows. The projections (ratio 2: wkv and
// wgate, fp32; ratio 1: wkv, bf16) run once over x_all (bf16 [total][5120],
// bank b's rows at begin[b]; the gemvx chains are per row) into `projections`
// (ratio 2: fp32 [2][total][512], kv rows then score rows; ratio 1: bf16
// [total][512]); then per bank exactly compressor()'s state work on its rows
// (banks[b] as compressor()'s arguments; banks[b].scratch is not used).
cudaError_t compressor_banks(const MirageV41Prefill& k, const CompressorArgs* banks, const int* begin, int count,
                             const void* x_all, int total, void* projections, cudaStream_t stream);

// ---- Indexer (prefill_indexer_v41.cu) -------------------------------------------
struct IndexerArgs {
  const MirageV41IndexerOps* ops;
  int ratio;                  // 1 or 2
  bool candidate_source;      // layer 20
  bool uses_candidates;       // layers 24, 28, 32, 36
  int p0, rows;               // the full rows (queries) at positions p0 .. p0 + rows - 1
  int world;                  // 2 or 4: the owner rule and the index-head shares
  int rank;                   // scores the rows with owner(p) == rank (no hooks: every row)
  const MirageV41IndexerWorldOps* world_ops;  // the fused scorers at world 4
  const void* x;              // bf16 [rows][5120] attention-norm rows
  const void* q_fp8;          // e4m3 [rows][1280] quantized q_norm rows
  const void* q_scale;        // ue8m0 [rows][40]
  const void* index_wq_b;     // fp8 [4096][1280] (every share; share h = rows h * 4096 / world)
  const void* index_wq_b_scale;  // ue8m0 [128][40]
  const void* weights_proj;   // bf16 [32][5120]
  const float* rope;          // YaRN table
  const void* keys;           // bf16 index keys of the KV source
  int* lists;                 // int32 [rows][512] out (-1 padded): every row after the gather
  int* candidates;            // int32 [rows][2048]: out at layer 20, in at 24/28/32/36 (owned rows)
  int owned;                  // >= indexer_owned_rows(rows, world): rows per share of the scratch
  void* index_q;              // scratch bf16 [world][owned][32 / world][128]
  void* index_scale;          // scratch ue8m0 [world][owned][32 / world][4]
  void* weights;              // scratch bf16 [world][owned][32 / world]
  void* scores;               // scratch: indexer_scores_bytes(rows); after the tiles, the gather staging
  int* counts;                // scratch int32 [owned]
  int* block_counts;          // scratch int32 [owned]
  void* candidate_scratch;    // kMirageV41CandidateScratchBytes (256-aligned)
  void* topk_scratch;         // kMirageV41TopkScratchBytes (256-aligned)
  void* gemm_scratch;         // fp8_gemm_scratch_bytes(owned, 1280)
  MirageV41AllGather all_gather;  // nullptr: one GPU scores every owner's rows
  void* collective;
  int span_rows;              // the call's rows M (equal for every layer of a span; 0: unknown, the block rule)
};
// The most full rows one rank owns among `rows` consecutive positions
// (owner(p) = (p / B) % world, B = owner_block(world)): 2,048 (world 2) / 1,024
// (world 4) for spans of 4,096 rows; at most the world-2 count. 0 for an
// invalid MIRAGE_V41_PREFILL_INDEXER_BLOCK.
int indexer_owned_rows(int rows, int world);
// The Indexer's score region: the capped score tile, or the lists gather staging
// [world][owned][512] int32 if that is larger (the maximum over worlds 2 and 4).
std::size_t indexer_scores_bytes(int rows);
cudaError_t indexer(const MirageV41Prefill& k, const IndexerArgs& a, cudaStream_t stream);
// rows[r][i] = -1 for counts[r] <= i < width.
cudaError_t pad_after_counts(int* rows, int width, const int* counts, int count_rows, cudaStream_t stream);
// counts[r] = the number of non-negative entries of blocks[r][0 .. 2048).
cudaError_t count_blocks(const int* blocks, int rows, int* counts, cudaStream_t stream);

// ---- sparse attention (prefill_sparse_v41.cu) -----------------------------------
struct SparseArgs {
  int p0, rows;          // full rows (queries) at positions p0 .. p0 + rows - 1
  int window_position0;  // position of combined row 128 (span row 0)
  int ratio;             // 0 (window layer), 1, 2
  const void* window;    // bf16 combined [128 + span rows][512]: ring copy then span rows
  const void* kv_cache;  // bf16 [capacity][512] compressed rows (null for window layers)
  int capacity;
  const int* lists;      // int32 [rows][512] compressed keys (null for window layers)
  int chunks;            // 16-head chunks of the rank: 2 (world 2) or 1 (world 4)
  const void* q;         // bf16 [chunks][rows][16][512] chunk-major queries
  const float* sink;     // fp32 [16 chunks]
  void* out;             // bf16 [chunks][rows][16][512]
  int* indices;          // scratch: sparse_scratch_bytes(rows)
};
std::size_t sparse_scratch_bytes(int rows);
cudaError_t sparse_attention(const MirageV41Prefill& k, const SparseArgs& a, cudaStream_t stream);

// ---- WO-A / WO-B (prefill_wo_v41.cu) ----------------------------------------------
struct WoArgs {
  int rows;
  int groups;            // local o-groups G: 4 (world 2) or 2 (world 4)
  void* o;               // writable bf16 [G / 2][rows][16][512], inverse RoPE applied; 1017 Q/DQ in place
  const void* wo_a;       // fp8 e4m3 [G][1024][4096]
  const void* wo_a_scale; // ue8m0 [32 G][128] (32 x 32 blocks)
  const void* wo_b;       // fp8 [5120][1024 G]
  const void* wo_b_scale; // ue8m0 [160][32 G]
  void* o_lora;           // scratch bf16 [rows][1024 G]
  void* o_fp8;            // scratch e4m3 [rows][1024 G]
  void* o_scale;          // scratch ue8m0 [rows][32 G]
  void* partial;          // scratch bf16 [rows][5120]
  float* partial32;       // scratch fp32 [rows][5120]
  void* gemm_scratch;     // fp8_gemm_scratch_bytes(rows, 4096)
  void* out;              // bf16 [rows][5120]: reduced sum (world 2 default BF16 AR, world 4 FP32; see wo())
  MirageV41AllReduce all_reduce;
  void* collective;
  mirage::backends::deepseek_v41_ffn::V41AttentionProfile attention_profile{
      mirage::backends::deepseek_v41_ffn::V41AttentionProfile::september_v1};
  // P1 BF16 partial gather (world 4, rows > kWoGatherMinRows; see wo()): the
  // in-place all-gather hook, this rank, and scratch for one chunk's
  // rank-major [4][n][5120] BF16 partials (nullptr: the FP32 R4 all-reduce).
  MirageV41AllGather all_gather{};
  int rank{};
  void* gather_staging{};
  std::size_t gather_staging_bytes{};
  int gather_chunk_rows{};  // rows per gather (0: all rows)
  // P1a deferred tail: the gather path's GEMM of all rows into this rank's
  // staging slot only (no gather, no fold: wo_gather_fold runs them on the
  // tail's stream); any other path fails (cudaErrorInvalidValue).
  bool defer_gather{};
};
// The smallest span that gathers with MIRAGE_V41_SPAN_WO_B_GATHER=0 (verify
// spans of <= 8 rows then keep the FP32 all-reduce; A1e default: every span).
inline constexpr int kWoGatherMinRows = 9;
cudaError_t wo(const MirageV41Prefill& k, const WoArgs& a, cudaStream_t stream);
// P1a: the gather + R4 fold of a staging wo() filled with defer_gather.
cudaError_t wo_gather_fold(const WoArgs& a, cudaStream_t stream);
// P1a: whether wo() takes its BF16 partial-gather path for `rows` rows at
// world 4 (MIRAGE_V41_PREFILL_WO_B_GATHER and MIRAGE_V41_SPAN_WO_B_GATHER as
// wo() reads them).
bool wo_gather_path(int rows);
// M10-3: wo_a at 2..8 rows with the x chunks staged in shared memory
// (cuda/prefill_wo_a_rows_v41.cuh; bits = mirage_v41_wo_a_fp8_rows_groups,
// layout as that call). cudaErrorInvalidValue (nothing launched) for another
// shape / alignment or with MIRAGE_V41_PREFILL_WO_A_STAGED=0.
cudaError_t wo_a_rows_staged(const void* x_bf16, const void* w_fp8, const void* scale_e8m0, void* y_bf16, int rows,
                             int groups, cudaStream_t stream);

// ---- A1: programmatic dependent launches of the prefill / span kernels --------
// The source-built kernels of the attention side (and the glue cubin's hc_pre /
// rmsnorm) start with MIRAGE_V41_PDL_ENTRY (cuda/pdl_v41.cuh): each waits for its
// predecessor to complete before it reads or writes anything, so the bytes are
// those of an ordinary launch and only the ~2 us kernel boundary overlaps (as in
// the one-token decode). Kernels without the entry (TileLang / fp8_gemm / CSA2
// cubins, NCCL) keep ordinary launches. MIRAGE_V41_PREFILL_PDL=0 (or
// MIRAGE_V41_PDL=0) makes these ordinary launches too.
inline bool prefill_pdl_enabled() noexcept {
  static const bool enabled = [] {
    const char* value = std::getenv("MIRAGE_V41_PREFILL_PDL");
    return mirage_v41_pdl_enabled() && !(value != nullptr && value[0] == '0');
  }();
  return enabled;
}
template <class... Params, class... Args>
cudaError_t pdl_launch(void (*kernel)(Params...), dim3 grid, dim3 block, std::size_t shared_bytes,
                       cudaStream_t stream, Args&&... args) {
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = shared_bytes;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = prefill_pdl_enabled() ? 1U : 0U;
  return cudaLaunchKernelEx(&config, kernel, std::forward<Args>(args)...);
}
// Driver API, for cubin functions that start with the entry (the glue cubin's).
inline cudaError_t pdl_launch_driver(CUfunction function, unsigned grid_x, unsigned grid_y, unsigned block_x,
                                     unsigned shared_bytes, cudaStream_t stream, void** parameters) {
  CUlaunchAttribute attribute{};
  attribute.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
  attribute.value.programmaticStreamSerializationAllowed = 1;
  CUlaunchConfig config{};
  config.gridDimX = grid_x;
  config.gridDimY = grid_y;
  config.gridDimZ = 1;
  config.blockDimX = block_x;
  config.blockDimY = 1;
  config.blockDimZ = 1;
  config.sharedMemBytes = shared_bytes;
  config.hStream = reinterpret_cast<CUstream>(stream);
  config.attrs = &attribute;
  config.numAttrs = prefill_pdl_enabled() ? 1U : 0U;
  return cuLaunchKernelEx(&config, function, parameters, nullptr) == CUDA_SUCCESS ? cudaSuccess
                                                                                  : cudaErrorLaunchFailure;
}

// ---- A1b: few-row twins up to 16 span rows ------------------------------------
// Spans of 9..16 rows (longer / tree drafts) take the same few-row decode twins
// as spans of <= 8 rows (each row's bits are the one-token decode's either way).
// MIRAGE_V41_PREFILL_ROWS16=0: 9..16 rows take the prefill (tile) kernels again.
inline constexpr int kSpanTwinMaxRows = 16;
inline bool prefill_rows16_enabled() noexcept {
  static const bool enabled = [] {
    const char* value = std::getenv("MIRAGE_V41_PREFILL_ROWS16");
    return !(value != nullptr && value[0] == '0');
  }();
  return enabled;
}
// The widest span the few-row twins take (8, or 16 with ROWS16 on).
inline int span_twin_rows() noexcept { return prefill_rows16_enabled() ? kSpanTwinMaxRows : 8; }

// ---- misc per-row copies --------------------------------------------------------
cudaError_t bf16_to_fp32(const void* in, float* out, long long count, cudaStream_t stream);
cudaError_t fp32_to_bf16(const float* in, void* out, long long count, cudaStream_t stream);

// ---- microbench stage marks (tests only; prefill_attention_v41.cu) ----------------
// mirage_v41_prefill_attention and its steps call mark_stage(name, stream)
// after each step; an installed marker records it (the bench: a CUDA event per
// mark). No marker (the default, and always in serving): one relaxed load.
using StageMarker = void (*)(void* user, const char* stage, cudaStream_t stream);
void set_stage_marker(StageMarker marker, void* user) noexcept;
void mark_stage(const char* stage, cudaStream_t stream) noexcept;

}  // namespace mirage_v41_prefill
