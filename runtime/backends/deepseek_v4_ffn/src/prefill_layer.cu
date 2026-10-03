// Attention side of one V4 layer for a prefill chunk (prefill_layer.hpp). Every
// stage is an M-row kernel whose per-row arithmetic is the serving decode
// path's for that token (prefill contract R), so a prompt prefilled in any
// chunking leaves exactly the state and hidden rows of token-by-token decode.
#include "prefill_layer.hpp"

#include "mirage/backends/deepseek_v4_ffn/indexer_score.h"
#include "prefill_gemvx.cuh"
#include "prefill_hc.cuh"
#include "prefill_indexer.cuh"

#include <cuda.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

extern "C" {
cudaError_t mirage_deepseek_v4_prefill_fp8_gemm(const void*, const void*, void*, const void*,
                                                const void*, int, int, int, int, int, int, int,
                                                cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_hc_linear_decode(const void*, const void*, void*, void*,
                                                        int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_hc_coeff(const void*, const void*, const void*,
                                                const void*, void*, void*, void*, void*, void*,
                                                int, int, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_hc_pre_norm_quant(const void*, const void*, const void*,
                                                         void*, void*, void*, int, int,
                                                         cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_hc_coeff_pre_norm_quant(const void*, const void*, const void*,
                                                               const void*, void*, void*, void*,
                                                               const void*, void*, void*, void*, int,
                                                               cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_q_norm_quant(const void*, int, const void*, void*, void*,
                                                    void*, int, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_kv_norm_rope_quant(const void*, int, const void*, void*,
                                                          void*, const void*, int, int, int,
                                                          cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_head_norm_rope_decode(void*, int, const void*, int, int,
                                                             cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_gemvx_rows(const void*, int, const void*, int, void*, int,
                                                  int, int, int, int, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_compressed_rows_range(int, int, const void*, const void*,
                                                             int, const void*, const void*,
                                                             const void*, int, int, const void*,
                                                             const void*, void*, void*, int,
                                                             cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_compressor_state(int, int, const void*, const void*, int,
                                                        const void*, void*, void*, int, int, void*,
                                                        cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_index_query(void*, const void*, int, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_index_weights(void*, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_index_scores(const void*, const void*, const void*, void*,
                                                    int, int, int, int, int, long long,
                                                    cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_index_topk(const void*, int, int, int, int, int, void*, int, int,
                                                  int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_index_topk_legacy(const void*, int, int, int, int, void*, int, int,
                                                         int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_commit_window(void*, const void*, int, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_hc_post(const void*, const void*, const void*, const void*,
                                               void*, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_wo_gemm(const void*, long long, const void*, long long, int,
                                               const void*, long long, int, const void*, long long,
                                               int, void*, long long, int, int, int, int, int,
                                               cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_wo_quant_rows(const void*, int, void*, int, void*, int,
                                                     cudaStream_t);
__attribute__((weak)) cudaError_t mirage_deepseek_v4_prefill_sparse_attention(
    const void*, const void*, const void*, const void*, int, void*, const void*, const void*, int,
    int, const int*, int, cudaStream_t);
// Sparse Attention with the serving WO-A input quant (inverse RoPE + FP8/UE8M0 of
// the frozen Triton cubin) in its epilogue (prefill_sparse_attention.cu).
__attribute__((weak)) cudaError_t mirage_deepseek_v4_prefill_sparse_attention_woa(
    const void*, const void*, const void*, const void*, int, const void*, const void*, int, int, const int*,
    int, const float*, int, int, void*, int*, int, int, cudaStream_t);
// Persistent-GEMM knobs (prefill_fp8_gemm.cu, prefill_wo.cu): ctas caps the
// persistent CTAs, leaving SMs to kernels of other streams (overlapped NCCL).
cudaError_t mirage_deepseek_v4_prefill_fp8_gemm_tuned(const void*, const void*, void*, const void*, const void*,
                                                      int, int, int, int, int, int, int, int, int, int,
                                                      cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_wo_gemm_tuned(const void*, long long, const void*, long long, int,
                                                     const void*, long long, int, const void*, long long, int,
                                                     void*, long long, int, int, int, int, int, int, int, int,
                                                     cudaStream_t);
}
namespace {
// CTAs of a persistent kernel that runs beside an overlapped collective (of 48 SMs).
constexpr int kBesideCollectiveCtas = 44;
}  // namespace

namespace {

// Stages in launch order (the benchmark's per-stage events). Stages 0..9 are
// the per-token prologue a TP2 token split divides between the ranks.
constexpr const char* kStages[] = {
    "hc(attn): linear + coeff + pre/norm/quant (one launch)",
    "(hc(attn), fused into the stage above)",
    "wq_a|wkv fp8",
    "q_norm+quant, kv norm+rope+quant",
    "compressor projections (gemvx)",
    "compressor pool/norm/rope/quant+state",
    "indexer compressor",
    "indexer query (wq_b+rope+hadamard+fp4), weights_proj",
    "wq_b fp8 + q head norm (own rows; split exchange in flight)",
    "split: exchange wait + wq_b + q head norm (other rows)",
    "indexer scores + top rows (own rows)",
    "sparse lists + attention (own rows; split list exchange in flight)",
    "split: list exchange wait + sparse lists + attention (other rows)",
    "window commit",
    "wo_a (quant + block-scaled fp8)",
    "wo_b (quant + block-scaled fp8)",
    "all-reduce",
    "hc_post + hc(ffn) + ffn_norm",
};
constexpr int kStageCount = static_cast<int>(sizeof(kStages) / sizeof(kStages[0]));

// Decode sparse-list layout per query. Window entries: the long-context decode
// (official get_window_topk_idxs) lists positions oldest first (ring slot
// p % 128 + 1 .. 127, 0 .. p % 128 once p >= 127; 0 .. p then -1 before); the
// legacy p16/p256 decode lists ring slots 0 .. 127 in slot order (slot s holds
// the latest position <= p with position % 128 == s; -1 past p). Positions of
// the chunk address its rows (128 + position - base, base = the chunk's first
// position). Compressed entries at offset 128; query_topk = (p == 0 ? 1 : 128) +
// count, count = (p + 1) / 128 or min(512, (p + 1) / 4). Query q of the launch is
// chunk row q_offset + q (the lists / lengths pointers address that row).
__global__ void decode_lists(int* __restrict__ lists, int width, int* __restrict__ query_topk,
                             int base, int q_offset, int rows, int ratio, int row0, int legacy) {
  const int q = static_cast<int>(blockIdx.x);
  if (q >= rows) return;
  const int p = base + q_offset + q;
  int* list = lists + static_cast<std::size_t>(q) * width;
  const int first = p > 127 ? p - 127 : 0;
  for (int i = static_cast<int>(threadIdx.x); i < 128; i += blockDim.x) {
    const int position = legacy ? (i <= p ? i + 128 * ((p - i) / 128) : p + 1) : first + i;
    list[i] = position <= p ? (position < base ? position % 128 : 128 + position - base) : -1;
  }
  const int count = ratio == 128 ? (p + 1) / 128 : ratio == 4 ? min(512, (p + 1) / 4) : 0;
  if (ratio == 128)
    for (int i = static_cast<int>(threadIdx.x); i < count; i += blockDim.x) list[128 + i] = row0 + i;
  if (threadIdx.x == 0) query_topk[q] = (p == 0 ? 1 : 128) + count;
}
__global__ void fill_positions(long long* positions, int base, int rows) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < rows) positions[i] = base + i;
}
// The R-idx decode list addresses compressed row t as 128 + t (indexer_score.h);
// the chunk's key space puts them after its rows: 128 + t + shift.
__global__ void shift_compressed_entries(int* __restrict__ lists, int width, int base, int columns,
                                         int shift) {
  const int q = static_cast<int>(blockIdx.x);
  const int p = base + q;
  const int count = min(512, min((p + 1) / 4, columns));
  int* list = lists + static_cast<std::size_t>(q) * width + 128;
  for (int i = static_cast<int>(threadIdx.x); i < count; i += blockDim.x) list[i] += shift;
}

struct Carve {
  unsigned char* base;
  unsigned long long offset{};
  void* take(unsigned long long bytes) {
    offset = (offset + 255) & ~255ULL;
    void* result = base ? base + offset : nullptr;
    offset += bytes;
    return result;
  }
};

struct Plan {
  void *post, *comb, *x, *x_fp8, *x_scale, *qkv, *q_latent, *q_fp8, *q_scale, *q;
  void *kv_rows, *kv_scales, *proj_kv, *proj_score, *comp_scratch, *index_kv, *index_score;
  void *index_scratch, *index_q, *index_w, *scores, *lists, *query_topk, *o, *o_lora;
  void *woa_fp8, *woa_scale, *positions, *wob_fp8, *wob_scale, *attention_out;
  // TP2 token split: exchange blocks of the Compressor / Indexer cache rows
  // ([2][groups][row]) and final states ([2][kv state, score state]).
  void *comp_gather, *comp_state_gather, *index_gather, *index_state_gather;
  void *hc_scratch, *index_fused_scratch;  // prefill_hc.cu, prefill_indexer.cu
  int width, padded;
};

// Row buffers the TP2 token split all-gathers hold 2 * rows0 <= rows + 256 rows.
constexpr int kSplitPadRows = 256;

// Indexer scores go through a [rows][T] BF16 buffer, produced in query-row
// blocks that fit this budget (T = visible Indexer rows).
constexpr unsigned long long kScoreBudget = 64ULL << 20;
int score_rows(int rows, int columns) {
  const unsigned long long per_row = static_cast<unsigned long long>(columns > 0 ? columns : 1) * 2;
  return static_cast<int>(std::max<unsigned long long>(1, std::min<unsigned long long>(rows, kScoreBudget / per_row)));
}

Plan carve(Carve& c, int ratio, int m, int capacity, int heads) {
  Plan p{};
  const int coff = ratio == 4 ? 2 : 1;
  p.width = 128 + (ratio == 4 ? 512 : ratio == 128 ? capacity : 0);
  p.padded = (m + 3) / 4 * 4;
  const auto rows = static_cast<unsigned long long>(m);
  const auto padded = static_cast<unsigned long long>(p.padded);
  const auto gathered = rows + kSplitPadRows;  // rows of the buffers a split all-gathers
  p.hc_scratch = c.take(mirage_deepseek_v4_prefill_hc_workspace(m));
  p.post = c.take(gathered * 16);
  p.comb = c.take(gathered * 64);
  p.x = c.take(rows * 8192);
  p.x_fp8 = c.take(rows * 4096);
  p.x_scale = c.take(rows * 32);
  p.qkv = c.take(rows * 1536 * 2);
  p.q_latent = c.take(rows * 2048);
  p.q_fp8 = c.take(gathered * 1024);
  p.q_scale = c.take(gathered * 8);
  p.q = c.take(rows * heads * 1024);
  p.kv_rows = c.take(gathered * 1024);
  p.kv_scales = c.take(rows * 7);
  if (ratio) {
    const unsigned long long groups = rows / ratio + 2;
    const unsigned long long state = static_cast<unsigned long long>(coff) * ratio * coff * 512 * 4;
    p.proj_kv = c.take(rows * coff * 512 * 4);
    p.proj_score = c.take(rows * coff * 512 * 4);
    p.comp_scratch = c.take(std::max(groups * 512 * 2, 2ULL * state));
    p.comp_gather = c.take(2 * ((gathered / ratio) + 2) * 512 * 2);
    p.comp_state_gather = c.take(2 * 2 * state);
  }
  if (ratio == 4) {
    p.index_kv = c.take(rows * 256 * 4);
    p.index_score = c.take(rows * 256 * 4);
    p.index_scratch = c.take(std::max((rows / 4 + 2) * 128 * 2, 2ULL * 8 * 256 * 4));
    p.index_gather = c.take(2 * ((gathered / 4) + 2) * 128 * 2);
    p.index_state_gather = c.take(2 * 2 * 8 * 256 * 4);
    p.index_q = c.take(rows * 8192 * 2);
    p.index_w = c.take(rows * 64 * 2);
    p.scores = c.take(static_cast<unsigned long long>(score_rows(m, capacity)) * std::max(capacity, 1) * 2);
    p.index_fused_scratch = c.take(mirage_v4_prefill_indexer_fused_scratch_bytes(score_rows(m, capacity)));
  }
  p.lists = c.take((ratio == 4 ? gathered : rows) * static_cast<unsigned long long>(p.width) * 4);
  p.query_topk = c.take(rows * 4);
  p.o = c.take(rows * heads * 1024);
  p.o_lora = c.take(rows * (heads / 8) * 2048);
  p.woa_fp8 = c.take(rows * (heads / 8) * 4096);
  p.woa_scale = c.take(static_cast<unsigned long long>(heads / 8) * 8 * padded * 4);
  p.positions = c.take(rows * 8);
  p.wob_fp8 = c.take(rows * 4096);
  p.wob_scale = c.take(8 * padded * 4);
  p.attention_out = c.take(rows * 8192);
  return p;
}

}  // namespace

// The per-query sparse lists and lengths of a chunk (decode_lists above).
extern "C" cudaError_t mirage_deepseek_v4_prefill_decode_lists(void* lists, int width, void* query_topk,
                                                               int position_base, int rows, int ratio,
                                                               int row0, int legacy, cudaStream_t stream) {
  if (!lists || !query_topk || rows <= 0 || position_base < 0 || width < 128 ||
      (ratio != 0 && ratio != 4 && ratio != 128) || (ratio == 4 && width < 640) ||
      (ratio == 128 && width < 128 + (position_base + rows) / 128))
    return cudaErrorInvalidValue;
  decode_lists<<<rows, 128, 0, stream>>>(static_cast<int*>(lists), width, static_cast<int*>(query_topk),
                                         position_base, 0, rows, ratio, row0, legacy ? 1 : 0);
  return cudaGetLastError();
}

// decode_lists of chunk rows [q_offset, q_offset + rows) of a chunk starting at
// position_base (lists / query_topk point at chunk row q_offset).
static cudaError_t decode_lists_rows(void* lists, int width, void* query_topk, int position_base, int q_offset,
                                     int rows, int ratio, int row0, int legacy, cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  decode_lists<<<rows, 128, 0, stream>>>(static_cast<int*>(lists), width, static_cast<int*>(query_topk),
                                         position_base, q_offset, rows, ratio, row0, legacy ? 1 : 0);
  return cudaGetLastError();
}

// The compressed entries of ratio-4 queries at positions position_base ..
// position_base + rows - 1 from their Indexer scores ([rows][score_stride], the
// first min((p + 1) / 4, columns) valid), at list offset 128 as row0 + row:
// legacy p16/p256 (score desc, row desc) or, legacy = 0, the decode's own R-idx
// list kernel (indexer_score.h: torch.topk order of min(512, c) rows). Entries
// 0..127 are left to mirage_deepseek_v4_prefill_decode_lists.
extern "C" cudaError_t mirage_deepseek_v4_prefill_index_lists(const void* scores, int score_stride, int columns,
                                                              int position_base, int rows, void* lists, int width,
                                                              int row0, int legacy, cudaStream_t stream) {
  if (!scores || !lists || rows <= 0 || columns <= 0 || position_base < 0 || width < 640 ||
      score_stride < columns || row0 < 128)
    return cudaErrorInvalidValue;
  if (legacy)
    return mirage_deepseek_v4_prefill_index_topk_legacy(scores, score_stride, columns, position_base, rows, lists,
                                                        width, 128, row0, stream);
  cudaError_t e = mirage_v4_indexer_list(scores, score_stride, nullptr, rows, columns, nullptr, position_base,
                                         lists, width, nullptr, 0, nullptr, stream);
  if (e != cudaSuccess || row0 == 128) return e;
  shift_compressed_entries<<<rows, 128, 0, stream>>>(static_cast<int*>(lists), width, position_base, columns,
                                                     row0 - 128);
  return cudaGetLastError();
}

extern "C" int mirage_deepseek_v4_prefill_split(int position, int rows, int min_rows) {
  if (position < 0 || rows < (min_rows > 0 ? min_rows : 512) || rows < 2) return 0;
  // The first multiple of 128 at or after the midpoint: rank 0 takes the larger
  // part, so both all-gather blocks are rows0 rows.
  const long long boundary = (static_cast<long long>(position) + (rows + 1) / 2 + 127) / 128 * 128;
  const long long rows0 = boundary - position;
  return rows0 < rows && 2 * rows0 <= static_cast<long long>(rows) + kSplitPadRows ? static_cast<int>(rows0) : 0;
}

extern "C" const char* mirage_deepseek_v4_prefill_attention_stage_name(int stage) {
  return stage >= 0 && stage < kStageCount ? kStages[stage] : "";
}
extern "C" int mirage_deepseek_v4_prefill_attention_stage_count() { return kStageCount; }

extern "C" unsigned long long mirage_deepseek_v4_prefill_attention_workspace(int ratio, int rows,
                                                                             int compressed_capacity,
                                                                             int local_heads) {
  Carve c{nullptr};
  carve(c, ratio, rows, compressed_capacity, local_heads);
  return (c.offset + 255) & ~255ULL;
}

extern "C" cudaError_t mirage_deepseek_v4_prefill_attention(const MirageV4PrefillAttentionV1* a,
                                                            cudaStream_t s) {
  if (!a || a->rows <= 0 || a->position < 0 || (a->ratio != 0 && a->ratio != 4 && a->ratio != 128) ||
      a->local_heads != 32 || !a->woa_quant_function)
    return cudaErrorInvalidValue;
  const int m = a->rows, p0 = a->position, heads = a->local_heads, ratio = a->ratio;
  const int compressed_total = ratio ? (p0 + m) / ratio : 0;
  if (ratio && compressed_total > a->compressed_capacity) return cudaErrorInvalidValue;
  Carve c{static_cast<unsigned char*>(a->workspace)};
  const Plan p = carve(c, ratio, m, a->compressed_capacity, heads);
  if (c.offset > a->workspace_bytes) return cudaErrorInvalidValue;
  int stage = 0;
  cudaError_t e = cudaSuccess;
  auto mark = [&]() {
    if (a->stage_events && stage < a->stage_event_count) cudaEventRecord(a->stage_events[stage], s);
    ++stage;
  };
// One statement (safe as the body of an if/else).
#define MIRAGE_TRY(call)                       \
  do {                                         \
    if ((e = (call)) != cudaSuccess) return e; \
  } while (0)
  // Events of the stream overlaps, released on every return (a destroyed
  // event that streams still wait on is released once they have passed it).
  struct Events {
    std::vector<cudaEvent_t> list;
    Events() = default;
    Events(const Events&) = delete;
    Events& operator=(const Events&) = delete;
    ~Events() {
      for (auto created : list) cudaEventDestroy(created);
    }
    cudaEvent_t make() {
      cudaEvent_t created{};
      if (cudaEventCreateWithFlags(&created, cudaEventDisableTiming) != cudaSuccess) return nullptr;
      list.push_back(created);
      return created;
    }
  } events;
  auto* kv_state = static_cast<__nv_bfloat16*>(a->kv_state);
  auto* compressed = kv_state + 128 * 512;
  // TP2 token split (prefill_layer.hpp): rank 0 owns rows [0, rows0), rank 1
  // [rows0, m). A rank runs the per-token prologue for its own rows and the
  // Compressor inputs for rows [work, own_hi): on rank 1 also the halo before
  // its first group (the overlapped ratio-4 group) and at least the state depth
  // of rows, so the chunk's final Compressor state comes out of rank 1 alone.
  // Everything a rank does not compute arrives by all-gather as byte copies.
  const int rows0 = a->all_gather && a->tp_rank >= 0 && a->tp_rank <= 1
                        ? mirage_deepseek_v4_prefill_split(p0, m, a->split_min_rows) : 0;
  const bool split = rows0 > 0;
  const int rank = split ? a->tp_rank : 0;
  const int own_lo = split && rank == 1 ? rows0 : 0;
  const int own_hi = split && rank == 0 ? rows0 : m;
  const int depth = ratio == 4 ? 8 : ratio;  // Compressor state slots
  const int work = own_lo == 0 ? 0 : std::max(0, std::min(own_lo - (ratio == 4 ? 4 : 0), m - depth));
  const int own = own_hi - own_lo, worked = own_hi - work;
  // Row r of a buffer with `bytes` per row.
  const auto at = [](const void* base, int row, std::size_t bytes) {
    return static_cast<void*>(static_cast<unsigned char*>(const_cast<void*>(base)) +
                              static_cast<std::size_t>(row) * bytes);
  };
  // In-place TP2 all-gather of rank blocks (bytes per rank block, multiples of 4).
  using Blocks = std::vector<std::pair<void*, std::size_t>>;
  const auto gather = [&](const Blocks& blocks, cudaStream_t stream) -> cudaError_t {
    std::array<void*, 16> outputs{};
    std::array<std::size_t, 16> counts{};
    if (blocks.empty() || blocks.size() > outputs.size()) return cudaErrorInvalidValue;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      if (blocks[i].second == 0 || blocks[i].second % 4) return cudaErrorInvalidValue;
      outputs[i] = blocks[i].first;
      counts[i] = blocks[i].second / 4;
    }
    return a->all_gather(a->gather_opaque, outputs.data(), counts.data(), blocks.size(), stream)
               ? cudaSuccess
               : cudaErrorUnknown;
  };
  // HC(attn): M = 1 cuBLAS dot order, the decode twin's 256-lane square sum,
  // Sinkhorn, hc_pre + attn_norm (256 lanes) + act_quant.
  // HC(attn) (prefill_hc.cu: the decode's HC linear, coefficients, hc_pre +
  // attn_norm + act_quant in one pipelined launch; same bytes).
  MIRAGE_TRY(mirage_deepseek_v4_prefill_hc_attn(at(a->hc_state, work, 32768), a->hc_attn_fn, a->hc_attn_scale,
                                                a->hc_attn_base, a->attn_norm, nullptr, nullptr,
                                                at(p.post, work, 16), at(p.comb, work, 64), at(p.x, work, 8192),
                                                at(p.x_fp8, work, 4096), at(p.x_scale, work, 32), p.hc_scratch,
                                                worked, 0, s));
  mark();
  mark();
  MIRAGE_TRY(mirage_deepseek_v4_prefill_fp8_gemm(at(p.x_fp8, own_lo, 4096), a->wqkv_a, at(p.qkv, own_lo, 3072),
                                                 at(p.x_scale, own_lo, 32), a->wqkv_a_scale, own, 1536, 4096,
                                                 4096, 1536, 32, 0, s));
  mark();
  MIRAGE_TRY(mirage_deepseek_v4_prefill_q_norm_quant(at(p.qkv, own_lo, 3072), 1536, a->q_norm,
                                                     at(p.q_latent, own_lo, 2048), at(p.q_fp8, own_lo, 1024),
                                                     at(p.q_scale, own_lo, 8), own, 256, s));
  MIRAGE_TRY(mirage_deepseek_v4_prefill_kv_norm_rope_quant(
      static_cast<const __nv_bfloat16*>(at(p.qkv, own_lo, 3072)) + 1024, 1536, a->kv_norm,
      at(p.kv_rows, own_lo, 1024), at(p.kv_scales, own_lo, 7), a->rope_table, p0 + own_lo, own, 128, s));
  mark();
  // Compressor of one kind: kv / score projections of rows [work, own_hi)
  // (decode Tx), then the cache rows of the groups this rank owns and, unless
  // this is rank 0 of a split, the final state.
  const auto projections = [&](int r, int d, const void* wkv, const void* wgate, int tx, void* proj_kv,
                               void* proj_score) -> cudaError_t {
    const int coff = r == 4 ? 2 : 1;
    // Both projections in one launch of the decode-order gemvx (prefill_gemvx.cu).
    return mirage_deepseek_v4_prefill_gemvx_pair(at(p.x, work, 8192), 4096, worked, 4096, tx, 0, wkv, 4096,
                                                 proj_kv, coff * d, coff * d, wgate, 4096, proj_score, coff * d,
                                                 coff * d, s);
  };
  const auto rows_and_state = [&](int r, int d, const void* proj_kv, const void* proj_score, const void* ape,
                                  void* state_kv, void* state_score, const void* norm, void* cache,
                                  void* scratch) -> cudaError_t {
    const int coff = r == 4 ? 2 : 1;
    cudaError_t status = mirage_deepseek_v4_prefill_compressed_rows_range(
        r, d, proj_kv, proj_score, coff * d, ape, state_kv, state_score, p0 + work, worked, norm, a->rope_table,
        cache, scratch, (p0 + own_lo) / r, s);
    if (status != cudaSuccess || (split && rank == 0)) return status;
    return mirage_deepseek_v4_prefill_compressor_state(r, d, proj_kv, proj_score, coff * d, ape, state_kv,
                                                       state_score, p0 + work, worked, scratch, s);
  };
  // Split exchange of one Compressor kind: rank blocks of the chunk's cache rows
  // [p0 / r, (p0 + m) / r) (rank 0: the groups completing before p0 + rows0) and
  // rank 1's final state, then (after the gather) the other rank's rows into the
  // cache and, on rank 0, rank 1's state into the state.
  Blocks exchanged;
  std::vector<std::function<cudaError_t()>> after_exchange;
  const auto exchange = [&](int r, int d, void* cache, void* rows_gather, void* state_kv, void* state_score,
                            void* state_gather) -> cudaError_t {
    const int g_lo = p0 / r, g_mid = (p0 + rows0) / r, g_hi = (p0 + m) / r;
    const int block = std::max(std::max(g_mid - g_lo, g_hi - g_mid), 1);
    const std::size_t row_bytes = static_cast<std::size_t>(d) * 2, block_bytes = block * row_bytes;
    const int mine_lo = rank == 0 ? g_lo : g_mid, mine_hi = rank == 0 ? g_mid : g_hi;
    const int theirs_lo = rank == 0 ? g_mid : g_lo, theirs_hi = rank == 0 ? g_hi : g_mid;
    const std::size_t state_bytes = static_cast<std::size_t>(r == 4 ? 4 : 1) * r * d * 4;  // coff^2 r d fp32
    auto* slots = static_cast<unsigned char*>(rows_gather);
    auto* state_slots = static_cast<unsigned char*>(state_gather);
    cudaError_t status;
    if (mine_hi > mine_lo &&
        (status = cudaMemcpyAsync(slots + rank * block_bytes, at(cache, mine_lo, row_bytes),
                                  (mine_hi - mine_lo) * row_bytes, cudaMemcpyDeviceToDevice, s)) != cudaSuccess)
      return status;
    if (rank == 1 &&
        ((status = cudaMemcpyAsync(state_slots + 2 * state_bytes, state_kv, state_bytes, cudaMemcpyDeviceToDevice,
                                   s)) != cudaSuccess ||
         (status = cudaMemcpyAsync(state_slots + 3 * state_bytes, state_score, state_bytes,
                                   cudaMemcpyDeviceToDevice, s)) != cudaSuccess))
      return status;
    exchanged.emplace_back(rows_gather, block_bytes);
    exchanged.emplace_back(state_gather, 2 * state_bytes);
    after_exchange.emplace_back([=]() -> cudaError_t {
      cudaError_t copied = cudaSuccess;
      if (theirs_hi > theirs_lo &&
          (copied = cudaMemcpyAsync(at(cache, theirs_lo, row_bytes), slots + (1 - rank) * block_bytes,
                                    (theirs_hi - theirs_lo) * row_bytes, cudaMemcpyDeviceToDevice, s)) != cudaSuccess)
        return copied;
      if (rank == 0 &&
          ((copied = cudaMemcpyAsync(state_kv, state_slots + 2 * state_bytes, state_bytes,
                                     cudaMemcpyDeviceToDevice, s)) != cudaSuccess ||
           (copied = cudaMemcpyAsync(state_score, state_slots + 3 * state_bytes, state_bytes,
                                     cudaMemcpyDeviceToDevice, s)) != cudaSuccess))
        return copied;
      return cudaSuccess;
    });
    return cudaSuccess;
  };
  if (split)
    exchanged = {{p.post, rows0 * 16ULL}, {p.comb, rows0 * 64ULL}, {p.q_fp8, rows0 * 1024ULL},
                 {p.q_scale, rows0 * 8ULL}, {p.kv_rows, rows0 * 1024ULL}};
  if (ratio) {
    // Decode Tx (layer0_plugin.cpp gemvx_threads): 16 for the 1024-row (ratio 4)
    // and the 512-row (ratio 128) projections. (M1b moves the 512-row decode
    // GEMV to Tx 32: then `ratio == 4 ? 16 : 32`; gemvx_pair takes either.)
    const int tx = 16;
    MIRAGE_TRY(projections(ratio, 512, a->compressor_wkv, a->compressor_wgate, tx, p.proj_kv, p.proj_score));
    mark();
    MIRAGE_TRY(rows_and_state(ratio, 512, p.proj_kv, p.proj_score, a->compressor_ape, a->compressor_kv_state,
                              a->compressor_score_state, a->compressor_norm, compressed, p.comp_scratch));
    if (split)
      MIRAGE_TRY(exchange(ratio, 512, compressed, p.comp_gather, a->compressor_kv_state, a->compressor_score_state,
                          p.comp_state_gather));
    mark();
  } else {
    mark();
    mark();
  }
  if (ratio == 4) {
    MIRAGE_TRY(projections(4, 128, a->index_wkv, a->index_wgate, 32, p.index_kv, p.index_score));
    MIRAGE_TRY(rows_and_state(4, 128, p.index_kv, p.index_score, a->index_ape, a->index_kv_state,
                              a->index_score_state, a->index_norm, a->index_cache, p.index_scratch));
    if (split)
      MIRAGE_TRY(exchange(4, 128, a->index_cache, p.index_gather, a->index_kv_state, a->index_score_state,
                          p.index_state_gather));
    mark();
    MIRAGE_TRY(mirage_deepseek_v4_prefill_fp8_gemm(at(p.q_fp8, own_lo, 1024), a->index_wq_b,
                                                   at(p.index_q, own_lo, 16384), at(p.q_scale, own_lo, 8),
                                                   a->index_wq_b_scale, own, 8192, 1024, 1024, 8192, 8, 0, s));
    MIRAGE_TRY(mirage_deepseek_v4_prefill_index_query(at(p.index_q, own_lo, 16384), a->rope_table, p0 + own_lo,
                                                      own, s));
    // weights_proj: the decode cuBLAS GemmEx (64 rows, Tx 32) with BF16 output.
    MIRAGE_TRY(mirage_deepseek_v4_prefill_gemvx_fast(at(p.x, own_lo, 8192), 4096, a->index_weights_proj, 4096,
                                                     at(p.index_w, own_lo, 128), 64, own, 64, 4096, 32, 1, s));
  } else {
    mark();
  }
  mark();
  // Side stream of the split's exchanges (with a reduce stream; otherwise they
  // run in order on s). An exchange starts after everything issued on s so far;
  // s waits for it right before reading gathered rows.
  cudaStream_t side = split ? a->reduce_stream : nullptr;
  const auto gather_async = [&](const Blocks& blocks, cudaEvent_t& done) -> cudaError_t {
    done = nullptr;
    if (!side) return gather(blocks, s);
    cudaEvent_t ready = events.make();
    done = events.make();
    if (!ready || !done || cudaEventRecord(ready, s) != cudaSuccess ||
        cudaStreamWaitEvent(side, ready, 0) != cudaSuccess)
      return cudaErrorUnknown;
    const cudaError_t status = gather(blocks, side);
    if (status != cudaSuccess) return status;
    return cudaEventRecord(done, side);
  };
  const auto wait = [&](cudaEvent_t done) -> cudaError_t {
    return done ? cudaStreamWaitEvent(s, done, 0) : cudaSuccess;
  };
  // Head-parallel from here on. WQ-B and the head norm of rows [r0, r0 + n).
  const auto q_rows = [&](int r0, int n, bool beside_collective) -> cudaError_t {
    if (n <= 0) return cudaSuccess;
    cudaError_t status = mirage_deepseek_v4_prefill_fp8_gemm_tuned(
        at(p.q_fp8, r0, 1024), a->wq_b, at(p.q, r0, heads * 1024), at(p.q_scale, r0, 8), a->wq_b_scale, n,
        heads * 512, 1024, 1024, heads * 512, 8, 0, beside_collective ? kBesideCollectiveCtas : 0, 0, 0, s);
    if (status == cudaSuccess)
      status = mirage_deepseek_v4_prefill_head_norm_rope_decode(at(p.q, r0, heads * 1024), heads, a->rope_table,
                                                                p0 + r0, n, s);
    return status;
  };
  // The split's first exchange (HC coefficients, Q latents, KV rows, Compressor
  // cache rows and final states) runs beside this rank's own WQ-B rows.
  cudaEvent_t exchanged_first = nullptr;
  if (split) MIRAGE_TRY(gather_async(exchanged, exchanged_first));
  MIRAGE_TRY(q_rows(own_lo, own, side != nullptr));
  mark();
  const int other_lo = split && rank == 0 ? rows0 : 0, other = split ? m - own : 0;
  if (split) {
    MIRAGE_TRY(wait(exchanged_first));
    for (const auto& step : after_exchange) MIRAGE_TRY(step());
    MIRAGE_TRY(q_rows(other_lo, other, false));
  }
  mark();
  if (ratio == 4) {
    // Score blocks of query rows: the buffer holds score_rows(M, capacity) rows
    // of `capacity` columns, so blocks of that many rows at stride
    // compressed_total (<= capacity) always fit. Default scorers: the decode's
    // R-idx scorer (indexer_score.h) or the built-in legacy one.
    const MirageV4IndexScorer scorer = a->index_scorer ? a->index_scorer
                                       : a->legacy    ? mirage_deepseek_v4_prefill_index_scorer_legacy
                                                      : mirage_v4_indexer_prefill_scorer;
    const int block = score_rows(m, a->compressed_capacity);
    for (int r0 = own_lo; r0 < own_hi && compressed_total > 0; r0 += block) {
      const int n = std::min(block, own_hi - r0);
      int* rows_lists = static_cast<int*>(p.lists) + static_cast<std::size_t>(r0) * p.width;
      if (!a->legacy && !a->index_scorer) {
        // R-idx: the decode's scores and lists in one launch (prefill_indexer.cu).
        MIRAGE_TRY(mirage_v4_prefill_indexer_fused(at(p.index_q, r0, 16384), at(p.index_w, r0, 128), a->index_cache,
                                                   compressed_total, p0 + r0, n, p.scores, compressed_total,
                                                   rows_lists, p.width, 128 + m, p.index_fused_scratch, s));
        continue;
      }
      MIRAGE_TRY(scorer(a->index_scorer_opaque,
                        static_cast<const __nv_bfloat16*>(p.index_q) + static_cast<std::size_t>(r0) * 8192,
                        static_cast<__nv_bfloat16*>(p.index_w) + static_cast<std::size_t>(r0) * 64,
                        a->index_cache, p.scores, compressed_total, compressed_total, p0 + r0, n, s));
      MIRAGE_TRY(mirage_deepseek_v4_prefill_index_lists(p.scores, compressed_total, compressed_total, p0 + r0, n,
                                                        rows_lists, p.width, 128 + m, a->legacy, s));
    }
  }
  mark();
  // Sparse lists (window entries, ratio-128 entries, lengths) of rows [r0, r0 +
  // n) and their sparse Attention; list entries address the whole chunk.
  const auto list_rows = [&](int r0, int n) -> cudaError_t {
    return decode_lists_rows(at(p.lists, r0, p.width * 4ULL), p.width, at(p.query_topk, r0, 4), p0, r0, n, ratio,
                             128 + m, a->legacy, s);
  };
  // Without an override the WO-A input quant (inverse RoPE + FP8 / UE8M0, the
  // frozen Triton kernel's arithmetic) runs in the sparse kernel's epilogue:
  // the BF16 attention output never goes to memory. Pad words of the scale
  // layout (tokens m .. padded - 1) are zeroed by the subset that ends at m.
  const bool fused_woa = !a->sparse_override && mirage_deepseek_v4_prefill_sparse_attention_woa;
  const auto attend = [&](int r0, int n) -> cudaError_t {
    if (n <= 0) return cudaSuccess;
    const void* q = at(p.q, r0, heads * 1024);
    void* o = at(p.o, r0, heads * 1024);
    const void* lists = at(p.lists, r0, p.width * 4ULL);
    const auto* lengths = static_cast<const int*>(at(p.query_topk, r0, 4));
    if (fused_woa)
      return mirage_deepseek_v4_prefill_sparse_attention_woa(
          a->attn_sink, kv_state, p.kv_rows, compressed, m, q, lists, p.width, p.width, lengths, n, a->woa_cos_sin,
          64, p0 + r0, at(p.woa_fp8, r0, heads / 8 * 4096), static_cast<int*>(p.woa_scale) + r0, p.padded,
          r0 + n == m ? p.padded - m : 0, s);
    if (a->sparse_override)
      return a->sparse_override(a->sparse_opaque, a->attn_sink, kv_state, p.kv_rows, compressed, m, o, q, lists,
                                p.width, p.width, lengths, n, s);
    if (mirage_deepseek_v4_prefill_sparse_attention)
      return mirage_deepseek_v4_prefill_sparse_attention(a->attn_sink, kv_state, p.kv_rows, compressed, m, o, q,
                                                         lists, p.width, p.width, lengths, n, s);
    return cudaErrorNotSupported;
  };
  // The split's second exchange (ratio 4: this rank's complete list rows) runs
  // beside this rank's own queries; the other rows' window entries and lengths
  // are then written locally again (the same values).
  MIRAGE_TRY(list_rows(own_lo, own));
  cudaEvent_t exchanged_lists = nullptr;
  if (split && ratio == 4)
    MIRAGE_TRY(gather_async({{p.lists, static_cast<std::size_t>(rows0) * p.width * 4}}, exchanged_lists));
  MIRAGE_TRY(attend(own_lo, own));
  mark();
  if (split) {
    MIRAGE_TRY(wait(exchanged_lists));
    MIRAGE_TRY(list_rows(other_lo, other));
    MIRAGE_TRY(attend(other_lo, other));
  }
  mark();
  // Chunk rows enter the ring after every query of the chunk has read it.
  MIRAGE_TRY(mirage_deepseek_v4_prefill_commit_window(kv_state, p.kv_rows, p0, m, s));
  mark();
  // WO-A (serving): frozen Triton inverse-RoPE + UE8M0 quant for M tokens, then
  // the block-scaled FP8 GEMM twin (4 local groups x 1024 x 4096).
  if (!fused_woa) {
    fill_positions<<<(m + 255) / 256, 256, 0, s>>>(static_cast<long long*>(p.positions), p0, m);
    MIRAGE_TRY(cudaGetLastError());
    CUdeviceptr input = reinterpret_cast<CUdeviceptr>(p.o), pos = reinterpret_cast<CUdeviceptr>(p.positions),
                rotary = reinterpret_cast<CUdeviceptr>(a->woa_cos_sin), aq = reinterpret_cast<CUdeviceptr>(p.woa_fp8),
                as = reinterpret_cast<CUdeviceptr>(p.woa_scale), null{};
    std::uint32_t tokens = static_cast<std::uint32_t>(m), o_token = static_cast<std::uint32_t>(heads * 512),
                  o_head = 512, cache_pos = 64, x_group = 4096,
                  x_token = static_cast<std::uint32_t>(heads / 8 * 4096),
                  s_group = static_cast<std::uint32_t>(8 * p.padded), s_k = static_cast<std::uint32_t>(p.padded);
    std::array<void*, 15> args{&input, &pos, &rotary, &aq, &as, &tokens, &o_token, &o_head, &cache_pos,
                               &x_group, &x_token, &s_group, &s_k, &null, &null};
    if (cuLaunchKernel(static_cast<CUfunction>(a->woa_quant_function), static_cast<unsigned>(p.padded),
                       static_cast<unsigned>(heads), 1, 128, 1, 1, 16, reinterpret_cast<CUstream>(s), args.data(),
                       nullptr) != CUDA_SUCCESS)
      return cudaErrorLaunchFailure;
  }
  // WO-A GEMM, WO-B, the attention all-reduce and the FFN-side HC in row
  // slices: with a reduce stream, slice i's all-reduce runs there while slice
  // i + 1's GEMMs run here, and slice i's HC follows once it is reduced. Slices
  // start at multiples of 4 rows (the packed UE8M0 scale words of 4 tokens);
  // per-row arithmetic is that of one launch over all rows.
  const bool overlap = a->all_reduce_bf16 && a->reduce_stream;
  const int slice_rows = overlap ? (std::max(a->reduce_slice_rows > 0 ? a->reduce_slice_rows : 512, 4) + 3) / 4 * 4
                                 : m;
  const int slices = (m + slice_rows - 1) / slice_rows;
  // The FFN-side HC of rows [t0, t0 + n): hc_post, HC(ffn) linear, coefficients
  // + pre + ffn_norm + act_quant.
  void* ffn_fp8 = a->ffn_fp8 ? a->ffn_fp8 : p.x_fp8;
  void* ffn_scale = a->ffn_scale ? a->ffn_scale : p.x_scale;
  const auto hc_ffn = [&](int t0, int n) -> cudaError_t {
    // hc_post + HC(ffn) + ffn_norm + act_quant in one pipelined launch
    // (prefill_hc.cu; same bytes). With an overlapped all-reduce in flight on
    // the reduce stream, leave SMs to its kernels: the persistent kernel owns
    // every SM it runs on (40 of 48, as prefill_hc.cuh recommends).
    return mirage_deepseek_v4_prefill_hc_post_ffn(
        at(p.attention_out, t0, 8192), at(a->hc_state, t0, 32768), at(p.post, t0, 16), at(p.comb, t0, 64),
        a->hc_ffn_fn, a->hc_ffn_scale, a->hc_ffn_base, a->ffn_norm, at(a->residual, t0, 32768), nullptr, nullptr,
        at(a->ffn_post, t0, 16), at(a->ffn_comb, t0, 64), at(a->ffn_input, t0, 8192), at(ffn_fp8, t0, 4096),
        at(ffn_scale, t0, 32), p.hc_scratch, n, overlap ? 40 : 0, s);
  };
  cudaEvent_t reduced = nullptr;  // the previous slice's all-reduce
  for (int i = 0; i < slices; ++i) {
    const int t0 = i * slice_rows, n = std::min(slice_rows, m - t0), n_padded = (n + 3) / 4 * 4;
    // WO-A: this slice's rows of the Triton output (its scale words keep the full
    // layout: group stride 8 * padded, word stride padded).
    e = mirage_deepseek_v4_prefill_wo_gemm_tuned(a->wo_a, 1024LL * 4096, a->wo_a_scale, 8192, 1024,
                                           at(p.woa_fp8, t0, heads / 8 * 4096), 4096, heads / 8 * 4096,
                                           static_cast<const int*>(p.woa_scale) + t0, 8LL * p.padded, p.padded,
                                           at(p.o_lora, t0, heads / 8 * 1024 * 2), 1024, heads / 8 * 1024, heads / 8,
                                           1024, n, 4096, 0, overlap ? kBesideCollectiveCtas : 0, 0, s);
    if (e != cudaSuccess) return e;
    if (!overlap) mark();
    // WO-B (serving): packed UE8M0 quant of the rank's K slice + block-scaled GEMM;
    // the slice's scale words [8][n padded] start at word 8 * t0.
    int* wob_scale = static_cast<int*>(p.wob_scale) + 8LL * t0;
    e = mirage_deepseek_v4_prefill_wo_quant_rows(at(p.o_lora, t0, heads / 8 * 1024 * 2), heads / 8 * 1024,
                                                 at(p.wob_fp8, t0, 4096), 4096, wob_scale, n, s);
    if (e == cudaSuccess)
      e = mirage_deepseek_v4_prefill_wo_gemm_tuned(a->wo_b, 0, a->wo_b_scale, 0, 4096, at(p.wob_fp8, t0, 4096), 0, 4096,
                                             wob_scale, 0, n_padded, at(p.attention_out, t0, 8192), 0, 4096, 1,
                                             4096, n, heads * 128, 0, overlap ? kBesideCollectiveCtas : 0, 0, s);
    if (e != cudaSuccess) return e;
    if (!overlap) {
      mark();
      if (a->all_reduce_bf16 &&
          !a->all_reduce_bf16(a->tp_opaque, p.attention_out, p.attention_out, static_cast<std::size_t>(m) * 4096, s))
        return cudaErrorUnknown;
      mark();
      MIRAGE_TRY(hc_ffn(0, m));
      mark();
      continue;
    }
    cudaEvent_t ready = events.make(), done = events.make();
    if (!ready || !done || cudaEventRecord(ready, s) != cudaSuccess ||
        cudaStreamWaitEvent(a->reduce_stream, ready, 0) != cudaSuccess ||
        !a->all_reduce_bf16(a->tp_opaque, at(p.attention_out, t0, 8192), at(p.attention_out, t0, 8192),
                            static_cast<std::size_t>(n) * 4096, a->reduce_stream) ||
        cudaEventRecord(done, a->reduce_stream) != cudaSuccess)
      return cudaErrorUnknown;
    if (reduced) {
      if (cudaStreamWaitEvent(s, reduced, 0) != cudaSuccess) return cudaErrorUnknown;
      e = hc_ffn(t0 - slice_rows, slice_rows);
      if (e != cudaSuccess) return e;
    }
    reduced = done;
  }
  if (overlap) {
    const int last = (slices - 1) * slice_rows;
    if (cudaStreamWaitEvent(s, reduced, 0) != cudaSuccess) return cudaErrorUnknown;
    MIRAGE_TRY(hc_ffn(last, m - last));
    for (int i = 0; i < 4; ++i) mark();
  }
#undef MIRAGE_TRY
  return cudaSuccess;
}

extern "C" cudaError_t mirage_deepseek_v4_prefill_attention_node(const MirageV4PrefillNodeV1* n,
                                                                 cudaStream_t s) {
  if (!n || !n->operands || !n->states || n->rank < 0 || n->rank > 1 ||
      (n->ratio != 0 && n->ratio != 4 && n->ratio != 128))
    return cudaErrorInvalidValue;
  const int extra = n->ratio == 4 ? 32 : n->ratio == 128 ? 25 : 20;  // WO-A scale, cos/sin
  if (n->operand_count != extra + 2) return cudaErrorInvalidValue;
  const auto op = [&](int index) { return static_cast<const unsigned char*>(n->operands[index]); };
  const auto rank = static_cast<std::size_t>(n->rank);
  MirageV4PrefillAttentionV1 a{};
  a.ratio = n->ratio;
  a.rows = n->rows;
  a.position = n->position;
  a.local_heads = 32;
  a.hc_state = n->hc_state;
  a.ffn_input = n->ffn_input;
  a.ffn_fp8 = n->ffn_fp8;
  a.ffn_scale = n->ffn_scale;
  a.residual = n->residual;
  a.ffn_post = n->ffn_post;
  a.ffn_comb = n->ffn_comb;
  a.hc_attn_fn = reinterpret_cast<const float*>(op(0));
  a.hc_attn_scale = reinterpret_cast<const float*>(op(1));
  a.hc_attn_base = reinterpret_cast<const float*>(op(2));
  a.attn_norm = op(3);
  a.wqkv_a = op(4);  // WKV rows and scales follow WQ-A's (the Plugin checks it)
  a.wqkv_a_scale = op(5);
  a.q_norm = op(6);
  a.wq_b = op(7) + rank * 32 * 512 * 1024;
  a.wq_b_scale = op(8) + rank * 128 * 8;
  a.kv_norm = op(11);
  a.attn_sink = reinterpret_cast<const float*>(op(12)) + rank * 32;
  a.wo_a = op(13) + rank * 16777216;
  a.wo_a_scale = reinterpret_cast<const int*>(op(extra) + rank * 131072);
  a.wo_b = op(14) + rank * 16777216;
  a.wo_b_scale = reinterpret_cast<const int*>(op(15) + rank * 131072);
  a.woa_cos_sin = reinterpret_cast<const float*>(op(extra + 1));
  a.woa_quant_function = n->woa_quant_function;
  a.hc_ffn_fn = reinterpret_cast<const float*>(op(16));
  a.hc_ffn_scale = reinterpret_cast<const float*>(op(17));
  a.hc_ffn_base = reinterpret_cast<const float*>(op(18));
  a.ffn_norm = op(19);
  a.kv_state = n->states[0];
  a.compressed_capacity = n->compressed_capacity;
  if (n->ratio) {
    a.compressor_ape = reinterpret_cast<const float*>(op(20));
    a.compressor_norm = op(21);
    a.compressor_wkv = op(22);
    a.compressor_wgate = op(23);
    a.compressor_kv_state = static_cast<float*>(n->states[1]);
    a.compressor_score_state = static_cast<float*>(n->states[2]);
    a.rope_table = reinterpret_cast<const float*>(op(n->ratio == 4 ? 28 : 24));
  }
  if (n->ratio == 4) {
    a.index_ape = reinterpret_cast<const float*>(op(24));
    a.index_norm = op(25);
    a.index_wkv = op(26);
    a.index_wgate = op(27);
    a.index_wq_b = op(29);
    a.index_wq_b_scale = op(30);
    a.index_weights_proj = op(31);
    a.index_kv_state = static_cast<float*>(n->states[3]);
    a.index_score_state = static_cast<float*>(n->states[4]);
    a.index_cache = n->states[5];
  }
  a.workspace = n->workspace;
  a.workspace_bytes = n->workspace_bytes;
  a.all_reduce_bf16 = n->all_reduce_bf16;
  a.tp_opaque = n->tp_opaque;
  a.index_scorer = n->index_scorer;
  a.index_scorer_opaque = n->index_scorer_opaque;
  a.legacy = n->legacy;
  a.all_gather = n->all_gather;
  a.gather_opaque = n->gather_opaque;
  a.tp_rank = n->rank;
  a.split_min_rows = n->split_min_rows;
  a.reduce_stream = n->reduce_stream;
  a.reduce_slice_rows = n->reduce_slice_rows;
  return mirage_deepseek_v4_prefill_attention(&a, s);
}

extern "C" cudaError_t mirage_deepseek_v4_prefill_index_scorer_legacy(void*, const void* q, void* weights,
                                                                      const void* cache, void* scores,
                                                                      int score_stride, int columns,
                                                                      int position_base, int rows,
                                                                      cudaStream_t stream) {
  cudaError_t e = mirage_deepseek_v4_prefill_index_weights(weights, rows, stream);
  if (e != cudaSuccess) return e;
  // mode 0: the legacy scored-indices epilogue (sequential head sum, fmaxf relu).
  return mirage_deepseek_v4_prefill_index_scores(q, weights, cache, scores, score_stride, columns, position_base,
                                                 rows, 0, 0, stream);
}

extern "C" cudaError_t mirage_deepseek_v4_prefill_index_scorer(void*, const void* q, void* weights,
                                                               const void* cache, void* scores,
                                                               int score_stride, int columns,
                                                               int position_base, int rows,
                                                               cudaStream_t stream) {
  cudaError_t e = mirage_deepseek_v4_prefill_index_weights(weights, rows, stream);
  if (e != cudaSuccess) return e;
  // mode 1: the head-sum tree of each query's own visible count.
  return mirage_deepseek_v4_prefill_index_scores(q, weights, cache, scores, score_stride, columns, position_base,
                                                 rows, 1, 0, stream);
}
