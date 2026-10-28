// Layer entry of the V4.1 prefill attention side (module V5): one TP rank,
// one span of M rows (prefill_v41.hpp). Composes the M-row launchers of
// prefill_*_v41.cu; every step names the C1 decode operation it reproduces
// (src/plugin.cpp launch_resident, tokens == 1).
#include "prefill_common_v41.cuh"
#include "prefill_internal_v41.hpp"
#include "mirage/backends/deepseek_v41_ffn/decode_twins_v41.h"

#include "deepseek_v41_ffn_csa2.hpp"
#include "deepseek_v41_ffn_glue.hpp"
#include "deepseek_v41_ffn_index_q.hpp"
#include "deepseek_v41_ffn_kv.hpp"
#include "deepseek_v41_ffn_mhc.hpp"
#include "deepseek_v41_ffn_q_a.hpp"
#include "deepseek_v41_ffn_q_b.hpp"
#include "deepseek_v41_ffn_quant_compressed_kv_inplace.hpp"
#include "deepseek_v41_ffn_quant_hidden.hpp"
#include "deepseek_v41_ffn_quant_index_k_inplace.hpp"
#include "deepseek_v41_ffn_quant_kv_inplace.hpp"
#include "deepseek_v41_ffn_quant_o_lora.hpp"
#include "deepseek_v41_ffn_quant_q_lora.hpp"
#include "deepseek_v41_ffn_wo_b.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace mirage_v41_prefill {
namespace e = mirage::backends::deepseek_v41_ffn::embedded;

namespace {
std::atomic<StageMarker> stage_marker{nullptr};
std::atomic<void*> stage_marker_user{nullptr};
}  // namespace
void set_stage_marker(StageMarker marker, void* user) noexcept {
  stage_marker_user.store(user, std::memory_order_relaxed);
  stage_marker.store(marker, std::memory_order_release);
}
void mark_stage(const char* stage, cudaStream_t stream) noexcept {
  if (const StageMarker marker = stage_marker.load(std::memory_order_acquire))
    marker(stage_marker_user.load(std::memory_order_relaxed), stage, stream);
}

// ------------------------------------------------------------ cubin launchers
cudaError_t act_quant(CUfunction function, const void* input, void* output, void* scale, int groups, int rows,
                      cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  CUdeviceptr in = reinterpret_cast<CUdeviceptr>(input), out = reinterpret_cast<CUdeviceptr>(output),
              s = reinterpret_cast<CUdeviceptr>(scale);
  int m = rows;
  std::array<void*, 4> arguments{&s, &in, &out, &m};
  return cuLaunchKernel(function, static_cast<unsigned>((rows + 31) / 32), static_cast<unsigned>(groups), 1, 128, 1,
                        1, 2048, reinterpret_cast<CUstream>(stream), arguments.data(), nullptr) == CUDA_SUCCESS
             ? cudaSuccess
             : cudaErrorLaunchFailure;
}

// A1c: span rows (<= span_twin_rows()) of the quant_hidden / quant_q_lora /
// quant_kv_inplace cubins on the decode's act_quant twins
// (decode_twins_v41.cu: bit-identical to these cubins, gated in
// v41_decode_twins_test). The twins are programmatic launches that release
// their dependents at entry, so the next FP8 GEMV issues its weights early.
// MIRAGE_V41_SPAN_ACT_QUANT_TWIN=0: the cubins.
bool span_act_quant_twin_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("MIRAGE_V41_SPAN_ACT_QUANT_TWIN");
    return value == nullptr || value[0] != '0';
  }();
  return enabled;
}
// A1d: MIRAGE_V41_SPAN_QKV_SPLIT (unset or 1 = on, 0 = the replicated q_a /
// kv). Read per call (a gate compares both in one process; equal on every rank).
bool qkv_split_enabled() {
  const char* value = std::getenv("MIRAGE_V41_SPAN_QKV_SPLIT");
  return value == nullptr || value[0] != '0';
}
cudaError_t act_quant_span(const MirageV41Prefill& k, CUfunction function, const void* input, void* output,
                           void* scale, int groups, int rows, cudaStream_t stream) {
  if (rows > 0 && rows <= span_twin_rows() && span_act_quant_twin_enabled()) {
    cudaError_t status = cudaErrorInvalidValue;
    if (function == k.act_kv_inplace && input == output)
      status = mirage_v41_act_quant_inplace(output, scale, rows, groups * 32, stream);
    else if (function == k.act_hidden || function == k.act_q_lora)
      status = mirage_v41_act_quant(input, output, scale, rows, groups * 32, stream);
    if (status != cudaErrorInvalidValue) return status;
  }
  return act_quant(function, input, output, scale, groups, rows, stream);
}

cudaError_t fp8_gemm(CUfunction function, const void* a, const void* b, void* c, const void* a_scale,
                     const void* b_scale, int tiles, int rows, cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  CUdeviceptr pa = reinterpret_cast<CUdeviceptr>(a), pb = reinterpret_cast<CUdeviceptr>(b),
              pc = reinterpret_cast<CUdeviceptr>(c), sa = reinterpret_cast<CUdeviceptr>(a_scale),
              sb = reinterpret_cast<CUdeviceptr>(b_scale);
  int m = rows;
  std::array<void*, 6> arguments{&pa, &pb, &pc, &sa, &sb, &m};
  return cuLaunchKernel(function, static_cast<unsigned>(tiles), static_cast<unsigned>((rows + 31) / 32), 1, 128, 1,
                        1, 10240, reinterpret_cast<CUstream>(stream), arguments.data(), nullptr) == CUDA_SUCCESS
             ? cudaSuccess
             : cudaErrorLaunchFailure;
}

cudaError_t hc_pre(const MirageV41Prefill& k, const void* hc, const float* pre, void* out, int rows,
                   cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  CUdeviceptr in = reinterpret_cast<CUdeviceptr>(hc), p = reinterpret_cast<CUdeviceptr>(pre),
              o = reinterpret_cast<CUdeviceptr>(out);
  std::array<void*, 3> arguments{&in, &p, &o};
  // glue.cu kernels start with MIRAGE_V41_PDL_ENTRY (A1: programmatic launch).
  return pdl_launch_driver(k.hc_pre, 20, static_cast<unsigned>(rows), 256, 0, stream, arguments.data());
}

// x = rmsnorm(hc_pre(hc, pre)) (5120 elements): P2's one-pass twin, or the glue
// pair with MIRAGE_V41_PREFILL_HC_PRE_NORM=0 (read per call; the same bits).
cudaError_t rmsnorm(const MirageV41Prefill& k, const void* in, const void* weight, void* out, int elements,
                    int rows, cudaStream_t stream);
bool hc_pre_norm_enabled() {
  const char* fused = std::getenv("MIRAGE_V41_PREFILL_HC_PRE_NORM");
  return fused == nullptr || fused[0] != '0';
}
// P2: rows per mHC chunk (MIRAGE_V41_PREFILL_MHC_CHUNK, default 256, rounded
// down to the mixes' 32-row group; 0 = the whole span at once). Each side of
// the layer runs its row-local mHC kernels chunk by chunk, so the kernels after
// the first one read the chunk's ~10 MB of hc from L2 (24 MB) instead of DRAM.
// Only with both fused paths on (the opt-outs restore the unchunked sequence).
int mhc_chunk_rows(int rows) {
  if (!mhc_fused_enabled() || !hc_pre_norm_enabled()) return 0;
  const char* value = std::getenv("MIRAGE_V41_PREFILL_MHC_CHUNK");
  const int chunk = value == nullptr ? 256 : std::atoi(value) / 32 * 32;
  return chunk <= 0 || chunk >= rows ? 0 : chunk;
}
cudaError_t hc_pre_norm(const MirageV41Prefill& k, const void* hc, const float* pre, const void* weight, void* out,
                        int rows, cudaStream_t stream) {
  if (hc_pre_norm_enabled()) {
    const cudaError_t status = hc_pre_norm(hc, pre, weight, out, rows, stream);
    if (status != cudaErrorInvalidValue) {
      mark_stage("hc_pre_norm", stream);
      return status;
    }
  }
  cudaError_t status = hc_pre(k, hc, pre, out, rows, stream);
  if (status != cudaSuccess) return status;
  mark_stage("hc_pre", stream);
  status = rmsnorm(k, out, weight, out, 5120, rows, stream);
  if (status == cudaSuccess) mark_stage("hc_pre_norm", stream);
  return status;
}

cudaError_t rmsnorm(const MirageV41Prefill& k, const void* in, const void* weight, void* out, int elements,
                    int rows, cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  CUdeviceptr pi = reinterpret_cast<CUdeviceptr>(in), pw = reinterpret_cast<CUdeviceptr>(weight),
              po = reinterpret_cast<CUdeviceptr>(out);
  int n = elements;
  std::array<void*, 4> arguments{&pi, &pw, &po, &n};
  // The decode's tokens == 1 geometry: one CTA of 512 x 1 threads per row.
  return pdl_launch_driver(k.rmsnorm, static_cast<unsigned>(rows), 1, 512, 0, stream, arguments.data());
}

// ------------------------------------------------------------------- RoPE twins
namespace {

// glue deepseek_v41_rope (table) / deepseek_v41_base_rope (Table = false) per pair.
template <bool Table>
__device__ __forceinline__ void rotate_pair(float real, float imag, int pair, int position, const float* table,
                                            bool inverse, unsigned short& out_re, unsigned short& out_im) {
  float cosine, sine;
  if constexpr (Table) {
    cosine = table[(static_cast<std::size_t>(position) * 32 + pair) * 2];
    sine = table[(static_cast<std::size_t>(position) * 32 + pair) * 2 + 1];
  } else {
    const float frequency = 1.0F / powf(10000.0F, static_cast<float>(pair) / 32.0F);
    const float phase = __fmul_rn(static_cast<float>(position), frequency);
    sincosf(phase, &sine, &cosine);
  }
  if (inverse) sine = -sine;
  out_re = bf16_bits(fmaf(real, cosine, __fmul_rn(-imag, sine)));
  out_im = bf16_bits(fmaf(imag, cosine, __fmul_rn(real, sine)));
}

// One thread per 8-element vector of a head; grid.y = row. Copy mode visits
// all 64 vectors of each head, in-place mode the 8 RoPE vectors (dims 448..511).
template <bool Table>
__global__ void rope_kernel(const __nv_bfloat16* in, long long ld_in, long long chunk_in, __nv_bfloat16* out,
                            long long ld_out, long long chunk_out, int heads, const float* table, int p0, int step,
                            int inverse, int copy_all) {
  MIRAGE_V41_PDL_ENTRY();
  const int per_head = copy_all ? 64 : 8;
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= heads * per_head) return;
  const int row = static_cast<int>(blockIdx.y);
  const int head = index / per_head;
  const int vector = copy_all ? index % per_head : 56 + index % per_head;
  const std::size_t in_offset = static_cast<std::size_t>(head / 16) * chunk_in +
                                static_cast<std::size_t>(row) * ld_in + (head % 16) * 512 + vector * 8;
  const std::size_t out_offset = static_cast<std::size_t>(head / 16) * chunk_out +
                                 static_cast<std::size_t>(row) * ld_out + (head % 16) * 512 + vector * 8;
  uint4 v = *reinterpret_cast<const uint4*>(in + in_offset);
  if (vector >= 56) {
    const int position = p0 + row * step;
    unsigned words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int pair = (vector - 56) * 4 + i;
      unsigned short re, im;
      rotate_pair<Table>(bf_lo(words[i]), bf_hi(words[i]), pair, position, table, inverse != 0, re, im);
      words[i] = static_cast<unsigned>(re) | (static_cast<unsigned>(im) << 16);
    }
    v = make_uint4(words[0], words[1], words[2], words[3]);
  }
  *reinterpret_cast<uint4*>(out + out_offset) = v;
}

// glue deepseek_v41_index_rope: dims 64..127 of heads of 128.
__global__ void index_rope_kernel(__nv_bfloat16* values, int heads, const float* table, int p0, int step,
                                  int period, long long period_stride) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= heads * 32) return;
  const int row = static_cast<int>(blockIdx.y);
  const int head = index / 32, pair = index % 32;
  const int position = p0 + row % period * step;
  const std::size_t offset = static_cast<std::size_t>(row / period) * static_cast<std::size_t>(period_stride) +
                             static_cast<std::size_t>(row % period) * heads * 128 + head * 128 + 64 + pair * 2;
  const float real = __bfloat162float(values[offset]);
  const float imag = __bfloat162float(values[offset + 1]);
  const float cosine = table[(static_cast<std::size_t>(position) * 32 + pair) * 2];
  const float sine = table[(static_cast<std::size_t>(position) * 32 + pair) * 2 + 1];
  values[offset] = __float2bfloat16_rn(fmaf(real, cosine, __fmul_rn(-imag, sine)));
  values[offset + 1] = __float2bfloat16_rn(fmaf(imag, cosine, __fmul_rn(real, sine)));
}

__global__ void copy_rows(const uint4* __restrict__ in, uint4* __restrict__ out, long long count) {
  MIRAGE_V41_PDL_ENTRY();
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) out[i] = in[i];
}

}  // namespace

cudaError_t rope_rows(const void* in, long long ld_in, long long chunk_in, void* out, long long ld_out,
                      long long chunk_out, int heads, const float* table, int p0, int step, int rows, bool inverse,
                      cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  const bool copy_all = in != out || ld_in != ld_out || chunk_in != chunk_out;
  const int threads = heads * (copy_all ? 64 : 8);
  const dim3 grid(static_cast<unsigned>((threads + 255) / 256), static_cast<unsigned>(rows));
  if (table != nullptr)
    pdl_launch(rope_kernel<true>, dim3(grid), dim3(256), 0, stream, static_cast<const __nv_bfloat16*>(in), ld_in,
               chunk_in, static_cast<__nv_bfloat16*>(out), ld_out, chunk_out, heads, table, p0, step, inverse ? 1 : 0,
               copy_all ? 1 : 0);
  else
    pdl_launch(rope_kernel<false>, dim3(grid), dim3(256), 0, stream, static_cast<const __nv_bfloat16*>(in), ld_in,
               chunk_in, static_cast<__nv_bfloat16*>(out), ld_out, chunk_out, heads, table, p0, step, inverse ? 1 : 0,
               copy_all ? 1 : 0);
  return cudaGetLastError();
}

cudaError_t index_rope_rows(void* values, int heads, const float* table, int p0, int step, int rows,
                            cudaStream_t stream, int period, long long period_stride) {
  if (rows <= 0) return cudaSuccess;
  if (period <= 0) period = rows;
  if (period_stride <= 0) period_stride = static_cast<long long>(period) * heads * 128;
  const dim3 grid(static_cast<unsigned>((heads * 32 + 255) / 256), static_cast<unsigned>(rows));
  pdl_launch(index_rope_kernel, dim3(grid), dim3(256), 0, stream, static_cast<__nv_bfloat16*>(values), heads, table,
             p0, step, period, period_stride);
  return cudaGetLastError();
}

namespace {

// ------------------------------------------------------------- layer geometry
struct LayerKind {
  int ratio;             // 0 window, 2, 1
  bool kv_source, index_source, candidate_source, uses_candidates;
};
LayerKind layer_kind(int layer) {
  LayerKind kind{};
  kind.ratio = layer < 2 ? 0 : layer < 20 ? 2 : 1;
  kind.kv_source = layer == 2 || layer == 8 || layer == 14 || layer == 20;
  kind.index_source = kind.kv_source || layer == 24 || layer == 28 || layer == 32 || layer == 36;
  kind.candidate_source = layer == 20;
  kind.uses_candidates = layer == 24 || layer == 28 || layer == 32 || layer == 36;
  return kind;
}

// Workspace carve (256-byte aligned regions; sizes for up to `rows` rows).
struct Layout {
  std::size_t x, x_fp8, x_scale, mhc, attn_pre, attn_post, attn_comb, kv_scale, window, q_a, q_fp8, q_scale, q, qc,
      index_q, index_scale, weights, compressor, compressor_scale, indices, o_lora, o_fp8, o_scale, partial, scores,
      counts, block_counts, candidate_scratch, topk_scratch, gemm, qkv, total;
};
std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t{255}; }
Layout layout(int layer, int rows) {
  const LayerKind kind = layer_kind(layer);
  const auto r = static_cast<std::size_t>(rows);
  Layout l{};
  std::size_t at = 0;
  auto take = [&](std::size_t bytes) {
    const std::size_t offset = at;
    at = align256(at + bytes);
    return offset;
  };
  l.x = take(r * 5120 * 2);              // later: attention output (bf16 [rows][5120])
  l.x_fp8 = take(r * 5120);
  l.x_scale = take(r * 160);
  l.mhc = take(mhc_scratch_floats(rows) * 4);
  l.attn_pre = take(r * 4 * 4);
  l.attn_post = take(r * 4 * 4);
  l.attn_comb = take(r * 16 * 4);
  l.kv_scale = take(r * 16);
  l.window = take((128 + r) * 1024);
  l.q_a = take(r * 1280 * 2);
  l.q_fp8 = take(r * 1280);
  l.q_scale = take(r * 40);
  l.q = take(r * 16384 * 2);             // later: chunk-major attention output o (sized for 32 heads)
  l.qc = take(r * 16384 * 2);            // later: WO-B partial fp32
  // Index q / scales / weights of every share for the rows one rank owns (S5;
  // the world-2 owned count bounds world 4's, and both shares layouts fit).
  const auto owned = static_cast<std::size_t>(indexer_owned_rows(rows, 2));
  l.index_q = kind.index_source ? take(2 * owned * 2048 * 2) : at;
  l.index_scale = kind.index_source ? take(2 * owned * 16 * 4) : at;
  l.weights = kind.index_source ? take(2 * owned * 16 * 2) : at;
  l.compressor = kind.kv_source && kind.ratio == 2 ? take(r * 2 * 512 * 4) : at;
  l.compressor_scale = kind.kv_source ? take(r * 32) : at;
  l.indices = take(sparse_scratch_bytes(rows));
  l.o_lora = take(r * 4096 * 2);
  l.o_fp8 = take(r * 4096);
  l.o_scale = take(r * 128);
  l.partial = take(r * 5120 * 2);
  l.scores = kind.index_source ? take(indexer_scores_bytes(rows)) : at;  // then the lists gather staging
  l.counts = kind.index_source ? take(owned * 4) : at;
  l.block_counts = kind.index_source ? take(owned * 4) : at;
  l.candidate_scratch = kind.candidate_source ? take(kMirageV41CandidateScratchBytes) : at;
  l.topk_scratch = kind.index_source ? take(kMirageV41TopkScratchBytes) : at;
  l.gemm = take(fp8_gemm_scratch_bytes(rows, 5120));  // the largest K (q_a / kv)
  // A1d: the TP4 q_a / kv split slots of spans ([4][slot]; 0 above the twin rows).
  l.qkv = take(rows <= kSpanTwinMaxRows ? 4 * qkv_split_slot_bytes(rows) : 0);
  l.total = at;
  return l;
}

// ---- P1a: the deferred tail's buffer (MirageV41AttentionDefer) for `rows`
// full rows: the [4][rows][5120] BF16 gather staging (wo()'s rank-major
// layout), the folded [rows][5120] BF16 attention output, the attention mixes
// (pre [rows][4], post [rows][4], comb [rows][16] FP32) and the FFN mixes'
// scratch (mhc_scratch_floats(rows)).
struct DeferLayout {
  std::size_t staging, out, pre, post, comb, mhc, total;
};
DeferLayout defer_layout(int rows) {
  const auto r = static_cast<std::size_t>(rows);
  DeferLayout d{};
  std::size_t at = 0;
  auto take = [&](std::size_t bytes) {
    const std::size_t offset = at;
    at = align256(at + bytes);
    return offset;
  };
  d.staging = take(4 * r * 5120 * 2);
  d.out = take(r * 5120 * 2);
  d.pre = take(r * 4 * 4);
  d.post = take(r * 4 * 4);
  d.comb = take(r * 16 * 4);
  d.mhc = take(mhc_scratch_floats(rows) * 4);
  d.total = at;
  return d;
}

// ---- rollback journal of a verify span (prefill_v41.hpp)
struct JournalLayout {
  std::size_t ring, kv, index, tails, projections, total;
  int compressed;  // compressed rows the span can complete
};
__host__ __device__ inline JournalLayout journal_layout(int ratio, bool kv_source, int rows) {
  auto align = [](std::size_t v) { return (v + 255) & ~std::size_t{255}; };
  JournalLayout j{};
  const auto r = static_cast<std::size_t>(rows);
  j.compressed = kv_source ? (ratio == 2 ? rows / 2 + 1 : rows) : 0;
  const bool tails = kv_source && ratio == 2;
  j.ring = 0;
  j.kv = align(r * 1024);
  j.index = align(j.kv + static_cast<std::size_t>(j.compressed) * 1024);
  j.tails = align(j.index + static_cast<std::size_t>(j.compressed) * 256);
  j.projections = align(j.tails + (tails ? 2 * 2 * 512 * 4 : 0));
  j.total = align(j.projections + (tails ? r * 2 * 512 * 4 : 0));
  return j;
}
struct JournalArgs {
  int ratio, p0, rows, accepted;  // accepted: restore only
  bool kv_source;
  uint4* ring;                    // bf16 [128][512]
  uint4* kv;                      // bf16 [capacity][512]
  uint4* index;                   // bf16 [capacity][128]
  float* kv_tail;
  float* score_tail;
  unsigned char* journal;
};
// Compressed rows the span completes: [first, first + count).
__host__ __device__ inline void journal_compressed(const JournalArgs& a, int* first, int* count) {
  if (a.ratio == 2) {
    *first = a.p0 / 2;
    *count = (a.p0 + a.rows) / 2 - *first;
  } else {
    *first = a.p0;
    *count = a.rows;
  }
}
// One CTA per ring row, per compressed row, and one for the tails; save copies
// state -> journal, restore journal -> state for what rows >= accepted wrote.
template <bool kRestore>
__global__ void __launch_bounds__(256) journal_kernel(JournalArgs a) {
  MIRAGE_V41_PDL_ENTRY();
  const JournalLayout l = journal_layout(a.ratio, a.kv_source, a.rows);
  const int b = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
  auto copy = [&](uint4* state, uint4* saved, int vectors) {
    for (int v = t; v < vectors; v += 256) {
      if (kRestore) state[v] = saved[v];
      else saved[v] = state[v];
    }
  };
  if (b < a.rows) {  // ring slot of span row b
    if (kRestore && b < a.accepted) return;
    copy(a.ring + static_cast<std::size_t>((a.p0 + b) % 128) * 64,
         reinterpret_cast<uint4*>(a.journal + l.ring) + static_cast<std::size_t>(b) * 64, 64);
    return;
  }
  if (b < a.rows + l.compressed) {  // compressed row first + i (KV sources)
    int first = 0, count = 0;
    journal_compressed(a, &first, &count);
    const int i = b - a.rows, j = first + i;
    if (i >= count) return;
    const int written_at = (j + 1) * a.ratio - 1;  // the position that completes row j
    if (kRestore && written_at < a.p0 + a.accepted) return;
    copy(a.kv + static_cast<std::size_t>(j) * 64, reinterpret_cast<uint4*>(a.journal + l.kv) + static_cast<std::size_t>(i) * 64,
         64);
    copy(a.index + static_cast<std::size_t>(j) * 16,
         reinterpret_cast<uint4*>(a.journal + l.index) + static_cast<std::size_t>(i) * 16, 16);
    return;
  }
  if (!(a.kv_source && a.ratio == 2)) return;
  // Ratio-2 tails: slot s = the projections of the latest position with parity s.
  auto* pre = reinterpret_cast<float*>(a.journal + l.tails);  // kv [2][512], score [2][512]
  if (!kRestore) {
    for (int e = t; e < 1024; e += 256) {
      pre[e] = a.kv_tail[e];
      pre[1024 + e] = a.score_tail[e];
    }
    return;
  }
  const auto* projections = reinterpret_cast<const float*>(a.journal + l.projections);  // kv [rows][512], score
  const int last = a.p0 + a.accepted - 1;
  for (int e = t; e < 1024; e += 256) {
    const int slot = e / 512, column = e % 512;
    const int q = ((last % 2) + 2) % 2 == slot ? last : last - 1;
    if (q >= a.p0) {
      a.kv_tail[e] = projections[static_cast<std::size_t>(q - a.p0) * 512 + column];
      a.score_tail[e] = projections[static_cast<std::size_t>(a.rows + q - a.p0) * 512 + column];
    } else {
      a.kv_tail[e] = pre[e];
      a.score_tail[e] = pre[1024 + e];
    }
  }
}
JournalArgs journal_args(const MirageV41PrefillAttentionV1& a, const LayerKind& kind) {
  JournalArgs j{};
  j.ratio = kind.ratio;
  j.p0 = a.position;
  j.rows = a.rows;
  j.kv_source = kind.kv_source;
  j.ring = static_cast<uint4*>(a.window);
  j.kv = static_cast<uint4*>(a.kv_cache);
  j.index = static_cast<uint4*>(a.index_cache);
  j.kv_tail = a.kv_tail;
  j.score_tail = a.score_tail;
  j.journal = static_cast<unsigned char*>(a.journal);
  return j;
}
bool journal_valid(const MirageV41PrefillAttentionV1& a, const LayerKind& kind) {
  if (a.journal == nullptr || a.rows <= 0 || a.rows > kMirageV41JournalMaxRows || a.window == nullptr ||
      (reinterpret_cast<std::uintptr_t>(a.journal) & 255) != 0 ||
      a.journal_bytes < journal_layout(kind.ratio, kind.kv_source, a.rows).total)
    return false;
  if (kind.kv_source && (a.kv_cache == nullptr || a.index_cache == nullptr)) return false;
  return !(kind.kv_source && kind.ratio == 2 && (a.kv_tail == nullptr || a.score_tail == nullptr));
}
cudaError_t launch_journal(const JournalArgs& j, bool restore, cudaStream_t stream) {
  const unsigned blocks = static_cast<unsigned>(j.rows + journal_layout(j.ratio, j.kv_source, j.rows).compressed + 1);
  if (restore) pdl_launch(journal_kernel<true>, dim3(blocks), dim3(256), 0, stream, j);
  else pdl_launch(journal_kernel<false>, dim3(blocks), dim3(256), 0, stream, j);
  return cudaGetLastError();
}

__global__ void commit_ring(const uint4* __restrict__ combined, uint4* __restrict__ ring, int p0, int first_row,
                            int rows) {
  MIRAGE_V41_PDL_ENTRY();
  // Slot s <- the newest span row r in [first_row, rows) with (p0 + r) % 128 == s.
  const int vector = static_cast<int>(threadIdx.x);  // 64 x 16 B per row
  const int slot = static_cast<int>(blockIdx.x);
  const int last = p0 + rows - 1;
  const int position = last - ((last - slot) % 128 + 128) % 128;
  if (position < p0 + first_row) return;
  ring[static_cast<std::size_t>(slot) * 64 + vector] =
      combined[static_cast<std::size_t>(128 + position - p0) * 64 + vector];
}

// ---- J2: joint verify spans of several banks (mirage_v41_prefill_attention_banks)
constexpr int kMaxBanks = kMirageV41AttentionMaxBanks;
// Kernel parameter: bank b owns rows [begin[b], begin[b + 1]) at positions
// p0[b] + (row - begin[b]). Every array index below is a compile-time
// constant (unrolled selection), so nothing spills to local memory.
struct BankRows {
  int count;
  int begin[kMaxBanks + 1];
  int p0[kMaxBanks];
};
__device__ __forceinline__ int bank_of(const BankRows& banks, int row) {
  int bank = 0;
#pragma unroll
  for (int j = 1; j < kMaxBanks; ++j)
    if (j < banks.count && row >= banks.begin[j]) bank = j;
  return bank;
}
template <class T>
__device__ __forceinline__ T select_bank(const T (&values)[kMaxBanks], int bank) {
  T value = values[0];
#pragma unroll
  for (int j = 1; j < kMaxBanks; ++j)
    if (j == bank) value = values[j];
  return value;
}
__device__ __forceinline__ int select_int(const int (&values)[kMaxBanks + 1], int bank) {
  int value = values[0];
#pragma unroll
  for (int j = 1; j <= kMaxBanks; ++j)
    if (j == bank) value = values[j];
  return value;
}

// rope_kernel's in-place mode (dims 448..511 of each head) with each row at its
// bank's position: the same rotate_pair per element.
template <bool Table>
__global__ void rope_banks_kernel(__nv_bfloat16* values, long long ld, long long chunk, int heads, const float* table,
                                  BankRows banks, int inverse) {
  MIRAGE_V41_PDL_ENTRY();
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= heads * 8) return;
  const int row = static_cast<int>(blockIdx.y);
  const int head = index / 8;
  const int vector = 56 + index % 8;
  const std::size_t offset = static_cast<std::size_t>(head / 16) * chunk + static_cast<std::size_t>(row) * ld +
                             (head % 16) * 512 + vector * 8;
  uint4 v = *reinterpret_cast<const uint4*>(values + offset);
  const int bank = bank_of(banks, row);
  const int position = select_bank(banks.p0, bank) + (row - select_int(banks.begin, bank));
  unsigned words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int pair = (vector - 56) * 4 + i;
    unsigned short re, im;
    rotate_pair<Table>(bf_lo(words[i]), bf_hi(words[i]), pair, position, table, inverse != 0, re, im);
    words[i] = static_cast<unsigned>(re) | (static_cast<unsigned>(im) << 16);
  }
  *reinterpret_cast<uint4*>(values + offset) = make_uint4(words[0], words[1], words[2], words[3]);
}
cudaError_t rope_banks(void* values, long long ld, long long chunk, int heads, const float* table,
                       const BankRows& banks, int rows, bool inverse, cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  const dim3 grid(static_cast<unsigned>((heads * 8 + 255) / 256), static_cast<unsigned>(rows));
  if (table != nullptr)
    pdl_launch(rope_banks_kernel<true>, dim3(grid), dim3(256), 0, stream, static_cast<__nv_bfloat16*>(values), ld,
               chunk, heads, table, banks, inverse ? 1 : 0);
  else
    pdl_launch(rope_banks_kernel<false>, dim3(grid), dim3(256), 0, stream, static_cast<__nv_bfloat16*>(values), ld,
               chunk, heads, table, banks, inverse ? 1 : 0);
  return cudaGetLastError();
}

// The banks' combined windows, back to back: bank b's [128 + rows_b][512] at
// row 128 b + begin[b] (its ring copy, then its span rows from `staged`, the
// window KV of every row). One CTA (64 x 16 B) per combined row.
struct BankRings {
  const uint4* ring[kMaxBanks];
};
__global__ void assemble_windows(BankRings rings, BankRows banks, const uint4* __restrict__ staged,
                                 uint4* __restrict__ combined) {
  MIRAGE_V41_PDL_ENTRY();
  const int g = static_cast<int>(blockIdx.x), v = static_cast<int>(threadIdx.x);
  // Bank of combined row g: the last b with 128 b + begin[b] <= g.
  int bank = 0;
#pragma unroll
  for (int j = 1; j < kMaxBanks; ++j)
    if (j < banks.count && g >= 128 * j + banks.begin[j]) bank = j;
  const int local = g - 128 * bank - select_int(banks.begin, bank);
  const uint4* source = local < 128 ? select_bank(rings.ring, bank) + static_cast<std::size_t>(local) * 64
                                    : staged + static_cast<std::size_t>(select_int(banks.begin, bank) + local - 128) * 64;
  combined[static_cast<std::size_t>(g) * 64 + v] = source[v];
}
// commit_ring of every bank (blockIdx.y = bank): slot s <- the bank's newest
// span row r with (p0 + r) % 128 == s.
struct BankRingsOut {
  uint4* ring[kMaxBanks];
};
__global__ void commit_rings(const uint4* __restrict__ combined, BankRingsOut rings, BankRows banks) {
  MIRAGE_V41_PDL_ENTRY();
  const int bank = static_cast<int>(blockIdx.y);
  const int vector = static_cast<int>(threadIdx.x);
  const int slot = static_cast<int>(blockIdx.x);
  const int begin = select_int(banks.begin, bank), rows = select_int(banks.begin, bank + 1) - begin;
  const int p0 = select_bank(banks.p0, bank);
  const int last = p0 + rows - 1;
  const int position = last - ((last - slot) % 128 + 128) % 128;
  if (position < p0) return;
  const std::size_t base = static_cast<std::size_t>(128 * bank + begin) * 64;
  select_bank(rings.ring, bank)[static_cast<std::size_t>(slot) * 64 + vector] =
      combined[base + static_cast<std::size_t>(128 + position - p0) * 64 + vector];
}

// Workspace of a banks call: the single-span layout at the total rows, then
// the combined windows, the staged window KV rows, and the sparse scratch of
// the largest bank (sparse_scratch_bytes(rows) drops the few-row twin's
// scratch above kSpanTwinMaxRows rows, so the total's region is not enough for a bank).
struct BanksLayout {
  Layout l;
  std::size_t windows, staged, sparse, total;
};
BanksLayout banks_layout(int layer, int total, int banks) {
  BanksLayout b{};
  b.l = layout(layer, total);
  b.windows = align256(b.l.total);
  b.staged = align256(b.windows + (static_cast<std::size_t>(banks) * 128 + total) * 1024);
  b.sparse = align256(b.staged + static_cast<std::size_t>(total) * 1024);
  std::size_t sparse = 0;
  for (int r = 1; r <= total; ++r) sparse = std::max(sparse, sparse_scratch_bytes(r));
  b.total = align256(b.sparse + sparse);
  return b;
}

// The call's argument checks (everything but the workspace size).
bool valid_args(const MirageV41PrefillAttentionV1& r) {
  const MirageV41PrefillAttentionV1* a = &r;
  if (!mirage::backends::deepseek_v41_ffn::valid_attention_profile(a->attention_profile) ||
      a->layer < 0 || a->layer >= 40 || a->rows <= 0 || a->position < 0 ||
      a->project_rows < 0 || a->window_end < a->project_rows || a->window_end > a->rows ||
      (a->project_rows != 0 && a->layer != 20) || a->hc == nullptr || a->pre == nullptr ||
      a->workspace == nullptr)
    return false;
  // TP: both hooks and rank < world; one GPU: neither hook, rank 0. World 2 or 4
  // shapes the shards either way (H = 64 / world heads, G = 8 / world o-groups).
  if ((a->world != 2 && a->world != 4) || (a->all_reduce == nullptr) != (a->all_gather == nullptr) ||
      a->rank < 0 || a->rank >= (a->all_gather != nullptr ? a->world : 1))
    return false;
  const LayerKind kind = layer_kind(a->layer);
  const int M = a->rows, W = a->window_end, F = M - W;
  const int p0 = a->position;
  if (kind.ratio != 0 && (a->kv_cache == nullptr || (p0 + M) / kind.ratio > a->capacity)) return false;
  if (kind.index_source && F > 0 && a->lists == nullptr) return false;
  if (kind.ratio != 0 && !kind.index_source && F > 0 && a->lists == nullptr) return false;
  if ((kind.candidate_source || kind.uses_candidates) && F > 0 && a->candidates == nullptr) return false;
  if (F > 0 && (a->ffn_input == nullptr || a->ffn_post == nullptr || a->ffn_comb == nullptr)) return false;
  if (kind.index_source && F > 0 && a->world == 4 &&
      (a->indexer_world == nullptr || a->indexer_world->scores == nullptr ||
       a->indexer_world->scores_candidates == nullptr))
    return false;
  if (kind.index_source && F > 0 &&
      (a->indexer == nullptr || a->indexer->scores == nullptr || a->indexer->index_topk == nullptr ||
       a->indexer->index_topk_scratch_bytes == nullptr || a->index_wq_b == nullptr ||
       a->index_wq_b_scale == nullptr || a->weights_proj == nullptr ||
       (kind.uses_candidates && a->indexer->scores_candidates == nullptr) ||
       (kind.candidate_source &&
        (a->indexer->candidate_blocks == nullptr || a->indexer->candidate_scratch_bytes == nullptr))))
    return false;
  return true;
}

}  // namespace
}  // namespace mirage_v41_prefill

using namespace mirage_v41_prefill;

extern "C" {

MirageV41Prefill* mirage_v41_prefill_create(const char** reason) {
  auto fail = [reason](const char* why) -> MirageV41Prefill* {
    if (reason != nullptr) *reason = why;
    return nullptr;
  };
  if (reason != nullptr) *reason = nullptr;
  auto p = std::make_unique<MirageV41Prefill>();
  if (cuCtxGetCurrent(&p->context) != CUDA_SUCCESS || p->context == nullptr) return fail("no current CUDA context");
  auto load = [](CUmodule& module, const unsigned char* image, const char* name, CUfunction& function,
                 unsigned shared) {
    if (module == nullptr && cuModuleLoadData(&module, image) != CUDA_SUCCESS) return false;
    return cuModuleGetFunction(&function, module, name) == CUDA_SUCCESS && cuFuncLoad(function) == CUDA_SUCCESS &&
           (shared == 0 || cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                              static_cast<int>(shared)) == CUDA_SUCCESS);
  };
  // Spans launch the glue, Sinkhorn and quant cubins; the fp8_gemm and CSA2
  // cubins are loaded for the gates that compare the twins with them.
  const bool ok =
      load(p->glue, e::glue_cubin, "deepseek_v41_hc_pre", p->hc_pre, 0) &&
      load(p->glue, e::glue_cubin, "deepseek_v41_rmsnorm", p->rmsnorm, 0) &&
      load(p->mhc, e::mhc_cubin, "hc_split_sinkhorn_kernel__kernel", p->mhc_split, 0) &&
      load(p->quant_hidden, e::quant_hidden_cubin, "act_quant_kernel__kernel", p->act_hidden, 2048) &&
      load(p->quant_q_lora, e::quant_q_lora_cubin, "act_quant_kernel__kernel", p->act_q_lora, 2048) &&
      load(p->quant_o_lora, e::quant_o_lora_cubin, "act_quant_kernel__kernel", p->act_o_lora, 2048) &&
      load(p->quant_kv, e::quant_kv_inplace_cubin, "act_quant_kernel__kernel", p->act_kv_inplace, 2048) &&
      load(p->quant_compressed, e::quant_compressed_kv_inplace_cubin, "fp4_quant_kernel__kernel",
           p->fp4_compressed, 2048) &&
      load(p->quant_index, e::quant_index_k_inplace_cubin, "fp4_quant_kernel__kernel", p->fp4_index, 2048) &&
      load(p->q_a, e::q_a_cubin, "fp8_gemm_kernel__kernel", p->gemm_q_a, 10240) &&
      load(p->q_b, e::q_b_cubin, "fp8_gemm_kernel__kernel", p->gemm_q_b, 10240) &&
      load(p->kv, e::kv_cubin, "fp8_gemm_kernel__kernel", p->gemm_kv, 10240) &&
      load(p->wo_b, e::wo_b_cubin, "fp8_gemm_kernel__kernel", p->gemm_wo_b, 10240) &&
      load(p->index_q, e::index_q_cubin, "fp8_gemm_kernel__kernel", p->gemm_index_q, 10240) &&
      load(p->csa2, e::csa2_cubin, "sparse_attn_kernel__kernel", p->sparse, 86016);
  if (!ok) {
    mirage_v41_prefill_destroy(p.release());
    return fail("V4.1 prefill module load failed");
  }
  return p.release();
}

void mirage_v41_prefill_destroy(MirageV41Prefill* prefill) {
  if (prefill == nullptr) return;
  for (CUmodule module : {prefill->glue, prefill->mhc, prefill->quant_hidden, prefill->quant_q_lora,
                          prefill->quant_o_lora, prefill->quant_kv, prefill->quant_compressed, prefill->quant_index,
                          prefill->q_a, prefill->q_b, prefill->kv, prefill->wo_b, prefill->index_q, prefill->csa2})
    if (module != nullptr) cuModuleUnload(module);
  delete prefill;
}

cudaError_t mirage_v41_prefill_final_rows(const MirageV41Prefill* prefill, const void* hc, const float* pre_mix,
                                          const void* norm_weight, void* out, int w, cudaStream_t stream) {
  if (prefill == nullptr || hc == nullptr || pre_mix == nullptr || norm_weight == nullptr || out == nullptr || w <= 0)
    return cudaErrorInvalidValue;
  const cudaError_t status = hc_pre(*prefill, hc, pre_mix, out, w, stream);
  return status != cudaSuccess ? status : rmsnorm(*prefill, out, norm_weight, out, 5120, w, stream);
}

unsigned long long mirage_v41_prefill_journal_bytes(int layer, int max_rows) {
  if (layer < 0 || layer >= 40 || max_rows <= 0 || max_rows > kMirageV41JournalMaxRows) return 0;
  const LayerKind kind = layer_kind(layer);
  return journal_layout(kind.ratio, kind.kv_source, max_rows).total;
}

cudaError_t mirage_v41_prefill_journal_restore(const MirageV41PrefillAttentionV1* a, int accepted,
                                               cudaStream_t stream) {
  if (a == nullptr || a->layer < 0 || a->layer >= 40 || accepted < 0 || accepted > a->rows || a->position < 0)
    return cudaErrorInvalidValue;
  const LayerKind kind = layer_kind(a->layer);
  if (!journal_valid(*a, kind)) return cudaErrorInvalidValue;
  JournalArgs j = journal_args(*a, kind);
  j.accepted = accepted;
  return launch_journal(j, true, stream);
}

unsigned long long mirage_v41_prefill_attention_workspace(int layer, int max_rows) {
  if (layer < 0 || layer >= 40 || max_rows <= 0) return 0;
  return layout(layer, max_rows).total;
}

unsigned long long mirage_v41_prefill_attention_defer_bytes(int max_full_rows) {
  if (max_full_rows <= 0) return 0;
  return defer_layout(max_full_rows).total;
}

int mirage_v41_prefill_attention_can_defer(const MirageV41PrefillAttentionV1* a) {
  if (a == nullptr || a->defer == nullptr || !valid_args(*a)) return 0;
  const MirageV41AttentionDefer& d = *a->defer;
  const int F = a->rows - a->window_end;
  return a->world == 4 && F > 0 && a->journal == nullptr && a->all_gather != nullptr && a->all_reduce != nullptr &&
                 d.stream != nullptr && d.ready != nullptr && d.done != nullptr && d.buffer != nullptr &&
                 reinterpret_cast<std::uintptr_t>(d.buffer) % 256 == 0 && d.bytes >= defer_layout(F).total &&
                 wo_gather_path(F)
             ? 1
             : 0;
}

cudaError_t mirage_v41_prefill_attention(const MirageV41Prefill* prefill, const MirageV41PrefillAttentionV1* a,
                                         cudaStream_t stream) {
  if (prefill == nullptr || a == nullptr || !valid_args(*a)) return cudaErrorInvalidValue;
  if (a->defer != nullptr && !mirage_v41_prefill_attention_can_defer(a)) return cudaErrorInvalidValue;  // P1a
  const int heads = 64 / a->world, chunks = heads / 16, groups = 8 / a->world;
  const MirageV41Prefill& k = *prefill;
  const LayerKind kind = layer_kind(a->layer);
  const Layout l = layout(a->layer, a->rows);
  if (a->workspace_bytes < l.total) return cudaErrorInvalidValue;
  const int M = a->rows, P = a->project_rows, W = a->window_end, F = M - W;
  const int p0 = a->position, pf = p0 + W;  // first full row's position
  auto* base = static_cast<unsigned char*>(a->workspace);
  auto* x = reinterpret_cast<__nv_bfloat16*>(base + l.x);
  auto* x_fp8 = base + l.x_fp8;
  auto* x_scale = base + l.x_scale;
  auto* mhc = reinterpret_cast<float*>(base + l.mhc);
  auto* attn_pre = reinterpret_cast<float*>(base + l.attn_pre);
  auto* attn_post = reinterpret_cast<float*>(base + l.attn_post);
  auto* attn_comb = reinterpret_cast<float*>(base + l.attn_comb);
  auto* kv_scale = base + l.kv_scale;
  // The span's window rows: the ring's rows (the queries' windows reach back
  // before the span), then the span rows' window KV.
  auto* combined = reinterpret_cast<__nv_bfloat16*>(base + l.window);
  auto* q_a = reinterpret_cast<__nv_bfloat16*>(base + l.q_a);
  auto* q_fp8 = base + l.q_fp8;
  auto* q_scale = base + l.q_scale;
  auto* q = reinterpret_cast<__nv_bfloat16*>(base + l.q);
  auto* qc = reinterpret_cast<__nv_bfloat16*>(base + l.qc);
  auto* o = q;                                                // chunk-major sparse output
  auto* partial32 = reinterpret_cast<float*>(base + l.qc);  // after the sparse attention
  void* gemm_scratch = base + l.gemm;
  auto* attention_out = x;                                   // after the Indexer weights
  auto* hc = static_cast<__nv_bfloat16*>(a->hc);
  const auto* rope = kind.ratio == 0 ? nullptr : a->rope;
  cudaError_t status = cudaSuccess;
// A failing step names itself on stderr (integration diagnostics; no cost otherwise).
#define V5_TRY(expr)                                                                                  \
  do {                                                                                                \
    if ((status = (expr)) != cudaSuccess) {                                                           \
      std::fprintf(stderr, "mirage_v41_prefill_attention(layer %d): %s: %s\n", a->layer, #expr,      \
                   cudaGetErrorString(status));                                                       \
      return status;                                                                                  \
    }                                                                                                 \
  } while (0)

  // (0) Verify spans: save the state bytes this span overwrites.
  if (a->journal != nullptr) {
    if (!journal_valid(*a, kind)) return cudaErrorInvalidValue;
    V5_TRY(launch_journal(journal_args(*a, kind), false, stream));
    mark_stage("journal", stream);
  }
  // (1) Attention mHC of the full rows (launch_mhc: pre -> the FFN hc_pre, post/comb -> hc_post).
  // (2) x = attn_norm(hc_pre(hc, pre)) for every row (glue hc_pre + rmsnorm).
  // Independent of (1) (a->pre is the previous layer's); P2 chunks interleave
  // them so (2) reads each chunk of hc from L2 after (1)'s read.
  if (const int chunk = mhc_chunk_rows(M); chunk != 0) {
    for (int c0 = 0; c0 < M; c0 += chunk) {
      const int c1 = std::min(M, c0 + chunk), f0 = std::max(c0, W) - W, f1 = c1 - W;
      if (f1 > f0)
        V5_TRY(mhc_mix_part(hc + static_cast<std::size_t>(W) * 20480, a->hc_attn_fn, mhc, F, f0, f1 - f0, stream));
      mark_stage("mhc.mix", stream);
      V5_TRY(hc_pre_norm(hc + static_cast<std::size_t>(c0) * 20480, a->pre + static_cast<std::size_t>(c0) * 4,
                         a->attn_norm, x + static_cast<std::size_t>(c0) * 5120, c1 - c0, stream));
      mark_stage("hc_pre_norm", stream);
    }
    V5_TRY(mhc_mix_finish(k, a->hc_attn_scale, a->hc_attn_base, mhc, attn_pre, attn_post, attn_comb, F, stream));
    mark_stage("mhc_attn", stream);
  } else {
    V5_TRY(mhc_mixes(k, hc + static_cast<std::size_t>(W) * 20480, a->hc_attn_fn, a->hc_attn_scale,
                     a->hc_attn_base, mhc, attn_pre, attn_post, attn_comb, F, stream));
    mark_stage("mhc_attn", stream);
    V5_TRY(hc_pre_norm(k, hc, a->pre, a->attn_norm, x, M, stream));
  }
  // (3) act_quant of the rows with window KV or queries (quant_hidden).
  V5_TRY(act_quant_span(k, k.act_hidden, x + static_cast<std::size_t>(P) * 5120,
                        x_fp8 + static_cast<std::size_t>(P) * 5120, x_scale + static_cast<std::size_t>(P) * 160, 160,
                        M - P, stream));
  mark_stage("act_quant_x", stream);
  // (4) Window KV of rows [P, M): kv GEMM (twin of the kv cubin), kv_norm, RoPE, quant_kv_inplace;
  //     the ring's previous rows first (the queries' window reaches back).
  pdl_launch(copy_rows, dim3(static_cast<unsigned>((128 * 64 + 255) / 256)), dim3(256), 0, stream,
             static_cast<const uint4*>(a->window), reinterpret_cast<uint4*>(combined), 128 * 64);
  V5_TRY(cudaGetLastError());
  mark_stage("window_kv.ring_copy", stream);
  __nv_bfloat16* window_rows = combined + static_cast<std::size_t>(128 + P) * 512;
  // A1d: TP4 verify spans (window-KV rows == query rows) split the replicated
  // wq_a / wkv by output columns over the ranks, then one rank-ordered byte
  // all-gather and an unpack into q_a and the window-KV rows; step (6) then
  // skips its q_a. Every column's chain is the replicated call's.
  bool q_a_done = false;
  if (F > 0 && P == W && F <= kSpanTwinMaxRows && a->world == 4 && a->all_gather != nullptr && qkv_split_enabled()) {
    void* slots = base + l.qkv;
    V5_TRY(qkv_split_rows(x_fp8 + static_cast<std::size_t>(P) * 5120, x_scale + static_cast<std::size_t>(P) * 160,
                          a->wq_a, a->wq_a_scale, a->wkv, a->wkv_scale, a->rank, F, slots, stream));
    mark_stage("window_kv.qkv_split", stream);
    if (!a->all_gather(a->collective, slots, qkv_split_slot_bytes(F), stream)) return cudaErrorLaunchFailure;
    mark_stage("window_kv.qkv_gather", stream);
    V5_TRY(qkv_split_unpack(slots, F, q_a, window_rows, 512, stream));
    q_a_done = true;
  } else {
    V5_TRY(fp8_gemm_rows(x_fp8 + static_cast<std::size_t>(P) * 5120, x_scale + static_cast<std::size_t>(P) * 160,
                         a->wkv, a->wkv_scale, window_rows, 512, 512, 0, M - P, 512, 5120, gemm_scratch, stream));
  }
  mark_stage("window_kv.gemm", stream);
  V5_TRY(rmsnorm(k, window_rows, a->kv_norm, window_rows, 512, M - P, stream));
  V5_TRY(rope_rows(window_rows, 512, 0, window_rows, 512, 0, 1, rope, p0 + P, 1, M - P, false, stream));
  V5_TRY(act_quant_span(k, k.act_kv_inplace, window_rows, window_rows, kv_scale, 16, M - P, stream));
  mark_stage("window_kv", stream);
  // (5) Compressor + index keys of every span row (KV sources).
  if (kind.kv_source) {
    CompressorArgs c{};
    c.ratio = kind.ratio;
    c.p0 = p0;
    c.rows = M;
    c.x = x;
    c.wkv = a->compressor_wkv;
    c.wgate = a->compressor_wgate;
    c.norm = a->compressor_norm;
    c.wk = a->index_wk;
    c.k_norm = a->index_k_norm;
    c.rope = a->rope;
    c.kv_cache = a->kv_cache;
    c.index_cache = a->index_cache;
    c.kv_tail = a->kv_tail;
    c.score_tail = a->score_tail;
    c.scratch = reinterpret_cast<float*>(base + l.compressor);
    c.scales = base + l.compressor_scale;
    if (a->journal != nullptr && kind.ratio == 2)
      c.journal_projections = reinterpret_cast<float*>(static_cast<unsigned char*>(a->journal) +
                                                       journal_layout(2, true, M).projections);
    V5_TRY(compressor(k, c, stream));
    mark_stage("compressor", stream);
  }
  // (6) Queries of the full rows: q_a, q_norm, quant_q_lora, q_b, RoPE (-> chunk-major).
  if (F > 0) {
    if (!q_a_done)
      V5_TRY(fp8_gemm_rows(x_fp8 + static_cast<std::size_t>(W) * 5120, x_scale + static_cast<std::size_t>(W) * 160,
                           a->wq_a, a->wq_a_scale, q_a, 1280, 1280, 0, F, 1280, 5120, gemm_scratch, stream));
    mark_stage("q.q_a", stream);
    V5_TRY(rmsnorm(k, q_a, a->q_norm, q_a, 1280, F, stream));
    V5_TRY(act_quant_span(k, k.act_q_lora, q_a, q_fp8, q_scale, 40, F, stream));
    mark_stage("q.norm_quant", stream);
    // WQ-B straight into the chunk-major layout of the sparse attention
    // ([chunks][F][16 heads][512]), then the query RoPE in place.
    V5_TRY(fp8_gemm_rows(q_fp8, q_scale, a->wq_b, a->wq_b_scale, qc, 8192, 8192, static_cast<long long>(F) * 8192, F,
                         heads * 512, 1280, gemm_scratch, stream));
    mark_stage("q.q_b", stream);
    V5_TRY(rope_rows(qc, 8192, static_cast<long long>(F) * 8192, qc, 8192, static_cast<long long>(F) * 8192, heads,
                     rope, pf, 1, F, false, stream));
    mark_stage("q", stream);
  }
  // (7) Indexer (index sources): lists of the full rows (+ layer-20 candidates).
  int* lists = a->lists != nullptr ? a->lists + static_cast<std::size_t>(W) * 512 : nullptr;
  int* candidates = a->candidates != nullptr ? a->candidates + static_cast<std::size_t>(W) * 2048 : nullptr;
  if (kind.index_source && F > 0) {
    IndexerArgs ia{};
    ia.ops = a->indexer;
    ia.ratio = kind.ratio;
    ia.candidate_source = kind.candidate_source;
    ia.uses_candidates = kind.uses_candidates;
    ia.p0 = pf;
    ia.rows = F;
    ia.world = a->world;
    ia.rank = a->rank;
    ia.world_ops = a->indexer_world;
    ia.x = x + static_cast<std::size_t>(W) * 5120;
    ia.q_fp8 = q_fp8;
    ia.q_scale = q_scale;
    ia.index_wq_b = a->index_wq_b;
    ia.index_wq_b_scale = a->index_wq_b_scale;
    ia.weights_proj = a->weights_proj;
    ia.rope = a->rope;
    ia.keys = a->index_cache;
    ia.lists = lists;
    ia.candidates = candidates;
    ia.owned = indexer_owned_rows(M, 2);  // the layout's share stride (>= this world's count)
    ia.index_q = base + l.index_q;
    ia.index_scale = base + l.index_scale;
    ia.weights = base + l.weights;
    ia.scores = base + l.scores;
    ia.counts = reinterpret_cast<int*>(base + l.counts);
    ia.block_counts = reinterpret_cast<int*>(base + l.block_counts);
    ia.candidate_scratch = kind.candidate_source ? base + l.candidate_scratch : nullptr;
    ia.topk_scratch = base + l.topk_scratch;
    ia.gemm_scratch = gemm_scratch;
    ia.all_gather = a->all_gather;
    ia.collective = a->collective;
    ia.span_rows = M;
    V5_TRY(indexer(k, ia, stream));
  }
  if (F > 0) {
    // (8) Sparse attention (twin of the CSA2 cubin) over the window + compressed lists.
    SparseArgs s{};
    s.p0 = pf;
    s.rows = F;
    s.window_position0 = p0;
    s.ratio = kind.ratio;
    s.window = combined;
    s.kv_cache = a->kv_cache;
    s.capacity = a->capacity;
    s.lists = kind.ratio != 0 ? lists : nullptr;
    s.chunks = chunks;
    s.q = qc;
    s.sink = a->attn_sink;
    s.out = o;
    s.indices = reinterpret_cast<int*>(base + l.indices);
    V5_TRY(sparse_attention(k, s, stream));
    mark_stage("sparse", stream);
    // (9) Inverse RoPE of the output, WO-A, WO-B, FP32 all-reduce, bf16.
    V5_TRY(rope_rows(o, 8192, static_cast<long long>(F) * 8192, o, 8192, static_cast<long long>(F) * 8192, heads,
                     rope, pf, 1, F, true, stream));
    mark_stage("o_rope", stream);
    WoArgs w{};
    w.rows = F;
    w.groups = groups;
    w.o = o;
    w.wo_a = a->wo_a;
    w.wo_a_scale = a->wo_a_scale;
    w.wo_b = a->wo_b;
    w.wo_b_scale = a->wo_b_scale;
    w.o_lora = base + l.o_lora;
    w.o_fp8 = base + l.o_fp8;
    w.o_scale = base + l.o_scale;
    w.partial = base + l.partial;
    w.partial32 = partial32;
    w.gemm_scratch = gemm_scratch;
    w.out = attention_out;
    w.all_reduce = a->all_reduce;
    w.collective = a->collective;
    w.attention_profile = a->attention_profile;
    // P1: q / qc are dead after WO-A (o = q was its input); their 64 KB per
    // row hold one gathered chunk's [4][n][5120] BF16 partials.
    w.all_gather = a->all_gather;
    w.rank = a->rank;
    w.gather_staging = base + l.q;
    w.gather_staging_bytes = l.index_q - l.q;
    w.gather_chunk_rows = a->wo_gather_rows;
    // (10) hc_post into the HC stream (in place), then the FFN-side mHC:
    //      next pre / post / comb, ffn_input = ffn_norm(hc_pre(residual, attention pre)).
    //      `out` is the folded attention output, pre / post / comb the span's
    //      attention mixes, `scratch` the FFN mixes' scratch (P1a: the deferred
    //      tail passes its buffer's copies and runs on its stream).
    __nv_bfloat16* full_hc = hc + static_cast<std::size_t>(W) * 20480;
    auto* ffn_input = static_cast<__nv_bfloat16*>(a->ffn_input) + static_cast<std::size_t>(W) * 5120;
    float* next_pre = a->pre + static_cast<std::size_t>(W) * 4;
    const auto tail = [&](const __nv_bfloat16* out, const float* tail_pre, const float* tail_post,
                          const float* tail_comb, float* scratch, cudaStream_t s) -> cudaError_t {
      if (const int chunk = mhc_chunk_rows(F); chunk != 0) {
        // P2: hc_post, the FFN mixes' read and ffn_input per chunk (the last two
        // read the chunk hc_post just wrote from L2); the mixes finish once.
        // ffn_input depends on (1)'s attn_pre only, next_pre is written last.
        for (int c0 = 0; c0 < F; c0 += chunk) {
          const int n = std::min(chunk, F - c0);
          V5_TRY(hc_post_inplace(out + static_cast<std::size_t>(c0) * 5120,
                                 full_hc + static_cast<std::size_t>(c0) * 20480, tail_post + c0 * 4,
                                 tail_comb + c0 * 16, n, s));
          mark_stage("hc_post", s);
          V5_TRY(mhc_mix_part(full_hc, a->hc_ffn_fn, scratch, F, c0, n, s));
          mark_stage("ffn.mix", s);
          V5_TRY(hc_pre_norm(full_hc + static_cast<std::size_t>(c0) * 20480, tail_pre + c0 * 4, a->ffn_norm,
                             ffn_input + static_cast<std::size_t>(c0) * 5120, n, s));
          mark_stage("ffn.hc_pre_norm", s);
        }
        V5_TRY(mhc_mix_finish(k, a->hc_ffn_scale, a->hc_ffn_base, scratch, next_pre,
                              a->ffn_post + static_cast<std::size_t>(W) * 4,
                              a->ffn_comb + static_cast<std::size_t>(W) * 16, F, s));
        mark_stage("mhc_ffn", s);
      } else {
        V5_TRY(hc_post_inplace(out, full_hc, tail_post, tail_comb, F, s));
        mark_stage("hc_post", s);
        V5_TRY(mhc_mixes(k, full_hc, a->hc_ffn_fn, a->hc_ffn_scale, a->hc_ffn_base, scratch, next_pre,
                         a->ffn_post + static_cast<std::size_t>(W) * 4, a->ffn_comb + static_cast<std::size_t>(W) * 16,
                         F, s));
        mark_stage("mhc_ffn", s);
        V5_TRY(hc_pre_norm(k, full_hc, tail_pre, a->ffn_norm, ffn_input, F, s));
      }
      if (a->ffn_fp8 != nullptr && a->ffn_scale != nullptr)
        V5_TRY(act_quant(k.act_hidden, ffn_input, static_cast<unsigned char*>(a->ffn_fp8) + static_cast<std::size_t>(W) * 5120,
                         static_cast<unsigned char*>(a->ffn_scale) + static_cast<std::size_t>(W) * 160, 160, F, s));
      mark_stage("ffn_input", s);
      return cudaSuccess;
    };
    if (a->defer != nullptr) {
      // P1a deferred tail (validated at entry: world 4, full rows, no journal,
      // the BF16 partial gather). Here: wait until the previous tail released
      // the buffer, WO-B's GEMM straight into the buffer's staging slot, the
      // span's mixes copied out of the workspace, the ring commit (the next
      // span's step (4) reads the ring), the handoff. On the tail's stream: the
      // gather + fold (wo()'s own calls), the tail above, `done`.
      const DeferLayout d = defer_layout(F);
      auto* buffer = static_cast<unsigned char*>(a->defer->buffer);
      V5_TRY(cudaStreamWaitEvent(stream, a->defer->done, 0));
      w.out = buffer + d.out;
      w.gather_staging = buffer + d.staging;
      w.gather_staging_bytes = d.out - d.staging;
      w.defer_gather = true;
      V5_TRY(wo(k, w, stream));
      auto* tail_pre = reinterpret_cast<float*>(buffer + d.pre);
      auto* tail_post = reinterpret_cast<float*>(buffer + d.post);
      auto* tail_comb = reinterpret_cast<float*>(buffer + d.comb);
      V5_TRY(cudaMemcpyAsync(tail_pre, attn_pre, static_cast<std::size_t>(F) * 4 * sizeof(float),
                             cudaMemcpyDeviceToDevice, stream));
      V5_TRY(cudaMemcpyAsync(tail_post, attn_post, static_cast<std::size_t>(F) * 4 * sizeof(float),
                             cudaMemcpyDeviceToDevice, stream));
      V5_TRY(cudaMemcpyAsync(tail_comb, attn_comb, static_cast<std::size_t>(F) * 16 * sizeof(float),
                             cudaMemcpyDeviceToDevice, stream));
      pdl_launch(commit_ring, dim3(128), dim3(64), 0, stream, reinterpret_cast<const uint4*>(combined),
                 static_cast<uint4*>(a->window), p0, P, M);
      V5_TRY(cudaGetLastError());
      mark_stage("ring_commit", stream);
      V5_TRY(cudaEventRecord(a->defer->ready, stream));
      const cudaStream_t side = a->defer->stream;
      V5_TRY(cudaStreamWaitEvent(side, a->defer->ready, 0));
      V5_TRY(wo_gather_fold(w, side));
      V5_TRY(tail(static_cast<const __nv_bfloat16*>(w.out), tail_pre, tail_post, tail_comb,
                  reinterpret_cast<float*>(buffer + d.mhc), side));
      V5_TRY(cudaEventRecord(a->defer->done, side));
      return cudaSuccess;
    }
    V5_TRY(wo(k, w, stream));
    V5_TRY(tail(attention_out, attn_pre, attn_post, attn_comb, mhc, stream));
  }
  // (11) Ring commit: each slot takes the newest span row with window KV.
  pdl_launch(commit_ring, dim3(128), dim3(64), 0, stream, reinterpret_cast<const uint4*>(combined),
             static_cast<uint4*>(a->window), p0, P, M);
  V5_TRY(cudaGetLastError());
  mark_stage("ring_commit", stream);
#undef V5_TRY
  return cudaSuccess;
}

unsigned long long mirage_v41_prefill_attention_banks_workspace(int layer, int total_rows, int banks) {
  if (layer < 0 || layer >= 40 || banks < 1 || banks > kMaxBanks || total_rows < banks ||
      total_rows > banks * kMirageV41JournalMaxRows)
    return 0;
  return banks_layout(layer, total_rows, banks).total;
}

// J2 (prefill_v41.hpp): the single-span sequence above at M = total rows, all
// full (P = W = 0), with the per-bank steps per bank. Each step names what it
// shares with the single-bank call of that bank.
cudaError_t mirage_v41_prefill_attention_banks(const MirageV41Prefill* prefill, const MirageV41PrefillAttentionV1* shared,
                                               const MirageV41PrefillAttentionBank* banks, int count,
                                               cudaStream_t stream) {
  if (prefill == nullptr || shared == nullptr || banks == nullptr || count < 1 || count > kMaxBanks ||
      shared->world != 4 || shared->project_rows != 0 || shared->window_end != 0 || shared->rows <= 0 ||
      shared->defer != nullptr)  // P1a: prefill spans only
    return cudaErrorInvalidValue;
  const LayerKind kind = layer_kind(shared->layer < 0 || shared->layer >= 40 ? 0 : shared->layer);
  // Every bank's arguments as its single-bank call's: the shared ones, its own
  // position / rows / state / journal, the row buffers at its first row.
  std::array<MirageV41PrefillAttentionV1, kMaxBanks> a{};
  BankRows rows{};
  rows.count = count;
  int total = 0;
  for (int b = 0; b < count; ++b) {
    const MirageV41PrefillAttentionBank& bank = banks[b];
    if (bank.rows <= 0 || bank.rows > kMirageV41JournalMaxRows || bank.window == nullptr) return cudaErrorInvalidValue;
    for (int j = 0; j < b; ++j)
      if (banks[j].window == bank.window || (kind.ratio != 0 && banks[j].kv_cache == bank.kv_cache))
        return cudaErrorInvalidValue;  // banks never share session state
    rows.begin[b] = total;
    rows.p0[b] = bank.position;
    MirageV41PrefillAttentionV1& x = a[static_cast<std::size_t>(b)];
    x = *shared;
    x.position = bank.position;
    x.rows = bank.rows;
    x.window = bank.window;
    x.kv_cache = bank.kv_cache;
    x.index_cache = bank.index_cache;
    x.capacity = bank.capacity;
    x.kv_tail = bank.kv_tail;
    x.score_tail = bank.score_tail;
    x.journal = bank.journal;
    x.journal_bytes = bank.journal_bytes;
    const auto r = static_cast<std::size_t>(total);
    x.hc = static_cast<__nv_bfloat16*>(shared->hc) + r * 20480;
    x.pre = shared->pre + r * 4;
    if (shared->ffn_input != nullptr) x.ffn_input = static_cast<__nv_bfloat16*>(shared->ffn_input) + r * 5120;
    if (shared->ffn_fp8 != nullptr) x.ffn_fp8 = static_cast<unsigned char*>(shared->ffn_fp8) + r * 5120;
    if (shared->ffn_scale != nullptr) x.ffn_scale = static_cast<unsigned char*>(shared->ffn_scale) + r * 160;
    if (shared->ffn_post != nullptr) x.ffn_post = shared->ffn_post + r * 4;
    if (shared->ffn_comb != nullptr) x.ffn_comb = shared->ffn_comb + r * 16;
    if (shared->lists != nullptr) x.lists = shared->lists + r * 512;
    if (shared->candidates != nullptr) x.candidates = shared->candidates + r * 2048;
    if (!valid_args(x) || (x.journal != nullptr && !journal_valid(x, kind))) return cudaErrorInvalidValue;
    total += bank.rows;
  }
  rows.begin[count] = total;
  if (total != shared->rows) return cudaErrorInvalidValue;
  const BanksLayout bl = banks_layout(shared->layer, total, count);
  if (shared->workspace_bytes < bl.total) return cudaErrorInvalidValue;
  const int heads = 16, groups = 2;  // world 4: one 16-head chunk, 2 o-groups
  const MirageV41Prefill& k = *prefill;
  const Layout& l = bl.l;
  const int M = total;
  auto* base = static_cast<unsigned char*>(shared->workspace);
  auto* x = reinterpret_cast<__nv_bfloat16*>(base + l.x);
  auto* x_fp8 = base + l.x_fp8;
  auto* x_scale = base + l.x_scale;
  auto* mhc = reinterpret_cast<float*>(base + l.mhc);
  auto* attn_pre = reinterpret_cast<float*>(base + l.attn_pre);
  auto* attn_post = reinterpret_cast<float*>(base + l.attn_post);
  auto* attn_comb = reinterpret_cast<float*>(base + l.attn_comb);
  auto* kv_scale = base + l.kv_scale;
  auto* combined = reinterpret_cast<__nv_bfloat16*>(base + bl.windows);  // bank b at row 128 b + begin[b]
  auto* staged = reinterpret_cast<__nv_bfloat16*>(base + bl.staged);     // [M][512]
  auto* q_a = reinterpret_cast<__nv_bfloat16*>(base + l.q_a);
  auto* q_fp8 = base + l.q_fp8;
  auto* q_scale = base + l.q_scale;
  auto* qc = reinterpret_cast<__nv_bfloat16*>(base + l.qc);
  auto* o = reinterpret_cast<__nv_bfloat16*>(base + l.q);
  auto* partial32 = reinterpret_cast<float*>(base + l.qc);
  void* gemm_scratch = base + l.gemm;
  auto* attention_out = x;
  auto* hc = static_cast<__nv_bfloat16*>(shared->hc);
  const auto* rope = kind.ratio == 0 ? nullptr : shared->rope;
  auto combined_of = [&](int b) {
    return combined + static_cast<std::size_t>(128 * b + rows.begin[b]) * 512;
  };
  cudaError_t status = cudaSuccess;
#define J2_TRY(expr)                                                                                  \
  do {                                                                                                \
    if ((status = (expr)) != cudaSuccess) {                                                           \
      std::fprintf(stderr, "mirage_v41_prefill_attention_banks(layer %d): %s: %s\n", shared->layer,  \
                   #expr, cudaGetErrorString(status));                                                \
      return status;                                                                                  \
    }                                                                                                 \
  } while (0)

  // (0) Per bank: its journal saves the state bytes its rows overwrite.
  for (int b = 0; b < count; ++b)
    if (a[static_cast<std::size_t>(b)].journal != nullptr)
      J2_TRY(launch_journal(journal_args(a[static_cast<std::size_t>(b)], kind), false, stream));
  mark_stage("journal", stream);
  // (1) + (2) Every row: attention mHC and x = attn_norm(hc_pre(hc, pre)) (row-local; fn read once).
  if (const int chunk = mhc_chunk_rows(M); chunk != 0) {
    for (int c0 = 0; c0 < M; c0 += chunk) {
      const int c1 = std::min(M, c0 + chunk);
      J2_TRY(mhc_mix_part(hc, shared->hc_attn_fn, mhc, M, c0, c1 - c0, stream));
      J2_TRY(hc_pre_norm(hc + static_cast<std::size_t>(c0) * 20480, shared->pre + static_cast<std::size_t>(c0) * 4,
                         shared->attn_norm, x + static_cast<std::size_t>(c0) * 5120, c1 - c0, stream));
    }
    J2_TRY(mhc_mix_finish(k, shared->hc_attn_scale, shared->hc_attn_base, mhc, attn_pre, attn_post, attn_comb, M,
                          stream));
  } else {
    J2_TRY(mhc_mixes(k, hc, shared->hc_attn_fn, shared->hc_attn_scale, shared->hc_attn_base, mhc, attn_pre, attn_post,
                     attn_comb, M, stream));
    J2_TRY(hc_pre_norm(k, hc, shared->pre, shared->attn_norm, x, M, stream));
  }
  mark_stage("mhc_attn", stream);
  // (3) act_quant of every row.
  J2_TRY(act_quant_span(k, k.act_hidden, x, x_fp8, x_scale, 160, M, stream));
  // (4) Window KV of every row (wkv read once) into the staging rows, kv_norm,
  //     RoPE at each bank's positions, quant_kv_inplace; then each bank's
  //     combined window = its ring, then its rows.
  J2_TRY(fp8_gemm_rows(x_fp8, x_scale, shared->wkv, shared->wkv_scale, staged, 512, 512, 0, M, 512, 5120, gemm_scratch,
                       stream));
  J2_TRY(rmsnorm(k, staged, shared->kv_norm, staged, 512, M, stream));
  J2_TRY(rope_banks(staged, 512, 0, 1, rope, rows, M, false, stream));
  J2_TRY(act_quant_span(k, k.act_kv_inplace, staged, staged, kv_scale, 16, M, stream));
  {
    BankRings rings{};
    for (int b = 0; b < count; ++b) rings.ring[b] = static_cast<const uint4*>(banks[b].window);
    pdl_launch(assemble_windows, dim3(static_cast<unsigned>(128 * count + M)), dim3(64), 0, stream, rings, rows,
               reinterpret_cast<const uint4*>(staged), reinterpret_cast<uint4*>(combined));
    J2_TRY(cudaGetLastError());
  }
  mark_stage("window_kv", stream);
  // (5) Compressor (KV sources): the projections once (staging is free now),
  //     each bank's pool / tails / compressed rows / index keys on its state.
  if (kind.kv_source) {
    std::array<CompressorArgs, kMaxBanks> c{};
    std::array<int, kMaxBanks> begin{};
    for (int b = 0; b < count; ++b) {
      const MirageV41PrefillAttentionV1& ab = a[static_cast<std::size_t>(b)];
      CompressorArgs& cb = c[static_cast<std::size_t>(b)];
      begin[static_cast<std::size_t>(b)] = rows.begin[b];
      cb.ratio = kind.ratio;
      cb.p0 = ab.position;
      cb.rows = ab.rows;
      cb.x = x + static_cast<std::size_t>(rows.begin[b]) * 5120;
      cb.wkv = shared->compressor_wkv;
      cb.wgate = shared->compressor_wgate;
      cb.norm = shared->compressor_norm;
      cb.wk = shared->index_wk;
      cb.k_norm = shared->index_k_norm;
      cb.rope = shared->rope;
      cb.kv_cache = ab.kv_cache;
      cb.index_cache = ab.index_cache;
      cb.kv_tail = ab.kv_tail;
      cb.score_tail = ab.score_tail;
      cb.scales = base + l.compressor_scale;
      if (ab.journal != nullptr && kind.ratio == 2)
        cb.journal_projections = reinterpret_cast<float*>(static_cast<unsigned char*>(ab.journal) +
                                                          journal_layout(2, true, ab.rows).projections);
    }
    // ratio 2: fp32 [2][M][512] in the compressor region; ratio 1: bf16 [M][512] staging.
    void* projected = kind.ratio == 2 ? static_cast<void*>(base + l.compressor) : static_cast<void*>(staged);
    J2_TRY(compressor_banks(k, c.data(), begin.data(), count, x, M, projected, stream));
    mark_stage("compressor", stream);
  }
  // (6) Queries of every row: q_a, q_norm, quant_q_lora, q_b (weights read
  //     once), RoPE at each bank's positions.
  J2_TRY(fp8_gemm_rows(x_fp8, x_scale, shared->wq_a, shared->wq_a_scale, q_a, 1280, 1280, 0, M, 1280, 5120, gemm_scratch,
                       stream));
  J2_TRY(rmsnorm(k, q_a, shared->q_norm, q_a, 1280, M, stream));
  J2_TRY(act_quant_span(k, k.act_q_lora, q_a, q_fp8, q_scale, 40, M, stream));
  J2_TRY(fp8_gemm_rows(q_fp8, q_scale, shared->wq_b, shared->wq_b_scale, qc, 8192, 8192, static_cast<long long>(M) * 8192,
                       M, heads * 512, 1280, gemm_scratch, stream));
  J2_TRY(rope_banks(qc, 8192, static_cast<long long>(M) * 8192, heads, rope, rows, M, false, stream));
  mark_stage("q", stream);
  for (int b = 0; b < count; ++b) {
    const MirageV41PrefillAttentionV1& ab = a[static_cast<std::size_t>(b)];
    const auto r0 = static_cast<std::size_t>(rows.begin[b]);
    // (7) Per bank: its Indexer (its keys, its owner runs, its prefix rule, its lists gather).
    if (kind.index_source) {
      IndexerArgs ia{};
      ia.ops = shared->indexer;
      ia.ratio = kind.ratio;
      ia.candidate_source = kind.candidate_source;
      ia.uses_candidates = kind.uses_candidates;
      ia.p0 = ab.position;
      ia.rows = ab.rows;
      ia.world = shared->world;
      ia.rank = shared->rank;
      ia.world_ops = shared->indexer_world;
      ia.x = x + r0 * 5120;
      ia.q_fp8 = q_fp8 + r0 * 1280;
      ia.q_scale = q_scale + r0 * 40;
      ia.index_wq_b = shared->index_wq_b;
      ia.index_wq_b_scale = shared->index_wq_b_scale;
      ia.weights_proj = shared->weights_proj;
      ia.rope = shared->rope;
      ia.keys = ab.index_cache;
      ia.lists = ab.lists;
      ia.candidates = ab.candidates;
      ia.owned = indexer_owned_rows(ab.rows, 2);  // the bank's single-span stride
      ia.index_q = base + l.index_q;
      ia.index_scale = base + l.index_scale;
      ia.weights = base + l.weights;
      ia.scores = base + l.scores;
      ia.counts = reinterpret_cast<int*>(base + l.counts);
      ia.block_counts = reinterpret_cast<int*>(base + l.block_counts);
      ia.candidate_scratch = kind.candidate_source ? base + l.candidate_scratch : nullptr;
      ia.topk_scratch = base + l.topk_scratch;
      ia.gemm_scratch = gemm_scratch;
      ia.all_gather = shared->all_gather;
      ia.collective = shared->collective;
      // The bank's single-bank call has M = its rows: the same L1 owner rule
      // (prefill_indexer_v41.cu indexer_block), so each bank's rows are owned
      // and scored exactly as in its own call (equal for every layer of the
      // call: layer 24 reads the layer-20 candidates its rank wrote).
      ia.span_rows = ab.rows;
      J2_TRY(indexer(k, ia, stream));
    }
    // (8) Per bank: sparse attention over its window + compressed lists.
    SparseArgs s{};
    s.p0 = ab.position;
    s.rows = ab.rows;
    s.window_position0 = ab.position;
    s.ratio = kind.ratio;
    s.window = combined_of(b);
    s.kv_cache = ab.kv_cache;
    s.capacity = ab.capacity;
    s.lists = kind.ratio != 0 ? ab.lists : nullptr;
    s.chunks = 1;
    s.q = qc + r0 * 8192;
    s.sink = shared->attn_sink;
    s.out = o + r0 * 8192;
    s.indices = reinterpret_cast<int*>(base + bl.sparse);
    J2_TRY(sparse_attention(k, s, stream));
  }
  mark_stage("sparse", stream);
  // (9) Inverse RoPE at each bank's positions, then WO-A, WO-B (weights read
  //     once) and ONE all-reduce over every row.
  J2_TRY(rope_banks(o, 8192, static_cast<long long>(M) * 8192, heads, rope, rows, M, true, stream));
  WoArgs w{};
  w.rows = M;
  w.groups = groups;
  w.o = o;
  w.wo_a = shared->wo_a;
  w.wo_a_scale = shared->wo_a_scale;
  w.wo_b = shared->wo_b;
  w.wo_b_scale = shared->wo_b_scale;
  w.o_lora = base + l.o_lora;
  w.o_fp8 = base + l.o_fp8;
  w.o_scale = base + l.o_scale;
  w.partial = base + l.partial;
  w.partial32 = partial32;
  w.gemm_scratch = gemm_scratch;
  w.out = attention_out;
  w.all_reduce = shared->all_reduce;
  w.collective = shared->collective;
  w.attention_profile = shared->attention_profile;
  w.all_gather = shared->all_gather;
  w.rank = shared->rank;
  w.gather_staging = base + l.q;
  w.gather_staging_bytes = l.index_q - l.q;
  w.gather_chunk_rows = shared->wo_gather_rows;
  J2_TRY(wo(k, w, stream));
  // (10) Every row: hc_post, the FFN-side mHC, ffn_input (row-local).
  auto* ffn_input = static_cast<__nv_bfloat16*>(shared->ffn_input);
  float* next_pre = shared->pre;
  if (const int chunk = mhc_chunk_rows(M); chunk != 0) {
    for (int c0 = 0; c0 < M; c0 += chunk) {
      const int n = std::min(chunk, M - c0);
      J2_TRY(hc_post_inplace(attention_out + static_cast<std::size_t>(c0) * 5120,
                             hc + static_cast<std::size_t>(c0) * 20480, attn_post + c0 * 4, attn_comb + c0 * 16, n,
                             stream));
      J2_TRY(mhc_mix_part(hc, shared->hc_ffn_fn, mhc, M, c0, n, stream));
      J2_TRY(hc_pre_norm(hc + static_cast<std::size_t>(c0) * 20480, attn_pre + c0 * 4, shared->ffn_norm,
                         ffn_input + static_cast<std::size_t>(c0) * 5120, n, stream));
    }
    J2_TRY(mhc_mix_finish(k, shared->hc_ffn_scale, shared->hc_ffn_base, mhc, next_pre, shared->ffn_post,
                          shared->ffn_comb, M, stream));
  } else {
    J2_TRY(hc_post_inplace(attention_out, hc, attn_post, attn_comb, M, stream));
    J2_TRY(mhc_mixes(k, hc, shared->hc_ffn_fn, shared->hc_ffn_scale, shared->hc_ffn_base, mhc, next_pre,
                     shared->ffn_post, shared->ffn_comb, M, stream));
    J2_TRY(hc_pre_norm(k, hc, attn_pre, shared->ffn_norm, ffn_input, M, stream));
  }
  if (shared->ffn_fp8 != nullptr && shared->ffn_scale != nullptr)
    J2_TRY(act_quant(k.act_hidden, ffn_input, shared->ffn_fp8, shared->ffn_scale, 160, M, stream));
  mark_stage("ffn_input", stream);
  // (11) Per bank: its ring commit (one launch, y = bank).
  {
    BankRingsOut rings{};
    for (int b = 0; b < count; ++b) rings.ring[b] = static_cast<uint4*>(banks[b].window);
    pdl_launch(commit_rings, dim3(dim3(128, static_cast<unsigned>(count))), dim3(64), 0, stream,
               reinterpret_cast<const uint4*>(combined), rings, rows);
    J2_TRY(cudaGetLastError());
  }
  mark_stage("ring_commit", stream);
#undef J2_TRY
  return cudaSuccess;
}

}  // extern "C"
