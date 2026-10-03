// Layer-shell side of the V4 chunked prefill (see prefill_chunk.hpp and
// docs/plans/deepseek-v4-0731-prefill-attention.md, "Wiring").
#include "prefill_chunk.hpp"

#include "prefill_ffn.hpp"
#include "prefill_layer.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdlib>

extern "C" {
cudaError_t mirage_deepseek_v4_prefill_fp8_gemm_prepare();
cudaError_t mirage_deepseek_v4_prefill_wo_prepare();
cudaError_t mirage_deepseek_v4_prefill_sparse_attention_prepare();
cudaError_t mirage_deepseek_v4_prefill_gemvx_prepare();
}

namespace mirage::backends::deepseek_v4_ffn {

namespace {

// Stream of the overlapped attention all-reduce slices (prefill_layer.hpp
// reduce_stream); created once, outside any capture, by prepare_prefill_chunk.
cudaStream_t reduce_stream_value{};

// Whole-number environment setting in [low, high], or `fallback`.
int setting(const char* name, int fallback, long low, long high) noexcept {
  const char* text = std::getenv(name);
  if (!text || !*text) return fallback;
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  return end && *end == '\0' && value >= low && value <= high ? static_cast<int>(value) : fallback;
}

}  // namespace

bool prepare_prefill_chunk() noexcept {
  if (!reduce_stream_value && setting("MIRAGE_V4_PREFILL_REDUCE_OVERLAP", 1, 0, 1) != 0 &&
      cudaStreamCreateWithFlags(&reduce_stream_value, cudaStreamNonBlocking) != cudaSuccess)
    return false;
  return mirage_deepseek_v4_prefill_fp8_gemm_prepare() == cudaSuccess &&
         mirage_deepseek_v4_prefill_wo_prepare() == cudaSuccess &&
         mirage_deepseek_v4_prefill_sparse_attention_prepare() == cudaSuccess &&
         mirage_deepseek_v4_prefill_gemvx_prepare() == cudaSuccess &&
         mirage_deepseek_v4_prefill_ffn_prepare() == cudaSuccess;
}

namespace {

constexpr std::size_t hidden = 4096;

// MIRAGE_V4_PREFILL_SPLIT (0 = off) and MIRAGE_V4_PREFILL_SPLIT_MIN (rows): -1
// default split, 0 off, R > 0 split from R rows.
int split_setting() noexcept {
  static const int value = [] {
    const char* off = std::getenv("MIRAGE_V4_PREFILL_SPLIT");
    if (off && off[0] == '0' && off[1] == '\0') return 0;
    const char* text = std::getenv("MIRAGE_V4_PREFILL_SPLIT_MIN");
    if (!text || !*text) return -1;
    char* end = nullptr;
    const long rows = std::strtol(text, &end, 10);
    return end && *end == '\0' && rows >= 2 && rows <= 1 << 20 ? static_cast<int>(rows) : -1;
  }();
  return value;
}
constexpr auto success = static_cast<std::int32_t>(KernelStatusV1::success);
constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
constexpr auto failed = static_cast<std::int32_t>(KernelStatusV1::launch_failure);

// Ratio-4 Indexer scores as the pre-R-idx decode computes them: the decode's
// pedantic cuBLAS GemmEx per query (its own row count c = (p + 1) / 4, ldc c),
// then the scored-indices epilogue for all queries at once.
struct LegacyScorer final {
  cublasHandle_t blas{};
  void* logits{};
  long long stride{};  // elements per query: 64 * compressed rows
  std::size_t queries{};
};

cudaError_t legacy_cublas_scorer(void* opaque, const void* q, void* weights, const void* cache,
                                 void* scores, int score_stride, int columns, int position_base,
                                 int rows, cudaStream_t stream) {
  const auto* scorer = static_cast<const LegacyScorer*>(opaque);
  if (!scorer || !scorer->logits || rows <= 0 || static_cast<std::size_t>(rows) > scorer->queries ||
      64LL * columns > scorer->stride)
    return cudaErrorInvalidValue;
  cudaError_t status = mirage_deepseek_v4_prefill_index_weights(weights, rows, stream);
  if (status != cudaSuccess) return status;
  constexpr float alpha = 1.0F, beta = 0.0F;
  for (int row = 0; row < rows; ++row) {
    const int count = (position_base + row + 1) / 4;
    if (count == 0) continue;
    if (count > columns) return cudaErrorInvalidValue;
    const auto* query = static_cast<const std::byte*>(q) + static_cast<std::size_t>(row) * 64 * 128 * 2;
    auto* logits = static_cast<std::byte*>(scorer->logits) + static_cast<std::size_t>(row) * scorer->stride * 2;
    if (cublasGemmEx(scorer->blas, CUBLAS_OP_T, CUBLAS_OP_N, count, 64, 128, &alpha, cache, CUDA_R_16BF, 128,
                     query, CUDA_R_16BF, 128, &beta, logits, CUDA_R_16BF, count,
                     CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
      return cudaErrorUnknown;
  }
  return mirage_deepseek_v4_prefill_index_legacy_scores(scorer->logits, scorer->stride, weights, scores,
                                                        score_stride, columns, position_base, rows, stream);
}

}  // namespace

std::int32_t launch_shell_prefill_chunk(const ShellChunkContext& context,
                                        const ResidentLaunchV1& request, ShellChunkNode node,
                                        int ratio, int compressed_rows) noexcept {
  const auto* activation = context.activation;
  const auto* chunk = activation ? activation->prefill_chunk : nullptr;
  if (!chunk || chunk->rows == 0 || chunk->rows > chunk->capacity || !request.descriptor ||
      request.position != chunk->position || !request.inputs || !request.outputs ||
      !chunk->token_ids || !chunk->hidden || !chunk->ffn_input || !chunk->residual || !chunk->post ||
      !chunk->comb || !chunk->branch)
    return invalid;
  const std::size_t rows = chunk->rows;
  const auto stream = static_cast<CUstream>(request.stream);
  switch (node) {
    case ShellChunkNode::embedding: {
      if (!context.embedding || !request.resident_operands) return invalid;
      CUdeviceptr weight = reinterpret_cast<CUdeviceptr>(request.resident_operands[0]);
      for (std::size_t row = 0; row < rows; ++row) {
        CUdeviceptr token = reinterpret_cast<CUdeviceptr>(chunk_row(chunk->token_ids, row, 8));
        CUdeviceptr output = reinterpret_cast<CUdeviceptr>(chunk_row(chunk->hidden, row, 4 * hidden * 2));
        std::array<void*, 3> args{&token, &weight, &output};
        if (cuLaunchKernel(context.embedding, 64, 1, 1, 256, 1, 1, 0, stream, args.data(), nullptr) !=
            CUDA_SUCCESS)
          return failed;
      }
      return success;
    }
    case ShellChunkNode::finish:
      // The layer output of every row: hc_post(branch, residual, post, comb),
      // the glue deepseek_v4_hc_post per row; it becomes the next layer's input.
      return mirage_deepseek_v4_prefill_hc_post(chunk->branch, chunk->residual, chunk->post, chunk->comb,
                                                chunk->hidden, static_cast<int>(rows),
                                                reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess
                 ? success : failed;
    case ShellChunkNode::prepare: {
      // The pre-R-idx lists score with the decode's cuBLAS logits per query.
      const bool legacy_scorer = context.legacy_lists && ratio == 4;
      if (!context.woa_quant || !context.blas || !request.mutable_state || !request.resident_operands ||
          !request.workspace || !chunk->attention_workspace ||
          (legacy_scorer &&
           (!chunk->index_logits ||
            chunk->index_logits_bytes < rows * 64 * static_cast<std::size_t>(compressed_rows) * 2)))
        return invalid;
      LegacyScorer scorer{context.blas, chunk->index_logits, 64LL * compressed_rows, rows};
      MirageV4PrefillNodeV1 n{};
      n.ratio = ratio;
      n.rows = static_cast<int>(rows);
      n.position = static_cast<int>(request.position);
      n.rank = static_cast<int>(activation->tensor_parallel_rank);
      n.operands = request.resident_operands;
      n.operand_count = static_cast<int>(request.descriptor->resident_operand_count);
      n.states = request.mutable_state;
      n.compressed_capacity = compressed_rows;
      n.hc_state = chunk->hidden;
      n.ffn_input = chunk->ffn_input;
      n.residual = chunk->residual;
      n.ffn_post = static_cast<float*>(chunk->post);
      n.ffn_comb = static_cast<float*>(chunk->comb);
      n.woa_quant_function = context.woa_quant;
      n.all_reduce_bf16 = activation->all_reduce_bf16;
      n.tp_opaque = activation->tensor_parallel_opaque;
      n.workspace = chunk->attention_workspace;
      n.workspace_bytes = chunk->attention_workspace_bytes;
      // The index-list semantics of the node's decode: contract R-idx (the
      // decode's own scorer and list kernel, the prefill layer's default) or
      // the pre-R-idx p16/p256 lists.
      n.index_scorer = legacy_scorer ? legacy_cublas_scorer : nullptr;
      n.index_scorer_opaque = legacy_scorer ? &scorer : nullptr;
      n.legacy = context.legacy_lists ? 1 : 0;
      // TP2 token split of the per-token prologue over the side communicator
      // (present with MIRAGE_V4_SPLIT_COMPRESSOR); MIRAGE_V4_PREFILL_SPLIT=0 turns
      // it off, MIRAGE_V4_PREFILL_SPLIT_MIN=R splits chunks from R rows (512).
      if (split_setting() != 0 && activation->tensor_parallel_world == 2 && activation->side_all_gather_fp32) {
        n.all_gather = activation->side_all_gather_fp32;
        n.gather_opaque = activation->tensor_parallel_opaque;
        n.split_min_rows = split_setting() > 0 ? split_setting() : 0;
      }
      // Overlapped attention all-reduce in row slices (MIRAGE_V4_PREFILL_REDUCE_OVERLAP=0
      // turns it off; MIRAGE_V4_PREFILL_REDUCE_SLICE=R rows per slice, default 512).
      if (activation->tensor_parallel_world == 2 && activation->all_reduce_bf16 && reduce_stream_value) {
        n.reduce_stream = reduce_stream_value;
        n.reduce_slice_rows = setting("MIRAGE_V4_PREFILL_REDUCE_SLICE", 512, 4, 1 << 20);
      }
      if (cublasSetStream(context.blas, reinterpret_cast<cudaStream_t>(stream)) != CUBLAS_STATUS_SUCCESS ||
          cublasSetWorkspace(context.blas, request.workspace, context.blas_bytes) != CUBLAS_STATUS_SUCCESS)
        return failed;
      const cudaError_t status =
          mirage_deepseek_v4_prefill_attention_node(&n, reinterpret_cast<cudaStream_t>(stream));
      const bool released = cublasSetWorkspace(context.blas, nullptr, 0) == CUBLAS_STATUS_SUCCESS &&
                            cublasSetStream(context.blas, nullptr) == CUBLAS_STATUS_SUCCESS;
      if (status == cudaErrorInvalidValue) return invalid;
      return status == cudaSuccess && released ? success : failed;
    }
  }
  return invalid;
}

}  // namespace mirage::backends::deepseek_v4_ffn
