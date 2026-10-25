// DeepSeek-V4.1 layer-20 candidate blocks (select_candidate_blocks); the C ABI
// and the official definition are in
// include/mirage/backends/deepseek_v41_ffn/candidates_v41.h, the selection
// passes in topk_v41.cuh.
#include "mirage/backends/deepseek_v41_ffn/candidates_v41.h"

#include "topk_v41.cuh"

#include <cstddef>
#include <cstdint>

namespace {

using namespace mirage_v41_lc;

// Scratch is sized for the multi-CTA schedule (>= the one-CTA layout).
int select_ctas(int queries, int max_rows, int few = kFewQueries) {
  if (queries > few) return 1;
  const int ctas = (max_rows + 8191) / 8192;
  return ctas < 1 ? 1 : (ctas > kMaxSelectCtas ? kMaxSelectCtas : ctas);
}

SelectLayout candidate_layout(int queries, int max_rows, int few = kFewQueries) {
  const long long max_blocks = (static_cast<long long>(max_rows) + kBlockSize - 1) / kBlockSize;
  return select_layout(kTopBlocks, select_ctas(queries, max_rows, few), max_blocks, true);
}

}  // namespace

extern "C" unsigned long long mirage_v41_candidate_scratch_bytes(int queries, int max_rows) {
  if (queries <= 0 || max_rows < 0) return 0;
  return static_cast<unsigned long long>(candidate_layout(queries, max_rows).total) *
         static_cast<unsigned long long>(queries);
}

extern "C" cudaError_t mirage_v41_candidate_blocks(const void* scores, int score_stride,
                                                   int queries, int rows, int ratio,
                                                   const void* cursor, long long position,
                                                   void* scratch,
                                                   unsigned long long scratch_bytes, void* blocks,
                                                   int block_stride, void* counts,
                                                   cudaStream_t stream) {
  if (queries < 0 || rows < 0 || (ratio != 1 && ratio != 2) || position < 0 || queries > 65535)
    return cudaErrorInvalidValue;
  if (queries == 0) return cudaSuccess;
  const int few = few_query_limit();
  if (few < 0) return cudaErrorInvalidValue;
  if (!blocks || !counts || !scratch || block_stride < kTopBlocks ||
      (rows > 0 && !scores) || (queries > 1 && score_stride < rows) ||
      scratch_bytes < mirage_v41_candidate_scratch_bytes(queries, rows) ||
      reinterpret_cast<std::uintptr_t>(scratch) % 256 != 0)
    return cudaErrorInvalidValue;
  SelectArgs a{};
  a.scores = static_cast<const unsigned short*>(scores);
  a.score_stride = score_stride;
  a.rows = rows;
  a.ratio = ratio;
  a.cursor = static_cast<const std::uint64_t*>(cursor);
  a.position = position;
  a.scratch = static_cast<unsigned char*>(scratch);
  a.layout = candidate_layout(queries, rows, few);
  a.query_scratch = a.layout.total;
  a.kmax = kTopBlocks;
  const long long max_blocks = (static_cast<long long>(rows) + kBlockSize - 1) / kBlockSize;
  return launch_select<SelectMode::kBlocks>(a, queries, max_blocks, select_ctas(queries, rows, few),
                                            static_cast<int*>(blocks), block_stride,
                                            static_cast<int*>(counts), stream);
}
