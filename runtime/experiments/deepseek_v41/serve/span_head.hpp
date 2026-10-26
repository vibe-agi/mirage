// The head of a small span (design docs/plans/deepseek-v41-speculative-decode.md
// §8.1 (B)/(C); V8's run_span calls it through ModelPort::span_head after layer
// 39 on every rank): per row the decode's final_norm node (V5's
// mirage_v41_prefill_final_rows: glue hc_pre, then rmsnorm) and its rank-local LM
// head (mirage_v41_lm_head_bf16_rows: this rank's BF16 vocab slice of
// vocab / world rows, the same Tx 16 chain per row as the C1 twin), then ONE
// rank-ordered FP32 all-gather of [w][vocab / world + 1] per rank whose extra
// word (row 0) carries the rank's valid_rows (span_head_layout.hpp). Afterwards
// every rank holds the full FP32 logits [w][129280] (each value exactly the C1
// decode's logit of that row) and usable_rows = min over the world ranks.
#pragma once

#include "prefill_driver.hpp"
#include "span_head_layout.hpp"

#include <cuda.h>
#include <cublas_v2.h>

#include <cstddef>
#include <cstdint>
#include <memory>

struct MirageV41Prefill;

namespace mirage::experiments::deepseek_v41::serve {

class SpanHeadStage final {
 public:
  static constexpr std::size_t max_rows = SpanHeadLayout::max_rows;
  static constexpr std::size_t hidden = SpanHeadLayout::hidden;
  static constexpr std::size_t vocab = SpanHeadLayout::vocab;

  // prefill: V5's module; norm_weight: resident.norm.weight (bf16 [5120]);
  // head: resident.head.weight.rank<r> (bf16 [vocab / world][5120] at world 2;
// fp32 [32320][5120] at world 4, the official ParallelHead parameter, used
// through torch's cuBLAS call one row at a time: 32 MiB cuBLAS workspace and an
// FP32 copy of the final rows, allocated here as well). Allocates
  // its buffers once for `world` (Rule H2): [8][5120] bf16 + world x [8][vocab /
  // world + 1] + [8][129280] fp32 (SpanHeadLayout::device_bytes(): 8,355,904 B
  // at world 2) and world words of pinned host memory.
  //
  // head_bf16 (world 4 only, optional; V1): the same quarter in the
  // checkpoint's BF16 (bf16 [32320][5120], device memory: the DSpark drafter's
  // own M12 head view), retained through `head_bf16_owner`. The constructor
  // checks on the device that its exact widening equals `head` element for
  // element and fails closed otherwise; then spans of >= 2 rows run
  // mirage_v41_lm_head_bf16_rows over it (one 331 MB read instead of 662 MB;
  // FP32 accumulation of the same FP32 products in another summation order
  // than the batched GEMM: the same admitted class). One-row spans keep the
  // decode's per-row FP32 call. MIRAGE_V41_SPAN_HEAD_BF16=0 (the serve) or
  // MIRAGE_V41_SPAN_HEAD_BATCHED=0 keeps the FP32 quarter.
  SpanHeadStage(const MirageV41Prefill* prefill, const void* norm_weight, const void* head, std::uint32_t rank,
                std::uint32_t world, CUstream stream, const void* head_bf16 = nullptr,
                std::shared_ptr<const void> head_bf16_owner = {});
  [[nodiscard]] bool bf16_storage() const noexcept { return head_bf16_ != nullptr; }
  // D2 exact sampled heads: true for the next run()s (a sampled verify): every row
  // through the decode node's own call (one M = 1 FP32 cuBLAS GEMM per row), so the
  // logits, and the sampled draws, are bit-identical to sequential decoding. The
  // batched / BF16 heads are argmax-exact only (W1, V1): fine for greedy rows.
  void set_exact(bool exact) noexcept { exact_ = exact; }
  // D2 shared head (world 4, needs the BF16 quarter): every span row on the decode
  // head's own kernel (mirage_v41_lm_head_bf16 / _rows, the same per-row chain), so
  // span logits == decode logits bit for bit, greedy and sampled; exact_ is moot.
  void set_shared(bool shared);
  [[nodiscard]] bool shared() const noexcept { return shared_; }
  [[nodiscard]] bool exact() const noexcept { return exact_; }
  [[nodiscard]] const SpanHeadLayout& layout() const noexcept { return layout_; }
  ~SpanHeadStage();
  SpanHeadStage(const SpanHeadStage&) = delete;
  SpanHeadStage& operator=(const SpanHeadStage&) = delete;

  struct Result final {
    LogitsView logits;  // fp32 [rows][129280], row stride 129280 (valid until the next run())
    std::size_t usable_rows{};
  };
  // hc: bf16 [rows][4][5120] (the layer-39 output rows), pre: fp32 [rows][4] (the
  // final collapse pre-mix rows); 1 <= valid_rows <= rows <= 8; the collective's
  // rank and world are the stage's. Synchronizes the stream (the host needs
  // usable_rows).
  Result run(const void* hc, const float* pre, std::size_t rows, std::size_t valid_rows,
             CollectivePort& collective, bool require_finite = false);

 private:
  void release() noexcept;
  void check_bf16_storage();
  void compare_rows(CUdeviceptr candidate, std::size_t rows, bool reference_batched, const char* label);
  const MirageV41Prefill* prefill_;
  const void* norm_weight_;
  const void* head_;
  const void* head_bf16_;
  std::shared_ptr<const void> head_bf16_owner_;
  std::uint32_t rank_;
  SpanHeadLayout layout_;
  CUstream stream_;
  CUdeviceptr final_fp32_{}, blas_workspace_{}, compare_{};
  bool exact_{false}, shared_{false};
  cublasHandle_t blas_{};
  CUdeviceptr final_{}, staging_{}, logits_{};
  std::uint32_t* pinned_{};
};

}  // namespace mirage::experiments::deepseek_v41::serve
