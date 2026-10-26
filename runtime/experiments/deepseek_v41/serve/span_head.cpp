#include "span_head.hpp"

#include "mirage/backends/deepseek_v41_ffn/decode_gemvx_v41.h"
#include "prefill_v41.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>
#include <stdexcept>
#include <string>

extern "C" cudaError_t mirage_v41_bindings_finite_head(const float*,int,int,int,unsigned*,cudaStream_t);
extern "C" cudaError_t mirage_v41_bindings_bf16_to_fp32(const void*,float*,long long,cudaStream_t);
extern "C" cudaError_t mirage_v41_bindings_widening_mismatches(const void*,const float*,long long,unsigned long long*,
                                                               cudaStream_t);

namespace mirage::experiments::deepseek_v41::serve {

namespace {

void cu(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(std::string("V4.1 span head: ") + what);
}
// torch's F.linear on GB10 runs cuBLAS gemv algo 13 option 75 only with a
// workspace of at least this size (a 4 MiB workspace selects option 11).
constexpr std::size_t tp4_blas_workspace = 32U * 1024U * 1024U;
// World-4 span head as one M = rows FP32 GEMM (default since W1, 2026-10-22:
// 276 verify rows compared against the per-row order: max |diff| 1.1e-5,
// relative 2.2e-7, no local argmax change). MIRAGE_V41_SPAN_HEAD_BATCHED=0
// restores the per-row call (the decode node's exact summation order).
bool batched_head() noexcept {
  static const bool on = [] {
    const char* value = std::getenv("MIRAGE_V41_SPAN_HEAD_BATCHED");
    return value == nullptr || !(value[0] == '0' && value[1] == '\0');
  }();
  return on;
}

// MIRAGE_V41_SPAN_HEAD_COMPARE=1 (trace only, with the batched head): the
// per-row call runs too, into a scratch buffer, and every verify prints the
// max |batched - per-row| logit, that gap relative to the row's max |logit|,
// and how many rows' local argmax differ between the two orders.
bool compare_head() noexcept {
  static const bool on = [] {
    const char* value = std::getenv("MIRAGE_V41_SPAN_HEAD_COMPARE");
    return value != nullptr && value[0] == '1' && value[1] == '\0';
  }();
  return on;
}

void blas(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("V4.1 span head: ") + what);
}
void rt(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("V4.1 span head: ") + what + ": " + cudaGetErrorString(status));
}

}  // namespace

SpanHeadStage::SpanHeadStage(const MirageV41Prefill* prefill, const void* norm_weight, const void* head,
                             std::uint32_t rank, std::uint32_t world, CUstream stream, const void* head_bf16,
                             std::shared_ptr<const void> head_bf16_owner)
    : prefill_(prefill), norm_weight_(norm_weight), head_(head), head_bf16_(head_bf16),
      head_bf16_owner_(std::move(head_bf16_owner)), rank_(rank), layout_(world), stream_(stream) {
  if (prefill_ == nullptr || norm_weight_ == nullptr || head_ == nullptr || rank_ >= layout_.world() ||
      (head_bf16_ != nullptr && layout_.world() != 4))
    throw std::invalid_argument("V4.1 span head inputs differ");
  try {
    cu(cuMemAlloc(&final_, max_rows * hidden * 2), "final rows allocation failed");
    cu(cuMemAlloc(&staging_, layout_.staging_floats() * sizeof(float)), "gather staging allocation failed");
    cu(cuMemAlloc(&logits_, max_rows * vocab * sizeof(float)), "logits allocation failed");
    if (layout_.world() == 4) {
      cu(cuMemAlloc(&final_fp32_, max_rows * hidden * sizeof(float)), "FP32 final rows allocation failed");
      cu(cuMemAlloc(&blas_workspace_, tp4_blas_workspace), "cuBLAS workspace allocation failed");
      blas(cublasCreate(&blas_), "cuBLAS handle failed");
      blas(cublasSetMathMode(blas_, CUBLAS_PEDANTIC_MATH), "cuBLAS math mode failed");
      blas(cublasSetAtomicsMode(blas_, CUBLAS_ATOMICS_NOT_ALLOWED), "cuBLAS atomics mode failed");
      if (batched_head() && compare_head())
        cu(cuMemAlloc(&compare_, max_rows * layout_.local_vocab() * sizeof(float)), "compare rows allocation failed");
    }
    void* host{};
    cu(cuMemHostAlloc(&host, layout_.pinned_bytes(), 0), "pinned word allocation failed");
    pinned_ = static_cast<std::uint32_t*>(host);
    if (head_bf16_ != nullptr) check_bf16_storage();
  } catch (...) {
    release();
    throw;
  }
}

void SpanHeadStage::set_shared(bool shared) {
  if (shared && (layout_.world() != 4 || head_bf16_ == nullptr))
    throw std::invalid_argument("V4.1 span head: the shared head needs world 4 and the BF16 quarter");
  shared_ = shared;
}

// V1: the BF16 quarter must be the FP32 quarter's source, element for element
// (its exact widening), and resident in device memory; fails closed otherwise.
void SpanHeadStage::check_bf16_storage() {
  unsigned memory_type{};
  cu(cuPointerGetAttribute(&memory_type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                           reinterpret_cast<CUdeviceptr>(head_bf16_)),
     "BF16 head quarter pointer query failed");
  if (memory_type != CU_MEMORYTYPE_DEVICE)
    throw std::runtime_error("V4.1 span head: the BF16 head quarter is not in device memory");
  const auto elements = static_cast<long long>(layout_.local_vocab() * hidden);
  // The gather staging is free until the first run(); its first 8 bytes hold the count.
  auto* count = reinterpret_cast<unsigned long long*>(staging_);
  const auto stream = reinterpret_cast<cudaStream_t>(stream_);
  rt(mirage_v41_bindings_widening_mismatches(head_bf16_, static_cast<const float*>(head_), elements, count, stream),
     "BF16 head quarter check failed");
  unsigned long long mismatches{};
  cu(cuMemcpyDtoHAsync(&mismatches, staging_, sizeof(mismatches), stream_), "BF16 head check readback failed");
  cu(cuStreamSynchronize(stream_), "BF16 head quarter check failed");
  if (mismatches != 0)
    throw std::runtime_error("V4.1 span head: the BF16 head quarter is not the FP32 quarter's source (" +
                             std::to_string(mismatches) + " of " + std::to_string(elements) + " elements differ)");
  std::fprintf(stderr,
               "[v41-span-head] rank=%u BF16 storage: %lld elements, widening == FP32 quarter, device memory; "
               "spans of >= 2 rows read the BF16 quarter\n",
               rank_, elements);
}

SpanHeadStage::~SpanHeadStage() { release(); }

void SpanHeadStage::release() noexcept {
  if (stream_) static_cast<void>(cuStreamSynchronize(stream_));
  if (blas_) {
    static_cast<void>(cublasDestroy(blas_));
    blas_ = nullptr;
  }
  for (auto* pointer : {&final_, &staging_, &logits_, &final_fp32_, &blas_workspace_, &compare_})
    if (*pointer) {
      static_cast<void>(cuMemFree(*pointer));
      *pointer = 0;
    }
  if (pinned_) {
    static_cast<void>(cuMemFreeHost(pinned_));
    pinned_ = nullptr;
  }
}

// Trace only: the reference into compare_ (the per-row order = the decode's
// call, or the batched FP32 GEMM), then the candidate's and the reference's
// slices on the host. final_fp32_ must hold the rows.
void SpanHeadStage::compare_rows(CUdeviceptr candidate, std::size_t rows, bool reference_batched, const char* label) {
  const auto local_vocab = layout_.local_vocab();
  const auto stride = layout_.stride();
  const float alpha = 1.0F, beta = 0.0F;
  if (reference_batched) {
    blas(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(local_vocab), static_cast<int>(rows),
                      static_cast<int>(hidden), &alpha, head_, CUDA_R_32F, static_cast<int>(hidden),
                      reinterpret_cast<const void*>(final_fp32_), CUDA_R_32F, static_cast<int>(hidden), &beta,
                      reinterpret_cast<void*>(compare_), CUDA_R_32F, static_cast<int>(local_vocab),
                      CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
         "LM head compare rows failed");
  } else {
    for (std::size_t row = 0; row < rows; ++row)
      blas(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(local_vocab), 1, static_cast<int>(hidden),
                        &alpha, head_, CUDA_R_32F, static_cast<int>(hidden),
                        reinterpret_cast<const void*>(final_fp32_ + row * hidden * sizeof(float)), CUDA_R_32F,
                        static_cast<int>(hidden), &beta,
                        reinterpret_cast<void*>(compare_ + row * local_vocab * sizeof(float)), CUDA_R_32F,
                        static_cast<int>(local_vocab), CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
           "LM head compare row failed");
  }
  cu(cuStreamSynchronize(stream_), "span head compare failed");
  std::vector<float> a(local_vocab), b(local_vocab);
  double max_abs = 0.0, max_rel = 0.0;
  unsigned argmax_differ = 0, rows_differ = 0;
  double differ_margin = -1.0;  // D2: the smallest reference top-1 - top-2 gap among argmax-differing rows
  for (std::size_t row = 0; row < rows; ++row) {
    cu(cuMemcpyDtoH(a.data(), candidate + row * stride * sizeof(float), local_vocab * sizeof(float)), "compare copy");
    cu(cuMemcpyDtoH(b.data(), compare_ + row * local_vocab * sizeof(float), local_vocab * sizeof(float)), "compare copy");
    double row_abs = 0.0, row_scale = 0.0;
    std::size_t arg_a = 0, arg_b = 0;
    for (std::size_t i = 0; i < local_vocab; ++i) {
      row_abs = std::max(row_abs, static_cast<double>(std::fabs(a[i] - b[i])));
      row_scale = std::max(row_scale, static_cast<double>(std::fabs(b[i])));
      if (a[i] > a[arg_a]) arg_a = i;
      if (b[i] > b[arg_b]) arg_b = i;
    }
    max_abs = std::max(max_abs, row_abs);
    if (row_scale > 0.0) max_rel = std::max(max_rel, row_abs / row_scale);
    rows_differ += row_abs > 0.0;
    if (arg_a != arg_b) {
      ++argmax_differ;
      float second = -INFINITY;
      for (std::size_t i = 0; i < local_vocab; ++i)
        if (i != arg_b) second = std::max(second, b[i]);
      const double margin = static_cast<double>(b[arg_b]) - static_cast<double>(second);
      differ_margin = differ_margin < 0.0 ? margin : std::min(differ_margin, margin);
    }
  }
  std::fprintf(stderr,
               "[v41-span-head] rank=%u head=%s ref=%s rows=%zu rows_differ=%u max_abs=%.3e max_rel=%.3e "
               "local_argmax_differ=%u differ_min_margin=%.3e\n",
               rank_, label, reference_batched ? "fp32_batched" : "fp32_per_row", rows, rows_differ, max_abs, max_rel,
               argmax_differ, differ_margin);
}

SpanHeadStage::Result SpanHeadStage::run(const void* hc, const float* pre, std::size_t rows,
                                         std::size_t valid_rows, CollectivePort& collective, bool require_finite) {
  // Staging is [world][rows][vocab / world + 1] (span_head_layout.hpp).
  if (hc == nullptr || pre == nullptr || rows == 0 || rows > max_rows || valid_rows == 0 || valid_rows > rows ||
      collective.world() != layout_.world() || collective.rank() != rank_)
    throw std::invalid_argument("V4.1 span head rows/world differ");
  const auto stream = reinterpret_cast<cudaStream_t>(stream_);
  const int w = static_cast<int>(rows);
  const auto local_vocab = layout_.local_vocab();
  const auto stride = layout_.stride();
  // Final collapse + norm per row, exactly the final_norm node (V5).
  rt(mirage_v41_prefill_final_rows(prefill_, hc, pre, norm_weight_, reinterpret_cast<void*>(final_), w, stream),
     "final rows failed");
  // This rank's vocab slice per row into its own chunk of the staging.
  const CUdeviceptr own = staging_ + layout_.chunk_offset(rank_, rows) * sizeof(float);
  // D2: the gemvx twin takes 2..8 rows (decode_gemvx_v41.cu); spans of 9..16 rows
  // take the batched FP32 GEMM below (argmax-equal, W1) until a chunked twin exists.
  if (shared_) {
    // D2: the decode head's kernel per row (tokens == 1 is mirage_v41_lm_head_bf16
    // itself; 2..8 rows its documented same-chain rows form, gated row by row against
    // it in v41_gemvx_storage_twins_test), in launches of <= 8 rows.
    for (std::size_t first = 0; first < rows; first += 8) {
      const std::size_t count = std::min<std::size_t>(8, rows - first);
      rt(mirage_v41_lm_head_bf16_rows(reinterpret_cast<const std::byte*>(final_) + first * hidden * 2,
                                      static_cast<long long>(hidden), head_bf16_,
                                      reinterpret_cast<float*>(own) + first * stride, static_cast<long long>(stride),
                                      static_cast<int>(local_vocab), static_cast<int>(count), static_cast<int>(hidden),
                                      stream),
         "LM head shared rows failed");
    }
    if (compare_ != 0) {
      // D2 report (MIRAGE_V41_SPAN_HEAD_COMPARE=1): the shared head vs the cuBLAS
      // one-row call (the pre-D2 decode head) on the same rows.
      rt(mirage_v41_bindings_bf16_to_fp32(reinterpret_cast<const void*>(final_),
                                          reinterpret_cast<float*>(final_fp32_),
                                          static_cast<long long>(rows * hidden), stream),
         "FP32 final rows failed");
      blas(cublasSetStream(blas_, stream), "cuBLAS stream failed");
      blas(cublasSetWorkspace(blas_, reinterpret_cast<void*>(blas_workspace_), tp4_blas_workspace),
           "cuBLAS workspace failed");
      compare_rows(own, rows, false, "shared_vs_cublas_m1");
    }
  } else if (layout_.world() == 4 && head_bf16_ != nullptr && batched_head() && !exact_ && rows > 1 && rows <= 8) {
    // V1: one read of the BF16 quarter for the w rows (BF16 final rows in, the
    // gemvx Tx 16 chain, FP32 accumulation of the same products as the FP32
    // GEMM): another summation order than the batched GEMM, same inputs.
    rt(mirage_v41_lm_head_bf16_rows(reinterpret_cast<const void*>(final_), static_cast<long long>(hidden), head_bf16_,
                                    reinterpret_cast<float*>(own), static_cast<long long>(stride),
                                    static_cast<int>(local_vocab), w, static_cast<int>(hidden), stream),
       "LM head BF16 rows failed");
    if (compare_ != 0) {
      rt(mirage_v41_bindings_bf16_to_fp32(reinterpret_cast<const void*>(final_),
                                          reinterpret_cast<float*>(final_fp32_),
                                          static_cast<long long>(rows * hidden), stream),
         "FP32 final rows failed");
      blas(cublasSetStream(blas_, stream), "cuBLAS stream failed");
      blas(cublasSetWorkspace(blas_, reinterpret_cast<void*>(blas_workspace_), tp4_blas_workspace),
           "cuBLAS workspace failed");
      compare_rows(own, rows, true, "bf16_rows");
      compare_rows(own, rows, false, "bf16_rows");
    }
  } else if (layout_.world() == 4) {
    // World 4: per row, torch's F.linear(x.float(), W) on the FP32 quarter —
    // the decode node's call (plugin.cpp launch_lm_head_local), so every
    // verify row equals the one-row decode logits.
    rt(mirage_v41_bindings_bf16_to_fp32(reinterpret_cast<const void*>(final_),
                                        reinterpret_cast<float*>(final_fp32_),
                                        static_cast<long long>(rows * hidden), stream),
       "FP32 final rows failed");
    blas(cublasSetStream(blas_, stream), "cuBLAS stream failed");
    blas(cublasSetWorkspace(blas_, reinterpret_cast<void*>(blas_workspace_), tp4_blas_workspace),
         "cuBLAS workspace failed");
    const float alpha = 1.0F, beta = 0.0F;
    const auto per_row = [&](CUdeviceptr out, std::size_t out_stride) {
      for (std::size_t row = 0; row < rows; ++row)
        blas(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(local_vocab), 1, static_cast<int>(hidden),
                          &alpha, head_, CUDA_R_32F, static_cast<int>(hidden),
                          reinterpret_cast<const void*>(final_fp32_ + row * hidden * sizeof(float)), CUDA_R_32F,
                          static_cast<int>(hidden), &beta,
                          reinterpret_cast<void*>(out + row * out_stride * sizeof(float)), CUDA_R_32F,
                          static_cast<int>(local_vocab), CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
             "LM head row failed");
    };
    if (batched_head() && !exact_ && rows > 1) {
      // One FP32 GEMM over the w rows: the 662 MB quarter is read once (~2.8 ms)
      // instead of once per row. Same FP32 math; cuBLAS's M = w accumulation
      // order differs from the M = 1 call's, so verify-row logits can differ in
      // the last bits from the one-row decode (DeepSeek's DSpark serving computes
      // verify logits batched too). Opt-out: MIRAGE_V41_SPAN_HEAD_BATCHED=0.
      blas(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(local_vocab), static_cast<int>(rows),
                        static_cast<int>(hidden), &alpha, head_, CUDA_R_32F, static_cast<int>(hidden),
                        reinterpret_cast<const void*>(final_fp32_), CUDA_R_32F, static_cast<int>(hidden), &beta,
                        reinterpret_cast<void*>(own), CUDA_R_32F, static_cast<int>(stride), CUBLAS_COMPUTE_32F_PEDANTIC,
                        CUBLAS_GEMM_DEFAULT),
           "LM head rows failed");
      if (compare_ != 0) compare_rows(own, rows, false, "fp32_batched");
    } else {
      per_row(own, stride);
    }
  } else {
    rt(mirage_v41_lm_head_bf16_rows(reinterpret_cast<const void*>(final_), static_cast<long long>(hidden), head_,
                                    reinterpret_cast<float*>(own), static_cast<long long>(stride),
                                    static_cast<int>(local_vocab), w, static_cast<int>(hidden), stream),
       "LM head rows failed");
  }
  // The extra word of row 0: this rank's valid rows (integer bits in an FP32 slot; the gather copies bytes).
  const CUdeviceptr own_word = staging_ + layout_.valid_word(rank_, rows) * sizeof(float);
  cu(cuMemsetD32Async(own_word, static_cast<unsigned>(valid_rows), 1, stream_), "valid-rows word failed");
  if(require_finite)
    rt(mirage_v41_bindings_finite_head(reinterpret_cast<const float*>(own),w,static_cast<int>(local_vocab),
          static_cast<int>(stride),reinterpret_cast<unsigned*>(own_word),stream),
       "joint finite-logit validation failed");
  // One rank-ordered all-gather of every rank's chunk (rank r's at staging + r * bytes).
  collective.all_gather(reinterpret_cast<void*>(staging_), layout_.chunk_floats(rows) * sizeof(float));
  // Full logits [rows][129280]: rank r's slice of row j at column r * vocab / world.
  for (std::uint32_t source = 0; source < layout_.world(); ++source) {
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcDevice = staging_ + layout_.chunk_offset(source, rows) * sizeof(float);
    copy.srcPitch = stride * sizeof(float);
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstDevice = logits_ + layout_.logits_column(source) * sizeof(float);
    copy.dstPitch = vocab * sizeof(float);
    copy.WidthInBytes = local_vocab * sizeof(float);
    copy.Height = rows;
    cu(cuMemcpy2DAsync(&copy, stream_), "logits assembly failed");
    cu(cuMemcpyDtoHAsync(pinned_ + source, staging_ + layout_.valid_word(source, rows) * sizeof(float),
                         sizeof(std::uint32_t), stream_),
       "valid-rows readback failed");
  }
  cu(cuStreamSynchronize(stream_), "span head failed");
  const auto usable = span_usable_rows({pinned_, layout_.world()}, rows);
  return {LogitsView{reinterpret_cast<const void*>(logits_), rows * vocab}, usable};
}

}  // namespace mirage::experiments::deepseek_v41::serve
