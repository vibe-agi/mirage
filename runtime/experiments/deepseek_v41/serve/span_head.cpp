#include "span_head.hpp"

#include "mirage/backends/deepseek_v41_ffn/decode_gemvx_v41.h"
#include "prefill_v41.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

extern "C" cudaError_t mirage_v41_bindings_finite_head(const float*,int,int,int,unsigned*,cudaStream_t);
extern "C" cudaError_t mirage_v41_bindings_bf16_to_fp32(const void*,float*,long long,cudaStream_t);

namespace mirage::experiments::deepseek_v41::serve {

namespace {

void cu(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(std::string("V4.1 span head: ") + what);
}
// torch's F.linear on GB10 runs cuBLAS gemv algo 13 option 75 only with a
// workspace of at least this size (a 4 MiB workspace selects option 11).
constexpr std::size_t tp4_blas_workspace = 32U * 1024U * 1024U;
// MIRAGE_V41_SPAN_HEAD_BATCHED=1: the world-4 span head as one M = rows GEMM
// (see run()); unset: one GEMM per row, identical to the one-row decode logits.
bool batched_head() noexcept {
  static const bool on = [] {
    const char* value = std::getenv("MIRAGE_V41_SPAN_HEAD_BATCHED");
    return value != nullptr && std::string_view(value) == "1";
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
                             std::uint32_t rank, std::uint32_t world, CUstream stream)
    : prefill_(prefill), norm_weight_(norm_weight), head_(head), rank_(rank), layout_(world), stream_(stream) {
  if (prefill_ == nullptr || norm_weight_ == nullptr || head_ == nullptr || rank_ >= layout_.world())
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
    }
    void* host{};
    cu(cuMemHostAlloc(&host, layout_.pinned_bytes(), 0), "pinned word allocation failed");
    pinned_ = static_cast<std::uint32_t*>(host);
  } catch (...) {
    release();
    throw;
  }
}

SpanHeadStage::~SpanHeadStage() { release(); }

void SpanHeadStage::release() noexcept {
  if (stream_) static_cast<void>(cuStreamSynchronize(stream_));
  if (blas_) {
    static_cast<void>(cublasDestroy(blas_));
    blas_ = nullptr;
  }
  for (auto* pointer : {&final_, &staging_, &logits_, &final_fp32_, &blas_workspace_})
    if (*pointer) {
      static_cast<void>(cuMemFree(*pointer));
      *pointer = 0;
    }
  if (pinned_) {
    static_cast<void>(cuMemFreeHost(pinned_));
    pinned_ = nullptr;
  }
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
  if (layout_.world() == 4) {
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
    if (batched_head() && rows > 1) {
      // One FP32 GEMM over the w rows: the 662 MB quarter is read once (~2.8 ms)
      // instead of once per row. Same FP32 math; cuBLAS's M = w accumulation
      // order differs from the M = 1 call's, so verify-row logits can differ in
      // the last bits from the one-row decode (DeepSeek's DSpark serving computes
      // verify logits batched too). Opt-in: MIRAGE_V41_SPAN_HEAD_BATCHED=1.
      blas(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(local_vocab), static_cast<int>(rows),
                        static_cast<int>(hidden), &alpha, head_, CUDA_R_32F, static_cast<int>(hidden),
                        reinterpret_cast<const void*>(final_fp32_), CUDA_R_32F, static_cast<int>(hidden), &beta,
                        reinterpret_cast<void*>(own), CUDA_R_32F, static_cast<int>(stride), CUBLAS_COMPUTE_32F_PEDANTIC,
                        CUBLAS_GEMM_DEFAULT),
           "LM head rows failed");
    } else {
      for (std::size_t row = 0; row < rows; ++row)
        blas(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(local_vocab), 1, static_cast<int>(hidden),
                          &alpha, head_, CUDA_R_32F, static_cast<int>(hidden),
                          reinterpret_cast<const void*>(final_fp32_ + row * hidden * sizeof(float)), CUDA_R_32F,
                          static_cast<int>(hidden), &beta,
                          reinterpret_cast<void*>(own + row * stride * sizeof(float)), CUDA_R_32F,
                          static_cast<int>(local_vocab), CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
             "LM head row failed");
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
