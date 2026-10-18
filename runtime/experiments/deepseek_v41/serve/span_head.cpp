#include "span_head.hpp"

#include "mirage/backends/deepseek_v41_ffn/decode_gemvx_v41.h"
#include "prefill_v41.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

extern "C" cudaError_t mirage_v41_bindings_finite_head(const float*,int,int,int,unsigned*,cudaStream_t);

namespace mirage::experiments::deepseek_v41::serve {

namespace {

void cu(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(std::string("V4.1 span head: ") + what);
}
void rt(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("V4.1 span head: ") + what + ": " + cudaGetErrorString(status));
}

}  // namespace

SpanHeadStage::SpanHeadStage(const MirageV41Prefill* prefill, const void* norm_weight, const void* head,
                             std::uint32_t rank, CUstream stream)
    : prefill_(prefill), norm_weight_(norm_weight), head_(head), rank_(rank), stream_(stream) {
  if (prefill_ == nullptr || norm_weight_ == nullptr || head_ == nullptr || rank_ > 1)
    throw std::invalid_argument("V4.1 span head inputs differ");
  try {
    cu(cuMemAlloc(&final_, max_rows * hidden * 2), "final rows allocation failed");
    cu(cuMemAlloc(&staging_, 2 * max_rows * stride * sizeof(float)), "gather staging allocation failed");
    cu(cuMemAlloc(&logits_, max_rows * vocab * sizeof(float)), "logits allocation failed");
    void* host{};
    cu(cuMemHostAlloc(&host, 2 * sizeof(std::uint32_t), 0), "pinned word allocation failed");
    pinned_ = static_cast<std::uint32_t*>(host);
  } catch (...) {
    release();
    throw;
  }
}

SpanHeadStage::~SpanHeadStage() { release(); }

void SpanHeadStage::release() noexcept {
  if (stream_) static_cast<void>(cuStreamSynchronize(stream_));
  for (auto* pointer : {&final_, &staging_, &logits_})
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
  // Staging is [world][rows][half+1] for world=2 (colsplit vocab halves) until R2.
  if (hc == nullptr || pre == nullptr || rows == 0 || rows > max_rows || valid_rows == 0 || valid_rows > rows ||
      collective.world() != 2 || collective.rank() >= collective.world() || collective.rank() != rank_)
    throw std::invalid_argument("V4.1 span head rows/world differ");
  const auto stream = reinterpret_cast<cudaStream_t>(stream_);
  const int w = static_cast<int>(rows);
  // Final collapse + norm per row, exactly the final_norm node (V5).
  rt(mirage_v41_prefill_final_rows(prefill_, hc, pre, norm_weight_, reinterpret_cast<void*>(final_), w, stream),
     "final rows failed");
  // This rank's vocab half per row into its own chunk of the staging ([rank][rows][64641]).
  const std::size_t chunk_floats = rows * stride;
  const CUdeviceptr own = staging_ + rank_ * chunk_floats * sizeof(float);
  rt(mirage_v41_lm_head_bf16_rows(reinterpret_cast<const void*>(final_), static_cast<long long>(hidden), head_,
                                  reinterpret_cast<float*>(own), static_cast<long long>(stride),
                                  static_cast<int>(vocab_half), w, static_cast<int>(hidden), stream),
     "LM head rows failed");
  // The extra word of row 0: this rank's valid rows (integer bits in an FP32 slot; the gather copies bytes).
  cu(cuMemsetD32Async(own + vocab_half * sizeof(float), static_cast<unsigned>(valid_rows), 1, stream_),
     "valid-rows word failed");
  if(require_finite)
    rt(mirage_v41_bindings_finite_head(reinterpret_cast<const float*>(own),w,static_cast<int>(vocab_half),
          static_cast<int>(stride),reinterpret_cast<unsigned*>(own+vocab_half*sizeof(float)),stream),
       "joint finite-logit validation failed");
  // One all-gather of both ranks' chunks (rank r's at staging + r * bytes).
  collective.all_gather(reinterpret_cast<void*>(staging_), chunk_floats * sizeof(float));
  // Full logits [rows][129280]: rank r's half of row j at column 64640 r.
  for (std::uint32_t source = 0; source < 2; ++source) {
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcDevice = staging_ + source * chunk_floats * sizeof(float);
    copy.srcPitch = stride * sizeof(float);
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstDevice = logits_ + source * vocab_half * sizeof(float);
    copy.dstPitch = vocab * sizeof(float);
    copy.WidthInBytes = vocab_half * sizeof(float);
    copy.Height = rows;
    cu(cuMemcpy2DAsync(&copy, stream_), "logits assembly failed");
    cu(cuMemcpyDtoHAsync(pinned_ + source, staging_ + (source * chunk_floats + vocab_half) * sizeof(float),
                         sizeof(std::uint32_t), stream_),
       "valid-rows readback failed");
  }
  cu(cuStreamSynchronize(stream_), "span head failed");
  const auto usable = std::min<std::size_t>(pinned_[0], pinned_[1]);
  if (usable == 0 || usable > rows) throw std::runtime_error("V4.1 span head: the ranks' valid rows differ");
  return {LogitsView{reinterpret_cast<const void*>(logits_), rows * vocab}, usable};
}

}  // namespace mirage::experiments::deepseek_v41::serve
