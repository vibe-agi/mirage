// Chunked prefill of the V4 layer-shell nodes (PrefillChunkV1, prefill contract
// R): the Plugin-internal side of ModelSession::run_state_only_chunk. The
// layer-shell Plugin classifies the node and forwards the launch here while a
// chunk is staged; the FFN Plugins run the M-row twins of their M = 1 kernels
// (prefill_ffn.hpp) themselves.
#pragma once

#include "mirage/backends/deepseek_v4_ffn/plugin.hpp"

#include <cublas_v2.h>
#include <cuda.h>

#include <cstddef>
#include <cstdint>

namespace mirage::backends::deepseek_v4_ffn {

enum class ShellChunkNode { embedding, prepare, finish };

struct ShellChunkContext final {
  const ActivationInput* activation{};
  CUfunction embedding{};   // layer-shell glue deepseek_v4_embedding_expand
  CUfunction woa_quant{};   // the serving WO-A quant (frozen Triton cubin)
  cublasHandle_t blas{};    // the Plugin's pedantic handle; the caller holds its lock
  std::size_t blas_bytes{}; // the decode's cuBLAS workspace bytes (node workspace prefix)
  // The node's decode runs the pre-R-idx index lists (p16/p256 nodes with
  // MIRAGE_V4_LEGACY_INDEX_LISTS / A/B bit 262144); otherwise contract R-idx.
  bool legacy_lists{};
};

// Opts every prefill kernel into its shared-memory plan (fp8 GEMM, WO, sparse
// attention); called once from the Plugin's create, outside any graph capture.
bool prepare_prefill_chunk() noexcept;

// One layer-shell launch of a staged chunk (activation->prefill_chunk rows at
// request.position): embedding of every row, the attention side of a serving
// prepare node (ratio 0/4/128, the index-list semantics the node's decode runs)
// as one M-row launch, or the layer output hc_post of every row. Returns a
// KernelStatusV1.
std::int32_t launch_shell_prefill_chunk(const ShellChunkContext& context,
                                        const ResidentLaunchV1& request, ShellChunkNode node,
                                        int ratio, int compressed_rows) noexcept;

// Row r of a chunk buffer with `row_bytes` per row.
inline void* chunk_row(void* base, std::size_t row, std::size_t row_bytes) noexcept {
  return static_cast<std::byte*>(base) + row * row_bytes;
}

}  // namespace mirage::backends::deepseek_v4_ffn
