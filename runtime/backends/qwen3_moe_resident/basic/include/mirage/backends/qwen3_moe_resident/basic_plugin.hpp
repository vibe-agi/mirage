#pragma once

#include "mirage/kernel_plugin.hpp"

#include <cstddef>
#include <memory>

namespace mirage::backends::qwen3_moe_resident {

// Private first-instance contract, never a Generic Runtime constant.
inline constexpr std::size_t basic_hidden_size = 2048;
inline constexpr std::size_t basic_vocabulary_size = 151936;
inline constexpr std::size_t basic_expert_count = 128;
inline constexpr std::size_t basic_top_k = 8;
inline constexpr std::size_t basic_batch_capacity = 1024;
inline constexpr std::size_t basic_embedding_batch_workspace_bytes = 256;
// Candidate supplied cuBLAS workspace, not a measured algorithm minimum.
inline constexpr std::size_t basic_linear_workspace_bytes = 32 * 1024 * 1024;

struct BasicActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

// BF16 token I/O, four IR-semantic RMSNorm ports, router/head GemmEx and FP32
// softmax/ordered Top8. Row capacity is 1 or 1024; launch.tokens selects the
// active prefix. Final norm reads its last active row; head/greedy stay one row.
// Create preloads selected native functions and warms all admitted BLAS token
// counts in the owned current context. Singleton readouts accept the maximum
// row capacity of the selected nodes in this same Plugin instance.
// Launch uses only borrowed views and the caller's explicit stream/workspace;
// Runtime must drain all streams before destroy. No callback throws.
// Invalid device token IDs trap before any embedding output. Nonfinite
// selection rows trap before that row's output; already submitted other rows
// may have written. These errors require retiring/rebuilding the CUDA context,
// not reset, and Runtime must not publish a failed forward's partial outputs.
[[nodiscard]] const ResidentKernelPluginV1& basic_plugin() noexcept;

} // namespace mirage::backends::qwen3_moe_resident
