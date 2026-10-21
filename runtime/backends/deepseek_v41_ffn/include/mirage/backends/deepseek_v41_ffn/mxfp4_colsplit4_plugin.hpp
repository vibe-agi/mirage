#pragma once
// TP4 routed experts in the official MXFP4 format, column split four ways
// (colsplit4, mxfp4_colsplit.hpp), with the shared Expert folded into the
// routed node: the served TP4 FFN. Decode only (tokens 1, 2, 16 capacities;
// spans run per token); layer-major prefill is mirage_v41_prefill_ffn
// (create_colsplit with the mxfp4_v1 backend).
//
// Node (M2's TP4 plan): kernel id mxfp4_colsplit4::kernel_id, inputs
// [ffn_input BF16 [cap, 5120], route_ids INT32 [cap, 6], route_weights FP32
// [cap, 6]], outputs [routed FP32 [cap, 5120], shared BF16 [cap, 5120]],
// resident operands = the whole shared Expert (w1, w1 scale, w2, w2 scale, w3,
// w3 scale; FP8 / UE8M0, the shared node's shapes), workspace
// cap * workspace_bytes_per_token. Both outputs are complete on every rank
// in stream order when launch returns: the launch runs, per token, one
// in-place activation all_gather (BF16 SwiGLU parts, 2,240 words per rank)
// and one output all_gather (1,920 words per rank), grouped across tokens
// through side_gather_fp32 when present.
#include "mirage/kernel_plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/nvfp4_plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"

#include <cstddef>
#include <cstdint>

namespace mirage::backends::deepseek_v41_ffn {

inline constexpr std::size_t mxfp4_colsplit4_workspace_bytes_per_token = 91'392;

// Registration (plugin id mirage.deepseek_v41.mxfp4.colsplit4.v1). create()
// takes the rank's ActivationInput: tensor_parallel_world = 4, its rank,
// all_gather_fp32 (side_gather_fp32 optional).
[[nodiscard]] const RoutedExpertKernelPluginV1& mxfp4_colsplit4_routed_plugin() noexcept;
// The six operand views of TP4 rank `rank`'s package (ranks 0/1 share one
// table, ranks 2/3 the other).
[[nodiscard]] PackageKernelDescriptor mxfp4_colsplit4_package_descriptor(
    std::uint32_t rank, std::size_t workspace_max_tokens) noexcept;
// Direct entry (the Plugin's launch() calls it with the node's operands):
// routes / ordinals as RoutedColsplitLaunch; `shared` null runs the routed
// experts only (partial complete, no shared output).
[[nodiscard]] KernelStatusV1 launch_mxfp4_colsplit4(void* instance,
                                                    const RoutedColsplitLaunch&) noexcept;
// Sticky per-instance flag: true if some routed group sum of this rank's
// columns was nonfinite since the previous call (then cleared). Read after
// stream completion. (The replicated MXFP4 path has no such check; serve
// decides whether to reject.)
[[nodiscard]] bool mxfp4_colsplit4_nonfinite(void* instance) noexcept;

}  // namespace mirage::backends::deepseek_v41_ffn
