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
//
// Resident Windows (the `resident` extension; PackageRuntime::
// prepare_resident_window binds the domain's expert_count blocks): a
// ResidentRoutedLaunchV1 runs w rows of one step with the routes resolved on
// the device (no host route read), two all-gathers per layer whatever w:
//   * target domains (layer < 40, 384 experts, top-6; whole shared tensors as
//     operands): rows w = launch.tokens, 1 <= w <= min(cap, 8). w = 1 is the
//     production decode path (cuda/mxfp4_colsplit_v41.cuh up_routed /
//     down_routed, optional CUDA graphs); w > 1 the multi-row path (rows_up /
//     rows_down: the union of the rows' experts read once per rank, every
//     row bit-identical to its one-token result). The verify span (M10)
//     passes its w consecutive rows in inputs[0..2] rows 0..w-1. M13: the
//     shared Expert's W1 / W3 rows are split per w so ranks 0 / 1 (25 % more
//     routed up columns) take fewer of them (MIRAGE_V41_COLSPLIT4_SHARED_SPLIT, the
//     plugin's table; "0" = the even quarters); same bits for every split.
//   * drafter domains (layers 40..42, 128 experts, top-3; the six shared
//     operands are THIS RANK's row quarters [576, 5120] / [18, 160] /
//     [1280, 2304] / [40, 72] / [576, 5120] / [18, 160], read at offset 0):
//     rows = the node's capacity (the drafter's 5 block rows, <= 8);
//     launch.tokens carries E (1..128, the drafter's valid window rows) and is
//     not a row count (deepseek_v41_dspark_plan.py, REUSED_KERNEL_NEEDS).
//     Fold groups are 32 experts wide (the official EP4 partials of 128).
// The device status word (zero at step start) gets bit 1 for an id outside
// the domain or repeated within a row (no weights touched; outputs undefined)
// and bit 2 for a nonfinite group sum. The node's workspace (cap x 91,392 B)
// covers every w <= cap. Node capacities 1..16 are admitted up to
// max(package workspace_max_tokens, 8): the package's capacity bounds the
// host-routed launch (tokens <= it), Windows run from the node's workspace.
// The host-routed launch() entries serve target domains only.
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
