#pragma once
#include "mirage/kernel_plugin.hpp"
#include <cstddef>
#include <memory>

namespace mirage::backends::qwen3_moe_resident {
// Preserve old C1 descriptors; C1024 holds one I64 position per capacity row.
inline constexpr std::size_t qk_rope_workspace_bytes = 256;
inline constexpr std::size_t qk_rope_prefill_capacity = 1024;
inline constexpr std::size_t qk_rope_prefill_workspace_bytes = 8192;
struct QkRopeActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};
// Private C1 or C1024 /32Q/4KV/D128: no Generic Runtime/model branch.
// Position indexes the admitted BF16 cos64/sin64 table, capacity 1..8192.
// Actual 1<=T<=C uses position+i. Workspace is 256B(C1) or 8192B(C1024),
// alignment256; tensor pointers require 16-alignment.
// All native loading belongs to create; launch borrows only the caller's
// read-only operands, three disjoint outputs and explicit CUDA stream.
// A same-stream bit-copy/scalar helper precedes the unchanged normal-graph AOT
// QK/RoPE kernel. No alternate eager or rewritten norm/RoPE arithmetic is used.
// Runtime must drain submitted work before destroy. No callback throws.
[[nodiscard]] const ResidentKernelPluginV1& qk_rope_plugin() noexcept;
} // namespace mirage::backends::qwen3_moe_resident
