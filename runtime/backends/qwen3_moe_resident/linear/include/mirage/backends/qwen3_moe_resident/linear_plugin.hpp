#pragma once

#include "mirage/kernel_plugin.hpp"
#include <memory>

namespace mirage::backends::qwen3_moe_resident {

// Private activation seam. Runtime drains every borrowed stream before destroy;
// the instance retains this actual context owner and never owns launch buffers.
// C1 descriptors remain valid. C1024 requires both captured dynamic-M QKV/O
// artifacts in the binary; actual 1<=T<=C. T1 retains the original swap GEMM.
// Workspace: C*K FP8 bytes, then align_up(C,4)*ceil(K/512)*4 scale bytes;
// alignment256. Valid scales use dynamic stride align_up(T,4), not C.
struct LinearActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

[[nodiscard]] const ResidentKernelPluginV1& linear_plugin() noexcept;

}  // namespace mirage::backends::qwen3_moe_resident
