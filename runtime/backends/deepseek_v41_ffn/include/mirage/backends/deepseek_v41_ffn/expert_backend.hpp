#pragma once

#include <cstdint>

namespace mirage::backends::deepseek_v41_ffn {

// CUDA-independent identity shared by the host planner and the FFN entry
// points.  Keeping the old value first preserves the legacy ABI defaults.
enum class V41ExpertBackend : std::uint8_t {
  mxfp4_v1 = 0,
  nvfp4_v1 = 1,
};

}  // namespace mirage::backends::deepseek_v41_ffn
