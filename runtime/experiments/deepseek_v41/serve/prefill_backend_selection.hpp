#pragma once

#include "mirage/backends/deepseek_v41_ffn/expert_backend.hpp"

#include <cstring>
#include <stdexcept>
#include <cstdlib>

namespace mirage::experiments::deepseek_v41::serve {

// Environment selection is intentionally limited to the already validated
// legacy backend.  NVFP4 becomes selectable only when Task 5 supplies the
// authenticated target contract, package provenance, activation leases, and
// completion-fence binder; a shell variable cannot stand in for those facts.
inline mirage::backends::deepseek_v41_ffn::V41ExpertBackend
expert_backend_from_environment(const char* value) {
  using Backend = mirage::backends::deepseek_v41_ffn::V41ExpertBackend;
  if (value == nullptr || *value == '\0' || std::strcmp(value, "mxfp4") == 0)
    return Backend::mxfp4_v1;
  if (std::strcmp(value, "nvfp4") == 0) {
    const char* manifest = std::getenv("MIRAGE_TARGET_MANIFEST");
    if (manifest != nullptr && *manifest != '\0') return Backend::nvfp4_v1;
    throw std::runtime_error("NVFP4 requires MIRAGE_TARGET_MANIFEST");
  }
  throw std::runtime_error("MIRAGE_V41_EXPERT_BACKEND must be mxfp4");
}

}  // namespace mirage::experiments::deepseek_v41::serve
