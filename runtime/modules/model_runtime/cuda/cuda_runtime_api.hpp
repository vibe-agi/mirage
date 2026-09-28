#pragma once

#include "cuda_api.hpp"

#include <memory>

namespace mirage::model_runtime_candidate::cuda {

// CUDA host-visible allocation policy, independent of model/Plan/Plugin ABI.
// Fixed for this API lifetime; unsupported registration is an error, never a
// request to silently fall back to another placement.
enum class HostMemoryPolicy : unsigned char { pinned, registered };

// Creates the production CudaApi implementation backed directly by cudart.
// Linking this factory is optional so host-only Runtime tests do not require a
// CUDA toolkit or driver.
[[nodiscard]] std::shared_ptr<CudaApi> make_cuda_runtime_api();
[[nodiscard]] std::shared_ptr<CudaApi> make_cuda_runtime_api(HostMemoryPolicy policy);

}  // namespace mirage::model_runtime_candidate::cuda
