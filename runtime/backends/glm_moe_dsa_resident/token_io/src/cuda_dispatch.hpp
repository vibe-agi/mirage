#pragma once

#include "mirage/kernel_plugin.hpp"

namespace mirage::backends::glm_moe_dsa_resident::token_io_detail {

enum class Operation { embedding, greedy_argmax, unsupported };

[[nodiscard]] void* current_context() noexcept;
[[nodiscard]] KernelStatusV1 prepare() noexcept;
[[nodiscard]] KernelStatusV1 launch(Operation operation,
                                  const ResidentLaunchV1& request) noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident::token_io_detail
