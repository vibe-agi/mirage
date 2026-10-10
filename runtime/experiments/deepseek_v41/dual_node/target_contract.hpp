#pragma once

#include "mirage/backends/deepseek_v41_ffn/expert_backend.hpp"

#include <string_view>

namespace mirage::experiments::deepseek_v41::dual_node {
struct V41TargetContract final {
  std::string_view model_id;
  std::string_view revision;
  std::string_view kernel_id;
  std::string_view quantization_id;
  mirage::backends::deepseek_v41_ffn::V41ExpertBackend backend;
};

// Select executable compatibility only after the native package has been admitted.
[[nodiscard]] const V41TargetContract& require_v41_kernel(
    std::string_view kernel_id, std::string_view quantization_id);
[[nodiscard]] const V41TargetContract& require_v41_target(
    std::string_view model_id, std::string_view revision,
    std::string_view kernel_id, std::string_view quantization_id);
}
