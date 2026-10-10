#include "target_contract.hpp"

#include <stdexcept>

namespace mirage::experiments::deepseek_v41::dual_node {
namespace {
constexpr V41TargetContract kLegacy{
    "deepseek-ai/DeepSeek-V4.1-Flash", "dba1be0a40aa45a94ad051997016db3960a90277",
    "deepseek_v41.fp4_routed_expert.v1", "fp4-e2m1-ue8m0-group32-v1",
    mirage::backends::deepseek_v41_ffn::V41ExpertBackend::mxfp4_v1};
constexpr V41TargetContract kNvfp4{
    "nvidia/DeepSeek-V4.1-Flash-NVFP4", "3431dde3247c13b5957f682b1e3c6fcae2566079",
    "deepseek_v41.nvfp4_routed_expert.v1", "nvfp4-e2m1-e4m3-group16-w4a4-v1",
    mirage::backends::deepseek_v41_ffn::V41ExpertBackend::nvfp4_v1};
}

const V41TargetContract& require_v41_kernel(std::string_view kernel_id, std::string_view quantization_id) {
  for (const auto* target : {&kLegacy, &kNvfp4})
    if (target->kernel_id == kernel_id && target->quantization_id == quantization_id) return *target;
  throw std::invalid_argument("DeepSeek V4.1 kernel tuple is not admitted");
}

const V41TargetContract& require_v41_target(
    std::string_view model_id, std::string_view revision,
    std::string_view kernel_id, std::string_view quantization_id) {
  for (const auto* target : {&kLegacy, &kNvfp4})
    if (target->model_id == model_id && target->revision == revision &&
        target->kernel_id == kernel_id && target->quantization_id == quantization_id)
      return *target;
  throw std::invalid_argument("DeepSeek V4.1 target tuple is not admitted");
}
}
