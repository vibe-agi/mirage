#include "expert_binding.hpp"
#include "target_contract.hpp"

#include <cassert>
#include <stdexcept>

int main() {
  using namespace mirage::experiments::deepseek_v41::dual_node;
  const auto& nv = require_v41_target(
      "nvidia/DeepSeek-V4.1-Flash-NVFP4",
      "3431dde3247c13b5957f682b1e3c6fcae2566079",
      "deepseek_v41.nvfp4_routed_expert.v1",
      "nvfp4-e2m1-e4m3-group16-w4a4-v1");
  assert(nv.backend == mirage::backends::deepseek_v41_ffn::V41ExpertBackend::nvfp4_v1);
  bool rejected = false;
  try {
    static_cast<void>(require_v41_target(nv.model_id, nv.revision, nv.kernel_id, "stale"));
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
  const auto descriptor = nvfp4_package_descriptor({
      19'910'656, 11'149'568, 4096, 16,
      {0, 6'635'528, 13'271'056},
      {5'898'240, 5'898'240, 5'898'240},
      {737'280, 737'280, 737'280}});
  assert(descriptor.view_count == 12 && descriptor.workspace_max_tokens == 16);
  return 0;
}
