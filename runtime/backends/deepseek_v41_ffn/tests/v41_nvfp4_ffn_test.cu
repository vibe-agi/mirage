#include "mirage/backends/deepseek_v41_ffn/nvfp4_plugin.hpp"
#include "prefill_ffn_v41.cuh"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

void test_workspace_contract() {
  const auto old_bytes = mirage_v41_prefill_ffn_workspace_bytes(32768, 16384);
  assert(old_bytes != 0);
#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
  const auto native_bytes = mirage_v41_prefill_ffn_workspace_bytes_for(
      V41ExpertBackend::nvfp4_v1, 32768, 16384);
  assert(native_bytes > old_bytes);
#else
  assert(mirage_v41_prefill_ffn_workspace_bytes_for(
             V41ExpertBackend::nvfp4_v1, 32768, 16384) == 0);
#endif
}

void test_plugin_identity_and_fail_closed_launch() {
  const auto& plugin = mirage::backends::deepseek_v41_ffn::nvfp4_routed_plugin();
  assert(std::strcmp(plugin.plugin_id, "mirage.deepseek_v41.nvfp4.routed.v1") == 0);
  assert(plugin.kernel_count == 1);
  assert(std::strcmp(plugin.kernel_ids[0], "deepseek_v41.nvfp4_routed_expert.v1") == 0);
  mirage::PackageKernelDescriptor bad{};
  const char* reason = nullptr;
  assert(!plugin.validate_package(&bad, &reason));
  assert(reason != nullptr);
}

}  // namespace

int main() {
  test_workspace_contract();
  test_plugin_identity_and_fail_closed_launch();
  std::puts("mirage_deepseek_v41_nvfp4_ffn_test: PASS");
  return 0;
}
