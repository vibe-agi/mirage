#include "cuda_dispatch.hpp"

namespace mirage::backends::glm_moe_dsa_resident {
namespace test_support {

int gate_launches = 0;
int topk_launches = 0;
int gate_preparations = 0;
int topk_preparations = 0;
bool fail_preparation = false;
void* current_context = reinterpret_cast<void*>(0x1000);

}  // namespace test_support

void* current_router_cuda_context() noexcept {
  return test_support::current_context;
}

KernelStatusV1 prepare_router_gate_m1_cuda() noexcept {
  ++test_support::gate_preparations;
  return test_support::fail_preparation ? KernelStatusV1::launch_failure
                                        : KernelStatusV1::success;
}

KernelStatusV1 prepare_router_topk_m1_cuda() noexcept {
  ++test_support::topk_preparations;
  return test_support::fail_preparation ? KernelStatusV1::launch_failure
                                        : KernelStatusV1::success;
}

KernelStatusV1 launch_router_gate_m1_cuda(
    const ResidentLaunchV1&) noexcept {
  ++test_support::gate_launches;
  return KernelStatusV1::success;
}

KernelStatusV1 launch_router_topk_m1_cuda(
    const ResidentLaunchV1&) noexcept {
  ++test_support::topk_launches;
  return KernelStatusV1::success;
}

}  // namespace mirage::backends::glm_moe_dsa_resident
