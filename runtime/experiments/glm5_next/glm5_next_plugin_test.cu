#include "glm5_next_plugin.cuh"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>

namespace {

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main() {
  using namespace mirage;
  using namespace mirage::experiments::glm5_next;
  try {
    TensorViewDescriptor views[] = {
        {"w13_weight", w13_offset, w2_offset - w13_offset,
         ScalarType::fp8_e4m3, 2, {4096, 4096, 0, 0}, {4096, 1, 0, 0}},
        {"w2_weight", w2_offset, w13_scale_offset - w2_offset,
         ScalarType::fp8_e4m3, 2, {4096, 2048, 0, 0}, {2048, 1, 0, 0}},
        {"w13_weight_scale_inv", w13_scale_offset,
         w2_scale_offset - w13_scale_offset, ScalarType::fp32, 2,
         {32, 32, 0, 0}, {32, 1, 0, 0}},
        {"w2_weight_scale_inv", w2_scale_offset,
         expert_useful_bytes - w2_scale_offset, ScalarType::fp32, 2,
         {32, 16, 0, 0}, {16, 1, 0, 0}},
    };
    PackageKernelDescriptor descriptor{
        expert_kernel_id,
        "sm_121",
        "fp8-e4m3-block128-dynamic-w8a8",
        expert_stored_bytes,
        w8a8_workspace_bytes,
        views,
        4,
        4096,
        1,
    };
    const char* reason = nullptr;
    require(validate_expert_descriptor(&descriptor, &reason),
            "valid descriptor was rejected");

    auto invalid = descriptor;
    invalid.target_sm = "sm_120";
    require(!validate_expert_descriptor(&invalid, &reason),
            "wrong target SM was accepted");
    invalid = descriptor;
    invalid.quantization_id = "fp8-other";
    require(!validate_expert_descriptor(&invalid, &reason),
            "wrong quantization was accepted");
    invalid = descriptor;
    invalid.slot_bytes -= 4096;
    require(!validate_expert_descriptor(&invalid, &reason),
            "wrong slot size was accepted");
    invalid = descriptor;
    invalid.kernel_id = "another-kernel";
    require(!validate_expert_descriptor(&invalid, &reason),
            "wrong kernel ID was accepted");
    views[0].role = "unknown_operand";
    require(!validate_expert_descriptor(&descriptor, &reason),
            "wrong operand role was accepted");
    views[0].role = "w13_weight";
    views[0].dtype = ScalarType::fp32;
    require(!validate_expert_descriptor(&descriptor, &reason),
            "wrong operand dtype was accepted");
    views[0].dtype = ScalarType::fp8_e4m3;

    KernelRegistry registry;
    registry.register_plugin(kernel_plugin());
    require(registry.find_expert(expert_kernel_id) != nullptr,
            "registered kernel was not found");
    require(registry.find_expert("unknown") == nullptr,
            "unknown kernel did not fail closed");
    const ExpertLaunch invalid_launch{nullptr, 0, 0, nullptr, nullptr, nullptr,
                                      2,       nullptr};
    require(kernel_plugin().launch_expert(&invalid_launch) != 0,
            "invalid launch was accepted");
    std::cout << "mirage_glm5_next_plugin_test: PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "mirage_glm5_next_plugin_test: FAIL: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
