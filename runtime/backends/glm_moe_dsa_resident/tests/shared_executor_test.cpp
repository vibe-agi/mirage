#include "mirage/backends/glm_moe_dsa_resident/shared_executor.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace backend = mirage::backends::glm_moe_dsa_resident;
using mirage::KernelStatusV1;
using mirage::ResidentLaunchV1;
using mirage::ResidentNodeDescriptorV1;
using mirage::ResidentOperandDescriptorV1;
using mirage::RuntimeTensorDescriptorV1;
using mirage::ScalarType;

namespace {

void require(const bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

template <typename T = void>
T* address(const std::uintptr_t value) {
  return reinterpret_cast<T*>(value);
}

RuntimeTensorDescriptorV1 tensor(const char* id) {
  return {id,
          backend::hidden_size * 2,
          ScalarType::bf16,
          2,
          {1, static_cast<std::int64_t>(backend::hidden_size), 0, 0},
          {static_cast<std::int64_t>(backend::hidden_size), 1, 0, 0}};
}

ResidentOperandDescriptorV1 operand(
    const char* id, const std::size_t offset, const ScalarType dtype,
    const std::int64_t rows, const std::int64_t columns,
    const std::int64_t row_stride, const std::int64_t column_stride,
    const std::size_t bytes) {
  return {id,
          offset,
          bytes,
          dtype,
          2,
          {rows, columns, 0, 0},
          {row_stride, column_stride, 0, 0}};
}

struct Fixture final {
  RuntimeTensorDescriptorV1 inputs[2]{tensor("hidden"), tensor("routed")};
  RuntimeTensorDescriptorV1 outputs[1]{tensor("output")};
  ResidentOperandDescriptorV1 operands[4]{
      operand("w13", 0, ScalarType::fp8_e4m3,
              2 * backend::expert_intermediate_size, backend::hidden_size,
              backend::hidden_size, 1,
              2 * backend::expert_intermediate_size * backend::hidden_size),
      operand("w13-scale", 25'165'824, ScalarType::int32,
              2 * backend::expert_intermediate_size, 12, 1,
              2 * backend::expert_intermediate_size,
              2 * backend::expert_intermediate_size * 12 * 4),
      operand("w2", 25'362'432, ScalarType::fp8_e4m3,
              backend::hidden_size, backend::expert_intermediate_size,
              backend::expert_intermediate_size, 1,
              backend::hidden_size * backend::expert_intermediate_size),
      operand("w2-scale", 37'945'344, ScalarType::int32,
              backend::hidden_size, 4, 1, backend::hidden_size,
              backend::hidden_size * 4 * 4)};
  ResidentNodeDescriptorV1 node{};
  const void* input_pointers[2]{address(0x0010'0000), address(0x0020'0000)};
  void* output_pointers[1]{address(0x0030'0000)};
  const void* operand_pointers[4]{address(0x1000'0000), address(0x2000'0000),
                                  address(0x3000'0000), address(0x4000'0000)};
  ResidentLaunchV1 launch{};

  Fixture() {
    constexpr auto layout = backend::SharedExpertWorkspaceLayout::frozen();
    node = {"layer.any.shared",
            backend::shared_expert_kernel_id,
            backend::target_sm,
            layout.bytes,
            layout.alignment,
            inputs,
            2,
            outputs,
            1,
            nullptr,
            0,
            operands,
            4};
    launch = {&node,
              input_pointers,
              output_pointers,
              nullptr,
              operand_pointers,
              address(0x5000'0000),
              1,
              99,
              17,
              address(0x6000'0000)};
  }
};

class RecordingPrimitives final : public backend::SharedExpertPrimitives {
 public:
  enum class Call { quantize, w13, swiglu, w2, add };
  std::vector<Call> calls;
  Call fail_at{Call::add};
  bool fail_enabled{false};
  backend::QuantizeRequest hidden{};
  backend::QuantizeRequest activation{};
  backend::ProjectionRequest w13{};
  backend::ProjectionRequest w2{};
  backend::AddRequest add{};

  KernelStatusV1 quantize_hidden(
      const backend::QuantizeRequest& request) noexcept override {
    calls.push_back(Call::quantize);
    hidden = request;
    return status(Call::quantize);
  }

  KernelStatusV1 project(
      const backend::ProjectionRequest& request) noexcept override {
    const auto call = request.projection == backend::SharedProjection::w13
                          ? Call::w13
                          : Call::w2;
    calls.push_back(call);
    if (call == Call::w13) {
      w13 = request;
    } else {
      w2 = request;
    }
    return status(call);
  }

  KernelStatusV1 swiglu_quantize(
      const backend::QuantizeRequest& request) noexcept override {
    calls.push_back(Call::swiglu);
    activation = request;
    return status(Call::swiglu);
  }

  KernelStatusV1 add_routed(
      const backend::AddRequest& request) noexcept override {
    calls.push_back(Call::add);
    add = request;
    return status(Call::add);
  }

 private:
  KernelStatusV1 status(const Call call) const noexcept {
    return fail_enabled && call == fail_at ? KernelStatusV1::launch_failure
                                           : KernelStatusV1::success;
  }
};

void test_complete_order_and_physical_views() {
  Fixture fixture;
  RecordingPrimitives primitives;
  const auto status = backend::launch_shared_expert_m1(primitives,
                                                        fixture.launch);
  require(status == KernelStatusV1::success,
          "valid shared Expert orchestration must succeed");
  const std::vector expected{RecordingPrimitives::Call::quantize,
                             RecordingPrimitives::Call::w13,
                             RecordingPrimitives::Call::swiglu,
                             RecordingPrimitives::Call::w2,
                             RecordingPrimitives::Call::add};
  require(primitives.calls == expected,
          "shared Expert operations must retain mathematical order");
  require(primitives.w13.weight_fp8 ==
              reinterpret_cast<std::uintptr_t>(fixture.operand_pointers[0]) &&
              primitives.w13.weight_scale_i32 ==
                  reinterpret_cast<std::uintptr_t>(fixture.operand_pointers[1]),
          "w13 must consume the final resident operands directly");
  require(primitives.w2.weight_fp8 ==
              reinterpret_cast<std::uintptr_t>(fixture.operand_pointers[2]) &&
              primitives.w2.weight_scale_i32 ==
                  reinterpret_cast<std::uintptr_t>(fixture.operand_pointers[3]),
          "w2 must consume the final resident operands directly");
  require(primitives.add.shared_bf16 ==
              reinterpret_cast<std::uintptr_t>(fixture.output_pointers[0]) &&
              primitives.add.output_bf16 == primitives.add.shared_bf16 &&
              primitives.add.routed_bf16 ==
                  reinterpret_cast<std::uintptr_t>(fixture.input_pointers[1]),
          "final add must be in-place on caller output and preserve routed input");
}

void test_failure_stops_the_pipeline() {
  Fixture fixture;
  RecordingPrimitives primitives;
  primitives.fail_enabled = true;
  primitives.fail_at = RecordingPrimitives::Call::swiglu;
  const auto status = backend::launch_shared_expert_m1(primitives,
                                                        fixture.launch);
  require(status == KernelStatusV1::launch_failure,
          "primitive failure must propagate");
  require(primitives.calls.size() == 3 &&
              primitives.calls.back() == RecordingPrimitives::Call::swiglu,
          "no downstream work may enqueue after failure");
}

void test_invalid_launch_never_calls_a_primitive() {
  Fixture fixture;
  RecordingPrimitives primitives;
  fixture.launch.workspace = address(0x5000'0001);
  const auto status = backend::launch_shared_expert_m1(primitives,
                                                        fixture.launch);
  require(status == KernelStatusV1::invalid_launch,
          "misaligned workspace must fail as invalid launch");
  require(primitives.calls.empty(),
          "invalid launch must not enter the primitive seam");
}

}  // namespace

int main() {
  test_complete_order_and_physical_views();
  test_failure_stops_the_pipeline();
  test_invalid_launch_never_calls_a_primitive();
  std::cout << "glm_moe_dsa shared executor tests passed\n";
  return 0;
}
