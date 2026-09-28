#pragma once

#include "mirage/backends/glm_moe_dsa_resident/contract.hpp"

#include <cstddef>
#include <cstdint>

namespace mirage::backends::glm_moe_dsa_resident {

struct QuantizeRequest final {
  std::uintptr_t input{};
  std::size_t input_bytes{};
  std::uintptr_t output_fp8{};
  std::size_t output_fp8_bytes{};
  std::uintptr_t output_scale_i32{};
  std::size_t output_scale_i32_bytes{};
  void* stream{};
};

enum class SharedProjection : std::uint8_t { w13, w2 };

struct ProjectionRequest final {
  SharedProjection projection{};
  std::uintptr_t input_fp8{};
  std::size_t input_fp8_bytes{};
  std::uintptr_t input_scale_i32{};
  std::size_t input_scale_i32_bytes{};
  std::uintptr_t weight_fp8{};
  std::size_t weight_fp8_bytes{};
  std::uintptr_t weight_scale_i32{};
  std::size_t weight_scale_i32_bytes{};
  std::uintptr_t output_bf16{};
  std::size_t output_bf16_bytes{};
  void* stream{};
};

struct AddRequest final {
  std::uintptr_t shared_bf16{};
  std::uintptr_t routed_bf16{};
  std::uintptr_t output_bf16{};
  std::size_t bytes{};
  void* stream{};
};

// Acceptance-only read of the actual w2 result, before routed addition. The
// callback may enqueue a read-only copy on this same stream into preallocated
// storage; it must not synchronize, allocate, mutate the result, or throw.
// w2 has been enqueued, not host-synchronized. Returning false stops addition.
// Previously submitted work still requires the caller's normal stream drain.
using SharedExpertOutputObserver = bool (*)(
    const void* observer_state, const void* shared_bf16, std::size_t bytes,
    void* stream) noexcept;

// A deep, allocation-free orchestration interface. An activation-owned
// AOT backend supplies these five primitives; launch_shared_expert_m1 owns all
// ordering and pointer arithmetic and never knows a layer/checkpoint path.
class SharedExpertPrimitives {
 public:
  virtual ~SharedExpertPrimitives() = default;
  virtual KernelStatusV1 quantize_hidden(
      const QuantizeRequest& request) noexcept = 0;
  virtual KernelStatusV1 project(const ProjectionRequest& request) noexcept = 0;
  virtual KernelStatusV1 swiglu_quantize(
      const QuantizeRequest& request) noexcept = 0;
  virtual KernelStatusV1 add_routed(const AddRequest& request) noexcept = 0;
};

[[nodiscard]] KernelStatusV1 launch_shared_expert_m1(
    SharedExpertPrimitives& primitives,
    const ResidentLaunchV1& launch,
    SharedExpertOutputObserver observer = nullptr,
    const void* observer_state = nullptr) noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident
