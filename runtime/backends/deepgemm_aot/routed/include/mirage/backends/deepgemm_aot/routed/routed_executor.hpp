#pragma once

#include "mirage/backends/deepgemm_aot/receipt.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_contract.hpp"

#include <cstddef>
#include <cstdint>

namespace mirage::backends::deepgemm_aot::routed {

struct GlueQuantizeLaunch final {
  std::uintptr_t input_bf16{};
  std::size_t input_bf16_bytes{};
  std::uintptr_t output_fp8{};
  std::size_t output_fp8_bytes{};
  std::uintptr_t output_scale_i32{};
  std::size_t output_scale_i32_bytes{};
  void* stream{};
};

struct M1ProjectionDispatch final {
  ProjectionKind projection{};
  std::uintptr_t expert_block{};
  std::size_t expert_block_bytes{};
  std::uintptr_t input_fp8{};
  std::size_t input_fp8_bytes{};
  std::uintptr_t input_scale_i32{};
  std::size_t input_scale_i32_bytes{};
  std::uintptr_t output_bf16{};
  std::size_t output_bf16_bytes{};
  void* stream{};
};

struct GlueReductionLaunch final {
  std::uintptr_t route_outputs_bf16{};
  std::size_t route_outputs_bf16_bytes{};
  std::uintptr_t route_weights_f32{};
  std::size_t route_weights_f32_bytes{};
  std::uintptr_t output_bf16{};
  std::size_t output_bf16_bytes{};
  void* stream{};
};

// Activation owns one implementation (the CUDA Driver bundle in production).
// These methods only enqueue fixed AOT work; every pointer and byte of scratch
// storage belongs to Runtime and remains live until its completion event.
class RoutedM1PrimitiveLauncher {
 public:
  virtual ~RoutedM1PrimitiveLauncher() = default;
  RoutedM1PrimitiveLauncher(const RoutedM1PrimitiveLauncher&) = delete;
  RoutedM1PrimitiveLauncher& operator=(const RoutedM1PrimitiveLauncher&) =
      delete;

  [[nodiscard]] virtual KernelStatusV1 quantize_hidden(
      const GlueQuantizeLaunch& launch) noexcept = 0;
  [[nodiscard]] virtual KernelStatusV1 project(
      const M1ProjectionDispatch& launch) noexcept = 0;
  [[nodiscard]] virtual KernelStatusV1 swiglu_quantize(
      const GlueQuantizeLaunch& launch) noexcept = 0;
  [[nodiscard]] virtual KernelStatusV1 weighted_reduce(
      const GlueReductionLaunch& launch) noexcept = 0;

 protected:
  RoutedM1PrimitiveLauncher() = default;
};

// Executes exactly:
//   hidden quant once;
//   route-order (w13 -> BF16 SwiGLU/UE8M0 requant -> w2) eight times;
//   one FP32 route-order weighted reduction and final BF16 round.
// No heap or device allocation, JIT, repack, synchronization, or file access
// occurs in this function.
[[nodiscard]] KernelStatusV1 launch_routed_m1(
    RoutedM1PrimitiveLauncher& primitives,
    const RoutedExpertLaunchV1& launch) noexcept;

// Executes hidden quant once and the same single-Expert body for each local
// binding. Results retain original route ordinals; aggregation is deliberately
// absent. An empty subset succeeds without touching any primitive or buffer.
[[nodiscard]] KernelStatusV1 launch_routed_m1_subset(
    RoutedM1PrimitiveLauncher& primitives,
    const RoutedM1SubsetLaunch& launch) noexcept;

}  // namespace mirage::backends::deepgemm_aot::routed
