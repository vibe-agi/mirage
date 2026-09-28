#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

#include "mirage/backends/deepgemm_aot/receipt.hpp"

namespace mirage::backends::deepgemm_aot {

// Device addresses are represented as integers so this private header does not
// leak CUDA headers into callers.  On CUDA platforms they map one-to-one to
// CUdeviceptr.  stream is a CUstream passed opaquely by the owning Runtime.
struct M1ProjectionLaunch final {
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

// Source-compatible name retained for the already-frozen first w2 gate.
using W2M1Launch = M1ProjectionLaunch;

// Private native-backend seam for already-finalized Resident operands. These
// need not share one allocation or have an Expert Block base. Capacities must
// include physical padding; the owner retains all five ranges through stream
// completion. No weight interpretation/conversion is done by this descriptor.
struct OperandM1ProjectionLaunch final {
  std::uintptr_t weight_fp8{};
  std::size_t weight_fp8_bytes{};
  std::uintptr_t weight_scale_i32{};
  std::size_t weight_scale_i32_bytes{};
  std::uintptr_t input_fp8{};
  std::size_t input_fp8_bytes{};
  std::uintptr_t input_scale_i32{};
  std::size_t input_scale_i32_bytes{};
  std::uintptr_t output_bf16{};
  std::size_t output_bf16_bytes{};
  void* stream{};
};

class DriverKernelBundle final {
 public:
  static std::unique_ptr<DriverKernelBundle> activate(
      const std::filesystem::path& bundle_root);

  ~DriverKernelBundle();
  DriverKernelBundle(DriverKernelBundle&&) noexcept;
  DriverKernelBundle& operator=(DriverKernelBundle&&) noexcept;
  DriverKernelBundle(const DriverKernelBundle&) = delete;
  DriverKernelBundle& operator=(const DriverKernelBundle&) = delete;

  // Launches one frozen normal-NT M=1 projection (w13 or w2). No allocation,
  // JIT, heuristic selection, weight conversion, or heap mutation occurs.
  void launch(const M1ProjectionLaunch& launch) const;
  void launch_operands(const OperandM1ProjectionLaunch& launch) const;

  [[nodiscard]] const BundleReceipt& receipt() const;

 private:
  struct Impl;
  explicit DriverKernelBundle(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace mirage::backends::deepgemm_aot
