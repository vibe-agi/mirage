#pragma once

#include "mirage/backends/deepgemm_aot/routed/routed_executor.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_receipt.hpp"

#include <filesystem>
#include <memory>

namespace mirage::backends::deepgemm_aot::routed {

// Activation-time owner of two independently attested DeepGEMM cubins and one
// attested CUDA glue cubin. CUDA headers and module handles remain private.
class DriverRoutedM1Bundle final : public RoutedM1PrimitiveLauncher {
 public:
  [[nodiscard]] static std::unique_ptr<DriverRoutedM1Bundle> activate(
      const std::filesystem::path& bundle_root);

  ~DriverRoutedM1Bundle() override;
  DriverRoutedM1Bundle(DriverRoutedM1Bundle&&) = delete;
  DriverRoutedM1Bundle& operator=(DriverRoutedM1Bundle&&) = delete;
  DriverRoutedM1Bundle(const DriverRoutedM1Bundle&) = delete;
  DriverRoutedM1Bundle& operator=(const DriverRoutedM1Bundle&) = delete;

  [[nodiscard]] KernelStatusV1 launch(
      const RoutedExpertLaunchV1& launch) noexcept;

  [[nodiscard]] KernelStatusV1 quantize_hidden(
      const GlueQuantizeLaunch& launch) noexcept override;
  [[nodiscard]] KernelStatusV1 project(
      const M1ProjectionDispatch& launch) noexcept override;
  [[nodiscard]] KernelStatusV1 swiglu_quantize(
      const GlueQuantizeLaunch& launch) noexcept override;
  [[nodiscard]] KernelStatusV1 weighted_reduce(
      const GlueReductionLaunch& launch) noexcept override;

  [[nodiscard]] const RoutedM1Receipt& receipt() const;

 private:
  struct Impl;
  explicit DriverRoutedM1Bundle(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace mirage::backends::deepgemm_aot::routed
