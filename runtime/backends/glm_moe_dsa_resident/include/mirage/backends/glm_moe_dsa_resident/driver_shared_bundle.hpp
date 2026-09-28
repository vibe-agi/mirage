#pragma once

#include "mirage/backends/glm_moe_dsa_resident/shared_executor.hpp"

#include <filesystem>
#include <memory>
#include <string_view>

namespace mirage::backends::glm_moe_dsa_resident {

struct SharedExpertBundlePaths final {
  // Explicit activation inputs. Each child is independently authenticated.
  // It is never obtained from an environment variable or a launch request.
  std::filesystem::path w13_bundle_root;
  std::filesystem::path w2_bundle_root;
};

// Private activation owner, not a new public plugin ABI. It borrows the
// caller's current CUDA context and owns all three loaded modules until
// destruction. The context must remain alive until after destruction; the
// caller must drain every enqueued stream before releasing this object.
// Activations are independent. Launches require the activation context to be
// current and enqueue only, with no allocation, file access, JIT, or repack.
class DriverSharedExpertM1Bundle final : public SharedExpertPrimitives {
 public:
  [[nodiscard]] static std::unique_ptr<DriverSharedExpertM1Bundle> activate(
      const SharedExpertBundlePaths& paths);

  ~DriverSharedExpertM1Bundle() override;
  DriverSharedExpertM1Bundle(const DriverSharedExpertM1Bundle&) = delete;
  DriverSharedExpertM1Bundle& operator=(const DriverSharedExpertM1Bundle&) = delete;
  DriverSharedExpertM1Bundle(DriverSharedExpertM1Bundle&&) = delete;
  DriverSharedExpertM1Bundle& operator=(DriverSharedExpertM1Bundle&&) = delete;

  [[nodiscard]] KernelStatusV1 launch(
      const ResidentLaunchV1& request,
      SharedExpertOutputObserver observer = nullptr,
      const void* observer_state = nullptr) noexcept;
  [[nodiscard]] KernelStatusV1 quantize_hidden(
      const QuantizeRequest& request) noexcept override;
  [[nodiscard]] KernelStatusV1 project(
      const ProjectionRequest& request) noexcept override;
  [[nodiscard]] KernelStatusV1 swiglu_quantize(
      const QuantizeRequest& request) noexcept override;
  // Acceptance-only optional tap of the BF16 product actually quantized.
  // Storage is caller-owned; the normal launch supplies no diagnostic buffer.
  [[nodiscard]] KernelStatusV1 swiglu_quantize_capture(
      const QuantizeRequest& request, std::uintptr_t activation_bf16,
      std::size_t activation_bytes) noexcept;
  [[nodiscard]] KernelStatusV1 add_routed(
      const AddRequest& request) noexcept override;

  // Hashes of the build-time embedded shared glue, for acceptance reports.
  [[nodiscard]] static std::string_view glue_cubin_sha256() noexcept;
  [[nodiscard]] static std::string_view glue_source_sha256() noexcept;

 private:
  struct Impl;
  explicit DriverSharedExpertM1Bundle(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace mirage::backends::glm_moe_dsa_resident
