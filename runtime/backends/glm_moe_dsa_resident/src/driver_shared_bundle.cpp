#include "mirage/backends/glm_moe_dsa_resident/driver_shared_bundle.hpp"

#include "mirage/backends/deepgemm_aot/driver_bundle.hpp"
#include "shared_m1_cubin.hpp"

#include <cuda.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {

namespace dg = mirage::backends::deepgemm_aot;

void cuda_check(const char* operation, const CUresult status) {
  if (status == CUDA_SUCCESS) return;
  const char* name = nullptr;
  static_cast<void>(cuGetErrorName(status, &name));
  throw dg::ReceiptError(std::string(operation) + " failed: " +
                         (name == nullptr ? "CUDA_ERROR_UNKNOWN" : name));
}

bool current_context(const CUcontext expected) noexcept {
  CUcontext current{};
  return expected != nullptr && cuCtxGetCurrent(&current) == CUDA_SUCCESS &&
         current == expected;
}

struct Span final {
  std::uintptr_t pointer;
  std::size_t bytes;
  std::size_t alignment;
};

bool valid_span(const Span span) noexcept {
  return span.pointer != 0 && span.bytes != 0 &&
         span.pointer % span.alignment == 0 &&
         span.bytes <= std::numeric_limits<std::uintptr_t>::max() - span.pointer;
}

bool overlap(const Span lhs, const Span rhs) noexcept {
  return lhs.pointer < rhs.pointer + rhs.bytes &&
         rhs.pointer < lhs.pointer + lhs.bytes;
}

template <std::size_t Count>
bool disjoint(const std::array<Span, Count>& spans) noexcept {
  for (const auto span : spans) {
    if (!valid_span(span)) return false;
  }
  for (std::size_t lhs = 0; lhs < Count; ++lhs) {
    for (std::size_t rhs = lhs + 1; rhs < Count; ++rhs) {
      if (overlap(spans[lhs], spans[rhs])) return false;
    }
  }
  return true;
}

bool quant_request(const QuantizeRequest& request,
                   const std::size_t input_bytes,
                   const std::size_t output_bytes,
                   const std::size_t scale_bytes) noexcept {
  return request.stream != nullptr && request.input_bytes >= input_bytes &&
         request.output_fp8_bytes >= output_bytes &&
         request.output_scale_i32_bytes >= scale_bytes &&
         disjoint(std::array{Span{request.input, input_bytes, 16},
                             Span{request.output_fp8, output_bytes, 16},
                             Span{request.output_scale_i32, scale_bytes, 16}});
}

bool projection_request(const ProjectionRequest& request) noexcept {
  std::size_t n{};
  std::size_t k{};
  switch (request.projection) {
    case SharedProjection::w13:
      n = 2 * expert_intermediate_size;
      k = hidden_size;
      break;
    case SharedProjection::w2:
      n = hidden_size;
      k = expert_intermediate_size;
      break;
    default:
      return false;
  }
  const auto input_scale_bytes = (k / 128 / 4) * 4 * sizeof(std::uint32_t);
  const auto weight_scale_bytes = n * (k / 128 / 4) * sizeof(std::uint32_t);
  return request.stream != nullptr && request.input_fp8_bytes >= k &&
         request.input_scale_i32_bytes >= input_scale_bytes &&
         request.weight_fp8_bytes >= n * k &&
         request.weight_scale_i32_bytes >= weight_scale_bytes &&
         request.output_bf16_bytes >= n * 2 &&
         disjoint(std::array{
             Span{request.input_fp8, k, 16},
             Span{request.input_scale_i32, input_scale_bytes, 16},
             Span{request.weight_fp8, n * k, 16},
             Span{request.weight_scale_i32, weight_scale_bytes, 16},
             Span{request.output_bf16, n * 2, 16}});
}

bool same_target(const dg::BundleReceipt& lhs,
                 const dg::BundleReceipt& rhs) noexcept {
  return lhs.target.binary_arch == rhs.target.binary_arch &&
         lhs.target.elf_arch == rhs.target.elf_arch &&
         lhs.target.embedded_ptx == rhs.target.embedded_ptx &&
         lhs.target.compute_capability_major == rhs.target.compute_capability_major &&
         lhs.target.compute_capability_minor == rhs.target.compute_capability_minor &&
         lhs.target.num_sms == rhs.target.num_sms;
}

KernelStatusV1 launch_glue(const CUcontext context, const CUfunction function,
                          const unsigned blocks,
                          void** arguments, void* stream) noexcept {
  if (!current_context(context)) return KernelStatusV1::launch_failure;
  return cuLaunchKernel(function, blocks, 1, 1, 256, 1, 1,
                        0, static_cast<CUstream>(stream),
                        arguments, nullptr) == CUDA_SUCCESS
             ? KernelStatusV1::success
             : KernelStatusV1::launch_failure;
}

}  // namespace

struct DriverSharedExpertM1Bundle::Impl final {
  CUcontext context{};
  std::unique_ptr<dg::DriverKernelBundle> w13;
  std::unique_ptr<dg::DriverKernelBundle> w2;
  CUmodule glue_module{};
  std::array<CUfunction, 2> quant_functions{};
  CUfunction add_function{};

  ~Impl() {
    // Destruction may run on a different host thread/current context. Keep
    // the caller's context stack intact while releasing every owned module.
    CUcontext previous{};
    const bool need_push = context != nullptr &&
        (cuCtxGetCurrent(&previous) != CUDA_SUCCESS || previous != context);
    // A failed push must not unload in an unrelated context. Child owners
    // guard their own cleanup; the context teardown reclaims native modules.
    if (need_push && cuCtxPushCurrent(context) != CUDA_SUCCESS) return;
    if (glue_module != nullptr) static_cast<void>(cuModuleUnload(glue_module));
    w2.reset();
    w13.reset();
    if (need_push) {
      CUcontext popped{};
      static_cast<void>(cuCtxPopCurrent(&popped));
    }
  }
};

DriverSharedExpertM1Bundle::DriverSharedExpertM1Bundle(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
DriverSharedExpertM1Bundle::~DriverSharedExpertM1Bundle() = default;

std::unique_ptr<DriverSharedExpertM1Bundle> DriverSharedExpertM1Bundle::activate(
    const SharedExpertBundlePaths& paths) {
  if (paths.w13_bundle_root.empty() || paths.w2_bundle_root.empty()) {
    throw dg::ReceiptError("shared Expert activation requires both explicit child roots");
  }
  auto impl = std::make_unique<Impl>();
  // Reject swapped projections/targets before loading any module. Final
  // Resident weights are launch operands, never child-Oracle Expert Blocks.
  const auto w13 = dg::load_and_validate_execution_bundle(paths.w13_bundle_root);
  const auto w2 = dg::load_and_validate_execution_bundle(paths.w2_bundle_root);
  if (w13.operation.projection != dg::ProjectionKind::w13 ||
      w2.operation.projection != dg::ProjectionKind::w2 ||
      !same_target(w13, w2)) {
    throw dg::ReceiptError("shared Expert child projections/targets differ");
  }

  cuda_check("cuInit", cuInit(0));
  cuda_check("cuCtxGetCurrent", cuCtxGetCurrent(&impl->context));
  if (impl->context == nullptr) {
    throw dg::ReceiptError("shared Expert activation requires a current CUDA context");
  }
  CUdevice device{};
  int major{};
  int minor{};
  int multiprocessors{};
  int driver_version{};
  cuda_check("cuCtxGetDevice", cuCtxGetDevice(&device));
  cuda_check("cuDeviceGetAttribute(major)", cuDeviceGetAttribute(
      &major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
  cuda_check("cuDeviceGetAttribute(minor)", cuDeviceGetAttribute(
      &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
  cuda_check("cuDeviceGetAttribute(SMs)", cuDeviceGetAttribute(
      &multiprocessors, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
  cuda_check("cuDriverGetVersion", cuDriverGetVersion(&driver_version));
  if (major != 12 || minor != 1 ||
      multiprocessors != static_cast<int>(w13.target.num_sms) ||
      driver_version < 13000 ||
      driver_version < static_cast<int>(w13.toolchain.online_minimum_driver_version) ||
      driver_version < static_cast<int>(w2.toolchain.online_minimum_driver_version)) {
    throw dg::ReceiptError("shared Expert CUDA device/driver differs from receipt");
  }

  impl->w13 = dg::DriverKernelBundle::activate(paths.w13_bundle_root);
  impl->w2 = dg::DriverKernelBundle::activate(paths.w2_bundle_root);
  // The child loader re-reads its receipt: recheck what was actually activated.
  if (impl->w13->receipt().kernel.launch_recipe_sha256 != w13.kernel.launch_recipe_sha256 ||
      impl->w2->receipt().kernel.launch_recipe_sha256 != w2.kernel.launch_recipe_sha256 ||
      !same_target(impl->w13->receipt(), w13) ||
      !same_target(impl->w2->receipt(), w2)) {
    throw dg::ReceiptError("shared Expert child changed during activation");
  }
  cuda_check("cuModuleLoadData(shared glue)",
             cuModuleLoadData(&impl->glue_module, embedded::shared_glue_cubin));
  constexpr const char* symbols[]{"mirage_glm_shared_quantize_hidden_m1",
                                  "mirage_glm_shared_swiglu_quantize_m1"};
  for (std::size_t index = 0; index < impl->quant_functions.size(); ++index) {
    cuda_check("cuModuleGetFunction(quantize/SwiGLU)", cuModuleGetFunction(
        &impl->quant_functions[index], impl->glue_module, symbols[index]));
    cuda_check("cuFuncLoad(quantize/SwiGLU)", cuFuncLoad(impl->quant_functions[index]));
  }
  cuda_check("cuModuleGetFunction(shared add)", cuModuleGetFunction(
      &impl->add_function, impl->glue_module, "mirage_glm_shared_add_m1"));
  cuda_check("cuFuncLoad(shared add)", cuFuncLoad(impl->add_function));
  return std::unique_ptr<DriverSharedExpertM1Bundle>(
      new DriverSharedExpertM1Bundle(std::move(impl)));
}

KernelStatusV1 DriverSharedExpertM1Bundle::launch(
    const ResidentLaunchV1& request, const SharedExpertOutputObserver observer,
    const void* observer_state) noexcept {
  return launch_shared_expert_m1(*this, request, observer, observer_state);
}

KernelStatusV1 DriverSharedExpertM1Bundle::quantize_hidden(
    const QuantizeRequest& request) noexcept {
  if (!quant_request(request, 12'288, 6'144, 192)) {
    return KernelStatusV1::invalid_launch;
  }
  CUdeviceptr input = request.input;
  CUdeviceptr output = request.output_fp8;
  CUdeviceptr scales = request.output_scale_i32;
  std::array<void*, 3> arguments{&input, &output, &scales};
  return launch_glue(impl_->context, impl_->quant_functions[0],
                     3, arguments.data(), request.stream);
}

KernelStatusV1 DriverSharedExpertM1Bundle::project(
    const ProjectionRequest& request) noexcept {
  if (!projection_request(request)) return KernelStatusV1::invalid_launch;
  if (!current_context(impl_->context)) return KernelStatusV1::launch_failure;
  const auto& bundle = request.projection == SharedProjection::w13
                           ? impl_->w13 : impl_->w2;
  try {
    bundle->launch_operands(dg::OperandM1ProjectionLaunch{
        request.weight_fp8, request.weight_fp8_bytes,
        request.weight_scale_i32, request.weight_scale_i32_bytes,
        request.input_fp8, request.input_fp8_bytes,
        request.input_scale_i32, request.input_scale_i32_bytes,
        request.output_bf16, request.output_bf16_bytes, request.stream});
    return KernelStatusV1::success;
  } catch (...) {
    return KernelStatusV1::launch_failure;
  }
}

KernelStatusV1 DriverSharedExpertM1Bundle::swiglu_quantize(
    const QuantizeRequest& request) noexcept {
  return swiglu_quantize_capture(request, 0, 0);
}

KernelStatusV1 DriverSharedExpertM1Bundle::swiglu_quantize_capture(
    const QuantizeRequest& request, const std::uintptr_t activation_bf16,
    const std::size_t activation_bytes) noexcept {
  if (!quant_request(request, 8'192, 2'048, 64)) {
    return KernelStatusV1::invalid_launch;
  }
  if ((activation_bf16 == 0 && activation_bytes != 0) ||
      (activation_bf16 != 0 &&
       (activation_bytes < 4'096 ||
        !disjoint(std::array{Span{request.input, 8'192, 16},
                             Span{request.output_fp8, 2'048, 16},
                             Span{request.output_scale_i32, 64, 16},
                             Span{activation_bf16, 4'096, 2}})))) {
    return KernelStatusV1::invalid_launch;
  }
  CUdeviceptr input = request.input;
  CUdeviceptr output = request.output_fp8;
  CUdeviceptr scales = request.output_scale_i32;
  CUdeviceptr activation = activation_bf16;
  std::array<void*, 4> arguments{&input, &output, &scales, &activation};
  return launch_glue(impl_->context, impl_->quant_functions[1],
                     1, arguments.data(), request.stream);
}

KernelStatusV1 DriverSharedExpertM1Bundle::add_routed(
    const AddRequest& request) noexcept {
  constexpr auto bytes = hidden_size * 2;
  const Span shared{request.shared_bf16, bytes, 2};
  const Span routed_output{request.routed_bf16, bytes, 2};
  const Span output{request.output_bf16, bytes, 2};
  if (request.stream == nullptr || request.bytes < bytes ||
      !valid_span(shared) || !valid_span(routed_output) || !valid_span(output) ||
      overlap(shared, routed_output) || overlap(routed_output, output) ||
      (request.output_bf16 != request.shared_bf16 && overlap(shared, output))) {
    return KernelStatusV1::invalid_launch;
  }
  if (!current_context(impl_->context)) return KernelStatusV1::launch_failure;
  CUdeviceptr shared_pointer = request.shared_bf16;
  CUdeviceptr routed_pointer = request.routed_bf16;
  CUdeviceptr output_pointer = request.output_bf16;
  std::array<void*, 3> arguments{&shared_pointer, &routed_pointer, &output_pointer};
  return cuLaunchKernel(impl_->add_function, 24, 1, 1, 256, 1, 1, 0,
                        static_cast<CUstream>(request.stream), arguments.data(),
                        nullptr) == CUDA_SUCCESS
             ? KernelStatusV1::success : KernelStatusV1::launch_failure;
}

std::string_view DriverSharedExpertM1Bundle::glue_cubin_sha256() noexcept {
  return embedded::shared_glue_cubin_sha256;
}

std::string_view DriverSharedExpertM1Bundle::glue_source_sha256() noexcept {
  return embedded::shared_glue_source_sha256;
}

}  // namespace mirage::backends::glm_moe_dsa_resident
