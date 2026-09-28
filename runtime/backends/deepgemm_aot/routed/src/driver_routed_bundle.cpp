#include "mirage/backends/deepgemm_aot/routed/driver_routed_bundle.hpp"

#include "mirage/backends/deepgemm_aot/driver_bundle.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include <cuda.h>

namespace mirage::backends::deepgemm_aot::routed {
namespace {

[[noreturn]] void cuda_fail(const char* operation, const CUresult result) {
  const char* name = nullptr;
  const char* description = nullptr;
  static_cast<void>(cuGetErrorName(result, &name));
  static_cast<void>(cuGetErrorString(result, &description));
  throw RoutedReceiptError(std::string(operation) + " failed: " +
                           (name == nullptr ? "CUDA_ERROR_UNKNOWN" : name) +
                           " (" +
                           (description == nullptr ? "no description"
                                                   : description) +
                           ")");
}

void cuda_check(const char* operation, const CUresult result) {
  if (result != CUDA_SUCCESS) cuda_fail(operation, result);
}

bool current_context(const CUcontext expected) noexcept {
  CUcontext current{};
  return cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == expected;
}

bool aligned(const std::uintptr_t pointer,
             const std::uintptr_t alignment) noexcept {
  return pointer != 0 && alignment != 0 && pointer % alignment == 0;
}

bool fixed_quant_launch(const GlueQuantizeLaunch& launch,
                        const std::size_t input_bytes,
                        const std::size_t output_bytes,
                        const std::size_t scale_bytes) noexcept {
  return launch.stream != nullptr && launch.input_bf16_bytes >= input_bytes &&
         launch.output_fp8_bytes >= output_bytes &&
         launch.output_scale_i32_bytes >= scale_bytes &&
         aligned(launch.input_bf16, 16) && aligned(launch.output_fp8, 16) &&
         aligned(launch.output_scale_i32, 16);
}

bool same_target(const BundleReceipt& projection,
                 const RoutedM1Receipt& routed) noexcept {
  return projection.target.binary_arch == routed.target.binary_arch &&
         projection.target.elf_arch == routed.target.elf_arch &&
         projection.target.embedded_ptx == routed.target.embedded_ptx &&
         projection.target.compute_capability_major ==
             routed.target.compute_capability_major &&
         projection.target.compute_capability_minor ==
             routed.target.compute_capability_minor &&
         projection.target.num_sms == routed.target.num_sms;
}

KernelStatusV1 launch_glue(const CUcontext context, const CUfunction function,
                           const GlueKernelReceipt& receipt,
                           void** arguments, void* stream) noexcept {
  if (!current_context(context)) return KernelStatusV1::launch_failure;
  const auto status = cuLaunchKernel(
      function, receipt.grid[0], receipt.grid[1], receipt.grid[2],
      receipt.block[0], receipt.block[1], receipt.block[2],
      receipt.dynamic_smem_bytes, static_cast<CUstream>(stream), arguments,
      nullptr);
  return status == CUDA_SUCCESS ? KernelStatusV1::success
                                : KernelStatusV1::launch_failure;
}

}  // namespace

struct DriverRoutedM1Bundle::Impl final {
  RoutedM1Receipt receipt;
  std::unique_ptr<DriverKernelBundle> w13;
  std::unique_ptr<DriverKernelBundle> w2;
  CUcontext context{};
  CUmodule glue_module{};
  std::array<CUfunction, 3> glue_functions{};

  ~Impl() noexcept {
    if (glue_module == nullptr || context == nullptr) return;
    const bool need_push = !current_context(context);
    // A failed push must not unload in an unrelated context. Child owners
    // independently guard their cleanup, including partial activation.
    if (need_push && cuCtxPushCurrent(context) != CUDA_SUCCESS) return;
    static_cast<void>(cuModuleUnload(glue_module));
    w2.reset();
    w13.reset();
    if (need_push) {
      CUcontext popped{};
      static_cast<void>(cuCtxPopCurrent(&popped));
    }
  }
};

DriverRoutedM1Bundle::DriverRoutedM1Bundle(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

DriverRoutedM1Bundle::~DriverRoutedM1Bundle() = default;

std::unique_ptr<DriverRoutedM1Bundle> DriverRoutedM1Bundle::activate(
    const std::filesystem::path& bundle_root) {
  auto impl = std::make_unique<Impl>();
  impl->receipt = load_and_validate_routed_execution_receipt(bundle_root);

  // Each child validates its complete receipt, executable artifacts and exact
  // projection-specific TMA maps before touching CUDA; Oracle files stay offline.
  impl->w13 = DriverKernelBundle::activate(impl->receipt.w13.root);
  impl->w2 = DriverKernelBundle::activate(impl->receipt.w2.root);
  if (impl->w13->receipt().operation.projection != ProjectionKind::w13 ||
      impl->w2->receipt().operation.projection != ProjectionKind::w2 ||
      impl->w13->receipt().kernel.launch_recipe_sha256 !=
          impl->receipt.w13.launch_recipe_sha256 ||
      impl->w2->receipt().kernel.launch_recipe_sha256 !=
          impl->receipt.w2.launch_recipe_sha256 ||
      !same_target(impl->w13->receipt(), impl->receipt) ||
      !same_target(impl->w2->receipt(), impl->receipt)) {
    throw RoutedReceiptError(
        "child projection bundle differs from routed launch receipt");
  }

  const auto cubin =
      read_verified_routed_artifact(impl->receipt, "glue_cubin");
  cuda_check("cuInit", cuInit(0));
  cuda_check("cuCtxGetCurrent", cuCtxGetCurrent(&impl->context));
  if (impl->context == nullptr) {
    throw RoutedReceiptError(
        "routed AOT activation requires a current CUDA context");
  }
  CUdevice device{};
  cuda_check("cuCtxGetDevice", cuCtxGetDevice(&device));
  int major{};
  int minor{};
  int multiprocessors{};
  int driver_version{};
  cuda_check("cuDeviceGetAttribute(compute major)",
             cuDeviceGetAttribute(&major,
                                  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                  device));
  cuda_check("cuDeviceGetAttribute(compute minor)",
             cuDeviceGetAttribute(&minor,
                                  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                  device));
  cuda_check("cuDeviceGetAttribute(multiprocessors)",
             cuDeviceGetAttribute(&multiprocessors,
                                  CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                                  device));
  cuda_check("cuDriverGetVersion", cuDriverGetVersion(&driver_version));
  if (major != static_cast<int>(
                   impl->receipt.target.compute_capability_major) ||
      minor != static_cast<int>(
                   impl->receipt.target.compute_capability_minor) ||
      multiprocessors != static_cast<int>(impl->receipt.target.num_sms) ||
      driver_version < static_cast<int>(
                           impl->receipt.toolchain.online_minimum_driver_version)) {
    throw RoutedReceiptError(
        "active CUDA device/driver differs from routed AOT receipt");
  }

  cuda_check("cuModuleLoadData(glue)",
             cuModuleLoadData(&impl->glue_module, cubin.data()));
  for (std::size_t index = 0; index < impl->glue_functions.size(); ++index) {
    cuda_check(
        "cuModuleGetFunction(glue)",
        cuModuleGetFunction(&impl->glue_functions[index], impl->glue_module,
                            impl->receipt.glue_kernels[index].symbol.c_str()));
    cuda_check("cuFuncLoad(glue)", cuFuncLoad(impl->glue_functions[index]));
  }
  return std::unique_ptr<DriverRoutedM1Bundle>(
      new DriverRoutedM1Bundle(std::move(impl)));
}

KernelStatusV1 DriverRoutedM1Bundle::launch(
    const RoutedExpertLaunchV1& launch) noexcept {
  if (!impl_) return KernelStatusV1::launch_failure;
  return launch_routed_m1(*this, launch);
}

KernelStatusV1 DriverRoutedM1Bundle::quantize_hidden(
    const GlueQuantizeLaunch& launch) noexcept {
  if (!impl_ || !fixed_quant_launch(launch, 12'288, 6'144, 192)) {
    return KernelStatusV1::invalid_launch;
  }
  CUdeviceptr input = launch.input_bf16;
  CUdeviceptr output = launch.output_fp8;
  CUdeviceptr scales = launch.output_scale_i32;
  std::array<void*, 3> arguments{&input, &output, &scales};
  return launch_glue(impl_->context, impl_->glue_functions[0],
                     impl_->receipt.glue_kernels[0], arguments.data(),
                     launch.stream);
}

KernelStatusV1 DriverRoutedM1Bundle::project(
    const M1ProjectionDispatch& launch) noexcept {
  if (!impl_) return KernelStatusV1::launch_failure;
  try {
    DriverKernelBundle* projection = nullptr;
    switch (launch.projection) {
      case ProjectionKind::w13:
        projection = impl_->w13.get();
        break;
      case ProjectionKind::w2:
        projection = impl_->w2.get();
        break;
      default:
        return KernelStatusV1::invalid_launch;
    }
    if (projection == nullptr) return KernelStatusV1::launch_failure;
    projection->launch(M1ProjectionLaunch{
        launch.expert_block,
        launch.expert_block_bytes,
        launch.input_fp8,
        launch.input_fp8_bytes,
        launch.input_scale_i32,
        launch.input_scale_i32_bytes,
        launch.output_bf16,
        launch.output_bf16_bytes,
        launch.stream,
    });
    return KernelStatusV1::success;
  } catch (...) {
    return KernelStatusV1::launch_failure;
  }
}

KernelStatusV1 DriverRoutedM1Bundle::swiglu_quantize(
    const GlueQuantizeLaunch& launch) noexcept {
  if (!impl_ || !fixed_quant_launch(launch, 8'192, 2'048, 64)) {
    return KernelStatusV1::invalid_launch;
  }
  CUdeviceptr input = launch.input_bf16;
  CUdeviceptr output = launch.output_fp8;
  CUdeviceptr scales = launch.output_scale_i32;
  std::array<void*, 3> arguments{&input, &output, &scales};
  return launch_glue(impl_->context, impl_->glue_functions[1],
                     impl_->receipt.glue_kernels[1], arguments.data(),
                     launch.stream);
}

KernelStatusV1 DriverRoutedM1Bundle::weighted_reduce(
    const GlueReductionLaunch& launch) noexcept {
  if (!impl_ || launch.stream == nullptr ||
      launch.route_outputs_bf16_bytes < 98'304 ||
      launch.route_weights_f32_bytes < 32 || launch.output_bf16_bytes < 12'288 ||
      !aligned(launch.route_outputs_bf16, 16) ||
      !aligned(launch.route_weights_f32, 4) ||
      !aligned(launch.output_bf16, 2)) {
    return KernelStatusV1::invalid_launch;
  }
  CUdeviceptr route_outputs = launch.route_outputs_bf16;
  CUdeviceptr route_weights = launch.route_weights_f32;
  CUdeviceptr output = launch.output_bf16;
  std::array<void*, 3> arguments{&route_outputs, &route_weights, &output};
  return launch_glue(impl_->context, impl_->glue_functions[2],
                     impl_->receipt.glue_kernels[2], arguments.data(),
                     launch.stream);
}

const RoutedM1Receipt& DriverRoutedM1Bundle::receipt() const {
  if (!impl_) throw RoutedReceiptError("routed AOT bundle is moved-from");
  return impl_->receipt;
}

}  // namespace mirage::backends::deepgemm_aot::routed
