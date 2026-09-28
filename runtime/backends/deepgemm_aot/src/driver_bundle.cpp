#include "mirage/backends/deepgemm_aot/driver_bundle.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <cuda.h>

namespace mirage::backends::deepgemm_aot {
namespace {

[[noreturn]] void cuda_fail(const char* operation, const CUresult result) {
  const char* name = nullptr;
  const char* description = nullptr;
  static_cast<void>(cuGetErrorName(result, &name));
  static_cast<void>(cuGetErrorString(result, &description));
  throw ReceiptError(std::string(operation) + " failed: " +
                     (name == nullptr ? "CUDA_ERROR_UNKNOWN" : name) + " (" +
                     (description == nullptr ? "no description" : description) +
                     ")");
}

void cuda_check(const char* operation, const CUresult result) {
  if (result != CUDA_SUCCESS) cuda_fail(operation, result);
}

CUtensorMapDataType map_dtype(const std::string& value) {
  if (value == "UINT8") return CU_TENSOR_MAP_DATA_TYPE_UINT8;
  if (value == "INT32") return CU_TENSOR_MAP_DATA_TYPE_INT32;
  if (value == "BF16") return CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  throw ReceiptError("unsupported TMA dtype in validated receipt");
}

CUtensorMapSwizzle map_swizzle(const std::string& value) {
  if (value == "none") return CU_TENSOR_MAP_SWIZZLE_NONE;
  if (value == "32b") return CU_TENSOR_MAP_SWIZZLE_32B;
  if (value == "64b") return CU_TENSOR_MAP_SWIZZLE_64B;
  if (value == "128b") return CU_TENSOR_MAP_SWIZZLE_128B;
  throw ReceiptError("unsupported TMA swizzle in validated receipt");
}

CUtensorMap encode_tma(const TmaRecipe& recipe,
                       const std::uintptr_t device_address) {
  CUtensorMap descriptor{};
  cuda_check(
      "cuTensorMapEncodeTiled",
      cuTensorMapEncodeTiled(
          &descriptor, map_dtype(recipe.dtype), 2,
          reinterpret_cast<void*>(device_address),
          recipe.global_dimensions.data(), recipe.global_strides_bytes.data(),
          recipe.box_dimensions.data(), recipe.element_strides.data(),
          CU_TENSOR_MAP_INTERLEAVE_NONE, map_swizzle(recipe.swizzle),
          CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return descriptor;
}

void require_aligned(const std::uintptr_t address, const std::uintptr_t alignment,
                     const char* name) {
  if (address == 0 || address % alignment != 0) {
    throw ReceiptError(std::string(name) + " has invalid device alignment");
  }
}

void require_capacity(const std::size_t observed, const std::size_t required,
                      const char* name) {
  if (observed < required) {
    throw ReceiptError(std::string(name) + " is smaller than the frozen ABI");
  }
}

std::uintptr_t checked_address_add(const std::uintptr_t base,
                                   const std::uint64_t offset,
                                   const char* name) {
  if (offset > std::numeric_limits<std::uintptr_t>::max() - base) {
    throw ReceiptError(std::string(name) + " device address overflows");
  }
  return base + static_cast<std::uintptr_t>(offset);
}

struct DeviceSpan final {
  std::uintptr_t begin;
  std::uintptr_t end;
};

DeviceSpan checked_span(const std::uintptr_t address, const std::size_t bytes,
                        const char* name) {
  require_aligned(address, 16, name);
  return {address, checked_address_add(address, bytes, name)};
}

void require_disjoint(const DeviceSpan lhs, const DeviceSpan rhs) {
  if (lhs.begin < rhs.end && rhs.begin < lhs.end) {
    throw ReceiptError("DeepGEMM AOT operand ranges overlap");
  }
}

}  // namespace

struct DriverKernelBundle::Impl final {
  BundleReceipt receipt;
  CUcontext context{};
  CUmodule module{};
  CUfunction function{};

  ~Impl() noexcept {
    if (module == nullptr || context == nullptr) return;
    CUcontext previous{};
    const bool need_push =
        cuCtxGetCurrent(&previous) != CUDA_SUCCESS || previous != context;
    // Runtime keeps the context alive until owners and launches finish.
    // ponytail: a failed push defers cleanup to context teardown; reporting
    // cleanup errors would require an explicit shutdown interface.
    if (need_push && cuCtxPushCurrent(context) != CUDA_SUCCESS) return;
    static_cast<void>(cuModuleUnload(module));
    if (need_push) {
      CUcontext popped{};
      static_cast<void>(cuCtxPopCurrent(&popped));
    }
  }
};

DriverKernelBundle::DriverKernelBundle(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

DriverKernelBundle::~DriverKernelBundle() = default;
DriverKernelBundle::DriverKernelBundle(DriverKernelBundle&&) noexcept = default;
DriverKernelBundle& DriverKernelBundle::operator=(DriverKernelBundle&&) noexcept =
    default;

std::unique_ptr<DriverKernelBundle> DriverKernelBundle::activate(
    const std::filesystem::path& bundle_root) {
  auto impl = std::make_unique<Impl>();
  impl->receipt = load_and_validate_execution_bundle(bundle_root);
  const auto cubin = read_verified_artifact(impl->receipt, "kernel_cubin");

  cuda_check("cuInit", cuInit(0));
  CUcontext context{};
  cuda_check("cuCtxGetCurrent", cuCtxGetCurrent(&context));
  if (context == nullptr) {
    throw ReceiptError("DeepGEMM AOT activation requires a current CUDA context");
  }
  impl->context = context;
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
  if (major != static_cast<int>(impl->receipt.target.compute_capability_major) ||
      minor != static_cast<int>(impl->receipt.target.compute_capability_minor) ||
      multiprocessors != static_cast<int>(impl->receipt.target.num_sms) ||
      driver_version <
          static_cast<int>(impl->receipt.toolchain.online_minimum_driver_version)) {
    throw ReceiptError("active CUDA device/driver differs from AOT receipt");
  }

  cuda_check("cuModuleLoadData",
             cuModuleLoadData(&impl->module, cubin.data()));
  cuda_check("cuModuleGetFunction",
             cuModuleGetFunction(&impl->function, impl->module,
                                 impl->receipt.kernel.symbol.c_str()));
  // Resolve CUDA lazy function loading during activation, not the first
  // timed launch. Cubin-only loading still must not become a launch phase.
  cuda_check("cuFuncLoad", cuFuncLoad(impl->function));
  if (impl->receipt.kernel.launch.dynamic_smem_bytes != 0) {
    cuda_check("cuFuncSetAttribute(dynamic shared memory)",
               cuFuncSetAttribute(
                   impl->function,
                   CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                   static_cast<int>(
                       impl->receipt.kernel.launch.dynamic_smem_bytes)));
  }
  return std::unique_ptr<DriverKernelBundle>(
      new DriverKernelBundle(std::move(impl)));
}

void DriverKernelBundle::launch(const M1ProjectionLaunch& launch) const {
  if (!impl_) throw ReceiptError("DeepGEMM AOT bundle is moved-from");
  require_capacity(launch.expert_block_bytes,
                   impl_->receipt.expert_block.bytes, "expert block");
  const auto block = checked_span(launch.expert_block,
                                  impl_->receipt.expert_block.bytes,
                                  "expert block");
  const auto output = checked_span(
      launch.output_bf16, impl_->receipt.operation.logical_n * 2U,
      "BF16 output");
  // Preserve the whole leased immutable Block, not only this projection's
  // weight views (output must not overwrite the other projection or padding).
  require_disjoint(block, output);
  launch_operands(OperandM1ProjectionLaunch{
      checked_address_add(launch.expert_block,
                          impl_->receipt.expert_block.weight.offset, "weight"),
      static_cast<std::size_t>(impl_->receipt.expert_block.weight.bytes),
      checked_address_add(launch.expert_block,
                          impl_->receipt.expert_block.scale.offset, "weight scale"),
      static_cast<std::size_t>(impl_->receipt.expert_block.scale.bytes),
      launch.input_fp8, launch.input_fp8_bytes,
      launch.input_scale_i32, launch.input_scale_i32_bytes,
      launch.output_bf16, launch.output_bf16_bytes, launch.stream});
}

void DriverKernelBundle::launch_operands(
    const OperandM1ProjectionLaunch& launch) const {
  if (!impl_) throw ReceiptError("DeepGEMM AOT bundle is moved-from");
  if (launch.stream == nullptr) {
    throw ReceiptError("DeepGEMM AOT launch requires an explicit CUDA stream");
  }
  require_capacity(launch.weight_fp8_bytes,
                   impl_->receipt.expert_block.weight.bytes, "weight");
  require_capacity(launch.weight_scale_i32_bytes,
                   impl_->receipt.expert_block.scale.bytes, "weight scale");
  const auto input_bytes =
      static_cast<std::size_t>(impl_->receipt.operation.logical_k);
  const auto input_groups = (input_bytes + 127U) / 128U;
  const auto input_scale_packs = (input_groups + 3U) / 4U;
  // The logical [1, packs] view uses element strides [1,4], but the frozen
  // TMA map exposes four aligned rows. Require the complete padded footprint
  // so a launch never relies on allocator/page padding beyond caller capacity.
  const auto input_scale_bytes =
      input_scale_packs * 4U * sizeof(std::uint32_t);
  const auto output_bytes =
      static_cast<std::size_t>(impl_->receipt.operation.logical_n) * 2U;
  require_capacity(launch.input_fp8_bytes, input_bytes, "FP8 input");
  require_capacity(launch.input_scale_i32_bytes, input_scale_bytes,
                   "input scale");
  require_capacity(launch.output_bf16_bytes, output_bytes, "BF16 output");
  // Package alignment is a file/arena-slot contract.  CUDA allocations only
  // need the 16-byte global-address alignment required by these TMA maps.
  const std::array<DeviceSpan, 5> spans{
      checked_span(launch.weight_fp8, impl_->receipt.expert_block.weight.bytes,
                   "weight"),
      checked_span(launch.weight_scale_i32, impl_->receipt.expert_block.scale.bytes,
                   "weight scale"),
      checked_span(launch.input_fp8, input_bytes, "FP8 input"),
      checked_span(launch.input_scale_i32, input_scale_bytes, "input scale"),
      checked_span(launch.output_bf16, output_bytes, "BF16 output")};
  for (std::size_t left = 0; left < spans.size(); ++left) {
    for (std::size_t right = left + 1; right < spans.size(); ++right) {
      require_disjoint(spans[left], spans[right]);
    }
  }

  CUcontext current_context{};
  cuda_check("cuCtxGetCurrent", cuCtxGetCurrent(&current_context));
  if (current_context != impl_->context) {
    throw ReceiptError("DeepGEMM AOT launch CUDA context differs from activation");
  }

  const auto& recipes = impl_->receipt.tma;
  const auto tensor_map_a = encode_tma(recipes[0], launch.weight_fp8);
  const auto tensor_map_b = encode_tma(recipes[1], launch.input_fp8);
  const auto tensor_map_sfa = encode_tma(recipes[2], launch.weight_scale_i32);
  const auto tensor_map_sfb = encode_tma(recipes[3], launch.input_scale_i32);
  const auto tensor_map_cd = encode_tma(recipes[4], launch.output_bf16);

  CUdeviceptr gmem_d = launch.output_bf16;
  CUdeviceptr null_pointer = 0;
  std::uint32_t shape_m = impl_->receipt.operation.effective_m;
  std::uint32_t shape_n = impl_->receipt.operation.effective_n;
  std::uint32_t shape_k = impl_->receipt.operation.effective_k;
  std::uint32_t stride_cd_m = 1;
  std::uint32_t stride_cd_n = impl_->receipt.operation.logical_n;
  std::uint32_t stride_cd_batch = 0;
  std::array<void*, 18> arguments{
      &gmem_d,
      &null_pointer,
      &null_pointer,
      &null_pointer,
      &null_pointer,
      &null_pointer,
      &null_pointer,
      &shape_m,
      &shape_n,
      &shape_k,
      &stride_cd_m,
      &stride_cd_n,
      &stride_cd_batch,
      const_cast<CUtensorMap*>(&tensor_map_a),
      const_cast<CUtensorMap*>(&tensor_map_b),
      const_cast<CUtensorMap*>(&tensor_map_sfa),
      const_cast<CUtensorMap*>(&tensor_map_sfb),
      const_cast<CUtensorMap*>(&tensor_map_cd),
  };

  const auto& geometry = impl_->receipt.kernel.launch;
  std::array<CUlaunchAttribute, 1> attributes{};
  unsigned int attribute_count = 0;
  if (geometry.programmatic_stream_serialization) {
    attributes[0].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attributes[0].value.programmaticStreamSerializationAllowed = 1;
    attribute_count = 1;
  }
  CUlaunchConfig config{};
  config.gridDimX = geometry.grid_x;
  config.gridDimY = geometry.grid_y;
  config.gridDimZ = geometry.grid_z;
  config.blockDimX = geometry.block_x;
  config.blockDimY = geometry.block_y;
  config.blockDimZ = geometry.block_z;
  config.sharedMemBytes = geometry.dynamic_smem_bytes;
  config.hStream = static_cast<CUstream>(launch.stream);
  config.attrs = attributes.data();
  config.numAttrs = attribute_count;
  cuda_check("cuLaunchKernelEx",
             cuLaunchKernelEx(&config, impl_->function, arguments.data(),
                              nullptr));
}

const BundleReceipt& DriverKernelBundle::receipt() const {
  if (!impl_) throw ReceiptError("DeepGEMM AOT bundle is moved-from");
  return impl_->receipt;
}

}  // namespace mirage::backends::deepgemm_aot
