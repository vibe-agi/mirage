#include "mirage/backends/deepgemm_aot/driver_bundle.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <cuda.h>
#include <nlohmann/json.hpp>

#include "sha256.hpp"

namespace {

using mirage::backends::deepgemm_aot::DriverKernelBundle;
using mirage::backends::deepgemm_aot::M1ProjectionLaunch;
using mirage::backends::deepgemm_aot::OperandM1ProjectionLaunch;
using mirage::backends::deepgemm_aot::ProjectionKind;
using mirage::backends::deepgemm_aot::ReceiptError;
using mirage::backends::deepgemm_aot::load_and_validate_bundle;
using mirage::backends::deepgemm_aot::read_verified_artifact;

[[noreturn]] void cuda_fail(const char* operation, const CUresult result) {
  const char* name = nullptr;
  const char* description = nullptr;
  static_cast<void>(cuGetErrorName(result, &name));
  static_cast<void>(cuGetErrorString(result, &description));
  throw std::runtime_error(std::string(operation) + " failed: " +
                           (name == nullptr ? "CUDA_ERROR_UNKNOWN" : name) +
                           " (" +
                           (description == nullptr ? "no description"
                                                   : description) +
                           ")");
}

void cuda_check(const char* operation, const CUresult result) {
  if (result != CUDA_SUCCESS) cuda_fail(operation, result);
}

std::vector<std::byte> read_range(const std::filesystem::path& path,
                                  const std::uint64_t offset,
                                  const std::size_t bytes) {
  if (offset >
      static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max())) {
    throw std::runtime_error("Expert pack offset exceeds stream range");
  }
  if (bytes >
      static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())) {
    throw std::runtime_error("Expert Block exceeds stream read range");
  }
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("cannot open Expert pack");
  stream.seekg(static_cast<std::streamoff>(offset));
  if (!stream) throw std::runtime_error("cannot seek Expert pack");
  std::vector<std::byte> result(bytes);
  if (!stream.read(reinterpret_cast<char*>(result.data()),
                   static_cast<std::streamsize>(result.size()))) {
    throw std::runtime_error("short read from Expert pack");
  }
  return result;
}

std::uint64_t parse_offset(const std::string_view value) {
  std::size_t consumed = 0;
  std::uint64_t result{};
  try {
    result = std::stoull(std::string(value), &consumed, 10);
  } catch (const std::exception&) {
    throw std::runtime_error("block offset must be an unsigned decimal integer");
  }
  if (consumed != value.size()) {
    throw std::runtime_error("block offset must be an unsigned decimal integer");
  }
  return result;
}

void write_bytes(const std::filesystem::path& path,
                 const std::span<const std::byte> payload) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream.write(reinterpret_cast<const char*>(payload.data()),
                    static_cast<std::streamsize>(payload.size()))) {
    throw std::runtime_error("cannot write output bytes");
  }
}

float bf16_to_float(const std::byte* input) {
  const auto low = std::to_integer<std::uint8_t>(input[0]);
  const auto high = std::to_integer<std::uint8_t>(input[1]);
  const std::uint32_t bits =
      (static_cast<std::uint32_t>(low) |
       (static_cast<std::uint32_t>(high) << 8U))
      << 16U;
  return std::bit_cast<float>(bits);
}

struct Metrics final {
  double cosine{};
  double max_abs{};
  double mean_abs{};
  std::uint64_t exact_elements{};
};

Metrics compare_bf16(const std::span<const std::byte> observed,
                     const std::span<const std::byte> expected) {
  if (observed.size() != expected.size() || observed.size() % 2 != 0) {
    throw std::runtime_error("BF16 output byte size differs");
  }
  long double dot = 0;
  long double observed_norm = 0;
  long double expected_norm = 0;
  long double absolute_sum = 0;
  double maximum = 0;
  std::uint64_t exact = 0;
  for (std::size_t offset = 0; offset < observed.size(); offset += 2) {
    const auto lhs = bf16_to_float(observed.data() + offset);
    const auto rhs = bf16_to_float(expected.data() + offset);
    if (!std::isfinite(lhs) || !std::isfinite(rhs)) {
      throw std::runtime_error("BF16 output contains non-finite values");
    }
    const auto difference = std::abs(static_cast<double>(lhs) - rhs);
    maximum = std::max(maximum, difference);
    absolute_sum += difference;
    dot += static_cast<long double>(lhs) * rhs;
    observed_norm += static_cast<long double>(lhs) * lhs;
    expected_norm += static_cast<long double>(rhs) * rhs;
    if (observed[offset] == expected[offset] &&
        observed[offset + 1] == expected[offset + 1]) {
      ++exact;
    }
  }
  if (observed_norm == 0 || expected_norm == 0) {
    throw std::runtime_error("BF16 output has a zero norm");
  }
  return Metrics{
      static_cast<double>(dot / std::sqrt(observed_norm * expected_norm)),
      maximum,
      static_cast<double>(absolute_sum / (observed.size() / 2)),
      exact};
}

class DeviceAllocation final {
 public:
  explicit DeviceAllocation(const std::size_t bytes) {
    cuda_check("cuMemAlloc", cuMemAlloc(&address_, bytes));
  }
  ~DeviceAllocation() {
    if (address_ != 0) static_cast<void>(cuMemFree(address_));
  }
  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;
  [[nodiscard]] CUdeviceptr address() const noexcept { return address_; }

 private:
  CUdeviceptr address_{};
};

// Exercise the actual Driver boundary before any valid kernel is submitted.
// Each failure must be a descriptor rejection, not a later CUDA access error.
std::size_t check_operand_rejections(const DriverKernelBundle& kernel,
                                    const OperandM1ProjectionLaunch& valid) {
  std::size_t rejected = 0;
  const auto reject = [&](auto change, const std::string_view reason) {
    auto invalid = valid;
    change(invalid);
    try {
      kernel.launch_operands(invalid);
    } catch (const ReceiptError& error) {
      if (std::string_view(error.what()).find(reason) == std::string_view::npos) {
        throw std::runtime_error("unexpected operand validation error: " +
                                 std::string(error.what()));
      }
      ++rejected;
      return;
    }
    throw std::runtime_error("invalid operand descriptor reached CUDA launch");
  };
  reject([](auto& value) { --value.weight_fp8_bytes; }, "weight");
  reject([](auto& value) { --value.weight_scale_i32_bytes; }, "weight scale");
  reject([](auto& value) { --value.input_fp8_bytes; }, "FP8 input");
  // Reproduce the old logical-span bug: w13=180/w2=52 instead of192/64.
  reject([](auto& value) { value.input_scale_i32_bytes -= 12; }, "input scale");
  reject([](auto& value) { --value.output_bf16_bytes; }, "BF16 output");
  reject([](auto& value) { ++value.weight_fp8; }, "alignment");
  reject([](auto& value) { value.weight_scale_i32 = 0; }, "alignment");
  reject([](auto& value) {
    value.weight_fp8 = std::numeric_limits<std::uintptr_t>::max() - 15;
  }, "overflows");
  reject([](auto& value) { value.output_bf16 = value.input_fp8; }, "overlap");
  reject([](auto& value) { value.output_bf16 = value.weight_fp8; }, "overlap");
  reject([](auto& value) { value.stream = nullptr; }, "explicit CUDA stream");
  return rejected;
}

int execute(const std::filesystem::path& bundle_root,
            const std::filesystem::path& pack_path,
            const std::uint64_t block_offset,
            const std::filesystem::path& output_raw,
            const std::filesystem::path& output_report,
            const bool operand_views) {
  const auto receipt = load_and_validate_bundle(bundle_root);
  const auto block =
      read_range(pack_path, block_offset,
                 static_cast<std::size_t>(receipt.expert_block.bytes));
  const auto block_sha = mirage::detail::sha256_hex(block);
  if (block_sha != receipt.expert_block.oracle_block_sha256) {
    throw std::runtime_error(
        "selected Expert Block differs from the pinned numerical Oracle");
  }
  const auto input = read_verified_artifact(receipt, "input_fp8");
  const auto input_scale =
      read_verified_artifact(receipt, "input_scale_i32");
  const auto expected = read_verified_artifact(receipt, "expected_bf16");
  const auto input_bytes =
      static_cast<std::size_t>(receipt.operation.logical_k);
  const auto scale_columns = (input_bytes + 511U) / 512U;
  const auto input_scale_bytes = scale_columns * 4U * sizeof(std::uint32_t);
  const auto expected_bytes =
      static_cast<std::size_t>(receipt.operation.logical_n) * 2U;
  if (input.size() != input_bytes || input_scale.size() != input_scale_bytes ||
      expected.size() != expected_bytes) {
    throw std::runtime_error("fixed numerical artifacts have invalid sizes");
  }
  const auto projection = receipt.operation.projection == ProjectionKind::w13
                              ? std::string_view{"w13"}
                              : std::string_view{"w2"};

  cuda_check("cuInit", cuInit(0));
  CUdevice device{};
  cuda_check("cuDeviceGet", cuDeviceGet(&device, 0));
  CUcontext context{};
  bool gate_passed = false;
  cuda_check("cuDevicePrimaryCtxRetain", cuDevicePrimaryCtxRetain(&context, device));
  try {
    cuda_check("cuCtxSetCurrent", cuCtxSetCurrent(context));
    CUstream stream{};
    cuda_check("cuStreamCreate", cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    try {
      // Operand mode uses two independent exact-size allocations, not views
      // backed by an oversized contiguous Expert Block that can hide overreads.
      std::unique_ptr<DeviceAllocation> block_device;
      std::unique_ptr<DeviceAllocation> weight_device;
      std::unique_ptr<DeviceAllocation> weight_scale_device;
      if (operand_views) {
        weight_device = std::make_unique<DeviceAllocation>(receipt.expert_block.weight.bytes);
        weight_scale_device = std::make_unique<DeviceAllocation>(receipt.expert_block.scale.bytes);
        cuda_check("cuMemcpyHtoDAsync(weight)", cuMemcpyHtoDAsync(
            weight_device->address(), block.data() + receipt.expert_block.weight.offset,
            receipt.expert_block.weight.bytes, stream));
        cuda_check("cuMemcpyHtoDAsync(weight scale)", cuMemcpyHtoDAsync(
            weight_scale_device->address(), block.data() + receipt.expert_block.scale.offset,
            receipt.expert_block.scale.bytes, stream));
      } else {
        block_device = std::make_unique<DeviceAllocation>(block.size());
        cuda_check("cuMemcpyHtoDAsync(block)", cuMemcpyHtoDAsync(
            block_device->address(), block.data(), block.size(), stream));
      }
      DeviceAllocation input_device(input.size());
      DeviceAllocation input_scale_device(input_scale.size());
      DeviceAllocation output_device(expected.size());
      cuda_check("cuMemcpyHtoDAsync(input)",
                 cuMemcpyHtoDAsync(input_device.address(), input.data(),
                                   input.size(), stream));
      cuda_check("cuMemcpyHtoDAsync(input scale)",
                 cuMemcpyHtoDAsync(input_scale_device.address(),
                                   input_scale.data(), input_scale.size(), stream));
      cuda_check("cuMemsetD8Async(output)",
                 cuMemsetD8Async(output_device.address(), 0, expected.size(),
                                 stream));

      auto kernel = DriverKernelBundle::activate(bundle_root);
      std::size_t rejected_descriptors = 0;
      if (operand_views) {
        const OperandM1ProjectionLaunch launch{
            static_cast<std::uintptr_t>(weight_device->address()),
            static_cast<std::size_t>(receipt.expert_block.weight.bytes),
            static_cast<std::uintptr_t>(weight_scale_device->address()),
            static_cast<std::size_t>(receipt.expert_block.scale.bytes),
            static_cast<std::uintptr_t>(input_device.address()), input.size(),
            static_cast<std::uintptr_t>(input_scale_device.address()), input_scale.size(),
            static_cast<std::uintptr_t>(output_device.address()), expected.size(),
            static_cast<void*>(stream)};
        rejected_descriptors = check_operand_rejections(*kernel, launch);
        kernel->launch_operands(launch);
      } else {
        kernel->launch(M1ProjectionLaunch{
          static_cast<std::uintptr_t>(block_device->address()),
          block.size(),
          static_cast<std::uintptr_t>(input_device.address()),
          input.size(),
          static_cast<std::uintptr_t>(input_scale_device.address()),
          input_scale.size(),
          static_cast<std::uintptr_t>(output_device.address()),
          expected.size(),
          static_cast<void*>(stream)});
      }
      std::vector<std::byte> observed(expected.size());
      cuda_check("cuMemcpyDtoHAsync(output)",
                 cuMemcpyDtoHAsync(observed.data(), output_device.address(),
                                   observed.size(), stream));
      cuda_check("cuStreamSynchronize", cuStreamSynchronize(stream));
      const auto metrics = compare_bf16(observed, expected);
      const bool passed =
          metrics.cosine >= receipt.numerical_gate.cosine_min &&
          metrics.max_abs <= receipt.numerical_gate.max_abs_max;
      write_bytes(output_raw, observed);
      const nlohmann::json report{
          {"schema_version", 1},
          {"kind", "mirage-deepgemm-aot-projection-m1-result"},
          {"status", passed ? "pass" : "fail"},
          {"scope", "single-normal-nt-projection-not-routed-expert"},
          {"projection", projection},
          {"independent_operand_allocations", operand_views},
          {"rejected_descriptors", rejected_descriptors},
          {"expert_block_sha256", block_sha},
          {"output_sha256", mirage::detail::sha256_hex(observed)},
          {"expected_sha256", mirage::detail::sha256_hex(expected)},
          {"elements", observed.size() / 2},
          {"exact_elements", metrics.exact_elements},
          {"cosine", metrics.cosine},
          {"max_abs", metrics.max_abs},
          {"mean_abs", metrics.mean_abs},
          {"gate",
           {{"cosine_min", receipt.numerical_gate.cosine_min},
            {"max_abs_max", receipt.numerical_gate.max_abs_max}}},
          {"online_contract",
           {{"python", false},
            {"pytorch", false},
            {"vllm_runtime", false},
            {"jit", false},
            {"weight_repack", false},
            {"launch_time_allocation", false}}}};
      std::ofstream report_stream(output_report, std::ios::trunc);
      report_stream << report.dump(2) << '\n';
      if (!report_stream) throw std::runtime_error("cannot write result JSON");
      kernel.reset();
      cuda_check("cuStreamDestroy", cuStreamDestroy(stream));
      stream = nullptr;
      gate_passed = passed;
    } catch (...) {
      if (stream != nullptr) static_cast<void>(cuStreamDestroy(stream));
      throw;
    }
    cuda_check("cuCtxSetCurrent(null)", cuCtxSetCurrent(nullptr));
    cuda_check("cuDevicePrimaryCtxRelease", cuDevicePrimaryCtxRelease(device));
    context = nullptr;
  } catch (...) {
    if (context != nullptr) {
      static_cast<void>(cuCtxSetCurrent(nullptr));
      static_cast<void>(cuDevicePrimaryCtxRelease(device));
    }
    throw;
  }
  return gate_passed ? 0 : 3;
}

}  // namespace

int main(const int argc, char** argv) {
  if (argc != 6 && !(argc == 7 && std::string_view(argv[6]) == "--operand-views")) {
    std::cerr << "usage: " << argv[0]
              << " BUNDLE_ROOT EXPERTS_PACK BLOCK_OFFSET OUTPUT_RAW "
                 "OUTPUT_REPORT_JSON [--operand-views]\n";
    return 2;
  }
  try {
    return execute(argv[1], argv[2], parse_offset(argv[3]), argv[4], argv[5], argc == 7);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 2;
  }
}
