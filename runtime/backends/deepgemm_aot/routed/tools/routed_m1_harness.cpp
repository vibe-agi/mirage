#include "mirage/backends/deepgemm_aot/receipt.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_backend.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_contract.hpp"
#include "mirage/backends/deepgemm_aot/routed/routed_receipt.hpp"
#include "mirage/plugins/glm_moe_dsa/routed_expert.hpp"

#include "fixed_routed_expert_contract.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <cuda.h>
#include <nlohmann/json.hpp>

namespace {

using Json = nlohmann::json;
using mirage::KernelStatusV1;
using mirage::RoutedExpertBindingV1;
using mirage::RoutedExpertLaunchV1;
using mirage::backends::deepgemm_aot::routed::RoutedM1Receipt;
using mirage::backends::deepgemm_aot::routed::RoutedM1WorkspaceLayout;
using mirage::backends::deepgemm_aot::routed::activate_driver_backend;
using mirage::backends::deepgemm_aot::routed::load_and_validate_routed_receipt;
using mirage::backends::deepgemm_aot::routed::read_verified_routed_artifact;
using mirage::experiments::glm_moe_dsa::EvidenceGate;
using mirage::experiments::glm_moe_dsa::FixedDescriptorBundle;
using mirage::experiments::glm_moe_dsa::FixedInputPayload;
using mirage::experiments::glm_moe_dsa::PackageSelection;
using mirage::experiments::glm_moe_dsa::SelectedRouteBlock;
using mirage::experiments::glm_moe_dsa::SelectionRequest;
using mirage::experiments::glm_moe_dsa::fixed_route_count;
using mirage::experiments::glm_moe_dsa::load_and_select_package;
using mirage::experiments::glm_moe_dsa::make_fixed_input;
using mirage::experiments::glm_moe_dsa::verify_pack_integrity;
using mirage::plugins::glm_moe_dsa::RoutedExpertPluginV1;
using mirage::plugins::glm_moe_dsa::decode_workspace_bytes;
using mirage::plugins::glm_moe_dsa::expert_block_alignment;
using mirage::plugins::glm_moe_dsa::expert_block_bytes;
using mirage::plugins::glm_moe_dsa::hidden_size;

struct Arguments final {
  std::filesystem::path package_root;
  std::filesystem::path bundle_root;
  std::filesystem::path report_path;
};

[[noreturn]] void fail(const std::string& message) {
  throw std::runtime_error(message);
}

[[noreturn]] void usage_error(const std::string& message) {
  fail(message +
       "\nusage: mirage_deepgemm_aot_routed_m1_harness "
       "--package DIR --bundle DIR --report FILE.json");
}

Arguments parse_arguments(const int argc, char** argv) {
  Arguments result;
  for (int index = 1; index < argc; ++index) {
    const std::string_view option(argv[index]);
    if (option == "--help") usage_error("fixed routed AOT numerical harness");
    if (index + 1 >= argc) usage_error("missing value for " + std::string(option));
    const std::string_view value(argv[++index]);
    if (option == "--package") {
      result.package_root = value;
    } else if (option == "--bundle") {
      result.bundle_root = value;
    } else if (option == "--report") {
      result.report_path = value;
    } else {
      usage_error("unknown option: " + std::string(option));
    }
  }
  if (result.package_root.empty() || result.bundle_root.empty() ||
      result.report_path.empty()) {
    usage_error("--package, --bundle and --report are required");
  }
  return result;
}

void cuda_check(const char* operation, const CUresult result) {
  if (result == CUDA_SUCCESS) return;
  const char* name = nullptr;
  const char* description = nullptr;
  static_cast<void>(cuGetErrorName(result, &name));
  static_cast<void>(cuGetErrorString(result, &description));
  fail(std::string(operation) + " failed: " +
       (name == nullptr ? "CUDA_ERROR_UNKNOWN" : name) + " (" +
       (description == nullptr ? "no description" : description) + ")");
}

class PrimaryContext final {
 public:
  PrimaryContext() {
    cuda_check("cuInit", cuInit(0));
    cuda_check("cuDeviceGet", cuDeviceGet(&device_, 0));
    cuda_check("cuDevicePrimaryCtxRetain",
               cuDevicePrimaryCtxRetain(&context_, device_));
    try {
      cuda_check("cuCtxSetCurrent", cuCtxSetCurrent(context_));
    } catch (...) {
      static_cast<void>(cuDevicePrimaryCtxRelease(device_));
      context_ = nullptr;
      throw;
    }
  }

  ~PrimaryContext() {
    if (context_ != nullptr) {
      static_cast<void>(cuCtxSetCurrent(nullptr));
      static_cast<void>(cuDevicePrimaryCtxRelease(device_));
    }
  }

  PrimaryContext(const PrimaryContext&) = delete;
  PrimaryContext& operator=(const PrimaryContext&) = delete;

  [[nodiscard]] CUdevice device() const noexcept { return device_; }

 private:
  CUdevice device_{};
  CUcontext context_{};
};

class DeviceAllocation final {
 public:
  explicit DeviceAllocation(const std::size_t bytes) : bytes_(bytes) {
    if (bytes == 0) fail("cannot allocate a zero-byte device buffer");
    cuda_check("cuMemAlloc", cuMemAlloc(&address_, bytes));
  }

  ~DeviceAllocation() {
    if (address_ != 0) static_cast<void>(cuMemFree(address_));
  }

  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;

  [[nodiscard]] CUdeviceptr address() const noexcept { return address_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

 private:
  CUdeviceptr address_{};
  std::size_t bytes_{};
};

class Stream final {
 public:
  Stream() {
    cuda_check("cuStreamCreate",
               cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING));
  }
  ~Stream() {
    if (stream_ != nullptr) static_cast<void>(cuStreamDestroy(stream_));
  }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  [[nodiscard]] CUstream get() const noexcept { return stream_; }

 private:
  CUstream stream_{};
};

class Event final {
 public:
  Event() { cuda_check("cuEventCreate", cuEventCreate(&event_, CU_EVENT_DEFAULT)); }
  ~Event() {
    if (event_ != nullptr) static_cast<void>(cuEventDestroy(event_));
  }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  [[nodiscard]] CUevent get() const noexcept { return event_; }

 private:
  CUevent event_{};
};

std::string sha256(const std::span<const std::byte> payload) {
  return mirage::detail::sha256_hex(payload);
}

template <typename Value, std::size_t Size>
std::span<const std::byte> bytes_of(const std::array<Value, Size>& values) {
  return std::as_bytes(std::span(values));
}

std::vector<std::byte> read_pack_range(
    const PackageSelection& selection, const SelectedRouteBlock& block) {
  if (block.block_bytes != expert_block_bytes ||
      block.pack_offset >
          static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
      block.block_bytes >
          static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())) {
    fail("selected Expert Block range exceeds the fixed host reader");
  }
  std::ifstream stream(selection.pack_path, std::ios::binary);
  if (!stream) fail("cannot open selected Expert pack");
  stream.seekg(static_cast<std::streamoff>(block.pack_offset));
  if (!stream) fail("cannot seek selected Expert pack");
  std::vector<std::byte> result(block.block_bytes);
  if (!stream.read(reinterpret_cast<char*>(result.data()),
                   static_cast<std::streamsize>(result.size()))) {
    fail("short read from selected Expert pack");
  }
  if (sha256(result) != block.block_sha256) {
    fail("selected Expert Block changed after Package verification");
  }
  return result;
}

CUdeviceptr align_up(const CUdeviceptr address,
                     const std::uint64_t alignment) {
  if (alignment == 0 || (alignment & (alignment - 1U)) != 0 ||
      address > std::numeric_limits<CUdeviceptr>::max() - (alignment - 1U)) {
    fail("cannot align Expert Arena address");
  }
  return (address + alignment - 1U) & ~(alignment - 1U);
}

void require_exact(const std::span<const std::byte> observed,
                   const std::span<const std::byte> expected,
                   const char* label) {
  if (observed.size() != expected.size() ||
      !std::equal(observed.begin(), observed.end(), expected.begin())) {
    fail(std::string(label) + " differs from routed bundle fixture");
  }
}

void validate_fixed_evidence(const RoutedM1Receipt& receipt,
                             const PackageSelection& selection,
                             const FixedInputPayload& input) {
  if (selection.gate != EvidenceGate::bounded_eight_distinct_experts ||
      selection.distinct_block_count != fixed_route_count ||
      selection.layer_id != receipt.oracle.layer_id ||
      selection.package_index_sha256 != receipt.oracle.package_index_sha256 ||
      selection.pack_sha256 != receipt.oracle.pack_sha256) {
    fail("bounded Expert Package differs from routed bundle Oracle identity");
  }
  for (std::size_t route = 0; route < fixed_route_count; ++route) {
    if (selection.routes[route].route_expert_id !=
            receipt.oracle.expert_ids[route] ||
        selection.routes[route].source_expert_id !=
            receipt.oracle.expert_ids[route] ||
        selection.routes[route].unique_block_index != route) {
      fail("route-order Expert binding differs from routed bundle Oracle");
    }
  }
  require_exact(bytes_of(input.hidden_bf16),
                read_verified_routed_artifact(receipt, "input_bf16"),
                "fixed hidden input");
  require_exact(bytes_of(input.route_ids),
                read_verified_routed_artifact(receipt, "route_ids_i32"),
                "fixed route IDs");
  require_exact(bytes_of(input.route_weights),
                read_verified_routed_artifact(receipt, "route_weights_f32"),
                "fixed route weights");
}

std::vector<std::byte> copy_from_device(const CUdeviceptr source,
                                        const std::size_t bytes) {
  std::vector<std::byte> result(bytes);
  cuda_check("cuMemcpyDtoH",
             cuMemcpyDtoH(result.data(), source, result.size()));
  return result;
}

float bf16_to_float(const std::byte* input) {
  const auto low = std::to_integer<std::uint8_t>(input[0]);
  const auto high = std::to_integer<std::uint8_t>(input[1]);
  return std::bit_cast<float>(
      (static_cast<std::uint32_t>(low) |
       (static_cast<std::uint32_t>(high) << 8U))
      << 16U);
}

struct NumericalMetrics final {
  bool all_finite{true};
  bool bitwise_equal{};
  std::size_t exact_elements{};
  double cosine{};
  double normalized_rmse{};
  double max_abs{};
};

NumericalMetrics compare_bf16(const std::span<const std::byte> observed,
                              const std::span<const std::byte> expected) {
  if (observed.size() != expected.size() || observed.size() % 2U != 0) {
    fail("BF16 comparison byte size differs");
  }
  long double dot = 0.0L;
  long double observed_l2 = 0.0L;
  long double expected_l2 = 0.0L;
  long double difference_l2 = 0.0L;
  double max_abs = 0.0;
  std::size_t exact = 0;
  bool finite = true;
  for (std::size_t offset = 0; offset < observed.size(); offset += 2) {
    const auto lhs = bf16_to_float(observed.data() + offset);
    const auto rhs = bf16_to_float(expected.data() + offset);
    finite = finite && std::isfinite(lhs) && std::isfinite(rhs);
    const auto difference = static_cast<long double>(lhs) - rhs;
    dot += static_cast<long double>(lhs) * rhs;
    observed_l2 += static_cast<long double>(lhs) * lhs;
    expected_l2 += static_cast<long double>(rhs) * rhs;
    difference_l2 += difference * difference;
    max_abs = std::max(max_abs, std::abs(static_cast<double>(difference)));
    if (observed[offset] == expected[offset] &&
        observed[offset + 1] == expected[offset + 1]) {
      ++exact;
    }
  }
  const auto equal = exact == observed.size() / 2;
  const auto cosine =
      observed_l2 == 0.0L || expected_l2 == 0.0L
          ? (equal ? 1.0 : 0.0)
          : static_cast<double>(dot / std::sqrt(observed_l2 * expected_l2));
  const auto nrmse =
      expected_l2 == 0.0L
          ? (difference_l2 == 0.0L ? 0.0
                                   : std::numeric_limits<double>::infinity())
          : static_cast<double>(std::sqrt(difference_l2 / expected_l2));
  return {finite, equal, exact, cosine, nrmse, max_abs};
}

Json byte_diagnostic(const std::span<const std::byte> observed,
                     const std::span<const std::byte> expected) {
  return Json{{"bytes", observed.size()},
              {"bitwise_equal", observed.size() == expected.size() &&
                                    std::equal(observed.begin(), observed.end(),
                                               expected.begin())},
              {"observed_sha256", sha256(observed)},
              {"expected_sha256", sha256(expected)}};
}

Json bf16_diagnostic(const std::span<const std::byte> observed,
                     const std::span<const std::byte> expected) {
  const auto metrics = compare_bf16(observed, expected);
  return Json{{"bytes", observed.size()},
              {"all_finite", metrics.all_finite},
              {"bitwise_equal", metrics.bitwise_equal},
              {"exact_elements", metrics.exact_elements},
              {"elements", observed.size() / 2},
              {"cosine", metrics.cosine},
              {"normalized_rmse", metrics.normalized_rmse},
              {"max_abs", metrics.max_abs},
              {"observed_sha256", sha256(observed)},
              {"expected_sha256", sha256(expected)}};
}

void write_atomic(const std::filesystem::path& path,
                  const std::span<const std::byte> payload) {
  const auto parent = path.parent_path().empty() ? std::filesystem::path(".")
                                                 : path.parent_path();
  std::filesystem::create_directories(parent);
  const auto partial = parent / ("." + path.filename().string() + ".partial");
  {
    std::ofstream stream(partial, std::ios::binary | std::ios::trunc);
    if (!stream ||
        (payload.size() != 0 &&
         !stream.write(reinterpret_cast<const char*>(payload.data()),
                       static_cast<std::streamsize>(payload.size())))) {
      fail("cannot write result artifact: " + path.filename().string());
    }
    stream.flush();
    if (!stream) fail("cannot flush result artifact: " + path.filename().string());
  }
  std::filesystem::rename(partial, path);
}

std::filesystem::path artifact_path(const std::filesystem::path& report,
                                    const std::string_view suffix) {
  return report.parent_path() /
         (report.stem().string() + "." + std::string(suffix));
}

std::string device_name(const CUdevice device) {
  std::array<char, 256> buffer{};
  cuda_check("cuDeviceGetName",
             cuDeviceGetName(buffer.data(), static_cast<int>(buffer.size()),
                             device));
  return buffer.data();
}

int device_attribute(const CUdevice device,
                     const CUdevice_attribute attribute,
                     const char* operation) {
  int result{};
  cuda_check(operation, cuDeviceGetAttribute(&result, attribute, device));
  return result;
}

Json execute(const Arguments& arguments) {
  constexpr auto layout = RoutedM1WorkspaceLayout::frozen();
  const SelectionRequest request{3, {0, 1, 2, 3, 4, 5, 6, 7}, std::nullopt};
  const auto receipt = load_and_validate_routed_receipt(arguments.bundle_root);
  // Numerical qualification requires complete child evidence, not merely the
  // execution-only admission now performed by child Driver activation.
  static_cast<void>(mirage::backends::deepgemm_aot::load_and_validate_bundle(receipt.w13.root));
  static_cast<void>(mirage::backends::deepgemm_aot::load_and_validate_bundle(receipt.w2.root));
  const auto selection = load_and_select_package(arguments.package_root, request);
  verify_pack_integrity(selection);
  const auto input = make_fixed_input(request);
  validate_fixed_evidence(receipt, selection, input);

  const auto expected_input_fp8 =
      read_verified_routed_artifact(receipt, "expected_input_fp8");
  const auto expected_input_scale =
      read_verified_routed_artifact(receipt, "expected_input_scale_i32");
  const auto expected_gate_up =
      read_verified_routed_artifact(receipt, "expected_gate_up_bf16");
  const auto expected_activation =
      read_verified_routed_artifact(receipt, "expected_activation_fp8");
  const auto expected_activation_scale =
      read_verified_routed_artifact(receipt, "expected_activation_scale_i32");
  const auto expected_route_outputs =
      read_verified_routed_artifact(receipt, "expected_route_outputs_bf16");
  const auto expected_output =
      read_verified_routed_artifact(receipt, "expected_output_bf16");
  if (expected_input_fp8.size() != layout.input_fp8.bytes ||
      expected_input_scale.size() != layout.input_scale_i32.bytes ||
      expected_gate_up.size() != layout.gate_up_bf16.bytes ||
      expected_activation.size() != layout.activation_fp8.bytes ||
      expected_activation_scale.size() != layout.activation_scale_i32.bytes ||
      expected_route_outputs.size() != layout.route_outputs_bf16.bytes ||
      expected_output.size() != hidden_size * 2U) {
    fail("routed numerical Oracle artifact sizes differ from workspace layout");
  }

  PrimaryContext primary;
  const auto device = primary.device();
  const auto major = device_attribute(
      device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
      "cuDeviceGetAttribute(compute major)");
  const auto minor = device_attribute(
      device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
      "cuDeviceGetAttribute(compute minor)");
  if (major != 12 || minor != 1) fail("routed AOT harness requires SM121/GB10");

  if (fixed_route_count >
      (std::numeric_limits<std::size_t>::max() -
       (expert_block_alignment - 1U)) /
          expert_block_bytes) {
    fail("Expert Arena allocation size overflows");
  }
  const auto arena_bytes = fixed_route_count * expert_block_bytes +
                           expert_block_alignment - 1U;
  DeviceAllocation arena(arena_bytes);
  DeviceAllocation hidden(input.hidden_bf16.size() * sizeof(std::uint16_t));
  DeviceAllocation route_ids(input.route_ids.size() * sizeof(std::int32_t));
  DeviceAllocation route_weights(input.route_weights.size() * sizeof(float));
  DeviceAllocation output(hidden_size * sizeof(std::uint16_t));
  DeviceAllocation workspace(decode_workspace_bytes);
  Stream stream;
  Event started;
  Event finished;

  const auto arena_base = align_up(arena.address(), expert_block_alignment);
  for (std::size_t route = 0; route < fixed_route_count; ++route) {
    const auto payload = read_pack_range(selection, selection.routes[route]);
    // The host Package reader intentionally owns ordinary pageable buffers.
    // Driver-API async HtoD requires page-locked host memory, so materialize
    // before the measured interval; the context fence below completes the
    // default-stream DMA before the nonblocking compute stream can read it.
    cuda_check("cuMemcpyHtoD(Expert Block)",
               cuMemcpyHtoD(arena_base + route * expert_block_bytes,
                            payload.data(), payload.size()));
  }
  cuda_check("cuMemcpyHtoD(hidden)",
             cuMemcpyHtoD(hidden.address(), input.hidden_bf16.data(),
                          input.hidden_bf16.size() * sizeof(std::uint16_t)));
  cuda_check("cuMemcpyHtoD(route IDs)",
             cuMemcpyHtoD(route_ids.address(), input.route_ids.data(),
                          input.route_ids.size() * sizeof(std::int32_t)));
  cuda_check("cuMemcpyHtoD(route weights)",
             cuMemcpyHtoD(route_weights.address(), input.route_weights.data(),
                          input.route_weights.size() * sizeof(float)));
  cuda_check("cuMemsetD8Async(output)",
             cuMemsetD8Async(output.address(), 0, output.bytes(), stream.get()));
  cuda_check("cuMemsetD8Async(workspace)",
             cuMemsetD8Async(workspace.address(), 0, workspace.bytes(),
                             stream.get()));
  cuda_check("cuCtxSynchronize(materialization)", cuCtxSynchronize());

  const FixedDescriptorBundle descriptors(selection.layer_id);
  const char* reason = nullptr;
  if (!RoutedExpertPluginV1::validate_package(&descriptors.package(), &reason)) {
    fail(reason == nullptr ? "formal routed Plugin rejected Package"
                           : std::string(reason));
  }
  auto backend =
      activate_driver_backend(arguments.bundle_root, descriptors.package());
  if (!RoutedExpertPluginV1::validate_node(&descriptors.node(),
                                            &descriptors.domain(), &reason) ||
      !backend->validate_node(descriptors.node(), descriptors.domain(),
                              &reason)) {
    fail(reason == nullptr ? "formal routed Plugin rejected node"
                           : std::string(reason));
  }

  std::array<RoutedExpertBindingV1, fixed_route_count> bindings{};
  for (std::size_t route = 0; route < bindings.size(); ++route) {
    bindings[route] = RoutedExpertBindingV1{
        selection.layer_id,
        selection.routes[route].route_expert_id,
        route,
        1,
        reinterpret_cast<void*>(arena_base + route * expert_block_bytes),
        expert_block_bytes,
    };
  }
  const std::array<const void*, 3> inputs{
      reinterpret_cast<void*>(hidden.address()),
      reinterpret_cast<void*>(route_ids.address()),
      reinterpret_cast<void*>(route_weights.address())};
  const std::array<void*, 1> outputs{
      reinterpret_cast<void*>(output.address())};
  const RoutedExpertLaunchV1 launch{
      &descriptors.node(),
      &descriptors.domain(),
      bindings.data(),
      bindings.size(),
      inputs.data(),
      outputs.data(),
      nullptr,
      nullptr,
      reinterpret_cast<void*>(workspace.address()),
      workspace.bytes(),
      1,
      1,
      0,
      static_cast<void*>(stream.get()),
  };

  std::size_t free_before{};
  std::size_t total_bytes{};
  cuda_check("cuMemGetInfo(before launch)",
             cuMemGetInfo(&free_before, &total_bytes));
  cuda_check("cuEventRecord(start)",
             cuEventRecord(started.get(), stream.get()));
  const auto status = RoutedExpertPluginV1::launch(*backend, &launch);
  if (status != KernelStatusV1::success) {
    fail("formal RoutedExpertPluginV1 launch returned status " +
         std::to_string(static_cast<std::int32_t>(status)));
  }
  cuda_check("cuEventRecord(finish)",
             cuEventRecord(finished.get(), stream.get()));
  cuda_check("cuEventSynchronize(finish)",
             cuEventSynchronize(finished.get()));
  float launch_milliseconds{};
  cuda_check("cuEventElapsedTime",
             cuEventElapsedTime(&launch_milliseconds, started.get(),
                                finished.get()));
  std::size_t free_after{};
  std::size_t total_after{};
  cuda_check("cuMemGetInfo(after launch)",
             cuMemGetInfo(&free_after, &total_after));
  if (total_after != total_bytes) fail("CUDA device capacity changed during launch");

  const auto observed_input_fp8 = copy_from_device(
      workspace.address() + layout.input_fp8.offset, layout.input_fp8.bytes);
  const auto observed_input_scale = copy_from_device(
      workspace.address() + layout.input_scale_i32.offset,
      layout.input_scale_i32.bytes);
  const auto observed_gate_up = copy_from_device(
      workspace.address() + layout.gate_up_bf16.offset,
      layout.gate_up_bf16.bytes);
  const auto observed_activation = copy_from_device(
      workspace.address() + layout.activation_fp8.offset,
      layout.activation_fp8.bytes);
  const auto observed_activation_scale = copy_from_device(
      workspace.address() + layout.activation_scale_i32.offset,
      layout.activation_scale_i32.bytes);
  const auto observed_route_outputs = copy_from_device(
      workspace.address() + layout.route_outputs_bf16.offset,
      layout.route_outputs_bf16.bytes);
  const auto observed_output = copy_from_device(output.address(), output.bytes());

  const auto final_metrics = compare_bf16(observed_output, expected_output);
  const auto passed = final_metrics.all_finite &&
                      final_metrics.cosine >= receipt.numerical_gate.cosine_min &&
                      final_metrics.normalized_rmse <=
                          receipt.numerical_gate.normalized_rmse_max;

  const auto output_path = artifact_path(arguments.report_path, "output.bf16.raw");
  const auto route_outputs_path =
      artifact_path(arguments.report_path, "route-outputs.bf16.raw");
  const auto input_fp8_path = artifact_path(arguments.report_path, "input.fp8.raw");
  const auto input_scale_path =
      artifact_path(arguments.report_path, "input-scale.i32.raw");
  const auto gate_up_path =
      artifact_path(arguments.report_path, "last-route-gate-up.bf16.raw");
  const auto activation_path =
      artifact_path(arguments.report_path, "last-route-activation.fp8.raw");
  const auto activation_scale_path = artifact_path(
      arguments.report_path, "last-route-activation-scale.i32.raw");
  write_atomic(output_path, observed_output);
  write_atomic(route_outputs_path, observed_route_outputs);
  write_atomic(input_fp8_path, observed_input_fp8);
  write_atomic(input_scale_path, observed_input_scale);
  write_atomic(gate_up_path, observed_gate_up);
  write_atomic(activation_path, observed_activation);
  write_atomic(activation_scale_path, observed_activation_scale);

  int driver_version{};
  cuda_check("cuDriverGetVersion", cuDriverGetVersion(&driver_version));
  std::size_t device_total{};
  cuda_check("cuDeviceTotalMem", cuDeviceTotalMem(&device_total, device));
  Json routes = Json::array();
  for (const auto& route : selection.routes) {
    routes.push_back({{"route_index", route.route_index},
                      {"expert_id", route.route_expert_id},
                      {"block_sha256", route.block_sha256},
                      {"pack_offset", route.pack_offset}});
  }
  return Json{
      {"schema_version", 1},
      {"kind", "mirage-deepgemm-aot-routed-m1-result"},
      {"status", passed ? "pass" : "fail"},
      {"scope", "fixed-layer3-eight-distinct-expert-routed-mlp"},
      {"package",
       {{"index_sha256", selection.package_index_sha256},
        {"pack_sha256", selection.pack_sha256},
        {"pack_bytes", selection.pack_bytes}}},
      {"bundle",
       {{"launch_recipe_sha256", receipt.launch_recipe_sha256},
        {"w13_launch_recipe_sha256", receipt.w13.launch_recipe_sha256},
        {"w2_launch_recipe_sha256", receipt.w2.launch_recipe_sha256}}},
      {"routes", std::move(routes)},
      {"plugin",
       {{"abi_version", mirage::kernel_plugin_abi_v1},
        {"kernel_id", descriptors.node().kernel_id},
        {"implementation", "deepgemm-aot-driver-routed-m1"},
        {"activation_binding", "explicit-private-bundle-path"},
        {"formal_launch_boundary", "RoutedExpertPluginV1-core"}}},
      {"online_contract",
       {{"python", false},
        {"pytorch", false},
        {"vllm_runtime", false},
        {"jit", false},
        {"weight_repack", false},
        {"launch_time_cuda_malloc", false},
        {"workspace_preallocated", true},
        {"blocks_materialized_before_launch", true}}},
      {"execution",
       {{"tokens", 1},
        {"route_count", 8},
        {"primitive_launch_count", 26},
        {"workspace_bytes", workspace.bytes()},
        {"workspace_used_bytes", layout.bytes},
        {"launch_milliseconds", launch_milliseconds},
        {"free_bytes_before_launch", free_before},
        {"free_bytes_after_launch", free_after}}},
      {"hardware",
       {{"device", device_name(device)},
        {"compute_capability", {major, minor}},
        {"cuda_driver_version", driver_version},
        {"total_device_bytes", device_total}}},
      {"diagnostics",
       {{"input_fp8",
         byte_diagnostic(observed_input_fp8, expected_input_fp8)},
        {"input_scale_i32",
         byte_diagnostic(observed_input_scale, expected_input_scale)},
        {"last_route_gate_up_bf16",
         bf16_diagnostic(observed_gate_up, expected_gate_up)},
        {"last_route_activation_fp8",
         byte_diagnostic(observed_activation, expected_activation)},
        {"last_route_activation_scale_i32",
         byte_diagnostic(observed_activation_scale,
                         expected_activation_scale)},
        {"route_outputs_bf16",
         bf16_diagnostic(observed_route_outputs, expected_route_outputs)}}},
      {"output",
       {{"dtype", "BF16"},
        {"shape", {1, hidden_size}},
        {"bytes", observed_output.size()},
        {"raw_file", output_path.filename().string()},
        {"observed_sha256", sha256(observed_output)},
        {"expected_sha256", sha256(expected_output)},
        {"all_finite", final_metrics.all_finite},
        {"bitwise_equal", final_metrics.bitwise_equal},
        {"exact_elements", final_metrics.exact_elements},
        {"cosine", final_metrics.cosine},
        {"normalized_rmse", final_metrics.normalized_rmse},
        {"max_abs", final_metrics.max_abs}}},
      {"gate",
       {{"cosine_min", receipt.numerical_gate.cosine_min},
        {"normalized_rmse_max",
         receipt.numerical_gate.normalized_rmse_max}}},
      {"debug_artifacts",
       {{"input_fp8", input_fp8_path.filename().string()},
        {"input_scale_i32", input_scale_path.filename().string()},
        {"last_route_gate_up_bf16", gate_up_path.filename().string()},
        {"last_route_activation_fp8", activation_path.filename().string()},
        {"last_route_activation_scale_i32",
         activation_scale_path.filename().string()},
        {"route_outputs_bf16", route_outputs_path.filename().string()}}}};
}

}  // namespace

int main(const int argc, char** argv) {
  try {
    static_assert(std::endian::native == std::endian::little,
                  "fixed routed artifacts require little endian");
    const auto arguments = parse_arguments(argc, argv);
    const auto report = execute(arguments);
    const auto encoded = report.dump(2) + "\n";
    write_atomic(arguments.report_path,
                 std::as_bytes(std::span<const char>(encoded.data(),
                                                     encoded.size())));
    std::cout << report.dump() << '\n';
    return report.at("status") == "pass" ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << Json{{"schema_version", 1},
                      {"kind", "mirage-deepgemm-aot-routed-m1-error"},
                      {"status", "error"},
                      {"message", error.what()}}
                         .dump()
              << '\n';
    return 2;
  }
}
