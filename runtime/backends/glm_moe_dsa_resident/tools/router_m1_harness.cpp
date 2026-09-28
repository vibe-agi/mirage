#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace mirage::backends::glm_moe_dsa_resident::acceptance {
namespace {

constexpr double kMinimumCosine = 0.9999;
constexpr double kMaximumNrmse = 0.01;
constexpr double kMaximumWeightError = 2e-6;

std::uint32_t word(const std::span<const std::byte> bytes,
                   const std::size_t index) {
  std::uint32_t value = 0;
  for (std::size_t byte = 0; byte < 4; ++byte) {
    value |= std::to_integer<std::uint32_t>(bytes[index * 4 + byte]) << (byte * 8);
  }
  return value;
}

nlohmann::json fp32_metrics(const std::span<const std::byte> actual,
                            const std::span<const std::byte> expected) {
  double dot = 0, aa = 0, bb = 0, squared_error = 0, absolute_error = 0, max_abs = 0;
  std::size_t exact = 0, nonfinite_actual = 0, nonfinite_expected = 0;
  const auto count = actual.size() / 4;
  for (std::size_t index = 0; index < count; ++index) {
    const auto actual_bits = word(actual, index), expected_bits = word(expected, index);
    exact += actual_bits == expected_bits;
    const double a = std::bit_cast<float>(actual_bits);
    const double b = std::bit_cast<float>(expected_bits);
    nonfinite_actual += !std::isfinite(a);
    nonfinite_expected += !std::isfinite(b);
    if (!std::isfinite(a) || !std::isfinite(b)) continue;
    const double difference = a - b;
    dot += a * b; aa += a * a; bb += b * b;
    squared_error += difference * difference;
    absolute_error += std::abs(difference);
    max_abs = std::max(max_abs, std::abs(difference));
  }
  const bool finite = nonfinite_actual == 0 && nonfinite_expected == 0;
  const bool nonzero_norms = finite && aa > 0 && bb > 0;
  nlohmann::json result{
      {"elements", count}, {"all_finite", finite},
      {"nonfinite_actual", nonfinite_actual}, {"nonfinite_expected", nonfinite_expected},
      {"nonzero_norms", nonzero_norms}, {"exact_elements", exact},
      {"bitwise_equal", exact == count}, {"cosine", nullptr},
      {"normalized_rmse", nullptr}, {"max_abs", nullptr},
      {"mean_abs", nullptr}, {"rmse", nullptr},
      {"actual_rms", nullptr}, {"reference_rms", nullptr}};
  if (finite) {
    result["max_abs"] = max_abs;
    result["mean_abs"] = absolute_error / static_cast<double>(count);
    result["rmse"] = std::sqrt(squared_error / static_cast<double>(count));
    result["actual_rms"] = std::sqrt(aa / static_cast<double>(count));
    result["reference_rms"] = std::sqrt(bb / static_cast<double>(count));
  }
  if (nonzero_norms) {
    result["cosine"] = std::clamp(dot / std::sqrt(aa * bb), -1.0, 1.0);
    result["normalized_rmse"] = std::sqrt(squared_error / bb);
  }
  return result;
}

}  // namespace

nlohmann::json router_gates() {
  return {{"route_ids", "ordered Top-8 exact"},
          {"router_logits", {{"all_finite", true}, {"nonzero_norms", true},
                             {"minimum_cosine", kMinimumCosine}, {"maximum_normalized_rmse", kMaximumNrmse}}},
          {"route_weights", {{"all_finite", true}, {"nonzero_norms", true},
                             {"maximum_absolute_error", kMaximumWeightError}}}};
}

// One acceptance seam for the native tool and its host-only regression check.
// These gates are fixed before the official run, never fitted to its results.
nlohmann::json compare_router_outputs(
    const std::span<const std::byte> logits, const std::span<const std::byte> expected_logits,
    const std::span<const std::byte> ids, const std::span<const std::byte> expected_ids,
    const std::span<const std::byte> weights, const std::span<const std::byte> expected_weights) {
  if (logits.size() != 1024 || expected_logits.size() != 1024 ||
      ids.size() != 32 || expected_ids.size() != 32 ||
      weights.size() != 32 || expected_weights.size() != 32) {
    throw std::runtime_error("Router comparison requires FP32[1,256], INT32[1,8], FP32[1,8]");
  }
  auto logit_result = fp32_metrics(logits, expected_logits);
  auto weight_result = fp32_metrics(weights, expected_weights);
  const bool logits_pass = logit_result.at("nonzero_norms").get<bool>() &&
      logit_result.at("cosine").get<double>() >= kMinimumCosine &&
      logit_result.at("normalized_rmse").get<double>() <= kMaximumNrmse;
  const bool weights_pass = weight_result.at("nonzero_norms").get<bool>() &&
      weight_result.at("max_abs").get<double>() <= kMaximumWeightError;
  logit_result["passed"] = logits_pass;
  weight_result["passed"] = weights_pass;
  auto actual_order = nlohmann::json::array(), expected_order = nlohmann::json::array();
  std::size_t matches = 0;
  for (std::size_t index = 0; index < 8; ++index) {
    actual_order.push_back(std::bit_cast<std::int32_t>(word(ids, index)));
    expected_order.push_back(std::bit_cast<std::int32_t>(word(expected_ids, index)));
    matches += word(ids, index) == word(expected_ids, index);
  }
  return {{"gates", router_gates()}, {"router_logits", std::move(logit_result)},
          {"route_ids", {{"ordered_exact", matches == 8}, {"matching_positions", matches},
                         {"actual", actual_order}, {"expected", expected_order}, {"passed", matches == 8}}},
          {"route_weights", std::move(weight_result)},
          {"passed", logits_pass && weights_pass && matches == 8}};
}

}  // namespace mirage::backends::glm_moe_dsa_resident::acceptance

#ifndef MIRAGE_ROUTER_M1_COMPARE_ONLY

#include "mirage/backends/glm_moe_dsa_resident/contract.hpp"
#include "mirage/backends/glm_moe_dsa_resident/plugin.hpp"
#include "shared_fixture.hpp"
#include "sha256.hpp"

#include <cuda.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>

namespace b = mirage::backends::glm_moe_dsa_resident;
namespace a = b::acceptance;
using mirage::KernelStatusV1;
using mirage::ScalarType;

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void check(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return;
  const char* name = nullptr;
  static_cast<void>(cuGetErrorName(status, &name));
  throw std::runtime_error(std::string(operation) + ": " +
                           (name == nullptr ? "CUDA error" : name));
}

enum BufferIndex : std::size_t { hidden, weight, bias, logits, ids, weights };
constexpr std::array<std::size_t, 6> kBufferBytes{12288, 3145728, 1024, 1024, 32, 32};

struct PrimaryContext final {
  CUdevice device;
  CUcontext context{};
  explicit PrimaryContext(CUdevice selected) : device(selected) {
    check(cuDevicePrimaryCtxRetain(&context, device), "retain primary context");
  }
  ~PrimaryContext() { static_cast<void>(release()); }
  CUresult release() noexcept {
    if (context == nullptr) return CUDA_SUCCESS;
    const auto result = cuDevicePrimaryCtxRelease(device);
    if (result == CUDA_SUCCESS) context = nullptr;
    return result;
  }
  PrimaryContext(const PrimaryContext&) = delete;
  PrimaryContext& operator=(const PrimaryContext&) = delete;
};

// This one-shot harness owns its stream and all six exact-size device buffers.
// Cleanup drains before releasing any buffer, including on a failed launch.
struct Device final {
  CUdevice device{};
  std::shared_ptr<PrimaryContext> context_owner;
  CUcontext context{};
  CUstream stream{};
  std::array<CUdeviceptr, 6> buffers{};
  void* plugin_instance{};
  mirage::DestroyResidentKernelV1 destroy_plugin{};
  CUresult& drain_status;
  CUresult& release_status;
  std::size_t allocation_calls{0};
  bool pushed{false};
  int major{}, minor{}, driver{};

  Device(CUresult& drain, CUresult& released) : drain_status(drain), release_status(released) {
    check(cuInit(0), "cuInit");
    check(cuDeviceGet(&device, 0), "cuDeviceGet");
    context_owner = std::make_shared<PrimaryContext>(device);
    context = context_owner->context;
    try {
      check(cuCtxPushCurrent(context), "push activation context");
      pushed = true;
      check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "device major");
      check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "device minor");
      check(cuDriverGetVersion(&driver), "driver version");
      require(major == 12 && minor == 1, "Router harness requires sm_121");
      check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create explicit stream");
      for (std::size_t index = 0; index < buffers.size(); ++index) {
        check(cuMemAlloc(&buffers[index], kBufferBytes[index]), "preallocate Router buffer");
        ++allocation_calls;
      }
    } catch (...) { cleanup(); throw; }
  }
  ~Device() { cleanup(); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  void cleanup() noexcept {
    if (stream != nullptr) {
      drain_status = cuStreamSynchronize(stream);
      // A failed drain cannot authorize freeing in-flight storage. Retain it
      // until this one-shot process exits, after writing the failure report.
      if (drain_status != CUDA_SUCCESS) {
        // One-shot failure evidence: leave the retained context for process
        // teardown rather than retiring possibly in-flight allocations.
        context_owner->context = nullptr;
        return;
      }
    }
    if (plugin_instance != nullptr) destroy_plugin(plugin_instance);
    const auto released = [&](CUresult status) {
      if (release_status == CUDA_SUCCESS) release_status = status;
    };
    for (auto pointer : buffers) {
      if (pointer != 0) released(cuMemFree(pointer));
    }
    if (stream != nullptr) released(cuStreamDestroy(stream));
    if (pushed) { CUcontext popped{}; released(cuCtxPopCurrent(&popped)); }
    if (context_owner != nullptr) released(context_owner->release());
  }
  void* address(BufferIndex index) const { return reinterpret_cast<void*>(buffers[index]); }
  void upload(BufferIndex index, std::span<const std::byte> payload) const {
    require(payload.size() == kBufferBytes[index], "Router upload extent differs");
    check(cuMemcpyHtoD(buffers[index], payload.data(), payload.size()), "Router input upload");
    check(cuCtxSynchronize(), "complete Router upload before nonblocking launches");
  }
};

void write_file(const std::filesystem::path& filename, std::span<const std::byte> payload) {
  std::ofstream output(filename, std::ios::binary | std::ios::out);
  require(static_cast<bool>(output), "cannot open acceptance output");
  output.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
  output.close();
  require(static_cast<bool>(output), "cannot finish acceptance output");
}

void save_artifact(const std::filesystem::path& output, const char* role,
                   std::span<const std::byte> payload, nlohmann::json& report) {
  const auto filename = std::string(role) + ".raw";
  write_file(output / filename, payload);
  report["artifacts"][role] = {{"file", filename}, {"bytes", payload.size()},
                                {"sha256", mirage::detail::sha256_hex(payload)}};
}

mirage::RuntimeTensorDescriptorV1 tensor(const char* id, ScalarType dtype,
                                         std::int64_t columns, std::size_t width) {
  return {id, static_cast<std::size_t>(columns) * width, dtype, 2,
          {1, columns, 0, 0}, {columns, 1, 0, 0}};
}

void run(const std::filesystem::path& fixture_root, const std::string& digest,
          const std::filesystem::path& output, nlohmann::json& report) {
  report["stage"] = "authenticate-fixture";
  const auto fixture = a::load_router_fixture(fixture_root, digest);
  report["fixture_sha256"] = fixture.receipt_sha256;
  report["target"] = fixture.receipt.at("target");
  for (const auto& [role, payload] : fixture.artifacts) {
    report["authenticated_inputs"][role] = {
        {"bytes", payload.size()}, {"sha256", mirage::detail::sha256_hex(payload)}};
  }

  auto gate_input = tensor("ffn_input", ScalarType::bf16, b::hidden_size, 2);
  auto gate_output = tensor("router_logits", ScalarType::fp32, b::routed_expert_count, 4);
  mirage::ResidentOperandDescriptorV1 gate_weight{
      "resident.layer.3.router.weight", 0, kBufferBytes[weight], ScalarType::bf16,
      2, {256, 6144, 0, 0}, {6144, 1, 0, 0}};
  mirage::ResidentNodeDescriptorV1 gate_node{
      "layer.3.router-gate.acceptance", b::router_gate_kernel_id, b::target_sm, 0, 256,
      &gate_input, 1, &gate_output, 1, nullptr, 0, &gate_weight, 1};
  std::array topk_outputs{tensor("route_ids", ScalarType::int32, b::routed_top_k, 4),
                          tensor("route_weights", ScalarType::fp32, b::routed_top_k, 4)};
  mirage::ResidentOperandDescriptorV1 correction{
      "resident.layer.3.router.correction_bias", 0, kBufferBytes[bias], ScalarType::fp32,
      1, {256, 0, 0, 0}, {1, 0, 0, 0}};
  mirage::ResidentNodeDescriptorV1 topk_node{
      "layer.3.router-topk.acceptance", b::router_topk_kernel_id, b::target_sm, 0, 256,
      &gate_output, 1, topk_outputs.data(), topk_outputs.size(), nullptr, 0, &correction, 1};
  report["stage"] = "validate-plugin-descriptors";
  const auto& plugin = b::resident_plugin();
  require(plugin.abi_version == mirage::kernel_plugin_abi_v1 &&
              plugin.plugin_id != nullptr && plugin.validate != nullptr &&
              plugin.create != nullptr && plugin.destroy != nullptr && plugin.launch != nullptr,
          "Router Plugin is incomplete");
  report["plugin_id"] = plugin.plugin_id;
  report["kernel_ids"] = {gate_node.kernel_id, topk_node.kernel_id};
  for (const auto* node : {&gate_node, &topk_node}) {
    const char* reason = nullptr;
    if (!plugin.validate(node, &reason)) {
      throw std::runtime_error(reason == nullptr ? "Router Plugin rejected descriptor" : reason);
    }
  }

  // Oracle logits/IDs/weights remain on the host. Only these three roles are
  // uploaded; the Gate's actual output is the Top-K's input on the same stream.
  std::array<std::byte, 1024> actual_logits{};
  std::array<std::byte, 32> actual_ids{}, actual_weights{};
  CUresult drain_status = CUDA_SUCCESS;
  CUresult release_status = CUDA_SUCCESS;
  try {
    report["stage"] = "preallocate-device-buffers";
    Device device(drain_status, release_status);
    report["device"] = {{"ordinal", 0}, {"compute_major", device.major},
                         {"compute_minor", device.minor}, {"driver_version", device.driver}};
    report["stage"] = "activate-router-plugin";
    device.destroy_plugin = plugin.destroy;
    const mirage::ResidentNodeDescriptorV1* nodes[]{&gate_node, &topk_node};
    const char* reason = nullptr;
    const b::RouterActivationInput activation{
        device.context, device.context_owner};
    device.plugin_instance = plugin.create(&activation, nodes, 2, &reason);
    if (device.plugin_instance == nullptr) {
      throw std::runtime_error(reason == nullptr ? "Router Plugin activation failed" : reason);
    }
    device.upload(hidden, fixture.artifacts.at("ffn_input"));
    device.upload(weight, fixture.artifacts.at("weight"));
    device.upload(bias, fixture.artifacts.at("bias"));
    // Sentinels make a partial write visibly fail the finite/exact gates.
    for (const auto index : {logits, ids, weights}) {
      check(cuMemsetD8Async(device.buffers[index], 0xff, kBufferBytes[index], device.stream), "poison Router output");
    }
    report["observations"] = {
        {"harness_device_allocations_before_launch", device.allocation_calls},
        {"harness_device_allocations_after_first_launch", nullptr},
        {"harness_device_bytes", std::accumulate(kBufferBytes.begin(), kBufferBytes.end(), std::size_t{0})},
        {"workspace_bytes", 0},
        {"uploaded_roles", {"ffn_input", "weight", "bias"}},
        {"oracle_output_uploads", 0}, {"native_allocation_tracing", false},
        {"filesystem_syscall_tracing", false}};
    const auto allocations_before_launch = device.allocation_calls;

    const void* gate_inputs[]{device.address(hidden)};
    void* gate_outputs[]{device.address(logits)};
    const void* gate_operands[]{device.address(weight)};
    const mirage::ResidentLaunchV1 gate_launch{
        &gate_node, gate_inputs, gate_outputs, nullptr, gate_operands,
        nullptr, 1, 1, 0, device.stream};
    const void* topk_inputs[]{device.address(logits)};
    void* topk_pointers[]{device.address(ids), device.address(weights)};
    const void* topk_operands[]{device.address(bias)};
    const mirage::ResidentLaunchV1 topk_launch{
        &topk_node, topk_inputs, topk_pointers, nullptr, topk_operands,
        nullptr, 1, 1, 0, device.stream};

    report["stage"] = "launch-router-gate";
    const auto gate_status = plugin.launch(device.plugin_instance, &gate_launch);
    report["launch_status"]["router_gate"] = gate_status;
    check(cuStreamSynchronize(device.stream), "observe Router Gate completion");
    check(cuMemcpyDtoH(actual_logits.data(), device.buffers[logits], actual_logits.size()), "download Router logits");
    save_artifact(output, "router_logits", actual_logits, report);
    require(gate_status == static_cast<std::int32_t>(KernelStatusV1::success), "Router Gate launch failed");

    report["stage"] = "launch-router-topk";
    const auto topk_status = plugin.launch(device.plugin_instance, &topk_launch);
    report["launch_status"]["router_topk"] = topk_status;
    check(cuStreamSynchronize(device.stream), "observe Router Top-K completion");
    check(cuMemcpyDtoH(actual_ids.data(), device.buffers[ids], actual_ids.size()), "download Router IDs");
    check(cuMemcpyDtoH(actual_weights.data(), device.buffers[weights], actual_weights.size()), "download Router weights");
    save_artifact(output, "route_ids", actual_ids, report);
    save_artifact(output, "route_weights", actual_weights, report);
    report["observations"]["harness_device_allocations_after_first_launch"] =
        device.allocation_calls - allocations_before_launch;
    require(topk_status == static_cast<std::int32_t>(KernelStatusV1::success), "Router Top-K launch failed");
  } catch (...) {
    report["cleanup_stream_status"] = static_cast<int>(drain_status);
    report["cleanup_release_status"] = static_cast<int>(release_status);
    report["gpu_resources_retained_until_process_exit"] = drain_status != CUDA_SUCCESS;
    throw;
  }
  report["cleanup_stream_status"] = static_cast<int>(drain_status);
  report["cleanup_release_status"] = static_cast<int>(release_status);
  report["gpu_resources_retained_until_process_exit"] = drain_status != CUDA_SUCCESS;
  check(drain_status, "drain Router stream before cleanup");
  check(release_status, "release Router resources");

  report["stage"] = "compare-frozen-oracle";
  report["comparison"] = a::compare_router_outputs(
      actual_logits, fixture.artifacts.at("router_logits"),
      actual_ids, fixture.artifacts.at("route_ids"),
      actual_weights, fixture.artifacts.at("route_weights"));
  require(report.at("comparison").at("passed").get<bool>(), "fixed Router numerical gates failed");
  report["status"] = "passed";
  report["passed"] = true;
  report["stage"] = "complete";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: router_m1_harness FIXTURE_ROOT CANONICAL_RECEIPT_SHA NEW_OUTPUT_DIR\n";
    return 2;
  }
  const std::filesystem::path output = argv[3];
  try {
    require(std::filesystem::create_directory(output), "output directory must be fresh");
  } catch (const std::exception& error) {
    std::cerr << "Router harness: " << error.what() << '\n';
    return 1;  // Never overwrite an existing output, even to save an error.
  }
  nlohmann::json report{
      {"schema_version", 1}, {"kind", "mirage-glm-router-m1-native-result"},
      {"scope", "Router-only gate -> Top-K; no ModelRuntime or Expert Fault closure"},
      {"oracle_role", "fixture IDs/logits/weights are comparison-only, never production demand"},
      {"requested_fixture_sha256", argv[2]}, {"gates", a::router_gates()},
      {"plugin_contract", {{"enqueue_only", true}, {"launch_allocations_forbidden", true},
                            {"launch_file_io_forbidden", true}, {"launch_jit_forbidden", true}}},
      {"observation_scope", "harness calls only; native allocation/file-I/O absence is not measured"},
      {"status", "failed"}, {"passed", false}, {"artifacts", nlohmann::json::object()}};
  int result = 1;
  try { run(argv[1], argv[2], output, report); result = 0; }
  catch (const std::exception& error) { report["error"] = error.what(); }
  catch (...) { report["error"] = "unknown Router harness failure"; }
  try {
    const auto serialized = report.dump(2) + "\n";
    write_file(output / "result.json", std::as_bytes(std::span(serialized)));
    std::cout << (output / "result.json").string() << '\n';
  } catch (const std::exception& error) {
    std::cerr << "Router harness cannot save report: " << error.what() << '\n';
    return 1;
  }
  if (result != 0) std::cerr << "Router harness: " << report.at("error").get<std::string>() << '\n';
  return result;
}

#endif  // MIRAGE_ROUTER_M1_COMPARE_ONLY
