// GB10 acceptance gate for the model-specific DeepSeek-V4.1 OwnerExecutor.
#include "owner_executor.hpp"

#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace dual = mirage::experiments::deepseek_v41::dual_node;
namespace native = mirage::backends::deepseek_v41_ffn;

namespace {

using Bytes = std::vector<std::byte>;

constexpr std::uint32_t layer = 0;
constexpr std::uint32_t expert_count = 384;
constexpr std::uint32_t experts_per_owner = expert_count / 2;
constexpr std::size_t workspace_bytes_per_token = 52'480;
constexpr std::size_t expert_block_bytes = dual::expert_block_bytes;
constexpr std::array<std::uint32_t, dual::routes_per_token> official_experts{
    93, 80, 66, 202, 315, 137};
static_assert(sizeof(float) == sizeof(std::uint32_t));

void require(const bool condition, const std::string_view reason) {
  if (!condition) throw std::runtime_error(std::string(reason));
}

void check_cuda(const CUresult status, const std::string_view operation) {
  if (status != CUDA_SUCCESS) {
    throw std::runtime_error(std::string(operation) +
                             " failed with CUDA status " +
                             std::to_string(static_cast<int>(status)));
  }
}

void require_success(const mirage::KernelStatusV1 status,
                     const std::string_view operation) {
  if (status != mirage::KernelStatusV1::success) {
    throw std::runtime_error(std::string(operation) + " returned status " +
                             std::to_string(static_cast<int>(status)));
  }
}

Bytes read_exact(const std::filesystem::path& path, const std::size_t bytes) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(static_cast<bool>(stream), "cannot open " + path.string());
  const auto end = stream.tellg();
  require(end >= 0 && static_cast<std::uintmax_t>(end) == bytes,
          "oracle artifact size differs: " + path.string());
  Bytes result(bytes);
  stream.seekg(0);
  require(bytes == 0 ||
              static_cast<bool>(stream.read(
                  reinterpret_cast<char*>(result.data()),
                  static_cast<std::streamsize>(result.size()))),
          "short read from " + path.string());
  return result;
}

void compare(const std::span<const std::byte> observed,
             const std::span<const std::byte> expected,
             const std::string_view label) {
  require(observed.size() == expected.size(),
          std::string(label) + " extent differs");
  const auto mismatch =
      std::mismatch(observed.begin(), observed.end(), expected.begin());
  if (mismatch.first != observed.end()) {
    const auto offset =
        static_cast<std::size_t>(mismatch.first - observed.begin());
    throw std::runtime_error(
        std::string(label) + " differs at byte " + std::to_string(offset) +
        ": observed=" +
        std::to_string(std::to_integer<unsigned>(*mismatch.first)) +
        " expected=" +
        std::to_string(std::to_integer<unsigned>(*mismatch.second)));
  }
}

struct Context final {
  CUdevice device{};
  CUcontext value{};

  Context() {
    int major{}, minor{}, sms{};
    check_cuda(cuInit(0), "cuInit");
    check_cuda(cuDeviceGet(&device, 0), "cuDeviceGet");
    check_cuda(cuDeviceGetAttribute(
                   &major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device),
               "read compute capability major");
    check_cuda(cuDeviceGetAttribute(
                   &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device),
               "read compute capability minor");
    check_cuda(cuDeviceGetAttribute(
                   &sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device),
               "read multiprocessor count");
    require(major == 12 && minor == 1 && sms == 48,
            "OwnerExecutor acceptance requires NVIDIA GB10 sm_121");
    check_cuda(cuDevicePrimaryCtxRetain(&value, device),
               "cuDevicePrimaryCtxRetain");
    if (cuCtxPushCurrent(value) != CUDA_SUCCESS) {
      static_cast<void>(cuDevicePrimaryCtxRelease(device));
      value = nullptr;
      throw std::runtime_error("cuCtxPushCurrent failed");
    }
  }

  ~Context() noexcept {
    if (value == nullptr) return;
    CUcontext popped{};
    if (cuCtxSynchronize() != CUDA_SUCCESS ||
        cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != value ||
        cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) {
      std::terminate();
    }
  }

  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
};

struct DeviceBuffer final {
  CUdeviceptr value{};

  explicit DeviceBuffer(const std::size_t bytes) {
    check_cuda(cuMemAlloc(&value, bytes), "cuMemAlloc");
  }
  ~DeviceBuffer() noexcept {
    if (value != 0 && cuMemFree(value) != CUDA_SUCCESS) std::terminate();
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct Stream final {
  CUstream value{};

  Stream() { check_cuda(cuStreamCreate(&value, CU_STREAM_NON_BLOCKING),
                        "cuStreamCreate"); }
  ~Stream() noexcept {
    if (value != nullptr &&
        (cuStreamSynchronize(value) != CUDA_SUCCESS ||
         cuStreamDestroy(value) != CUDA_SUCCESS)) {
      std::terminate();
    }
  }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
};

mirage::TensorViewDescriptor matrix_view(
    const char* role, const std::size_t offset, const std::size_t bytes,
    const mirage::ScalarType dtype, const std::int64_t rows,
    const std::int64_t columns) {
  return {role, offset, bytes, dtype, 2, {rows, columns, 0, 0},
          {columns, 1, 0, 0}};
}

struct PackageDescriptor final {
  std::array<mirage::TensorViewDescriptor, 6> views{
      matrix_view("w1_weight_fp4", 0, 5'898'240,
                  mirage::ScalarType::nvfp4_packed, 2'304, 5'120),
      matrix_view("w1_scale_e8m0", 5'898'240, 368'640,
                  mirage::ScalarType::uint8, 2'304, 160),
      matrix_view("w2_weight_fp4", 6'266'880, 5'898'240,
                  mirage::ScalarType::nvfp4_packed, 5'120, 2'304),
      matrix_view("w2_scale_e8m0", 12'165'120, 368'640,
                  mirage::ScalarType::uint8, 5'120, 72),
      matrix_view("w3_weight_fp4", 12'533'760, 5'898'240,
                  mirage::ScalarType::nvfp4_packed, 2'304, 5'120),
      matrix_view("w3_scale_e8m0", 18'432'000, 368'640,
                  mirage::ScalarType::uint8, 2'304, 160),
  };
  mirage::PackageKernelDescriptor value{
      "deepseek_v41.fp4_routed_expert.v1",
      "sm_121",
      "fp4-e2m1-ue8m0-group32-v1",
      expert_block_bytes,
      workspace_bytes_per_token,
      views.data(),
      views.size(),
      4'096,
      dual::maximum_tokens};
};

mirage::RuntimeTensorDescriptorV1 matrix_tensor(
    const char* id, const std::size_t bytes, const mirage::ScalarType dtype,
    const std::int64_t rows, const std::int64_t columns) {
  return {id, bytes, dtype, 2, {rows, columns, 0, 0},
          {columns, 1, 0, 0}};
}

struct NodeDescriptor final {
  std::array<mirage::RuntimeTensorDescriptorV1, 3> inputs{
      matrix_tensor("activation.ffn_input",
                    dual::maximum_tokens * dual::hidden_bytes,
                    mirage::ScalarType::bf16, dual::maximum_tokens, 5'120),
      matrix_tensor("output.route_ids",
                    dual::maximum_tokens * dual::routes_per_token *
                        sizeof(std::int32_t),
                    mirage::ScalarType::int32, dual::maximum_tokens,
                    dual::routes_per_token),
      matrix_tensor("activation.route_weights",
                    dual::maximum_tokens * dual::routes_per_token *
                        sizeof(float),
                    mirage::ScalarType::fp32, dual::maximum_tokens,
                    dual::routes_per_token),
  };
  std::array<mirage::RuntimeTensorDescriptorV1, 1> outputs{
      matrix_tensor("activation.routed",
                    dual::maximum_tokens * dual::partial_bytes,
                    mirage::ScalarType::fp32, dual::maximum_tokens, 5'120)};
  mirage::ResidentNodeDescriptorV1 node{
      "layer.0.experts",
      "deepseek_v41.fp4_routed_expert.v1",
      "sm_121",
      dual::maximum_tokens * workspace_bytes_per_token,
      256,
      inputs.data(),
      inputs.size(),
      outputs.data(),
      outputs.size(),
      nullptr,
      0,
      nullptr,
      0};
  mirage::RoutedDomainDescriptorV1 domain{
      layer, 0, expert_count, dual::routes_per_token};
};

struct RoutedInstance final {
  const mirage::RoutedExpertKernelPluginV1& plugin;
  void* value{};

  RoutedInstance(const native::ActivationInput& activation,
                 const mirage::PackageKernelDescriptor& package)
      : plugin(native::routed_plugin()) {
    const char* reason{};
    value = plugin.create(&activation, &package, &reason);
    if (value == nullptr) {
      throw std::runtime_error(reason == nullptr
                                   ? "DeepSeek routed Plugin create failed"
                                   : reason);
    }
  }
  ~RoutedInstance() noexcept { plugin.destroy(value); }
  RoutedInstance(const RoutedInstance&) = delete;
  RoutedInstance& operator=(const RoutedInstance&) = delete;
};

struct DrainedLease final {
  mirage::ExpertLeaseSet value;
  CUstream stream;
  bool retired{};

  DrainedLease(mirage::ExpertLeaseSet lease, const CUstream request_stream)
      : value(std::move(lease)), stream(request_stream) {}
  ~DrainedLease() noexcept {
    if (retired) return;
    if (cuStreamSynchronize(stream) != CUDA_SUCCESS) std::terminate();
    try {
      value.release();
    } catch (...) {
      std::terminate();
    }
  }
  void retire() {
    check_cuda(cuStreamSynchronize(stream), "drain full routed stream");
    value.release();
    retired = true;
  }
  DrainedLease(const DrainedLease&) = delete;
  DrainedLease& operator=(const DrainedLease&) = delete;
};

struct TestCase final {
  std::uint32_t tokens{};
  Bytes hidden;
  std::vector<dual::Route> routes;
};

TestCase make_case(const std::uint32_t tokens, const Bytes& hidden_row,
                   const std::array<std::uint32_t,
                                    dual::routes_per_token>& weight_bits) {
  TestCase result{tokens, Bytes(tokens * dual::hidden_bytes), {}};
  result.routes.reserve(static_cast<std::size_t>(tokens) *
                        dual::routes_per_token);
  for (std::size_t token = 0; token < tokens; ++token) {
    std::memcpy(result.hidden.data() + token * dual::hidden_bytes,
                hidden_row.data(), dual::hidden_bytes);
    for (std::size_t slot = 0; slot < dual::routes_per_token; ++slot) {
      result.routes.push_back(
          {static_cast<std::uint32_t>(token * dual::routes_per_token + slot),
           official_experts[(slot + token) % dual::routes_per_token],
           weight_bits[slot]});
    }
  }
  return result;
}

std::vector<dual::Route> owner_routes(const TestCase& test,
                                      const std::uint32_t owner) {
  std::vector<dual::Route> result;
  result.reserve(test.routes.size());
  const auto begin = owner * experts_per_owner;
  const auto end = begin + experts_per_owner;
  for (const auto& route : test.routes) {
    if (route.expert_id >= begin && route.expert_id < end) {
      result.push_back(route);
    }
  }
  return result;
}

std::vector<mirage::ExpertKey> stable_unique_keys(const TestCase& test) {
  std::array<bool, expert_count> seen{};
  std::vector<mirage::ExpertKey> result;
  result.reserve(official_experts.size());
  for (const auto& route : test.routes) {
    if (!seen[route.expert_id]) {
      seen[route.expert_id] = true;
      result.push_back({layer, route.expert_id});
    }
  }
  return result;
}

void validate_contract(const mirage::ExpertPoolRuntimeContractV1& contract) {
  require(contract.kernel_id == "deepseek_v41.fp4_routed_expert.v1" &&
              contract.target_sm == "sm_121" &&
              contract.quantization_id ==
                  "fp4-e2m1-ue8m0-group32-v1" &&
              contract.block_alignment == 4'096 &&
              contract.block_bytes == expert_block_bytes &&
              contract.workspace_bytes_per_token ==
                  workspace_bytes_per_token &&
              contract.workspace_max_tokens == dual::maximum_tokens &&
              contract.supports_routed_launch,
          "activation is not the C16 DeepSeek-V4.1 FP4 Expert package");
}

std::unique_ptr<mirage::PackageRuntime> activate_pool(
    const std::filesystem::path& activation, mirage::KernelRegistry& registry) {
  auto pool = mirage::PackageRuntime::activate(activation, registry);
  require(pool != nullptr, "PackageRuntime activation returned null");
  validate_contract(pool->contract());
  const auto cold = pool->snapshot();
  require(cold.expert_pages >= expert_count &&
              cold.arena_slots >= official_experts.size() &&
              cold.ready_pages == 0 && cold.pinned_pages == 0 &&
              cold.loading_pages == 0 && cold.acquisitions == 0 &&
              cold.faults == 0 && cold.activation_prewarm_reads == 0 &&
              cold.filesystem_reads == 0 && cold.filesystem_bytes == 0,
          "activation must be an unused, non-prewarmed C16 pool with "
          "at least six Arena slots");
  return pool;
}

class NativeControl final {
 public:
  explicit NativeControl(const native::ActivationInput& activation)
      : instance_(activation, package_.value),
        hidden_(dual::maximum_tokens * dual::hidden_bytes),
        ids_(dual::maximum_routes * sizeof(std::int32_t)),
        weights_(dual::maximum_routes * sizeof(float)),
        left_(dual::maximum_tokens * dual::partial_bytes),
        right_(dual::maximum_tokens * dual::partial_bytes),
        workspace_(dual::maximum_tokens * workspace_bytes_per_token) {
    const char* reason{};
    require(instance_.plugin.validate_package(&package_.value, &reason),
            reason == nullptr ? "C16 control Package descriptor was rejected"
                              : reason);
    reason = nullptr;
    require(instance_.plugin.validate_node(instance_.value, &node_.node,
                                           &node_.domain, &reason),
            reason == nullptr ? "C16 control node descriptor was rejected"
                              : reason);
  }

  void validate(mirage::PackageRuntime& pool) const {
    pool.validate_routed_node(node_.node, node_.domain);
  }

  Bytes full(mirage::PackageRuntime& pool, const TestCase& test) {
    const auto keys = stable_unique_keys(test);
    DrainedLease lease(pool.acquire_set(keys), stream_.value);
    const auto experts = lease.value.experts();
    require(experts.size() == keys.size(),
            "full control Lease cardinality differs");

    std::array<mirage::RoutedExpertBindingV1, dual::maximum_routes> bindings{};
    std::array<std::int32_t, dual::maximum_routes> ids{};
    std::array<std::uint32_t, dual::maximum_routes> weights{};
    for (std::size_t index = 0; index < test.routes.size(); ++index) {
      const auto& route = test.routes[index];
      const auto found = std::find_if(
          experts.begin(), experts.end(), [&](const auto& candidate) {
            return candidate.key.layer_id == layer &&
                   candidate.key.expert_id == route.expert_id;
          });
      require(found != experts.end() && found->generation != 0 &&
                  found->device_block != nullptr &&
                  found->block_bytes == expert_block_bytes,
              "full control route has no valid actual Lease");
      bindings[index] = {found->key.layer_id,
                         found->key.expert_id,
                         found->page_index,
                         found->generation,
                         found->device_block,
                         found->block_bytes};
      ids[index] = static_cast<std::int32_t>(route.expert_id);
      weights[index] = route.weight_bits;
    }

    const auto routes = static_cast<std::size_t>(test.tokens) *
                        dual::routes_per_token;
    const auto output_bytes =
        static_cast<std::size_t>(test.tokens) * dual::partial_bytes;
    check_cuda(cuMemcpyHtoD(hidden_.value, test.hidden.data(),
                            test.hidden.size()),
               "upload full-control hidden");
    check_cuda(cuMemcpyHtoD(ids_.value, ids.data(),
                            routes * sizeof(ids.front())),
               "upload full-control Expert IDs");
    check_cuda(cuMemcpyHtoD(weights_.value, weights.data(),
                            routes * sizeof(weights.front())),
               "upload full-control route weights");

    const std::array<const void*, 3> inputs{
        reinterpret_cast<const void*>(hidden_.value),
        reinterpret_cast<const void*>(ids_.value),
        reinterpret_cast<const void*>(weights_.value)};
    const std::array<void*, 1> outputs{
        reinterpret_cast<void*>(left_.value)};
    const mirage::RoutedExpertLaunchV1 launch{
        &node_.node,
        &node_.domain,
        bindings.data(),
        test.routes.size(),
        inputs.data(),
        outputs.data(),
        nullptr,
        nullptr,
        reinterpret_cast<void*>(workspace_.value),
        node_.node.workspace_bytes,
        test.tokens,
        0,
        0,
        reinterpret_cast<void*>(stream_.value)};
    const auto status = instance_.plugin.launch(instance_.value, &launch);
    require(status ==
                static_cast<std::int32_t>(mirage::KernelStatusV1::success),
            "original full routed launch failed");
    lease.retire();

    Bytes result(output_bytes);
    check_cuda(cuMemcpyDtoH(result.data(), left_.value, result.size()),
               "download full-control result");
    require(pool.snapshot().pinned_pages == 0,
            "full-control Leases remained pinned after drain");
    return result;
  }

  Bytes add(const std::span<const std::byte> rank0,
            const std::span<const std::byte> rank1,
            const std::uint32_t tokens) {
    const auto bytes = static_cast<std::size_t>(tokens) * dual::partial_bytes;
    require(rank0.size() == bytes && rank1.size() == bytes,
            "Owner partial extent differs before exact add");
    check_cuda(cuMemcpyHtoD(left_.value, rank0.data(), bytes),
               "upload owner0 partial");
    check_cuda(cuMemcpyHtoD(right_.value, rank1.data(), bytes),
               "upload owner1 partial");
    require_success(native::add_routed_owner_partial(
                        instance_.value,
                        {reinterpret_cast<const void*>(right_.value),
                         reinterpret_cast<void*>(left_.value), tokens,
                         reinterpret_cast<void*>(stream_.value)}),
                    "add OwnerExecutor partials");
    check_cuda(cuStreamSynchronize(stream_.value),
               "finish OwnerExecutor exact add");
    Bytes result(bytes);
    check_cuda(cuMemcpyDtoH(result.data(), left_.value, result.size()),
               "download combined OwnerExecutor partial");
    return result;
  }

 private:
  PackageDescriptor package_;
  NodeDescriptor node_;
  RoutedInstance instance_;
  DeviceBuffer hidden_;
  DeviceBuffer ids_;
  DeviceBuffer weights_;
  DeviceBuffer left_;
  DeviceBuffer right_;
  DeviceBuffer workspace_;
  Stream stream_;
};

std::size_t validate_evidence(
    const dual::OwnerExecutionEvidence& evidence,
    const dual::OwnerMetrics& metrics, const TestCase& test,
    const std::span<const dual::Route> routes, const std::uint32_t owner) {
  require(evidence.layer == layer && evidence.tokens == test.tokens &&
              evidence.owner == owner && evidence.count == routes.size() &&
              evidence.metrics == metrics && evidence.launched &&
              evidence.completed && evidence.retired,
          "OwnerExecutor completion evidence differs");
  std::array<bool, expert_count> seen{};
  std::size_t unique{};
  for (std::size_t index = 0; index < routes.size(); ++index) {
    const auto& observed = evidence.leases[index];
    require(observed.route == routes[index] && observed.layer == layer &&
                observed.generation != 0 && observed.device_block != 0 &&
                observed.block_bytes == expert_block_bytes,
            "OwnerExecutor route/Lease evidence differs");
    if (!seen[routes[index].expert_id]) {
      seen[routes[index].expert_id] = true;
      ++unique;
    }
    for (std::size_t prior = 0; prior < index; ++prior) {
      const auto& earlier = evidence.leases[prior];
      if (earlier.route.expert_id == observed.route.expert_id) {
        require(earlier.page == observed.page &&
                    earlier.generation == observed.generation &&
                    earlier.device_block == observed.device_block &&
                    earlier.block_bytes == observed.block_bytes,
                "repeated Expert did not reuse one stable Lease");
      } else {
        require(earlier.page != observed.page &&
                    earlier.device_block != observed.device_block,
                "distinct Owner Experts alias a Lease");
      }
    }
  }
  require(metrics.filesystem_reads + metrics.hit_experts == unique &&
              metrics.filesystem_bytes ==
                  metrics.filesystem_reads * expert_block_bytes,
          "OwnerExecutor stable-unique I/O metrics differ");
  if (test.tokens > 1 && !routes.empty()) {
    require(unique < routes.size(),
            "generated control did not repeat an Expert across tokens");
  }
  return unique;
}

void expect_fail_closed(dual::OwnerExecutor& executor,
                        const std::uint32_t request_layer,
                        const std::uint32_t request_owner,
                        const TestCase& test,
                        const std::span<const dual::Route> routes,
                        const std::atomic_bool& cancelled,
                        const std::string_view label) {
  Bytes partial(dual::partial_bytes, std::byte{0xa5});
  const auto before = partial;
  bool rejected{};
  try {
    static_cast<void>(executor.execute(request_layer, 1, request_owner, routes,
                                       test.hidden, partial, cancelled));
  } catch (const std::exception&) {
    rejected = true;
  }
  require(rejected, std::string(label) + " was accepted");
  compare(partial, before, std::string(label) + " published a partial");
  const auto& evidence = executor.last_execution();
  require(!evidence.launched && !evidence.completed && !evidence.retired,
          std::string(label) + " reached native submission");
}

struct OwnerOutputs final {
  std::vector<Bytes> partials;
  std::array<std::byte, 16> uuid{};
};

OwnerOutputs run_owner(dual::OwnerExecutor& executor,
                       const std::uint32_t owner,
                       const std::span<const TestCase> tests,
                       mirage::PackageRuntime* const observed_pool) {
  validate_contract(executor.contract());
  OwnerOutputs result;
  result.uuid = executor.device_uuid();
  result.partials.reserve(tests.size());
  const std::atomic_bool running{false};

  for (std::size_t index = 0; index < tests.size(); ++index) {
    const auto& test = tests[index];
    const auto routes = owner_routes(test, owner);
    Bytes partial(static_cast<std::size_t>(test.tokens) * dual::partial_bytes,
                  std::byte{0x5a});
    const auto metrics = executor.execute(layer, test.tokens, owner, routes,
                                          test.hidden, partial, running);
    const auto unique = validate_evidence(executor.last_execution(), metrics,
                                          test, routes, owner);
    require(index == 0 ||
                (metrics.filesystem_reads == 0 &&
                 metrics.filesystem_bytes == 0 &&
                 metrics.hit_experts == unique),
            "warm generated Owner execution performed a new read");
    if (observed_pool != nullptr) {
      const auto snapshot = observed_pool->snapshot();
      require(snapshot.pinned_pages == 0 && snapshot.loading_pages == 0,
              "OwnerExecutor returned with a live Lease");
    }
    result.partials.push_back(std::move(partial));

    if (index == 0) {
      const auto before =
          observed_pool == nullptr ? mirage::RuntimeSnapshot{}
                                   : observed_pool->snapshot();
      Bytes replay(static_cast<std::size_t>(test.tokens) * dual::partial_bytes,
                   std::byte{0xc3});
      const auto warm = executor.execute(layer, test.tokens, owner, routes,
                                         test.hidden, replay, running);
      validate_evidence(executor.last_execution(), warm, test, routes, owner);
      require(warm.filesystem_reads == 0 && warm.filesystem_bytes == 0 &&
                  warm.hit_experts == unique,
              "warm Owner replay performed a new read");
      compare(replay, result.partials.back(),
              "warm Owner replay changed its partial");
      if (observed_pool != nullptr) {
        const auto after = observed_pool->snapshot();
        require(after.filesystem_reads == before.filesystem_reads &&
                    after.filesystem_bytes == before.filesystem_bytes &&
                    after.faults == before.faults &&
                    after.pinned_pages == 0 && after.loading_pages == 0,
                "warm adopted replay changed PackageRuntime read state");
      }
    }
  }

  const auto& test = tests.front();
  const auto routes = owner_routes(test, owner);
  const auto before_empty =
      observed_pool == nullptr ? mirage::RuntimeSnapshot{}
                               : observed_pool->snapshot();
  const std::vector<dual::Route> empty_routes;
  Bytes empty(dual::partial_bytes, std::byte{0xef});
  const auto empty_metrics = executor.execute(
      layer, 1, owner, empty_routes, test.hidden, empty, running);
  require(validate_evidence(executor.last_execution(), empty_metrics, test,
                            empty_routes, owner) == 0 &&
              empty_metrics.filesystem_reads == 0 &&
              empty_metrics.filesystem_bytes == 0 &&
              empty_metrics.hit_experts == 0,
          "zero-route Owner execution metrics differ");
  compare(empty, Bytes(dual::partial_bytes),
          "zero-route Owner execution was not all zero");
  if (observed_pool != nullptr) {
    const auto after_empty = observed_pool->snapshot();
    require(after_empty.acquisitions == before_empty.acquisitions &&
                after_empty.faults == before_empty.faults &&
                after_empty.filesystem_reads == before_empty.filesystem_reads &&
                after_empty.filesystem_bytes == before_empty.filesystem_bytes &&
                after_empty.ready_pages == before_empty.ready_pages &&
                after_empty.pinned_pages == 0 &&
                after_empty.loading_pages == 0,
            "zero-route Owner execution acquired an Expert");
  }

  const auto before_failures =
      observed_pool == nullptr ? mirage::RuntimeSnapshot{}
                               : observed_pool->snapshot();
  expect_fail_closed(executor, layer, owner ^ 1U, test, routes, running,
                     "wrong-owner request");
  expect_fail_closed(executor, layer + 1, owner, test, routes, running,
                     "wrong-layer request");
  const std::atomic_bool cancelled{true};
  expect_fail_closed(executor, layer, owner, test, routes, cancelled,
                     "cancelled request");
  if (observed_pool != nullptr) {
    const auto after_failures = observed_pool->snapshot();
    require(after_failures.acquisitions == before_failures.acquisitions &&
                after_failures.faults == before_failures.faults &&
                after_failures.filesystem_reads ==
                    before_failures.filesystem_reads &&
                after_failures.filesystem_bytes ==
                    before_failures.filesystem_bytes &&
                after_failures.pinned_pages == 0 &&
                after_failures.loading_pages == 0,
            "rejected Owner request touched PackageRuntime demand state");
  }

  return result;
}

}  // namespace

int main(int argc, char** argv) try {
  require(argc == 3,
          "usage: mirage_deepseek_v41_owner_executor_harness "
          "C16_EXPERT_ACTIVATION NATIVE_LAYER0_ORACLE_DIR");
  const std::filesystem::path activation(argv[1]);
  const std::filesystem::path oracle(argv[2]);

  const auto hidden_row =
      read_exact(oracle / "input_bf16.bin", dual::hidden_bytes);
  const auto weight_bytes = read_exact(
      oracle / "route_weights_fp32.bin",
      dual::routes_per_token * sizeof(std::uint32_t));
  const auto encoded_ids = read_exact(
      oracle / "route_ids_i64.bin",
      dual::routes_per_token * sizeof(std::int64_t));
  const auto expected_rank0 =
      read_exact(oracle / "routed_rank0_fp32.bin", dual::partial_bytes);
  const auto expected_rank1 =
      read_exact(oracle / "routed_rank1_fp32.bin", dual::partial_bytes);
  const auto expected_output =
      read_exact(oracle / "routed_output_fp32.bin", dual::partial_bytes);

  std::array<std::int64_t, dual::routes_per_token> oracle_ids{};
  std::memcpy(oracle_ids.data(), encoded_ids.data(), encoded_ids.size());
  for (std::size_t index = 0; index < oracle_ids.size(); ++index) {
    require(oracle_ids[index] ==
                static_cast<std::int64_t>(official_experts[index]),
            "oracle does not contain the admitted official layer0 Top-6");
  }
  std::array<std::uint32_t, dual::routes_per_token> weight_bits{};
  std::memcpy(weight_bits.data(), weight_bytes.data(), weight_bytes.size());
  const std::array<TestCase, 3> tests{
      make_case(1, hidden_row, weight_bits),
      make_case(2, hidden_row, weight_bits),
      make_case(16, hidden_row, weight_bits)};

  const auto context = std::make_shared<Context>();
  const std::shared_ptr<const native::ActivationInput> activation_input =
      std::make_shared<const native::ActivationInput>(
          native::ActivationInput{context->value, context});
  mirage::KernelRegistry registry;
  registry.register_routed_expert_plugin(native::routed_plugin(),
                                         activation_input);
  NativeControl control(*activation_input);

  std::vector<Bytes> full;
  full.reserve(tests.size());
  {
    auto pool = activate_pool(activation, registry);
    control.validate(*pool);
    for (const auto& test : tests) full.push_back(control.full(*pool, test));
  }
  compare(full.front(), expected_output, "C1 original full routed oracle");

  constexpr std::array<std::uint32_t, 1> layers{layer};
  OwnerOutputs owner0;
  {
    auto pool = activate_pool(activation, registry);
    auto* const observed_pool = pool.get();
    dual::OwnerExecutor executor(std::move(pool), layers, 0);
    owner0 = run_owner(executor, 0, tests, observed_pool);
  }
  compare(owner0.partials.front(), expected_rank0,
          "C1 adopted owner0 oracle partial");

  OwnerOutputs owner1;
  {
    dual::OwnerExecutor executor(activation, layers, 1);
    owner1 = run_owner(executor, 1, tests, nullptr);
  }
  require(owner0.uuid == owner1.uuid,
          "adopted and standalone OwnerExecutors used different devices");
  compare(owner1.partials.front(), expected_rank1,
          "C1 standalone owner1 oracle partial");

  for (std::size_t index = 0; index < tests.size(); ++index) {
    const auto combined = control.add(owner0.partials[index],
                                      owner1.partials[index],
                                      tests[index].tokens);
    compare(combined, full[index],
            "C" + std::to_string(tests[index].tokens) +
                " OwnerExecutor vs original full routed launch");
    if (index == 0) {
      compare(combined, expected_output, "C1 combined routed oracle");
    }
  }

  std::cout << "DeepSeek-V4.1 OwnerExecutor GB10 gate passed: "
               "adopted=pass standalone=pass C1_oracle=pass "
               "C2_control=pass C16_control=pass warm_no_read=pass "
               "R0_no_acquire=pass stable_unique=pass fail_closed=pass\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "DeepSeek-V4.1 OwnerExecutor gate: " << error.what() << '\n';
  return 1;
}
