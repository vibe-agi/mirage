#include "owner_executor.hpp"

#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/nvfp4_plugin.hpp"
#include "target_contract.hpp"
#include "expert_binding.hpp"

#include <cuda.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace mirage::experiments::deepseek_v41::dual_node {
namespace {
namespace native = mirage::backends::deepseek_v41_ffn;
using Clock = std::chrono::steady_clock;

constexpr std::size_t layer_count = 40;
constexpr std::size_t expert_count = 384;
constexpr std::size_t experts_per_owner = expert_count / 2;
  constexpr std::size_t workspace_bytes_per_token = 52'480;
constexpr std::size_t weight_row_bytes = routes_per_token * sizeof(std::uint32_t);
constexpr std::size_t hidden_capacity_bytes = maximum_tokens * hidden_bytes;
constexpr std::size_t weights_capacity_bytes = maximum_tokens * weight_row_bytes;
constexpr std::size_t partial_capacity_bytes = maximum_tokens * partial_bytes;
constexpr std::size_t weights_offset = hidden_capacity_bytes;
constexpr std::size_t partial_offset = weights_offset + weights_capacity_bytes;
constexpr std::size_t staging_bytes = partial_offset + partial_capacity_bytes;
constexpr char kernel_id[] = "deepseek_v41.fp4_routed_expert.v1";
constexpr char target_sm[] = "sm_121";
constexpr char quantization_id[] = "fp4-e2m1-ue8m0-group32-v1";
constexpr std::size_t no_index = std::numeric_limits<std::size_t>::max();
static_assert(sizeof(float) == sizeof(std::uint32_t));
static_assert(hidden_bytes == 5'120 * sizeof(std::uint16_t));
static_assert(partial_bytes == 5'120 * sizeof(float));

constexpr TensorViewDescriptor views[]{
    {"w1_weight_fp4", 0, 5'898'240, ScalarType::nvfp4_packed, 2,
     {2'304, 5'120, 0, 0}, {5'120, 1, 0, 0}},
    {"w1_scale_e8m0", 5'898'240, 368'640, ScalarType::uint8, 2,
     {2'304, 160, 0, 0}, {160, 1, 0, 0}},
    {"w2_weight_fp4", 6'266'880, 5'898'240, ScalarType::nvfp4_packed, 2,
     {5'120, 2'304, 0, 0}, {2'304, 1, 0, 0}},
    {"w2_scale_e8m0", 12'165'120, 368'640, ScalarType::uint8, 2,
     {5'120, 72, 0, 0}, {72, 1, 0, 0}},
    {"w3_weight_fp4", 12'533'760, 5'898'240, ScalarType::nvfp4_packed, 2,
     {2'304, 5'120, 0, 0}, {5'120, 1, 0, 0}},
    {"w3_scale_e8m0", 18'432'000, 368'640, ScalarType::uint8, 2,
     {2'304, 160, 0, 0}, {160, 1, 0, 0}},
};

void require(const bool condition, const char* reason) {
  if (!condition) throw std::runtime_error(reason);
}

void check(const CUresult status, const char* operation) {
  if (status != CUDA_SUCCESS) {
    throw RuntimeError(RuntimeErrorCode::kernel_launch_failure, operation);
  }
}

bool valid_range(const void* pointer, const std::size_t bytes) noexcept {
  if (bytes == 0) return true;
  const auto address = reinterpret_cast<std::uintptr_t>(pointer);
  return address != 0 &&
         address <= std::numeric_limits<std::uintptr_t>::max() - bytes;
}

bool supported_capacity(const std::size_t tokens) noexcept {
  return tokens == 1 || tokens == 2 || tokens == maximum_tokens;
}

bool idle(const RuntimeSnapshot& snapshot) noexcept {
  return snapshot.pinned_pages == 0 && snapshot.loading_pages == 0;
}

std::uint64_t elapsed(const Clock::time_point begin,
                      const Clock::time_point end) noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin)
          .count());
}

void check_cancelled(const std::atomic_bool& cancelled) {
  if (cancelled.load(std::memory_order_acquire)) {
    throw std::system_error(std::make_error_code(std::errc::operation_canceled),
                            "DeepSeek Owner execution cancelled");
  }
}

struct PrimaryContext final {
  CUdevice device{};
  CUcontext value{};

  PrimaryContext() {
    check(cuInit(0), "DeepSeek Owner cuInit failed");
    check(cuDeviceGet(&device, 0), "DeepSeek Owner device query failed");
    check(cuDevicePrimaryCtxRetain(&value, device),
          "DeepSeek Owner primary context retain failed");
  }
  ~PrimaryContext() {
    if (cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
  }
  PrimaryContext(const PrimaryContext&) = delete;
  PrimaryContext& operator=(const PrimaryContext&) = delete;
};

struct CurrentContext final {
  CUcontext expected;

  explicit CurrentContext(CUcontext context) : expected(context) {
    check(cuCtxPushCurrent(context), "DeepSeek Owner context push failed");
  }
  ~CurrentContext() {
    CUcontext popped{};
    if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != expected) {
      std::terminate();
    }
  }
  CurrentContext(const CurrentContext&) = delete;
  CurrentContext& operator=(const CurrentContext&) = delete;
};

struct SerializedCall final {
  std::atomic_flag& busy;

  explicit SerializedCall(std::atomic_flag& flag) : busy(flag) {
    require(!busy.test_and_set(std::memory_order_acquire),
            "Concurrent DeepSeek Owner execution rejected");
  }
  ~SerializedCall() { busy.clear(std::memory_order_release); }
  SerializedCall(const SerializedCall&) = delete;
  SerializedCall& operator=(const SerializedCall&) = delete;
};

struct RequestLease final {
  PackageRuntime& runtime;
  CUstream stream;
  OwnerExecutionEvidence& evidence;
  ExpertLeaseSet value;
  bool retired{};

  RequestLease(PackageRuntime& pool, CUstream request_stream,
               OwnerExecutionEvidence& actual)
      : runtime(pool), stream(request_stream), evidence(actual) {}

  void retire() noexcept {
    if (retired) return;
    if (cuStreamSynchronize(stream) != CUDA_SUCCESS) std::terminate();
    try {
      value.release();
      if (!idle(runtime.snapshot())) std::terminate();
    } catch (...) {
      std::terminate();
    }
    retired = true;
    evidence.retired = true;
  }
  ~RequestLease() { retire(); }
  RequestLease(const RequestLease&) = delete;
  RequestLease& operator=(const RequestLease&) = delete;
};

RuntimeTensorDescriptorV1 matrix_tensor(
    const char* id, const std::size_t bytes, const ScalarType type,
    const std::int64_t rows, const std::int64_t columns) {
  return {id, bytes, type, 2, {rows, columns, 0, 0},
          {columns, 1, 0, 0}};
}

struct Descriptor final {
  std::string operation;
  std::array<RuntimeTensorDescriptorV1, 3> inputs;
  RuntimeTensorDescriptorV1 output;
  ResidentNodeDescriptorV1 node;
  RoutedDomainDescriptorV1 domain;

  Descriptor(const std::uint32_t layer, const std::size_t capacity,
             const std::size_t workspace_bytes, const char* kid,
             const char* sm)
      : operation("deepseek.owner.layer." + std::to_string(layer)),
        inputs{
            matrix_tensor("owner.hidden", capacity * hidden_bytes,
                          ScalarType::bf16,
                          static_cast<std::int64_t>(capacity), 5'120),
            matrix_tensor("owner.route_ids",
                          capacity * routes_per_token * sizeof(std::int32_t),
                          ScalarType::int32,
                          static_cast<std::int64_t>(capacity),
                          routes_per_token),
            matrix_tensor("owner.route_weights",
                          capacity * routes_per_token * sizeof(float),
                          ScalarType::fp32,
                          static_cast<std::int64_t>(capacity),
                          routes_per_token),
        },
        output(matrix_tensor("owner.partial", capacity * partial_bytes,
                             ScalarType::fp32,
                             static_cast<std::int64_t>(capacity), 5'120)),
        node{operation.c_str(), kid, sm, workspace_bytes, 256,
             inputs.data(), inputs.size(), &output, 1, nullptr, 0, nullptr, 0},
        domain{layer, 0, expert_count, routes_per_token} {}
};

}  // namespace

struct OwnerExecutor::Impl final {
  std::shared_ptr<PrimaryContext> context;
  KernelRegistry registry;
  std::shared_ptr<const native::ActivationInput> activation_input;
  std::unique_ptr<PackageRuntime> runtime;
  void* primitives{};
  std::vector<std::unique_ptr<Descriptor>> descriptors;
  std::array<std::byte, 16> uuid{};
  std::uint32_t owner_index{};
  std::size_t capacity{}, workspace_bytes{}, block_bytes{}, arena_slots{}, page_count{};
  CUdeviceptr hidden_device{}, weights_device{}, partial_device{}, workspace{};
  void* staging{};
  CUstream stream{};
  std::atomic_flag busy = ATOMIC_FLAG_INIT;
  std::atomic_bool stopped{false};
  OwnerExecutionEvidence evidence{};
  bool native_nvfp4{};

  // Constructor-owned bounded request scratch. Repeated Experts across rows
  // point back to one stable-unique acquired Lease.
  std::array<ExpertKey, maximum_routes> keys{};
  std::array<std::size_t, expert_count> key_index{};
  std::array<RoutedExpertBindingV1, expert_count> unique_bindings{};
  std::array<RoutedExpertBindingV1, maximum_routes> bindings{};
  std::array<std::uint32_t, maximum_routes> ordinals{};
  std::array<std::uint32_t, maximum_routes> expected_expert_ids{};

  void check_running() const {
    if (stopped.load(std::memory_order_acquire)) {
      throw RuntimeError(RuntimeErrorCode::shutting_down,
                         "DeepSeek Owner has shut down");
    }
  }

  void initialize(const std::filesystem::path* activation,
                  std::unique_ptr<PackageRuntime> admitted_pool,
                  const std::span<const std::uint32_t> layers,
                  const std::uint32_t owner) {
    require((activation != nullptr) != (admitted_pool != nullptr),
            "DeepSeek Owner requires exactly one PackageRuntime source");
    require(owner < 2 && !layers.empty() && layers.size() <= layer_count &&
                valid_range(layers.data(), layers.size_bytes()),
            "DeepSeek Owner placement or layer set differs");
    for (std::size_t index = 0; index < layers.size(); ++index) {
      const auto prior = layers.first(index);
      require(layers[index] < layer_count &&
                  std::find(prior.begin(), prior.end(), layers[index]) ==
                      prior.end(),
              "DeepSeek Owner has a duplicate or unauthorized layer");
    }
    owner_index = owner;

    CUcontext admitted_context{};
    if (admitted_pool) {
      check(cuCtxGetCurrent(&admitted_context),
            "DeepSeek admitted context query failed");
    }
    context = std::make_shared<PrimaryContext>();
    CurrentContext current(context->value);
    if (admitted_pool) {
      require(admitted_context != nullptr && admitted_context == context->value,
              "DeepSeek adopted Pool context differs");
    }

    activation_input = std::make_shared<const native::ActivationInput>(
        native::ActivationInput{context->value, context});
    runtime = std::move(admitted_pool);
    if (activation != nullptr) {
      registry.register_routed_expert_plugin(native::routed_plugin(), activation_input);
      registry.register_routed_expert_plugin(native::nvfp4_routed_plugin(), activation_input);
      runtime = PackageRuntime::activate(*activation, registry);
    }
    require(runtime != nullptr, "DeepSeek Owner PackageRuntime is absent");

    CUuuid actual_uuid{};
    static_assert(sizeof(actual_uuid.bytes) == sizeof(uuid));
    check(cuDeviceGetUuid(&actual_uuid, context->device),
          "DeepSeek Owner UUID query failed");
    std::memcpy(uuid.data(), actual_uuid.bytes, uuid.size());

    const auto contract = runtime->contract();
    const auto& target = require_v41_target(contract.kernel_id == kernel_id
                                                ? "deepseek-ai/DeepSeek-V4.1-Flash"
                                                : "nvidia/DeepSeek-V4.1-Flash-NVFP4",
                                            contract.kernel_id == kernel_id
                                                ? "dba1be0a40aa45a94ad051997016db3960a90277"
                                                : "3431dde3247c13b5957f682b1e3c6fcae2566079",
                                            contract.kernel_id, contract.quantization_id);
    native_nvfp4 = target.backend == native::V41ExpertBackend::nvfp4_v1;
    require(contract.target_sm == target_sm && contract.block_alignment == 4'096 &&
                (target.backend == native::V41ExpertBackend::nvfp4_v1
                     ? contract.block_bytes >= 19'906'584 &&
                           contract.workspace_bytes_per_token == 11'149'568
                     : contract.block_bytes == expert_block_bytes &&
                           contract.workspace_bytes_per_token == workspace_bytes_per_token) &&
                supported_capacity(contract.workspace_max_tokens) &&
                contract.supports_routed_launch,
            "DeepSeek Owner routed Pool contract differs");
    capacity = contract.workspace_max_tokens;
    block_bytes = contract.block_bytes;
    workspace_bytes = capacity * contract.workspace_bytes_per_token;

    const auto initial = runtime->snapshot();
    require(initial.expert_pages != 0 && initial.arena_slots != 0 &&
                idle(initial) && initial.activation_prewarm_reads == 0 &&
                initial.acquisitions == 0 && initial.ready_pages == 0 &&
                initial.filesystem_reads == 0,
            "DeepSeek Owner requires an unused, non-prewarmed Pool");
    arena_slots = initial.arena_slots;
    page_count = initial.expert_pages;

    PackageKernelDescriptor package{};
    Nvfp4KernelLayout nv_layout{contract.block_bytes, contract.workspace_bytes_per_token,
                                contract.block_alignment, capacity, {0, 6'635'528, 13'271'056},
                                {5'898'240, 5'898'240, 5'898'240},
                                {737'280, 737'280, 737'280}};
    if (target.backend == native::V41ExpertBackend::nvfp4_v1)
      package = nvfp4_package_descriptor(nv_layout);
    else
      package = {kernel_id, target_sm, quantization_id,
                 static_cast<std::size_t>(expert_block_bytes), workspace_bytes_per_token,
                 views, std::size(views), 4'096, capacity};
    const char* reason{};
    const auto& selected = target.backend == native::V41ExpertBackend::nvfp4_v1
                               ? native::nvfp4_routed_plugin()
                               : native::routed_plugin();
    primitives = selected.create(activation_input.get(), &package, &reason);
    require(primitives != nullptr,
            reason == nullptr ? "DeepSeek Owner native activation failed"
                              : reason);

    descriptors.reserve(layers.size());
    for (const auto layer : layers) {
      auto descriptor =
          std::make_unique<Descriptor>(layer, capacity, workspace_bytes,
                                       native_nvfp4 ? "deepseek_v41.nvfp4_routed_expert.v1"
                                                    : kernel_id,
                                       target_sm);
      runtime->validate_routed_node(descriptor->node, descriptor->domain);
      reason = nullptr;
      require(selected.validate_node(
                  primitives, &descriptor->node, &descriptor->domain, &reason),
              reason == nullptr ? "DeepSeek Owner native node rejected"
                                : reason);
      descriptors.push_back(std::move(descriptor));
    }

    check(cuMemAlloc(&hidden_device, capacity * hidden_bytes),
          "DeepSeek Owner hidden allocation failed");
    check(cuMemAlloc(&weights_device, capacity * weight_row_bytes),
          "DeepSeek Owner weights allocation failed");
    check(cuMemAlloc(&partial_device, capacity * partial_bytes),
          "DeepSeek Owner partial allocation failed");
    check(cuMemAlloc(&workspace, workspace_bytes),
          "DeepSeek Owner workspace allocation failed");
    check(cuMemHostAlloc(&staging, staging_bytes, 0),
          "DeepSeek Owner staging allocation failed");
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING),
          "DeepSeek Owner stream creation failed");
  }

  ~Impl() {
    if (!context) return;
    if (busy.test_and_set(std::memory_order_acquire)) std::terminate();
    CurrentContext current(context->value);
    if (stream != nullptr && cuStreamSynchronize(stream) != CUDA_SUCCESS) {
      std::terminate();
    }
    runtime.reset();
    if (primitives != nullptr)
      (native_nvfp4 ? native::nvfp4_routed_plugin() : native::routed_plugin()).destroy(primitives);
    if (stream != nullptr && cuStreamDestroy(stream) != CUDA_SUCCESS) {
      std::terminate();
    }
    for (const auto address :
         {workspace, partial_device, weights_device, hidden_device}) {
      if (address != 0 && cuMemFree(address) != CUDA_SUCCESS) std::terminate();
    }
    if (staging != nullptr && cuMemFreeHost(staging) != CUDA_SUCCESS) {
      std::terminate();
    }
  }

  OwnerMetrics execute(const std::uint32_t layer, const std::uint32_t tokens,
                       const std::uint32_t owner,
                       const std::span<const Route> routes,
                       const std::span<const std::byte> hidden,
                       const std::span<std::byte> partial,
                       const std::atomic_bool& cancelled) {
    SerializedCall serialized(busy);
    evidence = {};
    evidence.layer = layer;
    evidence.tokens = tokens;
    evidence.owner = owner;
    check_running();

    require(owner == owner_index && owner < 2,
            "DeepSeek request targets another immutable Owner");
    require(supported_capacity(tokens) && tokens <= capacity &&
                routes.size() <=
                    static_cast<std::size_t>(tokens) * routes_per_token &&
                valid_range(routes.data(), routes.size_bytes()),
            "DeepSeek Owner route capacity differs");
    require(hidden.size() == static_cast<std::size_t>(tokens) * hidden_bytes &&
                partial.size() ==
                    static_cast<std::size_t>(tokens) * partial_bytes &&
                valid_range(hidden.data(), hidden.size()) &&
                valid_range(partial.data(), partial.size()),
            "DeepSeek Owner hidden or partial extent differs");

    const auto descriptor = std::find_if(
        descriptors.begin(), descriptors.end(), [layer](const auto& candidate) {
          return candidate->domain.layer_id == layer;
        });
    require(descriptor != descriptors.end(),
            "Unauthorized DeepSeek Owner layer");

    key_index.fill(no_index);
    std::array<std::uint8_t, expert_count> last_token{};
    std::size_t key_count{};
    const auto owner_begin = owner_index * experts_per_owner;
    const auto owner_end = owner_begin + experts_per_owner;
    for (std::size_t index = 0; index < routes.size(); ++index) {
      const auto& route = routes[index];
      require(route.ordinal < tokens * routes_per_token &&
                  (index == 0 || route.ordinal > routes[index - 1].ordinal) &&
                  route.expert_id >= owner_begin &&
                  route.expert_id < owner_end,
              "DeepSeek Owner route identity/order differs");
      const auto token = static_cast<std::uint8_t>(
          route.ordinal / routes_per_token + 1);
      require(last_token[route.expert_id] != token,
              "DeepSeek Owner row repeats an Expert");
      last_token[route.expert_id] = token;
      if (key_index[route.expert_id] == no_index) {
        key_index[route.expert_id] = key_count;
        keys[key_count++] = {layer, route.expert_id};
      }
      ordinals[index] = route.ordinal;
      expected_expert_ids[index] = route.expert_id;
    }
    if (key_count > arena_slots) {
      throw RuntimeError(RuntimeErrorCode::resource_exhausted,
                         "DeepSeek stable-unique Demand exceeds Owner Arena");
    }

    check_cancelled(cancelled);
    CurrentContext current(context->value);
    require(idle(runtime->snapshot()),
            "DeepSeek Owner has an outstanding Lease");
    RequestLease lease(*runtime, stream, evidence);

    auto* const host_hidden = static_cast<std::byte*>(staging);
    auto* const host_weights = host_hidden + weights_offset;
    auto* const host_partial = host_hidden + partial_offset;
    const auto actual_weights_bytes =
        static_cast<std::size_t>(tokens) * weight_row_bytes;
    if (!routes.empty()) {
      std::memcpy(host_hidden, hidden.data(), hidden.size());
      std::memset(host_weights, 0, actual_weights_bytes);
      for (const auto& route : routes) {
        std::memcpy(host_weights + route.ordinal * sizeof(route.weight_bits),
                    &route.weight_bits, sizeof(route.weight_bits));
      }
      check(cuMemcpyHtoDAsync(hidden_device, host_hidden, hidden.size(), stream),
            "DeepSeek Owner hidden upload failed");
      check(cuMemcpyHtoDAsync(weights_device, host_weights,
                              actual_weights_bytes, stream),
            "DeepSeek Owner weight-bit upload failed");
    }
    check_running();
    check_cancelled(cancelled);

    const auto acquire_begin = Clock::now();
    // Correctness baseline: one complete stable-unique Lease Set, followed by
    // exactly one subset launch. No progressive ready callback submits work.
    if (key_count != 0) {
      lease.value = runtime->acquire_set(std::span(keys).first(key_count));
    }
    const auto acquired = Clock::now();
    const auto demand_metrics = lease.value.metrics();
    require(demand_metrics.filesystem_reads <= key_count &&
                demand_metrics.useful_bytes ==
                    demand_metrics.filesystem_reads * block_bytes,
            "DeepSeek stable-unique I/O accounting differs");
    evidence.metrics = {
        demand_metrics.filesystem_reads,
        demand_metrics.useful_bytes,
        key_count - demand_metrics.filesystem_reads,
        elapsed(acquire_begin, acquired),
        0,
    };

    const auto entries = lease.value.experts();
    require(entries.size() == key_count,
            "DeepSeek actual Lease cardinality differs");
    std::array<bool, expert_count> received{};
    for (std::size_t index = 0; index < entries.size(); ++index) {
      const auto& entry = entries[index];
      require(entry.key.layer_id == layer &&
                  entry.key.expert_id < expert_count &&
                  key_index[entry.key.expert_id] != no_index &&
                  !received[entry.key.expert_id] && entry.generation != 0 &&
                  entry.page_index < page_count &&
                  entry.block_bytes == block_bytes &&
                  valid_range(entry.device_block, entry.block_bytes) &&
                  reinterpret_cast<std::uintptr_t>(entry.device_block) %
                          4'096 ==
                      0,
              "DeepSeek Owner received an invalid or unexpected Lease");
      const auto address =
          reinterpret_cast<std::uintptr_t>(entry.device_block);
      for (std::size_t prior = 0; prior < index; ++prior) {
        const auto other =
            reinterpret_cast<std::uintptr_t>(entries[prior].device_block);
        require(entry.page_index != entries[prior].page_index &&
          !(address < other + block_bytes &&
                      other < address + block_bytes),
                "DeepSeek distinct Experts alias an actual Lease");
      }
      received[entry.key.expert_id] = true;
      unique_bindings[entry.key.expert_id] = {
          layer, entry.key.expert_id, entry.page_index, entry.generation,
          entry.device_block, entry.block_bytes};
    }

    for (std::size_t index = 0; index < routes.size(); ++index) {
      const auto& route = routes[index];
      require(received[route.expert_id],
              "DeepSeek acquisition omitted a demanded Expert");
      const auto& binding = unique_bindings[route.expert_id];
      require(binding.layer_id == layer &&
                  binding.expert_id == route.expert_id,
              "DeepSeek route ordinal and actual Lease identity differ");
      bindings[index] = binding;
      evidence.leases[index] = {
          route,
          layer,
          static_cast<std::uint64_t>(binding.page_index),
          binding.expected_generation,
          static_cast<std::uint64_t>(
              reinterpret_cast<std::uintptr_t>(binding.device_block)),
          static_cast<std::uint64_t>(binding.block_bytes),
      };
    }
    evidence.count = routes.size();

    check_running();
    check_cancelled(cancelled);
    evidence.launched = true;
    const auto status = native_nvfp4
                            ? native::launch_nvfp4_owner_subset(primitives, native::RoutedOwnerSubsetLaunch{
        &(*descriptor)->node, &(*descriptor)->domain, bindings.data(), ordinals.data(),
        expected_expert_ids.data(), routes.size(), tokens, owner,
        reinterpret_cast<const void*>(hidden_device), reinterpret_cast<const void*>(weights_device),
        reinterpret_cast<void*>(partial_device), reinterpret_cast<void*>(workspace),
        workspace_bytes, stream})
                            : native::launch_routed_owner_subset(primitives,
        {&(*descriptor)->node,
         &(*descriptor)->domain,
         routes.empty() ? nullptr : bindings.data(),
         routes.empty() ? nullptr : ordinals.data(),
         routes.empty() ? nullptr : expected_expert_ids.data(),
         routes.size(),
         tokens,
         owner,
         reinterpret_cast<const void*>(hidden_device),
         reinterpret_cast<const void*>(weights_device),
         reinterpret_cast<void*>(partial_device),
         reinterpret_cast<void*>(workspace),
         workspace_bytes,
         stream});
    if (status != KernelStatusV1::success) {
      throw RuntimeError(RuntimeErrorCode::kernel_launch_failure,
                         "DeepSeek Owner subset enqueue failed");
    }
    check_cancelled(cancelled);
    check(cuMemcpyDtoHAsync(host_partial, partial_device, partial.size(), stream),
          "DeepSeek Owner partial readback failed");
    lease.retire();
    const auto completed = Clock::now();
    evidence.completed = true;
    evidence.metrics.compute_readback_ns = elapsed(acquired, completed);

    check_running();
    check_cancelled(cancelled);
    std::memcpy(partial.data(), host_partial, partial.size());
    return evidence.metrics;
  }
};

OwnerExecutor::OwnerExecutor(std::unique_ptr<PackageRuntime> admitted_pool,
                             const std::span<const std::uint32_t> layers,
                             const std::uint32_t owner)
    : impl_(std::make_unique<Impl>()) {
  impl_->initialize(nullptr, std::move(admitted_pool), layers, owner);
}

OwnerExecutor::OwnerExecutor(const std::filesystem::path& activation,
                             const std::span<const std::uint32_t> layers,
                             const std::uint32_t owner)
    : impl_(std::make_unique<Impl>()) {
  impl_->initialize(&activation, nullptr, layers, owner);
}

OwnerExecutor::~OwnerExecutor() = default;

OwnerMetrics OwnerExecutor::execute(
    const std::uint32_t layer, const std::uint32_t tokens,
    const std::uint32_t owner, const std::span<const Route> routes,
    const std::span<const std::byte> hidden,
    const std::span<std::byte> partial,
    const std::atomic_bool& cancelled) {
  return impl_->execute(layer, tokens, owner, routes, hidden, partial,
                        cancelled);
}

const OwnerExecutionEvidence& OwnerExecutor::last_execution() const noexcept {
  return impl_->evidence;
}

ExpertPoolRuntimeContractV1 OwnerExecutor::contract() const noexcept {
  return impl_->runtime->contract();
}

std::array<std::byte, 16> OwnerExecutor::device_uuid() const noexcept {
  return impl_->uuid;
}

void OwnerExecutor::validate_routed_node(
    const ResidentNodeDescriptorV1& node,
    const RoutedDomainDescriptorV1& domain) const {
  SerializedCall serialized(impl_->busy);
  impl_->check_running();
  require(std::any_of(impl_->descriptors.begin(), impl_->descriptors.end(),
                      [&](const auto& descriptor) {
                        return descriptor->domain.layer_id == domain.layer_id;
                      }),
          "Unauthorized DeepSeek Owner Plan layer");
  CurrentContext current(impl_->context->value);
  impl_->runtime->validate_routed_node(node, domain);
}

void OwnerExecutor::shutdown() noexcept {
  impl_->stopped.store(true, std::memory_order_release);
  impl_->runtime->shutdown();
}

}  // namespace mirage::experiments::deepseek_v41::dual_node
