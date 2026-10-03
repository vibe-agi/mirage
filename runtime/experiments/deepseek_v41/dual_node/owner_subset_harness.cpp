// Independent GB10 gate for the DeepSeek-V4.1 static-owner routed seam.
#include "cuda_execution_platform.hpp"
#include "cuda_runtime_api.hpp"
#include "model_package_loader.hpp"
#include "package_runtime_adapter.hpp"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace model = mirage::model_runtime_candidate;
namespace gpu = mirage::model_runtime_candidate::cuda;
namespace native = mirage::backends::deepseek_v41_ffn;

namespace {

using Bytes = std::vector<std::byte>;

constexpr std::size_t hidden_elements = 5'120;
constexpr std::size_t top_k = 6;
constexpr std::size_t maximum_tokens = 16;
constexpr std::size_t maximum_routes = maximum_tokens * top_k;
constexpr std::size_t hidden_bytes = hidden_elements * sizeof(std::uint16_t);
constexpr std::size_t ids_bytes = top_k * sizeof(std::int32_t);
constexpr std::size_t weights_bytes = top_k * sizeof(float);
constexpr std::size_t partial_bytes = hidden_elements * sizeof(float);
constexpr std::size_t block_bytes = 18'800'640;
constexpr std::size_t workspace_bytes_per_token = 52'480;

void require(const bool value, const std::string_view reason) {
  if (!value) throw std::runtime_error(std::string(reason));
}

void check_cuda(const CUresult result, const std::string_view operation) {
  if (result != CUDA_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed with CUDA status " +
                             std::to_string(static_cast<int>(result)));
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
  require(bytes == 0 || static_cast<bool>(stream.read(
                            reinterpret_cast<char*>(result.data()),
                            static_cast<std::streamsize>(bytes))),
          "short read from " + path.string());
  return result;
}

struct Context final {
  CUdevice device{};
  CUcontext context{};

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
            "owner-subset acceptance requires NVIDIA GB10 sm_121");
    check_cuda(cuDevicePrimaryCtxRetain(&context, device),
               "cuDevicePrimaryCtxRetain");
    if (cuCtxPushCurrent(context) != CUDA_SUCCESS) {
      static_cast<void>(cuDevicePrimaryCtxRelease(device));
      context = nullptr;
      throw std::runtime_error("cuCtxPushCurrent failed");
    }
  }

  ~Context() noexcept {
    if (context == nullptr) return;
    CUcontext current{};
    if (cuCtxSynchronize() != CUDA_SUCCESS ||
        cuCtxPopCurrent(&current) != CUDA_SUCCESS || current != context ||
        cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) {
      std::terminate();
    }
  }

  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
};

struct DeviceRegion final {
  gpu::CudaExecutionPlatform& platform;
  model::MemoryRegion region;

  DeviceRegion(gpu::CudaExecutionPlatform& owner, const std::size_t bytes,
               const std::size_t alignment)
      : platform(owner),
        region(platform.allocate(model::MemoryKind::device, bytes, alignment)) {}

  ~DeviceRegion() noexcept { platform.release(region); }
  DeviceRegion(const DeviceRegion&) = delete;
  DeviceRegion& operator=(const DeviceRegion&) = delete;

  [[nodiscard]] CUdeviceptr pointer() const noexcept {
    return reinterpret_cast<CUdeviceptr>(region.device);
  }
};

struct Stream final {
  gpu::CudaExecutionPlatform& platform;
  model::StreamHandle handle;

  explicit Stream(gpu::CudaExecutionPlatform& owner)
      : platform(owner), handle(platform.create_stream()) {}
  ~Stream() noexcept { platform.destroy_stream(handle); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;

  [[nodiscard]] CUstream cuda() const noexcept {
    return reinterpret_cast<CUstream>(handle);
  }
  [[nodiscard]] void* opaque() const noexcept {
    return reinterpret_cast<void*>(handle);
  }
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
  mirage::PackageKernelDescriptor value;

  explicit PackageDescriptor(const std::size_t capacity)
      : value{"deepseek_v41.fp4_routed_expert.v1",
              "sm_121",
              "fp4-e2m1-ue8m0-group32-v1",
              block_bytes,
              workspace_bytes_per_token,
              views.data(),
              views.size(),
              4'096,
              capacity} {}
};

mirage::RuntimeTensorDescriptorV1 matrix_tensor(
    const char* id, const std::size_t bytes, const mirage::ScalarType dtype,
    const std::int64_t rows, const std::int64_t columns) {
  return {id, bytes, dtype, 2, {rows, columns, 0, 0},
          {columns, 1, 0, 0}};
}

struct NodeDescriptor final {
  std::array<mirage::RuntimeTensorDescriptorV1, 3> inputs;
  std::array<mirage::RuntimeTensorDescriptorV1, 1> outputs;
  mirage::ResidentNodeDescriptorV1 node;
  mirage::RoutedDomainDescriptorV1 domain{0, 0, 384, top_k};

  explicit NodeDescriptor(const std::size_t capacity)
      : inputs{
            matrix_tensor("activation.ffn_input", capacity * hidden_bytes,
                          mirage::ScalarType::bf16,
                          static_cast<std::int64_t>(capacity), hidden_elements),
            matrix_tensor("output.route_ids",
                          capacity * top_k * sizeof(std::int32_t),
                          mirage::ScalarType::int32,
                          static_cast<std::int64_t>(capacity), top_k),
            matrix_tensor("activation.route_weights", capacity * weights_bytes,
                          mirage::ScalarType::fp32,
                          static_cast<std::int64_t>(capacity), top_k),
        },
        outputs{matrix_tensor("activation.routed", capacity * partial_bytes,
                              mirage::ScalarType::fp32,
                              static_cast<std::int64_t>(capacity),
                              hidden_elements)},
        node{"layer.0.experts",
             "deepseek_v41.fp4_routed_expert.v1",
             "sm_121",
             capacity * workspace_bytes_per_token,
             256,
             inputs.data(),
             inputs.size(),
             outputs.data(),
             outputs.size(),
             nullptr,
             0,
             nullptr,
             0} {}
};

struct RoutedInstance final {
  const mirage::RoutedExpertKernelPluginV1& plugin;
  void* value{};

  RoutedInstance(const mirage::RoutedExpertKernelPluginV1& owner,
                 const native::ActivationInput& activation,
                 const mirage::PackageKernelDescriptor& package)
      : plugin(owner) {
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

  DrainedLease(mirage::ExpertLeaseSet acquired, CUstream request_stream)
      : value(std::move(acquired)), stream(request_stream) {}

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
    check_cuda(cuStreamSynchronize(stream), "drain owner-subset stream");
    value.release();
    retired = true;
  }

  DrainedLease(const DrainedLease&) = delete;
  DrainedLease& operator=(const DrainedLease&) = delete;
};

struct OwnerRoutes final {
  std::array<mirage::RoutedExpertBindingV1, maximum_routes> bindings{};
  std::array<std::uint32_t, maximum_routes> ordinals{};
  std::array<std::uint32_t, maximum_routes> expert_ids{};
  std::size_t count{};
};

void require_success(const mirage::KernelStatusV1 status,
                     const std::string_view operation) {
  if (status != mirage::KernelStatusV1::success) {
    throw std::runtime_error(std::string(operation) + " returned status " +
                             std::to_string(static_cast<int>(status)));
  }
}

void compare_device(const CUdeviceptr device, const Bytes& expected,
                    Bytes& observed, const std::string_view label) {
  require(observed.size() == expected.size(), "comparison buffer size differs");
  check_cuda(cuMemcpyDtoH(observed.data(), device, observed.size()),
             "download routed result");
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

bool same_resources(const gpu::CudaExecutionPlatformSnapshot& left,
                    const gpu::CudaExecutionPlatformSnapshot& right) noexcept {
  return left.active_device_allocations == right.active_device_allocations &&
         left.active_host_allocations == right.active_host_allocations &&
         left.active_device_bytes == right.active_device_bytes &&
         left.active_host_bytes == right.active_host_bytes &&
         left.active_streams == right.active_streams &&
         left.active_events == right.active_events &&
         left.active_graphs == right.active_graphs;
}

void validate_contract(const mirage::ExpertPoolRuntimeContractV1& contract) {
  require(contract.kernel_id == "deepseek_v41.fp4_routed_expert.v1" &&
              contract.target_sm == "sm_121" &&
              contract.quantization_id == "fp4-e2m1-ue8m0-group32-v1" &&
              contract.block_alignment == 4'096 &&
              contract.block_bytes == block_bytes &&
              contract.workspace_bytes_per_token == workspace_bytes_per_token &&
              (contract.workspace_max_tokens == 1 ||
               contract.workspace_max_tokens == 2 ||
               contract.workspace_max_tokens == 16) &&
              contract.supports_routed_launch,
          "activated Expert pool contract differs from DeepSeek-V4.1 FP4");
}

Bytes repeat_row(const Bytes& row, const std::size_t tokens) {
  Bytes result(row.size() * tokens);
  for (std::size_t token = 0; token < tokens; ++token) {
    std::copy(row.begin(), row.end(), result.begin() + token * row.size());
  }
  return result;
}

struct GeneratedCase final {
  const char* label;
  std::array<std::int32_t, top_k> experts;
};

constexpr std::array<GeneratedCase, 3> generated_cases{{
    {"mixed", {93, 80, 66, 202, 315, 137}},
    {"owner0-only", {93, 80, 66, 137, 0, 1}},
    {"owner1-only", {202, 315, 192, 193, 194, 195}},
}};

void run_generated_capacity(
    mirage::PackageRuntime& pool,
    const mirage::RoutedExpertKernelPluginV1& plugin,
    const native::ActivationInput& activation,
    gpu::CudaExecutionPlatform& platform, const std::size_t tokens,
    const Bytes& hidden_row, const Bytes& weights_row) {
  require(tokens == 2 || tokens == 16,
          "generated owner-subset capacity must be C2 or C16");
  const PackageDescriptor package(tokens);
  const NodeDescriptor descriptor(tokens);
  const char* reason{};
  require(plugin.validate_package(&package.value, &reason),
          reason == nullptr ? "generated routed Package descriptor was rejected"
                            : reason);
  RoutedInstance instance(plugin, activation, package.value);
  reason = nullptr;
  require(plugin.validate_node(instance.value, &descriptor.node,
                               &descriptor.domain, &reason),
          reason == nullptr ? "generated routed node descriptor was rejected"
                            : reason);

  const auto batch_hidden = repeat_row(hidden_row, tokens);
  const auto batch_weights = repeat_row(weights_row, tokens);
  const Bytes zero_partial(tokens * partial_bytes);
  Bytes full_reference(tokens * partial_bytes);
  Bytes observed(tokens * partial_bytes);
  std::array<std::int32_t, maximum_routes> expert_ids{};
  std::array<mirage::RoutedExpertBindingV1, maximum_routes> full_bindings{};

  DeviceRegion device_hidden(platform, batch_hidden.size(), 16);
  DeviceRegion device_ids(platform, tokens * ids_bytes, 16);
  DeviceRegion device_weights(platform, batch_weights.size(), 16);
  DeviceRegion full_output(platform, tokens * partial_bytes, 16);
  DeviceRegion rank0(platform, tokens * partial_bytes, 16);
  DeviceRegion rank1(platform, tokens * partial_bytes, 16);
  DeviceRegion workspace(platform, descriptor.node.workspace_bytes, 256);
  Stream stream(platform);
  check_cuda(cuMemcpyHtoD(device_hidden.pointer(), batch_hidden.data(),
                          batch_hidden.size()),
             "upload generated hidden batch");
  check_cuda(cuMemcpyHtoD(device_weights.pointer(), batch_weights.data(),
                          batch_weights.size()),
             "upload generated route-weight batch");

  for (const auto& test : generated_cases) {
    const auto label = "C" + std::to_string(tokens) + " " + test.label;
    std::array<mirage::ExpertKey, top_k> demand{};
    for (std::size_t index = 0; index < top_k; ++index) {
      demand[index] = {0, static_cast<std::uint32_t>(test.experts[index])};
    }
    DrainedLease lease(pool.acquire_set(demand), stream.cuda());
    const auto leased = lease.value.experts();
    require(leased.size() == top_k,
            "generated case did not acquire six real Expert Leases");

    OwnerRoutes owners[2];
    for (std::size_t token = 0; token < tokens; ++token) {
      for (std::size_t slot = 0; slot < top_k; ++slot) {
        const auto ordinal = token * top_k + slot;
        const auto expert_id = test.experts[(slot + token) % top_k];
        expert_ids[ordinal] = expert_id;
        const auto found = std::find_if(
            leased.begin(), leased.end(), [expert_id](const auto& entry) {
              return entry.key.layer_id == 0 &&
                     entry.key.expert_id ==
                         static_cast<std::uint32_t>(expert_id);
            });
        require(found != leased.end() && found->generation != 0 &&
                    found->device_block != nullptr &&
                    found->block_bytes == block_bytes,
                "generated route has no valid generation-bearing Lease");
        const mirage::RoutedExpertBindingV1 binding{
            found->key.layer_id, found->key.expert_id, found->page_index,
            found->generation, found->device_block, found->block_bytes};
        full_bindings[ordinal] = binding;
        auto& owner = owners[found->key.expert_id < 192 ? 0 : 1];
        owner.bindings[owner.count] = binding;
        owner.ordinals[owner.count] = static_cast<std::uint32_t>(ordinal);
        owner.expert_ids[owner.count] = found->key.expert_id;
        ++owner.count;
      }
    }
    require(owners[0].count + owners[1].count == tokens * top_k,
            "generated owner partition lost routes");
    if (std::string_view(test.label) == "owner0-only") {
      require(owners[0].count == tokens * top_k && owners[1].count == 0,
              "owner0-only case crossed the owner boundary");
    } else if (std::string_view(test.label) == "owner1-only") {
      require(owners[0].count == 0 && owners[1].count == tokens * top_k,
              "owner1-only case crossed the owner boundary");
    } else {
      require(owners[0].count == tokens * 4 && owners[1].count == tokens * 2,
              "mixed case owner partition differs");
    }
    check_cuda(cuMemcpyHtoD(device_ids.pointer(), expert_ids.data(),
                            tokens * ids_bytes),
               "upload generated route IDs");

    const std::array<const void*, 3> inputs{
        reinterpret_cast<const void*>(device_hidden.pointer()),
        reinterpret_cast<const void*>(device_ids.pointer()),
        reinterpret_cast<const void*>(device_weights.pointer())};
    const std::array<void*, 1> outputs{
        reinterpret_cast<void*>(full_output.pointer())};
    const mirage::RoutedExpertLaunchV1 full_launch{
        &descriptor.node,
        &descriptor.domain,
        full_bindings.data(),
        tokens * top_k,
        inputs.data(),
        outputs.data(),
        nullptr,
        nullptr,
        reinterpret_cast<void*>(workspace.pointer()),
        descriptor.node.workspace_bytes,
        tokens,
        0,
        0,
        stream.opaque()};
    const auto launch_owner = [&](const std::uint32_t owner,
                                  const OwnerRoutes& routes,
                                  const CUdeviceptr partial) {
      require_success(native::launch_routed_owner_subset(
                          instance.value,
                          {&descriptor.node,
                           &descriptor.domain,
                           routes.count == 0 ? nullptr : routes.bindings.data(),
                           routes.count == 0 ? nullptr : routes.ordinals.data(),
                           routes.count == 0 ? nullptr
                                             : routes.expert_ids.data(),
                           routes.count,
                           tokens,
                           owner,
                           reinterpret_cast<const void*>(device_hidden.pointer()),
                           reinterpret_cast<const void*>(device_weights.pointer()),
                           reinterpret_cast<void*>(partial),
                           reinterpret_cast<void*>(workspace.pointer()),
                           descriptor.node.workspace_bytes,
                           stream.opaque()}),
                      owner == 0 ? "launch generated owner0 subset"
                                 : "launch generated owner1 subset");
    };

    const auto resources_before_launch = platform.snapshot();
    const auto full_status = plugin.launch(instance.value, &full_launch);
    require(full_status ==
                static_cast<std::int32_t>(mirage::KernelStatusV1::success),
            "generated full routed launch failed");
    launch_owner(0, owners[0], rank0.pointer());
    launch_owner(1, owners[1], rank1.pointer());
    check_cuda(cuStreamSynchronize(stream.cuda()),
               "finish generated full/subset launches");
    if (owners[0].count == 0) {
      compare_device(rank0.pointer(), zero_partial, observed,
                     "generated empty owner0 partial");
    }
    if (owners[1].count == 0) {
      compare_device(rank1.pointer(), zero_partial, observed,
                     "generated empty owner1 partial");
    }
    require_success(native::add_routed_owner_partial(
                        instance.value,
                        {reinterpret_cast<const void*>(rank1.pointer()),
                         reinterpret_cast<void*>(rank0.pointer()), tokens,
                         stream.opaque()}),
                    "add generated owner partials");
    check_cuda(cuStreamSynchronize(stream.cuda()),
               "finish generated exact add");
    check_cuda(cuMemcpyDtoH(full_reference.data(), full_output.pointer(),
                            full_reference.size()),
               "download generated full reference");
    compare_device(rank0.pointer(), full_reference, observed, label);
    require(same_resources(resources_before_launch, platform.snapshot()),
            "generated launch changed preallocated Runtime resources");

    lease.retire();
    require(pool.snapshot().pinned_pages == 0,
            "generated Expert Leases remained pinned after stream drain");
  }
}

}  // namespace

int main(int argc, char** argv) try {
  require(argc == 3,
          "usage: mirage_deepseek_v41_owner_subset_harness "
          "ACTIVATION NATIVE_LAYER0_ORACLE_DIR");
  const std::filesystem::path activation(argv[1]);
  const std::filesystem::path oracle(argv[2]);

  const auto hidden = read_exact(oracle / "input_bf16.bin", hidden_bytes);
  const auto weights =
      read_exact(oracle / "route_weights_fp32.bin", weights_bytes);
  const auto expected_rank0 =
      read_exact(oracle / "routed_rank0_fp32.bin", partial_bytes);
  const auto expected_rank1 =
      read_exact(oracle / "routed_rank1_fp32.bin", partial_bytes);
  const auto expected_output =
      read_exact(oracle / "routed_output_fp32.bin", partial_bytes);
  const auto encoded_ids =
      read_exact(oracle / "route_ids_i64.bin", top_k * sizeof(std::int64_t));
  std::array<std::int64_t, top_k> oracle_ids{};
  std::memcpy(oracle_ids.data(), encoded_ids.data(), encoded_ids.size());
  constexpr std::array<std::int64_t, top_k> official_ids{
      93, 80, 66, 202, 315, 137};
  require(oracle_ids == official_ids,
          "oracle does not contain the admitted official layer0 Top-6");
  const Bytes zero_partial(partial_bytes);
  Bytes observed(partial_bytes);

  const auto context = std::make_shared<Context>();
  const auto platform = std::make_shared<gpu::CudaExecutionPlatform>(
      gpu::make_cuda_runtime_api());
  auto mutable_activation = std::make_shared<native::ActivationInput>();
  mutable_activation->expected_context = context->context;
  mutable_activation->context_owner = context;
  const std::shared_ptr<const native::ActivationInput> activation_input =
      mutable_activation;

  mirage::KernelRegistry registry;
  registry.register_resident_plugin(native::resident_plugin(), activation_input);
  registry.register_routed_expert_plugin(native::routed_plugin(),
                                         activation_input);
  mirage::PackageRuntime* pool{};
  const model::ExpertStoreFactory factory{
      0,
      [&](std::unique_ptr<mirage::PackageRuntime> admitted,
          const model::PlanSpec& plan, const std::size_t pool_index) {
        require(pool_index == 0 && pool == nullptr && plan.max_sessions == 1,
                "layer0 activation must expose one single-session Expert pool");
        pool = admitted.get();
        return std::make_shared<model::PackageRuntimeExpertStore>(
            std::move(admitted), plan.max_sessions);
      }};
  auto runtime = model::activate_model_package(activation, registry, platform,
                                               &factory);
  require(pool != nullptr, "layer0 PackageRuntime was not activated");

  const auto contract = pool->contract();
  validate_contract(contract);
  require(contract.workspace_max_tokens == 1,
          "owner-subset harness requires the admitted layer0 C1 Package; "
          "C2/C16 are private Plugin controls only");
  const auto cold = pool->snapshot();
  require(cold.expert_pages == 384 && cold.arena_slots >= top_k &&
              cold.ready_pages == 0 && cold.pinned_pages == 0 &&
              cold.loading_pages == 0,
          "layer0 PackageRuntime cold state differs");

  const PackageDescriptor package(contract.workspace_max_tokens);
  const NodeDescriptor descriptor(contract.workspace_max_tokens);
  const auto& plugin = native::routed_plugin();
  const char* reason{};
  require(plugin.validate_package(&package.value, &reason),
          reason == nullptr ? "private routed Package descriptor was rejected"
                            : reason);
  pool->validate_routed_node(descriptor.node, descriptor.domain);
  RoutedInstance instance(plugin, *activation_input, package.value);
  reason = nullptr;
  require(plugin.validate_node(instance.value, &descriptor.node,
                               &descriptor.domain, &reason),
          reason == nullptr ? "private routed node descriptor was rejected"
                            : reason);

  {
    DeviceRegion device_hidden(*platform, hidden_bytes, 16);
    DeviceRegion device_weights(*platform, weights_bytes, 16);
    DeviceRegion rank0(*platform, partial_bytes, 16);
    DeviceRegion rank1(*platform, partial_bytes, 16);
    DeviceRegion rank0_control(*platform, partial_bytes, 16);
    DeviceRegion empty_rank1(*platform, partial_bytes, 16);
    DeviceRegion workspace(*platform, descriptor.node.workspace_bytes, 256);
    Stream stream(*platform);

    check_cuda(cuMemcpyHtoD(device_hidden.pointer(), hidden.data(), hidden.size()),
               "upload oracle hidden input");
    check_cuda(cuMemcpyHtoD(device_weights.pointer(), weights.data(),
                            weights.size()),
               "upload oracle route weights");

    std::array<mirage::ExpertKey, top_k> demand{};
    for (std::size_t ordinal = 0; ordinal < top_k; ++ordinal) {
      demand[ordinal] = {0, static_cast<std::uint32_t>(oracle_ids[ordinal])};
    }
    DrainedLease lease(pool->acquire_set(demand), stream.cuda());
    const auto leased = lease.value.experts();
    require(leased.size() == top_k,
            "PackageRuntime did not return the six official Expert Leases");

    OwnerRoutes owners[2];
    for (std::size_t ordinal = 0; ordinal < top_k; ++ordinal) {
      const auto expert_id = static_cast<std::uint32_t>(oracle_ids[ordinal]);
      const auto found = std::find_if(
          leased.begin(), leased.end(), [expert_id](const auto& entry) {
            return entry.key.layer_id == 0 && entry.key.expert_id == expert_id;
          });
      require(found != leased.end() && found->generation != 0 &&
                  found->device_block != nullptr &&
                  found->block_bytes == block_bytes,
              "official route has no valid generation-bearing Lease");
      auto& owner = owners[expert_id < 192 ? 0 : 1];
      owner.bindings[owner.count] = {
          found->key.layer_id, found->key.expert_id, found->page_index,
          found->generation, found->device_block, found->block_bytes};
      owner.ordinals[owner.count] = static_cast<std::uint32_t>(ordinal);
      owner.expert_ids[owner.count] = found->key.expert_id;
      ++owner.count;
    }
    require(owners[0].count == 4 && owners[1].count == 2,
            "official Top-6 owner partition differs");
    const auto acquired = pool->snapshot();
    const auto io = lease.value.metrics();
    require(acquired.pinned_pages == top_k && acquired.ready_pages == top_k &&
                acquired.faults == cold.faults + top_k &&
                io.filesystem_reads > 0 && io.filesystem_reads <= top_k &&
                io.useful_bytes == io.filesystem_reads * block_bytes,
            "six-Lease PackageRuntime I/O evidence differs");

    const auto launch_owner = [&](const std::uint32_t owner,
                                  const OwnerRoutes& routes,
                                  const CUdeviceptr partial) {
      require_success(native::launch_routed_owner_subset(
                          instance.value,
                          {&descriptor.node,
                           &descriptor.domain,
                           routes.bindings.data(),
                           routes.ordinals.data(),
                           routes.expert_ids.data(),
                           routes.count,
                           1,
                           owner,
                           reinterpret_cast<const void*>(device_hidden.pointer()),
                           reinterpret_cast<const void*>(device_weights.pointer()),
                           reinterpret_cast<void*>(partial),
                           reinterpret_cast<void*>(workspace.pointer()),
                           descriptor.node.workspace_bytes,
                           stream.opaque()}),
                      owner == 0 ? "launch owner0 subset"
                                 : "launch owner1 subset");
    };
    const auto add = [&](const CUdeviceptr right, const CUdeviceptr left) {
      require_success(native::add_routed_owner_partial(
                          instance.value,
                          {reinterpret_cast<const void*>(right),
                           reinterpret_cast<void*>(left), 1, stream.opaque()}),
                      "add routed owner partial");
    };

    const auto resources_before_launch = platform->snapshot();
    auto swapped = owners[0];
    std::swap(swapped.bindings[0], swapped.bindings[1]);
    require(native::launch_routed_owner_subset(
                instance.value,
                {&descriptor.node,
                 &descriptor.domain,
                 swapped.bindings.data(),
                 swapped.ordinals.data(),
                 swapped.expert_ids.data(),
                 swapped.count,
                 1,
                 0,
                 reinterpret_cast<const void*>(device_hidden.pointer()),
                 reinterpret_cast<const void*>(device_weights.pointer()),
                 reinterpret_cast<void*>(rank0.pointer()),
                 reinterpret_cast<void*>(workspace.pointer()),
                 descriptor.node.workspace_bytes,
                 stream.opaque()}) == mirage::KernelStatusV1::invalid_launch,
            "valid Leases bound to the wrong router ordinals were accepted");
    launch_owner(0, owners[0], rank0.pointer());
    launch_owner(1, owners[1], rank1.pointer());
    check_cuda(cuStreamSynchronize(stream.cuda()), "finish owner subsets");
    compare_device(rank0.pointer(), expected_rank0, observed, "owner0 partial");
    compare_device(rank1.pointer(), expected_rank1, observed, "owner1 partial");

    add(rank1.pointer(), rank0.pointer());
    check_cuda(cuStreamSynchronize(stream.cuda()), "finish exact owner add");
    compare_device(rank0.pointer(), expected_output, observed,
                   "combined routed output");

    check_cuda(cuMemcpyHtoD(rank0_control.pointer(), expected_rank0.data(),
                            expected_rank0.size()),
               "restore owner0 control partial");
    require_success(native::launch_routed_owner_subset(
                        instance.value,
                        {&descriptor.node,
                         &descriptor.domain,
                         nullptr,
                         nullptr,
                         nullptr,
                         0,
                         1,
                         1,
                         reinterpret_cast<const void*>(device_hidden.pointer()),
                         reinterpret_cast<const void*>(device_weights.pointer()),
                         reinterpret_cast<void*>(empty_rank1.pointer()),
                         reinterpret_cast<void*>(workspace.pointer()),
                         descriptor.node.workspace_bytes,
                         stream.opaque()}),
                    "launch empty owner1 subset");
    add(empty_rank1.pointer(), rank0_control.pointer());
    check_cuda(cuStreamSynchronize(stream.cuda()),
               "finish empty-owner exact add");
    compare_device(empty_rank1.pointer(), zero_partial, observed,
                   "empty owner1 partial");
    compare_device(rank0_control.pointer(), expected_rank0, observed,
                   "owner0 plus empty owner1");
    require(same_resources(resources_before_launch, platform->snapshot()),
            "owner subset/add changed preallocated Runtime resources");

    lease.retire();
    require(pool->snapshot().pinned_pages == 0,
            "Expert Leases remained pinned after stream drain");
  }

  // These private descriptors exercise already-supported Plugin capacities;
  // they neither mutate nor restate the admitted C1 PackageRuntime contract.
  run_generated_capacity(*pool, plugin, *activation_input, *platform, 2, hidden,
                         weights);
  run_generated_capacity(*pool, plugin, *activation_input, *platform, 16,
                         hidden, weights);

  runtime.reset();
  const auto retired = platform->snapshot();
  require(retired.active_device_allocations == 0 &&
              retired.active_host_allocations == 0 &&
              retired.active_streams == 0 && retired.active_events == 0 &&
              retired.active_graphs == 0,
          "CUDA ExecutionPlatform resources did not retire");
  std::cout << "DeepSeek-V4.1 owner subsets and exact add are GB10 bit-exact; "
               "C1_oracle=pass C2_full=pass C16_full=pass "
               "mixed_and_empty_owners=pass\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "DeepSeek-V4.1 owner-subset gate: " << error.what() << '\n';
  return 1;
}
