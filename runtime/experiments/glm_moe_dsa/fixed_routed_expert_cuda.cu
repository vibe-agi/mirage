#include "fixed_routed_expert_cuda.hpp"

#include "reference_routed_backend.cuh"
#include "sha256.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mirage::experiments::glm_moe_dsa {
namespace {

using plugins::glm_moe_dsa::decode_workspace_bytes;
using plugins::glm_moe_dsa::expert_block_alignment;
using plugins::glm_moe_dsa::expert_block_bytes;
using plugins::glm_moe_dsa::hidden_size;

[[noreturn]] void cuda_failure(const char* operation,
                               const cudaError_t status) {
  throw std::runtime_error(std::string(operation) + ": " +
                           cudaGetErrorString(status));
}

void check_cuda(const cudaError_t status, const char* operation) {
  if (status != cudaSuccess) cuda_failure(operation, status);
}

class DeviceAllocation final {
 public:
  explicit DeviceAllocation(const std::size_t bytes) {
    if (bytes == 0) throw std::runtime_error("zero-byte CUDA allocation");
    check_cuda(cudaMalloc(&pointer_, bytes), "cudaMalloc");
  }

  ~DeviceAllocation() {
    if (pointer_ != nullptr) static_cast<void>(cudaFree(pointer_));
  }

  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;

  [[nodiscard]] void* get() const noexcept { return pointer_; }

 private:
  void* pointer_{nullptr};
};

class CudaStream final {
 public:
  CudaStream() { check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                            "cudaStreamCreateWithFlags"); }
  ~CudaStream() {
    if (stream_ != nullptr) static_cast<void>(cudaStreamDestroy(stream_));
  }
  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;
  [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

 private:
  cudaStream_t stream_{nullptr};
};

class CudaEvent final {
 public:
  CudaEvent() { check_cuda(cudaEventCreate(&event_), "cudaEventCreate"); }
  ~CudaEvent() {
    if (event_ != nullptr) static_cast<void>(cudaEventDestroy(event_));
  }
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;
  [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

 private:
  cudaEvent_t event_{nullptr};
};

class PluginActivation final {
 public:
  PluginActivation(const RoutedExpertKernelPluginV1& plugin,
                   const PackageKernelDescriptor& package)
      : plugin_(plugin) {
    const char* reason = nullptr;
    if (!plugin_.validate_package(&package, &reason)) {
      throw std::runtime_error(reason == nullptr
                                   ? "routed Plugin rejected Package"
                                   : reason);
    }
    opaque_ = plugin_.create(nullptr, &package, &reason);
    if (opaque_ == nullptr) {
      throw std::runtime_error(reason == nullptr
                                   ? "routed Plugin activation failed"
                                   : reason);
    }
  }

  ~PluginActivation() {
    if (opaque_ != nullptr) plugin_.destroy(opaque_);
  }

  PluginActivation(const PluginActivation&) = delete;
  PluginActivation& operator=(const PluginActivation&) = delete;

  [[nodiscard]] void* get() const noexcept { return opaque_; }

 private:
  RoutedExpertKernelPluginV1 plugin_;
  void* opaque_{nullptr};
};

std::string sha256(const std::span<const std::byte> bytes) {
  return detail::sha256_hex(bytes);
}

std::vector<std::byte> read_block(std::ifstream& stream,
                                  const SelectedRouteBlock& source) {
  std::vector<std::byte> result(source.block_bytes);
  stream.clear();
  stream.seekg(static_cast<std::streamoff>(source.pack_offset), std::ios::beg);
  if (!stream) throw std::runtime_error("cannot seek to selected Expert Block");
  stream.read(reinterpret_cast<char*>(result.data()),
              static_cast<std::streamsize>(result.size()));
  if (stream.gcount() != static_cast<std::streamsize>(result.size())) {
    throw std::runtime_error("short read for selected Expert Block");
  }
  if (sha256(result) != source.block_sha256) {
    throw std::runtime_error("selected Expert Block SHA-256 differs");
  }
  return result;
}

std::byte* aligned_arena_base(void* allocation) {
  const auto raw = reinterpret_cast<std::uintptr_t>(allocation);
  const auto aligned =
      (raw + expert_block_alignment - 1U) & ~(expert_block_alignment - 1U);
  return reinterpret_cast<std::byte*>(aligned);
}

const SelectedRouteBlock& source_for_unique_index(
    const PackageSelection& selection, const std::size_t unique_index) {
  for (const auto& route : selection.routes) {
    if (route.unique_block_index == unique_index) return route;
  }
  throw std::runtime_error("route mapping omits a declared unique Block");
}

}  // namespace

CudaExecutionResult run_fixed_routed_expert_cuda(
    const PackageSelection& selection, const FixedInputPayload& input) {
  if (selection.distinct_block_count == 0 ||
      selection.distinct_block_count > fixed_route_count) {
    throw std::runtime_error("invalid fixed Expert Block cardinality");
  }
  if (selection.distinct_block_count >
      (std::numeric_limits<std::size_t>::max() -
       (expert_block_alignment - 1U)) /
          expert_block_bytes) {
    throw std::runtime_error("Expert Arena allocation overflows size_t");
  }

  int device = 0;
  check_cuda(cudaGetDevice(&device), "cudaGetDevice");
  cudaDeviceProp properties{};
  check_cuda(cudaGetDeviceProperties(&properties, device),
             "cudaGetDeviceProperties");
  if (properties.major != 12 || properties.minor != 1) {
    throw std::runtime_error("fixed routed Expert harness requires SM121/GB10");
  }

  const FixedDescriptorBundle descriptors(selection.layer_id);
  const auto plugin = mirage::experiments::glm_moe_dsa_native::
      reference_routed_expert_plugin_v1();
  if (plugin.abi_version != kernel_plugin_abi_v1 || plugin.plugin_id == nullptr ||
      plugin.validate_package == nullptr || plugin.create == nullptr ||
      plugin.destroy == nullptr || plugin.validate_node == nullptr ||
      plugin.launch == nullptr) {
    throw std::runtime_error("reference routed Plugin function table is invalid");
  }

  // Every CUDA allocation, stream, event and Package read happens before the
  // formal Plugin launch below. The extra bytes make each direct Block base
  // 4-KiB aligned even though cudaMalloc only promises a smaller alignment.
  const auto arena_bytes =
      selection.distinct_block_count * expert_block_bytes +
      expert_block_alignment - 1U;
  DeviceAllocation arena(arena_bytes);
  DeviceAllocation hidden(input.hidden_bf16.size() * sizeof(std::uint16_t));
  DeviceAllocation route_ids(input.route_ids.size() * sizeof(std::int32_t));
  DeviceAllocation route_weights(input.route_weights.size() * sizeof(float));
  DeviceAllocation output(hidden_size * sizeof(std::uint16_t));
  DeviceAllocation workspace(decode_workspace_bytes);
  CudaStream stream;
  CudaEvent started;
  CudaEvent finished;

  auto* const arena_base = aligned_arena_base(arena.get());
  std::ifstream pack(selection.pack_path, std::ios::binary);
  if (!pack) throw std::runtime_error("cannot open selected Expert package");
  for (std::size_t unique = 0; unique < selection.distinct_block_count;
       ++unique) {
    const auto payload = read_block(pack, source_for_unique_index(selection, unique));
    check_cuda(cudaMemcpy(arena_base + unique * expert_block_bytes,
                          payload.data(), payload.size(), cudaMemcpyHostToDevice),
               "cudaMemcpy Expert Block");
  }
  check_cuda(cudaMemcpy(hidden.get(), input.hidden_bf16.data(),
                        input.hidden_bf16.size() * sizeof(std::uint16_t),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy hidden");
  check_cuda(cudaMemcpy(route_ids.get(), input.route_ids.data(),
                        input.route_ids.size() * sizeof(std::int32_t),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy route IDs");
  check_cuda(cudaMemcpy(route_weights.get(), input.route_weights.data(),
                        input.route_weights.size() * sizeof(float),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy route weights");
  check_cuda(cudaDeviceSynchronize(), "complete inputs before nonblocking launches");

  PluginActivation activation(plugin, descriptors.package());
  const char* reason = nullptr;
  if (!plugin.validate_node(activation.get(), &descriptors.node(),
                            &descriptors.domain(), &reason)) {
    throw std::runtime_error(reason == nullptr ? "routed Plugin rejected node"
                                               : reason);
  }

  std::array<RoutedExpertBindingV1, fixed_route_count> bindings{};
  for (std::size_t route = 0; route < bindings.size(); ++route) {
    const auto& selected = selection.routes[route];
    bindings[route] = RoutedExpertBindingV1{
        selection.layer_id,
        selected.route_expert_id,
        selected.unique_block_index,
        1,
        arena_base + selected.unique_block_index * expert_block_bytes,
        expert_block_bytes,
    };
  }
  const std::array<const void*, 3> inputs{hidden.get(), route_ids.get(),
                                          route_weights.get()};
  const std::array<void*, 1> outputs{output.get()};
  const RoutedExpertLaunchV1 launch{
      &descriptors.node(),
      &descriptors.domain(),
      bindings.data(),
      bindings.size(),
      inputs.data(),
      outputs.data(),
      nullptr,
      nullptr,
      workspace.get(),
      decode_workspace_bytes,
      1,
      1,
      0,
      reinterpret_cast<void*>(stream.get()),
  };

  std::size_t free_before = 0;
  std::size_t total_bytes = 0;
  check_cuda(cudaMemGetInfo(&free_before, &total_bytes),
             "cudaMemGetInfo before launch");
  check_cuda(cudaEventRecord(started.get(), stream.get()),
             "cudaEventRecord start");
  const auto status = plugin.launch(activation.get(), &launch);
  if (status != static_cast<std::int32_t>(KernelStatusV1::success)) {
    throw std::runtime_error("RoutedExpertKernelPluginV1 launch returned status " +
                             std::to_string(status));
  }
  check_cuda(cudaEventRecord(finished.get(), stream.get()),
             "cudaEventRecord finish");
  check_cuda(cudaEventSynchronize(finished.get()), "cudaEventSynchronize");
  float launch_milliseconds = 0.0F;
  check_cuda(cudaEventElapsedTime(&launch_milliseconds, started.get(),
                                  finished.get()),
             "cudaEventElapsedTime");
  std::size_t free_after = 0;
  std::size_t total_after = 0;
  check_cuda(cudaMemGetInfo(&free_after, &total_after),
             "cudaMemGetInfo after launch");
  if (total_after != total_bytes) {
    throw std::runtime_error("CUDA device capacity changed during launch");
  }

  std::vector<std::uint16_t> host_output(hidden_size);
  check_cuda(cudaMemcpy(host_output.data(), output.get(),
                        host_output.size() * sizeof(std::uint16_t),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy output");

  int driver_version = 0;
  int runtime_version = 0;
  check_cuda(cudaDriverGetVersion(&driver_version), "cudaDriverGetVersion");
  check_cuda(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
  return CudaExecutionResult{
      std::move(host_output),
      plugin.plugin_id,
      properties.name,
      properties.major,
      properties.minor,
      driver_version,
      runtime_version,
      launch_milliseconds,
      static_cast<std::uint64_t>(free_before),
      static_cast<std::uint64_t>(free_after),
      static_cast<std::uint64_t>(total_bytes),
  };
}

}  // namespace mirage::experiments::glm_moe_dsa
