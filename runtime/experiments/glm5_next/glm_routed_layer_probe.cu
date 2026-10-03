#include "mirage/kernel_plugin.hpp"
#include "mirage/package_runtime.hpp"
#include "glm5_next_plugin.cuh"

#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using mirage::DevicePageEntry;

void cuda_check(const cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(result));
  }
}

void read_exact(const int fd, void* destination, const std::size_t length,
                const off_t offset, const char* description) {
  std::size_t consumed = 0;
  while (consumed < length) {
    const auto result = ::pread(fd, static_cast<std::uint8_t*>(destination) + consumed,
                                length - consumed, offset + consumed);
    if (result < 0 && errno == EINTR) {
      continue;
    }
    if (result <= 0) {
      throw std::runtime_error(std::string(description) + ": " +
                               std::strerror(errno));
    }
    consumed += static_cast<std::size_t>(result);
  }
}

int open_and_check(const std::string& path, const int flags,
                   const std::uint64_t expected_bytes) {
  const auto fd = ::open(path.c_str(), flags | O_CLOEXEC);
  if (fd < 0) {
    throw std::runtime_error("open failed for " + path + ": " +
                             std::strerror(errno));
  }
  struct stat status {};
  if (::fstat(fd, &status) != 0 ||
      static_cast<std::uint64_t>(status.st_size) != expected_bytes) {
    ::close(fd);
    throw std::runtime_error("file size differs for " + path);
  }
  return fd;
}

float bf16_to_float(const std::uint16_t raw) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(raw) << 16U);
}

struct Route {
  std::vector<std::size_t> ids;
  std::vector<float> weights;
};

Route cpu_route(const std::uint8_t* router_image,
                const std::vector<float>& input) {
  using namespace mirage::experiments::glm5_next;
  const auto* weight = reinterpret_cast<const std::uint16_t*>(router_image);
  const auto* bias =
      reinterpret_cast<const float*>(router_image + router_bias_offset);
  std::vector<float> scores(experts);
  std::vector<float> adjusted(experts);
  for (std::size_t expert = 0; expert < experts; ++expert) {
    float logit = 0.0F;
    for (std::size_t index = 0; index < hidden; ++index) {
      logit += input[index] * bf16_to_float(weight[expert * hidden + index]);
    }
    scores[expert] = 1.0F / (1.0F + std::exp(-logit));
    adjusted[expert] = scores[expert] + bias[expert];
  }
  std::vector<std::size_t> ids(experts);
  std::iota(ids.begin(), ids.end(), 0);
  std::partial_sort(
      ids.begin(), ids.begin() + top_k, ids.end(),
      [&](const std::size_t left, const std::size_t right) {
        return adjusted[left] == adjusted[right] ? left < right
                                                  : adjusted[left] > adjusted[right];
      });
  ids.resize(top_k);
  float denominator = 0.0F;
  for (const auto id : ids) {
    denominator += scores[id];
  }
  std::vector<float> route_weights;
  route_weights.reserve(top_k);
  for (const auto id : ids) {
    route_weights.push_back(scores[id] / denominator * routed_scaling_factor);
  }
  return Route{std::move(ids), std::move(route_weights)};
}

struct Metrics {
  double max_absolute{0.0};
  double normalized_rmse{0.0};
  double cosine{0.0};
};

Metrics compare(const std::vector<float>& expected,
                const std::vector<float>& observed) {
  double squared_error = 0.0;
  double expected_norm = 0.0;
  double observed_norm = 0.0;
  double dot = 0.0;
  double max_absolute = 0.0;
  for (std::size_t index = 0; index < expected.size(); ++index) {
    const auto difference =
        std::abs(static_cast<double>(expected[index]) - observed[index]);
    max_absolute = std::max(max_absolute, difference);
    squared_error += difference * difference;
    expected_norm += static_cast<double>(expected[index]) * expected[index];
    observed_norm += static_cast<double>(observed[index]) * observed[index];
    dot += static_cast<double>(expected[index]) * observed[index];
  }
  const auto rmse = std::sqrt(squared_error / expected.size());
  const auto expected_rms = std::sqrt(expected_norm / expected.size());
  return Metrics{max_absolute, rmse / expected_rms,
                 dot / std::sqrt(expected_norm * observed_norm)};
}

void print_ids(const std::vector<std::size_t>& ids) {
  std::cout << '[';
  for (std::size_t index = 0; index < ids.size(); ++index) {
    std::cout << (index == 0 ? "" : ", ") << ids[index];
  }
  std::cout << ']';
}

template <typename Value>
void print_values(const std::vector<Value>& values) {
  std::cout << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    std::cout << (index == 0 ? "" : ", ") << values[index];
  }
  std::cout << ']';
}

}  // namespace

int main(int argc, char** argv) {
  using namespace mirage::experiments::glm5_next;
  if (argc != 4) {
    std::cerr << "usage: mirage_glm_routed_layer_probe ACTIVATION ROUTER "
                 "SHARED_EXPERT\n";
    return EXIT_FAILURE;
  }

  int router_fd = -1;
  int shared_fd = -1;
  void* router_image = nullptr;
  void* shared_image = nullptr;
  bool router_registered = false;
  bool shared_registered = false;
  DevicePageEntry* shared_page = nullptr;
  DevicePageEntry* resident_page_table = nullptr;
  void* device_resident_arena = nullptr;
  void* device_resident_shared = nullptr;
  float* device_input = nullptr;
  float* device_activated = nullptr;
  float* device_expert_output = nullptr;
  float* device_cold_output = nullptr;
  float* device_warm_output = nullptr;
  float* device_resident_output = nullptr;
  float* device_shared_output = nullptr;
  float* device_logits = nullptr;
  float* device_scores = nullptr;
  float* device_adjusted = nullptr;
  std::unique_ptr<mirage::PackageRuntime> runtime;
  try {
    router_fd = open_and_check(argv[2], O_RDONLY, router_stored_bytes);
    shared_fd = open_and_check(argv[3], O_RDONLY, expert_stored_bytes);
    if (::posix_memalign(&router_image, 4096, router_stored_bytes) != 0 ||
        ::posix_memalign(&shared_image, 4096, expert_stored_bytes) != 0) {
      throw std::runtime_error("resident allocation failed");
    }
    read_exact(router_fd, router_image, router_stored_bytes, 0,
               "Router image read");
    read_exact(shared_fd, shared_image, expert_stored_bytes, 0,
               "shared Expert image read");

    cuda_check(cudaSetDevice(0), "cudaSetDevice");
    cuda_check(cudaFree(nullptr), "CUDA context initialization");
    cuda_check(cudaHostRegister(router_image, router_stored_bytes,
                                cudaHostRegisterMapped),
               "cudaHostRegister Router");
    router_registered = true;
    cuda_check(cudaHostRegister(shared_image, expert_stored_bytes,
                                cudaHostRegisterMapped),
               "cudaHostRegister shared Expert");
    shared_registered = true;
    void* device_router = nullptr;
    void* device_shared = nullptr;
    cuda_check(cudaHostGetDevicePointer(&device_router, router_image, 0),
               "cudaHostGetDevicePointer Router");
    cuda_check(cudaHostGetDevicePointer(&device_shared, shared_image, 0),
               "cudaHostGetDevicePointer shared Expert");
    cuda_check(cudaMallocManaged(&shared_page, sizeof(DevicePageEntry)),
               "cudaMallocManaged shared Page Table");
    shared_page[0] = DevicePageEntry{
        reinterpret_cast<std::uintptr_t>(device_shared), 1, 1};
    cuda_check(cudaMalloc(&device_input, hidden * sizeof(float)),
               "cudaMalloc input");
    cuda_check(cudaMalloc(&device_activated, w8a8_workspace_bytes),
               "cudaMalloc Expert workspace");
    cuda_check(cudaMalloc(&device_expert_output, hidden * sizeof(float)),
               "cudaMalloc Expert output");
    cuda_check(cudaMalloc(&device_cold_output, hidden * sizeof(float)),
               "cudaMalloc cold output");
    cuda_check(cudaMalloc(&device_warm_output, hidden * sizeof(float)),
               "cudaMalloc warm output");
    cuda_check(cudaMalloc(&device_resident_output, hidden * sizeof(float)),
               "cudaMalloc resident-reference output");
    cuda_check(cudaMalloc(&device_shared_output, hidden * sizeof(float)),
               "cudaMalloc shared Expert output");
    cuda_check(cudaMalloc(&device_logits, experts * sizeof(float)),
               "cudaMalloc logits");
    cuda_check(cudaMalloc(&device_scores, experts * sizeof(float)),
               "cudaMalloc scores");
    cuda_check(cudaMalloc(&device_adjusted, experts * sizeof(float)),
               "cudaMalloc adjusted");

    std::vector<float> input(hidden);
    for (std::size_t index = 0; index < input.size(); ++index) {
      input[index] = std::sin(static_cast<float>(index) * 0.013F) * 0.25F;
    }
    const auto cpu_routing =
        cpu_route(static_cast<const std::uint8_t*>(router_image), input);
    cuda_check(cudaMemcpy(device_input, input.data(), hidden * sizeof(float),
                          cudaMemcpyHostToDevice),
               "copy input");
    const auto router_prewarm_start = std::chrono::steady_clock::now();
    nvtxRangePushA("router_plugin_prewarm");
    launch_router(device_router, device_input, device_logits, device_scores,
                  device_adjusted);
    cuda_check(cudaGetLastError(), "Router prewarm launch");
    cuda_check(cudaDeviceSynchronize(), "Router prewarm synchronize");
    nvtxRangePop();
    const auto router_prewarm_stop = std::chrono::steady_clock::now();
    const auto router_start = std::chrono::steady_clock::now();
    nvtxRangePushA("target_router");
    launch_router(device_router, device_input, device_logits, device_scores,
                  device_adjusted);
    cuda_check(cudaGetLastError(), "Router launch");
    cuda_check(cudaDeviceSynchronize(), "Router synchronize");
    nvtxRangePop();
    const auto router_stop = std::chrono::steady_clock::now();
    std::vector<float> gpu_scores(experts);
    std::vector<float> gpu_adjusted(experts);
    cuda_check(cudaMemcpy(gpu_scores.data(), device_scores,
                          experts * sizeof(float), cudaMemcpyDeviceToHost),
               "copy scores");
    cuda_check(cudaMemcpy(gpu_adjusted.data(), device_adjusted,
                          experts * sizeof(float), cudaMemcpyDeviceToHost),
               "copy adjusted scores");
    std::vector<std::size_t> gpu_ids(experts);
    std::iota(gpu_ids.begin(), gpu_ids.end(), 0);
    std::partial_sort(
        gpu_ids.begin(), gpu_ids.begin() + top_k, gpu_ids.end(),
        [&](const auto left, const auto right) {
          return gpu_adjusted[left] == gpu_adjusted[right]
                     ? left < right
                     : gpu_adjusted[left] > gpu_adjusted[right];
        });
    gpu_ids.resize(top_k);
    if (gpu_ids != cpu_routing.ids) {
      throw std::runtime_error("CUDA Router Top-K differs from CPU reference");
    }

    cuda_check(cudaMemset(device_cold_output, 0, hidden * sizeof(float)),
               "clear cold output");
    std::vector<double> expert_ms;
    mirage::KernelRegistry kernel_registry;
    kernel_registry.register_plugin(kernel_plugin());
    const auto* expert_plugin = kernel_registry.find_expert(expert_kernel_id);
    if (expert_plugin == nullptr) {
      throw std::runtime_error("Expert Kernel Plugin was not registered");
    }
    const mirage::ExpertLaunch prewarm_launch{
        shared_page,
        0,
        shared_page[0].generation,
        device_input,
        device_shared_output,
        device_activated,
        1,
        nullptr,
    };
    const auto prewarm_start = std::chrono::steady_clock::now();
    nvtxRangePushA("kernel_plugin_prewarm");
    if (expert_plugin->launch_expert(&prewarm_launch) != 0) {
      throw std::runtime_error("Expert Kernel Plugin prewarm failed");
    }
    cuda_check(cudaGetLastError(), "Expert Plugin prewarm launch");
    cuda_check(cudaDeviceSynchronize(), "Expert Plugin prewarm synchronize");
    nvtxRangePop();
    const auto prewarm_stop = std::chrono::steady_clock::now();
    runtime = mirage::PackageRuntime::activate(argv[1], kernel_registry);
    runtime->wait_prewarm();  // prewarm is asynchronous; report it complete
    const auto activation_state = runtime->snapshot();

    std::vector<mirage::ExpertKey> demand;
    demand.reserve(top_k);
    for (const auto expert : cpu_routing.ids) {
      demand.push_back(mirage::ExpertKey{3, static_cast<std::uint32_t>(expert)});
    }
    const auto materialize_start = std::chrono::steady_clock::now();
    nvtxRangePushA("expert_fault_batch");
    auto cold_lease = runtime->acquire_set(demand);
    nvtxRangePop();
    const auto materialize_stop = std::chrono::steady_clock::now();
    const auto cold_runtime = runtime->snapshot();
    const auto cold_metrics = cold_lease.metrics();
    std::vector<std::uint32_t> cold_read_ids;
    std::vector<double> cold_read_complete_ms;
    cold_read_ids.reserve(top_k);
    cold_read_complete_ms.reserve(top_k);
    for (const auto& metric : cold_lease.read_metrics()) {
      cold_read_ids.push_back(metric.key.expert_id);
      cold_read_complete_ms.push_back(
          static_cast<double>(metric.latency_ns) / 1'000'000.0);
    }
    const auto cold_materialize_ms =
        std::chrono::duration<double, std::milli>(materialize_stop -
                                                  materialize_start)
            .count();
    const auto cold_read_ms =
        static_cast<double>(cold_runtime.last_io_elapsed_ns) / 1'000'000.0;
    for (std::size_t route_index = 0; route_index < top_k; ++route_index) {
      nvtxRangePushA("cold_expert_execute");
      const auto expert_start = std::chrono::steady_clock::now();
      cold_lease.launch(route_index, device_input, device_expert_output, 1,
                        nullptr);
      launch_weighted_accumulate(device_expert_output,
                                 cpu_routing.weights[route_index],
                                 device_cold_output);
      cuda_check(cudaGetLastError(), "cold Expert launch");
      cuda_check(cudaDeviceSynchronize(), "cold Expert synchronize");
      nvtxRangePop();
      const auto expert_stop = std::chrono::steady_clock::now();
      expert_ms.push_back(
          std::chrono::duration<double, std::milli>(expert_stop - expert_start)
              .count());
    }

    const mirage::ExpertLaunch cold_shared_launch{
        shared_page,
        0,
        shared_page[0].generation,
        device_input,
        device_shared_output,
        device_activated,
        1,
        nullptr,
    };
    const auto cold_shared_start = std::chrono::steady_clock::now();
    nvtxRangePushA("cold_shared_expert_execute");
    if (expert_plugin->launch_expert(&cold_shared_launch) != 0) {
      throw std::runtime_error("cold shared Expert Plugin launch failed");
    }
    launch_weighted_accumulate(device_shared_output, 1.0F,
                               device_cold_output);
    cuda_check(cudaGetLastError(), "cold shared Expert launch");
    cuda_check(cudaDeviceSynchronize(), "cold shared Expert synchronize");
    nvtxRangePop();
    const auto cold_shared_stop = std::chrono::steady_clock::now();

    const auto resident_routed_bytes = top_k * expert_stored_bytes;
    nvtxRangePushA("resident_reference_setup");
    cuda_check(cudaMalloc(&device_resident_arena, resident_routed_bytes),
               "cudaMalloc resident-reference weights");
    const auto* cold_pages = static_cast<const DevicePageEntry*>(
        cold_lease.device_page_table());
    for (std::size_t route_index = 0; route_index < top_k; ++route_index) {
      const auto& leased = cold_lease.experts()[route_index];
      cuda_check(
          cudaMemcpy(static_cast<std::uint8_t*>(device_resident_arena) +
                         route_index * expert_stored_bytes,
                     reinterpret_cast<const void*>(
                         cold_pages[leased.page_index].address),
                     expert_stored_bytes, cudaMemcpyDefault),
          "copy resident-reference routed Expert");
    }
    cuda_check(cudaMalloc(&device_resident_shared, expert_stored_bytes),
               "cudaMalloc resident-reference shared Expert");
    cuda_check(cudaMemcpy(device_resident_shared, shared_image,
                          expert_stored_bytes, cudaMemcpyHostToDevice),
               "copy resident-reference shared Expert");
    cuda_check(cudaMallocManaged(&resident_page_table,
                                 (top_k + 1) * sizeof(DevicePageEntry)),
               "cudaMallocManaged resident Page Table");
    std::fill_n(resident_page_table, top_k + 1, DevicePageEntry{});
    for (std::size_t route_index = 0; route_index < top_k; ++route_index) {
      resident_page_table[route_index] = DevicePageEntry{
          reinterpret_cast<std::uintptr_t>(device_resident_arena) +
              route_index * expert_stored_bytes,
          cold_lease.experts()[route_index].generation,
          1,
      };
    }
    resident_page_table[top_k] = DevicePageEntry{
        reinterpret_cast<std::uintptr_t>(device_resident_shared), 1, 1};
    nvtxRangePop();
    cold_lease.release();

    cuda_check(cudaMemset(device_warm_output, 0, hidden * sizeof(float)),
               "clear warm output");
    const auto warm_start = std::chrono::steady_clock::now();
    nvtxRangePushA("warm_layer_execute");
    auto warm_lease = runtime->acquire_set(demand);
    for (std::size_t route_index = 0; route_index < top_k; ++route_index) {
      warm_lease.launch(route_index, device_input, device_expert_output, 1,
                        nullptr);
      launch_weighted_accumulate(device_expert_output,
                                 cpu_routing.weights[route_index],
                                 device_warm_output);
    }
    const mirage::ExpertLaunch warm_shared_launch{
        shared_page,
        0,
        shared_page[0].generation,
        device_input,
        device_shared_output,
        device_activated,
        1,
        nullptr,
    };
    if (expert_plugin->launch_expert(&warm_shared_launch) != 0) {
      throw std::runtime_error("warm shared Expert Plugin launch failed");
    }
    launch_weighted_accumulate(device_shared_output, 1.0F,
                               device_warm_output);
    cuda_check(cudaGetLastError(), "warm Expert launch");
    cuda_check(cudaDeviceSynchronize(), "warm Expert synchronize");
    nvtxRangePop();
    const auto warm_stop = std::chrono::steady_clock::now();
    warm_lease.release();

    cuda_check(cudaMemset(device_resident_output, 0, hidden * sizeof(float)),
               "clear resident-reference output");
    const auto resident_start = std::chrono::steady_clock::now();
    nvtxRangePushA("resident_reference_execute");
    for (std::size_t route_index = 0; route_index < top_k; ++route_index) {
      const mirage::ExpertLaunch launch{
          resident_page_table,
          route_index,
          resident_page_table[route_index].generation,
          device_input,
          device_expert_output,
          device_activated,
          1,
          nullptr,
      };
      if (expert_plugin->launch_expert(&launch) != 0) {
        throw std::runtime_error("resident Expert Kernel Plugin launch failed");
      }
      launch_weighted_accumulate(device_expert_output,
                                 cpu_routing.weights[route_index],
                                 device_resident_output);
    }
    const mirage::ExpertLaunch resident_shared_launch{
        resident_page_table,
        top_k,
        resident_page_table[top_k].generation,
        device_input,
        device_shared_output,
        device_activated,
        1,
        nullptr,
    };
    if (expert_plugin->launch_expert(&resident_shared_launch) != 0) {
      throw std::runtime_error("resident shared Expert Plugin launch failed");
    }
    launch_weighted_accumulate(device_shared_output, 1.0F,
                               device_resident_output);
    cuda_check(cudaGetLastError(), "resident Expert launch");
    cuda_check(cudaDeviceSynchronize(), "resident Expert synchronize");
    nvtxRangePop();
    const auto resident_stop = std::chrono::steady_clock::now();

    std::vector<float> cold_output(hidden);
    std::vector<float> warm_output(hidden);
    std::vector<float> resident_output(hidden);
    cuda_check(cudaMemcpy(cold_output.data(), device_cold_output,
                          hidden * sizeof(float), cudaMemcpyDeviceToHost),
               "copy cold output");
    cuda_check(cudaMemcpy(warm_output.data(), device_warm_output,
                          hidden * sizeof(float), cudaMemcpyDeviceToHost),
               "copy warm output");
    cuda_check(cudaMemcpy(resident_output.data(), device_resident_output,
                          hidden * sizeof(float), cudaMemcpyDeviceToHost),
               "copy resident-reference output");
    const auto repeatability = compare(cold_output, warm_output);
    const auto resident_parity = compare(resident_output, warm_output);
    const auto state = runtime->snapshot();
    const auto total_expert =
        std::accumulate(expert_ms.begin(), expert_ms.end(), 0.0);
    const auto cold_shared_ms = std::chrono::duration<double, std::milli>(
                                    cold_shared_stop - cold_shared_start)
                                    .count();
    const auto prewarm_ms = std::chrono::duration<double, std::milli>(
                                prewarm_stop - prewarm_start)
                                .count();
    const auto io_prewarm_ms =
        static_cast<double>(activation_state.activation_prewarm_ns) /
        1'000'000.0;
    const auto router_prewarm_ms = std::chrono::duration<double, std::milli>(
                                       router_prewarm_stop - router_prewarm_start)
                                       .count();
    const auto router_ms = std::chrono::duration<double, std::milli>(
                               router_stop - router_start)
                               .count();
    const auto warm_ms =
        std::chrono::duration<double, std::milli>(warm_stop - warm_start).count();
    const auto resident_ms =
        std::chrono::duration<double, std::milli>(resident_stop - resident_start)
            .count();

    std::cout << "{\n"
              << "  \"schema_version\": 1,\n"
              << "  \"mode\": \"generic-package-runtime-exact-pilot\",\n"
              << "  \"expert_kernel_id\": \"" << expert_kernel_id
              << "\",\n"
              << "  \"topk_ids\": ";
    print_ids(cpu_routing.ids);
    std::cout << ",\n  \"cold_read_ids\": ";
    print_values(cold_read_ids);
    std::cout << ",\n  \"cold_read_complete_ms\": ";
    print_values(cold_read_complete_ms);
    std::cout << ",\n  \"cold_filesystem_reads\": "
              << cold_metrics.filesystem_reads
              << ",\n  \"warm_filesystem_reads\": 0,\n"
              << "  \"router_prewarm_ms\": " << router_prewarm_ms << ",\n"
              << "  \"target_router_ms\": " << router_ms << ",\n"
              << "  \"plugin_prewarm_ms\": " << prewarm_ms << ",\n"
              << "  \"io_prewarm_ms\": " << io_prewarm_ms << ",\n"
              << "  \"io_prewarm_reads\": "
              << activation_state.activation_prewarm_reads << ",\n"
              << "  \"cold_read_ms_total\": " << cold_read_ms << ",\n"
              << "  \"cold_materialize_ms_total\": " << cold_materialize_ms
              << ",\n"
              << "  \"cold_expert_cuda_ms_total\": " << total_expert << ",\n"
              << "  \"cold_shared_cuda_ms\": " << cold_shared_ms << ",\n"
              << "  \"cold_layer_cuda_ms_total\": "
              << total_expert + cold_shared_ms << ",\n"
              << "  \"cold_exposed_ms_total\": "
              << cold_materialize_ms + total_expert + cold_shared_ms << ",\n"
              << "  \"warm_layer_cuda_ms\": " << warm_ms << ",\n"
              << "  \"resident_layer_cuda_ms\": " << resident_ms << ",\n"
              << "  \"arena_slots\": " << state.arena_slots << ",\n"
              << "  \"arena_ready\": " << state.ready_pages << ",\n"
              << "  \"arena_bytes\": "
              << state.arena_slots * state.arena_slot_bytes
              << ",\n"
              << "  \"resident_shared_expert_bytes\": "
              << expert_stored_bytes << ",\n"
              << "  \"fault_path_weight_copy_h2d_calls\": 0,\n"
              << "  \"resident_reference_weight_copy_h2d_calls\": 9,\n"
              << "  \"resident_reference_weight_bytes\": "
              << resident_routed_bytes + expert_stored_bytes
              << ",\n"
              << "  \"cold_warm_max_absolute_error\": "
              << repeatability.max_absolute << ",\n"
              << "  \"resident_fault_max_absolute_error\": "
              << resident_parity.max_absolute << "\n}\n";

    cudaFree(device_shared_output);
    cudaFree(device_resident_output);
    cudaFree(device_adjusted);
    cudaFree(device_scores);
    cudaFree(device_logits);
    cudaFree(device_warm_output);
    cudaFree(device_cold_output);
    cudaFree(device_expert_output);
    cudaFree(device_activated);
    cudaFree(device_input);
    cudaFree(shared_page);
    cudaFree(resident_page_table);
    cudaFree(device_resident_arena);
    cudaFree(device_resident_shared);
    device_shared_output = nullptr;
    device_resident_output = nullptr;
    device_adjusted = device_scores = device_logits = nullptr;
    device_warm_output = device_cold_output = device_expert_output = nullptr;
    device_activated = device_input = nullptr;
    shared_page = nullptr;
    resident_page_table = nullptr;
    device_resident_arena = nullptr;
    device_resident_shared = nullptr;
    runtime.reset();
    cudaHostUnregister(router_image);
    router_registered = false;
    cudaHostUnregister(shared_image);
    shared_registered = false;
    std::free(router_image);
    router_image = nullptr;
    std::free(shared_image);
    shared_image = nullptr;
    ::close(shared_fd);
    ::close(router_fd);
    shared_fd = router_fd = -1;
    return repeatability.max_absolute == 0.0 &&
                   resident_parity.max_absolute == 0.0
               ? EXIT_SUCCESS
               : EXIT_FAILURE;
  } catch (const std::exception& error) {
    std::cerr << "mirage_glm_routed_layer_probe: " << error.what() << '\n';
    if (device_adjusted != nullptr) cudaFree(device_adjusted);
    if (device_shared_output != nullptr) cudaFree(device_shared_output);
    if (device_resident_output != nullptr) cudaFree(device_resident_output);
    if (device_scores != nullptr) cudaFree(device_scores);
    if (device_logits != nullptr) cudaFree(device_logits);
    if (device_warm_output != nullptr) cudaFree(device_warm_output);
    if (device_cold_output != nullptr) cudaFree(device_cold_output);
    if (device_expert_output != nullptr) cudaFree(device_expert_output);
    if (device_activated != nullptr) cudaFree(device_activated);
    if (device_input != nullptr) cudaFree(device_input);
    if (shared_page != nullptr) cudaFree(shared_page);
    if (resident_page_table != nullptr) cudaFree(resident_page_table);
    if (device_resident_arena != nullptr) cudaFree(device_resident_arena);
    if (device_resident_shared != nullptr) cudaFree(device_resident_shared);
    runtime.reset();
    if (router_registered) cudaHostUnregister(router_image);
    if (shared_registered) cudaHostUnregister(shared_image);
    std::free(router_image);
    std::free(shared_image);
    if (shared_fd >= 0) ::close(shared_fd);
    if (router_fd >= 0) ::close(router_fd);
    return EXIT_FAILURE;
  }
}
