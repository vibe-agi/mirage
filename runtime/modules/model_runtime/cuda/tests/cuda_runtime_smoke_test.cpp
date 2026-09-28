#include "cuda_execution_platform.hpp"
#include "cuda_runtime_api.hpp"

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>

namespace {

namespace candidate = mirage::model_runtime_candidate;
namespace cuda = candidate::cuda;

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}


void run_smoke() {
  // Package activation can initialize the primary context before ModelRuntime
  // constructs its ExecutionPlatform.  Exercise that real integration order,
  // rather than only proving the fresh-process case.
  require(cudaFree(nullptr) == cudaSuccess,
          "cudart primary-context preinitialization failed");
  cuda::CudaExecutionPlatform platform(cuda::make_cuda_runtime_api());
  const auto mapped =
      platform.allocate(candidate::MemoryKind::host_mapped, 513, 4096);
  const auto device = platform.allocate(candidate::MemoryKind::device, 257,
                                        4096);
  require(mapped.host != nullptr && mapped.device != nullptr &&
              device.device != nullptr &&
              reinterpret_cast<std::uintptr_t>(mapped.host) % 4096 == 0 &&
              reinterpret_cast<std::uintptr_t>(mapped.device) % 4096 == 0 &&
              reinterpret_cast<std::uintptr_t>(device.device) % 4096 == 0,
          "cudart did not satisfy CUDA ExecutionPlatform alignment");

  std::memset(mapped.host, 0x5a, mapped.bytes);
  const auto stream = platform.create_stream();
  const auto event = platform.create_event();
  platform.zero(mapped.device, mapped.bytes, stream);
  platform.record(event, stream);
  std::atomic_bool cancelled{false};
  require(platform.wait(event, cancelled) == candidate::WaitResult::complete,
          "cudart completion event failed");
  const auto* bytes = static_cast<const std::byte*>(mapped.host);
  for (std::size_t index = 0; index < mapped.bytes; ++index) {
    require(bytes[index] == std::byte{0},
            "cudart mapped-memory zero was not host visible");
  }

  platform.quiesce(stream);
  platform.destroy_event(event);
  platform.destroy_stream(stream);
  platform.release(device);
  platform.release(mapped);
  const auto state = platform.snapshot();
  require(state.active_device_allocations == 0 &&
              state.active_host_allocations == 0 &&
              state.active_device_bytes == 0 && state.active_host_bytes == 0 &&
              state.active_streams == 0 && state.active_events == 0,
          "cudart smoke test leaked CUDA resources");
}

}  // namespace

int main() {
  try {
    run_smoke();
    std::cout << "mirage_cuda_runtime_smoke_test: PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "mirage_cuda_runtime_smoke_test: FAIL: " << error.what()
              << '\n';
    return EXIT_FAILURE;
  }
}
