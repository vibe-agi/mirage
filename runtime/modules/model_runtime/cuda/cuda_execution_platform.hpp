#pragma once

#include "cuda_api.hpp"
#include "runtime_ports.hpp"

#include <atomic>
#include <cstddef>
#include <memory>

namespace mirage::model_runtime_candidate::cuda {

struct CudaExecutionPlatformSnapshot {
  std::size_t active_device_allocations{0};
  std::size_t active_host_allocations{0};
  std::size_t active_device_bytes{0};
  std::size_t active_host_bytes{0};
  std::size_t active_streams{0};
  std::size_t active_events{0};
  std::size_t active_graphs{0};
};

// Model-generic CUDA adapter. Allocation and handle creation are activation-
// time operations; zero/record/wait/quiesce are allocation-free online calls.
class CudaExecutionPlatform final : public ExecutionPlatform {
 public:
  explicit CudaExecutionPlatform(std::shared_ptr<CudaApi> api);

  [[nodiscard]] MemoryRegion allocate(MemoryKind kind, std::size_t bytes,
                                      std::size_t alignment) override;
  void release(MemoryRegion region) noexcept override;
  [[nodiscard]] StreamHandle create_stream() override;
  [[nodiscard]] StreamHandle create_priority_stream() override;
  void destroy_stream(StreamHandle stream) noexcept override;
  [[nodiscard]] EventHandle create_event() override;
  void destroy_event(EventHandle event) noexcept override;
  void zero(void* device, std::size_t bytes, StreamHandle stream) override;
  void record(EventHandle event, StreamHandle stream) override;
  [[nodiscard]] WaitResult wait(
      EventHandle event, const std::atomic_bool& cancelled) override;
  void quiesce(StreamHandle stream) noexcept override;
  bool supports_stream_wait() const noexcept override;
  void stream_wait(StreamHandle stream, EventHandle event) override;
  bool supports_graphs() const noexcept override;
  void begin_graph(StreamHandle) override;
  GraphHandle finish_graph(StreamHandle) override;
  void abort_graph(StreamHandle) noexcept override;
  void launch_graph(GraphHandle, StreamHandle) override;
  void destroy_graph(GraphHandle) noexcept override;

  [[nodiscard]] CudaExecutionPlatformSnapshot snapshot() const noexcept;

 private:
  std::shared_ptr<CudaApi> api_;
  std::atomic_size_t active_device_allocations_{0};
  std::atomic_size_t active_host_allocations_{0};
  std::atomic_size_t active_device_bytes_{0};
  std::atomic_size_t active_host_bytes_{0};
  std::atomic_size_t active_streams_{0};
  std::atomic_size_t active_events_{0};
  std::atomic_size_t active_graphs_{0};
};

}  // namespace mirage::model_runtime_candidate::cuda
