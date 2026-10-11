#pragma once

#include <cstddef>
#include <cstdint>

namespace mirage::model_runtime_candidate::cuda {

enum class CudaCallKind : std::uint8_t {
  success,
  not_ready,
  failure,
};

struct CudaCallResult {
  CudaCallKind kind{CudaCallKind::success};
  const char* detail{nullptr};
};

// Internal seam implemented by the CUDA Runtime adapter and the host-only
// deterministic fake. Methods must not throw or allocate.
class CudaApi {
 public:
  virtual ~CudaApi() = default;

  [[nodiscard]] virtual CudaCallResult initialize() noexcept = 0;
  [[nodiscard]] virtual CudaCallResult device_allocate(
      void** pointer, std::size_t bytes) noexcept = 0;
  [[nodiscard]] virtual CudaCallResult device_release(void* pointer) noexcept = 0;
  [[nodiscard]] virtual CudaCallResult host_allocate(
      void** pointer, std::size_t bytes) noexcept = 0;
  [[nodiscard]] virtual CudaCallResult host_device_pointer(
      void** device, void* host) noexcept = 0;
  [[nodiscard]] virtual CudaCallResult host_release(void* pointer) noexcept = 0;
  [[nodiscard]] virtual CudaCallResult stream_create(
      std::uintptr_t* stream) noexcept = 0;
  // Highest device stream priority; APIs without priorities create a normal stream.
  [[nodiscard]] virtual CudaCallResult stream_create_high_priority(
      std::uintptr_t* stream) noexcept { return stream_create(stream); }
  [[nodiscard]] virtual CudaCallResult stream_destroy(
      std::uintptr_t stream) noexcept = 0;
  [[nodiscard]] virtual CudaCallResult event_create(
      std::uintptr_t* event) noexcept = 0;
  [[nodiscard]] virtual CudaCallResult event_destroy(
      std::uintptr_t event) noexcept = 0;
  [[nodiscard]] virtual CudaCallResult memset_async(
      void* device, int value, std::size_t bytes,
      std::uintptr_t stream) noexcept = 0;
  [[nodiscard]] virtual CudaCallResult event_record(
      std::uintptr_t event, std::uintptr_t stream) noexcept = 0;
  [[nodiscard]] virtual CudaCallResult event_query(
      std::uintptr_t event) noexcept = 0;
  [[nodiscard]] virtual CudaCallResult stream_synchronize(
      std::uintptr_t stream) noexcept = 0;
  [[nodiscard]] virtual bool supports_stream_wait() const noexcept { return false; }
  [[nodiscard]] virtual CudaCallResult stream_wait_event(std::uintptr_t, std::uintptr_t) noexcept {
    return {CudaCallKind::failure, "stream waits unsupported"};
  }
  [[nodiscard]] virtual bool supports_graphs() const noexcept { return false; }
  [[nodiscard]] virtual CudaCallResult graph_begin(std::uintptr_t) noexcept { return {CudaCallKind::failure,"graphs unsupported"}; }
  [[nodiscard]] virtual CudaCallResult graph_finish(std::uintptr_t, std::uintptr_t*) noexcept { return {CudaCallKind::failure,"graphs unsupported"}; }
  [[nodiscard]] virtual CudaCallResult graph_abort(std::uintptr_t) noexcept { return {CudaCallKind::failure,"graphs unsupported"}; }
  [[nodiscard]] virtual CudaCallResult graph_launch(std::uintptr_t, std::uintptr_t) noexcept { return {CudaCallKind::failure,"graphs unsupported"}; }
  [[nodiscard]] virtual CudaCallResult graph_destroy(std::uintptr_t) noexcept { return {CudaCallKind::failure,"graphs unsupported"}; }
};

}  // namespace mirage::model_runtime_candidate::cuda
