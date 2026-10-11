#include "cuda_execution_platform.hpp"

#include <exception>
#include <limits>
#include <string>
#include <thread>
#include <utility>

namespace mirage::model_runtime_candidate::cuda {
namespace {

[[nodiscard]] bool is_power_of_two(const std::size_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

[[noreturn]] void fail(const char* operation, const CudaCallResult result) {
  std::string message(operation);
  if (result.detail != nullptr && result.detail[0] != '\0') {
    message += ": ";
    message += result.detail;
  }
  throw PlatformError(std::move(message));
}

void require_success(const char* operation, const CudaCallResult result) {
  if (result.kind != CudaCallKind::success) fail(operation, result);
}

[[nodiscard]] std::size_t allocation_bytes(const std::size_t bytes,
                                           const std::size_t alignment) {
  if (!is_power_of_two(alignment)) {
    throw PlatformError("CUDA allocation alignment is not a power of two");
  }
  const auto padding = alignment - 1;
  if (bytes > std::numeric_limits<std::size_t>::max() - padding) {
    throw PlatformError("CUDA allocation size overflows size_t");
  }
  return bytes + padding;
}

[[nodiscard]] void* aligned_pointer(void* base,
                                    const std::size_t alignment) {
  const auto address = reinterpret_cast<std::uintptr_t>(base);
  const auto padding = alignment - 1;
  if (address > std::numeric_limits<std::uintptr_t>::max() - padding) {
    throw PlatformError("CUDA allocation address alignment overflows uintptr_t");
  }
  return reinterpret_cast<void*>((address + padding) & ~padding);
}

[[noreturn]] void cleanup_failure() noexcept { std::terminate(); }

}  // namespace

CudaExecutionPlatform::CudaExecutionPlatform(std::shared_ptr<CudaApi> api)
    : api_(std::move(api)) {
  if (api_ == nullptr) {
    throw PlatformError("CUDA API adapter is absent");
  }
  require_success("CUDA context initialization", api_->initialize());
}

MemoryRegion CudaExecutionPlatform::allocate(const MemoryKind kind,
                                             const std::size_t bytes,
                                             const std::size_t alignment) {
  const auto requested = allocation_bytes(bytes, alignment);
  if (bytes == 0) return MemoryRegion{};
  if (kind == MemoryKind::host_mapped) {
    void* host_base = nullptr;
    const auto host_result = api_->host_allocate(&host_base, requested);
    if (host_result.kind != CudaCallKind::success || host_base == nullptr) {
      if (host_base != nullptr &&
          api_->host_release(host_base).kind != CudaCallKind::success) {
        cleanup_failure();
      }
      fail("CUDA mapped-host allocation", host_result);
    }
    void* device_base = nullptr;
    const auto map_result =
        api_->host_device_pointer(&device_base, host_base);
    if (map_result.kind != CudaCallKind::success || device_base == nullptr) {
      if (api_->host_release(host_base).kind != CudaCallKind::success) {
        cleanup_failure();
      }
      fail("CUDA mapped-host device alias", map_result);
    }
    void* host_aligned = nullptr;
    try {
      host_aligned = aligned_pointer(host_base, alignment);
    } catch (...) {
      if (api_->host_release(host_base).kind != CudaCallKind::success) {
        cleanup_failure();
      }
      throw;
    }
    const auto offset = static_cast<std::size_t>(
        static_cast<std::byte*>(host_aligned) -
        static_cast<std::byte*>(host_base));
    auto* const device_aligned = static_cast<std::byte*>(device_base) + offset;
    if (reinterpret_cast<std::uintptr_t>(device_aligned) % alignment != 0) {
      if (api_->host_release(host_base).kind != CudaCallKind::success) {
        cleanup_failure();
      }
      throw PlatformError(
          "CUDA host/device aliases cannot satisfy their shared alignment");
    }
    active_host_allocations_.fetch_add(1, std::memory_order_relaxed);
    active_host_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return MemoryRegion{device_aligned,
                        host_aligned,
                        bytes,
                        alignment,
                        reinterpret_cast<std::uintptr_t>(host_base)};
  }
  if (kind != MemoryKind::device) {
    throw PlatformError("CUDA allocation received an unknown memory kind");
  }
  void* base = nullptr;
  const auto result = api_->device_allocate(&base, requested);
  if (result.kind != CudaCallKind::success || base == nullptr) {
    if (base != nullptr &&
        api_->device_release(base).kind != CudaCallKind::success) {
      cleanup_failure();
    }
    fail("CUDA device allocation", result);
  }
  void* aligned = nullptr;
  try {
    aligned = aligned_pointer(base, alignment);
  } catch (...) {
    if (api_->device_release(base).kind != CudaCallKind::success) {
      cleanup_failure();
    }
    throw;
  }
  active_device_allocations_.fetch_add(1, std::memory_order_relaxed);
  active_device_bytes_.fetch_add(bytes, std::memory_order_relaxed);
  return MemoryRegion{aligned,
                      nullptr,
                      bytes,
                      alignment,
                      reinterpret_cast<std::uintptr_t>(base)};
}

void CudaExecutionPlatform::release(const MemoryRegion region) noexcept {
  if (region.handle == 0) return;
  if (region.host != nullptr) {
    if (api_->host_release(reinterpret_cast<void*>(region.handle)).kind !=
        CudaCallKind::success) {
      cleanup_failure();
    }
    active_host_allocations_.fetch_sub(1, std::memory_order_relaxed);
    active_host_bytes_.fetch_sub(region.bytes, std::memory_order_relaxed);
    return;
  }
  if (api_->device_release(reinterpret_cast<void*>(region.handle)).kind !=
      CudaCallKind::success) {
    cleanup_failure();
  }
  active_device_allocations_.fetch_sub(1, std::memory_order_relaxed);
  active_device_bytes_.fetch_sub(region.bytes, std::memory_order_relaxed);
}

StreamHandle CudaExecutionPlatform::create_priority_stream() {
  StreamHandle stream = 0;
  const auto result = api_->stream_create_high_priority(&stream);
  if (result.kind != CudaCallKind::success || stream == 0) {
    if (stream != 0 &&
        api_->stream_destroy(stream).kind != CudaCallKind::success) {
      cleanup_failure();
    }
    fail("CUDA priority stream creation", result);
  }
  active_streams_.fetch_add(1, std::memory_order_relaxed);
  return stream;
}

StreamHandle CudaExecutionPlatform::create_stream() {
  StreamHandle stream = 0;
  const auto result = api_->stream_create(&stream);
  if (result.kind != CudaCallKind::success || stream == 0) {
    if (stream != 0 &&
        api_->stream_destroy(stream).kind != CudaCallKind::success) {
      cleanup_failure();
    }
    fail("CUDA stream creation", result);
  }
  active_streams_.fetch_add(1, std::memory_order_relaxed);
  return stream;
}

void CudaExecutionPlatform::destroy_stream(const StreamHandle stream) noexcept {
  if (stream == 0) return;
  if (api_->stream_destroy(stream).kind != CudaCallKind::success) {
    cleanup_failure();
  }
  active_streams_.fetch_sub(1, std::memory_order_relaxed);
}

EventHandle CudaExecutionPlatform::create_event() {
  EventHandle event = 0;
  const auto result = api_->event_create(&event);
  if (result.kind != CudaCallKind::success || event == 0) {
    if (event != 0 && api_->event_destroy(event).kind != CudaCallKind::success) {
      cleanup_failure();
    }
    fail("CUDA event creation", result);
  }
  active_events_.fetch_add(1, std::memory_order_relaxed);
  return event;
}

void CudaExecutionPlatform::destroy_event(const EventHandle event) noexcept {
  if (event == 0) return;
  if (api_->event_destroy(event).kind != CudaCallKind::success) {
    cleanup_failure();
  }
  active_events_.fetch_sub(1, std::memory_order_relaxed);
}

void CudaExecutionPlatform::zero(void* device, const std::size_t bytes,
                                 const StreamHandle stream) {
  if (bytes == 0) return;
  if (device == nullptr || stream == 0) {
    throw PlatformError("CUDA memset received an invalid buffer or stream");
  }
  require_success("CUDA asynchronous memset",
                  api_->memset_async(device, 0, bytes, stream));
}

void CudaExecutionPlatform::record(const EventHandle event,
                                   const StreamHandle stream) {
  if (event == 0 || stream == 0) {
    throw PlatformError("CUDA event record received an invalid handle");
  }
  require_success("CUDA event record", api_->event_record(event, stream));
}

WaitResult CudaExecutionPlatform::wait(
    const EventHandle event, const std::atomic_bool& cancelled) {
  if (event == 0) return WaitResult::failure;
  for (;;) {
    if (cancelled.load(std::memory_order_acquire)) {
      return WaitResult::cancelled;
    }
    const auto result = api_->event_query(event);
    switch (result.kind) {
      case CudaCallKind::success:
        return WaitResult::complete;
      case CudaCallKind::not_ready:
        std::this_thread::yield();
        break;
      case CudaCallKind::failure:
        return WaitResult::failure;
      default:
        return WaitResult::failure;
    }
  }
}

void CudaExecutionPlatform::quiesce(const StreamHandle stream) noexcept {
  if (stream == 0) return;
  if (api_->stream_synchronize(stream).kind != CudaCallKind::success) {
    // ExecutionPlatform promises not to return while submitted work can still
    // reference session storage. Continuing after a synchronization failure
    // would violate that ownership guarantee, so the only fail-closed outcome
    // available through its noexcept interface is process termination.
    cleanup_failure();
  }
}

CudaExecutionPlatformSnapshot CudaExecutionPlatform::snapshot() const noexcept {
  return CudaExecutionPlatformSnapshot{
      active_device_allocations_.load(std::memory_order_relaxed),
      active_host_allocations_.load(std::memory_order_relaxed),
      active_device_bytes_.load(std::memory_order_relaxed),
      active_host_bytes_.load(std::memory_order_relaxed),
      active_streams_.load(std::memory_order_relaxed),
      active_events_.load(std::memory_order_relaxed),
      active_graphs_.load(std::memory_order_relaxed),
  };
}

bool CudaExecutionPlatform::supports_stream_wait() const noexcept {
  return api_->supports_stream_wait();
}

void CudaExecutionPlatform::stream_wait(const StreamHandle stream, const EventHandle event) {
  if (stream == 0 || event == 0 || !supports_stream_wait()) {
    throw PlatformError("invalid/unsupported CUDA stream wait");
  }
  require_success("CUDA stream wait", api_->stream_wait_event(stream, event));
}

bool CudaExecutionPlatform::supports_graphs() const noexcept { return api_->supports_graphs(); }
void CudaExecutionPlatform::begin_graph(StreamHandle stream) {
  if(!stream || !supports_graphs())throw PlatformError("invalid/unsupported graph capture");
  require_success("begin graph capture",api_->graph_begin(stream));
}
GraphHandle CudaExecutionPlatform::finish_graph(StreamHandle stream) {
  GraphHandle graph{};
  require_success("finish graph capture",api_->graph_finish(stream,&graph));
  if(!graph)throw PlatformError("graph capture returned no owned executable");
  active_graphs_.fetch_add(1,std::memory_order_relaxed);return graph;
}
void CudaExecutionPlatform::abort_graph(StreamHandle stream) noexcept {
  if(api_->graph_abort(stream).kind!=CudaCallKind::success)cleanup_failure();
}
void CudaExecutionPlatform::launch_graph(GraphHandle graph,StreamHandle stream) {
  if(!graph || !stream)throw PlatformError("invalid prepared graph launch");
  require_success("launch graph",api_->graph_launch(graph,stream));
}
void CudaExecutionPlatform::destroy_graph(GraphHandle graph) noexcept {
  if(!graph)return;
  if(api_->graph_destroy(graph).kind!=CudaCallKind::success)cleanup_failure();
  active_graphs_.fetch_sub(1,std::memory_order_relaxed);
}

}  // namespace mirage::model_runtime_candidate::cuda
