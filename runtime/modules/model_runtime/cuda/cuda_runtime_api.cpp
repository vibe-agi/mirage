#include "cuda_runtime_api.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <unistd.h>

namespace mirage::model_runtime_candidate::cuda {
namespace {

[[nodiscard]] CudaCallResult result(const cudaError_t error,
                                    const bool allow_not_ready = false) noexcept {
  if (error == cudaSuccess) return {};
  if (allow_not_ready && error == cudaErrorNotReady) {
    return {CudaCallKind::not_ready, cudaGetErrorString(error)};
  }
  return {CudaCallKind::failure, cudaGetErrorString(error)};
}

[[nodiscard]] cudaStream_t stream_from(const std::uintptr_t handle) noexcept {
  return reinterpret_cast<cudaStream_t>(handle);
}

[[nodiscard]] cudaEvent_t event_from(const std::uintptr_t handle) noexcept {
  return reinterpret_cast<cudaEvent_t>(handle);
}

class RuntimeCudaApi final : public CudaApi {
 public:
  explicit RuntimeCudaApi(const HostMemoryPolicy policy) noexcept : policy_(policy) {}

  CudaCallResult initialize() noexcept override {
    registered_ready_ = false;
    if (policy_ != HostMemoryPolicy::pinned && policy_ != HostMemoryPolicy::registered) {
      return {CudaCallKind::failure, "unknown CUDA host-memory policy"};
    }
    unsigned int flags = 0;
    if (const auto status = result(cudaGetDeviceFlags(&flags));
        status.kind != CudaCallKind::success) {
      return status;
    }
    if ((flags & cudaDeviceMapHost) == 0) {
      if (const auto status = result(cudaSetDeviceFlags(flags | cudaDeviceMapHost));
          status.kind != CudaCallKind::success) {
        return status;
      }
    }
    const auto initialized = result(cudaFree(nullptr));
    if (initialized.kind != CudaCallKind::success || policy_ == HostMemoryPolicy::pinned) return initialized;
    int device = 0, supported = 0;
    if (const auto status = result(cudaGetDevice(&device)); status.kind != CudaCallKind::success) return status;
    if (const auto status = result(cudaDeviceGetAttribute(&supported, cudaDevAttrHostRegisterSupported, device));
        status.kind != CudaCallKind::success) return status;
    if (supported != 1) return {CudaCallKind::failure, "CUDA host registration is unsupported"};
    const auto page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0 || static_cast<unsigned long>(page) < sizeof(void*) ||
        (static_cast<unsigned long>(page) & (static_cast<unsigned long>(page) - 1)) != 0) {
      return {CudaCallKind::failure, "invalid host page alignment"};
    }
    page_bytes_ = static_cast<std::size_t>(page);
    registered_ready_ = true;
    return {};
  }

  CudaCallResult device_allocate(void** pointer,
                                 const std::size_t bytes) noexcept override {
    return result(cudaMalloc(pointer, bytes));
  }

  CudaCallResult device_release(void* pointer) noexcept override {
    return result(cudaFree(pointer));
  }

  CudaCallResult host_allocate(void** pointer,
                               const std::size_t bytes) noexcept override {
    if (policy_ == HostMemoryPolicy::pinned) return result(cudaHostAlloc(pointer, bytes, cudaHostAllocMapped));
    if (pointer) *pointer = nullptr;
    if (!pointer || policy_ != HostMemoryPolicy::registered || !registered_ready_ || bytes == 0) {
      return {CudaCallKind::failure, "registered host allocation requires successful initialization and positive size"};
    }
    if (bytes > std::numeric_limits<std::size_t>::max() - (page_bytes_ - 1)) {
      return {CudaCallKind::failure, "registered host allocation size overflows"};
    }
    const auto rounded = (bytes + page_bytes_ - 1) & ~(page_bytes_ - 1);
    void* memory = nullptr;
    if (::posix_memalign(&memory, page_bytes_, rounded) != 0) {
      return {CudaCallKind::failure, "page-aligned host allocation failed"};
    }
    const auto registered = result(cudaHostRegister(memory, rounded, cudaHostRegisterMapped));
    if (registered.kind != CudaCallKind::success) {
      ::free(memory);
      return registered;
    }
    *pointer = memory;
    return {};
  }

  CudaCallResult host_device_pointer(void** device,
                                     void* host) noexcept override {
    return result(cudaHostGetDevicePointer(device, host, 0));
  }

  CudaCallResult host_release(void* pointer) noexcept override {
    if (policy_ == HostMemoryPolicy::pinned) return result(cudaFreeHost(pointer));
    if (policy_ != HostMemoryPolicy::registered || !pointer) {
      return {CudaCallKind::failure, "invalid registered host release"};
    }
    const auto unregistered = result(cudaHostUnregister(pointer));
    // Failed unregistration still owns CUDA-visible memory. Do not free it
    // beneath the GPU; the platform's existing cleanup policy handles failure.
    if (unregistered.kind != CudaCallKind::success) return unregistered;
    ::free(pointer);
    return {};
  }

  CudaCallResult stream_create(std::uintptr_t* stream) noexcept override {
    cudaStream_t native = nullptr;
    const auto status = result(
        cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking));
    if (status.kind == CudaCallKind::success) {
      *stream = reinterpret_cast<std::uintptr_t>(native);
    }
    return status;
  }

  CudaCallResult stream_create_high_priority(std::uintptr_t* stream) noexcept override {
    int least = 0, greatest = 0;
    auto status = result(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    if (status.kind != CudaCallKind::success) return status;
    cudaStream_t native = nullptr;
    status = result(cudaStreamCreateWithPriority(&native, cudaStreamNonBlocking, greatest));
    if (status.kind == CudaCallKind::success) {
      *stream = reinterpret_cast<std::uintptr_t>(native);
    }
    return status;
  }

  CudaCallResult stream_destroy(const std::uintptr_t stream) noexcept override {
    return result(cudaStreamDestroy(stream_from(stream)));
  }

  CudaCallResult event_create(std::uintptr_t* event) noexcept override {
    cudaEvent_t native = nullptr;
    const auto status =
        result(cudaEventCreateWithFlags(&native, cudaEventDisableTiming));
    if (status.kind == CudaCallKind::success) {
      *event = reinterpret_cast<std::uintptr_t>(native);
    }
    return status;
  }

  CudaCallResult event_destroy(const std::uintptr_t event) noexcept override {
    return result(cudaEventDestroy(event_from(event)));
  }

  CudaCallResult memset_async(void* device, const int value,
                              const std::size_t bytes,
                              const std::uintptr_t stream) noexcept override {
    return result(cudaMemsetAsync(device, value, bytes, stream_from(stream)));
  }

  CudaCallResult event_record(const std::uintptr_t event,
                              const std::uintptr_t stream) noexcept override {
    return result(cudaEventRecord(event_from(event), stream_from(stream)));
  }

  CudaCallResult event_query(const std::uintptr_t event) noexcept override {
    return result(cudaEventQuery(event_from(event)), true);
  }

  CudaCallResult stream_synchronize(
      const std::uintptr_t stream) noexcept override {
    return result(cudaStreamSynchronize(stream_from(stream)));
  }

  bool supports_stream_wait() const noexcept override { return true; }
  CudaCallResult stream_wait_event(const std::uintptr_t stream,
                                   const std::uintptr_t event) noexcept override {
    return result(cudaStreamWaitEvent(stream_from(stream), event_from(event), 0));
  }

#ifdef MIRAGE_CUDA_GRAPH_RUNTIME
  bool supports_graphs() const noexcept override { return true; }
  CudaCallResult graph_begin(std::uintptr_t stream) noexcept override {
    return result(cudaStreamBeginCapture(stream_from(stream), cudaStreamCaptureModeThreadLocal));
  }
  CudaCallResult graph_finish(std::uintptr_t stream, std::uintptr_t* output) noexcept override {
    *output = 0;
    cudaGraph_t graph = nullptr;
    const auto ended = cudaStreamEndCapture(stream_from(stream), &graph);
    if (ended != cudaSuccess) {
      if (graph && cudaGraphDestroy(graph) != cudaSuccess) std::terminate();
      return result(ended);
    }
    cudaGraphExec_t executable = nullptr;
    // Kernel nodes keep the priority of the stream they were captured from
    // (default-priority streams give the default, as without the flag).
    const auto created = cudaGraphInstantiateWithFlags(
        &executable, graph, cudaGraphInstantiateFlagUseNodePriority);
    // A failed destruction cannot be reported as recoverable: ownership of
    // the captured Graph is no longer provably retired, nor safe to retry.
    if (cudaGraphDestroy(graph) != cudaSuccess) std::terminate();
    if (created != cudaSuccess) {
      if (executable && cudaGraphExecDestroy(executable) != cudaSuccess) std::terminate();
      return result(created);
    }
    const auto uploaded = cudaGraphUpload(executable, stream_from(stream));
    const auto drained = cudaStreamSynchronize(stream_from(stream));
    if (uploaded != cudaSuccess || drained != cudaSuccess) {
      if (cudaGraphExecDestroy(executable) != cudaSuccess) std::terminate();
      return result(uploaded != cudaSuccess ? uploaded : drained);
    }
    *output = reinterpret_cast<std::uintptr_t>(executable);
    return {};
  }
  CudaCallResult graph_abort(std::uintptr_t stream) noexcept override {
    cudaGraph_t graph = nullptr;
    const auto ended = cudaStreamEndCapture(stream_from(stream), &graph);
    if (graph && cudaGraphDestroy(graph) != cudaSuccess) std::terminate();
    if (ended == cudaSuccess || ended == cudaErrorStreamCaptureInvalidated) return {};
    return result(ended);
  }
  CudaCallResult graph_launch(std::uintptr_t graph, std::uintptr_t stream) noexcept override {
    return result(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(graph), stream_from(stream)));
  }
  CudaCallResult graph_destroy(std::uintptr_t graph) noexcept override {
    return result(cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(graph)));
  }
#endif

 private:
  const HostMemoryPolicy policy_;
  std::size_t page_bytes_{0};
  bool registered_ready_{false};
};

}  // namespace

std::shared_ptr<CudaApi> make_cuda_runtime_api() {
  return make_cuda_runtime_api(HostMemoryPolicy::pinned);
}

std::shared_ptr<CudaApi> make_cuda_runtime_api(const HostMemoryPolicy policy) {
  return std::make_shared<RuntimeCudaApi>(policy);
}

}  // namespace mirage::model_runtime_candidate::cuda
