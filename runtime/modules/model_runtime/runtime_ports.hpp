#pragma once

#include "mirage/package_runtime.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace mirage::model_runtime_candidate {

enum class MemoryKind : std::uint8_t {
  device,
  host_mapped,
};

struct MemoryRegion {
  void* device{nullptr};
  void* host{nullptr};
  std::size_t bytes{0};
  std::size_t alignment{0};
  std::uintptr_t handle{0};
};

using StreamHandle = std::uintptr_t;
using EventHandle = std::uintptr_t;
using GraphHandle = std::uintptr_t;

enum class WaitResult : std::uint8_t {
  complete,
  cancelled,
  failure,
};

class PlatformError final : public std::runtime_error {
 public:
  explicit PlatformError(std::string message) : std::runtime_error(std::move(message)) {}
};

// Internal seam. A production adapter owns CUDA allocations/streams/events;
// the synthetic adapter owns ordinary memory. All allocation methods are used
// only while ModelRuntime is activating, never from ModelSession::run().
class ExecutionPlatform {
 public:
  virtual ~ExecutionPlatform() = default;

  [[nodiscard]] virtual MemoryRegion allocate(MemoryKind kind,
                                              std::size_t bytes,
                                              std::size_t alignment) = 0;
  virtual void release(MemoryRegion region) noexcept = 0;
  [[nodiscard]] virtual StreamHandle create_stream() = 0;
  // A stream whose work the device schedules ahead of default-priority
  // streams (side forks). Platforms without priorities return create_stream().
  [[nodiscard]] virtual StreamHandle create_priority_stream() { return create_stream(); }
  virtual void destroy_stream(StreamHandle stream) noexcept = 0;
  [[nodiscard]] virtual EventHandle create_event() = 0;
  virtual void destroy_event(EventHandle event) noexcept = 0;
  virtual void zero(void* device, std::size_t bytes, StreamHandle stream) = 0;
  virtual void record(EventHandle event, StreamHandle stream) = 0;
  [[nodiscard]] virtual WaitResult wait(
      EventHandle event, const std::atomic_bool& cancelled) = 0;

  // Must not return until no submitted operation can still reference session
  // storage. This is the cleanup path after a launch/record/wait failure.
  virtual void quiesce(StreamHandle stream) noexcept = 0;
  // Optional device-side ordering between streams: work submitted to `stream`
  // after this call waits for `event`'s latest record. Used by side forks.
  [[nodiscard]] virtual bool supports_stream_wait() const noexcept { return false; }
  virtual void stream_wait(StreamHandle, EventHandle) {
    throw PlatformError("stream waits are unsupported");
  }
  // Optional native prepared execution. Capture/instantiate/upload are
  // activation operations; graph launch enqueues only. Defaults stay unsupported.
  [[nodiscard]] virtual bool supports_graphs() const noexcept { return false; }
  virtual void begin_graph(StreamHandle) { throw PlatformError("native graphs are unsupported"); }
  [[nodiscard]] virtual GraphHandle finish_graph(StreamHandle) { throw PlatformError("native graphs are unsupported"); }
  virtual void abort_graph(StreamHandle) noexcept {}
  virtual void launch_graph(GraphHandle, StreamHandle) { throw PlatformError("native graphs are unsupported"); }
  virtual void destroy_graph(GraphHandle) noexcept {}
};

enum class ExpertStoreErrorCode : std::uint8_t {
  unsupported_contract,
  resource_exhausted,
  unavailable_expert,
  io_failure,
  stale_generation,
  launch_failure,
  cancelled,
  shutting_down,
};

// Immutable facts owned by an activated Expert pool. PackageRuntime adapters
// derive these from PackageRuntime::contract(); callers never restate package
// identity.
struct ExpertStoreContract {
  std::string_view kernel_id;
  std::string_view target_sm;
  std::string_view quantization_id;
  std::size_t block_alignment{0};
  std::size_t block_bytes{0};
  std::size_t workspace_bytes_per_token{0};
  std::size_t workspace_max_tokens{0};
  std::size_t session_capacity{0};
  bool supports_routed_launch{false};
};

class ExpertStoreError final : public std::runtime_error {
 public:
  ExpertStoreError(ExpertStoreErrorCode code, std::string message)
      : std::runtime_error(std::move(message)), code_(code) {}

  [[nodiscard]] ExpertStoreErrorCode code() const noexcept { return code_; }

 private:
  ExpertStoreErrorCode code_;
};

// Logical dispatch plus borrowed, preallocated scratch. The Runtime validates
// Router IDs and stable-unique demand, but does not construct Block pointers.
// A local store uses binding/lookup scratch; a remote store transports logical
// routes and returns the completed tensor, never remote CUDA addresses.
struct RoutedDispatch {
  ResidentLaunchV1 launch;
  const RoutedDomainDescriptorV1* domain;
  std::span<const std::uint32_t> route_ids;
  std::span<const ExpertKey> demand;
  std::span<RoutedExpertBindingV1> binding_scratch;
  std::span<std::size_t> lookup_scratch;
  std::size_t workspace_bytes;
};

// Internal adapter seam over PackageRuntime. Each ModelSession owns one stable
// slot. dispatch/release must not allocate after construction. All resources
// backing an enqueued launch remain owned until Runtime completes or quiesces
// its stream and calls release. A failed remote dispatch must quarantine its
// connection and discard partial results; resetting a session is not a retry.
class ExpertStorePort {
 public:
  virtual ~ExpertStorePort() = default;

  [[nodiscard]] virtual ExpertStoreContract contract() const noexcept = 0;
  virtual void validate_routed_node(
      const ResidentNodeDescriptorV1& node,
      const RoutedDomainDescriptorV1& domain) const = 0;
  // Optional prepared device-route path. begin_step follows successful session
  // checks, with prior work already retired; default stores do nothing. A true
  // try result enqueues the complete operation without reading host route IDs.
  // A false result must leave the stream unchanged so normal exact demand can
  // run. complete_step is called only after stream completion and must reject
  // any sticky device failure before ModelRuntime commits the step/output.
  virtual void begin_step(std::size_t, StreamHandle, bool graph_replay = false) {
    static_cast<void>(graph_replay);
  }
  [[nodiscard]] virtual bool try_dispatch_resident(
      std::size_t, const ResidentLaunchV1&, const RoutedDomainDescriptorV1&,
      const std::atomic_bool&) { return false; }
  virtual void complete_step(std::size_t) {}
  virtual void dispatch_routed(std::size_t session_slot,
                               const RoutedDispatch& request,
                               const std::atomic_bool& cancelled) = 0;
  virtual void release(std::size_t session_slot) noexcept = 0;
  virtual void shutdown() noexcept = 0;
};

}  // namespace mirage::model_runtime_candidate
