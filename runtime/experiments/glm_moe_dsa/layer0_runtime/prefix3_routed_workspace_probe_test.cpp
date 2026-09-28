// Host-only external native-launch / asynchronous-copy seam. No CUDA math.
#include "prefix3_routed_workspace_probe.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>

// External heap seam: the caller preallocates storage before observation.
bool forbid_workspace_probe_heap{};
void* operator new(std::size_t bytes) {
  if (forbid_workspace_probe_heap) throw std::bad_alloc();
  if (auto* result = std::malloc(bytes == 0 ? 1 : bytes)) return result;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_workspace_probe_heap) throw std::bad_alloc();
  void* result{};
  if (::posix_memalign(&result, static_cast<std::size_t>(alignment), bytes == 0 ? 1 : bytes) == 0)
    return result;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) {
  return ::operator new(bytes, alignment);
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }

namespace p = mirage::experiments::prefix3_routed_workspace_probe;
using namespace mirage;
namespace {
void require(const bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

struct Command {
  void* destination{};
  const void* source{};
  std::size_t bytes{};
  void* stream{};
};
std::array<Command, 3> queue{};
std::size_t queued{}, copy_attempts{}, fail_copy_at{};

bool enqueue_copy(void* destination, const void* source, std::size_t bytes,
                  void* stream) noexcept {
  if (++copy_attempts == fail_copy_at || queued == queue.size()) return false;
  queue[queued++] = {destination, source, bytes, stream};
  return true;
}

std::int32_t external_native_launch(void*, const RoutedExpertLaunchV1* request) {
  require(queued < queue.size(), "external stream queue exhausted");
  queue[queued++] = {request->workspace, nullptr, 115'200, request->stream};
  return 0;
}

void drain() {
  for (std::size_t i = 0; i < queued; ++i) {
    const auto& command = queue[i];
    if (command.source != nullptr) {
      std::memcpy(command.destination, command.source, command.bytes);
    } else {
      auto* destination = static_cast<std::byte*>(command.destination);
      std::memset(destination, 0x2a, 16'640);
      std::memset(destination + 16'640, 0x7f, 256);  // undefined gap sentinel
      if (command.bytes == 115'200)
        std::memset(destination + 16'896, 0x3c, 98'304);
    }
  }
  queued = 0;
}

struct Fixture {
  static constexpr std::size_t workspace_size = 12'582'912;
  std::byte* workspace = static_cast<std::byte*>(
      ::operator new(workspace_size, std::align_val_t{256}));
  std::array<std::byte, 114'976> host{};
  ResidentNodeDescriptorV1 node{"layer.3.routed_expert",
      "glm_moe_dsa.fp8_routed_expert.v1", "sm_121", workspace_size, 256,
      nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0};
  RoutedExpertLaunchV1 request{};

  Fixture() {
    std::memset(workspace, 0x18, workspace_size);
    host.fill(std::byte{0xee});
    request.descriptor = &node;
    request.workspace = workspace;
    request.workspace_bytes = workspace_size;
    request.tokens = 1;
    request.position = 0;
    request.session_id = 7;
    request.stream = reinterpret_cast<void*>(0x1000);
    queued = copy_attempts = fail_copy_at = 0;
  }
  ~Fixture() { ::operator delete(workspace, std::align_val_t{256}); }
  Fixture(const Fixture&) = delete;
  Fixture& operator=(const Fixture&) = delete;
  std::span<std::byte> pinned() { return std::span<std::byte>{host}.subspan(16, 114'944); }
};

struct SharedFixture {
  alignas(256) std::array<std::byte, 16'896> workspace{};
  std::array<std::byte, 16'672> host{};
  ResidentNodeDescriptorV1 node{"layer.3.shared_expert",
      "glm_moe_dsa.fp8_shared_expert.v1", "sm_121", 16'896, 256,
      nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0};
  ResidentLaunchV1 request{};

  SharedFixture() {
    workspace.fill(std::byte{0x18});
    host.fill(std::byte{0xee});
    request.descriptor = &node;
    request.workspace = workspace.data();
    request.tokens = 1;
    request.session_id = 7;
    request.position = 0;
    request.stream = reinterpret_cast<void*>(0x1000);
    queued = copy_attempts = fail_copy_at = 0;
  }
  std::span<std::byte> pinned() { return std::span<std::byte>{host}.subspan(16, 16'640); }
};

std::int32_t external_shared_launch(void*, const ResidentLaunchV1* request) {
  require(queued < queue.size(), "external shared stream queue exhausted");
  queue[queued++] = {request->workspace, nullptr, 16'896, request->stream};
  return 0;
}

bool filled(const std::span<const std::byte> bytes, const std::byte value) {
  return std::all_of(bytes.begin(), bytes.end(),
                     [value](const std::byte actual) { return actual == value; });
}

void observes_only_defined_bytes_after_native_work_on_the_caller_stream() {
  Fixture fixture;
  const auto status = external_native_launch(nullptr, &fixture.request);
  require(p::capture_after_launch(&fixture.request, status, fixture.pinned(),
                                  &enqueue_copy) == 0, "workspace observation rejected");
  require(copy_attempts == 2 && queued == 3, "not exactly two deferred copies");
  require(queue[1].source == fixture.workspace && queue[1].bytes == 16'640 &&
              queue[1].destination == fixture.host.data() + 16 &&
              queue[2].source == fixture.workspace + 16'896 &&
              queue[2].bytes == 98'304 &&
              queue[2].destination == fixture.host.data() + 16 + 16'640,
          "workspace span or diagnostic packing differs");
  for (const auto& command : queue)
    require(command.stream == fixture.request.stream, "caller stream changed");
  require(filled(fixture.host, std::byte{0xee}), "host was touched before caller drain");
  drain();
  require(filled(fixture.pinned().first(16'640), std::byte{0x2a}) &&
              filled(fixture.pinned().subspan(16'640), std::byte{0x3c}),
          "observation precedes native work or includes undefined padding");
  require(filled(std::span<const std::byte>{fixture.host}.first(16), std::byte{0xee}) &&
              filled(std::span<const std::byte>{fixture.host}.last(16), std::byte{0xee}),
          "host redzone modified");
}

void rejected_native_work_preserves_its_status_without_observation() {
  Fixture fixture;
  require(p::capture_after_launch(&fixture.request, -73, fixture.pinned(),
                                  &enqueue_copy) == -73,
          "native error status was replaced with diagnostic success");
  require(copy_attempts == 0 && queued == 0 && filled(fixture.host, std::byte{0xee}),
          "failed native work produced a workspace observation");
  require(p::capture_after_launch(nullptr, 29, {}, nullptr) == 29,
          "native failure unnecessarily dereferenced its invalid request");
}

void invalid_workspace_requests_are_rejected_before_any_copy() {
  for (int mutation = 0; mutation < 16; ++mutation) {
    Fixture fixture;
    switch (mutation) {
      case 0: fixture.request.workspace_bytes = 115'199; break;
      case 1: fixture.node.workspace_bytes = 115'199; break;
      case 2: --fixture.request.workspace_bytes; break;
      case 3: fixture.request.workspace = nullptr; break;
      case 4: fixture.request.stream = nullptr; break;
      case 5: fixture.request.tokens = 0; break;
      case 6: fixture.request.tokens = 2; break;
      case 7: fixture.request.descriptor = nullptr; break;
      case 8: fixture.node.operation_id = "layer.2.routed_expert"; break;
      case 9: fixture.node.kernel_id = "different.workspace.layout"; break;
      case 10: fixture.node.target_sm = "sm_120"; break;
      case 11: fixture.node.operation_id = nullptr; break;
      case 12: fixture.node.kernel_id = nullptr; break;
      case 13: fixture.node.target_sm = nullptr; break;
      case 14: fixture.node.workspace_alignment = 16; break;
      case 15:
        fixture.request.workspace = fixture.workspace + 16;
        fixture.node.workspace_bytes = fixture.request.workspace_bytes =
            Fixture::workspace_size - 16;
        break;
    }
    require(p::capture_after_launch(&fixture.request, 0, fixture.pinned(),
                                    &enqueue_copy) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
            "invalid post-native workspace request accepted");
    require(copy_attempts == 0 && queued == 0 && filled(fixture.host, std::byte{0xee}),
            "invalid request enqueued a partial capture");
  }
  Fixture fixture;
  require(p::capture_after_launch(nullptr, 0, fixture.pinned(), &enqueue_copy) ==
              static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
          "null successful request accepted");
  require(copy_attempts == 0, "null request enqueued copy");
}

void invalid_destinations_and_wrapped_ranges_are_rejected_before_any_copy() {
  for (int mutation = 0; mutation < 7; ++mutation) {
    Fixture fixture;
    auto host = fixture.pinned();
    auto copy = &enqueue_copy;
    switch (mutation) {
      case 0: host = host.first(114'943); break;
      case 1: host = std::span<std::byte>{fixture.host}.subspan(16, 114'945); break;
      case 2: host = {}; break;
      case 3: copy = nullptr; break;
      case 4: host = {fixture.workspace, 114'944}; break;
      case 5: host = {fixture.workspace + 16'896, 114'944}; break;
      case 6:
        fixture.request.workspace_bytes = std::numeric_limits<std::size_t>::max();
        break;
    }
    require(p::capture_after_launch(&fixture.request, 0, host, copy) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
            "invalid capture destination or wrapped range accepted");
    require(copy_attempts == 0 && queued == 0 && filled(fixture.host, std::byte{0xee}),
            "invalid destination enqueued a partial capture");
  }
}

void either_copy_failure_rejects_partial_capture_and_leaves_drain_to_the_caller() {
  for (std::size_t failure = 1; failure <= 2; ++failure) {
    Fixture fixture;
    fail_copy_at = failure;
    const auto native_status = external_native_launch(nullptr, &fixture.request);
    require(p::capture_after_launch(&fixture.request, native_status, fixture.pinned(),
                                    &enqueue_copy) ==
                static_cast<std::int32_t>(KernelStatusV1::launch_failure),
            "partial workspace capture reported success");
    require(copy_attempts == failure && queued == failure,
            "copy failure continued enqueueing work");
    require(filled(fixture.host, std::byte{0xee}), "helper drained or overwrote partial capture");
    drain();
    require(filled(fixture.pinned().first(16'640),
                   failure == 1 ? std::byte{0xee} : std::byte{0x2a}) &&
                filled(fixture.pinned().subspan(16'640), std::byte{0xee}),
            "partial failure bytes were silently completed or discarded");
  }
}

void observation_and_failure_paths_do_not_allocate() {
  for (int mode = 0; mode < 3; ++mode) {
    Fixture fixture;
    if (mode == 1) fixture.request.workspace_bytes = 115'199;
    if (mode == 2) fail_copy_at = 2;
    forbid_workspace_probe_heap = true;
    const auto status = p::capture_after_launch(&fixture.request, 0, fixture.pinned(), &enqueue_copy);
    forbid_workspace_probe_heap = false;
    const auto expected = mode == 0 ? KernelStatusV1::success :
        mode == 1 ? KernelStatusV1::invalid_launch : KernelStatusV1::launch_failure;
    require(status == static_cast<std::int32_t>(expected), "allocation-free path status differs");
    drain();
  }
}

void shared_observation_copies_the_complete_defined_prefix_after_native_work() {
  SharedFixture fixture;
  const auto status = external_shared_launch(nullptr, &fixture.request);
  require(p::capture_after_shared_launch(&fixture.request, status, fixture.pinned(),
                                         &enqueue_copy) == 0,
          "shared workspace observation rejected");
  require(copy_attempts == 1 && queued == 2 &&
              queue[1].source == fixture.workspace.data() && queue[1].bytes == 16'640 &&
              queue[1].destination == fixture.host.data() + 16 &&
              queue[0].stream == fixture.request.stream && queue[1].stream == fixture.request.stream,
          "shared diagnostic copy span or caller stream differs");
  require(filled(fixture.host, std::byte{0xee}), "shared host read/write before caller drain");
  drain();
  require(filled(fixture.pinned(), std::byte{0x2a}),
          "shared prefix copied before native work or includes undefined padding");
  require(filled(std::span<const std::byte>{fixture.host}.first(16), std::byte{0xee}) &&
              filled(std::span<const std::byte>{fixture.host}.last(16), std::byte{0xee}) &&
              filled(std::span<const std::byte>{fixture.workspace}.subspan(16'640), std::byte{0x7f}),
          "shared copy changed redzones or undefined tail");
}

void shared_native_failure_is_preserved_without_capture() {
  SharedFixture fixture;
  require(p::capture_after_shared_launch(&fixture.request, -41, fixture.pinned(),
                                         &enqueue_copy) == -41,
          "shared native error was replaced with observation success");
  require(p::capture_after_shared_launch(nullptr, 37, {}, nullptr) == 37,
          "shared error path unnecessarily dereferenced the request");
  require(copy_attempts == 0 && queued == 0 && filled(fixture.host, std::byte{0xee}),
          "failed shared work produced a capture");
}

void shared_invalid_identity_capacity_and_ranges_never_enqueue() {
  for (int mutation = 0; mutation < 22; ++mutation) {
    SharedFixture fixture;
    auto host = fixture.pinned();
    auto copy = &enqueue_copy;
    switch (mutation) {
      case 0: fixture.node.workspace_bytes = 16'639; break;
      case 1: fixture.node.workspace_bytes = 16'640; break;
      case 2: fixture.node.workspace_bytes = 16'895; break;
      case 3: fixture.node.workspace_bytes = 16'897; break;
      case 4: fixture.request.descriptor = nullptr; break;
      case 5: fixture.request.workspace = nullptr; break;
      case 6: fixture.request.stream = nullptr; break;
      case 7: fixture.request.tokens = 0; break;
      case 8: fixture.request.tokens = 2; break;
      case 9: fixture.node.operation_id = "layer.3.routed_expert"; break;
      case 10: fixture.node.kernel_id = "glm_moe_dsa.fp8_routed_expert.v1"; break;
      case 11: fixture.node.target_sm = "sm_120"; break;
      case 12: fixture.node.operation_id = nullptr; break;
      case 13: fixture.node.kernel_id = nullptr; break;
      case 14: fixture.node.target_sm = nullptr; break;
      case 15: fixture.node.workspace_alignment = 16; break;
      case 16: fixture.request.workspace = fixture.workspace.data() + 16; break;
      case 17: host = host.first(16'639); break;
      case 18: host = std::span<std::byte>{fixture.host}.subspan(16, 16'641); break;
      case 19: host = {}; break;
      case 20: copy = nullptr; break;
      case 21: host = std::span<std::byte>{fixture.workspace}.first(16'640); break;
    }
    require(p::capture_after_shared_launch(&fixture.request, 0, host, copy) ==
                static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
            "invalid shared descriptor or memory range accepted");
    require(copy_attempts == 0 && queued == 0 && filled(fixture.host, std::byte{0xee}),
            "invalid shared request enqueued capture");
  }
  SharedFixture fixture;
  require(p::capture_after_shared_launch(nullptr, 0, fixture.pinned(), &enqueue_copy) ==
              static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
          "null shared request accepted");
  // The ABI carries an opaque device address. This malformed address is never
  // dereferenced by the fake or used to construct a host span.
  fixture.request.workspace = reinterpret_cast<void*>(
      std::numeric_limits<std::uintptr_t>::max() - 255);
  require(p::capture_after_shared_launch(&fixture.request, 0, fixture.pinned(), &enqueue_copy) ==
              static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
          "wrapped shared device range accepted");
  require(copy_attempts == 0 && queued == 0, "wrapped shared range reached copy");
}

void shared_copy_failure_still_leaves_native_work_for_caller_drain() {
  SharedFixture fixture;
  fail_copy_at = 1;
  const auto status = external_shared_launch(nullptr, &fixture.request);
  require(p::capture_after_shared_launch(&fixture.request, status, fixture.pinned(), &enqueue_copy) ==
              static_cast<std::int32_t>(KernelStatusV1::launch_failure),
          "shared copy failure reported success");
  require(copy_attempts == 1 && queued == 1 && filled(fixture.host, std::byte{0xee}) &&
              filled(fixture.workspace, std::byte{0x18}),
          "failed shared capture drained native work or changed host bytes");
  drain();
  require(filled(fixture.host, std::byte{0xee}) &&
              filled(std::span<const std::byte>{fixture.workspace}.first(16'640), std::byte{0x2a}),
          "shared copy failure fabricated output or lost queued native work");
}

void shared_observation_and_failure_paths_do_not_allocate() {
  for (int mode = 0; mode < 3; ++mode) {
    SharedFixture fixture;
    if (mode == 1) fixture.node.workspace_bytes = 16'640;
    if (mode == 2) fail_copy_at = 1;
    forbid_workspace_probe_heap = true;
    const auto status = p::capture_after_shared_launch(&fixture.request, 0, fixture.pinned(), &enqueue_copy);
    forbid_workspace_probe_heap = false;
    const auto expected = mode == 0 ? KernelStatusV1::success :
        mode == 1 ? KernelStatusV1::invalid_launch : KernelStatusV1::launch_failure;
    require(status == static_cast<std::int32_t>(expected), "allocation-free shared path status differs");
    drain();
  }
}
}  // namespace

int main() {
  try {
    observes_only_defined_bytes_after_native_work_on_the_caller_stream();
    rejected_native_work_preserves_its_status_without_observation();
    invalid_workspace_requests_are_rejected_before_any_copy();
    invalid_destinations_and_wrapped_ranges_are_rejected_before_any_copy();
    either_copy_failure_rejects_partial_capture_and_leaves_drain_to_the_caller();
    observation_and_failure_paths_do_not_allocate();
    shared_observation_copies_the_complete_defined_prefix_after_native_work();
    shared_native_failure_is_preserved_without_capture();
    shared_invalid_identity_capacity_and_ranges_never_enqueue();
    shared_copy_failure_still_leaves_native_work_for_caller_drain();
    shared_observation_and_failure_paths_do_not_allocate();
    std::cout << "prefix3 Expert workspace probe tests passed: 11 groups\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "prefix3 routed workspace probe tests failed: " << error.what() << '\n';
    return 1;
  }
}
