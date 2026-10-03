// Actual production CudaApi and ExecutionPlatform, fake only the external SDK.
// These tests qualify host ownership/error propagation, not CUDA execution,
// Graph numerical correctness or recovery from an asynchronous device failure.
#include "cuda_runtime_api.hpp"
#include "cuda_execution_platform.hpp"
#include <cuda_runtime_api.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

namespace backend = mirage::model_runtime_candidate::cuda;
namespace {
struct Sdk {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(0x11000);
  cudaGraph_t graph = reinterpret_cast<cudaGraph_t>(0x22000);
  cudaGraphExec_t executable = reinterpret_cast<cudaGraphExec_t>(0x33000);
  bool stream_live{}, capturing{}, graph_live{}, executable_live{}, pending{};
  cudaError_t begin_error = cudaSuccess, end_error = cudaSuccess,
      instantiate_error = cudaSuccess, graph_destroy_error = cudaSuccess,
      upload_error = cudaSuccess, synchronize_error = cudaSuccess,
      launch_error = cudaSuccess, executable_destroy_error = cudaSuccess;
  bool graph_on_end_error{}, executable_on_instantiate_error{}, partial_upload{}, partial_launch{};
  unsigned begins{}, ends{}, instantiations{}, graph_destroys{}, uploads{},
      synchronizations{}, launches{}, executable_destroys{}, forbidden_allocations{};
} sdk;

void need(bool yes, const char* why) { if (!yes) throw std::runtime_error(why); }
void sdk_need(bool yes, const char* why) {
  if (!yes) { std::fprintf(stderr, "Graph SDK contract violation: %s\n", why); std::abort(); }
}
bool success(backend::CudaCallResult value) { return value.kind == backend::CudaCallKind::success; }
bool failure(backend::CudaCallResult value) {
  return value.kind == backend::CudaCallKind::failure && value.detail && *value.detail;
}
void reset_sdk() {
  need(!sdk.stream_live && !sdk.capturing && !sdk.graph_live && !sdk.executable_live && !sdk.pending,
       "previous case retained external Graph/stream ownership");
  sdk = {};
}
struct ApiFixture {
  std::shared_ptr<backend::CudaApi> api;
  std::uintptr_t stream{};
  ApiFixture() {
    reset_sdk();
    api = backend::make_cuda_runtime_api();
    need(success(api->initialize()) && api->supports_graphs(), "real Graph adapter was not enabled/initialized");
    need(success(api->stream_create(&stream)) && stream, "Graph fixture stream creation failed");
  }
  ~ApiFixture() {
    // Never hide leaked ownership with automatic graph destruction in the test.
    sdk_need(!sdk.capturing && !sdk.graph_live && !sdk.executable_live && !sdk.pending,
             "fixture retired before captured/executable Graph work");
    sdk_need(success(api->stream_destroy(stream)), "fixture stream retirement failed");
    sdk_need(sdk.forbidden_allocations == 0, "Graph path called standalone CUDA allocation operations");
  }
};

template<class Action>
void terminates(Action action, const char* why) {
  const auto child = ::fork();
  need(child >= 0, "fork failed");
  if (child == 0) {
    ::alarm(10); // A broken cleanup path must not leave the parent waiting forever.
    std::set_terminate([] { std::_Exit(86); });
    try { action(); }
    catch (...) { std::_Exit(87); } // An ordinary propagated exception is not fail-closed termination.
    std::_Exit(0);
  }
  int status{};
  pid_t waited;
  do { waited = ::waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
  need(waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 86, why);
}

void failed_captured_graph_retirement_is_fail_closed() {
  terminates([] {
    ApiFixture fixture;
    need(success(fixture.api->graph_begin(fixture.stream)), "capture begin failed");
    sdk.graph_destroy_error = cudaErrorUnknown;
    std::uintptr_t graph = 123;
    static_cast<void>(fixture.api->graph_finish(fixture.stream, &graph));
    // Do not let the fixture's leak assertion masquerade as the required
    // production terminate branch: returning at all is this regression's RED.
    std::_Exit(0);
  }, "captured Graph destruction failure returned instead of terminating");
}

void prepared_graph_is_uploaded_not_executed_and_remains_owned_until_retirement() {
  ApiFixture fixture;
  backend::CudaExecutionPlatform platform(fixture.api);
  need(platform.supports_graphs(), "real platform hid the enabled Graph adapter");
  platform.begin_graph(fixture.stream);
  const auto graph = platform.finish_graph(fixture.stream);
  need(graph == reinterpret_cast<std::uintptr_t>(sdk.executable) && !sdk.capturing && !sdk.graph_live &&
       sdk.executable_live && !sdk.pending && sdk.uploads == 1 && sdk.synchronizations == 1 && sdk.launches == 0 &&
       platform.snapshot().active_graphs == 1, "preparation executed work or lost uploaded Graph ownership");
  for (unsigned replay = 0; replay < 2; ++replay) {
    const auto completed = sdk.synchronizations;
    platform.launch_graph(graph, fixture.stream);
    need(sdk.pending && sdk.executable_live && sdk.synchronizations == completed &&
         platform.snapshot().active_graphs == 1, "Graph replay blocked or retired its reusable executable");
    platform.quiesce(fixture.stream);
    need(!sdk.pending, "caller completion did not retire submitted Graph work");
  }
  platform.destroy_graph(graph);
  need(!sdk.executable_live && platform.snapshot().active_graphs == 0 && sdk.graph_destroys == 1 &&
       sdk.executable_destroys == 1, "completed Graph did not retire exactly its captured/executable ownership");
}

void failed_begin_never_acquires_capture_ownership() {
  ApiFixture fixture;
  sdk.begin_error = cudaErrorUnknown;
  need(failure(fixture.api->graph_begin(fixture.stream)) && !sdk.capturing && !sdk.graph_live &&
       !sdk.executable_live && sdk.ends == 0, "failed begin acquired or silently aborted capture ownership");
  sdk.begin_error = cudaSuccess;
  need(success(fixture.api->graph_begin(fixture.stream)) && success(fixture.api->graph_abort(fixture.stream)),
       "begin failure left the stream unusable for a new capture");
}

void failed_end_capture_leaves_no_graph_and_ends_the_sequence() {
  for (const auto error : {cudaErrorStreamCaptureInvalidated, cudaErrorUnknown}) {
    ApiFixture fixture;
    need(success(fixture.api->graph_begin(fixture.stream)), "capture begin failed");
    sdk.end_error = error;
    std::uintptr_t graph = 123;
    need(failure(fixture.api->graph_finish(fixture.stream, &graph)) && graph == 0 && !sdk.capturing &&
         !sdk.graph_live && !sdk.executable_live && sdk.instantiations == 0 && sdk.uploads == 0,
         "failed EndCapture published a handle or proceeded with instantiation");
    sdk.end_error = cudaSuccess;
    need(success(fixture.api->graph_begin(fixture.stream)) && success(fixture.api->graph_abort(fixture.stream)),
         "failed EndCapture did not finish its capture sequence");
  }
}

void conservative_error_outputs_are_retired_without_publication() {
  // Invalidated capture always returns null. For another error, deliberately
  // exercise the adapter's conservative cleanup of a returned non-null handle;
  // this does not claim every CUDA error returns partial output ownership.
  {
    ApiFixture fixture;
    need(success(fixture.api->graph_begin(fixture.stream)), "capture begin failed");
    sdk.end_error = cudaErrorUnknown; sdk.graph_on_end_error = true;
    std::uintptr_t graph = 123;
    need(failure(fixture.api->graph_finish(fixture.stream, &graph)) && graph == 0 && !sdk.graph_live &&
         !sdk.executable_live && sdk.graph_destroys == 1 && sdk.instantiations == 0,
         "EndCapture error lost its returned captured Graph");
  }
  for (const bool returned_executable : {false, true}) {
    ApiFixture fixture;
    need(success(fixture.api->graph_begin(fixture.stream)), "capture begin failed");
    sdk.instantiate_error = cudaErrorMemoryAllocation;
    sdk.executable_on_instantiate_error = returned_executable;
    std::uintptr_t graph = 123;
    need(failure(fixture.api->graph_finish(fixture.stream, &graph)) && graph == 0 && !sdk.capturing &&
         !sdk.graph_live && !sdk.executable_live && sdk.graph_destroys == 1 &&
         sdk.executable_destroys == (returned_executable ? 1U : 0U) && sdk.uploads == 0,
         "failed instantiation retained captured/partial executable ownership or uploaded it");
  }
}

void failed_upload_is_drained_before_executable_retirement() {
  for (const bool partial : {false, true}) {
    ApiFixture fixture;
    need(success(fixture.api->graph_begin(fixture.stream)), "capture begin failed");
    sdk.upload_error = cudaErrorMemoryAllocation; sdk.partial_upload = partial;
    std::uintptr_t graph = 123;
    need(failure(fixture.api->graph_finish(fixture.stream, &graph)) && graph == 0 && !sdk.pending &&
         !sdk.graph_live && !sdk.executable_live && sdk.synchronizations == 1 && sdk.executable_destroys == 1,
         "failed/partially queued upload was not drained and retired without publication");
  }
}

void failed_upload_completion_is_not_published() {
  ApiFixture fixture;
  need(success(fixture.api->graph_begin(fixture.stream)), "capture begin failed");
  sdk.synchronize_error = cudaErrorUnknown;
  std::uintptr_t graph = 123;
  need(failure(fixture.api->graph_finish(fixture.stream, &graph)) && graph == 0 && !sdk.pending &&
       !sdk.graph_live && !sdk.executable_live && sdk.uploads == 1 && sdk.executable_destroys == 1,
       "failed upload completion was published or retained executable ownership");
}

void failed_replay_preserves_ownership_until_the_caller_quiesces() {
  for (const bool partial : {false, true}) {
    ApiFixture fixture;
    backend::CudaExecutionPlatform platform(fixture.api);
    platform.begin_graph(fixture.stream);
    const auto graph = platform.finish_graph(fixture.stream);
    sdk.launch_error = cudaErrorUnknown; sdk.partial_launch = partial;
    const auto completed = sdk.synchronizations;
    bool rejected = false;
    try { platform.launch_graph(graph, fixture.stream); }
    catch (const mirage::model_runtime_candidate::PlatformError&) { rejected = true; }
    need(rejected && sdk.pending == partial && sdk.executable_live && sdk.executable_destroys == 0 &&
         sdk.synchronizations == completed && platform.snapshot().active_graphs == 1,
         "failed/partially queued replay hid its error or prematurely released Graph ownership");
    platform.quiesce(fixture.stream);
    platform.destroy_graph(graph);
    need(!sdk.pending && !sdk.executable_live && platform.snapshot().active_graphs == 0,
         "failed replay could not retire after caller completion");
  }
}

void abort_ends_valid_and_invalidated_capture_without_instantiation() {
  for (const bool invalidated : {false, true}) {
    ApiFixture fixture;
    need(success(fixture.api->graph_begin(fixture.stream)), "capture begin failed");
    sdk.end_error = invalidated ? cudaErrorStreamCaptureInvalidated : cudaSuccess;
    need(success(fixture.api->graph_abort(fixture.stream)) && !sdk.capturing && !sdk.graph_live &&
         !sdk.executable_live && sdk.instantiations == 0 && sdk.uploads == 0 &&
         sdk.graph_destroys == (invalidated ? 0U : 1U), "abort retained capture ownership or instantiated it");
  }
  ApiFixture fixture;
  need(success(fixture.api->graph_begin(fixture.stream)), "capture begin failed");
  sdk.end_error = cudaErrorUnknown; sdk.graph_on_end_error = true;
  need(failure(fixture.api->graph_abort(fixture.stream)) && !sdk.capturing && !sdk.graph_live &&
       sdk.graph_destroys == 1, "unexpected abort failure was hidden or lost a returned Graph");
}

void remaining_failed_retirement_paths_are_fail_closed() {
  // Every child must reach production std::terminate, not a test assertion,
  // an ordinary exception, a signal, or accidental automatic fixture cleanup.
  terminates([] {
    ApiFixture fixture;
    need(success(fixture.api->graph_begin(fixture.stream)), "capture begin failed");
    sdk.end_error = cudaErrorUnknown; sdk.graph_on_end_error = true;
    sdk.graph_destroy_error = cudaErrorUnknown;
    std::uintptr_t graph{};
    static_cast<void>(fixture.api->graph_finish(fixture.stream, &graph)); std::_Exit(0);
  }, "failed EndCapture output retirement did not terminate");
  terminates([] {
    ApiFixture fixture;
    need(success(fixture.api->graph_begin(fixture.stream)), "capture begin failed");
    sdk.instantiate_error = cudaErrorMemoryAllocation; sdk.executable_on_instantiate_error = true;
    sdk.executable_destroy_error = cudaErrorUnknown;
    std::uintptr_t graph{};
    static_cast<void>(fixture.api->graph_finish(fixture.stream, &graph)); std::_Exit(0);
  }, "failed partial instantiation retirement did not terminate");
  terminates([] {
    ApiFixture fixture;
    need(success(fixture.api->graph_begin(fixture.stream)), "capture begin failed");
    sdk.upload_error = cudaErrorUnknown; sdk.partial_upload = true;
    sdk.executable_destroy_error = cudaErrorUnknown;
    std::uintptr_t graph{};
    static_cast<void>(fixture.api->graph_finish(fixture.stream, &graph)); std::_Exit(0);
  }, "failed upload cleanup retirement did not terminate");
  terminates([] {
    ApiFixture fixture;
    need(success(fixture.api->graph_begin(fixture.stream)), "capture begin failed");
    sdk.graph_destroy_error = cudaErrorUnknown;
    static_cast<void>(fixture.api->graph_abort(fixture.stream)); std::_Exit(0);
  }, "failed aborted Graph retirement did not terminate");
  terminates([] {
    ApiFixture fixture;
    backend::CudaExecutionPlatform platform(fixture.api);
    platform.begin_graph(fixture.stream);
    const auto graph = platform.finish_graph(fixture.stream);
    sdk.executable_destroy_error = cudaErrorUnknown;
    platform.destroy_graph(graph); std::_Exit(0);
  }, "platform ignored failed owned executable retirement");
  terminates([] {
    ApiFixture fixture;
    backend::CudaExecutionPlatform platform(fixture.api);
    platform.begin_graph(fixture.stream);
    sdk.end_error = cudaErrorUnknown;
    platform.abort_graph(fixture.stream); std::_Exit(0);
  }, "platform continued after unconfirmed capture abort");
  terminates([] {
    ApiFixture fixture;
    backend::CudaExecutionPlatform platform(fixture.api);
    platform.begin_graph(fixture.stream);
    const auto graph = platform.finish_graph(fixture.stream);
    platform.launch_graph(graph, fixture.stream);
    sdk.synchronize_error = cudaErrorUnknown;
    platform.quiesce(fixture.stream); std::_Exit(0);
  }, "platform returned from failed Graph quiescence");
}
} // namespace

extern "C" {
const char* cudaGetErrorString(cudaError_t error) {
  return error == cudaSuccess ? "success" : "injected external Graph SDK error";
}
cudaError_t cudaGetDeviceFlags(unsigned* out) { *out = cudaDeviceMapHost; return cudaSuccess; }
cudaError_t cudaSetDeviceFlags(unsigned) { return cudaSuccess; }
cudaError_t cudaGetDevice(int* out) { *out = 0; return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* out, cudaDeviceAttr attr, int device) {
  sdk_need(attr == cudaDevAttrHostRegisterSupported && device == 0, "unexpected device query");
  *out = 1; return cudaSuccess;
}
cudaError_t cudaMalloc(void**, std::size_t) { ++sdk.forbidden_allocations; return cudaErrorNotSupported; }
cudaError_t cudaFree(void* pointer) {
  sdk_need(!pointer, "Graph adapter allocated device memory outside SDK graph ownership"); return cudaSuccess;
}
cudaError_t cudaHostAlloc(void**, std::size_t, unsigned) { ++sdk.forbidden_allocations; return cudaErrorNotSupported; }
cudaError_t cudaFreeHost(void*) { sdk_need(false, "unexpected host release"); return cudaErrorUnknown; }
cudaError_t cudaHostRegister(void*, std::size_t, unsigned) { ++sdk.forbidden_allocations; return cudaErrorNotSupported; }
cudaError_t cudaHostUnregister(void*) { sdk_need(false, "unexpected host unregister"); return cudaErrorUnknown; }
cudaError_t cudaHostGetDevicePointer(void**, void*, unsigned) { sdk_need(false, "unexpected host alias"); return cudaErrorUnknown; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* out, unsigned flags) {
  sdk_need(out && !sdk.stream_live && flags == cudaStreamNonBlocking, "invalid stream creation");
  sdk.stream_live = true; *out = sdk.stream; return cudaSuccess;
}
cudaError_t cudaStreamDestroy(cudaStream_t stream) {
  sdk_need(stream == sdk.stream && sdk.stream_live && !sdk.capturing && !sdk.pending &&
           !sdk.graph_live && !sdk.executable_live, "stream outlived by Graph work");
  sdk.stream_live = false; return cudaSuccess;
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned) { sdk_need(false, "unexpected event creation"); return cudaErrorUnknown; }
cudaError_t cudaEventDestroy(cudaEvent_t) { sdk_need(false, "unexpected event destruction"); return cudaErrorUnknown; }
cudaError_t cudaMemsetAsync(void*, int, std::size_t, cudaStream_t) { sdk_need(false, "unexpected memset"); return cudaErrorUnknown; }
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { sdk_need(false, "unexpected event record"); return cudaErrorUnknown; }
cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) { sdk_need(false, "unexpected stream wait"); return cudaErrorUnknown; }
cudaError_t cudaEventQuery(cudaEvent_t) { sdk_need(false, "unexpected event query"); return cudaErrorUnknown; }
cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode) {
  sdk_need(stream == sdk.stream && sdk.stream_live && !sdk.capturing && !sdk.pending &&
           !sdk.graph_live && mode == cudaStreamCaptureModeThreadLocal, "capture stream/mode/ownership differs");
  ++sdk.begins;
  if (sdk.begin_error != cudaSuccess) return sdk.begin_error;
  sdk.capturing = true; return cudaSuccess;
}
cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* out) {
  sdk_need(stream == sdk.stream && sdk.stream_live && sdk.capturing && out, "capture was not ended on its owner stream");
  ++sdk.ends; sdk.capturing = false; *out = nullptr;
  if (sdk.end_error == cudaSuccess || sdk.graph_on_end_error) {
    sdk_need(sdk.end_error != cudaErrorStreamCaptureInvalidated, "invalidated capture must return a null graph");
    sdk.graph_live = true; *out = sdk.graph;
  }
  return sdk.end_error;
}
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* out, cudaGraph_t graph, unsigned long long flags) {
  sdk_need(out && graph == sdk.graph && sdk.graph_live && !sdk.capturing && !sdk.executable_live &&
               flags == cudaGraphInstantiateFlagUseNodePriority,
           "instantiation did not receive the owned completed capture");
  ++sdk.instantiations; *out = nullptr;
  if (sdk.instantiate_error == cudaSuccess || sdk.executable_on_instantiate_error) {
    sdk.executable_live = true; *out = sdk.executable;
  }
  return sdk.instantiate_error;
}
cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
  sdk_need(graph == sdk.graph && sdk.graph_live && !sdk.capturing, "captured Graph destroyed twice/before EndCapture");
  ++sdk.graph_destroys;
  if (sdk.graph_destroy_error != cudaSuccess) return sdk.graph_destroy_error;
  sdk.graph_live = false; return cudaSuccess;
}
cudaError_t cudaGraphUpload(cudaGraphExec_t executable, cudaStream_t stream) {
  sdk_need(executable == sdk.executable && sdk.executable_live && stream == sdk.stream &&
           sdk.stream_live && !sdk.graph_live && !sdk.capturing && !sdk.pending, "invalid upload ownership");
  ++sdk.uploads;
  if (sdk.upload_error == cudaSuccess || sdk.partial_upload) sdk.pending = true;
  return sdk.upload_error;
}
cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  sdk_need(stream == sdk.stream && sdk.stream_live && !sdk.capturing, "synchronized a still-capturing stream");
  ++sdk.synchronizations;
  // This SDK-status injection reports an error after retirement. It does not
  // model recovery from unknown outstanding work or a fatal device error.
  sdk.pending = false;
  return sdk.synchronize_error;
}
cudaError_t cudaGraphLaunch(cudaGraphExec_t executable, cudaStream_t stream) {
  sdk_need(executable == sdk.executable && sdk.executable_live && stream == sdk.stream &&
           sdk.stream_live && !sdk.capturing && !sdk.pending, "invalid replay ownership");
  ++sdk.launches;
  if (sdk.launch_error == cudaSuccess || sdk.partial_launch) sdk.pending = true;
  return sdk.launch_error;
}
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t executable) {
  sdk_need(executable == sdk.executable && sdk.executable_live && !sdk.pending,
           "executable destroyed twice/before the caller retired submitted work");
  ++sdk.executable_destroys;
  if (sdk.executable_destroy_error != cudaSuccess) return sdk.executable_destroy_error;
  sdk.executable_live = false; return cudaSuccess;
}
} // extern C

int main() {
  try {
    failed_captured_graph_retirement_is_fail_closed();
    prepared_graph_is_uploaded_not_executed_and_remains_owned_until_retirement();
    failed_begin_never_acquires_capture_ownership();
    failed_end_capture_leaves_no_graph_and_ends_the_sequence();
    conservative_error_outputs_are_retired_without_publication();
    failed_upload_is_drained_before_executable_retirement();
    failed_upload_completion_is_not_published();
    failed_replay_preserves_ownership_until_the_caller_quiesces();
    abort_ends_valid_and_invalidated_capture_without_instantiation();
    remaining_failed_retirement_paths_are_fail_closed();
    reset_sdk();
    std::cout << "Graph adapter SDK ownership tests passed; no CUDA execution.\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Graph adapter test failed: " << error.what() << '\n'; return 1;
  }
}
