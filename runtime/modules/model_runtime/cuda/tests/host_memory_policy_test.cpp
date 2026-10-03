// Real production CudaApi, fake only CUDA SDK and traced external POSIX calls.
// No GPU, ModelRuntime substitute, policy implementation fake, or numerical claim.
#include "cuda_runtime_api.hpp"
#include "cuda_execution_platform.hpp"
#include "runtime_ports.hpp"
#include <cuda_runtime_api.h>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unistd.h>

namespace backend=mirage::model_runtime_candidate::cuda;
namespace {
struct Sdk {
  unsigned flags=0x40, set_flags_calls{}, initialize_calls{}, support_queries{};
  int current_device=3, host_register_supported=1, posix_error{};
  cudaError_t initialize_error=cudaSuccess, support_error=cudaSuccess,
      register_error=cudaSuccess, unregister_error=cudaSuccess, query_result=cudaSuccess,
      alias_error=cudaSuccess;
  void* pinned{}, *device{}, *posix_pointer{}, *registered_pointer{}, *last_registered{};
  bool registration_live{}, posix_live{}, freed_while_registered{};
  std::size_t pinned_bytes{}, posix_alignment{}, posix_bytes{}, registered_bytes{}, device_bytes{};
  unsigned pinned_flags{}, register_flags{}, pinned_allocations{}, pinned_frees{},
      posix_allocations{}, posix_frees{}, registrations{}, unregistrations{},
      device_allocations{}, device_frees{}, aliases{}, sequence{}, unregister_order{}, free_order{};
  std::uintptr_t alias_offset=0x100000;
  cudaStream_t stream=reinterpret_cast<cudaStream_t>(0x11000);
  cudaEvent_t event=reinterpret_cast<cudaEvent_t>(0x22000);
  unsigned stream_flags{}, event_flags{}, stream_creates{}, stream_destroys{},
      event_creates{}, event_destroys{}, synchronizations{}, records{}, memsets{};
  void* memset_pointer{};
  std::size_t memset_bytes{};
  int memset_value{};
} sdk;
void need(bool yes,const char* message) { if(!yes)throw std::runtime_error(message); }
bool success(backend::CudaCallResult r) { return r.kind==backend::CudaCallKind::success; }
bool failure(backend::CudaCallResult r) { return r.kind==backend::CudaCallKind::failure; }
void reset_sdk() {
  need(!sdk.pinned && !sdk.device && !sdk.posix_live && !sdk.registration_live,
       "previous case did not retire external allocations");
  sdk={};
}
void default_pinned_behavior_is_retained() {
  for(const bool explicit_policy:{false,true}) {
  reset_sdk(); sdk.host_register_supported=0;
  auto api=explicit_policy?backend::make_cuda_runtime_api(backend::HostMemoryPolicy::pinned):backend::make_cuda_runtime_api();
  need(success(api->initialize()) && sdk.flags==(0x40|cudaDeviceMapHost) &&
       sdk.set_flags_calls==1 && sdk.initialize_calls==1,"default initialization changed");
  void* pointer=nullptr;
  need(success(api->host_allocate(&pointer,97)) && pointer==sdk.pinned &&
       sdk.pinned_bytes==97 && sdk.pinned_flags==cudaHostAllocMapped &&
       sdk.posix_allocations==0 && sdk.registrations==0,"default no longer uses cudaHostAllocMapped");
  void* alias=nullptr;
  need(success(api->host_device_pointer(&alias,pointer)) &&
       reinterpret_cast<std::uintptr_t>(alias)==reinterpret_cast<std::uintptr_t>(pointer)+sdk.alias_offset,
       "default device alias was replaced by the host pointer");
  need(success(api->host_release(pointer)) && sdk.pinned_frees==1 &&
       sdk.unregistrations==0 && sdk.posix_frees==0,"default cudaFreeHost path changed");
  }
}
void registered_memory_has_page_extent_alias_and_ordered_retirement() {
  reset_sdk();
  auto api=backend::make_cuda_runtime_api(backend::HostMemoryPolicy::registered);
  void* uninitialized=nullptr;
  need(failure(api->host_allocate(&uninitialized,17)) && !uninitialized &&
       sdk.posix_allocations==0 && sdk.registrations==0 && sdk.pinned_allocations==0,
       "registered allocation was allowed before successful initialization");
  need(success(api->initialize()) && sdk.support_queries!=0,"registration support was not checked");
  const auto page_result=::sysconf(_SC_PAGESIZE);
  need(page_result>0,"host has no valid page size");
  const auto page=static_cast<std::size_t>(page_result);
  void* pointer=nullptr;
  need(success(api->host_allocate(&pointer,page+17)) && pointer &&
       reinterpret_cast<std::uintptr_t>(pointer)%page==0 && sdk.posix_alignment==page &&
       sdk.posix_bytes==page*2 && sdk.registered_bytes==page*2 &&
       sdk.register_flags==cudaHostRegisterMapped && sdk.registered_pointer==pointer &&
       sdk.registration_live && sdk.pinned_allocations==0,
       "registered allocation is not a complete page-aligned/page-rounded mapped span");
  std::memset(pointer,0x5a,page+17);
  void* alias=nullptr;
  need(success(api->host_device_pointer(&alias,pointer)) && alias!=pointer &&
       reinterpret_cast<std::uintptr_t>(alias)==reinterpret_cast<std::uintptr_t>(pointer)+sdk.alias_offset,
       "registered allocation lost its actual device alias offset");
  need(success(api->host_release(pointer)) && sdk.unregistrations==1 && sdk.posix_frees==1 &&
       sdk.unregister_order<sdk.free_order && !sdk.freed_while_registered &&
       !sdk.registration_live && !sdk.posix_live && sdk.pinned_frees==0,
       "registered allocation was not unregistered before POSIX free");
}
void allocation_failures_leave_no_owned_pointer() {
  for(unsigned fault=0;fault<3;++fault) {
    reset_sdk();
    auto api=backend::make_cuda_runtime_api(backend::HostMemoryPolicy::registered);
    need(success(api->initialize()),"allocation failure fixture initialization failed");
    if(fault==1)sdk.posix_error=ENOMEM;
    if(fault==2)sdk.register_error=cudaErrorMemoryAllocation;
    void* pointer=reinterpret_cast<void*>(0x1234);
    const auto bytes=fault==0?std::numeric_limits<std::size_t>::max():17U;
    need(failure(api->host_allocate(&pointer,bytes)) && pointer==nullptr &&
         !sdk.posix_live && !sdk.registration_live && sdk.pinned_allocations==0,
         "overflow/POSIX/register failure leaked a pointer or silently selected pinned allocation");
    need(sdk.posix_allocations==(fault==0?0U:1U) && sdk.registrations==(fault==2?1U:0U) &&
         sdk.posix_frees==(fault==2?1U:0U) && sdk.unregistrations==0 && !sdk.freed_while_registered,
         "failed allocation did not retire exactly the acquired POSIX ownership");
  }
}
void unsupported_or_failed_initialization_never_falls_back() {
  for(unsigned fault=0;fault<4;++fault) {
    reset_sdk();
    if(fault==0)sdk.host_register_supported=0;
    if(fault==1)sdk.support_error=cudaErrorNotSupported;
    if(fault==2)sdk.initialize_error=cudaErrorUnknown;
    const auto policy=fault==3?static_cast<backend::HostMemoryPolicy>(255):backend::HostMemoryPolicy::registered;
    auto api=backend::make_cuda_runtime_api(policy);
    need(api && failure(api->initialize()),"unsupported device, failed initialization or unknown policy was admitted");
    void* pointer=nullptr;
    need(failure(api->host_allocate(&pointer,17)) && !pointer && sdk.posix_allocations==0 &&
         sdk.registrations==0 && sdk.pinned_allocations==0,
         "host allocation proceeded or fell back after failed initialization");
  }
}
void failed_unregistration_keeps_ownership_until_successful_retry() {
  reset_sdk();
  auto api=backend::make_cuda_runtime_api(backend::HostMemoryPolicy::registered);
  need(success(api->initialize()),"unregistration fixture initialization failed");
  void* pointer=nullptr;
  need(success(api->host_allocate(&pointer,37)) && pointer,"unregistration fixture allocation failed");
  sdk.unregister_error=cudaErrorUnknown;
  need(failure(api->host_release(pointer)) && sdk.unregistrations==1 && sdk.posix_frees==0 &&
       sdk.registration_live && sdk.posix_live && !sdk.freed_while_registered && sdk.pinned_frees==0,
       "failed unregistration freed storage that CUDA still owns");
  static_cast<std::byte*>(pointer)[0]=std::byte{0x6c};
  void* alias=nullptr;
  need(success(api->host_device_pointer(&alias,pointer)) &&
       reinterpret_cast<std::uintptr_t>(alias)==reinterpret_cast<std::uintptr_t>(pointer)+sdk.alias_offset,
       "failed unregistration lost the still-live mapping");
  sdk.unregister_error=cudaSuccess;
  need(success(api->host_release(pointer)) && sdk.unregistrations==2 && sdk.posix_frees==1 &&
       sdk.unregister_order<sdk.free_order && !sdk.freed_while_registered &&
       !sdk.registration_live && !sdk.posix_live,
       "successful unregistration retry did not retire exactly one retained POSIX allocation");
}
void platform_alias_failure_rolls_back_registered_allocation() {
  reset_sdk();
  backend::CudaExecutionPlatform platform(backend::make_cuda_runtime_api(backend::HostMemoryPolicy::registered));
  sdk.alias_error=cudaErrorUnknown;
  bool rejected=false;
  try {
    const auto region=platform.allocate(mirage::model_runtime_candidate::MemoryKind::host_mapped,513,4096);
    platform.release(region); // Keep the test failure path owned if an alias error is ignored.
  } catch(const mirage::model_runtime_candidate::PlatformError&) { rejected=true; }
  const auto state=platform.snapshot();
  need(rejected && sdk.support_queries!=0 && sdk.posix_allocations==1 && sdk.registrations==1 &&
       sdk.aliases==1 && sdk.unregistrations==1 && sdk.posix_frees==1 &&
       sdk.unregister_order<sdk.free_order && !sdk.freed_while_registered &&
       !sdk.registration_live && !sdk.posix_live && sdk.pinned_allocations==0 && sdk.device_allocations==0,
       "real ExecutionPlatform alias failure did not roll back registration before freeing POSIX storage");
  need(state.active_host_allocations==0 && state.active_host_bytes==0 &&
       state.active_device_allocations==0 && state.active_device_bytes==0 &&
       state.active_streams==0 && state.active_events==0,
       "real ExecutionPlatform retained active resources after registered alias failure");
}
void device_stream_and_event_calls_do_not_change_with_host_policy() {
  for(const auto policy:{backend::HostMemoryPolicy::pinned,backend::HostMemoryPolicy::registered}) {
    reset_sdk(); sdk.flags|=cudaDeviceMapHost;
    auto api=backend::make_cuda_runtime_api(policy);
    need(success(api->initialize()) && sdk.set_flags_calls==0,
         "already-mapped initialization changed the existing device flags");
    void* device=nullptr;
    need(success(api->device_allocate(&device,257)) && device==sdk.device &&
         sdk.device_allocations==1 && sdk.device_bytes==257,"device allocation no longer delegates to cudaMalloc");
    std::uintptr_t stream=0,event=0;
    need(success(api->stream_create(&stream)) && stream==reinterpret_cast<std::uintptr_t>(sdk.stream) &&
         sdk.stream_flags==cudaStreamNonBlocking && success(api->event_create(&event)) &&
         event==reinterpret_cast<std::uintptr_t>(sdk.event) && sdk.event_flags==cudaEventDisableTiming,
         "stream/event handles or original creation flags changed");
    need(success(api->memset_async(device,0x5a,257,stream)) && sdk.memsets==1 &&
         sdk.memset_pointer==device && sdk.memset_value==0x5a && sdk.memset_bytes==257 &&
         success(api->event_record(event,stream)) && sdk.records==1,
         "device operation or event recording arguments changed");
    sdk.query_result=cudaErrorNotReady;
    need(api->event_query(event).kind==backend::CudaCallKind::not_ready,"CUDA not-ready lost its existing result kind");
    sdk.query_result=cudaErrorUnknown;
    need(failure(api->event_query(event)),"CUDA event failure was hidden");
    sdk.query_result=cudaSuccess;
    need(success(api->event_query(event)) && success(api->stream_synchronize(stream)) &&
         success(api->event_destroy(event)) && success(api->stream_destroy(stream)) &&
         success(api->device_release(device)),"ordinary CUDA resource retirement changed");
    need(sdk.synchronizations==1 && sdk.event_creates==1 && sdk.event_destroys==1 &&
         sdk.stream_creates==1 && sdk.stream_destroys==1 && sdk.device_frees==1 &&
         sdk.pinned_allocations==0 && sdk.registrations==0 && sdk.posix_allocations==0,
         "host policy changed device/stream behavior or allocated host memory for it");
  }
}
} // namespace

// These wrappers observe external allocator calls made by the real adapter TU.
// This TU is deliberately compiled without allocation_trace.hpp.
extern "C" int mirage_policy_fake_posix_memalign(void** pointer,std::size_t alignment,std::size_t bytes) noexcept {
  ++sdk.posix_allocations; sdk.posix_alignment=alignment; sdk.posix_bytes=bytes;
  if(sdk.posix_error)return sdk.posix_error;
  const auto result=::posix_memalign(pointer,alignment,bytes);
  if(result==0){sdk.posix_pointer=*pointer;sdk.posix_live=true;}
  return result;
}
extern "C" void mirage_policy_fake_free(void* pointer) noexcept {
  if(pointer && pointer==sdk.posix_pointer){
    ++sdk.posix_frees; sdk.free_order=++sdk.sequence;
    sdk.freed_while_registered|=sdk.registration_live && pointer==sdk.registered_pointer;
    sdk.posix_live=false; sdk.posix_pointer=nullptr;
  }
  std::free(pointer);
}
extern "C" {
const char* cudaGetErrorString(cudaError_t error) { return error==cudaSuccess?"success":"injected CUDA SDK failure"; }
cudaError_t cudaGetDeviceFlags(unsigned* out) { *out=sdk.flags; return cudaSuccess; }
cudaError_t cudaSetDeviceFlags(unsigned flags) { sdk.flags=flags; ++sdk.set_flags_calls; return cudaSuccess; }
cudaError_t cudaGetDevice(int* out) { *out=sdk.current_device; return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* out,cudaDeviceAttr attr,int device) {
  ++sdk.support_queries;
  if(attr!=cudaDevAttrHostRegisterSupported || device!=sdk.current_device)return cudaErrorInvalidValue;
  if(sdk.support_error!=cudaSuccess)return sdk.support_error;
  *out=sdk.host_register_supported; return cudaSuccess;
}
cudaError_t cudaMalloc(void** out,std::size_t bytes) {
  ++sdk.device_allocations;sdk.device_bytes=bytes;*out=std::malloc(bytes);sdk.device=*out;
  return *out?cudaSuccess:cudaErrorMemoryAllocation;
}
cudaError_t cudaFree(void* pointer) {
  if(!pointer){++sdk.initialize_calls;return sdk.initialize_error;}
  if(pointer!=sdk.device)return cudaErrorInvalidValue;
  ++sdk.device_frees;std::free(pointer);sdk.device=nullptr;return cudaSuccess;
}
cudaError_t cudaHostAlloc(void** out,std::size_t bytes,unsigned flags) {
  ++sdk.pinned_allocations;sdk.pinned_bytes=bytes;sdk.pinned_flags=flags;
  *out=std::malloc(bytes);sdk.pinned=*out;return *out?cudaSuccess:cudaErrorMemoryAllocation;
}
cudaError_t cudaFreeHost(void* pointer) {
  if(pointer!=sdk.pinned || !pointer)return cudaErrorInvalidValue;
  ++sdk.pinned_frees;std::free(pointer);sdk.pinned=nullptr;return cudaSuccess;
}
cudaError_t cudaHostRegister(void* pointer,std::size_t bytes,unsigned flags) {
  ++sdk.registrations;sdk.last_registered=pointer;sdk.registered_bytes=bytes;sdk.register_flags=flags;
  if(sdk.register_error!=cudaSuccess)return sdk.register_error;
  sdk.registered_pointer=pointer;sdk.registration_live=true;return cudaSuccess;
}
cudaError_t cudaHostUnregister(void* pointer) {
  ++sdk.unregistrations;
  if(!sdk.registration_live || pointer!=sdk.registered_pointer)return cudaErrorInvalidValue;
  if(sdk.unregister_error!=cudaSuccess)return sdk.unregister_error;
  sdk.registration_live=false;sdk.unregister_order=++sdk.sequence;return cudaSuccess;
}
cudaError_t cudaHostGetDevicePointer(void** out,void* host,unsigned flags) {
  ++sdk.aliases;
  if(flags || (host!=sdk.pinned && !(host==sdk.registered_pointer && sdk.registration_live)))return cudaErrorInvalidValue;
  if(sdk.alias_error!=cudaSuccess)return sdk.alias_error;
  *out=reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(host)+sdk.alias_offset);return cudaSuccess;
}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* out,unsigned flags) {
  ++sdk.stream_creates;sdk.stream_flags=flags;*out=sdk.stream;return cudaSuccess;
}
cudaError_t cudaStreamDestroy(cudaStream_t stream) {
  if(stream!=sdk.stream)return cudaErrorInvalidValue;
  ++sdk.stream_destroys;
  return cudaSuccess;
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* out,unsigned flags) {
  ++sdk.event_creates;sdk.event_flags=flags;*out=sdk.event;return cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t event) {
  if(event!=sdk.event)return cudaErrorInvalidValue;
  ++sdk.event_destroys;
  return cudaSuccess;
}
cudaError_t cudaMemsetAsync(void* pointer,int value,std::size_t bytes,cudaStream_t stream) {
  if(stream!=sdk.stream)return cudaErrorInvalidValue;
  ++sdk.memsets;sdk.memset_pointer=pointer;sdk.memset_value=value;sdk.memset_bytes=bytes;return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t event,cudaStream_t stream) {
  if(event!=sdk.event || stream!=sdk.stream)return cudaErrorInvalidValue;
  ++sdk.records;
  return cudaSuccess;
}
cudaError_t cudaEventQuery(cudaEvent_t event) { return event==sdk.event?sdk.query_result:cudaErrorInvalidValue; }
cudaError_t cudaStreamWaitEvent(cudaStream_t,cudaEvent_t,unsigned int) { return cudaErrorInvalidValue; }
cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  if(stream!=sdk.stream)return cudaErrorInvalidValue;
  ++sdk.synchronizations;
  return cudaSuccess;
}
} // extern C

int main() {
  try {
    default_pinned_behavior_is_retained();
    registered_memory_has_page_extent_alias_and_ordered_retirement();
    allocation_failures_leave_no_owned_pointer();
    unsupported_or_failed_initialization_never_falls_back();
    failed_unregistration_keeps_ownership_until_successful_retry();
    platform_alias_failure_rolls_back_registered_allocation();
    device_stream_and_event_calls_do_not_change_with_host_policy();
    reset_sdk();
    std::cout<<"Host memory policy SDK-boundary tests passed; no CUDA device executed.\n";
    return 0;
  } catch(const std::exception& error) {
    std::cerr<<"Host memory policy test failed: "<<error.what()<<'\n';return 1;
  }
}
