#pragma once
// CPU-only NCCL interface for the production SpmdCollective fixtures
// (lifecycle, N-rank bootstrap). Visible only to those executables; it
// executes no GPU arithmetic. Identities are distinct per ncclGetUniqueId, and
// init/all-gather calls are recorded so a fixture can check what every rank did.
#include <atomic>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <vector>
struct ncclUniqueId { char internal[128]{}; };
struct FakeNcclComm {};
using ncclComm_t=FakeNcclComm*;
using cudaStream_t=void*;
using ncclDataType_t=int;
enum ncclResult_t { ncclSuccess, ncclInProgress, ncclSystemError };
inline constexpr int ncclFloat32=0,ncclBfloat16=1,ncclUint8=2,ncclSum=0;
namespace spmd_test_nccl {
inline FakeNcclComm communicator;
inline std::atomic_bool failure_requested{};
inline std::atomic<unsigned> aborts{},destroys{},next_id{};
struct Init { int world{}, rank{}; ncclUniqueId id{}; };
struct Gather { const void* input{}; void* output{}; std::size_t count{}; int type{}; };
inline std::mutex mutex;
inline std::vector<Init> inits;
inline thread_local std::vector<Gather> gathers;
inline void reset() {failure_requested=false;aborts=0;destroys=0;const std::lock_guard lock(mutex);inits.clear();}
}
inline ncclResult_t ncclGetUniqueId(ncclUniqueId* id) {
  *id={};const unsigned value=++spmd_test_nccl::next_id;std::memcpy(id->internal,&value,sizeof(value));
  id->internal[127]='M';return ncclSuccess;
}
inline ncclResult_t ncclCommInitRank(ncclComm_t* comm,int world,ncclUniqueId id,int rank) {
  {const std::lock_guard lock(spmd_test_nccl::mutex);spmd_test_nccl::inits.push_back({world,rank,id});}
  *comm=&spmd_test_nccl::communicator;return ncclSuccess;
}
inline ncclResult_t ncclCommDestroy(ncclComm_t) {++spmd_test_nccl::destroys;return ncclSuccess;}
inline ncclResult_t ncclCommAbort(ncclComm_t) {++spmd_test_nccl::aborts;return ncclSuccess;}
inline ncclResult_t ncclCommGetAsyncError(ncclComm_t,ncclResult_t* result) {
  *result=spmd_test_nccl::failure_requested?ncclSystemError:ncclSuccess;return ncclSuccess;
}
inline const char* ncclGetErrorString(ncclResult_t) {return "instrumented NCCL error";}
inline const char* ncclGetLastError(ncclComm_t) {return "CPU lifecycle fixture";}
inline ncclResult_t ncclAllReduce(const void*,void*,std::size_t,int,int,ncclComm_t,cudaStream_t) {return ncclSuccess;}
inline ncclResult_t ncclAllGather(const void* input,void* output,std::size_t count,int type,ncclComm_t,cudaStream_t) {
  spmd_test_nccl::gathers.push_back({input,output,count,type});return ncclSuccess;
}
inline ncclResult_t ncclBroadcast(const void*,void*,std::size_t,int,int,ncclComm_t,cudaStream_t) {return ncclSuccess;}
inline ncclResult_t ncclGroupStart() {return ncclSuccess;}
inline ncclResult_t ncclGroupEnd() {return ncclSuccess;}
