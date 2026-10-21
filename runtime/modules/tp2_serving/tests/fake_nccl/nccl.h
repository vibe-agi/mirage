#pragma once
// CPU-only NCCL interface for the production SpmdCollective lifecycle fixture.
// This header is visible only to that executable; it executes no GPU arithmetic.
#include <atomic>
#include <cstddef>
struct ncclUniqueId { char bytes[128]{}; };
struct FakeNcclComm {};
using ncclComm_t=FakeNcclComm*;
using cudaStream_t=void*;
enum ncclResult_t { ncclSuccess, ncclInProgress, ncclSystemError };
inline constexpr int ncclFloat32=0,ncclBfloat16=1,ncclSum=0;
namespace spmd_test_nccl {
inline FakeNcclComm communicator;
inline std::atomic_bool failure_requested{};
inline std::atomic<unsigned> aborts{},destroys{};
inline void reset() {failure_requested=false;aborts=0;destroys=0;}
}
inline ncclResult_t ncclGetUniqueId(ncclUniqueId*) {return ncclSuccess;}
inline ncclResult_t ncclCommInitRank(ncclComm_t* comm,int,ncclUniqueId,int) {*comm=&spmd_test_nccl::communicator;return ncclSuccess;}
inline ncclResult_t ncclCommDestroy(ncclComm_t) {++spmd_test_nccl::destroys;return ncclSuccess;}
inline ncclResult_t ncclCommAbort(ncclComm_t) {++spmd_test_nccl::aborts;return ncclSuccess;}
inline ncclResult_t ncclCommGetAsyncError(ncclComm_t,ncclResult_t* result) {
  *result=spmd_test_nccl::failure_requested?ncclSystemError:ncclSuccess;return ncclSuccess;
}
inline const char* ncclGetErrorString(ncclResult_t) {return "instrumented NCCL error";}
inline const char* ncclGetLastError(ncclComm_t) {return "CPU lifecycle fixture";}
inline ncclResult_t ncclAllReduce(const void*,void*,std::size_t,int,int,ncclComm_t,cudaStream_t) {return ncclSuccess;}
inline ncclResult_t ncclAllGather(const void*,void*,std::size_t,int,ncclComm_t,cudaStream_t) {return ncclSuccess;}
inline ncclResult_t ncclGroupStart() {return ncclSuccess;}
inline ncclResult_t ncclGroupEnd() {return ncclSuccess;}
