#pragma once
// External CUDA Runtime SDK stand-in. No Mirage implementation is replaced.
#include <cstddef>

enum cudaError_t {
  cudaSuccess=0, cudaErrorInvalidValue=1, cudaErrorMemoryAllocation=2,
  cudaErrorNotReady=34, cudaErrorNotSupported=801, cudaErrorUnknown=999
};
enum cudaDeviceAttr { cudaDevAttrHostRegisterSupported=99 };
struct policy_fake_stream;
struct policy_fake_event;
using cudaStream_t=policy_fake_stream*;
using cudaEvent_t=policy_fake_event*;
inline constexpr unsigned cudaDeviceMapHost=8, cudaHostAllocMapped=2,
    cudaHostRegisterMapped=2, cudaStreamNonBlocking=1, cudaEventDisableTiming=2;

extern "C" {
const char* cudaGetErrorString(cudaError_t);
cudaError_t cudaGetDeviceFlags(unsigned*);
cudaError_t cudaSetDeviceFlags(unsigned);
cudaError_t cudaGetDevice(int*);
cudaError_t cudaDeviceGetAttribute(int*,cudaDeviceAttr,int);
cudaError_t cudaMalloc(void**,std::size_t);
cudaError_t cudaFree(void*);
cudaError_t cudaHostAlloc(void**,std::size_t,unsigned);
cudaError_t cudaFreeHost(void*);
cudaError_t cudaHostRegister(void*,std::size_t,unsigned);
cudaError_t cudaHostUnregister(void*);
cudaError_t cudaHostGetDevicePointer(void**,void*,unsigned);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t*,unsigned);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t*,unsigned);
cudaError_t cudaEventDestroy(cudaEvent_t);
cudaError_t cudaMemsetAsync(void*,int,std::size_t,cudaStream_t);
cudaError_t cudaEventRecord(cudaEvent_t,cudaStream_t);
cudaError_t cudaEventQuery(cudaEvent_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaStreamWaitEvent(cudaStream_t,cudaEvent_t,unsigned int);
}
