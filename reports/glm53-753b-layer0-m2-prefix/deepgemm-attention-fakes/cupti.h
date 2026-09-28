// Test-only SDK subset, transcribed from the actual CUDA-13/CUPTI 130001 headers.
#pragma once
#include <cstddef>
#include <cstdint>
#define CUPTIAPI
#define CUPTI_API_VERSION 130001
using CUcontext = struct CUctx_st*;
using CUfunction = struct CUfunc_st*;
using CUstream = struct CUstream_st*;
using cuuint32_t = std::uint32_t;
using cuuint64_t = std::uint64_t;
enum CUresult { CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1 };
enum CUfunction_attribute {
  CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1,
  CU_FUNC_ATTRIBUTE_NUM_REGS = 4, CU_FUNC_ATTRIBUTE_PTX_VERSION = 5,
  CU_FUNC_ATTRIBUTE_BINARY_VERSION = 6, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
};
enum CUlaunchAttributeID {
  CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4, CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6
};
union CUlaunchAttributeValue {
  char pad[64];
  std::uint64_t alignment;
  struct { unsigned x, y, z; } clusterDim;
  int programmaticStreamSerializationAllowed;
};
struct CUlaunchAttribute { CUlaunchAttributeID id; char pad[8 - sizeof(CUlaunchAttributeID)]; CUlaunchAttributeValue value; };
struct CUlaunchConfig {
  unsigned gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes;
  CUstream hStream;
  CUlaunchAttribute* attrs;
  unsigned numAttrs;
};
struct CUtensorMap { alignas(128) cuuint64_t opaque[16]; };
using CUtensorMapDataType = int;
using CUtensorMapInterleave = int;
using CUtensorMapSwizzle = int;
using CUtensorMapL2promotion = int;
using CUtensorMapFloatOOBfill = int;
struct cuLaunchKernelEx_params { const CUlaunchConfig* config; CUfunction f; void** kernelParams; void** extra; };
struct cuLaunchKernelEx_ptsz_params { const CUlaunchConfig* config; CUfunction f; void** kernelParams; void** extra; };
struct cuTensorMapEncodeTiled_params {
  CUtensorMap* tensorMap;
  CUtensorMapDataType tensorDataType;
  cuuint32_t tensorRank;
  void* globalAddress;
  const cuuint64_t* globalDim;
  const cuuint64_t* globalStrides;
  const cuuint32_t* boxDim;
  const cuuint32_t* elementStrides;
  CUtensorMapInterleave interleave;
  CUtensorMapSwizzle swizzle;
  CUtensorMapL2promotion l2Promotion;
  CUtensorMapFloatOOBfill oobFill;
};
using CUpti_SubscriberHandle = void*;
using CUpti_CallbackId = std::uint32_t;
enum CUptiResult { CUPTI_SUCCESS = 0, CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED = 39 };
enum CUpti_CallbackDomain { CUPTI_CB_DOMAIN_DRIVER_API = 1 };
enum CUpti_ApiCallbackSite { CUPTI_API_ENTER = 0, CUPTI_API_EXIT = 1 };
struct CUpti_CallbackData {
  CUpti_ApiCallbackSite callbackSite;
  const char* functionName;
  const void* functionParams;
  void* functionReturnValue;
  const char* symbolName;
  CUcontext context;
  std::uint32_t contextUid;
  std::uint64_t* correlationData;
  std::uint32_t correlationId;
};
using CUpti_CallbackFunc = void (*)(void*, CUpti_CallbackDomain, CUpti_CallbackId, const void*);
enum {
  CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx = 652,
  CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz = 653,
  CUPTI_DRIVER_TRACE_CBID_cuTensorMapEncodeTiled = 697
};
extern "C" {
CUptiResult cuptiGetVersion(std::uint32_t*);
CUptiResult cuptiSubscribe(CUpti_SubscriberHandle*, CUpti_CallbackFunc, void*);
CUptiResult cuptiEnableCallback(std::uint32_t, CUpti_SubscriberHandle, CUpti_CallbackDomain, CUpti_CallbackId);
CUptiResult cuptiUnsubscribe(CUpti_SubscriberHandle);
CUresult cuFuncGetName(const char**, CUfunction);
CUresult cuFuncGetParamInfo(CUfunction, std::size_t, std::size_t*, std::size_t*);
CUresult cuFuncGetAttribute(int*, CUfunction_attribute, CUfunction);
}
