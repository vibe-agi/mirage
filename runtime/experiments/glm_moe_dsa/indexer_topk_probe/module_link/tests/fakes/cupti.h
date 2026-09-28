#pragma once
#include <cstdint>
#include "cuda.h"
#include "generated_cuda_meta.h"
#define CUPTIAPI
#define CUPTI_API_VERSION 130001
using CUpti_SubscriberHandle = void*;
using CUpti_CallbackId = std::uint32_t;
enum CUptiResult { CUPTI_SUCCESS = 0, CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED = 39 };
enum CUpti_CallbackDomain { CUPTI_CB_DOMAIN_DRIVER_API = 1, CUPTI_CB_DOMAIN_RESOURCE = 3 };
enum CUpti_ApiCallbackSite { CUPTI_API_ENTER = 0, CUPTI_API_EXIT = 1 };
enum CUpti_CallbackIdResource { CUPTI_CBID_RESOURCE_MODULE_LOADED = 6, CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING = 7 };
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
struct CUpti_ResourceData { CUcontext context; union { CUstream stream; } resourceHandle; void* resourceDescriptor; };
struct CUpti_ModuleResourceData { std::uint32_t moduleId; std::size_t cubinSize; const char* pCubin; };
using CUpti_CallbackFunc = void (*)(void*, CUpti_CallbackDomain, CUpti_CallbackId, const void*);
enum {
  CUPTI_DRIVER_TRACE_CBID_cuModuleLoad = 18,
  CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData = 19,
  CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx = 20,
  CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary = 21,
  CUPTI_DRIVER_TRACE_CBID_cuModuleUnload = 22,
  CUPTI_DRIVER_TRACE_CBID_cuCtxGetCurrent = 304,
  CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel = 307,
  CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz = 442,
  CUPTI_DRIVER_TRACE_CBID_cuFuncGetModule = 566,
  CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx = 652,
  CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz = 653,
  CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData = 678,
  CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadFromFile = 679,
  CUPTI_DRIVER_TRACE_CBID_cuLibraryUnload = 680,
  CUPTI_DRIVER_TRACE_CBID_cuLibraryGetModule = 682,
  CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction = 683,
  CUPTI_DRIVER_TRACE_CBID_cuKernelGetName = 719,
  CUPTI_DRIVER_TRACE_CBID_cuKernelGetLibrary = 754,
};
extern "C" CUptiResult cuptiGetVersion(std::uint32_t*);
extern "C" CUptiResult cuptiSubscribe(CUpti_SubscriberHandle*, CUpti_CallbackFunc, void*);
extern "C" CUptiResult cuptiEnableCallback(std::uint32_t, CUpti_SubscriberHandle, CUpti_CallbackDomain, CUpti_CallbackId);
extern "C" CUptiResult cuptiUnsubscribe(CUpti_SubscriberHandle);
