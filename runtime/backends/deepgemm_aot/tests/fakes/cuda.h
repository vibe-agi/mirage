#pragma once

// Host-only CUDA Driver declarations. Production targets use the CUDA SDK.
#include <cstdint>

using CUdeviceptr = std::uintptr_t;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUresult = int;
using CUtensorMapDataType = int;
using CUtensorMapSwizzle = int;
inline constexpr CUresult CUDA_SUCCESS = 0;
inline constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
inline constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;
inline constexpr int CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16;
inline constexpr int CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8;
inline constexpr int CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0;
inline constexpr int CU_TENSOR_MAP_DATA_TYPE_INT32 = 1;
inline constexpr int CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 = 2;
inline constexpr int CU_TENSOR_MAP_SWIZZLE_NONE = 0;
inline constexpr int CU_TENSOR_MAP_SWIZZLE_32B = 1;
inline constexpr int CU_TENSOR_MAP_SWIZZLE_64B = 2;
inline constexpr int CU_TENSOR_MAP_SWIZZLE_128B = 3;
inline constexpr int CU_TENSOR_MAP_INTERLEAVE_NONE = 0;
inline constexpr int CU_TENSOR_MAP_L2_PROMOTION_L2_256B = 3;
inline constexpr int CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0;
inline constexpr int CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6;
struct alignas(128) CUtensorMap { std::uint64_t opaque[16]{}; };
struct CUlaunchAttribute {
  int id{};
  struct { int programmaticStreamSerializationAllowed{}; } value;
};
struct CUlaunchConfig {
  unsigned gridDimX{}, gridDimY{}, gridDimZ{};
  unsigned blockDimX{}, blockDimY{}, blockDimZ{};
  unsigned sharedMemBytes{};
  CUstream hStream{};
  CUlaunchAttribute* attrs{};
  unsigned numAttrs{};
};

CUresult cuInit(unsigned);
CUresult cuGetErrorName(CUresult, const char**);
CUresult cuGetErrorString(CUresult, const char**);
CUresult cuCtxGetCurrent(CUcontext*);
CUresult cuCtxPushCurrent(CUcontext);
CUresult cuCtxPopCurrent(CUcontext*);
CUresult cuCtxGetDevice(CUdevice*);
CUresult cuDeviceGetAttribute(int*, int, CUdevice);
CUresult cuDriverGetVersion(int*);
CUresult cuModuleLoadData(CUmodule*, const void*);
CUresult cuModuleUnload(CUmodule);
CUresult cuModuleGetFunction(CUfunction*, CUmodule, const char*);
CUresult cuFuncLoad(CUfunction);
CUresult cuFuncSetAttribute(CUfunction, int, int);
CUresult cuTensorMapEncodeTiled(CUtensorMap*, CUtensorMapDataType, unsigned,
                               void*, const std::uint64_t*, const std::uint64_t*,
                               const std::uint32_t*, const std::uint32_t*, int,
                               CUtensorMapSwizzle, int, int);
CUresult cuLaunchKernelEx(const CUlaunchConfig*, CUfunction, void**, void**);
CUresult cuLaunchKernel(CUfunction, unsigned, unsigned, unsigned, unsigned,
                        unsigned, unsigned, unsigned, CUstream, void**, void**);
