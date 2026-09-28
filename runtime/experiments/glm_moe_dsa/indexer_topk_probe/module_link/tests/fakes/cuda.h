#pragma once
#include <cstddef>
using CUcontext = struct CUctx_st*;
using CUmodule = struct CUmod_st*;
using CUfunction = struct CUfunc_st*;
using CUkernel = struct CUkern_st*;
using CUlibrary = struct CUlib_st*;
using CUstream = struct CUstream_st*;
using CUjit_option = int;
using CUlibraryOption = int;
enum CUresult { CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1 };
struct CUlaunchConfig {
  unsigned gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes;
  CUstream hStream;
  void* attrs;
  unsigned numAttrs;
};
extern "C" CUresult cuCtxGetCurrent(CUcontext*);
extern "C" CUresult cuKernelGetName(const char**, CUkernel);
extern "C" CUresult cuKernelGetFunction(CUfunction*, CUkernel);
extern "C" CUresult cuFuncGetModule(CUmodule*, CUfunction);
extern "C" CUresult cuKernelGetLibrary(CUlibrary*, CUkernel);
extern "C" CUresult cuLibraryGetModule(CUmodule*, CUlibrary);
