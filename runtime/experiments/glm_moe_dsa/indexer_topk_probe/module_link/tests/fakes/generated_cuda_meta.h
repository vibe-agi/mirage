// Host external-SDK adapter. Field names/layouts follow the copied 130001 SDK.
#pragma once
#include "cuda.h"
struct cuCtxGetCurrent_params { CUcontext* pctx; };
struct cuModuleLoad_params { CUmodule* module; const char* fname; };
struct cuModuleLoadData_params { CUmodule* module; const void* image; };
struct cuModuleLoadDataEx_params {
  CUmodule* module; const void* image; unsigned numOptions; CUjit_option* options; void** optionValues;
};
struct cuModuleLoadFatBinary_params { CUmodule* module; const void* fatCubin; };
struct cuModuleUnload_params { CUmodule hmod; };
struct cuLibraryLoadData_params {
  CUlibrary* library; const void* code; CUjit_option* jitOptions; void** jitOptionsValues;
  unsigned numJitOptions; CUlibraryOption* libraryOptions; void** libraryOptionValues;
  unsigned numLibraryOptions;
};
struct cuLibraryLoadFromFile_params {
  CUlibrary* library; const char* fileName; CUjit_option* jitOptions; void** jitOptionsValues;
  unsigned numJitOptions; CUlibraryOption* libraryOptions; void** libraryOptionValues;
  unsigned numLibraryOptions;
};
struct cuLibraryUnload_params { CUlibrary library; };
struct cuLibraryGetModule_params { CUmodule* pMod; CUlibrary library; };
struct cuKernelGetFunction_params { CUfunction* pFunc; CUkernel kernel; };
struct cuKernelGetLibrary_params { CUlibrary* pLib; CUkernel kernel; };
struct cuKernelGetName_params { const char** name; CUkernel hfunc; };
struct cuFuncGetModule_params { CUmodule* hmod; CUfunction hfunc; };
struct cuLaunchKernel_params {
  CUfunction f;
  unsigned gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes;
  CUstream hStream; void** kernelParams; void** extra;
};
using cuLaunchKernel_ptsz_params = cuLaunchKernel_params;
struct cuLaunchKernelEx_params { const CUlaunchConfig* config; CUfunction f; void** kernelParams; void** extra; };
using cuLaunchKernelEx_ptsz_params = cuLaunchKernelEx_params;
