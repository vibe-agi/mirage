#pragma once
// Reuse the same external Driver SDK boundary, not an internal fake backend.
#include "../../../linear/tests/fakes/cuda.h"
extern "C" CUresult cuMemsetD8Async(CUdeviceptr,unsigned char,std::size_t,CUstream);
extern "C" CUresult cuMemAlloc(CUdeviceptr*,std::size_t);
extern "C" CUresult cuMemFree(CUdeviceptr);
extern "C" CUresult cuMemcpyHtoD(CUdeviceptr,const void*,std::size_t);
extern "C" CUresult cuCtxSynchronize();
