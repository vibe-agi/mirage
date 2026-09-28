#pragma once

// Reuse the existing external-library types; only this additional entry point
// is needed. Production uses the installed CUDA/cuBLAS headers, not this file.
#include "../../../kw/tests/fakes/cublas_v2.h"

extern "C" cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType, int, long long,
    const void*, cudaDataType, int, long long, const void*, void*, cudaDataType,
    int, long long, int, cublasComputeType_t, cublasGemmAlgo_t);
