#include "fake_driver.hpp"
#include <cublas_v2.h>
#include <cstring>
#include <cstdio>
#include <cstdlib>

namespace qwen_basic_fake {
State state;
void reset() {
  if (state.module_live || state.stream_live || state.memory_live || state.pending || state.handle_live) std::abort();
  state = {};
}
void check(bool value) { if (!value) { std::fputs("invalid external Driver fixture call\n", stderr); std::abort(); } }
}
using namespace qwen_basic_fake;
struct cublasContext { bool host{}, math{}; } handle;
extern "C" {
CUresult cuInit(unsigned) { return state.ok(Api::init) ? 0 : 1; }
CUresult cuCtxGetCurrent(CUcontext* out) {
  if (!state.ok(Api::current)) return 1;
  *out = state.current; return 0;
}
CUresult cuCtxGetDevice(CUdevice* out) {
  if (!state.ok(Api::device)) return 1;
  *out = 0; return 0;
}
CUresult cuDeviceGetAttribute(int* out, CUdevice_attribute a, CUdevice) {
  if (!state.ok(Api::attribute)) return 1;
  *out = a == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ? state.major :
         a == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR ? state.minor : state.sms;
  return 0;
}
CUresult cuCtxPushCurrent(CUcontext value) {
  if (!state.ok(Api::push)) return 1;
  state.previous = state.current; state.current = value; return 0;
}
CUresult cuCtxPopCurrent(CUcontext* out) {
  if (!state.ok(Api::pop)) return 1;
  *out = state.current; state.current = state.previous; return 0;
}
CUresult cuModuleLoadData(CUmodule* out, const void* image) {
  if (!state.ok(Api::module_load)) return 1;
  check(image && !state.module_live); state.module_live = true; *out = reinterpret_cast<void*>(0x4000); return 0;
}
CUresult cuModuleUnload(CUmodule module) {
  if (!state.ok(Api::module_unload)) return 1;
  check(module && state.module_live && !state.pending); state.module_live = false; return 0;
}
CUresult cuModuleGetFunction(CUfunction* out, CUmodule module, const char* name) {
  if (!state.ok(Api::function)) return 1;
  check(module && state.module_live);
  constexpr const char* names[]{"qwen3_basic_embedding", "qwen3_basic_norm",
                                "qwen3_basic_greedy", "qwen3_basic_top8",
                                "qwen3_basic_embedding_validate", "qwen3_basic_embedding_rows"};
  for (std::size_t i = 0; i < std::size(names); ++i) if (std::strcmp(names[i], name) == 0) {
    *out = reinterpret_cast<void*>(0x5000 + i * 256); return 0;
  }
  return 1;
}
CUresult cuFuncLoad(CUfunction f) { check(f && state.module_live); return state.ok(Api::function_load) ? 0 : 1; }
CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz,
    unsigned bx, unsigned by, unsigned bz, unsigned shared, CUstream stream, void** args, void** extra) {
  if (!state.ok(Api::launch)) return 1;
  check(f && state.module_live && gx >= 1 && gx <= 1024 && gy == 1 && gz == 1 && by == 1 && bz == 1 &&
        shared == 0 && stream && args && !extra);
  state.last_function = f; state.last_stream = stream; state.threads = bx; state.blocks = gx;
  const auto index = (reinterpret_cast<std::uintptr_t>(f) - 0x5000) / 256;
  const std::size_t count = index == 1 || index == 5 ? 4 : index == 2 || index == 4 ? 2 : 3;
  for (std::size_t i = 0; i < count; ++i) state.arguments[i] = *static_cast<CUdeviceptr*>(args[i]);
  if (index == 1) state.mode = *static_cast<unsigned*>(args[4]);
  if (index == 4) {
    check(gx == 1);
    state.validation_input = state.arguments[0]; state.validation_workspace = state.arguments[1];
    state.validation_tokens = *static_cast<unsigned*>(args[2]);
    check(state.validation_tokens > 1 && state.validation_tokens <= 1024);
  }
  if (index == 5) check(state.validation_tokens == gx && state.arguments[3] == state.validation_workspace);
  state.pending = true;
  return 0;
}
CUresult cuStreamCreate(CUstream* out, unsigned flags) {
  if (!state.ok(Api::stream_create)) return 1;
  check(!state.stream_live && flags == CU_STREAM_NON_BLOCKING);
  state.stream_live = true; *out = reinterpret_cast<void*>(0x6000); return 0;
}
CUresult cuStreamSynchronize(CUstream stream) {
  if (!state.ok(Api::synchronize)) return 1;
  check(stream); state.pending = false; return 0;
}
CUresult cuStreamDestroy(CUstream stream) {
  if (!state.ok(Api::stream_destroy)) return 1;
  check(stream && state.stream_live && !state.pending); state.stream_live = false; return 0;
}
CUresult cuMemAlloc(CUdeviceptr* out, std::size_t bytes) {
  if (!state.ok(Api::allocate)) return 1;
  check(!state.memory_live && bytes); state.memory_live = true; state.allocation_bytes = bytes;
  *out = 0x400000000ULL; return 0;
}
CUresult cuMemFree(CUdeviceptr memory) {
  if (!state.ok(Api::release)) return 1;
  check(memory == 0x400000000ULL && state.memory_live && !state.pending); state.memory_live = false; return 0;
}
CUresult cuMemsetD8Async(CUdeviceptr memory, unsigned char value, std::size_t bytes, CUstream stream) {
  if (!state.ok(Api::zero)) return 1;
  check(memory >= 0x400000000ULL && !value && bytes && stream && state.memory_live);
  state.pending = true; return 0;
}
cublasStatus_t cublasCreate(cublasHandle_t* out) {
  if (!state.ok(Api::handle_create)) return CUBLAS_STATUS_INTERNAL_ERROR;
  check(!state.handle_live); state.handle_live = true; handle = {}; *out = &handle; return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasDestroy(cublasHandle_t value) {
  if (!state.ok(Api::handle_destroy)) return CUBLAS_STATUS_INTERNAL_ERROR;
  check(value == &handle && state.handle_live && !state.pending);
  state.handle_live = false; return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetMathMode(cublasHandle_t value, cublasMath_t mode) {
  if (!state.ok(Api::math_mode)) return CUBLAS_STATUS_INTERNAL_ERROR;
  check(value == &handle && mode == CUBLAS_DEFAULT_MATH); handle.math = true; return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetPointerMode(cublasHandle_t value, cublasPointerMode_t mode) {
  if (!state.ok(Api::pointer_mode)) return CUBLAS_STATUS_INTERNAL_ERROR;
  check(value == &handle && mode == CUBLAS_POINTER_MODE_HOST); handle.host = true; return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetStream(cublasHandle_t value, cudaStream_t stream) {
  if (!state.ok(Api::bind_stream)) return CUBLAS_STATUS_INTERNAL_ERROR;
  check(value == &handle && state.handle_live); state.bound_stream = stream; state.bound_workspace = nullptr;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetWorkspace(cublasHandle_t value, void* workspace, std::size_t bytes) {
  if (!state.ok(Api::bind_workspace)) return CUBLAS_STATUS_INTERNAL_ERROR;
  check(value == &handle && state.handle_live && (workspace ? bytes == 33554432 : bytes == 0));
  state.bound_workspace = workspace; return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGemmEx(cublasHandle_t value, cublasOperation_t ta, cublasOperation_t tb,
    int m, int n, int k, const void* alpha, const void* a, cudaDataType at, int lda,
    const void* b, cudaDataType bt, int ldb, const void* beta, void* c,
    cudaDataType ct, int ldc, cublasComputeType_t compute, cublasGemmAlgo_t algo) {
  if (!state.ok(Api::gemm)) return CUBLAS_STATUS_INTERNAL_ERROR;
  check(value == &handle && state.handle_live && handle.math && handle.host &&
        state.bound_stream && state.bound_workspace && ta == CUBLAS_OP_T && tb == CUBLAS_OP_N &&
        ((m == 128 && n >= 1 && n <= 1024) || (m == 151936 && n == 1)) &&
        k == 2048 && lda == 2048 && ldb == 2048 && ldc == m &&
        *static_cast<const float*>(alpha) == 1.0F && *static_cast<const float*>(beta) == 0.0F &&
        at == CUDA_R_16BF && bt == CUDA_R_16BF && ct == CUDA_R_16BF &&
        compute == CUBLAS_COMPUTE_32F && algo == CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  state.gemm_width = m; state.gemm_tokens = n;
  if (state.memory_live) {
    const auto fits = [](const void* pointer, std::size_t bytes) {
      const auto start = reinterpret_cast<std::uintptr_t>(pointer);
      return start >= 0x400000000ULL && start <= 0x400000000ULL + state.allocation_bytes &&
          bytes <= 0x400000000ULL + state.allocation_bytes - start;
    };
    check(fits(a, static_cast<std::size_t>(m) * k * 2) &&
          fits(b, static_cast<std::size_t>(n) * k * 2) &&
          fits(c, static_cast<std::size_t>(m) * n * 2) && fits(state.bound_workspace, 33554432));
    if (m == 128) state.warmed_gate_tokens[static_cast<std::size_t>(n)] = true;
  }
  state.gemm_input = b; state.gemm_weight = a; state.gemm_output = c;
  state.gemm_workspace = state.bound_workspace; state.last_stream = state.bound_stream; state.pending = true;
  return CUBLAS_STATUS_SUCCESS;
}
}
