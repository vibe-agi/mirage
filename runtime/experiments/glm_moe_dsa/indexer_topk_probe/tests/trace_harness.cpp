// Only the external CUDA/dlsym boundary is replaced. This is not a GPU Oracle.
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

extern "C" int mirage_topk_capture_begin(const char*);
extern "C" int mirage_topk_capture_end();

namespace {
bool bad_info{};
int launches{}, memsets{}, parameter_queries{};
struct Params {
  const float* input;
  std::int32_t* output;
  const std::int32_t* lengths;
  void* states;
  std::uint32_t rows, stride, topk, chunk, ctas, maximum;
};
static_assert(sizeof(Params) == 56);
cudaError_t next_launch(cudaKernel_t, dim3 grid, dim3 block, void** args,
                        std::size_t shared, cudaStream_t stream) {
  const auto& p = *static_cast<const Params*>(args[0]);
  if (grid.x != 1 || block.x != 1024 || shared != 35968 || stream != nullptr ||
      p.rows != 1 || p.stride != 256 || p.topk != 2048 || p.maximum != 128) return 1;
  ++launches;
  return cudaSuccess;
}
cudaError_t next_memset(void* pointer, int value, std::size_t bytes, cudaStream_t stream) {
  if (value != 0 || bytes != 3088 || stream != nullptr) return 1;
  std::memset(pointer, value, bytes);
  ++memsets;
  return cudaSuccess;
}
}

extern "C" void* topk_test_dlsym(void*, const char* name) {
  if (std::strcmp(name, "__cudaLaunchKernel") == 0)
    return reinterpret_cast<void*>(&next_launch);
  if (std::strcmp(name, "cudaMemsetAsync") == 0 || std::strcmp(name, "cudaMemsetAsync_ptsz") == 0)
    return reinterpret_cast<void*>(&next_memset);
  return nullptr;
}
extern "C" CUresult cuKernelGetName(const char** name, CUkernel) {
  *name = "synthetic_external_persistent_topk_kernel_for_host_protocol";
  return CUDA_SUCCESS;
}
extern "C" CUresult cuKernelGetFunction(CUfunction* function, CUkernel kernel) {
  *function = kernel;
  return CUDA_SUCCESS;
}
extern "C" CUresult cuFuncGetParamInfo(CUfunction, std::size_t index,
                                       std::size_t* offset, std::size_t* size) {
  ++parameter_queries;
  if (index != 0) return CUDA_ERROR_INVALID_VALUE;
  // The observer must record the external result, not assume offset zero.
  *offset = 16;
  *size = bad_info ? 10000 : 56;
  return CUDA_SUCCESS;
}
extern "C" CUresult cuFuncGetAttribute(int* result, CUfunction_attribute attribute, CUfunction) {
  switch (attribute) {
    case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *result = 1024; break;
    case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: *result = 0; break;
    case CU_FUNC_ATTRIBUTE_NUM_REGS: *result = 32; break;
    case CU_FUNC_ATTRIBUTE_PTX_VERSION: *result = 130; break;
    case CU_FUNC_ATTRIBUTE_BINARY_VERSION: *result = 121; break;
    case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: *result = 35968; break;
  }
  return CUDA_SUCCESS;
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  bad_info = std::strcmp(argv[2], "bad-info") == 0;
  float logits[256]{};
  std::int32_t output[2048]{}, length = 1;
  alignas(256) unsigned char workspace[4096]{};
  Params params{logits, output, &length, workspace, 1, 256, 2048, 256, 1, 128};
  void* arguments[]{&params};
  if (mirage_topk_capture_begin(argv[1]) != 0) return 3;
  const auto clear = std::strcmp(argv[2], "ptsz") == 0
      ? cudaMemsetAsync_ptsz(workspace, 0, 3088, nullptr)
      : cudaMemsetAsync(workspace, 0, 3088, nullptr);
  const auto run = __cudaLaunchKernel(reinterpret_cast<void*>(1), dim3(1), dim3(1024),
                                      arguments, 35968, nullptr);
  const auto finish = mirage_topk_capture_end();
  if (bad_info) return run != cudaSuccess && finish != 0 && launches == 0 ? 0 : 4;
  if (clear || run || finish || launches != 1 || memsets != 1 || parameter_queries != 1) return 5;
  return 0;
}
