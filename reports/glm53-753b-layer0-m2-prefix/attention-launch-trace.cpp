// Mirage offline diagnostic only; not linked into the online Runtime.
// Reuses the CUDA-13 runtime observation used for the original M1 receipt.
// Unlike that old diagnostic, query only the known 11/7 parameters: probing
// until cuFuncGetParamInfo fails would itself introduce a CUDA API error.
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstring>

namespace { thread_local int last_chunks; }
extern "C" int mirage_attention_chunks_per_block() { return last_chunks; }

extern "C" cudaError_t __cudaLaunchKernel(cudaKernel_t kernel, dim3 grid, dim3 block,
                                         void** args, std::size_t shared, cudaStream_t stream) {
  using Launch = cudaError_t (*)(cudaKernel_t, dim3, dim3, void**, std::size_t, cudaStream_t);
  static auto next = reinterpret_cast<Launch>(dlsym(RTLD_NEXT, "__cudaLaunchKernel"));
  if (!next) return cudaErrorUnknown;
  const char* name{};
  const auto handle = reinterpret_cast<CUkernel>(kernel);
  constexpr const char* decode =
      "_ZN10flashinfer16sparse_mla_sm12031sparse_mla_decode_dsv3_2_kernelIL9ModelType2ELi64ELi2048ELi64EEEvPK13__nv_bfloat16PKhPKiPS3_PfS9_iiifm";
  constexpr const char* merge =
      "_ZN10flashinfer16sparse_mla_sm12035sparse_mla_decode_dsv4_merge_kernelILi64ELi512ELi64ELi8EEEvPK13__nv_bfloat16PKfPS2_PfS6_ii";
  bool observed = false;
  int observed_chunks = 0;
  if (cuKernelGetName(&name, handle) == CUDA_SUCCESS && name &&
      (std::strcmp(name, decode) == 0 || std::strcmp(name, merge) == 0)) {
    observed = true;
    const bool is_decode = std::strcmp(name, decode) == 0;
    if (is_decode) last_chunks = 0;
    const std::size_t count = is_decode ? 11 : 7;
    std::fprintf(stderr, "MIRAGE_MLA_LAUNCH name=%s grid=%u,%u,%u block=%u,%u,%u shared=%zu stream=%p\n",
                 name, grid.x, grid.y, grid.z, block.x, block.y, block.z, shared,
                 static_cast<void*>(stream));
    CUfunction function{};
    bool valid = args && cuKernelGetFunction(&function, handle) == CUDA_SUCCESS;
    for (std::size_t i = 0; valid && i < count; ++i) {
      std::size_t offset{}, size{};
      const std::size_t expected_offset = is_decode ?
          (i < 6 ? i * 8 : i < 10 ? 48 + (i - 6) * 4 : 64) :
          (i < 5 ? i * 8 : 40 + (i - 5) * 4);
      const std::size_t expected_size = is_decode ? (i < 6 || i == 10 ? 8 : 4) : (i < 5 ? 8 : 4);
      valid = cuFuncGetParamInfo(function, i, &offset, &size) == CUDA_SUCCESS &&
              offset == expected_offset && size == expected_size && args[i];
      if (!valid) break;
      std::fprintf(stderr, "MIRAGE_MLA_PARAM index=%zu offset=%zu size=%zu hex=", i, offset, size);
      const auto* bytes = static_cast<const unsigned char*>(args[i]);
      for (std::size_t j = 0; j < size; ++j) std::fprintf(stderr, "%02x", bytes[j]);
      std::fputc('\n', stderr);
    }
    std::fprintf(stderr, "MIRAGE_MLA_ABI valid=%d parameters=%zu\n", valid ? 1 : 0, count);
    if (!valid) last_chunks = 0;
    if (valid && is_decode) std::memcpy(&observed_chunks, args[8], sizeof(observed_chunks));
    std::fflush(stderr);
  }
  const auto status = next(kernel, grid, block, args, shared, stream);
  if (observed) {
    if (status != cudaSuccess) last_chunks = 0;
    else if (observed_chunks > 0) last_chunks = observed_chunks;
    std::fprintf(stderr, "MIRAGE_MLA_RETURN status=%d\n", static_cast<int>(status));
    std::fflush(stderr);
  }
  return status;
}
