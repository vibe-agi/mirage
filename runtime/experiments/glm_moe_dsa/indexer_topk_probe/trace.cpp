// Offline CUDA-13 observation only. Never linked into a Mirage online Plugin.
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <cinttypes>
#include <cstdio>
#include <cstring>

namespace {
struct Capture {
  std::FILE* file{};
  unsigned launches{}, memsets{}, errors{};
};
thread_local Capture capture;
thread_local unsigned memset_depth{};

void quoted(const char* text) {
  std::fputc('"', capture.file);
  for (const auto* p = reinterpret_cast<const unsigned char*>(text); *p; ++p) {
    if (*p == '"' || *p == '\\') std::fprintf(capture.file, "\\%c", *p);
    else if (*p < 32) std::fprintf(capture.file, "\\u%04x", *p);
    else std::fputc(*p, capture.file);
  }
  std::fputc('"', capture.file);
}

void error(const char* reason) {
  ++capture.errors;
  if (!capture.file) return;
  std::fputs("{\"event\":\"capture_error\",\"reason\":", capture.file);
  quoted(reason);
  std::fputs("}\n", capture.file);
}

struct Parameter {
  std::size_t offset{}, size{};
  unsigned char bytes[256]{};
};

using Launch = cudaError_t (*)(cudaKernel_t, dim3, dim3, void**, std::size_t, cudaStream_t);
using Memset = cudaError_t (*)(void*, int, std::size_t, cudaStream_t);

cudaError_t observed_memset(const char* api, Memset next, void* destination,
                           int value, std::size_t bytes, cudaStream_t stream) {
  if (!next) {
    error("cannot resolve original memset");
    return cudaErrorUnknown;
  }
  const bool observe = capture.file && memset_depth == 0;
  ++memset_depth;
  const auto status = next(destination, value, bytes, stream);
  --memset_depth;
  if (observe) {
    ++capture.memsets;
    std::fprintf(capture.file,
                 "{\"event\":\"memset\",\"api\":\"%s\",\"destination\":\"%" PRIxPTR
                 "\",\"stream\":\"%" PRIxPTR "\",\"value\":%d,\"bytes\":%zu,\"status\":%d}\n",
                 api, reinterpret_cast<std::uintptr_t>(destination),
                 reinterpret_cast<std::uintptr_t>(stream), value, bytes, static_cast<int>(status));
  }
  return status;
}
}  // namespace

extern "C" int mirage_topk_capture_begin(const char* path) {
  if (capture.file || path == nullptr || path[0] != '/') return -1;
  const int fd = ::open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0) return -1;
  auto* file = ::fdopen(fd, "wb");
  if (!file) { ::close(fd); return -1; }
  capture = {file, 0, 0, 0};
  std::fputs("{\"event\":\"begin\",\"schema_version\":1}\n", file);
  if (std::ferror(file)) {
    std::fclose(file);
    capture.file = nullptr;
    return -1;
  }
  return 0;
}

extern "C" int mirage_topk_capture_end() {
  if (!capture.file) return -1;
  if (capture.launches != 1 || capture.memsets != 1)
    error("expected one original persistent kernel and one row-state memset");
  std::fprintf(capture.file,
               "{\"event\":\"end\",\"launches\":%u,\"memsets\":%u,\"errors\":%u}\n",
               capture.launches, capture.memsets, capture.errors);
  int failed = capture.errors != 0 || std::ferror(capture.file);
  if (std::fflush(capture.file) != 0) failed = 1;
  if (::fsync(::fileno(capture.file)) != 0) failed = 1;
  if (std::fclose(capture.file) != 0) failed = 1;
  capture.file = nullptr;
  return failed ? -1 : 0;
}

extern "C" cudaError_t cudaMemsetAsync(void* destination, int value,
                                        std::size_t bytes, cudaStream_t stream) {
  static auto next = reinterpret_cast<Memset>(::dlsym(RTLD_NEXT, "cudaMemsetAsync"));
  return observed_memset("cudaMemsetAsync", next, destination, value, bytes, stream);
}

extern "C" cudaError_t cudaMemsetAsync_ptsz(void* destination, int value,
                                             std::size_t bytes, cudaStream_t stream) {
  static auto next = reinterpret_cast<Memset>(::dlsym(RTLD_NEXT, "cudaMemsetAsync_ptsz"));
  return observed_memset("cudaMemsetAsync_ptsz", next, destination, value, bytes, stream);
}

extern "C" cudaError_t __cudaLaunchKernel(cudaKernel_t kernel, dim3 grid, dim3 block,
                                          void** arguments, std::size_t shared, cudaStream_t stream) {
  static auto next = reinterpret_cast<Launch>(::dlsym(RTLD_NEXT, "__cudaLaunchKernel"));
  if (!next) { error("cannot resolve original CUDA-13 launch"); return cudaErrorUnknown; }
  if (!capture.file) return next(kernel, grid, block, arguments, shared, stream);
  const char* name{};
  const auto handle = reinterpret_cast<CUkernel>(kernel);
  if (cuKernelGetName(&name, handle) != CUDA_SUCCESS || name == nullptr) {
    error("cannot observe original CUDA kernel name");
    return cudaErrorUnknown;
  }
  if (std::strstr(name, "persistent_topk_kernel") == nullptr)
    return next(kernel, grid, block, arguments, shared, stream);
  if (std::strlen(name) > 2048 || arguments == nullptr) {
    error("invalid original kernel/argument metadata");
    return cudaErrorInvalidValue;
  }
  CUfunction function{};
  if (cuKernelGetFunction(&function, handle) != CUDA_SUCCESS) {
    error("cannot resolve the original CUkernel to CUfunction");
    return cudaErrorUnknown;
  }
  constexpr CUfunction_attribute attributes[]{
      CU_FUNC_ATTRIBUTE_BINARY_VERSION, CU_FUNC_ATTRIBUTE_PTX_VERSION,
      CU_FUNC_ATTRIBUTE_NUM_REGS, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
      CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES};
  constexpr const char* labels[]{"binary_version", "ptx_version", "registers", "static_shared_bytes",
                                  "max_threads_per_block", "max_dynamic_shared_bytes"};
  int values[6]{};
  for (unsigned i = 0; i < 6; ++i) {
    if (cuFuncGetAttribute(&values[i], attributes[i], function) != CUDA_SUCCESS) {
      error("cannot observe compiled function attributes");
      return cudaErrorUnknown;
    }
  }
  // The pinned original entry has one by-value struct. Observe that argument;
  // do not probe ordinal 1: a deliberate invalid CUDA query is a sanitizer error.
  Parameter parameters[1];
  constexpr unsigned count = 1;
  auto& parameter = parameters[0];
  const auto result = cuFuncGetParamInfo(function, 0, &parameter.offset, &parameter.size);
  if (result != CUDA_SUCCESS || parameter.size == 0 || parameter.size > sizeof(parameter.bytes) ||
      parameter.offset > 4096 || arguments[0] == nullptr) {
    error("invalid or unavailable compiled parameter information");
    return cudaErrorInvalidValue;
  }
  std::memcpy(parameter.bytes, arguments[0], parameter.size);
  const auto status = next(kernel, grid, block, arguments, shared, stream);
  ++capture.launches;
  std::fputs("{\"event\":\"launch\",\"api\":\"__cudaLaunchKernel\",\"name\":", capture.file);
  quoted(name);
  std::fprintf(capture.file,
               ",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"shared_bytes\":%zu,"
               "\"stream\":\"%" PRIxPTR "\",\"status\":%d,\"attributes\":{",
               grid.x, grid.y, grid.z, block.x, block.y, block.z, shared,
               reinterpret_cast<std::uintptr_t>(stream), static_cast<int>(status));
  for (unsigned i = 0; i < 6; ++i)
    std::fprintf(capture.file, "%s\"%s\":%d", i ? "," : "", labels[i], values[i]);
  std::fputs("},\"parameters\":[", capture.file);
  for (unsigned i = 0; i < count; ++i) {
    const auto& parameter = parameters[i];
    std::fprintf(capture.file, "%s{\"index\":%u,\"offset\":%zu,\"size\":%zu,\"hex\":\"",
                 i ? "," : "", i, parameter.offset, parameter.size);
    for (std::size_t j = 0; j < parameter.size; ++j)
      std::fprintf(capture.file, "%02x", parameter.bytes[j]);
    std::fputs("\"}", capture.file);
  }
  std::fputs("]}\n", capture.file);
  return status;
}
