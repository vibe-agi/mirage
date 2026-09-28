// Offline, one-call evidence only. No CUDA API is called from a CUPTI callback.
#include <cupti.h>
#include <cuda_runtime_api.h>
// cupti.h already includes generated_cuda_meta.h; the real SDK file has no
// include guard and must not be included a second time.
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <mutex>

static_assert(CUPTI_API_VERSION == 130001, "This observer is bound to the reviewed image SDK");
namespace {
constexpr char target[] = "_ZN4vllm10persistent22persistent_topk_kernelILi2048ELj4EEEvNS0_20PersistentTopKParamsE";
#define API(name) {CUPTI_DRIVER_TRACE_CBID_##name, #name}
struct Api { unsigned id; const char* name; };
constexpr Api apis[]{
    API(cuModuleLoad), API(cuModuleLoadData), API(cuModuleLoadDataEx), API(cuModuleLoadFatBinary),
    API(cuModuleUnload), API(cuCtxGetCurrent), API(cuLaunchKernel), API(cuLaunchKernel_ptsz),
    API(cuFuncGetModule), API(cuLaunchKernelEx), API(cuLaunchKernelEx_ptsz), API(cuLibraryLoadData),
    API(cuLibraryLoadFromFile), API(cuLibraryUnload), API(cuLibraryGetModule),
    API(cuKernelGetFunction), API(cuKernelGetName), API(cuKernelGetLibrary)};
#undef API
struct Frame { unsigned call, parent, id, correlation; };
struct Thread {
  unsigned id{}, depth{}, query{};
  const char* origin{"provider-setup"};
  Frame frames[64]{};
};
thread_local Thread thread;
struct State {
  std::mutex mutex;
  std::atomic<bool> active{};
  bool started{};
  std::FILE* file{};
  int directory{-1};
  CUpti_SubscriberHandle subscriber{};
  unsigned seq{}, threads{}, open_calls{}, launches{}, images{}, errors{};
  std::size_t image_bytes{};
} state;

template<class T> std::uintptr_t address(T* value) { return reinterpret_cast<std::uintptr_t>(value); }
void quoted(const char* value) {
  std::fputc('"', state.file);
  for (const auto* p = reinterpret_cast<const unsigned char*>(value); *p; ++p) {
    if (*p == '"' || *p == '\\') std::fprintf(state.file, "\\%c", *p);
    else if (*p < 32) std::fprintf(state.file, "\\u%04x", *p);
    else std::fputc(*p, state.file);
  }
  std::fputc('"', state.file);
}
unsigned thread_id() {
  if (!thread.id) thread.id = ++state.threads;
  return thread.id;
}
bool prefix(const char* event, bool with_thread = true) {
  if (state.seq >= 65535 || (with_thread && thread_id() > 64)) { ++state.errors; return false; }
  std::fprintf(state.file, "{\"seq\":%u,\"event\":\"%s\"", ++state.seq, event);
  if (with_thread) std::fprintf(state.file, ",\"thread\":%u", thread.id);
  return true;
}
void error(const char* message) {
  ++state.errors;
  if (state.file && prefix("error")) {
    std::fputs(",\"reason\":", state.file); quoted(message); std::fputs("}\n", state.file);
  }
}
struct Arguments { std::uintptr_t input{}, slot{}, output{}; };
template<class Input, class Output>
Arguments copied(Input* input, Output* slot, bool successful_exit) {
  return {address(input), address(slot), successful_exit && slot ? address(*slot) : 0};
}
Arguments arguments(unsigned id, const void* raw, bool successful_exit) {
  // Exact generated_cuda_meta.h fields; output pointees are read only on successful EXIT.
#define OUTPUT(api, input, output) \
  case CUPTI_DRIVER_TRACE_CBID_##api: { const auto& p = *static_cast<const api##_params*>(raw); \
    return copied(p.input, p.output, successful_exit); }
#define INPUT(api, input) \
  case CUPTI_DRIVER_TRACE_CBID_##api: { const auto& p = *static_cast<const api##_params*>(raw); \
    return {address(p.input), 0, 0}; }
  switch (id) {
    OUTPUT(cuModuleLoad, fname, module)
    OUTPUT(cuModuleLoadData, image, module)
    OUTPUT(cuModuleLoadDataEx, image, module)
    OUTPUT(cuModuleLoadFatBinary, fatCubin, module)
    OUTPUT(cuLibraryLoadData, code, library)
    OUTPUT(cuLibraryLoadFromFile, fileName, library)
    OUTPUT(cuKernelGetFunction, kernel, pFunc)
    OUTPUT(cuFuncGetModule, hfunc, hmod)
    OUTPUT(cuKernelGetLibrary, kernel, pLib)
    OUTPUT(cuLibraryGetModule, library, pMod)
    OUTPUT(cuKernelGetName, hfunc, name)
    INPUT(cuModuleUnload, hmod)
    INPUT(cuLibraryUnload, library)
    INPUT(cuLaunchKernel, f)
    INPUT(cuLaunchKernel_ptsz, f)
    INPUT(cuLaunchKernelEx, f)
    INPUT(cuLaunchKernelEx_ptsz, f)
    case CUPTI_DRIVER_TRACE_CBID_cuCtxGetCurrent: {
      const auto& p = *static_cast<const cuCtxGetCurrent_params*>(raw);
      return copied(static_cast<void*>(nullptr), p.pctx, successful_exit);
    }
    default: error("unknown enabled driver callback"); return {};
  }
#undef INPUT
#undef OUTPUT
}
bool write_all(int fd, const char* bytes, std::size_t size) {
  while (size) {
    const auto count = ::write(fd, bytes, size);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) return false;
    bytes += count; size -= static_cast<std::size_t>(count);
  }
  return true;
}

void CUPTIAPI callback(void*, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void* raw) noexcept {
  if (!state.active.load()) return;
  try {
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.active.load()) return;
    if (!raw) { error("null CUPTI callback data"); return; }
    if (domain == CUPTI_CB_DOMAIN_DRIVER_API) {
      const char* name{};
      for (const auto& api : apis) if (api.id == id) name = api.name;
      if (!name) { error("unexpected driver callback ID"); return; }
      const auto& data = *static_cast<const CUpti_CallbackData*>(raw);
      if (!data.functionParams) { error("missing generated driver parameters"); return; }
      const bool enter = data.callbackSite == CUPTI_API_ENTER;
      if (!enter && data.callbackSite != CUPTI_API_EXIT) { error("unknown callback site"); return; }
      if ((enter && thread.depth == 64) || (!enter && !thread.depth)) {
        error("unbalanced or over-bound callback stack"); return;
      }
      Frame frame{};
      if (enter) {
        frame = {state.seq + 1, thread.depth ? thread.frames[thread.depth - 1].call : 0, id, data.correlationId};
        thread.frames[thread.depth++] = frame; ++state.open_calls;
      } else {
        frame = thread.frames[--thread.depth]; --state.open_calls;
        if (frame.id != id || frame.correlation != data.correlationId || !data.functionReturnValue) {
          error("driver EXIT does not match its ENTER"); return;
        }
      }
      const int status = enter ? -1 : static_cast<int>(*static_cast<const CUresult*>(data.functionReturnValue));
      const auto values = arguments(id, data.functionParams, !enter && status == CUDA_SUCCESS);
      if (!prefix(enter ? "driver_enter" : "driver_exit")) return;
      std::fprintf(state.file,
          ",\"call\":%u,\"parent\":%u,\"api\":\"%s\",\"cbid\":%u,\"correlation\":%u,"
          "\"context\":\"%" PRIxPTR "\",\"input\":\"%" PRIxPTR "\",\"slot\":\"%" PRIxPTR
          "\",\"origin\":\"%s\",\"query\":%u",
          frame.call, frame.parent, name, id, frame.correlation, address(data.context), values.input,
          values.slot, thread.origin, thread.query);
      if (!enter) std::fprintf(state.file, ",\"status\":%d,\"output\":\"%" PRIxPTR "\"", status, values.output);
      std::fputs("}\n", state.file);
    } else if (domain == CUPTI_CB_DOMAIN_RESOURCE) {
      if (id != CUPTI_CBID_RESOURCE_MODULE_LOADED && id != CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING) {
        error("unexpected resource callback ID"); return;
      }
      const auto& data = *static_cast<const CUpti_ResourceData*>(raw);
      if (!data.resourceDescriptor) { error("missing module resource descriptor"); return; }
      const auto& module = *static_cast<const CUpti_ModuleResourceData*>(data.resourceDescriptor);
      char filename[64]{};
      if (id == CUPTI_CBID_RESOURCE_MODULE_LOADED) {
        if (!module.pCubin || module.cubinSize < 64 || module.cubinSize > 128 * 1024 * 1024 ||
            state.images >= 512 || module.cubinSize > 256 * 1024 * 1024 - state.image_bytes) {
          error("module resource exceeds finite capture bounds"); return;
        }
        std::snprintf(filename, sizeof(filename), "module-%u.cubin", state.seq + 1);
        const int fd = ::openat(state.directory, filename, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd < 0) { error("cannot create private resource image"); return; }
        bool ok = write_all(fd, module.pCubin, module.cubinSize);
        if (::fsync(fd) != 0) ok = false;
        if (::close(fd) != 0) ok = false;
        if (!ok) { error("cannot durably copy callback-owned cubin"); return; }
        ++state.images; state.image_bytes += module.cubinSize;
      }
      if (!prefix(id == CUPTI_CBID_RESOURCE_MODULE_LOADED ? "module_loaded" : "module_unload")) return;
      std::fprintf(state.file, ",\"parent\":%u,\"origin\":\"%s\",\"query\":%u,"
          "\"context\":\"%" PRIxPTR "\",\"module_id\":%u",
          thread.depth ? thread.frames[thread.depth - 1].call : 0, thread.origin, thread.query,
          address(data.context), module.moduleId);
      if (id == CUPTI_CBID_RESOURCE_MODULE_LOADED)
        std::fprintf(state.file, ",\"file\":\"%s\",\"bytes\":%zu", filename, module.cubinSize);
      std::fputs("}\n", state.file);
    }
  } catch (...) {
    // The C callback never unwinds into CUPTI. This observation can no longer pass.
    state.active.store(false);
  }
}

template<class Input, class Output, class Function>
bool query(unsigned ordinal, const char* api, Input* input, Output* output, Function function) {
  thread.origin = "observer-query"; thread.query = ordinal;
  const auto status = function();  // Outside the CUPTI callback and without the log mutex held.
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    if (prefix("query")) std::fprintf(state.file,
        ",\"query\":%u,\"api\":\"%s\",\"input\":\"%" PRIxPTR
        "\",\"output\":\"%" PRIxPTR "\",\"status\":%d}\n",
        ordinal, api, address(input), status == CUDA_SUCCESS ? address(*output) : 0, static_cast<int>(status));
  }
  thread.origin = "provider-setup"; thread.query = 0;
  return status == CUDA_SUCCESS;
}

int finish() {
  const auto status = state.subscriber ? cuptiUnsubscribe(state.subscriber) : CUPTI_SUCCESS;
  state.subscriber = nullptr;
  const bool active = state.active.exchange(false);
  std::lock_guard<std::mutex> lock(state.mutex);
  if (!active || state.open_calls || state.launches != 1) error("incomplete observer lifetime or original launch");
  if (prefix("end", false)) std::fprintf(state.file,
      ",\"launches\":%u,\"errors\":%u,\"unsubscribe_status\":%d}\n",
      state.launches, state.errors, static_cast<int>(status));
  bool ok = status == CUPTI_SUCCESS && state.errors == 0 && !std::ferror(state.file);
  if (std::fflush(state.file) != 0 || ::fsync(::fileno(state.file)) != 0) ok = false;
  if (std::fclose(state.file) != 0) ok = false;
  state.file = nullptr;
  if (::fsync(state.directory) != 0) ok = false;
  if (::close(state.directory) != 0) ok = false;
  state.directory = -1;
  return ok ? 0 : -1;
}
}  // namespace

extern "C" int mirage_module_link_begin(const char* directory) {
  if (state.started || !directory || directory[0] != '/') return -1;
  state.started = true;
  state.directory = ::open(directory, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (state.directory < 0) return -1;
  struct stat info{};
  if (::fstat(state.directory, &info) != 0 || (info.st_mode & 077) || info.st_uid != ::getuid()) {
    ::close(state.directory); state.directory = -1; return -1;
  }
  const int fd = ::openat(state.directory, "trace.jsonl", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0) { ::close(state.directory); state.directory = -1; return -1; }
  state.file = ::fdopen(fd, "wb");
  if (!state.file) { ::close(fd); ::close(state.directory); state.directory = -1; return -1; }
  prefix("begin", false);
  std::fprintf(state.file, ",\"schema_version\":1,\"cupti_api_version\":%u}\n",
               static_cast<unsigned>(CUPTI_API_VERSION));
  state.active.store(true);
  std::uint32_t version{};
  bool ok = cuptiGetVersion(&version) == CUPTI_SUCCESS && version == CUPTI_API_VERSION;
  if (ok) ok = cuptiSubscribe(&state.subscriber, callback, nullptr) == CUPTI_SUCCESS;
  for (const auto& api : apis)
    if (ok) ok = cuptiEnableCallback(1, state.subscriber, CUPTI_CB_DOMAIN_DRIVER_API, api.id) == CUPTI_SUCCESS;
  for (auto id : {CUPTI_CBID_RESOURCE_MODULE_LOADED, CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING})
    if (ok) ok = cuptiEnableCallback(1, state.subscriber, CUPTI_CB_DOMAIN_RESOURCE, id) == CUPTI_SUCCESS;
  if (!ok) {
    { std::lock_guard<std::mutex> lock(state.mutex); error("SDK/runtime version or finite CUPTI subscription failed"); }
    finish(); return -1;
  }
  return 0;
}

extern "C" int mirage_module_link_end() {
  if (!state.file) return -1;
  return finish();
}

extern "C" cudaError_t __cudaLaunchKernel(cudaKernel_t raw_kernel, dim3 grid, dim3 block,
                                          void** parameters, std::size_t shared, cudaStream_t stream) {
  using Launch = cudaError_t (*)(cudaKernel_t, dim3, dim3, void**, std::size_t, cudaStream_t);
  static auto next = reinterpret_cast<Launch>(::dlsym(RTLD_NEXT, "__cudaLaunchKernel"));
  if (!next) return cudaErrorUnknown;
  if (!state.active.load()) return next(raw_kernel, grid, block, parameters, shared, stream);
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    ++state.launches;
    if (prefix("launch_begin")) std::fprintf(state.file,
        ",\"kernel\":\"%" PRIxPTR "\",\"stream\":\"%" PRIxPTR "\","
        "\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"shared_bytes\":%zu}\n",
        address(raw_kernel), address(stream), grid.x, grid.y, grid.z, block.x, block.y, block.z, shared);
  }
  const auto kernel = reinterpret_cast<CUkernel>(raw_kernel);
  CUcontext context{}; CUfunction function{}; CUmodule module{}, library_module{}; CUlibrary library{};
  const char* name{};
  const bool complete =
      query(1, "cuCtxGetCurrent", static_cast<void*>(nullptr), &context, [&] { return cuCtxGetCurrent(&context); }) &&
      query(2, "cuKernelGetName", kernel, &name, [&] { return cuKernelGetName(&name, kernel); }) &&
      query(3, "cuKernelGetFunction", kernel, &function, [&] { return cuKernelGetFunction(&function, kernel); }) &&
      query(4, "cuFuncGetModule", function, &module, [&] { return cuFuncGetModule(&module, function); }) &&
      query(5, "cuKernelGetLibrary", kernel, &library, [&] { return cuKernelGetLibrary(&library, kernel); }) &&
      query(6, "cuLibraryGetModule", library, &library_module, [&] { return cuLibraryGetModule(&library_module, library); });
  const bool named = name && std::strncmp(name, target, sizeof(target)) == 0;
  if (!complete || !named) {
    std::lock_guard<std::mutex> lock(state.mutex); error("original kernel query failed or entry differs");
  }
  thread.origin = "provider-forward";
  const auto status = next(raw_kernel, grid, block, parameters, shared, stream);
  thread.origin = "provider-setup";
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    if (prefix("launch_end")) {
      std::fprintf(state.file, ",\"status\":%d,\"entry\":", static_cast<int>(status));
      quoted(named ? name : ""); std::fputs("}\n", state.file);
    }
  }
  return status;
}
