// Only the external CUDA/CUPTI/dlsym side is fake. observer.cpp is linked unchanged.
#include <cupti.h>
#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <set>
#include <string>
#include <thread>

extern "C" int mirage_module_link_begin(const char*);
extern "C" int mirage_module_link_end();
extern "C" cudaError_t __cudaLaunchKernel(cudaKernel_t, dim3, dim3, void**, std::size_t, cudaStream_t);
namespace {
CUpti_CallbackFunc callback{};
void* callback_data{};
unsigned inside_callback{}, correlation{}, forwards{}, unsubscribes{};
std::set<std::pair<unsigned, unsigned>> enabled;
std::string mode;
std::set<int> descriptors() {
  std::set<int> result;
  for (int fd = 0; fd < 1024; ++fd) if (::fcntl(fd, F_GETFD) != -1) result.insert(fd);
  return result;
}
constexpr char entry[] = "_ZN4vllm10persistent22persistent_topk_kernelILi2048ELj4EEEvNS0_20PersistentTopKParamsE";
const auto context = reinterpret_cast<CUcontext>(0xc0);
const auto kernel = reinterpret_cast<CUkernel>(0x10);
const auto function = reinterpret_cast<CUfunction>(0x20);
const auto module = reinterpret_cast<CUmodule>(0xa0);
const auto library = reinterpret_cast<CUlibrary>(0xe0);
void* arguments[]{reinterpret_cast<void*>(0x12340)};

void emit(CUpti_CallbackDomain domain, unsigned id, const void* data) {
  assert(enabled.count({domain, id}) == 1);
  ++inside_callback;
  callback(callback_data, domain, id, data);
  --inside_callback;
}

template<class Params, class Operation>
CUresult driver(unsigned id, const char* name, const Params& params, Operation operation) {
  assert(inside_callback == 0);  // Any CUDA call from the observer callback fails the test.
  CUresult status = CUDA_SUCCESS;
  std::uint64_t correlation_data{};
  CUpti_CallbackData data{CUPTI_API_ENTER, name, &params, nullptr, nullptr, context, 1,
                          &correlation_data, ++correlation};
  emit(CUPTI_CB_DOMAIN_DRIVER_API, id, &data);
  if ((mode == "query-fail" && id == 683) || (mode == "original-fail" && id == 307))
    status = CUDA_ERROR_INVALID_VALUE;
  else operation();
  data.callbackSite = CUPTI_API_EXIT;
  data.functionReturnValue = &status;
  if (mode == "callback-mismatch" && id == 683) ++data.correlationId;
  emit(CUPTI_CB_DOMAIN_DRIVER_API, id, &data);
  return status;
}

void resource(unsigned module_id = 22) {
  char bytes[64]{};
  std::memcpy(bytes, "\x7f" "ELF\x02\x01\x01", 7);
  bytes[16] = 2; bytes[18] = static_cast<char>(190);
  CUpti_ModuleResourceData image{module_id, mode == "resource-short" ? 1 : sizeof(bytes), bytes};
  CUpti_ResourceData data{context, {}, &image};
  emit(CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED, &data);
  std::memset(bytes, 0xcc, sizeof(bytes));  // CUPTI storage dies when its callback returns.
}

void module_load() {
  CUmodule result{};
  cuModuleLoadData_params params{&result, reinterpret_cast<void*>(0xb0)};
  driver(CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData, "cuModuleLoadData", params, [&] {
    if (mode == "cross-thread") {
      std::thread another([] { resource(); }); another.join();
    } else resource();
    if (mode == "two-resources") resource(23);
    result = module;
  });
}

cudaError_t next_launch(cudaKernel_t observed_kernel, dim3 grid, dim3 block, void** params,
                        std::size_t shared, cudaStream_t stream) {
  assert(inside_callback == 0 && observed_kernel == reinterpret_cast<cudaKernel_t>(kernel));
  assert(grid.x == 1 && grid.y == 1 && grid.z == 1 && block.x == 1024 && block.y == 1 && block.z == 1);
  assert(params == arguments && params[0] == reinterpret_cast<void*>(0x12340) && shared == 35968 && !stream);
  ++forwards;
  cuLaunchKernel_params launch{function, 1, 1, 1, 1024, 1, 1, 35968, nullptr, params, nullptr};
  driver(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, "cuLaunchKernel", launch, [] {});
  return mode == "original-fail" ? cudaErrorInvalidValue : cudaSuccess;
}
}  // namespace

extern "C" CUresult cuCtxGetCurrent(CUcontext* value) {
  return driver(304, "cuCtxGetCurrent", cuCtxGetCurrent_params{value}, [&] { *value = context; });
}
extern "C" CUresult cuKernelGetName(const char** value, CUkernel input) {
  assert(input == kernel);
  return driver(719, "cuKernelGetName", cuKernelGetName_params{value, input}, [&] { *value = entry; });
}
extern "C" CUresult cuKernelGetFunction(CUfunction* value, CUkernel input) {
  assert(input == kernel);
  return driver(683, "cuKernelGetFunction", cuKernelGetFunction_params{value, input}, [&] {
    if (mode == "query-load") module_load();
    *value = function;
  });
}
extern "C" CUresult cuFuncGetModule(CUmodule* value, CUfunction input) {
  assert(input == function);
  return driver(566, "cuFuncGetModule", cuFuncGetModule_params{value, input}, [&] { *value = module; });
}
extern "C" CUresult cuKernelGetLibrary(CUlibrary* value, CUkernel input) {
  assert(input == kernel);
  return driver(754, "cuKernelGetLibrary", cuKernelGetLibrary_params{value, input}, [&] { *value = library; });
}
extern "C" CUresult cuLibraryGetModule(CUmodule* value, CUlibrary input) {
  assert(input == library);
  return driver(682, "cuLibraryGetModule", cuLibraryGetModule_params{value, input}, [&] {
    *value = mode == "wrong-module" ? reinterpret_cast<CUmodule>(0xa1) : module;
  });
}
extern "C" CUptiResult cuptiGetVersion(std::uint32_t* value) { *value = 130001; return CUPTI_SUCCESS; }
extern "C" CUptiResult cuptiSubscribe(CUpti_SubscriberHandle* value, CUpti_CallbackFunc fn, void* user) {
  if (mode == "subscribe-fail") return CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED;
  callback = fn; callback_data = user; *value = reinterpret_cast<void*>(1); return CUPTI_SUCCESS;
}
extern "C" CUptiResult cuptiEnableCallback(std::uint32_t enable, CUpti_SubscriberHandle subscriber,
                                           CUpti_CallbackDomain domain, CUpti_CallbackId id) {
  assert(enable == 1 && subscriber == reinterpret_cast<void*>(1));
  if (mode == "enable-fail") return CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED;
  assert(enabled.insert({domain, id}).second);
  return CUPTI_SUCCESS;
}
extern "C" CUptiResult cuptiUnsubscribe(CUpti_SubscriberHandle subscriber) {
  assert(subscriber == reinterpret_cast<void*>(1)); ++unsubscribes;
  return mode == "unsubscribe-fail" ? CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED : CUPTI_SUCCESS;
}
extern "C" void* module_link_test_dlsym(void*, const char* name) {
  assert(std::strcmp(name, "__cudaLaunchKernel") == 0);
  return reinterpret_cast<void*>(next_launch);
}

int main(int argc, char** argv) {
  assert(argc == 3);
  mode = argv[2];
  const auto original_descriptors = descriptors();
  const auto begun = mirage_module_link_begin(argv[1]);
  if (mode == "subscribe-fail" || mode == "enable-fail") {
    assert(begun != 0 && mirage_module_link_end() != 0);
    assert(unsubscribes == (mode == "enable-fail" ? 1u : 0u));
    assert(descriptors() == original_descriptors);
    return 0;
  }
  assert(begun == 0);
  assert(mirage_module_link_begin(argv[1]) != 0);
  assert(enabled.size() == 20);
  if (mode == "library") {
    CUlibrary result{};
    cuLibraryLoadData_params params{&result, reinterpret_cast<void*>(0xb0), nullptr, nullptr, 0, nullptr, nullptr, 0};
    driver(678, "cuLibraryLoadData", params, [&] { resource(); result = library; });
  } else if (mode == "unscoped") resource();
  else if (mode != "query-load") module_load();
  assert(__cudaLaunchKernel(reinterpret_cast<cudaKernel_t>(kernel), dim3(1), dim3(1024),
                            arguments, 35968, nullptr) ==
         (mode == "original-fail" ? cudaErrorInvalidValue : cudaSuccess));
  const auto ended = mirage_module_link_end();
  const bool incomplete = mode == "query-fail" || mode == "callback-mismatch" ||
                          mode == "resource-short" || mode == "unsubscribe-fail";
  assert(incomplete ? ended != 0 : ended == 0);
  assert(mirage_module_link_end() != 0);
  assert(forwards == 1 && unsubscribes == 1 && inside_callback == 0);
  assert(descriptors() == original_descriptors);
  std::puts("external CUDA/CUPTI host protocol forwarded exactly once");
}
