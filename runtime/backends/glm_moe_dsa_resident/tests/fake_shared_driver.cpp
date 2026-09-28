#include "driver_test_support.hpp"

#include <cuda.h>

#include <cstring>
#include <memory>
#include <utility>

namespace shared_test {
State& state() { static State value; return value; }
void reset() { state() = State{}; }
bool record(Launch launch) {
  auto& s = state();
  s.launches.push_back(std::move(launch));
  return static_cast<int>(s.launches.size()) != s.fail_launch_at;
}
}  // namespace shared_test

CUresult cuInit(unsigned) { ++shared_test::state().init_calls; return 0; }
CUresult cuGetErrorName(CUresult, const char** output) { *output = "FAKE_FAILURE"; return 0; }
CUresult cuCtxGetCurrent(CUcontext* output) { *output = shared_test::state().context; return 0; }
CUresult cuCtxPushCurrent(CUcontext context) {
  auto& s = shared_test::state();
  if (s.fail_context_push) return 1;
  s.saved_context = s.context; s.context = context; return 0;
}
CUresult cuCtxPopCurrent(CUcontext* output) {
  auto& s = shared_test::state(); *output = s.context; s.context = s.saved_context; return 0;
}
CUresult cuCtxGetDevice(CUdevice* output) { *output = 0; return 0; }
CUresult cuDeviceGetAttribute(int* output, int attribute, CUdevice) {
  const auto& s = shared_test::state();
  *output = attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ? s.major :
      attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR ? s.minor : s.sms;
  return 0;
}
CUresult cuDriverGetVersion(int* output) { *output = shared_test::state().driver; return 0; }
CUresult cuModuleLoadData(CUmodule* output, const void*) {
  auto& s = shared_test::state();
  if (++s.load_attempts == s.fail_load_at) return 1;
  ++s.loaded_modules; *output = reinterpret_cast<void*>(0x2000 + s.load_attempts * 16); return 0;
}
CUresult cuModuleUnload(CUmodule) { ++shared_test::state().unloaded_modules; return 0; }
CUresult cuModuleGetFunction(CUfunction* output, CUmodule, const char* symbol) {
  auto& s = shared_test::state();
  if (++s.function_attempts == s.fail_function_at) return 1;
  const auto id = std::strcmp(symbol, "mirage_glm_shared_quantize_hidden_m1") == 0 ? 1 :
      std::strcmp(symbol, "mirage_glm_shared_swiglu_quantize_m1") == 0 ? 2 :
      std::strcmp(symbol, "mirage_glm_shared_add_m1") == 0 ? 3 : 0;
  *output = reinterpret_cast<void*>(static_cast<std::uintptr_t>(id)); return id == 0 ? 1 : 0;
}
CUresult cuFuncLoad(CUfunction) { return 0; }
CUresult cuLaunchKernel(CUfunction function, unsigned blocks, unsigned, unsigned,
                        unsigned threads, unsigned, unsigned, unsigned, CUstream stream,
                        void** args, void**) {
  if (threads != 256) return 1;
  const auto id = reinterpret_cast<std::uintptr_t>(function);
  return shared_test::record({id == 1 ? "quantize" : id == 2 ? "swiglu" : "add",
      {*static_cast<CUdeviceptr*>(args[0]), *static_cast<CUdeviceptr*>(args[1]),
       *static_cast<CUdeviceptr*>(args[2])}, blocks, stream}) ? 0 : 1;
}

namespace mirage::backends::deepgemm_aot {

// Do not provide the full offline validator: Shared prechecks must also avoid
// numerical witnesses, even before its child Drivers are activated.
BundleReceipt load_and_validate_execution_bundle(const std::filesystem::path& root) {
  auto& s = shared_test::state(); ++s.file_reads;
  if (root != "/explicit/w13" && root != "/explicit/w2") throw ReceiptError("unexpected child root");
  BundleReceipt result;
  result.operation.projection = root.filename() == "w13" ? ProjectionKind::w13 : ProjectionKind::w2;
  if (s.bad_child) result.operation.projection = ProjectionKind::w2;
  result.target = {"sm_120f", "sm_120", false, 12, 1, 48, 100};
  result.toolchain.online_minimum_driver_version = 13000;
  result.kernel.launch_recipe_sha256 = root.filename().string();
  return result;
}

struct DriverKernelBundle::Impl final {
  BundleReceipt receipt;
  ~Impl() { --shared_test::state().children; }
};
DriverKernelBundle::DriverKernelBundle(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
DriverKernelBundle::~DriverKernelBundle() = default;
DriverKernelBundle::DriverKernelBundle(DriverKernelBundle&&) noexcept = default;
DriverKernelBundle& DriverKernelBundle::operator=(DriverKernelBundle&&) noexcept = default;
std::unique_ptr<DriverKernelBundle> DriverKernelBundle::activate(const std::filesystem::path& root) {
  auto& s = shared_test::state();
  if (s.fail_second_child && root.filename() == "w2") throw ReceiptError("child activation failure");
  auto impl = std::make_unique<Impl>(); ++s.children;
  impl->receipt = load_and_validate_execution_bundle(root); s.activated_paths.push_back(root.string());
  return std::unique_ptr<DriverKernelBundle>(new DriverKernelBundle(std::move(impl)));
}
const BundleReceipt& DriverKernelBundle::receipt() const { return impl_->receipt; }
void DriverKernelBundle::launch_operands(const OperandM1ProjectionLaunch& request) const {
  shared_test::state().projections.push_back(request);
  if (!shared_test::record({impl_->receipt.operation.projection == ProjectionKind::w13 ? "w13" : "w2",
      {request.weight_fp8, request.weight_scale_i32, request.output_bf16}, 0, request.stream})) {
    throw ReceiptError("projection launch failure");
  }
}

}  // namespace mirage::backends::deepgemm_aot
