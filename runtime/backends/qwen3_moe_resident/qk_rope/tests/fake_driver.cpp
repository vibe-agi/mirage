#include "fake_driver.hpp"
#include <cstdlib>
#include <cstring>
namespace qwen_qk_fake {
State state;
void require(bool value) { if (!value) std::abort(); }
void reset() { require(!state.module_live && !state.pending); state = {}; }
}
using namespace qwen_qk_fake;
extern "C" {
CUresult cuInit(unsigned) { return 0; }
CUresult cuCtxGetCurrent(CUcontext* result) {
  if (state.fail == Api::current) return 1;
  *result = state.current; return 0;
}
CUresult cuCtxGetDevice(CUdevice* result) { *result = 0; return 0; }
CUresult cuDeviceGetAttribute(int* result, CUdevice_attribute attr, CUdevice) {
  *result = attr == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ? state.major :
      attr == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR ? state.minor : state.sms;
  return 0;
}
CUresult cuCtxPushCurrent(CUcontext value) { state.previous = state.current; state.current = value; return 0; }
CUresult cuCtxPopCurrent(CUcontext* result) { *result = state.current; state.current = state.previous; return 0; }
CUresult cuModuleLoadData(CUmodule* result, const void* image) {
  ++state.loads;
  if (state.fail == Api::module_load && state.loads == state.fail_at) return 1;
  require(image && (!state.modules[0] || !state.modules[1]));
  const auto index = state.modules[0] ? 1U : 0U;
  state.modules[index] = state.module_live = true;
  *result = reinterpret_cast<void*>(0x4000 + index * 0x100); return 0;
}
CUresult cuModuleUnload(CUmodule module) {
  const auto index = (reinterpret_cast<std::uintptr_t>(module) - 0x4000) / 0x100;
  require(index < 2 && state.modules[index] && !state.pending);
  state.modules[index] = false; state.module_live = state.modules[0] || state.modules[1];
  ++state.unloads; return 0;
}
CUresult cuModuleGetFunction(CUfunction* result, CUmodule module, const char* name) {
  if (state.fail == Api::function) return 1;
  require(module && state.module_live && name);
  const auto index = std::strcmp(name, "triton_red_fused_2") == 0 ? 0 :
      std::strcmp(name, "qwen3_qk_prepare_v_rows") == 0 ? 1 : -1;
  if (index < 0) return 1;
  require(reinterpret_cast<std::uintptr_t>(module) == 0x4000 + static_cast<unsigned>(index) * 0x100);
  *result = reinterpret_cast<void*>(0x5000 + index * 0x100); return 0;
}
CUresult cuFuncLoad(CUfunction function) {
  ++state.function_loads; require(function && state.module_live);
  return state.fail == Api::function_load && state.function_loads == state.fail_at ? 1 : 0;
}
CUresult cuLaunchKernel(CUfunction function, unsigned gx, unsigned gy, unsigned gz,
                       unsigned bx, unsigned by, unsigned bz, unsigned shared,
                       CUstream stream, void** args, void** extra) {
  ++state.launch_attempts;
  if (state.fail == Api::launch && state.launch_attempts == state.fail_at) return 1;
  require(function && state.module_live && gy == 1 && gz == 1 && by == 1 && bz == 1 && !shared && stream && args && !extra);
  state.grid = gx; state.threads = bx; state.stream = stream; ++state.launches;
  if (function == reinterpret_cast<void*>(0x5100)) {
    require(gx >= 1 && gx <= 1024 && bx == 512);
    state.prepare_rows = gx;
    for (std::size_t i = 0; i < 3; ++i) state.prepare_arguments[i] = *static_cast<CUdeviceptr*>(args[i]);
    state.position = *static_cast<std::uint64_t*>(args[3]);
    state.device_cursor = *static_cast<CUdeviceptr*>(args[4]);
    state.prepared = state.pending = true; state.prepare_stream = stream;
  } else {
    require(function == reinterpret_cast<void*>(0x5000) && gx >= 5 && gx <= 4608 && bx == 256 &&
            state.prepared && state.pending && state.prepare_stream == stream);
    for (std::size_t i = 0; i < state.arguments.size(); ++i) state.arguments[i] = *static_cast<CUdeviceptr*>(args[i]);
    state.q_rows = *static_cast<std::uint32_t*>(args[7]);
    state.k_rows = *static_cast<std::uint32_t*>(args[8]);
    state.global_scratch = *static_cast<CUdeviceptr*>(args[9]);
    state.profile_scratch = *static_cast<CUdeviceptr*>(args[10]);
    require(state.arguments[2] == state.prepare_arguments[2]);
    state.prepared = false;
  }
  return 0;
}
CUresult cuStreamSynchronize(CUstream stream) { require(stream); state.pending = state.prepared = false; return 0; }
}
