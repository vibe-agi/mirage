#include "mirage/backends/glm_moe_dsa_resident/driver_shared_bundle.hpp"
#include "shared_fixture.hpp"
#include "sha256.hpp"

#include <cuda.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace b = mirage::backends::glm_moe_dsa_resident;
namespace a = b::acceptance;
using mirage::KernelStatusV1;
using mirage::ScalarType;

namespace {

void check(CUresult status, const char* label) {
  if (status == CUDA_SUCCESS) return;
  const char* name = nullptr; static_cast<void>(cuGetErrorName(status, &name));
  throw std::runtime_error(std::string(label) + ": " + (name == nullptr ? "CUDA error" : name));
}
void require(bool value, const char* label) { if (!value) throw std::runtime_error(label); }

struct Device final {
  CUdevice device{}; CUcontext context{}; CUstream stream{};
  Device() {
    check(cuInit(0),"cuInit"); check(cuDeviceGet(&device,0),"cuDeviceGet");
    check(cuDevicePrimaryCtxRetain(&context,device),"retain primary context");
    try {
      check(cuCtxSetCurrent(context),"set context");
      check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING),"create explicit stream");
    } catch (...) { static_cast<void>(cuDevicePrimaryCtxRelease(device)); throw; }
  }
  ~Device() {
    if (stream != nullptr) { static_cast<void>(cuStreamSynchronize(stream)); static_cast<void>(cuStreamDestroy(stream)); }
    static_cast<void>(cuDevicePrimaryCtxRelease(device));
  }
};

struct Buffer final {
  CUdeviceptr pointer{};
  explicit Buffer(std::size_t bytes) { check(cuMemAlloc(&pointer,bytes),"fixture allocation"); }
  ~Buffer() { if(pointer!=0) static_cast<void>(cuMemFree(pointer)); }
  Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
  void upload(const std::span<const std::byte> bytes) {
    check(cuMemcpyHtoD(pointer,bytes.data(),bytes.size()),"fixture upload");
    check(cuCtxSynchronize(),"complete fixture upload before nonblocking launches");
  }
  void* address() const { return reinterpret_cast<void*>(pointer); }
};

std::vector<std::byte> download(std::uintptr_t pointer, std::size_t bytes, void* stream) {
  check(cuStreamSynchronize(static_cast<CUstream>(stream)),"trace synchronization");
  std::vector<std::byte> result(bytes);
  check(cuMemcpyDtoH(result.data(),pointer,bytes),"trace download");
  return result;
}

// Diagnostic adapter only: synchronization and host allocations are kept
// outside the production Driver/Executor. All ordering still comes from the
// same launch_shared_expert_m1 implementation used by the eventual Plugin.
class Trace final : public b::SharedExpertPrimitives {
 public:
  explicit Trace(b::DriverSharedExpertM1Bundle& implementation) : impl(implementation) {}
  b::DriverSharedExpertM1Bundle& impl;
  Buffer activation_bf16{4096};
  std::map<std::string,std::vector<std::byte>> outputs;
  KernelStatusV1 quantize_hidden(const b::QuantizeRequest& r) noexcept override {
    const auto status=impl.quantize_hidden(r); if(status!=KernelStatusV1::success) return status;
    return capture([&]{outputs["input_fp8"]=download(r.output_fp8,r.output_fp8_bytes,r.stream);
      outputs["input_scale_i32"]=download(r.output_scale_i32,r.output_scale_i32_bytes,r.stream);});
  }
  KernelStatusV1 swiglu_quantize(const b::QuantizeRequest& r) noexcept override {
    const auto status=impl.swiglu_quantize_capture(r,activation_bf16.pointer,4096);
    if(status!=KernelStatusV1::success) return status;
    return capture([&]{outputs["activation_bf16"]=download(activation_bf16.pointer,4096,r.stream);
      outputs["activation_fp8"]=download(r.output_fp8,r.output_fp8_bytes,r.stream);
      outputs["activation_scale_i32"]=download(r.output_scale_i32,r.output_scale_i32_bytes,r.stream);});
  }
  KernelStatusV1 project(const b::ProjectionRequest& r) noexcept override {
    const auto status=impl.project(r); if(status!=KernelStatusV1::success) return status;
    return capture([&]{outputs[r.projection==b::SharedProjection::w13 ? "gate_up_bf16" : "shared_output"]=
      download(r.output_bf16,r.output_bf16_bytes,r.stream);});
  }
  KernelStatusV1 add_routed(const b::AddRequest& r) noexcept override {
    const auto status=impl.add_routed(r); if(status!=KernelStatusV1::success) return status;
    return capture([&]{outputs["combined_output"]=download(r.output_bf16,r.bytes,r.stream);});
  }
 private:
  template<class F> static KernelStatusV1 capture(F callback) noexcept {
    try { callback(); return KernelStatusV1::success; }
    catch (...) { return KernelStatusV1::launch_failure; }
  }
};

void write(const std::filesystem::path& filename, const std::span<const std::byte> payload) {
  std::ofstream stream(filename,std::ios::binary|std::ios::out);
  stream.write(reinterpret_cast<const char*>(payload.data()),static_cast<std::streamsize>(payload.size()));
  stream.flush(); require(static_cast<bool>(stream),"acceptance artifact write failed");
}

void run(const std::filesystem::path& fixture_root,const std::string& digest,
         const b::SharedExpertBundlePaths& paths,const std::filesystem::path& output) {
  auto fixture=a::load_fixture(fixture_root,digest);
  require(!std::filesystem::exists(output) && !std::filesystem::is_symlink(output),
          "output directory already exists");
  Device device;
  auto owner=b::DriverSharedExpertM1Bundle::activate(paths);
  Buffer hidden(12288),routed(12288),result(12288),workspace(16896);
  Buffer w13(25165824),s13(196608),w2(12582912),s2(98304);
  hidden.upload(fixture.artifacts.at("ffn_input")); routed.upload(fixture.artifacts.at("routed_output"));
  w13.upload(fixture.artifacts.at("w13")); s13.upload(fixture.artifacts.at("s13"));
  w2.upload(fixture.artifacts.at("w2")); s2.upload(fixture.artifacts.at("s2"));
  mirage::RuntimeTensorDescriptorV1 inputs[]{
    {"hidden",12288,ScalarType::bf16,2,{1,6144,0,0},{6144,1,0,0}},
    {"routed",12288,ScalarType::bf16,2,{1,6144,0,0},{6144,1,0,0}}};
  mirage::RuntimeTensorDescriptorV1 outputs[]{
    {"combined",12288,ScalarType::bf16,2,{1,6144,0,0},{6144,1,0,0}}};
  mirage::ResidentOperandDescriptorV1 operands[]{
    {"w13",0,25165824,ScalarType::fp8_e4m3,2,{4096,6144,0,0},{6144,1,0,0}},
    {"s13",0,196608,ScalarType::int32,2,{4096,12,0,0},{1,4096,0,0}},
    {"w2",0,12582912,ScalarType::fp8_e4m3,2,{6144,2048,0,0},{2048,1,0,0}},
    {"s2",0,98304,ScalarType::int32,2,{6144,4,0,0},{1,6144,0,0}}};
  mirage::ResidentNodeDescriptorV1 node{"shared.acceptance",b::shared_expert_kernel_id,b::target_sm,
    16896,256,inputs,2,outputs,1,nullptr,0,operands,4};
  const void* in[]{hidden.address(),routed.address()}; void* out[]{result.address()};
  const void* weights[]{w13.address(),s13.address(),w2.address(),s2.address()};
  mirage::ResidentLaunchV1 launch{&node,in,out,nullptr,weights,workspace.address(),1,0,0,device.stream};
  Trace trace(*owner);
  require(b::launch_shared_expert_m1(trace,launch)==KernelStatusV1::success,"shared trace failed");
  std::size_t before{},after{},total{};
  check(cuMemGetInfo(&before,&total),"memory before nontraced launch");
  require(owner->launch(launch)==KernelStatusV1::success,"nontraced shared launch failed");
  auto repeated=download(result.pointer,12288,device.stream);
  check(cuMemGetInfo(&after,&total),"memory after nontraced launch");
  require(repeated==trace.outputs.at("combined_output"),"traced/nontraced output differs");
  nlohmann::json report{{"schema_version",1},{"kind","mirage-glm-shared-m1-native-result"},
    {"scope","shared-only; frozen routed output is an add operand; no Router claim"},
    {"fixture_sha256",fixture.receipt_sha256},{"workspace_bytes",16896},
    {"glue_cubin_sha256",b::DriverSharedExpertM1Bundle::glue_cubin_sha256()},
    {"glue_source_sha256",b::DriverSharedExpertM1Bundle::glue_source_sha256()},
    {"free_bytes_before_repeat",before},{"free_bytes_after_repeat",after},
    {"traced_nontraced_equal",true},
    {"status","pending-independent-shared-oracle"},{"artifacts",nlohmann::json::object()}};
  report["bridge_shared_comparison"]=a::compare_bf16(trace.outputs.at("shared_output"),fixture.artifacts.at("shared_output"));
  report["bridge_combined_comparison"]=a::compare_bf16(trace.outputs.at("combined_output"),fixture.artifacts.at("combined_output"));
  require(std::filesystem::create_directory(output),"cannot create output directory");
  for (const auto& [role,payload] : trace.outputs) {
    const std::string filename=role+".raw"; write(output/filename,payload);
    report["artifacts"][role]={{"file",filename},{"bytes",payload.size()},
                              {"sha256",mirage::detail::sha256_hex(payload)}};
  }
  const auto serialized=report.dump(2)+"\n";
  write(output/"result.json",std::as_bytes(std::span(serialized)));
  require(report["bridge_shared_comparison"]["passed"].get<bool>() &&
          report["bridge_combined_comparison"]["passed"].get<bool>(),
          "shared/combined fixed numerical gate failed; diagnostic report retained");
  std::cout << "shared candidate ran; independent stage comparison remains required\n";
}

}  // namespace

int main(int argc,char** argv) {
  if(argc!=6) {
    std::cerr << "usage: shared_m1_harness FIXTURE_ROOT CANONICAL_RECEIPT_SHA W13_BUNDLE W2_BUNDLE NEW_OUTPUT_DIR\n";
    return 2;
  }
  try { run(argv[1],argv[2],{argv[3],argv[4]},argv[5]); return 0; }
  catch(const std::exception& error) { std::cerr << "shared harness: " << error.what() << '\n'; return 1; }
}
