// Isolated Driver/ResidentPlugin acceptance, NOT a ModelRuntime run.
// With no arguments the historical M1 wire/result below is unchanged.
// Explicit --tokens 2 uses only ResidentPlugin and reads exactly 1951760 bytes:
//   rope BF16[2112,64] 270336; q_gamma BF16[2048] 4096;
//   kv_gamma BF16[512] 1024; k_weight FP32[128] 512; k_bias FP32[128] 512;
//   q BF16[2,2048] 8192; kv BF16[2,512] 2048; kpe BF16[2,64] 256;
//   positions INT64[2] 16; index_k BF16[2,128] 512;
//   MLA cache-before U8[33,64,656] 1385472;
//   indexer cache-before U8[33,64,132] 278784.
// Its stdout is exactly 1672448 bytes in this deterministic order:
//   normalized_q_c BF16[2,2048] 8192; complete MLA cache-after 1385472;
//   complete indexer cache-after 278784.
// Frozen capture: norm-rope-package-measurement.json SHA256
// 5005d338a990b98e9777ea5e3c65b38cad52c9e5eb612b5b41a7ff2b38bd204f.
// stdin, little-endian raw bytes, exactly 28112 bytes in this order:
//   rope BF16[128,64] 16384; q_gamma BF16[2048] 4096;
//   kv_gamma BF16[512] 1024; k_weight FP32[128] 512; k_bias FP32[128] 512;
//   merged qkv_output BF16[1,2624] 5248; merged kw_output BF16[1,160] 320;
//   positions INT64[1] 8; slot_mapping INT64[1] 8 (both must be zero).
// stdout: exactly 452608 bytes, one 113152-byte result per mode, in order:
//   merged-input 4-CTA; separate-Plan-input 4-CTA; separate-Plan-input 3-CTA.
//   ResidentPlugin separate-Plan-input 3-CTA (two alternating instances).
// Each result: normalized_q_c 4096 + full MLA cache 83968 + full indexer cache
// 16896 + TopK sidecar 8192. The 3-CTA kernel receives a NULL TopK pointer;
// its unbound sidecar must remain INT32[2048] filled with 7, as must the Plugin
// mode's sidecar (never bound to the Plugin). The two 4-CTA modes clear
// TopK to -1. Each mode checks first/repeated invocation equality; only one
// result is emitted, after ALL drains, checks and native resource retirement.
// No expected numerical outputs are read. Receipt publication/comparison and
// the embedded cubin SHA c0c8b7294ca5e4c2e1028f6a054cc0c1e434a607975e4ef1d1baf54105bef48a
// belong to the external verifier/build, not this executable.
#include "norm_rope_cubin.hpp"
#include "mirage/backends/glm_moe_dsa_resident/norm_rope_plugin.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace embedded = mirage::backends::glm_moe_dsa_resident::embedded;
namespace backend = mirage::backends::glm_moe_dsa_resident;
namespace {
constexpr std::size_t guard = 256;
constexpr std::array<std::size_t,9> input_bytes{
    16384,4096,1024,512,512,5248,320,8,8};
constexpr std::array<std::size_t,4> output_bytes{4096,83968,16896,8192};
constexpr std::size_t result_bytes = 113152;
constexpr std::array<std::size_t,12> c2_input_bytes{
    270336,4096,1024,512,512,8192,2048,256,16,512,1385472,278784};
constexpr std::array<std::size_t,3> c2_output_bytes{8192,1385472,278784};
constexpr std::size_t c2_result_bytes = 1672448;
static_assert(16384+4096+1024+512+512+5248+320+8+8 == 28112);
static_assert(4096+83968+16896+8192 == result_bytes);
static_assert(4*result_bytes == 452608);
static_assert(270336+4096+1024+512+512+8192+2048+256+16+512+1385472+278784 ==
              1951760);
static_assert(8192+1385472+278784 == c2_result_bytes);
static_assert(sizeof(CUdeviceptr) == 8 && sizeof(std::int32_t) == 4 && sizeof(float) == 4);

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void check(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return;
  const char* name{};
  cuGetErrorName(status,&name);
  std::cerr << operation << ": " << (name ? name : "CUDA error") << '\n';
  throw std::runtime_error(operation);
}
void unchanged(std::span<const std::byte> bytes, std::size_t begin, std::size_t end) {
  require(begin <= end && end <= bytes.size(), "invalid native check range");
  require(std::all_of(bytes.begin()+begin,bytes.begin()+end,
                      [](auto value) { return value == std::byte{0xa5}; }),
          "norm/RoPE guard or unwritten cache position changed");
}
struct ReadOnly {
  std::span<const std::byte> expected;
  CUdeviceptr device{};
};

struct Window {
  std::size_t begin;
  std::size_t length;
};

void unchanged_outside(std::span<const std::byte> before,
                       std::span<const std::byte> after,
                       std::span<const Window> windows) {
  require(before.size() == after.size(),"C2 cache length changed");
  std::size_t cursor=0;
  for (const auto& window : windows) {
    require(window.begin >= cursor && window.begin <= before.size() &&
                window.length <= before.size()-window.begin,
            "invalid C2 cache write windows");
    require(std::equal(before.begin()+cursor,before.begin()+window.begin,
                       after.begin()+cursor),
            "C2 cache changed outside the selected token rows");
    cursor=window.begin+window.length;
  }
  require(std::equal(before.begin()+cursor,before.end(),after.begin()+cursor),
          "C2 cache changed outside the selected token rows");
}

int run_c2() {
  std::array<std::vector<std::byte>,12> raw;
  for (std::size_t index=0; index<raw.size(); ++index) {
    raw[index].resize(c2_input_bytes[index]);
    std::cin.read(reinterpret_cast<char*>(raw[index].data()),
                  static_cast<std::streamsize>(raw[index].size()));
    require(std::cin.good(), "short C2 norm/RoPE input");
  }
  require(std::cin.peek() == std::char_traits<char>::eof(),
          "trailing C2 norm/RoPE input");
  std::array<std::int64_t,2> positions{};
  std::memcpy(positions.data(),raw[8].data(),raw[8].size());
  require(positions[0] >= 0 && positions[0] <= 2110 &&
              positions[1] == positions[0]+1,
          "C2 positions must be two contiguous slots within 2112");
  const std::array mla_windows{
      Window{static_cast<std::size_t>(positions[0])*656,2*656}};
  // Frozen _fp8_quant_and_cache_write stores each 64-row page as K[64,128]
  // followed by FP32 scale[64], not as 64 interleaved 132-byte rows.
  std::array<Window,4> indexer_windows{};
  for (std::size_t token=0; token<positions.size(); ++token) {
    const auto position=static_cast<std::size_t>(positions[token]);
    const auto page=(position/64)*8448;
    const auto slot=position%64;
    indexer_windows[token*2]=Window{page+slot*128,128};
    indexer_windows[token*2+1]=Window{page+8192+slot*4,4};
  }
  std::sort(indexer_windows.begin(),indexer_windows.end(),
            [](const auto& left, const auto& right) { return left.begin < right.begin; });

  using mirage::ScalarType;
  const mirage::RuntimeTensorDescriptorV1 inputs[]{
      {"activation.layer.0.q_c",8192,ScalarType::bf16,2,{2,2048},{2048,1}},
      {"activation.layer.0.kv_c",2048,ScalarType::bf16,2,{2,512},{512,1}},
      {"activation.layer.0.k_pe",256,ScalarType::bf16,2,{2,64},{64,1}},
      {"input.positions",16,ScalarType::int64,1,{2},{1}},
      {"activation.layer.0.index_k",512,ScalarType::bf16,2,{2,128},{128,1}}};
  const mirage::RuntimeTensorDescriptorV1 output{
      "activation.layer.0.normalized_q_c",8192,ScalarType::bf16,2,{2,2048},{2048,1}};
  const mirage::RuntimeTensorDescriptorV1 states[]{
      {"state.layer.0.mla_cache",1385472,ScalarType::uint8,3,
       {33,64,656},{41984,656,1}},
      {"state.layer.0.indexer_cache",278784,ScalarType::uint8,3,
       {33,64,132},{8448,132,1}}};
  const mirage::ResidentOperandDescriptorV1 operands[]{
      {"resident.rope.cos_sin_cache",1903165440,270336,ScalarType::bf16,2,
       {2112,64},{64,1}},
      {"resident.layer.0.q_a_norm.gamma",1921409024,4096,ScalarType::bf16,1,{2048},{1}},
      {"resident.layer.0.kv_a_norm.gamma",1921413120,1024,ScalarType::bf16,1,{512},{1}},
      {"resident.layer.0.indexer.k_norm.weight",1921417216,512,ScalarType::fp32,1,{128},{1}},
      {"resident.layer.0.indexer.k_norm.bias",1921421312,512,ScalarType::fp32,1,{128},{1}}};
  const mirage::ResidentNodeDescriptorV1 descriptor{
      "layer.0.norm_rope_cache","glm_moe_dsa.fused_norm_rope_cache.v1","sm_121",0,256,
      inputs,5,&output,1,states,2,operands,5};
  const auto& plugin = backend::norm_rope_plugin();
  const char* reason{};
  require(plugin.abi_version == mirage::kernel_plugin_abi_v1 && plugin.validate &&
              plugin.create && plugin.launch && plugin.destroy,
          "complete ResidentPlugin v1 callbacks required");
  require(plugin.validate(&descriptor,&reason),reason ? reason : "invalid C2 Plan node");

  check(cuInit(0),"init");
  CUdevice device{};
  check(cuDeviceGet(&device,0),"device");
  int major{},minor{},sms{};
  check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device),"SM major");
  check(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device),"SM minor");
  check(cuDeviceGetAttribute(&sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,device),"SM count");
  require(major == 12 && minor == 1 && sms == 48,"captured SM121/48-SM device required");
  CUcontext context{};
  check(cuDevicePrimaryCtxRetain(&context,device),"retain context");
  bool context_released=false;
  std::shared_ptr<const void> owner(context,[device,&context_released](const void*) {
    context_released=cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS;
  });
  check(cuCtxPushCurrent(context),"push context");
  CUstream stream{};
  check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING),"create stream");

  std::array<ReadOnly,10> readonly{{
      {raw[0]},{raw[1]},{raw[2]},{raw[3]},{raw[4]},
      {raw[5]},{raw[6]},{raw[7]},{raw[8]},{raw[9]}}};
  for (auto& input : readonly) {
    check(cuMemAlloc(&input.device,input.expected.size()),"allocate exact C2 readonly input");
    require(input.device != 0 && input.device % 16 == 0,"C2 input alignment differs");
    check(cuMemcpyHtoD(input.device,input.expected.data(),input.expected.size()),
          "upload C2 readonly input");
  }
  struct Slot {
    CUdeviceptr output{};
    std::array<CUdeviceptr,2> state{};
  };
  std::array<Slot,2> slots{};
  for (auto& slot : slots) {
    check(cuMemAlloc(&slot.output,c2_output_bytes[0]+2*guard),"allocate guarded C2 output");
    check(cuMemsetD8(slot.output,0xa5,c2_output_bytes[0]+2*guard),"poison C2 output");
    for (std::size_t index=0; index<slot.state.size(); ++index) {
      check(cuMemAlloc(&slot.state[index],c2_output_bytes[index+1]+2*guard),
            "allocate guarded C2 cache");
      check(cuMemsetD8(slot.state[index],0xa5,c2_output_bytes[index+1]+2*guard),
            "poison C2 cache guards");
      check(cuMemcpyHtoD(slot.state[index]+guard,raw[index+10].data(),raw[index+10].size()),
            "upload C2 cache-before");
    }
  }
  check(cuCtxSynchronize(),"complete C2 uploads before nonblocking launches");
  std::vector<std::byte> guarded_output(c2_output_bytes[0]+2*guard);
  std::array<std::vector<std::byte>,2> guarded_states{
      std::vector<std::byte>(c2_output_bytes[1]+2*guard),
      std::vector<std::byte>(c2_output_bytes[2]+2*guard)};
  std::vector<std::byte> first_result(c2_result_bytes),current(c2_result_bytes);
  std::vector<std::byte> readonly_after(c2_input_bytes[0]);

  backend::NormRopeActivationInput activation{context,owner};
  const mirage::ResidentNodeDescriptorV1* selected[]{&descriptor};
  void* instances[2]{};
  for (auto& instance : instances) {
    instance=plugin.create(&activation,selected,1,&reason);
    require(instance != nullptr,reason ? reason : "create C2 Norm/RoPE instance");
  }
  const void* input_pointers[]{reinterpret_cast<void*>(readonly[5].device),
      reinterpret_cast<void*>(readonly[6].device),reinterpret_cast<void*>(readonly[7].device),
      reinterpret_cast<void*>(readonly[8].device),reinterpret_cast<void*>(readonly[9].device)};
  const void* operand_pointers[]{reinterpret_cast<void*>(readonly[0].device),
      reinterpret_cast<void*>(readonly[1].device),reinterpret_cast<void*>(readonly[2].device),
      reinterpret_cast<void*>(readonly[3].device),reinterpret_cast<void*>(readonly[4].device)};
  for (std::size_t repetition=0; repetition<slots.size(); ++repetition) {
    void* output_pointers[]{reinterpret_cast<void*>(slots[repetition].output+guard)};
    void* state_pointers[]{reinterpret_cast<void*>(slots[repetition].state[0]+guard),
                           reinterpret_cast<void*>(slots[repetition].state[1]+guard)};
    const mirage::ResidentLaunchV1 request{
        &descriptor,input_pointers,output_pointers,state_pointers,operand_pointers,nullptr,2,
        repetition,static_cast<std::uint64_t>(positions[0]),stream};
    require(plugin.launch(instances[repetition],&request) == 0,"C2 ResidentPlugin launch failed");
    check(cuStreamSynchronize(stream),"drain C2 Norm/RoPE");
    check(cuMemcpyDtoH(guarded_output.data(),slots[repetition].output,guarded_output.size()),
          "read guarded C2 output");
    unchanged(guarded_output,0,guard);
    unchanged(guarded_output,guard+c2_output_bytes[0],guarded_output.size());
    std::copy(guarded_output.begin()+guard,guarded_output.end()-guard,current.begin());
    std::size_t destination=c2_output_bytes[0];
    for (std::size_t index=0; index<guarded_states.size(); ++index) {
      auto& snapshot=guarded_states[index];
      check(cuMemcpyDtoH(snapshot.data(),slots[repetition].state[index],snapshot.size()),
            "read guarded C2 cache");
      unchanged(snapshot,0,guard);
      unchanged(snapshot,guard+c2_output_bytes[index+1],snapshot.size());
      const auto after=std::span(snapshot).subspan(guard,c2_output_bytes[index+1]);
      unchanged_outside(raw[index+10],after,index == 0 ? std::span<const Window>(mla_windows) :
                                                       std::span<const Window>(indexer_windows));
      std::copy(after.begin(),after.end(),current.begin()+destination);
      destination += after.size();
    }
    if (repetition == 0) first_result=current;
    else require(current == first_result,"independent C2 Plugin instances differ");
  }
  for (const auto& input : readonly) {
    check(cuMemcpyDtoH(readonly_after.data(),input.device,input.expected.size()),
          "read C2 readonly input");
    require(std::equal(input.expected.begin(),input.expected.end(),readonly_after.begin()),
            "C2 readonly input changed");
  }

  for (auto instance : instances) plugin.destroy(instance);
  activation.context_owner.reset();
  for (const auto& slot : slots) {
    check(cuMemFree(slot.output),"free C2 output");
    for (auto pointer : slot.state) check(cuMemFree(pointer),"free C2 cache");
  }
  for (const auto& input : readonly) check(cuMemFree(input.device),"free C2 readonly input");
  check(cuStreamDestroy(stream),"destroy C2 stream");
  CUcontext popped{};
  check(cuCtxPopCurrent(&popped),"pop C2 context");
  require(popped == context,"C2 context stack changed");
  owner.reset();
  require(context_released,"C2 primary context owner was not successfully retired");
  std::cout.write(reinterpret_cast<const char*>(first_result.data()),
                  static_cast<std::streamsize>(first_result.size()));
  require(std::cout.good(),"cannot write C2 Norm/RoPE result");
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 1 || (argc == 3 && std::string_view(argv[1]) == "--tokens" &&
                         std::string_view(argv[2]) == "2"),
            "usage: native_probe [--tokens 2]");
    require(std::endian::native == std::endian::little, "little-endian probe only");
    if (argc == 3) return run_c2();
    std::array<std::vector<std::byte>,9> raw;
    for (std::size_t i=0; i<raw.size(); ++i) {
      raw[i].resize(input_bytes[i]);
      std::cin.read(reinterpret_cast<char*>(raw[i].data()),static_cast<std::streamsize>(raw[i].size()));
      require(std::cin.good(), "short norm/RoPE input");
    }
    require(std::cin.peek() == std::char_traits<char>::eof(), "trailing norm/RoPE input");
    for (std::size_t i : {7,8}) {
      std::int64_t value{};
      std::memcpy(&value,raw[i].data(),sizeof(value));
      require(value == 0, "only position0 / physical slot0 has been captured");
    }
    const float one = 1;
    // This CPU slicing is fixture preparation only. Each separate Plan tensor
    // receives its own exact-size cuMemAlloc, not a view of a merged GPU buffer.
    std::array<ReadOnly,14> readonly{{
        {raw[0]}, {raw[1]}, {raw[2]}, {raw[3]}, {raw[4]},
        {raw[5]}, {raw[6]}, {raw[7]}, {raw[8]},
        {std::span(raw[5]).subspan(0,4096)},
        {std::span(raw[5]).subspan(4096,1024)},
        {std::span(raw[5]).subspan(5120,128)},
        {std::span(raw[6]).subspan(0,256)},
        {std::as_bytes(std::span(&one,1))}}};

    // The captured Plan's fifth node, projected only as an isolated operator.
    // Resident offsets are the capture's real pack offsets; launch supplies
    // independently allocated view-start pointers, not a fabricated image.
    using mirage::ScalarType;
    const mirage::RuntimeTensorDescriptorV1 plugin_inputs[]{
        {"activation.layer.0.q_c",4096,ScalarType::bf16,2,{1,2048},{2048,1}},
        {"activation.layer.0.kv_c",1024,ScalarType::bf16,2,{1,512},{512,1}},
        {"activation.layer.0.k_pe",128,ScalarType::bf16,2,{1,64},{64,1}},
        {"input.positions",8,ScalarType::int64,1,{1},{1}},
        {"activation.layer.0.index_k",256,ScalarType::bf16,2,{1,128},{128,1}}};
    const mirage::RuntimeTensorDescriptorV1 plugin_output{
        "activation.layer.0.normalized_q_c",4096,ScalarType::bf16,2,{1,2048},{2048,1}};
    const mirage::RuntimeTensorDescriptorV1 plugin_states[]{
        {"state.layer.0.mla_cache",83968,ScalarType::uint8,3,{2,64,656},{41984,656,1}},
        {"state.layer.0.indexer_cache",16896,ScalarType::uint8,3,{2,64,132},{8448,132,1}}};
    const mirage::ResidentOperandDescriptorV1 plugin_operands[]{
        {"resident.rope.cos_sin_cache",1903165440,16384,ScalarType::bf16,2,{128,64},{64,1}},
        {"resident.layer.0.q_a_norm.gamma",1921409024,4096,ScalarType::bf16,1,{2048},{1}},
        {"resident.layer.0.kv_a_norm.gamma",1921413120,1024,ScalarType::bf16,1,{512},{1}},
        {"resident.layer.0.indexer.k_norm.weight",1921417216,512,ScalarType::fp32,1,{128},{1}},
        {"resident.layer.0.indexer.k_norm.bias",1921421312,512,ScalarType::fp32,1,{128},{1}}};
    const mirage::ResidentNodeDescriptorV1 descriptor{
        "layer.0.norm_rope_cache","glm_moe_dsa.fused_norm_rope_cache.v1","sm_121",0,256,
        plugin_inputs,5,&plugin_output,1,plugin_states,2,plugin_operands,5};
    const auto& plugin = backend::norm_rope_plugin();
    require(plugin.abi_version == mirage::kernel_plugin_abi_v1 && plugin.validate &&
                plugin.create && plugin.launch && plugin.destroy,
            "complete ResidentPlugin v1 callbacks required");
    const char* reason{};
    require(plugin.validate(&descriptor,&reason), reason ? reason : "invalid isolated Plan node");

    check(cuInit(0),"init");
    CUdevice device{};
    check(cuDeviceGet(&device,0),"device");
    int major{},minor{},sms{};
    check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device),"SM major");
    check(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device),"SM minor");
    check(cuDeviceGetAttribute(&sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,device),"SM count");
    require(major == 12 && minor == 1 && sms == 48, "captured SM121/48-SM device required");
    CUcontext context{};
    check(cuDevicePrimaryCtxRetain(&context,device),"retain context");
    bool context_released = false;
    std::shared_ptr<const void> owner(context,[device,&context_released](const void*) {
      context_released = cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS;
    });
    check(cuCtxPushCurrent(context),"push context");
    CUstream stream{};
    check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING),"create stream");
    CUmodule module{};
    CUfunction function{};
    check(cuModuleLoadData(&module,embedded::norm_rope_cubin),"load frozen cubin");
    check(cuModuleGetFunction(&function,module,"_fused_norm_rope_kernel"),"get frozen entry");
    check(cuFuncLoad(function),"preload frozen function");

    for (auto& input : readonly) {
      check(cuMemAlloc(&input.device,input.expected.size()),"allocate exact readonly input");
      require(input.device != 0 && input.device % 16 == 0, "captured pointer alignment differs");
      check(cuMemcpyHtoD(input.device,input.expected.data(),input.expected.size()),"upload readonly input");
    }
    check(cuCtxSynchronize(),"complete readonly uploads before nonblocking launches");
    for (std::size_t i=0; i<readonly.size(); ++i) {
      for (std::size_t j=i+1; j<readonly.size(); ++j) {
        require(readonly[i].device+readonly[i].expected.size() <= readonly[j].device ||
                    readonly[j].device+readonly[j].expected.size() <= readonly[i].device,
                "exact readonly allocations overlap");
      }
    }
    // All modes have independent guarded mutable storage; resetting one mode
    // cannot seed another mode's numerical output or hide its unwritten bytes.
    std::array<std::array<CUdeviceptr,4>,4> allocations{};
    for (auto& mode : allocations)
      for (std::size_t i=0; i<mode.size(); ++i)
        check(cuMemAlloc(&mode[i],output_bytes[i]+2*guard),"allocate guarded output/cache");
    std::array<std::vector<std::byte>,4> snapshot;
    for (std::size_t i=0; i<snapshot.size(); ++i) snapshot[i].resize(output_bytes[i]+2*guard);
    std::vector<std::byte> current(result_bytes), all_results(4*result_bytes);
    std::array<std::byte,16384> readback{};

    // All host/device buffers exist before either Plugin instance is created;
    // create does its own immutable function preload, never in the loops.
    backend::NormRopeActivationInput activation{context,owner};
    const mirage::ResidentNodeDescriptorV1* selected[]{&descriptor};
    void* instances[2]{};
    for (auto& instance : instances) {
      instance = plugin.create(&activation,selected,1,&reason);
      require(instance != nullptr, reason ? reason : "create Norm/RoPE Plugin instance");
    }

    for (std::size_t mode=0; mode<4; ++mode) {
      CUdeviceptr q = mode == 0 ? readonly[5].device : readonly[9].device;
      CUdeviceptr kv = mode == 0 ? readonly[5].device+4096 : readonly[10].device;
      CUdeviceptr kpe = mode == 0 ? readonly[5].device+5120 : readonly[11].device;
      CUdeviceptr index_k = mode == 0 ? readonly[6].device : readonly[12].device;
      std::int32_t q_stride = mode == 0 ? 2624 : 2048;
      std::int32_t kv_stride = mode == 0 ? 2624 : 512;
      std::int32_t kpe_stride = mode == 0 ? 2624 : 64;
      std::int32_t index_k_stride = mode == 0 ? 160 : 128;
      std::int32_t q_out_stride=2048,rope_stride=64,index_block_size=64,index_stride=132;
      std::int32_t mla_block_stride=41984,mla_entry_stride=656,topk_stride=2048;
      float q_eps=1e-5f,kv_eps=1e-5f,index_eps=1e-6f;
      CUdeviceptr q_out=allocations[mode][0]+guard,mla=allocations[mode][1]+guard;
      CUdeviceptr indexer=allocations[mode][2]+guard;
      CUdeviceptr topk=mode >= 2 ? 0 : allocations[mode][3]+guard;
      CUdeviceptr global_scratch{},profile_scratch{};
      // Exact 37 parameters from the actual cubin receipt. The scale/RoPE
      // aliases intentionally share cache bases; the kernel adds plane offsets.
      void* arguments[]{
          &readonly[7].device, &q, &q_stride, &readonly[1].device, &q_eps,  // 0..4
          &q_out, &q_out_stride, &kv, &kv_stride, &readonly[2].device,     // 5..9
          &kv_eps, &kpe, &kpe_stride, &readonly[0].device, &rope_stride,   // 10..14
          &index_k, &index_k_stride, &readonly[3].device, &readonly[4].device, &index_eps,  // 15..19
          &readonly[0].device, &rope_stride, &readonly[8].device, &indexer, &indexer,  // 20..24
          &index_block_size, &index_stride, &mla, &mla_block_stride, &mla_entry_stride,  // 25..29
          &readonly[13].device, &mla, &mla, &topk, &topk_stride,          // 30..34
          &global_scratch, &profile_scratch};                           // 35..36
      static_assert(std::size(arguments) == 37);
      for (int repetition=0; repetition<2; ++repetition) {
        for (std::size_t i=0; i<snapshot.size(); ++i)
          check(cuMemsetD8Async(allocations[mode][i],0xa5,snapshot[i].size(),stream),"poison guarded mutable");
        check(cuMemsetD32Async(allocations[mode][3]+guard,7,2048,stream),"initialize TopK sidecar");
        if (mode == 3) {
          const void* inputs[]{reinterpret_cast<void*>(q),reinterpret_cast<void*>(kv),
              reinterpret_cast<void*>(kpe),reinterpret_cast<void*>(readonly[7].device),
              reinterpret_cast<void*>(index_k)};
          void* outputs[]{reinterpret_cast<void*>(q_out)};
          void* states[]{reinterpret_cast<void*>(mla),reinterpret_cast<void*>(indexer)};
          const void* operands[]{reinterpret_cast<void*>(readonly[0].device),
              reinterpret_cast<void*>(readonly[1].device),reinterpret_cast<void*>(readonly[2].device),
              reinterpret_cast<void*>(readonly[3].device),reinterpret_cast<void*>(readonly[4].device)};
          const mirage::ResidentLaunchV1 request{
              &descriptor,inputs,outputs,states,operands,nullptr,1,
              static_cast<std::uint64_t>(repetition),0,stream};
          require(plugin.launch(instances[repetition],&request) == 0,"ResidentPlugin launch failed");
        } else {
          check(cuLaunchKernel(function,mode == 2 ? 3 : 4,1,1,128,1,1,16,stream,
                               arguments,nullptr),"launch frozen norm/RoPE");
        }
        check(cuStreamSynchronize(stream),"drain norm/RoPE");
        std::size_t offset=0;
        for (std::size_t i=0; i<snapshot.size(); ++i) {
          check(cuMemcpyDtoH(snapshot[i].data(),allocations[mode][i],snapshot[i].size()),"read guarded mutable");
          unchanged(snapshot[i],0,guard);
          unchanged(snapshot[i],guard+output_bytes[i],snapshot[i].size());
          std::copy(snapshot[i].begin()+guard,snapshot[i].end()-guard,current.begin()+offset);
          offset += output_bytes[i];
        }
        unchanged(snapshot[1],guard+656,guard+output_bytes[1]);
        unchanged(snapshot[2],guard+128,guard+8192);
        unchanged(snapshot[2],guard+8196,guard+output_bytes[2]);
        for (std::size_t i=0; i<2048; ++i) {
          std::int32_t value{};
          std::memcpy(&value,snapshot[3].data()+guard+i*4,sizeof(value));
          require(value == (mode >= 2 ? 7 : -1), "TopK clear/unbound sidecar differs");
        }
        for (const auto& input : readonly) {
          check(cuMemcpyDtoH(readback.data(),input.device,input.expected.size()),"read readonly input");
          require(std::equal(input.expected.begin(),input.expected.end(),readback.begin()),
                  "norm/RoPE readonly input changed");
        }
        auto destination = all_results.begin()+mode*result_bytes;
        if (repetition == 0) std::copy(current.begin(),current.end(),destination);
        else require(std::equal(current.begin(),current.end(),destination),
                     "first/repeated invocation differs");
      }
      if (mode != 0) {
        const auto bytes = mode == 1 ? result_bytes : result_bytes-output_bytes[3];
        require(std::equal(all_results.begin(),all_results.begin()+bytes,
                           all_results.begin()+mode*result_bytes),
                "separate inputs or 3-CTA Plan projection changed a shared output/cache");
      }
    }

    for (auto instance : instances) plugin.destroy(instance);
    activation.context_owner.reset();
    check(cuModuleUnload(module),"unload frozen module");
    for (const auto& mode : allocations)
      for (auto pointer : mode) check(cuMemFree(pointer),"free mutable allocation");
    for (const auto& input : readonly) check(cuMemFree(input.device),"free readonly allocation");
    check(cuStreamDestroy(stream),"destroy stream");
    CUcontext popped{};
    check(cuCtxPopCurrent(&popped),"pop context");
    require(popped == context, "norm/RoPE context stack changed");
    owner.reset();
    require(context_released,"primary context owner was not successfully retired");
    std::cout.write(reinterpret_cast<const char*>(all_results.data()),
                    static_cast<std::streamsize>(all_results.size()));
    require(std::cout.good(), "cannot write norm/RoPE results");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n' << std::flush;
    // Isolated acceptance process: no success bytes or buffer reuse following
    // uncertain completion/retirement. The external verifier requires exit 0.
    std::_Exit(1);
  }
}
