#include "mirage/backends/deepseek_v4_ffn/plugin.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace native = mirage::backends::deepseek_v4_ffn;
namespace {
void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
void cuda(CUresult status, const char* why) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(why);
}
std::vector<char> read(const fs::path& path, std::size_t bytes) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(stream && stream.tellg() == static_cast<std::streamoff>(bytes),
          "layer-0 artifact extent differs");
  std::vector<char> value(bytes);
  stream.seekg(0);
  require(static_cast<bool>(stream.read(value.data(), value.size())),
          "layer-0 artifact read failed");
  return value;
}
struct Context {
  CUdevice device{}; CUcontext value{};
  Context() {
    cuda(cuInit(0), "cuInit"); cuda(cuDeviceGet(&device, 0), "cuDeviceGet");
    cuda(cuDevicePrimaryCtxRetain(&value, device), "retain context");
    if (cuCtxPushCurrent(value) != CUDA_SUCCESS) {
      static_cast<void>(cuDevicePrimaryCtxRelease(device));
      throw std::runtime_error("push context failed");
    }
  }
  ~Context() {
    CUcontext popped{};
    if (cuCtxSynchronize() != CUDA_SUCCESS ||
        cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != value ||
        cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
  }
};
struct Stream { CUstream value{}; Stream(){cuda(cuStreamCreate(&value,CU_STREAM_NON_BLOCKING),"stream");}
  ~Stream(){if(cuStreamSynchronize(value)!=CUDA_SUCCESS||cuStreamDestroy(value)!=CUDA_SUCCESS)std::terminate();}};
struct Buffer { CUdeviceptr value{}; explicit Buffer(std::size_t n){cuda(cuMemAlloc(&value,n),"allocate");}
  ~Buffer(){if(cuMemFree(value)!=CUDA_SUCCESS)std::terminate();}};
void compare(CUdeviceptr source, const fs::path& expected,
             std::size_t bytes, CUstream stream) {
  cuda(cuStreamSynchronize(stream), "drain layer-0 Plugin");
  const auto wanted = read(expected, bytes);
  std::vector<char> actual(bytes);
  cuda(cuMemcpyDtoH(actual.data(), source, bytes), "read layer-0 output");
  const auto mismatch = std::mismatch(actual.begin(), actual.end(), wanted.begin());
  if (mismatch.first != actual.end())
    throw std::runtime_error(expected.filename().string() + " differs at byte " +
                             std::to_string(mismatch.first - actual.begin()));
}
mirage::RuntimeTensorDescriptorV1 buffer(const char* id, mirage::ScalarType type,
    std::size_t bytes, std::initializer_list<std::int64_t> shape) {
  mirage::RuntimeTensorDescriptorV1 result{id,bytes,type,static_cast<std::uint32_t>(shape.size()),{}, {}};
  std::size_t axis=0; for(auto n:shape) result.shape[axis++]=n;
  std::int64_t stride=1; for(std::size_t i=shape.size();i-- >0;){result.element_strides[i]=stride;stride*=result.shape[i];}
  return result;
}
mirage::ResidentOperandDescriptorV1 operand(const char* id, std::size_t offset,
    mirage::ScalarType type, std::size_t bytes,
    std::initializer_list<std::int64_t> shape) {
  auto b=buffer(id,type,bytes,shape);
  mirage::ResidentOperandDescriptorV1 result{id,offset,bytes,type,b.rank,{},{}};
  std::copy(std::begin(b.shape),std::end(b.shape),std::begin(result.shape));
  std::copy(std::begin(b.element_strides),std::end(b.element_strides),std::begin(result.element_strides));
  return result;
}
} // namespace

int main(int argc,char** argv) try {
  require(argc==5,"usage: layer0_probe ATTENTION_PACK HC_PACK LAYER_ORACLE HC_ORACLE");
  const fs::path attention_root(argv[1]),hc_root(argv[2]),layer(argv[3]),hc(argv[4]);
  const auto attention=read(attention_root/"attention.pack",140'516'992);
  const auto hyper=read(hc_root/"hc.pack",3'163'136);
  const auto expanded=read(layer/"expanded_input_bf16.bin",4*4096*2);
  const auto branch=read(layer/"ffn_output_bf16.bin",4096*2);
  std::array<mirage::RuntimeTensorDescriptorV1,1> prepare_inputs{{buffer("expanded",mirage::ScalarType::bf16,32768,{1,4,4096})}};
  std::array<mirage::RuntimeTensorDescriptorV1,4> prepare_outputs{{
      buffer("ffn_input",mirage::ScalarType::bf16,8192,{1,4096}),
      buffer("residual",mirage::ScalarType::bf16,32768,{1,4,4096}),
      buffer("post",mirage::ScalarType::fp32,16,{1,4}),
      buffer("comb",mirage::ScalarType::fp32,64,{1,4,4})}};
  auto state=buffer("window_kv",mirage::ScalarType::bf16,128*512*2,{128,512});
  std::array<mirage::ResidentOperandDescriptorV1,20> views{{
      operand("layers.0.hc_attn_fn",0,mirage::ScalarType::fp32,1'572'864,{24,16384}),
      operand("layers.0.hc_attn_scale",1'572'864,mirage::ScalarType::fp32,12,{3}),
      operand("layers.0.hc_attn_base",1'573'120,mirage::ScalarType::fp32,96,{24}),
      operand("layers.0.attn_norm.weight",1'573'376,mirage::ScalarType::bf16,8192,{4096}),
      operand("layers.0.attn.wq_a.weight",0,mirage::ScalarType::fp8_e4m3,4'194'304,{1024,4096}),
      operand("layers.0.attn.wq_a.scale",4'194'304,mirage::ScalarType::uint8,256,{8,32}),
      operand("layers.0.attn.q_norm.weight",73'404'928,mirage::ScalarType::bf16,2048,{1024}),
      operand("layers.0.attn.wq_b.weight",4'194'560,mirage::ScalarType::fp8_e4m3,33'554'432,{32768,1024}),
      operand("layers.0.attn.wq_b.scale",37'748'992,mirage::ScalarType::uint8,2048,{256,8}),
      operand("layers.0.attn.wkv.weight",37'751'040,mirage::ScalarType::fp8_e4m3,2'097'152,{512,4096}),
      operand("layers.0.attn.wkv.scale",39'848'192,mirage::ScalarType::uint8,128,{4,32}),
      operand("layers.0.attn.kv_norm.weight",73'406'976,mirage::ScalarType::bf16,1024,{512}),
      operand("layers.0.attn.attn_sink",73'408'000,mirage::ScalarType::fp32,256,{64}),
      operand("layers.0.attn.wo_a.weight_bf16",73'408'256,mirage::ScalarType::bf16,67'108'864,{8192,4096}),
      operand("layers.0.attn.wo_b.weight",39'848'448,mirage::ScalarType::fp8_e4m3,33'554'432,{4096,8192}),
      operand("layers.0.attn.wo_b.scale",73'402'880,mirage::ScalarType::uint8,2048,{32,64}),
      operand("layers.0.hc_ffn_fn",1'581'568,mirage::ScalarType::fp32,1'572'864,{24,16384}),
      operand("layers.0.hc_ffn_scale",3'154'432,mirage::ScalarType::fp32,12,{3}),
      operand("layers.0.hc_ffn_base",3'154'688,mirage::ScalarType::fp32,96,{24}),
      operand("layers.0.ffn_norm.weight",3'154'944,mirage::ScalarType::bf16,8192,{4096})}};
  mirage::ResidentNodeDescriptorV1 prepare{"layer.0.prepare","deepseek_v4.window_prepare_c1.v1","sm_121",
      4'451'840,256,prepare_inputs.data(),1,prepare_outputs.data(),4,&state,1,views.data(),views.size()};
  std::array<mirage::RuntimeTensorDescriptorV1,4> finish_inputs{{
      buffer("branch",mirage::ScalarType::bf16,8192,{1,4096}),prepare_outputs[1],prepare_outputs[2],prepare_outputs[3]}};
  auto finish_output=buffer("layer_output",mirage::ScalarType::bf16,32768,{1,4,4096});
  mirage::ResidentNodeDescriptorV1 finish{"layer.0.finish","deepseek_v4.window_finish_c1.v1","sm_121",
      0,256,finish_inputs.data(),4,&finish_output,1,nullptr,0,nullptr,0};
  const auto& plugin=native::layer_shell_plugin(); const char* reason{};
  if(!plugin.validate(&prepare,&reason))
    throw std::runtime_error(reason?reason:"layer-0 prepare descriptor rejected");
  if(!plugin.validate(&finish,&reason))
    throw std::runtime_error(reason?reason:"layer-0 finish descriptor rejected");
  auto wrong=prepare;wrong.workspace_bytes=0;require(!plugin.validate(&wrong,&reason),"bad layer-0 workspace admitted");
  auto context=std::make_shared<Context>();native::ActivationInput activation{context->value,context};
  const mirage::ResidentNodeDescriptorV1* nodes[]{&prepare,&finish};
  std::unique_ptr<void,mirage::DestroyResidentKernelV1> instance(plugin.create(&activation,nodes,2,&reason),plugin.destroy);
  require(instance!=nullptr,"layer-0 Plugin activation failed");
  Buffer attention_device(attention.size()),hc_device(hyper.size()),input(expanded.size()),ffn(8192),residual(32768),post(16),comb(64),kv(128*512*2),workspace(4'451'840),ffn_branch(branch.size()),output(32768);
  Stream stream;cuda(cuMemcpyHtoD(attention_device.value,attention.data(),attention.size()),"upload attention");
  cuda(cuMemcpyHtoD(hc_device.value,hyper.data(),hyper.size()),"upload hc");cuda(cuMemcpyHtoD(input.value,expanded.data(),expanded.size()),"upload input");cuda(cuMemsetD8(kv.value,0,128*512*2),"zero kv");cuda(cuMemcpyHtoD(ffn_branch.value,branch.data(),branch.size()),"upload branch");
  cuda(cuCtxSynchronize(),"drain pageable uploads before launches on the non-blocking stream");
  const auto ap=[&](std::size_t off){return reinterpret_cast<const void*>(attention_device.value+off);};
  const auto hp=[&](std::size_t off){return reinterpret_cast<const void*>(hc_device.value+off);};
  const void* operands[]{hp(0),hp(1'572'864),hp(1'573'120),hp(1'573'376),ap(0),ap(4'194'304),ap(73'404'800),ap(4'194'560),ap(37'748'992),ap(37'751'040),ap(39'848'192),ap(73'406'848),ap(73'407'872),ap(73'408'128),ap(39'848'320),ap(73'402'752),hp(1'581'568),hp(3'154'432),hp(3'154'688),hp(3'154'944)};
  const void* inputs[]{reinterpret_cast<void*>(input.value)};void* outputs[]{reinterpret_cast<void*>(ffn.value),reinterpret_cast<void*>(residual.value),reinterpret_cast<void*>(post.value),reinterpret_cast<void*>(comb.value)};void* states[]{reinterpret_cast<void*>(kv.value)};
  mirage::ResidentLaunchV1 launch{&prepare,inputs,outputs,states,operands,reinterpret_cast<void*>(workspace.value),1,1,0,stream.value};
  require(plugin.launch(instance.get(),&launch)==0,"layer-0 prepare failed");compare(ffn.value,layer/"ffn_input_bf16.bin",8192,stream.value);compare(residual.value,hc/"attn_after_hc_bf16.bin",32768,stream.value);compare(post.value,hc/"ffn_post_fp32.bin",16,stream.value);compare(comb.value,hc/"ffn_comb_fp32.bin",64,stream.value);compare(kv.value,layer/"sparse_kv_bf16.bin",1024,stream.value);
  const void* finish_in[]{reinterpret_cast<void*>(ffn_branch.value),reinterpret_cast<void*>(residual.value),reinterpret_cast<void*>(post.value),reinterpret_cast<void*>(comb.value)};void* finish_out[]{reinterpret_cast<void*>(output.value)};
  mirage::ResidentLaunchV1 finish_launch{&finish,finish_in,finish_out,nullptr,nullptr,nullptr,1,1,0,stream.value};
  require(plugin.launch(instance.get(),&finish_launch)==0,"layer-0 finish failed");compare(output.value,layer/"layer_output_bf16.bin",32768,stream.value);
  std::cout<<"V4 v1 layer-0 Plugin: prepare/finish boundaries bit-exact\n";return 0;
} catch(const std::exception& error){std::cerr<<"V4 layer-0 Plugin probe failed: "<<error.what()<<'\n';return 1;}
