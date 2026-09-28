// Diagnostic only: same real finalized LM-head bytes and existing Plugin.
// Compare storage and graph submission, not different math/model implementations.
#include "mirage/backends/qwen3_moe_resident/basic_plugin.hpp"
#include "sha256.hpp"
#include <cuda.h>
#include <nlohmann/json.hpp>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace native=mirage::backends::qwen3_moe_resident;
using Json=nlohmann::json;
namespace {
constexpr std::size_t hidden=native::basic_hidden_size,vocab=native::basic_vocabulary_size;
constexpr std::size_t weight_bytes=hidden*vocab*2;
constexpr off_t weight_offset=1563430912;
constexpr const char* weight_sha="54e0d53ff384a34b088e9fa9ecba1f49993db31fc48dcf339d2a704dd2fdacee";
void need(bool value,const char* why){if(!value)throw std::runtime_error(why);}
void check(CUresult value,const char* why){if(value!=CUDA_SUCCESS)throw std::runtime_error(std::string(why)+" CUDA="+std::to_string(value));}
struct Context {
  CUdevice device{};CUcontext value{};
  Context(){check(cuInit(0),"init");check(cuDeviceGet(&device,0),"device");
    check(cuDevicePrimaryCtxRetain(&value,device),"retain");check(cuCtxPushCurrent(value),"push");}
  ~Context(){CUcontext popped{};
    if(cuCtxSynchronize()!=CUDA_SUCCESS || cuCtxPopCurrent(&popped)!=CUDA_SUCCESS || popped!=value ||
       cuDevicePrimaryCtxRelease(device)!=CUDA_SUCCESS)std::terminate();}
};
std::string hash(const void* pointer,std::size_t bytes){
  return mirage::detail::sha256_hex(std::span(static_cast<const std::byte*>(pointer),bytes));
}
void load_weight(const char* path,void* destination){
  const int fd=::open(path,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
  need(fd>=0,"open compiled Resident pack");
  struct stat before{},after{};
  need(::fstat(fd,&before)==0 && S_ISREG(before.st_mode) &&
       before.st_size>=weight_offset+static_cast<off_t>(weight_bytes),"Resident file type/extent differs");
  std::size_t done=0;
  while(done<weight_bytes){
    const auto got=::pread(fd,static_cast<std::byte*>(destination)+done,weight_bytes-done,weight_offset+done);
    if(got<0 && errno==EINTR)continue;
    need(got>0,"short Resident view read");done+=static_cast<std::size_t>(got);
  }
  need(::fstat(fd,&after)==0 && before.st_dev==after.st_dev && before.st_ino==after.st_ino &&
       before.st_size==after.st_size && before.st_mtim.tv_sec==after.st_mtim.tv_sec &&
       before.st_mtim.tv_nsec==after.st_mtim.tv_nsec && before.st_ctim.tv_sec==after.st_ctim.tv_sec &&
       before.st_ctim.tv_nsec==after.st_ctim.tv_nsec,"Resident file changed during read");
  need(::close(fd)==0 && hash(destination,weight_bytes)==weight_sha,"actual finalized LM-head SHA differs");
}
}
int main(int argc,char** argv){
  Json result{{"kind","qwen3-real-lm-head-memory-and-graph-diagnostic"},{"complete",false},
              {"same_kernel_output_agreement",false},{"model_numeric_qualified",false},{"cases",Json::array()}};
  try{
    need(argc==2 && std::endian::native==std::endian::little,"usage: weight_access_probe COMPILED_RESIDENT_PACK");
    auto context=std::make_shared<Context>();
    CUstream stream{};check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING),"stream");
    CUevent start{},stop{};check(cuEventCreate(&start,0),"start event");check(cuEventCreate(&stop,0),"stop event");
    void* pinned{};CUdeviceptr mapped{},device{},managed{},input{},output{},workspace{};
    check(cuMemHostAlloc(&pinned,weight_bytes,CU_MEMHOSTALLOC_DEVICEMAP),"pinned weights");
    check(cuMemHostGetDevicePointer(&mapped,pinned,0),"pinned alias");
    load_weight(argv[1],pinned);
    check(cuMemAlloc(&device,weight_bytes),"device weights");
    check(cuMemcpyHtoD(device,pinned,weight_bytes),"upload exact device weights");
    check(cuMemAllocManaged(&managed,weight_bytes,CU_MEM_ATTACH_GLOBAL),"managed weights");
    // Match a host-visible Resident loader: CPU writes, not an implicit claim
    // that a managed allocation is equivalent to cudaMalloc device storage.
    std::memcpy(reinterpret_cast<void*>(managed),pinned,weight_bytes);
    check(cuMemAlloc(&input,hidden*2),"input");check(cuMemAlloc(&output,vocab*2),"output");
    check(cuMemAlloc(&workspace,native::basic_linear_workspace_bytes),"workspace");
    std::array<std::uint16_t,hidden> values{};
    for(unsigned i=0;i<hidden;++i){const float value=(static_cast<int>((i*17)%257)-128)/128.0F;
      std::uint32_t bits{};std::memcpy(&bits,&value,4);values[i]=static_cast<std::uint16_t>(bits>>16);}
    check(cuMemcpyHtoD(input,values.data(),sizeof(values)),"input upload");
    mirage::RuntimeTensorDescriptorV1 in{"input",hidden*2,mirage::ScalarType::bf16,2,{1,hidden},{hidden,1}};
    mirage::RuntimeTensorDescriptorV1 out{"output",vocab*2,mirage::ScalarType::bf16,2,{1,vocab},{vocab,1}};
    mirage::ResidentOperandDescriptorV1 weight{"resident.lm_head.weight",0,weight_bytes,
      mirage::ScalarType::bf16,2,{vocab,hidden},{hidden,1}};
    mirage::ResidentNodeDescriptorV1 node{"lm_head","qwen3_moe.lm_head.v1","sm_121",
      native::basic_linear_workspace_bytes,256,&in,1,&out,1,nullptr,0,&weight,1};
    const auto& plugin=native::basic_plugin();const mirage::ResidentNodeDescriptorV1* selected[]{&node};
    native::BasicActivationInput activation{context->value,context};const char* reason{};
    need(plugin.validate(&node,&reason),"descriptor rejected");
    void* instance=plugin.create(&activation,selected,1,&reason);
    need(instance!=nullptr,reason?reason:"Plugin create failed");
    const void* inputs[]{reinterpret_cast<void*>(input)};void* outputs[]{reinterpret_cast<void*>(output)};
    const void* weights[]{reinterpret_cast<void*>(device)};
    mirage::ResidentLaunchV1 launch{&node,inputs,outputs,nullptr,weights,reinterpret_cast<void*>(workspace),1,1,0,stream};
    std::vector<std::uint16_t> expected(vocab),actual(vocab);
    need(plugin.launch(instance,&launch)==0,"initial reference launch");check(cuStreamSynchronize(stream),"initial complete");
    check(cuMemcpyDtoH(expected.data(),output,vocab*2),"reference output");
    // Paired/reversed order and per-case warmup; these are diagnostic kernel
    // durations, never substituted for the complete-model timing score.
    constexpr unsigned order[]{0,1,2,5,4,3,3,4,5,2,1,0};
    for(unsigned round=0;round<std::size(order);++round){
      const auto choice=order[round];const auto storage=choice%3;const bool graph=choice>=3;
      weights[0]=reinterpret_cast<void*>(storage==0?mapped:storage==1?device:managed);
      for(int i=0;i<3;++i)need(plugin.launch(instance,&launch)==0,"warmup launch");
      check(cuStreamSynchronize(stream),"warmup complete");
      CUgraph captured{};CUgraphExec executable{};
      if(graph){
        check(cuStreamBeginCapture(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),"begin graph capture");
        need(plugin.launch(instance,&launch)==0,"capture launch");
        check(cuStreamEndCapture(stream,&captured),"end graph capture");
        check(cuGraphInstantiateWithFlags(&executable,captured,0),"instantiate graph");
        check(cuGraphUpload(executable,stream),"upload graph");check(cuStreamSynchronize(stream),"graph ready");
      }
      Json times=Json::array();
      for(int i=0;i<20;++i){
        check(cuEventRecord(start,stream),"start record");
        if(graph)check(cuGraphLaunch(executable,stream),"graph launch");
        else need(plugin.launch(instance,&launch)==0,"regular launch");
        check(cuEventRecord(stop,stream),"stop record");check(cuEventSynchronize(stop),"stop wait");
        float ms{};check(cuEventElapsedTime(&ms,start,stop),"elapsed");times.push_back(ms);
      }
      check(cuMemcpyDtoH(actual.data(),output,vocab*2),"output read");need(actual==expected,"storage/graph changed output bytes");
      result["cases"].push_back({{"round",round},{"storage",storage==0?"pinned":storage==1?"device":"managed"},
        {"submission",graph?"graph":"regular"},{"gpu_interval_ms",times},{"output_sha256",hash(actual.data(),vocab*2)}});
      if(executable)check(cuGraphExecDestroy(executable),"destroy graph exec");
      if(captured)check(cuGraphDestroy(captured),"destroy graph");
    }
    need(hash(pinned,weight_bytes)==weight_sha,"pinned weights changed");
    need(hash(reinterpret_cast<void*>(managed),weight_bytes)==weight_sha,"managed weights changed");
    std::vector<std::byte> copied(weight_bytes);check(cuMemcpyDtoH(copied.data(),device,weight_bytes),"device weight readback");
    need(hash(copied.data(),copied.size())==weight_sha,"device weights changed");
    plugin.destroy(instance);activation.context_owner.reset();
    check(cuMemFree(workspace),"free workspace");check(cuMemFree(output),"free output");check(cuMemFree(input),"free input");
    check(cuMemFree(device),"free device weights");check(cuMemFree(managed),"free managed weights");
    check(cuMemFreeHost(pinned),"free pinned weights");
    check(cuEventDestroy(start),"destroy start");check(cuEventDestroy(stop),"destroy stop");check(cuStreamDestroy(stream),"destroy stream");
    context.reset();
    result["weight_sha256"]=weight_sha;result["weight_bytes"]=weight_bytes;
    result["complete"]=true;result["same_kernel_output_agreement"]=true;
    result["full_model_executed"]=false;std::cout<<result.dump()<<'\n';return 0;
  }catch(const std::exception& error){result["error"]=error.what();std::cout<<result.dump()<<std::endl;std::_Exit(1);}
}
