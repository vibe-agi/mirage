// Bounded real-Package resident Window replay. Same frozen eight-route Oracle
// as routed/tools/native_probe.cpp; no checkpoint reader or new numeric reference.
#include "mirage/backends/qwen3_moe_resident/routed_plugin.hpp"
#include "mirage/package_runtime.hpp"
#include "mirage/device_page_table.hpp"
#include "artifact_contract.hpp"
#include <cuda.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace mirage;
using namespace mirage::backends::qwen3_moe_resident;
namespace {
using Bytes = std::vector<std::byte>;
void need(bool yes, const char* why) { if (!yes) throw std::runtime_error(why); }
void cuda(CUresult value, const char* why) {
  if (value != CUDA_SUCCESS) { std::cerr << why << " CUDA=" << value << '\n'; throw std::runtime_error(why); }
}
Bytes read(std::size_t count) {
  Bytes result(count); std::cin.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(count));
  need(std::cin.good(), "short frozen replay payload"); return result;
}
void same(const std::byte* a, const std::byte* b, std::size_t bytes, const char* label) {
  for (std::size_t i = 0; i < bytes; ++i) if (a[i] != b[i]) {
    std::cerr << label << " first mismatching byte=" << i << '\n'; throw std::runtime_error(label);
  }
}
void poison(const Bytes& bytes, std::size_t first, std::size_t end) {
  need(std::all_of(bytes.begin()+first, bytes.begin()+end, [](auto b) { return b == std::byte{0xa5}; }),
       "output/workspace guard changed");
}
struct Context {
  CUdevice device{}; CUcontext context{};
  Context() {
    cuda(cuInit(0), "CUDA init"); cuda(cuDeviceGet(&device, 0), "CUDA device");
    cuda(cuDevicePrimaryCtxRetain(&context, device), "retain context");
    cuda(cuCtxPushCurrent(context), "push context");
  }
  ~Context() {
    CUcontext popped{};
    if (cuCtxSynchronize()!=CUDA_SUCCESS || cuCtxPopCurrent(&popped)!=CUDA_SUCCESS || popped!=context ||
        cuDevicePrimaryCtxRelease(device)!=CUDA_SUCCESS) std::terminate();
  }
};
struct Memory {
  CUdeviceptr pointer{};
  explicit Memory(std::size_t bytes) { cuda(cuMemAlloc(&pointer, bytes), "allocate bounded probe buffer"); }
  ~Memory() { if (pointer && cuMemFree(pointer)!=CUDA_SUCCESS) std::terminate(); }
  Memory(const Memory&)=delete; Memory& operator=(const Memory&)=delete;
};
struct Stream {
  CUstream stream{};
  Stream() { cuda(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create probe stream"); }
  ~Stream() { if(cuStreamSynchronize(stream)!=CUDA_SUCCESS || cuStreamDestroy(stream)!=CUDA_SUCCESS)std::terminate(); }
};
struct Graph {
  CUgraph graph{}; CUgraphExec executable{};
  ~Graph() {
    if(executable && cuGraphExecDestroy(executable)!=CUDA_SUCCESS)std::terminate();
    if(graph && cuGraphDestroy(graph)!=CUDA_SUCCESS)std::terminate();
  }
};
// A negative case changes only one actual, leased device Page Table entry.
// Restore it on every exit, after draining the same caller stream. This is
// probe-local fault injection, never a production Page Table mutation path.
struct RestorePage {
  CUdeviceptr address;
  DevicePageEntry saved;
  CUstream stream;
  bool active=true;
  void restore() {
    if(!active)return;
    cuda(cuStreamSynchronize(stream),"drain before restoring actual Page Table entry");
    cuda(cuMemcpyHtoD(address,&saved,sizeof(saved)),"restore actual Page Table entry");
    active=false;
  }
  ~RestorePage() {
    if(active && (cuStreamSynchronize(stream)!=CUDA_SUCCESS ||
                  cuMemcpyHtoD(address,&saved,sizeof(saved))!=CUDA_SUCCESS))std::terminate();
  }
};
}

int main(int argc, char** argv) {
  try {
    need(argc==2 && std::endian::native==std::endian::little,
         "usage: mirage_qwen3_resident_window_probe ACTIVATION < original-oracle.raw");
    constexpr std::size_t capacity=1024, block_bytes=4759552, pad=256, work_bytes=45920256, output_bytes=4096*capacity;
    constexpr routed_embedded::IndirectWorkspace layout;
    static_assert(layout.rows==512 && layout.local_rows==64 && layout.bytes==5126144);
    std::array<Bytes,3> input{read(4096),read(32),read(32)};
    std::array<Bytes,8> blocks; for(auto& b:blocks)b=read(block_bytes);
    const auto expected_input=read(2048), expected_scale=read(64), expected_gate=read(24576);
    const auto expected_a2=read(6144), expected_a2sf=read(64), expected_rows=read(32768), expected=read(4096);
    need(std::cin.peek()==std::char_traits<char>::eof(), "trailing frozen replay payload");
    constexpr std::array<std::int32_t,8> low{7,0,5,2,6,1,4,3}, high{127,120,125,122,126,121,124,123};
    need(std::memcmp(input[1].data(),low.data(),32)==0,"frozen route IDs differ");
    std::array<std::uint32_t,4> packed{};
    for(unsigned i=0;i<16;++i) {
      std::uint32_t bits{};std::memcpy(&bits,expected_scale.data()+4*i,4);
      need((bits&0x807fffffU)==0 && ((bits>>23)&255)!=255,"invalid frozen positive power-of-two scale");
      packed[i/4]|=((bits>>23)&255)<<(8*(i%4));
    }
    auto context=std::make_shared<Context>();
    KernelRegistry registry;
    registry.register_routed_expert_plugin(routed_plugin(),
        std::make_shared<const RoutedActivationInput>(RoutedActivationInput{context->context,context}));
    auto runtime=PackageRuntime::activate(argv[1],registry);
    runtime->wait_prewarm();  // prewarm is asynchronous; the Window needs layer0 resident
    const auto initial=runtime->snapshot();
    need(initial.expert_pages==6144 && initial.ready_pages==128 && initial.arena_slots==128 && initial.pinned_pages==0,
         "probe requires unchanged full catalog with actual layer0/128 Experts prewarmed");
    RuntimeTensorDescriptorV1 inputs[]{
      {"hidden",capacity*4096,ScalarType::bf16,2,{capacity,2048},{2048,1}},
      {"ids",capacity*32,ScalarType::int32,2,{capacity,8},{8,1}},
      {"weights",capacity*32,ScalarType::fp32,2,{capacity,8},{8,1}}};
    RuntimeTensorDescriptorV1 output{"output",output_bytes,ScalarType::bf16,2,{capacity,2048},{2048,1}};
    ResidentNodeDescriptorV1 node{"bounded.resident.routed","qwen3_moe.fp8_routed_expert.v1","sm_121",
        work_bytes,256,inputs,3,&output,1,nullptr,0,nullptr,0};
    RoutedDomainDescriptorV1 domain{0,0,128,8};
    runtime->validate_routed_node(node,domain);
    {
      std::array<ExpertKey,8> keys;for(unsigned i=0;i<8;++i)keys[i]={0,i};
      auto lease=runtime->acquire_set(keys);
      Bytes actual(block_bytes);
      for(unsigned i=0;i<8;++i) {
        cuda(cuMemcpyDtoH(actual.data(),reinterpret_cast<CUdeviceptr>(lease.experts()[i].device_block),block_bytes),"read admitted Block");
        same(actual.data(),blocks[i].data(),block_bytes,"actual Package differs from frozen Oracle Block");
      }
    }
    std::array<std::unique_ptr<Memory>,3> device_inputs;
    for(unsigned i=0;i<3;++i){
      input[i].resize(inputs[i].bytes,std::byte{0xa5});device_inputs[i]=std::make_unique<Memory>(inputs[i].bytes);
      cuda(cuMemcpyHtoD(device_inputs[i]->pointer,input[i].data(),input[i].size()),"upload probe input");
    }
    Memory work(work_bytes+2*pad), out(output_bytes+2*pad), status(4);
    Stream stream;
    const void* ip[]{reinterpret_cast<void*>(device_inputs[0]->pointer),reinterpret_cast<void*>(device_inputs[1]->pointer),
                     reinterpret_cast<void*>(device_inputs[2]->pointer)};
    void* op[]{reinterpret_cast<void*>(out.pointer+pad)};
    ResidentLaunchV1 arguments{&node,ip,op,nullptr,nullptr,reinterpret_cast<void*>(work.pointer+pad),1,1,0,stream.stream};
    auto window=runtime->prepare_resident_window(node,domain,1024*1024);
    need(runtime->snapshot().pinned_pages==128,"Window did not retain the complete actual domain");
    Bytes host_work(work_bytes+2*pad),host_output(output_bytes+2*pad);
    auto reset=[&](std::uint32_t initial_status=0){
      cuda(cuMemsetD8Async(work.pointer,0xa5,host_work.size(),stream.stream),"poison scratch");
      cuda(cuMemsetD8Async(out.pointer,0xa5,host_output.size(),stream.stream),"poison output");
      cuda(cuMemsetD32Async(status.pointer,initial_status,1,stream.stream),"seed caller status");
    };
    auto collect=[&](bool valid){
      cuda(cuStreamSynchronize(stream.stream),"complete resident routing");
      std::uint32_t value{};cuda(cuMemcpyDtoH(&value,status.pointer,4),"read completion status");
      need((value==0)==valid,"device routing status differs");
      cuda(cuMemcpyDtoH(host_work.data(),work.pointer,host_work.size()),"read scratch");
      cuda(cuMemcpyDtoH(host_output.data(),out.pointer,host_output.size()),"read output");
      poison(host_work,0,pad);poison(host_work,pad+work_bytes,host_work.size());
      poison(host_output,0,pad);poison(host_output,pad+(valid?4096:0),host_output.size());
      // For a valid complete eight-tile F1 launch, both GEMMs overwrite every
      // output row. Zero activation padding therefore produces exact +0 BF16
      // even when the whole incoming workspace was poisoned, not pre-zeroed.
      if(valid){
        static constexpr std::array<std::byte,4096> zero{};
        const auto* w=host_work.data()+pad;
        for(unsigned row=0;row<512;++row)if(row%64!=0){
          same(w+layout.gate_up+row*3072,zero.data(),3072,"complete padded gate/up output");
          same(w+layout.route_rows+row*4096,zero.data(),4096,"complete padded route output");
        }
      }
      return value;
    };
    auto verify_low=[&]{
      const auto* w=host_work.data()+pad;
      for(unsigned ordinal=0;ordinal<8;++ordinal){
        const auto row=ordinal*64;
        same(w+layout.a1+row*2048,expected_input.data(),2048,"input FP8");
        same(w+layout.gate_up+row*3072,expected_gate.data()+ordinal*3072,3072,"gate/up");
        same(w+layout.a2+row*768,expected_a2.data()+ordinal*768,768,"activation FP8");
        for(unsigned p=0;p<2;++p)same(w+layout.sf2+(p*512+row)*4,expected_a2sf.data()+ordinal*8+p*4,4,"activation scale");
        same(w+layout.route_rows+row*4096,expected_rows.data()+ordinal*4096,4096,"unweighted route output");
      }
      for(unsigned row=0;row<512;++row){
        std::int32_t actual{};std::memcpy(&actual,w+layout.indices+row*4,4);
        need(actual==(row%64==0?low[row/64]:-1),"GPU-selected Expert ID/padding differs");
        for(unsigned p=0;p<4;++p){const std::uint32_t wanted=row%64==0?packed[p]:0;
          same(w+layout.sf1+(p*512+row)*4,reinterpret_cast<const std::byte*>(&wanted),4,"full input scale footprint");}
        if(row%64!=0)for(unsigned p=0;p<2;++p){const std::uint32_t zero=0;
          same(w+layout.sf2+(p*512+row)*4,reinterpret_cast<const std::byte*>(&zero),4,"full padded activation scale footprint");}
      }
      same(host_output.data()+pad,expected.data(),4096,"weighted output");
    };
    reset();window.launch(arguments,reinterpret_cast<void*>(status.pointer));collect(true);verify_low();
    Graph graph;
    cuda(cuStreamBeginCapture(stream.stream,CU_STREAM_CAPTURE_MODE_GLOBAL),"begin Window capture");
    window.launch(arguments,reinterpret_cast<void*>(status.pointer));
    cuda(cuStreamEndCapture(stream.stream,&graph.graph),"end Window capture");
    cuda(cuGraphInstantiate(&graph.executable,graph.graph,0),"instantiate Window graph");
    for(unsigned repeat=0;repeat<3;++repeat){reset();cuda(cuGraphLaunch(graph.executable,stream.stream),"replay Window graph");collect(true);verify_low();}
    // Changing only device IDs selects different actual Experts without recapture.
    cuda(cuMemcpyHtoD(device_inputs[1]->pointer,high.data(),32),"select high Expert IDs");
    std::array<ExpertKey,8> high_keys;for(unsigned i=0;i<8;++i)high_keys[i]={0,static_cast<std::uint32_t>(high[i])};
    {
      auto lease=runtime->acquire_set(high_keys);std::array<RoutedExpertBindingV1,8> bindings;
      for(unsigned i=0;i<8;++i){const auto& b=lease.experts()[i];bindings[i]={b.key.layer_id,b.key.expert_id,b.page_index,b.generation,b.device_block,b.block_bytes};}
      RoutedExpertLaunchV1 legacy{&node,&domain,bindings.data(),8,ip,op,nullptr,nullptr,arguments.workspace,work_bytes,1,1,0,stream.stream};
      reset();lease.launch_routed(legacy);collect(true);
    }
    const auto high_reference=host_work;const auto high_output=host_output;
    reset();cuda(cuGraphLaunch(graph.executable,stream.stream),"GPU selects uncaptured high IDs");collect(true);
    for(unsigned ordinal=0;ordinal<8;++ordinal){const auto row=ordinal*64;
      same(host_work.data()+pad+layout.gate_up+row*3072,high_reference.data()+pad+layout.gate_up+row*3072,3072,"high-ID gate/up");
      same(host_work.data()+pad+layout.route_rows+row*4096,high_reference.data()+pad+layout.route_rows+row*4096,4096,"high-ID route output");}
    same(host_output.data()+pad,high_output.data()+pad,4096,"high-ID final output");
    cuda(cuMemcpyHtoD(device_inputs[1]->pointer,low.data(),32),"restore frozen IDs");
    // Freeze the original helper's status values as regression literals, not
    // aliases of its mutable implementation enum. Output/padding checks above
    // and all eight-route intermediate Oracle checks stay unchanged.
    constexpr std::uint32_t invalid_id=1,duplicate_id=2,not_ready=8,
        stale_generation=16,address_mismatch=32,invalid_arguments=64,prior_failure=0x80000000U;
    std::array<float,8> frozen_weights{};
    std::memcpy(frozen_weights.data(),input[2].data(),sizeof(frozen_weights));
    unsigned negative_cases=0,recoveries=0;
    auto rejected=[&](const char* label,unsigned ordinal,std::uint32_t expected_status,
                      std::uint32_t initial_status=0){
      try {
        reset(initial_status);
        cuda(cuGraphLaunch(graph.executable,stream.stream),"invalid graph replay");
        const auto error=collect(false);
        need(error==(initial_status|expected_status),"exact device validation status flags differ");
        for(unsigned row=0;row<512;++row){
          std::int32_t selected{};
          std::memcpy(&selected,host_work.data()+pad+layout.indices+row*4,4);
          need(selected==-1,"failed validation left a usable Expert index");
        }
        ++negative_cases;
      }catch(...){std::cerr<<"negative case="<<label<<" ordinal="<<ordinal<<'\n';throw;}
    };
    auto recover=[&]{
      cuda(cuMemcpyHtoD(device_inputs[1]->pointer,low.data(),sizeof(low)),"restore frozen IDs");
      cuda(cuMemcpyHtoD(device_inputs[2]->pointer,frozen_weights.data(),sizeof(frozen_weights)),"restore frozen weights");
      reset();cuda(cuGraphLaunch(graph.executable,stream.stream),"same-context recovery replay");
      collect(true);verify_low();++recoveries;
    };
    constexpr const char* route_errors[]{"ID above domain","negative ID","duplicate ID","NaN weight","negative weight"};
    for(unsigned ordinal=0;ordinal<8;++ordinal)for(unsigned bad=0;bad<5;++bad){
      auto ids=low;auto weights=frozen_weights;
      if(bad==0)ids[ordinal]=128;
      if(bad==1)ids[ordinal]=-1;
      // Includes ordinal0 duplicating a later route and ordinal7 an earlier
      // route; detection cannot assume only the mutated lane has the error.
      if(bad==2)ids[ordinal]=low[(ordinal+1)%8];
      if(bad==3)weights[ordinal]=std::numeric_limits<float>::quiet_NaN();
      if(bad==4)weights[ordinal]=-1.0F;
      cuda(cuMemcpyHtoD(device_inputs[1]->pointer,ids.data(),sizeof(ids)),"inject invalid route");
      cuda(cuMemcpyHtoD(device_inputs[2]->pointer,weights.data(),sizeof(weights)),"inject invalid weight");
      rejected(route_errors[bad],ordinal,bad<2?invalid_id:bad==2?duplicate_id:invalid_arguments);
      recover();
    }
    {
      std::array<ExpertKey,8> keys;
      for(unsigned ordinal=0;ordinal<8;++ordinal)keys[ordinal]={0,static_cast<std::uint32_t>(low[ordinal])};
      auto lease=runtime->acquire_set(keys);
      std::array<CUdeviceptr,8> addresses{};
      std::array<DevicePageEntry,8> saved{};
      for(unsigned ordinal=0;ordinal<8;++ordinal){
        const auto& entry=lease.experts()[ordinal];
        need(entry.key==keys[ordinal] && entry.page_index<initial.expert_pages,"leased fault-injection entry differs");
        addresses[ordinal]=reinterpret_cast<CUdeviceptr>(lease.device_page_table())+entry.page_index*sizeof(DevicePageEntry);
        cuda(cuMemcpyDtoH(&saved[ordinal],addresses[ordinal],sizeof(DevicePageEntry)),"save actual Page Table entry");
        need(saved[ordinal].ready==1 && saved[ordinal].generation==entry.generation &&
             saved[ordinal].address==reinterpret_cast<std::uintptr_t>(entry.device_block),"actual leased Page Table entry differs");
      }
      constexpr const char* page_errors[]{"page not ready","stale generation","address mismatch"};
      constexpr std::uint32_t page_status[]{not_ready,stale_generation,address_mismatch};
      for(unsigned ordinal=0;ordinal<8;++ordinal)for(unsigned bad=0;bad<3;++bad){
        RestorePage restore{addresses[ordinal],saved[ordinal],stream.stream};
        auto corrupt=saved[ordinal];
        if(bad==0)corrupt.ready=0;
        if(bad==1)corrupt.generation^=1U;
        if(bad==2)corrupt.address=0;
        cuda(cuMemcpyHtoD(restore.address,&corrupt,sizeof(corrupt)),"inject invalid actual Page Table entry");
        rejected(page_errors[bad],ordinal,page_status[bad]);
        restore.restore();recover();
      }
      // Separate lanes report independent bits, which must be unioned with the
      // caller's earlier sticky failure even though no route may execute.
      auto ids=low;auto weights=frozen_weights;
      ids[0]=128;ids[2]=ids[1];weights[7]=std::numeric_limits<float>::quiet_NaN();
      cuda(cuMemcpyHtoD(device_inputs[1]->pointer,ids.data(),sizeof(ids)),"inject multi-lane invalid routes");
      cuda(cuMemcpyHtoD(device_inputs[2]->pointer,weights.data(),sizeof(weights)),"inject multi-lane invalid weights");
      RestorePage restore{addresses[4],saved[4],stream.stream};
      auto corrupt=saved[4];corrupt.ready=0;corrupt.generation^=1U;corrupt.address=0;
      cuda(cuMemcpyHtoD(restore.address,&corrupt,sizeof(corrupt)),"inject multi-flag Page Table error");
      rejected("multi-lane flags plus caller sticky",4,
               invalid_id|duplicate_id|invalid_arguments|not_ready|stale_generation|address_mismatch,prior_failure);
      restore.restore();recover();
    }
    rejected("caller sticky only",0,0,prior_failure);recover();
    need(negative_cases==66 && recoveries==negative_cases,"negative-case/recovery extent differs");
    for(unsigned i=0;i<3;++i){Bytes actual(input[i].size());cuda(cuMemcpyDtoH(actual.data(),device_inputs[i]->pointer,actual.size()),"read readonly input");
      same(actual.data(),input[i].data(),actual.size(),"readonly input changed");}
    cuda(cuGraphExecDestroy(graph.executable),"retire Window graph executable");graph.executable=nullptr;
    cuda(cuGraphDestroy(graph.graph),"retire Window graph");graph.graph=nullptr;
    window=ResidentExpertWindow{};
    {
      std::array<ExpertKey,8> keys;for(unsigned i=0;i<8;++i)keys[i]={0,i};
      auto lease=runtime->acquire_set(keys);Bytes actual(block_bytes);
      for(unsigned i=0;i<8;++i){
        cuda(cuMemcpyDtoH(actual.data(),reinterpret_cast<CUdeviceptr>(lease.experts()[i].device_block),block_bytes),"read final Oracle Block");
        same(actual.data(),blocks[i].data(),block_bytes,"Oracle Block changed during replay");
      }
    }
    const auto final=runtime->snapshot();
    need(final.ready_pages==128 && final.pinned_pages==0 && final.loading_pages==0 &&
         final.filesystem_reads==initial.filesystem_reads && final.faults==initial.faults,"Window changed residency or performed online I/O");
    std::cout << "{\"real_package_layer\":0,\"resident_experts\":128,\"oracle_routes\":8,\"fixed_oracle_bit_exact\":true,"
        "\"single_window_graph_replay\":true,\"dynamic_high_ids_match_retained_native\":true,\"negative_cases\":66,"
        "\"negative_ordinals\":8,\"exact_status_flags\":true,\"rejected_indices_all_invalid\":true,\"full_gemm_padding_zero\":true,"
        "\"same_context_recovery\":true,\"same_context_recoveries\":66,\"timed_weight_reads_zero\":true,\"full_model_passed\":false}\n";
  }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
