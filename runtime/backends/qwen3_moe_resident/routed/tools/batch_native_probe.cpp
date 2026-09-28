// C1024 public Routed Plugin replay. Inputs and reference are authenticated by
// batch_replay_input.py before this native-only process starts. No checkpoint,
// JSON, Torch, JIT, or temporary host upload in the Plugin's online operation.
#include "mirage/backends/qwen3_moe_resident/routed_plugin.hpp"
#include "artifact_contract.hpp"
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
#include <stdexcept>
#include <string>
#include <vector>
using namespace mirage;
using namespace mirage::backends::qwen3_moe_resident;
namespace {
using Bytes=std::vector<std::byte>;
void need(bool x,const char* text){if(!x)throw std::runtime_error(text);}
void check(CUresult r,const char* text){if(r!=CUDA_SUCCESS)throw std::runtime_error(std::string(text)+" CUDA="+std::to_string(r));}
Bytes read(std::size_t n){Bytes b(n);std::cin.read(reinterpret_cast<char*>(b.data()),static_cast<std::streamsize>(n));need(std::cin.good(),"short batch probe stdin");return b;}
void exact(const std::byte* actual,const std::byte* expected,std::size_t n,const char* label){
  for(std::size_t i=0;i<n;++i)if(actual[i]!=expected[i])throw std::runtime_error(std::string(label)+
    " first byte="+std::to_string(i)+" actual="+std::to_string(std::to_integer<unsigned>(actual[i]))+
    " expected="+std::to_string(std::to_integer<unsigned>(expected[i])));
}
void guard(const Bytes& v,std::size_t begin,std::size_t end){
  need(std::all_of(v.begin()+begin,v.begin()+end,[](auto b){return b==std::byte{0xa5};}),"batch writable guard/tail changed");
}
}
int main(int argc,char** argv){
  try{
    need((argc==1 || (argc==2 && std::strcmp(argv[1],"--owner-subsets")==0)) &&
         std::endian::native==std::endian::little,"batch probe accepts only [--owner-subsets] and admitted stdin");
    const bool owner_subsets=argc==2;
    unsigned tokens{};const auto header=read(4);std::memcpy(&tokens,header.data(),4);
    need(tokens==1 || tokens==65 || tokens==1024,"batch probe token bound differs");
    need(!owner_subsets || tokens>1,"batch Owner probe requires actual Prefill rows");
    constexpr std::size_t capacity=1024,block_bytes=4759552,pad=256;
    constexpr routed_embedded::BatchWorkspace work;
    constexpr routed_embedded::Workspace m1(64);
    need(routed_batch_workspace_bytes()==work.bytes,"batch Plugin workspace differs");
    std::array<Bytes,3> inputs{read(tokens*4096),read(tokens*32),read(tokens*32)};
    std::array<Bytes,8> blocks;for(auto& b:blocks)b=read(block_bytes);
    const auto expected_quant=read(tokens*2048),expected_sf=read(tokens*64),expected_gate=read(tokens*3072);
    const auto expected_a2=read(tokens*768),expected_a2sf=read(tokens*8),expected_rows=read(tokens*32768),expected=read(tokens*4096);
    need(std::cin.peek()==std::char_traits<char>::eof(),"trailing batch probe input");
    constexpr unsigned order[]{7,0,5,2,6,1,4,3};
    std::vector<std::uint32_t> route_ids(tokens*8);std::memcpy(route_ids.data(),inputs[1].data(),tokens*32);
    for(unsigned t=0;t<tokens;++t)for(unsigned o=0;o<8;++o)need(route_ids[t*8+o]==order[(o+t)%8],"batch ordered routes differ");
    TensorViewDescriptor views[]{
      {"w13_weight",0,3145728,ScalarType::fp8_e4m3,2,{1536,2048},{2048,1}},
      {"w13_weight_scale_inv",3145728,24576,ScalarType::int32,2,{1536,4},{1,1536}},
      {"w2_weight",3170304,1572864,ScalarType::fp8_e4m3,2,{2048,768},{768,1}},
      {"w2_weight_scale_inv",4743168,16384,ScalarType::int32,2,{2048,2},{1,2048}}};
    PackageKernelDescriptor package{"qwen3_moe.fp8_routed_expert.v1","sm_121","qwen3_moe.fp8_e4m3.ue8m0.v1",
      block_bytes,44844,views,4,4096,capacity};
    RuntimeTensorDescriptorV1 input_desc[]{
      {"hidden",capacity*4096,ScalarType::bf16,2,{1024,2048},{2048,1}},
      {"ids",capacity*32,ScalarType::int32,2,{1024,8},{8,1}},
      {"weights",capacity*32,ScalarType::fp32,2,{1024,8},{8,1}}};
    RuntimeTensorDescriptorV1 output_desc{"out",capacity*4096,ScalarType::bf16,2,{1024,2048},{2048,1}};
    ResidentNodeDescriptorV1 node{"bounded.batch.routed","qwen3_moe.fp8_routed_expert.v1","sm_121",
      work.bytes,256,input_desc,3,&output_desc,1,nullptr,0,nullptr,0};
    RoutedDomainDescriptorV1 domain{0,0,128,8};
    const auto& plugin=routed_plugin();need(plugin.validate_package(&package,nullptr),"batch Package rejected");
    check(cuInit(0),"init");CUdevice device{};CUcontext context{};
    check(cuDeviceGet(&device,0),"device");check(cuDevicePrimaryCtxRetain(&context,device),"retain context");
    bool finished=false;
    auto owner=std::shared_ptr<const void>(context,[&](const void*) noexcept {
      if(finished && cuDevicePrimaryCtxRelease(device)!=CUDA_SUCCESS)std::_Exit(1);
    });
    check(cuCtxPushCurrent(context),"push context");
    std::array<CUdeviceptr,3> gpu_inputs{};std::array<CUdeviceptr,8> gpu_blocks{};
    for(unsigned i=0;i<3;++i){
      inputs[i].resize(input_desc[i].bytes,std::byte{0xa5});
      check(cuMemAlloc(&gpu_inputs[i],inputs[i].size()),"allocate full input capacity");
      check(cuMemcpyHtoD(gpu_inputs[i],inputs[i].data(),inputs[i].size()),"upload input");
    }
    for(unsigned i=0;i<8;++i){
      check(cuMemAlloc(&gpu_blocks[i],block_bytes),"allocate exact Block");need(gpu_blocks[i]%4096==0,"exact Block allocator alignment differs");
      check(cuMemcpyHtoD(gpu_blocks[i],blocks[i].data(),block_bytes),"upload Block");
    }
    check(cuCtxSynchronize(),"finish uploads");CUstream stream{};check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING),"create stream");
    std::array<CUdeviceptr,2> gpu_work{},gpu_output{};
    for(unsigned mode=0;mode<2;++mode){const auto padding=mode?0:2*pad;
      check(cuMemAlloc(&gpu_work[mode],work.bytes+padding),"allocate exact/guarded workspace");
      check(cuMemAlloc(&gpu_output[mode],capacity*4096+padding),"allocate exact/guarded output");}
    RoutedActivationInput activation{context,owner};const char* reason{};
    void* instance=plugin.create(&activation,&package,&reason);
    if(!instance)throw std::runtime_error(std::string("batch create: ")+(reason?reason:"none"));
    need(plugin.validate_node(instance,&node,&domain,nullptr),"batch node rejected");
    std::vector<RoutedExpertBindingV1> bindings(tokens*8);
    for(unsigned i=0;i<tokens*8;++i){const auto eid=route_ids[i];bindings[i]={0,eid,eid,5+eid,reinterpret_cast<void*>(gpu_blocks[eid]),block_bytes};}
    const void* input_ptrs[]{reinterpret_cast<void*>(gpu_inputs[0]),reinterpret_cast<void*>(gpu_inputs[1]),reinterpret_cast<void*>(gpu_inputs[2])};
    Bytes workspace(work.bytes+2*pad),output(capacity*4096+2*pad);
    unsigned launches=0;
    for(unsigned mode=0;mode<2;++mode){const auto offset=mode?0:pad;
      for(unsigned repeat=0;repeat<3;++repeat){
        check(cuMemsetD8Async(gpu_work[mode],0xa5,work.bytes+offset*2,stream),"poison workspace");
        check(cuMemsetD8Async(gpu_output[mode],0xa5,capacity*4096+offset*2,stream),"poison output");
        void* output_ptrs[]{reinterpret_cast<void*>(gpu_output[mode]+offset)};
        RoutedExpertLaunchV1 request{&node,&domain,bindings.data(),bindings.size(),input_ptrs,output_ptrs,nullptr,nullptr,
          reinterpret_cast<void*>(gpu_work[mode]+offset),work.bytes,tokens,mode+1,repeat*1024,stream};
        const auto status=plugin.launch(instance,&request);check(cuStreamSynchronize(stream),"finish actual batch");need(status==0,"batch enqueue failed");
        check(cuMemcpyDtoH(workspace.data(),gpu_work[mode],work.bytes+offset*2),"read workspace");
        check(cuMemcpyDtoH(output.data(),gpu_output[mode],capacity*4096+offset*2),"read output");
        guard(workspace,0,offset);guard(workspace,offset+work.bytes,work.bytes+offset*2);
        guard(output,0,offset);guard(output,offset+tokens*4096,capacity*4096+offset*2);
        const auto* w=workspace.data()+offset;
        exact(w,expected_quant.data(),tokens*2048,"batch input FP8");
        const auto sf_offset=tokens==1?m1.sf1:work.quant_sf;
        const auto sf_stride=tokens==1?64:capacity;
        for(unsigned t=0;t<tokens;++t)for(unsigned p=0;p<4;++p){
          std::uint32_t packed=0;
          for(unsigned g=0;g<4;++g){std::uint32_t bits;std::memcpy(&bits,expected_sf.data()+(t*16+p*4+g)*4,4);
            need((bits&0x807fffffU)==0 && (bits>>23U)<255,"reference scale not positive power of two");
            packed|=(bits>>23U)<<(g*8);}
          exact(w+sf_offset+(p*sf_stride+t)*4,reinterpret_cast<const std::byte*>(&packed),4,"batch input UE8M0");
        }
        const auto gate=tokens==1?m1.gate_up:work.gate_up;
        const auto a2=tokens==1?m1.a2:work.a2,sf2=tokens==1?m1.sf2:work.sf2;
        const unsigned padded=(tokens+63)/64*64;
        exact(w+gate,expected_gate.data(),tokens*3072,"last Expert gate/up");
        exact(w+a2,expected_a2.data(),tokens*768,"last Expert activation FP8");
        for(unsigned row=0;row<tokens;++row)for(unsigned p=0;p<2;++p)
          exact(w+sf2+(p*padded+row)*4,expected_a2sf.data()+(row*2+p)*4,4,"last Expert scale");
        if(tokens==1){for(unsigned o=0;o<8;++o)exact(w+m1.route_rows+o*64*4096,expected_rows.data()+o*4096,4096,"M1 route output");}
        else exact(w+work.route_rows,expected_rows.data(),tokens*32768,"all original token/ordinal route outputs");
        exact(output.data()+offset,expected.data(),tokens*4096,"batch weighted output");++launches;
      }
    }
    unsigned subset_launches{},subset_reductions{};
    if(owner_subsets){
      std::vector<RoutedExpertBindingV1> selected;selected.reserve(bindings.size());
      std::vector<std::uint32_t> ordinals;ordinals.reserve(bindings.size());
      Bytes joined(tokens*32768);
      for(unsigned mode=0;mode<2;++mode){const auto offset=mode?0:pad;
        // Includes empty Owner, balanced ownership, uneven ownership and a
        // sparse token subset (same Expert executes fewer of the batch rows).
        for(unsigned partition:std::array<unsigned,6>{0,255,1,85,15,256}){
          for(unsigned side=0;side<2;++side){
            selected.clear();ordinals.clear();
            for(unsigned i=0;i<bindings.size();++i){
              const bool belongs=partition==256?i%3==0:((partition>>route_ids[i])&1)!=0;
              if(belongs!=static_cast<bool>(side))continue;
              selected.push_back(bindings[i]);ordinals.push_back(i);
            }
            if(selected.empty())continue;
            check(cuMemsetD8Async(gpu_work[mode],0xa5,work.bytes+offset*2,stream),"poison subset workspace");
            check(cuMemsetD8Async(gpu_output[mode],0xa5,capacity*4096+offset*2,stream),"poison subset output");
            RoutedOwnerBatchLaunch request{&node,&domain,selected.data(),ordinals.data(),selected.size(),tokens,
              input_ptrs[0],input_ptrs[1],reinterpret_cast<void*>(gpu_work[mode]+offset),work.bytes,stream};
            RoutedOwnerRows rows{};
            const auto status=launch_routed_owner_batch(instance,request,rows);
            check(cuStreamSynchronize(stream),"drain batch Owner");need(status==KernelStatusV1::success,"batch Owner launch failed");
            const auto base=reinterpret_cast<std::uintptr_t>(rows.data);
            need(rows.count==selected.size() && rows.row_bytes==4096 && rows.row_stride_bytes==4096 &&
              base==gpu_work[mode]+offset+work.route_rows,"batch Owner compact row footprint differs");
            check(cuMemcpyDtoH(workspace.data(),gpu_work[mode],work.bytes+offset*2),"read Owner intermediate workspace");
            check(cuMemcpyDtoH(output.data(),gpu_output[mode],capacity*4096+offset*2),"read Owner untouched output");
            guard(workspace,0,offset);guard(workspace,offset+work.bytes,work.bytes+offset*2);
            guard(output,0,capacity*4096+offset*2);
            const auto* w=workspace.data()+offset;
            exact(w+work.quant,expected_quant.data(),tokens*2048,"Owner batch input FP8");
            for(unsigned t=0;t<tokens;++t)for(unsigned p=0;p<4;++p){
              std::uint32_t packed{};
              for(unsigned g=0;g<4;++g){std::uint32_t bits{};std::memcpy(&bits,expected_sf.data()+(t*16+p*4+g)*4,4);packed|=(bits>>23U)<<(g*8);}
              exact(w+work.quant_sf+(p*capacity+t)*4,reinterpret_cast<const std::byte*>(&packed),4,"Owner batch UE8M0");
            }
            for(std::size_t i=0;i<selected.size();++i){
              exact(w+work.route_rows+i*4096,expected_rows.data()+ordinals[i]*4096,4096,"Owner batch route output");
              std::memcpy(joined.data()+ordinals[i]*4096,w+work.route_rows+i*4096,4096);
            }
            ++subset_launches;
          }
          // The subset workspace is retired; its prefix safely stages the
          // gathered rows without any additional device allocation.
          check(cuMemcpyHtoD(gpu_work[mode]+offset,joined.data(),joined.size()),"upload joined batch rows");
          const auto status=reduce_routed_owner_rows(instance,reinterpret_cast<void*>(gpu_work[mode]+offset),joined.size(),
            input_ptrs[2],tokens*32,reinterpret_cast<void*>(gpu_output[mode]+offset),tokens*4096,stream,tokens);
          check(cuStreamSynchronize(stream),"drain joined batch reduce");need(status==KernelStatusV1::success,"batch reduce failed");
          check(cuMemcpyDtoH(output.data(),gpu_output[mode],capacity*4096+offset*2),"read joined batch output");
          guard(output,0,offset);guard(output,offset+tokens*4096,capacity*4096+offset*2);
          exact(output.data()+offset,expected.data(),tokens*4096,"joined Owner output");++subset_reductions;
        }
      }
    }
    for(unsigned i=0;i<3;++i){Bytes actual(inputs[i].size());check(cuMemcpyDtoH(actual.data(),gpu_inputs[i],actual.size()),"verify full input");need(actual==inputs[i],"input changed");}
    for(unsigned i=0;i<8;++i){Bytes actual(block_bytes);check(cuMemcpyDtoH(actual.data(),gpu_blocks[i],actual.size()),"verify full Block");need(actual==blocks[i],"Block changed");}
    plugin.destroy(instance);activation.context_owner.reset();
    for(auto p:gpu_work)check(cuMemFree(p),"free workspace");
    for(auto p:gpu_output)check(cuMemFree(p),"free output");
    for(auto p:gpu_inputs)check(cuMemFree(p),"free input");
    for(auto p:gpu_blocks)check(cuMemFree(p),"free Block");
    check(cuStreamDestroy(stream),"destroy stream");CUcontext popped{};check(cuCtxPopCurrent(&popped),"pop context");need(popped==context,"context differs");
    finished=true;owner.reset();
    std::cout<<"{\"tokens\":"<<tokens<<",\"capacity\":1024,\"launches\":"<<launches<<",\"bit_exact\":true,"
      "\"workspace_bytes\":"<<work.bytes<<",\"unique_experts\":8,\"grouped_gemms_per_forward\":16,"
      "\"guards_and_exact_allocations\":true,\"inactive_tail_unchanged\":true,\"readonly_unchanged\":true,"
      "\"full_model_passed\":false";
    if(owner_subsets)std::cout<<",\"owner_subset_launches\":"<<subset_launches<<",\"owner_reductions\":"<<subset_reductions
      <<",\"owner_route_rows_bit_exact\":true,\"owner_input_quant_bit_exact\":true";
    std::cout<<"}\n"<<std::flush;
    need(std::cout.good(),"result output failed");return 0;
  }catch(const std::exception& error){std::cerr<<error.what()<<'\n'<<std::flush;std::_Exit(1);}
}
