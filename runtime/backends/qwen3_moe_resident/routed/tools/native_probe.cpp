// Pure Driver replay through the real RoutedExpertKernelPluginV1. The stdin
// contract is emitted only by replay_input.py after complete source admission.
// This is one bounded eight-Expert operation, not a full model/throughput claim.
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
void need(bool yes,const char* text){if(!yes)throw std::runtime_error(text);}
void check(CUresult s,const char* text){if(s!=CUDA_SUCCESS)throw std::runtime_error(std::string(text)+" CUDA="+std::to_string(s));}
Bytes read(std::size_t n){
  Bytes v(n);std::cin.read(reinterpret_cast<char*>(v.data()),static_cast<std::streamsize>(n));
  need(std::cin.good(),"short native probe input");return v;
}
void exact(const std::byte* actual,const std::byte* expected,std::size_t count,const char* label){
  for(std::size_t i=0;i<count;++i)if(actual[i]!=expected[i])
    throw std::runtime_error(std::string(label)+" first byte="+std::to_string(i)+
      " actual="+std::to_string(std::to_integer<unsigned>(actual[i]))+
      " expected="+std::to_string(std::to_integer<unsigned>(expected[i])));
}
void guard(const Bytes& bytes,std::size_t begin,std::size_t end){
  need(std::all_of(bytes.begin()+begin,bytes.begin()+end,[](auto b){return b==std::byte{0xa5};}),"writable guard changed");
}
}
int main(int argc,char** argv){
  try{
    need(argc==1 || (argc==2 && (std::strcmp(argv[1],"--indirect-decode")==0 ||
                               std::strcmp(argv[1],"--owner-subsets")==0)),
         "usage: mirage_qwen3_routed_native_probe [--indirect-decode|--owner-subsets] < admitted-input.raw");
    const bool indirect=argc==2;
    const bool owner_subsets=indirect && std::strcmp(argv[1],"--owner-subsets")==0;
#ifndef MIRAGE_QWEN3_INDIRECT_DECODE
    need(!indirect,"--indirect-decode requires the MIRAGE_QWEN3_INDIRECT_DECODE candidate build");
#endif
    need(std::endian::native==std::endian::little,"probe requires little endian");
    constexpr std::size_t block_bytes=4759552,pad=256;
    constexpr routed_embedded::Workspace layout(64);
    need(routed_workspace_bytes()==layout.bytes,"probe/Plugin actual workspace differs");
    const std::size_t capacity=indirect?1024:1;
    const std::size_t workspace_bytes=indirect?45920256:layout.bytes;
    const auto output_bytes=capacity*4096;
    if(indirect)need(routed_batch_workspace_bytes()==workspace_bytes,"candidate changed the existing C1024 workspace contract");
#ifdef MIRAGE_QWEN3_INDIRECT_DECODE
    constexpr routed_embedded::IndirectWorkspace grouped;
    static_assert(grouped.rows==512 && grouped.local_rows==64 && grouped.a1==0 && grouped.sf1==1048576 &&
                  grouped.indices==1056768 && grouped.gate_up==1058816 && grouped.a2==2631680 &&
                  grouped.sf2==3024896 && grouped.route_rows==3028992 && grouped.bytes==5126144);
    static_assert(grouped.bytes<=45920256);
#endif
    std::array<Bytes,3> inputs{read(4096),read(32),read(32)};
    std::array<Bytes,8> blocks;
    for(auto& b:blocks)b=read(block_bytes);
    const auto expected_input=read(2048), expected_input_sf=read(64), expected_gate=read(24576);
    const auto expected_a2=read(6144),expected_a2sf=read(64),expected_rows=read(32768),expected=read(4096);
    need(std::cin.peek()==std::char_traits<char>::eof(),"trailing native probe input");
    constexpr std::array<std::int32_t,8> route_ids{7,0,5,2,6,1,4,3};
    need(std::memcmp(route_ids.data(),inputs[1].data(),32)==0,"probe requires eight original nonmonotonic routes");
    std::array<std::uint32_t,4> expected_sf{};
    for(unsigned g=0;g<16;++g){
      std::uint32_t bits;std::memcpy(&bits,expected_input_sf.data()+g*4,4);
      need((bits&0x807fffffU)==0 && ((bits>>23U)&255U)!=255U,"reference input scale is not finite positive power-of-two");
      expected_sf[g/4]|=((bits>>23U)&255U)<<(8*(g%4));
    }
    TensorViewDescriptor views[]{
      {"w13_weight",0,3145728,ScalarType::fp8_e4m3,2,{1536,2048},{2048,1}},
      {"w13_weight_scale_inv",3145728,24576,ScalarType::int32,2,{1536,4},{1,1536}},
      {"w2_weight",3170304,1572864,ScalarType::fp8_e4m3,2,{2048,768},{768,1}},
      {"w2_weight_scale_inv",4743168,16384,ScalarType::int32,2,{2048,2},{1,2048}}};
    PackageKernelDescriptor package{"qwen3_moe.fp8_routed_expert.v1","sm_121","qwen3_moe.fp8_e4m3.ue8m0.v1",
      block_bytes,workspace_bytes/capacity,views,4,4096,capacity};
    RuntimeTensorDescriptorV1 input_desc[]{
      {"hidden",capacity*4096,ScalarType::bf16,2,{static_cast<std::int64_t>(capacity),2048},{2048,1}},
      {"ids",capacity*32,ScalarType::int32,2,{static_cast<std::int64_t>(capacity),8},{8,1}},
      {"weights",capacity*32,ScalarType::fp32,2,{static_cast<std::int64_t>(capacity),8},{8,1}}};
    RuntimeTensorDescriptorV1 output_desc{"out",output_bytes,ScalarType::bf16,2,{static_cast<std::int64_t>(capacity),2048},{2048,1}};
    ResidentNodeDescriptorV1 node{"bounded.routed","qwen3_moe.fp8_routed_expert.v1","sm_121",
      workspace_bytes,256,input_desc,3,&output_desc,1,nullptr,0,nullptr,0};
    RoutedDomainDescriptorV1 domain{0,0,128,8};
    const auto& plugin=routed_plugin();
    need(plugin.validate_package(&package,nullptr),"native Package descriptor rejected");
    check(cuInit(0),"cuInit");CUdevice device{};CUcontext context{};
    check(cuDeviceGet(&device,0),"device");check(cuDevicePrimaryCtxRetain(&context,device),"retain context");
    bool finished=false;
    auto owner=std::shared_ptr<const void>(context,[&](const void*) noexcept {
      // Failed CUDA work quarantines the process below; never release a context
      // while unwinding before the actual failure has drained/been reported.
      if(finished && cuDevicePrimaryCtxRelease(device)!=CUDA_SUCCESS)std::_Exit(1);
    });
    check(cuCtxPushCurrent(context),"push context");
    std::array<CUdeviceptr,3> gpu_inputs{};
    std::array<CUdeviceptr,8> gpu_blocks{};
    for(unsigned i=0;i<3;++i){
      // The byte protocol still contains one real token. Inactive C1024 rows
      // are private probe poison, never additional Oracle/model inputs.
      inputs[i].resize(input_desc[i].bytes,std::byte{0xa5});
      check(cuMemAlloc(&gpu_inputs[i],inputs[i].size()),"exact input allocation");
      check(cuMemcpyHtoD(gpu_inputs[i],inputs[i].data(),inputs[i].size()),"upload input");
    }
    for(unsigned i=0;i<8;++i){
      check(cuMemAlloc(&gpu_blocks[i],block_bytes),"exact Block allocation");
      need(gpu_blocks[i]%4096==0,"native probe allocator did not provide exact 4096-aligned Block");
      check(cuMemcpyHtoD(gpu_blocks[i],blocks[i].data(),block_bytes),"upload finalized Block");
    }
    check(cuCtxSynchronize(),"finish initial uploads");
    CUstream stream{};check(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING),"create stream");
    std::array<CUdeviceptr,2> gpu_work{},gpu_output{};
    for(unsigned mode=0;mode<2;++mode){
      const auto padding=mode==0?2*pad:0;
      check(cuMemAlloc(&gpu_work[mode],workspace_bytes+padding),"exact/guarded workspace allocation");
      check(cuMemAlloc(&gpu_output[mode],output_bytes+padding),"exact/guarded output allocation");
    }
    RoutedActivationInput activation{context,owner};
    const char* reason{};
    void* instance=plugin.create(&activation,&package,&reason);
    if(!instance)throw std::runtime_error(std::string("routed create: ")+(reason?reason:"no reason"));
    need(plugin.validate_node(instance,&node,&domain,nullptr),"routed node rejected");
    std::array<RoutedExpertBindingV1,8> bindings;
    for(unsigned i=0;i<8;++i)bindings[i]={0,static_cast<std::uint32_t>(route_ids[i]),
      static_cast<std::size_t>(route_ids[i]),5+i,reinterpret_cast<void*>(gpu_blocks[route_ids[i]]),block_bytes};
    const void* input_ptrs[]{reinterpret_cast<void*>(gpu_inputs[0]),reinterpret_cast<void*>(gpu_inputs[1]),
                            reinterpret_cast<void*>(gpu_inputs[2])};
    Bytes workspace(workspace_bytes+2*pad),output(output_bytes+2*pad);
    std::size_t launches=0,owner_launches=0,owner_reductions=0;
    for(unsigned mode=0;mode<2;++mode){
      const auto offset=mode==0?pad:0;
      for(unsigned repeat=0;repeat<5;++repeat){
        check(cuMemsetD8Async(gpu_work[mode],0xa5,workspace_bytes+offset*2,stream),"poison workspace");
        check(cuMemsetD8Async(gpu_output[mode],0xa5,output_bytes+offset*2,stream),"poison output");
        void* output_ptrs[]{reinterpret_cast<void*>(gpu_output[mode]+offset)};
        RoutedExpertLaunchV1 request{&node,&domain,bindings.data(),8,input_ptrs,output_ptrs,nullptr,nullptr,
          reinterpret_cast<void*>(gpu_work[mode]+offset),workspace_bytes,1,mode+1,repeat,stream};
        const auto status=plugin.launch(instance,&request);
        check(cuStreamSynchronize(stream),"complete original eight grouped Experts");
        need(status==0,"Plugin enqueue did not succeed");
        check(cuMemcpyDtoH(workspace.data(),gpu_work[mode],workspace_bytes+offset*2),"read workspace");
        check(cuMemcpyDtoH(output.data(),gpu_output[mode],output_bytes+offset*2),"read output");
        guard(workspace,0,offset);guard(workspace,offset+workspace_bytes,workspace_bytes+offset*2);
        guard(output,0,offset);guard(output,offset+4096,output_bytes+offset*2);
        const auto* w=workspace.data()+offset;
#ifdef MIRAGE_QWEN3_INDIRECT_DECODE
        if(indirect){
          // Only these eight rows have independent numerical Oracle values.
          // Padding is checked as the fixed helper/index contract, not as an
          // invented reference for undefined padded GEMM output rows.
          for(unsigned ordinal=0;ordinal<8;++ordinal){
            const auto row=ordinal*grouped.local_rows;
            const auto label=std::string("indirect ordinal=")+std::to_string(ordinal);
            exact(w+grouped.a1+row*2048,expected_input.data(),2048,(label+" input FP8").c_str());
            exact(w+grouped.gate_up+row*3072,expected_gate.data()+ordinal*3072,3072,(label+" gate/up").c_str());
            exact(w+grouped.a2+row*768,expected_a2.data()+ordinal*768,768,(label+" activation FP8").c_str());
            for(unsigned pack=0;pack<2;++pack)
              exact(w+grouped.sf2+(pack*grouped.rows+row)*4,expected_a2sf.data()+ordinal*8+pack*4,4,
                    (label+" activation UE8M0 scale").c_str());
            exact(w+grouped.route_rows+row*4096,expected_rows.data()+ordinal*4096,4096,(label+" unweighted output").c_str());
          }
          for(unsigned row=0;row<grouped.rows;++row){
            const bool valid=row%grouped.local_rows==0;
            std::int32_t index{};std::memcpy(&index,w+grouped.indices+row*4,4);
            need(index==(valid?static_cast<std::int32_t>(row/grouped.local_rows):-1),
                 "indirect valid/padded grouped index differs");
            for(unsigned pack=0;pack<4;++pack){
              const std::uint32_t wanted=valid?expected_sf[pack]:0;
              exact(w+grouped.sf1+(pack*grouped.rows+row)*4,reinterpret_cast<const std::byte*>(&wanted),4,
                    "indirect complete input UE8M0 footprint");
            }
            if(!valid)for(unsigned pack=0;pack<2;++pack){
              const std::uint32_t zero=0;
              exact(w+grouped.sf2+(pack*grouped.rows+row)*4,reinterpret_cast<const std::byte*>(&zero),4,
                    "indirect padded activation scale");
            }
          }
        }else
#endif
        {
        exact(w+layout.a1,expected_input.data(),2048,"input FP8");
        for(unsigned pack=0;pack<4;++pack){
          exact(w+layout.sf1+pack*layout.rows*4,reinterpret_cast<const std::byte*>(&expected_sf[pack]),4,"input UE8M0 scale");
          for(unsigned row=1;row<layout.rows;++row){
            std::uint32_t actual;std::memcpy(&actual,w+layout.sf1+(pack*layout.rows+row)*4,4);
            need(actual==0,"complete padded input scale changed");
          }
        }
        // Gate/up and A2 are deliberately reused. Check their retained final
        // ordinal, plus every route's unweighted output and final reduction.
        exact(w+layout.gate_up,expected_gate.data()+7*3072,3072,"last ordinal gate/up");
        exact(w+layout.a2,expected_a2.data()+7*768,768,"last ordinal activation FP8");
        for(unsigned pack=0;pack<2;++pack)
          exact(w+layout.sf2+pack*layout.rows*4,expected_a2sf.data()+7*8+pack*4,4,"last ordinal UE8M0 scale");
        for(unsigned route=0;route<8;++route)
          exact(w+layout.route_rows+route*layout.rows*4096,expected_rows.data()+route*4096,4096,"original ordinal route output");
        }
        exact(output.data()+offset,expected.data(),4096,"weighted BF16 output");
        ++launches;
      }
    }
    if(owner_subsets){
#ifdef MIRAGE_QWEN3_INDIRECT_DECODE
      // Partition the same frozen eight real Experts. Includes empty/full,
      // every subset size, and noncontiguous original ordinals. GPU work uses
      // the exact finalized Blocks above, not generated synthetic weights.
      constexpr std::array<unsigned,12> masks{0,1,3,7,15,31,63,127,255,0x55,0x81,0x3c};
      std::array<std::byte,32768> joined{};
      for(unsigned mode=0;mode<2;++mode){
        const auto offset=mode==0?pad:0;
        for(const auto mask:masks){
          joined.fill(std::byte{0xa5});
          for(const auto selection:{mask,mask^255U}){
            if(!selection)continue; // An empty Owner receives no execute RPC.
            std::array<RoutedExpertBindingV1,8> selected{};
            std::array<unsigned,8> original{};
            std::array<std::int32_t,8> local_ids{};
            std::array<float,8> validation_weights{};validation_weights.fill(1.0F);
            unsigned count=0;
            for(unsigned i=0;i<8;++i)if(selection&(1U<<i)){
              selected[count]=bindings[i];original[count]=i;local_ids[count]=route_ids[i];++count;
            }
            check(cuMemcpyHtoD(gpu_inputs[1],local_ids.data(),32),"upload Owner-local IDs");
            check(cuMemcpyHtoD(gpu_inputs[2],validation_weights.data(),32),"upload Owner validation weights");
            check(cuMemsetD8Async(gpu_work[mode],0xa5,workspace_bytes+offset*2,stream),"poison Owner workspace");
            check(cuMemsetD8Async(gpu_output[mode],0xa5,output_bytes+offset*2,stream),"poison unused Owner output");
            RoutedOwnerRows rows;
            const RoutedOwnerSubsetLaunch request{&node,&domain,selected.data(),count,
                input_ptrs[0],input_ptrs[1],input_ptrs[2],reinterpret_cast<void*>(gpu_work[mode]+offset),
                workspace_bytes,stream};
            const auto status=launch_routed_owner_subset(instance,request,rows);
            check(cuStreamSynchronize(stream),"drain Owner subset");
            need(status==KernelStatusV1::success && rows.count==count && rows.row_bytes==4096 &&
                 rows.row_stride_bytes==64*4096 && reinterpret_cast<std::uintptr_t>(rows.data)==
                 gpu_work[mode]+offset+grouped.route_rows,"Owner returned a different row layout");
            check(cuMemcpyDtoH(workspace.data(),gpu_work[mode],workspace_bytes+offset*2),"read Owner intermediates");
            check(cuMemcpyDtoH(output.data(),gpu_output[mode],output_bytes+offset*2),"read untouched Owner output");
            guard(workspace,0,offset);guard(workspace,offset+workspace_bytes,workspace_bytes+offset*2);
            guard(output,0,output_bytes+offset*2);
            const auto* w=workspace.data()+offset;
            for(unsigned i=0;i<count;++i){
              const auto row=i*64,reference=original[i];
              exact(w+grouped.a1+row*2048,expected_input.data(),2048,"Owner input FP8");
              exact(w+grouped.gate_up+row*3072,expected_gate.data()+reference*3072,3072,"Owner gate/up BF16");
              exact(w+grouped.a2+row*768,expected_a2.data()+reference*768,768,"Owner activation FP8");
              for(unsigned pack=0;pack<4;++pack)
                exact(w+grouped.sf1+(pack*512+row)*4,reinterpret_cast<const std::byte*>(&expected_sf[pack]),4,
                      "Owner input scale physical512 stride");
              for(unsigned pack=0;pack<2;++pack)
                exact(w+grouped.sf2+(pack*512+row)*4,expected_a2sf.data()+reference*8+pack*4,4,
                      "Owner activation scale physical512 stride");
              exact(w+grouped.route_rows+row*4096,expected_rows.data()+reference*4096,4096,"Owner unweighted output");
              std::memcpy(joined.data()+reference*4096,w+grouped.route_rows+row*4096,4096);
            }
            // Complete input/activation scale footprints, including inactive
            // group slots. Shrinking GEMM M must not shrink these TMA pitches.
            for(unsigned row=0;row<512;++row){
              const bool active=row<count*64 && row%64==0;
              for(unsigned pack=0;pack<4;++pack){
                const auto wanted=active?expected_sf[pack]:0;
                exact(w+grouped.sf1+(pack*512+row)*4,reinterpret_cast<const std::byte*>(&wanted),4,"Owner padded input scale");
              }
              if(!active)for(unsigned pack=0;pack<2;++pack){
                const std::uint32_t zero=0;
                exact(w+grouped.sf2+(pack*512+row)*4,reinterpret_cast<const std::byte*>(&zero),4,"Owner padded activation scale");
              }
            }
            ++owner_launches;
          }
          exact(joined.data(),expected_rows.data(),joined.size(),"all Owner rows restored to original ordinal");
          // Reuse a retired scratch allocation as a compact eight-row upload;
          // it is disjoint from weights/output. No new CUDA allocation.
          check(cuMemcpyHtoD(gpu_work[mode]+offset,joined.data(),joined.size()),"upload original-order Owner rows");
          check(cuMemcpyHtoD(gpu_inputs[2],inputs[2].data(),32),"restore real Target weights");
          const auto status=reduce_routed_owner_rows(instance,reinterpret_cast<void*>(gpu_work[mode]+offset),
              joined.size(),input_ptrs[2],32,reinterpret_cast<void*>(gpu_output[mode]+offset),4096,stream);
          check(cuStreamSynchronize(stream),"drain original-order Owner reduction");
          need(status==KernelStatusV1::success,"Owner final reduction enqueue failed");
          check(cuMemcpyDtoH(output.data(),gpu_output[mode],output_bytes+offset*2),"read Owner reduced output");
          guard(output,0,offset);guard(output,offset+4096,output_bytes+offset*2);
          exact(output.data()+offset,expected.data(),4096,"partition-independent final BF16 output");
          ++owner_reductions;
        }
      }
      check(cuMemcpyHtoD(gpu_inputs[1],inputs[1].data(),32),"restore original IDs");
      check(cuMemcpyHtoD(gpu_inputs[2],inputs[2].data(),32),"restore original weights");
#endif
    }
    for(unsigned i=0;i<3;++i){
      Bytes actual(inputs[i].size());check(cuMemcpyDtoH(actual.data(),gpu_inputs[i],actual.size()),"read input integrity");
      need(actual==inputs[i],"input operand changed");
    }
    for(unsigned i=0;i<8;++i){
      Bytes actual(block_bytes);check(cuMemcpyDtoH(actual.data(),gpu_blocks[i],actual.size()),"read Block integrity");
      need(actual==blocks[i],"finalized Block changed");
    }
    plugin.destroy(instance);activation.context_owner.reset();
    for(auto p:gpu_work)check(cuMemFree(p),"free workspace");
    for(auto p:gpu_output)check(cuMemFree(p),"free output");
    for(auto p:gpu_inputs)check(cuMemFree(p),"free input");
    for(auto p:gpu_blocks)check(cuMemFree(p),"free Block");
    check(cuStreamDestroy(stream),"destroy stream");CUcontext popped{};
    check(cuCtxPopCurrent(&popped),"pop context");need(popped==context,"context stack changed");
    finished=true;owner.reset();
    if(indirect){
      std::cout<<"{\"launches\":"<<launches<<",\"tokens\":1,\"capacity\":1024,\"local_rows\":64,\"grouped_rows\":512,"
        "\"workspace_bytes\":"<<workspace_bytes<<",\"indirect_workspace_prefix_bytes\":5126144,"
        "\"route_outputs_checked\":8,\"retained_intermediate_ordinals_checked\":[0,1,2,3,4,5,6,7],"
        "\"bit_exact\":true,\"readonly_unchanged\":true,\"guards_and_exact_allocations\":true,"
        "\"inactive_output_tail_unchanged\":true,\"grouped_indices_checked\":true,"
        "\"expected_grouped_gemm_launches_per_request\":2,\"gpu_launch_count_observed\":false,"
        "\"model_numeric_gate_passed\":false";
      if(owner_subsets)std::cout<<",\"owner_subset_launches\":"<<owner_launches
        <<",\"owner_partition_reductions\":"<<owner_reductions
        <<",\"owner_intermediates_bit_exact\":true,\"owner_tma_physical_rows\":512";
      std::cout<<"}\n";
    }else std::cout<<"{\"launches\":"<<launches<<",\"local_rows\":64,\"workspace_bytes\":"<<layout.bytes
      <<",\"route_outputs_checked\":8,\"retained_intermediate_ordinals_checked\":[7],"
        "\"bit_exact\":true,\"readonly_unchanged\":true,\"guards_and_exact_allocations\":true,"
        "\"grouped_gemm_launches_per_request\":16,\"model_numeric_gate_passed\":false}\n";
    std::cout.flush();need(std::cout.good(),"native result write failed");return 0;
  }catch(const std::exception& error){std::cerr<<error.what()<<'\n'<<std::flush;std::_Exit(1);}
}
