#include "../../../experiments/deepseek_v41/nvfp4/probe_support.cuh"
using namespace nvprobe;
int main(){try{
 hardware();verify_native_identity(MIRAGE_NVFP4_IDENTITY_PATH);require(nvfp4_projection_workspace_bytes(0,128,128)==0,"rows0");require(nvfp4_projection_workspace_bytes(513,128,128)==0,"rows513");
 require(nvfp4_project(nullptr,0,{},nullptr,nullptr,0,nullptr)==cudaErrorInvalidValue,"invalid launch");
 int n=128,k=128;Projection p(n,k,std::vector<uint8_t>(n*k/2,0x21),std::vector<uint8_t>(n*k/16,0x38),1.f,.25f);
 require(p.gs>0.f&&p.ws>0.f&&p.gs!=p.ws,"global and input scales must be distinct and positive");
 std::vector<__nv_bfloat16> row(k);float cases[]={0.f,-0.f,.75f,1.75f,3.5f,6.f,.25f,1.25f,2.5f,5.f,-.75f,-1.75f,-3.5f,0.f,0.f,0.f};
 for(int i=0;i<k;++i)row[i]=__float2bfloat16(cases[i%16]);
 Device input(512*k*2),output(512*n*2),workspace(nvfp4_projection_workspace_bytes(512,n,k)),q(k/2),s(nvfp4_scale_bytes(1,k)),err(4);
 input.upload(row.data(),k*2);check(nvfp4_quantize(input.as<__nv_bfloat16>(),1,k,p.dg.as<float>(),q.ptr,s.ptr,err.as<int>(),nullptr));check(cudaDeviceSynchronize());
 auto expected=quant(row,1.f);require(q.read<uint8_t>(k/2)==expected.first,"actual_codes != reference_codes");auto physical=s.read<uint8_t>(s.bytes);for(int g=0;g<k/16;++g)require(physical[nvfp4_scale_offset(0,g,128,k)]==expected.second[g],"block scale code differs");
 auto fixture=read_reference_fixture(MIRAGE_NVFP4_REFERENCE_FIXTURE);Device fi(fixture.input.size()*2),fc(fixture.codes.size()),fs(nvfp4_scale_bytes(1,k)),fe(4);fi.upload(fixture.input.data(),fixture.input.size()*2);check(nvfp4_quantize(fi.as<__nv_bfloat16>(),1,k,p.dg.as<float>(),fc.ptr,fs.ptr,fe.as<int>(),nullptr));check(cudaDeviceSynchronize());require(fc.read<uint8_t>(fixture.codes.size())==fixture.codes,"Python reference fixture code mismatch");auto fphysical=fs.read<uint8_t>(fs.bytes);for(size_t g=0;g<fixture.scales.size();++g)require(fphysical[nvfp4_scale_offset(0,g,128,k)]==fixture.scales[g],"Python reference fixture scale mismatch");
 require(nvfp4_project(input.as<__nv_bfloat16>(),1,p.view(),output.as<__nv_bfloat16>(),workspace.ptr,1,nullptr)==cudaErrorInvalidValue,"undersized scratch");
 std::vector<__nv_bfloat16> baseline;int executed=0;
 for(int m:{1,2,3,4,7,8,16,17,32,64,127,128,129,256,511,512}){
  std::vector<__nv_bfloat16> x(m*k);for(int r=0;r<m;++r)std::copy(row.begin(),row.end(),x.begin()+r*k);input.upload(x.data(),x.size()*2);
  check(nvfp4_project(input.as<__nv_bfloat16>(),m,p.view(),output.as<__nv_bfloat16>(),workspace.ptr,workspace.bytes,nullptr));check(cudaDeviceSynchronize());++executed;
  auto result=output.read<__nv_bfloat16>(m*n);if(m==1){oracle(p,row,result);baseline=result;}
  for(int r=0;r<m;++r)require(std::memcmp(result.data()+r*n,baseline.data(),n*2)==0,"row invariant output differs");
  // A second synchronized launch over identical bytes must be identical; this
  // catches stale error flags, scratch reuse and uninitialized epilogues.
  check(nvfp4_project(input.as<__nv_bfloat16>(),m,p.view(),output.as<__nv_bfloat16>(),workspace.ptr,workspace.bytes,nullptr));check(cudaDeviceSynchronize());
  auto repeated=output.read<__nv_bfloat16>(m*n);require(std::memcmp(repeated.data(), result.data(), repeated.size()*sizeof(__nv_bfloat16))==0,"repeated native launch differs");
 }
 float other=.3f;require(p.gs!=other,"gate/up scales must differ");p.dg.upload(&other,4);p.gs=other;input.upload(row.data(),k*2);check(nvfp4_project(input.as<__nv_bfloat16>(),1,p.view(),output.as<__nv_bfloat16>(),workspace.ptr,workspace.bytes,nullptr));check(cudaDeviceSynchronize());oracle(p,row,output.read<__nv_bfloat16>(n));++executed;
 for(float bad:{NAN,INFINITY,-INFINITY}){row[0]=__float2bfloat16(bad);input.upload(row.data(),k*2);check(nvfp4_project(input.as<__nv_bfloat16>(),1,p.view(),output.as<__nv_bfloat16>(),workspace.ptr,workspace.bytes,nullptr));check(cudaDeviceSynchronize());require(!std::isfinite(__bfloat162float(output.read<__nv_bfloat16>(1)[0])),"nonfinite must poison before publication");}
 float bad_scale=NAN;p.dg.upload(&bad_scale,4);input.upload(std::vector<__nv_bfloat16>(k).data(),k*2);check(nvfp4_project(input.as<__nv_bfloat16>(),1,p.view(),output.as<__nv_bfloat16>(),workspace.ptr,workspace.bytes,nullptr));check(cudaDeviceSynchronize());require(!std::isfinite(__bfloat162float(output.read<__nv_bfloat16>(1)[0])),"nonfinite global scale must poison before publication");
 require(executed>0,"executed native launch count must be positive");
 std::cout<<"{\"schema_version\":1,\"skipped\":false,\"executed_kernel_count\":"<<executed<<",\"quant_codes_exact\":true,\"row_invariant\":true,\"fp64_oracle\":true}\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
