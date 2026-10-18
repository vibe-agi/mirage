#include "../../../experiments/deepseek_v41/nvfp4/probe_support.cuh"
using namespace nvprobe;

namespace {
size_t aligned256(size_t n) { return (n + 255) & ~size_t(255); }
void paired_gathered_projection_tests() {
 constexpr int n=1152,k=5120,input_rows=19;
 Projection gate(n,k,std::vector<uint8_t>(n*k/2,0x21),std::vector<uint8_t>(n*k/16,0x38),1.f,.25f);
 Projection up(n,k,std::vector<uint8_t>(n*k/2,0xb3),std::vector<uint8_t>(n*k/16,0x40),.3f,.75f);
 const size_t reserve=std::max(nvfp4_projection_workspace_bytes(512,2304,5120),
                              nvfp4_projection_workspace_bytes(512,5120,2304));
 std::cout<<"paired_caller_reserve_bytes="<<reserve<<'\n';
 for(int rows=1;rows<=512;++rows) {
  const auto need=nvfp4_projection_gathered_pair_workspace_bytes(rows,n,k);
  if(rows<=16) {require(need==0,"small rows must retain sequential projection");continue;}
  const auto single=nvfp4_projection_workspace_bytes(rows,n,k);
  require(need==aligned256(single)+single,"paired workspace omits selected CUTLASS private workspace");
  require(need<=reserve,"paired workspace exceeds existing full EP2 reserve");
  const int padded=(rows+127)/128*128;
  const size_t subtotal=aligned256(size_t(padded)*k/2)+aligned256(nvfp4_scale_bytes(padded,k))+
                        aligned256(size_t(padded)*n*sizeof(float))+256;
  std::cout<<"paired_workspace rows="<<rows<<" single="<<single<<" private="<<(single-subtotal)
           <<" pair="<<need<<" reserve="<<reserve<<'\n';
 }
 require(nvfp4_projection_gathered_pair_workspace_bytes(513,n,k)==0,"paired rows513");
 require(nvfp4_projection_gathered_pair_workspace_bytes(17,128,k)==0,"unsupported paired N");
 require(nvfp4_projection_gathered_pair_workspace_bytes(17,n,128)==0,"unsupported paired K");
 Device input(input_rows*k*2),indices(512*sizeof(int)),seq0(nvfp4_projection_workspace_bytes(512,n,k)),
        seq1(seq0.bytes),pair(nvfp4_projection_gathered_pair_workspace_bytes(512,n,k)+256),
        out0(512*n*2),out1(512*n*2),ref0(512*n*2),ref1(512*n*2);
 std::vector<__nv_bfloat16> x(input_rows*k);
 const float values[]={0.f,-0.f,.75f,1.75f,3.5f,6.f,.25f,1.25f,2.5f,5.f,-.75f,-1.75f,-3.5f,
                       .5625f,.9375f,1.0625f};
 const float magnitude[]={1.f,448.f,1.e-8f,1.e8f};
 for(size_t i=0;i<x.size();++i)x[i]=__float2bfloat16(values[i%16]*magnitude[((i/16)+(i/k))%4]);
 input.upload(x.data(),x.size()*2);
 std::vector<int> gather(512);for(int i=0;i<512;++i)gather[i]=(input_rows-1-i%input_rows);
 indices.upload(gather.data(),indices.bytes);
 auto launch=[&](int rows,Nvfp4ProjectionView a,Nvfp4ProjectionView b,void* work,size_t bytes) {
  return nvfp4_project_gathered_pair(input.as<__nv_bfloat16>(),input_rows,indices.as<int>(),rows,
                                   a,out0.as<__nv_bfloat16>(),b,out1.as<__nv_bfloat16>(),work,bytes,nullptr);
 };
 // Rejection must precede both clears and all kernel enqueues. A full poisoned
 // allocation remains unchanged, including when only the second view is bad.
 check(cudaMemset(pair.ptr,0xa5,pair.bytes));
 const auto poisoned=pair.read<uint8_t>(pair.bytes);
 auto rejected=[&](cudaError_t e) {require(e!=cudaSuccess,"invalid paired descriptor accepted");
  check(cudaDeviceSynchronize());require(pair.read<uint8_t>(pair.bytes)==poisoned,"rejected pair enqueued scratch writes");};
 auto bad=up.view();bad.input_scale=nullptr;
 rejected(launch(17,gate.view(),bad,pair.ptr,pair.bytes));
 bad=up.view();bad.weight=nullptr;rejected(launch(17,gate.view(),bad,pair.ptr,pair.bytes));
 bad=up.view();bad.block_scale=nullptr;rejected(launch(17,gate.view(),bad,pair.ptr,pair.bytes));
 bad=up.view();bad.weight_scale_2=nullptr;rejected(launch(17,gate.view(),bad,pair.ptr,pair.bytes));
 bad=up.view();bad.k=128;rejected(launch(17,gate.view(),bad,pair.ptr,pair.bytes));
 for(int rows=1;rows<=16;++rows)rejected(launch(rows,gate.view(),up.view(),pair.ptr,pair.bytes));
 rejected(launch(513,gate.view(),up.view(),pair.ptr,pair.bytes));
 bad=up.view();bad.n=128;rejected(launch(17,gate.view(),bad,pair.ptr,pair.bytes));
 bad=up.view();bad.weight=static_cast<uint8_t*>(up.dw.ptr)+8;
 rejected(launch(17,gate.view(),bad,pair.ptr,pair.bytes));
 rejected(launch(17,gate.view(),up.view(),static_cast<uint8_t*>(pair.ptr)+1,pair.bytes-1));
 rejected(launch(17,gate.view(),up.view(),nullptr,pair.bytes));
 const size_t need17=nvfp4_projection_gathered_pair_workspace_bytes(17,n,k);
 rejected(launch(17,gate.view(),up.view(),pair.ptr,need17-1));
 rejected(nvfp4_project_gathered_pair(nullptr,input_rows,indices.as<int>(),17,gate.view(),out0.as<__nv_bfloat16>(),
                                    up.view(),out1.as<__nv_bfloat16>(),pair.ptr,pair.bytes,nullptr));
 rejected(nvfp4_project_gathered_pair(input.as<__nv_bfloat16>(),0,indices.as<int>(),17,gate.view(),out0.as<__nv_bfloat16>(),
                                    up.view(),out1.as<__nv_bfloat16>(),pair.ptr,pair.bytes,nullptr));
 rejected(nvfp4_project_gathered_pair(input.as<__nv_bfloat16>(),input_rows,nullptr,17,gate.view(),out0.as<__nv_bfloat16>(),
                                    up.view(),out1.as<__nv_bfloat16>(),pair.ptr,pair.bytes,nullptr));
 rejected(nvfp4_project_gathered_pair(input.as<__nv_bfloat16>(),input_rows,indices.as<int>(),17,gate.view(),nullptr,
                                    up.view(),out1.as<__nv_bfloat16>(),pair.ptr,pair.bytes,nullptr));
 auto compare=[&](int rows,bool poison=true) {
  const auto single=nvfp4_projection_workspace_bytes(rows,n,k),need=nvfp4_projection_gathered_pair_workspace_bytes(rows,n,k);
  const int padded=(rows+127)/128*128;
  const size_t scale=aligned256(size_t(padded)*k/2),acc=scale+aligned256(nvfp4_scale_bytes(padded,k));
  const size_t error=acc+aligned256(size_t(padded)*n*sizeof(float));
  check(cudaMemset(seq0.ptr,0xa5,seq0.bytes));check(cudaMemset(seq1.ptr,0xa5,seq1.bytes));
  if(poison)check(cudaMemset(pair.ptr,0xa5,pair.bytes));
  check(nvfp4_project_gathered(input.as<__nv_bfloat16>(),input_rows,indices.as<int>(),rows,gate.view(),
                              ref0.as<__nv_bfloat16>(),seq0.ptr,single,nullptr));
  check(nvfp4_project_gathered(input.as<__nv_bfloat16>(),input_rows,indices.as<int>(),rows,up.view(),
                              ref1.as<__nv_bfloat16>(),seq1.ptr,single,nullptr));
  check(launch(rows,gate.view(),up.view(),pair.ptr,need));check(cudaDeviceSynchronize());
  require(out0.read<uint16_t>(rows*n)==ref0.read<uint16_t>(rows*n),"paired W1 BF16 differs");
  require(out1.read<uint16_t>(rows*n)==ref1.read<uint16_t>(rows*n),"paired W3 BF16 differs");
  auto actual=pair.read<uint8_t>(pair.bytes),a=seq0.read<uint8_t>(error+4),b=seq1.read<uint8_t>(error+4);
  require(std::equal(a.begin(),a.end(),actual.begin()),"paired W1 codes/scales/padding/accumulator/error differ");
  require(std::equal(b.begin(),b.end(),actual.begin()+aligned256(single)),"paired W3 codes/scales/padding/accumulator/error differ");
  require(std::all_of(actual.begin()+need,actual.end(),[](uint8_t v){return v==0xa5;}),"paired scratch exceeded exact-fit bound");
 };
 for(int rows:{17,31,32,127,128,129,255,256,257,383,384,385,511,512})compare(rows);
 for(int invalid:{-1,input_rows}){gather[0]=invalid;indices.upload(gather.data(),indices.bytes);compare(17);}
 gather[0]=18;indices.upload(gather.data(),indices.bytes);
 for(float value:{NAN,INFINITY,-INFINITY}){x[18*k]=__float2bfloat16(value);input.upload(x.data(),x.size()*2);compare(17);}
 x[18*k]=__float2bfloat16(0.f);input.upload(x.data(),x.size()*2);
 for(float invalid:{NAN,INFINITY,0.f,-1.f}) {
  gate.dg.upload(&invalid,4);compare(17);gate.dg.upload(&gate.gs,4);
  up.dg.upload(&invalid,4);compare(17);up.dg.upload(&up.gs,4);
  gate.dws.upload(&invalid,4);compare(17);gate.dws.upload(&gate.ws,4);
  up.dws.upload(&invalid,4);compare(17);up.dws.upload(&up.ws,4);
 }
 // A failed input/scale must leave no sticky per-view error in the next call.
 compare(17,false);
 std::fill(x.begin(),x.end(),__float2bfloat16(0.f));input.upload(x.data(),x.size()*2);compare(17,false);
 std::fill(x.begin(),x.end(),__float2bfloat16(-0.f));input.upload(x.data(),x.size()*2);compare(17);
 std::cout<<"paired_gathered_identity=true paired_workspace_canary=true paired_independent_errors=true\n";
}
}

int main(){try{
 hardware();paired_gathered_projection_tests();verify_native_identity(MIRAGE_NVFP4_IDENTITY_PATH);require(nvfp4_projection_workspace_bytes(0,128,128)==0,"rows0");require(nvfp4_projection_workspace_bytes(513,128,128)==0,"rows513");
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
