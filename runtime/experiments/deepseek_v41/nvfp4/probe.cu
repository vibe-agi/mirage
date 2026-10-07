#include "probe_support.cuh"
#include <filesystem>
#include <memory>
using namespace nvprobe;
__global__ void swiglu(const __nv_bfloat16* gate,const __nv_bfloat16* up,__nv_bfloat16* out,int count){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count){float g=fminf(__bfloat162float(gate[i]),10.f);out[i]=__float2bfloat16_rn((g/(1.f+expf(-g)))*fminf(fmaxf(__bfloat162float(up[i]),-10.f),10.f));}}
int main(int argc,char** argv){try{
 require(argc==6,"usage: probe SAMPLE_DIR FRESH_OUTPUT_DIR LAYER ACTIVATION_BF16_FILE PYTHON_REFERENCE_FIXTURE_DIR");hardware();verify_native_identity(MIRAGE_NVFP4_IDENTITY_PATH);auto identity_bytes=readfile(MIRAGE_NVFP4_IDENTITY_PATH);std::string identity_json(identity_bytes.begin(),identity_bytes.end());std::string root=argv[1],outdir=argv[2],fixture_dir=argv[5];int layer=std::stoi(argv[3]);require(layer==0||layer==10||layer==35,"sample layer");require(std::filesystem::create_directory(outdir),"output directory must be fresh");
 auto inputbytes=readfile(argv[4]);require(inputbytes.size()>=5120*2&&inputbytes.size()%(5120*2)==0,"activation extent");
 std::vector<__nv_bfloat16> row(5120);std::memcpy(row.data(),inputbytes.data(),10240);for(auto v:row)require(std::isfinite(__bfloat162float(v)),"nonfinite captured activation");
 std::unique_ptr<Projection> p[3];const char* names[]={"w1","w3","w2"};
 for(int i=0;i<3;++i){std::string base=root+"/l"+std::to_string(layer)+"-"+names[i]+"-";int n=i==2?5120:2304,k=i==2?2304:5120;p[i]=std::make_unique<Projection>(n,k,readfile(base+"weight.bin"),readfile(base+"weight_scale.bin"),scalar(base+"input_scale.bin"),scalar(base+"weight_scale_2.bin"));}
 auto check_python_fixture=[&](int i,const std::string& name){auto f=read_reference_fixture(fixture_dir+"/"+name+".bin");require(f.input.size()==size_t(p[i]->k),"Python fixture K mismatch");require(std::memcmp(f.input.data(),row.data(),p[i]->k*2)==0,"Python fixture input differs from captured activation");Device fi(f.input.size()*2),fc(f.codes.size()),fs(nvfp4_scale_bytes(1,p[i]->k)),fe(4);fi.upload(f.input.data(),f.input.size()*2);check(nvfp4_quantize(fi.as<__nv_bfloat16>(),1,p[i]->k,p[i]->dg.as<float>(),fc.ptr,fs.ptr,fe.as<int>(),nullptr));check(cudaDeviceSynchronize());require(fc.read<uint8_t>(f.codes.size())==f.codes,"captured activation codes differ from Python reference");auto ps=fs.read<uint8_t>(fs.bytes);for(size_t g=0;g<f.scales.size();++g)require(ps[nvfp4_scale_offset(0,g,128,p[i]->k)]==f.scales[g],"captured activation scales differ from Python reference");};
 check_python_fixture(0,"w1");check_python_fixture(1,"w3");
 Device input(512*5120*2),gate(512*2304*2),up(512*2304*2),act(512*2304*2),down(512*5120*2);
 size_t scratch_size=0;for(auto& projection:p)scratch_size=std::max(scratch_size,nvfp4_projection_workspace_bytes(512,projection->n,projection->k));Device scratch(scratch_size);
 std::ofstream json(outdir+"/probe.json"),layout(outdir+"/kernel-layout.json"),fixture(outdir+"/outputs.bf16",std::ios::binary);
 layout<<"{\"schema_version\":1,\"code_arch\":\"sm_121a\",\"hardware_compute_capability\":\"12.1\",\"layout_id\":\"mirage.nvfp4.cutlass.sm121.v1\",\"cutlass_revision\":\"0b55a2f691d69981583568fd9eb69687b1f0de8a\",\"weight\":\"row-major [N,K/2], low nibble first\",\"block_scale\":\"nonnegative E4M3 group16\",\"scale_offset\":\"(row/128)*(K/64)*512+(group/4)*512+(row%32)*16+((row%128)/32)*4+group%4\",\"scale_padding_rows\":128,\"scale_padding_groups\":4,\"global_scale\":\"FP32 device dequant multiplier, per projection\",\"activation_rule\":\"explicit FP32 RN division; E4M3 RN satfinite; E2M1 RN satfinite\",\"mma_tile\":[128,128,128],\"m_padding\":128,\"accumulator\":\"FP32\",\"output\":\"BF16 RN\",\"workspace_alignment\":256,\"small_rows_max\":16,\"small_kernel\":\"CUTLASS SM120_16x8x64_TN_VS, ascending K64, unroll4\",\"weight_repack_on_launch\":false,\"allocation_on_launch\":false}\n";
 json<<"{\"schema_version\":1,\"layer\":"<<layer<<",\"expert\":0,\"skipped\":false,\"instruction\":\"mma.sync.aligned.kind::mxf4nvf4.block_scale\",\"binary_identity\":"<<identity_json<<",\"measurements\":[";
 int launches=0;bool comma=false;std::vector<__nv_bfloat16> baseline[3];
 // Establish each captured row's scalar result before checking batched layouts.
 require(inputbytes.size()==512*5120*2,"one verified 512-row capture case required");
 input.upload(inputbytes.data(),inputbytes.size());
 for(int r=0;r<512;++r)for(int i=0;i<2;++i){Device& d=i==0?gate:up;check(nvfp4_project(input.as<__nv_bfloat16>()+r*5120,1,p[i]->view(),d.as<__nv_bfloat16>()+r*2304,scratch.ptr,scratch.bytes,nullptr));++launches;}
 swiglu<<<(512*2304+255)/256,256>>>(gate.as<__nv_bfloat16>(),up.as<__nv_bfloat16>(),act.as<__nv_bfloat16>(),512*2304);check(cudaGetLastError());
 for(int r=0;r<512;++r){check(nvfp4_project(act.as<__nv_bfloat16>()+r*2304,1,p[2]->view(),down.as<__nv_bfloat16>()+r*5120,scratch.ptr,scratch.bytes,nullptr));++launches;}
 check(cudaDeviceSynchronize());
 baseline[0]=gate.read<__nv_bfloat16>(512*2304);baseline[1]=up.read<__nv_bfloat16>(512*2304);baseline[2]=down.read<__nv_bfloat16>(512*5120);
 for(auto& b:baseline)fixture.write(reinterpret_cast<const char*>(b.data()),b.size()*2);
 auto hidden=act.read<__nv_bfloat16>(512*2304);
 for(int i=0;i<3;++i){std::vector<__nv_bfloat16> arow=i==2?std::vector<__nv_bfloat16>(hidden.begin(),hidden.begin()+2304):row;Device qi(p[i]->k*2),qc(p[i]->k/2),qs(nvfp4_scale_bytes(1,p[i]->k)),qe(4);qi.upload(arow.data(),arow.size()*2);check(nvfp4_quantize(qi.as<__nv_bfloat16>(),1,p[i]->k,p[i]->dg.as<float>(),qc.ptr,qs.ptr,qe.as<int>(),nullptr));check(cudaDeviceSynchronize());auto expected=quant(arow,p[i]->gs);auto actual=qc.read<uint8_t>(p[i]->k/2);require(actual==expected.first,"real actual_codes != reference_codes");auto physical=qs.read<uint8_t>(qs.bytes);for(int g=0;g<p[i]->k/16;++g)require(physical[nvfp4_scale_offset(0,g,128,p[i]->k)]==expected.second[g],"real scale codes differ");std::ofstream codes(outdir+"/"+names[i]+"-activation-codes.bin",std::ios::binary),scales(outdir+"/"+names[i]+"-activation-scales.bin",std::ios::binary);codes.write(reinterpret_cast<char*>(actual.data()),actual.size());scales.write(reinterpret_cast<char*>(expected.second.data()),expected.second.size());}

 for(int m:{1,2,4,8,16,32,64,128,256,512}){
  input.upload(inputbytes.data(),size_t(m)*5120*2);
  auto project=[&](int i){Device& a=i==2?act:input;Device& d=i==0?gate:(i==1?up:down);check(nvfp4_project(a.as<__nv_bfloat16>(),m,p[i]->view(),d.as<__nv_bfloat16>(),scratch.ptr,scratch.bytes,nullptr));++launches;};
  auto activation=[&](){swiglu<<<(m*2304+255)/256,256>>>(gate.as<__nv_bfloat16>(),up.as<__nv_bfloat16>(),act.as<__nv_bfloat16>(),m*2304);check(cudaGetLastError());};
  project(0);project(1);activation();project(2);check(cudaDeviceSynchronize());
  std::vector<__nv_bfloat16> downrow=act.read<__nv_bfloat16>(2304);
  for(int i=0;i<3;++i){Device& d=i==0?gate:(i==1?up:down);auto results=d.read<__nv_bfloat16>(m*p[i]->n);for(auto v:results)require(std::isfinite(__bfloat162float(v)),"nonfinite real projection");if(m==1){oracle(*p[i],i==2?downrow:row,results);}for(int r=0;r<m;++r)require(std::memcmp(results.data()+r*p[i]->n,baseline[i].data()+r*p[i]->n,p[i]->n*2)==0,"real projection row invariance failure");}
  for(int operation=0;operation<4;++operation){float times[3];
   for(int repeat=0;repeat<3;++repeat){cudaEvent_t begin,end;check(cudaEventCreate(&begin));check(cudaEventCreate(&end));check(cudaEventRecord(begin));for(int iteration=0;iteration<10;++iteration){if(operation<3)project(operation);else{project(0);project(1);activation();project(2);}}check(cudaEventRecord(end));check(cudaEventSynchronize(end));check(cudaEventElapsedTime(&times[repeat],begin,end));times[repeat]/=10;check(cudaEventDestroy(begin));check(cudaEventDestroy(end));}
   if(comma)json<<',';comma=true;json<<"{\"operation\":\""<<(operation<3?names[operation]:"full_expert")<<"\",\"rows\":"<<m<<",\"n\":"<<(operation<3?p[operation]->n:5120)<<",\"k\":"<<(operation<3?p[operation]->k:5120)<<",\"workspace_bytes\":"<<(operation<3?nvfp4_projection_workspace_bytes(m,p[operation]->n,p[operation]->k):scratch.bytes)<<",\"milliseconds\":["<<times[0]<<','<<times[1]<<','<<times[2]<<"]}";json.flush();
  }
 }
 json<<"],\"executed_kernel_count\":"<<launches<<",\"count_unit\":\"successfully synchronized native projection launches\",\"fp64_oracle\":true,\"row_invariant\":true,\"distinct_captured_rows\":512,\"actual_codes_equal_reference_codes\":true,\"timing_includes_activation_quantization\":true,\"timing_includes_epilogue\":true,\"scales\":[";for(int i=0;i<3;++i){if(i)json<<',';json<<"{\"projection\":\""<<names[i]<<"\",\"input_scale\":"<<p[i]->gs<<",\"weight_scale_2\":"<<p[i]->ws<<'}';}json<<"]}\n";
 require(launches>0,"executed native launch count must be positive");std::cout<<"executed_kernel_count="<<launches<<" skipped=false layer="<<layer<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
