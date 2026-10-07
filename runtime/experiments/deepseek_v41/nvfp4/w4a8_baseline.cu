// The retained baseline kernels are built from source. No historical cubins.
#include "../../../backends/deepseek_v41_ffn/cuda/prefill_ffn_v41.cu"
#include "probe_support.cuh"
#include "../../../backends/deepseek_v41_ffn/cuda/fp4_gemv_m1.cuh"
extern "C" cudaError_t mirage_v41_fp4_gemv_m1_batched(const MirageV41Fp4Batch*,int,int,cudaStream_t);
__global__ void baseline_swiglu(const __nv_bfloat16* g,const __nv_bfloat16* u,__nv_bfloat16* h){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<2304)h[i]=__float2bfloat16_rn(v41_prefill::plain_swiglu(__bfloat162float(g[i]),__bfloat162float(u[i])));}
#include <filesystem>
using namespace nvprobe;
int main(int argc,char** argv){try{
 require(argc==4,"usage: baseline EXPERT_BLOCK FRESH_OUTPUT_DIR ACTIVATION_BF16");hardware();std::string outdir=argv[2];require(std::filesystem::create_directory(outdir),"fresh output required");
 auto block=readfile(argv[1]),inputbytes=readfile(argv[3]);require(block.size()==MIRAGE_V41_EXPERT_BLOCK_BYTES,"expert block size");require(inputbytes.size()>=10240,"activation row size");
 Device w(block.size()),x(512*5120*2),a(512*5120),as(512*160*4),h(512*2304),hs(512*72*4),out(512*5120*2),gate(512*2304*2),up(512*2304*2),activation(512*2304*2);
 Device abs(512*160),hbs(512*72);w.upload(block.data(),block.size());check(v41_prefill::prepare_kernels());std::ofstream json(outdir+"/probe.json");json<<"{\"schema_version\":1,\"target\":\"retained-w4a8-dedicated-m1-prefill-source\",\"source_commit\":\"b22664b44b4f68f88bc09ebb73859c31eabbb997\",\"skipped\":false,\"measurements\":[";bool comma=false;
 std::vector<uint8_t> baseline;
 for(int m:{1,2,4,8,16,32,64,128,256,512}){
  std::vector<uint8_t> data(m*10240);std::copy_n(inputbytes.begin(),m*10240,data.begin());x.upload(data.data(),data.size());
  v41_prefill::Wave wave{};wave.experts=1;wave.block[0]=w.as<uint8_t>();wave.pair_end[0]=m;int bm=v41_prefill::choose_bm(m,1,0),tiles=(m+bm-1)/bm;wave.tile_begin[1]=tiles;
  v41_prefill::GemmArgs gu{};gu.a=a.as<uint8_t>();gu.a_scale=as.as<float>();gu.h=h.as<uint8_t>();gu.h_scale=hs.as<float>();gu.debug_gate=gate.as<uint16_t>();gu.debug_up=up.as<uint16_t>();gu.debug_h=activation.as<uint16_t>();
  v41_prefill::GemmArgs gd{};gd.a=h.as<uint8_t>();gd.a_scale=hs.as<float>();gd.a_local=1;gd.out=out.as<uint16_t>();
  auto aq=[&](){check(mirage_v41_prefill_act_quant_rows(x.ptr,m,5120,a.as<uint8_t>(),as.as<float>(),abs.as<uint8_t>(),nullptr));};
  auto first=[&](){if(m==1){MirageV41Fp4Batch b{};b.count=2;for(int i=0;i<2;++i){b.a[i]=a.as<uint8_t>();b.sa[i]=abs.as<uint8_t>();b.b[i]=w.as<uint8_t>()+(i?v41_prefill::kW3:v41_prefill::kW1);b.sb[i]=w.as<uint8_t>()+(i?v41_prefill::kS3:v41_prefill::kS1);b.c[i]=i?up.as<uint16_t>():gate.as<uint16_t>();}check(mirage_v41_fp4_gemv_m1_batched(&b,2304,5120,nullptr));baseline_swiglu<<<9,256>>>(gate.as<__nv_bfloat16>(),up.as<__nv_bfloat16>(),activation.as<__nv_bfloat16>());check(cudaGetLastError());check(mirage_v41_prefill_act_quant_rows(activation.ptr,1,2304,h.as<uint8_t>(),hs.as<float>(),hbs.as<uint8_t>(),nullptr));}else if(m<=16)check(v41_prefill::launch_rows<true,true>(m,gu,wave,nullptr));else check(v41_prefill::launch_gemm<true,true>(bm,gu,wave,tiles,nullptr));};
  auto last=[&](){if(m==1){MirageV41Fp4Batch b{};b.count=1;b.a[0]=h.as<uint8_t>();b.sa[0]=hbs.as<uint8_t>();b.b[0]=w.as<uint8_t>()+v41_prefill::kW2;b.sb[0]=w.as<uint8_t>()+v41_prefill::kS2;b.c[0]=out.as<uint16_t>();check(mirage_v41_fp4_gemv_m1_batched(&b,5120,2304,nullptr));}else if(m<=16)check(v41_prefill::launch_rows<true,false>(m,gd,wave,nullptr));else check(v41_prefill::launch_gemm<true,false>(bm,gd,wave,tiles,nullptr));};
  if(m==1){baseline.resize(512*10240);for(int r=0;r<512;++r){x.upload(inputbytes.data()+r*10240,10240);aq();first();last();auto result=out.read<uint8_t>(10240);std::copy(result.begin(),result.end(),baseline.begin()+r*10240);}x.upload(data.data(),data.size());}
  aq();first();last();check(cudaDeviceSynchronize());auto values=out.read<__nv_bfloat16>(m*5120);for(auto v:values)require(std::isfinite(__bfloat162float(v)),"nonfinite W4A8 output");for(int r=0;r<m;++r)require(std::memcmp(values.data()+r*5120,baseline.data()+r*10240,10240)==0,"W4A8 row mismatch");
  for(int operation=0;operation<3;++operation){float times[3];for(int repeat=0;repeat<3;++repeat){cudaEvent_t b,e;check(cudaEventCreate(&b));check(cudaEventCreate(&e));check(cudaEventRecord(b));for(int i=0;i<10;++i){if(operation==0){aq();first();}else if(operation==1)last();else{aq();first();last();}}check(cudaEventRecord(e));check(cudaEventSynchronize(e));check(cudaEventElapsedTime(&times[repeat],b,e));times[repeat]/=10;check(cudaEventDestroy(b));check(cudaEventDestroy(e));}if(comma)json<<',';comma=true;json<<"{\"operation\":\""<<(operation==0?"gate_up_swiglu_quant":operation==1?"w2":"full_expert")<<"\",\"rows\":"<<m<<",\"milliseconds\":["<<times[0]<<','<<times[1]<<','<<times[2]<<"]}";json.flush();}
 }
 json<<"],\"row_invariant\":true,\"finite\":true}\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
