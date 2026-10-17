#include "nvfp4_projection.cuh"
#include "mirage/backends/deepseek_v41_ffn/nvfp4_colsplit.hpp"
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include <cstdlib>
#include <cstring>
namespace mirage::backends::deepseek_v41_ffn {
namespace {
using namespace cute;
bool small_mma_prefetch_enabled(){
 static const bool enabled=[] {
  const char* value=std::getenv("MIRAGE_V41_NVFP4_SMALL_MMA_PREFETCH");
  return value!=nullptr && std::strcmp(value,"1")==0;
 }();
 return enabled;
}
using E=cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using Tile=Shape<_128,_128,_128>;
using Cluster=Shape<_1,_1,_1>;
using Epilogue=typename cutlass::epilogue::collective::CollectiveBuilder<
 cutlass::arch::Sm120,cutlass::arch::OpClassBlockScaledTensorOp,Tile,Cluster,
 cutlass::epilogue::collective::EpilogueTileAuto,float,float,
 float,cutlass::layout::RowMajor,4,float,cutlass::layout::RowMajor,4,
 cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using Mainloop=typename cutlass::gemm::collective::CollectiveBuilder<
 cutlass::arch::Sm120,cutlass::arch::OpClassBlockScaledTensorOp,
 E,cutlass::layout::RowMajor,32,E,cutlass::layout::ColumnMajor,32,float,Tile,Cluster,
 cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
 cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
using Kernel=cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>,Mainloop,Epilogue,void>;
using Gemm=cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
using Config=typename Mainloop::Sm1xxBlkScaledConfig;
auto layout(int rows,int k) {return Config::tile_atom_to_shape_SFA(make_shape(rows,128,k,1));}
bool valid(int m,int n,int k) {return m>=1 && m<=512 && n>0 && n<=5120 && n%128==0 && k>0 && k<=5120 && k%128==0;}
size_t align256(size_t n){return (n+255)&~size_t(255);}
int padded(int m){return (m+127)/128*128;}
struct Space {size_t a,s,d,error,gemm,total;};
Gemm::Arguments arguments(int m,int n,int k,void* a,void* sa,const void* b,const void* sb,void* d) {
 return {cutlass::gemm::GemmUniversalMode::kGemm,{m,n,k,1},
  {static_cast<E::DataType*>(a),cutlass::make_cute_packed_stride(typename Kernel::StrideA{},{m,k,1}),
   static_cast<const E::DataType*>(b),cutlass::make_cute_packed_stride(typename Kernel::StrideB{},{n,k,1}),
   static_cast<E::ScaleFactorType*>(sa),layout(m,k),static_cast<const E::ScaleFactorType*>(sb),layout(n,k)},
  {{1.f,0.f},static_cast<float*>(d),cutlass::make_cute_packed_stride(typename Kernel::StrideC{},{m,n,1}),
   static_cast<float*>(d),cutlass::make_cute_packed_stride(typename Kernel::StrideD{},{m,n,1})}};
}
Space space(int rows,int n,int k){
 int m=padded(rows);Space s{};
 s.s=align256(size_t(m)*k/2);s.d=s.s+align256(nvfp4_scale_bytes(m,k));
 s.error=s.d+align256(size_t(m)*n*sizeof(float));s.gemm=s.error+256;
 s.total=s.gemm+align256(Gemm::get_workspace_size(arguments(m,n,k,nullptr,nullptr,nullptr,nullptr,nullptr)));
 return s;
}
__device__ void quantize_group(const __nv_bfloat16* in,int block,int k,const float* global,
 unsigned char* codes,unsigned char* scales,int* error,typename Mainloop::LayoutSFA sf,
 const int* row_indices, int input_rows) {
 float a[16],maximum=0.f;bool bad=!isfinite(*global)||*global<=0.f;
 const int row = row_indices ? row_indices[block/(k/16)] : block/(k/16);
 const bool invalid_row = row < 0 || row >= input_rows;
 bad |= invalid_row;
 for(int i=0;i<16;++i){
   a[i]=invalid_row?0.f:__bfloat162float(in[std::size_t(row)*k+(block%(k/16))*16+i]);
   bad|=!isfinite(a[i]);maximum=fmaxf(maximum,fabsf(a[i]));}
 if(bad){atomicExch(error,1);maximum=0.f;}
 float scale=bad?0.f:fminf(448.f,__fdiv_rn(__fdiv_rn(maximum,6.f),*global));
 __nv_fp8_e4m3 s(scale);float decode=static_cast<float>(s);
 scales[sf(make_coord(block/(k/16),(block%(k/16))*16,0))]=s.__x;
 float encode=decode>0.f?__fdiv_rn(1.f,__fmul_rn(decode,*global)):0.f;
 for(int i=0;i<8;++i){
  float2 v=make_float2(bad?0.f:__fmul_rn(a[2*i],encode),bad?0.f:__fmul_rn(a[2*i+1],encode));
  codes[block*8+i]=__nv_cvt_float2_to_fp4x2(v,__NV_E2M1,cudaRoundNearest);
 }
}
__global__ void quantize(const __nv_bfloat16* in,int rows,int k,const float* global,
 unsigned char* codes,unsigned char* scales,int* error,typename Mainloop::LayoutSFA sf,
 const int* row_indices, int input_rows) {
 int block=blockIdx.x*blockDim.x+threadIdx.x;
 if(block<rows*(k/16)) quantize_group(in,block,k,global,codes,scales,error,sf,row_indices,input_rows);
}
// Native CUTLASS atom in independent <=16-row tiles. Same ascending K64
// traversal as the collective; packed operands need only its 4-byte loads.
// Operand lane/value mappings come directly from MMA_Traits<SM120_16x8x64_TN_VS>.
__device__ size_t scale_at(int row,int group,int k){return (row/128)*(k/64)*512+(group/4)*512+(row%32)*16+((row%128)/32)*4+group%4;}
struct SmallOperands {unsigned a0,a1,a2,a3,b0,b1,sfa,sfb;};
__device__ __forceinline__ SmallOperands small_operands(const unsigned char* a,const unsigned char* sa,
 const unsigned char* b,const unsigned char* sb,int row,int col,int rows,int k,int kb,int lane){
 const int quad=lane%4,group=lane/4,sr=row+(lane%2)*8;
 return {
  row<rows?*reinterpret_cast<const unsigned*>(a+row*(k/2)+kb/2+quad*4):0,
  row+8<rows?*reinterpret_cast<const unsigned*>(a+(row+8)*(k/2)+kb/2+quad*4):0,
  row<rows?*reinterpret_cast<const unsigned*>(a+row*(k/2)+kb/2+quad*4+16):0,
  row+8<rows?*reinterpret_cast<const unsigned*>(a+(row+8)*(k/2)+kb/2+quad*4+16):0,
  *reinterpret_cast<const unsigned*>(b+(col+group)*(k/2)+kb/2+quad*4),
  *reinterpret_cast<const unsigned*>(b+(col+group)*(k/2)+kb/2+quad*4+16),
  sr<rows?*reinterpret_cast<const unsigned*>(sa+scale_at(sr,kb/16,k)):0,
  *reinterpret_cast<const unsigned*>(sb+scale_at(col+group,kb/16,k))};
}
template<bool Prefetch=false>
__device__ void small_mma_body(const unsigned char* a,const unsigned char* sa,Nvfp4ProjectionView w,
 int rows,__nv_bfloat16* out,const int* error){
 int lane=threadIdx.x%32,warp=threadIdx.x/32,quad=lane%4,group=lane/4;
 int col=(blockIdx.x*4+warp)*8;
 int row=blockIdx.y*16+group;
 if(col>=w.n)return;
 const auto* b=static_cast<const unsigned char*>(w.weight);
 const auto* sb=static_cast<const unsigned char*>(w.block_scale);
 float d0=0,d1=0,d2=0,d3=0;
 using Atom=cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<cutlass::float_e2m1_t,cutlass::float_e2m1_t,float,cutlass::float_ue4m3_t,16>;
 if constexpr(Prefetch){
  // Two register bundles only. The next valid K64 slice is loaded before
  // consuming the current one; accumulation still visits 0,64,...,K-64.
  // valid() guarantees positive K divisible by128, including the first slice.
  auto current=small_operands(a,sa,b,sb,row,col,rows,w.k,0,lane);
  #pragma unroll 4
  for(int kb=64;kb<w.k;kb+=64){
   const auto next=small_operands(a,sa,b,sb,row,col,rows,w.k,kb,lane);
   Atom::fma(d0,d1,d2,d3,current.a0,current.a1,current.a2,current.a3,
     current.b0,current.b1,d0,d1,d2,d3,current.sfa,current.sfb);
   current=next;
  }
  Atom::fma(d0,d1,d2,d3,current.a0,current.a1,current.a2,current.a3,
    current.b0,current.b1,d0,d1,d2,d3,current.sfa,current.sfb);
 }else{
 #pragma unroll 4
 for(int kb=0;kb<w.k;kb+=64){
  unsigned a0=row<rows?*reinterpret_cast<const unsigned*>(a+row*(w.k/2)+kb/2+quad*4):0;
  unsigned a1=row+8<rows?*reinterpret_cast<const unsigned*>(a+(row+8)*(w.k/2)+kb/2+quad*4):0;
  unsigned a2=row<rows?*reinterpret_cast<const unsigned*>(a+row*(w.k/2)+kb/2+quad*4+16):0;
  unsigned a3=row+8<rows?*reinterpret_cast<const unsigned*>(a+(row+8)*(w.k/2)+kb/2+quad*4+16):0;
  unsigned b0=*reinterpret_cast<const unsigned*>(b+(col+group)*(w.k/2)+kb/2+quad*4);
  unsigned b1=*reinterpret_cast<const unsigned*>(b+(col+group)*(w.k/2)+kb/2+quad*4+16);
  int sr=row+(lane%2)*8;
  unsigned sfa=sr<rows?*reinterpret_cast<const unsigned*>(sa+scale_at(sr,kb/16,w.k)):0;
  unsigned sfb=*reinterpret_cast<const unsigned*>(sb+scale_at(col+group,kb/16,w.k));
  Atom::fma(d0,d1,d2,d3,a0,a1,a2,a3,b0,b1,d0,d1,d2,d3,sfa,sfb);
 }
 }
 float alpha=__fmul_rn(*w.weight_scale_2,*w.input_scale);
 bool bad=*error||!isfinite(alpha)||*w.weight_scale_2<=0.f;
 if(row<rows){out[row*w.n+col+quad*2]=__float2bfloat16_rn(bad?nanf(""):__fmul_rn(d0,alpha));out[row*w.n+col+quad*2+1]=__float2bfloat16_rn(bad?nanf(""):__fmul_rn(d1,alpha));}
 if(row+8<rows){out[(row+8)*w.n+col+quad*2]=__float2bfloat16_rn(bad?nanf(""):__fmul_rn(d2,alpha));out[(row+8)*w.n+col+quad*2+1]=__float2bfloat16_rn(bad?nanf(""):__fmul_rn(d3,alpha));}
}
__global__ void __launch_bounds__(128) small_mma(const unsigned char* a,const unsigned char* sa,
 Nvfp4ProjectionView w,int rows,__nv_bfloat16* out,const int* error){
 small_mma_body(a,sa,w,rows,out,error);
}
__global__ void __launch_bounds__(128) small_mma_prefetch(const unsigned char* a,const unsigned char* sa,
 Nvfp4ProjectionView w,int rows,__nv_bfloat16* out,const int* error){
 small_mma_body<true>(a,sa,w,rows,out,error);
}
// Grouped small-M projection: the same atom, operands, ascending K64 order and
// epilogue as small_mma, so outputs are byte-identical; only operand delivery
// changes. Four warps take the 8-column tile r8 of each 32-column scale group,
// so every K step's B scales are one fully used 128-B span. Weights, B scales,
// the CTA's valid A rows and their scales are staged in K1024 chunks with
// cp.async.ca: on write-combined mapped arenas .cg capped this access pattern
// near 143 GB/s, .ca streams ~260 GB/s (docs/reports/2026-10-11-v41-performance-headroom.md).
bool grouped_mma_enabled(){
 static const bool enabled=[] {
  const char* value=std::getenv("MIRAGE_V41_NVFP4_GROUPED_MMA");
  return value==nullptr || std::strcmp(value,"0")!=0;
 }();
 return enabled;
}
constexpr int kGroupedSteps=16,kGroupedStages=2,kGroupedColStride=kGroupedSteps*32+16;
constexpr int kGroupedW=32*kGroupedColStride,kGroupedS=kGroupedSteps*128;
constexpr int kGroupedA=16*kGroupedSteps*32,kGroupedAS=kGroupedSteps*16*16;
constexpr int kGroupedStage=kGroupedW+kGroupedS+kGroupedA+kGroupedAS;
constexpr int kGroupedSmem=kGroupedStages*kGroupedStage;
template<int Bytes>
__device__ __forceinline__ void cp_async_ca(void* smem,const void* gmem){
 const unsigned s=static_cast<unsigned>(__cvta_generic_to_shared(smem));
 asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(s),"l"(gmem),"n"(Bytes));
}
template<int Bytes>
__device__ void grouped_mma_body(const unsigned char* a,const unsigned char* sa,
 Nvfp4ProjectionView w,int rows,__nv_bfloat16* out,const int* error){
 extern __shared__ __align__(16) unsigned char smem[];
 const int blk=blockIdx.x/4,r8=blockIdx.x%4;
 const int tid=threadIdx.x,lane=tid%32,warp=tid/32,quad=lane%4,group=lane/4;
 const int col=blk*128+32*warp+8*r8,row=blockIdx.y*16+group;
 const int row0=blockIdx.y*16,valid=min(16,rows-row0);
 const int span=w.k/2,total_steps=w.k/64,chunks=(total_steps+kGroupedSteps-1)/kGroupedSteps;
 const auto* b=static_cast<const unsigned char*>(w.weight);
 const auto* sb=static_cast<const unsigned char*>(w.block_scale)+size_t(blk)*total_steps*512+r8*128;
 auto load=[&](int chunk){
  unsigned char* stage=smem+(chunk%kGroupedStages)*kGroupedStage;
  const int steps=min(kGroupedSteps,total_steps-chunk*kGroupedSteps),per_col=steps*32/Bytes;
  for(int i=tid;i<32*per_col;i+=128){
   const int c=i/per_col,part=i%per_col,column=blk*128+32*(c/8)+8*r8+c%8;
   cp_async_ca<Bytes>(stage+c*kGroupedColStride+part*Bytes,b+size_t(column)*span+chunk*(kGroupedSteps*32)+part*Bytes);
  }
  for(int i=tid;i<steps*128/Bytes;i+=128){
   const int s=i/(128/Bytes),part=i%(128/Bytes);
   cp_async_ca<Bytes>(stage+kGroupedW+s*128+part*Bytes,sb+size_t(chunk*kGroupedSteps+s)*512+part*Bytes);
  }
  // Packed A and its physical scales live in the 256-B aligned workspace.
  for(int i=tid;i<valid*steps*2;i+=128){
   const int r=i/(steps*2),part=i%(steps*2);
   cp_async_ca<16>(stage+kGroupedW+kGroupedS+r*(kGroupedSteps*32)+part*16,a+size_t(row0+r)*span+chunk*(kGroupedSteps*32)+part*16);
  }
  for(int i=tid;i<valid*steps;i+=128){
   const int r=i/steps,s=i%steps;
   cp_async_ca<16>(stage+kGroupedW+kGroupedS+kGroupedA+(s*16+r)*16,sa+(scale_at(row0+r,(chunk*kGroupedSteps+s)*4,w.k)&~size_t(15)));
  }
 };
 if(chunks>0)load(0);
 asm volatile("cp.async.commit_group;\n" ::);
 float d0=0,d1=0,d2=0,d3=0;
 using Atom=cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<cutlass::float_e2m1_t,cutlass::float_e2m1_t,float,cutlass::float_ue4m3_t,16>;
 const int sr=row+(lane%2)*8,lr=sr-row0,sr_word=static_cast<int>(scale_at(sr,0,w.k)&15);
 for(int c=0;c<chunks;++c){
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
  if(c+1<chunks)load(c+1);
  asm volatile("cp.async.commit_group;\n" ::);
  const unsigned char* stage=smem+(c%kGroupedStages)*kGroupedStage;
  const unsigned char* mine=stage+(warp*8+group)*kGroupedColStride+quad*4;
  const unsigned char* sw=stage+kGroupedW+group*16+warp*4;
  const unsigned char* ar=stage+kGroupedW+kGroupedS;
  const unsigned char* as=ar+kGroupedA;
  const int steps=min(kGroupedSteps,total_steps-c*kGroupedSteps);
  #pragma unroll 4
  for(int s=0;s<steps;++s){
   const int r0=group,r1=group+8,off=s*32+quad*4;
   unsigned a0=r0<valid?*reinterpret_cast<const unsigned*>(ar+r0*(kGroupedSteps*32)+off):0;
   unsigned a1=r1<valid?*reinterpret_cast<const unsigned*>(ar+r1*(kGroupedSteps*32)+off):0;
   unsigned a2=r0<valid?*reinterpret_cast<const unsigned*>(ar+r0*(kGroupedSteps*32)+off+16):0;
   unsigned a3=r1<valid?*reinterpret_cast<const unsigned*>(ar+r1*(kGroupedSteps*32)+off+16):0;
   unsigned b0=*reinterpret_cast<const unsigned*>(mine+s*32),b1=*reinterpret_cast<const unsigned*>(mine+s*32+16);
   unsigned sfa=lr<valid?*reinterpret_cast<const unsigned*>(as+(s*16+lr)*16+sr_word):0;
   unsigned sfb=*reinterpret_cast<const unsigned*>(sw+s*128);
   Atom::fma(d0,d1,d2,d3,a0,a1,a2,a3,b0,b1,d0,d1,d2,d3,sfa,sfb);
  }
  __syncthreads();
 }
 asm volatile("cp.async.wait_group 0;\n" ::);
 float alpha=__fmul_rn(*w.weight_scale_2,*w.input_scale);
 bool bad=*error||!isfinite(alpha)||*w.weight_scale_2<=0.f;
 if(row<rows){out[row*w.n+col+quad*2]=__float2bfloat16_rn(bad?nanf(""):__fmul_rn(d0,alpha));out[row*w.n+col+quad*2+1]=__float2bfloat16_rn(bad?nanf(""):__fmul_rn(d1,alpha));}
 if(row+8<rows){out[(row+8)*w.n+col+quad*2]=__float2bfloat16_rn(bad?nanf(""):__fmul_rn(d2,alpha));out[(row+8)*w.n+col+quad*2+1]=__float2bfloat16_rn(bad?nanf(""):__fmul_rn(d3,alpha));}
}
template<int Bytes>
__global__ void __launch_bounds__(128) grouped_mma(const unsigned char* a,const unsigned char* sa,
 Nvfp4ProjectionView w,int rows,__nv_bfloat16* out,const int* error){
 grouped_mma_body<Bytes>(a,sa,w,rows,out,error);
}
cudaError_t launch_grouped_mma(const unsigned char* a,const unsigned char* sa,Nvfp4ProjectionView w,int rows,
 __nv_bfloat16* out,const int* error,cudaStream_t stream){
 static const cudaError_t configured=[] {
  cudaError_t r=cudaFuncSetAttribute(grouped_mma<16>,cudaFuncAttributeMaxDynamicSharedMemorySize,kGroupedSmem);
  return r!=cudaSuccess?r:cudaFuncSetAttribute(grouped_mma<8>,cudaFuncAttributeMaxDynamicSharedMemorySize,kGroupedSmem);
 }();
 if(configured!=cudaSuccess)return configured;
 const dim3 grid(w.n/32,(rows+15)/16);
 // Packed W2 spans are 8 mod 16; such operands use 8-byte copies.
 if(reinterpret_cast<uintptr_t>(w.weight)%16||reinterpret_cast<uintptr_t>(w.block_scale)%16)
  grouped_mma<8><<<grid,128,kGroupedSmem,stream>>>(a,sa,w,rows,out,error);
 else
  grouped_mma<16><<<grid,128,kGroupedSmem,stream>>>(a,sa,w,rows,out,error);
 return cudaGetLastError();
}
__global__ void finish(const float* in,__nv_bfloat16* out,int count,const float* w,const float* a,const int* error){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<count){float alpha=__fmul_rn(*w,*a);out[i]=__float2bfloat16_rn((*error||!isfinite(alpha)||*w<=0.f)?nanf(""):__fmul_rn(in[i],alpha));}
}
__device__ __nv_bfloat16 weighted_activation(__nv_bfloat16 gate,__nv_bfloat16 up,float weight){
 float g=__bfloat162float(gate),u=__bfloat162float(up);
 if(!isfinite(g)||!isfinite(u)||!isfinite(weight)) return __float2bfloat16_rn(nanf(""));
 g=fminf(g,10.0F);u=fminf(fmaxf(u,-10.0F),10.0F);
 return __float2bfloat16_rn(__fmul_rn(weight,__fmul_rn(g/(1.f+expf(-g)),u)));
}
template <bool RowWeighted>
__global__ void swiglu_kernel(const __nv_bfloat16* gate,const __nv_bfloat16* up,
                              const float* weight,__nv_bfloat16* output,int count,int columns){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<count) output[i]=weighted_activation(gate[i],up[i],weight?weight[RowWeighted?i/columns:0]:1.f);
}
__global__ void accumulate_kernel(const __nv_bfloat16* input,float* output,
                                   const float* weight,int rows,int hidden){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<rows*hidden){float value=__bfloat162float(input[i]);
   output[i]=__fadd_rn(output[i],weight?__fmul_rn(value,*weight):value);}
}
// Fixed six-route maximum. Packed A and physical SFA retain padded 128-row
// spans, but the M1 atom needs no FP32 D or collective GEMM workspace.
struct BatchSpace {size_t gate_a,gate_s,down_a,down_s,gate,up,activation,down,total;};
BatchSpace batch_space(){
 BatchSpace s{};size_t at=256;
 auto reserve=[&](size_t bytes){const auto offset=at;at+=align256(bytes);return offset;};
 s.gate_a=reserve(12*128*5120/2);s.gate_s=reserve(12*nvfp4_scale_bytes(128,5120));
 s.down_a=reserve(6*128*2304/2);s.down_s=reserve(6*nvfp4_scale_bytes(128,2304));
 s.gate=reserve(6*2304*2);s.up=reserve(6*2304*2);s.activation=reserve(6*2304*2);
 s.down=reserve(6*5120*2);s.total=at;return s;
}
__device__ Nvfp4ProjectionView batch_view(Nvfp4OwnerBatchM1 routes,int route,int projection){
 const auto* base=static_cast<const unsigned char*>(routes.blocks[route])+projection*size_t(6'635'528);
 return {base,base+5'898'240,reinterpret_cast<const float*>(base+6'635'520),
  reinterpret_cast<const float*>(base+6'635'524),projection==1?5120:2304,projection==1?2304:5120};
}
// Colsplit2 half block: the full view's format with N halved (nvfp4_colsplit.hpp).
// Each output column keeps its 128-column tile position, so the batch kernels
// below run its full-block arithmetic; their outputs are compact half rows.
__device__ Nvfp4ProjectionView batch_view(Nvfp4ColsplitBatchM1 routes,int route,int projection){
 namespace c=colsplit;
 const auto* base=static_cast<const unsigned char*>(routes.blocks[route])+projection*c::projection_span;
 return {base,base+c::scale_offset,reinterpret_cast<const float*>(base+c::weight_scale_2_offset),
  reinterpret_cast<const float*>(base+c::input_scale_offset),
  projection==1?int(c::down_rows):int(c::up_rows),projection==1?int(c::intermediate):int(c::hidden)};
}
template<bool GateUp,class Batch>
__global__ void batch_quantize(const __nv_bfloat16* hidden,Batch routes,
 unsigned char* base,BatchSpace s,typename Mainloop::LayoutSFA sf){
 const int z=blockIdx.z,route=GateUp?z/2:z,projection=GateUp?(z%2==0?0:2):1;
 const auto w=batch_view(routes,route,projection);
 const int block=blockIdx.x*blockDim.x+threadIdx.x;
 if(block>=w.k/16)return;
 const auto* input=GateUp?hidden:reinterpret_cast<const __nv_bfloat16*>(base+s.activation)+route*2304;
 auto* a=base+(GateUp?s.gate_a:s.down_a)+size_t(z)*128*w.k/2;
 auto* sa=base+(GateUp?s.gate_s:s.down_s)+size_t(z)*128*w.k/16;
 quantize_group(input,block,w.k,w.input_scale,a,sa,reinterpret_cast<int*>(base)+3*route+projection,sf,nullptr,1);
}
template<bool GateUp,class Batch>
__global__ void __launch_bounds__(128) batch_mma(Batch routes,unsigned char* base,BatchSpace s){
 const int z=blockIdx.z,route=GateUp?z/2:z,projection=GateUp?(z%2==0?0:2):1;
 const auto w=batch_view(routes,route,projection);
 const auto* a=base+(GateUp?s.gate_a:s.down_a)+size_t(z)*128*w.k/2;
 const auto* sa=base+(GateUp?s.gate_s:s.down_s)+size_t(z)*128*w.k/16;
 auto* output=reinterpret_cast<__nv_bfloat16*>(base+(GateUp?(projection==0?s.gate:s.up):s.down))+route*w.n;
 small_mma_body(a,sa,w,1,output,reinterpret_cast<const int*>(base)+3*route+projection);
}
// Same per-route operands and outputs as batch_mma; grouped delivery (gate/up
// spans are 16-B aligned, packed W2 is 8 mod 16 and uses 8-byte copies).
template<bool GateUp,class Batch>
__global__ void __launch_bounds__(128) batch_grouped(Batch routes,unsigned char* base,BatchSpace s){
 const int z=blockIdx.z,route=GateUp?z/2:z,projection=GateUp?(z%2==0?0:2):1;
 const auto w=batch_view(routes,route,projection);
 const auto* a=base+(GateUp?s.gate_a:s.down_a)+size_t(z)*128*w.k/2;
 const auto* sa=base+(GateUp?s.gate_s:s.down_s)+size_t(z)*128*w.k/16;
 auto* output=reinterpret_cast<__nv_bfloat16*>(base+(GateUp?(projection==0?s.gate:s.up):s.down))+route*w.n;
 grouped_mma_body<GateUp?16:8>(a,sa,w,1,output,reinterpret_cast<const int*>(base)+3*route+projection);
}
__global__ void batch_swiglu(Nvfp4OwnerBatchM1 routes,const float* weights,unsigned char* base,BatchSpace s){
 const int route=blockIdx.z,i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<2304){
  const auto* gate=reinterpret_cast<const __nv_bfloat16*>(base+s.gate)+route*2304;
  const auto* up=reinterpret_cast<const __nv_bfloat16*>(base+s.up)+route*2304;
  auto* output=reinterpret_cast<__nv_bfloat16*>(base+s.activation)+route*2304;
  output[i]=weighted_activation(gate[i],up[i],weights[routes.ordinals[route]]);
 }
}
__global__ void batch_combine(Nvfp4OwnerBatchM1 routes,const unsigned char* base,BatchSpace s,float* partial){
 const int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<5120){
  const auto* down=reinterpret_cast<const __nv_bfloat16*>(base+s.down);
  float sum=0.f;
  for(unsigned r=0;r<routes.count;++r) sum=__fadd_rn(sum,__bfloat162float(down[r*5120+i]));
  partial[i]=sum;
 }
}
// Colsplit2 glue. Gate/up/down hold compact half rows ([route][1152] and
// [route][2560]); the activation halves travel through the rank-major staging
// [rank][route][1152] that the caller all-gathers between the phases.
__global__ void colsplit_swiglu(Nvfp4ColsplitBatchM1 routes,const float* weights,const unsigned char* base,
 BatchSpace s,__nv_bfloat16* staging){
 constexpr int n=int(colsplit::up_rows);
 const int route=blockIdx.z,i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n){
  const auto* gate=reinterpret_cast<const __nv_bfloat16*>(base+s.gate)+route*n;
  const auto* up=reinterpret_cast<const __nv_bfloat16*>(base+s.up)+route*n;
  staging[(size_t(routes.rank)*routes.count+route)*n+i]=weighted_activation(gate[i],up[i],weights[routes.ordinals[route]]);
 }
}
__global__ void colsplit_permute(Nvfp4ColsplitBatchM1 routes,unsigned char* base,BatchSpace s,
 const __nv_bfloat16* staging){
 constexpr int n=int(colsplit::up_rows),k=int(colsplit::intermediate);
 const int route=blockIdx.z,i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<k) reinterpret_cast<__nv_bfloat16*>(base+s.activation)[size_t(route)*k+i]=
  staging[(size_t(i/n)*routes.count+route)*n+i%n];
}
// A and B are today's two EP2 owner partials (routes with expert id < 192,
// then the rest, each in expert order from +0); their sum is today's FP32
// all-reduce. Each is checked like the owner partial it replaces.
__global__ void colsplit_combine(Nvfp4ColsplitBatchM1 routes,const unsigned char* base,BatchSpace s,
 float* partial,int* nonfinite){
 constexpr int n=int(colsplit::down_rows);
 const int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n){
  const auto* down=reinterpret_cast<const __nv_bfloat16*>(base+s.down);
  float a=0.f,b=0.f;
  for(unsigned r=0;r<routes.split;++r) a=__fadd_rn(a,__bfloat162float(down[r*n+i]));
  for(unsigned r=routes.split;r<routes.count;++r) b=__fadd_rn(b,__bfloat162float(down[r*n+i]));
  if(nonfinite&&(!isfinite(a)||!isfinite(b))) atomicExch(nonfinite,1);
  partial[routes.rank*n+i]=__fadd_rn(a,b);
 }
}
__global__ void add_fp32_kernel(const float* source,float* destination,int count){
 int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<count) destination[i]+=source[i];
}
__global__ void finite_kernel(const float* values,int count,int* flag){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<count && !isfinite(values[i])) atomicExch(flag,1);
}
}
std::size_t nvfp4_scale_bytes(int rows,int k){return cute::size(cute::filter_zeros(layout(rows,k)));}
std::size_t nvfp4_scale_offset(int row,int group,int rows,int k){return layout(rows,k)(cute::make_coord(row,group*16,0));}
std::size_t nvfp4_projection_workspace_bytes(int rows,int n,int k){return valid(rows,n,k)?space(rows,n,k).total:0;}
cudaError_t nvfp4_quantize(const __nv_bfloat16* in,int rows,int k,const float* global,void* a,void* s,int* error,cudaStream_t stream){
 if(!in||!global||!a||!s||!error||rows<1||k<1||k%128)return cudaErrorInvalidValue;
 quantize<<<(rows*(k/16)+127)/128,128,0,stream>>>(in,rows,k,global,(unsigned char*)a,(unsigned char*)s,error,layout(padded(rows),k),nullptr,rows);
 return cudaGetLastError();
}
cudaError_t nvfp4_project_gathered(const __nv_bfloat16* input,int input_rows,const int* row_indices,int rows,Nvfp4ProjectionView w,__nv_bfloat16* output,void* workspace,size_t bytes,cudaStream_t stream){
 if(!valid(rows,w.n,w.k)||!input||!output||!workspace||!w.weight||!w.block_scale||!w.weight_scale_2||!w.input_scale||reinterpret_cast<uintptr_t>(workspace)%256)return cudaErrorInvalidValue;
 if(input_rows<1||(!row_indices&&input_rows<rows))return cudaErrorInvalidValue;
 auto s=space(rows,w.n,w.k);if(bytes<s.total)return cudaErrorInvalidValue;
  auto* base=static_cast<unsigned char*>(workspace);
  auto result=cudaSuccess;
  // Large projections: one clear covers FP4 staging [0, s.d), the float
  // accumulator pad up to s.error, and the error word. The previous two
  // MemsetAsync calls (staging then error) left the same bytes zero; gemm
  // workspace begins at s.error+256 and is untouched. Small-M paths only need
  // the error word: quantize overwrites staging.
  if(rows>16) result=cudaMemsetAsync(base,0,s.error+sizeof(int),stream);
  else result=cudaMemsetAsync(base+s.error,0,sizeof(int),stream);
  if(result!=cudaSuccess)return result;
 quantize<<<(rows*(w.k/16)+127)/128,128,0,stream>>>(input,rows,w.k,w.input_scale,
   base,base+s.s,(int*)(base+s.error),layout(padded(rows),w.k),row_indices,input_rows);
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 // Packed W2's projection span is 8 mod 16. Such legal package operands
 // cannot form a TMA descriptor; keep aligned large projections collective.
 const bool packed_operand=reinterpret_cast<uintptr_t>(w.weight)%16 ||
                           reinterpret_cast<uintptr_t>(w.block_scale)%16;
 if(rows<=16||packed_operand){
   if(rows<=16 && small_mma_prefetch_enabled())
    small_mma_prefetch<<<dim3((w.n+31)/32,(rows+15)/16),128,0,stream>>>(base,base+s.s,w,rows,output,(int*)(base+s.error));
   else if(grouped_mma_enabled())
    return launch_grouped_mma(base,base+s.s,w,rows,output,(int*)(base+s.error),stream);
   else
    small_mma<<<dim3((w.n+31)/32,(rows+15)/16),128,0,stream>>>(base,base+s.s,w,rows,output,(int*)(base+s.error));
   return cudaGetLastError();
 }
 Gemm gemm;auto args=arguments(padded(rows),w.n,w.k,base,base+s.s,w.weight,w.block_scale,base+s.d);
 if(gemm.can_implement(args)!=cutlass::Status::kSuccess)return cudaErrorNotSupported;
 if(gemm.initialize(args,base+s.gemm,stream)!=cutlass::Status::kSuccess)return cudaErrorUnknown;
 if(gemm.run(stream)!=cutlass::Status::kSuccess)return cudaErrorUnknown;
 finish<<<(rows*w.n+255)/256,256,0,stream>>>((float*)(base+s.d),output,rows*w.n,w.weight_scale_2,w.input_scale,(int*)(base+s.error));
 return cudaGetLastError();
}
cudaError_t nvfp4_project(const __nv_bfloat16* input,int rows,Nvfp4ProjectionView w,__nv_bfloat16* output,void* workspace,size_t bytes,cudaStream_t stream){
 return nvfp4_project_gathered(input,rows,nullptr,rows,w,output,workspace,bytes,stream);
}
cudaError_t nvfp4_owner_batch_m1(const __nv_bfloat16* hidden,const float* route_weights,
 Nvfp4OwnerBatchM1 routes,float* partial,void* workspace,size_t bytes,cudaStream_t stream){
 if(!hidden||!route_weights||!partial||!workspace||routes.count<1||routes.count>6||
    reinterpret_cast<uintptr_t>(workspace)%256)return cudaErrorInvalidValue;
 for(unsigned r=0;r<routes.count;++r)
  if(!routes.blocks[r]||reinterpret_cast<uintptr_t>(routes.blocks[r])%4096||routes.ordinals[r]>=6)
   return cudaErrorInvalidValue;
 if(nvfp4_scale_bytes(128,5120)!=40'960||nvfp4_scale_bytes(128,2304)!=18'432)return cudaErrorNotSupported;
 const auto s=batch_space();
 if(s.total!=5'563'648||bytes<256||s.total>bytes-256)return cudaErrorInvalidValue;
 auto* base=static_cast<unsigned char*>(workspace);
 auto result=cudaMemsetAsync(base,0,18*sizeof(int),stream);if(result!=cudaSuccess)return result;
 batch_quantize<true><<<dim3(3,1,2*routes.count),128,0,stream>>>(hidden,routes,base,s,layout(128,5120));
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 const bool grouped=grouped_mma_enabled();
 if(grouped){
  static const cudaError_t configured=[] {
   cudaError_t r=cudaFuncSetAttribute(batch_grouped<true,Nvfp4OwnerBatchM1>,cudaFuncAttributeMaxDynamicSharedMemorySize,kGroupedSmem);
   return r!=cudaSuccess?r:cudaFuncSetAttribute(batch_grouped<false,Nvfp4OwnerBatchM1>,cudaFuncAttributeMaxDynamicSharedMemorySize,kGroupedSmem);
  }();
  if(configured!=cudaSuccess)return configured;
  batch_grouped<true><<<dim3(72,1,2*routes.count),128,kGroupedSmem,stream>>>(routes,base,s);
 }else
  batch_mma<true><<<dim3(72,1,2*routes.count),128,0,stream>>>(routes,base,s);
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 batch_swiglu<<<dim3(9,1,routes.count),256,0,stream>>>(routes,route_weights,base,s);
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 batch_quantize<false><<<dim3(2,1,routes.count),128,0,stream>>>(hidden,routes,base,s,layout(128,2304));
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 if(grouped) batch_grouped<false><<<dim3(160,1,routes.count),128,kGroupedSmem,stream>>>(routes,base,s);
 else batch_mma<false><<<dim3(160,1,routes.count),128,0,stream>>>(routes,base,s);
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 batch_combine<<<20,256,0,stream>>>(routes,base,s,partial);
 return cudaGetLastError();
}
namespace {
// The staging follows the M1 batch space; the last 256 B of the caller's
// workspace stay untouched (the plugin's synchronous finite flag), as for
// nvfp4_owner_batch_m1.
size_t colsplit_staging_offset(){return batch_space().total;}
cudaError_t colsplit_admit(const Nvfp4ColsplitBatchM1& routes,const void* workspace,size_t bytes){
 if(!workspace||routes.count<1||routes.count>6||routes.split>routes.count||routes.rank>1||
    reinterpret_cast<uintptr_t>(workspace)%256)return cudaErrorInvalidValue;
 for(unsigned r=0;r<routes.count;++r)
  if(!routes.blocks[r]||reinterpret_cast<uintptr_t>(routes.blocks[r])%colsplit::alignment||routes.ordinals[r]>=6)
   return cudaErrorInvalidValue;
 if(nvfp4_scale_bytes(128,5120)!=40'960||nvfp4_scale_bytes(128,2304)!=18'432)return cudaErrorNotSupported;
 const auto total=nvfp4_colsplit_m1_workspace_bytes();
 if(colsplit_staging_offset()!=5'563'648||bytes<256||total>bytes-256)return cudaErrorInvalidValue;
 return cudaSuccess;
}
cudaError_t colsplit_grouped_configured(){
 static const cudaError_t configured=[] {
  cudaError_t r=cudaFuncSetAttribute(batch_grouped<true,Nvfp4ColsplitBatchM1>,cudaFuncAttributeMaxDynamicSharedMemorySize,kGroupedSmem);
  return r!=cudaSuccess?r:cudaFuncSetAttribute(batch_grouped<false,Nvfp4ColsplitBatchM1>,cudaFuncAttributeMaxDynamicSharedMemorySize,kGroupedSmem);
 }();
 return configured;
}
}
std::size_t nvfp4_colsplit_m1_workspace_bytes(){
 return colsplit_staging_offset()+align256(2*6*colsplit::up_rows*sizeof(__nv_bfloat16));
}
void* nvfp4_colsplit_m1_staging(void* workspace,unsigned count){
 if(!workspace||count<1||count>6)return nullptr;
 return static_cast<unsigned char*>(workspace)+colsplit_staging_offset();
}
cudaError_t nvfp4_colsplit_m1_up(const __nv_bfloat16* hidden,const float* route_weights,
 Nvfp4ColsplitBatchM1 routes,void* workspace,size_t bytes,cudaStream_t stream){
 if(!hidden||!route_weights)return cudaErrorInvalidValue;
 if(const auto admitted=colsplit_admit(routes,workspace,bytes);admitted!=cudaSuccess)return admitted;
 const auto s=batch_space();
 auto* base=static_cast<unsigned char*>(workspace);
 // All 18 error flags start clear here; _down's W2 quantization sets its own.
 auto result=cudaMemsetAsync(base,0,18*sizeof(int),stream);if(result!=cudaSuccess)return result;
 batch_quantize<true><<<dim3(3,1,2*routes.count),128,0,stream>>>(hidden,routes,base,s,layout(128,5120));
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 const dim3 grid(unsigned(colsplit::up_rows/32),1,2*routes.count);
 if(grouped_mma_enabled()){
  if((result=colsplit_grouped_configured())!=cudaSuccess)return result;
  batch_grouped<true><<<grid,128,kGroupedSmem,stream>>>(routes,base,s);
 }else
  batch_mma<true><<<grid,128,0,stream>>>(routes,base,s);
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 colsplit_swiglu<<<dim3(unsigned((colsplit::up_rows+255)/256),1,routes.count),256,0,stream>>>(
  routes,route_weights,base,s,static_cast<__nv_bfloat16*>(nvfp4_colsplit_m1_staging(workspace,routes.count)));
 return cudaGetLastError();
}
cudaError_t nvfp4_colsplit_m1_down(Nvfp4ColsplitBatchM1 routes,float* partial,int* nonfinite,
 void* workspace,size_t bytes,cudaStream_t stream){
 if(!partial)return cudaErrorInvalidValue;
 if(const auto admitted=colsplit_admit(routes,workspace,bytes);admitted!=cudaSuccess)return admitted;
 const auto s=batch_space();
 auto* base=static_cast<unsigned char*>(workspace);
 colsplit_permute<<<dim3(unsigned(colsplit::intermediate/256),1,routes.count),256,0,stream>>>(
  routes,base,s,static_cast<const __nv_bfloat16*>(nvfp4_colsplit_m1_staging(workspace,routes.count)));
 auto result=cudaGetLastError();if(result!=cudaSuccess)return result;
 // Full 2304-element rows on both ranks: the W2 codes, scales and error flags
 // are exactly today's.
 batch_quantize<false><<<dim3(2,1,routes.count),128,0,stream>>>(
  static_cast<const __nv_bfloat16*>(nullptr),routes,base,s,layout(128,2304));
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 const dim3 grid(unsigned(colsplit::down_rows/32),1,routes.count);
 if(grouped_mma_enabled()){
  if((result=colsplit_grouped_configured())!=cudaSuccess)return result;
  batch_grouped<false><<<grid,128,kGroupedSmem,stream>>>(routes,base,s);
 }else
  batch_mma<false><<<grid,128,0,stream>>>(routes,base,s);
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 colsplit_combine<<<unsigned(colsplit::down_rows/256),256,0,stream>>>(routes,base,s,partial,nonfinite);
 return cudaGetLastError();
}
cudaError_t nvfp4_swiglu(const __nv_bfloat16* gate,const __nv_bfloat16* up,
                         __nv_bfloat16* output,int count,cudaStream_t stream){
 if(!gate||!up||!output||count<1)return cudaErrorInvalidValue;
 swiglu_kernel<false><<<(count+255)/256,256,0,stream>>>(gate,up,nullptr,output,count,0);
 return cudaGetLastError();
}
cudaError_t nvfp4_weighted_swiglu(const __nv_bfloat16* gate,const __nv_bfloat16* up,
 const float* weight,__nv_bfloat16* output,int count,cudaStream_t stream){
 if(!gate||!up||!weight||!output||count<1)return cudaErrorInvalidValue;
 swiglu_kernel<false><<<(count+255)/256,256,0,stream>>>(gate,up,weight,output,count,0);
 return cudaGetLastError();
}
cudaError_t nvfp4_row_weighted_swiglu(const __nv_bfloat16* gate,const __nv_bfloat16* up,
 const float* route_weights,__nv_bfloat16* output,int rows,int columns,cudaStream_t stream){
 if(!gate||!up||!route_weights||!output||rows<1||rows>512||columns<1||columns>5120)
   return cudaErrorInvalidValue;
 const int count=rows*columns;
 swiglu_kernel<true><<<(count+255)/256,256,0,stream>>>(gate,up,route_weights,output,count,columns);
 return cudaGetLastError();
}
cudaError_t nvfp4_accumulate(const __nv_bfloat16* input,float* output,
                             const float* weight,int rows,int hidden,cudaStream_t stream){
 if(!input||!output||rows<1||hidden<1)return cudaErrorInvalidValue;
 accumulate_kernel<<<(rows*hidden+255)/256,256,0,stream>>>(input,output,weight,rows,hidden);
 return cudaGetLastError();
}
cudaError_t nvfp4_add_fp32(const float* source,float* destination,int count,cudaStream_t stream){
 if(!source||!destination||count<1)return cudaErrorInvalidValue;
 add_fp32_kernel<<<(count+255)/256,256,0,stream>>>(source,destination,count);
 return cudaGetLastError();
}
cudaError_t nvfp4_check_finite(const float* values,int count,int* flag,cudaStream_t stream){
 if(!values||!flag||count<1)return cudaErrorInvalidValue;
 finite_kernel<<<(count+255)/256,256,0,stream>>>(values,count,flag);
 return cudaGetLastError();
}
}
