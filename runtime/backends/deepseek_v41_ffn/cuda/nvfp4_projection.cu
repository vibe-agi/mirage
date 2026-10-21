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
#include <algorithm>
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
struct GatheredQuantizationView {
 const float* input_scale;
 unsigned char* codes;
 unsigned char* scales;
 int* error;
};
__global__ void quantize_gathered_pair(const __nv_bfloat16* in,int rows,int k,
 GatheredQuantizationView first,GatheredQuantizationView second,
 typename Mainloop::LayoutSFA sf,const int* row_indices,int input_rows) {
 const int block=blockIdx.x*blockDim.x+threadIdx.x;
 const auto view=blockIdx.y==0?first:second;
 if(block<rows*(k/16))
  quantize_group(in,block,k,view.input_scale,view.codes,view.scales,view.error,sf,row_indices,input_rows);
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
// GB10 / SM121 opt-in dynamic smem ceiling (cudaDevAttrMaxSharedMemoryPerBlockOptin).
// Stages=2×Steps=32 needs ~121 KiB and launch-faults above this.
constexpr int kSm121MaxDynamicSmem=101376;
static_assert(kGroupedSmem<=kSm121MaxDynamicSmem,"grouped smem exceeds SM121 opt-in");
template<int Bytes>
__device__ __forceinline__ void cp_async_ca(void* smem,const void* gmem){
 const unsigned s=static_cast<unsigned>(__cvta_generic_to_shared(smem));
 asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(s),"l"(gmem),"n"(Bytes));
}
template<int Bytes,int Steps=kGroupedSteps,int Stages=kGroupedStages>
__device__ void grouped_mma_body(const unsigned char* a,const unsigned char* sa,
 Nvfp4ProjectionView w,int rows,__nv_bfloat16* out,const int* error){
 constexpr int ColStride=Steps*32+16;
 constexpr int W=32*ColStride,S=Steps*128,A=16*Steps*32,AS=Steps*16*16;
 constexpr int Stage=W+S+A+AS;
 extern __shared__ __align__(16) unsigned char smem[];
 const int blk=blockIdx.x/4,r8=blockIdx.x%4;
 const int tid=threadIdx.x,lane=tid%32,warp=tid/32,quad=lane%4,group=lane/4;
 const int col=blk*128+32*warp+8*r8,row=blockIdx.y*16+group;
 const int row0=blockIdx.y*16,valid=min(16,rows-row0);
 const int span=w.k/2,total_steps=w.k/64,chunks=(total_steps+Steps-1)/Steps;
 const auto* b=static_cast<const unsigned char*>(w.weight);
 const auto* sb=static_cast<const unsigned char*>(w.block_scale)+size_t(blk)*total_steps*512+r8*128;
 auto load=[&](int chunk){
  unsigned char* stage=smem+(chunk%Stages)*Stage;
  const int steps=min(Steps,total_steps-chunk*Steps),per_col=steps*32/Bytes;
  for(int i=tid;i<32*per_col;i+=128){
   const int c=i/per_col,part=i%per_col,column=blk*128+32*(c/8)+8*r8+c%8;
   cp_async_ca<Bytes>(stage+c*ColStride+part*Bytes,b+size_t(column)*span+chunk*(Steps*32)+part*Bytes);
  }
  for(int i=tid;i<steps*128/Bytes;i+=128){
   const int s=i/(128/Bytes),part=i%(128/Bytes);
   cp_async_ca<Bytes>(stage+W+s*128+part*Bytes,sb+size_t(chunk*Steps+s)*512+part*Bytes);
  }
  // Packed A and its physical scales live in the 256-B aligned workspace.
  for(int i=tid;i<valid*steps*2;i+=128){
   const int r=i/(steps*2),part=i%(steps*2);
   cp_async_ca<16>(stage+W+S+r*(Steps*32)+part*16,a+size_t(row0+r)*span+chunk*(Steps*32)+part*16);
  }
  for(int i=tid;i<valid*steps;i+=128){
   const int r=i/steps,s=i%steps;
   cp_async_ca<16>(stage+W+S+A+(s*16+r)*16,sa+(scale_at(row0+r,(chunk*Steps+s)*4,w.k)&~size_t(15)));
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
  // Stages>1: prefetch next into the other buffer before compute. Stages==1:
  // compute first, then load next (same buffer; prefetch would race).
  if constexpr(Stages>1){
   if(c+1<chunks)load(c+1);
   asm volatile("cp.async.commit_group;\n" ::);
  }
  const unsigned char* stage=smem+(c%Stages)*Stage;
  const unsigned char* mine=stage+(warp*8+group)*ColStride+quad*4;
  const unsigned char* sw=stage+W+group*16+warp*4;
  const unsigned char* ar=stage+W+S;
  const unsigned char* as=ar+A;
  const int steps=min(Steps,total_steps-c*Steps);
  #pragma unroll 4
  for(int s=0;s<steps;++s){
   const int r0=group,r1=group+8,off=s*32+quad*4;
   unsigned a0=r0<valid?*reinterpret_cast<const unsigned*>(ar+r0*(Steps*32)+off):0;
   unsigned a1=r1<valid?*reinterpret_cast<const unsigned*>(ar+r1*(Steps*32)+off):0;
   unsigned a2=r0<valid?*reinterpret_cast<const unsigned*>(ar+r0*(Steps*32)+off+16):0;
   unsigned a3=r1<valid?*reinterpret_cast<const unsigned*>(ar+r1*(Steps*32)+off+16):0;
   unsigned b0=*reinterpret_cast<const unsigned*>(mine+s*32),b1=*reinterpret_cast<const unsigned*>(mine+s*32+16);
   unsigned sfa=lr<valid?*reinterpret_cast<const unsigned*>(as+(s*16+lr)*16+sr_word):0;
   unsigned sfb=*reinterpret_cast<const unsigned*>(sw+s*128);
   Atom::fma(d0,d1,d2,d3,a0,a1,a2,a3,b0,b1,d0,d1,d2,d3,sfa,sfb);
  }
  __syncthreads();
  if constexpr(Stages==1){
   if(c+1<chunks){
    load(c+1);
    asm volatile("cp.async.commit_group;\n" ::);
   }
  }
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
                              const float* weight,__nv_bfloat16* output,int count,int columns,int output_stride){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<count) output[RowWeighted?(i/columns)*output_stride+i%columns:i]=
  weighted_activation(gate[i],up[i],weight?weight[RowWeighted?i/columns:0]:1.f);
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
// Colsplit block of rank `rank` in a `world`-way split: the full view's format
// with N = the rank's rows (nvfp4_colsplit.hpp colsplit_n; world 2 is
// colsplit2). Each output column keeps its 128-column tile position, so the
// batch kernels below run its full-block arithmetic; their outputs are
// compact rank rows.
__host__ __device__ Nvfp4ProjectionView colsplit_block_view(const void* block,unsigned world,unsigned rank,int projection){
 namespace n=colsplit_n;
 const auto* base=static_cast<const unsigned char*>(block);
 const auto p=std::size_t(projection);
 return {base+n::projection_offset(p,world,rank),base+n::scale_offset(p,world,rank),
  reinterpret_cast<const float*>(base+n::weight_scale_2_offset(p,world,rank)),
  reinterpret_cast<const float*>(base+n::input_scale_offset(p,world,rank)),
  int(n::projection_rows(p,world,rank)),int(n::projection_k(p))};
}
__device__ Nvfp4ProjectionView batch_view(Nvfp4ColsplitBatchM1 routes,int route,int projection){
 return colsplit_block_view(routes.blocks[route],routes.world,routes.rank,projection);
}
// The routed fold over this rank's down rows: G_g sequential from +0 over
// routes [group_end[g-1], group_end[g]) of value(route), y = fl(..fl(G_0+G_1)..+G_{world-1}).
template<class Value>
__device__ __forceinline__ float colsplit_fold(const unsigned* group_end,unsigned world,Value value,bool* bad){
 float y=0.f;unsigned begin=0;
 for(unsigned g=0;g<world;++g){
  float sum=0.f;
  for(unsigned r=begin;r<group_end[g];++r) sum=__fadd_rn(sum,value(r));
  begin=group_end[g];
  *bad=*bad||!isfinite(sum);
  y=g==0?sum:__fadd_rn(y,sum);
 }
 return y;
}
// Staging column i (< 2304) of route row `row`: rank_of(i)'s part.
__device__ __forceinline__ size_t colsplit_stage_at(unsigned world,unsigned rows,unsigned row,int i){
 namespace n=colsplit_n;
 const unsigned r=n::up_rank_of(world,size_t(i));
 return (size_t(r)*rows+row)*n::up_stride(world)+(size_t(i)-n::up_begin(world,r));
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
// Colsplit glue. Gate/up/down hold compact rank rows ([route][up_rows] and
// [route][down_rows]); the activation parts travel through the rank-major
// staging [rank][rows][up_stride] that the caller all-gathers between the phases.
__global__ void colsplit_swiglu(Nvfp4ColsplitBatchM1 routes,const float* weights,const unsigned char* base,
 BatchSpace s,__nv_bfloat16* staging){
 namespace n=colsplit_n;
 const int width=int(n::up_rows(routes.world,routes.rank));
 const int route=blockIdx.z,i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<width){
  const auto* gate=reinterpret_cast<const __nv_bfloat16*>(base+s.gate)+route*width;
  const auto* up=reinterpret_cast<const __nv_bfloat16*>(base+s.up)+route*width;
  const unsigned rows=routes.count+routes.shared_row;
  staging[(size_t(routes.rank)*rows+route)*n::up_stride(routes.world)+i]=
   weighted_activation(gate[i],up[i],weights[routes.ordinals[route]]);
 }
}
__global__ void colsplit_permute(Nvfp4ColsplitBatchM1 routes,unsigned char* base,BatchSpace s,
 const __nv_bfloat16* staging){
 constexpr int k=int(colsplit_n::intermediate);
 const int route=blockIdx.z,i=blockIdx.x*blockDim.x+threadIdx.x;
 // One writer per route resets this down projection's scratch before the
 // same-stream quantization. A previous token's NaN must not poison this one;
 // the caller's separate sticky nonfinite flag is preserved.
 if(i==0) reinterpret_cast<int*>(base)[3*route+1]=0;
 if(i<k) reinterpret_cast<__nv_bfloat16*>(base+s.activation)[size_t(route)*k+i]=
  staging[colsplit_stage_at(routes.world,routes.count+routes.shared_row,unsigned(route),i)];
}
// G_g are the official EP-world owners' partials (routes with expert id in
// group g, each in expert order from +0); their fold is the TP reduction
// (world 2: today's FP32 all-reduce A + B). Each G_g is checked like the
// owner partial it replaces.
__global__ void colsplit_combine(Nvfp4ColsplitBatchM1 routes,const unsigned char* base,BatchSpace s,
 float* partial,int* nonfinite){
 const int n=int(colsplit_n::down_rows(routes.world));
 const int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n){
  const auto* down=reinterpret_cast<const __nv_bfloat16*>(base+s.down);
  bool bad=false;
  const float y=colsplit_fold(routes.group_end,routes.world,
   [&](unsigned r){return __bfloat162float(down[r*n+i]);},&bad);
  if(nonfinite&&bad) atomicExch(nonfinite,1);
  partial[routes.rank*n+i]=y;
 }
}
// Fused shared Expert (world 4): the glue SwiGLU (glue.cu deepseek_v41_swiglu,
// same expressions and no fast math) of this rank's rows into staging row
// `count`; then the full row rebuilt from every rank's part.
__device__ __forceinline__ float shared_plain_swiglu(float gate,float up){
 const float gate_value=fminf(gate,10.0F);
 const float up_value=fminf(fmaxf(up,-10.0F),10.0F);
 return (gate_value/(1.0F+expf(-gate_value)))*up_value;
}
__global__ void colsplit_shared_swiglu_kernel(const __nv_bfloat16* gate,const __nv_bfloat16* up,
 Nvfp4ColsplitBatchM1 routes,__nv_bfloat16* staging){
 namespace n=colsplit_n;
 const int width=int(n::shared_up_rows(routes.world)),i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=width)return;
 const unsigned rows=routes.count+1;
 staging[(size_t(routes.rank)*rows+routes.count)*n::up_stride(routes.world)+i]=
  __float2bfloat16_rn(shared_plain_swiglu(__bfloat162float(gate[i]),__bfloat162float(up[i])));
}
__global__ void colsplit_shared_row_kernel(Nvfp4ColsplitBatchM1 routes,const __nv_bfloat16* staging,
 __nv_bfloat16* row){
 namespace n=colsplit_n;
 const int width=int(n::shared_up_rows(routes.world)),i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=int(n::intermediate))return;
 const unsigned rows=routes.count+1,r=unsigned(i/width);
 row[i]=staging[(size_t(r)*rows+routes.count)*n::up_stride(routes.world)+i%width];
}
__global__ void colsplit_unpack_kernel(const float* pack,unsigned world,float* partial,__nv_bfloat16* shared){
 namespace n=colsplit_n;
 const int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=int(n::hidden))return;
 const int width=int(n::down_rows(world)),r=i/width,c=i%width;
 const float* part=pack+size_t(r)*n::output_words(world,shared!=nullptr);
 partial[i]=part[c];
 if(shared) shared[i]=reinterpret_cast<const __nv_bfloat16*>(part+width)[c];
}
__global__ void add_fp32_kernel(const float* source,float* destination,int count){
 int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<count) destination[i]+=source[i];
}
__global__ void finite_kernel(const float* values,int count,int* flag){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<count && !isfinite(values[i])) atomicExch(flag,1);
}
cudaError_t project_quantized(int rows,Nvfp4ProjectionView w,__nv_bfloat16* output,
 unsigned char* base,Space s,cudaStream_t stream) {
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
 return project_quantized(rows,w,output,base,s,stream);
}
std::size_t nvfp4_projection_gathered_pair_workspace_bytes(int rows,int n,int k) {
 if(rows<17||rows>512||n!=1152||k!=5120)return 0;
 const auto s=space(rows,n,k);
 return align256(s.total)+s.total;
}
cudaError_t nvfp4_project_gathered_pair(const __nv_bfloat16* input,int input_rows,
 const int* row_indices,int rows,Nvfp4ProjectionView first,__nv_bfloat16* first_output,
 Nvfp4ProjectionView second,__nv_bfloat16* second_output,void* workspace,size_t bytes,cudaStream_t stream) {
 const auto needed=nvfp4_projection_gathered_pair_workspace_bytes(rows,first.n,first.k);
 if(!needed||second.n!=first.n||second.k!=first.k)return cudaErrorNotSupported;
 const auto aligned=[](const void* p,size_t alignment){return p&&reinterpret_cast<uintptr_t>(p)%alignment==0;};
 const auto descriptor_valid=[&](Nvfp4ProjectionView w){
  return w.weight&&w.block_scale&&
         aligned(w.weight_scale_2,alignof(float))&&aligned(w.input_scale,alignof(float));
 };
 if(!aligned(input,alignof(__nv_bfloat16))||input_rows<1||!aligned(row_indices,alignof(int))||
    !aligned(first_output,alignof(__nv_bfloat16))||!aligned(second_output,alignof(__nv_bfloat16))||
    !aligned(workspace,256)||bytes<needed||!descriptor_valid(first)||!descriptor_valid(second))
  return cudaErrorInvalidValue;
 if(!aligned(first.weight,16)||!aligned(first.block_scale,16)||
    !aligned(second.weight,16)||!aligned(second.block_scale,16))return cudaErrorNotSupported;
 const auto first_space=space(rows,first.n,first.k),second_space=space(rows,second.n,second.k);
 auto* first_base=static_cast<unsigned char*>(workspace);
 auto* second_base=first_base+align256(first_space.total);
 // All descriptor and selected-GEMM checks precede either clear. Unsupported
 // operands can therefore use the old sequential path without partial work.
 const auto first_args=arguments(padded(rows),first.n,first.k,first_base,first_base+first_space.s,
                                 first.weight,first.block_scale,first_base+first_space.d);
 const auto second_args=arguments(padded(rows),second.n,second.k,second_base,second_base+second_space.s,
                                  second.weight,second.block_scale,second_base+second_space.d);
 if(Gemm::can_implement(first_args)!=cutlass::Status::kSuccess||
    Gemm::can_implement(second_args)!=cutlass::Status::kSuccess)return cudaErrorNotSupported;
 auto result=cudaMemsetAsync(first_base,0,first_space.error+sizeof(int),stream);
 if(result!=cudaSuccess)return result;
 result=cudaMemsetAsync(second_base,0,second_space.error+sizeof(int),stream);
 if(result!=cudaSuccess)return result;
 quantize_gathered_pair<<<dim3((rows*(first.k/16)+127)/128,2),128,0,stream>>>(input,rows,first.k,
  {first.input_scale,first_base,first_base+first_space.s,reinterpret_cast<int*>(first_base+first_space.error)},
  {second.input_scale,second_base,second_base+second_space.s,reinterpret_cast<int*>(second_base+second_space.error)},
  layout(padded(rows),first.k),row_indices,input_rows);
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 result=project_quantized(rows,first,first_output,first_base,first_space,stream);
 if(result!=cudaSuccess)return result;
 return project_quantized(rows,second,second_output,second_base,second_space,stream);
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
// Rows of one staging slot per rank: six routes, plus the shared row at world 4.
unsigned colsplit_staging_rows(unsigned world){return world==4?7U:6U;}
cudaError_t colsplit_admit(const Nvfp4ColsplitBatchM1& routes,const void* workspace,size_t bytes){
 if(!workspace||!colsplit_n::valid_world(routes.world)||routes.count<1||routes.count>6||
    routes.rank>=routes.world||routes.shared_row>(routes.world==4?1U:0U)||
    reinterpret_cast<uintptr_t>(workspace)%256)return cudaErrorInvalidValue;
 for(unsigned g=0;g<routes.world;++g)
  if(routes.group_end[g]>routes.count||(g>0&&routes.group_end[g]<routes.group_end[g-1]))return cudaErrorInvalidValue;
 if(routes.group_end[routes.world-1]!=routes.count)return cudaErrorInvalidValue;
 for(unsigned r=0;r<routes.count;++r)
  if(!routes.blocks[r]||reinterpret_cast<uintptr_t>(routes.blocks[r])%colsplit_n::alignment||routes.ordinals[r]>=6)
   return cudaErrorInvalidValue;
 if(nvfp4_scale_bytes(128,5120)!=40'960||nvfp4_scale_bytes(128,2304)!=18'432)return cudaErrorNotSupported;
 const auto total=nvfp4_colsplit_m1_workspace_bytes(routes.world);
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
std::size_t nvfp4_colsplit_m1_staging_stride(unsigned world){
 if(!colsplit_n::valid_world(world))return 0;
 return align256(size_t(world)*colsplit_staging_rows(world)*colsplit_n::up_stride(world)*sizeof(__nv_bfloat16));
}
std::size_t nvfp4_colsplit_m1_workspace_bytes(unsigned world){
 return colsplit_staging_offset()+nvfp4_colsplit_m1_staging_stride(world);
}
void* nvfp4_colsplit_m1_staging(void* workspace,unsigned world,unsigned token_slot){
 if(!workspace||!colsplit_n::valid_world(world)||token_slot>=16)return nullptr;
 return static_cast<unsigned char*>(workspace)+colsplit_staging_offset()+
        std::size_t{token_slot}*nvfp4_colsplit_m1_staging_stride(world);
}
cudaError_t nvfp4_colsplit_m1_up(const __nv_bfloat16* hidden,const float* route_weights,
 Nvfp4ColsplitBatchM1 routes,void* workspace,size_t bytes,cudaStream_t stream,void* staging){
 if(!hidden||!route_weights)return cudaErrorInvalidValue;
 if(const auto admitted=colsplit_admit(routes,workspace,bytes);admitted!=cudaSuccess)return admitted;
 auto* stage=static_cast<__nv_bfloat16*>(
  staging?staging:nvfp4_colsplit_m1_staging(workspace,routes.world,0));
 if(stage==nullptr)return cudaErrorInvalidValue;
 if(reinterpret_cast<unsigned char*>(stage)+nvfp4_colsplit_m1_staging_stride(routes.world)>
    static_cast<unsigned char*>(workspace)+(bytes-256))
  return cudaErrorInvalidValue;
 const auto s=batch_space();
 auto* base=static_cast<unsigned char*>(workspace);
 // All 18 error flags start clear here; _down's W2 quantization sets its own.
 auto result=cudaMemsetAsync(base,0,18*sizeof(int),stream);if(result!=cudaSuccess)return result;
 batch_quantize<true><<<dim3(3,1,2*routes.count),128,0,stream>>>(hidden,routes,base,s,layout(128,5120));
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 const unsigned width=unsigned(colsplit_n::up_rows(routes.world,routes.rank));
 const dim3 grid(width/32,1,2*routes.count);
 if(grouped_mma_enabled()){
  if((result=colsplit_grouped_configured())!=cudaSuccess)return result;
  batch_grouped<true><<<grid,128,kGroupedSmem,stream>>>(routes,base,s);
 }else
  batch_mma<true><<<grid,128,0,stream>>>(routes,base,s);
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 colsplit_swiglu<<<dim3((width+255)/256,1,routes.count),256,0,stream>>>(
  routes,route_weights,base,s,stage);
 return cudaGetLastError();
}
namespace {
// Up-only space for T tokens (gate/up halves); lives after M1 staging so the
// fixed 5.5 MiB M1 batch_space + staging layout stays intact for m1_down.
BatchSpace batch_space_up(int tokens){
 BatchSpace s{};size_t at=0;
 auto reserve=[&](size_t bytes){const auto offset=at;at+=align256(bytes);return offset;};
 const int t=tokens;
 reserve(size_t(t)*6*2*sizeof(int));  // per-(token,route,proj) error flags at +0
 s.gate_a=reserve(size_t(t)*12*128*5120/2);s.gate_s=reserve(size_t(t)*12*nvfp4_scale_bytes(128,5120));
 s.down_a=0;s.down_s=0;
 s.gate=reserve(size_t(t)*6*2304*2);s.up=reserve(size_t(t)*6*2304*2);
 s.activation=0;s.down=0;s.total=at;return s;
}
struct SpanUp {
 Nvfp4ColsplitBatchM1 tok[8];
 unsigned rows;
 unsigned count;
};
__device__ Nvfp4ProjectionView span_view(SpanUp b,int token,int route,int projection){
 return batch_view(b.tok[token],route,projection);
}
__global__ void span_quantize(const __nv_bfloat16* hidden,int hidden_stride,SpanUp b,
 unsigned char* base,BatchSpace s,typename Mainloop::LayoutSFA sf){
 // z: [token][route][w1|w3] → token*(2*count) + route*2 + (0|1)
 const int z=blockIdx.z,per=int(b.count)*2,token=z/per,local=z%per;
 const int route=local/2,projection=local%2==0?0:2;
 const auto w=span_view(b,token,route,projection);
 const int block=blockIdx.x*blockDim.x+threadIdx.x;
 if(block>=w.k/16)return;
 const auto* input=hidden+size_t(token)*hidden_stride;
 auto* a=base+s.gate_a+size_t(z)*128*w.k/2;
 auto* sa=base+s.gate_s+size_t(z)*128*w.k/16;
 quantize_group(input,block,w.k,w.input_scale,a,sa,reinterpret_cast<int*>(base)+z,sf,nullptr,1);
}
__global__ void __launch_bounds__(128) span_grouped(SpanUp b,unsigned char* base,BatchSpace s){
 const int z=blockIdx.z,per=int(b.count)*2,token=z/per,local=z%per;
 const int route=local/2,projection=local%2==0?0:2;
 const auto w=span_view(b,token,route,projection);
 const auto* a=base+s.gate_a+size_t(z)*128*w.k/2;
 const auto* sa=base+s.gate_s+size_t(z)*128*w.k/16;
 auto* output=reinterpret_cast<__nv_bfloat16*>(base+(projection==0?s.gate:s.up))+
              (size_t(token)*b.count+route)*w.n;
 grouped_mma_body<16>(a,sa,w,1,output,reinterpret_cast<const int*>(base)+z);
}
__global__ void span_swiglu(SpanUp b,const float* weights,int weight_stride,const unsigned char* base,
 BatchSpace s,__nv_bfloat16* staging0,size_t staging_stride){
 const auto& t0=b.tok[0];
 const int n=int(colsplit_n::up_rows(t0.world,t0.rank)),stride=int(colsplit_n::up_stride(t0.world));
 const int z=blockIdx.z,token=z/int(b.count),route=z%int(b.count);
 const int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 const auto* gate=reinterpret_cast<const __nv_bfloat16*>(base+s.gate)+(size_t(token)*b.count+route)*n;
 const auto* up=reinterpret_cast<const __nv_bfloat16*>(base+s.up)+(size_t(token)*b.count+route)*n;
 auto* stage=staging0+size_t(token)*staging_stride;
 stage[(size_t(b.tok[token].rank)*b.count+route)*stride+i]=
  weighted_activation(gate[i],up[i],weights[size_t(token)*weight_stride+b.tok[token].ordinals[route]]);
}
}  // namespace
cudaError_t nvfp4_colsplit_span_up(const __nv_bfloat16* hidden,int hidden_stride,
 const float* route_weights,int weight_stride,const Nvfp4ColsplitBatchM1* batches,int tokens,
 void* workspace,size_t bytes,cudaStream_t stream,void* const* staging_rows){
 if(!hidden||!route_weights||!batches||!workspace||!staging_rows||tokens<1||tokens>8)
  return cudaErrorInvalidValue;
 SpanUp b{};b.rows=unsigned(tokens);b.count=batches[0].count;
 if(b.count<1||b.count>6)return cudaErrorInvalidValue;
 for(int t=0;t<tokens;++t){
  if(batches[t].count!=b.count||batches[t].rank!=batches[0].rank||batches[t].world!=batches[0].world||
     batches[t].shared_row!=0)
   return cudaErrorInvalidValue;
  if(const auto admitted=colsplit_admit(batches[t],workspace,bytes);admitted!=cudaSuccess)return admitted;
  if(staging_rows[t]==nullptr)return cudaErrorInvalidValue;
  b.tok[t]=batches[t];
 }
 const unsigned world=batches[0].world,width=unsigned(colsplit_n::up_rows(world,batches[0].rank));
 // Staging occupies [offset, offset+tokens*stride); MMA follows it.
 const auto staging_bytes=size_t(tokens)*nvfp4_colsplit_m1_staging_stride(world);
 const auto s=batch_space_up(tokens);
 auto* mma=static_cast<unsigned char*>(workspace)+colsplit_staging_offset()+staging_bytes;
 if(size_t(mma-static_cast<unsigned char*>(workspace))+s.total+256>bytes)return cudaErrorInvalidValue;
 if(reinterpret_cast<uintptr_t>(mma)%256)return cudaErrorInvalidValue;
 auto* staging0=static_cast<__nv_bfloat16*>(staging_rows[0]);
 const size_t staging_stride=
  nvfp4_colsplit_m1_staging_stride(world)/sizeof(__nv_bfloat16);
 for(int t=1;t<tokens;++t)
  if(static_cast<__nv_bfloat16*>(staging_rows[t])!=staging0+size_t(t)*staging_stride)
   return cudaErrorInvalidValue;
 auto result=cudaMemsetAsync(mma,0,size_t(tokens)*b.count*2*sizeof(int),stream);
 if(result!=cudaSuccess)return result;
 const dim3 qgrid(unsigned((5120/16+127)/128),1,unsigned(tokens)*b.count*2);
 span_quantize<<<qgrid,128,0,stream>>>(hidden,hidden_stride,b,mma,s,layout(128,5120));
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 static const cudaError_t span_grouped_cfg=[] {
  return cudaFuncSetAttribute(span_grouped,cudaFuncAttributeMaxDynamicSharedMemorySize,kGroupedSmem);
 }();
 if(span_grouped_cfg!=cudaSuccess)return span_grouped_cfg;
 const dim3 ggrid(width/32,1,unsigned(tokens)*b.count*2);
 span_grouped<<<ggrid,128,kGroupedSmem,stream>>>(b,mma,s);
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 span_swiglu<<<dim3((width+255)/256,1,unsigned(tokens)*b.count),256,0,stream>>>(
  b,route_weights,weight_stride,mma,s,staging0,staging_stride);
 return cudaGetLastError();
}
namespace {
// Unique-expert span up: z indexes experts×{W1,W3}; each CTA loads W once and
// runs grouped_mma over the m tokens that hit that expert (pad ≤8).
constexpr int kMxExperts=48,kMxPad=8;
// Device-visible slot layout (256-B aligned; matches nvfp4_scale_bytes(128,5120)=40960).
constexpr size_t kMxA=327680,kMxS=40960,kMxOut=kMxA+kMxS;
constexpr size_t kMxSlot=kMxOut+18432;  // + align256(8*1152*2)
struct SpanMx {
 const void* blocks[kMxExperts]{};
 unsigned char m[kMxExperts]{};
 unsigned char tok[kMxExperts][kMxPad]{};
 unsigned char route[kMxExperts][kMxPad]{};
 unsigned char ordinal[kMxExperts][kMxPad]{};
 unsigned char group_end[kMxPad][4]{};  // per-token routed group ends (down combine)
 unsigned n{};
 unsigned rank{};
 unsigned world{};
 unsigned rows{};   // token count (down)
 unsigned count{};  // topk / routes per token
};
__device__ Nvfp4ProjectionView mx_view(const SpanMx& b,const void* block,int projection){
 return colsplit_block_view(block,b.world,b.rank,projection);
}
size_t mx_slot_bytes(){return kMxSlot;}
size_t mx_workspace_bytes(unsigned n_experts){
 return align256(size_t(n_experts)*2*sizeof(int))+size_t(n_experts)*2*kMxSlot;
}
// Per-(expert,proj) quantize: each work item is (row, group). Hidden rows are
// addressed by token id (hidden_stride==k); codes/scales use packed row order.
__global__ void span_mx_quantize2(const __nv_bfloat16* hidden,int hidden_stride,SpanMx b,
 int* flags,unsigned char* slots,typename Mainloop::LayoutSFA sf){
 const int z=blockIdx.z,expert=z/2,projection=z%2==0?0:2;
 if(expert>=int(b.n))return;
 const int m=b.m[expert];
 const auto w=mx_view(b,b.blocks[expert],projection);
 const int work=blockIdx.x*blockDim.x+threadIdx.x;
 if(work>=m*(w.k/16))return;
 const int row=work/(w.k/16),group=work%(w.k/16);
 auto* slot=slots+size_t(z)*kMxSlot;
 auto* a=slot;
 auto* sa=slot+kMxA;
 const auto* in=hidden+size_t(b.tok[expert][row])*hidden_stride;
 float vals[16],maximum=0.f;bool bad=!isfinite(*w.input_scale)||*w.input_scale<=0.f;
 for(int i=0;i<16;++i){
  vals[i]=__bfloat162float(in[group*16+i]);
  bad|=!isfinite(vals[i]);maximum=fmaxf(maximum,fabsf(vals[i]));
 }
 if(bad){atomicExch(flags+z,1);maximum=0.f;}
 float scale=bad?0.f:fminf(448.f,__fdiv_rn(__fdiv_rn(maximum,6.f),*w.input_scale));
 __nv_fp8_e4m3 s(scale);float decode=static_cast<float>(s);
 sa[sf(make_coord(row,group*16,0))]=s.__x;
 float encode=decode>0.f?__fdiv_rn(1.f,__fmul_rn(decode,*w.input_scale)):0.f;
 for(int i=0;i<8;++i){
  float2 v=make_float2(bad?0.f:__fmul_rn(vals[2*i],encode),bad?0.f:__fmul_rn(vals[2*i+1],encode));
  a[(row*(w.k/16)+group)*8+i]=__nv_cvt_float2_to_fp4x2(v,__NV_E2M1,cudaRoundNearest);
 }
}
__global__ void __launch_bounds__(128) span_mx_grouped(SpanMx b,int* flags,unsigned char* slots){
 const int z=blockIdx.z,expert=z/2,projection=z%2==0?0:2;
 if(expert>=int(b.n))return;
 const int m=b.m[expert];
 const auto w=mx_view(b,b.blocks[expert],projection);
 auto* slot=slots+size_t(z)*kMxSlot;
 const auto* a=slot;
 const auto* sa=slot+kMxA;
 auto* output=reinterpret_cast<__nv_bfloat16*>(slot+kMxOut);
 grouped_mma_body<16>(a,sa,w,m,output,flags+z);
}
__global__ void span_mx_swiglu(SpanMx b,const float* weights,int weight_stride,
 unsigned char* slots,__nv_bfloat16* staging0,size_t staging_stride){
 const int n=int(colsplit_n::up_rows(b.world,b.rank)),stride=int(colsplit_n::up_stride(b.world));
 const int expert=blockIdx.z;
 if(expert>=int(b.n))return;
 const int m=b.m[expert];
 const int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 const auto* gate=reinterpret_cast<const __nv_bfloat16*>(slots+size_t(expert*2)*kMxSlot+kMxOut);
 const auto* up=reinterpret_cast<const __nv_bfloat16*>(slots+size_t(expert*2+1)*kMxSlot+kMxOut);
 for(int row=0;row<m;++row){
  const int token=b.tok[expert][row];
  const int route=b.route[expert][row];
  const float w=weights[size_t(token)*weight_stride+b.ordinal[expert][row]];
  auto* stage=staging0+size_t(token)*staging_stride;
  stage[(size_t(b.rank)*6+route)*stride+i]=weighted_activation(gate[row*n+i],up[row*n+i],w);
 }
}
}  // namespace
cudaError_t nvfp4_colsplit_span_up_mx(const __nv_bfloat16* hidden,int hidden_stride,
 const float* route_weights,int weight_stride,const Nvfp4ColsplitBatchM1* batches,int tokens,
 const int* expert_ids,int topk,void* workspace,size_t bytes,cudaStream_t stream,
 void* const* staging_rows){
 if(!hidden||!route_weights||!batches||!expert_ids||!workspace||!staging_rows||
    tokens<1||tokens>8||topk!=6)
  return cudaErrorInvalidValue;
 SpanMx b{};
 b.rank=batches[0].rank;
 b.world=batches[0].world;
 // Build unique-expert hit lists (host); no device sync.
 int hit_count[384]{};
 int hit_experts[kMxExperts]{};
 int n_experts=0;
 unsigned char tok[384][kMxPad]{},route[384][kMxPad]{},ordinal[384][kMxPad]{};
 for(int t=0;t<tokens;++t){
  if(batches[t].count!=unsigned(topk)||batches[t].rank!=b.rank||batches[t].world!=b.world||batches[t].shared_row!=0)
   return cudaErrorInvalidValue;
  if(const auto admitted=colsplit_admit(batches[t],workspace,bytes);admitted!=cudaSuccess)
   return admitted;
  if(staging_rows[t]==nullptr)return cudaErrorInvalidValue;
  for(int r=0;r<topk;++r){
   const int e=expert_ids[t*topk+r];
   if(e<0||e>=384)return cudaErrorInvalidValue;
   if(hit_count[e]==0){
    if(n_experts>=kMxExperts)return cudaErrorInvalidValue;
    hit_experts[n_experts++]=e;
   }
   if(hit_count[e]>=kMxPad)return cudaErrorInvalidValue;
   const int slot=hit_count[e]++;
   tok[e][slot]=static_cast<unsigned char>(t);
   route[e][slot]=static_cast<unsigned char>(r);
   ordinal[e][slot]=static_cast<unsigned char>(batches[t].ordinals[r]);
  }
 }
 if(n_experts<1)return cudaErrorInvalidValue;
 std::sort(hit_experts,hit_experts+n_experts);
 b.n=unsigned(n_experts);
 for(int i=0;i<n_experts;++i){
  const int e=hit_experts[i];
  b.m[i]=static_cast<unsigned char>(hit_count[e]);
  for(int j=0;j<hit_count[e];++j){
   b.tok[i][j]=tok[e][j];
   b.route[i][j]=route[e][j];
   b.ordinal[i][j]=ordinal[e][j];
  }
  const int t0=b.tok[i][0],r0=b.route[i][0];
  b.blocks[i]=batches[t0].blocks[r0];
  if(b.blocks[i]==nullptr)return cudaErrorInvalidValue;
 }
 if(mx_slot_bytes()!=kMxSlot||nvfp4_scale_bytes(128,5120)!=kMxS)return cudaErrorNotSupported;
 const auto staging_bytes=size_t(tokens)*nvfp4_colsplit_m1_staging_stride(b.world);
 const auto mma_bytes=mx_workspace_bytes(b.n);
 auto* flags=reinterpret_cast<int*>(
  static_cast<unsigned char*>(workspace)+colsplit_staging_offset()+staging_bytes);
 if(size_t(reinterpret_cast<unsigned char*>(flags)-static_cast<unsigned char*>(workspace))+
     mma_bytes+256>bytes)
  return cudaErrorInvalidValue;
 if(reinterpret_cast<uintptr_t>(flags)%256)return cudaErrorInvalidValue;
 auto* slots=reinterpret_cast<unsigned char*>(flags)+align256(size_t(b.n)*2*sizeof(int));
 auto* staging0=static_cast<__nv_bfloat16*>(staging_rows[0]);
 const size_t staging_stride=nvfp4_colsplit_m1_staging_stride(b.world)/sizeof(__nv_bfloat16);
 for(int t=1;t<tokens;++t)
  if(static_cast<__nv_bfloat16*>(staging_rows[t])!=staging0+size_t(t)*staging_stride)
   return cudaErrorInvalidValue;
 auto result=cudaMemsetAsync(flags,0,align256(size_t(b.n)*2*sizeof(int)),stream);
 if(result!=cudaSuccess)return result;
 const int max_m=*std::max_element(b.m,b.m+n_experts);
 const dim3 qgrid(unsigned((max_m*(5120/16)+127)/128),1,unsigned(b.n)*2);
 span_mx_quantize2<<<qgrid,128,0,stream>>>(hidden,hidden_stride,b,flags,slots,layout(128,5120));
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 static const cudaError_t mx_grouped_cfg=[] {
  return cudaFuncSetAttribute(span_mx_grouped,cudaFuncAttributeMaxDynamicSharedMemorySize,kGroupedSmem);
 }();
 if(mx_grouped_cfg!=cudaSuccess)return mx_grouped_cfg;
 const unsigned width=unsigned(colsplit_n::up_rows(b.world,b.rank));
 span_mx_grouped<<<dim3(width/32,1,unsigned(b.n)*2),128,kGroupedSmem,stream>>>(
  b,flags,slots);
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 span_mx_swiglu<<<dim3((width+255)/256,1,unsigned(b.n)),256,0,stream>>>(
  b,route_weights,weight_stride,slots,staging0,staging_stride);
 return cudaGetLastError();
}
namespace {
// Down MX slot: act (m≤8×2304 BF16) | codes (128×2304/2) | scales | out (m≤8×2560 BF16).
constexpr size_t kMxDownAct=36864;   // align256(8*2304*2)
constexpr size_t kMxDownA=147456;    // 128*2304/2
constexpr size_t kMxDownS=18432;     // nvfp4_scale_bytes(128,2304)
constexpr size_t kMxDownOutOff=kMxDownAct+kMxDownA+kMxDownS;
constexpr size_t kMxDownSlot=kMxDownOutOff+40960;  // + align256(8*2560*2)
size_t mx_down_workspace_bytes(unsigned n_experts){
 return align256(size_t(n_experts)*sizeof(int))+size_t(n_experts)*kMxDownSlot;
}
__global__ void span_mx_permute_down(SpanMx b,const __nv_bfloat16* staging0,size_t staging_stride,
 unsigned char* slots){
 constexpr int k=int(colsplit_n::intermediate);
 const int expert=blockIdx.z;
 if(expert>=int(b.n))return;
 const int m=b.m[expert];
 const int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=k)return;
 auto* act=reinterpret_cast<__nv_bfloat16*>(slots+size_t(expert)*kMxDownSlot);
 for(int row=0;row<m;++row){
  const int token=b.tok[expert][row],route=b.route[expert][row];
  const auto* stage=staging0+size_t(token)*staging_stride;
  act[size_t(row)*k+i]=stage[colsplit_stage_at(b.world,b.count,unsigned(route),i)];
 }
}
__global__ void span_mx_quantize_down(SpanMx b,int* flags,unsigned char* slots,
 typename Mainloop::LayoutSFA sf){
 const int expert=blockIdx.z;
 if(expert>=int(b.n))return;
 const int m=b.m[expert];
 const auto w=mx_view(b,b.blocks[expert],1);
 const int work=blockIdx.x*blockDim.x+threadIdx.x;
 if(work>=m*(w.k/16))return;
 const int row=work/(w.k/16),group=work%(w.k/16);
 auto* slot=slots+size_t(expert)*kMxDownSlot;
 const auto* input=reinterpret_cast<const __nv_bfloat16*>(slot);
 auto* a=slot+kMxDownAct;
 auto* sa=slot+kMxDownAct+kMxDownA;
 float vals[16],maximum=0.f;bool bad=!isfinite(*w.input_scale)||*w.input_scale<=0.f;
 for(int i=0;i<16;++i){
  vals[i]=__bfloat162float(input[size_t(row)*w.k+group*16+i]);
  bad|=!isfinite(vals[i]);maximum=fmaxf(maximum,fabsf(vals[i]));
 }
 if(bad){atomicExch(flags+expert,1);maximum=0.f;}
 float scale=bad?0.f:fminf(448.f,__fdiv_rn(__fdiv_rn(maximum,6.f),*w.input_scale));
 __nv_fp8_e4m3 s(scale);float decode=static_cast<float>(s);
 sa[sf(make_coord(row,group*16,0))]=s.__x;
 float encode=decode>0.f?__fdiv_rn(1.f,__fmul_rn(decode,*w.input_scale)):0.f;
 for(int i=0;i<8;++i){
  float2 v=make_float2(bad?0.f:__fmul_rn(vals[2*i],encode),bad?0.f:__fmul_rn(vals[2*i+1],encode));
  a[(row*(w.k/16)+group)*8+i]=__nv_cvt_float2_to_fp4x2(v,__NV_E2M1,cudaRoundNearest);
 }
}
__global__ void __launch_bounds__(128) span_mx_grouped_down(SpanMx b,int* flags,unsigned char* slots){
 const int expert=blockIdx.z;
 if(expert>=int(b.n))return;
 const int m=b.m[expert];
 const auto w=mx_view(b,b.blocks[expert],1);
 auto* slot=slots+size_t(expert)*kMxDownSlot;
 const auto* a=slot+kMxDownAct;
 const auto* sa=slot+kMxDownAct+kMxDownA;
 auto* output=reinterpret_cast<__nv_bfloat16*>(slot+kMxDownOutOff);
 grouped_mma_body<8>(a,sa,w,m,output,flags+expert);
}
__global__ void span_mx_combine_down(SpanMx b,const unsigned char* slots,float* partial0,
 int partial_stride){
 const int n=int(colsplit_n::down_rows(b.world));
 const int token=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;
 if(token>=int(b.rows)||i>=n)return;
 auto pick=[&](unsigned route)->__nv_bfloat16{
  for(unsigned e=0;e<b.n;++e)
   for(int j=0;j<b.m[e];++j)
    if(b.tok[e][j]==token&&b.route[e][j]==int(route))
     return reinterpret_cast<const __nv_bfloat16*>(slots+size_t(e)*kMxDownSlot+kMxDownOutOff)
      [size_t(j)*n+i];
  return __float2bfloat16_rn(nanf(""));
 };
 unsigned ends[4];
 for(unsigned g=0;g<4;++g) ends[g]=b.group_end[token][g];
 bool bad=false;
 partial0[size_t(token)*partial_stride+size_t(b.rank)*n+i]=
  colsplit_fold(ends,b.world,[&](unsigned r){return __bfloat162float(pick(r));},&bad);
}
BatchSpace batch_space_down(int tokens){
 BatchSpace s{};size_t at=0;
 auto reserve=[&](size_t bytes){const auto offset=at;at+=align256(bytes);return offset;};
 const int t=tokens;
 reserve(size_t(t)*6*sizeof(int));  // W2 error flags
 s.gate_a=0;s.gate_s=0;s.gate=0;s.up=0;
 s.down_a=reserve(size_t(t)*6*128*2304/2);
 s.down_s=reserve(size_t(t)*6*nvfp4_scale_bytes(128,2304));
 s.activation=reserve(size_t(t)*6*2304*2);
 s.down=reserve(size_t(t)*6*size_t(colsplit_n::down_rows(2))*2);  // the widest rank rows (world 2)
 s.total=at;return s;
}
__global__ void span_permute(SpanUp b,unsigned char* base,BatchSpace s,
 const __nv_bfloat16* staging0,size_t staging_stride){
 constexpr int k=int(colsplit_n::intermediate);
 const int z=blockIdx.z,token=z/int(b.count),route=z%int(b.count);
 const int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=k)return;
 const auto* stage=staging0+size_t(token)*staging_stride;
 reinterpret_cast<__nv_bfloat16*>(base+s.activation)[(size_t(token)*b.count+route)*k+i]=
  stage[colsplit_stage_at(b.tok[0].world,b.count,unsigned(route),i)];
}
__global__ void span_quantize_down(SpanUp b,unsigned char* base,BatchSpace s,
 typename Mainloop::LayoutSFA sf){
 const int z=blockIdx.z,token=z/int(b.count),route=z%int(b.count);
 const auto w=span_view(b,token,route,1);
 const int block=blockIdx.x*blockDim.x+threadIdx.x;
 if(block>=w.k/16)return;
 const auto* input=reinterpret_cast<const __nv_bfloat16*>(base+s.activation)+
                   (size_t(token)*b.count+route)*int(colsplit_n::intermediate);
 auto* a=base+s.down_a+size_t(z)*128*w.k/2;
 auto* sa=base+s.down_s+size_t(z)*128*w.k/16;
 quantize_group(input,block,w.k,w.input_scale,a,sa,reinterpret_cast<int*>(base)+z,sf,nullptr,1);
}
__global__ void __launch_bounds__(128) span_grouped_down(SpanUp b,unsigned char* base,BatchSpace s){
 const int z=blockIdx.z,token=z/int(b.count),route=z%int(b.count);
 const auto w=span_view(b,token,route,1);
 const auto* a=base+s.down_a+size_t(z)*128*w.k/2;
 const auto* sa=base+s.down_s+size_t(z)*128*w.k/16;
 auto* output=reinterpret_cast<__nv_bfloat16*>(base+s.down)+(size_t(token)*b.count+route)*w.n;
 grouped_mma_body<8>(a,sa,w,1,output,reinterpret_cast<const int*>(base)+z);
}
__global__ void span_combine(SpanUp b,const unsigned char* base,BatchSpace s,
 float* partial0,int partial_stride){
 const int n=int(colsplit_n::down_rows(b.tok[0].world));
 const int token=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;
 if(token>=int(b.rows)||i>=n)return;
 const auto* down=reinterpret_cast<const __nv_bfloat16*>(base+s.down)+size_t(token)*b.count*n;
 bool bad=false;
 partial0[size_t(token)*partial_stride+size_t(b.tok[token].rank)*n+i]=colsplit_fold(
  b.tok[token].group_end,b.tok[token].world,[&](unsigned r){return __bfloat162float(down[r*n+i]);},&bad);
}
}  // namespace
cudaError_t nvfp4_colsplit_span_down_mx(const Nvfp4ColsplitBatchM1* batches,int tokens,float* partial0,
 int partial_stride,const int* expert_ids,int topk,void* workspace,size_t bytes,cudaStream_t stream,
 void* const* staging_rows){
 if(!batches||!partial0||!expert_ids||!workspace||!staging_rows||tokens<1||tokens>8||topk<1||topk>6||
    !colsplit_n::valid_world(batches[0].world)||partial_stride<int(colsplit_n::down_rows(batches[0].world)))
  return cudaErrorInvalidValue;
 SpanMx b{};
 b.rank=batches[0].rank;b.world=batches[0].world;b.rows=unsigned(tokens);b.count=unsigned(topk);
 int hit_count[384]{};
 int hit_experts[kMxExperts]{};
 int n_experts=0;
 unsigned char tok[384][kMxPad]{},route[384][kMxPad]{},ordinal[384][kMxPad]{};
 for(int t=0;t<tokens;++t){
  if(batches[t].count!=unsigned(topk)||batches[t].rank!=b.rank||batches[t].world!=b.world||
     batches[t].shared_row!=0)
   return cudaErrorInvalidValue;
  if(const auto admitted=colsplit_admit(batches[t],workspace,bytes);admitted!=cudaSuccess)
   return admitted;
  if(staging_rows[t]==nullptr)return cudaErrorInvalidValue;
  for(unsigned g=0;g<4;++g) b.group_end[t][g]=static_cast<unsigned char>(batches[t].group_end[g]);
  for(int r=0;r<topk;++r){
   const int e=expert_ids[t*topk+r];
   if(e<0||e>=384)return cudaErrorInvalidValue;
   if(hit_count[e]==0){
    if(n_experts>=kMxExperts)return cudaErrorInvalidValue;
    hit_experts[n_experts++]=e;
   }
   if(hit_count[e]>=kMxPad)return cudaErrorInvalidValue;
   const int slot=hit_count[e]++;
   tok[e][slot]=static_cast<unsigned char>(t);
   route[e][slot]=static_cast<unsigned char>(r);
   ordinal[e][slot]=static_cast<unsigned char>(batches[t].ordinals[r]);
  }
 }
 if(n_experts<1)return cudaErrorInvalidValue;
 std::sort(hit_experts,hit_experts+n_experts);
 b.n=unsigned(n_experts);
 for(int i=0;i<n_experts;++i){
  const int e=hit_experts[i];
  b.m[i]=static_cast<unsigned char>(hit_count[e]);
  for(int j=0;j<hit_count[e];++j){
   b.tok[i][j]=tok[e][j];
   b.route[i][j]=route[e][j];
   b.ordinal[i][j]=ordinal[e][j];
  }
  const int t0=b.tok[i][0],r0=b.route[i][0];
  b.blocks[i]=batches[t0].blocks[r0];
  if(b.blocks[i]==nullptr)return cudaErrorInvalidValue;
 }
 if(nvfp4_scale_bytes(128,2304)!=kMxDownS)return cudaErrorNotSupported;
 const auto staging_bytes=size_t(tokens)*nvfp4_colsplit_m1_staging_stride(b.world);
 const auto mma_bytes=mx_down_workspace_bytes(b.n);
 auto* flags=reinterpret_cast<int*>(
  static_cast<unsigned char*>(workspace)+colsplit_staging_offset()+staging_bytes);
 if(size_t(reinterpret_cast<unsigned char*>(flags)-static_cast<unsigned char*>(workspace))+
     mma_bytes+256>bytes)
  return cudaErrorInvalidValue;
 if(reinterpret_cast<uintptr_t>(flags)%256)return cudaErrorInvalidValue;
 auto* slots=reinterpret_cast<unsigned char*>(flags)+align256(size_t(b.n)*sizeof(int));
 auto* staging0=static_cast<__nv_bfloat16*>(staging_rows[0]);
 const size_t staging_stride=nvfp4_colsplit_m1_staging_stride(b.world)/sizeof(__nv_bfloat16);
 for(int t=1;t<tokens;++t)
  if(static_cast<__nv_bfloat16*>(staging_rows[t])!=staging0+size_t(t)*staging_stride)
   return cudaErrorInvalidValue;
 auto result=cudaMemsetAsync(flags,0,align256(size_t(b.n)*sizeof(int)),stream);
 if(result!=cudaSuccess)return result;
 span_mx_permute_down<<<dim3(unsigned((colsplit_n::intermediate+255)/256),1,unsigned(b.n)),256,0,stream>>>(
  b,staging0,staging_stride,slots);
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 const int max_m=*std::max_element(b.m,b.m+n_experts);
 span_mx_quantize_down<<<dim3(unsigned((max_m*(2304/16)+127)/128),1,unsigned(b.n)),128,0,stream>>>(
  b,flags,slots,layout(128,2304));
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 static const cudaError_t mx_down_cfg=[] {
  return cudaFuncSetAttribute(span_mx_grouped_down,cudaFuncAttributeMaxDynamicSharedMemorySize,kGroupedSmem);
 }();
 if(mx_down_cfg!=cudaSuccess)return mx_down_cfg;
 const unsigned down=unsigned(colsplit_n::down_rows(b.world));
 span_mx_grouped_down<<<dim3(down/32,1,unsigned(b.n)),128,kGroupedSmem,stream>>>(
  b,flags,slots);
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 span_mx_combine_down<<<dim3((down+255)/256,unsigned(tokens)),256,0,stream>>>(
  b,slots,partial0,partial_stride);
 return cudaGetLastError();
}
cudaError_t nvfp4_colsplit_span_down(const Nvfp4ColsplitBatchM1* batches,int tokens,float* partial0,
 int partial_stride,void* workspace,size_t bytes,cudaStream_t stream,void* const* staging_rows){
 if(!batches||!partial0||!workspace||!staging_rows||tokens<1||tokens>8||
    !colsplit_n::valid_world(batches[0].world)||partial_stride<int(colsplit_n::down_rows(batches[0].world)))
  return cudaErrorInvalidValue;
 SpanUp b{};b.rows=unsigned(tokens);b.count=batches[0].count;
 if(b.count<1||b.count>6)return cudaErrorInvalidValue;
 for(int t=0;t<tokens;++t){
  if(batches[t].count!=b.count||batches[t].rank!=batches[0].rank||batches[t].world!=batches[0].world||
     batches[t].shared_row!=0)
   return cudaErrorInvalidValue;
  if(const auto admitted=colsplit_admit(batches[t],workspace,bytes);admitted!=cudaSuccess)return admitted;
  if(staging_rows[t]==nullptr)return cudaErrorInvalidValue;
  b.tok[t]=batches[t];
 }
 const unsigned world=batches[0].world,down=unsigned(colsplit_n::down_rows(world));
 const auto staging_bytes=size_t(tokens)*nvfp4_colsplit_m1_staging_stride(world);
 const auto s=batch_space_down(tokens);
 auto* mma=static_cast<unsigned char*>(workspace)+colsplit_staging_offset()+staging_bytes;
 if(size_t(mma-static_cast<unsigned char*>(workspace))+s.total+256>bytes)return cudaErrorInvalidValue;
 if(reinterpret_cast<uintptr_t>(mma)%256)return cudaErrorInvalidValue;
 auto* staging0=static_cast<__nv_bfloat16*>(staging_rows[0]);
 const size_t staging_stride=nvfp4_colsplit_m1_staging_stride(world)/sizeof(__nv_bfloat16);
 for(int t=1;t<tokens;++t)
  if(static_cast<__nv_bfloat16*>(staging_rows[t])!=staging0+size_t(t)*staging_stride)
   return cudaErrorInvalidValue;
 auto result=cudaMemsetAsync(mma,0,size_t(tokens)*b.count*sizeof(int),stream);
 if(result!=cudaSuccess)return result;
 span_permute<<<dim3(unsigned((colsplit_n::intermediate+255)/256),1,unsigned(tokens)*b.count),256,0,stream>>>(
  b,mma,s,staging0,staging_stride);
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 span_quantize_down<<<dim3(2,1,unsigned(tokens)*b.count),128,0,stream>>>(b,mma,s,layout(128,2304));
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 static const cudaError_t span_down_cfg=[] {
  return cudaFuncSetAttribute(span_grouped_down,cudaFuncAttributeMaxDynamicSharedMemorySize,kGroupedSmem);
 }();
 if(span_down_cfg!=cudaSuccess)return span_down_cfg;
 span_grouped_down<<<dim3(down/32,1,unsigned(tokens)*b.count),128,kGroupedSmem,stream>>>(
  b,mma,s);
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 span_combine<<<dim3((down+255)/256,unsigned(tokens)),256,0,stream>>>(
  b,mma,s,partial0,partial_stride);
 return cudaGetLastError();
}
cudaError_t nvfp4_colsplit_m1_down(Nvfp4ColsplitBatchM1 routes,float* partial,int* nonfinite,
 void* workspace,size_t bytes,cudaStream_t stream,const void* staging){
 if(!partial)return cudaErrorInvalidValue;
 if(const auto admitted=colsplit_admit(routes,workspace,bytes);admitted!=cudaSuccess)return admitted;
 const auto* stage=static_cast<const __nv_bfloat16*>(
  staging?staging:nvfp4_colsplit_m1_staging(workspace,routes.world,0));
 if(stage==nullptr)return cudaErrorInvalidValue;
 const auto s=batch_space();
 auto* base=static_cast<unsigned char*>(workspace);
 colsplit_permute<<<dim3(unsigned(colsplit_n::intermediate/256),1,routes.count),256,0,stream>>>(
  routes,base,s,stage);
 auto result=cudaGetLastError();if(result!=cudaSuccess)return result;
 // Full 2304-element rows on every rank: the W2 codes, scales and error flags
 // are exactly today's.
 batch_quantize<false><<<dim3(2,1,routes.count),128,0,stream>>>(
  static_cast<const __nv_bfloat16*>(nullptr),routes,base,s,layout(128,2304));
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 const unsigned down=unsigned(colsplit_n::down_rows(routes.world));
 const dim3 grid(down/32,1,routes.count);
 if(grouped_mma_enabled()){
  if((result=colsplit_grouped_configured())!=cudaSuccess)return result;
  batch_grouped<false><<<grid,128,kGroupedSmem,stream>>>(routes,base,s);
 }else
  batch_mma<false><<<grid,128,0,stream>>>(routes,base,s);
 result=cudaGetLastError();if(result!=cudaSuccess)return result;
 colsplit_combine<<<down/256,256,0,stream>>>(routes,base,s,partial,nonfinite);
 return cudaGetLastError();
}
cudaError_t nvfp4_colsplit_shared_swiglu(const __nv_bfloat16* gate,const __nv_bfloat16* up,
 Nvfp4ColsplitBatchM1 routes,void* staging,cudaStream_t stream){
 if(!gate||!up||!staging||routes.world!=4||routes.shared_row!=1||routes.rank>=4||routes.count<1||routes.count>6)
  return cudaErrorInvalidValue;
 colsplit_shared_swiglu_kernel<<<unsigned((colsplit_n::shared_up_rows(4)+255)/256),256,0,stream>>>(
  gate,up,routes,static_cast<__nv_bfloat16*>(staging));
 return cudaGetLastError();
}
cudaError_t nvfp4_colsplit_shared_row(Nvfp4ColsplitBatchM1 routes,const void* staging,__nv_bfloat16* row,
 cudaStream_t stream){
 if(!staging||!row||routes.world!=4||routes.shared_row!=1||routes.count<1||routes.count>6)
  return cudaErrorInvalidValue;
 colsplit_shared_row_kernel<<<unsigned(colsplit_n::intermediate/256),256,0,stream>>>(
  routes,static_cast<const __nv_bfloat16*>(staging),row);
 return cudaGetLastError();
}
cudaError_t nvfp4_colsplit_unpack_output(const float* pack,unsigned world,float* partial,
 __nv_bfloat16* shared,cudaStream_t stream){
 if(!pack||!partial||!colsplit_n::valid_world(world))return cudaErrorInvalidValue;
 colsplit_unpack_kernel<<<unsigned(colsplit_n::hidden/256),256,0,stream>>>(pack,world,partial,shared);
 return cudaGetLastError();
}
cudaError_t nvfp4_swiglu(const __nv_bfloat16* gate,const __nv_bfloat16* up,
                         __nv_bfloat16* output,int count,cudaStream_t stream){
 if(!gate||!up||!output||count<1)return cudaErrorInvalidValue;
 swiglu_kernel<false><<<(count+255)/256,256,0,stream>>>(gate,up,nullptr,output,count,0,0);
 return cudaGetLastError();
}
cudaError_t nvfp4_weighted_swiglu(const __nv_bfloat16* gate,const __nv_bfloat16* up,
 const float* weight,__nv_bfloat16* output,int count,cudaStream_t stream){
 if(!gate||!up||!weight||!output||count<1)return cudaErrorInvalidValue;
 swiglu_kernel<false><<<(count+255)/256,256,0,stream>>>(gate,up,weight,output,count,0,0);
 return cudaGetLastError();
}
cudaError_t nvfp4_row_weighted_swiglu(const __nv_bfloat16* gate,const __nv_bfloat16* up,
 const float* route_weights,__nv_bfloat16* output,int rows,int columns,cudaStream_t stream,int output_stride){
 if(output_stride==0)output_stride=columns;
 if(!gate||!up||!route_weights||!output||rows<1||rows>512||columns<1||columns>5120||output_stride<columns)
   return cudaErrorInvalidValue;
 const int count=rows*columns;
 swiglu_kernel<true><<<(count+255)/256,256,0,stream>>>(gate,up,route_weights,output,count,columns,output_stride);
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
