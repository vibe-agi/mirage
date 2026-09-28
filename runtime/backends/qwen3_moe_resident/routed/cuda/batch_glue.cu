// SPDX-License-Identifier: Apache-2.0
// Batch form of the qualified M1 arithmetic. Only route gather/scatter and row
// indexing are new; weights remain independent immutable Execution Blocks.
#include "artifact_contract.hpp"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
using mirage::backends::qwen3_moe_resident::routed_embedded::BatchOrdinals;
namespace {
__device__ float maximum(float x){
#pragma unroll
  for(int i=16;i;i/=2)x=fmaxf(x,__shfl_xor_sync(0xffffffffU,x,i));
  return x;
}
__device__ unsigned exponent(float x){
  const auto bits=__float_as_uint(fmaxf(x/448.0F,1.0e-10F));
  return ((bits>>23U)&255U)+((bits&0x7fffffU)!=0U);
}
__device__ std::uint8_t quant(float value){
  return __nv_cvt_float_to_fp8(fminf(448.0F,fmaxf(-448.0F,value)),__NV_SATFINITE,__NV_E4M3);
}
}
extern "C" __global__ void mirage_qwen_routed_batch_quantize(
    const __nv_bfloat16* hidden,std::uint8_t* output,std::uint32_t* sf,unsigned capacity){
  const unsigned token=blockIdx.y,lane=threadIdx.x%32,group=threadIdx.x/32;
  const unsigned first=blockIdx.x*512+group*128+lane;
  float values[4],absmax=0.0F;
#pragma unroll
  for(unsigned j=0;j<4;++j){values[j]=__bfloat162float(hidden[token*2048+first+j*32]);absmax=fmaxf(absmax,fabsf(values[j]));}
  const unsigned e=exponent(maximum(absmax));
  const float reciprocal=1.0F/__uint_as_float(e<<23U);
  __shared__ unsigned exponents[4];
  if(lane==0)exponents[group]=e;
  __syncthreads();
  if(threadIdx.x==0)sf[blockIdx.x*capacity+token]=exponents[0]|(exponents[1]<<8U)|(exponents[2]<<16U)|(exponents[3]<<24U);
#pragma unroll
  for(unsigned j=0;j<4;++j)output[token*2048+first+j*32]=quant(values[j]*reciprocal);
}
extern "C" __global__ void mirage_qwen_routed_batch_gather(
    const std::uint8_t* quantized,const std::uint32_t* quantized_sf,std::uint8_t* gathered,
    std::uint32_t* gathered_sf,int* indices,const std::int32_t* ids,
    unsigned expert,unsigned valid,unsigned padded,unsigned capacity,unsigned tokens,
    const __grid_constant__ BatchOrdinals ordinals){
  const unsigned row=blockIdx.x;
  const bool active=row<valid;
  const unsigned ordinal=active?ordinals.values[row]:0;
  if(active && (ordinal>=tokens*8 || ids[ordinal]!=static_cast<int>(expert))){
    if(threadIdx.x==0)asm volatile("trap;");
    return;
  }
  const unsigned token=ordinal/8;
  for(unsigned column=threadIdx.x;column<2048;column+=blockDim.x)
    gathered[row*2048+column]=active?quantized[token*2048+column]:0;
  if(threadIdx.x<4)gathered_sf[threadIdx.x*padded+row]=active?quantized_sf[threadIdx.x*capacity+token]:0;
  if(threadIdx.x==0)indices[row]=active?0:-1;
}
extern "C" __global__ void mirage_qwen_routed_batch_swiglu(
    const __nv_bfloat16* gate_up,std::uint8_t* output,std::uint32_t* sf,unsigned valid,unsigned padded){
  const unsigned row=blockIdx.x,group=threadIdx.x/32,lane=threadIdx.x%32;
  float values[4],absmax=0.0F;
#pragma unroll
  for(unsigned j=0;j<4;++j){
    const unsigned index=group*128+lane+j*32;
    float value=0.0F;
    if(row<valid && index<768){
      const float gate=__bfloat162float(gate_up[row*1536+index]),up=__bfloat162float(gate_up[row*1536+index+768]);
      value=__bfloat162float(__float2bfloat16_rn(up*(gate/(1.0F+expf(-gate)))));
    }
    values[j]=value;absmax=fmaxf(absmax,fabsf(value));
  }
  const int e=static_cast<int>(ceilf(log2f(fmaxf(maximum(absmax)/448.0F,1.0e-10F))));
  const float scale=exp2f(static_cast<float>(e));
  __shared__ unsigned exponents[8];
  if(lane==0)exponents[group]=static_cast<unsigned>(e+127);
  __syncthreads();
  if(threadIdx.x<2){
    const unsigned start=threadIdx.x*4;
    sf[threadIdx.x*padded+row]=exponents[start]|(exponents[start+1]<<8U)|(exponents[start+2]<<16U)|(exponents[start+3]<<24U);
  }
#pragma unroll
  for(unsigned j=0;j<4;++j){
    const unsigned index=group*128+lane+j*32;
    if(index<768)output[row*768+index]=quant(values[j]/scale);
  }
}
extern "C" __global__ void mirage_qwen_routed_batch_scatter(
    const __nv_bfloat16* expert_output,__nv_bfloat16* token_routes,unsigned valid,
    const __grid_constant__ BatchOrdinals ordinals){
  const unsigned row=blockIdx.y,column=blockIdx.x*blockDim.x+threadIdx.x;
  if(row<valid)token_routes[ordinals.values[row]*2048+column]=expert_output[row*2048+column];
}
extern "C" __global__ void mirage_qwen_routed_batch_reduce(
    const __nv_bfloat16* token_routes,const float* weights,__nv_bfloat16* output){
  const unsigned token=blockIdx.y,column=blockIdx.x*blockDim.x+threadIdx.x;
  if(blockIdx.x==0 && threadIdx.x<8 && (!isfinite(weights[token*8+threadIdx.x]) || weights[token*8+threadIdx.x]<0.0F))
    asm volatile("trap;");
  float sum=0.0F;
#pragma unroll
  for(unsigned ordinal=0;ordinal<8;++ordinal)
    sum=fmaf(__bfloat162float(token_routes[(token*8+ordinal)*2048+column]),weights[token*8+ordinal],sum);
  output[token*2048+column]=__float2bfloat16_rn(sum);
}
