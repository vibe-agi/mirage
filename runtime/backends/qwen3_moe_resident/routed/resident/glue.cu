// SPDX-License-Identifier: Apache-2.0
// Frozen indirect arithmetic plus a nonfatal device routing/Lease validator.
// Runtime owns a stable complete-domain Lease and caller status until drain.
#include "data.hpp"
#include "mirage/device_page_table.hpp"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
using namespace mirage::backends::qwen3_moe_resident::resident_data;

extern "C" __global__ void mirage_qwen_resident_validate(
    const std::int32_t* ids,const float* weights,const volatile mirage::DevicePageEntry* pages,
    std::uint64_t page_count,const ExpectedBinding* expected,std::int32_t* indices,std::uint32_t* status){
  __shared__ int chosen[8];
  __shared__ unsigned error;
  // The unchanged 256-thread launch assigns the first warp's eight lanes to
  // route ordinals. Publish all IDs before any lane checks earlier ordinals.
  if(threadIdx.x<8){
    constexpr unsigned route_mask=0xffU;
    const unsigned ordinal=threadIdx.x;
    unsigned value=ordinal==0?atomicOr(status,0U):0U; // Preserve earlier step failures.
    const int eid=ids[ordinal];chosen[ordinal]=eid;
    __syncwarp(route_mask);
    if(!isfinite(weights[ordinal]) || weights[ordinal]<0.0F)value|=invalid_arguments;
    if(eid<0 || eid>=128){value|=invalid_id;}
    else {
      for(unsigned previous=0;previous<ordinal;++previous)if(chosen[previous]==eid)value|=duplicate_id;
      const auto binding=expected[eid];
      if(binding.page_index>=page_count){value|=invalid_page;}
      else {
        const auto& page=pages[binding.page_index];
        // The actual Lease prevents concurrent page mutation. Volatile reads
        // are not a replacement for that lifetime/publication contract.
        if(page.ready!=1)value|=not_ready;
        if(!binding.generation || page.generation!=binding.generation)value|=stale_generation;
        if(!binding.address || page.address!=binding.address)value|=address_mismatch;
      }
    }
    // All eight lanes participate even for invalid IDs/pages or prior sticky
    // status. OR every original flag; never short-circuit another route's check.
    value=__reduce_or_sync(route_mask,value);
    if(ordinal==0){
      if(value)atomicOr(status,value);
      error=value;
    }
  }
  __syncthreads();
  for(unsigned row=threadIdx.x;row<512;row+=blockDim.x)
    indices[row]=!error && row%64==0?chosen[row/64]:-1;
}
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
extern "C" __global__ void mirage_qwen_resident_quantize(
    const __nv_bfloat16* hidden,std::uint8_t* out,std::uint32_t* sf,unsigned rows,std::uint32_t* status){
  if(rows!=512){if(threadIdx.x==0)atomicOr(status,static_cast<unsigned>(invalid_arguments));return;}
  if(*status)return;
  const unsigned row=blockIdx.y*64,lane=threadIdx.x%32,group=threadIdx.x/32;
  const unsigned first=blockIdx.x*512+group*128+lane;
  float values[4],absmax=0.0F;
#pragma unroll
  for(unsigned j=0;j<4;++j){values[j]=__bfloat162float(hidden[first+j*32]);absmax=fmaxf(absmax,fabsf(values[j]));}
  const unsigned e=exponent(maximum(absmax));
  const float reciprocal=1.0F/__uint_as_float(e<<23U);
  __shared__ unsigned exponents[4];
  if(lane==0)exponents[group]=e;
  __syncthreads();
  if(threadIdx.x==0)sf[blockIdx.x*rows+row]=exponents[0]|(exponents[1]<<8U)|(exponents[2]<<16U)|(exponents[3]<<24U);
#pragma unroll
  for(unsigned j=0;j<4;++j)out[row*2048+first+j*32]=quant(values[j]*reciprocal);
}
extern "C" __global__ void mirage_qwen_resident_swiglu(
    const __nv_bfloat16* gate_up,std::uint8_t* out,std::uint32_t* sf,unsigned rows,std::uint32_t* status){
  if(rows!=512){if(threadIdx.x==0)atomicOr(status,static_cast<unsigned>(invalid_arguments));return;}
  if(*status)return;
  const unsigned row=blockIdx.x*64,group=threadIdx.x/32,lane=threadIdx.x%32;
  float values[4],absmax=0.0F;
#pragma unroll
  for(unsigned j=0;j<4;++j){
    const unsigned index=group*128+lane+j*32;
    float value=0.0F;
    if(index<768){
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
    sf[threadIdx.x*rows+row]=exponents[start]|(exponents[start+1]<<8U)|(exponents[start+2]<<16U)|(exponents[start+3]<<24U);
  }
#pragma unroll
  for(unsigned j=0;j<4;++j){const unsigned index=group*128+lane+j*32;if(index<768)out[row*768+index]=quant(values[j]/scale);}
}
extern "C" __global__ void mirage_qwen_resident_reduce(
    const __nv_bfloat16* rows,const float* weights,__nv_bfloat16* output,unsigned local_rows,std::uint32_t* status){
  if(local_rows!=64){if(threadIdx.x==0)atomicOr(status,static_cast<unsigned>(invalid_arguments));return;}
  if(*status)return;
  const unsigned column=blockIdx.x*blockDim.x+threadIdx.x;
  float sum=0.0F;
#pragma unroll
  for(unsigned i=0;i<8;++i)sum=fmaf(__bfloat162float(rows[i*local_rows*2048+column]),weights[i],sum);
  output[column]=__float2bfloat16_rn(sum);
}
