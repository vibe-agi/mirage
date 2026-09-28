// SPDX-License-Identifier: Apache-2.0
// Indexing-only extension of Mirage's admitted routed/cuda/glue.cu
// SHA819fb679d088e62b191e030620312298e0ff30fe522598c125ba859f315b1d5b.
// Same original vLLM487ecf187 input E8M0 and post-product BF16 SwiGLU math.
// Caller first zeroes the complete512-row GroupWorkspace. Only each ordinal's
// first row is valid; all other rows are padding. No weight copies or uploads.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {
struct RouteIds { std::uint32_t values[8]; };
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
// grid=(4,8,1), block=(128,1,1); rows must512. Parameter order is unchanged
// from the old quantizer; expected route IDs are copied by-value by the Driver.
extern "C" __global__ void mirage_qwen_indirect_quantize(
    const __nv_bfloat16* hidden,std::uint8_t* out,std::uint32_t* sf,int* indices,
    unsigned rows,const std::int32_t* ids,RouteIds expected,const float* weights){
  if(rows!=512){if(threadIdx.x==0)asm volatile("trap;");return;}
  const unsigned ordinal=blockIdx.y,row=ordinal*64;
  if(blockIdx.x==0){
    if(threadIdx.x<64)indices[row+threadIdx.x]=threadIdx.x==0?static_cast<int>(ordinal):-1;
    if(threadIdx.x==0 && (ids[ordinal]!=static_cast<int>(expected.values[ordinal]) ||
        !isfinite(weights[ordinal]) || weights[ordinal]<0.0F)) asm volatile("trap;");
  }
  const unsigned lane=threadIdx.x%32,group=threadIdx.x/32;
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
// grid=(8,1,1), block=(256,1,1); unchanged arithmetic at row ordinal*64.
extern "C" __global__ void mirage_qwen_indirect_swiglu(
    const __nv_bfloat16* gate_up,std::uint8_t* out,std::uint32_t* sf,unsigned rows){
  if(rows!=512){if(threadIdx.x==0)asm volatile("trap;");return;}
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
