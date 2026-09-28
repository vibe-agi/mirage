// SPDX-License-Identifier: Apache-2.0
// Independently written bounded glue. Numerical semantics are pinned vLLM
// 487ecf187: native per_token_group_quant, packed Triton SwiGLU/UE8M0, and
// deep_gemm_utils._fwd_kernel_ep_gather. No upstream CUDA source copied.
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
extern "C" __global__ void mirage_qwen_routed_quantize(
    const __nv_bfloat16* hidden,std::uint8_t* out,std::uint32_t* sf,int* indices,
    unsigned rows,const std::int32_t* ids,RouteIds expected,const float* weights){
  if(blockIdx.x==0){
    for(unsigned i=threadIdx.x;i<rows;i+=blockDim.x)indices[i]=i==0?0:-1;
    if(threadIdx.x<8 && (ids[threadIdx.x]!=static_cast<int>(expected.values[threadIdx.x]) ||
        !isfinite(weights[threadIdx.x]) || weights[threadIdx.x]<0.0F)) asm volatile("trap;");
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
  if(threadIdx.x==0)sf[blockIdx.x*rows]=exponents[0]|(exponents[1]<<8U)|(exponents[2]<<16U)|(exponents[3]<<24U);
#pragma unroll
  for(unsigned j=0;j<4;++j)out[first+j*32]=quant(values[j]*reciprocal);
}
extern "C" __global__ void mirage_qwen_routed_swiglu(
    const __nv_bfloat16* gate_up,std::uint8_t* out,std::uint32_t* sf,unsigned rows){
  const unsigned group=threadIdx.x/32,lane=threadIdx.x%32;
  float values[4],absmax=0.0F;
#pragma unroll
  for(unsigned j=0;j<4;++j){
    const unsigned index=group*128+lane+j*32;
    float value=0.0F;
    if(index<768){
      const float gate=__bfloat162float(gate_up[index]),up=__bfloat162float(gate_up[index+768]);
      value=__bfloat162float(__float2bfloat16_rn(up*(gate/(1.0F+expf(-gate)))));
    }
    values[j]=value;absmax=fmaxf(absmax,fabsf(value));
  }
  // Triton includes the two zero groups in the final packed word: their
  // exponent is the finite scale floor, not uninitialized/zero high bytes.
  const int e=static_cast<int>(ceilf(log2f(fmaxf(maximum(absmax)/448.0F,1.0e-10F))));
  const float scale=exp2f(static_cast<float>(e));
  __shared__ unsigned exponents[8];
  if(lane==0)exponents[group]=static_cast<unsigned>(e+127);
  __syncthreads();
  if(threadIdx.x<2){
    const unsigned start=threadIdx.x*4;
    sf[threadIdx.x*rows]=exponents[start]|(exponents[start+1]<<8U)|(exponents[start+2]<<16U)|(exponents[start+3]<<24U);
  }
#pragma unroll
  for(unsigned j=0;j<4;++j){const unsigned index=group*128+lane+j*32;if(index<768)out[index]=quant(values[j]/scale);}
}
extern "C" __global__ void mirage_qwen_routed_reduce(
    const __nv_bfloat16* rows,const float* weights,__nv_bfloat16* output,unsigned local_rows){
  const unsigned column=blockIdx.x*blockDim.x+threadIdx.x;
  float sum=0.0F;
#pragma unroll
  for(unsigned i=0;i<8;++i)sum=fmaf(__bfloat162float(rows[i*local_rows*2048+column]),weights[i],sum);
  output[column]=__float2bfloat16_rn(sum);
}
