// Mirage host/metadata wrapper; attention device functions are compiled from
// FlashAttention 2b84100f50e1d2a8726a86c86d14c2f9c9e5a67c (Tri Dao, BSD-3-Clause).
// No upstream Tensor/ATen dispatch or host error shim is compiled here.
#include "dispatch.hpp"
#include "mirage/backends/qwen3_moe_resident/gqa_plugin.hpp"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "flash.h"
#include "flash_fwd_kernel.h"

namespace mirage::backends::qwen3_moe_resident::gqa_detail {
namespace {
using Traits=Flash_fwd_kernel_traits<128,64,128,4,false,false,cutlass::bfloat16_t>;
constexpr int splits=22;
// num_splits_heuristic(1*4*ceil(8/64), 48*2, ceil(8192/128), 128)=22.
// Matches the reference decode grid [1,22,4], not the combine's max-splits log2.
constexpr std::size_t table_offset=256, temporary_offset=2304, lse_offset=10496;
static_assert(temporary_offset+8192==lse_offset); // Retain the reserved region and existing workspace layout.
constexpr std::size_t partial_lse_offset=10752, partial_output_offset=13568;
static_assert(partial_output_offset+splits*32*128*4==gqa_workspace_bytes);
constexpr std::size_t prefill_lse_offset=2304;
static_assert(prefill_lse_offset+1024*32*sizeof(float)<=gqa_workspace_bytes);

__global__ void metadata_append(const __nv_bfloat16* k,const __nv_bfloat16* v,
                               __nv_bfloat16* kv,int* metadata,int* table,int host_position,
                               const std::uint64_t* device_position) {
  const int position=device_position ? static_cast<int>(*device_position) : host_position;
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i==0) { metadata[0]=0; metadata[1]=0; metadata[2]=position+1; }
  if(i<512) {
    table[i]=i;
    int head=i/128, channel=i%128;
    int target=position*1024+head*256+channel;
    kv[target]=k[i]; kv[target+128]=v[i];
  }
}
__global__ void split_attention(__grid_constant__ const flash::Flash_fwd_params params) {
  flash::compute_attn_splitkv<Traits,false,false,false,false,true,false,true,false>(params);
}
__global__ void combine_attention(__grid_constant__ const flash::Flash_fwd_params params) {
  flash::combine_attn_seqk_parallel<Traits,4,5,true>(params);
}
__global__ void metadata_append_rows(const __nv_bfloat16* k,const __nv_bfloat16* v,
                                    __nv_bfloat16* kv,int* metadata,int* table,int position,int tokens) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i==0) { metadata[0]=0; metadata[1]=0; metadata[2]=position+tokens; metadata[3]=0; metadata[4]=tokens; }
  if(i<512) table[i]=i;
  if(i<tokens*512) {
    const int token=i/512, head=(i%512)/128, channel=i%128;
    const int target=(position+token)*1024+head*256+channel;
    kv[target]=k[i]; kv[target+128]=v[i];
  }
}
__global__ void causal_attention(__grid_constant__ const flash::Flash_fwd_params params) {
  // Normal varlen paged prefill has num_splits=0, not the explicit F1
  // block-N64 alignment branch. Same original FA2 device arithmetic, causal.
  flash::compute_attn_splitkv<Traits,true,false,false,false,true,false,false,false>(params);
}
KernelStatusV1 execute_prefill(const ResidentLaunchV1& r) noexcept {
  auto* w=static_cast<unsigned char*>(r.workspace);
  auto* cache=static_cast<__nv_bfloat16*>(r.mutable_state[0]);
  const auto stream=static_cast<cudaStream_t>(r.stream);
  const int tokens=static_cast<int>(r.tokens);
  metadata_append_rows<<<(tokens*512+255)/256,256,0,stream>>>(
      static_cast<const __nv_bfloat16*>(r.inputs[1]), static_cast<const __nv_bfloat16*>(r.inputs[2]),
      cache,reinterpret_cast<int*>(w),reinterpret_cast<int*>(w+table_offset),static_cast<int>(r.position),tokens);
  if(cudaPeekAtLastError()!=cudaSuccess) return KernelStatusV1::launch_failure;
  flash::Flash_fwd_params p{};
  p.q_ptr=const_cast<void*>(r.inputs[0]); p.k_ptr=cache; p.v_ptr=cache+128; p.o_ptr=r.outputs[0];
  p.q_row_stride=p.o_row_stride=4096; p.q_head_stride=p.o_head_stride=128;
  p.k_row_stride=p.v_row_stride=1024; p.k_head_stride=p.v_head_stride=256;
  p.k_batch_stride=p.v_batch_stride=16384;
  p.softmax_lse_ptr=w+prefill_lse_offset;
  p.cu_seqlens_q=reinterpret_cast<int*>(w)+3; p.cu_seqlens_k=reinterpret_cast<int*>(w);
  p.seqused_k=reinterpret_cast<int*>(w)+2;
  p.block_table=reinterpret_cast<int*>(w+table_offset); p.block_table_batch_stride=512; p.page_block_size=16;
  p.b=1; p.h=32; p.h_k=4; p.h_h_k_ratio=8;
  p.seqlen_q=tokens; p.seqlen_k=8192; p.seqlen_q_rounded=(tokens+127)/128*128; p.seqlen_k_rounded=8192;
  p.d=128; p.d_rounded=128; p.total_q=tokens;
  p.scale_softmax=0.08838834764831845f;
  p.scale_softmax_log2=static_cast<float>(static_cast<double>(p.scale_softmax)*1.4426950408889634074);
  p.p_dropout=1.0f; p.p_dropout_in_uint8_t=255; p.rp_dropout=1.0f;
  p.scale_softmax_rp_dropout=p.scale_softmax; p.window_size_left=8192; p.window_size_right=0;
  p.is_bf16=true; p.is_causal=true; p.is_seqlens_k_cumulative=true; p.unpadded_lse=true;
  p.num_splits=0; p.seqlenq_ngroups_swapped=false;
  causal_attention<<<dim3((tokens+63)/64,1,32),Traits::kNThreads,Traits::kSmemSize,stream>>>(p);
  return cudaPeekAtLastError()==cudaSuccess ? KernelStatusV1::success : KernelStatusV1::launch_failure;
}
}
KernelStatusV1 prepare() noexcept {
  CUdevice device{}; int major{},minor{},sms{}; cudaFuncAttributes attr{};
  if(cuCtxGetDevice(&device)!=CUDA_SUCCESS ||
     cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device)!=CUDA_SUCCESS ||
     cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device)!=CUDA_SUCCESS ||
     cuDeviceGetAttribute(&sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,device)!=CUDA_SUCCESS ||
     major!=12 || minor!=1 || sms!=48) return KernelStatusV1::launch_failure;
  if(cudaFuncGetAttributes(&attr,metadata_append)!=cudaSuccess ||
     cudaFuncGetAttributes(&attr,split_attention)!=cudaSuccess ||
     cudaFuncGetAttributes(&attr,combine_attention)!=cudaSuccess ||
     cudaFuncGetAttributes(&attr,metadata_append_rows)!=cudaSuccess ||
     cudaFuncGetAttributes(&attr,causal_attention)!=cudaSuccess ||
     cudaFuncSetAttribute(split_attention,cudaFuncAttributeMaxDynamicSharedMemorySize,Traits::kSmemSize)!=cudaSuccess ||
     cudaFuncSetAttribute(causal_attention,cudaFuncAttributeMaxDynamicSharedMemorySize,Traits::kSmemSize)!=cudaSuccess)
    return KernelStatusV1::launch_failure;
  return KernelStatusV1::success;
}
KernelStatusV1 execute(const ResidentLaunchV1& r) noexcept {
  if(r.tokens>1) return execute_prefill(r);
  auto* w=static_cast<unsigned char*>(r.workspace);
  auto* cache=static_cast<__nv_bfloat16*>(r.mutable_state[0]);
  auto stream=static_cast<cudaStream_t>(r.stream);
  metadata_append<<<2,256,0,stream>>>(static_cast<const __nv_bfloat16*>(r.inputs[1]),
      static_cast<const __nv_bfloat16*>(r.inputs[2]),cache,reinterpret_cast<int*>(w),
      reinterpret_cast<int*>(w+table_offset),static_cast<int>(r.position),
      static_cast<const std::uint64_t*>(r.device_position));
  if(cudaPeekAtLastError()!=cudaSuccess) return KernelStatusV1::launch_failure;
  flash::Flash_fwd_params p{};
  p.q_ptr=const_cast<void*>(r.inputs[0]); p.k_ptr=cache; p.v_ptr=cache+128;
  p.q_row_stride=128; p.q_head_stride=1024; p.q_batch_stride=1024;
  p.k_row_stride=p.v_row_stride=1024; p.k_head_stride=p.v_head_stride=256;
  p.k_batch_stride=p.v_batch_stride=16384;
  p.o_ptr=r.outputs[0]; p.o_row_stride=128; p.o_head_stride=1024; p.o_batch_stride=1024;
  p.softmax_lse_ptr=w+lse_offset; p.softmax_lseaccum_ptr=w+partial_lse_offset;
  p.oaccum_ptr=w+partial_output_offset;
  p.cu_seqlens_k=reinterpret_cast<int*>(w); p.seqused_k=reinterpret_cast<int*>(w)+2;
  p.block_table=reinterpret_cast<int*>(w+table_offset); p.block_table_batch_stride=512; p.page_block_size=16;
  p.b=1; p.h=4; p.h_k=4; p.h_h_k_ratio=1;
  p.seqlen_q=8; p.seqlen_k=8192; p.seqlen_q_rounded=128; p.seqlen_k_rounded=8192;
  p.d=128; p.d_rounded=128; p.total_q=8;
  p.scale_softmax=0.08838834764831845f;
  p.scale_softmax_log2=static_cast<float>(static_cast<double>(p.scale_softmax)*1.4426950408889634074);
  p.p_dropout=1.0f; p.p_dropout_in_uint8_t=255; p.rp_dropout=1.0f;
  p.scale_softmax_rp_dropout=p.scale_softmax; p.window_size_left=p.window_size_right=-1;
  p.is_bf16=true; p.is_causal=false; p.is_seqlens_k_cumulative=true;
  p.unpadded_lse=true; p.seqlenq_ngroups_swapped=true; p.num_splits=splits;
  split_attention<<<dim3(1,splits,4),Traits::kNThreads,Traits::kSmemSize,stream>>>(p);
  if(cudaPeekAtLastError()!=cudaSuccess) return KernelStatusV1::launch_failure;
  combine_attention<<<8,Traits::kNThreads,0,stream>>>(p);
  if(cudaPeekAtLastError()!=cudaSuccess) return KernelStatusV1::launch_failure;
  return KernelStatusV1::success;
}
}
