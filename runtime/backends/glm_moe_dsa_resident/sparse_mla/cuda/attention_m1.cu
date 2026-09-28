// Offline explicit instantiations of unchanged FlashInfer a0a6b019 headers.
// NVIDIA BSD-3-Clause terms are retained with the source/package evidence.
#include <flashinfer/attention/sparse_mla_sm120/decode_dsv3_2_kernel.cuh>
#include <flashinfer/attention/sparse_mla_sm120/decode_dsv4_kernel.cuh>

template __global__ void flashinfer::sparse_mla_sm120::sparse_mla_decode_dsv3_2_kernel<
    ModelType::GLM_NSA,64,2048,64>(const __nv_bfloat16*,const uint8_t*,const int32_t*,
    __nv_bfloat16*,float*,const int*,int,int,int,float,size_t);
template __global__ void flashinfer::sparse_mla_sm120::sparse_mla_decode_dsv4_merge_kernel<
    64,512,64,8>(const __nv_bfloat16*,const float*,__nv_bfloat16*,float*,const float*,int,int);
