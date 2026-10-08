#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/instruction/mma.h>
#include <tl_templates/cuda/copy.h>
#include <tl_templates/cuda/cuda_fp8.h>
#include <tl_templates/cuda/cuda_fp4.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void fp4_gemm_kernel__kernel(const fp8_e4_t* __restrict__ A, const fp4_e2_t* __restrict__ B, bfloat16_t* __restrict__ C, const fp8_e8_t* __restrict__ scales_a, const fp8_e8_t* __restrict__ scales_b, int M);
extern "C" __global__ void __launch_bounds__(128, 1) fp4_gemm_kernel__kernel(const fp8_e4_t* __restrict__ A, const fp4_e2_t* __restrict__ B, bfloat16_t* __restrict__ C, const fp8_e8_t* __restrict__ scales_a, const fp8_e8_t* __restrict__ scales_b, int M) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* B_fp4_shared = ((void*)((char*)buf_dyn_shmem + 0));
  void* C_shared = ((void*)((char*)buf_dyn_shmem + 0));
  void* A_shared = ((void*)((char*)buf_dyn_shmem + 8192));
  void* B_shared = ((void*)((char*)buf_dyn_shmem + 10240));
  float C_local[32];
  float C_local_accum[32];
  float scale_b_frag[16];
  float scale_a_frag[2];
  fp4_e2_2_t B_fp4_shared_local_cast_1_packed[8];
  fp8_e4_t B_shared_local_cast[16];
  fp4_e2_2_t B_fp4_shared_local_cast_3_packed[8];
  fp8_e4_t B_shared_local_cast_2[16];
  fp4_e2_2_t B_fp4_shared_local_cast_5_packed[8];
  fp8_e4_t B_shared_local_cast_4[16];
  const dim3 blockIdx = tl::rasterization2DRow<10>();
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float broadcast_var = 0x0p+0f/*0.000000e+00*/;
    *(float4*)(C_local + (i * 4)) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 8; ++i_1) {
    float broadcast_var_1 = 0x0p+0f/*0.000000e+00*/;
    *(float4*)(C_local_accum + (i_1 * 4)) = make_float4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1);
  }
  tl::cp_async_gs<16>((&(((fp4_e2_t*)B_fp4_shared)[(((int)threadIdx.x) * 16)])), (&(B[((((int)blockIdx.x) * 327680) + (((int)threadIdx.x) * 2560))])));
  tl::cp_async_commit();
  tl::cp_async_gs_conditional<8>((&(((fp8_e4_t*)A_shared)[((((((int)threadIdx.x) >> 2) * 32) + (((((((int)threadIdx.x) & 31) >> 4) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 16)) + ((((int)threadIdx.x) & 1) * 8))])), (&(A[(((((int64_t)((int)blockIdx.y)) * (int64_t)163840) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)2) * (int64_t)5120)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)3) * (int64_t)8))])), ((((((int)blockIdx.y) * 32) + (((int)threadIdx.x) >> 2)) < M) && (((((int)blockIdx.y) * 32) + (((int)threadIdx.x) >> 2)) < M)));
  tl::cp_async_commit();
  tl::cp_async_gs<16>((&(((fp4_e2_t*)B_fp4_shared)[((((int)threadIdx.x) * 16) + 2048)])), (&(B[(((((int)blockIdx.x) * 327680) + (((int)threadIdx.x) * 2560)) + 16)])));
  tl::cp_async_commit();
  tl::cp_async_gs_conditional<8>((&(((fp8_e4_t*)A_shared)[(((((((int)threadIdx.x) >> 2) * 32) + (((((((int)threadIdx.x) & 31) >> 4) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 16)) + ((((int)threadIdx.x) & 1) * 8)) + 1024)])), (&(A[((((((int64_t)((int)blockIdx.y)) * (int64_t)163840) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)2) * (int64_t)5120)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)3) * (int64_t)8)) + (int64_t)32)])), ((((((int)blockIdx.y) * 32) + (((int)threadIdx.x) >> 2)) < M) && (((((int)blockIdx.y) * 32) + (((int)threadIdx.x) >> 2)) < M)));
  tl::cp_async_commit();
  for (int k = 0; k < 158; ++k) {
    tl::cp_async_wait<3>();
    __syncthreads();
    #pragma unroll
    for (int i_2 = 0; i_2 < 2; ++i_2) {
      *(fp4_e2_16_t*)(B_fp4_shared_local_cast_1_packed + 0) = *(fp4_e2_16_t*)(((fp4_e2_t*)B_fp4_shared) + ((((k & 1) * 2048) + (i_2 * 1024)) + (((int)threadIdx.x) * 8)));
      for (int vec = 0; vec < 4; ++vec) {
        fp8_e4_4_t __1;
        float4 __2;
        fp4_e2_4_t v_ = *(fp4_e2_4_t*)(B_fp4_shared_local_cast_1_packed + (vec * 2));
        ((float2*)(&__2))[0] = __tl_cvt_fp4x2_to_float2((reinterpret_cast<uint8_t*>(&v_))[0]);
        ((float2*)(&__2))[1] = __tl_cvt_fp4x2_to_float2((reinterpret_cast<uint8_t*>(&v_))[1]);
        (reinterpret_cast<__nv_fp8x2_storage_t*>(&__1))[0] = __nv_cvt_float2_to_fp8x2(((float2*)(&__2))[0], __NV_SATFINITE, __NV_E4M3);
        (reinterpret_cast<__nv_fp8x2_storage_t*>(&__1))[1] = __nv_cvt_float2_to_fp8x2(((float2*)(&__2))[1], __NV_SATFINITE, __NV_E4M3);
        *(fp8_e4_4_t*)(B_shared_local_cast + (vec * 4)) = __1;
      }
      *(fp8_e4_16_t*)(((fp8_e4_t*)B_shared) + (((i_2 * 2048) + ((((int)threadIdx.x) >> 1) * 32)) + (((((((int)threadIdx.x) & 15) >> 3) + (((int)threadIdx.x) & 1)) & 1) * 16))) = *(fp8_e4_16_t*)(B_shared_local_cast + 0);
    }
    __syncthreads();
    tl::cp_async_gs<16>((&(((fp4_e2_t*)B_fp4_shared)[(((k & 1) * 2048) + (((int)threadIdx.x) * 16))])), (&(B[((((((int)blockIdx.x) * 327680) + (((int)threadIdx.x) * 2560)) + (k * 16)) + 32)])));
    tl::cp_async_commit();
    #pragma unroll
    for (int i_3 = 0; i_3 < 16; ++i_3) {
      scale_b_frag[i_3] = ((float)scales_b[((((((((int)blockIdx.x) * 20480) + ((((int)threadIdx.x) >> 6) * 10240)) + ((i_3 >> 1) * 1280)) + ((((int)threadIdx.x) & 3) * 320)) + ((i_3 & 1) * 160)) + k)]);
    }
    #pragma unroll
    for (int i_4 = 0; i_4 < 2; ++i_4) {
      fp8_e8_t condval;
      if ((((((((int)blockIdx.y) * 32) + (((((int)threadIdx.x) & 63) >> 5) * 16)) + (i_4 * 8)) + ((((int)threadIdx.x) & 31) >> 2)) < M)) {
        condval = scales_a[(((((((int64_t)((int)blockIdx.y)) * (int64_t)5120) + (((((int64_t)((int)threadIdx.x)) & (int64_t)63) >> (int64_t)5) * (int64_t)2560)) + (((int64_t)i_4) * (int64_t)1280)) + (((((int64_t)((int)threadIdx.x)) & (int64_t)31) >> (int64_t)2) * (int64_t)160)) + ((int64_t)k))];
      } else {
        condval = fp8_e8_t(0x0p+0f/*0.000000e+00*/);
      }
      scale_a_frag[i_4] = ((float)condval);
    }
    tl::cp_async_wait<3>();
    __syncthreads();
    {
      fp8_e4_t A_local[16];
      fp8_e4_t B_local[64];
      tl::ptx_ldmatrix_x4((&(((fp8_e4_t*)A_shared)[(((((k & 1) * 1024) + (((((int)threadIdx.x) & 63) >> 5) * 512)) + ((((int)threadIdx.x) & 15) * 32)) + (((((((int)threadIdx.x) & 31) >> 4) + ((((int)threadIdx.x) & 7) >> 2)) & 1) * 16))])), (&(A_local[0])));
      for (int i_5 = 0; i_5 < 4; ++i_5) {
        tl::ptx_ldmatrix_x4((&(((fp8_e4_t*)B_shared)[((((((((int)threadIdx.x) >> 6) * 2048) + (i_5 * 512)) + (((((int)threadIdx.x) & 31) >> 4) * 256)) + ((((int)threadIdx.x) & 7) * 32)) + (((((((int)threadIdx.x) & 15) >> 3) + ((((int)threadIdx.x) & 7) >> 2)) & 1) * 16))])), (&(B_local[(i_5 * 16)])));
      }
      for (int j = 0; j < 4; ++j) {
        tl::mma_sync<tl::DataType::kFloat8_e4m3, tl::DataType::kFloat8_e4m3, tl::DataType::kFloat32, 16, 8, 32, false, true>(reinterpret_cast<float*>(C_local + (j * 8)), reinterpret_cast<const unsigned*>(A_local + 0), reinterpret_cast<const unsigned*>(B_local + (j * 16)));
        tl::mma_sync<tl::DataType::kFloat8_e4m3, tl::DataType::kFloat8_e4m3, tl::DataType::kFloat32, 16, 8, 32, false, true>(reinterpret_cast<float*>(C_local + ((j * 8) + 4)), reinterpret_cast<const unsigned*>(A_local + 0), reinterpret_cast<const unsigned*>(B_local + ((j * 16) + 8)));
      }
    }
    __syncthreads();
    tl::cp_async_gs_conditional<8>((&(((fp8_e4_t*)A_shared)[(((((k & 1) * 1024) + ((((int)threadIdx.x) >> 2) * 32)) + (((((((int)threadIdx.x) & 31) >> 4) + ((((int)threadIdx.x) & 3) >> 1)) & 1) * 16)) + ((((int)threadIdx.x) & 1) * 8))])), (&(A[(((((((int64_t)((int)blockIdx.y)) * (int64_t)163840) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)2) * (int64_t)5120)) + (((int64_t)k) * (int64_t)32)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)3) * (int64_t)8)) + (int64_t)64)])), ((((((int)blockIdx.y) * 32) + (((int)threadIdx.x) >> 2)) < M) && (((((int)blockIdx.y) * 32) + (((int)threadIdx.x) >> 2)) < M)));
    tl::cp_async_commit();
    #pragma unroll
    for (int i_6 = 0; i_6 < 32; ++i_6) {
      C_local_accum[i_6] = (C_local_accum[i_6] + ((C_local[i_6] * scale_a_frag[((i_6 & 3) >> 1)]) * scale_b_frag[(((i_6 >> 2) * 2) + (i_6 & 1))]));
    }
    #pragma unroll
    for (int i_7 = 0; i_7 < 8; ++i_7) {
      float broadcast_var_2 = 0x0p+0f/*0.000000e+00*/;
      *(float4*)(C_local + (i_7 * 4)) = make_float4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2);
    }
  }
  tl::cp_async_wait<3>();
  __syncthreads();
  #pragma unroll
  for (int i_8 = 0; i_8 < 2; ++i_8) {
    *(fp4_e2_16_t*)(B_fp4_shared_local_cast_3_packed + 0) = *(fp4_e2_16_t*)(((fp4_e2_t*)B_fp4_shared) + ((i_8 * 1024) + (((int)threadIdx.x) * 8)));
    for (int vec_1 = 0; vec_1 < 4; ++vec_1) {
      fp8_e4_4_t __3;
      float4 __4;
      fp4_e2_4_t v__1 = *(fp4_e2_4_t*)(B_fp4_shared_local_cast_3_packed + (vec_1 * 2));
      ((float2*)(&__4))[0] = __tl_cvt_fp4x2_to_float2((reinterpret_cast<uint8_t*>(&v__1))[0]);
      ((float2*)(&__4))[1] = __tl_cvt_fp4x2_to_float2((reinterpret_cast<uint8_t*>(&v__1))[1]);
      (reinterpret_cast<__nv_fp8x2_storage_t*>(&__3))[0] = __nv_cvt_float2_to_fp8x2(((float2*)(&__4))[0], __NV_SATFINITE, __NV_E4M3);
      (reinterpret_cast<__nv_fp8x2_storage_t*>(&__3))[1] = __nv_cvt_float2_to_fp8x2(((float2*)(&__4))[1], __NV_SATFINITE, __NV_E4M3);
      *(fp8_e4_4_t*)(B_shared_local_cast_2 + (vec_1 * 4)) = __3;
    }
    *(fp8_e4_16_t*)(((fp8_e4_t*)B_shared) + (((i_8 * 2048) + ((((int)threadIdx.x) >> 1) * 32)) + (((((((int)threadIdx.x) & 15) >> 3) + (((int)threadIdx.x) & 1)) & 1) * 16))) = *(fp8_e4_16_t*)(B_shared_local_cast_2 + 0);
  }
  #pragma unroll
  for (int i_9 = 0; i_9 < 16; ++i_9) {
    scale_b_frag[i_9] = ((float)scales_b[((((((((int)blockIdx.x) * 20480) + ((((int)threadIdx.x) >> 6) * 10240)) + ((i_9 >> 1) * 1280)) + ((((int)threadIdx.x) & 3) * 320)) + ((i_9 & 1) * 160)) + 158)]);
  }
  #pragma unroll
  for (int i_10 = 0; i_10 < 2; ++i_10) {
    fp8_e8_t condval_1;
    if ((((((((int)blockIdx.y) * 32) + (((((int)threadIdx.x) & 63) >> 5) * 16)) + (i_10 * 8)) + ((((int)threadIdx.x) & 31) >> 2)) < M)) {
      condval_1 = scales_a[(((((((int64_t)((int)blockIdx.y)) * (int64_t)5120) + (((((int64_t)((int)threadIdx.x)) & (int64_t)63) >> (int64_t)5) * (int64_t)2560)) + (((int64_t)i_10) * (int64_t)1280)) + (((((int64_t)((int)threadIdx.x)) & (int64_t)31) >> (int64_t)2) * (int64_t)160)) + (int64_t)158)];
    } else {
      condval_1 = fp8_e8_t(0x0p+0f/*0.000000e+00*/);
    }
    scale_a_frag[i_10] = ((float)condval_1);
  }
  tl::cp_async_wait<2>();
  __syncthreads();
  {
    fp8_e4_t A_local_1[16];
    fp8_e4_t B_local_1[64];
    tl::ptx_ldmatrix_x4((&(((fp8_e4_t*)A_shared)[(((((((int)threadIdx.x) & 63) >> 5) * 512) + ((((int)threadIdx.x) & 15) * 32)) + (((((((int)threadIdx.x) & 31) >> 4) + ((((int)threadIdx.x) & 7) >> 2)) & 1) * 16))])), (&(A_local_1[0])));
    for (int i_11 = 0; i_11 < 4; ++i_11) {
      tl::ptx_ldmatrix_x4((&(((fp8_e4_t*)B_shared)[((((((((int)threadIdx.x) >> 6) * 2048) + (i_11 * 512)) + (((((int)threadIdx.x) & 31) >> 4) * 256)) + ((((int)threadIdx.x) & 7) * 32)) + (((((((int)threadIdx.x) & 15) >> 3) + ((((int)threadIdx.x) & 7) >> 2)) & 1) * 16))])), (&(B_local_1[(i_11 * 16)])));
    }
    for (int j_1 = 0; j_1 < 4; ++j_1) {
      tl::mma_sync<tl::DataType::kFloat8_e4m3, tl::DataType::kFloat8_e4m3, tl::DataType::kFloat32, 16, 8, 32, false, true>(reinterpret_cast<float*>(C_local + (j_1 * 8)), reinterpret_cast<const unsigned*>(A_local_1 + 0), reinterpret_cast<const unsigned*>(B_local_1 + (j_1 * 16)));
      tl::mma_sync<tl::DataType::kFloat8_e4m3, tl::DataType::kFloat8_e4m3, tl::DataType::kFloat32, 16, 8, 32, false, true>(reinterpret_cast<float*>(C_local + ((j_1 * 8) + 4)), reinterpret_cast<const unsigned*>(A_local_1 + 0), reinterpret_cast<const unsigned*>(B_local_1 + ((j_1 * 16) + 8)));
    }
  }
  #pragma unroll
  for (int i_12 = 0; i_12 < 32; ++i_12) {
    C_local_accum[i_12] = (C_local_accum[i_12] + ((C_local[i_12] * scale_a_frag[((i_12 & 3) >> 1)]) * scale_b_frag[(((i_12 >> 2) * 2) + (i_12 & 1))]));
  }
  #pragma unroll
  for (int i_13 = 0; i_13 < 8; ++i_13) {
    float broadcast_var_3 = 0x0p+0f/*0.000000e+00*/;
    *(float4*)(C_local + (i_13 * 4)) = make_float4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3);
  }
  tl::cp_async_wait<1>();
  __syncthreads();
  #pragma unroll
  for (int i_14 = 0; i_14 < 2; ++i_14) {
    *(fp4_e2_16_t*)(B_fp4_shared_local_cast_5_packed + 0) = *(fp4_e2_16_t*)(((fp4_e2_t*)B_fp4_shared) + (((i_14 * 1024) + (((int)threadIdx.x) * 8)) + 2048));
    for (int vec_2 = 0; vec_2 < 4; ++vec_2) {
      fp8_e4_4_t __5;
      float4 __6;
      fp4_e2_4_t v__2 = *(fp4_e2_4_t*)(B_fp4_shared_local_cast_5_packed + (vec_2 * 2));
      ((float2*)(&__6))[0] = __tl_cvt_fp4x2_to_float2((reinterpret_cast<uint8_t*>(&v__2))[0]);
      ((float2*)(&__6))[1] = __tl_cvt_fp4x2_to_float2((reinterpret_cast<uint8_t*>(&v__2))[1]);
      (reinterpret_cast<__nv_fp8x2_storage_t*>(&__5))[0] = __nv_cvt_float2_to_fp8x2(((float2*)(&__6))[0], __NV_SATFINITE, __NV_E4M3);
      (reinterpret_cast<__nv_fp8x2_storage_t*>(&__5))[1] = __nv_cvt_float2_to_fp8x2(((float2*)(&__6))[1], __NV_SATFINITE, __NV_E4M3);
      *(fp8_e4_4_t*)(B_shared_local_cast_4 + (vec_2 * 4)) = __5;
    }
    *(fp8_e4_16_t*)(((fp8_e4_t*)B_shared) + (((i_14 * 2048) + ((((int)threadIdx.x) >> 1) * 32)) + (((((((int)threadIdx.x) & 15) >> 3) + (((int)threadIdx.x) & 1)) & 1) * 16))) = *(fp8_e4_16_t*)(B_shared_local_cast_4 + 0);
  }
  #pragma unroll
  for (int i_15 = 0; i_15 < 16; ++i_15) {
    scale_b_frag[i_15] = ((float)scales_b[((((((((int)blockIdx.x) * 20480) + ((((int)threadIdx.x) >> 6) * 10240)) + ((i_15 >> 1) * 1280)) + ((((int)threadIdx.x) & 3) * 320)) + ((i_15 & 1) * 160)) + 159)]);
  }
  #pragma unroll
  for (int i_16 = 0; i_16 < 2; ++i_16) {
    fp8_e8_t condval_2;
    if ((((((((int)blockIdx.y) * 32) + (((((int)threadIdx.x) & 63) >> 5) * 16)) + (i_16 * 8)) + ((((int)threadIdx.x) & 31) >> 2)) < M)) {
      condval_2 = scales_a[(((((((int64_t)((int)blockIdx.y)) * (int64_t)5120) + (((((int64_t)((int)threadIdx.x)) & (int64_t)63) >> (int64_t)5) * (int64_t)2560)) + (((int64_t)i_16) * (int64_t)1280)) + (((((int64_t)((int)threadIdx.x)) & (int64_t)31) >> (int64_t)2) * (int64_t)160)) + (int64_t)159)];
    } else {
      condval_2 = fp8_e8_t(0x0p+0f/*0.000000e+00*/);
    }
    scale_a_frag[i_16] = ((float)condval_2);
  }
  tl::cp_async_wait<0>();
  __syncthreads();
  {
    fp8_e4_t A_local_2[16];
    fp8_e4_t B_local_2[64];
    tl::ptx_ldmatrix_x4((&(((fp8_e4_t*)A_shared)[((((((((int)threadIdx.x) & 63) >> 5) * 512) + ((((int)threadIdx.x) & 15) * 32)) + (((((((int)threadIdx.x) & 31) >> 4) + ((((int)threadIdx.x) & 7) >> 2)) & 1) * 16)) + 1024)])), (&(A_local_2[0])));
    for (int i_17 = 0; i_17 < 4; ++i_17) {
      tl::ptx_ldmatrix_x4((&(((fp8_e4_t*)B_shared)[((((((((int)threadIdx.x) >> 6) * 2048) + (i_17 * 512)) + (((((int)threadIdx.x) & 31) >> 4) * 256)) + ((((int)threadIdx.x) & 7) * 32)) + (((((((int)threadIdx.x) & 15) >> 3) + ((((int)threadIdx.x) & 7) >> 2)) & 1) * 16))])), (&(B_local_2[(i_17 * 16)])));
    }
    for (int j_2 = 0; j_2 < 4; ++j_2) {
      tl::mma_sync<tl::DataType::kFloat8_e4m3, tl::DataType::kFloat8_e4m3, tl::DataType::kFloat32, 16, 8, 32, false, true>(reinterpret_cast<float*>(C_local + (j_2 * 8)), reinterpret_cast<const unsigned*>(A_local_2 + 0), reinterpret_cast<const unsigned*>(B_local_2 + (j_2 * 16)));
      tl::mma_sync<tl::DataType::kFloat8_e4m3, tl::DataType::kFloat8_e4m3, tl::DataType::kFloat32, 16, 8, 32, false, true>(reinterpret_cast<float*>(C_local + ((j_2 * 8) + 4)), reinterpret_cast<const unsigned*>(A_local_2 + 0), reinterpret_cast<const unsigned*>(B_local_2 + ((j_2 * 16) + 8)));
    }
  }
  #pragma unroll
  for (int i_18 = 0; i_18 < 32; ++i_18) {
    C_local_accum[i_18] = (C_local_accum[i_18] + ((C_local[i_18] * scale_a_frag[((i_18 & 3) >> 1)]) * scale_b_frag[(((i_18 >> 2) * 2) + (i_18 & 1))]));
  }
  #pragma unroll
  for (int i_19 = 0; i_19 < 8; ++i_19) {
    float broadcast_var_4 = 0x0p+0f/*0.000000e+00*/;
    *(float4*)(C_local + (i_19 * 4)) = make_float4(broadcast_var_4, broadcast_var_4, broadcast_var_4, broadcast_var_4);
  }
  __syncthreads();
  #pragma unroll
  for (int i_20 = 0; i_20 < 4; ++i_20) {
    tl::ptx_stmatrix_m8n8_x4((&(((bfloat16_t*)C_shared)[(((((((((int)threadIdx.x) & 63) >> 5) * 2048) + ((((int)threadIdx.x) & 15) * 128)) + ((((int)threadIdx.x) >> 6) * 64)) + (i_20 * 16)) + (((((int)threadIdx.x) & 31) >> 4) * 8))])), __pack_half2(((bfloat16_t)C_local_accum[(i_20 * 8)]), ((bfloat16_t)C_local_accum[((i_20 * 8) + 1)])), __pack_half2(((bfloat16_t)C_local_accum[((i_20 * 8) + 2)]), ((bfloat16_t)C_local_accum[((i_20 * 8) + 3)])), __pack_half2(((bfloat16_t)C_local_accum[((i_20 * 8) + 4)]), ((bfloat16_t)C_local_accum[((i_20 * 8) + 5)])), __pack_half2(((bfloat16_t)C_local_accum[((i_20 * 8) + 6)]), ((bfloat16_t)C_local_accum[((i_20 * 8) + 7)])));
  }
  __syncthreads();
  #pragma unroll
  for (int i_21 = 0; i_21 < 4; ++i_21) {
    if ((((((int)blockIdx.y) * 32) + (i_21 * 8)) + (((int)threadIdx.x) >> 4)) < M) {
      *(uint4*)(C + (((((((int64_t)((int)blockIdx.y)) * (int64_t)73728) + (((int64_t)i_21) * (int64_t)18432)) + ((((int64_t)((int)threadIdx.x)) >> (int64_t)4) * (int64_t)2304)) + (((int64_t)((int)blockIdx.x)) * (int64_t)128)) + ((((int64_t)((int)threadIdx.x)) & (int64_t)15) * (int64_t)8))) = *(uint4*)(((bfloat16_t*)C_shared) + ((i_21 * 1024) + (((int)threadIdx.x) * 8)));
    }
  }
}

