cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_qwen_gqa LANGUAGES CXX CUDA)
  enable_testing()
endif()
find_package(CUDAToolkit REQUIRED)
set(MIRAGE_QWEN_FA2_SOURCE_ROOT "" CACHE PATH "Pinned FA2 source root")
set(MIRAGE_QWEN_FA2_CUTLASS_ROOT "" CACHE PATH "Pinned FA2 CUTLASS root")
if(NOT EXISTS "${MIRAGE_QWEN_FA2_SOURCE_ROOT}/csrc/flash_attn/src/flash_fwd_kernel.h" OR
   NOT EXISTS "${MIRAGE_QWEN_FA2_CUTLASS_ROOT}/include/cute/tensor.hpp")
  message(FATAL_ERROR "Pinned FA2 and its CUTLASS source roots are required")
endif()
add_library(mirage_qwen_gqa STATIC src/plugin.cpp cuda/gqa.cu)
set_target_properties(mirage_qwen_gqa PROPERTIES CXX_STANDARD 20 CUDA_STANDARD 20
  POSITION_INDEPENDENT_CODE ON CUDA_ARCHITECTURES "121-real")
target_include_directories(mirage_qwen_gqa PUBLIC include "${CMAKE_CURRENT_SOURCE_DIR}/../../../include"
  PRIVATE src "${MIRAGE_QWEN_FA2_SOURCE_ROOT}/csrc/flash_attn/src" "${MIRAGE_QWEN_FA2_CUTLASS_ROOT}/include")
target_compile_definitions(mirage_qwen_gqa PRIVATE FLASHATTENTION_DISABLE_DROPOUT
  FLASHATTENTION_DISABLE_BACKWARD FLASHATTENTION_DISABLE_ALIBI FLASHATTENTION_DISABLE_SOFTCAP
  FLASHATTENTION_DISABLE_LOCAL FLASHATTENTION_DISABLE_UNEVEN_K)
target_compile_options(mirage_qwen_gqa PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Werror>
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math;--expt-relaxed-constexpr;--expt-extended-lambda>)
target_link_libraries(mirage_qwen_gqa PUBLIC CUDA::cuda_driver CUDA::cudart)
add_library(mirage_qwen_gqa_test SHARED tools/harness.cpp)
set_target_properties(mirage_qwen_gqa_test PROPERTIES CXX_STANDARD 20)
target_link_libraries(mirage_qwen_gqa_test PRIVATE mirage_qwen_gqa)
