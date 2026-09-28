cmake_minimum_required(VERSION 3.24)
project(mirage_glm_moe_dsa_native_reference LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "121-real")
endif()

find_package(CUDAToolkit REQUIRED)
add_subdirectory(../../plugins/glm_moe_dsa
                 ${CMAKE_CURRENT_BINARY_DIR}/glm_moe_dsa_plugin)

add_library(mirage_glm_moe_dsa_reference_backend STATIC
            reference_routed_backend.cu)
target_include_directories(
  mirage_glm_moe_dsa_reference_backend
  PUBLIC . ../../plugins/glm_moe_dsa/include ../../include
)
target_link_libraries(
  mirage_glm_moe_dsa_reference_backend
  PUBLIC mirage_glm_moe_dsa_routed_expert CUDA::cudart
)
set_target_properties(
  mirage_glm_moe_dsa_reference_backend
  PROPERTIES CUDA_SEPARABLE_COMPILATION ON
)
