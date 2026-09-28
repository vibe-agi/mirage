cmake_minimum_required(VERSION 3.24)
project(mirage_glm_moe_dsa_fixed_routed_harness LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)
find_package(nlohmann_json 3.12.0 QUIET)
if(NOT nlohmann_json_FOUND)
  set(JSON_BuildTests OFF CACHE INTERNAL "")
  FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH
      SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(nlohmann_json)
endif()

option(MIRAGE_GLM_MOE_DSA_BUILD_CUDA_HARNESS
       "Build the SM121 fixed routed Expert numerical harness" OFF)

if(MIRAGE_GLM_MOE_DSA_BUILD_CUDA_HARNESS)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "121-real")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_subdirectory(../glm_moe_dsa_native
                   ${CMAKE_CURRENT_BINARY_DIR}/glm_moe_dsa_native)
else()
  add_subdirectory(../../plugins/glm_moe_dsa
                   ${CMAKE_CURRENT_BINARY_DIR}/glm_moe_dsa_plugin)
endif()

find_package(OpenSSL 3.0...<4 REQUIRED COMPONENTS Crypto)
add_library(mirage_glm_moe_dsa_fixed_contract STATIC
            fixed_routed_expert_contract.cpp
            ../../src/sha256.cpp)
target_include_directories(
  mirage_glm_moe_dsa_fixed_contract
  PUBLIC . ../../include ../../plugins/glm_moe_dsa/include
  PRIVATE ../../src
)
target_link_libraries(
  mirage_glm_moe_dsa_fixed_contract
  PUBLIC nlohmann_json::nlohmann_json OpenSSL::Crypto
)
target_compile_options(
  mirage_glm_moe_dsa_fixed_contract
  PRIVATE -Wall -Wextra -Wpedantic -Werror
)

enable_testing()
add_executable(mirage_glm_moe_dsa_fixed_contract_test
               fixed_routed_expert_contract_test.cpp)
target_link_libraries(
  mirage_glm_moe_dsa_fixed_contract_test
  PRIVATE mirage_glm_moe_dsa_fixed_contract
          mirage_glm_moe_dsa_routed_expert
)
target_compile_options(
  mirage_glm_moe_dsa_fixed_contract_test
  PRIVATE -Wall -Wextra -Wpedantic -Werror
)
add_test(NAME mirage_glm_moe_dsa_fixed_contract_test
         COMMAND mirage_glm_moe_dsa_fixed_contract_test)

if(MIRAGE_GLM_MOE_DSA_BUILD_CUDA_HARNESS)
  add_executable(
    mirage_glm_moe_dsa_fixed_routed_expert_harness
    fixed_routed_expert_harness.cpp
    fixed_routed_expert_cuda.cu
  )
  target_include_directories(
    mirage_glm_moe_dsa_fixed_routed_expert_harness
    PRIVATE . ../glm_moe_dsa_native ../../src
  )
  target_link_libraries(
    mirage_glm_moe_dsa_fixed_routed_expert_harness
    PRIVATE mirage_glm_moe_dsa_fixed_contract
            mirage_glm_moe_dsa_reference_backend
            CUDA::cudart
            nlohmann_json::nlohmann_json
  )
  target_compile_options(
    mirage_glm_moe_dsa_fixed_routed_expert_harness
    PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Werror>
      # nvcc 13 emits GNU-style line directives in its generated host stub;
      # GCC diagnoses those under -Wpedantic before it reaches Mirage source.
      # Keep source warnings fatal while excluding that toolchain-owned warning.
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>
  )
  set_target_properties(
    mirage_glm_moe_dsa_fixed_routed_expert_harness
    PROPERTIES CUDA_SEPARABLE_COMPILATION ON
               CUDA_RESOLVE_DEVICE_SYMBOLS ON
  )
endif()
