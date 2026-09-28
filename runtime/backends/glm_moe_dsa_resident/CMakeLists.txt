cmake_minimum_required(VERSION 3.24)
project(mirage_glm_moe_dsa_resident LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT TARGET nlohmann_json::nlohmann_json)
  include(FetchContent)
  find_package(nlohmann_json 3.12.0 QUIET)
  if(NOT nlohmann_json_FOUND)
    set(JSON_BuildTests OFF CACHE INTERNAL "")
    FetchContent_Declare(nlohmann_json
      URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
      URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(nlohmann_json)
  endif()
endif()

option(MIRAGE_GLM_MOE_DSA_RESIDENT_ENABLE_SANITIZERS
       "Enable address/undefined sanitizers for host contract tests" OFF)
option(MIRAGE_GLM_MOE_DSA_RESIDENT_ENABLE_CUDA
       "Build the sm_121 M=1 Router candidate plugin" OFF)
option(MIRAGE_GLM_MOE_DSA_SHARED_ENABLE_CUDA_DRIVER
       "Build the standalone shared Expert CUDA Driver candidate/harness" OFF)

function(mirage_resident_warnings target)
  target_compile_options(
    ${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Werror>
    # nvcc's generated host stubs use GNU line directives, so pedantic is
    # meaningful for our C++ sources, not for those generated translation units.
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)
  if(MIRAGE_GLM_MOE_DSA_RESIDENT_ENABLE_SANITIZERS AND
     CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(
      ${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer;-fsanitize=address,undefined>)
    target_link_options(
      ${target} PRIVATE
      $<$<LINK_LANGUAGE:CXX>:-fsanitize=address,undefined>)
  endif()
endfunction()

add_library(mirage_glm_moe_dsa_resident_contract STATIC src/contract.cpp)
target_include_directories(
  mirage_glm_moe_dsa_resident_contract
  PUBLIC include ../../include)
mirage_resident_warnings(mirage_glm_moe_dsa_resident_contract)

add_library(mirage_glm_moe_dsa_shared_executor STATIC
            src/shared_executor.cpp)
target_include_directories(
  mirage_glm_moe_dsa_shared_executor
  PUBLIC include ../../include)
target_link_libraries(mirage_glm_moe_dsa_shared_executor
                      PUBLIC mirage_glm_moe_dsa_resident_contract)
mirage_resident_warnings(mirage_glm_moe_dsa_shared_executor)

enable_testing()

add_executable(mirage_glm_moe_dsa_resident_contract_test
               tests/contract_test.cpp)
target_link_libraries(mirage_glm_moe_dsa_resident_contract_test
                      PRIVATE mirage_glm_moe_dsa_resident_contract)
mirage_resident_warnings(mirage_glm_moe_dsa_resident_contract_test)
add_test(NAME mirage_glm_moe_dsa_resident_contract_test
         COMMAND mirage_glm_moe_dsa_resident_contract_test)

add_executable(mirage_glm_moe_dsa_shared_executor_test
               tests/shared_executor_test.cpp)
target_link_libraries(mirage_glm_moe_dsa_shared_executor_test
                      PRIVATE mirage_glm_moe_dsa_shared_executor)
mirage_resident_warnings(mirage_glm_moe_dsa_shared_executor_test)
add_test(NAME mirage_glm_moe_dsa_shared_executor_test
         COMMAND mirage_glm_moe_dsa_shared_executor_test)

add_executable(mirage_glm_moe_dsa_router_semantics_test
               tests/router_semantics_test.cpp)
mirage_resident_warnings(mirage_glm_moe_dsa_router_semantics_test)
add_test(NAME mirage_glm_moe_dsa_router_semantics_test
         COMMAND mirage_glm_moe_dsa_router_semantics_test)

add_library(mirage_glm_moe_dsa_resident_plugin_host_test STATIC
            src/plugin.cpp tests/fake_cuda_dispatch.cpp)
target_include_directories(
  mirage_glm_moe_dsa_resident_plugin_host_test
  PUBLIC include ../../include
  PRIVATE src)
target_link_libraries(
  mirage_glm_moe_dsa_resident_plugin_host_test
  PUBLIC mirage_glm_moe_dsa_resident_contract)
mirage_resident_warnings(mirage_glm_moe_dsa_resident_plugin_host_test)

add_executable(mirage_glm_moe_dsa_resident_plugin_contract_test
               tests/plugin_contract_test.cpp)
target_link_libraries(
  mirage_glm_moe_dsa_resident_plugin_contract_test
  PRIVATE mirage_glm_moe_dsa_resident_plugin_host_test)
mirage_resident_warnings(mirage_glm_moe_dsa_resident_plugin_contract_test)
add_test(NAME mirage_glm_moe_dsa_resident_plugin_contract_test
         COMMAND mirage_glm_moe_dsa_resident_plugin_contract_test)

# The same Driver implementation is exercised through host-only dependency
# adapters. Neither CUDA nor JSON parsing is linked into this test target.
add_executable(mirage_glm_moe_dsa_shared_driver_test
               src/driver_shared_bundle.cpp src/shared_plugin.cpp tests/fake_shared_driver.cpp
               tests/driver_shared_bundle_test.cpp)
target_include_directories(mirage_glm_moe_dsa_shared_driver_test
  PRIVATE tests/fakes tests ../deepgemm_aot/include)
target_link_libraries(mirage_glm_moe_dsa_shared_driver_test
  PRIVATE mirage_glm_moe_dsa_shared_executor nlohmann_json::nlohmann_json)
mirage_resident_warnings(mirage_glm_moe_dsa_shared_driver_test)
add_test(NAME mirage_glm_moe_dsa_shared_driver_test
  COMMAND mirage_glm_moe_dsa_shared_driver_test)

find_package(OpenSSL 3.0...<4 REQUIRED COMPONENTS Crypto)
add_library(mirage_glm_moe_dsa_shared_acceptance STATIC
            tools/shared_fixture.cpp ../../src/sha256.cpp)
target_include_directories(mirage_glm_moe_dsa_shared_acceptance
  PUBLIC tools PRIVATE ../../src)
target_link_libraries(mirage_glm_moe_dsa_shared_acceptance PUBLIC nlohmann_json::nlohmann_json OpenSSL::Crypto)
mirage_resident_warnings(mirage_glm_moe_dsa_shared_acceptance)
add_executable(mirage_glm_moe_dsa_shared_fixture_test tests/shared_fixture_test.cpp)
target_include_directories(mirage_glm_moe_dsa_shared_fixture_test PRIVATE ../../src)
target_link_libraries(mirage_glm_moe_dsa_shared_fixture_test PRIVATE mirage_glm_moe_dsa_shared_acceptance)
mirage_resident_warnings(mirage_glm_moe_dsa_shared_fixture_test)
add_test(NAME mirage_glm_moe_dsa_shared_fixture_test COMMAND mirage_glm_moe_dsa_shared_fixture_test)

add_executable(mirage_glm_moe_dsa_router_comparison_test tools/router_m1_harness_test.cpp)
target_link_libraries(mirage_glm_moe_dsa_router_comparison_test PRIVATE nlohmann_json::nlohmann_json)
mirage_resident_warnings(mirage_glm_moe_dsa_router_comparison_test)
add_test(NAME mirage_glm_moe_dsa_router_comparison_test COMMAND mirage_glm_moe_dsa_router_comparison_test)

if(MIRAGE_GLM_MOE_DSA_SHARED_ENABLE_CUDA_DRIVER)
  find_package(CUDAToolkit 13.0 REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  if(NOT TARGET mirage_deepgemm_aot_driver)
    set(MIRAGE_DEEPGEMM_AOT_ENABLE_CUDA_DRIVER ON)
    add_subdirectory(../deepgemm_aot ${CMAKE_CURRENT_BINARY_DIR}/deepgemm)
  endif()
  set(shared_glue_source ${CMAKE_CURRENT_SOURCE_DIR}/cuda/shared_m1_glue.cu)
  set(shared_glue_cubin ${CMAKE_CURRENT_BINARY_DIR}/shared_m1.cubin)
  set(shared_glue_header ${CMAKE_CURRENT_BINARY_DIR}/shared_m1_cubin.hpp)
  set(shared_glue_attestation ${CMAKE_CURRENT_BINARY_DIR}/shared_m1_build.json)
  add_custom_command(OUTPUT ${shared_glue_cubin} ${shared_glue_header} ${shared_glue_attestation}
    COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} --cubin --std=c++20 -O3
            -arch=sm_120 -o ${shared_glue_cubin} ${shared_glue_source}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/attest_shared_glue.py
            --cuda-root ${CUDAToolkit_LIBRARY_ROOT} --source ${shared_glue_source}
            --cubin ${shared_glue_cubin} --output ${shared_glue_attestation}
    COMMAND ${CMAKE_COMMAND} -DINPUT=${shared_glue_cubin} -DSOURCE=${shared_glue_source}
            -DOUTPUT=${shared_glue_header} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_cubin.cmake
    DEPENDS ${shared_glue_source} tools/attest_shared_glue.py cmake/embed_cubin.cmake
    VERBATIM)
  add_library(mirage_glm_moe_dsa_shared_driver STATIC
              src/driver_shared_bundle.cpp src/shared_plugin.cpp ${shared_glue_header})
  target_include_directories(mirage_glm_moe_dsa_shared_driver
    PUBLIC include ../../include PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(mirage_glm_moe_dsa_shared_driver
    PUBLIC mirage_glm_moe_dsa_shared_executor mirage_deepgemm_aot_driver CUDA::cuda_driver)
  mirage_resident_warnings(mirage_glm_moe_dsa_shared_driver)
  add_executable(mirage_glm_moe_dsa_shared_m1_harness tools/shared_m1_harness.cpp)
  target_include_directories(mirage_glm_moe_dsa_shared_m1_harness PRIVATE ../../src)
  target_link_libraries(mirage_glm_moe_dsa_shared_m1_harness
    PRIVATE mirage_glm_moe_dsa_shared_driver mirage_glm_moe_dsa_shared_acceptance CUDA::cuda_driver)
  mirage_resident_warnings(mirage_glm_moe_dsa_shared_m1_harness)
endif()

if(MIRAGE_GLM_MOE_DSA_RESIDENT_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "121-real")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit 13.0 REQUIRED)

  add_library(mirage_glm_moe_dsa_resident_plugin STATIC
              src/plugin.cpp
              cuda/router_gate_m1.cu
              cuda/router_topk_m1.cu)
  target_include_directories(
    mirage_glm_moe_dsa_resident_plugin
    PUBLIC include ../../include
    PRIVATE src)
  target_link_libraries(
    mirage_glm_moe_dsa_resident_plugin
    PUBLIC mirage_glm_moe_dsa_resident_contract
    PRIVATE CUDA::cudart CUDA::cuda_driver)
  set_target_properties(
    mirage_glm_moe_dsa_resident_plugin
    PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON
               CUDA_EXTENSIONS OFF)
  mirage_resident_warnings(mirage_glm_moe_dsa_resident_plugin)

  add_executable(mirage_glm_moe_dsa_resident_cuda_test
                 tests/router_cuda_test.cu)
  target_link_libraries(
    mirage_glm_moe_dsa_resident_cuda_test
    PRIVATE mirage_glm_moe_dsa_resident_plugin CUDA::cudart)
  set_target_properties(
    mirage_glm_moe_dsa_resident_cuda_test
    PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON
               CUDA_EXTENSIONS OFF)
  mirage_resident_warnings(mirage_glm_moe_dsa_resident_cuda_test)
  add_test(NAME mirage_glm_moe_dsa_resident_cuda_test
           COMMAND mirage_glm_moe_dsa_resident_cuda_test)

  add_executable(mirage_glm_moe_dsa_router_m1_harness tools/router_m1_harness.cpp)
  target_include_directories(mirage_glm_moe_dsa_router_m1_harness PRIVATE ../../src)
  target_link_libraries(mirage_glm_moe_dsa_router_m1_harness
    PRIVATE mirage_glm_moe_dsa_resident_plugin mirage_glm_moe_dsa_shared_acceptance
            CUDA::cuda_driver)
  mirage_resident_warnings(mirage_glm_moe_dsa_router_m1_harness)
endif()
