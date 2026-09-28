cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_glm_moe_dsa_sparse_mla LANGUAGES CXX)
endif()

option(MIRAGE_GLM_MOE_DSA_SPARSE_MLA_ENABLE_CUDA "Build the bounded native Sparse MLA Plugin" OFF)
enable_testing()
find_package(Threads REQUIRED)
add_executable(mirage_glm_moe_dsa_sparse_mla_plugin_contract_test
  src/plugin.cpp tests/plugin_contract_test.cpp)
target_compile_features(mirage_glm_moe_dsa_sparse_mla_plugin_contract_test PRIVATE cxx_std_20)
target_include_directories(mirage_glm_moe_dsa_sparse_mla_plugin_contract_test
  PRIVATE tests/fakes ../qkv_a/tests/fakes include ../../../include)
target_link_libraries(mirage_glm_moe_dsa_sparse_mla_plugin_contract_test PRIVATE Threads::Threads)
target_compile_options(mirage_glm_moe_dsa_sparse_mla_plugin_contract_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_glm_moe_dsa_sparse_mla_plugin_contract_test
  COMMAND mirage_glm_moe_dsa_sparse_mla_plugin_contract_test)
set_tests_properties(mirage_glm_moe_dsa_sparse_mla_plugin_contract_test PROPERTIES TIMEOUT 30)

if(MIRAGE_GLM_MOE_DSA_SPARSE_MLA_ENABLE_CUDA)
  find_package(CUDAToolkit 13.0 REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(MIRAGE_SPARSE_MLA_FLASHINFER_INCLUDE_DIR "" CACHE PATH "Pinned FlashInfer native include root")
  if(NOT EXISTS "${MIRAGE_SPARSE_MLA_FLASHINFER_INCLUDE_DIR}/flashinfer/attention/sparse_mla_sm120/decode_dsv3_2_kernel.cuh")
    message(FATAL_ERROR "Sparse MLA requires the pinned native FlashInfer headers")
  endif()
  file(GLOB_RECURSE native_headers CONFIGURE_DEPENDS
    "${MIRAGE_SPARSE_MLA_FLASHINFER_INCLUDE_DIR}/flashinfer/attention/sparse_mla_sm120/*.cuh"
    "${MIRAGE_SPARSE_MLA_FLASHINFER_INCLUDE_DIR}/flashinfer/attention/sparse_mla_sm120/*.h")
  set(generated_headers)
  foreach(module attention metadata)
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/cuda/${module}_m1.cu")
    set(cubin "${CMAKE_CURRENT_BINARY_DIR}/sparse_mla_${module}.cubin")
    set(header "${CMAKE_CURRENT_BINARY_DIR}/sparse_mla_${module}_cubin.hpp")
    set(attestation "${CMAKE_CURRENT_BINARY_DIR}/sparse_mla_${module}_build.json")
    if(module STREQUAL "attention")
      set(options -std=c++17 -use_fast_math -Xfatbin=-compress-all
        -DFLASHINFER_ENABLE_F16 -DFLASHINFER_ENABLE_BF16 -DFLASHINFER_ENABLE_FP8_E4M3
        -DFLASHINFER_ENABLE_FP8_E5M2 -DFLASHINFER_ENABLE_FP8_E8M0 -DFLASHINFER_ENABLE_FP4_E2M1
        -DNDEBUG -O3 -gencode=arch=compute_120f,code=sm_120f
        -I${MIRAGE_SPARSE_MLA_FLASHINFER_INCLUDE_DIR}
        --ptxas-options=--verbose,--warn-on-local-memory-usage)
    else()
      set(options -std=c++20 -O3 -arch=sm_120)
    endif()
    add_custom_command(OUTPUT ${cubin} ${header} ${attestation}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/attest_build.py
        --kind ${module} --source ${source} --include-root ${MIRAGE_SPARSE_MLA_FLASHINFER_INCLUDE_DIR}
        --check-source-only
      COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} ${source} -cubin -o ${cubin} ${options}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/attest_build.py
        --kind ${module} --source ${source} --include-root ${MIRAGE_SPARSE_MLA_FLASHINFER_INCLUDE_DIR}
        --cubin ${cubin} --cuda-root ${CUDAToolkit_LIBRARY_ROOT} --output ${attestation}
      COMMAND ${CMAKE_COMMAND} -DINPUT=${cubin} -DSOURCE=${source} -DOUTPUT=${header}
        -DSYMBOL_PREFIX=sparse_mla_${module} -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/embed_cubin.cmake
      DEPENDS ${source} tools/attest_build.py ${native_headers}
        ../cmake/embed_cubin.cmake ../../deepgemm_aot/tools/aot_freeze_support.py
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../../src/mirage/io_reader.py
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../../reports/glm53-753b-plan-review/sparse-mla-measurement.json
      VERBATIM)
    list(APPEND generated_headers ${header})
  endforeach()
  add_custom_target(mirage_glm_moe_dsa_sparse_mla_cubins DEPENDS ${generated_headers})
  add_library(mirage_glm_moe_dsa_sparse_mla_plugin STATIC src/plugin.cpp ${generated_headers})
  target_compile_features(mirage_glm_moe_dsa_sparse_mla_plugin PUBLIC cxx_std_20)
  target_include_directories(mirage_glm_moe_dsa_sparse_mla_plugin PUBLIC include ../../../include
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(mirage_glm_moe_dsa_sparse_mla_plugin PRIVATE CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_sparse_mla_plugin PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(mirage_glm_moe_dsa_sparse_mla_native_probe tools/native_probe.cpp)
  target_compile_features(mirage_glm_moe_dsa_sparse_mla_native_probe PRIVATE cxx_std_20)
  target_link_libraries(mirage_glm_moe_dsa_sparse_mla_native_probe PRIVATE
    mirage_glm_moe_dsa_sparse_mla_plugin CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_sparse_mla_native_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
