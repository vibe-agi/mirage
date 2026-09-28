cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_glm_moe_dsa_dense_ffn LANGUAGES CXX)
endif()
option(MIRAGE_GLM_MOE_DSA_DENSE_FFN_ENABLE_CUDA "Build measured five-launch dense FFN" OFF)
enable_testing()
add_executable(mirage_glm_moe_dsa_dense_ffn_plugin_contract_test src/plugin.cpp tests/plugin_contract_test.cpp)
target_compile_features(mirage_glm_moe_dsa_dense_ffn_plugin_contract_test PRIVATE cxx_std_20)
target_include_directories(mirage_glm_moe_dsa_dense_ffn_plugin_contract_test PRIVATE tests/fakes include ../../../include)
target_compile_options(mirage_glm_moe_dsa_dense_ffn_plugin_contract_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_glm_moe_dsa_dense_ffn_plugin_contract_test COMMAND mirage_glm_moe_dsa_dense_ffn_plugin_contract_test)
set_tests_properties(mirage_glm_moe_dsa_dense_ffn_plugin_contract_test PROPERTIES TIMEOUT 30)

if(MIRAGE_GLM_MOE_DSA_DENSE_FFN_ENABLE_CUDA)
  find_package(CUDAToolkit 13.0 REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(MIRAGE_DENSE_FFN_DEEPGEMM_INCLUDE_DIR "" CACHE PATH "Pinned DeepGEMM native includes")
  if(NOT EXISTS "${MIRAGE_DENSE_FFN_DEEPGEMM_INCLUDE_DIR}/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh")
    message(FATAL_ERROR "Dense FFN requires the pinned native DeepGEMM headers")
  endif()
  file(GLOB_RECURSE native_headers CONFIGURE_DEPENDS
    "${MIRAGE_DENSE_FFN_DEEPGEMM_INCLUDE_DIR}/*.h"
    "${MIRAGE_DENSE_FFN_DEEPGEMM_INCLUDE_DIR}/*.hpp"
    "${MIRAGE_DENSE_FFN_DEEPGEMM_INCLUDE_DIR}/*.cuh")
  set(overlay "${CMAKE_CURRENT_BINARY_DIR}/stage-release-override")
  set(overlay_header "${overlay}/include/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh")
  set(overlay_receipt "${overlay}/receipt.json")
  get_filename_component(overlay_tool "${CMAKE_CURRENT_SOURCE_DIR}/../tools/sm120_stage_release_override.py" ABSOLUTE)
  add_custom_command(OUTPUT ${overlay_header} ${overlay_receipt}
    COMMAND ${Python3_EXECUTABLE} ${overlay_tool} --include-root ${MIRAGE_DENSE_FFN_DEEPGEMM_INCLUDE_DIR} --output ${overlay}
    DEPENDS ${overlay_tool} ../patches/sm120-math-stage-release.patch
      ../../deepgemm_aot/tools/aot_freeze_support.py
      ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/native-kernels/LICENSE.deepgemm.txt
      ${MIRAGE_DENSE_FFN_DEEPGEMM_INCLUDE_DIR}/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh
    VERBATIM)
  set(generated_headers)
  foreach(module gate_up down quant activation)
    set(override_arguments)
    set(override_dependencies)
    if(module STREQUAL "gate_up" OR module STREQUAL "down")
      set(source "${CMAKE_CURRENT_SOURCE_DIR}/cuda/${module}_m1.cu")
      set(seed "0xffd68a7")
      if(module STREQUAL "down")
        set(seed "0xb2788c8")
      endif()
      set(options -I${overlay}/include -std=c++20 --diag-suppress=39,161,174,177,186,940
        --ptxas-options=--register-usage-level=10 --ptxas-options=--verbose,--warn-on-local-memory-usage
        -I${MIRAGE_DENSE_FFN_DEEPGEMM_INCLUDE_DIR} -gencode=arch=compute_120f,code=sm_120f
        --compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi
        -O3 --expt-relaxed-constexpr --expt-extended-lambda --frandom-seed=${seed})
      set(override_arguments --override-root ${overlay})
      set(override_dependencies ${overlay_header} ${overlay_receipt})
    else()
      set(source "${CMAKE_CURRENT_SOURCE_DIR}/cuda/activation_m1.cu")
      if(module STREQUAL "quant")
        set(source "${CMAKE_CURRENT_SOURCE_DIR}/../cuda/shared_m1_glue.cu")
      endif()
      set(options --std=c++20 -O3 -arch=sm_120)
    endif()
    set(cubin "${CMAKE_CURRENT_BINARY_DIR}/dense_${module}.cubin")
    set(header "${CMAKE_CURRENT_BINARY_DIR}/dense_${module}_cubin.hpp")
    set(attestation "${CMAKE_CURRENT_BINARY_DIR}/dense_${module}_build.json")
    add_custom_command(OUTPUT ${cubin} ${header} ${attestation}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/attest_build.py
        --kind ${module} --source ${source} --include-root ${MIRAGE_DENSE_FFN_DEEPGEMM_INCLUDE_DIR}
        --cuda-root ${CUDAToolkit_LIBRARY_ROOT} --check-source-only ${override_arguments}
      COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} ${source} -cubin -o ${cubin} ${options}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/attest_build.py
        --kind ${module} --source ${source} --include-root ${MIRAGE_DENSE_FFN_DEEPGEMM_INCLUDE_DIR}
        --cuda-root ${CUDAToolkit_LIBRARY_ROOT} --cubin ${cubin} --output ${attestation} ${override_arguments}
      COMMAND ${CMAKE_COMMAND} -DINPUT=${cubin} -DSOURCE=${source} -DOUTPUT=${header}
        -DSYMBOL_PREFIX=dense_${module} -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/embed_cubin.cmake
      DEPENDS ${source} tools/attest_build.py ${native_headers} ${override_dependencies}
        ../cmake/embed_cubin.cmake ../../deepgemm_aot/tools/aot_freeze_support.py
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../../src/mirage/io_reader.py
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../../reports/glm53-753b-plan-review/dense-ffn-measurement.json
      VERBATIM)
    list(APPEND generated_headers ${header})
  endforeach()
  add_custom_target(mirage_glm_moe_dsa_dense_ffn_cubins DEPENDS ${generated_headers})
  add_library(mirage_glm_moe_dsa_dense_ffn_plugin STATIC src/plugin.cpp ${generated_headers})
  target_compile_features(mirage_glm_moe_dsa_dense_ffn_plugin PUBLIC cxx_std_20)
  target_include_directories(mirage_glm_moe_dsa_dense_ffn_plugin PUBLIC include ../../../include PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(mirage_glm_moe_dsa_dense_ffn_plugin PRIVATE CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_dense_ffn_plugin PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(mirage_glm_moe_dsa_dense_ffn_native_probe tools/native_probe.cpp)
  target_compile_features(mirage_glm_moe_dsa_dense_ffn_native_probe PRIVATE cxx_std_20)
  target_link_libraries(mirage_glm_moe_dsa_dense_ffn_native_probe PRIVATE mirage_glm_moe_dsa_dense_ffn_plugin CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_dense_ffn_native_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
