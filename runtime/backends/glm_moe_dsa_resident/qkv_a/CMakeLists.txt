cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_glm_moe_dsa_qkv_a LANGUAGES CXX)
endif()

option(MIRAGE_GLM_MOE_DSA_QKV_A_ENABLE_CUDA "Build the measured M=1/M=2 QKV-A Driver Plugin" OFF)

enable_testing()
find_package(Threads REQUIRED)
add_executable(mirage_glm_moe_dsa_qkv_a_plugin_contract_test
               src/plugin.cpp tests/plugin_contract_test.cpp)
target_compile_features(mirage_glm_moe_dsa_qkv_a_plugin_contract_test PRIVATE cxx_std_20)
target_link_libraries(mirage_glm_moe_dsa_qkv_a_plugin_contract_test PRIVATE Threads::Threads)
target_include_directories(mirage_glm_moe_dsa_qkv_a_plugin_contract_test
                           PRIVATE tests/fakes include ../../../include)
target_compile_options(mirage_glm_moe_dsa_qkv_a_plugin_contract_test
                       PRIVATE -Wall -Wextra -Wpedantic -Werror
                       $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_glm_moe_dsa_qkv_a_plugin_contract_test
         COMMAND mirage_glm_moe_dsa_qkv_a_plugin_contract_test)
set_tests_properties(mirage_glm_moe_dsa_qkv_a_plugin_contract_test PROPERTIES TIMEOUT 30)

if(MIRAGE_GLM_MOE_DSA_QKV_A_ENABLE_CUDA)
  find_package(CUDAToolkit 13.0 REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(MIRAGE_QKV_A_DEEPGEMM_INCLUDE_DIR "" CACHE PATH "Pinned DeepGEMM native include root")
  if(NOT EXISTS "${MIRAGE_QKV_A_DEEPGEMM_INCLUDE_DIR}/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh")
    message(FATAL_ERROR "QKV-A requires the measured DeepGEMM include tree")
  endif()
  # Headers are verified against the measured revision, not vendored or JITed
  # online. Rebuild and re-attest if any included native header changes.
  file(GLOB_RECURSE qkv_native_headers CONFIGURE_DEPENDS
       "${MIRAGE_QKV_A_DEEPGEMM_INCLUDE_DIR}/*.h"
       "${MIRAGE_QKV_A_DEEPGEMM_INCLUDE_DIR}/*.hpp"
       "${MIRAGE_QKV_A_DEEPGEMM_INCLUDE_DIR}/*.cuh")
  set(qkv_nvcc_options
      -std=c++20 --diag-suppress=39,161,174,177,186,940
      --ptxas-options=--register-usage-level=10
      --ptxas-options=--verbose,--warn-on-local-memory-usage
      -I${MIRAGE_QKV_A_DEEPGEMM_INCLUDE_DIR}
      -gencode=arch=compute_120f,code=sm_120f
      --compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi
      -O3 --expt-relaxed-constexpr --expt-extended-lambda)
  # Only GEMM uses the measured stage-release correction. The original tree is
  # still independently admitted; reduce/quant never see this single-file overlay.
  set(qkv_override "${CMAKE_CURRENT_BINARY_DIR}/stage-release-override")
  get_filename_component(qkv_override_tool
    "${CMAKE_CURRENT_SOURCE_DIR}/../tools/sm120_stage_release_override.py" ABSOLUTE)
  set(qkv_override_header "${qkv_override}/include/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh")
  set(qkv_override_receipt "${qkv_override}/receipt.json")
  add_custom_command(OUTPUT ${qkv_override_header} ${qkv_override_receipt}
    COMMAND ${Python3_EXECUTABLE} ${qkv_override_tool}
            --include-root ${MIRAGE_QKV_A_DEEPGEMM_INCLUDE_DIR} --output ${qkv_override}
    DEPENDS ../tools/sm120_stage_release_override.py ../patches/sm120-math-stage-release.patch
            ../../deepgemm_aot/tools/aot_freeze_support.py
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/native-kernels/LICENSE.deepgemm.txt
            ${MIRAGE_QKV_A_DEEPGEMM_INCLUDE_DIR}/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh
    VERBATIM)
  set(qkv_headers)
  foreach(module gemm reduce quant)
    set(override_arguments)
    set(override_dependencies)
    if(module STREQUAL "quant")
      set(source "${CMAKE_CURRENT_SOURCE_DIR}/../cuda/shared_m1_glue.cu")
      set(options --std=c++20 -O3 -arch=sm_120)
    else()
      set(source "${CMAKE_CURRENT_SOURCE_DIR}/cuda/${module}_m1.cu")
      set(options ${qkv_nvcc_options})
    endif()
    if(module STREQUAL "gemm")
      list(PREPEND options -I${qkv_override}/include)
      # Measured naming-only policy, as for q_b: first seven source-SHA digits.
      # Three fresh trials match byte-for-byte and keep all allocated ELF sections.
      list(APPEND options --frandom-seed=0x044b371)
      set(override_arguments --override-root ${qkv_override})
      set(override_dependencies ${qkv_override_header} ${qkv_override_receipt})
    endif()
    set(cubin "${CMAKE_CURRENT_BINARY_DIR}/qkv_a_${module}.cubin")
    set(header "${CMAKE_CURRENT_BINARY_DIR}/qkv_a_${module}_cubin.hpp")
    set(attestation "${CMAKE_CURRENT_BINARY_DIR}/qkv_a_${module}_build.json")
    add_custom_command(OUTPUT ${cubin} ${header} ${attestation}
      COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} ${source} -cubin -o ${cubin} ${options}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/attest_build.py
              --kind ${module} --source ${source} --cubin ${cubin}
              --include-root ${MIRAGE_QKV_A_DEEPGEMM_INCLUDE_DIR}
              --cuda-root ${CUDAToolkit_LIBRARY_ROOT} --output ${attestation} ${override_arguments}
      COMMAND ${CMAKE_COMMAND} -DINPUT=${cubin} -DSOURCE=${source} -DOUTPUT=${header}
              -DSYMBOL_PREFIX=qkv_a_${module}
              -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/embed_cubin.cmake
      DEPENDS ${source} tools/attest_build.py ../cmake/embed_cubin.cmake
              ../../deepgemm_aot/tools/aot_freeze_support.py ${qkv_native_headers}
              ${override_dependencies}
              ../../../../reports/glm53-753b-plan-review/qkv-a-package-measurement.json
      VERBATIM)
    list(APPEND qkv_headers ${header})
  endforeach()
  foreach(module gemm quant)
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/cuda/${module}_m2.cu")
    set(options --std=c++20 -O3 -arch=sm_120)
    set(override_arguments)
    set(override_dependencies)
    if(module STREQUAL "gemm")
      set(options ${qkv_nvcc_options})
      list(PREPEND options -I${qkv_override}/include)
      list(APPEND options --frandom-seed=0xcd5ff8a)
      set(override_arguments --override-root ${qkv_override})
      set(override_dependencies ${qkv_override_header} ${qkv_override_receipt})
    endif()
    set(cubin "${CMAKE_CURRENT_BINARY_DIR}/qkv_a_${module}_m2.cubin")
    set(header "${CMAKE_CURRENT_BINARY_DIR}/qkv_a_${module}_m2_cubin.hpp")
    set(attestation "${CMAKE_CURRENT_BINARY_DIR}/qkv_a_${module}_m2_build.json")
    add_custom_command(OUTPUT ${cubin} ${header} ${attestation}
      COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} ${source} -cubin -o ${cubin} ${options}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/attest_build.py
              --kind ${module} --tokens 2 --source ${source} --cubin ${cubin}
              --include-root ${MIRAGE_QKV_A_DEEPGEMM_INCLUDE_DIR}
              --cuda-root ${CUDAToolkit_LIBRARY_ROOT} --output ${attestation} ${override_arguments}
      COMMAND ${CMAKE_COMMAND} -DINPUT=${cubin} -DSOURCE=${source} -DOUTPUT=${header}
              -DSYMBOL_PREFIX=qkv_a_${module}_m2
              -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/embed_cubin.cmake
      DEPENDS ${source} tools/attest_build.py ../cmake/embed_cubin.cmake
              ../../deepgemm_aot/tools/aot_freeze_support.py ${qkv_native_headers}
              ${override_dependencies}
              ../../../../reports/glm53-753b-qkv-a-m2/acceptance.json
      VERBATIM)
    list(APPEND qkv_headers ${header})
  endforeach()
  add_library(mirage_glm_moe_dsa_qkv_a_plugin STATIC src/plugin.cpp ${qkv_headers})
  target_compile_features(mirage_glm_moe_dsa_qkv_a_plugin PUBLIC cxx_std_20)
  target_include_directories(mirage_glm_moe_dsa_qkv_a_plugin
                             PUBLIC include ../../../include PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(mirage_glm_moe_dsa_qkv_a_plugin PRIVATE CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_qkv_a_plugin PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(mirage_glm_moe_dsa_qkv_a_native_probe tools/native_probe.cpp)
  target_compile_features(mirage_glm_moe_dsa_qkv_a_native_probe PRIVATE cxx_std_20)
  target_link_libraries(mirage_glm_moe_dsa_qkv_a_native_probe
                       PRIVATE mirage_glm_moe_dsa_qkv_a_plugin CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_qkv_a_native_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
