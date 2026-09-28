cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_glm_moe_dsa_q_b LANGUAGES CXX)
endif()

option(MIRAGE_GLM_MOE_DSA_Q_B_ENABLE_CUDA "Build the measured M=1/M=2 q_b Driver Plugin" OFF)

enable_testing()
find_package(Threads REQUIRED)
add_executable(mirage_glm_moe_dsa_q_b_plugin_contract_test
               src/plugin.cpp tests/plugin_contract_test.cpp)
target_compile_features(mirage_glm_moe_dsa_q_b_plugin_contract_test PRIVATE cxx_std_20)
target_link_libraries(mirage_glm_moe_dsa_q_b_plugin_contract_test PRIVATE Threads::Threads)
target_include_directories(mirage_glm_moe_dsa_q_b_plugin_contract_test
                           PRIVATE tests/fakes ../qkv_a/tests/fakes include ../../../include)
target_compile_options(mirage_glm_moe_dsa_q_b_plugin_contract_test
                       PRIVATE -Wall -Wextra -Wpedantic -Werror
                       $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_glm_moe_dsa_q_b_plugin_contract_test
         COMMAND mirage_glm_moe_dsa_q_b_plugin_contract_test)
set_tests_properties(mirage_glm_moe_dsa_q_b_plugin_contract_test PROPERTIES TIMEOUT 30)

if(MIRAGE_GLM_MOE_DSA_Q_B_ENABLE_CUDA)
  find_package(CUDAToolkit 13.0 REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(MIRAGE_Q_B_DEEPGEMM_INCLUDE_DIR "" CACHE PATH "Pinned DeepGEMM native include root")
  if(NOT EXISTS "${MIRAGE_Q_B_DEEPGEMM_INCLUDE_DIR}/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh")
    message(FATAL_ERROR "q_b requires the measured DeepGEMM include tree")
  endif()
  file(GLOB_RECURSE q_b_native_headers CONFIGURE_DEPENDS
       "${MIRAGE_Q_B_DEEPGEMM_INCLUDE_DIR}/*.h"
       "${MIRAGE_Q_B_DEEPGEMM_INCLUDE_DIR}/*.hpp"
       "${MIRAGE_Q_B_DEEPGEMM_INCLUDE_DIR}/*.cuh")
  # AOT-only naming policy: positive 28-bit prefix of the measured source SHA.
  # The longer 0xea281c6d40cff1f8 seed was not repeatable with CUDA 13.0.88.
  # Keep the resolved /source path fixed; verify separate fresh output builds.
  set(q_b_nvcc_options
      -std=c++20 --diag-suppress=39,161,174,177,186,940
      --ptxas-options=--register-usage-level=10
      --ptxas-options=--verbose,--warn-on-local-memory-usage
      -I${MIRAGE_Q_B_DEEPGEMM_INCLUDE_DIR}
      -gencode=arch=compute_120f,code=sm_120f
      --compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi
      -O3 --expt-relaxed-constexpr --expt-extended-lambda
      --frandom-seed=0xea281c6)
  set(q_b_override "${CMAKE_CURRENT_BINARY_DIR}/stage-release-override")
  get_filename_component(q_b_override_tool
    "${CMAKE_CURRENT_SOURCE_DIR}/../tools/sm120_stage_release_override.py" ABSOLUTE)
  set(q_b_override_header "${q_b_override}/include/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh")
  set(q_b_override_receipt "${q_b_override}/receipt.json")
  add_custom_command(OUTPUT ${q_b_override_header} ${q_b_override_receipt}
    COMMAND ${Python3_EXECUTABLE} ${q_b_override_tool}
            --include-root ${MIRAGE_Q_B_DEEPGEMM_INCLUDE_DIR} --output ${q_b_override}
    DEPENDS ../tools/sm120_stage_release_override.py ../patches/sm120-math-stage-release.patch
            ../../deepgemm_aot/tools/aot_freeze_support.py
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/native-kernels/LICENSE.deepgemm.txt
            ${MIRAGE_Q_B_DEEPGEMM_INCLUDE_DIR}/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh
    VERBATIM)
  set(q_b_headers)
  foreach(module gemm quant)
    set(override_arguments)
    set(override_dependencies)
    if(module STREQUAL "quant")
      set(source "${CMAKE_CURRENT_SOURCE_DIR}/../cuda/shared_m1_glue.cu")
      set(options --std=c++20 -O3 -arch=sm_120)
    else()
      set(source "${CMAKE_CURRENT_SOURCE_DIR}/cuda/gemm_m1.cu")
      set(options ${q_b_nvcc_options})
      list(PREPEND options -I${q_b_override}/include)
      set(override_arguments --override-root ${q_b_override})
      set(override_dependencies ${q_b_override_header} ${q_b_override_receipt})
    endif()
    set(cubin "${CMAKE_CURRENT_BINARY_DIR}/q_b_${module}.cubin")
    set(header "${CMAKE_CURRENT_BINARY_DIR}/q_b_${module}_cubin.hpp")
    set(attestation "${CMAKE_CURRENT_BINARY_DIR}/q_b_${module}_build.json")
    add_custom_command(OUTPUT ${cubin} ${header} ${attestation}
      COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} ${source} -cubin -o ${cubin} ${options}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/attest_build.py
              --kind ${module} --source ${source} --cubin ${cubin}
              --include-root ${MIRAGE_Q_B_DEEPGEMM_INCLUDE_DIR}
              --cuda-root ${CUDAToolkit_LIBRARY_ROOT} --output ${attestation} ${override_arguments}
      COMMAND ${CMAKE_COMMAND} -DINPUT=${cubin} -DSOURCE=${source} -DOUTPUT=${header}
              -DSYMBOL_PREFIX=q_b_${module}
              -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/embed_cubin.cmake
      DEPENDS ${source} tools/attest_build.py ../cmake/embed_cubin.cmake
              ../../deepgemm_aot/tools/aot_freeze_support.py ${q_b_native_headers}
              ${override_dependencies}
              ../../../../reports/glm53-753b-plan-review/q-b-measurement.json
      VERBATIM)
    list(APPEND q_b_headers ${header})
  endforeach()
  foreach(module gemm quant)
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/cuda/${module}_m2.cu")
    set(options --std=c++20 -O3 -arch=sm_120)
    set(override_arguments)
    set(override_dependencies)
    if(module STREQUAL "gemm")
      set(options ${q_b_nvcc_options})
      list(REMOVE_ITEM options --frandom-seed=0xea281c6)
      list(PREPEND options -I${q_b_override}/include)
      list(APPEND options --frandom-seed=0xf616c41)
      set(override_arguments --override-root ${q_b_override})
      set(override_dependencies ${q_b_override_header} ${q_b_override_receipt})
    endif()
    set(cubin "${CMAKE_CURRENT_BINARY_DIR}/q_b_${module}_m2.cubin")
    set(header "${CMAKE_CURRENT_BINARY_DIR}/q_b_${module}_m2_cubin.hpp")
    set(attestation "${CMAKE_CURRENT_BINARY_DIR}/q_b_${module}_m2_build.json")
    add_custom_command(OUTPUT ${cubin} ${header} ${attestation}
      COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} ${source} -cubin -o ${cubin} ${options}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/attest_build.py
              --kind ${module} --tokens 2 --source ${source} --cubin ${cubin}
              --include-root ${MIRAGE_Q_B_DEEPGEMM_INCLUDE_DIR}
              --cuda-root ${CUDAToolkit_LIBRARY_ROOT} --output ${attestation} ${override_arguments}
      COMMAND ${CMAKE_COMMAND} -DINPUT=${cubin} -DSOURCE=${source} -DOUTPUT=${header}
              -DSYMBOL_PREFIX=q_b_${module}_m2
              -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/embed_cubin.cmake
      DEPENDS ${source} tools/attest_build.py ../cmake/embed_cubin.cmake
              ../../deepgemm_aot/tools/aot_freeze_support.py ${q_b_native_headers}
              ${override_dependencies}
              ../../../../reports/glm53-753b-layer0-m2-prefix/q-b-measurement/q_b-a/measurement.json
              ../tools/sm120_stage_release_override.py
              ../../../../reports/glm53-753b-layer0-m2-prefix/q-b-measurement/q_b-b/measurement.json
              ../../../../reports/glm53-753b-layer0-m2-prefix/q-b-measurement/indexer_q_b-a/measurement.json
              ../../../../reports/glm53-753b-layer0-m2-prefix/q-b-measurement/indexer_q_b-b/measurement.json
      VERBATIM)
    list(APPEND q_b_headers ${header})
  endforeach()
  add_library(mirage_glm_moe_dsa_q_b_plugin STATIC src/plugin.cpp ${q_b_headers})
  target_compile_features(mirage_glm_moe_dsa_q_b_plugin PUBLIC cxx_std_20)
  target_include_directories(mirage_glm_moe_dsa_q_b_plugin
                             PUBLIC include ../../../include PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(mirage_glm_moe_dsa_q_b_plugin PRIVATE CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_q_b_plugin PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(mirage_glm_moe_dsa_q_b_native_probe tools/native_probe.cpp)
  target_compile_features(mirage_glm_moe_dsa_q_b_native_probe PRIVATE cxx_std_20)
  target_link_libraries(mirage_glm_moe_dsa_q_b_native_probe
                       PRIVATE mirage_glm_moe_dsa_q_b_plugin CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_q_b_native_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
