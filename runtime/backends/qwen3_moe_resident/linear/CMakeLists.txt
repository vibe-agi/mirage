cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_qwen3_linear LANGUAGES CXX)
endif()
enable_testing()
find_package(Threads REQUIRED)
option(MIRAGE_QWEN3_LINEAR_ENABLE_CUDA "Build the measured Qwen decode/bounded-prefill Driver Plugin" OFF)

add_executable(mirage_qwen3_linear_plugin_test src/plugin.cpp tests/plugin_test.cpp)
target_compile_features(mirage_qwen3_linear_plugin_test PRIVATE cxx_std_20)
target_include_directories(mirage_qwen3_linear_plugin_test PRIVATE
  include src tests/fakes ../../../include)
target_link_libraries(mirage_qwen3_linear_plugin_test PRIVATE Threads::Threads)
target_compile_options(mirage_qwen3_linear_plugin_test PRIVATE -Wall -Wextra -Wpedantic -Werror
  $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_qwen3_linear_plugin_test COMMAND mirage_qwen3_linear_plugin_test)
set_tests_properties(mirage_qwen3_linear_plugin_test PROPERTIES TIMEOUT 30)

if(MIRAGE_QWEN3_LINEAR_ENABLE_CUDA)
  find_package(CUDAToolkit 13.0 REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(MIRAGE_QWEN3_QKV_MEASUREMENT "" CACHE FILEPATH "Actual QKV measurement.json")
  set(MIRAGE_QWEN3_QKV_MEASUREMENT_SHA256 "" CACHE STRING "Main-admitted QKV measurement SHA")
  set(MIRAGE_QWEN3_O_MEASUREMENT "" CACHE FILEPATH "Actual O measurement.json")
  set(MIRAGE_QWEN3_O_MEASUREMENT_SHA256 "" CACHE STRING "Main-admitted O measurement SHA")
  foreach(kind QKV O)
    if(NOT EXISTS "${MIRAGE_QWEN3_${kind}_MEASUREMENT}" OR
       NOT MIRAGE_QWEN3_${kind}_MEASUREMENT_SHA256 MATCHES "^[0-9a-f]+$")
      message(FATAL_ERROR "Qwen linear CUDA build requires both actual measurement paths and explicit SHA pins")
    endif()
  endforeach()
  get_filename_component(qkv_root "${MIRAGE_QWEN3_QKV_MEASUREMENT}" DIRECTORY)
  get_filename_component(o_root "${MIRAGE_QWEN3_O_MEASUREMENT}" DIRECTORY)
  file(GLOB_RECURSE captured_inputs CONFIGURE_DEPENDS "${qkv_root}/*" "${o_root}/*")
  set(MIRAGE_QWEN3_QKV_PREFILL_MEASUREMENT "" CACHE FILEPATH "Actual T1024 QKV measurement.json")
  set(MIRAGE_QWEN3_QKV_PREFILL_MEASUREMENT_SHA256 "" CACHE STRING "Main-admitted prefill QKV measurement SHA")
  set(MIRAGE_QWEN3_O_PREFILL_MEASUREMENT "" CACHE FILEPATH "Actual T1024 O measurement.json")
  set(MIRAGE_QWEN3_O_PREFILL_MEASUREMENT_SHA256 "" CACHE STRING "Main-admitted prefill O measurement SHA")
  set(prefill_arguments)
  if(MIRAGE_QWEN3_QKV_PREFILL_MEASUREMENT OR MIRAGE_QWEN3_O_PREFILL_MEASUREMENT OR
     MIRAGE_QWEN3_QKV_PREFILL_MEASUREMENT_SHA256 OR MIRAGE_QWEN3_O_PREFILL_MEASUREMENT_SHA256)
    foreach(kind QKV O)
      if(NOT EXISTS "${MIRAGE_QWEN3_${kind}_PREFILL_MEASUREMENT}" OR
         NOT MIRAGE_QWEN3_${kind}_PREFILL_MEASUREMENT_SHA256 MATCHES "^[0-9a-f]+$")
        message(FATAL_ERROR "Both actual prefill measurements and explicit SHA pins are required together")
      endif()
      get_filename_component(prefill_root "${MIRAGE_QWEN3_${kind}_PREFILL_MEASUREMENT}" DIRECTORY)
      file(GLOB_RECURSE prefill_inputs CONFIGURE_DEPENDS "${prefill_root}/*")
      list(APPEND captured_inputs ${prefill_inputs})
    endforeach()
    list(APPEND prefill_arguments
      --qkv-prefill ${MIRAGE_QWEN3_QKV_PREFILL_MEASUREMENT}
      --qkv-prefill-sha256 ${MIRAGE_QWEN3_QKV_PREFILL_MEASUREMENT_SHA256}
      --attention-output-prefill ${MIRAGE_QWEN3_O_PREFILL_MEASUREMENT}
      --attention-output-prefill-sha256 ${MIRAGE_QWEN3_O_PREFILL_MEASUREMENT_SHA256})
  endif()
  set(quant "${CMAKE_CURRENT_BINARY_DIR}/qwen_linear_quant.cubin")
  add_custom_command(OUTPUT ${quant}
    COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cuda/quant_m1.cu
      -cubin -o ${quant} --std=c++20 -O3 -arch=sm_120
    DEPENDS cuda/quant_m1.cu VERBATIM)
  set(header "${CMAKE_CURRENT_BINARY_DIR}/qwen_linear_artifacts.hpp")
  add_custom_command(OUTPUT ${header}
    COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed.py
      --qkv ${MIRAGE_QWEN3_QKV_MEASUREMENT} --qkv-sha256 ${MIRAGE_QWEN3_QKV_MEASUREMENT_SHA256}
      --attention-output ${MIRAGE_QWEN3_O_MEASUREMENT}
      --attention-output-sha256 ${MIRAGE_QWEN3_O_MEASUREMENT_SHA256}
      ${prefill_arguments}
      --quant-cubin ${quant} --cuda-root ${CUDAToolkit_LIBRARY_ROOT} --output ${header}
    DEPENDS ${quant} tools/embed.py tools/measure.py src/artifact_contract.hpp
      ../../deepgemm_aot/tools/aot_freeze_support.py ../../../../src/mirage/io_reader.py ${captured_inputs}
    VERBATIM)
  add_library(mirage_qwen3_linear_plugin STATIC src/plugin.cpp ${header})
  target_compile_features(mirage_qwen3_linear_plugin PUBLIC cxx_std_20)
  target_include_directories(mirage_qwen3_linear_plugin PUBLIC include ../../../include
    PRIVATE src ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(mirage_qwen3_linear_plugin PRIVATE CUDA::cuda_driver)
  target_compile_options(mirage_qwen3_linear_plugin PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(mirage_qwen3_linear_native_probe tools/native_probe.cpp)
  target_compile_features(mirage_qwen3_linear_native_probe PRIVATE cxx_std_20)
  target_link_libraries(mirage_qwen3_linear_native_probe PRIVATE mirage_qwen3_linear_plugin CUDA::cuda_driver)
  target_compile_options(mirage_qwen3_linear_native_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/LICENSES")
  configure_file(../../../../third_party/native-kernels/LICENSE.vllm.txt
    "${CMAKE_CURRENT_BINARY_DIR}/LICENSES/vLLM-Apache-2.0.txt" COPYONLY)
  configure_file(../../../../third_party/native-kernels/LICENSE.deepgemm.txt
    "${CMAKE_CURRENT_BINARY_DIR}/LICENSES/DeepGEMM-MIT.txt" COPYONLY)
  configure_file(../../glm_moe_dsa_resident/qkv_a/LICENSES/CUTLASS-BSD-3-Clause.txt
    "${CMAKE_CURRENT_BINARY_DIR}/LICENSES/CUTLASS-BSD-3-Clause.txt" COPYONLY)
endif()
