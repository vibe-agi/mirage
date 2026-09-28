cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_qwen3_routed LANGUAGES CXX)
endif()
enable_testing()
option(MIRAGE_QWEN3_ROUTED_ENABLE_CUDA "Build the measured Qwen grouped Driver Plugin" OFF)
option(MIRAGE_QWEN3_INDIRECT_DECODE "Build the bounded independent-Block grouped decode candidate" OFF)
option(MIRAGE_QWEN3_RESIDENT_ROUTED "Build the pinned optional GPU-routed resident Window" OFF)
add_executable(mirage_qwen3_routed_plugin_test src/plugin.cpp tests/plugin_test.cpp)
target_compile_features(mirage_qwen3_routed_plugin_test PRIVATE cxx_std_20)
target_include_directories(mirage_qwen3_routed_plugin_test PRIVATE include src tests/fakes ../../../include)
target_compile_options(mirage_qwen3_routed_plugin_test PRIVATE -Wall -Wextra -Wpedantic -Werror
  $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_qwen3_routed_plugin_test COMMAND mirage_qwen3_routed_plugin_test)
set_tests_properties(mirage_qwen3_routed_plugin_test PROPERTIES TIMEOUT 30)
if(MIRAGE_QWEN3_INDIRECT_DECODE)
  add_executable(mirage_qwen3_indirect_plugin_test src/plugin.cpp tests/plugin_test.cpp)
  target_compile_features(mirage_qwen3_indirect_plugin_test PRIVATE cxx_std_20)
  target_include_directories(mirage_qwen3_indirect_plugin_test PRIVATE include src tests/fakes ../../../include)
  target_compile_definitions(mirage_qwen3_indirect_plugin_test PRIVATE MIRAGE_QWEN3_INDIRECT_DECODE=1)
  target_compile_options(mirage_qwen3_indirect_plugin_test PRIVATE -Wall -Wextra -Wpedantic -Werror
    $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
  add_test(NAME mirage_qwen3_indirect_plugin_test COMMAND mirage_qwen3_indirect_plugin_test)
  set_tests_properties(mirage_qwen3_indirect_plugin_test PROPERTIES TIMEOUT 30)
endif()

if(MIRAGE_QWEN3_RESIDENT_ROUTED)
  add_executable(mirage_qwen3_resident_routed_plugin_test src/plugin.cpp tests/plugin_test.cpp)
  target_compile_features(mirage_qwen3_resident_routed_plugin_test PRIVATE cxx_std_20)
  target_include_directories(mirage_qwen3_resident_routed_plugin_test PRIVATE include src tests/fakes ../../../include)
  target_compile_definitions(mirage_qwen3_resident_routed_plugin_test PRIVATE
    MIRAGE_QWEN3_RESIDENT_ROUTED=1 MIRAGE_QWEN3_INDIRECT_DECODE=1)
  target_compile_options(mirage_qwen3_resident_routed_plugin_test PRIVATE -Wall -Wextra -Wpedantic -Werror
    $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
  add_test(NAME mirage_qwen3_resident_routed_plugin_test COMMAND mirage_qwen3_resident_routed_plugin_test)
endif()

if(MIRAGE_QWEN3_ROUTED_ENABLE_CUDA)
  find_package(CUDAToolkit 13.0 REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(MIRAGE_QWEN3_ROUTED_ORACLE "" CACHE FILEPATH "Actual grouped capture oracle.json")
  set(MIRAGE_QWEN3_ROUTED_ORACLE_SHA256 "" CACHE STRING "Main-admitted Oracle SHA")
  if(NOT EXISTS "${MIRAGE_QWEN3_ROUTED_ORACLE}" OR NOT MIRAGE_QWEN3_ROUTED_ORACLE_SHA256 MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "Qwen routed CUDA build requires actual Oracle path and explicit SHA")
  endif()
  get_filename_component(oracle_root "${MIRAGE_QWEN3_ROUTED_ORACLE}" DIRECTORY)
  file(GLOB_RECURSE captured_inputs CONFIGURE_DEPENDS "${oracle_root}/*")
  set(glue "${CMAKE_CURRENT_BINARY_DIR}/qwen_routed_glue.cubin")
  add_custom_command(OUTPUT ${glue}
    COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cuda/glue.cu
      -cubin -o ${glue} --std=c++20 -O3 -arch=sm_120
    DEPENDS cuda/glue.cu VERBATIM)
  set(batch_glue "${CMAKE_CURRENT_BINARY_DIR}/qwen_routed_batch_glue.cubin")
  add_custom_command(OUTPUT ${batch_glue}
    COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cuda/batch_glue.cu
      -I${CMAKE_CURRENT_SOURCE_DIR}/src -cubin -o ${batch_glue} --std=c++20 -O3 -arch=sm_120
    DEPENDS cuda/batch_glue.cu src/artifact_contract.hpp VERBATIM)
  set(header "${CMAKE_CURRENT_BINARY_DIR}/qwen_routed_artifacts.hpp")
  add_custom_command(OUTPUT ${header}
    COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed.py
      --oracle ${MIRAGE_QWEN3_ROUTED_ORACLE} --oracle-sha256 ${MIRAGE_QWEN3_ROUTED_ORACLE_SHA256}
      --glue-cubin ${glue} --batch-glue-cubin ${batch_glue} --cuda-root ${CUDAToolkit_LIBRARY_ROOT} --output ${header}
    DEPENDS ${glue} ${batch_glue} tools/embed.py tools/measure.py tools/oracle.py src/artifact_contract.hpp
      ../../deepgemm_aot/tools/aot_freeze_support.py ../../../../src/mirage/io_reader.py ${captured_inputs}
    VERBATIM)
  add_library(mirage_qwen3_routed_plugin STATIC src/plugin.cpp ${header})
  target_compile_features(mirage_qwen3_routed_plugin PUBLIC cxx_std_20)
  target_include_directories(mirage_qwen3_routed_plugin PUBLIC include ../../../include PRIVATE src ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(mirage_qwen3_routed_plugin PRIVATE CUDA::cuda_driver)
  target_compile_options(mirage_qwen3_routed_plugin PRIVATE -Wall -Wextra -Wpedantic -Werror)
  if(MIRAGE_QWEN3_INDIRECT_DECODE)
    set(MIRAGE_QWEN3_INDIRECT_BUNDLE "" CACHE PATH "Main-admitted indirect AOT bundle")
    set(MIRAGE_QWEN3_INDIRECT_BUNDLE_SHA256 "" CACHE STRING "Exact indirect receipt SHA")
    if(NOT EXISTS "${MIRAGE_QWEN3_INDIRECT_BUNDLE}/receipt.json" OR
       NOT MIRAGE_QWEN3_INDIRECT_BUNDLE_SHA256 MATCHES "^[0-9a-f]+$")
      message(FATAL_ERROR "Indirect decode requires an explicit AOT receipt path and SHA")
    endif()
    file(SHA256 "${MIRAGE_QWEN3_INDIRECT_BUNDLE}/receipt.json" indirect_receipt_sha)
    if(NOT indirect_receipt_sha STREQUAL MIRAGE_QWEN3_INDIRECT_BUNDLE_SHA256)
      message(FATAL_ERROR "Indirect AOT receipt differs from Main's admitted bytes")
    endif()
    file(READ "${MIRAGE_QWEN3_INDIRECT_BUNDLE}/receipt.json" indirect_receipt)
    string(JSON indirect_kind GET "${indirect_receipt}" kind)
    string(JSON indirect_header_name GET "${indirect_receipt}" header)
    string(JSON indirect_header_sha GET "${indirect_receipt}" header_sha256)
    if(NOT indirect_kind STREQUAL "qwen3-private-indirect-grouped-build" OR
       NOT indirect_header_name STREQUAL "qwen_indirect_artifacts.hpp")
      message(FATAL_ERROR "Indirect AOT receipt/header kind differs")
    endif()
    file(SHA256 "${MIRAGE_QWEN3_INDIRECT_BUNDLE}/qwen_indirect_artifacts.hpp" indirect_actual_header_sha)
    if(NOT indirect_actual_header_sha STREQUAL indirect_header_sha)
      message(FATAL_ERROR "Indirect CUDA bytes differ from the pinned receipt")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
      "${MIRAGE_QWEN3_INDIRECT_BUNDLE}/receipt.json"
      "${MIRAGE_QWEN3_INDIRECT_BUNDLE}/qwen_indirect_artifacts.hpp")
    get_filename_component(indirect_verified_header
      "${MIRAGE_QWEN3_INDIRECT_BUNDLE}/qwen_indirect_artifacts.hpp" REALPATH)
    target_compile_definitions(mirage_qwen3_routed_plugin PRIVATE MIRAGE_QWEN3_INDIRECT_DECODE=1
      "MIRAGE_QWEN3_INDIRECT_HEADER=\"${indirect_verified_header}\"")
  endif()
  if(MIRAGE_QWEN3_RESIDENT_ROUTED)
    set(MIRAGE_QWEN3_RESIDENT_BUNDLE "" CACHE PATH "Main-admitted resident routing AOT bundle")
    set(MIRAGE_QWEN3_RESIDENT_BUNDLE_SHA256 "" CACHE STRING "Exact resident routing receipt SHA")
    if(NOT EXISTS "${MIRAGE_QWEN3_RESIDENT_BUNDLE}/receipt.json" OR
       NOT MIRAGE_QWEN3_RESIDENT_BUNDLE_SHA256 MATCHES "^[0-9a-f]+$")
      message(FATAL_ERROR "Resident routing requires an explicit AOT receipt path and SHA")
    endif()
    file(SHA256 "${MIRAGE_QWEN3_RESIDENT_BUNDLE}/receipt.json" resident_receipt_sha)
    if(NOT resident_receipt_sha STREQUAL MIRAGE_QWEN3_RESIDENT_BUNDLE_SHA256)
      message(FATAL_ERROR "Resident AOT receipt differs from Main admission")
    endif()
    file(READ "${MIRAGE_QWEN3_RESIDENT_BUNDLE}/receipt.json" resident_receipt)
    string(JSON resident_kind GET "${resident_receipt}" kind)
    string(JSON resident_header_name GET "${resident_receipt}" header)
    string(JSON resident_header_sha GET "${resident_receipt}" header_sha256)
    if(NOT resident_kind STREQUAL "qwen3-private-resident-grouped-build" OR
       NOT resident_header_name STREQUAL "qwen_resident_artifacts.hpp")
      message(FATAL_ERROR "Resident AOT kind/header differs")
    endif()
    file(SHA256 "${MIRAGE_QWEN3_RESIDENT_BUNDLE}/qwen_resident_artifacts.hpp" resident_actual_header_sha)
    if(NOT resident_actual_header_sha STREQUAL resident_header_sha)
      message(FATAL_ERROR "Resident CUDA header differs from pinned receipt")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
      "${MIRAGE_QWEN3_RESIDENT_BUNDLE}/receipt.json"
      "${MIRAGE_QWEN3_RESIDENT_BUNDLE}/qwen_resident_artifacts.hpp")
    get_filename_component(resident_verified_header
      "${MIRAGE_QWEN3_RESIDENT_BUNDLE}/qwen_resident_artifacts.hpp" REALPATH)
    target_compile_definitions(mirage_qwen3_routed_plugin PRIVATE MIRAGE_QWEN3_RESIDENT_ROUTED=1
      "MIRAGE_QWEN3_RESIDENT_HEADER=\"${resident_verified_header}\"")
  endif()
  add_executable(mirage_qwen3_routed_native_probe tools/native_probe.cpp)
  target_compile_features(mirage_qwen3_routed_native_probe PRIVATE cxx_std_20)
  target_include_directories(mirage_qwen3_routed_native_probe PRIVATE src)
  target_link_libraries(mirage_qwen3_routed_native_probe PRIVATE mirage_qwen3_routed_plugin CUDA::cuda_driver)
  target_compile_options(mirage_qwen3_routed_native_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
  if(MIRAGE_QWEN3_INDIRECT_DECODE)
    target_compile_definitions(mirage_qwen3_routed_native_probe PRIVATE MIRAGE_QWEN3_INDIRECT_DECODE=1)
  endif()
  add_executable(mirage_qwen3_routed_batch_native_probe tools/batch_native_probe.cpp)
  target_compile_features(mirage_qwen3_routed_batch_native_probe PRIVATE cxx_std_20)
  target_include_directories(mirage_qwen3_routed_batch_native_probe PRIVATE src)
  target_link_libraries(mirage_qwen3_routed_batch_native_probe PRIVATE mirage_qwen3_routed_plugin CUDA::cuda_driver)
  target_compile_options(mirage_qwen3_routed_batch_native_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/LICENSES")
  configure_file(../../../../third_party/native-kernels/LICENSE.vllm.txt "${CMAKE_CURRENT_BINARY_DIR}/LICENSES/vLLM-Apache-2.0.txt" COPYONLY)
  configure_file(../../../../third_party/native-kernels/LICENSE.deepgemm.txt "${CMAKE_CURRENT_BINARY_DIR}/LICENSES/DeepGEMM-MIT.txt" COPYONLY)
  configure_file(../../glm_moe_dsa_resident/qkv_a/LICENSES/CUTLASS-BSD-3-Clause.txt "${CMAKE_CURRENT_BINARY_DIR}/LICENSES/CUTLASS-BSD-3-Clause.txt" COPYONLY)
endif()
