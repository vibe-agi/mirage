cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_qwen3_moe_basic LANGUAGES CXX)
endif()
option(MIRAGE_QWEN3_MOE_BASIC_ENABLE_CUDA "Build Qwen basic native CUDA candidates" OFF)
enable_testing()
find_package(Threads REQUIRED)
add_executable(mirage_qwen3_moe_basic_contract_test
  src/plugin.cpp tests/plugin_contract_test.cpp tests/fake_driver.cpp)
target_compile_features(mirage_qwen3_moe_basic_contract_test PRIVATE cxx_std_20)
target_include_directories(mirage_qwen3_moe_basic_contract_test PRIVATE
  tests/fakes tests include ../../../include)
target_link_libraries(mirage_qwen3_moe_basic_contract_test PRIVATE Threads::Threads)
target_compile_options(mirage_qwen3_moe_basic_contract_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror
  $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_qwen3_moe_basic_contract_test COMMAND mirage_qwen3_moe_basic_contract_test)
set_tests_properties(mirage_qwen3_moe_basic_contract_test PROPERTIES TIMEOUT 30)

if(MIRAGE_QWEN3_MOE_BASIC_ENABLE_CUDA)
  find_package(CUDAToolkit 13.0 REQUIRED)
  set(basic_source "${CMAKE_CURRENT_SOURCE_DIR}/cuda/basic_m1.cu")
  set(basic_cubin "${CMAKE_CURRENT_BINARY_DIR}/qwen3_basic_m1.cubin")
  set(basic_header "${CMAKE_CURRENT_BINARY_DIR}/basic_cubin.hpp")
  add_custom_command(OUTPUT "${basic_cubin}"
    COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" --cubin -arch=sm_121 -std=c++17
      -O3 --fmad=false "${basic_source}" -o "${basic_cubin}"
    DEPENDS "${basic_source}" VERBATIM)
  add_custom_command(OUTPUT "${basic_header}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${basic_cubin}" "-DOUTPUT=${basic_header}"
      "-DSOURCE=${basic_source}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_cubin.cmake"
    DEPENDS "${basic_cubin}" "${basic_source}" cmake/embed_cubin.cmake VERBATIM)
  add_library(mirage_qwen3_moe_basic_plugin STATIC src/plugin.cpp "${basic_header}")
  target_compile_features(mirage_qwen3_moe_basic_plugin PUBLIC cxx_std_20)
  target_include_directories(mirage_qwen3_moe_basic_plugin PUBLIC include ../../../include
    PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_options(mirage_qwen3_moe_basic_plugin PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(mirage_qwen3_moe_basic_plugin PRIVATE CUDA::cuda_driver CUDA::cublas Threads::Threads)
  add_executable(mirage_qwen3_moe_basic_native_probe tools/native_probe.cpp "${basic_header}")
  target_compile_features(mirage_qwen3_moe_basic_native_probe PRIVATE cxx_std_20)
  target_include_directories(mirage_qwen3_moe_basic_native_probe PRIVATE tests "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_options(mirage_qwen3_moe_basic_native_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(mirage_qwen3_moe_basic_native_probe PRIVATE mirage_qwen3_moe_basic_plugin CUDA::cuda_driver)
endif()
