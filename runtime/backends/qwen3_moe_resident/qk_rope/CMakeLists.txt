cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_qwen3_moe_qk_rope LANGUAGES CXX)
endif()
option(MIRAGE_QWEN3_MOE_QK_ROPE_ENABLE_CUDA "Build Qwen QK norm/RoPE AOT candidate" OFF)
set(MIRAGE_QWEN3_MOE_QK_AOT_DIR "" CACHE PATH "Frozen STO7 QK/RoPE artifact directory")
enable_testing()
add_executable(mirage_qwen3_moe_qk_rope_contract_test src/plugin.cpp tests/plugin_contract_test.cpp tests/fake_driver.cpp)
target_compile_features(mirage_qwen3_moe_qk_rope_contract_test PRIVATE cxx_std_20)
target_include_directories(mirage_qwen3_moe_qk_rope_contract_test PRIVATE tests/fakes tests include ../../../include)
target_compile_options(mirage_qwen3_moe_qk_rope_contract_test PRIVATE -Wall -Wextra -Wpedantic -Werror
  $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_qwen3_moe_qk_rope_contract_test COMMAND mirage_qwen3_moe_qk_rope_contract_test)
set_tests_properties(mirage_qwen3_moe_qk_rope_contract_test PROPERTIES TIMEOUT 30)

if(MIRAGE_QWEN3_MOE_QK_ROPE_ENABLE_CUDA)
  find_package(CUDAToolkit 13.0 REQUIRED)
  if(NOT IS_DIRECTORY "${MIRAGE_QWEN3_MOE_QK_AOT_DIR}")
    message(FATAL_ERROR "MIRAGE_QWEN3_MOE_QK_AOT_DIR must contain the frozen STO7 artifacts")
  endif()
  set(qk_artifact_extensions cubin source json ptx ttgir)
  set(qk_artifact_hashes
    9e05799b7985658e790b9493143969ca47ea44ebe344e00894510982cc7b3d55
    3bbb07fe2398a74cb1cbeb41c5eb2753b47098c9b0edeaa7f087132fbaa38c44
    807b99ddd7711a0875dcf14348a69693820604331ba873605a2c952b252bb3bf
    481ea867f171974586ed19828b7ceaea8466440cd2e39379fdc354d0ab170b45
    26efc6a63f89176760799d0d3c0ab6586e9ea9ad3858dfef087ab468eae4ba90)
  foreach(index RANGE 0 4)
    list(GET qk_artifact_extensions ${index} extension)
    list(GET qk_artifact_hashes ${index} expected)
    file(SHA256 "${MIRAGE_QWEN3_MOE_QK_AOT_DIR}/triton_red_fused_2.${extension}" actual)
    if(NOT actual STREQUAL expected)
      message(FATAL_ERROR "Frozen QK/RoPE ${extension} SHA-256 differs")
    endif()
  endforeach()
  # The shared embedding script is reused verbatim; the embedded data lives in
  # the Qwen3 namespace. No reference arithmetic is regenerated.
  set(qk_embed "${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/embed_cubin.cmake")
  set(qk_original "${MIRAGE_QWEN3_MOE_QK_AOT_DIR}/triton_red_fused_2.cubin")
  set(qk_original_source "${MIRAGE_QWEN3_MOE_QK_AOT_DIR}/triton_red_fused_2.source")
  set(qk_original_header "${CMAKE_CURRENT_BINARY_DIR}/qk_rope_cubin.hpp")
  add_custom_command(OUTPUT "${qk_original_header}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${qk_original}" "-DSOURCE=${qk_original_source}"
      "-DOUTPUT=${qk_original_header}" -DSYMBOL_PREFIX=qwen3_qk_original
      -DNAMESPACE=mirage::backends::qwen3_moe_resident::embedded -P "${qk_embed}"
    DEPENDS "${qk_original}" "${qk_original_source}" "${qk_embed}" VERBATIM)
  set(qk_prepare_source "${CMAKE_CURRENT_SOURCE_DIR}/cuda/prepare_v_m1.cu")
  set(qk_prepare_cubin "${CMAKE_CURRENT_BINARY_DIR}/qk_rope_prepare.cubin")
  set(qk_prepare_header "${CMAKE_CURRENT_BINARY_DIR}/qk_rope_prepare_cubin.hpp")
  add_custom_command(OUTPUT "${qk_prepare_cubin}"
    COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" --cubin -arch=sm_121 -std=c++17 -O3 --fmad=false
      "${qk_prepare_source}" -o "${qk_prepare_cubin}"
    DEPENDS "${qk_prepare_source}" VERBATIM)
  add_custom_command(OUTPUT "${qk_prepare_header}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${qk_prepare_cubin}" "-DSOURCE=${qk_prepare_source}"
      "-DOUTPUT=${qk_prepare_header}" -DSYMBOL_PREFIX=qwen3_qk_prepare
      -DNAMESPACE=mirage::backends::qwen3_moe_resident::embedded -P "${qk_embed}"
    DEPENDS "${qk_prepare_cubin}" "${qk_prepare_source}" "${qk_embed}" VERBATIM)
  add_library(mirage_qwen3_moe_qk_rope_plugin STATIC src/plugin.cpp "${qk_original_header}" "${qk_prepare_header}")
  target_compile_features(mirage_qwen3_moe_qk_rope_plugin PUBLIC cxx_std_20)
  target_include_directories(mirage_qwen3_moe_qk_rope_plugin PUBLIC include ../../../include
    PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_options(mirage_qwen3_moe_qk_rope_plugin PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(mirage_qwen3_moe_qk_rope_plugin PRIVATE CUDA::cuda_driver)
  add_executable(mirage_qwen3_moe_qk_rope_native_probe tools/native_probe.cpp)
  target_compile_features(mirage_qwen3_moe_qk_rope_native_probe PRIVATE cxx_std_20)
  target_include_directories(mirage_qwen3_moe_qk_rope_native_probe PRIVATE tests "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_options(mirage_qwen3_moe_qk_rope_native_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(mirage_qwen3_moe_qk_rope_native_probe PRIVATE mirage_qwen3_moe_qk_rope_plugin CUDA::cuda_driver)
endif()
