cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_glm_moe_dsa_query_rope LANGUAGES CXX)
endif()

option(MIRAGE_GLM_MOE_DSA_QUERY_ROPE_ENABLE_CUDA "Build the captured full C1/C2 and shared C1 Query/RoPE Plugin" OFF)
enable_testing()
find_package(Threads REQUIRED)
add_executable(mirage_glm_moe_dsa_query_rope_plugin_contract_test
               src/plugin.cpp tests/plugin_contract_test.cpp)
target_compile_features(mirage_glm_moe_dsa_query_rope_plugin_contract_test PRIVATE cxx_std_20)
target_include_directories(mirage_glm_moe_dsa_query_rope_plugin_contract_test
                           PRIVATE tests/fakes ../qkv_a/tests/fakes include ../../../include)
target_link_libraries(mirage_glm_moe_dsa_query_rope_plugin_contract_test PRIVATE Threads::Threads)
target_compile_options(mirage_glm_moe_dsa_query_rope_plugin_contract_test
                       PRIVATE -Wall -Wextra -Wpedantic -Werror
                       $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_glm_moe_dsa_query_rope_plugin_contract_test
         COMMAND mirage_glm_moe_dsa_query_rope_plugin_contract_test)
set_tests_properties(mirage_glm_moe_dsa_query_rope_plugin_contract_test PROPERTIES TIMEOUT 30)

if(MIRAGE_GLM_MOE_DSA_QUERY_ROPE_ENABLE_CUDA)
  find_package(CUDAToolkit 13.0 REQUIRED)
  include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/shared_indexer_capture.cmake)
  set(MIRAGE_QUERY_ROPE_CAPTURE_DIR "" CACHE PATH "Bound full-indexer M1 Query/RoPE capture")
  set(capture_files measurement.json kernel.cubin upstream-kernels.py
                    vllm.LICENSE triton.LICENSE sm120-backend-source.diff)
  set(capture_hashes
      87efa281d0673adae554b6c50851ea2cf5aaa70c682383278cb2abe7dda647a1
      674f22379bf1f4117331f5aa705faddcabe7f81c18db70f04d08e0f7dbc7ddb0
      9f600541c0895436526f02c0369dca6fc06b629cba75dfeb8e717760a11be7f0
      c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4
      92640fb97222fd0a698ff28ce0c3782c172623f8d6c609b557636a80f28fb946
      13e756eef1b8b8093a893f36a7ed5fafe1c6ad09ad77c13c426a15ef8a977520)
  foreach(name expected IN ZIP_LISTS capture_files capture_hashes)
    set(input "${MIRAGE_QUERY_ROPE_CAPTURE_DIR}/${name}")
    mirage_verify_native_artifact("${input}" "${expected}")
  endforeach()

  set(cubin "${MIRAGE_QUERY_ROPE_CAPTURE_DIR}/kernel.cubin")
  set(source "${MIRAGE_QUERY_ROPE_CAPTURE_DIR}/upstream-kernels.py")
  set(header "${CMAKE_CURRENT_BINARY_DIR}/query_rope_cubin.hpp")
  mirage_embed_verified_cubin("${cubin}" "${source}" "${header}" query_rope
      674f22379bf1f4117331f5aa705faddcabe7f81c18db70f04d08e0f7dbc7ddb0
      9f600541c0895436526f02c0369dca6fc06b629cba75dfeb8e717760a11be7f0)
  mirage_embed_shared_indexer(query "${source}" shared_header)
  # Both native consumers include the full header. One producer prevents Make
  # from running its crash-safe publisher concurrently for separate targets.
  add_custom_target(mirage_glm_moe_dsa_query_rope_cubins DEPENDS "${header}" "${shared_header}")
  add_library(mirage_glm_moe_dsa_query_rope_plugin STATIC src/plugin.cpp)
  add_dependencies(mirage_glm_moe_dsa_query_rope_plugin mirage_glm_moe_dsa_query_rope_cubins)
  target_compile_features(mirage_glm_moe_dsa_query_rope_plugin PUBLIC cxx_std_20)
  target_include_directories(mirage_glm_moe_dsa_query_rope_plugin
                             PUBLIC include ../../../include PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(mirage_glm_moe_dsa_query_rope_plugin PRIVATE CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_query_rope_plugin PRIVATE -Wall -Wextra -Wpedantic -Werror)
  # Retain the independent pure-Driver harness; Plugin execution is a separate gate.
  add_executable(mirage_glm_moe_dsa_query_rope_native_probe tools/native_probe.cpp)
  add_dependencies(mirage_glm_moe_dsa_query_rope_native_probe mirage_glm_moe_dsa_query_rope_cubins)
  target_compile_features(mirage_glm_moe_dsa_query_rope_native_probe PRIVATE cxx_std_20)
  target_include_directories(mirage_glm_moe_dsa_query_rope_native_probe PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(mirage_glm_moe_dsa_query_rope_native_probe PRIVATE CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_query_rope_native_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(mirage_glm_moe_dsa_query_rope_plugin_probe tools/plugin_probe.cpp)
  target_link_libraries(mirage_glm_moe_dsa_query_rope_plugin_probe
                       PRIVATE mirage_glm_moe_dsa_query_rope_plugin CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_query_rope_plugin_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
