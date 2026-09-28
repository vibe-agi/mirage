cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_glm_moe_dsa_norm_rope LANGUAGES CXX)
endif()

option(MIRAGE_GLM_MOE_DSA_NORM_ROPE_ENABLE_CUDA "Build the captured full/shared-indexer M=1 Driver Plugin" OFF)
enable_testing()
find_package(Threads REQUIRED)
add_executable(mirage_glm_moe_dsa_norm_rope_plugin_contract_test
               src/plugin.cpp tests/plugin_contract_test.cpp)
target_compile_features(mirage_glm_moe_dsa_norm_rope_plugin_contract_test PRIVATE cxx_std_20)
target_link_libraries(mirage_glm_moe_dsa_norm_rope_plugin_contract_test PRIVATE Threads::Threads)
target_include_directories(mirage_glm_moe_dsa_norm_rope_plugin_contract_test
                           PRIVATE tests/fakes ../qkv_a/tests/fakes include ../../../include)
target_compile_options(mirage_glm_moe_dsa_norm_rope_plugin_contract_test
                       PRIVATE -Wall -Wextra -Wpedantic -Werror
                       $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_glm_moe_dsa_norm_rope_plugin_contract_test
         COMMAND mirage_glm_moe_dsa_norm_rope_plugin_contract_test)
set_tests_properties(mirage_glm_moe_dsa_norm_rope_plugin_contract_test PROPERTIES TIMEOUT 30)

if(MIRAGE_GLM_MOE_DSA_NORM_ROPE_ENABLE_CUDA)
  find_package(CUDAToolkit 13.0 REQUIRED)
  include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/shared_indexer_capture.cmake)
  set(MIRAGE_NORM_ROPE_CAPTURE_DIR "" CACHE PATH "Accepted position-0 Norm/RoPE capture directory")
  # Exact hashes bind the independently reproduced single sm_121a ELF/no-PTX
  # image and retained license/source. No online PTX or Triton compilation.
  set(norm_capture_files measurement.json kernel.cubin upstream_kernel_source.txt
                         vllm_license.txt triton_license.txt)
  set(norm_capture_hashes
      5005d338a990b98e9777ea5e3c65b38cad52c9e5eb612b5b41a7ff2b38bd204f
      c0c8b7294ca5e4c2e1028f6a054cc0c1e434a607975e4ef1d1baf54105bef48a
      9f600541c0895436526f02c0369dca6fc06b629cba75dfeb8e717760a11be7f0
      c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4
      92640fb97222fd0a698ff28ce0c3782c172623f8d6c609b557636a80f28fb946)
  foreach(name expected IN ZIP_LISTS norm_capture_files norm_capture_hashes)
    set(input "${MIRAGE_NORM_ROPE_CAPTURE_DIR}/${name}")
    mirage_verify_native_artifact("${input}" "${expected}")
  endforeach()
  set(norm_cubin "${MIRAGE_NORM_ROPE_CAPTURE_DIR}/kernel.cubin")
  set(norm_source "${MIRAGE_NORM_ROPE_CAPTURE_DIR}/upstream_kernel_source.txt")
  set(norm_header "${CMAKE_CURRENT_BINARY_DIR}/norm_rope_cubin.hpp")
  mirage_embed_verified_cubin("${norm_cubin}" "${norm_source}" "${norm_header}" norm_rope
      c0c8b7294ca5e4c2e1028f6a054cc0c1e434a607975e4ef1d1baf54105bef48a
      9f600541c0895436526f02c0369dca6fc06b629cba75dfeb8e717760a11be7f0)
  mirage_embed_shared_indexer(norm "${norm_source}" norm_shared_header)
  add_library(mirage_glm_moe_dsa_norm_rope_plugin STATIC
              src/plugin.cpp ${norm_header} ${norm_shared_header})
  target_compile_features(mirage_glm_moe_dsa_norm_rope_plugin PUBLIC cxx_std_20)
  target_include_directories(mirage_glm_moe_dsa_norm_rope_plugin
                             PUBLIC include ../../../include PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(mirage_glm_moe_dsa_norm_rope_plugin PRIVATE CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_norm_rope_plugin PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(mirage_glm_moe_dsa_norm_rope_native_probe tools/native_probe.cpp ${norm_header})
  target_compile_features(mirage_glm_moe_dsa_norm_rope_native_probe PRIVATE cxx_std_20)
  target_include_directories(mirage_glm_moe_dsa_norm_rope_native_probe PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(mirage_glm_moe_dsa_norm_rope_native_probe
                       PRIVATE mirage_glm_moe_dsa_norm_rope_plugin CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_norm_rope_native_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
