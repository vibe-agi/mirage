cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_glm_moe_dsa_token_io LANGUAGES CXX)
endif()

option(MIRAGE_GLM_MOE_DSA_TOKEN_IO_ENABLE_CUDA "Build the private sm_121 token I/O Plugin" OFF)

enable_testing()
add_executable(mirage_glm_moe_dsa_token_io_plugin_contract_test
               src/plugin.cpp tests/plugin_contract_test.cpp)
target_compile_features(mirage_glm_moe_dsa_token_io_plugin_contract_test PRIVATE cxx_std_20)
target_include_directories(mirage_glm_moe_dsa_token_io_plugin_contract_test
                           PRIVATE include ../../../include src)
target_compile_options(mirage_glm_moe_dsa_token_io_plugin_contract_test
                        PRIVATE -Wall -Wextra -Wpedantic -Werror
                        $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_glm_moe_dsa_token_io_plugin_contract_test
         COMMAND mirage_glm_moe_dsa_token_io_plugin_contract_test)

if(MIRAGE_GLM_MOE_DSA_TOKEN_IO_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit 13.0 REQUIRED)
  add_library(mirage_glm_moe_dsa_token_io_plugin STATIC src/plugin.cpp cuda/token_io_m1.cu)
  target_compile_features(mirage_glm_moe_dsa_token_io_plugin PUBLIC cxx_std_20)
  target_include_directories(mirage_glm_moe_dsa_token_io_plugin
                             PUBLIC include ../../../include PRIVATE src)
  target_link_libraries(mirage_glm_moe_dsa_token_io_plugin PRIVATE CUDA::cudart CUDA::cuda_driver)
  set_target_properties(mirage_glm_moe_dsa_token_io_plugin PROPERTIES
      CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF
      CUDA_ARCHITECTURES "121-real")
  target_compile_options(mirage_glm_moe_dsa_token_io_plugin PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Werror>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)
  add_executable(mirage_glm_moe_dsa_token_io_native_probe tools/native_probe.cpp)
  target_compile_features(mirage_glm_moe_dsa_token_io_native_probe PRIVATE cxx_std_20)
  target_link_libraries(mirage_glm_moe_dsa_token_io_native_probe PRIVATE
      mirage_glm_moe_dsa_token_io_plugin CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_token_io_native_probe PRIVATE
      -Wall -Wextra -Wpedantic -Werror)
endif()
