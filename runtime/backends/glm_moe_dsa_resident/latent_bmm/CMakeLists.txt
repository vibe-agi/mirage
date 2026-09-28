cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_glm_moe_dsa_latent_bmm LANGUAGES CXX)
endif()

option(MIRAGE_GLM_MOE_DSA_LATENT_BMM_ENABLE_CUDA
       "Build the M=1/2 native cuBLAS latent BMM Plugin" OFF)
enable_testing()
find_package(Threads REQUIRED)
add_executable(mirage_glm_moe_dsa_latent_bmm_plugin_contract_test
               src/plugin.cpp tests/plugin_contract_test.cpp)
target_compile_features(mirage_glm_moe_dsa_latent_bmm_plugin_contract_test PRIVATE cxx_std_20)
target_link_libraries(mirage_glm_moe_dsa_latent_bmm_plugin_contract_test PRIVATE Threads::Threads)
target_include_directories(mirage_glm_moe_dsa_latent_bmm_plugin_contract_test
                           PRIVATE tests/fakes ../kw/tests/fakes include ../../../include)
target_compile_options(mirage_glm_moe_dsa_latent_bmm_plugin_contract_test
                       PRIVATE -Wall -Wextra -Wpedantic -Werror
                       $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_glm_moe_dsa_latent_bmm_plugin_contract_test
         COMMAND mirage_glm_moe_dsa_latent_bmm_plugin_contract_test)
set_tests_properties(mirage_glm_moe_dsa_latent_bmm_plugin_contract_test PROPERTIES TIMEOUT 30)

if(MIRAGE_GLM_MOE_DSA_LATENT_BMM_ENABLE_CUDA)
  find_package(CUDAToolkit 13.0 REQUIRED)
  add_library(mirage_glm_moe_dsa_latent_bmm_plugin STATIC src/plugin.cpp)
  target_compile_features(mirage_glm_moe_dsa_latent_bmm_plugin PUBLIC cxx_std_20)
  target_include_directories(mirage_glm_moe_dsa_latent_bmm_plugin PUBLIC include ../../../include)
  target_link_libraries(mirage_glm_moe_dsa_latent_bmm_plugin
                        PRIVATE CUDA::cuda_driver CUDA::cublas Threads::Threads)
  target_compile_options(mirage_glm_moe_dsa_latent_bmm_plugin PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(mirage_glm_moe_dsa_latent_bmm_native_probe tools/native_probe.cpp)
  target_compile_features(mirage_glm_moe_dsa_latent_bmm_native_probe PRIVATE cxx_std_20)
  target_link_libraries(mirage_glm_moe_dsa_latent_bmm_native_probe
                       PRIVATE mirage_glm_moe_dsa_latent_bmm_plugin CUDA::cuda_driver Threads::Threads)
  target_compile_options(mirage_glm_moe_dsa_latent_bmm_native_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
