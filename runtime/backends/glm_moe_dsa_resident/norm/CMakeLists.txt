cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_glm_moe_dsa_norm LANGUAGES CXX)
endif()

option(MIRAGE_GLM_MOE_DSA_NORM_ENABLE_CUDA "Build the private sm_121 RMSNorm Plugin" OFF)

enable_testing()
add_executable(mirage_glm_moe_dsa_norm_plugin_contract_test
               src/plugin.cpp tests/plugin_contract_test.cpp)
target_compile_features(mirage_glm_moe_dsa_norm_plugin_contract_test PRIVATE cxx_std_20)
target_include_directories(mirage_glm_moe_dsa_norm_plugin_contract_test
                           PRIVATE include ../../../include src)
target_compile_options(mirage_glm_moe_dsa_norm_plugin_contract_test
                        PRIVATE -Wall -Wextra -Wpedantic -Werror
                        $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_glm_moe_dsa_norm_plugin_contract_test
         COMMAND mirage_glm_moe_dsa_norm_plugin_contract_test)

if(MIRAGE_GLM_MOE_DSA_NORM_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit 13.0 REQUIRED)
  add_library(mirage_glm_moe_dsa_norm_plugin STATIC src/plugin.cpp cuda/norm_m1.cu)
  target_compile_features(mirage_glm_moe_dsa_norm_plugin PUBLIC cxx_std_20)
  target_include_directories(mirage_glm_moe_dsa_norm_plugin
                             PUBLIC include ../../../include PRIVATE src)
  target_link_libraries(mirage_glm_moe_dsa_norm_plugin PRIVATE CUDA::cudart CUDA::cuda_driver)
  set_target_properties(mirage_glm_moe_dsa_norm_plugin PROPERTIES
      CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF
      CUDA_ARCHITECTURES "121-real")
  target_compile_options(mirage_glm_moe_dsa_norm_plugin PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Werror>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)

  # Activation/acceptance file IO only; the Plugin has no JSON dependency.
  if(NOT TARGET nlohmann_json::nlohmann_json)
    find_package(nlohmann_json 3.12.0 REQUIRED)
  endif()
  if(TARGET mirage_sha256)
    set(NORM_SHA256_TARGET mirage_sha256)
  else()
    add_library(mirage_glm_moe_dsa_norm_sha256 STATIC ../../../src/sha256.cpp)
    find_package(OpenSSL 3.0...<4 REQUIRED COMPONENTS Crypto)
    target_link_libraries(mirage_glm_moe_dsa_norm_sha256 PUBLIC OpenSSL::Crypto)
    set(NORM_SHA256_TARGET mirage_glm_moe_dsa_norm_sha256)
  endif()
  add_executable(mirage_glm_moe_dsa_norm_m1_harness tools/norm_m1_harness.cpp)
  target_compile_features(mirage_glm_moe_dsa_norm_m1_harness PRIVATE cxx_std_20)
  target_include_directories(mirage_glm_moe_dsa_norm_m1_harness PRIVATE ../../../src)
  target_link_libraries(mirage_glm_moe_dsa_norm_m1_harness PRIVATE
      mirage_glm_moe_dsa_norm_plugin ${NORM_SHA256_TARGET}
      CUDA::cuda_driver nlohmann_json::nlohmann_json)
  target_compile_options(mirage_glm_moe_dsa_norm_m1_harness PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
