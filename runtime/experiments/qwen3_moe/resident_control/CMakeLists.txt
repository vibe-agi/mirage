cmake_minimum_required(VERSION 3.24)
# Composition only: the same Package loader, ModelRuntime and token driver.
# This target is entered solely by the root's explicit Qwen control option.
if(NOT TARGET mirage_model_runtime_candidate OR NOT TARGET mirage_cuda_runtime_api)
  message(FATAL_ERROR "Qwen control requires the integrated native Runtime build")
endif()
add_subdirectory(../dual_node ${CMAKE_CURRENT_BINARY_DIR}/dual_node)
if(NOT TARGET mirage_full_target_token_driver)
  add_library(mirage_full_target_token_driver STATIC
    ../../glm_moe_dsa/full_target_runtime/generation.cpp)
  target_compile_features(mirage_full_target_token_driver PUBLIC cxx_std_20)
  target_include_directories(mirage_full_target_token_driver PUBLIC
    ../../glm_moe_dsa/full_target_runtime)
  target_link_libraries(mirage_full_target_token_driver PUBLIC mirage_model_runtime_candidate)
  target_compile_options(mirage_full_target_token_driver PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_executable(mirage_qwen3_generation_contract_test
  ../../glm_moe_dsa/full_target_runtime/generation_test.cpp)
target_link_libraries(mirage_qwen3_generation_contract_test PRIVATE mirage_full_target_token_driver)
target_compile_options(mirage_qwen3_generation_contract_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_qwen3_generation_contract_test COMMAND mirage_qwen3_generation_contract_test)
set_tests_properties(mirage_qwen3_generation_contract_test PROPERTIES TIMEOUT 30)
add_executable(mirage_qwen3_resident_control native_main.cpp)
target_compile_features(mirage_qwen3_resident_control PRIVATE cxx_std_20)
target_include_directories(mirage_qwen3_resident_control PRIVATE ../../../src)
if(MIRAGE_NVTX3_INCLUDE_DIR)
  target_include_directories(mirage_qwen3_resident_control SYSTEM PRIVATE "${MIRAGE_NVTX3_INCLUDE_DIR}")
endif()
target_compile_options(mirage_qwen3_resident_control PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(mirage_qwen3_resident_control PRIVATE
  mirage_full_target_token_driver mirage_model_runtime_candidate mirage_cuda_runtime_api
  mirage_qwen3_moe_basic_plugin mirage_qwen3_linear_plugin mirage_qwen_gqa
  mirage_qwen3_moe_qk_rope_plugin mirage_qwen3_routed_plugin
  mirage_qwen3_cluster_store
  mirage_sha256 nlohmann_json::nlohmann_json CUDA::cuda_driver CUDA::nvtx3)
if(MIRAGE_QWEN3_RESIDENT_ROUTED)
  target_link_libraries(mirage_qwen3_resident_control PRIVATE mirage_resident_decode_store)
  target_compile_definitions(mirage_qwen3_resident_control PRIVATE MIRAGE_QWEN3_RESIDENT_ROUTED=1)
endif()

add_executable(mirage_qwen3_weight_access_probe weight_access_probe.cpp)
target_compile_features(mirage_qwen3_weight_access_probe PRIVATE cxx_std_20)
target_include_directories(mirage_qwen3_weight_access_probe PRIVATE ../../../src)
target_compile_options(mirage_qwen3_weight_access_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(mirage_qwen3_weight_access_probe PRIVATE mirage_qwen3_moe_basic_plugin
  mirage_sha256 nlohmann_json::nlohmann_json CUDA::cuda_driver)

if(MIRAGE_QWEN3_RESIDENT_ROUTED)
  add_executable(mirage_qwen3_resident_window_probe resident_window_probe.cpp)
  target_compile_features(mirage_qwen3_resident_window_probe PRIVATE cxx_std_20)
  target_include_directories(mirage_qwen3_resident_window_probe PRIVATE
    ../../../backends/qwen3_moe_resident/routed/src)
  target_link_libraries(mirage_qwen3_resident_window_probe PRIVATE
    mirage_qwen3_routed_plugin mirage_package_runtime CUDA::cuda_driver)
  target_compile_options(mirage_qwen3_resident_window_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
