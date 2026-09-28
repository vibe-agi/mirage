# Main-only bounded integration of existing Package/ModelRuntime and Plugins.
foreach(role token_io norm qkv_a kw norm_rope q_b latent_bmm query_rope indexer_select sparse_mla attention_output dense_ffn lm_head)
  if(NOT TARGET mirage_glm_moe_dsa_${role}_plugin)
    message(FATAL_ERROR "Layer0 acceptance requires the real ${role} Plugin")
  endif()
  list(APPEND layer0_plugins mirage_glm_moe_dsa_${role}_plugin)
endforeach()
if(NOT TARGET mirage_cuda_runtime_api)
  message(FATAL_ERROR "Layer0 acceptance requires the real CUDA execution platform")
endif()
add_executable(mirage_glm_moe_dsa_layer0_native native_main.cpp)
target_compile_features(mirage_glm_moe_dsa_layer0_native PRIVATE cxx_std_20)
target_link_libraries(mirage_glm_moe_dsa_layer0_native PRIVATE
  ${layer0_plugins} mirage_cuda_runtime_api CUDA::cuda_driver)
target_compile_options(mirage_glm_moe_dsa_layer0_native PRIVATE -Wall -Wextra -Wpedantic -Werror)

# Same Package, kernels, arithmetic and execution path, plus read-only copies
# before the existing completion event. Never replace the unobserved binary.
add_executable(mirage_glm_moe_dsa_layer0_state_probe native_main.cpp)
target_compile_features(mirage_glm_moe_dsa_layer0_state_probe PRIVATE cxx_std_20)
target_compile_definitions(mirage_glm_moe_dsa_layer0_state_probe PRIVATE MIRAGE_LAYER0_STATE_PROBE=1)
target_link_libraries(mirage_glm_moe_dsa_layer0_state_probe PRIVATE
  ${layer0_plugins} mirage_cuda_runtime_api CUDA::cuda_driver)
target_compile_options(mirage_glm_moe_dsa_layer0_state_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(mirage_glm_moe_dsa_layer0_state_probe_test state_probe_test.cpp)
target_link_libraries(mirage_glm_moe_dsa_layer0_state_probe_test PRIVATE mirage_kernel_registry)
target_compile_options(mirage_glm_moe_dsa_layer0_state_probe_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_glm_moe_dsa_layer0_state_probe_test COMMAND mirage_glm_moe_dsa_layer0_state_probe_test)

# Consecutive positions use the same Plan/session and actual KV state. The
# experiment observes six states per step; no reference tensor enters the child.
add_executable(mirage_glm_moe_dsa_layer0_sequence_probe native_main.cpp)
target_compile_features(mirage_glm_moe_dsa_layer0_sequence_probe PRIVATE cxx_std_20)
target_compile_definitions(mirage_glm_moe_dsa_layer0_sequence_probe PRIVATE
  MIRAGE_LAYER0_STATE_PROBE=1 MIRAGE_LAYER0_SEQUENCE_PROBE=1)
target_link_libraries(mirage_glm_moe_dsa_layer0_sequence_probe PRIVATE
  ${layer0_plugins} mirage_cuda_runtime_api CUDA::cuda_driver)
target_compile_options(mirage_glm_moe_dsa_layer0_sequence_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
