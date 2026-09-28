# Main-only bounded integration of existing Package/ModelRuntime and Plugins.
foreach(role token_io norm qkv_a kw norm_rope q_b latent_bmm query_rope indexer_select sparse_mla attention_output dense_ffn lm_head)
  if(NOT TARGET mirage_glm_moe_dsa_${role}_plugin)
    message(FATAL_ERROR "Layer0 acceptance requires the real ${role} Plugin")
  endif()
  list(APPEND layer0_plugins mirage_glm_moe_dsa_${role}_plugin)
endforeach()

# New immutable prefix3 Package gate; retain every existing layer0 target and
# its frozen diagnostic wire. Model selection never enters Generic Runtime.
if(MIRAGE_BUILD_GLM_MOE_DSA_PREFIX3)
  foreach(required mirage_glm_moe_dsa_resident_plugin mirage_glm_moe_dsa_shared_driver mirage_deepgemm_aot_routed_driver)
    if(NOT TARGET ${required})
      message(FATAL_ERROR "Prefix3 acceptance requires ${required}")
    endif()
  endforeach()
  add_executable(mirage_glm_moe_dsa_prefix3_native prefix3_main.cpp)
  target_compile_features(mirage_glm_moe_dsa_prefix3_native PRIVATE cxx_std_20)
  target_link_libraries(mirage_glm_moe_dsa_prefix3_native PRIVATE ${layer0_plugins}
    mirage_glm_moe_dsa_resident_plugin mirage_glm_moe_dsa_shared_driver mirage_deepgemm_aot_routed_driver
    mirage_cuda_runtime_api CUDA::cuda_driver nlohmann_json::nlohmann_json)
  target_compile_options(mirage_glm_moe_dsa_prefix3_native PRIVATE -Wall -Wextra -Wpedantic -Werror)
  # The reviewed p0 gate remains separately runnable. This target advances the
  # same actual ModelSession through supplied positions 0..64 before resetting.
  add_executable(mirage_glm_moe_dsa_prefix3_sequence prefix3_main.cpp)
  target_compile_features(mirage_glm_moe_dsa_prefix3_sequence PRIVATE cxx_std_20)
  target_compile_definitions(mirage_glm_moe_dsa_prefix3_sequence PRIVATE MIRAGE_PREFIX3_SEQUENCE=1)
  target_link_libraries(mirage_glm_moe_dsa_prefix3_sequence PRIVATE ${layer0_plugins}
    mirage_glm_moe_dsa_resident_plugin mirage_glm_moe_dsa_shared_driver mirage_deepgemm_aot_routed_driver
    mirage_cuda_runtime_api CUDA::cuda_driver nlohmann_json::nlohmann_json)
  target_compile_options(mirage_glm_moe_dsa_prefix3_sequence PRIVATE -Wall -Wextra -Wpedantic -Werror)
  # Read-only after-routed/shared workspace copies for the retained nonzero
  # repeat failure. No copy or synchronization inside the 26-kernel path.
  add_executable(mirage_glm_moe_dsa_prefix3_sequence_trace prefix3_main.cpp)
  target_compile_features(mirage_glm_moe_dsa_prefix3_sequence_trace PRIVATE cxx_std_20)
  target_compile_definitions(mirage_glm_moe_dsa_prefix3_sequence_trace PRIVATE
    MIRAGE_PREFIX3_SEQUENCE=1 MIRAGE_PREFIX3_WORKSPACE_TRACE=1)
  target_link_libraries(mirage_glm_moe_dsa_prefix3_sequence_trace PRIVATE ${layer0_plugins}
    mirage_glm_moe_dsa_resident_plugin mirage_glm_moe_dsa_shared_driver mirage_deepgemm_aot_routed_driver
    mirage_cuda_runtime_api CUDA::cuda_driver nlohmann_json::nlohmann_json)
  target_compile_options(mirage_glm_moe_dsa_prefix3_sequence_trace PRIVATE -Wall -Wextra -Wpedantic -Werror)
  # Separate bounded diagnostic for intermittent reset/new-Session divergence.
  # It repeats p0 only; it is not the 65-position sequential numerical gate.
  add_executable(mirage_glm_moe_dsa_prefix3_repeat_stress prefix3_main.cpp)
  target_compile_features(mirage_glm_moe_dsa_prefix3_repeat_stress PRIVATE cxx_std_20)
  target_compile_definitions(mirage_glm_moe_dsa_prefix3_repeat_stress PRIVATE MIRAGE_PREFIX3_REPEAT_STRESS=1)
  target_link_libraries(mirage_glm_moe_dsa_prefix3_repeat_stress PRIVATE ${layer0_plugins}
    mirage_glm_moe_dsa_resident_plugin mirage_glm_moe_dsa_shared_driver mirage_deepgemm_aot_routed_driver
    mirage_cuda_runtime_api CUDA::cuda_driver nlohmann_json::nlohmann_json)
  target_compile_options(mirage_glm_moe_dsa_prefix3_repeat_stress PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(mirage_glm_moe_dsa_prefix3_probe_test prefix3_probe_test.cpp)
  target_link_libraries(mirage_glm_moe_dsa_prefix3_probe_test PRIVATE mirage_kernel_registry)
  # The test intentionally replaces all new/delete overloads with one matched
  # malloc/free allocator to ban launch-time heap use. GCC's interprocedural
  # mismatched-new-delete diagnostic cannot model that replacement correctly.
  target_compile_options(mirage_glm_moe_dsa_prefix3_probe_test PRIVATE -Wall -Wextra -Wpedantic -Werror
    $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
  add_test(NAME mirage_glm_moe_dsa_prefix3_probe_test COMMAND mirage_glm_moe_dsa_prefix3_probe_test)
  add_executable(mirage_glm_moe_dsa_prefix3_routed_workspace_probe_test prefix3_routed_workspace_probe_test.cpp)
  target_link_libraries(mirage_glm_moe_dsa_prefix3_routed_workspace_probe_test PRIVATE mirage_kernel_registry)
  target_compile_options(mirage_glm_moe_dsa_prefix3_routed_workspace_probe_test PRIVATE -Wall -Wextra -Wpedantic -Werror
    $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
  add_test(NAME mirage_glm_moe_dsa_prefix3_routed_workspace_probe_test COMMAND mirage_glm_moe_dsa_prefix3_routed_workspace_probe_test)
  # S5 has its own entrypoint: never alter/relabel the normal sequence binary.
  add_executable(mirage_glm_moe_dsa_prefix3_producer_negative prefix3_negative_main.cpp)
  target_compile_features(mirage_glm_moe_dsa_prefix3_producer_negative PRIVATE cxx_std_20)
  target_link_libraries(mirage_glm_moe_dsa_prefix3_producer_negative PRIVATE ${layer0_plugins}
    mirage_glm_moe_dsa_resident_plugin mirage_glm_moe_dsa_shared_driver mirage_deepgemm_aot_routed_driver
    mirage_cuda_runtime_api CUDA::cuda_driver nlohmann_json::nlohmann_json)
  target_compile_options(mirage_glm_moe_dsa_prefix3_producer_negative PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(mirage_glm_moe_dsa_prefix3_producer_negative_test prefix3_producer_negative_test.cpp)
  target_link_libraries(mirage_glm_moe_dsa_prefix3_producer_negative_test PRIVATE mirage_kernel_registry)
  target_compile_options(mirage_glm_moe_dsa_prefix3_producer_negative_test PRIVATE -Wall -Wextra -Wpedantic -Werror
    $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
  add_test(NAME mirage_glm_moe_dsa_prefix3_producer_negative_test COMMAND mirage_glm_moe_dsa_prefix3_producer_negative_test)
  # Private p0/reset and bounded sequence resource slices. The adapter is compiled as an
  # executable object with observation enabled; setting a macro only on a
  # prebuilt static library's consumer would silently omit the real hooks.
  foreach(resource_target mirage_glm_moe_dsa_prefix3_resources mirage_glm_moe_dsa_prefix3_sequence_resources)
    add_executable(${resource_target} prefix3_main.cpp
      prefix3_resource_audit.cpp ../../../modules/model_runtime/package_runtime_adapter.cpp)
    target_compile_features(${resource_target} PRIVATE cxx_std_20)
    target_compile_definitions(${resource_target} PRIVATE
      MIRAGE_PREFIX3_RESOURCE_AUDIT=1 MIRAGE_EXPERIMENT_STORE_AUDIT=1)
    target_link_libraries(${resource_target} PRIVATE ${layer0_plugins}
      mirage_glm_moe_dsa_resident_plugin mirage_glm_moe_dsa_shared_driver mirage_deepgemm_aot_routed_driver
      mirage_cuda_runtime_api CUDA::cuda_driver nlohmann_json::nlohmann_json)
    target_compile_options(${resource_target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    foreach(symbol pread posix_memalign free cudaHostRegister cudaHostUnregister cudaMallocManaged
                   cudaMalloc cudaFree cudaEventRecord cudaEventQuery close fclose)
      target_link_options(${resource_target} PRIVATE "-Wl,--wrap=${symbol}")
    endforeach()
  endforeach()
  target_compile_definitions(mirage_glm_moe_dsa_prefix3_sequence_resources PRIVATE MIRAGE_PREFIX3_SEQUENCE=1)
  add_executable(mirage_glm_moe_dsa_prefix3_resource_ledger_test prefix3_resource_ledger_test.cpp)
  target_compile_features(mirage_glm_moe_dsa_prefix3_resource_ledger_test PRIVATE cxx_std_20)
  target_compile_options(mirage_glm_moe_dsa_prefix3_resource_ledger_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME mirage_glm_moe_dsa_prefix3_resource_ledger_test COMMAND mirage_glm_moe_dsa_prefix3_resource_ledger_test)
  add_executable(mirage_glm_moe_dsa_prefix3_resource_trace_limits_test prefix3_resource_trace_limits_test.cpp)
  target_compile_features(mirage_glm_moe_dsa_prefix3_resource_trace_limits_test PRIVATE cxx_std_20)
  target_compile_options(mirage_glm_moe_dsa_prefix3_resource_trace_limits_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME mirage_glm_moe_dsa_prefix3_resource_trace_limits_test COMMAND mirage_glm_moe_dsa_prefix3_resource_trace_limits_test)
endif()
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

# Complement the frozen six-state evidence at selected nonzero positions. The
# same actual Plan executes the full history; no fixture tensors enter Runtime.
add_executable(mirage_glm_moe_dsa_layer0_intermediate_probe native_main.cpp)
target_compile_features(mirage_glm_moe_dsa_layer0_intermediate_probe PRIVATE cxx_std_20)
target_compile_definitions(mirage_glm_moe_dsa_layer0_intermediate_probe PRIVATE
  MIRAGE_LAYER0_STATE_PROBE=1 MIRAGE_LAYER0_SEQUENCE_PROBE=1 MIRAGE_LAYER0_INTERMEDIATE_PROBE=1)
target_link_libraries(mirage_glm_moe_dsa_layer0_intermediate_probe PRIVATE
  ${layer0_plugins} mirage_cuda_runtime_api CUDA::cuda_driver)
target_compile_options(mirage_glm_moe_dsa_layer0_intermediate_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(mirage_glm_moe_dsa_layer0_intermediate_probe_test intermediate_probe_test.cpp)
target_link_libraries(mirage_glm_moe_dsa_layer0_intermediate_probe_test PRIVATE mirage_kernel_registry)
target_compile_options(mirage_glm_moe_dsa_layer0_intermediate_probe_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_glm_moe_dsa_layer0_intermediate_probe_test COMMAND mirage_glm_moe_dsa_layer0_intermediate_probe_test)

# The five producer negatives alter only this separate experimental executable.
# Never turn a failed numerical comparison into acceptance of the normal binary.
add_executable(mirage_glm_moe_dsa_layer0_producer_negative native_main.cpp)
target_compile_features(mirage_glm_moe_dsa_layer0_producer_negative PRIVATE cxx_std_20)
target_compile_definitions(mirage_glm_moe_dsa_layer0_producer_negative PRIVATE
  MIRAGE_LAYER0_STATE_PROBE=1 MIRAGE_LAYER0_SEQUENCE_PROBE=1
  MIRAGE_LAYER0_INTERMEDIATE_PROBE=1 MIRAGE_LAYER0_PRODUCER_NEGATIVE=1)
target_link_libraries(mirage_glm_moe_dsa_layer0_producer_negative PRIVATE
  ${layer0_plugins} mirage_cuda_runtime_api CUDA::cuda_driver)
target_compile_options(mirage_glm_moe_dsa_layer0_producer_negative PRIVATE -Wall -Wextra -Wpedantic -Werror)
foreach(test producer_negative producer_negative_adversarial)
  add_executable(mirage_glm_moe_dsa_layer0_${test}_test ${test}_test.cpp)
  target_link_libraries(mirage_glm_moe_dsa_layer0_${test}_test PRIVATE mirage_kernel_registry)
  target_compile_options(mirage_glm_moe_dsa_layer0_${test}_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME mirage_glm_moe_dsa_layer0_${test}_test COMMAND mirage_glm_moe_dsa_layer0_${test}_test)
endforeach()
