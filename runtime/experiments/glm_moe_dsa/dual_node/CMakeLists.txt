# Private, bounded validation entry. The actual PackageRuntime and AOT Driver
# are reused; no fake store or inherited fixed-experts-0..7 Oracle.
add_executable(mirage_glm53_subset_package_harness subset_package_harness.cpp)
target_include_directories(mirage_glm53_subset_package_harness PRIVATE
  .. ../layer0_runtime ../../../src)
target_link_libraries(mirage_glm53_subset_package_harness PRIVATE
  mirage_package_runtime mirage_deepgemm_aot_routed_driver
  mirage_deepgemm_aot_routed_fixed_contract mirage_sha256
  CUDA::cuda_driver nlohmann_json::nlohmann_json)
target_compile_options(mirage_glm53_subset_package_harness PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

# Compiler-only bundle produced by routed/indirect/build.py. Empty by default:
# the candidate must pass this private gate before entering OwnerExecutor.
set(MIRAGE_GLM53_GROUPED_EXPERT_BUNDLE "" CACHE PATH
    "Frozen GLM independent-Block grouped bundle")
if(MIRAGE_GLM53_GROUPED_EXPERT_BUNDLE)
  file(SHA256 "${MIRAGE_GLM53_GROUPED_EXPERT_BUNDLE}/receipt.json" grouped_receipt_sha)
  file(SHA256 "${MIRAGE_GLM53_GROUPED_EXPERT_BUNDLE}/glm_indirect_artifacts.hpp" grouped_header_sha)
  if(NOT grouped_receipt_sha STREQUAL
       "a68da50dbc201d2eb1726eb49724eb0977fc040811323445a8f5e7425034f815" OR
     NOT grouped_header_sha STREQUAL
       "3a17fead49824e118b5d25b4bc64bd9d3fa104126a000c92b559d2d2004f8a3b")
    message(FATAL_ERROR "GLM grouped Expert candidate evidence differs")
  endif()
  add_executable(mirage_glm53_grouped_expert_harness grouped_expert_harness.cpp)
  target_include_directories(mirage_glm53_grouped_expert_harness PRIVATE
    "${MIRAGE_GLM53_GROUPED_EXPERT_BUNDLE}" .. ../layer0_runtime ../../../src)
  target_link_libraries(mirage_glm53_grouped_expert_harness PRIVATE
    mirage_deepgemm_aot_routed_driver mirage_deepgemm_aot_routed_fixed_contract
    mirage_sha256 CUDA::cuda_driver nlohmann_json::nlohmann_json)
  target_compile_options(mirage_glm53_grouped_expert_harness PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
endif()

add_library(mirage_glm53_route_wire STATIC route_wire.cpp shared_result_wire.cpp)
target_link_libraries(mirage_glm53_route_wire PUBLIC mirage_expert_transport)
target_compile_options(mirage_glm53_route_wire PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_executable(mirage_glm53_route_wire_test route_wire_test.cpp)
target_link_libraries(mirage_glm53_route_wire_test PRIVATE mirage_glm53_route_wire)
target_compile_options(mirage_glm53_route_wire_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror
  $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_glm53_route_wire_test COMMAND mirage_glm53_route_wire_test)
set_tests_properties(mirage_glm53_route_wire_test PROPERTIES TIMEOUT 20)

# One fixed two-host hardware probe, not a general cluster service. Worker
# consumes only its local CUDA-ready Package; the Oracle is Head-only.
add_executable(mirage_glm53_two_node_harness two_node_harness.cpp owner_executor.cpp)
add_executable(mirage_glm53_two_node_boundary_test two_node_boundary_test.cpp owner_executor.cpp)
add_executable(mirage_glm53_two_node_fault_client two_node_fault_client.cpp owner_executor.cpp)
foreach(target mirage_glm53_two_node_harness mirage_glm53_two_node_boundary_test
               mirage_glm53_two_node_fault_client)
  target_include_directories(${target} PRIVATE .. ../layer0_runtime ../../../src)
  target_link_libraries(${target} PRIVATE
    mirage_package_runtime mirage_deepgemm_aot_routed_driver
    mirage_deepgemm_aot_routed_fixed_contract mirage_sha256 mirage_glm53_route_wire
    CUDA::cuda_driver nlohmann_json::nlohmann_json)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
endforeach()
add_test(NAME mirage_glm53_two_node_boundary_test COMMAND mirage_glm53_two_node_boundary_test)
set_tests_properties(mirage_glm53_two_node_boundary_test PROPERTIES TIMEOUT 20)

add_library(mirage_glm53_peer_connection STATIC peer_connection.cpp)
target_link_libraries(mirage_glm53_peer_connection PUBLIC mirage_expert_transport)
target_compile_options(mirage_glm53_peer_connection PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(mirage_glm53_peer_connection_test peer_connection_test.cpp)
target_link_libraries(mirage_glm53_peer_connection_test PRIVATE mirage_glm53_peer_connection)
target_compile_options(mirage_glm53_peer_connection_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_glm53_peer_connection_test COMMAND mirage_glm53_peer_connection_test)
set_tests_properties(mirage_glm53_peer_connection_test PROPERTIES TIMEOUT 20)

# Startup-only future-route input for the opt-in perfect-prediction experiment.
# No Plugin ABI or default ModelRuntime behavior changes.
add_library(mirage_glm53_oracle_trace STATIC oracle_trace.cpp)
target_include_directories(mirage_glm53_oracle_trace PRIVATE ../../../src)
target_link_libraries(mirage_glm53_oracle_trace PUBLIC mirage_glm53_peer_connection
  PRIVATE nlohmann_json::nlohmann_json)
target_compile_features(mirage_glm53_oracle_trace PUBLIC cxx_std_20)
target_compile_options(mirage_glm53_oracle_trace PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(mirage_glm53_oracle_trace_test oracle_trace_test.cpp)
target_link_libraries(mirage_glm53_oracle_trace_test PRIVATE mirage_glm53_oracle_trace
  nlohmann_json::nlohmann_json)
target_compile_options(mirage_glm53_oracle_trace_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_glm53_oracle_trace_test COMMAND mirage_glm53_oracle_trace_test)
set_tests_properties(mirage_glm53_oracle_trace_test PROPERTIES TIMEOUT 20)
foreach(target mirage_glm53_two_node_harness mirage_glm53_two_node_boundary_test
               mirage_glm53_two_node_fault_client)
  target_link_libraries(${target} PRIVATE mirage_glm53_oracle_trace Threads::Threads)
endforeach()

# Opt-in O-projection TP2 decision gate. It can replace a bounded contiguous
# layer range; the production target and default test set stay unchanged.
option(MIRAGE_BUILD_GLM53_ATTENTION_OUTPUT_TP_RUNTIME
       "Build the private two-node attention-output TP2 gate" OFF)
if(MIRAGE_BUILD_GLM53_ATTENTION_OUTPUT_TP_RUNTIME)
  if(NOT TARGET mirage_expert_rdma OR
     NOT TARGET mirage_glm_moe_dsa_layer0_native OR
     NOT TARGET mirage_glm_moe_dsa_attention_output_plugin)
    message(FATAL_ERROR
      "Attention-output TP2 requires RDMA, layer0, and the real attention-output Plugin")
  endif()
  add_library(mirage_glm53_attention_output_tp_runtime STATIC
    attention_output_tp_runtime.cpp)
  target_include_directories(mirage_glm53_attention_output_tp_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ../../../src)
  target_link_libraries(mirage_glm53_attention_output_tp_runtime PUBLIC
    mirage_glm_moe_dsa_attention_output_plugin mirage_glm53_peer_connection
    mirage_expert_rdma PRIVATE mirage_sha256 CUDA::cuda_driver)
  target_compile_options(mirage_glm53_attention_output_tp_runtime PRIVATE
    -Wall -Wextra -Wpedantic -Werror)

  add_executable(mirage_glm53_attention_output_tp_worker
    attention_output_tp_worker.cpp)
  target_link_libraries(mirage_glm53_attention_output_tp_worker PRIVATE
    mirage_glm53_attention_output_tp_runtime)
  target_compile_options(mirage_glm53_attention_output_tp_worker PRIVATE
    -Wall -Wextra -Wpedantic -Werror)

  get_target_property(layer0_links mirage_glm_moe_dsa_layer0_native LINK_LIBRARIES)
  add_executable(mirage_glm53_layer0_attention_output_tp
    ../layer0_runtime/native_main.cpp)
  target_compile_features(mirage_glm53_layer0_attention_output_tp PRIVATE cxx_std_20)
  target_compile_definitions(mirage_glm53_layer0_attention_output_tp PRIVATE
    MIRAGE_LAYER0_ATTENTION_OUTPUT_TP=1)
  target_link_libraries(mirage_glm53_layer0_attention_output_tp PRIVATE
    ${layer0_links} mirage_glm53_attention_output_tp_runtime)
  target_compile_options(mirage_glm53_layer0_attention_output_tp PRIVATE
    -Wall -Wextra -Wpedantic -Werror)

  add_executable(mirage_glm53_layer0_timing ../layer0_runtime/native_main.cpp)
  target_compile_features(mirage_glm53_layer0_timing PRIVATE cxx_std_20)
  target_compile_definitions(mirage_glm53_layer0_timing PRIVATE
    MIRAGE_LAYER0_TIMING=1)
  target_link_libraries(mirage_glm53_layer0_timing PRIVATE ${layer0_links})
  target_compile_options(mirage_glm53_layer0_timing PRIVATE
    -Wall -Wextra -Wpedantic -Werror)

  add_executable(mirage_glm53_layer0_attention_output_tp_timing
    ../layer0_runtime/native_main.cpp)
  target_compile_features(mirage_glm53_layer0_attention_output_tp_timing PRIVATE
    cxx_std_20)
  target_compile_definitions(mirage_glm53_layer0_attention_output_tp_timing PRIVATE
    MIRAGE_LAYER0_ATTENTION_OUTPUT_TP=1 MIRAGE_LAYER0_TIMING=1)
  target_link_libraries(mirage_glm53_layer0_attention_output_tp_timing PRIVATE
    ${layer0_links} mirage_glm53_attention_output_tp_runtime)
  target_compile_options(mirage_glm53_layer0_attention_output_tp_timing PRIVATE
    -Wall -Wextra -Wpedantic -Werror)

  add_executable(mirage_glm53_attention_output_tp_runtime_test
    attention_output_tp_runtime_test.cpp)
  target_include_directories(mirage_glm53_attention_output_tp_runtime_test PRIVATE
    ../../../src)
  target_link_libraries(mirage_glm53_attention_output_tp_runtime_test PRIVATE
    mirage_glm53_attention_output_tp_runtime)
  target_compile_options(mirage_glm53_attention_output_tp_runtime_test PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME mirage_glm53_attention_output_tp_runtime_test
    COMMAND mirage_glm53_attention_output_tp_runtime_test)
  set_tests_properties(mirage_glm53_attention_output_tp_runtime_test PROPERTIES
    TIMEOUT 20)
endif()

option(MIRAGE_BUILD_GLM53_LM_HEAD_TP_RUNTIME
       "Build the private two-node LM-head TP2 gate" OFF)
if(MIRAGE_BUILD_GLM53_LM_HEAD_TP_RUNTIME)
  if(NOT TARGET mirage_expert_rdma OR
     NOT TARGET mirage_glm_moe_dsa_lm_head_plugin)
    message(FATAL_ERROR "LM-head TP2 requires RDMA and the real LM-head Plugin")
  endif()
  add_library(mirage_glm53_lm_head_tp_runtime STATIC lm_head_tp_runtime.cpp)
  target_include_directories(mirage_glm53_lm_head_tp_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ../../../src)
  target_link_libraries(mirage_glm53_lm_head_tp_runtime PUBLIC
    mirage_glm_moe_dsa_lm_head_plugin mirage_glm53_peer_connection
    mirage_expert_rdma PRIVATE mirage_sha256 CUDA::cuda_driver CUDA::cublas)
  target_compile_options(mirage_glm53_lm_head_tp_runtime PRIVATE
    -Wall -Wextra -Wpedantic -Werror)

  add_executable(mirage_glm53_lm_head_tp_worker lm_head_tp_worker.cpp)
  target_link_libraries(mirage_glm53_lm_head_tp_worker PRIVATE
    mirage_glm53_lm_head_tp_runtime)
  target_compile_options(mirage_glm53_lm_head_tp_worker PRIVATE
    -Wall -Wextra -Wpedantic -Werror)

  add_executable(mirage_glm53_lm_head_tp_runtime_test
    lm_head_tp_runtime_test.cpp)
  target_include_directories(mirage_glm53_lm_head_tp_runtime_test
    SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_include_directories(mirage_glm53_lm_head_tp_runtime_test
    PRIVATE ../../../src)
  target_link_libraries(mirage_glm53_lm_head_tp_runtime_test PRIVATE
    mirage_glm53_lm_head_tp_runtime)
  target_compile_options(mirage_glm53_lm_head_tp_runtime_test PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME mirage_glm53_lm_head_tp_runtime_test
    COMMAND mirage_glm53_lm_head_tp_runtime_test)
  set_tests_properties(mirage_glm53_lm_head_tp_runtime_test PROPERTIES
    TIMEOUT 30)
endif()

# Explicit two-process synthetic RPC measurement; never a GPU/model benchmark.
# Not a CTest: Main supplies both real private endpoints and a fresh test port.
add_executable(mirage_glm53_peer_latency_probe peer_latency_probe.cpp)
target_link_libraries(mirage_glm53_peer_latency_probe PRIVATE
  mirage_glm53_peer_connection mirage_glm53_route_wire)
target_compile_options(mirage_glm53_peer_latency_probe PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

# Real CUDA late-API-failure qualification, with executable-local observation.
# Wrappers always call the real driver; no fake CUDA headers or production hooks.
add_executable(mirage_glm53_owner_gpu_failure_probe
  owner_gpu_failure_probe.cpp owner_executor.cpp)
target_include_directories(mirage_glm53_owner_gpu_failure_probe PRIVATE
  .. ../layer0_runtime ../../../src)
target_link_libraries(mirage_glm53_owner_gpu_failure_probe PRIVATE
  mirage_package_runtime mirage_deepgemm_aot_routed_driver
  mirage_deepgemm_aot_routed_fixed_contract mirage_sha256
  CUDA::cuda_driver nlohmann_json::nlohmann_json Threads::Threads)
target_link_libraries(mirage_glm53_owner_gpu_failure_probe PRIVATE mirage_glm53_oracle_trace)
target_compile_options(mirage_glm53_owner_gpu_failure_probe PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
target_link_options(mirage_glm53_owner_gpu_failure_probe PRIVATE
  -Wl,--wrap=cuLaunchKernelEx -Wl,--wrap=cuStreamSynchronize)

if(TARGET mirage_model_runtime_candidate)
  option(MIRAGE_GLM53_RDMA_CONTROL "Use qualified native RC for private GLM Owner dispatch" OFF)
  option(MIRAGE_BUILD_GLM53_SHARED_OVERLAP
         "Build the private prefix3 shared/routed overlap gate" OFF)
  option(MIRAGE_BUILD_GLM53_SHARED_TAIL
         "Build the private full-Target local-Owner-tail shared overlap gate" OFF)
  option(MIRAGE_BUILD_GLM53_REMOTE_SHARED
         "Build the private routed-RPC shared-Expert piggyback gate" OFF)
  if(MIRAGE_BUILD_GLM53_SHARED_OVERLAP AND MIRAGE_BUILD_GLM53_SHARED_TAIL)
    message(FATAL_ERROR
      "Early shared overlap and local-Owner-tail overlap are separate experiments")
  endif()
  add_library(mirage_glm53_cluster_store STATIC cluster_store.cpp owner_executor.cpp)
  target_include_directories(mirage_glm53_cluster_store PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE .. ../../../src)
  target_link_libraries(mirage_glm53_cluster_store PUBLIC mirage_model_runtime_candidate
    mirage_glm53_peer_connection
    PRIVATE mirage_deepgemm_aot_routed_driver mirage_deepgemm_aot_routed_fixed_contract
    mirage_glm53_route_wire mirage_sha256
    CUDA::cuda_driver nlohmann_json::nlohmann_json)
  target_link_libraries(mirage_glm53_cluster_store PRIVATE mirage_glm53_oracle_trace Threads::Threads)
  target_compile_options(mirage_glm53_cluster_store PRIVATE -Wall -Wextra -Wpedantic -Werror)
  if(MIRAGE_GLM53_RDMA_CONTROL)
    if(NOT TARGET mirage_expert_rdma)
      message(FATAL_ERROR "GLM RDMA control requires MIRAGE_BUILD_RDMA_PEER=ON and native rdma-core")
    endif()
    target_link_libraries(mirage_glm53_cluster_store PRIVATE mirage_expert_rdma)
    # native_main reads the reserve in the public header; keep the definition
    # consistent in Head, Worker and prefix entry points.
    target_compile_definitions(mirage_glm53_cluster_store PUBLIC MIRAGE_GLM53_RDMA_CONTROL=1)
  endif()
  add_executable(mirage_glm53_owner_worker owner_worker_main.cpp)
  target_link_libraries(mirage_glm53_owner_worker PRIVATE mirage_glm53_cluster_store)
  target_compile_options(mirage_glm53_owner_worker PRIVATE -Wall -Wextra -Wpedantic -Werror)
  # Host lifecycle of the real ClusterStore; only external CUDA/Owner/connect
  # collaborators are substituted. Numerical/Package gates use the native CLI.
  add_executable(mirage_glm53_cluster_store_lifecycle_test cluster_store_lifecycle_test.cpp)
  target_include_directories(mirage_glm53_cluster_store_lifecycle_test BEFORE PRIVATE
    ../../../backends/deepgemm_aot/tests/fakes
    ../../../src ../../../modules/model_runtime
    ../../../backends/deepgemm_aot/include
    ../../../backends/deepgemm_aot/routed/include
    ../../../plugins/glm_moe_dsa/include)
  target_link_libraries(mirage_glm53_cluster_store_lifecycle_test PRIVATE
    mirage_model_runtime_candidate mirage_glm53_route_wire mirage_glm53_peer_connection
    mirage_sha256 nlohmann_json::nlohmann_json Threads::Threads)
  target_compile_options(mirage_glm53_cluster_store_lifecycle_test PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME mirage_glm53_cluster_store_lifecycle_test COMMAND mirage_glm53_cluster_store_lifecycle_test)
  set_tests_properties(mirage_glm53_cluster_store_lifecycle_test PROPERTIES TIMEOUT 20)
  if(MIRAGE_BUILD_GLM53_REMOTE_SHARED)
    if(NOT TARGET mirage_glm_moe_dsa_shared_driver)
      message(FATAL_ERROR "Remote shared gate requires the native shared Driver")
    endif()
    add_library(mirage_glm53_remote_shared_runtime STATIC
      remote_shared_runtime.cpp)
    target_include_directories(mirage_glm53_remote_shared_runtime PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(mirage_glm53_remote_shared_runtime PUBLIC
      mirage_glm_moe_dsa_shared_driver CUDA::cuda_driver)
    target_compile_features(mirage_glm53_remote_shared_runtime PUBLIC cxx_std_20)
    target_compile_options(mirage_glm53_remote_shared_runtime PRIVATE
      -Wall -Wextra -Wpedantic -Werror)

    add_library(mirage_glm53_shared_worker_executor STATIC
      shared_worker_executor.cpp)
    target_include_directories(mirage_glm53_shared_worker_executor PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ../../../src)
    target_link_libraries(mirage_glm53_shared_worker_executor PUBLIC
      mirage_glm_moe_dsa_shared_driver PRIVATE
      mirage_glm53_peer_connection mirage_sha256
      CUDA::cuda_driver nlohmann_json::nlohmann_json)
    target_compile_features(mirage_glm53_shared_worker_executor PUBLIC
      cxx_std_20)
    target_compile_options(mirage_glm53_shared_worker_executor PRIVATE
      -Wall -Wextra -Wpedantic -Werror)

    target_compile_definitions(mirage_glm53_cluster_store PUBLIC
      MIRAGE_GLM53_REMOTE_SHARED=1)
    target_link_libraries(mirage_glm53_cluster_store PRIVATE
      mirage_glm53_remote_shared_runtime
      mirage_glm53_shared_worker_executor)

    add_executable(mirage_glm53_remote_shared_runtime_test
      remote_shared_runtime_test.cpp)
    target_link_libraries(mirage_glm53_remote_shared_runtime_test PRIVATE
      mirage_glm53_remote_shared_runtime)
    target_compile_options(mirage_glm53_remote_shared_runtime_test PRIVATE
      -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME mirage_glm53_remote_shared_runtime_test
      COMMAND mirage_glm53_remote_shared_runtime_test)
    set_tests_properties(mirage_glm53_remote_shared_runtime_test PROPERTIES
      TIMEOUT 20)
  endif()
  if(MIRAGE_BUILD_GLM53_SHARED_TAIL)
    if(NOT TARGET mirage_glm_moe_dsa_shared_driver)
      message(FATAL_ERROR "Shared tail gate requires the native shared Driver")
    endif()
    add_library(mirage_glm53_shared_tail_runtime STATIC
      shared_overlap_runtime.cpp)
    target_include_directories(mirage_glm53_shared_tail_runtime PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(mirage_glm53_shared_tail_runtime PUBLIC
      mirage_glm_moe_dsa_shared_driver CUDA::cuda_driver)
    target_compile_features(mirage_glm53_shared_tail_runtime PUBLIC cxx_std_20)
    target_compile_options(mirage_glm53_shared_tail_runtime PRIVATE
      -Wall -Wextra -Wpedantic -Werror)

    add_executable(mirage_glm53_shared_tail_runtime_test
      shared_overlap_runtime_test.cpp)
    target_link_libraries(mirage_glm53_shared_tail_runtime_test PRIVATE
      mirage_glm53_shared_tail_runtime)
    target_compile_options(mirage_glm53_shared_tail_runtime_test PRIVATE
      -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME mirage_glm53_shared_tail_runtime_test
      COMMAND mirage_glm53_shared_tail_runtime_test)
    set_tests_properties(mirage_glm53_shared_tail_runtime_test PROPERTIES
      TIMEOUT 20)
  endif()
  if(TARGET mirage_glm_moe_dsa_prefix3_native)
    get_target_property(prefix3_links mirage_glm_moe_dsa_prefix3_native LINK_LIBRARIES)
    add_executable(mirage_glm53_cluster_prefix3 ../layer0_runtime/prefix3_main.cpp)
    target_compile_definitions(mirage_glm53_cluster_prefix3 PRIVATE MIRAGE_PREFIX3_OWNER_DISPATCH=1)
    target_link_libraries(mirage_glm53_cluster_prefix3 PRIVATE ${prefix3_links} mirage_glm53_cluster_store)
    target_compile_options(mirage_glm53_cluster_prefix3 PRIVATE -Wall -Wextra -Wpedantic -Werror)
    if(MIRAGE_BUILD_GLM53_SHARED_OVERLAP)
      if(NOT TARGET mirage_glm_moe_dsa_shared_driver)
        message(FATAL_ERROR "Shared/routed overlap requires the native shared Driver")
      endif()
      add_library(mirage_glm53_shared_overlap_runtime STATIC
        shared_overlap_runtime.cpp)
      target_include_directories(mirage_glm53_shared_overlap_runtime PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR})
      target_link_libraries(mirage_glm53_shared_overlap_runtime PUBLIC
        mirage_glm_moe_dsa_shared_driver CUDA::cuda_driver)
      target_compile_features(mirage_glm53_shared_overlap_runtime PUBLIC cxx_std_20)
      target_compile_options(mirage_glm53_shared_overlap_runtime PRIVATE
        -Wall -Wextra -Wpedantic -Werror)

      add_executable(mirage_glm53_shared_overlap_runtime_test
        shared_overlap_runtime_test.cpp)
      target_link_libraries(mirage_glm53_shared_overlap_runtime_test PRIVATE
        mirage_glm53_shared_overlap_runtime)
      target_compile_options(mirage_glm53_shared_overlap_runtime_test PRIVATE
        -Wall -Wextra -Wpedantic -Werror)
      add_test(NAME mirage_glm53_shared_overlap_runtime_test
        COMMAND mirage_glm53_shared_overlap_runtime_test)
      set_tests_properties(mirage_glm53_shared_overlap_runtime_test PROPERTIES
        TIMEOUT 20)

      add_executable(mirage_glm53_cluster_prefix3_sequence
        ../layer0_runtime/prefix3_main.cpp)
      target_compile_definitions(mirage_glm53_cluster_prefix3_sequence PRIVATE
        MIRAGE_PREFIX3_OWNER_DISPATCH=1 MIRAGE_PREFIX3_SEQUENCE=1
        MIRAGE_PREFIX3_TIMING=1)
      target_link_libraries(mirage_glm53_cluster_prefix3_sequence PRIVATE
        ${prefix3_links} mirage_glm53_cluster_store)
      target_compile_options(mirage_glm53_cluster_prefix3_sequence PRIVATE
        -Wall -Wextra -Wpedantic -Werror)

      add_executable(mirage_glm53_cluster_prefix3_shared_overlap
        ../layer0_runtime/prefix3_main.cpp)
      target_compile_definitions(mirage_glm53_cluster_prefix3_shared_overlap PRIVATE
        MIRAGE_PREFIX3_OWNER_DISPATCH=1 MIRAGE_PREFIX3_SEQUENCE=1
        MIRAGE_PREFIX3_TIMING=1 MIRAGE_PREFIX3_SHARED_OVERLAP=1)
      target_link_libraries(mirage_glm53_cluster_prefix3_shared_overlap PRIVATE
        ${prefix3_links} mirage_glm53_cluster_store
        mirage_glm53_shared_overlap_runtime)
      target_compile_options(mirage_glm53_cluster_prefix3_shared_overlap PRIVATE
        -Wall -Wextra -Wpedantic -Werror)
    endif()
  endif()
  if(TARGET mirage_glm_moe_dsa_full_target_native)
    # Same generation/capture/Plugin entry, only the admitted Store is replaced.
    get_target_property(full_target_links mirage_glm_moe_dsa_full_target_native LINK_LIBRARIES)
    add_executable(mirage_glm53_cluster_full_target ../full_target_runtime/native_main.cpp)
    target_include_directories(mirage_glm53_cluster_full_target PRIVATE ../../../src)
    target_compile_definitions(mirage_glm53_cluster_full_target PRIVATE MIRAGE_FULL_TARGET_OWNER_DISPATCH=1)
    target_link_libraries(mirage_glm53_cluster_full_target PRIVATE ${full_target_links} mirage_glm53_cluster_store)
    if(TARGET mirage_full_target_text_input)
      target_compile_definitions(mirage_glm53_cluster_full_target PRIVATE MIRAGE_FULL_TARGET_TEXT_FRONTEND=1)
    endif()
    target_compile_options(mirage_glm53_cluster_full_target PRIVATE -Wall -Wextra -Wpedantic -Werror)
    if(TARGET mirage_glm53_attention_output_tp_runtime)
      add_executable(mirage_glm53_cluster_full_target_attention_output_tp
        ../full_target_runtime/native_main.cpp)
      target_include_directories(
        mirage_glm53_cluster_full_target_attention_output_tp PRIVATE ../../../src)
      target_compile_definitions(
        mirage_glm53_cluster_full_target_attention_output_tp PRIVATE
        MIRAGE_FULL_TARGET_OWNER_DISPATCH=1
        MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP=1)
      target_link_libraries(
        mirage_glm53_cluster_full_target_attention_output_tp PRIVATE
        ${full_target_links} mirage_glm53_cluster_store
        mirage_glm53_attention_output_tp_runtime)
      if(TARGET mirage_full_target_text_input)
        target_compile_definitions(
          mirage_glm53_cluster_full_target_attention_output_tp PRIVATE
          MIRAGE_FULL_TARGET_TEXT_FRONTEND=1)
      endif()
      target_compile_options(
        mirage_glm53_cluster_full_target_attention_output_tp PRIVATE
        -Wall -Wextra -Wpedantic -Werror)
      if(TARGET mirage_glm53_lm_head_tp_runtime)
        add_executable(mirage_glm53_cluster_full_target_o_lm_tp
          ../full_target_runtime/native_main.cpp)
        target_include_directories(
          mirage_glm53_cluster_full_target_o_lm_tp PRIVATE ../../../src)
        target_compile_definitions(
          mirage_glm53_cluster_full_target_o_lm_tp PRIVATE
          MIRAGE_FULL_TARGET_OWNER_DISPATCH=1
          MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP=1
          MIRAGE_FULL_TARGET_LM_HEAD_TP=1)
        target_link_libraries(
          mirage_glm53_cluster_full_target_o_lm_tp PRIVATE
          ${full_target_links} mirage_glm53_cluster_store
          mirage_glm53_attention_output_tp_runtime
          mirage_glm53_lm_head_tp_runtime)
        if(TARGET mirage_full_target_text_input)
          target_compile_definitions(
            mirage_glm53_cluster_full_target_o_lm_tp PRIVATE
            MIRAGE_FULL_TARGET_TEXT_FRONTEND=1)
        endif()
        target_compile_options(
          mirage_glm53_cluster_full_target_o_lm_tp PRIVATE
          -Wall -Wextra -Wpedantic -Werror)
        if(MIRAGE_BUILD_GLM53_SHARED_TAIL)
          add_executable(mirage_glm53_cluster_full_target_o_lm_shared_tail
            ../full_target_runtime/native_main.cpp)
          target_include_directories(
            mirage_glm53_cluster_full_target_o_lm_shared_tail PRIVATE
            ../../../src)
          target_compile_definitions(
            mirage_glm53_cluster_full_target_o_lm_shared_tail PRIVATE
            MIRAGE_FULL_TARGET_OWNER_DISPATCH=1
            MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP=1
            MIRAGE_FULL_TARGET_LM_HEAD_TP=1
            MIRAGE_FULL_TARGET_SHARED_TAIL=1)
          target_link_libraries(
            mirage_glm53_cluster_full_target_o_lm_shared_tail PRIVATE
            ${full_target_links} mirage_glm53_cluster_store
            mirage_glm53_attention_output_tp_runtime
            mirage_glm53_lm_head_tp_runtime
            mirage_glm53_shared_tail_runtime)
          if(TARGET mirage_full_target_text_input)
            target_compile_definitions(
              mirage_glm53_cluster_full_target_o_lm_shared_tail PRIVATE
              MIRAGE_FULL_TARGET_TEXT_FRONTEND=1)
          endif()
          target_compile_options(
            mirage_glm53_cluster_full_target_o_lm_shared_tail PRIVATE
            -Wall -Wextra -Wpedantic -Werror)
        endif()
        if(MIRAGE_BUILD_GLM53_REMOTE_SHARED)
          add_executable(mirage_glm53_cluster_full_target_o_lm_remote_shared
            ../full_target_runtime/native_main.cpp)
          target_include_directories(
            mirage_glm53_cluster_full_target_o_lm_remote_shared PRIVATE
            ../../../src)
          target_compile_definitions(
            mirage_glm53_cluster_full_target_o_lm_remote_shared PRIVATE
            MIRAGE_FULL_TARGET_OWNER_DISPATCH=1
            MIRAGE_FULL_TARGET_ATTENTION_OUTPUT_TP=1
            MIRAGE_FULL_TARGET_LM_HEAD_TP=1
            MIRAGE_FULL_TARGET_REMOTE_SHARED=1)
          target_link_libraries(
            mirage_glm53_cluster_full_target_o_lm_remote_shared PRIVATE
            ${full_target_links} mirage_glm53_cluster_store
            mirage_glm53_attention_output_tp_runtime
            mirage_glm53_lm_head_tp_runtime
            mirage_glm53_remote_shared_runtime)
          if(TARGET mirage_full_target_text_input)
            target_compile_definitions(
              mirage_glm53_cluster_full_target_o_lm_remote_shared PRIVATE
              MIRAGE_FULL_TARGET_TEXT_FRONTEND=1)
          endif()
          target_compile_options(
            mirage_glm53_cluster_full_target_o_lm_remote_shared PRIVATE
            -Wall -Wextra -Wpedantic -Werror)
        endif()
      endif()
    endif()
  endif()
endif()
