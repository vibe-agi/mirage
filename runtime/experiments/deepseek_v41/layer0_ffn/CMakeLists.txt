cmake_minimum_required(VERSION 3.24)

if(NOT TARGET mirage_deepseek_v41_ffn_plugin OR
   NOT TARGET mirage_model_runtime_candidate OR
   NOT TARGET mirage_cuda_execution_platform)
  message(FATAL_ERROR "DeepSeek layer0 FFN requires its native Plugin and integrated Runtime")
endif()

if(NOT TARGET mirage_full_target_token_driver)
  add_library(mirage_full_target_token_driver STATIC
    ../../glm_moe_dsa/full_target_runtime/generation.cpp)
  target_compile_features(mirage_full_target_token_driver PUBLIC cxx_std_20)
  target_include_directories(mirage_full_target_token_driver PUBLIC
    ../../glm_moe_dsa/full_target_runtime)
  target_link_libraries(mirage_full_target_token_driver PUBLIC
    mirage_model_runtime_candidate)
  target_compile_options(mirage_full_target_token_driver PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
endif()
if(NOT TARGET mirage_full_target_generation_test)
  add_executable(mirage_full_target_generation_test
    ../../glm_moe_dsa/full_target_runtime/generation_test.cpp)
  target_link_libraries(mirage_full_target_generation_test PRIVATE
    mirage_full_target_token_driver)
  target_compile_options(mirage_full_target_generation_test PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME mirage_full_target_generation_test
    COMMAND mirage_full_target_generation_test)
  set_tests_properties(mirage_full_target_generation_test PROPERTIES TIMEOUT 30)
endif()

add_executable(mirage_deepseek_v41_layer0_ffn native_main.cpp)
target_compile_features(mirage_deepseek_v41_layer0_ffn PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_layer0_ffn PRIVATE
  ../../../modules/model_runtime ../../../modules/model_runtime/cuda ../../../src)
target_link_libraries(mirage_deepseek_v41_layer0_ffn PRIVATE
  mirage_deepseek_v41_ffn_plugin mirage_model_runtime_candidate
  mirage_cuda_execution_platform mirage_cuda_runtime_api
  mirage_package_runtime CUDA::cuda_driver)
target_compile_options(mirage_deepseek_v41_layer0_ffn PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

add_library(mirage_deepseek_v41_route_wire STATIC ../dual_node/route_wire.cpp)
target_link_libraries(mirage_deepseek_v41_route_wire PUBLIC mirage_expert_transport)
target_compile_options(mirage_deepseek_v41_route_wire PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_executable(mirage_deepseek_v41_route_wire_test ../dual_node/route_wire_test.cpp)
target_link_libraries(mirage_deepseek_v41_route_wire_test PRIVATE
  mirage_deepseek_v41_route_wire)
target_compile_features(mirage_deepseek_v41_route_wire_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_route_wire_test PRIVATE
  ../../../modules/expert_transport)
target_compile_options(mirage_deepseek_v41_route_wire_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_route_wire_test
  COMMAND mirage_deepseek_v41_route_wire_test)
set_tests_properties(mirage_deepseek_v41_route_wire_test PROPERTIES TIMEOUT 30)

add_library(mirage_deepseek_v41_owner_executor STATIC
  ../dual_node/owner_executor.cpp ../dual_node/expert_binding.cpp
  ../dual_node/target_contract.cpp)
target_link_libraries(mirage_deepseek_v41_owner_executor PUBLIC
  mirage_deepseek_v41_route_wire mirage_package_runtime
  PRIVATE mirage_deepseek_v41_ffn_plugin CUDA::cuda_driver)
target_compile_options(mirage_deepseek_v41_owner_executor PRIVATE
  -Wall -Wextra -Wpedantic -Werror -Wconversion -Wsign-conversion)
add_executable(mirage_deepseek_v41_target_contract_test
  ../dual_node/target_contract_test.cpp)
target_include_directories(mirage_deepseek_v41_target_contract_test PRIVATE
  ../../../backends/deepseek_v41_ffn/include
  ../../../modules/model_runtime)
target_link_libraries(mirage_deepseek_v41_target_contract_test PRIVATE
  mirage_deepseek_v41_owner_executor)
target_compile_options(mirage_deepseek_v41_target_contract_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
add_test(NAME mirage_deepseek_v41_target_contract_test
  COMMAND mirage_deepseek_v41_target_contract_test)

add_executable(mirage_deepseek_v41_owner_executor_harness
  ../dual_node/owner_executor_harness.cpp)
target_link_libraries(mirage_deepseek_v41_owner_executor_harness PRIVATE
  mirage_deepseek_v41_owner_executor mirage_deepseek_v41_ffn_plugin
  mirage_package_runtime CUDA::cuda_driver)
target_compile_options(mirage_deepseek_v41_owner_executor_harness PRIVATE
  -Wall -Wextra -Wpedantic -Werror -Wconversion -Wsign-conversion)

add_library(mirage_deepseek_v41_cluster_store STATIC
  ../dual_node/cluster_store.cpp)
target_include_directories(mirage_deepseek_v41_cluster_store PRIVATE ../../../src)
target_link_libraries(mirage_deepseek_v41_cluster_store PUBLIC
  mirage_model_runtime_candidate
  PRIVATE mirage_deepseek_v41_owner_executor mirage_deepseek_v41_ffn_plugin
  mirage_sha256 CUDA::cuda_driver nlohmann_json::nlohmann_json)
target_compile_options(mirage_deepseek_v41_cluster_store PRIVATE
  -Wall -Wextra -Wpedantic -Werror -Wconversion -Wsign-conversion)

add_executable(mirage_deepseek_v41_owner_worker
  ../dual_node/owner_worker_main.cpp)
target_link_libraries(mirage_deepseek_v41_owner_worker PRIVATE
  mirage_deepseek_v41_cluster_store)
target_compile_options(mirage_deepseek_v41_owner_worker PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

# Real lifecycle and authenticated framing; only Owner/Driver/connect are fake.
# Numerical acceptance stays in the native OwnerExecutor and full-model gates.
add_executable(mirage_deepseek_v41_cluster_store_lifecycle_test
  ../dual_node/cluster_store_lifecycle_test.cpp)
target_include_directories(mirage_deepseek_v41_cluster_store_lifecycle_test BEFORE PRIVATE
  ../../../backends/deepgemm_aot/tests/fakes ../../../src
  ../../../backends/deepseek_v41_ffn/include)
target_link_libraries(mirage_deepseek_v41_cluster_store_lifecycle_test PRIVATE
  mirage_deepseek_v41_cluster_store mirage_model_runtime_candidate
  mirage_deepseek_v41_route_wire
  mirage_sha256 nlohmann_json::nlohmann_json Threads::Threads)
target_compile_options(mirage_deepseek_v41_cluster_store_lifecycle_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_cluster_store_lifecycle_test
  COMMAND mirage_deepseek_v41_cluster_store_lifecycle_test)
set_tests_properties(mirage_deepseek_v41_cluster_store_lifecycle_test PROPERTIES TIMEOUT 30)

add_executable(mirage_deepseek_v41_owner_subset_harness
  ../dual_node/owner_subset_harness.cpp)
target_compile_features(mirage_deepseek_v41_owner_subset_harness PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_owner_subset_harness PRIVATE
  ../../../modules/model_runtime ../../../modules/model_runtime/cuda ../../../src)
target_link_libraries(mirage_deepseek_v41_owner_subset_harness PRIVATE
  mirage_deepseek_v41_ffn_plugin mirage_model_runtime_candidate
  mirage_cuda_execution_platform mirage_cuda_runtime_api
  mirage_package_runtime CUDA::cuda_driver)
target_compile_options(mirage_deepseek_v41_owner_subset_harness PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

add_executable(mirage_deepseek_v41_layer2_full ../layer2_full/native_main.cpp)
target_compile_features(mirage_deepseek_v41_layer2_full PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_layer2_full PRIVATE
  ../../../modules/model_runtime ../../../modules/model_runtime/cuda ../../../src)
target_link_libraries(mirage_deepseek_v41_layer2_full PRIVATE
  mirage_deepseek_v41_ffn_plugin mirage_model_runtime_candidate
  mirage_cuda_execution_platform mirage_cuda_runtime_api
  mirage_package_runtime CUDA::cuda_driver nlohmann_json::nlohmann_json)
target_compile_options(mirage_deepseek_v41_layer2_full PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

add_executable(mirage_deepseek_v41_layer3_reuse ../layer2_full/native_main.cpp)
target_compile_features(mirage_deepseek_v41_layer3_reuse PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_layer3_reuse PRIVATE
  ../../../modules/model_runtime ../../../modules/model_runtime/cuda ../../../src)
target_link_libraries(mirage_deepseek_v41_layer3_reuse PRIVATE
  mirage_deepseek_v41_ffn_plugin mirage_model_runtime_candidate
  mirage_cuda_execution_platform mirage_cuda_runtime_api
  mirage_package_runtime CUDA::cuda_driver nlohmann_json::nlohmann_json)
target_compile_options(mirage_deepseek_v41_layer3_reuse PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

add_executable(mirage_deepseek_v41_layer24_reindex ../layer2_full/native_main.cpp)
target_compile_features(mirage_deepseek_v41_layer24_reindex PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_layer24_reindex PRIVATE
  ../../../modules/model_runtime ../../../modules/model_runtime/cuda ../../../src)
target_link_libraries(mirage_deepseek_v41_layer24_reindex PRIVATE
  mirage_deepseek_v41_ffn_plugin mirage_model_runtime_candidate
  mirage_cuda_execution_platform mirage_cuda_runtime_api
  mirage_package_runtime CUDA::cuda_driver nlohmann_json::nlohmann_json)
target_compile_options(mirage_deepseek_v41_layer24_reindex PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

add_executable(mirage_deepseek_v41_layer24_indexer
  ../layer24_reindex/indexer_main.cu)
target_link_libraries(mirage_deepseek_v41_layer24_indexer PRIVATE
  CUDA::cuda_driver CUDA::cublas CUDA::cudart)
target_compile_options(mirage_deepseek_v41_layer24_indexer PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)

# TP2/EP2 server (design D1): one rank-local Package per process, NCCL
# collectives (or the single-GPU loopback emulation), --generate for gates,
# --serve-session for the protocol-v2 service (V8's layer-major prefill, the
# M7 sampler) and --prefill-gate. Needs NCCL (MIRAGE_V4_NCCL_ROOT).
if(MIRAGE_V4_NCCL_ROOT)
  set(v41_nccl_header "${MIRAGE_V4_NCCL_ROOT}/include/nccl.h")
  set(v41_nccl_library "${MIRAGE_V4_NCCL_ROOT}/lib/libnccl.so.2")
  if(NOT EXISTS "${v41_nccl_header}" OR NOT EXISTS "${v41_nccl_library}")
    message(FATAL_ERROR "V4.1 NCCL root is incomplete")
  endif()
  add_executable(mirage_deepseek_v41_serve ../serve/v41_serve.cpp ../serve/joint_decode_gate.cpp)
  target_compile_features(mirage_deepseek_v41_serve PRIVATE cxx_std_20)
  target_include_directories(mirage_deepseek_v41_serve PRIVATE
    ../../../modules/model_runtime ../../../modules/model_runtime/cuda ../../../src
    ../../deepseek_v4)
  target_include_directories(mirage_deepseek_v41_serve SYSTEM PRIVATE
    "${MIRAGE_V4_NCCL_ROOT}/include")
  target_link_libraries(mirage_deepseek_v41_serve PRIVATE
    mirage_deepseek_v41_target_manifest mirage_deepseek_v41_dspark_drafter
    mirage_deepseek_v41_ffn_plugin mirage_deepseek_v41_engram_rows mirage_model_runtime_candidate
    mirage_tp2_serving mirage_full_target_token_driver mirage_cuda_execution_platform
    mirage_cuda_runtime_api mirage_package_runtime mirage_sha256 mirage_token_sampler
    CUDA::cuda_driver CUDA::cudart nlohmann_json::nlohmann_json "${v41_nccl_library}")
  # SpmdCollective's R4 fold kernels and staging at world > 2 (tp2_serving);
  # the stream-ordered collective's device side (S4, MIRAGE_V41_COLLECTIVE=stream).
  target_link_libraries(mirage_deepseek_v41_serve PRIVATE mirage_tp2_r4_cuda mirage_tp2_stream_cuda)
  # The RDMA decode gather (MIRAGE_BUILD_RDMA_GATHER=ON; MIRAGE_V41_RDMA_GATHER=1
  # at run time) and its four-host probe against NCCL (ring/rdma_gather_probe.cu).
  if(TARGET mirage_tp2_rdma_gather)
    target_link_libraries(mirage_deepseek_v41_serve PRIVATE mirage_tp2_rdma_gather)
    add_executable(mirage_tp4_rdma_gather_probe ../ring/rdma_gather_probe.cu)
    target_compile_features(mirage_tp4_rdma_gather_probe PRIVATE cxx_std_20)
    target_include_directories(mirage_tp4_rdma_gather_probe SYSTEM PRIVATE "${MIRAGE_V4_NCCL_ROOT}/include")
    target_link_libraries(mirage_tp4_rdma_gather_probe PRIVATE
      mirage_tp2_serving mirage_tp2_r4_cuda mirage_tp2_rdma_gather CUDA::cudart "${v41_nccl_library}")
    target_compile_options(mirage_tp4_rdma_gather_probe PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)
  endif()
  # TP4 autoresearch: GPU-time split of the device-routed colsplit4 layer.
  add_executable(mirage_deepseek_v41_colsplit4_bench ../tp4/probes/colsplit4_bench.cu)
  target_compile_features(mirage_deepseek_v41_colsplit4_bench PRIVATE cxx_std_20)
  target_include_directories(mirage_deepseek_v41_colsplit4_bench PRIVATE
    ../../../backends/deepseek_v41_ffn/cuda ../../../backends/deepseek_v41_ffn/include ../../../include)
  target_link_libraries(mirage_deepseek_v41_colsplit4_bench PRIVATE mirage_deepseek_v41_ffn_plugin CUDA::cudart)
  target_compile_options(mirage_deepseek_v41_serve PRIVATE -Wall -Wextra -Wpedantic -Werror)
  # V8's layer-major prefill bindings (serve/prefill_bindings.cmake).
  include(../serve/prefill_bindings.cmake)
  # One activation-provider TU per executable. Only this variant excludes main.
  add_library(mirage_deepseek_v41_pipeline_activation_provider OBJECT ../serve/v41_serve.cpp)
  target_compile_definitions(mirage_deepseek_v41_pipeline_activation_provider PRIVATE MIRAGE_V41_PIPELINE_LIBRARY=1)
  target_compile_features(mirage_deepseek_v41_pipeline_activation_provider PRIVATE cxx_std_20)
  target_include_directories(mirage_deepseek_v41_pipeline_activation_provider PRIVATE
    ../../../modules/model_runtime ../../../modules/model_runtime/cuda ../../../src ../../deepseek_v4)
  target_include_directories(mirage_deepseek_v41_pipeline_activation_provider SYSTEM PRIVATE "${MIRAGE_V4_NCCL_ROOT}/include")
  get_target_property(v41_serve_dependencies mirage_deepseek_v41_serve LINK_LIBRARIES)
  target_link_libraries(mirage_deepseek_v41_pipeline_activation_provider PUBLIC ${v41_serve_dependencies})
  target_compile_options(mirage_deepseek_v41_pipeline_activation_provider PRIVATE -Wall -Wextra -Wpedantic -Werror
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wno-unused-function>)
  add_library(mirage_deepseek_v41_pipeline_activation STATIC ../serve/joint_decode_gate.cpp)
  target_link_libraries(mirage_deepseek_v41_pipeline_activation PUBLIC mirage_deepseek_v41_pipeline_activation_provider)
  target_compile_options(mirage_deepseek_v41_pipeline_activation PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_library(mirage_deepseek_v41_pipeline_session STATIC ../serve/pipeline_session.cpp)
  target_include_directories(mirage_deepseek_v41_pipeline_session PRIVATE ../../deepseek_v4)
  target_link_libraries(mirage_deepseek_v41_pipeline_session PUBLIC mirage_deepseek_v41_pipeline_serving
    mirage_deepseek_v41_pipeline_activation mirage_deepseek_v41_prefill_bindings CUDA::cuda_driver)
  target_compile_options(mirage_deepseek_v41_pipeline_session PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(mirage_deepseek_v41_serve PRIVATE mirage_deepseek_v41_pipeline_session)
  if(MIRAGE_BUILD_RDMA_PEER)
    foreach(target IN ITEMS mirage_deepseek_v41_serve mirage_deepseek_v41_pipeline_activation_provider)
      target_compile_definitions(${target} PRIVATE MIRAGE_V41_PIPELINE_RDMA=1)
      target_link_libraries(${target} PRIVATE mirage_expert_rdma)
    endforeach()
  endif()
  add_executable(mirage_deepseek_v41_pipeline_gate ../serve/pipeline_gate.cpp)
  target_link_libraries(mirage_deepseek_v41_pipeline_gate PRIVATE mirage_deepseek_v41_pipeline_session)
  target_compile_options(mirage_deepseek_v41_pipeline_gate PRIVATE -Wall -Wextra -Wpedantic -Werror)

  add_executable(mirage_deepseek_v41_joint_head_guard_test
    ../serve/tests/joint_head_guard_test.cu ../serve/prefill_bindings_kernels.cu)
  target_link_libraries(mirage_deepseek_v41_joint_head_guard_test PRIVATE CUDA::cudart)
  add_test(NAME mirage_deepseek_v41_joint_head_guard_test COMMAND mirage_deepseek_v41_joint_head_guard_test)
endif()

add_executable(mirage_deepseek_v41_full_target
  ../full_target_build/native_main.cpp)
target_compile_features(mirage_deepseek_v41_full_target PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_full_target PRIVATE
  ../../../modules/model_runtime ../../../modules/model_runtime/cuda ../../../src)
target_link_libraries(mirage_deepseek_v41_full_target PRIVATE
  mirage_deepseek_v41_ffn_plugin mirage_model_runtime_candidate
  mirage_deepseek_v41_cluster_store
  mirage_full_target_token_driver
  mirage_cuda_execution_platform mirage_cuda_runtime_api
  mirage_package_runtime CUDA::cuda_driver nlohmann_json::nlohmann_json)
target_compile_options(mirage_deepseek_v41_full_target PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
