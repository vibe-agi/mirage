cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "121-real")
endif()

project(mirage_runtime LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(OpenSSL 3.0...<4 REQUIRED COMPONENTS Crypto)
find_package(Threads REQUIRED)

# Some CUDA container images install the header-only NVTX package beside the
# pip-distributed CUDA components instead of under CUDAToolkit_INCLUDE_DIRS.
# The online Runtime still has no Python dependency; this is only an explicit
# build-time include root for that native header package.
set(MIRAGE_NVTX3_INCLUDE_DIR "" CACHE PATH
    "Optional include root containing nvtx3/nvToolsExt.h")
if(MIRAGE_NVTX3_INCLUDE_DIR AND
   NOT EXISTS "${MIRAGE_NVTX3_INCLUDE_DIR}/nvtx3/nvToolsExt.h")
  message(FATAL_ERROR
          "MIRAGE_NVTX3_INCLUDE_DIR does not contain nvtx3/nvToolsExt.h")
endif()

include(FetchContent)
find_package(nlohmann_json 3.12.0 QUIET)
if(NOT nlohmann_json_FOUND)
  set(JSON_BuildTests OFF CACHE INTERNAL "")
  FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH
      SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(nlohmann_json)
endif()

add_library(mirage_sha256 STATIC src/sha256.cpp)
target_link_libraries(mirage_sha256 PUBLIC OpenSSL::Crypto)
target_include_directories(mirage_sha256 PRIVATE src)
target_compile_options(mirage_sha256 PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_library(mirage_arena STATIC src/arena.cpp)
target_include_directories(mirage_arena PUBLIC include)
target_compile_options(mirage_arena PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_library(mirage_kernel_registry STATIC src/kernel_plugin.cpp)
target_include_directories(mirage_kernel_registry PUBLIC include)
target_compile_options(
  mirage_kernel_registry PRIVATE -Wall -Wextra -Wpedantic -Werror
)

# Expert store v2 (CPU only): LRU cache + streaming ring, one I/O thread,
# io-uring-direct / direct-pread engines. Host-testable without CUDA.
add_library(
  mirage_expert_store STATIC
  src/expert_store.cpp
  src/io_engine.cpp
  src/direct_pread_engine.cpp
  src/io_uring_direct_engine.cpp
)
target_include_directories(mirage_expert_store PUBLIC include PRIVATE src)
target_link_libraries(
  mirage_expert_store
  PUBLIC mirage_arena
  PRIVATE mirage_sha256 Threads::Threads
)
target_compile_options(
  mirage_expert_store PRIVATE -Wall -Wextra -Wpedantic -Werror
)

add_library(
  mirage_package_runtime STATIC
  src/package_catalog.cpp
  src/package_runtime.cpp
)
target_include_directories(mirage_package_runtime PUBLIC include PRIVATE src)
if(MIRAGE_NVTX3_INCLUDE_DIR)
  target_include_directories(
    mirage_package_runtime SYSTEM PRIVATE "${MIRAGE_NVTX3_INCLUDE_DIR}")
endif()
target_link_libraries(
  mirage_package_runtime
  PUBLIC mirage_kernel_registry mirage_expert_store
  PRIVATE mirage_arena mirage_sha256 nlohmann_json::nlohmann_json CUDA::cudart
          CUDA::nvtx3
)
target_compile_options(
  mirage_package_runtime PRIVATE -Wall -Wextra -Wpedantic -Werror
)

enable_testing()
add_executable(mirage_arena_test tests/arena_test.cpp)
target_link_libraries(mirage_arena_test PRIVATE mirage_arena)
add_test(NAME mirage_arena_test COMMAND mirage_arena_test)

# CPU-only store acceptance (LRU, ring, scan resistance, prefetch, prewarm,
# no allocation after activation). io_uring cases run where it is permitted.
add_executable(mirage_expert_store_test tests/expert_store_test.cpp)
target_include_directories(mirage_expert_store_test PRIVATE src)
target_link_libraries(mirage_expert_store_test PRIVATE mirage_expert_store Threads::Threads)
target_compile_options(mirage_expert_store_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_expert_store_test COMMAND mirage_expert_store_test)
set_tests_properties(mirage_expert_store_test PROPERTIES TIMEOUT 120)

add_executable(mirage_kernel_plugin_test tests/kernel_plugin_test.cpp)
target_link_libraries(mirage_kernel_plugin_test PRIVATE mirage_kernel_registry)
add_test(NAME mirage_kernel_plugin_test COMMAND mirage_kernel_plugin_test)

add_executable(mirage_sha256_test tests/sha256_test.cpp)
target_include_directories(mirage_sha256_test PRIVATE src)
target_link_libraries(mirage_sha256_test PRIVATE mirage_sha256)
add_test(NAME mirage_sha256_test COMMAND mirage_sha256_test)

add_executable(mirage_strict_json_test tests/strict_json_test.cpp)
target_include_directories(mirage_strict_json_test PRIVATE src)
target_link_libraries(mirage_strict_json_test PRIVATE nlohmann_json::nlohmann_json)
target_compile_options(mirage_strict_json_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_strict_json_test COMMAND mirage_strict_json_test)
set_tests_properties(mirage_strict_json_test PROPERTIES TIMEOUT 30)

add_executable(mirage_package_activation_test tests/package_activation_test.cpp)
target_include_directories(mirage_package_activation_test PRIVATE src)
target_link_libraries(
  mirage_package_activation_test
  PRIVATE mirage_package_runtime mirage_sha256 nlohmann_json::nlohmann_json CUDA::cudart
)
add_test(NAME mirage_package_activation_test
         COMMAND mirage_package_activation_test)
set_tests_properties(mirage_package_activation_test PROPERTIES TIMEOUT 180)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_compile_definitions(mirage_package_activation_test PRIVATE MIRAGE_TEST_CUDA_COPY_WRAPPER=1)
  target_link_options(mirage_package_activation_test PRIVATE -Wl,--wrap=cudaMemcpy)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(mirage_io_uring_recovery_test tests/io_uring_recovery_test.cpp)
  target_include_directories(mirage_io_uring_recovery_test PRIVATE src)
  target_link_libraries(mirage_io_uring_recovery_test PRIVATE mirage_expert_store)
  target_compile_options(mirage_io_uring_recovery_test PRIVATE
                         -Wall -Wextra -Wpedantic -Werror)
  target_link_options(mirage_io_uring_recovery_test PRIVATE
                      -Wl,--wrap=syscall,--wrap=mmap,--wrap=munmap,--wrap=close)
  add_test(NAME mirage_io_uring_recovery_test COMMAND mirage_io_uring_recovery_test)
  set_tests_properties(mirage_io_uring_recovery_test PROPERTIES TIMEOUT 30)
endif()

# Generic Plan/session orchestration. The module remains host-testable in
# isolation, while this inclusion proves it composes with the real
# PackageRuntime and the shared Kernel Registry without duplicating either.
add_subdirectory(modules/model_runtime)
add_subdirectory(modules/expert_transport)
# Two-rank serving seams shared by the DeepSeek-V4-0731 harness and V4.1 server.
add_subdirectory(modules/tp2_serving)
# DeepSeek-V4.1 layer-major prefill planner and driver (host C++, module V8).
add_subdirectory(experiments/deepseek_v41/serve)

# Private decision gate only: one O projection split across two GB10 nodes.
# Keep it buildable without the full GLM/Expert stack; it consumes already
# frozen cubins by path and never enters ModelRuntime.
if(TARGET mirage_expert_rdma)
  add_executable(mirage_glm53_attention_output_tp_probe
    experiments/glm_moe_dsa/dual_node/attention_output_tp_probe.cpp
    experiments/glm_moe_dsa/dual_node/peer_connection.cpp)
  target_include_directories(mirage_glm53_attention_output_tp_probe PRIVATE
    modules/expert_transport experiments/glm_moe_dsa/dual_node)
  target_link_libraries(mirage_glm53_attention_output_tp_probe PRIVATE
    mirage_expert_rdma CUDA::cuda_driver)
  target_compile_options(mirage_glm53_attention_output_tp_probe PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
endif()

# Model-native backends remain opt-in: Generic ModelRuntime never selects a
# model, projection shape, or dtype.  Activation code binds a reviewed Plugin
# implementation explicitly, while this switch only makes that implementation
# available to the final native runtime image.
option(MIRAGE_BUILD_DEEPGEMM_AOT_ROUTED_BACKEND
       "Build the attested fixed-shape DeepGEMM routed Expert backend" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_BRIDGE
       "Build bounded official native FFN Bridge acceptance" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_NORM_BACKEND
       "Build the bounded native RMSNorm Resident Plugin" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_TOKEN_IO_BACKEND
       "Build the native embedding and greedy Resident Plugin" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_QKV_A_BACKEND
       "Build the measured native FP8 QKV-A Resident Plugin" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_Q_B_BACKEND
       "Build the measured native FP8 q_b Resident Plugin" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_KW_BACKEND
       "Build the measured native BF16 KW Resident Plugin" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_LATENT_BMM_BACKEND
       "Build the measured direct-Package latent BMM Resident Plugin" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_NORM_ROPE_BACKEND
       "Build the captured full/shared-indexer Norm/RoPE Resident Plugin" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_QUERY_ROPE_BACKEND
       "Build the captured full/shared-indexer Query/RoPE Resident Plugin" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_SPARSE_MLA_BACKEND
       "Build the measured native Sparse MLA Resident Plugin" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_ATTENTION_OUTPUT_BACKEND
       "Build the measured native FP8 attention output Resident Plugin" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_DENSE_FFN_BACKEND
       "Build the measured five-launch native FP8 dense FFN Resident Plugin" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_INDEXER_SELECT_BACKEND
       "Build the bounded native indexer selection Resident Plugin" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_LM_HEAD_BACKEND
       "Build the measured native BF16 LM-head Resident Plugin" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_FULL_TARGET
       "Build the full-Plan native token-generation entry with existing backends" OFF)
if(MIRAGE_BUILD_GLM_MOE_DSA_FULL_TARGET)
  # This is an explicit application selection, never model dispatch in Runtime.
  # Keep every selected backend's existing source/layout attestation gates.
  foreach(role NORM TOKEN_IO QKV_A Q_B KW LATENT_BMM NORM_ROPE QUERY_ROPE
               SPARSE_MLA ATTENTION_OUTPUT DENSE_FFN INDEXER_SELECT LM_HEAD)
    set(MIRAGE_BUILD_GLM_MOE_DSA_${role}_BACKEND ON)
  endforeach()
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_NORM_BACKEND)
  set(MIRAGE_GLM_MOE_DSA_NORM_ENABLE_CUDA ON)
  add_subdirectory(backends/glm_moe_dsa_resident/norm)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_TOKEN_IO_BACKEND)
  set(MIRAGE_GLM_MOE_DSA_TOKEN_IO_ENABLE_CUDA ON)
  add_subdirectory(backends/glm_moe_dsa_resident/token_io)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_QKV_A_BACKEND)
  set(MIRAGE_GLM_MOE_DSA_QKV_A_ENABLE_CUDA ON)
  add_subdirectory(backends/glm_moe_dsa_resident/qkv_a)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_Q_B_BACKEND)
  set(MIRAGE_GLM_MOE_DSA_Q_B_ENABLE_CUDA ON)
  add_subdirectory(backends/glm_moe_dsa_resident/q_b)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_KW_BACKEND)
  set(MIRAGE_GLM_MOE_DSA_KW_ENABLE_CUDA ON)
  add_subdirectory(backends/glm_moe_dsa_resident/kw)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_LATENT_BMM_BACKEND)
  set(MIRAGE_GLM_MOE_DSA_LATENT_BMM_ENABLE_CUDA ON)
  add_subdirectory(backends/glm_moe_dsa_resident/latent_bmm)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_NORM_ROPE_BACKEND)
  set(MIRAGE_GLM_MOE_DSA_NORM_ROPE_ENABLE_CUDA ON)
  add_subdirectory(backends/glm_moe_dsa_resident/norm_rope)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_QUERY_ROPE_BACKEND)
  set(MIRAGE_GLM_MOE_DSA_QUERY_ROPE_ENABLE_CUDA ON)
  add_subdirectory(backends/glm_moe_dsa_resident/query_rope)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_NORM_ROPE_BACKEND AND MIRAGE_BUILD_GLM_MOE_DSA_QUERY_ROPE_BACKEND)
  # A bounded operator/layout Oracle, not a ModelRuntime acceptance substitute.
  add_executable(mirage_glm_moe_dsa_shared_indexer_plugin_probe
                 experiments/glm_moe_dsa/shared_indexer_plugin_probe.cpp)
  target_compile_features(mirage_glm_moe_dsa_shared_indexer_plugin_probe PRIVATE cxx_std_20)
  target_link_libraries(mirage_glm_moe_dsa_shared_indexer_plugin_probe PRIVATE
                       mirage_glm_moe_dsa_norm_rope_plugin
                       mirage_glm_moe_dsa_query_rope_plugin CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_shared_indexer_plugin_probe PRIVATE
                         -Wall -Wextra -Wpedantic -Werror)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_SPARSE_MLA_BACKEND)
  set(MIRAGE_GLM_MOE_DSA_SPARSE_MLA_ENABLE_CUDA ON)
  add_subdirectory(backends/glm_moe_dsa_resident/sparse_mla)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_ATTENTION_OUTPUT_BACKEND)
  set(MIRAGE_GLM_MOE_DSA_ATTENTION_OUTPUT_ENABLE_CUDA ON)
  add_subdirectory(backends/glm_moe_dsa_resident/attention_output)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_DENSE_FFN_BACKEND)
  set(MIRAGE_GLM_MOE_DSA_DENSE_FFN_ENABLE_CUDA ON)
  add_subdirectory(backends/glm_moe_dsa_resident/dense_ffn)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_INDEXER_SELECT_BACKEND)
  set(MIRAGE_GLM_MOE_DSA_INDEXER_SELECT_ENABLE_CUDA ON)
  add_subdirectory(backends/glm_moe_dsa_resident/indexer_select)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_LM_HEAD_BACKEND)
  set(MIRAGE_GLM_MOE_DSA_LM_HEAD_ENABLE_CUDA ON)
  add_subdirectory(backends/glm_moe_dsa_resident/lm_head)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_BRIDGE OR MIRAGE_BUILD_GLM_MOE_DSA_FULL_TARGET)
  set(MIRAGE_DEEPGEMM_AOT_ROUTED_ENABLE_CUDA_DRIVER ON)
endif()
if(MIRAGE_BUILD_DEEPGEMM_AOT_ROUTED_BACKEND OR MIRAGE_BUILD_GLM_MOE_DSA_BRIDGE
   OR MIRAGE_BUILD_GLM_MOE_DSA_FULL_TARGET)
  add_subdirectory(backends/deepgemm_aot/routed)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_BRIDGE OR MIRAGE_BUILD_GLM_MOE_DSA_FULL_TARGET)
  # Both Plugins use the same projection implementation, not duplicate copies.
  add_library(mirage_deepgemm_aot_driver ALIAS
              mirage_deepgemm_aot_routed_projection_driver)
  set(MIRAGE_GLM_MOE_DSA_RESIDENT_ENABLE_CUDA ON)
  set(MIRAGE_GLM_MOE_DSA_SHARED_ENABLE_CUDA_DRIVER ON)
  add_subdirectory(backends/glm_moe_dsa_resident)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_BRIDGE)
  add_subdirectory(experiments/glm_moe_dsa/bridge_runtime)
endif()

option(MIRAGE_BUILD_GLM_MOE_DSA_LAYER0
       "Build the real-Package native prefix0 acceptance entry" OFF)
option(MIRAGE_BUILD_GLM_MOE_DSA_PREFIX3
       "Build the bounded real-Package prefix0..3 observation entry" OFF)
if(MIRAGE_BUILD_GLM_MOE_DSA_LAYER0 OR MIRAGE_BUILD_GLM_MOE_DSA_PREFIX3)
  if(NOT TARGET mirage_cuda_execution_platform)
    add_subdirectory(modules/model_runtime/cuda)
  endif()
  add_subdirectory(experiments/glm_moe_dsa/layer0_runtime)
endif()
if(MIRAGE_BUILD_GLM_MOE_DSA_FULL_TARGET)
  if(NOT TARGET mirage_cuda_execution_platform)
    add_subdirectory(modules/model_runtime/cuda)
  endif()
  set(MIRAGE_FULL_TARGET_BUILD_NATIVE ON)
  add_subdirectory(experiments/glm_moe_dsa/full_target_runtime)
endif()

if(TARGET mirage_deepgemm_aot_routed_driver)
  add_subdirectory(experiments/glm_moe_dsa/dual_node)
endif()

option(MIRAGE_BUILD_QWEN3_RESIDENT_CONTROL
       "Build the complete resident Qwen control through the existing Runtime" OFF)
if(MIRAGE_BUILD_QWEN3_RESIDENT_CONTROL)
  set(MIRAGE_QWEN3_MOE_BASIC_ENABLE_CUDA ON)
  set(MIRAGE_QWEN3_LINEAR_ENABLE_CUDA ON)
  set(MIRAGE_QWEN3_MOE_QK_ROPE_ENABLE_CUDA ON)
  set(MIRAGE_QWEN3_ROUTED_ENABLE_CUDA ON)
  foreach(role basic linear gqa qk_rope routed)
    add_subdirectory(backends/qwen3_moe_resident/${role})
  endforeach()
  add_subdirectory(experiments/qwen3_moe/resident_control)
endif()

option(MIRAGE_BUILD_DEEPSEEK_V41_LAYER0_FFN
       "Build the bounded official DeepSeek-V4.1 layer0 FFN acceptance" OFF)
option(MIRAGE_BUILD_DEEPSEEK_V4_ROUTED
       "Build the bounded official DeepSeek-V4 routed owner Plugin" OFF)
if(MIRAGE_BUILD_DEEPSEEK_V41_LAYER0_FFN OR MIRAGE_BUILD_DEEPSEEK_V4_ROUTED)
  # Token sampler (M7/M7b: temperature / top-k / top-p, exact definition in
  # backends/deepseek_v4_ffn/include/mirage/backends/deepseek_v4_ffn/sampler.hpp),
  # shared by the DeepSeek-V4-0731 Plugin and the V4.1 server (its harness side
  # is experiments/deepseek_v4/v4_sampler.hpp).
  add_library(mirage_token_sampler STATIC backends/deepseek_v4_ffn/src/sampler.cu)
  target_compile_features(mirage_token_sampler PUBLIC cxx_std_20)
  target_include_directories(mirage_token_sampler
    PUBLIC backends/deepseek_v4_ffn/include
    PRIVATE backends/deepseek_v4_ffn/src)
  target_link_libraries(mirage_token_sampler PUBLIC CUDA::cudart)
  target_compile_options(mirage_token_sampler PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
endif()
if(MIRAGE_BUILD_DEEPSEEK_V41_LAYER0_FFN)
  add_subdirectory(backends/deepseek_v41_ffn)
  if(NOT TARGET mirage_cuda_execution_platform)
    add_subdirectory(modules/model_runtime/cuda)
  endif()
  add_subdirectory(experiments/deepseek_v41/layer0_ffn)
endif()

if(MIRAGE_BUILD_DEEPSEEK_V4_ROUTED)
  add_subdirectory(backends/deepseek_v4_ffn)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(mirage_io_uring_capability_probe
                 tools/io_uring_capability_probe.cu)
  target_link_libraries(
    mirage_io_uring_capability_probe PRIVATE CUDA::cudart
  )
  target_compile_options(
    mirage_io_uring_capability_probe PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Werror>
  )
  set_target_properties(
    mirage_io_uring_capability_probe
    PROPERTIES CUDA_SEPARABLE_COMPILATION ON
  )
  # CPU-only: production pread/io_uring engines on a real pack, no CUDA context.
  add_executable(mirage_io_engine_probe tools/io_engine_probe.cpp)
  target_include_directories(mirage_io_engine_probe PRIVATE src)
  target_link_libraries(mirage_io_engine_probe PRIVATE mirage_expert_store)
  target_compile_options(mirage_io_engine_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
  # CPU-only: the Expert store on a real Execution Package (owner filter,
  # prewarm, streamed scan, decode batches; no CUDA context).
  add_executable(mirage_expert_store_probe tools/expert_store_probe.cpp)
  target_include_directories(mirage_expert_store_probe PRIVATE src)
  target_link_libraries(mirage_expert_store_probe PRIVATE mirage_package_runtime mirage_expert_store
                        mirage_sha256 nlohmann_json::nlohmann_json Threads::Threads)
  target_compile_options(mirage_expert_store_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

option(MIRAGE_BUILD_MODEL_EXPERIMENTS
       "Build model-adapter validation binaries" OFF)

if(MIRAGE_BUILD_MODEL_EXPERIMENTS)
  set(GLM5_EXPERIMENT_DIR experiments/glm5_next)

  add_executable(mirage_experiment_glm5_fp8_expert
                 ${GLM5_EXPERIMENT_DIR}/glm_fp8_expert_probe.cu)
  target_link_libraries(
    mirage_experiment_glm5_fp8_expert PRIVATE mirage_arena CUDA::cudart
  )
  set_target_properties(
    mirage_experiment_glm5_fp8_expert
    PROPERTIES CUDA_SEPARABLE_COMPILATION ON
  )

  add_executable(mirage_experiment_glm5_router
                 ${GLM5_EXPERIMENT_DIR}/glm_router_probe.cu)
  target_link_libraries(mirage_experiment_glm5_router PRIVATE CUDA::cudart)
  set_target_properties(
    mirage_experiment_glm5_router
    PROPERTIES CUDA_SEPARABLE_COMPILATION ON
  )

  add_executable(mirage_experiment_glm5_routed_layer
                 ${GLM5_EXPERIMENT_DIR}/glm_routed_layer_probe.cu)
  target_include_directories(
    mirage_experiment_glm5_routed_layer PRIVATE ${GLM5_EXPERIMENT_DIR}
  )
  target_link_libraries(
    mirage_experiment_glm5_routed_layer
    PRIVATE mirage_package_runtime mirage_kernel_registry CUDA::cudart
  )
  set_target_properties(
    mirage_experiment_glm5_routed_layer
    PROPERTIES CUDA_SEPARABLE_COMPILATION ON
  )

  add_executable(mirage_experiment_glm5_quant
                 ${GLM5_EXPERIMENT_DIR}/glm_quant_probe.cu)
  target_include_directories(
    mirage_experiment_glm5_quant
    PRIVATE ${GLM5_EXPERIMENT_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
  target_link_libraries(mirage_experiment_glm5_quant PRIVATE CUDA::cudart)
  set_target_properties(
    mirage_experiment_glm5_quant PROPERTIES CUDA_SEPARABLE_COMPILATION ON
  )

  add_executable(
    mirage_experiment_glm5_package_runtime_benchmark
    ${GLM5_EXPERIMENT_DIR}/glm_package_runtime_benchmark.cu
  )
  target_include_directories(
    mirage_experiment_glm5_package_runtime_benchmark
    PRIVATE ${GLM5_EXPERIMENT_DIR}
  )
  target_link_libraries(
    mirage_experiment_glm5_package_runtime_benchmark
    PRIVATE mirage_package_runtime mirage_kernel_registry CUDA::cudart
  )
  set_target_properties(
    mirage_experiment_glm5_package_runtime_benchmark
    PROPERTIES CUDA_SEPARABLE_COMPILATION ON
  )

  add_executable(mirage_glm5_next_plugin_test
                 ${GLM5_EXPERIMENT_DIR}/glm5_next_plugin_test.cu)
  target_include_directories(
    mirage_glm5_next_plugin_test PRIVATE ${GLM5_EXPERIMENT_DIR}
  )
  target_link_libraries(
    mirage_glm5_next_plugin_test PRIVATE mirage_kernel_registry CUDA::cudart
  )
  set_target_properties(
    mirage_glm5_next_plugin_test PROPERTIES CUDA_SEPARABLE_COMPILATION ON
  )
  add_test(NAME mirage_glm5_next_plugin_test
           COMMAND mirage_glm5_next_plugin_test)
endif()
