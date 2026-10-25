# The V4.1 layer-major prefill bindings (V8): the driver's ports bound to V5
# (attention), V6 (FFN), V9 (Engram rows and M-row Engram), V4 (Indexer), V7
# (Expert store), V11 (checkpoint layout) and the rank-local Plan, for the
# server's --serve-session (PrefillSession) and --prefill-gate. Included by
# experiments/deepseek_v41/layer0_ffn/CMakeLists.txt right after
# mirage_deepseek_v41_serve (so CMAKE_CURRENT_SOURCE_DIR is that directory:
# sources are relative to this file).
foreach(required mirage_deepseek_v41_serve mirage_deepseek_v41_prefill_driver
                 mirage_tp2_serving
                 mirage_deepseek_v41_prefill_attention mirage_deepseek_v41_prefill_ffn
                 mirage_deepseek_v41_prefill_engram mirage_deepseek_v41_engram_rows
                 mirage_deepseek_v41_long_context)
  if(NOT TARGET ${required})
    message(FATAL_ERROR "The V4.1 prefill bindings need ${required}")
  endif()
endforeach()

add_library(mirage_deepseek_v41_prefill_bindings STATIC
  ${CMAKE_CURRENT_LIST_DIR}/prefill_bindings.cpp
  ${CMAKE_CURRENT_LIST_DIR}/span_head.cpp
  ${CMAKE_CURRENT_LIST_DIR}/prefill_bindings_kernels.cu
  ${CMAKE_CURRENT_LIST_DIR}/span_router_kernels.cu)
target_compile_features(mirage_deepseek_v41_prefill_bindings PUBLIC cxx_std_20)
target_include_directories(mirage_deepseek_v41_prefill_bindings PUBLIC ${CMAKE_CURRENT_LIST_DIR})
target_link_libraries(mirage_deepseek_v41_prefill_bindings
  PUBLIC mirage_deepseek_v41_prefill_driver
  PRIVATE mirage_deepseek_v41_target_manifest
  PRIVATE mirage_deepseek_v41_prefill_attention mirage_deepseek_v41_prefill_ffn
          mirage_deepseek_v41_prefill_engram mirage_deepseek_v41_engram_rows
          mirage_deepseek_v41_long_context mirage_deepseek_v41_ffn_plugin mirage_model_runtime_candidate
          mirage_package_runtime mirage_tp2_serving
          nlohmann_json::nlohmann_json CUDA::cuda_driver CUDA::cudart CUDA::cublas)
target_compile_options(mirage_deepseek_v41_prefill_bindings PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Werror>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)
target_link_libraries(mirage_deepseek_v41_serve PRIVATE mirage_deepseek_v41_prefill_bindings)

# P1: the bindings' CUDA helpers against their references (GPU).
add_executable(mirage_deepseek_v41_prefill_bindings_kernels_test
  ${CMAKE_CURRENT_LIST_DIR}/tests/prefill_bindings_kernels_test.cu
  ${CMAKE_CURRENT_LIST_DIR}/prefill_bindings_kernels.cu
  ${CMAKE_CURRENT_LIST_DIR}/span_router_kernels.cu)
target_compile_features(mirage_deepseek_v41_prefill_bindings_kernels_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_prefill_bindings_kernels_test PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/../../../modules/tp2_serving)
# V3: the span Router twin against mirage_v41_prefill_router_rows (V6).
target_link_libraries(mirage_deepseek_v41_prefill_bindings_kernels_test PRIVATE
  mirage_deepseek_v41_prefill_ffn CUDA::cudart)
target_compile_options(mirage_deepseek_v41_prefill_bindings_kernels_test PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)
