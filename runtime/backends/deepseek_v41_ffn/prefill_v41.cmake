# DeepSeek-V4.1 prefill attention side (module V5): M-row twins of the C1
# decode attention path of one TP rank (cuda/prefill_v41.hpp). Included from
# CMakeLists.txt after the Plugin target (it reuses the embedded cubin headers).
# The objects use the default CUDA flags (no fast math): the RoPE / pool / norm
# twins must round exactly as cuda/glue.cu (nvcc -O3) does.
add_library(mirage_deepseek_v41_prefill_attention STATIC
  cuda/prefill_attention_v41.cu
  cuda/prefill_compressor_v41.cu
  cuda/prefill_fp8_gemm_v41.cu
  # cuda/prefill_gemv_rows_v41.cu is built into mirage_deepseek_v41_ffn_plugin
  # (linked PUBLIC below), which the DSpark drafter's launches share.
  cuda/prefill_gemvx_v41.cu
  cuda/prefill_indexer_v41.cu
  cuda/prefill_mhc_v41.cu
  cuda/prefill_sparse_v41.cu
  cuda/prefill_wo_v41.cu
  ${generated_headers})
target_compile_features(mirage_deepseek_v41_prefill_attention PUBLIC cxx_std_20)
target_include_directories(mirage_deepseek_v41_prefill_attention
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/cuda"
  PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(mirage_deepseek_v41_prefill_attention PUBLIC
  mirage_deepseek_v41_ffn_plugin CUDA::cuda_driver CUDA::cudart)
target_compile_options(mirage_deepseek_v41_prefill_attention PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")

# M10-3: the x-staged wo_a rows copy == the decode's rows kernel and the
# single-token twin, bit for bit; --time compares their speed.
add_executable(mirage_deepseek_v41_prefill_wo_a_rows_test tests/v41_prefill_wo_a_rows_test.cu)
target_compile_features(mirage_deepseek_v41_prefill_wo_a_rows_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_prefill_wo_a_rows_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/cuda")
target_link_libraries(mirage_deepseek_v41_prefill_wo_a_rows_test PRIVATE
  mirage_deepseek_v41_prefill_attention mirage_deepseek_v41_ffn_plugin CUDA::cudart CUDA::cuda_driver)
target_compile_options(mirage_deepseek_v41_prefill_wo_a_rows_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v41_prefill_wo_a_rows_test COMMAND mirage_deepseek_v41_prefill_wo_a_rows_test)
set_tests_properties(mirage_deepseek_v41_prefill_wo_a_rows_test PROPERTIES LABELS "cuda;sm121" TIMEOUT 300)

# Zero-tolerance gates: every M-row kernel against the decode kernel it twins
# (per row), and the whole attention side (two emulated TP ranks, Indexer query
# split on) against M C1 decode steps (outputs + every state byte). --bench
# times the spans. The gates need module V4's Indexer functions (in the Plugin
# library: v41_long_context_sources).
if(DEFINED v41_long_context_sources)
  add_executable(mirage_deepseek_v41_prefill_attention_test tests/v41_prefill_attention_test.cu)
  add_dependencies(mirage_deepseek_v41_prefill_attention_test mirage_deepseek_v41_ffn_plugin)
  target_compile_features(mirage_deepseek_v41_prefill_attention_test PRIVATE cxx_std_20)
  target_compile_definitions(mirage_deepseek_v41_prefill_attention_test PRIVATE
    MIRAGE_V41_PREFILL_WITH_V4_INDEXER)
  target_include_directories(mirage_deepseek_v41_prefill_attention_test PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/cuda")
  target_link_libraries(mirage_deepseek_v41_prefill_attention_test PRIVATE
    mirage_deepseek_v41_prefill_attention mirage_deepseek_v41_ffn_plugin CUDA::cublas CUDA::cudart
    CUDA::cuda_driver)
  target_compile_options(mirage_deepseek_v41_prefill_attention_test PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
  add_test(NAME mirage_deepseek_v41_prefill_attention_test
    COMMAND mirage_deepseek_v41_prefill_attention_test --quick)
  set_tests_properties(mirage_deepseek_v41_prefill_attention_test PROPERTIES
    LABELS "cuda;sm121" TIMEOUT 900)
endif()
