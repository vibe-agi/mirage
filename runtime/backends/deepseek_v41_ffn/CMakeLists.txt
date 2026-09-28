cmake_minimum_required(VERSION 3.24)

if(NOT TARGET CUDA::cuda_driver OR NOT TARGET CUDA::cublas)
  find_package(CUDAToolkit 13.0 REQUIRED)
endif()

set(evidence "${CMAKE_CURRENT_SOURCE_DIR}/../../../reports/deepseek-v41-flash-admission-20260919")
set(embed_script "${CMAKE_CURRENT_SOURCE_DIR}/../glm_moe_dsa_resident/cmake/embed_cubin.cmake")
set(generated_headers)

function(embed_admitted_cubin name input source digest)
  set(output "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_${name}.hpp")
  add_custom_command(
    OUTPUT "${output}"
    COMMAND ${CMAKE_COMMAND}
      -DINPUT=${input} -DOUTPUT=${output} -DSOURCE=${source}
      -DSYMBOL_PREFIX=${name}
      -DNAMESPACE=mirage::backends::deepseek_v41_ffn::embedded
      -DEXPECTED_SHA256=${digest} -P "${embed_script}"
    DEPENDS "${input}" "${source}" "${embed_script}"
    VERBATIM)
  set(generated_headers ${generated_headers} "${output}" PARENT_SCOPE)
endfunction()

set(fp4 "${evidence}/native-aot")
set(ffn "${evidence}/native-layer0-ffn")
set(full "${evidence}/native-layer0-full")
set(full2 "${evidence}/native-layer2-full")
set(reindex "${evidence}/native-layer24-reindex/aot")
set(engram "${evidence}/native-engram-gate")
set(engram_hash "${evidence}/native-engram-hash")
set(attention "${evidence}/native-csa2-mhc")
embed_admitted_cubin(quant_hidden "${fp4}/cubins/quant_hidden.cubin"
  "${fp4}/generated/quant_hidden.cu"
  0226f36a130d6994569282245a27b891b106754f39e63019a8d682654ceb10f7)
embed_admitted_cubin(gemm_up "${fp4}/cubins/gemm_up.cubin"
  "${fp4}/generated/gemm_up.cu"
  7c7d2e4bec02a47ba29d2ff0bc8d3f9e59e5259d5e6f69387ade8fbf8e079858)
embed_admitted_cubin(quant_swiglu "${fp4}/cubins/quant_swiglu.cubin"
  "${fp4}/generated/quant_swiglu.cu"
  e2a9f4a1a7721367cdac964092e625f0a3e64a04098f2eff3a53ea40d7f9a9de)
embed_admitted_cubin(gemm_down "${fp4}/cubins/gemm_down.cubin"
  "${fp4}/generated/gemm_down.cu"
  d4a8e2b263a76b934f6e343d9875cf259e5019815b9157462bfaca66314f9b85)
embed_admitted_cubin(shared_up "${ffn}/cubins/shared_up.cubin"
  "${ffn}/oracle/generated/shared_up.cu"
  613dc94612424bea44f6b2174be28ee54355c811bddab9febbad2846e656114b)
embed_admitted_cubin(shared_down "${ffn}/cubins/shared_down.cubin"
  "${ffn}/oracle/generated/shared_down.cu"
  61b612ad5abb7439596bf0dded153b1804d5156b477ea3bbeb2de44fa553fd01)
embed_admitted_cubin(quant_q_lora "${full}/cubins/quant_q_lora.cubin"
  "${full}/oracle/generated/quant_q_lora.cu"
  dc925e429682c6589132bf13db1ccbcdce0f5469a198d8a3b3a6f9ec523133bb)
embed_admitted_cubin(quant_o_lora "${full}/cubins/quant_o_lora.cubin"
  "${full}/oracle/generated/quant_o_lora.cu"
  6353ca2a65d59ab01e4e16fe27bc59cbb928ec1ea4f5d61f8338247c56597a5c)
embed_admitted_cubin(quant_kv_inplace "${full}/cubins/quant_kv_inplace.cubin"
  "${full}/oracle/generated/quant_kv_inplace.cu"
  35d94cfd7809167697eea331d59894b69cd6eac5b68e7d9cca617194197ec474)
embed_admitted_cubin(q_a "${full}/cubins/q_a.cubin"
  "${full}/oracle/generated/q_a.cu"
  8caaff82712735d27f815f18631e29d01b413ccd121ffa76edea22508aaa9953)
embed_admitted_cubin(q_b "${full}/cubins/q_b.cubin"
  "${full}/oracle/generated/q_b.cu"
  b982ea67650c86ac7598540a728863357c37a05782d65f6f6df3333543bd26de)
embed_admitted_cubin(kv "${full}/cubins/kv.cubin"
  "${full}/oracle/generated/kv.cu"
  6e808a3233cac31691d3b94ce1082eae17c2cdff7c4771388eb49af10bb167cb)
embed_admitted_cubin(wo_b "${full}/cubins/wo_b.cubin"
  "${full}/oracle/generated/wo_b.cu"
  7d8a18a4d9fc541dd51566f6f1828daa29847696ccaebb6f6deaf2a187d6297f)
embed_admitted_cubin(csa2 "${attention}/cubins/csa2.cubin"
  "${attention}/oracle/generated/csa2.cu"
  3d1254690bf6d667d47e680388c0c36a350e3ae6546afddaceabe2ce5d98172a)
embed_admitted_cubin(mhc "${attention}/cubins/mhc.cubin"
  "${attention}/oracle/generated/mhc.cu"
  979b874de555c41f03b7ad499c0e58625b34f57ca26fd3e9d92d6eacd6559984)
embed_admitted_cubin(quant_compressed_kv_inplace
  "${full2}/aot/cubins/quant_compressed_kv_inplace.cubin"
  "${full2}/aot/generated/quant_compressed_kv_inplace.cu"
  1b1e5bec063c285ca38c0b1dac681e1f47801835fd25f3d304045fc1fdee74de)
embed_admitted_cubin(quant_index_k_inplace
  "${full2}/aot/cubins/quant_index_k_inplace.cubin"
  "${full2}/aot/generated/quant_index_k_inplace.cu"
  58021baeb97267fb1bbfa1b36282d73f620abfe842c08dcf71bdbe3970eb2d3e)
embed_admitted_cubin(index_q "${reindex}/cubins/index_q.cubin"
  "${reindex}/generated/index_q.cu"
  619692bfc1887df9b5b7e6598e6bef117b0e51705dda746445798de431ac7835)
set(reindex_cubin "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_reindex.cubin")
add_custom_command(
  OUTPUT "${reindex_cubin}"
  COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/cuda/reindex.cu"
    -cubin -o "${reindex_cubin}" --std=c++20 -O3 -arch=sm_121
  DEPENDS cuda/reindex.cu
  VERBATIM)
embed_admitted_cubin(reindex "${reindex_cubin}"
  "${CMAKE_CURRENT_SOURCE_DIR}/cuda/reindex.cu"
  b81b30876ec5f46b7f4f7e334321e23249a531673a9dd7ed8a41bc7b919cb135)
embed_admitted_cubin(engram_quant "${engram}/cubins/quant.cubin"
  "${engram}/oracle/generated/quant.cu"
  d89f1b07f04d5796a297c9dafb72ee6d41aba7dee372f324b10cbe63f4f23407)
embed_admitted_cubin(engram_wkv "${engram}/cubins/wkv.cubin"
  "${engram}/oracle/generated/wkv.cu"
  01ef9c5d77b557cc2d0070178e6c94dea11ed2b6a58e111c11ecf9893b59f440)
embed_admitted_cubin(engram_hash "${engram_hash}/cubins/engram_hash.cubin"
  "${evidence}/official_engram_hash_native.cu"
  c3262c6517238a95bf7836d64b9409054eef0d40134d668f04559b5bcbdc86ac)

set(glue_cubin "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_glue.cubin")
add_custom_command(
  OUTPUT "${glue_cubin}"
  COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/cuda/glue.cu"
    -cubin -o "${glue_cubin}" --std=c++20 -O3 -arch=sm_121
  DEPENDS cuda/glue.cu
  VERBATIM)
set(glue_header "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_glue.hpp")
add_custom_command(
  OUTPUT "${glue_header}"
  COMMAND ${CMAKE_COMMAND}
    -DINPUT=${glue_cubin} -DOUTPUT=${glue_header}
    -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/cuda/glue.cu
    -DSYMBOL_PREFIX=glue
    -DNAMESPACE=mirage::backends::deepseek_v41_ffn::embedded
    -DEXPECTED_SHA256=7b27f3de25d722965adbfc79a155a58dd6b42fce962c9b450749ef94808f1053
    -P "${embed_script}"
  DEPENDS "${glue_cubin}" cuda/glue.cu "${embed_script}"
  VERBATIM)
list(APPEND generated_headers "${glue_header}")

set(glue_c16_cubin "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_glue_c16.cubin")
add_custom_command(
  OUTPUT "${glue_c16_cubin}"
  COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/cuda/glue_c16.cu"
    -cubin -o "${glue_c16_cubin}" --std=c++20 -O3 -arch=sm_121
  DEPENDS cuda/glue_c16.cu
  VERBATIM)
set(glue_c16_header "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_glue_c16.hpp")
add_custom_command(
  OUTPUT "${glue_c16_header}"
  COMMAND ${CMAKE_COMMAND}
    -DINPUT=${glue_c16_cubin} -DOUTPUT=${glue_c16_header}
    -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/cuda/glue_c16.cu
    -DSYMBOL_PREFIX=glue_c16
    -DNAMESPACE=mirage::backends::deepseek_v41_ffn::embedded
    -DEXPECTED_SHA256=b73fdc0c387fd4f0e059ea7aeab3df526a117cb46f9d72ce5b54d8f6e79e6bfa
    -P "${embed_script}"
  DEPENDS "${glue_c16_cubin}" cuda/glue_c16.cu "${embed_script}"
  VERBATIM)
list(APPEND generated_headers "${glue_c16_header}")

add_library(mirage_deepseek_v41_ffn_plugin STATIC src/plugin.cpp ${generated_headers})
target_compile_features(mirage_deepseek_v41_ffn_plugin PUBLIC cxx_std_20)
target_include_directories(mirage_deepseek_v41_ffn_plugin
  PUBLIC include ${CMAKE_CURRENT_SOURCE_DIR}/../../include
  PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(mirage_deepseek_v41_ffn_plugin
  PUBLIC mirage_kernel_registry
  PRIVATE CUDA::cuda_driver CUDA::cublas)
target_compile_options(mirage_deepseek_v41_ffn_plugin PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

add_executable(mirage_deepseek_v41_prefill_window_test tests/prefill_window_test.cpp)
target_compile_features(mirage_deepseek_v41_prefill_window_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_prefill_window_test PRIVATE
  include ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_compile_options(mirage_deepseek_v41_prefill_window_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_prefill_window_test
  COMMAND mirage_deepseek_v41_prefill_window_test)

file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/LICENSES")
configure_file("${fp4}/licenses/LICENSE.tilelang"
  "${CMAKE_CURRENT_BINARY_DIR}/LICENSES/TileLang-Apache-2.0.txt" COPYONLY)
