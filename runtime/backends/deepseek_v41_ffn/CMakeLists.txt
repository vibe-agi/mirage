cmake_minimum_required(VERSION 3.24)

if(NOT TARGET CUDA::cuda_driver OR NOT TARGET CUDA::cublas)
  find_package(CUDAToolkit 13.0 REQUIRED)
endif()

set(MIRAGE_V41_AOT_MODE "legacy" CACHE STRING "Resident cubin inputs: source or legacy")
set_property(CACHE MIRAGE_V41_AOT_MODE PROPERTY STRINGS source legacy)
if(NOT MIRAGE_V41_AOT_MODE MATCHES "^(source|legacy)$")
  message(FATAL_ERROR "MIRAGE_V41_AOT_MODE must be source or legacy")
endif()
message(STATUS "V4.1 resident AOT mode: ${MIRAGE_V41_AOT_MODE}")
set(aot_manifest "${CMAKE_CURRENT_SOURCE_DIR}/aot/manifest.json")
set(aot_generator "${CMAKE_CURRENT_SOURCE_DIR}/aot/generate.py")
if(MIRAGE_V41_AOT_MODE STREQUAL "source")
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(MIRAGE_V41_AOT_ARTIFACT_DIR "${CMAKE_CURRENT_BINARY_DIR}/resident-aot" CACHE PATH
      "Public candidate cubins and artifacts.json")
  set(MIRAGE_V41_AOT_TILELANG_WHEEL "" CACHE FILEPATH "SHA-pinned TileLang 0.1.12 header wheel")
  set(MIRAGE_V41_AOT_HOST_CXX "" CACHE FILEPATH "Explicit g++ 13.3.0 executable")
  set(MIRAGE_V41_AOT_TOOLKIT_ROOT "${CUDAToolkit_LIBRARY_ROOT}" CACHE PATH "CUDA 13.0.88 toolkit root")
  set(MIRAGE_V41_AOT_HOST_INCLUDE_ROOTS "" CACHE STRING "Explicit host standard-header roots (semicolon list)")
  set(MIRAGE_V41_AOT_TOOLCHAIN_PROVENANCE "" CACHE FILEPATH "Immutable package/image input provenance JSON")
  foreach(required MIRAGE_V41_AOT_TILELANG_WHEEL MIRAGE_V41_AOT_HOST_CXX
      MIRAGE_V41_AOT_TOOLKIT_ROOT MIRAGE_V41_AOT_HOST_INCLUDE_ROOTS MIRAGE_V41_AOT_TOOLCHAIN_PROVENANCE)
    if(NOT ${required})
      message(FATAL_ERROR "Source AOT requires ${required}")
    endif()
  endforeach()
  set(aot_receipt "${MIRAGE_V41_AOT_ARTIFACT_DIR}/artifacts.json")
  # Read the reviewed input manifest, never a receipt that has yet to be built.
  file(READ "${aot_manifest}" aot_json)
  string(JSON aot_count LENGTH "${aot_json}" sources)
  math(EXPR aot_last "${aot_count} - 1")
  set(aot_inputs "${aot_manifest}" "${aot_generator}" "${MIRAGE_V41_AOT_TILELANG_WHEEL}"
      "${MIRAGE_V41_AOT_TOOLCHAIN_PROVENANCE}" "${MIRAGE_V41_AOT_HOST_CXX}"
      "${CUDAToolkit_NVCC_EXECUTABLE}")
  set(aot_cubins)
  set(aot_symbols)
  foreach(index RANGE 0 ${aot_last})
    string(JSON symbol GET "${aot_json}" sources ${index} symbol)
    string(JSON source_path GET "${aot_json}" sources ${index} path)
    list(APPEND aot_symbols "${symbol}")
    list(APPEND aot_cubins "${MIRAGE_V41_AOT_ARTIFACT_DIR}/cubins/${symbol}.cubin")
    list(APPEND aot_inputs "${CMAKE_CURRENT_SOURCE_DIR}/aot/${source_path}")
    string(JSON header_count LENGTH "${aot_json}" sources ${index} headers)
    if(header_count GREATER 0)
      math(EXPR header_last "${header_count} - 1")
      foreach(header RANGE 0 ${header_last})
        string(JSON header_path GET "${aot_json}" sources ${index} headers ${header} path)
        list(APPEND aot_inputs "${CMAKE_CURRENT_SOURCE_DIR}/aot/${header_path}")
      endforeach()
    endif()
  endforeach()
  string(JSON license_count LENGTH "${aot_json}" licenses)
  math(EXPR license_last "${license_count} - 1")
  foreach(index RANGE 0 ${license_last})
    string(JSON license_path GET "${aot_json}" licenses ${index} path)
    list(APPEND aot_inputs "${CMAKE_CURRENT_SOURCE_DIR}/aot/${license_path}")
  endforeach()
  set(aot_host_roots)
  foreach(root IN LISTS MIRAGE_V41_AOT_HOST_INCLUDE_ROOTS)
    list(APPEND aot_host_roots --host-include-root "${root}")
  endforeach()
  # Every file consumed below needs a production rule on Make as well as Ninja.
  # BYPRODUCTS alone leaves fresh Make builds without rules for the cubins.
  add_custom_command(
    OUTPUT "${aot_receipt}" ${aot_cubins}
    COMMAND "${Python3_EXECUTABLE}" "${aot_generator}" build
      --manifest "${aot_manifest}" --tilelang-wheel "${MIRAGE_V41_AOT_TILELANG_WHEEL}"
      --nvcc "${CUDAToolkit_NVCC_EXECUTABLE}" --host-cxx "${MIRAGE_V41_AOT_HOST_CXX}"
      --toolkit-root "${MIRAGE_V41_AOT_TOOLKIT_ROOT}" ${aot_host_roots}
      --toolchain-provenance "${MIRAGE_V41_AOT_TOOLCHAIN_PROVENANCE}"
      --output "${MIRAGE_V41_AOT_ARTIFACT_DIR}"
    DEPENDS ${aot_inputs}
    VERBATIM)
  # Always revalidate cached headers/full cubins before a target can reuse them.
  add_custom_target(mirage_deepseek_v41_aot_verify
    COMMAND "${Python3_EXECUTABLE}" "${aot_generator}" verify
      --manifest "${aot_manifest}" --artifacts "${aot_receipt}"
    DEPENDS "${aot_receipt}" ${aot_cubins} VERBATIM)
else()
  set(MIRAGE_V41_AOT_LEGACY_EVIDENCE_ROOT
      "${CMAKE_CURRENT_SOURCE_DIR}/../../../reports/deepseek-v41-flash-admission-20260919"
      CACHE PATH "Historical admitted resident cubins and frozen sources")
  set(evidence "${MIRAGE_V41_AOT_LEGACY_EVIDENCE_ROOT}")
  if(NOT IS_DIRECTORY "${evidence}")
    message(FATAL_ERROR "Legacy AOT evidence root is missing: ${evidence}")
  endif()
endif()
set(embed_script "${CMAKE_CURRENT_SOURCE_DIR}/../glm_moe_dsa_resident/cmake/embed_cubin.cmake")
set(generated_headers)

function(embed_admitted_cubin name input source digest)
  set(output "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_${name}.hpp")
  if(MIRAGE_V41_AOT_MODE STREQUAL "source")
    add_custom_command(
      OUTPUT "${output}"
      COMMAND "${Python3_EXECUTABLE}" "${aot_generator}" embed
        --manifest "${aot_manifest}" --artifacts "${aot_receipt}"
        --symbol "${name}" --output "${output}"
        --cmake "${CMAKE_COMMAND}" --embed-script "${embed_script}"
      DEPENDS "${aot_receipt}" "${MIRAGE_V41_AOT_ARTIFACT_DIR}/cubins/${name}.cubin"
        "${aot_generator}" "${aot_manifest}" "${embed_script}"
      VERBATIM)
  else()
    add_custom_command(
    OUTPUT "${output}"
    COMMAND ${CMAKE_COMMAND}
      -DINPUT=${input} -DOUTPUT=${output} -DSOURCE=${source}
      -DSYMBOL_PREFIX=${name}
      -DNAMESPACE=mirage::backends::deepseek_v41_ffn::embedded
      -DEXPECTED_SHA256=${digest} -P "${embed_script}"
    DEPENDS "${input}" "${source}" "${embed_script}"
    VERBATIM)
  endif()
  set(generated_headers ${generated_headers} "${output}" PARENT_SCOPE)
endfunction()

if(MIRAGE_V41_AOT_MODE STREQUAL "source")
  foreach(symbol IN LISTS aot_symbols)
    embed_admitted_cubin("${symbol}" "" "" "")
  endforeach()
else()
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
  DEPENDS cuda/glue.cu cuda/pdl_v41.cuh
  VERBATIM)
set(glue_header "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_glue.hpp")
add_custom_command(
  OUTPUT "${glue_header}"
  COMMAND ${CMAKE_COMMAND}
    -DINPUT=${glue_cubin} -DOUTPUT=${glue_header}
    -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/cuda/glue.cu
    -DSYMBOL_PREFIX=glue
    -DNAMESPACE=mirage::backends::deepseek_v41_ffn::embedded
    -DEXPECTED_SHA256=1ce80665aab623d5fd951ea018077b4c65820e8fe0f62b0c1e46a995d3b5fed0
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

# Parallel Router (cuda/router_top6.cuh): torch's CUDA topk(6, sorted=True)
# selection and order (V1's rule; tests/v41_router_top6_test.cu), the admitted
# glue kernel's scores / weights arithmetic. Separate cubin so the admitted glue
# identity is kept; pinned to the mirage-build-env:20260914 build (two
# independent builds agree).
set(MIRAGE_V41_ROUTER_TOP6_CUBIN_SHA256
    "7bdb0bb54ffba42cd76978d9aa7180ada7457d6e829251c281606f2c3aeab8e2" CACHE STRING
    "Expected SHA-256 of the source-built parallel V4.1 Router cubin")
set(router_top6_cubin "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_router_top6.cubin")
add_custom_command(
  OUTPUT "${router_top6_cubin}"
  COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/cuda/router_top6.cu"
    -cubin -o "${router_top6_cubin}" --std=c++20 -O3 -arch=sm_121
  DEPENDS cuda/router_top6.cu cuda/router_top6.cuh cuda/pdl_v41.cuh
  VERBATIM)
set(router_top6_pin)
if(MIRAGE_V41_ROUTER_TOP6_CUBIN_SHA256)
  set(router_top6_pin "-DEXPECTED_SHA256=${MIRAGE_V41_ROUTER_TOP6_CUBIN_SHA256}")
else()
  message(WARNING "V4.1 parallel Router cubin is built from source without a SHA pin")
endif()
set(router_top6_header "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_router_top6.hpp")
add_custom_command(
  OUTPUT "${router_top6_header}"
  COMMAND ${CMAKE_COMMAND}
    -DINPUT=${router_top6_cubin} -DOUTPUT=${router_top6_header}
    -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/cuda/router_top6.cu
    -DSYMBOL_PREFIX=router_top6
    -DNAMESPACE=mirage::backends::deepseek_v41_ffn::embedded
    ${router_top6_pin}
    -P "${embed_script}"
  DEPENDS "${router_top6_cubin}" cuda/router_top6.cu "${embed_script}"
  VERBATIM)
list(APPEND generated_headers "${router_top6_header}")

# Rank-local TP2 half of the embedding glue (cuda/tp2_local.cu, gated against
# the admitted central kernel by tests/v41_tp2_local_test.cu). Separate cubin so
# the admitted glue identity is kept.
set(MIRAGE_V41_TP2_LOCAL_CUBIN_SHA256
    "ad9d69cb3bba4144afc2b719cc1da8ef4970f395cc65e488e8d3a66de3f34b0f" CACHE STRING
    "Expected SHA-256 of the source-built V4.1 rank-local TP2 cubin")
set(tp2_local_cubin "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_tp2_local.cubin")
add_custom_command(
  OUTPUT "${tp2_local_cubin}"
  COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/cuda/tp2_local.cu"
    -cubin -o "${tp2_local_cubin}" --std=c++20 -O3 -arch=sm_121
  DEPENDS cuda/tp2_local.cu cuda/pdl_v41.cuh
  VERBATIM)
set(tp2_local_pin)
if(MIRAGE_V41_TP2_LOCAL_CUBIN_SHA256)
  set(tp2_local_pin "-DEXPECTED_SHA256=${MIRAGE_V41_TP2_LOCAL_CUBIN_SHA256}")
else()
  message(WARNING "V4.1 rank-local TP2 cubin is built from source without a SHA pin")
endif()
set(tp2_local_header "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_tp2_local.hpp")
add_custom_command(
  OUTPUT "${tp2_local_header}"
  COMMAND ${CMAKE_COMMAND}
    -DINPUT=${tp2_local_cubin} -DOUTPUT=${tp2_local_header}
    -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/cuda/tp2_local.cu
    -DSYMBOL_PREFIX=tp2_local
    -DNAMESPACE=mirage::backends::deepseek_v41_ffn::embedded
    ${tp2_local_pin}
    -P "${embed_script}"
  DEPENDS "${tp2_local_cubin}" cuda/tp2_local.cu "${embed_script}"
  VERBATIM)
list(APPEND generated_headers "${tp2_local_header}")

# Single-token FP4 routed-expert twin (bit-exact with gemm_up / gemm_down, see
# cuda/fp4_gemv_m1.cu and tests/v41_fp4_gemv_test.cu); same nvcc flags as glue.
# MIRAGE_V41_AOT_FP4_GEMM=1 at run time keeps the Plugin on the AOT cubins.
set(MIRAGE_V41_FP4_GEMV_CUBIN_SHA256
    "d5186471a1e50f9be63f9df2cf584b3941b712a1c1d2b4d2e1d121fa457e127c" CACHE STRING
    "Expected SHA-256 of the source-built V4.1 FP4 M=1 twin cubin")
set(fp4_gemv_cubin "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_fp4_gemv.cubin")
add_custom_command(
  OUTPUT "${fp4_gemv_cubin}"
  COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/cuda/fp4_gemv_m1.cu"
    -cubin -o "${fp4_gemv_cubin}" --std=c++20 -O3 -arch=sm_121
  DEPENDS cuda/fp4_gemv_m1.cu cuda/fp4_gemv_m1.cuh cuda/pdl_v41.cuh
  VERBATIM)
set(fp4_gemv_pin)
if(MIRAGE_V41_FP4_GEMV_CUBIN_SHA256)
  set(fp4_gemv_pin "-DEXPECTED_SHA256=${MIRAGE_V41_FP4_GEMV_CUBIN_SHA256}")
else()
  message(WARNING "V4.1 FP4 twin cubin is built from source without a SHA pin")
endif()
set(fp4_gemv_header "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_fp4_gemv.hpp")
add_custom_command(
  OUTPUT "${fp4_gemv_header}"
  COMMAND ${CMAKE_COMMAND}
    -DINPUT=${fp4_gemv_cubin} -DOUTPUT=${fp4_gemv_header}
    -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/cuda/fp4_gemv_m1.cu
    -DSYMBOL_PREFIX=fp4_gemv
    -DNAMESPACE=mirage::backends::deepseek_v41_ffn::embedded
    ${fp4_gemv_pin}
    -P "${embed_script}"
  DEPENDS "${fp4_gemv_cubin}" cuda/fp4_gemv_m1.cu "${embed_script}"
  VERBATIM)
list(APPEND generated_headers "${fp4_gemv_header}")

endif() # Legacy source-built local cubins and historical embedding pins.

# cuda/fp8_gemv_m1.cu: bit-exact M=1 twin of the fp8_gemm_kernel__kernel
# cubins above (tests/v41_fp8_gemv_test.cu), used for tokens == 1 unless
# MIRAGE_V41_AOT_FP8_GEMM is set.
# Long-context decode (to 1M positions): R-idx Indexer scores of one TP2 rank,
# layer-20 candidate blocks, top-512 lists, attention lists, the CSA2 twin, the
# per-rank state layout, the RoPE tables and the per-layer decode helper over
# the Plan's state. C ABI: include/mirage/backends/deepseek_v41_ffn/
# {indexer_score_v41,candidates_v41,long_context_v41,sparse_attention_v41,
# decode_layer_v41}.h; contract and gates: docs/plans/deepseek-v41-long-context.md.
set(v41_long_context_sources
  cuda/indexer_score_v41.cu cuda/candidates_v41.cu cuda/long_context_v41.cu
  cuda/sparse_attention_v41.cu cuda/decode_layer_v41.cu)
add_library(mirage_deepseek_v41_ffn_plugin STATIC src/plugin.cpp
  cuda/fp8_gemv_m1.cu cuda/decode_twins_v41.cu cuda/decode_gemvx_v41.cu cuda/tp_world_v41.cu
  # The Sinkhorn split's PDL twin (MIRAGE_V41_MHC_SPLIT_TWIN=1), also called by the verify
  # span's mhc_split (prefill_v41.cmake's library links this one).
  cuda/mhc_split_v41.cu
  cuda/main_hidden_v41.cu cuda/dspark_v41.cu
  # The verify span's few-row FP8 GEMMs (prefill_v41.cmake's library links this
  # one): also the DSpark drafter's 5-row attention GEMMs (M11).
  cuda/prefill_gemv_rows_v41.cu
  ${v41_long_context_sources}
  ${generated_headers} src/nvfp4_plugin.cpp
  cuda/mxfp4_colsplit_v41.cu src/mxfp4_colsplit4_plugin.cpp)
if(MIRAGE_V41_AOT_MODE STREQUAL "source")
  add_dependencies(mirage_deepseek_v41_ffn_plugin mirage_deepseek_v41_aot_verify)
  target_compile_definitions(mirage_deepseek_v41_ffn_plugin PRIVATE MIRAGE_V41_AOT_SOURCE_MODE=1)
endif()
if(MIRAGE_BUILD_DEEPSEEK_V41_NVFP4)
  target_compile_definitions(mirage_deepseek_v41_ffn_plugin
    PRIVATE MIRAGE_BUILD_DEEPSEEK_V41_NVFP4)
endif()
target_compile_features(mirage_deepseek_v41_ffn_plugin PUBLIC cxx_std_20)
target_include_directories(mirage_deepseek_v41_ffn_plugin
  PUBLIC include ${CMAKE_CURRENT_SOURCE_DIR}/../../include
  PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/cuda")
if(NOT TARGET mirage_token_sampler)
  message(FATAL_ERROR "the V4.1 FFN plugin needs mirage_token_sampler (DSpark coupled drafts: the M7b TP draw)")
endif()
target_link_libraries(mirage_deepseek_v41_ffn_plugin
  PUBLIC mirage_kernel_registry
  PRIVATE CUDA::cuda_driver CUDA::cublas CUDA::cudart mirage_token_sampler)
target_compile_options(mirage_deepseek_v41_ffn_plugin PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Werror>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")

add_executable(mirage_deepseek_v41_prefill_window_test tests/prefill_window_test.cpp)
target_compile_features(mirage_deepseek_v41_prefill_window_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_prefill_window_test PRIVATE
  include ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_compile_options(mirage_deepseek_v41_prefill_window_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_prefill_window_test
  COMMAND mirage_deepseek_v41_prefill_window_test)

add_executable(mirage_deepseek_v41_router_top6_test tests/v41_router_top6_test.cu)
add_dependencies(mirage_deepseek_v41_router_top6_test mirage_deepseek_v41_ffn_plugin)
target_compile_features(mirage_deepseek_v41_router_top6_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_router_top6_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/cuda")
target_link_libraries(mirage_deepseek_v41_router_top6_test PRIVATE
  CUDA::cudart CUDA::cuda_driver)
target_compile_options(mirage_deepseek_v41_router_top6_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v41_router_top6_test
  COMMAND mirage_deepseek_v41_router_top6_test)
set_tests_properties(mirage_deepseek_v41_router_top6_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 300)

# Decode lookahead Router (MIRAGE_V41_LOOKAHEAD): the real Router byte-identical
# with it on, lookahead ids equal to ordinary Router launches of L+1 / L+2.
add_executable(mirage_deepseek_v41_lookahead_test tests/v41_lookahead_test.cu)
target_compile_features(mirage_deepseek_v41_lookahead_test PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v41_lookahead_test PRIVATE
  mirage_deepseek_v41_ffn_plugin CUDA::cudart CUDA::cuda_driver CUDA::cublas)
target_compile_options(mirage_deepseek_v41_lookahead_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v41_lookahead_test COMMAND mirage_deepseek_v41_lookahead_test)
set_tests_properties(mirage_deepseek_v41_lookahead_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 300)

# Zero-tolerance gate of the M=1 twin against the admitted cubin files (read
# from the evidence tree, SHA-256 checked); --bench prints L2-cold timings.
add_executable(mirage_deepseek_v41_fp8_gemv_test tests/v41_fp8_gemv_test.cu)
target_compile_features(mirage_deepseek_v41_fp8_gemv_test PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v41_fp8_gemv_test PRIVATE
  mirage_deepseek_v41_ffn_plugin CUDA::cuda_driver CUDA::cudart)
target_compile_options(mirage_deepseek_v41_fp8_gemv_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
if(MIRAGE_V41_AOT_MODE STREQUAL "source")
  add_dependencies(mirage_deepseek_v41_fp8_gemv_test mirage_deepseek_v41_aot_verify mirage_deepseek_v41_ffn_plugin)
  target_compile_definitions(mirage_deepseek_v41_fp8_gemv_test PRIVATE MIRAGE_V41_AOT_SOURCE_MODE=1)
  target_include_directories(mirage_deepseek_v41_fp8_gemv_test PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME mirage_deepseek_v41_fp8_gemv_test
    COMMAND mirage_deepseek_v41_fp8_gemv_test "--cubins=${MIRAGE_V41_AOT_ARTIFACT_DIR}/cubins")
else()
  add_test(NAME mirage_deepseek_v41_fp8_gemv_test
    COMMAND mirage_deepseek_v41_fp8_gemv_test "--evidence=${evidence}")
endif()
set_tests_properties(mirage_deepseek_v41_fp8_gemv_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 600)

# Both exact rebuilt hash exports, using original SHA-bound 8+3 oracle vectors.
# TP2 serving does not launch GPU hash_ngrams, so this is an explicit ABI gate.
if(MIRAGE_V41_AOT_MODE STREQUAL "source")
  add_executable(mirage_deepseek_v41_engram_hash_driver_test
    tests/engram_hash_driver_test.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_engram_hash.hpp")
  add_dependencies(mirage_deepseek_v41_engram_hash_driver_test mirage_deepseek_v41_aot_verify)
  target_compile_features(mirage_deepseek_v41_engram_hash_driver_test PRIVATE cxx_std_20)
  target_include_directories(mirage_deepseek_v41_engram_hash_driver_test PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(mirage_deepseek_v41_engram_hash_driver_test PRIVATE CUDA::cuda_driver)
  target_compile_options(mirage_deepseek_v41_engram_hash_driver_test PRIVATE
    -Wall -Wextra -Werror)
  add_test(NAME mirage_deepseek_v41_engram_hash_driver_test
    COMMAND mirage_deepseek_v41_engram_hash_driver_test
      "--fixture=${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/fixtures/deepseek_v41_engram_hash")
  set_tests_properties(mirage_deepseek_v41_engram_hash_driver_test PROPERTIES
    LABELS "cuda;sm121;engram" TIMEOUT 300)
endif()

# FP4 twin vs the admitted gemm_up / gemm_down / quant / glue cubins (embedded
# headers; --cubins=DIR loads extracted cubins instead, SHA-256 checked), plus a
# routed Plugin A/B with and without MIRAGE_V41_AOT_FP4_GEMM.
add_executable(mirage_deepseek_v41_fp4_gemv_test
  tests/v41_fp4_gemv_test.cu cuda/fp4_gemv_m1.cu)
add_dependencies(mirage_deepseek_v41_fp4_gemv_test mirage_deepseek_v41_ffn_plugin)
target_compile_features(mirage_deepseek_v41_fp4_gemv_test PRIVATE cxx_std_20)
target_compile_definitions(mirage_deepseek_v41_fp4_gemv_test PRIVATE
  MIRAGE_V41_FP4_TEST_EMBEDDED)
target_include_directories(mirage_deepseek_v41_fp4_gemv_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/cuda")
target_link_libraries(mirage_deepseek_v41_fp4_gemv_test PRIVATE
  mirage_deepseek_v41_ffn_plugin CUDA::cudart CUDA::cuda_driver)
target_compile_options(mirage_deepseek_v41_fp4_gemv_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v41_fp4_gemv_test
  COMMAND mirage_deepseek_v41_fp4_gemv_test)
set_tests_properties(mirage_deepseek_v41_fp4_gemv_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 600)

# Decode twins (cuda/decode_twins_v41.cu) vs the admitted act_quant cubins
# (hidden, q_lora, o_lora, swiglu, kv in place) and cuBLAS's PEDANTIC mHC
# projection: zero tolerance, under programmatic dependent launches.
add_executable(mirage_deepseek_v41_decode_twins_test tests/v41_decode_twins_test.cu)
add_dependencies(mirage_deepseek_v41_decode_twins_test mirage_deepseek_v41_ffn_plugin)
target_compile_features(mirage_deepseek_v41_decode_twins_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_decode_twins_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/cuda")
target_link_libraries(mirage_deepseek_v41_decode_twins_test PRIVATE
  mirage_deepseek_v41_ffn_plugin CUDA::cudart CUDA::cuda_driver CUDA::cublas)
target_compile_options(mirage_deepseek_v41_decode_twins_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v41_decode_twins_test
  COMMAND mirage_deepseek_v41_decode_twins_test)
set_tests_properties(mirage_deepseek_v41_decode_twins_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 600)

# The DSpark drafter's mHC projection twin (cuda/decode_twins_v41.cu mhc_dot_sn) vs the
# cuBLAS gemmSN_TN call it replaces (24 x 5 x 20480, PEDANTIC, 4 MiB workspace) and the CPU
# model of the derived order: zero tolerance, order-revealing inputs, L2-cold / warm timing.
# The host model's products must stay separate from its adds (-ffp-contract=off).
add_executable(mirage_deepseek_v41_mhc_sn_test tests/v41_mhc_sn_test.cu)
add_dependencies(mirage_deepseek_v41_mhc_sn_test mirage_deepseek_v41_ffn_plugin)
target_compile_features(mirage_deepseek_v41_mhc_sn_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_mhc_sn_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cuda")
target_link_libraries(mirage_deepseek_v41_mhc_sn_test PRIVATE
  mirage_deepseek_v41_ffn_plugin CUDA::cudart CUDA::cuda_driver CUDA::cublas)
target_compile_options(mirage_deepseek_v41_mhc_sn_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off>")
add_test(NAME mirage_deepseek_v41_mhc_sn_test
  COMMAND mirage_deepseek_v41_mhc_sn_test)
set_tests_properties(mirage_deepseek_v41_mhc_sn_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 600)

# The Sinkhorn split's PDL twin (cuda/mhc_split_v41.cu) vs the admitted mhc cubin: pre / post /
# comb byte for byte at 1..4,096 rows, between PDL neighbours; --time the chain speeds. The
# SASS-level equality of the two is checked by aot/sass_equiv.py (see its header).
add_executable(mirage_deepseek_v41_mhc_split_twin_test tests/v41_mhc_split_twin_test.cu)
add_dependencies(mirage_deepseek_v41_mhc_split_twin_test mirage_deepseek_v41_ffn_plugin)
target_compile_features(mirage_deepseek_v41_mhc_split_twin_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_mhc_split_twin_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/cuda")
target_link_libraries(mirage_deepseek_v41_mhc_split_twin_test PRIVATE
  mirage_deepseek_v41_ffn_plugin CUDA::cudart CUDA::cuda_driver)
target_compile_options(mirage_deepseek_v41_mhc_split_twin_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v41_mhc_split_twin_test
  COMMAND mirage_deepseek_v41_mhc_split_twin_test)
set_tests_properties(mirage_deepseek_v41_mhc_split_twin_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 300)

# Storage twins (cuda/decode_gemvx_v41.cu: BF16-stored LM head, FP8-stored wo_a) vs the cuBLAS
# gemvx calls they replace (FP32 LM head GEMM, batch-4 BF16 wo_a GEMM) with the Plugin's handle
# settings: zero tolerance. --probe prints other gemvx orders' mismatches; --time the speeds.
add_executable(mirage_deepseek_v41_gemvx_storage_twins_test tests/v41_gemvx_storage_twins_test.cu)
add_dependencies(mirage_deepseek_v41_gemvx_storage_twins_test mirage_deepseek_v41_ffn_plugin)
target_compile_features(mirage_deepseek_v41_gemvx_storage_twins_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_gemvx_storage_twins_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/cuda")
target_link_libraries(mirage_deepseek_v41_gemvx_storage_twins_test PRIVATE
  mirage_deepseek_v41_ffn_plugin CUDA::cudart CUDA::cuda_driver CUDA::cublas)
target_compile_options(mirage_deepseek_v41_gemvx_storage_twins_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v41_gemvx_storage_twins_test
  COMMAND mirage_deepseek_v41_gemvx_storage_twins_test)
set_tests_properties(mirage_deepseek_v41_gemvx_storage_twins_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 900)

# D4 (H8): the drafter's FP8 LM head rows (mirage_v41_lm_head_fp8_rows) vs the single-row FP8
# gemvx twin with FP32 output, the tokens == 1 form and an FP64 bound; --time vs the M12 BF16 head.
add_executable(mirage_deepseek_v41_lm_head_fp8_rows_test tests/v41_lm_head_fp8_rows_test.cu)
add_dependencies(mirage_deepseek_v41_lm_head_fp8_rows_test mirage_deepseek_v41_ffn_plugin)
target_compile_features(mirage_deepseek_v41_lm_head_fp8_rows_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_lm_head_fp8_rows_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/cuda")
target_link_libraries(mirage_deepseek_v41_lm_head_fp8_rows_test PRIVATE
  mirage_deepseek_v41_ffn_plugin CUDA::cudart CUDA::cuda_driver)
target_compile_options(mirage_deepseek_v41_lm_head_fp8_rows_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v41_lm_head_fp8_rows_test COMMAND mirage_deepseek_v41_lm_head_fp8_rows_test)
set_tests_properties(mirage_deepseek_v41_lm_head_fp8_rows_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 600)

# Rank-local TP2 halves vs the admitted central kernels: embedding (+0 masked
# vocab halves, BF16 sum), the host emulation of NCCL's two-rank sums, and the
# split FP32 LM-head GEMM.
add_executable(mirage_deepseek_v41_tp2_local_test tests/v41_tp2_local_test.cu)
add_dependencies(mirage_deepseek_v41_tp2_local_test mirage_deepseek_v41_ffn_plugin)
target_compile_features(mirage_deepseek_v41_tp2_local_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_tp2_local_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../modules/tp2_serving")
target_link_libraries(mirage_deepseek_v41_tp2_local_test PRIVATE
  CUDA::cudart CUDA::cuda_driver CUDA::cublas)
target_compile_options(mirage_deepseek_v41_tp2_local_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v41_tp2_local_test
  COMMAND mirage_deepseek_v41_tp2_local_test)
set_tests_properties(mirage_deepseek_v41_tp2_local_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 600)

# DSpark drafter kernels (module M3b; src/plugin_dspark_*_v41.inc, cuda/dspark_v41.cu)
# through the resident Plugin: the window append (E rows into the three rings and
# the slot map; ring rows bit for bit against the per-row C1 composition and against
# a double host model of the official arithmetic) and the block attention (four
# emulated TP4 ranks over the loopback collective against a double host model).
find_package(Threads REQUIRED)
foreach(dspark_test window_append attention)
  add_executable(mirage_deepseek_v41_dspark_${dspark_test}_test
    tests/v41_dspark_${dspark_test}_test.cu)
  add_dependencies(mirage_deepseek_v41_dspark_${dspark_test}_test mirage_deepseek_v41_ffn_plugin)
  target_compile_features(mirage_deepseek_v41_dspark_${dspark_test}_test PRIVATE cxx_std_20)
  target_include_directories(mirage_deepseek_v41_dspark_${dspark_test}_test PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/cuda"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../modules/tp2_serving")
  target_link_libraries(mirage_deepseek_v41_dspark_${dspark_test}_test PRIVATE
    mirage_deepseek_v41_ffn_plugin CUDA::cudart CUDA::cuda_driver CUDA::cublas Threads::Threads)
  target_compile_options(mirage_deepseek_v41_dspark_${dspark_test}_test PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
  add_test(NAME mirage_deepseek_v41_dspark_${dspark_test}_test
    COMMAND mirage_deepseek_v41_dspark_${dspark_test}_test)
  set_tests_properties(mirage_deepseek_v41_dspark_${dspark_test}_test PROPERTIES
    LABELS "cuda;sm121" TIMEOUT 900)
endforeach()

# Engram row service (module V9): CPU n-gram hash twin, bounded row cache and
# io_uring O_DIRECT reads of the official Engram shards (engram_rows.hpp).
find_package(Threads REQUIRED)
add_library(mirage_deepseek_v41_engram_rows STATIC src/engram_rows.cpp)
target_compile_features(mirage_deepseek_v41_engram_rows PUBLIC cxx_std_20)
target_include_directories(mirage_deepseek_v41_engram_rows PUBLIC include)
target_link_libraries(mirage_deepseek_v41_engram_rows PUBLIC Threads::Threads)
target_compile_options(mirage_deepseek_v41_engram_rows PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

# Synthetic O_DIRECT tables in the build directory (needs a filesystem with
# O_DIRECT, e.g. ext4; not tmpfs on old kernels).
add_executable(mirage_deepseek_v41_engram_rows_test tests/engram_rows_test.cpp)
target_link_libraries(mirage_deepseek_v41_engram_rows_test PRIVATE
  mirage_deepseek_v41_engram_rows)
target_compile_options(mirage_deepseek_v41_engram_rows_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_engram_rows_test
  COMMAND mirage_deepseek_v41_engram_rows_test "${CMAKE_CURRENT_BINARY_DIR}")
set_tests_properties(mirage_deepseek_v41_engram_rows_test PROPERTIES TIMEOUT 300)

# Official-data gate: the admitted glue cubin's dequant on service rows vs the
# official TP2 ParallelEngramEmbedding (fixture: tests/engram_official_fixture.py).
add_executable(mirage_deepseek_v41_engram_rows_gate tests/engram_rows_gate.cu)
add_dependencies(mirage_deepseek_v41_engram_rows_gate mirage_deepseek_v41_ffn_plugin)
target_include_directories(mirage_deepseek_v41_engram_rows_gate PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(mirage_deepseek_v41_engram_rows_gate PRIVATE
  mirage_deepseek_v41_engram_rows nlohmann_json::nlohmann_json OpenSSL::Crypto
  CUDA::cuda_driver CUDA::cudart)
target_compile_options(mirage_deepseek_v41_engram_rows_gate PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
set(MIRAGE_V41_ENGRAM_FIXTURE "" CACHE PATH
    "Output directory of tests/engram_official_fixture.py for the Engram gate")
set(MIRAGE_V41_ENGRAM_SHARDS "" CACHE STRING
    "Official layer-1;layer-14 Engram shard paths for the Engram gate")
if(MIRAGE_V41_ENGRAM_FIXTURE AND MIRAGE_V41_ENGRAM_SHARDS)
  list(GET MIRAGE_V41_ENGRAM_SHARDS 0 engram_shard0)
  list(GET MIRAGE_V41_ENGRAM_SHARDS 1 engram_shard1)
  add_test(NAME mirage_deepseek_v41_engram_rows_gate
    COMMAND mirage_deepseek_v41_engram_rows_gate
      "--fixture=${MIRAGE_V41_ENGRAM_FIXTURE}" "--shard0=${engram_shard0}"
      "--shard1=${engram_shard1}")
  set_tests_properties(mirage_deepseek_v41_engram_rows_gate PROPERTIES
    LABELS "cuda;sm121;engram" TIMEOUT 900)
endif()

# M-row prefill Engram (prefill_engram_v41.h): the C1 decode kernels over M rows
# (admitted glue / act_quant / wkv cubins, embedded), contract R.
add_library(mirage_deepseek_v41_prefill_engram STATIC src/prefill_engram_v41.cpp
  "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_glue.hpp"
  "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_engram_quant.hpp"
  "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v41_ffn_engram_wkv.hpp")
if(MIRAGE_V41_AOT_MODE STREQUAL "source")
  add_dependencies(mirage_deepseek_v41_prefill_engram mirage_deepseek_v41_aot_verify)
endif()
target_compile_features(mirage_deepseek_v41_prefill_engram PUBLIC cxx_std_20)
target_include_directories(mirage_deepseek_v41_prefill_engram
  PUBLIC include PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(mirage_deepseek_v41_prefill_engram
  PUBLIC CUDA::cudart PRIVATE CUDA::cuda_driver
  # V1: the wkv GEMM's few-row twin (cuda/prefill_gemv_rows_v41.cu) up to 8 rows.
  PRIVATE mirage_deepseek_v41_ffn_plugin)
target_compile_options(mirage_deepseek_v41_prefill_engram PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

# Contract-R gate: M-row == M C1 decode steps at M in {1, 17, 256, 4096}, real
# rows and weights of layers 1 and 14 (same fixture/shards as the rows gate).
add_executable(mirage_deepseek_v41_prefill_engram_gate tests/prefill_engram_gate.cu)
target_include_directories(mirage_deepseek_v41_prefill_engram_gate PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(mirage_deepseek_v41_prefill_engram_gate PRIVATE
  mirage_deepseek_v41_prefill_engram mirage_deepseek_v41_engram_rows
  mirage_deepseek_v41_ffn_plugin nlohmann_json::nlohmann_json CUDA::cuda_driver CUDA::cudart)
target_compile_options(mirage_deepseek_v41_prefill_engram_gate PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
if(MIRAGE_V41_ENGRAM_FIXTURE AND MIRAGE_V41_ENGRAM_SHARDS)
  add_test(NAME mirage_deepseek_v41_prefill_engram_gate
    COMMAND mirage_deepseek_v41_prefill_engram_gate
      "--fixture=${MIRAGE_V41_ENGRAM_FIXTURE}" "--shard0=${engram_shard0}"
      "--shard1=${engram_shard1}")
  set_tests_properties(mirage_deepseek_v41_prefill_engram_gate PROPERTIES
    LABELS "cuda;sm121;engram" TIMEOUT 900)
endif()

# IOPS / latency / stall bench on the real shards, optionally under an emulated
# Expert streaming load (not a test).
add_executable(mirage_deepseek_v41_engram_rows_bench tests/engram_rows_bench.cpp)
target_link_libraries(mirage_deepseek_v41_engram_rows_bench PRIVATE
  mirage_deepseek_v41_engram_rows)
target_compile_options(mirage_deepseek_v41_engram_rows_bench PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

# The same long-context sources as a shared library with a static CUDA runtime
# for the official-reference hook (ctypes): mirage_v41_indexer_score replaces
# the Indexer einsum, and runtime/experiments/deepseek_v41/long_context/
# check_official.py gates every entry against the official torch functions.
add_library(mirage_deepseek_v41_long_context SHARED ${v41_long_context_sources})
target_compile_features(mirage_deepseek_v41_long_context PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_long_context
  PUBLIC include PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cuda")
set_target_properties(mirage_deepseek_v41_long_context PROPERTIES
  CUDA_RUNTIME_LIBRARY Static)
target_compile_options(mirage_deepseek_v41_long_context PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")

# Zero-tolerance unit gates: pinned logits vs an independent naive MMA chain
# and bf16(exact dot) on the FP4 grid, rank partial scores vs the CPU model of
# the official 16-head order (decode, M-row tiles, candidates), both-ranks
# fused scores == partial + partial, all-reduce emulation, top-512 / candidate
# sets vs the torch selection model (multi-CTA, fused and batch paths, tie
# stress), attention lists, state layout / checkpoint and RoPE row invariance;
# --negative checks that perturbed reference rules are detected.
add_executable(mirage_deepseek_v41_long_context_test tests/v41_long_context_test.cu
  ${v41_long_context_sources})
target_compile_features(mirage_deepseek_v41_long_context_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_long_context_test PRIVATE
  include "${CMAKE_CURRENT_SOURCE_DIR}/cuda")
target_link_libraries(mirage_deepseek_v41_long_context_test PRIVATE CUDA::cudart)
target_compile_options(mirage_deepseek_v41_long_context_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off>")
add_test(NAME mirage_deepseek_v41_long_context_test
  COMMAND mirage_deepseek_v41_long_context_test)
set_tests_properties(mirage_deepseek_v41_long_context_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 900)

# Layer-level gates with the admitted CSA2 sparse_attn cubin (embedded header):
# slot-order (in)variance of the cubin, the multi-CTA twin
# (cuda/sparse_attention_v41.cu) == the cubin over a trap matrix, and
# kernel-level layer oracles for layers 2, 3, 20, 21 and 24 up to p = 1,048,000
# (Mirage translated state == official concatenation, in top-k sets, lists and
# attention bytes, cubin and twin; ~5 GB of device memory). --only=bench prints
# the decode cost per token, --only=prefill the M-row Indexer throughput.
add_executable(mirage_deepseek_v41_long_context_layer_test
  tests/v41_long_context_layer_test.cu ${v41_long_context_sources})
add_dependencies(mirage_deepseek_v41_long_context_layer_test mirage_deepseek_v41_ffn_plugin)
target_compile_features(mirage_deepseek_v41_long_context_layer_test PRIVATE cxx_std_20)
target_compile_definitions(mirage_deepseek_v41_long_context_layer_test PRIVATE
  MIRAGE_V41_LC_TEST_EMBEDDED)
target_include_directories(mirage_deepseek_v41_long_context_layer_test PRIVATE
  include "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/cuda")
target_link_libraries(mirage_deepseek_v41_long_context_layer_test PRIVATE
  CUDA::cuda_driver CUDA::cudart)
target_compile_options(mirage_deepseek_v41_long_context_layer_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off>")
add_test(NAME mirage_deepseek_v41_long_context_layer_test
  COMMAND mirage_deepseek_v41_long_context_layer_test)
set_tests_properties(mirage_deepseek_v41_long_context_layer_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 900)

# M-row (prefill) FFN side of one TP2/EP2 rank (module V6, cuda/prefill_ffn_v41.cuh):
# the Router in the decode's cuBLAS n = 1 order (the V4-0731 gemvx twin, Tx = 32)
# with the decode's top-6 kernel, the W4A8 grouped Expert GEMMs with the admitted
# per-element chain, the ordered FP32 combine, the FP8 shared Expert and the
# ffn_finish arithmetic; every row equals the decode FFN of that row. -O3 without
# fast math, as the glue cubin (the SwiGLU's exp contraction must match).
add_library(mirage_deepseek_v41_prefill_ffn STATIC cuda/prefill_ffn_v41.cu)
set_target_properties(mirage_deepseek_v41_prefill_ffn PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(mirage_deepseek_v41_prefill_ffn PUBLIC cxx_std_20)
target_include_directories(mirage_deepseek_v41_prefill_ffn PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/cuda" "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(mirage_deepseek_v41_prefill_ffn PUBLIC CUDA::cudart PRIVATE CUDA::cuda_driver)
target_compile_options(mirage_deepseek_v41_prefill_ffn PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xcompiler=-Wall,-Wextra,-Werror>")
if(MIRAGE_BUILD_DEEPSEEK_V41_NVFP4)
  if(NOT MIRAGE_CUTLASS_SOURCE_DIR)
    message(FATAL_ERROR "Native V4.1 NVFP4 requires the pinned MIRAGE_CUTLASS_SOURCE_DIR")
  endif()
  # CUTLASS's cooperative SM120 block-scaled schedule is assert-only when
  # compiled for plain sm_121 on GB10.  Keep runtime/package admission at
  # sm_121 (the hardware compute capability), but compile this translation
  # unit as an explicit native sm_121a image and record that distinction in
  # every Task-2/Task-3 receipt.
  set(MIRAGE_NVFP4_CODE_ARCH "sm_121a" CACHE STRING
      "Native NVFP4 code architecture (must be sm_121a on GB10)")
  if(CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)121(;|$)")
    message(FATAL_ERROR
      "Native V4.1 NVFP4 rejects plain CMAKE_CUDA_ARCHITECTURES=121; use explicit sm_121a code arch")
  endif()
  if(NOT MIRAGE_NVFP4_CODE_ARCH STREQUAL "sm_121a")
    message(FATAL_ERROR
      "Native V4.1 NVFP4 requires MIRAGE_NVFP4_CODE_ARCH=sm_121a; plain sm_121 is not admitted")
  endif()
  add_library(mirage_deepseek_v41_nvfp4_native STATIC cuda/nvfp4_projection.cu)
  set_target_properties(mirage_deepseek_v41_nvfp4_native PROPERTIES
    CUDA_ARCHITECTURES OFF)
  target_compile_definitions(mirage_deepseek_v41_nvfp4_native PRIVATE
    MIRAGE_BUILD_DEEPSEEK_V41_NVFP4 MIRAGE_NVFP4_CODE_ARCH_SM_121A=1)
  target_include_directories(mirage_deepseek_v41_nvfp4_native PRIVATE
    "${MIRAGE_CUTLASS_SOURCE_DIR}/include"
    "${MIRAGE_CUTLASS_SOURCE_DIR}/tools/util/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/cuda"
    "${CMAKE_CURRENT_SOURCE_DIR}/include")
  # CUDA 13 instantiates pinned CUTLASS/CuTe helpers with intentionally unused
  # parameters. Keep the native target's normal warning checks and Werror for
  # every other diagnostic, while preventing this third-party warning class
  # from making the kernel unbuildable.
  target_compile_options(mirage_deepseek_v41_nvfp4_native PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--generate-code=arch=compute_121a,code=sm_121a;--expt-relaxed-constexpr;--expt-extended-lambda;-O3;-Xcompiler=-Wall,-Wextra,-Werror,-Wno-error=unused-parameter>")
  target_link_libraries(mirage_deepseek_v41_prefill_ffn PRIVATE
    mirage_deepseek_v41_nvfp4_native)
  target_link_libraries(mirage_deepseek_v41_ffn_plugin PRIVATE
    mirage_deepseek_v41_nvfp4_native)
  target_compile_definitions(mirage_deepseek_v41_prefill_ffn
    PRIVATE MIRAGE_BUILD_DEEPSEEK_V41_NVFP4)
endif()

# Zero-tolerance gate against the decode path row by row (Router cuBLAS n = 1 +
# top-6 cubin, owner-subset routed Plugin entry, shared-Expert node, admitted
# quant / glue cubins); --bench prints the 2K / 8K / 32K-row timings.
add_executable(mirage_deepseek_v41_prefill_ffn_test tests/v41_prefill_ffn_test.cu)
add_dependencies(mirage_deepseek_v41_prefill_ffn_test mirage_deepseek_v41_ffn_plugin)
target_compile_features(mirage_deepseek_v41_prefill_ffn_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_prefill_ffn_test PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(mirage_deepseek_v41_prefill_ffn_test PRIVATE mirage_deepseek_v41_prefill_ffn
  mirage_deepseek_v41_ffn_plugin CUDA::cudart CUDA::cuda_driver CUDA::cublas)
target_compile_options(mirage_deepseek_v41_prefill_ffn_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v41_prefill_ffn_test COMMAND mirage_deepseek_v41_prefill_ffn_test)
set_tests_properties(mirage_deepseek_v41_prefill_ffn_test PROPERTIES LABELS "cuda;sm121" TIMEOUT 900)

if(MIRAGE_BUILD_DEEPSEEK_V41_NVFP4)
  # CUDA-independent contract gate: the native routed node publishes an FP32
  # owner partial, matching the rank Plan/ffn_finish TP2 collective seam.
  add_executable(mirage_deepseek_v41_nvfp4_descriptor_contract_test
    src/nvfp4_plugin.cpp tests/v41_nvfp4_descriptor_contract_test.cpp)
  target_compile_features(mirage_deepseek_v41_nvfp4_descriptor_contract_test PRIVATE cxx_std_20)
  target_include_directories(mirage_deepseek_v41_nvfp4_descriptor_contract_test PRIVATE
    include ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
  target_compile_options(mirage_deepseek_v41_nvfp4_descriptor_contract_test PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME mirage_deepseek_v41_nvfp4_descriptor_contract_test
    COMMAND mirage_deepseek_v41_nvfp4_descriptor_contract_test)
  set_tests_properties(mirage_deepseek_v41_nvfp4_descriptor_contract_test PROPERTIES
    LABELS "contract" TIMEOUT 30)

  add_executable(mirage_deepseek_v41_nvfp4_ffn_test tests/v41_nvfp4_ffn_test.cu)
  target_compile_features(mirage_deepseek_v41_nvfp4_ffn_test PRIVATE cxx_std_20)
  target_include_directories(mirage_deepseek_v41_nvfp4_ffn_test PRIVATE
    include cuda "${MIRAGE_CUTLASS_SOURCE_DIR}/include")
  target_compile_definitions(mirage_deepseek_v41_nvfp4_ffn_test PRIVATE
    MIRAGE_BUILD_DEEPSEEK_V41_NVFP4)
  target_link_libraries(mirage_deepseek_v41_nvfp4_ffn_test PRIVATE
    mirage_deepseek_v41_prefill_ffn mirage_deepseek_v41_ffn_plugin CUDA::cudart CUDA::cuda_driver)
  target_compile_options(mirage_deepseek_v41_nvfp4_ffn_test PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-UNDEBUG>")
  add_test(NAME mirage_deepseek_v41_nvfp4_ffn_test
    COMMAND mirage_deepseek_v41_nvfp4_ffn_test)
  set_tests_properties(mirage_deepseek_v41_nvfp4_ffn_test PROPERTIES
    LABELS "cuda;sm121;nvfp4" TIMEOUT 900)

  # Column-split V6 FFN (colsplit2 half blocks): both ranks in lockstep on one
  # GPU against the EP2 owners' y0 + y1 and finish(), byte for byte, with the
  # production MIRAGE_V41_NVFP4_STAGE_W2=1 and without it.
  add_executable(mirage_deepseek_v41_nvfp4_colsplit_prefill_test tests/v41_nvfp4_colsplit_prefill_test.cu)
  target_compile_features(mirage_deepseek_v41_nvfp4_colsplit_prefill_test PRIVATE cxx_std_20)
  target_include_directories(mirage_deepseek_v41_nvfp4_colsplit_prefill_test PRIVATE include cuda)
  target_link_libraries(mirage_deepseek_v41_nvfp4_colsplit_prefill_test PRIVATE
    mirage_deepseek_v41_prefill_ffn CUDA::cudart Threads::Threads)
  target_compile_options(mirage_deepseek_v41_nvfp4_colsplit_prefill_test PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
  add_test(NAME mirage_deepseek_v41_nvfp4_colsplit_prefill_test
    COMMAND mirage_deepseek_v41_nvfp4_colsplit_prefill_test)
  add_test(NAME mirage_deepseek_v41_nvfp4_colsplit_prefill_test_stage_w2
    COMMAND ${CMAKE_COMMAND} -E env MIRAGE_V41_NVFP4_STAGE_W2=1
      $<TARGET_FILE:mirage_deepseek_v41_nvfp4_colsplit_prefill_test>)
  set_tests_properties(mirage_deepseek_v41_nvfp4_colsplit_prefill_test
    mirage_deepseek_v41_nvfp4_colsplit_prefill_test_stage_w2 PROPERTIES
    LABELS "cuda;sm121;nvfp4" TIMEOUT 900)

  # TP4 column split (colsplit4, plan 3.1): decode M = 1, spans M = 2..8 and
  # the four-thread plugin entry (routed, and with the shared Expert fused)
  # against the official EP4 arithmetic over the full blocks, byte for byte.
  add_executable(mirage_deepseek_v41_nvfp4_colsplit4_test tests/v41_nvfp4_colsplit4_test.cu)
  target_compile_features(mirage_deepseek_v41_nvfp4_colsplit4_test PRIVATE cxx_std_20)
  target_include_directories(mirage_deepseek_v41_nvfp4_colsplit4_test PRIVATE
    include cuda "${MIRAGE_CUTLASS_SOURCE_DIR}/include")
  target_compile_definitions(mirage_deepseek_v41_nvfp4_colsplit4_test PRIVATE
    MIRAGE_BUILD_DEEPSEEK_V41_NVFP4)
  target_link_libraries(mirage_deepseek_v41_nvfp4_colsplit4_test PRIVATE
    mirage_deepseek_v41_prefill_ffn mirage_deepseek_v41_ffn_plugin CUDA::cudart CUDA::cuda_driver Threads::Threads)
  target_compile_options(mirage_deepseek_v41_nvfp4_colsplit4_test PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
  add_test(NAME mirage_deepseek_v41_nvfp4_colsplit4_test COMMAND mirage_deepseek_v41_nvfp4_colsplit4_test)
  set_tests_properties(mirage_deepseek_v41_nvfp4_colsplit4_test PROPERTIES
    LABELS "cuda;sm121;nvfp4" TIMEOUT 1800)

  # TP4 column-split V6 prefill FFN: four ranks in lockstep, every row equal to
  # the C1 decode step of that row (contract R; EP4 owner entry over the full
  # blocks) and to finish().
  add_executable(mirage_deepseek_v41_nvfp4_colsplit4_prefill_test tests/v41_nvfp4_colsplit4_prefill_test.cu)
  target_compile_features(mirage_deepseek_v41_nvfp4_colsplit4_prefill_test PRIVATE cxx_std_20)
  target_include_directories(mirage_deepseek_v41_nvfp4_colsplit4_prefill_test PRIVATE include cuda)
  target_compile_definitions(mirage_deepseek_v41_nvfp4_colsplit4_prefill_test PRIVATE
    MIRAGE_BUILD_DEEPSEEK_V41_NVFP4)
  target_link_libraries(mirage_deepseek_v41_nvfp4_colsplit4_prefill_test PRIVATE
    mirage_deepseek_v41_prefill_ffn mirage_deepseek_v41_ffn_plugin CUDA::cudart CUDA::cuda_driver Threads::Threads)
  target_compile_options(mirage_deepseek_v41_nvfp4_colsplit4_prefill_test PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
  add_test(NAME mirage_deepseek_v41_nvfp4_colsplit4_prefill_test
    COMMAND mirage_deepseek_v41_nvfp4_colsplit4_prefill_test)
  add_test(NAME mirage_deepseek_v41_nvfp4_colsplit4_prefill_test_stage_w2
    COMMAND ${CMAKE_COMMAND} -E env MIRAGE_V41_NVFP4_STAGE_W2=1
      $<TARGET_FILE:mirage_deepseek_v41_nvfp4_colsplit4_prefill_test>)
  set_tests_properties(mirage_deepseek_v41_nvfp4_colsplit4_prefill_test
    mirage_deepseek_v41_nvfp4_colsplit4_prefill_test_stage_w2 PROPERTIES
    LABELS "cuda;sm121;nvfp4" TIMEOUT 1800)
endif()

# CPU gate of the column split's deterministic V6 waves (identical on both
# ranks whatever the Expert arrival order; cuda/prefill_colsplit_waves_v41.hpp).
add_executable(mirage_deepseek_v41_prefill_colsplit_waves_test tests/v41_prefill_colsplit_waves_test.cpp)
target_compile_features(mirage_deepseek_v41_prefill_colsplit_waves_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_prefill_colsplit_waves_test PRIVATE cuda)
target_compile_options(mirage_deepseek_v41_prefill_colsplit_waves_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_prefill_colsplit_waves_test COMMAND mirage_deepseek_v41_prefill_colsplit_waves_test)
set_tests_properties(mirage_deepseek_v41_prefill_colsplit_waves_test PROPERTIES LABELS "contract" TIMEOUT 60)

# The served TP4 FFN: MXFP4 colsplit4 + fused shared Expert, decode and
# prefill, four ranks in lockstep against the admitted EP2 MXFP4 cubins over
# the full blocks (--checkpoint DIR: official 1017 tensors).
add_executable(mirage_deepseek_v41_mxfp4_colsplit4_test tests/v41_mxfp4_colsplit4_test.cu)
add_dependencies(mirage_deepseek_v41_mxfp4_colsplit4_test mirage_deepseek_v41_ffn_plugin)
target_compile_features(mirage_deepseek_v41_mxfp4_colsplit4_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_mxfp4_colsplit4_test PRIVATE include cuda)
target_link_libraries(mirage_deepseek_v41_mxfp4_colsplit4_test PRIVATE
  mirage_deepseek_v41_prefill_ffn mirage_deepseek_v41_ffn_plugin CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_compile_options(mirage_deepseek_v41_mxfp4_colsplit4_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v41_mxfp4_colsplit4_test_decode
  COMMAND mirage_deepseek_v41_mxfp4_colsplit4_test --decode)
add_test(NAME mirage_deepseek_v41_mxfp4_colsplit4_test_prefill
  COMMAND mirage_deepseek_v41_mxfp4_colsplit4_test --prefill)
add_test(NAME mirage_deepseek_v41_mxfp4_colsplit4_test_rows
  COMMAND mirage_deepseek_v41_mxfp4_colsplit4_test --rows)
set_tests_properties(mirage_deepseek_v41_mxfp4_colsplit4_test_decode
  mirage_deepseek_v41_mxfp4_colsplit4_test_prefill mirage_deepseek_v41_mxfp4_colsplit4_test_rows
  PROPERTIES LABELS "cuda;sm121" TIMEOUT 3600)

# CPU gate of the colsplit2 / colsplit4 layouts (include/.../nvfp4_colsplit.hpp):
# plan numbers, piece copies of whole tiles, world 2 == colsplit2, and the
# routed group sums against an EP-N owner model.
add_executable(mirage_deepseek_v41_nvfp4_colsplit_layout_test tests/v41_nvfp4_colsplit_layout_test.cpp)
target_compile_features(mirage_deepseek_v41_nvfp4_colsplit_layout_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_nvfp4_colsplit_layout_test PRIVATE include)
target_compile_options(mirage_deepseek_v41_nvfp4_colsplit_layout_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_nvfp4_colsplit_layout_test COMMAND mirage_deepseek_v41_nvfp4_colsplit_layout_test)
set_tests_properties(mirage_deepseek_v41_nvfp4_colsplit_layout_test PROPERTIES LABELS "contract" TIMEOUT 60)
# The served TP4 layout: MXFP4 colsplit4 (include/.../mxfp4_colsplit.hpp).
add_executable(mirage_deepseek_v41_mxfp4_colsplit_layout_test tests/v41_mxfp4_colsplit_layout_test.cpp)
target_compile_features(mirage_deepseek_v41_mxfp4_colsplit_layout_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_mxfp4_colsplit_layout_test PRIVATE include)
target_compile_options(mirage_deepseek_v41_mxfp4_colsplit_layout_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v41_mxfp4_colsplit_layout_test COMMAND mirage_deepseek_v41_mxfp4_colsplit_layout_test)
set_tests_properties(mirage_deepseek_v41_mxfp4_colsplit_layout_test PROPERTIES LABELS "contract" TIMEOUT 60)

file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/LICENSES")
foreach(license DeepSeek-MIT.txt TileLang-MIT.txt CUTLASS-BSD-3-Clause.txt Header-notices.txt Apache-2.0.txt)
  configure_file("${CMAKE_CURRENT_SOURCE_DIR}/aot/licenses/${license}"
    "${CMAKE_CURRENT_BINARY_DIR}/LICENSES/${license}" COPYONLY)
endforeach()

# Module V5: prefill attention side (M-row twins of the C1 decode).
include("${CMAKE_CURRENT_SOURCE_DIR}/prefill_v41.cmake")
if(MIRAGE_V41_AOT_MODE STREQUAL "source")
  add_dependencies(mirage_deepseek_v41_prefill_attention mirage_deepseek_v41_aot_verify)
endif()

# Finite distinct-row component windows; the assembly gate separately requires
# four admitted real banks. Width8 here uses synthetic component state only.
add_test(NAME mirage_deepseek_v41_joint_ffn_components
  COMMAND mirage_deepseek_v41_prefill_ffn_test --joint-components)
set_tests_properties(mirage_deepseek_v41_joint_ffn_components PROPERTIES LABELS "cuda;sm121" TIMEOUT 900)
if(TARGET mirage_deepseek_v41_prefill_attention_test)
  add_test(NAME mirage_deepseek_v41_joint_attention_components
    COMMAND mirage_deepseek_v41_prefill_attention_test --joint-components)
  set_tests_properties(mirage_deepseek_v41_joint_attention_components PROPERTIES LABELS "cuda;sm121" TIMEOUT 900)
endif()

# Probe (GB10, not a CTest): the cuBLAS accumulation order of the FP32 LM head at the TP4
# quarter (32,320 rows) vs the TP2 half; see tests/v41_lm_head_order_probe.cu.
add_executable(mirage_deepseek_v41_lm_head_order_probe tests/v41_lm_head_order_probe.cu)
target_compile_features(mirage_deepseek_v41_lm_head_order_probe PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v41_lm_head_order_probe PRIVATE CUDA::cudart CUDA::cublas)
target_compile_options(mirage_deepseek_v41_lm_head_order_probe PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off>")

# Module M3b-glue: the DSpark drafter's five small glue nodes (cuda/dspark_glue_v41.cu,
# include/.../dspark_glue_v41.h), served by the resident Plugin through the shared
# src/plugin_dspark_*_v41.inc; gated by tests/v41_dspark_glue_test.cu (four ranks in one
# process, host collectives, official-formula references, the Plugin through record /
# replay hooks; --bench prints per-launch timings).
target_sources(mirage_deepseek_v41_ffn_plugin PRIVATE cuda/dspark_glue_v41.cu)
add_executable(mirage_deepseek_v41_dspark_glue_test tests/v41_dspark_glue_test.cu)
add_dependencies(mirage_deepseek_v41_dspark_glue_test mirage_deepseek_v41_ffn_plugin)
target_compile_features(mirage_deepseek_v41_dspark_glue_test PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v41_dspark_glue_test PRIVATE
  mirage_deepseek_v41_ffn_plugin mirage_token_sampler CUDA::cudart CUDA::cuda_driver CUDA::cublas)
target_compile_options(mirage_deepseek_v41_dspark_glue_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v41_dspark_glue_test COMMAND mirage_deepseek_v41_dspark_glue_test)
set_tests_properties(mirage_deepseek_v41_dspark_glue_test PROPERTIES LABELS "cuda;sm121" TIMEOUT 900)

# V1 (verify span) measurements on one GPU, synthetic TP4-shaped weights: the
# BF16-storage span head vs the batched FP32 GEMM (times, relative gap, argmax)
# and the Engram gate split (kv + apply == gate, byte for byte; kv overlap).
add_executable(mirage_deepseek_v41_span_v1_bench tests/v41_span_v1_bench.cu)
add_dependencies(mirage_deepseek_v41_span_v1_bench mirage_deepseek_v41_ffn_plugin)
target_compile_features(mirage_deepseek_v41_span_v1_bench PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v41_span_v1_bench PRIVATE include)
target_link_libraries(mirage_deepseek_v41_span_v1_bench PRIVATE
  mirage_deepseek_v41_prefill_engram mirage_deepseek_v41_prefill_ffn mirage_deepseek_v41_ffn_plugin CUDA::cudart
  CUDA::cuda_driver CUDA::cublas)
target_compile_options(mirage_deepseek_v41_span_v1_bench PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
