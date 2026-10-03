cmake_minimum_required(VERSION 3.24)

set(bundle "${CMAKE_CURRENT_SOURCE_DIR}/../../../reports/deepseek-v4-flash-mirage-admission-20260925/native-aot")
set(attention_bundle "${CMAKE_CURRENT_SOURCE_DIR}/../../../reports/deepseek-v4-flash-mirage-admission-20260925/attention-aot-connected")
set(indexer_bundle "${CMAKE_CURRENT_SOURCE_DIR}/../../../reports/deepseek-v4-flash-mirage-admission-20260925/attention-aot-indexer")
set(hc_bundle "${CMAKE_CURRENT_SOURCE_DIR}/../../../reports/deepseek-v4-flash-mirage-admission-20260925/hc-aot-connected")
set(shared_tp2_bundle "${CMAKE_CURRENT_SOURCE_DIR}/../../../reports/deepseek-v4-0731-vllm-parity-20260927/shared-tp2-aot")
set(embed_script "${CMAKE_CURRENT_SOURCE_DIR}/../glm_moe_dsa_resident/cmake/embed_cubin.cmake")
set(generated_headers)

function(embed_v4 name digest)
  set(output "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v4_${name}.hpp")
  add_custom_command(
    OUTPUT "${output}"
    COMMAND ${CMAKE_COMMAND}
      -DINPUT=${bundle}/cubins/${name}.cubin -DOUTPUT=${output}
      -DSOURCE=${bundle}/generated/${name}.cu
      -DSYMBOL_PREFIX=${name}
      -DNAMESPACE=mirage::backends::deepseek_v4_ffn::embedded
      -DEXPECTED_SHA256=${digest} -P "${embed_script}"
    DEPENDS "${bundle}/cubins/${name}.cubin"
            "${bundle}/generated/${name}.cu" "${embed_script}"
    VERBATIM)
  list(APPEND generated_headers "${output}")
  set(generated_headers "${generated_headers}" PARENT_SCOPE)
endfunction()

embed_v4(quant_hidden 7650f691548592a42ea3eb397145a8c76474d79ae4d51494aee4d281ae5a0f8e)
embed_v4(gemm_up 2d31635266f7dccf2d6866842d4d45e6cab672123bbfefc8e313c8307f0a9cfb)
embed_v4(quant_swiglu 62fb52216668e35c30b64c82eae8b49aa6f08692dd00ad9e17d340b3c7262989)
embed_v4(gemm_down 4734b2bcbaa95c7d2dd297581ca7529e2e42360de0c0a48c446f0e6c1a04e273)
embed_v4(shared_up d056bf4d6eac0f2e42f69a6963a57f8c65c2f7e6c12f5a485be832fabb396838)
embed_v4(shared_down e54b8d633e4201d7e315693d0a6411d8b0578cf41a1b7bcc2d8dfe6eea0ba891)
embed_v4(glue a6cf7dfd37d715ee2971139a984e55c0e4662a7003820a60246e9fc6186506c9)
set(combine_header "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v4_combine.hpp")
add_custom_command(
  OUTPUT "${combine_header}"
  COMMAND ${CMAKE_COMMAND}
    -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/../../../reports/deepseek-v4-flash-mirage-admission-20260925/ffn-combine.cubin
    -DOUTPUT=${combine_header}
    -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/deepseek_v4/ffn_combine.cu
    -DSYMBOL_PREFIX=combine
    -DNAMESPACE=mirage::backends::deepseek_v4_ffn::embedded
    -DEXPECTED_SHA256=08f4f9dbc716332d6c92ea39dfb07408f940ed5b3768e5717a86d206c35e047d
    -P "${embed_script}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../../../reports/deepseek-v4-flash-mirage-admission-20260925/ffn-combine.cubin"
          "${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/deepseek_v4/ffn_combine.cu"
          "${embed_script}"
  VERBATIM)
list(APPEND generated_headers "${combine_header}")

set(layer0_glue_header "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v4_layer0_glue.hpp")
add_custom_command(
  OUTPUT "${layer0_glue_header}"
  COMMAND ${CMAKE_COMMAND}
    -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/../../../reports/deepseek-v4-flash-mirage-admission-20260925/layer-shell-glue-indexer.cubin
    -DOUTPUT=${layer0_glue_header}
    -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/deepseek_v4/layer0_glue.cu
    -DSYMBOL_PREFIX=layer0_glue
    -DNAMESPACE=mirage::backends::deepseek_v4_ffn::embedded
    -DEXPECTED_SHA256=04a34200c7d5b0c6e6736c6ccb2a26ad2807a28290665c1e4c81359474f144b7
    -P "${embed_script}"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../reports/deepseek-v4-flash-mirage-admission-20260925/layer-shell-glue-indexer.cubin"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/deepseek_v4/layer0_glue.cu"
    "${embed_script}"
  VERBATIM)
list(APPEND generated_headers "${layer0_glue_header}")

function(embed_v4_external symbol source_bundle name digest)
  set(output "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v4_${symbol}.hpp")
  add_custom_command(
    OUTPUT "${output}"
    COMMAND ${CMAKE_COMMAND}
      -DINPUT=${source_bundle}/cubins/${name}.cubin -DOUTPUT=${output}
      -DSOURCE=${source_bundle}/generated/${name}.cu
      -DSYMBOL_PREFIX=${symbol}
      -DNAMESPACE=mirage::backends::deepseek_v4_ffn::embedded
      -DEXPECTED_SHA256=${digest} -P "${embed_script}"
    DEPENDS "${source_bundle}/cubins/${name}.cubin"
            "${source_bundle}/generated/${name}.cu" "${embed_script}"
    VERBATIM)
  list(APPEND generated_headers "${output}")
  set(generated_headers "${generated_headers}" PARENT_SCOPE)
endfunction()

embed_v4_external(shared_quant_swiglu_tp2 "${shared_tp2_bundle}"
  quant_swiglu_tp2 36e26d0decff332300833b7c2dda5978d96414df69116e34e4c99de30cf7c858)
embed_v4_external(shared_down_tp2 "${shared_tp2_bundle}"
  shared_down_tp2 0f3f78b86cca4f2119f6ddc7eb543816ef76cea0069fc6eea3bc364a6d2dcfeb)

embed_v4_external(attention_quant_q "${attention_bundle}" quant_q 6d19549e9309488ebe40079ff3c1048c9bac6ac81ce175ff5cf6cf84d00bd595)
embed_v4_external(attention_quant_kv "${attention_bundle}" quant_kv 879bfdaff475d5b052e7047bb4b34aa3e245ffa925b4cbbcac5d7c21c710e64f)
embed_v4_external(attention_quant_wo "${attention_bundle}" quant_wo 23210ebf8b1a00f63041efdb153f105bd8f766f5b312296290811b250e0f7ce7)
embed_v4_external(attention_wq_a "${attention_bundle}" wq_a 502dbc7b3fb14d2a1aa6d8ffd63d32872c29dc70c7c35a7018dcec5c4b701eca)
embed_v4_external(attention_wq_b "${attention_bundle}" wq_b a6830c1632b2c0e2b5c7a17fc3cf917c02c0f4b8313184378cf0efe7392b1011)
embed_v4_external(index_wq_b "${indexer_bundle}" index_wq_b b8931d06d5d9fd4cf8d40b29e312736f894fc2bf3e672d9d2f39ca4aab1e9429)
embed_v4_external(attention_wkv "${attention_bundle}" wkv 6fedd09df7c80706790769717d4ba7586dd4d4187313838111b705cb02790bf7)
embed_v4_external(attention_wo_b "${attention_bundle}" wo_b c0f93030e2a341cd78b1df4d3ce268eaa35bfba751d4e93237ad3412d0a0256b)
embed_v4_external(attention_sparse "${attention_bundle}" sparse c18642ed43c95c4eac8b6460aa5de34dd44251ec9f0e84dc863705df580a1c6a)
set(sparse_tp2_bundle "${CMAKE_CURRENT_SOURCE_DIR}/../../../reports/deepseek-v4-0731-vllm-parity-20260927/sparse-tp2/aot")
file(SHA256 "${sparse_tp2_bundle}/receipt.json" sparse_tp2_receipt_sha)
if(NOT sparse_tp2_receipt_sha STREQUAL "2d34164a405a697db697b8cdd26ab192f4594b73b0602d78ea38e36ededbaf57")
  message(FATAL_ERROR "V4 local-head sparse Attention receipt differs")
endif()
embed_v4_external(attention_sparse_tp2 "${sparse_tp2_bundle}" sparse_tp2
  8c98827a199d13f0f7c6922f2060f2bb2865e88710832604fbd63b478a498cd4)
embed_v4_external(attention_glue "${attention_bundle}" glue c019a60198527812822e93d731cce26884003cad772a0ed7c96dd32db1671bb0)
embed_v4_external(hc_sinkhorn "${hc_bundle}" sinkhorn 109b65eb1c8028c44431d34698c6c555f9d802cafd45364212bfea9a9c410abe)
embed_v4_external(hc_glue "${hc_bundle}" glue 676dbfe92347e1f00b68e1a943c2d85c968532bf0e4f7c5ec7b27a03cb134aef)
set(v41_layer2 "${CMAKE_CURRENT_SOURCE_DIR}/../../../reports/deepseek-v41-flash-admission-20260919/native-layer2-full/aot")
embed_v4_external(ratio4_quant_index "${v41_layer2}" quant_index_k_inplace
  58021baeb97267fb1bbfa1b36282d73f620abfe842c08dcf71bdbe3970eb2d3e)

set(woa_bundle "${CMAKE_CURRENT_SOURCE_DIR}/../../../reports/deepseek-v4-0731-vllm-parity-20260927/woa-native")
foreach(kind IN ITEMS woa woa_quant wob wob_quant)
  if(kind STREQUAL "woa")
    set(root "${woa_bundle}/aot")
    set(binary woa.cubin)
    set(source kernel.cu)
    set(receipt_sha f37f46417d201153f66b9352475d5046ef83e354f4b2f61c5300aa3b0994ccd9)
    set(binary_sha 4bf11f8ead3bd70e796259868209183797d66836b4775ae87319131bbf6e202d)
  elseif(kind STREQUAL "woa_quant")
    set(root "${woa_bundle}/quant-aot")
    set(binary quant.cubin)
    set(source quant.ptx) # Compiler witness only; the embedded payload is ELF.
    set(receipt_sha 6fd769a1a72e4c3e7698f300cc1f31ed09581880a24a795ff37c347067ee9754)
    set(binary_sha 5a17bc0af2e6cbae5532983872ccfb1aa974381e89ddc4f088750f5ba2db6def)
  else()
    set(root "${CMAKE_CURRENT_SOURCE_DIR}/../../../reports/deepseek-v4-0731-vllm-parity-20260927/wob-native/aot")
    set(receipt_sha 7897fa6722ee0502c14da110d7be08dfcec538b58c608982539536bd66848480)
    if(kind STREQUAL "wob")
      set(binary wob.cubin)
      set(source kernel.cu)
      set(binary_sha 8ea1d086112f2a70d34e6da44c63edbcfbfb32684ef0c161e3a383a7c077f37a)
    else()
      set(binary quant.cubin)
      set(source "${CMAKE_CURRENT_SOURCE_DIR}/../qwen3_moe_resident/linear/cuda/quant_m1.cu")
      set(binary_sha f1fbde4b8f3eab572f8baf9eb978a5b6b789598144295658aa6ab49c30b73813)
      file(SHA256 "${source}" quant_source_sha)
      if(NOT quant_source_sha STREQUAL "e9fbbe1222d142863434060d04dadae85fb5376324ec4af1487f1e9af07ba393")
        message(FATAL_ERROR "V4 reused packed quantizer source differs")
      endif()
    endif()
  endif()
  file(SHA256 "${root}/receipt.json" actual_sha)
  if(NOT actual_sha STREQUAL receipt_sha)
    message(FATAL_ERROR "V4 ${kind} receipt differs")
  endif()
  file(READ "${root}/receipt.json" receipt)
  if(kind STREQUAL "wob_quant")
    set(entry "mirage_qwen_quantize_4096_m1")
  else()
    string(JSON entry GET "${receipt}" entry)
  endif()
  if(IS_ABSOLUTE "${source}")
    set(source_path "${source}")
  else()
    set(source_path "${root}/${source}")
  endif()
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v4_${kind}_entry.hpp"
    CONTENT "#pragma once\nnamespace mirage::backends::deepseek_v4_ffn::embedded { inline constexpr char ${kind}_entry[] = \"${entry}\"; }\n")
  set(output "${CMAKE_CURRENT_BINARY_DIR}/deepseek_v4_${kind}.hpp")
  add_custom_command(OUTPUT "${output}"
    COMMAND ${CMAKE_COMMAND} -DINPUT=${root}/${binary} -DOUTPUT=${output}
      -DSOURCE=${source_path} -DSYMBOL_PREFIX=${kind}
      -DNAMESPACE=mirage::backends::deepseek_v4_ffn::embedded
      -DEXPECTED_SHA256=${binary_sha} -P "${embed_script}"
    DEPENDS "${root}/${binary}" "${source_path}" "${embed_script}" VERBATIM)
  list(APPEND generated_headers "${output}")
endforeach()

add_library(mirage_deepseek_v4_ffn_plugin STATIC
  src/plugin.cpp src/router_plugin.cu src/shared_plugin.cpp
  src/layer0_plugin.cpp src/graph_glue.cu src/fp8_gemv.cu src/bf16_gemv.cu
  src/sparse_attention.cu src/long_context.cu src/indexer_score.cu
  ${generated_headers})

set(MIRAGE_V4_B12X_AOT_DIR "" CACHE PATH
    "Frozen B12X M1/Top6/E256/I1024 packed-TP objects and C headers")
set(MIRAGE_V4_B12X_RUNTIME_LIBRARY "" CACHE FILEPATH
    "Pinned libcute_dsl_runtime used to freeze the B12X TP kernel")
set(MIRAGE_V4_NCCL_ROOT "" CACHE PATH
    "Optional NCCL root for the two-rank V4 SPMD runtime")
if(MIRAGE_V4_B12X_AOT_DIR)
  set(b12x_fused_header "${MIRAGE_V4_B12X_AOT_DIR}/deepseek_v4_w4a16_m1_e256_i1024_fused.h")
  set(b12x_fused_object "${MIRAGE_V4_B12X_AOT_DIR}/deepseek_v4_w4a16_m1_e256_i1024_fused.o")
  set(b12x_sum_header "${MIRAGE_V4_B12X_AOT_DIR}/deepseek_v4_w4a16_m1_e256_i1024_sum.h")
  set(b12x_sum_object "${MIRAGE_V4_B12X_AOT_DIR}/deepseek_v4_w4a16_m1_e256_i1024_sum.o")
  if(NOT EXISTS "${b12x_fused_header}" OR NOT EXISTS "${b12x_fused_object}" OR
     NOT EXISTS "${b12x_sum_header}" OR NOT EXISTS "${b12x_sum_object}" OR
     NOT EXISTS "${MIRAGE_V4_B12X_RUNTIME_LIBRARY}")
    message(FATAL_ERROR "V4 B12X TP artifacts/runtime library are incomplete")
  endif()
  file(SHA256 "${b12x_fused_header}" b12x_fused_header_sha)
  file(SHA256 "${b12x_fused_object}" b12x_fused_object_sha)
  file(SHA256 "${b12x_sum_header}" b12x_sum_header_sha)
  file(SHA256 "${b12x_sum_object}" b12x_sum_object_sha)
  # Fused object: the admitted b12x 0.15.3 freeze, or the same freeze with a
  # release fence before every grid-barrier arrival (b12x_fence_patch.py; the
  # admitted freeze reproduces byte for byte, headers and Top-K sum unchanged).
  if(NOT b12x_fused_header_sha STREQUAL
         "639ce759f934a0099efe13879e4d0632fc40c4e9360cb179621cbb3aa1a175cf" OR
     (NOT b12x_fused_object_sha STREQUAL
          "6ed2d586322cf82292d95aac93f47d119014dcde2c6d58c34b9eb01b7f531104" AND
      NOT b12x_fused_object_sha STREQUAL
          "1c142f14c482479a16b12f99e7615a4522ffb43dc13818eaad8d056f1f48282f") OR
     NOT b12x_sum_header_sha STREQUAL
         "43fede16888d5f61d7b34329ca5d3df2ca8973aa3c9cc1dbe8f35e6fe497a4c3" OR
     NOT b12x_sum_object_sha STREQUAL
         "2a5895fa2df863314eb852ab83fb16c78560541dc0c1bc4ec0543b243e68bb64")
    message(FATAL_ERROR "V4 B12X TP AOT identity differs")
  endif()
  set_source_files_properties("${b12x_fused_object}" "${b12x_sum_object}"
    PROPERTIES EXTERNAL_OBJECT TRUE)
  target_sources(mirage_deepseek_v4_ffn_plugin PRIVATE
    src/b12x_glue.cu "${b12x_fused_object}" "${b12x_sum_object}")
  target_include_directories(mirage_deepseek_v4_ffn_plugin SYSTEM PRIVATE
    "${MIRAGE_V4_B12X_AOT_DIR}")
  target_compile_definitions(mirage_deepseek_v4_ffn_plugin PRIVATE
    MIRAGE_V4_B12X_TP=1)
  target_link_libraries(mirage_deepseek_v4_ffn_plugin PRIVATE
    "${MIRAGE_V4_B12X_RUNTIME_LIBRARY}")
  # Run-to-run determinism stress of the frozen B12X kernels (needs one layer's
  # packed TP weights, so it is a tool rather than a CTest).
  add_executable(mirage_deepseek_v4_b12x_determinism
    tests/b12x_determinism.cu "${b12x_fused_object}" "${b12x_sum_object}")
  target_compile_features(mirage_deepseek_v4_b12x_determinism PRIVATE cxx_std_20)
  target_include_directories(mirage_deepseek_v4_b12x_determinism SYSTEM PRIVATE
    "${MIRAGE_V4_B12X_AOT_DIR}")
  target_link_libraries(mirage_deepseek_v4_b12x_determinism PRIVATE
    "${MIRAGE_V4_B12X_RUNTIME_LIBRARY}" CUDA::cuda_driver CUDA::cudart)
  target_compile_options(mirage_deepseek_v4_b12x_determinism PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
  add_executable(mirage_deepseek_v4_device_routes_test
    tests/device_routes_test.cpp src/b12x_glue.cu)
  target_compile_features(mirage_deepseek_v4_device_routes_test PRIVATE cxx_std_20)
  target_link_libraries(mirage_deepseek_v4_device_routes_test PRIVATE CUDA::cudart)
  target_compile_options(mirage_deepseek_v4_device_routes_test PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Werror>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
  add_test(NAME mirage_deepseek_v4_device_routes_test
    COMMAND mirage_deepseek_v4_device_routes_test)
  set_tests_properties(mirage_deepseek_v4_device_routes_test PROPERTIES
    LABELS "cuda;sm121" TIMEOUT 30)
endif()
add_executable(mirage_deepseek_v4_router_topk_test tests/router_topk_test.cu)
target_compile_features(mirage_deepseek_v4_router_topk_test PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v4_router_topk_test PRIVATE CUDA::cudart)
target_compile_options(mirage_deepseek_v4_router_topk_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v4_router_topk_test
  COMMAND mirage_deepseek_v4_router_topk_test)
set_tests_properties(mirage_deepseek_v4_router_topk_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 120)
target_compile_features(mirage_deepseek_v4_ffn_plugin PUBLIC cxx_std_20)
target_include_directories(mirage_deepseek_v4_ffn_plugin
  PUBLIC include ${CMAKE_CURRENT_SOURCE_DIR}/../../include
  PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(mirage_deepseek_v4_ffn_plugin
  PUBLIC mirage_kernel_registry
  PRIVATE CUDA::cuda_driver CUDA::cublas CUDA::cudart)
target_compile_options(mirage_deepseek_v4_ffn_plugin PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Werror>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")

add_executable(mirage_deepseek_v4_owner_probe tests/native_probe.cpp)
target_compile_features(mirage_deepseek_v4_owner_probe PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v4_owner_probe
  PRIVATE mirage_deepseek_v4_ffn_plugin CUDA::cuda_driver
          mirage_expert_transport nlohmann_json::nlohmann_json OpenSSL::Crypto)
target_compile_options(mirage_deepseek_v4_owner_probe PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

add_executable(mirage_deepseek_v4_shared_probe tests/shared_probe.cpp)
target_compile_features(mirage_deepseek_v4_shared_probe PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v4_shared_probe PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cuda_driver OpenSSL::Crypto)
target_compile_options(mirage_deepseek_v4_shared_probe PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

add_executable(mirage_deepseek_v4_layer0_probe tests/layer0_probe.cpp)
target_compile_features(mirage_deepseek_v4_layer0_probe PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v4_layer0_probe PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cuda_driver)
target_compile_options(mirage_deepseek_v4_layer0_probe PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

add_executable(mirage_deepseek_v4_projection_contract_test tests/projection_contract_test.cpp)
target_link_libraries(mirage_deepseek_v4_projection_contract_test PRIVATE mirage_deepseek_v4_ffn_plugin)
target_compile_options(mirage_deepseek_v4_projection_contract_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v4_projection_contract_test
  COMMAND mirage_deepseek_v4_projection_contract_test)

# Fused HC glue must stay bit-identical to the admitted hc-aot-connected cubins.
add_executable(mirage_deepseek_v4_hc_fusion_test tests/hc_fusion_test.cu)
add_dependencies(mirage_deepseek_v4_hc_fusion_test mirage_deepseek_v4_ffn_plugin)
target_compile_features(mirage_deepseek_v4_hc_fusion_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v4_hc_fusion_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(mirage_deepseek_v4_hc_fusion_test PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cuda_driver CUDA::cudart)
target_compile_options(mirage_deepseek_v4_hc_fusion_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v4_hc_fusion_test
  COMMAND mirage_deepseek_v4_hc_fusion_test)
set_tests_properties(mirage_deepseek_v4_hc_fusion_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 120)

add_executable(mirage_deepseek_v4_kv_fusion_test tests/kv_fusion_test.cu)
add_dependencies(mirage_deepseek_v4_kv_fusion_test mirage_deepseek_v4_ffn_plugin)
target_compile_features(mirage_deepseek_v4_kv_fusion_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v4_kv_fusion_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(mirage_deepseek_v4_kv_fusion_test PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cuda_driver CUDA::cudart)
target_compile_options(mirage_deepseek_v4_kv_fusion_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v4_kv_fusion_test
  COMMAND mirage_deepseek_v4_kv_fusion_test)
set_tests_properties(mirage_deepseek_v4_kv_fusion_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 120)

add_executable(mirage_deepseek_v4_act_quant_test tests/act_quant_test.cu)
add_dependencies(mirage_deepseek_v4_act_quant_test mirage_deepseek_v4_ffn_plugin)
target_compile_features(mirage_deepseek_v4_act_quant_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v4_act_quant_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(mirage_deepseek_v4_act_quant_test PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cuda_driver CUDA::cudart)
target_compile_options(mirage_deepseek_v4_act_quant_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v4_act_quant_test
  COMMAND mirage_deepseek_v4_act_quant_test)
set_tests_properties(mirage_deepseek_v4_act_quant_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 300)

add_executable(mirage_deepseek_v4_fp8_gemv_test tests/fp8_gemv_test.cu)
add_dependencies(mirage_deepseek_v4_fp8_gemv_test mirage_deepseek_v4_ffn_plugin)
target_compile_features(mirage_deepseek_v4_fp8_gemv_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v4_fp8_gemv_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(mirage_deepseek_v4_fp8_gemv_test PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cuda_driver CUDA::cudart)
target_compile_options(mirage_deepseek_v4_fp8_gemv_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v4_fp8_gemv_test
  COMMAND mirage_deepseek_v4_fp8_gemv_test)
set_tests_properties(mirage_deepseek_v4_fp8_gemv_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 600)

add_executable(mirage_deepseek_v4_hc_coeff_test tests/hc_coeff_test.cu)
add_dependencies(mirage_deepseek_v4_hc_coeff_test mirage_deepseek_v4_ffn_plugin)
target_compile_features(mirage_deepseek_v4_hc_coeff_test PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v4_hc_coeff_test PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cublas CUDA::cudart)
target_compile_options(mirage_deepseek_v4_hc_coeff_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v4_hc_coeff_test
  COMMAND mirage_deepseek_v4_hc_coeff_test)
set_tests_properties(mirage_deepseek_v4_hc_coeff_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 600)

add_executable(mirage_deepseek_v4_bf16_gemv_test tests/bf16_gemv_test.cu)
add_dependencies(mirage_deepseek_v4_bf16_gemv_test mirage_deepseek_v4_ffn_plugin)
target_compile_features(mirage_deepseek_v4_bf16_gemv_test PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v4_bf16_gemv_test PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cublas CUDA::cudart)
target_compile_options(mirage_deepseek_v4_bf16_gemv_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v4_bf16_gemv_test
  COMMAND mirage_deepseek_v4_bf16_gemv_test)
set_tests_properties(mirage_deepseek_v4_bf16_gemv_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 900)

# Local-head sparse Attention twin: zero mismatched bytes against the admitted
# sparse-tp2 cubin (embedded above); --bench prints AOT vs twin timings.
add_executable(mirage_deepseek_v4_sparse_attention_test tests/sparse_attention_test.cu)
add_dependencies(mirage_deepseek_v4_sparse_attention_test mirage_deepseek_v4_ffn_plugin)
target_compile_features(mirage_deepseek_v4_sparse_attention_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v4_sparse_attention_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(mirage_deepseek_v4_sparse_attention_test PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cuda_driver CUDA::cudart)
target_compile_options(mirage_deepseek_v4_sparse_attention_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v4_sparse_attention_test
  COMMAND mirage_deepseek_v4_sparse_attention_test)
set_tests_properties(mirage_deepseek_v4_sparse_attention_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 300)

add_executable(mirage_deepseek_v4_position_kernels_test tests/position_kernels_test.cu)
add_dependencies(mirage_deepseek_v4_position_kernels_test mirage_deepseek_v4_ffn_plugin)
target_compile_features(mirage_deepseek_v4_position_kernels_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v4_position_kernels_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(mirage_deepseek_v4_position_kernels_test PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cuda_driver CUDA::cudart)
target_compile_options(mirage_deepseek_v4_position_kernels_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v4_position_kernels_test
  COMMAND mirage_deepseek_v4_position_kernels_test)
set_tests_properties(mirage_deepseek_v4_position_kernels_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 300)

# Contract R-idx Indexer (indexer_score.h: pinned score, official head sum and
# torch.topk order) as a standalone shared library with a static CUDA runtime,
# for the official-reference hook (ctypes); the Plugin compiles the same source.
add_library(mirage_deepseek_v4_indexer_score SHARED src/indexer_score.cu)
target_compile_features(mirage_deepseek_v4_indexer_score PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v4_indexer_score PUBLIC include)
set_target_properties(mirage_deepseek_v4_indexer_score PROPERTIES
  CUDA_RUNTIME_LIBRARY Static)
target_compile_options(mirage_deepseek_v4_indexer_score PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")

# R-idx Indexer (scores, top-k lists, batch/tile invariance, the prefill scorer
# entry against the built-in prefill scorer) and the ratio-128/window lists
# against the official formulas and a torch 2.11 topk emulation; --bench for
# timings, --torch=DIR for a reference dump of the torch einsum.
add_executable(mirage_deepseek_v4_long_context_test tests/long_context_test.cu)
add_dependencies(mirage_deepseek_v4_long_context_test mirage_deepseek_v4_ffn_plugin
  mirage_deepseek_v4_indexer_score)
target_compile_features(mirage_deepseek_v4_long_context_test PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v4_long_context_test PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cublas CUDA::cudart ${CMAKE_DL_LIBS})
target_compile_options(mirage_deepseek_v4_long_context_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off>")
add_test(NAME mirage_deepseek_v4_long_context_test
  COMMAND mirage_deepseek_v4_long_context_test
    "--library=$<TARGET_FILE:mirage_deepseek_v4_indexer_score>")
set_tests_properties(mirage_deepseek_v4_long_context_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 900)

# Device-length sparse Attention (short twin behind a length guard, three-pass
# path up to 8320 indices) against the admitted sparse-tp2 cubin.
add_executable(mirage_deepseek_v4_sparse_attention_long_test tests/sparse_attention_long_test.cu)
add_dependencies(mirage_deepseek_v4_sparse_attention_long_test mirage_deepseek_v4_ffn_plugin)
target_compile_features(mirage_deepseek_v4_sparse_attention_long_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v4_sparse_attention_long_test PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(mirage_deepseek_v4_sparse_attention_long_test PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cuda_driver CUDA::cudart)
target_compile_options(mirage_deepseek_v4_sparse_attention_long_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v4_sparse_attention_long_test
  COMMAND mirage_deepseek_v4_sparse_attention_long_test)
set_tests_properties(mirage_deepseek_v4_sparse_attention_long_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 900)

# M7 token sampler (temperature/top-k/top-p; exact definition in
# include/mirage/backends/deepseek_v4_ffn/sampler.hpp) and its gate: GPU == CPU
# reference bit for bit, Philox vs cuRAND, TP2 rank agreement (kernel and the
# harness TokenSampler), statistics, greedy unchanged; --bench prints the
# per-draw cost. The host reference needs -ffp-contract=off.
target_link_libraries(mirage_deepseek_v4_ffn_plugin PUBLIC mirage_token_sampler)
add_executable(mirage_deepseek_v4_sampler_test tests/sampler_test.cu)
add_dependencies(mirage_deepseek_v4_sampler_test mirage_deepseek_v4_ffn_plugin)
target_compile_features(mirage_deepseek_v4_sampler_test PRIVATE cxx_std_20)
# The harness TokenSampler (experiments/deepseek_v4/v4_sampler.hpp) is tested too.
target_include_directories(mirage_deepseek_v4_sampler_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../modules/model_runtime
  ${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/deepseek_v4)
target_link_libraries(mirage_deepseek_v4_sampler_test PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cuda_driver CUDA::cudart)
target_compile_options(mirage_deepseek_v4_sampler_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off>")
add_test(NAME mirage_deepseek_v4_sampler_test
  COMMAND mirage_deepseek_v4_sampler_test)
set_tests_properties(mirage_deepseek_v4_sampler_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 600)

# M8 session state (experiments/deepseek_v4/v4_session_state.hpp): rollback
# checkpoints and the auxiliary slot's state prefixes, host-only against a toy
# model with the V4 state semantics, plus the byte budget of the real layouts.
add_executable(mirage_deepseek_v4_session_state_test tests/session_state_test.cpp)
target_compile_features(mirage_deepseek_v4_session_state_test PRIVATE cxx_std_20)
target_include_directories(mirage_deepseek_v4_session_state_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/deepseek_v4)
target_compile_options(mirage_deepseek_v4_session_state_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v4_session_state_test
  COMMAND mirage_deepseek_v4_session_state_test)
# The same with the toy state in CUDA managed memory and the bookkeeping copies
# issued through the driver API as the harness issues them.
add_executable(mirage_deepseek_v4_session_state_cuda_test tests/session_state_test.cpp)
target_compile_features(mirage_deepseek_v4_session_state_cuda_test PRIVATE cxx_std_20)
target_compile_definitions(mirage_deepseek_v4_session_state_cuda_test PRIVATE
  MIRAGE_V4_SESSION_STATE_CUDA=1)
target_include_directories(mirage_deepseek_v4_session_state_cuda_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/deepseek_v4)
target_link_libraries(mirage_deepseek_v4_session_state_cuda_test PRIVATE CUDA::cuda_driver)
target_compile_options(mirage_deepseek_v4_session_state_cuda_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepseek_v4_session_state_cuda_test
  COMMAND mirage_deepseek_v4_session_state_cuda_test)
set_tests_properties(mirage_deepseek_v4_session_state_cuda_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 300)

add_executable(mirage_deepseek_v4_router_probe
  ../../experiments/deepseek_v4/router_driver.cu)
target_include_directories(mirage_deepseek_v4_router_probe PRIVATE
  include ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_link_libraries(mirage_deepseek_v4_router_probe PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cublas CUDA::cuda_driver CUDA::cudart)
target_compile_options(mirage_deepseek_v4_router_probe PRIVATE
  -Xcompiler=-Wall,-Wextra,-Werror)

add_executable(mirage_deepseek_v4_ffn_model_runtime
  ../../experiments/deepseek_v4/layer0_ffn_model_runtime.cpp)
if(NOT TARGET mirage_full_target_token_driver)
  add_library(mirage_full_target_token_driver STATIC
    ../../experiments/glm_moe_dsa/full_target_runtime/generation.cpp)
  target_compile_features(mirage_full_target_token_driver PUBLIC cxx_std_20)
  target_include_directories(mirage_full_target_token_driver PUBLIC
    ../../experiments/glm_moe_dsa/full_target_runtime)
  target_link_libraries(mirage_full_target_token_driver PUBLIC
    mirage_model_runtime_candidate)
  target_compile_options(mirage_full_target_token_driver PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
endif()
target_compile_features(mirage_deepseek_v4_ffn_model_runtime PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v4_ffn_model_runtime PRIVATE
  mirage_deepseek_v4_ffn_plugin mirage_model_runtime_candidate mirage_tp2_serving
  mirage_token_backend_service mirage_session_backend_service mirage_full_target_token_driver
  mirage_cuda_runtime_api mirage_expert_transport CUDA::cuda_driver CUDA::nvtx3
  nlohmann_json::nlohmann_json)
target_compile_options(mirage_deepseek_v4_ffn_model_runtime PRIVATE
  -Wall -Wextra -Wpedantic -Werror)

if(TARGET mirage_expert_rdma)
  add_executable(mirage_deepseek_v4_ffn_model_runtime_rdma
    ../../experiments/deepseek_v4/layer0_ffn_model_runtime.cpp)
  target_compile_features(mirage_deepseek_v4_ffn_model_runtime_rdma PRIVATE cxx_std_20)
  target_compile_definitions(mirage_deepseek_v4_ffn_model_runtime_rdma PRIVATE
    MIRAGE_V4_USE_RDMA=1)
  target_link_libraries(mirage_deepseek_v4_ffn_model_runtime_rdma PRIVATE
    mirage_deepseek_v4_ffn_plugin mirage_model_runtime_candidate mirage_tp2_serving
    mirage_token_backend_service mirage_session_backend_service mirage_full_target_token_driver
    mirage_cuda_runtime_api mirage_expert_transport mirage_expert_rdma
    CUDA::cuda_driver CUDA::nvtx3 nlohmann_json::nlohmann_json)
  target_compile_options(mirage_deepseek_v4_ffn_model_runtime_rdma PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
  if(MIRAGE_V4_NCCL_ROOT)
    set(v4_nccl_header "${MIRAGE_V4_NCCL_ROOT}/include/nccl.h")
    set(v4_nccl_library "${MIRAGE_V4_NCCL_ROOT}/lib/libnccl.so.2")
    if(NOT EXISTS "${v4_nccl_header}" OR NOT EXISTS "${v4_nccl_library}")
      message(FATAL_ERROR "V4 NCCL root is incomplete")
    endif()
    target_compile_definitions(mirage_deepseek_v4_ffn_model_runtime_rdma PRIVATE
      MIRAGE_V4_USE_NCCL=1)
    target_include_directories(mirage_deepseek_v4_ffn_model_runtime_rdma SYSTEM PRIVATE
      "${MIRAGE_V4_NCCL_ROOT}/include")
    target_link_libraries(mirage_deepseek_v4_ffn_model_runtime_rdma PRIVATE
      "${v4_nccl_library}")
  endif()
endif()

if(MIRAGE_NVTX3_INCLUDE_DIR)
  foreach(target mirage_deepseek_v4_ffn_model_runtime mirage_deepseek_v4_ffn_model_runtime_rdma)
    if(TARGET ${target})
      target_include_directories(${target} SYSTEM PRIVATE "${MIRAGE_NVTX3_INCLUDE_DIR}")
    endif()
  endforeach()
endif()

# M-row (prefill) attention side under prefill contract R: every row equals the
# serving M = 1 decode path (docs/plans/deepseek-v4-0731-prefill-attention.md).
# FP8 GEMM twin of the admitted TileLang fp8_gemm at any M, decode-twin HC /
# norms / RoPE / gemvx / Compressor / Indexer rows, decode sparse lists, the
# M-query sparse Attention twin, the serving WO-A/WO-B twins, and the Plugin's
# multi-token entry mirage_deepseek_v4_prefill_attention_node.
target_sources(mirage_deepseek_v4_ffn_plugin PRIVATE
  src/prefill_fp8_gemm.cu src/prefill_attention.cu src/prefill_compressor_indexer.cu
  src/prefill_rows.cu src/prefill_decode_rows.cu src/prefill_layer.cu
  src/prefill_sparse_attention.cu
  # Chunked prefill wiring of the layer shell (PrefillChunkV1).
  src/prefill_chunk.cpp
  # M3c: the decode-order gemvx for many rows (Compressor / Indexer projections),
  # the pipelined HC passes, the many-query R-idx Indexer and the WO-A quant
  # replica (each gated against the kernels it replaces).
  src/prefill_gemvx.cu src/prefill_hc.cu src/prefill_indexer.cu src/prefill_woa_quant.cu)
# The serving WO-A/WO-B twin issues the block-scaled FP8 MMA
# (mma...kind::mxf8f6f4.block_scale), which exists only for the arch-specific
# sm_121a target; compile that one file for sm_121a alone (no sm_121 image
# the loader could pick instead).
add_library(mirage_deepseek_v4_prefill_wo OBJECT src/prefill_wo.cu)
set_target_properties(mirage_deepseek_v4_prefill_wo PROPERTIES
  CUDA_ARCHITECTURES OFF POSITION_INDEPENDENT_CODE ON)
target_compile_features(mirage_deepseek_v4_prefill_wo PRIVATE cxx_std_20)
target_compile_options(mirage_deepseek_v4_prefill_wo PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_121a,code=sm_121a;-Xcompiler=-Wall,-Wextra,-Werror>")
target_sources(mirage_deepseek_v4_ffn_plugin PRIVATE $<TARGET_OBJECTS:mirage_deepseek_v4_prefill_wo>)
add_executable(mirage_deepseek_v4_prefill_attention_test tests/prefill_attention_test.cu)
add_dependencies(mirage_deepseek_v4_prefill_attention_test mirage_deepseek_v4_ffn_plugin)
target_compile_features(mirage_deepseek_v4_prefill_attention_test PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v4_prefill_attention_test PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cublas CUDA::cuda_driver CUDA::cudart)
# The host emulation of the torch reduction orders must not contract a*b+c.
target_compile_options(mirage_deepseek_v4_prefill_attention_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off,-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v4_prefill_attention_test
  COMMAND mirage_deepseek_v4_prefill_attention_test
    --reports "${CMAKE_CURRENT_SOURCE_DIR}/../../../reports")
set_tests_properties(mirage_deepseek_v4_prefill_attention_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 600)
add_executable(mirage_deepseek_v4_prefill_attention_bench tests/prefill_attention_bench.cu)
add_dependencies(mirage_deepseek_v4_prefill_attention_bench mirage_deepseek_v4_ffn_plugin)
target_compile_features(mirage_deepseek_v4_prefill_attention_bench PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v4_prefill_attention_bench PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cuda_driver CUDA::cudart)
# M-query sparse Attention twin: zero mismatched bytes against the admitted
# sparse-tp2 cubin at grid (M, 1) and per query at grid (1, 1) with its own length.
add_executable(mirage_deepseek_v4_prefill_sparse_attention_test tests/prefill_sparse_attention_test.cu)
add_dependencies(mirage_deepseek_v4_prefill_sparse_attention_test mirage_deepseek_v4_ffn_plugin)
target_compile_features(mirage_deepseek_v4_prefill_sparse_attention_test PRIVATE cxx_std_20)
target_link_libraries(mirage_deepseek_v4_prefill_sparse_attention_test PRIVATE
  mirage_deepseek_v4_ffn_plugin CUDA::cuda_driver CUDA::cudart)
target_compile_options(mirage_deepseek_v4_prefill_sparse_attention_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
add_test(NAME mirage_deepseek_v4_prefill_sparse_attention_test
  COMMAND mirage_deepseek_v4_prefill_sparse_attention_test
    "${sparse_tp2_bundle}/cubins/sparse_tp2.cubin" --quick)
# M3c kernel gates (zero tolerance against the kernels / cubins they replace, see
# docs/plans/deepseek-v4-0731-prefill-attention.md section 8): decode-order gemvx
# rows, pipelined HC passes, many-query R-idx Indexer, FP8 / WO GEMM twins, the
# WO-A quant replica.
set(mirage_v4_prefill_reports "${CMAKE_CURRENT_SOURCE_DIR}/../../../reports")
foreach(gate IN ITEMS gemvx hc indexer gemm woa_quant)
  set(target mirage_deepseek_v4_prefill_${gate}_test)
  add_executable(${target} tests/prefill_${gate}_test.cu)
  add_dependencies(${target} mirage_deepseek_v4_ffn_plugin)
  target_compile_features(${target} PRIVATE cxx_std_20)
  target_link_libraries(${target} PRIVATE
    mirage_deepseek_v4_ffn_plugin CUDA::cublas CUDA::cuda_driver CUDA::cudart)
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off,-Wall,-Wextra,-Werror>")
endforeach()
# The GEMM gate also issues the block-scaled MMA (sm_121a only, as prefill_wo.cu).
set_target_properties(mirage_deepseek_v4_prefill_gemm_test PROPERTIES CUDA_ARCHITECTURES OFF)
target_compile_options(mirage_deepseek_v4_prefill_gemm_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_121a,code=sm_121a>")
add_test(NAME mirage_deepseek_v4_prefill_gemvx_test
  COMMAND mirage_deepseek_v4_prefill_gemvx_test --gate)
add_test(NAME mirage_deepseek_v4_prefill_hc_test
  COMMAND mirage_deepseek_v4_prefill_hc_test --gate)
add_test(NAME mirage_deepseek_v4_prefill_indexer_test
  COMMAND mirage_deepseek_v4_prefill_indexer_test --gate --quick)
# The prefill layer's Indexer row-block loops (blocks < M rows, up to 1M capacity).
add_test(NAME mirage_deepseek_v4_prefill_indexer_loops_test
  COMMAND mirage_deepseek_v4_prefill_indexer_test --loops)
add_test(NAME mirage_deepseek_v4_prefill_gemm_test
  COMMAND mirage_deepseek_v4_prefill_gemm_test --reports "${mirage_v4_prefill_reports}"
    --only fp8 --rows 1,31,2048)
add_test(NAME mirage_deepseek_v4_prefill_wo_gemm_test
  COMMAND mirage_deepseek_v4_prefill_gemm_test --reports "${mirage_v4_prefill_reports}"
    --only wo --rows 1,31,2048)
add_test(NAME mirage_deepseek_v4_prefill_woa_quant_test
  COMMAND mirage_deepseek_v4_prefill_woa_quant_test --reports "${mirage_v4_prefill_reports}" --quick)
set_tests_properties(mirage_deepseek_v4_prefill_gemvx_test mirage_deepseek_v4_prefill_hc_test
  mirage_deepseek_v4_prefill_indexer_test mirage_deepseek_v4_prefill_indexer_loops_test
  mirage_deepseek_v4_prefill_gemm_test
  mirage_deepseek_v4_prefill_wo_gemm_test mirage_deepseek_v4_prefill_woa_quant_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 900)
set_tests_properties(mirage_deepseek_v4_prefill_sparse_attention_test PROPERTIES
  LABELS "cuda;sm121" TIMEOUT 600)

# M-row (prefill) FFN side under prefill contract R, option D
# (docs/plans/deepseek-v4-0731-prefill-ffn.md): Router rows in the decode's
# cuBLAS M = 1 order, the per-row exact twin of the frozen B12X W4A16 M = 1
# routed MoE, the shared Expert's TP half on the FP8 GEMM twin, the Top-K sum and
# local combine; entry mirage_deepseek_v4_prefill_ffn (src/prefill_ffn.hpp).
target_sources(mirage_deepseek_v4_ffn_plugin PRIVATE src/prefill_ffn.cu)
if(MIRAGE_V4_B12X_AOT_DIR)
  # Gate: every stage bit-exact against the frozen M = 1 decode artifacts per
  # token (B12X fused + Top-K sum AOT, act_quant / fp8_gemm / glue cubins,
  # cuBLAS M = 1 Router, learned_route); --bench prints per-stage timings.
  add_executable(mirage_deepseek_v4_prefill_ffn_test tests/prefill_ffn_test.cu)
  add_dependencies(mirage_deepseek_v4_prefill_ffn_test mirage_deepseek_v4_ffn_plugin)
  target_compile_features(mirage_deepseek_v4_prefill_ffn_test PRIVATE cxx_std_20)
  target_include_directories(mirage_deepseek_v4_prefill_ffn_test PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}")
  target_include_directories(mirage_deepseek_v4_prefill_ffn_test SYSTEM PRIVATE
    "${MIRAGE_V4_B12X_AOT_DIR}")
  target_link_libraries(mirage_deepseek_v4_prefill_ffn_test PRIVATE
    mirage_deepseek_v4_ffn_plugin "${MIRAGE_V4_B12X_RUNTIME_LIBRARY}" CUDA::cublas
    CUDA::cuda_driver CUDA::cudart)
  target_compile_options(mirage_deepseek_v4_prefill_ffn_test PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>")
  add_test(NAME mirage_deepseek_v4_prefill_ffn_test
    COMMAND mirage_deepseek_v4_prefill_ffn_test)
  set_tests_properties(mirage_deepseek_v4_prefill_ffn_test PROPERTIES
    LABELS "cuda;sm121" TIMEOUT 900)
endif()
