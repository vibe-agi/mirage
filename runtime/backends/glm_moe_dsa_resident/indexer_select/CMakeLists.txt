cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_glm_moe_dsa_indexer_select LANGUAGES CXX)
endif()
option(MIRAGE_GLM_MOE_DSA_INDEXER_SELECT_ENABLE_CUDA "Build measured native selector Plugin" OFF)
enable_testing()
find_package(Threads REQUIRED)
add_executable(mirage_glm_moe_dsa_indexer_select_plugin_contract_test src/plugin.cpp tests/plugin_contract_test.cpp)
target_compile_features(mirage_glm_moe_dsa_indexer_select_plugin_contract_test PRIVATE cxx_std_20)
target_link_libraries(mirage_glm_moe_dsa_indexer_select_plugin_contract_test PRIVATE Threads::Threads)
target_include_directories(mirage_glm_moe_dsa_indexer_select_plugin_contract_test PRIVATE tests/fakes include ../../../include)
target_compile_options(mirage_glm_moe_dsa_indexer_select_plugin_contract_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>)
add_test(NAME mirage_glm_moe_dsa_indexer_select_plugin_contract_test COMMAND mirage_glm_moe_dsa_indexer_select_plugin_contract_test)
set_tests_properties(mirage_glm_moe_dsa_indexer_select_plugin_contract_test PROPERTIES TIMEOUT 30)
if(MIRAGE_GLM_MOE_DSA_INDEXER_SELECT_ENABLE_CUDA)
  find_package(CUDAToolkit 13.0 REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(generated_headers)
  set(MIRAGE_INDEXER_SELECT_LOGITS_M2_CUBIN
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../reports/glm53-753b-layer0-m2-prefix/deepgemm-attention-measurement/a/generated-1.bin"
    CACHE FILEPATH "Unchanged original measured M2 logits cubin")
  set(metadata_source "${CMAKE_CURRENT_SOURCE_DIR}/cuda/metadata.cu")
  set(metadata_cubin "${CMAKE_CURRENT_BINARY_DIR}/selector_metadata.cubin")
  add_custom_command(OUTPUT ${metadata_cubin}
    COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} ${metadata_source} -cubin -o ${metadata_cubin}
      -std=c++20 -O3 -arch=sm_120
    DEPENDS ${metadata_source} VERBATIM)
  foreach(module schedule logits topk logits_m2 metadata)
    string(TOUPPER "${module}" role_upper)
    set(MIRAGE_INDEXER_SELECT_${role_upper}_CUBIN "" CACHE FILEPATH "Unchanged original ${module} cubin")
    if(module STREQUAL "metadata")
      set(input "${metadata_cubin}")
    else()
      set(input "${MIRAGE_INDEXER_SELECT_${role_upper}_CUBIN}")
    endif()
    if(NOT module STREQUAL "metadata" AND NOT EXISTS "${input}")
      message(FATAL_ERROR "Selector requires the pinned original ${module} cubin")
    endif()
    set(header "${CMAKE_CURRENT_BINARY_DIR}/selector_${module}_cubin.hpp")
    set(receipt "${CMAKE_CURRENT_BINARY_DIR}/selector_${module}_admission.json")
    add_custom_command(OUTPUT ${header} ${receipt}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/admit_cubin.py
        --role ${module} --cubin ${input} --cuda-root ${CUDAToolkit_LIBRARY_ROOT}
        --output ${receipt} --header ${header}
      DEPENDS ${input} tools/admit_cubin.py
        cuda/metadata.cu
        ../../deepgemm_aot/tools/aot_freeze_support.py
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../../src/mirage/io_reader.py
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../../runtime/experiments/glm_moe_dsa/indexer_topk_probe/support.py
      VERBATIM)
    list(APPEND generated_headers ${header})
  endforeach()
  add_library(mirage_glm_moe_dsa_indexer_select_plugin STATIC src/plugin.cpp ${generated_headers})
  target_compile_features(mirage_glm_moe_dsa_indexer_select_plugin PUBLIC cxx_std_20)
  target_include_directories(mirage_glm_moe_dsa_indexer_select_plugin PUBLIC include ../../../include PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(mirage_glm_moe_dsa_indexer_select_plugin PRIVATE CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_indexer_select_plugin PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(mirage_glm_moe_dsa_indexer_select_native_probe tools/native_probe.cpp)
  target_compile_features(mirage_glm_moe_dsa_indexer_select_native_probe PRIVATE cxx_std_20)
  target_link_libraries(mirage_glm_moe_dsa_indexer_select_native_probe PRIVATE mirage_glm_moe_dsa_indexer_select_plugin CUDA::cuda_driver)
  target_compile_options(mirage_glm_moe_dsa_indexer_select_native_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
