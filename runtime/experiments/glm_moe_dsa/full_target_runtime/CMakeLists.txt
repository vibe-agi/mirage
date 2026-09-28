cmake_minimum_required(VERSION 3.24)

# Host tests exercise the existing real ModelSession without needing CUDA.
# The root runtime explicitly opts into the native application below.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_full_target_token_driver LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  find_package(nlohmann_json 3.12.0 CONFIG REQUIRED)
  add_subdirectory(../../../modules/model_runtime model-runtime)
endif()
enable_testing()

add_library(mirage_full_target_token_driver STATIC generation.cpp options.cpp)
target_compile_features(mirage_full_target_token_driver PUBLIC cxx_std_20)
target_include_directories(mirage_full_target_token_driver PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mirage_full_target_token_driver PUBLIC mirage_model_runtime_candidate)
target_compile_options(mirage_full_target_token_driver PRIVATE -Wall -Wextra -Wpedantic -Werror)

foreach(role generation options)
  add_executable(mirage_full_target_${role}_test ${role}_test.cpp)
  target_link_libraries(mirage_full_target_${role}_test PRIVATE mirage_full_target_token_driver)
  target_compile_options(mirage_full_target_${role}_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME mirage_full_target_${role}_test COMMAND mirage_full_target_${role}_test)
  set_tests_properties(mirage_full_target_${role}_test PROPERTIES TIMEOUT 30)
endforeach()

# Private diagnostic wrappers observe the existing Plugin seam. Neither module
# is a dependency of Generic ModelRuntime or of the production Plugin ABI.
add_library(mirage_full_target_observation STATIC observation.cpp)
target_include_directories(mirage_full_target_observation PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ../../../include)
target_compile_features(mirage_full_target_observation PUBLIC cxx_std_20)
target_link_libraries(mirage_full_target_observation PUBLIC nlohmann_json::nlohmann_json)
target_compile_options(mirage_full_target_observation PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(mirage_full_target_observation_test observation_test.cpp)
target_link_libraries(mirage_full_target_observation_test PRIVATE mirage_full_target_observation)
target_compile_options(mirage_full_target_observation_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_full_target_observation_test COMMAND mirage_full_target_observation_test)
set_tests_properties(mirage_full_target_observation_test PROPERTIES TIMEOUT 30)

add_library(mirage_full_target_capture_files STATIC capture_files.cpp)
target_include_directories(mirage_full_target_capture_files PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ../../../src)
target_compile_features(mirage_full_target_capture_files PUBLIC cxx_std_20)
target_link_libraries(mirage_full_target_capture_files PUBLIC nlohmann_json::nlohmann_json PRIVATE mirage_sha256)
target_compile_options(mirage_full_target_capture_files PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(mirage_full_target_capture_files_test capture_files_test.cpp)
target_include_directories(mirage_full_target_capture_files_test PRIVATE ../../../src)
target_link_libraries(mirage_full_target_capture_files_test PRIVATE mirage_full_target_capture_files mirage_sha256)
target_compile_options(mirage_full_target_capture_files_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_full_target_capture_files_test COMMAND mirage_full_target_capture_files_test
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../../reports/glm53-753b-full-target-bringup/published-package-control")
set_tests_properties(mirage_full_target_capture_files_test PROPERTIES TIMEOUT 30)

# Reuse production contracts in the integrated CUDA build. The standalone host
# test compiles those same two sources, not substitute validation logic.
if(TARGET mirage_deepgemm_aot_routed_contract AND
   TARGET mirage_deepgemm_aot_routed_plugin_contract)
  set(descriptor_contracts mirage_deepgemm_aot_routed_contract
    mirage_deepgemm_aot_routed_plugin_contract)
else()
  add_library(mirage_full_target_descriptor_contracts STATIC
    ../../../backends/deepgemm_aot/routed/src/routed_contract.cpp
    ../../../plugins/glm_moe_dsa/src/routed_expert.cpp)
  target_include_directories(mirage_full_target_descriptor_contracts PUBLIC
    ../../../backends/deepgemm_aot/routed/include
    ../../../plugins/glm_moe_dsa/include ../../../include)
  target_compile_features(mirage_full_target_descriptor_contracts PUBLIC cxx_std_20)
  target_compile_options(mirage_full_target_descriptor_contracts PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
  set(descriptor_contracts mirage_full_target_descriptor_contracts)
endif()
add_library(mirage_full_target_descriptor_preflight STATIC descriptor_preflight.cpp)
target_include_directories(mirage_full_target_descriptor_preflight
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ../../../src)
target_link_libraries(mirage_full_target_descriptor_preflight PUBLIC
  mirage_model_runtime_candidate nlohmann_json::nlohmann_json
  PRIVATE mirage_sha256 ${descriptor_contracts})
target_compile_options(mirage_full_target_descriptor_preflight PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_executable(mirage_full_target_descriptor_preflight_test descriptor_preflight_test.cpp)
target_include_directories(mirage_full_target_descriptor_preflight_test PRIVATE
  ../../../src ../../../plugins/glm_moe_dsa/include)
target_link_libraries(mirage_full_target_descriptor_preflight_test PRIVATE
  mirage_full_target_descriptor_preflight mirage_sha256 ${descriptor_contracts})
target_compile_options(mirage_full_target_descriptor_preflight_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_full_target_descriptor_preflight_test
  COMMAND mirage_full_target_descriptor_preflight_test)
set_tests_properties(mirage_full_target_descriptor_preflight_test PROPERTIES TIMEOUT 30)

set(MIRAGE_TEXT_LIBRARY "" CACHE FILEPATH "Offline-built native tokenizer static library")
set(MIRAGE_TEXT_LIBRARY_SHA256 "" CACHE STRING "Trusted SHA of that exact native library")
set(MIRAGE_TEXT_NATIVE_LIBS "" CACHE STRING "Measured rustc native-static-libs, as a CMake list")
set(MIRAGE_TEXT_TEST_ASSETS "" CACHE PATH "Official Build text asset fixture")
set(MIRAGE_TEXT_TEST_REFERENCE "" CACHE FILEPATH "Frozen official text reference fixture")
if(MIRAGE_TEXT_LIBRARY)
  if(NOT EXISTS "${MIRAGE_TEXT_LIBRARY}" OR NOT MIRAGE_TEXT_NATIVE_LIBS)
    message(FATAL_ERROR "Native text requires an existing offline library and its measured link libraries")
  endif()
  file(SHA256 "${MIRAGE_TEXT_LIBRARY}" text_library_sha)
  if(NOT text_library_sha STREQUAL MIRAGE_TEXT_LIBRARY_SHA256)
    message(FATAL_ERROR "Native text library differs from its explicit trusted SHA")
  endif()
  if(NOT EXISTS "${MIRAGE_TEXT_TEST_ASSETS}/metadata.json" OR
     NOT EXISTS "${MIRAGE_TEXT_TEST_REFERENCE}")
    message(FATAL_ERROR "Text-enabled bring-up requires the actual asset/reference regression fixtures")
  endif()
  add_library(mirage_full_target_text_library STATIC IMPORTED)
  set_target_properties(mirage_full_target_text_library PROPERTIES
    IMPORTED_LOCATION "${MIRAGE_TEXT_LIBRARY}"
    INTERFACE_LINK_LIBRARIES "${MIRAGE_TEXT_NATIVE_LIBS}")
  add_library(mirage_full_target_text_input STATIC text_input.cpp)
  target_include_directories(mirage_full_target_text_input PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ../../../modules/text_frontend/include)
  target_compile_features(mirage_full_target_text_input PUBLIC cxx_std_20)
  target_link_libraries(mirage_full_target_text_input PRIVATE
    mirage_full_target_text_library nlohmann_json::nlohmann_json)
  target_compile_options(mirage_full_target_text_input PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(mirage_full_target_text_input_test text_input_test.cpp)
  target_include_directories(mirage_full_target_text_input_test PRIVATE ../../../src)
  target_link_libraries(mirage_full_target_text_input_test PRIVATE
    mirage_full_target_text_input mirage_sha256 nlohmann_json::nlohmann_json)
  target_compile_options(mirage_full_target_text_input_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME mirage_full_target_text_input_test COMMAND mirage_full_target_text_input_test
    "${MIRAGE_TEXT_TEST_ASSETS}" "8c2904ee743d72d91d7fba833d18fc438e750df6e338c36f91d9299175ba3f64"
    "${MIRAGE_TEXT_TEST_REFERENCE}" "7332daf830a7e83f5df01b27a7fbb74a7733196c5f863736d45a83dfacbdf2ab")
  set_tests_properties(mirage_full_target_text_input_test PROPERTIES TIMEOUT 60)
endif()

option(MIRAGE_FULL_TARGET_BUILD_NATIVE "Build the real CUDA full-Plan entry" OFF)
option(MIRAGE_FULL_TARGET_BUILD_RESOURCE_AUDIT
  "Build private Linux full-Target resource observation and its real-I/O host test" OFF)
if(MIRAGE_FULL_TARGET_BUILD_RESOURCE_AUDIT AND
   (NOT MIRAGE_FULL_TARGET_BUILD_NATIVE OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux"))
  message(FATAL_ERROR "The private resource gate requires the integrated Linux native build")
endif()
if(MIRAGE_FULL_TARGET_BUILD_NATIVE)
  set(full_target_plugins)
  foreach(role token_io norm qkv_a kw norm_rope q_b latent_bmm query_rope
               indexer_select sparse_mla attention_output dense_ffn lm_head)
    list(APPEND full_target_plugins mirage_glm_moe_dsa_${role}_plugin)
  endforeach()
  list(APPEND full_target_plugins mirage_glm_moe_dsa_resident_plugin
    mirage_glm_moe_dsa_shared_driver mirage_deepgemm_aot_routed_driver
    mirage_cuda_runtime_api CUDA::cuda_driver nlohmann_json::nlohmann_json)
  foreach(required IN LISTS full_target_plugins)
    if(NOT TARGET ${required})
      message(FATAL_ERROR "Full Target entry requires the existing native ${required}")
    endif()
  endforeach()
  add_executable(mirage_glm_moe_dsa_full_target_native native_main.cpp)
  target_compile_features(mirage_glm_moe_dsa_full_target_native PRIVATE cxx_std_20)
  target_include_directories(mirage_glm_moe_dsa_full_target_native PRIVATE ../../../src)
  target_link_libraries(mirage_glm_moe_dsa_full_target_native PRIVATE
    mirage_full_target_token_driver mirage_full_target_descriptor_preflight
    mirage_full_target_observation mirage_full_target_capture_files
    mirage_sha256 ${full_target_plugins})
  target_compile_options(mirage_glm_moe_dsa_full_target_native PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
  if(TARGET mirage_full_target_text_input)
    target_compile_definitions(mirage_glm_moe_dsa_full_target_native PRIVATE MIRAGE_FULL_TARGET_TEXT_FRONTEND=1)
    target_link_libraries(mirage_glm_moe_dsa_full_target_native PRIVATE mirage_full_target_text_input)
  endif()
  if(MIRAGE_FULL_TARGET_BUILD_RESOURCE_AUDIT)
    add_executable(mirage_glm_moe_dsa_full_target_resources native_main.cpp)
    target_compile_definitions(mirage_glm_moe_dsa_full_target_resources PRIVATE
      MIRAGE_FULL_TARGET_RESOURCE_AUDIT=1)
    target_link_libraries(mirage_glm_moe_dsa_full_target_resources PRIVATE
      mirage_full_target_token_driver mirage_full_target_descriptor_preflight
      mirage_full_target_observation mirage_full_target_capture_files
      ${full_target_plugins} CUDA::nvtx3)
    if(MIRAGE_NVTX3_INCLUDE_DIR)
      target_include_directories(mirage_glm_moe_dsa_full_target_resources
        SYSTEM PRIVATE "${MIRAGE_NVTX3_INCLUDE_DIR}")
    endif()
    if(TARGET mirage_full_target_text_input)
      target_compile_definitions(mirage_glm_moe_dsa_full_target_resources PRIVATE
        MIRAGE_FULL_TARGET_TEXT_FRONTEND=1)
      target_link_libraries(mirage_glm_moe_dsa_full_target_resources PRIVATE mirage_full_target_text_input)
    endif()

    # Real PackageRuntime, catalog, retained FD and O_DIRECT I/O; only external
    # CUDA calls use a host-memory fixture. A separate TU preserves --wrap
    # relocations with normal Release optimisation. No Driver/GPU is required.
    add_executable(mirage_full_target_resource_audit_test
      resource_audit_test.cpp resource_cuda_fixture.cpp)
    target_include_directories(mirage_full_target_resource_audit_test
      SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    add_test(NAME mirage_full_target_resource_audit_test COMMAND mirage_full_target_resource_audit_test)
    set_tests_properties(mirage_full_target_resource_audit_test PROPERTIES TIMEOUT 60)

    foreach(resource_target mirage_glm_moe_dsa_full_target_resources mirage_full_target_resource_audit_test)
      # Compile the actual adapter with observation enabled. A consumer-only
      # definition cannot enable hooks in its already-built static archive.
      target_sources(${resource_target} PRIVATE resource_audit.cpp
        ../../../modules/model_runtime/package_runtime_adapter.cpp)
      target_compile_features(${resource_target} PRIVATE cxx_std_20)
      target_compile_definitions(${resource_target} PRIVATE MIRAGE_EXPERIMENT_STORE_AUDIT=1)
      target_include_directories(${resource_target} PRIVATE
        ../../../include ../../../src ../../../modules/model_runtime)
      target_compile_options(${resource_target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
      target_link_libraries(${resource_target} PRIVATE
        mirage_package_runtime mirage_sha256 nlohmann_json::nlohmann_json)
      foreach(symbol posix_memalign free cudaHostRegister cudaHostUnregister
                     cudaHostGetDevicePointer cudaMallocManaged cudaMalloc cudaFree
                     cudaHostAlloc cudaFreeHost cuMemAlloc_v2 cuMemFree_v2
                     cuMemHostAlloc cuMemFreeHost cudaEventRecord cudaEventQuery pread close fclose)
        target_link_options(${resource_target} PRIVATE "-Wl,--wrap=${symbol}")
      endforeach()
    endforeach()
  endif()
endif()
