cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mirage_glm53_layer3_bridge_runtime LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
endif()

# Imported dependencies must be visible before creating child-directory targets.
if(NOT TARGET nlohmann_json::nlohmann_json)
  find_package(nlohmann_json 3.12.0 QUIET)
  if(NOT nlohmann_json_FOUND)
    include(FetchContent)
    set(JSON_BuildTests OFF CACHE INTERNAL "")
    FetchContent_Declare(
      nlohmann_json
      URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
      URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(nlohmann_json)
  endif()
endif()

if(NOT TARGET mirage_model_runtime_candidate)
  add_subdirectory(
    ../../../modules/model_runtime
    ${CMAKE_CURRENT_BINARY_DIR}/model_runtime
  )
endif()

add_library(
  mirage_glm53_layer3_bridge_runtime STATIC
  layer3_bridge_runtime.cpp
  layer3_bridge_acceptance.cpp
)
target_include_directories(
  mirage_glm53_layer3_bridge_runtime
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(
  mirage_glm53_layer3_bridge_runtime
  PUBLIC mirage_model_runtime_candidate
)
target_compile_options(
  mirage_glm53_layer3_bridge_runtime
  PRIVATE -Wall -Wextra -Wpedantic -Werror
)

# Offline/activation-only artifact loading; not an execution dependency.
if(TARGET mirage_sha256)
  set(BRIDGE_SHA256_TARGET mirage_sha256)
else()
  add_library(mirage_glm53_bridge_sha256 STATIC ../../../src/sha256.cpp)
  find_package(OpenSSL 3.0...<4 REQUIRED COMPONENTS Crypto)
  target_link_libraries(mirage_glm53_bridge_sha256 PUBLIC OpenSSL::Crypto)
  set(BRIDGE_SHA256_TARGET mirage_glm53_bridge_sha256)
endif()
add_library(mirage_glm53_bridge_plan_loader STATIC bridge_plan_loader.cpp)
target_include_directories(mirage_glm53_bridge_plan_loader
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ../../../src)
target_link_libraries(mirage_glm53_bridge_plan_loader
  PUBLIC mirage_model_runtime_candidate
  PRIVATE ${BRIDGE_SHA256_TARGET} nlohmann_json::nlohmann_json)
target_compile_options(mirage_glm53_bridge_plan_loader
  PRIVATE -Wall -Wextra -Wpedantic -Werror)

enable_testing()
add_executable(
  mirage_glm53_layer3_bridge_runtime_test
  tests/layer3_bridge_runtime_test.cpp
)
target_link_libraries(
  mirage_glm53_layer3_bridge_runtime_test
  PRIVATE mirage_glm53_layer3_bridge_runtime
          mirage_glm53_bridge_plan_loader
)

find_package(Python3 3.9 COMPONENTS Interpreter REQUIRED)
add_test(
  NAME mirage_glm53_bridge_plan_extraction_test
  COMMAND ${CMAKE_COMMAND} -E env
          "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/../../../../src"
          "BRIDGE_LOADER_TEST_BINARY=$<TARGET_FILE:mirage_glm53_layer3_bridge_runtime_test>"
          ${Python3_EXECUTABLE} -m unittest discover
          -s ${CMAKE_CURRENT_SOURCE_DIR}/tests -p test_extract_bridge_plan.py -v
)
target_compile_options(
  mirage_glm53_layer3_bridge_runtime_test
  PRIVATE -Wall -Wextra -Wpedantic -Werror
          $<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>
)
add_test(
  NAME mirage_glm53_layer3_bridge_runtime_test
  COMMAND mirage_glm53_layer3_bridge_runtime_test
)

if(MIRAGE_BUILD_GLM_MOE_DSA_BRIDGE)
  add_executable(mirage_glm53_native_bridge native_bridge_main.cpp)
  target_include_directories(mirage_glm53_native_bridge PRIVATE ../../../src)
  target_link_libraries(mirage_glm53_native_bridge PRIVATE
    mirage_glm53_layer3_bridge_runtime mirage_glm53_bridge_plan_loader
    mirage_cuda_runtime_api mirage_package_runtime
    mirage_glm_moe_dsa_resident_plugin mirage_glm_moe_dsa_shared_driver
    mirage_glm_moe_dsa_shared_acceptance mirage_deepgemm_aot_routed_driver
    ${BRIDGE_SHA256_TARGET} CUDA::cuda_driver)
  target_compile_options(mirage_glm53_native_bridge PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME mirage_glm53_native_bridge_cli_test
    COMMAND ${CMAKE_COMMAND} -E env
      "BRIDGE_NATIVE_TEST_BINARY=$<TARGET_FILE:mirage_glm53_native_bridge>"
      ${Python3_EXECUTABLE} -m unittest discover
      -s ${CMAKE_CURRENT_SOURCE_DIR}/tests -p test_native_bridge_cli.py -v)
endif()
