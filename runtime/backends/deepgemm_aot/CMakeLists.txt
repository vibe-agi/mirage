cmake_minimum_required(VERSION 3.24)
project(mirage_deepgemm_aot LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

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

if(NOT TARGET mirage_sha256)
  find_package(OpenSSL 3.0...<4 REQUIRED COMPONENTS Crypto)
  add_library(mirage_deepgemm_aot_sha256 STATIC ../../src/sha256.cpp)
  target_link_libraries(mirage_deepgemm_aot_sha256 PUBLIC OpenSSL::Crypto)
  target_include_directories(mirage_deepgemm_aot_sha256 PRIVATE ../../src)
  target_compile_options(
    mirage_deepgemm_aot_sha256 PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set(MIRAGE_DEEPGEMM_AOT_SHA256_TARGET mirage_deepgemm_aot_sha256)
else()
  set(MIRAGE_DEEPGEMM_AOT_SHA256_TARGET mirage_sha256)
endif()

add_library(mirage_deepgemm_aot_receipt STATIC src/receipt.cpp)
target_include_directories(
  mirage_deepgemm_aot_receipt PUBLIC include PRIVATE ../../src)
target_link_libraries(
  mirage_deepgemm_aot_receipt
  PUBLIC nlohmann_json::nlohmann_json
  PRIVATE ${MIRAGE_DEEPGEMM_AOT_SHA256_TARGET})
target_compile_options(
  mirage_deepgemm_aot_receipt PRIVATE -Wall -Wextra -Wpedantic -Werror)

option(MIRAGE_DEEPGEMM_AOT_ENABLE_CUDA_DRIVER
       "Build the CUDA Driver API loader and fixed-shape conformance harness" OFF)
if(MIRAGE_DEEPGEMM_AOT_ENABLE_CUDA_DRIVER)
  find_package(CUDAToolkit 12.9 REQUIRED)
  add_library(mirage_deepgemm_aot_driver STATIC src/driver_bundle.cpp)
  target_include_directories(
    mirage_deepgemm_aot_driver PUBLIC include PRIVATE ../../src)
  target_link_libraries(
    mirage_deepgemm_aot_driver
    PUBLIC mirage_deepgemm_aot_receipt CUDA::cuda_driver)
  target_compile_options(
    mirage_deepgemm_aot_driver PRIVATE -Wall -Wextra -Wpedantic -Werror)

  add_executable(mirage_deepgemm_aot_w2_m1_harness
                 tools/w2_m1_harness.cpp)
  target_include_directories(
    mirage_deepgemm_aot_w2_m1_harness PRIVATE ../../src)
  target_link_libraries(
    mirage_deepgemm_aot_w2_m1_harness
    PRIVATE mirage_deepgemm_aot_driver ${MIRAGE_DEEPGEMM_AOT_SHA256_TARGET}
            CUDA::cuda_driver)
  target_compile_options(
    mirage_deepgemm_aot_w2_m1_harness
    PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

enable_testing()
add_executable(mirage_deepgemm_aot_receipt_test tests/receipt_test.cpp)
target_include_directories(
  mirage_deepgemm_aot_receipt_test PRIVATE ../../src)
target_link_libraries(
  mirage_deepgemm_aot_receipt_test
  PRIVATE mirage_deepgemm_aot_receipt
          ${MIRAGE_DEEPGEMM_AOT_SHA256_TARGET}
          nlohmann_json::nlohmann_json)
target_compile_options(
  mirage_deepgemm_aot_receipt_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepgemm_aot_receipt_test
         COMMAND mirage_deepgemm_aot_receipt_test)

# The real module owners/executor, with only Driver and file I/O replaced.
add_executable(mirage_deepgemm_aot_driver_owner_test
  tests/driver_owner_test.cpp src/driver_bundle.cpp
  routed/src/driver_routed_bundle.cpp routed/src/routed_executor.cpp
  routed/src/routed_contract.cpp)
target_include_directories(mirage_deepgemm_aot_driver_owner_test
  PRIVATE tests/fakes include routed/include ../../include
          ../../plugins/glm_moe_dsa/include)
target_link_libraries(mirage_deepgemm_aot_driver_owner_test PRIVATE nlohmann_json::nlohmann_json)
target_compile_options(mirage_deepgemm_aot_driver_owner_test
  PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepgemm_aot_driver_owner_test
  COMMAND mirage_deepgemm_aot_driver_owner_test)
