cmake_minimum_required(VERSION 3.24)
project(mirage_deepgemm_aot_routed LANGUAGES CXX)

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

find_package(OpenSSL 3.0...<4 REQUIRED COMPONENTS Crypto)
add_library(mirage_deepgemm_aot_routed_sha256 STATIC ../../../src/sha256.cpp)
target_link_libraries(mirage_deepgemm_aot_routed_sha256 PUBLIC OpenSSL::Crypto)
target_include_directories(mirage_deepgemm_aot_routed_sha256
                           PRIVATE ../../../src)
target_compile_options(mirage_deepgemm_aot_routed_sha256
                       PRIVATE -Wall -Wextra -Wpedantic -Werror)

enable_testing()
add_library(mirage_deepgemm_aot_routed_contract STATIC
            src/routed_contract.cpp)
target_include_directories(
  mirage_deepgemm_aot_routed_contract
  PUBLIC include ../../../include ../../../plugins/glm_moe_dsa/include)
target_compile_options(
  mirage_deepgemm_aot_routed_contract
  PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_library(mirage_deepgemm_aot_routed_receipt STATIC
            src/routed_receipt.cpp)
target_include_directories(
  mirage_deepgemm_aot_routed_receipt
  PUBLIC include ../../../include ../../../plugins/glm_moe_dsa/include
  PRIVATE ../../../src)
target_link_libraries(
  mirage_deepgemm_aot_routed_receipt
  PUBLIC nlohmann_json::nlohmann_json
  PRIVATE mirage_deepgemm_aot_routed_contract
          mirage_deepgemm_aot_routed_sha256)
target_compile_options(
  mirage_deepgemm_aot_routed_receipt
  PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_library(mirage_deepgemm_aot_routed_executor STATIC
            src/routed_executor.cpp)
target_include_directories(
  mirage_deepgemm_aot_routed_executor
  PUBLIC include ../include ../../../include ../../../plugins/glm_moe_dsa/include)
target_link_libraries(mirage_deepgemm_aot_routed_executor
                      PUBLIC mirage_deepgemm_aot_routed_contract
                             nlohmann_json::nlohmann_json)
target_compile_options(
  mirage_deepgemm_aot_routed_executor
  PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_library(mirage_deepgemm_aot_routed_plugin_contract STATIC
            ../../../plugins/glm_moe_dsa/src/routed_expert.cpp)
target_include_directories(
  mirage_deepgemm_aot_routed_plugin_contract
  PUBLIC ../../../include ../../../plugins/glm_moe_dsa/include)
target_compile_options(
  mirage_deepgemm_aot_routed_plugin_contract
  PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_library(mirage_deepgemm_aot_routed_backend STATIC
            src/routed_backend.cpp)
target_include_directories(
  mirage_deepgemm_aot_routed_backend
  PUBLIC include ../include ../../../include
         ../../../plugins/glm_moe_dsa/include)
target_link_libraries(
  mirage_deepgemm_aot_routed_backend
  PUBLIC mirage_deepgemm_aot_routed_executor
         mirage_deepgemm_aot_routed_plugin_contract)
target_compile_options(
  mirage_deepgemm_aot_routed_backend
  PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_executable(mirage_deepgemm_aot_routed_contract_test
               tests/routed_contract_test.cpp)
target_include_directories(
  mirage_deepgemm_aot_routed_contract_test
  PRIVATE include ../../../include ../../../plugins/glm_moe_dsa/include)
target_compile_options(
  mirage_deepgemm_aot_routed_contract_test
  PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(mirage_deepgemm_aot_routed_contract_test
                      PRIVATE mirage_deepgemm_aot_routed_contract)
add_test(NAME mirage_deepgemm_aot_routed_contract_test
         COMMAND mirage_deepgemm_aot_routed_contract_test)

add_executable(mirage_deepgemm_aot_routed_receipt_test
               tests/routed_receipt_test.cpp)
target_include_directories(
  mirage_deepgemm_aot_routed_receipt_test
  PRIVATE include ../include ../../../src)
target_link_libraries(
  mirage_deepgemm_aot_routed_receipt_test
  PRIVATE mirage_deepgemm_aot_routed_receipt
          mirage_deepgemm_aot_routed_sha256 nlohmann_json::nlohmann_json)
target_compile_options(
  mirage_deepgemm_aot_routed_receipt_test
  PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepgemm_aot_routed_receipt_test
         COMMAND mirage_deepgemm_aot_routed_receipt_test)

add_executable(mirage_deepgemm_aot_routed_executor_test
               tests/routed_executor_test.cpp)
target_include_directories(
  mirage_deepgemm_aot_routed_executor_test
  PRIVATE include ../include ../../../include ../../../plugins/glm_moe_dsa/include)
target_compile_options(
  mirage_deepgemm_aot_routed_executor_test
  PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(mirage_deepgemm_aot_routed_executor_test
                      PRIVATE mirage_deepgemm_aot_routed_executor)
add_test(NAME mirage_deepgemm_aot_routed_executor_test
         COMMAND mirage_deepgemm_aot_routed_executor_test)

add_executable(mirage_deepgemm_aot_routed_backend_test
               tests/routed_backend_test.cpp)
target_include_directories(
  mirage_deepgemm_aot_routed_backend_test
  PRIVATE include ../include ../../../include
          ../../../plugins/glm_moe_dsa/include)
target_compile_options(
  mirage_deepgemm_aot_routed_backend_test
  PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(
  mirage_deepgemm_aot_routed_backend_test
  PRIVATE mirage_deepgemm_aot_routed_backend)
add_test(NAME mirage_deepgemm_aot_routed_backend_test
         COMMAND mirage_deepgemm_aot_routed_backend_test)

add_executable(mirage_deepgemm_aot_routed_factory_test
  tests/driver_factory_test.cpp src/driver_routed_backend.cpp
  src/driver_routed_bundle.cpp ../src/driver_bundle.cpp)
target_include_directories(mirage_deepgemm_aot_routed_factory_test
  PRIVATE ../tests/fakes)
target_link_libraries(mirage_deepgemm_aot_routed_factory_test
  PRIVATE mirage_deepgemm_aot_routed_backend nlohmann_json::nlohmann_json)
target_compile_options(mirage_deepgemm_aot_routed_factory_test
  PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_test(NAME mirage_deepgemm_aot_routed_factory_test
  COMMAND mirage_deepgemm_aot_routed_factory_test)

option(MIRAGE_DEEPGEMM_AOT_ROUTED_ENABLE_CUDA_DRIVER
       "Build the complete one-token routed CUDA Driver bundle" OFF)
if(MIRAGE_DEEPGEMM_AOT_ROUTED_ENABLE_CUDA_DRIVER)
  find_package(CUDAToolkit 12.9 REQUIRED)

  add_library(mirage_deepgemm_aot_routed_projection_receipt STATIC
              ../src/receipt.cpp)
  target_include_directories(
    mirage_deepgemm_aot_routed_projection_receipt
    PUBLIC ../include PRIVATE ../../../src)
  target_link_libraries(
    mirage_deepgemm_aot_routed_projection_receipt
    PUBLIC nlohmann_json::nlohmann_json
    PRIVATE mirage_deepgemm_aot_routed_sha256)
  target_compile_options(
    mirage_deepgemm_aot_routed_projection_receipt
    PRIVATE -Wall -Wextra -Wpedantic -Werror)

  add_library(mirage_deepgemm_aot_routed_projection_driver STATIC
              ../src/driver_bundle.cpp)
  target_include_directories(mirage_deepgemm_aot_routed_projection_driver
                             PUBLIC ../include)
  target_link_libraries(
    mirage_deepgemm_aot_routed_projection_driver
    PUBLIC mirage_deepgemm_aot_routed_projection_receipt CUDA::cuda_driver)
  target_compile_options(
    mirage_deepgemm_aot_routed_projection_driver
    PRIVATE -Wall -Wextra -Wpedantic -Werror)

  add_library(mirage_deepgemm_aot_routed_driver STATIC
              src/driver_routed_bundle.cpp
              src/driver_routed_backend.cpp)
  target_include_directories(
    mirage_deepgemm_aot_routed_driver
    PUBLIC include ../include ../../../include
           ../../../plugins/glm_moe_dsa/include)
  target_link_libraries(
    mirage_deepgemm_aot_routed_driver
    PUBLIC mirage_deepgemm_aot_routed_executor
           mirage_deepgemm_aot_routed_backend
           mirage_deepgemm_aot_routed_receipt
           mirage_deepgemm_aot_routed_projection_driver CUDA::cuda_driver)
  target_compile_options(
    mirage_deepgemm_aot_routed_driver
    PRIVATE -Wall -Wextra -Wpedantic -Werror)

  # Isolated acceptance harness only. These sources are consumed read-only;
  # no shared Runtime/experiment target is modified by this private backend.
  add_library(mirage_deepgemm_aot_routed_fixed_contract STATIC
              ../../../experiments/glm_moe_dsa/fixed_routed_expert_contract.cpp)
  target_include_directories(
    mirage_deepgemm_aot_routed_fixed_contract
    PUBLIC ../../../experiments/glm_moe_dsa ../../../include
           ../../../plugins/glm_moe_dsa/include
    PRIVATE ../../../src)
  target_link_libraries(
    mirage_deepgemm_aot_routed_fixed_contract
    PUBLIC nlohmann_json::nlohmann_json
    PRIVATE mirage_deepgemm_aot_routed_sha256)
  target_compile_options(
    mirage_deepgemm_aot_routed_fixed_contract
    PRIVATE -Wall -Wextra -Wpedantic -Werror)

  add_executable(mirage_deepgemm_aot_routed_m1_harness
                 tools/routed_m1_harness.cpp)
  target_include_directories(
    mirage_deepgemm_aot_routed_m1_harness
    PRIVATE include ../include ../../../include ../../../src
            ../../../plugins/glm_moe_dsa/include
            ../../../experiments/glm_moe_dsa)
  target_link_libraries(
    mirage_deepgemm_aot_routed_m1_harness
    PRIVATE mirage_deepgemm_aot_routed_driver
            mirage_deepgemm_aot_routed_backend
            mirage_deepgemm_aot_routed_plugin_contract
            mirage_deepgemm_aot_routed_fixed_contract
            mirage_deepgemm_aot_routed_receipt
            mirage_deepgemm_aot_routed_sha256
            CUDA::cuda_driver nlohmann_json::nlohmann_json)
  target_compile_options(
    mirage_deepgemm_aot_routed_m1_harness
    PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
